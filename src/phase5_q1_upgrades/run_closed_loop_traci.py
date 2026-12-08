"""Phase 5 Closed-Loop SUMO TraCI Dynamic Re-Routing & Emergency Ambulance Case Study."""

from __future__ import annotations

from collections import deque
import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

import networkx as nx
import numpy as np
import traci

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config
from src.phase2_digital_twin.sumo_utils import get_sumo_binary
from src.phase3_federated.evaluate_eco_routing import (
    build_routing_graph,
    hbefa_co2_g_per_m,
    nearest_graph_node,
    simulate_trip,
)
from src.system.fedtwin_engine import FedTwinEngine


BEGIN_SEC = 45000        # 12:30 (30 min warmup)
EVAL_DEPART_MIN = 46800  # 13:00
INCIDENT_WINDOW_MIN = 47400  # 13:10 (corridor-impacted tracking start)
EVAL_DEPART_MAX = 55800  # 15:30
END_SEC = 57600          # 16:00
CONTROL_BIN_SEC = 300    # 5-min Digital Twin control cycle
POLL_STEP_SEC = 60       # 1-min IoV / probe sampling inside each 5-min bin


def parse_tripinfo(xml_path: Path) -> dict[str, dict[str, Any]]:
    """Parse completed vehicle trips from SUMO tripinfo XML with Euro-4 HBEFA3 CO2 estimate."""
    trips: dict[str, dict[str, Any]] = {}
    for _, elem in ET.iterparse(str(xml_path), events=("end",)):
        if elem.tag == "tripinfo":
            vid = elem.attrib["id"]
            duration = float(elem.attrib["duration"])
            rlen = float(elem.attrib["routeLength"])
            mean_spd_kph = max(3.6 * rlen / max(duration, 1.0), 5.0)
            co2_g = rlen * hbefa_co2_g_per_m(mean_spd_kph)
            trips[vid] = {
                "vtype": elem.attrib.get("vType", ""),
                "depart": float(elem.attrib["depart"]),
                "arrival": float(elem.attrib["arrival"]),
                "duration": duration,
                "timeLoss": float(elem.attrib["timeLoss"]),
                "routeLength": rlen,
                "rerouteNo": int(elem.attrib.get("rerouteNo", "0")),
                "co2_g": co2_g,
            }
            elem.clear()
    return trips


def run_traci_policy(
    policy: str,
    sumo_dir: Path,
    sumo_bin: str,
    fed: np.lib.npyio.NpzFile,
    edge_id_to_idx: dict[str, int],
    idx_to_edge_id: dict[int, str],
    base_speed_kph: np.ndarray,
    incident_sumo_ids: set[str],
    engine: FedTwinEngine | None,
    seed: int = 105,
    scale: float = 0.75,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], set[str]]:
    """Execute one 3.5-hour (12:30-16:00) closed-loop TraCI simulation with hysteresis-guarded rerouting."""
    trip_out = sumo_dir / f"tmp_traci_tripinfo_{policy}.xml"
    trip_out.unlink(missing_ok=True)

    edge_index = fed["edge_index"]
    edge_length_m = fed["edge_length_m"]
    num_nodes = int(fed["node_osmid"].shape[0])
    num_edges = int(edge_index.shape[1])
    src, dst = edge_index[0], edge_index[1]

    lengths = np.maximum(edge_length_m, 1.0).astype(np.float32)
    safe_base = np.maximum(base_speed_kph, 5.0).astype(np.float32)
    tt_base = (lengths / (safe_base / 3.6)).astype(np.float32)

    node_len_sum = np.zeros(num_nodes, dtype=np.float32)
    node_deg = np.zeros(num_nodes, dtype=np.float32)
    np.add.at(node_len_sum, src, lengths)
    np.add.at(node_len_sum, dst, lengths)
    np.add.at(node_deg, src, 1.0)
    np.add.at(node_deg, dst, 1.0)
    node_len_sum = np.maximum(node_len_sum, 1.0)
    node_deg = np.maximum(node_deg, 1.0)

    priors = (
        np.array(engine.norm_stats["zone_priors"], dtype=np.float32)
        if engine
        else np.zeros((6, 4), dtype=np.float32)
    )
    node_zone = fed["node_zone"]
    init_feat = priors[node_zone].astype(np.float32)
    buf_feats: deque[np.ndarray] = deque([init_feat.copy() for _ in range(12)], maxlen=12)
    buf_masks: deque[np.ndarray] = deque([np.zeros(num_nodes, dtype=bool) for _ in range(12)], maxlen=12)
    buf_ts: deque[int] = deque([((BEGIN_SEC // 60) - 5 * (12 - k)) % 1440 for k in range(12)], maxlen=12)

    cmd = [
        sumo_bin,
        "-n", str(sumo_dir / "irbid_qasabah.net.xml"),
        "-r", str(sumo_dir / "irbid_qasabah.rou.xml"),
        "-a", str(sumo_dir / "incident_day5_vss.add.xml"),
        "--begin", str(BEGIN_SEC),
        "--end", str(END_SEC),
        "--scale", f"{scale:.3f}",
        "--seed", str(seed),
        "--mesosim", "true",
        "--meso-junction-control", "true",
        "--meso-tls-penalty", "0.25",
        "--meso-minor-penalty", "2.0",
        "--time-to-teleport", "180",
        "--ignore-route-errors", "true",
        "--no-warnings", "true",
        "--no-step-log", "true",
        "--tripinfo-output", str(trip_out),
    ]

    t0 = time.perf_counter()
    traci.start(cmd, label=policy)
    conn = traci.getConnection(policy)
    reroute_events = 0
    inference_times_ms: list[float] = []
    baseline_corridor_vids: set[str] = set()
    rerouted_once: set[str] = set()

    edge_spd_sum = np.zeros(num_edges, dtype=np.float64)
    edge_cnt = np.zeros(num_edges, dtype=np.float64)
    edge_co2_sum = np.zeros(num_edges, dtype=np.float64)
    cur_tt = tt_base.copy()

    try:
        for sim_t in range(BEGIN_SEC + 1, END_SEC + 1):
            conn.simulationStep()

            if policy == "Baseline_Static" and INCIDENT_WINDOW_MIN <= sim_t <= EVAL_DEPART_MAX:
                for vid in conn.simulation.getDepartedIDList():
                    try:
                        r = conn.vehicle.getRoute(vid)
                        if any(eid in incident_sumo_ids for eid in r):
                            baseline_corridor_vids.add(vid)
                    except traci.TraCIException:
                        continue

            if policy in ("Reactive_IoV", "FedTwin_Predictive_Eco") and (sim_t % POLL_STEP_SEC == 0):
                for vid in conn.vehicle.getIDList():
                    if policy == "FedTwin_Predictive_Eco" and conn.vehicle.getTypeID(vid) != "iov_car":
                        continue
                    eid = conn.vehicle.getRoadID(vid)
                    e_idx = edge_id_to_idx.get(eid)
                    if e_idx is None:
                        continue
                    v_ms = max(float(conn.vehicle.getSpeed(vid)), 0.5)
                    edge_spd_sum[e_idx] += v_ms * 3.6
                    edge_co2_sum[e_idx] += hbefa_co2_g_per_m(v_ms * 3.6) * v_ms
                    edge_cnt[e_idx] += 1.0

            if (sim_t - BEGIN_SEC) % CONTROL_BIN_SEC == 0:
                obs_edges = edge_cnt > 0
                bin_edge_spd = safe_base.copy()
                if obs_edges.any():
                    bin_edge_spd[obs_edges] = np.clip(
                        (edge_spd_sum[obs_edges] / edge_cnt[obs_edges]).astype(np.float32),
                        4.5,
                        safe_base[obs_edges] * 1.15,
                    )

                if policy == "Reactive_IoV" and sim_t >= EVAL_DEPART_MIN:
                    cur_tt = tt_base.copy()
                    cong_mask = obs_edges & (bin_edge_spd < 0.70 * safe_base)
                    if cong_mask.any():
                        cur_tt[cong_mask] = lengths[cong_mask] / (np.maximum(bin_edge_spd[cong_mask], 4.5) / 3.6)
                    for e_idx, eid in idx_to_edge_id.items():
                        conn.edge.adaptTraveltime(eid, float(cur_tt[e_idx]))

                elif policy == "FedTwin_Predictive_Eco":
                    bin_edge_occ = np.clip(
                        (edge_cnt * 6.0) / np.maximum(lengths / 6.0, 1.0) * 100.0, 0.0, 100.0
                    ).astype(np.float32)
                    bin_edge_dens = (edge_cnt / np.maximum(lengths / 1000.0, 0.05)).astype(np.float32)
                    bin_edge_co2 = (edge_co2_sum / 5.0).astype(np.float32)

                    nf = np.zeros((num_nodes, 4), dtype=np.float32)
                    spd_w = bin_edge_spd * lengths
                    np.add.at(nf[:, 0], src, spd_w)
                    np.add.at(nf[:, 0], dst, spd_w)
                    nf[:, 0] /= node_len_sum

                    np.add.at(nf[:, 1], src, bin_edge_occ)
                    np.add.at(nf[:, 1], dst, bin_edge_occ)
                    nf[:, 1] /= node_deg

                    np.add.at(nf[:, 2], src, bin_edge_dens)
                    np.add.at(nf[:, 2], dst, bin_edge_dens)
                    nf[:, 2] /= node_deg

                    np.add.at(nf[:, 3], src, 0.5 * bin_edge_co2)
                    np.add.at(nf[:, 3], dst, 0.5 * bin_edge_co2)

                    node_obs = np.zeros(num_nodes, dtype=bool)
                    if obs_edges.any():
                        obs_idx = np.where(obs_edges)[0]
                        node_obs[src[obs_idx]] = True
                        node_obs[dst[obs_idx]] = True

                    buf_feats.append(nf)
                    buf_masks.append(node_obs)
                    buf_ts.append((sim_t // 60) % 1440)

                    if sim_t >= EVAL_DEPART_MIN and engine is not None:
                        pred_kph, inf_ms = engine.predict_next_20min(
                            np.stack(buf_feats, axis=0),
                            np.stack(buf_masks, axis=0),
                            np.array(buf_ts, dtype=np.int32),
                        )
                        inference_times_ms.append(inf_ms)
                        pred_h15 = pred_kph[:, 2]
                        pred_edge_spd = np.maximum(0.5 * (pred_h15[src] + pred_h15[dst]), 4.5).astype(np.float32)

                        sudden_drop = obs_edges & (bin_edge_spd < 0.45 * safe_base)
                        eff_spd = pred_edge_spd.copy()
                        if sudden_drop.any():
                            eff_spd[sudden_drop] = np.minimum(
                                eff_spd[sudden_drop], np.maximum(bin_edge_spd[sudden_drop], 4.5)
                            )

                        cur_tt = tt_base.copy()
                        slow_mask = sudden_drop | (eff_spd < 0.80 * safe_base)
                        if slow_mask.any():
                            tt_upd = lengths[slow_mask] / (np.maximum(eff_spd[slow_mask], 4.5) / 3.6)
                            eco_mul = np.where(eff_spd[slow_mask] < 15.0, 1.05, 1.0)
                            cur_tt[slow_mask] = (tt_upd * eco_mul).astype(np.float32)

                        for e_idx, eid in idx_to_edge_id.items():
                            conn.edge.adaptTraveltime(eid, float(cur_tt[e_idx]))

                edge_spd_sum.fill(0.0)
                edge_cnt.fill(0.0)
                edge_co2_sum.fill(0.0)

                # Single-trigger hysteresis & detour-guarded rerouting
                if policy in ("Reactive_IoV", "FedTwin_Predictive_Eco") and sim_t >= EVAL_DEPART_MIN:
                    for vid in conn.vehicle.getIDList():
                        if vid in rerouted_once or conn.vehicle.getTypeID(vid) != "iov_car":
                            continue
                        try:
                            route = conn.vehicle.getRoute(vid)
                            r_idx = conn.vehicle.getRouteIndex(vid)
                            if r_idx < 0 or r_idx >= len(route) - 2:
                                continue
                            rem_edges = route[r_idx:]
                            rem_idxs = [edge_id_to_idx[e] for e in rem_edges if e in edge_id_to_idx]
                            if len(rem_idxs) < 2:
                                continue
                            rem_pred_tt = float(cur_tt[rem_idxs].sum())
                            rem_base_tt = float(tt_base[rem_idxs].sum())
                            if rem_pred_tt <= 1.15 * rem_base_tt:
                                continue
                            rem_len = float(lengths[rem_idxs].sum())
                            stage = conn.simulation.findRoute(rem_edges[0], rem_edges[-1], vType="iov_car")
                            if (
                                len(stage.edges) >= 2
                                and stage.travelTime < 0.92 * rem_pred_tt
                                and stage.length <= 1.30 * rem_len
                            ):
                                conn.vehicle.setRoute(vid, list(stage.edges))
                                rerouted_once.add(vid)
                                reroute_events += 1
                        except traci.TraCIException:
                            continue
    finally:
        conn.close()

    trips = parse_tripinfo(trip_out)
    trip_out.unlink(missing_ok=True)
    meta = {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "reroute_calls": reroute_events,
        "mean_inference_ms": round(float(np.mean(inference_times_ms)), 2) if inference_times_ms else 0.0,
        "total_completed_trips": len(trips),
    }
    print(f"  [TraCI {policy:24s}] completed={len(trips)} | reroutes={reroute_events} | runtime={meta['runtime_s']}s", flush=True)
    return trips, meta, baseline_corridor_vids


def summarize_paired_trips(
    trips_by_policy: dict[str, dict[str, dict[str, Any]]],
    corridor_vids: set[str],
) -> dict[str, Any]:
    """Compare strictly matched vehicles across all 3 policies (citywide and corridor-impacted)."""
    policies = list(trips_by_policy.keys())
    common_ids = set.intersection(*(set(trips_by_policy[p].keys()) for p in policies))
    eval_ids = sorted(
        vid for vid in common_ids
        if EVAL_DEPART_MIN <= trips_by_policy["Baseline_Static"][vid]["depart"] <= EVAL_DEPART_MAX
    )

    def calc_bucket(vids: list[str]) -> dict[str, Any]:
        if not vids:
            return {}
        out: dict[str, Any] = {}
        base_dur = float(np.mean([trips_by_policy["Baseline_Static"][v]["duration"] for v in vids]))
        base_loss = float(np.mean([trips_by_policy["Baseline_Static"][v]["timeLoss"] for v in vids]))
        base_co2 = float(sum(trips_by_policy["Baseline_Static"][v]["co2_g"] for v in vids) / 1000.0)
        for pol in policies:
            durs = [trips_by_policy[pol][v]["duration"] for v in vids]
            losses = [trips_by_policy[pol][v]["timeLoss"] for v in vids]
            rlens = [trips_by_policy[pol][v]["routeLength"] for v in vids]
            co2_kg = sum(trips_by_policy[pol][v]["co2_g"] for v in vids) / 1000.0
            m_dur = float(np.mean(durs))
            m_loss = float(np.mean(losses))
            out[pol] = {
                "count": len(vids),
                "mean_duration_s": round(m_dur, 2),
                "duration_saving_pct": round(100.0 * (base_dur - m_dur) / max(base_dur, 1e-6), 2),
                "mean_timeLoss_s": round(m_loss, 2),
                "timeLoss_saving_pct": round(100.0 * (base_loss - m_loss) / max(base_loss, 1e-6), 2),
                "mean_routeLength_m": round(float(np.mean(rlens)), 1),
                "total_co2_kg": round(co2_kg, 2),
                "co2_saving_pct": round(100.0 * (base_co2 - co2_kg) / max(base_co2, 1e-6), 2),
            }
        return out

    iov_ids = [v for v in eval_ids if trips_by_policy["Baseline_Static"][v]["vtype"] == "iov_car"]
    leg_ids = [v for v in eval_ids if trips_by_policy["Baseline_Static"][v]["vtype"] == "legacy_car"]

    corr_all = [v for v in eval_ids if v in corridor_vids]
    corr_iov = [v for v in corr_all if trips_by_policy["Baseline_Static"][v]["vtype"] == "iov_car"]
    corr_leg = [v for v in corr_all if trips_by_policy["Baseline_Static"][v]["vtype"] == "legacy_car"]

    return {
        "matched_eval_vehicles": len(eval_ids),
        "matched_corridor_vehicles": len(corr_all),
        "citywide": {
            "all_vehicles": calc_bucket(eval_ids),
            "iov_cars_controlled": calc_bucket(iov_ids),
            "legacy_cars_spillover": calc_bucket(leg_ids),
        },
        "corridor_impacted": {
            "corridor_all": calc_bucket(corr_all),
            "corridor_iov_cars": calc_bucket(corr_iov),
            "corridor_legacy_spillover": calc_bucket(corr_leg),
        },
    }


def run_emergency_ambulance_case_study(
    engine: FedTwinEngine,
    fed: np.lib.npyio.NpzFile,
    day5_path: Path,
    base_speed_kph: np.ndarray,
) -> dict[str, Any]:
    """Evaluate Emergency Ambulance preemption across Irbid's 6 general/emergency hospital complexes at Day 5 13:30 onset."""
    day5 = np.load(day5_path)
    edge_index = fed["edge_index"]
    edge_length_m = fed["edge_length_m"]
    node_latlon = fed["node_latlon"]
    true_edge_speeds = day5["edge_features"][:, :, 0]
    inc_edges = set(day5["incident_edge_indices"].tolist())

    depart_step = 162  # 13:30 exact onset of Day 5 Z0<->Z4 incident
    recent_nf = day5["node_features"][depart_step - 12 : depart_step]
    recent_mask = day5["iov_observation_masks"][1, depart_step - 12 : depart_step]
    recent_ts = day5["timestamps_min"][depart_step - 12 : depart_step]

    pred_kph, inf_ms = engine.predict_next_20min(recent_nf, recent_mask, recent_ts)
    pred_h10 = pred_kph[:, 1]  # +10 min ambulance horizon

    g = build_routing_graph(edge_index, edge_length_m, base_speed_kph)
    largest_scc = max(nx.strongly_connected_components(g), key=len)
    valid_nodes = set(largest_scc)
    g = g.subgraph(largest_scc).copy()

    # At 13:30 onset: Reactive sees t-5min (13:25 pre-incident), FedTwin fuses V2I hazard alert + +10m forecast
    obs_spd_prev = true_edge_speeds[depart_step - 1]
    inc_live_spd = true_edge_speeds[depart_step]
    for u, v, edata in g.edges(data=True):
        e_idx = edata["e_idx"]
        length = edata["length"]
        edata["w_static"] = edata["tt0"]
        r_spd = max(float(obs_spd_prev[e_idx]), 5.0)
        edata["w_react"] = length / (r_spd / 3.6)

        p_spd = max(0.5 * (float(pred_h10[u]) + float(pred_h10[v])), 5.0)
        if e_idx in inc_edges:
            p_spd = max(min(p_spd, float(inc_live_spd[e_idx]), 7.2), 5.0)
        edata["w_fedtwin_emg"] = length / (p_spd / 3.6)

    dispatches = [
        {
            "hospital_name": "Princess Basma Teaching Hospital",
            "hospital_short": "Princess Basma",
            "sector": "Public (MoH - Primary Trauma)",
            "hospital_latlon": (32.55796, 35.83919),
            "origin_name": "Yarmouk Univ. South",
            "origin_latlon": (32.5320, 35.8520),
        },
        {
            "hospital_name": "Princess Rahma & Badea Hospital",
            "hospital_short": "Rahma & Badea",
            "sector": "Public (MoH - Pediatric & Maternity)",
            "hospital_latlon": (32.52905, 35.83489),
            "origin_name": "Al-Bariha / NW Irbid",
            "origin_latlon": (32.5720, 35.8380),
        },
        {
            "hospital_name": "Irbid Specialty Hospital",
            "hospital_short": "Irbid Specialty",
            "sector": "Private (General & ER)",
            "hospital_latlon": (32.53360, 35.86260),
            "origin_name": "Downtown Clock Tower",
            "origin_latlon": (32.5565, 35.8500),
        },
        {
            "hospital_name": "Ibn Al-Nafis Hospital",
            "hospital_short": "Ibn Al-Nafis",
            "sector": "Private (General & ER)",
            "hospital_latlon": (32.53597, 35.86734),
            "origin_name": "Al-Bariha West",
            "origin_latlon": (32.5680, 35.8350),
        },
        {
            "hospital_name": "Irbid Islamic Hospital",
            "hospital_short": "Irbid Islamic",
            "sector": "Private (General & ER)",
            "hospital_latlon": (32.54910, 35.85942),
            "origin_name": "Al-Rabiyah West",
            "origin_latlon": (32.5380, 35.8280),
        },
        {
            "hospital_name": "Rosary Sisters Hospital",
            "hospital_short": "Rosary Sisters",
            "sector": "Private (General & ER)",
            "hospital_latlon": (32.52506, 35.86857),
            "origin_name": "North Bus Station / Hakama",
            "origin_latlon": (32.5700, 35.8540),
        },
    ]

    corridors = []
    for item in dispatches:
        o_ll = item["origin_latlon"]
        h_ll = item["hospital_latlon"]
        o_node = nearest_graph_node(node_latlon, valid_nodes, *o_ll)
        d_node = nearest_graph_node(node_latlon, valid_nodes, *h_ll)
        p_stat = nx.shortest_path(g, o_node, d_node, weight="w_static")
        p_reac = nx.shortest_path(g, o_node, d_node, weight="w_react")
        p_fed = nx.shortest_path(g, o_node, d_node, weight="w_fedtwin_emg")

        tt_s, _, _ = simulate_trip(g, p_stat, depart_step, true_edge_speeds, inc_edges, depart_step)
        tt_r, _, _ = simulate_trip(g, p_reac, depart_step, true_edge_speeds, inc_edges, depart_step)
        tt_f, _, _ = simulate_trip(g, p_fed, depart_step, true_edge_speeds, inc_edges, depart_step)

        len_s = sum(g[u][v]["length"] for u, v in zip(p_stat[:-1], p_stat[1:]))
        len_f = sum(g[u][v]["length"] for u, v in zip(p_fed[:-1], p_fed[1:]))
        corridors.append({
            "corridor": f"{item['origin_name']} -> {item['hospital_name']}",
            "origin_name": item["origin_name"],
            "hospital_name": item["hospital_name"],
            "hospital_short": item["hospital_short"],
            "sector": item["sector"],
            "origin_latlon": list(o_ll),
            "hospital_latlon": list(h_ll),
            "static_time_s": round(tt_s, 1),
            "reactive_time_s": round(tt_r, 1),
            "fedtwin_time_s": round(tt_f, 1),
            "seconds_saved_vs_static": round(tt_s - tt_f, 1),
            "saving_pct_vs_static": round(100.0 * (tt_s - tt_f) / max(tt_s, 1e-6), 2),
            "seconds_saved_vs_reactive": round(tt_r - tt_f, 1),
            "saving_pct_vs_reactive": round(100.0 * (tt_r - tt_f) / max(tt_r, 1e-6), 2),
            "static_length_m": round(len_s, 1),
            "fedtwin_length_m": round(len_f, 1),
            "static_coords": [[float(node_latlon[n, 0]), float(node_latlon[n, 1])] for n in p_stat],
            "fedtwin_coords": [[float(node_latlon[n, 0]), float(node_latlon[n, 1])] for n in p_fed],
        })

    saved_list = [c["seconds_saved_vs_static"] for c in corridors]
    pct_list = [c["saving_pct_vs_static"] for c in corridors]
    return {
        "hospitals_covered": [c["hospital_name"] for c in corridors],
        "irbid_hospital_registry": {
            "benchmarked_general_emergency_in_bbox": [
                {
                    "complex_name": c["hospital_name"],
                    "sector": c["sector"],
                    "latlon": c["hospital_latlon"],
                    "notes": (
                        "Adjacent MoH buildings sharing one compound: Princess Rahma Pediatric [32.52862, 35.83477] & Princess Badea Maternity [32.52947, 35.83501]; 7 general/MoH hospitals across 6 complexes"
                        if "Rahma" in c["hospital_name"]
                        else None
                    ),
                }
                for c in corridors
            ],
            "specialized_maternity_in_bbox": [
                {"name": "Al-Qawasmi Specialized Hospital", "latlon": [32.55146, 35.85343]},
                {"name": "Al-Najah Maternity Hospital", "latlon": [32.53335, 35.84333]},
                {"name": "Greek Catholic Hospital (Al-Hosn St., Al-Qasabah)", "latlon": None},
            ],
            "extra_urban_regional_outside_bbox": [
                {
                    "name": "Prince Rashid Bin Al-Hassan Military Hospital (RMS)",
                    "location": "Aydoun",
                    "latlon": [32.50381, 35.86497],
                    "distance_outside_bbox": "~1.5 km south of Al-Qasabah bbox",
                },
                {
                    "name": "King Abdullah University Hospital (KAUH)",
                    "location": "JUST / Ar-Ramtha",
                    "latlon": [32.495, 35.992],
                    "distance_outside_bbox": "~10 km east of Al-Qasabah bbox",
                },
                {
                    "name": "Outer-district Irbid Governorate hospitals",
                    "location": "Al-Yarmouk (Bani Kinanah), Al-Ramtha Gov., Abu Ubaida (Northern Jordan Valley), Mu'ath Bin Jabal (North Shouneh), Princess Raya (Al-Koura), Al-Sakha (Ar-Ramtha)",
                    "latlon": None,
                    "distance_outside_bbox": "Outside Al-Qasabah urban core bbox",
                },
            ],
        },
        "depart_time_local": "13:30 (Day 5 Cross-Zone Incident Onset)",
        "inference_ms": inf_ms,
        "mean_seconds_saved": round(float(np.mean(saved_list)), 1),
        "mean_saving_pct": round(float(np.mean(pct_list)), 2),
        "min_seconds_saved": round(float(np.min(saved_list)), 1),
        "max_seconds_saved": round(float(np.max(saved_list)), 1),
        "corridors": corridors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop TraCI & Multi-Hospital Ambulance Preemption.")
    parser.add_argument("--ambulance-only", action="store_true", help="Refresh only ambulance case study, keeping saved TraCI data.")
    args = parser.parse_args()

    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    sumo_dir = PROJECT_ROOT / "data" / "sumo"

    fed = np.load(processed_dir / "irbid_qasabah_fedgraph.npz")
    day5_path = processed_dir / "irbid_day5_incident.npz"
    day5 = np.load(day5_path)
    inc_sumo_ids = {str(s) for s in day5["incident_sumo_ids"].tolist()}

    with open(sumo_dir / "sumo_edge_mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)
    edge_id_to_idx = {str(k): int(v) for k, v in mapping["edge_id_to_graph_idx"].items()}
    idx_to_edge_id = {v: k for k, v in edge_id_to_idx.items()}

    cal_path = sumo_dir / "calibrated_edge_speeds.npy"
    base_speed_kph = (
        np.load(cal_path).astype(np.float32)
        if cal_path.exists()
        else fed["edge_speed_kph"].astype(np.float32)
    )

    engine = FedTwinEngine()
    out_path = PROJECT_ROOT / "outputs" / "results" / "phase5_closed_loop_emergency.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.ambulance_only and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        closed_loop_payload = existing["closed_loop_traci"]
        print("[INFO] Preserving verified closed_loop_traci payload from existing JSON.", flush=True)
    else:
        sumo_bin = get_sumo_binary("sumo")
        print("=== [Phase 5B.1] Hysteresis-Guarded Closed-Loop SUMO TraCI (12:30-16:00) ===", flush=True)
        trips_by_policy: dict[str, dict[str, dict[str, Any]]] = {}
        meta_by_policy: dict[str, Any] = {}
        corridor_vids: set[str] = set()
        for pol in ["Baseline_Static", "Reactive_IoV", "FedTwin_Predictive_Eco"]:
            trips, meta, c_vids = run_traci_policy(
                policy=pol,
                sumo_dir=sumo_dir,
                sumo_bin=sumo_bin,
                fed=fed,
                edge_id_to_idx=edge_id_to_idx,
                idx_to_edge_id=idx_to_edge_id,
                base_speed_kph=base_speed_kph,
                incident_sumo_ids=inc_sumo_ids,
                engine=engine if pol == "FedTwin_Predictive_Eco" else None,
                seed=105,
                scale=0.75,
            )
            trips_by_policy[pol] = trips
            meta_by_policy[pol] = meta
            if pol == "Baseline_Static":
                corridor_vids = c_vids

        traci_summary = summarize_paired_trips(trips_by_policy, corridor_vids)
        closed_loop_payload = {
            "window_eval_local": "13:00-15:30 (with 12:30 warmup, 13:30-15:30 Z0-Z4 incident)",
            "run_metadata": meta_by_policy,
            "paired_comparison": traci_summary,
        }

    print("\n=== [Phase 5B.2] Multi-Hospital Emergency Ambulance Case Study (6 Irbid General/Emergency Hospitals) ===", flush=True)
    ambulance_res = run_emergency_ambulance_case_study(
        engine=engine,
        fed=fed,
        day5_path=day5_path,
        base_speed_kph=base_speed_kph,
    )
    for c in ambulance_res["corridors"]:
        print(
            f"  {c['corridor']:56s} | Static={c['static_time_s']}s | Reactive={c['reactive_time_s']}s | "
            f"FedTwin={c['fedtwin_time_s']}s (Saved {c['seconds_saved_vs_static']}s / {c['saving_pct_vs_static']}%)",
            flush=True,
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "closed_loop_traci": closed_loop_payload,
                "emergency_ambulance_case_study": ambulance_res,
            },
            f,
            indent=2,
        )
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()

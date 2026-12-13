"""Phase 7A: Microscopic SUMO TraCI Green-Wave V2I Signal Preemption across 6 Irbid Hospitals."""

from __future__ import annotations

from collections import defaultdict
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
from src.phase3_federated.evaluate_eco_routing import build_routing_graph, nearest_graph_node
from src.system.fedtwin_engine import FedTwinEngine


BEGIN_SEC = 47700       # 13:15 (15-min warmup before 13:30 incident)
DISPATCH_SEC = 48600    # 13:30 exact Day-5 incident onset & 6-hospital dispatch
END_SEC = 52200         # 14:30 simulation end (60 min post-dispatch clearance)
BG_DEPART_MIN = 48000   # 13:20 paired background tracking start
BG_DEPART_MAX = 50400   # 14:00 paired background tracking end
PREEMPT_DIST_M = 150.0  # V2I Green-Wave activation radius (m)


HOSPITAL_DISPATCHES = [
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


def parse_tripinfo_with_wait(xml_path: Path) -> dict[str, dict[str, Any]]:
    """Parse completed SUMO trips including waitingTime and timeLoss."""
    trips: dict[str, dict[str, Any]] = {}
    for _, elem in ET.iterparse(str(xml_path), events=("end",)):
        if elem.tag == "tripinfo":
            vid = elem.attrib["id"]
            trips[vid] = {
                "vtype": elem.attrib.get("vType", ""),
                "depart": float(elem.attrib["depart"]),
                "arrival": float(elem.attrib["arrival"]),
                "duration": float(elem.attrib["duration"]),
                "waitingTime": float(elem.attrib["waitingTime"]),
                "timeLoss": float(elem.attrib["timeLoss"]),
                "routeLength": float(elem.attrib["routeLength"]),
            }
            elem.clear()
    return trips


def compute_ambulance_routes(
    engine: FedTwinEngine,
    fed: np.lib.npyio.NpzFile,
    day5_path: Path,
    base_speed_kph: np.ndarray,
    idx_to_edge_id: dict[int, str],
) -> tuple[list[dict[str, Any]], float]:
    """Compute paired static vs FedTwin predictive emergency edge lists at Day-5 13:30 onset."""
    day5 = np.load(day5_path)
    edge_index = fed["edge_index"]
    edge_length_m = fed["edge_length_m"]
    node_latlon = fed["node_latlon"]
    true_edge_speeds = day5["edge_features"][:, :, 0]
    inc_edges = set(day5["incident_edge_indices"].tolist())

    depart_step = 162  # 13:30 exact onset
    recent_nf = day5["node_features"][depart_step - 12 : depart_step]
    recent_mask = day5["iov_observation_masks"][1, depart_step - 12 : depart_step]
    recent_ts = day5["timestamps_min"][depart_step - 12 : depart_step]

    pred_kph, inf_ms = engine.predict_next_20min(recent_nf, recent_mask, recent_ts)
    pred_h10 = pred_kph[:, 1]

    g = build_routing_graph(edge_index, edge_length_m, base_speed_kph)
    largest_scc = max(nx.strongly_connected_components(g), key=len)
    valid_nodes = set(largest_scc)
    g = g.subgraph(largest_scc).copy()

    inc_live_spd = true_edge_speeds[depart_step]
    for u, v, edata in g.edges(data=True):
        e_idx = edata["e_idx"]
        length = edata["length"]
        edata["w_static"] = edata["tt0"]
        p_spd = max(0.5 * (float(pred_h10[u]) + float(pred_h10[v])), 5.0)
        if e_idx in inc_edges:
            p_spd = max(min(p_spd, float(inc_live_spd[e_idx]), 7.2), 5.0)
        edata["w_fedtwin_emg"] = length / (p_spd / 3.6)

    planned: list[dict[str, Any]] = []
    for k, item in enumerate(HOSPITAL_DISPATCHES):
        o_node = nearest_graph_node(node_latlon, valid_nodes, *item["origin_latlon"])
        d_node = nearest_graph_node(node_latlon, valid_nodes, *item["hospital_latlon"])
        p_stat = nx.shortest_path(g, o_node, d_node, weight="w_static")
        p_fed = nx.shortest_path(g, o_node, d_node, weight="w_fedtwin_emg")
        e_stat = [idx_to_edge_id[g[u][v]["e_idx"]] for u, v in zip(p_stat[:-1], p_stat[1:])]
        e_fed = [idx_to_edge_id[g[u][v]["e_idx"]] for u, v in zip(p_fed[:-1], p_fed[1:])]
        planned.append({
            "amb_id": f"amb_{k}",
            **item,
            "static_edges": e_stat,
            "fedtwin_edges": e_fed,
        })
    return planned, inf_ms


def repair_edges_for_sumo(
    conn: traci.Connection,
    edges: list[str],
    vtype: str,
) -> tuple[list[str], int]:
    """Ensure every consecutive pair in edge sequence is turn-connected in TLS net via SUMO findRoute."""
    if len(edges) <= 1:
        return edges, 0
    repaired: list[str] = [edges[0]]
    fixes = 0
    for nxt in edges[1:]:
        prev = repaired[-1]
        if prev == nxt:
            continue
        stage = conn.simulation.findRoute(prev, nxt, vType=vtype)
        if not stage.edges:
            # Fallback to end edge from current origin if needed
            fixes += 1
            continue
        if list(stage.edges) == [prev, nxt]:
            repaired.append(nxt)
        else:
            fixes += 1
            repaired.extend(list(stage.edges[1:]))
    return repaired, fixes


def run_microscopic_tls_policy(
    policy: str,
    sumo_dir: Path,
    sumo_bin: str,
    planned_routes: list[dict[str, Any]],
    use_fedtwin_route: bool,
    enable_greenwave: bool,
    seed: int = 105,
    scale: float = 0.75,
) -> tuple[dict[str, dict[str, Any]], dict[str, int], dict[str, int], dict[str, Any]]:
    """Run one 13:15-14:30 microscopic SUMO TraCI simulation on signalized Irbid net."""
    trip_out = sumo_dir / f"tmp_gw_tripinfo_{policy}.xml"
    trip_out.unlink(missing_ok=True)

    cmd = [
        sumo_bin,
        "-n", str(sumo_dir / "irbid_qasabah_tls.net.xml"),
        "-r", str(sumo_dir / "irbid_qasabah.rou.xml"),
        "-a", str(sumo_dir / "incident_day5_vss.add.xml"),
        "--begin", str(BEGIN_SEC),
        "--end", str(END_SEC),
        "--scale", f"{scale:.3f}",
        "--seed", str(seed),
        "--time-to-teleport", "180",
        "--ignore-route-errors", "true",
        "--no-warnings", "true",
        "--no-step-log", "true",
        "--tripinfo-output", str(trip_out),
    ]

    t0 = time.perf_counter()
    traci.start(cmd, label=policy)
    conn = traci.getConnection(policy)

    amb_ids = [r["amb_id"] for r in planned_routes]
    amb_set = set(amb_ids)
    amb_encountered_tls: dict[str, set[str]] = {aid: set() for aid in amb_ids}
    amb_preempted_tls: dict[str, set[str]] = {aid: set() for aid in amb_ids}
    route_repairs: dict[str, int] = {}

    tls_links_cache: dict[str, list[list[tuple[str, str, str]]]] = {}
    orig_program: dict[str, str] = {}
    active_preemptions: set[str] = set()

    try:
        conn.vehicletype.copy("DEFAULT_VEHTYPE", "fedtwin_ambulance")
        conn.vehicletype.setVehicleClass("fedtwin_ambulance", "emergency")
        conn.vehicletype.setMaxSpeed("fedtwin_ambulance", 22.22)
        conn.vehicletype.setSpeedFactor("fedtwin_ambulance", 1.20)
        conn.vehicletype.setAccel("fedtwin_ambulance", 3.0)
        conn.vehicletype.setDecel("fedtwin_ambulance", 4.5)
        conn.vehicletype.setLength("fedtwin_ambulance", 6.5)
        conn.vehicletype.setShapeClass("fedtwin_ambulance", "emergency")

        for r in planned_routes:
            aid = r["amb_id"]
            raw_edges = r["fedtwin_edges"] if use_fedtwin_route else r["static_edges"]
            clean_edges, n_fix = repair_edges_for_sumo(conn, raw_edges, vtype="fedtwin_ambulance")
            if len(clean_edges) < 2:
                fallback = conn.simulation.findRoute(raw_edges[0], raw_edges[-1], vType="fedtwin_ambulance")
                clean_edges = list(fallback.edges)
                n_fix += 1
            route_repairs[aid] = n_fix
            rid = f"route_{policy}_{aid}"
            conn.route.add(rid, clean_edges)
            conn.vehicle.add(
                vehID=aid,
                routeID=rid,
                typeID="fedtwin_ambulance",
                depart=str(DISPATCH_SEC),
                departLane="best",
                departSpeed="max",
            )

        for sim_t in range(BEGIN_SEC + 1, END_SEC + 1):
            conn.simulationStep()
            if sim_t < DISPATCH_SEC:
                continue

            live_vids = set(conn.vehicle.getIDList())
            live_ambs = [aid for aid in amb_ids if aid in live_vids]
            if sim_t > DISPATCH_SEC + 10 and not live_ambs:
                pass

            desired_tls: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
            for aid in live_ambs:
                try:
                    road_id = conn.vehicle.getRoadID(aid)
                    next_tls = conn.vehicle.getNextTLS(aid)
                except traci.TraCIException:
                    continue
                for tls_id, tls_idx, dist, _state in next_tls:
                    if dist <= PREEMPT_DIST_M:
                        amb_encountered_tls[aid].add(tls_id)
                        desired_tls[tls_id].append((aid, int(tls_idx), road_id))

            if enable_greenwave:
                # Apply green-wave preemption to all TLS within 150m of an active ambulance
                for tls_id, requests in desired_tls.items():
                    if tls_id not in orig_program:
                        orig_program[tls_id] = conn.trafficlight.getProgram(tls_id)
                    if tls_id not in tls_links_cache:
                        tls_links_cache[tls_id] = conn.trafficlight.getControlledLinks(tls_id)
                    links = tls_links_cache[tls_id]
                    state_chars = ["r"] * len(links)
                    for aid, tls_idx, cur_road in requests:
                        amb_preempted_tls[aid].add(tls_id)
                        if 0 <= tls_idx < len(state_chars):
                            state_chars[tls_idx] = "G"
                        for idx, conn_list in enumerate(links):
                            if any(from_lane.rsplit("_", 1)[0] == cur_road for from_lane, _, _ in conn_list):
                                state_chars[idx] = "G"
                    conn.trafficlight.setRedYellowGreenState(tls_id, "".join(state_chars))
                    active_preemptions.add(tls_id)

                # Restore fixed-time program once no ambulance remains within 150m
                released = [tid for tid in active_preemptions if tid not in desired_tls]
                for tid in released:
                    conn.trafficlight.setProgram(tid, orig_program[tid])
                    active_preemptions.remove(tid)

    finally:
        conn.close()

    trips = parse_tripinfo_with_wait(trip_out)
    trip_out.unlink(missing_ok=True)
    enc_counts = {aid: len(s) for aid, s in amb_encountered_tls.items()}
    pre_counts = {aid: len(s) for aid, s in amb_preempted_tls.items()}
    meta = {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "total_completed_trips": len(trips),
        "ambulances_completed": sum(1 for aid in amb_ids if aid in trips),
        "route_repairs": route_repairs,
    }
    print(
        f"  [Micro-TLS {policy:24s}] completed={len(trips)} | ambs={meta['ambulances_completed']}/6 | runtime={meta['runtime_s']}s",
        flush=True,
    )
    return trips, enc_counts, pre_counts, meta


def main() -> None:
    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    sumo_dir = PROJECT_ROOT / "data" / "sumo"

    tls_net = sumo_dir / "irbid_qasabah_tls.net.xml"
    n_tl_nodes = len(ET.parse(str(tls_net)).getroot().findall("tlLogic"))
    print(f"=== [Phase 7A] Microscopic Signalized Irbid Green-Wave Benchmark ({n_tl_nodes} TLS nodes) ===", flush=True)

    fed = np.load(processed_dir / "irbid_qasabah_fedgraph.npz")
    day5_path = processed_dir / "irbid_day5_incident.npz"
    with open(sumo_dir / "sumo_edge_mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)
    edge_id_to_idx = {str(k): int(v) for k, v in mapping["edge_id_to_graph_idx"].items()}
    idx_to_edge_id = {v: k for k, v in edge_id_to_idx.items()}

    cal_path = sumo_dir / "calibrated_edge_speeds.npy"
    base_speed_kph = np.load(cal_path).astype(np.float32) if cal_path.exists() else fed["edge_speed_kph"].astype(np.float32)

    engine = FedTwinEngine()
    planned_routes, inf_ms = compute_ambulance_routes(engine, fed, day5_path, base_speed_kph, idx_to_edge_id)
    sumo_bin = get_sumo_binary("sumo")

    policy_specs = [
        ("Static_FixedTLS", False, False),
        ("FedTwin_RouteOnly", True, False),
        ("FedTwin_Route_GreenWave", True, True),
    ]

    trips_by_pol: dict[str, dict[str, dict[str, Any]]] = {}
    enc_by_pol: dict[str, dict[str, int]] = {}
    pre_by_pol: dict[str, dict[str, int]] = {}
    meta_by_pol: dict[str, Any] = {}

    for pol, use_fed_rt, use_gw in policy_specs:
        trips, enc_c, pre_c, meta = run_microscopic_tls_policy(
            policy=pol,
            sumo_dir=sumo_dir,
            sumo_bin=sumo_bin,
            planned_routes=planned_routes,
            use_fedtwin_route=use_fed_rt,
            enable_greenwave=use_gw,
            seed=105,
            scale=0.75,
        )
        trips_by_pol[pol] = trips
        enc_by_pol[pol] = enc_c
        pre_by_pol[pol] = pre_c
        meta_by_pol[pol] = meta

    # Verify all 6 ambulances arrived under all 3 policies
    for pol in trips_by_pol:
        missing = [r["amb_id"] for r in planned_routes if r["amb_id"] not in trips_by_pol[pol]]
        if missing:
            raise RuntimeError(f"Policy {pol} did not complete ambulances: {missing}")

    corridors: list[dict[str, Any]] = []
    for r in planned_routes:
        aid = r["amb_id"]
        st = trips_by_pol["Static_FixedTLS"][aid]
        ro = trips_by_pol["FedTwin_RouteOnly"][aid]
        gw = trips_by_pol["FedTwin_Route_GreenWave"][aid]

        save_ro_s = st["duration"] - ro["duration"]
        save_gw_vs_ro_s = ro["duration"] - gw["duration"]
        save_gw_vs_st_s = st["duration"] - gw["duration"]
        wait_elim_s = ro["waitingTime"] - gw["waitingTime"]

        corridors.append({
            "amb_id": aid,
            "hospital_name": r["hospital_name"],
            "hospital_short": r["hospital_short"],
            "sector": r["sector"],
            "origin_name": r["origin_name"],
            "static_fixed_tls": {
                "duration_s": round(st["duration"], 1),
                "waiting_time_s": round(st["waitingTime"], 1),
                "time_loss_s": round(st["timeLoss"], 1),
                "route_length_m": round(st["routeLength"], 1),
                "tls_encountered": enc_by_pol["Static_FixedTLS"][aid],
            },
            "fedtwin_route_only": {
                "duration_s": round(ro["duration"], 1),
                "waiting_time_s": round(ro["waitingTime"], 1),
                "time_loss_s": round(ro["timeLoss"], 1),
                "route_length_m": round(ro["routeLength"], 1),
                "tls_encountered": enc_by_pol["FedTwin_RouteOnly"][aid],
            },
            "fedtwin_route_greenwave": {
                "duration_s": round(gw["duration"], 1),
                "waiting_time_s": round(gw["waitingTime"], 1),
                "time_loss_s": round(gw["timeLoss"], 1),
                "route_length_m": round(gw["routeLength"], 1),
                "tls_preempted_count": pre_by_pol["FedTwin_Route_GreenWave"][aid],
            },
            "route_only_saved_vs_static_s": round(save_ro_s, 1),
            "route_only_saved_vs_static_pct": round(100.0 * save_ro_s / max(st["duration"], 1e-6), 2),
            "greenwave_gain_vs_route_only_s": round(save_gw_vs_ro_s, 1),
            "greenwave_gain_vs_route_only_pct": round(100.0 * save_gw_vs_ro_s / max(ro["duration"], 1e-6), 2),
            "total_saved_vs_static_s": round(save_gw_vs_st_s, 1),
            "total_saved_vs_static_pct": round(100.0 * save_gw_vs_st_s / max(st["duration"], 1e-6), 2),
            "signal_wait_eliminated_vs_route_only_s": round(wait_elim_s, 1),
        })
        print(
            f"  {r['hospital_short']:18s} | Static={st['duration']:6.1f}s (wait {st['waitingTime']:4.1f}s) | "
            f"RouteOnly={ro['duration']:6.1f}s | Route+GW={gw['duration']:6.1f}s (wait {gw['waitingTime']:4.1f}s, "
            f"preempted={pre_by_pol['FedTwin_Route_GreenWave'][aid]}) | Total Saved={save_gw_vs_st_s:5.1f}s ({100.0*save_gw_vs_st_s/st['duration']:5.2f}%)",
            flush=True,
        )

    # Paired background civilian traffic cross-street spillover audit
    amb_set = {r["amb_id"] for r in planned_routes}
    common_bg = set.intersection(*(set(trips_by_pol[p].keys()) for p in trips_by_pol)) - amb_set
    bg_ids = sorted(
        vid for vid in common_bg
        if BG_DEPART_MIN <= trips_by_pol["Static_FixedTLS"][vid]["depart"] <= BG_DEPART_MAX
    )

    bg_stats: dict[str, Any] = {}
    for pol in trips_by_pol:
        durs = [trips_by_pol[pol][v]["duration"] for v in bg_ids]
        waits = [trips_by_pol[pol][v]["waitingTime"] for v in bg_ids]
        losses = [trips_by_pol[pol][v]["timeLoss"] for v in bg_ids]
        bg_stats[pol] = {
            "count": len(bg_ids),
            "mean_duration_s": round(float(np.mean(durs)), 2),
            "mean_waiting_time_s": round(float(np.mean(waits)), 2),
            "mean_time_loss_s": round(float(np.mean(losses)), 2),
        }

    ro_loss = bg_stats["FedTwin_RouteOnly"]["mean_time_loss_s"]
    gw_loss = bg_stats["FedTwin_Route_GreenWave"]["mean_time_loss_s"]
    st_loss = bg_stats["Static_FixedTLS"]["mean_time_loss_s"]
    bg_delta_vs_ro_s = round(gw_loss - ro_loss, 2)
    bg_delta_vs_st_s = round(gw_loss - st_loss, 2)

    out_payload = {
        "network": {
            "net_file": "data/sumo/irbid_qasabah_tls.net.xml",
            "installed_tls_count": n_tl_nodes,
            "tls_cycle_s": 90,
            "preempt_radius_m": PREEMPT_DIST_M,
            "simulation_window": "13:15-14:30 microscopic SUMO (0.75 scale, Day-5 13:30 incident onset)",
            "engine_inference_ms": inf_ms,
        },
        "run_metadata": meta_by_pol,
        "summary": {
            "mean_static_duration_s": round(float(np.mean([c["static_fixed_tls"]["duration_s"] for c in corridors])), 1),
            "mean_route_only_duration_s": round(float(np.mean([c["fedtwin_route_only"]["duration_s"] for c in corridors])), 1),
            "mean_greenwave_duration_s": round(float(np.mean([c["fedtwin_route_greenwave"]["duration_s"] for c in corridors])), 1),
            "mean_route_only_saved_vs_static_s": round(float(np.mean([c["route_only_saved_vs_static_s"] for c in corridors])), 1),
            "mean_route_only_saved_vs_static_pct": round(float(np.mean([c["route_only_saved_vs_static_pct"] for c in corridors])), 2),
            "mean_greenwave_gain_vs_route_only_s": round(float(np.mean([c["greenwave_gain_vs_route_only_s"] for c in corridors])), 1),
            "mean_greenwave_gain_vs_route_only_pct": round(float(np.mean([c["greenwave_gain_vs_route_only_pct"] for c in corridors])), 2),
            "mean_total_saved_vs_static_s": round(float(np.mean([c["total_saved_vs_static_s"] for c in corridors])), 1),
            "mean_total_saved_vs_static_pct": round(float(np.mean([c["total_saved_vs_static_pct"] for c in corridors])), 2),
            "max_total_saved_vs_static_s": round(float(np.max([c["total_saved_vs_static_s"] for c in corridors])), 1),
            "max_total_saved_vs_static_pct": round(float(np.max([c["total_saved_vs_static_pct"] for c in corridors])), 2),
            "mean_signal_wait_static_s": round(float(np.mean([c["static_fixed_tls"]["waiting_time_s"] for c in corridors])), 1),
            "mean_signal_wait_route_only_s": round(float(np.mean([c["fedtwin_route_only"]["waiting_time_s"] for c in corridors])), 1),
            "mean_signal_wait_greenwave_s": round(float(np.mean([c["fedtwin_route_greenwave"]["waiting_time_s"] for c in corridors])), 1),
        },
        "corridors": corridors,
        "civilian_cross_street_audit": {
            "paired_vehicle_count": len(bg_ids),
            "depart_window": "13:20-14:00",
            "policies": bg_stats,
            "greenwave_delta_time_loss_vs_route_only_s": bg_delta_vs_ro_s,
            "greenwave_delta_time_loss_vs_route_only_pct": round(100.0 * bg_delta_vs_ro_s / max(ro_loss, 1e-6), 2),
            "greenwave_delta_time_loss_vs_static_s": bg_delta_vs_st_s,
            "greenwave_delta_time_loss_vs_static_pct": round(100.0 * bg_delta_vs_st_s / max(st_loss, 1e-6), 2),
        },
    }

    out_path = PROJECT_ROOT / "outputs" / "results" / "phase7_greenwave_preemption.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()

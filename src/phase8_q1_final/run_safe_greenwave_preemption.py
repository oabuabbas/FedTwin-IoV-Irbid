"""Phase 8 Upgrade 1: Traffic-Safe Intergreen (3s Yellow + 1s All-Red) & Multi-Ambulance Priority Preemption."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import traci

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config
from src.phase2_digital_twin.sumo_utils import get_sumo_binary
from src.phase7_journal.run_greenwave_preemption import (
    BG_DEPART_MAX,
    BG_DEPART_MIN,
    BEGIN_SEC,
    DISPATCH_SEC,
    END_SEC,
    PREEMPT_DIST_M,
    compute_ambulance_routes,
    parse_tripinfo_with_wait,
    repair_edges_for_sumo,
)
from src.system.fedtwin_engine import FedTwinEngine


YELLOW_SEC = 3
ALL_RED_SEC = 1


def run_safe_tls_policy(
    policy: str,
    sumo_dir: Path,
    sumo_bin: str,
    planned_routes: list[dict[str, Any]],
    use_fedtwin_route: bool,
    enable_safe_greenwave: bool,
    seed: int = 105,
    scale: float = 0.75,
) -> tuple[dict[str, dict[str, Any]], dict[str, int], dict[str, int], dict[str, Any]]:
    """Run microscopic SUMO simulation with 3s Yellow + 1s All-Red Intergreen and priority tie-breaking."""
    trip_out = sumo_dir / f"tmp_p8_tripinfo_{policy}.xml"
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
        "--collision.action", "warn",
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

    tls_links_cache: dict[str, list[list[tuple[str, str, str]]]] = {}
    orig_program: dict[str, str] = {}
    tls_ctrl: dict[str, dict[str, Any]] = {}

    yellow_allred_transitions = 0
    conflict_arbitrations = 0
    total_collisions = 0
    amb_teleports = 0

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
            clean_edges, _ = repair_edges_for_sumo(conn, raw_edges, vtype="fedtwin_ambulance")
            if len(clean_edges) < 2:
                fb = conn.simulation.findRoute(raw_edges[0], raw_edges[-1], vType="fedtwin_ambulance")
                clean_edges = list(fb.edges)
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
            total_collisions += int(conn.simulation.getCollidingVehiclesNumber())
            teleported = set(conn.simulation.getStartingTeleportIDList())
            amb_teleports += len(teleported & amb_set)

            if sim_t < DISPATCH_SEC:
                continue

            live_vids = set(conn.vehicle.getIDList())
            live_ambs = [aid for aid in amb_ids if aid in live_vids]

            desired_tls: dict[str, list[tuple[float, str, int, str]]] = defaultdict(list)
            for aid in live_ambs:
                try:
                    road_id = conn.vehicle.getRoadID(aid)
                    next_tls = conn.vehicle.getNextTLS(aid)
                except traci.TraCIException:
                    continue
                for tls_id, tls_idx, dist, _state in next_tls:
                    if dist <= PREEMPT_DIST_M:
                        amb_encountered_tls[aid].add(tls_id)
                        desired_tls[tls_id].append((float(dist), aid, int(tls_idx), road_id))

            if enable_safe_greenwave:
                # 1) Process active preemption requests via deterministic tie-breaker + safe intergreen
                for tls_id, reqs in desired_tls.items():
                    if tls_id not in orig_program:
                        orig_program[tls_id] = conn.trafficlight.getProgram(tls_id)
                    if tls_id not in tls_links_cache:
                        tls_links_cache[tls_id] = conn.trafficlight.getControlledLinks(tls_id)
                    links = tls_links_cache[tls_id]
                    n_links = len(links)

                    # Build approach green index sets per requesting ambulance
                    reqs_sorted = sorted(reqs, key=lambda x: (x[0], x[1]))  # (dist, amb_id)
                    amb_green_sets: dict[str, set[int]] = {}
                    for _dist, aid, tls_idx, cur_road in reqs_sorted:
                        s_idx: set[int] = set()
                        if 0 <= tls_idx < n_links:
                            s_idx.add(tls_idx)
                        for idx, conn_list in enumerate(links):
                            if any(from_lane.rsplit("_", 1)[0] == cur_road for from_lane, _, _ in conn_list):
                                s_idx.add(idx)
                        amb_green_sets[aid] = s_idx

                    winner_aid = reqs_sorted[0][1]
                    target_green = amb_green_sets[winner_aid]

                    # Detect conflicting approaches and grant same-approach platoons if fully compatible
                    unique_sets = {frozenset(s) for s in amb_green_sets.values()}
                    if len(unique_sets) > 1:
                        conflict_arbitrations += 1

                    amb_preempted_tls[winner_aid].add(tls_id)
                    ctrl = tls_ctrl.get(tls_id)

                    if ctrl is None or ctrl["mode"] == "NORMAL" or ctrl["target_green"] != target_green:
                        cur_state = conn.trafficlight.getRedYellowGreenState(tls_id)
                        need_clear = any(
                            (i < len(cur_state)) and (cur_state[i] in ("G", "g")) and (i not in target_green)
                            for i in range(n_links)
                        )
                        if need_clear:
                            y_chars = [
                                ("y" if (cur_state[i] in ("G", "g") and i not in target_green) else cur_state[i])
                                for i in range(n_links)
                            ]
                            tls_ctrl[tls_id] = {
                                "mode": "YELLOW_CLEAR",
                                "timer": YELLOW_SEC,
                                "yellow_state": "".join(y_chars),
                                "target_green": set(target_green),
                            }
                            yellow_allred_transitions += 1
                        else:
                            g_chars = [("G" if i in target_green else "r") for i in range(n_links)]
                            tls_ctrl[tls_id] = {
                                "mode": "PREEMPT_GREEN",
                                "timer": 0,
                                "yellow_state": "",
                                "target_green": set(target_green),
                            }
                            conn.trafficlight.setRedYellowGreenState(tls_id, "".join(g_chars))
                            continue

                    ctrl = tls_ctrl[tls_id]
                    if ctrl["mode"] == "YELLOW_CLEAR":
                        conn.trafficlight.setRedYellowGreenState(tls_id, ctrl["yellow_state"])
                        ctrl["timer"] -= 1
                        if ctrl["timer"] <= 0:
                            ctrl["mode"] = "ALL_RED"
                            ctrl["timer"] = ALL_RED_SEC
                    elif ctrl["mode"] == "ALL_RED":
                        conn.trafficlight.setRedYellowGreenState(tls_id, "r" * n_links)
                        ctrl["timer"] -= 1
                        if ctrl["timer"] <= 0:
                            ctrl["mode"] = "PREEMPT_GREEN"
                    elif ctrl["mode"] == "PREEMPT_GREEN":
                        g_chars = [("G" if i in ctrl["target_green"] else "r") for i in range(n_links)]
                        conn.trafficlight.setRedYellowGreenState(tls_id, "".join(g_chars))

                # 2) Restore normal program on cleared TLS
                for tls_id in list(tls_ctrl.keys()):
                    if tls_id not in desired_tls and tls_ctrl[tls_id]["mode"] != "NORMAL":
                        conn.trafficlight.setProgram(tls_id, orig_program[tls_id])
                        tls_ctrl[tls_id]["mode"] = "NORMAL"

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
        "yellow_allred_transitions": yellow_allred_transitions,
        "conflict_arbitrations": conflict_arbitrations,
        "collisions_detected": total_collisions,
        "ambulance_teleports": amb_teleports,
    }
    print(
        f"  [Safe-TLS {policy:24s}] completed={len(trips)} | ambs={meta['ambulances_completed']}/6 | "
        f"Y+AR={yellow_allred_transitions} | Coll={total_collisions}",
        flush=True,
    )
    return trips, enc_counts, pre_counts, meta


def find_conflict_intersection_routes(sumo_dir: Path, sumo_bin: str) -> dict[str, Any]:
    """Identify a real 4-way signalized junction on Irbid net and construct two perpendicular ambulance paths."""
    net_root = ET.parse(str(sumo_dir / "irbid_qasabah_tls.net.xml")).getroot()
    edge_lens: dict[str, float] = {}
    edge_from_to: dict[str, tuple[str, str]] = {}
    in_edges_by_junc: dict[str, list[str]] = defaultdict(list)
    out_edges_by_junc: dict[str, list[str]] = defaultdict(list)

    for e in net_root.findall("edge"):
        eid = e.get("id", "")
        if eid.startswith(":"):
            continue
        frm, to = e.get("from", ""), e.get("to", "")
        lanes = e.findall("lane")
        if not lanes:
            continue
        elen = float(lanes[0].get("length", "0"))
        edge_from_to[eid] = (frm, to)
        edge_lens[eid] = elen
        in_edges_by_junc[to].append(eid)
        out_edges_by_junc[frm].append(eid)

    tl_ids = [t.get("id") for t in net_root.findall("tlLogic")]
    best_pair = None

    # Use a fast headless SUMO helper session to validate route connectivity through candidate TLS
    traci.start([
        sumo_bin, "-n", str(sumo_dir / "irbid_qasabah_tls.net.xml"),
        "--begin", "0", "--end", "10", "--no-warnings", "true", "--no-step-log", "true"
    ], label="finder")
    conn = traci.getConnection("finder")
    try:
        conn.vehicletype.copy("DEFAULT_VEHTYPE", "fedtwin_ambulance")
        conn.vehicletype.setVehicleClass("fedtwin_ambulance", "emergency")
        for tid in tl_ids:
            ins = in_edges_by_junc.get(tid, [])
            outs = out_edges_by_junc.get(tid, [])
            if len(ins) < 3 or len(outs) < 3:
                continue
            links = conn.trafficlight.getControlledLinks(tid)
            states = set()
            for prog in conn.trafficlight.getAllProgramLogics(tid):
                for ph in prog.phases:
                    states.add(ph.state)
            # Find two incoming edges that do NOT share green simultaneously
            app_indices: dict[str, set[int]] = defaultdict(set)
            for idx, clist in enumerate(links):
                for fl, _tl, _vl in clist:
                    fe = fl.rsplit("_", 1)[0]
                    if fe in ins:
                        app_indices[fe].add(idx)

            cand_edges = list(app_indices.keys())
            found = False
            for i in range(len(cand_edges)):
                for j in range(i + 1, len(cand_edges)):
                    e1, e2 = cand_edges[i], cand_edges[j]
                    # Check they belong to different phases (conflicting!)
                    idx1, idx2 = next(iter(app_indices[e1])), next(iter(app_indices[e2]))
                    if any(s[idx1] in ("G", "g") and s[idx2] in ("G", "g") for s in states):
                        continue
                    # Pick upstream origin 2 edges back and downstream dest 2 edges forward
                    u1_j = edge_from_to[e1][0]
                    u2_j = edge_from_to[e2][0]
                    prev1 = [pe for pe in in_edges_by_junc.get(u1_j, []) if edge_from_to[pe][0] != tid]
                    prev2 = [pe for pe in in_edges_by_junc.get(u2_j, []) if edge_from_to[pe][0] != tid]
                    nxt1 = [ne for ne in outs if edge_from_to[ne][1] != u1_j]
                    nxt2 = [ne for ne in outs if edge_from_to[ne][1] != u2_j]
                    if not (prev1 and prev2 and nxt1 and nxt2):
                        continue
                    o1, o2 = prev1[0], prev2[0]
                    # Extend one more edge downstream for clean departure & clearing
                    d1_pool = [de for de in out_edges_by_junc.get(edge_from_to[nxt1[0]][1], []) if de != e1]
                    d2_pool = [de for de in out_edges_by_junc.get(edge_from_to[nxt2[0]][1], []) if de != e2]
                    d1 = d1_pool[0] if d1_pool else nxt1[0]
                    d2 = d2_pool[0] if d2_pool else nxt2[0]
                    r1 = conn.simulation.findRoute(o1, d1, vType="fedtwin_ambulance")
                    r2 = conn.simulation.findRoute(o2, d2, vType="fedtwin_ambulance")
                    if e1 in r1.edges and e2 in r2.edges and len(r1.edges) >= 3 and len(r2.edges) >= 3:
                        best_pair = {
                            "tls_id": tid,
                            "routes": [
                                {"amb_id": "conf_amb_A", "edges": list(r1.edges), "depart": DISPATCH_SEC},
                                {"amb_id": "conf_amb_B", "edges": list(r2.edges), "depart": DISPATCH_SEC + 2},
                            ],
                        }
                        found = True
                        break
                if found:
                    break
            if found:
                break
    finally:
        conn.close()

    if best_pair is None:
        raise RuntimeError("Could not locate a 4-way conflicting TLS pair on irbid_qasabah_tls.net.xml")
    return best_pair


def run_simultaneous_conflict_stress_test(sumo_dir: Path, sumo_bin: str) -> dict[str, Any]:
    """Verify deterministic priority arbitration + 3s Yellow + 1s All-Red on two perpendicular ambulances."""
    spec = find_conflict_intersection_routes(sumo_dir, sumo_bin)
    routes = spec["routes"]
    print(f"\n=== [Phase 8.1B] Simultaneous Perpendicular Conflict Stress Test at TLS '{spec['tls_id']}' ===", flush=True)

    results: dict[str, Any] = {"intersection_tls_id": spec["tls_id"]}
    for mode_name, enable_gw in [("FixedTLS_Conflict", False), ("Safe_GreenWave_Conflict", True)]:
        trip_out = sumo_dir / f"tmp_p8_conflict_{mode_name}.xml"
        trip_out.unlink(missing_ok=True)
        cmd = [
            sumo_bin,
            "-n", str(sumo_dir / "irbid_qasabah_tls.net.xml"),
            "-r", str(sumo_dir / "irbid_qasabah.rou.xml"),
            "-a", str(sumo_dir / "incident_day5_vss.add.xml"),
            "--begin", str(DISPATCH_SEC - 300),
            "--end", str(DISPATCH_SEC + 600),
            "--scale", "0.75",
            "--seed", "105",
            "--collision.action", "warn",
            "--no-warnings", "true",
            "--no-step-log", "true",
            "--tripinfo-output", str(trip_out),
        ]
        traci.start(cmd, label=mode_name)
        conn = traci.getConnection(mode_name)
        amb_ids = [r["amb_id"] for r in routes]
        tls_links_cache: dict[str, list[list[tuple[str, str, str]]]] = {}
        orig_prog: dict[str, str] = {}
        tls_ctrl: dict[str, dict[str, Any]] = {}
        y_ar_count = 0
        arb_ticks = 0
        colls = 0

        try:
            conn.vehicletype.copy("DEFAULT_VEHTYPE", "fedtwin_ambulance")
            conn.vehicletype.setVehicleClass("fedtwin_ambulance", "emergency")
            conn.vehicletype.setMaxSpeed("fedtwin_ambulance", 22.22)
            conn.vehicletype.setSpeedFactor("fedtwin_ambulance", 1.20)
            for r in routes:
                rid = f"croute_{r['amb_id']}"
                conn.route.add(rid, r["edges"])
                conn.vehicle.add(
                    vehID=r["amb_id"], routeID=rid, typeID="fedtwin_ambulance",
                    depart=str(r["depart"]), departLane="best", departSpeed="max",
                )

            for sim_t in range(DISPATCH_SEC - 299, DISPATCH_SEC + 601):
                conn.simulationStep()
                colls += int(conn.simulation.getCollidingVehiclesNumber())
                if not enable_gw or sim_t < DISPATCH_SEC:
                    continue
                live = set(conn.vehicle.getIDList())
                desired_tls: dict[str, list[tuple[float, str, int, str]]] = defaultdict(list)
                for aid in amb_ids:
                    if aid not in live:
                        continue
                    try:
                        cur_r = conn.vehicle.getRoadID(aid)
                        for tid, tidx, dist, _st in conn.vehicle.getNextTLS(aid):
                            if dist <= PREEMPT_DIST_M:
                                desired_tls[tid].append((float(dist), aid, int(tidx), cur_r))
                    except traci.TraCIException:
                        continue

                for tid, reqs in desired_tls.items():
                    if tid not in orig_prog:
                        orig_prog[tid] = conn.trafficlight.getProgram(tid)
                    if tid not in tls_links_cache:
                        tls_links_cache[tid] = conn.trafficlight.getControlledLinks(tid)
                    links = tls_links_cache[tid]
                    n_links = len(links)
                    reqs_sorted = sorted(reqs, key=lambda x: (x[0], x[1]))
                    amb_sets: dict[str, set[int]] = {}
                    for _d, aid, tidx, cr in reqs_sorted:
                        s = {tidx} if 0 <= tidx < n_links else set()
                        for i, cl in enumerate(links):
                            if any(fl.rsplit("_", 1)[0] == cr for fl, _, _ in cl):
                                s.add(i)
                        amb_sets[aid] = s
                    if len({frozenset(s) for s in amb_sets.values()}) > 1:
                        arb_ticks += 1
                    winner = reqs_sorted[0][1]
                    tgt = amb_sets[winner]
                    ctrl = tls_ctrl.get(tid)
                    if ctrl is None or ctrl["mode"] == "NORMAL" or ctrl["target_green"] != tgt:
                        cur_s = conn.trafficlight.getRedYellowGreenState(tid)
                        if any(i < len(cur_s) and cur_s[i] in ("G", "g") and i not in tgt for i in range(n_links)):
                            y_c = [("y" if (cur_s[i] in ("G", "g") and i not in tgt) else cur_s[i]) for i in range(n_links)]
                            tls_ctrl[tid] = {"mode": "YELLOW_CLEAR", "timer": YELLOW_SEC, "yellow_state": "".join(y_c), "target_green": set(tgt)}
                            y_ar_count += 1
                        else:
                            tls_ctrl[tid] = {"mode": "PREEMPT_GREEN", "timer": 0, "yellow_state": "", "target_green": set(tgt)}
                            conn.trafficlight.setRedYellowGreenState(tid, "".join("G" if i in tgt else "r" for i in range(n_links)))
                            continue
                    ctrl = tls_ctrl[tid]
                    if ctrl["mode"] == "YELLOW_CLEAR":
                        conn.trafficlight.setRedYellowGreenState(tid, ctrl["yellow_state"])
                        ctrl["timer"] -= 1
                        if ctrl["timer"] <= 0:
                            ctrl["mode"] = "ALL_RED"
                            ctrl["timer"] = ALL_RED_SEC
                    elif ctrl["mode"] == "ALL_RED":
                        conn.trafficlight.setRedYellowGreenState(tid, "r" * n_links)
                        ctrl["timer"] -= 1
                        if ctrl["timer"] <= 0:
                            ctrl["mode"] = "PREEMPT_GREEN"
                    elif ctrl["mode"] == "PREEMPT_GREEN":
                        conn.trafficlight.setRedYellowGreenState(tid, "".join("G" if i in ctrl["target_green"] else "r" for i in range(n_links)))

                for tid in list(tls_ctrl.keys()):
                    if tid not in desired_tls and tls_ctrl[tid]["mode"] != "NORMAL":
                        conn.trafficlight.setProgram(tid, orig_prog[tid])
                        tls_ctrl[tid]["mode"] = "NORMAL"
        finally:
            conn.close()

        trips = parse_tripinfo_with_wait(trip_out)
        trip_out.unlink(missing_ok=True)
        results[mode_name] = {
            aid: {
                "duration_s": round(trips[aid]["duration"], 1),
                "waiting_time_s": round(trips[aid]["waitingTime"], 1),
                "route_length_m": round(trips[aid]["routeLength"], 1),
            }
            for aid in amb_ids
        }
        results[mode_name]["conflict_arbitration_ticks"] = arb_ticks
        results[mode_name]["yellow_allred_transitions"] = y_ar_count
        results[mode_name]["collisions"] = colls
        print(
            f"  [{mode_name:24s}] A={trips['conf_amb_A']['duration']:.1f}s (wait {trips['conf_amb_A']['waitingTime']:.1f}s) | "
            f"B={trips['conf_amb_B']['duration']:.1f}s (wait {trips['conf_amb_B']['waitingTime']:.1f}s) | "
            f"ArbTicks={arb_ticks} | Y+AR={y_ar_count} | Coll={colls}",
            flush=True,
        )

    return results


def main() -> None:
    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    sumo_dir = PROJECT_ROOT / "data" / "sumo"

    tls_net = sumo_dir / "irbid_qasabah_tls.net.xml"
    n_tl_nodes = len(ET.parse(str(tls_net)).getroot().findall("tlLogic"))
    print(f"=== [Phase 8.1A] Traffic-Safe Intergreen (3s Y + 1s AR) Green-Wave Benchmark ({n_tl_nodes} TLS) ===", flush=True)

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
        ("FedTwin_Safe_GreenWave", True, True),
    ]

    trips_by_pol: dict[str, dict[str, dict[str, Any]]] = {}
    enc_by_pol: dict[str, dict[str, int]] = {}
    pre_by_pol: dict[str, dict[str, int]] = {}
    meta_by_pol: dict[str, Any] = {}

    for pol, use_fed_rt, use_gw in policy_specs:
        trips, enc_c, pre_c, meta = run_safe_tls_policy(
            policy=pol,
            sumo_dir=sumo_dir,
            sumo_bin=sumo_bin,
            planned_routes=planned_routes,
            use_fedtwin_route=use_fed_rt,
            enable_safe_greenwave=use_gw,
            seed=105,
            scale=0.75,
        )
        trips_by_pol[pol] = trips
        enc_by_pol[pol] = enc_c
        pre_by_pol[pol] = pre_c
        meta_by_pol[pol] = meta

    for pol in trips_by_pol:
        missing = [r["amb_id"] for r in planned_routes if r["amb_id"] not in trips_by_pol[pol]]
        if missing:
            raise RuntimeError(f"Policy {pol} did not complete ambulances: {missing}")

    corridors: list[dict[str, Any]] = []
    for r in planned_routes:
        aid = r["amb_id"]
        st = trips_by_pol["Static_FixedTLS"][aid]
        ro = trips_by_pol["FedTwin_RouteOnly"][aid]
        gw = trips_by_pol["FedTwin_Safe_GreenWave"][aid]

        save_ro_s = st["duration"] - ro["duration"]
        save_gw_vs_ro_s = ro["duration"] - gw["duration"]
        save_gw_vs_st_s = st["duration"] - gw["duration"]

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
            "fedtwin_safe_greenwave": {
                "duration_s": round(gw["duration"], 1),
                "waiting_time_s": round(gw["waitingTime"], 1),
                "time_loss_s": round(gw["timeLoss"], 1),
                "route_length_m": round(gw["routeLength"], 1),
                "tls_preempted_count": pre_by_pol["FedTwin_Safe_GreenWave"][aid],
            },
            "route_only_saved_vs_static_s": round(save_ro_s, 1),
            "route_only_saved_vs_static_pct": round(100.0 * save_ro_s / max(st["duration"], 1e-6), 2),
            "greenwave_gain_vs_route_only_s": round(save_gw_vs_ro_s, 1),
            "greenwave_gain_vs_route_only_pct": round(100.0 * save_gw_vs_ro_s / max(ro["duration"], 1e-6), 2),
            "total_saved_vs_static_s": round(save_gw_vs_st_s, 1),
            "total_saved_vs_static_pct": round(100.0 * save_gw_vs_st_s / max(st["duration"], 1e-6), 2),
        })
        print(
            f"  {r['hospital_short']:18s} | Static={st['duration']:6.1f}s (wait {st['waitingTime']:4.1f}s) | "
            f"RouteOnly={ro['duration']:6.1f}s | Safe-GW={gw['duration']:6.1f}s (wait {gw['waitingTime']:4.1f}s, "
            f"pre={pre_by_pol['FedTwin_Safe_GreenWave'][aid]}) | Total Saved={save_gw_vs_st_s:6.1f}s ({100.0*save_gw_vs_st_s/st['duration']:5.2f}%)",
            flush=True,
        )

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
    gw_loss = bg_stats["FedTwin_Safe_GreenWave"]["mean_time_loss_s"]
    st_loss = bg_stats["Static_FixedTLS"]["mean_time_loss_s"]

    conflict_test = run_simultaneous_conflict_stress_test(sumo_dir, sumo_bin)

    out_payload = {
        "safety_protocol": {
            "yellow_clearance_s": YELLOW_SEC,
            "all_red_clearance_s": ALL_RED_SEC,
            "intergreen_total_s": YELLOW_SEC + ALL_RED_SEC,
            "preempt_radius_m": PREEMPT_DIST_M,
            "tie_breaker": "Deterministic nearest-to-stopline (distance_m, amb_id)",
            "installed_tls_count": n_tl_nodes,
            "engine_inference_ms": inf_ms,
        },
        "run_metadata": meta_by_pol,
        "summary": {
            "mean_static_duration_s": round(float(np.mean([c["static_fixed_tls"]["duration_s"] for c in corridors])), 1),
            "mean_route_only_duration_s": round(float(np.mean([c["fedtwin_route_only"]["duration_s"] for c in corridors])), 1),
            "mean_safe_greenwave_duration_s": round(float(np.mean([c["fedtwin_safe_greenwave"]["duration_s"] for c in corridors])), 1),
            "mean_total_saved_vs_static_s": round(float(np.mean([c["total_saved_vs_static_s"] for c in corridors])), 1),
            "mean_total_saved_vs_static_pct": round(float(np.mean([c["total_saved_vs_static_pct"] for c in corridors])), 2),
            "mean_greenwave_gain_vs_route_only_s": round(float(np.mean([c["greenwave_gain_vs_route_only_s"] for c in corridors])), 1),
            "mean_greenwave_gain_vs_route_only_pct": round(float(np.mean([c["greenwave_gain_vs_route_only_pct"] for c in corridors])), 2),
            "max_total_saved_vs_static_s": round(float(np.max([c["total_saved_vs_static_s"] for c in corridors])), 1),
            "max_total_saved_vs_static_pct": round(float(np.max([c["total_saved_vs_static_pct"] for c in corridors])), 2),
            "mean_signal_wait_static_s": round(float(np.mean([c["static_fixed_tls"]["waiting_time_s"] for c in corridors])), 1),
            "mean_signal_wait_route_only_s": round(float(np.mean([c["fedtwin_route_only"]["waiting_time_s"] for c in corridors])), 1),
            "mean_signal_wait_safe_greenwave_s": round(float(np.mean([c["fedtwin_safe_greenwave"]["waiting_time_s"] for c in corridors])), 1),
        },
        "corridors": corridors,
        "civilian_cross_street_audit": {
            "paired_vehicle_count": len(bg_ids),
            "depart_window": "13:20-14:00",
            "policies": bg_stats,
            "greenwave_delta_time_loss_vs_route_only_s": round(gw_loss - ro_loss, 2),
            "greenwave_delta_time_loss_vs_route_only_pct": round(100.0 * (gw_loss - ro_loss) / max(ro_loss, 1e-6), 2),
            "greenwave_delta_time_loss_vs_static_s": round(gw_loss - st_loss, 2),
            "greenwave_delta_time_loss_vs_static_pct": round(100.0 * (gw_loss - st_loss) / max(st_loss, 1e-6), 2),
        },
        "simultaneous_conflict_stress_test": conflict_test,
    }

    out_path = PROJECT_ROOT / "outputs" / "results" / "phase8_safe_greenwave.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()

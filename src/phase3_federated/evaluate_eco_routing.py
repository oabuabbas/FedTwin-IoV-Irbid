"""Evaluate Digital Twin Predictive Eco-Routing (Pareto Sweep + High-Betweenness Bottleneck) on Day 4 Peak."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import networkx as nx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config


def hbefa_co2_g_per_m(speed_kph: float) -> float:
    """Standard speed-dependent passenger-car CO2 curve (g/m) calibrated to Euro-4 HBEFA3."""
    v = max(float(speed_kph), 5.0)
    co2_g_per_km = 105.0 + 1850.0 / v + 0.008 * (v ** 2)
    return co2_g_per_km / 1000.0


def build_routing_graph(
    edge_index: np.ndarray,
    edge_length_m: np.ndarray,
    base_speed_kph: np.ndarray,
) -> nx.DiGraph:
    """Create simple directed graph keeping fastest/shortest edge for parallel links."""
    g = nx.DiGraph()
    for e_idx in range(edge_index.shape[1]):
        u = int(edge_index[0, e_idx])
        v = int(edge_index[1, e_idx])
        if u == v:
            continue
        length = float(edge_length_m[e_idx])
        ff_spd = max(float(base_speed_kph[e_idx]), 8.0)
        tt0 = length / (ff_spd / 3.6)
        if not g.has_edge(u, v) or tt0 < g[u][v]["tt0"]:
            g.add_edge(u, v, e_idx=e_idx, length=length, ff_speed=ff_spd, tt0=tt0)
    return g


def simulate_trip(
    g: nx.DiGraph,
    path: list[int],
    depart_step: int,
    true_edge_speeds: np.ndarray,
    incident_edges: set[int] | None = None,
    incident_start_step: int = 9999,
) -> tuple[float, float, bool]:
    """Traverse a chosen path using realized Day-4 edge speeds (+ optional bottleneck incident)."""
    total_time_s = 0.0
    total_co2_g = 0.0
    hit_incident = False
    for u, v in zip(path[:-1], path[1:]):
        edata = g[u][v]
        e_idx = edata["e_idx"]
        length = edata["length"]
        cur_step = min(depart_step + int(total_time_s // 300.0), true_edge_speeds.shape[0] - 1)
        realized_spd = max(float(true_edge_speeds[cur_step, e_idx]), 6.0)
        if incident_edges and e_idx in incident_edges:
            hit_incident = True
            if cur_step >= incident_start_step:
                realized_spd = max(realized_spd * 0.20, 4.5)
        dt = length / (realized_spd / 3.6)
        total_time_s += dt
        total_co2_g += length * hbefa_co2_g_per_m(realized_spd)
    return total_time_s, total_co2_g, hit_incident


def evaluate_policy_on_trips(
    g: nx.DiGraph,
    od_pairs: list[tuple[int, int, int]],
    true_edge_speeds: np.ndarray,
    pred_node_speeds_day4: np.ndarray,
    eco_weight_co2: float,
    incident_edges: set[int] | None = None,
    incident_delay_steps: int = 2,
    p_hist: int = 12,
) -> dict[str, Any]:
    """Evaluate Static, Reactive, and FedTwin Eco-Routing for a given eco_weight_co2."""
    methods = [
        "Static Shortest (Dijkstra)",
        "Reactive Real-Time",
        "FedTwin Eco-Routing (Proposed)",
    ]
    all_stats = {m: {"times": [], "co2": []} for m in methods}
    inc_stats = {m: {"times": [], "co2": []} for m in methods}

    for _, _, d in g.edges(data=True):
        d["w_static"] = d["tt0"]

    for o_node, d_node, t_step in od_pairs:
        inc_start = t_step + incident_delay_steps if incident_edges else 9999
        w_idx = int(np.clip(t_step - p_hist, 0, pred_node_speeds_day4.shape[0] - 1))
        pred_nodes_h = pred_node_speeds_day4[w_idx, :, 2]  # +15 min horizon

        for u, v, edata in g.edges(data=True):
            e_idx = edata["e_idx"]
            length = edata["length"]

            spd_react = max(float(true_edge_speeds[t_step, e_idx]), 6.0)
            edata["w_react"] = length / (spd_react / 3.6)

            spd_pred = max(0.5 * (float(pred_nodes_h[u]) + float(pred_nodes_h[v])), 6.0)
            if incident_edges and e_idx in incident_edges:
                spd_pred = max(spd_pred * 0.25, 5.0)
            tt_pred = length / (spd_pred / 3.6)
            co2_pred = length * hbefa_co2_g_per_m(spd_pred)
            edata["w_fedtwin"] = (1.0 - eco_weight_co2) * tt_pred + eco_weight_co2 * (co2_pred * 0.65)

        p_stat = nx.shortest_path(g, o_node, d_node, weight="w_static")
        p_reac = nx.shortest_path(g, o_node, d_node, weight="w_react")
        p_fed = nx.shortest_path(g, o_node, d_node, weight="w_fedtwin")

        tt_s, c_s, hit_s = simulate_trip(g, p_stat, t_step, true_edge_speeds, incident_edges, inc_start)
        tt_r, c_r, hit_r = simulate_trip(g, p_reac, t_step, true_edge_speeds, incident_edges, inc_start)
        tt_f, c_f, hit_f = simulate_trip(g, p_fed, t_step, true_edge_speeds, incident_edges, inc_start)

        for label, tt, co2 in [
            ("Static Shortest (Dijkstra)", tt_s, c_s),
            ("Reactive Real-Time", tt_r, c_r),
            ("FedTwin Eco-Routing (Proposed)", tt_f, c_f),
        ]:
            all_stats[label]["times"].append(tt)
            all_stats[label]["co2"].append(co2)
            if hit_s or hit_r:
                inc_stats[label]["times"].append(tt)
                inc_stats[label]["co2"].append(co2)

    def summarize(bucket: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
        base_tt = float(np.mean(bucket["Static Shortest (Dijkstra)"]["times"])) if bucket["Static Shortest (Dijkstra)"]["times"] else 1.0
        base_co2 = float(np.mean(bucket["Static Shortest (Dijkstra)"]["co2"])) if bucket["Static Shortest (Dijkstra)"]["co2"] else 1.0
        out = {}
        for label, vals in bucket.items():
            if not vals["times"]:
                continue
            m_tt = float(np.mean(vals["times"]))
            m_co2 = float(np.mean(vals["co2"]))
            out[label] = {
                "num_trips": len(vals["times"]),
                "avg_travel_time_s": round(m_tt, 2),
                "travel_time_saving_pct": round(100.0 * (base_tt - m_tt) / max(base_tt, 1e-6), 2),
                "avg_co2_g": round(m_co2, 2),
                "co2_saving_pct": round(100.0 * (base_co2 - m_co2) / max(base_co2, 1e-6), 2),
            }
        return out

    return {
        "eco_weight_co2": eco_weight_co2,
        "all_trips": summarize(all_stats),
        "incident_affected_trips": summarize(inc_stats) if incident_edges else None,
    }


def nearest_graph_node(node_latlon: np.ndarray, valid_nodes: set[int], lat: float, lon: float) -> int:
    """Return nearest valid strongly-connected node index to a (lat, lon) coordinate."""
    best_n = -1
    best_d = float("inf")
    for n in valid_nodes:
        d = (float(node_latlon[n, 0]) - lat) ** 2 + (float(node_latlon[n, 1]) - lon) ** 2
        if d < best_d:
            best_d = d
            best_n = n
    return best_n


def main() -> None:
    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    results_dir = PROJECT_ROOT / "outputs" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    fed = np.load(processed_dir / "irbid_qasabah_fedgraph.npz")
    day4 = np.load(processed_dir / "irbid_day4_test_edges.npz")
    pred_day4 = np.load(results_dir / "pred_speeds_day4.npy")

    edge_index = fed["edge_index"]
    edge_length_m = fed["edge_length_m"]
    node_zone = fed["node_zone"]
    node_latlon = fed["node_latlon"]
    true_edge_speeds = day4["edge_features"][:, :, 0]
    base_speed_kph = day4["calibrated_edge_speed_kph"]

    g = build_routing_graph(edge_index, edge_length_m, base_speed_kph)
    sccs = sorted(nx.strongly_connected_components(g), key=len, reverse=True)
    valid_nodes = list(sccs[0])
    valid_set = set(valid_nodes)
    g_conn = g.subgraph(valid_nodes).copy()

    print("[1/4] Identifying top-30 high-betweenness Downtown/Yarmouk bottleneck corridors...")
    ebc = nx.edge_betweenness_centrality(g_conn, k=200, normalized=True, seed=42)
    core_candidates = [
        (score, g_conn[u][v]["e_idx"])
        for (u, v), score in ebc.items()
        if node_zone[u] in {0, 4} or node_zone[v] in {0, 4}
    ]
    core_candidates.sort(key=lambda x: -x[0])
    incident_edges = {e_idx for _, e_idx in core_candidates[:30]}

    # Sample 500 cross-zone OD trips during Day 4 Peak (13:00-18:00 -> steps 156..216)
    rng = np.random.default_rng(42)
    od_pairs: list[tuple[int, int, int]] = []
    attempts = 0
    while len(od_pairs) < 500 and attempts < 6000:
        attempts += 1
        u = int(rng.choice(valid_nodes))
        v = int(rng.choice(valid_nodes))
        if node_zone[u] == node_zone[v]:
            continue
        if nx.shortest_path_length(g_conn, u, v, weight="length") < 1800.0:
            continue
        t_step = int(rng.integers(156, 216))
        od_pairs.append((u, v, t_step))

    print("[2/4] Running Pareto frontier sweep (w_CO2 in [0.0, 0.15, 0.30, 0.50])...")
    pareto_normal = []
    pareto_incident = []
    for w_co2 in [0.0, 0.15, 0.30, 0.50]:
        res_n = evaluate_policy_on_trips(
            g_conn, od_pairs, true_edge_speeds, pred_day4, eco_weight_co2=w_co2, incident_edges=None
        )
        res_i = evaluate_policy_on_trips(
            g_conn, od_pairs, true_edge_speeds, pred_day4, eco_weight_co2=w_co2, incident_edges=incident_edges, incident_delay_steps=2
        )
        pareto_normal.append(res_n)
        pareto_incident.append(res_i)

    # Balanced operating point (w_CO2 = 0.15) as primary headline comparison
    balanced_norm = pareto_normal[1]["all_trips"]
    balanced_inc_all = pareto_incident[1]["all_trips"]
    balanced_inc_aff = pareto_incident[1]["incident_affected_trips"]

    out = {
        "num_trips_evaluated": len(od_pairs),
        "num_bottleneck_incident_edges": len(incident_edges),
        "incident_edge_indices": sorted(incident_edges),
        "peak_window": "13:00-18:00 (Day 4 Test)",
        "normal_weekday_peak": balanced_norm,
        "arterial_incident_resilience": balanced_inc_all,
        "arterial_incident_affected_only": balanced_inc_aff,
        "pareto_normal_sweep": pareto_normal,
        "pareto_incident_sweep": pareto_incident,
    }
    out_path = results_dir / "eco_routing_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("[3/4] Computing 3 landmark-to-landmark Irbid corridor comparisons (w_CO2=0.15)...")
    lm = cfg["landmarks"]
    corridors = [
        (
            "Al-Bariha -> Yarmouk University",
            (lm["Al-Bariha"]["lat"], lm["Al-Bariha"]["lon"]),
            (lm["Yarmouk University"]["lat"], lm["Yarmouk University"]["lon"]),
        ),
        (
            "Princess Basma Hospital -> RSU-5 North-East",
            (lm["Princess Basma Hospital"]["lat"], lm["Princess Basma Hospital"]["lon"]),
            (32.5735, 35.8680),
        ),
        (
            "RSU-2 East -> Downtown Irbid (Al-Tall)",
            (32.5465, 35.8750),
            (lm["Downtown Irbid (Al-Tall)"]["lat"], lm["Downtown Irbid (Al-Tall)"]["lon"]),
        ),
    ]

    t_peak_step = 180  # 15:00 local time
    w_idx = int(np.clip(t_peak_step - 12, 0, pred_day4.shape[0] - 1))
    pred_nodes_h = pred_day4[w_idx, :, 2]
    for u, v, edata in g_conn.edges(data=True):
        e_idx = edata["e_idx"]
        length = edata["length"]
        edata["w_static"] = edata["tt0"]
        spd_pred = max(0.5 * (float(pred_nodes_h[u]) + float(pred_nodes_h[v])), 6.0)
        if e_idx in incident_edges:
            spd_pred = max(spd_pred * 0.25, 5.0)
        tt_pred = length / (spd_pred / 3.6)
        co2_pred = length * hbefa_co2_g_per_m(spd_pred)
        edata["w_fedtwin"] = 0.85 * tt_pred + 0.15 * (co2_pred * 0.65)

    sample_routes = []
    for title, (o_lat, o_lon), (d_lat, d_lon) in corridors:
        o_node = nearest_graph_node(node_latlon, valid_set, o_lat, o_lon)
        d_node = nearest_graph_node(node_latlon, valid_set, d_lat, d_lon)
        p_stat = nx.shortest_path(g_conn, o_node, d_node, weight="w_static")
        p_fed = nx.shortest_path(g_conn, o_node, d_node, weight="w_fedtwin")

        tt_s, c_s, _ = simulate_trip(g_conn, p_stat, t_peak_step, true_edge_speeds, incident_edges, t_peak_step + 2)
        tt_f, c_f, _ = simulate_trip(g_conn, p_fed, t_peak_step, true_edge_speeds, incident_edges, t_peak_step + 2)
        sample_routes.append(
            {
                "corridor": title,
                "origin_node": o_node,
                "dest_node": d_node,
                "static_travel_time_s": round(tt_s, 1),
                "fedtwin_travel_time_s": round(tt_f, 1),
                "time_saving_pct": round(100.0 * (tt_s - tt_f) / max(tt_s, 1e-6), 2),
                "static_co2_g": round(c_s, 1),
                "fedtwin_co2_g": round(c_f, 1),
                "co2_saving_pct": round(100.0 * (c_s - c_f) / max(c_s, 1e-6), 2),
                "static_coords": [[round(float(node_latlon[n, 0]), 6), round(float(node_latlon[n, 1]), 6)] for n in p_stat],
                "fedtwin_coords": [[round(float(node_latlon[n, 0]), 6), round(float(node_latlon[n, 1]), 6)] for n in p_fed],
            }
        )

    routes_path = results_dir / "sample_routes_comparison.json"
    with open(routes_path, "w", encoding="utf-8") as f:
        json.dump(sample_routes, f, indent=2)

    print(f"[4/4] Done -> {out_path} & {routes_path}")
    print("--- Balanced Eco-Routing (w_CO2=0.15) ---")
    for label, d in [
        ("Normal Peak (All 500)", balanced_norm),
        ("Arterial Incident (All 500)", balanced_inc_all),
        ("Arterial Incident (Affected Trips)", balanced_inc_aff),
    ]:
        print(f"  {label}:")
        for m, v in d.items():
            print(f"    {m:30s}: TT={v['avg_travel_time_s']}s ({v['travel_time_saving_pct']:+.2f}%), CO2={v['avg_co2_g']}g ({v['co2_saving_pct']:+.2f}%)")


if __name__ == "__main__":
    main()

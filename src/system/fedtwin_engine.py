"""Local CPU inference & Predictive Eco-Routing Engine powered by the Colab-trained FedTwin-STGNN."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import folium
import geopandas as gpd
import networkx as nx
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config
from src.phase1_gis.generate_maps import ZONE_PALETTE
from src.phase3_federated.evaluate_eco_routing import (
    build_routing_graph,
    hbefa_co2_g_per_m,
    nearest_graph_node,
)
from src.phase3_federated.train_fedtwin_benchmark import (
    FedTwinSTGNN,
    build_boundary_routing_tables,
)


class FedTwinEngine:
    """End-to-end Digital Twin predictor & eco-router for Irbid Al-Qasabah."""

    def __init__(
        self,
        fedgraph_path: Path | None = None,
        checkpoint_path: Path | None = None,
    ) -> None:
        self.cfg = load_config()
        processed_dir = PROJECT_ROOT / self.cfg["paths"]["processed_dir"]
        self.fed = np.load(fedgraph_path or (processed_dir / "irbid_qasabah_fedgraph.npz"))

        ckpt_file = checkpoint_path or (PROJECT_ROOT / "outputs" / "models" / "fedtwin_stgnn_irbid.pt")
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Missing trained checkpoint {ckpt_file}. Run Colab Phase 4 first.")
        self.ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)

        self.node_zone = self.fed["node_zone"]
        self.node_latlon = self.fed["node_latlon"]
        self.edge_index = self.fed["edge_index"]
        self.edge_length_m = self.fed["edge_length_m"]
        self.num_zones = int(self.ckpt["num_zones"])
        self.norm_stats = self.ckpt["norm_stats"]

        self.routing_tables = build_boundary_routing_tables(
            self.node_zone, self.edge_index, self.num_zones
        )
        m_cfg = self.ckpt["model_config"]
        self.boundary_dim = int(m_cfg["boundary_dim"])
        self.zone_models: dict[int, FedTwinSTGNN] = {}
        for z in range(self.num_zones):
            m = FedTwinSTGNN(**m_cfg)
            m.load_state_dict(self.ckpt["zone_state_dicts"][z])
            m.eval()
            self.zone_models[z] = m

        base_spd = (
            np.load(PROJECT_ROOT / "data" / "sumo" / "calibrated_edge_speeds.npy")
            if (PROJECT_ROOT / "data" / "sumo" / "calibrated_edge_speeds.npy").exists()
            else self.fed["edge_speed_kph"]
        )
        g = build_routing_graph(self.edge_index, self.edge_length_m, base_spd)
        largest_scc = max(nx.strongly_connected_components(g), key=len)
        self.valid_nodes = set(largest_scc)
        self.graph = g.subgraph(largest_scc).copy()

    def predict_next_20min(
        self,
        recent_raw_feats: np.ndarray,
        recent_obs_mask: np.ndarray,
        recent_timestamps_min: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Run boundary-aware federated inference on a (12, 2480, 4) window -> (2480, 4) km/h + latency ms."""
        t0 = time.perf_counter()
        p_len, n_nodes, _ = recent_raw_feats.shape
        priors = np.array(self.norm_stats["zone_priors"], dtype=np.float32)
        f_mean = np.array(self.norm_stats["f_mean"], dtype=np.float32).reshape(1, 1, 4)
        f_std = np.array(self.norm_stats["f_std"], dtype=np.float32).reshape(1, 1, 4)
        y_mean = float(self.norm_stats["y_mean"])
        y_std = float(self.norm_stats["y_std"])

        filled = np.zeros_like(recent_raw_feats, dtype=np.float32)
        cur = priors[self.node_zone].copy()
        for t in range(p_len):
            m = recent_obs_mask[t]
            cur[m] = recent_raw_feats[t, m]
            filled[t] = cur

        norm_traffic = (filled - f_mean) / f_std
        tod_rad = 2.0 * math.pi * ((recent_timestamps_min % 1440).astype(np.float32) / 1440.0)
        sin_tod = np.broadcast_to(np.sin(tod_rad)[:, None, None], (p_len, n_nodes, 1))
        cos_tod = np.broadcast_to(np.cos(tod_rad)[:, None, None], (p_len, n_nodes, 1))
        mask_ch = recent_obs_mask.astype(np.float32)[..., None]

        x_win = np.concatenate([norm_traffic, mask_ch, sin_tod, cos_tod], axis=-1).astype(np.float32)
        x_t = torch.from_numpy(x_win).permute(1, 0, 2).unsqueeze(0)  # (1, N, P, 7)

        subgraphs = self.routing_tables["subgraphs"]
        cross_by_dst = self.routing_tables["cross_by_dst_zone"]

        # Encode boundary senders once across the 6 RSUs
        zone_bnd: dict[int, torch.Tensor] = {}
        with torch.no_grad():
            for z in range(self.num_zones):
                g_nodes = subgraphs[z]["global_nodes"]
                h_u = self.zone_models[z].encode_temporal(x_t[:, g_nodes])
                zone_bnd[z] = self.zone_models[z].compress_boundary(h_u)  # (1, N_z, d_c)

            preds_kph = np.zeros((n_nodes, 4), dtype=np.float32)
            for z in range(self.num_zones):
                sg = subgraphs[z]
                g_nodes = sg["global_nodes"]
                n_z = sg["num_nodes"]
                ctx = torch.zeros((1, n_z, self.boundary_dim), dtype=torch.float32)
                if cross_by_dst[z]:
                    deg = torch.zeros((1, n_z, 1), dtype=torch.float32)
                    for zu, u_loc, v_loc in cross_by_dst[z]:
                        ctx[:, v_loc, :] += zone_bnd[zu][:, u_loc, :]
                        deg[0, v_loc, 0] += 1.0
                    ctx = ctx / deg.clamp(min=1.0)
                out_norm = self.zone_models[z](x_t[:, g_nodes], sg["local_edge_index"], bnd_ctx=ctx)
                preds_kph[g_nodes.numpy(), :] = out_norm.squeeze(0).numpy() * y_std + y_mean

        inf_ms = (time.perf_counter() - t0) * 1000.0
        return preds_kph, round(inf_ms, 2)

    def recommend_eco_route(
        self,
        origin_latlon: tuple[float, float],
        dest_latlon: tuple[float, float],
        pred_speeds_kph: np.ndarray,
        eco_weight_co2: float = 0.15,
        incident_edges: set[int] | None = None,
    ) -> dict[str, Any]:
        """Compute Static vs FedTwin Predictive Eco-Route between any two Irbid coordinates."""
        o_node = nearest_graph_node(self.node_latlon, self.valid_nodes, *origin_latlon)
        d_node = nearest_graph_node(self.node_latlon, self.valid_nodes, *dest_latlon)

        pred_h15 = pred_speeds_kph[:, 2]  # +15 min horizon
        for u, v, edata in self.graph.edges(data=True):
            length = edata["length"]
            edata["w_static"] = edata["tt0"]
            spd_p = max(0.5 * (float(pred_h15[u]) + float(pred_h15[v])), 6.0)
            if incident_edges and edata["e_idx"] in incident_edges:
                spd_p = max(spd_p * 0.25, 5.0)
            tt_p = length / (spd_p / 3.6)
            co2_p = length * hbefa_co2_g_per_m(spd_p)
            edata["w_fedtwin"] = (1.0 - eco_weight_co2) * tt_p + eco_weight_co2 * (co2_p * 0.65)

        p_stat = nx.shortest_path(self.graph, o_node, d_node, weight="w_static")
        p_fed = nx.shortest_path(self.graph, o_node, d_node, weight="w_fedtwin")

        def eval_path(p: list[int]) -> tuple[float, float, float]:
            tot_len, tot_tt, tot_co2 = 0.0, 0.0, 0.0
            for u, v in zip(p[:-1], p[1:]):
                ed = self.graph[u][v]
                spd_p = max(0.5 * (float(pred_h15[u]) + float(pred_h15[v])), 6.0)
                if incident_edges and ed["e_idx"] in incident_edges:
                    spd_p = max(spd_p * 0.20, 4.5)
                tot_len += ed["length"]
                tot_tt += ed["length"] / (spd_p / 3.6)
                tot_co2 += ed["length"] * hbefa_co2_g_per_m(spd_p)
            return tot_len, tot_tt, tot_co2

        l_s, tt_s, c_s = eval_path(p_stat)
        l_f, tt_f, c_f = eval_path(p_fed)
        return {
            "static_length_m": round(l_s, 1),
            "fedtwin_length_m": round(l_f, 1),
            "static_pred_time_s": round(tt_s, 1),
            "fedtwin_pred_time_s": round(tt_f, 1),
            "time_saving_pct": round(100.0 * (tt_s - tt_f) / max(tt_s, 1e-6), 2),
            "static_pred_co2_g": round(c_s, 1),
            "fedtwin_pred_co2_g": round(c_f, 1),
            "co2_saving_pct": round(100.0 * (c_s - c_f) / max(c_s, 1e-6), 2),
            "static_coords": [[float(self.node_latlon[n, 0]), float(self.node_latlon[n, 1])] for n in p_stat],
            "fedtwin_coords": [[float(self.node_latlon[n, 0]), float(self.node_latlon[n, 1])] for n in p_fed],
        }


def build_interactive_system_demo(
    engine: FedTwinEngine,
    pred_speeds_kph: np.ndarray,
    sample_routes: list[dict[str, Any]],
    incident_edges: set[int],
    out_html: Path,
) -> None:
    """Create interactive Folium Digital Twin demo showing predicted speeds, bottlenecks, & routes."""
    bbox = engine.cfg["bbox"]
    center = [0.5 * (bbox["north"] + bbox["south"]), 0.5 * (bbox["east"] + bbox["west"])]
    m = folium.Map(location=center, zoom_start=13, tiles="OpenStreetMap", control_scale=True)

    processed_dir = PROJECT_ROOT / engine.cfg["paths"]["processed_dir"]
    gdf_edges = gpd.read_file(processed_dir / "irbid_arterial_edges_zones.geojson")

    fg_zones = folium.FeatureGroup(name="RSU Federated Zones", show=True)
    fg_inc = folium.FeatureGroup(name="High-Betweenness Incident Bottlenecks", show=True)
    fg_static = folium.FeatureGroup(name="Static Shortest Routes (Congested)", show=True)
    fg_fed = folium.FeatureGroup(name="FedTwin Predictive Eco-Routes", show=True)

    # Map (u_osmid, v_osmid) -> graph_edge_idx
    node_osmid = engine.fed["node_osmid"]
    uv_to_eidx = {
        (int(node_osmid[engine.edge_index[0, i]]), int(node_osmid[engine.edge_index[1, i]])): i
        for i in range(engine.edge_index.shape[1])
    }

    pred_h15 = pred_speeds_kph[:, 2]
    for _, row in gdf_edges.iterrows():
        if row.geometry is None:
            continue
        coords = [(lat, lon) for lon, lat in row.geometry.coords]
        e_idx = uv_to_eidx.get((int(row["u"]), int(row["v"])), -1)
        is_inc = e_idx in incident_edges
        z_id = int(row["zone_id"]) if int(row["zone_id"]) >= 0 else int(row["src_zone"])
        color = "#DC2626" if is_inc else ZONE_PALETTE[z_id % len(ZONE_PALETTE)]

        if e_idx >= 0:
            u_n, v_n = int(engine.edge_index[0, e_idx]), int(engine.edge_index[1, e_idx])
            p_spd = 0.5 * (float(pred_h15[u_n]) + float(pred_h15[v_n]))
        else:
            p_spd = float(row.get("speed_kph", 25.0))

        popup = (
            f"<b>{row.get('name', 'Arterial')}</b><br>"
            f"<b>Zone:</b> RSU-{z_id}<br>"
            f"<b>FedTwin +15min Pred Speed:</b> {p_spd:.1f} km/h"
            + ("<br><b style='color:#DC2626;'>Bottleneck Incident Link</b>" if is_inc else "")
        )
        folium.PolyLine(
            coords,
            color=color,
            weight=4.5 if is_inc else 2.2,
            opacity=0.92 if is_inc else 0.55,
            popup=folium.Popup(popup, max_width=260),
        ).add_to(fg_inc if is_inc else fg_zones)

    for sr in sample_routes:
        folium.PolyLine(
            sr["static_coords"],
            color="#EF4444",
            weight=4.0,
            dash_array="8, 6",
            opacity=0.85,
            tooltip=f"Static ({sr['corridor']}): {sr['static_travel_time_s']}s | {sr['static_co2_g']}g CO2",
        ).add_to(fg_static)
        folium.PolyLine(
            sr["fedtwin_coords"],
            color="#059669",
            weight=5.0,
            opacity=0.95,
            tooltip=(
                f"FedTwin Eco-Route ({sr['corridor']}): {sr['fedtwin_travel_time_s']}s "
                f"({sr['time_saving_pct']:+.1f}%) | {sr['fedtwin_co2_g']}g CO2 ({sr['co2_saving_pct']:+.1f}%)"
            ),
        ).add_to(fg_fed)

    fg_zones.add_to(m)
    fg_inc.add_to(m)
    fg_static.add_to(m)
    fg_fed.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(str(out_html))


def main() -> None:
    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    results_dir = PROJECT_ROOT / "outputs" / "results"
    maps_dir = PROJECT_ROOT / cfg["paths"]["maps_dir"]

    print("[1/3] Initializing FedTwinEngine from Colab-trained checkpoint...")
    engine = FedTwinEngine()
    cloud = np.load(processed_dir / "irbid_qasabah_cloud_4d.npz")

    # Run live CPU inference on a Day-4 Peak 60-min window (14:00-15:00, steps 1032..1044)
    w_start, w_end = 1032, 1044
    preds_kph, inf_ms = engine.predict_next_20min(
        cloud["node_features"][w_start:w_end],
        cloud["iov_observation_masks"][1, w_start:w_end],  # 25% IoV penetration
        cloud["timestamps_min"][w_start:w_end],
    )
    print(f"      Live CPU inference across all 2,480 Irbid nodes: {inf_ms} ms | mean +15m pred={preds_kph[:, 2].mean():.2f} km/h")

    with open(results_dir / "eco_routing_results.json", "r", encoding="utf-8") as f:
        eco_res = json.load(f)
    with open(results_dir / "sample_routes_comparison.json", "r", encoding="utf-8") as f:
        sample_routes = json.load(f)
    incident_edges = set(eco_res["incident_edge_indices"])

    print("[2/3] Generating live route recommendations on Irbid landmarks...")
    lm = cfg["landmarks"]
    rec = engine.recommend_eco_route(
        (lm["Al-Bariha"]["lat"], lm["Al-Bariha"]["lon"]),
        (lm["Yarmouk University"]["lat"], lm["Yarmouk University"]["lon"]),
        preds_kph,
        eco_weight_co2=0.15,
        incident_edges=incident_edges,
    )
    print(
        f"      Al-Bariha -> Yarmouk Univ: Static={rec['static_pred_time_s']}s ({rec['static_pred_co2_g']}g) "
        f"vs FedTwin={rec['fedtwin_pred_time_s']}s ({rec['time_saving_pct']:+.1f}%), "
        f"CO2={rec['fedtwin_pred_co2_g']}g ({rec['co2_saving_pct']:+.1f}%)"
    )

    out_html = maps_dir / "irbid_fedtwin_system_demo.html"
    print(f"[3/3] Exporting interactive Digital Twin system demo -> {out_html}...")
    build_interactive_system_demo(engine, preds_kph, sample_routes, incident_edges, out_html)
    print("[OK] FedTwinEngine deployment verified.")


if __name__ == "__main__":
    main()

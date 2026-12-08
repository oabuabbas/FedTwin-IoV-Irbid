"""Phase 5 Publication Figures (300 DPI): XAI GAT Attention (fig13), Q1 Stress & Non-IID (fig14), Closed-Loop TraCI & Ambulance (fig15)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import geopandas as gpd
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config
from src.phase1_gis.generate_maps import (
    ZONE_PALETTE,
    add_scalebar_and_north_arrow,
    apply_geo_axes_formatting,
    configure_matplotlib_style,
)
from src.phase3_federated.train_fedtwin_benchmark import (
    FedTwinSTGNN,
    build_boundary_routing_tables,
)
from src.phase4_visuals.generate_hero_maps import build_uv_edge_lookup


def extract_gat_attention_and_gates(
    ckpt_path: Path,
    fed: np.lib.npyio.NpzFile,
    cloud_path: Path,
) -> tuple[np.ndarray, list[float], np.ndarray]:
    """Extract learned per-edge GAT attention scores alpha (at Day 4 14:00 peak) and sigmoid(bnd_gate) per RSU."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cloud = np.load(cloud_path)
    node_zone = fed["node_zone"]
    edge_index_np = fed["edge_index"]
    num_zones = int(ckpt["num_zones"])
    routing_tables = build_boundary_routing_tables(node_zone, edge_index_np, num_zones)
    subgraphs = routing_tables["subgraphs"]
    cross_by_dst = routing_tables["cross_by_dst_zone"]

    # Day 4 afternoon peak 14:00 = index 864 + 168 = 1032
    t_end = 1032
    raw_feats = cloud["node_features"][t_end - 12 : t_end]
    obs_mask = cloud["iov_observation_masks"][1, t_end - 12 : t_end]
    ts_min = cloud["timestamps_min"][t_end - 12 : t_end]

    ns = ckpt["norm_stats"]
    priors = np.array(ns["zone_priors"], dtype=np.float32)
    f_mean = np.array(ns["f_mean"], dtype=np.float32).reshape(1, 1, 4)
    f_std = np.array(ns["f_std"], dtype=np.float32).reshape(1, 1, 4)

    filled = np.zeros_like(raw_feats, dtype=np.float32)
    cur = priors[node_zone].copy()
    for t in range(12):
        m = obs_mask[t]
        cur[m] = raw_feats[t, m]
        filled[t] = cur
    norm_t = (filled - f_mean) / f_std
    tod = 2.0 * math.pi * ((ts_min % 1440).astype(np.float32) / 1440.0)
    sin_t = np.broadcast_to(np.sin(tod)[:, None, None], (12, len(node_zone), 1))
    cos_t = np.broadcast_to(np.cos(tod)[:, None, None], (12, len(node_zone), 1))
    x_win = np.concatenate([norm_t, obs_mask.astype(np.float32)[..., None], sin_t, cos_t], axis=-1).astype(np.float32)
    x_t = torch.from_numpy(x_win).permute(1, 0, 2).unsqueeze(0)

    models: dict[int, FedTwinSTGNN] = {}
    zone_bnd: dict[int, torch.Tensor] = {}
    gates: list[float] = []
    with torch.no_grad():
        for z in range(num_zones):
            m = FedTwinSTGNN(**ckpt["model_config"])
            m.load_state_dict(ckpt["zone_state_dicts"][z])
            m.eval()
            models[z] = m
            gates.append(round(float(torch.sigmoid(m.bnd_gate)), 4))
            g_nodes = subgraphs[z]["global_nodes"]
            h_u = m.encode_temporal(x_t[:, g_nodes])
            zone_bnd[z] = m.compress_boundary(h_u)

        src_g, dst_g = edge_index_np[0], edge_index_np[1]
        internal_mask_all = node_zone[src_g] == node_zone[dst_g]
        edge_alpha = np.zeros(edge_index_np.shape[1], dtype=np.float32)
        node_in_attn = np.zeros(len(node_zone), dtype=np.float32)

        for z in range(num_zones):
            sg = subgraphs[z]
            g_nodes = sg["global_nodes"]
            n_z = sg["num_nodes"]
            m = models[z]
            h_z = m.encode_temporal(x_t[:, g_nodes])
            ctx = torch.zeros((1, n_z, int(ckpt["model_config"]["boundary_dim"])), dtype=torch.float32)
            if cross_by_dst[z]:
                deg = torch.zeros((1, n_z, 1), dtype=torch.float32)
                for zu, u_loc, v_loc in cross_by_dst[z]:
                    ctx[:, v_loc, :] += zone_bnd[zu][:, u_loc, :]
                    deg[0, v_loc, 0] += 1.0
                ctx = ctx / deg.clamp(min=1.0)
                h_z = h_z + torch.sigmoid(m.bnd_gate) * F.gelu(m.bnd_fuse(ctx))

            wh = m.gat1.w_msg(h_z)
            e_loc = sg["local_edge_index"]
            s_loc, d_loc = e_loc[0], e_loc[1]
            e_src = (wh[:, s_loc, :] * m.gat1.att_src).sum(dim=-1)
            e_dst = (wh[:, d_loc, :] * m.gat1.att_dst).sum(dim=-1)
            scores = torch.clamp(F.leaky_relu(e_src + e_dst, negative_slope=0.2), -10.0, 10.0)
            exp_s = torch.exp(scores)
            denom = torch.zeros((1, n_z), dtype=torch.float32)
            denom.index_add_(1, d_loc, exp_s)
            alpha_z = (exp_s / (denom[:, d_loc] + 1e-6)).squeeze(0).numpy()

            z_int_global = np.where((node_zone[src_g] == z) & (node_zone[dst_g] == z))[0]
            # Order of z_int_global identically matches sg["local_edge_index"] construction
            edge_alpha[z_int_global] = alpha_z
            np.add.at(node_in_attn, dst_g[z_int_global], alpha_z * np.abs(scores.squeeze(0).numpy()))

        # Assign cross-zone edges a normalized boundary intensity proportional to avg endpoint gate
        cross_idx = np.where(~internal_mask_all)[0]
        for ei in cross_idx:
            zv = int(node_zone[dst_g[ei]])
            edge_alpha[ei] = gates[zv]

    return edge_alpha, gates, node_in_attn


def render_fig13_xai_gat_attention(
    gdf_full_edges: gpd.GeoDataFrame,
    gdf_edges_zones: gpd.GeoDataFrame,
    gdf_hubs: gpd.GeoDataFrame,
    fed: np.lib.npyio.NpzFile,
    metadata: dict[str, Any],
    cfg: dict[str, Any],
    edge_alpha: np.ndarray,
    gates: list[float],
    out_path: Path,
) -> None:
    """Fig 13: Dark-Slate XAI GAT Spatial Attention & Boundary Gate Importance Map."""
    bbox = cfg["bbox"]
    uv_to_eidx = build_uv_edge_lookup(fed)
    mean_lat = 0.5 * (bbox["north"] + bbox["south"])
    aspect = 1.0 / math.cos(math.radians(mean_lat))

    ep = gdf_edges_zones.copy()
    raw_a = []
    for _, r in ep.iterrows():
        key = (int(r["u"]), int(r["v"]))
        ei = uv_to_eidx.get(key)
        raw_a.append(float(edge_alpha[ei]) if ei is not None else 0.0)
    ep["gat_alpha"] = raw_a

    internal_ep = ep[~ep["is_cross_zone"]].copy()
    cross_ep = ep[ep["is_cross_zone"]].copy()

    # Scale edge visual emphasis across internal directed links
    vmax = max(float(np.percentile(internal_ep["gat_alpha"], 98.0)), 0.85)
    norm = mcolors.PowerNorm(gamma=0.75, vmin=0.15, vmax=vmax)
    cmap = plt.get_cmap("plasma")

    fig = plt.figure(figsize=(15.4, 8.8), dpi=300, facecolor="#0B1120")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.48, 1.0], height_ratios=[1.32, 0.88], wspace=0.42, hspace=0.30)
    ax_main = fig.add_subplot(gs[:, 0], facecolor="#0F172A")
    ax_zoom = fig.add_subplot(gs[0, 1], facecolor="#0F172A")
    ax_gate = fig.add_subplot(gs[1, 1], facecolor="#0F172A")

    # Main Map
    gdf_full_edges.plot(ax=ax_main, color="#1E293B", linewidth=0.45, alpha=0.85, zorder=1)
    internal_ep.plot(ax=ax_main, column="gat_alpha", cmap=cmap, norm=norm, linewidth=1.7, alpha=0.92, zorder=2)
    if not cross_ep.empty:
        cross_ep.plot(ax=ax_main, color="#22D3EE", linewidth=2.6, alpha=0.95, zorder=4)

    for _, row in gdf_hubs.iterrows():
        z = int(row["zone_id"])
        ax_main.scatter([float(row["rsu_hub_lon"])], [float(row["rsu_hub_lat"])], s=170, c="#FACC15", edgecolors="#0B1120", lw=1.2, marker="*", zorder=6)
        ax_main.annotate(
            f"RSU-{z}",
            xy=(float(row["rsu_hub_lon"]), float(row["rsu_hub_lat"])),
            xytext=(7, 7),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
            color="#FEF08A",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#0B1120", edgecolor="#334155", alpha=0.9),
            zorder=7,
        )

    # Highlight zoomed core box (Downtown RSU-4 <-> Yarmouk RSU-0)
    zbox = {"west": 35.834, "east": 35.864, "south": 32.533, "north": 32.561}
    rect = mpatches.Rectangle(
        (zbox["west"], zbox["south"]),
        zbox["east"] - zbox["west"],
        zbox["north"] - zbox["south"],
        fill=False, edgecolor="#FACC15", linewidth=1.5, linestyle="--", zorder=8,
    )
    ax_main.add_patch(rect)

    ax_main.set_xlim(bbox["west"], bbox["east"])
    ax_main.set_ylim(bbox["south"], bbox["north"])
    ax_main.set_aspect(aspect)
    ax_main.tick_params(colors="#94A3B8", labelsize=8)
    ax_main.set_xlabel("Longitude (°E)", color="#CBD5E1", fontsize=9)
    ax_main.set_ylabel("Latitude (°N)", color="#CBD5E1", fontsize=9)
    ax_main.set_title("(a) City-Wide Learned GAT Attention α_ij (Day 4, 14:00 Peak)", color="#F8FAFC", fontsize=10.8, fontweight="bold", pad=8)

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_main, fraction=0.036, pad=0.025)
    cbar.set_label("GAT Spatial Attention Weight (α_ij)", color="#E2E8F0", fontsize=8.8)
    cbar.ax.tick_params(colors="#CBD5E1", labelsize=7.5)

    handles = [
        mlines.Line2D([], [], color="#22D3EE", lw=2.4, label=f"Cross-Zone Boundary Corridors ({len(cross_ep)})"),
        mlines.Line2D([], [], color="#FDE047", lw=2.2, label="High-Attention Arterial Links (α ≥ 0.75)"),
        mlines.Line2D([], [], color="#0F172A", marker="*", markerfacecolor="#FACC15", ms=10, label="RSU Hub"),
    ]
    leg = ax_main.legend(handles=handles, loc="upper left", fontsize=7.6, frameon=True, facecolor="#0B1120", edgecolor="#334155")
    for txt in leg.get_texts():
        txt.set_color("#E2E8F0")

    # Zoomed Core Inset (RSU-0 <-> RSU-4)
    gdf_full_edges.plot(ax=ax_zoom, color="#1E293B", linewidth=0.55, alpha=0.85, zorder=1)
    internal_ep.plot(ax=ax_zoom, column="gat_alpha", cmap=cmap, norm=norm, linewidth=2.3, alpha=0.95, zorder=2)
    if not cross_ep.empty:
        cross_ep.plot(ax=ax_zoom, color="#22D3EE", linewidth=3.1, alpha=0.98, zorder=4)
    ax_zoom.set_xlim(zbox["west"], zbox["east"])
    ax_zoom.set_ylim(zbox["south"], zbox["north"])
    ax_zoom.set_aspect(aspect)
    ax_zoom.tick_params(colors="#94A3B8", labelsize=7.2)
    ax_zoom.set_xlabel("Longitude (°E)", color="#94A3B8", fontsize=8.0)
    ax_zoom.set_ylabel("Latitude (°N)", color="#94A3B8", fontsize=8.0)
    ax_zoom.set_title("(b) Core Corridor Zoom (RSU-0 ↔ RSU-4)", color="#F8FAFC", fontsize=9.8, fontweight="bold", pad=6)
    for sp in ax_zoom.spines.values():
        sp.set_edgecolor("#FACC15")
        sp.set_linewidth(1.1)

    # Learned Boundary Gate Weights Bar Chart
    z_labels = [
        f"RSU-{z['zone_id']} (" + z["zone_name"].split("(")[-1].rstrip(")").replace(" University", " Univ.") + ")"
        for z in metadata["zones"]
    ]
    y_pos = np.arange(len(gates))
    bar_colors = [ZONE_PALETTE[z % len(ZONE_PALETTE)] for z in range(len(gates))]
    bars = ax_gate.barh(y_pos, gates, color=bar_colors, edgecolor="#E2E8F0", linewidth=0.7, height=0.62)
    ax_gate.set_yticks(y_pos)
    ax_gate.set_yticklabels(z_labels, color="#E2E8F0", fontsize=8.3)
    ax_gate.invert_yaxis()
    ax_gate.set_xlim(0.0, max(gates) * 1.28)
    ax_gate.tick_params(axis="x", colors="#94A3B8", labelsize=8)
    ax_gate.set_xlabel("Learned Boundary Gate σ(g_z)", color="#CBD5E1", fontsize=8.8)
    ax_gate.set_title("(c) Per-RSU Cross-Zone Boundary Fusion Gate", color="#F8FAFC", fontsize=9.8, fontweight="bold", pad=6)
    ax_gate.grid(True, axis="x", linestyle=":", color="#334155", alpha=0.7)
    for bar, val in zip(bars, gates):
        ax_gate.text(val + 0.008, bar.get_y() + bar.get_height() / 2.0, f"{val:.3f}", va="center", color="#F8FAFC", fontsize=8.2, fontweight="bold")

    fig.suptitle(
        "Explainable AI (XAI): Learned Spatio-Temporal GAT Attention & RSU Boundary Gate Importance",
        color="#F8FAFC", fontsize=13.2, fontweight="bold", y=0.97,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#0B1120")
    plt.close(fig)


def render_fig14_q1_stress_and_noniid(
    mon_csv: Path,
    fri_csv: Path,
    stress_json: Path,
    out_path: Path,
) -> None:
    """Fig 14: 4-Panel Q1 Empirical Non-IID & Stress-Test Validation."""
    with open(stress_json, "r", encoding="utf-8") as f:
        sdata = json.load(f)

    mon = pd.read_csv(mon_csv)
    fri = pd.read_csv(fri_csv)
    mon["hour"] = pd.to_datetime(mon["timestamp_local"]).dt.hour
    fri["hour"] = pd.to_datetime(fri["timestamp_local"]).dt.hour

    mon_hr = mon.groupby("hour")["current_speed_kph"].agg(["mean", lambda s: np.percentile(s, 25), lambda s: np.percentile(s, 75)])
    fri_hr = fri.groupby("hour")["current_speed_kph"].agg(["mean", lambda s: np.percentile(s, 25), lambda s: np.percentile(s, 75)])
    mon_hr.columns = ["mean", "q25", "q75"]
    fri_hr.columns = ["mean", "q25", "q75"]

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.2), dpi=300)

    # Panel (A): TomTom Weekday vs Weekend Empirical Non-IID
    ax = axes[0, 0]
    hrs = mon_hr.index.to_numpy()
    ax.plot(hrs, mon_hr["mean"], color="#1D4ED8", lw=2.3, marker="o", ms=3.8, label=f"Weekday Mon (μ={mon['current_speed_kph'].mean():.2f} km/h)")
    ax.fill_between(hrs, mon_hr["q25"], mon_hr["q75"], color="#1D4ED8", alpha=0.14)
    ax.plot(hrs, fri_hr["mean"], color="#D97706", lw=2.3, marker="s", ms=3.8, ls="--", label=f"Weekend Fri (μ={fri['current_speed_kph'].mean():.2f} km/h)")
    ax.fill_between(hrs, fri_hr["q25"], fri_hr["q75"], color="#D97706", alpha=0.14)
    ax.set_title("(a) Real TomTom Orbis: Weekday vs. Weekend Non-IID Shift", fontweight="bold", pad=8)
    ax.set_xlabel("Hour of Day (Jordan UTC+3)")
    ax.set_ylabel("Empirical Speed (km/h)")
    ax.set_xticks(range(0, 24, 3))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower left", fontsize=8.4, frameon=True)

    # Panel (B): Cold-Start / Few-Shot New RSU
    ax = axes[0, 1]
    cs_rows = sdata["cold_start_new_rsu"]
    labels = [f"RSU-{r['target_zone']}\n({r['local_history_pct']}%)" for r in cs_rows]
    x = np.arange(len(labels))
    w = 0.25
    loc_v = [r["Local-Only ST-GNN"]["target_zone_MAE"] for r in cs_rows]
    fed_v = [r["Standard FedAvg-GNN"]["target_zone_MAE"] for r in cs_rows]
    ft_v = [r["FedTwin-STGNN (Proposed)"]["target_zone_MAE"] for r in cs_rows]
    b1 = ax.bar(x - w, loc_v, width=w, color="#94A3B8", edgecolor="#334155", label="Local-Only ST-GNN")
    b2 = ax.bar(x, fed_v, width=w, color="#F59E0B", edgecolor="#78350F", label="Standard FedAvg-GNN")
    b3 = ax.bar(x + w, ft_v, width=w, color="#059669", edgecolor="#064E3B", label="FedTwin-STGNN (Proposed)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0, max(loc_v + fed_v + ft_v) * 1.32)
    ax.set_ylabel("Cold-Start Target RSU Test MAE (km/h)")
    ax.set_title("(b) Cold-Start / Few-Shot New RSU Deployment", fontweight="bold", pad=8)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel (C): Cross-Zone Incident Spillback (Day 5, 13:30-16:00)
    ax = axes[1, 0]
    sp_rows = sdata["cross_zone_incident_spillback_day5"]
    sp_names = [r["model"].replace("Standard ", "").replace(" (Proposed)", "\n(Proposed)").replace(" ", "\n", 1) for r in sp_rows]
    xs = np.arange(len(sp_rows))
    corr_mae = [r["corridor_spillback_MAE"] for r in sp_rows]
    bnd_mae = [r["boundary_nodes_MAE"] for r in sp_rows]
    w2 = 0.34
    c1 = ax.bar(xs - w2 / 2, corr_mae, width=w2, color="#2563EB", edgecolor="#1E3A8A", label="2-Hop Z0↔Z4 Corridor MAE")
    c2 = ax.bar(xs + w2 / 2, bnd_mae, width=w2, color="#DC2626", edgecolor="#7F1D1D", label="Cross-Border Gateway Nodes MAE")
    for bars in (c1, c2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(sp_names, fontsize=8.2)
    ax.set_ylim(0, max(corr_mae + bnd_mae) * 1.20)
    ax.set_ylabel("Spillback Window MAE (km/h)")
    ax.set_title("(c) Cross-Zone Incident Spillback (Day 5, 13:30–16:00)", fontweight="bold", pad=8)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel (D): V2I Packet Loss Resilience & RSU Dropout
    ax = axes[1, 1]
    pkt_rows = sdata["v2i_packet_loss_resilience"]
    pkts = [r["packet_loss_pct"] for r in pkt_rows]
    d4_mae = [r["day4_city_MAE"] for r in pkt_rows]
    d5_mae = [r["day5_corridor_MAE"] for r in pkt_rows]
    rsu_drop_mae = sdata["rsu_dropout_30pct"]["MAE"]
    ax.plot(pkts, d4_mae, color="#059669", lw=2.3, marker="o", ms=6, label="Day 4 City-Wide MAE vs. Packet Loss")
    ax.plot(pkts, d5_mae, color="#7C3AED", lw=2.3, marker="^", ms=6, label="Day 5 Incident Corridor MAE vs. Packet Loss")
    ax.axhline(rsu_drop_mae, color="#DC2626", ls="--", lw=1.8, label=f"30% RSU Training Dropout (MAE={rsu_drop_mae:.3f})")
    for px, y4, y5 in zip(pkts, d4_mae, d5_mae):
        ax.annotate(f"{y4:.3f}", (px, y4), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.8, color="#065F46", fontweight="bold")
        ax.annotate(f"{y5:.3f}", (px, y5), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=7.8, color="#5B21B6", fontweight="bold")
    ax.set_xticks(pkts)
    ax.set_xticklabels([f"{p}%" for p in pkts])
    ax.set_ylim(min(d4_mae) * 0.90, max(d5_mae) * 1.12)
    ax.set_xlabel("V2I Boundary Packet Loss Rate (%)")
    ax.set_ylabel("Forecast MAE (km/h)")
    ax.set_title("(d) V2I Communication Loss & RSU Straggler Resilience", fontweight="bold", pad=8)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="center right", fontsize=8.0, frameon=True)

    fig.suptitle(
        "FedTwin-STGNN Q1 Stress Tests: Empirical Non-IID, Cold-Start, Cross-Zone Spillback & V2I Loss",
        fontsize=13.2, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_fig15_closed_loop_and_ambulance(
    gdf_full_edges: gpd.GeoDataFrame,
    gdf_edges_zones: gpd.GeoDataFrame,
    fed: np.lib.npyio.NpzFile,
    day5_path: Path,
    closed_loop_json: Path,
    cfg: dict[str, Any],
    out_path: Path,
) -> None:
    """Fig 15: Closed-Loop SUMO TraCI Spillover & 6-Hospital Emergency Ambulance Preemption."""
    with open(closed_loop_json, "r", encoding="utf-8") as f:
        cdata = json.load(f)

    day5 = np.load(day5_path)
    inc_set = set(day5["incident_edge_indices"].tolist())
    uv_to_eidx = build_uv_edge_lookup(fed)
    ep = gdf_edges_zones.copy()
    ep["is_inc"] = [
        (uv_to_eidx.get((int(r["u"]), int(r["v"])), -1) in inc_set) for _, r in ep.iterrows()
    ]
    inc_gdf = ep[ep["is_inc"]]

    corr_res = cdata["closed_loop_traci"]["paired_comparison"]["corridor_impacted"]
    amb = cdata["emergency_ambulance_case_study"]
    bbox = cfg["bbox"]
    mean_lat = 0.5 * (bbox["north"] + bbox["south"])
    aspect = 1.0 / math.cos(math.radians(mean_lat))

    fig = plt.figure(figsize=(17.6, 6.8), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.92, 1.55, 1.15], wspace=0.38)
    ax_traci = fig.add_subplot(gs[0, 0])
    ax_map = fig.add_subplot(gs[0, 1])
    ax_amb = fig.add_subplot(gs[0, 2])

    # Panel (A): Closed-Loop SUMO TraCI Corridor Delay (timeLoss) Reduction %
    groups = ["corridor_all", "corridor_iov_cars", "corridor_legacy_spillover"]
    g_labels = ["Corridor All\n(n=2,665)", "Controlled IoV\n(n=1,333)", "Legacy Spillover\n(n=1,123)"]
    reac_loss_pct = [corr_res[g]["Reactive_IoV"]["timeLoss_saving_pct"] for g in groups]
    fed_loss_pct = [corr_res[g]["FedTwin_Predictive_Eco"]["timeLoss_saving_pct"] for g in groups]
    xg = np.arange(len(groups))
    w = 0.34
    b1 = ax_traci.bar(xg - w / 2, reac_loss_pct, width=w, color="#F59E0B", edgecolor="#78350F", label="Reactive IoV")
    b2 = ax_traci.bar(xg + w / 2, fed_loss_pct, width=w, color="#059669", edgecolor="#064E3B", label="FedTwin Predictive Eco")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_traci.text(bar.get_x() + bar.get_width() / 2.0, h + 0.08, f"+{h:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_traci.set_xticks(xg)
    ax_traci.set_xticklabels(g_labels, fontsize=8.3)
    ax_traci.set_ylim(0, max(reac_loss_pct + fed_loss_pct) * 1.25)
    ax_traci.set_ylabel("SUMO TraCI Delay (timeLoss) Reduction (%)")
    ax_traci.set_title("(a) Closed-Loop TraCI Delay Reduction", fontsize=10.5, fontweight="bold", pad=8)
    ax_traci.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_traci.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel (B): Irbid GIS Map of Multi-Hospital Emergency Ambulance Routes (6 General/ER Complexes + Specialized Pins)
    gdf_full_edges.plot(ax=ax_map, color="#E2E8F0", linewidth=0.4, alpha=0.75, zorder=1)
    gdf_edges_zones.plot(ax=ax_map, color="#94A3B8", linewidth=0.8, alpha=0.55, zorder=2)
    if not inc_gdf.empty:
        inc_gdf.plot(ax=ax_map, color="#DC2626", linewidth=3.4, alpha=0.92, zorder=3)

    # Perimeter offsets calibrated cleanly around Irbid Al-Qasabah bbox
    origin_offsets = [(8, 8), (-22, 7), (-20, 8), (-22, -10), (-20, 7), (7, 7)]
    hosp_offsets = [
        (-82, 18),   # Princess Basma (NW-center -> upper-left)
        (-36, -24),  # Rahma & Badea (SW -> below-left, clear of bottom edge)
        (-88, -22),  # Irbid Specialty (SE -> lower-left, clear of O1)
        (16, 14),    # Ibn Al-Nafis (SE-east -> right/upper-right)
        (16, 18),    # Irbid Islamic (East-center -> upper-right)
        (10, -18),   # Rosary Sisters (Far SE -> lower-right)
    ]
    for idx_c, c in enumerate(amb["corridors"]):
        sc = np.array(c["static_coords"])
        fc = np.array(c["fedtwin_coords"])
        ax_map.plot(sc[:, 1], sc[:, 0], color="#B91C1C", lw=1.4, ls="--", alpha=0.55, zorder=4, label="Static / Reactive" if idx_c == 0 else None)
        ax_map.plot(fc[:, 1], fc[:, 0], color="#059669", lw=2.1, alpha=0.88, zorder=5, label="FedTwin Emergency" if idx_c == 0 else None)

        olat, olon = c["origin_latlon"]
        ax_map.scatter([olon], [olat], s=45, c="#1D4ED8", edgecolors="white", lw=0.9, zorder=7)
        odx, ody = origin_offsets[idx_c % len(origin_offsets)]
        ax_map.annotate(
            f"O{idx_c + 1}", (olon, olat), xytext=(odx, ody), textcoords="offset points",
            fontsize=6.5, fontweight="bold", color="#1E3A8A",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#93C5FD", alpha=0.92), zorder=8,
        )

        hlat, hlon = c["hospital_latlon"]
        ax_map.scatter([hlon], [hlat], s=135, c="#EF4444", edgecolors="#0F172A", lw=1.0, marker="P", zorder=10)
        hdx, hdy = hosp_offsets[idx_c % len(hosp_offsets)]
        ax_map.annotate(
            c["hospital_short"], (hlon, hlat), xytext=(hdx, hdy), textcoords="offset points",
            fontsize=6.7, fontweight="bold", color="#7F1D1D",
            arrowprops=dict(arrowstyle="-", color="#7F1D1D", lw=0.75),
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#FEE2E2", edgecolor="#DC2626", alpha=0.95), zorder=11,
        )

    spec_pts = [
        sp["latlon"]
        for sp in amb.get("irbid_hospital_registry", {}).get("specialized_maternity_in_bbox", [])
        if sp.get("latlon") is not None
    ]
    if spec_pts:
        spec_arr = np.array(spec_pts)
        ax_map.scatter(spec_arr[:, 1], spec_arr[:, 0], s=46, c="#6366F1", edgecolors="white", lw=0.8, marker="D", zorder=9)

    apply_geo_axes_formatting(ax_map, bbox)
    ax_map.set_aspect(aspect)
    add_scalebar_and_north_arrow(ax_map, bbox, scale_km=1.0)
    ax_map.set_title("(b) 6-Hospital Emergency Routes (13:30 Onset)", fontsize=10.4, fontweight="bold", pad=8)
    leg_m = [
        mlines.Line2D([], [], color="#DC2626", lw=3.0, label="Z0↔Z4 Incident Bottleneck"),
        mlines.Line2D([], [], color="#B91C1C", lw=1.4, ls="--", label="Static / Reactive Route"),
        mlines.Line2D([], [], color="#059669", lw=2.1, label="FedTwin Emergency Route"),
        mlines.Line2D([], [], color="white", marker="P", markerfacecolor="#EF4444", markeredgecolor="#0F172A", ms=8, label="General / ER Hospital (6)"),
        mlines.Line2D([], [], color="white", marker="D", markerfacecolor="#6366F1", markeredgecolor="white", ms=6, label="Specialized/Maternity Hosp. (2)"),
    ]
    ax_map.legend(handles=leg_m, loc="upper left", fontsize=6.5, frameon=True, framealpha=0.94)

    # Panel (C): Horizontal Bar Chart of Ambulance Time Savings Across All 6 Hospitals
    c_labels = [f"{c['hospital_short']} (O{i + 1})" for i, c in enumerate(amb["corridors"])]
    saved_s = [c["seconds_saved_vs_static"] for c in amb["corridors"]]
    saved_pct = [c["saving_pct_vs_static"] for c in amb["corridors"]]
    yc = np.arange(len(c_labels))
    bar_colors = ["#10B981" if s > 0 else "#94A3B8" for s in saved_s]
    edge_colors = ["#064E3B" if s > 0 else "#475569" for s in saved_s]
    bars_c = ax_amb.barh(yc, saved_s, height=0.56, color=bar_colors, edgecolor=edge_colors)
    mean_saved = float(amb["mean_seconds_saved"])
    ax_amb.axvline(mean_saved, color="#0F766E", ls="--", lw=1.5, label=f"Mean Saved: {mean_saved:.1f}s ({amb['mean_saving_pct']:.2f}%)")
    for bar, sec, pct in zip(bars_c, saved_s, saved_pct):
        lbl = f"-{sec:.1f}s ({pct:.1f}%)" if sec > 0 else "0.0s (bypass)"
        txt_col = "#065F46" if sec > 0 else "#475569"
        ax_amb.text(sec + 4.0, bar.get_y() + bar.get_height() / 2.0, lbl, va="center", ha="left", fontsize=7.8, fontweight="bold", color=txt_col)
    ax_amb.set_yticks(yc)
    ax_amb.set_yticklabels(c_labels, fontsize=8.3)
    ax_amb.invert_yaxis()
    ax_amb.set_xlim(0, max(saved_s) * 1.42)
    ax_amb.set_xlabel("Response Time Saved vs. Static (s)")
    ax_amb.set_title("(c) 6-Hospital Ambulance Savings", fontsize=10.4, fontweight="bold", pad=8)
    ax_amb.grid(True, axis="x", linestyle=":", alpha=0.6)
    ax_amb.legend(loc="lower right", fontsize=7.6, frameon=True)

    fig.suptitle(
        "Closed-Loop SUMO TraCI Spillover & 6-Hospital Emergency Preemption Across Irbid Al-Qasabah",
        fontsize=12.8, fontweight="bold", y=1.01,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_matplotlib_style()
    cfg = load_config()
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    maps_dir = PROJECT_ROOT / cfg["paths"]["maps_dir"]
    maps_dir.mkdir(parents=True, exist_ok=True)

    gdf_full_edges = gpd.read_file(raw_dir / "irbid_qasabah_full_edges.geojson")
    gdf_edges_zones = gpd.read_file(processed_dir / "irbid_arterial_edges_zones.geojson")
    gdf_hubs = gpd.read_file(processed_dir / "irbid_rsu_hubs.geojson")
    fed = np.load(processed_dir / "irbid_qasabah_fedgraph.npz")
    with open(processed_dir / "irbid_qasabah_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    print("[1/3] Extracting real GAT spatial attention weights & rendering fig13...")
    edge_alpha, gates, _ = extract_gat_attention_and_gates(
        ckpt_path=PROJECT_ROOT / "outputs" / "models" / "fedtwin_stgnn_irbid.pt",
        fed=fed,
        cloud_path=processed_dir / "irbid_qasabah_cloud_4d.npz",
    )
    print(f"      Per-RSU learned boundary gates sigmoid(g_z): {gates}")
    fig13 = maps_dir / "fig13_irbid_xai_gat_attention.png"
    render_fig13_xai_gat_attention(
        gdf_full_edges, gdf_edges_zones, gdf_hubs, fed, metadata, cfg, edge_alpha, gates, fig13
    )

    print("[2/3] Rendering fig14 (Weekday vs Weekend Non-IID & Q1 Stress Tests)...")
    fig14 = maps_dir / "fig14_q1_stress_and_noniid.png"
    render_fig14_q1_stress_and_noniid(
        mon_csv=raw_dir / "tomtom_orbis_diurnal_profile.csv",
        fri_csv=raw_dir / "tomtom_orbis_friday_profile.csv",
        stress_json=PROJECT_ROOT / "outputs" / "results" / "phase5_q1_stress_results.json",
        out_path=fig14,
    )

    print("[3/3] Rendering fig15 (Closed-Loop TraCI & Princess Basma Ambulance Study)...")
    fig15 = maps_dir / "fig15_closed_loop_and_ambulance.png"
    render_fig15_closed_loop_and_ambulance(
        gdf_full_edges=gdf_full_edges,
        gdf_edges_zones=gdf_edges_zones,
        fed=fed,
        day5_path=processed_dir / "irbid_day5_incident.npz",
        closed_loop_json=PROJECT_ROOT / "outputs" / "results" / "phase5_closed_loop_emergency.json",
        cfg=cfg,
        out_path=fig15,
    )
    print("[OK] Phase 5 figures fig13, fig14, fig15 generated successfully.")


if __name__ == "__main__":
    main()

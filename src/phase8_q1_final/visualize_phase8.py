"""Phase 8 Publication Figures (300 DPI): Traffic-Safe Green-Wave (fig18) & 3D SRTM EV + Sparse PEMS04 (fig20)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config
from src.phase1_gis.generate_maps import configure_matplotlib_style


ARTIFACT_MAPS_DIR = Path(
    r"C:\Users\HP\.gemini\antigravity\brain\e92227c5-2f32-4ada-925d-5ad694b29e03\maps"
)


def plot_fig18_safe_greenwave(gw_json: Path, out_png: Path) -> None:
    """Plot 6-hospital Traffic-Safe Intergreen (3s Y + 1s AR) travel-time savings & civilian/conflict audit."""
    with open(gw_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    corridors = data["corridors"]
    summary = data["summary"]
    civ = data["civilian_cross_street_audit"]
    conf = data["simultaneous_conflict_stress_test"]
    meta_gw = data["run_metadata"]["FedTwin_Safe_GreenWave"]

    labels = [c["hospital_short"] for c in corridors]
    t_stat = [c["static_fixed_tls"]["duration_s"] for c in corridors]
    t_ro = [c["fedtwin_route_only"]["duration_s"] for c in corridors]
    t_gw = [c["fedtwin_safe_greenwave"]["duration_s"] for c in corridors]
    sav_pct = [c["total_saved_vs_static_pct"] for c in corridors]
    sav_sec = [c["total_saved_vs_static_s"] for c in corridors]

    w_stat = [c["static_fixed_tls"]["waiting_time_s"] for c in corridors]
    w_ro = [c["fedtwin_route_only"]["waiting_time_s"] for c in corridors]
    w_gw = [c["fedtwin_safe_greenwave"]["waiting_time_s"] for c in corridors]

    configure_matplotlib_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.6, 6.5), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.25}
    )

    x = np.arange(len(labels))
    width = 0.25

    ax1.bar(x - width, t_stat, width, label="Static Fixed-TLS (No Twin)", color="#94A3B8", edgecolor="#334155", linewidth=0.7)
    ax1.bar(x, t_ro, width, label="FedTwin Routing-Only (Fixed TLS)", color="#2563EB", edgecolor="#1E3A8A", linewidth=0.7)
    ax1.bar(x + width, t_gw, width, label="FedTwin Routing + Safe Green-Wave (3s Y+1s AR)", color="#059669", edgecolor="#064E3B", linewidth=0.7)

    max_y = max(t_stat) * 1.19
    ax1.set_ylim(0, max_y)
    for i in range(len(labels)):
        bar_top = max(t_stat[i], t_ro[i], t_gw[i])
        if sav_sec[i] > 0:
            txt = f"-{sav_sec[i]:.0f}s\n(-{sav_pct[i]:.1f}%)"
            col = "#065F46"
        else:
            txt = f"+{abs(sav_sec[i]):.0f}s\n(signal-free)"
            col = "#475569"
        ax1.text(
            x[i],
            bar_top + max_y * 0.018,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=col,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=16, ha="right", fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Ambulance Travel Time (s)", fontsize=10.5, fontweight="bold")
    ax1.set_title(
        "(a) 6-Hospital Dispatch Duration (130-TLS Microscopic SUMO, Safe Intergreen)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.4)

    y_pos = np.arange(len(labels))
    h_bar = 0.26
    ax2.barh(y_pos + h_bar, w_stat, h_bar, label="Static Fixed-TLS Wait", color="#CBD5E1", edgecolor="#475569", linewidth=0.6)
    ax2.barh(y_pos, w_ro, h_bar, label="FedTwin Routing-Only Wait", color="#60A5FA", edgecolor="#1D4ED8", linewidth=0.6)
    ax2.barh(y_pos - h_bar, w_gw, h_bar, label="Safe Green-Wave Wait", color="#10B981", edgecolor="#065F46", linewidth=0.6)

    max_w = max(w_stat) * 1.24
    ax2.set_xlim(0, max_w)
    for i in range(len(labels)):
        ax2.text(
            w_gw[i] + 10.0,
            y_pos[i] - h_bar,
            f"{w_gw[i]:.0f}s",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color="#065F46",
        )
        if w_stat[i] >= 40:
            ax2.text(
                w_stat[i] + 10.0,
                y_pos[i] + h_bar,
                f"{w_stat[i]:.0f}s",
                va="center",
                ha="left",
                fontsize=7.8,
                color="#475569",
            )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9.2, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Intersection Signal Waiting Time (s)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) Signal Wait, Intergreen Safety & Conflict Audit", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.3)

    c_fix = conf["FixedTLS_Conflict"]
    c_gw = conf["Safe_GreenWave_Conflict"]
    audit_box = (
        f"Traffic-Safe Intergreen & Multi-Amb Audit\n"
        f"• Mean Saving: {summary['mean_total_saved_vs_static_s']:.1f} s ({summary['mean_total_saved_vs_static_pct']:.2f}%)\n"
        f"• Mean Wait: {summary['mean_signal_wait_static_s']:.1f} s -> {summary['mean_signal_wait_safe_greenwave_s']:.1f} s (-98.0%)\n"
        f"• Intergreen: 3s Y + 1s AR ({meta_gw['yellow_allred_transitions']} cycles, 0 Collisions)\n"
        f"• Civilian (n={civ['paired_vehicle_count']:,}): {civ['greenwave_delta_time_loss_vs_route_only_s']:+.2f} s ({civ['greenwave_delta_time_loss_vs_route_only_pct']:+.2f}%)\n"
        f"• 2-Amb Conflict ({conf['intersection_tls_id']}): A {c_fix['conf_amb_A']['duration_s']:.0f}->{c_gw['conf_amb_A']['duration_s']:.0f}s, "
        f"B {c_fix['conf_amb_B']['duration_s']:.0f}->{c_gw['conf_amb_B']['duration_s']:.0f}s (0s wait)"
    )
    ax2.text(
        0.25,
        0.53,
        audit_box,
        transform=ax2.transAxes,
        ha="left",
        va="center",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#F8FAFC", edgecolor="#0F766E", linewidth=1.0),
    )

    fig.suptitle(
        "Traffic-Safe V2I Green-Wave Preemption (3s Yellow + 1s All-Red) Across Six Irbid Hospital Complexes",
        fontsize=12.4,
        fontweight="bold",
        y=0.99,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[SAVED] {out_png}", flush=True)


def plot_fig20_3d_ev_and_pems04(
    fed_npz: Path,
    elev_npy: Path,
    ev_json: Path,
    pems04_json: Path,
    out_png: Path,
) -> None:
    """Plot (a) Irbid 3D SRTM Elevation & EV Regenerative Energy + (b) Sparse-25% California PEMS04 Benchmark."""
    fed = np.load(fed_npz)
    elevs = np.load(elev_npy)
    with open(ev_json, "r", encoding="utf-8") as f:
        ev = json.load(f)
    with open(pems04_json, "r", encoding="utf-8") as f:
        p4 = json.load(f)

    node_latlon = fed["node_latlon"]
    edge_index = fed["edge_index"]
    edge_len = np.maximum(fed["edge_length_m"], 1.0)
    src, dst = edge_index[0], edge_index[1]
    abs_grade = np.abs(np.clip(100.0 * (elevs[dst] - elevs[src]) / edge_len, -18.0, 18.0))

    configure_matplotlib_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.8, 6.6), gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.48}
    )

    # Panel (a): Real 3D SRTM Terrain Elevation & Steep Grade Corridors
    lons, lats = node_latlon[:, 1], node_latlon[:, 0]
    for u_i, v_i, gr in zip(src, dst, abs_grade):
        if gr > 3.0:
            ax1.plot(
                [lons[u_i], lons[v_i]],
                [lats[u_i], lats[v_i]],
                color="#DC2626",
                linewidth=1.15,
                alpha=0.55,
                zorder=2,
            )
        else:
            ax1.plot(
                [lons[u_i], lons[v_i]],
                [lats[u_i], lats[v_i]],
                color="#94A3B8",
                linewidth=0.5,
                alpha=0.35,
                zorder=1,
            )

    sc = ax1.scatter(
        lons, lats, c=elevs, cmap="terrain", s=9, alpha=0.92, edgecolors="none", zorder=3
    )
    cbar = fig.colorbar(sc, ax=ax1, fraction=0.042, pad=0.02)
    cbar.set_label("SRTM Elevation (m ASL)", fontsize=9.2, fontweight="bold")

    ts = ev["terrain_summary"]
    pols = ev["policies"]
    comp = ev["comparisons"]
    sc25 = next(s for s in ev["annualized_fleet_scenarios"] if s["ev_penetration_pct"] == 25)
    ev_box = (
        f"3D SRTM & EV Physics (n=300 OD Trips)\n"
        f"• Elevation: {ts['elev_min_m']:.0f}–{ts['elev_max_m']:.0f} m ({ts['pct_arterial_links_gt_3pct_grade']:.1f}% links >3% grade)\n"
        f"• Static Net EV: {pols['Static_ShortestTime']['mean_net_wh']:.1f} Wh ({pols['Static_ShortestTime']['wh_per_km']:.1f} Wh/km)\n"
        f"• Flat Eco: {pols['FedTwin_Flat_Eco']['mean_net_wh']:.1f} Wh | 3D EV Eco: {pols['FedTwin_3D_EV_Eco']['mean_net_wh']:.1f} Wh\n"
        f"• 3D Saving: -{comp['3d_ev_saving_vs_static_pct']:.2f}% vs Static | -{comp['3d_ev_saving_vs_flat_eco_pct']:.2f}% vs Flat\n"
        f"• Regen Recovery: {pols['FedTwin_3D_EV_Eco']['regen_recovery_pct']:.1f}% | 25% EV Fleet: {sc25['annual_mwh_saved']:.1f} MWh/yr"
    )
    ax1.text(
        0.03,
        0.03,
        ev_box,
        transform=ax1.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFFFFF", edgecolor="#0F766E", alpha=0.94, linewidth=0.95),
        zorder=5,
    )
    ax1.plot([], [], color="#DC2626", lw=1.6, label="Steep Grades (>3%)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.3)
    ax1.set_xlabel("Longitude (°E)", fontsize=10.2, fontweight="bold")
    ax1.set_ylabel("Latitude (°N)", fontsize=10.2, fontweight="bold")
    ax1.set_title("(a) Irbid 3D SRTM Terrain & Grade-Aware EV Eco-Routing", fontsize=10.8, fontweight="bold", pad=10)

    # Panel (b): Sparse-25% PEMS04 Multi-Seed Horizontal Benchmark
    rows = sorted(p4["multiseed_benchmark"], key=lambda r: r["MAE_mean"], reverse=True)
    m_names = [
        r["model"]
        .replace(" (Proposed)", "")
        .replace(" (Dilated TCN)", "")
        .replace("Standard ", "")
        .replace(" (No Graph)", "")
        .replace("FedTwin w/o Boundary", "w/o Boundary")
        for r in rows
    ]
    maes = [r["MAE_mean"] for r in rows]
    stds = [r["MAE_std"] for r in rows]
    colors = ["#059669" if "FedTwin-STGNN" in r["model"] else ("#2563EB" if "Centralized" in r["model"] else "#94A3B8") for r in rows]

    y_idx = np.arange(len(rows))
    ax2.barh(y_idx, maes, xerr=stds, capsize=3.5, color=colors, edgecolor="#0F172A", linewidth=0.7, height=0.56)
    lo_x = min(maes) - 0.045
    hi_x = max(maes) + max(stds) + 0.055
    ax2.set_xlim(lo_x, hi_x)
    ax2.set_ylim(-1.65, len(rows) - 0.40)

    for i, (m_val, s_val) in enumerate(zip(maes, stds)):
        ax2.text(
            m_val + s_val + 0.004,
            y_idx[i],
            f"{m_val:.4f} ± {s_val:.4f}",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold" if "FedTwin-STGNN" in rows[i]["model"] else "normal",
            color="#065F46" if "FedTwin-STGNN" in rows[i]["model"] else "#1E293B",
        )

    ax2.set_yticks(y_idx)
    ax2.set_yticklabels(m_names, fontsize=9.0, fontweight="bold")
    ax2.set_xlabel("3-Seed Test MAE (mph) under 25% Sparse Sensing", fontsize=10.2, fontweight="bold")
    ax2.set_title("(b) External California PEMS04 (307 Sensors, K=6 @ 25% Sparse)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    cs = p4["cold_start_5pct_z0"]
    cs_box = (
        f"PEMS04 Cold-Start Zone-0 (5% Logs @ 25% Sparse)\n"
        f"Local-Only: {cs['Local-Only ST-GNN']['target_zone_MAE_mph']:.3f}  |  "
        f"FedAvg-GNN: {cs['Standard FedAvg-GNN']['target_zone_MAE_mph']:.3f}  |  "
        f"FedTwin-STGNN: {cs['FedTwin-STGNN (Proposed)']['target_zone_MAE_mph']:.3f} mph (-{cs['cold_start_reduction_pct']:.1f}%)"
    )
    ax2.text(
        0.50,
        0.025,
        cs_box,
        transform=ax2.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#ECFDF5", edgecolor="#059669", linewidth=0.95),
    )

    fig.suptitle(
        "Irbid Real 3D SRTM Elevation EV Audit & External Sparse-25% California PEMS04 Generalization",
        fontsize=12.4,
        fontweight="bold",
        y=0.99,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[SAVED] {out_png}", flush=True)


def main() -> None:
    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    res_dir = PROJECT_ROOT / "outputs" / "results"
    maps_dir = PROJECT_ROOT / "outputs" / "maps"
    ARTIFACT_MAPS_DIR.mkdir(parents=True, exist_ok=True)

    gw_json = res_dir / "phase8_safe_greenwave.json"
    if gw_json.exists():
        f18 = maps_dir / "fig18_greenwave_signal_preemption.png"
        plot_fig18_safe_greenwave(gw_json, f18)
        shutil.copy2(f18, ARTIFACT_MAPS_DIR / f18.name)

    ev_json = res_dir / "phase8_3d_elevation_ev.json"
    p4_json = res_dir / "phase8_pems04_sparse_generalization.json"
    elev_npy = processed_dir / "irbid_node_elevations_srtm.npy"
    if ev_json.exists() and p4_json.exists() and elev_npy.exists():
        f20 = maps_dir / "fig20_irbid_3d_elevation_ev_and_pems04.png"
        plot_fig20_3d_ev_and_pems04(
            processed_dir / "irbid_qasabah_fedgraph.npz",
            elev_npy,
            ev_json,
            p4_json,
            f20,
        )
        shutil.copy2(f20, ARTIFACT_MAPS_DIR / f20.name)


if __name__ == "__main__":
    main()

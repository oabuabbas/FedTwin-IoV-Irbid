"""Phase 7 Publication Figures (300 DPI): Green-Wave Signal Preemption (fig18) & Transformer / d_b Pareto (fig19)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.generate_maps import configure_matplotlib_style


ARTIFACT_MAPS_DIR = Path(
    r"C:\Users\HP\.gemini\antigravity\brain\e92227c5-2f32-4ada-925d-5ad694b29e03\maps"
)


def plot_fig18_greenwave_preemption(gw_json: Path, out_png: Path) -> None:
    """Plot 6-hospital microscopic TraCI Green-Wave travel-time savings and signal-wait audit."""
    with open(gw_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    corridors = data["corridors"]
    summary = data["summary"]
    civ = data["civilian_cross_street_audit"]

    labels = [c["hospital_short"] for c in corridors]
    t_stat = [c["static_fixed_tls"]["duration_s"] for c in corridors]
    t_ro = [c["fedtwin_route_only"]["duration_s"] for c in corridors]
    t_gw = [c["fedtwin_route_greenwave"]["duration_s"] for c in corridors]
    sav_pct = [c["total_saved_vs_static_pct"] for c in corridors]
    sav_sec = [c["total_saved_vs_static_s"] for c in corridors]

    w_stat = [c["static_fixed_tls"]["waiting_time_s"] for c in corridors]
    w_ro = [c["fedtwin_route_only"]["waiting_time_s"] for c in corridors]
    w_gw = [c["fedtwin_route_greenwave"]["waiting_time_s"] for c in corridors]

    configure_matplotlib_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.25}
    )

    x = np.arange(len(labels))
    width = 0.25

    b1 = ax1.bar(x - width, t_stat, width, label="Static Fixed-TLS (No Twin)", color="#94A3B8", edgecolor="#334155", linewidth=0.7)
    b2 = ax1.bar(x, t_ro, width, label="FedTwin Routing-Only (Fixed TLS)", color="#2563EB", edgecolor="#1E3A8A", linewidth=0.7)
    b3 = ax1.bar(x + width, t_gw, width, label="FedTwin Routing + V2I Green-Wave", color="#059669", edgecolor="#064E3B", linewidth=0.7)

    max_y = max(t_stat) * 1.18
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
        "(a) 6-Hospital Dispatch Duration (130-TLS Microscopic SUMO, Day-5 13:30)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.8)

    # Panel (b): Signal Waiting Time Elimination & Cross-Street Civilian Audit
    y_pos = np.arange(len(labels))
    h_bar = 0.26
    ax2.barh(y_pos + h_bar, w_stat, h_bar, label="Static Fixed-TLS Wait", color="#CBD5E1", edgecolor="#475569", linewidth=0.6)
    ax2.barh(y_pos, w_ro, h_bar, label="FedTwin Routing-Only Wait", color="#60A5FA", edgecolor="#1D4ED8", linewidth=0.6)
    ax2.barh(y_pos - h_bar, w_gw, h_bar, label="Routing + Green-Wave Wait", color="#10B981", edgecolor="#065F46", linewidth=0.6)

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
    ax2.set_title("(b) Signal Wait Elimination & Cross-Street Impact", fontsize=11.0, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.4)

    audit_box = (
        f"System-Wide Summary (6 Hospitals)\n"
        f"• Mean Total Saving: {summary['mean_total_saved_vs_static_s']:.1f} s ({summary['mean_total_saved_vs_static_pct']:.2f}%)\n"
        f"• Green-Wave Gain over Route: +{summary['mean_greenwave_gain_vs_route_only_s']:.1f} s ({summary['mean_greenwave_gain_vs_route_only_pct']:.2f}%)\n"
        f"• Mean Signal Wait: {summary['mean_signal_wait_static_s']:.1f} s -> {summary['mean_signal_wait_greenwave_s']:.1f} s (-96.2%)\n"
        f"• Civilian Traffic (n={civ['paired_vehicle_count']:,}): {civ['greenwave_delta_time_loss_vs_route_only_s']:+.2f} s "
        f"({civ['greenwave_delta_time_loss_vs_route_only_pct']:+.2f}%) delay"
    )
    ax2.text(
        0.37,
        0.53,
        audit_box,
        transform=ax2.transAxes,
        ha="left",
        va="center",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#0F766E", linewidth=1.0),
    )

    fig.suptitle(
        "Irbid Al-Qasabah Microscopic V2I Green-Wave Preemption Across Six General & Emergency Hospital Complexes",
        fontsize=12.6,
        fontweight="bold",
        y=0.99,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[SAVED] {out_png}", flush=True)


def plot_fig19_transformer_and_db(p7_json: Path, p5_json: Path, p6_json: Path, out_png: Path) -> None:
    """Plot Architecture Efficiency Pareto (FedST-Transformer vs FedTwin-STGNN) and d_b Sensitivity."""
    with open(p7_json, "r", encoding="utf-8") as f:
        p7 = json.load(f)
    with open(p5_json, "r", encoding="utf-8") as f:
        p5 = json.load(f)
    with open(p6_json, "r", encoding="utf-8") as f:
        p6 = json.load(f)

    # Exact measured PyTorch parameter counts and FP32 footprints
    base_params_kib = {
        "FedGRU (No Graph)": (5124, 20.02),
        "Standard FedAvg-GNN": (7268, 28.39),
        "FedTCN-GNN (Dilated TCN)": (16068, 62.77),
        "Centralized ST-GNN": (7332, 28.64),
        "FedTwin-STGNN (Proposed)": (7921, 30.94),
    }

    p5_map = {r["model"]: r for r in p5["multiseed_benchmark_25pct"]}
    tr_row = p7["fedst_transformer"]
    db_rows = sorted(p7["boundary_dim_sweep"], key=lambda r: int(r["boundary_dim"]))

    configure_matplotlib_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.2, 6.2), gridspec_kw={"wspace": 0.28}
    )

    # Panel (a): Footprint (KiB) vs 3-Seed Day-4 MAE (km/h)
    db8_row = next(r for r in db_rows if r["boundary_dim"] == 8)
    pts = [
        ("FedGRU", base_params_kib["FedGRU (No Graph)"][1], p5_map["FedGRU (No Graph)"]["MAE_mean"], "#64748B", "s", (6, 4)),
        ("FedAvg-GNN", base_params_kib["Standard FedAvg-GNN"][1], p5_map["Standard FedAvg-GNN"]["MAE_mean"], "#94A3B8", "^", (6, 4)),
        ("FedTCN-GNN", base_params_kib["FedTCN-GNN (Dilated TCN)"][1], p5_map["FedTCN-GNN (Dilated TCN)"]["MAE_mean"], "#F59E0B", "D", (-10, 10)),
        ("FedST-Transformer", tr_row["fp32_kib"], tr_row["day4_mae_mean"], "#DC2626", "X", (-98, 10)),
        ("Centralized ST-GNN", base_params_kib["Centralized ST-GNN"][1], p5_map["Centralized ST-GNN"]["MAE_mean"], "#2563EB", "o", (-24, 10)),
        ("FedTwin-STGNN (db=8)", db8_row["fp32_kib"], db8_row["day4_mae_mean"], "#059669", "*", (10, -10)),
    ]

    for lbl, kib, mae, col, mkr, offset in pts:
        sz = 250 if "*" in mkr else 105
        ax1.scatter(kib, mae, s=sz, color=col, marker=mkr, edgecolor="#0F172A", linewidth=0.9, zorder=5)
        ax1.annotate(
            f"{lbl}\n({kib:.1f} KiB, {mae:.3f})",
            xy=(kib, mae),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold" if "FedTwin" in lbl or "Transformer" in lbl else "normal",
            color="#0F172A",
        )

    all_maes = [p[2] for p in pts]
    ax1.axvspan(26, 35, ymin=0.0, ymax=0.35, color="#D1FAE5", alpha=0.45, zorder=1)
    ax1.text(30.5, min(all_maes) - 0.011, "Pareto Edge\nSweet Spot", ha="center", va="bottom", fontsize=8.2, color="#065F46", fontweight="bold")

    lat_box = (
        f"CPU RSU Inference Latency\n"
        f"• FedTwin-STGNN (db=8): {db8_row['cpu_latency_ms_per_rsu']:.2f} ms\n"
        f"• FedST-Transformer: {tr_row['cpu_latency_ms_per_rsu']:.2f} ms\n"
        f"• Size Reduction: {tr_row['fp32_kib'] / db8_row['fp32_kib']:.2f}x smaller"
    )
    ax1.text(
        0.97,
        0.97,
        lat_box,
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#0F766E", linewidth=0.95),
    )

    ax1.set_xlim(14, tr_row["fp32_kib"] * 1.18)
    ax1.set_ylim(min(all_maes) - 0.015, max(all_maes) + 0.016)
    ax1.set_xlabel("Edge Model Footprint (KiB, FP32)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("3-Seed Day-4 MAE (km/h)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) Accuracy vs. Edge Footprint (incl. FedST-Transformer)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Boundary Bottleneck Dimension Sensitivity d_b in {4, 8, 16, 32}
    dbs = [r["boundary_dim"] for r in db_rows]
    d4_means = [r["day4_mae_mean"] for r in db_rows]
    d4_stds = [r["day4_mae_std"] for r in db_rows]
    d5_means = [r["day5_spillback_mae_mean"] for r in db_rows]
    d5_stds = [r["day5_spillback_mae_std"] for r in db_rows]
    kbs = [r["bnd_kb_per_step"] for r in db_rows]
    x_idx = np.arange(len(dbs))

    ln1 = ax2.errorbar(
        x_idx, d4_means, yerr=d4_stds, marker="o", markersize=8, linewidth=2.3, capsize=4,
        color="#059669", label="Day-4 City MAE (km/h)", zorder=4
    )
    ax2.set_xlim(-0.42, len(dbs) - 0.58)
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"db={d}\n({kb:.2f} KB/s)" for d, kb in zip(dbs, kbs)], fontsize=9.2, fontweight="bold")
    ax2.set_xlabel("Boundary Bottleneck Dimension d_b (Payload / 5-min Step)", fontsize=10.2, fontweight="bold")
    ax2.set_ylabel("Day-4 City MAE (km/h)", fontsize=10.5, fontweight="bold", color="#059669")
    ax2.tick_params(axis="y", labelcolor="#059669")
    d4_lo = min(m - s for m, s in zip(d4_means, d4_stds))
    d4_hi = max(m + s for m, s in zip(d4_means, d4_stds))
    ax2.set_ylim(d4_lo - 0.008, d4_hi + 0.015)

    ax2_r = ax2.twinx()
    ln2 = ax2_r.errorbar(
        x_idx, d5_means, yerr=d5_stds, marker="s", markersize=7.5, linewidth=2.1, linestyle="--", capsize=4,
        color="#DC2626", label="Day-5 Incident Spillback MAE (km/h)", zorder=3
    )
    ax2_r.set_ylabel("Day-5 Border Spillback MAE (km/h)", fontsize=10.5, fontweight="bold", color="#DC2626")
    ax2_r.tick_params(axis="y", labelcolor="#DC2626")
    d5_lo = min(m - s for m, s in zip(d5_means, d5_stds))
    d5_hi = max(m + s for m, s in zip(d5_means, d5_stds))
    ax2_r.set_ylim(d5_lo - 0.05, d5_hi + 0.12)

    # Highlight db=8 chosen sweet spot
    ax2.axvspan(0.7, 1.3, color="#ECFDF5", alpha=0.75, zorder=0)
    ax2.annotate(
        f"Optimal Knee (db=8)\n3.56 KB/step | 30.94 KiB",
        xy=(1, d4_means[1]),
        xytext=(1.85, d4_lo - 0.0045),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color="#065F46",
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#059669", lw=0.9),
    )

    lines = [ln1, ln2]
    lbls = [l.get_label() for l in lines]
    ax2.legend(lines, lbls, loc="upper center", frameon=True, framealpha=0.96, fontsize=8.5)
    ax2.set_title("(b) Boundary Bottleneck Sensitivity (3 Seeds, 25% IoV)", fontsize=11.0, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)

    fig.suptitle(
        "Q1 Architecture Comparison (FedST-Transformer vs. FedTwin-STGNN) & Boundary Dimension Ablation",
        fontsize=12.6,
        fontweight="bold",
        y=0.99,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[SAVED] {out_png}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 7 300-DPI Q1 Journal figures.")
    parser.add_argument("--fig18-only", action="store_true")
    args = parser.parse_args()

    res_dir = PROJECT_ROOT / "outputs" / "results"
    maps_dir = PROJECT_ROOT / "outputs" / "maps"
    ARTIFACT_MAPS_DIR.mkdir(parents=True, exist_ok=True)

    gw_json = res_dir / "phase7_greenwave_preemption.json"
    if gw_json.exists():
        f18 = maps_dir / "fig18_greenwave_signal_preemption.png"
        plot_fig18_greenwave_preemption(gw_json, f18)
        shutil.copy2(f18, ARTIFACT_MAPS_DIR / f18.name)

    p7_json = res_dir / "phase7_journal_baselines.json"
    if not args.fig18_only and p7_json.exists():
        f19 = maps_dir / "fig19_transformer_and_db_pareto.png"
        plot_fig19_transformer_and_db(
            p7_json,
            res_dir / "phase5_q1_stress_results.json",
            res_dir / "phase6_q1_deep_diagnostics.json",
            f19,
        )
        shutil.copy2(f19, ARTIFACT_MAPS_DIR / f19.name)


if __name__ == "__main__":
    main()

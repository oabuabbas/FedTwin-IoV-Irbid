"""Visualize K in {4, 6, 8} RSU Partitioning Granularity Sensitivity (fig17)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config  # noqa: E402
from src.phase1_gis.generate_maps import configure_matplotlib_style  # noqa: E402


def render_fig17_k_sensitivity(
    part_stats: dict[str, Any],
    k_res: dict[str, Any],
    out_path: Path,
) -> None:
    """Render 2-panel 300-DPI figure comparing K in {4, 6, 8} topology trade-offs & 3-seed accuracy."""
    p_by_k = {int(r["K"]): r for r in part_stats["partitions"]}
    r_by_k = {int(r["K"]): r for r in k_res["k_sensitivity"]}
    ks = [4, 6, 8]
    x = np.arange(len(ks))

    comm_mb = [r_by_k[k]["models"]["FedTwin-STGNN (Proposed)"]["comm_mb"] for k in ks]
    cv_pct = [p_by_k[k]["zone_size_cv"] * 100.0 for k in ks]
    edge_cut = [p_by_k[k]["edge_cut_pct"] for k in ks]
    mean_dist_km = [p_by_k[k]["mean_node_to_hub_km"] for k in ks]

    ft_mae = [r_by_k[k]["models"]["FedTwin-STGNN (Proposed)"]["MAE_mean"] for k in ks]
    ft_std = [r_by_k[k]["models"]["FedTwin-STGNN (Proposed)"]["MAE_std"] for k in ks]
    fa_mae = [r_by_k[k]["models"]["Standard FedAvg-GNN"]["MAE_mean"] for k in ks]
    fa_std = [r_by_k[k]["models"]["Standard FedAvg-GNN"]["MAE_std"] for k in ks]
    d5_mae = [r_by_k[k]["models"]["FedTwin-STGNN (Proposed)"]["day5_corridor_MAE"] for k in ks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.9), dpi=300)
    plt.subplots_adjust(wspace=0.38)

    # Panel (a): Topology & Communication Trade-Off
    ax1.axvspan(1 - 0.42, 1 + 0.42, color="#ECFDF5", alpha=0.85, zorder=0)
    w = 0.30
    b_comm = ax1.bar(x - w / 2, comm_mb, width=w, color="#2563EB", edgecolor="#1E3A8A", label="Training Comm. (MB)", zorder=3)
    b_cv = ax1.bar(x + w / 2, cv_pct, width=w, color="#F59E0B", edgecolor="#78350F", label="Zone Size Imbalance CV (%)", zorder=3)
    for bar, val in zip(b_comm, comm_mb):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 0.55, f"{val:.1f} MB", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1E3A8A")
    for bar, val in zip(b_cv, cv_pct):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 0.55, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#92400E")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"K = {k} RSUs\n({'Selected' if k == 6 else 'Coarse' if k == 4 else 'Fine'})" for k in ks], fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0, 42.0)
    ax1.set_ylabel("Training Comm. (MB) / Zone CV (%)", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6, zorder=1)

    ax1_r = ax1.twinx()
    l_cut = ax1_r.plot(x, edge_cut, color="#DC2626", lw=2.3, marker="s", ms=6.2, label="Boundary Edge Cut (%)", zorder=5)
    l_rad = ax1_r.plot(x, mean_dist_km, color="#059669", lw=2.3, ls="--", marker="o", ms=6.2, label="Mean Node-to-Hub Dist (km)", zorder=5)
    for xi, ec, md in zip(x, edge_cut, mean_dist_km):
        ax1_r.annotate(
            f"{ec:.2f}%", (xi, ec), xytext=(0, 10), textcoords="offset points",
            ha="center", fontsize=7.5, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
        )
        ax1_r.annotate(
            f"{md:.2f} km", (xi, md), xytext=(0, -15), textcoords="offset points",
            ha="center", fontsize=7.4, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="#10B981", lw=0.6, alpha=0.92),
        )
    ax1_r.set_ylabel("Edge Cut (%) / Mean Hub Distance (km)", fontsize=9.2, fontweight="bold", color="#7F1D1D")
    ax1_r.set_ylim(0.0, 2.90)

    handles1 = [b_comm, b_cv] + l_cut + l_rad
    labels1 = [h.get_label() for h in handles1]
    ax1.legend(handles1, labels1, loc="upper left", fontsize=7.4, ncol=2, frameon=True, framealpha=0.96)
    ax1.set_title("(a) Partition Topology, Imbalance & Communication Trade-Off", fontsize=10.3, fontweight="bold", pad=9)

    # Panel (b): 3-Seed Accuracy & Day-5 Spillback Robustness
    ax2.axvspan(1 - 0.42, 1 + 0.42, color="#ECFDF5", alpha=0.85, zorder=0)
    w2 = 0.36
    b_ft = ax2.bar(
        x - w2 / 2, ft_mae, yerr=ft_std, capsize=4, width=w2,
        color="#059669", edgecolor="#064E3B", error_kw=dict(ecolor="#064E3B", lw=1.2),
        label="FedTwin-STGNN (Proposed)", zorder=3,
    )
    b_fa = ax2.bar(
        x + w2 / 2, fa_mae, yerr=fa_std, capsize=4, width=w2,
        color="#F59E0B", edgecolor="#78350F", error_kw=dict(ecolor="#78350F", lw=1.2),
        label="Standard FedAvg-GNN", zorder=3,
    )
    for idx_k, (bar, val, sd_v) in enumerate(zip(b_ft, ft_mae, ft_std)):
        lbl = f"{val:.3f}±.{int(round(sd_v*1000)):03d}\n(D5={d5_mae[idx_k]:.3f})"
        ax2.text(bar.get_x() + bar.get_width() / 2.0 - 0.02, val + sd_v + 0.004, lbl, ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#065F46")
    for bar, val, sd_v in zip(b_fa, fa_mae, fa_std):
        ax2.text(bar.get_x() + bar.get_width() / 2.0 + 0.02, val + sd_v + 0.004, f"{val:.3f}\n±.{int(round(sd_v*1000)):03d}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#78350F")

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"K = {k} RSUs\n({'Best Overall' if k == 6 else 'Coarse' if k == 4 else 'Fine'})" for k in ks], fontsize=8.8, fontweight="bold")
    ax2.set_ylim(1.16, 1.315)
    ax2.set_ylabel("3-Seed Day 4 Test MAE (km/h, batch=64)", fontsize=9.2, fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6, zorder=1)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.95)

    badge = (
        "Optimal Sweet Spot K=6:\n"
        "• Lowest Day 4 MAE (1.2233)\n"
        "• Lowest Day 5 Spillback (2.395)\n"
        "• Lowest Zone Imbalance (CV=0.099)\n"
        "• p = 3.75e-128 vs. FedAvg-GNN"
    )
    ax2.text(
        0.98, 0.97, badge,
        transform=ax2.transAxes, ha="right", va="top",
        fontsize=7.3, color="#064E3B",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ECFDF5", edgecolor="#059669", alpha=0.95),
    )
    ax2.set_title("(b) 3-Seed Forecast Accuracy & Spillback Robustness", fontsize=10.3, fontweight="bold", pad=9)

    fig.suptitle(
        "RSU Partitioning Granularity Sensitivity Across K ∈ {4, 6, 8} Contiguous Zones in Irbid Al-Qasabah",
        fontsize=12.4, fontweight="bold", y=1.01,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_matplotlib_style()
    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    maps_dir = PROJECT_ROOT / cfg["paths"]["maps_dir"]
    results_dir = PROJECT_ROOT / "outputs" / "results"

    with open(processed_dir / "irbid_k_partitions_stats.json", "r", encoding="utf-8") as f:
        part_stats = json.load(f)
    with open(results_dir / "phase6_k_sensitivity_results.json", "r", encoding="utf-8") as f:
        k_res = json.load(f)

    out_path = maps_dir / "fig17_k_zone_sensitivity.png"
    render_fig17_k_sensitivity(part_stats, k_res, out_path)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()

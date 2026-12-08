"""Generate Phase 4 Q1 publication figures: Benchmark/Outage, Pareto Eco-Routing, and GIS Route Map."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import geopandas as gpd
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config
from src.phase1_gis.generate_maps import (
    add_scalebar_and_north_arrow,
    apply_geo_axes_formatting,
    configure_matplotlib_style,
)


def plot_benchmark_and_outage(bench: dict[str, Any], out_path: Path) -> None:
    """Create Fig 6: Main Model Benchmark + Ablation & Sensor-Outage Transfer (5% Core IoV)."""
    models = bench["main_benchmark_25pct"]
    outage = bench.get("sensor_outage_transfer", [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=300)

    # Panel (a): Grouped MAE / RMSE across 6 models
    names = [
        m["name"]
        .replace(" (Proposed)", "\n(Proposed)")
        .replace(" (No Graph)", "\n(No Graph)")
        .replace(" (Last IoV)", "\n(Last IoV)")
        .replace("Centralized ", "Centralized\n")
        .replace("Local-Only ", "Local-Only\n")
        .replace("Standard ", "Standard\n")
        for m in models
    ]
    maes = [m["MAE"] for m in models]
    rmses = [m["RMSE"] for m in models]

    x = np.arange(len(models))
    w = 0.36
    b1 = ax1.bar(x - w / 2, maes, w, label="MAE (km/h)", color="#0284C7", alpha=0.9)
    b2 = ax1.bar(x + w / 2, rmses, w, label="RMSE (km/h)", color="#0F172A", alpha=0.85)

    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.annotate(
            f"{h:.2f}",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.2,
        )

    cent_comm = next(m["comm_overhead_mb"] for m in models if "Centralized" in m["name"])
    fed_comm = next(m["comm_overhead_mb"] for m in models if "FedTwin" in m["name"])
    saving_pct = 100.0 * (cent_comm - fed_comm) / max(cent_comm, 1e-6)
    ax1.text(
        0.98,
        0.96,
        f"Comm Savings vs. Raw V2I:\n{fed_comm:.1f} MB vs {cent_comm:.0f} MB ({saving_pct:.1f}% saved)",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#059669", alpha=0.94),
    )

    ax1.set_title("(a) Forecasting Accuracy @ 25% IoV Penetration", pad=8)
    ax1.set_ylabel("Forecasting Error (km/h, Lower is Better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=7.6)
    ax1.set_ylim(0, max(rmses) * 1.24)
    ax1.grid(True, axis="y", linestyle=":", linewidth=0.5, color="#CBD5E1")
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel (b): Sensor-Outage Transfer (Zones 0 & 4 @ 5% IoV) + Ablation highlight
    if outage:
        o_names = [o["model"].replace(" (Proposed)", "\n(Proposed)").replace("Standard ", "Standard\n").replace(" ST-GNN", "\nST-GNN") for o in outage]
        city_mae = [o["city_MAE"] for o in outage]
        core_mae = [o["core_outage_MAE"] for o in outage]
        x2 = np.arange(len(outage))
        w2 = 0.34
        bc = ax2.bar(x2 - w2 / 2, city_mae, w2, label="City-Wide MAE (km/h)", color="#64748B", alpha=0.88)
        bo = ax2.bar(x2 + w2 / 2, core_mae, w2, label="Starved Core Zones Z0+Z4 @ 5% IoV", color="#059669", alpha=0.92)
        for b in list(bc) + list(bo):
            h = b.get_height()
            ax2.annotate(
                f"{h:.3f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )
        ax2.set_title("(b) Cross-RSU Transfer Under Core Sensor Outage (Z0+Z4 @ 5% IoV)", pad=8)
        ax2.set_ylabel("Test Speed MAE (km/h)")
        ax2.set_xticks(x2)
        ax2.set_xticklabels(o_names, fontsize=8.2)
        ax2.set_ylim(0, max(city_mae + core_mae) * 1.24)
        ax2.grid(True, axis="y", linestyle=":", linewidth=0.5, color="#CBD5E1")
        ax2.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_penetration_and_pareto(
    bench: dict[str, Any], eco: dict[str, Any], out_path: Path
) -> None:
    """Create Fig 7: IoV Penetration Sensitivity (10%-100%) & Pareto Eco-Routing Incident Resilience."""
    pen_rows = bench["penetration_sensitivity"]
    pens = [r["penetration_pct"] for r in pen_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5), dpi=300)

    ax1.plot(pens, [r["Local-Only"]["MAE"] for r in pen_rows], color="#DC2626", lw=2.1, ls=":", marker="^", label="Local-Only ST-GNN")
    ax1.plot(pens, [r["FedAvg-GNN"]["MAE"] for r in pen_rows], color="#D97706", lw=2.1, ls="--", marker="s", label="Standard FedAvg-GNN")
    ax1.plot(pens, [r["FedTwin-STGNN"]["MAE"] for r in pen_rows], color="#059669", lw=2.5, marker="o", label="FedTwin-STGNN (Proposed)")

    ax1.set_title("(a) Sparse-Sensor Sensitivity Across IoV Penetration Rates", pad=8)
    ax1.set_xlabel("Connected Vehicle (IoV) Penetration Rate (%)")
    ax1.set_ylabel("Test Speed MAE (km/h)")
    ax1.set_xticks(pens)
    ax1.grid(True, linestyle=":", linewidth=0.5, color="#CBD5E1")
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True)

    # Panel (b): Pareto Frontier on Arterial Incident Affected Trips vs Reactive Routing
    sweep = eco["pareto_incident_sweep"]
    weights = [s["eco_weight_co2"] for s in sweep]
    tt_fed = [s["incident_affected_trips"]["FedTwin Eco-Routing (Proposed)"]["travel_time_saving_pct"] for s in sweep]
    co2_fed = [s["incident_affected_trips"]["FedTwin Eco-Routing (Proposed)"]["co2_saving_pct"] for s in sweep]
    tt_reac = sweep[0]["incident_affected_trips"]["Reactive Real-Time"]["travel_time_saving_pct"]
    co2_reac = sweep[0]["incident_affected_trips"]["Reactive Real-Time"]["co2_saving_pct"]

    x2 = np.arange(len(weights) + 1)
    labels = ["Reactive\n(No Forecast)"] + [f"FedTwin\n$w_{{CO2}}={w:.2f}$" for w in weights]
    tt_vals = [tt_reac] + tt_fed
    co2_vals = [co2_reac] + co2_fed

    w_bar = 0.35
    b_t = ax2.bar(x2 - w_bar / 2, tt_vals, w_bar, label="Travel Time Saved (%)", color="#0284C7", alpha=0.92)
    b_c = ax2.bar(x2 + w_bar / 2, co2_vals, w_bar, label="CO2 Emissions Saved (%)", color="#059669", alpha=0.92)

    for b in list(b_t) + list(b_c):
        h = b.get_height()
        ax2.annotate(
            f"{h:+.1f}%",
            xy=(b.get_x() + b.get_width() / 2, h if h >= 0 else 0),
            xytext=(0, 3 if h >= 0 else -12),
            textcoords="offset points",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=7.3,
            fontweight="bold",
        )

    ax2.axhline(0, color="#334155", linewidth=0.8)
    ax2.set_title("(b) Pareto Eco-Routing Gains on Incident-Affected Trips", pad=8)
    ax2.set_ylabel("Improvement over Static Dijkstra (%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=7.8)
    top_v = max(max(tt_vals + co2_vals), 5.0)
    bot_v = min(min(tt_vals + co2_vals), 0.0)
    ax2.set_ylim(bot_v - 2.5, top_v * 1.28)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.5, color="#CBD5E1")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_irbid_ecorouting_map(
    gdf_full_edges: gpd.GeoDataFrame,
    gdf_art_edges: gpd.GeoDataFrame,
    fed_bundle: np.lib.npyio.NpzFile,
    eco: dict[str, Any],
    sample_routes: list[dict[str, Any]],
    cfg: dict[str, Any],
    out_path: Path,
) -> None:
    """Create Fig 8: GIS Map of Irbid Bottleneck Incident & FedTwin Predictive Eco-Routes."""
    bbox = cfg["bbox"]
    fig, ax = plt.subplots(figsize=(9.8, 8.4), dpi=300)

    gdf_full_edges.plot(ax=ax, color="#E2E8F0", linewidth=0.40, alpha=0.65, zorder=1)
    gdf_art_edges.plot(ax=ax, color="#94A3B8", linewidth=0.95, alpha=0.55, zorder=2)

    # Highlight high-betweenness bottleneck incident edges
    inc_set = set(eco["incident_edge_indices"])
    node_osmid = fed_bundle["node_osmid"]
    edge_index = fed_bundle["edge_index"]
    inc_uv = {
        (int(node_osmid[edge_index[0, i]]), int(node_osmid[edge_index[1, i]]))
        for i in inc_set
    }
    inc_mask = [(int(r["u"]), int(r["v"])) in inc_uv for _, r in gdf_art_edges.iterrows()]
    gdf_inc = gdf_art_edges[inc_mask]
    if not gdf_inc.empty:
        gdf_inc.plot(ax=ax, color="#DC2626", linewidth=3.4, alpha=0.85, zorder=4)

    # Plot Static vs FedTwin routes for the 3 landmark corridors
    for sr in sample_routes:
        s_lats = [c[0] for c in sr["static_coords"]]
        s_lons = [c[1] for c in sr["static_coords"]]
        f_lats = [c[0] for c in sr["fedtwin_coords"]]
        f_lons = [c[1] for c in sr["fedtwin_coords"]]
        ax.plot(s_lons, s_lats, color="#EF4444", lw=2.3, ls="--", alpha=0.9, zorder=6)
        ax.plot(f_lons, f_lats, color="#059669", lw=2.8, ls="-", alpha=0.95, zorder=7)
        # Origin & destination pins
        ax.scatter([f_lons[0], f_lons[-1]], [f_lats[0], f_lats[-1]], s=55, c="#0F172A", edgecolors="white", lw=1.0, zorder=9)

    legend_handles = [
        mlines.Line2D([], [], color="#94A3B8", lw=1.4, label="Arterial Road Network"),
        mlines.Line2D([], [], color="#DC2626", lw=3.2, label="Downtown/Yarmouk Bottleneck Incident (30 Links)"),
        mlines.Line2D([], [], color="#EF4444", lw=2.3, ls="--", label="Static Shortest Route (Enters Congestion)"),
        mlines.Line2D([], [], color="#059669", lw=2.8, ls="-", label="FedTwin Predictive Eco-Route (Detour)"),
    ]

    # Callout summary card for the 3 landmark corridors
    lines = ["Landmark Corridor Gains (w_CO2=0.15):"]
    for sr in sample_routes:
        short_c = sr["corridor"].replace("Princess Basma Hospital", "Basma Hosp.").replace(" (Al-Tall)", "")
        lines.append(f"• {short_c}: {sr['time_saving_pct']:+.1f}% Time | {sr['co2_saving_pct']:+.1f}% CO2")
    ax.text(
        0.98,
        0.02,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.6,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#059669", lw=0.9, alpha=0.94),
        zorder=11,
    )

    apply_geo_axes_formatting(ax, bbox)
    add_scalebar_and_north_arrow(ax, bbox, scale_km=1.0)
    ax.set_title("FedTwin Predictive Eco-Routing vs. Static Congestion Routes in Irbid", pad=10)
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8.0, frameon=True, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_matplotlib_style()
    cfg = load_config()
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    results_dir = PROJECT_ROOT / "outputs" / "results"
    maps_dir = PROJECT_ROOT / cfg["paths"]["maps_dir"]
    maps_dir.mkdir(parents=True, exist_ok=True)

    with open(results_dir / "phase3_benchmark_results.json", "r", encoding="utf-8") as f:
        bench = json.load(f)
    with open(results_dir / "eco_routing_results.json", "r", encoding="utf-8") as f:
        eco = json.load(f)
    with open(results_dir / "sample_routes_comparison.json", "r", encoding="utf-8") as f:
        sample_routes = json.load(f)

    fig6 = maps_dir / "fig6_fedtwin_benchmark_and_ablation.png"
    plot_benchmark_and_outage(bench, fig6)
    print(f"[OK] Rendered {fig6}")

    fig7 = maps_dir / "fig7_iov_penetration_and_eco_routing.png"
    plot_penetration_and_pareto(bench, eco, fig7)
    print(f"[OK] Rendered {fig7}")

    gdf_full = gpd.read_file(raw_dir / "irbid_qasabah_full_edges.geojson")
    gdf_art = gpd.read_file(raw_dir / "irbid_qasabah_arterial_edges.geojson")
    fed = np.load(processed_dir / "irbid_qasabah_fedgraph.npz")
    fig8 = maps_dir / "fig8_irbid_predictive_ecorouting_map.png"
    plot_irbid_ecorouting_map(gdf_full, gdf_art, fed, eco, sample_routes, cfg, fig8)
    print(f"[OK] Rendered {fig8}")


if __name__ == "__main__":
    main()

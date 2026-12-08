"""Generate Phase 2 publication figures: traffic probes map and 2-panel diurnal congestion figure."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import geopandas as gpd
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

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


def generate_probes_figure(
    gdf_full_edges: gpd.GeoDataFrame,
    gdf_edges_zones: gpd.GeoDataFrame,
    probes: list[dict[str, Any]],
    metadata: dict[str, Any],
    cfg: dict[str, Any],
    out_path: Path,
) -> None:
    """Create Fig 3: 18 Strategic Traffic Probe Corridors across the 6 RSU Zones."""
    bbox = cfg["bbox"]
    fig, ax = plt.subplots(figsize=(9.8, 8.4), dpi=300)

    gdf_full_edges.plot(ax=ax, color="#E2E8F0", linewidth=0.40, alpha=0.65, zorder=1)

    zones_meta = {int(z["zone_id"]): z for z in metadata["zones"]}
    legend_handles = []
    for z_id in sorted(zones_meta.keys()):
        color = ZONE_PALETTE[z_id % len(ZONE_PALETTE)]
        z_edges = gdf_edges_zones[
            (~gdf_edges_zones["is_cross_zone"]) & (gdf_edges_zones["zone_id"] == z_id)
        ]
        if not z_edges.empty:
            z_edges.plot(ax=ax, color=color, linewidth=1.25, alpha=0.65, zorder=2)
        legend_handles.append(
            mlines.Line2D([], [], color=color, lw=2.2, label=zones_meta[z_id]["zone_name"])
        )

    # Highlight probe edges and number badges
    probe_eidx = {int(p["graph_edge_idx"]): p for p in probes}
    for p in probes:
        z_id = int(p["zone_id"])
        color = ZONE_PALETTE[z_id % len(ZONE_PALETTE)]
        lon, lat = float(p["lon"]), float(p["lat"])
        ax.scatter(
            [lon],
            [lat],
            s=85,
            c="#FFFFFF",
            edgecolors="#0F172A",
            linewidths=1.5,
            marker="o",
            zorder=8,
        )
        ax.scatter(
            [lon],
            [lat],
            s=30,
            c=color,
            marker="o",
            zorder=9,
        )
        ax.annotate(
            p["probe_id"],
            xy=(lon, lat),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=7.4,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(
                boxstyle="round,pad=0.16",
                facecolor="white",
                edgecolor=color,
                linewidth=0.9,
                alpha=0.93,
            ),
            zorder=10,
        )

    legend_handles.append(
        mlines.Line2D(
            [],
            [],
            color="white",
            marker="o",
            markerfacecolor="white",
            markeredgecolor="#0F172A",
            markersize=7.5,
            label=f"Traffic API Probe ({len(probes)} Corridors)",
        )
    )

    apply_geo_axes_formatting(ax, bbox)
    add_scalebar_and_north_arrow(ax, bbox, scale_km=1.0)
    ax.set_title(
        "Empirical Anchoring Network: 18 Strategic Traffic Probes across 6 RSU Zones",
        pad=10,
    )
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#94A3B8",
        framealpha=0.94,
        fontsize=8.0,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_diurnal_congestion_figure(
    gdf_full_edges: gpd.GeoDataFrame,
    gdf_edges_zones: gpd.GeoDataFrame,
    ts_bundle: np.lib.npyio.NpzFile,
    fed_bundle: np.lib.npyio.NpzFile,
    summary: dict[str, Any],
    cfg: dict[str, Any],
    out_path: Path,
) -> None:
    """Create Fig 4: 2-Panel Diurnal Speed Profiles (Non-IID) & Peak Spatial Congestion Map."""
    bbox = cfg["bbox"]
    edge_features = ts_bundle["edge_features"]  # (T, E, 4)
    if "calibrated_edge_speed_kph" in ts_bundle.files:
        edge_ff_speed = np.maximum(ts_bundle["calibrated_edge_speed_kph"], 5.0)
    else:
        edge_ff_speed = np.maximum(fed_bundle["edge_speed_kph"], 5.0)
    node_osmid = fed_bundle["node_osmid"]
    edge_index = fed_bundle["edge_index"]

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(15.0, 6.4), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.0]}
    )

    # Panel (a): 24h Diurnal Zone Speed Curves
    hours = np.arange(24)
    ax_left.axvspan(7, 9.5, color="#FEE2E2", alpha=0.55, label="Morning Peak (07:00-09:30)")
    ax_left.axvspan(13, 15.5, color="#FEF3C7", alpha=0.55, label="Midday University Peak (13:00-15:30)")
    ax_left.axvspan(17.5, 20.5, color="#E0E7FF", alpha=0.55, label="Evening Peak (17:30-20:30)")

    for z_idx, (z_name, hourly_vals) in enumerate(summary["zone_hourly_speeds_kph"].items()):
        color = ZONE_PALETTE[z_idx % len(ZONE_PALETTE)]
        ax_left.plot(
            hours,
            hourly_vals,
            color=color,
            linewidth=2.0,
            marker="o",
            markersize=3.2,
            label=z_name,
        )

    ax_left.set_title("(a) 24-Hour Diurnal Speed Profiles by RSU Zone (Spatial Non-IID)", pad=8)
    ax_left.set_xlabel("Hour of Day (Local Time)")
    ax_left.set_ylabel("Mean Arterial Speed (km/h)")
    ax_left.set_xlim(0, 23)
    ax_left.set_xticks(range(0, 24, 3))
    ax_left.grid(True, linestyle=":", linewidth=0.5, color="#CBD5E1")
    ax_left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        fontsize=7.6,
        ncol=2,
        frameon=True,
        framealpha=0.95,
    )

    # Panel (b): Peak-Hour Spatial Congestion Ratio Map (08:00-09:00)
    # Use the morning or midday peak hour with lowest network-wide speed
    steps_per_hour = edge_features.shape[0] // 24
    hourly_net_speeds = [
        float(edge_features[h * steps_per_hour : (h + 1) * steps_per_hour, :, 0].mean())
        for h in range(24)
    ]
    peak_h = int(np.argmin(hourly_net_speeds))
    peak_slice = edge_features[peak_h * steps_per_hour : (peak_h + 1) * steps_per_hour, :, 0].mean(axis=0)
    speed_ratio = np.clip(peak_slice / edge_ff_speed, 0.25, 1.05)

    # Map (u_osmid, v_osmid) -> speed_ratio
    uv_ratio: dict[tuple[int, int], float] = {}
    for e_idx in range(edge_index.shape[1]):
        u_osm = int(node_osmid[edge_index[0, e_idx]])
        v_osm = int(node_osmid[edge_index[1, e_idx]])
        uv_ratio.setdefault((u_osm, v_osm), float(speed_ratio[e_idx]))

    edges_plot = gdf_edges_zones.copy()
    edges_plot["speed_ratio"] = [
        uv_ratio.get((int(r["u"]), int(r["v"])), 1.0) for _, r in edges_plot.iterrows()
    ]

    gdf_full_edges.plot(ax=ax_right, color="#E2E8F0", linewidth=0.40, alpha=0.65, zorder=1)
    cmap = plt.get_cmap("RdYlGn")
    norm = mcolors.Normalize(vmin=0.35, vmax=1.0)
    edges_plot.plot(
        ax=ax_right,
        column="speed_ratio",
        cmap=cmap,
        norm=norm,
        linewidth=1.55,
        alpha=0.92,
        zorder=3,
    )

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_right, fraction=0.042, pad=0.025)
    cbar.set_label("Peak Speed Ratio ($v / v_{free}$)", fontsize=8.5)

    apply_geo_axes_formatting(ax_right, bbox)
    add_scalebar_and_north_arrow(ax_right, bbox, scale_km=1.0)
    ax_right.set_title(
        f"(b) Peak-Hour ({peak_h:02d}:00-{peak_h + 1:02d}:00) Spatial Congestion Map",
        pad=8,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_calibration_validation_figure(
    cal_report: dict[str, Any],
    out_path: Path,
) -> None:
    """Create Fig 5: 2-Panel Empirical TomTom Orbis vs. Calibrated SUMO Validation."""
    if "hourly_tomtom_kph" not in cal_report or "zone_comparison" not in cal_report:
        print("[SKIP] calibration_report.json does not contain real_api diurnal fields.")
        return

    hours = np.arange(24)
    tom_h = np.array(cal_report["hourly_tomtom_kph"], dtype=np.float32)
    sumo_h = np.array(cal_report["hourly_sumo_kph"], dtype=np.float32)
    hm = cal_report["hourly_metrics"]
    pm = cal_report["metrics"]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=300)

    # Panel (a): 24-Hour Empirical TomTom Orbis vs Calibrated SUMO curve
    ax_left.axvspan(7, 9.5, color="#FEE2E2", alpha=0.5, label="Morning Peak (07:00-09:30)")
    ax_left.axvspan(13, 15.5, color="#FEF3C7", alpha=0.5, label="Midday Peak (13:00-15:30)")
    ax_left.axvspan(17.5, 20.5, color="#E0E7FF", alpha=0.5, label="Evening Peak (17:30-20:30)")

    ax_left.plot(
        hours, tom_h, color="#0F172A", lw=2.3, marker="o", ms=4.2, label="Empirical TomTom Orbis"
    )
    ax_left.plot(
        hours, sumo_h, color="#0284C7", lw=2.3, ls="--", marker="s", ms=4.0, label="Calibrated SUMO Digital Twin"
    )
    ax_left.fill_between(hours, tom_h, sumo_h, color="#38BDF8", alpha=0.18)

    stats_txt = (
        f"24h Diurnal Fit (n=24h):\n"
        f"  MAE = {hm['hourly_mae_kph']:.2f} km/h\n"
        f"  RMSE = {hm['hourly_rmse_kph']:.2f} km/h\n"
        f"  MAPE = {hm['hourly_mape_pct']:.2f}%\n"
        f"  Pearson r = {hm['pearson_r']:.3f}\n"
        f"Probe-Hour (432 pairs):\n"
        f"  MAPE = {pm['mape_pct']:.2f}%"
    )
    ax_left.text(
        0.03,
        0.05,
        stats_txt,
        transform=ax_left.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.8,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#64748B", alpha=0.94),
    )

    ax_left.set_title("(a) 24-Hour Empirical TomTom vs. Calibrated SUMO Speed", pad=8)
    ax_left.set_xlabel("Hour of Day (Jordan Local Time)")
    ax_left.set_ylabel("Mean Probe Corridor Speed (km/h)")
    ax_left.set_xlim(0, 23)
    ax_left.set_xticks(range(0, 24, 3))
    ax_left.grid(True, linestyle=":", linewidth=0.5, color="#CBD5E1")
    ax_left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fontsize=7.6,
        ncol=2,
        frameon=True,
        framealpha=0.95,
    )

    # Panel (b): Per-RSU-Zone Grouped Bar Comparison
    zones = cal_report["zone_comparison"]
    z_labels = [z["zone_name"].replace("RSU-", "Z").replace(" (", "\n(") for z in zones]
    tom_z = [z["tomtom_mean_kph"] for z in zones]
    sumo_z = [z["sumo_mean_kph"] for z in zones]

    x = np.arange(len(zones))
    width = 0.36
    bars1 = ax_right.bar(x - width / 2, tom_z, width, label="TomTom Orbis (Real)", color="#0F172A", alpha=0.88)
    bars2 = ax_right.bar(x + width / 2, sumo_z, width, label="Calibrated SUMO", color="#0284C7", alpha=0.88)

    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax_right.annotate(
            f"{h:.1f}",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#1E293B",
        )

    ax_right.set_title("(b) Per-RSU Zone Mean Speed Agreement (Irbid Al-Qasabah)", pad=8)
    ax_right.set_ylabel("Mean Corridor Speed (km/h)")
    ax_right.set_xticks(x)
    ax_right.set_xticklabels(z_labels, fontsize=7.6)
    ax_right.set_ylim(0, max(tom_z + sumo_z) * 1.18)
    ax_right.grid(True, axis="y", linestyle=":", linewidth=0.5, color="#CBD5E1")
    ax_right.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.94)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_matplotlib_style()
    cfg = load_config()
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    maps_dir = PROJECT_ROOT / cfg["paths"]["maps_dir"]
    maps_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading GIS layers, probe specs, and SUMO tensors...")
    gdf_full_edges = gpd.read_file(raw_dir / "irbid_qasabah_full_edges.geojson")
    gdf_edges_zones = gpd.read_file(processed_dir / "irbid_arterial_edges_zones.geojson")
    with open(PROJECT_ROOT / "configs" / "traffic_probes.json", "r", encoding="utf-8") as f:
        probes = json.load(f)["probes"]
    with open(processed_dir / "irbid_qasabah_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(processed_dir / "digital_twin_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    fed_bundle = np.load(processed_dir / "irbid_qasabah_fedgraph.npz")
    ts_bundle = np.load(processed_dir / "irbid_qasabah_traffic_timeseries.npz")

    fig3_path = maps_dir / "fig3_irbid_traffic_probes_and_sumo.png"
    print(f"[2/4] Rendering {fig3_path.name} (300 DPI)...")
    generate_probes_figure(gdf_full_edges, gdf_edges_zones, probes, metadata, cfg, fig3_path)

    fig4_path = maps_dir / "fig4_irbid_diurnal_congestion_map.png"
    print(f"[3/4] Rendering {fig4_path.name} (300 DPI)...")
    generate_diurnal_congestion_figure(
        gdf_full_edges, gdf_edges_zones, ts_bundle, fed_bundle, summary, cfg, fig4_path
    )

    cal_path = processed_dir / "calibration_report.json"
    if cal_path.exists():
        with open(cal_path, "r", encoding="utf-8") as f:
            cal_report = json.load(f)
        fig5_path = maps_dir / "fig5_tomtom_sumo_calibration_validation.png"
        print(f"[4/4] Rendering {fig5_path.name} (300 DPI)...")
        generate_calibration_validation_figure(cal_report, fig5_path)
    print("      Phase 2 figures generated successfully.")


if __name__ == "__main__":
    main()

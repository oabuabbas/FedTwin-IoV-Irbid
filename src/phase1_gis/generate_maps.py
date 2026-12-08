"""Generate publication-grade static maps (300 DPI) and interactive Folium HTML map for Irbid Al-Qasabah."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT_GUARD = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT_GUARD) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_GUARD))

import folium
import geopandas as gpd
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

from src.phase1_gis.extract_irbid_network import (
    PROJECT_ROOT,
    load_config,
    normalize_highway_class,
)


# Colorblind-safe Okabe-Ito inspired palette for 6 RSU zones
ZONE_PALETTE = [
    "#0072B2",  # Blue
    "#E69F00",  # Orange
    "#009E73",  # Bluish Green
    "#CC79A7",  # Reddish Purple
    "#56B4E9",  # Sky Blue
    "#D55E00",  # Vermilion
]


def configure_matplotlib_style() -> None:
    """Set clean academic figure defaults."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.8,
        }
    )


def add_scalebar_and_north_arrow(
    ax: plt.Axes,
    bbox: dict[str, float],
    scale_km: float = 1.0,
) -> None:
    """Draw an accurate metric scale bar and North arrow on a WGS84 lat/lon axis."""
    mean_lat = 0.5 * (bbox["north"] + bbox["south"])
    deg_lon_per_km = 1.0 / (111.32 * math.cos(math.radians(mean_lat)))
    bar_deg = scale_km * deg_lon_per_km

    x0 = bbox["west"] + 0.04 * (bbox["east"] - bbox["west"])
    y0 = bbox["south"] + 0.045 * (bbox["north"] - bbox["south"])
    dy = 0.008 * (bbox["north"] - bbox["south"])

    # White backing pill behind scale bar
    pad_x = 0.008 * (bbox["east"] - bbox["west"])
    pad_y = 0.014 * (bbox["north"] - bbox["south"])
    rect = plt.Rectangle(
        (x0 - pad_x, y0 - pad_y),
        bar_deg + 2 * pad_x,
        0.045 * (bbox["north"] - bbox["south"]),
        facecolor="white",
        edgecolor="#94A3B8",
        linewidth=0.6,
        alpha=0.92,
        zorder=8,
    )
    ax.add_patch(rect)

    ax.plot([x0, x0 + bar_deg], [y0, y0], color="#0F172A", linewidth=2.4, zorder=9)
    ax.plot([x0, x0], [y0 - dy * 0.5, y0 + dy * 0.5], color="#0F172A", linewidth=1.6, zorder=9)
    ax.plot(
        [x0 + bar_deg, x0 + bar_deg],
        [y0 - dy * 0.5, y0 + dy * 0.5],
        color="#0F172A",
        linewidth=1.6,
        zorder=9,
    )
    ax.text(
        x0 + 0.5 * bar_deg,
        y0 + dy * 1.1,
        f"{scale_km:g} km",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#0F172A",
        zorder=10,
    )

    # North arrow in top-right
    nx_pos = bbox["east"] - 0.05 * (bbox["east"] - bbox["west"])
    ny_top = bbox["north"] - 0.05 * (bbox["north"] - bbox["south"])
    ny_bot = ny_top - 0.065 * (bbox["north"] - bbox["south"])
    ax.annotate(
        "N",
        xy=(nx_pos, ny_top),
        xytext=(nx_pos, ny_bot),
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#0F172A",
        arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=1.8, mutation_scale=14),
        bbox=dict(boxstyle="circle,pad=0.18", facecolor="white", edgecolor="#94A3B8", alpha=0.9),
        zorder=10,
    )


def map_highway_tier(hw_val: Any) -> str:
    """Group OSM highway values into clean visual hierarchy tiers."""
    hw = normalize_highway_class(hw_val).split(",")[0].strip()
    if hw in {"motorway", "motorway_link", "trunk", "trunk_link"}:
        return "Trunk / Highway"
    if hw in {"primary", "primary_link"}:
        return "Primary Arterial"
    if hw in {"secondary", "secondary_link"}:
        return "Secondary Arterial"
    return "Tertiary Connector"


def apply_geo_axes_formatting(ax: plt.Axes, bbox: dict[str, float]) -> None:
    """Apply proper geographic aspect ratio, bounds, and grid formatting."""
    mean_lat = 0.5 * (bbox["north"] + bbox["south"])
    ax.set_aspect(1.0 / math.cos(math.radians(mean_lat)))
    ax.set_xlim(bbox["west"], bbox["east"])
    ax.set_ylim(bbox["south"], bbox["north"])
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(True, linestyle=":", linewidth=0.45, color="#CBD5E1", alpha=0.8, zorder=0)


def plot_landmarks(ax: plt.Axes, landmarks: dict[str, dict[str, Any]]) -> None:
    """Plot key Irbid landmarks with non-overlapping callout offsets."""
    offsets = {
        "Downtown Irbid (Al-Tall)": (14, 14),
        "Yarmouk University": (16, -16),
        "Princess Basma Hospital": (-12, -22),
        "Al-Bariha": (-12, 16),
    }
    for name, info in landmarks.items():
        lat, lon = float(info["lat"]), float(info["lon"])
        dx, dy = offsets.get(name, (12, 12))
        ha = "left" if dx >= 0 else "right"
        ax.scatter(
            [lon],
            [lat],
            s=75,
            c="#DC2626",
            edgecolors="white",
            linewidths=1.3,
            marker="D",
            zorder=9,
        )
        ax.annotate(
            name.replace(" (Al-Tall)", "\n(Al-Tall)"),
            xy=(lon, lat),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color="#1E293B",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="white",
                edgecolor="#DC2626",
                linewidth=0.7,
                alpha=0.92,
            ),
            arrowprops=dict(arrowstyle="-", color="#DC2626", lw=0.9),
            zorder=10,
        )


def generate_study_area_figure(
    gdf_full_edges: gpd.GeoDataFrame,
    gdf_art_edges: gpd.GeoDataFrame,
    cfg: dict[str, Any],
    out_path: Path,
) -> None:
    """Create Fig 1: Irbid (Al-Qasabah) Study Area & Arterial Road Hierarchy."""
    bbox = cfg["bbox"]
    fig, ax = plt.subplots(figsize=(9.5, 8.2), dpi=300)

    # Layer 1: Full urban drivable network backdrop
    gdf_full_edges.plot(ax=ax, color="#CBD5E1", linewidth=0.45, alpha=0.65, zorder=1)

    # Layer 2: Arterial hierarchy
    art = gdf_art_edges.copy()
    art["tier"] = art["highway"].apply(map_highway_tier)
    tier_styles = [
        ("Tertiary Connector", "#0F766E", 0.95, 2),
        ("Secondary Arterial", "#1D4ED8", 1.35, 3),
        ("Primary Arterial", "#D97706", 1.85, 4),
        ("Trunk / Highway", "#991B1B", 2.40, 5),
    ]
    legend_handles = [
        mlines.Line2D([], [], color="#CBD5E1", lw=1.0, label="Local / Residential Roads")
    ]
    for tier_name, color, lw, zord in tier_styles:
        sub = art[art["tier"] == tier_name]
        if not sub.empty:
            sub.plot(ax=ax, color=color, linewidth=lw, alpha=0.92, zorder=zord)
            legend_handles.append(
                mlines.Line2D([], [], color=color, lw=lw + 0.4, label=tier_name)
            )

    # Layer 3: Key landmarks
    plot_landmarks(ax, cfg["landmarks"])
    legend_handles.append(
        mlines.Line2D(
            [],
            [],
            color="white",
            marker="D",
            markerfacecolor="#DC2626",
            markeredgecolor="white",
            markersize=7,
            label="Key Urban Hub / Landmark",
        )
    )

    apply_geo_axes_formatting(ax, bbox)
    add_scalebar_and_north_arrow(ax, bbox, scale_km=1.0)
    ax.set_title(
        "Study Area: Irbid City (Al-Qasabah) — Road Network Hierarchy & Key Hubs",
        pad=10,
    )
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#94A3B8",
        framealpha=0.94,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_rsu_zones_figure(
    gdf_full_edges: gpd.GeoDataFrame,
    gdf_nodes_zones: gpd.GeoDataFrame,
    gdf_edges_zones: gpd.GeoDataFrame,
    gdf_hubs: gpd.GeoDataFrame,
    metadata: dict[str, Any],
    cfg: dict[str, Any],
    out_path: Path,
) -> None:
    """Create Fig 2: Contiguous RSU Federated Zone Partitioning & Cross-Zone Boundary Links."""
    bbox = cfg["bbox"]
    fig, ax = plt.subplots(figsize=(9.8, 8.4), dpi=300)

    # Backdrop
    gdf_full_edges.plot(ax=ax, color="#E2E8F0", linewidth=0.40, alpha=0.70, zorder=1)

    legend_handles = []
    zones_meta = {z["zone_id"]: z for z in metadata["zones"]}

    # Internal edges and nodes per zone
    for z_id in sorted(zones_meta.keys()):
        color = ZONE_PALETTE[z_id % len(ZONE_PALETTE)]
        z_edges = gdf_edges_zones[
            (~gdf_edges_zones["is_cross_zone"]) & (gdf_edges_zones["zone_id"] == z_id)
        ]
        if not z_edges.empty:
            z_edges.plot(ax=ax, color=color, linewidth=1.45, alpha=0.88, zorder=3)

        z_nodes = gdf_nodes_zones[gdf_nodes_zones["zone_id"] == z_id]
        if not z_nodes.empty:
            z_nodes.plot(ax=ax, color=color, markersize=5.5, alpha=0.75, zorder=4)

        z_info = zones_meta[z_id]
        legend_handles.append(
            mlines.Line2D(
                [],
                [],
                color=color,
                lw=2.4,
                label=f"{z_info['zone_name']} (n={z_info['num_nodes']})",
            )
        )

    # Cross-zone boundary edges
    cross_edges = gdf_edges_zones[gdf_edges_zones["is_cross_zone"]]
    if not cross_edges.empty:
        cross_edges.plot(
            ax=ax,
            color="#0F172A",
            linewidth=1.85,
            linestyle="--",
            alpha=0.92,
            zorder=6,
        )
        legend_handles.append(
            mlines.Line2D(
                [],
                [],
                color="#0F172A",
                lw=1.8,
                ls="--",
                label=f"Cross-Zone Boundary Links ({metadata['num_cross_zone_edges']})",
            )
        )

    # Boundary nodes highlighted
    b_nodes = gdf_nodes_zones[gdf_nodes_zones["is_boundary"]]
    if not b_nodes.empty:
        b_nodes.plot(
            ax=ax,
            facecolor="white",
            edgecolor="#0F172A",
            linewidth=0.8,
            markersize=16,
            zorder=7,
        )

    # Optimal RSU Hub markers
    for _, row in gdf_hubs.iterrows():
        z_id = int(row["zone_id"])
        color = ZONE_PALETTE[z_id % len(ZONE_PALETTE)]
        lon, lat = float(row["rsu_hub_lon"]), float(row["rsu_hub_lat"])
        ax.scatter(
            [lon],
            [lat],
            s=210,
            c="#FACC15",
            edgecolors="#0F172A",
            linewidths=1.2,
            marker="*",
            zorder=10,
        )
        ax.annotate(
            f"RSU-{z_id}",
            xy=(lon, lat),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="#FEF9C3",
                edgecolor=color,
                linewidth=1.1,
                alpha=0.94,
            ),
            zorder=11,
        )

    legend_handles.append(
        mlines.Line2D(
            [],
            [],
            color="white",
            marker="*",
            markerfacecolor="#FACC15",
            markeredgecolor="#0F172A",
            markersize=11,
            label="Optimal RSU Hub (Centrality)",
        )
    )

    apply_geo_axes_formatting(ax, bbox)
    add_scalebar_and_north_arrow(ax, bbox, scale_km=1.0)
    ax.set_title(
        "FedTwin-IoV Partitioning: 6 Contiguous RSU Zones & Cross-Zone Boundary Graph",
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

    # Summary stats box in bottom-right
    summary_text = (
        f"Arterial Nodes: {metadata['num_nodes']}\n"
        f"Directed Edges: {metadata['num_directed_edges']}\n"
        f"RSU Zones (K): {metadata['num_zones']} (All Connected)\n"
        f"Boundary Nodes: {metadata['num_boundary_nodes']}\n"
        f"Cross-Zone Cut: {metadata['cross_zone_cut_ratio'] * 100:.2f}%"
    )
    ax.text(
        0.98,
        0.02,
        summary_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        color="#0F172A",
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="white",
            edgecolor="#64748B",
            linewidth=0.8,
            alpha=0.93,
        ),
        zorder=11,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_interactive_map(
    gdf_edges_zones: gpd.GeoDataFrame,
    gdf_hubs: gpd.GeoDataFrame,
    metadata: dict[str, Any],
    cfg: dict[str, Any],
    out_path: Path,
) -> None:
    """Create interactive Folium HTML map with toggleable layers."""
    bbox = cfg["bbox"]
    center_lat = 0.5 * (bbox["north"] + bbox["south"])
    center_lon = 0.5 * (bbox["east"] + bbox["west"])

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=13,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    fg_zones = folium.FeatureGroup(name="RSU Federated Zones (Edges)", show=True)
    fg_cross = folium.FeatureGroup(name="Cross-Zone Boundary Links", show=True)
    fg_hubs = folium.FeatureGroup(name="Optimal RSU Hubs", show=True)
    fg_landmarks = folium.FeatureGroup(name="Key Irbid Landmarks", show=True)

    for _, row in gdf_edges_zones.iterrows():
        geom = row.geometry
        if geom is None:
            continue
        coords = [(lat, lon) for lon, lat in geom.coords]
        is_cross = bool(row["is_cross_zone"])
        z_id = int(row["zone_id"]) if int(row["zone_id"]) >= 0 else int(row["src_zone"])
        color = "#0F172A" if is_cross else ZONE_PALETTE[z_id % len(ZONE_PALETTE)]

        popup_html = (
            f"<b>Road:</b> {row.get('name', 'Unnamed')}<br>"
            f"<b>Class:</b> {row.get('highway', 'N/A')}<br>"
            f"<b>Length:</b> {float(row.get('length', 0.0)):.1f} m<br>"
            f"<b>Free-flow Speed:</b> {float(row.get('speed_kph', 0.0)):.1f} km/h<br>"
            f"<b>Zone:</b> {'Cross-Zone (' + str(row['src_zone']) + '->' + str(row['dst_zone']) + ')' if is_cross else 'Zone ' + str(z_id)}"
        )

        line = folium.PolyLine(
            locations=coords,
            color=color,
            weight=3.2 if is_cross else 2.6,
            opacity=0.9 if is_cross else 0.78,
            dash_array="6, 5" if is_cross else None,
            popup=folium.Popup(popup_html, max_width=280),
        )
        line.add_to(fg_cross if is_cross else fg_zones)

    for _, row in gdf_hubs.iterrows():
        z_id = int(row["zone_id"])
        color = ZONE_PALETTE[z_id % len(ZONE_PALETTE)]
        popup_html = (
            f"<b>{row['zone_name']}</b><br>"
            f"<b>Nodes:</b> {row['num_nodes']}<br>"
            f"<b>Internal Directed Edges:</b> {row['num_internal_directed_edges']}<br>"
            f"<b>Boundary Nodes:</b> {row['num_boundary_nodes']}<br>"
            f"<b>Connected:</b> {row['is_connected']}<br>"
            f"<b>OSM Hub ID:</b> {row['rsu_hub_osmid']}"
        )
        folium.CircleMarker(
            location=[float(row["rsu_hub_lat"]), float(row["rsu_hub_lon"])],
            radius=9,
            color="#0F172A",
            weight=2,
            fill=True,
            fill_color=color,
            fill_opacity=0.95,
            tooltip=f"{row['zone_name']} Hub",
            popup=folium.Popup(popup_html, max_width=300),
        ).add_to(fg_hubs)

    for name, info in cfg["landmarks"].items():
        folium.Marker(
            location=[float(info["lat"]), float(info["lon"])],
            tooltip=name,
            popup=f"<b>{name}</b><br>Category: {info['category']}",
            icon=folium.Icon(color="red", icon="info-sign"),
        ).add_to(fg_landmarks)

    fg_zones.add_to(m)
    fg_cross.add_to(m)
    fg_hubs.add_to(m)
    fg_landmarks.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)

    m.save(str(out_path))


def main() -> None:
    configure_matplotlib_style()
    cfg = load_config()
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    maps_dir = PROJECT_ROOT / cfg["paths"]["maps_dir"]
    maps_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading GIS layers and RSU metadata...")
    gdf_full_edges = gpd.read_file(raw_dir / "irbid_qasabah_full_edges.geojson")
    gdf_art_edges = gpd.read_file(raw_dir / "irbid_qasabah_arterial_edges.geojson")
    gdf_nodes_zones = gpd.read_file(processed_dir / "irbid_arterial_nodes_zones.geojson")
    gdf_edges_zones = gpd.read_file(processed_dir / "irbid_arterial_edges_zones.geojson")
    gdf_hubs = gpd.read_file(processed_dir / "irbid_rsu_hubs.geojson")

    with open(processed_dir / "irbid_qasabah_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    fig1_path = maps_dir / "fig1_irbid_qasabah_study_area.png"
    print(f"[2/4] Rendering {fig1_path.name} (300 DPI)...")
    generate_study_area_figure(gdf_full_edges, gdf_art_edges, cfg, fig1_path)

    fig2_path = maps_dir / "fig2_irbid_rsu_federated_zones.png"
    print(f"[3/4] Rendering {fig2_path.name} (300 DPI)...")
    generate_rsu_zones_figure(
        gdf_full_edges, gdf_nodes_zones, gdf_edges_zones, gdf_hubs, metadata, cfg, fig2_path
    )

    html_path = maps_dir / "irbid_qasabah_interactive.html"
    print(f"[4/4] Building interactive Folium map {html_path.name}...")
    generate_interactive_map(gdf_edges_zones, gdf_hubs, metadata, cfg, html_path)
    print("      All maps generated successfully.")


if __name__ == "__main__":
    main()

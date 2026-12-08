"""Generate 4 publication-ready hero cartographic maps (fig9-fig12) for FedTwin-IoV Irbid."""

from __future__ import annotations

from collections import Counter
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
from pyproj import Transformer
from shapely.geometry import MultiPoint, Point, box
from shapely.ops import transform as shapely_transform, unary_union
from shapely import voronoi_polygons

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


def build_uv_edge_lookup(fed: np.lib.npyio.NpzFile) -> dict[tuple[int, int], int]:
    """Map (u_osmid, v_osmid) -> edge_idx in fedgraph.npz."""
    node_osmid = fed["node_osmid"]
    edge_index = fed["edge_index"]
    uv: dict[tuple[int, int], int] = {}
    for i in range(edge_index.shape[1]):
        uv.setdefault((int(node_osmid[edge_index[0, i]]), int(node_osmid[edge_index[1, i]])), i)
    return uv


def compute_exact_zone_voronoi_polygons(
    node_latlon: np.ndarray,
    node_zone: np.ndarray,
    bbox: dict[str, float],
    num_zones: int,
) -> dict[int, Any]:
    """Partition the study bounding box cleanly using Voronoi cells of all arterial nodes grouped by zone."""
    study_box = box(bbox["west"], bbox["south"], bbox["east"], bbox["north"])
    # Jitter identically located endpoints slightly if any, though OSM nodes are unique
    pts = [Point(float(lon), float(lat)) for lat, lon in node_latlon]
    mp = MultiPoint(pts)
    cells = list(voronoi_polygons(mp, extend_to=study_box).geoms)

    # Match each Voronoi cell to its containing node (centroid / point-in-polygon)
    # Build spatial index via GeoSeries for fast exact matching
    gs_cells = gpd.GeoSeries([c.intersection(study_box) for c in cells])
    gs_pts = gpd.GeoSeries(pts)
    joined = gpd.sjoin(
        gpd.GeoDataFrame({"zone": node_zone}, geometry=gs_pts),
        gpd.GeoDataFrame(geometry=gs_cells),
        how="inner",
        predicate="within",
    )

    zone_polys: dict[int, Any] = {}
    for z in range(num_zones):
        cell_indices = joined.loc[joined["zone"] == z, "index_right"].unique()
        if len(cell_indices) > 0:
            zone_polys[z] = unary_union([gs_cells.iloc[i] for i in cell_indices])
    return zone_polys


def make_wgs84_circle(
    lat: float,
    lon: float,
    radius_m: float,
    to_utm: Transformer,
    to_wgs: Transformer,
):
    """Create an accurate metric buffer circle in UTM 36N projected back to WGS84."""
    ux, uy = to_utm.transform(lon, lat)
    circle_utm = Point(ux, uy).buffer(radius_m, resolution=64)
    return shapely_transform(lambda x, y, z=None: to_wgs.transform(x, y), circle_utm)


def generate_fig9_voronoi_and_topology(
    gdf_full_edges: gpd.GeoDataFrame,
    gdf_edges_zones: gpd.GeoDataFrame,
    gdf_hubs: gpd.GeoDataFrame,
    fed: np.lib.npyio.NpzFile,
    metadata: dict[str, Any],
    cfg: dict[str, Any],
    out_path: Path,
) -> None:
    """Fig 9: Exact RSU Voronoi Service Territories, V2I Radio Halos & Inter-RSU Federated Mesh."""
    bbox = cfg["bbox"]
    num_zones = int(metadata["num_zones"])
    node_latlon = fed["node_latlon"]
    node_zone = fed["node_zone"]
    edge_index = fed["edge_index"]

    to_utm = Transformer.from_crs(cfg["crs_wgs84"], cfg["crs_projected"], always_xy=True)
    to_wgs = Transformer.from_crs(cfg["crs_projected"], cfg["crs_wgs84"], always_xy=True)

    fig, ax = plt.subplots(figsize=(10.2, 8.6), dpi=300)

    # 1. Soft Voronoi territory fills
    zone_polys = compute_exact_zone_voronoi_polygons(node_latlon, node_zone, bbox, num_zones)
    for z, poly in zone_polys.items():
        color = ZONE_PALETTE[z % len(ZONE_PALETTE)]
        gpd.GeoSeries([poly]).plot(
            ax=ax, facecolor=color, edgecolor=color, alpha=0.14, linewidth=1.2, zorder=1
        )
        gpd.GeoSeries([poly]).boundary.plot(
            ax=ax, color=color, linewidth=1.4, linestyle=":", alpha=0.75, zorder=2
        )

    # 2. Faint local road backdrop & zone-colored arterial edges
    gdf_full_edges.plot(ax=ax, color="#94A3B8", linewidth=0.35, alpha=0.30, zorder=2)
    for z in range(num_zones):
        color = ZONE_PALETTE[z % len(ZONE_PALETTE)]
        ze = gdf_edges_zones[(~gdf_edges_zones["is_cross_zone"]) & (gdf_edges_zones["zone_id"] == z)]
        if not ze.empty:
            ze.plot(ax=ax, color=color, linewidth=1.25, alpha=0.82, zorder=3)

    # 3. Metric V2I radio coverage halos (1.0 km and 1.5 km) around RSU hubs
    hub_coords = {}
    for _, row in gdf_hubs.iterrows():
        z = int(row["zone_id"])
        lat, lon = float(row["rsu_hub_lat"]), float(row["rsu_hub_lon"])
        hub_coords[z] = (lat, lon)
        color = ZONE_PALETTE[z % len(ZONE_PALETTE)]
        ring_1km = make_wgs84_circle(lat, lon, 1000.0, to_utm, to_wgs)
        ring_15km = make_wgs84_circle(lat, lon, 1500.0, to_utm, to_wgs)
        gpd.GeoSeries([ring_1km]).boundary.plot(
            ax=ax, color=color, linewidth=1.1, linestyle="--", alpha=0.75, zorder=5
        )
        gpd.GeoSeries([ring_15km]).boundary.plot(
            ax=ax, color=color, linewidth=0.8, linestyle="-.", alpha=0.45, zorder=5
        )

    # 4. Inter-RSU Federated Boundary Communication Mesh (edge counts between zones)
    pair_counts: Counter[tuple[int, int]] = Counter()
    src, dst = edge_index[0], edge_index[1]
    for u, v in zip(src.tolist(), dst.tolist()):
        zu, zv = int(node_zone[u]), int(node_zone[v])
        if zu != zv:
            pair = (min(zu, zv), max(zu, zv))
            pair_counts[pair] += 1

    for (z1, z2), cnt in pair_counts.items():
        lat1, lon1 = hub_coords[z1]
        lat2, lon2 = hub_coords[z2]
        ax.plot(
            [lon1, lon2],
            [lat1, lat2],
            color="#0F172A",
            linewidth=1.4 + 0.16 * cnt,
            alpha=0.82,
            zorder=7,
        )
        mid_lon, mid_lat = 0.5 * (lon1 + lon2), 0.5 * (lat1 + lat2)
        ax.text(
            mid_lon,
            mid_lat,
            f"{cnt}",
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="circle,pad=0.22", facecolor="white", edgecolor="#0F172A", lw=0.9),
            zorder=9,
        )

    # 5. Optimal RSU Hubs
    for z, (lat, lon) in hub_coords.items():
        color = ZONE_PALETTE[z % len(ZONE_PALETTE)]
        ax.scatter([lon], [lat], s=230, c="#FACC15", edgecolors="#0F172A", lw=1.4, marker="*", zorder=10)
        ax.annotate(
            f"RSU-{z}",
            xy=(lon, lat),
            xytext=(9, 9),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEF9C3", edgecolor=color, lw=1.2, alpha=0.95),
            zorder=11,
        )

    legend_handles = [
        mpatches.Patch(
            facecolor=ZONE_PALETTE[z["zone_id"] % len(ZONE_PALETTE)],
            edgecolor=ZONE_PALETTE[z["zone_id"] % len(ZONE_PALETTE)],
            alpha=0.35,
            label=f"{z['zone_name']} ({z['num_nodes']} nodes)",
        )
        for z in metadata["zones"]
    ]
    legend_handles.extend(
        [
            mlines.Line2D([], [], color="#475569", lw=1.2, ls="--", label="V2I Coverage Halo (1.0 / 1.5 km)"),
            mlines.Line2D([], [], color="#0F172A", lw=2.4, label=f"Inter-RSU Boundary Mesh ({metadata['num_cross_zone_edges']} links)"),
            mlines.Line2D([], [], color="white", marker="*", markerfacecolor="#FACC15", markeredgecolor="#0F172A", ms=11, label="Optimal RSU Hub"),
        ]
    )

    apply_geo_axes_formatting(ax, bbox)
    add_scalebar_and_north_arrow(ax, bbox, scale_km=1.0)
    ax.set_title("RSU Voronoi Territories, V2I Radio Halos & Inter-RSU Federated Mesh", pad=10)
    ax.legend(handles=legend_handles, loc="upper left", fontsize=7.8, frameon=True, framealpha=0.94)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig10_small_multiples(
    gdf_full_edges: gpd.GeoDataFrame,
    gdf_nodes_zones: gpd.GeoDataFrame,
    gdf_edges_zones: gpd.GeoDataFrame,
    gdf_hubs: gpd.GeoDataFrame,
    fed: np.lib.npyio.NpzFile,
    cal_speeds: np.ndarray,
    metadata: dict[str, Any],
    cfg: dict[str, Any],
    out_path: Path,
) -> None:
    """Fig 10: 2x3 Small-Multiples Architectural Atlas of the 6 RSU Subgraphs."""
    uv_to_eidx = build_uv_edge_lookup(fed)
    edges_spd = gdf_edges_zones.copy()
    edges_spd["cal_speed_kph"] = [
        float(cal_speeds[uv_to_eidx[(int(r["u"]), int(r["v"]))]])
        if (int(r["u"]), int(r["v"])) in uv_to_eidx
        else float(r.get("speed_kph", 25.0))
        for _, r in edges_spd.iterrows()
    ]

    cmap = plt.get_cmap("plasma")
    norm = mcolors.Normalize(vmin=15.0, vmax=45.0)

    fig, axes = plt.subplots(2, 3, figsize=(15.2, 9.8), dpi=300)
    axes_flat = axes.ravel()
    mean_lat = 0.5 * (cfg["bbox"]["north"] + cfg["bbox"]["south"])
    aspect = 1.0 / math.cos(math.radians(mean_lat))

    for z_info in metadata["zones"]:
        z = int(z_info["zone_id"])
        ax = axes_flat[z]

        z_nodes = gdf_nodes_zones[gdf_nodes_zones["zone_id"] == z]
        z_edges_int = edges_spd[(~edges_spd["is_cross_zone"]) & (edges_spd["zone_id"] == z)]
        z_edges_cross = edges_spd[
            (edges_spd["is_cross_zone"]) & ((edges_spd["src_zone"] == z) | (edges_spd["dst_zone"] == z))
        ]

        minx, miny, maxx, maxy = z_nodes.total_bounds
        pad_x = max((maxx - minx) * 0.14, 0.003)
        pad_y = max((maxy - miny) * 0.14, 0.003)
        ax.set_xlim(minx - pad_x, maxx + pad_x)
        ax.set_ylim(miny - pad_y, maxy + pad_y)
        ax.set_aspect(aspect)

        # Clip/plot context
        gdf_full_edges.plot(ax=ax, color="#E2E8F0", linewidth=0.4, alpha=0.6, zorder=1)
        if not z_edges_cross.empty:
            z_edges_cross.plot(ax=ax, color="#0F172A", linewidth=1.6, ls="--", alpha=0.85, zorder=2)
        if not z_edges_int.empty:
            z_edges_int.plot(
                ax=ax, column="cal_speed_kph", cmap=cmap, norm=norm, linewidth=2.1, alpha=0.95, zorder=3
            )

        b_nodes = z_nodes[z_nodes["is_boundary"]]
        if not b_nodes.empty:
            b_nodes.plot(ax=ax, facecolor="white", edgecolor="#DC2626", lw=1.2, markersize=26, zorder=5)

        hub = gdf_hubs[gdf_hubs["zone_id"] == z].iloc[0]
        ax.scatter(
            [float(hub["rsu_hub_lon"])],
            [float(hub["rsu_hub_lat"])],
            s=220,
            c="#FACC15",
            edgecolors="#0F172A",
            lw=1.3,
            marker="*",
            zorder=7,
        )

        mean_z_spd = float(z_edges_int["cal_speed_kph"].mean()) if not z_edges_int.empty else 25.0
        ax.set_title(
            f"{z_info['zone_name']}\n"
            f"N={z_info['num_nodes']} | E_int={z_info['num_internal_directed_edges']} | "
            f"B_gw={z_info['num_boundary_nodes']} | v̄={mean_z_spd:.1f} km/h",
            fontsize=9.2,
            fontweight="bold",
            pad=6,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    # Shared dedicated colorbar axis + compact legend at bottom (zero overlap)
    fig.subplots_adjust(left=0.03, right=0.86, top=0.89, bottom=0.08, wspace=0.10, hspace=0.20)
    cbar_ax = fig.add_axes([0.89, 0.14, 0.018, 0.70])
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("TomTom-Calibrated Free-Flow Speed (km/h)", fontsize=9.5, fontweight="bold")

    legend_handles = [
        mlines.Line2D([], [], color="#0F172A", lw=1.8, ls="--", label="Cross-Zone Boundary Link"),
        mlines.Line2D([], [], color="white", marker="o", markerfacecolor="white", markeredgecolor="#DC2626", ms=7, label="Boundary Gateway Node"),
        mlines.Line2D([], [], color="white", marker="*", markerfacecolor="#FACC15", markeredgecolor="#0F172A", ms=11, label="Optimal RSU Hub"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.45, 0.01),
        ncol=3,
        fontsize=9.0,
        frameon=True,
    )
    fig.suptitle(
        "Architectural Atlas of the 6 Contiguous RSU Subgraphs in Irbid (Al-Qasabah)",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig11_dark_cyber_digital_twin(
    gdf_full_edges: gpd.GeoDataFrame,
    gdf_edges_zones: gpd.GeoDataFrame,
    gdf_hubs: gpd.GeoDataFrame,
    fed: np.lib.npyio.NpzFile,
    day4_edge_features: np.ndarray,
    metadata: dict[str, Any],
    cfg: dict[str, Any],
    out_path: Path,
) -> None:
    """Fig 11: Dark-Mode Smart City Digital Twin Hero Graphic for Graphical Abstract / Slides."""
    bbox = cfg["bbox"]
    uv_to_eidx = build_uv_edge_lookup(fed)
    # Day 4 Midday Peak (14:00-15:00 -> steps 168..180) Traffic Density (veh/km, ch 2)
    peak_dens = day4_edge_features[168:180, :, 2].mean(axis=0)
    edges_d = gdf_edges_zones.copy()
    edges_d["density"] = [
        float(peak_dens[uv_to_eidx[(int(r["u"]), int(r["v"]))]])
        if (int(r["u"]), int(r["v"])) in uv_to_eidx
        else 0.0
        for _, r in edges_d.iterrows()
    ]

    to_utm = Transformer.from_crs(cfg["crs_wgs84"], cfg["crs_projected"], always_xy=True)
    to_wgs = Transformer.from_crs(cfg["crs_projected"], cfg["crs_wgs84"], always_xy=True)

    fig, ax = plt.subplots(figsize=(10.4, 9.0), dpi=300, facecolor="#0B1120")
    ax.set_facecolor("#0B1120")
    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")

    # Dark residential backdrop
    gdf_full_edges.plot(ax=ax, color="#1E293B", linewidth=0.45, alpha=0.80, zorder=1)

    # Glow underlayer + vibrant core intensity (95th pct cap so corridors glow clearly)
    vmax = max(float(np.percentile(edges_d["density"], 95.0)), 12.0)
    norm = mcolors.PowerNorm(gamma=0.55, vmin=0.0, vmax=vmax)
    cmap = plt.get_cmap("plasma")

    edges_d.plot(ax=ax, column="density", cmap=cmap, norm=norm, linewidth=4.8, alpha=0.25, zorder=2)
    edges_d.plot(ax=ax, column="density", cmap=cmap, norm=norm, linewidth=1.85, alpha=0.97, zorder=3)

    # Glowing V2I halos & Inter-RSU cyan mesh
    hub_coords = {}
    for _, row in gdf_hubs.iterrows():
        z = int(row["zone_id"])
        lat, lon = float(row["rsu_hub_lat"]), float(row["rsu_hub_lon"])
        hub_coords[z] = (lat, lon)
        ring1 = make_wgs84_circle(lat, lon, 1100.0, to_utm, to_wgs)
        gpd.GeoSeries([ring1]).boundary.plot(
            ax=ax, color="#22D3EE", linewidth=1.2, linestyle="--", alpha=0.45, zorder=5
        )

    edge_index, node_zone = fed["edge_index"], fed["node_zone"]
    drawn_pairs = set()
    for u, v in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        zu, zv = int(node_zone[u]), int(node_zone[v])
        if zu != zv:
            pair = (min(zu, zv), max(zu, zv))
            if pair not in drawn_pairs:
                drawn_pairs.add(pair)
                lat1, lon1 = hub_coords[pair[0]]
                lat2, lon2 = hub_coords[pair[1]]
                ax.plot([lon1, lon2], [lat1, lat2], color="#38BDF8", lw=1.6, ls=":", alpha=0.85, zorder=6)

    for z, (lat, lon) in hub_coords.items():
        ax.scatter([lon], [lat], s=320, c="#22D3EE", alpha=0.25, zorder=7)
        ax.scatter([lon], [lat], s=140, c="#22D3EE", edgecolors="#0B1120", lw=1.2, marker="*", zorder=8)
        ax.annotate(
            f"RSU-{z}",
            xy=(lon, lat),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color="#E0F2FE",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#0F172A", edgecolor="#22D3EE", lw=1.0, alpha=0.9),
            zorder=9,
        )

    mean_lat = 0.5 * (bbox["north"] + bbox["south"])
    ax.set_aspect(1.0 / math.cos(math.radians(mean_lat)))
    ax.set_xlim(bbox["west"], bbox["east"])
    ax.set_ylim(bbox["south"], bbox["north"])
    ax.tick_params(colors="#94A3B8", labelsize=8)
    ax.set_xlabel("Longitude (°E)", color="#CBD5E1", fontsize=9.5)
    ax.set_ylabel("Latitude (°N)", color="#CBD5E1", fontsize=9.5)
    ax.grid(True, linestyle=":", linewidth=0.4, color="#1E293B", zorder=0)

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.036, pad=0.025)
    cbar.set_label("Peak Arterial Density (veh/km)", color="#E2E8F0", fontsize=9.0)
    cbar.ax.tick_params(colors="#CBD5E1", labelsize=8)

    ax.set_title(
        "FedTwin-IoV Digital Twin: Irbid City (Al-Qasabah) Real-Time Traffic & Edge Mesh",
        color="#F8FAFC",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )

    # Bottom KPI banner
    kpi_text = (
        "2,480 Arterial Nodes   |   6 Contiguous RSU Zones   |   "
        "2.40% Diurnal TomTom MAPE   |   94.0% Uplink Reduction"
    )
    fig.text(
        0.5,
        0.015,
        kpi_text,
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#22D3EE",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0F172A", edgecolor="#334155", lw=1.0),
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#0B1120")
    plt.close(fig)


def generate_fig12_spatiotemporal_evolution(
    gdf_full_edges: gpd.GeoDataFrame,
    gdf_edges_zones: gpd.GeoDataFrame,
    fed: np.lib.npyio.NpzFile,
    day4_edge_features: np.ndarray,
    cfg: dict[str, Any],
    out_path: Path,
) -> None:
    """Fig 12: 2x2 Spatio-Temporal Traffic Density Evolution Across 4 Key Hours of Day 4."""
    bbox = cfg["bbox"]
    uv_to_eidx = build_uv_edge_lookup(fed)
    mean_lat = 0.5 * (bbox["north"] + bbox["south"])
    aspect = 1.0 / math.cos(math.radians(mean_lat))

    windows = [
        ("(a) 03:00–04:00 (Night Off-Peak)", 36, 48),
        ("(b) 08:00–09:00 (Morning Commute Peak)", 96, 108),
        ("(c) 14:00–15:00 (Midday University Dispersal)", 168, 180),
        ("(d) 18:00–19:00 (Evening Commercial Peak)", 216, 228),
    ]

    # Shared normalization across all 4 panels (95th pct cap for vivid peak contrast)
    panel_densities = [day4_edge_features[s:e, :, 2].mean(axis=0) for _, s, e in windows]
    vmax = max(float(np.percentile(np.concatenate(panel_densities), 95.0)), 12.0)
    norm = mcolors.PowerNorm(gamma=0.60, vmin=0.0, vmax=vmax)
    cmap = plt.get_cmap("YlOrRd")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 11.4), dpi=300)
    axes_flat = axes.ravel()

    for idx, (title, s, e) in enumerate(windows):
        ax = axes_flat[idx]
        dens = panel_densities[idx]
        ep = gdf_edges_zones.copy()
        ep["density"] = [
            float(dens[uv_to_eidx[(int(r["u"]), int(r["v"]))]])
            if (int(r["u"]), int(r["v"])) in uv_to_eidx
            else 0.0
            for _, r in ep.iterrows()
        ]

        gdf_full_edges.plot(ax=ax, color="#E2E8F0", linewidth=0.35, alpha=0.65, zorder=1)
        ep.plot(ax=ax, column="density", cmap=cmap, norm=norm, linewidth=1.65, alpha=0.95, zorder=3)

        apply_geo_axes_formatting(ax, bbox)
        ax.set_aspect(aspect)
        if idx in (0, 1):
            ax.set_xlabel("")
        if idx in (1, 3):
            ax.set_ylabel("")
        if idx == 0:
            add_scalebar_and_north_arrow(ax, bbox, scale_km=1.0)
        mean_d = float(dens.mean())
        ax.set_title(f"{title}  [{mean_d:.2f} veh/km]", fontsize=10.2, fontweight="bold", pad=6)

    fig.subplots_adjust(left=0.06, right=0.86, top=0.90, bottom=0.06, wspace=0.10, hspace=0.16)
    cbar_ax = fig.add_axes([0.89, 0.12, 0.018, 0.74])
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Simulated Arterial Traffic Density (veh/km)", fontsize=10.0, fontweight="bold")

    fig.suptitle(
        "Spatio-Temporal Congestion Evolution Across Irbid (Al-Qasabah) — Day 4 Test",
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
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

    print("[1/5] Loading GIS layers, RSU hubs, and Day-4 SUMO tensors...")
    gdf_full_edges = gpd.read_file(raw_dir / "irbid_qasabah_full_edges.geojson")
    gdf_nodes_zones = gpd.read_file(processed_dir / "irbid_arterial_nodes_zones.geojson")
    gdf_edges_zones = gpd.read_file(processed_dir / "irbid_arterial_edges_zones.geojson")
    gdf_hubs = gpd.read_file(processed_dir / "irbid_rsu_hubs.geojson")
    fed = np.load(processed_dir / "irbid_qasabah_fedgraph.npz")
    day4 = np.load(processed_dir / "irbid_day4_test_edges.npz")
    with open(processed_dir / "irbid_qasabah_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    cal_speeds = day4["calibrated_edge_speed_kph"]
    day4_edge_features = day4["edge_features"]

    fig9 = maps_dir / "fig9_irbid_rsu_voronoi_and_topology.png"
    print(f"[2/5] Rendering {fig9.name}...")
    generate_fig9_voronoi_and_topology(
        gdf_full_edges, gdf_edges_zones, gdf_hubs, fed, metadata, cfg, fig9
    )

    fig10 = maps_dir / "fig10_irbid_6zone_small_multiples.png"
    print(f"[3/5] Rendering {fig10.name}...")
    generate_fig10_small_multiples(
        gdf_full_edges, gdf_nodes_zones, gdf_edges_zones, gdf_hubs, fed, cal_speeds, metadata, cfg, fig10
    )

    fig11 = maps_dir / "fig11_irbid_dark_cyber_digital_twin.png"
    print(f"[4/5] Rendering {fig11.name}...")
    generate_fig11_dark_cyber_digital_twin(
        gdf_full_edges, gdf_edges_zones, gdf_hubs, fed, day4_edge_features, metadata, cfg, fig11
    )

    fig12 = maps_dir / "fig12_irbid_spatiotemporal_4panel_evolution.png"
    print(f"[5/5] Rendering {fig12.name}...")
    generate_fig12_spatiotemporal_evolution(
        gdf_full_edges, gdf_edges_zones, fed, day4_edge_features, cfg, fig12
    )
    print("[OK] All 4 hero maps generated successfully.")


if __name__ == "__main__":
    main()

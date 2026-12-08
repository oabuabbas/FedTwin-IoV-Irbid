"""Extract the real drivable and arterial road networks of Irbid (Al-Qasabah) from OpenStreetMap."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import osmnx as ox
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load study area YAML configuration."""
    path = config_path or (PROJECT_ROOT / "configs" / "study_area.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_graph_from_bbox(
    north: float, south: float, east: float, west: float
) -> nx.MultiDiGraph:
    """Version-safe OSMnx wrapper for graph_from_bbox (supports OSMnx v1.x and v2.x)."""
    ox_major = int(ox.__version__.split(".")[0])
    if ox_major >= 2:
        return ox.graph_from_bbox(
            bbox=(west, south, east, north),
            network_type="drive",
            simplify=True,
        )
    return ox.graph_from_bbox(
        north=north,
        south=south,
        east=east,
        west=west,
        network_type="drive",
        simplify=True,
    )


def sanitize_gdf_for_geojson(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Convert list/set/dict attribute values to JSON strings so GeoJSON export succeeds."""
    cleaned = gdf.copy()
    for col in cleaned.columns:
        if col == "geometry":
            continue
        if cleaned[col].dtype == object:
            cleaned[col] = cleaned[col].apply(
                lambda v: ", ".join(map(str, v))
                if isinstance(v, (list, tuple, set))
                else (json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v)
            )
    return cleaned


def normalize_highway_class(highway_val: Any) -> str:
    """Return primary highway class string from OSM string or list attribute."""
    if isinstance(highway_val, (list, tuple)):
        return str(highway_val[0]) if highway_val else "unknown"
    if highway_val is None:
        return "unknown"
    return str(highway_val)


def is_arterial_edge(highway_val: Any, arterial_types: set[str]) -> bool:
    """Check if an edge's highway attribute intersects the arterial backbone classes."""
    if isinstance(highway_val, (list, tuple, set)):
        return any(str(item) in arterial_types for item in highway_val)
    return str(highway_val) in arterial_types


def extract_arterial_backbone(
    g_full: nx.MultiDiGraph,
    arterial_types: set[str],
    min_scc_nodes: int = 100,
) -> tuple[nx.MultiDiGraph, dict[str, int]]:
    """Filter full network to arterial classes and keep largest strongly connected component."""
    arterial_edges = [
        (u, v, k)
        for u, v, k, data in g_full.edges(keys=True, data=True)
        if is_arterial_edge(data.get("highway"), arterial_types)
    ]
    g_art_raw = g_full.edge_subgraph(arterial_edges).copy()

    wccs = list(nx.weakly_connected_components(g_art_raw))
    largest_wcc = max(wccs, key=len) if wccs else set()
    g_wcc = g_art_raw.subgraph(largest_wcc).copy()

    sccs = list(nx.strongly_connected_components(g_art_raw))
    largest_scc = max(sccs, key=len) if sccs else set()

    if len(largest_scc) >= min_scc_nodes:
        g_final = g_art_raw.subgraph(largest_scc).copy()
        component_mode = "largest_scc"
    else:
        print(
            f"[WARN] Largest SCC has only {len(largest_scc)} nodes (< {min_scc_nodes}); "
            f"falling back to largest WCC ({len(largest_wcc)} nodes)."
        )
        g_final = g_wcc
        component_mode = "largest_wcc"

    stats = {
        "raw_arterial_nodes": g_art_raw.number_of_nodes(),
        "raw_arterial_edges": g_art_raw.number_of_edges(),
        "largest_wcc_nodes": g_wcc.number_of_nodes(),
        "largest_wcc_edges": g_wcc.number_of_edges(),
        "largest_scc_nodes": len(largest_scc),
        "final_arterial_nodes": g_final.number_of_nodes(),
        "final_arterial_edges": g_final.number_of_edges(),
        "component_mode": component_mode,
    }
    return g_final, stats


def summarize_graph(g: nx.MultiDiGraph) -> dict[str, Any]:
    """Compute road network summary statistics."""
    total_length_m = sum(float(d.get("length", 0.0)) for _, _, d in g.edges(data=True))
    avg_degree = (2.0 * g.number_of_edges() / g.number_of_nodes()) if g.number_of_nodes() else 0.0
    hw_counts = Counter(
        normalize_highway_class(d.get("highway")) for _, _, d in g.edges(data=True)
    )
    speeds = [float(d.get("speed_kph", 0.0)) for _, _, d in g.edges(data=True) if "speed_kph" in d]
    avg_speed_kph = sum(speeds) / len(speeds) if speeds else 0.0

    return {
        "nodes": g.number_of_nodes(),
        "directed_edges": g.number_of_edges(),
        "total_length_km": round(total_length_m / 1000.0, 3),
        "avg_total_degree": round(avg_degree, 3),
        "avg_freeflow_speed_kph": round(avg_speed_kph, 2),
        "highway_class_counts": dict(sorted(hw_counts.items(), key=lambda x: -x[1])),
    }


def main() -> None:
    cfg = load_config()
    bbox = cfg["bbox"]
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    ox.settings.use_cache = True
    ox.settings.log_console = False

    print(
        f"[1/4] Fetching OSM drive network for {cfg['study_area_name']} "
        f"(N={bbox['north']}, S={bbox['south']}, E={bbox['east']}, W={bbox['west']})..."
    )
    g_full = fetch_graph_from_bbox(
        north=float(bbox["north"]),
        south=float(bbox["south"]),
        east=float(bbox["east"]),
        west=float(bbox["west"]),
    )
    g_full = ox.add_edge_speeds(g_full)
    g_full = ox.add_edge_travel_times(g_full)

    full_graphml = raw_dir / "irbid_qasabah_full.graphml"
    ox.save_graphml(g_full, full_graphml)

    _, gdf_full_edges = ox.graph_to_gdfs(g_full)
    sanitize_gdf_for_geojson(gdf_full_edges.reset_index()).to_file(
        raw_dir / "irbid_qasabah_full_edges.geojson", driver="GeoJSON"
    )
    print(
        f"      Saved full network: {g_full.number_of_nodes()} nodes, "
        f"{g_full.number_of_edges()} directed edges."
    )

    print("[2/4] Extracting arterial backbone & largest strongly connected component...")
    arterial_types = set(cfg["arterial_highway_types"])
    min_scc_nodes = int(cfg["rsu_partitioning"].get("min_scc_nodes", 100))
    g_art, comp_stats = extract_arterial_backbone(
        g_full, arterial_types=arterial_types, min_scc_nodes=min_scc_nodes
    )

    art_graphml = raw_dir / "irbid_qasabah_arterial.graphml"
    ox.save_graphml(g_art, art_graphml)

    gdf_art_nodes, gdf_art_edges = ox.graph_to_gdfs(g_art)
    sanitize_gdf_for_geojson(gdf_art_nodes.reset_index()).to_file(
        raw_dir / "irbid_qasabah_arterial_nodes.geojson", driver="GeoJSON"
    )
    sanitize_gdf_for_geojson(gdf_art_edges.reset_index()).to_file(
        raw_dir / "irbid_qasabah_arterial_edges.geojson", driver="GeoJSON"
    )
    print(
        f"      WCC={comp_stats['largest_wcc_nodes']} nodes | "
        f"SCC={comp_stats['largest_scc_nodes']} nodes | "
        f"Final ({comp_stats['component_mode']}): {g_art.number_of_nodes()} nodes, "
        f"{g_art.number_of_edges()} directed edges."
    )

    print("[3/4] Computing network statistics...")
    stats_report = {
        "project_name": cfg["project_name"],
        "study_area_name": cfg["study_area_name"],
        "bbox": bbox,
        "crs_wgs84": cfg["crs_wgs84"],
        "crs_projected": cfg["crs_projected"],
        "full_network": summarize_graph(g_full),
        "arterial_extraction": comp_stats,
        "arterial_network": summarize_graph(g_art),
    }
    stats_path = processed_dir / "network_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_report, f, indent=2, ensure_ascii=False)

    print(f"[4/4] Done. Summary written to {stats_path}")


if __name__ == "__main__":
    main()

"""Partition the Irbid (Al-Qasabah) arterial graph into contiguous RSU zones and export Kaggle bundle."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT_GUARD = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT_GUARD) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_GUARD))

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
from pyproj import Transformer
from sklearn.cluster import KMeans

from src.phase1_gis.extract_irbid_network import (
    PROJECT_ROOT,
    load_config,
    normalize_highway_class,
    sanitize_gdf_for_geojson,
)


def enforce_contiguous_zones(
    g_undir: nx.Graph,
    node_ids: list[Any],
    utm_coords: np.ndarray,
    labels: np.ndarray,
    num_zones: int,
) -> np.ndarray:
    """Refine K-Means clusters so each RSU zone is a single connected subgraph."""
    node_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}
    zone_map = labels.copy()

    # Keep only the largest connected component per zone; mark stranded nodes as -1
    for z in range(num_zones):
        z_nodes = [node_ids[i] for i in range(len(node_ids)) if zone_map[i] == z]
        if not z_nodes:
            continue
        sub = g_undir.subgraph(z_nodes)
        comps = sorted(nx.connected_components(sub), key=len, reverse=True)
        for comp in comps[1:]:
            for nid in comp:
                zone_map[node_to_idx[nid]] = -1

    # Compute zone centroids for tie-breaking
    def zone_centroid(z: int) -> np.ndarray:
        mask = zone_map == z
        return utm_coords[mask].mean(axis=0) if mask.any() else np.zeros(2)

    # Iteratively attach unassigned (-1) nodes to an adjacent assigned zone
    max_iters = len(node_ids) + 50
    for _ in range(max_iters):
        unassigned = [node_ids[i] for i in range(len(node_ids)) if zone_map[i] == -1]
        if not unassigned:
            break
        progressed = False
        centroids = {z: zone_centroid(z) for z in range(num_zones)}
        for nid in unassigned:
            idx = node_to_idx[nid]
            nbr_zones = [
                int(zone_map[node_to_idx[nbr]])
                for nbr in g_undir.neighbors(nid)
                if zone_map[node_to_idx[nbr]] != -1
            ]
            if not nbr_zones:
                continue
            counts = Counter(nbr_zones)
            best_zone = max(
                counts.keys(),
                key=lambda z: (
                    counts[z],
                    -float(np.linalg.norm(utm_coords[idx] - centroids[z])),
                ),
            )
            zone_map[idx] = best_zone
            progressed = True
        if not progressed:
            # Fallback if a component was somehow isolated
            for nid in unassigned:
                idx = node_to_idx[nid]
                dists = {
                    z: float(np.linalg.norm(utm_coords[idx] - centroids[z]))
                    for z in range(num_zones)
                }
                zone_map[idx] = min(dists, key=dists.get)
            break

    # Final verification & second-pass cleanup in case attaching bridged anything unexpectedly
    for z in range(num_zones):
        z_nodes = [node_ids[i] for i in range(len(node_ids)) if zone_map[i] == z]
        if not z_nodes:
            raise RuntimeError(f"Zone {z} became empty after contiguity enforcement.")
        if not nx.is_connected(g_undir.subgraph(z_nodes)):
            raise RuntimeError(f"Zone {z} is still disconnected after refinement.")

    return zone_map


def assign_zone_names(
    zone_centroids_latlon: dict[int, tuple[float, float]],
    landmarks: dict[str, dict[str, Any]],
) -> dict[int, str]:
    """Assign deterministic descriptive English labels based on landmarks and compass direction."""
    all_lats = [c[0] for c in zone_centroids_latlon.values()]
    all_lons = [c[1] for c in zone_centroids_latlon.values()]
    center_lat = sum(all_lats) / len(all_lats)
    center_lon = sum(all_lons) / len(all_lons)

    def compass_tag(lat: float, lon: float) -> str:
        dlat = lat - center_lat
        dlon = lon - center_lon
        if math.hypot(dlat, dlon) < 0.008:
            return "Central"
        ns = "North" if dlat > 0.004 else ("South" if dlat < -0.004 else "")
        ew = "East" if dlon > 0.004 else ("West" if dlon < -0.004 else "")
        return f"{ns}-{ew}".strip("-") or "Central"

    # Match closest landmark if within ~1.4 km, otherwise compass quadrant
    used_names: set[str] = set()
    names: dict[int, str] = {}

    # Sort zones by distance to nearest landmark so core landmarks get clean tags
    zone_landmark_pairs = []
    for z, (zlat, zlon) in zone_centroids_latlon.items():
        best_lm = None
        best_dist = float("inf")
        for lm_name, lm_info in landmarks.items():
            dist = math.hypot((zlat - lm_info["lat"]) * 111.0, (zlon - lm_info["lon"]) * 94.0)
            if dist < best_dist:
                best_dist = dist
                best_lm = lm_name.split("(")[0].strip()
        zone_landmark_pairs.append((best_dist, z, best_lm, zlat, zlon))

    for dist_km, z, lm_short, zlat, zlon in sorted(zone_landmark_pairs):
        compass = compass_tag(zlat, zlon)
        if dist_km <= 1.35 and lm_short not in used_names:
            candidate = f"RSU-{z} ({lm_short})"
            used_names.add(lm_short)
        else:
            tag = compass
            if tag in used_names:
                tag = f"{compass} {lm_short.split()[0]}"
            used_names.add(tag)
            candidate = f"RSU-{z} ({tag})"
        names[z] = candidate

    return names


def select_rsu_hub(g_zone: nx.Graph, node_list: list[Any]) -> Any:
    """Select optimal RSU hub node in a zone using betweenness + closeness + degree centrality."""
    if len(node_list) == 1:
        return node_list[0]
    bet = nx.betweenness_centrality(g_zone, normalized=True)
    clo = nx.closeness_centrality(g_zone)
    deg = nx.degree_centrality(g_zone)
    return max(
        node_list,
        key=lambda n: (0.60 * bet[n] + 0.25 * clo[n] + 0.15 * deg[n]),
    )


def main() -> None:
    cfg = load_config()
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    art_graphml = raw_dir / "irbid_qasabah_arterial.graphml"
    if not art_graphml.exists():
        raise FileNotFoundError(
            f"Missing {art_graphml}. Run extract_irbid_network.py first."
        )

    num_zones = int(cfg["rsu_partitioning"]["num_zones"])
    seed = int(cfg["rsu_partitioning"]["random_seed"])

    print(f"[1/4] Loading arterial graph from {art_graphml}...")
    g_art = ox.load_graphml(art_graphml)
    node_ids = list(g_art.nodes())
    node_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}
    n_nodes = len(node_ids)

    latlon = np.array(
        [[float(g_art.nodes[n]["y"]), float(g_art.nodes[n]["x"])] for n in node_ids],
        dtype=np.float64,
    )
    transformer = Transformer.from_crs(
        cfg["crs_wgs84"], cfg["crs_projected"], always_xy=True
    )
    utm_x, utm_y = transformer.transform(latlon[:, 1], latlon[:, 0])
    utm_coords = np.column_stack([utm_x, utm_y]).astype(np.float64)

    print(f"[2/4] Partitioning {n_nodes} nodes into K={num_zones} contiguous RSU zones...")
    utm_norm = (utm_coords - utm_coords.mean(axis=0)) / (utm_coords.std(axis=0) + 1e-8)
    kmeans = KMeans(n_clusters=num_zones, random_state=seed, n_init=20)
    raw_labels = kmeans.fit_predict(utm_norm)

    # Undirected simple graph for spatial contiguity & hub centrality
    g_undir = nx.Graph()
    g_undir.add_nodes_from(node_ids)
    for u, v, data in g_art.edges(data=True):
        if u != v:
            g_undir.add_edge(u, v, length=float(data.get("length", 1.0)))

    zone_labels = enforce_contiguous_zones(
        g_undir=g_undir,
        node_ids=node_ids,
        utm_coords=utm_coords,
        labels=raw_labels,
        num_zones=num_zones,
    )

    zone_centroids_latlon = {
        z: (
            float(latlon[zone_labels == z, 0].mean()),
            float(latlon[zone_labels == z, 1].mean()),
        )
        for z in range(num_zones)
    }
    zone_names = assign_zone_names(zone_centroids_latlon, cfg["landmarks"])

    # Build edge arrays and cross-zone masks
    edge_list = list(g_art.edges(keys=True, data=True))
    src_idx = np.array([node_to_idx[u] for u, _, _, _ in edge_list], dtype=np.int64)
    dst_idx = np.array([node_to_idx[v] for _, v, _, _ in edge_list], dtype=np.int64)
    edge_index = np.vstack([src_idx, dst_idx])

    edge_length_m = np.array(
        [float(d.get("length", 0.0)) for _, _, _, d in edge_list], dtype=np.float32
    )
    edge_speed_kph = np.array(
        [float(d.get("speed_kph", 40.0)) for _, _, _, d in edge_list], dtype=np.float32
    )
    edge_travel_time_s = np.array(
        [float(d.get("travel_time", 0.0)) for _, _, _, d in edge_list], dtype=np.float32
    )
    is_cross_zone_edge = zone_labels[src_idx] != zone_labels[dst_idx]

    # Identify boundary nodes (incident to any cross-zone edge)
    is_boundary_node = np.zeros(n_nodes, dtype=bool)
    is_boundary_node[src_idx[is_cross_zone_edge]] = True
    is_boundary_node[dst_idx[is_cross_zone_edge]] = True

    # Select optimal RSU hub per zone and compile zone summaries
    rsu_hub_indices = np.zeros(num_zones, dtype=np.int64)
    zone_summaries: list[dict[str, Any]] = []

    for z in range(num_zones):
        z_mask = zone_labels == z
        z_nodes = [node_ids[i] for i in range(n_nodes) if z_mask[i]]
        g_z = g_undir.subgraph(z_nodes)
        is_conn = nx.is_connected(g_z)
        hub_nid = select_rsu_hub(g_z, z_nodes)
        hub_idx = node_to_idx[hub_nid]
        rsu_hub_indices[z] = hub_idx

        internal_edges = int(((zone_labels[src_idx] == z) & (zone_labels[dst_idx] == z)).sum())
        outgoing_cross = int(((zone_labels[src_idx] == z) & (zone_labels[dst_idx] != z)).sum())
        incoming_cross = int(((zone_labels[src_idx] != z) & (zone_labels[dst_idx] == z)).sum())
        boundary_count = int((z_mask & is_boundary_node).sum())

        z_hw_counts = Counter(
            normalize_highway_class(d.get("highway"))
            for u, v, _, d in edge_list
            if zone_labels[node_to_idx[u]] == z and zone_labels[node_to_idx[v]] == z
        )

        zone_summaries.append(
            {
                "zone_id": z,
                "zone_name": zone_names[z],
                "is_connected": is_conn,
                "num_nodes": len(z_nodes),
                "num_internal_directed_edges": internal_edges,
                "num_boundary_nodes": boundary_count,
                "num_outgoing_cross_edges": outgoing_cross,
                "num_incoming_cross_edges": incoming_cross,
                "centroid_lat": round(zone_centroids_latlon[z][0], 6),
                "centroid_lon": round(zone_centroids_latlon[z][1], 6),
                "rsu_hub_node_idx": int(hub_idx),
                "rsu_hub_osmid": int(hub_nid),
                "rsu_hub_lat": round(float(latlon[hub_idx, 0]), 6),
                "rsu_hub_lon": round(float(latlon[hub_idx, 1]), 6),
                "internal_highway_counts": dict(sorted(z_hw_counts.items(), key=lambda x: -x[1])),
            }
        )

    print("[3/4] Exporting zone-annotated GeoJSON layers...")
    for i, nid in enumerate(node_ids):
        z = int(zone_labels[i])
        g_art.nodes[nid]["zone_id"] = z
        g_art.nodes[nid]["zone_name"] = zone_names[z]
        g_art.nodes[nid]["is_boundary"] = bool(is_boundary_node[i])
        g_art.nodes[nid]["is_rsu_hub"] = bool(i == rsu_hub_indices[z])

    for e_i, (u, v, k, _) in enumerate(edge_list):
        u_z = int(zone_labels[node_to_idx[u]])
        v_z = int(zone_labels[node_to_idx[v]])
        g_art.edges[u, v, k]["src_zone"] = u_z
        g_art.edges[u, v, k]["dst_zone"] = v_z
        g_art.edges[u, v, k]["zone_id"] = u_z if u_z == v_z else -1
        g_art.edges[u, v, k]["is_cross_zone"] = bool(is_cross_zone_edge[e_i])

    gdf_nodes, gdf_edges = ox.graph_to_gdfs(g_art)
    sanitize_gdf_for_geojson(gdf_nodes.reset_index()).to_file(
        processed_dir / "irbid_arterial_nodes_zones.geojson", driver="GeoJSON"
    )
    sanitize_gdf_for_geojson(gdf_edges.reset_index()).to_file(
        processed_dir / "irbid_arterial_edges_zones.geojson", driver="GeoJSON"
    )

    gdf_hubs = gpd.GeoDataFrame(
        zone_summaries,
        geometry=gpd.points_from_xy(
            [z["rsu_hub_lon"] for z in zone_summaries],
            [z["rsu_hub_lat"] for z in zone_summaries],
        ),
        crs=cfg["crs_wgs84"],
    )
    sanitize_gdf_for_geojson(gdf_hubs).to_file(
        processed_dir / "irbid_rsu_hubs.geojson", driver="GeoJSON"
    )

    print("[4/4] Exporting Kaggle/Colab self-contained federated graph bundle (.npz + .json)...")
    npz_path = processed_dir / "irbid_qasabah_fedgraph.npz"
    np.savez_compressed(
        npz_path,
        node_osmid=np.array([int(n) for n in node_ids], dtype=np.int64),
        node_latlon=latlon.astype(np.float32),
        node_utm=utm_coords.astype(np.float32),
        node_zone=zone_labels.astype(np.int64),
        is_boundary_node=is_boundary_node,
        rsu_hub_indices=rsu_hub_indices,
        edge_index=edge_index,
        edge_length_m=edge_length_m,
        edge_speed_kph=edge_speed_kph,
        edge_travel_time_s=edge_travel_time_s,
        is_cross_zone_edge=is_cross_zone_edge,
    )

    cut_ratio = float(is_cross_zone_edge.sum()) / max(len(edge_list), 1)
    hw_overall = Counter(normalize_highway_class(d.get("highway")) for _, _, _, d in edge_list)
    metadata = {
        "project_name": cfg["project_name"],
        "study_area_name": cfg["study_area_name"],
        "crs_wgs84": cfg["crs_wgs84"],
        "crs_projected": cfg["crs_projected"],
        "num_nodes": n_nodes,
        "num_directed_edges": len(edge_list),
        "num_zones": num_zones,
        "num_cross_zone_edges": int(is_cross_zone_edge.sum()),
        "cross_zone_cut_ratio": round(cut_ratio, 4),
        "num_boundary_nodes": int(is_boundary_node.sum()),
        "highway_distribution": dict(sorted(hw_overall.items(), key=lambda x: -x[1])),
        "zones": zone_summaries,
    }
    meta_path = processed_dir / "irbid_qasabah_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(
        f"      Exported {npz_path.name}: N={n_nodes}, E={len(edge_list)}, "
        f"K={num_zones}, cross_zone_edges={int(is_cross_zone_edge.sum())} "
        f"({cut_ratio * 100:.2f}% cut)."
    )
    for zs in zone_summaries:
        print(
            f"      - {zs['zone_name']}: nodes={zs['num_nodes']}, "
            f"internal_edges={zs['num_internal_directed_edges']}, "
            f"boundary_nodes={zs['num_boundary_nodes']}, connected={zs['is_connected']}"
        )


if __name__ == "__main__":
    main()

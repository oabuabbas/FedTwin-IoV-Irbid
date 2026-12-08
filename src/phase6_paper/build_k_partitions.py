"""Generate verified contiguous K in {4, 6, 8} RSU partitions and compute topology/coverage statistics."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import networkx as nx
import numpy as np
from sklearn.cluster import KMeans

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config  # noqa: E402
from src.phase1_gis.partition_rsu_zones import (  # noqa: E402
    enforce_contiguous_zones,
    select_rsu_hub,
)


def summarize_partition(
    zone_map: np.ndarray,
    num_zones: int,
    g_undir: nx.Graph,
    edge_index: np.ndarray,
    utm_coords: np.ndarray,
    preset_hubs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute cross-zone edge cut, gateway count, balance CV, and C-V2X RSU coverage radius."""
    n_nodes = len(zone_map)
    src = edge_index[0]
    dst = edge_index[1]
    cross_mask = zone_map[src] != zone_map[dst]
    num_cross = int(cross_mask.sum())
    edge_cut_pct = round(100.0 * num_cross / edge_index.shape[1], 2)

    bnd_nodes = set(src[cross_mask].tolist()) | set(dst[cross_mask].tolist())
    num_bnd = len(bnd_nodes)
    # 8-D float32 gateway embedding per boundary node per 5-min step
    bnd_payload_kb = round((num_bnd * 8 * 4) / 1024.0, 3)

    zone_counts = [int((zone_map == z).sum()) for z in range(num_zones)]
    cv = float(np.std(zone_counts) / max(float(np.mean(zone_counts)), 1e-8))

    radii_km: list[float] = []
    mean_dist_km: list[float] = []
    hubs: list[int] = []
    for z in range(num_zones):
        z_nodes = np.where(zone_map == z)[0].tolist()
        g_zone = g_undir.subgraph(z_nodes)
        if not nx.is_connected(g_zone):
            raise RuntimeError(f"K={num_zones} zone {z} is disconnected!")
        if preset_hubs is not None:
            hub = int(preset_hubs[z])
        else:
            hub = int(select_rsu_hub(g_zone, z_nodes))
        hubs.append(hub)
        dists_km = np.linalg.norm(utm_coords[z_nodes] - utm_coords[hub], axis=1) / 1000.0
        radii_km.append(float(dists_km.max()))
        mean_dist_km.append(float(dists_km.mean()))

    return {
        "K": int(num_zones),
        "num_nodes": n_nodes,
        "num_directed_edges": int(edge_index.shape[1]),
        "num_cross_zone_edges": num_cross,
        "edge_cut_pct": edge_cut_pct,
        "num_boundary_nodes": num_bnd,
        "boundary_payload_kb_per_step": bnd_payload_kb,
        "min_zone_nodes": min(zone_counts),
        "max_zone_nodes": max(zone_counts),
        "zone_size_cv": round(cv, 4),
        "max_rsu_radius_km": round(max(radii_km), 3),
        "mean_rsu_radius_km": round(float(np.mean(radii_km)), 3),
        "mean_node_to_hub_km": round(float(np.mean(mean_dist_km)), 3),
        "rsu_hub_indices": hubs,
        "zone_node_counts": zone_counts,
        "per_zone_max_radius_km": [round(r, 3) for r in radii_km],
    }


def main() -> None:
    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    fed = np.load(processed_dir / "irbid_qasabah_fedgraph.npz")

    utm_coords = fed["node_utm"].astype(np.float64)
    edge_index = fed["edge_index"].astype(np.int64)
    edge_length_m = fed["edge_length_m"].astype(np.float64)
    n_nodes = utm_coords.shape[0]
    node_ids = list(range(n_nodes))

    g_undir = nx.Graph()
    g_undir.add_nodes_from(node_ids)
    for e_i in range(edge_index.shape[1]):
        u, v = int(edge_index[0, e_i]), int(edge_index[1, e_i])
        if u != v:
            g_undir.add_edge(u, v, length=float(edge_length_m[e_i]))

    utm_norm = (utm_coords - utm_coords.mean(axis=0)) / (utm_coords.std(axis=0) + 1e-8)
    seed = int(cfg["rsu_partitioning"]["random_seed"])

    partitions: dict[int, np.ndarray] = {}
    stats_list: list[dict[str, Any]] = []

    for k in (4, 6, 8):
        if k == 6:
            z_map = fed["node_zone"].astype(np.int64).copy()
            preset_hubs = fed["rsu_hub_indices"].astype(np.int64)
        else:
            km = KMeans(n_clusters=k, random_state=seed, n_init=20)
            raw_lbl = km.fit_predict(utm_norm)
            z_map = enforce_contiguous_zones(
                g_undir=g_undir,
                node_ids=node_ids,
                utm_coords=utm_coords,
                labels=raw_lbl,
                num_zones=k,
            ).astype(np.int64)
            preset_hubs = None

        partitions[k] = z_map
        st = summarize_partition(z_map, k, g_undir, edge_index, utm_coords, preset_hubs=preset_hubs)
        stats_list.append(st)
        print(
            f"  K={k} | cross={st['num_cross_zone_edges']} ({st['edge_cut_pct']}%) | "
            f"bnd_nodes={st['num_boundary_nodes']} ({st['boundary_payload_kb_per_step']} KB/step) | "
            f"CV={st['zone_size_cv']:.3f} | MaxR={st['max_rsu_radius_km']:.2f} km | "
            f"Nodes=[{st['min_zone_nodes']}..{st['max_zone_nodes']}]",
            flush=True,
        )

    out_npz = processed_dir / "irbid_k_partitions.npz"
    np.savez_compressed(
        out_npz,
        zone_k4=partitions[4],
        zone_k6=partitions[6],
        zone_k8=partitions[8],
    )
    out_json = processed_dir / "irbid_k_partitions_stats.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"partitions": stats_list}, f, indent=2)

    print(f"[SAVED] {out_npz}")
    print(f"[SAVED] {out_json}")


if __name__ == "__main__":
    main()

"""Convert the Irbid Al-Qasabah arterial OSM graph into a 1-to-1 SUMO road network."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import osmnx as ox
import pandas as pd
from pyproj import Transformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config, normalize_highway_class
from src.phase2_digital_twin.sumo_utils import get_sumo_binary


def lanes_for_highway(hw_class: str) -> int:
    """Assign realistic lane counts per road hierarchy tier in Irbid."""
    if hw_class in {"motorway", "motorway_link", "trunk", "trunk_link"}:
        return 3
    if hw_class in {"primary", "primary_link", "secondary", "secondary_link"}:
        return 2
    return 1


def compute_calibrated_edge_speeds(
    tomtom_csv: Path,
    node_zone: np.ndarray,
    edge_index: np.ndarray,
    osm_speed_kph: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Anchor SUMO edge free-flow speeds to empirical TomTom Orbis free-flow speeds per RSU zone."""
    df = pd.read_csv(tomtom_csv)
    probe_ff = df.groupby("graph_edge_idx")["freeflow_speed_kph"].median()
    probe_zones = df.groupby("graph_edge_idx")["zone_id"].first()

    zone_ratios: dict[int, float] = {}
    all_tom_ff, all_osm_ff = [], []
    for z in np.unique(node_zone):
        z_edges = [int(e) for e, pz in probe_zones.items() if int(pz) == int(z) and int(e) < len(osm_speed_kph)]
        if z_edges:
            tom_mean = float(np.mean([probe_ff[e] for e in z_edges]))
            osm_mean = float(np.mean([osm_speed_kph[e] for e in z_edges]))
            ratio = float(np.clip(tom_mean / max(osm_mean, 1.0), 0.45, 1.15))
            zone_ratios[int(z)] = ratio
            all_tom_ff.append(tom_mean)
            all_osm_ff.append(osm_mean)

    global_ratio = float(np.clip(np.mean(all_tom_ff) / max(np.mean(all_osm_ff), 1.0), 0.45, 1.15))
    calibrated = osm_speed_kph.astype(np.float32).copy()
    for e_idx in range(edge_index.shape[1]):
        z = int(node_zone[edge_index[0, e_idx]])
        calibrated[e_idx] = max(float(osm_speed_kph[e_idx]) * zone_ratios.get(z, global_ratio), 12.0)

    for e_idx, ff_val in probe_ff.items():
        if int(e_idx) < len(calibrated):
            calibrated[int(e_idx)] = max(float(ff_val), 12.0)

    ratio_report = {f"zone_{z}": round(r, 4) for z, r in sorted(zone_ratios.items())}
    return calibrated, ratio_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 1-to-1 SUMO road network for Irbid Al-Qasabah.")
    parser.add_argument("--tomtom-csv", type=Path, default=None, help="Optional TomTom Orbis CSV for free-flow anchoring.")
    args = parser.parse_args()

    cfg = load_config()
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    sumo_dir = PROJECT_ROOT / "data" / "sumo"
    sumo_dir.mkdir(parents=True, exist_ok=True)

    art_graphml = raw_dir / "irbid_qasabah_arterial.graphml"
    npz_path = processed_dir / "irbid_qasabah_fedgraph.npz"
    if not art_graphml.exists() or not npz_path.exists():
        raise FileNotFoundError("Missing Phase 1 files. Run Phase 1 scripts first.")

    print("[1/4] Loading arterial GraphML and federated graph bundle...")
    g_art = ox.load_graphml(art_graphml)
    bundle = np.load(npz_path)

    node_ids = list(g_art.nodes())
    node_osmid = bundle["node_osmid"]
    node_zone = bundle["node_zone"]
    node_utm = bundle["node_utm"].astype(np.float64)
    edge_index = bundle["edge_index"]
    edge_speed_kph = bundle["edge_speed_kph"]

    zone_cal_ratios: dict[str, float] = {}
    if args.tomtom_csv is not None and args.tomtom_csv.exists():
        edge_speed_kph, zone_cal_ratios = compute_calibrated_edge_speeds(
            args.tomtom_csv, node_zone, edge_index, edge_speed_kph
        )
        np.save(sumo_dir / "calibrated_edge_speeds.npy", edge_speed_kph)
        print(f"      Anchored SUMO free-flow speeds to TomTom Orbis: ratios={zone_cal_ratios}")

    if len(node_ids) != len(node_osmid):
        raise RuntimeError("Node count mismatch between GraphML and fedgraph.npz.")

    edge_list = list(g_art.edges(keys=True, data=True))
    if len(edge_list) != edge_index.shape[1]:
        raise RuntimeError("Edge count mismatch between GraphML and fedgraph.npz.")

    x_min = float(node_utm[:, 0].min())
    y_min = float(node_utm[:, 1].min())
    shifted_utm = node_utm - np.array([x_min, y_min], dtype=np.float64)

    transformer = Transformer.from_crs(
        cfg["crs_wgs84"], cfg["crs_projected"], always_xy=True
    )

    print("[2/4] Writing SUMO plain XML files (.nod.xml & .edg.xml)...")
    nod_path = sumo_dir / "irbid_qasabah.nod.xml"
    edg_path = sumo_dir / "irbid_qasabah.edg.xml"
    net_path = sumo_dir / "irbid_qasabah.net.xml"

    nod_root = ET.Element("nodes")
    for idx in range(len(node_ids)):
        ET.SubElement(
            nod_root,
            "node",
            id=f"n_{idx}",
            x=f"{shifted_utm[idx, 0]:.2f}",
            y=f"{shifted_utm[idx, 1]:.2f}",
            type="priority",
        )
    ET.ElementTree(nod_root).write(nod_path, encoding="utf-8", xml_declaration=True)

    edg_root = ET.Element("edges")
    skipped_self_loops = 0
    for e_idx, (_, _, _, data) in enumerate(edge_list):
        u_idx = int(edge_index[0, e_idx])
        v_idx = int(edge_index[1, e_idx])
        if u_idx == v_idx:
            skipped_self_loops += 1
            continue

        hw = normalize_highway_class(data.get("highway")).split(",")[0].strip()
        num_lanes = lanes_for_highway(hw)
        speed_ms = max(float(edge_speed_kph[e_idx]) / 3.6, 5.0)

        attrs = {
            "id": f"e_{e_idx}",
            "from": f"n_{u_idx}",
            "to": f"n_{v_idx}",
            "numLanes": str(num_lanes),
            "speed": f"{speed_ms:.2f}",
            "priority": str(max(1, 5 - min(num_lanes, 3))),
        }

        geom = data.get("geometry")
        if geom is not None and len(geom.coords) >= 2:
            xs, ys = transformer.transform(
                [c[0] for c in geom.coords],
                [c[1] for c in geom.coords],
            )
            shape_str = " ".join(f"{x - x_min:.2f},{y - y_min:.2f}" for x, y in zip(xs, ys))
            attrs["shape"] = shape_str

        ET.SubElement(edg_root, "edge", **attrs)

    ET.ElementTree(edg_root).write(edg_path, encoding="utf-8", xml_declaration=True)

    print("[3/4] Compiling SUMO network with netconvert...")
    netconvert_bin = get_sumo_binary("netconvert")
    cmd = [
        netconvert_bin,
        "--node-files", str(nod_path),
        "--edge-files", str(edg_path),
        "--output-file", str(net_path),
        "--tls.guess", "true",
        "--junctions.join", "false",
        "--geometry.remove", "false",
        "--no-warnings", "true",
    ]
    subprocess.run(cmd, check=True)

    print("[4/4] Verifying 1-to-1 SUMO edge mapping...")
    import sumolib  # ensure_sumo_env already ran via get_sumo_binary

    net = sumolib.net.readNet(str(net_path), withInternal=False)
    edge_id_to_graph_idx: dict[str, int] = {}
    for e in net.getEdges():
        eid = e.getID()
        if eid.startswith("e_"):
            edge_id_to_graph_idx[eid] = int(eid.split("_", 1)[1])

    total_edges = int(edge_index.shape[1])
    valid_edges = len(edge_id_to_graph_idx)
    coverage_pct = 100.0 * valid_edges / max(total_edges, 1)

    mapping = {
        "net_file": str(net_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "utm_origin_x": round(x_min, 3),
        "utm_origin_y": round(y_min, 3),
        "num_graph_nodes": int(len(node_ids)),
        "num_graph_edges": total_edges,
        "skipped_self_loops": skipped_self_loops,
        "num_sumo_edges": valid_edges,
        "coverage_pct": round(coverage_pct, 2),
        "zone_speed_calibration_ratios": zone_cal_ratios,
        "edge_id_to_graph_idx": edge_id_to_graph_idx,
    }
    map_path = sumo_dir / "sumo_edge_mapping.json"
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)

    print(
        f"      SUMO network built: {valid_edges}/{total_edges} edges mapped "
        f"({coverage_pct:.2f}% coverage) -> {net_path}"
    )


if __name__ == "__main__":
    main()

"""Simulate Day 5 cross-zone boundary incident spillback (RSU-0 Yarmouk <-> RSU-4 Downtown) in SUMO."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import sumolib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config
from src.phase2_digital_twin.run_digital_twin import (
    PENETRATION_RATES,
    aggregate_edges_to_nodes,
    parse_edgedata_xml,
    parse_emissions_xml,
)
from src.phase2_digital_twin.sumo_utils import get_sumo_binary


INCIDENT_BEGIN_SEC = 48600   # 13:30
INCIDENT_END_SEC = 55800     # 15:30
INCIDENT_SPEED_MS = 2.0      # 7.2 km/h severe bottleneck
SPILLBACK_STEP_START = 162   # 13:30 (step 162 * 5 min)
SPILLBACK_STEP_END = 192     # 16:00 (covers 30-min post-incident recovery)


def select_z0_z4_incident_corridor(
    edge_index: np.ndarray,
    edge_length_m: np.ndarray,
    node_zone: np.ndarray,
    max_edges: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select Z0<->Z4 boundary edges + highest-centrality 1-hop adjacent edges (~25 total) and 2-hop affected nodes."""
    src, dst = edge_index[0], edge_index[1]
    num_nodes = len(node_zone)

    # Node total degree for corridor centrality ranking
    node_deg = np.bincount(src, minlength=num_nodes) + np.bincount(dst, minlength=num_nodes)

    z0_to_z4 = (node_zone[src] == 0) & (node_zone[dst] == 4)
    z4_to_z0 = (node_zone[src] == 4) & (node_zone[dst] == 0)
    direct_idx = np.where(z0_to_z4 | z4_to_z0)[0]
    if len(direct_idx) == 0:
        raise RuntimeError("No cross-zone edges found between Z0 and Z4.")

    direct_nodes = set(src[direct_idx].tolist()) | set(dst[direct_idx].tolist())
    one_hop_candidates = []
    for e_i in range(len(src)):
        if e_i in set(direct_idx.tolist()):
            continue
        u, v = int(src[e_i]), int(dst[e_i])
        if (u in direct_nodes or v in direct_nodes) and (node_zone[u] in (0, 4)) and (node_zone[v] in (0, 4)):
            score = float(edge_length_m[e_i]) + 25.0 * float(node_deg[u] + node_deg[v])
            one_hop_candidates.append((score, e_i))

    one_hop_candidates.sort(reverse=True)
    needed = max(0, max_edges - len(direct_idx))
    chosen = list(direct_idx.tolist()) + [e_i for _, e_i in one_hop_candidates[:needed]]
    incident_edges = np.array(sorted(set(chosen)), dtype=np.int64)

    # 2-hop affected nodes around incident edges for spillback evaluation
    adj: dict[int, list[int]] = {i: [] for i in range(num_nodes)}
    for u, v in zip(src.tolist(), dst.tolist()):
        adj[u].append(v)
        adj[v].append(u)

    frontier = set(src[incident_edges].tolist()) | set(dst[incident_edges].tolist())
    visited = set(frontier)
    for _ in range(2):
        next_f: set[int] = set()
        for n in frontier:
            for nb in adj[n]:
                if nb not in visited:
                    visited.add(nb)
                    next_f.add(nb)
        frontier = next_f

    affected_nodes = np.array(sorted(visited), dtype=np.int64)
    inc_z0 = np.array([n for n in affected_nodes if int(node_zone[n]) == 0], dtype=np.int64)
    inc_z4 = np.array([n for n in affected_nodes if int(node_zone[n]) == 4], dtype=np.int64)
    return incident_edges, affected_nodes, inc_z0, inc_z4


def write_vss_and_day5_configs(
    sumo_dir: Path,
    net: sumolib.net.Net,
    incident_sumo_ids: list[str],
    bin_sec: int = 300,
    end_sec: int = 86400,
    sumo_scale: float = 0.75,
) -> tuple[Path, Path, Path]:
    """Write incident_day5_vss.add.xml, additional_outputs_day5.add.xml, and irbid_day5.sumocfg."""
    vss_path = sumo_dir / "incident_day5_vss.add.xml"
    vss_root = ET.Element("additional")
    for eid in incident_sumo_ids:
        edge = net.getEdge(eid)
        lane_ids = " ".join(lane.getID() for lane in edge.getLanes())
        vss_el = ET.SubElement(vss_root, "variableSpeedSign", id=f"vss_{eid}", lanes=lane_ids)
        ET.SubElement(vss_el, "step", time=str(INCIDENT_BEGIN_SEC), speed=f"{INCIDENT_SPEED_MS:.2f}")
        ET.SubElement(vss_el, "step", time=str(INCIDENT_END_SEC), speed="-1")
    ET.ElementTree(vss_root).write(vss_path, encoding="utf-8", xml_declaration=True)

    add_out_path = sumo_dir / "additional_outputs_day5.add.xml"
    add_root = ET.Element("additional")
    ET.SubElement(
        add_root,
        "edgeData",
        id="traffic_5min_day5",
        freq=str(bin_sec),
        file="out_edgedata_day5.xml",
        excludeEmpty="true",
    )
    ET.SubElement(
        add_root,
        "edgeData",
        id="emissions_5min_day5",
        type="emissions",
        freq=str(bin_sec),
        file="out_emissions_day5.xml",
        excludeEmpty="true",
    )
    ET.ElementTree(add_root).write(add_out_path, encoding="utf-8", xml_declaration=True)

    cfg_path = sumo_dir / "irbid_day5.sumocfg"
    cfg_root = ET.Element("configuration")
    inp = ET.SubElement(cfg_root, "input")
    ET.SubElement(inp, "net-file", value="irbid_qasabah.net.xml")
    ET.SubElement(inp, "route-files", value="irbid_qasabah.rou.xml")
    ET.SubElement(inp, "additional-files", value="additional_outputs_day5.add.xml,incident_day5_vss.add.xml")

    t_el = ET.SubElement(cfg_root, "time")
    ET.SubElement(t_el, "begin", value="0")
    ET.SubElement(t_el, "end", value=str(end_sec))
    ET.SubElement(t_el, "step-length", value="1.0")

    proc = ET.SubElement(cfg_root, "processing")
    ET.SubElement(proc, "scale", value=f"{sumo_scale:.3f}")
    ET.SubElement(proc, "time-to-teleport", value="180")
    ET.SubElement(proc, "ignore-route-errors", value="true")

    meso = ET.SubElement(cfg_root, "mesoscopic")
    ET.SubElement(meso, "mesosim", value="true")
    ET.SubElement(meso, "meso-junction-control", value="true")
    ET.SubElement(meso, "meso-tls-penalty", value="0.25")
    ET.SubElement(meso, "meso-minor-penalty", value="2.0")

    rep = ET.SubElement(cfg_root, "report")
    ET.SubElement(rep, "no-warnings", value="true")
    ET.SubElement(rep, "no-step-log", value="true")

    ET.ElementTree(cfg_root).write(cfg_path, encoding="utf-8", xml_declaration=True)
    return vss_path, add_out_path, cfg_path


def main() -> None:
    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    sumo_dir = PROJECT_ROOT / "data" / "sumo"

    fed = np.load(processed_dir / "irbid_qasabah_fedgraph.npz")
    day4_edge_path = processed_dir / "irbid_day4_test_edges.npz"
    day4_edges = np.load(day4_edge_path)["edge_features"] if day4_edge_path.exists() else None
    cloud4d_path = processed_dir / "irbid_qasabah_cloud_4d.npz"
    cloud4d = np.load(cloud4d_path) if cloud4d_path.exists() else None

    with open(sumo_dir / "sumo_edge_mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)

    edge_index = fed["edge_index"]
    edge_length_m = fed["edge_length_m"]
    node_zone = fed["node_zone"]
    num_nodes = int(fed["node_osmid"].shape[0])
    num_edges = int(edge_index.shape[1])

    edge_id_to_idx = {str(k): int(v) for k, v in mapping["edge_id_to_graph_idx"].items()}
    idx_to_edge_id = {v: k for k, v in edge_id_to_idx.items()}

    cal_spd_path = sumo_dir / "calibrated_edge_speeds.npy"
    base_speed_kph = (
        np.load(cal_spd_path).astype(np.float32)
        if cal_spd_path.exists()
        else fed["edge_speed_kph"].astype(np.float32)
    )

    inc_edges, affected_nodes, inc_z0, inc_z4 = select_z0_z4_incident_corridor(
        edge_index=edge_index,
        edge_length_m=edge_length_m,
        node_zone=node_zone,
        max_edges=25,
    )
    inc_sumo_ids = [idx_to_edge_id[int(e)] for e in inc_edges]
    print(
        f"[Day 5 Incident] Selected {len(inc_edges)} boundary corridor edges (Z0<->Z4), "
        f"{len(affected_nodes)} 2-hop affected nodes (Z0={len(inc_z0)}, Z4={len(inc_z4)})."
    )

    net = sumolib.net.readNet(str(sumo_dir / "irbid_qasabah.net.xml"))
    _, _, cfg_path = write_vss_and_day5_configs(
        sumo_dir=sumo_dir,
        net=net,
        incident_sumo_ids=inc_sumo_ids,
        bin_sec=300,
        end_sec=86400,
        sumo_scale=0.75,
    )

    sumo_bin = get_sumo_binary("sumo")
    print("[Day 5 Incident] Running 24h mesoscopic SUMO with 13:30-15:30 boundary VSS drop (2.0 m/s)...")
    subprocess.run([sumo_bin, "-c", cfg_path.name, "--seed", "105"], cwd=str(sumo_dir), check=True)

    bin_sec = 300
    num_steps = 288
    spd_kph, occ, dens, veh_cnt = parse_edgedata_xml(
        sumo_dir / "out_edgedata_day5.xml",
        edge_id_to_idx=edge_id_to_idx,
        num_steps=num_steps,
        num_edges=num_edges,
        bin_sec=bin_sec,
        base_speed_kph=base_speed_kph,
    )
    co2_gps, total_co2_kg = parse_emissions_xml(
        sumo_dir / "out_emissions_day5.xml",
        edge_id_to_idx=edge_id_to_idx,
        num_steps=num_steps,
        num_edges=num_edges,
        bin_sec=bin_sec,
    )
    edge_features = np.stack([spd_kph, occ, dens, co2_gps], axis=-1).astype(np.float32)
    node_features, node_veh = aggregate_edges_to_nodes(
        edge_features=edge_features,
        veh_count=veh_cnt,
        edge_index=edge_index,
        edge_length_m=edge_length_m,
        num_nodes=num_nodes,
    )

    rng = np.random.default_rng(105)
    iov_masks = np.zeros((len(PENETRATION_RATES), num_steps, num_nodes), dtype=bool)
    for p_idx, pen in enumerate(PENETRATION_RATES):
        p_obs = 1.0 - np.power(1.0 - float(pen), np.maximum(node_veh, 0.0))
        iov_masks[p_idx] = rng.random((num_steps, num_nodes)) < p_obs

    timestamps_min = np.arange(num_steps, dtype=np.int32) * 5

    # Verify real congestion drop vs Day 4 normal peak on incident corridor
    inc_win_slice = slice(SPILLBACK_STEP_START, 186)  # 13:30-15:30 active incident
    d5_edge_spd = float(spd_kph[inc_win_slice, inc_edges].mean())
    d5_aff_spd = float(node_features[inc_win_slice, affected_nodes, 0].mean())
    if day4_edges is not None:
        d4_edge_spd = float(day4_edges[inc_win_slice, inc_edges, 0].mean())
        print(
            f"[VERIFY] Incident edges mean speed (13:30-15:30): Day4={d4_edge_spd:.2f} km/h -> "
            f"Day5={d5_edge_spd:.2f} km/h (drop={d4_edge_spd - d5_edge_spd:+.2f} km/h)"
        )
    if cloud4d is not None:
        d4_nodes = cloud4d["node_features"][864:1152]
        d4_aff_spd = float(d4_nodes[inc_win_slice, affected_nodes, 0].mean())
        print(
            f"[VERIFY] 2-hop affected nodes mean speed (13:30-15:30): Day4={d4_aff_spd:.2f} km/h -> "
            f"Day5={d5_aff_spd:.2f} km/h (drop={d4_aff_spd - d5_aff_spd:+.2f} km/h)"
        )

    out_path = processed_dir / "irbid_day5_incident.npz"
    np.savez_compressed(
        out_path,
        node_features=node_features,
        edge_features=edge_features,
        iov_observation_masks=iov_masks,
        timestamps_min=timestamps_min,
        incident_edge_indices=inc_edges,
        incident_sumo_ids=np.array(inc_sumo_ids),
        affected_nodes=affected_nodes,
        incident_nodes_z0=inc_z0,
        incident_nodes_z4=inc_z4,
        incident_step_start=np.int32(SPILLBACK_STEP_START),
        incident_step_end=np.int32(SPILLBACK_STEP_END),
        total_co2_kg=np.float32(total_co2_kg),
    )
    print(f"[SAVED] {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB) | Total CO2={total_co2_kg:.1f} kg")


if __name__ == "__main__":
    main()

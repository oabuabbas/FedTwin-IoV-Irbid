"""Run the 24-hour Irbid Al-Qasabah SUMO Digital Twin and export spatiotemporal traffic tensors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config
from src.phase2_digital_twin.sumo_utils import get_sumo_binary


PENETRATION_RATES = np.array([0.10, 0.25, 0.50, 0.75, 1.00], dtype=np.float32)


def write_sumo_configs(
    sumo_dir: Path, end_sec: int, bin_sec: int = 300, sumo_scale: float = 0.65
) -> tuple[Path, Path]:
    """Create additional_outputs.add.xml and irbid_qasabah.sumocfg."""
    add_path = sumo_dir / "additional_outputs.add.xml"
    add_root = ET.Element("additional")
    ET.SubElement(
        add_root,
        "edgeData",
        id="traffic_5min",
        freq=str(bin_sec),
        file="out_edgedata.xml",
        excludeEmpty="true",
    )
    ET.SubElement(
        add_root,
        "edgeData",
        id="emissions_5min",
        type="emissions",
        freq=str(bin_sec),
        file="out_emissions.xml",
        excludeEmpty="true",
    )
    ET.ElementTree(add_root).write(add_path, encoding="utf-8", xml_declaration=True)

    cfg_path = sumo_dir / "irbid_qasabah.sumocfg"
    cfg_root = ET.Element("configuration")
    inp = ET.SubElement(cfg_root, "input")
    ET.SubElement(inp, "net-file", value="irbid_qasabah.net.xml")
    ET.SubElement(inp, "route-files", value="irbid_qasabah.rou.xml")
    ET.SubElement(inp, "additional-files", value="additional_outputs.add.xml")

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
    return cfg_path, add_path


def parse_edgedata_xml(
    xml_path: Path,
    edge_id_to_idx: dict[str, int],
    num_steps: int,
    num_edges: int,
    bin_sec: int,
    base_speed_kph: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse traffic out_edgedata.xml into (speed_kph, occupancy_pct, density_vpkm, veh_count)."""
    speed_kph = np.broadcast_to(base_speed_kph[None, :], (num_steps, num_edges)).copy()
    occupancy = np.zeros((num_steps, num_edges), dtype=np.float32)
    density = np.zeros((num_steps, num_edges), dtype=np.float32)
    veh_count = np.zeros((num_steps, num_edges), dtype=np.float32)

    t_idx = -1
    for event, elem in ET.iterparse(str(xml_path), events=("start", "end")):
        if event == "start" and elem.tag == "interval":
            begin_s = float(elem.attrib.get("begin", "0"))
            t_idx = int(round(begin_s / bin_sec))
        elif event == "end" and elem.tag == "edge":
            if 0 <= t_idx < num_steps:
                eid = elem.attrib.get("id", "")
                g_idx = edge_id_to_idx.get(eid)
                if g_idx is not None:
                    spd_ms = elem.attrib.get("speed")
                    if spd_ms is not None and float(spd_ms) >= 0.0:
                        speed_kph[t_idx, g_idx] = min(
                            float(spd_ms) * 3.6, float(base_speed_kph[g_idx]) * 1.15
                        )
                    occ = elem.attrib.get("occupancy")
                    if occ is not None:
                        occupancy[t_idx, g_idx] = float(occ)
                    dens = elem.attrib.get("density")
                    if dens is not None:
                        density[t_idx, g_idx] = float(dens)
                    entered = float(elem.attrib.get("entered", 0.0))
                    departed = float(elem.attrib.get("departed", 0.0))
                    sampled_s = float(elem.attrib.get("sampledSeconds", 0.0))
                    veh_count[t_idx, g_idx] = max(entered + departed, sampled_s / 30.0)
            elem.clear()
        elif event == "end" and elem.tag == "interval":
            elem.clear()

    return speed_kph, occupancy, density, veh_count


def parse_emissions_xml(
    xml_path: Path,
    edge_id_to_idx: dict[str, int],
    num_steps: int,
    num_edges: int,
    bin_sec: int,
) -> tuple[np.ndarray, float]:
    """Parse emissions out_emissions.xml into CO2 (g/s) tensor and total CO2 (kg)."""
    co2_gps = np.zeros((num_steps, num_edges), dtype=np.float32)
    total_co2_mg = 0.0

    t_idx = -1
    for event, elem in ET.iterparse(str(xml_path), events=("start", "end")):
        if event == "start" and elem.tag == "interval":
            begin_s = float(elem.attrib.get("begin", "0"))
            t_idx = int(round(begin_s / bin_sec))
        elif event == "end" and elem.tag == "edge":
            if 0 <= t_idx < num_steps:
                eid = elem.attrib.get("id", "")
                g_idx = edge_id_to_idx.get(eid)
                if g_idx is not None:
                    co2_abs_mg = float(elem.attrib.get("CO2_abs", 0.0))
                    total_co2_mg += co2_abs_mg
                    co2_gps[t_idx, g_idx] = co2_abs_mg / (1000.0 * bin_sec)
            elem.clear()
        elif event == "end" and elem.tag == "interval":
            elem.clear()

    return co2_gps, total_co2_mg / 1e6


def aggregate_edges_to_nodes(
    edge_features: np.ndarray,
    veh_count: np.ndarray,
    edge_index: np.ndarray,
    edge_length_m: np.ndarray,
    num_nodes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate (T, E, 4) edge features to (T, N, 4) node features and (T, N) vehicle counts."""
    t_steps, _, feat_dim = edge_features.shape
    node_features = np.zeros((t_steps, num_nodes, feat_dim), dtype=np.float32)
    node_veh = np.zeros((t_steps, num_nodes), dtype=np.float32)

    src = edge_index[0]
    dst = edge_index[1]
    lengths = np.maximum(edge_length_m, 1.0)

    # Length-weighted average for speed (ch 0); unweighted incident mean for occ/dens; sum for CO2
    node_len_sum = np.zeros(num_nodes, dtype=np.float32)
    node_deg = np.zeros(num_nodes, dtype=np.float32)
    np.add.at(node_len_sum, src, lengths)
    np.add.at(node_len_sum, dst, lengths)
    np.add.at(node_deg, src, 1.0)
    np.add.at(node_deg, dst, 1.0)
    node_len_sum = np.maximum(node_len_sum, 1.0)
    node_deg = np.maximum(node_deg, 1.0)

    for t in range(t_steps):
        spd_weighted = edge_features[t, :, 0] * lengths
        np.add.at(node_features[t, :, 0], src, spd_weighted)
        np.add.at(node_features[t, :, 0], dst, spd_weighted)
        node_features[t, :, 0] /= node_len_sum

        for ch in (1, 2):
            np.add.at(node_features[t, :, ch], src, edge_features[t, :, ch])
            np.add.at(node_features[t, :, ch], dst, edge_features[t, :, ch])
            node_features[t, :, ch] /= node_deg

        # Total local CO2 rate divided equally between endpoints to conserve sum
        half_co2 = 0.5 * edge_features[t, :, 3]
        np.add.at(node_features[t, :, 3], src, half_co2)
        np.add.at(node_features[t, :, 3], dst, half_co2)

        np.add.at(node_veh[t], src, 0.5 * veh_count[t])
        np.add.at(node_veh[t], dst, 0.5 * veh_count[t])

    return node_features, node_veh


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SUMO Digital Twin and export tensors.")
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument("--bin-sec", type=int, default=300)
    parser.add_argument("--sumo-scale", type=float, default=0.65)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    sumo_dir = PROJECT_ROOT / "data" / "sumo"

    end_sec = args.hours * 3600
    num_steps = end_sec // args.bin_sec

    print(
        f"[1/4] Configuring and launching headless mesoscopic SUMO "
        f"({args.hours}h, {args.bin_sec}s bins, scale={args.sumo_scale})..."
    )
    cfg_path, _ = write_sumo_configs(
        sumo_dir, end_sec=end_sec, bin_sec=args.bin_sec, sumo_scale=args.sumo_scale
    )
    sumo_bin = get_sumo_binary("sumo")
    subprocess.run([sumo_bin, "-c", str(cfg_path)], cwd=str(sumo_dir), check=True)

    print("[2/4] Parsing SUMO traffic and HBEFA3 emission outputs...")
    bundle = np.load(processed_dir / "irbid_qasabah_fedgraph.npz")
    with open(sumo_dir / "sumo_edge_mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)
    with open(processed_dir / "irbid_qasabah_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    edge_index = bundle["edge_index"]
    edge_length_m = bundle["edge_length_m"]
    cal_speeds_path = sumo_dir / "calibrated_edge_speeds.npy"
    if cal_speeds_path.exists():
        edge_speed_kph = np.load(cal_speeds_path).astype(np.float32)
        cal_status = "calibrated_with_tomtom_orbis"
    else:
        edge_speed_kph = bundle["edge_speed_kph"]
        cal_status = "empirical_prior_pending_api"
    node_zone = bundle["node_zone"]
    num_nodes = int(bundle["node_osmid"].shape[0])
    num_edges = int(edge_index.shape[1])
    edge_id_to_idx = {str(k): int(v) for k, v in mapping["edge_id_to_graph_idx"].items()}

    spd_kph, occ, dens, veh_cnt = parse_edgedata_xml(
        sumo_dir / "out_edgedata.xml",
        edge_id_to_idx=edge_id_to_idx,
        num_steps=num_steps,
        num_edges=num_edges,
        bin_sec=args.bin_sec,
        base_speed_kph=edge_speed_kph,
    )
    co2_gps, total_co2_kg = parse_emissions_xml(
        sumo_dir / "out_emissions.xml",
        edge_id_to_idx=edge_id_to_idx,
        num_steps=num_steps,
        num_edges=num_edges,
        bin_sec=args.bin_sec,
    )

    edge_features = np.stack([spd_kph, occ, dens, co2_gps], axis=-1).astype(np.float32)

    print("[3/4] Aggregating node features and IoV penetration observation masks...")
    node_features, node_veh = aggregate_edges_to_nodes(
        edge_features=edge_features,
        veh_count=veh_cnt,
        edge_index=edge_index,
        edge_length_m=edge_length_m,
        num_nodes=num_nodes,
    )

    rng = np.random.default_rng(args.seed)
    iov_masks = np.zeros((len(PENETRATION_RATES), num_steps, num_nodes), dtype=bool)
    for p_idx, pen in enumerate(PENETRATION_RATES):
        # Probability at least 1 IoV-equipped vehicle traverses the node in the 5-min bin
        p_obs = 1.0 - np.power(1.0 - float(pen), np.maximum(node_veh, 0.0))
        iov_masks[p_idx] = rng.random((num_steps, num_nodes)) < p_obs

    timestamps_min = np.arange(0, num_steps * (args.bin_sec // 60), args.bin_sec // 60, dtype=np.int32)

    print("[4/4] Exporting spatiotemporal traffic tensor bundle & summary...")
    out_npz = processed_dir / "irbid_qasabah_traffic_timeseries.npz"
    np.savez_compressed(
        out_npz,
        edge_features=edge_features,
        node_features=node_features,
        iov_observation_masks=iov_masks,
        penetration_rates=PENETRATION_RATES,
        timestamps_min=timestamps_min,
        calibrated_edge_speed_kph=edge_speed_kph.astype(np.float32),
        feature_names=np.array(["speed_kph", "occupancy_pct", "density_veh_per_km", "co2_g_per_s"]),
    )

    # Compute hourly and per-zone statistics for summary & figures
    steps_per_hour = 3600 // args.bin_sec
    zone_hourly_speeds: dict[str, list[float]] = {}
    zone_peak_vs_offpeak: list[dict] = []

    for z_info in metadata["zones"]:
        z_id = int(z_info["zone_id"])
        z_mask = node_zone == z_id
        z_speeds = node_features[:, z_mask, 0]  # (T, N_z)
        hourly = [
            round(float(z_speeds[h * steps_per_hour : (h + 1) * steps_per_hour].mean()), 2)
            for h in range(args.hours)
        ]
        zone_hourly_speeds[z_info["zone_name"]] = hourly

        morning_peak = float(z_speeds[7 * steps_per_hour : 9 * steps_per_hour].mean())
        midday_peak = float(z_speeds[13 * steps_per_hour : 15 * steps_per_hour].mean())
        night_offpeak = float(z_speeds[2 * steps_per_hour : 5 * steps_per_hour].mean())
        zone_peak_vs_offpeak.append(
            {
                "zone_id": z_id,
                "zone_name": z_info["zone_name"],
                "morning_peak_speed_kph": round(morning_peak, 2),
                "midday_peak_speed_kph": round(midday_peak, 2),
                "night_offpeak_speed_kph": round(night_offpeak, 2),
            }
        )

    summary = {
        "project_name": cfg["project_name"],
        "simulation_mode": "sumo_mesoscopic",
        "calibration_status": cal_status,
        "num_timesteps": int(num_steps),
        "bin_seconds": int(args.bin_sec),
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "overall_mean_speed_kph": round(float(node_features[:, :, 0].mean()), 2),
        "peak_hour_08_mean_speed_kph": round(
            float(node_features[8 * steps_per_hour : 9 * steps_per_hour, :, 0].mean()), 2
        ),
        "peak_hour_14_mean_speed_kph": round(
            float(node_features[14 * steps_per_hour : 15 * steps_per_hour, :, 0].mean()), 2
        ),
        "offpeak_hour_03_mean_speed_kph": round(
            float(node_features[3 * steps_per_hour : 4 * steps_per_hour, :, 0].mean()), 2
        ),
        "total_simulated_co2_kg": round(float(total_co2_kg), 2),
        "iov_node_coverage_pct_by_penetration": {
            f"{int(p * 100)}%": round(100.0 * float(iov_masks[i].mean()), 2)
            for i, p in enumerate(PENETRATION_RATES)
        },
        "zone_peak_vs_offpeak": zone_peak_vs_offpeak,
        "zone_hourly_speeds_kph": zone_hourly_speeds,
    }
    summary_path = processed_dir / "digital_twin_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(
        f"      Exported {out_npz.name} | shape node_features={node_features.shape}, "
        f"edge_features={edge_features.shape}"
    )
    print(
        f"      Mean speed: overall={summary['overall_mean_speed_kph']} km/h, "
        f"08:00={summary['peak_hour_08_mean_speed_kph']} km/h, "
        f"14:00={summary['peak_hour_14_mean_speed_kph']} km/h, "
        f"03:00={summary['offpeak_hour_03_mean_speed_kph']} km/h | CO2={summary['total_simulated_co2_kg']} kg"
    )


if __name__ == "__main__":
    main()

"""Build a 4-day (96-hour, 1,152 steps) TomTom-calibrated SUMO dataset for Phase 3 GPU training."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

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


DAY_SPECS = [
    {"day": 1, "split": "train", "scale": 0.65, "seed": 42, "reuse_day1": True},
    {"day": 2, "split": "train", "scale": 0.72, "seed": 102, "reuse_day1": False},
    {"day": 3, "split": "val", "scale": 0.58, "seed": 103, "reuse_day1": False},
    {"day": 4, "split": "test", "scale": 0.75, "seed": 104, "reuse_day1": False},
]


def simulate_one_day(
    sumo_dir: Path,
    sumo_bin: str,
    edge_id_to_idx: dict[str, int],
    edge_index: np.ndarray,
    edge_length_m: np.ndarray,
    base_speed_kph: np.ndarray,
    num_nodes: int,
    num_edges: int,
    scale: float,
    seed: int,
    bin_sec: int = 300,
    hours: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one 24h mesoscopic SUMO simulation and return (node_features, edge_features, iov_masks)."""
    end_sec = hours * 3600
    num_steps = end_sec // bin_sec

    cmd = [
        sumo_bin,
        "-c", "irbid_qasabah.sumocfg",
        "--scale", f"{scale:.3f}",
        "--seed", str(seed),
    ]
    subprocess.run(cmd, cwd=str(sumo_dir), check=True)

    spd_kph, occ, dens, veh_cnt = parse_edgedata_xml(
        sumo_dir / "out_edgedata.xml",
        edge_id_to_idx=edge_id_to_idx,
        num_steps=num_steps,
        num_edges=num_edges,
        bin_sec=bin_sec,
        base_speed_kph=base_speed_kph,
    )
    co2_gps, _ = parse_emissions_xml(
        sumo_dir / "out_emissions.xml",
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

    rng = np.random.default_rng(seed)
    iov_masks = np.zeros((len(PENETRATION_RATES), num_steps, num_nodes), dtype=bool)
    for p_idx, pen in enumerate(PENETRATION_RATES):
        p_obs = 1.0 - np.power(1.0 - float(pen), np.maximum(node_veh, 0.0))
        iov_masks[p_idx] = rng.random((num_steps, num_nodes)) < p_obs

    return node_features, edge_features, iov_masks


def main() -> None:
    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    sumo_dir = PROJECT_ROOT / "data" / "sumo"

    day1_path = processed_dir / "irbid_qasabah_traffic_timeseries.npz"
    fed_path = processed_dir / "irbid_qasabah_fedgraph.npz"
    if not day1_path.exists() or not fed_path.exists():
        raise FileNotFoundError("Missing Phase 2 Day-1 dataset. Run Phase 2 first.")

    fed = np.load(fed_path)
    day1 = np.load(day1_path)
    with open(sumo_dir / "sumo_edge_mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)

    edge_index = fed["edge_index"]
    edge_length_m = fed["edge_length_m"]
    num_nodes = int(fed["node_osmid"].shape[0])
    num_edges = int(edge_index.shape[1])
    edge_id_to_idx = {str(k): int(v) for k, v in mapping["edge_id_to_graph_idx"].items()}

    if "calibrated_edge_speed_kph" in day1.files:
        base_speed_kph = day1["calibrated_edge_speed_kph"].astype(np.float32)
    else:
        base_speed_kph = fed["edge_speed_kph"].astype(np.float32)

    sumo_bin = get_sumo_binary("sumo")
    all_node_feats: list[np.ndarray] = []
    all_iov_masks: list[np.ndarray] = []
    day4_edge_features: np.ndarray | None = None

    for spec in DAY_SPECS:
        if spec["reuse_day1"]:
            nf = day1["node_features"].astype(np.float32)
            masks = day1["iov_observation_masks"].astype(bool)
            print(
                f"[Day {spec['day']}/4 | {spec['split']}] Reused existing Day 1 tensor: "
                f"mean_speed={nf[:, :, 0].mean():.2f} km/h"
            )
        else:
            print(
                f"[Day {spec['day']}/4 | {spec['split']}] Running 24h mesoscopic SUMO "
                f"(scale={spec['scale']}, seed={spec['seed']})..."
            )
            nf, ef, masks = simulate_one_day(
                sumo_dir=sumo_dir,
                sumo_bin=sumo_bin,
                edge_id_to_idx=edge_id_to_idx,
                edge_index=edge_index,
                edge_length_m=edge_length_m,
                base_speed_kph=base_speed_kph,
                num_nodes=num_nodes,
                num_edges=num_edges,
                scale=spec["scale"],
                seed=spec["seed"],
            )
            print(
                f"      Completed Day {spec['day']}: mean_speed={nf[:, :, 0].mean():.2f} km/h, "
                f"std={nf[:, :, 0].std():.2f} km/h"
            )
            if spec["day"] == 4:
                day4_edge_features = ef

        all_node_feats.append(nf)
        all_iov_masks.append(masks)

    node_features_4d = np.concatenate(all_node_feats, axis=0)  # (1152, 2480, 4)
    iov_masks_4d = np.concatenate(all_iov_masks, axis=1)       # (5, 1152, 2480)
    timestamps_min = np.arange(0, node_features_4d.shape[0] * 5, 5, dtype=np.int32)
    day_scales = np.array([s["scale"] for s in DAY_SPECS], dtype=np.float32)

    cloud_path = processed_dir / "irbid_qasabah_cloud_4d.npz"
    np.savez_compressed(
        cloud_path,
        node_features=node_features_4d,
        iov_observation_masks=iov_masks_4d,
        penetration_rates=PENETRATION_RATES,
        timestamps_min=timestamps_min,
        calibrated_edge_speed_kph=base_speed_kph,
        day_scales=day_scales,
        feature_names=np.array(["speed_kph", "occupancy_pct", "density_veh_per_km", "co2_g_per_s"]),
    )

    assert day4_edge_features is not None
    day4_edges_path = processed_dir / "irbid_day4_test_edges.npz"
    np.savez_compressed(
        day4_edges_path,
        edge_features=day4_edge_features,
        calibrated_edge_speed_kph=base_speed_kph,
    )

    print(
        f"[OK] Saved 4-day cloud bundle -> {cloud_path} "
        f"(shape={node_features_4d.shape}, size={cloud_path.stat().st_size / 1e6:.2f} MB)"
    )
    print(f"[OK] Saved Day-4 edge ground truth -> {day4_edges_path}")


if __name__ == "__main__":
    main()

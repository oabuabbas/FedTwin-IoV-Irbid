"""Generate 24-hour multi-zone OD demand for Irbid Al-Qasabah and compile routes with duarouter."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config
from src.phase2_digital_twin.sumo_utils import get_sumo_binary


# Hourly demand intensity (vehicles/hour) calibrated to reflect Irbid Al-Qasabah diurnal rhythm:
# - Night lull (00:00-05:00)
# - Morning university & work rush (07:00-09:30)
# - Midday university dispersal (13:00-15:30)
# - Evening commercial/Downtown rush (17:00-20:30)
HOURLY_BASE_DEMAND_VPH = [
    220, 150, 110, 100, 130, 260,   # 00:00 - 05:59
    780, 1950, 2350, 1650, 1350, 1450,  # 06:00 - 11:59
    1700, 2250, 2400, 1950, 1750, 2100,  # 12:00 - 17:59
    2250, 1900, 1450, 1050, 720, 420,    # 18:00 - 23:59
]


def zone_od_weights(hour: int, num_zones: int) -> tuple[np.ndarray, np.ndarray]:
    """Return origin and destination probability distributions across the 6 RSU zones by hour.

    Zone mapping (from Phase 1):
      0: Yarmouk University (south-central attraction)
      1: Al-Bariha (north-west residential)
      2: East
      3: South-East
      4: Downtown Irbid (central commercial core)
      5: North-East
    """
    orig = np.ones(num_zones, dtype=np.float64)
    dest = np.ones(num_zones, dtype=np.float64)

    if 6 <= hour <= 10:
        # Morning inbound toward Downtown (4) & Yarmouk University (0)
        orig = np.array([0.8, 1.4, 1.3, 1.3, 0.9, 1.5])
        dest = np.array([1.9, 0.7, 0.8, 0.8, 2.0, 0.7])
    elif 12 <= hour <= 15:
        # Midday university dispersal & school/work return
        orig = np.array([1.9, 0.9, 0.9, 0.9, 1.7, 0.9])
        dest = np.array([1.0, 1.3, 1.3, 1.3, 1.1, 1.4])
    elif 17 <= hour <= 20:
        # Evening commercial & Downtown circulation
        orig = np.array([1.1, 1.1, 1.2, 1.1, 1.5, 1.2])
        dest = np.array([1.2, 1.0, 1.2, 1.0, 1.7, 1.1])
    else:
        # Off-peak balanced flow with slight central weight
        orig = np.array([1.0, 0.9, 1.0, 0.9, 1.2, 1.0])
        dest = np.array([1.0, 0.9, 1.0, 0.9, 1.2, 1.0])

    return orig / orig.sum(), dest / dest.sum()


def derive_hourly_demand_from_tomtom(tomtom_csv: Path) -> list[float]:
    """Derive 24h demand shape from empirical TomTom Orbis hourly congestion deficit."""
    df = pd.read_csv(tomtom_csv)
    df["hour"] = pd.to_datetime(df["timestamp_local"]).dt.hour
    hourly_ratio = df.groupby("hour")["congestion_ratio"].mean()

    raw_weights = []
    for h in range(24):
        ratio = float(hourly_ratio.get(h, 0.95))
        deficit = max(0.02, 1.0 - min(ratio, 0.99))
        raw_weights.append(deficit)

    max_def = max(raw_weights) or 1.0
    # Blend gentle night floor (0.12) with empirical diurnal congestion shape, matching base daily volume
    shaped = np.array([0.12 + 0.88 * (w / max_def) for w in raw_weights], dtype=np.float64)
    mean_base = float(np.mean(HOURLY_BASE_DEMAND_VPH))
    scaled = shaped * (mean_base / float(shaped.mean()))
    return [round(float(v), 1) for v in scaled]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 24h SUMO demand for Irbid Al-Qasabah.")
    parser.add_argument("--hours", type=int, default=24, help="Simulation horizon in hours.")
    parser.add_argument("--scale", type=float, default=1.0, help="Global demand scale factor.")
    parser.add_argument("--tomtom-csv", type=Path, default=None, help="Optional TomTom CSV to shape hourly demand.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    hourly_profile = HOURLY_BASE_DEMAND_VPH
    if args.tomtom_csv is not None and args.tomtom_csv.exists():
        hourly_profile = derive_hourly_demand_from_tomtom(args.tomtom_csv)
        print(f"[0/2] Anchored 24h demand profile to TomTom Orbis ({args.tomtom_csv.name}).")

    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    sumo_dir = PROJECT_ROOT / "data" / "sumo"

    bundle = np.load(processed_dir / "irbid_qasabah_fedgraph.npz")
    with open(sumo_dir / "sumo_edge_mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)

    node_zone = bundle["node_zone"]
    edge_index = bundle["edge_index"]
    edge_length_m = bundle["edge_length_m"]
    num_zones = int(cfg["rsu_partitioning"]["num_zones"])

    # Group valid SUMO edges by origin node zone (prefer edges >= 40m for clean vehicle insertion)
    zone_edges: dict[int, list[str]] = {z: [] for z in range(num_zones)}
    zone_weights_len: dict[int, list[float]] = {z: [] for z in range(num_zones)}

    for eid, g_idx in mapping["edge_id_to_graph_idx"].items():
        u_idx = int(edge_index[0, g_idx])
        z = int(node_zone[u_idx])
        length = float(edge_length_m[g_idx])
        if length >= 35.0:
            zone_edges[z].append(eid)
            zone_weights_len[z].append(min(length, 300.0))

    zone_edge_probs = {
        z: np.array(zone_weights_len[z], dtype=np.float64) / sum(zone_weights_len[z])
        for z in range(num_zones)
    }

    rng = np.random.default_rng(args.seed)
    trips_root = ET.Element("trips")

    # Vehicle types with HBEFA3 emissions
    ET.SubElement(
        trips_root,
        "vType",
        id="iov_car",
        vClass="passenger",
        accel="2.6",
        decel="4.5",
        sigma="0.5",
        length="4.5",
        maxSpeed="25.0",
        emissionClass="HBEFA3/PC_G_EU4",
        color="0.1,0.6,0.9",
    )
    ET.SubElement(
        trips_root,
        "vType",
        id="legacy_car",
        vClass="passenger",
        accel="2.4",
        decel="4.5",
        sigma="0.6",
        length="4.5",
        maxSpeed="24.0",
        emissionClass="HBEFA3/PC_G_EU4",
        color="0.7,0.7,0.7",
    )
    ET.SubElement(
        trips_root,
        "vType",
        id="transit_bus",
        vClass="bus",
        accel="1.5",
        decel="3.5",
        sigma="0.5",
        length="10.5",
        maxSpeed="19.5",
        emissionClass="HBEFA3/Bus",
        color="0.9,0.5,0.1",
    )

    vtypes = ["iov_car", "legacy_car", "transit_bus"]
    vtype_probs = [0.50, 0.42, 0.08]

    trips_list: list[tuple[float, str, str, str, str]] = []
    veh_counter = 0

    for hour in range(args.hours):
        base_vph = hourly_profile[hour % 24] * args.scale
        n_trips = int(round(base_vph))
        p_orig, p_dest = zone_od_weights(hour % 24, num_zones)

        departs = np.sort(rng.uniform(hour * 3600.0, (hour + 1) * 3600.0 - 1.0, size=n_trips))
        o_zones = rng.choice(num_zones, size=n_trips, p=p_orig)
        d_zones = rng.choice(num_zones, size=n_trips, p=p_dest)
        chosen_types = rng.choice(vtypes, size=n_trips, p=vtype_probs)

        for i in range(n_trips):
            oz = int(o_zones[i])
            dz = int(d_zones[i])
            o_edge = str(rng.choice(zone_edges[oz], p=zone_edge_probs[oz]))
            d_edge = str(rng.choice(zone_edges[dz], p=zone_edge_probs[dz]))
            if o_edge == d_edge:
                d_edge = str(rng.choice(zone_edges[(dz + 1) % num_zones]))

            trips_list.append(
                (float(departs[i]), f"veh_{veh_counter}", str(chosen_types[i]), o_edge, d_edge)
            )
            veh_counter += 1

    trips_list.sort(key=lambda t: t[0])
    for dep, vid, vtype, o_edge, d_edge in trips_list:
        ET.SubElement(
            trips_root,
            "trip",
            id=vid,
            type=vtype,
            depart=f"{dep:.2f}",
            departLane="best",
            departSpeed="max",
            **{"from": o_edge, "to": d_edge},
        )

    trips_path = sumo_dir / "irbid_qasabah.trips.xml"
    rou_path = sumo_dir / "irbid_qasabah.rou.xml"
    ET.ElementTree(trips_root).write(trips_path, encoding="utf-8", xml_declaration=True)
    print(f"[1/2] Generated {len(trips_list)} trips over {args.hours}h (scale={args.scale}) -> {trips_path}")

    duarouter_bin = get_sumo_binary("duarouter")
    cmd = [
        duarouter_bin,
        "--net-file", str(sumo_dir / "irbid_qasabah.net.xml"),
        "--route-files", str(trips_path),
        "--output-file", str(rou_path),
        "--ignore-errors", "true",
        "--repair", "true",
        "--no-warnings", "true",
        "--no-step-log", "true",
    ]
    subprocess.run(cmd, check=True)
    print(f"[2/2] Compiled validated SUMO routes -> {rou_path}")


if __name__ == "__main__":
    main()

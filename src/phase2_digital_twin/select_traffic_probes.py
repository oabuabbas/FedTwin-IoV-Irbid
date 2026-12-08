"""Select 18 strategic traffic probe corridors (3 per RSU zone) across Irbid Al-Qasabah."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import geopandas as gpd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config, normalize_highway_class


TIER_PRIORITY = {
    "trunk": 0,
    "trunk_link": 1,
    "primary": 2,
    "primary_link": 3,
    "secondary": 4,
    "secondary_link": 5,
    "tertiary": 6,
    "tertiary_link": 7,
}


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 points in meters."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def main() -> None:
    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]

    edges_path = processed_dir / "irbid_arterial_edges_zones.geojson"
    meta_path = processed_dir / "irbid_qasabah_metadata.json"
    npz_path = processed_dir / "irbid_qasabah_fedgraph.npz"

    gdf_edges = gpd.read_file(edges_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    bundle = np.load(npz_path)

    # Build lookup from (u_osmid, v_osmid) -> edge_idx in irbid_qasabah_fedgraph.npz
    node_osmid = bundle["node_osmid"]
    edge_index = bundle["edge_index"]
    uv_to_eidx: dict[tuple[int, int], int] = {}
    for e_idx in range(edge_index.shape[1]):
        u_osm = int(node_osmid[edge_index[0, e_idx]])
        v_osm = int(node_osmid[edge_index[1, e_idx]])
        uv_to_eidx.setdefault((u_osm, v_osm), e_idx)

    zone_names = {int(z["zone_id"]): z["zone_name"] for z in metadata["zones"]}

    probes: list[dict[str, Any]] = []
    probe_counter = 1

    for z_id in sorted(zone_names.keys()):
        z_edges = gdf_edges[
            (~gdf_edges["is_cross_zone"]) & (gdf_edges["zone_id"] == z_id)
        ].copy()

        # Score candidates: prefer named roads, higher road tier, longer segments (>= 80m)
        candidates: list[tuple[tuple[int, int, float], dict[str, Any]]] = []
        for _, row in z_edges.iterrows():
            u_osm, v_osm = int(row["u"]), int(row["v"])
            e_idx = uv_to_eidx.get((u_osm, v_osm))
            if e_idx is None:
                continue

            length_m = float(row.get("length", 0.0))
            if length_m < 60.0 or row.geometry is None:
                continue

            raw_name = row.get("name")
            has_name = bool(raw_name and str(raw_name).strip() not in {"None", "nan", ""})
            hw = normalize_highway_class(row.get("highway")).split(",")[0].strip()
            tier_rank = TIER_PRIORITY.get(hw, 9)

            midpoint = row.geometry.interpolate(0.5, normalized=True)
            lat, lon = float(midpoint.y), float(midpoint.x)
            geom = row.geometry
            if geom.geom_type == "MultiLineString":
                pts = list(geom.geoms[0].coords)
                pts_end = list(geom.geoms[-1].coords)
                u_lon, u_lat = float(pts[0][0]), float(pts[0][1])
                v_lon, v_lat = float(pts_end[-1][0]), float(pts_end[-1][1])
            else:
                pts = list(geom.coords)
                u_lon, u_lat = float(pts[0][0]), float(pts[0][1])
                v_lon, v_lat = float(pts[-1][0]), float(pts[-1][1])
            score = (
                0 if has_name else 1,
                tier_rank,
                -min(length_m, 450.0),
            )
            candidates.append(
                (
                    score,
                    {
                        "zone_id": z_id,
                        "zone_name": zone_names[z_id],
                        "road_name": str(raw_name).strip() if has_name else f"Arterial-{e_idx}",
                        "highway": hw,
                        "graph_edge_idx": int(e_idx),
                        "u_osmid": u_osm,
                        "v_osmid": v_osm,
                        "lat": round(lat, 6),
                        "lon": round(lon, 6),
                        "u_lat": round(u_lat, 6),
                        "u_lon": round(u_lon, 6),
                        "v_lat": round(v_lat, 6),
                        "v_lon": round(v_lon, 6),
                        "freeflow_speed_kph": round(float(row.get("speed_kph", 40.0)), 2),
                        "length_m": round(length_m, 2),
                    },
                )
            )

        candidates.sort(key=lambda item: item[0])
        selected_zone: list[dict[str, Any]] = []
        used_names: set[str] = set()

        # Pass 1: enforce >= 450m spacing and distinct road names
        for _, cand in candidates:
            if len(selected_zone) >= 3:
                break
            if cand["road_name"] in used_names:
                continue
            if any(
                haversine_m(cand["lat"], cand["lon"], p["lat"], p["lon"]) < 450.0
                for p in selected_zone
            ):
                continue
            selected_zone.append(cand)
            used_names.add(cand["road_name"])

        # Pass 2: relax name constraint if zone lacked 3 distinct named roads >= 450m apart
        if len(selected_zone) < 3:
            for _, cand in candidates:
                if len(selected_zone) >= 3:
                    break
                if any(p["graph_edge_idx"] == cand["graph_edge_idx"] for p in selected_zone):
                    continue
                if any(
                    haversine_m(cand["lat"], cand["lon"], p["lat"], p["lon"]) < 350.0
                    for p in selected_zone
                ):
                    continue
                selected_zone.append(cand)

        for item in selected_zone:
            probes.append({"probe_id": f"P{probe_counter:02d}", **item})
            probe_counter += 1

    out_path = PROJECT_ROOT / "configs" / "traffic_probes.json"
    payload = {
        "project_name": cfg["project_name"],
        "num_probes": len(probes),
        "probes": probes,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"Selected {len(probes)} strategic traffic probes -> {out_path}")
    for p in probes:
        print(
            f"  {p['probe_id']} | {p['zone_name']} | {p['highway']} | "
            f"{p['road_name']} | edge={p['graph_edge_idx']} | ({p['lat']}, {p['lon']})"
        )


if __name__ == "__main__":
    main()

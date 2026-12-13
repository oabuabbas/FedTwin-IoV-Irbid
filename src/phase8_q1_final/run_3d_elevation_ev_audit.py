"""Phase 8 Upgrade 3: Real 3D SRTM DEM Terrain Elevation & Physics-Based EV Regenerative Eco-Routing Audit."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import urllib.request

import networkx as nx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config
from src.system.fedtwin_engine import FedTwinEngine


EV_MASS_KG = 1650.0
GRAVITY = 9.81
ROLLING_CR = 0.012
AIR_RHO = 1.16
AERO_CDA = 0.65
ETA_DRIVE = 0.88
ETA_REGEN = 0.60
AUX_POWER_W = 1200.0


def fetch_or_load_srtm_elevations(node_latlon: np.ndarray, cache_path: Path) -> np.ndarray:
    """Fetch true SRTM terrain elevation (m ASL) for all 2,480 Irbid nodes via Open-Meteo API."""
    if cache_path.exists():
        arr = np.load(cache_path).astype(np.float32)
        if len(arr) == len(node_latlon) and np.isfinite(arr).all():
            print(f"[CACHE] Loaded SRTM elevations from {cache_path} ({len(arr)} nodes).", flush=True)
            return arr

    n_nodes = len(node_latlon)
    elevs = np.zeros(n_nodes, dtype=np.float32)
    chunk_size = 100
    print(f"[SRTM API] Fetching real elevations for {n_nodes} Al-Qasabah nodes (paced 1.1s/req)...", flush=True)

    for start in range(0, n_nodes, chunk_size):
        end = min(start + chunk_size, n_nodes)
        lats = ",".join(f"{float(lat):.6f}" for lat in node_latlon[start:end, 0])
        lons = ",".join(f"{float(lon):.6f}" for lon in node_latlon[start:end, 1])
        url = f"https://api.open-meteo.com/v1/elevation?latitude={lats}&longitude={lons}"
        ok = False
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "FedTwin-IoV-Research/1.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                vals = payload["elevation"]
                if len(vals) != (end - start):
                    raise ValueError(f"Expected {end - start} elevations, got {len(vals)}")
                elevs[start:end] = np.array(vals, dtype=np.float32)
                ok = True
                break
            except Exception as exc:
                wait_s = 5.0 * (attempt + 1)
                print(f"  [WARN] Chunk {start}:{end} attempt {attempt+1} failed ({exc}); backing off {wait_s:.0f}s...", flush=True)
                time.sleep(wait_s)
        if not ok:
            raise RuntimeError(f"Open-Meteo Elevation API failed cleanly on chunk {start}:{end}")
        time.sleep(1.1)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, elevs)
    print(f"[SAVED] {cache_path} | min={elevs.min():.1f}m, max={elevs.max():.1f}m", flush=True)
    return elevs


def ev_edge_energy_wh(
    length_m: float,
    speed_kph: float,
    grade_sin: float,
) -> tuple[float, float, float]:
    """Compute net electrical energy (Wh), drive traction draw (Wh), and regen recovered (Wh)."""
    v_ms = max(float(speed_kph) / 3.6, 1.4)
    tt_s = float(length_m) / v_ms
    sin_t = max(-0.18, min(0.18, float(grade_sin)))
    cos_t = math.sqrt(max(1.0 - sin_t * sin_t, 0.0))

    f_resist = (
        EV_MASS_KG * GRAVITY * ROLLING_CR * cos_t
        + 0.5 * AIR_RHO * AERO_CDA * (v_ms ** 2)
        + EV_MASS_KG * GRAVITY * sin_t
    )
    mech_wh = (f_resist * float(length_m)) / 3600.0
    if mech_wh >= 0.0:
        traction_wh = mech_wh / ETA_DRIVE
        regen_wh = 0.0
    else:
        traction_wh = 0.0
        regen_wh = ETA_REGEN * abs(mech_wh)

    aux_wh = (AUX_POWER_W * tt_s) / 3600.0
    net_wh = traction_wh + aux_wh - regen_wh
    return net_wh, traction_wh + aux_wh, regen_wh


def eval_path_physics(
    g: nx.DiGraph,
    path: list[int],
    true_edge_spd: np.ndarray,
    edge_length_m: np.ndarray,
    edge_sin_theta: np.ndarray,
) -> dict[str, float]:
    """Evaluate exact 3D ground-truth EV energy and duration along an OD node path."""
    net_tot = 0.0
    trac_tot = 0.0
    reg_tot = 0.0
    dur_tot = 0.0
    len_tot = 0.0
    for u, v in zip(path[:-1], path[1:]):
        e_idx = g[u][v]["e_idx"]
        L = float(edge_length_m[e_idx])
        spd = max(float(true_edge_spd[e_idx]), 5.0)
        n_wh, t_wh, r_wh = ev_edge_energy_wh(L, spd, float(edge_sin_theta[e_idx]))
        net_tot += n_wh
        trac_tot += t_wh
        reg_tot += r_wh
        dur_tot += L / (spd / 3.6)
        len_tot += L
    return {
        "net_wh": net_tot,
        "traction_wh": trac_tot,
        "regen_wh": reg_tot,
        "duration_s": dur_tot,
        "length_m": len_tot,
    }


def main() -> None:
    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    fed = np.load(processed_dir / "irbid_qasabah_fedgraph.npz")
    cloud = np.load(processed_dir / "irbid_qasabah_cloud_4d.npz")
    d4_edges = np.load(processed_dir / "irbid_day4_test_edges.npz")

    node_latlon = fed["node_latlon"]
    node_zone = fed["node_zone"]
    edge_index = fed["edge_index"]
    edge_length_m = np.maximum(fed["edge_length_m"].astype(np.float32), 1.0)
    base_speed_kph = np.maximum(cloud["calibrated_edge_speed_kph"].astype(np.float32), 5.0)

    elevs = fetch_or_load_srtm_elevations(
        node_latlon, processed_dir / "irbid_node_elevations_srtm.npy"
    )
    src, dst = edge_index[0], edge_index[1]
    dz = elevs[dst] - elevs[src]
    raw_grade_pct = 100.0 * dz / edge_length_m
    clamped_grade_pct = np.clip(raw_grade_pct, -18.0, 18.0)
    edge_sin_theta = (clamped_grade_pct / 100.0).astype(np.float32)

    zone_names = [
        "RSU-0 (Yarmouk)",
        "RSU-1 (Al-Bariha)",
        "RSU-2 (East)",
        "RSU-3 (South-East)",
        "RSU-4 (Downtown)",
        "RSU-5 (North-East)",
    ]
    zone_terrain = []
    for z in range(6):
        z_nodes = node_zone == z
        z_edges = (node_zone[src] == z) | (node_zone[dst] == z)
        z_el = elevs[z_nodes]
        z_gr = np.abs(clamped_grade_pct[z_edges])
        zone_terrain.append({
            "zone": z,
            "name": zone_names[z],
            "elev_min_m": round(float(z_el.min()), 1),
            "elev_max_m": round(float(z_el.max()), 1),
            "elev_mean_m": round(float(z_el.mean()), 1),
            "elev_std_m": round(float(z_el.std()), 1),
            "pct_steep_gt3pct": round(100.0 * float((z_gr > 3.0).mean()), 2),
        })

    # Predict next 20 min at Day-4 afternoon peak (14:00 = cloud index 1032, Day-4 index 168)
    engine = FedTwinEngine()
    t_idx = 1032
    pred_kph, inf_ms = engine.predict_next_20min(
        cloud["node_features"][t_idx - 12 : t_idx],
        cloud["iov_observation_masks"][1, t_idx - 12 : t_idx],
        cloud["timestamps_min"][t_idx - 12 : t_idx],
    )
    pred_h15 = pred_kph[:, 2]
    pred_edge_spd = np.maximum(0.5 * (pred_h15[src] + pred_h15[dst]), 5.0)
    # True Day-4 average speed across forecast horizon [14:00..14:20)
    d4_step = t_idx - 864
    true_edge_spd = np.maximum(d4_edges["edge_features"][d4_step : d4_step + 4, :, 0].mean(axis=0), 5.0)

    g = nx.DiGraph()
    for i in range(len(node_latlon)):
        g.add_node(i)
    for e_i in range(edge_index.shape[1]):
        u, v = int(src[e_i]), int(dst[e_i])
        L = float(edge_length_m[e_i])
        tt0 = L / (float(base_speed_kph[e_i]) / 3.6)
        spd_p = float(pred_edge_spd[e_i])
        tt_p = L / (spd_p / 3.6)
        w_flat, _, _ = ev_edge_energy_wh(L, spd_p, 0.0)
        w_3d, _, _ = ev_edge_energy_wh(L, spd_p, float(edge_sin_theta[e_i]))
        g.add_edge(
            u,
            v,
            e_idx=e_i,
            w_static=tt0,
            w_flat_eco=max(w_flat + 0.35 * tt_p, 0.1),
            w_3d_eco=max(w_3d + 0.35 * tt_p, 0.1),
        )

    largest_scc = max(nx.strongly_connected_components(g), key=len)
    g = g.subgraph(largest_scc).copy()
    valid_nodes = sorted(largest_scc)

    rng = np.random.default_rng(42)
    od_pairs: list[tuple[int, int]] = []
    attempts = 0
    while len(od_pairs) < 300 and attempts < 3000:
        attempts += 1
        u = int(rng.choice(valid_nodes))
        v = int(rng.choice(valid_nodes))
        if u == v:
            continue
        p0 = nx.shortest_path(g, u, v, weight="w_static")
        len0 = sum(float(edge_length_m[g[a][b]["e_idx"]]) for a, b in zip(p0[:-1], p0[1:]))
        if len0 >= 2000.0:
            od_pairs.append((u, v))

    policies = ["Static_ShortestTime", "FedTwin_Flat_Eco", "FedTwin_3D_EV_Eco"]
    weight_keys = {
        "Static_ShortestTime": "w_static",
        "FedTwin_Flat_Eco": "w_flat_eco",
        "FedTwin_3D_EV_Eco": "w_3d_eco",
    }
    agg: dict[str, list[dict[str, float]]] = {p: [] for p in policies}

    for u, v in od_pairs:
        for pol in policies:
            path = nx.shortest_path(g, u, v, weight=weight_keys[pol])
            agg[pol].append(eval_path_physics(g, path, true_edge_spd, edge_length_m, edge_sin_theta))

    policy_summary: dict[str, Any] = {}
    for pol in policies:
        rows = agg[pol]
        mean_net = float(np.mean([r["net_wh"] for r in rows]))
        mean_trac = float(np.mean([r["traction_wh"] for r in rows]))
        mean_reg = float(np.mean([r["regen_wh"] for r in rows]))
        mean_dur = float(np.mean([r["duration_s"] for r in rows]))
        mean_len = float(np.mean([r["length_m"] for r in rows]))
        policy_summary[pol] = {
            "num_trips": len(rows),
            "mean_net_wh": round(mean_net, 2),
            "mean_traction_wh": round(mean_trac, 2),
            "mean_regen_wh": round(mean_reg, 2),
            "regen_recovery_pct": round(100.0 * mean_reg / max(mean_trac, 1e-6), 2),
            "mean_duration_s": round(mean_dur, 2),
            "mean_length_m": round(mean_len, 1),
            "wh_per_km": round(mean_net / max(mean_len / 1000.0, 1e-6), 2),
        }

    st_wh = policy_summary["Static_ShortestTime"]["mean_net_wh"]
    fl_wh = policy_summary["FedTwin_Flat_Eco"]["mean_net_wh"]
    ev_wh = policy_summary["FedTwin_3D_EV_Eco"]["mean_net_wh"]
    sav_vs_stat_pct = round(100.0 * (st_wh - ev_wh) / st_wh, 2)
    sav_vs_flat_pct = round(100.0 * (fl_wh - ev_wh) / fl_wh, 2)
    range_ext_pct = round(100.0 * ((st_wh / ev_wh) - 1.0), 2)

    # Annualized Jordan EV fleet impact across Irbid's 49,462 daily trips (scaled by daily trip energy saving)
    with open(processed_dir / "digital_twin_summary.json", "r", encoding="utf-8") as f:
        dt_sum = json.load(f)
    daily_veh = int(dt_sum.get("daily_vehicles_sumo", 49462))
    wh_saved_per_trip = st_wh - ev_wh
    # Scale OD sample trip length (mean_len) conservatively to typical urban trip length (~4.0 km vs OD mean)
    urban_scale = 4000.0 / max(policy_summary["Static_ShortestTime"]["mean_length_m"], 1.0)
    fleet_scenarios = []
    for ev_share in [0.10, 0.25, 0.50, 1.00]:
        mwh_yr = (daily_veh * ev_share * wh_saved_per_trip * urban_scale * 365.0) / 1e6
        tco2_yr = mwh_yr * 0.48  # Jordan electricity grid factor ~0.48 tCO2/MWh
        jod_yr = mwh_yr * 1000.0 * 0.12  # ~0.12 JOD/kWh
        fleet_scenarios.append({
            "ev_penetration_pct": int(round(ev_share * 100)),
            "annual_mwh_saved": round(mwh_yr, 2),
            "annual_grid_tco2_abated": round(tco2_yr, 2),
            "annual_electricity_jod_saved": round(jod_yr, 0),
        })

    payload = {
        "terrain_summary": {
            "source": "Open-Meteo Copernicus/SRTM DEM (2,480 arterial nodes)",
            "elev_min_m": round(float(elevs.min()), 1),
            "elev_max_m": round(float(elevs.max()), 1),
            "elev_span_m": round(float(elevs.max() - elevs.min()), 1),
            "elev_mean_m": round(float(elevs.mean()), 1),
            "pct_arterial_links_gt_3pct_grade": round(100.0 * float((np.abs(clamped_grade_pct) > 3.0).mean()), 2),
            "pct_arterial_links_gt_5pct_grade": round(100.0 * float((np.abs(clamped_grade_pct) > 5.0).mean()), 2),
            "max_abs_grade_pct": round(float(np.abs(clamped_grade_pct).max()), 2),
            "per_zone": zone_terrain,
        },
        "ev_physics_params": {
            "mass_kg": EV_MASS_KG,
            "Cr": ROLLING_CR,
            "CdA_m2": AERO_CDA,
            "eta_drive": ETA_DRIVE,
            "eta_regen": ETA_REGEN,
            "aux_power_w": AUX_POWER_W,
            "eval_window": "Day-4 14:00 peak (14:00-14:20 mean true edge speed)",
            "od_trips_evaluated": len(od_pairs),
            "engine_inference_ms": inf_ms,
        },
        "policies": policy_summary,
        "comparisons": {
            "3d_ev_saving_vs_static_pct": sav_vs_stat_pct,
            "3d_ev_saving_vs_static_wh": round(st_wh - ev_wh, 2),
            "3d_ev_saving_vs_flat_eco_pct": sav_vs_flat_pct,
            "3d_ev_saving_vs_flat_eco_wh": round(fl_wh - ev_wh, 2),
            "effective_ev_range_extension_pct": range_ext_pct,
        },
        "annualized_fleet_scenarios": fleet_scenarios,
    }

    out_path = PROJECT_ROOT / "outputs" / "results" / "phase8_3d_elevation_ev.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"\n[3D SRTM] Elevation {payload['terrain_summary']['elev_min_m']}–{payload['terrain_summary']['elev_max_m']} m ASL "
        f"(span {payload['terrain_summary']['elev_span_m']} m, >3% grade on {payload['terrain_summary']['pct_arterial_links_gt_3pct_grade']}% links)",
        flush=True,
    )
    for pol, s in policy_summary.items():
        print(
            f"  {pol:22s} | Net={s['mean_net_wh']:6.1f} Wh ({s['wh_per_km']:5.1f} Wh/km) | "
            f"Regen={s['mean_regen_wh']:5.1f} Wh ({s['regen_recovery_pct']:4.1f}%) | Dur={s['mean_duration_s']:5.1f} s",
            flush=True,
        )
    print(
        f"  [SAVING] 3D EV Eco saves {sav_vs_stat_pct}% vs Static & {sav_vs_flat_pct}% vs Flat Eco (+{range_ext_pct}% EV range)",
        flush=True,
    )
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()

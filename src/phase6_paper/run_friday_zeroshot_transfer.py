"""Zero-Shot Weekday -> Friday Weekend Transfer Test anchored on Real TomTom Friday Profiles."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config  # noqa: E402
from src.phase2_digital_twin.sumo_utils import get_sumo_binary  # noqa: E402
from src.phase3_federated.build_multiday_dataset import simulate_one_day  # noqa: E402
from src.phase3_federated.train_fedtwin_benchmark import (  # noqa: E402
    build_boundary_routing_tables,
    compute_regression_metrics,
    evaluate_zones_gpu,
    make_sliding_windows,
)
from src.phase5_q1_upgrades.train_q1_stress_suite import (  # noqa: E402
    instantiate_zone_models,
    stage_day5_for_eval,
)
from src.phase6_paper.run_q1_deep_diagnostics import (  # noqa: E402
    build_unitclipped_dp_boundary_cache,
    compute_jains_index,
)


def main() -> None:
    cfg = load_config()
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    sumo_dir = PROJECT_ROOT / "data" / "sumo"
    results_dir = PROJECT_ROOT / "outputs" / "results"

    fed = np.load(processed_dir / "irbid_qasabah_fedgraph.npz")
    with open(sumo_dir / "sumo_edge_mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)
    edge_id_to_idx = {str(k): int(v) for k, v in mapping["edge_id_to_graph_idx"].items()}
    base_speed_kph = (
        np.load(sumo_dir / "calibrated_edge_speeds.npy")
        if (sumo_dir / "calibrated_edge_speeds.npy").exists()
        else fed["edge_speed_kph"]
    )
    node_zone = fed["node_zone"]
    edge_index_np = fed["edge_index"]
    edge_length_m = fed["edge_length_m"]
    num_nodes = len(node_zone)
    num_edges = edge_index_np.shape[1]

    # 1. Run 24h Friday mesoscopic SUMO simulation (reduced weekend demand scale=0.54)
    friday_scale = 0.54
    friday_seed = 206
    print(f"=== [Friday Zero-Shot 1/3] Simulating 24h Weekend Friday SUMO (scale={friday_scale}) ===", flush=True)
    sumo_bin = get_sumo_binary("sumo")
    node_feats, edge_feats, iov_masks = simulate_one_day(
        sumo_dir=sumo_dir,
        sumo_bin=sumo_bin,
        edge_id_to_idx=edge_id_to_idx,
        edge_index=edge_index_np,
        edge_length_m=edge_length_m,
        base_speed_kph=base_speed_kph,
        num_nodes=num_nodes,
        num_edges=num_edges,
        scale=friday_scale,
        seed=friday_seed,
    )

    # 2. Validate Friday SUMO diurnal speed against real TomTom Orbis Friday CSV
    fri_csv = pd.read_csv(raw_dir / "tomtom_orbis_friday_profile.csv")
    fri_csv["hour"] = pd.to_datetime(fri_csv["timestamp_local"]).dt.hour
    tomtom_hourly = fri_csv.groupby("hour")["current_speed_kph"].mean().to_numpy()
    sumo_edge_spd = edge_feats[:, :, 0]  # (288, E)
    sumo_hourly = sumo_edge_spd.reshape(24, 12, num_edges).mean(axis=(1, 2))
    diurnal_mae = float(np.mean(np.abs(sumo_hourly - tomtom_hourly)))
    diurnal_mape = float(np.mean(np.abs(sumo_hourly - tomtom_hourly) / np.maximum(tomtom_hourly, 1.0)) * 100.0)
    diurnal_r = float(np.corrcoef(sumo_hourly, tomtom_hourly)[0, 1])
    print(
        f"  TomTom Friday mean={float(fri_csv['current_speed_kph'].mean()):.2f} km/h | "
        f"SUMO Friday mean={float(sumo_edge_spd.mean()):.2f} km/h | "
        f"24h Diurnal MAPE={diurnal_mape:.2f}% | MAE={diurnal_mae:.3f} km/h | r={diurnal_r:.4f}",
        flush=True,
    )

    # 3. Evaluate weekday-trained FedTwin-STGNN ZERO-SHOT on Friday (25% IoV)
    print("=== [Friday Zero-Shot 2/3] Evaluating Weekday-Trained FedTwin-STGNN Zero-Shot on Friday ===", flush=True)
    ckpt = torch.load(PROJECT_ROOT / "outputs" / "models" / "fedtwin_stgnn_irbid.pt", map_location="cpu", weights_only=False)
    num_zones = int(ckpt["num_zones"])
    routing_tables = build_boundary_routing_tables(node_zone, edge_index_np, num_zones)
    device = torch.device("cpu")
    ts_min = np.arange(node_feats.shape[0], dtype=np.int64) * 5

    staged_fri = stage_day5_for_eval(
        day5_feats=node_feats,
        day5_mask=iov_masks[1],  # 25% IoV
        day5_ts=ts_min,
        node_zone=node_zone,
        norm_stats=ckpt["norm_stats"],
        routing_tables=routing_tables,
        device=device,
    )
    zone_models = instantiate_zone_models(ckpt["zone_state_dicts"], use_boundary=True, device=device)
    bnd_clean = build_unitclipped_dp_boundary_cache(
        "x_te", staged_fri, zone_models, routing_tables, 8, device, dp_sigma=0.0, apply_unit_clip=True
    )
    m_fri, preds_fri, _ = evaluate_zones_gpu("x_te", "y_te", staged_fri, zone_models, routing_tables, device, bnd_cache=bnd_clean)
    y_fri = staged_fri["y_te_full"]

    # Causal Persistence baseline on Friday 25% IoV
    priors = np.array(ckpt["norm_stats"]["zone_priors"], dtype=np.float32)
    filled_raw = np.zeros((288, num_nodes), dtype=np.float32)
    cur = priors[node_zone, 0].copy()
    mask_25 = iov_masks[1]
    for t in range(288):
        m = mask_25[t]
        cur[m] = node_feats[t, m, 0]
        filled_raw[t] = cur
    pers_preds = torch.from_numpy(filled_raw[11 : 288 - 4]).unsqueeze(-1).expand(-1, -1, 4)
    m_pers = compute_regression_metrics(pers_preds, y_fri)

    # Per-horizon and per-RSU Friday breakdown
    per_horizon = []
    for h_idx, mins in enumerate([5, 10, 15, 20]):
        hm = compute_regression_metrics(preds_fri[:, :, h_idx : h_idx + 1], y_fri[:, :, h_idx : h_idx + 1])
        per_horizon.append({"horizon_min": mins, "MAE": hm["MAE"], "RMSE": hm["RMSE"], "MAPE_pct": hm["MAPE_pct"]})

    zone_rows = []
    inv_maes = []
    for z in range(num_zones):
        gn = routing_tables["subgraphs"][z]["global_nodes"]
        zm = compute_regression_metrics(preds_fri[:, gn, :], y_fri[:, gn, :])
        zone_rows.append({"zone": z, "num_nodes": int(len(gn)), "MAE": zm["MAE"], "RMSE": zm["RMSE"], "MAPE_pct": zm["MAPE_pct"]})
        inv_maes.append(1.0 / zm["MAE"])
    j_fri = round(compute_jains_index(inv_maes), 4)

    # Also test strong DP (sigma=0.78 => eps_10rd=0.993) zero-shot on Friday
    rng = np.random.default_rng(2027)
    bnd_dp = build_unitclipped_dp_boundary_cache(
        "x_te", staged_fri, zone_models, routing_tables, 8, device, dp_sigma=0.78, apply_unit_clip=True, rng=rng
    )
    m_fri_dp, _, _ = evaluate_zones_gpu("x_te", "y_te", staged_fri, zone_models, routing_tables, device, bnd_cache=bnd_dp)

    print(
        f"  Friday Zero-Shot FedTwin MAE={m_fri['MAE']:.3f} km/h (RMSE={m_fri['RMSE']:.3f}, MAPE={m_fri['MAPE_pct']:.2f}%) | "
        f"Persistence MAE={m_pers['MAE']:.3f} | Strong-DP (eps=0.993) MAE={m_fri_dp['MAE']:.3f} | Jain={j_fri}",
        flush=True,
    )

    payload: dict[str, Any] = {
        "friday_calibration": {
            "sumo_scale": friday_scale,
            "tomtom_friday_mean_kph": round(float(fri_csv["current_speed_kph"].mean()), 2),
            "sumo_friday_mean_kph": round(float(sumo_edge_spd.mean()), 2),
            "diurnal_24h_MAE_kph": round(diurnal_mae, 3),
            "diurnal_24h_MAPE_pct": round(diurnal_mape, 2),
            "diurnal_24h_pearson_r": round(diurnal_r, 4),
        },
        "zero_shot_evaluation_25pct_iov": {
            "num_windows": int(y_fri.shape[0]),
            "persistence_baseline": {"MAE": m_pers["MAE"], "RMSE": m_pers["RMSE"], "MAPE_pct": m_pers["MAPE_pct"]},
            "fedtwin_zero_shot_clean": {"MAE": m_fri["MAE"], "RMSE": m_fri["RMSE"], "MAPE_pct": m_fri["MAPE_pct"]},
            "fedtwin_zero_shot_strong_dp_sigma078": {"MAE": m_fri_dp["MAE"], "RMSE": m_fri_dp["RMSE"], "MAPE_pct": m_fri_dp["MAPE_pct"]},
            "improvement_vs_persistence_pct": round(100.0 * (m_pers["MAE"] - m_fri["MAE"]) / m_pers["MAE"], 2),
            "jains_fairness_inv_mae": j_fri,
            "per_horizon": per_horizon,
            "per_zone": zone_rows,
        },
    }
    out_path = results_dir / "phase6_friday_zeroshot.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()

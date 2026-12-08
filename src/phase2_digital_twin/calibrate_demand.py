"""Validate and calibrate SUMO probe-edge speeds against real API samples or empirical diurnal priors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config


# Literature-anchored hourly speed ratio (v / v_freeflow) prior for mid-sized Jordanian/MENA arterials
EMPIRICAL_HOURLY_CONGESTION_PRIOR = np.array(
    [
        0.98, 0.99, 0.99, 0.99, 0.98, 0.96,  # 00-05
        0.88, 0.72, 0.64, 0.74, 0.80, 0.78,  # 06-11
        0.74, 0.67, 0.63, 0.70, 0.75, 0.69,  # 12-17
        0.66, 0.72, 0.79, 0.86, 0.91, 0.95,  # 18-23
    ],
    dtype=np.float32,
)


def compute_error_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and MAPE (%)."""
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1.0)) * 100.0)
    return {"mae_kph": round(mae, 3), "rmse_kph": round(rmse, 3), "mape_pct": round(mape, 2)}


def evaluate_against_prior(
    edge_features: np.ndarray,
    probes: list[dict[str, Any]],
    bin_sec: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Compare SUMO probe-corridor hourly speeds against the empirical diurnal speed-ratio prior."""
    steps_per_hour = 3600 // bin_sec
    num_hours = edge_features.shape[0] // steps_per_hour

    probe_idx = np.array([int(p["graph_edge_idx"]) for p in probes], dtype=np.int64)
    probe_ff = np.array([float(p["freeflow_speed_kph"]) for p in probes], dtype=np.float32)

    sumo_hourly = np.zeros((num_hours, len(probes)), dtype=np.float32)
    prior_hourly = np.zeros((num_hours, len(probes)), dtype=np.float32)

    for h in range(num_hours):
        s_slice = edge_features[h * steps_per_hour : (h + 1) * steps_per_hour, probe_idx, 0]
        sumo_hourly[h] = s_slice.mean(axis=0)
        prior_hourly[h] = probe_ff * EMPIRICAL_HOURLY_CONGESTION_PRIOR[h % 24]

    metrics = compute_error_metrics(prior_hourly.ravel(), sumo_hourly.ravel())
    report = {
        "mode": "prior",
        "calibration_status": "empirical_prior_pending_api",
        "note": (
            "Evaluated against literature-anchored urban arterial diurnal speed-ratio prior. "
            "Collect real TomTom/HERE API samples and re-run with --real-csv to complete empirical anchoring."
        ),
        "num_probes_evaluated": len(probes),
        "metrics": metrics,
        "mean_sumo_probe_speed_kph": round(float(sumo_hourly.mean()), 2),
        "mean_target_probe_speed_kph": round(float(prior_hourly.mean()), 2),
    }
    return report, prior_hourly.mean(axis=1), sumo_hourly.mean(axis=1)


def evaluate_against_real_csv(
    real_csv: Path,
    edge_features: np.ndarray,
    probes: list[dict[str, Any]],
    bin_sec: int,
    zone_names: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Compare SUMO probe-corridor speeds against collected TomTom/HERE CSV (probe-hour + 24h + zone)."""
    df = pd.read_csv(real_csv)
    if df.empty:
        raise ValueError(f"Real traffic CSV {real_csv} has zero rows.")

    df["dt_local"] = pd.to_datetime(df["timestamp_local"])
    df["hour"] = df["dt_local"].dt.hour

    steps_per_hour = 3600 // bin_sec
    y_true_list, y_pred_list = [], []
    sumo_rows = []

    grouped = df.groupby(["graph_edge_idx", "hour", "zone_id"])["current_speed_kph"].mean()
    for (e_idx, hour, z_id), obs_speed in grouped.items():
        h_slice = edge_features[int(hour) * steps_per_hour : (int(hour) + 1) * steps_per_hour, int(e_idx), 0]
        sim_speed = float(h_slice.mean())
        y_true_list.append(float(obs_speed))
        y_pred_list.append(sim_speed)
        sumo_rows.append({"graph_edge_idx": int(e_idx), "hour": int(hour), "zone_id": int(z_id), "tomtom": float(obs_speed), "sumo": sim_speed})

    y_true = np.array(y_true_list, dtype=np.float32)
    y_pred = np.array(y_pred_list, dtype=np.float32)
    metrics = compute_error_metrics(y_true, y_pred)

    cmp_df = pd.DataFrame(sumo_rows)
    h_df = cmp_df.groupby("hour")[["tomtom", "sumo"]].mean().reindex(range(24)).ffill().bfill()
    h_true = h_df["tomtom"].to_numpy(dtype=np.float32)
    h_pred = h_df["sumo"].to_numpy(dtype=np.float32)
    hourly_metrics = compute_error_metrics(h_true, h_pred)
    if float(np.std(h_true)) > 1e-6 and float(np.std(h_pred)) > 1e-6:
        pearson_r = float(np.corrcoef(h_true, h_pred)[0, 1])
    else:
        pearson_r = 0.0

    z_df = cmp_df.groupby("zone_id")[["tomtom", "sumo"]].mean()
    zone_comparison = []
    for z_id, row in z_df.iterrows():
        z_name = (zone_names or {}).get(int(z_id), f"Zone-{int(z_id)}")
        zone_comparison.append(
            {
                "zone_id": int(z_id),
                "zone_name": z_name,
                "tomtom_mean_kph": round(float(row["tomtom"]), 2),
                "sumo_mean_kph": round(float(row["sumo"]), 2),
            }
        )

    return {
        "mode": "real_api",
        "calibration_status": "calibrated_with_real_api",
        "real_csv": str(real_csv),
        "num_matched_edge_hours": len(y_true),
        "num_probes_defined": len(probes),
        "metrics": metrics,
        "hourly_metrics": {
            "hourly_mae_kph": hourly_metrics["mae_kph"],
            "hourly_rmse_kph": hourly_metrics["rmse_kph"],
            "hourly_mape_pct": hourly_metrics["mape_pct"],
            "pearson_r": round(pearson_r, 4),
        },
        "mean_sumo_probe_speed_kph": round(float(y_pred.mean()), 2),
        "mean_real_probe_speed_kph": round(float(y_true.mean()), 2),
        "hourly_tomtom_kph": [round(float(v), 2) for v in h_true],
        "hourly_sumo_kph": [round(float(v), 2) for v in h_pred],
        "zone_comparison": zone_comparison,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate SUMO demand against real API or empirical prior.")
    parser.add_argument("--mode", choices=["prior", "real"], default="prior")
    parser.add_argument(
        "--real-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "real_traffic_samples.csv",
    )
    parser.add_argument("--auto-tune", action="store_true", help="Adjust demand scale if MAPE > 12%.")
    parser.add_argument("--bin-sec", type=int, default=300)
    args = parser.parse_args()

    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    ts_path = processed_dir / "irbid_qasabah_traffic_timeseries.npz"
    probes_path = PROJECT_ROOT / "configs" / "traffic_probes.json"

    with open(probes_path, "r", encoding="utf-8") as f:
        probes = json.load(f)["probes"]
    with open(processed_dir / "irbid_qasabah_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    zone_names = {int(z["zone_id"]): z["zone_name"] for z in meta["zones"]}

    ts_bundle = np.load(ts_path)
    edge_features = ts_bundle["edge_features"]

    if args.mode == "real" or (args.real_csv.exists() and args.mode != "prior"):
        report = evaluate_against_real_csv(
            args.real_csv, edge_features, probes, args.bin_sec, zone_names=zone_names
        )
    else:
        report, target_h, sumo_h = evaluate_against_prior(edge_features, probes, args.bin_sec)
        if args.auto_tune and report["metrics"]["mape_pct"] > 12.0:
            ratio = float(sumo_h.mean() / max(target_h.mean(), 1.0))
            new_scale = round(float(np.clip(0.75 * (ratio ** 1.5), 0.35, 1.5)), 2)
            print(f"[AUTO-TUNE] MAPE={report['metrics']['mape_pct']}% > 12%; re-running SUMO with --sumo-scale {new_scale}...")
            subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "src/phase2_digital_twin/run_digital_twin.py"), "--sumo-scale", str(new_scale)],
                check=True,
            )
            ts_bundle = np.load(ts_path)
            report, _, _ = evaluate_against_prior(ts_bundle["edge_features"], probes, args.bin_sec)
            report["applied_scale_factor"] = new_scale

    out_path = processed_dir / "calibration_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(
        f"Calibration [{report['calibration_status']}] -> "
        f"MAE={report['metrics']['mae_kph']} km/h, "
        f"RMSE={report['metrics']['rmse_kph']} km/h, "
        f"MAPE={report['metrics']['mape_pct']}% | saved {out_path}"
    )
    if "hourly_metrics" in report:
        hm = report["hourly_metrics"]
        print(
            f"  24h Network Diurnal Fit -> MAE={hm['hourly_mae_kph']} km/h, "
            f"RMSE={hm['hourly_rmse_kph']} km/h, MAPE={hm['hourly_mape_pct']}%, r={hm['pearson_r']}"
        )


if __name__ == "__main__":
    main()

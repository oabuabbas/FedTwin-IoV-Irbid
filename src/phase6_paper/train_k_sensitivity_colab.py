"""Cloud GPU K in {4, 6, 8} RSU Partitioning Granularity Sensitivity Suite (3 Seeds @ 25% IoV)."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy import stats
import torch

_cands = [Path("/content")]
if "__file__" in globals():
    _p = Path(__file__).resolve()
    _cands.extend([
        _p.parents[1] / "phase3_federated",
        _p.parents[1] / "phase5_q1_upgrades",
        _p.parent,
    ])
for cand in _cands:
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from train_fedtwin_benchmark import (  # noqa: E402
    build_boundary_routing_tables,
    build_round_boundary_cache_gpu,
    compute_regression_metrics,
    evaluate_zones_gpu,
    locate_file,
    stage_split_on_device,
)
from train_q1_stress_suite import (  # noqa: E402
    instantiate_zone_models,
    stage_day5_for_eval,
    train_variant_q1,
)


def jains_index(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    denom = len(arr) * float(np.sum(arr ** 2))
    return float((np.sum(arr) ** 2) / denom) if denom > 0.0 else 0.0


def main() -> None:
    t_all0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[K-SENS ENV] PyTorch={torch.__version__} | Device={device}", flush=True)
    if device.type == "cuda":
        print(f"[K-SENS ENV] GPU={torch.cuda.get_device_name(0)}", flush=True)

    fed = np.load(locate_file("irbid_qasabah_fedgraph.npz"))
    cloud = np.load(locate_file("irbid_qasabah_cloud_4d.npz"))
    day5 = np.load(locate_file("irbid_day5_incident.npz"))
    kparts = np.load(locate_file("irbid_k_partitions.npz"))

    edge_index_np = fed["edge_index"]
    raw_feats = cloud["node_features"]
    iov_mask_25 = cloud["iov_observation_masks"][1]
    timestamps_min = cloud["timestamps_min"]
    aff_nodes = day5["affected_nodes"]

    seeds = [42, 123, 2026]
    specs = [
        (
            "FedTwin-STGNN (Proposed)",
            dict(
                mode="fedtwin",
                model_arch="fedtwin",
                use_graph=True,
                use_attention=True,
                use_boundary=True,
                use_spatial_weight=True,
                use_personalized_head=True,
                base_beta=0.40,
                fedprox_mu=0.001,
            ),
        ),
        (
            "Standard FedAvg-GNN",
            dict(
                mode="fedavg",
                model_arch="fedtwin",
                use_graph=True,
                use_attention=False,
                use_boundary=False,
                use_spatial_weight=False,
                use_personalized_head=False,
                base_beta=1.0,
                fedprox_mu=0.0,
            ),
        ),
    ]

    k_results: list[dict[str, Any]] = []
    for k in (4, 6, 8):
        print(f"\n=== [K-Sensitivity] Running K={k} RSU Zones (3 Seeds x 2 Models) ===", flush=True)
        node_zone_k = kparts[f"zone_k{k}"].astype(np.int64)
        routing_tables = build_boundary_routing_tables(node_zone_k, edge_index_np, k)
        staged_25 = stage_split_on_device(
            raw_feats, iov_mask_25, timestamps_min, node_zone_k, routing_tables, device
        )
        staged_d5 = stage_day5_for_eval(
            day5_feats=day5["node_features"],
            day5_mask=day5["iov_observation_masks"][1],
            day5_ts=day5["timestamps_min"],
            node_zone=node_zone_k,
            norm_stats=staged_25["norm_stats"],
            routing_tables=routing_tables,
            device=device,
        )
        w_s = max(0, int(day5["incident_step_start"]) - 12)
        w_e = min(staged_d5["y_te_full"].shape[0], int(day5["incident_step_end"]) - 12)
        y_d5_full = staged_d5["y_te_full"]

        runs_by_model: dict[str, list[dict[str, Any]]] = {n: [] for n, _ in specs}
        win_maes_by_model: dict[str, list[np.ndarray]] = {n: [] for n, _ in specs}
        seed42_states: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
        seed42_preds_d4: dict[str, torch.Tensor] = {}

        for sd in seeds:
            for m_name, kw in specs:
                res, preds_d4, states, win_mae = train_variant_q1(
                    name=m_name,
                    staged=staged_25,
                    routing_tables=routing_tables,
                    device=device,
                    rounds=12,
                    local_epochs=2,
                    batch_size=64,
                    seed=sd,
                    **kw,
                )
                runs_by_model[m_name].append(res)
                win_maes_by_model[m_name].append(win_mae)
                if sd == 42:
                    seed42_states[m_name] = states
                    seed42_preds_d4[m_name] = preds_d4.cpu()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        # Paired t-test (FedTwin vs FedAvg) across 3 seeds
        ft_win_avg = np.mean(np.stack(win_maes_by_model["FedTwin-STGNN (Proposed)"], axis=0), axis=0)
        fa_win_avg = np.mean(np.stack(win_maes_by_model["Standard FedAvg-GNN"], axis=0), axis=0)
        _, p_val = stats.ttest_rel(ft_win_avg, fa_win_avg)

        summary_models: dict[str, Any] = {}
        subgraphs = routing_tables["subgraphs"]
        y_d4_full = staged_25["y_te_full"]

        for m_name, use_bnd in [("FedTwin-STGNN (Proposed)", True), ("Standard FedAvg-GNN", False)]:
            rlist = runs_by_model[m_name]
            maes = [r["MAE"] for r in rlist]
            rmses = [r["RMSE"] for r in rlist]
            mapes = [r["MAPE_pct"] for r in rlist]
            times = [r["train_seconds"] for r in rlist]
            infs = [r["inference_ms_per_window"] for r in rlist]

            # Day 5 spillback corridor MAE on Seed 42
            z_models = instantiate_zone_models(seed42_states[m_name], use_boundary=use_bnd, device=device)
            bnd_d5 = (
                build_round_boundary_cache_gpu("x_te", staged_d5, z_models, routing_tables, 8, device)
                if use_bnd
                else None
            )
            _, preds_d5, _ = evaluate_zones_gpu("x_te", "y_te", staged_d5, z_models, routing_tables, device, bnd_cache=bnd_d5)
            d5_corr = compute_regression_metrics(preds_d5[w_s:w_e][:, aff_nodes, :], y_d5_full[w_s:w_e][:, aff_nodes, :])

            # Per-zone fairness on Day 4 Seed 42
            p4 = seed42_preds_d4[m_name]
            inv_zone_maes = []
            zone_maes = []
            for z in range(k):
                gn = subgraphs[z]["global_nodes"]
                zm = compute_regression_metrics(p4[:, gn, :], y_d4_full[:, gn, :])
                zone_maes.append(zm["MAE"])
                inv_zone_maes.append(1.0 / zm["MAE"])

            summary_models[m_name] = {
                "MAE_mean": round(float(np.mean(maes)), 4),
                "MAE_std": round(float(np.std(maes, ddof=1)), 4),
                "RMSE_mean": round(float(np.mean(rmses)), 4),
                "RMSE_std": round(float(np.std(rmses, ddof=1)), 4),
                "MAPE_mean": round(float(np.mean(mapes)), 3),
                "comm_mb": rlist[0]["comm_overhead_mb"],
                "train_seconds_mean": round(float(np.mean(times)), 2),
                "inference_ms_per_window_mean": round(float(np.mean(infs)), 3),
                "per_seed_MAE": maes,
                "day5_corridor_MAE": d5_corr["MAE"],
                "day5_corridor_MAPE_pct": d5_corr["MAPE_pct"],
                "jains_fairness_inv_mae": round(jains_index(inv_zone_maes), 4),
                "per_zone_MAE_seed42": zone_maes,
            }
            del z_models
            if device.type == "cuda":
                torch.cuda.empty_cache()

        k_entry = {
            "K": k,
            "num_cross_edges": int(routing_tables["num_cross_edges"]),
            "edge_cut_pct": round(100.0 * routing_tables["num_cross_edges"] / edge_index_np.shape[1], 2),
            "paired_ttest_p_fedtwin_vs_fedavg": float(f"{p_val:.3e}"),
            "models": summary_models,
        }
        k_results.append(k_entry)
        ft_s = summary_models["FedTwin-STGNN (Proposed)"]
        fa_s = summary_models["Standard FedAvg-GNN"]
        print(
            f"  [K={k} DONE] FedTwin MAE={ft_s['MAE_mean']:.4f}±{ft_s['MAE_std']:.4f} (Comm={ft_s['comm_mb']} MB, D5={ft_s['day5_corridor_MAE']:.3f}, Jain={ft_s['jains_fairness_inv_mae']:.4f}) | "
            f"FedAvg MAE={fa_s['MAE_mean']:.4f}±{fa_s['MAE_std']:.4f} | p={k_entry['paired_ttest_p_fedtwin_vs_fedavg']:.2e}",
            flush=True,
        )
        del staged_25, staged_d5, seed42_states, seed42_preds_d4
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "device": device.type,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "total_runtime_seconds": round(time.perf_counter() - t_all0, 2),
        "seeds": seeds,
        "k_sensitivity": k_results,
    }
    out_path = (
        Path("/content/phase6_k_sensitivity_results.json")
        if Path("/content").exists()
        else Path("outputs/results/phase6_k_sensitivity_results.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] {out_path} (Total time={payload['total_runtime_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()

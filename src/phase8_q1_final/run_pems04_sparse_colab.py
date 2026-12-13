"""Phase 8 Upgrade 2: External Sparse (25% IoV) Real-World Generalization on California PEMS04 (307 Sensors)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import time
import urllib.request
from typing import Any

import networkx as nx
import numpy as np
from scipy import stats
from sklearn.cluster import SpectralClustering
import torch

_cands = [Path("/content")]
if "__file__" in globals():
    _p = Path(__file__).resolve()
    _cands.extend([
        _p.parents[1] / "phase3_federated",
        _p.parents[1] / "phase5_q1_upgrades",
        _p.parents[1] / "phase7_journal",
        _p.parent,
    ])
for cand in _cands:
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from train_fedtwin_benchmark import (  # noqa: E402
    build_boundary_routing_tables,
    compute_regression_metrics,
    make_sliding_windows,
)
from train_q1_stress_suite import (  # noqa: E402
    train_centralized_with_windows,
    train_variant_q1,
)
from train_journal_baselines_colab import train_journal_model  # noqa: E402


PEMS04_NPZ_URL = "https://raw.githubusercontent.com/Davidham3/ASTGCN-2019-mxnet/master/data/PEMS04/pems04.npz"
PEMS04_CSV_URL = "https://raw.githubusercontent.com/Davidham3/ASTGCN-2019-mxnet/master/data/PEMS04/distance.csv"


def ensure_pems04_files(work_dir: Path) -> tuple[Path, Path]:
    npz_path = work_dir / "pems04.npz"
    csv_path = work_dir / "pems04_distance.csv"
    if not npz_path.exists():
        print(f"Downloading {PEMS04_NPZ_URL}...", flush=True)
        urllib.request.urlretrieve(PEMS04_NPZ_URL, npz_path)
    if not csv_path.exists():
        print(f"Downloading {PEMS04_CSV_URL}...", flush=True)
        urllib.request.urlretrieve(PEMS04_CSV_URL, csv_path)
    return npz_path, csv_path


def build_pems04_graph_and_zones(
    csv_path: Path,
    num_nodes: int = 307,
    num_zones: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Build connected PEMS04 graph (307 sensors) and partition into K=6 contiguous districts."""
    g_undir = nx.Graph()
    g_undir.add_nodes_from(range(num_nodes))
    edges_dir: list[tuple[int, int]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u, v = int(row["from"]), int(row["to"])
            if 0 <= u < num_nodes and 0 <= v < num_nodes and u != v:
                edges_dir.append((u, v))
                edges_dir.append((v, u))
                g_undir.add_edge(u, v)

    comps = sorted(nx.connected_components(g_undir), key=len, reverse=True)
    if len(comps) > 1:
        main_rep = min(comps[0])
        for comp in comps[1:]:
            rep = min(comp)
            g_undir.add_edge(main_rep, rep)
            edges_dir.append((main_rep, rep))
            edges_dir.append((rep, main_rep))

    edges_unique = sorted(set(edges_dir))
    edge_index = np.array(edges_unique, dtype=np.int64).T

    adj = nx.to_numpy_array(g_undir, nodelist=list(range(num_nodes)))
    sc = SpectralClustering(n_clusters=num_zones, affinity="precomputed", random_state=42, n_init=20)
    labels = sc.fit_predict(adj + np.eye(num_nodes))

    for z in range(num_zones):
        z_nodes = [i for i in range(num_nodes) if labels[i] == z]
        if not z_nodes:
            continue
        sub = g_undir.subgraph(z_nodes)
        c_list = sorted(nx.connected_components(sub), key=len, reverse=True)
        for comp in c_list[1:]:
            for nid in comp:
                labels[nid] = -1

    for _ in range(num_nodes * 2):
        unassigned = [i for i in range(num_nodes) if labels[i] == -1]
        if not unassigned:
            break
        for nid in unassigned:
            nbr_z = [int(labels[nb]) for nb in g_undir.neighbors(nid) if labels[nb] != -1]
            if nbr_z:
                vals, cnts = np.unique(nbr_z, return_counts=True)
                labels[nid] = int(vals[np.argmax(cnts)])

    for z in range(num_zones):
        z_nodes = [i for i in range(num_nodes) if labels[i] == z]
        assert len(z_nodes) > 0 and nx.is_connected(g_undir.subgraph(z_nodes)), f"Zone {z} disconnected!"

    return edge_index, labels.astype(np.int64)


def stage_pems04_sparse_split(
    raw_feats: np.ndarray,
    obs_mask: np.ndarray,
    node_zone: np.ndarray,
    routing_tables: dict[str, Any],
    device: torch.device,
    train_stride: int = 3,
) -> dict[str, Any]:
    """Chronological 60/20/20 split of PEMS04 under reproducible 25% sparse sensing."""
    t_len, n_nodes, _ = raw_feats.shape
    train_end = int(0.6 * t_len)
    val_end = int(0.8 * t_len)

    num_zones = int(node_zone.max()) + 1
    zone_priors = np.zeros((num_zones, 4), dtype=np.float32)
    for z in range(num_zones):
        zm = obs_mask[:train_end, node_zone == z]
        zf = raw_feats[:train_end, node_zone == z]
        zone_priors[z] = zf[zm].mean(axis=0) if zm.any() else zf.mean(axis=(0, 1))

    filled = np.zeros_like(raw_feats, dtype=np.float32)
    cur = zone_priors[node_zone].copy()
    for t in range(t_len):
        m = obs_mask[t]
        cur[m] = raw_feats[t, m]
        filled[t] = cur

    tr_vals = filled[:train_end]
    f_mean = tr_vals.mean(axis=(0, 1)).astype(np.float32)
    f_std = np.maximum(tr_vals.std(axis=(0, 1)).astype(np.float32), 1e-3)

    norm_traffic = (filled - f_mean.reshape(1, 1, 4)) / f_std.reshape(1, 1, 4)
    ts_min = np.arange(t_len, dtype=np.int64) * 5
    tod_rad = 2.0 * math.pi * ((ts_min % 1440).astype(np.float32) / 1440.0)
    sin_tod = np.broadcast_to(np.sin(tod_rad)[:, None, None], (t_len, n_nodes, 1))
    cos_tod = np.broadcast_to(np.cos(tod_rad)[:, None, None], (t_len, n_nodes, 1))
    mask_ch = obs_mask.astype(np.float32)[..., None]

    x_full = torch.from_numpy(np.concatenate([norm_traffic, mask_ch, sin_tod, cos_tod], axis=-1).astype(np.float32))
    y_speed = torch.from_numpy(raw_feats[:, :, 0].astype(np.float32))
    mask_t = torch.from_numpy(obs_mask)

    x_tr, y_tr, m_tr = make_sliding_windows(x_full, y_speed, mask_t, 0, train_end, 12, 4)
    x_tr, y_tr, m_tr = x_tr[::train_stride], y_tr[::train_stride], m_tr[::train_stride]
    x_va, y_va, _ = make_sliding_windows(x_full, y_speed, mask_t, train_end, val_end, 12, 4)
    x_te, y_te, _ = make_sliding_windows(x_full, y_speed, mask_t, val_end, t_len, 12, 4)

    y_mean, y_std = float(f_mean[0]), float(f_std[0])
    y_tr_norm = (y_tr - y_mean) / y_std

    subgraphs = routing_tables["subgraphs"]
    zones_gpu = {}
    for z in range(num_zones):
        g_cpu = subgraphs[z]["global_nodes"]
        zones_gpu[z] = {
            "g_cpu": g_cpu,
            "e_z": subgraphs[z]["local_edge_index"].to(device),
            "x_tr": x_tr[:, g_cpu].to(device),
            "y_tr_norm": y_tr_norm[:, g_cpu].to(device),
            "m_tr": m_tr[:, g_cpu].to(device),
            "x_va": x_va[:, g_cpu].to(device),
            "y_va": y_va[:, g_cpu].to(device),
            "x_te": x_te[:, g_cpu].to(device),
            "y_te": y_te[:, g_cpu].to(device),
        }

    return {
        "zones": zones_gpu,
        "num_train": int(x_tr.shape[0]),
        "num_val": int(x_va.shape[0]),
        "num_test": int(x_te.shape[0]),
        "x_tr_full": x_tr,
        "y_tr_full": y_tr,
        "m_tr_full": m_tr,
        "x_va_full": x_va,
        "y_va_full": y_va,
        "x_te_full": x_te,
        "y_te_full": y_te,
        "y_mean": y_mean,
        "y_std": y_std,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_dir = Path("/content") if Path("/content").exists() else Path("data/raw")
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f"[PEMS04 ENV] PyTorch={torch.__version__} | Device={device}", flush=True)

    npz_path, csv_path = ensure_pems04_files(work_dir)
    raw_pems = np.load(npz_path)["data"].astype(np.float32)  # (16992, 307, 3): [flow, occ, speed]
    t_len, n_nodes, _ = raw_pems.shape

    zeros = np.zeros((t_len, n_nodes, 1), dtype=np.float32)
    raw_feats = np.stack(
        [raw_pems[:, :, 2], raw_pems[:, :, 1] * 100.0, raw_pems[:, :, 0], zeros[:, :, 0]],
        axis=-1,
    )

    edge_index_np, node_zone = build_pems04_graph_and_zones(csv_path, num_nodes=n_nodes, num_zones=6)
    num_zones = 6
    routing_tables = build_boundary_routing_tables(node_zone, edge_index_np, num_zones)
    cross_cnt = int(routing_tables["num_cross_edges"])
    cut_pct = round(100.0 * cross_cnt / edge_index_np.shape[1], 2)

    rng_mask = np.random.default_rng(2026)
    obs_mask_25 = rng_mask.random((t_len, n_nodes)) < 0.25
    realized_pct = round(100.0 * float(obs_mask_25.mean()), 2)

    print(
        f"[PEMS04 GRAPH] Nodes={n_nodes}, DirEdges={edge_index_np.shape[1]}, Zones={num_zones}, "
        f"CrossEdges={cross_cnt} ({cut_pct}%), SparseObs={realized_pct}%, MeanSpeed={float(raw_feats[:,:,0].mean()):.2f} mph",
        flush=True,
    )

    staged = stage_pems04_sparse_split(raw_feats, obs_mask_25, node_zone, routing_tables, device, train_stride=3)
    print(f"[PEMS04 SPLIT] Train={staged['num_train']} | Val={staged['num_val']} | Test={staged['num_test']}", flush=True)

    seeds = [42, 123, 2026]
    model_specs = [
        ("FedGRU (No Graph)", dict(mode="fedavg", model_arch="fedtwin", use_graph=False, use_attention=False, use_boundary=False, use_spatial_weight=False, use_personalized_head=False, base_beta=1.0, fedprox_mu=0.0)),
        ("Standard FedAvg-GNN", dict(mode="fedavg", model_arch="fedtwin", use_graph=True, use_attention=False, use_boundary=False, use_spatial_weight=False, use_personalized_head=False, base_beta=1.0, fedprox_mu=0.0)),
        ("FedTCN-GNN (Dilated TCN)", dict(mode="fedavg", model_arch="fedtcn", use_graph=True, use_attention=True, use_boundary=False, use_spatial_weight=False, use_personalized_head=False, base_beta=1.0, fedprox_mu=0.0)),
        ("FedTwin w/o Boundary", dict(mode="fedtwin", model_arch="fedtwin", use_graph=True, use_attention=True, use_boundary=False, use_spatial_weight=True, use_personalized_head=True, base_beta=0.40, fedprox_mu=0.001)),
        ("FedTwin-STGNN (Proposed)", dict(mode="fedtwin", model_arch="fedtwin", use_graph=True, use_attention=True, use_boundary=True, use_spatial_weight=True, use_personalized_head=True, base_beta=0.40, fedprox_mu=0.001)),
    ]

    all_names = [
        "FedGRU (No Graph)",
        "Standard FedAvg-GNN",
        "FedTCN-GNN (Dilated TCN)",
        "FedST-Transformer",
        "Centralized ST-GNN",
        "FedTwin w/o Boundary",
        "FedTwin-STGNN (Proposed)",
    ]
    seed_runs: dict[str, list[dict[str, Any]]] = {n: [] for n in all_names}
    seed_win_maes: dict[str, list[np.ndarray]] = {n: [] for n in all_names}
    edge_index_t = torch.tensor(edge_index_np, dtype=torch.long)

    print("\n=== [PEMS04 Exp 1] 3-Seed Sparse (25% Sensing) Benchmark (mph) ===", flush=True)
    for sd in seeds:
        print(f"  -- Seed {sd} --", flush=True)
        for m_name, kw in model_specs:
            res, _, _, w_mae = train_variant_q1(
                name=m_name,
                staged=staged,
                routing_tables=routing_tables,
                device=device,
                rounds=10,
                local_epochs=2,
                batch_size=128,
                seed=sd,
                **kw,
            )
            seed_runs[m_name].append(res)
            seed_win_maes[m_name].append(w_mae)
            print(f"     {m_name:25s} | MAE={res['MAE']:.4f} | RMSE={res['RMSE']:.4f}", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()

        res_tr, _, w_mae_tr = train_journal_model(
            name="FedST-Transformer",
            model_arch="fedtransformer",
            boundary_dim=0,
            staged=staged,
            routing_tables=routing_tables,
            device=device,
            rounds=10,
            local_epochs=2,
            batch_size=128,
            lr=5e-3,
            seed=sd,
        )
        seed_runs["FedST-Transformer"].append(res_tr)
        seed_win_maes["FedST-Transformer"].append(w_mae_tr)
        print(f"     {'FedST-Transformer':25s} | MAE={res_tr['MAE']:.4f} | RMSE={res_tr['RMSE']:.4f}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        res_c, w_mae_c = train_centralized_with_windows(
            edge_index_t, staged, device, epochs=12, batch_size=128, seed=sd
        )
        res_c["comm_overhead_mb"] = round((2 * n_nodes * staged["num_train"] * 4 * 4) / 1e6, 2)
        seed_runs["Centralized ST-GNN"].append(res_c)
        seed_win_maes["Centralized ST-GNN"].append(w_mae_c)
        print(f"     {'Centralized ST-GNN':25s} | MAE={res_c['MAE']:.4f} | RMSE={res_c['RMSE']:.4f}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ft_win_avg = np.mean(np.stack(seed_win_maes["FedTwin-STGNN (Proposed)"], axis=0), axis=0)
    ft_win_pool = np.concatenate(seed_win_maes["FedTwin-STGNN (Proposed)"])
    summary_rows = []
    for m_name in all_names:
        rlist = seed_runs[m_name]
        maes = [r["MAE"] for r in rlist]
        rmses = [r["RMSE"] for r in rlist]
        mapes = [r["MAPE_pct"] for r in rlist]
        row: dict[str, Any] = {
            "model": m_name,
            "MAE_mean": round(float(np.mean(maes)), 4),
            "MAE_std": round(float(np.std(maes, ddof=1)), 4),
            "RMSE_mean": round(float(np.mean(rmses)), 4),
            "RMSE_std": round(float(np.std(rmses, ddof=1)), 4),
            "MAPE_mean": round(float(np.mean(mapes)), 3),
            "comm_mb": rlist[0]["comm_overhead_mb"],
            "num_params": rlist[0].get("num_params"),
            "per_seed_MAE": maes,
        }
        if m_name != "FedTwin-STGNN (Proposed)":
            other_avg = np.mean(np.stack(seed_win_maes[m_name], axis=0), axis=0)
            other_pool = np.concatenate(seed_win_maes[m_name])
            t_s, p_t = stats.ttest_rel(ft_win_avg, other_avg)
            _, p_w = stats.wilcoxon(ft_win_avg, other_avg)
            _, p_pool = stats.ttest_rel(ft_win_pool, other_pool)
            row["paired_ttest_p"] = float(f"{p_t:.3e}")
            row["wilcoxon_p"] = float(f"{p_w:.3e}")
            row["pooled_ttest_p"] = float(f"{p_pool:.3e}")
            row["t_stat"] = round(float(t_s), 3)
        summary_rows.append(row)
        print(
            f"  [SUMMARY] {m_name:25s} | MAE={row['MAE_mean']:.4f}±{row['MAE_std']:.4f} | "
            f"RMSE={row['RMSE_mean']:.4f} | Comm={row['comm_mb']} MB | p={row.get('paired_ttest_p', 'Ref.')}",
            flush=True,
        )

    print("\n=== [PEMS04 Exp 2] Cold-Start District Onboarding (Zone 0 @ 5% History under 25% Sparse) ===", flush=True)
    cold_row: dict[str, Any] = {"target_zone": 0, "local_history_pct": 5}
    for m_name, kw in [
        ("Local-Only ST-GNN", dict(mode="local_only", model_arch="fedtwin", use_graph=True, use_attention=True, use_boundary=False, use_spatial_weight=False, use_personalized_head=True, base_beta=0.0, fedprox_mu=0.0)),
        ("Standard FedAvg-GNN", dict(mode="fedavg", model_arch="fedtwin", use_graph=True, use_attention=False, use_boundary=False, use_spatial_weight=False, use_personalized_head=False, base_beta=1.0, fedprox_mu=0.0)),
        ("FedTwin-STGNN (Proposed)", dict(mode="fedtwin", model_arch="fedtwin", use_graph=True, use_attention=True, use_boundary=True, use_spatial_weight=True, use_personalized_head=True, base_beta=0.40, fedprox_mu=0.001)),
    ]:
        res, preds_te, _, _ = train_variant_q1(
            name=m_name,
            staged=staged,
            routing_tables=routing_tables,
            device=device,
            rounds=10,
            local_epochs=2,
            batch_size=128,
            zone_train_fractions={0: 0.05},
            seed=42,
            **kw,
        )
        gn = routing_tables["subgraphs"][0]["global_nodes"]
        zm = compute_regression_metrics(preds_te[:, gn, :], staged["y_te_full"][:, gn, :])
        cold_row[m_name] = {
            "target_zone_MAE_mph": zm["MAE"],
            "target_zone_RMSE_mph": zm["RMSE"],
            "city_MAE_mph": res["MAE"],
        }
    loc_m = cold_row["Local-Only ST-GNN"]["target_zone_MAE_mph"]
    fed_m = cold_row["FedTwin-STGNN (Proposed)"]["target_zone_MAE_mph"]
    cold_row["cold_start_reduction_pct"] = round(100.0 * (loc_m - fed_m) / max(loc_m, 1e-6), 2)
    print(
        f"  Cold-Start PEMS04 Z0 (5%) | Local={loc_m:.3f} vs "
        f"FedAvg={cold_row['Standard FedAvg-GNN']['target_zone_MAE_mph']:.3f} vs "
        f"FedTwin={fed_m:.3f} mph (-{cold_row['cold_start_reduction_pct']}%)",
        flush=True,
    )

    payload = {
        "dataset": "PEMS04 (San Francisco Bay Area Highway, 307 Loop Detectors, 59 Days) @ 25% Sparse Sensing",
        "unit": "mph",
        "protocol": {"rounds": 10, "batch_size": 128, "train_stride": 3, "sparse_obs_pct": realized_pct, "seeds": seeds},
        "graph_stats": {
            "num_nodes": n_nodes,
            "num_directed_edges": int(edge_index_np.shape[1]),
            "num_zones": num_zones,
            "num_cross_edges": cross_cnt,
            "edge_cut_pct": cut_pct,
            "train_windows": staged["num_train"],
            "val_windows": staged["num_val"],
            "test_windows": staged["num_test"],
        },
        "device": device.type,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
        "multiseed_benchmark": summary_rows,
        "cold_start_5pct_z0": cold_row,
    }
    out_path = (
        Path("/content/phase8_pems04_sparse_generalization.json")
        if Path("/content").exists()
        else Path("outputs/results/phase8_pems04_sparse_generalization.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] {out_path} (Runtime={payload['total_runtime_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()

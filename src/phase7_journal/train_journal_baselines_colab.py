"""Phase 7B Q1 Journal Baselines on Colab GPU: FedST-Transformer & Boundary Bottleneck Dimension Sensitivity."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure imports work both on Google Colab (/content, no __file__) and locally
_cands = [Path("/content")]
if "__file__" in globals():
    _cands.extend([
        Path(__file__).resolve().parents[1] / "phase3_federated",
        Path(__file__).resolve().parents[1] / "phase5_q1_upgrades",
        Path(__file__).resolve().parent,
    ])
for cand in _cands:
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from train_fedtwin_benchmark import (  # noqa: E402
    BatchedGraphAttentionLayer,
    FedTwinSTGNN,
    build_boundary_routing_tables,
    build_round_boundary_cache_gpu,
    compute_regression_metrics,
    evaluate_zones_gpu,
    is_personalized_param,
    locate_file,
    stage_split_on_device,
)
from train_q1_stress_suite import (  # noqa: E402
    aggregate_adaptive_weights,
    stage_day5_for_eval,
)


class FedSTTransformer(nn.Module):
    """Federated Causal Spatio-Temporal Transformer + GAT baseline (2-layer Transformer + GAT)."""

    def __init__(
        self,
        in_feats: int = 7,
        hidden_dim: int = 32,
        pred_horizon: int = 4,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 64,
        p_hist: int = 12,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.p_hist = p_hist
        self.in_proj = nn.Linear(in_feats, hidden_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, p_hist, hidden_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.gat = BatchedGraphAttentionLayer(hidden_dim, use_attention=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, pred_horizon),
        )

    def forward_with_aux(
        self,
        x_seq: torch.Tensor,
        edge_index: torch.Tensor,
        bnd_ctx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        b_sz, n_nodes, p_len, f_dim = x_seq.shape
        last_norm_speed = x_seq[:, :, -1, 0].unsqueeze(-1)
        flat = x_seq.reshape(b_sz * n_nodes, p_len, f_dim)
        tok = self.in_proj(flat) + self.pos_emb[:, :p_len, :]
        causal_mask = torch.triu(
            torch.ones(p_len, p_len, device=x_seq.device, dtype=torch.bool), diagonal=1
        )
        h_seq = self.transformer(tok, mask=causal_mask)
        h_temp = h_seq[:, -1, :].reshape(b_sz, n_nodes, self.hidden_dim)
        h = self.gat(h_temp, edge_index)
        return last_norm_speed + self.head(h), None

    def forward(
        self,
        x_seq: torch.Tensor,
        edge_index: torch.Tensor,
        bnd_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pred, _ = self.forward_with_aux(x_seq, edge_index, bnd_ctx=bnd_ctx)
        return pred


def instantiate_journal_models(
    cpu_states: dict[int, dict[str, torch.Tensor]],
    model_arch: str,
    boundary_dim: int,
    device: torch.device,
) -> dict[int, nn.Module]:
    """Re-instantiate per-zone trained models for inference evaluation."""
    models: dict[int, nn.Module] = {}
    for z, st in cpu_states.items():
        if model_arch == "fedtransformer":
            m: nn.Module = FedSTTransformer(
                in_feats=7, hidden_dim=32, pred_horizon=4, nhead=4, num_layers=2, dim_feedforward=64
            ).to(device)
        else:
            m = FedTwinSTGNN(
                in_feats=7,
                hidden_dim=32,
                pred_horizon=4,
                boundary_dim=boundary_dim,
                use_graph=True,
                use_attention=True,
                use_boundary=True,
            ).to(device)
        m.load_state_dict({k: v.to(device) for k, v in st.items()})
        m.eval()
        models[z] = m
    return models


def train_journal_model(
    name: str,
    model_arch: str,
    boundary_dim: int,
    staged: dict[str, Any],
    routing_tables: dict[str, Any],
    device: torch.device,
    rounds: int = 12,
    local_epochs: int = 2,
    batch_size: int = 128,
    lr: float = 5e-3,
    base_beta: float = 0.40,
    fedprox_mu: float = 0.001,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[int, dict[str, torch.Tensor]], np.ndarray]:
    """Train FedST-Transformer or FedTwin-STGNN(d_b) under identical Phase-5 protocol."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    subgraphs = routing_tables["subgraphs"]
    zones_gpu = staged["zones"]
    num_zones = len(subgraphs)
    n_total = sum(sg["num_nodes"] for sg in subgraphs.values())
    total_bnd = max(sum(sg["num_boundary_nodes"] for sg in subgraphs.values()), 1)
    n_train_max = staged["num_train"]
    use_boundary = model_arch == "fedtwin"
    use_personalized_head = True

    if model_arch == "fedtransformer":
        base_model: nn.Module = FedSTTransformer(
            in_feats=zones_gpu[0]["x_tr"].shape[-1],
            hidden_dim=32,
            pred_horizon=zones_gpu[0]["y_tr_norm"].shape[-1],
            nhead=4,
            num_layers=2,
            dim_feedforward=64,
        ).to(device)
    else:
        base_model = FedTwinSTGNN(
            in_feats=zones_gpu[0]["x_tr"].shape[-1],
            hidden_dim=32,
            pred_horizon=zones_gpu[0]["y_tr_norm"].shape[-1],
            boundary_dim=boundary_dim,
            use_graph=True,
            use_attention=True,
            use_boundary=True,
        ).to(device)

    num_params = sum(p.numel() for p in base_model.parameters())
    shared_params = sum(
        p.numel()
        for pname, p in base_model.named_parameters()
        if not is_personalized_param(pname, use_personalized_head)
    )

    zone_models = {z: copy.deepcopy(base_model) for z in range(num_zones)}
    zone_ref_states = {z: copy.deepcopy(base_model.state_dict()) for z in range(num_zones)}
    optimizers = {
        z: torch.optim.AdamW(zone_models[z].parameters(), lr=lr, weight_decay=1e-4)
        for z in range(num_zones)
    }
    schedulers = {
        z: torch.optim.lr_scheduler.CosineAnnealingLR(optimizers[z], T_max=rounds)
        for z in range(num_zones)
    }
    zone_betas = [base_beta for _ in range(num_zones)]

    best_val_mae = float("inf")
    best_zone_states = copy.deepcopy({z: m.state_dict() for z, m in zone_models.items()})

    t0 = time.perf_counter()
    for _ in range(rounds):
        bnd_cache_train = (
            build_round_boundary_cache_gpu("x_tr", staged, zone_models, routing_tables, boundary_dim, device)
            if use_boundary
            else None
        )

        local_states: list[dict[str, torch.Tensor]] = []
        zone_weights: list[float] = []
        active_zones = list(range(num_zones))
        for z in active_zones:
            sg = subgraphs[z]
            zg = zones_gpu[z]
            m = zone_models[z]
            e_z = zg["e_z"]
            ref_st = zone_ref_states[z]
            opt = optimizers[z]

            m.train()
            perm_local = torch.randperm(n_train_max, device=device)
            for _ in range(local_epochs):
                for s_i in range(0, n_train_max, batch_size):
                    idx = perm_local[s_i : s_i + batch_size]
                    xb_z = zg["x_tr"][idx]
                    yb_norm = zg["y_tr_norm"][idx]
                    mb = zg["m_tr"][idx]
                    b_ctx = bnd_cache_train[z][idx] if bnd_cache_train is not None else None

                    pred_norm, aux_pred = m.forward_with_aux(xb_z, e_z, bnd_ctx=b_ctx)
                    loss = (
                        F.smooth_l1_loss(pred_norm[mb], yb_norm[mb], beta=0.5)
                        if mb.any()
                        else F.smooth_l1_loss(pred_norm, yb_norm, beta=0.5)
                    )
                    if aux_pred is not None:
                        loss_aux = (
                            F.smooth_l1_loss(aux_pred[mb], yb_norm[mb], beta=0.5)
                            if mb.any()
                            else F.smooth_l1_loss(aux_pred, yb_norm, beta=0.5)
                        )
                        loss = loss + 0.15 * loss_aux

                    if fedprox_mu > 0.0:
                        prox = sum(
                            ((p - ref_st[pname]) ** 2).sum()
                            for pname, p in m.named_parameters()
                            if not is_personalized_param(pname, use_personalized_head)
                        )
                        loss = loss + 0.5 * fedprox_mu * prox

                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                    opt.step()
            schedulers[z].step()

            local_states.append(copy.deepcopy(m.state_dict()))
            w_z = 0.7 * (sg["num_nodes"] / n_total) + 0.3 * (sg["num_boundary_nodes"] / total_bnd)
            zone_weights.append(w_z)

        updated = aggregate_adaptive_weights(
            local_states=local_states,
            zone_weights=zone_weights,
            active_zones=active_zones,
            personalized_head=use_personalized_head,
            zone_betas=zone_betas,
        )
        for z in range(num_zones):
            zone_models[z].load_state_dict(updated[z])
            zone_ref_states[z] = copy.deepcopy(updated[z])

        bnd_cache_val = (
            build_round_boundary_cache_gpu("x_va", staged, zone_models, routing_tables, boundary_dim, device)
            if use_boundary
            else None
        )
        val_m, _, _ = evaluate_zones_gpu(
            "x_va", "y_va", staged, zone_models, routing_tables, device, bnd_cache=bnd_cache_val, batch_size=batch_size
        )
        if val_m["MAE"] < best_val_mae:
            best_val_mae = val_m["MAE"]
            best_zone_states = copy.deepcopy({z: m.state_dict() for z, m in zone_models.items()})

    for z in range(num_zones):
        zone_models[z].load_state_dict(best_zone_states[z])
    train_sec = time.perf_counter() - t0

    bnd_cache_test = (
        build_round_boundary_cache_gpu("x_te", staged, zone_models, routing_tables, boundary_dim, device)
        if use_boundary
        else None
    )
    test_metrics, test_preds, inf_ms = evaluate_zones_gpu(
        "x_te", "y_te", staged, zone_models, routing_tables, device, bnd_cache=bnd_cache_test, batch_size=batch_size
    )
    y_te_full = staged["y_te_full"]
    win_mae = (test_preds - y_te_full).abs().mean(dim=(1, 2)).numpy()

    model_comm_mb = (2.0 * rounds * num_zones * shared_params * 4.0) / 1e6
    bnd_comm_mb = (
        (rounds * n_train_max * routing_tables["num_cross_edges"] * boundary_dim * 4.0) / 1e6
        if use_boundary
        else 0.0
    )
    comm_mb = round(model_comm_mb + bnd_comm_mb, 3)

    gate_sigmoids = []
    if use_boundary:
        for z in range(num_zones):
            g_val = float(torch.sigmoid(best_zone_states[z]["bnd_gate"]).item())
            gate_sigmoids.append(g_val)

    cpu_states = {z: {k: v.cpu() for k, v in st.items()} for z, st in best_zone_states.items()}
    res = {
        "name": name,
        "num_params": num_params,
        "shared_params": shared_params,
        "fp32_kib": round(num_params * 4.0 / 1024.0, 2),
        "train_seconds": round(train_sec, 2),
        "inference_ms_per_window_gpu": inf_ms,
        "comm_overhead_mb": comm_mb,
        "model_comm_mb": round(model_comm_mb, 3),
        "bnd_comm_mb": round(bnd_comm_mb, 3),
        "mean_gate_sigmoid": round(float(np.mean(gate_sigmoids)), 4) if gate_sigmoids else None,
        **test_metrics,
    }
    return res, cpu_states, win_mae


def benchmark_cpu_inference_ms(
    cpu_states: dict[int, dict[str, torch.Tensor]],
    routing_tables: dict[str, Any],
    model_arch: str,
    boundary_dim: int,
) -> float:
    """Measure per-RSU single-step CPU inference latency (ms) with 30 warmup + 100 timed passes."""
    cpu = torch.device("cpu")
    models = instantiate_journal_models(cpu_states, model_arch=model_arch, boundary_dim=boundary_dim, device=cpu)
    subgraphs = routing_tables["subgraphs"]
    dummy_x = {
        z: torch.randn((1, subgraphs[z]["num_nodes"], 12, 7), dtype=torch.float32, device=cpu)
        for z in models
    }
    edges = {z: subgraphs[z]["local_edge_index"].to(cpu) for z in models}
    dummy_bnd = {
        z: (torch.randn((1, subgraphs[z]["num_nodes"], boundary_dim), dtype=torch.float32, device=cpu) if model_arch == "fedtwin" else None)
        for z in models
    }

    with torch.no_grad():
        for _ in range(30):
            for z, m in models.items():
                m(dummy_x[z], edges[z], bnd_ctx=dummy_bnd[z])

        t0 = time.perf_counter()
        n_iters = 100
        for _ in range(n_iters):
            for z, m in models.items():
                m(dummy_x[z], edges[z], bnd_ctx=dummy_bnd[z])
        total_ms = (time.perf_counter() - t0) * 1000.0
    return round(total_ms / (n_iters * len(models)), 3)


def main() -> None:
    t_all0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PHASE 7B ENV] PyTorch={torch.__version__} | Device={device}", flush=True)
    if device.type == "cuda":
        print(f"[PHASE 7B ENV] GPU={torch.cuda.get_device_name(0)}", flush=True)

    fed = np.load(locate_file("irbid_qasabah_fedgraph.npz"))
    cloud = np.load(locate_file("irbid_qasabah_cloud_4d.npz"))
    day5 = np.load(locate_file("irbid_day5_incident.npz"))

    node_zone = fed["node_zone"]
    edge_index_np = fed["edge_index"]
    num_zones = int(node_zone.max()) + 1
    routing_tables = build_boundary_routing_tables(node_zone, edge_index_np, num_zones)
    num_gateways = sum(sg["num_boundary_nodes"] for sg in routing_tables["subgraphs"].values())
    num_cross_edges = int(routing_tables["num_cross_edges"])
    print(
        f"[GRAPH] Zones={num_zones} | Cross-edges={num_cross_edges} | Total gateways={num_gateways}",
        flush=True,
    )

    staged_25 = stage_split_on_device(
        cloud["node_features"],
        cloud["iov_observation_masks"][1],  # 25% IoV
        cloud["timestamps_min"],
        node_zone,
        routing_tables,
        device,
    )
    staged_d5 = stage_day5_for_eval(
        day5_feats=day5["node_features"],
        day5_mask=day5["iov_observation_masks"][1],
        day5_ts=day5["timestamps_min"],
        node_zone=node_zone,
        norm_stats=staged_25["norm_stats"],
        routing_tables=routing_tables,
        device=device,
    )
    aff_nodes = day5["affected_nodes"]
    w_s = max(0, int(day5["incident_step_start"]) - 12)
    w_e = min(staged_d5["y_te_full"].shape[0], int(day5["incident_step_end"]) - 12)
    y_d5_full = staged_d5["y_te_full"]

    seeds = [42, 123, 2026]
    configs = [
        ("FedST-Transformer", "fedtransformer", 0),
        ("FedTwin-STGNN (db=4)", "fedtwin", 4),
        ("FedTwin-STGNN (db=8)", "fedtwin", 8),
        ("FedTwin-STGNN (db=16)", "fedtwin", 16),
        ("FedTwin-STGNN (db=32)", "fedtwin", 32),
    ]

    runs_by_cfg: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in configs}
    win_maes_by_cfg: dict[str, list[np.ndarray]] = {name: [] for name, _, _ in configs}
    seed42_states: dict[str, dict[int, dict[str, torch.Tensor]]] = {}

    for sd in seeds:
        print(f"\n-- Seed {sd} --", flush=True)
        for name, arch, db in configs:
            res, cpu_states, win_mae = train_journal_model(
                name=name,
                model_arch=arch,
                boundary_dim=db,
                staged=staged_25,
                routing_tables=routing_tables,
                device=device,
                rounds=12,
                local_epochs=2,
                batch_size=128,
                lr=5e-3,
                seed=sd,
            )
            z_models = instantiate_journal_models(cpu_states, model_arch=arch, boundary_dim=db, device=device)
            bnd_d5 = (
                build_round_boundary_cache_gpu("x_te", staged_d5, z_models, routing_tables, db, device)
                if arch == "fedtwin"
                else None
            )
            m_d5_city, preds_d5, _ = evaluate_zones_gpu(
                "x_te", "y_te", staged_d5, z_models, routing_tables, device, bnd_cache=bnd_d5
            )
            m_d5_corr = compute_regression_metrics(
                preds_d5[w_s:w_e][:, aff_nodes, :],
                y_d5_full[w_s:w_e][:, aff_nodes, :],
            )
            res["day5_city_MAE"] = m_d5_city["MAE"]
            res["day5_spillback_MAE"] = m_d5_corr["MAE"]
            res["day5_spillback_RMSE"] = m_d5_corr["RMSE"]

            runs_by_cfg[name].append(res)
            win_maes_by_cfg[name].append(win_mae)
            if sd == 42:
                seed42_states[name] = cpu_states
            print(
                f"  {name:24s} | Day4 MAE={res['MAE']:.4f} | Day5 Spillback={res['day5_spillback_MAE']:.4f} | "
                f"Params={res['num_params']} ({res['fp32_kib']:.2f} KiB) | Comm={res['comm_overhead_mb']:.2f} MB",
                flush=True,
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()

    ref_name = "FedTwin-STGNN (db=8)"
    ref_avg_win = np.mean(np.stack(win_maes_by_cfg[ref_name]), axis=0)
    ref_pool_win = np.concatenate(win_maes_by_cfg[ref_name])

    summary_rows: list[dict[str, Any]] = []
    for name, arch, db in configs:
        runs = runs_by_cfg[name]
        maes = [r["MAE"] for r in runs]
        rmses = [r["RMSE"] for r in runs]
        mapes = [r["MAPE_pct"] for r in runs]
        d5s = [r["day5_spillback_MAE"] for r in runs]
        gates = [r["mean_gate_sigmoid"] for r in runs if r["mean_gate_sigmoid"] is not None]

        cpu_ms = benchmark_cpu_inference_ms(
            seed42_states[name], routing_tables, model_arch=arch, boundary_dim=db
        )
        bnd_kb_step = round((num_gateways * db * 4.0) / 1024.0, 3) if arch == "fedtwin" else 0.0
        bnd_mb_day = round(bnd_kb_step * 288.0 / 1024.0, 3) if arch == "fedtwin" else 0.0

        row: dict[str, Any] = {
            "name": name,
            "model_arch": arch,
            "boundary_dim": db if arch == "fedtwin" else None,
            "day4_mae_mean": round(float(np.mean(maes)), 4),
            "day4_mae_std": round(float(np.std(maes, ddof=1)), 4),
            "day4_rmse_mean": round(float(np.mean(rmses)), 4),
            "day4_rmse_std": round(float(np.std(rmses, ddof=1)), 4),
            "day4_mape_mean": round(float(np.mean(mapes)), 3),
            "day5_spillback_mae_mean": round(float(np.mean(d5s)), 4),
            "day5_spillback_mae_std": round(float(np.std(d5s, ddof=1)), 4),
            "per_seed_day4_mae": maes,
            "per_seed_day5_spillback": d5s,
            "num_params": runs[0]["num_params"],
            "shared_params": runs[0]["shared_params"],
            "fp32_kib": runs[0]["fp32_kib"],
            "cpu_latency_ms_per_rsu": cpu_ms,
            "total_train_comm_mb": runs[0]["comm_overhead_mb"],
            "bnd_kb_per_step": bnd_kb_step,
            "bnd_mb_per_day": bnd_mb_day,
            "mean_gate_sigmoid": round(float(np.mean(gates)), 4) if gates else None,
            "mean_train_seconds": round(float(np.mean([r["train_seconds"] for r in runs])), 2),
        }
        if name != ref_name:
            other_avg = np.mean(np.stack(win_maes_by_cfg[name]), axis=0)
            other_pool = np.concatenate(win_maes_by_cfg[name])
            t_st, t_pv = stats.ttest_rel(ref_avg_win, other_avg)
            _, w_pv = stats.wilcoxon(ref_avg_win, other_avg)
            _, t_pool_pv = stats.ttest_rel(ref_pool_win, other_pool)
            row["vs_db8_paired_ttest_p"] = float(f"{t_pv:.3e}")
            row["vs_db8_wilcoxon_p"] = float(f"{w_pv:.3e}")
            row["vs_db8_pooled_ttest_p"] = float(f"{t_pool_pv:.3e}")
            row["vs_db8_t_stat"] = round(float(t_st), 3)

        summary_rows.append(row)

    payload = {
        "protocol": {
            "rounds": 12,
            "local_epochs": 2,
            "batch_size": 128,
            "lr": 5e-3,
            "iov_pct": 25,
            "seeds": seeds,
            "num_zones": num_zones,
            "num_cross_edges": num_cross_edges,
            "num_gateways": num_gateways,
            "gpu_used": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "total_runtime_s": round(time.perf_counter() - t_all0, 2),
        },
        "fedst_transformer": next(r for r in summary_rows if r["name"] == "FedST-Transformer"),
        "boundary_dim_sweep": [r for r in summary_rows if r["model_arch"] == "fedtwin"],
        "all_rows": summary_rows,
    }

    out_path = (
        Path("/content/phase7_journal_baselines.json")
        if Path("/content").exists()
        else Path("outputs/results/phase7_journal_baselines.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] {out_path} in {payload['protocol']['total_runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()

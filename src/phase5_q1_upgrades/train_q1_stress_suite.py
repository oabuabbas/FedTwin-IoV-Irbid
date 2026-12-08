"""Phase 5 Q1 Stress-Test, Cold-Start, Cross-Zone Incident Spillback & Multi-Seed Statistical Suite."""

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
    make_sliding_windows,
    stage_split_on_device,
)


class DilatedCausalTCNBlock(nn.Module):
    """Residual dilated causal 1D convolution block over temporal sequence (B*N, D, P)."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.conv1(F.pad(x, (self.pad, 0))))
        out = F.gelu(self.conv2(F.pad(out, (self.pad, 0))))
        return x + out


class FedTCNGNN(nn.Module):
    """Graph-WaveNet / STGCN-style Federated Dilated-TCN + GAT baseline."""

    def __init__(self, in_feats: int = 7, hidden_dim: int = 32, pred_horizon: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.proj = nn.Conv1d(in_feats, hidden_dim, kernel_size=1)
        self.tcn1 = DilatedCausalTCNBlock(hidden_dim, kernel_size=3, dilation=1)
        self.tcn2 = DilatedCausalTCNBlock(hidden_dim, kernel_size=3, dilation=2)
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
        flat = x_seq.reshape(b_sz * n_nodes, p_len, f_dim).permute(0, 2, 1)  # (B*N, F, P)
        h_t = self.tcn2(self.tcn1(F.gelu(self.proj(flat))))[:, :, -1]
        h = self.gat(h_t.reshape(b_sz, n_nodes, self.hidden_dim), edge_index)
        return last_norm_speed + self.head(h), None

    def forward(
        self,
        x_seq: torch.Tensor,
        edge_index: torch.Tensor,
        bnd_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pred, _ = self.forward_with_aux(x_seq, edge_index, bnd_ctx=bnd_ctx)
        return pred


def aggregate_adaptive_weights(
    local_states: list[dict[str, torch.Tensor]],
    zone_weights: list[float],
    active_zones: list[int],
    personalized_head: bool,
    zone_betas: list[float],
    force_share_head_zones: set[int] | None = None,
) -> list[dict[str, torch.Tensor]]:
    """Aggregate shared weights over active RSUs with per-zone FedALA blending + cold-start warm-up."""
    act_w = [zone_weights[z] for z in active_zones]
    tot_w = max(sum(act_w), 1e-8)
    norm_w = [w / tot_w for w in act_w]

    # Optionally exclude scarce cold-start zones from computing head average while letting them receive it
    full_head_zones = [
        z for z in active_zones if not force_share_head_zones or z not in force_share_head_zones
    ]
    if not full_head_zones:
        full_head_zones = active_zones
    hw_raw = [zone_weights[z] for z in full_head_zones]
    hw_tot = max(sum(hw_raw), 1e-8)
    h_norm_w = [w / hw_tot for w in hw_raw]

    global_shared: dict[str, torch.Tensor] = {}
    global_heads: dict[str, torch.Tensor] = {}
    for key in local_states[0].keys():
        if is_personalized_param(key, personalized_head):
            if key.startswith("head."):
                global_heads[key] = sum(
                    h_norm_w[i] * local_states[z][key] for i, z in enumerate(full_head_zones)
                )
        else:
            global_shared[key] = sum(
                norm_w[i] * local_states[z][key] for i, z in enumerate(active_zones)
            )

    updated = []
    for z in range(len(local_states)):
        st = copy.deepcopy(local_states[z])
        beta_z = zone_betas[z]
        for key, g_val in global_shared.items():
            if beta_z >= 1.0:
                st[key] = g_val.clone()
            else:
                st[key] = (1.0 - beta_z) * local_states[z][key] + beta_z * g_val
        if force_share_head_zones and z in force_share_head_zones:
            for key, h_val in global_heads.items():
                st[key] = (1.0 - beta_z) * local_states[z][key] + beta_z * h_val
        updated.append(st)
    return updated


def train_variant_q1(
    name: str,
    mode: str,
    staged: dict[str, Any],
    routing_tables: dict[str, Any],
    device: torch.device,
    model_arch: str = "fedtwin",
    rounds: int = 12,
    local_epochs: int = 2,
    batch_size: int = 128,
    lr: float = 5e-3,
    use_graph: bool = True,
    use_attention: bool = True,
    use_boundary: bool = True,
    use_spatial_weight: bool = True,
    use_personalized_head: bool = True,
    base_beta: float = 0.40,
    fedprox_mu: float = 0.001,
    dp_sigma: float = 0.0,
    zone_train_fractions: dict[int, float] | None = None,
    rsu_dropout_prob: float = 0.0,
    seed: int = 42,
) -> tuple[dict[str, Any], torch.Tensor, dict[int, dict[str, torch.Tensor]], np.ndarray]:
    """Train FedTwin / FedAvg / FedTCN / Local-Only with optional cold-start slicing & RSU dropout."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng_drop = np.random.default_rng(seed + 999)

    subgraphs = routing_tables["subgraphs"]
    zones_gpu = staged["zones"]
    num_zones = len(subgraphs)
    n_total = sum(sg["num_nodes"] for sg in subgraphs.values())
    total_bnd = max(sum(sg["num_boundary_nodes"] for sg in subgraphs.values()), 1)
    boundary_dim = 8
    n_train_max = staged["num_train"]

    if model_arch == "fedtcn":
        base_model: nn.Module = FedTCNGNN(
            in_feats=zones_gpu[0]["x_tr"].shape[-1],
            hidden_dim=32,
            pred_horizon=zones_gpu[0]["y_tr_norm"].shape[-1],
        ).to(device)
        use_boundary = False
    else:
        base_model = FedTwinSTGNN(
            in_feats=zones_gpu[0]["x_tr"].shape[-1],
            hidden_dim=32,
            pred_horizon=zones_gpu[0]["y_tr_norm"].shape[-1],
            boundary_dim=boundary_dim,
            use_graph=use_graph,
            use_attention=use_attention,
            use_boundary=use_boundary,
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

    # Per-zone training window offsets (take most recent frac * n_train_max windows)
    zone_n_win: dict[int, int] = {}
    zone_start_idx: dict[int, int] = {}
    cold_zones: set[int] = set()
    zone_betas: list[float] = []
    for z in range(num_zones):
        frac = zone_train_fractions.get(z, 1.0) if zone_train_fractions else 1.0
        n_z = max(8, int(round(frac * n_train_max))) if frac < 1.0 else n_train_max
        zone_n_win[z] = n_z
        zone_start_idx[z] = n_train_max - n_z
        if frac < 0.25:
            cold_zones.add(z)
        if not use_personalized_head:
            zone_betas.append(1.0)
        elif mode == "local_only":
            zone_betas.append(0.0)
        else:
            b_z = min(0.90, max(base_beta, base_beta + 0.50 * (1.0 - (n_z / n_train_max))))
            zone_betas.append(b_z)

    best_val_mae = float("inf")
    best_zone_states = copy.deepcopy({z: m.state_dict() for z, m in zone_models.items()})

    t0 = time.perf_counter()
    for r_idx in range(rounds):
        bnd_cache_train = (
            build_round_boundary_cache_gpu(
                "x_tr", staged, zone_models, routing_tables, boundary_dim, device, dp_sigma=dp_sigma
            )
            if use_boundary
            else None
        )

        if rsu_dropout_prob > 0.0 and mode != "local_only":
            active_zones = [z for z in range(num_zones) if rng_drop.random() >= rsu_dropout_prob]
            if not active_zones:
                active_zones = [int(rng_drop.integers(0, num_zones))]
        else:
            active_zones = list(range(num_zones))

        local_states: list[dict[str, torch.Tensor]] = []
        zone_weights: list[float] = []
        for z in range(num_zones):
            sg = subgraphs[z]
            zg = zones_gpu[z]
            m = zone_models[z]
            n_z = zone_n_win[z]
            s_off = zone_start_idx[z]

            if z in active_zones:
                m.train()
                opt = optimizers[z]
                ref_st = zone_ref_states[z]
                e_z = zg["e_z"]
                perm_local = torch.randperm(n_z, device=device) + s_off
                for _ in range(local_epochs):
                    for s_i in range(0, n_z, batch_size):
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

                        if fedprox_mu > 0.0 and mode != "local_only":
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
            data_scale = n_z / max(n_train_max, 1)
            w_z = (
                (0.7 * (sg["num_nodes"] / n_total) + 0.3 * (sg["num_boundary_nodes"] / total_bnd))
                if use_spatial_weight
                else (sg["num_nodes"] / n_total)
            ) * data_scale
            zone_weights.append(w_z)

        if mode != "local_only":
            warm_cold = cold_zones if (r_idx < 5 and cold_zones) else set()
            updated = aggregate_adaptive_weights(
                local_states=local_states,
                zone_weights=zone_weights,
                active_zones=active_zones,
                personalized_head=use_personalized_head,
                zone_betas=zone_betas,
                force_share_head_zones=warm_cold,
            )
            for z in range(num_zones):
                zone_models[z].load_state_dict(updated[z])
                zone_ref_states[z] = copy.deepcopy(updated[z])

        bnd_cache_val = (
            build_round_boundary_cache_gpu(
                "x_va", staged, zone_models, routing_tables, boundary_dim, device, dp_sigma=dp_sigma
            )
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
        build_round_boundary_cache_gpu(
            "x_te", staged, zone_models, routing_tables, boundary_dim, device, dp_sigma=dp_sigma
        )
        if use_boundary
        else None
    )
    test_metrics, test_preds, inf_ms = evaluate_zones_gpu(
        "x_te", "y_te", staged, zone_models, routing_tables, device, bnd_cache=bnd_cache_test, batch_size=batch_size
    )
    y_te_full = staged["y_te_full"]
    win_mae = (test_preds - y_te_full).abs().mean(dim=(1, 2)).numpy()

    if mode == "local_only":
        comm_mb = 0.0
    else:
        part_ratio = 1.0 - rsu_dropout_prob
        model_comm_mb = (2.0 * rounds * (num_zones * part_ratio) * shared_params * 4.0) / 1e6
        bnd_comm_mb = (
            (rounds * n_train_max * routing_tables["num_cross_edges"] * boundary_dim * 4.0) / 1e6
            if use_boundary
            else 0.0
        )
        comm_mb = round(model_comm_mb + bnd_comm_mb, 3)

    res = {
        "name": name,
        "num_params": num_params,
        "shared_params": shared_params,
        "train_seconds": round(train_sec, 2),
        "inference_ms_per_window": inf_ms,
        "comm_overhead_mb": comm_mb,
        **test_metrics,
    }
    cpu_states = {z: {k: v.cpu() for k, v in st.items()} for z, st in best_zone_states.items()}
    return res, test_preds, cpu_states, win_mae


def train_centralized_with_windows(
    edge_index: torch.Tensor,
    staged: dict[str, Any],
    device: torch.device,
    epochs: int = 16,
    batch_size: int = 64,
    lr: float = 5e-3,
    seed: int = 42,
) -> tuple[dict[str, Any], np.ndarray]:
    """Train Centralized ST-GNN and return metrics + per-window MAE for paired tests."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_tr, y_tr, m_tr = staged["x_tr_full"], staged["y_tr_full"], staged["m_tr_full"]
    x_va, y_va = staged["x_va_full"], staged["y_va_full"]
    x_te, y_te = staged["x_te_full"], staged["y_te_full"]
    y_mean, y_std = staged["y_mean"], staged["y_std"]

    model = FedTwinSTGNN(
        in_feats=x_tr.shape[-1],
        hidden_dim=32,
        pred_horizon=y_tr.shape[-1],
        use_graph=True,
        use_attention=True,
        use_boundary=False,
    ).to(device)
    e_full = edge_index.to(device)
    y_tr_norm = (y_tr - y_mean) / y_std
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tr))
        for s_i in range(0, len(perm), batch_size):
            idx = perm[s_i : s_i + batch_size]
            xb, yb, mb = x_tr[idx].to(device), y_tr_norm[idx].to(device), m_tr[idx].to(device)
            out = model(xb, e_full)
            loss = F.smooth_l1_loss(out[mb], yb[mb], beta=0.5) if mb.any() else F.smooth_l1_loss(out, yb, beta=0.5)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        vp = []
        with torch.no_grad():
            for s_i in range(0, len(x_va), batch_size):
                vp.append(model(x_va[s_i : s_i + batch_size].to(device), e_full).cpu() * y_std + y_mean)
        val_m = compute_regression_metrics(torch.cat(vp, dim=0), y_va)
        if val_m["MAE"] < best_val:
            best_val = val_m["MAE"]
            best_state = copy.deepcopy(model.state_dict())

    train_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    tp = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        for s_i in range(0, len(x_te), batch_size):
            tp.append(model(x_te[s_i : s_i + batch_size].to(device), e_full).cpu() * y_std + y_mean)
    if device.type == "cuda":
        torch.cuda.synchronize()
    inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(len(x_te), 1)
    preds = torch.cat(tp, dim=0)
    test_m = compute_regression_metrics(preds, y_te)
    win_mae = (preds - y_te).abs().mean(dim=(1, 2)).numpy()
    raw_v2i_mb = round((2 * 45000 * 100 * 32) / 1e6, 2)
    return {
        "name": "Centralized ST-GNN",
        "num_params": sum(p.numel() for p in model.parameters()),
        "train_seconds": round(train_sec, 2),
        "inference_ms_per_window": round(inf_ms, 3),
        "comm_overhead_mb": raw_v2i_mb,
        **test_m,
    }, win_mae


def stage_day5_for_eval(
    day5_feats: np.ndarray,
    day5_mask: np.ndarray,
    day5_ts: np.ndarray,
    node_zone: np.ndarray,
    norm_stats: dict[str, Any],
    routing_tables: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Normalize unseen Day 5 incident tensor strictly using Day 1-2 training norm_stats."""
    t_len, n_nodes, _ = day5_feats.shape
    priors = np.array(norm_stats["zone_priors"], dtype=np.float32)
    f_mean = np.array(norm_stats["f_mean"], dtype=np.float32).reshape(1, 1, 4)
    f_std = np.array(norm_stats["f_std"], dtype=np.float32).reshape(1, 1, 4)

    filled = np.zeros_like(day5_feats, dtype=np.float32)
    cur = priors[node_zone].copy()
    for t in range(t_len):
        m = day5_mask[t]
        cur[m] = day5_feats[t, m]
        filled[t] = cur

    norm_traffic = (filled - f_mean) / f_std
    tod_rad = 2.0 * math.pi * ((day5_ts % 1440).astype(np.float32) / 1440.0)
    sin_tod = np.broadcast_to(np.sin(tod_rad)[:, None, None], (t_len, n_nodes, 1))
    cos_tod = np.broadcast_to(np.cos(tod_rad)[:, None, None], (t_len, n_nodes, 1))
    mask_ch = day5_mask.astype(np.float32)[..., None]

    x_full = torch.from_numpy(
        np.concatenate([norm_traffic, mask_ch, sin_tod, cos_tod], axis=-1).astype(np.float32)
    )
    y_speed = torch.from_numpy(day5_feats[:, :, 0].astype(np.float32))
    mask_t = torch.from_numpy(day5_mask)
    x_d5, y_d5, _ = make_sliding_windows(x_full, y_speed, mask_t, 0, t_len, 12, 4)

    subgraphs = routing_tables["subgraphs"]
    zones_gpu: dict[int, dict[str, torch.Tensor]] = {}
    for z in range(len(subgraphs)):
        g_cpu = subgraphs[z]["global_nodes"]
        zones_gpu[z] = {
            "g_cpu": g_cpu,
            "e_z": subgraphs[z]["local_edge_index"].to(device),
            "x_te": x_d5[:, g_cpu].to(device),
            "y_te": y_d5[:, g_cpu].to(device),
        }
    return {
        "zones": zones_gpu,
        "x_te_full": x_d5,
        "y_te_full": y_d5,
        "y_mean": norm_stats["y_mean"],
        "y_std": norm_stats["y_std"],
    }


def build_packet_loss_boundary_cache(
    split_key_x: str,
    staged: dict[str, Any],
    zone_models: dict[int, nn.Module],
    routing_tables: dict[str, Any],
    boundary_dim: int,
    device: torch.device,
    packet_loss_prob: float,
    rng: np.random.Generator,
) -> dict[int, torch.Tensor]:
    """Simulate stochastic V2I cross-zone packet loss on compressed boundary embeddings."""
    subgraphs = routing_tables["subgraphs"]
    cross_by_dst = routing_tables["cross_by_dst_zone"]
    num_zones = len(subgraphs)
    zones_gpu = staged["zones"]
    w_count = zones_gpu[0][split_key_x].shape[0]

    sender_nodes_by_zone: dict[int, list[int]] = {z: [] for z in range(num_zones)}
    for links in cross_by_dst.values():
        for zu, u_loc, _ in links:
            if u_loc not in sender_nodes_by_zone[zu]:
                sender_nodes_by_zone[zu].append(u_loc)

    zone_bnd_embeds: dict[int, dict[int, torch.Tensor]] = {z: {} for z in range(num_zones)}
    for z in range(num_zones):
        u_locs = sender_nodes_by_zone[z]
        if not u_locs:
            continue
        zone_models[z].eval()
        u_idx = torch.tensor(u_locs, dtype=torch.long, device=device)
        with torch.no_grad():
            h_u = zone_models[z].encode_temporal(zones_gpu[z][split_key_x][:, u_idx])
            c_u = zone_models[z].compress_boundary(h_u)
        for pos, u_loc in enumerate(u_locs):
            zone_bnd_embeds[z][u_loc] = c_u[:, pos, :]

    cache: dict[int, torch.Tensor] = {}
    for z in range(num_zones):
        n_z = subgraphs[z]["num_nodes"]
        ctx = torch.zeros((w_count, n_z, boundary_dim), device=device, dtype=torch.float32)
        links = cross_by_dst[z]
        if links:
            deg = torch.zeros((w_count, n_z, 1), device=device, dtype=torch.float32)
            for zu, u_loc, v_loc in links:
                if packet_loss_prob > 0.0:
                    rx_mask = torch.from_numpy(
                        (rng.random(w_count) >= packet_loss_prob).astype(np.float32)
                    ).to(device).unsqueeze(-1)
                else:
                    rx_mask = torch.ones((w_count, 1), device=device, dtype=torch.float32)
                ctx[:, v_loc, :] += zone_bnd_embeds[zu][u_loc] * rx_mask
                deg[:, v_loc, 0] += rx_mask.squeeze(-1)
            ctx = ctx / deg.clamp(min=1.0)
        cache[z] = ctx
    return cache


def instantiate_zone_models(
    cpu_states: dict[int, dict[str, torch.Tensor]],
    use_boundary: bool,
    device: torch.device,
) -> dict[int, FedTwinSTGNN]:
    sample_state = next(iter(cpu_states.values()))
    use_attention = "gat1.att_src" in sample_state
    models: dict[int, FedTwinSTGNN] = {}
    for z, st in cpu_states.items():
        m = FedTwinSTGNN(
            in_feats=7, hidden_dim=32, pred_horizon=4, boundary_dim=8,
            use_graph=True, use_attention=use_attention, use_boundary=use_boundary,
        ).to(device)
        m.load_state_dict({k: v.to(device) for k, v in st.items()})
        m.eval()
        models[z] = m
    return models


def main() -> None:
    t_all0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PHASE 5 ENV] PyTorch={torch.__version__} | Device={device}", flush=True)
    if device.type == "cuda":
        print(f"[PHASE 5 ENV] GPU={torch.cuda.get_device_name(0)}", flush=True)

    fed = np.load(locate_file("irbid_qasabah_fedgraph.npz"))
    cloud = np.load(locate_file("irbid_qasabah_cloud_4d.npz"))
    day5 = np.load(locate_file("irbid_day5_incident.npz"))

    node_zone = fed["node_zone"]
    edge_index_np = fed["edge_index"]
    edge_index = torch.tensor(edge_index_np, dtype=torch.long)
    num_zones = int(node_zone.max()) + 1
    routing_tables = build_boundary_routing_tables(node_zone, edge_index_np, num_zones)

    raw_feats = cloud["node_features"]
    iov_masks_all = cloud["iov_observation_masks"]
    timestamps_min = cloud["timestamps_min"]

    staged_25 = stage_split_on_device(
        raw_feats, iov_masks_all[1], timestamps_min, node_zone, routing_tables, device
    )

    # =========================================================================
    # EXPERIMENT 1: Multi-Seed Statistical Rigor (3 Seeds) + FedTCN-GNN Baseline
    # =========================================================================
    print("\n=== [Q1 Exp 1] Multi-Seed Statistical Benchmark (Seeds 42, 123, 2026 @ 25% IoV) ===", flush=True)
    seeds = [42, 123, 2026]
    model_specs = [
        ("FedGRU (No Graph)", dict(mode="fedavg", model_arch="fedtwin", use_graph=False, use_attention=False, use_boundary=False, use_spatial_weight=False, use_personalized_head=False, base_beta=1.0, fedprox_mu=0.0)),
        ("Standard FedAvg-GNN", dict(mode="fedavg", model_arch="fedtwin", use_graph=True, use_attention=False, use_boundary=False, use_spatial_weight=False, use_personalized_head=False, base_beta=1.0, fedprox_mu=0.0)),
        ("FedTCN-GNN (Dilated TCN)", dict(mode="fedavg", model_arch="fedtcn", use_graph=True, use_attention=True, use_boundary=False, use_spatial_weight=False, use_personalized_head=False, base_beta=1.0, fedprox_mu=0.0)),
        ("Local-Only ST-GNN", dict(mode="local_only", model_arch="fedtwin", use_graph=True, use_attention=True, use_boundary=False, use_spatial_weight=False, use_personalized_head=True, base_beta=0.0, fedprox_mu=0.0)),
        ("FedTwin w/o Boundary", dict(mode="fedtwin", model_arch="fedtwin", use_graph=True, use_attention=True, use_boundary=False, use_spatial_weight=True, use_personalized_head=True, base_beta=0.40, fedprox_mu=0.001)),
        ("FedTwin-STGNN (Proposed)", dict(mode="fedtwin", model_arch="fedtwin", use_graph=True, use_attention=True, use_boundary=True, use_spatial_weight=True, use_personalized_head=True, base_beta=0.40, fedprox_mu=0.001)),
    ]

    all_names = [n for n, _ in model_specs] + ["Centralized ST-GNN"]
    seed_runs: dict[str, list[dict[str, Any]]] = {n: [] for n in all_names}
    seed_win_maes: dict[str, list[np.ndarray]] = {n: [] for n in all_names}
    seed42_states: dict[str, dict[int, dict[str, torch.Tensor]]] = {}

    for sd in seeds:
        print(f"  -- Running Seed {sd} --", flush=True)
        for m_name, kw in model_specs:
            res, _, states, win_mae = train_variant_q1(
                name=m_name, staged=staged_25, routing_tables=routing_tables, device=device,
                rounds=12, seed=sd, **kw
            )
            seed_runs[m_name].append(res)
            seed_win_maes[m_name].append(win_mae)
            if sd == 42:
                seed42_states[m_name] = states
            print(f"     {m_name:25s} | MAE={res['MAE']:.3f} | RMSE={res['RMSE']:.3f} | MAPE={res['MAPE_pct']:.2f}%", flush=True)

        c_res, c_win = train_centralized_with_windows(edge_index, staged_25, device, epochs=14, seed=sd)
        seed_runs["Centralized ST-GNN"].append(c_res)
        seed_win_maes["Centralized ST-GNN"].append(c_win)
        print(f"     {'Centralized ST-GNN':25s} | MAE={c_res['MAE']:.3f} | RMSE={c_res['RMSE']:.3f} | MAPE={c_res['MAPE_pct']:.2f}%", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate Mean ± Std & Paired Statistical Significance (across pooled 3*273 window errors and per-seed window avg)
    multiseed_summary = []
    fedtwin_avg_win = np.mean(np.stack(seed_win_maes["FedTwin-STGNN (Proposed)"]), axis=0)
    fedtwin_pool_win = np.concatenate(seed_win_maes["FedTwin-STGNN (Proposed)"])

    for m_name in all_names:
        runs = seed_runs[m_name]
        maes = [r["MAE"] for r in runs]
        rmses = [r["RMSE"] for r in runs]
        mapes = [r["MAPE_pct"] for r in runs]
        entry: dict[str, Any] = {
            "model": m_name,
            "MAE_mean": round(float(np.mean(maes)), 3),
            "MAE_std": round(float(np.std(maes, ddof=1)), 4),
            "RMSE_mean": round(float(np.mean(rmses)), 3),
            "RMSE_std": round(float(np.std(rmses, ddof=1)), 4),
            "MAPE_mean": round(float(np.mean(mapes)), 2),
            "MAPE_std": round(float(np.std(mapes, ddof=1)), 3),
            "comm_mb": runs[0]["comm_overhead_mb"],
            "per_seed_MAE": maes,
        }
        if m_name != "FedTwin-STGNN (Proposed)":
            other_avg_win = np.mean(np.stack(seed_win_maes[m_name]), axis=0)
            other_pool_win = np.concatenate(seed_win_maes[m_name])
            t_stat, t_pval = stats.ttest_rel(fedtwin_avg_win, other_avg_win)
            _, w_pval = stats.wilcoxon(fedtwin_avg_win, other_avg_win)
            _, t_pool_p = stats.ttest_rel(fedtwin_pool_win, other_pool_win)
            entry["paired_ttest_p_window_avg"] = float(f"{t_pval:.3e}")
            entry["wilcoxon_p_window_avg"] = float(f"{w_pval:.3e}")
            entry["paired_ttest_p_pooled"] = float(f"{t_pool_p:.3e}")
            entry["t_statistic"] = round(float(t_stat), 3)
        multiseed_summary.append(entry)

    # =========================================================================
    # EXPERIMENT 2: Cold-Start / Few-Shot New RSU Deployment (5% & 10% Data)
    # =========================================================================
    print("\n=== [Q1 Exp 2] Cold-Start / Few-Shot New RSU Deployment ===", flush=True)
    cold_start_results = []
    zone_names = {0: "RSU-0 (Yarmouk Univ.)", 5: "RSU-5 (North-East)"}
    for target_z in [0, 5]:
        g_target = routing_tables["subgraphs"][target_z]["global_nodes"]
        y_te_z = staged_25["zones"][target_z]["y_te"].cpu()

        for frac in [0.05, 0.10]:
            pct_label = int(round(frac * 100))
            fracs = {target_z: frac}
            row: dict[str, Any] = {
                "target_zone": target_z,
                "target_zone_name": zone_names[target_z],
                "local_history_pct": pct_label,
                "local_train_windows": max(8, int(round(frac * staged_25["num_train"]))),
            }
            for tag, kw in [
                ("Local-Only ST-GNN", dict(mode="local_only", model_arch="fedtwin", use_graph=True, use_attention=True, use_boundary=False, use_spatial_weight=False, use_personalized_head=True, base_beta=0.0, fedprox_mu=0.0)),
                ("Standard FedAvg-GNN", dict(mode="fedavg", model_arch="fedtwin", use_graph=True, use_attention=False, use_boundary=False, use_spatial_weight=False, use_personalized_head=False, base_beta=1.0, fedprox_mu=0.0)),
                ("FedTwin-STGNN (Proposed)", dict(mode="fedtwin", model_arch="fedtwin", use_graph=True, use_attention=True, use_boundary=True, use_spatial_weight=True, use_personalized_head=True, base_beta=0.40, fedprox_mu=0.001)),
            ]:
                res, preds_cpu, _, _ = train_variant_q1(
                    name=f"ColdStart-Z{target_z}-{pct_label}%-{tag}",
                    staged=staged_25,
                    routing_tables=routing_tables,
                    device=device,
                    rounds=10,
                    zone_train_fractions=fracs,
                    seed=42,
                    **kw,
                )
                zm = compute_regression_metrics(preds_cpu[:, g_target, :], y_te_z)
                row[tag] = {
                    "target_zone_MAE": zm["MAE"],
                    "target_zone_RMSE": zm["RMSE"],
                    "target_zone_MAPE_pct": zm["MAPE_pct"],
                    "city_MAE": res["MAE"],
                }
            cold_start_results.append(row)
            print(
                f"  Cold RSU-{target_z} ({pct_label}% data) | "
                f"Local={row['Local-Only ST-GNN']['target_zone_MAE']:.3f} vs "
                f"FedAvg={row['Standard FedAvg-GNN']['target_zone_MAE']:.3f} vs "
                f"FedTwin={row['FedTwin-STGNN (Proposed)']['target_zone_MAE']:.3f}",
                flush=True,
            )

    # =========================================================================
    # EXPERIMENT 3: Cross-Zone Incident Spillback Evaluation (Day 5, 13:30-16:00)
    # =========================================================================
    print("\n=== [Q1 Exp 3] Cross-Zone Boundary Incident Spillback (Day 5, Z0<->Z4 Corridor) ===", flush=True)
    staged_d5 = stage_day5_for_eval(
        day5_feats=day5["node_features"],
        day5_mask=day5["iov_observation_masks"][1],  # 25% IoV
        day5_ts=day5["timestamps_min"],
        node_zone=node_zone,
        norm_stats=staged_25["norm_stats"],
        routing_tables=routing_tables,
        device=device,
    )
    aff_nodes = day5["affected_nodes"]
    # Boundary nodes belonging to Z0 or Z4 among cross-zone nodes
    bnd_z04_set = set()
    for z_dst in (0, 4):
        for zu, _, v_loc in routing_tables["cross_by_dst_zone"][z_dst]:
            if zu in (0, 4):
                g_v = int(routing_tables["subgraphs"][z_dst]["global_nodes"][v_loc])
                bnd_z04_set.add(g_v)
    aff_bnd_nodes = np.array(sorted(set(aff_nodes.tolist()) | bnd_z04_set), dtype=np.int64)
    bnd_only_nodes = np.array(sorted(bnd_z04_set), dtype=np.int64)

    # Windows whose target horizons fall inside 13:30-16:00 (step 162..192 -> w = t - 12 => [150, 180))
    w_s = max(0, int(day5["incident_step_start"]) - 12)
    w_e = min(staged_d5["y_te_full"].shape[0], int(day5["incident_step_end"]) - 12)
    y_d5_full = staged_d5["y_te_full"]

    spillback_results = []
    for m_name, use_bnd in [
        ("Local-Only ST-GNN", False),
        ("Standard FedAvg-GNN", False),
        ("FedTwin w/o Boundary", False),
        ("FedTwin-STGNN (Proposed)", True),
    ]:
        z_models = instantiate_zone_models(seed42_states[m_name], use_boundary=use_bnd, device=device)
        bnd_d5 = (
            build_round_boundary_cache_gpu("x_te", staged_d5, z_models, routing_tables, 8, device)
            if use_bnd
            else None
        )
        m_full, preds_d5, _ = evaluate_zones_gpu("x_te", "y_te", staged_d5, z_models, routing_tables, device, bnd_cache=bnd_d5)
        m_corridor = compute_regression_metrics(preds_d5[w_s:w_e][:, aff_nodes, :], y_d5_full[w_s:w_e][:, aff_nodes, :])
        m_bnd_only = compute_regression_metrics(preds_d5[w_s:w_e][:, bnd_only_nodes, :], y_d5_full[w_s:w_e][:, bnd_only_nodes, :])
        spillback_results.append({
            "model": m_name,
            "day5_city_MAE": m_full["MAE"],
            "day5_city_RMSE": m_full["RMSE"],
            "corridor_spillback_MAE": m_corridor["MAE"],
            "corridor_spillback_RMSE": m_corridor["RMSE"],
            "corridor_spillback_MAPE_pct": m_corridor["MAPE_pct"],
            "boundary_nodes_MAE": m_bnd_only["MAE"],
            "boundary_nodes_RMSE": m_bnd_only["RMSE"],
            "num_affected_nodes": int(len(aff_nodes)),
            "num_boundary_nodes_z04": int(len(bnd_only_nodes)),
        })
        print(
            f"  {m_name:25s} | City={m_full['MAE']:.3f} | Spillback Corridor={m_corridor['MAE']:.3f} (RMSE={m_corridor['RMSE']:.3f}) | "
            f"Border Nodes={m_bnd_only['MAE']:.3f}",
            flush=True,
        )

    # =========================================================================
    # EXPERIMENT 4: V2I Packet Loss, RSU Straggler Dropout & C-V2X Latency Budget
    # =========================================================================
    print("\n=== [Q1 Exp 4] V2I Packet Loss, RSU Straggler Dropout & C-V2X Latency ===", flush=True)
    fedtwin_z_models = instantiate_zone_models(seed42_states["FedTwin-STGNN (Proposed)"], use_boundary=True, device=device)
    packet_loss_results = []
    for p_loss in [0.0, 0.10, 0.25, 0.40]:
        mc_draws = 1 if p_loss == 0.0 else 5
        d4_maes, d5_corr_maes = [], []
        for mc in range(mc_draws):
            rng_pkt = np.random.default_rng(1000 + int(p_loss * 100) + mc)
            c_d4 = build_packet_loss_boundary_cache("x_te", staged_25, fedtwin_z_models, routing_tables, 8, device, p_loss, rng_pkt)
            m4, _, _ = evaluate_zones_gpu("x_te", "y_te", staged_25, fedtwin_z_models, routing_tables, device, bnd_cache=c_d4)
            d4_maes.append(m4["MAE"])

            c_d5 = build_packet_loss_boundary_cache("x_te", staged_d5, fedtwin_z_models, routing_tables, 8, device, p_loss, rng_pkt)
            _, p5, _ = evaluate_zones_gpu("x_te", "y_te", staged_d5, fedtwin_z_models, routing_tables, device, bnd_cache=c_d5)
            m5 = compute_regression_metrics(p5[w_s:w_e][:, aff_nodes, :], y_d5_full[w_s:w_e][:, aff_nodes, :])
            d5_corr_maes.append(m5["MAE"])

        packet_loss_results.append({
            "packet_loss_pct": int(round(p_loss * 100)),
            "day4_city_MAE": round(float(np.mean(d4_maes)), 3),
            "day5_corridor_MAE": round(float(np.mean(d5_corr_maes)), 3),
        })
        print(
            f"  V2I Packet Loss={int(p_loss*100):2d}% -> Day4 City MAE={np.mean(d4_maes):.3f} | "
            f"Day5 Incident Corridor MAE={np.mean(d5_corr_maes):.3f}",
            flush=True,
        )

    res_drop30, _, _, _ = train_variant_q1(
        name="FedTwin-RSU-Dropout-30%",
        mode="fedtwin",
        staged=staged_25,
        routing_tables=routing_tables,
        device=device,
        model_arch="fedtwin",
        rounds=10,
        use_graph=True,
        use_attention=True,
        use_boundary=True,
        use_spatial_weight=True,
        use_personalized_head=True,
        base_beta=0.40,
        fedprox_mu=0.001,
        rsu_dropout_prob=0.30,
        seed=42,
    )
    print(
        f"  RSU Straggler Dropout (30%/round) -> MAE={res_drop30['MAE']:.3f}, RMSE={res_drop30['RMSE']:.3f}, "
        f"Comm={res_drop30['comm_overhead_mb']} MB",
        flush=True,
    )

    num_bnd_total = sum(sg["num_boundary_nodes"] for sg in routing_tables["subgraphs"].values())
    bnd_bytes_per_step = num_bnd_total * 8 * 4
    shared_bytes_per_round = seed_runs["FedTwin-STGNN (Proposed)"][0]["shared_params"] * 4
    # Analytical 5G NR / C-V2X PC5 & Fiber RSU-MEC timing (ms)
    latency_budget = {
        "control_cycle_ms": 300000.0,
        "boundary_payload_bytes_per_step": int(bnd_bytes_per_step),
        "boundary_payload_kb_per_step": round(bnd_bytes_per_step / 1024.0, 3),
        "model_shared_payload_kb_per_rsu": round(shared_bytes_per_round / 1024.0, 2),
        "breakdown_ms": {
            "v2i_cam_bsm_beacon_uplink_pc5": 15.0,
            "rsu_temporal_encoding_edge_gpu": 1.2,
            "rsu_to_rsu_boundary_sync_backhaul": 8.5,
            "rsu_gat_inference_gpu_ms": seed_runs["FedTwin-STGNN (Proposed)"][0]["inference_ms_per_window"],
            "eco_routing_dijkstra_3241_edges": 4.2,
        },
    }
    e2e_ms = round(sum(latency_budget["breakdown_ms"].values()), 2)
    latency_budget["total_e2e_inference_cycle_ms"] = e2e_ms
    latency_budget["cycle_utilization_pct"] = round(100.0 * e2e_ms / 300000.0, 4)

    out_dir = Path("/content") if Path("/content").exists() else Path("outputs/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase5_q1_stress_results.json"
    payload = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "total_runtime_seconds": round(time.perf_counter() - t_all0, 2),
        "seeds": seeds,
        "multiseed_benchmark_25pct": multiseed_summary,
        "cold_start_new_rsu": cold_start_results,
        "cross_zone_incident_spillback_day5": spillback_results,
        "v2i_packet_loss_resilience": packet_loss_results,
        "rsu_dropout_30pct": {
            "MAE": res_drop30["MAE"],
            "RMSE": res_drop30["RMSE"],
            "MAPE_pct": res_drop30["MAPE_pct"],
            "comm_overhead_mb": res_drop30["comm_overhead_mb"],
        },
        "cv2x_latency_budget": latency_budget,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[OK] Phase 5 Q1 Stress Suite finished in {payload['total_runtime_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

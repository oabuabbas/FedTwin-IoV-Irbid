"""Phase 4 Q1 GPU Benchmark & Checkpoint Export for FedTwin-STGNN on Irbid Al-Qasabah."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def locate_file(filename: str) -> Path:
    """Locate processed bundle in Colab (/content), Kaggle, or local workspace."""
    candidates = [
        Path("/content") / filename,
        Path("data/processed") / filename,
        Path("../data/processed") / filename,
    ]
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        candidates.extend(kaggle_in.rglob(filename))
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing required input file: {filename}")


def build_sparse_iov_tensor(
    raw_feats: np.ndarray,
    obs_mask: np.ndarray,
    timestamps_min: np.ndarray,
    node_zone: np.ndarray,
    train_end: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Causal forward-fill sparse IoV telemetry and append mask + cyclical time features -> (T, N, 7)."""
    t_len, n_nodes, _ = raw_feats.shape
    filled = np.zeros_like(raw_feats, dtype=np.float32)

    zone_priors = np.zeros((int(node_zone.max()) + 1, 4), dtype=np.float32)
    for z in range(zone_priors.shape[0]):
        z_mask = node_zone == z
        z_obs = obs_mask[:train_end, z_mask]
        if z_obs.any():
            for ch in range(4):
                vals = raw_feats[:train_end, z_mask, ch][z_obs]
                zone_priors[z, ch] = float(vals.mean())
        else:
            zone_priors[z] = raw_feats[:train_end, z_mask].mean(axis=(0, 1))

    current = zone_priors[node_zone].copy()
    for t in range(t_len):
        m = obs_mask[t]
        current[m] = raw_feats[t, m]
        filled[t] = current

    train_vals = filled[:train_end]
    f_mean = train_vals.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    f_std = np.maximum(train_vals.std(axis=(0, 1), keepdims=True), 1e-4).astype(np.float32)
    norm_traffic = (filled - f_mean) / f_std

    tod_rad = 2.0 * math.pi * ((timestamps_min % 1440).astype(np.float32) / 1440.0)
    sin_tod = np.broadcast_to(np.sin(tod_rad)[:, None, None], (t_len, n_nodes, 1))
    cos_tod = np.broadcast_to(np.cos(tod_rad)[:, None, None], (t_len, n_nodes, 1))
    mask_ch = obs_mask.astype(np.float32)[..., None]

    x_full = np.concatenate([norm_traffic, mask_ch, sin_tod, cos_tod], axis=-1).astype(np.float32)
    norm_stats = {
        "y_mean": float(f_mean[0, 0, 0]),
        "y_std": float(f_std[0, 0, 0]),
        "f_mean": f_mean.squeeze().tolist(),
        "f_std": f_std.squeeze().tolist(),
        "zone_priors": zone_priors.tolist(),
    }
    return torch.from_numpy(x_full), torch.from_numpy(raw_feats[:, :, 0].astype(np.float32)), norm_stats


def make_sliding_windows(
    x_full: torch.Tensor,
    y_speed: torch.Tensor,
    obs_mask: torch.Tensor,
    t_start: int,
    t_end: int,
    p_hist: int = 12,
    h_pred: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build non-leaking sliding windows inside [t_start, t_end)."""
    xs, ys, ms = [], [], []
    for t in range(t_start + p_hist, t_end - h_pred + 1):
        xs.append(x_full[t - p_hist : t].permute(1, 0, 2))
        ys.append(y_speed[t : t + h_pred].permute(1, 0))
        ms.append(obs_mask[t : t + h_pred].permute(1, 0))
    return torch.stack(xs), torch.stack(ys), torch.stack(ms)


class BatchedGraphAttentionLayer(nn.Module):
    """Pure-PyTorch batched graph attention / message passing over (B, N, D)."""

    def __init__(self, hidden_dim: int, use_attention: bool = True):
        super().__init__()
        self.use_attention = use_attention
        self.w_msg = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_self = nn.Linear(hidden_dim, hidden_dim)
        if use_attention:
            self.att_src = nn.Parameter(torch.empty(hidden_dim))
            self.att_dst = nn.Parameter(torch.empty(hidden_dim))
            nn.init.xavier_uniform_(self.att_src.unsqueeze(0))
            nn.init.xavier_uniform_(self.att_dst.unsqueeze(0))
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        b_sz, n_nodes, _ = h.shape
        wh = self.w_msg(h)
        agg = torch.zeros_like(wh)

        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            if self.use_attention:
                e_src = (wh[:, src, :] * self.att_src).sum(dim=-1)
                e_dst = (wh[:, dst, :] * self.att_dst).sum(dim=-1)
                scores = torch.clamp(F.leaky_relu(e_src + e_dst, negative_slope=0.2), -10.0, 10.0)
                exp_s = torch.exp(scores)
                denom = torch.zeros((b_sz, n_nodes), device=h.device, dtype=h.dtype)
                denom.index_add_(1, dst, exp_s)
                alpha = exp_s / (denom[:, dst] + 1e-6)
                agg.index_add_(1, dst, wh[:, src, :] * alpha.unsqueeze(-1))
            else:
                agg.index_add_(1, dst, wh[:, src, :])
                deg = torch.bincount(dst, minlength=n_nodes).clamp(min=1).view(1, n_nodes, 1).to(h.dtype)
                agg = agg / deg

        return self.norm(h + F.gelu(self.w_self(h) + agg))


class FedTwinSTGNN(nn.Module):
    """Residual Spatio-Temporal GNN with supervised boundary bottleneck and gated fusion."""

    def __init__(
        self,
        in_feats: int = 7,
        hidden_dim: int = 32,
        pred_horizon: int = 4,
        boundary_dim: int = 8,
        use_graph: bool = True,
        use_attention: bool = True,
        use_boundary: bool = True,
    ):
        super().__init__()
        self.use_graph = use_graph
        self.use_boundary = use_boundary
        self.hidden_dim = hidden_dim
        self.boundary_dim = boundary_dim

        self.gru = nn.GRU(input_size=in_feats, hidden_size=hidden_dim, batch_first=True)
        if use_graph:
            self.gat1 = BatchedGraphAttentionLayer(hidden_dim, use_attention=use_attention)
        if use_boundary:
            self.bnd_enc = nn.Linear(hidden_dim, boundary_dim)
            self.bnd_fuse = nn.Linear(boundary_dim, hidden_dim)
            self.bnd_aux = nn.Linear(boundary_dim, pred_horizon)
            self.bnd_gate = nn.Parameter(torch.tensor(-1.5))
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, pred_horizon),
        )

    def encode_temporal(self, x_seq: torch.Tensor) -> torch.Tensor:
        b_sz, n_nodes, p_len, f_dim = x_seq.shape
        flat = x_seq.reshape(b_sz * n_nodes, p_len, f_dim)
        self.gru.flatten_parameters()
        _, h_last = self.gru(flat)
        return h_last.squeeze(0).reshape(b_sz, n_nodes, self.hidden_dim)

    def compress_boundary(self, h_temp: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.bnd_enc(h_temp))

    def forward_with_aux(
        self,
        x_seq: torch.Tensor,
        edge_index: torch.Tensor,
        bnd_ctx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h_temp = self.encode_temporal(x_seq)
        last_norm_speed = x_seq[:, :, -1, 0].unsqueeze(-1)
        aux_pred = None
        h = h_temp
        if self.use_boundary:
            c_local = self.compress_boundary(h_temp)
            aux_pred = last_norm_speed + self.bnd_aux(c_local)
            if bnd_ctx is not None:
                h = h + torch.sigmoid(self.bnd_gate) * F.gelu(self.bnd_fuse(bnd_ctx))
        if self.use_graph:
            h = self.gat1(h, edge_index)
        return last_norm_speed + self.head(h), aux_pred

    def forward(
        self,
        x_seq: torch.Tensor,
        edge_index: torch.Tensor,
        bnd_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pred, _ = self.forward_with_aux(x_seq, edge_index, bnd_ctx=bnd_ctx)
        return pred


def is_personalized_param(param_name: str, personalized_head: bool) -> bool:
    """Keep prediction head + spatial LayerNorm local per RSU (FedPer + FedBN) when enabled."""
    if not personalized_head:
        return False
    return param_name.startswith("head.") or param_name.startswith("gat1.norm.")


def compute_regression_metrics(pred_kph: torch.Tensor, target_kph: torch.Tensor) -> dict[str, Any]:
    """Compute overall and per-horizon MAE, RMSE, MAPE%."""
    err = pred_kph - target_kph
    mae = float(err.abs().mean())
    rmse = float(torch.sqrt((err ** 2).mean()))
    mape = float((err.abs() / target_kph.abs().clamp(min=2.0)).mean() * 100.0)
    horizon_mae = [round(float(err[:, :, h].abs().mean()), 3) for h in range(pred_kph.shape[-1])]
    horizon_rmse = [round(float(torch.sqrt((err[:, :, h] ** 2).mean())), 3) for h in range(pred_kph.shape[-1])]
    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "MAPE_pct": round(mape, 2),
        "horizon_MAE": horizon_mae,
        "horizon_RMSE": horizon_rmse,
    }


def build_boundary_routing_tables(
    node_zone: np.ndarray,
    edge_index: np.ndarray,
    num_zones: int,
) -> dict[str, Any]:
    """Precompute local subgraphs and cross-zone boundary sender/receiver mappings."""
    n_nodes = len(node_zone)
    src, dst = edge_index[0], edge_index[1]
    subgraphs = {}
    global_to_local_all = np.zeros(n_nodes, dtype=np.int64)

    for z in range(num_zones):
        g_nodes = np.where(node_zone == z)[0]
        g2l = np.full(n_nodes, -1, dtype=np.int64)
        g2l[g_nodes] = np.arange(len(g_nodes), dtype=np.int64)
        global_to_local_all[g_nodes] = np.arange(len(g_nodes), dtype=np.int64)

        internal_mask = (node_zone[src] == z) & (node_zone[dst] == z)
        local_edges = np.vstack([g2l[src[internal_mask]], g2l[dst[internal_mask]]])

        cross_in = (node_zone[src] != z) & (node_zone[dst] == z)
        cross_out = (node_zone[src] == z) & (node_zone[dst] != z)
        bnd_nodes_global = np.unique(np.concatenate([dst[cross_in], src[cross_out]]))

        subgraphs[z] = {
            "global_nodes": torch.tensor(g_nodes, dtype=torch.long),
            "local_edge_index": torch.tensor(local_edges, dtype=torch.long),
            "num_nodes": int(len(g_nodes)),
            "num_boundary_nodes": int(len(bnd_nodes_global)),
        }

    cross_mask = node_zone[src] != node_zone[dst]
    c_src, c_dst = src[cross_mask], dst[cross_mask]
    cross_by_dst_zone: dict[int, list[tuple[int, int, int]]] = {z: [] for z in range(num_zones)}
    for u, v in zip(c_src.tolist(), c_dst.tolist()):
        zv = int(node_zone[v])
        zu = int(node_zone[u])
        cross_by_dst_zone[zv].append((zu, int(global_to_local_all[u]), int(global_to_local_all[v])))

    return {
        "subgraphs": subgraphs,
        "cross_by_dst_zone": cross_by_dst_zone,
        "num_cross_edges": int(cross_mask.sum()),
    }


def stage_split_on_device(
    raw_feats: np.ndarray,
    obs_mask: np.ndarray,
    timestamps_min: np.ndarray,
    node_zone: np.ndarray,
    routing_tables: dict[str, Any],
    device: torch.device,
    train_end: int = 576,
    val_end: int = 864,
) -> dict[str, Any]:
    """Pre-stage per-zone Train/Val/Test tensors once on GPU VRAM."""
    x_full, y_speed, norm_stats = build_sparse_iov_tensor(
        raw_feats, obs_mask, timestamps_min, node_zone, train_end
    )
    y_mean, y_std = norm_stats["y_mean"], norm_stats["y_std"]
    mask_t = torch.from_numpy(obs_mask)
    x_tr, y_tr, m_tr = make_sliding_windows(x_full, y_speed, mask_t, 0, train_end, 12, 4)
    x_va, y_va, _ = make_sliding_windows(x_full, y_speed, mask_t, train_end, val_end, 12, 4)
    x_te, y_te, _ = make_sliding_windows(x_full, y_speed, mask_t, val_end, raw_feats.shape[0], 12, 4)

    subgraphs = routing_tables["subgraphs"]
    num_zones = len(subgraphs)
    zones_gpu: dict[int, dict[str, torch.Tensor]] = {}
    for z in range(num_zones):
        g_cpu = subgraphs[z]["global_nodes"]
        zones_gpu[z] = {
            "g_cpu": g_cpu,
            "e_z": subgraphs[z]["local_edge_index"].to(device),
            "x_tr": x_tr[:, g_cpu].to(device),
            "y_tr_norm": ((y_tr[:, g_cpu] - y_mean) / y_std).to(device),
            "m_tr": m_tr[:, g_cpu].to(device),
            "x_va": x_va[:, g_cpu].to(device),
            "y_va": y_va[:, g_cpu].to(device),
            "x_te": x_te[:, g_cpu].to(device),
            "y_te": y_te[:, g_cpu].to(device),
        }

    return {
        "zones": zones_gpu,
        "x_tr_full": x_tr,
        "y_tr_full": y_tr,
        "m_tr_full": m_tr,
        "x_va_full": x_va,
        "y_va_full": y_va,
        "x_te_full": x_te,
        "y_te_full": y_te,
        "norm_stats": norm_stats,
        "y_mean": y_mean,
        "y_std": y_std,
        "num_train": len(x_tr),
        "num_val": len(x_va),
        "num_test": len(x_te),
    }


def build_round_boundary_cache_gpu(
    split_key_x: str,
    staged: dict[str, Any],
    zone_models: dict[int, nn.Module],
    routing_tables: dict[str, Any],
    boundary_dim: int,
    device: torch.device,
    dp_sigma: float = 0.0,
) -> dict[int, torch.Tensor]:
    """Exchange compressed cross-zone boundary embeddings ONCE per round directly on GPU VRAM."""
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
            xb_sel = zones_gpu[z][split_key_x][:, u_idx]
            h_u = zone_models[z].encode_temporal(xb_sel)
            c_u = zone_models[z].compress_boundary(h_u)
            if dp_sigma > 0.0:
                c_u = c_u + dp_sigma * torch.randn_like(c_u)
        for pos, u_loc in enumerate(u_locs):
            zone_bnd_embeds[z][u_loc] = c_u[:, pos, :]

    cache: dict[int, torch.Tensor] = {}
    for z in range(num_zones):
        n_z = subgraphs[z]["num_nodes"]
        ctx = torch.zeros((w_count, n_z, boundary_dim), device=device, dtype=torch.float32)
        links = cross_by_dst[z]
        if links:
            deg = torch.zeros((1, n_z, 1), device=device, dtype=torch.float32)
            for zu, u_loc, v_loc in links:
                ctx[:, v_loc, :] += zone_bnd_embeds[zu][u_loc]
                deg[0, v_loc, 0] += 1.0
            ctx = ctx / deg.clamp(min=1.0)
        cache[z] = ctx
    return cache


def aggregate_federated_weights(
    local_states: list[dict],
    weights: list[float],
    personalized_head: bool = False,
    blend_beta: float = 1.0,
) -> list[dict]:
    """Adaptive personalized blending (FedALA + FedPer/FedBN) of shared backbone parameters."""
    total_w = max(sum(weights), 1e-8)
    norm_w = [w / total_w for w in weights]
    num_zones = len(local_states)

    global_shared: dict[str, torch.Tensor] = {}
    for key in local_states[0].keys():
        if is_personalized_param(key, personalized_head):
            continue
        global_shared[key] = sum(norm_w[i] * local_states[i][key] for i in range(num_zones))

    updated_states = []
    for z in range(num_zones):
        st = copy.deepcopy(local_states[z])
        for key, g_val in global_shared.items():
            if blend_beta >= 1.0:
                st[key] = g_val.clone()
            else:
                st[key] = (1.0 - blend_beta) * local_states[z][key] + blend_beta * g_val
        updated_states.append(st)
    return updated_states


def evaluate_zones_gpu(
    split_key_x: str,
    split_key_y: str,
    staged: dict[str, Any],
    zone_models: dict[int, nn.Module],
    routing_tables: dict[str, Any],
    device: torch.device,
    bnd_cache: dict[int, torch.Tensor] | None = None,
    batch_size: int = 128,
    focus_zones: list[int] | None = None,
) -> tuple[dict[str, Any], torch.Tensor, float]:
    """Evaluate zone models on GPU-staged split and return metrics, (W, N, H) km/h preds, latency."""
    subgraphs = routing_tables["subgraphs"]
    zones_gpu = staged["zones"]
    y_mean, y_std = staged["y_mean"], staged["y_std"]
    w_count = zones_gpu[0][split_key_x].shape[0]
    n_nodes = sum(sg["num_nodes"] for sg in subgraphs.values())
    h_pred = zones_gpu[0][split_key_y].shape[-1]

    preds_gpu = torch.zeros((w_count, n_nodes, h_pred), device=device, dtype=torch.float32)
    targets_gpu = torch.zeros((w_count, n_nodes, h_pred), device=device, dtype=torch.float32)

    for m in zone_models.values():
        m.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        for z, zg in zones_gpu.items():
            g_dev = zg["g_cpu"].to(device)
            xz, yz, e_z = zg[split_key_x], zg[split_key_y], zg["e_z"]
            for start in range(0, w_count, batch_size):
                end = min(start + batch_size, w_count)
                b_ctx = bnd_cache[z][start:end] if bnd_cache is not None else None
                out_norm = zone_models[z](xz[start:end], e_z, bnd_ctx=b_ctx)
                preds_gpu[start:end, g_dev, :] = out_norm * y_std + y_mean
                targets_gpu[start:end, g_dev, :] = yz[start:end]

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(w_count, 1)
    metrics = compute_regression_metrics(preds_gpu, targets_gpu)
    if focus_zones:
        f_idx = torch.cat([zones_gpu[z]["g_cpu"] for z in focus_zones]).to(device)
        f_metrics = compute_regression_metrics(preds_gpu[:, f_idx, :], targets_gpu[:, f_idx, :])
        metrics["focus_zones_MAE"] = f_metrics["MAE"]
        metrics["focus_zones_RMSE"] = f_metrics["RMSE"]
        metrics["focus_zones_MAPE_pct"] = f_metrics["MAPE_pct"]
    return metrics, preds_gpu.cpu(), round(elapsed_ms, 3)


def train_federated_variant(
    name: str,
    mode: str,
    staged: dict[str, Any],
    routing_tables: dict[str, Any],
    device: torch.device,
    rounds: int = 12,
    local_epochs: int = 2,
    batch_size: int = 128,
    lr: float = 5e-3,
    use_graph: bool = True,
    use_attention: bool = True,
    use_boundary: bool = True,
    use_spatial_weight: bool = True,
    use_personalized_head: bool = True,
    blend_beta: float = 0.40,
    fedprox_mu: float = 0.001,
    dp_sigma: float = 0.0,
    focus_zones: list[int] | None = None,
    seed: int = 42,
) -> tuple[dict[str, Any], torch.Tensor, dict[int, dict[str, Any]]]:
    """Train one federated/local variant on GPU and return metrics, Day 4 preds, and best state dicts."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    subgraphs = routing_tables["subgraphs"]
    zones_gpu = staged["zones"]
    num_zones = len(subgraphs)
    n_total = sum(sg["num_nodes"] for sg in subgraphs.values())
    total_bnd = max(sum(sg["num_boundary_nodes"] for sg in subgraphs.values()), 1)
    boundary_dim = 8
    n_train = staged["num_train"]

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

    val_mae_curve: list[float] = []
    best_val_mae = float("inf")
    best_zone_states = copy.deepcopy({z: m.state_dict() for z, m in zone_models.items()})

    t_start_train = time.perf_counter()
    for _ in range(rounds):
        bnd_cache_train = (
            build_round_boundary_cache_gpu(
                "x_tr", staged, zone_models, routing_tables, boundary_dim, device, dp_sigma=dp_sigma
            )
            if use_boundary
            else None
        )

        local_states, zone_weights = [], []
        perm = torch.randperm(n_train, device=device)

        for z in range(num_zones):
            sg = subgraphs[z]
            zg = zones_gpu[z]
            m = zone_models[z]
            m.train()
            opt = optimizers[z]
            ref_st = zone_ref_states[z]
            e_z = zg["e_z"]

            for _ in range(local_epochs):
                for s_i in range(0, n_train, batch_size):
                    idx = perm[s_i : s_i + batch_size]
                    xb_z = zg["x_tr"][idx]
                    yb_norm = zg["y_tr_norm"][idx]
                    mb = zg["m_tr"][idx]
                    b_ctx = bnd_cache_train[z][idx] if bnd_cache_train is not None else None

                    pred_norm, aux_pred = m.forward_with_aux(xb_z, e_z, bnd_ctx=b_ctx)
                    loss = F.smooth_l1_loss(pred_norm[mb], yb_norm[mb], beta=0.5) if mb.any() else F.smooth_l1_loss(pred_norm, yb_norm, beta=0.5)
                    if aux_pred is not None:
                        loss_aux = F.smooth_l1_loss(aux_pred[mb], yb_norm[mb], beta=0.5) if mb.any() else F.smooth_l1_loss(aux_pred, yb_norm, beta=0.5)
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
            w_z = (
                0.7 * (sg["num_nodes"] / n_total) + 0.3 * (sg["num_boundary_nodes"] / total_bnd)
                if use_spatial_weight
                else (sg["num_nodes"] / n_total)
            )
            zone_weights.append(w_z)

        if mode != "local_only":
            eff_beta = blend_beta if use_personalized_head else 1.0
            updated_states = aggregate_federated_weights(
                local_states, zone_weights, personalized_head=use_personalized_head, blend_beta=eff_beta
            )
            for z in range(num_zones):
                zone_models[z].load_state_dict(updated_states[z])
                zone_ref_states[z] = copy.deepcopy(updated_states[z])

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
        val_mae_curve.append(val_m["MAE"])
        if val_m["MAE"] < best_val_mae:
            best_val_mae = val_m["MAE"]
            best_zone_states = copy.deepcopy({z: m.state_dict() for z, m in zone_models.items()})

    for z in range(num_zones):
        zone_models[z].load_state_dict(best_zone_states[z])
    train_sec = time.perf_counter() - t_start_train

    bnd_cache_test = (
        build_round_boundary_cache_gpu(
            "x_te", staged, zone_models, routing_tables, boundary_dim, device, dp_sigma=dp_sigma
        )
        if use_boundary
        else None
    )
    test_metrics, test_preds, inf_ms = evaluate_zones_gpu(
        "x_te", "y_te", staged, zone_models, routing_tables, device,
        bnd_cache=bnd_cache_test, batch_size=batch_size, focus_zones=focus_zones,
    )

    if mode == "local_only":
        comm_mb = 0.0
    else:
        model_comm_mb = (2.0 * rounds * num_zones * shared_params * 4.0) / 1e6
        bnd_comm_mb = (
            (rounds * n_train * routing_tables["num_cross_edges"] * boundary_dim * 4.0) / 1e6
            if use_boundary
            else 0.0
        )
        comm_mb = round(model_comm_mb + bnd_comm_mb, 3)

    result = {
        "name": name,
        "num_params": num_params,
        "shared_params": shared_params,
        "train_seconds": round(train_sec, 2),
        "inference_ms_per_window": inf_ms,
        "comm_overhead_mb": comm_mb,
        "best_val_MAE": round(best_val_mae, 3),
        "val_mae_curve": val_mae_curve,
        **test_metrics,
    }
    cpu_states = {z: {k: v.cpu() for k, v in st.items()} for z, st in best_zone_states.items()}
    return result, test_preds, cpu_states


def train_centralized_upper_bound(
    edge_index: torch.Tensor,
    staged: dict[str, Any],
    device: torch.device,
    epochs: int = 16,
    batch_size: int = 64,
    lr: float = 5e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Centralized ST-GNN on full 2,480-node graph (upper-bound reference without privacy)."""
    torch.manual_seed(seed)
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
    val_curve = []
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tr))
        for s_i in range(0, len(perm), batch_size):
            idx = perm[s_i : s_i + batch_size]
            xb = x_tr[idx].to(device)
            yb = y_tr_norm[idx].to(device)
            mb = m_tr[idx].to(device)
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
                out = model(x_va[s_i : s_i + batch_size].to(device), e_full)
                vp.append(out.cpu() * y_std + y_mean)
        val_m = compute_regression_metrics(torch.cat(vp, dim=0), y_va)
        val_curve.append(val_m["MAE"])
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
            out = model(x_te[s_i : s_i + batch_size].to(device), e_full)
            tp.append(out.cpu() * y_std + y_mean)
    if device.type == "cuda":
        torch.cuda.synchronize()
    inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(len(x_te), 1)
    test_m = compute_regression_metrics(torch.cat(tp, dim=0), y_te)

    raw_v2i_telemetry_mb = round((2 * 45000 * 100 * 32) / 1e6, 2)
    return {
        "name": "Centralized ST-GNN",
        "num_params": sum(p.numel() for p in model.parameters()),
        "train_seconds": round(train_sec, 2),
        "inference_ms_per_window": round(inf_ms, 3),
        "comm_overhead_mb": raw_v2i_telemetry_mb,
        "best_val_MAE": round(best_val, 3),
        "val_mae_curve": val_curve,
        **test_m,
    }


def main() -> None:
    t_all0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ENV] PyTorch={torch.__version__} | Device={device}", flush=True)
    if device.type == "cuda":
        print(f"[ENV] GPU={torch.cuda.get_device_name(0)}", flush=True)

    fed = np.load(locate_file("irbid_qasabah_fedgraph.npz"))
    cloud = np.load(locate_file("irbid_qasabah_cloud_4d.npz"))
    with open(locate_file("irbid_qasabah_metadata.json"), "r", encoding="utf-8") as f:
        metadata = json.load(f)

    node_zone = fed["node_zone"]
    edge_index_np = fed["edge_index"]
    edge_index = torch.tensor(edge_index_np, dtype=torch.long)
    num_zones = int(metadata["num_zones"])
    routing_tables = build_boundary_routing_tables(node_zone, edge_index_np, num_zones)

    raw_feats = cloud["node_features"]
    iov_masks_all = cloud["iov_observation_masks"]
    pen_rates = cloud["penetration_rates"]
    timestamps_min = cloud["timestamps_min"]

    staged_25 = stage_split_on_device(
        raw_feats, iov_masks_all[1], timestamps_min, node_zone, routing_tables, device
    )

    print("\n=== [Experiment 1] Main Q1 Benchmark @ 25% IoV Penetration ===", flush=True)
    x_te, y_te = staged_25["x_te_full"], staged_25["y_te_full"]
    y_mean, y_std = staged_25["y_mean"], staged_25["y_std"]
    last_speed = (x_te[:, :, -1, 0] * y_std + y_mean).unsqueeze(-1).expand_as(y_te)
    persistence_res = {
        "name": "Persistence (Last IoV)",
        "num_params": 0,
        "train_seconds": 0.0,
        "inference_ms_per_window": 0.05,
        "comm_overhead_mb": 0.0,
        **compute_regression_metrics(last_speed, y_te),
    }
    print(f"  Persistence              -> MAE={persistence_res['MAE']}, RMSE={persistence_res['RMSE']}, MAPE={persistence_res['MAPE_pct']}%", flush=True)

    centralized_res = train_centralized_upper_bound(edge_index, staged_25, device, epochs=16)
    print(f"  Centralized ST-GNN       -> MAE={centralized_res['MAE']}, RMSE={centralized_res['RMSE']}, MAPE={centralized_res['MAPE_pct']}% | Comm={centralized_res['comm_overhead_mb']} MB | {centralized_res['train_seconds']}s", flush=True)

    variant_configs = [
        ("Local-Only ST-GNN", dict(mode="local_only", use_graph=True, use_attention=True, use_boundary=False, use_spatial_weight=False, use_personalized_head=True, blend_beta=0.0, fedprox_mu=0.0)),
        ("FedGRU (No Graph)", dict(mode="fedavg", use_graph=False, use_attention=False, use_boundary=False, use_spatial_weight=False, use_personalized_head=False, blend_beta=1.0, fedprox_mu=0.0)),
        ("Standard FedAvg-GNN", dict(mode="fedavg", use_graph=True, use_attention=False, use_boundary=False, use_spatial_weight=False, use_personalized_head=False, blend_beta=1.0, fedprox_mu=0.0)),
        ("FedTwin-STGNN (Proposed)", dict(mode="fedtwin", use_graph=True, use_attention=True, use_boundary=True, use_spatial_weight=True, use_personalized_head=True, blend_beta=0.40, fedprox_mu=0.001)),
    ]

    main_benchmark = [persistence_res, centralized_res]
    pred_day4 = None
    fedtwin_checkpoint_states = None
    for v_name, kw in variant_configs:
        res, preds, states = train_federated_variant(
            name=v_name, staged=staged_25, routing_tables=routing_tables, device=device, rounds=12, **kw
        )
        main_benchmark.append(res)
        if v_name == "FedTwin-STGNN (Proposed)":
            pred_day4 = preds.numpy()
            fedtwin_checkpoint_states = states
        print(
            f"  {v_name:24s} -> MAE={res['MAE']}, RMSE={res['RMSE']}, MAPE={res['MAPE_pct']}% | "
            f"Comm={res['comm_overhead_mb']} MB | Inf={res['inference_ms_per_window']} ms | {res['train_seconds']}s",
            flush=True,
        )

    print("\n=== [Experiment 2] Ablation Study ===", flush=True)
    fedtwin_full = main_benchmark[-1]
    ablation_configs = [
        ("w/o Boundary Exchange", dict(mode="fedtwin", use_graph=True, use_attention=True, use_boundary=False, use_spatial_weight=True, use_personalized_head=True, blend_beta=0.40, fedprox_mu=0.001)),
        ("w/o Personalized Head", dict(mode="fedtwin", use_graph=True, use_attention=True, use_boundary=True, use_spatial_weight=True, use_personalized_head=False, blend_beta=1.0, fedprox_mu=0.001)),
    ]
    ablation_results = [fedtwin_full, main_benchmark[3]]
    for a_name, kw in ablation_configs:
        res, _, _ = train_federated_variant(
            name=a_name, staged=staged_25, routing_tables=routing_tables, device=device, rounds=12, **kw
        )
        ablation_results.append(res)
        print(f"  {a_name:24s} -> MAE={res['MAE']}, RMSE={res['RMSE']}, MAPE={res['MAPE_pct']}% | {res['train_seconds']}s", flush=True)

    print("\n=== [Experiment 4] Privacy Noise Trade-off ===", flush=True)
    privacy_results = []
    for sig in [0.0, 0.01, 0.05, 0.10]:
        res, _, _ = train_federated_variant(
            name=f"FedTwin-DP(sigma={sig})",
            mode="fedtwin",
            staged=staged_25,
            routing_tables=routing_tables,
            device=device,
            rounds=10,
            use_graph=True,
            use_attention=True,
            use_boundary=True,
            use_spatial_weight=True,
            use_personalized_head=True,
            blend_beta=0.40,
            fedprox_mu=0.001,
            dp_sigma=sig,
        )
        privacy_results.append({"dp_sigma": sig, "MAE": res["MAE"], "RMSE": res["RMSE"], "MAPE_pct": res["MAPE_pct"]})
        print(f"  sigma={sig:<4} -> MAE={res['MAE']}, RMSE={res['RMSE']}, MAPE={res['MAPE_pct']}% | {res['train_seconds']}s", flush=True)

    n_tr_cnt, n_va_cnt, n_te_cnt = staged_25["num_train"], staged_25["num_val"], staged_25["num_test"]
    norm_stats_25 = staged_25["norm_stats"]
    del staged_25
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\n=== [Experiment 5] Sparse-Zone Sensor Outage (Zones 0 & 4 @ 5% IoV, Others @ 25%) ===", flush=True)
    outage_mask = iov_masks_all[1].copy()
    rng_out = np.random.default_rng(777)
    core_nodes = np.isin(node_zone, [0, 4])
    outage_mask[:, core_nodes] = iov_masks_all[0][:, core_nodes] & (
        rng_out.random((raw_feats.shape[0], int(core_nodes.sum()))) < 0.50
    )
    staged_outage = stage_split_on_device(
        raw_feats, outage_mask, timestamps_min, node_zone, routing_tables, device
    )
    outage_results = []
    for tag, kw in [
        ("Local-Only ST-GNN", dict(mode="local_only", use_graph=True, use_attention=True, use_boundary=False, use_spatial_weight=False, use_personalized_head=True, blend_beta=0.0, fedprox_mu=0.0)),
        ("Standard FedAvg-GNN", dict(mode="fedavg", use_graph=True, use_attention=False, use_boundary=False, use_spatial_weight=False, use_personalized_head=False, blend_beta=1.0, fedprox_mu=0.0)),
        ("FedTwin-STGNN (Proposed)", dict(mode="fedtwin", use_graph=True, use_attention=True, use_boundary=True, use_spatial_weight=True, use_personalized_head=True, blend_beta=0.40, fedprox_mu=0.001)),
    ]:
        res, _, _ = train_federated_variant(
            name=f"Outage-{tag}", staged=staged_outage, routing_tables=routing_tables, device=device,
            rounds=10, focus_zones=[0, 4], **kw
        )
        outage_results.append({
            "model": tag,
            "city_MAE": res["MAE"],
            "core_outage_MAE": res["focus_zones_MAE"],
            "core_outage_RMSE": res["focus_zones_RMSE"],
            "core_outage_MAPE_pct": res["focus_zones_MAPE_pct"],
        })
        print(
            f"  {tag:24s} -> City MAE={res['MAE']} | Core Outage (Z0+Z4) MAE={res['focus_zones_MAE']}, RMSE={res['focus_zones_RMSE']}",
            flush=True,
        )
    del staged_outage
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\n=== [Experiment 3] IoV Penetration Sensitivity (10%-100%) ===", flush=True)
    penetration_results = []
    for p_idx, pen in enumerate(pen_rates):
        pen_pct = int(round(float(pen) * 100))
        staged_p = stage_split_on_device(
            raw_feats, iov_masks_all[p_idx], timestamps_min, node_zone, routing_tables, device
        )
        row = {"penetration_pct": pen_pct}
        for tag, kw in [
            ("Local-Only", dict(mode="local_only", use_graph=True, use_attention=True, use_boundary=False, use_spatial_weight=False, use_personalized_head=True, blend_beta=0.0, fedprox_mu=0.0)),
            ("FedAvg-GNN", dict(mode="fedavg", use_graph=True, use_attention=False, use_boundary=False, use_spatial_weight=False, use_personalized_head=False, blend_beta=1.0, fedprox_mu=0.0)),
            ("FedTwin-STGNN", dict(mode="fedtwin", use_graph=True, use_attention=True, use_boundary=True, use_spatial_weight=True, use_personalized_head=True, blend_beta=0.40, fedprox_mu=0.001)),
        ]:
            res, _, _ = train_federated_variant(
                name=f"{tag}@{pen_pct}%", staged=staged_p, routing_tables=routing_tables, device=device, rounds=10, **kw
            )
            row[tag] = {"MAE": res["MAE"], "RMSE": res["RMSE"], "MAPE_pct": res["MAPE_pct"]}
        penetration_results.append(row)
        print(
            f"  IoV={pen_pct:3d}% | Local={row['Local-Only']['MAE']} | "
            f"FedAvg={row['FedAvg-GNN']['MAE']} | FedTwin={row['FedTwin-STGNN']['MAE']}",
            flush=True,
        )
        del staged_p
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_dir = Path("/content") if Path("/content").exists() else Path("outputs/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "phase3_benchmark_results.json"
    pred_path = out_dir / "pred_speeds_day4.npy"
    ckpt_path = out_dir / "fedtwin_stgnn_irbid.pt"

    payload = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "total_runtime_seconds": round(time.perf_counter() - t_all0, 2),
        "dataset_shape": list(raw_feats.shape),
        "split_windows": {"train": n_tr_cnt, "val": n_va_cnt, "test": n_te_cnt},
        "main_benchmark_25pct": main_benchmark,
        "ablation_study_25pct": ablation_results,
        "sensor_outage_transfer": outage_results,
        "penetration_sensitivity": penetration_results,
        "privacy_tradeoff": privacy_results,
    }
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    assert pred_day4 is not None and fedtwin_checkpoint_states is not None
    np.save(pred_path, pred_day4.astype(np.float32))
    torch.save(
        {
            "model_config": {
                "in_feats": 7,
                "hidden_dim": 32,
                "pred_horizon": 4,
                "boundary_dim": 8,
                "use_graph": True,
                "use_attention": True,
                "use_boundary": True,
            },
            "num_zones": num_zones,
            "norm_stats": norm_stats_25,
            "zone_state_dicts": fedtwin_checkpoint_states,
        },
        ckpt_path,
    )
    print(f"\n[OK] Finished all 5 experiments in {payload['total_runtime_seconds']}s -> {res_path} & {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()

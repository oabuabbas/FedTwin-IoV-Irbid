"""Q1 Deep Diagnostics: Exact Unit-Clipped Strong-DP Pareto Sweep, Per-RSU Spatial Fairness, Per-Horizon Audit, and Edge Hardware Footprint."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config  # noqa: E402
from src.phase1_gis.generate_maps import ZONE_PALETTE, configure_matplotlib_style  # noqa: E402
from src.phase3_federated.train_fedtwin_benchmark import (  # noqa: E402
    build_boundary_routing_tables,
    compute_regression_metrics,
    evaluate_zones_gpu,
    is_personalized_param,
    stage_split_on_device,
)
from src.phase5_q1_upgrades.train_q1_stress_suite import (  # noqa: E402
    instantiate_zone_models,
    stage_day5_for_eval,
)
from src.phase6_paper.compute_dp_and_sustainability import rdp_gaussian_to_dp  # noqa: E402


def build_unitclipped_dp_boundary_cache(
    split_key_x: str,
    staged: dict[str, Any],
    zone_models: dict[int, torch.nn.Module],
    routing_tables: dict[str, Any],
    boundary_dim: int,
    device: torch.device,
    dp_sigma: float,
    apply_unit_clip: bool,
    rng: np.random.Generator | None = None,
) -> dict[int, torch.Tensor]:
    """Compute cross-zone boundary vectors with optional Theorem 1 unit-norm L2 clipping + Gaussian noise."""
    subgraphs = routing_tables["subgraphs"]
    cross_by_dst = routing_tables["cross_by_dst_zone"]
    num_zones = len(subgraphs)
    zones_t = staged["zones"]
    w_count = zones_t[0][split_key_x].shape[0]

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
            h_u = zone_models[z].encode_temporal(zones_t[z][split_key_x][:, u_idx])
            c_u = zone_models[z].compress_boundary(h_u)  # (W, U, d_c)
            if apply_unit_clip:
                norms = c_u.norm(dim=-1, keepdim=True).clamp(min=1.0)
                c_u = c_u / norms
            if dp_sigma > 0.0:
                if rng is not None:
                    noise_np = rng.normal(0.0, dp_sigma, size=tuple(c_u.shape)).astype(np.float32)
                    c_u = c_u + torch.from_numpy(noise_np).to(device)
                else:
                    c_u = c_u + dp_sigma * torch.randn_like(c_u)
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
                ctx[:, v_loc, :] += zone_bnd_embeds[zu][u_loc]
                deg[:, v_loc, 0] += 1.0
            ctx = ctx / deg.clamp(min=1.0)
        cache[z] = ctx
    return cache


def compute_jains_index(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    k = len(arr)
    denom = k * float(np.sum(arr ** 2))
    if denom <= 0.0:
        return 0.0
    return float((np.sum(arr) ** 2) / denom)


def benchmark_edge_hardware_footprint(
    zone_models: dict[int, torch.nn.Module],
    routing_tables: dict[str, Any],
    staged_d4: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact parameter counts, memory bytes, analytical MACs/FLOPs, and single-RSU CPU latency."""
    m0 = zone_models[0]
    total_params = sum(p.numel() for p in m0.parameters())
    shared_params = sum(
        p.numel() for name, p in m0.named_parameters() if not is_personalized_param(name, True)
    )
    pers_params = total_params - shared_params

    subgraphs = routing_tables["subgraphs"]
    p_len = int(staged_d4["zones"][0]["x_te"].shape[2])  # 12
    f_in = int(staged_d4["zones"][0]["x_te"].shape[3])   # 7
    d_h = 32
    d_c = 8
    h_pred = 4

    per_zone_ops = []
    for z, sg in subgraphs.items():
        n_z = int(sg["num_nodes"])
        e_z = int(sg["local_edge_index"].shape[1])
        b_z = int(sg["num_boundary_nodes"])
        # GRU: P * 3 * (F_in * D + D^2) per node
        gru_macs = n_z * p_len * 3 * (f_in * d_h + d_h * d_h)
        # GAT: node projections W_msg, W_self (2 * D^2 * N_z) + attention dot products (2 * D * E_z) + neighbor agg (D * E_z)
        gat_macs = n_z * (2 * d_h * d_h) + e_z * (3 * d_h)
        # Boundary compress + fuse: 2 * D * d_c * B_z (compress) + d_c * D * B_z (fuse)
        bnd_macs = b_z * (2 * d_h * d_c)
        # Personalized MLP head: (D^2 + D * H) * N_z
        mlp_macs = n_z * (d_h * d_h + d_h * h_pred)
        total_macs = gru_macs + gat_macs + bnd_macs + mlp_macs
        per_zone_ops.append({
            "zone": z,
            "nodes": n_z,
            "edges": e_z,
            "macs_per_window": int(total_macs),
            "mflops_per_window": round((2.0 * total_macs) / 1e6, 3),
        })

    # Benchmark single-window CPU inference on representative RSU-4 (415 nodes)
    x_one = staged_d4["zones"][4]["x_te"][:1]
    e_one = staged_d4["zones"][4]["e_z"]
    ctx_one = torch.zeros((1, subgraphs[4]["num_nodes"], d_c), dtype=torch.float32)
    m4 = zone_models[4]
    m4.eval()
    with torch.no_grad():
        for _ in range(10):
            _ = m4(x_one, e_one, bnd_ctx=ctx_one)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(100):
            _ = m4(x_one, e_one, bnd_ctx=ctx_one)
    rsu4_cpu_ms = ((time.perf_counter() - t0) * 1000.0) / 100.0

    # Also all-6-RSU sequential single-window CPU latency
    ctx_zeros = {z: torch.zeros((1, subgraphs[z]["num_nodes"], d_c), dtype=torch.float32) for z in range(6)}
    with torch.no_grad():
        for _ in range(5):
            for z in range(6):
                _ = zone_models[z](staged_d4["zones"][z]["x_te"][:1], staged_d4["zones"][z]["e_z"], bnd_ctx=ctx_zeros[z])
    t1 = time.perf_counter()
    with torch.no_grad():
        for _ in range(30):
            for z in range(6):
                _ = zone_models[z](staged_d4["zones"][z]["x_te"][:1], staged_d4["zones"][z]["e_z"], bnd_ctx=ctx_zeros[z])
    all6_cpu_ms = ((time.perf_counter() - t1) * 1000.0) / 30.0

    mean_mflops = float(np.mean([r["mflops_per_window"] for r in per_zone_ops]))
    return {
        "total_params_per_rsu": int(total_params),
        "shared_backbone_params": int(shared_params),
        "personalized_params": int(pers_params),
        "fp32_kib": round((total_params * 4) / 1024.0, 2),
        "fp32_kb_si": round((total_params * 4) / 1000.0, 2),
        "fp16_kib": round((total_params * 2) / 1024.0, 2),
        "mean_rsu_mflops_per_window": round(mean_mflops, 3),
        "max_rsu_mflops_per_window": max(r["mflops_per_window"] for r in per_zone_ops),
        "single_rsu4_cpu_inference_ms": round(rsu4_cpu_ms, 2),
        "all_6_rsu_seq_cpu_inference_ms": round(all6_cpu_ms, 2),
        "per_zone_ops": per_zone_ops,
    }


def render_fig16_dp_and_fairness(
    diag: dict[str, Any],
    out_path: Path,
) -> None:
    """Fig 16: Empirical Strong-DP Privacy-Utility Pareto Curve & Per-RSU Spatial Fairness."""
    dp_rows = [r for r in diag["strong_dp_pareto_sweep"] if r["unit_clipped"]]
    fair = diag["per_rsu_spatial_fairness"]
    zones = fair["zones"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=300)
    plt.subplots_adjust(wspace=0.34)

    # Panel (a): Strong-DP Privacy-Utility Pareto Sweep
    sigmas = [r["dp_sigma"] for r in dp_rows]
    d4_maes = [r["day4_city_MAE"] for r in dp_rows]
    d5_bnd_maes = [r["day5_border_MAE"] for r in dp_rows]
    x_idx = np.arange(len(sigmas))

    l1 = ax1.plot(x_idx, d4_maes, color="#059669", lw=2.4, marker="o", ms=6.0, label="Day 4 City-Wide MAE (km/h)")
    ax1.set_xticks(x_idx)
    x_lbls = [
        f"{r['dp_sigma']:.2f}\n(ε={r['eps_10rd_m20']:.1f})" if r["dp_sigma"] > 0 else "0.00\n(Clip)"
        for r in dp_rows
    ]
    ax1.set_xticklabels(x_lbls, fontsize=7.6)
    ax1.set_xlabel("Gaussian Noise Scale σ  (10-Round Vehicle-Level RDP ε, m=20, δ=1e-5)", fontsize=8.8)
    ax1.set_ylabel("Day 4 City-Wide MAE (km/h)", color="#065F46", fontsize=9.2, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#065F46")
    ax1.set_ylim(min(d4_maes) - 0.008, max(d4_maes) + 0.015)
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(x_idx, d5_bnd_maes, color="#DC2626", lw=2.2, ls="--", marker="s", ms=5.5, label="Day 5 Border Gateway MAE (km/h)")
    ax1_r.set_ylabel("Day 5 Z0↔Z4 Border MAE (km/h)", color="#991B1B", fontsize=9.2, fontweight="bold")
    ax1_r.tick_params(axis="y", labelcolor="#991B1B")
    ax1_r.set_ylim(min(d5_bnd_maes) - 0.06, max(d5_bnd_maes) + 0.14)

    # Highlight strict DP checkpoints with non-overlapping staggered callouts
    callout_cfg = [
        (0.10, "ε=8.8", (-10, 14)),
        (0.27, "ε=3.0", (8, -26)),
        (0.78, "ε=1.0", (0, 15)),
    ]
    for target_sig, tag, xyoff in callout_cfg:
        if target_sig in sigmas:
            ix = sigmas.index(target_sig)
            ax1.axvline(ix, color="#475569", ls=":", lw=1.1, alpha=0.7)
            ax1.annotate(
                f"{tag}\nMAE={d4_maes[ix]:.3f}",
                (ix, d4_maes[ix]),
                xytext=xyoff, textcoords="offset points",
                ha="center", fontsize=7.3, fontweight="bold", color="#0F172A",
                arrowprops=dict(arrowstyle="-", color="#059669", lw=0.75),
                bbox=dict(boxstyle="round,pad=0.16", facecolor="#ECFDF5", edgecolor="#059669", alpha=0.94),
            )

    lines_all = l1 + l2
    labels_all = [l.get_label() for l in lines_all]
    ax1.legend(lines_all, labels_all, loc="upper left", fontsize=7.8, frameon=True)
    ax1.set_title("(a) Empirical Strong-DP Privacy–Utility Curve (Unit-Clipped)", fontsize=10.4, fontweight="bold", pad=8)

    # Panel (b): Per-RSU Spatial Fairness & Horizon Stability
    z_labels = [f"RSU-{z['zone']}\n({z['short_name']})" for z in zones]
    z_maes = [z["MAE"] for z in zones]
    z_mapes = [z["MAPE_pct"] for z in zones]
    y_pos = np.arange(len(zones))
    colors = [ZONE_PALETTE[z["zone"] % len(ZONE_PALETTE)] for z in zones]

    bars = ax2.barh(y_pos, z_maes, height=0.56, color=colors, edgecolor="#0F172A", linewidth=0.7)
    city_mae = fair["city_MAE"]
    ax2.axvline(city_mae, color="#0F172A", ls="--", lw=1.5, label=f"City Mean MAE: {city_mae:.3f} km/h")
    for bar, val, mp in zip(bars, z_maes, z_mapes):
        ax2.text(val + 0.025, bar.get_y() + bar.get_height() / 2.0, f"{val:.3f} km/h ({mp:.2f}%)", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#0F172A")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(z_labels, fontsize=8.3)
    ax2.set_ylim(6.75, -1.15)  # clean top margin for legend and bottom margin for fairness badge
    ax2.set_xlim(0, max(z_maes) * 1.48)
    ax2.set_xlabel("Day 4 Test MAE (km/h) and MAPE (%)", fontsize=9.0)
    ax2.set_title("(b) Per-RSU Spatial Fairness & Horizon Stability", fontsize=10.4, fontweight="bold", pad=8)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.6)

    h_maes = [h["MAE"] for h in diag["per_horizon_metrics"]]
    badge_txt = (
        f"Jain Fairness (1/MAE): {fair['jains_fairness_inv_mae']:.4f} | (Acc): {fair['jains_fairness_accuracy']:.6f}\n"
        f"Horizons +5..+20m MAE: {h_maes[0]:.3f}, {h_maes[1]:.3f}, {h_maes[2]:.3f}, {h_maes[3]:.3f} km/h"
    )
    ax2.text(
        0.50, 0.02, badge_txt,
        transform=ax2.transAxes, ha="center", va="bottom",
        fontsize=6.9, family="monospace",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F8FAFC", edgecolor="#64748B", alpha=0.96),
    )
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.suptitle(
        "Q1 Deep Diagnostics: Strict Differential Privacy Pareto Curve & Cross-District Spatial Fairness",
        fontsize=12.4, fontweight="bold", y=1.02,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_matplotlib_style()
    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    maps_dir = PROJECT_ROOT / cfg["paths"]["maps_dir"]
    results_dir = PROJECT_ROOT / "outputs" / "results"

    fed = np.load(processed_dir / "irbid_qasabah_fedgraph.npz")
    cloud = np.load(processed_dir / "irbid_qasabah_cloud_4d.npz")
    day5 = np.load(processed_dir / "irbid_day5_incident.npz")
    with open(processed_dir / "irbid_qasabah_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    ckpt = torch.load(PROJECT_ROOT / "outputs" / "models" / "fedtwin_stgnn_irbid.pt", map_location="cpu", weights_only=False)
    node_zone = fed["node_zone"]
    edge_index_np = fed["edge_index"]
    num_zones = int(ckpt["num_zones"])
    routing_tables = build_boundary_routing_tables(node_zone, edge_index_np, num_zones)
    device = torch.device("cpu")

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
        norm_stats=ckpt["norm_stats"],
        routing_tables=routing_tables,
        device=device,
    )
    zone_models = instantiate_zone_models(ckpt["zone_state_dicts"], use_boundary=True, device=device)

    # A. Per-RSU Spatial Fairness & Per-Horizon Breakdown (Day 4, 25% IoV, clean)
    print("=== [1/3] Per-RSU Spatial Fairness & Per-Horizon Metrics (Day 4 @ 25% IoV) ===", flush=True)
    bnd_clean_d4 = build_unitclipped_dp_boundary_cache(
        "x_te", staged_25, zone_models, routing_tables, 8, device, dp_sigma=0.0, apply_unit_clip=False
    )
    m_city, preds_d4, _ = evaluate_zones_gpu("x_te", "y_te", staged_25, zone_models, routing_tables, device, bnd_cache=bnd_clean_d4)
    y_d4 = staged_25["y_te_full"]

    per_horizon = []
    for h_idx, mins in enumerate([5, 10, 15, 20]):
        hm = compute_regression_metrics(preds_d4[:, :, h_idx : h_idx + 1], y_d4[:, :, h_idx : h_idx + 1])
        per_horizon.append({
            "horizon_min": mins,
            "MAE": hm["MAE"],
            "RMSE": hm["RMSE"],
            "MAPE_pct": hm["MAPE_pct"],
        })
        print(f"  Horizon +{mins:2d} min | MAE={hm['MAE']:.3f} | RMSE={hm['RMSE']:.3f} | MAPE={hm['MAPE_pct']:.2f}%", flush=True)

    short_names = ["Yarmouk", "Al-Bariha", "East Irbid", "South-East", "Downtown", "North-East"]
    zone_rows = []
    subgraphs = routing_tables["subgraphs"]
    for z in range(num_zones):
        g_nodes = subgraphs[z]["global_nodes"]
        zm = compute_regression_metrics(preds_d4[:, g_nodes, :], y_d4[:, g_nodes, :])
        zone_rows.append({
            "zone": z,
            "district_name": metadata["zones"][z]["zone_name"],
            "short_name": short_names[z],
            "num_nodes": int(len(g_nodes)),
            "mean_true_speed_kph": round(float(y_d4[:, g_nodes, :].mean()), 2),
            **zm,
        })
        print(f"  RSU-{z} ({short_names[z]:10s}) | N={len(g_nodes):3d} | MAE={zm['MAE']:.3f} | RMSE={zm['RMSE']:.3f} | MAPE={zm['MAPE_pct']:.2f}%", flush=True)

    inv_maes = [1.0 / r["MAE"] for r in zone_rows]
    accs = [1.0 - (r["MAPE_pct"] / 100.0) for r in zone_rows]
    j_inv_mae = round(compute_jains_index(inv_maes), 4)
    j_acc = round(compute_jains_index(accs), 6)
    worst_mae = max(r["MAE"] for r in zone_rows)
    best_mae = min(r["MAE"] for r in zone_rows)
    fairness_summary = {
        "city_MAE": m_city["MAE"],
        "city_RMSE": m_city["RMSE"],
        "city_MAPE_pct": m_city["MAPE_pct"],
        "best_zone_MAE": best_mae,
        "worst_zone_MAE": worst_mae,
        "worst_to_best_ratio": round(worst_mae / best_mae, 3),
        "jains_fairness_inv_mae": j_inv_mae,
        "jains_fairness_accuracy": j_acc,
        "zones": zone_rows,
    }
    print(f"  -> Jain Fairness (1/MAE)={j_inv_mae} | Jain Fairness (Acc)={j_acc} | Worst/Best={fairness_summary['worst_to_best_ratio']}", flush=True)

    # B. Empirical Strong-DP Privacy-Utility Pareto Sweep (Theorem 1 Exact Unit-Clipped)
    print("\n=== [2/3] Empirical Strong-DP Privacy-Utility Sweep (Unit-Clipped + Mironov RDP) ===", flush=True)
    aff_nodes = day5["affected_nodes"]
    bnd_z04_set = set()
    for z_dst in (0, 4):
        for zu, _, v_loc in routing_tables["cross_by_dst_zone"][z_dst]:
            if zu in (0, 4):
                bnd_z04_set.add(int(routing_tables["subgraphs"][z_dst]["global_nodes"][v_loc]))
    bnd_only_nodes = np.array(sorted(bnd_z04_set), dtype=np.int64)
    w_s = max(0, int(day5["incident_step_start"]) - 12)
    w_e = min(staged_d5["y_te_full"].shape[0], int(day5["incident_step_end"]) - 12)
    y_d5_full = staged_d5["y_te_full"]

    sweep_configs = [(0.0, False)] + [(sig, True) for sig in [0.0, 0.05, 0.10, 0.27, 0.50, 0.78, 1.0, 2.0, 5.0]]
    dp_sweep_rows = []
    for sig, clip_flag in sweep_configs:
        mc_draws = 1 if sig == 0.0 else 5
        d4_maes, d4_rmses, d4_mapes = [], [], []
        d5_corr_maes, d5_bnd_maes = [], []
        for mc in range(mc_draws):
            rng = np.random.default_rng(7000 + int(round(sig * 1000)) + mc) if sig > 0.0 else None
            c4 = build_unitclipped_dp_boundary_cache(
                "x_te", staged_25, zone_models, routing_tables, 8, device, dp_sigma=sig, apply_unit_clip=clip_flag, rng=rng
            )
            m4, _, _ = evaluate_zones_gpu("x_te", "y_te", staged_25, zone_models, routing_tables, device, bnd_cache=c4)
            d4_maes.append(m4["MAE"])
            d4_rmses.append(m4["RMSE"])
            d4_mapes.append(m4["MAPE_pct"])

            c5 = build_unitclipped_dp_boundary_cache(
                "x_te", staged_d5, zone_models, routing_tables, 8, device, dp_sigma=sig, apply_unit_clip=clip_flag, rng=rng
            )
            _, p5, _ = evaluate_zones_gpu("x_te", "y_te", staged_d5, zone_models, routing_tables, device, bnd_cache=c5)
            mc5 = compute_regression_metrics(p5[w_s:w_e][:, aff_nodes, :], y_d5_full[w_s:w_e][:, aff_nodes, :])
            mb5 = compute_regression_metrics(p5[w_s:w_e][:, bnd_only_nodes, :], y_d5_full[w_s:w_e][:, bnd_only_nodes, :])
            d5_corr_maes.append(mc5["MAE"])
            d5_bnd_maes.append(mb5["MAE"])

        if sig > 0.0:
            eps_1step, _ = rdp_gaussian_to_dp(1.0 / 20.0, sig, t_comp=1, delta=1e-5)
            eps_10rd, alpha_s = rdp_gaussian_to_dp(1.0 / 20.0, sig, t_comp=10, delta=1e-5)
        else:
            eps_1step, eps_10rd, alpha_s = None, None, None

        row = {
            "dp_sigma": sig,
            "unit_clipped": clip_flag,
            "eps_1step_m20": eps_1step,
            "eps_10rd_m20": eps_10rd,
            "optimal_alpha": alpha_s,
            "day4_city_MAE": round(float(np.mean(d4_maes)), 4),
            "day4_city_RMSE": round(float(np.mean(d4_rmses)), 4),
            "day4_city_MAPE_pct": round(float(np.mean(d4_mapes)), 3),
            "day5_corridor_MAE": round(float(np.mean(d5_corr_maes)), 4),
            "day5_border_MAE": round(float(np.mean(d5_bnd_maes)), 4),
        }
        dp_sweep_rows.append(row)
        print(
            f"  sigma={sig:4.2f} | clip={str(clip_flag):5s} | eps10={str(eps_10rd):>6s} | "
            f"D4_MAE={row['day4_city_MAE']:.4f} | D5_Corr={row['day5_corridor_MAE']:.4f} | D5_Bnd={row['day5_border_MAE']:.4f}",
            flush=True,
        )

    # C. Edge Hardware Footprint & Computational Complexity
    print("\n=== [3/3] Edge Hardware Footprint & Analytical Complexity ===", flush=True)
    hw_stats = benchmark_edge_hardware_footprint(zone_models, routing_tables, staged_25)
    print(
        f"  Params={hw_stats['total_params_per_rsu']} (Shared={hw_stats['shared_backbone_params']}, Pers={hw_stats['personalized_params']}) | "
        f"FP32={hw_stats['fp32_kib']} KiB ({hw_stats['fp32_kb_si']} KB) | Mean MFLOPs/win={hw_stats['mean_rsu_mflops_per_window']} | "
        f"RSU-4 CPU={hw_stats['single_rsu4_cpu_inference_ms']} ms | All-6 CPU={hw_stats['all_6_rsu_seq_cpu_inference_ms']} ms",
        flush=True,
    )

    payload = {
        "per_horizon_metrics": per_horizon,
        "per_rsu_spatial_fairness": fairness_summary,
        "strong_dp_pareto_sweep": dp_sweep_rows,
        "edge_hardware_footprint": hw_stats,
    }
    out_json = results_dir / "phase6_q1_deep_diagnostics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[SAVED] {out_json}", flush=True)

    fig16_path = maps_dir / "fig16_dp_pareto_and_zone_fairness.png"
    render_fig16_dp_and_fairness(payload, fig16_path)
    print(f"[SAVED] {fig16_path}", flush=True)


if __name__ == "__main__":
    main()

"""Adversarial / Byzantine RSU Boundary Spoofing Security Benchmark for FedTwin-STGNN."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_gis.extract_irbid_network import load_config  # noqa: E402
from src.phase3_federated.train_fedtwin_benchmark import (  # noqa: E402
    build_boundary_routing_tables,
    compute_regression_metrics,
    evaluate_zones_gpu,
    stage_split_on_device,
)
from src.phase5_q1_upgrades.train_q1_stress_suite import (  # noqa: E402
    instantiate_zone_models,
    stage_day5_for_eval,
)


def build_spoofed_boundary_cache(
    split_key_x: str,
    staged: dict[str, Any],
    zone_models: dict[int, torch.nn.Module],
    routing_tables: dict[str, Any],
    boundary_dim: int,
    device: torch.device,
    compromised_zones: set[int],
    attack_type: str,
    receiver_unit_clip: bool,
    rng: np.random.Generator | None = None,
) -> dict[int, torch.Tensor]:
    """Simulate compromised RSU(s) injecting adversarial boundary vectors with or without receiver norm clipping."""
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
            if z in compromised_zones:
                if attack_type == "sign_flip":
                    c_u = -c_u
                elif attack_type == "gaussian_jam_sigma5":
                    assert rng is not None
                    jam = rng.normal(0.0, 5.0, size=tuple(c_u.shape)).astype(np.float32)
                    c_u = torch.from_numpy(jam).to(device)
                elif attack_type == "magnitude_10x":
                    c_u = 10.0 * torch.where(c_u >= 0.0, torch.ones_like(c_u), -torch.ones_like(c_u))
            if receiver_unit_clip:
                norms = c_u.norm(dim=-1, keepdim=True).clamp(min=1.0)
                c_u = c_u / norms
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


def victim_gateway_nodes(routing_tables: dict[str, Any], compromised_zones: set[int]) -> np.ndarray:
    """Return global node indices in neighboring zones directly receiving links from compromised RSU(s)."""
    vic = set()
    for z_dst, links in routing_tables["cross_by_dst_zone"].items():
        if z_dst in compromised_zones:
            continue
        for zu, _, v_loc in links:
            if zu in compromised_zones:
                vic.add(int(routing_tables["subgraphs"][z_dst]["global_nodes"][v_loc]))
    return np.array(sorted(vic), dtype=np.int64)


def main() -> None:
    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    results_dir = PROJECT_ROOT / "outputs" / "results"

    fed = np.load(processed_dir / "irbid_qasabah_fedgraph.npz")
    cloud = np.load(processed_dir / "irbid_qasabah_cloud_4d.npz")
    day5 = np.load(processed_dir / "irbid_day5_incident.npz")
    ckpt = torch.load(PROJECT_ROOT / "outputs" / "models" / "fedtwin_stgnn_irbid.pt", map_location="cpu", weights_only=False)

    node_zone = fed["node_zone"]
    edge_index_np = fed["edge_index"]
    num_zones = int(ckpt["num_zones"])
    routing_tables = build_boundary_routing_tables(node_zone, edge_index_np, num_zones)
    device = torch.device("cpu")

    staged_25 = stage_split_on_device(
        cloud["node_features"],
        cloud["iov_observation_masks"][1],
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
    y_d4 = staged_25["y_te_full"]
    y_d5 = staged_d5["y_te_full"]
    aff_nodes = day5["affected_nodes"]
    w_s = max(0, int(day5["incident_step_start"]) - 12)
    w_e = min(y_d5.shape[0], int(day5["incident_step_end"]) - 12)

    scopes = [
        ("Single Compromised Hub (RSU-4 Downtown)", {4}),
        ("Coordinated 2-RSU Attack (RSU-0 + RSU-4, 33% RSUs)", {0, 4}),
    ]
    attacks = [
        ("clean", "Clean Baseline"),
        ("sign_flip", "Sign-Flip Spoofing (-c_u)"),
        ("gaussian_jam_sigma5", "Gaussian Jamming (sigma=5.0)"),
        ("magnitude_10x", "10x Magnitude Spoofing (10*sign)"),
    ]

    report: list[dict[str, Any]] = []
    for scope_label, comp_set in scopes:
        vic_nodes = victim_gateway_nodes(routing_tables, comp_set)
        print(f"\n=== [Byzantine Security] {scope_label} | Victim Gateways={len(vic_nodes)} ===", flush=True)
        rows = []
        for atk_key, atk_name in attacks:
            mc_draws = 3 if atk_key == "gaussian_jam_sigma5" else 1
            mode_configs = (
                [("FedTwin Protected (Unit-Clip + Gate)", True)]
                if atk_key == "clean"
                else [
                    ("Unprotected Receiver (No Clip)", False),
                    ("FedTwin Protected (Unit-Clip + Gate)", True),
                ]
            )
            for def_label, clip_flag in mode_configs:
                d4_maes, vic_maes, d5_maes = [], [], []
                for mc in range(mc_draws):
                    rng = np.random.default_rng(900 + mc) if atk_key == "gaussian_jam_sigma5" else None
                    c4 = build_spoofed_boundary_cache(
                        "x_te", staged_25, zone_models, routing_tables, 8, device, comp_set, atk_key, clip_flag, rng=rng
                    )
                    m4, p4, _ = evaluate_zones_gpu("x_te", "y_te", staged_25, zone_models, routing_tables, device, bnd_cache=c4)
                    mv = compute_regression_metrics(p4[:, vic_nodes, :], y_d4[:, vic_nodes, :])
                    d4_maes.append(m4["MAE"])
                    vic_maes.append(mv["MAE"])

                    c5 = build_spoofed_boundary_cache(
                        "x_te", staged_d5, zone_models, routing_tables, 8, device, comp_set, atk_key, clip_flag, rng=rng
                    )
                    _, p5, _ = evaluate_zones_gpu("x_te", "y_te", staged_d5, zone_models, routing_tables, device, bnd_cache=c5)
                    m5 = compute_regression_metrics(p5[w_s:w_e][:, aff_nodes, :], y_d5[w_s:w_e][:, aff_nodes, :])
                    d5_maes.append(m5["MAE"])

                row = {
                    "attack_key": atk_key,
                    "attack_name": atk_name,
                    "defense_mode": def_label,
                    "receiver_unit_clip": clip_flag,
                    "day4_city_MAE": round(float(np.mean(d4_maes)), 4),
                    "victim_gateway_MAE": round(float(np.mean(vic_maes)), 4),
                    "day5_corridor_MAE": round(float(np.mean(d5_maes)), 4),
                }
                rows.append(row)
                print(
                    f"  {atk_name:32s} | {def_label:36s} | "
                    f"City={row['day4_city_MAE']:.4f} | VictimGW={row['victim_gateway_MAE']:.4f} | D5={row['day5_corridor_MAE']:.4f}",
                    flush=True,
                )
        report.append({
            "scope": scope_label,
            "compromised_zones": sorted(comp_set),
            "num_victim_gateways": int(len(vic_nodes)),
            "results": rows,
        })

    out_path = results_dir / "phase6_byzantine_security.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"byzantine_spoofing_tests": report}, f, indent=2)
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()

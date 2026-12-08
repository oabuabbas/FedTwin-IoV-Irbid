"""Compute formal (epsilon, delta)-DP privacy guarantees (RDP) and annualized Irbid SDG / carbon-economy ROI."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def rdp_gaussian_to_dp(
    sensitivity: float,
    sigma: float,
    t_comp: int = 1,
    delta: float = 1e-5,
) -> tuple[float, float]:
    """Exact Mironov (2017) RDP-to-(epsilon, delta)-DP conversion for T sequential Gaussian releases."""
    if sigma <= 0.0:
        return float("inf"), float("nan")
    c = (t_comp * (sensitivity ** 2)) / (2.0 * (sigma ** 2))
    l_del = math.log(1.0 / delta)
    alpha_star = 1.0 + math.sqrt(l_del / max(c, 1e-18))
    eps_star = c + 2.0 * math.sqrt(c * l_del)
    return round(float(eps_star), 3), round(float(alpha_star), 2)


def solve_sigma_for_target_eps(
    sensitivity: float,
    target_eps: float,
    t_comp: int = 1,
    delta: float = 1e-5,
) -> float:
    """Invert eps = C + 2*sqrt(C*L) analytically to find minimum Gaussian sigma for (target_eps, delta)."""
    l_del = math.log(1.0 / delta)
    # (sqrt(C) + sqrt(L))^2 = target_eps + L  =>  sqrt(C) = sqrt(target_eps + L) - sqrt(L)
    sqrt_c = math.sqrt(target_eps + l_del) - math.sqrt(l_del)
    c_req = max(sqrt_c ** 2, 1e-12)
    sigma_req = sensitivity * math.sqrt(t_comp / (2.0 * c_req))
    return round(float(sigma_req), 4)


def main() -> None:
    results_dir = PROJECT_ROOT / "outputs" / "results"
    processed_dir = PROJECT_ROOT / "data" / "processed"

    with open(results_dir / "phase3_benchmark_results.json", "r", encoding="utf-8") as f:
        p3 = json.load(f)
    with open(results_dir / "eco_routing_results.json", "r", encoding="utf-8") as f:
        eco = json.load(f)
    with open(processed_dir / "digital_twin_summary.json", "r", encoding="utf-8") as f:
        dt_sum = json.load(f)

    delta = 1e-5
    d_c = 8
    raw_tanh_replace_sens = 2.0 * math.sqrt(d_c)  # 5.6569
    unit_clip_replace_sens = 2.0                  # ||c||_2 <= 1 replacement sensitivity
    unit_clip_addrem_sens = 1.0                   # ||c||_2 <= 1 add/remove sensitivity

    # 1. Empirical sigma values evaluated in Phase 4 + vehicle-level DP under m aggregated vehicles
    empirical_dp = []
    for row in p3["privacy_tradeoff"]:
        sig = float(row["dp_sigma"])
        entry: dict[str, Any] = {
            "dp_sigma": sig,
            "MAE": row["MAE"],
            "RMSE": row["RMSE"],
            "MAPE_pct": row["MAPE_pct"],
        }
        if sig > 0.0:
            eps_v10_t1, _ = rdp_gaussian_to_dp(unit_clip_addrem_sens / 10.0, sig, t_comp=1, delta=delta)
            eps_v20_t1, _ = rdp_gaussian_to_dp(unit_clip_addrem_sens / 20.0, sig, t_comp=1, delta=delta)
            eps_v20_t10, _ = rdp_gaussian_to_dp(unit_clip_addrem_sens / 20.0, sig, t_comp=10, delta=delta)
            eps_node_t1, a_node = rdp_gaussian_to_dp(unit_clip_addrem_sens, sig, t_comp=1, delta=delta)
            entry.update({
                "delta": delta,
                "vehicle_level_m10_1step_eps": eps_v10_t1,
                "vehicle_level_m20_1step_eps": eps_v20_t1,
                "vehicle_level_m20_10rounds_eps": eps_v20_t10,
                "node_level_unitclip_1step_eps": eps_node_t1,
                "optimal_rdp_order_alpha": a_node,
            })
        empirical_dp.append(entry)

    # 2. Analytical target node-level & training-round budgets
    analytical_targets = []
    for target_eps in [1.0, 3.0, 8.0]:
        analytical_targets.append({
            "target_epsilon": target_eps,
            "delta": delta,
            "sigma_node_1step_unitclip": solve_sigma_for_target_eps(unit_clip_addrem_sens, target_eps, t_comp=1, delta=delta),
            "sigma_node_10rounds_unitclip": solve_sigma_for_target_eps(unit_clip_addrem_sens, target_eps, t_comp=10, delta=delta),
            "sigma_veh_m20_10rounds": solve_sigma_for_target_eps(unit_clip_addrem_sens / 20.0, target_eps, t_comp=10, delta=delta),
        })

    # 3. Annualized Irbid Sustainability & Carbon-Economy ROI
    daily_co2_kg = float(dt_sum["total_simulated_co2_kg"])  # 85,745.6 kg/day calibrated baseline
    annual_baseline_co2_tons = (daily_co2_kg * 365.0) / 1000.0
    co2_kg_per_liter_gasoline = 2.31      # Standard Euro-4 passenger gasoline factor (kg CO2 / L)
    jordan_fuel_jod_per_liter = 0.90      # Conservative Jordan 90-octane reference (~0.90 JOD/L)
    jod_to_usd = 1.4104                   # Fixed USD/JOD peg (1 JOD = 1.4104 USD)
    scc_usd_per_ton = 51.0                # Interagency Social Cost of Carbon reference ($51/tCO2)

    pareto_sustainability = []
    for p_row in eco["pareto_normal_sweep"]:
        w_co2 = float(p_row["eco_weight_co2"])
        ft = p_row["all_trips"]["FedTwin Eco-Routing (Proposed)"]
        co2_save_pct = float(ft["co2_saving_pct"])
        tt_delta_pct = float(ft["travel_time_saving_pct"])
        tons_saved_yr = annual_baseline_co2_tons * (co2_save_pct / 100.0)
        liters_saved_yr = (tons_saved_yr * 1000.0) / co2_kg_per_liter_gasoline
        jod_saved_yr = liters_saved_yr * jordan_fuel_jod_per_liter
        usd_saved_yr = jod_saved_yr * jod_to_usd
        scc_value_usd_yr = tons_saved_yr * scc_usd_per_ton
        pareto_sustainability.append({
            "eco_weight_co2": w_co2,
            "co2_saving_pct": co2_save_pct,
            "travel_time_delta_pct": tt_delta_pct,
            "annual_co2_abated_tons": round(tons_saved_yr, 2),
            "annual_fuel_saved_liters": round(liters_saved_yr, 0),
            "annual_fuel_savings_jod": round(jod_saved_yr, 0),
            "annual_fuel_savings_usd": round(usd_saved_yr, 0),
            "annual_social_carbon_value_usd": round(scc_value_usd_yr, 0),
        })

    # Cloud uplink bandwidth savings (verified Phase 4: 288.0 MB -> 17.198 MB)
    cent_mb = 288.0
    fed_mb = 17.198
    saved_mb_cycle = cent_mb - fed_mb
    annual_cloud_saved_gb = (saved_mb_cycle * 365.0) / 1000.0

    sdg_alignment = [
        {
            "sdg": "SDG 9 (Industry, Innovation & Infrastructure)",
            "verified_evidence": "94.0% uplink reduction (288.0 -> 17.198 MB/cycle, 98.84 GB/yr saved); 29.66 ms E2E C-V2X inference; -26.9% Cold-Start RSU error.",
        },
        {
            "sdg": "SDG 11 (Sustainable Cities & Communities)",
            "verified_evidence": "Digital Twin of 2,480-node Irbid Al-Qasabah network (2.40% TomTom MAPE); +3.57% legacy vehicle delay spillover reduction; up to 196.3s (16.04%, mean 72.6s / 7.39%) ambulance response time saved across 6 Irbid Al-Qasabah general/emergency hospital complexes.",
        },
        {
            "sdg": "SDG 13 (Climate Action)",
            "verified_evidence": "0.60%-1.19% network-wide CO2 abatement across Irbid baseline (187.8-372.4 tCO2/yr, up to 161,228 L fuel/yr saved without fleet electrification).",
        },
    ]

    payload = {
        "formal_dp_accounting": {
            "mechanism": "Gaussian Mechanism via Renyi Differential Privacy (Mironov 2017)",
            "boundary_dim": d_c,
            "raw_tanh_l2_replace_sensitivity": round(raw_tanh_replace_sens, 4),
            "unit_clip_addrem_sensitivity": unit_clip_addrem_sens,
            "unit_clip_replace_sensitivity": unit_clip_replace_sens,
            "delta": delta,
            "empirical_noise_sweep": empirical_dp,
            "analytical_target_budgets": analytical_targets,
        },
        "annualized_irbid_sustainability": {
            "assumptions": {
                "baseline_daily_co2_kg": daily_co2_kg,
                "annual_baseline_co2_tons": round(annual_baseline_co2_tons, 2),
                "co2_kg_per_liter_gasoline": co2_kg_per_liter_gasoline,
                "jordan_fuel_price_jod_per_liter": jordan_fuel_jod_per_liter,
                "jod_to_usd": jod_to_usd,
                "social_cost_of_carbon_usd_per_ton": scc_usd_per_ton,
            },
            "pareto_annualized_impact": pareto_sustainability,
            "cloud_uplink_savings": {
                "centralized_mb_per_cycle": cent_mb,
                "fedtwin_mb_per_cycle": fed_mb,
                "reduction_pct": 94.03,
                "annual_saved_gb_daily_retrain": round(annual_cloud_saved_gb, 2),
            },
            "un_sdg_alignment": sdg_alignment,
        },
    }

    out_path = results_dir / "phase6_dp_and_sustainability.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[SAVED] {out_path}")
    print("\n=== Formal (eps, delta=1e-5)-DP Accounting ===")
    for e in empirical_dp:
        print(f"  sigma={e['dp_sigma']:<4} | MAE={e['MAE']} | veh(m=20,1step) eps={e.get('vehicle_level_m20_1step_eps', 'inf')} | veh(m=20,10r) eps={e.get('vehicle_level_m20_10rounds_eps', 'inf')}")
    print("\n=== Analytical Target Node Budgets ===")
    for t in analytical_targets:
        print(f"  target eps={t['target_epsilon']} | req sigma (1-step node)={t['sigma_node_1step_unitclip']} | (10-round veh m=20)={t['sigma_veh_m20_10rounds']}")
    print("\n=== Annualized Irbid Al-Qasabah Carbon & Fuel ROI ===")
    for r in pareto_sustainability:
        print(f"  w_CO2={r['eco_weight_co2']:<4} | CO2 -{r['co2_saving_pct']}% -> {r['annual_co2_abated_tons']} tCO2/yr | {r['annual_fuel_saved_liters']:.0f} L/yr | {r['annual_fuel_savings_jod']:.0f} JOD/yr (${r['annual_fuel_savings_usd']:.0f}) | SCC ${r['annual_social_carbon_value_usd']:.0f}/yr")


if __name__ == "__main__":
    main()

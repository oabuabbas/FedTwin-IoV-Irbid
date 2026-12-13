# FedTwin-IoV: Privacy-Preserving Boundary-Aware Federated Digital Twin for Sustainable Urban Mobility in Irbid, Jordan

<p align="center">
  <img src="https://img.shields.io/badge/Target-IEEE%20T--ITS%20%7C%20Track%2005-0F172A?style=for-the-badge" alt="IEEE T-ITS / Track 05" />
  <img src="https://img.shields.io/badge/PyTorch-FedTwin--STGNN-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Digital%20Twin-Eclipse%20SUMO%201.29-059669?style=for-the-badge" alt="SUMO" />
  <img src="https://img.shields.io/badge/Anchoring-TomTom%20Orbis%20v2-DF1B12?style=for-the-badge" alt="TomTom Orbis" />
  <img src="https://img.shields.io/badge/PEMS08-170%20Sensors%20Verified-2563EB?style=for-the-badge" alt="PEMS08" />
  <img src="https://img.shields.io/badge/Refs-39%20Verified%20(2012--2026)-7C3AED?style=for-the-badge" alt="39 References" />
  <img src="https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge" alt="MIT License" />
  <a href="https://doi.org/10.5281/zenodo.24972648"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24972648.svg" alt="Zenodo DOI" /></a>
</p>

**Author:** Omar Abu Abbass — M.Sc. Program in Data Science & Artificial Intelligence, **Jadara University**, Irbid, Jordan  
**Repository:** [https://github.com/oabuabbas/FedTwin-IoV-Irbid](https://github.com/oabuabbas/FedTwin-IoV-Irbid)  
**Archived DOI:** [https://doi.org/10.5281/zenodo.24972648](https://doi.org/10.5281/zenodo.24972648) (Concept DOI: `10.5281/zenodo.24972647`)

A Q1/IEEE-ready **Urban Mobility Digital Twin** and **Boundary-Aware Personalized Federated Spatio-Temporal Graph Neural Network (`FedTwin-STGNN`)** validated on the arterial road network of **Irbid City (Al-Qasabah District), Jordan**, and externally verified on **California `PEMS08` (`170` freeway loop detectors)**.

<p align="center">
  <img src="outputs/maps/fig0_fedtwin_system_architecture.png" width="96%" alt="FedTwin-IoV Four-Tier System Architecture" />
</p>

---

## Executive Benchmark Summary

| Validation Dimension | Key Verified Metrics (`FedTwin-STGNN / FedTwin-IoV`) | Evidence / File |
| :--- | :--- | :--- |
| **TomTom–SUMO Digital Twin** | `2,480` nodes, `3,241` directed links (`225.084 km`), `6` RSU zones (`1.91%` cut), `49,462` veh/day, **`2.40%` 24-h MAPE (`r = 0.8992`)**, Mon vs. Fri Non-IID (`27.47` vs. `28.28 km/h`) | [`calibration_report.json`](data/processed/calibration_report.json) |
| **Irbid 3-Seed Benchmark (`25%` IoV)** | **`1.252 ± 0.0059 km/h` MAE** (`1.750` RMSE), beats `FedGRU` (`1.294`), `FedAvg-GNN` (`1.289`, $p=1.69\times 10^{-140}$), `FedTCN-GNN` (`1.278`), & `Centralized` (`1.258`), **`-94.0%` comm.** (`288.0 → 17.20 MB`) | [`phase5_q1_stress_results.json`](outputs/results/phase5_q1_stress_results.json) |
| **Cold-Start, Spillback & V2I Loss** | **`-26.9%` Cold-Start RSU-0 MAE** (`1.535 → 1.122 km/h` at `5%` logs); cuts Day-5 border spillback (`4.455 → 4.261 km/h`); invariant up to **`40%` V2I packet loss** (`1.250 km/h`) | [`phase5_q1_stress_results.json`](outputs/results/phase5_q1_stress_results.json) |
| **Strong RDP, Fairness & Edge Hardware** | Sustains `1.251 km/h` down to strict 10-rd **$\varepsilon = 0.993 < 1.0, \delta=10^{-5}$**; **Jain's Fairness = `0.9766`**; **`7,921` params (`30.94 KiB` FP32)**; **`3.36 ms`/RSU CPU** (`29.66 ms` C-V2X cycle) | [`phase6_q1_deep_diagnostics.json`](outputs/results/phase6_q1_deep_diagnostics.json) |
| **Byzantine RSU Spoofing Defense** | Under coordinated `33%` RSU attack (`RSU-0 + RSU-4`), receiver unit-clip + gate cuts $10\times$ spoofing from `2.080 → 1.213 km/h` (**`-41.7%`**) and jamming `1.981 → 1.235 km/h` | [`phase6_byzantine_security.json`](outputs/results/phase6_byzantine_security.json) |
| **Partitioning Granularity ($K \in \{4,6,8\}$)** | **`K = 6` optimal sweet spot:** lowest Day-4 MAE (**`1.2233 ± 0.0104`** vs `1.2387` / `1.2250`), lowest Day-5 spillback (**`2.395 km/h`**), lowest zone CV (`0.099`) | [`phase6_k_sensitivity_results.json`](outputs/results/phase6_k_sensitivity_results.json) |
| **Zero-Shot Friday & California `PEMS08`** | Zero-shot Friday **`1.352 km/h`** (**`-20.66%`** vs Persistence `1.704`); `PEMS08` (`170` sensors) **`1.0560 ± 0.0026 mph`** (beats Centralized `1.0570`, $p=1.12\times 10^{-3}$; `-5.05%` Cold-Start) | [`phase6_friday_zeroshot.json`](outputs/results/phase6_friday_zeroshot.json), [`phase6_pems08_generalization.json`](outputs/results/phase6_pems08_generalization.json) |
| **Architecture & $d_b$ Sensitivity** | Outperforms `FedST-Transformer` (`1.2523` vs `1.2543`, $p=2.02\times 10^{-6}$) at **`2.67×` smaller size** (`30.94` vs `82.52 KiB`) & **`4.38×` faster CPU** (`3.14` vs `13.77 ms`); $d_b=8$ optimal (`3.56 KB/step`) over `4/16/32` | [`phase7_journal_baselines.json`](outputs/results/phase7_journal_baselines.json) |
| **TraCI Control, 130-TLS Green-Wave & SDGs** | `+1.97%` IoV & **`+3.57%` legacy delay spillover**; **130-TLS V2I Green-Wave** cuts 6-hospital ambulance time **`-23.08%` (`-320.5 s`, up to `-58.61%`)**, signal wait **`-96.2%`**, & civilian delay **`-4.99%`**; **`187.8–372.4 tCO2/yr`** | [`phase5_closed_loop_emergency.json`](outputs/results/phase5_closed_loop_emergency.json), [`phase7_greenwave_preemption.json`](outputs/results/phase7_greenwave_preemption.json) |

---

## Visual Showcase (`300 DPI` GIS & Experimental Figures)

| Irbid Digital Twin Zones (`fig11`) | $K \in \{4, 6, 8\}$ Granularity Trade-Off (`fig17`) |
| :---: | :---: |
| <img src="outputs/maps/fig11_irbid_dark_cyber_digital_twin.png" width="100%" /> | <img src="outputs/maps/fig17_k_zone_sensitivity.png" width="100%" /> |

| Strong-DP ($\varepsilon = 0.993$) & Spatial Fairness (`fig16`) | Closed-Loop TraCI & 6-Hospital Ambulance Routes (`fig15`) |
| :---: | :---: |
| <img src="outputs/maps/fig16_dp_pareto_and_zone_fairness.png" width="100%" /> | <img src="outputs/maps/fig15_closed_loop_and_ambulance.png" width="100%" /> |

| 130-TLS Microscopic V2I Green-Wave Preemption (`fig18`) | `FedST-Transformer` & Bottleneck $d_b$ Pareto (`fig19`) |
| :---: | :---: |
| <img src="outputs/maps/fig18_greenwave_signal_preemption.png" width="100%" /> | <img src="outputs/maps/fig19_transformer_and_db_pareto.png" width="100%" /> |

---

## Repository Structure

```text
IRBID_ROUTS/
├── configs/
│   ├── study_area.yaml                  # Al-Qasabah bbox, CRS (EPSG:32636), RSU partitioning
│   └── traffic_probes.json              # 18 TomTom Orbis arterial corridor probes (3 per RSU)
├── data/
│   ├── raw/                             # OSM GraphML/GeoJSON & TomTom Monday/Friday CSV profiles
│   ├── sumo/                            # Calibrated SUMO network, 130-TLS signalized net, HBEFA3 speeds
│   └── processed/                       # FedGraph .npz, 4-day IoV bundle, Day-5 spillback, K=4/6/8 .npz
├── outputs/
│   ├── maps/                            # 20 publication-grade 300-DPI figures (fig0..fig19) + HTML twins
│   ├── models/                          # Trained 6-RSU checkpoint (fedtwin_stgnn_irbid.pt)
│   └── results/                         # Verified JSON results (Phases 3, 5, 6, 7, Friday, PEMS08, Byzantine)
└── src/
    ├── phase1_gis/                      # OSMnx extraction, contiguous RSU partitioning, GIS maps
    ├── phase2_digital_twin/             # TomTom Orbis v2 client, SUMO builder & calibration
    ├── phase3_federated/                # FedTwin-STGNN training, baselines, Pareto eco-routing
    ├── phase4_visuals/                  # 300-DPI hero GIS & XAI/routing visualizations
    ├── phase5_q1_upgrades/              # Day-5 spillback, Colab Q1 stress suite, closed-loop TraCI
    ├── phase6_paper/                    # Formal RDP, SDG ROI, Strong-DP, Byzantine, K-sens, Friday & PEMS08
    ├── phase7_journal/                  # 130-TLS Green-Wave TraCI preemption, FedST-Transformer & d_b sweep
    └── system/                          # CPU inference & eco-routing engine (FedTwinEngine)
```

---

## Quick Reproducibility Guide

### 1. Local Environment & Diagnostics (Python `3.12+`, Eclipse SUMO `1.29.0+`)
```bash
pip install -r requirements_local.txt

# Phase 5B: Closed-loop SUMO TraCI & 6-Hospital Emergency Preemption
python src/phase5_q1_upgrades/run_closed_loop_traci.py
python src/phase5_q1_upgrades/visualize_phase5.py

# Phase 6: Deep Q1 Diagnostics, Byzantine Spoofing, & Zero-Shot Friday Transfer
python src/phase6_paper/compute_dp_and_sustainability.py
python src/phase6_paper/run_q1_deep_diagnostics.py
python src/phase6_paper/run_byzantine_spoofing_test.py
python src/phase6_paper/run_friday_zeroshot_transfer.py

# Phase 7: Microscopic 130-TLS V2I Green-Wave Hospital Preemption
python src/phase7_journal/run_greenwave_preemption.py
python src/phase7_journal/visualize_phase7.py
```

### 2. Cloud GPU Benchmarks (Google Colab Tesla T4)
* `scripts/run_phase5_colab.py` — 3-seed Irbid statistical tests, cold-start, spillback, & 40% V2I packet loss
* `scripts/run_k_sensitivity_colab.py` — 3-seed $K \in \{4, 6, 8\}$ partitioning granularity sensitivity
* `scripts/run_pems08_colab.py` — External 3-seed California `PEMS08` (`170` loop detectors) generalization
* `scripts/run_phase7_colab.py` — 3-seed `FedST-Transformer` vs. `FedTwin-STGNN` & $d_b \in \{4, 8, 16, 32\}$ ablation

---

## Manuscript, License & Citation
* **Manuscript:** Currently prepared for peer review; the published paper link and slides will be added here upon acceptance.
* **License:** Released under the [MIT License](LICENSE).
* **Citation:** See [`CITATION.bib`](CITATION.bib) or GitHub's **"Cite this repository"** button ([`CITATION.cff`](CITATION.cff)) to cite **FedTwin-IoV**.

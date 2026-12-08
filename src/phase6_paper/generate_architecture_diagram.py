"""Generate publication-grade End-to-End System Architecture Diagram (fig0, 300 DPI) for FedTwin-IoV."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    fc: str,
    ec: str,
    title_color: str = "#0F172A",
    sub_color: str = "#334155",
    lw: float = 1.4,
    title_fs: float = 9.5,
    sub_fs: float = 7.9,
) -> tuple[float, float, float, float]:
    """Draw a rounded card with centered bold title and crisp multi-line body."""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(
            x + w / 2.0,
            y + h * 0.72,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            x + w / 2.0,
            y + h * 0.34,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_fs,
            color=sub_color,
            linespacing=1.26,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2.0,
            y + h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
    return (x, y, w, h)


def draw_arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#334155",
    lw: float = 1.6,
    ls: str = "-",
    style: str = "-|>",
    rad: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle=style,
        mutation_scale=13,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=5,
    )
    ax.add_patch(arr)


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "savefig.dpi": 300,
    })

    fig, ax = plt.subplots(figsize=(15.0, 8.8), dpi=300, facecolor="white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Main Title
    ax.text(
        0.5,
        0.972,
        "FedTwin-IoV: End-to-End Privacy-Preserving Edge Digital Twin Architecture (Irbid Al-Qasabah)",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.5,
        0.942,
        "Real-World TomTom Orbis Anchoring  •  6 Contiguous RSU-MEC Zones  •  Boundary-Aware FedALA/FedPer ST-GNN  •  29.66 ms C-V2X Cycle",
        ha="center",
        va="center",
        fontsize=9.1,
        color="#475569",
    )

    # Tier Background Bands (extra headroom for tier titles)
    bands = [
        (0.02, 0.025, 0.96, 0.175, "#F8FAFC", "#CBD5E1", "TIER 1 — Physical Urban IoV & Real-World Anchoring"),
        (0.02, 0.232, 0.96, 0.252, "#EFF6FF", "#93C5FD", "TIER 2 — 6 Edge RSU-MEC Twins (Spatially Contiguous Partition, 62 Cross-Zone Links)"),
        (0.02, 0.525, 0.96, 0.165, "#F5F3FF", "#C4B5FD", "TIER 3 — Privacy-Preserving Federated Aggregation Server (Cloud / Municipal Core)"),
        (0.02, 0.722, 0.96, 0.190, "#ECFDF5", "#6EE7B7", "TIER 4 — Real-Time Digital Twin Applications, XAI & Sustainability Impact (SDG 9, 11, 13)"),
    ]
    for bx, by, bw, bh, bfc, bec, blabel in bands:
        bg = FancyBboxPatch(
            (bx, by), bw, bh,
            boxstyle="round,pad=0.004,rounding_size=0.014",
            facecolor=bfc, edgecolor=bec, linewidth=1.2, zorder=1,
        )
        ax.add_patch(bg)
        ax.text(
            bx + 0.014, by + bh - 0.016, blabel,
            ha="left", va="center", fontsize=8.3, fontweight="bold", color="#1E293B", zorder=2,
        )

    # TIER 1 CARDS
    draw_box(
        ax, 0.038, 0.040, 0.292, 0.120,
        "OSMnx Arterial Road Graph",
        "Irbid Al-Qasabah (7.0 × 7.4 km, EPSG:32636)\n2,480 Nodes  |  3,241 Directed Edges  |  225.1 km",
        fc="white", ec="#64748B",
    )
    draw_box(
        ax, 0.354, 0.040, 0.292, 0.120,
        "Real TomTom Orbis API v2 Anchoring",
        "18 Arterial Probe Corridors (3 per RSU Zone)\nWeekday (27.47 km/h) vs. Friday (28.28 km/h)\n2.40% Diurnal MAPE  |  Pearson r = 0.8992",
        fc="white", ec="#0284C7",
    )
    draw_box(
        ax, 0.670, 0.040, 0.292, 0.120,
        "Sparse IoV Fleet & SUMO HBEFA3 Twin",
        "10%–25% Connected Vehicles (C-V2X PC5 Beacons)\nCalibrated Mesoscopic SUMO (49,462 veh/day)\n5-Day Dataset incl. Day 5 Boundary Incident",
        fc="white", ec="#0D9488",
    )

    # TIER 2 CARDS
    draw_box(
        ax, 0.038, 0.248, 0.232, 0.194,
        "RSU-0 … RSU-3 Edge Subgraphs",
        "Local Zone Data Remains Strictly On-Device\n• Causal Forward-Fill + Mask + Sin/Cos ToD\n• Temporal GRU Encoder (h_temp ∈ R^32)\n• 1-Hop Internal Batched GAT Layer\n• Personalized Head (FedPer + FedBN)",
        fc="white", ec="#2563EB",
    )
    draw_box(
        ax, 0.302, 0.248, 0.396, 0.194,
        "Supervised Cross-Zone Boundary Bottleneck & (ε, δ)-DP",
        "8-Dim Compressed Gateway Vector: c_u = tanh(W_c h_u) + N(0, σ²I)\n"
        "• Auxiliary Supervision: 0.15 · L_aux(bnd_aux(c_u), y) prevents collapse\n"
        "• Learnable Gated Residual Fusion: h ← h + σ(g_z) · GELU(W_f c̄_v), σ(g_z)≈0.184\n"
        "• Payload: 3.56 KB/step (114 Gateways) | Tolerates 40% V2I Packet Loss",
        fc="#FEFCE8", ec="#D97706", title_color="#92400E", sub_color="#78350F",
    )
    draw_box(
        ax, 0.730, 0.248, 0.232, 0.194,
        "RSU-4 (Downtown) & RSU-5 (NE)",
        "Heterogeneous Spatial Non-IID Clients\n• Local State Dict: 7,921 params total\n• Shared Backbone: 6,669 params\n• Cold-Start Ready (5%–10% History)\n• Inference: 0.733 ms/window (GPU)",
        fc="white", ec="#2563EB",
    )

    # Bidirectional V2I Boundary arrows inside Tier 2
    draw_arrow(ax, (0.273, 0.345), (0.299, 0.345), color="#D97706", style="<->", lw=1.9)
    draw_arrow(ax, (0.701, 0.345), (0.727, 0.345), color="#D97706", style="<->", lw=1.9)

    # Tier 1 -> Tier 2 arrows
    draw_arrow(ax, (0.184, 0.165), (0.154, 0.244), color="#475569")
    draw_arrow(ax, (0.500, 0.165), (0.500, 0.244), color="#0284C7")
    draw_arrow(ax, (0.816, 0.165), (0.846, 0.244), color="#0D9488")

    # TIER 3 CARD (Federated Server)
    draw_box(
        ax, 0.135, 0.542, 0.730, 0.108,
        "Topology-Weighted Adaptive Federated Aggregation (FedALA + FedPer + FedProx)",
        "Zone Weight: w_z ∝ (0.7 N_z/N + 0.3 B_z/B) · (n_z/n_max)   |   Adaptive Blending: β_z = clip(0.40 + 0.50(1 − n_z/n_max), 0.40, 0.90)\n"
        "• Shared Backbone: 6,669 params (94.0% Uplink Reduction vs. Centralized 288 MB)   • Cold-Start Z0 MAE: 1.535 → 1.122 (−26.9%)",
        fc="white", ec="#7C3AED", title_color="#4C1D95", sub_color="#3B0764",
    )

    # Tier 2 <-> Tier 3 arrows
    draw_arrow(ax, (0.190, 0.446), (0.265, 0.538), color="#7C3AED", style="<->", lw=1.8)
    draw_arrow(ax, (0.810, 0.446), (0.735, 0.538), color="#7C3AED", style="<->", lw=1.8)
    ax.text(0.115, 0.506, "Shared Weights Only\n(Zero Raw GPS Upload)", fontsize=7.5, fontweight="bold", color="#5B21B6", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#C4B5FD"), zorder=6)
    ax.text(0.885, 0.506, "30% RSU Dropout\nResilient (MAE 1.263)", fontsize=7.5, fontweight="bold", color="#5B21B6", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#C4B5FD"), zorder=6)

    # TIER 4 CARDS (Applications with clear horizontal separation)
    draw_box(
        ax, 0.036, 0.738, 0.214, 0.134,
        "Predictive Eco-Routing",
        "Pareto Time–CO₂ Optimization\n−0.60% to −1.19% City CO₂\n188–372 tCO₂/yr & Up to\n161,228 L Fuel/yr Saved",
        fc="white", ec="#059669", title_color="#065F46", sub_fs=7.6,
    )
    draw_box(
        ax, 0.273, 0.738, 0.214, 0.134,
        "Closed-Loop SUMO TraCI",
        "Hysteresis & Detour Guard\n+1.97% IoV Delay Reduction\n+3.57% Legacy Car Spillover\nZero Flash-Crowd Oscillation",
        fc="white", ec="#059669", title_color="#065F46", sub_fs=7.6,
    )
    draw_box(
        ax, 0.511, 0.738, 0.214, 0.134,
        "Emergency Ambulance Routing",
        "4 Major Irbid Hospitals\n(Basma, Rahma, Specialty, Nafis)\n−27.9s to −196.3s Saved\n(Mean −108.1s / Up to 16.0%)",
        fc="white", ec="#DC2626", title_color="#991B1B", sub_fs=7.6,
    )
    draw_box(
        ax, 0.749, 0.738, 0.214, 0.134,
        "XAI Attention & Privacy",
        "Real Edge α_ij Interpretability\nFormal (ε=2.52, δ=1e-5)-DP\n98.8 GB/yr Cloud Bandwidth\nSaved (SDG 9, 11, 13)",
        fc="white", ec="#0284C7", title_color="#075985", sub_fs=7.6,
    )

    # Arrows Tier 3 -> Tier 4
    draw_arrow(ax, (0.24, 0.654), (0.143, 0.734), color="#059669")
    draw_arrow(ax, (0.42, 0.654), (0.380, 0.734), color="#059669")
    draw_arrow(ax, (0.58, 0.654), (0.618, 0.734), color="#DC2626")
    draw_arrow(ax, (0.76, 0.654), (0.856, 0.734), color="#0284C7")

    out_path = PROJECT_ROOT / "outputs" / "maps" / "fig0_fedtwin_system_architecture.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()

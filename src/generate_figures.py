"""Generate publication-quality figures directly from experimental outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.hydraulic_graph import build_hydraulic_graph

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE = {
    "HydroPI": "#0F4C81",
    "Vanilla": "#4F86C6",
    "Mass": "#2A9D8F",
    "Head": "#E9C46A",
    "AE": "#E76F51",
    "PCA": "#6C757D",
    "Burst": "#2A9D8F",
    "Cyber": "#C1121F",
    "Normal": "#6C757D",
}


def plot_fig1_networks() -> None:
    """Plot real spatial topologies of C-Town (BATADAL) and L-Town (BattLeDIM)."""
    _, g_c = build_hydraulic_graph(ROOT / "data" / "batadal" / "CTOWN.INP")
    _, g_l = build_hydraulic_graph(ROOT / "data" / "battledim" / "L-TOWN.inp")

    c_sensors = [
        "J280", "J269", "J300", "J256", "J289", "J415",
        "J302", "J306", "J307", "J317", "J14", "J422",
    ]
    c_s_idx = [g_c.node_to_idx[n] for n in c_sensors if n in g_c.node_to_idx]

    import pandas as pd
    p18_cols = list(pd.read_csv(ROOT / "data" / "battledim" / "2018_SCADA_Pressures.csv", sep=";", nrows=1).columns)[1:]
    l_s_idx = [g_l.node_to_idx[c] for c in p18_cols if c in g_l.node_to_idx]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))

    for ax, g, s_idx, title in [
        (axes[0], g_c, c_s_idx, "(a) C-Town Network (396 Nodes, 444 Links)"),
        (axes[1], g_l, l_s_idx, "(b) L-Town Network (785 Nodes, 909 Links)"),
    ]:
        coords = g.node_coords
        # Draw pipes
        for e in range(len(g.edge_src)):
            u, v = g.edge_src[e], g.edge_dst[e]
            ax.plot(
                [coords[u, 0], coords[v, 0]],
                [coords[u, 1], coords[v, 1]],
                color="#B8C4CE",
                linewidth=0.75 if g.edge_is_pipe[e] else 1.5,
                alpha=0.85,
                zorder=1,
            )
        # Draw junctions
        non_src = ~g.node_is_source
        sc = ax.scatter(
            coords[non_src, 0], coords[non_src, 1],
            c=g.node_elevation[non_src], cmap="viridis",
            s=8, alpha=0.8, zorder=2, label="Junctions (elevation)"
        )
        # Draw tanks / reservoirs
        src_idx = np.where(g.node_is_source)[0]
        ax.scatter(
            coords[src_idx, 0], coords[src_idx, 1],
            marker="s", s=45, color="#1D3557", edgecolor="white", linewidth=0.7,
            zorder=4, label="Tanks and reservoirs"
        )
        # Draw SCADA pressure sensors
        ax.scatter(
            coords[s_idx, 0], coords[s_idx, 1],
            marker="^", s=48, color="#D62828", edgecolor="white", linewidth=0.6,
            zorder=5, label=f"Metered pressure nodes ({len(s_idx)})"
        )
        ax.set_title(title, pad=8, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD")
        cbar = fig.colorbar(sc, ax=ax, fraction=0.038, pad=0.02)
        cbar.set_label("Elevation (m)", fontsize=8)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_network_topology.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_batadal() -> None:
    """Plot BATADAL held-out test set attack detection trace and comparative metrics."""
    with open(RESULTS_DIR / "exp1_batadal_results.json") as f:
        res = json.load(f)
    traces = np.load(RESULTS_DIR / "exp1_batadal_traces.npz")
    y_test = traces["y_test"]
    events = traces["events"]
    pi_trace = traces["HydroPI_GNN"]
    ae_trace = traces["Dense_AE"]
    pi_thr = float(traces["pi_threshold"][0])

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel (a): Time-series anomaly trace over held-out test set (log scale so all 7 attacks are clearly visible)
    ax = axes[0]
    t = np.arange(len(y_test))
    trace_pos = np.maximum(pi_trace, 0.08)
    ymax = max(float(np.max(trace_pos)) * 2.8, 1e4)
    for idx, (s, e) in enumerate(events):
        ax.axvspan(s, e, color="#F4A261", alpha=0.28, label="Ground-truth attack" if idx == 0 else None)
        ax.text((s + e) / 2.0, ymax * 0.55, f"A{idx + 8}", ha="center", va="bottom", fontsize=7.5, color="#8C2D19", fontweight="bold")
    ax.plot(t, trace_pos, color=PALETTE["HydroPI"], linewidth=1.0, label="HydroPI-GNN score")
    ax.axhline(pi_thr, color=PALETTE["Cyber"], linestyle="--", linewidth=1.1, label="Calibrated threshold")
    ax.set_yscale("log")
    ax.set_ylim(0.08, ymax)
    ax.set_xlim(0, len(t))
    ax.set_xlabel("Held-out test horizon (hours)")
    ax.set_ylabel("Composite physics-graph score (log)")
    ax.set_title("(a) Detection Trace Across BATADAL Test Attacks 8 to 14", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel (b): Grouped bar chart across models
    ax2 = axes[1]
    models = ["PCA_SPE", "Dense_AE", "Vanilla_GNN", "HydroPI_GNN"]
    labels = ["PCA SPE", "Dense AE", "Vanilla GNN", "HydroPI-GNN"]
    metrics = ["S_total", "S_TTD", "S_CLF", "F1", "AUROC"]
    metric_labels = ["S (Total)", "S_TTD", "S_CLF", "F1", "AUROC"]
    colors = [PALETTE["PCA"], PALETTE["AE"], PALETTE["Vanilla"], PALETTE["HydroPI"]]

    x = np.arange(len(metrics))
    width = 0.19
    for i, (m, lab, col) in enumerate(zip(models, labels, colors)):
        vals = [res[m][k] for k in metrics]
        bars = ax2.bar(x + (i - 1.5) * width, vals, width, label=lab, color=col, edgecolor="white", linewidth=0.5)
        if m == "HydroPI_GNN":
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PALETTE["HydroPI"])

    ax2.set_xticks(x)
    ax2.set_xticklabels(metric_labels)
    ax2.set_ylim(0.0, 1.12)
    ax2.set_ylabel("Score")
    ax2.set_title("(b) BATADAL Official Test Benchmark Metrics", fontweight="bold")
    ax2.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.9)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_batadal_cyber.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_hcr() -> None:
    """Plot Experiment 3 Joint Burst vs Cyber FDIA Diagnostic Plane and Confusion Matrix."""
    with open(RESULTS_DIR / "exp3_cyber_physical_results.json") as f:
        res = json.load(f)
    npz = np.load(RESULTS_DIR / "exp3_hcr_distributions.npz")
    y = npz["y_3class"]
    hcr = npz["hcr_pi"]
    maxr = npz["maxr_pi"]

    tau_hcr = res["HydroPI_GNN"].get("frozen_tau_hcr", res["HydroPI_GNN"].get("tau_hcr", 1.9))
    cm = np.array(res["HydroPI_GNN"]["confusion_matrix"], dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel (a): Distribution of Multi-Hop Hydraulic Consistency Ratio across regimes (log-friendly crisp box + jitter)
    ax = axes[0]
    rng = np.random.default_rng(42)
    groups = [
        (0, "Normal\nOperation", PALETTE["Normal"]),
        (1, "Physical\nPipe Burst", PALETTE["Burst"]),
        (2, "Stealthy\nCyber FDIA", PALETTE["Cyber"]),
    ]
    data_list = [np.clip(hcr[y == g[0]], 0.05, 22.0) for g in groups]
    positions = [1, 2, 3]
    bp = ax.boxplot(
        data_list,
        positions=positions,
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", linewidth=1.8),
        whiskerprops=dict(color="#555555", linewidth=1.0),
        capprops=dict(color="#555555", linewidth=1.0),
    )
    for patch, (_, _, col) in zip(bp["boxes"], groups):
        patch.set_facecolor(col)
        patch.set_alpha(0.28)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.3)

    for pos, (cls, _, col), vals in zip(positions, groups, data_list):
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(pos + jitter, vals, color=col, s=22, alpha=0.78, edgecolor="white", linewidth=0.35, zorder=4)
        med = float(np.median(hcr[y == cls]))
        ax.text(pos + 0.25, med, f"Med {med:.2f}", va="center", ha="left", fontsize=7.8, fontweight="bold", color=col)

    ax.axhline(tau_hcr, color=PALETTE["HydroPI"], linestyle="--", linewidth=1.3, label=f"HCR cyber boundary ({tau_hcr:.2f})")
    ax.set_xticks(positions)
    ax.set_xticklabels([g[1] for g in groups])
    ax.set_ylabel("Multi-Hop Hydraulic Consistency Ratio (MH-HCR)")
    ax.set_title("(a) MH-HCR Separation Across Operational Regimes", fontweight="bold")
    ax.set_xlim(0.45, 3.72)
    ax.set_ylim(0, 14.5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel (b): Row-normalized confusion matrix for HydroPI-GNN + MH-HCR
    ax2 = axes[1]
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    im = ax2.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    cls_labels = ["Normal", "Physical\nBurst", "Cyber\nFDIA"]
    ax2.set_xticks([0, 1, 2])
    ax2.set_yticks([0, 1, 2])
    ax2.set_xticklabels(cls_labels)
    ax2.set_yticklabels(cls_labels)
    ax2.set_xlabel("Predicted event class")
    ax2.set_ylabel("True event class")
    ax2.set_title("(b) HydroPI-GNN 3-Class Confusion Matrix", fontweight="bold")
    for i in range(3):
        for j in range(3):
            val = cm_norm[i, j]
            cnt = int(cm[i, j])
            txt_col = "white" if val > 0.55 else "#111111"
            ax2.text(j, i, f"{val * 100:.1f}%\n(n={cnt})", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Recall proportion")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_hcr_discrimination.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_ablation_and_localization() -> None:
    """Plot Experiment 4 Sensor-Occlusion Ablation and Experiment 2 BattLeDIM Localization."""
    with open(RESULTS_DIR / "exp4_ablation_results.json") as f:
        res4 = json.load(f)
    with open(RESULTS_DIR / "exp2_battledim_results.json") as f:
        res2 = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1))

    # Panel (a): Full-network head reconstruction RMSE under 0%, 20%, 40%, 60% sensor dropout
    ax = axes[0]
    rates = [0, 20, 40, 60]
    rate_keys = [f"{r}%" for r in rates]
    curves = [
        ("HydroPI_GNN_Full", "HydroPI-GNN (Full)", PALETTE["HydroPI"], "o", "-"),
        ("PIGNN_MassOnly", "PI-GNN (Mass only)", PALETTE["Mass"], "s", "--"),
        ("PIGNN_HeadOnly", "PI-GNN (Head only)", PALETTE["Head"], "^", "-."),
        ("Vanilla_GNN", "Vanilla GNN (No physics)", PALETTE["Vanilla"], "d", ":"),
        ("MLP_Baseline", "MLP Baseline (No graph)", PALETTE["AE"], "x", ":"),
    ]
    for key, lab, col, mk, ls in curves:
        ys = [res4[key][rk]["full_network_RMSE_m"] for rk in rate_keys]
        ax.plot(rates, ys, label=lab, color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=5.5)

    ax.set_xticks(rates)
    ax.set_xticklabels([f"{r}%" for r in rates])
    ax.set_xlabel("Random sensor occlusion rate")
    ax.set_ylabel("Full-network nodal head RMSE (m)")
    ax.set_title("(a) Hydraulic Reconstruction Under Sensor Occlusion", fontweight="bold")
    all_ys = [res4[k][rk]["full_network_RMSE_m"] for k, _, _, _, _ in curves for rk in rate_keys]
    ax.set_ylim(min(all_ys) - 0.12, max(all_ys) + 0.14)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.62), frameon=True, framealpha=0.94, fontsize=7.8)
    ax.grid(linestyle=":", alpha=0.4)

    # Panel (b): BattLeDIM 2019 L-Town Localization Distance (Top-1 and Top-10 shortest pipe distance)
    ax2 = axes[1]
    m_keys = ["Nearest_Sensor_Diurnal", "MLP_Baseline", "Vanilla_GNN", "HydroPI_GNN"]
    m_labs = ["Nearest\nSensor", "MLP\nBaseline", "Vanilla\nGNN", "HydroPI-\nGNN"]
    d1 = [res2[k]["mean_top1_dist_m"] for k in m_keys]
    d10 = [res2[k]["mean_top10_dist_m"] for k in m_keys]
    x = np.arange(len(m_keys))
    w = 0.34
    b1 = ax2.bar(x - w / 2, d1, w, label="Mean Top-1 pipe distance (m)", color=PALETTE["HydroPI"], edgecolor="white")
    b2 = ax2.bar(x + w / 2, d10, w, label="Mean Top-10 pipe distance (m)", color=PALETTE["Mass"], edgecolor="white")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2.0, h + 12, f"{h:.0f}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(m_labs)
    ax2.set_ylabel("Shortest hydraulic pipe distance (m)")
    ax2.set_title("(b) BattLeDIM 2019 Leak Localization Error (Lower is Better)", fontweight="bold")
    ax2.set_ylim(0, max(d1) * 1.22)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_ablation_localization.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_networks()
    plot_fig2_batadal()
    plot_fig3_hcr()
    plot_fig4_ablation_and_localization()
    print(f"Generated all 4 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()

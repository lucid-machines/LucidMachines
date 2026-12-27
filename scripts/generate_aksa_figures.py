#!/usr/bin/env python3
"""Generate publication-grade vector figures for the Aksa ICML/NeurIPS paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[1] / "papers" / "paper1_aksa"

# Exact measured Table 1 results (VanillaMixtralMoE 199.5M, 85.3% routed experts,
# 6.14M tokens x 3 seeds, A100-SXM4-40GB, paper1_vanilla_mixtral_neurips_3seed.json)
TABLE1_POINTS = [
    {"name": "Aksa + Muon/8-bit", "exp_bp": 0.3298, "tot_bp": 0.6274, "val": 5.4045, "std": 0.0107, "tok_s": 17598.5, "color": "#0F766E", "marker": "*", "size": 260, "dx": 0.04, "dy": -0.012},
    {"name": "Aksa (Pure)", "exp_bp": 0.3446, "tot_bp": 1.2807, "val": 5.4572, "std": 0.0140, "tok_s": 18881.5, "color": "#2563EB", "marker": "D", "size": 120, "dx": 0.04, "dy": -0.018},
    {"name": "Aksa-Random", "exp_bp": 0.3446, "tot_bp": 1.2807, "val": 5.5002, "std": 0.0067, "tok_s": 19109.8, "color": "#64748B", "marker": "s", "size": 75, "dx": 0.04, "dy": -0.005},
    {"name": "APOLLO (r=16)", "exp_bp": 0.3755, "tot_bp": 1.4961, "val": 5.5092, "std": 0.0267, "tok_s": 16698.1, "color": "#D97706", "marker": "^", "size": 85, "dx": 0.05, "dy": 0.006},
    {"name": "Fira (r=16)", "exp_bp": 0.3755, "tot_bp": 1.4961, "val": 5.5647, "std": 0.0340, "tok_s": 8742.4, "color": "#DC2626", "marker": "v", "size": 85, "dx": 0.05, "dy": 0.004},
    {"name": "GaLore (r=16)", "exp_bp": 0.3755, "tot_bp": 1.4961, "val": 5.8104, "std": 0.0184, "tok_s": 9889.7, "color": "#9333EA", "marker": "P", "size": 85, "dx": 0.05, "dy": -0.006},
    {"name": "Muon + 8-bit AdamW", "exp_bp": 2.0425, "tot_bp": 2.0883, "val": 5.5132, "std": 0.0210, "tok_s": 20191.8, "color": "#475569", "marker": "o", "size": 80, "dx": 0.18, "dy": 0.006},
    {"name": "AdamW (FP32)", "exp_bp": 8.0000, "tot_bp": 8.0000, "val": 5.4936, "std": 0.0176, "tok_s": 23772.7, "color": "#111827", "marker": "o", "size": 85, "dx": -3.1, "dy": -0.024},
]


def plot_fig1_pareto() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=240)

    # Panel A: Val Loss vs Expert Optimizer State (log x-axis)
    for pt in TABLE1_POINTS:
        ax1.errorbar(
            pt["exp_bp"],
            pt["val"],
            yerr=pt["std"],
            fmt="none",
            ecolor=pt["color"],
            elinewidth=1.3,
            capsize=3,
            alpha=0.85,
            zorder=3,
        )
        ax1.scatter(
            pt["exp_bp"],
            pt["val"],
            s=pt["size"],
            c=pt["color"],
            marker=pt["marker"],
            edgecolors="white",
            linewidths=0.7,
            zorder=4,
        )
        x_txt = pt["exp_bp"] * (1.14 if pt["dx"] >= 0 else 0.42)
        ax1.text(
            x_txt,
            pt["val"] + pt["dy"],
            pt["name"],
            fontsize=8.5,
            fontweight="bold" if "Aksa" in pt["name"] and "Random" not in pt["name"] else "normal",
            color=pt["color"],
            va="center",
        )

    ax1.set_xscale("log")
    ax1.set_xlim(0.24, 12.0)
    ax1.set_ylim(5.36, 5.86)
    ax1.set_xlabel("Tier-2 Expert Optimizer State (Bytes / Param, log scale)")
    ax1.set_ylabel("Validation Loss (lower is better)")
    ax1.set_title("(a) Memory-Quality Pareto Frontier (200M Mixtral MoE)")
    ax1.annotate(
        "Better\n(lower loss,\nless memory)",
        xy=(0.28, 5.39),
        xytext=(0.55, 5.375),
        fontsize=8,
        color="#0F766E",
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.2),
    )

    # Panel B: Val Loss vs A100 Throughput (tok/s)
    for pt in TABLE1_POINTS:
        ax2.errorbar(
            pt["tok_s"] / 1000.0,
            pt["val"],
            yerr=pt["std"],
            fmt="none",
            ecolor=pt["color"],
            elinewidth=1.3,
            capsize=3,
            alpha=0.85,
            zorder=3,
        )
        ax2.scatter(
            pt["tok_s"] / 1000.0,
            pt["val"],
            s=pt["size"],
            c=pt["color"],
            marker=pt["marker"],
            edgecolors="white",
            linewidths=0.7,
            zorder=4,
        )
        dx_k = 0.35 if pt["tok_s"] < 21000 else -4.6
        dy_k = pt["dy"]
        if pt["name"] == "Aksa-Random":
            dy_k = 0.015
        elif pt["name"] == "APOLLO (r=16)":
            dx_k = -4.2
            dy_k = 0.014
        elif pt["name"] == "Muon + 8-bit AdamW":
            dx_k = -0.2
            dy_k = 0.022
        ax2.text(
            pt["tok_s"] / 1000.0 + dx_k,
            pt["val"] + dy_k,
            pt["name"],
            fontsize=8.5,
            fontweight="bold" if "Aksa" in pt["name"] and "Random" not in pt["name"] else "normal",
            color=pt["color"],
            va="center",
        )

    ax2.set_xlim(7.5, 25.5)
    ax2.set_ylim(5.36, 5.86)
    ax2.set_xlabel("Measured A100-SXM4-40GB Throughput (k tok/s)")
    ax2.set_ylabel("Validation Loss (lower is better)")
    ax2.set_title("(b) Speed-Quality Trade-off (3 Seeds, 6.14M Tokens)")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_pareto.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig1_pareto.png", bbox_inches="tight", dpi=240)
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'fig1_pareto.pdf'} and fig1_pareto.png (n={len(np.arange(len(TABLE1_POINTS)))})")


if __name__ == "__main__":
    plot_fig1_pareto()

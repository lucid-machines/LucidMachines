#!/usr/bin/env python3
"""Generate publication-grade vector figures for the Aksa ICML/NeurIPS paper directly from benchmark JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "papers" / "paper1_aksa"

STYLE_MAP: dict[str, dict[str, Any]] = {
    "centroid_steer_tail": {"name": "Aksa + Muon/8-bit", "color": "#0F766E", "marker": "*", "size": 260, "dx": 0.04, "dy": -0.012},
    "centroid_pure": {"name": "Aksa (Pure)", "color": "#2563EB", "marker": "D", "size": 120, "dx": 0.04, "dy": -0.018},
    "centroid_pure_random": {"name": "Aksa-Random", "color": "#64748B", "marker": "s", "size": 75, "dx": 0.04, "dy": -0.005},
    "apollo_r16": {"name": "APOLLO (r=16)", "color": "#D97706", "marker": "^", "size": 85, "dx": 0.05, "dy": 0.006},
    "fira_r16": {"name": "Fira (r=16)", "color": "#DC2626", "marker": "v", "size": 85, "dx": 0.05, "dy": 0.004},
    "galore_r16": {"name": "GaLore (r=16)", "color": "#9333EA", "marker": "P", "size": 85, "dx": 0.05, "dy": -0.006},
    "muon_adamw_8bit": {"name": "Muon + 8-bit AdamW", "color": "#475569", "marker": "o", "size": 80, "dx": 0.18, "dy": 0.006},
    "adamw": {"name": "AdamW (FP32)", "color": "#111827", "marker": "o", "size": 85, "dx": -3.1, "dy": -0.024},
}


def load_points_from_json(base_json: Path, override_json: Path | None = None) -> list[dict[str, Any]]:
    data = json.loads(base_json.read_text(encoding="utf-8"))
    ms = dict(data.get("multi_seed", {}))
    if override_json is not None and override_json.is_file():
        ov = json.loads(override_json.read_text(encoding="utf-8"))
        ms.update(ov.get("multi_seed", {}))
    points: list[dict[str, Any]] = []
    for key, style in STYLE_MAP.items():
        if key not in ms:
            continue
        row = ms[key]
        mem = row.get("memory", {})
        points.append(
            {
                **style,
                "exp_bp": float(mem.get("expert_bytes_per_param", 0.0)),
                "tot_bp": float(mem.get("total_bytes_per_param", 0.0)),
                "val": float(row["val_loss_mean"]),
                "std": float(row["val_loss_std"]),
                "tok_s": float(row["tok_per_s_mean"]),
            }
        )
    if not points:
        raise ValueError(f"No recognized multi_seed entries found in {base_json}")
    return points


def plot_fig1_pareto(points: list[dict[str, Any]]) -> None:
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
    for pt in points:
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
    for pt in points:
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
    print(f"Saved {OUT_DIR / 'fig1_pareto.pdf'} and fig1_pareto.png ({len(points)} optimizers)")


def plot_fig2_sensitivity(sens_json: Path) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(sens_json.read_text(encoding="utf-8"))
    rank_rows = data["rank_sweep"]
    tail_rows = data["tail_scale_sweep"]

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=240)

    # Panel A: Rank r sensitivity (loss + expert B/p twin axis)
    ranks = [r["rank"] for r in rank_rows]
    r_vals = [r["final_val_loss"] for r in rank_rows]
    r_bp = [r["exp_B_per_p"] for r in rank_rows]
    ax1.plot(ranks, r_vals, marker="D", lw=2.0, markersize=7, color="#2563EB", label="Val Loss")
    for x, y, bp in zip(ranks, r_vals, r_bp):
        ax1.annotate(f"{y:.3f}\n({bp:.2f} B/p)", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#1E3A8A")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ranks)
    ax1.set_xticklabels([str(r) for r in ranks])
    ax1.set_ylim(5.32, 5.42)
    ax1.set_xlabel("Two-Sided Triangular Core Rank $r$ ($\\lambda_{\\mathrm{tail}} = 0.5$)")
    ax1.set_ylabel("Validation Loss (lower is better)")
    ax1.set_title("(a) Core Rank Sensitivity (Stable Across $8\\times$ Rank Range)")

    # Panel B: Zero-byte tail_scale U-curve
    tails = [t["tail_scale"] for t in tail_rows]
    t_vals = [t["final_val_loss"] for t in tail_rows]
    ax2.plot(tails, t_vals, marker="o", lw=2.0, markersize=7, color="#0F766E")
    best_idx = int(min(range(len(t_vals)), key=lambda i: t_vals[i]))
    ax2.scatter([tails[best_idx]], [t_vals[best_idx]], s=180, marker="*", color="#DC2626", zorder=5, label=f"Optimum ($\\lambda_{{tail}}={tails[best_idx]}$)")
    for x, y in zip(tails, t_vals):
        ax2.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#134E4A")
    ax2.set_ylim(5.30, 5.98)
    ax2.set_xlabel("Zero-Byte Residual Tail Scale $\\lambda_{\\mathrm{tail}}$ ($r = 16$, $0.519$ B/p constant)")
    ax2.set_ylabel("Validation Loss (lower is better)")
    ax2.set_title("(b) Zero-Byte Orthogonal Residual Tail Ablation")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_sensitivity.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_sensitivity.png", bbox_inches="tight", dpi=240)
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'fig2_sensitivity.pdf'} and fig2_sensitivity.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Aksa paper figures from benchmark JSON.")
    parser.add_argument(
        "--table1_json",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "paper1_vanilla_mixtral_neurips_3seed.json",
    )
    parser.add_argument("--aksa_override_json", type=Path, default=None)
    parser.add_argument(
        "--sensitivity_json",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "aksa_sensitivity.json",
    )
    args = parser.parse_args()
    if args.table1_json.is_file():
        pts = load_points_from_json(args.table1_json, args.aksa_override_json)
        plot_fig1_pareto(pts)
    if args.sensitivity_json.is_file():
        plot_fig2_sensitivity(args.sensitivity_json)


if __name__ == "__main__":
    main()

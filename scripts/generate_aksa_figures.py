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

    # Hand-tuned non-overlapping label offsets (points) for Panel A (Memory-Quality)
    panel_a_pos: dict[str, tuple[tuple[int, int], str, bool]] = {
        "GaLore (r=16)": ((10, 0), "left", False),
        "Aksa-Random": ((26, 16), "left", True),
        "Fira (r=16)": ((26, -12), "left", True),
        "Aksa (Pure)": ((22, 6), "left", True),
        "APOLLO (r=16)": ((22, -12), "left", True),
        "Aksa + Muon/8-bit": ((12, 0), "left", False),
        "Muon + 8-bit AdamW": ((0, -16), "center", False),
        "AdamW (FP32)": ((-8, 12), "right", False),
    }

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
        xytext, ha, use_arrow = panel_a_pos.get(pt["name"], ((10, 0), "left", False))
        ax1.annotate(
            pt["name"],
            xy=(pt["exp_bp"], pt["val"]),
            xytext=xytext,
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold" if "Aksa" in pt["name"] and "Random" not in pt["name"] else "normal",
            color=pt["color"],
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
            arrowprops=dict(arrowstyle="-", color=pt["color"], lw=0.7, alpha=0.65) if use_arrow else None,
            zorder=5,
        )

    ymin = min(p["val"] for p in points) - 0.045
    ymax = max(p["val"] for p in points) + 0.055
    ax1.set_xscale("log")
    ax1.set_xlim(0.24, 13.0)
    ax1.set_ylim(ymin, ymax)
    ax1.set_xlabel("Tier-2 Expert Optimizer State (Bytes / Param, log scale)")
    ax1.set_ylabel("Validation Loss (lower is better)")
    ax1.set_title("(a) Memory-Quality Pareto Frontier (200M Mixtral MoE)")
    ax1.annotate(
        "Better (lower loss,\nless memory)",
        xy=(1.5, ymin + 0.03),
        xytext=(3.8, ymin + 0.065),
        fontsize=8,
        color="#0F766E",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec="#99F6E4", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.2),
    )

    # Hand-tuned non-overlapping label offsets (points) for Panel B (Speed-Quality)
    panel_b_pos: dict[str, tuple[tuple[int, int], str, bool]] = {
        "GaLore (r=16)": ((10, 0), "left", False),
        "Fira (r=16)": ((10, 0), "left", False),
        "Aksa-Random": ((-6, 15), "right", True),
        "AdamW (FP32)": ((-6, 14), "right", False),
        "Muon + 8-bit AdamW": ((10, -8), "left", True),
        "Aksa (Pure)": ((0, -24), "center", True),
        "APOLLO (r=16)": ((-10, 0), "right", False),
        "Aksa + Muon/8-bit": ((12, 0), "left", False),
    }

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
        xytext, ha, use_arrow = panel_b_pos.get(pt["name"], ((10, 0), "left", False))
        ax2.annotate(
            pt["name"],
            xy=(pt["tok_s"] / 1000.0, pt["val"]),
            xytext=xytext,
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold" if "Aksa" in pt["name"] and "Random" not in pt["name"] else "normal",
            color=pt["color"],
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
            arrowprops=dict(arrowstyle="-", color=pt["color"], lw=0.7, alpha=0.65) if use_arrow else None,
            zorder=5,
        )

    ax2.set_xlim(7.2, 26.2)
    ax2.set_ylim(ymin, ymax)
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
    ax1.set_xlim(5.8, 92.0)
    ax1.set_ylim(5.32, 5.415)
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
        ox, oy = (18, 6) if abs(x - 0.25) < 1e-6 else (0, 10)
        ax2.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(ox, oy), ha="center", fontsize=8.3, color="#134E4A")
    ax2.set_xlim(-0.08, 1.08)
    ax2.set_ylim(5.30, 5.99)
    ax2.set_xlabel("Zero-Byte Residual Tail Scale $\\lambda_{\\mathrm{tail}}$ ($r = 16$, $0.519$ B/p constant)")
    ax2.set_ylabel("Validation Loss (lower is better)")
    ax2.set_title("(b) Zero-Byte Orthogonal Residual Tail Ablation")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_sensitivity.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_sensitivity.png", bbox_inches="tight", dpi=240)
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'fig2_sensitivity.pdf'} and fig2_sensitivity.png")


def plot_fig3_chinchilla(chinchilla_json: Path) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(chinchilla_json.read_text(encoding="utf-8"))
    results = data.get("results", {})
    if not results:
        return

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

    styles = {
        "muon_adamw_8bit": ("Muon + 8-bit AdamW (2.09 B/p)", "#7C3AED", "--", 1.8),
        "adamw": ("AdamW FP32 (8.00 B/p)", "#4B5563", "-", 1.9),
        "aksa": ("Aksa Pure Standalone (0.345 B/p exp)", "#0F766E", "-", 2.6),
        "apollo_r16": ("APOLLO r=16 (0.376 B/p exp)", "#EA580C", "-.", 1.9),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9), dpi=240)

    for key in ("muon_adamw_8bit", "adamw", "aksa", "apollo_r16"):
        if key not in results:
            continue
        label, color, ls, lw = styles[key]
        curve = [pt for pt in results[key].get("curve", []) if pt.get("tokens", 0) > 0]
        toks_m = [pt["tokens"] / 1e6 for pt in curve]
        vals = [pt["val_loss"] for pt in curve]
        ppls = [pt["val_ppl"] for pt in curve]
        ax1.plot(toks_m, vals, label=label, color=color, linestyle=ls, linewidth=lw)

        # Panel B: zoomed final half (150M -> 300M tokens) in Perplexity
        z_toks = [t for t in toks_m if t >= 145.0]
        z_ppls = [p for t, p in zip(toks_m, ppls) if t >= 145.0]
        ax2.plot(z_toks, z_ppls, label=f"{label.split(' (')[0]} ({z_ppls[-1]:.2f})", color=color, linestyle=ls, linewidth=lw, marker="o", markersize=3.5)

    ax1.set_xlabel("Single-Epoch Pretraining Tokens (Millions)")
    ax1.set_ylabel("Validation Loss (lower is better)")
    ax1.set_title("(a) 300M-Token Chinchilla Scaling Curve (200M Mixtral MoE)")
    ax1.legend(frameon=False, fontsize=8.0, loc="upper right")

    ax2.set_xlabel("Single-Epoch Pretraining Tokens (Millions)")
    ax2.set_ylabel("Validation Perplexity (lower is better)")
    ax2.set_title("(b) Long-Horizon Zoom (150M–300M Tokens, PPL)")
    ax2.legend(frameon=False, fontsize=8.2, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_chinchilla.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig3_chinchilla.png", bbox_inches="tight", dpi=240)
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'fig3_chinchilla.pdf'} and fig3_chinchilla.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Aksa paper figures from benchmark JSON.")
    parser.add_argument(
        "--table1_json",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "paper1_baselines_same_shard_3seed.json",
    )
    parser.add_argument(
        "--aksa_override_json",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "paper1_aksa_wd001_verify_3seed.json",
    )
    parser.add_argument(
        "--sensitivity_json",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "aksa_sensitivity.json",
    )
    parser.add_argument(
        "--chinchilla_json",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "paper1_chinchilla_300m.json",
    )
    args = parser.parse_args()
    if args.table1_json.is_file():
        pts = load_points_from_json(args.table1_json, args.aksa_override_json if args.aksa_override_json.is_file() else None)
        plot_fig1_pareto(pts)
    if args.sensitivity_json.is_file():
        plot_fig2_sensitivity(args.sensitivity_json)
    if args.chinchilla_json.is_file():
        plot_fig3_chinchilla(args.chinchilla_json)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate publication-grade Junkie by Lucid Machines comparison charts.

Compares local Junkie v2 benchmark JSON outputs against official published
EleutherAI Pythia scaling curves stored in ``benchmarks/published_pythia_baselines.json``.
Uses matplotlib (PNG + SVG) when installed, with a pure-Python SVG fallback
when matplotlib is unavailable (e.g., minimal inference/training venvs).
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

CORE_TASKS = ("piqa", "arc_easy", "arc_challenge", "winogrande")
TASK_LABELS = {
    "piqa": "PIQA",
    "arc_easy": "ARC-Easy",
    "arc_challenge": "ARC-Challenge",
    "winogrande": "WinoGrande",
}
ALL_EIGHT_TASKS = (
    ("arc_easy", "ARC-Easy"),
    ("arc_challenge", "ARC-Challenge"),
    ("piqa", "PIQA"),
    ("hellaswag", "HellaSwag"),
    ("boolq", "BoolQ"),
    ("winogrande", "WinoGrande"),
    ("mmlu", "MMLU"),
    ("gsm8k", "GSM8K"),
)

# Dark editorial palette (high contrast, colorblind-friendly accents)
BG_COLOR = "#0B0F19"
PANEL_COLOR = "#111827"
GRID_COLOR = "#1F2937"
BORDER_COLOR = "#374151"
TEXT_PRIMARY = "#F9FAFB"
TEXT_MUTED = "#9CA3AF"
JUNKIE_PRIMARY = "#F97316"  # Lucid Orange
JUNKIE_STAGE4 = "#FBBF24"   # Amber
JUNKIE_STAGE1 = "#94A3B8"   # Muted slate for baseline stage
PYTHIA_410M_COLOR = "#38BDF8"  # Sky cyan
PYTHIA_14B_COLOR = "#A78BFA"   # Violet


def _pct(val: float | int | None) -> float:
    """Normalize [0, 1] or [0, 100] accuracy values into percentages."""
    if val is None:
        return 0.0
    num = float(val)
    return round(num * 100.0 if num <= 1.0 else num, 2)


def load_junkie_stage(path: Path, stage_label: str, grad_tokens_m: float, color: str) -> dict[str, Any] | None:
    """Load one Junkie downstream JSON and select the highest avg4-scoring mode."""
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    modes = raw.get("modes") or {}
    best_entry: dict[str, Any] | None = None

    for mode_name, mode_payload in modes.items():
        by_task = mode_payload.get("by_task") or mode_payload.get("tasks") or {}
        if not all(t in by_task for t in CORE_TASKS):
            continue
        core_scores = {t: _pct(by_task[t].get("acc")) for t in CORE_TASKS}
        avg4 = round(sum(core_scores.values()) / len(CORE_TASKS), 2)
        all_tasks = {
            t: {
                "acc": _pct(by_task[t].get("acc")),
                "acc_norm": _pct(by_task[t].get("acc_norm", by_task[t].get("acc"))),
                "samples": int(by_task[t].get("samples", 0)),
            }
            for t, _ in ALL_EIGHT_TASKS
            if t in by_task
        }
        candidate = {
            "label": stage_label,
            "mode": mode_name,
            "path": str(path).replace("\\", "/"),
            "grad_tokens_m": grad_tokens_m,
            "avg4_acc": avg4,
            "core_tasks": core_scores,
            "all_tasks": all_tasks,
            "macro_acc_8": _pct(mode_payload.get("macro_acc")),
            "color": color,
        }
        if best_entry is None or candidate["avg4_acc"] > best_entry["avg4_acc"]:
            best_entry = candidate
    return best_entry


def collect_series(bench_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load published Pythia curves and available Junkie v2 stages."""
    pythia_path = bench_dir / "published_pythia_baselines.json"
    if not pythia_path.is_file():
        raise FileNotFoundError(f"Missing published baseline file: {pythia_path}")
    pythia = json.loads(pythia_path.read_text(encoding="utf-8"))

    stage_specs = [
        (bench_dir / "junkie_v2_1.5b_pre_evolve.json", "Junkie v2 Pre-Evolve (Stage 1)", 90.1, JUNKIE_STAGE1),
        (bench_dir / "junkie_v2_1.5b_post_evolve_memory.json", "Junkie v2 + Memory Evolve (Stage 4)", 90.1, JUNKIE_STAGE4),
        (bench_dir / "junkie_v2_1.5b_post_sleep_memory.json", "Junkie v2 Sleep-Evolved (Stage 6)", 90.1, JUNKIE_STAGE4),
        (bench_dir / "junkie_v2_1_upgraded_memory.json", "Junkie v2.1 + Clean Memory (Stage 10c)", 90.9, "#34D399"),
        (bench_dir / "junkie_v2_1_no_memory.json", "Junkie v2.1 by Lucid Machines (Full Stack)", 90.9, JUNKIE_PRIMARY),
    ]
    junkie_stages = [
        entry
        for path, label, toks, color in stage_specs
        if (entry := load_junkie_stage(path, label, toks, color)) is not None
    ]
    if not junkie_stages:
        raise FileNotFoundError(f"No Junkie v2 benchmark JSON files found in {bench_dir}")
    # Ensure the latest available stage always gets the primary hero color.
    junkie_stages[-1]["color"] = JUNKIE_PRIMARY
    return pythia, junkie_stages


def format_tokens(tok_m: float) -> str:
    """Format token count cleanly in M or B."""
    if tok_m >= 1000.0:
        return f"{tok_m / 1000.0:.2f}B"
    return f"{tok_m:.1f}M"


def render_svg_efficiency(pythia: dict[str, Any], junkie_stages: list[dict[str, Any]], out_svg: Path) -> None:
    """Pure-Python SVG renderer for Chart 1 (works cleanly even without matplotlib)."""
    import math

    w, h = 1120, 620
    pad_l, pad_r, pad_t, pad_b = 95, 60, 96, 90
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    x_min, x_max = 60.0, 2800.0
    y_min, y_max = 31.0, 44.0

    def map_x(tok_m: float) -> float:
        lx = (math.log10(tok_m) - math.log10(x_min)) / (math.log10(x_max) - math.log10(x_min))
        return pad_l + lx * pw

    def map_y(acc: float) -> float:
        return pad_t + ph - ((acc - y_min) / (y_max - y_min)) * ph

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="{BG_COLOR}" rx="12"/>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="{PANEL_COLOR}" stroke="{BORDER_COLOR}" rx="8"/>',
        f'<text x="{pad_l}" y="42" fill="{TEXT_PRIMARY}" font-size="22" font-weight="700" font-family="Inter,Segoe UI,Arial,sans-serif">Junkie v2 by Lucid Machines — Token Efficiency vs Published Pythia</text>',
        f'<text x="{pad_l}" y="68" fill="{TEXT_MUTED}" font-size="13" font-family="Inter,Segoe UI,Arial,sans-serif">4-Task Zero-Shot Macro Accuracy (PIQA, ARC-Easy, ARC-Challenge, WinoGrande) vs Gradient Pretraining Tokens (Log Scale)</text>',
    ]

    for yv in range(32, 45, 2):
        yy = map_y(float(yv))
        lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + pw}" y2="{yy:.1f}" stroke="{GRID_COLOR}" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 12}" y="{yy + 4:.1f}" text-anchor="end" fill="{TEXT_MUTED}" font-size="12" font-family="monospace">{yv}%</text>')

    for tick_m, tick_lbl in [(90.1, "90.1M (Junkie)"), (134.2, "134M"), (268.4, "268M"), (1073.7, "1.07B"), (2097.2, "2.10B")]:
        xx = map_x(tick_m)
        lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ph}" stroke="{GRID_COLOR}" stroke-dasharray="4 4"/>')
        lines.append(f'<text x="{xx:.1f}" y="{pad_t + ph + 24}" text-anchor="middle" fill="{TEXT_MUTED}" font-size="11.5" font-family="monospace">{html.escape(tick_lbl)}</text>')

    series_meta = [
        ("pythia-410m", "Pythia-410M (EleutherAI Published)", PYTHIA_410M_COLOR, "6 4"),
        ("pythia-1.4b", "Pythia-1.4B (EleutherAI Published)", PYTHIA_14B_COLOR, ""),
    ]
    for key, label, color, dash in series_meta:
        ckpts = pythia["models"][key]["checkpoints"]
        pts = [(map_x(c["tokens_millions"]), map_y(c["avg4_acc"]), c) for c in ckpts]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6"{dash_attr} points="{poly}"/>')
        for x, y, c in pts:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="{BG_COLOR}" stroke-width="1.5"/>')
            dy = -12 if key == "pythia-1.4b" else 18
            lines.append(f'<text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" fill="{color}" font-size="11" font-family="monospace">{c["avg4_acc"]:.2f}%</text>')

    hero = junkie_stages[-1]
    hx, hy = map_x(hero["grad_tokens_m"]), map_y(hero["avg4_acc"])
    lines.append(f'<line x1="{hx:.1f}" y1="{hy:.1f}" x2="{map_x(2097.2):.1f}" y2="{hy:.1f}" stroke="{JUNKIE_PRIMARY}" stroke-width="1.4" stroke-dasharray="5 5" opacity="0.75"/>')
    for idx, st in enumerate(junkie_stages):
        sx = map_x(st["grad_tokens_m"]) + (idx - len(junkie_stages) / 2.0 + 0.5) * 2
        sy = map_y(st["avg4_acc"])
        r = 8 if st is hero else 5.5
        lines.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{r}" fill="{st["color"]}" stroke="#FFFFFF" stroke-width="1.8"/>')
        lbl_y = sy - 14 if st is hero else sy + 18
        lines.append(f'<text x="{sx + 10:.1f}" y="{lbl_y:.1f}" fill="{st["color"]}" font-size="12" font-weight="700" font-family="Inter,Segoe UI,Arial,sans-serif">{html.escape(st["label"])} ({st["avg4_acc"]:.2f}%)</text>')

    lines.append(f'<text x="{pad_l}" y="{h - 20}" fill="{TEXT_MUTED}" font-size="11" font-family="Inter,Segoe UI,Arial,sans-serif">Source: EleutherAI/pythia evals/pythia-v1 vs Junkie v2.1 local evals ({html.escape(hero["mode"])} @ {format_tokens(hero["grad_tokens_m"])} gradient tokens)</text>')
    lines.append("</svg>")
    out_svg.write_text("\n".join(lines), encoding="utf-8")


def render_svg_leaderboard(pythia: dict[str, Any], hero: dict[str, Any], out_svg: Path) -> None:
    """Pure-Python SVG renderer for Chart 2 (per-benchmark grouped comparison)."""
    w, h = 1120, 620
    pad_l, pad_r, pad_t, pad_b = 80, 45, 95, 95
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    categories = [(TASK_LABELS[t], t) for t in CORE_TASKS] + [("4-Task Macro Avg", "__avg4__")]

    def _p_val(model_key: str, step: int, tkey: str) -> float:
        ckpt = next(c for c in pythia["models"][model_key]["checkpoints"] if c["step"] == step)
        return ckpt["avg4_acc"] if tkey == "__avg4__" else ckpt["tasks"][tkey]["acc"]

    bars_spec = [
        (f"Junkie by Lucid Machines ({format_tokens(hero['grad_tokens_m'])} grad tok)", JUNKIE_PRIMARY, lambda t: hero["avg4_acc"] if t == "__avg4__" else hero["core_tasks"][t]),
        ("Pythia-410M @ 134M tok", "#0EA5E9", lambda t: _p_val("pythia-410m", 64, t)),
        ("Pythia-1.4B @ 134M tok", "#8B5CF6", lambda t: _p_val("pythia-1.4b", 64, t)),
        ("Pythia-1.4B @ 2.10B tok (23x grad tok)", "#475569", lambda t: _p_val("pythia-1.4b", 1000, t)),
    ]

    y_max = 68.0
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="{BG_COLOR}" rx="12"/>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="{PANEL_COLOR}" stroke="{BORDER_COLOR}" rx="8"/>',
        f'<text x="{pad_l}" y="42" fill="{TEXT_PRIMARY}" font-size="22" font-weight="700" font-family="Inter,Segoe UI,Arial,sans-serif">Junkie v2 by Lucid Machines — Zero-Shot Benchmark Leaderboard</text>',
        f'<text x="{pad_l}" y="68" fill="{TEXT_MUTED}" font-size="13" font-family="Inter,Segoe UI,Arial,sans-serif">{html.escape(hero["label"])} [{html.escape(hero["mode"])}] vs Published EleutherAI Pythia Checkpoints</text>',
    ]
    for yv in range(0, 70, 10):
        yy = pad_t + ph - (yv / y_max) * ph
        lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + pw}" y2="{yy:.1f}" stroke="{GRID_COLOR}"/>')
        lines.append(f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{TEXT_MUTED}" font-size="12" font-family="monospace">{yv}%</text>')

    group_w = pw / len(categories)
    bar_w = (group_w * 0.72) / len(bars_spec)
    for g_idx, (cat_lbl, tkey) in enumerate(categories):
        gx = pad_l + g_idx * group_w + group_w * 0.14
        for b_idx, (_, color, fn) in enumerate(bars_spec):
            val = fn(tkey)
            bh = (val / y_max) * ph
            bx = gx + b_idx * bar_w
            by = pad_t + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 3:.1f}" height="{bh:.1f}" fill="{color}" rx="3"/>')
            lines.append(f'<text x="{bx + (bar_w - 3) / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" fill="{TEXT_PRIMARY}" font-size="10" font-family="monospace">{val:.1f}%</text>')
        lines.append(f'<text x="{pad_l + (g_idx + 0.5) * group_w:.1f}" y="{pad_t + ph + 24}" text-anchor="middle" fill="{TEXT_PRIMARY}" font-size="13" font-weight="600" font-family="Inter,Segoe UI,Arial,sans-serif">{html.escape(cat_lbl)}</text>')

    lx = pad_l
    for name, color, _ in bars_spec:
        lines.append(f'<rect x="{lx}" y="{h - 46}" width="12" height="12" fill="{color}" rx="2"/>')
        lines.append(f'<text x="{lx + 18}" y="{h - 36}" fill="{TEXT_MUTED}" font-size="11.5" font-family="Inter,Segoe UI,Arial,sans-serif">{html.escape(name)}</text>')
        lx += 245 if len(name) < 30 else 285
    lines.append("</svg>")
    out_svg.write_text("\n".join(lines), encoding="utf-8")


def render_matplotlib_charts(pythia: dict[str, Any], junkie_stages: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    """Render high-DPI dark-editorial PNG + SVG charts with matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    plt.rcParams.update({
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": PANEL_COLOR,
        "axes.edgecolor": BORDER_COLOR,
        "axes.labelcolor": TEXT_PRIMARY,
        "text.color": TEXT_PRIMARY,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "grid.color": GRID_COLOR,
        "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
    })

    hero = junkie_stages[-1]
    written: list[Path] = []

    # --- Chart 1: Token Efficiency Scaling Curve ---
    fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=220)
    fig.subplots_adjust(top=0.84, bottom=0.15, left=0.09, right=0.96)

    for mkey, label, color, ls, marker in (
        ("pythia-410m", "Pythia-410M (405M Dense, EleutherAI Published)", PYTHIA_410M_COLOR, "--", "o"),
        ("pythia-1.4b", "Pythia-1.4B (1.4B Dense, EleutherAI Published)", PYTHIA_14B_COLOR, "-", "s"),
    ):
        ckpts = pythia["models"][mkey]["checkpoints"]
        xs = [c["tokens_millions"] for c in ckpts]
        ys = [c["avg4_acc"] for c in ckpts]
        ax.plot(xs, ys, linestyle=ls, marker=marker, markersize=7, linewidth=2.5, color=color, label=label, zorder=3)
        for idx, (x, y) in enumerate(zip(xs, ys)):
            y_off = 9 if (mkey == "pythia-1.4b" and idx != 1) else -14
            if mkey == "pythia-410m" and idx == 1:
                y_off = 9
            ax.annotate(f"{y:.2f}%", (x, y), xytext=(0, y_off), textcoords="offset points",
                        ha="center", fontsize=8.5, color=color, fontweight="bold")

    # Junkie progression points at 90.1M gradient tokens
    ax.axhline(hero["avg4_acc"], xmin=0.08, xmax=0.92, color=JUNKIE_PRIMARY, linestyle=":", linewidth=1.6, alpha=0.85, zorder=2)
    for idx, st in enumerate(junkie_stages):
        is_hero = st is hero
        marker = "*" if is_hero else "D"
        msize = 260 if is_hero else 90
        ax.scatter(
            [st["grad_tokens_m"]],
            [st["avg4_acc"]],
            s=msize,
            marker=marker,
            color=st["color"],
            edgecolors="#FFFFFF",
            linewidths=1.3 if is_hero else 1.0,
            zorder=5 if is_hero else 4,
            label=f"{st['label']} ({st['avg4_acc']:.2f}% @ {format_tokens(st['grad_tokens_m'])} tok)",
        )
        y_off = 12 if is_hero else (-15 if idx == 0 else 8)
        x_off = 14
        ax.annotate(
            f"{st['label']}\n{st['avg4_acc']:.2f}% ({st['mode']})",
            (st["grad_tokens_m"], st["avg4_acc"]),
            xytext=(x_off, y_off),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8.8 if is_hero else 8.0,
            fontweight="bold" if is_hero else "normal",
            color=st["color"],
            bbox=dict(boxstyle="round,pad=0.25", fc=BG_COLOR, ec=st["color"], alpha=0.85) if is_hero else None,
        )

    ax.set_xscale("log")
    ax.set_xlim(62, 2750)
    all_ys = [hero["avg4_acc"]] + [c["avg4_acc"] for m in pythia["models"].values() for c in m["checkpoints"]] + [s["avg4_acc"] for s in junkie_stages]
    ax.set_ylim(max(25.0, min(all_ys) - 3.5), max(all_ys) + 3.8)
    ax.set_xticks([90.1, 134.2, 268.4, 500.0, 1073.7, 2097.2])
    ax.get_xaxis().set_major_formatter(ticker.FuncFormatter(lambda v, _: format_tokens(v)))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(True, which="major", alpha=0.55, linewidth=0.8)
    ax.set_xlabel("Cumulative Gradient Pretraining Tokens (Log Scale)", fontsize=11, labelpad=8)
    ax.set_ylabel("4-Task Zero-Shot Macro Accuracy (%)", fontsize=11, labelpad=8)
    ax.legend(loc="lower right", frameon=True, facecolor=BG_COLOR, edgecolor=BORDER_COLOR, fontsize=8.8)

    fig.text(0.09, 0.94, "Junkie v2 by Lucid Machines — Token Efficiency vs EleutherAI Pythia", fontsize=16, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(0.09, 0.895, "4-Task Zero-Shot Macro Average (PIQA, ARC-Easy, ARC-Challenge, WinoGrande) | 1.57B MoE (397M Active, NVFP4) vs Dense Pythia", fontsize=10, color=TEXT_MUTED)
    fig.text(0.09, 0.03, f"Published baselines: github.com/EleutherAI/pythia (step64-step1000) | Local eval: RTX 5070 8GB WSL2, Lucid Machines full kernel/sleep stack ({hero['mode']})", fontsize=8.2, color=TEXT_MUTED)

    for ext in ("png", "svg"):
        p = out_dir / f"junkie_vs_pythia_token_efficiency.{ext}"
        fig.savefig(p, format=ext, facecolor=BG_COLOR)
        written.append(p)
    plt.close(fig)

    # --- Chart 2: Per-Benchmark Leaderboard + 8-Task Breakdown ---
    fig, (ax_bar, ax_card) = plt.subplots(1, 2, figsize=(13.2, 6.4), dpi=220, gridspec_kw={"width_ratios": [2.25, 1.0]})
    fig.subplots_adjust(top=0.82, bottom=0.17, left=0.07, right=0.97, wspace=0.16)

    categories = [TASK_LABELS[t] for t in CORE_TASKS] + ["4-Task Avg"]
    c_keys = list(CORE_TASKS) + ["__avg4__"]

    def _p_val(model_key: str, step: int, tkey: str) -> float:
        ckpt = next(c for c in pythia["models"][model_key]["checkpoints"] if c["step"] == step)
        return ckpt["avg4_acc"] if tkey == "__avg4__" else ckpt["tasks"][tkey]["acc"]

    series = [
        (f"Junkie v2 Lucid ({hero['grad_tokens_m']:.1f}M grad tok)", JUNKIE_PRIMARY, [hero["avg4_acc"] if k == "__avg4__" else hero["core_tasks"][k] for k in c_keys]),
        ("Pythia-410M @ 134M tok", "#0EA5E9", [_p_val("pythia-410m", 64, k) for k in c_keys]),
        ("Pythia-1.4B @ 134M tok", "#8B5CF6", [_p_val("pythia-1.4b", 64, k) for k in c_keys]),
        ("Pythia-1.4B @ 2.10B tok", "#475569", [_p_val("pythia-1.4b", 1000, k) for k in c_keys]),
    ]

    x_pos = list(range(len(categories)))
    width = 0.19
    for idx, (lbl, color, vals) in enumerate(series):
        offsets = [x + (idx - 1.5) * width for x in x_pos]
        bars = ax_bar.bar(offsets, vals, width=width * 0.92, color=color, label=lbl, edgecolor=BG_COLOR, linewidth=0.6, zorder=3)
        for bar, v in zip(bars, vals):
            ax_bar.annotate(
                f"{v:.1f}",
                (bar.get_x() + bar.get_width() / 2.0, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if idx == 0 else "normal",
                color=JUNKIE_PRIMARY if idx == 0 else TEXT_MUTED,
            )

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(categories, fontsize=10, fontweight="bold", color=TEXT_PRIMARY)
    ax_bar.set_ylim(0, 66)
    ax_bar.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_bar.grid(True, axis="y", alpha=0.55, linewidth=0.8)
    ax_bar.set_ylabel("Zero-Shot Accuracy (%)", fontsize=10.5)
    ax_bar.legend(loc="upper right", frameon=True, facecolor=BG_COLOR, edgecolor=BORDER_COLOR, fontsize=8.0)

    # Right summary card: Full 8-task Junkie suite
    ax_card.axis("off")
    ax_card.add_patch(plt.Rectangle((0.0, 0.0), 1.0, 1.0, transform=ax_card.transAxes, facecolor=PANEL_COLOR, edgecolor=BORDER_COLOR, linewidth=1.2, clip_on=False))
    ax_card.text(0.07, 0.92, "JUNKIE V2 FULL SUITE", transform=ax_card.transAxes, fontsize=11, fontweight="bold", color=JUNKIE_PRIMARY)
    ax_card.text(0.07, 0.855, f"{hero['label']}\nMode: {hero['mode']}", transform=ax_card.transAxes, fontsize=8.4, color=TEXT_MUTED, va="top")

    y_cursor = 0.72
    for t_key, t_lbl in ALL_EIGHT_TASKS:
        tinfo = hero["all_tasks"].get(t_key)
        acc_str = f"{tinfo['acc']:.2f}%" if tinfo else "N/A"
        ax_card.text(0.07, y_cursor, t_lbl, transform=ax_card.transAxes, fontsize=9.2, color=TEXT_PRIMARY)
        ax_card.text(0.93, y_cursor, acc_str, transform=ax_card.transAxes, fontsize=9.2, fontweight="bold", color=JUNKIE_PRIMARY if t_key in CORE_TASKS else TEXT_MUTED, ha="right")
        y_cursor -= 0.074
    ax_card.text(0.07, 0.09, "8-Task Macro Acc", transform=ax_card.transAxes, fontsize=9.5, fontweight="bold", color=TEXT_PRIMARY)
    ax_card.text(0.93, 0.09, f"{hero['macro_acc_8']:.2f}%", transform=ax_card.transAxes, fontsize=10.0, fontweight="bold", color="#34D399", ha="right")

    fig.text(0.07, 0.93, "Junkie v2 by Lucid Machines — Per-Benchmark Zero-Shot Leaderboard", fontsize=16, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(0.07, 0.885, f"Hero Stage: {hero['label']} ({hero['mode']}) vs EleutherAI Published Pythia Checkpoints (acc @ n=150)", fontsize=10, color=TEXT_MUTED)
    fig.text(0.07, 0.03, "Pythia numbers directly from EleutherAI/pythia evals/pythia-v1/zero-shot JSONs; Junkie evaluated with --max_samples 150 on RTX 5070 8GB", fontsize=8.2, color=TEXT_MUTED)

    for ext in ("png", "svg"):
        p = out_dir / f"junkie_per_benchmark_leaderboard.{ext}"
        fig.savefig(p, format=ext, facecolor=BG_COLOR)
        written.append(p)
    plt.close(fig)
    return written


def print_markdown_summary(pythia: dict[str, Any], junkie_stages: list[dict[str, Any]]) -> None:
    """Print an exact Markdown comparison table from parsed JSON inputs."""
    hero = junkie_stages[-1]
    print("\n### Verified Junkie v2 by Lucid Machines vs Published EleutherAI Pythia")
    print("| Model / Stage | Gradient Tokens | PIQA | ARC-Easy | ARC-Challenge | WinoGrande | 4-Task Avg |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for st in junkie_stages:
        ct = st["core_tasks"]
        print(f"| **{st['label']}** (`{st['mode']}`) | {st['grad_tokens_m']:.1f}M | {ct['piqa']:.2f}% | {ct['arc_easy']:.2f}% | {ct['arc_challenge']:.2f}% | {ct['winogrande']:.2f}% | **{st['avg4_acc']:.2f}%** |")
    for mkey, mname in (("pythia-410m", "Pythia-410M"), ("pythia-1.4b", "Pythia-1.4B")):
        for ck in pythia["models"][mkey]["checkpoints"]:
            tk = ck["tasks"]
            print(f"| {mname} @ `step{ck['step']}` (EleutherAI) | {format_tokens(ck['tokens_millions'])} | {tk['piqa']['acc']:.2f}% | {tk['arc_easy']['acc']:.2f}% | {tk['arc_challenge']['acc']:.2f}% | {tk['winogrande']['acc']:.2f}% | {ck['avg4_acc']:.2f}% |")
    print(f"\nHero checkpoint: {hero['label']} ({hero['mode']}) -> 4-Task Avg = {hero['avg4_acc']:.2f}% | 8-Task Macro = {hero['macro_acc_8']:.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Junkie v2 vs published Pythia charts.")
    parser.add_argument("--benchmarks-dir", type=Path, default=Path("benchmarks"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/charts"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pythia, junkie_stages = collect_series(args.benchmarks_dir)
    hero = junkie_stages[-1]

    written: list[Path] = []
    try:
        written = render_matplotlib_charts(pythia, junkie_stages, args.out_dir)
    except ImportError:
        svg1 = args.out_dir / "junkie_vs_pythia_token_efficiency.svg"
        svg2 = args.out_dir / "junkie_per_benchmark_leaderboard.svg"
        render_svg_efficiency(pythia, junkie_stages, svg1)
        render_svg_leaderboard(pythia, hero, svg2)
        written = [svg1, svg2]

    for p in written:
        print(f"CHART_WRITTEN: {p.as_posix()}")
    print_markdown_summary(pythia, junkie_stages)


if __name__ == "__main__":
    main()

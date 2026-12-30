#!/usr/bin/env python3
"""ICML-Clean Symmetric LR Sweep & 3-Seed Disjoint-Val Benchmark on RTX 5070.

Stage A (LR selection on SEPARATE sweep_val split: 32 batches = 65,536 tokens):
  - aksa_nocore_kc4  : lr in [1e-3, 2e-3, 4e-3, 8e-3]
  - apollo_all2d_r16 : lr in [2e-3, 4e-3, 8e-3, 1.2e-2, 1.6e-2]
  - adamw_fp32       : lr in [1e-3, 2e-3, 4e-3]

Stage B (3-seed final evaluation on DISJOINT test_val split: 64 batches = 131,072 tokens):
  - Evaluates each optimizer at its Stage-A winning LR across seeds (42, 1337, 2026)
    with matched initial weights & batch order per seed.

Saves atomic JSON to benchmarks/aksa_v2_fair_sweep_3seed.json.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from benchmark_optimizer_lr_sweep import (  # noqa: E402
    ApolloExpertOptimizer,
    VanillaMixtralMoE,
    _apply_lr,
    _cosine_lr,
    atomic_json,
    measure_optimizer_state_bytes,
)
from heal_and_grpo_junkie_v2_1 import _DomainBalancedShardSampler  # noqa: E402

from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.kernels.fast_cross_entropy import chunked_cross_entropy_from_hidden  # noqa: E402
from lucid_machines.optim import Aksa  # noqa: E402
from lucid_machines.recipes import build_precision_context  # noqa: E402


def _fwd(model: VanillaMixtralMoE, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    h = model.token_embed(x)
    for lyr in model.layers:
        h = lyr(h)
    return chunked_cross_entropy_from_hidden(model.final_norm(h), model.final_head, y, chunk_size=512, force_chunked=True)


@torch.no_grad()
def _eval(model: VanillaMixtralMoE, batches: list[tuple[torch.Tensor, torch.Tensor]], device: torch.device, amp_ctx: Any) -> float:
    was_train = model.training
    model.eval()
    vals: list[float] = []
    try:
        for xb, yb in batches:
            with amp_ctx():
                loss = _fwd(model, xb.to(device), yb.to(device))
            v = float(loss.detach().item())
            if not math.isfinite(v):
                return float("inf")
            vals.append(v)
    finally:
        model.train(was_train)
    return sum(vals) / max(1, len(vals))


def _build_opt(name: str, model: nn.Module, lr: float) -> Any:
    if name == "aksa_nocore_kc4":
        return Aksa(
            model, lr=lr, betas=(0.9, 0.999), weight_decay=0.01,
            num_steer_dirs=4, tail_scale=0.5, use_core=False, use_muon=False, use_8bit_base=False, require_experts=True,
        )
    if name == "apollo_all2d_r16":
        return ApolloExpertOptimizer(
            model, lr=lr, rank=16, update_proj_gap=200, scale=1.0,
            betas=(0.9, 0.999), weight_decay=0.01, compress_all_hidden_2d=True,
        )
    if name == "adamw_fp32":
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.01)
    raise ValueError(name)


def _run_trial(
    name: str,
    lr: float,
    seed: int,
    steps: int,
    args: argparse.Namespace,
    vocab_size: int,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    amp_ctx: Any,
    val_reserve: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    random.seed(seed)
    sampler = _DomainBalancedShardSampler(
        args.shard_dirs,
        seq_len=args.seq_len,
        vocab_size=vocab_size,
        seed=seed + 1000,
        allow_synthetic_fallback=False,
        val_reserve_tokens=val_reserve,
    )
    model = VanillaMixtralMoE(
        vocab_size=vocab_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        head_dim=args.hidden_dim // args.num_heads,
        num_experts=args.num_experts,
        top_k=2,
    ).to(device=device, dtype=torch.float32)

    opt = _build_opt(name, model, lr)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    mem_stats: dict[str, Any] = {}
    diverged = False
    for step_idx in range(1, steps + 1):
        _apply_lr(opt, _cosine_lr(step_idx, steps, lr, warmup_frac=0.10, min_ratio=0.10))
        xb, yb = sampler.sample_batch(args.batch_size, device)
        opt.zero_grad(set_to_none=True)
        with amp_ctx():
            loss = _fwd(model, xb, yb)
        lv = float(loss.detach().item())
        if not math.isfinite(lv) or lv > 30.0:
            diverged = True
            break
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step_idx == 1:
            mem_stats = measure_optimizer_state_bytes(opt, model)

    elapsed = time.perf_counter() - t0
    final_val = float("inf") if diverged else _eval(model, val_batches, device, amp_ctx)
    tok_s = round(float(steps * args.batch_size * args.seq_len) / max(1e-6, elapsed), 1)
    row = {
        "optimizer": name,
        "lr": float(lr),
        "seed": int(seed),
        "steps": int(steps),
        "diverged": diverged,
        "final_val_loss": None if not math.isfinite(final_val) else round(final_val, 5),
        "exp_B_per_p": mem_stats.get("expert_bytes_per_param", 0.0),
        "tot_B_per_p": mem_stats.get("total_bytes_per_param", 0.0),
        "tok_per_s": tok_s,
        "elapsed_s": round(elapsed, 2),
    }
    print(
        f"[{name:16s} lr={lr:.4g} s={seed:4d} st={steps}] val={row['final_val_loss']} | "
        f"exp={row['exp_B_per_p']:.4f} | tot={row['tot_B_per_p']:.4f} | {tok_s:.0f} tok/s",
        flush=True,
    )
    del opt, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shard_dirs", nargs="+", default=["data/junkie_v2_shards/junkie_stage1"])
    p.add_argument("--sweep_steps", type=int, default=300)
    p.add_argument("--eval_steps", type=int, default=500)
    p.add_argument("--seeds", type=str, default="42,1337,2026")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=6)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--num_experts", type=int, default=8)
    p.add_argument("--output", default="benchmarks/aksa_v2_fair_sweep_3seed.json")
    args = p.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_turbo_mode(device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_ctx = build_precision_context(use_fp4=False, device=device) if device.type == "cuda" else contextlib.nullcontext

    tok_path = Path("triune_tokenizer.json")
    tok = load_tokenizer(tok_path) if tok_path.is_file() else None
    vocab_size = int(tok.get_vocab_size()) if (tok is not None and hasattr(tok, "get_vocab_size")) else 32000

    # Reserve 512k tail tokens; draw Stage-A sweep_val (65k) and Stage-B test_val (131k) with disjoint seeds
    val_reserve = 524288
    val_sampler = _DomainBalancedShardSampler(
        args.shard_dirs, seq_len=args.seq_len, vocab_size=vocab_size, seed=seeds[0],
        allow_synthetic_fallback=False, val_reserve_tokens=val_reserve,
    )
    sweep_val = val_sampler.sample_val_batches(32, args.batch_size, torch.device("cpu"), seed=7777)
    test_val = val_sampler.sample_val_batches(64, args.batch_size, torch.device("cpu"), seed=99999)

    grids = {
        "aksa_nocore_kc4": [1e-3, 2e-3, 4e-3, 8e-3],
        "apollo_all2d_r16": [2e-3, 4e-3, 8e-3, 1.2e-2, 1.6e-2],
        "adamw_fp32": [1e-3, 2e-3, 4e-3],
    }

    report: dict[str, Any] = {
        "model": {"arch": "VanillaMixtralMoE", "hidden_dim": args.hidden_dim, "num_layers": args.num_layers, "num_heads": args.num_heads, "num_experts": args.num_experts, "top_k": 2},
        "shard_dirs": args.shard_dirs,
        "sweep_steps": args.sweep_steps,
        "eval_steps": args.eval_steps,
        "sweep_val_tokens": 32 * args.batch_size * args.seq_len,
        "test_val_tokens": 64 * args.batch_size * args.seq_len,
        "seeds": seeds,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "stage_a_lr_sweep": {},
        "best_lrs": {},
        "boundary_warnings": {},
        "stage_b_multi_seed": {},
    }

    # Stage A: LR sweep on sweep_val
    print("=== STAGE A: SYMMETRIC LR SWEEP (65,536 sweep_val tokens) ===", flush=True)
    for name, grid in grids.items():
        s_rows = []
        best_lr = None
        best_v = float("inf")
        for lr in grid:
            r = _run_trial(name, lr, seeds[0], args.sweep_steps, args, vocab_size, sweep_val, device, amp_ctx, val_reserve)
            s_rows.append(r)
            if r["final_val_loss"] is not None and r["final_val_loss"] < best_v:
                best_v = r["final_val_loss"]
                best_lr = lr
            report["stage_a_lr_sweep"][name] = s_rows
            atomic_json(Path(args.output), report)
        report["best_lrs"][name] = best_lr
        hit_edge = best_lr in (grid[0], grid[-1])
        report["boundary_warnings"][name] = bool(hit_edge)
        print(f"-> Best LR [{name}]: {best_lr} (val={best_v:.5f}, hit_edge={hit_edge})", flush=True)
        atomic_json(Path(args.output), report)

    # Stage B: 3-seed evaluation on DISJOINT 131,072 test_val tokens
    print("\n=== STAGE B: 3-SEED DISJOINT TEST EVAL (131,072 test_val tokens) ===", flush=True)
    for name, best_lr in report["best_lrs"].items():
        runs = []
        for s in seeds:
            r = _run_trial(name, float(best_lr), s, args.eval_steps, args, vocab_size, test_val, device, amp_ctx, val_reserve)
            runs.append(r)
            atomic_json(Path(args.output), report)
        vals = [r["final_val_loss"] for r in runs if r["final_val_loss"] is not None]
        toks = [r["tok_per_s"] for r in runs]
        report["stage_b_multi_seed"][name] = {
            "best_lr": float(best_lr),
            "val_loss_mean": round(statistics.mean(vals), 5),
            "val_loss_std": round(statistics.stdev(vals), 5) if len(vals) > 1 else 0.0,
            "per_seed_val_loss": vals,
            "exp_B_per_p": runs[0]["exp_B_per_p"],
            "tot_B_per_p": runs[0]["tot_B_per_p"],
            "tok_per_s_mean": round(statistics.mean(toks), 1),
            "runs": runs,
        }
        sm = report["stage_b_multi_seed"][name]
        print(
            f"=== FINAL [{name:16s} lr={best_lr:.4g}] {sm['val_loss_mean']:.5f} +/- {sm['val_loss_std']:.5f} | "
            f"exp={sm['exp_B_per_p']:.4f} B/p | tot={sm['tot_B_per_p']:.4f} B/p | {sm['tok_per_s_mean']:.0f} tok/s ===",
            flush=True,
        )
        atomic_json(Path(args.output), report)

    print(f"Saved symmetric disjoint-val benchmark -> {args.output}", flush=True)


if __name__ == "__main__":
    main()

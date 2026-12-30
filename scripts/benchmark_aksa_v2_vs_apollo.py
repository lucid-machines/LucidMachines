#!/usr/bin/env python3
"""3-Seed Head-to-Head: Batched No-Core Aksa (k_c=4, k_c=8) vs Matched-Partition APOLLO & AdamW.

Runs on the exact same 6L/8E VanillaMixtralMoE + 131,072 held-out val tokens + seeds (42, 1337, 2026)
as benchmarks/aksa_component_ablation_3seed.json so every row is 100% directly comparable!

Variants:
  1. aksa_nocore_kc4  : Batched Aksa(use_core=False, num_steer_dirs=4, tail_scale=0.5)
  2. aksa_nocore_kc8  : Batched Aksa(use_core=False, num_steer_dirs=8, tail_scale=0.5)
  3. apollo_all2d_r16 : Matched-partition APOLLO (compresses BOTH experts & attention, r=16)
  4. adamw_fp32       : Full FP32 AdamW (8.000 B/p)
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
from lucid_machines.runtime.capabilities import PrecisionCapabilities  # noqa: E402


def _forward_chunked(model: VanillaMixtralMoE, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    h = model.token_embed(x)
    for layer in model.layers:
        h = layer(h)
    h = model.final_norm(h)
    return chunked_cross_entropy_from_hidden(h, model.final_head, y, chunk_size=512, force_chunked=True)


@torch.no_grad()
def _eval(model: VanillaMixtralMoE, val_batches: list[tuple[torch.Tensor, torch.Tensor]], device: torch.device, amp_ctx: Any) -> float:
    was_train = model.training
    model.eval()
    vals: list[float] = []
    try:
        for xb, yb in val_batches:
            with amp_ctx():
                loss = _forward_chunked(model, xb.to(device), yb.to(device))
            v = float(loss.detach().item())
            if not math.isfinite(v):
                return float("inf")
            vals.append(v)
    finally:
        model.train(was_train)
    return sum(vals) / max(1, len(vals))


def _run_one(
    name: str,
    seed: int,
    args: argparse.Namespace,
    vocab_size: int,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    amp_ctx: Any,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    random.seed(seed)
    sampler = _DomainBalancedShardSampler(
        args.shard_dirs,
        seq_len=args.seq_len,
        vocab_size=vocab_size,
        seed=seed + 17,
        allow_synthetic_fallback=False,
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

    if name == "aksa_nocore_kc4":
        opt: Any = Aksa(
            model, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01,
            num_steer_dirs=4, tail_scale=0.5, use_core=False, use_muon=False, use_8bit_base=False, require_experts=True,
        )
    elif name == "aksa_nocore_kc8":
        opt = Aksa(
            model, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01,
            num_steer_dirs=8, tail_scale=0.5, use_core=False, use_muon=False, use_8bit_base=False, require_experts=True,
        )
    elif name == "apollo_all2d_r16":
        opt = ApolloExpertOptimizer(
            model, lr=args.lr, rank=16, update_proj_gap=200, scale=1.0,
            betas=(0.9, 0.999), weight_decay=0.01, compress_all_hidden_2d=True,
        )
    elif name == "adamw_fp32":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)
    else:
        raise ValueError(name)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    init_val = _eval(model, val_batches, device, amp_ctx)
    t0 = time.perf_counter()
    mem_stats: dict[str, Any] = {}
    for step_idx in range(1, args.steps + 1):
        cur_lr = _cosine_lr(step_idx, args.steps, float(args.lr), warmup_frac=0.10, min_ratio=0.10)
        _apply_lr(opt, cur_lr)
        xb, yb = sampler.sample_batch(args.batch_size, device)
        opt.zero_grad(set_to_none=True)
        with amp_ctx():
            loss = _forward_chunked(model, xb, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step_idx == 1:
            mem_stats = measure_optimizer_state_bytes(opt, model)

    elapsed = time.perf_counter() - t0
    final_val = _eval(model, val_batches, device, amp_ctx)
    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
        if device.type == "cuda"
        else 0.0
    )
    tok_s = round(float(args.steps * args.batch_size * args.seq_len) / max(1e-6, elapsed), 1)
    row = {
        "variant": name,
        "seed": int(seed),
        "init_val_loss": round(init_val, 5),
        "final_val_loss": round(final_val, 5),
        "elapsed_s": round(elapsed, 2),
        "tok_per_s": tok_s,
        "peak_vram_mb": peak_vram_mb,
        "exp_B_per_p": mem_stats.get("expert_bytes_per_param", 0.0),
        "tot_B_per_p": mem_stats.get("total_bytes_per_param", 0.0),
    }
    print(
        f"[{name:18s} s={seed:4d}] val={row['final_val_loss']:.5f} | exp={row['exp_B_per_p']:.4f} B/p | "
        f"tot={row['tot_B_per_p']:.4f} B/p | {tok_s:.0f} tok/s | {elapsed:.1f}s",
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
    p.add_argument("--seeds", type=str, default="42,1337,2026")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=6)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--num_experts", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--val_batches", type=int, default=64)
    p.add_argument("--output", default="benchmarks/aksa_v2_vs_apollo_3seed.json")
    args = p.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_turbo_mode(device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_ctx = (
        build_precision_context(use_fp4=False, device=device)
        if device.type == "cuda"
        else contextlib.nullcontext
    )
    tok_path = Path("triune_tokenizer.json")
    tok = load_tokenizer(tok_path) if tok_path.is_file() else None
    vocab_size = int(tok.get_vocab_size()) if (tok is not None and hasattr(tok, "get_vocab_size")) else 32000
    val_sampler = _DomainBalancedShardSampler(
        args.shard_dirs, seq_len=args.seq_len, vocab_size=vocab_size, seed=seeds[0],
        allow_synthetic_fallback=False, val_reserve_tokens=262144,
    )
    val_batches = val_sampler.sample_val_batches(
        args.val_batches, args.batch_size, torch.device("cpu"), seed=seeds[0] + 999
    )
    val_tokens = args.val_batches * args.batch_size * args.seq_len
    print(f"[Aksa-v2 vs APOLLO] seeds={seeds} | val_tokens={val_tokens:,}", flush=True)

    results: dict[str, Any] = {
        "model": {"arch": "VanillaMixtralMoE", "hidden_dim": args.hidden_dim, "num_layers": args.num_layers, "num_heads": args.num_heads, "num_experts": args.num_experts, "top_k": 2},
        "shard_dirs": args.shard_dirs,
        "seeds": seeds,
        "steps": args.steps,
        "val_tokens": val_tokens,
        "lr": args.lr,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "summary": {},
        "runs": [],
    }
    for name in ("aksa_nocore_kc4", "aksa_nocore_kc8", "apollo_all2d_r16", "adamw_fp32"):
        v_runs = []
        for s in seeds:
            row = _run_one(name, s, args, vocab_size, val_batches, device, amp_ctx)
            results["runs"].append(row)
            v_runs.append(row)
            atomic_json(Path(args.output), results)
        vals = [r["final_val_loss"] for r in v_runs]
        toks = [r["tok_per_s"] for r in v_runs]
        results["summary"][name] = {
            "val_loss_mean": round(statistics.mean(vals), 5),
            "val_loss_std": round(statistics.stdev(vals), 5) if len(vals) > 1 else 0.0,
            "per_seed_val_loss": vals,
            "exp_B_per_p": v_runs[0]["exp_B_per_p"],
            "tot_B_per_p": v_runs[0]["tot_B_per_p"],
            "tok_per_s_mean": round(statistics.mean(toks), 1),
        }
        print(
            f"=== SUMMARY [{name:18s}] {results['summary'][name]['val_loss_mean']:.5f} +/- "
            f"{results['summary'][name]['val_loss_std']:.5f} | exp={v_runs[0]['exp_B_per_p']:.4f} B/p | "
            f"tot={v_runs[0]['tot_B_per_p']:.4f} B/p | {results['summary'][name]['tok_per_s_mean']:.0f} tok/s ===",
            flush=True,
        )
        atomic_json(Path(args.output), results)

    print(f"Saved -> {args.output}", flush=True)


if __name__ == "__main__":
    main()

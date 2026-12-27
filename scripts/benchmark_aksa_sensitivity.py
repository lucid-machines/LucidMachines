#!/usr/bin/env python3
"""Figure 2: Aksa Hyperparameter Sensitivity Ablation (Rank r & Residual tail_scale).

Evaluates standalone Aksa (zero Muon, zero 8-bit, identical expert_wd=0.01 & betas=(0.9, 0.999))
on standard VanillaMixtralMoE across:
  1. Rank sweep:       r in {8, 16, 32, 64}          at tail_scale=0.5
  2. Residual sweep:   tail_scale in {0.0, 0.25, 0.5, 0.75, 1.0} at r=16

Fits cleanly on an 8 GB consumer GPU (e.g. RTX 5070 Laptop GPU) using chunked cross-entropy
(never materializes [B, S, V] FP32 logits) and saves atomic JSON to benchmarks/aksa_sensitivity.json.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import math
import random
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
def _eval(
    model: VanillaMixtralMoE,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    amp_ctx: Any,
) -> float:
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
    *,
    rank: int,
    tail_scale: float,
    args: argparse.Namespace,
    vocab_size: int,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    amp_ctx: Any,
) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    sampler = _DomainBalancedShardSampler(
        args.shard_dirs,
        seq_len=args.seq_len,
        vocab_size=vocab_size,
        seed=args.seed + 17,
        allow_synthetic_fallback=bool(args.allow_synthetic_fallback),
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

    opt = Aksa(
        model,
        lr=float(args.lr),
        betas=(0.9, 0.999),
        weight_decay=0.01,
        rank=int(rank),
        num_steer_dirs=4,
        tail_scale=float(tail_scale),
        use_muon=False,
        use_8bit_base=False,
        require_experts=True,
    )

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
        "rank": int(rank),
        "tail_scale": float(tail_scale),
        "init_val_loss": round(init_val, 5),
        "final_val_loss": round(final_val, 5),
        "elapsed_s": round(elapsed, 2),
        "tok_per_s": tok_s,
        "peak_vram_mb": peak_vram_mb,
        "exp_B_per_p": mem_stats.get("expert_bytes_per_param", 0.0),
        "tot_B_per_p": mem_stats.get("total_bytes_per_param", 0.0),
    }
    print(
        f"[Sensitivity r={rank:2d} tail={tail_scale:.2f}] val={final_val:.4f} "
        f"exp_B/p={row['exp_B_per_p']:.4f} tok/s={tok_s:.0f} vram={peak_vram_mb:.0f}MB ({elapsed:.1f}s)",
        flush=True,
    )
    del opt, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Figure 2: Aksa rank & tail_scale sensitivity sweep.")
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_experts", type=int, default=8)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--val_batches", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--ranks", type=str, default="8,16,32,64")
    parser.add_argument("--tail_scales", type=str, default="0.0,0.25,0.5,0.75,1.0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard_dirs", type=str, default="data/junkie_v2_shards/junkie_stage1:1.0")
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--allow_synthetic_fallback", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output_json", type=Path, default=Path("benchmarks/aksa_sensitivity.json"))
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    caps = PrecisionCapabilities.detect(device)
    print(f"[Sensitivity] Device={device} | Capabilities={caps}", flush=True)
    if device.type == "cuda":
        set_turbo_mode(True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tok = load_tokenizer(args.tokenizer_path) if args.tokenizer_path.is_file() else None
    vocab_size = int(tok.get_vocab_size()) if (tok is not None and hasattr(tok, "get_vocab_size")) else 32000

    val_sampler = _DomainBalancedShardSampler(
        args.shard_dirs,
        seq_len=args.seq_len,
        vocab_size=vocab_size,
        seed=args.seed,
        allow_synthetic_fallback=bool(args.allow_synthetic_fallback),
    )
    val_batches = val_sampler.sample_val_batches(args.val_batches, args.batch_size, torch.device("cpu"), seed=args.seed + 999)
    amp_ctx = build_precision_context(use_fp4=False, device=device) if device.type == "cuda" else contextlib.nullcontext

    ranks = [int(x.strip()) for x in args.ranks.split(",") if x.strip()]
    tail_scales = [float(x.strip()) for x in args.tail_scales.split(",") if x.strip()]

    report: dict[str, Any] = {
        "model": {
            "arch": "VanillaMixtralMoE",
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "num_experts": args.num_experts,
            "top_k": 2,
        },
        "steps": args.steps,
        "tokens": args.steps * args.batch_size * args.seq_len,
        "lr": args.lr,
        "seed": args.seed,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "rank_sweep": [],
        "tail_scale_sweep": [],
    }

    cache_r16_t05: dict[str, Any] | None = None
    for r in ranks:
        row = _run_one(rank=r, tail_scale=0.5, args=args, vocab_size=vocab_size, val_batches=val_batches, device=device, amp_ctx=amp_ctx)
        report["rank_sweep"].append(row)
        if r == 16:
            cache_r16_t05 = row
        atomic_json(args.output_json, report)

    for ts in tail_scales:
        if abs(ts - 0.5) < 1e-9 and cache_r16_t05 is not None:
            report["tail_scale_sweep"].append(cache_r16_t05)
        else:
            row = _run_one(rank=16, tail_scale=ts, args=args, vocab_size=vocab_size, val_batches=val_batches, device=device, amp_ctx=amp_ctx)
            report["tail_scale_sweep"].append(row)
        atomic_json(args.output_json, report)

    print(f"Saved Aksa sensitivity sweep -> {args.output_json}", flush=True)


if __name__ == "__main__":
    main()

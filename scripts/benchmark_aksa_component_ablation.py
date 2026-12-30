#!/usr/bin/env python3
"""Aksa Component & Tail-Only Ablation (Local RTX 5070, 0 Colab CUs).

Evaluates 5 controlled variants on the exact Fig. 2 VanillaMixtralMoE workload
(6 layers, 8 experts, top-2, hidden=256, 500 steps = 1.024M tokens, wd=0.01):
  1. full_aksa       : G_parallel + G_core (r=16) + G_tail (lambda=0.5)
  2. no_g_parallel   : G_core (r=16) + G_tail (lambda=0.5), steer_scale=0.0
  3. no_core         : G_parallel + G_tail (lambda=0.5), core_scale=0.0
  4. no_tail         : G_parallel + G_core (r=16), tail_scale=0.0
  5. tail_only_0byte : 0 B/p RMS-normalized clipped SGD on all 2D hidden weights
                       (identical lambda=0.5, clip=3.0, wd=0.01) + identical FP32 AdamW
                       on embeddings/norms/routers.

Saves atomic JSON to benchmarks/aksa_component_ablation.json.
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


class TailOnlyZeroByteOptimizer:
    """0 B/p RMS-normalized clipped SGD on 2D hidden weights + FP32 AdamW on embeds/norms/routers."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 2e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.01,
        tail_scale: float = 0.5,
        clip_val: float = 3.0,
    ) -> None:
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.tail_scale = float(tail_scale)
        self.clip_val = float(clip_val)
        self.hidden_2d: list[nn.Parameter] = []
        base_params: list[nn.Parameter] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            low = name.lower()
            is_embed_or_router = (
                "embed" in low or "head" in low or "router" in low or "gate.weight" in low
            )
            if p.dim() >= 2 and not is_embed_or_router:
                self.hidden_2d.append(p)
            else:
                base_params.append(p)
        self.base_optimizer = torch.optim.AdamW(
            base_params, lr=self.lr, betas=betas, weight_decay=self.weight_decay
        )
        self.param_groups = self.base_optimizer.param_groups

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)
        for pg in self.base_optimizer.param_groups:
            pg["lr"] = self.lr

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)
        for p in self.hidden_2d:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        self.base_optimizer.step()
        wd_mul = 1.0 - self.lr * self.weight_decay
        step_scale = self.lr * self.tail_scale
        for p in self.hidden_2d:
            g = p.grad
            if g is None:
                continue
            if self.weight_decay > 0.0:
                p.data.mul_(wd_mul)
            gf = g.float()
            rms = gf.pow(2).mean().sqrt().clamp_min(1e-8)
            upd = (gf / rms).clamp_(-self.clip_val, self.clip_val)
            p.data.add_(upd.to(dtype=p.dtype), alpha=-step_scale)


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


def _measure_state(opt: Any, model: nn.Module) -> dict[str, Any]:
    if isinstance(opt, TailOnlyZeroByteOptimizer):
        # 0 bytes on all 2D hidden weights; count base_optimizer state only
        base_stats = measure_optimizer_state_bytes(opt.base_optimizer, model)
        base_stats["expert_state_bytes"] = 0
        base_stats["expert_state_mb"] = 0.0
        base_stats["expert_bytes_per_param"] = 0.0
        return base_stats
    return measure_optimizer_state_bytes(opt, model)


def _run_variant(
    name: str,
    cfg: dict[str, Any],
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

    if cfg.get("tail_only"):
        opt: Any = TailOnlyZeroByteOptimizer(
            model,
            lr=float(args.lr),
            betas=(0.9, 0.999),
            weight_decay=0.01,
            tail_scale=float(cfg.get("tail_scale", 0.5)),
        )
    else:
        opt = Aksa(
            model,
            lr=float(args.lr),
            betas=(0.9, 0.999),
            weight_decay=0.01,
            rank=int(cfg.get("rank", 16)),
            num_steer_dirs=4,
            steer_scale=float(cfg.get("steer_scale", 1.0)),
            core_scale=float(cfg.get("core_scale", 1.0)),
            tail_scale=float(cfg.get("tail_scale", 0.5)),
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
        if isinstance(opt, TailOnlyZeroByteOptimizer):
            opt.set_lr(cur_lr)
        else:
            _apply_lr(opt, cur_lr)
        xb, yb = sampler.sample_batch(args.batch_size, device)
        opt.zero_grad(set_to_none=True)
        with amp_ctx():
            loss = _forward_chunked(model, xb, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step_idx == 1:
            mem_stats = _measure_state(opt, model)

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
        "config": cfg,
        "init_val_loss": round(init_val, 5),
        "final_val_loss": round(final_val, 5),
        "elapsed_s": round(elapsed, 2),
        "tok_per_s": tok_s,
        "peak_vram_mb": peak_vram_mb,
        "exp_B_per_p": mem_stats.get("expert_bytes_per_param", 0.0),
        "tot_B_per_p": mem_stats.get("total_bytes_per_param", 0.0),
    }
    print(
        f"[{name:16s}] val_loss={row['final_val_loss']:.5f} | exp={row['exp_B_per_p']:.4f} B/p | "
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
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=6)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--num_experts", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_batches", type=int, default=16)
    p.add_argument("--output", default="benchmarks/aksa_component_ablation.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_turbo_mode(device.type == "cuda")
    caps = PrecisionCapabilities.detect(device)
    print(f"[Caps] {caps}", flush=True)
    amp_ctx = (
        (lambda: build_precision_context("bf16", device=device))
        if device.type == "cuda"
        else contextlib.nullcontext
    )

    tok = load_tokenizer("bpe")
    vocab_size = int(getattr(tok, "vocab_size", 32000))
    val_sampler = _DomainBalancedShardSampler(
        args.shard_dirs, seq_len=args.seq_len, vocab_size=vocab_size, seed=9999, allow_synthetic_fallback=False
    )
    val_batches = [val_sampler.sample_batch(args.batch_size, torch.device("cpu")) for _ in range(args.val_batches)]

    variants = [
        ("full_aksa", {"rank": 16, "steer_scale": 1.0, "core_scale": 1.0, "tail_scale": 0.5}),
        ("no_g_parallel", {"rank": 16, "steer_scale": 0.0, "core_scale": 1.0, "tail_scale": 0.5}),
        ("no_core", {"rank": 16, "steer_scale": 1.0, "core_scale": 0.0, "tail_scale": 0.5}),
        ("no_tail", {"rank": 16, "steer_scale": 1.0, "core_scale": 1.0, "tail_scale": 0.0}),
        ("tail_only_0byte", {"tail_only": True, "tail_scale": 0.5}),
    ]

    results = {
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
        "variants": [],
    }
    for name, cfg in variants:
        results["variants"].append(_run_variant(name, cfg, args, vocab_size, val_batches, device, amp_ctx))
        atomic_json(Path(args.output), results)

    print(f"Saved component ablation to {args.output}", flush=True)


if __name__ == "__main__":
    main()

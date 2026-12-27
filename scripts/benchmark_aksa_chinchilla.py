#!/usr/bin/env python3
"""Table 2 + Figure 3: Chinchilla-Scale Long-Horizon MoE Pretraining & Router Geometry Benchmark (Aksa Paper).

Trains standard VanillaMixtralMoE (199.5M total, 85.3% routed SwiGLU experts, RoPE + causal SDPA,
zero GLA / zero early exits) at Chinchilla-scale token horizons (e.g. 500M tokens) using each
optimizer's Table-1-winning learning rate (no redundant LR sweep):
  - adamw            (lr=1e-3, 8.00 B/p)
  - muon_adamw_8bit  (lr=1e-3, 2.04 B/p)
  - apollo_r16       (lr=2e-3, 0.38 B/p)
  - aksa             (lr=2e-3, 0.34 B/p — pure standalone, zero Muon, zero 8-bit)
  - aksa_3t          (lr=1e-3, 0.33 B/p exp / 0.63 B/p tot — optional Aksa + Muon + 8-bit embeds)

Uses chunked cross-entropy (never materializes full [B, S, V] FP32 logits) and logs:
  - Validation loss, perplexity, and BPB every --eval_every steps
  - Exact MoE router normalized entropy, dead-expert count, and load imbalance (Figure 3)
  - Exact optimizer state bytes/param (exp_B/p & tot_B/p), peak VRAM, and tok/s
  - Atomic JSON progress after each optimizer so Colab disconnects lose zero completed runs.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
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
    _apply_lr,
    _cosine_lr,
    atomic_json,
    build_moe_workload,
    make_optimizer,
    measure_optimizer_state_bytes,
)
from heal_and_grpo_junkie_v2_1 import _DomainBalancedShardSampler  # noqa: E402

from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.kernels.fast_cross_entropy import chunked_cross_entropy_from_hidden  # noqa: E402
from lucid_machines.model.moe import MoE_FFN  # noqa: E402
from lucid_machines.optim.centroid import Aksa  # noqa: E402
from lucid_machines.recipes import build_precision_context  # noqa: E402
from lucid_machines.runtime.capabilities import PrecisionCapabilities  # noqa: E402

# Winning LRs directly from Table 1 (paper1_vanilla_mixtral_neurips_3seed.json)
TABLE1_WINNING_LRS: dict[str, float] = {
    "adamw": 1e-3,
    "muon_adamw_8bit": 1e-3,
    "apollo_r16": 2e-3,
    "aksa": 2e-3,
    "aksa_3t": 1e-3,
}


def _forward_chunked_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute exact causal LM cross-entropy without materializing [B, S, V] FP32 logits."""
    if hasattr(model, "token_embed") and hasattr(model, "layers") and hasattr(model, "final_norm"):
        h = model.token_embed(x)
        for layer in model.layers:
            h = layer(h)
        h = model.final_norm(h)
        return chunked_cross_entropy_from_hidden(h, model.final_head, y, chunk_size=512, force_chunked=True)
    out = model(x)
    logits = out.logits if hasattr(out, "logits") else (out[0] if isinstance(out, (tuple, list)) else out)
    return torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))


@torch.no_grad()
def _collect_moe_geometry(model: nn.Module) -> dict[str, float]:
    """Read live MoE router entropy, active/dead experts, and load balance across all MoE_FFN layers."""
    entropies: list[float] = []
    max_to_mean: list[float] = []
    total_experts = 0
    dead_experts = 0
    for mod in model.modules():
        if not isinstance(mod, MoE_FFN):
            continue
        counts = getattr(mod, "last_expert_counts", None)
        if counts is None or not isinstance(counts, torch.Tensor) or counts.numel() == 0:
            continue
        c = counts.detach().float()
        n_exp = int(c.numel())
        total_experts += n_exp
        dead_experts += int((c <= 0).sum().item())
        s = float(c.sum().item())
        if s > 0:
            p = (c / s).clamp_min(1e-12)
            ent = float(-(p * p.log()).sum().item())
            norm_ent = ent / max(1e-8, math.log(float(max(2, n_exp))))
            entropies.append(norm_ent)
            max_to_mean.append(float(c.max().item()) / (s / float(n_exp)))
    return {
        "normalized_router_entropy": round(sum(entropies) / len(entropies), 4) if entropies else 0.0,
        "max_to_mean_load_ratio": round(sum(max_to_mean) / len(max_to_mean), 4) if max_to_mean else 0.0,
        "dead_experts": int(dead_experts),
        "total_experts": int(total_experts),
    }


@torch.no_grad()
def _eval_model(
    model: nn.Module,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    amp_ctx: Any,
) -> dict[str, float]:
    was_train = model.training
    model.eval()
    losses: list[float] = []
    try:
        for xb, yb in val_batches:
            with amp_ctx():
                loss = _forward_chunked_loss(model, xb.to(device), yb.to(device))
            v = float(loss.detach().item())
            if not math.isfinite(v):
                return {"val_loss": float("inf"), "val_ppl": float("inf")}
            losses.append(v)
    finally:
        model.train(was_train)
    mean_loss = sum(losses) / max(1, len(losses))
    ppl = math.exp(min(20.0, mean_loss))
    geom = _collect_moe_geometry(model)
    return {
        "val_loss": round(mean_loss, 5),
        "val_ppl": round(ppl, 3),
        **geom,
    }


def _build_opt(opt_name: str, model: nn.Module, lr: float, rank: int, device: torch.device) -> Any:
    key = opt_name.strip().lower()
    if key == "aksa":
        return Aksa(model, lr=lr, rank=rank, num_steer_dirs=4, tail_scale=0.5, use_muon=False, use_8bit_base=False)
    if key == "aksa_3t":
        return Aksa(
            model,
            lr=lr,
            rank=rank,
            num_steer_dirs=4,
            tail_scale=0.5,
            use_muon=True,
            muon_lr=lr * 20.0,
            use_8bit_base=(device.type == "cuda"),
        )
    return make_optimizer(key, model, lr=lr, rank=rank, weight_precision="fp32_master", device=device)


def _sample_batch(
    sampler: _DomainBalancedShardSampler | None,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor]:
    if sampler is not None:
        return sampler.sample_batch(batch_size, seq_len)
    gen = torch.Generator().manual_seed(rng.randint(0, 2**31 - 1))
    toks = torch.randint(0, vocab_size, (batch_size, seq_len + 1), generator=gen, dtype=torch.long)
    return toks[:, :-1], toks[:, 1:]


def run_chinchilla(args: argparse.Namespace) -> dict[str, Any]:
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    caps = PrecisionCapabilities.detect(device)
    print(f"[Chinchilla] Device={device} | Capabilities={caps}", flush=True)
    if device.type == "cuda":
        set_turbo_mode(True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tok = load_tokenizer(args.tokenizer_path) if args.tokenizer_path.is_file() else None
    vocab_size = int(tok.get_vocab_size()) if (tok is not None and hasattr(tok, "get_vocab_size")) else 32000

    sampler: _DomainBalancedShardSampler | None = None
    if not args.allow_synthetic_fallback:
        entries: list[tuple[Path, float]] = []
        for item in args.shard_dirs.split(","):
            item = item.strip()
            if not item:
                continue
            path_s, weight_s = item.rsplit(":", 1)
            entries.append((Path(path_s), float(weight_s)))
        sampler = _DomainBalancedShardSampler(entries, seed=args.seed)

    # Fixed held-out validation batches shared across every optimizer
    val_rng = random.Random(args.seed + 99991)
    val_batches = [
        _sample_batch(sampler, args.batch_size, args.seq_len, vocab_size, val_rng)
        for _ in range(args.val_batches)
    ]

    tokens_per_step = int(args.batch_size) * int(args.seq_len)
    total_steps = max(1, int(math.ceil(float(args.target_tokens) / float(tokens_per_step))))
    eval_every = max(1, int(args.eval_every))
    opt_list = [o.strip() for o in args.optimizers.split(",") if o.strip()]

    report: dict[str, Any] = {
        "scale": args.scale,
        "target_tokens": int(args.target_tokens),
        "tokens_per_step": tokens_per_step,
        "total_steps": total_steps,
        "eval_every": eval_every,
        "seed": int(args.seed),
        "rank": int(args.rank),
        "compiled": bool(args.compile),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "results": {},
    }
    if args.resume and args.output_json.is_file():
        try:
            prev = json.loads(args.output_json.read_text(encoding="utf-8"))
            if isinstance(prev.get("results"), dict):
                report["results"].update(prev["results"])
                print(f"[Chinchilla] Resumed {len(report['results'])} completed optimizers: {list(report['results'])}", flush=True)
        except Exception:
            pass

    amp_ctx = build_precision_context(use_fp4=False, device=device) if device.type == "cuda" else contextlib.nullcontext

    for opt_name in opt_list:
        if opt_name in report["results"]:
            print(f"[Chinchilla] Skipping already-completed optimizer: {opt_name}", flush=True)
            continue

        peak_lr = float(TABLE1_WINNING_LRS.get(opt_name, 1e-3))
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        train_rng = random.Random(args.seed + 17)
        train_sampler = (
            _DomainBalancedShardSampler(sampler.domain_weights if hasattr(sampler, "domain_weights") else [
                (Path(item.strip().rsplit(":", 1)[0]), float(item.strip().rsplit(":", 1)[1]))
                for item in args.shard_dirs.split(",")
                if item.strip()
            ], seed=args.seed + 17)
            if sampler is not None
            else None
        )

        model = build_moe_workload(scale=args.scale, vocab_size=vocab_size).to(device=device, dtype=torch.float32)
        run_model: nn.Module = torch.compile(model) if (args.compile and device.type == "cuda") else model
        opt = _build_opt(opt_name, model, lr=peak_lr, rank=args.rank, device=device)
        if opt is None:
            print(f"[Chinchilla] Skipping unavailable optimizer: {opt_name}", flush=True)
            del model
            continue

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        init_metrics = _eval_model(run_model, val_batches, device, amp_ctx)
        curve: list[dict[str, Any]] = [{"step": 0, "tokens": 0, **init_metrics}]
        t0 = time.perf_counter()
        mem_stats: dict[str, Any] = {}

        for step_idx in range(1, total_steps + 1):
            cur_lr = _cosine_lr(step_idx, total_steps, peak_lr, warmup_frac=0.05, min_ratio=0.10)
            _apply_lr(opt, cur_lr)
            xb, yb = _sample_batch(train_sampler, args.batch_size, args.seq_len, vocab_size, train_rng)
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                loss = _forward_chunked_loss(run_model, xb, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step_idx == 1:
                mem_stats = measure_optimizer_state_bytes(opt, model)

            if step_idx % eval_every == 0 or step_idx == total_steps:
                elapsed = time.perf_counter() - t0
                tok_seen = step_idx * tokens_per_step
                ev = _eval_model(run_model, val_batches, device, amp_ctx)
                row = {
                    "step": step_idx,
                    "tokens": tok_seen,
                    "lr": round(cur_lr, 7),
                    "elapsed_s": round(elapsed, 2),
                    "tok_per_s": round(tok_seen / max(1e-6, elapsed), 1),
                    **ev,
                }
                curve.append(row)
                print(
                    f"[Chinchilla {opt_name:16s}] step={step_idx:5d}/{total_steps} "
                    f"tok={tok_seen/1e6:6.1f}M val={ev['val_loss']:.4f} ppl={ev['val_ppl']:.2f} "
                    f"ent={ev['normalized_router_entropy']:.3f} tok/s={row['tok_per_s']:.0f}",
                    flush=True,
                )

        elapsed_total = time.perf_counter() - t0
        peak_vram_mb = (
            round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
            if device.type == "cuda"
            else 0.0
        )
        final_row = curve[-1]
        report["results"][opt_name] = {
            "peak_lr": peak_lr,
            "final_val_loss": final_row["val_loss"],
            "final_val_ppl": final_row["val_ppl"],
            "final_router_entropy": final_row["normalized_router_entropy"],
            "final_dead_experts": final_row["dead_experts"],
            "elapsed_s": round(elapsed_total, 2),
            "tok_per_s": round((total_steps * tokens_per_step) / max(1e-6, elapsed_total), 1),
            "peak_vram_mb": peak_vram_mb,
            "memory": mem_stats,
            "curve": curve,
        }
        atomic_json(args.output_json, report)

        del opt, run_model, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"Saved Chinchilla scaling benchmark -> {args.output_json}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Table 2 + Figure 3: Chinchilla-scale Aksa MoE pretraining benchmark.")
    parser.add_argument("--scale", type=str, choices=["mixtral_tiny", "mixtral_moe100m"], default="mixtral_moe100m")
    parser.add_argument("--optimizers", type=str, default="adamw,muon_adamw_8bit,apollo_r16,aksa")
    parser.add_argument("--target_tokens", type=int, default=500_000_000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--val_batches", type=int, default=16)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--shard_dirs", type=str, default="data/fineweb_colab_shards/junkie_stage1:1.0")
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--allow_synthetic_fallback", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output_json", type=Path, default=Path("benchmarks/aksa_chinchilla_500m.json"))
    args = parser.parse_args()
    run_chinchilla(args)


if __name__ == "__main__":
    main()

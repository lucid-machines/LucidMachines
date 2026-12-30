#!/usr/bin/env python3
"""3-Seed Aksa Component, Triangular-Core, Aksa-Lite & Tail-Only Ablation (RTX 5070).

Evaluates 5 controlled variants across 3 matched seeds (42, 1337, 2026) on
VanillaMixtralMoE (6L, 8E, top-2, hidden=256, 500 steps = 1.024M tokens,
wd=0.01, betas=(0.9, 0.999), 64 held-out val batches = 131,072 val tokens):
  1. full_aksa_full_core : G_parallel + Full r x r Core (r=16) + G_tail (lambda=0.5)
  2. full_aksa_triu_core : G_parallel + Upper-Triangular r x r Core (core_mask_mode="triu") + G_tail
  3. aksa_lite_no_core   : G_parallel (Block-Oja k_c=4 + Grassmann transport) + full orthogonal
                           complement G_tail = G - G_parallel (NO Q_L, Q_R, sCholQR2, or r x r core!)
  4. core_plus_tail_only : G_core (r=16) + G_tail (steer_scale=0.0, no activation axes)
  5. tail_only_0byte     : 0 B/p RMS-normalized clipped SGD on all 2D hidden weights + FP32 AdamW base

Saves atomic JSON to benchmarks/aksa_component_ablation_3seed.json.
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
from lucid_machines.optim.centroid import attach_centroid_hooks  # noqa: E402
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


class AksaLiteNoCoreOptimizer:
    """Activation Axes (Block-Oja k_c=4 + Grassmann transport) + Zero-Byte Orthogonal Tail.

    Zero Q_L, zero Q_R, zero sCholQR2, zero r x r core:
      G_t = G_parallel (+) G_tail,  where G_parallel = (G_t C_e) C_e^T and G_tail = G_t - G_parallel.
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 2e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.01,
        num_steer_dirs: int = 4,
        tail_scale: float = 0.5,
        clip_val: float = 3.0,
    ) -> None:
        self.lr = float(lr)
        self.betas = betas
        self.weight_decay = float(weight_decay)
        self.num_steer_dirs = int(num_steer_dirs)
        self.tail_scale = float(tail_scale)
        self.clip_val = float(clip_val)
        self.step_count = 0
        self.hook_handles = attach_centroid_hooks(model, num_dirs=self.num_steer_dirs)

        self.hidden_entries: list[dict[str, Any]] = []
        base_params: list[nn.Parameter] = []
        # Map expert Linear weight id -> (moe_module, expert_idx, steer_role)
        expert_meta: dict[int, tuple[nn.Module, int, str]] = {}
        for mod in model.modules():
            experts = getattr(mod, "experts", None)
            if isinstance(experts, nn.ModuleList) and hasattr(mod, "get_batch_steering_subspaces"):
                for e_idx, exp in enumerate(experts):
                    for subname, submod in exp.named_modules():
                        if isinstance(submod, nn.Linear) and submod.weight is not None:
                            role = "hidden" if ("down" in subname or subname == "w2") else "input"
                            expert_meta[id(submod.weight)] = (mod, e_idx, role)

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            low = name.lower()
            is_embed_or_router = (
                "embed" in low or "head" in low or "router" in low or "gate.weight" in low
            )
            if p.dim() >= 2 and not is_embed_or_router:
                meta = expert_meta.get(id(p))
                self.hidden_entries.append(
                    {
                        "name": name,
                        "param": p,
                        "moe_mod": meta[0] if meta is not None else None,
                        "expert_idx": meta[1] if meta is not None else None,
                        "steer_role": meta[2] if meta is not None else None,
                        "is_expert": ".experts." in name,
                        "last_c": None,
                        "m_c": None,
                        "v_c": None,
                        "step": 0,
                    }
                )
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
        for ent in self.hidden_entries:
            p = ent["param"]
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def close(self) -> None:
        for h in self.hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self.hook_handles.clear()

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        self.base_optimizer.step()
        b1, b2 = self.betas
        wd_mul = 1.0 - self.lr * self.weight_decay
        # Cache per-(moe_mod, role) subspaces once per step
        subspace_cache: dict[tuple[int, str], tuple[torch.Tensor, list[bool]] | None] = {}
        for ent in self.hidden_entries:
            p: nn.Parameter = ent["param"]
            g = p.grad
            if g is None:
                continue
            if self.weight_decay > 0.0:
                p.data.mul_(wd_mul)
            gf = g.float()  # [m, n]
            moe_mod = ent["moe_mod"]
            c_raw = None
            if moe_mod is not None:
                key = (id(moe_mod), str(ent["steer_role"]))
                if key not in subspace_cache:
                    subspace_cache[key] = moe_mod.get_batch_steering_subspaces(
                        steer_role=str(ent["steer_role"]),
                        num_dirs=self.num_steer_dirs,
                        device=gf.device,
                        dtype=torch.float32,
                    )
                pack = subspace_cache[key]
                e_idx = int(ent["expert_idx"])
                if pack is not None and e_idx < len(pack[1]) and pack[1][e_idx]:
                    c_raw = pack[0][e_idx]
            if c_raw is not None and c_raw.ndim == 2 and c_raw.shape[0] == gf.shape[1]:
                C = c_raw.to(device=gf.device, dtype=torch.float32)  # [n, k_c]
                ent["step"] += 1
                st = ent["step"]
                if ent["m_c"] is None or ent["m_c"].shape != (gf.shape[0], C.shape[1]):
                    ent["m_c"] = torch.zeros((gf.shape[0], C.shape[1]), device=gf.device, dtype=torch.float32)
                    ent["v_c"] = torch.zeros((gf.shape[0], C.shape[1]), device=gf.device, dtype=torch.float32)
                    ent["last_c"] = C.clone()
                else:
                    # Grassmann parallel transport via Procrustes overlap T = C_old^T C_new
                    T = ent["last_c"].t() @ C
                    ent["m_c"] = ent["m_c"] @ T
                    ent["last_c"] = C.clone()

                g_c = gf @ C  # [m, k_c]
                m_c, v_c = ent["m_c"], ent["v_c"]
                m_c.mul_(b1).add_(g_c, alpha=1.0 - b1)
                v_c.mul_(b2).addcmul_(g_c, g_c, value=1.0 - b2)
                m_hat = m_c / (1.0 - b1**st)
                v_hat = v_c / (1.0 - b2**st)
                u_c = m_hat / (v_hat.sqrt().add_(1e-8))
                dw_par = u_c @ C.t()

                g_tail = gf - (g_c @ C.t())
                rms_t = g_tail.pow(2).mean().sqrt().clamp_min(1e-8)
                dw_tail = (g_tail / rms_t).clamp_(-self.clip_val, self.clip_val).mul_(self.tail_scale)
                # Preserve exact orthogonality after elementwise clipping
                dw_tail = dw_tail - (dw_tail @ C) @ C.t()
                delta_w = dw_par + dw_tail
            else:
                # Non-hooked 2D hidden matrix (e.g. attention): RMS-clipped tail step
                rms_t = gf.pow(2).mean().sqrt().clamp_min(1e-8)
                delta_w = (gf / rms_t).clamp_(-self.clip_val, self.clip_val).mul_(self.tail_scale)

            p.data.add_(delta_w.to(dtype=p.dtype), alpha=-self.lr)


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
        base_stats = measure_optimizer_state_bytes(opt.base_optimizer, model)
        base_stats["expert_state_bytes"] = 0
        base_stats["expert_state_mb"] = 0.0
        base_stats["expert_bytes_per_param"] = 0.0
        return base_stats
    if isinstance(opt, AksaLiteNoCoreOptimizer):
        base_stats = measure_optimizer_state_bytes(opt.base_optimizer, model)
        exp_b = 0
        extra_b = 0
        for ent in opt.hidden_entries:
            eb = 0
            for k in ("last_c", "m_c", "v_c"):
                t = ent.get(k)
                if isinstance(t, torch.Tensor):
                    eb += int(t.numel() * t.element_size())
            extra_b += eb
            if ent["is_expert"]:
                exp_b += eb
        tot_b = int(base_stats["total_state_bytes"]) + extra_b
        tot_p = max(1, int(base_stats["total_params"]))
        exp_p = max(1, int(base_stats["expert_params"]))
        base_stats["total_state_bytes"] = tot_b
        base_stats["total_state_mb"] = round(tot_b / (1024.0 * 1024.0), 3)
        base_stats["total_bytes_per_param"] = round(tot_b / float(tot_p), 4)
        base_stats["expert_state_bytes"] = exp_b
        base_stats["expert_state_mb"] = round(exp_b / (1024.0 * 1024.0), 3)
        base_stats["expert_bytes_per_param"] = round(exp_b / float(exp_p), 4)
        return base_stats
    return measure_optimizer_state_bytes(opt, model)


def _run_one(
    name: str,
    cfg: dict[str, Any],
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

    if cfg.get("tail_only"):
        opt: Any = TailOnlyZeroByteOptimizer(
            model, lr=float(args.lr), betas=(0.9, 0.999), weight_decay=0.01, tail_scale=0.5
        )
    elif cfg.get("aksa_lite"):
        opt = AksaLiteNoCoreOptimizer(
            model, lr=float(args.lr), betas=(0.9, 0.999), weight_decay=0.01, num_steer_dirs=4, tail_scale=0.5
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
            core_mask_mode=str(cfg.get("core_mask_mode", "full")),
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
        if hasattr(opt, "set_lr"):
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
    if isinstance(opt, AksaLiteNoCoreOptimizer):
        opt.close()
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
        f"[{name:20s} s={seed:4d}] val={row['final_val_loss']:.5f} | exp={row['exp_B_per_p']:.4f} B/p | "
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
    p.add_argument("--resume", action="store_true")
    p.add_argument("--output", default="benchmarks/aksa_component_ablation_3seed.json")
    args = p.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_turbo_mode(device.type == "cuda")
    caps = PrecisionCapabilities.detect(device)
    print(f"[Caps] {caps}", flush=True)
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
        args.shard_dirs,
        seq_len=args.seq_len,
        vocab_size=vocab_size,
        seed=seeds[0],
        allow_synthetic_fallback=False,
        val_reserve_tokens=262144,
    )
    val_batches = val_sampler.sample_val_batches(
        args.val_batches, args.batch_size, torch.device("cpu"), seed=seeds[0] + 999
    )
    val_tokens = args.val_batches * args.batch_size * args.seq_len
    print(f"[Ablation-3Seed] seeds={seeds} | val_tokens={val_tokens:,} | shard_dirs={args.shard_dirs}", flush=True)

    variants = [
        ("full_aksa_full_core", {"rank": 16, "steer_scale": 1.0, "core_scale": 1.0, "core_mask_mode": "full", "tail_scale": 0.5}),
        ("full_aksa_triu_core", {"rank": 16, "steer_scale": 1.0, "core_scale": 1.0, "core_mask_mode": "triu", "tail_scale": 0.5}),
        ("aksa_lite_no_core", {"aksa_lite": True}),
        ("core_plus_tail_only", {"rank": 16, "steer_scale": 0.0, "core_scale": 1.0, "core_mask_mode": "full", "tail_scale": 0.5}),
        ("tail_only_0byte", {"tail_only": True}),
    ]

    results: dict[str, Any] = {
        "model": {
            "arch": "VanillaMixtralMoE",
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "num_experts": args.num_experts,
            "top_k": 2,
        },
        "shard_dirs": args.shard_dirs,
        "seeds": seeds,
        "steps": args.steps,
        "tokens_per_seed": args.steps * args.batch_size * args.seq_len,
        "val_tokens": val_tokens,
        "lr": args.lr,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "summary": {},
        "runs": [],
    }

    out_path = Path(args.output)
    if args.resume and out_path.is_file():
        import json as _json

        prev = _json.loads(out_path.read_text(encoding="utf-8"))
        results["summary"] = dict(prev.get("summary", {}))
        results["runs"] = list(prev.get("runs", []))
        print(f"[Resume] Loaded existing summaries: {list(results['summary'].keys())}", flush=True)

    for name, cfg in variants:
        if name in results["summary"]:
            print(f"[Resume] Skipping completed variant: {name}", flush=True)
            continue
        v_runs = []
        for s in seeds:
            row = _run_one(name, cfg, s, args, vocab_size, val_batches, device, amp_ctx)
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
            f"=== SUMMARY [{name:20s}] {results['summary'][name]['val_loss_mean']:.5f} +/- "
            f"{results['summary'][name]['val_loss_std']:.5f} | exp={v_runs[0]['exp_B_per_p']:.4f} B/p | "
            f"{results['summary'][name]['tok_per_s_mean']:.0f} tok/s ===",
            flush=True,
        )
        atomic_json(Path(args.output), results)

    print(f"Saved 3-seed component ablation -> {args.output}", flush=True)


if __name__ == "__main__":
    main()

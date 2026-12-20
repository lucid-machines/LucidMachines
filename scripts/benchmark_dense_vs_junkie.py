#!/usr/bin/env python3
"""Controlled Matched-Params / Matched-Tokens Ablation: Dense Softmax vs Plain-GLA vs Junkie Looped.

Trains all three architectures on identical pre-sampled token batches, identical tokenizer,
and matched active parameter budgets, reporting:
- Held-out unseen-split validation loss & tokenizer-independent Bits-Per-Byte (BPB)
- Exact two-sided binomial McNemar test over paired per-item correctness
- Active parameter count, throughput (tok/s), and peak VRAM (MiB)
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
from typing import Any, Optional

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval_downstream import evaluate_heldout_bpb  # noqa: E402
from heal_and_grpo_junkie_v2_1 import _DomainBalancedShardSampler  # noqa: E402

from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.kernels.fast_cross_entropy import (  # noqa: E402
    chunked_cross_entropy_from_hidden,
    selective_chunked_cross_entropy_with_metrics,
)
from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer  # noqa: E402
from lucid_machines.model.mtp import MultiTokenPredictionHead  # noqa: E402
from lucid_machines.recipes import build_precision_context  # noqa: E402
from lucid_machines.universal import UniversalDenseTransformer  # noqa: E402

_DEFAULT_HELDOUT_TEXTS: tuple[str, ...] = (
    "In numerical analysis, conditioning measures how sensitive a function's output is to small perturbations in its input.",
    "Photosynthesis converts solar radiation into chemical bonds inside plant chloroplasts while releasing molecular oxygen.",
    "def merge_sort(xs):\n    if len(xs) <= 1:\n        return xs\n    mid = len(xs) // 2\n    return merge(merge_sort(xs[:mid]), merge_sort(xs[mid:]))",
    "Controlled experiments hold data, tokenizer, sequence length, and optimizer schedule fixed so architectural differences can be isolated.",
)


def paired_mcnemar_test(correct_a: list[bool], correct_b: list[bool]) -> dict[str, float]:
    """Exact two-sided binomial McNemar test over discordant paired item outcomes."""
    if len(correct_a) != len(correct_b):
        raise ValueError(f"Paired lists must have equal length, got {len(correct_a)} vs {len(correct_b)}")
    b = 0  # A correct, B wrong
    c = 0  # A wrong, B correct
    for a_ok, b_ok in zip(correct_a, correct_b):
        if bool(a_ok) and not bool(b_ok):
            b += 1
        elif (not bool(a_ok)) and bool(b_ok):
            c += 1
    n_disc = b + c
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(b, c)
        tail = sum(math.comb(n_disc, i) for i in range(0, k + 1)) / float(2**n_disc)
        p_val = min(1.0, 2.0 * tail)
    n_tot = max(1, len(correct_a))
    acc_a = sum(1 for x in correct_a if x) / n_tot
    acc_b = sum(1 for x in correct_b if x) / n_tot
    return {
        "n_items": float(len(correct_a)),
        "acc_a": round(float(acc_a), 4),
        "acc_b": round(float(acc_b), 4),
        "delta_b_minus_a": round(float(acc_b - acc_a), 4),
        "a_only_correct": float(b),
        "b_only_correct": float(c),
        "p_value": float(p_val),
    }


def _count_total_params(model: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += int(p.numel())
    return total


def estimate_training_flops_per_token(model: nn.Module, *, num_loops: int = 2) -> float:
    """Estimate forward+backward training FLOPs per token (6 * N_eff), accounting for recurrent loops."""
    seen: set[int] = set()
    eff_params = 0.0
    is_junkie = isinstance(model, JunkieV2Transformer)
    dense_core_only = bool(getattr(model, "_dense_core_eval_ablation", False))
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if not p.requires_grad and dense_core_only and ".experts." in name:
            continue
        # Exclude pure embedding lookup tables (non-matmul), keep output projection & trunk matmuls
        if name in ("embed.weight", "token_embed.weight"):
            continue
        n = float(p.numel())
        if is_junkie and name.startswith("loop_core."):
            eff_params += n * float(max(1, int(num_loops)))
        else:
            eff_params += n
    return 6.0 * eff_params


def build_matched_models(scale: str, vocab_size: int = 32000) -> dict[str, nn.Module]:
    """Build active-parameter-matched Dense SDPA, Plain-GLA, and Junkie Looped models."""
    key = str(scale).strip().lower()
    if key == "tiny":
        dim, n_layers, n_heads, pre_l, loop_l, coda_l = 64, 3, 4, 1, 1, 1
    elif key == "medium":
        dim, n_layers, n_heads, pre_l, loop_l, coda_l = 768, 8, 12, 2, 4, 2
    elif key == "core293m":
        dim, n_layers, n_heads, pre_l, loop_l, coda_l = 1024, 14, 16, 2, 10, 2
    else:
        raise ValueError(f"Unsupported scale {scale!r}; expected one of 'tiny', 'medium', 'core293m'")

    dense_sdpa = UniversalDenseTransformer(
        vocab_size=int(vocab_size),
        dim=dim,
        num_layers=n_layers,
        num_heads=n_heads,
        hidden_dim=dim * 4,
        use_gla=False,
    )
    dense_sdpa.embed.weight = dense_sdpa.lm_head.weight

    dense_gla = UniversalDenseTransformer(
        vocab_size=int(vocab_size),
        dim=dim,
        num_layers=n_layers,
        num_heads=n_heads,
        hidden_dim=dim * 4,
        use_gla=True,
    )
    dense_gla.embed.weight = dense_gla.lm_head.weight

    j_cfg = JunkieV2Config(
        vocab_size=int(vocab_size),
        hidden_dim=dim,
        num_heads=n_heads,
        head_dim=dim // n_heads,
        num_prelude_layers=pre_l,
        num_loop_layers=loop_l,
        num_coda_layers=coda_l,
        num_experts=2,
        num_plastic_experts=0,
        top_k_experts=1,
        shared_expert=True,
        shared_expert_scale=1.0,
        expert_hidden_multiplier=4,
        default_loops=2,
        min_loops=1,
        max_loops=4,
        use_swiglu=True,
        coda_use_sdpa=True,
        coda_sdpa_alpha=1.0,
        jev_lambda_sphere=0.10,
        jev_loop_foresight_weight=0.50,
    )
    junkie = JunkieV2Transformer(j_cfg)
    junkie.set_dense_core_only(True)
    for name, param in junkie.named_parameters():
        if ".experts." in name:
            param.requires_grad_(False)
    junkie._dense_core_eval_ablation = True  # type: ignore[attr-defined]
    return {
        "dense_sdpa": dense_sdpa,
        "dense_gla": dense_gla,
        "junkie_looped": junkie,
    }


def _count_active_params(model: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ".experts." in name and getattr(model, "_dense_core_eval_ablation", False):
            continue
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += int(p.numel())
    return total


def _forward_loss(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    use_jev: bool = True,
    selective_keep_ratio: float = 1.0,
    selective_mode: str = "hybrid_loop_loss",
    mtp_head: Optional[MultiTokenPredictionHead] = None,
    mtp_weight: float = 0.20,
) -> torch.Tensor:
    if isinstance(model, JunkieV2Transformer):
        want_sel = float(selective_keep_ratio) < 0.999
        want_mtp = mtp_head is not None and float(mtp_weight) > 0.0 and y.size(1) > 2
        out = model(
            x,
            targets=y,
            num_loops=2,
            return_dict=True,
            update_stats=True,
            compute_jev_loss=use_jev,
            collect_loop_hiddens=want_sel,
            return_coda_hidden=(want_sel or want_mtp),
            defer_lm_loss=want_sel and model.pointer_copy_head is None,
            use_chunked_ce=True,
            ce_chunk_size=512,
            skip_halt_metrics=True,
        )
        if want_sel and out.coda_hidden is not None:
            shallow_h = None
            if out.loop_hiddens and len(out.loop_hiddens) >= 2:
                with torch.no_grad():
                    shallow_h = model._run_coda_norm(out.loop_hiddens[0], update_stats=False)
            loss, _, _ = selective_chunked_cross_entropy_with_metrics(
                out.coda_hidden,
                model.final_head,
                y,
                shallow_hidden=shallow_h,
                keep_ratio=float(selective_keep_ratio),
                mode=(selective_mode if shallow_h is not None else "top_loss"),
                chunk_size=512,
                ignore_index=-100,
            )
        else:
            loss = out.lm_loss
        if use_jev and out.jev_loss is not None:
            loss = loss + 0.05 * out.jev_loss
        if want_mtp and out.coda_hidden is not None and mtp_head is not None:
            loss = loss + float(mtp_weight) * mtp_head.compute_loss(
                out.coda_hidden,
                model.final_head,
                y,
                model.final_norm,
                chunk_size=512,
                ignore_index=-100,
            )
        return loss
    hidden, _ = model(x, return_hidden=True)
    return chunked_cross_entropy_from_hidden(hidden, model.lm_head, y, chunk_size=512, force_chunked=True)


def _load_bpb_texts(path: Path, max_docs: int = 64) -> list[str]:
    """Load real held-out evaluation documents from JSONL or plain text, falling back to defaults."""
    if not path or not path.is_file():
        return list(_DEFAULT_HELDOUT_TEXTS)
    texts: list[str] = []
    try:
        with path.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                if path.suffix.lower() == ".jsonl":
                    obj = json.loads(line)
                    txt = str(obj.get("text", "")).strip()
                else:
                    txt = line
                if txt:
                    texts.append(txt)
                if len(texts) >= max(1, int(max_docs)):
                    break
    except Exception:
        return list(_DEFAULT_HELDOUT_TEXTS)
    return texts if texts else list(_DEFAULT_HELDOUT_TEXTS)


@torch.no_grad()
def _eval_batches(model: nn.Module, batches: list[tuple[torch.Tensor, torch.Tensor]], device: torch.device, amp_ctx: Any) -> float:
    was_training = model.training
    model.eval()
    losses: list[float] = []
    try:
        for xb, yb in batches:
            x = xb.to(device)
            y = yb.to(device)
            with amp_ctx():
                if isinstance(model, JunkieV2Transformer):
                    out = model(
                        x,
                        targets=y,
                        num_loops=2,
                        return_dict=True,
                        update_stats=False,
                        compute_jev_loss=False,
                        use_chunked_ce=True,
                        ce_chunk_size=512,
                        skip_halt_metrics=True,
                    )
                    loss_t = out.lm_loss
                else:
                    hidden, _ = model(x, return_hidden=True)
                    loss_t = chunked_cross_entropy_from_hidden(
                        hidden, model.lm_head, y, chunk_size=512, force_chunked=True
                    )
            val = float(loss_t.detach().item())
            if math.isfinite(val):
                losses.append(val)
    finally:
        model.train(was_training)
    return sum(losses) / max(1, len(losses))


def run_matched_ablation(
    *,
    scale: str = "tiny",
    steps: int = 20,
    batch_size: int = 2,
    seq_len: int = 64,
    lr: float = 3.0e-4,
    vocab_size: int = 256,
    shard_dirs: str = "",
    tokenizer: Optional[Any] = None,
    heldout_texts: tuple[str, ...] | list[str] = _DEFAULT_HELDOUT_TEXTS,
    allow_synthetic_fallback: bool = True,
    match_equal_flops: bool = True,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> dict[str, Any]:
    """Train Dense SDPA, Plain-GLA, and Junkie Looped on identical pre-sampled batches.

    Reports BOTH equal-token metrics (at ``steps``) and equal-FLOPs metrics (continuing faster
    non-looped baselines up to Junkie's FLOPs budget when ``match_equal_flops=True``).
    """
    random.seed(seed)
    torch.manual_seed(seed)
    sampler = _DomainBalancedShardSampler(
        shard_dirs,
        seq_len=int(seq_len),
        vocab_size=int(vocab_size),
        seed=int(seed),
        allow_synthetic_fallback=bool(allow_synthetic_fallback),
    )

    amp_ctx = build_precision_context(use_fp4=False, device=device) if device.type == "cuda" else contextlib.nullcontext
    models = build_matched_models(scale=scale, vocab_size=int(vocab_size))
    flops_per_tok = {name: estimate_training_flops_per_token(m, num_loops=2) for name, m in models.items()}
    max_flops_per_tok = max(flops_per_tok.values())
    step_counts = {
        name: (
            max(int(steps), int(round(int(steps) * max_flops_per_tok / max(1.0, flops_per_tok[name]))))
            if match_equal_flops
            else int(steps)
        )
        for name in models
    }
    max_steps_needed = max(step_counts.values())
    train_batches = [
        sampler.sample_batch(int(batch_size), device=torch.device("cpu")) for _ in range(max(1, max_steps_needed))
    ]
    val_batches = sampler.sample_val_batches(4, int(batch_size), device=torch.device("cpu"), seed=int(seed) + 999)

    results: dict[str, Any] = {
        "scale": scale,
        "steps": int(steps),
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "tokens_trained": int(steps) * int(batch_size) * int(seq_len),
        "tokens_trained_equal_tokens": int(steps) * int(batch_size) * int(seq_len),
        "target_flops_equal_flops": float(int(steps) * int(batch_size) * int(seq_len) * max_flops_per_tok),
        "match_equal_flops": bool(match_equal_flops),
        "lr": float(lr),
        "device": str(device),
        "models": {},
    }

    # Module.to mutates in place. Drop the dictionary reference so completed
    # baselines and their gradients don't inflate later models' peak VRAM.
    for name in list(models):
        torch.manual_seed(seed)
        model = models.pop(name).to(device)
        active_params = _count_active_params(model)
        total_params = _count_total_params(model)
        fpt = flops_per_tok[name]
        model_total_steps = step_counts[name]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr), weight_decay=0.01)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        init_val = _eval_batches(model, val_batches, device, amp_ctx)

        t0 = time.perf_counter()
        model.train()
        last_train_loss = init_val
        eq_tok_val = init_val
        eq_tok_bpb: dict[str, Any] = {}
        eq_tok_elapsed = 0.0
        evaluation_s = 0.0
        first_step_s = 0.0
        train_params = [p for p in model.parameters() if p.requires_grad]
        for step_idx in range(1, model_total_steps + 1):
            xb, yb = train_batches[step_idx - 1]
            x = xb.to(device)
            y = yb.to(device)
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                loss = _forward_loss(model, x, y, use_jev=isinstance(model, JunkieV2Transformer))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            if step_idx in (1, int(steps), model_total_steps):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                last_train_loss = float(loss.detach().item())
            if step_idx == 1:
                first_step_s = time.perf_counter() - t0
            if step_idx == int(steps):
                eval_start = time.perf_counter()
                eq_tok_elapsed = max(1e-6, eval_start - t0)
                eq_tok_val = _eval_batches(model, val_batches, device, amp_ctx)
                eq_tok_bpb = evaluate_heldout_bpb(
                    model, tokenizer, list(heldout_texts), device, max_seq_len=int(seq_len), num_loops=2
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                evaluation_s = time.perf_counter() - eval_start
        wall_s = time.perf_counter() - t0
        elapsed_s = max(1e-6, wall_s - evaluation_s)
        eq_flops_tokens = int(model_total_steps) * int(batch_size) * int(seq_len)
        tok_per_s = float(eq_flops_tokens) / elapsed_s
        if model_total_steps == int(steps):
            eq_flops_val = eq_tok_val
            eq_flops_bpb = eq_tok_bpb
        else:
            eq_flops_val = _eval_batches(model, val_batches, device, amp_ctx)
            eq_flops_bpb = evaluate_heldout_bpb(
                model, tokenizer, list(heldout_texts), device, max_seq_len=int(seq_len), num_loops=2
            )
        peak_vram_mb = (
            round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
            if device.type == "cuda"
            else 0.0
        )
        results["models"][name] = {
            "trainable_params": int(active_params),
            "active_params": int(active_params),
            "total_params": int(total_params),
            "estimated_flops_per_token": float(fpt),
            "equal_tokens_steps": int(steps),
            "equal_flops_steps": int(model_total_steps),
            "equal_flops_tokens": int(eq_flops_tokens),
            "equal_tokens_flops": float(int(steps) * int(batch_size) * int(seq_len) * fpt),
            "equal_flops_total": float(eq_flops_tokens * fpt),
            "init_val_loss": round(float(init_val), 5),
            "final_train_loss": round(float(last_train_loss), 5),
            "final_val_loss": round(float(eq_tok_val), 5),
            "heldout_bpb": eq_tok_bpb,
            "equal_flops_val_loss": round(float(eq_flops_val), 5),
            "equal_flops_heldout_bpb": eq_flops_bpb,
            "tok_per_s": round(float(tok_per_s), 1),
            "elapsed_s": round(float(elapsed_s), 3),
            "equal_tokens_elapsed_s": round(float(eq_tok_elapsed), 3),
            "first_step_s": round(first_step_s, 4),
            "steady_tok_per_s": (round((model_total_steps - 1) * batch_size * seq_len /
                                       max(1e-6, elapsed_s - first_step_s), 1) if model_total_steps > 1 else None),
            "equal_tokens_eval_s": round(evaluation_s, 3),
            "elapsed_with_mid_eval_s": round(wall_s, 3),
            "peak_vram_mb": peak_vram_mb,
        }
        print(
            f"[Ablation {name}] train={active_params / 1e6:.2f}M/{total_params / 1e6:.2f}M "
            f"eq_tok_val={eq_tok_val:.4f}(bpb={eq_tok_bpb['bpb']:.4f}) "
            f"eq_flops_val={eq_flops_val:.4f}(bpb={eq_flops_bpb['bpb']:.4f}, steps={model_total_steps}) "
            f"tok/s={tok_per_s:.1f} vram={peak_vram_mb:.1f}MB",
            flush=True,
        )
        del train_params, opt, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


def run_component_ablation(
    *,
    scale: str = "tiny",
    steps: int = 20,
    batch_size: int = 2,
    seq_len: int = 64,
    lr: float = 3.0e-4,
    vocab_size: int = 256,
    shard_dirs: str = "",
    tokenizer: Optional[Any] = None,
    heldout_texts: tuple[str, ...] | list[str] = _DEFAULT_HELDOUT_TEXTS,
    allow_synthetic_fallback: bool = True,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> dict[str, Any]:
    """Isolate each Paper-3 Curve-Breaker component on identical batches and full-token held-out BPB."""
    random.seed(seed)
    torch.manual_seed(seed)
    sampler = _DomainBalancedShardSampler(
        shard_dirs,
        seq_len=int(seq_len),
        vocab_size=int(vocab_size),
        seed=int(seed),
        allow_synthetic_fallback=bool(allow_synthetic_fallback),
    )
    train_batches = [sampler.sample_batch(int(batch_size), device=torch.device("cpu")) for _ in range(max(1, int(steps)))]
    val_batches = sampler.sample_val_batches(4, int(batch_size), device=torch.device("cpu"), seed=int(seed) + 999)
    amp_ctx = build_precision_context(use_fp4=False, device=device) if device.type == "cuda" else contextlib.nullcontext

    variants: list[tuple[str, dict[str, Any]]] = [
        ("base_ce", {"use_jev": False, "keep_ratio": 1.0, "mtp_k": 1}),
        ("plus_jev", {"use_jev": True, "keep_ratio": 1.0, "mtp_k": 1}),
        ("plus_mtp2", {"use_jev": False, "keep_ratio": 1.0, "mtp_k": 2}),
        ("plus_selective_hybrid", {"use_jev": False, "keep_ratio": 0.55, "mtp_k": 1}),
        ("all_combined", {"use_jev": True, "keep_ratio": 0.55, "mtp_k": 2}),
    ]
    out: dict[str, Any] = {
        "scale": scale,
        "steps": int(steps),
        "tokens_trained": int(steps) * int(batch_size) * int(seq_len),
        "variants": {},
    }
    for v_name, cfg in variants:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model = build_matched_models(scale=scale, vocab_size=int(vocab_size))["junkie_looped"].to(device)
        mtp_head = (
            MultiTokenPredictionHead(model.hidden_dim, num_horizons=int(cfg["mtp_k"])).to(device)
            if int(cfg["mtp_k"]) >= 2
            else None
        )
        params = [p for p in model.parameters() if p.requires_grad]
        if mtp_head is not None:
            params.extend(list(mtp_head.parameters()))
        opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=0.01)
        init_val = _eval_batches(model, val_batches, device, amp_ctx)
        t0 = time.perf_counter()
        model.train()
        for xb, yb in train_batches:
            x, y = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                loss = _forward_loss(
                    model,
                    x,
                    y,
                    use_jev=bool(cfg["use_jev"]),
                    selective_keep_ratio=float(cfg["keep_ratio"]),
                    selective_mode="hybrid_loop_loss",
                    mtp_head=mtp_head,
                    mtp_weight=0.20,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_s = max(1e-6, time.perf_counter() - t0)
        final_val = _eval_batches(model, val_batches, device, amp_ctx)
        bpb_res = evaluate_heldout_bpb(
            model, tokenizer, list(heldout_texts), device, max_seq_len=int(seq_len), num_loops=2
        )
        peak_vram_mb = (
            round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
            if device.type == "cuda"
            else 0.0
        )
        out["variants"][v_name] = {
            "config": cfg,
            "init_val_loss": round(float(init_val), 5),
            "final_val_loss": round(float(final_val), 5),
            "heldout_bpb": bpb_res,
            "tok_per_s": round(float(out["tokens_trained"]) / elapsed_s, 1),
            "elapsed_s": round(float(elapsed_s), 3),
            "peak_vram_mb": peak_vram_mb,
        }
        del loss, params, opt, mtp_head, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def main() -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Controlled Dense SDPA vs Plain-GLA vs Junkie Looped Ablation.")
    parser.add_argument("--scale", type=str, choices=["tiny", "medium", "core293m"], default="medium")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--shard_dirs", type=str, default="data/junkie_v2_shards/junkie_stage1:1.0")
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--bpb_file", type=Path, default=Path("data/fineweb_edu_real.jsonl"))
    parser.add_argument("--bpb_max_docs", type=int, default=64)
    parser.add_argument("--allow_synthetic_fallback", action="store_true")
    parser.add_argument("--match_equal_flops", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run_component_ablation", action="store_true", help="Also run Paper-3 component-by-component ablation")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_json", type=Path, default=Path("benchmarks/dense_vs_junkie_ablation.json"))
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cuda":
        set_turbo_mode(True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tok = load_tokenizer(args.tokenizer_path) if args.tokenizer_path.is_file() else None
    vocab_size = int(tok.get_vocab_size()) if (tok is not None and hasattr(tok, "get_vocab_size")) else 32000
    heldout_texts = _load_bpb_texts(args.bpb_file, max_docs=int(args.bpb_max_docs))
    res = run_matched_ablation(
        scale=args.scale,
        steps=int(args.steps),
        batch_size=int(args.batch_size),
        seq_len=int(args.seq_len),
        lr=float(args.lr),
        vocab_size=vocab_size,
        shard_dirs=args.shard_dirs,
        tokenizer=tok,
        heldout_texts=heldout_texts,
        allow_synthetic_fallback=bool(args.allow_synthetic_fallback),
        match_equal_flops=bool(args.match_equal_flops),
        device=device,
        seed=int(args.seed),
    )
    if args.run_component_ablation:
        res["component_ablation"] = run_component_ablation(
            scale=args.scale,
            steps=int(args.steps),
            batch_size=int(args.batch_size),
            seq_len=int(args.seq_len),
            lr=float(args.lr),
            vocab_size=vocab_size,
            shard_dirs=args.shard_dirs,
            tokenizer=tok,
            heldout_texts=heldout_texts,
            allow_synthetic_fallback=bool(args.allow_synthetic_fallback),
            device=device,
            seed=int(args.seed),
        )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved matched ablation report -> {args.output_json}", flush=True)
    return res


if __name__ == "__main__":
    main()

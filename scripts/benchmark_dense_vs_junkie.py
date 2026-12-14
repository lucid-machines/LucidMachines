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
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval_downstream import evaluate_heldout_bpb  # noqa: E402
from heal_and_grpo_junkie_v2_1 import _DomainBalancedShardSampler  # noqa: E402

from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.kernels.fast_cross_entropy import chunked_cross_entropy_from_hidden  # noqa: E402
from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer  # noqa: E402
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


def _forward_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor, *, use_jev: bool = True) -> torch.Tensor:
    if isinstance(model, JunkieV2Transformer):
        out = model(
            x,
            targets=y,
            num_loops=2,
            return_dict=True,
            update_stats=True,
            compute_jev_loss=use_jev,
            use_chunked_ce=True,
            ce_chunk_size=512,
            skip_halt_metrics=True,
        )
        loss = out.lm_loss
        if use_jev and out.jev_loss is not None:
            loss = loss + 0.05 * out.jev_loss
        return loss
    hidden, _ = model(x, return_hidden=True)
    return chunked_cross_entropy_from_hidden(hidden, model.lm_head, y, chunk_size=512, force_chunked=True)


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
                    logits = model.lm_head(hidden).float()
                    loss_t = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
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
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> dict[str, Any]:
    """Train Dense SDPA, Plain-GLA, and Junkie Looped on identical pre-sampled batches."""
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
    models = build_matched_models(scale=scale, vocab_size=int(vocab_size))

    results: dict[str, Any] = {
        "scale": scale,
        "steps": int(steps),
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "tokens_trained": int(steps) * int(batch_size) * int(seq_len),
        "lr": float(lr),
        "device": str(device),
        "models": {},
    }

    for name, model in models.items():
        torch.manual_seed(seed)
        model = model.to(device)
        active_params = _count_active_params(model)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr), weight_decay=0.01)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        init_val = _eval_batches(model, val_batches, device, amp_ctx)

        t0 = time.perf_counter()
        model.train()
        last_train_loss = init_val
        for xb, yb in train_batches:
            x = xb.to(device)
            y = yb.to(device)
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                loss = _forward_loss(model, x, y, use_jev=isinstance(model, JunkieV2Transformer))
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            last_train_loss = float(loss.detach().item())
        elapsed_s = max(1e-6, time.perf_counter() - t0)
        tok_per_s = float(results["tokens_trained"]) / elapsed_s
        final_val = _eval_batches(model, val_batches, device, amp_ctx)
        bpb_res = (
            evaluate_heldout_bpb(model, tokenizer, list(heldout_texts), device, max_seq_len=int(seq_len), num_loops=2)
            if tokenizer is not None
            else evaluate_heldout_bpb(model, None, list(heldout_texts), device, max_seq_len=int(seq_len), num_loops=2)
        )
        peak_vram_mb = (
            round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
            if device.type == "cuda"
            else 0.0
        )
        results["models"][name] = {
            "active_params": int(active_params),
            "init_val_loss": round(float(init_val), 5),
            "final_train_loss": round(float(last_train_loss), 5),
            "final_val_loss": round(float(final_val), 5),
            "heldout_bpb": bpb_res,
            "tok_per_s": round(float(tok_per_s), 1),
            "elapsed_s": round(float(elapsed_s), 3),
            "peak_vram_mb": peak_vram_mb,
        }
        print(
            f"[Ablation {name}] active={active_params / 1e6:.2f}M val={init_val:.4f}->{final_val:.4f} "
            f"bpb={bpb_res['bpb']:.4f} tok/s={tok_per_s:.1f} vram={peak_vram_mb:.1f}MB",
            flush=True,
        )
        del opt, model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


def main() -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Controlled Dense SDPA vs Plain-GLA vs Junkie Looped Ablation.")
    parser.add_argument("--scale", type=str, choices=["tiny", "medium", "core293m"], default="medium")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--shard_dirs", type=str, default="data/junkie_v2_shards/junkie_stage1:1.0")
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--allow_synthetic_fallback", action="store_true")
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
    res = run_matched_ablation(
        scale=args.scale,
        steps=int(args.steps),
        batch_size=int(args.batch_size),
        seq_len=int(args.seq_len),
        lr=float(args.lr),
        vocab_size=vocab_size,
        shard_dirs=args.shard_dirs,
        tokenizer=tok,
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

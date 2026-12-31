#!/usr/bin/env python3
"""Table 3: Stock Hugging Face 7B MoE (OLMoE-1B-7B, 64 Experts) Single-GPU Fine-Tuning Benchmark (Aksa Paper).

Demonstrates single-GPU full-parameter fine-tuning of a real 6.9B-parameter, 64-expert
Hugging Face MoE (`allenai/OLMoE-1B-7B-0924`) on 1x 40GB A100 where FP32 AdamW OOMs:
  - adamw       (FP32 AdamW — verifies OOM boundary on single 40GB GPU)
  - adamw_8bit  (bitsandbytes 8-bit AdamW)
  - lora_r16    (standard rank-16 LoRA on attention & experts)
  - apollo_r16  (zero-SVD APOLLO on experts)
  - aksa        (drop-in 1-line Aksa(model) with auto-attached HF MoE centroid hooks)

Evaluates on GSM8K train/test (or synthetic tiny smoke mode via --tiny_smoke) and logs
exact peak VRAM (MB), OOM status, tok/s, held-out NLL, and GSM8K exact-match accuracy.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import re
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
    _apply_lr,
    _cosine_lr,
    _get_bnb_adamw8bit,
    atomic_json,
    measure_optimizer_state_bytes,
)

from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.optim.centroid import Aksa  # noqa: E402
from lucid_machines.recipes import build_precision_context  # noqa: E402
from lucid_machines.runtime.capabilities import PrecisionCapabilities  # noqa: E402


class _SimpleLoRALinear(nn.Module):
    """Minimal self-contained LoRA wrapper (zero external peft dependency required)."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(max(1, rank))
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_a = nn.Parameter(torch.randn(rank, base.in_features, device=dev, dtype=dt) * (1.0 / math.sqrt(rank)))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=dt))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a.t() @ self.lora_b.t()) * self.scale


def _apply_lora_to_model(model: nn.Module, rank: int = 16) -> tuple[int, int]:
    for p in model.parameters():
        p.requires_grad_(False)
    replaced = 0
    expert_replaced = 0
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    for mod_name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                setattr(mod, child_name, _SimpleLoRALinear(child, rank=rank))
                replaced += 1
                if ".experts." in f"{mod_name}.{child_name}":
                    expert_replaced += 1
    return replaced, expert_replaced


def _extract_gsm8k_num(text: str) -> str:
    m = re.search(r"####\s*(-?\d[\d,\.]*)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?\d[\d,\.]*", text)
    return nums[-1].replace(",", "").strip() if nums else ""


def _load_model_and_tokenizer(args: argparse.Namespace, device: torch.device) -> tuple[nn.Module, Any]:
    if args.tiny_smoke:
        from benchmark_optimizer_lr_sweep import VanillaMixtralMoE

        class _CausalWrapper(nn.Module):
            def __init__(self, inner: nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
                logits = self.inner(input_ids)
                loss = None
                if labels is not None:
                    loss = torch.nn.functional.cross_entropy(
                        logits[:, :-1, :].float().reshape(-1, logits.size(-1)),
                        labels[:, 1:].reshape(-1),
                        ignore_index=-100,
                    )
                return type("_Out", (), {"logits": logits, "loss": loss})()

        inner = VanillaMixtralMoE(
            vocab_size=256,
            hidden_dim=64,
            num_layers=2,
            num_heads=2,
            head_dim=32,
            num_experts=4,
            top_k=2,
        )
        return _CausalWrapper(inner).to(device=device), None

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype)
    if args.grad_checkpoint and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False
    return model.to(device=device), tok


def _load_gsm8k_batches(
    args: argparse.Namespace,
    tok: Any,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]], list[dict[str, str]]]:
    if args.tiny_smoke or tok is None:
        gen = torch.Generator().manual_seed(args.seed)
        train_b = []
        for _ in range(max(4, args.steps)):
            x = torch.randint(0, 256, (args.batch_size, args.seq_len), generator=gen)
            train_b.append((x, x.clone()))
        val_b = train_b[:2]
        return train_b, val_b, []

    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main")
    train_texts = [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in ds["train"]]
    val_rows = [{"question": r["question"], "answer": r["answer"]} for r in ds["test"].select(range(args.eval_samples))]

    def _pack(texts: list[str], limit_batches: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        idx = 0
        while len(batches) < limit_batches:
            chunk = [texts[(idx + i) % len(texts)] for i in range(args.batch_size)]
            idx += args.batch_size
            enc = tok(chunk, truncation=True, max_length=args.seq_len, padding="max_length", return_tensors="pt")
            ids = enc["input_ids"]
            labels = ids.clone()
            labels[enc["attention_mask"] == 0] = -100
            batches.append((ids, labels))
        return batches

    train_batches = _pack(train_texts, args.steps)
    val_texts = [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in val_rows]
    val_batches = _pack(val_texts, max(2, min(16, len(val_texts) // max(1, args.batch_size))))
    return train_batches, val_batches, val_rows


@torch.no_grad()
def _eval_loss(
    model: nn.Module,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    amp_ctx: Any,
) -> float:
    was_train = model.training
    model.eval()
    losses: list[float] = []
    try:
        for ids, labels in val_batches:
            with amp_ctx():
                out = model(input_ids=ids.to(device), labels=labels.to(device))
            losses.append(float(out.loss.detach().item()))
    finally:
        model.train(was_train)
    return sum(losses) / max(1, len(losses))


@torch.no_grad()
def _eval_gsm8k_accuracy(
    model: nn.Module,
    tok: Any,
    val_rows: list[dict[str, str]],
    device: torch.device,
    max_new_tokens: int = 128,
    gen_batch_size: int = 16,
) -> float | None:
    if tok is None or not val_rows:
        return None
    was_train = model.training
    prev_cache = getattr(getattr(model, "config", None), "use_cache", None)
    prev_padding_side = getattr(tok, "padding_side", "right")
    if hasattr(model, "config"):
        model.config.use_cache = True
    tok.padding_side = "left"
    model.eval()
    correct = 0
    total = len(val_rows)
    try:
        for start in range(0, total, gen_batch_size):
            chunk = val_rows[start : start + gen_batch_size]
            prompts = [f"Question: {row['question']}\nAnswer:" for row in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=384).to(device)
            prompt_len = int(enc["input_ids"].shape[1])
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
            for i, row in enumerate(chunk):
                pred_txt = tok.decode(gen[i][prompt_len:], skip_special_tokens=True)
                if _extract_gsm8k_num(pred_txt) == _extract_gsm8k_num(row["answer"]):
                    correct += 1
            print(f"    [GSM8K eval] {min(start + gen_batch_size, total)}/{total} correct={correct}", flush=True)
    finally:
        tok.padding_side = prev_padding_side
        if prev_cache is not None and hasattr(model, "config"):
            model.config.use_cache = prev_cache
        model.train(was_train)
    return round(100.0 * float(correct) / float(total), 2)


def run_olmoe_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    caps = PrecisionCapabilities.detect(device)
    print(f"[OLMoE-7B] Device={device} | Capabilities={caps}", flush=True)
    if device.type == "cuda":
        set_turbo_mode(True)

    # Load tokenizer & batches once (never load full 7B weights on CPU just for tokenizer)
    if args.tiny_smoke:
        tok = None
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
    train_batches, val_batches, val_rows = _load_gsm8k_batches(args, tok)
    amp_ctx = build_precision_context(use_fp4=False, device=device) if device.type == "cuda" else contextlib.nullcontext

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    existing_results: dict[str, Any] = {}
    if getattr(args, "resume", False) and args.output_json.exists():
        try:
            existing_results = dict(json.loads(args.output_json.read_text(encoding="utf-8")).get("results", {}))
        except Exception:
            existing_results = {}
    report: dict[str, Any] = {
        "model_id": "tiny_smoke_mixtral" if args.tiny_smoke else args.model_id,
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "seq_len": int(args.seq_len),
        "rank": int(args.rank),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "results": existing_results,
    }

    for method in methods:
        print(f"\n[OLMoE-7B] Running method: {method}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        model: nn.Module | None = None
        opt: Any = None
        out: Any = None
        oom_err: str | None = None
        try:
            torch.manual_seed(args.seed)
            model, _ = _load_model_and_tokenizer(args, device)
            lr = float(args.lr)

            if method == "adamw":
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
            elif method == "adamw_8bit":
                cls = _get_bnb_adamw8bit()
                if cls is None or device.type != "cuda":
                    report["results"][method] = {"status": "skipped_no_bnb"}
                    continue
                opt = cls(model.parameters(), lr=lr, weight_decay=0.01)
            elif method == "lora_r16":
                total_lora, expert_lora = _apply_lora_to_model(model, rank=args.rank)
                if expert_lora == 0:
                    raise RuntimeError(
                        f"lora_r16 wrapped {total_lora} layers but 0 MoE expert nn.Linear layers! "
                        "Ensure transformers<5.0 (nn.ModuleList experts) for fair OLMoE LoRA comparison."
                    )
                opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
            elif method in ("apollo_r16", "apollo_r16_8bit_base"):
                opt = ApolloExpertOptimizer(
                    model,
                    lr=lr,
                    rank=args.rank,
                    update_proj_gap=200,
                    weight_decay=0.01,
                    use_8bit_base=(method == "apollo_r16_8bit_base" and device.type == "cuda"),
                )
                apollo_exp = sum(len(g["params"]) for g in opt.param_groups if g.get("apollo"))
                if apollo_exp == 0:
                    raise RuntimeError(
                        f"{method} found 0 2D MoE expert parameters! "
                        "Ensure transformers<5.0 (nn.ModuleList experts) for fair OLMoE comparison."
                    )
            elif method in ("aksa", "aksa_nocore", "aksa_v2"):
                is_v2 = method == "aksa_v2"
                opt = Aksa(
                    model,
                    lr=lr,
                    rank=args.rank,
                    num_steer_dirs=4,
                    tail_scale=(1.0 if is_v2 else float(args.tail_scale)),
                    tail_mode=("whitened" if is_v2 else "scalar"),
                    steer_update_gap=(20 if is_v2 else 2),
                    use_core=(method == "aksa"),
                    attach_dense_hooks=is_v2,
                    use_muon=False,
                    use_8bit_base=(device.type == "cuda"),
                    auto_attach_hooks=True,
                    require_experts=True,
                )
            else:
                raise ValueError(f"Unknown method: {method!r}")

            init_val = _eval_loss(model, val_batches, device, amp_ctx)
            t0 = time.perf_counter()
            mem_stats: dict[str, Any] = {}
            total_steps = len(train_batches)
            for step_idx, (ids, labels) in enumerate(train_batches, start=1):
                if getattr(args, "cosine_schedule", True):
                    cur_lr = _cosine_lr(step_idx, total_steps, lr, warmup_frac=0.10, min_ratio=0.10)
                    _apply_lr(opt, cur_lr)
                opt.zero_grad(set_to_none=True)
                with amp_ctx():
                    out = model(input_ids=ids.to(device), labels=labels.to(device))
                out.loss.backward()
                out = None
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if step_idx == 1:
                    mem_stats = measure_optimizer_state_bytes(opt, model)
                if step_idx % 50 == 0 or step_idx == 1:
                    print(
                        f"  [{method}] step {step_idx}/{len(train_batches)} "
                        f"elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )

            elapsed = time.perf_counter() - t0
            final_val = _eval_loss(model, val_batches, device, amp_ctx)
            gsm_acc = _eval_gsm8k_accuracy(model, tok, val_rows, device) if args.eval_generate else None
            peak_vram_mb = (
                round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
                if device.type == "cuda"
                else 0.0
            )
            tok_s = round(float(args.steps * args.batch_size * args.seq_len) / max(1e-6, elapsed), 1)
            report["results"][method] = {
                "status": "ok",
                "lr": lr,
                "cosine_schedule": bool(getattr(args, "cosine_schedule", True)),
                "tail_scale": (1.0 if method == "aksa_v2" else float(args.tail_scale)) if method in ("aksa", "aksa_nocore", "aksa_v2") else None,
                "init_val_loss": round(init_val, 5),
                "final_val_loss": round(final_val, 5),
                "gsm8k_acc_pct": gsm_acc,
                "peak_vram_mb": peak_vram_mb,
                "elapsed_s": round(elapsed, 2),
                "tok_per_s": tok_s,
                "memory": mem_stats,
            }
            print(
                f"[OLMoE-7B {method:12s}] val={init_val:.4f}->{final_val:.4f} "
                f"vram={peak_vram_mb:.0f}MB tok/s={tok_s:.0f} gsm8k={gsm_acc}",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError as exc:
            oom_err = str(exc)[:200]
            exc.__traceback__ = None
        # Free ALL CUDA tensors AFTER exiting try/except so traceback frames cannot pin OOM VRAM
        out = None
        opt = None
        model = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        if oom_err is not None:
            report["results"][method] = {"status": "oom", "error": oom_err}
            print(f"[OLMoE-7B {method:12s}] OOM on single GPU: {oom_err}", flush=True)
        atomic_json(args.output_json, report)

    print(f"Saved OLMoE-7B benchmark -> {args.output_json}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Table 3: Stock HF OLMoE-1B-7B single-GPU SFT benchmark.")
    parser.add_argument("--model_id", type=str, default="allenai/OLMoE-1B-7B-0924")
    parser.add_argument("--methods", type=str, default="adamw,adamw_8bit,lora_r16,apollo_r16,aksa")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--tail_scale", type=float, default=0.5)
    parser.add_argument("--no_cosine_schedule", dest="cosine_schedule", action="store_false")
    parser.set_defaults(cosine_schedule=True)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--eval_samples", type=int, default=100)
    parser.add_argument("--eval_generate", action="store_true")
    parser.add_argument("--grad_checkpoint", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tiny_smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output_json", type=Path, default=Path("benchmarks/aksa_olmoe_7b_sft.json"))
    args = parser.parse_args()
    run_olmoe_benchmark(args)


if __name__ == "__main__":
    main()

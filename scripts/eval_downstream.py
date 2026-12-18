#!/usr/bin/env python3
"""Offline & HuggingFace Public Downstream Benchmark Harness for TriuneTransformer & Junkie v2.

Evaluates TriuneTransformer (`cortex`, `limbic`, `reflex`, `calm`, `calm_entropy_guard`) and
JunkieV2Transformer (`loops_2`, `loops_4`, `adaptive_calm`) with optional NVFP4 quantization
and 3-tier HashEngram + DeltaNet memory across standard public benchmarks
(ARC-Easy, ARC-Challenge, PIQA, HellaSwag, BoolQ, WinoGrande, MMLU, GSM8K, or synthetic_mc)
plus an optional EleutherAI lm-eval LM adapter.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from lucid_machines.data.dynamic_tokenizer import DynamicTokenizer
from lucid_machines.data.tokenizer import load_tokenizer
from lucid_machines.inference import (
    build_junkie_v2_from_checkpoint,
    is_junkie_v2_checkpoint,
    safe_torch_load,
)
from lucid_machines.kernels.dispatcher import set_turbo_mode
from lucid_machines.model.engram_memory import DeltaNetMemoryCartridge, HashEngramMemory
from lucid_machines.model.fp4 import convert_to_nvfp4
from lucid_machines.model.jev import CALMJEVCalibrationResult, ConformalCALMHaltingCalibrator
from lucid_machines.model.junkie_v2 import JunkieV2Transformer
from lucid_machines.model.memory_cpu import DeltaNetCartridgeBank
from lucid_machines.model.semantic_memory import retrieve_rag_context
from lucid_machines.runtime.capabilities import PrecisionCapabilities
from lucid_machines.trainer.jev_tree_search import JEVSurpriseTreeSearcher
from lucid_machines.trainer.tool_reasoning import ToolIntegratedReasoningEngine
from lucid_machines.trainer.verifier_search import select_verifier_guided_trace


def _load_task_examples(task: str, max_samples: int) -> list[dict[str, Any]]:
    """Load multiple-choice evaluation items for a named benchmark task."""
    t_key = task.strip().lower()
    if t_key == "synthetic_mc":
        rng = random.Random(2026)
        stems = [
            ("Water freezes at zero degrees Celsius and boils at", ["one hundred degrees Celsius.", "negative forty kilometers.", "twelve liters of nitrogen.", "eighteen pixels per inch."]),
            ("In linear algebra an orthogonal matrix satisfies", ["Q transpose times Q equals the identity.", "every eigenvalue is strictly zero.", "all rows sum to infinity.", "its rank equals negative one."]),
            ("Mixture of experts layers route tokens to", ["a sparse subset of feed-forward networks.", "the disk drive controller.", "only the bias vectors.", "a single scalar constant."]),
            ("Conformal prediction calibrates thresholds using", ["held-out calibration quantiles.", "unbounded random noise.", "deleted validation splits.", "zero gradient steps."]),
        ]
        items = []
        for idx in range(max_samples):
            ctx, choices = stems[idx % len(stems)]
            perm = list(range(len(choices)))
            rng.shuffle(perm)
            gold_new = perm.index(0)
            items.append({"context": ctx, "choices": [choices[p] for p in perm], "label": gold_new})
        return items

    from datasets import load_dataset

    def _load_hf_split(path: str, name: str | None = None, *, split: str = "validation"):
        """Prefer streaming HF loads to avoid multi-split XET downloads for capped evals."""
        try:
            if name is None:
                return load_dataset(path, split=split, streaming=True)
            return load_dataset(path, name, split=split, streaming=True)
        except Exception:
            if name is None:
                return load_dataset(path, split=split)
            return load_dataset(path, name, split=split)

    if t_key in ("arc_easy", "arc-easy"):
        ds = _load_hf_split("allenai/ai2_arc", "ARC-Easy", split="validation")
        out = []
        for row in ds:
            labels = list(row["choices"]["label"])
            texts = list(row["choices"]["text"])
            if row["answerKey"] not in labels or len(texts) < 2:
                continue
            out.append({"context": f"Question: {row['question']}\nAnswer:", "choices": texts, "label": labels.index(row["answerKey"])})
            if len(out) >= max_samples:
                break
        return out

    if t_key in ("arc_challenge", "arc-challenge"):
        ds = _load_hf_split("allenai/ai2_arc", "ARC-Challenge", split="validation")
        out = []
        for row in ds:
            labels = list(row["choices"]["label"])
            texts = list(row["choices"]["text"])
            if row["answerKey"] not in labels or len(texts) < 2:
                continue
            out.append({"context": f"Question: {row['question']}\nAnswer:", "choices": texts, "label": labels.index(row["answerKey"])})
            if len(out) >= max_samples:
                break
        return out

    if t_key == "piqa":
        try:
            ds = _load_hf_split("baber/piqa", split="validation")
        except Exception:
            ds = _load_hf_split("ybisk/piqa", split="validation")
        out = []
        for row in ds:
            lbl = int(row["label"])
            if lbl not in (0, 1):
                continue
            out.append({"context": f"Goal: {row['goal']}\nSolution:", "choices": [row["sol1"], row["sol2"]], "label": lbl})
            if len(out) >= max_samples:
                break
        return out

    if t_key == "hellaswag":
        ds = _load_hf_split("Rowan/hellaswag", split="validation")
        out = []
        for row in ds:
            if not str(row["label"]).isdigit():
                continue
            lbl = int(row["label"])
            endings = list(row["endings"])
            if not (0 <= lbl < len(endings)):
                continue
            out.append({"context": str(row["ctx"]), "choices": endings, "label": lbl})
            if len(out) >= max_samples:
                break
        return out

    if t_key == "boolq":
        ds = _load_hf_split("google/boolq", split="validation")
        out = []
        for row in ds:
            lbl = 0 if bool(row["answer"]) else 1
            out.append({"context": f"{row['passage']}\nQuestion: {row['question']}?\nAnswer:", "choices": ["Yes", "No"], "label": lbl})
            if len(out) >= max_samples:
                break
        return out

    if t_key == "winogrande":
        ds = _load_hf_split("allenai/winogrande", "winogrande_xl", split="validation")
        out = []
        for row in ds:
            sent = str(row["sentence"])
            opt1, opt2 = str(row["option1"]), str(row["option2"])
            ans = str(row["answer"]).strip()
            if ans not in ("1", "2"):
                continue
            if "_" in sent:
                prefix, suffix = sent.split("_", 1)
                ctx = prefix.rstrip()
                choices = [f"{opt1}{suffix}", f"{opt2}{suffix}"]
            else:
                ctx = sent
                choices = [opt1, opt2]
            out.append({"context": ctx, "choices": choices, "label": int(ans) - 1})
            if len(out) >= max_samples:
                break
        return out

    if t_key == "mmlu":
        try:
            ds = _load_hf_split("cais/mmlu", "all", split="validation")
        except Exception:
            ds = _load_hf_split("cais/mmlu", "all", split="test")
        out = []
        for row in ds:
            choices = [str(c) for c in row["choices"]]
            lbl = int(row["answer"])
            if len(choices) < 2 or not (0 <= lbl < len(choices)):
                continue
            out.append({"context": f"Question: {str(row['question']).strip()}\nAnswer:", "choices": choices, "label": lbl})
            if len(out) >= max_samples:
                break
        return out

    if t_key == "gsm8k":
        ds = _load_hf_split("openai/gsm8k", "main", split="test")
        out = []
        for row in ds:
            gold = _extract_numeric_answer(str(row["answer"]))
            if gold is None:
                continue
            out.append(
                {
                    "kind": "generative",
                    "context": f"Question: {str(row['question']).strip()}\nLet's solve step by step.\nAnswer:",
                    "gold_answer": gold,
                    "raw_answer": str(row["answer"]),
                }
            )
            if len(out) >= max_samples:
                break
        return out

    raise ValueError(f"Unsupported task: {task!r}")


_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def _normalize_number_str(raw: str) -> str:
    s = raw.strip().replace(",", "")
    if s.startswith("+"):
        s = s[1:]
    try:
        val = float(s)
        if math.isfinite(val) and abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return str(val)
    except ValueError:
        return s


def _extract_numeric_answer(text: str) -> Optional[str]:
    if "####" in text:
        tail = text.split("####")[-1]
        m = _NUM_RE.search(tail)
        if m:
            return _normalize_number_str(m.group(0))
    matches = _NUM_RE.findall(text)
    if matches:
        return _normalize_number_str(matches[-1])
    return None


def _encode_pair(
    tokenizer: Any,
    context: str,
    choice: str,
    max_seq_len: int,
    *,
    dynamic_tokenizer: Optional[Any] = None,
    vocab_limit: Optional[int] = None,
) -> tuple[list[int], int]:
    ctx_ids = list(tokenizer.encode(context).ids)
    cont_ids = list(tokenizer.encode(" " + choice.lstrip()).ids)
    if dynamic_tokenizer is not None:
        ctx_ids = dynamic_tokenizer.compress_tokens(ctx_ids, allow_new_merges=False)
        cont_ids = dynamic_tokenizer.compress_tokens(cont_ids, allow_new_merges=False)
    if vocab_limit is not None and int(vocab_limit) > 0:
        lim = int(vocab_limit)
        ctx_ids = [int(t) % lim for t in ctx_ids]
        cont_ids = [int(t) % lim for t in cont_ids]
    if not cont_ids:
        cont_ids = [0]
    if not ctx_ids:
        ctx_ids = [0]
    total = len(ctx_ids) + len(cont_ids)
    if total > max_seq_len:
        keep_ctx = max(1, max_seq_len - len(cont_ids))
        ctx_ids = ctx_ids[-keep_ctx:]
        if len(ctx_ids) + len(cont_ids) > max_seq_len:
            cont_ids = cont_ids[: max(1, max_seq_len - len(ctx_ids))]
    return ctx_ids + cont_ids, len(ctx_ids)


def _compute_choice_norm_score(ll: float, cont_text: str, task_name: str) -> float:
    """Length-normalize continuation log-likelihood using exact scored continuation UTF-8 bytes.

    BoolQ is intentionally unnormalized (matching EleutherAI lm-eval-harness) so 3-byte "Yes"
    does not receive a systematic 50% advantage over 2-byte "No" under negative log-likelihood.
    """
    if str(task_name).strip().lower() == "boolq":
        return float(ll)
    return float(ll) / float(max(1, len(cont_text.encode("utf-8"))))


def _encode_text_ids_generic(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        out = tokenizer.encode(text)
        if hasattr(out, "ids"):
            return [int(x) for x in out.ids]
        if isinstance(out, dict):
            return [int(x) for x in out.get("input_ids", [])]
        return [int(x) for x in out]
    return [int(b) for b in text.encode("utf-8", errors="ignore")]


@torch.no_grad()
def evaluate_heldout_bpb(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    *,
    max_seq_len: int = 512,
    num_loops: int = 2,
) -> dict[str, float]:
    """Compute tokenizer-independent Bits-Per-Byte (BPB) on unseen held-out texts."""
    was_training = model.training
    model.eval()
    vocab_lim = int(getattr(model, "vocab_size", 0) or 0)
    if vocab_lim <= 0 and hasattr(model, "config"):
        vocab_lim = int(getattr(model.config, "vocab_size", 0) or 0)
    total_nll_nats = 0.0
    total_tokens = 0
    total_bytes = 0
    num_docs = 0
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    try:
        for text in texts:
            clean = str(text)
            if not clean.strip():
                continue
            raw_ids = _encode_text_ids_generic(tokenizer, clean)
            ids = raw_ids[: max(4, int(max_seq_len))]
            if vocab_lim > 0 and any(not 0 <= t < vocab_lim for t in ids):
                raise ValueError(f"Evaluation tokenizer produced an ID outside model vocabulary ({vocab_lim})")
            if len(ids) < 2:
                continue
            # The first token is context, never a scored target, even for short documents.
            if hasattr(tokenizer, "decode"):
                scored_text = str(tokenizer.decode(ids[1:]))
            else:
                scored_text = clean
            doc_bytes = max(1, len(scored_text.encode("utf-8")))
            inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            with amp_ctx:
                if isinstance(model, JunkieV2Transformer):
                    out = model(
                        inp,
                        targets=tgt,
                        num_loops=int(num_loops),
                        return_dict=True,
                        update_stats=False,
                        compute_jev_loss=False,
                        use_chunked_ce=True,
                        ce_chunk_size=512,
                    )
                    mean_nll = float(out.lm_loss.detach().item())
                elif hasattr(model, "lm_head") and hasattr(model, "embed") and hasattr(model, "layers"):
                    hidden, _ = model(inp, return_hidden=True)
                    logits = model.lm_head(hidden).float()
                    mean_nll = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1)).item())
                else:
                    out = model(inp)
                    logits = out.logits if hasattr(out, "logits") else (out[0] if isinstance(out, tuple) else out)
                    mean_nll = float(
                        F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1)).item()
                    )
            if math.isfinite(mean_nll):
                n_tok = int(tgt.numel())
                total_nll_nats += mean_nll * n_tok
                total_tokens += n_tok
                total_bytes += doc_bytes
                num_docs += 1
    finally:
        model.train(was_training)
    mean_nll_all = total_nll_nats / max(1, total_tokens)
    bpb = total_nll_nats / (math.log(2.0) * max(1, total_bytes))
    ppl = math.exp(min(20.0, mean_nll_all)) if total_tokens > 0 else float("inf")
    return {
        "bpb": round(float(bpb), 6),
        "mean_nll": round(float(mean_nll_all), 6),
        "ppl": round(float(ppl), 4),
        "total_bytes": int(total_bytes),
        "total_tokens": int(total_tokens),
        "num_docs": int(num_docs),
    }


def _load_bpb_texts(path: Path, *, max_docs: int = 64) -> list[str]:
    texts: list[str] = []
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as fp:
            for line in fp:
                raw = line.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                txt = str(obj.get("text") or obj.get("content") or obj.get("prompt") or "").strip()
                if txt:
                    texts.append(txt)
                if len(texts) >= max(1, int(max_docs)):
                    break
    else:
        raw_all = path.read_text(encoding="utf-8")
        chunks = [c.strip() for c in raw_all.split("\n\n") if c.strip()]
        if not chunks and raw_all.strip():
            chunks = [raw_all.strip()]
        texts = chunks[: max(1, int(max_docs))]
    return texts


@torch.no_grad()
def collect_moe_health_stats(
    model: torch.nn.Module,
    sample_ids: torch.Tensor,
    *,
    num_loops: int = 2,
) -> dict[str, Any]:
    """Count actual top-k requests before capacity limits, not raw router rankings."""
    from lucid_machines.model.moe import MoE_FFN

    was_training = model.training
    model.eval()
    moe_layers: list[tuple[str, MoE_FFN]] = [
        (name, mod) for name, mod in model.named_modules() if isinstance(mod, MoE_FFN)
    ]
    if not moe_layers:
        model.train(was_training)
        return {
            "num_layers_moe": 0,
            "num_experts_total": 0,
            "active_experts": 0,
            "dead_experts": 0,
            "dead_expert_pct": 0.0,
            "mean_router_entropy": 0.0,
            "normalized_router_entropy": 0.0,
            "max_to_mean_load_ratio": 0.0,
        }

    layer_counts: dict[str, torch.Tensor] = {}
    layer_ent_sums: dict[str, float] = {}
    layer_tok_sums: dict[str, int] = {}
    observers = {}

    def _make_hook(layer_name: str, n_exp: int):
        def _hook(top_idx: torch.Tensor, gate_weights: torch.Tensor) -> None:
            probs = gate_weights.float().reshape(-1, n_exp)
            ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
            layer_ent_sums[layer_name] = layer_ent_sums.get(layer_name, 0.0) + float(ent.sum().item())
            layer_tok_sums[layer_name] = layer_tok_sums.get(layer_name, 0) + int(probs.size(0))
            cnt = torch.bincount(top_idx.reshape(-1).cpu(), minlength=int(n_exp)).to(torch.float64)
            if layer_name not in layer_counts:
                layer_counts[layer_name] = cnt
            else:
                layer_counts[layer_name] += cnt

        return _hook

    try:
        for name, mod in moe_layers:
            observers[mod] = getattr(mod, "_route_observer", None)
            mod._route_observer = _make_hook(name, int(mod.num_experts))
        dev = sample_ids.device
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else contextlib.nullcontext()
        with amp_ctx:
            for batch in sample_ids.split(2):
                if isinstance(model, JunkieV2Transformer):
                    model(batch, num_loops=int(num_loops), return_dict=True, update_stats=False)
                else:
                    model(batch)
    finally:
        for mod, previous in observers.items():
            if previous is None:
                del mod._route_observer
            else:
                mod._route_observer = previous
        model.train(was_training)

    total_experts = 0
    dead_experts = 0
    ent_vals: list[float] = []
    norm_ent_vals: list[float] = []
    max_ratios: list[float] = []
    per_layer: dict[str, dict[str, Any]] = {}
    for name, mod in moe_layers:
        n_exp = int(mod.num_experts)
        if name not in layer_counts:
            per_layer[name] = {"num_experts": n_exp, "routes": 0}
            continue
        total_experts += n_exp
        cnt = layer_counts[name]
        tot_routes = float(cnt.sum().item())
        load_frac = (cnt / max(1.0, tot_routes)) if tot_routes > 0 else cnt
        n_dead = int((cnt == 0).sum().item())
        dead_experts += n_dead
        mean_l = float(load_frac.mean().item()) if n_exp > 0 else 0.0
        max_ratio = float(load_frac.max().item()) / max(1e-9, mean_l) if mean_l > 0 else 0.0
        max_ratios.append(max_ratio)
        mean_ent = layer_ent_sums.get(name, 0.0) / max(1, layer_tok_sums.get(name, 0))
        norm_ent = mean_ent / math.log(max(2, n_exp))
        ent_vals.append(mean_ent)
        norm_ent_vals.append(norm_ent)
        per_layer[name] = {
            "num_experts": n_exp,
            "routes": int(tot_routes),
            "requested_counts": cnt.long().tolist(),
            "dead_experts": n_dead,
            "normalized_entropy": round(norm_ent, 4),
            "max_to_mean_load_ratio": round(max_ratio, 3),
        }

    return {
        "num_layers_moe": len(moe_layers),
        "observed_layers": len(layer_counts),
        "probe_tokens": sample_ids.numel(),
        "metric": "top_k_requests_before_capacity",
        "unobserved_experts": sum(int(m.num_experts) for n, m in moe_layers if n not in layer_counts),
        "num_experts_total": int(total_experts),
        "active_experts": int(total_experts - dead_experts),
        "dead_experts": int(dead_experts),
        "dead_expert_pct": round(100.0 * dead_experts / max(1, total_experts), 2),
        "mean_router_entropy": round(sum(ent_vals) / max(1, len(ent_vals)), 4),
        "normalized_router_entropy": round(sum(norm_ent_vals) / max(1, len(norm_ent_vals)), 4),
        "max_to_mean_load_ratio": round(max(max_ratios, default=0.0), 3),
        "per_layer": per_layer,
    }


def _forward_with_mode(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    mode: str,
    *,
    calm_tau: float,
    calm_entropy_beta: float,
    calm_calib_entropy: float,
    memory: Optional[HashEngramMemory] = None,
    memory_cartridge: Optional[DeltaNetMemoryCartridge] = None,
    cartridge_bank: Optional[DeltaNetCartridgeBank] = None,
    memory_alpha: float = 0.12,
    enable_calm_logit_fusion: bool = False,
    calm_fusion_max_lambda: float = 0.35,
    past_key_values: Optional[dict[str, Any]] = None,
    use_cache: bool = False,
    dynamic_tokenizer: Optional[Any] = None,
    compress_mode: str = "order_pool",
) -> tuple[torch.Tensor, dict[str, Any]]:
    n_tok = int(input_ids.numel())
    if isinstance(model, JunkieV2Transformer):
        mode_map = {
            "loops_2": (2, False, "jev"),
            "limbic": (2, False, "jev"),
            "loops_4": (4, False, "jev"),
            "cortex": (4, False, "jev"),
            "reflex": (1, False, "jev"),
            "adaptive_calm": (4, True, "hybrid"),
            "calm": (4, True, "hybrid"),
            "calm_entropy_guard": (4, True, "hybrid"),
        }
        if mode not in mode_map:
            raise ValueError(f"Unknown JunkieV2 eval mode: {mode!r}")
        num_loops, adapt, policy = mode_map[mode]
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if input_ids.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with amp_ctx:
            out = model(
                input_ids,
                num_loops=num_loops,
                adaptive_halt=adapt,
                exit_policy=policy,
                calm_entropy_beta=float(calm_entropy_beta),
                return_dict=True,
                update_stats=False,
                memory=memory,
                memory_cartridge=memory_cartridge,
                cartridge_bank=cartridge_bank,
                update_cartridge=False,
                memory_alpha=float(memory_alpha),
                enable_calm_logit_fusion=bool(enable_calm_logit_fusion),
                calm_fusion_max_lambda=float(calm_fusion_max_lambda),
                past_key_values=past_key_values,
                use_cache=use_cache,
                dynamic_tokenizer=dynamic_tokenizer,
                compress_mode=str(compress_mode),
            )
        used = int(getattr(out, "loops_used", num_loops) or num_loops)
        margins = getattr(out, "calm_margins", None) or []
        return out.logits, {
            "exit_counts": [0, n_tok, 0] if used <= 2 else [0, 0, n_tok],
            "effective_threshold": calm_tau,
            "reflex_entropy_mean": None,
            "loops_used": used,
            "mean_surprise": float(getattr(out, "mean_surprise", 0.0) or 0.0),
            "calm_margin": (float(margins[-1]) if margins else None),
            "past_key_values": getattr(out, "past_key_values", None),
        }

    if getattr(model, "_is_hf_causal_lm", False):
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if input_ids.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with amp_ctx:
            out = model(input_ids=input_ids)
        return out.logits, {
            "exit_counts": [0, 0, n_tok],
            "effective_threshold": calm_tau,
            "reflex_entropy_mean": None,
            "loops_used": 1,
        }

    stats: dict[str, Any] = {"exit_counts": [0, 0, 0], "effective_threshold": calm_tau, "reflex_entropy_mean": None}
    if mode == "cortex":
        out = model(input_ids, force_depth=2)
        logits = out[0] if isinstance(out, tuple) else out
        stats["exit_counts"] = [0, 0, n_tok]
    elif mode == "limbic":
        out = model(input_ids, force_depth=1)
        logits = out[0] if isinstance(out, tuple) else out
        stats["exit_counts"] = [0, n_tok, 0]
    elif mode == "reflex":
        out = model(input_ids, force_depth=0)
        logits = out[0] if isinstance(out, tuple) else out
        stats["exit_counts"] = [n_tok, 0, 0]
    elif mode in ("calm", "calm_entropy_guard"):
        beta = calm_entropy_beta if mode == "calm_entropy_guard" else 0.0
        out = model(
            input_ids,
            exit_policy="calm",
            confidence_threshold=calm_tau,
            calm_entropy_beta=beta,
            calm_calib_entropy=calm_calib_entropy,
        )
        logits = out[0] if isinstance(out, tuple) else out
        depths = getattr(model, "last_calm_exit_depths", None)
        if depths is not None:
            stats["exit_counts"] = [
                int((depths == 0).sum().item()),
                int((depths == 1).sum().item()),
                int((depths == 2).sum().item()),
            ]
        else:
            stats["exit_counts"] = [0, 0, n_tok]
        comp = getattr(model, "last_calm_compaction_stats", None) or {}
        if "effective_threshold" in comp:
            stats["effective_threshold"] = float(comp["effective_threshold"])
        if "reflex_entropy_mean" in comp:
            stats["reflex_entropy_mean"] = float(comp["reflex_entropy_mean"])
    else:
        raise ValueError(f"Unknown eval mode: {mode!r}")
    return logits, stats


def _pick_next_token(logits_row: torch.Tensor, base_vocab_limit: Optional[int]) -> int:
    next_logits = logits_row.float().clone()
    if base_vocab_limit is not None and 0 < int(base_vocab_limit) < next_logits.size(0):
        next_logits[int(base_vocab_limit) :] = float("-inf")
    return int(next_logits.argmax(dim=-1).item())


def _sample_next_token_with_logp(
    logits_row: torch.Tensor,
    base_vocab_limit: Optional[int],
    *,
    temperature: float = 0.0,
) -> tuple[int, float]:
    next_logits = logits_row.float().clone()
    if base_vocab_limit is not None and 0 < int(base_vocab_limit) < next_logits.size(0):
        next_logits[int(base_vocab_limit) :] = float("-inf")
    log_probs = F.log_softmax(next_logits, dim=-1)
    if float(temperature) <= 0.0:
        tok = int(log_probs.argmax(dim=-1).item())
    else:
        probs = F.softmax(next_logits / float(temperature), dim=-1)
        tok = int(torch.multinomial(probs, num_samples=1).item())
    return tok, float(log_probs[tok].item())


def _select_surprise_guided_answer(
    traces: list[dict[str, Any]],
    extractor: Any = None,
) -> str:
    """Pick the answer candidate maximizing surprise-adjusted confidence vote across traces."""
    if not traces:
        return ""
    extract_fn = extractor or _extract_numeric_answer
    votes: dict[str, float] = {}
    best_by_ans: dict[str, tuple[float, str]] = {}
    for tr in traces:
        txt = str(tr.get("text", ""))
        ans = extract_fn(txt)
        score = math.exp(max(-20.0, min(5.0, float(tr.get("mean_logp", -10.0)) - 0.5 * float(tr.get("mean_surprise", 0.0)))))
        if ans is not None:
            votes[ans] = votes.get(ans, 0.0) + score
            prev = best_by_ans.get(ans)
            if prev is None or score > prev[0]:
                best_by_ans[ans] = (score, txt)
    if votes:
        win_ans = max(votes.items(), key=lambda kv: kv[1])[0]
        return best_by_ans[win_ans][1]
    lowest_surp = min(traces, key=lambda tr: (float(tr.get("mean_surprise", 0.0)), -float(tr.get("mean_logp", -10.0))))
    return str(lowest_surp.get("text", ""))


@torch.no_grad()
def _generate_greedy_eval(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    mode: str,
    *,
    max_new_tokens: int,
    max_seq_len: int,
    device: torch.device,
    calm_tau: float,
    calm_entropy_beta: float,
    calm_calib_entropy: float,
    memory: Optional[HashEngramMemory] = None,
    memory_cartridge: Optional[DeltaNetMemoryCartridge] = None,
    memory_alpha: float = 0.12,
    base_vocab_limit: Optional[int] = None,
    dynamic_tokenizer: Optional[Any] = None,
    compress_mode: str = "order_pool",
) -> tuple[str, int]:
    ids = list(tokenizer.encode(prompt).ids)
    if dynamic_tokenizer is not None:
        ids = dynamic_tokenizer.compress_tokens(ids, allow_new_merges=False)
    if base_vocab_limit is not None and int(base_vocab_limit) > 0:
        ids = [int(t) % int(base_vocab_limit) for t in ids]
    if not ids:
        ids = [1]
    keep = max(8, int(max_seq_len) - int(max_new_tokens))
    ids = ids[-keep:]
    seq = torch.tensor([ids], dtype=torch.long, device=device)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    gen_ids: list[int] = []
    loops_acc = 0
    n_steps = max(1, int(max_new_tokens))

    if getattr(model, "_is_hf_causal_lm", False) and hasattr(model, "generate"):
        pad_id = eos_id if eos_id is not None else 0
        attn = torch.ones_like(seq, dtype=torch.long)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if seq.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with amp_ctx:
            out = model.generate(
                input_ids=seq,
                attention_mask=attn,
                max_new_tokens=n_steps,
                do_sample=False,
                pad_token_id=pad_id,
                use_cache=True,
            )
        new_toks = out[0, seq.size(1) :].tolist()
        return tokenizer.decode(new_toks).strip(), len(new_toks)

    if isinstance(model, JunkieV2Transformer):
        logits, st = _forward_with_mode(
            model,
            seq,
            mode,
            calm_tau=calm_tau,
            calm_entropy_beta=calm_entropy_beta,
            calm_calib_entropy=calm_calib_entropy,
            memory=memory,
            memory_cartridge=memory_cartridge,
            memory_alpha=memory_alpha,
            past_key_values=None,
            use_cache=True,
            dynamic_tokenizer=dynamic_tokenizer,
            compress_mode=compress_mode,
        )
        cache = st.get("past_key_values")
        loops_acc += int(st.get("loops_used", 0))
        next_tok = _pick_next_token(logits[0, -1], base_vocab_limit)
        gen_ids.append(next_tok)
        if next_tok != 3 and not (eos_id is not None and next_tok == int(eos_id)):
            for _ in range(n_steps - 1):
                step_inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                logits, st = _forward_with_mode(
                    model,
                    step_inp,
                    mode,
                    calm_tau=calm_tau,
                    calm_entropy_beta=calm_entropy_beta,
                    calm_calib_entropy=calm_calib_entropy,
                    memory=memory,
                    memory_cartridge=memory_cartridge,
                    memory_alpha=memory_alpha,
                    past_key_values=cache,
                    use_cache=True,
                    dynamic_tokenizer=dynamic_tokenizer,
                    compress_mode=compress_mode,
                )
                cache = st.get("past_key_values")
                loops_acc += int(st.get("loops_used", 0))
                next_tok = _pick_next_token(logits[0, -1], base_vocab_limit)
                gen_ids.append(next_tok)
                if next_tok == 3 or (eos_id is not None and next_tok == int(eos_id)):
                    break
        dec_ids = dynamic_tokenizer.decompress_tokens(gen_ids) if dynamic_tokenizer is not None else gen_ids
        return tokenizer.decode(dec_ids).strip(), loops_acc

    for _ in range(n_steps):
        logits, st = _forward_with_mode(
            model,
            seq,
            mode,
            calm_tau=calm_tau,
            calm_entropy_beta=calm_entropy_beta,
            calm_calib_entropy=calm_calib_entropy,
            memory=memory,
            memory_cartridge=memory_cartridge,
            memory_alpha=memory_alpha,
        )
        loops_acc += int(st.get("loops_used", 0))
        next_tok = _pick_next_token(logits[0, -1], base_vocab_limit)
        gen_ids.append(next_tok)
        seq = torch.cat([seq, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=1)
        if next_tok == 3 or (eos_id is not None and next_tok == int(eos_id)):
            break
    return tokenizer.decode(gen_ids).strip(), loops_acc


@torch.no_grad()
def _generate_greedy_eval_batch(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    mode: str,
    *,
    batch_size: int = 8,
    max_new_tokens: int,
    max_seq_len: int,
    device: torch.device,
    calm_tau: float,
    calm_entropy_beta: float,
    calm_calib_entropy: float,
    memory: Optional[HashEngramMemory] = None,
    memory_cartridge: Optional[DeltaNetMemoryCartridge] = None,
    memory_alpha: float = 0.12,
    base_vocab_limit: Optional[int] = None,
    dynamic_tokenizer: Optional[Any] = None,
    compress_mode: str = "order_pool",
) -> list[tuple[str, int]]:
    """Length-sorted exact causal batched greedy generation (with incremental GLA caching for Junkie v2)."""
    if not prompts:
        return []
    if int(batch_size) <= 1 or len(prompts) <= 1:
        return [
            _generate_greedy_eval(
                model,
                tokenizer,
                p,
                mode,
                max_new_tokens=max_new_tokens,
                max_seq_len=max_seq_len,
                device=device,
                calm_tau=calm_tau,
                calm_entropy_beta=calm_entropy_beta,
                calm_calib_entropy=calm_calib_entropy,
                memory=memory,
                memory_cartridge=memory_cartridge,
                memory_alpha=memory_alpha,
                base_vocab_limit=base_vocab_limit,
                dynamic_tokenizer=dynamic_tokenizer,
                compress_mode=compress_mode,
            )
            for p in prompts
        ]

    keep = max(8, int(max_seq_len) - int(max_new_tokens))
    encoded: list[list[int]] = []
    for p in prompts:
        ids = list(tokenizer.encode(p).ids)
        if dynamic_tokenizer is not None:
            ids = dynamic_tokenizer.compress_tokens(ids, allow_new_merges=False)
        if base_vocab_limit is not None and int(base_vocab_limit) > 0:
            ids = [int(t) % int(base_vocab_limit) for t in ids]
        encoded.append((ids or [1])[-keep:])

    eos_id = getattr(tokenizer, "eos_token_id", None)
    order = sorted(range(len(prompts)), key=lambda idx: len(encoded[idx]))
    results: list[tuple[str, int]] = [("", 0)] * len(prompts)
    bs = max(1, int(batch_size))
    n_steps = max(1, int(max_new_tokens))

    if getattr(model, "_is_hf_causal_lm", False) and hasattr(model, "generate"):
        pad_id = eos_id if eos_id is not None else 0
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )
        for start in range(0, len(order), bs):
            grp_idx = order[start : start + bs]
            grp_len = len(grp_idx)
            max_p = max(len(encoded[i]) for i in grp_idx)
            inp_t = torch.full((grp_len, max_p), int(pad_id), dtype=torch.long, device=device)
            attn_t = torch.zeros((grp_len, max_p), dtype=torch.long, device=device)
            for r, orig_i in enumerate(grp_idx):
                tok_ids = encoded[orig_i]
                pad_left = max_p - len(tok_ids)
                inp_t[r, pad_left:] = torch.tensor(tok_ids, dtype=torch.long, device=device)
                attn_t[r, pad_left:] = 1
            with amp_ctx:
                out = model.generate(
                    input_ids=inp_t,
                    attention_mask=attn_t,
                    max_new_tokens=n_steps,
                    do_sample=False,
                    pad_token_id=int(pad_id),
                    use_cache=True,
                )
            for r, orig_i in enumerate(grp_idx):
                new_toks = out[r, max_p:].tolist()
                results[orig_i] = (tokenizer.decode(new_toks).strip(), len(new_toks))
        return results

    if isinstance(model, JunkieV2Transformer):
        for start in range(0, len(order), bs):
            grp_idx = order[start : start + bs]
            grp_len = len(grp_idx)
            prompt_lens = [len(encoded[i]) for i in grp_idx]
            min_p = min(prompt_lens)
            done = [False] * grp_len
            gen_ids: list[list[int]] = [[] for _ in range(grp_len)]
            loops_acc = [0] * grp_len

            prefill = torch.tensor([encoded[i][:min_p] for i in grp_idx], dtype=torch.long, device=device)
            logits, st = _forward_with_mode(
                model,
                prefill,
                mode,
                calm_tau=calm_tau,
                calm_entropy_beta=calm_entropy_beta,
                calm_calib_entropy=calm_calib_entropy,
                memory=memory,
                memory_cartridge=memory_cartridge,
                memory_alpha=memory_alpha,
                past_key_values=None,
                use_cache=True,
                dynamic_tokenizer=dynamic_tokenizer,
                compress_mode=compress_mode,
            )
            cache = st.get("past_key_values")
            used_l = int(st.get("loops_used", 0))
            for r in range(grp_len):
                if prompt_lens[r] == min_p:
                    next_tok = _pick_next_token(logits[r, -1], base_vocab_limit)
                    gen_ids[r].append(next_tok)
                    loops_acc[r] += used_l
                    if (
                        next_tok == 3
                        or (eos_id is not None and next_tok == int(eos_id))
                        or len(gen_ids[r]) >= n_steps
                    ):
                        done[r] = True

            pos = min_p
            while not all(done):
                step_col = [
                    encoded[grp_idx[r]][pos]
                    if pos < prompt_lens[r]
                    else (gen_ids[r][-1] if gen_ids[r] else 0)
                    for r in range(grp_len)
                ]
                step_toks = torch.tensor(step_col, dtype=torch.long, device=device).unsqueeze(1)
                logits, st = _forward_with_mode(
                    model,
                    step_toks,
                    mode,
                    calm_tau=calm_tau,
                    calm_entropy_beta=calm_entropy_beta,
                    calm_calib_entropy=calm_calib_entropy,
                    memory=memory,
                    memory_cartridge=memory_cartridge,
                    memory_alpha=memory_alpha,
                    past_key_values=cache,
                    use_cache=True,
                    dynamic_tokenizer=dynamic_tokenizer,
                    compress_mode=compress_mode,
                )
                cache = st.get("past_key_values")
                used_l = int(st.get("loops_used", 0))
                for r in range(grp_len):
                    if not done[r] and (pos + 1) >= prompt_lens[r]:
                        next_tok = _pick_next_token(logits[r, -1], base_vocab_limit)
                        gen_ids[r].append(next_tok)
                        loops_acc[r] += used_l
                        if (
                            next_tok == 3
                            or (eos_id is not None and next_tok == int(eos_id))
                            or len(gen_ids[r]) >= n_steps
                        ):
                            done[r] = True
                pos += 1

            for r, orig_i in enumerate(grp_idx):
                dec_ids = dynamic_tokenizer.decompress_tokens(gen_ids[r]) if dynamic_tokenizer is not None else gen_ids[r]
                results[orig_i] = (tokenizer.decode(dec_ids).strip(), loops_acc[r])

        return results

    for start in range(0, len(order), bs):
        grp_idx = order[start : start + bs]
        grp_len = len(grp_idx)
        prompt_lens = [len(encoded[i]) for i in grp_idx]
        max_p = max(prompt_lens)
        seq = torch.zeros((grp_len, max_p + n_steps), dtype=torch.long, device=device)
        for row_i, orig_i in enumerate(grp_idx):
            ids = encoded[orig_i]
            seq[row_i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

        cur_pos = list(prompt_lens)
        done = [False] * grp_len
        gen_ids = [[] for _ in range(grp_len)]
        loops_acc = [0] * grp_len

        for _step in range(n_steps):
            active_rows = [r for r in range(grp_len) if not done[r]]
            if not active_rows:
                break
            active_max = max(cur_pos[r] for r in active_rows)
            logits, st = _forward_with_mode(
                model,
                seq[:, :active_max],
                mode,
                calm_tau=calm_tau,
                calm_entropy_beta=calm_entropy_beta,
                calm_calib_entropy=calm_calib_entropy,
                memory=memory,
                memory_cartridge=memory_cartridge,
                memory_alpha=memory_alpha,
            )
            used_l = int(st.get("loops_used", 0))
            for r in active_rows:
                next_tok = _pick_next_token(logits[r, cur_pos[r] - 1], base_vocab_limit)
                gen_ids[r].append(next_tok)
                seq[r, cur_pos[r]] = next_tok
                cur_pos[r] += 1
                loops_acc[r] += used_l
                if next_tok == 3 or (eos_id is not None and next_tok == int(eos_id)):
                    done[r] = True

        for r, orig_i in enumerate(grp_idx):
            results[orig_i] = (tokenizer.decode(gen_ids[r]).strip(), loops_acc[r])

    return results


@torch.no_grad()
def _generate_surprise_guided_eval(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    mode: str,
    *,
    num_samples: int = 4,
    temperature: float = 0.4,
    verifier_guided: bool = False,
    batch_size: int = 8,
    max_new_tokens: int,
    max_seq_len: int,
    device: torch.device,
    calm_tau: float,
    calm_entropy_beta: float,
    calm_calib_entropy: float,
    memory: Optional[HashEngramMemory] = None,
    memory_cartridge: Optional[DeltaNetMemoryCartridge] = None,
    cartridge_bank: Optional[DeltaNetCartridgeBank] = None,
    memory_alpha: float = 0.12,
    enable_calm_logit_fusion: bool = False,
    calm_fusion_max_lambda: float = 0.35,
    base_vocab_limit: Optional[int] = None,
    dynamic_tokenizer: Optional[Any] = None,
    compress_mode: str = "order_pool",
) -> list[tuple[str, int]]:
    """Generate K candidate traces per prompt (1 greedy + K-1 sampled) and vote via JEV surprise + log-prob."""
    k_samp = max(1, int(num_samples))
    if k_samp <= 1 or not isinstance(model, JunkieV2Transformer):
        return _generate_greedy_eval_batch(
            model,
            tokenizer,
            prompts,
            mode,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            max_seq_len=max_seq_len,
            device=device,
            calm_tau=calm_tau,
            calm_entropy_beta=calm_entropy_beta,
            calm_calib_entropy=calm_calib_entropy,
            memory=memory,
            memory_cartridge=memory_cartridge,
            memory_alpha=memory_alpha,
            base_vocab_limit=base_vocab_limit,
            dynamic_tokenizer=dynamic_tokenizer,
            compress_mode=compress_mode,
        )

    keep = max(8, int(max_seq_len) - int(max_new_tokens))
    eos_id = getattr(tokenizer, "eos_token_id", None)
    n_steps = max(1, int(max_new_tokens))
    out_results: list[tuple[str, int]] = []

    for p in prompts:
        ids = list(tokenizer.encode(p).ids)
        if dynamic_tokenizer is not None:
            ids = dynamic_tokenizer.compress_tokens(ids, allow_new_merges=False)
        if base_vocab_limit is not None and int(base_vocab_limit) > 0:
            ids = [int(t) % int(base_vocab_limit) for t in ids]
        ids = (ids or [1])[-keep:]

        prefill = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0).expand(k_samp, -1).contiguous()
        logits, st = _forward_with_mode(
            model,
            prefill,
            mode,
            calm_tau=calm_tau,
            calm_entropy_beta=calm_entropy_beta,
            calm_calib_entropy=calm_calib_entropy,
            memory=memory,
            memory_cartridge=memory_cartridge,
            cartridge_bank=cartridge_bank,
            memory_alpha=memory_alpha,
            enable_calm_logit_fusion=enable_calm_logit_fusion,
            calm_fusion_max_lambda=calm_fusion_max_lambda,
            past_key_values=None,
            use_cache=True,
            dynamic_tokenizer=dynamic_tokenizer,
            compress_mode=compress_mode,
        )
        cache = st.get("past_key_values")
        gen_ids: list[list[int]] = [[] for _ in range(k_samp)]
        logp_sums = [0.0] * k_samp
        surp_sums = [float(st.get("mean_surprise", 0.0) or 0.0)] * k_samp
        surp_counts = [1] * k_samp
        loops_acc = [int(st.get("loops_used", 0))] * k_samp
        done = [False] * k_samp

        for r in range(k_samp):
            temp_r = 0.0 if r == 0 else float(temperature)
            tok, lp = _sample_next_token_with_logp(logits[r, -1], base_vocab_limit, temperature=temp_r)
            gen_ids[r].append(tok)
            logp_sums[r] += lp
            if tok == 3 or (eos_id is not None and tok == int(eos_id)) or len(gen_ids[r]) >= n_steps:
                done[r] = True

        while not all(done):
            last_col = [gen_ids[r][-1] for r in range(k_samp)]
            step_inp = torch.tensor(last_col, dtype=torch.long, device=device).unsqueeze(1)
            logits, st = _forward_with_mode(
                model,
                step_inp,
                mode,
                calm_tau=calm_tau,
                calm_entropy_beta=calm_entropy_beta,
                calm_calib_entropy=calm_calib_entropy,
                memory=memory,
                memory_cartridge=memory_cartridge,
                cartridge_bank=cartridge_bank,
                memory_alpha=memory_alpha,
                enable_calm_logit_fusion=enable_calm_logit_fusion,
                calm_fusion_max_lambda=calm_fusion_max_lambda,
                past_key_values=cache,
                use_cache=True,
                dynamic_tokenizer=dynamic_tokenizer,
                compress_mode=compress_mode,
            )
            cache = st.get("past_key_values")
            step_loops = int(st.get("loops_used", 0))
            step_surp = float(st.get("mean_surprise", 0.0) or 0.0)
            for r in range(k_samp):
                if done[r]:
                    continue
                temp_r = 0.0 if r == 0 else float(temperature)
                tok, lp = _sample_next_token_with_logp(logits[r, -1], base_vocab_limit, temperature=temp_r)
                gen_ids[r].append(tok)
                logp_sums[r] += lp
                surp_sums[r] += step_surp
                surp_counts[r] += 1
                loops_acc[r] += step_loops
                if tok == 3 or (eos_id is not None and tok == int(eos_id)) or len(gen_ids[r]) >= n_steps:
                    done[r] = True

        traces: list[dict[str, Any]] = []
        for r in range(k_samp):
            dec_ids = dynamic_tokenizer.decompress_tokens(gen_ids[r]) if dynamic_tokenizer is not None else gen_ids[r]
            txt = tokenizer.decode(dec_ids).strip()
            traces.append(
                {
                    "text": txt,
                    "mean_logp": logp_sums[r] / max(1, len(gen_ids[r])),
                    "mean_surprise": surp_sums[r] / max(1, surp_counts[r]),
                }
            )
        chosen_txt = (
            select_verifier_guided_trace(traces, extractor=_extract_numeric_answer)
            if verifier_guided
            else _select_surprise_guided_answer(traces)
        )
        chosen_loops = next((loops_acc[i] for i, tr in enumerate(traces) if tr["text"] == chosen_txt), loops_acc[0])
        out_results.append((chosen_txt, chosen_loops))
    return out_results


def _atomic_report(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _resume_key(args: argparse.Namespace, device: torch.device) -> str:
    config = dict(vars(args), device=str(device))
    for name in ("checkpoint", "tokenizer", "memory_dir", "cartridge_bank", "calm_calib_json"):
        value = config.get(name)
        if value and Path(value).exists():
            path = Path(value).resolve()
            stat = path.stat()
            config[name] = [str(path), stat.st_size, stat.st_mtime_ns]
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


@torch.no_grad()
def evaluate_model_on_tasks(
    model: torch.nn.Module,
    tokenizer: Any,
    tasks: list[str],
    *,
    modes: list[str],
    max_samples: int = 100,
    calm_tau: float = 0.20,
    calm_entropy_beta: float = 0.25,
    calm_calib_entropy: float = 3.5,
    max_seq_len: int = 512,
    device: torch.device | None = None,
    memory: Optional[HashEngramMemory] = None,
    memory_cartridge: Optional[DeltaNetMemoryCartridge] = None,
    cartridge_bank: Optional[DeltaNetCartridgeBank] = None,
    memory_alpha: float = 0.12,
    enable_calm_logit_fusion: bool = False,
    calm_fusion_max_lambda: float = 0.35,
    gsm8k_max_new_tokens: int = 96,
    gsm8k_samples: int = 1,
    gsm8k_temperature: float = 0.4,
    verifier_guided_gsm8k: bool = False,
    use_tir: bool = False,
    jev_tree_search: bool = False,
    tree_beam_width: int = 4,
    tree_branch_factor: int = 2,
    tree_max_steps: int = 6,
    eval_batch_size: int = 0,
    dynamic_tokenizer: Optional[Any] = None,
    compress_mode: str = "order_pool",
    use_nvme_rag: bool = False,
    progress_path: Path | None = None,
    resume_key: str | None = None,
) -> dict[str, Any]:
    """Run multiple-choice & generative evaluation and exit-compute accounting across modes."""
    dev = device or next(model.parameters()).device
    model.eval()
    num_layers = int(getattr(model, "num_layers", 8))
    exit_layers = [
        int(getattr(model, "reflex_exit_layer", max(0, num_layers // 4))) + 1,
        int(getattr(model, "limbic_exit_layer", max(1, (num_layers * 5) // 8))) + 1,
        num_layers,
    ]
    raw_tok_sz = int(tokenizer.get_vocab_size()) if hasattr(tokenizer, "get_vocab_size") else None
    if dynamic_tokenizer is not None:
        m_vocab = int(getattr(model, "vocab_size", dynamic_tokenizer.vocab_size))
        base_vocab_sz: Optional[int] = min(m_vocab, int(dynamic_tokenizer.vocab_size))
    else:
        base_vocab_sz = raw_tok_sz

    task_datasets = {t: _load_task_examples(t, max_samples=max_samples) for t in tasks}
    if bool(use_nvme_rag) and memory is not None and getattr(memory, "semantic_index", None) is not None:
        rag_hits = 0
        for t_items in task_datasets.values():
            for it in t_items:
                raw_ctx = str(it.get("context") or "")
                rag_blk = retrieve_rag_context(
                    model,
                    tokenizer,
                    memory,
                    raw_ctx,
                    top_k=2,
                    min_similarity=0.34,
                    max_chars=360,
                )
                if rag_blk:
                    it["context"] = f"{rag_blk}\n\n{raw_ctx}"
                    rag_hits += 1
        print(f"[Eval RAG] Enriched {rag_hits} evaluation prompts with NVMe semantic snippets", flush=True)
    results: dict[str, Any] = {
        "tasks": tasks,
        "modes": {},
        "calm_tau": calm_tau,
        "calm_entropy_beta": calm_entropy_beta,
        "calm_calib_entropy": calm_calib_entropy,
        "memory_enabled": bool(memory is not None or memory_cartridge is not None),
        "nvme_rag_enabled": bool(use_nvme_rag),
    }

    saved = {}
    if progress_path is not None:
        if not resume_key:
            raise ValueError("Resuming requires a checkpoint and configuration identity.")
        examples = hashlib.sha256(json.dumps(task_datasets, sort_keys=True, default=str).encode()).hexdigest()
        identity = [1, resume_key, modes, tasks, examples]
        if progress_path.exists():
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            if progress["identity"] != identity:
                raise ValueError(f"Incompatible evaluation progress at {progress_path}; choose a new output path.")
            saved = progress["modes"]

    for mode in modes:
        if hasattr(model, "reset_calm_entropy"):
            model.reset_calm_entropy()
        mode_tasks: dict[str, Any] = {}
        t0 = time.perf_counter()
        total_acc_num = 0
        total_norm_num = 0
        total_items = 0
        mode_exit_counts = [0, 0, 0]
        eff_taus: list[float] = []
        entropies: list[float] = []
        loops_vals: list[float] = []
        elapsed_before = 0.0
        if mode in saved:
            state = saved[mode]
            mode_tasks = state["tasks"]
            total_acc_num, total_norm_num, total_items = state["totals"]
            mode_exit_counts = state["exits"]
            eff_taus, entropies, loops_vals = state["metrics"]
            elapsed_before = state["elapsed"]
            if hasattr(model, "_calm_rolling_entropy"):
                model._calm_rolling_entropy = state["entropy"]
            if hasattr(getattr(model, "halting_gate", None), "_rolling_entropy"):
                model.halting_gate._rolling_entropy = state["jev_entropy"]
            print(f"[Eval {mode}] Restored {len(mode_tasks)} completed tasks", flush=True)

        for task_name, items in task_datasets.items():
            if task_name in mode_tasks:
                continue
            correct = 0
            correct_norm = 0
            boolq_tp = 0
            boolq_tn = 0
            boolq_fp = 0
            boolq_fn = 0
            is_boolq = task_name.strip().lower() == "boolq"
            is_generative = bool(items and items[0].get("kind") == "generative")
            if is_generative:
                eff_gen_bs = int(eval_batch_size) if int(eval_batch_size) > 0 else (8 if dev.type == "cuda" else 1)
                if (use_tir or jev_tree_search) and isinstance(model, JunkieV2Transformer):
                    tir_engine = ToolIntegratedReasoningEngine(
                        model,
                        tokenizer,
                        device=dev,
                        memory=memory,
                        cartridge=memory_cartridge,
                        cartridge_bank=cartridge_bank,
                        memory_alpha=memory_alpha,
                        enable_calm_logit_fusion=enable_calm_logit_fusion,
                        calm_fusion_max_lambda=calm_fusion_max_lambda,
                    )
                    gen_out = []
                    if jev_tree_search:
                        searcher = JEVSurpriseTreeSearcher(
                            tir_engine,
                            beam_width=int(tree_beam_width),
                            branch_factor=int(tree_branch_factor),
                            max_steps=int(tree_max_steps),
                            step_tokens=max(16, int(gsm8k_max_new_tokens) // max(1, int(tree_max_steps))),
                            temperature=float(gsm8k_temperature) if float(gsm8k_temperature) > 0.0 else 0.6,
                            base_loops=2,
                            deep_loops=4,
                        )
                        for it in items:
                            s_res = searcher.search(str(it["context"]))
                            l_sum = 2 * int(s_res["base_loop_steps"]) + 4 * int(s_res["deep_loop_steps"])
                            gen_out.append((str(s_res["best_text"]), l_sum))
                    else:
                        n_samp = max(1, int(gsm8k_samples))
                        loops_n = 4 if ("4" in mode or "cortex" in mode) else 2
                        use_calm_m = "calm" in mode
                        for it in items:
                            traces_tir: list[dict[str, Any]] = []
                            for r_idx in range(n_samp):
                                t_r = 0.0 if r_idx == 0 else float(gsm8k_temperature)
                                tr_res = tir_engine.generate(
                                    str(it["context"]),
                                    max_new_tokens=gsm8k_max_new_tokens,
                                    num_loops=loops_n,
                                    temperature=t_r,
                                    adaptive_calm=use_calm_m,
                                )
                                traces_tir.append(
                                    {
                                        "text": tr_res["generated_text"],
                                        "mean_logp": tr_res["mean_logp"],
                                        "mean_surprise": tr_res["mean_surprise"],
                                        "tool_successes": tr_res["tool_successes"],
                                        "tool_failures": tr_res["tool_failures"],
                                    }
                                )
                            chosen_txt = (
                                traces_tir[0]["text"]
                                if len(traces_tir) == 1
                                else select_verifier_guided_trace(traces_tir, extractor=_extract_numeric_answer)
                            )
                            gen_out.append((str(chosen_txt), loops_n * gsm8k_max_new_tokens))
                elif int(gsm8k_samples) > 1:
                    gen_out = _generate_surprise_guided_eval(
                        model,
                        tokenizer,
                        [str(it["context"]) for it in items],
                        mode,
                        num_samples=int(gsm8k_samples),
                        temperature=float(gsm8k_temperature),
                        verifier_guided=bool(verifier_guided_gsm8k),
                        batch_size=eff_gen_bs,
                        max_new_tokens=gsm8k_max_new_tokens,
                        max_seq_len=max_seq_len,
                        device=dev,
                        calm_tau=calm_tau,
                        calm_entropy_beta=calm_entropy_beta,
                        calm_calib_entropy=calm_calib_entropy,
                        memory=memory,
                        memory_cartridge=memory_cartridge,
                        cartridge_bank=cartridge_bank,
                        memory_alpha=memory_alpha,
                        enable_calm_logit_fusion=enable_calm_logit_fusion,
                        calm_fusion_max_lambda=calm_fusion_max_lambda,
                        base_vocab_limit=base_vocab_sz,
                        dynamic_tokenizer=dynamic_tokenizer,
                        compress_mode=compress_mode,
                    )
                else:
                    gen_out = _generate_greedy_eval_batch(
                        model,
                        tokenizer,
                        [str(it["context"]) for it in items],
                        mode,
                        batch_size=eff_gen_bs,
                        max_new_tokens=gsm8k_max_new_tokens,
                        max_seq_len=max_seq_len,
                        device=dev,
                        calm_tau=calm_tau,
                        calm_entropy_beta=calm_entropy_beta,
                        calm_calib_entropy=calm_calib_entropy,
                        memory=memory,
                        memory_cartridge=memory_cartridge,
                        memory_alpha=memory_alpha,
                        base_vocab_limit=base_vocab_sz,
                        dynamic_tokenizer=dynamic_tokenizer,
                        compress_mode=compress_mode,
                    )
                for item, (pred_txt, loops_sum) in zip(items, gen_out):
                    if loops_sum > 0:
                        loops_vals.append(float(loops_sum) / max(1, gsm8k_max_new_tokens))
                    pred_num = _extract_numeric_answer(pred_txt)
                    if pred_num is not None and pred_num == str(item["gold_answer"]):
                        correct += 1
                        correct_norm += 1
            else:
                is_fixed_depth_mode = mode in ("loops_2", "limbic", "loops_4", "cortex", "reflex")
                can_batch_mc = (
                    is_fixed_depth_mode
                    and dynamic_tokenizer is None
                    and cartridge_bank is None
                )
                mc_bs = (
                    int(eval_batch_size)
                    if int(eval_batch_size) > 0
                    else (16 if (dev.type == "cuda" and can_batch_mc) else 1)
                )
                if not can_batch_mc:
                    mc_bs = 1

                # Prepare all (item_idx, choice_idx, ids, ctx_len, cont_text) candidates
                cand_records: list[tuple[int, int, list[int], int, str]] = []
                item_raw_scores: list[list[float]] = [[0.0] * len(it["choices"]) for it in items]
                item_norm_scores: list[list[float]] = [[0.0] * len(it["choices"]) for it in items]
                for item_i, item in enumerate(items):
                    for choice_j, choice in enumerate(item["choices"]):
                        cont_text = " " + choice.lstrip()
                        ids, ctx_len = _encode_pair(
                            tokenizer,
                            item["context"],
                            choice,
                            max_seq_len=max_seq_len,
                            dynamic_tokenizer=dynamic_tokenizer,
                            vocab_limit=base_vocab_sz,
                        )
                        cand_records.append((item_i, choice_j, ids, ctx_len, cont_text))

                # Sort by sequence length when batching to minimize right-padding overhead
                if mc_bs > 1:
                    cand_records.sort(key=lambda rec: len(rec[2]))

                for b0 in range(0, len(cand_records), mc_bs):
                    chunk = cand_records[b0 : b0 + mc_bs]
                    max_l = max(len(rec[2]) for rec in chunk)
                    inp = torch.zeros((len(chunk), max_l), dtype=torch.long, device=dev)
                    valid_tok_sum = 0
                    for row_r, (_, _, ids, _, _) in enumerate(chunk):
                        inp[row_r, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                        valid_tok_sum += len(ids)

                    logits, st = _forward_with_mode(
                        model,
                        inp,
                        mode,
                        calm_tau=calm_tau,
                        calm_entropy_beta=calm_entropy_beta,
                        calm_calib_entropy=calm_calib_entropy,
                        memory=memory,
                        memory_cartridge=memory_cartridge,
                        cartridge_bank=cartridge_bank,
                        memory_alpha=memory_alpha,
                        enable_calm_logit_fusion=enable_calm_logit_fusion,
                        calm_fusion_max_lambda=calm_fusion_max_lambda,
                        dynamic_tokenizer=dynamic_tokenizer,
                        compress_mode=compress_mode,
                    )
                    for row_r, (item_i, choice_j, ids, ctx_len, cont_text) in enumerate(chunk):
                        seq_l = len(ids)
                        shift_logits = logits[row_r, ctx_len - 1 : seq_l - 1, :].float()
                        shift_targets = inp[row_r, ctx_len:seq_l]
                        log_probs = F.log_softmax(shift_logits, dim=-1)
                        tok_lp = log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)
                        ll = float(tok_lp.sum().item())
                        item_raw_scores[item_i][choice_j] = ll
                        item_norm_scores[item_i][choice_j] = _compute_choice_norm_score(ll, cont_text, task_name)

                    # Account exit tokens only over unpadded real tokens
                    pad_ratio = float(valid_tok_sum) / float(max(1, inp.numel()))
                    for k in range(3):
                        mode_exit_counts[k] += int(round(st["exit_counts"][k] * pad_ratio))
                    if st.get("loops_used"):
                        loops_vals.extend([float(st["loops_used"])] * len(chunk))
                    if st["effective_threshold"] is not None:
                        eff_taus.append(float(st["effective_threshold"]))
                    if st["reflex_entropy_mean"] is not None:
                        entropies.append(float(st["reflex_entropy_mean"]))

                for item_i, item in enumerate(items):
                    raw_scores = item_raw_scores[item_i]
                    norm_scores = item_norm_scores[item_i]
                    pred_raw = max(range(len(raw_scores)), key=lambda idx: raw_scores[idx])
                    pred_norm = max(range(len(norm_scores)), key=lambda idx: norm_scores[idx])
                    gold_lbl = int(item["label"])
                    if pred_raw == gold_lbl:
                        correct += 1
                    if pred_norm == gold_lbl:
                        correct_norm += 1
                    if is_boolq:
                        # BoolQ convention: label 0 == "Yes", label 1 == "No"
                        if pred_raw == 0 and gold_lbl == 0:
                            boolq_tp += 1
                        elif pred_raw == 1 and gold_lbl == 1:
                            boolq_tn += 1
                        elif pred_raw == 0 and gold_lbl == 1:
                            boolq_fp += 1
                        else:
                            boolq_fn += 1

            n_i = max(1, len(items))
            extra_task_meta: dict[str, Any] = {}
            if is_generative:
                extra_task_meta["task_type"] = "generative"
            if is_boolq and items:
                denom_f1 = 2 * boolq_tp + boolq_fp + boolq_fn
                extra_task_meta["class_balance"] = {
                    "pred_yes_rate": round((boolq_tp + boolq_fp) / n_i, 4),
                    "gold_yes_rate": round((boolq_tp + boolq_fn) / n_i, 4),
                    "tp": boolq_tp,
                    "tn": boolq_tn,
                    "fp": boolq_fp,
                    "fn": boolq_fn,
                    "f1": round((2 * boolq_tp) / denom_f1, 4) if denom_f1 > 0 else 0.0,
                }
            mode_tasks[task_name] = {
                "samples": len(items),
                "acc": round(correct / n_i, 4),
                "acc_norm": round(correct_norm / n_i, 4),
                **extra_task_meta,
            }
            print(
                f"[Eval {mode}] {task_name}: acc={mode_tasks[task_name]['acc']:.4f} "
                f"acc_norm={mode_tasks[task_name]['acc_norm']:.4f} n={len(items)}",
                flush=True,
            )
            total_acc_num += correct
            total_norm_num += correct_norm
            total_items += len(items)
            if progress_path is not None:
                saved[mode] = {
                    "tasks": mode_tasks,
                    "totals": [total_acc_num, total_norm_num, total_items],
                    "exits": mode_exit_counts,
                    "metrics": [eff_taus, entropies, loops_vals],
                    "entropy": getattr(model, "_calm_rolling_entropy", None),
                    "jev_entropy": getattr(getattr(model, "halting_gate", None), "_rolling_entropy", None),
                    "elapsed": elapsed_before + time.perf_counter() - t0,
                }
                _atomic_report(progress_path, {"identity": identity, "modes": saved})

        elapsed_s = max(1e-6, elapsed_before + time.perf_counter() - t0)
        tot_tok = max(1, sum(mode_exit_counts))
        avg_layers = sum(c * d for c, d in zip(mode_exit_counts, exit_layers)) / tot_tok
        flop_savings_pct = max(0.0, (1.0 - avg_layers / max(1, num_layers)) * 100.0)
        results["modes"][mode] = {
            "by_task": mode_tasks,
            "macro_acc": round(total_acc_num / max(1, total_items), 4),
            "macro_acc_norm": round(total_norm_num / max(1, total_items), 4),
            "exit_fraction": {
                "reflex": round(mode_exit_counts[0] / tot_tok, 4),
                "limbic": round(mode_exit_counts[1] / tot_tok, 4),
                "cortex": round(mode_exit_counts[2] / tot_tok, 4),
            },
            "avg_layers": round(avg_layers, 3),
            "avg_loops": round(sum(loops_vals) / len(loops_vals), 3) if loops_vals else None,
            "theoretical_flop_savings_pct": round(flop_savings_pct, 2),
            "mean_effective_tau": round(sum(eff_taus) / max(1, len(eff_taus)), 4),
            "mean_reflex_entropy": round(sum(entropies) / max(1, len(entropies)), 4) if entropies else None,
            "elapsed_s": round(elapsed_s, 3),
        }
    return results


def build_lm_eval_adapter(
    model: torch.nn.Module,
    tokenizer: Any,
    device: torch.device,
    *,
    num_loops: int = 2,
    adaptive_halt: bool = False,
    memory: Optional[HashEngramMemory] = None,
    memory_cartridge: Optional[DeltaNetMemoryCartridge] = None,
    memory_alpha: float = 0.12,
    max_seq_len: int = 512,
) -> Any:
    """Create an EleutherAI ``lm_eval.api.model.LM`` adapter when ``lm_eval`` is installed."""
    from lm_eval.api.model import LM  # type: ignore

    class JunkieV2LMEvalAdapter(LM):
        def __init__(self) -> None:
            super().__init__()
            self._device = device
            self._base_vocab = int(tokenizer.get_vocab_size()) if hasattr(tokenizer, "get_vocab_size") else None

        @property
        def eot_token_id(self) -> int:
            return int(getattr(tokenizer, "eos_token_id", None) or 3)

        @property
        def max_length(self) -> int:
            return int(max_seq_len)

        @property
        def max_gen_toks(self) -> int:
            return 128

        @property
        def batch_size(self) -> int:
            return 1

        @property
        def device(self) -> torch.device:
            return self._device

        def tok_encode(self, string: str, **_kwargs: Any) -> list[int]:
            return list(tokenizer.encode(string).ids)

        def tok_decode(self, tokens: list[int], **_kwargs: Any) -> str:
            return tokenizer.decode(tokens)

        @torch.no_grad()
        def _score_pair(self, ctx_ids: list[int], cont_ids: list[int]) -> tuple[float, bool]:
            ids = (ctx_ids + cont_ids)[-max_seq_len:]
            keep_cont = min(len(cont_ids), max(1, len(ids) - 1))
            ctx_len = len(ids) - keep_cont
            inp = torch.tensor([ids], dtype=torch.long, device=self._device)
            mode = "adaptive_calm" if adaptive_halt else ("loops_4" if num_loops >= 4 else "loops_2")
            logits, _ = _forward_with_mode(
                model,
                inp,
                mode,
                calm_tau=0.20,
                calm_entropy_beta=0.25,
                calm_calib_entropy=3.5,
                memory=memory,
                memory_cartridge=memory_cartridge,
                memory_alpha=memory_alpha,
            )
            shift_logits = logits[:, ctx_len - 1 : -1, :].float()
            shift_targets = inp[:, ctx_len:]
            log_probs = F.log_softmax(shift_logits, dim=-1)
            tok_lp = log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)
            ll = float(tok_lp.sum().item())
            is_greedy = bool((shift_logits.argmax(dim=-1) == shift_targets).all().item())
            return ll, is_greedy

        def loglikelihood(self, requests: list[Any]) -> list[tuple[float, bool]]:
            out = []
            for req in requests:
                ctx, cont = req.args
                c_ids = self.tok_encode(ctx) or [self.eot_token_id]
                k_ids = self.tok_encode(cont) or [self.eot_token_id]
                out.append(self._score_pair(c_ids, k_ids))
            return out

        def loglikelihood_rolling(self, requests: list[Any]) -> list[float]:
            out = []
            for req in requests:
                (text,) = req.args
                t_ids = self.tok_encode(text) or [self.eot_token_id]
                ll, _ = self._score_pair([t_ids[0]], t_ids[1:] or [self.eot_token_id])
                out.append(ll)
            return out

        def generate_until(self, requests: list[Any]) -> list[str]:
            out = []
            mode = "adaptive_calm" if adaptive_halt else ("loops_4" if num_loops >= 4 else "loops_2")
            for req in requests:
                ctx, gen_kwargs = req.args
                max_tok = int((gen_kwargs or {}).get("max_gen_toks", self.max_gen_toks))
                txt, _ = _generate_greedy_eval(
                    model,
                    tokenizer,
                    ctx,
                    mode,
                    max_new_tokens=max_tok,
                    max_seq_len=max_seq_len,
                    device=self._device,
                    calm_tau=0.20,
                    calm_entropy_beta=0.25,
                    calm_calib_entropy=3.5,
                    memory=memory,
                    memory_cartridge=memory_cartridge,
                    memory_alpha=memory_alpha,
                    base_vocab_limit=self._base_vocab,
                )
                for stop in (gen_kwargs or {}).get("until", []) or []:
                    if stop and stop in txt:
                        txt = txt.split(stop, 1)[0]
                out.append(txt)
            return out

    return JunkieV2LMEvalAdapter()


def _pack_model_nvfp4_chunked(model: torch.nn.Module, device: torch.device, *, hadamard: bool = True) -> torch.nn.Module:
    """Pack model blocks into NVFP4Linear on target device block-by-block to keep peak VRAM low."""
    if isinstance(model, JunkieV2Transformer):
        for group in (model.prelude, model.loop_core, model.coda):
            for blk in group:
                blk.to(device)
                convert_to_nvfp4(blk, hadamard=hadamard, protect_sensitive=True)
                gc.collect()
        model.to(device)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return model
    model.to(device)
    convert_to_nvfp4(model, hadamard=hadamard, protect_sensitive=True)
    return model


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Downstream evaluation harness for TriuneTransformer & Junkie v2 checkpoints.")
    p.add_argument("--checkpoint", type=str, default="checkpoints/triune_studio_step_36500_rescued.pt")
    p.add_argument("--tokenizer", type=str, default="triune_tokenizer.json")
    p.add_argument("--dynamic_vocab_rules", type=Path, default=None, help="Optional frozen DynamicTokenizer rules JSON")
    p.add_argument("--compress_mode", type=str, default="order_pool", choices=("order_pool", "mean_pool", "expand"))
    p.add_argument("--tasks", type=str, default="arc_easy,piqa,hellaswag")
    p.add_argument("--modes", type=str, default="cortex,limbic,reflex,calm,calm_entropy_guard")
    p.add_argument("--max_samples", type=int, default=100)
    p.add_argument("--calm_tau", type=float, default=0.20)
    p.add_argument("--calm_entropy_beta", type=float, default=0.25)
    p.add_argument("--calm_calib_entropy", type=float, default=3.5)
    p.add_argument("--auto_calibrate_calm", action="store_true", help="Run split-conformal CALM+JEV calibration before eval")
    p.add_argument("--calm_calib_json", type=Path, default=None, help="Path to load/save ConformalCALMHaltingCalibrator JSON")
    p.add_argument(
        "--unitary_loops",
        action="store_true",
        help="Enable norm-preserving unitary geodesic loop evolution on JunkieV2Transformer",
    )
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--nvfp4", action="store_true", help="Pack loaded weights into 4-bit NVFP4Linear for low-VRAM evaluation")
    p.add_argument("--dense_core_only", action="store_true", help="Park routed experts on CPU and evaluate dense shared core on GPU")
    p.add_argument("--routed_expert_scale", type=float, default=1.0, help="Scale routed MoE experts relative to shared dense core")
    p.add_argument("--memory_dir", type=Path, default=None, help="Optional HashEngramMemory + DeltaNet cartridge directory")
    p.add_argument("--cartridge_bank", type=Path, default=None, help="Optional topic-clustered DeltaNetCartridgeBank directory")
    p.add_argument("--memory_alpha", type=float, default=0.12)
    p.add_argument("--calm_logit_fusion", action="store_true", help="Enable CALM-gated sparse Top-K memory logit fusion at output head")
    p.add_argument("--nvme_rag", action="store_true", help="Prepend high-cosine NVMe semantic snippets (<memory>) to prompts")
    p.add_argument("--calm_fusion_max_lambda", type=float, default=0.35, help="Max blend weight for CALM memory logit fusion")
    p.add_argument("--gsm8k_max_new_tokens", type=int, default=96)
    p.add_argument("--gsm8k_samples", type=int, default=1, help="Number of traces per GSM8K prompt (>1 uses JEV surprise-guided voting)")
    p.add_argument("--gsm8k_temperature", type=float, default=0.4, help="Sampling temperature for candidate traces when --gsm8k_samples > 1")
    p.add_argument("--verifier_guided_gsm8k", action="store_true", help="Include AST math verification when scoring multi-sample GSM8K traces")
    p.add_argument("--use_tir", action="store_true", help="Enable <calc>/<python> Tool-Integrated Reasoning during GSM8K generation")
    p.add_argument("--jev_tree_search", action="store_true", help="Enable step-level JEVSurpriseTreeSearcher during GSM8K evaluation")
    p.add_argument("--tree_beam_width", type=int, default=4)
    p.add_argument("--tree_branch_factor", type=int, default=2)
    p.add_argument("--tree_max_steps", type=int, default=6)
    p.add_argument(
        "--eval_batch_size",
        type=int,
        default=0,
        help="Batch size for generative eval tasks like GSM8K (0 = auto: 8 on CUDA, 1 on CPU)",
    )
    p.add_argument("--output_json", type=str, default="benchmarks/downstream_eval_results.json")
    p.add_argument("--resume", action="store_true", help="Checkpoint completed mode/task pairs alongside the report")
    p.add_argument("--hf_model", type=str, default=None, help="Optional HuggingFace AutoModelForCausalLM ID for baseline eval")
    p.add_argument("--hf_revision", type=str, default=None, help="Optional HuggingFace revision/step tag (e.g. step64)")
    p.add_argument("--allow_untrained_fallback", action="store_true")
    p.add_argument("--use_lm_eval", action="store_true")
    p.add_argument("--bpb_file", type=Path, default=None, help="Optional unseen text/JSONL file for tokenizer-independent Bits-Per-Byte eval")
    p.add_argument("--bpb_max_docs", type=int, default=64)
    p.add_argument("--log_moe_health", action="store_true", help="Log observed top-k selections, load balance, and router entropy")
    p.add_argument("--moe_probe_file", type=Path, help="Text or JSONL probe for expert routing (defaults to --bpb_file)")
    return p


class _HFTokenizerAdapter:
    """Adapter presenting tokenizers.Tokenizer interface over a HF AutoTokenizer."""

    def __init__(self, hf_tok: Any) -> None:
        self._hf_tok = hf_tok
        if getattr(self._hf_tok, "pad_token_id", None) is None and getattr(self._hf_tok, "eos_token_id", None) is not None:
            self._hf_tok.pad_token_id = self._hf_tok.eos_token_id
        self.eos_token_id = getattr(self._hf_tok, "eos_token_id", None)

    def get_vocab_size(self) -> int:
        return int(getattr(self._hf_tok, "vocab_size", 0) or len(self._hf_tok))

    def encode(self, text: str) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(ids=list(self._hf_tok.encode(text, add_special_tokens=False)))

    def decode(self, ids: list[int]) -> str:
        return str(self._hf_tok.decode(ids, skip_special_tokens=True))


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = _build_arg_parser().parse_args(argv)
    from benchmark_full_model_e2e import get_system_telemetry, load_trained_model

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda":
        set_turbo_mode(True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    caps = PrecisionCapabilities.detect(device)

    dyn_tok: Optional[DynamicTokenizer] = None

    if args.hf_model:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        hf_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        hf_tok = AutoTokenizer.from_pretrained(args.hf_model, revision=args.hf_revision)
        tok: Any = _HFTokenizerAdapter(hf_tok)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                args.hf_model,
                revision=args.hf_revision,
                dtype=hf_dtype,
                low_cpu_mem_usage=True,
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                args.hf_model,
                revision=args.hf_revision,
                torch_dtype=hf_dtype,
                low_cpu_mem_usage=True,
            )
        model = model.to(device).eval()
        model._is_hf_causal_lm = True
        model_meta: dict[str, Any] = {
            "architecture": "HFCausalLM",
            "hf_model": args.hf_model,
            "hf_revision": args.hf_revision,
            "dtype": str(hf_dtype),
        }
        ckpt_label = f"hf://{args.hf_model}@{args.hf_revision or 'main'}"
    else:
        tok = load_tokenizer(Path(args.tokenizer))
        base_vocab = int(tok.get_vocab_size())
        ckpt_path = Path(args.checkpoint)
        ckpt_label = args.checkpoint
        ckpt_obj = safe_torch_load(ckpt_path, mmap=True) if ckpt_path.is_file() else None
        if ckpt_obj is not None and is_junkie_v2_checkpoint(ckpt_obj):
            model_meta = {
                "architecture": "JunkieV2Transformer",
                "preset": ckpt_obj.get("preset"),
                "step": ckpt_obj.get("step"),
                "nvfp4": bool(args.nvfp4),
            }
            target_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None
            model = build_junkie_v2_from_checkpoint(
                ckpt_obj,
                vocab_size_fallback=base_vocab,
                device=torch.device("cpu"),
                dtype=target_dtype,
                low_cpu_mem=True,
            )
            del ckpt_obj
            gc.collect()
            if args.dense_core_only:
                model.move_dense_core_to_device(device)
            elif args.nvfp4:
                model = _pack_model_nvfp4_chunked(model, device, hadamard=True)
            else:
                model = model.to(device)
        else:
            del ckpt_obj
            model, model_meta = load_trained_model(
                args.checkpoint,
                device=device,
                require_checkpoint=not args.allow_untrained_fallback,
            )
            if args.nvfp4:
                model = _pack_model_nvfp4_chunked(model, device, hadamard=True)
        if args.dynamic_vocab_rules is not None and Path(args.dynamic_vocab_rules).is_file():
            dyn_tok = DynamicTokenizer.load_rules(args.dynamic_vocab_rules, base_tokenizer=tok)
    print(
        f"[Eval Stack] device={device} SM={caps.compute_capability[0]}.{caps.compute_capability[1]} "
        f"TurboTriton={device.type == 'cuda'} NVFP4={bool(args.nvfp4)} "
        f"DynamicTokenizer={dyn_tok.vocab_size if dyn_tok is not None else 'off'}({args.compress_mode})",
        flush=True,
    )

    engram_mem: Optional[HashEngramMemory] = None
    mem_cartridge: Optional[DeltaNetMemoryCartridge] = None
    cart_bank: Optional[DeltaNetCartridgeBank] = None
    if args.memory_dir is not None:
        m_dir = Path(args.memory_dir)
        if (m_dir / "memory_meta.json").is_file():
            engram_mem = HashEngramMemory.load(m_dir)
        if (m_dir / "cartridge.pt").is_file():
            mem_cartridge = DeltaNetMemoryCartridge.load(m_dir / "cartridge.pt")
    if args.cartridge_bank is not None and (Path(args.cartridge_bank) / "bank_meta.json").is_file():
        cart_bank = DeltaNetCartridgeBank.load(args.cartridge_bank)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    calm_calib_summary: Optional[dict[str, Any]] = None
    if isinstance(model, JunkieV2Transformer):
        if bool(args.unitary_loops):
            model.config.unitary_loop_evolution = True
        if float(args.routed_expert_scale) != 1.0:
            model.set_routed_expert_scale(float(args.routed_expert_scale))
        calib_path = Path(args.calm_calib_json) if args.calm_calib_json is not None else None
        if calib_path is not None and calib_path.is_file():
            raw_cal = json.loads(calib_path.read_text(encoding="utf-8"))
            raw_weights = tuple(float(w) for w in raw_cal.get("weights", (0.5, 0.25, 0.25)))
            cal_res = CALMJEVCalibrationResult(
                target_agreement=float(raw_cal["target_agreement"]),
                certified_agreement=float(raw_cal["certified_agreement"]),
                calibrated_calm_threshold=float(raw_cal["calibrated_calm_threshold"]),
                calibrated_delta_threshold=float(raw_cal["calibrated_delta_threshold"]),
                calibrated_surprise_threshold=float(raw_cal["calibrated_surprise_threshold"]),
                calibrated_hybrid_threshold=float(raw_cal["calibrated_hybrid_threshold"]),
                baseline_entropy=float(raw_cal["baseline_entropy"]),
                avg_loops_used=float(raw_cal["avg_loops_used"]),
                ref_loops=int(raw_cal["ref_loops"]),
                avg_loops_saved=float(raw_cal["avg_loops_saved"]),
                auroc_calm=float(raw_cal["auroc_calm"]),
                auroc_jev=float(raw_cal["auroc_jev"]),
                auroc_hybrid=float(raw_cal["auroc_hybrid"]),
                num_tokens=int(raw_cal["num_tokens"]),
                weights=(raw_weights[0], raw_weights[1], raw_weights[2]),
            )
            model.halting_gate.apply_calibration(cal_res)
            model.halting_gate.calm_entropy_beta = float(args.calm_entropy_beta)
            calm_calib_summary = raw_cal
            print(
                f"[CALM+JEV Calib] Loaded {calib_path}: hybrid_tau={cal_res.calibrated_hybrid_threshold:.4f} "
                f"calm_tau={cal_res.calibrated_calm_threshold:.4f} avg_loops_saved={cal_res.avg_loops_saved:.2f}",
                flush=True,
            )
        elif args.auto_calibrate_calm and tasks and any(
            m in {"adaptive_calm", "calm", "calm_entropy_guard"} for m in modes
        ):
            cal_items = _load_task_examples(tasks[0], min(16, max(4, int(args.max_samples))))
            calib_batches: list[torch.Tensor] = []
            v_lim = int(getattr(model, "vocab_size", tok.get_vocab_size() if hasattr(tok, "get_vocab_size") else 32000))
            for item in cal_items[:16]:
                ctx_txt = str(item.get("context", "")).strip()
                if not ctx_txt:
                    continue
                c_ids = [int(t) % v_lim for t in list(tok.encode(ctx_txt).ids)[:128]]
                if c_ids:
                    calib_batches.append(torch.tensor([c_ids], dtype=torch.long))
            if calib_batches:
                amp_cal = (
                    torch.amp.autocast("cuda", dtype=torch.bfloat16)
                    if device.type == "cuda"
                    else contextlib.nullcontext()
                )
                with amp_cal:
                    cal_res = ConformalCALMHaltingCalibrator.calibrate(
                        model,
                        calib_batches,
                        ref_loops=4,
                        alpha=0.05,
                    )
                model.halting_gate.apply_calibration(cal_res)
                model.halting_gate.calm_entropy_beta = float(args.calm_entropy_beta)
                calm_calib_summary = dataclasses.asdict(cal_res)
                print(
                    f"[CALM+JEV Calib] Calibrated on {len(calib_batches)} prompts: "
                    f"hybrid_tau={cal_res.calibrated_hybrid_threshold:.4f} calm_tau={cal_res.calibrated_calm_threshold:.4f} "
                    f"auroc_calm={cal_res.auroc_calm:.3f} auroc_jev={cal_res.auroc_jev:.3f} "
                    f"auroc_hybrid={cal_res.auroc_hybrid:.3f} avg_loops_saved={cal_res.avg_loops_saved:.2f}",
                    flush=True,
                )
                if calib_path is not None:
                    calib_path.parent.mkdir(parents=True, exist_ok=True)
                    calib_path.write_text(json.dumps(calm_calib_summary, indent=2) + "\n", encoding="utf-8")
        elif model.halting_gate.calm_margin_threshold == 0.0 and float(args.calm_tau) > 0.0:
            model.halting_gate.calm_margin_threshold = float(args.calm_tau)
            model.halting_gate.calm_entropy_beta = float(args.calm_entropy_beta)

    lm_eval_summary: Any = None
    if args.use_lm_eval:
        try:
            import lm_eval  # type: ignore

            adapter = build_lm_eval_adapter(
                model,
                tok,
                device,
                num_loops=4 if any(m in ("loops_4", "cortex") for m in modes) else 2,
                adaptive_halt=any(m in ("adaptive_calm", "calm") for m in modes),
                memory=engram_mem,
                memory_cartridge=mem_cartridge,
                memory_alpha=args.memory_alpha,
            )
            lm_res = lm_eval.simple_evaluate(model=adapter, tasks=tasks, limit=args.max_samples)
            lm_eval_summary = {
                "available": True,
                "version": getattr(lm_eval, "__version__", "unknown"),
                "results": lm_res.get("results"),
            }
        except ImportError:
            lm_eval_summary = {"available": False, "fallback": "built_in_loglikelihood"}
        except Exception as exc:
            lm_eval_summary = {"available": True, "error": str(exc), "fallback": "built_in_loglikelihood"}

    progress_path = Path(str(args.output_json) + ".partial") if args.resume else None
    eval_out = evaluate_model_on_tasks(
        model,
        tok,
        tasks,
        progress_path=progress_path,
        resume_key=_resume_key(args, device) if args.resume else None,
        modes=modes,
        max_samples=args.max_samples,
        calm_tau=args.calm_tau,
        calm_entropy_beta=args.calm_entropy_beta,
        calm_calib_entropy=args.calm_calib_entropy,
        device=device,
        memory=engram_mem,
        memory_cartridge=mem_cartridge,
        cartridge_bank=cart_bank,
        memory_alpha=args.memory_alpha,
        enable_calm_logit_fusion=bool(args.calm_logit_fusion),
        calm_fusion_max_lambda=float(args.calm_fusion_max_lambda),
        gsm8k_max_new_tokens=args.gsm8k_max_new_tokens,
        gsm8k_samples=args.gsm8k_samples,
        gsm8k_temperature=args.gsm8k_temperature,
        verifier_guided_gsm8k=bool(args.verifier_guided_gsm8k),
        use_tir=bool(args.use_tir),
        jev_tree_search=bool(args.jev_tree_search),
        tree_beam_width=int(args.tree_beam_width),
        tree_branch_factor=int(args.tree_branch_factor),
        tree_max_steps=int(args.tree_max_steps),
        eval_batch_size=args.eval_batch_size,
        dynamic_tokenizer=dyn_tok,
        compress_mode=str(args.compress_mode),
        use_nvme_rag=bool(args.nvme_rag),
    )
    heldout_bpb: Optional[dict[str, float]] = None
    if args.bpb_file is not None and Path(args.bpb_file).is_file():
        bpb_texts = _load_bpb_texts(Path(args.bpb_file), max_docs=int(args.bpb_max_docs))
        if bpb_texts:
            heldout_bpb = evaluate_heldout_bpb(model, tok, bpb_texts, device, max_seq_len=512, num_loops=2)
            print(
                f"[Held-Out BPB] bpb={heldout_bpb['bpb']:.4f} ppl={heldout_bpb['ppl']:.2f} "
                f"docs={heldout_bpb['num_docs']} bytes={heldout_bpb['total_bytes']}",
                flush=True,
            )

    moe_health: Optional[dict[str, Any]] = None
    if bool(args.log_moe_health):
        probe_file = args.moe_probe_file or args.bpb_file
        if probe_file:
            texts = _load_bpb_texts(Path(probe_file), max_docs=64)
            ids = [i for t in texts for i in _encode_text_ids_generic(tok, t)[:128]][:4096]
            if not ids:
                raise ValueError(f"No tokenizable probe text in {probe_file}")
            width = min(128, len(ids))
            probe_ids = torch.tensor(ids[:len(ids) // width * width], device=device).view(-1, width)
        else:
            v_lim = int(getattr(model, "vocab_size", tok.get_vocab_size() if hasattr(tok, "get_vocab_size") else 32000))
            g_cpu = torch.Generator().manual_seed(1337)
            probe_ids = torch.randint(1, max(2, v_lim), (2, 128), generator=g_cpu, dtype=torch.long).to(device)
        moe_health = collect_moe_health_stats(model, probe_ids, num_loops=2)
        moe_health["probe_source"] = str(probe_file) if probe_file else "synthetic_random_ids"
        print(
            f"[MoE Health] experts={moe_health['active_experts']}/{moe_health['num_experts_total']} active "
            f"unused_on_probe={moe_health['dead_experts']} ({moe_health['dead_expert_pct']:.1f}%) "
            f"norm_entropy={moe_health['normalized_router_entropy']:.3f} "
            f"max/mean_load={moe_health['max_to_mean_load_ratio']:.2f}x",
            flush=True,
        )

    payload = {
        "hardware": get_system_telemetry(),
        "checkpoint": ckpt_label,
        "model_meta": model_meta,
        "calm_jev_calibration": calm_calib_summary,
        "lm_eval": lm_eval_summary,
        "heldout_bpb": heldout_bpb,
        "moe_health": moe_health,
        **eval_out,
    }
    out_path = Path(args.output_json)
    _atomic_report(out_path, payload)
    if progress_path is not None:
        progress_path.unlink(missing_ok=True)
    print(f"Saved downstream evaluation report to {out_path}")
    return payload


if __name__ == "__main__":
    main()

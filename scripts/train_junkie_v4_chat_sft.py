#!/usr/bin/env python3
"""Multi-turn Assistant-Only Chat & Instruction SFT trainer for Junkie v4 (zero external LLM distillation)."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evolve_junkie_v2 import _atomic_torch_save, _atomic_write_json, _export_standard_state_dict  # noqa: E402
from heal_and_grpo_junkie_v2_1 import (  # noqa: E402
    _configure_trainable_params,
    _pack_frozen_experts_nvfp4,
    _parse_loop_choices,
)

from lucid_machines.chat import JunkieChatSession  # noqa: E402
from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.data.chat_format import build_assistant_only_loss_example  # noqa: E402
from lucid_machines.inference import build_junkie_v2_from_checkpoint  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.model.engram_memory import HashEngramMemory  # noqa: E402
from lucid_machines.model.jev import compute_prompt_response_cross_view_jev  # noqa: E402
from lucid_machines.model.memory_cpu import DeltaNetCartridgeBank  # noqa: E402
from lucid_machines.model.semantic_memory import retrieve_rag_context  # noqa: E402
from lucid_machines.optim.centroid import CentroidSteerOptimizer  # noqa: E402
from lucid_machines.recipes import build_precision_context  # noqa: E402
from lucid_machines.runtime.capabilities import PrecisionCapabilities  # noqa: E402
from lucid_machines.trainer.open_book_memory import (  # noqa: E402
    build_distractor_hardened_episodic_batch,
    compute_jev_memory_infonce,
)

_SQUAD_UNANSWERABLE_ANS = "I cannot answer that based on the provided context."

_DEFAULT_CHAT_SOURCE_WEIGHTS: dict[str, float] = {
    "OpenAssistant/oasst1": 0.22,
    "OpenAssistant/oasst2": 0.24,
    "databricks/databricks-dolly-15k": 0.25,
    "lucid_programmatic_chat": 0.15,
    "allenai/sciq": 0.04,
    "abisee/cnn_dailymail": 0.04,
    "rajpurkar/squad_v2": 0.025,
    "rajpurkar/squad_v2_unanswerable": 0.005,
    "mandarjoshi/trivia_qa": 0.03,
    "lucid_copy_distractor": 0.16,
    "lucid_copy_multihop": 0.10,
    "lucid_copy_abstain": 0.10,
    "lucid_calc_copy_tir": 0.12,
    "lucid_python_copy_tir": 0.10,
    "lucid_multiturn_memory": 0.10,
}


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float) -> float:
    w = max(0, int(warmup_steps))
    if w > 0 and step <= w:
        return float(base_lr) * (float(step) / float(w))
    t = max(1, int(total_steps) - w)
    prog = min(1.0, max(0.0, float(step - w) / float(t)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    min_lr = float(base_lr) * max(0.0, min(1.0, float(min_lr_ratio)))
    return min_lr + (float(base_lr) - min_lr) * cosine


def _load_chat_conversations(chat_jsonl: Path, *, max_rows: int = 0) -> list[list[dict[str, str]]]:
    convs: list[list[dict[str, str]]] = []
    with Path(chat_jsonl).open(encoding="utf-8") as fp:
        for line in fp:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            msgs = obj.get("messages")
            if isinstance(msgs, list) and len(msgs) >= 2:
                convs.append([{"role": str(m["role"]), "content": str(m["content"])} for m in msgs])
            if max_rows > 0 and len(convs) >= max_rows:
                break
    return convs


def _load_chat_conversations_with_sources(
    chat_jsonl: Path, *, max_rows: int = 0
) -> list[tuple[str, list[dict[str, str]]]]:
    tagged: list[tuple[str, list[dict[str, str]]]] = []
    with Path(chat_jsonl).open(encoding="utf-8") as fp:
        for line in fp:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            msgs = obj.get("messages")
            if not (isinstance(msgs, list) and len(msgs) >= 2):
                continue
            clean_msgs = [{"role": str(m["role"]), "content": str(m["content"])} for m in msgs]
            src = str(obj.get("source") or "unknown").strip() or "unknown"
            if src == "rajpurkar/squad_v2":
                last_asst = next(
                    (m["content"].strip() for m in reversed(clean_msgs) if m["role"].strip().lower() == "assistant"),
                    "",
                )
                if last_asst == _SQUAD_UNANSWERABLE_ANS:
                    src = "rajpurkar/squad_v2_unanswerable"
            tagged.append((src, clean_msgs))
            if max_rows > 0 and len(tagged) >= max_rows:
                break
    return tagged


class _BalancedChatSampler:
    """Source-weighted sampler so conversational/instruction turns are not drowned out by SQuAD/Trivia."""

    def __init__(
        self,
        tagged_convs: list[tuple[str, list[dict[str, str]]]],
        source_weights: Optional[dict[str, float]] = None,
    ) -> None:
        weights_cfg = source_weights if source_weights is not None else _DEFAULT_CHAT_SOURCE_WEIGHTS
        self.by_source: dict[str, list[list[dict[str, str]]]] = {}
        for src, msgs in tagged_convs:
            self.by_source.setdefault(src, []).append(msgs)
        self.sources = sorted(self.by_source.keys())
        raw_w = [max(1e-6, float(weights_cfg.get(src, 0.05))) for src in self.sources]
        tot_w = sum(raw_w) or 1.0
        self.probs = [w / tot_w for w in raw_w]

    def sample(self) -> list[dict[str, str]]:
        src = random.choices(self.sources, weights=self.probs, k=1)[0]
        return random.choice(self.by_source[src])

    def summary(self) -> dict[str, Any]:
        return {
            src: {"count": len(self.by_source[src]), "prob": round(float(p), 4)}
            for src, p in zip(self.sources, self.probs)
        }


def _filter_reasoning_for_chat(convs: list[list[dict[str, str]]]) -> list[list[dict[str, str]]]:
    """Drop single-word binary answers ('Yes'/'No') during chat SFT while preserving CoT reasoning."""
    trivial = {"yes", "no", "true", "false"}
    filtered: list[list[dict[str, str]]] = []
    for msgs in convs:
        last_asst = next(
            (m["content"].strip().lower() for m in reversed(msgs) if m["role"].strip().lower() == "assistant"),
            "",
        )
        if last_asst in trivial:
            continue
        filtered.append(msgs)
    return filtered


def _load_reasoning_as_chat(reasoning_jsonl: Optional[Path], *, max_rows: int = 8000) -> list[list[dict[str, str]]]:
    if reasoning_jsonl is None or not Path(reasoning_jsonl).is_file():
        return []
    convs: list[list[dict[str, str]]] = []
    with Path(reasoning_jsonl).open(encoding="utf-8") as fp:
        for line in fp:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            p = str(obj.get("prompt") or "").strip()
            t = str(obj.get("target") or "").strip()
            if p and t:
                convs.append([{"role": "user", "content": p}, {"role": "assistant", "content": t}])
            if len(convs) >= max_rows:
                break
    return convs


def _capture_rng_state(device: torch.device) -> dict[str, Any]:
    return {
        "device_type": device.type,
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
    }


def _restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    if state.get("device_type") != device.type:
        raise ValueError(
            f"Cannot resume {state.get('device_type')} RNG state on {device.type}; use the original device type"
        )
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    cuda_states = state.get("torch_cuda")
    if cuda_states is not None:
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Resume checkpoint contains CUDA RNG state but CUDA is unavailable")
        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError(
                f"Resume checkpoint has {len(cuda_states)} CUDA RNG states, "
                f"but {torch.cuda.device_count()} CUDA devices are available"
            )
        torch.cuda.set_rng_state_all(cuda_states)


def _make_resume_checkpoint(
    model: Any,
    optimizer: Any,
    *,
    model_config: dict[str, Any],
    completed_step: int,
    best_val: float,
    best_step: int,
    best_checkpoint_path: Path,
    history: list[dict[str, float]],
    run_config: dict[str, Any],
    device: torch.device,
    warm_start_from: Optional[Path] = None,
    ptr_optimizer: Optional[Any] = None,
) -> dict[str, Any]:
    return {
        "model_state_dict": _export_standard_state_dict(model),
        "model_config": model_config,
        "optimizer_state_dict": optimizer.state_dict(),
        "ptr_optimizer_state_dict": ptr_optimizer.state_dict() if ptr_optimizer is not None else None,
        "stage": "junkie_v4_chat_sft",
        "completed_step": int(completed_step),
        "best_val": float(best_val),
        "best_step": int(best_step),
        "best_checkpoint_path": str(best_checkpoint_path.resolve()),
        "history": list(history),
        "run_config": dict(run_config),
        "rng_state": _capture_rng_state(device),
        "warm_start_from": str(warm_start_from.resolve()) if warm_start_from is not None else None,
    }


def _estimate_tensor_storage_bytes(value: Any) -> int:
    seen_storages: set[tuple[str, int, int]] = set()
    total = 0

    def visit(item: Any) -> None:
        nonlocal total
        if torch.is_tensor(item):
            storage = item.untyped_storage()
            key = (str(item.device), storage.data_ptr(), storage.nbytes())
            if key not in seen_storages:
                seen_storages.add(key)
                total += storage.nbytes()
        elif isinstance(item, dict):
            for child in item.values():
                visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)

    visit(value)
    return total


def _save_resume_checkpoint(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    estimated_bytes = _estimate_tensor_storage_bytes(payload)
    required_free_bytes = estimated_bytes + max(16 * 1024 * 1024, estimated_bytes // 20)
    free_bytes = shutil.disk_usage(path.parent).free
    if free_bytes < required_free_bytes:
        raise OSError(
            f"Insufficient free space for atomic checkpoint replacement at {path}: "
            f"need about {required_free_bytes:,} bytes, have {free_bytes:,}"
        )
    _atomic_torch_save(payload, path)


def _resume_run_config(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    fields = (
        "tokenizer_path",
        "chat_jsonl",
        "reasoning_jsonl",
        "reasoning_ratio",
        "tir_jsonl",
        "tir_ratio",
        "warmup_steps",
        "min_lr_ratio",
        "memory_dir",
        "cartridge_bank",
        "memory_alpha",
        "calm_logit_fusion",
        "elastic_loops",
        "steps",
        "eval_every",
        "save_every",
        "batch_size",
        "grad_accum",
        "seq_len",
        "lr",
        "max_trainable_plastic_experts",
        "freeze_embeddings",
        "nvfp4_frozen_logic_experts",
        "dense_core_only",
        "use_8bit_base",
        "centroid_rank",
        "grad_ckpt_mode",
        "balanced_sampling",
        "disable_nvme_sync_in_train",
        "train_episodic_cross_attn",
        "jev_loss_weight",
        "jev_lambda_sphere",
        "jev_loop_foresight_weight",
        "jev_cross_view_weight",
        "memory_infonce_weight",
        "distractor_hardening",
        "pointer_copy_aux_weight",
        "pointer_copy_gate_weight",
        "pointer_copy_lr_mult",
        "expert_qlora_rank",
        "expert_qlora_alpha",
        "retrieval_in_context_prob",
        "seed",
    )
    config = {
        name: str(getattr(args, name)) if isinstance(getattr(args, name), Path) else getattr(args, name)
        for name in fields
    }
    config["device"] = str(args.device)
    config["device_type"] = device.type
    return config


def _validate_resume_run_config(saved: dict[str, Any], expected: dict[str, Any]) -> None:
    """Keep training settings fixed; the total step target may only stay fixed or increase."""
    changed = sorted(
        key
        for key in (set(saved) | set(expected)) - {"steps"}
        if saved.get(key) != expected.get(key)
    )
    saved_steps = saved.get("steps")
    expected_steps = expected.get("steps")
    if not isinstance(saved_steps, int) or not isinstance(expected_steps, int):
        if saved_steps != expected_steps:
            changed.append("steps")
    elif expected_steps < saved_steps:
        changed.append("steps (cannot reduce saved total)")
    if changed:
        raise ValueError(f"Resume settings differ from the saved run: {', '.join(changed)}")


def _warm_start_metadata(
    checkpoint: dict[str, Any],
    *,
    total_steps: int,
    best_checkpoint_path: Path,
) -> tuple[int, float, int, Path]:
    required = ("stage", "step", "val_loss", "model_state_dict")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(f"Invalid model-only warm-start checkpoint; missing: {', '.join(missing)}")
    if checkpoint.get("stage") != "junkie_v4_chat_sft":
        raise ValueError(f"Cannot warm-start from checkpoint stage {checkpoint.get('stage')!r}")
    if "optimizer_state_dict" in checkpoint:
        raise ValueError("Checkpoint includes optimizer state; use --resume_from for an exact resume")
    completed_step = int(checkpoint["step"])
    best_val = float(checkpoint["val_loss"])
    if completed_step < 0 or completed_step >= total_steps or not math.isfinite(best_val):
        raise ValueError(f"Warm-start checkpoint has invalid step/loss metadata for total_steps={total_steps}")
    return completed_step + 1, best_val, completed_step, best_checkpoint_path


def _restore_resume_state(
    checkpoint: dict[str, Any],
    optimizer: Any,
    *,
    expected_run_config: dict[str, Any],
    expected_model_config: dict[str, Any],
    device: torch.device,
    ptr_optimizer: Optional[Any] = None,
) -> tuple[int, float, int, list[dict[str, float]], Path]:
    required = (
        "optimizer_state_dict",
        "completed_step",
        "best_val",
        "best_step",
        "best_checkpoint_path",
        "history",
        "run_config",
        "model_config",
        "rng_state",
    )
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(
            "This is a model-only checkpoint and cannot resume training; "
            f"missing resumable state: {', '.join(missing)}"
        )
    if checkpoint.get("stage") != "junkie_v4_chat_sft":
        raise ValueError(f"Cannot resume from checkpoint stage {checkpoint.get('stage')!r}")
    _validate_resume_run_config(checkpoint["run_config"], expected_run_config)
    if checkpoint["model_config"] != expected_model_config:
        raise ValueError("Resume model configuration does not match the checkpoint model")

    completed_step = int(checkpoint["completed_step"])
    best_step = int(checkpoint["best_step"])
    if completed_step < 0 or best_step < 0 or best_step > completed_step:
        raise ValueError("Resume checkpoint has invalid completed/best step metadata")
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if ptr_optimizer is not None and checkpoint.get("ptr_optimizer_state_dict") is not None:
        ptr_optimizer.load_state_dict(checkpoint["ptr_optimizer_state_dict"])
    _restore_rng_state(checkpoint["rng_state"], device)
    return (
        completed_step,
        float(checkpoint["best_val"]),
        best_step,
        list(checkpoint["history"]),
        Path(checkpoint["best_checkpoint_path"]),
    )


def _inject_retrieval_context_into_messages(
    msgs: list[dict[str, str]],
    *,
    model: Any,
    tok: Any,
    memory: Any,
) -> list[dict[str, str]]:
    """Prepend retrieved NVMe semantic <memory> snippets to the last user turn for RETRO-style copy training."""
    last_user_idx = -1
    for i in range(len(msgs) - 1, -1, -1):
        if str(msgs[i].get("role", "")).strip().lower() == "user":
            last_user_idx = i
            break
    if last_user_idx < 0:
        return msgs
    query_txt = str(msgs[last_user_idx].get("content", "")).strip()
    if not query_txt or "<memory>" in query_txt:
        return msgs
    rag_block = retrieve_rag_context(
        model,
        tok,
        memory,
        query_txt,
        top_k=2,
        nprobe=4,
        min_similarity=0.28,
        max_chars=360,
    )
    if not rag_block:
        return msgs
    out_msgs = [dict(m) for m in msgs]
    out_msgs[last_user_idx]["content"] = f"{rag_block}\n{query_txt}"
    return out_msgs


def _prepare_batch(
    tok: Any,
    pool: Any,
    *,
    batch_size: int,
    seq_len: int,
    vocab_lim: int,
    device: torch.device,
    rag_model: Optional[Any] = None,
    rag_memory: Optional[Any] = None,
    retrieval_in_context_prob: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    seqs_in: list[list[int]] = []
    seqs_tgt: list[list[int]] = []
    for _ in range(max(1, int(batch_size)) * 3):
        if len(seqs_in) >= batch_size:
            break
        if hasattr(pool, "sample"):
            msgs = pool.sample()
        else:
            msgs = random.choice(pool)
        if (
            float(retrieval_in_context_prob) > 0.0
            and rag_model is not None
            and rag_memory is not None
            and random.random() < float(retrieval_in_context_prob)
        ):
            with torch.no_grad():
                msgs = _inject_retrieval_context_into_messages(msgs, model=rag_model, tok=tok, memory=rag_memory)
        inp_ids, tgt_ids = build_assistant_only_loss_example(tok, msgs, max_seq_len=seq_len)
        if not inp_ids or not tgt_ids:
            continue
        if any(not 0 <= x < vocab_lim for x in inp_ids) or any(
            y != -100 and not 0 <= y < vocab_lim for y in tgt_ids
        ):
            raise ValueError(f"Chat tokenizer produced an ID outside model vocabulary ({vocab_lim})")
        seqs_in.append(inp_ids)
        seqs_tgt.append(tgt_ids)

    if not seqs_in:
        raise RuntimeError("Failed to build valid assistant-masked batch from corpus")
    max_len = max(len(s) for s in seqs_in)
    B = len(seqs_in)
    x = torch.zeros((B, max_len), dtype=torch.long, device=device)
    y = torch.full((B, max_len), -100, dtype=torch.long, device=device)
    for bi, (s_in, s_tgt) in enumerate(zip(seqs_in, seqs_tgt)):
        L = len(s_in)
        x[bi, :L] = torch.tensor(s_in, dtype=torch.long, device=device)
        y[bi, :L] = torch.tensor(s_tgt, dtype=torch.long, device=device)
    return x, y


@torch.no_grad()
def _eval_chat_val_loss(
    model: Any,
    tok: Any,
    val_pool: list[list[dict[str, str]]],
    *,
    batch_size: int,
    seq_len: int,
    vocab_lim: int,
    device: torch.device,
    memory: Optional[HashEngramMemory],
    cartridge_bank: Optional[DeltaNetCartridgeBank],
    memory_alpha: float,
    calm_logit_fusion: bool,
    ctx_fn: Any,
    max_batches: int = 12,
) -> float:
    was_training = model.training
    model.eval()
    losses: list[float] = []
    rng_state = random.getstate()
    random.seed(1337)
    try:
        for _ in range(max(1, min(max_batches, max(1, len(val_pool) // max(1, batch_size))))):
            x, y = _prepare_batch(tok, val_pool, batch_size=batch_size, seq_len=seq_len, vocab_lim=vocab_lim, device=device)
            with ctx_fn():
                out = model(
                    x,
                    targets=y,
                    num_loops=4,
                    return_dict=True,
                    use_chunked_ce=True,
                    ce_chunk_size=1024,
                    ignore_index=-100,
                    memory=memory,
                    cartridge_bank=cartridge_bank,
                    memory_alpha=memory_alpha,
                    enable_calm_logit_fusion=False,
                )
                loss = getattr(out, "lm_loss", None)
                if loss is None:
                    loss = F.cross_entropy(
                        out.logits.float().reshape(-1, out.logits.size(-1)),
                        y.reshape(-1),
                        ignore_index=-100,
                    )
                losses.append(float(loss.item()))
    finally:
        random.setstate(rng_state)
        if was_training:
            model.train()
    return sum(losses) / max(1, len(losses))


def main() -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Junkie v4 Multi-Turn Assistant-Only Chat & Instruction SFT.")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--checkpoint", type=Path, help="Base model checkpoint for a new run")
    source_group.add_argument(
        "--resume_from", type=Path, help="Resumable junkie_v4_chat_latest.pt checkpoint; restores optimizer and RNG"
    )
    source_group.add_argument(
        "--warm_start_from",
        type=Path,
        help="Model-only v4 best checkpoint; starts a fresh optimizer and is not an exact resume",
    )
    parser.add_argument("--output_dir", type=Path, default=Path("checkpoints/junkie_v4_chat"))
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--chat_jsonl", type=Path, default=Path("data/junkie_v4_chat/human_chat_sft_train.jsonl"))
    parser.add_argument("--reasoning_jsonl", type=Path, default=Path("data/junkie_v2_sft/reasoning_math_sft_train.jsonl"))
    parser.add_argument("--reasoning_ratio", type=float, default=0.25)
    parser.add_argument("--tir_jsonl", type=Path, default=None, help="Optional verified TIR corpus JSONL for tool/reasoning cold-start")
    parser.add_argument("--tir_ratio", type=float, default=0.35, help="Fraction of batches sampled from --tir_jsonl")
    parser.add_argument("--warmup_steps", type=int, default=80)
    parser.add_argument("--min_lr_ratio", type=float, default=0.10)
    parser.add_argument("--memory_dir", type=Path, default=None)
    parser.add_argument("--cartridge_bank", type=Path, default=None)
    parser.add_argument("--memory_alpha", type=float, default=0.12)
    parser.add_argument("--calm_logit_fusion", action="store_true")
    parser.add_argument("--enable_pointer_copy", action="store_true", help="Enable causal PointerCopyHead over Coda SDPA latents")
    parser.add_argument("--pointer_copy_dim", type=int, default=128)
    parser.add_argument("--source_weights_json", type=str, default="", help="Optional JSON dict overriding BalancedChatSampler source weights")
    parser.add_argument("--elastic_loops", type=str, default="2,3,4")
    parser.add_argument(
        "--steps",
        type=int,
        default=600,
        help="Total target steps; resume may keep or extend the saved total, but cannot reduce it",
    )
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6.0e-5)
    parser.add_argument("--max_trainable_plastic_experts", type=int, default=8)
    parser.add_argument("--freeze_embeddings", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--nvfp4_frozen_logic_experts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dense_core_only", action="store_true", help="Park routed experts on CPU and train 275M dense core on GPU")
    parser.add_argument("--use_8bit_base", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--centroid_rank", type=int, default=64)
    parser.add_argument("--grad_ckpt_mode", type=str, choices=["none", "moe", "half", "full"], default="full")
    parser.add_argument("--balanced_sampling", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--disable_nvme_sync_in_train", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--train_episodic_cross_attn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pre-fetch NVMe semantic episodic latents before forward so episodic_cross_attn trains without WDDM sync stalls",
    )
    parser.add_argument(
        "--jev_loss_weight",
        type=float,
        default=0.05,
        help="Auxiliary JEV latent predictor loss weight during SFT (0 disables JEV supervision)",
    )
    parser.add_argument(
        "--jev_lambda_sphere",
        type=float,
        default=0.0,
        help="Hyperspherical sliced dispersion loss weight inside JEVObjective (0 disables)",
    )
    parser.add_argument(
        "--jev_loop_foresight_weight",
        type=float,
        default=0.0,
        help="Loop-foresight JEV weight aligning early loop 1 predictions to final converged latent (0 disables)",
    )
    parser.add_argument(
        "--jev_cross_view_weight",
        type=float,
        default=0.0,
        help="Good-view prompt-response cross-view JEV alignment weight during SFT (0 disables)",
    )
    parser.add_argument(
        "--pointer_copy_aux_weight",
        type=float,
        default=0.0,
        help="Direct pointer-attention NLL supervision weight on causally copyable tokens (0 disables)",
    )
    parser.add_argument(
        "--pointer_copy_gate_weight",
        type=float,
        default=0.0,
        help="2-gram exact-span copy-gate BCE supervision weight on PointerCopyHead (0 disables)",
    )
    parser.add_argument(
        "--pointer_copy_lr_mult",
        type=float,
        default=10.0,
        help="Learning rate multiplier for dedicated FP32 AdamW optimizer on PointerCopyHead",
    )
    parser.add_argument(
        "--expert_qlora_rank",
        type=int,
        default=0,
        help="Attach batched rank-r QLoRA across all routed SwiGLU experts (0 disables)",
    )
    parser.add_argument("--expert_qlora_alpha", type=float, default=16.0)
    parser.add_argument(
        "--retrieval_in_context_prob",
        type=float,
        default=0.0,
        help="Probability of prepending retrieved NVMe semantic <memory> chunks into user prompts during SFT",
    )
    parser.add_argument(
        "--memory_infonce_weight",
        type=float,
        default=0.0,
        help="Open-book InfoNCE alignment weight between JEV predictions and positive episodic latents",
    )
    parser.add_argument(
        "--distractor_hardening",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Mix helpful (50%), distractor (25%), and empty (25%) episodic memory batches during training",
    )
    parser.add_argument(
        "--reset_best_val_on_warm_start",
        action="store_true",
        help="Reset best_val=inf on warm-start when changing corpus weighting/validation pool",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        set_turbo_mode(True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    caps = PrecisionCapabilities.detect(device)
    ctx_fn = build_precision_context(use_fp4=False, device=device) if device.type == "cuda" else contextlib.nullcontext
    load_dtype = torch.bfloat16 if (device.type == "cuda" and caps.bf16_supported) else torch.float32
    print(
        f"[ChatSFT] device={device} SM={caps.compute_capability[0]}.{caps.compute_capability[1]} "
        f"bf16={caps.bf16_supported} fp4={caps.fp4_gemm} chat_jsonl={args.chat_jsonl}",
        flush=True,
    )

    resume_ckpt = None
    warm_start_ckpt = None
    warm_start_metadata = None
    if args.resume_from is not None:
        resume_ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        ckpt = resume_ckpt
    elif args.warm_start_from is not None:
        warm_start_ckpt = torch.load(args.warm_start_from, map_location="cpu", weights_only=False)
        warm_start_metadata = _warm_start_metadata(
            warm_start_ckpt,
            total_steps=int(args.steps),
            best_checkpoint_path=out_dir / "junkie_v4_chat_best.pt",
        )
        ckpt = warm_start_ckpt
    else:
        try:
            ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        except Exception:
            ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    dense_core = bool(args.dense_core_only)
    pack_nvfp4 = bool(args.nvfp4_frozen_logic_experts) and (device.type == "cuda") and (not dense_core)
    model = build_junkie_v2_from_checkpoint(
        ckpt,
        device=(torch.device("cpu") if (pack_nvfp4 or dense_core) else device),
        dtype=load_dtype,
        low_cpu_mem=True,
    )
    del ckpt
    gc.collect()
    if resume_ckpt is not None:
        resume_ckpt.pop("model_state_dict", None)
    if warm_start_ckpt is not None:
        warm_start_ckpt.pop("model_state_dict", None)
    if dense_core:
        gpu_p, cpu_p = model.move_dense_core_to_device(device)
        print(f"[DenseCore Turbo SFT] gpu_params={gpu_p / 1e6:.1f}M cpu_parked_experts={cpu_p / 1e6:.1f}M", flush=True)
    else:
        if pack_nvfp4:
            packed, f_params = _pack_frozen_experts_nvfp4(model, device, max_trainable_plastic=int(args.max_trainable_plastic_experts))
            print(f"[NVFP4 Pack] packed={packed} frozen experts ({f_params / 1e6:.1f}M params)", flush=True)
        model = model.to(device)
    if hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing(
            str(args.grad_ckpt_mode).lower() != "none",
            mode=str(args.grad_ckpt_mode),
        )

    tok = load_tokenizer(args.tokenizer_path)
    vocab_lim = int(getattr(model, "vocab_size", 32000))
    engram_mem = (
        HashEngramMemory.load(args.memory_dir)
        if args.memory_dir is not None and (Path(args.memory_dir) / "memory_meta.json").is_file()
        else None
    )
    cart_bank = (
        DeltaNetCartridgeBank.load(args.cartridge_bank)
        if args.cartridge_bank is not None and (Path(args.cartridge_bank) / "bank_meta.json").is_file()
        else None
    )

    tagged_all = _load_chat_conversations_with_sources(args.chat_jsonl)
    if len(tagged_all) < 10:
        raise RuntimeError(f"Too few chat rows in {args.chat_jsonl}: {len(tagged_all)}")
    random.shuffle(tagged_all)
    n_val = min(256, max(4, len(tagged_all) // 50))
    if args.balanced_sampling:
        custom_source_weights: Optional[dict[str, float]] = None
        if str(args.source_weights_json).strip():
            custom_source_weights = {
                str(k): float(v) for k, v in json.loads(str(args.source_weights_json)).items()
            }
        weights_ref = custom_source_weights if custom_source_weights is not None else _DEFAULT_CHAT_SOURCE_WEIGHTS
        by_src_tmp: dict[str, list[tuple[str, list[dict[str, str]]]]] = {}
        for item in tagged_all:
            by_src_tmp.setdefault(item[0], []).append(item)
        val_tagged: list[tuple[str, list[dict[str, str]]]] = []
        train_tagged: list[tuple[str, list[dict[str, str]]]] = []
        raw_w = {s: weights_ref.get(s, 0.05) for s in by_src_tmp}
        tot_w = sum(raw_w.values()) or 1.0
        for src, items in by_src_tmp.items():
            target_v = max(1, int(round(n_val * (raw_w[src] / tot_w)))) if len(items) > 10 else 0
            target_v = min(target_v, max(0, len(items) - 1))
            val_tagged.extend(items[:target_v])
            train_tagged.extend(items[target_v:])
        val_pool = [msgs for _, msgs in val_tagged] or [msgs for _, msgs in tagged_all[:n_val]]
        if len(val_pool) < n_val and len(train_tagged) > n_val:
            extra = n_val - len(val_pool)
            val_pool.extend(msgs for _, msgs in train_tagged[:extra])
            train_tagged = train_tagged[extra:]
        train_chat_pool: Any = _BalancedChatSampler(train_tagged, source_weights=custom_source_weights)
        print(f"[ChatSFT] Balanced source mix: {json.dumps(train_chat_pool.summary())}", flush=True)
    else:
        val_pool = [msgs for _, msgs in tagged_all[:n_val]]
        train_chat_pool = [msgs for _, msgs in tagged_all[n_val:]]

    raw_reasoning_pool = _load_reasoning_as_chat(args.reasoning_jsonl)
    reasoning_pool = _filter_reasoning_for_chat(raw_reasoning_pool) if args.balanced_sampling else raw_reasoning_pool
    tir_pool: Any = None
    tir_count = 0
    if args.tir_jsonl is not None and Path(args.tir_jsonl).is_file():
        tir_tagged = _load_chat_conversations_with_sources(args.tir_jsonl)
        random.shuffle(tir_tagged)
        n_tir_val = min(48, max(2, len(tir_tagged) // 50)) if len(tir_tagged) > 20 else 0
        if n_tir_val > 0:
            val_pool.extend(msgs for _, msgs in tir_tagged[:n_tir_val])
            tir_train_tagged = tir_tagged[n_tir_val:]
        else:
            tir_train_tagged = tir_tagged
        tir_count = len(tir_train_tagged)
        if tir_train_tagged:
            tir_pool = _BalancedChatSampler(tir_train_tagged)
            print(f"[ChatSFT] TIR pool mix ({tir_count:,}): {json.dumps(tir_pool.summary())}", flush=True)
    print(
        f"[ChatSFT] train_chat={len(tagged_all) - len(val_pool):,} val_chat={len(val_pool):,} "
        f"reasoning_replay={len(reasoning_pool):,} (filtered from {len(raw_reasoning_pool):,}) tir_pool={tir_count:,}",
        flush=True,
    )

    saved_sem = getattr(engram_mem, "semantic_index", None) if engram_mem is not None else None
    saved_suf = getattr(engram_mem, "suffix_memory", None) if engram_mem is not None else None
    if engram_mem is not None and args.disable_nvme_sync_in_train:
        engram_mem.semantic_index = None
        engram_mem.suffix_memory = None
        print("[ChatSFT] Disabled NVMe semantic/suffix CPU-sync during training backward passes (WDDM guard)", flush=True)

    model.config.jev_lambda_sphere = float(args.jev_lambda_sphere)
    if hasattr(model, "jev_objective"):
        model.jev_objective.lambda_sphere = float(args.jev_lambda_sphere)
    model.config.jev_loop_foresight_weight = float(args.jev_loop_foresight_weight)
    model.config.pointer_copy_aux_weight = float(args.pointer_copy_aux_weight)
    model.config.pointer_copy_gate_weight = float(args.pointer_copy_gate_weight)

    ptr_head = None
    ptr_optimizer: Optional[torch.optim.Optimizer] = None
    if bool(args.enable_pointer_copy) or getattr(model, "pointer_copy_head", None) is not None:
        ptr_head = model.enable_pointer_copy(copy_dim=int(args.pointer_copy_dim))
        ptr_head.to(device=device, dtype=torch.float32)
        for p in ptr_head.parameters():
            p.requires_grad_(False)
        print(
            f"[ChatSFT] Enabled PointerCopyHead (copy_dim={model.config.pointer_copy_dim}, "
            f"dtype={ptr_head.gate_proj.bias.dtype}, lr_mult={float(args.pointer_copy_lr_mult):.1f}x)",
            flush=True,
        )

    if dense_core:
        if args.freeze_embeddings:
            model.token_embed.weight.requires_grad_(False)
            model.final_head.weight.requires_grad_(False)
        else:
            model.token_embed.weight.requires_grad_(True)
            model.final_head.weight.requires_grad_(True)
    else:
        _configure_trainable_params(
            model,
            max_plastic_experts=int(args.max_trainable_plastic_experts),
            freeze_embeddings=bool(args.freeze_embeddings),
        )
    param_roles: dict[str, str] = {}
    if int(args.expert_qlora_rank) > 0 and not dense_core:
        n_qlora = model.enable_expert_qlora(
            rank=int(args.expert_qlora_rank),
            alpha=float(args.expert_qlora_alpha),
            dtype=load_dtype,
        )
        for name, param in model.named_parameters():
            if ".expert_lora_" in name:
                param.requires_grad_(True)
                param_roles[name] = "base"
        print(
            f"[ChatSFT] Enabled batched Expert QLoRA (rank={args.expert_qlora_rank}, "
            f"params={n_qlora / 1e6:.2f}M, dtype={load_dtype})",
            flush=True,
        )
    optimizer = CentroidSteerOptimizer(
        model,
        lr=float(args.lr),
        weight_decay=0.01,
        rank=int(args.centroid_rank),
        use_muon=True,
        use_triangular_core=True,
        surprise_orth_blend=True,
        transport_drift_clip=1.0,
        use_8bit_base=bool(args.use_8bit_base),
        param_roles=(param_roles or None),
    )
    if ptr_head is not None:
        for p in ptr_head.parameters():
            p.requires_grad_(True)
        ptr_optimizer = torch.optim.AdamW(
            list(ptr_head.parameters()),
            lr=float(args.lr) * float(args.pointer_copy_lr_mult),
            weight_decay=0.0,
        )
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(
        f"[ChatSFT] CentroidSteerOptimizer groups: expert_subspace={len(optimizer.layer_groups)} "
        f"muon={len(optimizer.muon_params)} base_8bit={len(optimizer.non_expert_params)} rank={args.centroid_rank}",
        flush=True,
    )

    loop_choices = _parse_loop_choices(args.elastic_loops)
    best_val = float("inf")
    best_step = 0
    start_step = 1
    history: list[dict[str, float]] = []
    best_checkpoint_path = out_dir / "junkie_v4_chat_best.pt"
    warm_start_from = args.warm_start_from
    run_config = _resume_run_config(args, device)
    if warm_start_ckpt is not None and warm_start_metadata is not None:
        start_step, best_val, best_step, best_checkpoint_path = warm_start_metadata
        if args.reset_best_val_on_warm_start:
            best_val = float("inf")
        else:
            _atomic_torch_save(
                {
                    "model_state_dict": _export_standard_state_dict(model),
                    "model_config": dict(model.config.__dict__),
                    "stage": "junkie_v4_chat_sft",
                    "step": best_step,
                    "val_loss": best_val,
                },
                best_checkpoint_path,
            )
        print(
            f"[ChatSFT] warm-starting model weights at step {best_step} (best_val={best_val}); "
            "optimizer state is fresh, so this is not an exact resume",
            flush=True,
        )
    elif resume_ckpt is not None:
        completed_step, best_val, best_step, history, best_checkpoint_path = _restore_resume_state(
            resume_ckpt,
            optimizer,
            expected_run_config=run_config,
            expected_model_config=dict(model.config.__dict__),
            device=device,
            ptr_optimizer=ptr_optimizer,
        )
        start_step = completed_step + 1
        if not best_checkpoint_path.is_file():
            raise FileNotFoundError(f"Best-model checkpoint required by resume state is missing: {best_checkpoint_path}")
        print(f"[ChatSFT] resuming after step {completed_step}", flush=True)
        warm_start_from_value = resume_ckpt.get("warm_start_from")
        warm_start_from = Path(warm_start_from_value) if warm_start_from_value else None
    t0 = time.perf_counter()

    sample_prompts = [
        "Hey! Who are you?",
        "Give me exactly 2 short bullet points on why math verification helps reasoning.",
        "If I buy 7 notebooks at $12 each, what is the total? Use <calc>...</calc> if helpful and put your final answer in \\boxed{...}.",
        "Write a Python function `is_prime(n)` returning True iff integer n >= 2 is prime, inside ```python ... ```.",
        "Supporting Record: Station Helios-9 is located in Oslo, specializes in niobium.\nDistractor Note: Stale Station Helios-9-Alt in Zurich should be ignored.\nQuestion: Which city hosts Station Helios-9?",
    ]

    eff_tir_ratio = float(args.tir_ratio) if tir_pool is not None else 0.0
    eff_reason_ratio = float(args.reasoning_ratio) if reasoning_pool else 0.0
    for step in range(start_step, int(args.steps) + 1):
        cur_lr = _cosine_lr(
            step,
            int(args.steps),
            float(args.lr),
            int(args.warmup_steps),
            float(args.min_lr_ratio),
        )
        optimizer.param_groups[0]["lr"] = cur_lr
        if hasattr(optimizer, "set_lr"):
            optimizer.set_lr(cur_lr)
        if ptr_optimizer is not None:
            ptr_optimizer.param_groups[0]["lr"] = cur_lr * float(args.pointer_copy_lr_mult)
        model.train()
        optimizer.zero_grad()
        if ptr_optimizer is not None:
            ptr_optimizer.zero_grad()
        step_loss = 0.0
        for _acc in range(max(1, int(args.grad_accum))):
            r_pick = random.random()
            if tir_pool is not None and r_pick < eff_tir_ratio:
                pool = tir_pool
            elif reasoning_pool and r_pick < eff_tir_ratio + eff_reason_ratio:
                pool = reasoning_pool
            else:
                pool = train_chat_pool
            if float(args.retrieval_in_context_prob) > 0.0 and saved_sem is not None and engram_mem is not None:
                engram_mem.semantic_index = saved_sem
                try:
                    x, y = _prepare_batch(
                        tok,
                        pool,
                        batch_size=int(args.batch_size),
                        seq_len=int(args.seq_len),
                        vocab_lim=vocab_lim,
                        device=device,
                        rag_model=model,
                        rag_memory=engram_mem,
                        retrieval_in_context_prob=float(args.retrieval_in_context_prob),
                    )
                finally:
                    if args.disable_nvme_sync_in_train:
                        engram_mem.semantic_index = None
            else:
                x, y = _prepare_batch(
                    tok, pool, batch_size=int(args.batch_size), seq_len=int(args.seq_len), vocab_lim=vocab_lim, device=device
                )
            t_loops = random.choice(loop_choices)
            ep_lat = None
            ep_msk = None
            pos_ep_lat = None
            if (
                bool(args.train_episodic_cross_attn)
                and saved_sem is not None
                and engram_mem is not None
                and hasattr(model, "token_embed")
            ):
                with torch.no_grad():
                    emb_q = model.token_embed(x)
                    ep_lat, ep_msk, _ = saved_sem.retrieve_episodic_slots(
                        emb_q,
                        engram_mem.basis,
                        top_k=4,
                        nprobe=4,
                        min_similarity=0.20,
                    )
                    pos_ep_lat = ep_lat
                if bool(args.distractor_hardening) and ep_lat is not None:
                    r_ob = random.random()
                    ob_mode = "helpful" if r_ob < 0.50 else ("distractor" if r_ob < 0.75 else "empty")
                    ep_lat, ep_msk = build_distractor_hardened_episodic_batch(ep_lat, ep_msk, mode=ob_mode)
            with ctx_fn():
                want_jev_loss = float(args.jev_loss_weight) > 0.0
                want_jev = (
                    want_jev_loss
                    or float(args.jev_cross_view_weight) > 0.0
                    or (float(args.memory_infonce_weight) > 0.0 and pos_ep_lat is not None)
                )
                out = model(
                    x,
                    targets=y,
                    num_loops=int(t_loops),
                    return_dict=True,
                    compute_jev_loss=want_jev,
                    use_chunked_ce=True,
                    ce_chunk_size=1024,
                    ignore_index=-100,
                    memory=engram_mem,
                    cartridge_bank=cart_bank,
                    memory_alpha=float(args.memory_alpha),
                    enable_calm_logit_fusion=False,
                    external_episodic_latents=ep_lat,
                    external_episodic_mask=ep_msk,
                )
                loss = getattr(out, "lm_loss", None)
                if loss is None:
                    loss = F.cross_entropy(
                        out.logits.float().reshape(-1, out.logits.size(-1)),
                        y.reshape(-1),
                        ignore_index=-100,
                    )
                if want_jev_loss and getattr(out, "jev_loss", None) is not None:
                    loss = loss + float(args.jev_loss_weight) * out.jev_loss
                if (
                    float(args.jev_cross_view_weight) > 0.0
                    and getattr(out, "jev_z_pred", None) is not None
                    and getattr(out, "converged_hidden", None) is not None
                    and hasattr(model, "jev_objective")
                ):
                    pad_id = int(getattr(tok, "pad_token_id", 0) or 0)
                    cv_loss = compute_prompt_response_cross_view_jev(
                        model.jev_objective,
                        out.jev_z_pred,
                        out.converged_hidden,
                        y,
                        input_ids=x,
                        pad_token_id=pad_id,
                        ignore_index=-100,
                    )
                    loss = loss + float(args.jev_cross_view_weight) * cv_loss
                if (
                    float(args.memory_infonce_weight) > 0.0
                    and pos_ep_lat is not None
                    and getattr(out, "jev_z_pred", None) is not None
                ):
                    prompt_mask = y == -100
                    loss = loss + float(args.memory_infonce_weight) * compute_jev_memory_infonce(
                        out.jev_z_pred,
                        pos_ep_lat,
                        prompt_mask=prompt_mask,
                    )
                (loss / float(max(1, int(args.grad_accum)))).backward()
                step_loss += float(loss.detach().item()) / float(max(1, int(args.grad_accum)))

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        if hasattr(model, "apply_moe_bias_updates"):
            model.apply_moe_bias_updates()
        if ptr_optimizer is not None:
            ptr_optimizer.step()

        if step == 1 or step == start_step or step % 10 == 0 or step % int(args.eval_every) == 0 or step == int(args.steps):
            val_loss = None
            if step == 1 or step % int(args.eval_every) == 0 or step == int(args.steps):
                val_loss = _eval_chat_val_loss(
                    model,
                    tok,
                    val_pool,
                    batch_size=int(args.batch_size),
                    seq_len=int(args.seq_len),
                    vocab_lim=vocab_lim,
                    device=device,
                    memory=engram_mem,
                    cartridge_bank=cart_bank,
                    memory_alpha=float(args.memory_alpha),
                    calm_logit_fusion=bool(args.calm_logit_fusion),
                    ctx_fn=ctx_fn,
                )
                if val_loss < best_val:
                    best_val = val_loss
                    best_step = step
                    _atomic_torch_save(
                        {
                            "model_state_dict": _export_standard_state_dict(model),
                            "model_config": dict(model.config.__dict__),
                            "stage": "junkie_v4_chat_sft",
                            "step": step,
                            "val_loss": best_val,
                        },
                        best_checkpoint_path,
                    )
                    print(f"[ChatSFT {step}/{args.steps}] NEW BEST chat_val={best_val:.4f}", flush=True)

                if engram_mem is not None:
                    engram_mem.semantic_index = saved_sem
                    engram_mem.suffix_memory = saved_suf
                try:
                    session = JunkieChatSession(
                        model,
                        tok,
                        device=device,
                        memory=engram_mem,
                        cartridge_bank=cart_bank,
                        memory_alpha=float(args.memory_alpha),
                        enable_calm_logit_fusion=bool(args.calm_logit_fusion),
                        use_tir=True,
                        num_loops=4,
                    )
                    for sp_txt in sample_prompts:
                        session.reset()
                        rep = session.reply(sp_txt, max_new_tokens=64, temperature=0.4)
                        preview = rep["reply"].replace("\n", " ")[:140]
                        print(f"  [Sample] Q: {sp_txt} -> A: {preview}", flush=True)
                finally:
                    if engram_mem is not None and args.disable_nvme_sync_in_train:
                        engram_mem.semantic_index = None
                        engram_mem.suffix_memory = None

            dt = time.perf_counter() - t0
            history.append({"step": float(step), "loss": step_loss, "val_loss": float(val_loss if val_loss is not None else best_val)})
            vram_str = (
                f" vram={torch.cuda.memory_allocated(device) / 1048576:.0f}/{torch.cuda.max_memory_allocated(device) / 1048576:.0f}MiB"
                if device.type == "cuda"
                else ""
            )
            ptr_str = (
                f" ptr_b={float(model.pointer_copy_head.gate_proj.bias.item()):+.2f}"
                f" ptr_s={float(model.pointer_copy_head.surprise_gate_scale.item()):+.2f}"
                if getattr(model, "pointer_copy_head", None) is not None
                else ""
            )
            print(f"[ChatSFT {step}/{args.steps}] loss={step_loss:.4f} best_val={best_val:.4f}{ptr_str}{vram_str} dt={dt:.1f}s", flush=True)

        if step == 1 or step % max(1, int(args.save_every)) == 0 or step == int(args.steps):
            latest = _make_resume_checkpoint(
                model,
                optimizer,
                model_config=dict(model.config.__dict__),
                completed_step=step,
                best_val=best_val,
                best_step=best_step,
                best_checkpoint_path=best_checkpoint_path,
                history=history,
                run_config=run_config,
                device=device,
                warm_start_from=warm_start_from,
                ptr_optimizer=ptr_optimizer,
            )
            _save_resume_checkpoint(latest, out_dir / "junkie_v4_chat_latest.pt")

    _atomic_torch_save(
        {
            "model_state_dict": _export_standard_state_dict(model),
            "model_config": dict(model.config.__dict__),
            "stage": "junkie_v4_chat_sft",
            "step": int(args.steps),
            "val_loss": best_val,
        },
        out_dir / "junkie_v4_chat_final.pt",
    )
    summary = {
        "steps": int(args.steps),
        "best_val": best_val,
        "best_step": best_step,
        "warm_start_from": str(warm_start_from) if warm_start_from is not None else None,
        "optimizer_was_fresh_at_warm_start": warm_start_from is not None,
        "history": history,
    }
    _atomic_write_json(summary, out_dir / "chat_sft_metrics.json")
    return summary


if __name__ == "__main__":
    main()

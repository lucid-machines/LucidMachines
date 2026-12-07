#!/usr/bin/env python3
"""Multi-turn Assistant-Only Chat & Instruction SFT trainer for Junkie v4 (zero external LLM distillation)."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import random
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
from lucid_machines.kernels.fast_cross_entropy import chunked_cross_entropy_from_hidden  # noqa: E402
from lucid_machines.model.engram_memory import HashEngramMemory  # noqa: E402
from lucid_machines.model.memory_cpu import DeltaNetCartridgeBank  # noqa: E402
from lucid_machines.optim.centroid import CentroidSteerOptimizer  # noqa: E402
from lucid_machines.recipes import build_precision_context  # noqa: E402
from lucid_machines.runtime.capabilities import PrecisionCapabilities  # noqa: E402


def _load_chat_conversations(chat_jsonl: Path, *, max_rows: int = 0) -> list[list[dict[str, str]]]:
    convs: list[list[dict[str, str]]] = []
    for line in Path(chat_jsonl).read_text(encoding="utf-8").splitlines():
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


def _load_reasoning_as_chat(reasoning_jsonl: Optional[Path], *, max_rows: int = 8000) -> list[list[dict[str, str]]]:
    if reasoning_jsonl is None or not Path(reasoning_jsonl).is_file():
        return []
    convs: list[list[dict[str, str]]] = []
    for line in Path(reasoning_jsonl).read_text(encoding="utf-8").splitlines():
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


def _prepare_batch(
    tok: Any,
    pool: list[list[dict[str, str]]],
    *,
    batch_size: int,
    seq_len: int,
    vocab_lim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    seqs_in: list[list[int]] = []
    seqs_tgt: list[list[int]] = []
    for _ in range(max(1, int(batch_size)) * 3):
        if len(seqs_in) >= batch_size:
            break
        msgs = random.choice(pool)
        inp_ids, tgt_ids = build_assistant_only_loss_example(tok, msgs, max_seq_len=seq_len)
        if not inp_ids or not tgt_ids:
            continue
        seqs_in.append([int(x) % vocab_lim for x in inp_ids])
        seqs_tgt.append([int(y) % vocab_lim if y != -100 else -100 for y in tgt_ids])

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
                    num_loops=4,
                    return_dict=True,
                    return_coda_hidden=True,
                    memory=memory,
                    cartridge_bank=cartridge_bank,
                    memory_alpha=memory_alpha,
                    enable_calm_logit_fusion=calm_logit_fusion,
                )
                if getattr(out, "coda_hidden", None) is not None:
                    loss = chunked_cross_entropy_from_hidden(out.coda_hidden, model.lm_head, y)
                else:
                    loss = F.cross_entropy(out.logits.float().reshape(-1, out.logits.size(-1)), y.reshape(-1), ignore_index=-100)
                losses.append(float(loss.item()))
    finally:
        random.setstate(rng_state)
        if was_training:
            model.train()
    return sum(losses) / max(1, len(losses))


def main() -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Junkie v4 Multi-Turn Assistant-Only Chat & Instruction SFT.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("checkpoints/junkie_v4_chat"))
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--chat_jsonl", type=Path, default=Path("data/junkie_v4_chat/human_chat_sft_train.jsonl"))
    parser.add_argument("--reasoning_jsonl", type=Path, default=Path("data/junkie_v2_sft/reasoning_math_sft_train.jsonl"))
    parser.add_argument("--reasoning_ratio", type=float, default=0.25)
    parser.add_argument("--memory_dir", type=Path, default=None)
    parser.add_argument("--cartridge_bank", type=Path, default=None)
    parser.add_argument("--memory_alpha", type=float, default=0.12)
    parser.add_argument("--calm_logit_fusion", action="store_true")
    parser.add_argument("--elastic_loops", type=str, default="2,3,4")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6.0e-5)
    parser.add_argument("--max_trainable_plastic_experts", type=int, default=8)
    parser.add_argument("--freeze_embeddings", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--nvfp4_frozen_logic_experts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_8bit_base", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grad_ckpt_mode", type=str, choices=["none", "moe", "half", "full"], default="full")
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

    try:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_junkie_v2_from_checkpoint(
        ckpt,
        device=(torch.device("cpu") if (args.nvfp4_frozen_logic_experts and device.type == "cuda") else device),
        dtype=load_dtype,
        low_cpu_mem=True,
    )
    del ckpt
    gc.collect()
    if args.nvfp4_frozen_logic_experts and device.type == "cuda":
        packed, f_params = _pack_frozen_experts_nvfp4(model, device, max_trainable_plastic=int(args.max_trainable_plastic_experts))
        print(f"[NVFP4 Pack] packed={packed} frozen experts ({f_params / 1e6:.1f}M params)", flush=True)
    model = model.to(device)
    if hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing(args.grad_ckpt_mode)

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

    chat_all = _load_chat_conversations(args.chat_jsonl)
    if len(chat_all) < 10:
        raise RuntimeError(f"Too few chat rows in {args.chat_jsonl}: {len(chat_all)}")
    random.shuffle(chat_all)
    n_val = min(256, max(4, len(chat_all) // 50))
    val_pool = chat_all[:n_val]
    train_chat_pool = chat_all[n_val:]
    reasoning_pool = _load_reasoning_as_chat(args.reasoning_jsonl)
    print(f"[ChatSFT] train_chat={len(train_chat_pool):,} val_chat={len(val_pool):,} reasoning_replay={len(reasoning_pool):,}", flush=True)

    _configure_trainable_params(
        model,
        max_plastic_experts=int(args.max_trainable_plastic_experts),
        freeze_embeddings=bool(args.freeze_embeddings),
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = CentroidSteerOptimizer(
        trainable,
        lr=float(args.lr),
        weight_decay=0.01,
        use_muon=True,
        use_triangular_core=True,
        surprise_orth_blend=True,
        use_8bit_base=bool(args.use_8bit_base),
    )

    loop_choices = _parse_loop_choices(args.elastic_loops)
    best_val = float("inf")
    t0 = time.perf_counter()
    history: list[dict[str, float]] = []

    sample_prompts = [
        "Hey! Who are you?",
        "Give me exactly 2 short bullet points on why math verification helps reasoning.",
        "If I buy 7 notebooks at $12 each, what is the total?",
    ]

    for step in range(1, int(args.steps) + 1):
        model.train()
        optimizer.zero_grad()
        step_loss = 0.0
        for _acc in range(max(1, int(args.grad_accum))):
            use_reason = bool(reasoning_pool and random.random() < float(args.reasoning_ratio))
            pool = reasoning_pool if use_reason else train_chat_pool
            x, y = _prepare_batch(tok, pool, batch_size=int(args.batch_size), seq_len=int(args.seq_len), vocab_lim=vocab_lim, device=device)
            t_loops = random.choice(loop_choices)
            with ctx_fn():
                out = model(
                    x,
                    num_loops=int(t_loops),
                    return_dict=True,
                    return_coda_hidden=True,
                    memory=engram_mem,
                    cartridge_bank=cart_bank,
                    memory_alpha=float(args.memory_alpha),
                    enable_calm_logit_fusion=bool(args.calm_logit_fusion),
                )
                if getattr(out, "coda_hidden", None) is not None:
                    loss = chunked_cross_entropy_from_hidden(out.coda_hidden, model.lm_head, y)
                else:
                    loss = F.cross_entropy(out.logits.float().reshape(-1, out.logits.size(-1)), y.reshape(-1), ignore_index=-100)
                (loss / float(max(1, int(args.grad_accum)))).backward()
                step_loss += float(loss.detach().item()) / float(max(1, int(args.grad_accum)))

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        if step == 1 or step % 10 == 0 or step % int(args.eval_every) == 0 or step == int(args.steps):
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
                    _atomic_torch_save(
                        {
                            "model_state_dict": _export_standard_state_dict(model),
                            "model_config": dict(model.config.__dict__),
                            "stage": "junkie_v4_chat_sft",
                            "step": step,
                            "val_loss": best_val,
                        },
                        out_dir / "junkie_v4_chat_best.pt",
                    )
                    print(f"[ChatSFT {step}/{args.steps}] NEW BEST chat_val={best_val:.4f}", flush=True)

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

            dt = time.perf_counter() - t0
            history.append({"step": float(step), "loss": step_loss, "val_loss": float(val_loss if val_loss is not None else best_val)})
            print(f"[ChatSFT {step}/{args.steps}] loss={step_loss:.4f} best_val={best_val:.4f} dt={dt:.1f}s", flush=True)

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
    summary = {"steps": int(args.steps), "best_val": best_val, "history": history}
    _atomic_write_json(out_dir / "chat_sft_metrics.json", summary)
    return summary


if __name__ == "__main__":
    main()

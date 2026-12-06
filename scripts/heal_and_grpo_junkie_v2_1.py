#!/usr/bin/env python3
"""Full-Stack Healing + Verifiable GRPO RL post-training for Junkie v2.1."""

from __future__ import annotations

import argparse
import contextlib
import gc
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evolve_junkie_v2 import (  # noqa: E402
    _atomic_json_dump,
    _atomic_torch_save,
    _export_standard_state_dict,
    _pack_logic_experts_nvfp4,
)

from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.data.dynamic_tokenizer import DynamicTokenizer  # noqa: E402
from lucid_machines.inference import build_junkie_v2_from_checkpoint  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.model.engram_memory import HashEngramMemory  # noqa: E402
from lucid_machines.model.junkie_v2 import JunkieV2Transformer  # noqa: E402
from lucid_machines.model.moe import MoE_FFN  # noqa: E402
from lucid_machines.optim.centroid import CentroidSteerOptimizer  # noqa: E402
from lucid_machines.recipes import build_precision_context  # noqa: E402
from lucid_machines.runtime.capabilities import PrecisionCapabilities  # noqa: E402
from lucid_machines.runtime.streaming import enable_layer_streaming  # noqa: E402
from lucid_machines.trainer.finetune import LoRALayer  # noqa: E402
from lucid_machines.trainer.grpo import GRPOHarnessTrainer, default_verifiable_task_bank  # noqa: E402


class _ShardBatchSampler:
    """Zero-RAM memmap batch sampler over sharded uint16 datasets."""

    def __init__(self, shard_dirs: list[Path], seq_len: int, vocab_size: int, seed: int = 42) -> None:
        self.seq_len = int(seq_len)
        self.vocab_size = int(vocab_size)
        self.rng = random.Random(seed)
        self.shards: list[Path] = []
        for d in shard_dirs:
            if d.is_dir():
                self.shards.extend(sorted(d.glob("shard_*.bin")))
        self.mmaps: dict[Path, np.memmap] = {}

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.shards:
            tokens = torch.randint(0, self.vocab_size, (batch_size, self.seq_len + 1), device=device, dtype=torch.long)
            return tokens[:, :-1], tokens[:, 1:]
        rows = []
        for _ in range(batch_size):
            path = self.rng.choice(self.shards)
            arr = self.mmaps.get(path)
            if arr is None:
                arr = np.memmap(path, dtype=np.uint16, mode="r")
                self.mmaps[path] = arr
            max_start = max(1, len(arr) - (self.seq_len + 1))
            start = self.rng.randint(0, max_start - 1)
            seg = torch.from_numpy(np.array(arr[start : start + self.seq_len + 1], dtype=np.int64))
            rows.append(seg.clamp(min=0, max=self.vocab_size - 1))
        batch = torch.stack(rows, dim=0).to(device=device)
        return batch[:, :-1], batch[:, 1:]


def _attach_attention_lora(model: JunkieV2Transformer, rank: int = 8, alpha: float = 16.0) -> list[tuple[nn.Module, str]]:
    """Wrap Prelude & Coda GLA/SDPA projections in fast LoRA layers for zero-copy GRPO RL."""
    wrapped: list[tuple[nn.Module, str]] = []
    for p in model.parameters():
        p.requires_grad_(False)
    for blk in (*model.prelude, *model.coda):
        gla = blk.attn.gla
        for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            sub = getattr(gla, proj_name, None)
            if isinstance(sub, nn.Linear):
                lora_mod = LoRALayer(sub, rank=rank, alpha=alpha, dropout=0.0)
                setattr(gla, proj_name, lora_mod)
                wrapped.append((gla, proj_name))
    return wrapped


def _merge_and_unwrap_lora(wrapped: list[tuple[nn.Module, str]]) -> None:
    """Merge trained LoRA adapters into base linear weights and restore raw nn.Linear modules."""
    for parent, attr_name in wrapped:
        mod = getattr(parent, attr_name, None)
        if isinstance(mod, LoRALayer):
            mod.merge()
            setattr(parent, attr_name, mod.original_layer)


def main() -> None:
    parser = argparse.ArgumentParser(description="Heal upgraded Junkie v2.1 weights and run verifiable GRPO RL.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("checkpoints/junkie_v2_1_upgraded"))
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--dynamic_vocab_rules", type=Path, default=None)
    parser.add_argument("--compress_mode", type=str, default="order_pool")
    parser.add_argument("--memory_dir", type=Path, default=None)
    parser.add_argument("--memory_alpha", type=float, default=0.12)
    parser.add_argument(
        "--shard_dirs",
        type=str,
        default="data/junkie_reasoning_2026,data/junkie_knowledge_2026",
    )
    parser.add_argument("--heal_steps", type=int, default=400)
    parser.add_argument("--grpo_steps", type=int, default=12)
    parser.add_argument("--grpo_group_size", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--start_coda_alpha", type=float, default=0.25)
    parser.add_argument("--end_coda_alpha", type=float, default=1.0)
    parser.add_argument("--nvfp4_frozen_logic_experts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--layer_streaming", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        set_turbo_mode(True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    caps = PrecisionCapabilities.detect(device)
    print(
        f"[Junkie v2.1 Stack] device={device} SM={caps.compute_capability[0]}.{caps.compute_capability[1]} "
        f"bf16={caps.bf16_supported} fp4={caps.fp4_gemm} nvfp4_frozen={args.nvfp4_frozen_logic_experts} "
        f"turbo={device.type == 'cuda'} bf16_sr=True triangular_core=True muon=True",
        flush=True,
    )

    try:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    load_dtype = torch.bfloat16 if (device.type == "cuda" and caps.bf16_supported) else torch.float32
    model = build_junkie_v2_from_checkpoint(
        ckpt,
        device=(torch.device("cpu") if args.nvfp4_frozen_logic_experts else device),
        dtype=load_dtype,
        low_cpu_mem=True,
    )
    del ckpt
    gc.collect()

    if args.nvfp4_frozen_logic_experts and device.type == "cuda":
        _pack_logic_experts_nvfp4(model, device, hadamard=False)
        for blk in model.loop_core:
            if isinstance(blk.ffn, MoE_FFN):
                blk.ffn.freeze_logic_experts(freeze_router=False)
    model = model.to(device)
    if hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing(True, mode="full")

    tokenizer = load_tokenizer(args.tokenizer_path) if args.tokenizer_path.is_file() else None
    dyn_tok: Optional[DynamicTokenizer] = None
    if args.dynamic_vocab_rules is not None and Path(args.dynamic_vocab_rules).is_file() and tokenizer is not None:
        dyn_tok = DynamicTokenizer.load_rules(args.dynamic_vocab_rules, base_tokenizer=tokenizer)

    engram_mem: Optional[HashEngramMemory] = None
    if args.memory_dir is not None and (args.memory_dir / "memory_meta.json").is_file():
        engram_mem = HashEngramMemory.load(args.memory_dir)

    optimizer = CentroidSteerOptimizer(
        model,
        lr=args.lr,
        use_muon=True,
        use_triangular_core=True,
        use_8bit_base=(device.type == "cuda"),
        surprise_orth_blend=True,
        transport_drift_clip=1.0,
    )
    if args.layer_streaming and device.type == "cuda":
        enable_layer_streaming(
            model,
            device=device,
            resident_gpu_layers=2,
            optimizer=optimizer,
            activation_checkpointing=True,
        )

    shard_dirs = [Path(p.strip()) for p in args.shard_dirs.split(",") if p.strip()]
    sampler = _ShardBatchSampler(shard_dirs, seq_len=args.seq_len, vocab_size=model.vocab_size, seed=args.seed)
    amp_ctx = (lambda: build_precision_context(device, precision="bf16")) if device.type == "cuda" else contextlib.nullcontext

    model.train()
    best_loss = float("inf")
    heal_log: list[dict[str, Any]] = []
    anneal_steps = max(1, int(round(0.75 * max(1, args.heal_steps))))
    t0 = time.time()

    for step in range(1, max(0, args.heal_steps) + 1):
        frac = min(1.0, float(step - 1) / float(anneal_steps))
        cur_alpha = float(args.start_coda_alpha) + frac * (float(args.end_coda_alpha) - float(args.start_coda_alpha))
        model.set_coda_sdpa_alpha(cur_alpha)

        # Cosine LR decay with 5% warmup
        warmup = max(1, int(0.05 * args.heal_steps))
        if step <= warmup:
            cur_lr = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.heal_steps - warmup)
            cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        optimizer.set_lr(cur_lr)

        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        for _ in range(max(1, args.grad_accum)):
            inp, tgt = sampler.sample_batch(args.batch_size, device=device)
            with amp_ctx():
                out = model(
                    inp,
                    num_loops=2,
                    adaptive_halt=False,
                    return_dict=True,
                    update_stats=True,
                    compute_jev_loss=True,
                    targets=tgt,
                    use_chunked_ce=True,
                    ce_chunk_size=1024,
                    memory=engram_mem,
                    memory_alpha=args.memory_alpha,
                    dynamic_tokenizer=dyn_tok,
                    compress_mode=args.compress_mode,
                )
                micro_loss = out.lm_loss + (0.05 * out.jev_loss if out.jev_loss is not None else 0.0)
            scaled = micro_loss / float(max(1, args.grad_accum))
            scaled.backward()
            step_loss_sum += float(micro_loss.detach().item())

        avg_loss = step_loss_sum / float(max(1, args.grad_accum))
        if math.isfinite(avg_loss):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if avg_loss < best_loss:
                best_loss = avg_loss
        else:
            optimizer.zero_grad(set_to_none=True)

        if step == 1 or step % 10 == 0 or step == args.heal_steps:
            rec = {
                "step": step,
                "loss": round(avg_loss, 4),
                "best_loss": round(best_loss, 4),
                "coda_sdpa_alpha": round(cur_alpha, 3),
                "lr": round(cur_lr, 7),
                "elapsed_s": round(time.time() - t0, 1),
            }
            heal_log.append(rec)
            print(f"[Heal {step}/{args.heal_steps}] loss={avg_loss:.4f} best={best_loss:.4f} coda_alpha={cur_alpha:.3f} lr={cur_lr:.2e}", flush=True)

    # Free healing optimizer states cleanly before verifiable GRPO RL phase
    del optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    grpo_log: list[dict[str, Any]] = []
    if args.grpo_steps > 0 and tokenizer is not None:
        orig_default_loops = model.config.default_loops
        model.config.default_loops = 2
        wrapped = _attach_attention_lora(model, rank=8, alpha=16.0)
        grpo_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5)
        tasks = default_verifiable_task_bank()
        trainer = GRPOHarnessTrainer(
            model=model,
            optimizer=grpo_opt,
            tokenizer=tokenizer,
            tasks=tasks,
            device=device,
            output_dir=out_dir / "grpo_traces",
            group_size=args.grpo_group_size,
            max_new_tokens=48,
        )
        for g_step in range(1, args.grpo_steps + 1):
            task = tasks[(g_step - 1) % len(tasks)]
            try:
                metrics = trainer.train_step(task)
                grpo_log.append({"step": g_step, "task": task.task_id, **metrics})
                print(f"[GRPO {g_step}/{args.grpo_steps}] task={task.task_id} reward={metrics.get('mean_reward', 0.0):.3f} loss={metrics.get('loss', 0.0):.4f}", flush=True)
            except Exception as exc:
                print(f"[GRPO {g_step}] skipped ({exc})", flush=True)
        _merge_and_unwrap_lora(wrapped)
        model.config.default_loops = orig_default_loops
        del grpo_opt, trainer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Export clean BF16 standard checkpoint (dequantizing NVFP4Linear cleanly if used)
    model.set_coda_sdpa_alpha(args.end_coda_alpha)
    clean_sd = _export_standard_state_dict(model) if args.nvfp4_frozen_logic_experts else model.state_dict()
    save_path = out_dir / "healed_best.pt"
    _atomic_torch_save(
        {
            "model_state_dict": clean_sd,
            "model_config": dict(model.config.__dict__),
            "heal_best_loss": best_loss,
            "grpo_steps": len(grpo_log),
        },
        save_path,
    )
    _atomic_json_dump(
        {"heal_steps": heal_log, "grpo_steps": grpo_log, "best_loss": best_loss},
        out_dir / "heal_telemetry.json",
    )
    print(f"Saved healed Junkie v2.1 checkpoint to: {save_path}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""100% Original Self-Play RLVR + Tool-Integrated Reasoning trainer for Junkie v4."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evolve_junkie_v2 import _atomic_torch_save, _atomic_write_json, _export_standard_state_dict  # noqa: E402
from heal_and_grpo_junkie_v2_1 import _configure_trainable_params, _pack_frozen_experts_nvfp4  # noqa: E402

from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.data.chat_format import format_conversation  # noqa: E402
from lucid_machines.inference import build_junkie_v2_from_checkpoint  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.model.engram_memory import HashEngramMemory  # noqa: E402
from lucid_machines.model.memory_cpu import DeltaNetCartridgeBank  # noqa: E402
from lucid_machines.optim.centroid import CentroidSteerOptimizer  # noqa: E402
from lucid_machines.runtime.capabilities import PrecisionCapabilities  # noqa: E402
from lucid_machines.trainer.grpo import VerifiableTask  # noqa: E402
from lucid_machines.trainer.rlvr_selfplay import (  # noqa: E402
    ProgrammaticOriginalTaskGenerator,
    SelfBootstrappingRLVRTrainer,
)
from lucid_machines.trainer.tool_reasoning import extract_final_answer  # noqa: E402


def _load_gsm8k_train_tasks(path: Optional[Path], limit: int) -> list[VerifiableTask]:
    if path is None or not Path(path).is_file():
        return []
    tasks: list[VerifiableTask] = []
    with Path(path).open(encoding="utf-8") as fp:
        for idx, line in enumerate(fp):
            if len(tasks) >= int(limit):
                break
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if str(obj.get("source", "")).startswith("openai/gsm8k"):
                split_val = str(obj.get("split") or "").strip().lower()
                if split_val and split_val != "train":
                    continue
                ans = obj.get("gold_answer") or extract_final_answer(str(obj.get("target") or ""))
                prompt = str(obj.get("prompt") or obj.get("question") or "").strip()
                if prompt and ans is not None and str(ans).strip():
                    tasks.append(
                        VerifiableTask(
                            task_id=f"gsm8k_train_{idx}",
                            category="math",
                            prompt=format_conversation(
                                [
                                    {
                                        "role": "user",
                                        "content": f"{prompt}\nUse <calc>...</calc> if helpful and put your final integer in \\boxed{{...}}.",
                                    }
                                ],
                                add_generation_prompt=True,
                            ),
                            expected=str(ans).strip(),
                        )
                    )
    return tasks


def main() -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Junkie v4 100% Original Self-Play RLVR trainer.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("checkpoints/junkie_v4_original"))
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--memory_dir", type=Path, default=None)
    parser.add_argument("--cartridge_bank", type=Path, default=None)
    parser.add_argument("--memory_alpha", type=float, default=0.12)
    parser.add_argument("--calm_logit_fusion", action="store_true")
    parser.add_argument("--gsm8k_train_jsonl", type=Path, default=None, help="Optional train-split-only SFT/math JSONL")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--num_programmatic_tasks", type=int, default=120)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("--lr", type=float, default=3.0e-5)
    parser.add_argument("--kl_coef", type=float, default=0.04)
    parser.add_argument("--rft_every", type=int, default=4)
    parser.add_argument("--use_tir", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--curriculum", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max_trainable_plastic_experts", type=int, default=8)
    parser.add_argument("--freeze_embeddings", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--nvfp4_frozen_logic_experts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_8bit_base", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--centroid_rank", type=int, default=64)
    parser.add_argument("--disable_nvme_sync_in_train", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grad_ckpt_mode", type=str, choices=["none", "moe", "half", "full"], default="full")
    parser.add_argument("--jev_lambda_sphere", type=float, default=0.0, help="Hyperspherical sliced dispersion weight in JEVObjective")
    parser.add_argument("--jev_loop_foresight_weight", type=float, default=0.0, help="Loop-foresight JEV weight (Loop 1 -> final loop)")
    parser.add_argument("--pointer_copy_aux_weight", type=float, default=0.0, help="Auxiliary causal pointer-attention loss weight during RFT")
    parser.add_argument("--pointer_copy_gate_weight", type=float, default=0.0, help="2-gram exact-span copy-gate supervision weight during RFT")
    parser.add_argument("--freeze_pointer_copy", action="store_true", help="Freeze PointerCopyHead during RLVR instead of keeping it FP32 trainable")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume_from",
        type=Path,
        default=None,
        help="Resumable junkie_v4_rlvr_latest.pt; restores weights and step counter",
    )
    parser.add_argument("--save_every", type=int, default=25, help="Write junkie_v4_rlvr_latest.pt every N steps")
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
    load_dtype = torch.bfloat16 if (device.type == "cuda" and caps.bf16_supported) else torch.float32
    print(
        f"[Junkie v4 SelfPlay RLVR] device={device} SM={caps.compute_capability[0]}.{caps.compute_capability[1]} "
        f"bf16={caps.bf16_supported} fp4={caps.fp4_gemm} use_tir={args.use_tir}",
        flush=True,
    )

    resume_ckpt: Optional[dict[str, Any]] = None
    start_step = 0
    verified_traces_seed = 0
    source_ckpt = Path(args.checkpoint)
    if args.resume_from is not None and Path(args.resume_from).is_file():
        try:
            resume_ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=True)
        except Exception:
            resume_ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        start_step = int(resume_ckpt.get("rlvr_step", 0) or 0)
        verified_traces_seed = int(resume_ckpt.get("verified_traces", 0) or 0)
        source_ckpt = Path(args.resume_from)
        print(
            f"[Junkie v4 SelfPlay RLVR] resuming from {source_ckpt} at step {start_step}/{int(args.steps)} "
            f"(optimizer state is fresh)",
            flush=True,
        )

    try:
        ckpt = torch.load(source_ckpt, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(source_ckpt, map_location="cpu", weights_only=False)

    model = build_junkie_v2_from_checkpoint(
        ckpt,
        device=(torch.device("cpu") if (args.nvfp4_frozen_logic_experts and device.type == "cuda") else device),
        dtype=load_dtype,
        low_cpu_mem=True,
    )
    del ckpt
    gc.collect()

    if args.nvfp4_frozen_logic_experts and device.type == "cuda":
        packed, f_params = _pack_frozen_experts_nvfp4(
            model, device, max_trainable_plastic=int(args.max_trainable_plastic_experts)
        )
        print(f"[NVFP4 Pack] packed={packed} frozen experts ({f_params / 1e6:.1f}M params)", flush=True)
    model = model.to(device)
    if hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing(
            str(args.grad_ckpt_mode).lower() != "none",
            mode=str(args.grad_ckpt_mode),
        )
    model.config.jev_lambda_sphere = float(args.jev_lambda_sphere)
    if hasattr(model, "jev_objective"):
        model.jev_objective.lambda_sphere = float(args.jev_lambda_sphere)
    model.config.jev_loop_foresight_weight = float(args.jev_loop_foresight_weight)
    model.config.pointer_copy_aux_weight = float(args.pointer_copy_aux_weight)
    model.config.pointer_copy_gate_weight = float(args.pointer_copy_gate_weight)

    tok = load_tokenizer(args.tokenizer_path)
    engram_mem = (
        HashEngramMemory.load(args.memory_dir)
        if args.memory_dir is not None and (Path(args.memory_dir) / "memory_meta.json").is_file()
        else None
    )
    if engram_mem is not None and args.disable_nvme_sync_in_train:
        engram_mem.semantic_index = None
        engram_mem.suffix_memory = None
        print("[Junkie v4 RLVR] Disabled NVMe semantic/suffix CPU-sync during training (WDDM guard)", flush=True)
    cart_bank = (
        DeltaNetCartridgeBank.load(args.cartridge_bank)
        if args.cartridge_bank is not None and (Path(args.cartridge_bank) / "bank_meta.json").is_file()
        else None
    )

    _configure_trainable_params(
        model,
        max_plastic_experts=int(args.max_trainable_plastic_experts),
        freeze_embeddings=bool(args.freeze_embeddings),
    )
    param_roles: dict[str, str] = {}
    ptr_head = getattr(model, "pointer_copy_head", None)
    if ptr_head is not None:
        ptr_head.to(device=device, dtype=torch.float32)
        ptr_trainable = not bool(args.freeze_pointer_copy)
        for name, param in ptr_head.named_parameters():
            param.requires_grad_(ptr_trainable)
            if ptr_trainable:
                param_roles[f"pointer_copy_head.{name}"] = "base"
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
    print(
        f"[Junkie v4 RLVR] CentroidSteerOptimizer groups: expert_subspace={len(optimizer.layer_groups)} "
        f"muon={len(optimizer.muon_params)} base_8bit={len(optimizer.non_expert_params)} rank={args.centroid_rank}",
        flush=True,
    )

    gen = ProgrammaticOriginalTaskGenerator(seed=int(args.seed))
    gsm_tasks = _load_gsm8k_train_tasks(args.gsm8k_train_jsonl, limit=max(0, int(args.num_programmatic_tasks) // 3))
    if bool(args.curriculum):
        tasks = gen.generate_curriculum_tasks(int(args.num_programmatic_tasks))
        # Weave GSM8K train tasks into the medium/hard second half of the curriculum
        mid_idx = len(tasks) // 3
        tail = tasks[mid_idx:] + gsm_tasks
        random.shuffle(tail)
        tasks = tasks[:mid_idx] + tail
    else:
        tasks = gen.generate_mixed_tasks(int(args.num_programmatic_tasks))
        tasks.extend(gsm_tasks)
        random.shuffle(tasks)
    # Keep the task stream identical to an uninterrupted run after a resume.
    offset = start_step % max(1, len(tasks))
    if offset:
        tasks = tasks[offset:] + tasks[:offset]

    trainer = SelfBootstrappingRLVRTrainer(
        model=model,
        optimizer=optimizer,
        tokenizer=tok,
        device=device,
        output_dir=out_dir,
        memory=engram_mem,
        cartridge_bank=cart_bank,
        memory_alpha=float(args.memory_alpha),
        enable_calm_logit_fusion=bool(args.calm_logit_fusion),
        group_size=int(args.group_size),
        max_new_tokens=int(args.max_new_tokens),
        kl_coef=float(args.kl_coef),
        rft_every=int(args.rft_every),
        use_tir=bool(args.use_tir),
    )

    def _checkpoint(reason: str, step: int, verified: int, extra: Optional[dict[str, Any]] = None) -> None:
        payload = {
            "model_state_dict": _export_standard_state_dict(model),
            "model_config": dict(model.config.__dict__),
            "stage": "junkie_v4_original_rlvr",
            "steps": int(args.steps),
            "rlvr_step": int(step),
            "verified_traces": int(verified),
            "resume_reason": reason,
        }
        if extra:
            payload.update(extra)
        if reason == "periodic":
            print(f"[Junkie v4] Periodic checkpoint at step {step} -> {out_dir / 'junkie_v4_rlvr_latest.pt'}", flush=True)
        _atomic_torch_save(payload, out_dir / "junkie_v4_rlvr_latest.pt")

    def _save_periodic(state: dict[str, Any]) -> None:
        _checkpoint(
            "periodic",
            int(state.get("rlvr_step", 0)),
            int(state.get("verified_traces", 0)),
            {"history": state.get("history", [])[-20:]},
        )

    remaining_steps = max(0, int(args.steps) - start_step)
    if remaining_steps == 0:
        summary = {
            "steps": int(args.steps),
            "verified_traces": verified_traces_seed,
            "replay_path": str(out_dir / "verified_replay.sqlite"),
            "final_mean_reward": 0.0,
            "history": [],
        }
        print("[Junkie v4] RLVR already complete; re-writing final artefacts", flush=True)
    else:
        summary = trainer.train(
            remaining_steps,
            tasks,
            start_step=start_step,
            checkpoint_every=max(1, int(args.save_every)),
            checkpoint_fn=_save_periodic,
        )
        summary["steps"] = int(args.steps)

    final_payload = {
        "model_state_dict": _export_standard_state_dict(model),
        "model_config": dict(model.config.__dict__),
        "stage": "junkie_v4_original_rlvr",
        "steps": int(args.steps),
        "verified_traces": int(summary["verified_traces"]),
    }
    best_path = out_dir / "junkie_v4_best.pt"
    final_path = out_dir / "junkie_v4_final.pt"
    _atomic_torch_save(final_payload, best_path)
    if final_path.exists() or final_path.is_symlink():
        final_path.unlink(missing_ok=True)
    try:
        os.link(best_path, final_path)
    except OSError:
        final_tmp = final_path.with_suffix(final_path.suffix + ".tmp")
        try:
            for attempt in range(3):
                try:
                    shutil.copyfile(best_path, final_tmp)
                    os.replace(final_tmp, final_path)
                    break
                except OSError:
                    if attempt >= 2:
                        raise
                    time.sleep(1.0)
        except BaseException:
            if final_tmp.exists():
                try:
                    final_tmp.unlink()
                except OSError:
                    pass
            raise
    latest = out_dir / "junkie_v4_rlvr_latest.pt"
    if latest.is_file():
        latest.unlink(missing_ok=True)
    _atomic_write_json(summary, out_dir / "rlvr_run_summary.json")
    print(f"[Junkie v4] Saved checkpoint -> {out_dir / 'junkie_v4_best.pt'}", flush=True)
    return summary


if __name__ == "__main__":
    main()

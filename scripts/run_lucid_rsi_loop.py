#!/usr/bin/env python3
"""Closed-Loop Generational Recursive Self-Improvement (RSI) Orchestrator for Lucid Machines.

Chains:
1. Auto-calibrated difficulty frontier task generation (math, Python, open-book copying, GSM8K train).
2. Verifiable self-play RLVR rollouts + sandboxed TIR execution (``SelfBootstrappingRLVRTrainer``).
3. Persistent ``VerifiedReplayBuffer`` + ``SleepConsolidationEngine`` loop compilation (T=4 -> T=2).
4. Optional dormant-neuron recycling (when non-NVFP4 plastic experts are trainable).
5. Strict held-out Anchor Loss + Frontier Pass-Rate evaluation gate with automatic CPU rollback.
"""

from __future__ import annotations

import argparse
import gc
import os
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
from heal_and_grpo_junkie_v2_1 import _configure_trainable_params, _pack_frozen_experts_nvfp4  # noqa: E402
from train_junkie_v4_rlvr import _load_gsm8k_train_tasks  # noqa: E402

from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.data.chat_format import format_conversation  # noqa: E402
from lucid_machines.inference import build_junkie_v2_from_checkpoint  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.model.engram_memory import HashEngramMemory  # noqa: E402
from lucid_machines.model.junkie_surgery import recycle_dormant_neurons  # noqa: E402
from lucid_machines.model.memory_cpu import DeltaNetCartridgeBank  # noqa: E402
from lucid_machines.optim.centroid import CentroidSteerOptimizer  # noqa: E402
from lucid_machines.runtime.capabilities import PrecisionCapabilities  # noqa: E402
from lucid_machines.trainer.grpo import VerifiableTask, verify_rollout  # noqa: E402
from lucid_machines.trainer.junkie_evolution import SleepConsolidationEngine  # noqa: E402
from lucid_machines.trainer.rlvr_selfplay import (  # noqa: E402
    ProgrammaticOriginalTaskGenerator,
    SelfBootstrappingRLVRTrainer,
)
from lucid_machines.trainer.tool_reasoning import ToolIntegratedReasoningEngine  # noqa: E402

_DEFAULT_ANCHOR_TEXTS: tuple[str, ...] = (
    "In numerical linear algebra, orthogonal transformations preserve the Euclidean norm of vectors and improve conditioning.",
    "Photosynthesis converts light energy into chemical energy inside chloroplasts using chlorophyll pigments.",
    "Supporting Record: Station Helios-9 operates in Oslo using niobium superconductors.\nQuestion: Where is Station Helios-9?\nAnswer: Oslo.",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
    "When evaluating a scientific claim, verify the assumptions, check boundary conditions, and test against reproducible evidence.",
    "A fixed-point recurrent network refines latent representations across multiple depth passes until state deltas converge.",
)


def snapshot_trainable_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Copy trainable parameter weights to CPU RAM without inflating GPU VRAM."""
    snap: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                snap[name] = param.detach().to("cpu", copy=True)
    return snap


def restore_trainable_cpu(model: torch.nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
    """Restore trainable parameters in-place from a CPU snapshot."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in snapshot:
                param.copy_(snapshot[name].to(device=param.device, dtype=param.dtype))


def select_next_difficulty(
    cur_difficulty: int,
    pass_rate: float,
    *,
    min_diff: int = 1,
    max_diff: int = 4,
) -> int:
    """Adjust frontier difficulty to stay inside the [0.15, 0.60) learning sweet spot."""
    lo = int(min_diff)
    hi = max(lo, int(max_diff))
    d = max(lo, min(hi, int(cur_difficulty)))
    p = float(pass_rate)
    if p >= 0.60 and d < hi:
        return d + 1
    if p < 0.15 and d > lo:
        return d - 1
    return d


def compute_flip_counts(before: list[bool], after: list[bool]) -> dict[str, int]:
    """Count per-item behavioral flips between before/after evaluation passes."""
    wrong_to_right = 0
    right_to_wrong = 0
    unchanged_right = 0
    unchanged_wrong = 0
    for b_ok, a_ok in zip(before, after):
        if not b_ok and a_ok:
            wrong_to_right += 1
        elif b_ok and not a_ok:
            right_to_wrong += 1
        elif b_ok and a_ok:
            unchanged_right += 1
        else:
            unchanged_wrong += 1
    return {
        "wrong_to_right": int(wrong_to_right),
        "right_to_wrong": int(right_to_wrong),
        "net_flips": int(wrong_to_right - right_to_wrong),
        "unchanged_right": int(unchanged_right),
        "unchanged_wrong": int(unchanged_wrong),
    }


def evaluate_rsi_gate(
    anchor_before: float,
    anchor_after: float,
    frontier_before: float,
    frontier_after: float,
    verified_gained: int,
    *,
    max_anchor_regression: float = 0.05,
) -> tuple[bool, str]:
    """Accept generation only if held-out anchor holds and frontier / verified capability improves."""
    anchor_delta = float(anchor_after) - float(anchor_before)
    if anchor_delta > float(max_anchor_regression):
        return False, f"anchor_regressed({anchor_delta:+.4f}>{float(max_anchor_regression):.4f})"
    if float(frontier_after) > float(frontier_before):
        return True, f"frontier_improved({float(frontier_before):.3f}->{float(frontier_after):.3f})"
    if (
        float(frontier_after) == float(frontier_before)
        and int(verified_gained) > 0
        and anchor_delta <= 1e-4
    ):
        return True, f"verified_gained({int(verified_gained)})_anchor_stable({anchor_delta:+.4f})"
    return False, f"no_frontier_gain({float(frontier_before):.3f}->{float(frontier_after):.3f})"


def _encode_text_ids(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        out = tokenizer.encode(text)
        if isinstance(out, dict):
            ids = out.get("input_ids", [])
        elif hasattr(out, "ids"):
            ids = list(out.ids)
        else:
            ids = list(out)
        return [int(x) for x in ids]
    return [int(b) for b in text.encode("utf-8", errors="ignore")]


def _decode_token_ids(tokenizer: Any, ids: list[int]) -> str:
    if hasattr(tokenizer, "decode"):
        try:
            return str(tokenizer.decode(ids, skip_special_tokens=True))
        except TypeError:
            return str(tokenizer.decode(ids))
    return bytes([int(x) % 256 for x in ids]).decode("utf-8", errors="ignore")


def _get_vocab_limit(model: torch.nn.Module) -> int:
    vocab = int(getattr(model, "vocab_size", 0) or 0)
    if vocab <= 0 and hasattr(model, "config"):
        vocab = int(getattr(model.config, "vocab_size", 0) or 0)
    return max(1, vocab)


def build_frontier_tasks(
    difficulty: int,
    n_tasks: int,
    *,
    seed: int = 42,
    gsm8k_tasks: Optional[list[VerifiableTask]] = None,
) -> list[VerifiableTask]:
    """Build difficulty-calibrated verifiable tasks across math, Python, and open-book copying."""
    d = max(1, min(4, int(difficulty)))
    n = max(1, int(n_tasks))
    gen = ProgrammaticOriginalTaskGenerator(seed=int(seed))

    if d == 1:
        easy_math = [t for idx, t in enumerate(gen.generate_math_tasks(max(6, n * 2))) if (idx % 6) in (0, 1)]
        easy_py = [
            t
            for t in gen.generate_python_tasks(max(4, n))
            if "sum_even_squares" in t.task_id or "digit_sum" in t.task_id
        ]
        easy_ob = gen.generate_open_book_tasks(max(2, n // 3))
        pool = easy_math[: max(1, n // 2)] + easy_ob[: max(1, n // 4)] + easy_py
    elif d == 2:
        pool = gen.generate_curriculum_tasks(n)
    elif d == 3:
        hard_math = [t for idx, t in enumerate(gen.generate_math_tasks(max(6, n * 2))) if (idx % 6) in (2, 3, 5)]
        hard_py = [t for t in gen.generate_python_tasks(max(4, n)) if "sum_even_squares" not in t.task_id]
        ob = gen.generate_open_book_tasks(max(1, n // 5))
        pool = hard_math[: max(1, (n * 3) // 5)] + hard_py[: max(1, n // 3)] + ob
    else:
        hard_math = [t for idx, t in enumerate(gen.generate_math_tasks(max(8, n * 2))) if (idx % 6) in (3, 5)]
        hard_py: list[VerifiableTask] = []
        for idx in range(max(2, n // 3)):
            if idx % 2 == 0:
                hard_py.append(
                    VerifiableTask(
                        task_id=f"rsi_d4_fib_{seed}_{idx}",
                        category="python",
                        prompt=format_conversation(
                            [
                                {
                                    "role": "user",
                                    "content": (
                                        "Write a Python function `fib(n)` returning the n-th Fibonacci number "
                                        "(fib(0)=0, fib(1)=1) inside ```python ... ```."
                                    ),
                                }
                            ],
                            add_generation_prompt=True,
                        ),
                        test_code="if fib(0) != 0 or fib(1) != 1 or fib(10) != 55:\n    raise ValueError('fib failed')",
                    )
                )
            else:
                hard_py.append(
                    VerifiableTask(
                        task_id=f"rsi_d4_is_prime_{seed}_{idx}",
                        category="python",
                        prompt=format_conversation(
                            [
                                {
                                    "role": "user",
                                    "content": (
                                        "Write a Python function `is_prime(n)` returning True iff integer n >= 2 is prime, "
                                        "inside ```python ... ```."
                                    ),
                                }
                            ],
                            add_generation_prompt=True,
                        ),
                        test_code="if is_prime(1) or not is_prime(2) or not is_prime(29) or is_prime(51):\n    raise ValueError('is_prime failed')",
                    )
                )
        pool = hard_math[: max(1, n // 2)] + hard_py

    if gsm8k_tasks and d >= 2:
        take = max(1, min(len(gsm8k_tasks), n // 4))
        rng = random.Random(int(seed) + d * 97)
        pool.extend(rng.sample(gsm8k_tasks, take))

    if len(pool) < n:
        pool.extend(gen.generate_mixed_tasks(n - len(pool)))
    rng_shuffle = random.Random(int(seed) + d * 31)
    rng_shuffle.shuffle(pool)
    return pool[:n]


@torch.no_grad()
def evaluate_anchor_loss(
    model: torch.nn.Module,
    tokenizer: Any,
    anchor_texts: tuple[str, ...] | list[str],
    device: torch.device,
    *,
    max_len: int = 192,
) -> float:
    """Measure deterministic cross-entropy over held-out anchor texts."""
    was_training = model.training
    model.eval()
    vocab_lim = _get_vocab_limit(model)
    losses: list[float] = []
    try:
        for text in anchor_texts:
            ids = [x % vocab_lim for x in _encode_text_ids(tokenizer, text)][: max(4, int(max_len))]
            if len(ids) < 3:
                continue
            inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            out = model(
                inp,
                targets=tgt,
                num_loops=2,
                return_dict=True,
                use_chunked_ce=True,
                ce_chunk_size=256,
                compute_jev_loss=False,
            )
            loss_val = getattr(out, "lm_loss", None)
            if loss_val is None:
                logits = out.logits
                loss_val = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1))
            val = float(loss_val.detach().item())
            if val == val:  # finite guard
                losses.append(val)
    finally:
        model.train(was_training)
    return (sum(losses) / max(1, len(losses))) if losses else 0.0


@torch.no_grad()
def evaluate_frontier_tasks(
    model: torch.nn.Module,
    tokenizer: Any,
    tasks: list[VerifiableTask],
    device: torch.device,
    *,
    max_new_tokens: int = 48,
    use_tir: bool = True,
    memory: Optional[Any] = None,
    cartridge_bank: Optional[Any] = None,
    memory_alpha: float = 0.12,
    enable_calm_logit_fusion: bool = False,
    return_per_task: bool = False,
) -> float | tuple[float, list[bool]]:
    """Measure greedy verifiable pass rate on a deterministic held-out frontier suite."""
    if not tasks:
        return (0.0, []) if return_per_task else 0.0
    was_training = model.training
    model.eval()
    vocab_lim = _get_vocab_limit(model)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    passed = 0
    per_task_passed: list[bool] = []
    try:
        tir_engine = (
            ToolIntegratedReasoningEngine(
                model,
                tokenizer,
                device=device,
                memory=memory,
                cartridge_bank=cartridge_bank,
                memory_alpha=float(memory_alpha),
                enable_calm_logit_fusion=bool(enable_calm_logit_fusion),
            )
            if use_tir
            else None
        )
        for task in tasks:
            if tir_engine is not None:
                res = tir_engine.generate(
                    task.prompt,
                    max_new_tokens=int(max_new_tokens),
                    num_loops=2,
                    temperature=0.0,
                )
                reply = str(res.get("text", ""))
            else:
                p_ids = [x % vocab_lim for x in _encode_text_ids(tokenizer, task.prompt)]
                if not p_ids:
                    p_ids = [1]
                cur = torch.tensor([p_ids[-192:]], dtype=torch.long, device=device)
                gen_ids: list[int] = []
                for _ in range(max(1, int(max_new_tokens))):
                    out = model(
                        cur,
                        num_loops=2,
                        return_dict=True,
                        compute_jev_loss=False,
                        memory=memory,
                        cartridge_bank=cartridge_bank,
                        memory_alpha=float(memory_alpha),
                        enable_calm_logit_fusion=bool(enable_calm_logit_fusion),
                    )
                    nxt = int(torch.argmax(out.logits[:, -1, :].float(), dim=-1).item())
                    gen_ids.append(nxt)
                    if eos_id is not None and nxt == int(eos_id):
                        break
                    cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)[:, -256:]
                reply = _decode_token_ids(tokenizer, gen_ids)

            reward, _ = verify_rollout(task, reply, sandbox_timeout=4.0)
            ok = float(reward) >= 0.99
            per_task_passed.append(ok)
            if ok:
                passed += 1
    finally:
        model.train(was_training)
    rate = float(passed) / float(len(tasks))
    return (rate, per_task_passed) if return_per_task else rate


def _build_replay_encode_fn(tokenizer: Any, vocab_lim: int, *, max_len: int = 256):
    def _encode_fn(batch_items: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
        inps: list[list[int]] = []
        tgts: list[list[int]] = []
        for item in batch_items:
            p_ids = [x % vocab_lim for x in _encode_text_ids(tokenizer, str(item["prompt"]))] or [1]
            t_ids = [x % vocab_lim for x in _encode_text_ids(tokenizer, str(item["target"]))] or [1]
            full = (p_ids + t_ids)[: max(8, int(max_len))]
            if len(full) < 2:
                full = [full[0], full[0]]
            p_keep = min(len(p_ids), len(full) - 1)
            inp = full[:-1]
            tgt = ([-100] * max(0, p_keep - 1)) + full[p_keep:]
            if len(tgt) < len(inp):
                tgt = ([-100] * (len(inp) - len(tgt))) + tgt
            tgt = tgt[: len(inp)]
            inps.append(inp)
            tgts.append(tgt)
        max_w = max(len(s) for s in inps)
        bs = len(inps)
        x = torch.zeros((bs, max_w), dtype=torch.long)
        y = torch.full((bs, max_w), -100, dtype=torch.long)
        for bi, (s_in, s_tg) in enumerate(zip(inps, tgts)):
            x[bi, : len(s_in)] = torch.tensor(s_in, dtype=torch.long)
            y[bi, : len(s_tg)] = torch.tensor(s_tg, dtype=torch.long)
        return x, y

    return _encode_fn


def _run_sleep_consolidation_safe(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    replay_buffer: Any,
    tokenizer: Any,
    *,
    steps: int,
    batch_size: int,
    device: torch.device,
    max_anchor_regression: float,
    anchor_eval_fn: Any,
    memory: Optional[Any],
    memory_alpha: float,
) -> dict[str, Any]:
    """Run loop-compilation sleep consolidation while preserving exact frozen-expert requires_grad masks."""
    if int(steps) <= 0 or int(replay_buffer.stats().get("total_entries", 0)) < 2:
        return {"ran": False, "steps": 0, "mean_loss": 0.0}

    vocab_lim = _get_vocab_limit(model)
    encode_fn = _build_replay_encode_fn(tokenizer, vocab_lim)
    req_grad_mask = {name: p.requires_grad for name, p in model.named_parameters()}
    plastic_params = model.plastic_parameters() if hasattr(model, "plastic_parameters") else []
    has_trainable_plastic = any(p.requires_grad for p in plastic_params)

    try:
        if has_trainable_plastic:
            sleep = SleepConsolidationEngine(
                model,
                optimizer,
                replay_buffer,
                max_forgetting_tol=float(max_anchor_regression),
                metric_mode="loss",
            )
            res = sleep.consolidate(
                encode_fn,
                steps=int(steps),
                batch_size=int(batch_size),
                compile_from_loops=4,
                compile_to_loops=2,
                anchor_eval_fn=anchor_eval_fn,
                device=device,
                memory=memory,
                memory_alpha=float(memory_alpha),
            )
            return {"ran": True, "mode": "plastic", **res}

        # Resident NVFP4 mode (all 640 experts frozen): distill loop 4 -> loop 2 into Dense Core.
        was_training = model.training
        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        losses: list[float] = []
        try:
            for _ in range(max(1, int(steps))):
                items = replay_buffer.sample_consolidation_batch(batch_size=int(batch_size))
                if not items:
                    break
                x, y = encode_fn(items)
                x = x.to(device)
                y = y.to(device)
                optimizer.zero_grad()
                out = model(
                    x,
                    num_loops=2,
                    adaptive_halt=False,
                    return_dict=True,
                    update_stats=True,
                    compute_jev_loss=True,
                    targets=y,
                    use_chunked_ce=True,
                    ce_chunk_size=512,
                    memory=memory,
                    memory_alpha=float(memory_alpha),
                )
                loss = getattr(out, "lm_loss", None)
                if loss is None:
                    loss = F.cross_entropy(
                        out.logits.float().reshape(-1, out.logits.size(-1)),
                        y.reshape(-1),
                        ignore_index=-100,
                    )
                if getattr(out, "jev_loss", None) is not None:
                    loss = loss + 0.05 * out.jev_loss
                if hasattr(model, "compute_skill_compilation_loss"):
                    comp = model.compute_skill_compilation_loss(
                        x,
                        teacher_loops=4,
                        student_loops=2,
                        memory=memory,
                        memory_alpha=float(memory_alpha),
                        student_uses_memory=False,
                    )
                    loss = loss + 0.25 * comp["total_loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                losses.append(float(loss.detach().item()))
        finally:
            model.train(was_training)
        return {
            "ran": True,
            "mode": "dense_core_compile",
            "steps": len(losses),
            "mean_loss": sum(losses) / max(1, len(losses)),
        }
    finally:
        for name, p in model.named_parameters():
            if name in req_grad_mask:
                p.requires_grad_(req_grad_mask[name])


def run_rsi_generations(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    tokenizer: Any,
    device: torch.device,
    output_dir: Path,
    generations: int = 3,
    steps_per_gen: int = 40,
    sleep_steps: int = 4,
    group_size: int = 4,
    max_new_tokens: int = 96,
    lr: float = 2.5e-5,
    kl_coef: float = 0.04,
    rft_every: int = 4,
    start_difficulty: int = 1,
    max_anchor_regression: float = 0.05,
    recycle_fraction: float = 0.0,
    has_nvfp4_experts: bool = False,
    use_tir: bool = True,
    memory: Optional[Any] = None,
    cartridge_bank: Optional[Any] = None,
    memory_alpha: float = 0.12,
    enable_calm_logit_fusion: bool = False,
    frontier_eval_count: int = 6,
    train_task_count: int = 48,
    gsm8k_tasks: Optional[list[VerifiableTask]] = None,
    anchor_texts: tuple[str, ...] = _DEFAULT_ANCHOR_TEXTS,
    seed: int = 42,
    save_checkpoints: bool = True,
) -> dict[str, Any]:
    """Execute multi-generation verified RSI with anchor+frontier gates and rollback."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer = SelfBootstrappingRLVRTrainer(
        model=model,
        optimizer=optimizer,
        tokenizer=tokenizer,
        device=device,
        output_dir=out_dir,
        memory=memory,
        cartridge_bank=cartridge_bank,
        memory_alpha=float(memory_alpha),
        enable_calm_logit_fusion=bool(enable_calm_logit_fusion),
        group_size=int(group_size),
        max_new_tokens=int(max_new_tokens),
        kl_coef=float(kl_coef),
        rft_every=int(rft_every),
        use_tir=bool(use_tir),
    )

    cur_difficulty = max(1, min(4, int(start_difficulty)))
    cur_lr = float(lr)
    gen_records: list[dict[str, Any]] = []
    accepted_count = 0
    best_path = out_dir / "rsi_best.pt"
    final_path = out_dir / "rsi_final.pt"
    best_saved = False

    def _save_payload(path: Path, payload_gen: int, frontier_pass: float, anchor_l: float) -> None:
        if not save_checkpoints:
            return
        payload = {
            "model_state_dict": _export_standard_state_dict(model),
            "model_config": dict(model.config.__dict__),
            "stage": "lucid_rsi_loop",
            "generation": int(payload_gen),
            "frontier_pass_rate": float(frontier_pass),
            "anchor_loss": float(anchor_l),
            "verified_traces": int(len(trainer.verified_traces)),
        }
        _atomic_torch_save(payload, path)

    for gen_idx in range(1, max(1, int(generations)) + 1):
        gen_t0 = time.perf_counter()
        if hasattr(optimizer, "set_lr"):
            optimizer.set_lr(cur_lr)
        else:
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

        eval_tasks = build_frontier_tasks(
            cur_difficulty,
            int(frontier_eval_count),
            seed=int(seed) + 10000 + gen_idx * 17,
            gsm8k_tasks=gsm8k_tasks,
        )
        train_tasks = build_frontier_tasks(
            cur_difficulty,
            int(train_task_count),
            seed=int(seed) + gen_idx * 131,
            gsm8k_tasks=gsm8k_tasks,
        )

        anchor_before = evaluate_anchor_loss(model, tokenizer, anchor_texts, device)
        frontier_res_before = evaluate_frontier_tasks(
            model,
            tokenizer,
            eval_tasks,
            device,
            max_new_tokens=min(64, int(max_new_tokens)),
            use_tir=bool(use_tir),
            memory=memory,
            cartridge_bank=cartridge_bank,
            memory_alpha=float(memory_alpha),
            enable_calm_logit_fusion=bool(enable_calm_logit_fusion),
            return_per_task=True,
        )
        assert isinstance(frontier_res_before, tuple)
        frontier_before, passed_before = frontier_res_before
        verified_before = int(len(trainer.verified_traces))
        snapshot = snapshot_trainable_cpu(model)

        rlvr_summary = trainer.train(int(steps_per_gen), train_tasks, log_every=5)
        verified_after = int(len(trainer.verified_traces))
        verified_gained = max(0, verified_after - verified_before)

        sleep_summary = _run_sleep_consolidation_safe(
            model,
            optimizer,
            trainer.replay_buffer,
            tokenizer,
            steps=int(sleep_steps),
            batch_size=2,
            device=device,
            max_anchor_regression=float(max_anchor_regression),
            anchor_eval_fn=lambda: evaluate_anchor_loss(model, tokenizer, anchor_texts, device),
            memory=memory,
            memory_alpha=float(memory_alpha),
        )

        recycle_summary: dict[str, Any] = {"recycled_neurons": 0, "skipped": True}
        if float(recycle_fraction) > 0.0 and not has_nvfp4_experts:
            calib_ids = torch.randint(1, _get_vocab_limit(model), (2, 32), dtype=torch.long, device=device)
            recycle_summary = recycle_dormant_neurons(
                model,
                calib_ids,
                recycle_fraction=float(recycle_fraction),
            )
            recycle_summary["skipped"] = False

        anchor_after = evaluate_anchor_loss(model, tokenizer, anchor_texts, device)
        frontier_res_after = evaluate_frontier_tasks(
            model,
            tokenizer,
            eval_tasks,
            device,
            max_new_tokens=min(64, int(max_new_tokens)),
            use_tir=bool(use_tir),
            memory=memory,
            cartridge_bank=cartridge_bank,
            memory_alpha=float(memory_alpha),
            enable_calm_logit_fusion=bool(enable_calm_logit_fusion),
            return_per_task=True,
        )
        assert isinstance(frontier_res_after, tuple)
        frontier_after, passed_after = frontier_res_after
        flips = compute_flip_counts(passed_before, passed_after)

        accepted, reason = evaluate_rsi_gate(
            anchor_before,
            anchor_after,
            frontier_before,
            frontier_after,
            verified_gained,
            max_anchor_regression=float(max_anchor_regression),
        )
        rolled_back = False
        next_difficulty = cur_difficulty
        if accepted:
            accepted_count += 1
            next_difficulty = select_next_difficulty(cur_difficulty, frontier_after)
            _save_payload(best_path, gen_idx, frontier_after, anchor_after)
            best_saved = True
        else:
            restore_trainable_cpu(model, snapshot)
            rolled_back = True
            cur_lr = max(1.0e-6, cur_lr * 0.7)
            next_difficulty = select_next_difficulty(cur_difficulty, frontier_before)

        rec = {
            "generation": int(gen_idx),
            "difficulty": int(cur_difficulty),
            "next_difficulty": int(next_difficulty),
            "lr": float(cur_lr),
            "anchor_before": float(anchor_before),
            "anchor_after": float(anchor_after),
            "frontier_before": float(frontier_before),
            "frontier_after": float(frontier_after),
            "flips": flips,
            "verified_gained": int(verified_gained),
            "verified_total": int(verified_after),
            "mean_rlvr_reward": float(rlvr_summary.get("final_mean_reward", 0.0)),
            "sleep": sleep_summary,
            "recycle": recycle_summary,
            "accepted": bool(accepted),
            "rolled_back": bool(rolled_back),
            "gate_reason": reason,
            "dt_s": round(time.perf_counter() - gen_t0, 2),
        }
        gen_records.append(rec)
        print(
            f"[Lucid RSI Gen {gen_idx}/{generations}] diff={cur_difficulty}->{next_difficulty} "
            f"frontier={frontier_before:.2f}->{frontier_after:.2f} anchor={anchor_before:.4f}->{anchor_after:.4f} "
            f"verified=+{verified_gained} ({verified_after} total) accepted={accepted} ({reason}) dt={rec['dt_s']}s",
            flush=True,
        )
        cur_difficulty = next_difficulty

        ledger = {
            "generations_completed": int(gen_idx),
            "generations_accepted": int(accepted_count),
            "verified_traces": int(verified_after),
            "replay_stats": trainer.replay_buffer.stats(),
            "history": gen_records,
        }
        _atomic_write_json(ledger, out_dir / "rsi_generations.json")

    if save_checkpoints:
        if not best_saved:
            last_rec = gen_records[-1] if gen_records else {}
            _save_payload(
                best_path,
                len(gen_records),
                float(last_rec.get("frontier_before", 0.0)),
                float(last_rec.get("anchor_before", 0.0)),
            )
        if final_path.exists() or final_path.is_symlink():
            final_path.unlink(missing_ok=True)
        try:
            os.link(best_path, final_path)
        except OSError:
            shutil.copyfile(best_path, final_path)

    return {
        "generations_completed": int(len(gen_records)),
        "generations_accepted": int(accepted_count),
        "verified_traces": int(len(trainer.verified_traces)),
        "replay_stats": trainer.replay_buffer.stats(),
        "history": gen_records,
    }


def main() -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Lucid Machines Closed-Loop Generational RSI Orchestrator.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("checkpoints/junkie_v5_rsi"))
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--memory_dir", type=Path, default=None)
    parser.add_argument("--cartridge_bank", type=Path, default=None)
    parser.add_argument("--memory_alpha", type=float, default=0.12)
    parser.add_argument("--calm_logit_fusion", action="store_true")
    parser.add_argument("--gsm8k_train_jsonl", type=Path, default=None)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--steps_per_gen", type=int, default=40)
    parser.add_argument("--sleep_steps", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--kl_coef", type=float, default=0.04)
    parser.add_argument("--rft_every", type=int, default=4)
    parser.add_argument("--start_difficulty", type=int, default=1)
    parser.add_argument("--max_anchor_regression", type=float, default=0.05)
    parser.add_argument("--recycle_fraction", type=float, default=0.0)
    parser.add_argument("--frontier_eval_count", type=int, default=8)
    parser.add_argument("--train_task_count", type=int, default=48)
    parser.add_argument("--max_trainable_plastic_experts", type=int, default=0)
    parser.add_argument("--freeze_embeddings", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--nvfp4_frozen_logic_experts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_8bit_base", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--centroid_rank", type=int, default=64)
    parser.add_argument("--disable_nvme_sync_in_train", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grad_ckpt_mode", type=str, choices=["none", "moe", "half", "full"], default="full")
    parser.add_argument("--jev_lambda_sphere", type=float, default=0.10)
    parser.add_argument("--jev_loop_foresight_weight", type=float, default=0.50)
    parser.add_argument("--pointer_copy_aux_weight", type=float, default=0.25)
    parser.add_argument("--pointer_copy_gate_weight", type=float, default=0.25)
    parser.add_argument("--use_tir", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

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
        f"[Lucid RSI] device={device} SM={caps.compute_capability[0]}.{caps.compute_capability[1]} "
        f"generations={args.generations} steps_per_gen={args.steps_per_gen} diff={args.start_difficulty}",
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

    has_nvfp4 = False
    if args.nvfp4_frozen_logic_experts and device.type == "cuda":
        packed, f_params = _pack_frozen_experts_nvfp4(
            model, device, max_trainable_plastic=int(args.max_trainable_plastic_experts)
        )
        has_nvfp4 = packed > 0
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
        for name, param in ptr_head.named_parameters():
            param.requires_grad_(True)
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
        use_8bit_base=bool(args.use_8bit_base and device.type == "cuda"),
        param_roles=(param_roles or None),
    )

    gsm_tasks = _load_gsm8k_train_tasks(args.gsm8k_train_jsonl, limit=40)
    return run_rsi_generations(
        model=model,
        optimizer=optimizer,
        tokenizer=tok,
        device=device,
        output_dir=args.output_dir,
        generations=int(args.generations),
        steps_per_gen=int(args.steps_per_gen),
        sleep_steps=int(args.sleep_steps),
        group_size=int(args.group_size),
        max_new_tokens=int(args.max_new_tokens),
        lr=float(args.lr),
        kl_coef=float(args.kl_coef),
        rft_every=int(args.rft_every),
        start_difficulty=int(args.start_difficulty),
        max_anchor_regression=float(args.max_anchor_regression),
        recycle_fraction=float(args.recycle_fraction),
        has_nvfp4_experts=has_nvfp4,
        use_tir=bool(args.use_tir),
        memory=engram_mem,
        cartridge_bank=cart_bank,
        memory_alpha=float(args.memory_alpha),
        enable_calm_logit_fusion=bool(args.calm_logit_fusion),
        frontier_eval_count=int(args.frontier_eval_count),
        train_task_count=int(args.train_task_count),
        gsm8k_tasks=gsm_tasks,
        seed=int(args.seed),
        save_checkpoints=True,
    )


if __name__ == "__main__":
    main()

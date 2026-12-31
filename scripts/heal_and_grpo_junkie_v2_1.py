#!/usr/bin/env python3
"""Full-Stack Healing + Verifiable GRPO RL post-training for Junkie v2.1."""

from __future__ import annotations

import argparse
from functools import partial
import contextlib
import gc
import json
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
    _atomic_torch_save,
    _atomic_write_json,
    _export_standard_state_dict,
)

from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.data.dynamic_tokenizer import DynamicTokenizer  # noqa: E402
from lucid_machines.inference import build_junkie_v2_from_checkpoint  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.kernels.fast_cross_entropy import (  # noqa: E402
    chunked_cross_entropy_from_hidden,
    selective_chunked_cross_entropy_with_metrics,
)
from lucid_machines.model.engram_memory import HashEngramMemory  # noqa: E402
from lucid_machines.model.fp4 import convert_to_nvfp4  # noqa: E402
from lucid_machines.model.junkie_v2 import JunkieV2Transformer  # noqa: E402
from lucid_machines.model.moe import MoE_FFN  # noqa: E402
from lucid_machines.model.mtp import MultiTokenPredictionHead  # noqa: E402
from lucid_machines.optim.centroid import CentroidSteerOptimizer  # noqa: E402
from lucid_machines.recipes import build_precision_context  # noqa: E402
from lucid_machines.runtime.capabilities import PrecisionCapabilities  # noqa: E402
from lucid_machines.runtime.streaming import enable_layer_streaming  # noqa: E402
from lucid_machines.trainer.finetune import LoRALayer  # noqa: E402
from lucid_machines.trainer.grpo import GRPOHarnessTrainer, default_verifiable_task_bank  # noqa: E402
from lucid_machines.trainer.junkie_evolution import ProgrammaticTaskGenerator  # noqa: E402


class _DomainBalancedShardSampler:
    """Zero-RAM, zero-page-cache domain-weighted seek+read shard sampler."""

    def __init__(
        self,
        shard_specs: list[str] | str,
        seq_len: int,
        vocab_size: int,
        *,
        seed: int = 42,
        allow_synthetic_fallback: bool = False,
        val_reserve_tokens: int = 65536,
    ) -> None:
        self.seq_len = int(seq_len)
        self.vocab_size = int(vocab_size)
        self.rng = random.Random(int(seed))
        self.val_reserve_tokens = max(0, int(val_reserve_tokens))
        self.shard_lens: dict[Path, int] = {}
        self.domains: list[tuple[str, float, list[Path]]] = []

        raw_specs = [shard_specs] if isinstance(shard_specs, str) else list(shard_specs)
        parsed_entries: list[str] = []
        for item in raw_specs:
            for part in str(item).split(","):
                part_s = part.strip()
                if part_s:
                    parsed_entries.append(part_s)

        for entry in parsed_entries:
            if ":" in entry and not Path(entry).exists():
                dir_str, w_str = entry.rsplit(":", 1)
                try:
                    weight = max(1e-6, float(w_str))
                except ValueError:
                    dir_str, weight = entry, 1.0
            else:
                dir_str, weight = entry, 1.0
            d_path = Path(dir_str.strip())
            if d_path.is_dir():
                found = sorted(d_path.glob("shard_*.bin"))
                if found:
                    self.domains.append((str(d_path), weight, found))

        if not self.domains and not allow_synthetic_fallback:
            raise FileNotFoundError(
                f"No shard_*.bin files found in any configured --shard_dirs: {parsed_entries!r}. "
                "Pass --allow_synthetic_fallback only for synthetic tests."
            )

        total_w = sum(w for _, w, _ in self.domains)
        self.domain_weights = [w / total_w for _, w, _ in self.domains] if total_w > 0 else []

    def _shard_len(self, path: Path) -> int:
        n_tok = self.shard_lens.get(path)
        if n_tok is None:
            n_tok = int(path.stat().st_size // 2)
            self.shard_lens[path] = n_tok
        return n_tok

    @staticmethod
    def _read_window(path: Path, start: int, length: int) -> torch.Tensor:
        with open(path, "rb") as fp:
            fp.seek(int(start) * 2)
            raw = fp.read(int(length) * 2)
        arr = np.frombuffer(raw, dtype=np.uint16).astype(np.int64)
        return torch.from_numpy(arr)

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.domains:
            tokens = torch.randint(0, self.vocab_size, (batch_size, self.seq_len + 1), device=device, dtype=torch.long)
            return tokens[:, :-1], tokens[:, 1:]
        rows = []
        for _ in range(batch_size):
            _, _, shard_list = self.rng.choices(self.domains, weights=self.domain_weights, k=1)[0]
            path = self.rng.choice(shard_list)
            s_len = self._shard_len(path)
            reserve = self.val_reserve_tokens if s_len > (self.val_reserve_tokens + self.seq_len + 1024) else 0
            max_start = max(1, s_len - reserve - (self.seq_len + 1))
            start = self.rng.randint(0, max_start - 1)
            seg = self._read_window(path, start, self.seq_len + 1)
            rows.append(seg.clamp(min=0, max=self.vocab_size - 1))
        batch = torch.stack(rows, dim=0).to(device=device)
        return batch[:, :-1], batch[:, 1:]

    def sample_val_batches(
        self,
        n_batches: int,
        batch_size: int,
        device: torch.device,
        *,
        seed: int = 999,
        split: str = "all",
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Build deterministic holdout validation batches from shard tail windows.

        When ``split`` is ``"sweep"`` or ``"eval"``, strictly partitions each shard's
        tail reserve into two non-overlapping halves and tiles non-overlapping windows
        within the requested half so Stage-A LR selection and Stage-B final test
        evaluation share zero tokens with each other or with training.
        """
        if split not in ("all", "sweep", "eval"):
            raise ValueError(f"Unknown split={split!r}; expected 'all', 'sweep', or 'eval'")
        vrng = random.Random(int(seed))
        batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        if not self.domains:
            gen = torch.Generator().manual_seed(int(seed))
            for _ in range(max(1, int(n_batches))):
                toks = torch.randint(0, self.vocab_size, (batch_size, self.seq_len + 1), generator=gen, dtype=torch.long)
                batches.append((toks[:, :-1].to(device=device), toks[:, 1:].to(device=device)))
            return batches

        stride = self.seq_len + 1
        shard_cursors: dict[Path, int] = {}
        for b_i in range(max(1, int(n_batches))):
            rows = []
            for r_j in range(batch_size):
                dom_idx = (b_i * batch_size + r_j) % len(self.domains)
                _, _, shard_list = self.domains[dom_idx]
                path = shard_list[(b_i + r_j) % len(shard_list)]
                s_len = self._shard_len(path)
                reserve = self.val_reserve_tokens if s_len > (self.val_reserve_tokens + stride + 1024) else 0
                tail_start = max(0, s_len - max(reserve, stride + 1))
                tail_end = s_len
                if split == "sweep":
                    span_lo = tail_start
                    span_hi = tail_start + max(stride, (tail_end - tail_start) // 2)
                elif split == "eval":
                    span_lo = tail_start + max(stride, (tail_end - tail_start) // 2)
                    span_hi = tail_end
                else:
                    span_lo = tail_start
                    span_hi = tail_end
                max_start = max(span_lo, span_hi - stride)
                if split in ("sweep", "eval"):
                    cur = shard_cursors.get(path, span_lo)
                    if cur > max_start:
                        cur = span_lo
                    start = cur
                    shard_cursors[path] = cur + stride
                else:
                    start = vrng.randint(span_lo, max_start) if max_start > span_lo else span_lo
                seg = self._read_window(path, start, stride)
                rows.append(seg.clamp(min=0, max=self.vocab_size - 1))
            batch = torch.stack(rows, dim=0).to(device=device)
            batches.append((batch[:, :-1], batch[:, 1:]))
        return batches


_SFT_FAMILIES = ("modular_chain", "python_trace", "graph_shortest_path", "ast_bug_fix")


def _load_sft_jsonl(path: Path) -> list[tuple[str, str]]:
    """Load strictly train-split prompt/target SFT pairs from a JSONL file."""
    rows: list[tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as fp:
        for raw in fp:
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            p = str(obj.get("prompt", "")).strip()
            t = str(obj.get("target", ""))
            if p and t.strip():
                rows.append((p, t))
    return rows


def _parse_loop_choices(spec: str) -> list[int]:
    vals = [max(1, int(x.strip())) for x in str(spec).split(",") if x.strip()]
    return vals or [2]


def _sample_sft_batch(
    tokenizer: Any,
    task_gen: ProgrammaticTaskGenerator,
    rng: random.Random,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
    *,
    sft_rows: Optional[list[tuple[str, str]]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack structured step-by-step QA / code reasoning samples with prompt loss masking."""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    sep_id = int(eos_id) if isinstance(eos_id, int) and 0 <= eos_id < vocab_size else 1
    inps = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    tgts = torch.full((batch_size, seq_len), -100, dtype=torch.long, device=device)

    for b in range(batch_size):
        row_inp: list[int] = []
        row_lbl: list[int] = []
        while len(row_inp) < seq_len + 1:
            if sft_rows and rng.random() < 0.75:
                prompt_txt, target_txt = rng.choice(sft_rows)
            else:
                fam = rng.choice(_SFT_FAMILIES)
                samp = task_gen.generate_batch(fam, 1, difficulty=rng.choice([1, 2, 3]))[0]
                prompt_txt = f"Question: {samp.prompt.strip()}\nLet's solve step by step.\nAnswer:"
                target_txt = f" {samp.target.strip()}"
            p_ids = [int(t) % vocab_size for t in tokenizer.encode(prompt_txt).ids] or [1]
            t_ids = [int(t) % vocab_size for t in tokenizer.encode(target_txt).ids] or [sep_id]
            t_ids.append(sep_id)
            if len(row_inp) == 0 and len(p_ids) + len(t_ids) > seq_len + 1:
                keep_p = max(4, (seq_len + 1) - len(t_ids))
                p_ids = p_ids[-keep_p:]
            row_inp.extend(p_ids + t_ids)
            row_lbl.extend([-100] * len(p_ids) + t_ids)
        seq_x = row_inp[:seq_len]
        seq_y = row_lbl[1 : seq_len + 1]
        inps[b] = torch.tensor(seq_x, dtype=torch.long, device=device)
        tgts[b] = torch.tensor(seq_y, dtype=torch.long, device=device)
    return inps, tgts


def _parse_expert_slice(spec: str) -> Optional[tuple[int, int]]:
    raw = str(spec or "").strip()
    if not raw:
        return None
    if ":" not in raw:
        raise ValueError(f"Expected --trainable_expert_slice as 'lo:hi', got {spec!r}")
    lo_s, hi_s = raw.split(":", 1)
    lo, hi = int(lo_s.strip()), int(hi_s.strip())
    if lo < 0 or hi <= lo:
        raise ValueError(f"Invalid expert slice bounds {lo}:{hi}; expected 0 <= lo < hi")
    return lo, hi


def _pack_frozen_experts_nvfp4(
    model: JunkieV2Transformer,
    device: torch.device,
    *,
    max_trainable_plastic: int = 8,
    unfreeze_all_experts: bool = False,
    trainable_expert_range: Optional[tuple[int, int]] = None,
) -> tuple[int, int]:
    """Pack & freeze logic experts plus excess plastic experts to NVFP4 on GPU to preserve 8 GB headroom."""
    if unfreeze_all_experts:
        return 0, 0
    packed_experts = 0
    frozen_params = 0
    for blk in model.loop_core:
        ffn = getattr(blk, "ffn", None)
        if not isinstance(ffn, MoE_FFN):
            continue
        n_tot = int(ffn.num_experts)
        n_plastic = int(getattr(ffn, "num_plastic_experts", 0))
        keep_plastic = n_plastic if max_trainable_plastic < 0 else min(n_plastic, max(0, int(max_trainable_plastic)))
        cutoff = max(0, n_tot - keep_plastic)
        for idx in range(n_tot):
            in_slice = trainable_expert_range is not None and (trainable_expert_range[0] <= idx < trainable_expert_range[1])
            is_trainable = in_slice or (idx >= cutoff)
            if is_trainable:
                continue
            exp = ffn.experts[idx]
            exp_param_count = sum(int(p.numel()) for p in exp.parameters() if p.requires_grad)
            exp.to(device)
            convert_to_nvfp4(exp, hadamard=False, protect_sensitive=True)
            for p in exp.parameters():
                if p.requires_grad:
                    p.requires_grad_(False)
            frozen_params += exp_param_count
            packed_experts += 1
    return packed_experts, frozen_params


def _configure_trainable_params(
    model: JunkieV2Transformer,
    *,
    max_plastic_experts: int = 8,
    freeze_embeddings: bool = True,
    unfreeze_all_experts: bool = False,
    trainable_expert_range: Optional[tuple[int, int]] = None,
) -> None:
    """Freeze excess plastic experts and optionally freeze embeddings, or unfreeze all/sliced experts."""
    if freeze_embeddings:
        model.token_embed.weight.requires_grad_(False)
        model.final_head.weight.requires_grad_(False)

    for blk in model.loop_core:
        ffn = getattr(blk, "ffn", None)
        if not isinstance(ffn, MoE_FFN):
            continue
        n_tot = int(ffn.num_experts)
        if unfreeze_all_experts:
            for idx in range(n_tot):
                for param in ffn.experts[idx].parameters():
                    param.requires_grad_(True)
            continue

        n_plastic = int(ffn.num_plastic_experts)
        keep_plastic = n_plastic if max_plastic_experts < 0 else min(n_plastic, max(0, int(max_plastic_experts)))
        first_trainable = n_tot - keep_plastic
        for idx in range(n_tot):
            in_slice = trainable_expert_range is not None and (trainable_expert_range[0] <= idx < trainable_expert_range[1])
            trainable = in_slice or (idx >= int(ffn.num_logic_experts) and idx >= first_trainable)
            if trainable_expert_range is not None or trainable or idx >= int(ffn.num_logic_experts):
                for param in ffn.experts[idx].parameters():
                    param.requires_grad_(trainable)


@torch.no_grad()
def _evaluate_val_loss(
    model: JunkieV2Transformer,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    amp_ctx: Any,
    device: torch.device,
    *,
    num_loops: int = 2,
    memory: Optional[HashEngramMemory] = None,
    memory_alpha: float = 0.12,
    dynamic_tokenizer: Optional[DynamicTokenizer] = None,
    compress_mode: str = "order_pool",
) -> float:
    was_training = model.training
    model.eval()
    losses: list[float] = []
    try:
        for inp_cpu, tgt_cpu in val_batches:
            inp = inp_cpu.to(device, non_blocking=True)
            tgt = tgt_cpu.to(device, non_blocking=True)
            with amp_ctx():
                out = model(
                    inp,
                    num_loops=int(num_loops),
                    adaptive_halt=False,
                    return_dict=True,
                    update_stats=False,
                    targets=tgt,
                    use_chunked_ce=True,
                    ce_chunk_size=1024,
                    memory=memory,
                    memory_alpha=float(memory_alpha),
                    dynamic_tokenizer=dynamic_tokenizer,
                    compress_mode=compress_mode,
                )
            if out.lm_loss is None or not math.isfinite(float(out.lm_loss.item())):
                return float("inf")
            losses.append(float(out.lm_loss.item()))
            del out, inp, tgt
    finally:
        model.train(was_training)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return sum(losses) / max(1, len(losses)) if losses else float("inf")


def _attach_attention_lora(model: JunkieV2Transformer, rank: int = 16, alpha: float = 32.0) -> list[tuple[nn.Module, str]]:
    """Wrap Prelude, Loop Core & Coda GLA/SDPA projections in fast LoRA layers for zero-copy GRPO RL."""
    wrapped: list[tuple[nn.Module, str]] = []
    for p in model.parameters():
        p.requires_grad_(False)
    for blk in (*model.prelude, *model.loop_core, *model.coda):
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
        default="data/junkie_v2_shards/junkie_stage1:0.50,data/junkie_v2_shards/junkie_knowledge_2026:0.25,data/junkie_v2_shards/junkie_reasoning_2026:0.25",
    )
    parser.add_argument("--sft_ratio", type=float, default=0.15, help="Fraction of microbatches drawn from structured QA/CoT SFT mix")
    parser.add_argument("--sft_jsonl", type=Path, default=None, help="Optional train-split-only math/reasoning SFT JSONL corpus")
    parser.add_argument("--elastic_loops", type=str, default="2", help="Comma-separated loop depths sampled during healing (e.g. '2,3,4')")
    parser.add_argument(
        "--loop_probs",
        type=str,
        default="",
        help="Optional comma-separated sampling weights matching --elastic_loops (e.g. '0.75,0.25' Huginn progressive schedule)",
    )
    parser.add_argument("--loop_aux_weight", type=float, default=0.0, help="Intermediate depth-2 hidden supervision weight when sampled loops > 2")
    parser.add_argument("--lookahead_weight", type=float, default=0.0, help="Training-only 2-step lookahead auxiliary loss weight (0 inference params)")
    parser.add_argument("--train_memory_gate", action="store_true", help="Enable & co-train Junkie MemoryResidualGate over Tier 1/3 memory")
    parser.add_argument("--eval_every", type=int, default=200)
    parser.add_argument("--val_batches", type=int, default=12)
    parser.add_argument("--allow_synthetic_fallback", action="store_true")
    parser.add_argument("--heal_steps", type=int, default=1200)
    parser.add_argument("--grpo_steps", type=int, default=32)
    parser.add_argument("--grpo_group_size", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--start_coda_alpha", type=float, default=0.25)
    parser.add_argument("--end_coda_alpha", type=float, default=1.0)
    parser.add_argument("--nvfp4_frozen_logic_experts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max_trainable_plastic_experts", type=int, default=8, help="Cap trainable plastic experts per loop layer (-1 = all)")
    parser.add_argument("--unfreeze_all_experts", action="store_true", help="Unfreeze all logic+plastic experts in BF16 (skip NVFP4 packing)")
    parser.add_argument("--dense_core_only", action="store_true", help="Park routed MoE experts on CPU and train only the 275M dense looped core + embeddings on GPU")
    parser.add_argument("--trainable_expert_slice", type=str, default="", help="Optional lo:hi range of experts to keep BF16-trainable while packing others")
    parser.add_argument("--freeze_embeddings", action=argparse.BooleanOptionalAction, default=True, help="Freeze tied token_embed/final_head during Stage 9 healing")
    parser.add_argument("--centroid_rank", type=int, default=64, help="Subspace rank for CentroidSteerOptimizer expert buffers")
    parser.add_argument(
        "--grad_ckpt_mode",
        type=str,
        choices=["none", "moe", "half", "full"],
        default="half",
        help="Gradient checkpointing mode during Stage 9 healing",
    )
    parser.add_argument("--jev_loss_weight", type=float, default=0.05, help="Auxiliary JEV latent loss weight during CPT")
    parser.add_argument("--jev_lambda_sphere", type=float, default=0.0, help="Hyperspherical sliced dispersion weight in JEVObjective")
    parser.add_argument("--jev_loop_foresight_weight", type=float, default=0.0, help="Loop-foresight JEV weight (Loop 1 -> final loop)")
    parser.add_argument("--expert_qlora_rank", type=int, default=0, help="Attach batched rank-r QLoRA across ALL routed experts (0 disables)")
    parser.add_argument("--expert_qlora_alpha", type=float, default=16.0, help="Scaling alpha for batched all-expert QLoRA")
    parser.add_argument("--selective_token_keep_ratio", type=float, default=1.0, help="Fraction of highest-learnability tokens to train on (<1.0 enables Lucid Selective-Token Loss)")
    parser.add_argument(
        "--selective_token_mode",
        type=str,
        choices=["hybrid_loop_loss", "loop_gain", "top_loss", "rho_excess"],
        default="hybrid_loop_loss",
        help="Scoring mode for Lucid Selective-Token Loss",
    )
    parser.add_argument("--mtp_horizons", type=int, default=1, help="Multi-Token Prediction horizons K (e.g. 2 predicts t+1..t+2; 1 disables)")
    parser.add_argument("--mtp_weight", type=float, default=0.20, help="Loss weight for K-step chunked MultiTokenPredictionHead")
    parser.add_argument("--layer_streaming", action="store_true")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on the training forward module")
    parser.add_argument("--disable_nvme_sync_in_train", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.selective_token_keep_ratio <= 1:
        parser.error("--selective_token_keep_ratio must be in (0, 1]")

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
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    load_dtype = torch.bfloat16 if (device.type == "cuda" and caps.bf16_supported) else torch.float32
    expert_slice = _parse_expert_slice(args.trainable_expert_slice)
    unfreeze_all = bool(args.unfreeze_all_experts)
    dense_core = bool(args.dense_core_only)
    pack_nvfp4 = bool(args.nvfp4_frozen_logic_experts) and (not unfreeze_all) and (not dense_core)
    model = build_junkie_v2_from_checkpoint(
        ckpt,
        device=(torch.device("cpu") if (pack_nvfp4 or dense_core) else device),
        dtype=load_dtype,
        low_cpu_mem=True,
    )
    del ckpt
    gc.collect()

    if dense_core:
        gpu_p, cpu_p = model.move_dense_core_to_device(device)
        if args.freeze_embeddings:
            model.token_embed.weight.requires_grad_(False)
            model.final_head.weight.requires_grad_(False)
        else:
            model.token_embed.weight.requires_grad_(True)
            model.final_head.weight.requires_grad_(True)
        print(
            f"[DenseCore Turbo] gpu_params={gpu_p / 1e6:.1f}M cpu_parked_experts={cpu_p / 1e6:.1f}M",
            flush=True,
        )
    else:
        if pack_nvfp4 and device.type == "cuda":
            packed_exps, frozen_exp_params = _pack_frozen_experts_nvfp4(
                model,
                device,
                max_trainable_plastic=int(args.max_trainable_plastic_experts),
                unfreeze_all_experts=unfreeze_all,
                trainable_expert_range=expert_slice,
            )
            print(f"[NVFP4 Pack] packed={packed_exps} frozen experts ({frozen_exp_params / 1e6:.1f}M params)", flush=True)
        model = model.to(device)
        _configure_trainable_params(
            model,
            max_plastic_experts=int(args.max_trainable_plastic_experts),
            freeze_embeddings=bool(args.freeze_embeddings),
            unfreeze_all_experts=unfreeze_all,
            trainable_expert_range=expert_slice,
        )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if hasattr(model, "enable_gradient_checkpointing"):
        if args.grad_ckpt_mode == "none":
            model.enable_gradient_checkpointing(False)
        else:
            model.enable_gradient_checkpointing(True, mode=args.grad_ckpt_mode)
    model.config.jev_lambda_sphere = float(args.jev_lambda_sphere)
    if hasattr(model, "jev_objective"):
        model.jev_objective.lambda_sphere = float(args.jev_lambda_sphere)
    model.config.jev_loop_foresight_weight = float(args.jev_loop_foresight_weight)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in model.parameters())
    print(
        f"[Junkie v2.1 Params] trainable={n_train / 1e6:.1f}M / total={n_tot / 1e6:.1f}M "
        f"freeze_emb={args.freeze_embeddings} max_plastic={args.max_trainable_plastic_experts}",
        flush=True,
    )

    tokenizer = load_tokenizer(args.tokenizer_path) if args.tokenizer_path.is_file() else None
    dyn_tok: Optional[DynamicTokenizer] = None
    if args.dynamic_vocab_rules is not None and Path(args.dynamic_vocab_rules).is_file() and tokenizer is not None:
        dyn_tok = DynamicTokenizer.load_rules(args.dynamic_vocab_rules, base_tokenizer=tokenizer)

    engram_mem: Optional[HashEngramMemory] = None
    if args.memory_dir is not None and (args.memory_dir / "memory_meta.json").is_file():
        engram_mem = HashEngramMemory.load(args.memory_dir)
        if bool(args.disable_nvme_sync_in_train):
            engram_mem.semantic_index = None
            engram_mem.suffix_memory = None
            print("[Junkie v2.1] Disabled NVMe semantic/suffix CPU-sync during training backward passes (WDDM guard)", flush=True)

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
            f"[Expert QLoRA] Attached rank={args.expert_qlora_rank} adapters across all routed experts "
            f"({n_qlora / 1e6:.2f}M trainable params, dtype={load_dtype})",
            flush=True,
        )
        n_train_post = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_tot_post = sum(p.numel() for p in model.parameters())
        print(
            f"[Junkie v2.1 Params (Post-QLoRA)] trainable={n_train_post / 1e6:.2f}M / total={n_tot_post / 1e6:.2f}M "
            f"({100.0 * n_train_post / max(1, n_tot_post):.2f}% trainable)",
            flush=True,
        )
    if args.train_memory_gate:
        gate = model.enable_memory_gate().to(device=device, dtype=load_dtype)
        for p in gate.parameters():
            p.requires_grad_(True)
        for n, _ in gate.named_parameters():
            param_roles[f"engram_gate.{n}"] = "base"

    loop_choices = _parse_loop_choices(args.elastic_loops)
    loop_weights: Optional[list[float]] = None
    if str(args.loop_probs).strip():
        raw_w = [float(x.strip()) for x in args.loop_probs.split(",")]
        if (len(raw_w) != len(loop_choices) or any(w < 0 for w in raw_w)
                or not math.isfinite(sum(raw_w)) or sum(raw_w) <= 0):
            parser.error("--loop_probs needs one finite nonnegative weight per loop depth and a positive total")
        loop_weights = raw_w
        print(f"[Huginn Loop Schedule] loops={loop_choices} weights={loop_weights}", flush=True)
    sft_rows = _load_sft_jsonl(args.sft_jsonl) if (args.sft_jsonl is not None and args.sft_jsonl.is_file()) else []
    if sft_rows:
        print(f"[SFT Mix] loaded {len(sft_rows):,} train-split rows from {args.sft_jsonl}", flush=True)

    lookahead_proj: Optional[nn.Linear] = None
    lookahead_opt: Optional[torch.optim.Optimizer] = None
    if float(args.lookahead_weight) > 0.0:
        lookahead_proj = nn.Linear(model.hidden_dim, model.hidden_dim, bias=False).to(device=device, dtype=load_dtype)
        with torch.no_grad():
            lookahead_proj.weight.zero_()
        lookahead_opt = torch.optim.AdamW(lookahead_proj.parameters(), lr=args.lr, weight_decay=0.01)

    mtp_head: Optional[MultiTokenPredictionHead] = None
    mtp_opt: Optional[torch.optim.Optimizer] = None
    if int(args.mtp_horizons) >= 2 and float(args.mtp_weight) > 0.0:
        mtp_head = MultiTokenPredictionHead(model.hidden_dim, num_horizons=int(args.mtp_horizons)).to(
            device=device, dtype=load_dtype
        )
        mtp_opt = torch.optim.AdamW(mtp_head.parameters(), lr=args.lr, weight_decay=0.01)
        print(
            f"[MTP] Enabled {args.mtp_horizons}-horizon chunked MultiTokenPredictionHead "
            f"(weight={args.mtp_weight:.2f}, params={sum(p.numel() for p in mtp_head.parameters()) / 1e6:.2f}M)",
            flush=True,
        )

    optimizer = CentroidSteerOptimizer(
        model,
        lr=args.lr,
        rank=int(args.centroid_rank),
        use_muon=True,
        use_triangular_core=True,
        use_8bit_base=(device.type == "cuda"),
        surprise_orth_blend=True,
        transport_drift_clip=1.0,
        param_roles=(param_roles or None),
    )
    if args.layer_streaming and device.type == "cuda":
        enable_layer_streaming(
            model,
            device=device,
            resident_gpu_layers=2,
            optimizer=optimizer,
            activation_checkpointing=True,
            layers_path="loop_core",
        )

    sampler = _DomainBalancedShardSampler(
        args.shard_dirs,
        seq_len=args.seq_len,
        vocab_size=model.vocab_size,
        seed=args.seed,
        allow_synthetic_fallback=bool(args.allow_synthetic_fallback),
    )
    amp_ctx = build_precision_context(use_fp4=False, device=device) if device.type == "cuda" else contextlib.nullcontext
    val_batches = sampler.sample_val_batches(args.val_batches, args.batch_size, device=torch.device("cpu"), seed=args.seed + 999)
    task_gen = ProgrammaticTaskGenerator(seed=args.seed + 101)
    sft_rng = random.Random(args.seed + 202)
    loop_rng = random.Random(args.seed + 303)
    save_path = out_dir / "healed_best.inprogress.pt"
    eval_depth4 = max(loop_choices) >= 4

    def _run_val() -> tuple[float, float, Optional[float]]:
        v2 = _evaluate_val_loss(
            model,
            val_batches,
            amp_ctx,
            device,
            num_loops=2,
            memory=engram_mem,
            memory_alpha=args.memory_alpha,
            dynamic_tokenizer=dyn_tok,
            compress_mode=args.compress_mode,
        )
        v4: Optional[float] = None
        if eval_depth4:
            v4 = _evaluate_val_loss(
                model,
                val_batches,
                amp_ctx,
                device,
                num_loops=4,
                memory=engram_mem,
                memory_alpha=args.memory_alpha,
                dynamic_tokenizer=dyn_tok,
                compress_mode=args.compress_mode,
            )
            val_score = 0.5 * (v2 + v4) if (math.isfinite(v2) and math.isfinite(v4)) else v2
        else:
            val_score = v2
        return val_score, v2, v4

    best_loss = float("inf")
    model.set_coda_sdpa_alpha(args.start_coda_alpha)
    best_val_loss, init_v2, init_v4 = _run_val()
    v4_str = f" val_l4={init_v4:.4f}" if init_v4 is not None else ""
    print(f"[Heal 0/{args.heal_steps}] init_val={best_val_loss:.4f} val_l2={init_v2:.4f}{v4_str} coda_alpha={args.start_coda_alpha:.3f}", flush=True)

    def _save_best(cur_alpha: float, val_l: float, grpo_n: int = 0) -> None:
        prev_alpha = float(model.config.coda_sdpa_alpha)
        model.set_coda_sdpa_alpha(cur_alpha)
        clean_sd = _export_standard_state_dict(model) if (pack_nvfp4 or dense_core) else model.state_dict()
        _atomic_torch_save(
            {
                "model_state_dict": clean_sd,
                "model_config": dict(model.config.__dict__),
                "heal_best_loss": best_loss,
                "heal_best_val_loss": val_l,
                "grpo_steps": grpo_n,
            },
            save_path,
        )
        del clean_sd
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model.set_coda_sdpa_alpha(prev_alpha)

    if not math.isfinite(best_val_loss):
        raise RuntimeError("Cannot start healing with invalid baseline validation loss")
    # Preserve the evaluated baseline when no training step improves it.
    _save_best(args.start_coda_alpha, best_val_loss)
    fwd_model: nn.Module = model
    if bool(args.compile) and device.type == "cuda" and hasattr(torch, "compile"):
        print("[Junkie v2.1] Enabling torch.compile(mode='default') for training forward passes", flush=True)
        fwd_model = torch.compile(model, mode="default")

    model.train()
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
        if lookahead_opt is not None:
            for pg in lookahead_opt.param_groups:
                pg["lr"] = cur_lr
        if mtp_opt is not None:
            for pg in mtp_opt.param_groups:
                pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        if lookahead_opt is not None:
            lookahead_opt.zero_grad(set_to_none=True)
        if mtp_opt is not None:
            mtp_opt.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        step_full_nll_sum = 0.0
        step_kept_frac_sum = 0.0
        for _ in range(max(1, args.grad_accum)):
            if tokenizer is not None and float(args.sft_ratio) > 0.0 and sft_rng.random() < float(args.sft_ratio):
                inp, tgt = _sample_sft_batch(
                    tokenizer, task_gen, sft_rng, args.batch_size, args.seq_len, model.vocab_size, device, sft_rows=sft_rows
                )
            else:
                inp, tgt = sampler.sample_batch(args.batch_size, device=device)
            t_loops = (
                loop_rng.choices(loop_choices, weights=loop_weights, k=1)[0]
                if loop_weights is not None
                else loop_rng.choice(loop_choices)
            )
            want_loop_aux = (t_loops > 2 and float(args.loop_aux_weight) > 0.0)
            want_la = (lookahead_proj is not None and float(args.lookahead_weight) > 0.0 and tgt.size(1) > 2)
            want_mtp = (mtp_head is not None and float(args.mtp_weight) > 0.0 and tgt.size(1) > 2)
            want_sel = float(args.selective_token_keep_ratio) < 0.999
            want_jev = float(args.jev_loss_weight) > 0.0
            with amp_ctx():
                out = fwd_model(
                    inp,
                    num_loops=t_loops,
                    adaptive_halt=False,
                    return_dict=True,
                    update_stats=True,
                    compute_jev_loss=want_jev,
                    collect_loop_hiddens=(want_loop_aux or want_sel),
                    targets=tgt,
                    use_chunked_ce=True,
                    ce_chunk_size=1024,
                    memory=engram_mem,
                    memory_alpha=args.memory_alpha,
                    dynamic_tokenizer=dyn_tok,
                    compress_mode=args.compress_mode,
                    return_coda_hidden=(want_la or want_mtp or want_sel),
                    defer_lm_loss=want_sel,
                    skip_halt_metrics=(dense_core and engram_mem is None),
                )
                if want_sel and out.coda_hidden is not None:
                    shallow_h = None
                    if out.loop_hiddens and len(out.loop_hiddens) >= 2:
                        with torch.no_grad():
                            shallow_h = model._run_coda_norm(out.loop_hiddens[0], update_stats=False)
                    elif out.prelude_hidden is not None:
                        with torch.no_grad():
                            shallow_h = model.final_norm(out.prelude_hidden)
                    sel_mode = str(args.selective_token_mode) if shallow_h is not None else "top_loss"
                    copy_objective = None
                    if model.pointer_copy_head is not None:
                        copy_objective = partial(
                            model.pointer_copy_head.compute_chunked_loss, out.coda_hidden, model.final_head, inp,
                            chunk_size=256, jev_surprise=out.copy_surprise,
                            copy_supervision_weight=float(model.config.pointer_copy_aux_weight),
                            copy_gate_target_weight=float(model.config.pointer_copy_gate_weight),
                        )

                    primary_lm, kept_frac, full_nll = selective_chunked_cross_entropy_with_metrics(
                        out.coda_hidden,
                        model.final_head,
                        tgt,
                        shallow_hidden=shallow_h,
                        keep_ratio=float(args.selective_token_keep_ratio),
                        mode=sel_mode,
                        masked_objective=copy_objective,
                        chunk_size=1024,
                        ignore_index=-100,
                    )
                    del copy_objective
                else:
                    primary_lm = out.lm_loss
                    kept_frac = 1.0
                    full_nll = float(out.lm_loss.detach().item())
                step_full_nll_sum += float(full_nll)
                step_kept_frac_sum += float(kept_frac)
                micro_loss = primary_lm + (
                    float(args.jev_loss_weight) * out.jev_loss if (want_jev and out.jev_loss is not None) else 0.0
                )
                if want_loop_aux and len(out.loop_hiddens) >= 2:
                    h_mid_norm = model._run_coda_norm(out.loop_hiddens[1], update_stats=False)
                    aux_loss = chunked_cross_entropy_from_hidden(
                        h_mid_norm, model.final_head, tgt, chunk_size=1024, ignore_index=-100, force_chunked=True
                    )
                    micro_loss = micro_loss + float(args.loop_aux_weight) * aux_loss
                if want_mtp and out.coda_hidden is not None and mtp_head is not None:
                    mtp_loss = mtp_head.compute_loss(
                        out.coda_hidden,
                        model.final_head,
                        tgt,
                        model.final_norm,
                        chunk_size=1024,
                        ignore_index=-100,
                    )
                    micro_loss = micro_loss + float(args.mtp_weight) * mtp_loss
                if want_la and out.coda_hidden is not None:
                    tgt_la = tgt[:, 1:].clone()
                    tgt_la[tgt[:, :-1] == -100] = -100
                    if bool((tgt_la != -100).any().item()):
                        h_base = out.coda_hidden[:, :-1, :]
                        h_la = model.final_norm(h_base + lookahead_proj(h_base))
                        la_loss = chunked_cross_entropy_from_hidden(
                            h_la, model.final_head, tgt_la, chunk_size=1024, ignore_index=-100, force_chunked=True
                        )
                        micro_loss = micro_loss + float(args.lookahead_weight) * la_loss
            scaled = micro_loss / float(max(1, args.grad_accum))
            scaled.backward()
            step_loss_sum += float(micro_loss.detach().item())
            del out, micro_loss, scaled, inp, tgt

        avg_loss = step_loss_sum / float(max(1, args.grad_accum))
        avg_full_nll = step_full_nll_sum / float(max(1, args.grad_accum))
        avg_kept_frac = step_kept_frac_sum / float(max(1, args.grad_accum))
        if math.isfinite(avg_loss):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            model.apply_moe_bias_updates()
            if lookahead_opt is not None and lookahead_proj is not None:
                torch.nn.utils.clip_grad_norm_(lookahead_proj.parameters(), 1.0)
                lookahead_opt.step()
            if mtp_opt is not None and mtp_head is not None:
                torch.nn.utils.clip_grad_norm_(mtp_head.parameters(), 1.0)
                mtp_opt.step()
            if avg_loss < best_loss:
                best_loss = avg_loss
        else:
            optimizer.zero_grad(set_to_none=True)
            if lookahead_opt is not None:
                lookahead_opt.zero_grad(set_to_none=True)
            if mtp_opt is not None:
                mtp_opt.zero_grad(set_to_none=True)

        val_l: Optional[float] = None
        val_l2: Optional[float] = None
        val_l4: Optional[float] = None
        if step == args.heal_steps or (args.eval_every > 0 and step % args.eval_every == 0):
            val_l, val_l2, val_l4 = _run_val()
            if val_l < best_val_loss:
                best_val_loss = val_l
                _save_best(cur_alpha, best_val_loss, 0)
                extra_v = f" (l2={val_l2:.4f}, l4={val_l4:.4f})" if val_l4 is not None else ""
                print(f"[Heal {step}/{args.heal_steps}] NEW BEST val_loss={best_val_loss:.4f}{extra_v} (saved)", flush=True)

        if step <= 3 or step % 10 == 0 or step == args.heal_steps:
            vram_mb = (torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else 0.0
            elapsed_s = time.time() - t0
            tok_done = int(step) * int(args.batch_size) * max(1, int(args.grad_accum)) * int(args.seq_len)
            tok_per_s = float(tok_done) / max(1e-3, elapsed_s)
            gate_scale = (
                round(float(torch.tanh(model.engram_gate.out_scale).item()), 4)
                if model.engram_gate is not None
                else None
            )
            rec = {
                "step": step,
                "loss": round(avg_loss, 4),
                "full_token_nll": round(avg_full_nll, 4),
                "kept_token_frac": round(avg_kept_frac, 4),
                "best_loss": round(best_loss, 4),
                "val_loss": (round(val_l, 4) if val_l is not None else None),
                "val_l2": (round(val_l2, 4) if val_l2 is not None else None),
                "val_l4": (round(val_l4, 4) if val_l4 is not None else None),
                "best_val_loss": (round(best_val_loss, 4) if math.isfinite(best_val_loss) else None),
                "coda_sdpa_alpha": round(cur_alpha, 3),
                "engram_gate_scale": gate_scale,
                "lr": round(cur_lr, 7),
                "tok_per_s": round(tok_per_s, 1),
                "peak_vram_mb": round(vram_mb, 1),
                "elapsed_s": round(elapsed_s, 1),
            }
            heal_log.append(rec)
            vram_str = f" vram={vram_mb:.0f}MB" if device.type == "cuda" else ""
            gate_str = f" mem_gate={gate_scale:+.4f}" if gate_scale is not None else ""
            sel_str = f" full_nll={avg_full_nll:.4f} keep={avg_kept_frac:.2f}" if avg_kept_frac < 0.999 else ""
            print(
                f"[Heal {step}/{args.heal_steps}] loss={avg_loss:.4f}{sel_str} best={best_loss:.4f} val={best_val_loss:.4f} "
                f"tok/s={tok_per_s:.0f} coda_alpha={cur_alpha:.3f}{gate_str} lr={cur_lr:.2e}{vram_str} dt={elapsed_s:.1f}s",
                flush=True,
            )

    # Free healing optimizer states cleanly before verifiable GRPO RL phase
    del optimizer
    if lookahead_opt is not None:
        del lookahead_opt
    if lookahead_proj is not None:
        del lookahead_proj
    if device.type == "cuda":
        torch.cuda.empty_cache()

    grpo_log: list[dict[str, Any]] = []
    if args.grpo_steps > 0 and tokenizer is not None:
        orig_default_loops = model.config.default_loops
        model.config.default_loops = 2
        wrapped = _attach_attention_lora(model, rank=16, alpha=32.0)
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

    post_grpo_val = _run_val()[0] if grpo_log else float("nan")
    if grpo_log and math.isfinite(post_grpo_val) and post_grpo_val <= best_val_loss + 0.05:
        # Keep the GRPO acceptance tolerance but record the actual selected score.
        best_val_loss = post_grpo_val
        _save_best(model.config.coda_sdpa_alpha, best_val_loss, len(grpo_log))
        print(f"Saved healed Junkie v2.1 checkpoint to: {save_path} (val_loss={best_val_loss:.4f})", flush=True)
    elif grpo_log:
        print(
            f"[GRPO guard] Kept pre-GRPO best checkpoint at {save_path} "
            f"(post_grpo_val={post_grpo_val:.4f} > best_val+0.05={best_val_loss + 0.05:.4f})",
            flush=True,
        )
    _atomic_write_json(
        {
            "heal_steps": heal_log,
            "grpo_steps": grpo_log,
            "best_loss": best_loss,
            "best_val_loss": (best_val_loss if math.isfinite(best_val_loss) else None),
            "post_grpo_val_loss": (post_grpo_val if math.isfinite(post_grpo_val) else None),
        },
        out_dir / "heal_telemetry.json",
    )
    save_path.replace(out_dir / "healed_best.pt")


if __name__ == "__main__":
    main()

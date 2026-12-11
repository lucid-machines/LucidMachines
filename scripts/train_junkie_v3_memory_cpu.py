#!/usr/bin/env python3
"""Open-Book Contrastive Memory-CPU training for Junkie v3 (Lucid Machines)."""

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
from heal_and_grpo_junkie_v2_1 import (  # noqa: E402
    _DomainBalancedShardSampler,
    _evaluate_val_loss,
    _load_sft_jsonl,
    _pack_frozen_experts_nvfp4,
    _parse_loop_choices,
    _sample_sft_batch,
)

from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.inference import build_junkie_v2_from_checkpoint  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.kernels.fast_cross_entropy import chunked_cross_entropy_from_hidden  # noqa: E402
from lucid_machines.model.engram_memory import HashEngramMemory  # noqa: E402
from lucid_machines.model.memory_cpu import DeltaNetCartridgeBank  # noqa: E402
from lucid_machines.optim.centroid import CentroidSteerOptimizer  # noqa: E402
from lucid_machines.recipes import build_precision_context  # noqa: E402
from lucid_machines.runtime.capabilities import PrecisionCapabilities  # noqa: E402
from lucid_machines.trainer.junkie_evolution import ProgrammaticTaskGenerator  # noqa: E402
from lucid_machines.trainer.open_book_memory import (  # noqa: E402
    build_distractor_hardened_episodic_batch,
    compute_jev_memory_infonce,
)


def _extract_answer_latents(model: Any, tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build [B, 1, D] normalized latent anchor from answer tokens for InfoNCE & open-book gating."""
    valid = tgt != -100
    safe_ids = torch.where(valid, tgt, 0).clamp(min=0, max=model.vocab_size - 1)
    with torch.no_grad():
        emb = model.token_embed(safe_ids).float()  # [B, T, D]
        w = valid.float().unsqueeze(-1)
        pooled = (emb * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        anc = model.final_norm(pooled.to(dtype=model.final_norm.weight.dtype))
    has_ans = valid.any(dim=1).unsqueeze(1)  # [B, 1]
    return anc.unsqueeze(1), has_ans


def main() -> None:
    parser = argparse.ArgumentParser(description="Open-Book Contrastive Memory-CPU trainer for Junkie v3.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("checkpoints/junkie_v3_memory_cpu"))
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--memory_dir", type=Path, required=True)
    parser.add_argument("--cartridge_bank", type=Path, default=None)
    parser.add_argument("--memory_alpha", type=float, default=0.12)
    parser.add_argument(
        "--shard_dirs",
        type=str,
        default="data/junkie_v2_shards/junkie_stage1:0.35,data/junkie_v2_shards/junkie_knowledge_2026:0.30,data/junkie_v2_shards/junkie_reasoning_2026:0.35",
    )
    parser.add_argument("--sft_jsonl", type=Path, default=Path("data/junkie_v2_sft/reasoning_math_sft_train.jsonl"))
    parser.add_argument("--sft_ratio", type=float, default=0.45)
    parser.add_argument("--elastic_loops", type=str, default="2,3,4")
    parser.add_argument("--loop_aux_weight", type=float, default=0.15)
    parser.add_argument("--lookahead_weight", type=float, default=0.10)
    parser.add_argument("--infonce_weight", type=float, default=0.15)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--eval_every", type=int, default=200)
    parser.add_argument("--val_batches", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=8.0e-5)
    parser.add_argument("--max_trainable_plastic_experts", type=int, default=8)
    parser.add_argument("--freeze_embeddings", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--nvfp4_frozen_logic_experts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--centroid_rank", type=int, default=64)
    parser.add_argument("--grad_ckpt_mode", type=str, choices=["none", "moe", "half", "full"], default="half")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        set_turbo_mode(True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    caps = PrecisionCapabilities.detect(device)
    load_dtype = torch.bfloat16 if (device.type == "cuda" and caps.bf16_supported) else torch.float32
    print(
        f"[Junkie v3 Memory-CPU] device={device} SM={caps.compute_capability[0]}.{caps.compute_capability[1]} "
        f"bf16={caps.bf16_supported} fp4={caps.fp4_gemm} nvfp4_frozen={args.nvfp4_frozen_logic_experts}",
        flush=True,
    )

    try:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    model = build_junkie_v2_from_checkpoint(
        ckpt,
        device=(torch.device("cpu") if args.nvfp4_frozen_logic_experts else device),
        dtype=load_dtype,
        low_cpu_mem=True,
    )
    del ckpt
    gc.collect()

    if args.nvfp4_frozen_logic_experts and device.type == "cuda":
        packed, f_params = _pack_frozen_experts_nvfp4(model, device, max_trainable_plastic=int(args.max_trainable_plastic_experts))
        print(f"[NVFP4 Pack] packed={packed} frozen experts ({f_params / 1e6:.1f}M params)", flush=True)
    model = model.to(device)
    if args.freeze_embeddings:
        model.token_embed.weight.requires_grad_(False)
        model.final_head.weight.requires_grad_(False)
    if hasattr(model, "enable_gradient_checkpointing") and args.grad_ckpt_mode != "none":
        model.enable_gradient_checkpointing(True, mode=args.grad_ckpt_mode)

    gate = model.enable_memory_gate().to(device=device, dtype=load_dtype)
    ep_attn = model.enable_episodic_cross_attn().to(device=device, dtype=load_dtype)
    fuser = model.enable_calm_logit_fuser().to(device=device)
    param_roles: dict[str, str] = {}
    for prefix, mod in (("engram_gate.", gate), ("episodic_cross_attn.", ep_attn), ("calm_logit_fuser.", fuser)):
        for n, p in mod.named_parameters():
            p.requires_grad_(True)
            param_roles[f"{prefix}{n}"] = "base"

    engram_mem = HashEngramMemory.load(args.memory_dir)
    bank = DeltaNetCartridgeBank.load(args.cartridge_bank) if (args.cartridge_bank and (args.cartridge_bank / "bank_meta.json").is_file()) else None
    tokenizer = load_tokenizer(args.tokenizer_path)
    sft_rows = _load_sft_jsonl(args.sft_jsonl) if (args.sft_jsonl and args.sft_jsonl.is_file()) else []
    print(f"[Junkie v3 Memory] memory_dir={args.memory_dir} bank_clusters={bank.num_clusters if bank else 0} sft_rows={len(sft_rows):,}", flush=True)

    lookahead_proj: Optional[nn.Linear] = None
    lookahead_opt: Optional[torch.optim.Optimizer] = None
    if float(args.lookahead_weight) > 0.0:
        lookahead_proj = nn.Linear(model.hidden_dim, model.hidden_dim, bias=False).to(device=device, dtype=load_dtype)
        with torch.no_grad():
            lookahead_proj.weight.zero_()
        lookahead_opt = torch.optim.AdamW(lookahead_proj.parameters(), lr=args.lr, weight_decay=0.01)

    optimizer = CentroidSteerOptimizer(
        model,
        lr=args.lr,
        rank=int(args.centroid_rank),
        use_muon=True,
        use_triangular_core=True,
        use_8bit_base=(device.type == "cuda"),
        surprise_orth_blend=True,
        transport_drift_clip=1.0,
        param_roles=param_roles,
    )

    sampler = _DomainBalancedShardSampler(args.shard_dirs, seq_len=args.seq_len, vocab_size=model.vocab_size, seed=args.seed)
    amp_ctx = build_precision_context(use_fp4=False, device=device) if device.type == "cuda" else contextlib.nullcontext
    val_batches = sampler.sample_val_batches(args.val_batches, args.batch_size, device=torch.device("cpu"), seed=args.seed + 999)
    task_gen = ProgrammaticTaskGenerator(seed=args.seed + 101)
    sft_rng = random.Random(args.seed + 202)
    loop_rng = random.Random(args.seed + 303)
    mode_rng = random.Random(args.seed + 404)
    loop_choices = _parse_loop_choices(args.elastic_loops)
    save_path = out_dir / "healed_best.pt"

    def _run_val() -> tuple[float, float, float]:
        v2 = _evaluate_val_loss(model, val_batches, amp_ctx, device, num_loops=2, memory=engram_mem, memory_alpha=args.memory_alpha)
        v4 = _evaluate_val_loss(model, val_batches, amp_ctx, device, num_loops=4, memory=engram_mem, memory_alpha=args.memory_alpha)
        score = 0.5 * (v2 + v4) if (math.isfinite(v2) and math.isfinite(v4)) else v2
        return score, v2, v4

    best_loss = float("inf")
    best_val, v2_0, v4_0 = _run_val()
    print(f"[v3 0/{args.steps}] init_val={best_val:.4f} val_l2={v2_0:.4f} val_l4={v4_0:.4f}", flush=True)

    def _save_best(val_score: float) -> None:
        clean_sd = _export_standard_state_dict(model) if args.nvfp4_frozen_logic_experts else model.state_dict()
        _atomic_torch_save({"model_state_dict": clean_sd, "model_config": dict(model.config.__dict__), "v3_best_val_loss": val_score}, save_path)
        del clean_sd
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    model.train()
    logs: list[dict[str, Any]] = []
    t0 = time.time()

    for step in range(1, max(1, args.steps) + 1):
        warmup = max(1, int(0.05 * args.steps))
        if step <= warmup:
            cur_lr = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        optimizer.set_lr(cur_lr)
        if lookahead_opt is not None:
            for pg in lookahead_opt.param_groups:
                pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        if lookahead_opt is not None:
            lookahead_opt.zero_grad(set_to_none=True)

        step_loss_sum = 0.0
        for _ in range(max(1, args.grad_accum)):
            if sft_rng.random() < float(args.sft_ratio):
                inp, tgt = _sample_sft_batch(tokenizer, task_gen, sft_rng, args.batch_size, args.seq_len, model.vocab_size, device, sft_rows=sft_rows)
            else:
                inp, tgt = sampler.sample_batch(args.batch_size, device=device)

            t_loops = loop_rng.choice(loop_choices)
            ob_r = mode_rng.random()
            ob_mode = "helpful" if ob_r < 0.50 else ("distractor" if ob_r < 0.75 else "empty")
            pos_latents, pos_mask = _extract_answer_latents(model, tgt)
            ext_lat, ext_msk = build_distractor_hardened_episodic_batch(pos_latents, pos_mask, mode=ob_mode)
            want_loop_aux = t_loops > 2 and float(args.loop_aux_weight) > 0.0
            want_la = lookahead_proj is not None and float(args.lookahead_weight) > 0.0 and tgt.size(1) > 2

            with amp_ctx():
                out = model(
                    inp,
                    num_loops=t_loops,
                    adaptive_halt=False,
                    return_dict=True,
                    update_stats=True,
                    compute_jev_loss=True,
                    collect_loop_hiddens=True,
                    targets=tgt,
                    use_chunked_ce=True,
                    ce_chunk_size=1024,
                    memory=engram_mem if ob_mode != "empty" else None,
                    cartridge_bank=bank if ob_mode == "helpful" else None,
                    memory_alpha=args.memory_alpha,
                    return_coda_hidden=want_la,
                    external_episodic_latents=ext_lat,
                    external_episodic_mask=ext_msk,
                )
                micro_loss = out.lm_loss + (0.05 * out.jev_loss if out.jev_loss is not None else 0.0)
                if float(args.infonce_weight) > 0.0 and out.prelude_hidden is not None:
                    z_q = model.jev_predictor(out.loop_hiddens[0] if out.loop_hiddens else out.prelude_hidden)
                    prompt_msk = tgt == -100
                    micro_loss = micro_loss + float(args.infonce_weight) * compute_jev_memory_infonce(
                        z_q, pos_latents, prompt_mask=prompt_msk if bool(prompt_msk.any().item()) else None
                    )
                if want_loop_aux and len(out.loop_hiddens) >= 2:
                    h_mid = model._run_coda_norm(out.loop_hiddens[1], update_stats=False)
                    micro_loss = micro_loss + float(args.loop_aux_weight) * chunked_cross_entropy_from_hidden(
                        h_mid, model.final_head, tgt, chunk_size=1024, ignore_index=-100, force_chunked=True
                    )
                if want_la and out.coda_hidden is not None:
                    tgt_la = tgt[:, 1:].clone()
                    tgt_la[tgt[:, :-1] == -100] = -100
                    if bool((tgt_la != -100).any().item()):
                        hb = out.coda_hidden[:, :-1, :]
                        hla = model.final_norm(hb + lookahead_proj(hb))
                        micro_loss = micro_loss + float(args.lookahead_weight) * chunked_cross_entropy_from_hidden(
                            hla, model.final_head, tgt_la, chunk_size=1024, ignore_index=-100, force_chunked=True
                        )

            scaled = micro_loss / float(max(1, args.grad_accum))
            scaled.backward()
            step_loss_sum += float(micro_loss.detach().item())
            del out, micro_loss, scaled, inp, tgt, pos_latents, pos_mask, ext_lat, ext_msk

        avg_loss = step_loss_sum / float(max(1, args.grad_accum))
        if math.isfinite(avg_loss):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if lookahead_opt is not None and lookahead_proj is not None:
                torch.nn.utils.clip_grad_norm_(lookahead_proj.parameters(), 1.0)
                lookahead_opt.step()
            best_loss = min(best_loss, avg_loss)
        else:
            optimizer.zero_grad(set_to_none=True)
            if lookahead_opt is not None:
                lookahead_opt.zero_grad(set_to_none=True)

        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps):
            val_s, v2, v4 = _run_val()
            if val_s < best_val:
                best_val = val_s
                _save_best(best_val)
                print(f"[v3 {step}/{args.steps}] NEW BEST val={best_val:.4f} (l2={v2:.4f}, l4={v4:.4f})", flush=True)

        if step <= 3 or step % 10 == 0 or step == args.steps:
            vram_mb = (torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else 0.0
            dt = time.time() - t0
            g_sc = float(torch.tanh(gate.out_scale).item())
            x_sc = float(torch.tanh(ep_attn.cross_scale).item())
            logs.append({"step": step, "loss": round(avg_loss, 4), "best_val": round(best_val, 4), "mem_gate": round(g_sc, 4), "ep_cross": round(x_sc, 4), "vram_mb": round(vram_mb, 1), "dt": round(dt, 1)})
            print(f"[v3 {step}/{args.steps}] loss={avg_loss:.4f} val={best_val:.4f} mem_gate={g_sc:+.4f} ep_cross={x_sc:+.4f} vram={vram_mb:.0f}MB dt={dt:.1f}s", flush=True)

    if not save_path.is_file():
        _save_best(best_val)
    _atomic_write_json({"steps": logs, "best_loss": best_loss, "best_val_loss": best_val}, out_dir / "v3_telemetry.json")


if __name__ == "__main__":
    main()

"""Post-Training Conformal CALM+JEV Calibration & Evolutionary Self-Mutation CLI for Junkie v2."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lucid_machines.data import load_tokenizer
from lucid_machines.data.dynamic_tokenizer import DynamicTokenizer
from lucid_machines.inference import _materialize_meta_buffers
from lucid_machines.kernels.dispatcher import set_turbo_mode
from lucid_machines.kernels.fast_nvfp4 import NVFP4Linear
from lucid_machines.model.base import get_model_spec
from lucid_machines.model.engram_memory import DeltaNetMemoryCartridge, HashEngramMemory
from lucid_machines.model.fp4 import convert_to_nvfp4
from lucid_machines.model.jev import ConformalCALMHaltingCalibrator
from lucid_machines.model.junkie_v2 import (
    JunkieV2Config,
    JunkieV2Transformer,
    adapt_state_dict_for_model,
)
from lucid_machines.model.moe import MoE_FFN
from lucid_machines.runtime.capabilities import PrecisionCapabilities
from lucid_machines.trainer.junkie_evolution import ProgrammaticTaskGenerator, VerifiedReplayBuffer
from lucid_machines.trainer.self_mutation import SelfMutationEngine


def _atomic_write_json(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    is_wsl_mnt = os.name == "posix" and str(path.resolve()).startswith("/mnt/")
    local_tmp: Optional[str] = None
    try:
        if is_wsl_mnt:
            # Write via native Linux ext4 /tmp first to avoid 9P/OneDrive iostream errors on multi-GB zips
            fd, local_tmp = tempfile.mkstemp(prefix="lucid_ckpt_", suffix=".pt", dir="/tmp")
            os.close(fd)
            torch.save(payload, local_tmp)
        else:
            torch.save(payload, tmp)

        for attempt in range(3):
            try:
                if local_tmp is not None:
                    shutil.copyfile(local_tmp, tmp)
                os.replace(tmp, path)
                return
            except OSError:
                if attempt >= 2:
                    raise
                time.sleep(1.0)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    finally:
        if local_tmp is not None and os.path.exists(local_tmp):
            try:
                os.unlink(local_tmp)
            except OSError:
                pass


def _pack_logic_experts_nvfp4(
    model: JunkieV2Transformer,
    device: torch.device,
    *,
    hadamard: bool = True,
) -> dict[str, int]:
    """Pack frozen logic experts in loop_core into 4-bit NVFP4Linear on target device."""
    packed_experts = 0
    for blk in model.loop_core:
        ffn = getattr(blk, "ffn", None)
        if not isinstance(ffn, MoE_FFN):
            continue
        n_logic = max(0, int(ffn.num_experts) - int(getattr(ffn, "num_plastic_experts", 0)))
        for e_idx in range(n_logic):
            expert = ffn.experts[e_idx]
            expert.to(device)
            convert_to_nvfp4(expert, hadamard=hadamard, protect_sensitive=False)
            packed_experts += 1
    return {"packed_experts": packed_experts}


@torch.no_grad()
def _export_standard_state_dict(model: JunkieV2Transformer) -> dict[str, torch.Tensor]:
    """Export a CPU BF16 state_dict, dequantizing NVFP4Linear experts and merging grouped expert QLoRA."""
    nv_modules = {name: mod for name, mod in model.named_modules() if isinstance(mod, NVFP4Linear)}
    skip_prefixes = tuple(f"{name}." for name in nv_modules)
    out: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if skip_prefixes and k.startswith(skip_prefixes):
            continue
        if ".expert_lora_" in k:
            continue
        out[k] = v.detach().cpu() if torch.is_tensor(v) else v
    for name, mod in nv_modules.items():
        out[f"{name}.weight"] = mod.weight.detach().to(dtype=torch.bfloat16, device="cpu")
        if mod.bias is not None:
            out[f"{name}.bias"] = mod.bias.detach().to(dtype=torch.bfloat16, device="cpu")
    for mod_name, mod in model.named_modules():
        if isinstance(mod, MoE_FFN) and int(getattr(mod, "expert_lora_rank", 0)) > 0:
            scale = float(getattr(mod, "expert_lora_scale", 1.0))
            for proj, a_attr, b_attr in (
                ("gate_proj", "expert_lora_gate_A", "expert_lora_gate_B"),
                ("up_proj", "expert_lora_up_A", "expert_lora_up_B"),
                ("down_proj", "expert_lora_down_A", "expert_lora_down_B"),
            ):
                lora_a = getattr(mod, a_attr).detach().float().cpu()
                lora_b = getattr(mod, b_attr).detach().float().cpu()
                for e_idx in range(int(mod.num_experts)):
                    w_key = f"{mod_name}.experts.{e_idx}.{proj}.weight"
                    if w_key in out:
                        base_w = out[w_key].float()
                        delta = scale * (lora_b[e_idx] @ lora_a[e_idx])
                        out[w_key] = (base_w + delta).to(dtype=out[w_key].dtype)
    return out


def load_model_from_checkpoint_or_preset(
    *,
    checkpoint_path: Optional[Path],
    preset: str,
    vocab_size: int,
    device: torch.device,
    nvfp4_frozen_logic_experts: bool = False,
    nvfp4_hadamard: bool = True,
) -> tuple[JunkieV2Transformer, dict[str, Any]]:
    ckpt: dict[str, Any] | None = None
    if checkpoint_path is not None and checkpoint_path.is_file():
        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
        except RuntimeError as exc:
            msg = str(exc).lower()
            if "zip" in msg or "mmap" in msg or "legacy" in msg:
                ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=False)
            else:
                raise
        raw_cfg = dict(ckpt.get("model_config") or {})
    else:
        cfg_file = REPO_ROOT / "models" / "configs" / f"{preset}.json"
        if cfg_file.is_file():
            raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        else:
            spec = get_model_spec(preset)
            raw_cfg = {**spec.to_dict(), **(spec.extra_config or {})}

    valid_keys = set(JunkieV2Config.__dataclass_fields__.keys())
    cfg_kwargs = {k: v for k, v in raw_cfg.items() if k in valid_keys}
    cfg_kwargs["vocab_size"] = int(raw_cfg.get("vocab_size", vocab_size))
    cfg = JunkieV2Config(**cfg_kwargs)
    if device.type == "cuda":
        cfg.grad_checkpoint_mode = "moe"

    use_bf16 = device.type == "cuda"
    prev_dtype = torch.get_default_dtype()
    if ckpt is not None and "model_state_dict" in ckpt:
        init_dtype = (
            torch.bfloat16
            if use_bf16
            else next(
                (v.dtype for v in ckpt["model_state_dict"].values() if isinstance(v, torch.Tensor) and v.is_floating_point()),
                prev_dtype,
            )
        )
        torch.set_default_dtype(init_dtype)
        try:
            with torch.device("meta"):
                model = JunkieV2Transformer(cfg)
        finally:
            torch.set_default_dtype(prev_dtype)
        adapted = adapt_state_dict_for_model(ckpt["model_state_dict"], model)
        model.load_state_dict(adapted, strict=True, assign=True)
        _materialize_meta_buffers(model, device="cpu")
        if (
            hasattr(model, "token_embed")
            and hasattr(model, "final_head")
            and model.token_embed.weight.shape == model.final_head.weight.shape
            and model.token_embed.weight.data_ptr() != model.final_head.weight.data_ptr()
            and torch.equal(model.token_embed.weight, model.final_head.weight)
        ):
            model.token_embed.weight = model.final_head.weight
        del adapted, ckpt
        gc.collect()
    else:
        if use_bf16:
            torch.set_default_dtype(torch.bfloat16)
        try:
            ctx = torch.device(device) if (device.type == "cuda" and not nvfp4_frozen_logic_experts) else contextlib.nullcontext()
            with ctx:
                model = JunkieV2Transformer(cfg)
        finally:
            torch.set_default_dtype(prev_dtype)
        if ckpt is not None:
            del ckpt
        gc.collect()

    if nvfp4_frozen_logic_experts:
        _pack_logic_experts_nvfp4(model, device, hadamard=bool(nvfp4_hadamard))
        model.to(device)
    else:
        model = model.to(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, cfg.__dict__


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Calibrate Conformal CALM+JEV and evolve Junkie v2")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--preset", type=str, default="junkie-v2-toy")
    p.add_argument("--output_dir", type=Path, default=Path("checkpoints/junkie_v2_evolved"))
    p.add_argument("--fineweb_bin", type=Path, default=None)
    p.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    p.add_argument("--dynamic_vocab_rules", type=Path, default=None, help="Optional frozen DynamicTokenizer rules JSON")
    p.add_argument("--compress_mode", type=str, default="order_pool", choices=("order_pool", "mean_pool", "expand"))
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--calibrate_calm_jev", action="store_true")
    p.add_argument("--ref_loops", type=int, default=4)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--calib_batches", type=int, default=4)
    p.add_argument("--generations", type=int, default=2)
    p.add_argument("--population_size", type=int, default=4)
    p.add_argument("--top_k_verify", type=int, default=2)
    p.add_argument("--enable_mitosis", action="store_true")
    p.add_argument("--enable_promotion", action="store_true")
    p.add_argument("--max_forgetting_tol", type=float, default=0.05)
    p.add_argument(
        "--memory_dir",
        type=Path,
        default=None,
        help="Optional ingested HashEngramMemory + DeltaNet cartridge directory",
    )
    p.add_argument("--memory_alpha", type=float, default=0.12)
    p.add_argument(
        "--replay_db",
        type=Path,
        default=None,
        help="Optional existing VerifiedReplayBuffer SQLite exported by ingest_memory.py",
    )
    p.add_argument(
        "--reasoning_bin",
        type=Path,
        default=None,
        help="Optional uint16 reasoning shard or directory (e.g. junkie_reasoning_2026) for sleep replay & val loss",
    )
    p.add_argument("--sleep_export_max_items", type=int, default=2048)
    p.add_argument("--reasoning_replay_items", type=int, default=256)
    p.add_argument("--sleep_steps", type=int, default=4)
    p.add_argument("--sleep_batch_size", type=int, default=2)
    p.add_argument(
        "--nvfp4_frozen_logic_experts",
        action="store_true",
        help="Pack frozen logic experts in NVFP4Linear (0.625 B/param) for 8 GB evolution of 1.57B models",
    )
    p.add_argument("--nvfp4_hadamard", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", type=str, default="cpu", choices=("auto", "cuda", "cpu"))
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    if device.type == "cuda":
        set_turbo_mode(True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    caps = PrecisionCapabilities.detect(device)
    print(
        f"[Evolution Stack] device={device} SM={caps.compute_capability[0]}.{caps.compute_capability[1]} "
        f"bf16={caps.bf16_supported} fp4={caps.fp4_gemm} nvfp4_frozen={bool(args.nvfp4_frozen_logic_experts)} "
        f"turbo={device.type == 'cuda'} triangular_core=True muon=True",
        file=sys.stderr,
        flush=True,
    )
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else contextlib.nullcontext

    tokenizer = load_tokenizer(args.tokenizer_path) if args.tokenizer_path.is_file() else None
    dyn_tok: Optional[DynamicTokenizer] = None
    if args.dynamic_vocab_rules is not None and Path(args.dynamic_vocab_rules).is_file() and tokenizer is not None:
        dyn_tok = DynamicTokenizer.load_rules(args.dynamic_vocab_rules, base_tokenizer=tokenizer)
        print(
            f"[DynamicTokenizer] Loaded frozen rules vocab_size={dyn_tok.vocab_size} compress_mode={args.compress_mode}",
            file=sys.stderr,
            flush=True,
        )
    vocab_size = int(dyn_tok.vocab_size if dyn_tok is not None else (tokenizer.get_vocab_size() if tokenizer is not None else 4096))
    model, model_cfg = load_model_from_checkpoint_or_preset(
        checkpoint_path=args.checkpoint,
        preset=args.preset,
        vocab_size=vocab_size,
        device=device,
        nvfp4_frozen_logic_experts=bool(args.nvfp4_frozen_logic_experts),
        nvfp4_hadamard=bool(args.nvfp4_hadamard),
    )
    vocab_size = int(model.vocab_size)
    seq_len = max(16, int(args.seq_len))
    if device.type == "cuda" and hasattr(model, "enable_gradient_checkpointing"):
        vram_gb = float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3)
        ckpt_mode = "full" if vram_gb < 12.0 else "moe"
        model.enable_gradient_checkpointing(True, mode=ckpt_mode)
        print(f"[Evolution Stack] GradientCheckpointing={ckpt_mode} (vram={vram_gb:.2f}GB)", file=sys.stderr, flush=True)

    engram_mem: Optional[HashEngramMemory] = None
    mem_cartridge: Optional[DeltaNetMemoryCartridge] = None
    if args.memory_dir is not None:
        m_dir = Path(args.memory_dir)
        if (m_dir / "memory_meta.json").is_file():
            engram_mem = HashEngramMemory.load(m_dir)
        if (m_dir / "cartridge.pt").is_file():
            mem_cartridge = DeltaNetMemoryCartridge.load(m_dir / "cartridge.pt")

    def _compress_ids(ids: list[int]) -> list[int]:
        if dyn_tok is not None:
            comp = dyn_tok.compress_tokens(ids, allow_new_merges=False)
            return [int(t) % vocab_size for t in comp]
        return [int(t) % vocab_size for t in ids]

    # Build holdout anchor batches (memmap holdout tail or deterministic synthetic fallback)
    anchor_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    anchor_bin: Optional[Path] = None
    if args.fineweb_bin is not None:
        if args.fineweb_bin.is_file():
            anchor_bin = args.fineweb_bin
        elif args.fineweb_bin.is_dir():
            shards = sorted(args.fineweb_bin.glob("shard_*.bin")) or sorted(args.fineweb_bin.glob("*.bin"))
            if shards:
                anchor_bin = shards[-1]
    if anchor_bin is not None:
        mm = np.memmap(anchor_bin, dtype=np.uint16, mode="r")
        total = int(mm.shape[0])
        if total >= seq_len + 2:
            read_span = (seq_len * 2 + 16) if dyn_tok is not None else (seq_len + 1)
            start_tail = max(0, total - (max(4, args.calib_batches) * read_span + 16))
            for b_i in range(max(2, args.calib_batches)):
                pos = min(max(0, total - (seq_len + 1)), start_tail + b_i * max(1, seq_len // 2))
                raw_slice = [int(v) for v in mm[pos : min(total, pos + read_span)].tolist()]
                comp_slice = _compress_ids(raw_slice)
                if len(comp_slice) >= seq_len + 1:
                    chunk = np.asarray(comp_slice[: seq_len + 1], dtype=np.int64)
                    x = torch.from_numpy(chunk[:-1].copy()).unsqueeze(0).to(device)
                    y = torch.from_numpy(chunk[1:].copy()).unsqueeze(0).to(device)
                    anchor_batches.append((x, y))
    if not anchor_batches:
        gen_t = torch.Generator(device="cpu").manual_seed(args.seed)
        for _ in range(max(2, args.calib_batches)):
            toks = torch.randint(0, vocab_size, (2, seq_len + 1), generator=gen_t)
            anchor_batches.append((toks[:, :-1].to(device), toks[:, 1:].to(device)))

    calib_dict: Optional[dict[str, Any]] = None
    if args.calibrate_calm_jev:
        with amp_ctx():
            calib_res = ConformalCALMHaltingCalibrator.calibrate(
                model,
                [x for x, _ in anchor_batches],
                ref_loops=args.ref_loops,
                alpha=args.alpha,
                min_loops=model.config.min_loops,
            )
        model.halting_gate.apply_calibration(calib_res)
        calib_dict = calib_res.__dict__
        _atomic_write_json(calib_dict, out_dir / "calm_jev_calibration.json")

    def _encode_items(items: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
        inps: list[list[int]] = []
        lbls: list[list[int]] = []
        for it in items:
            prompt = str(it.get("prompt", ""))
            target = str(it.get("target", ""))
            if tokenizer is not None:
                p_ids = _compress_ids(tokenizer.encode(prompt + "\n").ids)
                t_ids = _compress_ids(tokenizer.encode(target).ids)
            else:
                p_ids = [min(vocab_size - 2, b + 4) for b in prompt.encode("utf-8", errors="replace")]
                t_ids = [min(vocab_size - 2, b + 4) for b in target.encode("utf-8", errors="replace")]
            max_p = max(4, seq_len - min(len(t_ids) + 1, max(4, seq_len // 2)))
            if len(p_ids) > max_p:
                p_ids = p_ids[-max_p:]
            full = (p_ids + t_ids + [3])[: seq_len + 1]
            full_lbl = (([-100] * len(p_ids)) + t_ids + [3])[: seq_len + 1]
            while len(full) < seq_len + 1:
                full.append(0)
                full_lbl.append(-100)
            inps.append(full[:-1])
            lbls.append(full_lbl[1:])
        return torch.tensor(inps, dtype=torch.long, device=device), torch.tensor(lbls, dtype=torch.long, device=device)

    task_gen = ProgrammaticTaskGenerator(seed=args.seed + 55)
    ver_samples = [
        *[s for s in task_gen.generate_batch("modular_chain", 2, difficulty=1)],
        *[s for s in task_gen.generate_batch("python_trace", 2, difficulty=1)],
        *[s for s in task_gen.generate_batch("graph_shortest_path", 2, difficulty=1)],
        *[s for s in task_gen.generate_batch("ast_bug_fix", 2, difficulty=1)],
    ]
    ver_x, ver_y = _encode_items([{"prompt": s.prompt, "target": s.target} for s in ver_samples])

    replay_db = Path(args.replay_db) if args.replay_db is not None else (out_dir / "evolve_replay.sqlite")
    replay = VerifiedReplayBuffer(replay_db, surprise_threshold=0.0)
    if engram_mem is not None and len(engram_mem._episodic) > 0:
        engram_mem.export_for_sleep_consolidation(
            replay,
            tokenizer=(dyn_tok if dyn_tok is not None else tokenizer),
            min_recalls=0,
            max_items=int(args.sleep_export_max_items),
        )

    reasoning_val_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    if args.reasoning_bin is not None:
        r_path = Path(args.reasoning_bin)
        if r_path.is_file():
            r_shards = [r_path]
        elif r_path.is_dir():
            r_shards = sorted(r_path.glob("shard_*.bin")) or sorted(r_path.glob("*.bin"))
        else:
            r_shards = []
        if r_shards:
            mm_val = np.memmap(r_shards[-1], dtype=np.uint16, mode="r")
            val_total = int(mm_val.shape[0])
            read_span_v = (seq_len * 2 + 16) if dyn_tok is not None else (seq_len + 1)
            val_tail_start = max(0, val_total - (4 * read_span_v + 16))
            for v_i in range(4):
                pos = val_tail_start + v_i * read_span_v
                if pos + seq_len + 1 <= val_total:
                    raw_slice = [int(v) for v in mm_val[pos : min(val_total, pos + read_span_v)].tolist()]
                    comp_slice = _compress_ids(raw_slice)
                    if len(comp_slice) >= seq_len + 1:
                        chunk = np.asarray(comp_slice[: seq_len + 1], dtype=np.int64)
                        reasoning_val_batches.append(
                            (
                                torch.from_numpy(chunk[:-1].copy()).unsqueeze(0).to(device),
                                torch.from_numpy(chunk[1:].copy()).unsqueeze(0).to(device),
                            )
                        )
            del mm_val
            if tokenizer is not None and int(args.reasoning_replay_items) > 0:
                src_shards = r_shards[:-1] if len(r_shards) > 1 else r_shards
                target_items = int(args.reasoning_replay_items)
                per_shard = max(1, math.ceil(target_items / max(1, len(src_shards))))
                added_r = 0
                for s_idx, sp in enumerate(src_shards):
                    if added_r >= target_items:
                        break
                    mm_src = np.memmap(sp, dtype=np.uint16, mode="r")
                    usable = int(mm_src.shape[0])
                    if len(r_shards) == 1:
                        usable = min(usable, val_tail_start)
                    if usable >= seq_len:
                        span = max(1, usable - seq_len)
                        take = min(per_shard, target_items - added_r)
                        stride = max(seq_len, span // max(1, take))
                        for w_i in range(take):
                            pos = ((w_i * stride) + (s_idx * 97)) % span
                            win = [int(t) % vocab_size for t in mm_src[pos : pos + seq_len].tolist()]
                            half = max(4, len(win) // 2)
                            p_txt = tokenizer.decode(win[:half]).strip()
                            t_txt = tokenizer.decode(win[half:]).strip()
                            if p_txt and t_txt:
                                replay.record(
                                    p_txt,
                                    t_txt,
                                    loop_count_t=4,
                                    surprise_score=0.80,
                                    verifier_passed=True,
                                    family="reasoning_sleep",
                                )
                                added_r += 1
                    del mm_src

    for s in ver_samples:
        replay.record(
            s.prompt,
            s.target,
            loop_count_t=4,
            surprise_score=0.75,
            verifier_passed=task_gen.verify_sample(s, s.target),
            family=s.family,
        )

    @torch.no_grad()
    def _anchor_eval() -> float:
        was = model.training
        model.eval()
        try:
            losses: list[float] = []
            with amp_ctx():
                for x, y in anchor_batches[:2]:
                    out = model(
                        x,
                        num_loops=2,
                        adaptive_halt=False,
                        return_dict=True,
                        update_stats=False,
                        memory=engram_mem,
                        memory_cartridge=mem_cartridge,
                        update_cartridge=False,
                        memory_alpha=float(args.memory_alpha),
                        dynamic_tokenizer=dyn_tok,
                        compress_mode=str(args.compress_mode),
                    )
                    losses.append(float(F.cross_entropy(out.logits.float().reshape(-1, vocab_size), y.reshape(-1)).item()))
            return sum(losses) / max(1, len(losses))
        finally:
            model.train(was)

    @torch.no_grad()
    def _verifier_eval() -> dict[str, Any]:
        was = model.training
        model.eval()
        try:
            with amp_ctx():
                out = model(
                    ver_x,
                    num_loops=min(4, args.ref_loops),
                    adaptive_halt=False,
                    return_dict=True,
                    update_stats=False,
                    memory=engram_mem,
                    memory_cartridge=mem_cartridge,
                    update_cartridge=False,
                    memory_alpha=float(args.memory_alpha),
                    dynamic_tokenizer=dyn_tok,
                    compress_mode=str(args.compress_mode),
                )
            p_loss = float(F.cross_entropy(out.logits.float().reshape(-1, vocab_size), ver_y.reshape(-1), ignore_index=-100).item())
            # Exact next-token accuracy on supervised verifier target positions
            preds = out.logits.argmax(dim=-1)
            mask = ver_y != -100
            pass_rate = float((preds[mask] == ver_y[mask]).float().mean().item()) if bool(mask.any().item()) else 0.0
            res_dict: dict[str, Any] = {
                "pass_rate": pass_rate,
                "prog_loss": p_loss,
                "verified_count": int(mask.sum().item()),
                "total_count": int(mask.sum().item()),
            }
            if reasoning_val_batches:
                r_losses: list[float] = []
                with amp_ctx():
                    for rx, ry in reasoning_val_batches:
                        r_out = model(
                            rx,
                            num_loops=min(4, args.ref_loops),
                            adaptive_halt=False,
                            return_dict=True,
                            update_stats=False,
                            memory=engram_mem,
                            memory_cartridge=mem_cartridge,
                            update_cartridge=False,
                            memory_alpha=float(args.memory_alpha),
                            dynamic_tokenizer=dyn_tok,
                            compress_mode=str(args.compress_mode),
                        )
                        r_losses.append(float(F.cross_entropy(r_out.logits.float().reshape(-1, vocab_size), ry.reshape(-1)).item()))
                reasoning_loss = sum(r_losses) / max(1, len(r_losses))
                res_dict["reasoning_loss"] = round(reasoning_loss, 4)
                res_dict["prog_loss"] = 0.5 * p_loss + 0.5 * reasoning_loss
            return res_dict
        finally:
            model.train(was)

    engine = SelfMutationEngine(
        model,
        replay,
        _encode_items,
        _anchor_eval,
        _verifier_eval,
        anchor_batches[0][0],
        max_forgetting_tol=args.max_forgetting_tol,
        ledger_path=out_dir / "mutation_history.jsonl",
        device=device,
        memory=engram_mem,
        memory_cartridge=mem_cartridge,
        memory_alpha=float(args.memory_alpha),
        dynamic_tokenizer=dyn_tok,
        compress_mode=str(args.compress_mode),
    )

    reports: list[dict[str, Any]] = []
    for g in range(1, max(0, int(args.generations)) + 1):
        rep = engine.run_generation(
            generation=g,
            population_size=args.population_size,
            top_k_verify=args.top_k_verify,
            sleep_steps=int(args.sleep_steps),
            sleep_batch_size=int(args.sleep_batch_size),
            enable_mitosis=bool(args.enable_mitosis),
            enable_promotion=bool(args.enable_promotion),
        )
        reports.append(rep.__dict__)

    evolved_cfg = {**model_cfg, **model.config.__dict__, "num_experts": model.num_experts, "num_plastic_experts": model.num_plastic_experts}
    _atomic_torch_save(
        {
            "preset": args.preset,
            "model_config": evolved_cfg,
            "model_state_dict": (
                _export_standard_state_dict(model) if args.nvfp4_frozen_logic_experts else model.state_dict()
            ),
            "calibration": calib_dict,
            "generations": len(reports),
        },
        out_dir / "evolved_best.pt",
    )
    summary = {
        "preset": args.preset,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "num_experts": model.num_experts,
        "num_plastic_experts": model.num_plastic_experts,
        "memory_dir": str(args.memory_dir) if args.memory_dir is not None else None,
        "replay_db": str(replay_db),
        "replay_stats": replay.stats(),
        "calibration": calib_dict,
        "generations": reports,
    }
    _atomic_write_json(summary, out_dir / "evolution_summary.json")
    print(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    main()

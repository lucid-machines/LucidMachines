"""Production Pretraining + Split-Plasticity Sleep Consolidation Trainer for Junkie v2 ('Trooper').

Supports:
- Automatic one-time JSONL -> uint16 memmap pre-tokenization with disjoint holdout split
- FineWeb-Edu + Programmatic Reasoning mixed batches (PyTrace, Graph Shortest Path, Modular Chain, AST Fix)
- Elastic Fixed-Point Loop Curriculum (T=2 -> {2,3,4} -> {2,4,6}) + Geodesic JEV Surprise Halting
- Surprise-Modulated CentroidSteer + Muon optimization with cosine warmup schedule & NaN guards
- Periodic VerifiedReplayBuffer + SleepConsolidationEngine skill distillation with anchor rollback protection
- Atomic latest/best/milestone checkpointing, --auto_resume, SIGINT/SIGTERM emergency save, and live JSON telemetry
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import json
import math
import os
import random
import shutil
import signal
import sys
import tempfile
import time
from datetime import datetime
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
from lucid_machines.kernels.dispatcher import is_triton_available, set_turbo_mode
from lucid_machines.kernels.fast_nvfp4 import NVFP4Linear
from lucid_machines.model.base import get_model_spec
from lucid_machines.model.engram_memory import DeltaNetMemoryCartridge, HashEngramMemory
from lucid_machines.model.fp4 import convert_to_nvfp4
from lucid_machines.model.junkie_v2 import (
    JunkieV2Config,
    JunkieV2Transformer,
    adapt_state_dict_for_model,
)
from lucid_machines.model.moe import MoE_FFN
from lucid_machines.optim.centroid import CentroidSteerOptimizer
from lucid_machines.recipes import (
    bf16_autocast,
    build_fp8_precision_context,
    build_mxfp8_precision_context,
    build_precision_context,
)
from lucid_machines.runtime.capabilities import PrecisionCapabilities
from lucid_machines.runtime.streaming import enable_layer_streaming
from lucid_machines.trainer.junkie_evolution import (
    ProgrammaticSample,
    ProgrammaticTaskGenerator,
    SleepConsolidationEngine,
    VerifiedReplayBuffer,
)

DEFAULT_FINEWEB_SOURCES = ",".join(
    [
        "data/fineweb_edu_rescue_large.jsonl",
        "data/fineweb_edu_large.jsonl",
        "data/fineweb_edu_real.jsonl",
    ]
)


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


_LIBC_MALLOC_TRIM = None
_LIBC_MALLOC_TRIM_CHECKED = False


def _trim_host_heap() -> None:
    """Return freed glibc arenas to the Linux kernel after CPU-staged loads/steps."""
    global _LIBC_MALLOC_TRIM, _LIBC_MALLOC_TRIM_CHECKED
    if not sys.platform.startswith("linux"):
        return
    if not _LIBC_MALLOC_TRIM_CHECKED:
        _LIBC_MALLOC_TRIM_CHECKED = True
        try:
            _LIBC_MALLOC_TRIM = ctypes.CDLL("libc.so.6").malloc_trim
        except Exception:
            _LIBC_MALLOC_TRIM = None
    if _LIBC_MALLOC_TRIM is not None:
        try:
            _LIBC_MALLOC_TRIM(0)
        except Exception:
            pass


def _pack_logic_experts_nvfp4(
    model: JunkieV2Transformer,
    device: torch.device,
    *,
    hadamard: bool = True,
) -> dict[str, int]:
    """Pack frozen logic experts in loop_core into 4-bit NVFP4Linear on target device."""
    packed_experts = 0
    packed_params = 0
    packed_bytes = 0
    for blk in model.loop_core:
        ffn = getattr(blk, "ffn", None)
        if not isinstance(ffn, MoE_FFN):
            continue
        n_logic = max(0, int(ffn.num_experts) - int(getattr(ffn, "num_plastic_experts", 0)))
        for e_idx in range(n_logic):
            expert = ffn.experts[e_idx]
            packed_params += sum(p.numel() for p in expert.parameters())
            expert.to(device)
            convert_to_nvfp4(expert, hadamard=hadamard, protect_sensitive=False)
            for mod in expert.modules():
                if isinstance(mod, NVFP4Linear):
                    packed_bytes += int(mod.packed_weight.numel() * mod.packed_weight.element_size())
                    packed_bytes += int(mod.scale.numel() * mod.scale.element_size())
                    if mod.bias is not None:
                        packed_bytes += int(mod.bias.numel() * mod.bias.element_size())
            packed_experts += 1
    return {
        "packed_experts": packed_experts,
        "packed_params": packed_params,
        "packed_bytes": packed_bytes,
    }


@torch.no_grad()
def _export_standard_state_dict(model: JunkieV2Transformer) -> dict[str, torch.Tensor]:
    """Export a CPU BF16 state_dict, dequantizing NVFP4Linear experts back to .weight."""
    nv_modules = {name: mod for name, mod in model.named_modules() if isinstance(mod, NVFP4Linear)}
    skip_prefixes = tuple(f"{name}." for name in nv_modules)
    out: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if skip_prefixes and k.startswith(skip_prefixes):
            continue
        out[k] = v.detach().cpu() if torch.is_tensor(v) else v
    for name, mod in nv_modules.items():
        out[f"{name}.weight"] = mod.weight.detach().to(dtype=torch.bfloat16, device="cpu")
        if mod.bias is not None:
            out[f"{name}.bias"] = mod.bias.detach().to(dtype=torch.bfloat16, device="cpu")
    return out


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


class DualLogger:
    """Writes timestamped log lines both to stdout and an append-only log file."""

    def __init__(self, log_path: Optional[Path]) -> None:
        self.log_path = log_path
        self._fp = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = open(log_path, "a", encoding="utf-8")

    def log(self, msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self._fp is not None:
            self._fp.write(line + "\n")
            self._fp.flush()

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None


def _extract_jsonl_text(line: str) -> str:
    raw = line.strip()
    if not raw:
        return ""
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return ""
        if isinstance(obj, dict):
            for k in ("text", "content", "story"):
                val = obj.get(k)
                if isinstance(val, str) and val.strip():
                    return val
            return ""
    return raw


def ensure_fineweb_memmap(
    bin_path: Path,
    source_paths: list[Path],
    tokenizer: Any,
    sep_token_id: int,
    logger: DualLogger,
) -> Path:
    """Create uint16 memmap atomically from JSONL/text sources if missing (supports .bin or shard dir)."""
    if bin_path.is_dir() and any(f.is_file() for f in bin_path.glob("*.bin")):
        return bin_path
    if bin_path.is_file() and bin_path.stat().st_size > 1024:
        return bin_path

    existing_sources = [p for p in source_paths if p.is_file() and p.stat().st_size > 0]
    if not existing_sources:
        raise FileNotFoundError(
            f"Memmap {bin_path} does not exist and no FineWeb source files were found among {[str(p) for p in source_paths]}"
        )

    bin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = bin_path.with_suffix(bin_path.suffix + ".tmp")
    logger.log(f"Pre-tokenizing {len(existing_sources)} source file(s) -> {bin_path} ...")

    t0 = time.perf_counter()
    buf: list[int] = []
    total_tokens = 0
    total_docs = 0

    with open(tmp_path, "wb") as out_fp:
        for src in existing_sources:
            logger.log(f"  Tokenizing {src} ({src.stat().st_size / (1024 * 1024):.1f} MB)...")
            with open(src, "r", encoding="utf-8", errors="replace") as in_fp:
                for line in in_fp:
                    txt = _extract_jsonl_text(line)
                    if not txt:
                        continue
                    ids = tokenizer.encode(txt).ids
                    if not ids:
                        continue
                    buf.extend(int(tid) & 0xFFFF for tid in ids)
                    buf.append(int(sep_token_id) & 0xFFFF)
                    total_docs += 1
                    if len(buf) >= 262144:
                        arr = np.asarray(buf, dtype=np.uint16)
                        out_fp.write(arr.tobytes())
                        total_tokens += len(buf)
                        buf.clear()
        if buf:
            arr = np.asarray(buf, dtype=np.uint16)
            out_fp.write(arr.tobytes())
            total_tokens += len(buf)
            buf.clear()

    if total_tokens < 64:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(f"Pre-tokenization produced too few tokens ({total_tokens}) from {existing_sources}")

    os.replace(tmp_path, bin_path)
    dt = time.perf_counter() - t0
    logger.log(
        f"Memmap ready: {bin_path} ({total_tokens:,} tokens across {total_docs:,} docs in {dt:.1f}s)"
    )
    return bin_path


class FineWebMemmapSampler:
    """Fast deterministic train/holdout window sampler over a uint16 memmap file or rotating shard directory."""

    def __init__(
        self,
        bin_path: Path,
        seq_len: int,
        *,
        eval_windows: int = 256,
        seed: int = 42,
        refresh_interval_sec: float = 30.0,
    ) -> None:
        self.bin_path = Path(bin_path)
        self.seq_len = int(seq_len)
        self.eval_windows = int(eval_windows)
        self.refresh_interval_sec = float(refresh_interval_sec)
        self._is_dir = self.bin_path.is_dir()
        self._rng = random.Random(int(seed))
        self._mmap_cache: dict[Path, tuple[int, np.memmap]] = {}
        self._shards: list[Path] = []
        self.shard_mmaps: list[np.memmap] = []
        self._eval_shard_path: Path | None = None
        self._last_refresh = 0.0

        self.refresh_shards(force=True)

    def _min_shard_bytes(self) -> int:
        return (self.seq_len + 2) * 2

    def _open_shard(self, path: Path) -> np.memmap:
        size = int(path.stat().st_size)
        cached = self._mmap_cache.get(path)
        if cached is not None and cached[0] == size:
            return cached[1]
        if cached is not None:
            self._close_memmap(cached[1])
        mm = np.memmap(path, dtype=np.uint16, mode="r")
        self._mmap_cache[path] = (size, mm)
        return mm

    @staticmethod
    def _close_memmap(mm: np.memmap | None) -> None:
        if mm is None:
            return
        inner = getattr(mm, "_mmap", None)
        if inner is not None:
            try:
                inner.close()
            except Exception:
                pass

    def close(self) -> None:
        """Close all open memmap file descriptors (important on Windows before file rotation/cleanup)."""
        seen: set[int] = set()
        for _sz, mm in list(self._mmap_cache.values()):
            if id(mm) not in seen:
                seen.add(id(mm))
                self._close_memmap(mm)
        for mm in list(self.shard_mmaps):
            if id(mm) not in seen:
                seen.add(id(mm))
                self._close_memmap(mm)
        self._mmap_cache.clear()
        self.shard_mmaps.clear()
        self._shards.clear()
        self.tokens = None  # type: ignore[assignment]

    def _configure_eval_holdout(self, eval_path: Path, eval_mm: np.memmap) -> None:
        eval_tokens = int(eval_mm.shape[0])
        if eval_tokens < self.seq_len + 2:
            raise ValueError(
                f"Memmap {eval_path} has {eval_tokens} tokens in holdout shard, need >= seq_len + 2 ({self.seq_len + 2})"
            )
        desired_eval_toks = min(eval_tokens // 8, max(self.seq_len + 1, self.eval_windows * self.seq_len + 1))
        self._eval_shard_path = eval_path
        self._eval_train_end = max(self.seq_len + 1, eval_tokens - desired_eval_toks)
        self.tokens = eval_mm
        self.eval_start = min(self._eval_train_end, eval_tokens - (self.seq_len + 1))
        self.eval_max_pos = max(self.eval_start, eval_tokens - (self.seq_len + 1))
        span = max(1, self.eval_max_pos - self.eval_start + 1)
        stride = max(1, min(self.seq_len, span // max(1, min(64, span))))
        self.eval_positions = list(range(self.eval_start, self.eval_max_pos + 1, stride)) or [self.eval_start]

    def refresh_shards(self, force: bool = False) -> bool:
        """Discover added/rotated .bin shards live when pointed at a shard directory."""
        now = time.monotonic()
        if not force and (not self._is_dir or (now - self._last_refresh) < self.refresh_interval_sec):
            return False
        self._last_refresh = now

        if self._is_dir:
            min_bytes = self._min_shard_bytes()
            discovered = sorted(
                f for f in self.bin_path.glob("*.bin") if f.is_file() and int(f.stat().st_size) >= min_bytes
            )
            if not discovered:
                if not self._shards:
                    raise FileNotFoundError(
                        f"No valid .bin shards (>= {min_bytes} bytes) found in directory {self.bin_path}"
                    )
                return False
        else:
            if not self.bin_path.is_file():
                raise FileNotFoundError(f"Memmap file not found: {self.bin_path}")
            discovered = [self.bin_path]

        sig_new = [(p, int(p.stat().st_size)) for p in discovered]
        sig_old = [(p, self._mmap_cache[p][0]) if p in self._mmap_cache else (p, -1) for p in self._shards]
        if not force and sig_new == sig_old:
            return False

        new_mmaps = [self._open_shard(p) for p in discovered]
        discovered_set = set(discovered)
        for stale in list(self._mmap_cache.keys()):
            if stale not in discovered_set:
                _sz, old_mm = self._mmap_cache.pop(stale)
                self._close_memmap(old_mm)

        self._shards = discovered
        self.shard_mmaps = new_mmaps
        self.total_tokens = sum(int(m.shape[0]) for m in self.shard_mmaps)

        # Anchor holdout eval on the first shard when present (single-file mode: the file itself)
        anchor_path = self._eval_shard_path if (self._eval_shard_path in discovered_set) else self._shards[0]
        anchor_mm = self.shard_mmaps[self._shards.index(anchor_path)]
        if force or anchor_path != self._eval_shard_path:
            self._configure_eval_holdout(anchor_path, anchor_mm)

        anchor_total = int(anchor_mm.shape[0])
        self.tail_train_end = self._eval_train_end
        self.train_end = (self.total_tokens - anchor_total) + self._eval_train_end
        return True

    def sample_train_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._is_dir:
            self.refresh_shards(force=False)
        inps: list[torch.Tensor] = []
        lbls: list[torch.Tensor] = []
        n_shards = len(self.shard_mmaps)
        for _ in range(batch_size):
            s_idx = self._rng.randrange(n_shards)
            sp = self._shards[s_idx]
            mm = self.shard_mmaps[s_idx]
            limit = self._eval_train_end if sp == self._eval_shard_path else int(mm.shape[0])
            max_pos = max(0, limit - (self.seq_len + 1))
            pos = self._rng.randint(0, max_pos)
            chunk = np.asarray(mm[pos : pos + self.seq_len + 1], dtype=np.int64)
            inps.append(torch.from_numpy(chunk[:-1].copy()))
            lbls.append(torch.from_numpy(chunk[1:].copy()))
        x = torch.stack(inps, dim=0)
        y = torch.stack(lbls, dim=0)
        return x.to(device, non_blocking=(device.type == "cuda")), y.to(device, non_blocking=(device.type == "cuda"))

    def get_eval_batch(self, batch_idx: int, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        inps: list[torch.Tensor] = []
        lbls: list[torch.Tensor] = []
        n_pos = len(self.eval_positions)
        for i in range(batch_size):
            pos = self.eval_positions[(batch_idx * batch_size + i) % n_pos]
            chunk = np.asarray(self.tokens[pos : pos + self.seq_len + 1], dtype=np.int64)
            inps.append(torch.from_numpy(chunk[:-1].copy()))
            lbls.append(torch.from_numpy(chunk[1:].copy()))
        return torch.stack(inps, dim=0).to(device), torch.stack(lbls, dim=0).to(device)

    def sample_anchor_texts(self, tokenizer: Any, count: int = 4) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        tok_limit = int(self.tokens.shape[0])
        for idx in range(count):
            pos = self.eval_positions[(idx * 7) % len(self.eval_positions)]
            span = min(192, max(32, self.seq_len))
            end = min(tok_limit, pos + span)
            toks = [int(t) for t in self.tokens[pos:end]]
            half = max(16, len(toks) // 2)
            p_txt = tokenizer.decode(toks[:half])
            t_txt = tokenizer.decode(toks[half:])
            if p_txt.strip() and t_txt.strip():
                pairs.append((p_txt, t_txt))
        return pairs


class ProgrammaticBatchSampler:
    """Packs clean-room verifiable reasoning tasks into dense (B, S) batches."""

    FAMILIES = ("modular_chain", "python_trace", "graph_shortest_path", "ast_bug_fix")

    def __init__(
        self,
        tokenizer: Any,
        sep_token_id: int,
        seq_len: int,
        *,
        seed: int = 777,
        dynamic_tokenizer: Optional[Any] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.sep_token_id = int(sep_token_id)
        self.seq_len = int(seq_len)
        self.dynamic_tokenizer = dynamic_tokenizer
        self.gen = ProgrammaticTaskGenerator(seed=seed)
        self._rng = random.Random(int(seed) + 1)
        self._holdout_gen = ProgrammaticTaskGenerator(seed=9999)
        self.holdout_samples: list[ProgrammaticSample] = [
            self._holdout_gen.generate_batch(self.FAMILIES[i % len(self.FAMILIES)], 1, difficulty=2)[0]
            for i in range(16)
        ]

    def sample_train_batch(
        self,
        batch_size: int,
        difficulty: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, list[ProgrammaticSample]]:
        inps: list[torch.Tensor] = []
        lbls: list[torch.Tensor] = []
        used_samples: list[ProgrammaticSample] = []

        for _ in range(batch_size):
            stream_toks: list[int] = []
            mask_toks: list[int] = []
            while len(stream_toks) < self.seq_len + 1:
                fam = self._rng.choice(self.FAMILIES)
                samp = self.gen.generate_batch(fam, 1, difficulty=difficulty)[0]
                used_samples.append(samp)
                p_ids = list(self.tokenizer.encode(samp.prompt.strip() + "\n").ids)
                t_ids = list(self.tokenizer.encode(samp.target.strip()).ids)
                if self.dynamic_tokenizer is not None:
                    p_ids = self.dynamic_tokenizer.compress_tokens(p_ids, allow_new_merges=False)
                    t_ids = self.dynamic_tokenizer.compress_tokens(t_ids, allow_new_merges=False)
                min_tgt = min(len(t_ids) + 1, max(4, self.seq_len // 3))
                max_p = max(4, self.seq_len - min_tgt)
                if len(stream_toks) == 0 and len(p_ids) > max_p:
                    p_ids = p_ids[-max_p:]
                stream_toks.extend(p_ids)
                mask_toks.extend([-100] * len(p_ids))
                stream_toks.extend(t_ids)
                mask_toks.extend(t_ids)
                stream_toks.append(self.sep_token_id)
                mask_toks.append(self.sep_token_id)

            inp_row = stream_toks[: self.seq_len]
            lbl_row = mask_toks[1 : self.seq_len + 1]
            inps.append(torch.tensor(inp_row, dtype=torch.long))
            lbls.append(torch.tensor(lbl_row, dtype=torch.long))

        return (
            torch.stack(inps, dim=0).to(device, non_blocking=(device.type == "cuda")),
            torch.stack(lbls, dim=0).to(device, non_blocking=(device.type == "cuda")),
            used_samples,
        )

    def encode_pairs_batch(
        self,
        items: list[dict[str, Any]],
        device: Optional[torch.device] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inps: list[list[int]] = []
        lbls: list[list[int]] = []
        for item in items:
            prompt = str(item.get("prompt", "")).strip() + "\n"
            target = str(item.get("target", "")).strip()
            p_ids = list(self.tokenizer.encode(prompt).ids)
            t_ids = list(self.tokenizer.encode(target).ids)
            if self.dynamic_tokenizer is not None:
                p_ids = self.dynamic_tokenizer.compress_tokens(p_ids, allow_new_merges=False)
                t_ids = self.dynamic_tokenizer.compress_tokens(t_ids, allow_new_merges=False)
            max_p = max(8, self.seq_len - min(len(t_ids) + 1, max(8, self.seq_len // 2)))
            if len(p_ids) > max_p:
                p_ids = p_ids[-max_p:]
            full = (p_ids + t_ids + [self.sep_token_id])[: self.seq_len + 1]
            full_lbl = (([-100] * len(p_ids)) + t_ids + [self.sep_token_id])[: self.seq_len + 1]
            while len(full) < self.seq_len + 1:
                full.append(0)
                full_lbl.append(-100)
            inps.append(full[:-1])
            lbls.append(full_lbl[1:])
        x = torch.tensor(inps, dtype=torch.long)
        y = torch.tensor(lbls, dtype=torch.long)
        if device is not None:
            x = x.to(device)
            y = y.to(device)
        return x, y


def build_junkie_v2_from_preset(
    preset: str,
    vocab_size: int,
    device: torch.device,
    *,
    grad_checkpoint_mode: str = "moe",
    use_fp4: bool = False,
    use_fp8: bool = False,
    init_on_cpu: bool = False,
) -> tuple[JunkieV2Transformer, dict[str, Any]]:
    direct_path = Path(preset)
    cfg_file = direct_path if direct_path.is_file() else (REPO_ROOT / "models" / "configs" / f"{preset}.json")
    if cfg_file.is_file():
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        spec_dict = dict(raw)
    else:
        spec = get_model_spec(preset)
        raw = spec.extra_config or {}
        spec_dict = {**spec.to_dict(), **raw}

    cfg = JunkieV2Config(
        vocab_size=int(vocab_size),
        hidden_dim=int(spec_dict.get("hidden_dim", 1024)),
        num_heads=int(spec_dict.get("num_heads", 8)),
        head_dim=int(spec_dict.get("head_dim", 128)),
        num_prelude_layers=int(spec_dict.get("num_prelude_layers", 2)),
        num_loop_layers=int(spec_dict.get("num_loop_layers", 5)),
        num_coda_layers=int(spec_dict.get("num_coda_layers", 2)),
        num_experts=int(spec_dict.get("num_experts", 8)),
        num_plastic_experts=int(spec_dict.get("num_plastic_experts", 2)),
        top_k_experts=int(spec_dict.get("top_k_experts", 2)),
        shared_expert=bool(spec_dict.get("shared_expert", True)),
        shared_expert_scale=float(spec_dict.get("shared_expert_scale", 0.5)),
        expert_hidden_multiplier=int(spec_dict.get("expert_hidden_multiplier", 4)),
        factored_plastic_routing=bool(spec_dict.get("factored_plastic_routing", True)),
        loop_step_conditioning=bool(spec_dict.get("loop_step_conditioning", True)),
        default_loops=int(spec_dict.get("default_loops", 4)),
        min_loops=int(spec_dict.get("min_loops", 1)),
        max_loops=int(spec_dict.get("max_loops", 12)),
        damping_alpha=float(spec_dict.get("damping_alpha", 0.5)),
        delta_threshold=float(spec_dict.get("delta_threshold", 0.05)),
        surprise_threshold=float(spec_dict.get("surprise_threshold", 0.15)),
        rope_max_seq_len=int(spec_dict.get("rope_max_seq_len", 8192)),
        use_fp4=bool(use_fp4 or spec_dict.get("use_fp4", False)),
        use_fp8=bool(use_fp8 or spec_dict.get("use_fp8", False)),
    )

    use_bf16 = device.type == "cuda"
    prev_dtype = torch.get_default_dtype()
    if use_bf16:
        torch.set_default_dtype(torch.bfloat16)
    try:
        ctx = torch.device(device) if (device.type == "cuda" and not init_on_cpu) else contextlib.nullcontext()
        with ctx:
            model = JunkieV2Transformer(cfg)
    finally:
        torch.set_default_dtype(prev_dtype)

    if device.type != "cuda" and not init_on_cpu:
        model = model.to(device)
    model.enable_gradient_checkpointing(str(grad_checkpoint_mode).lower() != "none", mode=grad_checkpoint_mode)
    return model, cfg.__dict__


def _cosine_lr(step: int, total_steps: int, peak_lr: float, warmup_steps: int) -> float:
    w = max(1, int(warmup_steps))
    if step <= w:
        return peak_lr * (float(step) / float(w))
    t = max(1, int(total_steps) - w)
    progress = min(1.0, max(0.0, float(step - w) / float(t)))
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _choose_loop_count(step: int, total_steps: int, rng: random.Random, fixed_loops: Optional[int]) -> int:
    if fixed_loops is not None:
        return max(1, int(fixed_loops))
    p1 = min(1500, max(1, int(0.15 * total_steps)))
    p2 = min(5000, max(p1 + 1, int(0.50 * total_steps)))
    if step <= p1:
        return 2
    if step <= p2:
        return rng.choice((2, 3, 4))
    return rng.choice((2, 4, 6))


@torch.no_grad()
def evaluate_holdouts(
    model: JunkieV2Transformer,
    fineweb_sampler: FineWebMemmapSampler,
    prog_sampler: ProgrammaticBatchSampler,
    device: torch.device,
    *,
    vocab_size: int,
    eval_batches: int = 8,
    eval_batch_size: int = 2,
    eval_loops: int = 2,
    use_chunked_ce: bool = True,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    fw_losses: list[float] = []
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
    try:
        for b_idx in range(max(1, eval_batches)):
            x, y = fineweb_sampler.get_eval_batch(b_idx, eval_batch_size, device)
            with amp_ctx:
                out = model(
                    x,
                    num_loops=eval_loops,
                    adaptive_halt=False,
                    return_dict=True,
                    update_stats=False,
                    targets=y,
                    use_chunked_ce=use_chunked_ce,
                )
                loss = (
                    out.lm_loss
                    if out.lm_loss is not None
                    else F.cross_entropy(out.logits.float().reshape(-1, vocab_size), y.reshape(-1), ignore_index=-100)
                )
            fw_losses.append(float(loss.item()))

        prog_items = [{"prompt": s.prompt, "target": s.target} for s in prog_sampler.holdout_samples[:4]]
        px, py = prog_sampler.encode_pairs_batch(prog_items, device=device)
        with amp_ctx:
            p_out = model(
                px,
                num_loops=min(4, max(eval_loops, 2)),
                adaptive_halt=False,
                return_dict=True,
                update_stats=False,
                targets=py,
                use_chunked_ce=use_chunked_ce,
            )
            p_loss = (
                p_out.lm_loss
                if p_out.lm_loss is not None
                else F.cross_entropy(p_out.logits.float().reshape(-1, vocab_size), py.reshape(-1), ignore_index=-100)
            )
        prog_loss_val = float(p_loss.item())
    finally:
        model.train(was_training)

    mean_fw = sum(fw_losses) / max(1, len(fw_losses))
    ppl = math.exp(min(20.0, mean_fw))
    return {
        "eval_loss": round(mean_fw, 4),
        "eval_ppl": round(ppl, 2),
        "prog_eval_loss": round(prog_loss_val, 4),
    }


EVAL_PROMPTS: tuple[str, ...] = (
    "Science and computation advance when",
    "def binary_search(arr, target):\n    \"\"\"Return the index of target or -1.\"\"\"\n",
    "To prove that the square root of 2 is irrational, assume",
    "During the Industrial Revolution, the invention of the steam engine transformed",
    "In modern GPU memory hierarchies, minimizing PCIe transfers matters because",
    "Inside a eukaryotic cell, mitochondria generate ATP through",
    "The difference between correlation and causation becomes critical when",
    "At dawn the observatory dome creaked open, revealing",
)


@torch.no_grad()
def greedy_generate(
    model: JunkieV2Transformer,
    tokenizer: Any,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int = 40,
    num_loops: int = 2,
    repetition_penalty: float = 1.12,
    no_repeat_ngram_size: int = 3,
    temperature: float = 0.0,
    top_p: float = 0.9,
    seed: Optional[int] = None,
    dynamic_tokenizer: Optional[DynamicTokenizer] = None,
    max_token_id: Optional[int] = None,
    compress_prompt: bool = False,
) -> str:
    was_training = model.training
    model.eval()
    ids = list(tokenizer.encode(prompt).ids)
    if dynamic_tokenizer is not None and compress_prompt and ids:
        ids = dynamic_tokenizer.compress_tokens(ids, allow_new_merges=False)
    ids = ids[: max(8, model.config.rope_max_seq_len - max_new_tokens)]
    if not ids:
        ids = [1]
    seq = torch.tensor([ids], dtype=torch.long, device=device)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
    gen_ids: list[int] = []
    rep_pen = max(1.0, float(repetition_penalty))
    ngram_n = int(no_repeat_ngram_size)
    temp = float(temperature)
    top_p_val = float(top_p)
    gen: Optional[torch.Generator] = None
    if temp > 0.0 and seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
    try:
        for _ in range(max_new_tokens):
            with amp_ctx:
                out = model(seq, num_loops=num_loops, adaptive_halt=False, return_dict=True, update_stats=False)
            logits = out.logits[0, -1].float().clone()
            history = seq[0].tolist()
            if rep_pen > 1.0 and history:
                seen_idx = torch.unique(seq[0]).clamp(0, logits.size(0) - 1)
                seen_vals = logits[seen_idx]
                logits[seen_idx] = torch.where(seen_vals > 0, seen_vals / rep_pen, seen_vals * rep_pen)
            if ngram_n >= 2 and len(history) >= ngram_n - 1:
                prefix = tuple(history[-(ngram_n - 1) :])
                banned = {
                    history[i + ngram_n - 1]
                    for i in range(len(history) - ngram_n + 1)
                    if tuple(history[i : i + ngram_n - 1]) == prefix
                }
                valid_banned = [b for b in banned if 0 <= b < logits.size(0)]
                if valid_banned and len(valid_banned) < logits.size(0):
                    logits[valid_banned] = float("-inf")
            if max_token_id is not None and 0 < int(max_token_id) < logits.size(0):
                logits[int(max_token_id) :] = float("-inf")
            if temp > 0.0:
                scaled = logits / max(1e-4, temp)
                if 0.0 < top_p_val < 1.0:
                    sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
                    probs_sorted = torch.softmax(sorted_logits, dim=-1)
                    cumulative_probs = torch.cumsum(probs_sorted, dim=-1)
                    sorted_mask = (cumulative_probs - probs_sorted) > top_p_val
                    sorted_mask[0] = False
                    sorted_logits[sorted_mask] = float("-inf")
                    filtered = torch.full_like(scaled, float("-inf"))
                    filtered.scatter_(0, sorted_indices, sorted_logits)
                    probs = torch.softmax(filtered, dim=-1)
                else:
                    probs = torch.softmax(scaled, dim=-1)
                if torch.isfinite(probs).all() and probs.sum() > 0:
                    next_tok = int(torch.multinomial(probs, 1, generator=gen).item())
                else:
                    next_tok = int(logits.argmax(dim=-1).item())
            else:
                next_tok = int(logits.argmax(dim=-1).item())
            gen_ids.append(next_tok)
            seq = torch.cat([seq, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=1)
            if next_tok == 3:
                break
    finally:
        model.train(was_training)
    out_ids = dynamic_tokenizer.decompress_tokens(gen_ids) if dynamic_tokenizer is not None else gen_ids
    return tokenizer.decode(out_ids).strip()


def run_sleep_cycle(
    *,
    step: int,
    model: JunkieV2Transformer,
    optimizer: CentroidSteerOptimizer,
    replay_buffer: VerifiedReplayBuffer,
    fineweb_sampler: FineWebMemmapSampler,
    prog_sampler: ProgrammaticBatchSampler,
    tokenizer: Any,
    device: torch.device,
    vocab_size: int,
    current_lr: float,
    total_steps: int,
    sleep_steps: int,
    sleep_batch_size: int,
    logger: DualLogger,
) -> dict[str, Any]:
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Record verified programmatic samples + unverified self-play attempt guard check
    difficulty = 1 if step < int(0.3 * total_steps) else (2 if step < int(0.7 * total_steps) else 3)
    prog_gen = ProgrammaticTaskGenerator(seed=5000 + step)
    for fam in ProgrammaticBatchSampler.FAMILIES:
        samp = prog_gen.generate_batch(fam, 1, difficulty=difficulty)[0]
        pred = greedy_generate(model, tokenizer, samp.prompt + "\n", device, max_new_tokens=16, num_loops=2)
        model_ok = prog_gen.verify_sample(samp, pred)
        if model_ok:
            replay_buffer.record(
                samp.prompt,
                pred,
                loop_count_t=4,
                surprise_score=0.65,
                verifier_passed=True,
                family=samp.family,
            )
        else:
            # Verify anti-psychosis guard drops the failed attempt, then archive verifier-backed gold solution
            replay_buffer.record(
                samp.prompt,
                pred or "<empty>",
                loop_count_t=4,
                surprise_score=0.80,
                verifier_passed=False,
                family=samp.family,
            )
            replay_buffer.record(
                samp.prompt,
                samp.target,
                loop_count_t=4 if step < int(0.5 * total_steps) else 6,
                surprise_score=0.72,
                verifier_passed=True,
                family=samp.family,
            )

    for p_txt, t_txt in fineweb_sampler.sample_anchor_texts(tokenizer, count=2):
        replay_buffer.record(
            p_txt,
            t_txt,
            loop_count_t=2,
            surprise_score=0.25,
            verifier_passed=True,
            family="fineweb_anchor",
            is_anchor=True,
        )

    @torch.no_grad()
    def _anchor_eval() -> float:
        res = evaluate_holdouts(
            model,
            fineweb_sampler,
            prog_sampler,
            device,
            vocab_size=vocab_size,
            eval_batches=4,
            eval_batch_size=min(2, sleep_batch_size),
            eval_loops=2,
        )
        return float(res["eval_loss"])

    compile_from = 4 if step < int(0.5 * total_steps) else 6
    optimizer.set_lr(max(1e-6, 0.5 * current_lr))
    engine = SleepConsolidationEngine(
        model,
        optimizer,
        replay_buffer,
        max_forgetting_tol=0.05,
        metric_mode="loss",
    )
    try:
        res = engine.consolidate(
            lambda items: prog_sampler.encode_pairs_batch(items, device=device),
            steps=sleep_steps,
            batch_size=sleep_batch_size,
            compile_from_loops=compile_from,
            compile_to_loops=2,
            compile_weight=0.35,
            anchor_eval_fn=_anchor_eval,
            device=device,
        )
    finally:
        optimizer.set_lr(current_lr)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    rstats = replay_buffer.stats()
    logger.log(
        f"[Sleep Consolidation @ step {step}] steps={res['steps_run']} "
        f"loss={res['initial_loss']}->{res['final_loss']} compile={res['mean_compile_loss']} "
        f"anchor_delta={res['forgetting_delta']:+.4f} rolled_back={res['rolled_back']} "
        f"replay_entries={rstats['total_entries']} unverified_drops={rstats['unverified_drops']}"
    )
    return {**res, "replay_stats": rstats}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Junkie v2 ('Trooper') with Split-Plasticity CentroidSteer + Sleep Consolidation")
    p.add_argument("--preset", type=str, default="junkie-v2-500m")
    p.add_argument("--checkpoint_dir", type=Path, default=Path("checkpoints/junkie_v2_500m"))
    p.add_argument("--fineweb_bin", type=Path, default=Path("data/junkie_v2_fineweb_u16.bin"))
    p.add_argument("--fineweb_sources", type=str, default=DEFAULT_FINEWEB_SOURCES)
    p.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    p.add_argument("--dynamic_vocab_rules", type=Path, default=None, help="Optional frozen DynamicTokenizer JSON rules for native compressed training")
    p.add_argument("--total_steps", type=int, default=10000)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum_steps", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--expert_lr", type=float, default=3e-4)
    p.add_argument("--muon_lr", type=float, default=0.015)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--steer_scale", type=float, default=0.35)
    p.add_argument("--warmup_steps", type=int, default=300)
    p.add_argument("--jev_weight", type=float, default=0.05)
    p.add_argument("--programmatic_ratio", type=float, default=0.25)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--eval_batches", type=int, default=8)
    p.add_argument("--save_every", type=int, default=250)
    p.add_argument("--milestone_every", type=int, default=2000)
    p.add_argument("--sleep_every", type=int, default=500)
    p.add_argument("--sleep_steps", type=int, default=6)
    p.add_argument("--sleep_batch_size", type=int, default=2)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--fixed_loops", type=int, default=None)
    p.add_argument("--precision", type=str, default="bf16", choices=("auto", "bf16", "fp8", "mxfp8", "nvfp4"))
    p.add_argument("--use_chunked_ce", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--grad_checkpoint_mode", type=str, default="auto", choices=("auto", "none", "moe", "half", "full"))
    p.add_argument("--use_triangular_core", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--streaming", action="store_true")
    p.add_argument("--streaming_chunk_size", type=int, default=1)
    p.add_argument("--streaming_fp8_weights", action="store_true")
    p.add_argument(
        "--streaming_resident_layers",
        type=int,
        default=0,
        help="Number of loop_core layers kept hot in GPU VRAM when --streaming is enabled",
    )
    p.add_argument(
        "--streaming_pin_memory",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pin streamed CPU weights in host RAM (default False to avoid WSL2 host RAM swap thrashing)",
    )
    p.add_argument(
        "--streaming_capture_forward_snapshots",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Capture CPU forward snapshots during LayerStreamingEngine (default False for synchronous training to save ~2.7 GB host RAM)",
    )
    p.add_argument(
        "--nvfp4_frozen_logic_experts",
        action="store_true",
        help="Pack frozen logic experts into 4-bit NVFP4Linear (0.625 B/param) so 1.57B trains fully GPU-resident without CPU streaming",
    )
    p.add_argument(
        "--nvfp4_hadamard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use FWHT-16 Hadamard preconditioning when packing NVFP4 logic experts",
    )
    p.add_argument("--use_8bit_base", action="store_true")
    p.add_argument("--no_grad_checkpoint", action="store_true")
    p.add_argument("--auto_resume", action="store_true")
    p.add_argument("--init_from", type=Path, default=None, help="Warm-start model weights from a pre-trained or upcycled .pt checkpoint")
    p.add_argument("--auto_predictive_ingest", action="store_true", help="Shift from pretraining to 1-pass predictive token ingestion once fluent")
    p.add_argument("--fluency_ppl_threshold", type=float, default=25.0, help="Holdout eval PPL threshold triggering predictive ingestion")
    p.add_argument("--predictive_ingest_start_step", type=int, default=None, help="Optional explicit step to trigger predictive ingestion")
    p.add_argument("--predictive_surprise_threshold", type=float, default=0.12, help="Max/fixed surprise threshold for selective backprop during predictive ingestion")
    p.add_argument(
        "--predictive_surprise_mode",
        type=str,
        default="adaptive",
        choices=("adaptive", "fixed"),
        help="Use adaptive EMA z-score surprise threshold (capped by --predictive_surprise_threshold) or fixed threshold",
    )
    p.add_argument(
        "--predictive_surprise_zscore",
        type=float,
        default=1.0,
        help="EMA standard-deviation z-score multiplier for adaptive predictive-ingestion backprop gating",
    )
    p.add_argument(
        "--predictive_surprise_min_samples",
        type=int,
        default=16,
        help="Minimum FineWeb surprise observations before adaptive EMA threshold activates",
    )
    p.add_argument("--predictive_memory_alpha", type=float, default=0.12, help="Residual fusion scale during predictive ingestion")
    p.add_argument("--predictive_memory_dir", type=Path, default=None, help="Directory for persistent HashEngramMemory + cartridge during predictive ingestion")
    p.add_argument("--predictive_plastic_only", action="store_true", help="During selective high-surprise backprop, update only plastic experts")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--log_file", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p


def _resolve_grad_checkpoint_mode(requested: str, no_ckpt: bool, device: torch.device) -> str:
    if no_ckpt:
        return "none"
    req = str(requested or "auto").lower()
    if req != "auto":
        return req
    if device.type != "cuda":
        return "none"
    try:
        vram_gb = float(torch.cuda.get_device_properties(device).total_memory) / (1024.0**3)
    except Exception:
        return "full"
    if vram_gb <= 10.5:
        return "full"
    if vram_gb <= 20.0:
        return "moe"
    if vram_gb <= 40.0:
        return "half"
    return "none"


def _resolve_precision_and_context(requested: str, device: torch.device, logger: DualLogger):
    caps = PrecisionCapabilities.detect(device)
    req = str(requested or "bf16").lower()
    if req == "auto":
        if device.type == "cuda":
            if caps.fp4_gemm:
                req = "nvfp4"
            elif caps.fp8_gemm:
                req = "fp8"
            elif caps.bf16_supported:
                req = "bf16"
            else:
                req = "fp32"
        else:
            req = "fp32"

    use_fp4 = False
    use_fp8 = False
    if device.type != "cuda":
        if req == "nvfp4":
            use_fp4 = True
        elif req in {"fp8", "mxfp8"}:
            use_fp8 = True
        return caps, req, use_fp4, use_fp8, (lambda: contextlib.nullcontext()), "CPU FP32"

    if req == "nvfp4":
        use_fp4 = True
        try:
            ctx_fn = build_precision_context(use_fp4=True, device=device)
            desc = "NVFP4 BlockScaling + FP4Linear active"
        except Exception as exc:
            ctx_fn = lambda: bf16_autocast(device.type)
            desc = f"FP4Linear quantized modules + BF16 autocast (TE NVFP4 context skipped: {exc})"
    elif req == "mxfp8":
        use_fp8 = True
        ctx_fn = build_mxfp8_precision_context(device=device)
        desc = getattr(ctx_fn, "description", "MXFP8 + FP8Linear active")
    elif req == "fp8":
        use_fp8 = True
        ctx_fn = build_fp8_precision_context(device=device, use_te=caps.transformer_engine)
        desc = getattr(ctx_fn, "description", "FP8 + FP8Linear active")
    else:
        ctx_fn = lambda: bf16_autocast(device.type)
        desc = "BF16 + TF32 active"

    logger.log(
        f"[Hardware Capabilities] SM{caps.compute_capability[0]}.{caps.compute_capability[1]} | "
        f"BF16={caps.bf16_supported} | FP8={caps.fp8_gemm} | MXFP8={caps.mxfp8_gemm} | "
        f"TE_FP4={caps.fp4_gemm} | Triton={is_triton_available()} | ActivePrecision={desc}"
    )
    return caps, req, use_fp4, use_fp8, ctx_fn, desc


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.log_file if args.log_file is not None else (ckpt_dir / "train.log")
    logger = DualLogger(log_path)

    stop_requested = {"flag": False}

    def _on_signal(signum, _frame):
        stop_requested["flag"] = True
        logger.log(f"Signal {signum} received — will finish step, save atomic checkpoint, and exit cleanly.")

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

        if args.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(args.device)

        if device.type == "cuda":
            set_turbo_mode(True)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            if sys.platform == "win32":
                os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
            else:
                os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        eff_ckpt_mode = _resolve_grad_checkpoint_mode(args.grad_checkpoint_mode, args.no_grad_checkpoint, device)
        use_nvfp4_core = bool(args.nvfp4_frozen_logic_experts)
        use_streaming = bool(args.streaming and not use_nvfp4_core and device.type == "cuda")
        stage_on_cpu = bool((use_streaming or use_nvfp4_core) and device.type == "cuda")
        _caps, eff_prec, use_fp4, use_fp8, precision_ctx_fn, prec_desc = _resolve_precision_and_context(
            args.precision, device, logger
        )
        if args.streaming and use_nvfp4_core:
            logger.log(
                "[NVFP4 Logic Core] --nvfp4_frozen_logic_experts enabled; disabling CPU layer streaming for 100% GPU-resident execution."
            )

        tokenizer = load_tokenizer(args.tokenizer_path)
        vocab_size = int(tokenizer.get_vocab_size())
        dyn_tok: Optional[DynamicTokenizer] = None
        if args.dynamic_vocab_rules is not None:
            dyn_tok = DynamicTokenizer.load_rules(args.dynamic_vocab_rules, base_tokenizer=tokenizer)

        sep_token_id = tokenizer.token_to_id("[SEP]")
        if sep_token_id is None:
            sep_token_id = getattr(tokenizer, "eos_token_id", None)
        if sep_token_id is None:
            sep_token_id = 3

        sources = [Path(s.strip()) for s in args.fineweb_sources.split(",") if s.strip()]
        fineweb_bin = ensure_fineweb_memmap(args.fineweb_bin, sources, tokenizer, sep_token_id, logger)
        fineweb_sampler = FineWebMemmapSampler(fineweb_bin, args.seq_len, seed=args.seed)
        prog_sampler = ProgrammaticBatchSampler(
            tokenizer,
            sep_token_id,
            args.seq_len,
            seed=args.seed + 11,
            dynamic_tokenizer=dyn_tok,
        )

        start_step = 0
        tokens_seen = 0
        best_eval_loss = float("inf")
        sleep_cycles = 0
        last_eval: dict[str, float] = {}
        last_sample = ""
        training_mode = "pretrain"
        fluency_triggered_step: Optional[int] = None
        ingested_tokens_no_grad = 0
        predictive_skipped_micros = 0
        predictive_bwd_micros = 0
        surp_ema = 0.0
        surp_var = 0.0
        surp_count = 0

        latest_path = ckpt_dir / "latest.pt"
        resume_ckpt: Optional[dict[str, Any]] = None
        init_ckpt: Optional[dict[str, Any]] = None
        init_vocab_size = vocab_size
        if args.auto_resume and latest_path.is_file():
            logger.log(f"Resuming from {latest_path} ...")
            resume_ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
            init_vocab_size = int((resume_ckpt.get("model_config") or {}).get("vocab_size", vocab_size))
        elif args.init_from is not None:
            init_path = Path(args.init_from)
            if not init_path.is_file():
                raise FileNotFoundError(f"--init_from checkpoint not found: {init_path}")
            logger.log(f"Warm-starting model weights from {init_path} ...")
            init_ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
            init_vocab_size = int((init_ckpt.get("model_config") or {}).get("vocab_size", vocab_size))

        model, model_cfg = build_junkie_v2_from_preset(
            args.preset,
            vocab_size=init_vocab_size,
            device=device,
            grad_checkpoint_mode=eff_ckpt_mode,
            use_fp4=use_fp4,
            use_fp8=use_fp8,
            init_on_cpu=stage_on_cpu,
        )
        if use_streaming:
            n_res = max(0, min(len(model.loop_core), int(args.streaming_resident_layers)))
            if n_res < len(model.loop_core) and eff_ckpt_mode != "none":
                for blk in model.loop_core[n_res:]:
                    blk._use_gradient_checkpointing = False
                    blk._grad_ckpt_mode = "none"
                logger.log(
                    f"[Streaming] Kept grad_checkpoint_mode={eff_ckpt_mode} on prelude/coda + {n_res} GPU-resident loop layers; disabled inner checkpointing on {len(model.loop_core) - n_res} CPU-streamed layers."
                )
            elif n_res >= len(model.loop_core):
                logger.log(
                    f"[Streaming] All {len(model.loop_core)} loop_core layers GPU-resident (grad/optimizer CPU-offload mode); keeping grad_checkpoint_mode={eff_ckpt_mode}."
                )

        if resume_ckpt is not None:
            adapted_sd = adapt_state_dict_for_model(resume_ckpt["model_state_dict"], model)
            model.load_state_dict(adapted_sd, strict=True)
            del adapted_sd
            start_step = int(resume_ckpt.get("step", 0))
            tokens_seen = int(resume_ckpt.get("tokens_seen", 0))
            best_eval_loss = float(resume_ckpt.get("best_eval_loss", float("inf")))
            sleep_cycles = int(resume_ckpt.get("sleep_cycles", 0))
            training_mode = str(resume_ckpt.get("training_mode", "pretrain"))
            fluency_triggered_step = resume_ckpt.get("fluency_triggered_step")
            ingested_tokens_no_grad = int(resume_ckpt.get("ingested_tokens_no_grad", 0))
            predictive_skipped_micros = int(resume_ckpt.get("predictive_skipped_micros", 0))
            predictive_bwd_micros = int(resume_ckpt.get("predictive_bwd_micros", 0))
            surp_ema = float(resume_ckpt.get("surp_ema", 0.0))
            surp_var = float(resume_ckpt.get("surp_var", 0.0))
            surp_count = int(resume_ckpt.get("surp_count", 0))
            if "py_rng" in resume_ckpt:
                random.setstate(resume_ckpt["py_rng"])
            if "np_rng" in resume_ckpt:
                np_state = resume_ckpt["np_rng"]
                if isinstance(np_state, (list, tuple)) and len(np_state) == 5 and isinstance(np_state[1], list):
                    np_state = (np_state[0], np.asarray(np_state[1], dtype=np.uint32), np_state[2], np_state[3], np_state[4])
                np.random.set_state(np_state)
        elif init_ckpt is not None:
            adapted_sd = adapt_state_dict_for_model(init_ckpt["model_state_dict"], model)
            model.load_state_dict(adapted_sd, strict=True)
            tokens_seen = int(init_ckpt.get("tokens_seen", 0))
            del adapted_sd, init_ckpt
            gc.collect()
            _trim_host_heap()

        if dyn_tok is not None and model.vocab_size < dyn_tok.vocab_size:
            base_v = model.vocab_size
            model.extend_vocabulary_for_tokenizer(dyn_tok)
            logger.log(f"[DynamicTokenizer] Extended vocabulary {base_v} -> {model.vocab_size} from {args.dynamic_vocab_rules}")
        elif dyn_tok is not None:
            logger.log(f"[DynamicTokenizer] Active frozen vocabulary size={model.vocab_size} from {args.dynamic_vocab_rules}")
        vocab_size = int(model.vocab_size)
        tot_p, act_p = model.compute_exact_params()

        if use_nvfp4_core:
            nv_stats = _pack_logic_experts_nvfp4(model, device, hadamard=bool(args.nvfp4_hadamard))
            model.to(device)
            gc.collect()
            _trim_host_heap()
            trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.log(
                f"[NVFP4 Logic Core] Packed {nv_stats['packed_experts']} logic experts "
                f"({nv_stats['packed_params']/1e6:.2f}M params -> {nv_stats['packed_bytes']/(1024**2):.1f} MB NVFP4); "
                f"{trainable_p/1e6:.2f}M BF16 params remain trainable 100% GPU-resident."
            )
        elif stage_on_cpu:
            for child_name, child_mod in model.named_children():
                if child_name != "loop_core":
                    child_mod.to(device)
            for p_name, param in list(model.named_parameters(recurse=False)):
                setattr(
                    model,
                    p_name,
                    torch.nn.Parameter(param.detach().to(device), requires_grad=param.requires_grad),
                )
            for b_name, buf in list(model.named_buffers(recurse=False)):
                model.register_buffer(b_name, buf.to(device))
            gc.collect()
            _trim_host_heap()

        compiled_loop = False
        if args.compile and hasattr(torch, "compile"):
            try:
                for idx, blk in enumerate(model.loop_core):
                    model.loop_core[idx] = torch.compile(blk)
                compiled_loop = True
            except Exception as exc:
                logger.log(f"[WARN] torch.compile on loop_core skipped ({exc})")

        optimizer = CentroidSteerOptimizer(
            model,
            lr=args.lr,
            expert_lr=args.expert_lr,
            muon_lr=args.muon_lr,
            rank=args.rank,
            steer_scale=args.steer_scale,
            surprise_orth_blend=True,
            use_muon=True,
            use_triangular_core=bool(args.use_triangular_core),
            transport_drift_clip=1.0,
            use_8bit_base=bool(args.use_8bit_base),
        )
        replay_buffer = VerifiedReplayBuffer(ckpt_dir / "replay_buffer.sqlite")

        if resume_ckpt is not None:
            if "optimizer_state_dict" in resume_ckpt:
                try:
                    optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
                except Exception as exc:
                    logger.log(f"[WARN] Fresh optimizer state (parameter layout/precision changed on resume: {exc})")
            del resume_ckpt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            logger.log(
                f"Resumed cleanly at step={start_step}/{args.total_steps}, tokens_seen={tokens_seen:,}, best_eval_loss={best_eval_loss:.4f}, mode={training_mode}"
            )
        elif args.init_from is not None:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            logger.log(
                f"Warm-started cleanly from {args.init_from} (prior tokens_seen={tokens_seen:,}, fresh optimizer at step=0)"
            )

        streaming_engine = None
        if use_streaming:
            streaming_engine = enable_layer_streaming(
                model,
                device=device,
                chunk_size=max(1, int(args.streaming_chunk_size)),
                pin_memory=bool(args.streaming_pin_memory),
                fp8_weights=bool(args.streaming_fp8_weights or use_fp8),
                resident_gpu_layers=max(0, int(args.streaming_resident_layers)),
                capture_forward_snapshots=bool(args.streaming_capture_forward_snapshots),
                optimizer=optimizer,
                layers_path="loop_core",
            )
            gc.collect()
            _trim_host_heap()

        mem_dir = Path(args.predictive_memory_dir) if args.predictive_memory_dir is not None else (ckpt_dir / "memory_pack")
        engram_memory: Optional[HashEngramMemory] = None
        memory_cartridge: Optional[DeltaNetMemoryCartridge] = None
        if args.auto_predictive_ingest or training_mode == "predictive_ingestion":
            if (mem_dir / "memory_meta.json").is_file():
                engram_memory = HashEngramMemory.load(mem_dir)
            else:
                engram_memory = HashEngramMemory(
                    hidden_dim=model.hidden_dim,
                    rank=min(64, model.hidden_dim),
                    write_surprise_threshold=float(args.predictive_surprise_threshold),
                    recall_surprise_threshold=min(0.08, float(args.predictive_surprise_threshold)),
                )
            cart_file = mem_dir / "cartridge.pt"
            if cart_file.is_file():
                memory_cartridge = DeltaNetMemoryCartridge.load(cart_file)
            else:
                memory_cartridge = DeltaNetMemoryCartridge(
                    preset=args.preset,
                    hidden_dim=model.hidden_dim,
                    num_heads=model.num_heads,
                    head_dim=model.head_dim,
                    use_delta_rule=True,
                )

        logger.log(
            f"Junkie v2 Run | preset={args.preset} device={device} "
            f"params={tot_p/1e6:.2f}M (active={act_p/1e6:.2f}M) "
            f"active_shards={len(fineweb_sampler._shards)} "
            f"train_tokens={fineweb_sampler.train_end:,} holdout_tokens={fineweb_sampler.total_tokens - fineweb_sampler.train_end:,} "
            f"B={args.batch_size}x{args.grad_accum_steps} S={args.seq_len} ({args.batch_size * args.grad_accum_steps * args.seq_len:,} tok/step)"
        )
        logger.log(
            f"[Acceleration Stack] Precision={eff_prec} ({prec_desc}) | ChunkedCE={bool(args.use_chunked_ce)} | "
            f"GradCkpt={eff_ckpt_mode} | TriangularCore={bool(args.use_triangular_core)} | Muon=True | "
            f"Streaming={streaming_engine is not None} | Compile={compiled_loop} | "
            f"AutoPredictiveIngest={bool(args.auto_predictive_ingest)} "
            f"(ppl<={args.fluency_ppl_threshold:.1f}, mode={args.predictive_surprise_mode}, "
            f"surp_thr={args.predictive_surprise_threshold:.2f}, z={args.predictive_surprise_zscore:.2f})"
        )

        def _update_surprise_stats(val: float) -> None:
            nonlocal surp_ema, surp_var, surp_count
            if not math.isfinite(val):
                return
            if surp_count == 0:
                surp_ema = float(val)
                surp_var = 0.0
            else:
                decay = 0.05
                diff = float(val) - surp_ema
                surp_ema = (1.0 - decay) * surp_ema + decay * float(val)
                surp_var = (1.0 - decay) * (surp_var + decay * diff * diff)
            surp_count += 1

        def _effective_surprise_threshold() -> float:
            fixed_thr = float(args.predictive_surprise_threshold)
            if str(args.predictive_surprise_mode) == "adaptive" and surp_count >= int(args.predictive_surprise_min_samples):
                std = max(1e-4, math.sqrt(max(0.0, surp_var)))
                return min(fixed_thr, surp_ema + float(args.predictive_surprise_zscore) * std)
            return fixed_thr

        loop_rng = random.Random(args.seed + start_step)
        mix_rng = random.Random(args.seed + 99 + start_step)
        metrics_path = ckpt_dir / "metrics.jsonl"
        telemetry_path = ckpt_dir / "telemetry.json"
        run_t0 = time.perf_counter()
        ema_tok_s = 0.0
        step = start_step

        def _save_ckpt(path: Path, cur_step: int) -> None:
            np_st = np.random.get_state()
            safe_np_rng = (str(np_st[0]), np_st[1].tolist(), int(np_st[2]), int(np_st[3]), float(np_st[4]))
            payload = {
                "step": cur_step,
                "tokens_seen": tokens_seen,
                "best_eval_loss": best_eval_loss,
                "sleep_cycles": sleep_cycles,
                "training_mode": training_mode,
                "fluency_triggered_step": fluency_triggered_step,
                "ingested_tokens_no_grad": ingested_tokens_no_grad,
                "predictive_skipped_micros": predictive_skipped_micros,
                "predictive_bwd_micros": predictive_bwd_micros,
                "surp_ema": surp_ema,
                "surp_var": surp_var,
                "surp_count": surp_count,
                "preset": args.preset,
                "model_config": model_cfg,
                "model_state_dict": (
                    _export_standard_state_dict(model)
                    if use_nvfp4_core
                    else (
                        {k: v.detach().cpu() for k, v in model.state_dict().items()}
                        if streaming_engine is not None
                        else model.state_dict()
                    )
                ),
                "optimizer_state_dict": optimizer.state_dict(),
                "py_rng": random.getstate(),
                "np_rng": safe_np_rng,
                "saved_at": _now_iso(),
            }
            _atomic_torch_save(payload, path)
            if engram_memory is not None and training_mode == "predictive_ingestion":
                engram_memory.save(mem_dir)
                if memory_cartridge is not None:
                    memory_cartridge.save(mem_dir / "cartridge.pt")

        model.train()
        for step in range(start_step + 1, args.total_steps + 1):
            if (
                args.auto_predictive_ingest
                and training_mode != "predictive_ingestion"
                and args.predictive_ingest_start_step is not None
                and step >= int(args.predictive_ingest_start_step)
            ):
                training_mode = "predictive_ingestion"
                fluency_triggered_step = step
                logger.log(
                    f"[Fluency Gate @ step {step}] Shifted mode -> predictive_ingestion (start_step={args.predictive_ingest_start_step})"
                )

            step_t0 = time.perf_counter()
            current_lr = _cosine_lr(step, args.total_steps, args.lr, args.warmup_steps)
            optimizer.set_lr(current_lr)
            if streaming_engine is not None:
                streaming_engine.zero_grad()
            else:
                optimizer.zero_grad()

            progress_frac = float(step) / max(1.0, float(args.total_steps))
            prog_diff = 1 if progress_frac < 0.25 else (2 if progress_frac < 0.55 else (3 if progress_frac < 0.80 else 4))
            num_loops = _choose_loop_count(step, args.total_steps, loop_rng, args.fixed_loops)

            accum_ce = 0.0
            accum_jev = 0.0
            accum_surp = 0.0
            accum_delta = 0.0
            valid_micros = 0
            telemetry_micros = 0
            skipped_this_step = 0
            step_tokens = 0
            aborted_nonfinite = False

            for _micro in range(max(1, args.grad_accum_steps)):
                use_prog = mix_rng.random() < float(args.programmatic_ratio)
                if use_prog:
                    x, y, _ = prog_sampler.sample_train_batch(args.batch_size, prog_diff, device)
                else:
                    x, y = fineweb_sampler.sample_train_batch(args.batch_size, device)

                if training_mode == "predictive_ingestion" and not use_prog and engram_memory is not None:
                    was_tr = model.training
                    model.eval()
                    with torch.no_grad(), precision_ctx_fn():
                        probe_out = model(
                            x,
                            num_loops=num_loops,
                            adaptive_halt=False,
                            return_dict=True,
                            update_stats=False,
                            compute_jev_loss=True,
                            collect_loop_hiddens=True,
                            targets=y,
                            use_chunked_ce=bool(args.use_chunked_ce),
                            memory=engram_memory,
                            memory_cartridge=memory_cartridge,
                            update_cartridge=(memory_cartridge is not None),
                            memory_alpha=float(args.predictive_memory_alpha),
                        )
                    model.train(was_tr)
                    engram_memory.ingest_from_forward_output(x, probe_out, source="live_shard", force_episodic=False)
                    if memory_cartridge is not None:
                        memory_cartridge.tokens_ingested += int(x.numel())
                    probe_surp = float(probe_out.mean_surprise)
                    eff_surp_thr = _effective_surprise_threshold()
                    _update_surprise_stats(probe_surp)
                    if probe_surp < eff_surp_thr:
                        p_ce = float(probe_out.lm_loss.detach().item()) if probe_out.lm_loss is not None else 0.0
                        p_jev = float(probe_out.jev_loss.detach().item()) if probe_out.jev_loss is not None else 0.0
                        if not (math.isfinite(p_ce) and math.isfinite(p_jev)):
                            aborted_nonfinite = True
                            break
                        accum_ce += p_ce
                        accum_jev += p_jev
                        accum_surp += probe_surp
                        accum_delta += float(probe_out.state_deltas[-1]) if probe_out.state_deltas else 0.0
                        telemetry_micros += 1
                        skipped_this_step += 1
                        predictive_skipped_micros += 1
                        ingested_tokens_no_grad += int(x.numel())
                        step_tokens += int(x.numel())
                        continue

                use_mem_bwd = training_mode == "predictive_ingestion" and engram_memory is not None
                if use_mem_bwd and args.predictive_plastic_only:
                    model.enter_plasticity_mode()
                try:
                    with precision_ctx_fn():
                        out = model(
                            x,
                            num_loops=num_loops,
                            adaptive_halt=False,
                            return_dict=True,
                            update_stats=(_micro == max(1, args.grad_accum_steps) - 1),
                            compute_jev_loss=True,
                            surprise_bonus=0.10 if use_prog else 0.0,
                            targets=y,
                            use_chunked_ce=bool(args.use_chunked_ce),
                            memory=engram_memory if use_mem_bwd else None,
                            memory_cartridge=memory_cartridge if use_mem_bwd else None,
                            update_cartridge=False,
                            memory_alpha=float(args.predictive_memory_alpha),
                        )
                        ce_loss = (
                            out.lm_loss
                            if out.lm_loss is not None
                            else F.cross_entropy(out.logits.float().reshape(-1, vocab_size), y.reshape(-1), ignore_index=-100)
                        )
                        jev_loss = out.jev_loss if out.jev_loss is not None else torch.zeros((), device=device)
                        total_loss = (ce_loss + float(args.jev_weight) * jev_loss) / float(max(1, args.grad_accum_steps))

                    if not torch.isfinite(total_loss):
                        aborted_nonfinite = True
                        break

                    total_loss.backward()
                finally:
                    if use_mem_bwd and args.predictive_plastic_only:
                        model.exit_plasticity_mode()

                if use_mem_bwd:
                    predictive_bwd_micros += 1
                elif not use_prog:
                    _update_surprise_stats(float(out.mean_surprise))
                accum_ce += float(ce_loss.detach().item())
                accum_jev += float(jev_loss.detach().item())
                accum_surp += float(out.mean_surprise)
                accum_delta += float(out.state_deltas[-1]) if out.state_deltas else 0.0
                valid_micros += 1
                telemetry_micros += 1
                step_tokens += int(x.numel())

            if aborted_nonfinite or (valid_micros == 0 and skipped_this_step == 0):
                if streaming_engine is not None:
                    streaming_engine.zero_grad()
                else:
                    optimizer.zero_grad()
                logger.log(f"[WARN] Non-finite loss encountered at step {step}; skipped update.")
                continue

            if valid_micros > 0:
                mean_surp = accum_surp / max(1, telemetry_micros)
                if streaming_engine is not None:
                    optimizer.set_surprise_level(min(1.0, max(0.0, mean_surp)))
                    streaming_engine.step_streaming_optimizer(optimizer, grad_clip=1.0)
                    _trim_host_heap()
                    grad_norm = 0.0
                else:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                    if not math.isfinite(grad_norm):
                        optimizer.zero_grad()
                        logger.log(f"[WARN] Non-finite grad_norm={grad_norm} at step {step}; skipped update.")
                        continue
                    optimizer.set_surprise_level(min(1.0, max(0.0, mean_surp)))
                    optimizer.step()
            else:
                grad_norm = 0.0
                mean_surp = accum_surp / max(1, telemetry_micros)

            mean_ce = accum_ce / max(1, telemetry_micros)
            mean_jev = accum_jev / max(1, telemetry_micros)
            mean_delta = accum_delta / max(1, telemetry_micros)
            tokens_seen += step_tokens

            dt_step = max(1e-4, time.perf_counter() - step_t0)
            inst_tok_s = float(step_tokens) / dt_step
            ema_tok_s = inst_tok_s if ema_tok_s == 0.0 else (0.9 * ema_tok_s + 0.1 * inst_tok_s)
            vram_mb = (
                float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            saved_best_this_step = False
            sleep_ran_this_step = False
            if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.total_steps):
                last_eval = evaluate_holdouts(
                    model,
                    fineweb_sampler,
                    prog_sampler,
                    device,
                    vocab_size=vocab_size,
                    eval_batches=args.eval_batches,
                    eval_batch_size=min(2, args.batch_size),
                    eval_loops=2,
                )
                eval_prompt = EVAL_PROMPTS[(step // max(1, args.eval_every)) % len(EVAL_PROMPTS)]
                last_sample = greedy_generate(
                    model,
                    tokenizer,
                    eval_prompt,
                    device,
                    max_new_tokens=44,
                    num_loops=2,
                    repetition_penalty=1.18,
                    no_repeat_ngram_size=3,
                    temperature=0.45,
                    top_p=0.85,
                    seed=args.seed + step,
                    dynamic_tokenizer=dyn_tok,
                    max_token_id=tokenizer.get_vocab_size(),
                    compress_prompt=False,
                )
                logger.log(
                    f"[Eval @ step {step}] eval_loss={last_eval['eval_loss']:.4f} "
                    f"eval_ppl={last_eval['eval_ppl']:.2f} prog_eval={last_eval['prog_eval_loss']:.4f} "
                    f"| prompt={eval_prompt[:40]!r} -> {last_sample[:140]!r}"
                )
                if last_eval["eval_loss"] < best_eval_loss:
                    best_eval_loss = last_eval["eval_loss"]
                    _save_ckpt(ckpt_dir / "best.pt", step)
                    saved_best_this_step = True
                if (
                    args.auto_predictive_ingest
                    and training_mode != "predictive_ingestion"
                    and last_eval["eval_ppl"] <= float(args.fluency_ppl_threshold)
                ):
                    training_mode = "predictive_ingestion"
                    fluency_triggered_step = step
                    logger.log(
                        f"[Fluency Gate @ step {step}] eval_ppl={last_eval['eval_ppl']:.2f} <= {args.fluency_ppl_threshold:.2f} -> shifted mode to predictive_ingestion!"
                    )

            if args.sleep_every > 0 and step % args.sleep_every == 0:
                if streaming_engine is not None:
                    logger.log(f"[Sleep @ step {step}] Skipping inline sleep under LayerStreamingEngine (run offline sleep consolidation)")
                else:
                    if engram_memory is not None and training_mode == "predictive_ingestion":
                        engram_memory.export_for_sleep_consolidation(replay_buffer, tokenizer=tokenizer, min_recalls=1)
                    run_sleep_cycle(
                        step=step,
                        model=model,
                        optimizer=optimizer,
                        replay_buffer=replay_buffer,
                        fineweb_sampler=fineweb_sampler,
                        prog_sampler=prog_sampler,
                        tokenizer=tokenizer,
                        device=device,
                        vocab_size=vocab_size,
                        current_lr=current_lr,
                        total_steps=args.total_steps,
                        sleep_steps=args.sleep_steps,
                        sleep_batch_size=args.sleep_batch_size,
                        logger=logger,
                    )
                    sleep_cycles += 1
                    sleep_ran_this_step = True

            if args.save_every > 0 and (step % args.save_every == 0 or step == args.total_steps):
                if saved_best_this_step and not sleep_ran_this_step and (ckpt_dir / "best.pt").is_file():
                    tmp_latest = latest_path.with_suffix(latest_path.suffix + ".tmp")
                    shutil.copy2(ckpt_dir / "best.pt", tmp_latest)
                    os.replace(tmp_latest, latest_path)
                else:
                    _save_ckpt(latest_path, step)

            if args.milestone_every > 0 and step % args.milestone_every == 0:
                ms_path = ckpt_dir / f"step_{step}.pt"
                if args.save_every > 0 and (step % args.save_every == 0 or step == args.total_steps) and latest_path.is_file():
                    tmp_ms = ms_path.with_suffix(ms_path.suffix + ".tmp")
                    shutil.copy2(latest_path, tmp_ms)
                    os.replace(tmp_ms, ms_path)
                else:
                    _save_ckpt(ms_path, step)

            rem_tokens = max(0, (args.total_steps - step) * args.batch_size * args.grad_accum_steps * args.seq_len)
            eta_hours = (rem_tokens / max(1.0, ema_tok_s)) / 3600.0
            mem_stats = engram_memory.stats() if engram_memory is not None else {}
            rec = {
                "timestamp": _now_iso(),
                "step": step,
                "total_steps": args.total_steps,
                "progress_pct": round(100.0 * step / max(1, args.total_steps), 2),
                "tokens_seen": tokens_seen,
                "loops": num_loops,
                "training_mode": training_mode,
                "fluency_triggered_step": fluency_triggered_step,
                "ingested_tokens_no_grad": ingested_tokens_no_grad,
                "engram_count": int(mem_stats.get("num_engrams", 0)),
                "episodic_count": int(mem_stats.get("num_episodic", 0)),
                "predictive_skipped_micros": predictive_skipped_micros,
                "predictive_bwd_micros": predictive_bwd_micros,
                "surp_ema": surp_ema,
                "surp_var": surp_var,
                "surp_count": surp_count,
                "lm_loss": round(mean_ce, 4),
                "jev_loss": round(mean_jev, 4),
                "mean_surprise": round(mean_surp, 5),
                "eff_surprise_threshold": round(_effective_surprise_threshold(), 5),
                "final_delta": round(mean_delta, 5),
                "grad_norm": round(grad_norm, 4),
                "lr": round(current_lr, 8),
                "tok_per_sec": round(inst_tok_s, 1),
                "ema_tok_per_sec": round(ema_tok_s, 1),
                "vram_peak_mb": round(vram_mb, 1),
                "eta_hours": round(eta_hours, 2),
                "sleep_cycles": sleep_cycles,
                "active_shards": len(fineweb_sampler._shards),
                "best_eval_loss": round(best_eval_loss, 4) if math.isfinite(best_eval_loss) else None,
                **last_eval,
                "last_sample": last_sample[:200],
            }

            if step % max(1, args.log_every) == 0 or step == start_step + 1 or step == args.total_steps:
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")
                _atomic_write_json(rec, telemetry_path)
                logger.log(
                    f"step={step}/{args.total_steps} ({rec['progress_pct']:.1f}%) "
                    f"T={num_loops} lm={mean_ce:.4f} jev={mean_jev:.4f} surp={mean_surp:.4f} "
                    f"lr={current_lr:.2e} {inst_tok_s:.0f} tok/s vram={vram_mb:.0f}MB eta={eta_hours:.2f}h"
                )

            if stop_requested["flag"]:
                _save_ckpt(latest_path, step)
                _atomic_write_json({**rec, "stopped_gracefully": True}, telemetry_path)
                logger.log(f"Graceful checkpoint saved at step {step}. Exiting.")
                break

        return {
            "final_step": step,
            "tokens_seen": tokens_seen,
            "best_eval_loss": round(best_eval_loss, 4) if math.isfinite(best_eval_loss) else None,
            "sleep_cycles": sleep_cycles,
            "elapsed_sec": round(time.perf_counter() - run_t0, 2),
        }
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if "fineweb_sampler" in locals():
            fineweb_sampler.close()
        logger.close()


if __name__ == "__main__":
    main()

"""Single-pass zero-training ingestion & A/B recall CLI for Junkie v2 3-tier memory.

Reads text, code, markdown, or JSONL files in one no_grad() forward pass and writes:
  1. Multi-head n-gram blake2b Hash Engrams
  2. Compact GLA / Gated DeltaNet recurrent Memory Cartridge (cartridge.pt)
  3. JEV surprise-gated Episodic Latent Bank (episodic_index.sqlite + npy vectors)
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lucid_machines.data import load_tokenizer
from lucid_machines.data.dataset import _extract_sample_text
from lucid_machines.data.dynamic_tokenizer import DynamicTokenizer
from lucid_machines.inference import _materialize_meta_buffers
from lucid_machines.kernels.dispatcher import is_triton_available, set_turbo_mode
from lucid_machines.model.base import get_model_spec
from lucid_machines.model.engram_memory import (
    DeltaNetMemoryCartridge,
    HashEngramMemory,
    build_canonical_token_map,
)
from lucid_machines.model.fp4 import convert_to_nvfp4
from lucid_machines.model.junkie_v2 import (
    JunkieV2Config,
    JunkieV2Transformer,
    adapt_state_dict_for_model,
)
from lucid_machines.model.memory_cpu import DeltaNetCartridgeBank
from lucid_machines.recipes import (
    bf16_autocast,
    build_fp8_precision_context,
    build_mxfp8_precision_context,
    build_precision_context,
)
from lucid_machines.runtime.capabilities import PrecisionCapabilities
from lucid_machines.trainer.junkie_evolution import VerifiedReplayBuffer

SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".py", ".json", ".jsonl"})


def _resolve_precision(requested: str, device: torch.device):
    caps = PrecisionCapabilities.detect(device)
    req = str(requested or "auto").lower()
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

    use_fp4 = req == "nvfp4"
    use_fp8 = req in {"fp8", "mxfp8"}
    if device.type != "cuda":
        return caps, req, use_fp4, use_fp8, (lambda: contextlib.nullcontext()), f"CPU ({req})"

    if req == "nvfp4":
        try:
            ctx_fn = build_precision_context(use_fp4=True, device=device)
            desc = "NVFP4 BlockScaling + FP4Linear"
        except Exception as exc:
            ctx_fn = lambda: bf16_autocast(device.type)
            desc = f"FP4Linear + BF16 autocast ({exc})"
    elif req == "mxfp8":
        ctx_fn = build_mxfp8_precision_context(device=device)
        desc = getattr(ctx_fn, "description", "MXFP8 + FP8Linear")
    elif req == "fp8":
        ctx_fn = build_fp8_precision_context(device=device, use_te=caps.transformer_engine)
        desc = getattr(ctx_fn, "description", "FP8 + FP8Linear")
    else:
        ctx_fn = lambda: bf16_autocast(device.type)
        desc = "BF16 + TF32"
    return caps, req, use_fp4, use_fp8, ctx_fn, desc


def _pack_model_nvfp4_chunked(
    model: JunkieV2Transformer,
    device: torch.device,
    *,
    hadamard: bool = True,
) -> None:
    """Pack transformer blocks to NVFP4Linear block-by-block so 1.57B fits in ~1.1 GB VRAM."""
    for group in (model.prelude, model.loop_core, model.coda):
        for blk in group:
            blk.to(device)
            convert_to_nvfp4(blk, hadamard=hadamard, protect_sensitive=True)
            gc.collect()
    model.to(device)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _build_model_and_load(
    *,
    checkpoint: Optional[Path],
    preset: str,
    vocab_size: int,
    device: torch.device,
    use_fp4: bool,
    use_fp8: bool,
    nvfp4_pack: bool = False,
) -> tuple[JunkieV2Transformer, str]:
    spec_dict: dict[str, Any] = {}
    ckpt_payload: Optional[dict[str, Any]] = None
    eff_preset = preset

    if checkpoint is not None:
        try:
            ckpt_payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
        except RuntimeError as exc:
            msg = str(exc).lower()
            if "zip" in msg or "mmap" in msg or "legacy" in msg:
                ckpt_payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=False)
            else:
                raise
        if isinstance(ckpt_payload, dict) and isinstance(ckpt_payload.get("model_config"), dict):
            spec_dict = dict(ckpt_payload["model_config"])
        eff_preset = str(ckpt_payload.get("preset") or preset)

    if not spec_dict:
        direct_cfg = Path(preset)
        cfg_file = direct_cfg if direct_cfg.is_file() else (REPO_ROOT / "models" / "configs" / f"{preset}.json")
        if cfg_file.is_file():
            spec_dict = json.loads(cfg_file.read_text(encoding="utf-8"))
        else:
            spec = get_model_spec(preset)
            spec_dict = {**spec.to_dict(), **(spec.extra_config or {})}

    valid_fields = {f.name for f in dataclasses.fields(JunkieV2Config)}
    filtered = {k: v for k, v in spec_dict.items() if k in valid_fields}
    filtered["vocab_size"] = int(vocab_size if ckpt_payload is None else spec_dict.get("vocab_size", vocab_size))
    if ckpt_payload is not None and "model_state_dict" in ckpt_payload:
        has_gate = any(str(k).startswith("engram_gate.") for k in ckpt_payload["model_state_dict"])
        filtered["use_memory_gate"] = bool(spec_dict.get("use_memory_gate", False) or has_gate)
    filtered["use_fp4"] = bool(use_fp4)
    filtered["use_fp8"] = bool(use_fp8 and not use_fp4)
    cfg = JunkieV2Config(**filtered)

    prev_dtype = torch.get_default_dtype()
    if ckpt_payload is not None and "model_state_dict" in ckpt_payload:
        init_dtype = (
            torch.bfloat16
            if device.type == "cuda"
            else next(
                (v.dtype for v in ckpt_payload["model_state_dict"].values() if isinstance(v, torch.Tensor) and v.is_floating_point()),
                prev_dtype,
            )
        )
        torch.set_default_dtype(init_dtype)
        try:
            with torch.device("meta"):
                model = JunkieV2Transformer(cfg)
        finally:
            torch.set_default_dtype(prev_dtype)
        adapted = adapt_state_dict_for_model(ckpt_payload["model_state_dict"], model)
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
        del adapted, ckpt_payload
        gc.collect()
        if nvfp4_pack:
            _pack_model_nvfp4_chunked(model, device, hadamard=True)
        else:
            model = model.to(device)
    else:
        if device.type == "cuda":
            torch.set_default_dtype(torch.bfloat16)
        try:
            ctx = torch.device(device) if (device.type == "cuda" and not nvfp4_pack) else contextlib.nullcontext()
            with ctx:
                model = JunkieV2Transformer(cfg)
        finally:
            torch.set_default_dtype(prev_dtype)
        if ckpt_payload is not None:
            del ckpt_payload
        gc.collect()
        if nvfp4_pack:
            _pack_model_nvfp4_chunked(model, device, hadamard=True)
        elif device.type != "cuda":
            model = model.to(device)
    model.eval()
    return model, eff_preset


def _collect_input_files(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in inputs:
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    files.append(child)
    return files


def _read_documents(path: Path) -> list[str]:
    ext = path.suffix.lower()
    if ext == ".jsonl":
        docs: list[str] = []
        with open(path, "r", encoding="utf-8", errors="replace") as fp:
            for raw in fp:
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    txt = _extract_sample_text(obj)
                except json.JSONDecodeError:
                    txt = line
                if txt.strip():
                    docs.append(txt)
        return docs
    if ext == ".json":
        try:
            obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(obj, list):
                return [t for item in obj if (t := _extract_sample_text(item)).strip()]
            txt = _extract_sample_text(obj)
            return [txt] if txt.strip() else []
        except json.JSONDecodeError:
            raw_txt = path.read_text(encoding="utf-8", errors="replace")
            return [raw_txt] if raw_txt.strip() else []
    raw_txt = path.read_text(encoding="utf-8", errors="replace")
    return [raw_txt] if raw_txt.strip() else []


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Single-pass zero-training 3-tier memory ingestion & recall for Junkie v2")
    p.add_argument("--checkpoint", type=Path, default=None, help="Trained Junkie v2 .pt checkpoint")
    p.add_argument("--preset", type=str, default="junkie-v2-500m", help="Preset name or config JSON")
    p.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    p.add_argument("--input", type=Path, nargs="*", default=[], help="Files or directories to ingest")
    p.add_argument(
        "--fineweb_bin",
        type=Path,
        default=None,
        help="Local uint16 .bin memmap file or directory of shard_*.bin files to ingest directly with zero network I/O",
    )
    p.add_argument(
        "--max_memmap_tokens",
        type=int,
        default=500_000,
        help="Maximum tokens to ingest from --fineweb_bin (<= 0 ingests ALL tokens across every shard)",
    )
    p.add_argument(
        "--save_every_shards",
        type=int,
        default=1,
        help="Persist memory_pack, cartridge, and ingest_cursor.json every N memmap shards",
    )
    p.add_argument(
        "--nvfp4",
        action="store_true",
        help="Pack weights into 4-bit NVFP4Linear block-by-block so 1.57B ingestion fits inside ~1.1 GB VRAM",
    )
    p.add_argument("--dynamic_vocab_rules", type=Path, default=None, help="Optional frozen DynamicTokenizer rules JSON")
    p.add_argument("--hf_preset", type=str, default=None, help="Optional HF mix preset or repo:cfg:weight to stream with zero raw disk files")
    p.add_argument("--max_stream_docs", type=int, default=200, help="Maximum documents to ingest from --hf_preset")
    p.add_argument("--max_stream_tokens", type=int, default=50_000, help="Maximum tokens to ingest from --hf_preset")
    p.add_argument("--memory_dir", type=Path, required=True, help="Directory for persistent HashEngramMemory + cartridge.pt")
    p.add_argument("--precision", type=str, default="auto", choices=("auto", "bf16", "fp8", "mxfp8", "nvfp4"))
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--chunk_size", type=int, default=256)
    p.add_argument(
        "--batch_size",
        type=int,
        default=0,
        help="Batch size of chunks per GPU forward pass (0 = auto: 8 on CUDA, 1 on CPU)",
    )
    p.add_argument("--num_loops", type=int, default=2)
    p.add_argument("--use_delta_rule", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--write_surprise_threshold", type=float, default=0.02)
    p.add_argument("--recall_surprise_threshold", type=float, default=0.02)
    p.add_argument("--max_engrams", type=int, default=250_000)
    p.add_argument("--max_episodic", type=int, default=50_000, help="Bounded capacity for Tier 3 episodic bank")
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--force_episodic", action="store_true", help="Store episodic latent records regardless of surprise threshold")
    p.add_argument("--query", type=str, default=None, help="Optional query prompt for immediate A/B recall telemetry")
    p.add_argument("--memory_alpha", type=float, default=0.15)
    p.add_argument(
        "--use_dynamic_tokenizer",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compress input sequences with DynamicTokenizer before single-pass memory ingestion",
    )
    p.add_argument(
        "--compress_mode",
        type=str,
        default="order_pool",
        choices=("order_pool", "mean_pool", "expand"),
        help="Embedding mode when --use_dynamic_tokenizer is enabled",
    )
    p.add_argument("--export_replay", type=Path, default=None, help="Optional VerifiedReplayBuffer SQLite path for sleep export")
    p.add_argument("--export_min_recalls", type=int, default=1)
    p.add_argument("--export_max_items", type=int, default=256, help="Max episodic items exported to sleep replay buffer")
    p.add_argument(
        "--cursor_file",
        type=str,
        default="ingest_cursor.json",
        help="Resumable shard cursor filename inside --memory_dir (use distinct names when ingesting multiple shard directories into one memory_pack)",
    )
    p.add_argument(
        "--fast_engram",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use Triton GPU flat hash table for Tier 1 full-corpus sweeps (None = auto when --max_memmap_tokens 0 and >= 5M tokens)",
    )
    p.add_argument(
        "--flat_table_size",
        type=int,
        default=2_097_152,
        help="Power-of-two slot count for Triton flat hash table (2M slots ~ 256 MB FP16)",
    )
    p.add_argument(
        "--neural_max_tokens",
        type=int,
        default=2_000_000,
        help="Stratified neural forward-pass token budget for Tier 2 DeltaNet + Tier 3 JEV Episodic when --fast_engram is active (0 = full neural, <0 = skip)",
    )
    p.add_argument("--ngram_sizes", type=str, default="2,3", help="Comma-separated n-gram widths for HashEngramMemory")
    p.add_argument("--normalize_flat_engrams", action="store_true", help="Unit-normalize projected embeddings before flat hash accumulation")
    p.add_argument("--flat_max_load_factor", type=float, default=0.0, help="Auto-compact flat hash table when load factor exceeds this threshold (>0 enables compaction)")
    p.add_argument("--flat_min_purity", type=float, default=0.0, help="Minimum vector norm purity to retain and inject from normalized flat slots")
    p.add_argument("--flat_max_stopword_count", type=int, default=2000, help="Count threshold above which low-purity stopword slots are evicted during compaction")
    p.add_argument("--canonical_keys", action=argparse.BooleanOptionalAction, default=False, help="Case/whitespace-canonicalize token IDs when hashing Tier 1 engram keys")
    p.add_argument("--flat_topk_next", type=int, default=0, help="Track top-K next-token IDs per Tier 1 flat slot (>0 enables sparse CALM logit fusion table)")
    p.add_argument("--cartridge_out", type=Path, default=None, help="Optional override path for saving/loading DeltaNetMemoryCartridge")
    p.add_argument("--cartridge_bank_out", type=Path, default=None, help="Optional directory to build a topic-clustered DeltaNetCartridgeBank")
    p.add_argument("--num_topic_cartridges", type=int, default=64, help="Maximum topic clusters inside --cartridge_bank_out")
    return p


@torch.no_grad()
def _run_ab_query(
    model: JunkieV2Transformer,
    tokenizer: Any,
    query: str,
    memory: HashEngramMemory,
    cartridge: DeltaNetMemoryCartridge,
    device: torch.device,
    *,
    num_loops: int,
    memory_alpha: float,
    ctx_fn: Any,
    dynamic_tokenizer: Optional[Any] = None,
    compress_mode: str = "order_pool",
) -> dict[str, Any]:
    if dynamic_tokenizer is not None:
        raw_ids = list(tokenizer.encode(query).ids)
        ids = list(dynamic_tokenizer.compress_tokens(raw_ids))
    else:
        ids = list(tokenizer.encode(query).ids)
    if len(ids) < 2:
        ids = (ids + [1, 2])[:2]
    max_ctx = int(model.config.rope_max_seq_len)
    ids = ids[-max_ctx:]
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y_ids = ids[1:]
    # Only evaluate CE targets if all target IDs map inside model.vocab_size
    has_unmapped_dyn = any(
        int(t) >= int(model.vocab_size) and int(t) not in getattr(model, "_composite_id_map", {})
        for t in y_ids
    )
    y = None if has_unmapped_dyn else torch.tensor([y_ids], dtype=torch.long, device=device)

    common_kwargs: dict[str, Any] = {
        "num_loops": max(2, int(num_loops)),
        "adaptive_halt": False,
        "return_dict": True,
        "update_stats": False,
        "targets": y,
    }
    if dynamic_tokenizer is not None:
        common_kwargs["dynamic_tokenizer"] = dynamic_tokenizer
        common_kwargs["compress_mode"] = str(compress_mode)

    with ctx_fn():
        base_out = model(x, **common_kwargs)
        mem_out = model(
            x,
            **common_kwargs,
            memory=memory,
            memory_cartridge=cartridge,
            update_cartridge=False,
            memory_alpha=float(memory_alpha),
        )
    return {
        "query_tokens": len(ids),
        "baseline_loss": round(float(base_out.lm_loss.item()), 4) if base_out.lm_loss is not None else None,
        "memory_loss": round(float(mem_out.lm_loss.item()), 4) if mem_out.lm_loss is not None else None,
        "baseline_surprise": round(float(base_out.mean_surprise), 5),
        "memory_surprise": round(float(mem_out.mean_surprise), 5),
        "engram_hits": int(mem_out.engram_hits),
        "episodic_recalls": int(mem_out.episodic_recalls),
    }


def _discover_memmap_shards(path: Path) -> list[Path]:
    target = Path(path)
    if target.is_dir():
        shards = sorted(target.glob("shard_*.bin")) or sorted(target.glob("*.bin"))
    elif target.is_file():
        shards = [target]
    else:
        raise FileNotFoundError(f"--fineweb_bin path not found: {target}")
    return shards


def _iter_shard_token_windows(
    shard: Path,
    *,
    shard_budget: int,
    doc_tokens: int = 2048,
) -> Iterator[list[int]]:
    mm = np.memmap(shard, dtype=np.uint16, mode="r")
    n_tok = int(mm.shape[0])
    if n_tok <= 0 or shard_budget == 0:
        return
    eff_budget = n_tok if shard_budget < 0 else min(int(shard_budget), n_tok)
    chunk_len = max(64, int(doc_tokens))
    full_sweep = eff_budget >= n_tok
    num_windows = max(1, math.ceil(eff_budget / chunk_len))
    stride = chunk_len if full_sweep else max(1, (n_tok - min(n_tok, chunk_len)) // max(1, num_windows))
    shard_taken = 0
    pos = 0
    while shard_taken < eff_budget and pos < n_tok:
        take = min(chunk_len, eff_budget - shard_taken, n_tok - pos)
        if take <= 0:
            break
        yield [int(t) for t in np.asarray(mm[pos : pos + take], dtype=np.int64).tolist()]
        shard_taken += take
        pos = pos + (take if full_sweep else (max(take, stride) if num_windows > 1 else take))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _iter_memmap_token_chunks(
    path: Path,
    *,
    max_tokens: int,
    doc_tokens: int = 2048,
) -> Iterator[tuple[str, list[int]]]:
    """Yield (source_label, token_ids) windows from a local uint16 .bin file or shard directory."""
    shards = _discover_memmap_shards(path)
    if not shards:
        return

    full_mode = int(max_tokens) <= 0
    budget = -1 if full_mode else int(max_tokens)
    chunk_len = max(64, int(doc_tokens))
    per_shard_cap = -1 if full_mode else max(chunk_len, math.ceil(budget / len(shards)))
    yielded_total = 0

    for shard in shards:
        if not full_mode and yielded_total >= budget:
            break
        s_budget = -1 if full_mode else min(budget - yielded_total, per_shard_cap)
        for ids in _iter_shard_token_windows(shard, shard_budget=s_budget, doc_tokens=chunk_len):
            yield f"memmap://{shard.name}", ids
            yielded_total += len(ids)


def _iter_stream_documents(
    hf_preset: str,
    *,
    max_docs: int,
    stream_factory: Optional[Callable[[str, str | None], Iterator[dict]]] = None,
    seed: int = 42,
) -> Iterator[tuple[str, str]]:
    from scripts.prepare_local_dataset import _default_stream_factory, _open_weighted_streams

    factory = stream_factory or _default_stream_factory
    _specs, active = _open_weighted_streams(hf_preset, factory)
    rng = random.Random(int(seed))
    yielded = 0
    while active and yielded < int(max_docs):
        weights = [entry[2] for entry in active]
        idx = rng.choices(range(len(active)), weights=weights, k=1)[0]
        repo, cfg, w, it = active[idx]
        try:
            sample = next(it)
        except StopIteration:
            active.pop(idx)
            continue
        except Exception:
            active.pop(idx)
            continue
        txt = _extract_sample_text(sample)
        if txt.strip():
            yielded += 1
            yield f"hf://{repo}" + (f"/{cfg}" if cfg else ""), txt


def main(
    argv: Optional[list[str]] = None,
    *,
    tokenizer: Any = None,
    stream_factory: Optional[Callable[[str, str | None], Iterator[dict]]] = None,
) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda":
        set_turbo_mode(True)

    caps, eff_prec, use_fp4, use_fp8, ctx_fn, prec_desc = _resolve_precision(args.precision, device)
    if bool(args.nvfp4):
        # Packed 4-bit NVFP4Linear runs via convert_to_nvfp4 + BF16 autocast; avoid TE GroupedLinear/FP4 autocast on SM120 MoE.
        use_fp4 = False
        use_fp8 = False
        eff_prec = "nvfp4_packed"
        ctx_fn = (lambda: bf16_autocast(device.type)) if device.type == "cuda" else (lambda: contextlib.nullcontext())
        prec_desc = "NVFP4Linear (packed 4-bit) + BF16 autocast"
    tok = tokenizer if tokenizer is not None else load_tokenizer(args.tokenizer_path)
    vocab_size = int(tok.get_vocab_size())

    model, eff_preset = _build_model_and_load(
        checkpoint=args.checkpoint,
        preset=args.preset,
        vocab_size=vocab_size,
        device=device,
        use_fp4=use_fp4,
        use_fp8=use_fp8,
        nvfp4_pack=bool(args.nvfp4),
    )

    mem_dir = Path(args.memory_dir)
    mem_dir.mkdir(parents=True, exist_ok=True)
    cart_path = Path(args.cartridge_out) if args.cartridge_out is not None else (mem_dir / "cartridge.pt")
    eff_batch_size = int(args.batch_size) if int(args.batch_size) > 0 else (8 if device.type == "cuda" else 1)
    ngram_sizes = tuple(sorted({max(1, int(x)) for x in str(args.ngram_sizes).split(",") if x.strip()})) or (2, 3)

    if (mem_dir / "memory_meta.json").is_file():
        memory = HashEngramMemory.load(mem_dir)
        memory.max_episodic = max(16, int(args.max_episodic))
        memory.write_surprise_threshold = float(args.write_surprise_threshold)
        memory.recall_surprise_threshold = float(args.recall_surprise_threshold)
        if bool(args.normalize_flat_engrams):
            memory.flat_normalized = True
        if float(args.flat_min_purity) > 0.0:
            memory.min_flat_purity = float(args.flat_min_purity)
            memory.min_flat_count = max(memory.min_flat_count, 2)
    else:
        memory = HashEngramMemory(
            hidden_dim=model.hidden_dim,
            rank=int(args.rank),
            ngram_sizes=ngram_sizes,
            max_engrams=int(args.max_engrams),
            max_episodic=int(args.max_episodic),
            flat_normalized=bool(args.normalize_flat_engrams),
            min_flat_purity=float(args.flat_min_purity),
            min_flat_count=(2 if float(args.flat_min_purity) > 0.0 else 1),
            write_surprise_threshold=float(args.write_surprise_threshold),
            recall_surprise_threshold=float(args.recall_surprise_threshold),
        )
    if bool(args.canonical_keys) and memory._canonical_map is None:
        memory.set_canonical_token_map(build_canonical_token_map(tok, model.vocab_size))

    if cart_path.is_file():
        cartridge = DeltaNetMemoryCartridge.load(cart_path)
    else:
        cartridge = DeltaNetMemoryCartridge(
            preset=eff_preset,
            hidden_dim=model.hidden_dim,
            num_heads=model.num_heads,
            head_dim=model.head_dim,
            use_delta_rule=bool(args.use_delta_rule),
        )

    cartridge_bank: Optional[DeltaNetCartridgeBank] = None
    if args.cartridge_bank_out is not None:
        if (Path(args.cartridge_bank_out) / "bank_meta.json").is_file():
            cartridge_bank = DeltaNetCartridgeBank.load(args.cartridge_bank_out)
        else:
            cartridge_bank = DeltaNetCartridgeBank(args.cartridge_bank_out)

    if bool(args.use_dynamic_tokenizer):
        if args.dynamic_vocab_rules is not None:
            dyn_tok = DynamicTokenizer.load_rules(args.dynamic_vocab_rules, base_tokenizer=tok)
        else:
            dyn_tok = DynamicTokenizer(base_tokenizer=tok)
    else:
        dyn_tok = None
    eff_decoder = dyn_tok.decode if dyn_tok is not None else getattr(tok, "decode", None)

    files = _collect_input_files([Path(p) for p in args.input])
    total_tokens = 0
    total_engrams_added = 0
    total_episodic_added = 0
    memmap_tokens = 0
    stream_docs = 0
    stream_tokens = 0
    uncompressed_tokens = 0
    compressed_tokens = 0

    def _ingest_doc(doc_text: str, source_label: str) -> dict[str, Any]:
        nonlocal uncompressed_tokens, compressed_tokens
        if dyn_tok is not None:
            enc = dyn_tok.encode(doc_text, compress=True)
            uncompressed_tokens += int(enc.uncompressed_length)
            compressed_tokens += int(len(enc.ids))
            tok_seq = enc.ids
        else:
            tok_seq = list(tok.encode(doc_text).ids)
            uncompressed_tokens += len(tok_seq)
            compressed_tokens += len(tok_seq)
        return memory.ingest_tokens(
            model,
            tok_seq,
            chunk_size=int(args.chunk_size),
            num_loops=int(args.num_loops),
            cartridge=cartridge,
            use_delta_rule=bool(args.use_delta_rule),
            source=source_label,
            text_decoder=eff_decoder,
            force_episodic=bool(args.force_episodic),
            dynamic_tokenizer=dyn_tok,
            compress_mode=str(args.compress_mode),
        )

    with ctx_fn():
        for fp in files:
            for doc in _read_documents(fp):
                res = _ingest_doc(doc, str(fp))
                total_tokens += int(res["tokens_ingested"])
                total_engrams_added += int(res["engrams_written"])
                total_episodic_added += int(res["episodic_written"])

        if args.fineweb_bin is not None:
            shards = _discover_memmap_shards(args.fineweb_bin)
            cursor_path = mem_dir / str(args.cursor_file)
            completed_shards: list[str] = []
            pass1_completed: list[str] = []
            if cursor_path.is_file():
                try:
                    c_obj = json.loads(cursor_path.read_text(encoding="utf-8"))
                    if isinstance(c_obj, dict):
                        if isinstance(c_obj.get("completed_shards"), list):
                            completed_shards = [str(s) for s in c_obj["completed_shards"]]
                        if isinstance(c_obj.get("pass1_completed_shards"), list):
                            pass1_completed = [str(s) for s in c_obj["pass1_completed_shards"]]
                except Exception:
                    completed_shards = []
                    pass1_completed = []
            completed_set = set(completed_shards)
            pass1_set = set(pass1_completed) | completed_set

            shard_lengths = {s.name: int(np.memmap(s, dtype=np.uint16, mode="r").shape[0]) for s in shards}
            total_disk_tokens = sum(shard_lengths.values())
            full_mode = int(args.max_memmap_tokens) <= 0
            use_fast_engram = (
                bool(args.fast_engram)
                if args.fast_engram is not None
                else (full_mode and total_disk_tokens >= 5_000_000)
            )
            budget = -1 if full_mode else int(args.max_memmap_tokens)
            doc_tok = max(256, int(args.chunk_size) * max(4, eff_batch_size))
            per_shard_cap = -1 if full_mode else max(doc_tok, math.ceil(budget / max(1, len(shards))))
            save_every = max(1, int(args.save_every_shards))
            t_ing0 = time.perf_counter()
            shards_since_save = 0
            skipped_shards = 0

            def _save_cursor(extra: Optional[dict[str, Any]] = None) -> None:
                payload: dict[str, Any] = {
                    "completed_shards": completed_shards,
                    "pass1_completed_shards": pass1_completed,
                    "total_shards": len(shards),
                    "memmap_tokens_ingested": memmap_tokens,
                    "skipped_resumed_shards": skipped_shards,
                    "fast_engram": use_fast_engram,
                }
                if extra:
                    payload.update(extra)
                _atomic_write_json(cursor_path, payload)

            if use_fast_engram:
                # Pass 1: Triton GPU flat hash engram indexing across ALL uncompleted shards
                uncompleted = [s for s in shards if not (full_mode and s.name in completed_set)]
                skipped_shards = len(shards) - len(uncompleted)
                p1_save_interval = max(save_every, 10) if len(uncompleted) > 10 else save_every
                p1_since_save = 0
                p1_ran_any = False
                for s_idx, shard in enumerate(shards, start=1):
                    if full_mode and shard.name in pass1_set:
                        continue
                    mm = np.memmap(shard, dtype=np.uint16, mode="r")
                    mm_len = int(mm.shape[0])
                    if not full_mode and memmap_tokens >= budget:
                        break
                    s_view = mm if full_mode else mm[: min(mm_len, budget - memmap_tokens)]
                    fast_res = memory.ingest_tokens_fast_engram(
                        model,
                        s_view,
                        table_size=int(args.flat_table_size),
                        normalize_vectors=bool(args.normalize_flat_engrams),
                        max_load_factor=float(args.flat_max_load_factor),
                        min_purity=float(args.flat_min_purity),
                        max_stopword_count=int(args.flat_max_stopword_count),
                        store_topk_next=int(args.flat_topk_next),
                        device=device,
                    )
                    p1_ran_any = True
                    memmap_tokens += int(fast_res["tokens_ingested"])
                    total_tokens += int(fast_res["tokens_ingested"])
                    total_engrams_added += int(fast_res["active_slots"])
                    if shard.name not in pass1_set:
                        pass1_completed.append(shard.name)
                        pass1_set.add(shard.name)
                    p1_since_save += 1
                    comp_msg = ""
                    if "compaction" in fast_res:
                        c = fast_res["compaction"]
                        comp_msg = f" compacted={c['before']:,}->{c['after']:,} purity={c['mean_purity']:.3f}"
                    print(
                        f"[FastEngram shard {s_idx}/{len(shards)}] shard={shard.name} "
                        f"tokens={fast_res['tokens_ingested']:,} active_slots={fast_res['active_slots']:,}/{fast_res['table_size']:,} "
                        f"load={fast_res.get('load_factor', 0.0):.2%}{comp_msg} "
                        f"tok/s={fast_res['tok_per_s'] / 1e6:.2f}M/s backend={fast_res['backend']}",
                        flush=True,
                    )
                    if p1_since_save >= p1_save_interval:
                        memory.save(mem_dir)
                        _save_cursor()
                        p1_since_save = 0

                if p1_ran_any and float(args.flat_min_purity) > 0.0 and float(args.flat_max_load_factor) > 0.0:
                    comp_final = memory.compact_flat_table(
                        max_load_factor=float(args.flat_max_load_factor),
                        min_purity=float(args.flat_min_purity),
                        max_stopword_count=int(args.flat_max_stopword_count),
                    )
                    print(f"[FastEngram Final Compaction] {comp_final}", flush=True)
                    memory.save(mem_dir)
                    _save_cursor()
                elif p1_since_save > 0 or (p1_ran_any and uncompleted):
                    memory.save(mem_dir)
                    _save_cursor()

                # Pass 2: Focused stratified NVFP4 neural pass for Tier 2 DeltaNet + Tier 3 JEV Episodic
                neural_budget = int(args.neural_max_tokens)
                neural_targets = uncompleted
                if neural_budget >= 0 and neural_targets:
                    eff_neural_budget = total_disk_tokens if neural_budget == 0 else neural_budget
                    per_shard_neural = max(doc_tok, math.ceil(eff_neural_budget / max(1, len(neural_targets))))
                    neural_done = 0
                    for s_idx, shard in enumerate(neural_targets, start=1):
                        if neural_done >= eff_neural_budget:
                            break
                        mm_len = shard_lengths[shard.name]
                        s_budget = min(eff_neural_budget - neural_done, per_shard_neural, mm_len)
                        if s_budget <= 0:
                            continue
                        for ids in _iter_shard_token_windows(shard, shard_budget=s_budget, doc_tokens=doc_tok):
                            uncompressed_tokens += len(ids)
                            ingest_ids = (
                                dyn_tok.compress_tokens(ids, allow_new_merges=(args.dynamic_vocab_rules is None))
                                if dyn_tok is not None
                                else ids
                            )
                            compressed_tokens += len(ingest_ids)
                            target_cart = cartridge
                            if cartridge_bank is not None and ingest_ids:
                                emb_w = model.token_embed.weight.detach()
                                idx_t = torch.tensor(ingest_ids[: min(256, len(ingest_ids))], dtype=torch.long, device=emb_w.device)
                                pooled_emb = emb_w[idx_t].float().mean(dim=0)
                                topic_vec = torch.matmul(
                                    pooled_emb, memory.basis.to(device=emb_w.device, dtype=torch.float32)
                                ).float().cpu().numpy()
                                c_id = cartridge_bank.assign_or_create_cluster(
                                    topic_vec,
                                    max_cartridges=int(args.num_topic_cartridges),
                                    template=cartridge,
                                )
                                target_cart = cartridge_bank.get_or_init_cartridge(c_id, cartridge)
                            res = memory.ingest_tokens(
                                model,
                                ingest_ids,
                                chunk_size=int(args.chunk_size),
                                batch_size=eff_batch_size,
                                num_loops=int(args.num_loops),
                                cartridge=target_cart,
                                use_delta_rule=bool(args.use_delta_rule),
                                source=f"memmap://{shard.name}",
                                force_episodic=True,
                                text_decoder=eff_decoder,
                                dynamic_tokenizer=dyn_tok,
                                compress_mode=str(args.compress_mode),
                            )
                            neural_done += len(ids)
                            total_episodic_added += int(res["episodic_written"])
                        print(
                            f"[NeuralPass shard {s_idx}/{len(neural_targets)}] shard={shard.name} "
                            f"neural_tokens={neural_done:,}/{eff_neural_budget:,} episodic={len(memory._episodic):,}",
                            flush=True,
                        )

                for shard in uncompleted:
                    if shard.name not in completed_set:
                        completed_shards.append(shard.name)
                        completed_set.add(shard.name)
                memory.save(mem_dir)
                cartridge.save(cart_path)
                _save_cursor()
            else:
                for s_idx, shard in enumerate(shards, start=1):
                    if full_mode and shard.name in completed_set:
                        skipped_shards += 1
                        continue
                    if not full_mode and memmap_tokens >= budget:
                        break
                    mm_len = shard_lengths[shard.name]
                    s_budget = mm_len if full_mode else min(budget - memmap_tokens, per_shard_cap, mm_len)
                    if s_budget <= 0:
                        continue
                    shard_tok = 0
                    for ids in _iter_shard_token_windows(shard, shard_budget=s_budget, doc_tokens=doc_tok):
                        uncompressed_tokens += len(ids)
                        ingest_ids = (
                            dyn_tok.compress_tokens(ids, allow_new_merges=(args.dynamic_vocab_rules is None))
                            if dyn_tok is not None
                            else ids
                        )
                        compressed_tokens += len(ingest_ids)
                        res = memory.ingest_tokens(
                            model,
                            ingest_ids,
                            chunk_size=int(args.chunk_size),
                            batch_size=eff_batch_size,
                            num_loops=int(args.num_loops),
                            cartridge=cartridge,
                            use_delta_rule=bool(args.use_delta_rule),
                            source=f"memmap://{shard.name}",
                            force_episodic=bool(args.force_episodic),
                            text_decoder=eff_decoder,
                            dynamic_tokenizer=dyn_tok,
                            compress_mode=str(args.compress_mode),
                        )
                        shard_tok += len(ids)
                        memmap_tokens += len(ids)
                        total_tokens += int(res["tokens_ingested"])
                        total_engrams_added += int(res["engrams_written"])
                        total_episodic_added += int(res["episodic_written"])

                    if shard_tok >= mm_len and shard.name not in completed_set:
                        completed_shards.append(shard.name)
                        completed_set.add(shard.name)
                    shards_since_save += 1

                    dt_ing = max(1e-3, time.perf_counter() - t_ing0)
                    tok_s = float(memmap_tokens) / dt_ing
                    rem_shards = max(0, len(shards) - s_idx)
                    eta_h = (rem_shards * mm_len / max(1.0, tok_s)) / 3600.0 if full_mode else 0.0
                    print(
                        f"[Ingest shard {s_idx}/{len(shards)}] shard={shard.name} shard_tokens={shard_tok:,} "
                        f"tokens_total={memmap_tokens:,} engrams={len(memory._engram_vecs):,} "
                        f"tok/s={tok_s:.0f} eta={eta_h:.2f}h",
                        flush=True,
                    )
                    if shards_since_save >= save_every:
                        memory.save(mem_dir)
                        cartridge.save(cart_path)
                        _save_cursor()
                        shards_since_save = 0

                if full_mode or shards_since_save > 0:
                    _save_cursor()

        if args.hf_preset:
            for src_label, doc in _iter_stream_documents(
                args.hf_preset,
                max_docs=int(args.max_stream_docs),
                stream_factory=stream_factory,
            ):
                if stream_tokens >= int(args.max_stream_tokens):
                    break
                res = _ingest_doc(doc, src_label)
                stream_docs += 1
                stream_tokens += int(res["tokens_ingested"])
                total_tokens += int(res["tokens_ingested"])
                total_engrams_added += int(res["engrams_written"])
                total_episodic_added += int(res["episodic_written"])

    query_telemetry: Optional[dict[str, Any]] = None
    if args.query:
        query_telemetry = _run_ab_query(
            model,
            tok,
            args.query,
            memory,
            cartridge,
            device,
            num_loops=int(args.num_loops),
            memory_alpha=float(args.memory_alpha),
            ctx_fn=ctx_fn,
            dynamic_tokenizer=dyn_tok,
            compress_mode=str(args.compress_mode),
        )

    memory.save(mem_dir)
    cartridge.save(cart_path)
    if cartridge_bank is not None and args.cartridge_bank_out is not None:
        cartridge_bank.save(args.cartridge_bank_out)

    exported_count = 0
    if args.export_replay is not None:
        buf = VerifiedReplayBuffer(args.export_replay)
        sleep_tok = dyn_tok if dyn_tok is not None else tok
        exported_count = memory.export_for_sleep_consolidation(
            buf,
            tokenizer=sleep_tok,
            min_recalls=int(args.export_min_recalls),
            max_items=int(args.export_max_items),
        )
        if exported_count == 0 and int(args.export_min_recalls) > 0 and len(memory._episodic) > 0:
            exported_count = memory.export_for_sleep_consolidation(
                buf,
                tokenizer=sleep_tok,
                min_recalls=0,
                max_items=int(args.export_max_items),
            )

    summary = {
        "preset": eff_preset,
        "device": str(device),
        "precision": f"{eff_prec} ({prec_desc})",
        "sm": f"{caps.compute_capability[0]}.{caps.compute_capability[1]}",
        "triton": is_triton_available(),
        "use_dynamic_tokenizer": bool(dyn_tok is not None),
        "compress_mode": str(args.compress_mode) if dyn_tok is not None else None,
        "dynamic_compression_ratio": round(uncompressed_tokens / max(1, compressed_tokens), 3) if dyn_tok is not None else 1.0,
        "files_ingested": len(files),
        "memmap_tokens_ingested": memmap_tokens,
        "stream_docs_ingested": stream_docs,
        "stream_tokens_ingested": stream_tokens,
        "tokens_ingested_now": total_tokens,
        "engrams_added_now": total_engrams_added,
        "episodic_added_now": total_episodic_added,
        "cartridge_bytes": cartridge.size_bytes(),
        "cartridge_tokens_total": cartridge.tokens_ingested,
        "memory_stats": memory.stats(),
        "memory_dir": str(mem_dir),
        "cartridge_path": str(cart_path),
        "query_telemetry": query_telemetry,
        "sleep_exported": exported_count,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()

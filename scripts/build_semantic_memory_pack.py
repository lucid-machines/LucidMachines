#!/usr/bin/env python3
"""Build NVMeDenseSemanticIndex + VariableSuffixMemory from original local shards or public corpora."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from heal_and_grpo_junkie_v2_1 import _pack_frozen_experts_nvfp4  # noqa: E402

from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.inference import build_junkie_v2_from_checkpoint  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.model.engram_memory import HashEngramMemory  # noqa: E402
from lucid_machines.model.semantic_memory import (  # noqa: E402
    NVMeDenseSemanticIndex,
    VariableSuffixMemory,
)
from lucid_machines.recipes import build_precision_context  # noqa: E402
from lucid_machines.runtime.capabilities import PrecisionCapabilities  # noqa: E402


def _iter_shard_passages(shards_dir: Path, *, max_passages: int, window_tokens: int) -> list[np.ndarray]:
    shards = sorted(shards_dir.rglob("*.bin"))
    if not shards:
        return []
    per_shard = max(1, (int(max_passages) + len(shards) - 1) // len(shards))
    passages: list[np.ndarray] = []
    for sp in shards:
        if len(passages) >= max_passages:
            break
        mm = np.memmap(sp, dtype=np.uint16, mode="r")
        n_win = max(0, int(mm.shape[0]) // int(window_tokens))
        if n_win == 0:
            continue
        step = max(1, n_win // per_shard)
        taken = 0
        for w_idx in range(0, n_win, step):
            if taken >= per_shard or len(passages) >= max_passages:
                break
            p0 = w_idx * int(window_tokens)
            p1 = p0 + int(window_tokens)
            passages.append(np.asarray(mm[p0:p1], dtype=np.int64))
            taken += 1
    return passages


def main() -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Build NVMeDenseSemanticIndex + VariableSuffixMemory from original shards/public corpora."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--memory_dir", type=Path, required=True)
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--shards_dir", type=Path, default=None, help="Directory of uint16 *.bin shards")
    parser.add_argument("--text_jsonl", type=Path, default=None, help="Optional JSONL of original public text passages")
    parser.add_argument("--hf_dataset", type=str, default=None, help="Optional public HuggingFace dataset name")
    parser.add_argument("--hf_config", type=str, default=None)
    parser.add_argument("--hf_split", type=str, default="train")
    parser.add_argument("--max_passages", type=int, default=50000)
    parser.add_argument("--window_tokens", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_clusters", type=int, default=256)
    parser.add_argument("--suffix_min_n", type=int, default=3)
    parser.add_argument("--suffix_max_n", type=int, default=12)
    parser.add_argument("--nvfp4", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    mem_dir = Path(args.memory_dir)
    if not (mem_dir / "memory_meta.json").is_file():
        raise FileNotFoundError(f"Expected memory_meta.json inside {mem_dir}")

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cuda":
        set_turbo_mode(True)
    caps = PrecisionCapabilities.detect(device)
    eff_prec, _ctx_fn, prec_desc = build_precision_context(
        "auto",
        device=device,
        capabilities=caps,
        allow_fp8_fallback=True,
        strict=False,
    )
    print(f"[SemanticPack] device={device} precision={eff_prec} ({prec_desc})", flush=True)

    tok = load_tokenizer(args.tokenizer_path)
    engram_mem = HashEngramMemory.load(mem_dir)
    load_dtype = torch.bfloat16 if (device.type == "cuda" and caps.bf16_supported) else torch.float32
    try:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_junkie_v2_from_checkpoint(
        ckpt,
        device=(torch.device("cpu") if (args.nvfp4 and device.type == "cuda") else device),
        dtype=load_dtype,
        low_cpu_mem=True,
    )
    del ckpt
    gc.collect()
    if args.nvfp4 and device.type == "cuda":
        _pack_frozen_experts_nvfp4(model, device, max_trainable_plastic=0)
    model = model.to(device).eval()

    vocab_lim = int(getattr(model, "vocab_size", tok.get_vocab_size() if hasattr(tok, "get_vocab_size") else 32000))
    basis_dev = engram_mem.basis.detach().to(device=device, dtype=torch.float32)
    emb_w = model.token_embed.weight.detach()

    sem_index = NVMeDenseSemanticIndex(rank=int(engram_mem.rank), next_k=4)
    suffix_mem = VariableSuffixMemory(
        min_n=int(args.suffix_min_n),
        max_n=int(args.suffix_max_n),
        topk=4,
    )

    token_windows: list[np.ndarray] = []
    text_snippets: list[str] = []

    if args.shards_dir is not None and Path(args.shards_dir).exists():
        shard_wins = _iter_shard_passages(
            Path(args.shards_dir),
            max_passages=int(args.max_passages),
            window_tokens=int(args.window_tokens),
        )
        for win in shard_wins:
            token_windows.append(win)
            dec = tok.decode([int(x) for x in win[:48].tolist()]) if hasattr(tok, "decode") else ""
            text_snippets.append(str(dec)[:240])

    if args.text_jsonl is not None and Path(args.text_jsonl).is_file():
        rem = max(0, int(args.max_passages) - len(token_windows))
        for line in Path(args.text_jsonl).read_text(encoding="utf-8").splitlines():
            if rem <= 0:
                break
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            txt = str(obj.get("text", obj.get("passage", ""))).strip()
            if not txt:
                continue
            ids = list(tok.encode(txt).ids)
            if len(ids) < max(8, suffix_mem.min_n + 1):
                continue
            arr = np.asarray(ids[: int(args.window_tokens)], dtype=np.int64)
            token_windows.append(arr)
            text_snippets.append(txt[:240])
            rem -= 1

    if args.hf_dataset is not None:
        rem = max(0, int(args.max_passages) - len(token_windows))
        if rem > 0:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset(args.hf_dataset, args.hf_config, split=args.hf_split, streaming=True)
            for row in ds:
                if rem <= 0:
                    break
                txt = str(row.get("text") or row.get("passage") or row.get("question") or "").strip()
                if not txt:
                    continue
                ids = list(tok.encode(txt).ids)
                if len(ids) < max(8, suffix_mem.min_n + 1):
                    continue
                token_windows.append(np.asarray(ids[: int(args.window_tokens)], dtype=np.int64))
                text_snippets.append(txt[:240])
                rem -= 1

    bs = max(1, int(args.batch_size))
    canonical_map = getattr(engram_mem, "_canonical_map", None)
    with torch.no_grad():
        for i0 in range(0, len(token_windows), bs):
            batch_wins = token_windows[i0 : i0 + bs]
            batch_txts = text_snippets[i0 : i0 + bs]
            vecs_list: list[np.ndarray] = []
            nt_ids = np.full((len(batch_wins), 4), -1, dtype=np.int32)
            nt_probs = np.zeros((len(batch_wins), 4), dtype=np.float16)

            for bi, win in enumerate(batch_wins):
                suffix_mem.ingest_token_sequence(win, canonical_map=canonical_map)
                body = win[:-1] if len(win) > 1 else win
                next_t = int(win[-1]) % vocab_lim
                nt_ids[bi, 0] = next_t
                nt_probs[bi, 0] = np.float16(1.0)
                idx_t = torch.tensor(np.clip(body, 0, vocab_lim - 1), dtype=torch.long, device=emb_w.device)
                pooled = emb_w[idx_t].float().mean(dim=0)
                proj = torch.matmul(pooled, basis_dev).float().cpu().numpy()
                vecs_list.append(proj)

            if vecs_list:
                sem_index.add_batch(
                    np.stack(vecs_list, axis=0),
                    batch_txts,
                    next_tok_ids=nt_ids,
                    next_tok_probs=nt_probs,
                )

    sem_root = sem_index.finalize_and_save(
        mem_dir / "semantic_index",
        num_clusters=int(args.num_clusters),
        seed=int(args.seed),
    )
    suf_root = suffix_mem.save(mem_dir / "suffix_memory")
    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "semantic_index_dir": str(sem_root),
        "semantic_stats": sem_index.stats(),
        "suffix_memory_dir": str(suf_root),
        "suffix_stats": suffix_mem.stats(),
        "passages_processed": len(token_windows),
        "elapsed_s": elapsed,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    main()

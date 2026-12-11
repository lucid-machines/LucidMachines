"""Fit a frozen uint16-safe DynamicTokenizer merge table on local memmap shards."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lucid_machines.data import load_tokenizer
from lucid_machines.data.dynamic_tokenizer import DynamicTokenizer


def _discover_shards(bin_path: Path) -> list[Path]:
    target = Path(bin_path)
    if target.is_dir():
        shards = sorted(target.glob("shard_*.bin")) or sorted(target.glob("*.bin"))
    elif target.is_file():
        shards = [target]
    else:
        raise FileNotFoundError(f"--fineweb_bin path not found: {target}")
    if not shards:
        raise FileNotFoundError(f"No .bin shards found in {target}")
    return shards


def _sample_memmap_sequences(
    shards: list[Path],
    *,
    sample_tokens: int,
    chunk_len: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Sample training windows and disjoint holdout windows evenly across shards."""
    train_seqs: list[list[int]] = []
    val_seqs: list[list[int]] = []
    if int(sample_tokens) <= 0 or not shards:
        return train_seqs, val_seqs

    per_shard_budget = max(int(chunk_len), math.ceil(int(sample_tokens) / len(shards)))
    taken_total = 0
    for shard in shards:
        if taken_total >= int(sample_tokens):
            break
        mm = np.memmap(shard, dtype=np.uint16, mode="r")
        n_tok = int(mm.shape[0])
        if n_tok < 16:
            continue
        shard_budget = min(int(sample_tokens) - taken_total, per_shard_budget, n_tok)
        n_win = max(1, math.ceil(shard_budget / int(chunk_len)))
        stride = max(int(chunk_len), (n_tok - min(n_tok, int(chunk_len))) // max(1, n_win))
        pos = 0
        shard_taken = 0
        win_idx = 0
        while shard_taken < shard_budget and pos < n_tok:
            take = min(int(chunk_len), shard_budget - shard_taken, n_tok - pos)
            if take < 8:
                break
            seq = [int(t) for t in np.asarray(mm[pos : pos + take], dtype=np.int64).tolist()]
            if win_idx % 8 == 7:
                val_seqs.append(seq)
            else:
                train_seqs.append(seq)
            shard_taken += len(seq)
            taken_total += len(seq)
            pos += stride if n_win > 1 else take
            win_idx += 1

    if not val_seqs and train_seqs:
        val_seqs = train_seqs[-max(1, len(train_seqs) // 8) :]
    return train_seqs, val_seqs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build a frozen uint16 DynamicTokenizer merge table from local memmap shards")
    p.add_argument("--fineweb_bin", type=Path, required=True, help="Local .bin file or directory of shard_*.bin files")
    p.add_argument("--output", type=Path, required=True, help="Destination JSON path for frozen dynamic_vocab_rules")
    p.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    p.add_argument("--num_merges", type=int, default=2048, help="Number of BPE token merges to fit")
    p.add_argument("--sample_tokens", type=int, default=500_000, help="Total sample tokens across shards")
    p.add_argument("--chunk_len", type=int, default=1024, help="Token window size per sample")
    p.add_argument("--min_freq", type=int, default=16, help="Minimum pair frequency for learned merges")
    p.add_argument("--compress_shards_out", type=Path, default=None, help="Optional directory to write pre-compressed uint16 shards")
    return p


def main(argv: Optional[Sequence[str]] = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    tok = load_tokenizer(args.tokenizer_path)
    base_vocab = int(tok.get_vocab_size())

    shards = _discover_shards(args.fineweb_bin)
    train_seqs, val_seqs = _sample_memmap_sequences(
        shards,
        sample_tokens=int(args.sample_tokens),
        chunk_len=int(args.chunk_len),
    )

    dyn_tok = DynamicTokenizer(
        base_tokenizer=tok,
        dynamic_id_start=base_vocab,
        enable_compression=True,
    )
    curated_count = len(dyn_tok.merge_rules)
    learned = dyn_tok.fit_token_merges(
        train_seqs,
        num_merges=int(args.num_merges),
        min_freq=int(args.min_freq),
        max_vocab_id=65_534,
    )
    saved_path = dyn_tok.save_rules(args.output)

    # Verify lossless round-trip parity and measure frozen compression ratio on holdout windows
    raw_val_tokens = 0
    comp_val_tokens = 0
    max_id_seen = 0
    for seq in val_seqs:
        comp = dyn_tok.compress_tokens(seq, allow_new_merges=False)
        decomp = dyn_tok.decompress_tokens(comp)
        if decomp != seq:
            raise AssertionError("Frozen DynamicTokenizer round-trip verification failed")
        raw_val_tokens += len(seq)
        comp_val_tokens += len(comp)
        if comp:
            max_id_seen = max(max_id_seen, max(comp))

    shards_written = 0
    if args.compress_shards_out is not None:
        out_dir = Path(args.compress_shards_out)
        out_dir.mkdir(parents=True, exist_ok=True)
        for shard in shards:
            mm = np.memmap(shard, dtype=np.uint16, mode="r")
            arr_ids = [int(t) for t in np.asarray(mm, dtype=np.int64).tolist()]
            comp_ids = dyn_tok.compress_tokens(arr_ids, allow_new_merges=False)
            np.asarray(comp_ids, dtype=np.uint16).tofile(out_dir / shard.name)
            shards_written += 1

    summary = {
        "output": str(saved_path),
        "base_vocab_size": base_vocab,
        "extended_vocab_size": int(dyn_tok.vocab_size),
        "curated_merges": curated_count,
        "learned_merges": learned,
        "total_merge_rules": len(dyn_tok.merge_rules),
        "max_composite_id": int(dyn_tok.next_dynamic_id - 1),
        "max_id_seen_holdout": max_id_seen,
        "uint16_safe": int(dyn_tok.next_dynamic_id - 1) <= 65_534,
        "lossless_roundtrip_verified": True,
        "val_raw_tokens": raw_val_tokens,
        "val_compressed_tokens": comp_val_tokens,
        "frozen_compression_ratio": round(raw_val_tokens / max(1, comp_val_tokens), 3),
        "shards_sampled": len(shards),
        "compressed_shards_written": shards_written,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()

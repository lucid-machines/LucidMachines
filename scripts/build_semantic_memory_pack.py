#!/usr/bin/env python3
"""Build large-scale NVMeDenseSemanticIndex + VariableSuffixMemory from original local + public corpora."""

from __future__ import annotations

import argparse
import gc
import json
import os
import queue
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from heal_and_grpo_junkie_v2_1 import _pack_frozen_experts_nvfp4  # noqa: E402

from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.data.dataloader import AsyncDevicePrefetcher  # noqa: E402
from lucid_machines.inference import build_junkie_v2_from_checkpoint, safe_torch_load  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.model.engram_memory import HashEngramMemory  # noqa: E402
from lucid_machines.model.semantic_memory import (  # noqa: E402
    NVMeDenseSemanticIndex,
    VariableSuffixMemory,
)
from lucid_machines.runtime.capabilities import PrecisionCapabilities  # noqa: E402


def _load_dotenv_hf_token() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    if os.environ.get("HF_TOKEN"):
        return
    env_path = REPO_ROOT / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            val = v.strip().strip('"').strip("'")
            if val:
                os.environ["HF_TOKEN"] = val
                break


def _flush_shard_decode_batch(
    tok: Any,
    wins: np.ndarray | list[np.ndarray],
) -> Iterator[tuple[str, np.ndarray, str]]:
    n_w = int(wins.shape[0]) if isinstance(wins, np.ndarray) else len(wins)
    if n_w == 0:
        return
    id_lists = wins.tolist() if isinstance(wins, np.ndarray) else [w.tolist() for w in wins]
    if tok is not None and hasattr(tok, "decode_batch"):
        try:
            snips = tok.decode_batch(id_lists)
        except Exception:
            snips = [str(tok.decode(ids)) for ids in id_lists]
    elif tok is not None:
        snips = [str(tok.decode(ids)) for ids in id_lists]
    else:
        snips = [""] * n_w
    for idx, snip_raw in enumerate(snips):
        yield "local_shards", wins[idx], str(snip_raw or "").strip()[:240]


def _iter_shard_passages(
    shards_dir: Path,
    *,
    max_passages: int,
    window_tokens: int,
    tok: Any = None,
    decode_chunk: int = 2048,
) -> Iterator[tuple[str, np.ndarray, str]]:
    shards = sorted(shards_dir.rglob("*.bin"))
    if not shards or max_passages <= 0:
        return
    per_shard = max(1, (int(max_passages) + len(shards) - 1) // len(shards))
    yielded = 0
    for sp in shards:
        if yielded >= max_passages:
            break
        mm = np.memmap(sp, dtype=np.uint16, mode="r")
        n_win = max(0, int(mm.shape[0]) // int(window_tokens))
        if n_win == 0:
            continue
        shard_budget = min(n_win, per_shard, int(max_passages) - yielded)
        if n_win <= shard_budget:
            num_slabs = 1
            slab_wins_target = n_win
            stride_slots = n_win
        else:
            num_slabs = min(16, max(1, shard_budget // 256))
            slab_wins_target = (shard_budget + num_slabs - 1) // num_slabs
            stride_slots = max(slab_wins_target, n_win // num_slabs)

        taken = 0
        for s_idx in range(num_slabs):
            if taken >= shard_budget or yielded >= max_passages:
                break
            s_start = s_idx * stride_slots
            s_count = min(shard_budget - taken, slab_wins_target, max(0, n_win - s_start))
            if s_count <= 0:
                break
            t0_off = s_start * int(window_tokens)
            t1_off = (s_start + s_count) * int(window_tokens)
            slab = np.asarray(mm[t0_off:t1_off], dtype=np.int64).reshape(s_count, int(window_tokens))
            if tok is None:
                for idx in range(s_count):
                    yield "local_shards", slab[idx], ""
            else:
                for b0 in range(0, s_count, int(decode_chunk)):
                    blk = slab[b0 : b0 + int(decode_chunk)]
                    yield from _flush_shard_decode_batch(tok, blk)
            taken += s_count
            yielded += s_count


def _iter_shard_batches(
    shards_dir: Path,
    *,
    max_passages: int,
    window_tokens: int,
    batch_size: int,
    tok: Any = None,
) -> Iterator[tuple[str, np.ndarray, list[str] | None]]:
    """Yield contiguous 2D `[n_b, window_tokens]` uint16->int64 slabs in `batch_size` slices."""
    shards = sorted(shards_dir.rglob("*.bin"))
    if not shards or max_passages <= 0:
        return
    per_shard = max(1, (int(max_passages) + len(shards) - 1) // len(shards))
    yielded = 0
    bs = max(1, int(batch_size))
    for sp in shards:
        if yielded >= max_passages:
            break
        mm = np.memmap(sp, dtype=np.uint16, mode="r")
        n_win = max(0, int(mm.shape[0]) // int(window_tokens))
        if n_win == 0:
            continue
        shard_budget = min(n_win, per_shard, int(max_passages) - yielded)
        if n_win <= shard_budget:
            num_slabs = 1
            slab_wins_target = n_win
            stride_slots = n_win
        else:
            num_slabs = min(16, max(1, shard_budget // 256))
            slab_wins_target = (shard_budget + num_slabs - 1) // num_slabs
            stride_slots = max(slab_wins_target, n_win // num_slabs)

        taken = 0
        for s_idx in range(num_slabs):
            if taken >= shard_budget or yielded >= max_passages:
                break
            s_start = s_idx * stride_slots
            s_count = min(shard_budget - taken, slab_wins_target, max(0, n_win - s_start))
            if s_count <= 0:
                break
            t0_off = s_start * int(window_tokens)
            t1_off = (s_start + s_count) * int(window_tokens)
            slab = np.asarray(mm[t0_off:t1_off], dtype=np.int64).reshape(s_count, int(window_tokens))
            for b0 in range(0, s_count, bs):
                blk = slab[b0 : b0 + bs]
                if tok is None:
                    yield "local_shards", blk, None
                else:
                    snips = [snip for _, _, snip in _flush_shard_decode_batch(tok, blk)]
                    yield "local_shards", blk, snips
            taken += s_count
            yielded += s_count


def _encode_text_to_window(tok: Any, text: str, *, window_tokens: int, min_tokens: int) -> np.ndarray | None:
    txt = str(text or "").strip()
    if not txt:
        return None
    enc = tok.encode(txt)
    ids = list(enc.ids if hasattr(enc, "ids") else enc)
    if len(ids) < min_tokens:
        return None
    if len(ids) > window_tokens:
        ids = ids[:window_tokens]
    return np.asarray(ids, dtype=np.int64)


def _flush_hf_encode_batch(
    source_label: str,
    tok: Any,
    raw_buf: list[str],
    *,
    window_tokens: int,
    min_tokens: int,
    max_windows_per_doc: int = 16,
) -> Iterator[tuple[str, np.ndarray, str]]:
    if not raw_buf:
        return
    max_w = max(1, int(max_windows_per_doc))
    max_chars = max(512, max_w * int(window_tokens) * 6)
    trunc_buf = [t[:max_chars] for t in raw_buf]
    if hasattr(tok, "encode_batch"):
        try:
            encs = tok.encode_batch(trunc_buf)
        except Exception:
            encs = [tok.encode(t) for t in trunc_buf]
    else:
        encs = [tok.encode(t) for t in trunc_buf]
    max_tok_keep = max_w * int(window_tokens)
    for raw_txt, enc in zip(trunc_buf, encs):
        ids = list(enc.ids if hasattr(enc, "ids") else enc)
        n_ids = len(ids)
        if n_ids < min_tokens:
            continue
        limit_i = min(n_ids, max_tok_keep)
        txt_len = len(raw_txt)
        for w_i in range(0, limit_i, int(window_tokens)):
            chunk = ids[w_i : w_i + int(window_tokens)]
            if len(chunk) < min_tokens:
                continue
            if w_i == 0:
                snip = raw_txt[:240]
            else:
                c0 = min(max(0, txt_len - 1), int((w_i / max(1, n_ids)) * txt_len))
                snip = raw_txt[c0 : c0 + 240].strip() or raw_txt[:240]
            yield source_label, np.asarray(chunk, dtype=np.int64), snip


def _iter_hf_streaming(
    source_label: str,
    hf_name: str,
    hf_config: str | None,
    hf_split: str,
    *,
    limit: int,
    tok: Any,
    window_tokens: int,
    min_tokens: int,
    extractor: Any,
    encode_chunk: int = 128,
    max_windows_per_doc: int = 16,
    num_shards: int = 1,
    shard_index: int = 0,
) -> Iterator[tuple[str, np.ndarray, str]]:
    if limit <= 0:
        return
    try:
        from datasets import load_dataset  # type: ignore

        if hf_config is not None:
            ds = load_dataset(hf_name, hf_config, split=hf_split, streaming=True)
        else:
            ds = load_dataset(hf_name, split=hf_split, streaming=True)
        if int(num_shards) > 1 and hasattr(ds, "shard"):
            n_avail = int(getattr(ds, "n_shards", 1) or 1)
            eff_shards = min(int(num_shards), max(1, n_avail))
            if int(shard_index) >= eff_shards:
                return
            if eff_shards > 1:
                ds = ds.shard(num_shards=eff_shards, index=int(shard_index))
        taken = 0
        raw_buf: list[str] = []
        for row in ds:
            if taken >= limit:
                break
            raw_txt = str(extractor(row) or "").strip()
            if not raw_txt:
                continue
            raw_buf.append(raw_txt)
            if len(raw_buf) >= int(encode_chunk):
                for item in _flush_hf_encode_batch(
                    source_label,
                    tok,
                    raw_buf,
                    window_tokens=window_tokens,
                    min_tokens=min_tokens,
                    max_windows_per_doc=max_windows_per_doc,
                ):
                    yield item
                    taken += 1
                    if taken >= limit:
                        break
                raw_buf.clear()
        if taken < limit and raw_buf:
            for item in _flush_hf_encode_batch(
                source_label,
                tok,
                raw_buf,
                window_tokens=window_tokens,
                min_tokens=min_tokens,
                max_windows_per_doc=max_windows_per_doc,
            ):
                yield item
                taken += 1
                if taken >= limit:
                    break
            raw_buf.clear()
    except Exception as exc:
        print(f"[SemanticPack] WARN source {source_label} skipped ({exc})", flush=True)


def _split_quota(total: int, workers: int) -> list[int]:
    w = max(1, int(workers))
    q, rem = divmod(max(0, int(total)), w)
    return [q + (1 if i < rem else 0) for i in range(w)]


def _build_parallel_source_tasks(
    *,
    preset: str | None,
    shards_dir: Path | None,
    text_jsonl: Path | None,
    hf_dataset: str | None,
    hf_config: str | None,
    hf_split: str,
    tok: Any,
    target_passages: int,
    window_tokens: int,
    min_tokens: int,
    decode_shard_snippets: bool,
    batch_size: int,
    max_windows_per_doc: int,
    hf_shard_workers: int,
) -> list[Any]:
    """Return independent source-generator callables for concurrent multi-thread ingestion."""
    tasks: list[Any] = []
    w_hf = max(1, int(hf_shard_workers))

    def _add_shard_task(lim: int) -> None:
        if shards_dir is None or not Path(shards_dir).exists() or lim <= 0:
            return
        s_dir = Path(shards_dir)

        def _run() -> Iterator[Any]:
            for src_s, blk, snips in _iter_shard_batches(
                s_dir,
                max_passages=lim,
                window_tokens=window_tokens,
                batch_size=batch_size,
                tok=(tok if decode_shard_snippets else None),
            ):
                yield ("__batch__", src_s, blk, snips)

        tasks.append(_run)

    def _add_hf_sharded_tasks(
        source_label: str,
        hf_name: str,
        hf_cfg: str | None,
        total_lim: int,
        n_workers: int,
        extractor: Any,
    ) -> None:
        if total_lim <= 0:
            return
        eff_w = max(1, int(n_workers))
        quotas = _split_quota(total_lim, eff_w)
        for s_idx, q_s in enumerate(quotas):
            if q_s <= 0:
                continue

            def _run(
                _lim: int = q_s,
                _idx: int = s_idx,
                _n: int = eff_w,
            ) -> Iterator[Any]:
                yield from _iter_hf_streaming(
                    source_label,
                    hf_name,
                    hf_cfg,
                    "train",
                    limit=_lim,
                    tok=tok,
                    window_tokens=window_tokens,
                    min_tokens=min_tokens,
                    extractor=extractor,
                    max_windows_per_doc=max_windows_per_doc,
                    num_shards=_n,
                    shard_index=_idx,
                )

            tasks.append(_run)

    if preset == "full_original_stack":
        scale = float(max(1, int(target_passages))) / 500_000.0
        q_local = int(round(150_000 * scale)) if shards_dir is not None else 0
        q_wiki = int(round(150_000 * scale))
        q_edu = int(round(120_000 * scale))
        q_code = int(round(50_000 * scale))
        q_stem = max(0, int(target_passages) - q_local - q_wiki - q_edu - q_code)

        _add_shard_task(q_local)
        _add_hf_sharded_tasks(
            "wikimedia/wikipedia",
            "wikimedia/wikipedia",
            "20231101.en",
            q_wiki,
            min(w_hf, 4),
            lambda r: f"{r.get('title', '')}\n{r.get('text', '')}",
        )
        _add_hf_sharded_tasks(
            "HuggingFaceFW/fineweb-edu",
            "HuggingFaceFW/fineweb-edu",
            "sample-10BT",
            q_edu,
            min(max(1, w_hf // 2), 2),
            lambda r: r.get("text", ""),
        )

        def _code_task() -> Iterator[Any]:
            code_yielded = 0
            for item in _iter_hf_streaming(
                "code-search-net/code_search_net",
                "code-search-net/code_search_net",
                "python",
                "train",
                limit=q_code,
                tok=tok,
                window_tokens=window_tokens,
                min_tokens=min_tokens,
                extractor=lambda r: f"{r.get('func_documentation_string', '')}\n{r.get('func_code_string', '')}",
                max_windows_per_doc=max_windows_per_doc,
            ):
                yield item
                code_yielded += 1
            if code_yielded < q_code // 2:
                yield from _iter_hf_streaming(
                    "bigcode/the-stack-smol",
                    "bigcode/the-stack-smol",
                    "data/python",
                    "train",
                    limit=q_code - code_yielded,
                    tok=tok,
                    window_tokens=window_tokens,
                    min_tokens=min_tokens,
                    extractor=lambda r: r.get("content", ""),
                    max_windows_per_doc=max_windows_per_doc,
                )

        def _stem_task() -> Iterator[Any]:
            half_stem = q_stem // 2
            yield from _iter_hf_streaming(
                "allenai/sciq",
                "allenai/sciq",
                None,
                "train",
                limit=half_stem,
                tok=tok,
                window_tokens=window_tokens,
                min_tokens=min_tokens,
                extractor=lambda r: f"{r.get('support', '')}\nQuestion: {r.get('question', '')}\nAnswer: {r.get('correct_answer', '')}",
                max_windows_per_doc=max_windows_per_doc,
            )
            yield from _iter_hf_streaming(
                "openai/gsm8k",
                "openai/gsm8k",
                "main",
                "train",
                limit=q_stem - half_stem,
                tok=tok,
                window_tokens=window_tokens,
                min_tokens=min_tokens,
                extractor=lambda r: f"Question: {r.get('question', '')}\nSolution: {r.get('answer', '')}",
                max_windows_per_doc=max_windows_per_doc,
            )

        tasks.extend([_code_task, _stem_task])
        return tasks

    if preset == "mega_original_stack":
        tot = max(1, int(target_passages))
        q_local = int(round(0.36 * tot)) if shards_dir is not None else 0
        q_wiki = int(round(0.24 * tot))
        q_edu = int(round(0.16 * tot))
        q_math = int(round(0.08 * tot))
        q_code = int(round(0.08 * tot))
        q_qa = max(0, tot - q_local - q_wiki - q_edu - q_math - q_code)

        _add_shard_task(q_local)
        _add_hf_sharded_tasks(
            "wikimedia/wikipedia",
            "wikimedia/wikipedia",
            "20231101.en",
            q_wiki,
            min(w_hf, 4),
            lambda r: f"{r.get('title', '')}\n{r.get('text', '')}",
        )
        _add_hf_sharded_tasks(
            "HuggingFaceFW/fineweb-edu",
            "HuggingFaceFW/fineweb-edu",
            "sample-10BT",
            q_edu,
            min(max(1, w_hf // 2), 2),
            lambda r: r.get("text", ""),
        )

        def _math_task() -> Iterator[Any]:
            math_yielded = 0
            for item in _iter_hf_streaming(
                "open-web-math/open-web-math",
                "open-web-math/open-web-math",
                None,
                "train",
                limit=q_math,
                tok=tok,
                window_tokens=window_tokens,
                min_tokens=min_tokens,
                extractor=lambda r: r.get("text", ""),
                max_windows_per_doc=max_windows_per_doc,
            ):
                yield item
                math_yielded += 1
            if math_yielded < q_math // 2:
                yield from _iter_hf_streaming(
                    "HuggingFaceFW/fineweb-edu:extra",
                    "HuggingFaceFW/fineweb-edu",
                    "sample-10BT",
                    "train",
                    limit=q_math - math_yielded,
                    tok=tok,
                    window_tokens=window_tokens,
                    min_tokens=min_tokens,
                    extractor=lambda r: r.get("text", ""),
                    max_windows_per_doc=max_windows_per_doc,
                )

        def _code_mega_task() -> Iterator[Any]:
            code_yielded = 0
            for item in _iter_hf_streaming(
                "code-search-net/code_search_net",
                "code-search-net/code_search_net",
                "python",
                "train",
                limit=q_code,
                tok=tok,
                window_tokens=window_tokens,
                min_tokens=min_tokens,
                extractor=lambda r: f"{r.get('func_documentation_string', '')}\n{r.get('func_code_string', '')}",
                max_windows_per_doc=max_windows_per_doc,
            ):
                yield item
                code_yielded += 1
            if code_yielded < q_code // 2:
                yield from _iter_hf_streaming(
                    "bigcode/the-stack-smol",
                    "bigcode/the-stack-smol",
                    "data/python",
                    "train",
                    limit=q_code - code_yielded,
                    tok=tok,
                    window_tokens=window_tokens,
                    min_tokens=min_tokens,
                    extractor=lambda r: r.get("content", ""),
                    max_windows_per_doc=max_windows_per_doc,
                )

        def _qa_task() -> Iterator[Any]:
            q_part = max(1, q_qa // 10)
            for name, cfg, ext in [
                (
                    "allenai/sciq",
                    None,
                    lambda r: f"{r.get('support', '')}\nQuestion: {r.get('question', '')}\nAnswer: {r.get('correct_answer', '')}",
                ),
                (
                    "openai/gsm8k",
                    "main",
                    lambda r: f"Question: {r.get('question', '')}\nSolution: {r.get('answer', '')}",
                ),
                (
                    "allenai/ai2_arc",
                    "ARC-Easy",
                    lambda r: (
                        f"Question: {r.get('question', '')}\nAnswer: "
                        + next(
                            (t for t, l in zip((r.get("choices") or {}).get("text", []), (r.get("choices") or {}).get("label", [])) if l == r.get("answerKey")),
                            "",
                        )
                    ),
                ),
                (
                    "allenai/ai2_arc",
                    "ARC-Challenge",
                    lambda r: (
                        f"Question: {r.get('question', '')}\nAnswer: "
                        + next(
                            (t for t, l in zip((r.get("choices") or {}).get("text", []), (r.get("choices") or {}).get("label", [])) if l == r.get("answerKey")),
                            "",
                        )
                    ),
                ),
                (
                    "allenai/openbookqa",
                    "main",
                    lambda r: (
                        f"Question: {r.get('question_stem', '')}\nAnswer: "
                        + next(
                            (t for t, l in zip((r.get("choices") or {}).get("text", []), (r.get("choices") or {}).get("label", [])) if l == r.get("answerKey")),
                            "",
                        )
                    ),
                ),
                (
                    "tau/commonsense_qa",
                    None,
                    lambda r: (
                        f"Question: {r.get('question', '')}\nAnswer: "
                        + next(
                            (t for t, l in zip((r.get("choices") or {}).get("text", []), (r.get("choices") or {}).get("label", [])) if l == r.get("answerKey")),
                            "",
                        )
                    ),
                ),
                (
                    "google/boolq",
                    None,
                    lambda r: f"{r.get('passage', '')}\nQuestion: {r.get('question', '')}\nAnswer: {'Yes' if r.get('answer') else 'No'}",
                ),
                (
                    "mandarjoshi/trivia_qa",
                    "rc.nocontext",
                    lambda r: f"Question: {r.get('question', '')}\nAnswer: {(r.get('answer') or {}).get('value', '')}",
                ),
                (
                    "rajpurkar/squad_v2",
                    None,
                    lambda r: (
                        f"{r.get('context', '')}\nQuestion: {r.get('question', '')}\nAnswer: {((r.get('answers') or {}).get('text') or [''])[0]}"
                        if ((r.get("answers") or {}).get("text"))
                        else ""
                    ),
                ),
            ]:
                label = f"{name}:{cfg}" if (name == "allenai/ai2_arc" and cfg) else name
                yield from _iter_hf_streaming(
                    label,
                    name,
                    cfg,
                    "train",
                    limit=q_part,
                    tok=tok,
                    window_tokens=window_tokens,
                    min_tokens=min_tokens,
                    extractor=ext,
                    max_windows_per_doc=max_windows_per_doc,
                )

            tir_local = REPO_ROOT / "data" / "junkie_v5_tir" / "original_tir_sft_train.jsonl"
            if tir_local.is_file():
                tir_lim = max(1, q_qa - 9 * q_part)
                taken_tir = 0
                with tir_local.open(encoding="utf-8") as fp:
                    for line in fp:
                        if taken_tir >= tir_lim:
                            break
                        raw = line.strip()
                        if not raw:
                            continue
                        try:
                            obj = json.loads(raw)
                        except Exception:
                            continue
                        msgs = obj.get("messages") or []
                        txt = "\n".join(
                            f"{str(m.get('role', '')).capitalize()}: {str(m.get('content', '')).strip()}"
                            for m in msgs
                            if str(m.get("content", "")).strip()
                        )
                        win = _encode_text_to_window(tok, txt, window_tokens=window_tokens, min_tokens=min_tokens)
                        if win is not None:
                            yield "lucid_verified_tir", win, txt[:240]
                            taken_tir += 1

        tasks.extend([_math_task, _code_mega_task, _qa_task])
        return tasks

    _add_shard_task(target_passages)
    if text_jsonl is not None and Path(text_jsonl).is_file():
        t_path = Path(text_jsonl)

        def _jsonl_task() -> Iterator[Any]:
            with t_path.open(encoding="utf-8") as fp:
                for line in fp:
                    raw = line.strip()
                    if not raw:
                        continue
                    obj = json.loads(raw)
                    txt = str(obj.get("text", obj.get("passage", ""))).strip()
                    win = _encode_text_to_window(tok, txt, window_tokens=window_tokens, min_tokens=min_tokens)
                    if win is not None:
                        yield "text_jsonl", win, txt[:240]

        tasks.append(_jsonl_task)

    if hf_dataset is not None:
        quotas = _split_quota(target_passages, w_hf)
        for s_idx, q_s in enumerate(quotas):
            if q_s <= 0:
                continue

            def _single_hf(_lim: int = q_s, _idx: int = s_idx) -> Iterator[Any]:
                yield from _iter_hf_streaming(
                    hf_dataset,
                    hf_dataset,
                    hf_config,
                    hf_split,
                    limit=_lim,
                    tok=tok,
                    window_tokens=window_tokens,
                    min_tokens=min_tokens,
                    extractor=lambda r: r.get("text") or r.get("passage") or r.get("question") or "",
                    max_windows_per_doc=max_windows_per_doc,
                    num_shards=w_hf,
                    shard_index=_idx,
                )

            tasks.append(_single_hf)

    return tasks


def _iter_full_original_stack(
    *,
    shards_dir: Path | None,
    tok: Any,
    target_passages: int,
    window_tokens: int,
    min_tokens: int,
    decode_shard_snippets: bool = False,
    batch_size: int = 2048,
    max_windows_per_doc: int = 16,
    yield_shard_batches: bool = False,
) -> Iterator[Any]:
    """Stream strictly original public knowledge + local shards matching full 500K target proportions."""
    scale = float(max(1, int(target_passages))) / 500_000.0
    q_local = int(round(150_000 * scale)) if shards_dir is not None else 0
    q_wiki = int(round(150_000 * scale))
    q_edu = int(round(120_000 * scale))
    q_code = int(round(50_000 * scale))
    q_stem = max(0, int(target_passages) - q_local - q_wiki - q_edu - q_code)

    if shards_dir is not None and shards_dir.exists():
        if yield_shard_batches:
            for src_s, blk, snips in _iter_shard_batches(
                shards_dir,
                max_passages=q_local,
                window_tokens=window_tokens,
                batch_size=batch_size,
                tok=(tok if decode_shard_snippets else None),
            ):
                yield ("__batch__", src_s, blk, snips)
        else:
            yield from _iter_shard_passages(
                shards_dir,
                max_passages=q_local,
                window_tokens=window_tokens,
                tok=(tok if decode_shard_snippets else None),
            )

    yield from _iter_hf_streaming(
        "wikimedia/wikipedia",
        "wikimedia/wikipedia",
        "20231101.en",
        "train",
        limit=q_wiki,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: f"{r.get('title', '')}\n{r.get('text', '')}",
        max_windows_per_doc=max_windows_per_doc,
    )

    yield from _iter_hf_streaming(
        "HuggingFaceFW/fineweb-edu",
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        "train",
        limit=q_edu,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: r.get("text", ""),
        max_windows_per_doc=max_windows_per_doc,
    )

    code_yielded = 0
    for src_item in _iter_hf_streaming(
        "code-search-net/code_search_net",
        "code-search-net/code_search_net",
        "python",
        "train",
        limit=q_code,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: f"{r.get('func_documentation_string', '')}\n{r.get('func_code_string', '')}",
        max_windows_per_doc=max_windows_per_doc,
    ):
        yield src_item
        code_yielded += 1

    if code_yielded < q_code // 2:
        rem_code = q_code - code_yielded
        yield from _iter_hf_streaming(
            "bigcode/the-stack-smol",
            "bigcode/the-stack-smol",
            "data/python",
            "train",
            limit=rem_code,
            tok=tok,
            window_tokens=window_tokens,
            min_tokens=min_tokens,
            extractor=lambda r: r.get("content", ""),
            max_windows_per_doc=max_windows_per_doc,
        )

    half_stem = q_stem // 2
    yield from _iter_hf_streaming(
        "allenai/sciq",
        "allenai/sciq",
        None,
        "train",
        limit=half_stem,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: f"{r.get('support', '')}\nQuestion: {r.get('question', '')}\nAnswer: {r.get('correct_answer', '')}",
        max_windows_per_doc=max_windows_per_doc,
    )
    yield from _iter_hf_streaming(
        "openai/gsm8k",
        "openai/gsm8k",
        "main",
        "train",
        limit=q_stem - half_stem,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: f"Question: {r.get('question', '')}\nSolution: {r.get('answer', '')}",
        max_windows_per_doc=max_windows_per_doc,
    )


def _iter_mega_original_stack(
    *,
    shards_dir: Path | None,
    tok: Any,
    target_passages: int,
    window_tokens: int,
    min_tokens: int,
    decode_shard_snippets: bool = False,
    batch_size: int = 2048,
    max_windows_per_doc: int = 16,
    yield_shard_batches: bool = False,
) -> Iterator[Any]:
    """Stream 4M+ 100% original passages across local shards, Wiki, FineWeb-Edu, Math, Code, and Human QA."""
    tot = max(1, int(target_passages))
    q_local = int(round(0.36 * tot)) if shards_dir is not None else 0
    q_wiki = int(round(0.24 * tot))
    q_edu = int(round(0.16 * tot))
    q_math = int(round(0.08 * tot))
    q_code = int(round(0.08 * tot))
    q_qa = max(0, tot - q_local - q_wiki - q_edu - q_math - q_code)

    if shards_dir is not None and shards_dir.exists():
        if yield_shard_batches:
            for src_s, blk, snips in _iter_shard_batches(
                shards_dir,
                max_passages=q_local,
                window_tokens=window_tokens,
                batch_size=batch_size,
                tok=(tok if decode_shard_snippets else None),
            ):
                yield ("__batch__", src_s, blk, snips)
        else:
            yield from _iter_shard_passages(
                shards_dir,
                max_passages=q_local,
                window_tokens=window_tokens,
                tok=(tok if decode_shard_snippets else None),
            )

    yield from _iter_hf_streaming(
        "wikimedia/wikipedia",
        "wikimedia/wikipedia",
        "20231101.en",
        "train",
        limit=q_wiki,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: f"{r.get('title', '')}\n{r.get('text', '')}",
        max_windows_per_doc=max_windows_per_doc,
    )

    yield from _iter_hf_streaming(
        "HuggingFaceFW/fineweb-edu",
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        "train",
        limit=q_edu,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: r.get("text", ""),
        max_windows_per_doc=max_windows_per_doc,
    )

    math_yielded = 0
    for src_item in _iter_hf_streaming(
        "open-web-math/open-web-math",
        "open-web-math/open-web-math",
        None,
        "train",
        limit=q_math,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: r.get("text", ""),
        max_windows_per_doc=max_windows_per_doc,
    ):
        yield src_item
        math_yielded += 1

    if math_yielded < q_math // 2:
        rem_math = q_math - math_yielded
        yield from _iter_hf_streaming(
            "HuggingFaceFW/fineweb-edu:extra",
            "HuggingFaceFW/fineweb-edu",
            "sample-10BT",
            "train",
            limit=rem_math,
            tok=tok,
            window_tokens=window_tokens,
            min_tokens=min_tokens,
            extractor=lambda r: r.get("text", ""),
            max_windows_per_doc=max_windows_per_doc,
        )

    code_yielded = 0
    for src_item in _iter_hf_streaming(
        "code-search-net/code_search_net",
        "code-search-net/code_search_net",
        "python",
        "train",
        limit=q_code,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: f"{r.get('func_documentation_string', '')}\n{r.get('func_code_string', '')}",
        max_windows_per_doc=max_windows_per_doc,
    ):
        yield src_item
        code_yielded += 1

    if code_yielded < q_code // 2:
        rem_code = q_code - code_yielded
        yield from _iter_hf_streaming(
            "bigcode/the-stack-smol",
            "bigcode/the-stack-smol",
            "data/python",
            "train",
            limit=rem_code,
            tok=tok,
            window_tokens=window_tokens,
            min_tokens=min_tokens,
            extractor=lambda r: r.get("content", ""),
            max_windows_per_doc=max_windows_per_doc,
        )

    q_part = max(1, q_qa // 10)
    yield from _iter_hf_streaming(
        "allenai/sciq",
        "allenai/sciq",
        None,
        "train",
        limit=q_part,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: f"{r.get('support', '')}\nQuestion: {r.get('question', '')}\nAnswer: {r.get('correct_answer', '')}",
        max_windows_per_doc=max_windows_per_doc,
    )
    yield from _iter_hf_streaming(
        "openai/gsm8k",
        "openai/gsm8k",
        "main",
        "train",
        limit=q_part,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: f"Question: {r.get('question', '')}\nSolution: {r.get('answer', '')}",
        max_windows_per_doc=max_windows_per_doc,
    )
    yield from _iter_hf_streaming(
        "allenai/ai2_arc:ARC-Easy",
        "allenai/ai2_arc",
        "ARC-Easy",
        "train",
        limit=q_part,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: (
            f"Question: {r.get('question', '')}\nAnswer: "
            + next(
                (t for t, l in zip((r.get("choices") or {}).get("text", []), (r.get("choices") or {}).get("label", [])) if l == r.get("answerKey")),
                "",
            )
        ),
        max_windows_per_doc=max_windows_per_doc,
    )
    yield from _iter_hf_streaming(
        "allenai/ai2_arc:ARC-Challenge",
        "allenai/ai2_arc",
        "ARC-Challenge",
        "train",
        limit=q_part,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: (
            f"Question: {r.get('question', '')}\nAnswer: "
            + next(
                (t for t, l in zip((r.get("choices") or {}).get("text", []), (r.get("choices") or {}).get("label", [])) if l == r.get("answerKey")),
                "",
            )
        ),
        max_windows_per_doc=max_windows_per_doc,
    )
    yield from _iter_hf_streaming(
        "allenai/openbookqa",
        "allenai/openbookqa",
        "main",
        "train",
        limit=q_part,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: (
            f"Question: {r.get('question_stem', '')}\nAnswer: "
            + next(
                (t for t, l in zip((r.get("choices") or {}).get("text", []), (r.get("choices") or {}).get("label", [])) if l == r.get("answerKey")),
                "",
            )
        ),
        max_windows_per_doc=max_windows_per_doc,
    )
    yield from _iter_hf_streaming(
        "tau/commonsense_qa",
        "tau/commonsense_qa",
        None,
        "train",
        limit=q_part,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: (
            f"Question: {r.get('question', '')}\nAnswer: "
            + next(
                (t for t, l in zip((r.get("choices") or {}).get("text", []), (r.get("choices") or {}).get("label", [])) if l == r.get("answerKey")),
                "",
            )
        ),
        max_windows_per_doc=max_windows_per_doc,
    )
    yield from _iter_hf_streaming(
        "google/boolq",
        "google/boolq",
        None,
        "train",
        limit=q_part,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: f"{r.get('passage', '')}\nQuestion: {r.get('question', '')}\nAnswer: {'Yes' if r.get('answer') else 'No'}",
        max_windows_per_doc=max_windows_per_doc,
    )
    yield from _iter_hf_streaming(
        "mandarjoshi/trivia_qa",
        "mandarjoshi/trivia_qa",
        "rc.nocontext",
        "train",
        limit=q_part,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: f"Question: {r.get('question', '')}\nAnswer: {(r.get('answer') or {}).get('value', '')}",
        max_windows_per_doc=max_windows_per_doc,
    )
    yield from _iter_hf_streaming(
        "rajpurkar/squad_v2",
        "rajpurkar/squad_v2",
        None,
        "train",
        limit=q_part,
        tok=tok,
        window_tokens=window_tokens,
        min_tokens=min_tokens,
        extractor=lambda r: (
            f"{r.get('context', '')}\nQuestion: {r.get('question', '')}\nAnswer: {((r.get('answers') or {}).get('text') or [''])[0]}"
            if ((r.get("answers") or {}).get("text"))
            else ""
        ),
        max_windows_per_doc=max_windows_per_doc,
    )

    tir_local = REPO_ROOT / "data" / "junkie_v5_tir" / "original_tir_sft_train.jsonl"
    if tir_local.is_file():
        tir_lim = max(1, q_qa - 9 * q_part)
        taken_tir = 0
        with tir_local.open(encoding="utf-8") as fp:
            for line in fp:
                if taken_tir >= tir_lim:
                    break
                raw = line.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                msgs = obj.get("messages") or []
                txt = "\n".join(
                    f"{str(m.get('role', '')).capitalize()}: {str(m.get('content', '')).strip()}"
                    for m in msgs
                    if str(m.get("content", "")).strip()
                )
                win = _encode_text_to_window(tok, txt, window_tokens=window_tokens, min_tokens=min_tokens)
                if win is not None:
                    yield "lucid_verified_tir", win, txt[:240]
                    taken_tir += 1


def main() -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Build GPU-batched NVMeDenseSemanticIndex + VariableSuffixMemory from original corpora."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--memory_dir", type=Path, required=True)
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--preset", type=str, default=None, choices=(None, "full_original_stack", "mega_original_stack"))
    parser.add_argument("--shards_dir", type=Path, default=None, help="Directory of uint16 *.bin shards")
    parser.add_argument("--text_jsonl", type=Path, default=None, help="Optional JSONL of original public text passages")
    parser.add_argument("--hf_dataset", type=str, default=None, help="Optional single public HuggingFace dataset name")
    parser.add_argument("--hf_config", type=str, default=None)
    parser.add_argument("--hf_split", type=str, default="train")
    parser.add_argument("--target_passages", type=int, default=500000)
    parser.add_argument("--max_passages", type=int, default=0, help="Legacy alias overriding target_passages if > 0")
    parser.add_argument("--window_tokens", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_clusters", type=int, default=1024)
    parser.add_argument("--suffix_min_n", type=int, default=4)
    parser.add_argument("--suffix_max_n", type=int, default=10)
    parser.add_argument("--suffix_max_passages", type=int, default=25000)
    parser.add_argument("--max_windows_per_doc", type=int, default=16, help="Max non-overlapping token windows sliced per streamed document")
    parser.add_argument("--hf_shard_workers", type=int, default=4, help="Parallel HTTP Parquet shard workers for large HF streaming datasets")
    parser.add_argument("--decode_shard_snippets", action="store_true", help="Decode raw uint16 shard snippets into texts.jsonl (slower)")
    parser.add_argument("--nvfp4", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _load_dotenv_hf_token()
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
    target_total = int(args.max_passages) if int(args.max_passages) > 0 else int(args.target_passages)
    suffix_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
    print(
        f"[SemanticPack] device={device} SM={caps.compute_capability[0]}.{caps.compute_capability[1]} "
        f"bf16={caps.bf16_supported} fp4={caps.fp4_gemm} nvfp4={bool(args.nvfp4)} "
        f"preset={args.preset} target_passages={target_total:,} batch={args.batch_size} "
        f"hf_shard_workers={args.hf_shard_workers} max_windows_per_doc={args.max_windows_per_doc} "
        f"async_prefetcher={device.type == 'cuda'} multi_stream={suffix_stream is not None}",
        flush=True,
    )

    tok = load_tokenizer(args.tokenizer_path)
    engram_mem = HashEngramMemory.load(mem_dir)
    load_dtype = torch.bfloat16 if (device.type == "cuda" and caps.bf16_supported) else torch.float32
    ckpt = safe_torch_load(Path(args.checkpoint), mmap=True)
    sd = ckpt.get("model_state_dict") if isinstance(ckpt, dict) else None
    emb_src = None
    if isinstance(sd, dict):
        emb_src = sd.get("token_embed.weight")
        if emb_src is None:
            emb_src = sd.get("final_head.weight")
    if isinstance(emb_src, torch.Tensor):
        emb_w = emb_src.detach().to(device=device, dtype=load_dtype).clone()
        vocab_lim = int(emb_w.shape[0])
        del ckpt, sd, emb_src
        gc.collect()
        print(f"[SemanticPack] Fast-loaded token_embed {tuple(emb_w.shape)} directly in {time.perf_counter() - t0:.1f}s", flush=True)
    else:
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
        emb_w = model.token_embed.weight.detach()
    basis_dev = engram_mem.basis.detach().to(device=device, dtype=torch.float32)
    canonical_map = getattr(engram_mem, "_canonical_map", None)
    canonical_map_dev = (
        torch.from_numpy(np.asarray(canonical_map, dtype=np.int64)).to(device=emb_w.device)
        if canonical_map is not None and np.asarray(canonical_map).size > 0
        else None
    )

    sem_index = NVMeDenseSemanticIndex(rank=int(engram_mem.rank), next_k=4)
    suffix_mem = VariableSuffixMemory(
        min_n=int(args.suffix_min_n),
        max_n=int(args.suffix_max_n),
        topk=4,
    )

    win_tok = int(args.window_tokens)
    min_tok = max(8, int(args.suffix_min_n) + 1)
    bs = max(1, int(args.batch_size))
    max_w_doc = max(1, int(args.max_windows_per_doc))
    suffix_cap = max(0, int(args.suffix_max_passages))
    suffix_stride = max(1, target_total // max(1, suffix_cap)) if suffix_cap > 0 else 1

    tasks = _build_parallel_source_tasks(
        preset=args.preset,
        shards_dir=args.shards_dir,
        text_jsonl=args.text_jsonl,
        hf_dataset=args.hf_dataset,
        hf_config=args.hf_config,
        hf_split=args.hf_split,
        tok=tok,
        target_passages=target_total,
        window_tokens=win_tok,
        min_tokens=min_tok,
        decode_shard_snippets=bool(args.decode_shard_snippets),
        batch_size=bs,
        max_windows_per_doc=max_w_doc,
        hf_shard_workers=int(args.hf_shard_workers),
    )

    def _iter_parallel_raw_batches() -> Iterator[tuple[str | list[str], np.ndarray | list[np.ndarray], list[str] | None]]:
        if not tasks:
            return
        q: queue.Queue[Any] = queue.Queue(maxsize=max(8, len(tasks) * 2))
        stop_ev = threading.Event()
        state_lock = threading.Lock()
        state = {"active": len(tasks), "emitted": 0, "err": None}
        sentinel = object()

        def _put_safe(payload: Any) -> bool:
            while not stop_ev.is_set():
                try:
                    q.put(payload, timeout=0.25)
                    return True
                except queue.Full:
                    continue
            return False

        def _reserve(n_want: int) -> int:
            with state_lock:
                rem = max(0, target_total - int(state["emitted"]))
                take = min(int(n_want), rem)
                state["emitted"] = int(state["emitted"]) + take
                return take

        def _worker(task_fn: Any) -> None:
            p_wins: list[np.ndarray] = []
            p_txts: list[str] = []
            p_srcs: list[str] = []
            try:
                for item in task_fn():
                    if stop_ev.is_set():
                        break
                    if isinstance(item, tuple) and len(item) == 4 and item[0] == "__batch__":
                        if p_wins:
                            take = _reserve(len(p_wins))
                            if take <= 0:
                                break
                            if not _put_safe((p_srcs[:take], p_wins[:take], p_txts[:take])):
                                break
                            p_wins, p_txts, p_srcs = [], [], []
                        _, src_b, blk_2d, snips_b = item
                        take = _reserve(int(blk_2d.shape[0]))
                        if take <= 0:
                            break
                        if take < int(blk_2d.shape[0]):
                            blk_2d = blk_2d[:take]
                            if snips_b is not None:
                                snips_b = snips_b[:take]
                        if not _put_safe((str(src_b), blk_2d, snips_b)):
                            break
                        continue

                    src_name, win, snip = item
                    p_wins.append(win)
                    p_txts.append(snip)
                    p_srcs.append(src_name)
                    if len(p_wins) >= bs:
                        take = _reserve(len(p_wins))
                        if take <= 0:
                            break
                        if not _put_safe((p_srcs[:take], p_wins[:take], p_txts[:take])):
                            break
                        p_wins, p_txts, p_srcs = [], [], []
                if p_wins and not stop_ev.is_set():
                    take = _reserve(len(p_wins))
                    if take > 0:
                        _put_safe((p_srcs[:take], p_wins[:take], p_txts[:take]))
            except BaseException as exc:  # pragma: no cover - surfaced to main thread
                with state_lock:
                    if state["err"] is None:
                        state["err"] = exc
                stop_ev.set()
            finally:
                with state_lock:
                    state["active"] = int(state["active"]) - 1
                    is_last = int(state["active"]) == 0
                    err_out = state["err"]
                if is_last:
                    while True:
                        try:
                            q.put((sentinel, err_out), timeout=0.1)
                            break
                        except queue.Full:
                            if stop_ev.is_set():
                                try:
                                    q.get_nowait()
                                except queue.Empty:
                                    pass

        threads: list[threading.Thread] = []
        for idx, t_fn in enumerate(tasks):
            th = threading.Thread(target=_worker, args=(t_fn,), daemon=True, name=f"SemanticPackWorker-{idx}")
            th.start()
            threads.append(th)

        try:
            while True:
                pkt = q.get()
                if isinstance(pkt, tuple) and len(pkt) == 2 and pkt[0] is sentinel:
                    if pkt[1] is not None:
                        raise pkt[1]
                    break
                yield pkt
        finally:
            stop_ev.set()
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            for th in threads:
                th.join(timeout=1.5)

    def _pin_if_cuda(t: torch.Tensor) -> torch.Tensor:
        if emb_w.device.type == "cuda":
            try:
                return t.pin_memory()
            except RuntimeError:
                return t
        return t

    def _iter_host_tensor_batches() -> Iterator[tuple[Any, ...]]:
        host_passages = 0
        host_suffix = 0
        for b_srcs, b_wins, b_txts in _iter_parallel_raw_batches():
            is_2d = isinstance(b_wins, np.ndarray) and b_wins.ndim == 2
            n_b = int(b_wins.shape[0]) if is_2d else len(b_wins)
            if n_b == 0:
                continue

            if is_2d:
                w_mat = b_wins
                same_len = True
                first_len = int(w_mat.shape[1])
            else:
                first_len = int(b_wins[0].shape[0])
                same_len = all(int(w.shape[0]) == first_len for w in b_wins)
                w_mat = np.stack(b_wins, axis=0) if same_len else None

            rem_suf = max(0, suffix_cap - host_suffix)
            suf_idx = (
                [bi for bi in range(n_b) if (host_passages + bi) % suffix_stride == 0][:rem_suf]
                if rem_suf > 0
                else []
            )
            host_suffix += len(suf_idx)
            host_passages += n_b

            if same_len and w_mat is not None:
                nt_ids = np.full((n_b, 4), -1, dtype=np.int32)
                nt_ids[:, 0] = (w_mat[:, -1] % vocab_lim).astype(np.int32)
                nt_probs = np.zeros((n_b, 4), dtype=np.float16)
                nt_probs[:, 0] = np.float16(1.0)
                batch_toks = n_b * first_len
                w_host = _pin_if_cuda(torch.from_numpy(np.ascontiguousarray(w_mat, dtype=np.int64)))
                yield (True, n_b, b_srcs, b_txts, nt_ids, nt_probs, batch_toks, len(suf_idx), suf_idx, (w_host,))
            else:
                assert not is_2d
                pad_len = max(int(w.shape[0]) for w in b_wins)
                x_np = np.zeros((n_b, pad_len), dtype=np.int64)
                mask_np = np.zeros((n_b, pad_len), dtype=np.float32)
                nt_ids = np.full((n_b, 4), -1, dtype=np.int32)
                nt_probs = np.zeros((n_b, 4), dtype=np.float16)
                batch_toks = 0
                for bi, win in enumerate(b_wins):
                    L = int(win.shape[0])
                    body_len = max(1, L - 1)
                    x_np[bi, :body_len] = np.clip(win[:body_len], 0, vocab_lim - 1)
                    mask_np[bi, :body_len] = 1.0
                    nt_ids[bi, 0] = int(win[-1]) % vocab_lim
                    nt_probs[bi, 0] = np.float16(1.0)
                    batch_toks += L
                x_host = _pin_if_cuda(torch.from_numpy(x_np))
                m_host = _pin_if_cuda(torch.from_numpy(mask_np))
                if suf_idx:
                    max_suf_len = max(int(b_wins[bi].shape[0]) for bi in suf_idx)
                    w_suf = np.full((len(suf_idx), max_suf_len), -1, dtype=np.int64)
                    for row_i, bi in enumerate(suf_idx):
                        win_r = b_wins[bi]
                        w_suf[row_i, : int(win_r.shape[0])] = win_r
                    suf_host: torch.Tensor | None = _pin_if_cuda(torch.from_numpy(w_suf))
                else:
                    suf_host = None
                yield (
                    False,
                    n_b,
                    b_srcs,
                    b_txts,
                    nt_ids,
                    nt_probs,
                    batch_toks,
                    len(suf_idx),
                    suf_idx,
                    (x_host, m_host, suf_host),
                )

    source_counts: Counter[str] = Counter()
    total_passages = 0
    total_tokens = 0
    suffix_passages = 0

    def _consume_device_batch(pkt: tuple[Any, ...]) -> str:
        nonlocal total_passages, total_tokens, suffix_passages
        is_same, n_b, b_srcs, b_txts, nt_ids, nt_probs, batch_toks, n_suf, suf_idx, dev_tensors = pkt

        if isinstance(b_srcs, str):
            source_counts[b_srcs] += n_b
            last_src = b_srcs
        else:
            source_counts.update(b_srcs)
            last_src = b_srcs[-1]

        total_tokens += int(batch_toks)
        cur_stream = torch.cuda.current_stream(device=emb_w.device) if emb_w.device.type == "cuda" else None

        with torch.no_grad():
            if is_same:
                (w_t,) = dev_tensors
                body_len = max(1, int(w_t.size(1)) - 1)
                if n_suf > 0:
                    w_suf_slice = w_t[suf_idx]
                    if suffix_stream is not None and cur_stream is not None:
                        suffix_stream.wait_stream(cur_stream)
                        w_suf_slice.record_stream(suffix_stream)
                        with torch.cuda.stream(suffix_stream):
                            suffix_mem.ingest_token_batch(
                                w_suf_slice, canonical_map=canonical_map_dev, device=emb_w.device
                            )
                    else:
                        suffix_mem.ingest_token_batch(
                            w_suf_slice, canonical_map=canonical_map_dev, device=emb_w.device
                        )
                    suffix_passages += int(n_suf)
                x_t = w_t[:, :body_len].clamp(0, vocab_lim - 1)
                pooled_b = emb_w[x_t].mean(dim=1, dtype=torch.float32)
                proj_b = torch.matmul(pooled_b, basis_dev).float().cpu().numpy()
            else:
                x_t, m_raw_t, suf_t = dev_tensors
                if suf_t is not None and n_suf > 0:
                    if suffix_stream is not None and cur_stream is not None:
                        suffix_stream.wait_stream(cur_stream)
                        suf_t.record_stream(suffix_stream)
                        with torch.cuda.stream(suffix_stream):
                            suffix_mem.ingest_token_batch(
                                suf_t, canonical_map=canonical_map_dev, device=emb_w.device
                            )
                    else:
                        suffix_mem.ingest_token_batch(
                            suf_t, canonical_map=canonical_map_dev, device=emb_w.device
                        )
                    suffix_passages += int(n_suf)
                m_t = m_raw_t.unsqueeze(-1)
                emb_b = emb_w[x_t] * m_t.to(dtype=emb_w.dtype)
                pooled_b = emb_b.sum(dim=1, dtype=torch.float32) / m_t.sum(dim=1).clamp_min(1.0)
                proj_b = torch.matmul(pooled_b, basis_dev).float().cpu().numpy()

        sem_index.add_batch(proj_b, b_txts, next_tok_ids=nt_ids, next_tok_probs=nt_probs)
        total_passages += n_b
        return last_src

    t_stream0 = time.perf_counter()
    prev_log_t = t_stream0
    prev_log_tok = 0
    prev_log_bucket = 0
    prefetcher = AsyncDevicePrefetcher(_iter_host_tensor_batches(), device=emb_w.device, cycle=False)
    for pkt in prefetcher:
        last_src = _consume_device_batch(pkt)
        cur_bucket = total_passages // 25000
        if cur_bucket > prev_log_bucket:
            prev_log_bucket = cur_bucket
            now_t = time.perf_counter()
            dt_cum = max(1e-3, now_t - t_stream0)
            dt_win = max(1e-3, now_t - prev_log_t)
            inst_tps = (total_tokens - prev_log_tok) / dt_win / 1e3
            prev_log_t = now_t
            prev_log_tok = total_tokens
            print(
                f"[SemanticPack] passages={total_passages:,}/{target_total:,} "
                f"source={last_src} tok/s={inst_tps:.1f}K/s (avg={total_tokens / dt_cum / 1e3:.1f}K/s) "
                f"suffix_passages={suffix_passages:,}",
                flush=True,
            )
    if suffix_stream is not None:
        torch.cuda.current_stream(device=emb_w.device).wait_stream(suffix_stream)
    print(f"[SemanticPack] Clustering & saving {len(sem_index):,} vectors ({args.num_clusters} clusters)...", flush=True)
    sem_root = sem_index.finalize_and_save(
        mem_dir / "semantic_index",
        num_clusters=int(args.num_clusters),
        seed=int(args.seed),
    )

    # Enrich index_meta.json cleanly with per-source provenance stats
    src_counts_dict = dict(source_counts)
    meta_path = sem_root / "index_meta.json"
    if meta_path.is_file():
        meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_obj["source_counts"] = src_counts_dict
        meta_obj["preset"] = args.preset
        meta_path.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")

    suffix_mem.compile(device=device)
    suf_root = suffix_mem.save(mem_dir / "suffix_memory")
    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "semantic_index_dir": str(sem_root),
        "semantic_stats": sem_index.stats(),
        "suffix_memory_dir": str(suf_root),
        "suffix_stats": suffix_mem.stats(),
        "passages_processed": total_passages,
        "source_counts": src_counts_dict,
        "elapsed_s": elapsed,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    main()

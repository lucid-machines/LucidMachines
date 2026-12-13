#!/usr/bin/env python3
"""Build large-scale NVMeDenseSemanticIndex + VariableSuffixMemory from original local + public corpora."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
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
) -> Iterator[tuple[str, np.ndarray, str]]:
    if not raw_buf:
        return
    if hasattr(tok, "encode_batch"):
        try:
            encs = tok.encode_batch(raw_buf)
        except Exception:
            encs = [tok.encode(t) for t in raw_buf]
    else:
        encs = [tok.encode(t) for t in raw_buf]
    for raw_txt, enc in zip(raw_buf, encs):
        ids = list(enc.ids if hasattr(enc, "ids") else enc)
        if len(ids) < min_tokens:
            continue
        if len(ids) > window_tokens:
            ids = ids[:window_tokens]
        yield source_label, np.asarray(ids, dtype=np.int64), raw_txt[:240]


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
    encode_chunk: int = 2048,
) -> Iterator[tuple[str, np.ndarray, str]]:
    if limit <= 0:
        return
    try:
        from datasets import load_dataset  # type: ignore

        if hf_config is not None:
            ds = load_dataset(hf_name, hf_config, split=hf_split, streaming=True)
        else:
            ds = load_dataset(hf_name, split=hf_split, streaming=True)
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
            ):
                yield item
                taken += 1
                if taken >= limit:
                    break
            raw_buf.clear()
    except Exception as exc:
        print(f"[SemanticPack] WARN source {source_label} skipped ({exc})", flush=True)


def _iter_full_original_stack(
    *,
    shards_dir: Path | None,
    tok: Any,
    target_passages: int,
    window_tokens: int,
    min_tokens: int,
    decode_shard_snippets: bool = False,
) -> Iterator[tuple[str, np.ndarray, str]]:
    """Stream strictly original public knowledge + local shards matching full 500K target proportions."""
    scale = float(max(1, int(target_passages))) / 500_000.0
    q_local = int(round(150_000 * scale)) if shards_dir is not None else 0
    q_wiki = int(round(150_000 * scale))
    q_edu = int(round(120_000 * scale))
    q_code = int(round(50_000 * scale))
    q_stem = max(0, int(target_passages) - q_local - q_wiki - q_edu - q_code)

    if shards_dir is not None and shards_dir.exists():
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
    )


def _iter_mega_original_stack(
    *,
    shards_dir: Path | None,
    tok: Any,
    target_passages: int,
    window_tokens: int,
    min_tokens: int,
    decode_shard_snippets: bool = False,
) -> Iterator[tuple[str, np.ndarray, str]]:
    """Stream 4M+ 100% original passages across local shards, Wiki, FineWeb-Edu, Math, Code, and Human QA."""
    tot = max(1, int(target_passages))
    q_local = int(round(0.36 * tot)) if shards_dir is not None else 0
    q_wiki = int(round(0.24 * tot))
    q_edu = int(round(0.16 * tot))
    q_math = int(round(0.08 * tot))
    q_code = int(round(0.08 * tot))
    q_qa = max(0, tot - q_local - q_wiki - q_edu - q_math - q_code)

    if shards_dir is not None and shards_dir.exists():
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
    print(
        f"[SemanticPack] device={device} SM={caps.compute_capability[0]}.{caps.compute_capability[1]} "
        f"bf16={caps.bf16_supported} fp4={caps.fp4_gemm} nvfp4={bool(args.nvfp4)} "
        f"preset={args.preset} target_passages={target_total:,} batch={args.batch_size}",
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

    def _stream_sources() -> Iterator[tuple[str, np.ndarray, str]]:
        if args.preset == "full_original_stack":
            yield from _iter_full_original_stack(
                shards_dir=args.shards_dir,
                tok=tok,
                target_passages=target_total,
                window_tokens=win_tok,
                min_tokens=min_tok,
                decode_shard_snippets=bool(args.decode_shard_snippets),
            )
            return

        if args.preset == "mega_original_stack":
            yield from _iter_mega_original_stack(
                shards_dir=args.shards_dir,
                tok=tok,
                target_passages=target_total,
                window_tokens=win_tok,
                min_tokens=min_tok,
                decode_shard_snippets=bool(args.decode_shard_snippets),
            )
            return

        if args.shards_dir is not None and Path(args.shards_dir).exists():
            yield from _iter_shard_passages(
                Path(args.shards_dir),
                max_passages=target_total,
                window_tokens=win_tok,
                tok=(tok if args.decode_shard_snippets else None),
            )

        if args.text_jsonl is not None and Path(args.text_jsonl).is_file():
            with Path(args.text_jsonl).open(encoding="utf-8") as fp:
                for line in fp:
                    raw = line.strip()
                    if not raw:
                        continue
                    obj = json.loads(raw)
                    txt = str(obj.get("text", obj.get("passage", ""))).strip()
                    win = _encode_text_to_window(tok, txt, window_tokens=win_tok, min_tokens=min_tok)
                    if win is not None:
                        yield "text_jsonl", win, txt[:240]

        if args.hf_dataset is not None:
            yield from _iter_hf_streaming(
                args.hf_dataset,
                args.hf_dataset,
                args.hf_config,
                args.hf_split,
                limit=target_total,
                tok=tok,
                window_tokens=win_tok,
                min_tokens=min_tok,
                extractor=lambda r: r.get("text") or r.get("passage") or r.get("question") or "",
            )

    bs = max(1, int(args.batch_size))
    suffix_cap = max(0, int(args.suffix_max_passages))
    suffix_stride = max(1, target_total // max(1, suffix_cap)) if suffix_cap > 0 else 1

    batch_wins: list[np.ndarray] = []
    batch_txts: list[str] = []
    batch_srcs: list[str] = []
    source_counts: Counter[str] = Counter()
    total_passages = 0
    total_tokens = 0
    suffix_passages = 0

    def _flush_batch() -> None:
        nonlocal total_passages, total_tokens, suffix_passages
        if not batch_wins:
            return
        n_b = len(batch_wins)
        first_len = int(batch_wins[0].shape[0])
        same_len = all(int(w.shape[0]) == first_len for w in batch_wins)

        if same_len:
            w_mat = np.stack(batch_wins, axis=0)
            body_len = max(1, first_len - 1)
            nt_ids = np.full((n_b, 4), -1, dtype=np.int32)
            nt_ids[:, 0] = (w_mat[:, -1] % vocab_lim).astype(np.int32)
            nt_probs = np.zeros((n_b, 4), dtype=np.float16)
            nt_probs[:, 0] = np.float16(1.0)
            total_tokens += n_b * first_len
            source_counts.update(batch_srcs)

            with torch.no_grad():
                w_t = torch.from_numpy(w_mat).to(device=emb_w.device, dtype=torch.int64, non_blocking=True)
                x_t = w_t[:, :body_len].clamp(0, vocab_lim - 1)
                pooled_b = emb_w[x_t].mean(dim=1, dtype=torch.float32)
                proj_b = torch.matmul(pooled_b, basis_dev).float().cpu().numpy()

                rem_suf = max(0, suffix_cap - suffix_passages)
                if rem_suf > 0:
                    suf_idx = [bi for bi in range(n_b) if (total_passages + bi) % suffix_stride == 0][:rem_suf]
                    if suf_idx:
                        suffix_mem.ingest_token_batch(
                            w_t[suf_idx], canonical_map=canonical_map_dev, device=emb_w.device
                        )
                        suffix_passages += len(suf_idx)
        else:
            pad_len = max(int(w.shape[0]) for w in batch_wins)
            x_np = np.zeros((n_b, pad_len), dtype=np.int64)
            mask_np = np.zeros((n_b, pad_len), dtype=np.float32)
            nt_ids = np.full((n_b, 4), -1, dtype=np.int32)
            nt_probs = np.zeros((n_b, 4), dtype=np.float16)

            for bi, win in enumerate(batch_wins):
                L = int(win.shape[0])
                body_len = max(1, L - 1)
                x_np[bi, :body_len] = np.clip(win[:body_len], 0, vocab_lim - 1)
                mask_np[bi, :body_len] = 1.0
                nt_ids[bi, 0] = int(win[-1]) % vocab_lim
                nt_probs[bi, 0] = np.float16(1.0)
                total_tokens += L
                if suffix_passages < suffix_cap and ((total_passages + bi) % suffix_stride == 0):
                    suffix_mem.ingest_token_sequence(win, canonical_map=canonical_map_dev, device=emb_w.device)
                    suffix_passages += 1
            source_counts.update(batch_srcs)

            with torch.no_grad():
                x_t = torch.from_numpy(x_np).to(device=emb_w.device)
                m_t = torch.from_numpy(mask_np).to(device=emb_w.device).unsqueeze(-1)
                emb_b = emb_w[x_t].float() * m_t
                pooled_b = emb_b.sum(dim=1) / m_t.sum(dim=1).clamp_min(1.0)
                proj_b = torch.matmul(pooled_b, basis_dev).float().cpu().numpy()

        sem_index.add_batch(proj_b, batch_txts, next_tok_ids=nt_ids, next_tok_probs=nt_probs)
        total_passages += n_b
        batch_wins.clear()
        batch_txts.clear()
        batch_srcs.clear()

    t_stream0 = time.perf_counter()
    prev_log_t = t_stream0
    prev_log_tok = 0
    prev_log_bucket = 0
    for src_name, win, snip in _stream_sources():
        if total_passages + len(batch_wins) >= target_total:
            break
        batch_wins.append(win)
        batch_txts.append(snip)
        batch_srcs.append(src_name)
        if len(batch_wins) >= bs:
            _flush_batch()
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
                    f"source={src_name} tok/s={inst_tps:.1f}K/s (avg={total_tokens / dt_cum / 1e3:.1f}K/s) "
                    f"suffix_passages={suffix_passages:,}",
                    flush=True,
                )

    _flush_batch()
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

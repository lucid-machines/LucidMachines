#!/usr/bin/env python3
"""Benchmark decontamination utility for external RAG / semantic memory corpora.

Removes any document overlapping benchmark evaluation prompts/passages via standard
13-gram matching (GPT-3 / Llama-3 protocol) plus normalized substring containment for
short benchmark questions (<13 words), emitting an auditable JSON decontamination report.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for robust n-gram matching."""
    cleaned = _NON_ALNUM_RE.sub(" ", str(text).lower())
    return _WS_RE.sub(" ", cleaned).strip()


def extract_ngrams(text: str, n: int = 13) -> set[str]:
    """Return the set of normalized word n-grams of length ``n``."""
    words = normalize_text(text).split()
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def build_contamination_index(
    eval_texts: Iterable[str],
    *,
    ngram_n: int = 13,
    min_short_words: int = 6,
) -> tuple[set[str], set[str]]:
    """Build (ngram_set, short_normalized_set) from evaluation benchmark texts."""
    ngrams: set[str] = set()
    short_queries: set[str] = set()
    for raw in eval_texts:
        norm = normalize_text(raw)
        if not norm:
            continue
        words = norm.split()
        if len(words) >= ngram_n:
            ngrams.update(" ".join(words[i : i + ngram_n]) for i in range(len(words) - ngram_n + 1))
        elif len(words) >= min_short_words:
            short_queries.add(norm)
    return ngrams, short_queries


def is_contaminated(
    doc_text: str,
    ngram_index: set[str],
    short_queries: set[str],
    *,
    ngram_n: int = 13,
) -> bool:
    """Return True if ``doc_text`` overlaps any benchmark n-gram or short normalized query."""
    norm = normalize_text(doc_text)
    if not norm:
        return False
    if short_queries:
        for sq in short_queries:
            if sq in norm:
                return True
    if ngram_index:
        doc_ngrams = extract_ngrams(norm, n=ngram_n)
        if not doc_ngrams.isdisjoint(ngram_index):
            return True
    return False


def decontaminate_jsonl(
    input_jsonl: Path,
    output_jsonl: Path,
    eval_texts: Iterable[str],
    *,
    text_fields: tuple[str, ...] = ("text", "content", "passage", "document", "body"),
    ngram_n: int = 13,
) -> dict[str, Any]:
    """Filter contaminated JSONL rows and write a clean JSONL + return audit metrics."""
    ngram_idx, short_q = build_contamination_index(eval_texts, ngram_n=ngram_n)
    total = 0
    kept = 0
    removed = 0
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with input_jsonl.open("r", encoding="utf-8") as fin, output_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            total += 1
            row = json.loads(line)
            combined = " ".join(str(row[f]) for f in text_fields if f in row and row[f])
            if not combined:
                combined = json.dumps(row, ensure_ascii=False)
            if is_contaminated(combined, ngram_idx, short_q, ngram_n=ngram_n):
                removed += 1
                continue
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
    return {
        "input_jsonl": str(input_jsonl),
        "output_jsonl": str(output_jsonl),
        "ngram_n": int(ngram_n),
        "eval_ngrams_indexed": len(ngram_idx),
        "eval_short_queries_indexed": len(short_q),
        "total_docs": total,
        "kept_docs": kept,
        "removed_docs": removed,
        "removal_rate": round(float(removed) / float(max(1, total)), 6),
    }


def _load_eval_texts_from_jsonl(paths: list[Path]) -> list[str]:
    texts: list[str] = []
    for p in paths:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        for key in ("question", "prompt", "ctx", "goal", "sentence", "passage", "text"):
                            val = obj.get(key)
                            if isinstance(val, str) and val.strip():
                                texts.append(val)
                    elif isinstance(obj, str):
                        texts.append(obj)
                except Exception:
                    texts.append(line)
    return texts


def main() -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Decontaminate a RAG JSONL corpus against benchmark eval texts.")
    parser.add_argument("--input_jsonl", type=Path, required=True)
    parser.add_argument("--output_jsonl", type=Path, required=True)
    parser.add_argument("--eval_jsonl", type=Path, nargs="+", required=True)
    parser.add_argument("--ngram_n", type=int, default=13)
    parser.add_argument("--report_json", type=Path, default=None)
    args = parser.parse_args()

    eval_texts = _load_eval_texts_from_jsonl(list(args.eval_jsonl))
    report = decontaminate_jsonl(args.input_jsonl, args.output_jsonl, eval_texts, ngram_n=int(args.ngram_n))
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()

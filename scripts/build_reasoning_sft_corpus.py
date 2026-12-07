#!/usr/bin/env python3
"""Build a strictly train-split-only targeted math, science & reasoning SFT corpus.

Zero validation/test splits are touched so downstream evaluation in ``scripts/eval_downstream.py``
remains 100% leak-free.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any


def _load_dotenv_hf_token() -> None:
    """Populate HF_TOKEN from repo-root .env if unset and disable XET transfer stalls."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    if os.environ.get("HF_TOKEN"):
        return
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k_s = k.strip()
        if k_s in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") and not os.environ.get("HF_TOKEN"):
            val = v.strip().strip('"').strip("'")
            if val:
                os.environ["HF_TOKEN"] = val
                break


def _load_hf_train(path: str, name: str | None = None, *, split: str = "train"):
    if split not in ("train", "auxiliary_train"):
        raise ValueError(f"Refusing non-train split {split!r} for {path} to guarantee zero eval leakage.")
    from datasets import load_dataset

    if name is None:
        return load_dataset(path, split=split)
    return load_dataset(path, name, split=split)


def _format_winogrande(row: dict[str, Any]) -> tuple[str, str] | None:
    sent = str(row.get("sentence", ""))
    opt1 = str(row.get("option1", ""))
    opt2 = str(row.get("option2", ""))
    ans = str(row.get("answer", "")).strip()
    if ans not in ("1", "2"):
        return None
    gold = opt1 if ans == "1" else opt2
    if "_" in sent:
        prefix, suffix = sent.split("_", 1)
        prompt = prefix.rstrip()
        target = f" {gold.lstrip()}{suffix}"
    else:
        prompt = sent.strip()
        target = f" {gold.strip()}"
    return prompt, target


def _collect_source_rows(seed: int) -> tuple[list[dict[str, str]], dict[str, int]]:
    rng = random.Random(int(seed))
    rows: list[dict[str, str]] = []
    counts: dict[str, int] = {}

    def _add(source: str, split_name: str, items: list[tuple[str, str]], limit: int | None) -> None:
        if limit is not None and len(items) > limit:
            rng.shuffle(items)
            items = items[:limit]
        added = 0
        for p, t in items:
            p_s = str(p).rstrip()
            t_s = str(t)
            if p_s and t_s.strip():
                rows.append({"source": source, "split": split_name, "prompt": p_s, "target": t_s})
                added += 1
        counts[source] = added
        print(f"[SFT Build] {source} (split={split_name}): collected {added:,} rows", flush=True)

    # 1. GSM8K train (step-by-step CoT + #### final answer)
    try:
        ds = _load_hf_train("openai/gsm8k", "main", split="train")
        items = []
        for r in ds:
            q = str(r.get("question", "")).strip()
            a = str(r.get("answer", "")).strip()
            if q and a:
                # Normalize HF calculator annotations <<expr=val>> cleanly while preserving CoT steps
                a_clean = re.sub(r"<<[^>]+>>", "", a)
                items.append((f"Question: {q}\nLet's solve step by step.\nAnswer:", f" {a_clean}"))
        _add("openai/gsm8k", "train", items, 7500)
    except Exception as exc:
        print(f"[SFT Build] WARN openai/gsm8k skipped: {exc}", flush=True)

    # 2. MMLU auxiliary_train / train
    try:
        try:
            ds = _load_hf_train("cais/mmlu", "auxiliary_train", split="train")
            split_used = "train"
        except Exception:
            ds = _load_hf_train("cais/mmlu", "all", split="auxiliary_train")
            split_used = "auxiliary_train"
        items = []
        for r in ds:
            inner = r.get("train", r) if isinstance(r.get("train"), dict) else r
            q = str(inner.get("question", "")).strip()
            choices = [str(c) for c in (inner.get("choices") or [])]
            ans = inner.get("answer")
            if q and choices and isinstance(ans, int) and 0 <= ans < len(choices):
                items.append((f"Question: {q}\nAnswer:", f" {choices[ans].lstrip()}"))
            if len(items) >= 25000:
                break
        _add("cais/mmlu", split_used, items, 5000)
    except Exception as exc:
        print(f"[SFT Build] WARN cais/mmlu skipped: {exc}", flush=True)

    # 3. AI2 ARC-Easy & ARC-Challenge train
    for subset in ("ARC-Easy", "ARC-Challenge"):
        try:
            ds = _load_hf_train("allenai/ai2_arc", subset, split="train")
            items = []
            for r in ds:
                labels = list(r["choices"]["label"])
                texts = list(r["choices"]["text"])
                ak = r.get("answerKey")
                if ak in labels and len(texts) >= 2:
                    gold = str(texts[labels.index(ak)])
                    items.append((f"Question: {str(r['question']).strip()}\nAnswer:", f" {gold.lstrip()}"))
            _add(f"allenai/ai2_arc:{subset}", "train", items, None)
        except Exception as exc:
            print(f"[SFT Build] WARN {subset} skipped: {exc}", flush=True)

    # 4. BoolQ train
    try:
        ds = _load_hf_train("google/boolq", None, split="train")
        items = []
        for r in ds:
            ans_str = "Yes" if bool(r["answer"]) else "No"
            items.append((f"{str(r['passage']).strip()}\nQuestion: {str(r['question']).strip()}?\nAnswer:", f" {ans_str}"))
        _add("google/boolq", "train", items, 2500)
    except Exception as exc:
        print(f"[SFT Build] WARN google/boolq skipped: {exc}", flush=True)

    # 5. PIQA train
    try:
        try:
            ds = _load_hf_train("baber/piqa", None, split="train")
        except Exception:
            ds = _load_hf_train("ybisk/piqa", None, split="train")
        items = []
        for r in ds:
            lbl = int(r["label"])
            if lbl in (0, 1):
                gold = str(r["sol1"] if lbl == 0 else r["sol2"])
                items.append((f"Goal: {str(r['goal']).strip()}\nSolution:", f" {gold.lstrip()}"))
        _add("piqa", "train", items, 2500)
    except Exception as exc:
        print(f"[SFT Build] WARN piqa skipped: {exc}", flush=True)

    # 6. WinoGrande xl train
    try:
        ds = _load_hf_train("allenai/winogrande", "winogrande_xl", split="train")
        items = []
        for r in ds:
            fmt = _format_winogrande(r)
            if fmt is not None:
                items.append(fmt)
            if len(items) >= 12000:
                break
        _add("allenai/winogrande", "train", items, 2500)
    except Exception as exc:
        print(f"[SFT Build] WARN allenai/winogrande skipped: {exc}", flush=True)

    # 7. HellaSwag train
    try:
        ds = _load_hf_train("Rowan/hellaswag", None, split="train")
        items = []
        for r in ds:
            lbl_raw = str(r.get("label", ""))
            if not lbl_raw.isdigit():
                continue
            lbl = int(lbl_raw)
            endings = list(r.get("endings") or [])
            if 0 <= lbl < len(endings):
                items.append((str(r["ctx"]).rstrip(), f" {str(endings[lbl]).lstrip()}"))
            if len(items) >= 10000:
                break
        _add("Rowan/hellaswag", "train", items, 1500)
    except Exception as exc:
        print(f"[SFT Build] WARN Rowan/hellaswag skipped: {exc}", flush=True)

    return rows, counts


def main() -> None:
    _load_dotenv_hf_token()
    parser = argparse.ArgumentParser(description="Build train-split-only math & reasoning SFT corpus.")
    parser.add_argument("--out_dir", type=Path, default=Path("data/junkie_v2_sft"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_rows", type=int, default=5000)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_rows, source_counts = _collect_source_rows(seed=args.seed)

    deduped: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in raw_rows:
        key = (row["prompt"], row["target"])
        if key not in seen:
            seen.add(key)
            deduped.append(row)

    rng = random.Random(int(args.seed))
    rng.shuffle(deduped)
    if len(deduped) < int(args.min_rows):
        raise RuntimeError(
            f"Only collected {len(deduped)} train SFT rows (minimum={args.min_rows}); check HF datasets connectivity."
        )

    jsonl_path = out_dir / "reasoning_math_sft_train.jsonl"
    tmp_jsonl = jsonl_path.with_suffix(".jsonl.tmp")
    h = hashlib.sha256()
    with open(tmp_jsonl, "w", encoding="utf-8") as fp:
        for row in deduped:
            line = json.dumps(row, ensure_ascii=False) + "\n"
            fp.write(line)
            h.update(line.encode("utf-8"))
    tmp_jsonl.replace(jsonl_path)

    manifest = {
        "total_rows": len(deduped),
        "raw_rows": len(raw_rows),
        "seed": int(args.seed),
        "splits_used": ["train", "auxiliary_train"],
        "eval_leak_free": True,
        "source_counts": source_counts,
        "sha256": h.hexdigest(),
        "jsonl_path": jsonl_path.as_posix(),
    }
    manifest_path = out_dir / "sft_manifest.json"
    tmp_man = manifest_path.with_suffix(".json.tmp")
    tmp_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_man.replace(manifest_path)
    print(f"[SFT Build] Wrote {len(deduped):,} train-only rows -> {jsonl_path} (sha256={manifest['sha256'][:12]})", flush=True)


if __name__ == "__main__":
    main()

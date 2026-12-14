#!/usr/bin/env python3
"""Build cognitive copy, reading comprehension, abstention, and verified TIR SFT dataset."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lucid_machines.trainer.copy_reading_curriculum import generate_cognitive_copy_examples  # noqa: E402

_SQUAD_UNANSWERABLE = "I cannot answer that based on the provided context."
_GENERAL_CHAT_SOURCES = {
    "OpenAssistant/oasst1",
    "OpenAssistant/oasst2",
    "databricks/databricks-dolly-15k",
    "allenai/sciq",
    "lucid_programmatic_chat",
}


def _reservoir_load_chat_subsets(
    chat_jsonl: Path,
    *,
    max_squad: int,
    max_chat: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream existing chat SFT JSONL with deterministic reservoir sampling for SQuAD + general chat."""
    if not chat_jsonl.is_file():
        return [], []
    rng = random.Random(int(seed) + 17)
    squad_res: list[dict[str, Any]] = []
    chat_res: list[dict[str, Any]] = []
    squad_seen = 0
    chat_seen = 0

    with chat_jsonl.open("r", encoding="utf-8") as fp:
        for line in fp:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            msgs = obj.get("messages")
            if not (isinstance(msgs, list) and len(msgs) >= 2):
                continue
            src = str(obj.get("source") or "unknown").strip() or "unknown"
            if src == "rajpurkar/squad_v2" and max_squad > 0:
                last_asst = next(
                    (str(m.get("content", "")).strip() for m in reversed(msgs) if str(m.get("role", "")).lower() == "assistant"),
                    "",
                )
                eff_src = "rajpurkar/squad_v2_unanswerable" if last_asst == _SQUAD_UNANSWERABLE else "rajpurkar/squad_v2"
                row = {"source": eff_src, "messages": msgs}
                squad_seen += 1
                if len(squad_res) < max_squad:
                    squad_res.append(row)
                else:
                    j = rng.randrange(squad_seen)
                    if j < max_squad:
                        squad_res[j] = row
            elif src in _GENERAL_CHAT_SOURCES and max_chat > 0:
                row = {"source": src, "messages": msgs}
                chat_seen += 1
                if len(chat_res) < max_chat:
                    chat_res.append(row)
                else:
                    j = rng.randrange(chat_seen)
                    if j < max_chat:
                        chat_res[j] = row
    return squad_res, chat_res


def _reservoir_load_tir(tir_jsonl: Path, *, max_tir: int, seed: int) -> list[dict[str, Any]]:
    if max_tir <= 0 or not tir_jsonl.is_file():
        return []
    rng = random.Random(int(seed) + 31)
    res: list[dict[str, Any]] = []
    seen = 0
    with tir_jsonl.open("r", encoding="utf-8") as fp:
        for line in fp:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            msgs = obj.get("messages")
            if not (isinstance(msgs, list) and len(msgs) >= 2):
                continue
            src = str(obj.get("source") or "lucid_math_tir").strip() or "lucid_math_tir"
            row = {"source": src, "messages": msgs}
            seen += 1
            if len(res) < max_tir:
                res.append(row)
            else:
                j = rng.randrange(seen)
                if j < max_tir:
                    res[j] = row
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Cognitive Copy + Reading + TIR training JSONL (100% original).")
    parser.add_argument(
        "--output_jsonl",
        type=Path,
        default=Path("data/junkie_v5_cognitive/cognitive_copy_reading_train.jsonl"),
    )
    parser.add_argument("--chat_jsonl", type=Path, default=Path("data/junkie_v4_chat/human_chat_sft_train.jsonl"))
    parser.add_argument("--tir_jsonl", type=Path, default=Path("data/junkie_v5_tir/original_tir_sft_train.jsonl"))
    parser.add_argument("--num_programmatic", type=int, default=60_000)
    parser.add_argument("--num_workers", type=int, default=0, help="Worker processes (0 = use all CPU cores/threads)")
    parser.add_argument("--max_squad", type=int, default=12_000)
    parser.add_argument("--max_chat", type=int, default=6_000)
    parser.add_argument("--max_tir", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prog_rows = generate_cognitive_copy_examples(
        int(args.num_programmatic),
        seed=int(args.seed),
        num_workers=int(args.num_workers),
    )
    squad_rows, chat_rows = _reservoir_load_chat_subsets(
        Path(args.chat_jsonl),
        max_squad=int(args.max_squad),
        max_chat=int(args.max_chat),
        seed=int(args.seed),
    )
    tir_rows = _reservoir_load_tir(Path(args.tir_jsonl), max_tir=int(args.max_tir), seed=int(args.seed))

    all_rows = prog_rows + squad_rows + chat_rows + tir_rows
    rng = random.Random(int(args.seed) + 99)
    rng.shuffle(all_rows)

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fp:
        for row in all_rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_path, out_path)

    counts = Counter(str(r.get("source", "unknown")) for r in all_rows)
    print(f"[CognitiveDataset] wrote {len(all_rows):,} rows -> {out_path}", flush=True)
    print(f"[CognitiveDataset] source_counts={json.dumps(dict(sorted(counts.items())))}", flush=True)


if __name__ == "__main__":
    main()

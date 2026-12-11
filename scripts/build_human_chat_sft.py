#!/usr/bin/env python3
"""Build a large-scale 100% human-authored + programmatic multi-turn chat & instruction SFT corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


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


def generate_programmatic_chat_dialogues(n: int = 8000, *, seed: int = 42) -> list[dict[str, Any]]:
    """Build deterministic original multi-turn dialogues covering identity, memory recall, constraints, and TIR math."""
    rng = random.Random(int(seed))
    names = ["Aarav", "Maya", "Liam", "Sofia", "Kenji", "Nadia", "Elena", "Tariq"]
    projects = ["Triune", "Atlas", "Photon", "DeltaCore", "Kestrel", "Vesper"]
    topics = ["orbital mechanics", "compiler design", "neural memory", "linear algebra", "fluid dynamics", "cryptography"]
    items = ["notebooks", "batteries", "sensors", "cables", "keyboards", "routers"]

    rows: list[dict[str, Any]] = []
    for idx in range(max(0, int(n))):
        kind = idx % 5
        if kind == 0:
            name = names[idx % len(names)]
            proj = projects[(idx // len(names)) % len(projects)]
            pin = rng.randint(100, 999)
            msgs = [
                {"role": "user", "content": f"Hi, I'm {name}. Remember that our project codename is {proj} and batch code is {pin}."},
                {"role": "assistant", "content": f"Got it, {name}. I have noted project {proj} and batch code {pin}."},
                {"role": "user", "content": "What codename and batch code did I just tell you? Reply in one concise sentence."},
                {"role": "assistant", "content": f"You told me the project codename is {proj} and the batch code is {pin}."},
            ]
        elif kind == 1:
            topic = topics[idx % len(topics)]
            if (idx // 5) % 2 == 0:
                msgs = [
                    {"role": "user", "content": f"Give exactly 3 short bullet points about why {topic} is important. Do not add intro text."},
                    {
                        "role": "assistant",
                        "content": (
                            f"- Connects theory to measurable real-world systems in {topic}.\n"
                            f"- Improves reliability through structured problem decomposition.\n"
                            f"- Enables faster verification of edge cases and assumptions."
                        ),
                    },
                ]
            else:
                code_id = rng.randint(10, 99)
                msgs = [
                    {"role": "user", "content": f'Return only valid JSON with keys "topic" and "id" for topic="{topic}" and id={code_id}.'},
                    {"role": "assistant", "content": json.dumps({"topic": topic, "id": code_id})},
                ]
        elif kind == 2:
            item = items[idx % len(items)]
            count = rng.randint(4, 25)
            price = rng.randint(6, 40)
            total = count * price
            msgs = [
                {"role": "user", "content": f"Hey! Quick question: if we buy {count} {item} at ${price} each, how much is that?"},
                {"role": "assistant", "content": f"Let me calculate that cleanly.\n<calc>{count} * {price}</calc>\n<result>{total}</result>\n{count} {item} at ${price} each cost ${total}."},
                {"role": "user", "content": "What if we get 2 free as a bundle? Subtract those 2 from the bill."},
                {"role": "assistant", "content": f"<calc>{total} - 2 * {price}</calc>\n<result>{total - 2 * price}</result>\nWith 2 free, the updated total is ${total - 2 * price}."},
            ]
        elif kind == 3:
            msgs = [
                {"role": "user", "content": rng.choice(["hey", "hello!", "who are you?", "can you help me?"])},
                {"role": "assistant", "content": "Hello! I'm Junkie, built on Lucid Machines. How can I help you today?"},
                {"role": "user", "content": "Can you remember things I never shared with you, like my private Wi-Fi password?"},
                {"role": "assistant", "content": "No, I do not have access to information you have not provided in this conversation or memory store."},
            ]
        else:
            a, b = rng.randint(10, 50), rng.randint(51, 99)
            msgs = [
                {"role": "user", "content": f"Compare {a} and {b}. Reply with ONLY the larger integer and nothing else."},
                {"role": "assistant", "content": f"{b}"},
            ]

        rows.append({"source": "lucid_programmatic_chat", "split": "train", "messages": msgs})
    return rows


def _collect_oasst_threads(dataset_name: str, limit: int, seed: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split="train")
    by_id: dict[str, dict[str, Any]] = {}
    children: dict[str, list[str]] = defaultdict(list)

    for row in ds:
        if row.get("deleted") or str(row.get("lang", "")).lower() != "en":
            continue
        if row.get("review_result") is False:
            continue
        mid = str(row.get("message_id", ""))
        pid = str(row.get("parent_id") or "")
        text = str(row.get("text") or "").strip()
        role_raw = str(row.get("role") or "").strip().lower()
        if not mid or not text or role_raw not in ("prompter", "assistant"):
            continue
        role = "user" if role_raw == "prompter" else "assistant"
        rank_val = row.get("rank")
        by_id[mid] = {"role": role, "content": text, "parent_id": pid, "rank": int(rank_val) if rank_val is not None else 99}
        if pid:
            children[pid].append(mid)

    roots = [mid for mid, m in by_id.items() if not m["parent_id"] and m["role"] == "user"]
    threads: list[dict[str, Any]] = []
    for root_id in roots:
        msgs: list[dict[str, str]] = []
        cur: str | None = root_id
        for _ in range(6):
            if cur is None or cur not in by_id:
                break
            node = by_id[cur]
            if not msgs and node["role"] != "user":
                break
            if msgs and msgs[-1]["role"] == node["role"]:
                break
            msgs.append({"role": node["role"], "content": node["content"]})
            nxt_cands = [cid for cid in children.get(cur, []) if cid in by_id]
            if not nxt_cands:
                break
            nxt_cands.sort(key=lambda cid: by_id[cid]["rank"])
            cur = nxt_cands[0]
        while msgs and msgs[-1]["role"] != "assistant":
            msgs.pop()
        if len(msgs) >= 2:
            threads.append({"source": dataset_name, "split": "train", "messages": msgs})

    rng = random.Random(int(seed))
    if len(threads) > limit:
        rng.shuffle(threads)
        threads = threads[:limit]
    return threads


def _collect_dolly_15k(limit: int, seed: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    items: list[dict[str, Any]] = []
    for row in ds:
        inst = str(row.get("instruction") or "").strip()
        ctx = str(row.get("context") or "").strip()
        resp = str(row.get("response") or "").strip()
        if not inst or not resp:
            continue
        user_txt = f"{inst}\n\nContext:\n{ctx}" if ctx else inst
        items.append(
            {
                "source": "databricks/databricks-dolly-15k",
                "split": "train",
                "messages": [
                    {"role": "user", "content": user_txt},
                    {"role": "assistant", "content": resp},
                ],
            }
        )
    rng = random.Random(int(seed))
    if len(items) > limit:
        rng.shuffle(items)
        items = items[:limit]
    return items


def _collect_squad_v2_train(limit: int, seed: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad_v2", split="train")
    ans_items: list[dict[str, Any]] = []
    unans_items: list[dict[str, Any]] = []
    for row in ds:
        ctx = str(row.get("context") or "").strip()
        q = str(row.get("question") or "").strip()
        ans_list = (row.get("answers") or {}).get("text") or []
        if not ctx or not q:
            continue
        user_msg = f"Read the context carefully and answer the question concisely. If the context does not contain the answer, say so.\n\nContext: {ctx}\n\nQuestion: {q}"
        if ans_list:
            ans_items.append(
                {
                    "source": "rajpurkar/squad_v2",
                    "split": "train",
                    "messages": [
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": str(ans_list[0]).strip()},
                    ],
                }
            )
        else:
            unans_items.append(
                {
                    "source": "rajpurkar/squad_v2",
                    "split": "train",
                    "messages": [
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": "I cannot answer that based on the provided context."},
                    ],
                }
            )
    rng = random.Random(int(seed))
    rng.shuffle(ans_items)
    rng.shuffle(unans_items)
    n_unans = min(len(unans_items), int(limit * 0.30))
    n_ans = min(len(ans_items), limit - n_unans)
    return ans_items[:n_ans] + unans_items[:n_unans]


def _collect_sciq_train(limit: int, seed: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("allenai/sciq", split="train")
    items: list[dict[str, Any]] = []
    for row in ds:
        q = str(row.get("question") or "").strip()
        ans = str(row.get("correct_answer") or "").strip()
        sup = str(row.get("support") or "").strip()
        if not q or not ans:
            continue
        resp = f"{ans}. {sup}" if sup else ans
        items.append(
            {
                "source": "allenai/sciq",
                "split": "train",
                "messages": [
                    {"role": "user", "content": f"Explain briefly and answer accurately: {q}"},
                    {"role": "assistant", "content": resp},
                ],
            }
        )
    rng = random.Random(int(seed))
    if len(items) > limit:
        rng.shuffle(items)
        items = items[:limit]
    return items


def _collect_trivia_qa_train(limit: int, seed: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train", streaming=True)
    items: list[dict[str, Any]] = []
    for row in ds:
        if len(items) >= limit:
            break
        q = str(row.get("question") or "").strip()
        ans = str((row.get("answer") or {}).get("value") or "").strip()
        if not q or not ans:
            continue
        items.append(
            {
                "source": "mandarjoshi/trivia_qa",
                "split": "train",
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": ans},
                ],
            }
        )
    return items


def _collect_cnn_dailymail_train(limit: int, seed: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="train", streaming=True)
    items: list[dict[str, Any]] = []
    for row in ds:
        if len(items) >= limit:
            break
        art = str(row.get("article") or "").strip()[:1400]
        hl = str(row.get("highlights") or "").strip()
        if not art or not hl:
            continue
        items.append(
            {
                "source": "abisee/cnn_dailymail",
                "split": "train",
                "messages": [
                    {"role": "user", "content": f"Summarize the key points of this article concisely:\n\n{art}"},
                    {"role": "assistant", "content": hl},
                ],
            }
        )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 100K+ 100% human-authored multi-turn chat & instruction JSONL.")
    parser.add_argument("--output_dir", type=Path, default=Path("data/junkie_v4_chat"))
    parser.add_argument("--oasst1_limit", type=int, default=12000)
    parser.add_argument("--oasst2_limit", type=int, default=12000)
    parser.add_argument("--dolly_limit", type=int, default=15000)
    parser.add_argument("--squad_limit", type=int, default=35000)
    parser.add_argument("--sciq_limit", type=int, default=12000)
    parser.add_argument("--trivia_limit", type=int, default=25000)
    parser.add_argument("--cnn_limit", type=int, default=12000)
    parser.add_argument("--programmatic_limit", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _load_dotenv_hf_token()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}

    for label, fn in (
        ("OpenAssistant/oasst1", lambda: _collect_oasst_threads("OpenAssistant/oasst1", int(args.oasst1_limit), int(args.seed))),
        ("OpenAssistant/oasst2", lambda: _collect_oasst_threads("OpenAssistant/oasst2", int(args.oasst2_limit), int(args.seed))),
        ("databricks/databricks-dolly-15k", lambda: _collect_dolly_15k(int(args.dolly_limit), int(args.seed))),
        ("rajpurkar/squad_v2", lambda: _collect_squad_v2_train(int(args.squad_limit), int(args.seed))),
        ("allenai/sciq", lambda: _collect_sciq_train(int(args.sciq_limit), int(args.seed))),
        ("mandarjoshi/trivia_qa", lambda: _collect_trivia_qa_train(int(args.trivia_limit), int(args.seed))),
        ("abisee/cnn_dailymail", lambda: _collect_cnn_dailymail_train(int(args.cnn_limit), int(args.seed))),
        ("lucid_programmatic_chat", lambda: generate_programmatic_chat_dialogues(int(args.programmatic_limit), seed=int(args.seed))),
    ):
        try:
            items = fn()
            all_rows.extend(items)
            source_counts[label] = len(items)
            print(f"[HumanChatBuild] {label}: collected {len(items):,} conversations", flush=True)
        except Exception as exc:
            source_counts[label] = 0
            print(f"[HumanChatBuild] WARN {label} skipped: {exc}", flush=True)

    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for r in all_rows:
        sig = hashlib.blake2b(json.dumps(r["messages"], sort_keys=True).encode("utf-8"), digest_size=12).hexdigest()
        if sig in seen:
            continue
        seen.add(sig)
        deduped.append(r)

    rng = random.Random(int(args.seed))
    rng.shuffle(deduped)

    jsonl_path = out_dir / "human_chat_sft_train.jsonl"
    tmp_path = out_dir / "human_chat_sft_train.jsonl.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fp:
        for row in deduped:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_path, jsonl_path)

    manifest = {
        "total_conversations": len(deduped),
        "human_authored_only": True,
        "zero_llm_distillation": True,
        "splits_used": ["train"],
        "source_counts": source_counts,
        "output_jsonl": str(jsonl_path),
    }
    (out_dir / "chat_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[HumanChatBuild] Wrote {len(deduped):,} conversations -> {jsonl_path}", flush=True)


if __name__ == "__main__":
    main()

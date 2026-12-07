"""Canonical chat template, assistant-only loss masking, and stop trimming for Junkie v4."""

from __future__ import annotations

from typing import Any, Optional, Sequence

SYSTEM_TAG = "<|system|>"
USER_TAG = "<|user|>"
ASSISTANT_TAG = "<|assistant|>"
END_TAG = "<|end|>"

DEFAULT_SYSTEM_PROMPT = (
    "You are Junkie, a helpful, honest, and concise AI assistant built on Lucid Machines."
)
STOP_SEQUENCES: tuple[str, ...] = (END_TAG, USER_TAG, SYSTEM_TAG)


def _encode_ids(tokenizer: Any, text: str) -> list[int]:
    enc = tokenizer.encode(text)
    return [int(x) for x in (enc.ids if hasattr(enc, "ids") else enc)]


def format_conversation(
    messages: Sequence[dict[str, str]],
    *,
    system_prompt: Optional[str] = DEFAULT_SYSTEM_PROMPT,
    add_generation_prompt: bool = False,
) -> str:
    """Render a multi-turn conversation using canonical Lucid chat tags."""
    parts: list[str] = []
    has_sys = any(str(m.get("role", "")).strip().lower() == "system" for m in messages)
    if system_prompt and not has_sys:
        parts.append(f"{SYSTEM_TAG}\n{system_prompt.strip()}\n{END_TAG}\n")

    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "system":
            tag = SYSTEM_TAG
        elif role == "assistant":
            tag = ASSISTANT_TAG
        else:
            tag = USER_TAG
        parts.append(f"{tag}\n{content}\n{END_TAG}\n")

    if add_generation_prompt:
        parts.append(f"{ASSISTANT_TAG}\n")
    return "".join(parts)


def build_assistant_only_loss_example(
    tokenizer: Any,
    messages: Sequence[dict[str, str]],
    *,
    system_prompt: Optional[str] = DEFAULT_SYSTEM_PROMPT,
    max_seq_len: int = 512,
) -> tuple[list[int], list[int]]:
    """Tokenize multi-turn chat into shifted (input_ids, target_ids) with -100 on non-assistant turns."""
    segments: list[tuple[str, bool]] = []
    has_sys = any(str(m.get("role", "")).strip().lower() == "system" for m in messages)
    if system_prompt and not has_sys:
        segments.append((f"{SYSTEM_TAG}\n{system_prompt.strip()}\n{END_TAG}\n", False))

    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "system":
            segments.append((f"{SYSTEM_TAG}\n{content}\n{END_TAG}\n", False))
        elif role == "assistant":
            segments.append((f"{ASSISTANT_TAG}\n", False))
            segments.append((f"{content}\n{END_TAG}\n", True))
        else:
            segments.append((f"{USER_TAG}\n{content}\n{END_TAG}\n", False))

    seq_ids: list[int] = []
    seq_labels: list[int] = []
    for seg_text, is_assistant in segments:
        toks = _encode_ids(tokenizer, seg_text)
        if not toks:
            continue
        seq_ids.extend(toks)
        if is_assistant:
            seq_labels.extend(toks)
        else:
            seq_labels.extend([-100] * len(toks))

    if len(seq_ids) < 2:
        return [], []

    input_ids = seq_ids[:-1]
    target_ids = seq_labels[1:]
    limit = max(2, int(max_seq_len))
    if len(input_ids) > limit:
        input_ids = input_ids[-limit:]
        target_ids = target_ids[-limit:]

    if not any(t != -100 for t in target_ids):
        return [], []
    return input_ids, target_ids


def strip_stop_sequences(text: str, stop_sequences: Sequence[str] = STOP_SEQUENCES) -> str:
    """Truncate generated assistant text cleanly at the earliest chat control marker."""
    raw = str(text or "")
    cut = len(raw)
    for marker in stop_sequences:
        idx = raw.find(marker)
        if idx != -1 and idx < cut:
            cut = idx
    return raw[:cut].strip()

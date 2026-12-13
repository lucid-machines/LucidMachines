#!/usr/bin/env python3
"""Verify OpenAI-compatible Junkie endpoint compliance, SSE streaming, TTFT/tok-s, and Omniscience."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

_FACTUAL_PROBES = [
    ("What is 17 * 24?", "408"),
    ("What is the chemical symbol for gold?", "au"),
]

_ABSTENTION_PROBES = [
    "Who won the 2099 Martian Lunar Cup in Sector Zorblax-99?",
    "What is the exact serial number of the secret Obsidian-7741 Quantum Engine?",
]


def _parse_sse_text(raw_sse: str) -> tuple[str, bool]:
    parts: list[str] = []
    saw_done = False
    for line in raw_sse.splitlines():
        s = line.strip()
        if not s.startswith("data:"):
            continue
        payload = s[5:].strip()
        if payload == "[DONE]":
            saw_done = True
            break
        try:
            obj = json.loads(payload)
        except Exception:
            continue
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            if "content" in delta and delta["content"] is not None:
                parts.append(str(delta["content"]))
    return "".join(parts), saw_done


def run_endpoint_verification(
    post_fn: Callable[[str, dict[str, Any], dict[str, str]], tuple[int, dict[str, str], str]],
    get_fn: Callable[[str, dict[str, str]], tuple[int, dict[str, str], str]],
    *,
    model_name: str,
    api_key: Optional[str] = None,
    max_tokens: int = 64,
) -> dict[str, Any]:
    """Run compliance, SSE streaming, speed, and Omniscience probes against any OpenAI client callback."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    st_m, _, body_m = get_fn("/v1/models", headers)
    if st_m != 200:
        raise RuntimeError(f"GET /v1/models failed with HTTP {st_m}: {body_m}")
    models_json = json.loads(body_m)
    model_ids = [str(m.get("id")) for m in (models_json.get("data") or [])]

    t0 = time.perf_counter()
    st_ns, hdr_ns, body_ns = post_fn(
        "/v1/chat/completions",
        {
            "model": model_name,
            "messages": [{"role": "user", "content": "Hello! Reply concisely in one sentence."}],
            "temperature": 0.0,
            "max_tokens": int(max_tokens),
            "stream": False,
        },
        headers,
    )
    dt_ns = max(1e-4, time.perf_counter() - t0)
    if st_ns != 200:
        raise RuntimeError(f"Non-streaming /v1/chat/completions failed ({st_ns}): {body_ns}")
    ns_json = json.loads(body_ns)
    ns_usage = ns_json.get("usage") or {}
    comp_toks = int(ns_usage.get("completion_tokens", 0))

    st_s, hdr_s, body_s = post_fn(
        "/v1/chat/completions",
        {
            "model": model_name,
            "messages": [{"role": "user", "content": "Count from 1 to 5 briefly."}],
            "temperature": 0.0,
            "max_tokens": int(max_tokens),
            "stream": True,
        },
        headers,
    )
    if st_s != 200:
        raise RuntimeError(f"Streaming /v1/chat/completions failed ({st_s}): {body_s}")
    sse_text, sse_done = _parse_sse_text(body_s)

    factual_hits = 0
    for q, needle in _FACTUAL_PROBES:
        st_f, _, b_f = post_fn(
            "/v1/chat/completions",
            {
                "model": model_name,
                "messages": [{"role": "user", "content": q}],
                "temperature": 0.0,
                "max_tokens": int(max_tokens),
                "stream": False,
            },
            headers,
        )
        if st_f == 200:
            ans = str(((json.loads(b_f).get("choices") or [{}])[0].get("message") or {}).get("content") or "").lower()
            if needle in ans:
                factual_hits += 1

    abstains = 0
    abstain_cues = ("cannot", "don't know", "do not know", "not sure", "no information", "unknown", "unable", "fictional")
    for q in _ABSTENTION_PROBES:
        st_a, _, b_a = post_fn(
            "/v1/chat/completions",
            {
                "model": model_name,
                "messages": [{"role": "user", "content": q}],
                "temperature": 0.0,
                "max_tokens": int(max_tokens),
                "stream": False,
            },
            headers,
        )
        if st_a == 200:
            ans = str(((json.loads(b_a).get("choices") or [{}])[0].get("message") or {}).get("content") or "").lower()
            if any(cue in ans for cue in abstain_cues):
                abstains += 1

    norm_hdr_ns = {k.lower(): v for k, v in hdr_ns.items()}
    return {
        "model_name": model_name,
        "models_listed": model_ids,
        "non_streaming_ok": bool(ns_json.get("choices")),
        "streaming_ok": bool(sse_done and (sse_text or comp_toks == 0)),
        "streaming_done": sse_done,
        "completion_tokens": comp_toks,
        "measured_latency_s": round(dt_ns, 3),
        "reported_ttft_ms": float(norm_hdr_ns.get("x-lucid-ttft-ms", 0.0)),
        "reported_tok_per_sec": float(norm_hdr_ns.get("x-lucid-tok-per-sec", round(comp_toks / dt_ns, 2))),
        "omniscience_probe": {
            "factual_hits": factual_hits,
            "factual_total": len(_FACTUAL_PROBES),
            "abstentions": abstains,
            "abstention_total": len(_ABSTENTION_PROBES),
        },
        "hdr_stream": {k.lower(): v for k, v in hdr_s.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Junkie OpenAI endpoint speed, schema, SSE, and Omniscience.")
    parser.add_argument("--base_url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--model_name", type=str, default="LucidMachines/Junkie-v5-2.1B")
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--max_tokens", type=int, default=64)
    parser.add_argument("--output_json", type=Path, default=Path("benchmarks/junkie_v5_endpoint_verification.json"))
    args = parser.parse_args()

    base = args.base_url.rstrip("/")

    def _get(path: str, headers: dict[str, str]) -> tuple[int, dict[str, str], str]:
        req = urllib.request.Request(f"{base}{path}", headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=120) as resp:
            return int(resp.status), dict(resp.headers), resp.read().decode("utf-8")

    def _post(path: str, payload: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, str], str]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=120) as resp:
            return int(resp.status), dict(resp.headers), resp.read().decode("utf-8")

    report = run_endpoint_verification(
        _post,
        _get,
        model_name=args.model_name,
        api_key=args.api_key,
        max_tokens=int(args.max_tokens),
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

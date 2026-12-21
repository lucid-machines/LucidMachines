#!/usr/bin/env python3
"""Reproducible Qwen3-4B (4.0B, 36L) inference & transmutation benchmark on consumer GPUs.

Measures both:
- Cold-prompt TTFT (with GPU prefix KV cache reset between runs)
- Warm-prefix TTFT (2-turn shared system prompt reusing GPU prefix KV cache)
- Steady-state decode tok/s (128 tokens, greedy temperature=0.0)
- Peak CUDA VRAM and transmutation coherence (Reflex/Limbic/Cortex guards)

Each arm runs in an isolated subprocess so CUDA graphs and VRAM allocations never leak.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SYS_PROMPT = (
    "You are a concise ML systems engineer. Answer directly with crisp technical accuracy "
    "and no unnecessary filler."
)
COLD_PROMPTS = [
    "Explain in 3 concise bullet points how Mixture-of-Experts routing reduces FLOPs per token.",
    "Explain in 3 concise bullet points how KV caching speeds up autoregressive transformer decoding.",
    "Explain in 3 concise bullet points how 4-bit block quantization reduces GPU memory bandwidth.",
]
WARM_TURN_2 = "Now summarize the main hardware bottleneck in one sentence."
MAX_NEW_TOKENS = 128


def _format_messages(tok: Any, messages: list[dict[str, str]]) -> str:
    raw_tok = getattr(tok, "hf", tok)
    if hasattr(raw_tok, "apply_chat_template") and getattr(raw_tok, "chat_template", None):
        try:
            return raw_tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return raw_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages) + "\nAssistant:"


def _count_linear_types(model: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for mod in model.modules():
        name = type(mod).__name__
        if name in ("Linear", "NVFP4Linear", "GGMLQuantLinear", "Linear4bit", "FP8Linear"):
            counts[name] = counts.get(name, 0) + 1
    return counts


def _run_arm(arm: str, model_source: str) -> dict[str, Any]:
    import torch

    from lucid_machines.inference import generate_response, load_model_for_inference
    from lucid_machines.kernels.dispatcher import set_turbo_mode
    from lucid_machines.model.transmuter import transmute_hf_to_triune

    assert torch.cuda.is_available(), "CUDA GPU required for Qwen3-4B benchmark"
    set_turbo_mode(True)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    t_load = time.perf_counter()
    if arm == "polysom_ggml_q4km":
        model, tok, meta, dev, pad_id, eos_id = load_model_for_inference(
            model_source, device=device, quantize="ggml"
        )
    elif arm == "polysom_nvfp4_transmuted":
        model, tok, meta, dev, pad_id, eos_id = transmute_hf_to_triune(
            model_source,
            reflex_ratio=0.25,
            quantize="nvfp4",
            use_jev=True,
            calibrate=False,
            device=device,
        )
    else:
        raise ValueError(f"Unknown arm: {arm}")
    load_s = round(time.perf_counter() - t_load, 2)

    # Warmup (triggers Triton JIT + CUDA Graph capture)
    warm_prompt = _format_messages(tok, [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": "Say OK."}])
    _ = generate_response(
        model,
        tok,
        warm_prompt,
        device=dev,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
        temperature=0.0,
        repetition_penalty=1.0,
        max_new_tokens=16,
        prompt_is_formatted=True,
        return_info=True,
    )

    cg_runner = getattr(model, "_lm_cg_runner", None)

    # 1. Cold-prompt runs (reset prefix cache before each run for honest prefill TTFT)
    cold_runs: list[dict[str, Any]] = []
    for p_txt in COLD_PROMPTS:
        if cg_runner is not None and hasattr(cg_runner, "reset_prefix_cache"):
            cg_runner.reset_prefix_cache()
        fmt = _format_messages(tok, [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": p_txt}])
        torch.cuda.synchronize(dev)
        t_gen = time.perf_counter()
        res = generate_response(
            model,
            tok,
            fmt,
            device=dev,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            temperature=0.0,
            repetition_penalty=1.0,
            max_new_tokens=MAX_NEW_TOKENS,
            prompt_is_formatted=True,
            return_info=True,
        )
        torch.cuda.synchronize(dev)
        total_ms = (time.perf_counter() - t_gen) * 1000.0
        ttft_ms = float(res.get("ttft_ms") or 0.0)
        gen_tok = int(res.get("tokens_count") or 0)
        dec_ms = max(1e-3, total_ms - ttft_ms)
        dec_tps = ((gen_tok - 1) / (dec_ms / 1000.0)) if gen_tok > 1 else 0.0
        ov_tps = (gen_tok / (total_ms / 1000.0)) if total_ms > 0 else 0.0
        cold_runs.append(
            {
                "ttft_ms": round(ttft_ms, 2),
                "total_ms": round(total_ms, 2),
                "decode_tok_s": round(dec_tps, 2),
                "overall_tok_s": round(ov_tps, 2),
                "gen_tokens": gen_tok,
                "prefix_cached_tokens": int(res.get("prefix_cached_tokens") or 0),
                "route": str(res.get("route", "")),
                "sample": str(res.get("text", "")).strip()[:220],
            }
        )

    # 2. Warm shared-prefix 2-turn test (same system + turn 1 prefix -> turn 2)
    if cg_runner is not None and hasattr(cg_runner, "reset_prefix_cache"):
        cg_runner.reset_prefix_cache()
    turn1_msgs = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": COLD_PROMPTS[0]}]
    r_t1 = generate_response(
        model,
        tok,
        _format_messages(tok, turn1_msgs),
        device=dev,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
        temperature=0.0,
        repetition_penalty=1.0,
        max_new_tokens=64,
        prompt_is_formatted=True,
        return_info=True,
    )
    turn2_msgs = [
        *turn1_msgs,
        {"role": "assistant", "content": str(r_t1.get("text", "")).strip()},
        {"role": "user", "content": WARM_TURN_2},
    ]
    r_t2 = generate_response(
        model,
        tok,
        _format_messages(tok, turn2_msgs),
        device=dev,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
        temperature=0.0,
        repetition_penalty=1.0,
        max_new_tokens=64,
        prompt_is_formatted=True,
        return_info=True,
    )

    # 3. Transmutation coherence check (ensure force_depth=0/1 never spews garbage on uncalibrated exits)
    depth_checks: dict[str, str] = {}
    if arm == "polysom_nvfp4_transmuted":
        for d_name, fd in (("reflex_guarded", 0), ("limbic_guarded", 1)):
            r_d = generate_response(
                model,
                tok,
                _format_messages(tok, [{"role": "user", "content": "What is 2 + 2? Answer in one short sentence."}]),
                device=dev,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                force_depth=fd,
                temperature=0.0,
                repetition_penalty=1.0,
                max_new_tokens=24,
                prompt_is_formatted=True,
                return_info=True,
            )
            depth_checks[d_name] = str(r_d.get("text", "")).strip()[:120]

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 1)
    return {
        "arm": arm,
        "status": "ok",
        "model": model_source,
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "load_s": load_s,
        "layer_counts": _count_linear_types(model),
        "cg_active": bool(cg_runner is not None),
        "peak_vram_mb": peak_vram_mb,
        "cold_ttft_ms_median": round(float(statistics.median(r["ttft_ms"] for r in cold_runs)), 2),
        "decode_tok_s_median": round(float(statistics.median(r["decode_tok_s"] for r in cold_runs)), 2),
        "overall_tok_s_median": round(float(statistics.median(r["overall_tok_s"] for r in cold_runs)), 2),
        "warm_turn1_ttft_ms": round(float(r_t1.get("ttft_ms") or 0.0), 2),
        "warm_turn2_ttft_ms": round(float(r_t2.get("ttft_ms") or 0.0), 2),
        "warm_turn2_prefix_cached_tokens": int(r_t2.get("prefix_cached_tokens") or 0),
        "warm_turn2_sample": str(r_t2.get("text", "")).strip()[:180],
        "cold_runs": cold_runs,
        "depth_guard_checks": depth_checks,
        "transmute_meta": {
            k: meta.get(k) for k in ("transmute_mode", "reflex_exit_layer", "limbic_exit_layer", "num_layers", "use_jev")
            if k in (meta or {})
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean Qwen3-4B cold+warm benchmark suite.")
    parser.add_argument("--model", default="ollama:qwen3:4b")
    parser.add_argument("--arm", choices=("polysom_ggml_q4km", "polysom_nvfp4_transmuted"), default=None)
    parser.add_argument("--out_json", type=Path, default=Path("benchmarks/qwen3_4b_rtx5070_benchmark.json"))
    args = parser.parse_args()

    if args.arm:
        res = _run_arm(args.arm, args.model)
        print("ARM_JSON:" + json.dumps(res), flush=True)
        return 0

    arms = ["polysom_ggml_q4km", "polysom_nvfp4_transmuted"]
    results: list[dict[str, Any]] = []
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    for arm in arms:
        print(f"=== Running {arm} ===", flush=True)
        proc = subprocess.run(
            [sys.executable, "-u", __file__, "--model", args.model, "--arm", arm],
            capture_output=True,
            text=True,
            env=env,
        )
        payload = None
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("ARM_JSON:"):
                payload = json.loads(line[len("ARM_JSON:") :])
                break
        if payload is None:
            payload = {"arm": arm, "status": "error", "rc": proc.returncode, "stderr": proc.stderr[-2000:]}
        results.append(payload)
        print(
            f"  -> status={payload.get('status')} decode={payload.get('decode_tok_s_median')} tok/s "
            f"cold_ttft={payload.get('cold_ttft_ms_median')}ms warm_t2_ttft={payload.get('warm_turn2_ttft_ms')}ms "
            f"cached_tok={payload.get('warm_turn2_prefix_cached_tokens')} vram={payload.get('peak_vram_mb')}MB",
            flush=True,
        )

    report = {
        "benchmark": "qwen3_4b_rtx5070_cold_warm",
        "model": args.model,
        "measured_arms": results,
        "reference_baselines_same_gpu": {
            "unsloth_4bit": {
                "decode_tok_s": 34.34,
                "overall_tok_s": 34.07,
                "ttft_ms": 51.01,
                "peak_vram_mb": 3540.0,
                "notes": "Measured on same RTX 5070 Laptop 8 GB (unsloth 2026.10.10, unsloth/Qwen3-4B-unsloth-bnb-4bit)",
            },
            "ollama_llamacpp_q4km": {
                "decode_tok_s": 98.55,
                "overall_tok_s": 96.87,
                "ttft_ms": 9.42,
                "peak_vram_mb": 4553.0,
                "notes": "Measured on same RTX 5070 Laptop 8 GB (native C++/CUDA llama.cpp via Ollama)",
            },
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Benchmark Qwen3-4B NVFP4 with Qwen3-0.6B NVFP4 Dual-CUDA-Graph Speculative Decoding."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lucid_machines.inference import generate_response, load_model_for_inference
from lucid_machines.kernels.dispatcher import set_turbo_mode

PROMPTS = {
    "reasoning": (
        "Explain step by step why FlashAttention reduces HBM memory traffic compared to standard "
        "scaled dot-product attention, and derive the memory complexity."
    ),
    "code_edit": (
        "Write a clean Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
        "with type annotations, edge-case handling, and a brief complexity analysis."
    ),
    "math": (
        "Solve the differential equation dy/dx + 2y = e^{-x} with initial condition y(0) = 3. "
        "Show each integration step clearly."
    ),
}


def main() -> None:
    set_turbo_mode(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else device}")

    t0 = time.perf_counter()
    target, tok, _, _, pad_id, eos_id = load_model_for_inference(
        "ollama:qwen3:4b",
        device=device,
        quantize="nvfp4",
    )
    target_load_s = time.perf_counter() - t0
    vram_target_gb = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print(f"Loaded target Qwen3-4B NVFP4 in {target_load_s:.2f}s | VRAM={vram_target_gb:.2f} GB")

    t1 = time.perf_counter()
    draft, _, _, _, _, _ = load_model_for_inference(
        "ollama:qwen3:0.6b",
        device=device,
        quantize="nvfp4",
    )
    draft_load_s = time.perf_counter() - t1
    vram_both_gb = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print(
        f"Loaded draft ollama:qwen3:0.6b NVFP4 in {draft_load_s:.2f}s | "
        f"Total VRAM={vram_both_gb:.2f} GB (+{vram_both_gb - vram_target_gb:.2f} GB)"
    )

    # Warmup both paths (captures target K=1 & K=5 CUDA Graphs + draft K=1 CUDA Graph)
    print("\nWarming up CUDA Graphs (baseline + dual-graph speculative)...")
    _ = generate_response(
        target, tok, "Hello.", max_new_tokens=16, temperature=0.0, top_k=1, repetition_penalty=1.0,
        device=device, pad_token_id=pad_id, eos_token_id=eos_id, return_info=True,
    )
    _ = generate_response(
        target, tok, "Hello.", max_new_tokens=16, temperature=0.0, top_k=1, repetition_penalty=1.0,
        device=device, pad_token_id=pad_id, eos_token_id=eos_id, return_info=True,
        draft_model=draft,
    )
    torch.cuda.synchronize()
    vram_peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print(f"Warmup complete | Peak VRAM={vram_peak_gb:.2f} GB\n")

    results: dict[str, dict] = {}
    for name, prompt in PROMPTS.items():
        base = generate_response(
            target, tok, prompt, max_new_tokens=128, temperature=0.0, top_k=1, repetition_penalty=1.0,
            device=device, pad_token_id=pad_id, eos_token_id=eos_id, return_info=True,
        )
        torch.cuda.synchronize()
        spec = generate_response(
            target, tok, prompt, max_new_tokens=128, temperature=0.0, top_k=1, repetition_penalty=1.0,
            device=device, pad_token_id=pad_id, eos_token_id=eos_id, return_info=True,
            draft_model=draft,
        )
        torch.cuda.synchronize()

        prop = int(spec.get("speculative_proposed") or 0)
        acc = int(spec.get("speculative_accepted") or 0)
        acc_rate = (acc / prop) if prop > 0 else 0.0
        base_dec = float(base.get("decode_tokens_per_sec") or 0.0)
        spec_dec = float(spec.get("decode_tokens_per_sec") or 0.0)
        base_e2e = float(base.get("tokens_per_sec") or 0.0)
        spec_e2e = float(spec.get("tokens_per_sec") or 0.0)
        speedup = (spec_dec / base_dec) if base_dec > 0 else 0.0
        exact_prefix_match = base["text"][:80] == spec["text"][:80]

        print(
            f"[{name:10s}] base={base_dec:6.2f} tok/s (e2e {base_e2e:5.2f}) | "
            f"spec={spec_dec:6.2f} tok/s (e2e {spec_e2e:5.2f}) | "
            f"speedup={speedup:.2f}x | acc={acc}/{prop} ({acc_rate*100:.1f}%) | "
            f"prefix80_match={exact_prefix_match}"
        )
        results[name] = {
            "baseline_decode_tok_s": round(base_dec, 2),
            "baseline_e2e_tok_s": round(base_e2e, 2),
            "baseline_ttft_ms": base.get("ttft_ms"),
            "baseline_tokens": base.get("tokens_count"),
            "spec_decode_tok_s": round(spec_dec, 2),
            "spec_e2e_tok_s": round(spec_e2e, 2),
            "spec_ttft_ms": spec.get("ttft_ms"),
            "spec_tokens": spec.get("tokens_count"),
            "speedup_decode": round(speedup, 3),
            "speculative_proposed": prop,
            "speculative_accepted": acc,
            "acceptance_rate": round(acc_rate, 4),
            "prefix80_exact_match": exact_prefix_match,
            "baseline_sample": base["text"][:160],
            "spec_sample": spec["text"][:160],
        }

    avg_base = sum(r["baseline_decode_tok_s"] for r in results.values()) / len(results)
    avg_spec = sum(r["spec_decode_tok_s"] for r in results.values()) / len(results)
    avg_e2e_base = sum(r["baseline_e2e_tok_s"] for r in results.values()) / len(results)
    avg_e2e_spec = sum(r["spec_e2e_tok_s"] for r in results.values()) / len(results)
    avg_acc = sum(r["acceptance_rate"] for r in results.values()) / len(results)
    print(
        f"\nMEAN: base={avg_base:.2f} tok/s (e2e {avg_e2e_base:.2f}) -> "
        f"spec={avg_spec:.2f} tok/s (e2e {avg_e2e_spec:.2f}) | "
        f"speedup={avg_spec / max(avg_base, 1e-6):.2f}x | mean_acc={avg_acc*100:.1f}% | "
        f"peak_vram={vram_peak_gb:.2f} GB"
    )

    out_path = REPO_ROOT / "benchmarks" / "qwen3_4b_speculative_benchmark.json"
    out_path.write_text(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
                "target_model": "ollama:qwen3:4b (NVFP4)",
                "draft_model": "Qwen/Qwen3-0.6B (NVFP4, quantize_lm_head=True)",
                "target_vram_gb": round(vram_target_gb, 3),
                "combined_vram_gb": round(vram_both_gb, 3),
                "peak_vram_gb": round(vram_peak_gb, 3),
                "mean_baseline_decode_tok_s": round(avg_base, 2),
                "mean_spec_decode_tok_s": round(avg_spec, 2),
                "mean_baseline_e2e_tok_s": round(avg_e2e_base, 2),
                "mean_spec_e2e_tok_s": round(avg_e2e_spec, 2),
                "mean_speedup": round(avg_spec / max(avg_base, 1e-6), 3),
                "mean_acceptance_rate": round(avg_acc, 4),
                "prompts": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

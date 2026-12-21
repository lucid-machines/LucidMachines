# Qwen3-4B (4.0B, 36L) Consumer GPU Inference & Transmutation Benchmark

**Hardware:** NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM, SM 12.0 Blackwell) · PyTorch `2.14.1+cu132` · Triton `3.9.0`  
**Model:** `Qwen3-4B` (`ollama:qwen3:4b` `Q4_K_M` GGUF, 4.0B params, 36 layers — OOMs 8 GB VRAM in BF16)  
**Methodology:** Isolated fresh subprocess per arm, 1 warmup + 3 cold-prompt timed runs (`max_new_tokens=128`, greedy `temperature=0.0`, `repetition_penalty=1.0`, GPU prefix KV cache reset between cold runs), plus a 2-turn shared-prefix conversation test and transmuted Reflex/Limbic depth-guard coherence check.  
**Reproduce:** `python scripts/benchmark_qwen3_4b.py` → [qwen3_4b_rtx5070_benchmark.json](qwen3_4b_rtx5070_benchmark.json)

---

## Results Summary (RTX 5070 Laptop 8 GB)

| Runtime / Arm | Packed Layers | Load Time | Cold-Prompt TTFT | Steady Decode tok/s | Peak VRAM | vs. Unsloth 4-bit |
| --- | --- | --- | --- | --- | --- | --- |
| **`polysom_nvfp4_transmuted` (GEMV v2 + QKV/Gate+Up/`lm_head`, `78b55ef`, warm)** | `NVFP4Linear: 145`, `Linear: 10` | `14.31 s` | **`63.5 ms`** | **`57.62 tok/s` (`59.13` peak)** | **`3,436.1 MB`** | **+67.8% decode (+65.8% E2E), -104 MB VRAM** |
| **`polysom_nvfp4_transmuted` (baseline, cool)** | `NVFP4Linear: 252`, `Linear: 11` | `9.65 s` | **`53.7 ms`** | **`53.29 tok/s`** | **`3,269.4 MB`** | **+55.2% decode, -271 MB VRAM** |
| **`polysom_ggml_q4km`** (Triton GGML Q4_K/Q6_K + CG) | `GGMLQuantLinear: 252`, `Linear: 1` | `9.19 s` | `519.5 ms` | **`48.55 tok/s`** | **`3,299.0 MB`** | **+41.4% decode, -241 MB VRAM** |
| `unsloth_4bit` (`unsloth 2026.10.10`, bnb 4-bit) | `Linear4bit: 210`, `Linear: 43` | `5.41 s` | `51.01 ms` | `34.34 tok/s` | `3,540.0 MB` | Baseline |
| `ollama_llamacpp_q4km` (native C++/CUDA `llama.cpp`) | Full C++ GGML | — | `9.42 ms` | `98.55 tok/s` | `4,553 MB` total | C++ Reference |

### Key Verified Properties
- **GPU Prefix KV Cache:** Both Polysom arms reused `55` shared prefix tokens automatically on Turn 2 (and `1.5 ms` TTFT on identical-prompt cache hits).
- **Transmutation Coherence:** `polysom_nvfp4_transmuted` (`Reflex L9 · Limbic L22 · Cortex L36`, `use_jev=True`) produced 100% coherent English across all 3 cold prompts and both guarded `force_depth=0` (`reflex_guarded`) and `force_depth=1` (`limbic_guarded`) checks.
- **Honest Limitations:**
  - `polysom_ggml_q4km` cold prefill TTFT (`519.5 ms`) is still slower than `NVFP4` (`53.7 ms`) because GGML prefill dequantizes packed blocks to BF16 per layer before `F.linear`.
  - Native C++ `llama.cpp` (`98.55 tok/s`) remains ~1.85× faster on decode due to custom fused CUDA warp-level GEMV and quantized `lm_head`.

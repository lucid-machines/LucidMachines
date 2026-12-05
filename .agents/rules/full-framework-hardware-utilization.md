---
description: Mandatory directive to utilize the full Lucid Machines kernel, precision (NVFP4/MXFP8/FP8/BF16), runtime streaming, optimizer, and data stack to maximize hardware efficiency across every model, trainer, API, and CLI path.
trigger: always_on
---

# Mandatory Full Framework Technology & Hardware Utilization

Before writing any new training loop, inference path, kernel call, precision wrapper, optimizer setup, or dataloader, **audit and activate every applicable technology already built in the Lucid Machines framework** rather than defaulting to naive PyTorch fallbacks or unoptimized defaults.

## 1. Custom Kernels (`lucid_machines/kernels/` & `lucid_machines/ops/`)
- Always enable Triton/native acceleration when CUDA is present (`set_turbo_mode(True)` from `lucid_machines.kernels.dispatcher`).
- Never materialize full `[B, S, V]` FP32 logit tensors during training when targets are known: use `chunked_cross_entropy_from_hidden` or `fast_cross_entropy` from `lucid_machines.kernels.fast_cross_entropy`.
- Use the fused primitives rather than hand-rolled PyTorch loops: `VectorisedGLA` / `fast_gla`, `RMSNorm` / `fast_rmsnorm`, `RotaryEmbedding` / `fast_rope`, `FastGELU` / `fast_swiglu`, `fast_muon`, `fast_triangular` (`use_triangular_core=True`), `fast_bf16_sr`, `fast_fp8`, `fast_nvfp4`, and `fast_lora`.

## 2. Precision Stack & Quantization (`lucid_machines/recipes/`, `model/{fp4,fp8}.py`, `runtime/capabilities.py`)
- Always probe hardware via `PrecisionCapabilities.detect(device)` before selecting precision.
- Never silently hardcode BF16-only when hardware supports higher throughput or tighter memory packing:
  - Support and expose **NVFP4** (`use_fp4=True` / `FP4Linear` / `convert_to_nvfp4` / `build_precision_context`), **MXFP8** (`build_mxfp8_precision_context`), **FP8** (`use_fp8=True` / `FP8Linear` / `build_fp8_precision_context`), and **BF16 + TF32**.
  - On Ada/Hopper/Blackwell GPUs (`SM89+` / `SM120`), prefer module-level `FP4Linear` / `FP8Linear` or Transformer Engine recipes cleanly (falling back cleanly to BF16 autocast for non-quantized ops if TE is unavailable on Windows).

## 3. Runtime, Memory & Checkpointing (`lucid_machines/runtime/`)
- Never waste VRAM or compute with blanket heuristics:
  - Match gradient checkpointing mode (`none`, `moe`, `half`, `full`) to detected VRAM instead of unconditionally recomputing every block when VRAM has headroom.
  - Use `DynamicResourceManager`, `MemoryPlanner`, `LayerStreamingEngine` (`enable_layer_streaming`), `disk_streaming`, `cuda_graph`, `enable_gradient_checkpointing`, and `torch.compile` whenever scaling model depth/experts or batch sizes beyond resident VRAM.

## 4. Optimizers, Data & Post-Training (`optim/`, `data/`, `trainer/`)
- Use `CentroidSteerOptimizer` with `use_muon=True`, `use_triangular_core=True`, `surprise_orth_blend=True`, `transport_drift_clip`, and `use_8bit_base` when VRAM-constrained.
- Use `LocalMemmapTokenDataset` / sharded `uint16` memmaps and `CURRICULUM_MIX_PRESETS` for high-throughput training, plus `ConformalCALMHaltingCalibrator`, `VerifiedReplayBuffer`, `SleepConsolidationEngine`, `GRPOHarnessTrainer`, and `SelfMutationEngine` for post-training and inference.
- Always log the detected `PrecisionCapabilities` and active acceleration stack cleanly at startup.

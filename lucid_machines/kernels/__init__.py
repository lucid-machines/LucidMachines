"""LucidMachines High-Performance Kernel Acceleration Suite.

Co-optimizes speed and memory with fused Triton kernels on CUDA/Linux,
native CUDA C++ kernels, and zero-crash analytical in-place PyTorch autograd kernels.
Outperforms standard External Baseline baselines across speed, VRAM compression, and sequence length.
"""

from __future__ import annotations

from .dispatcher import (
    get_kernel_backend,
    get_kernel_telemetry,
    get_triton_error,
    is_triton_available,
    is_turbo_mode_enabled,
    set_turbo_mode,
)
from .fast_bf16_sr import bf16_stochastic_round_update_, bf16_stochastic_round_update_batch_
from .fast_cross_entropy import FastChunkedCrossEntropyLoss, chunked_cross_entropy_from_hidden, fast_cross_entropy
from .fast_engram_hash import (
    compute_ngram_hashes,
    fast_engram_ingest_chunk,
    fast_engram_lookup_batch,
    fast_hash_ngrams_64_fnv,
)
from .fast_fp8 import fast_fp8_linear, is_fp8_available
from .fast_ggml import (
    GGML_Q4_0,
    GGML_Q4_K,
    GGML_Q5_K,
    GGML_Q6_K,
    GGML_Q8_0,
    GGMLQuantLinear,
    ggml_gemv,
    ggml_linear,
    is_ggml_triton_supported,
)
from .fast_gla import fast_chunk_gated_deltanet, fast_chunk_gla, fast_recurrent_gated_deltanet
from .fast_lora import fast_gate_up_lora_linear, fast_lora_forward, fast_lora_linear, fast_qkv_lora_linear
from .fast_muon import (
    fast_zeropower_via_newtonschulz5,
    fast_zeropower_via_polar_express,
    fast_zeropower_via_polar_express_batched,
)
from .fast_nvfp4 import (
    NVFP4Linear,
    fwht_16,
    nvfp4_backward_dx,
    nvfp4_dequantize,
    nvfp4_dequantize_3d,
    nvfp4_dequantize_into,
    nvfp4_linear,
    nvfp4_quantize,
    nvfp4_selected_gemv,
)
from .fast_rmsnorm import FastRMSNorm, fast_fused_add_rmsnorm, fast_rmsnorm
from .fast_rope import fast_rope
from .fast_swiglu import FastGELU, FastSwiGLU, fast_gelu, fast_swiglu
from .fast_triangular import fast_triangular_adamw
from .fused_swiglu_moe import (
    fused_swiglu_moe_enabled_for,
    fused_swiglu_selected_experts,
    fused_swiglu_single_expert_accumulate,
)

__all__ = [
    # Telemetry and Dispatch
    "is_triton_available",
    "get_kernel_backend",
    "get_triton_error",
    "is_turbo_mode_enabled",
    "set_turbo_mode",
    "get_kernel_telemetry",
    # Normalization & Embeddings
    "fast_rmsnorm",
    "fast_fused_add_rmsnorm",
    "FastRMSNorm",
    "fast_rope",
    # Activations
    "fast_swiglu",
    "fast_gelu",
    "FastSwiGLU",
    "FastGELU",
    # Loss & Attention
    "fast_cross_entropy",
    "chunked_cross_entropy_from_hidden",
    "FastChunkedCrossEntropyLoss",
    "fast_chunk_gla",
    "fast_chunk_gated_deltanet",
    "fast_recurrent_gated_deltanet",
    # Hash Engram Indexing & Lookup
    "compute_ngram_hashes",
    "fast_engram_ingest_chunk",
    "fast_engram_lookup_batch",
    "fast_hash_ngrams_64_fnv",
    # Optimizers & Adapters
    "fast_zeropower_via_newtonschulz5",
    "fast_zeropower_via_polar_express",
    "fast_zeropower_via_polar_express_batched",
    "bf16_stochastic_round_update_",
    "bf16_stochastic_round_update_batch_",
    "fast_triangular_adamw",
    "fast_lora_forward",
    "fast_lora_linear",
    "fast_qkv_lora_linear",
    "fast_gate_up_lora_linear",
    "fused_swiglu_moe_enabled_for",
    "fused_swiglu_selected_experts",
    "fused_swiglu_single_expert_accumulate",
    # Blackwell FP8 & NVFP4
    "is_fp8_available",
    "fast_fp8_linear",
    "FastFP8Linear",
    "nvfp4_quantize",
    "nvfp4_dequantize",
    "nvfp4_dequantize_into",
    "nvfp4_dequantize_3d",
    "nvfp4_selected_gemv",
    "nvfp4_linear",
    "nvfp4_backward_dx",
    "fwht_16",
    "NVFP4Linear",
    # Native GGML Packed Triton GEMV
    "GGML_Q4_0",
    "GGML_Q8_0",
    "GGML_Q4_K",
    "GGML_Q5_K",
    "GGML_Q6_K",
    "GGMLQuantLinear",
    "ggml_gemv",
    "ggml_linear",
    "is_ggml_triton_supported",
]


def __getattr__(name: str):
    """Lazily expose ``FastFP8Linear`` to prevent kernels <-> model circular imports."""
    if name == "FastFP8Linear":
        from .fast_fp8 import FastFP8Linear

        return FastFP8Linear
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

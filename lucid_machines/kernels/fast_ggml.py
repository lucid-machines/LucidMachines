"""Fused Triton GEMV kernels operating directly on packed raw GGML quantization bytes.

Supports zero-dequant-materialization inference for:
- ``Q8_0`` (ggml_type=8):  32 elements / 34 bytes per block
- ``Q4_0`` (ggml_type=2):  32 elements / 18 bytes per block
- ``Q4_K`` (ggml_type=12): 256 elements / 144 bytes per block

Block unpacking formulas match ``lucid_machines.runtime.gguf_loader._dequantize_ggml_torch_chunk``
bit-for-bit. On CUDA for small batch/decode (``M <= 8``), ``GGMLQuantLinear`` runs fused Triton
GEMV directly over packed ``uint8`` weights without allocating a full BF16/FP16 weight tensor.
For prefill (``M > 8``) or CPU fallback, it uses chunked dequantization + ``F.linear``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dispatcher import is_triton_available, is_turbo_mode_enabled

GGML_Q4_0 = 2
GGML_Q8_0 = 8
GGML_Q4_K = 12

GGML_TRITON_BLOCK_META: dict[int, tuple[int, int]] = {
    GGML_Q4_0: (32, 18),
    GGML_Q8_0: (32, 34),
    GGML_Q4_K: (256, 144),
}


def is_ggml_triton_supported(ggml_type: int) -> bool:
    """Return True if ``ggml_type`` has a fused Triton GEMV kernel."""
    return int(ggml_type) in GGML_TRITON_BLOCK_META


if is_triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _load_f16_le(ptr):
        """Load a single little-endian float16 scalar from a uint8 pointer as float32."""
        lo = tl.load(ptr).to(tl.uint16)
        hi = tl.load(ptr + 1).to(tl.uint16)
        return (lo | (hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)

    @triton.jit
    def _ggml_q8_0_gemv_kernel(
        X_ptr,
        Packed_ptr,
        Bias_ptr,
        Out_ptr,
        N,
        K,
        num_blocks_per_row,
        stride_xm,
        stride_xk,
        stride_pn,
        stride_om,
        stride_on,
        HAS_BIAS: tl.constexpr,
    ):
        """Fused Q8_0 GEMV directly on packed ``[N, (K // 32) * 34]`` uint8 bytes."""
        n = tl.program_id(0)
        m = tl.program_id(1)
        if n >= N:
            return

        t = tl.arange(0, 32)
        acc = tl.zeros((32,), dtype=tl.float32)
        row_p = Packed_ptr + n * stride_pn
        row_x = X_ptr + m * stride_xm

        for b in range(0, num_blocks_per_row):
            blk = row_p + b * 34
            d = _load_f16_le(blk)
            q_u8 = tl.load(blk + 2 + t)
            q = q_u8.to(tl.int8, bitcast=True).to(tl.float32)
            x = tl.load(row_x + (b * 32 + t) * stride_xk).to(tl.float32)
            acc += x * (q * d)

        val = tl.sum(acc, axis=0)
        if HAS_BIAS:
            val += tl.load(Bias_ptr + n).to(tl.float32)
        tl.store(Out_ptr + m * stride_om + n * stride_on, val.to(Out_ptr.dtype.element_ty))

    @triton.jit
    def _ggml_q4_0_gemv_kernel(
        X_ptr,
        Packed_ptr,
        Bias_ptr,
        Out_ptr,
        N,
        K,
        num_blocks_per_row,
        stride_xm,
        stride_xk,
        stride_pn,
        stride_om,
        stride_on,
        HAS_BIAS: tl.constexpr,
    ):
        """Fused Q4_0 GEMV directly on packed ``[N, (K // 32) * 18]`` uint8 bytes."""
        n = tl.program_id(0)
        m = tl.program_id(1)
        if n >= N:
            return

        t = tl.arange(0, 16)
        acc = tl.zeros((16,), dtype=tl.float32)
        row_p = Packed_ptr + n * stride_pn
        row_x = X_ptr + m * stride_xm

        for b in range(0, num_blocks_per_row):
            blk = row_p + b * 18
            d = _load_f16_le(blk)
            qs = tl.load(blk + 2 + t).to(tl.int32)
            q_lo = (qs & 0x0F).to(tl.float32) - 8.0
            q_hi = ((qs >> 4) & 0x0F).to(tl.float32) - 8.0
            base_k = b * 32
            x_lo = tl.load(row_x + (base_k + t) * stride_xk).to(tl.float32)
            x_hi = tl.load(row_x + (base_k + 16 + t) * stride_xk).to(tl.float32)
            acc += (x_lo * q_lo + x_hi * q_hi) * d

        val = tl.sum(acc, axis=0)
        if HAS_BIAS:
            val += tl.load(Bias_ptr + n).to(tl.float32)
        tl.store(Out_ptr + m * stride_om + n * stride_on, val.to(Out_ptr.dtype.element_ty))

    @triton.jit
    def _ggml_q4_k_gemv_kernel(
        X_ptr,
        Packed_ptr,
        Bias_ptr,
        Out_ptr,
        N,
        K,
        num_blocks_per_row,
        stride_xm,
        stride_xk,
        stride_pn,
        stride_om,
        stride_on,
        HAS_BIAS: tl.constexpr,
    ):
        """Fused Q4_K GEMV directly on packed ``[N, (K // 256) * 144]`` uint8 bytes."""
        n = tl.program_id(0)
        m = tl.program_id(1)
        if n >= N:
            return

        t = tl.arange(0, 32)
        acc = tl.zeros((32,), dtype=tl.float32)
        row_p = Packed_ptr + n * stride_pn
        row_x = X_ptr + m * stride_xm

        for b in range(0, num_blocks_per_row):
            blk = row_p + b * 144
            d = _load_f16_le(blk)
            dmin = _load_f16_le(blk + 2)

            s0 = tl.load(blk + 4).to(tl.int32)
            s1 = tl.load(blk + 5).to(tl.int32)
            s2 = tl.load(blk + 6).to(tl.int32)
            s3 = tl.load(blk + 7).to(tl.int32)
            s4 = tl.load(blk + 8).to(tl.int32)
            s5 = tl.load(blk + 9).to(tl.int32)
            s6 = tl.load(blk + 10).to(tl.int32)
            s7 = tl.load(blk + 11).to(tl.int32)
            s8 = tl.load(blk + 12).to(tl.int32)
            s9 = tl.load(blk + 13).to(tl.int32)
            s10 = tl.load(blk + 14).to(tl.int32)
            s11 = tl.load(blk + 15).to(tl.int32)

            # Match _unpack_scale_min_k4_torch exactly
            sc0 = (s0 & 63).to(tl.float32) * d
            mn0 = (s4 & 63).to(tl.float32) * dmin
            sc1 = (s1 & 63).to(tl.float32) * d
            mn1 = (s5 & 63).to(tl.float32) * dmin
            sc2 = (s2 & 63).to(tl.float32) * d
            mn2 = (s6 & 63).to(tl.float32) * dmin
            sc3 = (s3 & 63).to(tl.float32) * d
            mn3 = (s7 & 63).to(tl.float32) * dmin

            sc4 = ((s8 & 0x0F) | ((s0 >> 6) << 4)).to(tl.float32) * d
            mn4 = ((s8 >> 4) | ((s4 >> 6) << 4)).to(tl.float32) * dmin
            sc5 = ((s9 & 0x0F) | ((s1 >> 6) << 4)).to(tl.float32) * d
            mn5 = ((s9 >> 4) | ((s5 >> 6) << 4)).to(tl.float32) * dmin
            sc6 = ((s10 & 0x0F) | ((s2 >> 6) << 4)).to(tl.float32) * d
            mn6 = ((s10 >> 4) | ((s6 >> 6) << 4)).to(tl.float32) * dmin
            sc7 = ((s11 & 0x0F) | ((s3 >> 6) << 4)).to(tl.float32) * d
            mn7 = ((s11 >> 4) | ((s7 >> 6) << 4)).to(tl.float32) * dmin

            base_k = b * 256
            qs_base = blk + 16

            # Group 0 (sub-blocks 0, 1)
            q = tl.load(qs_base + t).to(tl.int32)
            x_lo = tl.load(row_x + (base_k + t) * stride_xk).to(tl.float32)
            x_hi = tl.load(row_x + (base_k + 32 + t) * stride_xk).to(tl.float32)
            acc += x_lo * ((q & 0x0F).to(tl.float32) * sc0 - mn0)
            acc += x_hi * (((q >> 4) & 0x0F).to(tl.float32) * sc1 - mn1)

            # Group 1 (sub-blocks 2, 3)
            q = tl.load(qs_base + 32 + t).to(tl.int32)
            x_lo = tl.load(row_x + (base_k + 64 + t) * stride_xk).to(tl.float32)
            x_hi = tl.load(row_x + (base_k + 96 + t) * stride_xk).to(tl.float32)
            acc += x_lo * ((q & 0x0F).to(tl.float32) * sc2 - mn2)
            acc += x_hi * (((q >> 4) & 0x0F).to(tl.float32) * sc3 - mn3)

            # Group 2 (sub-blocks 4, 5)
            q = tl.load(qs_base + 64 + t).to(tl.int32)
            x_lo = tl.load(row_x + (base_k + 128 + t) * stride_xk).to(tl.float32)
            x_hi = tl.load(row_x + (base_k + 160 + t) * stride_xk).to(tl.float32)
            acc += x_lo * ((q & 0x0F).to(tl.float32) * sc4 - mn4)
            acc += x_hi * (((q >> 4) & 0x0F).to(tl.float32) * sc5 - mn5)

            # Group 3 (sub-blocks 6, 7)
            q = tl.load(qs_base + 96 + t).to(tl.int32)
            x_lo = tl.load(row_x + (base_k + 192 + t) * stride_xk).to(tl.float32)
            x_hi = tl.load(row_x + (base_k + 224 + t) * stride_xk).to(tl.float32)
            acc += x_lo * ((q & 0x0F).to(tl.float32) * sc6 - mn6)
            acc += x_hi * (((q >> 4) & 0x0F).to(tl.float32) * sc7 - mn7)

        val = tl.sum(acc, axis=0)
        if HAS_BIAS:
            val += tl.load(Bias_ptr + n).to(tl.float32)
        tl.store(Out_ptr + m * stride_om + n * stride_on, val.to(Out_ptr.dtype.element_ty))


def _dequantize_ggml_rows_chunk(
    packed_rows: torch.Tensor,
    ggml_type: int,
    in_features: int,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize packed GGML rows ``[N_chunk, row_bytes]`` into ``[N_chunk, in_features]``."""
    from lucid_machines.runtime.gguf_loader import _dequantize_ggml_torch_chunk

    blk_elems, blk_bytes = GGML_TRITON_BLOCK_META[ggml_type]
    n_rows = packed_rows.size(0)
    blocks = packed_rows.contiguous().view(-1, blk_bytes)
    deq = _dequantize_ggml_torch_chunk(blocks, ggml_type, target_dtype)
    return deq.view(n_rows, in_features)


def ggml_gemv(
    x_2d: torch.Tensor,
    packed_weight: torch.Tensor,
    ggml_type: int,
    in_features: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run fused Triton GEMV directly over packed GGML ``[N, row_bytes]`` weights."""
    if not is_ggml_triton_supported(ggml_type):
        raise ValueError(f"Unsupported ggml_type for ggml_gemv: {ggml_type}")

    blk_elems, blk_bytes = GGML_TRITON_BLOCK_META[ggml_type]
    if in_features % blk_elems != 0:
        raise ValueError(f"in_features={in_features} must be divisible by {blk_elems} for ggml_type={ggml_type}")

    m, k = x_2d.shape
    n = packed_weight.size(0)
    num_blocks = k // blk_elems
    expected_row_bytes = num_blocks * blk_bytes
    if packed_weight.size(1) != expected_row_bytes:
        raise ValueError(
            f"packed_weight row bytes mismatch: expected {expected_row_bytes}, got {packed_weight.size(1)}"
        )

    if not (is_turbo_mode_enabled() and is_triton_available() and x_2d.is_cuda and packed_weight.is_cuda):
        w = _dequantize_ggml_rows_chunk(packed_weight, ggml_type, k, x_2d.dtype)
        return F.linear(x_2d, w, bias.to(dtype=x_2d.dtype) if bias is not None else None)

    x_c = x_2d.contiguous()
    p_c = packed_weight.contiguous()
    out = torch.empty((m, n), device=x_2d.device, dtype=x_2d.dtype)
    has_bias = bias is not None
    bias_arg = bias.contiguous() if has_bias else out
    grid = (n, m)

    if ggml_type == GGML_Q8_0:
        _ggml_q8_0_gemv_kernel[grid](
            x_c,
            p_c,
            bias_arg,
            out,
            n,
            k,
            num_blocks,
            x_c.stride(0),
            x_c.stride(1),
            p_c.stride(0),
            out.stride(0),
            out.stride(1),
            HAS_BIAS=has_bias,
            num_warps=1,
        )
    elif ggml_type == GGML_Q4_0:
        _ggml_q4_0_gemv_kernel[grid](
            x_c,
            p_c,
            bias_arg,
            out,
            n,
            k,
            num_blocks,
            x_c.stride(0),
            x_c.stride(1),
            p_c.stride(0),
            out.stride(0),
            out.stride(1),
            HAS_BIAS=has_bias,
            num_warps=1,
        )
    else:
        _ggml_q4_k_gemv_kernel[grid](
            x_c,
            p_c,
            bias_arg,
            out,
            n,
            k,
            num_blocks,
            x_c.stride(0),
            x_c.stride(1),
            p_c.stride(0),
            out.stride(0),
            out.stride(1),
            HAS_BIAS=has_bias,
            num_warps=1,
        )
    return out


def ggml_linear(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    ggml_type: int,
    in_features: int,
    bias: torch.Tensor | None = None,
    *,
    triton_max_m: int = 8,
    prefill_row_chunk: int = 1024,
) -> torch.Tensor:
    """Execute linear projection directly over packed GGML bytes.

    Uses fused Triton GEMV on CUDA for ``M <= triton_max_m``; otherwise uses bounded-VRAM
    chunked dequantization + ``F.linear``.
    """
    orig_shape = x.shape
    k = orig_shape[-1]
    n = packed_weight.size(0)
    x_2d = x.reshape(-1, k)
    m = x_2d.size(0)
    if m == 0:
        return torch.empty((*orig_shape[:-1], n), device=x.device, dtype=x.dtype)

    if (
        m <= triton_max_m
        and is_turbo_mode_enabled()
        and is_triton_available()
        and x_2d.is_cuda
        and packed_weight.is_cuda
        and is_ggml_triton_supported(ggml_type)
    ):
        return ggml_gemv(x_2d, packed_weight, ggml_type, k, bias=bias).reshape(*orig_shape[:-1], n)

    if n <= prefill_row_chunk:
        w = _dequantize_ggml_rows_chunk(packed_weight, ggml_type, k, x.dtype)
        return F.linear(x_2d, w, bias.to(dtype=x.dtype) if bias is not None else None).reshape(*orig_shape[:-1], n)

    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    bias_cast = bias.to(dtype=x.dtype) if bias is not None else None
    for n0 in range(0, n, prefill_row_chunk):
        n1 = min(n0 + prefill_row_chunk, n)
        w_chunk = _dequantize_ggml_rows_chunk(packed_weight[n0:n1], ggml_type, k, x.dtype)
        b_chunk = bias_cast[n0:n1] if bias_cast is not None else None
        out[:, n0:n1] = F.linear(x_2d, w_chunk, b_chunk)
        del w_chunk
    return out.reshape(*orig_shape[:-1], n)


class GGMLQuantLinear(nn.Module):
    """Linear layer retaining raw packed GGML quantization bytes directly in GPU/CPU memory."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        ggml_type: int,
        *,
        bias: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if not is_ggml_triton_supported(ggml_type):
            raise ValueError(f"Unsupported ggml_type for GGMLQuantLinear: {ggml_type}")
        blk_elems, blk_bytes = GGML_TRITON_BLOCK_META[ggml_type]
        if in_features % blk_elems != 0:
            raise ValueError(f"in_features={in_features} must be divisible by {blk_elems} for ggml_type={ggml_type}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.ggml_type = int(ggml_type)
        self.dtype = dtype
        row_bytes = (self.in_features // blk_elems) * blk_bytes
        self.register_buffer("packed_weight", torch.zeros((self.out_features, row_bytes), dtype=torch.uint8))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features, dtype=dtype), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @classmethod
    def empty_skeleton(
        cls,
        in_features: int,
        out_features: int,
        ggml_type: int,
        *,
        bias: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> GGMLQuantLinear:
        """Create an unallocated placeholder for zero-RAM GGUF streaming into packed buffers."""
        if not is_ggml_triton_supported(ggml_type):
            raise ValueError(f"Unsupported ggml_type for GGMLQuantLinear: {ggml_type}")
        blk_elems, _ = GGML_TRITON_BLOCK_META[ggml_type]
        if in_features % blk_elems != 0:
            raise ValueError(f"in_features={in_features} must be divisible by {blk_elems} for ggml_type={ggml_type}")
        mod = cls.__new__(cls)
        nn.Module.__init__(mod)
        mod.in_features = int(in_features)
        mod.out_features = int(out_features)
        mod.ggml_type = int(ggml_type)
        mod.dtype = dtype
        mod.register_buffer("packed_weight", torch.empty(0, dtype=torch.uint8))
        if bias:
            mod.register_parameter("bias", nn.Parameter(torch.empty(0, dtype=dtype), requires_grad=False))
        else:
            mod.register_parameter("bias", None)
        return mod

    def set_packed_bytes(
        self,
        raw_bytes: bytes | bytearray | memoryview | np.ndarray | torch.Tensor,
        *,
        device: torch.device | None = None,
    ) -> None:
        """Populate ``packed_weight`` from raw GGML bytes without dequantizing."""
        blk_elems, blk_bytes = GGML_TRITON_BLOCK_META[self.ggml_type]
        row_bytes = (self.in_features // blk_elems) * blk_bytes
        expected = self.out_features * row_bytes
        if isinstance(raw_bytes, torch.Tensor):
            t = raw_bytes.to(dtype=torch.uint8).reshape(self.out_features, row_bytes)
        else:
            arr = np.frombuffer(raw_bytes, dtype=np.uint8, count=expected)
            t = torch.from_numpy(np.array(arr, copy=True)).reshape(self.out_features, row_bytes)
        if device is not None:
            t = t.to(device=device, non_blocking=False)
        self.packed_weight = t.contiguous()

    @property
    def weight(self) -> torch.Tensor:
        return _dequantize_ggml_rows_chunk(self.packed_weight, self.ggml_type, self.in_features, self.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ggml_linear(x, self.packed_weight, self.ggml_type, self.in_features, bias=self.bias)

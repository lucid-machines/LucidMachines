"""Fused Triton GEMV kernels operating directly on packed raw GGML quantization bytes.

Supports zero-dequant-materialization decode inference for:
- ``Q4_0`` (ggml_type=2):  32 elements / 18 bytes per block
- ``Q8_0`` (ggml_type=8):  32 elements / 34 bytes per block
- ``Q4_K`` (ggml_type=12): 256 elements / 144 bytes per block
- ``Q5_K`` (ggml_type=13): 256 elements / 176 bytes per block
- ``Q6_K`` (ggml_type=14): 256 elements / 210 bytes per block

Block unpacking formulas match ``lucid_machines.runtime.gguf_loader._dequantize_ggml_torch_chunk``
bit-for-bit. On CUDA for small batch/decode (``M <= 8``), ``GGMLQuantLinear`` runs fused Triton
GEMV directly over packed ``uint8`` weights without allocating a full BF16/FP16 weight tensor.
For prefill (``M > 8``), when VRAM headroom comfortably holds a single layer weight buffer,
it dequantizes the entire layer in one vectorized pass and executes a single ``F.linear`` call;
otherwise it falls back to bounded-VRAM row chunking.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dispatcher import is_triton_available, is_turbo_mode_enabled

GGML_Q4_0 = 2
GGML_Q8_0 = 8
GGML_Q3_K = 11
GGML_Q4_K = 12
GGML_Q5_K = 13
GGML_Q6_K = 14
GGML_IQ4_XS = 23

GGML_TRITON_BLOCK_META: dict[int, tuple[int, int]] = {
    GGML_Q4_0: (32, 18),
    GGML_Q8_0: (32, 34),
    GGML_Q3_K: (256, 110),
    GGML_Q4_K: (256, 144),
    GGML_Q5_K: (256, 176),
    GGML_Q6_K: (256, 210),
    GGML_IQ4_XS: (256, 136),
}

_FREE_VRAM_CACHE: dict[int, tuple[int, int]] = {}
_FREE_VRAM_REFRESH_EVERY = 64


def _get_cached_free_vram(device: torch.device) -> int:
    """Throttle ``torch.cuda.mem_get_info`` driver queries across consecutive layer prefill calls."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    entry = _FREE_VRAM_CACHE.get(idx)
    if entry is not None and entry[0] < _FREE_VRAM_REFRESH_EVERY:
        _FREE_VRAM_CACHE[idx] = (entry[0] + 1, entry[1])
        return entry[1]
    try:
        free_bytes = int(torch.cuda.mem_get_info(device)[0])
    except Exception:
        free_bytes = 0
    _FREE_VRAM_CACHE[idx] = (1, free_bytes)
    return free_bytes


def is_ggml_triton_supported(ggml_type: int) -> bool:
    """Return True if ``ggml_type`` has a fused Triton GEMV kernel."""
    return int(ggml_type) in GGML_TRITON_BLOCK_META


if is_triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _load_u16_le(ptr):
        """Load a little-endian uint16 scalar from a uint8 pointer."""
        lo = tl.load(ptr).to(tl.uint32)
        hi = tl.load(ptr + 1).to(tl.uint32)
        return lo | (hi << 8)

    @triton.jit
    def _load_f16_le(ptr):
        """Load a little-endian float16 scalar from a uint8 pointer as float32."""
        return _load_u16_le(ptr).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)

    @triton.jit
    def _load_u32_le(ptr):
        """Load a little-endian uint32 scalar from 4 bytes via two u16 loads (unaligned-safe)."""
        lo = _load_u16_le(ptr)
        hi = _load_u16_le(ptr + 2)
        return lo | (hi << 16)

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
    def _unpack_k4_scales_mins(scales_ptr, d, dmin):
        """Unpack 12-byte Q4_K / Q5_K scale+min header using 3 packed u32 loads."""
        w0 = _load_u32_le(scales_ptr)
        w1 = _load_u32_le(scales_ptr + 4)
        w2 = _load_u32_le(scales_ptr + 8)

        s0 = (w0 & 0xFF).to(tl.int32)
        s1 = ((w0 >> 8) & 0xFF).to(tl.int32)
        s2 = ((w0 >> 16) & 0xFF).to(tl.int32)
        s3 = ((w0 >> 24) & 0xFF).to(tl.int32)
        s4 = (w1 & 0xFF).to(tl.int32)
        s5 = ((w1 >> 8) & 0xFF).to(tl.int32)
        s6 = ((w1 >> 16) & 0xFF).to(tl.int32)
        s7 = ((w1 >> 24) & 0xFF).to(tl.int32)
        s8 = (w2 & 0xFF).to(tl.int32)
        s9 = ((w2 >> 8) & 0xFF).to(tl.int32)
        s10 = ((w2 >> 16) & 0xFF).to(tl.int32)
        s11 = ((w2 >> 24) & 0xFF).to(tl.int32)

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
        return sc0, mn0, sc1, mn1, sc2, mn2, sc3, mn3, sc4, mn4, sc5, mn5, sc6, mn6, sc7, mn7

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
            dm = _load_u32_le(blk)
            d = (dm & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            dmin = ((dm >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            sc0, mn0, sc1, mn1, sc2, mn2, sc3, mn3, sc4, mn4, sc5, mn5, sc6, mn6, sc7, mn7 = _unpack_k4_scales_mins(
                blk + 4, d, dmin
            )

            base_k = b * 256
            qs_base = blk + 16

            q = tl.load(qs_base + t).to(tl.int32)
            acc += tl.load(row_x + (base_k + t) * stride_xk).to(tl.float32) * ((q & 0x0F).to(tl.float32) * sc0 - mn0)
            acc += tl.load(row_x + (base_k + 32 + t) * stride_xk).to(tl.float32) * (
                ((q >> 4) & 0x0F).to(tl.float32) * sc1 - mn1
            )

            q = tl.load(qs_base + 32 + t).to(tl.int32)
            acc += tl.load(row_x + (base_k + 64 + t) * stride_xk).to(tl.float32) * (
                (q & 0x0F).to(tl.float32) * sc2 - mn2
            )
            acc += tl.load(row_x + (base_k + 96 + t) * stride_xk).to(tl.float32) * (
                ((q >> 4) & 0x0F).to(tl.float32) * sc3 - mn3
            )

            q = tl.load(qs_base + 64 + t).to(tl.int32)
            acc += tl.load(row_x + (base_k + 128 + t) * stride_xk).to(tl.float32) * (
                (q & 0x0F).to(tl.float32) * sc4 - mn4
            )
            acc += tl.load(row_x + (base_k + 160 + t) * stride_xk).to(tl.float32) * (
                ((q >> 4) & 0x0F).to(tl.float32) * sc5 - mn5
            )

            q = tl.load(qs_base + 96 + t).to(tl.int32)
            acc += tl.load(row_x + (base_k + 192 + t) * stride_xk).to(tl.float32) * (
                (q & 0x0F).to(tl.float32) * sc6 - mn6
            )
            acc += tl.load(row_x + (base_k + 224 + t) * stride_xk).to(tl.float32) * (
                ((q >> 4) & 0x0F).to(tl.float32) * sc7 - mn7
            )

        val = tl.sum(acc, axis=0)
        if HAS_BIAS:
            val += tl.load(Bias_ptr + n).to(tl.float32)
        tl.store(Out_ptr + m * stride_om + n * stride_on, val.to(Out_ptr.dtype.element_ty))

    @triton.jit
    def _ggml_q5_k_gemv_kernel(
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
        """Fused Q5_K GEMV directly on packed ``[N, (K // 256) * 176]`` uint8 bytes."""
        n = tl.program_id(0)
        m = tl.program_id(1)
        if n >= N:
            return

        t = tl.arange(0, 32)
        acc = tl.zeros((32,), dtype=tl.float32)
        row_p = Packed_ptr + n * stride_pn
        row_x = X_ptr + m * stride_xm

        for b in range(0, num_blocks_per_row):
            blk = row_p + b * 176
            dm = _load_u32_le(blk)
            d = (dm & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            dmin = ((dm >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            sc0, mn0, sc1, mn1, sc2, mn2, sc3, mn3, sc4, mn4, sc5, mn5, sc6, mn6, sc7, mn7 = _unpack_k4_scales_mins(
                blk + 4, d, dmin
            )
            qh = tl.load(blk + 16 + t).to(tl.int32)
            qs_base = blk + 48
            base_k = b * 256

            q = tl.load(qs_base + t).to(tl.int32)
            q_lo = (q & 0x0F) | (((qh >> 0) & 1) << 4)
            q_hi = ((q >> 4) & 0x0F) | (((qh >> 1) & 1) << 4)
            acc += tl.load(row_x + (base_k + t) * stride_xk).to(tl.float32) * (q_lo.to(tl.float32) * sc0 - mn0)
            acc += tl.load(row_x + (base_k + 32 + t) * stride_xk).to(tl.float32) * (q_hi.to(tl.float32) * sc1 - mn1)

            q = tl.load(qs_base + 32 + t).to(tl.int32)
            q_lo = (q & 0x0F) | (((qh >> 2) & 1) << 4)
            q_hi = ((q >> 4) & 0x0F) | (((qh >> 3) & 1) << 4)
            acc += tl.load(row_x + (base_k + 64 + t) * stride_xk).to(tl.float32) * (q_lo.to(tl.float32) * sc2 - mn2)
            acc += tl.load(row_x + (base_k + 96 + t) * stride_xk).to(tl.float32) * (q_hi.to(tl.float32) * sc3 - mn3)

            q = tl.load(qs_base + 64 + t).to(tl.int32)
            q_lo = (q & 0x0F) | (((qh >> 4) & 1) << 4)
            q_hi = ((q >> 4) & 0x0F) | (((qh >> 5) & 1) << 4)
            acc += tl.load(row_x + (base_k + 128 + t) * stride_xk).to(tl.float32) * (q_lo.to(tl.float32) * sc4 - mn4)
            acc += tl.load(row_x + (base_k + 160 + t) * stride_xk).to(tl.float32) * (q_hi.to(tl.float32) * sc5 - mn5)

            q = tl.load(qs_base + 96 + t).to(tl.int32)
            q_lo = (q & 0x0F) | (((qh >> 6) & 1) << 4)
            q_hi = ((q >> 4) & 0x0F) | (((qh >> 7) & 1) << 4)
            acc += tl.load(row_x + (base_k + 192 + t) * stride_xk).to(tl.float32) * (q_lo.to(tl.float32) * sc6 - mn6)
            acc += tl.load(row_x + (base_k + 224 + t) * stride_xk).to(tl.float32) * (q_hi.to(tl.float32) * sc7 - mn7)

        val = tl.sum(acc, axis=0)
        if HAS_BIAS:
            val += tl.load(Bias_ptr + n).to(tl.float32)
        tl.store(Out_ptr + m * stride_om + n * stride_on, val.to(Out_ptr.dtype.element_ty))

    @triton.jit
    def _ggml_q6_k_gemv_kernel(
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
        """Fused Q6_K GEMV directly on packed ``[N, (K // 256) * 210]`` uint8 bytes.

        Matches ``gguf_loader._dequantize_ggml_torch_chunk`` (``ql[2,2,32]``, ``qh[2,32]``,
        ``scales[2,4,2,1]`` int8, ``d`` f16) bit-for-bit.
        """
        n = tl.program_id(0)
        m = tl.program_id(1)
        if n >= N:
            return

        t = tl.arange(0, 32)
        is_hi = (t >= 16)
        acc = tl.zeros((32,), dtype=tl.float32)
        row_p = Packed_ptr + n * stride_pn
        row_x = X_ptr + m * stride_xm

        for b in range(0, num_blocks_per_row):
            blk = row_p + b * 210
            d = _load_f16_le(blk + 208)
            base_k = b * 256

            for half in tl.static_range(0, 2):
                ql_off = blk + half * 64
                qh_val = tl.load(blk + 128 + half * 32 + t).to(tl.int32)
                ql0 = tl.load(ql_off + t).to(tl.int32)
                ql1 = tl.load(ql_off + 32 + t).to(tl.int32)
                sc_base = blk + 192 + half * 8
                s0 = tl.load(sc_base + 0).to(tl.int8, bitcast=True).to(tl.float32) * d
                s1 = tl.load(sc_base + 1).to(tl.int8, bitcast=True).to(tl.float32) * d
                s2 = tl.load(sc_base + 2).to(tl.int8, bitcast=True).to(tl.float32) * d
                s3 = tl.load(sc_base + 3).to(tl.int8, bitcast=True).to(tl.float32) * d
                s4 = tl.load(sc_base + 4).to(tl.int8, bitcast=True).to(tl.float32) * d
                s5 = tl.load(sc_base + 5).to(tl.int8, bitcast=True).to(tl.float32) * d
                s6 = tl.load(sc_base + 6).to(tl.int8, bitcast=True).to(tl.float32) * d
                s7 = tl.load(sc_base + 7).to(tl.int8, bitcast=True).to(tl.float32) * d

                q1 = (((ql0 & 0x0F) | (((qh_val >> 0) & 3) << 4)) - 32).to(tl.float32)
                q2 = (((ql1 & 0x0F) | (((qh_val >> 2) & 3) << 4)) - 32).to(tl.float32)
                q3 = ((((ql0 >> 4) & 0x0F) | (((qh_val >> 4) & 3) << 4)) - 32).to(tl.float32)
                q4 = ((((ql1 >> 4) & 0x0F) | (((qh_val >> 6) & 3) << 4)) - 32).to(tl.float32)

                h_k = base_k + half * 128
                acc += tl.load(row_x + (h_k + 0 + t) * stride_xk).to(tl.float32) * (q1 * tl.where(is_hi, s1, s0))
                acc += tl.load(row_x + (h_k + 32 + t) * stride_xk).to(tl.float32) * (q2 * tl.where(is_hi, s3, s2))
                acc += tl.load(row_x + (h_k + 64 + t) * stride_xk).to(tl.float32) * (q3 * tl.where(is_hi, s5, s4))
                acc += tl.load(row_x + (h_k + 96 + t) * stride_xk).to(tl.float32) * (q4 * tl.where(is_hi, s7, s6))

        val = tl.sum(acc, axis=0)
        if HAS_BIAS:
            val += tl.load(Bias_ptr + n).to(tl.float32)
        tl.store(Out_ptr + m * stride_om + n * stride_on, val.to(Out_ptr.dtype.element_ty))

    @triton.jit
    def _decode_iq4nl(idx):
        """Decode 4-bit index [0..15] to exact GGML kvalues_iq4nl float32 value in registers."""
        v = tl.where(idx == 0, -127.0, 0.0)
        v = tl.where(idx == 1, -104.0, v)
        v = tl.where(idx == 2, -83.0, v)
        v = tl.where(idx == 3, -65.0, v)
        v = tl.where(idx == 4, -49.0, v)
        v = tl.where(idx == 5, -35.0, v)
        v = tl.where(idx == 6, -22.0, v)
        v = tl.where(idx == 7, -10.0, v)
        v = tl.where(idx == 8, 1.0, v)
        v = tl.where(idx == 9, 13.0, v)
        v = tl.where(idx == 10, 25.0, v)
        v = tl.where(idx == 11, 38.0, v)
        v = tl.where(idx == 12, 53.0, v)
        v = tl.where(idx == 13, 69.0, v)
        v = tl.where(idx == 14, 89.0, v)
        v = tl.where(idx == 15, 113.0, v)
        return v

    @triton.jit
    def _ggml_iq4_xs_gemv_kernel(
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
        """Fused IQ4_XS GEMV directly on packed ``[N, (K // 256) * 136]`` uint8 bytes."""
        n = tl.program_id(0)
        m = tl.program_id(1)
        if n >= N:
            return

        t = tl.arange(0, 16)
        acc = tl.zeros((16,), dtype=tl.float32)
        row_p = Packed_ptr + n * stride_pn
        row_x = X_ptr + m * stride_xm

        for b in range(0, num_blocks_per_row):
            blk = row_p + b * 136
            d = _load_f16_le(blk)
            sh = _load_u16_le(blk + 2).to(tl.int32)
            base_k = b * 256
            for ib in tl.static_range(0, 8):
                sl_byte = tl.load(blk + 4 + (ib // 2)).to(tl.int32)
                low4 = (sl_byte >> (4 * (ib % 2))) & 0x0F
                high2 = (sh >> (2 * ib)) & 3
                dl = d * ((low4 | (high2 << 4)) - 32).to(tl.float32)
                qb = tl.load(blk + 8 + ib * 16 + t).to(tl.int32)
                w_lo = _decode_iq4nl(qb & 0x0F) * dl
                w_hi = _decode_iq4nl((qb >> 4) & 0x0F) * dl
                x_lo = tl.load(row_x + (base_k + ib * 32 + t) * stride_xk).to(tl.float32)
                x_hi = tl.load(row_x + (base_k + ib * 32 + 16 + t) * stride_xk).to(tl.float32)
                acc += w_lo * x_lo + w_hi * x_hi

        val = tl.sum(acc, axis=0)
        if HAS_BIAS:
            val += tl.load(Bias_ptr + n).to(tl.float32)
        tl.store(Out_ptr + m * stride_om + n * stride_on, val.to(Out_ptr.dtype.element_ty))

    @triton.jit
    def _ggml_q3_k_gemv_kernel(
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
        """Fused Q3_K GEMV directly on packed ``[N, (K // 256) * 110]`` uint8 bytes."""
        n = tl.program_id(0)
        m = tl.program_id(1)
        if n >= N:
            return

        t = tl.arange(0, 32)
        acc = tl.zeros((32,), dtype=tl.float32)
        row_p = Packed_ptr + n * stride_pn
        row_x = X_ptr + m * stride_xm

        for b in range(0, num_blocks_per_row):
            blk = row_p + b * 110
            d = _load_f16_le(blk + 108)
            hm = tl.load(blk + t).to(tl.int32)
            base_k = b * 256
            for half in tl.static_range(0, 2):
                qh = tl.load(blk + 32 + half * 32 + t).to(tl.int32)
                for j in tl.static_range(0, 4):
                    low2 = (qh >> (2 * j)) & 3
                    hi_sub = tl.where((hm & (1 << (4 * half + j))) == 0, 4, 0)
                    q_val = (low2 - hi_sub).to(tl.float32)
                    s_idx0 = 8 * half + 2 * j
                    s_idx1 = s_idx0 + 1
                    g0 = s_idx0 // 4
                    o0 = s_idx0 % 4
                    u0 = tl.load(blk + 96 + (o0 if g0 % 2 == 0 else 4 + o0)).to(tl.int32)
                    u2_0 = tl.load(blk + 104 + o0).to(tl.int32)
                    sc0 = (((u0 >> (0 if g0 < 2 else 4)) & 0x0F) | (((u2_0 >> (2 * g0)) & 0x03) << 4) - 32).to(
                        tl.float32
                    )
                    g1 = s_idx1 // 4
                    o1 = s_idx1 % 4
                    u1 = tl.load(blk + 96 + (o1 if g1 % 2 == 0 else 4 + o1)).to(tl.int32)
                    u2_1 = tl.load(blk + 104 + o1).to(tl.int32)
                    sc1 = (((u1 >> (0 if g1 < 2 else 4)) & 0x0F) | (((u2_1 >> (2 * g1)) & 0x03) << 4) - 32).to(
                        tl.float32
                    )
                    sc_vec = tl.where(t < 16, sc0, sc1) * d
                    xk = tl.load(row_x + (base_k + (4 * half + j) * 32 + t) * stride_xk).to(tl.float32)
                    acc += xk * (q_val * sc_vec)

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

    _blk_elems, blk_bytes = GGML_TRITON_BLOCK_META[ggml_type]
    n_rows = packed_rows.size(0)
    p = packed_rows if packed_rows.is_contiguous() else packed_rows.contiguous()
    blocks = p.view(-1, blk_bytes)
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
    k = int(in_features)
    if x_2d.size(-1) != k:
        raise ValueError(f"Input last dim ({x_2d.size(-1)}) does not match in_features={k}")
    if k % blk_elems != 0:
        raise ValueError(f"in_features={k} must be divisible by {blk_elems} for ggml_type={ggml_type}")

    m = x_2d.size(0)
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

    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    p_c = packed_weight if packed_weight.is_contiguous() else packed_weight.contiguous()
    out = torch.empty((m, n), device=x_2d.device, dtype=x_2d.dtype)
    has_bias = bias is not None
    bias_arg = (bias if bias.is_contiguous() else bias.contiguous()) if has_bias else out
    grid = (n, m)

    if ggml_type == GGML_Q8_0:
        kernel = _ggml_q8_0_gemv_kernel
    elif ggml_type == GGML_Q4_0:
        kernel = _ggml_q4_0_gemv_kernel
    elif ggml_type == GGML_Q3_K:
        kernel = _ggml_q3_k_gemv_kernel
    elif ggml_type == GGML_Q4_K:
        kernel = _ggml_q4_k_gemv_kernel
    elif ggml_type == GGML_Q5_K:
        kernel = _ggml_q5_k_gemv_kernel
    elif ggml_type == GGML_IQ4_XS:
        kernel = _ggml_iq4_xs_gemv_kernel
    else:
        kernel = _ggml_q6_k_gemv_kernel

    kernel[grid](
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

    Uses fused Triton GEMV on CUDA for ``M <= triton_max_m``. For prefill (``M > triton_max_m``),
    uses single-pass full-layer GPU dequantization + cuBLAS ``F.linear`` whenever VRAM headroom
    comfortably fits the transient weight buffer, falling back to bounded row-chunking otherwise.
    """
    orig_shape = x.shape
    k = int(in_features)
    if orig_shape[-1] != k:
        raise ValueError(f"Input last dim ({orig_shape[-1]}) does not match in_features={k}")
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

    # Single-pass full-layer dequant + cuBLAS GEMM when transient buffer fits comfortably
    full_w_bytes = n * k * x.element_size()
    use_single_pass = n <= prefill_row_chunk
    if not use_single_pass and x_2d.is_cuda:
        use_single_pass = _get_cached_free_vram(x_2d.device) > full_w_bytes * 4

    bias_cast = bias.to(dtype=x.dtype) if bias is not None else None
    if use_single_pass:
        w = _dequantize_ggml_rows_chunk(packed_weight, ggml_type, k, x.dtype)
        return F.linear(x_2d, w, bias_cast).reshape(*orig_shape[:-1], n)

    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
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

"""Fused & In-Place Rotary Position Embedding (RoPE) kernel with full GQA support.

Supports both MHA (``H_q == H_kv``) and GQA (``H_q != H_kv``), single-input backward
gradients, and clean ``cos``/``sin`` shape broadcasting.
"""

from __future__ import annotations

import torch

from .dispatcher import is_triton_available, is_turbo_mode_enabled

if is_triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _rope_single_kernel(
        X,
        Cos,
        Sin,
        stride_xb,
        stride_xh,
        stride_xt,
        stride_xd,
        stride_cost,
        stride_sint,
        H,
        T,
        D,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Apply RoPE in-place to a single ``[B, H, T, D]`` tensor (supports GQA / single-grad bwd)."""
        pid_bh = tl.program_id(0)
        t_idx = tl.program_id(1)
        b_idx = pid_bh // H
        h_idx = pid_bh % H

        half_d = D // 2
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < half_d

        base = X + b_idx * stride_xb + h_idx * stride_xh + t_idx * stride_xt
        x1_ptr = base + cols * stride_xd
        x2_ptr = base + (cols + half_d) * stride_xd
        cos_v = tl.load(Cos + t_idx * stride_cost + cols, mask=mask, other=0.0).to(tl.float32)
        sin_v = tl.load(Sin + t_idx * stride_sint + cols, mask=mask, other=0.0).to(tl.float32)

        x1 = tl.load(x1_ptr, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x2_ptr, mask=mask, other=0.0).to(tl.float32)
        tl.store(x1_ptr, (x1 * cos_v - x2 * sin_v).to(X.dtype.element_ty), mask=mask)
        tl.store(x2_ptr, (x1 * sin_v + x2 * cos_v).to(X.dtype.element_ty), mask=mask)

    @triton.jit
    def _rope_kernel(
        Q,
        K,
        Cos,
        Sin,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_cost,
        stride_cosd,
        stride_sint,
        stride_sind,
        Hq,
        Hkv,
        T,
        D,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Fused Q+K RoPE kernel supporting both MHA (``Hq == Hkv``) and GQA (``Hq > Hkv``)."""
        pid_bh = tl.program_id(0)
        t_idx = tl.program_id(1)

        b_idx = pid_bh // Hq
        hq_idx = pid_bh % Hq

        half_d = D // 2
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < half_d

        cos_v = tl.load(Cos + t_idx * stride_cost + cols * stride_cosd, mask=mask, other=0.0).to(tl.float32)
        sin_v = tl.load(Sin + t_idx * stride_sint + cols * stride_sind, mask=mask, other=0.0).to(tl.float32)

        q_base = Q + b_idx * stride_qb + hq_idx * stride_qh + t_idx * stride_qt
        q1_ptr = q_base + cols * stride_qd
        q2_ptr = q_base + (cols + half_d) * stride_qd
        q1 = tl.load(q1_ptr, mask=mask, other=0.0).to(tl.float32)
        q2 = tl.load(q2_ptr, mask=mask, other=0.0).to(tl.float32)
        tl.store(q1_ptr, (q1 * cos_v - q2 * sin_v).to(Q.dtype.element_ty), mask=mask)
        tl.store(q2_ptr, (q1 * sin_v + q2 * cos_v).to(Q.dtype.element_ty), mask=mask)

        if hq_idx < Hkv:
            k_base = K + b_idx * stride_kb + hq_idx * stride_kh + t_idx * stride_kt
            k1_ptr = k_base + cols * stride_kd
            k2_ptr = k_base + (cols + half_d) * stride_kd
            k1 = tl.load(k1_ptr, mask=mask, other=0.0).to(tl.float32)
            k2 = tl.load(k2_ptr, mask=mask, other=0.0).to(tl.float32)
            tl.store(k1_ptr, (k1 * cos_v - k2 * sin_v).to(K.dtype.element_ty), mask=mask)
            tl.store(k2_ptr, (k1 * sin_v + k2 * cos_v).to(K.dtype.element_ty), mask=mask)

    class _FastRoPEFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            B, Hq, T, D = q.shape
            Hkv = k.size(1)
            half_d = D // 2
            cos_2d = cos.reshape(-1, cos.size(-1)).contiguous()
            sin_2d = sin.reshape(-1, sin.size(-1)).contiguous()
            out_q = q.clone()
            out_k = k.clone()
            BLOCK_SIZE = triton.next_power_of_2(half_d)
            if Hq >= Hkv:
                _rope_kernel[(B * Hq, T)](
                    out_q,
                    out_k,
                    cos_2d,
                    sin_2d,
                    out_q.stride(0),
                    out_q.stride(1),
                    out_q.stride(2),
                    out_q.stride(3),
                    out_k.stride(0),
                    out_k.stride(1),
                    out_k.stride(2),
                    out_k.stride(3),
                    cos_2d.stride(0),
                    cos_2d.stride(1),
                    sin_2d.stride(0),
                    sin_2d.stride(1),
                    Hq,
                    Hkv,
                    T,
                    D,
                    BLOCK_SIZE=BLOCK_SIZE,
                )
            else:
                _rope_single_kernel[(B * Hq, T)](
                    out_q, cos_2d, sin_2d,
                    out_q.stride(0), out_q.stride(1), out_q.stride(2), out_q.stride(3),
                    cos_2d.stride(0), sin_2d.stride(0), Hq, T, D, BLOCK_SIZE=BLOCK_SIZE,
                )
                _rope_single_kernel[(B * Hkv, T)](
                    out_k, cos_2d, sin_2d,
                    out_k.stride(0), out_k.stride(1), out_k.stride(2), out_k.stride(3),
                    cos_2d.stride(0), sin_2d.stride(0), Hkv, T, D, BLOCK_SIZE=BLOCK_SIZE,
                )
            ctx.save_for_backward(cos_2d, sin_2d)
            ctx.dims = (B, Hq, Hkv, T, D)
            return out_q, out_k

        @staticmethod
        def backward(
            ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None
        ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
            cos_2d, sin_2d = ctx.saved_tensors
            B, Hq, Hkv, T, D = ctx.dims
            half_d = D // 2
            neg_sin = -sin_2d
            out_gq = grad_q.clone() if grad_q is not None else None
            out_gk = grad_k.clone() if grad_k is not None else None
            BLOCK_SIZE = triton.next_power_of_2(half_d)
            if out_gq is not None and out_gk is not None and Hq >= Hkv:
                _rope_kernel[(B * Hq, T)](
                    out_gq,
                    out_gk,
                    cos_2d,
                    neg_sin,
                    out_gq.stride(0),
                    out_gq.stride(1),
                    out_gq.stride(2),
                    out_gq.stride(3),
                    out_gk.stride(0),
                    out_gk.stride(1),
                    out_gk.stride(2),
                    out_gk.stride(3),
                    cos_2d.stride(0),
                    cos_2d.stride(1),
                    neg_sin.stride(0),
                    neg_sin.stride(1),
                    Hq,
                    Hkv,
                    T,
                    D,
                    BLOCK_SIZE=BLOCK_SIZE,
                )
            else:
                if out_gq is not None:
                    _rope_single_kernel[(B * Hq, T)](
                        out_gq, cos_2d, neg_sin,
                        out_gq.stride(0), out_gq.stride(1), out_gq.stride(2), out_gq.stride(3),
                        cos_2d.stride(0), neg_sin.stride(0), Hq, T, D, BLOCK_SIZE=BLOCK_SIZE,
                    )
                if out_gk is not None:
                    _rope_single_kernel[(B * Hkv, T)](
                        out_gk, cos_2d, neg_sin,
                        out_gk.stride(0), out_gk.stride(1), out_gk.stride(2), out_gk.stride(3),
                        cos_2d.stride(0), neg_sin.stride(0), Hkv, T, D, BLOCK_SIZE=BLOCK_SIZE,
                    )
            return out_gq, out_gk, None, None


def fast_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies rotary position embeddings using fused Triton (MHA + GQA) or vectorized PyTorch."""
    if (
        is_turbo_mode_enabled()
        and is_triton_available()
        and q.is_cuda
        and k.is_cuda
        and q.dim() == 4
        and k.dim() == 4
        and q.size(0) == k.size(0)
        and q.size(2) == k.size(2)
        and q.size(3) == k.size(3)
        and cos.dim() >= 2
        and sin.dim() >= 2
    ):
        try:
            _B, _Hq, T, D = q.shape
            half_d = D // 2
            cos_2d = cos.reshape(-1, cos.size(-1))
            sin_2d = sin.reshape(-1, sin.size(-1))
            if cos_2d.size(0) >= T and cos_2d.size(1) >= half_d and sin_2d.size(0) >= T and sin_2d.size(1) >= half_d:
                return _FastRoPEFunction.apply(q, k, cos, sin)
        except Exception as exc:
            if type(exc).__name__ == "_StopRecomputationError":
                raise

    # Vectorized PyTorch Fast Execution Fallback
    cos = cos.to(dtype=q.dtype, device=q.device)
    sin = sin.to(dtype=q.dtype, device=q.device)

    # Align [D] -> [1,1,1,D], [T,D] -> [1,1,T,D], [B,T,D] -> [B,1,T,D] without T==H ambiguity
    if cos.dim() == 1:
        cos = cos.view(1, 1, 1, -1)
        sin = sin.view(1, 1, 1, -1)
    elif cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    elif cos.dim() == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

    q_rot = q * cos + _rotate_half(q) * sin
    k_rot = k * cos + _rotate_half(k) * sin
    return q_rot, k_rot


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotary helper: [-x2, x1] from the two halves of the last dimension."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

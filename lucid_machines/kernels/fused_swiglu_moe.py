"""Fused single-token SwiGLU MoE decode kernels backed by OpenAI Triton.

The generic PyTorch path gathers selected expert weight matrices with advanced
indexing (`W[sel]`) and then launches three batched GEMMs per MoE call.  For
single-token autoregressive decoding the gather copies tens of megabytes of
weights every layer/loop, which dominates GPU time.  These kernels read only
the selected expert rows directly from the packed contiguous ``[E, O, I]``
storage and fuse bias + SwiGLU + routed weighting into two launches.
"""

from __future__ import annotations

import os

import torch

from .dispatcher import is_triton_available, is_turbo_mode_enabled

if is_triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _fused_swiglu_gate_up_kernel(
        x_ptr,
        wg_ptr,
        wu_ptr,
        bg_ptr,
        bu_ptr,
        sel_ptr,
        h_ptr,
        D: tl.constexpr,
        H: tl.constexpr,
        HAS_BG: tl.constexpr,
        HAS_BU: tl.constexpr,
        SINGLE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        pid_n = tl.program_id(1)
        if SINGLE:
            e = 0
        else:
            e = tl.load(sel_ptr + pid_k).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < H
        acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
        base = e * H * D
        for d0 in range(0, D, BLOCK_K):
            offs_d = d0 + tl.arange(0, BLOCK_K)
            mask_d = offs_d < D
            xv = tl.load(x_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            w_offs = base + offs_n[:, None] * D + offs_d[None, :]
            mask2 = mask_n[:, None] & mask_d[None, :]
            wg = tl.load(wg_ptr + w_offs, mask=mask2, other=0.0).to(tl.float32)
            wu = tl.load(wu_ptr + w_offs, mask=mask2, other=0.0).to(tl.float32)
            acc_g += tl.sum(wg * xv[None, :], axis=1)
            acc_u += tl.sum(wu * xv[None, :], axis=1)
        if HAS_BG:
            acc_g += tl.load(bg_ptr + e * H + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        if HAS_BU:
            acc_u += tl.load(bu_ptr + e * H + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        h = acc_g * tl.sigmoid(acc_g) * acc_u
        tl.store(h_ptr + (0 if SINGLE else pid_k) * H + offs_n, h.to(h_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _fused_swiglu_down_kernel(
        h_ptr,
        wd_ptr,
        bd_ptr,
        sel_ptr,
        w_ptr,
        out_ptr,
        scale,
        D: tl.constexpr,
        H: tl.constexpr,
        K: tl.constexpr,
        HAS_BD: tl.constexpr,
        USE_SEL: tl.constexpr,
        USE_WEIGHTS: tl.constexpr,
        ACCUM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        offs_d = pid_d * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_d = offs_d < D
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k in range(0, K):
            if USE_SEL:
                e = tl.load(sel_ptr + k).to(tl.int64)
            else:
                e = 0
            if USE_WEIGHTS:
                wk = tl.load(w_ptr + k).to(tl.float32)
            else:
                wk = scale
            base = e * D * H
            h_base = (k if USE_SEL else 0) * H
            for h0 in range(0, H, BLOCK_K):
                offs_h = h0 + tl.arange(0, BLOCK_K)
                mask_h = offs_h < H
                hv = tl.load(h_ptr + h_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                mask2 = mask_d[:, None] & mask_h[None, :]
                wd = tl.load(
                    wd_ptr + base + offs_d[:, None] * H + offs_h[None, :],
                    mask=mask2,
                    other=0.0,
                ).to(tl.float32)
                acc += wk * tl.sum(wd * hv[None, :], axis=1)
            if HAS_BD:
                acc += wk * tl.load(bd_ptr + e * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if ACCUM:
            acc += tl.load(out_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs_d, acc.to(out_ptr.dtype.element_ty), mask=mask_d)


def fused_swiglu_moe_enabled_for(device: torch.device, dtype: torch.dtype, *, packed_nvfp4: bool = False) -> bool:
    """Return True when the Triton single-token SwiGLU decode path should execute."""
    if torch.is_grad_enabled() or not (is_turbo_mode_enabled() and is_triton_available()):
        return False
    # Only the packed GEMV supports FP32 residual streams.
    if device.type != "cuda" or (dtype not in (torch.bfloat16, torch.float16)
                                 and not (packed_nvfp4 and dtype == torch.float32)):
        return False
    flag = os.environ.get("LUCID_MACHINES_DISABLE_TRITON_MOE", "")
    return flag not in ("1", "true", "True")


def fused_swiglu_selected_experts(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    bg: torch.Tensor | None,
    bu: torch.Tensor | None,
    bd: torch.Tensor | None,
    sel_idx: torch.Tensor,
    sel_weights: torch.Tensor,
) -> torch.Tensor:
    """Compute weighted sum of top-k SwiGLU experts for a single token.

    Parameters are packed contiguous weights ``[E, H, D]`` (gate/up) and
    ``[E, D, H]`` (down), optional bias stacks ``[E, H]`` / ``[E, D]``,
    selected expert ids ``[K]`` and routing weights ``[K]``.  Returns ``[D]``.
    """
    D = int(x.numel())
    H = int(w_gate.shape[1])
    K = int(sel_idx.numel())
    sel = sel_idx.contiguous()
    weights = sel_weights.contiguous()
    h = torch.empty((K, H), device=x.device, dtype=x.dtype)
    out = torch.empty((D,), device=x.device, dtype=x.dtype)
    bg_p = bg if bg is not None else x  # unused when HAS_BG is False
    bu_p = bu if bu is not None else x
    bd_p = bd if bd is not None else x
    BN, BK = 16, 128
    _fused_swiglu_gate_up_kernel[(K, triton.cdiv(H, BN))](
        x,
        w_gate,
        w_up,
        bg_p,
        bu_p,
        sel,
        h,
        D=D,
        H=H,
        HAS_BG=bg is not None,
        HAS_BU=bu is not None,
        SINGLE=False,
        BLOCK_N=BN,
        BLOCK_K=BK,
        num_warps=4,
    )
    _fused_swiglu_down_kernel[(triton.cdiv(D, BN),)](
        h,
        w_down,
        bd_p,
        sel,
        weights,
        out,
        1.0,
        D=D,
        H=H,
        K=K,
        HAS_BD=bd is not None,
        USE_SEL=True,
        USE_WEIGHTS=True,
        ACCUM=False,
        BLOCK_N=BN,
        BLOCK_K=BK,
        num_warps=4,
    )
    return out


def fused_swiglu_single_expert_accumulate(
    out: torch.Tensor,
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    bg: torch.Tensor | None,
    bu: torch.Tensor | None,
    bd: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """Accumulate ``scale * SwiGLU(x)`` for one dense expert into ``out`` in-place."""
    D = int(x.numel())
    H = int(w_gate.shape[0])
    h = torch.empty((1, H), device=x.device, dtype=x.dtype)
    bg_p = bg if bg is not None else x
    bu_p = bu if bu is not None else x
    bd_p = bd if bd is not None else x
    BN, BK = 16, 128
    _fused_swiglu_gate_up_kernel[(1, triton.cdiv(H, BN))](
        x,
        w_gate.view(1, H, D),
        w_up.view(1, H, D),
        bg_p,
        bu_p,
        x,
        h,
        D=D,
        H=H,
        HAS_BG=bg is not None,
        HAS_BU=bu is not None,
        SINGLE=True,
        BLOCK_N=BN,
        BLOCK_K=BK,
        num_warps=4,
    )
    _fused_swiglu_down_kernel[(triton.cdiv(D, BN),)](
        h,
        w_down.view(1, D, H),
        bd_p,
        x,
        x,
        out,
        float(scale),
        D=D,
        H=H,
        K=1,
        HAS_BD=bd is not None,
        USE_SEL=False,
        USE_WEIGHTS=False,
        ACCUM=True,
        BLOCK_N=BN,
        BLOCK_K=BK,
        num_warps=4,
    )
    return out

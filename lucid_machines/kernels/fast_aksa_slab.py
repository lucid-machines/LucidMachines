"""Fused Flat-Slab Triton Kernel for Core-Free Whitened Aksa Optimizer.

Packs heterogeneous layer/expert activation-subspace moments (M_c, V_c) into
uniform-width contiguous [D_total, K_c] slabs and executes:
  1. In-place FP32 AdamW moment updates (M_c, V_c)
  2. Exact bias correction
  3. Preconditioned subspace update U_c = (M_c / bc1) / (sqrt(V_c / bc2) + eps)
  4. In-register per-output-channel L2 norm ||U_c[i, :]||_2 for zero-byte whitened tail scaling
all in a single fused CUDA kernel launch with zero intermediate memory round-trips.
"""

from __future__ import annotations

import torch

from .dispatcher import is_triton_available, is_turbo_mode_enabled

if is_triton_available():
    import triton
    import triton.language as tl

    HAS_TRITON = True
else:
    HAS_TRITON = False
    triton = None
    tl = None


if HAS_TRITON:

    @triton.jit
    def _fused_aksa_slab_adamw_kernel(
        G_ptr,
        M_ptr,
        V_ptr,
        U_ptr,
        Unorm_ptr,
        InvBc1_ptr,
        InvBc2_ptr,
        beta1,
        beta2,
        eps,
        n_rows,
        rows_per_group,
        UNIFORM_STEP: tl.constexpr,
        K_C: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
    ):
        """Fused flat-slab AdamW + in-register per-row L2 norm ||U_c[i,:]||_2."""
        pid = tl.program_id(0)
        row_offs = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        row_mask = row_offs < n_rows

        col_offs = tl.arange(0, BLOCK_K)
        col_mask = col_offs < K_C
        mask = row_mask[:, None] & col_mask[None, :]

        if UNIFORM_STEP:
            inv_bc1 = tl.load(InvBc1_ptr).to(tl.float32)
            inv_bc2 = tl.load(InvBc2_ptr).to(tl.float32)
        else:
            grp_idx = row_offs // rows_per_group
            inv_bc1 = tl.load(InvBc1_ptr + grp_idx, mask=row_mask, other=1.0).to(tl.float32)[:, None]
            inv_bc2 = tl.load(InvBc2_ptr + grp_idx, mask=row_mask, other=1.0).to(tl.float32)[:, None]

        ptrs = row_offs[:, None] * K_C + col_offs[None, :]
        g = tl.load(G_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(M_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(V_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)

        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * (g * g)

        tl.store(M_ptr + ptrs, m_new, mask=mask)
        tl.store(V_ptr + ptrs, v_new, mask=mask)

        u = (m_new * inv_bc1) / (tl.sqrt(v_new * inv_bc2) + eps)
        tl.store(U_ptr + ptrs, u, mask=mask)

        u_masked = tl.where(col_mask[None, :], u, 0.0)
        u_norm = tl.sqrt(tl.sum(u_masked * u_masked, axis=1))
        tl.store(Unorm_ptr + row_offs, u_norm, mask=row_mask)


def fast_aksa_slab_adamw(
    G_c: torch.Tensor,
    M_c: torch.Tensor,
    V_c: torch.Tensor,
    steps: torch.Tensor,
    *,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    uniform_step: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused flat-slab AdamW on [K, d_out, k_c] (or [D_total, k_c]) returning (U_c, U_norm).

    Updates ``M_c`` and ``V_c`` in-place in FP32 and returns:
      - ``U_c``: same shape as ``G_c`` (FP32)
      - ``U_norm``: ``[K, d_out, 1]`` (or ``[D_total, 1]``) per-output-channel L2 norms ``||U_c[i,:]||_2``.
    """
    orig_shape = G_c.shape
    k_c = int(orig_shape[-1])
    if G_c.ndim == 3:
        n_groups, d_out, _ = orig_shape
        n_rows = n_groups * d_out
        rows_per_group = d_out
    elif G_c.ndim == 2:
        n_rows = int(orig_shape[0])
        rows_per_group = n_rows
    else:
        raise ValueError(f"Expected 2D or 3D G_c tensor, got shape {orig_shape}")

    use_triton = (
        HAS_TRITON
        and is_turbo_mode_enabled()
        and G_c.is_cuda
        and M_c.is_cuda
        and V_c.is_cuda
        and G_c.dtype == torch.float32
        and M_c.dtype == torch.float32
        and V_c.dtype == torch.float32
        and G_c.is_contiguous()
        and M_c.is_contiguous()
        and V_c.is_contiguous()
        and k_c <= 32
    )

    if use_triton:
        steps_f = steps.reshape(-1).to(device=G_c.device, dtype=torch.float32)
        inv_bc1 = (1.0 / (1.0 - (beta1**steps_f)).clamp_min(1e-7)).contiguous()
        inv_bc2 = (1.0 / (1.0 - (beta2**steps_f)).clamp_min(1e-7)).contiguous()
        U_c = torch.empty_like(G_c)
        U_norm = torch.empty((n_rows,), device=G_c.device, dtype=torch.float32)
        block_k = 1
        while block_k < k_c:
            block_k *= 2
        block_k = max(4, block_k)
        block_rows = 128 if block_k <= 8 else 64
        grid = (triton.cdiv(n_rows, block_rows),)
        _fused_aksa_slab_adamw_kernel[grid](
            G_c,
            M_c,
            V_c,
            U_c,
            U_norm,
            inv_bc1,
            inv_bc2,
            float(beta1),
            float(beta2),
            float(eps),
            n_rows,
            rows_per_group,
            UNIFORM_STEP=bool(uniform_step),
            K_C=k_c,
            BLOCK_K=block_k,
            BLOCK_ROWS=block_rows,
        )
        return U_c, U_norm.view(*orig_shape[:-1], 1)

    # Exact PyTorch reference fallback (CPU or non-contiguous / large k_c)
    M_c.lerp_(G_c, 1.0 - beta1)
    V_c.mul_(beta2).addcmul_(G_c, G_c, value=1.0 - beta2)
    s_view = steps.to(device=G_c.device, dtype=torch.float32)
    if G_c.ndim == 3:
        s_view = s_view.view(-1, 1, 1)
    else:
        s_view = s_view.view(-1, 1)
    bc1 = (1.0 - (beta1**s_view)).clamp_min(1e-7)
    bc2 = (1.0 - (beta2**s_view)).clamp_min(1e-7)
    U_c = (M_c / bc1) / ((V_c / bc2).sqrt() + eps)
    U_norm = U_c.pow(2).sum(dim=-1, keepdim=True).sqrt()
    return U_c, U_norm

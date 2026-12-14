"""Chunked and Fused Triton Fast Cross-Entropy Loss.

Eliminates the multi-gigabyte logits VRAM explosion on large vocabularies (e.g. Llama 3 128k vocab)
by computing log-sum-exp and negative log-likelihood in chunked streaming blocks, and provides
ultra-fast fused Triton kernel acceleration on CUDA GPUs.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dispatcher import is_triton_available, is_turbo_mode_enabled

if is_triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _cross_entropy_fwd_kernel(
        LOGITS,
        TARGETS,
        LOSS,
        LSE,
        stride_l_row,
        stride_l_col,
        N_ROWS,
        VOCAB_SIZE,
        ignore_index: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        if row_idx >= N_ROWS:
            return

        target = tl.load(TARGETS + row_idx)
        if target == ignore_index:
            tl.store(LOSS + row_idx, 0.0)
            tl.store(LSE + row_idx, 0.0)
            return

        row_ptr = LOGITS + row_idx * stride_l_row
        m = -float("inf")
        # First pass: find max logit
        for off in range(0, VOCAB_SIZE, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < VOCAB_SIZE
            vals = tl.load(row_ptr + cols * stride_l_col, mask=mask, other=-float("inf")).to(tl.float32)
            m = tl.maximum(m, tl.max(vals))

        # Second pass: compute sum(exp(x - m))
        s = 0.0
        for off in range(0, VOCAB_SIZE, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < VOCAB_SIZE
            vals = tl.load(row_ptr + cols * stride_l_col, mask=mask, other=-float("inf")).to(tl.float32)
            s += tl.sum(tl.exp(vals - m))

        lse = m + tl.log(s)
        tl.store(LSE + row_idx, lse)

        target_val = tl.load(row_ptr + target * stride_l_col).to(tl.float32)
        loss = lse - target_val
        tl.store(LOSS + row_idx, loss)

    @triton.jit
    def _cross_entropy_bwd_kernel(
        DLOGITS,
        LOGITS,
        TARGETS,
        LSE,
        GRAD_OUT,
        stride_dl_row,
        stride_dl_col,
        stride_l_row,
        stride_l_col,
        N_ROWS,
        VOCAB_SIZE,
        ignore_index: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        if row_idx >= N_ROWS:
            return

        target = tl.load(TARGETS + row_idx)
        scale = tl.load(GRAD_OUT).to(tl.float32)

        dl_row = DLOGITS + row_idx * stride_dl_row
        l_row = LOGITS + row_idx * stride_l_row

        if target == ignore_index:
            for off in range(0, VOCAB_SIZE, BLOCK_SIZE):
                cols = off + tl.arange(0, BLOCK_SIZE)
                mask = cols < VOCAB_SIZE
                tl.store(dl_row + cols * stride_dl_col, 0.0, mask=mask)
            return

        lse = tl.load(LSE + row_idx).to(tl.float32)

        for off in range(0, VOCAB_SIZE, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < VOCAB_SIZE
            logits = tl.load(l_row + cols * stride_l_col, mask=mask, other=-float("inf")).to(tl.float32)
            probs = tl.exp(logits - lse)
            grad = tl.where(cols == target, probs - 1.0, probs) * scale
            tl.store(dl_row + cols * stride_dl_col, grad.to(DLOGITS.dtype.element_ty), mask=mask)

    class _TritonCrossEntropyFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100):
            orig_shape = logits.shape
            flat_logits = logits.reshape(-1, orig_shape[-1]).contiguous()
            flat_targets = targets.reshape(-1).contiguous()
            N_ROWS, VOCAB_SIZE = flat_logits.shape

            loss_per_row = torch.empty(N_ROWS, device=logits.device, dtype=torch.float32)
            lse = torch.empty(N_ROWS, device=logits.device, dtype=torch.float32)

            BLOCK_SIZE = min(2048, triton.next_power_of_2(VOCAB_SIZE))
            _cross_entropy_fwd_kernel[(N_ROWS,)](
                flat_logits,
                flat_targets,
                loss_per_row,
                lse,
                flat_logits.stride(0),
                flat_logits.stride(1),
                N_ROWS,
                VOCAB_SIZE,
                ignore_index=ignore_index,
                BLOCK_SIZE=BLOCK_SIZE,
            )

            n_valid = (flat_targets != ignore_index).sum().clamp_min(1)
            loss = loss_per_row.sum() / n_valid

            ctx.save_for_backward(flat_logits, flat_targets, lse, n_valid)
            ctx.orig_shape = orig_shape
            ctx.ignore_index = ignore_index
            ctx.BLOCK_SIZE = BLOCK_SIZE
            ctx.VOCAB_SIZE = VOCAB_SIZE
            ctx.N_ROWS = N_ROWS

            return loss

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            flat_logits, flat_targets, lse, n_valid = ctx.saved_tensors
            dlogits = torch.empty_like(flat_logits)

            scale = (grad_output / n_valid).to(torch.float32)

            _cross_entropy_bwd_kernel[(ctx.N_ROWS,)](
                dlogits,
                flat_logits,
                flat_targets,
                lse,
                scale,
                dlogits.stride(0),
                dlogits.stride(1),
                flat_logits.stride(0),
                flat_logits.stride(1),
                ctx.N_ROWS,
                ctx.VOCAB_SIZE,
                ignore_index=ctx.ignore_index,
                BLOCK_SIZE=ctx.BLOCK_SIZE,
            )

            return dlogits.reshape(ctx.orig_shape), None, None

    @triton.jit
    def _ce_inplace_chunk_kernel(
        LOGITS,
        TARGETS,
        LOSS,
        INV_N,
        stride_row,
        N_ROWS,
        VOCAB_SIZE,
        ignore_index: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N_ROWS:
            return

        target = tl.load(TARGETS + row)
        row_ptr = LOGITS + row * stride_row
        if target == ignore_index:
            tl.store(LOSS + row, 0.0)
            for off in range(0, VOCAB_SIZE, BLOCK_SIZE):
                cols = off + tl.arange(0, BLOCK_SIZE)
                tl.store(row_ptr + cols, 0.0, mask=cols < VOCAB_SIZE)
            return

        m = -float("inf")
        for off in range(0, VOCAB_SIZE, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            vals = tl.load(row_ptr + cols, mask=cols < VOCAB_SIZE, other=-float("inf")).to(tl.float32)
            m = tl.maximum(m, tl.max(vals))

        s = 0.0
        for off in range(0, VOCAB_SIZE, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            vals = tl.load(row_ptr + cols, mask=cols < VOCAB_SIZE, other=-float("inf")).to(tl.float32)
            s += tl.sum(tl.exp(vals - m))

        lse = m + tl.log(s)
        t_val = tl.load(row_ptr + target).to(tl.float32)
        tl.store(LOSS + row, lse - t_val)

        inv_n = tl.load(INV_N)
        for off in range(0, VOCAB_SIZE, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < VOCAB_SIZE
            vals = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            probs = tl.exp(vals - lse)
            grad = tl.where(cols == target, probs - 1.0, probs) * inv_n
            tl.store(row_ptr + cols, grad.to(LOGITS.dtype.element_ty), mask=mask)


def _chunk_ce_grad(chunk_logits_fp32: torch.Tensor, chunk_y: torch.Tensor, ignore_index: int):
    """Returns (sum_loss, grad_logits_unscaled) for one chunk in-place on chunk_logits_fp32 (zero CPU sync)."""
    row_idx = torch.arange(chunk_y.size(0), device=chunk_y.device)
    valid = chunk_y != ignore_index
    safe_y = torch.where(valid, chunk_y, torch.zeros_like(chunk_y)) if ignore_index >= 0 else chunk_y.clamp_min(0)
    lse = torch.logsumexp(chunk_logits_fp32, dim=-1, keepdim=True)
    target_logit = chunk_logits_fp32[row_idx, safe_y].unsqueeze(1)
    valid_col = valid.unsqueeze(1)
    loss_sum = ((lse - target_logit) * valid_col).sum()

    grad = chunk_logits_fp32.sub_(lse).exp_()
    grad[row_idx, safe_y] -= 1.0
    grad.mul_(valid_col)
    return loss_sum, grad


class _FusedLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, bias, targets, chunk_size: int, ignore_index: int):
        flat_h = hidden.reshape(-1, hidden.size(-1))
        flat_y = targets.reshape(-1)
        n_tokens = flat_h.size(0)
        eff_chunk = int(chunk_size)

        n_valid = (flat_y != ignore_index).sum().clamp_min(1)
        inv_n = 1.0 / n_valid.to(torch.float32)
        acc = torch.promote_types(weight.dtype, torch.float32)

        need_h, need_w, need_b = (
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            (bias is not None and ctx.needs_input_grad[2]),
        )
        grad_h = torch.empty_like(flat_h) if need_h else None
        grad_w = torch.zeros_like(weight) if need_w else None
        grad_b = torch.zeros(bias.shape, device=bias.device, dtype=acc) if need_b else None

        if (
            is_turbo_mode_enabled()
            and is_triton_available()
            and hidden.is_cuda
            and hidden.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and not need_b
        ):
            losses = torch.empty(n_tokens, device=hidden.device, dtype=torch.float32)
            vocab_size = weight.size(0)
            block_size = min(2048, triton.next_power_of_2(vocab_size))
            with torch.no_grad():
                for i in range(0, n_tokens, eff_chunk):
                    h = flat_h[i : i + eff_chunk]
                    y = flat_y[i : i + eff_chunk].contiguous()
                    h_lin = h if h.dtype == weight.dtype else h.to(weight.dtype)
                    logits = F.linear(h_lin, weight, bias).contiguous()
                    _ce_inplace_chunk_kernel[(h.size(0),)](
                        logits,
                        y,
                        losses[i : i + eff_chunk],
                        inv_n,
                        logits.stride(0),
                        h.size(0),
                        vocab_size,
                        ignore_index=int(ignore_index),
                        BLOCK_SIZE=block_size,
                        num_warps=8,
                    )
                    g_w = logits if logits.dtype == weight.dtype else logits.to(weight.dtype)
                    if need_h:
                        if grad_h.dtype == weight.dtype:
                            torch.matmul(g_w, weight, out=grad_h[i : i + eff_chunk])
                        else:
                            grad_h[i : i + eff_chunk].copy_(torch.matmul(g_w, weight).to(grad_h.dtype))
                    if need_w:
                        grad_w.addmm_(g_w.t(), h.to(weight.dtype))
                    del logits, g_w
                total = (losses.sum() * inv_n).to(acc)
        else:
            total = torch.zeros((), device=hidden.device, dtype=acc)
            for i in range(0, n_tokens, eff_chunk):
                h = flat_h[i : i + eff_chunk]
                y = flat_y[i : i + eff_chunk]
                h_lin = h if h.dtype == weight.dtype else h.to(weight.dtype)
                logits = F.linear(h_lin, weight, bias).to(acc)
                loss_sum, g = _chunk_ce_grad(logits, y, ignore_index)
                total = total + loss_sum
                del logits
                g.mul_(inv_n)
                if need_b:
                    grad_b = grad_b + g.sum(0)
                g_w = g.to(weight.dtype)
                del g
                if need_h:
                    if grad_h.dtype == weight.dtype:
                        torch.matmul(g_w, weight, out=grad_h[i : i + eff_chunk])
                    else:
                        grad_h[i : i + eff_chunk].copy_(torch.matmul(g_w, weight).to(grad_h.dtype))
                if need_w:
                    grad_w.addmm_(g_w.t(), h.to(weight.dtype))
                del g_w
            total = total * inv_n

        ctx.save_for_backward(
            grad_h.reshape(hidden.shape) if grad_h is not None else None,
            grad_w if grad_w is not None else None,
            grad_b.to(bias.dtype) if grad_b is not None else None,
        )
        return total

    @staticmethod
    def backward(ctx, grad_out):
        grad_h, grad_w, grad_b = ctx.saved_tensors
        scale = grad_out
        return (
            grad_h * scale.to(grad_h.dtype) if grad_h is not None else None,
            grad_w * scale.to(grad_w.dtype) if grad_w is not None else None,
            grad_b * scale.to(grad_b.dtype) if grad_b is not None else None,
            None,
            None,
            None,
        )


class _ChunkedCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets, chunk_size: int, ignore_index: int):
        flat_l = logits.reshape(-1, logits.size(-1))
        flat_y = targets.reshape(-1)
        n_valid = (flat_y != ignore_index).sum().clamp_min(1)
        acc = torch.promote_types(logits.dtype, torch.float32)
        total = torch.zeros((), device=logits.device, dtype=acc)
        with torch.no_grad():
            for i in range(0, flat_l.size(0), chunk_size):
                y = flat_y[i : i + chunk_size]
                total = total + F.cross_entropy(
                    flat_l[i : i + chunk_size].to(acc), y, ignore_index=ignore_index, reduction="sum"
                )
        total = total / n_valid.to(acc)
        ctx.save_for_backward(logits, targets, n_valid)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        return total

    @staticmethod
    def backward(ctx, grad_out):
        logits, targets, n_valid = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        grad = torch.empty_like(logits)
        flat_l = logits.reshape(-1, logits.size(-1))
        flat_g = grad.view(-1, logits.size(-1))
        flat_y = targets.reshape(-1)
        acc = torch.promote_types(logits.dtype, torch.float32)
        scale = grad_out.to(acc) / n_valid.to(acc)
        for i in range(0, flat_l.size(0), ctx.chunk_size):
            _, g = _chunk_ce_grad(
                flat_l[i : i + ctx.chunk_size].to(acc), flat_y[i : i + ctx.chunk_size], ctx.ignore_index
            )
            flat_g[i : i + ctx.chunk_size] = (g * scale).to(grad.dtype)
        return grad, None, None, None


def chunked_cross_entropy_from_hidden(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear | torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    force_chunked: bool = False,
) -> torch.Tensor:
    """Computes cross-entropy directly from hidden states without materializing full [B, T, V] logits.

    Saves 4+ GB of VRAM on large vocabulary models (e.g., Llama-3 128k). Adaptively dispatches
    to unified fast execution when total vocabulary activation memory is within safe limits.
    """
    weight = lm_head.weight if isinstance(lm_head, nn.Linear) else lm_head
    bias = lm_head.bias if isinstance(lm_head, nn.Linear) else None
    if hidden_states.dtype != weight.dtype:
        hidden_states = hidden_states.to(weight.dtype)

    total_tokens = hidden_states.numel() // hidden_states.size(-1)
    is_capturing = bool(hidden_states.is_cuda and torch.cuda.is_current_stream_capturing())

    # Fast unchunked path: when sequence length is within a single chunk and chunking not forced
    if is_capturing or (not force_chunked and total_tokens <= int(chunk_size)):
        logits = F.linear(hidden_states, weight, bias)
        return fast_cross_entropy(
            logits.reshape(-1, weight.size(0)), targets.reshape(-1), chunk_size=chunk_size, ignore_index=ignore_index
        )

    return _FusedLinearCrossEntropy.apply(hidden_states, weight, bias, targets, int(chunk_size), int(ignore_index))


def fast_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 2048,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Computes high-performance cross-entropy loss with fused Triton kernel or chunked streaming fallback."""
    if is_turbo_mode_enabled() and is_triton_available() and logits.is_cuda and logits.dtype != torch.float64:
        try:
            return _TritonCrossEntropyFunction.apply(logits, targets, ignore_index)
        except Exception:
            pass

    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1)
    eff_chunk = int(chunk_size)
    if flat_logits.size(0) <= eff_chunk:
        acc = torch.promote_types(flat_logits.dtype, torch.float32)
        valid_count = (flat_targets != ignore_index).sum().clamp_min(1)
        return (
            F.cross_entropy(flat_logits.to(acc), flat_targets, ignore_index=ignore_index, reduction="sum") / valid_count
        )
    return _ChunkedCrossEntropy.apply(logits, targets, eff_chunk, int(ignore_index))


class FastChunkedCrossEntropyLoss(nn.Module):
    """Drop-in nn.Module wrapper for chunked cross-entropy (accepts either logits or (hidden, lm_head))."""

    def __init__(self, chunk_size: int = 1024, ignore_index: int = -100):
        super().__init__()
        self.chunk_size = chunk_size
        self.ignore_index = ignore_index

    def forward(
        self,
        logits_or_hidden: torch.Tensor,
        targets: torch.Tensor,
        lm_head: nn.Linear | torch.Tensor | None = None,
    ) -> torch.Tensor:
        if lm_head is not None:
            return chunked_cross_entropy_from_hidden(
                logits_or_hidden, lm_head, targets, chunk_size=self.chunk_size, ignore_index=self.ignore_index
            )
        return fast_cross_entropy(logits_or_hidden, targets, chunk_size=self.chunk_size, ignore_index=self.ignore_index)


@torch.no_grad()
def compute_per_token_nll_from_hidden(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear | torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 1024,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute exact per-token NLL [B, T] without materializing full [B, T, V] logits."""
    weight = lm_head.weight if isinstance(lm_head, nn.Linear) else lm_head
    bias = lm_head.bias if isinstance(lm_head, nn.Linear) else None
    flat_h = hidden_states.detach().reshape(-1, hidden_states.size(-1))
    flat_y = targets.reshape(-1)
    n_tok = int(flat_h.size(0))
    eff_chunk = max(32, int(chunk_size))
    out = torch.zeros(n_tok, device=hidden_states.device, dtype=torch.float32)
    for s0 in range(0, n_tok, eff_chunk):
        s1 = min(n_tok, s0 + eff_chunk)
        h_c = flat_h[s0:s1]
        if h_c.dtype != weight.dtype:
            h_c = h_c.to(weight.dtype)
        logits_c = F.linear(h_c, weight, bias).float()
        y_c = flat_y[s0:s1]
        nll_c = F.cross_entropy(logits_c, y_c, ignore_index=int(ignore_index), reduction="none")
        out[s0:s1] = nll_c
    return out.reshape(targets.shape)


@torch.no_grad()
def build_selective_token_targets(
    targets: torch.Tensor,
    deep_nll: torch.Tensor,
    ref_nll: torch.Tensor | None = None,
    *,
    keep_ratio: float = 0.55,
    mode: str = "hybrid_loop_loss",
    ignore_index: int = -100,
) -> torch.Tensor:
    """Mask low-information filler tokens to ignore_index (Lucid selective-token loss).

    Modes:
    - ``hybrid_loop_loss`` (default): scale-invariant z-score blend ``0.5 * z(d_capped) + 0.5 * z(loop_gain)``
      with 95th-pct outlier cap so BOTH loop-improvable tokens AND high-loss learnable tokens (even where
      Loop 1 and Loop T both currently struggle) are retained.
    - ``loop_gain``: additive ``d_capped + 0.5 * max(0, ref_nll - deep_nll)``.
    - ``rho_excess`` (with external reference/EMA ``ref_nll``): scores by ``deep_nll - ref_nll``.
    - ``top_loss`` (no ``ref_nll``): selects top-``keep_ratio`` informative tokens with 95th-pct outlier cap.
    """
    kr = float(keep_ratio)
    if kr >= 0.999:
        return targets
    kr = max(0.05, min(1.0, kr))

    flat_y = targets.reshape(-1)
    flat_deep = deep_nll.detach().float().reshape(-1)
    valid_idx = (flat_y != int(ignore_index)).nonzero(as_tuple=True)[0]
    n_valid = int(valid_idx.numel())
    if n_valid <= 1:
        return targets

    k_keep = max(1, min(n_valid, int(round(n_valid * kr))))
    d_val = flat_deep[valid_idx]
    if ref_nll is not None and mode == "rho_excess":
        r_val = ref_nll.detach().float().reshape(-1)[valid_idx]
        scores = d_val - r_val
    else:
        # Cap top-5% extreme unlearnable noise outliers so garbage/UUID tokens don't dominate
        cap = torch.quantile(d_val, 0.95) if n_valid >= 20 else d_val.max()
        d_capped = torch.minimum(d_val, cap)
        if ref_nll is not None and mode == "hybrid_loop_loss":
            r_val = ref_nll.detach().float().reshape(-1)[valid_idx]
            gain = (r_val - d_val).clamp_min(0.0)
            z_loss = (d_capped - d_capped.mean()) / d_capped.std(unbiased=False).clamp_min(1e-6)
            z_gain = (gain - gain.mean()) / gain.std(unbiased=False).clamp_min(1e-6)
            scores = 0.5 * z_loss + 0.5 * z_gain
        elif ref_nll is not None and mode == "loop_gain":
            r_val = ref_nll.detach().float().reshape(-1)[valid_idx]
            gain = (r_val - d_val).clamp_min(0.0)
            scores = d_capped + 0.5 * gain
        else:
            scores = d_capped

    _, top_local = torch.topk(scores, k_keep, largest=True, sorted=False)
    keep_global = valid_idx[top_local]
    masked = torch.full_like(flat_y, int(ignore_index))
    masked[keep_global] = flat_y[keep_global]
    return masked.reshape(targets.shape)


def selective_chunked_cross_entropy_with_metrics(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear | torch.Tensor,
    targets: torch.Tensor,
    *,
    shallow_hidden: torch.Tensor | None = None,
    keep_ratio: float = 0.55,
    mode: str = "hybrid_loop_loss",
    chunk_size: int = 1024,
    ignore_index: int = -100,
    masked_objective: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Compute Lucid Selective-Token chunked CE and return (selected_loss, kept_frac, full_token_nll)."""
    if float(keep_ratio) >= 0.999 and masked_objective is None:
        loss = chunked_cross_entropy_from_hidden(
            hidden_states, lm_head, targets, chunk_size=chunk_size, ignore_index=ignore_index, force_chunked=True
        )
        return loss, 1.0, float(loss.detach().item())

    deep_nll = compute_per_token_nll_from_hidden(
        hidden_states, lm_head, targets, chunk_size=chunk_size, ignore_index=ignore_index
    )
    valid_mask = targets != int(ignore_index)
    n_tot = int(valid_mask.sum().item())
    full_token_nll = float(deep_nll[valid_mask].mean().item()) if n_tot > 0 else 0.0
    ref_nll = (
        compute_per_token_nll_from_hidden(
            shallow_hidden, lm_head, targets, chunk_size=chunk_size, ignore_index=ignore_index
        )
        if shallow_hidden is not None
        else None
    )
    sel_targets = build_selective_token_targets(
        targets,
        deep_nll,
        ref_nll,
        keep_ratio=keep_ratio,
        mode=mode,
        ignore_index=ignore_index,
    )
    # Only scoring needs every row. Projecting masked rows again for backward
    # wastes a vocabulary-sized matmul and produces identically zero gradients.
    rows = sel_targets.reshape(-1).ne(ignore_index).nonzero(as_tuple=True)[0]
    kept_frac = rows.numel() / max(1, n_tot)
    if masked_objective is not None:
        # Copy attention needs the original sequence and context, not compacted rows.
        return masked_objective(sel_targets), kept_frac, full_token_nll
    if rows.numel() < targets.numel():
        hidden_states = hidden_states.reshape(-1, hidden_states.size(-1)).index_select(0, rows)
        sel_targets = sel_targets.reshape(-1).index_select(0, rows)
    loss = chunked_cross_entropy_from_hidden(
        hidden_states, lm_head, sel_targets, chunk_size=chunk_size, ignore_index=ignore_index, force_chunked=True
    )
    return loss, kept_frac, full_token_nll


def selective_chunked_cross_entropy_from_hidden(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear | torch.Tensor,
    targets: torch.Tensor,
    *,
    shallow_hidden: torch.Tensor | None = None,
    keep_ratio: float = 0.55,
    mode: str = "hybrid_loop_loss",
    chunk_size: int = 1024,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, float]:
    """Compute Lucid Selective-Token chunked CE loss and return (loss, active_token_fraction)."""
    loss, kept_frac, _ = selective_chunked_cross_entropy_with_metrics(
        hidden_states,
        lm_head,
        targets,
        shallow_hidden=shallow_hidden,
        keep_ratio=keep_ratio,
        mode=mode,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
    )
    return loss, kept_frac

import copy
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from lucid_machines.kernels.fast_nvfp4 import (
    NVFP4Linear,
    fwht_16,
    nvfp4_dequantize_into,
    nvfp4_selected_gemv,
)
from lucid_machines.kernels.fast_swiglu import FastGELU, fast_swiglu
from lucid_machines.kernels.fused_swiglu_moe import (
    fused_swiglu_moe_enabled_for,
    fused_swiglu_selected_experts,
    fused_swiglu_single_expert_accumulate,
)
from lucid_machines.ops.centroid_steer import batched_qr

from .config import (
    CENTROID_EMA,
    CENTROID_SUBSPACE_DIRS,
    EXPERT_HIDDEN_MULTIPLIER,
    MOE_BIAS_UPDATE_RATE,
    MOE_CAPACITY_MULTIPLIER,
    NUM_EXPERTS,
    SHARED_EXPERT,
    SHARED_EXPERT_SCALE,
    TOP_K_EXPERTS,
    is_checkpoint_recomputing,
)
from .fp4 import FP4Linear
from .fp8 import FP8Linear

try:
    import transformer_engine.pytorch as _te
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager as _TEFP8State
except (ImportError, Exception):
    _te = None
    _TEFP8State = None


def _orthonormalize_subspace_batch(
    raw_dirs: torch.Tensor,
    prev_dirs: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """FP32 sign-preserving sCholQR2 + Householder fallback orthonormalization over [E, D, k_c]."""
    orig_dtype = raw_dirs.dtype
    with torch.amp.autocast(device_type=raw_dirs.device.type, enabled=False):
        V = raw_dirs.float()
        E, D, K = V.shape
        active_expert = (V.norm(dim=(1, 2)) > eps).view(E, 1, 1)

        if K > D:
            # Degenerate tiny-dimension fallback when k_c > D
            Q, _ = torch.linalg.qr(V, mode="reduced")
            if prev_dirs is not None and prev_dirs.shape == Q.shape:
                prev_f = prev_dirs.float()
                prev_act = prev_f.norm(dim=1, keepdim=True) > eps
                dots = (Q * prev_f).sum(dim=1, keepdim=True)
                Q = Q * torch.where(prev_act & (dots < 0.0), -1.0, 1.0)
            Q = torch.where(active_expert, Q, torch.zeros_like(Q))
            return Q.to(dtype=orig_dtype)

        # Seed any inactive experts with identity columns before batched_qr so QR never fails on all-zeros,
        # then mask inactive experts back to zero afterwards.
        eye_k = torch.eye(D, K, device=V.device, dtype=torch.float32).unsqueeze(0).expand(E, -1, -1)
        V_safe = torch.where(active_expert, V, eye_k)
        Q = batched_qr(V_safe, cond_threshold=1e4, eps_shift=1e-7, orth_tol=1e-4, out_dtype=torch.float32)

        if prev_dirs is not None and prev_dirs.shape == Q.shape:
            prev_f = prev_dirs.float()
            prev_act = prev_f.norm(dim=1, keepdim=True) > eps
            dots = (Q * prev_f).sum(dim=1, keepdim=True)
            Q = Q * torch.where(prev_act & (dots < 0.0), -1.0, 1.0)

        Q = torch.where(active_expert, Q, torch.zeros_like(Q))
        return Q.to(dtype=orig_dtype)


class _ZeroCopyPackedStack(torch.autograd.Function):
    """Zero-copy view of a packed [E, d_out, d_in] buffer linked cleanly to individual Parameter grads."""

    @staticmethod
    def _get_te_grouped_linears(
        self,
        device: torch.device,
        dtype: torch.dtype,
        has_b1: bool,
        has_b2: bool,
    ) -> tuple[Any, Any]:
        """Return zero-copy cached TE GroupedLinear pair bound to self.experts parameters."""
        w1_ptrs = []
        w2_ptrs = []
        b1_ptrs = []
        b2_ptrs = []
        for e in self.experts:
            sub1, sub2 = e[0], e[2]
            w1 = getattr(getattr(sub1, "original_layer", sub1), "weight")
            b1 = getattr(getattr(sub1, "original_layer", sub1), "bias", None)
            w2 = getattr(getattr(sub2, "original_layer", sub2), "weight")
            b2 = getattr(getattr(sub2, "original_layer", sub2), "bias", None)
            w1_ptrs.append((w1.data_ptr(), b1.data_ptr() if b1 is not None else 0))
            w2_ptrs.append((w2.data_ptr(), b2.data_ptr() if b2 is not None else 0))
            b1_ptrs.append(b1)
            b2_ptrs.append(b2)

        sig = (
            device.type,
            device.index,
            dtype,
            self.num_experts,
            self.dim,
            self.hidden_dim,
            has_b1,
            has_b2,
            tuple(w1_ptrs),
            tuple(w2_ptrs),
        )
        cached = self.__dict__.get("_te_grouped_cache")
        if cached is not None and cached[0] == sig:
            te_w1, te_w2 = cached[1], cached[2]
        else:
            te_w1 = _te.GroupedLinear(
                self.num_experts,
                self.dim,
                self.hidden_dim,
                bias=has_b1,
                params_dtype=dtype,
            ).to(device)
            te_w2 = _te.GroupedLinear(
                self.num_experts,
                self.hidden_dim,
                self.dim,
                bias=has_b2,
                params_dtype=dtype,
            ).to(device)
            for idx, e in enumerate(self.experts):
                sub1, sub2 = e[0], e[2]
                w1 = getattr(getattr(sub1, "original_layer", sub1), "weight")
                w2 = getattr(getattr(sub2, "original_layer", sub2), "weight")
                setattr(te_w1, f"weight{idx}", w1)
                setattr(te_w2, f"weight{idx}", w2)
                if has_b1:
                    setattr(te_w1, f"bias{idx}", b1_ptrs[idx])
                if has_b2:
                    setattr(te_w2, f"bias{idx}", b2_ptrs[idx])
            self.__dict__["_te_grouped_cache"] = (sig, te_w1, te_w2)

        te_w1.train(self.training)
        te_w2.train(self.training)
        return te_w1, te_w2

    def forward(ctx, packed_buf: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        return packed_buf.view_as(packed_buf)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return (None, *grad_output.unbind(0))


class _GroupedLinearFn(torch.autograd.Function):
    """Zero-padding grouped GEMM autograd wrapper over torch._grouped_mm."""

    @staticmethod
    def _get_te_grouped_linears(
        self,
        device: torch.device,
        dtype: torch.dtype,
        has_b1: bool,
        has_b2: bool,
    ) -> tuple[Any, Any]:
        """Return zero-copy cached TE GroupedLinear pair bound to self.experts parameters."""
        w1_ptrs = []
        w2_ptrs = []
        b1_ptrs = []
        b2_ptrs = []
        for e in self.experts:
            sub1, sub2 = e[0], e[2]
            w1 = getattr(getattr(sub1, "original_layer", sub1), "weight")
            b1 = getattr(getattr(sub1, "original_layer", sub1), "bias", None)
            w2 = getattr(getattr(sub2, "original_layer", sub2), "weight")
            b2 = getattr(getattr(sub2, "original_layer", sub2), "bias", None)
            w1_ptrs.append((w1.data_ptr(), b1.data_ptr() if b1 is not None else 0))
            w2_ptrs.append((w2.data_ptr(), b2.data_ptr() if b2 is not None else 0))
            b1_ptrs.append(b1)
            b2_ptrs.append(b2)

        sig = (
            device.type,
            device.index,
            dtype,
            self.num_experts,
            self.dim,
            self.hidden_dim,
            has_b1,
            has_b2,
            tuple(w1_ptrs),
            tuple(w2_ptrs),
        )
        cached = self.__dict__.get("_te_grouped_cache")
        if cached is not None and cached[0] == sig:
            te_w1, te_w2 = cached[1], cached[2]
        else:
            te_w1 = _te.GroupedLinear(
                self.num_experts,
                self.dim,
                self.hidden_dim,
                bias=has_b1,
                params_dtype=dtype,
            ).to(device)
            te_w2 = _te.GroupedLinear(
                self.num_experts,
                self.hidden_dim,
                self.dim,
                bias=has_b2,
                params_dtype=dtype,
            ).to(device)
            for idx, e in enumerate(self.experts):
                sub1, sub2 = e[0], e[2]
                w1 = getattr(getattr(sub1, "original_layer", sub1), "weight")
                w2 = getattr(getattr(sub2, "original_layer", sub2), "weight")
                setattr(te_w1, f"weight{idx}", w1)
                setattr(te_w2, f"weight{idx}", w2)
                if has_b1:
                    setattr(te_w1, f"bias{idx}", b1_ptrs[idx])
                if has_b2:
                    setattr(te_w2, f"bias{idx}", b2_ptrs[idx])
            self.__dict__["_te_grouped_cache"] = (sig, te_w1, te_w2)

        te_w1.train(self.training)
        te_w2.train(self.training)
        return te_w1, te_w2

    def forward(
        ctx,
        x_2d: torch.Tensor,
        weight_3d: torch.Tensor,
        offs: torch.Tensor,
        drop_mask_col: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        out = torch._grouped_mm(x_c, weight_3d.transpose(1, 2), offs=offs)
        if drop_mask_col is not None:
            out.masked_fill_(drop_mask_col, 0.0)
        ctx.save_for_backward(x_c, weight_3d, offs, drop_mask_col)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, weight_3d, offs, drop_mask_col = ctx.saved_tensors
        go = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        if drop_mask_col is not None and go is grad_out:
            go = go.clone()
        if drop_mask_col is not None:
            go.masked_fill_(drop_mask_col, 0.0)
        if ctx.needs_input_grad[0]:
            gx = torch._grouped_mm(go, weight_3d, offs=offs)
            if drop_mask_col is not None:
                gx.masked_fill_(drop_mask_col, 0.0)
        else:
            gx = None
        gw = torch._grouped_mm(go.transpose(0, 1), x_c, offs=offs) if ctx.needs_input_grad[1] else None
        return gx, gw, None, None


_NVFP4_DEQUANT_SCRATCH: dict[torch.device, torch.Tensor] = {}


def _get_nvfp4_dequant_scratch(
    device: torch.device,
    dtype: torch.dtype,
    shape: tuple[int, int, int],
) -> torch.Tensor:
    """Return a single reused per-device scratch view for transient NVFP4 weight dequantization."""
    if device.type != "cuda" or (hasattr(torch, "compiler") and torch.compiler.is_compiling()):
        return torch.empty(shape, device=device, dtype=dtype)
    needed = int(shape[0]) * int(shape[1]) * int(shape[2])
    buf = _NVFP4_DEQUANT_SCRATCH.get(device)
    if buf is None or buf.dtype != dtype or buf.numel() < needed:
        buf = torch.empty((needed,), device=device, dtype=dtype)
        _NVFP4_DEQUANT_SCRATCH[device] = buf
    return buf[:needed].view(shape)


def _assemble_nvfp4_grouped_weights(
    packed_fp4: torch.Tensor,
    scale_fp4: torch.Tensor,
    w_bf16: torch.Tensor | None,
    target_dtype: torch.dtype,
    hadamard: bool,
) -> torch.Tensor:
    """Dequantize stacked 3D NVFP4 expert weights into shared scratch and optionally append BF16 suffix."""
    e_fp4 = int(packed_fp4.size(0))
    n_out = int(packed_fp4.size(1))
    k_in = int(packed_fp4.size(2)) * 2
    e_bf16 = 0 if w_bf16 is None else int(w_bf16.size(0))
    e_total = e_fp4 + e_bf16
    w_full = _get_nvfp4_dequant_scratch(packed_fp4.device, target_dtype, (e_total, n_out, k_in))
    nvfp4_dequantize_into(packed_fp4, scale_fp4, w_full[:e_fp4])
    if w_bf16 is not None:
        if hadamard:
            w_full[:e_fp4].copy_(fwht_16(w_full[:e_fp4]))
        w_full[e_fp4:].copy_(w_bf16.to(dtype=target_dtype))
    return w_full


def _grouped_gemm_fallback(
    x_2d: torch.Tensor,
    weight_3d: torch.Tensor,
    offs: torch.Tensor,
    *,
    transpose_w: bool,
) -> torch.Tensor:
    """CPU/FP32 reference fallback for grouped GEMM when ``torch._grouped_mm`` is unavailable."""
    n_out = int(weight_3d.size(1)) if transpose_w else int(weight_3d.size(2))
    out = torch.zeros((x_2d.size(0), n_out), device=x_2d.device, dtype=x_2d.dtype)
    starts = offs.tolist()
    prev = 0
    for e_i, end in enumerate(starts):
        if end > prev:
            w_e = weight_3d[e_i].t() if transpose_w else weight_3d[e_i]
            out[prev:end] = torch.mm(x_2d[prev:end], w_e)
        prev = end
    return out


class _NVFP4GroupedLinearFn(torch.autograd.Function):
    """Autograd-safe batched grouped GEMM over transient dequantized NVFP4 prefix + optional BF16 suffix."""

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        packed_fp4: torch.Tensor,
        scale_fp4: torch.Tensor,
        w_bf16: torch.Tensor | None,
        offs: torch.Tensor,
        drop_mask_col: torch.Tensor | None,
        hadamard: bool,
        use_grouped_mm: bool,
    ) -> torch.Tensor:
        rotate_x = bool(hadamard and w_bf16 is None)
        x_in = fwht_16(x_2d) if rotate_x else x_2d
        x_c = x_in if x_in.is_contiguous() else x_in.contiguous()
        w_full = _assemble_nvfp4_grouped_weights(packed_fp4, scale_fp4, w_bf16, x_c.dtype, bool(hadamard))
        if use_grouped_mm:
            out = torch._grouped_mm(x_c, w_full.transpose(1, 2), offs=offs)
        else:
            out = _grouped_gemm_fallback(x_c, w_full, offs, transpose_w=True)
        del w_full
        if drop_mask_col is not None:
            out.masked_fill_(drop_mask_col, 0.0)
        x_save = x_c if (w_bf16 is not None and w_bf16.requires_grad) else None
        ctx.save_for_backward(x_save, packed_fp4, scale_fp4, w_bf16, offs, drop_mask_col)
        ctx.hadamard = bool(hadamard)
        ctx.use_grouped_mm = bool(use_grouped_mm)
        ctx.e_fp4 = int(packed_fp4.size(0))
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_save, packed_fp4, scale_fp4, w_bf16, offs, drop_mask_col = ctx.saved_tensors
        go = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        if drop_mask_col is not None:
            if go is grad_out:
                go = go.clone()
            go.masked_fill_(drop_mask_col, 0.0)

        gx = None
        if ctx.needs_input_grad[0]:
            w_full = _assemble_nvfp4_grouped_weights(packed_fp4, scale_fp4, w_bf16, go.dtype, ctx.hadamard)
            if ctx.use_grouped_mm:
                gx = torch._grouped_mm(go, w_full, offs=offs)
            else:
                gx = _grouped_gemm_fallback(go, w_full, offs, transpose_w=False)
            del w_full
            if ctx.hadamard and w_bf16 is None:
                gx = fwht_16(gx)
            if drop_mask_col is not None:
                gx.masked_fill_(drop_mask_col, 0.0)

        gw_bf16 = None
        if w_bf16 is not None and ctx.needs_input_grad[3] and x_save is not None:
            if ctx.use_grouped_mm:
                gw_all = torch._grouped_mm(go.transpose(0, 1), x_save, offs=offs)
                gw_bf16 = gw_all[ctx.e_fp4 :].to(dtype=w_bf16.dtype).contiguous()
                del gw_all
            else:
                starts = offs.tolist()
                grads = []
                for e_i in range(ctx.e_fp4, ctx.e_fp4 + int(w_bf16.size(0))):
                    prev = starts[e_i - 1] if e_i > 0 else 0
                    end = starts[e_i]
                    if end > prev:
                        grads.append(torch.mm(go[prev:end].t(), x_save[prev:end]))
                    else:
                        grads.append(torch.zeros_like(w_bf16[0], dtype=go.dtype))
                gw_bf16 = torch.stack(grads, dim=0).to(dtype=w_bf16.dtype).contiguous()

        return gx, None, None, gw_bf16, None, None, None, None


@dataclass
class RoutingResult:
    """Unified routing statistics and assignment tensor container."""

    indices: torch.Tensor  # [B * T, top_k] expert indices
    weights: torch.Tensor  # [B * T, top_k] normalized routing weights
    accepted_mask: torch.Tensor  # [B * T, top_k] boolean mask of tokens accepted by expert capacity
    requested_counts: torch.Tensor  # [num_experts] total tokens requesting each expert
    accepted_counts: torch.Tensor  # [num_experts] tokens actually accepted into capacity
    dropped_counts: torch.Tensor  # [num_experts] tokens dropped due to capacity overflow


class SwiGLUFFN(nn.Module):
    """Fused SwiGLU expert / MLP block backed by ``fast_swiglu``."""

    def __init__(self, dim: int, hidden_dim: int, linear_cls: Any = nn.Linear, bias: bool = True) -> None:
        super().__init__()
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.gate_proj = linear_cls(self.dim, self.hidden_dim, bias=bias)
        self.up_proj = linear_cls(self.dim, self.hidden_dim, bias=bias)
        self.down_proj = linear_cls(self.hidden_dim, self.dim, bias=bias)

    def hidden_activation(self, x: torch.Tensor) -> torch.Tensor:
        """Compute gated SwiGLU hidden activations ``silu(gate(x)) * up(x)``."""
        return fast_swiglu(self.gate_proj(x), self.up_proj(x))

    def forward_with_hidden(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(output, hidden_activation)`` for online centroid/Oja statistics."""
        h = self.hidden_activation(x)
        return self.down_proj(h), h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.hidden_activation(x))


class MoE_FFN(nn.Module):
    def __init__(
        self,
        dim: int,
        num_experts: int = NUM_EXPERTS,
        top_k: int = TOP_K_EXPERTS,
        use_fp4: bool = False,
        use_fp8: bool = False,
        shared_expert: bool = SHARED_EXPERT,
        shared_scale: float = SHARED_EXPERT_SCALE,
        use_sparse_eval: bool = True,
        subspace_dirs: int | None = None,
        num_plastic_experts: int = 0,
        factored_plastic_routing: bool = False,
        loop_step_conditioning: bool = False,
        use_swiglu: bool = False,
        plastic_top_k: int = 1,
    ):
        super().__init__()
        self.dim = dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.use_fp4 = use_fp4
        self.use_fp8 = use_fp8
        self.shared_expert = shared_expert
        self.shared_scale = shared_scale
        self.use_sparse_eval = use_sparse_eval
        self.use_swiglu = bool(use_swiglu)
        self.plastic_top_k = max(1, int(plastic_top_k))
        self.num_plastic_experts = int(num_plastic_experts)
        if self.num_plastic_experts < 0 or self.num_plastic_experts >= num_experts:
            raise ValueError(
                f"num_plastic_experts must be in [0, num_experts - 1]; got {self.num_plastic_experts} for {num_experts}"
            )
        self.num_logic_experts = int(num_experts) - self.num_plastic_experts
        self.factored_plastic_routing = bool(factored_plastic_routing)
        self.loop_step_conditioning = bool(loop_step_conditioning)
        self.dense_core_only: bool = False
        self.routed_expert_scale: float = 1.0

        Linear = FP8Linear if use_fp8 else (FP4Linear if use_fp4 else nn.Linear)
        hidden_dim = dim * EXPERT_HIDDEN_MULTIPLIER
        self.hidden_dim = hidden_dim
        self.subspace_dirs = max(1, int(CENTROID_SUBSPACE_DIRS if subspace_dirs is None else subspace_dirs))

        def _make_expert() -> nn.Module:
            if self.use_swiglu:
                return SwiGLUFFN(dim, hidden_dim, linear_cls=Linear, bias=True)
            return nn.Sequential(
                Linear(dim, hidden_dim),
                FastGELU(),
                Linear(hidden_dim, dim),
            )

        self.experts = nn.ModuleList([_make_expert() for _ in range(num_experts)])

        # Shared Expert: always processes every token with fixed scale
        if self.shared_expert:
            self.shared = _make_expert()
        else:
            self.shared = None

        self.router = nn.Linear(dim, num_experts)
        if self.loop_step_conditioning:
            self.loop_router_proj: nn.Linear | None = nn.Linear(2, num_experts)
            nn.init.zeros_(self.loop_router_proj.weight)
            nn.init.zeros_(self.loop_router_proj.bias)
        else:
            self.loop_router_proj = None
        self.register_buffer("expert_bias", torch.zeros(num_experts))
        self.register_buffer("expert_load_ratio", torch.ones(num_experts))
        self.register_buffer("last_centroids", torch.zeros(num_experts, dim))
        self.register_buffer("last_hidden_centroids", torch.zeros(num_experts, hidden_dim))
        self.register_buffer("last_contrastive_centroids", torch.zeros(num_experts, dim))
        self.register_buffer("last_hidden_contrastive_centroids", torch.zeros(num_experts, hidden_dim))
        self.register_buffer("last_input_subspace", torch.zeros(num_experts, dim, self.subspace_dirs))
        self.register_buffer("last_hidden_subspace", torch.zeros(num_experts, hidden_dim, self.subspace_dirs))
        self.last_counts = None
        self.last_requested_counts = None
        self.last_accepted_counts = None
        self.last_dropped_counts = None
        self.last_target = None
        self._recorded_centroids_snapshot: torch.Tensor | None = None
        self._recorded_hidden_snapshot: torch.Tensor | None = None
        self._oja_probe_cache: dict[tuple[int, int, int, str, int | None], torch.Tensor] = {}
        self._skip_subspace_stats: bool = False
        self._expert_surprise_ema: torch.Tensor | None = None
        self._expert_surprise_count: torch.Tensor | None = None
        self.register_buffer("_overflow_counter", torch.tensor(0, dtype=torch.long), persistent=False)
        self.register_buffer("_global_step", torch.tensor(0, dtype=torch.long))

    def _get_packed_expert_weights(self, w_list: list[torch.Tensor], cache_attr: str) -> torch.Tensor:
        """Return a zero-copy [E, d_out, d_in] view backed by unified contiguous expert Parameter storage."""
        if not w_list:
            raise ValueError("Expected non-empty expert weight list")
        w0 = w_list[0]
        is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
        if (
            is_compiling
            or w0.is_meta
            or any(
                not isinstance(w, torch.Tensor)
                or type(w) is not nn.Parameter
                or w.is_meta
                or w.is_inference()
                or w.device != w0.device
                or w.dtype != w0.dtype
                or w.shape != w0.shape
                or not w.is_contiguous()
                or hasattr(w, "_fp8_tensor")
                or hasattr(w, "packed_weight")
                for w in w_list
            )
        ):
            return torch.stack(w_list, dim=0)

        num_e = len(w_list)
        target_shape = (num_e, *w0.shape)
        buf: torch.Tensor | None = getattr(self, cache_attr, None)
        step_bytes = w0.numel() * w0.element_size()
        packed_ok = (
            buf is not None
            and buf.shape == target_shape
            and buf.device == w0.device
            and buf.dtype == w0.dtype
            and buf.is_contiguous()
            and step_bytes > 0
            and all(w.data_ptr() == buf.data_ptr() + i * step_bytes for i, w in enumerate(w_list))
        )
        if not packed_ok:
            with torch.inference_mode(False), torch.no_grad():
                buf = torch.empty(target_shape, device=w0.device, dtype=w0.dtype)
                for i, w in enumerate(w_list):
                    buf[i].copy_(w.data)
                    w.data = buf[i]
                setattr(self, cache_attr, buf)
        if torch.is_grad_enabled() and any(w.requires_grad for w in w_list):
            return _ZeroCopyPackedStack.apply(buf, *w_list)
        return buf

    def _get_oja_probe(self, d_in: int, k_dirs: int, device: torch.device) -> torch.Tensor:
        """Return deterministic orthonormal seed probe [E, d_in, k_dirs] in FP32 without per-step overhead."""
        cache = getattr(self, "_oja_probe_cache", None)
        if cache is None:
            cache = {}
            self._oja_probe_cache = cache
        key = (self.num_experts, int(d_in), int(k_dirs), device.type, device.index)
        probe = cache.get(key)
        if probe is None:
            gen = torch.Generator(device="cpu").manual_seed(1337 + int(d_in) * 17 + int(k_dirs))
            raw = torch.randn(self.num_experts, int(d_in), int(k_dirs), generator=gen, dtype=torch.float32)
            probe = _orthonormalize_subspace_batch(raw).to(device=device)
            cache[key] = probe
        return probe

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        for buf_name in (
            "last_hidden_centroids",
            "last_contrastive_centroids",
            "last_hidden_contrastive_centroids",
            "last_input_subspace",
            "last_hidden_subspace",
        ):
            key = prefix + buf_name
            if key not in state_dict and buf_name in self._buffers and self._buffers[buf_name] is not None:
                state_dict[key] = self._buffers[buf_name].clone()
            elif key in state_dict and buf_name in ("last_input_subspace", "last_hidden_subspace"):
                loaded = state_dict[key]
                target = self._buffers.get(buf_name)
                if target is not None and loaded.ndim == 3 and loaded.shape[:2] == target.shape[:2]:
                    if loaded.shape[2] > target.shape[2]:
                        state_dict[key] = loaded[:, :, : target.shape[2]].contiguous()
                    elif loaded.shape[2] < target.shape[2]:
                        pad_k = target.shape[2] - loaded.shape[2]
                        padded = torch.cat(
                            [
                                loaded,
                                torch.zeros(
                                    loaded.shape[0], loaded.shape[1], pad_k, dtype=loaded.dtype, device=loaded.device
                                ),
                            ],
                            dim=-1,
                        )
                        state_dict[key] = _orthonormalize_subspace_batch(padded)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if getattr(self, "last_centroids", None) is not None:
            self._recorded_centroids_snapshot = self.last_centroids.detach().clone()
        if getattr(self, "last_hidden_centroids", None) is not None:
            self._recorded_hidden_snapshot = self.last_hidden_centroids.detach().clone()
        self._nograd_swiglu_stack_cache = None
        self._fast_single_token_decode_cache = None

    @property
    def overflow_counter(self) -> int:
        buffers = self.__dict__.get("_buffers")
        if buffers is not None and "_overflow_counter" in buffers and buffers["_overflow_counter"] is not None:
            return int(buffers["_overflow_counter"].item())
        return 0

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "overflow_counter":
            buffers = self.__dict__.get("_buffers")
            if buffers is not None and "_overflow_counter" in buffers and buffers["_overflow_counter"] is not None:
                if isinstance(value, torch.Tensor):
                    buffers["_overflow_counter"].copy_(
                        value.to(dtype=torch.long, device=buffers["_overflow_counter"].device)
                    )
                else:
                    buffers["_overflow_counter"].fill_(int(value))
                return
            value = torch.tensor(int(value), dtype=torch.long)
            super().__setattr__("_overflow_counter", value)
            return
        if name == "_global_step" and not isinstance(value, torch.Tensor):
            buffers = self.__dict__.get("_buffers")
            if buffers is not None and "_global_step" in buffers and buffers["_global_step"] is not None:
                buffers["_global_step"].fill_(int(value))
                return
            value = torch.tensor(int(value), dtype=torch.long)
        super().__setattr__(name, value)

    def _apply_loop_and_surprise(
        self,
        logits: torch.Tensor,
        *,
        loop_context: tuple[float, float] | torch.Tensor | None = None,
        surprise_bonus: float = 0.0,
    ) -> torch.Tensor:
        out = logits
        if self.loop_router_proj is not None and loop_context is not None:
            if isinstance(loop_context, torch.Tensor):
                ctx_t = loop_context.to(device=logits.device, dtype=logits.dtype)
            else:
                ctx_t = torch.tensor(
                    [float(loop_context[0]), float(loop_context[1])],
                    device=logits.device,
                    dtype=logits.dtype,
                )
            if ctx_t.ndim == 1:
                ctx_t = ctx_t.view(*([1] * (logits.ndim - 1)), 2)
            out = out + self.loop_router_proj(ctx_t)
        if surprise_bonus != 0.0 and self.num_plastic_experts > 0:
            bonus_vec = torch.zeros(self.num_experts, device=logits.device, dtype=logits.dtype)
            bonus_vec[self.num_logic_experts :] = float(surprise_bonus)
            out = out + bonus_vec
        return out

    def _select_top_k(
        self,
        biased_logits: torch.Tensor,
        gate_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.factored_plastic_routing and self.num_plastic_experts > 0 and self.top_k >= 2:
            k_plastic = min(self.num_plastic_experts, self.plastic_top_k, self.top_k - 1)
            k_logic = min(self.num_logic_experts, self.top_k - k_plastic)
            _, logic_idx = torch.topk(biased_logits[..., : self.num_logic_experts], k_logic, dim=-1)
            _, plastic_idx = torch.topk(biased_logits[..., self.num_logic_experts :], k_plastic, dim=-1)
            top_idx = torch.cat([logic_idx, plastic_idx + self.num_logic_experts], dim=-1)
        else:
            _, top_idx = torch.topk(biased_logits, self.top_k, dim=-1)
        weights = torch.gather(gate_weights, dim=-1, index=top_idx)
        observer = getattr(self, "_route_observer", None)
        if observer is not None:
            observer(top_idx.detach(), gate_weights.detach())
        if self.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return top_idx, weights

    def logic_expert_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for idx in range(self.num_logic_experts):
            params.extend(self.experts[idx].parameters())
        if self.shared is not None:
            params.extend(self.shared.parameters())
        return params

    def plastic_expert_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for idx in range(self.num_logic_experts, self.num_experts):
            params.extend(self.experts[idx].parameters())
        return params

    def freeze_logic_experts(self, *, freeze_router: bool = True) -> None:
        for p in self.logic_expert_parameters():
            p.requires_grad_(False)
        for p in self.plastic_expert_parameters():
            p.requires_grad_(True)
        if freeze_router:
            for p in self.router.parameters():
                p.requires_grad_(False)
            if self.loop_router_proj is not None:
                for p in self.loop_router_proj.parameters():
                    p.requires_grad_(False)

    def unfreeze_all_experts(self) -> None:
        for p in self.parameters():
            p.requires_grad_(True)

    def enable_grouped_expert_lora(
        self,
        rank: int = 8,
        alpha: float = 16.0,
        *,
        dtype: torch.dtype | None = None,
    ) -> int:
        """Attach stacked 3D low-rank QLoRA adapters across all SwiGLU experts (step-0 identity)."""
        r = max(1, int(rank))
        if not self.experts or not all(isinstance(e, SwiGLUFFN) for e in self.experts):
            raise ValueError("enable_grouped_expert_lora requires SwiGLUFFN experts.")
        e0 = self.experts[0]
        ref_mod = e0.gate_proj
        dev = (
            ref_mod.packed_weight.device
            if hasattr(ref_mod, "packed_weight")
            else ref_mod.weight.device
        )
        dt = dtype if dtype is not None else (torch.bfloat16 if dev.type == "cuda" else torch.float32)
        E = int(self.num_experts)
        D = int(self.dim)
        H = int(self.hidden_dim)

        def _make_pair(in_d: int, out_d: int) -> tuple[nn.Parameter, nn.Parameter]:
            a = torch.empty((E, r, in_d), device=dev, dtype=dt)
            nn.init.normal_(a, mean=0.0, std=1.0 / math.sqrt(float(max(1, in_d))))
            b = torch.zeros((E, out_d, r), device=dev, dtype=dt)
            return nn.Parameter(a), nn.Parameter(b)

        self.expert_lora_gate_A, self.expert_lora_gate_B = _make_pair(D, H)
        self.expert_lora_up_A, self.expert_lora_up_B = _make_pair(D, H)
        self.expert_lora_down_A, self.expert_lora_down_B = _make_pair(H, D)
        self.expert_lora_rank = r
        self.expert_lora_scale = float(alpha) / float(r)
        self._fast_single_token_decode_cache = None
        return sum(p.numel() for p in self.grouped_expert_lora_parameters())

    def grouped_expert_lora_parameters(self) -> list[nn.Parameter]:
        if int(getattr(self, "expert_lora_rank", 0)) <= 0:
            return []
        out: list[nn.Parameter] = []
        for attr in (
            "expert_lora_gate_A",
            "expert_lora_gate_B",
            "expert_lora_up_A",
            "expert_lora_up_B",
            "expert_lora_down_A",
            "expert_lora_down_B",
        ):
            p = getattr(self, attr, None)
            if isinstance(p, nn.Parameter):
                out.append(p)
        return out

    def _apply_grouped_lora_delta(
        self,
        x_g: torch.Tensor,
        lora_A: nn.Parameter,
        lora_B: nn.Parameter,
        offs: torch.Tensor,
        kept_counts: torch.Tensor,
        drop_mask_col: torch.Tensor | None,
        use_gmm: bool,
    ) -> torch.Tensor:
        """Compute grouped low-rank delta (x_g @ A_e^T) @ B_e^T * scale without materializing 3D gathers."""
        scale = float(getattr(self, "expert_lora_scale", 1.0))
        dt = x_g.dtype
        r = int(lora_A.size(1))
        if use_gmm and (r % 16 == 0) and hasattr(torch, "_grouped_mm") and x_g.is_cuda:
            a_t = lora_A.to(dt).transpose(1, 2)
            b_t = lora_B.to(dt).transpose(1, 2)
            mid = torch._grouped_mm(x_g.contiguous(), a_t, offs=offs)
            delta = torch._grouped_mm(mid.contiguous(), b_t, offs=offs) * scale
            if drop_mask_col is not None:
                delta = delta.masked_fill(drop_mask_col, 0.0)
            return delta

        c_list = kept_counts.tolist()
        total_kept = int(sum(c_list))
        out_dim = int(lora_B.size(1))
        chunks: list[torch.Tensor] = []
        pos = 0
        for e_i, cnt in enumerate(c_list):
            if cnt > 0:
                x_e = x_g[pos : pos + cnt]
                mid_e = torch.mm(x_e, lora_A[e_i].to(dt).t())
                chunks.append(torch.mm(mid_e, lora_B[e_i].to(dt).t()) * scale)
                pos += cnt
        if chunks:
            delta_kept = torch.cat(chunks, dim=0)
        else:
            delta_kept = x_g.new_zeros((0, out_dim))
        rem = int(x_g.size(0)) - total_kept
        if rem > 0:
            delta_kept = torch.cat([delta_kept, x_g.new_zeros((rem, out_dim))], dim=0)
        return delta_kept

    def plasticity_stats(self) -> dict[str, Any]:
        counts = self.last_counts.tolist() if self.last_counts is not None else [0] * self.num_experts
        logic_toks = sum(counts[: self.num_logic_experts])
        plastic_toks = sum(counts[self.num_logic_experts :])
        surp_ema = (
            [round(float(v), 5) for v in self._expert_surprise_ema.tolist()]
            if getattr(self, "_expert_surprise_ema", None) is not None
            else [0.0] * self.num_experts
        )
        return {
            "num_experts": self.num_experts,
            "num_logic_experts": self.num_logic_experts,
            "num_plastic_experts": self.num_plastic_experts,
            "factored_plastic_routing": self.factored_plastic_routing,
            "loop_step_conditioning": self.loop_step_conditioning,
            "logic_tokens": logic_toks,
            "plastic_tokens": plastic_toks,
            "counts": counts,
            "expert_surprise_ema": surp_ema,
        }

    @torch.no_grad()
    def record_expert_surprise(self, surprise: float, ema_decay: float = 0.9) -> None:
        """Attribute step-level JEV surprise onto recently active experts via EMA."""
        ema = getattr(self, "_expert_surprise_ema", None)
        cnt = getattr(self, "_expert_surprise_count", None)
        if ema is None or ema.numel() != self.num_experts:
            ema = torch.zeros(self.num_experts, dtype=torch.float32)
            cnt = torch.zeros(self.num_experts, dtype=torch.long)
            self._expert_surprise_ema = ema
            self._expert_surprise_count = cnt
        if self.last_counts is None or self.last_counts.numel() != self.num_experts:
            return
        counts_cpu = self.last_counts.detach().to(device="cpu", dtype=torch.float32)
        active = counts_cpu > 0
        if not bool(active.any().item()):
            return
        decay = min(0.999, max(0.0, float(ema_decay)))
        val = float(surprise)
        ema[active] = decay * ema[active] + (1.0 - decay) * val
        cnt[active] += counts_cpu[active].to(torch.long)

    @torch.no_grad()
    def diagnose_expert_overload(
        self,
        *,
        surprise_threshold: float = 0.2,
        rank_energy: float = 0.85,
    ) -> list[dict[str, Any]]:
        """Score each expert's spectral rank saturation and accumulated JEV surprise."""
        ema = getattr(self, "_expert_surprise_ema", None)
        if ema is None or ema.numel() != self.num_experts:
            ema = torch.zeros(self.num_experts, dtype=torch.float32)
        counts = self.last_counts.detach().to(device="cpu", dtype=torch.float32) if self.last_counts is not None else None
        tot_toks = float(counts.sum().item()) if counts is not None and float(counts.sum().item()) > 0 else 1.0

        diag: list[dict[str, Any]] = []
        for idx, exp in enumerate(self.experts):
            w = getattr(exp[0], "weight", None)
            if w is None and hasattr(exp[0], "original_layer"):
                w = getattr(exp[0].original_layer, "weight", None)
            eff_rank = 1
            rank_ratio = 0.0
            if w is not None and w.ndim == 2:
                try:
                    sv = torch.linalg.svdvals(w.detach().float().cpu())
                    s2 = sv**2
                    cum = torch.cumsum(s2, dim=0) / s2.sum().clamp_min(1e-12)
                    hits = (cum >= float(rank_energy)).nonzero()
                    eff_rank = int(hits[0].item()) + 1 if len(hits) > 0 else len(sv)
                    rank_ratio = float(eff_rank) / max(1.0, float(len(sv)))
                except Exception:
                    eff_rank = max(1, min(w.shape) // 2)
                    rank_ratio = 0.5
            surp = float(ema[idx].item())
            tok_share = (float(counts[idx].item()) / tot_toks) if counts is not None and idx < counts.numel() else 0.0
            overload = surp * (0.5 + rank_ratio)
            diag.append(
                {
                    "expert_idx": idx,
                    "partition": "plastic" if idx >= self.num_logic_experts else "logic",
                    "surprise_ema": round(surp, 5),
                    "effective_rank": eff_rank,
                    "rank_ratio": round(rank_ratio, 4),
                    "token_share": round(tok_share, 4),
                    "overload_score": round(overload, 5),
                    "overloaded": bool(surp >= float(surprise_threshold) and rank_ratio >= 0.4),
                }
            )
        return diag

    def _invalidate_packed_caches(self) -> None:
        """Detach packed BMM and NVFP4 buffers before mutating expert ModuleList topology."""
        for exp in self.experts:
            for p in exp.parameters():
                was_req = p.requires_grad
                p.data = p.data.detach().clone()
                p.requires_grad_(was_req)
            for mod in exp.modules():
                if isinstance(mod, NVFP4Linear):
                    mod.packed_weight = mod.packed_weight.detach().clone()
                    mod.scale = mod.scale.detach().clone()
        for attr in (
            "_w1_packed_storage",
            "_w2_packed_storage",
            "_wg_packed_storage",
            "_wu_packed_storage",
            "_wd_packed_storage",
            "_wg_suffix_packed",
            "_wu_suffix_packed",
            "_wd_suffix_packed",
            "_nograd_weight_stack_cache",
            "_nograd_swiglu_stack_cache",
            "_fast_single_token_decode_cache",
            "_nvfp4_decode_plan",
            "_nvfp4_gate_proj_packed_storage",
            "_nvfp4_gate_proj_scale_storage",
            "_nvfp4_up_proj_packed_storage",
            "_nvfp4_up_proj_scale_storage",
            "_nvfp4_down_proj_packed_storage",
            "_nvfp4_down_proj_scale_storage",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        self._oja_probe_cache = {}
        self._recorded_centroids_snapshot = None
        self._recorded_hidden_snapshot = None

    @staticmethod
    def _insert_row_in_tensor(t: torch.Tensor, insert_idx: int, new_row: torch.Tensor) -> torch.Tensor:
        return torch.cat([t[:insert_idx], new_row.unsqueeze(0), t[insert_idx:]], dim=0).contiguous()

    @torch.no_grad()
    def _resize_per_expert_buffers_insert(self, insert_idx: int, src_idx: int, *, halve_load: bool = False) -> None:
        buf_names = (
            "expert_bias",
            "expert_load_ratio",
            "last_centroids",
            "last_hidden_centroids",
            "last_contrastive_centroids",
            "last_hidden_contrastive_centroids",
            "last_input_subspace",
            "last_hidden_subspace",
        )
        for bname in buf_names:
            buf = self._buffers.get(bname)
            if buf is None:
                continue
            new_row = buf[src_idx].clone()
            updated = self._insert_row_in_tensor(buf, insert_idx, new_row)
            if halve_load and bname == "expert_load_ratio":
                updated[src_idx] = updated[src_idx] * 0.5
                updated[insert_idx] = updated[insert_idx] * 0.5
            self._buffers[bname] = updated

        for attr, default_val in (("_expert_surprise_ema", 0.0), ("_expert_surprise_count", 0)):
            arr = getattr(self, attr, None)
            if arr is not None and arr.ndim == 1:
                row = arr[src_idx].clone()
                if default_val == 0 and attr == "_expert_surprise_count":
                    row.zero_()
                setattr(self, attr, self._insert_row_in_tensor(arr, insert_idx, row))
        self.last_counts = None
        self.last_requested_counts = None
        self.last_accepted_counts = None
        self.last_dropped_counts = None

    @torch.no_grad()
    def _swap_experts_state(self, idx_a: int, idx_b: int) -> None:
        if idx_a == idx_b:
            return
        exps = list(self.experts)
        exps[idx_a], exps[idx_b] = exps[idx_b], exps[idx_a]
        self.experts = nn.ModuleList(exps)

        for proj in (self.router, self.loop_router_proj):
            if proj is None:
                continue
            proj.weight.data[[idx_a, idx_b]] = proj.weight.data[[idx_b, idx_a]]
            if proj.bias is not None:
                proj.bias.data[[idx_a, idx_b]] = proj.bias.data[[idx_b, idx_a]]

        for bname in (
            "expert_bias",
            "expert_load_ratio",
            "last_centroids",
            "last_hidden_centroids",
            "last_contrastive_centroids",
            "last_hidden_contrastive_centroids",
            "last_input_subspace",
            "last_hidden_subspace",
        ):
            buf = self._buffers.get(bname)
            if buf is not None:
                buf[[idx_a, idx_b]] = buf[[idx_b, idx_a]]

        for attr in ("_expert_surprise_ema", "_expert_surprise_count"):
            arr = getattr(self, attr, None)
            if arr is not None and arr.ndim == 1 and max(idx_a, idx_b) < arr.numel():
                arr[[idx_a, idx_b]] = arr[[idx_b, idx_a]]

    @staticmethod
    def _expand_linear_outputs_insert(
        proj: nn.Linear,
        insert_idx: int,
        src_idx: int,
        *,
        bias_pair_shift: float = 0.0,
        new_bias_offset: float = 0.0,
    ) -> nn.Linear:
        in_f = proj.in_features
        out_f = proj.out_features
        has_bias = proj.bias is not None
        new_proj = nn.Linear(in_f, out_f + 1, bias=has_bias, device=proj.weight.device, dtype=proj.weight.dtype)
        with torch.no_grad():
            w_row = proj.weight.data[src_idx : src_idx + 1].clone()
            new_proj.weight.data.copy_(
                torch.cat([proj.weight.data[:insert_idx], w_row, proj.weight.data[insert_idx:]], dim=0)
            )
            if has_bias and proj.bias is not None and new_proj.bias is not None:
                b_val = proj.bias.data[src_idx : src_idx + 1].clone() + float(new_bias_offset)
                new_proj.bias.data.copy_(
                    torch.cat([proj.bias.data[:insert_idx], b_val, proj.bias.data[insert_idx:]], dim=0)
                )
                if bias_pair_shift != 0.0:
                    parent_pos = src_idx if insert_idx > src_idx else src_idx + 1
                    new_proj.bias.data[parent_pos] += float(bias_pair_shift)
                    new_proj.bias.data[insert_idx] += float(bias_pair_shift)
        return new_proj

    @torch.no_grad()
    def split_expert(
        self,
        expert_idx: int,
        *,
        noise_scale: float = 1e-3,
        max_experts: int = 16,
    ) -> dict[str, Any]:
        """Expert Mitosis: clone an overloaded expert with symmetric orthogonal splitting."""
        idx = int(expert_idx)
        if idx < 0 or idx >= self.num_experts:
            raise ValueError(f"expert_idx {idx} out of bounds [0, {self.num_experts})")
        if self.num_experts >= int(max_experts):
            raise ValueError(f"Cannot split expert: num_experts={self.num_experts} >= max_experts={max_experts}")

        self._invalidate_packed_caches()
        is_plastic = idx >= self.num_logic_experts
        insert_idx = self.num_experts if is_plastic else self.num_logic_experts

        parent = self.experts[idx]
        child = copy.deepcopy(parent)

        # Symmetric orthogonal split along primary activation centroid / subspace direction
        p_mod = getattr(parent, "gate_proj", parent[0] if isinstance(parent, nn.Sequential) else None)
        c_mod = getattr(child, "gate_proj", child[0] if isinstance(child, nn.Sequential) else None)
        w0_p = getattr(p_mod, "weight", None)
        w0_c = getattr(c_mod, "weight", None)
        if w0_p is not None and w0_c is not None and w0_p.ndim == 2:
            sub_dir = self.last_input_subspace[idx, :, 0].float()
            if float(sub_dir.norm().item()) <= 1e-6:
                sub_dir = self.last_centroids[idx].float()
            if float(sub_dir.norm().item()) <= 1e-6:
                gen = torch.Generator(device="cpu").manual_seed(4242 + idx * 31 + self.num_experts)
                sub_dir = torch.randn(w0_p.size(1), generator=gen, dtype=torch.float32)
            u = F.normalize(sub_dir.to(device=w0_p.device, dtype=torch.float32), p=2, dim=0)
            gen_h = torch.Generator(device="cpu").manual_seed(7777 + idx * 17 + self.num_experts)
            v = torch.randn(w0_p.size(0), generator=gen_h, dtype=torch.float32).to(device=w0_p.device)
            v = F.normalize(v, p=2, dim=0)
            delta = (float(noise_scale) * torch.outer(v, u)).to(dtype=w0_p.dtype)
            w0_p.data.add_(delta)
            w0_c.data.sub_(delta)

        exps = list(self.experts)
        exps.insert(insert_idx, child)
        self.experts = nn.ModuleList(exps)

        # Preserve softmax mass across parent + child: bias -= ln(2) on both
        self.router = self._expand_linear_outputs_insert(
            self.router,
            insert_idx,
            idx,
            bias_pair_shift=-math.log(2.0),
        )
        if self.loop_router_proj is not None:
            self.loop_router_proj = self._expand_linear_outputs_insert(
                self.loop_router_proj,
                insert_idx,
                idx,
                bias_pair_shift=0.0,
            )

        self._resize_per_expert_buffers_insert(insert_idx, idx, halve_load=True)
        self.num_experts += 1
        if is_plastic:
            self.num_plastic_experts += 1
        else:
            self.num_logic_experts += 1

        return {
            "mutation": "expert_mitosis",
            "parent_idx": idx,
            "child_idx": insert_idx,
            "partition": "plastic" if is_plastic else "logic",
            "num_experts": self.num_experts,
            "num_logic_experts": self.num_logic_experts,
            "num_plastic_experts": self.num_plastic_experts,
        }

    @torch.no_grad()
    def promote_plastic_expert(
        self,
        plastic_offset: int = 0,
        *,
        spawn_fresh_plastic: bool = True,
        max_experts: int = 16,
        noise_scale: float = 5e-3,
    ) -> dict[str, Any]:
        """Promote a converged Plastic Expert into the frozen Logic partition and optionally spawn a new Plastic Expert."""
        if self.num_plastic_experts < 1:
            raise ValueError("Cannot promote plastic expert: num_plastic_experts == 0")
        off = int(plastic_offset)
        if off < 0 or off >= self.num_plastic_experts:
            raise ValueError(f"plastic_offset {off} out of bounds [0, {self.num_plastic_experts})")

        self._invalidate_packed_caches()
        src_idx = self.num_logic_experts + off
        dst_idx = self.num_logic_experts
        if src_idx != dst_idx:
            self._swap_experts_state(src_idx, dst_idx)

        self.num_logic_experts += 1
        spawned_idx: int | None = None

        if spawn_fresh_plastic and self.num_experts < int(max_experts):
            donor_idx = dst_idx
            fresh = copy.deepcopy(self.experts[donor_idx])
            w0_f = getattr(fresh[0], "weight", None)
            if w0_f is not None and w0_f.ndim == 2:
                gen = torch.Generator(device="cpu").manual_seed(9001 + self.num_experts * 19)
                pert = torch.randn(w0_f.shape, generator=gen, dtype=torch.float32).to(device=w0_f.device)
                q = self.last_input_subspace[donor_idx].float().to(device=w0_f.device)
                if float(q.norm().item()) > 1e-6:
                    # Keep fresh plastic weights orthogonal to donor activation subspace
                    pert = pert - (pert @ q) @ q.T
                pert = pert * (float(noise_scale) / max(1e-6, float(pert.norm().item())) * math.sqrt(w0_f.numel()))
                w0_f.data.add_(pert.to(dtype=w0_f.dtype))

            spawned_idx = self.num_experts
            exps = list(self.experts)
            exps.append(fresh)
            self.experts = nn.ModuleList(exps)

            self.router = self._expand_linear_outputs_insert(
                self.router,
                spawned_idx,
                donor_idx,
                new_bias_offset=-0.25,
            )
            if self.loop_router_proj is not None:
                self.loop_router_proj = self._expand_linear_outputs_insert(
                    self.loop_router_proj,
                    spawned_idx,
                    donor_idx,
                )
            self._resize_per_expert_buffers_insert(spawned_idx, donor_idx, halve_load=False)
            if self._expert_surprise_ema is not None and spawned_idx < self._expert_surprise_ema.numel():
                self._expert_surprise_ema[spawned_idx] = 0.0
            self.num_experts += 1
        else:
            self.num_plastic_experts -= 1
            self.last_counts = None

        return {
            "mutation": "plastic_promotion",
            "promoted_idx": dst_idx,
            "spawned_plastic_idx": spawned_idx,
            "num_experts": self.num_experts,
            "num_logic_experts": self.num_logic_experts,
            "num_plastic_experts": self.num_plastic_experts,
        }

    @staticmethod
    def _submod_weight_bias(submod: nn.Module) -> tuple[Any, Any]:
        if hasattr(submod, "original_layer"):
            orig = submod.original_layer
            return getattr(orig, "weight", None), getattr(orig, "bias", None)
        return getattr(submod, "weight", None), getattr(submod, "bias", None)

    @staticmethod
    def _projection_bias(proj):
        # NVFP4Linear.weight is a computed property, not a cheap metadata lookup.
        return getattr(getattr(proj, "original_layer", proj), "bias", None)

    def _has_fp8_weights(self):
        return any(
            not isinstance(m, NVFP4Linear) and hasattr(getattr(m, "weight", None), "_fp8_tensor")
            for m in self.experts.modules()
        )

    @staticmethod
    def _has_lora_adapter(submod: nn.Module) -> bool:
        return (
            hasattr(submod, "lora_A")
            and submod.lora_A is not None
            and hasattr(submod, "lora_B")
            and submod.lora_B is not None
        )

    def _check_swiglu_batchable(
        self,
        *,
        has_fp8_tensor: bool | None = None,
        has_packed_weight: bool | None = None,
    ) -> tuple[bool, bool, bool, bool]:
        """Return (can_batch_swiglu, all_bg, all_bu, all_bd) for SwiGLUFFN expert lists."""
        if not self.experts or not all(isinstance(e, SwiGLUFFN) for e in self.experts):
            return False, False, False, False
        if self.use_fp4:
            return False, False, False, False
        if has_fp8_tensor is None:
            has_fp8_tensor = self._has_fp8_weights()
        if has_packed_weight is None:
            has_packed_weight = any(hasattr(m, "packed_weight") for m in self.experts.modules())
        if has_fp8_tensor or has_packed_weight:
            return False, False, False, False
        for e in self.experts:
            if (
                self._has_lora_adapter(e.gate_proj)
                or self._has_lora_adapter(e.up_proj)
                or self._has_lora_adapter(e.down_proj)
            ):
                return False, False, False, False
            if (
                self._submod_weight_bias(e.gate_proj)[0] is None
                or self._submod_weight_bias(e.up_proj)[0] is None
                or self._submod_weight_bias(e.down_proj)[0] is None
            ):
                return False, False, False, False
        any_bg = any(self._submod_weight_bias(e.gate_proj)[1] is not None for e in self.experts)
        all_bg = all(self._submod_weight_bias(e.gate_proj)[1] is not None for e in self.experts)
        any_bu = any(self._submod_weight_bias(e.up_proj)[1] is not None for e in self.experts)
        all_bu = all(self._submod_weight_bias(e.up_proj)[1] is not None for e in self.experts)
        any_bd = any(self._submod_weight_bias(e.down_proj)[1] is not None for e in self.experts)
        all_bd = all(self._submod_weight_bias(e.down_proj)[1] is not None for e in self.experts)
        if (any_bg != all_bg) or (any_bu != all_bu) or (any_bd != all_bd):
            return False, False, False, False
        return True, all_bg, all_bu, all_bd

    def _check_swiglu_nvfp4_batchable(self) -> tuple[bool, int, bool, bool, bool, bool, bool, bool]:
        """Return ``(ok, e_fp4, all_bg, all_bu, all_bd, had_g, had_u, had_d)`` for NVFP4 prefix + optional BF16 suffix."""
        if not self.experts or not all(isinstance(e, SwiGLUFFN) for e in self.experts) or self.use_fp4:
            return False, 0, False, False, False, False, False, False
        if self._has_fp8_weights():
            return False, 0, False, False, False, False, False, False

        e_fp4 = 0
        seen_bf16 = False
        had_g: bool | None = None
        had_u: bool | None = None
        had_d: bool | None = None
        for e in self.experts:
            if (
                self._has_lora_adapter(e.gate_proj)
                or self._has_lora_adapter(e.up_proj)
                or self._has_lora_adapter(e.down_proj)
            ):
                return False, 0, False, False, False, False, False, False
            is_nv = (
                isinstance(e.gate_proj, NVFP4Linear)
                and isinstance(e.up_proj, NVFP4Linear)
                and isinstance(e.down_proj, NVFP4Linear)
            )
            if is_nv:
                if seen_bf16:
                    return False, 0, False, False, False, False, False, False
                hg = bool(e.gate_proj.hadamard)
                hu = bool(e.up_proj.hadamard)
                hd = bool(e.down_proj.hadamard)
                if had_g is None:
                    had_g, had_u, had_d = hg, hu, hd
                elif had_g != hg or had_u != hu or had_d != hd:
                    return False, 0, False, False, False, False, False, False
                e_fp4 += 1
            elif (
                isinstance(e.gate_proj, nn.Linear)
                and isinstance(e.up_proj, nn.Linear)
                and isinstance(e.down_proj, nn.Linear)
                and self._submod_weight_bias(e.gate_proj)[0] is not None
                and self._submod_weight_bias(e.up_proj)[0] is not None
                and self._submod_weight_bias(e.down_proj)[0] is not None
            ):
                seen_bf16 = True
            else:
                return False, 0, False, False, False, False, False, False

        if e_fp4 == 0:
            return False, 0, False, False, False, False, False, False

        any_bg = any(self._projection_bias(e.gate_proj) is not None for e in self.experts)
        all_bg = all(self._projection_bias(e.gate_proj) is not None for e in self.experts)
        any_bu = any(self._projection_bias(e.up_proj) is not None for e in self.experts)
        all_bu = all(self._projection_bias(e.up_proj) is not None for e in self.experts)
        any_bd = any(self._projection_bias(e.down_proj) is not None for e in self.experts)
        all_bd = all(self._projection_bias(e.down_proj) is not None for e in self.experts)
        if (any_bg != all_bg) or (any_bu != all_bu) or (any_bd != all_bd):
            return False, 0, False, False, False, False, False, False
        return True, e_fp4, all_bg, all_bu, all_bd, bool(had_g), bool(had_u), bool(had_d)

    def _get_nvfp4_packed_3d(self, proj_name: str, e_fp4: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Consolidate NVFP4 prefix ``packed_weight`` and ``scale`` into zero-copy 3D views."""
        p_list = [getattr(self.experts[i], proj_name).packed_weight for i in range(e_fp4)]
        s_list = [getattr(self.experts[i], proj_name).scale for i in range(e_fp4)]
        p0, s0 = p_list[0], s_list[0]
        p_cache_attr = f"_nvfp4_{proj_name}_packed_storage"
        s_cache_attr = f"_nvfp4_{proj_name}_scale_storage"
        buf_p = getattr(self, p_cache_attr, None)
        buf_s = getattr(self, s_cache_attr, None)
        target_p_shape = (e_fp4, *p0.shape)
        target_s_shape = (e_fp4, *s0.shape)
        step_p = p0.numel() * p0.element_size()
        step_s = s0.numel() * s0.element_size()
        packed_ok = (
            buf_p is not None
            and buf_s is not None
            and buf_p.shape == target_p_shape
            and buf_s.shape == target_s_shape
            and buf_p.device == p0.device
            and buf_s.device == s0.device
            and buf_p.dtype == p0.dtype
            and buf_s.dtype == s0.dtype
            and buf_p.is_contiguous()
            and buf_s.is_contiguous()
            and step_p > 0
            and step_s > 0
            and all(p.data_ptr() == buf_p.data_ptr() + i * step_p for i, p in enumerate(p_list))
            and all(s.data_ptr() == buf_s.data_ptr() + i * step_s for i, s in enumerate(s_list))
        )
        if not packed_ok:
            with torch.no_grad():
                buf_p = torch.empty(target_p_shape, device=p0.device, dtype=p0.dtype)
                buf_s = torch.empty(target_s_shape, device=s0.device, dtype=s0.dtype)
                for i in range(e_fp4):
                    buf_p[i].copy_(p_list[i])
                    buf_s[i].copy_(s_list[i])
                    mod = getattr(self.experts[i], proj_name)
                    mod.packed_weight = buf_p[i]
                    mod.scale = buf_s[i]
                setattr(self, p_cache_attr, buf_p)
                setattr(self, s_cache_attr, buf_s)
        return buf_p, buf_s

    def _selected_nvfp4_decode(self, x, ids, weights, validate):
        """Decode fully packed expert banks without CPU routing or padding to 16 rows."""
        if not self.experts or not isinstance(getattr(self.experts[0], "gate_proj", None), NVFP4Linear):
            return None
        count = len(self.experts)
        if self.use_fp4 or self.use_fp8 or getattr(self, "expert_lora_rank", 0):
            return None
        plan = self.__dict__.get("_nvfp4_decode_plan")
        if plan is not None and validate:
            # Packed views track in-place updates. Repack after a buffer or module swap.
            if len(plan[0]) != count or any(
                expert is not original or any(
                    expert._modules.get(name) is not proj or proj._buffers["packed_weight"] is not packed
                    or proj._buffers["scale"] is not scales or proj.hadamard != rotate
                    or proj._parameters.get("bias") is not bias or "lora_A" in proj._modules
                    or "lora_A" in proj._parameters
                    for name, proj, packed, scales, rotate, bias in checks
                )
                for expert, (original, checks) in zip(self.experts, plan[0])
            ):
                plan = self._nvfp4_decode_plan = None
        if plan is None or plan[1][0][0].device != x.device:
            ok, packed_count, *_ = self._check_swiglu_nvfp4_batchable()
            if not ok or packed_count != count:
                return None
            names = ("gate_proj", "up_proj", "down_proj")
            for expert in self.experts:
                for name in names:
                    proj = getattr(expert, name)
                    if (type(proj) is not NVFP4Linear or proj.packed_weight.device != x.device
                            or proj.scale.device != x.device or proj.in_features % 16):
                        return None
            banks = []
            for name in names:
                packed, scales = self._get_nvfp4_packed_3d(name, count)
                projections = [getattr(expert, name) for expert in self.experts]
                biases = [p.bias for p in projections] if projections[0].bias is not None else None
                banks.append((packed, scales, biases, projections[0].hadamard))
            checks = [(expert, [(name, p, p.packed_weight, p.scale, p.hadamard, p.bias)
                                for name in names for p in [getattr(expert, name)]]) for expert in self.experts]
            plan = self._nvfp4_decode_plan = (checks, banks)
        banks = plan[1]
        hg, hu, hd = (bank[3] for bank in banks)

        def project(rows, index):
            packed, scales, biases, _ = banks[index]
            bias = torch.stack(biases) if biases else None
            return nvfp4_selected_gemv(rows, packed, scales, ids, bias)

        rotated = fwht_16(x) if hg or hu else x
        gate = project(rotated if hg else x, 0)
        up = project(rotated if hu else x, 1)
        hidden = fast_swiglu(gate, up)
        routed = project(fwht_16(hidden) if hd else hidden, 2)
        out = (routed * weights[:, None].to(routed.dtype)).sum(0, keepdim=True)
        if self.shared_expert:
            out = out + (self.shared_scale * self.shared(x)).to(out.dtype)
        return out

    def _run_swiglu_nvfp4_grouped(
        self,
        flat_x: torch.Tensor,
        flat_idx: torch.Tensor,
        flat_vals: torch.Tensor,
        *,
        e_fp4: int,
        all_bg: bool,
        all_bu: bool,
        all_bd: bool,
        had_g: bool,
        had_u: bool,
        had_d: bool,
        capacity: int | None,
        need_stats: bool,
        need_subspace: bool,
        batch_in_oja: torch.Tensor | None,
        batch_hid_oja: torch.Tensor | None,
        batch_hid_sum: torch.Tensor | None,
        Q_in_cur: torch.Tensor | None,
        Q_hid_cur: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Run single-pass merged-top_k grouped SwiGLU MoE over NVFP4 logic + optional BF16 plastic experts."""
        N_tok, D = flat_x.shape
        pg, sg = self._get_nvfp4_packed_3d("gate_proj", e_fp4)
        pu, su = self._get_nvfp4_packed_3d("up_proj", e_fp4)
        pd, sd = self._get_nvfp4_packed_3d("down_proj", e_fp4)

        suf = self.experts[e_fp4:]
        wg_bf16 = (
            self._get_packed_expert_weights([self._submod_weight_bias(e.gate_proj)[0] for e in suf], "_wg_suffix_packed")
            if suf
            else None
        )
        wu_bf16 = (
            self._get_packed_expert_weights([self._submod_weight_bias(e.up_proj)[0] for e in suf], "_wu_suffix_packed")
            if suf
            else None
        )
        wd_bf16 = (
            self._get_packed_expert_weights([self._submod_weight_bias(e.down_proj)[0] for e in suf], "_wd_suffix_packed")
            if suf
            else None
        )

        autocast_on = torch.is_autocast_enabled(flat_x.device.type) if flat_x.is_cuda else torch.is_autocast_enabled()
        flat_x_nv = flat_x
        target_dt = sg.dtype if sg.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        if autocast_on and flat_x_nv.is_cuda and flat_x_nv.dtype != target_dt:
            flat_x_nv = flat_x_nv.to(target_dt)

        bg_2d = (
            torch.stack([self._projection_bias(e.gate_proj) for e in self.experts], dim=0).to(flat_x_nv.dtype)
            if all_bg
            else None
        )
        bu_2d = (
            torch.stack([self._projection_bias(e.up_proj) for e in self.experts], dim=0).to(flat_x_nv.dtype)
            if all_bu
            else None
        )
        bd_2d = (
            torch.stack([self._projection_bias(e.down_proj) for e in self.experts], dim=0).to(flat_x_nv.dtype)
            if all_bd
            else None
        )

        flat_e = flat_idx.reshape(-1)
        flat_w = flat_vals.reshape(-1)
        n_assign = int(flat_e.numel())
        tok_ids_all = torch.arange(N_tok, device=flat_x.device).repeat_interleave(self.top_k)
        k_ids_all = torch.arange(self.top_k, device=flat_x.device).repeat(N_tok)

        order_score = torch.argsort(flat_w.float(), descending=True, stable=True)
        exp_sort = torch.argsort(flat_e[order_score], stable=True)
        perm = order_score[exp_sort]
        sorted_exp = flat_e[perm]
        counts = torch.bincount(sorted_exp, minlength=self.num_experts)

        if capacity is not None and capacity < N_tok:
            cap_total = max(
                int(capacity),
                min(n_assign, int(math.ceil(n_assign / self.num_experts * MOE_CAPACITY_MULTIPLIER))),
            )
            starts = counts.cumsum(0) - counts
            pos_in_exp = torch.arange(n_assign, device=flat_x.device) - starts[sorted_exp]
            keep = pos_in_exp < cap_total
            keep_sort = (~keep).to(torch.int8).argsort(stable=True)
            perm_k = perm[keep_sort]
            kept_mask = keep[keep_sort]
            drop_mask_col: torch.Tensor | None = (~kept_mask).unsqueeze(1)
            kept_counts = counts.clamp(max=cap_total)
        else:
            perm_k = perm
            kept_mask = torch.ones_like(perm_k, dtype=torch.bool)
            drop_mask_col = None
            kept_counts = counts

        exp_k = flat_e[perm_k]
        tok_k = tok_ids_all[perm_k]
        offs = kept_counts.cumsum(0).to(torch.int32)

        accepted_counts = kept_counts if need_stats else None
        overflow_total = (counts - kept_counts).clamp_min(0).sum() if need_stats else None
        accepted_mask = None
        if need_stats:
            accepted_mask = torch.zeros((N_tok, self.top_k), dtype=torch.bool, device=flat_x.device)
            accepted_mask[tok_k, k_ids_all[perm_k]] = kept_mask

        x_g = flat_x_nv[tok_k]
        c_list = None
        if need_subspace and batch_in_oja is not None:
            with torch.no_grad(), torch.amp.autocast(device_type=flat_x.device.type, enabled=False):
                c_list = kept_counts.tolist()
                x_f = x_g.detach().float()
                pos = 0
                for e_i, cnt in enumerate(c_list):
                    if cnt > 0:
                        x_e = x_f[pos : pos + cnt]
                        batch_in_oja[e_i].add_(torch.mm(x_e.t(), torch.mm(x_e, Q_in_cur[e_i])))
                        pos += cnt

        sw_h_dim = int(pg.size(1))
        use_gmm = bool(
            hasattr(torch, "_grouped_mm")
            and flat_x_nv.is_cuda
            and flat_x_nv.dtype in (torch.bfloat16, torch.float16)
            and (D % 16 == 0)
            and (sw_h_dim % 16 == 0)
        )
        has_exp_lora = int(getattr(self, "expert_lora_rank", 0)) > 0
        g_pre = _NVFP4GroupedLinearFn.apply(x_g, pg, sg, wg_bf16, offs, drop_mask_col, had_g, use_gmm)
        u_pre = _NVFP4GroupedLinearFn.apply(x_g, pu, su, wu_bf16, offs, drop_mask_col, had_u, use_gmm)
        if has_exp_lora:
            g_pre = g_pre + self._apply_grouped_lora_delta(
                x_g, self.expert_lora_gate_A, self.expert_lora_gate_B, offs, kept_counts, drop_mask_col, use_gmm
            )
            u_pre = u_pre + self._apply_grouped_lora_delta(
                x_g, self.expert_lora_up_A, self.expert_lora_up_B, offs, kept_counts, drop_mask_col, use_gmm
            )
        if bg_2d is not None:
            g_pre = g_pre + bg_2d[exp_k]
        if bu_2d is not None:
            u_pre = u_pre + bu_2d[exp_k]
        h_sw = fast_swiglu(g_pre, u_pre)

        if need_subspace and batch_hid_oja is not None and batch_hid_sum is not None:
            with torch.no_grad(), torch.amp.autocast(device_type=flat_x.device.type, enabled=False):
                if c_list is None:
                    c_list = kept_counts.tolist()
                h_f = h_sw.detach().float()
                pos = 0
                for e_i, cnt in enumerate(c_list):
                    if cnt > 0:
                        h_e = h_f[pos : pos + cnt]
                        batch_hid_sum[e_i].add_(h_e.sum(dim=0))
                        batch_hid_oja[e_i].add_(torch.mm(h_e.t(), torch.mm(h_e, Q_hid_cur[e_i])))
                        pos += cnt

        y = _NVFP4GroupedLinearFn.apply(h_sw, pd, sd, wd_bf16, offs, drop_mask_col, had_d, use_gmm)
        if has_exp_lora:
            y = y + self._apply_grouped_lora_delta(
                h_sw, self.expert_lora_down_A, self.expert_lora_down_B, offs, kept_counts, drop_mask_col, use_gmm
            )
        if bd_2d is not None:
            y = y + bd_2d[exp_k]
        w_k = torch.where(kept_mask, flat_w[perm_k], flat_w.new_zeros(()))
        routed_out = torch.zeros_like(flat_x)
        routed_out = routed_out.index_add(0, tok_k, (y * w_k.unsqueeze(-1)).to(routed_out.dtype))
        return routed_out, accepted_counts, accepted_mask, overflow_total

    def _get_swiglu_weight_stacks(
        self,
        flat_x: torch.Tensor,
        all_bg: bool,
        all_bu: bool,
        all_bd: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Return aligned (flat_x, Wg, Wu, Wd, bg, bu, bd) 3D stacks for batched SwiGLU experts."""
        nograd = not torch.is_grad_enabled()
        # Identity matters even when the detached old parameter has not changed.
        # Inference tensors have no version counter, so never cache their stacks.
        params = tuple(
            t for e in self.experts for proj in (e.gate_proj, e.up_proj, e.down_proj)
            for t in self._submod_weight_bias(proj)
        ) if nograd else ()
        cache = getattr(self, "_nograd_swiglu_stack_cache", None) if nograd else None
        cache_hit = False
        if cache is not None:
            checks, stacks, previous = cache
            if len(params) == len(previous) and all(a is b for a, b in zip(params, previous)):
                ok = True
                for t, ptr, ver in checks:
                    if t.data_ptr() != ptr or t._version != ver:
                        ok = False
                        break
                if ok:
                    Wg_s, Wu_s, Wd_s, bg_s, bu_s, bd_s = stacks
                    cache_hit = True
        if not cache_hit:
            wg_list = [self._submod_weight_bias(e.gate_proj)[0] for e in self.experts]
            wu_list = [self._submod_weight_bias(e.up_proj)[0] for e in self.experts]
            wd_list = [self._submod_weight_bias(e.down_proj)[0] for e in self.experts]
            if nograd:
                with torch.inference_mode(False), torch.no_grad():
                    if flat_x.is_cuda:
                        Wg_s = self._get_packed_expert_weights(wg_list, "_wg_packed_storage")
                        Wu_s = self._get_packed_expert_weights(wu_list, "_wu_packed_storage")
                        Wd_s = self._get_packed_expert_weights(wd_list, "_wd_packed_storage")
                    else:
                        Wg_s = torch.stack(wg_list, dim=0)
                        Wu_s = torch.stack(wu_list, dim=0)
                        Wd_s = torch.stack(wd_list, dim=0)
                    bg_s = (
                        torch.stack([self._submod_weight_bias(e.gate_proj)[1] for e in self.experts], dim=0).unsqueeze(1)
                        if all_bg
                        else None
                    )
                    bu_s = (
                        torch.stack([self._submod_weight_bias(e.up_proj)[1] for e in self.experts], dim=0).unsqueeze(1)
                        if all_bu
                        else None
                    )
                    bd_s = (
                        torch.stack([self._submod_weight_bias(e.down_proj)[1] for e in self.experts], dim=0).unsqueeze(1)
                        if all_bd
                        else None
                    )
                tensors = [t for t in params if t is not None]
                if any(t.is_inference() for t in tensors):
                    self._nograd_swiglu_stack_cache = None
                else:
                    self._nograd_swiglu_stack_cache = (
                        tuple((t, t.data_ptr(), t._version) for t in tensors),
                        (Wg_s, Wu_s, Wd_s, bg_s, bu_s, bd_s),
                        params,
                    )
            else:
                if getattr(self, "_nograd_swiglu_stack_cache", None) is not None:
                    self._nograd_swiglu_stack_cache = None
                Wg_s = self._get_packed_expert_weights(wg_list, "_wg_packed_storage")
                Wu_s = self._get_packed_expert_weights(wu_list, "_wu_packed_storage")
                Wd_s = self._get_packed_expert_weights(wd_list, "_wd_packed_storage")
                bg_s = (
                    torch.stack([self._submod_weight_bias(e.gate_proj)[1] for e in self.experts], dim=0).unsqueeze(1)
                    if all_bg
                    else None
                )
                bu_s = (
                    torch.stack([self._submod_weight_bias(e.up_proj)[1] for e in self.experts], dim=0).unsqueeze(1)
                    if all_bu
                    else None
                )
                bd_s = (
                    torch.stack([self._submod_weight_bias(e.down_proj)[1] for e in self.experts], dim=0).unsqueeze(1)
                    if all_bd
                    else None
                )

        autocast_on = torch.is_autocast_enabled(flat_x.device.type) if flat_x.is_cuda else torch.is_autocast_enabled()
        x_out = flat_x
        if autocast_on and Wg_s.dtype in (torch.bfloat16, torch.float16) and x_out.dtype != Wg_s.dtype:
            x_out = x_out.to(Wg_s.dtype)
        elif Wg_s.dtype != x_out.dtype or Wu_s.dtype != x_out.dtype or Wd_s.dtype != x_out.dtype:
            Wg_s = Wg_s.to(x_out.dtype)
            Wu_s = Wu_s.to(x_out.dtype)
            Wd_s = Wd_s.to(x_out.dtype)
        if bg_s is not None and bg_s.dtype != x_out.dtype:
            bg_s = bg_s.to(x_out.dtype)
        if bu_s is not None and bu_s.dtype != x_out.dtype:
            bu_s = bu_s.to(x_out.dtype)
        if bd_s is not None and bd_s.dtype != x_out.dtype:
            bd_s = bd_s.to(x_out.dtype)
        return x_out, Wg_s, Wu_s, Wd_s, bg_s, bu_s, bd_s

    def _build_fast_single_token_decode_plan(self, flat_x: torch.Tensor) -> dict[str, Any] | None:
        """Build a validated cache for plain SwiGLUFFN single-token CUDA decode.

        The generic forward path rescans all expert modules/parameters every call
        (huge Python overhead per loop layer).  For plain nn.Linear SwiGLU experts
        we cache the packed stacks and only verify parameter identity/version and
        module topology on subsequent calls.
        """
        if flat_x.device.type != "cuda" or flat_x.dtype not in (torch.bfloat16, torch.float16):
            return None
        if torch.is_grad_enabled() or torch.is_autocast_enabled(flat_x.device.type):
            return None
        if self.use_fp4 or self.use_fp8 or int(getattr(self, "expert_lora_rank", 0)) != 0:
            return None
        experts = list(self.experts)
        if not experts or len(experts) != int(self.num_experts):
            return None
        if not all(isinstance(e, SwiGLUFFN) for e in experts):
            return None
        dev = flat_x.device
        dtype = flat_x.dtype
        param_groups: list[tuple[nn.Module, tuple[tuple[nn.Module, nn.Parameter, nn.Parameter | None], ...]]] = []
        bias_present: list[list[bool]] = [[], [], []]
        for exp in experts:
            row: list[tuple[nn.Module, nn.Parameter, nn.Parameter | None]] = []
            for proj_idx, attr in enumerate(("gate_proj", "up_proj", "down_proj")):
                mod = exp._modules.get(attr)
                if type(mod) is not nn.Linear:
                    return None
                if getattr(mod, "packed_weight", None) is not None or getattr(mod, "lora_A", None) is not None:
                    return None
                w = mod._parameters.get("weight")
                b = mod._parameters.get("bias")
                if not isinstance(w, torch.nn.Parameter) or w.is_inference():
                    return None
                if b is not None and (not isinstance(b, torch.nn.Parameter) or b.is_inference()):
                    return None
                if w.device != dev or w.dtype != dtype or getattr(w, "_fp8_tensor", None) is not None:
                    return None
                if b is not None and (b.device != dev or b.dtype != dtype):
                    return None
                bias_present[proj_idx].append(b is not None)
                row.append((mod, w, b))
            param_groups.append((exp, tuple(row)))
        all_bg, any_bg = all(bias_present[0]), any(bias_present[0])
        all_bu, any_bu = all(bias_present[1]), any(bias_present[1])
        all_bd, any_bd = all(bias_present[2]), any(bias_present[2])
        if (all_bg != any_bg) or (all_bu != any_bu) or (all_bd != any_bd):
            return None
        x_al, Wg_s, Wu_s, Wd_s, bg_s, bu_s, bd_s = self._get_swiglu_weight_stacks(
            flat_x, all_bg, all_bu, all_bd
        )
        if x_al.device != flat_x.device or x_al.dtype != flat_x.dtype or not flat_x.is_contiguous():
            return None
        checks: list[tuple[nn.Module, str, torch.Tensor, int, int]] = []
        for _, row in param_groups:
            for mod, w, b in row:
                checks.append((mod, "weight", w, int(w.data_ptr()), int(w._version)))
                if b is not None:
                    checks.append((mod, "bias", b, int(b.data_ptr()), int(b._version)))

        shared_plan: tuple[Any, ...] | None = None
        shared_checks: list[tuple[nn.Module, str, torch.Tensor, int, int]] = []
        shared_mods: tuple[nn.Module, ...] | None = None
        if self.shared_expert and self.shared is not None and isinstance(self.shared, SwiGLUFFN):
            sh = self.shared
            smods: list[nn.Module] = []
            sh_params: list[tuple[nn.Module, nn.Parameter, nn.Parameter | None]] = []
            sh_ok = True
            for attr in ("gate_proj", "up_proj", "down_proj"):
                mod = sh._modules.get(attr)
                if type(mod) is not nn.Linear:
                    sh_ok = False
                    break
                if getattr(mod, "packed_weight", None) is not None or getattr(mod, "lora_A", None) is not None:
                    sh_ok = False
                    break
                w = mod._parameters.get("weight")
                b = mod._parameters.get("bias")
                if (
                    not isinstance(w, torch.nn.Parameter)
                    or w.is_inference()
                    or w.device != dev
                    or w.dtype != dtype
                    or not w.is_contiguous()
                    or getattr(w, "_fp8_tensor", None) is not None
                ):
                    sh_ok = False
                    break
                if b is not None and (
                    not isinstance(b, torch.nn.Parameter)
                    or b.is_inference()
                    or b.device != dev
                    or b.dtype != dtype
                    or not b.is_contiguous()
                ):
                    sh_ok = False
                    break
                smods.append(mod)
                sh_params.append((mod, w, b))
            if sh_ok:
                (_, gw, gb), (_, uw, ub), (_, dw, db) = sh_params
                shared_plan = (gw, gb, uw, ub, dw, db)
                shared_mods = tuple(smods)
                for mod, w, b in sh_params:
                    shared_checks.append((mod, "weight", w, int(w.data_ptr()), int(w._version)))
                    if b is not None:
                        shared_checks.append((mod, "bias", b, int(b.data_ptr()), int(b._version)))
        return {
            "device": dev,
            "dtype": dtype,
            "num_experts": int(self.num_experts),
            "experts_ref": tuple(exp for exp, _ in param_groups),
            "mods_refs": tuple(row for _, row in param_groups),
            "checks": tuple(checks),
            "shared_ref": self.shared if shared_plan is not None else None,
            "shared_mods": shared_mods,
            "shared_checks": tuple(shared_checks),
            # Only weight/bias stacks are cached; the activation input is always the
            # current call's flat_x (never capture the plan-build tensor).
            "stacks": (Wg_s, Wu_s, Wd_s, bg_s, bu_s, bd_s),
            "shared_plan": shared_plan,
        }

    def _fast_single_token_plan_matches(self, plan: dict[str, Any], flat_x: torch.Tensor) -> bool:
        if plan["device"] != flat_x.device or plan["dtype"] != flat_x.dtype:
            return False
        if torch.is_grad_enabled() or torch.is_autocast_enabled(flat_x.device.type):
            return False
        if self.use_fp4 or self.use_fp8 or int(getattr(self, "expert_lora_rank", 0)) != 0:
            return False
        exp = self.experts
        refs = plan["experts_ref"]
        if len(exp) != len(refs) or int(self.num_experts) != plan["num_experts"]:
            return False
        for i in range(len(refs)):
            cur = exp[i]
            if cur is not refs[i]:
                return False
            row = plan["mods_refs"][i]
            if (
                cur._modules.get("gate_proj") is not row[0][0]
                or cur._modules.get("up_proj") is not row[1][0]
                or cur._modules.get("down_proj") is not row[2][0]
                or any(mod._parameters.get("bias") is not b for mod, _, b in row)
            ):
                return False
        for mod, name, expected, ptr, ver in plan["checks"]:
            cur = mod._parameters.get(name)
            if cur is not expected or cur is None or int(cur.data_ptr()) != ptr or int(cur._version) != ver:
                return False
        if plan["shared_plan"] is not None:
            sh = self.shared
            if not self.shared_expert or sh is not plan["shared_ref"] or not isinstance(sh, SwiGLUFFN):
                return False
            smods = plan["shared_mods"]
            if (
                smods is None
                or len(smods) != 3
                or sh._modules.get("gate_proj") is not smods[0]
                or sh._modules.get("up_proj") is not smods[1]
                or sh._modules.get("down_proj") is not smods[2]
                or any(mod._parameters.get("bias") is not bias
                       for mod, bias in zip(smods, plan["shared_plan"][1::2]))
            ):
                return False
            for mod, name, expected, ptr, ver in plan["shared_checks"]:
                cur = mod._parameters.get(name)
                if cur is not expected or cur is None or int(cur.data_ptr()) != ptr or int(cur._version) != ver:
                    return False
        return True

    def _try_fast_single_token_decode(
        self,
        flat_x: torch.Tensor,
        sel_idx: torch.Tensor,
        sel_weights: torch.Tensor,
        *,
        validate_plan: bool = True,
    ) -> torch.Tensor | None:
        if torch.is_grad_enabled() or not flat_x.is_contiguous():
            return None
        plan = self.__dict__.get("_fast_single_token_decode_cache")
        if plan is not None:
            if validate_plan:
                if not self._fast_single_token_plan_matches(plan, flat_x):
                    self._fast_single_token_decode_cache = None
                    plan = None
            elif plan["device"] != flat_x.device or plan["dtype"] != flat_x.dtype:
                self._fast_single_token_decode_cache = None
                plan = None
        if plan is None:
            plan = self._build_fast_single_token_decode_plan(flat_x)
            if plan is None:
                return None
            self._fast_single_token_decode_cache = plan
        Wg_s, Wu_s, Wd_s, bg_s, bu_s, bd_s = plan["stacks"]
        x_al = flat_x
        x_flat = x_al.reshape(-1)
        shared_plan = plan["shared_plan"]
        shared_done = False
        if fused_swiglu_moe_enabled_for(x_al.device, x_al.dtype):
            out = fused_swiglu_selected_experts(
                x_flat,
                Wg_s,
                Wu_s,
                Wd_s,
                bg_s.squeeze(1) if bg_s is not None else None,
                bu_s.squeeze(1) if bu_s is not None else None,
                bd_s.squeeze(1) if bd_s is not None else None,
                sel_idx,
                sel_weights,
            )
            if shared_plan is not None:
                gw, gb, uw, ub, dw, db = shared_plan
                fused_swiglu_single_expert_accumulate(
                    out, x_flat, gw, uw, dw, gb, ub, db, float(self.shared_scale)
                )
                shared_done = True
            out = out.view(1, -1).to(flat_x.dtype)
        else:
            top_k = int(self.top_k)
            x_sel = x_al.unsqueeze(0).expand(top_k, 1, flat_x.size(-1))
            g_pre = torch.bmm(x_sel, Wg_s[sel_idx].transpose(1, 2))
            if bg_s is not None:
                g_pre = g_pre + bg_s[sel_idx]
            u_pre = torch.bmm(x_sel, Wu_s[sel_idx].transpose(1, 2))
            if bu_s is not None:
                u_pre = u_pre + bu_s[sel_idx]
            h_act = fast_swiglu(g_pre, u_pre)
            y_sel = torch.bmm(h_act, Wd_s[sel_idx].transpose(1, 2))
            if bd_s is not None:
                y_sel = y_sel + bd_s[sel_idx]
            out = (y_sel * sel_weights.view(top_k, 1, 1).to(y_sel.dtype)).sum(dim=0).to(flat_x.dtype)
        if self.shared_expert and not shared_done:
            out = out + (self.shared_scale * self.shared(flat_x)).to(out.dtype)
        return out

    def _run_swiglu_single_token(
        self,
        flat_x: torch.Tensor,
        sel_idx: torch.Tensor,
        sel_weights: torch.Tensor,
        all_bg: bool,
        all_bu: bool,
        all_bd: bool,
    ) -> torch.Tensor:
        """Evaluate only the selected top-k SwiGLUFFN experts on GPU without Python loops or CPU syncs."""
        x_al, Wg_s, Wu_s, Wd_s, bg_s, bu_s, bd_s = self._get_swiglu_weight_stacks(flat_x, all_bg, all_bu, all_bd)
        x_sel = x_al.unsqueeze(0).expand(self.top_k, 1, flat_x.size(-1))
        g_pre = torch.bmm(x_sel, Wg_s[sel_idx].transpose(1, 2))
        u_pre = torch.bmm(x_sel, Wu_s[sel_idx].transpose(1, 2))
        if bg_s is not None:
            g_pre = g_pre + bg_s[sel_idx]
        if bu_s is not None:
            u_pre = u_pre + bu_s[sel_idx]
        h = fast_swiglu(g_pre, u_pre)
        y_sel = torch.bmm(h, Wd_s[sel_idx].transpose(1, 2))
        if bd_s is not None:
            y_sel = y_sel + bd_s[sel_idx]
        return (y_sel * sel_weights.view(self.top_k, 1, 1).to(y_sel.dtype)).sum(dim=0)

    def _run_swiglu_single_token_triton(
        self,
        flat_x: torch.Tensor,
        sel_idx: torch.Tensor,
        sel_weights: torch.Tensor,
        all_bg: bool,
        all_bu: bool,
        all_bd: bool,
        *,
        include_shared: bool,
    ) -> tuple[torch.Tensor, bool] | None:
        """Fused Triton single-token SwiGLU MoE decode; returns ``(out [1, D], shared_handled)``."""
        x_al, Wg_s, Wu_s, Wd_s, bg_s, bu_s, bd_s = self._get_swiglu_weight_stacks(flat_x, all_bg, all_bu, all_bd)
        if not fused_swiglu_moe_enabled_for(x_al.device, x_al.dtype):
            return None
        if not (
            x_al.is_cuda
            and Wg_s.is_contiguous()
            and Wu_s.is_contiguous()
            and Wd_s.is_contiguous()
            and Wg_s.dtype == x_al.dtype
            and Wu_s.dtype == x_al.dtype
            and Wd_s.dtype == x_al.dtype
            and sel_idx.is_cuda
            and sel_weights.is_cuda
            and (bg_s is None or (bg_s.is_contiguous() and bg_s.dtype == x_al.dtype))
            and (bu_s is None or (bu_s.is_contiguous() and bu_s.dtype == x_al.dtype))
            and (bd_s is None or (bd_s.is_contiguous() and bd_s.dtype == x_al.dtype))
        ):
            return None
        shared_handled = False
        shared_plan = None
        if include_shared and self.shared_expert:
            sh = self.shared
            if isinstance(sh, SwiGLUFFN):
                gw, gb = self._submod_weight_bias(sh.gate_proj)
                uw, ub = self._submod_weight_bias(sh.up_proj)
                dw, db = self._submod_weight_bias(sh.down_proj)
                if (
                    gw is not None
                    and uw is not None
                    and dw is not None
                    and gw.is_contiguous()
                    and uw.is_contiguous()
                    and dw.is_contiguous()
                    and gw.device == x_al.device
                    and uw.device == x_al.device
                    and dw.device == x_al.device
                    and gw.dtype == x_al.dtype
                    and uw.dtype == x_al.dtype
                    and dw.dtype == x_al.dtype
                    and all(
                        b is None or (b.is_contiguous() and b.device == x_al.device and b.dtype == x_al.dtype)
                        for b in (gb, ub, db)
                    )
                ):
                    shared_plan = (gw, gb, uw, ub, dw, db)
        x_flat = x_al.reshape(-1)
        out = fused_swiglu_selected_experts(
            x_flat,
            Wg_s,
            Wu_s,
            Wd_s,
            bg_s.squeeze(1) if bg_s is not None else None,
            bu_s.squeeze(1) if bu_s is not None else None,
            bd_s.squeeze(1) if bd_s is not None else None,
            sel_idx,
            sel_weights,
        )
        if shared_plan is not None:
            gw, gb, uw, ub, dw, db = shared_plan
            fused_swiglu_single_expert_accumulate(
                out,
                x_flat,
                gw,
                uw,
                dw,
                gb,
                ub,
                db,
                float(self.shared_scale),
            )
            shared_handled = True
        return out.view(1, -1), shared_handled

    def sparse_forward(
        self,
        x: torch.Tensor,
        *,
        loop_context: tuple[float, float] | torch.Tensor | None = None,
        surprise_bonus: float = 0.0,
    ) -> torch.Tensor:
        """True Top-k sparse scatter-gather forward pass grouped by selected expert."""
        r_scale = float(getattr(self, "routed_expert_scale", 1.0))
        if (getattr(self, "dense_core_only", False) or r_scale <= 0.0) and self.shared_expert and self.shared is not None:
            return (self.shared_scale * self.shared(x)).to(x.dtype)
        B, T, D = x.shape
        flat_x = x.reshape(-1, D)
        N_tok = flat_x.size(0)
        logits = self._apply_loop_and_surprise(
            self.router(flat_x), loop_context=loop_context, surprise_bonus=surprise_bonus
        )
        gate_weights = F.softmax(logits, dim=-1)
        top_idx, weights = self._select_top_k(logits + self.expert_bias, gate_weights)
        if r_scale != 1.0:
            weights = weights * r_scale

        is_seq_experts = all(isinstance(e, nn.Sequential) for e in self.experts)
        if (
            N_tok == 1
            and is_seq_experts
            and not self.use_fp4
            and not self.use_fp8
            and all(
                not hasattr(e[0], "lora_A")
                and not hasattr(e[2], "lora_A")
                and not hasattr(e[0], "packed_weight")
                and not hasattr(e[2], "packed_weight")
                and getattr(e[0], "weight", None) is not None
                and getattr(e[2], "weight", None) is not None
                for e in self.experts
            )
        ):
            sel_idx = top_idx[0]
            w1_sel = self._get_packed_expert_weights([e[0].weight for e in self.experts], "_w1_packed_storage")[sel_idx]
            w2_sel = self._get_packed_expert_weights([e[2].weight for e in self.experts], "_w2_packed_storage")[sel_idx]
            x_sel = flat_x.unsqueeze(0).expand(self.top_k, 1, D)
            h_pre = torch.bmm(x_sel, w1_sel.transpose(1, 2))
            if self.experts[0][0].bias is not None and all(e[0].bias is not None for e in self.experts):
                b1_sel = torch.stack([e[0].bias for e in self.experts], dim=0)[sel_idx].unsqueeze(1)
                h_pre = h_pre + b1_sel
            h = self.experts[0][1](h_pre)
            y_sel = torch.bmm(h, w2_sel.transpose(1, 2))
            if self.experts[0][2].bias is not None and all(e[2].bias is not None for e in self.experts):
                b2_sel = torch.stack([e[2].bias for e in self.experts], dim=0)[sel_idx].unsqueeze(1)
                y_sel = y_sel + b2_sel
            out = (y_sel * weights[0].view(self.top_k, 1, 1).to(y_sel.dtype)).sum(dim=0).to(flat_x.dtype)
            if self.shared_expert:
                out = out + (self.shared_scale * self.shared(flat_x)).to(out.dtype)
            return out.reshape(B, T, D)

        can_batch_swiglu, all_bg, all_bu, all_bd = self._check_swiglu_batchable()
        if N_tok == 1 and can_batch_swiglu and not self.use_fp8:
            triton_res = self._run_swiglu_single_token_triton(
                flat_x, top_idx[0], weights[0], all_bg, all_bu, all_bd, include_shared=True
            )
            if triton_res is not None:
                out, shared_handled = triton_res
                out = out.to(flat_x.dtype)
                if self.shared_expert and not shared_handled:
                    out = out + (self.shared_scale * self.shared(flat_x)).to(out.dtype)
                return out.reshape(B, T, D)
            out = self._run_swiglu_single_token(flat_x, top_idx[0], weights[0], all_bg, all_bu, all_bd).to(flat_x.dtype)
            if self.shared_expert:
                out = out + (self.shared_scale * self.shared(flat_x)).to(out.dtype)
            return out.reshape(B, T, D)

        nv_batch = (False, 0, False, False, False, False, False, False)
        if not can_batch_swiglu and N_tok >= 8:
            nv_batch = self._check_swiglu_nvfp4_batchable()
        if nv_batch[0] and N_tok >= 8:
            out, _, _, _ = self._run_swiglu_nvfp4_grouped(
                flat_x,
                top_idx,
                weights,
                e_fp4=nv_batch[1],
                all_bg=nv_batch[2],
                all_bu=nv_batch[3],
                all_bd=nv_batch[4],
                had_g=nv_batch[5],
                had_u=nv_batch[6],
                had_d=nv_batch[7],
                capacity=None,
                need_stats=False,
                need_subspace=False,
                batch_in_oja=None,
                batch_hid_oja=None,
                batch_hid_sum=None,
                Q_in_cur=None,
                Q_hid_cur=None,
            )
            if self.shared_expert:
                out = out + (self.shared_scale * self.shared(flat_x)).to(out.dtype)
            return out.reshape(B, T, D)

        expert_ids = top_idx.reshape(-1)
        order = expert_ids.argsort(stable=True)
        token_ids = torch.arange(N_tok, device=x.device).repeat_interleave(self.top_k)[order]
        if (
            can_batch_swiglu
            and not self.use_fp8
            and hasattr(torch, "_grouped_mm")
            and x.is_cuda
            and (D % 16 == 0)
            and (int(getattr(self, "hidden_dim", D * EXPERT_HIDDEN_MULTIPLIER)) % 16 == 0)
        ):
            x_al, Wg_s, Wu_s, Wd_s, bg_s, bu_s, bd_s = self._get_swiglu_weight_stacks(flat_x, all_bg, all_bu, all_bd)
            if x_al.dtype in (torch.bfloat16, torch.float16):
                try:
                    sorted_e = expert_ids[order]
                    offs = torch.bincount(sorted_e, minlength=self.num_experts).cumsum(0).to(torch.int32)
                    x_g = x_al[token_ids].contiguous()
                    g_pre = torch._grouped_mm(x_g, Wg_s.transpose(1, 2), offs=offs)
                    u_pre = torch._grouped_mm(x_g, Wu_s.transpose(1, 2), offs=offs)
                    if bg_s is not None:
                        g_pre = g_pre + bg_s.squeeze(1)[sorted_e]
                    if bu_s is not None:
                        u_pre = u_pre + bu_s.squeeze(1)[sorted_e]
                    h_g = fast_swiglu(g_pre, u_pre)
                    y_g = torch._grouped_mm(h_g, Wd_s.transpose(1, 2), offs=offs)
                    if bd_s is not None:
                        y_g = y_g + bd_s.squeeze(1)[sorted_e]
                    w_g = weights.reshape(-1)[order].unsqueeze(-1).to(y_g.dtype)
                    out = torch.zeros_like(flat_x)
                    out.index_add_(0, token_ids, (y_g * w_g).to(out.dtype))
                    if self.shared_expert:
                        out = out + (self.shared_scale * self.shared(flat_x)).to(out.dtype)
                    return out.reshape(B, T, D)
                except (RuntimeError, NotImplementedError):
                    pass
        counts = torch.bincount(expert_ids, minlength=self.num_experts).tolist()
        chunks = flat_x[token_ids].split(counts)
        ys = [self.experts[e](c) for e, c in enumerate(chunks) if c.numel()]
        out = torch.zeros_like(flat_x)
        if ys:
            y = torch.cat(ys)
            y = y * weights.reshape(-1)[order].unsqueeze(-1).to(y.dtype)
            out.index_add_(0, token_ids, y.to(out.dtype))
        if self.shared_expert:
            out = out + (self.shared_scale * self.shared(flat_x)).to(out.dtype)
        return out.reshape(B, T, D)

    def _get_te_grouped_linears(
        self,
        device: torch.device,
        dtype: torch.dtype,
        has_b1: bool,
        has_b2: bool,
    ) -> tuple[Any, Any]:
        """Return zero-copy cached TE GroupedLinear pair bound to self.experts parameters."""
        w1_ptrs = []
        w2_ptrs = []
        b1_ptrs = []
        b2_ptrs = []
        for e in self.experts:
            sub1, sub2 = e[0], e[2]
            w1 = getattr(getattr(sub1, "original_layer", sub1), "weight")
            b1 = getattr(getattr(sub1, "original_layer", sub1), "bias", None)
            w2 = getattr(getattr(sub2, "original_layer", sub2), "weight")
            b2 = getattr(getattr(sub2, "original_layer", sub2), "bias", None)
            w1_ptrs.append((w1.data_ptr(), b1.data_ptr() if b1 is not None else 0))
            w2_ptrs.append((w2.data_ptr(), b2.data_ptr() if b2 is not None else 0))
            b1_ptrs.append(b1)
            b2_ptrs.append(b2)

        sig = (
            device.type,
            device.index,
            dtype,
            self.num_experts,
            self.dim,
            self.hidden_dim,
            has_b1,
            has_b2,
            tuple(w1_ptrs),
            tuple(w2_ptrs),
        )
        cached = self.__dict__.get("_te_grouped_cache")
        if cached is not None and cached[0] == sig:
            te_w1, te_w2 = cached[1], cached[2]
        else:
            te_w1 = _te.GroupedLinear(
                self.num_experts,
                self.dim,
                self.hidden_dim,
                bias=has_b1,
                params_dtype=dtype,
            ).to(device)
            te_w2 = _te.GroupedLinear(
                self.num_experts,
                self.hidden_dim,
                self.dim,
                bias=has_b2,
                params_dtype=dtype,
            ).to(device)
            for idx, e in enumerate(self.experts):
                sub1, sub2 = e[0], e[2]
                w1 = getattr(getattr(sub1, "original_layer", sub1), "weight")
                w2 = getattr(getattr(sub2, "original_layer", sub2), "weight")
                setattr(te_w1, f"weight{idx}", w1)
                setattr(te_w2, f"weight{idx}", w2)
                if has_b1:
                    setattr(te_w1, f"bias{idx}", b1_ptrs[idx])
                if has_b2:
                    setattr(te_w2, f"bias{idx}", b2_ptrs[idx])
            self.__dict__["_te_grouped_cache"] = (sig, te_w1, te_w2)

        te_w1.train(self.training)
        te_w2.train(self.training)
        return te_w1, te_w2

    def forward(
        self,
        x,
        update_stats=True,
        *,
        loop_context: tuple[float, float] | torch.Tensor | None = None,
        surprise_bonus: float = 0.0,
        validate_fast_plan: bool = True,
    ):
        """If update_stats=False, skip bias/centroid updates (used during label generation)."""
        r_scale = float(getattr(self, "routed_expert_scale", 1.0))
        if (getattr(self, "dense_core_only", False) or r_scale <= 0.0) and self.shared_expert and self.shared is not None:
            return (self.shared_scale * self.shared(x)).to(x.dtype)
        is_capturing = bool(x.is_cuda and torch.cuda.is_current_stream_capturing())
        if (
            not self.training
            and not is_capturing
            and getattr(self, "use_sparse_eval", True)
            and int(getattr(self, "expert_lora_rank", 0)) == 0
            and (x.shape[0] * x.shape[1] > 1)
        ):
            return self.sparse_forward(x, loop_context=loop_context, surprise_bonus=surprise_bonus)
        B, T, D = x.shape
        N_tok = B * T
        flat_x = x.reshape(N_tok, D)

        bias_free_logits = self._apply_loop_and_surprise(
            self.router(x), loop_context=loop_context, surprise_bonus=surprise_bonus
        )
        biased_logits = bias_free_logits + self.expert_bias

        if self.training:
            temp = (1.0 - self._global_step.float() / 5000.0).clamp(min=0.1)
            gate_weights = F.softmax(bias_free_logits / temp, dim=-1)
        else:
            gate_weights = F.softmax(bias_free_logits, dim=-1)

        # Auxiliary-loss-free load balancing: biased_logits selects top-k experts for balanced
        # assignment, while unbiased bias_free_logits provides pure token mixing weights.
        top_idx, selected_vals = self._select_top_k(biased_logits, gate_weights)
        flat_idx = top_idx.reshape(N_tok, self.top_k)
        flat_vals = selected_vals.reshape(N_tok, self.top_k)
        if r_scale != 1.0:
            flat_vals = flat_vals * r_scale

        # Fast path for single-token autoregressive CUDA decode with plain SwiGLUFFN
        # experts: avoids per-layer module/parameter rescans and routes directly to the
        # cached packed-weight Triton/bmm kernels.
        if not self.training and not is_capturing and N_tok == 1 and flat_x.device.type == "cuda":
            if fused_swiglu_moe_enabled_for(flat_x.device, flat_x.dtype, packed_nvfp4=True):
                packed_out = self._selected_nvfp4_decode(flat_x, flat_idx[0], flat_vals[0], validate_fast_plan)
                if packed_out is not None:
                    return packed_out.reshape(B, T, D)
            fast_out = self._try_fast_single_token_decode(
                flat_x,
                flat_idx[0],
                flat_vals[0],
                validate_plan=validate_fast_plan,
            )
            if fast_out is not None:
                return fast_out.reshape(B, T, D)

        def _get_submod_weight_bias(submod):
            if hasattr(submod, "original_layer"):
                orig = submod.original_layer
                return getattr(orig, "weight", None), getattr(orig, "bias", None)
            return getattr(submod, "weight", None), getattr(submod, "bias", None)

        def _get_submod_lora(submod):
            if (
                hasattr(submod, "lora_A")
                and submod.lora_A is not None
                and hasattr(submod, "lora_B")
                and submod.lora_B is not None
            ):
                return (
                    submod.lora_A,
                    submod.lora_B,
                    float(getattr(submod, "scaling", getattr(submod, "lora_scaling", 2.0))),
                )
            return None

        is_seq_experts = all(isinstance(e, nn.Sequential) for e in self.experts)
        any_b1 = is_seq_experts and any(_get_submod_weight_bias(e[0])[1] is not None for e in self.experts)
        all_b1 = is_seq_experts and all(_get_submod_weight_bias(e[0])[1] is not None for e in self.experts)
        any_b2 = is_seq_experts and any(_get_submod_weight_bias(e[2])[1] is not None for e in self.experts)
        all_b2 = is_seq_experts and all(_get_submod_weight_bias(e[2])[1] is not None for e in self.experts)
        mixed_biases = (any_b1 != all_b1) or (any_b2 != all_b2)

        has_lora_e0 = is_seq_experts and all(_get_submod_lora(e[0]) is not None for e in self.experts)
        has_lora_e2 = is_seq_experts and all(_get_submod_lora(e[2]) is not None for e in self.experts)
        no_lora_e0 = is_seq_experts and all(_get_submod_lora(e[0]) is None for e in self.experts)
        no_lora_e2 = is_seq_experts and all(_get_submod_lora(e[2]) is None for e in self.experts)

        has_fp8_tensor = self._has_fp8_weights()
        has_packed_weight = any(hasattr(m, "packed_weight") for m in self.experts.modules())
        all_weights_present = is_seq_experts and all(
            _get_submod_weight_bias(e[0])[0] is not None and _get_submod_weight_bias(e[2])[0] is not None
            for e in self.experts
        )

        te_fp8_active = bool(_TEFP8State is not None and _TEFP8State.is_fp8_enabled())
        use_te_grouped = bool(
            (self.use_fp4 or self.use_fp8)
            and _te is not None
            and hasattr(_te, "GroupedLinear")
            and te_fp8_active
            and x.is_cuda
            and not is_capturing
            and not mixed_biases
            and no_lora_e0
            and no_lora_e2
            and (D % 16 == 0)
            and (int(getattr(self, "hidden_dim", D * EXPERT_HIDDEN_MULTIPLIER)) % 16 == 0)
            and not has_fp8_tensor
            and not has_packed_weight
            and all_weights_present
        )

        can_batch_bmm = (
            not self.use_fp4
            and not has_fp8_tensor
            and not has_packed_weight
            and not mixed_biases
            and (has_lora_e0 or no_lora_e0)
            and (has_lora_e2 or no_lora_e2)
            and all_weights_present
        )
        can_batch_swiglu, swiglu_bg, swiglu_bu, swiglu_bd = self._check_swiglu_batchable(
            has_fp8_tensor=has_fp8_tensor,
            has_packed_weight=has_packed_weight,
        )
        nv_batch = (
            self._check_swiglu_nvfp4_batchable()
            if (not can_batch_swiglu and not is_capturing and N_tok > 1)
            else (False, 0, False, False, False, False, False, False)
        )
        can_batch_nvfp4_swiglu = bool(nv_batch[0])

        # During training/grad_accum, keep shared_expert on the default stream to avoid cross-stream AccumulateGrad syncs.
        # Single-token decode also runs on the default stream: cross-stream events cost more than they overlap.
        use_shared_stream = bool(x.is_cuda and self.shared_expert and not is_capturing and not self.training and N_tok > 1)
        shared_stream = None
        shared_event = None
        shared_out = None

        if use_shared_stream:
            if not hasattr(self, "_shared_stream") or self._shared_stream is None:
                self._shared_stream = torch.cuda.Stream(device=x.device)
            shared_stream = self._shared_stream
            shared_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(shared_stream):
                shared_out = self.shared(flat_x)
                shared_event = torch.cuda.Event()
                shared_event.record(shared_stream)

        # Fast path for single-token autoregressive decoding: evaluate only the selected top-k
        # experts directly on GPU without .tolist() or nonzero() CUDA stream syncs.
        if (
            not self.training
            and N_tok == 1
            and is_seq_experts
            and not any(isinstance(m, FP4Linear) or hasattr(m, "packed_weight") for m in self.experts.modules())
        ):
            out = torch.zeros_like(flat_x)
            if can_batch_bmm:
                W1_stack = self._get_packed_expert_weights([_get_submod_weight_bias(e[0])[0] for e in self.experts], "_w1_packed_storage")
                W2_stack = self._get_packed_expert_weights([_get_submod_weight_bias(e[2])[0] for e in self.experts], "_w2_packed_storage")
                sel_idx = flat_idx[0]  # [top_k]
                w1_sel = W1_stack[sel_idx]  # [top_k, H_ffn, D]
                w2_sel = W2_stack[sel_idx]  # [top_k, D, H_ffn]
                x_sel = flat_x.unsqueeze(0).expand(self.top_k, 1, D)  # [top_k, 1, D]
                autocast_on = torch.is_autocast_enabled(x.device.type) if x.is_cuda else torch.is_autocast_enabled()
                if autocast_on and w1_sel.dtype in (torch.bfloat16, torch.float16) and x_sel.dtype != w1_sel.dtype:
                    x_sel = x_sel.to(w1_sel.dtype)
                elif w1_sel.dtype != x_sel.dtype or w2_sel.dtype != x_sel.dtype:
                    w1_sel = w1_sel.to(x_sel.dtype)
                    w2_sel = w2_sel.to(x_sel.dtype)
                h_pre = torch.bmm(x_sel, w1_sel.transpose(1, 2))
                if has_lora_e0:
                    A1_stack = torch.stack([e[0].lora_A for e in self.experts], dim=0)[sel_idx].to(x_sel.dtype)
                    B1_stack = torch.stack([e[0].lora_B for e in self.experts], dim=0)[sel_idx].to(x_sel.dtype)
                    s1 = _get_submod_lora(self.experts[0][0])[2]
                    h_pre = h_pre + torch.bmm(torch.bmm(x_sel, A1_stack.transpose(1, 2)) * s1, B1_stack.transpose(1, 2))
                if all_b1:
                    b1_stack = torch.stack([_get_submod_weight_bias(e[0])[1] for e in self.experts], dim=0)
                    h_pre = h_pre + b1_stack[sel_idx].unsqueeze(1).to(h_pre.dtype)
                h = self.experts[0][1](h_pre)
                y_sel = torch.bmm(h, w2_sel.transpose(1, 2))
                if has_lora_e2:
                    A2_stack = torch.stack([e[2].lora_A for e in self.experts], dim=0)[sel_idx].to(h.dtype)
                    B2_stack = torch.stack([e[2].lora_B for e in self.experts], dim=0)[sel_idx].to(h.dtype)
                    s2 = _get_submod_lora(self.experts[0][2])[2]
                    y_sel = y_sel + torch.bmm(torch.bmm(h, A2_stack.transpose(1, 2)) * s2, B2_stack.transpose(1, 2))
                if all_b2:
                    b2_stack = torch.stack([_get_submod_weight_bias(e[2])[1] for e in self.experts], dim=0)
                    y_sel = y_sel + b2_stack[sel_idx].unsqueeze(1).to(y_sel.dtype)
                weights_sel = flat_vals[0].view(self.top_k, 1, 1).to(y_sel.dtype)
                out = out + (y_sel * weights_sel).sum(dim=0).to(out.dtype)
            elif can_batch_swiglu:
                out = out + self._run_swiglu_single_token(
                    flat_x, flat_idx[0], flat_vals[0], swiglu_bg, swiglu_bu, swiglu_bd
                ).to(out.dtype)
            else:
                chosen_experts = flat_idx[0].tolist()
                for k_idx, e_idx in enumerate(chosen_experts):
                    w = flat_vals[0, k_idx]
                    out = out + (self.experts[e_idx](flat_x) * w).to(out.dtype)

            if use_shared_stream and shared_out is not None:
                torch.cuda.current_stream().wait_event(shared_event)
                out = out + (self.shared_scale * shared_out).to(out.dtype)
            elif self.shared_expert:
                out = out + (self.shared_scale * self.shared(flat_x)).to(out.dtype)
            return out.reshape(B, T, D)

        if not self.training and N_tok == 1 and can_batch_swiglu and not self.use_fp8:
            triton_res = self._run_swiglu_single_token_triton(
                flat_x, flat_idx[0], flat_vals[0], swiglu_bg, swiglu_bu, swiglu_bd, include_shared=True
            )
            if triton_res is not None:
                out, shared_handled = triton_res
                out = out.to(flat_x.dtype)
                if self.shared_expert and not shared_handled:
                    out = out + (self.shared_scale * self.shared(flat_x)).to(out.dtype)
                return out.reshape(B, T, D)
            out = self._run_swiglu_single_token(
                flat_x, flat_idx[0], flat_vals[0], swiglu_bg, swiglu_bu, swiglu_bd
            ).to(flat_x.dtype)
            if use_shared_stream and shared_out is not None:
                torch.cuda.current_stream().wait_event(shared_event)
                out = out + (self.shared_scale * shared_out).to(out.dtype)
            elif self.shared_expert:
                out = out + (self.shared_scale * self.shared(flat_x)).to(out.dtype)
            return out.reshape(B, T, D)

        if self.training:
            capacity = int(math.ceil(N_tok / self.num_experts * MOE_CAPACITY_MULTIPLIER))
        else:
            capacity = N_tok
        out = torch.zeros_like(flat_x)
        need_stats = bool(self.training and update_stats and not is_checkpoint_recomputing() and not is_capturing)
        need_subspace = bool(
            need_stats
            and not getattr(self, "_skip_subspace_stats", False)
            and any(p.requires_grad for p in self.experts.parameters())
        )
        accepted_counts = torch.zeros(self.num_experts, dtype=torch.long, device=x.device) if need_stats else None
        accepted_mask = torch.zeros((N_tok, self.top_k), dtype=torch.bool, device=x.device) if need_stats else None
        k_dirs = int(getattr(self, "subspace_dirs", CENTROID_SUBSPACE_DIRS))
        h_dim = int(getattr(self, "hidden_dim", D * EXPERT_HIDDEN_MULTIPLIER))
        batch_in_oja = None
        batch_hid_oja = None
        batch_hid_sum = None
        Q_in_cur = None
        Q_hid_cur = None
        if need_subspace:
            with torch.no_grad(), torch.amp.autocast(device_type=x.device.type, enabled=False):
                batch_in_oja = torch.zeros(self.num_experts, D, k_dirs, device=x.device, dtype=torch.float32)
                batch_hid_oja = torch.zeros(self.num_experts, h_dim, k_dirs, device=x.device, dtype=torch.float32)
                batch_hid_sum = torch.zeros(self.num_experts, h_dim, device=x.device, dtype=torch.float32)

                probe_in = self._get_oja_probe(D, k_dirs, x.device)
                if (
                    getattr(self, "last_input_subspace", None) is not None
                    and self.last_input_subspace.device == x.device
                    and self.last_input_subspace.shape == (self.num_experts, D, k_dirs)
                ):
                    sub_in_f = self.last_input_subspace.float()
                    uninit_in = (sub_in_f.norm(dim=(1, 2)) < 1e-6).view(self.num_experts, 1, 1)
                    Q_in_cur = torch.where(uninit_in, probe_in, sub_in_f)
                else:
                    Q_in_cur = probe_in

                probe_hid = self._get_oja_probe(h_dim, k_dirs, x.device)
                if (
                    getattr(self, "last_hidden_subspace", None) is not None
                    and self.last_hidden_subspace.device == x.device
                    and self.last_hidden_subspace.shape == (self.num_experts, h_dim, k_dirs)
                ):
                    sub_hid_f = self.last_hidden_subspace.float()
                    uninit_hid = (sub_hid_f.norm(dim=(1, 2)) < 1e-6).view(self.num_experts, 1, 1)
                    Q_hid_cur = torch.where(uninit_hid, probe_hid, sub_hid_f)
                else:
                    Q_hid_cur = probe_hid

        if not use_shared_stream and self.shared_expert:
            shared_out = self.shared(flat_x)
            out = out + (self.shared_scale * shared_out).to(out.dtype)

        if use_te_grouped or can_batch_bmm:
            if use_te_grouped:
                w1_0 = _get_submod_weight_bias(self.experts[0][0])[0]
                te_dtype = w1_0.dtype if w1_0.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
                te_w1, te_w2 = self._get_te_grouped_linears(x.device, te_dtype, all_b1, all_b2)
                W1_stack = W2_stack = b1_stack = b2_stack = A1_stack = B1_stack = A2_stack = B2_stack = None
                s1 = s2 = 1.0
                if flat_x.dtype != te_dtype:
                    flat_x = flat_x.to(te_dtype)
                cap = max(1, min(capacity, N_tok))
                cap_aligned = max(32, ((cap + 31) // 32) * 32)
                m_splits = [cap_aligned] * self.num_experts
                use_grouped_mm = False
                overflow_total = torch.zeros((), dtype=torch.long, device=x.device) if need_stats else None
            else:
                te_w1 = te_w2 = None
                m_splits = None
                cap_aligned = 0
                nograd_stacks = None
                if not torch.is_grad_enabled() and not x.is_cuda and no_lora_e0 and no_lora_e2:
                    w_pairs = [(_get_submod_weight_bias(e[0])[0], _get_submod_weight_bias(e[2])[0]) for e in self.experts]
                    cache_sig = (
                        x.device,
                        w_pairs[0][0].dtype,
                        tuple((w1.data_ptr(), w1._version, w2.data_ptr(), w2._version) for w1, w2 in w_pairs),
                    )
                    cached = getattr(self, "_nograd_weight_stack_cache", None)
                    if cached is not None and cached[0] == cache_sig:
                        nograd_stacks = cached[1]
                    else:
                        W1_c = torch.stack([w1 for w1, _ in w_pairs], dim=0)
                        W2_c = torch.stack([w2 for _, w2 in w_pairs], dim=0)
                        b1_c = (
                            torch.stack([_get_submod_weight_bias(e[0])[1] for e in self.experts], dim=0).unsqueeze(1)
                            if all_b1
                            else None
                        )
                        b2_c = (
                            torch.stack([_get_submod_weight_bias(e[2])[1] for e in self.experts], dim=0).unsqueeze(1)
                            if all_b2
                            else None
                        )
                        nograd_stacks = (W1_c, W2_c, b1_c, b2_c)
                        self._nograd_weight_stack_cache = (cache_sig, nograd_stacks)
                elif getattr(self, "_nograd_weight_stack_cache", None) is not None:
                    self._nograd_weight_stack_cache = None

                if nograd_stacks is not None:
                    W1_stack, W2_stack, b1_stack, b2_stack = nograd_stacks
                else:
                    w1_list = [_get_submod_weight_bias(e[0])[0] for e in self.experts]
                    w2_list = [_get_submod_weight_bias(e[2])[0] for e in self.experts]
                    W1_stack = self._get_packed_expert_weights(w1_list, "_w1_packed_storage")
                    W2_stack = self._get_packed_expert_weights(w2_list, "_w2_packed_storage")
                    b1_stack = (
                        torch.stack([_get_submod_weight_bias(e[0])[1] for e in self.experts], dim=0).unsqueeze(1)
                        if all_b1
                        else None
                    )
                    b2_stack = (
                        torch.stack([_get_submod_weight_bias(e[2])[1] for e in self.experts], dim=0).unsqueeze(1)
                        if all_b2
                        else None
                    )
                if has_lora_e0:
                    A1_stack = torch.stack([e[0].lora_A for e in self.experts], dim=0)
                    B1_stack = torch.stack([e[0].lora_B for e in self.experts], dim=0)
                    s1 = _get_submod_lora(self.experts[0][0])[2]
                else:
                    A1_stack = B1_stack = None
                    s1 = 1.0

                if has_lora_e2:
                    A2_stack = torch.stack([e[2].lora_A for e in self.experts], dim=0)
                    B2_stack = torch.stack([e[2].lora_B for e in self.experts], dim=0)
                    s2 = _get_submod_lora(self.experts[0][2])[2]
                else:
                    A2_stack = B2_stack = None
                    s2 = 1.0

                autocast_on = torch.is_autocast_enabled(x.device.type) if x.is_cuda else torch.is_autocast_enabled()
                if autocast_on and W1_stack.dtype in (torch.bfloat16, torch.float16) and flat_x.dtype != W1_stack.dtype:
                    flat_x = flat_x.to(W1_stack.dtype)
                elif W1_stack.dtype != flat_x.dtype or W2_stack.dtype != flat_x.dtype:
                    W1_stack = W1_stack.to(flat_x.dtype)
                    W2_stack = W2_stack.to(flat_x.dtype)
                if b1_stack is not None and b1_stack.dtype != flat_x.dtype:
                    b1_stack = b1_stack.to(flat_x.dtype)
                if b2_stack is not None and b2_stack.dtype != flat_x.dtype:
                    b2_stack = b2_stack.to(flat_x.dtype)
                if A1_stack is not None and A1_stack.dtype != flat_x.dtype:
                    A1_stack = A1_stack.to(flat_x.dtype)
                    B1_stack = B1_stack.to(flat_x.dtype)
                if A2_stack is not None and A2_stack.dtype != flat_x.dtype:
                    A2_stack = A2_stack.to(flat_x.dtype)
                    B2_stack = B2_stack.to(flat_x.dtype)

                if is_capturing:
                    x_exp = flat_x.unsqueeze(0).expand(self.num_experts, -1, -1)
                    h_pre = torch.bmm(x_exp, W1_stack.transpose(1, 2))
                    if has_lora_e0:
                        h_pre = h_pre + torch.bmm(
                            torch.bmm(x_exp, A1_stack.transpose(1, 2)) * s1, B1_stack.transpose(1, 2)
                        )
                    if b1_stack is not None:
                        h_pre = h_pre + b1_stack
                    h = self.experts[0][1](h_pre)
                    y_all = torch.bmm(h, W2_stack.transpose(1, 2))
                    if has_lora_e2:
                        y_all = y_all + torch.bmm(torch.bmm(h, A2_stack.transpose(1, 2)) * s2, B2_stack.transpose(1, 2))
                    if b2_stack is not None:
                        y_all = y_all + b2_stack
                    routing_weights = torch.zeros(N_tok, self.num_experts, device=x.device, dtype=y_all.dtype)
                    routing_weights.scatter_add_(1, flat_idx, flat_vals.to(y_all.dtype))
                    out = out + (y_all * routing_weights.t().unsqueeze(-1)).sum(dim=0).to(out.dtype)
                    return out.view(B, T, D)

                # Vectorized zero-sync Top-K Capacity Gather + Grouped/Batched GEMM + Scatter:
                # Uses torch._grouped_mm when eligible (zero padding overhead) with automatic packed BMM fallback.
                cap = max(1, min(capacity, N_tok))
                use_grouped_mm = bool(
                    hasattr(torch, "_grouped_mm")
                    and x.is_cuda
                    and flat_x.dtype in (torch.bfloat16, torch.float16)
                    and W1_stack.dtype == flat_x.dtype
                    and W2_stack.dtype == flat_x.dtype
                    and (D % 16 == 0)
                    and (h_dim % 16 == 0)
                    and no_lora_e0
                    and no_lora_e2
                )
                overflow_total = torch.zeros((), dtype=torch.long, device=x.device) if need_stats else None

            if use_grouped_mm:
                try:
                    b1_2d = b1_stack.squeeze(1).to(flat_x.dtype) if b1_stack is not None else None
                    b2_2d = b2_stack.squeeze(1).to(flat_x.dtype) if b2_stack is not None else None
                    act_fn = self.experts[0][1]
                    for k in range(self.top_k):
                        idx_k = flat_idx[:, k]
                        val_k = flat_vals[:, k]
                        order_score = torch.argsort(val_k.float(), descending=True, stable=True)
                        exp_sort = torch.argsort(idx_k[order_score], stable=True)
                        perm = order_score[exp_sort]
                        sorted_exp = idx_k[perm]
                        counts = torch.bincount(sorted_exp, minlength=self.num_experts)
                        starts = counts.cumsum(0) - counts
                        pos_in_exp = torch.arange(N_tok, device=x.device) - starts[sorted_exp]
                        keep = pos_in_exp < cap
                        keep_sort = (~keep).to(torch.int8).argsort(stable=True)
                        perm_k = perm[keep_sort]
                        exp_k = idx_k[perm_k]
                        kept_mask = keep[keep_sort]
                        drop_mask_col = (~kept_mask).unsqueeze(1)
                        kept_counts = counts.clamp(max=cap)
                        offs = kept_counts.cumsum(0).to(torch.int32)

                        if need_stats:
                            accepted_counts = accepted_counts + kept_counts
                            overflow_total = overflow_total + (counts - kept_counts).clamp_min(0).sum()
                            accepted_mask[perm_k, k] = kept_mask

                        x_g = flat_x[perm_k]
                        c_list = None
                        if need_subspace and batch_in_oja is not None:
                            with torch.no_grad(), torch.amp.autocast(device_type=x.device.type, enabled=False):
                                c_list = kept_counts.tolist()
                                x_f = x_g.detach().float()
                                pos = 0
                                for e_i, cnt in enumerate(c_list):
                                    if cnt > 0:
                                        x_e = x_f[pos : pos + cnt]
                                        batch_in_oja[e_i].add_(torch.mm(x_e.t(), torch.mm(x_e, Q_in_cur[e_i])))
                                        pos += cnt

                        h_pre = _GroupedLinearFn.apply(x_g, W1_stack, offs, drop_mask_col)
                        if b1_2d is not None:
                            h_pre = h_pre + b1_2d[exp_k]
                        h = act_fn(h_pre)
                        if need_subspace and batch_hid_oja is not None and batch_hid_sum is not None:
                            with torch.no_grad(), torch.amp.autocast(device_type=x.device.type, enabled=False):
                                if c_list is None:
                                    c_list = kept_counts.tolist()
                                h_f = h.detach().float()
                                pos = 0
                                for e_i, cnt in enumerate(c_list):
                                    if cnt > 0:
                                        h_e = h_f[pos : pos + cnt]
                                        batch_hid_sum[e_i].add_(h_e.sum(dim=0))
                                        batch_hid_oja[e_i].add_(torch.mm(h_e.t(), torch.mm(h_e, Q_hid_cur[e_i])))
                                        pos += cnt

                        y = _GroupedLinearFn.apply(h, W2_stack, offs, drop_mask_col)
                        if b2_2d is not None:
                            y = y + b2_2d[exp_k]

                        w_k = torch.where(kept_mask, val_k[perm_k], val_k.new_zeros(()))
                        weighted_y = (y * w_k.unsqueeze(-1)).to(out.dtype)
                        out = out.index_add(0, perm_k, weighted_y)
                except (RuntimeError, NotImplementedError):
                    use_grouped_mm = False
                    out = torch.zeros_like(flat_x)
                    if need_shared_out := (not use_shared_stream and shared_out is not None):
                        out = out + (self.shared_scale * shared_out).to(out.dtype)
                    if need_stats:
                        accepted_counts.zero_()
                        accepted_mask.zero_()
                        overflow_total.zero_()

            if not use_grouped_mm:
                pad_m = (cap_aligned - cap) if use_te_grouped else ((-cap) % 16)
                tie_break = torch.arange(N_tok, device=x.device, dtype=torch.float32).unsqueeze(1) * 1e-7

                for k in range(self.top_k):
                    idx_k = flat_idx[:, k]
                    val_k = flat_vals[:, k]
                    one_hot_k = F.one_hot(idx_k, num_classes=self.num_experts).bool()  # [N_tok, E]

                    scores_ne = torch.where(one_hot_k, val_k.unsqueeze(1).float() + 1.0 - tie_break, float("-inf"))
                    _, top_cap_idx = torch.topk(scores_ne, k=cap, dim=0)  # [cap, E]
                    top_idx_e = top_cap_idx.t().contiguous()  # [E, cap]
                    valid_e = one_hot_k.t().gather(1, top_idx_e)  # [E, cap]

                    if need_stats:
                        with torch.no_grad():
                            req_k = one_hot_k.sum(dim=0)
                            acc_k = valid_e.sum(dim=1)
                            accepted_counts = accepted_counts + acc_k
                            overflow_total = overflow_total + (req_k - acc_k).clamp_min(0).sum()
                            acc_ne = torch.zeros(self.num_experts, N_tok, dtype=torch.bool, device=x.device)
                            acc_ne.scatter_(1, top_idx_e, valid_e)
                            accepted_mask[:, k] = acc_ne.any(dim=0)

                    gathered_x = flat_x[top_idx_e]  # [E, cap, D]
                    if need_subspace and batch_in_oja is not None:
                        with torch.no_grad(), torch.amp.autocast(device_type=x.device.type, enabled=False):
                            m0 = valid_e.to(dtype=torch.float32)  # [E, cap]
                            x_m = gathered_x.detach().float() * m0.unsqueeze(-1)
                            z_in = torch.bmm(x_m, Q_in_cur)  # [E, cap, k_dirs]
                            batch_in_oja.add_(torch.bmm(x_m.transpose(1, 2), z_in))

                    if pad_m > 0:
                        gathered_x = F.pad(gathered_x, (0, 0, 0, pad_m))
                    if use_te_grouped:
                        h_pre = te_w1(gathered_x.reshape(-1, D), m_splits).view(self.num_experts, cap_aligned, h_dim)
                    else:
                        h_pre = torch.bmm(gathered_x, W1_stack.transpose(1, 2))
                        if has_lora_e0:
                            h_pre = h_pre + torch.bmm(
                                torch.bmm(gathered_x, A1_stack.transpose(1, 2)) * s1, B1_stack.transpose(1, 2)
                            )
                        if b1_stack is not None:
                            h_pre = h_pre + b1_stack
                    h = self.experts[0][1](h_pre)
                    if need_subspace and batch_hid_oja is not None and batch_hid_sum is not None:
                        with torch.no_grad(), torch.amp.autocast(device_type=x.device.type, enabled=False):
                            h_cap = (h[:, :cap, :] if pad_m > 0 else h).detach().float()
                            m0 = valid_e.to(dtype=torch.float32)
                            h_m = h_cap * m0.unsqueeze(-1)
                            batch_hid_sum.add_(h_m.sum(dim=1))
                            z_hid = torch.bmm(h_m, Q_hid_cur)  # [E, cap, k_dirs]
                            batch_hid_oja.add_(torch.bmm(h_m.transpose(1, 2), z_hid))
                    if use_te_grouped:
                        y = te_w2(h.reshape(-1, h_dim), m_splits).view(self.num_experts, cap_aligned, D)
                    else:
                        y = torch.bmm(h, W2_stack.transpose(1, 2))
                        if has_lora_e2:
                            y = y + torch.bmm(torch.bmm(h, A2_stack.transpose(1, 2)) * s2, B2_stack.transpose(1, 2))
                        if b2_stack is not None:
                            y = y + b2_stack
                    if pad_m > 0:
                        y = y[:, :cap, :]

                    weights_e = (val_k[top_idx_e] * valid_e.to(val_k.dtype)).unsqueeze(-1)
                    weighted_y = (y * weights_e).to(out.dtype)
                    out = out.index_add(0, top_idx_e.reshape(-1), weighted_y.reshape(-1, D))

            if need_stats and overflow_total is not None:
                if self._overflow_counter.device != overflow_total.device:
                    self._overflow_counter = self._overflow_counter.to(overflow_total.device)
                self._overflow_counter.add_(overflow_total)
        elif can_batch_swiglu:
            flat_x_sw, Wg_stack, Wu_stack, Wd_stack, bg_stack, bu_stack, bd_stack = self._get_swiglu_weight_stacks(
                flat_x, swiglu_bg, swiglu_bu, swiglu_bd
            )
            sw_h_dim = int(Wg_stack.size(1))
            if is_capturing:
                x_exp = flat_x_sw.unsqueeze(0).expand(self.num_experts, -1, -1)
                g_pre = torch.bmm(x_exp, Wg_stack.transpose(1, 2))
                u_pre = torch.bmm(x_exp, Wu_stack.transpose(1, 2))
                if bg_stack is not None:
                    g_pre = g_pre + bg_stack
                if bu_stack is not None:
                    u_pre = u_pre + bu_stack
                h_sw = fast_swiglu(g_pre, u_pre)
                y_all = torch.bmm(h_sw, Wd_stack.transpose(1, 2))
                if bd_stack is not None:
                    y_all = y_all + bd_stack
                routing_weights = torch.zeros(N_tok, self.num_experts, device=x.device, dtype=y_all.dtype)
                routing_weights.scatter_add_(1, flat_idx, flat_vals.to(y_all.dtype))
                out = out + (y_all * routing_weights.t().unsqueeze(-1)).sum(dim=0).to(out.dtype)
                return out.view(B, T, D)

            cap = max(1, min(capacity, N_tok))
            use_grouped_sw = bool(
                hasattr(torch, "_grouped_mm")
                and x.is_cuda
                and flat_x_sw.dtype in (torch.bfloat16, torch.float16)
                and Wg_stack.dtype == flat_x_sw.dtype
                and Wu_stack.dtype == flat_x_sw.dtype
                and Wd_stack.dtype == flat_x_sw.dtype
                and (D % 16 == 0)
                and (sw_h_dim % 16 == 0)
            )
            overflow_total = torch.zeros((), dtype=torch.long, device=x.device) if need_stats else None
            if use_grouped_sw:
                try:
                    bg_2d = bg_stack.squeeze(1).to(flat_x_sw.dtype) if bg_stack is not None else None
                    bu_2d = bu_stack.squeeze(1).to(flat_x_sw.dtype) if bu_stack is not None else None
                    bd_2d = bd_stack.squeeze(1).to(flat_x_sw.dtype) if bd_stack is not None else None
                    for k in range(self.top_k):
                        idx_k = flat_idx[:, k]
                        val_k = flat_vals[:, k]
                        order_score = torch.argsort(val_k.float(), descending=True, stable=True)
                        exp_sort = torch.argsort(idx_k[order_score], stable=True)
                        perm = order_score[exp_sort]
                        sorted_exp = idx_k[perm]
                        counts = torch.bincount(sorted_exp, minlength=self.num_experts)
                        starts = counts.cumsum(0) - counts
                        pos_in_exp = torch.arange(N_tok, device=x.device) - starts[sorted_exp]
                        keep = pos_in_exp < cap
                        keep_sort = (~keep).to(torch.int8).argsort(stable=True)
                        perm_k = perm[keep_sort]
                        exp_k = idx_k[perm_k]
                        kept_mask = keep[keep_sort]
                        drop_mask_col = (~kept_mask).unsqueeze(1)
                        kept_counts = counts.clamp(max=cap)
                        offs = kept_counts.cumsum(0).to(torch.int32)

                        if need_stats:
                            accepted_counts = accepted_counts + kept_counts
                            overflow_total = overflow_total + (counts - kept_counts).clamp_min(0).sum()
                            accepted_mask[perm_k, k] = kept_mask

                        x_g = flat_x_sw[perm_k]
                        c_list = None
                        if need_subspace and batch_in_oja is not None:
                            with torch.no_grad(), torch.amp.autocast(device_type=x.device.type, enabled=False):
                                c_list = kept_counts.tolist()
                                x_f = x_g.detach().float()
                                pos = 0
                                for e_i, cnt in enumerate(c_list):
                                    if cnt > 0:
                                        x_e = x_f[pos : pos + cnt]
                                        batch_in_oja[e_i].add_(torch.mm(x_e.t(), torch.mm(x_e, Q_in_cur[e_i])))
                                        pos += cnt

                        has_exp_lora_sw = int(getattr(self, "expert_lora_rank", 0)) > 0
                        g_pre = _GroupedLinearFn.apply(x_g, Wg_stack, offs, drop_mask_col)
                        u_pre = _GroupedLinearFn.apply(x_g, Wu_stack, offs, drop_mask_col)
                        if has_exp_lora_sw:
                            g_pre = g_pre + self._apply_grouped_lora_delta(
                                x_g, self.expert_lora_gate_A, self.expert_lora_gate_B, offs, kept_counts, drop_mask_col, True
                            )
                            u_pre = u_pre + self._apply_grouped_lora_delta(
                                x_g, self.expert_lora_up_A, self.expert_lora_up_B, offs, kept_counts, drop_mask_col, True
                            )
                        if bg_2d is not None:
                            g_pre = g_pre + bg_2d[exp_k]
                        if bu_2d is not None:
                            u_pre = u_pre + bu_2d[exp_k]
                        h_sw = fast_swiglu(g_pre, u_pre)
                        if need_subspace and batch_hid_oja is not None and batch_hid_sum is not None:
                            with torch.no_grad(), torch.amp.autocast(device_type=x.device.type, enabled=False):
                                if c_list is None:
                                    c_list = kept_counts.tolist()
                                h_f = h_sw.detach().float()
                                pos = 0
                                for e_i, cnt in enumerate(c_list):
                                    if cnt > 0:
                                        h_e = h_f[pos : pos + cnt]
                                        batch_hid_sum[e_i].add_(h_e.sum(dim=0))
                                        batch_hid_oja[e_i].add_(torch.mm(h_e.t(), torch.mm(h_e, Q_hid_cur[e_i])))
                                        pos += cnt

                        y = _GroupedLinearFn.apply(h_sw, Wd_stack, offs, drop_mask_col)
                        if has_exp_lora_sw:
                            y = y + self._apply_grouped_lora_delta(
                                h_sw, self.expert_lora_down_A, self.expert_lora_down_B, offs, kept_counts, drop_mask_col, True
                            )
                        if bd_2d is not None:
                            y = y + bd_2d[exp_k]
                        w_k = torch.where(kept_mask, val_k[perm_k], val_k.new_zeros(()))
                        out = out.index_add(0, perm_k, (y * w_k.unsqueeze(-1)).to(out.dtype))
                except (RuntimeError, NotImplementedError):
                    use_grouped_sw = False
                    out = torch.zeros_like(flat_x)
                    if not use_shared_stream and shared_out is not None:
                        out = out + (self.shared_scale * shared_out).to(out.dtype)
                    if need_stats:
                        accepted_counts.zero_()
                        accepted_mask.zero_()
                        overflow_total.zero_()

            if not use_grouped_sw:
                pad_m = (-cap) % 16
                tie_break = torch.arange(N_tok, device=x.device, dtype=torch.float32).unsqueeze(1) * 1e-7
                for k in range(self.top_k):
                    idx_k = flat_idx[:, k]
                    val_k = flat_vals[:, k]
                    one_hot_k = F.one_hot(idx_k, num_classes=self.num_experts).bool()
                    scores_ne = torch.where(one_hot_k, val_k.unsqueeze(1).float() + 1.0 - tie_break, float("-inf"))
                    _, top_cap_idx = torch.topk(scores_ne, k=cap, dim=0)
                    top_idx_e = top_cap_idx.t().contiguous()
                    valid_e = one_hot_k.t().gather(1, top_idx_e)

                    if need_stats:
                        with torch.no_grad():
                            req_k = one_hot_k.sum(dim=0)
                            acc_k = valid_e.sum(dim=1)
                            accepted_counts = accepted_counts + acc_k
                            overflow_total = overflow_total + (req_k - acc_k).clamp_min(0).sum()
                            acc_ne = torch.zeros(self.num_experts, N_tok, dtype=torch.bool, device=x.device)
                            acc_ne.scatter_(1, top_idx_e, valid_e)
                            accepted_mask[:, k] = acc_ne.any(dim=0)

                    gathered_x = flat_x_sw[top_idx_e]
                    if need_subspace and batch_in_oja is not None:
                        with torch.no_grad(), torch.amp.autocast(device_type=x.device.type, enabled=False):
                            m0 = valid_e.to(dtype=torch.float32)
                            x_m = gathered_x.detach().float() * m0.unsqueeze(-1)
                            z_in = torch.bmm(x_m, Q_in_cur)
                            batch_in_oja.add_(torch.bmm(x_m.transpose(1, 2), z_in))

                    if pad_m > 0:
                        gathered_x = F.pad(gathered_x, (0, 0, 0, pad_m))
                    has_exp_lora_bmm = int(getattr(self, "expert_lora_rank", 0)) > 0
                    g_pre = torch.bmm(gathered_x, Wg_stack.transpose(1, 2))
                    u_pre = torch.bmm(gathered_x, Wu_stack.transpose(1, 2))
                    if has_exp_lora_bmm:
                        s_lora = float(getattr(self, "expert_lora_scale", 1.0))
                        gx_dt = gathered_x.dtype
                        g_pre = g_pre + torch.bmm(
                            torch.bmm(gathered_x, self.expert_lora_gate_A.to(gx_dt).transpose(1, 2)),
                            self.expert_lora_gate_B.to(gx_dt).transpose(1, 2),
                        ) * s_lora
                        u_pre = u_pre + torch.bmm(
                            torch.bmm(gathered_x, self.expert_lora_up_A.to(gx_dt).transpose(1, 2)),
                            self.expert_lora_up_B.to(gx_dt).transpose(1, 2),
                        ) * s_lora
                    if bg_stack is not None:
                        g_pre = g_pre + bg_stack
                    if bu_stack is not None:
                        u_pre = u_pre + bu_stack
                    h_sw = fast_swiglu(g_pre, u_pre)
                    if need_subspace and batch_hid_oja is not None and batch_hid_sum is not None:
                        with torch.no_grad(), torch.amp.autocast(device_type=x.device.type, enabled=False):
                            h_cap = (h_sw[:, :cap, :] if pad_m > 0 else h_sw).detach().float()
                            m0 = valid_e.to(dtype=torch.float32)
                            h_m = h_cap * m0.unsqueeze(-1)
                            batch_hid_sum.add_(h_m.sum(dim=1))
                            z_hid = torch.bmm(h_m, Q_hid_cur)
                            batch_hid_oja.add_(torch.bmm(h_m.transpose(1, 2), z_hid))
                    y = torch.bmm(h_sw, Wd_stack.transpose(1, 2))
                    if has_exp_lora_bmm:
                        s_lora = float(getattr(self, "expert_lora_scale", 1.0))
                        hs_dt = h_sw.dtype
                        y = y + torch.bmm(
                            torch.bmm(h_sw, self.expert_lora_down_A.to(hs_dt).transpose(1, 2)),
                            self.expert_lora_down_B.to(hs_dt).transpose(1, 2),
                        ) * s_lora
                    if bd_stack is not None:
                        y = y + bd_stack
                    if pad_m > 0:
                        y = y[:, :cap, :]
                    weights_e = (val_k[top_idx_e] * valid_e.to(val_k.dtype)).unsqueeze(-1)
                    out = out.index_add(0, top_idx_e.reshape(-1), (y * weights_e).to(out.dtype).reshape(-1, D))

            if need_stats and overflow_total is not None:
                if self._overflow_counter.device != overflow_total.device:
                    self._overflow_counter = self._overflow_counter.to(overflow_total.device)
                self._overflow_counter.add_(overflow_total)
        elif can_batch_nvfp4_swiglu:
            routed_nv, nv_acc, nv_mask, nv_over = self._run_swiglu_nvfp4_grouped(
                flat_x,
                flat_idx,
                flat_vals,
                e_fp4=nv_batch[1],
                all_bg=nv_batch[2],
                all_bu=nv_batch[3],
                all_bd=nv_batch[4],
                had_g=nv_batch[5],
                had_u=nv_batch[6],
                had_d=nv_batch[7],
                capacity=(capacity if self.training else None),
                need_stats=need_stats,
                need_subspace=need_subspace,
                batch_in_oja=batch_in_oja,
                batch_hid_oja=batch_hid_oja,
                batch_hid_sum=batch_hid_sum,
                Q_in_cur=Q_in_cur,
                Q_hid_cur=Q_hid_cur,
            )
            out = out + routed_nv
            if need_stats:
                accepted_counts = nv_acc
                accepted_mask = nv_mask
                if nv_over is not None:
                    if self._overflow_counter.device != nv_over.device:
                        self._overflow_counter = self._overflow_counter.to(nv_over.device)
                    self._overflow_counter.add_(nv_over)
        else:
            flat_e = flat_idx.reshape(-1)
            flat_w = flat_vals.reshape(-1)
            tok_ids_all = torch.arange(N_tok, device=x.device).repeat_interleave(self.top_k)
            k_ids_all = torch.arange(self.top_k, device=x.device).repeat(N_tok)

            if self.training and capacity < N_tok:
                bucket = k_ids_all * self.num_experts + flat_e
                ord_score = torch.argsort(flat_w.float(), descending=True, stable=True)
                ord_bucket = torch.argsort(bucket[ord_score], stable=True)
                p_cap = ord_score[ord_bucket]
                b_sorted = bucket[p_cap]
                b_counts = torch.bincount(b_sorted, minlength=self.top_k * self.num_experts)
                b_starts = b_counts.cumsum(0) - b_counts
                pos_in_b = torch.arange(flat_e.numel(), device=x.device) - b_starts[b_sorted]
                keep_sorted = pos_in_b < capacity
                if need_stats:
                    dropped_t = (b_counts - b_counts.clamp(max=capacity)).sum()
                    if self._overflow_counter.device != dropped_t.device:
                        self._overflow_counter = self._overflow_counter.to(dropped_t.device)
                    self._overflow_counter.add_(dropped_t)
                kept_p = p_cap[keep_sorted]
                kept_e = flat_e[kept_p]
                kept_tok = tok_ids_all[kept_p]
                kept_k = k_ids_all[kept_p]
                kept_w = flat_w[kept_p]
            else:
                kept_e, kept_tok, kept_k, kept_w = flat_e, tok_ids_all, k_ids_all, flat_w

            e_order = torch.argsort(kept_e, stable=True)
            sorted_tok = kept_tok[e_order]
            sorted_w = kept_w[e_order]
            counts_t = torch.bincount(kept_e, minlength=self.num_experts)
            if need_stats:
                accepted_counts = counts_t
                accepted_mask[kept_tok, kept_k] = True
            counts_list = counts_t.tolist()
            chunks = flat_x[sorted_tok].split(counts_list)
            ys: list[torch.Tensor] = []

            for e, expert_input in enumerate(chunks):
                orig_tokens = counts_list[e]
                if orig_tokens == 0:
                    continue
                pad = (-orig_tokens) % 16

                if need_subspace and batch_in_oja is not None:
                    with torch.no_grad(), torch.amp.autocast(device_type=x.device.type, enabled=False):
                        x_m_e = expert_input.detach().float()
                        z_in_e = torch.mm(x_m_e, Q_in_cur[e])
                        batch_in_oja[e].add_(torch.mm(x_m_e.t(), z_in_e))

                if pad:
                    expert_input = F.pad(expert_input, (0, 0, 0, pad))

                if (
                    need_subspace
                    and batch_hid_oja is not None
                    and batch_hid_sum is not None
                    and (
                        hasattr(self.experts[e], "forward_with_hidden")
                        or (isinstance(self.experts[e], nn.Sequential) and len(self.experts[e]) >= 3)
                    )
                ):
                    if hasattr(self.experts[e], "forward_with_hidden"):
                        expert_output, h_e = self.experts[e].forward_with_hidden(expert_input)
                        with torch.no_grad(), torch.amp.autocast(device_type=x.device.type, enabled=False):
                            h_valid = (h_e[:orig_tokens] if pad else h_e).detach().float()
                            batch_hid_sum[e].add_(h_valid.sum(dim=0))
                            z_hid_e = torch.mm(h_valid, Q_hid_cur[e])
                            batch_hid_oja[e].add_(torch.mm(h_valid.t(), z_hid_e))
                    else:
                        h_e = self.experts[e][1](self.experts[e][0](expert_input))
                        with torch.no_grad(), torch.amp.autocast(device_type=x.device.type, enabled=False):
                            h_valid = (h_e[:orig_tokens] if pad else h_e).detach().float()
                            batch_hid_sum[e].add_(h_valid.sum(dim=0))
                            z_hid_e = torch.mm(h_valid, Q_hid_cur[e])
                            batch_hid_oja[e].add_(torch.mm(h_valid.t(), z_hid_e))
                        expert_output = self.experts[e][2](h_e)
                else:
                    expert_output = self.experts[e](expert_input)

                if pad:
                    expert_output = expert_output[:orig_tokens]
                ys.append(expert_output)

            if ys:
                y_all = torch.cat(ys, dim=0)
                out = out.index_add(0, sorted_tok, (y_all * sorted_w.unsqueeze(-1)).to(out.dtype))

        if need_stats:
            requested_counts = torch.bincount(flat_idx.flatten(), minlength=self.num_experts)
            dropped_counts = (requested_counts - accepted_counts).clamp_min(0)
            routing_result = RoutingResult(
                indices=flat_idx,
                weights=flat_vals,
                accepted_mask=accepted_mask,
                requested_counts=requested_counts,
                accepted_counts=accepted_counts,
                dropped_counts=dropped_counts,
            )
            self._update_routing_stats(
                flat_x,
                routing_result,
                batch_in_oja=batch_in_oja,
                batch_hid_oja=batch_hid_oja,
                batch_hid_sum=batch_hid_sum,
                q_in_cur=Q_in_cur,
                q_hid_cur=Q_hid_cur,
                update_subspace=need_subspace,
            )

        if self.training and not getattr(self, "_step_managed_by_engine", False) and not is_checkpoint_recomputing():
            self._global_step += 1

        if use_shared_stream and shared_out is not None:
            torch.cuda.current_stream().wait_event(shared_event)
            out = out + (self.shared_scale * shared_out).to(out.dtype)

        return out.reshape(B, T, D)

    @torch.no_grad()
    def _update_routing_stats(
        self,
        flat_x,
        result: RoutingResult,
        batch_in_oja: torch.Tensor | None = None,
        batch_hid_oja: torch.Tensor | None = None,
        batch_hid_sum: torch.Tensor | None = None,
        q_in_cur: torch.Tensor | None = None,
        q_hid_cur: torch.Tensor | None = None,
        update_subspace: bool = True,
    ):
        """Update non-gradient routing state and Block-Oja activation subspaces without CPU-GPU syncs."""
        with torch.amp.autocast(device_type=flat_x.device.type, enabled=False):
            return self._update_routing_stats_impl(
                flat_x,
                result,
                batch_in_oja=batch_in_oja,
                batch_hid_oja=batch_hid_oja,
                batch_hid_sum=batch_hid_sum,
                q_in_cur=q_in_cur,
                q_hid_cur=q_hid_cur,
                update_subspace=update_subspace,
            )

    @torch.no_grad()
    def _update_routing_stats_impl(
        self,
        flat_x,
        result: RoutingResult,
        batch_in_oja: torch.Tensor | None = None,
        batch_hid_oja: torch.Tensor | None = None,
        batch_hid_sum: torch.Tensor | None = None,
        q_in_cur: torch.Tensor | None = None,
        q_hid_cur: torch.Tensor | None = None,
        update_subspace: bool = True,
    ):
        target = max(1.0, float((flat_x.size(0) * self.top_k) / self.num_experts))

        # Continuous proportional bias steering:
        # Decouples load-balancing from LM loss gradients while eliminating bang-bang chattering
        counts_f = result.requested_counts.float().to(device=self.expert_bias.device)
        error_ratio = (counts_f - target) / target
        self._pending_bias_update = -error_ratio * MOE_BIAS_UPDATE_RATE

        # Expert utilization ratio reflects actual accepted tokens processed
        batch_ratio = result.accepted_counts.float() / target
        self.expert_load_ratio.mul_(0.9).add_(batch_ratio.to(self.expert_load_ratio.device), alpha=0.1)
        self.last_counts = result.requested_counts.detach()
        self.last_requested_counts = result.requested_counts.detach()
        self.last_accepted_counts = result.accepted_counts.detach()
        self.last_dropped_counts = result.dropped_counts.detach()
        self.last_target = target
        if not update_subspace:
            return

        # Vectorized Centroid & Block-Oja Subspace EMA update across all experts simultaneously
        ema_decay = float(getattr(self, "centroid_ema", CENTROID_EMA))
        k_dirs = int(getattr(self, "subspace_dirs", CENTROID_SUBSPACE_DIRS))
        h_dim = int(getattr(self, "hidden_dim", self.dim * EXPERT_HIDDEN_MULTIPLIER))
        dev = flat_x.device
        dt = flat_x.dtype

        if (
            self.last_centroids is None
            or self.last_centroids.device != dev
            or self.last_centroids.shape != (self.num_experts, self.dim)
        ):
            self.last_centroids = torch.zeros(self.num_experts, self.dim, device=dev, dtype=dt)
        if (
            getattr(self, "last_contrastive_centroids", None) is None
            or self.last_contrastive_centroids.device != dev
            or self.last_contrastive_centroids.shape != (self.num_experts, self.dim)
        ):
            self.last_contrastive_centroids = torch.zeros(self.num_experts, self.dim, device=dev, dtype=dt)
        if (
            getattr(self, "last_input_subspace", None) is None
            or self.last_input_subspace.device != dev
            or self.last_input_subspace.shape != (self.num_experts, self.dim, k_dirs)
        ):
            self.last_input_subspace = torch.zeros(self.num_experts, self.dim, k_dirs, device=dev, dtype=dt)
        if (
            getattr(self, "last_hidden_centroids", None) is None
            or self.last_hidden_centroids.device != dev
            or self.last_hidden_centroids.shape != (self.num_experts, h_dim)
        ):
            self.last_hidden_centroids = torch.zeros(self.num_experts, h_dim, device=dev, dtype=dt)
        if (
            getattr(self, "last_hidden_contrastive_centroids", None) is None
            or self.last_hidden_contrastive_centroids.device != dev
            or self.last_hidden_contrastive_centroids.shape != (self.num_experts, h_dim)
        ):
            self.last_hidden_contrastive_centroids = torch.zeros(self.num_experts, h_dim, device=dev, dtype=dt)
        if (
            getattr(self, "last_hidden_subspace", None) is None
            or self.last_hidden_subspace.device != dev
            or self.last_hidden_subspace.shape != (self.num_experts, h_dim, k_dirs)
        ):
            self.last_hidden_subspace = torch.zeros(self.num_experts, h_dim, k_dirs, device=dev, dtype=dt)

        n_tok = flat_x.size(0)
        x_det = flat_x.detach()
        expert_token_mask = torch.zeros(n_tok, self.num_experts, dtype=torch.bool, device=dev)
        expert_token_mask.scatter_(1, result.indices, result.accepted_mask)
        mask_f = expert_token_mask.t().to(dtype=torch.float32)  # [E, N_tok]
        counts = mask_f.sum(dim=1, keepdim=True)  # [E, 1]
        safe_counts = counts.clamp_min(1.0)
        has_tokens = counts > 0

        # Pre-update global reference means (for standalone update_routing_stats fallback)
        if q_in_cur is None:
            sub_in_f = self.last_input_subspace.float()
            uninit_in = (sub_in_f.norm(dim=(1, 2)) < 1e-6).view(self.num_experts, 1, 1)
            q_in_cur = torch.where(uninit_in, self._get_oja_probe(self.dim, k_dirs, dev), sub_in_f)
        if q_hid_cur is None:
            sub_hid_f = self.last_hidden_subspace.float()
            uninit_hid = (sub_hid_f.norm(dim=(1, 2)) < 1e-6).view(self.num_experts, 1, 1)
            q_hid_cur = torch.where(uninit_hid, self._get_oja_probe(h_dim, k_dirs, dev), sub_hid_f)

        if batch_in_oja is None:
            batch_in_oja = torch.zeros(self.num_experts, self.dim, k_dirs, device=dev, dtype=torch.float32)
            x_det_f = x_det.float()
            for e_i in range(self.num_experts):
                w_row = mask_f[e_i].unsqueeze(-1)
                z_e = torch.mm(x_det_f, q_in_cur[e_i])
                batch_in_oja[e_i] = torch.mm((x_det_f * w_row).t(), z_e)

        batch_centroids = (torch.mm(mask_f, x_det.float()) / safe_counts).to(dtype=dt)
        is_uninit = self.last_centroids.float().norm(dim=-1, keepdim=True) < 1e-6
        blended = torch.where(
            is_uninit,
            batch_centroids,
            self.last_centroids * ema_decay + batch_centroids * (1.0 - ema_decay),
        )
        self.last_centroids.copy_(torch.where(has_tokens, blended, self.last_centroids))

        # Contrastive input centroids: delta_mu_e = mu_e - mean_{j in active}(mu_j)
        act_in = (self.last_centroids.float().norm(dim=-1, keepdim=True) > 1e-6).to(dt)
        mean_in = (self.last_centroids * act_in).sum(dim=0, keepdim=True) / act_in.sum().clamp_min(1.0)
        contr_in = (self.last_centroids - mean_in) if self.num_experts > 1 else self.last_centroids
        contr_in = torch.where(contr_in.float().norm(dim=-1, keepdim=True) > 1e-6, contr_in, self.last_centroids)
        self.last_contrastive_centroids.copy_(contr_in)

        # Matrix-free Block-Oja + Contrastive Anchor for input subspace [E, D, k_dirs]
        sub_ema = min(ema_decay, 0.65)
        y_cov_in = batch_in_oja / safe_counts.unsqueeze(-1)
        delta_in = self.last_contrastive_centroids.float().unsqueeze(-1)  # [E, D, 1]
        delta_in_hat = delta_in / delta_in.norm(dim=1, keepdim=True).clamp_min(1e-8)
        s_in = (y_cov_in.norm(dim=(1, 2), keepdim=True) / math.sqrt(float(k_dirs))).clamp_min(1e-8)
        y_hat_in = y_cov_in / s_in
        y_batch_in = y_hat_in + 0.15 * torch.bmm(delta_in_hat, torch.bmm(delta_in_hat.transpose(1, 2), q_in_cur))
        is_uninit_sub_in = (self.last_input_subspace.float().norm(dim=(1, 2)) < 1e-6).view(self.num_experts, 1, 1)
        y_init_in = y_batch_in.clone()
        y_init_in[:, :, 0] = y_init_in[:, :, 0] + 0.25 * delta_in_hat.squeeze(-1)
        u_in = torch.where(
            is_uninit_sub_in,
            y_init_in + 1e-4 * q_in_cur,
            sub_ema * q_in_cur + (1.0 - sub_ema) * y_batch_in,
        )
        ortho_in = _orthonormalize_subspace_batch(u_in, prev_dirs=q_in_cur).to(dtype=dt)
        self.last_input_subspace.copy_(torch.where(has_tokens.unsqueeze(-1), ortho_in, self.last_input_subspace))

        # True post-activation hidden centroids and Block-Oja hidden subspace [E, H, k_dirs]
        if batch_hid_sum is None or batch_hid_oja is None:
            batch_hid_sum = torch.zeros(self.num_experts, h_dim, device=dev, dtype=torch.float32)
            batch_hid_oja = torch.zeros(self.num_experts, h_dim, k_dirs, device=dev, dtype=torch.float32)
            can_stack_w1 = all(
                isinstance(e, nn.Sequential) and getattr(e[0], "weight", None) is not None and not hasattr(e[0], "packed_weight")
                for e in self.experts
            )
            if can_stack_w1:
                W1_s = torch.stack([e[0].weight for e in self.experts], dim=0)
                b1_s = (
                    torch.stack([e[0].bias for e in self.experts], dim=0).unsqueeze(1)
                    if all(getattr(e[0], "bias", None) is not None for e in self.experts)
                    else None
                )
                cap = max(1, min(int(math.ceil(n_tok / self.num_experts * MOE_CAPACITY_MULTIPLIER)), n_tok))
                tie_break = torch.arange(n_tok, device=dev, dtype=torch.float32).unsqueeze(1) * 1e-7
                for k in range(self.top_k):
                    idx_k = result.indices[:, k]
                    val_k = result.weights[:, k]
                    one_hot_k = F.one_hot(idx_k, num_classes=self.num_experts).bool()
                    scores_ne = torch.where(one_hot_k, val_k.unsqueeze(1).float() + 1.0 - tie_break, float("-inf"))
                    _, top_cap_idx = torch.topk(scores_ne, k=cap, dim=0)
                    top_idx_e = top_cap_idx.t().contiguous()
                    valid_e = one_hot_k.t().gather(1, top_idx_e)
                    gx = x_det[top_idx_e]
                    hp = torch.bmm(gx, W1_s.transpose(1, 2))
                    if b1_s is not None:
                        hp = hp + b1_s
                    h_c_raw = self.experts[0][1](hp).detach().float()
                    m0 = valid_e.to(dtype=torch.float32)
                    h_m = h_c_raw * m0.unsqueeze(-1)
                    batch_hid_sum.add_(h_m.sum(dim=1))
                    z_hid = torch.bmm(h_m, q_hid_cur)
                    batch_hid_oja.add_(torch.bmm(h_m.transpose(1, 2), z_hid))

        batch_h_centroids = (batch_hid_sum / safe_counts).to(dtype=dt)
        h_uninit = self.last_hidden_centroids.float().norm(dim=-1, keepdim=True) < 1e-6
        h_blended = torch.where(
            h_uninit,
            batch_h_centroids,
            self.last_hidden_centroids * ema_decay + batch_h_centroids * (1.0 - ema_decay),
        )
        self.last_hidden_centroids.copy_(torch.where(has_tokens, h_blended, self.last_hidden_centroids))

        act_hid = (self.last_hidden_centroids.float().norm(dim=-1, keepdim=True) > 1e-6).to(dt)
        mean_hid = (self.last_hidden_centroids * act_hid).sum(dim=0, keepdim=True) / act_hid.sum().clamp_min(1.0)
        contr_hid = (self.last_hidden_centroids - mean_hid) if self.num_experts > 1 else self.last_hidden_centroids
        contr_hid = torch.where(
            contr_hid.float().norm(dim=-1, keepdim=True) > 1e-6, contr_hid, self.last_hidden_centroids
        )
        self.last_hidden_contrastive_centroids.copy_(contr_hid)

        # Matrix-free Block-Oja + Contrastive Anchor for hidden subspace [E, H, k_dirs]
        y_cov_hid = batch_hid_oja / safe_counts.unsqueeze(-1)
        delta_hid = self.last_hidden_contrastive_centroids.float().unsqueeze(-1)  # [E, H, 1]
        delta_hid_hat = delta_hid / delta_hid.norm(dim=1, keepdim=True).clamp_min(1e-8)
        s_hid = (y_cov_hid.norm(dim=(1, 2), keepdim=True) / math.sqrt(float(k_dirs))).clamp_min(1e-8)
        y_hat_hid = y_cov_hid / s_hid
        y_batch_hid = y_hat_hid + 0.15 * torch.bmm(delta_hid_hat, torch.bmm(delta_hid_hat.transpose(1, 2), q_hid_cur))
        is_uninit_sub_hid = (self.last_hidden_subspace.float().norm(dim=(1, 2)) < 1e-6).view(self.num_experts, 1, 1)
        y_init_hid = y_batch_hid.clone()
        y_init_hid[:, :, 0] = y_init_hid[:, :, 0] + 0.25 * delta_hid_hat.squeeze(-1)
        u_hid = torch.where(
            is_uninit_sub_hid,
            y_init_hid + 1e-4 * q_hid_cur,
            sub_ema * q_hid_cur + (1.0 - sub_ema) * y_batch_hid,
        )
        ortho_hid = _orthonormalize_subspace_batch(u_hid, prev_dirs=q_hid_cur).to(dtype=dt)
        self.last_hidden_subspace.copy_(torch.where(has_tokens.unsqueeze(-1), ortho_hid, self.last_hidden_subspace))
        self._recorded_centroids_snapshot = self.last_centroids.detach().clone()
        self._recorded_hidden_snapshot = self.last_hidden_centroids.detach().clone()

    @torch.no_grad()
    def get_batch_steering_subspaces(
        self,
        steer_role: str = "input",
        num_dirs: int = 4,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, list[bool]] | None:
        """Return batched subspaces [E, D, k_eff] and per-expert validity flags without per-expert .item() syncs."""
        if self.last_centroids is None or num_dirs < 1:
            return None
        centroids_overridden = (
            self._recorded_centroids_snapshot is None
            or self._recorded_centroids_snapshot.shape != self.last_centroids.shape
            or self._recorded_centroids_snapshot.device != self.last_centroids.device
            or not torch.equal(self.last_centroids, self._recorded_centroids_snapshot)
        )
        if centroids_overridden:
            return None
        if steer_role == "hidden":
            h_cents = getattr(self, "last_hidden_centroids", None)
            if h_cents is None:
                return None
            hidden_overridden = (
                self._recorded_hidden_snapshot is None
                or self._recorded_hidden_snapshot.shape != h_cents.shape
                or self._recorded_hidden_snapshot.device != h_cents.device
                or not torch.equal(h_cents, self._recorded_hidden_snapshot)
            )
            if hidden_overridden:
                return None
            sub = getattr(self, "last_hidden_subspace", None)
        else:
            sub = getattr(self, "last_input_subspace", None)
        if sub is None:
            return None

        k_eff = min(num_dirs, sub.size(-1))
        sub_k = sub[:, :, :k_eff]
        valid_flags = (sub_k.float().norm(dim=(1, 2)) > 1e-8).tolist()
        dev = device or sub_k.device
        dt = dtype or sub_k.dtype
        return sub_k.to(device=dev, dtype=dt), valid_flags

    @torch.no_grad()
    def get_expert_steering_directions(
        self,
        expert_idx: int,
        steer_role: str = "input",
        num_dirs: int = 4,
        steer_mode: str = "upgraded",
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return (primary_centroid [in_dim], multi_dir_subspace [in_dim, k_c] | None) for expert_idx."""
        if self.last_centroids is None or expert_idx is None or expert_idx >= self.last_centroids.size(0):
            return None, None
        dev = device or self.last_centroids.device
        dt = dtype or self.last_centroids.dtype

        if steer_mode == "legacy":
            c_e = self.last_centroids[expert_idx].to(device=dev, dtype=dt)
            if steer_role == "hidden":
                if expert_idx < len(self.experts):
                    exp = self.experts[expert_idx]
                    if hasattr(exp, "hidden_activation"):
                        h = exp.hidden_activation(
                            c_e.unsqueeze(0).to(device=self.last_centroids.device, dtype=self.last_centroids.dtype)
                        )
                        return h.squeeze(0).to(device=dev, dtype=dt), None
                    if isinstance(exp, nn.Sequential) and len(exp) >= 2:
                        h = exp[0](c_e.unsqueeze(0).to(device=self.last_centroids.device, dtype=self.last_centroids.dtype))
                        if len(exp) > 2:
                            h = exp[1](h)
                        return h.squeeze(0).to(device=dev, dtype=dt), None
                return None, None
            return c_e, None

        centroids_overridden = (
            self._recorded_centroids_snapshot is None
            or self._recorded_centroids_snapshot.shape != self.last_centroids.shape
            or self._recorded_centroids_snapshot.device != self.last_centroids.device
            or not torch.equal(self.last_centroids, self._recorded_centroids_snapshot)
        )
        hidden_overridden = (
            getattr(self, "last_hidden_centroids", None) is not None
            and (
                self._recorded_hidden_snapshot is None
                or self._recorded_hidden_snapshot.shape != self.last_hidden_centroids.shape
                or self._recorded_hidden_snapshot.device != self.last_hidden_centroids.device
                or not torch.equal(self.last_hidden_centroids, self._recorded_hidden_snapshot)
            )
            and float(self.last_hidden_centroids[expert_idx].float().norm().item()) > 1e-8
        )

        if steer_role == "hidden":
            if hidden_overridden:
                h_c = self.last_hidden_centroids[expert_idx].to(device=dev, dtype=dt)
                h_u = F.normalize(h_c.float(), dim=0).to(dtype=dt).unsqueeze(-1)
                return h_c, h_u
            if not centroids_overridden and getattr(self, "last_hidden_centroids", None) is not None:
                h_raw = self.last_hidden_centroids[expert_idx]
                if float(h_raw.float().norm().item()) > 1e-8:
                    h_contr = getattr(self, "last_hidden_contrastive_centroids", None)
                    c_primary = (
                        h_contr[expert_idx]
                        if (h_contr is not None and float(h_contr[expert_idx].float().norm().item()) > 1e-8)
                        else h_raw
                    ).to(device=dev, dtype=dt)
                    h_sub = getattr(self, "last_hidden_subspace", None)
                    if h_sub is not None and num_dirs >= 1:
                        k_eff = min(num_dirs, h_sub.size(-1))
                        sub_mat = h_sub[expert_idx, :, :k_eff].to(device=dev, dtype=dt)
                        if float(sub_mat.float().norm().item()) > 1e-8:
                            return c_primary, sub_mat
                    return c_primary, None
            # Fallback when last_centroids was externally overridden or hidden centroids not yet populated
            c_e = self.last_centroids[expert_idx]
            if float(c_e.float().norm().item()) > 1e-8 and expert_idx < len(self.experts):
                exp = self.experts[expert_idx]
                if hasattr(exp, "hidden_activation"):
                    h = exp.hidden_activation(c_e.unsqueeze(0))
                elif isinstance(exp, nn.Sequential) and len(exp) >= 2:
                    h = exp[0](c_e.unsqueeze(0))
                    if len(exp) > 2:
                        h = exp[1](h)
                else:
                    h = None
                if h is not None:
                    h_vec = h.squeeze(0).to(device=dev, dtype=dt)
                    if float(h_vec.float().norm().item()) > 1e-8:
                        return h_vec, F.normalize(h_vec.float(), dim=0).to(dtype=dt).unsqueeze(-1)
            return None, None

        # steer_role == "input"
        if centroids_overridden:
            c_in = self.last_centroids[expert_idx].to(device=dev, dtype=dt)
            if float(c_in.float().norm().item()) > 1e-8:
                return c_in, F.normalize(c_in.float(), dim=0).to(dtype=dt).unsqueeze(-1)
            return None, None

        in_contr = getattr(self, "last_contrastive_centroids", None)
        c_raw = self.last_centroids[expert_idx]
        c_primary = (
            in_contr[expert_idx]
            if (in_contr is not None and float(in_contr[expert_idx].float().norm().item()) > 1e-8)
            else c_raw
        ).to(device=dev, dtype=dt)
        in_sub = getattr(self, "last_input_subspace", None)
        if in_sub is not None and num_dirs >= 1:
            k_eff = min(num_dirs, in_sub.size(-1))
            sub_mat = in_sub[expert_idx, :, :k_eff].to(device=dev, dtype=dt)
            if float(sub_mat.float().norm().item()) > 1e-8:
                return c_primary, sub_mat
        if float(c_primary.float().norm().item()) > 1e-8:
            return c_primary, F.normalize(c_primary.float(), dim=0).to(dtype=dt).unsqueeze(-1)
        return None, None

    @torch.no_grad()
    def step_bias(self):
        """Apply pending bias updates after backward is complete."""
        if hasattr(self, "_pending_bias_update") and self._pending_bias_update is not None:
            self.expert_bias.add_(self._pending_bias_update.to(self.expert_bias.device)).clamp_(-5.0, 5.0)
            self._pending_bias_update = None

    @torch.no_grad()
    def update_routing_stats(self, x):
        """Update routing state for checkpointed forwards exactly once."""
        B, T, D = x.shape
        N_tok = B * T
        flat_x = x.detach().reshape(N_tok, D)

        bias_free_logits = self.router(x)
        biased_logits = bias_free_logits + self.expert_bias

        if self.training:
            temp = (1.0 - self._global_step.float() / 5000.0).clamp(min=0.1)
            gate_weights = F.softmax(bias_free_logits / temp, dim=-1)
        else:
            gate_weights = F.softmax(bias_free_logits, dim=-1)

        _, top_idx = torch.topk(biased_logits, self.top_k, dim=-1)
        flat_idx = top_idx.reshape(N_tok, self.top_k)
        flat_vals = torch.gather(gate_weights, dim=-1, index=top_idx).reshape(N_tok, self.top_k)
        if self.top_k > 1:
            flat_vals = flat_vals / (flat_vals.sum(dim=-1, keepdim=True) + 1e-20)

        capacity = int(math.ceil(N_tok / self.num_experts * MOE_CAPACITY_MULTIPLIER))
        cap = max(1, min(capacity, N_tok))
        tie_break = torch.arange(N_tok, device=x.device, dtype=torch.float32).unsqueeze(1) * 1e-7
        accepted_counts = torch.zeros(self.num_experts, dtype=torch.long, device=x.device)
        accepted_mask = torch.zeros((N_tok, self.top_k), dtype=torch.bool, device=x.device)

        for k in range(self.top_k):
            idx_k = flat_idx[:, k]
            val_k = flat_vals[:, k]
            one_hot_k = F.one_hot(idx_k, num_classes=self.num_experts).bool()
            scores_ne = torch.where(one_hot_k, val_k.unsqueeze(1).float() + 1.0 - tie_break, float("-inf"))
            _, top_cap_idx = torch.topk(scores_ne, k=cap, dim=0)
            top_idx_e = top_cap_idx.t().contiguous()
            valid_e = one_hot_k.t().gather(1, top_idx_e)
            accepted_counts = accepted_counts + valid_e.sum(dim=1)
            acc_ne = torch.zeros(self.num_experts, N_tok, dtype=torch.bool, device=x.device)
            acc_ne.scatter_(1, top_idx_e, valid_e)
            accepted_mask[:, k] = acc_ne.any(dim=0)

        requested_counts = torch.bincount(flat_idx.flatten(), minlength=self.num_experts)
        dropped_counts = (requested_counts - accepted_counts).clamp_min(0)
        result = RoutingResult(
            indices=flat_idx,
            weights=flat_vals,
            accepted_mask=accepted_mask,
            requested_counts=requested_counts,
            accepted_counts=accepted_counts,
            dropped_counts=dropped_counts,
        )
        self._update_routing_stats(flat_x, result)

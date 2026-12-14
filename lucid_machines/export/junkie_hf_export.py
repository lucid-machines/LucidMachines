"""Standalone Hugging Face Hub exporter for Junkie v2 ("Trooper") models.

Exports any ``JunkieV2Transformer`` instance or `.pt` checkpoint into a fully
self-contained Hugging Face directory (SafeTensors weights, standalone
``configuration_junkie_v2.py``, standalone ``modeling_junkie_v2.py`` with zero
``lucid_machines`` imports, tokenizer artifacts, optional Engram memory pack,
and Model Card ``README.md`` with YAML ``model-index`` metadata) ready for:
- ``AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)``
- Public Hugging Face Hub repositories & Community Evals PRs
- OpenCompass, EvalPlus, and OpenAI-compatible Arena/Artificial Analysis APIs
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

_DEFAULT_HF_TRANSFORMERS_VERSION = "4.49.0"

_SKIP_EXACT_SUFFIXES = (
    "_global_step",
    "_overflow_counter",
    "last_centroids",
    "last_hidden_centroids",
    "last_contrastive_centroids",
    "last_hidden_contrastive_centroids",
    "last_input_subspace",
    "last_hidden_subspace",
    "expert_load_ratio",
)
_SKIP_TOP_PREFIXES = (
    "jev_predictor.",
    "ema_target.",
    "halting_gate.",
    "jev_objective.",
    "engram_gate.",
    "episodic_cross_attn.",
    "calm_logit_fuser.",
)

_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_NVFP4_GROUP_SIZE = 16


def _nvfp4_dequantize_cpu(packed: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Pure PyTorch CPU dequantizer for packed NVFP4 uint8 weights."""
    rows, half_cols = packed.shape
    cols = half_cols * 2
    p = packed.detach().to(device="cpu", dtype=torch.long)
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32)
    nibbles = torch.empty((rows, cols), dtype=torch.long)
    nibbles[:, 0::2] = p & 0x0F
    nibbles[:, 1::2] = (p >> 4) & 0x0F
    mag = nibbles & 7
    sign = torch.where((nibbles & 8) != 0, -1.0, 1.0)
    vals = lut[mag] * sign
    group_scale = scale.detach().to(device="cpu", dtype=torch.float32).repeat_interleave(_NVFP4_GROUP_SIZE, dim=1)[:, :cols]
    return (vals * group_scale).to(dtype=dtype)


_CONFIGURATION_JUNKIE_V2_CODE = '''"""Self-contained configuration for Junkie v2 (Lucid Machines)."""

from transformers.configuration_utils import PretrainedConfig


class JunkieV2Config(PretrainedConfig):
    """Configuration class storing architecture hyperparameters for Junkie v2."""

    model_type = "junkie_v2"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_dim: int = 1024,
        num_heads: int = 8,
        head_dim: int = 128,
        num_prelude_layers: int = 2,
        num_loop_layers: int = 4,
        num_coda_layers: int = 2,
        num_experts: int = 8,
        num_plastic_experts: int = 2,
        top_k_experts: int = 2,
        shared_expert: bool = True,
        shared_expert_scale: float = 0.5,
        shared_hidden_multiplier: int | None = None,
        expert_hidden_multiplier: int = 4,
        factored_plastic_routing: bool = True,
        loop_step_conditioning: bool = True,
        default_loops: int = 4,
        min_loops: int = 1,
        max_loops: int = 12,
        damping_alpha: float = 0.5,
        delta_threshold: float = 0.05,
        surprise_threshold: float = 0.15,
        rope_max_seq_len: int = 8192,
        rms_norm_eps: float = 1e-6,
        plastic_top_k: int = 1,
        use_swiglu: bool = False,
        use_delta_rule: bool = False,
        coda_use_sdpa: bool = False,
        coda_sdpa_alpha: float = 0.0,
        per_token_halting: bool = False,
        use_pointer_copy: bool = False,
        pointer_copy_dim: int = 128,
        use_cache: bool = True,
        tie_word_embeddings: bool = True,
        pad_token_id: int = 0,
        bos_token_id: int = 2,
        eos_token_id: int = 3,
        unk_token_id: int = 1,
        **kwargs,
    ):
        kwargs.pop("model_type", None)
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            unk_token_id=unk_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.num_prelude_layers = int(num_prelude_layers)
        self.num_loop_layers = int(num_loop_layers)
        self.num_coda_layers = int(num_coda_layers)
        self.num_experts = int(num_experts)
        self.num_plastic_experts = int(num_plastic_experts)
        self.top_k_experts = int(top_k_experts)
        self.shared_expert = bool(shared_expert)
        self.shared_expert_scale = float(shared_expert_scale)
        self.shared_hidden_multiplier = int(shared_hidden_multiplier) if shared_hidden_multiplier is not None else None
        self.expert_hidden_multiplier = int(expert_hidden_multiplier)
        self.factored_plastic_routing = bool(factored_plastic_routing)
        self.loop_step_conditioning = bool(loop_step_conditioning)
        self.default_loops = int(default_loops)
        self.min_loops = int(min_loops)
        self.max_loops = int(max_loops)
        self.damping_alpha = float(damping_alpha)
        self.delta_threshold = float(delta_threshold)
        self.surprise_threshold = float(surprise_threshold)
        self.rope_max_seq_len = int(rope_max_seq_len)
        self.rms_norm_eps = float(rms_norm_eps)
        self.plastic_top_k = max(1, int(plastic_top_k))
        self.use_swiglu = bool(use_swiglu)
        self.use_delta_rule = bool(use_delta_rule)
        self.coda_use_sdpa = bool(coda_use_sdpa)
        self.coda_sdpa_alpha = float(coda_sdpa_alpha)
        self.per_token_halting = bool(per_token_halting)
        self.use_pointer_copy = bool(use_pointer_copy)
        self.pointer_copy_dim = max(16, int(pointer_copy_dim))
        self.use_cache = bool(use_cache)
'''

_MODELING_JUNKIE_V2_CODE = '''"""Self-contained Hugging Face implementation of Junkie v2 by Lucid Machines.

This module has zero external dependencies beyond ``torch`` and ``transformers``,
allowing clean execution with ``AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)``.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel

try:
    from transformers.generation.utils import GenerationMixin
except ImportError:
    class GenerationMixin:  # type: ignore[no-redef]
        """Fallback shim when GenerationMixin is already on PreTrainedModel."""

from .configuration_junkie_v2 import JunkieV2Config


class JunkieV2RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(x.dtype) * self.weight.to(x.dtype)


class JunkieV2StepConditionedRMSNorm(nn.Module):
    """LoopFormer step-conditioned RMSNorm."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.base_norm = JunkieV2RMSNorm(dim, eps=eps)
        hid = max(16, min(64, dim // 4))
        self.step_mlp = nn.Sequential(
            nn.Linear(2, hid),
            nn.SiLU(),
            nn.Linear(hid, dim * 2),
        )

    def forward(self, x: torch.Tensor, t_norm: float = 0.0, inv_T: float = 1.0) -> torch.Tensor:
        normed = self.base_norm(x)
        step_feat = torch.tensor([float(t_norm), float(inv_T)], device=x.device, dtype=normed.dtype)
        mod = self.step_mlp(step_feat)
        delta_scale, delta_shift = mod.chunk(2, dim=-1)
        view_shape = (*([1] * (normed.ndim - 1)), -1)
        return normed * (1.0 + delta_scale.view(view_shape)) + delta_shift.view(view_shape)


class JunkieV2RotaryEmbedding(nn.Module):
    """Rotary Position Embedding matching Triune/Junkie v2 RoPE tables."""

    def __init__(self, dim: int, max_seq_len: int = 8192, base: float = 10000.0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.max_seq_len = max(int(max_seq_len), 8192)
        self.base = float(base)
        self._cos_cached: Optional[torch.Tensor] = None
        self._sin_cached: Optional[torch.Tensor] = None

    def _build_cache(self, target_len: int, device: torch.device) -> None:
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, device=device, dtype=torch.float32) / self.dim))
        t = torch.arange(target_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self._cos_cached = emb.cos()
        self._sin_cached = emb.sin()

    def forward(self, seq_len: int, device: torch.device, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        total_len = int(offset) + int(seq_len)
        if (
            self._cos_cached is None
            or self._sin_cached is None
            or self._cos_cached.device != device
            or total_len > self._cos_cached.size(0)
        ):
            cur_len = self._cos_cached.size(0) if self._cos_cached is not None else 0
            target_len = max(total_len, cur_len * 2, self.max_seq_len)
            self._build_cache(target_len, device)
        assert self._cos_cached is not None and self._sin_cached is not None
        return self._cos_cached[offset:total_len], self._sin_cached[offset:total_len]


def _chunk_gla_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference chunked + recurrent Gated Linear Attention."""
    B, T, H, HD = q.shape
    state = (
        initial_state.to(device=q.device, dtype=q.dtype).clone()
        if initial_state is not None
        else torch.zeros(B, H, HD, HD, device=q.device, dtype=q.dtype)
    )
    if T == 1:
        decay = torch.exp(g[:, 0]).unsqueeze(-1)
        key = k[:, 0].unsqueeze(-1)
        value = v[:, 0].unsqueeze(-2)
        state = state * decay + torch.matmul(key, value)
        query = q[:, 0].unsqueeze(-2)
        out = torch.matmul(query, state).squeeze(-2).unsqueeze(1)
        return out, state

    C = chunk_size
    if T >= C:
        num_chunks = T // C
        T_chunk = num_chunks * C
        q_c = q[:, :T_chunk].reshape(B, num_chunks, C, H, HD).permute(0, 3, 1, 2, 4)
        k_c = k[:, :T_chunk].reshape(B, num_chunks, C, H, HD).permute(0, 3, 1, 2, 4)
        v_c = v[:, :T_chunk].reshape(B, num_chunks, C, H, HD).permute(0, 3, 1, 2, 4)
        g_c = g[:, :T_chunk].reshape(B, num_chunks, C, H, HD).permute(0, 3, 1, 2, 4)

        g_cumsum = torch.cumsum(g_c, dim=-2)
        causal_mask = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool)).view(1, 1, 1, C, C)
        q_tilde = q_c.float() * torch.exp(g_cumsum.float())
        k_tilde = k_c.float() * torch.exp(-g_cumsum.float())
        attn_intra = torch.matmul(q_tilde, k_tilde.transpose(-1, -2)).masked_fill(~causal_mask, 0.0).to(v_c.dtype)
        out_intra = torch.matmul(attn_intra, v_c)

        g_last = g_cumsum[:, :, :, -1:, :]
        k_decayed_all = k_c * torch.exp(torch.clamp(g_last - g_cumsum, max=0.0))
        chunk_decay = torch.exp(g_last)
        kv_all = torch.matmul(k_decayed_all.transpose(-1, -2), v_c)

        q_exp = q_c * torch.exp(g_cumsum)
        out_inter = []
        for i in range(num_chunks):
            out_inter.append(torch.matmul(q_exp[:, :, i], state))
            decay_i = chunk_decay[:, :, i, 0, :].unsqueeze(-1)
            state = state * decay_i + kv_all[:, :, i]
        out_chunks = (out_intra + torch.stack(out_inter, dim=2)).permute(0, 2, 3, 1, 4).reshape(B, T_chunk, H, HD)
        if T == T_chunk:
            return out_chunks, state

        outputs = [out_chunks]
        for timestep in range(T_chunk, T):
            decay = torch.exp(g[:, timestep]).unsqueeze(-1)
            state = state * decay + torch.matmul(k[:, timestep].unsqueeze(-1), v[:, timestep].unsqueeze(-2))
            outputs.append(torch.matmul(q[:, timestep].unsqueeze(-2), state).squeeze(-2).unsqueeze(1))
        return torch.cat(outputs, dim=1), state

    outputs = []
    for timestep in range(T):
        decay = torch.exp(g[:, timestep]).unsqueeze(-1)
        state = state * decay + torch.matmul(k[:, timestep].unsqueeze(-1), v[:, timestep].unsqueeze(-2))
        outputs.append(torch.matmul(q[:, timestep].unsqueeze(-2), state).squeeze(-2))
    return torch.stack(outputs, dim=1), state


def _chunk_gated_deltanet_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference Gated DeltaNet recurrent transition (erase-before-write)."""
    B, T, H, HD = q.shape
    state = (
        initial_state.to(device=q.device, dtype=q.dtype).clone()
        if initial_state is not None
        else torch.zeros(B, H, HD, HD, device=q.device, dtype=q.dtype)
    )
    decay = torch.exp(torch.clamp(g, max=0.0))
    outputs = []
    for t in range(T):
        d_t = decay[:, t].unsqueeze(-1)
        state = state * d_t
        v_pred = torch.matmul(k[:, t].unsqueeze(-2), state).squeeze(-2)
        u_t = v[:, t] - v_pred
        write = torch.matmul(k[:, t].unsqueeze(-1), u_t.unsqueeze(-2))
        state = state + write
        outputs.append(torch.matmul(q[:, t].unsqueeze(-2), state).squeeze(-2))
    return torch.stack(outputs, dim=1), state


class JunkieV2GLA(nn.Module):
    """Vectorised Gated Linear Attention / Gated DeltaNet with RoPE."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        max_seq_len: int = 8192,
        use_delta_rule: bool = False,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.hidden_dim = self.heads * self.head_dim
        self.use_delta_rule = bool(use_delta_rule)
        self.q_proj = nn.Linear(self.dim, self.hidden_dim, bias=False)
        self.k_proj = nn.Linear(self.dim, self.hidden_dim, bias=False)
        self.v_proj = nn.Linear(self.dim, self.hidden_dim, bias=False)
        self.g_proj = nn.Linear(self.dim, self.hidden_dim, bias=False)
        self.out_proj = nn.Linear(self.hidden_dim, self.dim, bias=False)
        self.rope = JunkieV2RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, Optional[dict[str, Any]]]:
        B, T, _ = x.shape
        H, HD = self.heads, self.head_dim
        initial_state = cache.get("state") if isinstance(cache, dict) else None
        offset = int(cache.get("offset", 0)) if isinstance(cache, dict) else 0

        q = self.q_proj(x).view(B, T, H, HD)
        k = self.k_proj(x).view(B, T, H, HD)
        v = self.v_proj(x).view(B, T, H, HD)
        g = F.logsigmoid(self.g_proj(x).view(B, T, H, HD))

        qk = F.normalize(F.elu(torch.stack((q, k), dim=2)) + 1.0, p=2.0, dim=-1, eps=1e-6)
        cos, sin = self.rope(T, x.device, offset=offset)
        cos_b = cos.to(dtype=qk.dtype, device=qk.device).view(1, T, 1, 1, HD)
        sin_b = sin.to(dtype=qk.dtype, device=qk.device).view(1, T, 1, 1, HD)
        qk1, qk2 = qk.chunk(2, dim=-1)
        qk = (qk * cos_b + torch.cat((-qk2, qk1), dim=-1) * sin_b).to(dtype=v.dtype)

        if self.use_delta_rule:
            out, final_state = _chunk_gated_deltanet_reference(qk[:, :, 0], qk[:, :, 1], v, g, initial_state=initial_state)
        else:
            out, final_state = _chunk_gla_reference(qk[:, :, 0], qk[:, :, 1], v, g, initial_state=initial_state)
        out = out.reshape(B, T, self.hidden_dim).to(dtype=x.dtype)
        new_cache = {"state": final_state, "offset": offset + T} if cache is not None else None
        return self.out_proj(out), new_cache


class JunkieV2AttentionWrapper(nn.Module):
    """Wrapper matching ``.attn.gla`` hierarchy with optional Flash SDPA / blend."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        max_seq_len: int = 8192,
        use_delta_rule: bool = False,
        use_sdpa: bool = False,
        sdpa_blend_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_sdpa = bool(use_sdpa)
        self.sdpa_blend_alpha = float(sdpa_blend_alpha) if self.use_sdpa else 0.0
        self.gla = JunkieV2GLA(dim, num_heads, head_dim, max_seq_len=max_seq_len, use_delta_rule=use_delta_rule)

    def _forward_sdpa(self, x: torch.Tensor, cache: Any = None) -> tuple[torch.Tensor, Any]:
        B, T, _ = x.shape
        H, HD = self.gla.heads, self.gla.head_dim
        q = self.gla.q_proj(x).view(B, T, H, HD).transpose(1, 2)
        k = self.gla.k_proj(x).view(B, T, H, HD).transpose(1, 2)
        v = self.gla.v_proj(x).view(B, T, H, HD).transpose(1, 2)

        offset = 0
        k_cache = None
        v_cache = None
        if isinstance(cache, dict):
            k_cache = cache.get("k")
            v_cache = cache.get("v")
            offset = int(cache.get("offset", 0))
        elif isinstance(cache, tuple) and len(cache) == 2 and isinstance(cache[0], tuple):
            (k_cache, v_cache), offset = cache

        cos, sin = self.gla.rope(T, x.device, offset=offset)
        cos_b = cos.to(dtype=q.dtype, device=q.device).view(1, 1, T, HD)
        sin_b = sin.to(dtype=q.dtype, device=q.device).view(1, 1, T, HD)
        q1, q2 = q.chunk(2, dim=-1)
        k1, k2 = k.chunk(2, dim=-1)
        q = q * cos_b + torch.cat((-q2, q1), dim=-1) * sin_b
        k = k * cos_b + torch.cat((-k2, k1), dim=-1) * sin_b

        k_all = torch.cat([k_cache, k], dim=2) if k_cache is not None else k
        v_all = torch.cat([v_cache, v], dim=2) if v_cache is not None else v
        is_causal = (T > 1) and (k_cache is None or k_cache.size(2) == 0)
        out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=is_causal)
        out = out.transpose(1, 2).contiguous().reshape(B, T, -1)
        new_cache = ((k_all, v_all), offset + T) if cache is not None else None
        return self.gla.out_proj(out), new_cache

    def forward(self, x: torch.Tensor, cache: Any = None) -> tuple[torch.Tensor, Any]:
        alpha = max(0.0, min(1.0, float(self.sdpa_blend_alpha)))
        if alpha <= 0.0:
            return self.gla(x, cache=cache)
        if alpha >= 1.0:
            return self._forward_sdpa(x, cache=cache)
        gla_c = cache.get("gla") if isinstance(cache, dict) and "gla" in cache else cache
        sdpa_c = cache.get("sdpa") if isinstance(cache, dict) else None
        gla_out, new_gla = self.gla(x, gla_c)
        sdpa_out, new_sdpa = self._forward_sdpa(x, cache=sdpa_c)
        blended = ((1.0 - alpha) * gla_out.float() + alpha * sdpa_out.float()).to(x.dtype)
        return blended, ({"gla": new_gla, "sdpa": new_sdpa} if cache is not None else None)


class _TanhGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x, approximate="tanh")


class JunkieV2SwiGLUFFN(nn.Module):
    """Standalone SwiGLU feed-forward block matching ``SwiGLUFFN``."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=True)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=True)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class JunkieV2MoEFFN(nn.Module):
    """Split-Plasticity Mixture-of-Experts Feed-Forward Network with Shared Expert."""

    def __init__(self, config: JunkieV2Config, loop_step_conditioning: bool = False) -> None:
        super().__init__()
        dim = config.hidden_dim
        hidden_dim = dim * config.expert_hidden_multiplier
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.num_experts = config.num_experts
        self.num_plastic_experts = config.num_plastic_experts
        self.num_logic_experts = self.num_experts - self.num_plastic_experts
        self.top_k = config.top_k_experts
        self.plastic_top_k = max(1, int(getattr(config, "plastic_top_k", 1)))
        self.shared_expert = config.shared_expert
        self.shared_scale = config.shared_expert_scale
        self.factored_plastic_routing = config.factored_plastic_routing
        self.use_swiglu = bool(getattr(config, "use_swiglu", False))

        def _make_exp(hid: int) -> nn.Module:
            if self.use_swiglu:
                return JunkieV2SwiGLUFFN(dim, hid)
            return nn.Sequential(nn.Linear(dim, hid), _TanhGELU(), nn.Linear(hid, dim))

        self.experts = nn.ModuleList([_make_exp(hidden_dim) for _ in range(self.num_experts)])
        if self.shared_expert:
            sh_mult = getattr(config, "shared_hidden_multiplier", None)
            sh_dim = dim * int(sh_mult if sh_mult is not None else config.expert_hidden_multiplier)
            self.shared: Optional[nn.Module] = _make_exp(sh_dim)
        else:
            self.shared = None

        self.router = nn.Linear(dim, self.num_experts)
        if loop_step_conditioning:
            self.loop_router_proj: Optional[nn.Linear] = nn.Linear(2, self.num_experts)
        else:
            self.loop_router_proj = None
        self.register_buffer("expert_bias", torch.zeros(self.num_experts))

    def forward(self, x: torch.Tensor, loop_context: Optional[tuple[float, float]] = None) -> torch.Tensor:
        B, T, D = x.shape
        flat_x = x.reshape(-1, D)
        bias_free = self.router(flat_x)
        if self.loop_router_proj is not None and loop_context is not None:
            ctx_t = torch.tensor(
                [float(loop_context[0]), float(loop_context[1])],
                device=bias_free.device,
                dtype=bias_free.dtype,
            ).view(1, 2)
            bias_free = bias_free + self.loop_router_proj(ctx_t)

        gate_weights = F.softmax(bias_free, dim=-1)
        biased_logits = bias_free + self.expert_bias.to(dtype=bias_free.dtype)

        if self.factored_plastic_routing and self.num_plastic_experts > 0 and self.top_k >= 2:
            k_plastic = min(self.num_plastic_experts, self.plastic_top_k, self.top_k - 1)
            k_logic = min(self.num_logic_experts, self.top_k - k_plastic)
            _, logic_idx = torch.topk(biased_logits[..., : self.num_logic_experts], k_logic, dim=-1)
            _, plastic_idx = torch.topk(biased_logits[..., self.num_logic_experts :], k_plastic, dim=-1)
            top_idx = torch.cat([logic_idx, plastic_idx + self.num_logic_experts], dim=-1)
        else:
            _, top_idx = torch.topk(biased_logits, self.top_k, dim=-1)

        weights = torch.gather(gate_weights, dim=-1, index=top_idx)
        if self.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)

        N_tok = flat_x.size(0)
        expert_ids = top_idx.reshape(-1)
        order = expert_ids.argsort(stable=True)
        token_ids = torch.arange(N_tok, device=x.device).repeat_interleave(self.top_k)[order]
        counts = torch.bincount(expert_ids, minlength=self.num_experts).tolist()
        chunks = flat_x[token_ids].split(counts)
        ys = [self.experts[e](c) for e, c in enumerate(chunks) if c.numel()]
        out = torch.zeros_like(flat_x)
        if ys:
            y = torch.cat(ys) * weights.reshape(-1)[order].unsqueeze(-1).to(flat_x.dtype)
            out.index_add_(0, token_ids, y.to(out.dtype))
        if self.shared is not None:
            out = out + (self.shared_scale * self.shared(flat_x)).to(out.dtype)
        return out.reshape(B, T, D)


class JunkieV2Block(nn.Module):
    """Transformer block supporting either dense MLP (Prelude/Coda) or Split-Plasticity MoE (Loop Core)."""

    def __init__(
        self,
        config: JunkieV2Config,
        use_moe: bool = False,
        *,
        use_delta_rule: bool = False,
        use_sdpa: bool = False,
        sdpa_blend_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_moe = use_moe
        self.norm1 = JunkieV2RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)
        self.attn = JunkieV2AttentionWrapper(
            config.hidden_dim,
            config.num_heads,
            config.head_dim,
            max_seq_len=config.rope_max_seq_len,
            use_delta_rule=use_delta_rule,
            use_sdpa=use_sdpa,
            sdpa_blend_alpha=sdpa_blend_alpha,
        )
        self.norm2 = JunkieV2RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)
        if use_moe:
            self.ffn: nn.Module = JunkieV2MoEFFN(config, loop_step_conditioning=config.loop_step_conditioning)
        else:
            dim = config.hidden_dim
            if bool(getattr(config, "use_swiglu", False)):
                self.ffn = JunkieV2SwiGLUFFN(dim, dim * 4)
            else:
                self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), _TanhGELU(), nn.Linear(dim * 4, dim))

    def forward(
        self,
        x: torch.Tensor,
        cache: Any = None,
        loop_context: Optional[tuple[float, float]] = None,
    ) -> tuple[torch.Tensor, Any]:
        attn_out, new_cache = self.attn(self.norm1(x), cache=cache)
        x = x + attn_out
        if self.use_moe:
            x = x + self.ffn(self.norm2(x), loop_context=loop_context)
        else:
            x = x + self.ffn(self.norm2(x))
        return x, new_cache


class _JunkieV2PointerCopyHead(nn.Module):
    """Self-contained causal Pointer-Generator Copy Head for standalone HF inference."""

    def __init__(self, hidden_dim: int, copy_dim: int = 128) -> None:
        super().__init__()
        self.copy_dim = max(16, int(copy_dim))
        self.scale = 1.0 / math.sqrt(float(self.copy_dim))
        self.q_proj = nn.Linear(hidden_dim, self.copy_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, self.copy_dim, bias=False)
        self.gate_proj = nn.Linear(hidden_dim, 1, bias=True)
        self.surprise_gate_scale = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        logits: torch.Tensor,
        h_norm: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        past_copy_k: Optional[torch.Tensor] = None,
        past_copy_ids: Optional[torch.Tensor] = None,
        jev_surprise: Optional[torch.Tensor | float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_proj = h_norm.to(dtype=self.q_proj.weight.dtype)
        q = self.q_proj(h_proj)
        k = self.k_proj(h_proj)
        if past_copy_k is not None and past_copy_ids is not None and past_copy_k.size(1) > 0:
            past_len = int(past_copy_k.size(1))
            k_all = torch.cat([past_copy_k.to(device=k.device, dtype=k.dtype), k], dim=1)
            ids_all = torch.cat([past_copy_ids.to(device=input_ids.device, dtype=input_ids.dtype), input_ids], dim=1)
        else:
            past_len = 0
            k_all = k
            ids_all = input_ids
        scores = torch.matmul(q.float(), k_all.float().transpose(-1, -2)) * self.scale
        t_len = int(h_norm.size(1))
        s_len = int(k_all.size(1))
        if t_len > 1:
            row_idx = torch.arange(t_len, device=h_norm.device).unsqueeze(1)
            col_idx = torch.arange(s_len, device=h_norm.device).unsqueeze(0)
            scores = scores.masked_fill((col_idx > (past_len + row_idx)).unsqueeze(0), float("-inf"))
        attn_w = F.softmax(scores, dim=-1)
        gate_logit = self.gate_proj(h_proj).float()
        if jev_surprise is not None:
            if isinstance(jev_surprise, torch.Tensor):
                surp_t = jev_surprise.to(device=gate_logit.device, dtype=torch.float32)
                if surp_t.ndim == 1 and int(surp_t.size(0)) == int(gate_logit.size(0)):
                    surp_t = surp_t.unsqueeze(-1).unsqueeze(-1)
                elif surp_t.ndim == 2:
                    surp_t = surp_t.unsqueeze(-1)
            else:
                surp_t = torch.tensor(float(jev_surprise), device=gate_logit.device, dtype=torch.float32)
            gate_logit = gate_logit + self.surprise_gate_scale.float() * surp_t.clamp(0.0, 2.0)
        p_copy = torch.sigmoid(gate_logit)
        p_gen = F.softmax(logits.float(), dim=-1)
        vocab_size = int(logits.size(-1))
        valid_ctx = (ids_all >= 0) & (ids_all < vocab_size)
        safe_ids = ids_all.clamp(0, max(0, vocab_size - 1))
        masked_w = torch.where(valid_ctx.unsqueeze(1), attn_w, torch.zeros_like(attn_w))
        p_ptr = torch.zeros_like(p_gen).scatter_add_(
            dim=-1,
            index=safe_ids.unsqueeze(1).expand(-1, int(logits.size(1)), -1),
            src=masked_w,
        )
        p_mix = (1.0 - p_copy) * p_gen + p_copy * p_ptr
        return torch.log(p_mix.clamp_min(1e-9)).to(dtype=logits.dtype), k_all, ids_all


class JunkieV2Model(nn.Module):
    """Core Sandwich Prelude -> Elastic Damped Loop Core -> Coda backbone."""

    def __init__(self, config: JunkieV2Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_dim)
        use_dr = bool(getattr(config, "use_delta_rule", False))
        coda_sdpa = bool(getattr(config, "coda_use_sdpa", False))
        coda_alpha = float(getattr(config, "coda_sdpa_alpha", 0.0)) if coda_sdpa else 0.0
        self.prelude = nn.ModuleList(
            [JunkieV2Block(config, use_moe=False, use_delta_rule=use_dr) for _ in range(config.num_prelude_layers)]
        )
        self.loop_core = nn.ModuleList(
            [JunkieV2Block(config, use_moe=True, use_delta_rule=use_dr) for _ in range(config.num_loop_layers)]
        )
        self.loop_step_norms = nn.ModuleList(
            [JunkieV2StepConditionedRMSNorm(config.hidden_dim, eps=config.rms_norm_eps) for _ in range(config.num_loop_layers)]
        )
        self.coda = nn.ModuleList(
            [
                JunkieV2Block(
                    config,
                    use_moe=False,
                    use_delta_rule=bool(use_dr and not (coda_sdpa and coda_alpha >= 1.0)),
                    use_sdpa=coda_sdpa,
                    sdpa_blend_alpha=coda_alpha,
                )
                for _ in range(config.num_coda_layers)
            ]
        )
        self.recurrent_gate = nn.Parameter(torch.zeros(1))
        self.input_inject_scale = nn.Parameter(torch.tensor(0.25))
        self.final_norm = JunkieV2RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)
        self.pointer_copy_head: Optional[_JunkieV2PointerCopyHead] = (
            _JunkieV2PointerCopyHead(config.hidden_dim, copy_dim=int(getattr(config, "pointer_copy_dim", 128)))
            if bool(getattr(config, "use_pointer_copy", False))
            else None
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[dict[str, Any]] = None,
        use_cache: Optional[bool] = None,
        num_loops: Optional[int] = None,
    ) -> tuple[torch.Tensor, Optional[dict[str, Any]]]:
        T_loops = max(1, min(int(self.config.max_loops), int(num_loops or self.config.default_loops)))
        caching = bool(use_cache if use_cache is not None else self.config.use_cache)
        if past_key_values is not None:
            caching = True
        cache_offset = int(past_key_values.get("offset", 0)) if (caching and isinstance(past_key_values, dict)) else 0
        T_seq = input_ids.shape[1]

        x = self.embed_tokens(input_ids)
        cached_prelude = past_key_values.get("prelude") if isinstance(past_key_values, dict) else None
        new_prelude_states: list[Optional[torch.Tensor]] = []
        for idx, blk in enumerate(self.prelude):
            init_st = cached_prelude[idx] if (cached_prelude is not None and idx < len(cached_prelude)) else None
            blk_cache = {"state": init_st, "offset": cache_offset} if caching else None
            x, nc = blk(x, cache=blk_cache)
            if caching:
                new_prelude_states.append(nc.get("state") if isinstance(nc, dict) else None)

        h_prelude = x
        cached_loop_all = past_key_values.get("loop_core") if isinstance(past_key_values, dict) else None
        new_loop_cache: list[list[Optional[torch.Tensor]]] = []
        h = h_prelude
        prev_delta = 1.0
        alpha = float(self.config.damping_alpha)

        for t_idx in range(1, T_loops + 1):
            h_prev = h
            t_norm = float(t_idx) / max(1.0, float(T_loops))
            inv_T = 1.0 / max(1.0, float(T_loops))
            if caching:
                if cached_loop_all is not None and (t_idx - 1) < len(cached_loop_all):
                    step_states: list[Optional[torch.Tensor]] = list(cached_loop_all[t_idx - 1])
                else:
                    step_states = [None] * len(self.loop_core)
            else:
                step_states = []

            h_in_step = h_prev
            if t_idx > 1:
                inj = torch.tanh(self.input_inject_scale).to(h_in_step.dtype)
                h_in_step = h_in_step + inj * h_prelude

            loop_ctx = (t_norm, min(2.0, max(0.0, float(prev_delta))))
            h_blk_curr = h_in_step
            for idx, (blk, step_norm) in enumerate(zip(self.loop_core, self.loop_step_norms)):
                h_normed = step_norm(h_blk_curr, t_norm=t_norm, inv_T=inv_T)
                blk_cache = {"state": step_states[idx], "offset": cache_offset} if caching else None
                h_blk_curr, nc = blk(h_normed, cache=blk_cache, loop_context=loop_ctx)
                if caching and isinstance(nc, dict):
                    step_states[idx] = nc.get("state")

            damped = alpha * h_blk_curr + (1.0 - alpha) * h_prev
            if t_idx == 1:
                h = damped
            else:
                gate = torch.sigmoid(self.recurrent_gate).to(h_blk_curr.dtype)
                h = h_prev + gate * (damped - h_prev)

            if caching:
                new_loop_cache.append(step_states)

            hp_f = h_prev.detach().float()
            hc_f = h.detach().float()
            reduce_dims = tuple(range(1, hc_f.ndim))
            diff_norm = torch.linalg.vector_norm(hc_f - hp_f, dim=reduce_dims)
            curr_norm = torch.linalg.vector_norm(hc_f, dim=reduce_dims).clamp_min(1e-6)
            prev_delta = float((diff_norm / curr_norm).mean().item())

        cached_coda = past_key_values.get("coda") if isinstance(past_key_values, dict) else None
        new_coda_states: list[Any] = []
        h_out = h
        for idx, blk in enumerate(self.coda):
            init_st = cached_coda[idx] if (cached_coda is not None and idx < len(cached_coda)) else None
            if not caching:
                blk_cache = None
            elif (
                isinstance(init_st, tuple)
                or (isinstance(init_st, dict) and ("gla" in init_st or "sdpa" in init_st))
            ):
                blk_cache = init_st
            else:
                blk_cache = {"state": init_st, "offset": cache_offset}
            h_out, nc = blk(h_out, cache=blk_cache)
            if caching:
                if isinstance(nc, dict) and "state" in nc:
                    new_coda_states.append(nc.get("state"))
                else:
                    new_coda_states.append(nc)

        h_out = self.final_norm(h_out)
        out_cache = (
            {
                "offset": cache_offset + T_seq,
                "prelude": new_prelude_states,
                "loop_core": new_loop_cache,
                "coda": new_coda_states,
            }
            if caching
            else None
        )
        return h_out, out_cache


class JunkieV2PreTrainedModel(PreTrainedModel):
    """Base PreTrainedModel handling weight initialization for Junkie v2."""

    config_class = JunkieV2Config
    base_model_prefix = "model"
    _no_split_modules = ["JunkieV2Block"]

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)


class JunkieV2ForCausalLM(JunkieV2PreTrainedModel, GenerationMixin):
    """Hugging Face CausalLM wrapper for Junkie v2 by Lucid Machines."""

    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: JunkieV2Config) -> None:
        super().__init__(config)
        self.model = JunkieV2Model(config)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        self.post_init()

    def _supports_default_dynamic_cache(self) -> bool:
        return False

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.lm_head = new_embeddings

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Optional[dict[str, Any]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if isinstance(past_key_values, dict) and int(past_key_values.get("offset", 0)) > 0:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "attention_mask": attention_mask,
            "use_cache": bool(use_cache if use_cache is not None else self.config.use_cache),
        }

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[dict[str, Any]] = None,
        use_cache: Optional[bool] = None,
        labels: Optional[torch.LongTensor] = None,
        num_loops: Optional[int] = None,
        return_dict: Optional[bool] = None,
        **kwargs: Any,
    ) -> Union[Tuple[torch.Tensor, ...], CausalLMOutputWithPast]:
        if input_ids is None:
            raise ValueError("input_ids is required")
        use_ret_dict = getattr(self.config, "return_dict", True) if return_dict is None else return_dict
        hidden_states, out_cache = self.model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            num_loops=num_loops,
        )
        logits = self.lm_head(hidden_states)
        if self.model.pointer_copy_head is not None:
            past_ck = past_key_values.get("copy_keys") if isinstance(past_key_values, dict) else None
            past_ci = past_key_values.get("copy_ids") if isinstance(past_key_values, dict) else None
            logits, new_ck, new_ci = self.model.pointer_copy_head(
                logits,
                hidden_states,
                input_ids,
                past_copy_k=past_ck,
                past_copy_ids=past_ci,
            )
            if isinstance(out_cache, dict):
                out_cache["copy_keys"] = new_ck
                out_cache["copy_ids"] = new_ci

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        if not use_ret_dict:
            out = (logits, out_cache)
            return (loss,) + out if loss is not None else out

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=out_cache,
            hidden_states=None,
            attentions=None,
        )
'''


def _save_safetensors_cpu(tensors: dict[str, torch.Tensor], output_path: Path) -> Path:
    """Save deduplicated CPU state dict to safetensors."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _write(target: Path) -> None:
        try:
            from safetensors.torch import save_file

            save_file(tensors, str(target))
        except ImportError:
            from .exporter import _save_safetensors_fallback

            _save_safetensors_fallback(tensors, target)

    if not (os.name == "posix" and str(output_path.resolve()).startswith("/mnt/")):
        _write(output_path)
        return output_path

    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    fd, local_tmp = tempfile.mkstemp(prefix="lucid_st_", suffix=".safetensors", dir="/tmp")
    os.close(fd)
    try:
        _write(Path(local_tmp))
        for attempt in range(3):
            try:
                shutil.copyfile(local_tmp, tmp)
                os.replace(tmp, output_path)
                return output_path
            except OSError:
                if attempt >= 2:
                    raise
                time.sleep(1.0)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    finally:
        if os.path.exists(local_tmp):
            try:
                os.unlink(local_tmp)
            except OSError:
                pass
    return output_path


def _normalize_state_dict_for_hf(
    raw_state: Mapping[str, torch.Tensor],
    target_dtype: Optional[torch.dtype] = None,
    tie_word_embeddings: bool = True,
) -> dict[str, torch.Tensor]:
    """Normalize JunkieV2Transformer weights for standalone HF JunkieV2ForCausalLM."""
    cleaned: dict[str, torch.Tensor] = {}
    nvfp4_groups: dict[str, dict[str, torch.Tensor]] = {}

    for orig_key, val in raw_state.items():
        if not isinstance(val, torch.Tensor):
            continue
        k = orig_key[10:] if orig_key.startswith("_orig_mod.") else orig_key
        if any(k.startswith(p) for p in _SKIP_TOP_PREFIXES):
            continue
        if any(k == s or k.endswith(f".{s}") for s in _SKIP_EXACT_SUFFIXES):
            continue

        # Normalize FP4Linear / FP8Linear `.linear.{weight,bias}` suffix
        if ".linear.weight" in k:
            k = k.replace(".linear.weight", ".weight")
        elif ".linear.bias" in k:
            k = k.replace(".linear.bias", ".bias")

        # Handle packed NVFP4Linear buffers
        if k.endswith(".packed_weight"):
            prefix = k[: -len(".packed_weight")]
            nvfp4_groups.setdefault(prefix, {})["packed_weight"] = val
            continue
        if k.endswith(".scale"):
            prefix = k[: -len(".scale")]
            nvfp4_groups.setdefault(prefix, {})["scale"] = val
            continue

        cleaned[k] = val

    for prefix, grp in nvfp4_groups.items():
        if "packed_weight" in grp and "scale" in grp:
            dt = target_dtype if target_dtype is not None else grp["scale"].dtype
            cleaned[f"{prefix}.weight"] = _nvfp4_dequantize_cpu(grp["packed_weight"], grp["scale"], dtype=dt)

    hf_state: dict[str, torch.Tensor] = {}
    for k, val in cleaned.items():
        t = val.detach().to(device="cpu").contiguous()
        if target_dtype is not None and t.is_floating_point():
            t = t.to(dtype=target_dtype)

        if k == "token_embed.weight":
            hf_key = "model.embed_tokens.weight"
        elif k == "final_head.weight":
            if tie_word_embeddings:
                continue
            hf_key = "lm_head.weight"
        else:
            hf_key = f"model.{k}"
        hf_state[hf_key] = t.clone()

    if tie_word_embeddings and "model.embed_tokens.weight" not in hf_state and "final_head.weight" in cleaned:
        t = cleaned["final_head.weight"].detach().to(device="cpu").contiguous()
        if target_dtype is not None and t.is_floating_point():
            t = t.to(dtype=target_dtype)
        hf_state["model.embed_tokens.weight"] = t

    return hf_state


def _infer_config_from_state_dict(
    raw_state: Mapping[str, torch.Tensor],
    raw_cfg: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build complete JunkieV2Config dict from explicit config + tensor shape verification."""
    cfg = dict(raw_cfg or {})
    tok_w = raw_state.get("token_embed.weight")
    if tok_w is None:
        tok_w = raw_state.get("_orig_mod.token_embed.weight")
    if tok_w is not None:
        cfg["vocab_size"] = int(tok_w.shape[0])
        cfg["hidden_dim"] = int(tok_w.shape[1])

    prelude_ids = {int(k.split(".")[1]) for k in raw_state if k.startswith("prelude.") and k.split(".")[1].isdigit()}
    loop_ids = {int(k.split(".")[1]) for k in raw_state if k.startswith("loop_core.") and k.split(".")[1].isdigit()}
    coda_ids = {int(k.split(".")[1]) for k in raw_state if k.startswith("coda.") and k.split(".")[1].isdigit()}
    if prelude_ids:
        cfg["num_prelude_layers"] = max(prelude_ids) + 1
    if loop_ids:
        cfg["num_loop_layers"] = max(loop_ids) + 1
    if coda_ids:
        cfg["num_coda_layers"] = max(coda_ids) + 1

    expert_ids = {
        int(k.split(".")[4])
        for k in raw_state
        if k.startswith("loop_core.0.ffn.experts.") and len(k.split(".")) > 4 and k.split(".")[4].isdigit()
    }
    if expert_ids:
        cfg["num_experts"] = max(expert_ids) + 1

    hidden_dim = int(cfg.get("hidden_dim", 1024))
    num_heads = int(cfg.get("num_heads", max(1, hidden_dim // 128 if hidden_dim % 128 == 0 else hidden_dim // 64)))
    head_dim = int(cfg.get("head_dim", hidden_dim // max(1, num_heads)))
    cfg["num_heads"] = num_heads
    cfg["head_dim"] = head_dim
    has_swiglu = any(".ffn." in k and ".gate_proj." in k for k in raw_state)
    if has_swiglu:
        cfg["use_swiglu"] = True
    exp_w = None
    for cand_k in (
        "loop_core.0.ffn.experts.0.gate_proj.weight",
        "loop_core.0.ffn.experts.0.gate_proj.linear.weight",
        "loop_core.0.ffn.experts.0.0.weight",
        "loop_core.0.ffn.experts.0.0.linear.weight",
    ):
        cand_v = raw_state.get(cand_k)
        if cand_v is not None:
            exp_w = cand_v
            break
    if isinstance(exp_w, torch.Tensor) and exp_w.ndim == 2 and hidden_dim > 0 and "expert_hidden_multiplier" not in cfg:
        cfg["expert_hidden_multiplier"] = max(1, int(exp_w.shape[0]) // hidden_dim)
    sh_w = None
    for cand_k in (
        "loop_core.0.ffn.shared.gate_proj.weight",
        "loop_core.0.ffn.shared.gate_proj.linear.weight",
        "loop_core.0.ffn.shared.0.weight",
        "loop_core.0.ffn.shared.0.linear.weight",
    ):
        cand_v = raw_state.get(cand_k)
        if cand_v is not None:
            sh_w = cand_v
            break
    if isinstance(sh_w, torch.Tensor) and sh_w.ndim == 2 and hidden_dim > 0 and "shared_hidden_multiplier" not in cfg:
        sh_mult = max(1, int(sh_w.shape[0]) // hidden_dim)
        if sh_mult != int(cfg.get("expert_hidden_multiplier", 4)):
            cfg["shared_hidden_multiplier"] = sh_mult
    cfg.setdefault("num_plastic_experts", min(2, max(0, int(cfg.get("num_experts", 8)) - 1)))
    cfg.setdefault("top_k_experts", 2)
    cfg.setdefault("plastic_top_k", 1)
    cfg.setdefault("use_swiglu", has_swiglu)
    cfg.setdefault("use_delta_rule", False)
    cfg.setdefault("coda_use_sdpa", False)
    cfg.setdefault("coda_sdpa_alpha", 0.0)
    cfg.setdefault("per_token_halting", False)
    cfg.setdefault("shared_expert", any("loop_core.0.ffn.shared." in k for k in raw_state))
    cfg.setdefault("shared_expert_scale", 0.5)
    cfg.setdefault("expert_hidden_multiplier", 4)
    cfg.setdefault("factored_plastic_routing", True)
    cfg.setdefault("loop_step_conditioning", any("loop_router_proj." in k for k in raw_state))
    cfg.setdefault("default_loops", 4)
    cfg.setdefault("min_loops", 1)
    cfg.setdefault("max_loops", 12)
    cfg.setdefault("damping_alpha", 0.5)
    cfg.setdefault("delta_threshold", 0.05)
    cfg.setdefault("surprise_threshold", 0.15)
    cfg.setdefault("rope_max_seq_len", 8192)
    cfg.setdefault("rms_norm_eps", 1e-6)
    has_ptr = any(
        k.startswith("pointer_copy_head.") or k.startswith("_orig_mod.pointer_copy_head.") for k in raw_state
    )
    if has_ptr:
        cfg["use_pointer_copy"] = True
        ptr_q = raw_state.get("pointer_copy_head.q_proj.weight")
        if ptr_q is None:
            ptr_q = raw_state.get("_orig_mod.pointer_copy_head.q_proj.weight")
        if isinstance(ptr_q, torch.Tensor) and ptr_q.ndim == 2:
            cfg["pointer_copy_dim"] = int(ptr_q.shape[0])
    else:
        cfg["use_pointer_copy"] = False
    cfg.setdefault("pointer_copy_dim", 128)
    cfg.setdefault("use_cache", True)
    cfg.setdefault("tie_word_embeddings", True)
    return cfg


def _extract_special_tokens_from_tokenizer_json(tokenizer_path: Path) -> dict[str, Any]:
    """Detect pad/unk/bos/eos special tokens cleanly from HF tokenizer.json."""
    tokens = {
        "pad_token": "[PAD]",
        "unk_token": "[UNK]",
        "bos_token": "[CLS]",
        "eos_token": "[SEP]",
        "pad_token_id": 0,
        "unk_token_id": 1,
        "bos_token_id": 2,
        "eos_token_id": 3,
    }
    try:
        data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        added = {item.get("content"): int(item.get("id")) for item in data.get("added_tokens", []) if "content" in item}
        for key, candidates in (
            ("pad", ("[PAD]", "<pad>", "<|pad|>")),
            ("unk", ("[UNK]", "<unk>")),
            ("bos", ("<s>", "<|begin_of_text|>", "[CLS]")),
            ("eos", ("</s>", "<|end_of_text|>", "[SEP]")),
        ):
            for cand in candidates:
                if cand in added:
                    tokens[f"{key}_token"] = cand
                    tokens[f"{key}_token_id"] = added[cand]
                    break
    except Exception:
        pass
    return tokens


def _build_model_card(
    model_name: str,
    hf_config: Mapping[str, Any],
    benchmarks_paths: list[Path],
) -> str:
    """Render a Hugging Face README.md model card with YAML model-index metadata."""
    benchmark_rows: list[tuple[str, str, float]] = []
    for bp in benchmarks_paths:
        if not bp.is_file():
            continue
        raw = json.loads(bp.read_text(encoding="utf-8"))
        modes = raw.get("modes") or {}
        best_mode = None
        best_macro = -1.0
        for mname, mdata in modes.items():
            mc = float(mdata.get("macro_acc", 0.0))
            if mc > best_macro:
                best_macro = mc
                best_mode = (mname, mdata)
        if best_mode is not None:
            mname, mdata = best_mode
            by_task = mdata.get("by_task") or {}
            for tname, tinfo in by_task.items():
                acc = round(float(tinfo.get("acc", 0.0)) * 100.0, 2)
                benchmark_rows.append((f"{bp.stem} ({mname})", tname, acc))

    metrics_yaml = ""
    if benchmark_rows:
        lines = [
            "model-index:",
            f"- name: {model_name}",
            "  results:",
            "  - task:",
            "      type: text-generation",
            "    dataset:",
            "      name: Zero-Shot Benchmarks (n=150 dev subset)",
            "      type: lm_eval_subset",
            "    metrics:",
        ]
        for stage, tname, acc in benchmark_rows[:16]:
            lines.extend([
                f"    - name: {tname} [{stage}]",
                f"      type: {tname}",
                f"      value: {acc}",
            ])
        metrics_yaml = "\n".join(lines) + "\n"

    table_md = ""
    if benchmark_rows:
        rows_md = "\n".join(f"| {s} | `{t}` | **{a:.2f}%** |" for s, t, a in benchmark_rows)
        table_md = (
            "\n## Recorded Evaluation Runs\n\n"
            "| Stage / Mode | Task | Zero-Shot Acc |\n"
            "|---|---|---:|\n"
            f"{rows_md}\n"
        )

    return f"""---
license: apache-2.0
library_name: transformers
tags:
- lucid-machines
- junkie-v2
- gated-linear-attention
- moe
- looped-transformer
- custom_code
pipeline_tag: text-generation
{metrics_yaml}---

# {model_name} (by Lucid Machines)

**Junkie v2** is a Sandwich Elastic Looped Gated Linear Attention + Split-Plasticity MoE Transformer architecture developed by **Lucid Machines**.

## Architecture Summary
- **Backbone:** Prelude ({hf_config['num_prelude_layers']} layers) -> Damped Elastic Loop Core ({hf_config['num_loop_layers']} layers x {hf_config['default_loops']} default loops) -> Coda ({hf_config['num_coda_layers']} layers)
- **Sequence Mixing:** Vectorised Gated Linear Attention (GLA) with RoPE (O(T) streaming recurrence)
- **Feed-Forward:** Split-Plasticity Top-{hf_config['top_k_experts']} MoE ({hf_config['num_experts']} routed experts + shared expert)
- **Copy Mechanism:** {"Causal Pointer-Generator Copy Head (`copy_dim=" + str(hf_config.get("pointer_copy_dim", 128)) + "`)" if hf_config.get("use_pointer_copy") else "Standard Tied LM Head"}
- **Hidden Dim:** `{hf_config['hidden_dim']}` (`{hf_config['num_heads']}` heads x `{hf_config['head_dim']}` head_dim)
- **Vocab Size:** `{hf_config['vocab_size']}`
- **Publisher:** Lucid Machines ([lucidmachines.co](https://lucidmachines.co) · `@LucidMachinesAi` on X & YouTube)

## Quickstart (`transformers` `trust_remote_code=True`)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "{model_name}"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, torch_dtype="auto")

inputs = tokenizer("The advantage of gated linear attention is", return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```
{table_md}"""


def export_junkie_v2_to_huggingface(
    model_or_checkpoint: Any,
    save_directory: str | Path,
    *,
    tokenizer_path: Optional[str | Path] = None,
    memory_dir: Optional[str | Path] = None,
    dtype: Optional[str | torch.dtype] = "bfloat16",
    benchmarks_paths: Optional[list[str | Path]] = None,
    model_name: str = "LucidMachines/Junkie-v2-1.5B",
    tie_word_embeddings: bool = True,
) -> Path:
    """Export a JunkieV2Transformer instance or `.pt` checkpoint to standalone HF format."""
    save_dir = Path(save_directory)
    save_dir.mkdir(parents=True, exist_ok=True)

    target_dtype: Optional[torch.dtype] = None
    if isinstance(dtype, torch.dtype):
        target_dtype = dtype
    elif isinstance(dtype, str) and dtype.lower() != "auto":
        dtype_map = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        target_dtype = dtype_map.get(dtype.lower())

    raw_cfg: dict[str, Any] = {}
    if isinstance(model_or_checkpoint, (str, Path)):
        ckpt_path = Path(model_or_checkpoint)
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
        except Exception:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, Mapping):
            raw_state = None
            for state_key in ("model_state_dict", "model_state", "model", "state_dict"):
                cand = ckpt.get(state_key)
                if isinstance(cand, Mapping):
                    raw_state = cand
                    break
            if raw_state is None:
                raw_state = ckpt
            cfg_blob = ckpt.get("config")
            if not isinstance(cfg_blob, Mapping):
                cfg_blob = ckpt.get("model_config")
            if isinstance(cfg_blob, Mapping):
                raw_cfg = dict(cfg_blob)
        else:
            raise ValueError(f"Unsupported checkpoint payload type: {type(ckpt).__name__}")
    else:
        raw_state = model_or_checkpoint.state_dict()
        m_cfg = getattr(model_or_checkpoint, "config", None)
        if m_cfg is not None:
            raw_cfg = dict(getattr(m_cfg, "__dict__", {}))

    cfg_dict = _infer_config_from_state_dict(raw_state, raw_cfg=raw_cfg)
    cfg_dict["tie_word_embeddings"] = bool(tie_word_embeddings)

    special_tok = {
        "pad_token": "[PAD]",
        "unk_token": "[UNK]",
        "bos_token": "[CLS]",
        "eos_token": "[SEP]",
        "pad_token_id": 0,
        "unk_token_id": 1,
        "bos_token_id": 2,
        "eos_token_id": 3,
    }
    tok_src = Path(tokenizer_path) if tokenizer_path is not None else None
    if tok_src is not None and tok_src.is_file():
        special_tok = _extract_special_tokens_from_tokenizer_json(tok_src)
        shutil.copy2(tok_src, save_dir / "tokenizer.json")
        (save_dir / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "tokenizer_class": "PreTrainedTokenizerFast",
                    "model_max_length": cfg_dict["rope_max_seq_len"],
                    "pad_token": special_tok["pad_token"],
                    "unk_token": special_tok["unk_token"],
                    "bos_token": special_tok["bos_token"],
                    "eos_token": special_tok["eos_token"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (save_dir / "special_tokens_map.json").write_text(
            json.dumps(
                {
                    "pad_token": special_tok["pad_token"],
                    "unk_token": special_tok["unk_token"],
                    "bos_token": special_tok["bos_token"],
                    "eos_token": special_tok["eos_token"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    hf_state = _normalize_state_dict_for_hf(
        raw_state,
        target_dtype=target_dtype,
        tie_word_embeddings=bool(tie_word_embeddings),
    )
    inferred_dtype = str(next((t.dtype for t in hf_state.values() if t.is_floating_point()), torch.float32)).split(".")[-1]

    config_json = {
        "architectures": ["JunkieV2ForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_junkie_v2.JunkieV2Config",
            "AutoModelForCausalLM": "modeling_junkie_v2.JunkieV2ForCausalLM",
        },
        "model_type": "junkie_v2",
        "torch_dtype": inferred_dtype,
        "transformers_version": _DEFAULT_HF_TRANSFORMERS_VERSION,
        "pad_token_id": special_tok["pad_token_id"],
        "unk_token_id": special_tok["unk_token_id"],
        "bos_token_id": special_tok["bos_token_id"],
        "eos_token_id": special_tok["eos_token_id"],
        **cfg_dict,
    }
    (save_dir / "config.json").write_text(json.dumps(config_json, indent=2), encoding="utf-8")

    gen_config = {
        "_from_model_config": True,
        "bos_token_id": special_tok["bos_token_id"],
        "eos_token_id": special_tok["eos_token_id"],
        "pad_token_id": special_tok["pad_token_id"],
        "do_sample": False,
        "use_cache": True,
        "transformers_version": _DEFAULT_HF_TRANSFORMERS_VERSION,
    }
    (save_dir / "generation_config.json").write_text(json.dumps(gen_config, indent=2), encoding="utf-8")
    (save_dir / "configuration_junkie_v2.py").write_text(_CONFIGURATION_JUNKIE_V2_CODE, encoding="utf-8")
    (save_dir / "modeling_junkie_v2.py").write_text(_MODELING_JUNKIE_V2_CODE, encoding="utf-8")

    _save_safetensors_cpu(hf_state, save_dir / "model.safetensors")

    if memory_dir is not None and Path(memory_dir).is_dir():
        dst_mem = save_dir / "memory_pack"
        if dst_mem.exists():
            shutil.rmtree(dst_mem)
        shutil.copytree(memory_dir, dst_mem)

    bp_list = [Path(p) for p in (benchmarks_paths or [])]
    (save_dir / "README.md").write_text(_build_model_card(model_name, config_json, bp_list), encoding="utf-8")

    try:
        from .vllm_bridge import build_vllm_serving_config

        vllm_cfg = build_vllm_serving_config(
            model_name,
            save_dir,
            architecture="JunkieV2ForCausalLM",
            max_model_len=int(config_json["rope_max_seq_len"]),
            trust_remote_code=True,
        )
        (save_dir / "vllm_serving.json").write_text(json.dumps(vllm_cfg, indent=2), encoding="utf-8")
    except Exception:
        pass
    return save_dir

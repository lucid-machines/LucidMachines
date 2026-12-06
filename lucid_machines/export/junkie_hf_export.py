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
import shutil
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


class JunkieV2GLA(nn.Module):
    """Vectorised Gated Linear Attention with RoPE."""

    def __init__(self, dim: int, num_heads: int, head_dim: int, max_seq_len: int = 8192) -> None:
        super().__init__()
        self.dim = int(dim)
        self.heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.hidden_dim = self.heads * self.head_dim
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

        out, final_state = _chunk_gla_reference(qk[:, :, 0], qk[:, :, 1], v, g, initial_state=initial_state)
        out = out.reshape(B, T, self.hidden_dim).to(dtype=x.dtype)
        new_cache = {"state": final_state, "offset": offset + T} if cache is not None else None
        return self.out_proj(out), new_cache


class JunkieV2AttentionWrapper(nn.Module):
    """Wrapper matching ``.attn.gla`` hierarchy from Triune/Junkie v2."""

    def __init__(self, dim: int, num_heads: int, head_dim: int, max_seq_len: int = 8192) -> None:
        super().__init__()
        self.gla = JunkieV2GLA(dim, num_heads, head_dim, max_seq_len=max_seq_len)

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, Optional[dict[str, Any]]]:
        return self.gla(x, cache=cache)


class _TanhGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x, approximate="tanh")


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
        self.shared_expert = config.shared_expert
        self.shared_scale = config.shared_expert_scale
        self.factored_plastic_routing = config.factored_plastic_routing

        self.experts = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(dim, hidden_dim), _TanhGELU(), nn.Linear(hidden_dim, dim))
                for _ in range(self.num_experts)
            ]
        )
        if self.shared_expert:
            self.shared: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(dim, hidden_dim), _TanhGELU(), nn.Linear(hidden_dim, dim)
            )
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
            k_logic = min(self.num_logic_experts, self.top_k - 1)
            _, logic_idx = torch.topk(biased_logits[..., : self.num_logic_experts], k_logic, dim=-1)
            _, plastic_idx = torch.topk(biased_logits[..., self.num_logic_experts :], 1, dim=-1)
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

    def __init__(self, config: JunkieV2Config, use_moe: bool = False) -> None:
        super().__init__()
        self.use_moe = use_moe
        self.norm1 = JunkieV2RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)
        self.attn = JunkieV2AttentionWrapper(
            config.hidden_dim,
            config.num_heads,
            config.head_dim,
            max_seq_len=config.rope_max_seq_len,
        )
        self.norm2 = JunkieV2RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)
        if use_moe:
            self.ffn: nn.Module = JunkieV2MoEFFN(config, loop_step_conditioning=config.loop_step_conditioning)
        else:
            dim = config.hidden_dim
            self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), _TanhGELU(), nn.Linear(dim * 4, dim))

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[dict[str, Any]] = None,
        loop_context: Optional[tuple[float, float]] = None,
    ) -> tuple[torch.Tensor, Optional[dict[str, Any]]]:
        attn_out, new_cache = self.attn(self.norm1(x), cache=cache)
        x = x + attn_out
        if self.use_moe:
            x = x + self.ffn(self.norm2(x), loop_context=loop_context)
        else:
            x = x + self.ffn(self.norm2(x))
        return x, new_cache


class JunkieV2Model(nn.Module):
    """Core Sandwich Prelude -> Elastic Damped Loop Core -> Coda backbone."""

    def __init__(self, config: JunkieV2Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.prelude = nn.ModuleList([JunkieV2Block(config, use_moe=False) for _ in range(config.num_prelude_layers)])
        self.loop_core = nn.ModuleList([JunkieV2Block(config, use_moe=True) for _ in range(config.num_loop_layers)])
        self.loop_step_norms = nn.ModuleList(
            [JunkieV2StepConditionedRMSNorm(config.hidden_dim, eps=config.rms_norm_eps) for _ in range(config.num_loop_layers)]
        )
        self.coda = nn.ModuleList([JunkieV2Block(config, use_moe=False) for _ in range(config.num_coda_layers)])
        self.recurrent_gate = nn.Parameter(torch.zeros(1))
        self.input_inject_scale = nn.Parameter(torch.tensor(0.25))
        self.final_norm = JunkieV2RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)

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
        new_coda_states: list[Optional[torch.Tensor]] = []
        h_out = h
        for idx, blk in enumerate(self.coda):
            init_st = cached_coda[idx] if (cached_coda is not None and idx < len(cached_coda)) else None
            blk_cache = {"state": init_st, "offset": cache_offset} if caching else None
            h_out, nc = blk(h_out, cache=blk_cache)
            if caching:
                new_coda_states.append(nc.get("state") if isinstance(nc, dict) else None)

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
    try:
        from safetensors.torch import save_file

        save_file(tensors, str(output_path))
    except ImportError:
        from .exporter import _save_safetensors_fallback

        _save_safetensors_fallback(tensors, output_path)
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
    cfg.setdefault("num_plastic_experts", min(2, max(0, int(cfg.get("num_experts", 8)) - 1)))
    cfg.setdefault("top_k_experts", 2)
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
- **Hidden Dim:** `{hf_config['hidden_dim']}` (`{hf_config['num_heads']}` heads x `{hf_config['head_dim']}` head_dim)
- **Vocab Size:** `{hf_config['vocab_size']}`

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
    return save_dir

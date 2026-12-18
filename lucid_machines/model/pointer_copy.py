"""Pointer-Generator Copy Head over Coda SDPA representations.

Enables zero-shot copying of entities, numbers, identifiers, and retrieved
open-book memory tokens directly from the context sequence into the output
distribution, paired with a chunked log-mixture cross-entropy loss that avoids
materializing full ``[B, T, V]`` logit tensors during training.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt


def _chunk_nll_no_bias(
    h_chunk: torch.Tensor,
    weight: torch.Tensor,
    targets_chunk: torch.Tensor,
) -> torch.Tensor:
    logits_c = F.linear(h_chunk, weight).float()
    return F.cross_entropy(logits_c, targets_chunk, reduction="none")


def _chunk_nll_with_bias(
    h_chunk: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    targets_chunk: torch.Tensor,
) -> torch.Tensor:
    logits_c = F.linear(h_chunk, weight, bias).float()
    return F.cross_entropy(logits_c, targets_chunk, reduction="none")


class PointerCopyHead(nn.Module):
    """Lightweight causal pointer-generator copy head for Junkie v2/v5."""

    def __init__(self, hidden_dim: int, copy_dim: int = 128) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.copy_dim = max(16, int(copy_dim))
        self.scale = 1.0 / math.sqrt(float(self.copy_dim))

        self.q_proj = nn.Linear(self.hidden_dim, self.copy_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_dim, self.copy_dim, bias=False)
        self.gate_proj = nn.Linear(self.hidden_dim, 1, bias=True)
        self.surprise_gate_scale = nn.Parameter(torch.zeros(()))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize pointer projections and conservative near-closed copy gate."""
        nn.init.normal_(self.q_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.k_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -1.5)
        nn.init.zeros_(self.surprise_gate_scale)

    def compute_copy_weights(
        self,
        h_norm: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        past_copy_k: Optional[torch.Tensor] = None,
        past_copy_ids: Optional[torch.Tensor] = None,
        jev_surprise: Optional[torch.Tensor | float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute causal pointer attention weights and per-token copy gate logits."""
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
            causal_mask = col_idx > (past_len + row_idx)
            scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))

        attn_w = F.softmax(scores, dim=-1)
        gate_logit = self.gate_proj(h_proj).float().squeeze(-1)
        if jev_surprise is not None:
            if isinstance(jev_surprise, torch.Tensor):
                surp_t = jev_surprise.to(device=gate_logit.device, dtype=torch.float32)
                if surp_t.ndim == 1 and int(surp_t.size(0)) == int(gate_logit.size(0)):
                    surp_t = surp_t.unsqueeze(-1)
            else:
                surp_t = torch.tensor(float(jev_surprise), device=gate_logit.device, dtype=torch.float32)
            gate_logit = gate_logit + self.surprise_gate_scale.float() * surp_t.clamp(0.0, 2.0)
        return attn_w, gate_logit, ids_all, k_all

    def fuse_logits(
        self,
        logits: torch.Tensor,
        h_norm: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        past_copy_k: Optional[torch.Tensor] = None,
        past_copy_ids: Optional[torch.Tensor] = None,
        jev_surprise: Optional[torch.Tensor | float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float | torch.Tensor]:
        """Blend generative vocabulary probabilities with pointer-copy probabilities."""
        attn_w, gate_logit, ids_all, k_all = self.compute_copy_weights(
            h_norm,
            input_ids,
            past_copy_k=past_copy_k,
            past_copy_ids=past_copy_ids,
            jev_surprise=jev_surprise,
        )
        p_copy = torch.sigmoid(gate_logit).unsqueeze(-1)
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
        out_logits = torch.log(p_mix.clamp_min(1e-9)).to(dtype=logits.dtype)
        copy_prob_mean: float | torch.Tensor = (
            p_copy.detach().mean() if not torch.is_grad_enabled() else 0.0
        )
        return out_logits, k_all, ids_all, copy_prob_mean

    def compute_chunked_loss(
        self,
        h_norm: torch.Tensor,
        lm_head: nn.Linear,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        chunk_size: int = 256,
        ignore_index: int = -100,
        jev_surprise: Optional[torch.Tensor | float] = None,
        copy_supervision_weight: float = 0.0,
        copy_gate_target_weight: float = 0.0,
    ) -> torch.Tensor:
        """Compute exact log-mixture cross-entropy without full [B, T, V] logits materialization."""
        attn_w, gate_logit, ids_all, _ = self.compute_copy_weights(
            h_norm,
            input_ids,
            jev_surprise=jev_surprise,
        )
        b_idx, t_idx = (targets != int(ignore_index)).nonzero(as_tuple=True)
        if int(b_idx.numel()) == 0:
            return (h_norm.sum() * 0.0).float()

        h_act = h_norm[b_idx, t_idx]
        y_act = targets[b_idx, t_idx]
        gate_act = gate_logit[b_idx, t_idx]
        attn_act = attn_w[b_idx, t_idx]
        ctx_ids_act = ids_all[b_idx]

        p_ptr_act = (attn_act * (ctx_ids_act == y_act.unsqueeze(-1)).to(attn_act.dtype)).sum(dim=-1)

        weight = lm_head.weight
        bias = getattr(lm_head, "bias", None)
        eff_chunk = max(32, int(chunk_size))
        n_act = int(h_act.size(0))
        use_ckpt = bool(torch.is_grad_enabled() and h_act.requires_grad)

        nll_chunks: list[torch.Tensor] = []
        for s0 in range(0, n_act, eff_chunk):
            s1 = min(n_act, s0 + eff_chunk)
            h_c = h_act[s0:s1]
            y_c = y_act[s0:s1]
            if use_ckpt:
                if bias is not None:
                    nll_c = _ckpt(_chunk_nll_with_bias, h_c, weight, bias, y_c, use_reentrant=False)
                else:
                    nll_c = _ckpt(_chunk_nll_no_bias, h_c, weight, y_c, use_reentrant=False)
            else:
                if bias is not None:
                    nll_c = _chunk_nll_with_bias(h_c, weight, bias, y_c)
                else:
                    nll_c = _chunk_nll_no_bias(h_c, weight, y_c)
            nll_chunks.append(nll_c)
        nll_gen_act = torch.cat(nll_chunks, dim=0)

        log_one_minus_p = F.logsigmoid(-gate_act)
        log_p = F.logsigmoid(gate_act)
        term_gen = log_one_minus_p - nll_gen_act
        has_copy = p_ptr_act > 0.0
        term_ptr = log_p + torch.log(p_ptr_act.clamp_min(1e-12))
        log_p_mix = torch.where(has_copy, torch.logaddexp(term_gen, term_ptr), term_gen)
        loss = -log_p_mix.mean()
        w_sup = float(copy_supervision_weight)
        w_gate = float(copy_gate_target_weight)
        if w_sup > 0.0 or w_gate > 0.0:
            causal_prefix = torch.arange(ids_all.size(1), device=input_ids.device).unsqueeze(0) <= t_idx.unsqueeze(1)
            causal_match = (ctx_ids_act == y_act.unsqueeze(-1)) & causal_prefix
            can_copy = causal_match.any(dim=-1)
            if w_sup > 0.0:
                can_copy_f = can_copy.to(dtype=torch.float32)
                attn_nll = (-torch.log(p_ptr_act.clamp_min(1e-7)) * can_copy_f).sum() / can_copy_f.sum().clamp_min(1.0)
                loss = loss + w_sup * attn_nll
            if w_gate > 0.0:
                prev_tok_act = input_ids[b_idx, t_idx]
                prev_ctx = torch.cat([torch.full_like(ctx_ids_act[:, :1], -999), ctx_ids_act[:, :-1]], dim=1)
                span_match = causal_match & (prev_ctx == prev_tok_act.unsqueeze(-1))
                is_span_copy = span_match.any(dim=-1)
                gate_mask = (is_span_copy | (~can_copy)).to(dtype=torch.float32)
                gate_bce = F.binary_cross_entropy_with_logits(
                    gate_act,
                    is_span_copy.to(dtype=torch.float32),
                    reduction="none",
                )
                gate_loss = (gate_bce * gate_mask).sum() / gate_mask.sum().clamp_min(1.0)
                loss = loss + w_gate * gate_loss
        return loss


__all__ = ["PointerCopyHead"]

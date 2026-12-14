"""Multi-Token Prediction (MTP) auxiliary head with chunked cross-entropy.

Predicts future tokens t+2..t+K from Coda hidden states using lightweight residual
projections sharing the tied LM head — zero inference overhead and zero [B, S, V]
FP32 logit materialization during training.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from lucid_machines.kernels.fast_cross_entropy import chunked_cross_entropy_from_hidden
from lucid_machines.model.norms import RMSNorm


class MultiTokenPredictionHead(nn.Module):
    """Lightweight K-horizon (t+2..t+K) chunked Multi-Token Prediction head."""

    def __init__(self, hidden_dim: int, num_horizons: int = 4, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_horizons = max(2, int(num_horizons))
        n_extra = self.num_horizons - 1  # horizons k = 2 .. K
        self.norms = nn.ModuleList([RMSNorm(self.hidden_dim, eps=eps) for _ in range(n_extra)])
        self.projs = nn.ModuleList([nn.Linear(self.hidden_dim, self.hidden_dim, bias=False) for _ in range(n_extra)])
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Zero-initialize residual projections so step-0 starts cleanly at main LM geometry."""
        with torch.no_grad():
            for proj in self.projs:
                proj.weight.zero_()

    def compute_loss(
        self,
        coda_hidden: torch.Tensor,
        lm_head: nn.Linear,
        targets: torch.Tensor,
        final_norm: nn.Module,
        *,
        chunk_size: int = 1024,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        """Compute decaying-weight chunked cross-entropy across future horizons k = 2..K."""
        seq_len = int(targets.size(1))
        total_loss = torch.zeros((), device=coda_hidden.device, dtype=torch.float32)
        weight_sum = 0.0
        for idx, (norm_k, proj_k) in enumerate(zip(self.norms, self.projs)):
            offset = idx + 1  # offset=1 predicts t+2 from hidden at t
            if seq_len <= offset:
                break
            tgt_k = targets[:, offset:].clone()
            # Mask out positions whose immediate precursor was masked (e.g. assistant/pad boundary)
            tgt_k[targets[:, :-offset] == int(ignore_index)] = int(ignore_index)
            if not bool((tgt_k != int(ignore_index)).any().item()):
                continue
            h_base = coda_hidden[:, :-offset, :]
            h_proj = proj_k(norm_k(h_base).to(dtype=proj_k.weight.dtype)).to(dtype=h_base.dtype)
            h_k = final_norm(h_base + h_proj)
            loss_k = chunked_cross_entropy_from_hidden(
                h_k,
                lm_head,
                tgt_k,
                chunk_size=int(chunk_size),
                ignore_index=int(ignore_index),
                force_chunked=True,
            )
            w_k = 1.0 / float(offset)
            total_loss = total_loss + w_k * loss_k.float()
            weight_sum += w_k
        if weight_sum <= 0.0:
            return (coda_hidden.sum() * 0.0).float()
        return total_loss / weight_sum


__all__ = ["MultiTokenPredictionHead"]

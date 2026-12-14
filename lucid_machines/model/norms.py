"""RMSNorm normalization layer with fast kernel dispatch."""

from __future__ import annotations

import torch
import torch.nn as nn

from lucid_machines.kernels import fast_rmsnorm


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fast_rmsnorm(x, self.weight, self.eps)


class StepConditionedRMSNorm(nn.Module):
    """LoopFormer step-conditioned RMSNorm (identity at initialization)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.base_norm = RMSNorm(dim, eps=eps)
        self.step_mlp = nn.Sequential(
            nn.Linear(2, max(16, min(64, dim // 4))),
            nn.SiLU(),
            nn.Linear(max(16, min(64, dim // 4)), dim * 2),
        )
        nn.init.zeros_(self.step_mlp[-1].weight)
        nn.init.zeros_(self.step_mlp[-1].bias)

    def forward(self, x: torch.Tensor, t_norm: float = 0.0, inv_T: float = 1.0,
                *, step_feat: torch.Tensor | None = None) -> torch.Tensor:
        normed = self.base_norm(x)
        if step_feat is None:
            step_feat = x.new_tensor([float(t_norm), float(inv_T)])
        mod = self.step_mlp(step_feat)
        delta_scale, delta_shift = mod.chunk(2, dim=-1)
        view_shape = (*([1] * (normed.ndim - 1)), -1)
        return normed * (1.0 + delta_scale.view(view_shape)) + delta_shift.view(view_shape)

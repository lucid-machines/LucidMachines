"""Unit tests for the Aksa optimizer, attach_centroid_hooks, and fail-loud expert assertions."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from lucid_machines.model.moe import MoE_FFN
from lucid_machines.optim import Aksa, attach_centroid_hooks


class _ToyModuleListExpert(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _ToyHFStyleMoE(nn.Module):
    """Mimics stock HF Mixtral / OLMoE nn.ModuleList expert layout with zero Lucid Machines model classes."""

    def __init__(self, dim: int = 32, hidden: int = 64, num_experts: int = 4) -> None:
        super().__init__()
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList([_ToyModuleListExpert(dim, hidden) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        weights = torch.softmax(self.router(x), dim=-1)
        for idx, exp in enumerate(self.experts):
            out = out + exp(x) * weights[..., idx : idx + 1]
        return out


class _ToyFused3DMoE(nn.Module):
    """Mimics transformers>=5.0 3D fused expert weight layout."""

    def __init__(self, dim: int = 32, hidden: int = 64, num_experts: int = 4) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * hidden, dim) * 0.02)
        self.down_proj = nn.Parameter(torch.randn(num_experts, dim, hidden) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def test_aksa_auto_attaches_hooks_and_steers_hf_style_experts() -> None:
    torch.manual_seed(42)
    model = _ToyHFStyleMoE(dim=32, hidden=64, num_experts=4)
    opt = Aksa(
        model,
        lr=2e-3,
        betas=(0.85, 0.98),
        weight_decay=0.05,
        rank=8,
        num_steer_dirs=4,
        tail_scale=0.5,
        require_experts=True,
    )
    assert opt.expert_betas == (0.85, 0.98)
    assert opt.expert_wd == pytest.approx(0.05)
    steered = [g for g in opt.layer_groups if g.get("module") is not None]
    assert len(steered) == 4 * 3  # 4 experts x (gate, up, down)

    x = torch.randn(2, 8, 32)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = model(x).pow(2).mean()
        loss.backward()
        opt.step()

    sub = model.get_batch_steering_subspaces(steer_role="input", num_dirs=4, device=x.device, dtype=torch.float32)
    assert sub is not None
    sub_t, valid = sub
    assert sub_t.shape == (4, 32, 4)
    assert all(valid)
    for p in model.parameters():
        assert torch.isfinite(p).all()


def test_aksa_require_experts_fails_loud_on_fused_3d_experts() -> None:
    model = _ToyFused3DMoE()
    with pytest.raises(RuntimeError, match="found 0 steered MoE expert parameters"):
        Aksa(model, lr=2e-3, rank=8, require_experts=True)


def test_aksa_native_moe_ffn_step_and_tail_update() -> None:
    torch.manual_seed(7)
    moe = MoE_FFN(dim=32, num_experts=4, top_k=2, shared_expert=False, use_swiglu=True)
    opt = Aksa(moe, lr=2e-3, rank=8, tail_scale=0.5, require_experts=True)
    assert len([g for g in opt.layer_groups if g.get("module") is not None]) == 4 * 3

    x = torch.randn(2, 16, 32)
    before = [p.detach().clone() for p in moe.parameters()]
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = moe(x).pow(2).mean()
        loss.backward()
        opt.step()
    assert any(not torch.allclose(b, p) for b, p in zip(before, moe.parameters()))
    for p in moe.parameters():
        assert torch.isfinite(p).all()


def test_attach_centroid_hooks_idempotent() -> None:
    model = _ToyHFStyleMoE(dim=16, hidden=32, num_experts=2)
    h1 = attach_centroid_hooks(model, num_dirs=2)
    h2 = attach_centroid_hooks(model, num_dirs=2)
    assert len(h1) == 4  # 2 experts x (input + hidden)
    assert len(h2) == 0

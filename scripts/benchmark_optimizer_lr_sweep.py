#!/usr/bin/env python3
"""Fair LR-Swept Memory-Matched Optimizer Benchmark for Paper 1 (CentroidSteer v1.1).

Compares CentroidSteer against memory-matched and full-rank baselines on identical
initial weights and identical FineWeb-Edu batches:
  1. adamw          (PyTorch FP32/BF16 AdamW reference)
  2. adamw_8bit     (bitsandbytes.optim.AdamW8bit when available)
  3. lion           (Chen et al. 2023 sign-momentum, 1 moment/param)
  4. adafactor      (Shazeer & Stern 2018 factored 2nd-moment state)
  5. galore_r16     (Zhao et al. 2024 single-sided SVD projection r=16 on experts)
  6. centroid_steer (Lucid Machines Tri-Tier CentroidSteer + Muon + sCholQR2)

Protocol:
  - Stage A (LR Sweep): Tunes EACH optimizer independently on its own LR grid
    on held-out validation loss (full grid recorded in output JSON).
  - Stage B (Multi-Seed Eval): Evaluates each optimizer at its own winning LR
    across matched seeds, reporting mean +/- std val loss, held-out BPB, exact
    uniformly-counted optimizer state bytes/param (both model-wide AND Tier-2
    expert-only), peak VRAM, tok/s, and paired significance vs. CentroidSteer.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from heal_and_grpo_junkie_v2_1 import _DomainBalancedShardSampler  # noqa: E402

from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.kernels.fast_bf16_sr import bf16_stochastic_round_update_  # noqa: E402
from lucid_machines.kernels.fast_cross_entropy import chunked_cross_entropy_from_hidden  # noqa: E402
from lucid_machines.model.moe import MoE_FFN  # noqa: E402
from lucid_machines.model.norms import RMSNorm  # noqa: E402
from lucid_machines.model.rotary import RotaryEmbedding, apply_rotary  # noqa: E402
from lucid_machines.model.transformer import TriuneTransformer  # noqa: E402
from lucid_machines.optim.centroid import CentroidSteerOptimizer, attach_centroid_hooks  # noqa: E402
from lucid_machines.optim.muon import Muon  # noqa: E402
from lucid_machines.recipes import build_precision_context  # noqa: E402

DEFAULT_LR_GRIDS: dict[str, list[float]] = {
    "adamw": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "adamw_8bit": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "muon_adamw": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "muon_adamw_8bit": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "lion": [3e-5, 1e-4, 3e-4, 6e-4, 1e-3],
    "adafactor": [1e-4, 3e-4, 1e-3, 3e-3, 6e-3],
    "galore_r16": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "fira_r16": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "apollo_r16": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "apollo_all2d_r16": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "centroid_steer": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "centroid_steer_v2": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "centroid_steer_tail": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "centroid_steer_tail_r32": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "centroid_random_tail": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "centroid_no_muon_tail": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "centroid_pure": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "centroid_pure_random": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "centroid_random_subspace": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "centroid_nosteer": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
    "centroid_no_muon": [1e-4, 3e-4, 6e-4, 1e-3, 2e-3],
}

EXPANDED_LR_GRIDS: dict[str, list[float]] = {
    "adamw": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "adamw_8bit": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "muon_adamw": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "muon_adamw_8bit": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "lion": [1e-4, 3e-4, 1e-3, 2e-3, 4e-3],
    "adafactor": [1e-3, 3e-3, 6e-3, 1.2e-2, 2e-2],
    "galore_r16": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "fira_r16": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "apollo_r16": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "apollo_all2d_r16": [8e-3, 1.6e-2, 2.4e-2, 3.6e-2, 4.8e-2, 6.4e-2],
    "apollo_muon_r16": [1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2],
    "aksa_v2_kc4": [8e-3, 1.6e-2, 2.4e-2, 3.6e-2, 4.8e-2, 6.4e-2],
    "aksa_v2_random_kc4": [8e-3, 1.6e-2, 2.4e-2, 3.6e-2, 4.8e-2, 6.4e-2],
    "aksa_v2_random_tau20_kc4": [8e-3, 1.6e-2, 2.4e-2, 3.6e-2, 4.8e-2, 6.4e-2],
    "aksa_v2_muon_kc4": [1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2],
    "aksa_nocore_kc4": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "aksa_nocore_random_kc4": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "aksa_nocore_muon_kc4": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "tail_only_0byte": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "centroid_steer": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "centroid_steer_v2": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "centroid_steer_tail": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "centroid_steer_tail_r32": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "centroid_random_tail": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "centroid_no_muon_tail": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "centroid_pure": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "centroid_pure_random": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "centroid_random_subspace": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "centroid_nosteer": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
    "centroid_no_muon": [3e-4, 1e-3, 2e-3, 4e-3, 8e-3],
}

# Recommended per-optimizer defaults (e.g., Lion requires ~10x higher decoupled WD than AdamW)
DEFAULT_OPT_HYPERPARAMS: dict[str, dict[str, Any]] = {
    "adamw": {"weight_decay": 0.01, "betas": (0.9, 0.999), "eps": 1e-8},
    "adamw_8bit": {"weight_decay": 0.01, "betas": (0.9, 0.999), "eps": 1e-8},
    "muon_adamw": {"weight_decay": 0.01, "betas": (0.9, 0.999), "muon_lr_ratio": 20.0},
    "muon_adamw_8bit": {"weight_decay": 0.01, "betas": (0.9, 0.999), "muon_lr_ratio": 20.0},
    "lion": {"weight_decay": 0.10, "betas": (0.9, 0.99)},
    "adafactor": {"weight_decay": 0.01, "decay_rate": -0.8, "clip_threshold": 1.0},
    "galore_r16": {"weight_decay": 0.01, "betas": (0.9, 0.999), "update_proj_gap": 20, "scale": 0.25},
    "fira_r16": {"weight_decay": 0.01, "betas": (0.9, 0.999), "update_proj_gap": 20, "scale": 1.0, "limiter_gamma": 1.01},
    "apollo_r16": {"weight_decay": 0.01, "betas": (0.9, 0.999), "update_proj_gap": 200, "scale": 1.0},
    "apollo_all2d_r16": {"weight_decay": 0.01, "betas": (0.9, 0.999), "update_proj_gap": 200, "scale": 1.0},
    "apollo_muon_r16": {"weight_decay": 0.01, "betas": (0.9, 0.999), "update_proj_gap": 200, "scale": 1.0, "muon_lr_ratio": 20.0},
    "centroid_steer": {"weight_decay": 0.01, "betas": (0.9, 0.999), "muon_lr_ratio": 20.0},
    "centroid_steer_v2": {"weight_decay": 0.01, "betas": (0.9, 0.999), "muon_lr_ratio": 20.0, "expert_lr_ratio": 2.0},
    "centroid_steer_tail": {"weight_decay": 0.01, "betas": (0.9, 0.999), "muon_lr_ratio": 20.0, "tail_scale": 0.5},
    "centroid_random_tail": {"weight_decay": 0.01, "betas": (0.9, 0.999), "muon_lr_ratio": 20.0, "tail_scale": 0.5},
    "centroid_no_muon_tail": {"weight_decay": 0.01, "betas": (0.9, 0.999), "muon_lr_ratio": 20.0, "tail_scale": 0.5},
    "centroid_pure": {"weight_decay": 0.01, "betas": (0.9, 0.999), "tail_scale": 0.5},
    "centroid_pure_random": {"weight_decay": 0.01, "betas": (0.9, 0.999), "tail_scale": 0.5},
    "aksa_v2_kc4": {"weight_decay": 0.01, "betas": (0.9, 0.999), "tail_scale": 1.0, "tail_mode": "whitened", "steer_update_gap": 20, "update_gap": 200, "attach_dense_hooks": True},
    "aksa_v2_random_kc4": {"weight_decay": 0.01, "betas": (0.9, 0.999), "tail_scale": 1.0, "tail_mode": "whitened", "steer_update_gap": 200, "update_gap": 200, "attach_dense_hooks": True},
    "aksa_v2_random_tau20_kc4": {"weight_decay": 0.01, "betas": (0.9, 0.999), "tail_scale": 1.0, "tail_mode": "whitened", "steer_update_gap": 20, "update_gap": 20, "attach_dense_hooks": True},
    "aksa_v2_muon_kc4": {"weight_decay": 0.01, "betas": (0.9, 0.999), "muon_lr_ratio": 20.0, "tail_scale": 1.0, "tail_mode": "whitened", "steer_update_gap": 20, "update_gap": 200, "attach_dense_hooks": False},
    "aksa_nocore_kc4": {"weight_decay": 0.01, "betas": (0.9, 0.999), "tail_scale": 0.5},
    "aksa_nocore_random_kc4": {"weight_decay": 0.01, "betas": (0.9, 0.999), "tail_scale": 0.5},
    "aksa_nocore_muon_kc4": {"weight_decay": 0.01, "betas": (0.9, 0.999), "muon_lr_ratio": 20.0, "tail_scale": 0.5},
    "tail_only_0byte": {"weight_decay": 0.01, "betas": (0.9, 0.999), "tail_scale": 0.5},
    "centroid_steer_tail_r32": {
        "weight_decay": 0.01,
        "betas": (0.9, 0.999),
        "muon_lr_ratio": 20.0,
        "tail_scale": 0.5,
        "rank_override": 32,
    },
}


def _apply_weight_update_(
    p: torch.Tensor,
    delta_w: torch.Tensor,
    *,
    beta_wd: float,
    alpha_upd: float,
    use_bf16_sr: bool,
    sr_seed: int,
) -> None:
    """Apply identical weight update rounding (BF16 stochastic rounding vs FP32 exact) across all baselines."""
    if use_bf16_sr and p.dtype == torch.bfloat16:
        bf16_stochastic_round_update_(p, delta_w, beta_wd, alpha_upd, seed=sr_seed)
        return
    if beta_wd != 1.0:
        p.mul_(beta_wd)
    p.add_(delta_w.to(p.dtype), alpha=alpha_upd)


class BF16SRAdamW(torch.optim.Optimizer):
    """Exact decoupled AdamW using `fast_bf16_sr` when weights are pure BF16 (fair parity with CentroidSteer)."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_bf16_sr: bool = True,
    ) -> None:
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self.use_bf16_sr = bool(use_bf16_sr)
        self._sr_counter = 0

    def zero_grad(self, set_to_none: bool = True) -> None:  # type: ignore[override]
        super().zero_grad(set_to_none=set_to_none)
        if getattr(self, "base_optimizer", None) is not None:
            self.base_optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = closure() if closure is not None else None
        if getattr(self, "base_optimizer", None) is not None:
            self.base_optimizer.step()
        for group in self.param_groups:
            lr = float(group["lr"])
            b1, b2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                m = state["exp_avg"].float().mul_(b1).add_(grad, alpha=1.0 - b1)
                v = state["exp_avg_sq"].float().mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                state["exp_avg"].copy_(m.to(p.dtype))
                state["exp_avg_sq"].copy_(v.to(p.dtype))
                upd = (m / (1.0 - b1**t)) / ((v / (1.0 - b2**t)).sqrt().add_(eps))
                self._sr_counter += 1
                _apply_weight_update_(
                    p,
                    upd,
                    beta_wd=(1.0 - lr * wd),
                    alpha_upd=-lr,
                    use_bf16_sr=self.use_bf16_sr,
                    sr_seed=self._sr_counter,
                )
        return loss


# ---------------------------------------------------------------------------
# Reference Memory-Matched Optimizers (Lion, Adafactor, GaLore-r16)
# ---------------------------------------------------------------------------


class LionOptimizer(torch.optim.Optimizer):
    """Exact Lion optimizer (Chen et al., 2023): single momentum buffer per parameter."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.10,
        use_bf16_sr: bool = False,
    ) -> None:
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))
        self.use_bf16_sr = bool(use_bf16_sr)
        self._sr_counter = 0

    def zero_grad(self, set_to_none: bool = True) -> None:  # type: ignore[override]
        super().zero_grad(set_to_none=set_to_none)
        if getattr(self, "base_optimizer", None) is not None:
            self.base_optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = closure() if closure is not None else None
        if getattr(self, "base_optimizer", None) is not None:
            self.base_optimizer.step()
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            wd = float(group["weight_decay"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                state = self.state[p]
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(p)
                exp_avg_f = state["exp_avg"].float()
                update = exp_avg_f.mul(beta1).add(grad, alpha=1.0 - beta1).sign_()
                self._sr_counter += 1
                _apply_weight_update_(
                    p,
                    update,
                    beta_wd=(1.0 - lr * wd),
                    alpha_upd=-lr,
                    use_bf16_sr=self.use_bf16_sr,
                    sr_seed=self._sr_counter,
                )
                exp_avg_f.mul_(beta2).add_(grad, alpha=1.0 - beta2)
                state["exp_avg"].copy_(exp_avg_f.to(p.dtype))
        return loss


class AdafactorOptimizer(torch.optim.Optimizer):
    """Exact Adafactor (Shazeer & Stern, 2018): O(m+n) factored second-moment state."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-3,
        eps: tuple[float, float] = (1e-30, 1e-3),
        clip_threshold: float = 1.0,
        decay_rate: float = -0.8,
        weight_decay: float = 0.01,
        use_bf16_sr: bool = False,
    ) -> None:
        super().__init__(
            params,
            dict(
                lr=lr,
                eps=eps,
                clip_threshold=clip_threshold,
                decay_rate=decay_rate,
                weight_decay=weight_decay,
            ),
        )
        self.use_bf16_sr = bool(use_bf16_sr)
        self._sr_counter = 0

    @staticmethod
    def _rms(t: torch.Tensor) -> torch.Tensor:
        return t.norm(2) / math.sqrt(max(1, t.numel()))

    def zero_grad(self, set_to_none: bool = True) -> None:  # type: ignore[override]
        super().zero_grad(set_to_none=set_to_none)
        if getattr(self, "base_optimizer", None) is not None:
            self.base_optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = closure() if closure is not None else None
        if getattr(self, "base_optimizer", None) is not None:
            self.base_optimizer.step()
        for group in self.param_groups:
            lr = float(group["lr"])
            eps1, _ = group["eps"]
            clip_thr = float(group["clip_threshold"])
            decay_rate = float(group["decay_rate"])
            wd = float(group["weight_decay"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    if p.ndim >= 2:
                        state["exp_avg_sq_row"] = torch.zeros(p.shape[:-1], device=p.device, dtype=torch.float32)
                        state["exp_avg_sq_col"] = torch.zeros(
                            p.shape[:-2] + (p.shape[-1],), device=p.device, dtype=torch.float32
                        )
                    else:
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                state["step"] += 1
                beta2t = 1.0 - math.pow(state["step"], decay_rate)
                update = grad.square().add_(eps1)
                if p.ndim >= 2:
                    r_buf = state["exp_avg_sq_row"]
                    c_buf = state["exp_avg_sq_col"]
                    r_buf.mul_(beta2t).add_(update.mean(dim=-1), alpha=1.0 - beta2t)
                    c_buf.mul_(beta2t).add_(update.mean(dim=-2), alpha=1.0 - beta2t)
                    r_factor = (r_buf / r_buf.mean(dim=-1, keepdim=True).clamp_min(1e-30)).rsqrt_().unsqueeze(-1)
                    c_factor = c_buf.rsqrt().unsqueeze(-2)
                    u = grad * (r_factor * c_factor)
                else:
                    v_buf = state["exp_avg_sq"]
                    v_buf.mul_(beta2t).add_(update, alpha=1.0 - beta2t)
                    u = grad * v_buf.rsqrt()
                rms_u = float(self._rms(u).item())
                u.div_(max(1.0, rms_u / max(1e-6, clip_thr)))
                self._sr_counter += 1
                _apply_weight_update_(
                    p,
                    u,
                    beta_wd=(1.0 - lr * wd),
                    alpha_upd=-lr,
                    use_bf16_sr=self.use_bf16_sr,
                    sr_seed=self._sr_counter,
                )
        return loss


class GaLoreExpertOptimizer(torch.optim.Optimizer):
    """Single-sided SVD GaLore (Zhao et al., 2024) on Tier-2 expert 2D weights + AdamW elsewhere."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 3e-4,
        rank: int = 16,
        update_proj_gap: int = 20,
        scale: float = 0.25,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.01,
        use_bf16_sr: bool = False,
    ) -> None:
        expert_2d: list[nn.Parameter] = []
        other: list[nn.Parameter] = []
        seen: set[int] = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if ".experts." in name and p.ndim == 2 and min(p.shape) > rank:
                expert_2d.append(p)
            else:
                other.append(p)
        groups = [
            {"params": expert_2d, "galore": True, "lr": lr, "betas": betas, "weight_decay": weight_decay},
            {"params": other, "galore": False, "lr": lr, "betas": betas, "weight_decay": weight_decay},
        ]
        super().__init__(groups, dict(lr=lr, betas=betas, weight_decay=weight_decay))
        self.rank = int(rank)
        self.update_proj_gap = max(1, int(update_proj_gap))
        self.scale = float(scale)
        self.use_bf16_sr = bool(use_bf16_sr)
        self._sr_counter = 0

    def zero_grad(self, set_to_none: bool = True) -> None:  # type: ignore[override]
        super().zero_grad(set_to_none=set_to_none)
        if getattr(self, "base_optimizer", None) is not None:
            self.base_optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = closure() if closure is not None else None
        if getattr(self, "base_optimizer", None) is not None:
            self.base_optimizer.step()
        for group in self.param_groups:
            lr = float(group["lr"])
            b1, b2 = group["betas"]
            wd = float(group["weight_decay"])
            is_galore = bool(group.get("galore", False))
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                state["step"] += 1
                step_t = state["step"]
                if not is_galore:
                    if "exp_avg" not in state:
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.mul_(b1).add_(grad, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                    bc1 = 1.0 - b1**step_t
                    bc2 = 1.0 - b2**step_t
                    upd_full = (m / bc1) / ((v / bc2).sqrt().add_(1e-8))
                    self._sr_counter += 1
                    _apply_weight_update_(
                        p,
                        upd_full,
                        beta_wd=(1.0 - lr * wd),
                        alpha_upd=-lr,
                        use_bf16_sr=self.use_bf16_sr,
                        sr_seed=self._sr_counter,
                    )
                else:
                    rows, cols = grad.shape
                    left_side = rows <= cols
                    r = min(self.rank, rows, cols)
                    if "proj" not in state or (step_t - 1) % self.update_proj_gap == 0:
                        u, _, vh = torch.linalg.svd(grad, full_matrices=False)
                        state["proj"] = (u[:, :r] if left_side else vh[:r, :].t()).to(p.dtype).contiguous()
                    proj = state["proj"].float()
                    g_low = (proj.t() @ grad) if left_side else (grad @ proj)
                    if "exp_avg" not in state or state["exp_avg"].shape != g_low.shape:
                        state["exp_avg"] = torch.zeros_like(g_low)
                        state["exp_avg_sq"] = torch.zeros_like(g_low)
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.mul_(b1).add_(g_low, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g_low, g_low, value=1.0 - b2)
                    bc1 = 1.0 - b1**step_t
                    bc2 = 1.0 - b2**step_t
                    upd_low = (m / bc1) / ((v / bc2).sqrt().add_(1e-8))
                    upd = (proj @ upd_low) if left_side else (upd_low @ proj.t())
                    self._sr_counter += 1
                    _apply_weight_update_(
                        p,
                        upd,
                        beta_wd=(1.0 - lr * wd),
                        alpha_upd=-lr * self.scale,
                        use_bf16_sr=self.use_bf16_sr,
                        sr_seed=self._sr_counter,
                    )
        return loss


class FiraExpertOptimizer(torch.optim.Optimizer):
    """Fira (Chen et al., 2024): low-rank SVD AdamW + norm-based residual scaling & norm-growth limiter on Tier-2 experts."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 3e-4,
        rank: int = 16,
        update_proj_gap: int = 20,
        scale: float = 1.0,
        limiter_gamma: float = 1.01,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.01,
        use_bf16_sr: bool = False,
    ) -> None:
        expert_2d: list[nn.Parameter] = []
        other: list[nn.Parameter] = []
        seen: set[int] = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if ".experts." in name and p.ndim == 2 and min(p.shape) > rank:
                expert_2d.append(p)
            else:
                other.append(p)
        groups = [
            {"params": expert_2d, "fira": True, "lr": lr, "betas": betas, "weight_decay": weight_decay},
            {"params": other, "fira": False, "lr": lr, "betas": betas, "weight_decay": weight_decay},
        ]
        super().__init__(groups, dict(lr=lr, betas=betas, weight_decay=weight_decay))
        self.rank = int(rank)
        self.update_proj_gap = max(1, int(update_proj_gap))
        self.scale = float(scale)
        self.limiter_gamma = float(limiter_gamma)
        self.use_bf16_sr = bool(use_bf16_sr)
        self._sr_counter = 0

    def zero_grad(self, set_to_none: bool = True) -> None:  # type: ignore[override]
        super().zero_grad(set_to_none=set_to_none)
        if getattr(self, "base_optimizer", None) is not None:
            self.base_optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = closure() if closure is not None else None
        if getattr(self, "base_optimizer", None) is not None:
            self.base_optimizer.step()
        for group in self.param_groups:
            lr = float(group["lr"])
            b1, b2 = group["betas"]
            wd = float(group["weight_decay"])
            is_fira = bool(group.get("fira", False))
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                state["step"] += 1
                step_t = state["step"]
                if not is_fira:
                    if "exp_avg" not in state:
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.mul_(b1).add_(grad, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                    upd_full = (m / (1.0 - b1**step_t)) / ((v / (1.0 - b2**step_t)).sqrt().add_(1e-8))
                    self._sr_counter += 1
                    _apply_weight_update_(
                        p,
                        upd_full,
                        beta_wd=(1.0 - lr * wd),
                        alpha_upd=-lr,
                        use_bf16_sr=self.use_bf16_sr,
                        sr_seed=self._sr_counter,
                    )
                else:
                    rows, cols = grad.shape
                    left_side = rows <= cols
                    r = min(self.rank, rows, cols)
                    if "proj" not in state or (step_t - 1) % self.update_proj_gap == 0:
                        u, _, vh = torch.linalg.svd(grad, full_matrices=False)
                        state["proj"] = (u[:, :r] if left_side else vh[:r, :].t()).to(p.dtype).contiguous()
                    proj = state["proj"].float()
                    g_low = (proj.t() @ grad) if left_side else (grad @ proj)
                    if "exp_avg" not in state or state["exp_avg"].shape != g_low.shape:
                        state["exp_avg"] = torch.zeros_like(g_low)
                        state["exp_avg_sq"] = torch.zeros_like(g_low)
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.mul_(b1).add_(g_low, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g_low, g_low, value=1.0 - b2)
                    upd_low = (m / (1.0 - b1**step_t)) / ((v / (1.0 - b2**step_t)).sqrt().add_(1e-8))

                    # Fira norm-based residual scaling + norm-growth limiter
                    g_proj_full = (proj @ g_low) if left_side else (g_low @ proj.t())
                    g_perp = grad - g_proj_full
                    scale_ratio = upd_low.norm() / g_low.norm().clamp_min(1e-8)
                    upd_perp = g_perp * scale_ratio
                    cur_norm = float(upd_perp.norm().item())
                    prev_norm = state.get("prev_perp_norm")
                    if prev_norm is not None and prev_norm > 1e-8 and cur_norm > self.limiter_gamma * prev_norm:
                        upd_perp.mul_((self.limiter_gamma * prev_norm) / max(cur_norm, 1e-12))
                        cur_norm = self.limiter_gamma * prev_norm
                    state["prev_perp_norm"] = cur_norm

                    upd_sub = (proj @ upd_low) if left_side else (upd_low @ proj.t())
                    upd = upd_sub + upd_perp
                    self._sr_counter += 1
                    _apply_weight_update_(
                        p,
                        upd,
                        beta_wd=(1.0 - lr * wd),
                        alpha_upd=-(lr * self.scale),
                        use_bf16_sr=self.use_bf16_sr,
                        sr_seed=self._sr_counter,
                    )
        return loss


class ApolloExpertOptimizer(torch.optim.Optimizer):
    """APOLLO (Zhu et al., 2025): random projection (zero SVD) + channel-wise adaptive scaling.

    Uses the exact same systems infrastructure as Aksa (fused CUDA base AdamW, shape-bucketed
    ``torch.bmm``, zero-copy contiguous moment slabs, fused Triton ``fast_aksa_slab_adamw``, and
    ``torch._foreach_*`` / batched BF16-SR weight updates) so throughput comparisons are strictly fair.
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 3e-4,
        rank: int = 16,
        update_proj_gap: int = 200,
        scale: float = 1.0,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.01,
        use_bf16_sr: bool = False,
        use_8bit_base: bool = False,
        compress_all_hidden_2d: bool = False,
        use_muon: bool = False,
        muon_lr_ratio: float = 20.0,
    ) -> None:
        expert_2d: list[nn.Parameter] = []
        muon_2d: list[nn.Parameter] = []
        other: list[nn.Parameter] = []
        seen: set[int] = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            low = name.lower()
            is_embed_or_router = "embed" in low or "head" in low or "router" in low or "gate.weight" in low
            if use_muon and not is_embed_or_router and p.ndim == 2 and ".experts." not in name:
                muon_2d.append(p)
                continue
            compress_match = (
                (p.ndim == 2 and min(p.shape) > rank and not is_embed_or_router)
                if compress_all_hidden_2d
                else (".experts." in name and p.ndim == 2 and min(p.shape) > rank)
            )
            if compress_match:
                expert_2d.append(p)
            else:
                other.append(p)
        self.initial_lr = float(lr)
        self.initial_muon_lr = float(lr) * float(muon_lr_ratio)
        self.muon_optimizer: Any = (
            Muon(muon_2d, lr=self.initial_muon_lr, weight_decay=weight_decay) if (use_muon and muon_2d) else None
        )
        self.base_optimizer: Any = None
        if len(other) > 0:
            if use_8bit_base and torch.cuda.is_available() and any(p.is_cuda for p in other):
                try:
                    import bitsandbytes as bnb  # type: ignore[import-not-found]

                    self.base_optimizer = bnb.optim.AdamW8bit(
                        other, lr=lr, betas=betas, weight_decay=weight_decay
                    )
                except Exception:
                    self.base_optimizer = None
            if self.base_optimizer is None and not use_bf16_sr:
                if torch.cuda.is_available() and any(p.is_cuda for p in other):
                    try:
                        self.base_optimizer = torch.optim.AdamW(
                            other, lr=lr, betas=betas, weight_decay=weight_decay, fused=True
                        )
                    except Exception:
                        self.base_optimizer = torch.optim.AdamW(
                            other, lr=lr, betas=betas, weight_decay=weight_decay
                        )
                else:
                    self.base_optimizer = torch.optim.AdamW(
                        other, lr=lr, betas=betas, weight_decay=weight_decay
                    )
        if self.base_optimizer is not None:
            groups = [
                {"params": expert_2d, "apollo": True, "lr": lr, "betas": betas, "weight_decay": weight_decay},
            ]
        else:
            groups = [
                {"params": expert_2d, "apollo": True, "lr": lr, "betas": betas, "weight_decay": weight_decay},
                {"params": other, "apollo": False, "lr": lr, "betas": betas, "weight_decay": weight_decay},
            ]
        super().__init__(groups, dict(lr=lr, betas=betas, weight_decay=weight_decay))
        self.rank = int(rank)
        self.update_proj_gap = max(1, int(update_proj_gap))
        self.scale = float(scale)
        self.use_bf16_sr = bool(use_bf16_sr)
        self._sr_counter = 0
        self._apollo_slabs: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}

    def set_lr(self, lr: float) -> None:
        scale = float(lr) / max(1e-12, self.initial_lr)
        for pg in self.param_groups:
            pg["lr"] = float(lr)
        if getattr(self, "base_optimizer", None) is not None:
            for pg in self.base_optimizer.param_groups:
                pg["lr"] = float(lr)
        if getattr(self, "muon_optimizer", None) is not None:
            for pg in self.muon_optimizer.param_groups:
                pg["lr"] = self.initial_muon_lr * scale

    def zero_grad(self, set_to_none: bool = True) -> None:  # type: ignore[override]
        super().zero_grad(set_to_none=set_to_none)
        if getattr(self, "base_optimizer", None) is not None:
            self.base_optimizer.zero_grad(set_to_none=set_to_none)
        if getattr(self, "muon_optimizer", None) is not None:
            self.muon_optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        from lucid_machines.kernels.fast_aksa_slab import fast_aksa_slab_adamw
        from lucid_machines.kernels.fast_bf16_sr import bf16_stochastic_round_update_batch_

        loss = closure() if closure is not None else None
        if getattr(self, "base_optimizer", None) is not None:
            self.base_optimizer.step()
        if getattr(self, "muon_optimizer", None) is not None:
            self.muon_optimizer.step()
        for group in self.param_groups:
            lr = float(group["lr"])
            b1, b2 = group["betas"]
            wd = float(group["weight_decay"])
            is_apollo = bool(group.get("apollo", False))
            if not is_apollo:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad.float()
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] += 1
                    step_t = state["step"]
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.mul_(b1).add_(grad, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                    upd_full = (m / (1.0 - b1**step_t)) / ((v / (1.0 - b2**step_t)).sqrt().add_(1e-8))
                    self._sr_counter += 1
                    _apply_weight_update_(
                        p,
                        upd_full,
                        beta_wd=(1.0 - lr * wd),
                        alpha_upd=-lr,
                        use_bf16_sr=self.use_bf16_sr,
                        sr_seed=self._sr_counter,
                    )
                continue

            # Shape-bucketed batched APOLLO using identical bmm + flat-slab Triton + _foreach_* path
            buckets: dict[tuple[int, int, torch.device, torch.dtype], list[nn.Parameter]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                bkey = (int(p.shape[0]), int(p.shape[1]), p.device, p.dtype)
                buckets.setdefault(bkey, []).append(p)

            beta_wd = 1.0 - lr * wd if wd != 0.0 else 1.0
            alpha_upd = -(lr * self.scale)

            for (rows, cols, dev, dt), p_list in buckets.items():
                K = len(p_list)
                left_side = rows <= cols
                r = min(self.rank, rows, cols)
                ch_dim = cols if left_side else rows
                proj_dim = rows if left_side else cols

                skey = (rows, cols, r, dev, dt)
                slab = self._apollo_slabs.get(skey)
                if slab is None or slab["proj"].size(0) < K:
                    slab = {
                        "proj": torch.empty((K, proj_dim, r), device=dev, dtype=dt),
                        "exp_avg": torch.zeros((K, ch_dim, r), device=dev, dtype=torch.float32),
                        "exp_avg_sq": torch.zeros((K, ch_dim, r), device=dev, dtype=torch.float32),
                    }
                    self._apollo_slabs[skey] = slab

                steps_list: list[int] = []
                need_proj_refresh: list[int] = []
                for idx, p in enumerate(p_list):
                    st = self.state[p]
                    step_t = int(st.get("step", 0)) + 1
                    st["step"] = step_t
                    steps_list.append(step_t)
                    if "proj" not in st or (step_t - 1) % self.update_proj_gap == 0:
                        need_proj_refresh.append(idx)
                    if "exp_avg" not in st:
                        slab["exp_avg"][idx].zero_()
                        slab["exp_avg_sq"][idx].zero_()
                        st["exp_avg"] = slab["exp_avg"][idx]
                        st["exp_avg_sq"] = slab["exp_avg_sq"][idx]
                    elif st["exp_avg"].data_ptr() != slab["exp_avg"][idx].data_ptr():
                        slab["exp_avg"][idx].copy_(st["exp_avg"].to(device=dev, dtype=torch.float32))
                        slab["exp_avg_sq"][idx].copy_(st["exp_avg_sq"].to(device=dev, dtype=torch.float32))
                        st["exp_avg"] = slab["exp_avg"][idx]
                        st["exp_avg_sq"] = slab["exp_avg_sq"][idx]
                    if "proj" in st and st["proj"].data_ptr() != slab["proj"][idx].data_ptr():
                        slab["proj"][idx].copy_(st["proj"].to(device=dev, dtype=dt))
                        st["proj"] = slab["proj"][idx]

                if need_proj_refresh:
                    if len(need_proj_refresh) == K:
                        slab["proj"][:K].copy_(
                            (torch.randn((K, proj_dim, r), device=dev, dtype=torch.float32) / math.sqrt(float(r))).to(dt)
                        )
                        for idx, p in enumerate(p_list):
                            self.state[p]["proj"] = slab["proj"][idx]
                    else:
                        new_p = (
                            torch.randn((len(need_proj_refresh), proj_dim, r), device=dev, dtype=torch.float32)
                            / math.sqrt(float(r))
                        ).to(dt)
                        for pos, idx in enumerate(need_proj_refresh):
                            slab["proj"][idx].copy_(new_p[pos])
                            self.state[p_list[idx]]["proj"] = slab["proj"][idx]

                G_stack = torch.stack([p.grad.data for p in p_list], dim=0).float()  # [K, rows, cols]
                proj_f = slab["proj"][:K].float()  # [K, proj_dim, r]
                if left_side:
                    # g_low_t has shape [K, cols, r] so dim=-1 == r (channels on dim=1)
                    g_low_t = torch.bmm(G_stack.transpose(1, 2), proj_f).contiguous()
                else:
                    # g_low_t has shape [K, rows, r] so dim=-1 == r (channels on dim=1)
                    g_low_t = torch.bmm(G_stack, proj_f).contiguous()

                first_s = steps_list[0]
                is_uniform = all(s == first_s for s in steps_list)
                s_tensor = (
                    torch.tensor([float(first_s)], device=dev, dtype=torch.float32)
                    if is_uniform
                    else torch.tensor(steps_list, device=dev, dtype=torch.float32)
                )
                _, b_norm = fast_aksa_slab_adamw(
                    g_low_t,
                    slab["exp_avg"][:K],
                    slab["exp_avg_sq"][:K],
                    s_tensor,
                    beta1=b1,
                    beta2=b2,
                    eps=1e-8,
                    uniform_step=is_uniform,
                )
                g_norm = g_low_t.pow(2).sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                ch_scale = b_norm / g_norm  # [K, ch_dim, 1]
                if left_side:
                    upd = G_stack * ch_scale.transpose(1, 2)  # [K, rows, cols]
                else:
                    upd = G_stack * ch_scale  # [K, rows, cols]

                if self.use_bf16_sr and dt == torch.bfloat16 and dev.type == "cuda":
                    self._sr_counter += 1
                    bf16_stochastic_round_update_batch_(
                        [p.data for p in p_list],
                        upd.to(dtype=dt),
                        beta_wd,
                        alpha_upd,
                        base_seed=self._sr_counter * 1_000_003,
                    )
                else:
                    params_b = [p.data for p in p_list]
                    if wd != 0.0:
                        torch._foreach_mul_(params_b, beta_wd)
                    torch._foreach_add_(params_b, list(upd.to(dtype=dt).unbind(0)), alpha=alpha_upd)
        return loss


_TIER3_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "embed",
        "token_embed",
        "wte",
        "lm_head",
        "final_head",
        "reflex_head",
        "limbic_head",
        "router",
        "gate",
        "norm",
        "final_norm",
        "norm1",
        "norm2",
        "attn_norm",
        "ffn_norm",
    }
)


def partition_triune_params(model: nn.Module) -> dict[str, Any]:
    """Mirror CentroidSteer's Tier-1 (Muon 2D), Tier-2 (routed experts), Tier-3 (base) split with name audit."""
    tier1_muon: list[nn.Parameter] = []
    tier2_experts: list[nn.Parameter] = []
    tier3_base: list[nn.Parameter] = []
    tier1_names: list[str] = []
    tier2_names: list[str] = []
    tier3_names: list[str] = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        segments = set(name.lower().split("."))
        if ".experts." in name:
            tier2_experts.append(p)
            tier2_names.append(name)
        elif p.ndim == 2 and segments.isdisjoint(_TIER3_EXACT_SEGMENTS):
            tier1_muon.append(p)
            tier1_names.append(name)
        else:
            tier3_base.append(p)
            tier3_names.append(name)
    return {
        "tier1_muon": tier1_muon,
        "tier2_experts": tier2_experts,
        "tier3_base": tier3_base,
        "audit": {
            "tier1_muon_count": len(tier1_names),
            "tier1_muon_params": sum(int(p.numel()) for p in tier1_muon),
            "tier1_muon_names": tier1_names,
            "tier2_expert_count": len(tier2_names),
            "tier2_expert_params": sum(int(p.numel()) for p in tier2_experts),
            "tier2_expert_names": tier2_names,
            "tier3_base_count": len(tier3_names),
            "tier3_base_params": sum(int(p.numel()) for p in tier3_base),
            "tier3_base_names": tier3_names,
        },
    }


class MuonAdamWBaseline:
    """Exact ablation baseline isolating Muon on Tier-1 from CentroidSteer on Tier-2 experts.

    Applies Muon to Tier-1 hidden 2D matrices (same partition & proportional LR scaling as
    CentroidSteerOptimizer) and full-rank AdamW (or BF16-SR AdamW / 8-bit AdamW) to Tier-2+3.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 3e-4,
        muon_lr_ratio: float = 20.0,
        weight_decay: float = 0.01,
        use_8bit_base: bool = False,
        use_bf16_sr: bool = False,
    ) -> None:
        parts = partition_triune_params(model)
        self.initial_lr = float(lr)
        self.initial_muon_lr = float(lr) * float(muon_lr_ratio)
        self.muon_optimizer = (
            Muon(parts["tier1_muon"], lr=self.initial_muon_lr, weight_decay=weight_decay)
            if parts["tier1_muon"]
            else None
        )
        rest = parts["tier2_experts"] + parts["tier3_base"]
        bnb_cls = _get_bnb_adamw8bit() if use_8bit_base else None
        if bnb_cls is not None:
            self.base_optimizer: Optional[torch.optim.Optimizer] = bnb_cls(rest, lr=lr, weight_decay=weight_decay)
        elif use_bf16_sr:
            self.base_optimizer = BF16SRAdamW(rest, lr=lr, weight_decay=weight_decay, use_bf16_sr=True) if rest else None
        else:
            self.base_optimizer = torch.optim.AdamW(rest, lr=lr, weight_decay=weight_decay) if rest else None

    def set_lr(self, lr: float) -> None:
        scale = float(lr) / max(1e-12, self.initial_lr)
        if self.base_optimizer is not None:
            for pg in self.base_optimizer.param_groups:
                pg["lr"] = float(lr)
        if self.muon_optimizer is not None:
            for pg in self.muon_optimizer.param_groups:
                pg["lr"] = self.initial_muon_lr * scale

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.base_optimizer is not None:
            self.base_optimizer.zero_grad(set_to_none=set_to_none)
        if self.muon_optimizer is not None:
            self.muon_optimizer.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        if self.base_optimizer is not None:
            self.base_optimizer.step()
        if self.muon_optimizer is not None:
            self.muon_optimizer.step()


# ---------------------------------------------------------------------------
# Uniform Optimizer State Byte Accounting
# ---------------------------------------------------------------------------


def _accumulate_tensor_bytes(
    obj: Any,
    seen_ptrs: set[tuple[int, int]],
    dtype_bytes: Optional[dict[str, int]] = None,
) -> int:
    if isinstance(obj, torch.Tensor):
        nbytes = int(obj.numel() * obj.element_size())
        key = (int(obj.data_ptr()), nbytes)
        if key in seen_ptrs:
            return 0
        seen_ptrs.add(key)
        if dtype_bytes is not None:
            dname = str(obj.dtype).replace("torch.", "")
            dtype_bytes[dname] = dtype_bytes.get(dname, 0) + nbytes
        return nbytes
    if isinstance(obj, dict):
        return sum(_accumulate_tensor_bytes(v, seen_ptrs, dtype_bytes) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_accumulate_tensor_bytes(v, seen_ptrs, dtype_bytes) for v in obj)
    return 0


def measure_optimizer_state_bytes(
    opt: Any,
    model: nn.Module,
) -> dict[str, Any]:
    """Uniformly count exact persistent weight + optimizer state bytes across all optimizers.

    Reports model-wide weights (with dtype breakdown to expose any FP32 master copies),
    total model-wide optimizer state, Tier-2 routed MoE expert-only state, and combined
    ``weight + state`` bytes/param.
    """
    expert_param_ids: set[int] = set()
    expert_params = 0
    total_params = 0
    weight_bytes = 0
    weight_dtypes: dict[str, int] = {}
    seen_p: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_p:
            continue
        seen_p.add(id(p))
        n = int(p.numel())
        nb = int(n * p.element_size())
        total_params += n
        weight_bytes += nb
        dname = str(p.dtype).replace("torch.", "")
        weight_dtypes[dname] = weight_dtypes.get(dname, 0) + nb
        if ".experts." in name:
            expert_param_ids.add(id(p))
            expert_params += n

    seen_total: set[tuple[int, int]] = set()
    seen_exp: set[tuple[int, int]] = set()
    state_dtypes: dict[str, int] = {}
    total_bytes = 0
    expert_bytes = 0

    if isinstance(opt, CentroidSteerOptimizer):
        if opt.base_optimizer is not None:
            for p, p_state in opt.base_optimizer.state.items():
                total_bytes += _accumulate_tensor_bytes(p_state, seen_total, state_dtypes)
                if id(p) in expert_param_ids:
                    expert_bytes += _accumulate_tensor_bytes(p_state, seen_exp)
        if opt.muon_optimizer is not None:
            for p, p_state in opt.muon_optimizer.state.items():
                total_bytes += _accumulate_tensor_bytes(p_state, seen_total, state_dtypes)
                if id(p) in expert_param_ids:
                    expert_bytes += _accumulate_tensor_bytes(p_state, seen_exp)
        for g in opt.layer_groups:
            g_bufs = {
                k: g.get(k)
                for k in ("projection", "Q_L", "Q_R", "C_e", "proj_basis", "last_c_orth", "state")
            }
            p_g = g.get("param")
            if p_g is not None and id(p_g) in expert_param_ids:
                expert_bytes += _accumulate_tensor_bytes(g_bufs, seen_exp)
            total_bytes += _accumulate_tensor_bytes(g_bufs, seen_total, state_dtypes)
    elif isinstance(opt, MuonAdamWBaseline):
        if opt.muon_optimizer is not None:
            for p, p_state in opt.muon_optimizer.state.items():
                total_bytes += _accumulate_tensor_bytes(p_state, seen_total, state_dtypes)
                if id(p) in expert_param_ids:
                    expert_bytes += _accumulate_tensor_bytes(p_state, seen_exp)
        if opt.base_optimizer is not None:
            for p, p_state in opt.base_optimizer.state.items():
                total_bytes += _accumulate_tensor_bytes(p_state, seen_total, state_dtypes)
                if id(p) in expert_param_ids:
                    expert_bytes += _accumulate_tensor_bytes(p_state, seen_exp)
    elif isinstance(opt, torch.optim.Optimizer):
        for p, p_state in opt.state.items():
            total_bytes += _accumulate_tensor_bytes(p_state, seen_total, state_dtypes)
            if id(p) in expert_param_ids:
                expert_bytes += _accumulate_tensor_bytes(p_state, seen_exp)
        base_opt = getattr(opt, "base_optimizer", None)
        if base_opt is not None and hasattr(base_opt, "state"):
            for p, p_state in base_opt.state.items():
                total_bytes += _accumulate_tensor_bytes(p_state, seen_total, state_dtypes)
                if id(p) in expert_param_ids:
                    expert_bytes += _accumulate_tensor_bytes(p_state, seen_exp)
        muon_opt = getattr(opt, "muon_optimizer", None)
        if muon_opt is not None and hasattr(muon_opt, "state"):
            for p, p_state in muon_opt.state.items():
                total_bytes += _accumulate_tensor_bytes(p_state, seen_total, state_dtypes)
                if id(p) in expert_param_ids:
                    expert_bytes += _accumulate_tensor_bytes(p_state, seen_exp)
    else:
        total_bytes = _accumulate_tensor_bytes(opt.state_dict(), seen_total, state_dtypes)

    denom_tot = float(max(1, total_params))
    return {
        "total_params": int(total_params),
        "expert_params": int(expert_params),
        "weight_bytes": int(weight_bytes),
        "weight_mb": round(float(weight_bytes) / (1024.0 * 1024.0), 3),
        "weight_bytes_per_param": round(float(weight_bytes) / denom_tot, 4),
        "weight_bytes_by_dtype": weight_dtypes,
        "total_state_bytes": int(total_bytes),
        "total_state_mb": round(float(total_bytes) / (1024.0 * 1024.0), 3),
        "total_bytes_per_param": round(float(total_bytes) / denom_tot, 4),
        "state_bytes_by_dtype": state_dtypes,
        "total_weight_plus_state_bytes_per_param": round(float(weight_bytes + total_bytes) / denom_tot, 4),
        "expert_state_bytes": int(expert_bytes),
        "expert_state_mb": round(float(expert_bytes) / (1024.0 * 1024.0), 3),
        "expert_bytes_per_param": round(float(expert_bytes) / float(max(1, expert_params)), 4),
    }


# ---------------------------------------------------------------------------
# Workload Builder & Optimizer Factory
# ---------------------------------------------------------------------------


def build_moe_workload(scale: str, vocab_size: int = 32000) -> TriuneTransformer:
    """Build Paper-1 MoE benchmark model (`tiny` for CPU tests, `moe75m` for 90.79M/75.8M Paper 1 scale)."""
    key = str(scale).strip().lower()
    if key == "tiny":
        return TriuneTransformer(
            vocab_size=int(vocab_size),
            hidden_dim=64,
            num_layers=4,
            num_heads=4,
            head_dim=16,
            num_experts=4,
            router_prefix_layers=1,
            reflex_exit_layer=2,
            limbic_exit_layer=3,
            use_fp4=False,
            use_fp8=False,
        )
    if key == "moe75m":
        return TriuneTransformer(
            vocab_size=int(vocab_size),
            hidden_dim=384,
            num_layers=8,
            num_heads=6,
            head_dim=64,
            num_experts=4,
            router_prefix_layers=1,
            reflex_exit_layer=2,
            limbic_exit_layer=5,
            use_fp4=False,
            use_fp8=False,
        )
    if key == "moe200m":
        return TriuneTransformer(
            vocab_size=int(vocab_size),
            hidden_dim=768,
            num_layers=12,
            num_heads=12,
            head_dim=64,
            num_experts=8,
            router_prefix_layers=1,
            reflex_exit_layer=3,
            limbic_exit_layer=8,
            use_fp4=False,
            use_fp8=False,
        )
    if key == "mixtral_tiny":
        return VanillaMixtralMoE(
            vocab_size=int(vocab_size),
            hidden_dim=64,
            num_layers=2,
            num_heads=2,
            head_dim=32,
            num_experts=4,
            top_k=2,
        )
    if key == "mixtral_moe30m":
        return VanillaMixtralMoE(
            vocab_size=int(vocab_size),
            hidden_dim=256,
            num_layers=6,
            num_heads=4,
            head_dim=64,
            num_experts=8,
            top_k=2,
        )
    if key == "mixtral_moe100m":
        return VanillaMixtralMoE(
            vocab_size=int(vocab_size),
            hidden_dim=384,
            num_layers=8,
            num_heads=6,
            head_dim=64,
            num_experts=8,
            top_k=2,
        )
    if key == "dense_llama100m":
        dense_model = VanillaDenseTransformer(
            vocab_size=int(vocab_size),
            hidden_dim=384,
            num_layers=8,
            num_heads=6,
            head_dim=64,
            ffn_hidden_dim=4608,
        )
        attach_centroid_hooks(dense_model, num_dirs=4)
        return dense_model
    if key in ("hf_mixtral_tiny", "hf_mixtral_200m"):
        from transformers import MixtralConfig, MixtralForCausalLM

        if key == "hf_mixtral_tiny":
            cfg = MixtralConfig(
                vocab_size=int(vocab_size),
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                num_local_experts=4,
                num_experts_per_tok=2,
                max_position_embeddings=512,
            )
        else:
            cfg = MixtralConfig(
                vocab_size=int(vocab_size),
                hidden_size=384,
                intermediate_size=1536,
                num_hidden_layers=8,
                num_attention_heads=6,
                num_key_value_heads=2,
                num_local_experts=8,
                num_experts_per_tok=2,
                max_position_embeddings=1024,
            )
        hf_model = MixtralForCausalLM(cfg)
        attach_centroid_hooks(hf_model, num_dirs=4)
        return hf_model
    raise ValueError(
        f"Unsupported scale {scale!r}; expected 'tiny', 'moe75m', 'moe200m', "
        "'mixtral_tiny', 'mixtral_moe100m', 'dense_llama100m', 'hf_mixtral_tiny', or 'hf_mixtral_200m'"
    )


class VanillaCausalAttention(nn.Module):
    """Standard causal multi-head self-attention with RoPE (zero GLA / custom architecture)."""

    def __init__(self, hidden_dim: int, num_heads: int, head_dim: int) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.q_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_dim, bias=False)
        self.rope = RotaryEmbedding(head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rope(s, x.device)
        q, k = apply_rotary(q, k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, s, -1))


class VanillaMixtralBlock(nn.Module):
    """Standard Mixtral-style pre-RMSNorm Transformer block (causal SDPA + Top-k SwiGLU MoE)."""

    def __init__(self, hidden_dim: int, num_heads: int, head_dim: int, num_experts: int, top_k: int = 2) -> None:
        super().__init__()
        self.norm1 = RMSNorm(hidden_dim)
        self.attn = VanillaCausalAttention(hidden_dim, num_heads, head_dim)
        self.norm2 = RMSNorm(hidden_dim)
        self.ffn = MoE_FFN(
            dim=hidden_dim,
            num_experts=num_experts,
            top_k=top_k,
            use_fp4=False,
            use_fp8=False,
            shared_expert=False,
            use_swiglu=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class VanillaMixtralMoE(nn.Module):
    """Architecture-agnostic Mixtral-style Sparse MoE Transformer for Paper 1 generalization benchmarks."""

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 512,
        num_layers: int = 12,
        num_heads: int = 8,
        head_dim: int = 64,
        num_experts: int = 8,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        self.token_embed = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList(
            [
                VanillaMixtralBlock(hidden_dim, num_heads, head_dim, num_experts, top_k=top_k)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(hidden_dim)
        self.final_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.token_embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.final_head(self.final_norm(h))


class _DenseSwiGLULayer(nn.Module):
    """Standard Llama-style dense SwiGLU FFN (100% of tokens pass through)."""

    def __init__(self, hidden_dim: int, ffn_hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, ffn_hidden_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, ffn_hidden_dim, bias=False)
        self.down_proj = nn.Linear(ffn_hidden_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class VanillaDenseFFN(nn.Module):
    """Dense SwiGLU wrapper exposing `experts = ModuleList([ffn])` for uniform optimizer partition."""

    def __init__(self, hidden_dim: int, ffn_hidden_dim: int) -> None:
        super().__init__()
        self.experts = nn.ModuleList([_DenseSwiGLULayer(hidden_dim, ffn_hidden_dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.experts[0](x)


class VanillaDenseBlock(nn.Module):
    """Standard Llama-style Dense Transformer block matched to VanillaMixtralBlock active FLOPs."""

    def __init__(self, hidden_dim: int, num_heads: int, head_dim: int, ffn_hidden_dim: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(hidden_dim)
        self.attn = VanillaCausalAttention(hidden_dim, num_heads, head_dim)
        self.norm2 = RMSNorm(hidden_dim)
        self.ffn = VanillaDenseFFN(hidden_dim, ffn_hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class VanillaDenseTransformer(nn.Module):
    """Matched Dense Llama-style Transformer control for Dense-vs-MoE ablation in Paper 1."""

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 384,
        num_layers: int = 8,
        num_heads: int = 6,
        head_dim: int = 64,
        ffn_hidden_dim: int = 4608,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        self.token_embed = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList(
            [
                VanillaDenseBlock(hidden_dim, num_heads, head_dim, ffn_hidden_dim)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(hidden_dim)
        self.final_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.token_embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.final_head(self.final_norm(h))


def _get_bnb_adamw8bit() -> Optional[Any]:
    try:
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit
    except Exception:
        return None


def make_optimizer(
    opt_name: str,
    model: nn.Module,
    *,
    lr: float,
    rank: int = 16,
    weight_precision: str = "fp32_master",
    device: torch.device = torch.device("cpu"),
) -> Optional[Any]:
    name = str(opt_name).strip().lower()
    use_bf16_sr = str(weight_precision).strip().lower() == "bf16_sr"
    hp = DEFAULT_OPT_HYPERPARAMS.get(name, {})
    wd = float(hp.get("weight_decay", 0.01))
    params = [p for p in model.parameters() if p.requires_grad]

    if name == "adamw":
        if use_bf16_sr:
            return BF16SRAdamW(params, lr=lr, weight_decay=wd, use_bf16_sr=True)
        if device.type == "cuda":
            try:
                return torch.optim.AdamW(params, lr=lr, weight_decay=wd, fused=True)
            except Exception:
                pass
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "adamw_8bit":
        cls = _get_bnb_adamw8bit()
        if cls is None or device.type != "cuda":
            return None
        return cls(params, lr=lr, weight_decay=wd)
    if name == "muon_adamw":
        return MuonAdamWBaseline(
            model,
            lr=lr,
            muon_lr_ratio=float(hp.get("muon_lr_ratio", 20.0)),
            weight_decay=wd,
            use_8bit_base=False,
            use_bf16_sr=use_bf16_sr,
        )
    if name == "muon_adamw_8bit":
        if _get_bnb_adamw8bit() is None or device.type != "cuda":
            return None
        return MuonAdamWBaseline(
            model,
            lr=lr,
            muon_lr_ratio=float(hp.get("muon_lr_ratio", 20.0)),
            weight_decay=wd,
            use_8bit_base=True,
            use_bf16_sr=use_bf16_sr,
        )
    if name == "lion":
        return LionOptimizer(
            params,
            lr=lr,
            betas=tuple(hp.get("betas", (0.9, 0.99))),
            weight_decay=wd,
            use_bf16_sr=use_bf16_sr,
        )
    if name == "adafactor":
        if not use_bf16_sr and hasattr(torch.optim, "Adafactor"):
            return torch.optim.Adafactor(params, lr=lr, weight_decay=wd)
        return AdafactorOptimizer(params, lr=lr, weight_decay=wd, use_bf16_sr=use_bf16_sr)
    if name == "galore_r16":
        return GaLoreExpertOptimizer(
            model,
            lr=lr,
            rank=rank,
            update_proj_gap=int(hp.get("update_proj_gap", 20)),
            scale=float(hp.get("scale", 0.25)),
            weight_decay=wd,
            use_bf16_sr=use_bf16_sr,
        )
    if name == "fira_r16":
        return FiraExpertOptimizer(
            model,
            lr=lr,
            rank=rank,
            update_proj_gap=int(hp.get("update_proj_gap", 20)),
            scale=float(hp.get("scale", 1.0)),
            limiter_gamma=float(hp.get("limiter_gamma", 1.01)),
            weight_decay=wd,
            use_bf16_sr=use_bf16_sr,
        )
    if name in ("apollo_r16", "apollo_all2d_r16", "apollo_muon_r16"):
        is_muon_ap = name == "apollo_muon_r16"
        return ApolloExpertOptimizer(
            model,
            lr=lr,
            rank=rank,
            update_proj_gap=int(hp.get("update_proj_gap", 200)),
            scale=float(hp.get("scale", 1.0)),
            weight_decay=wd,
            use_bf16_sr=use_bf16_sr,
            use_8bit_base=(is_muon_ap and device.type == "cuda"),
            compress_all_hidden_2d=(name == "apollo_all2d_r16"),
            use_muon=is_muon_ap,
            muon_lr_ratio=float(hp.get("muon_lr_ratio", 20.0)),
        )
    if name in (
        "centroid_steer",
        "centroid_steer_v2",
        "centroid_steer_tail",
        "centroid_steer_tail_r32",
        "centroid_random_tail",
        "centroid_no_muon_tail",
        "centroid_pure",
        "centroid_pure_random",
        "aksa_v2_kc4",
        "aksa_v2_random_kc4",
        "aksa_v2_random_tau20_kc4",
        "aksa_v2_muon_kc4",
        "aksa_nocore_kc4",
        "aksa_nocore_random_kc4",
        "aksa_nocore_muon_kc4",
        "tail_only_0byte",
        "centroid_random_subspace",
        "centroid_nosteer",
        "centroid_no_muon",
    ):
        cs_hp = DEFAULT_OPT_HYPERPARAMS.get(name, DEFAULT_OPT_HYPERPARAMS.get("centroid_steer", {}))
        is_pure = name in (
            "centroid_pure",
            "centroid_pure_random",
            "aksa_v2_kc4",
            "aksa_v2_random_kc4",
            "aksa_v2_random_tau20_kc4",
            "aksa_nocore_kc4",
            "aksa_nocore_random_kc4",
            "tail_only_0byte",
        )
        use_core = name not in (
            "aksa_v2_kc4",
            "aksa_v2_random_kc4",
            "aksa_v2_random_tau20_kc4",
            "aksa_v2_muon_kc4",
            "aksa_nocore_kc4",
            "aksa_nocore_random_kc4",
            "aksa_nocore_muon_kc4",
            "tail_only_0byte",
        )
        steer_mode = (
            "random_same_mem"
            if name
            in (
                "centroid_random_subspace",
                "centroid_random_tail",
                "centroid_pure_random",
                "aksa_v2_random_kc4",
                "aksa_v2_random_tau20_kc4",
                "aksa_nocore_random_kc4",
            )
            else "upgraded"
        )
        steer_scale = 0.0 if name in ("centroid_nosteer", "tail_only_0byte") else 1.0
        use_muon = name not in (
            "centroid_no_muon",
            "centroid_no_muon_tail",
            "centroid_pure",
            "centroid_pure_random",
            "aksa_v2_kc4",
            "aksa_v2_random_kc4",
            "aksa_v2_random_tau20_kc4",
            "aksa_nocore_kc4",
            "aksa_nocore_random_kc4",
            "tail_only_0byte",
        )
        is_v2 = name == "centroid_steer_v2"
        eff_rank = int(cs_hp.get("rank_override", rank))
        betas_t = tuple(cs_hp.get("betas", (0.9, 0.999)))
        wd_val = float(cs_hp.get("weight_decay", 0.01))
        return CentroidSteerOptimizer(
            model,
            lr=lr,
            expert_lr=float(lr) * float(cs_hp.get("expert_lr_ratio", 1.0)),
            betas=betas_t,
            expert_betas=betas_t,
            rank=eff_rank,
            weight_decay=wd_val,
            expert_wd=wd_val,
            steer_mode=steer_mode,
            steer_scale=steer_scale,
            steer_update_gap=int(cs_hp.get("steer_update_gap", 2)),
            update_gap=int(cs_hp.get("update_gap", 200)),
            use_muon=use_muon,
            muon_lr=float(lr) * float(cs_hp.get("muon_lr_ratio", 20.0)),
            use_triangular_core=True,
            use_core=use_core,
            tail_mode=str(cs_hp.get("tail_mode", "scalar")),
            attach_dense_hooks=bool(cs_hp.get("attach_dense_hooks", False)),
            use_8bit_base=(device.type == "cuda" and not is_pure),
            surprise_orth_blend=(name != "centroid_nosteer"),
            adaptive_subspace_refresh=is_v2,
            energy_threshold=0.50,
            min_subspace_gap=5,
            max_subspace_gap=40,
            perp_rms_match=is_v2,
            use_rms_steer=is_v2,
            tail_scale=float(cs_hp.get("tail_scale", 0.0)),
            transport_drift_clip=1.0,
        )
    raise ValueError(f"Unknown optimizer {opt_name!r}")


def _triune_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = model(x)
    if hasattr(out, "logits"):
        logits = out.logits
    else:
        logits = out[0] if isinstance(out, (tuple, list)) else out
    if logits.ndim == 3 and (hasattr(model, "final_head") or hasattr(model, "lm_head")):
        return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
    return chunked_cross_entropy_from_hidden(logits, model.final_head, y, chunk_size=512, force_chunked=True)


@torch.no_grad()
def _eval_triune(
    model: TriuneTransformer,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    amp_ctx: Any,
) -> float:
    was_train = model.training
    model.eval()
    vals: list[float] = []
    try:
        for xb, yb in val_batches:
            with amp_ctx():
                loss = _triune_loss(model, xb.to(device), yb.to(device))
            v = float(loss.detach().item())
            if not math.isfinite(v):
                return float("inf")
            vals.append(v)
    finally:
        model.train(was_train)
    return sum(vals) / len(vals) if vals else float("inf")


def _cosine_lr(step_idx: int, total_steps: int, peak_lr: float, warmup_frac: float = 0.10, min_ratio: float = 0.10) -> float:
    """Identical linear-warmup + cosine-decay schedule applied across every optimizer."""
    warmup = max(1, int(round(float(total_steps) * float(warmup_frac))))
    if step_idx <= warmup:
        return float(peak_lr) * (float(step_idx) / float(warmup))
    prog = float(step_idx - warmup) / float(max(1, total_steps - warmup))
    prog = min(1.0, max(0.0, prog))
    cos_scale = float(min_ratio) + 0.5 * (1.0 - float(min_ratio)) * (1.0 + math.cos(math.pi * prog))
    return float(peak_lr) * cos_scale


def _apply_lr(opt: Any, cur_lr: float) -> None:
    if hasattr(opt, "set_lr"):
        opt.set_lr(float(cur_lr))
    elif hasattr(opt, "param_groups"):
        for pg in opt.param_groups:
            pg["lr"] = float(cur_lr)
        base_opt = getattr(opt, "base_optimizer", None)
        if base_opt is not None and hasattr(base_opt, "param_groups"):
            for pg in base_opt.param_groups:
                pg["lr"] = float(cur_lr)


def _train_single_run(
    opt_name: str,
    *,
    scale: str,
    vocab_size: int,
    lr: float,
    rank: int,
    weight_precision: str,
    train_batches: list[tuple[torch.Tensor, torch.Tensor]],
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    seed: int,
    grad_accum: int = 1,
) -> Optional[dict[str, Any]]:
    torch.manual_seed(seed)
    random.seed(seed)
    model = build_moe_workload(scale=scale, vocab_size=vocab_size)
    if str(weight_precision).strip().lower() == "bf16_sr":
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device=device, dtype=torch.float32)

    opt = make_optimizer(opt_name, model, lr=lr, rank=rank, weight_precision=weight_precision, device=device)
    if opt is None:
        del model
        return None

    amp_ctx = build_precision_context(use_fp4=False, device=device) if device.type == "cuda" else contextlib.nullcontext
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    init_val = _eval_triune(model, val_batches, device, amp_ctx)
    t0 = time.perf_counter()
    model.train()
    diverged = False
    tokens = 0
    # Balance is model behavior, not a privilege of a specific optimizer.
    # step_bias consumes and clears pending counts; a second flush is a no-op.
    routers = [mod for mod in model.modules() if hasattr(mod, "step_bias")]
    ga = max(1, int(grad_accum))
    n_steps = max(1, len(train_batches) // ga)
    for step_idx in range(1, n_steps + 1):
        cur_lr = _cosine_lr(step_idx, n_steps, peak_lr=float(lr))
        _apply_lr(opt, cur_lr)
        opt.zero_grad(set_to_none=True)
        for micro_i in range(ga):
            xb, yb = train_batches[(step_idx - 1) * ga + micro_i]
            with amp_ctx():
                loss = _triune_loss(model, xb.to(device), yb.to(device)) / float(ga)
            if not math.isfinite(float(loss.detach().item())):
                diverged = True
                break
            loss.backward()
            tokens += xb.numel()
        if diverged:
            break
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        for router in routers:
            router.step_bias()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = max(1e-6, time.perf_counter() - t0)
    final_val = float("inf") if diverged else _eval_triune(model, val_batches, device, amp_ctx)
    diverged = diverged or not math.isfinite(final_val)
    mem_stats = measure_optimizer_state_bytes(opt, model)
    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
        if device.type == "cuda"
        else 0.0
    )
    res = {
        "optimizer": opt_name,
        "seed": int(seed),
        "lr": float(lr),
        "init_val_loss": round(float(init_val), 5) if math.isfinite(init_val) else None,
        "final_val_loss": (round(float(final_val), 5) if math.isfinite(final_val) else None),
        "diverged": bool(diverged),
        "tokens_trained": tokens,
        "tok_per_s": round(float(tokens) / elapsed_s, 1),
        "elapsed_s": round(float(elapsed_s), 3),
        "peak_vram_mb": peak_vram_mb,
        "memory": mem_stats,
    }
    routers.clear()
    del opt, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


# Two-sided 95% Student-t critical values by degrees of freedom (df = n - 1)
_T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def paired_t_stat(xs: list[float], ys: list[float]) -> dict[str, Any]:
    """Paired summary comparing xs (CentroidSteer) vs ys (baseline); negative delta = CentroidSteer wins."""
    diffs = [float(x) - float(y) for x, y in zip(xs, ys)]
    n = len(diffs)
    mean_d = sum(diffs) / max(1, n)
    std_d = statistics.stdev(diffs) if n >= 2 else 0.0
    se = (std_d / math.sqrt(n)) if n >= 2 else 0.0
    t_stat = (mean_d / se) if (n >= 2 and se > 1e-12) else 0.0
    t_crit = _T_CRIT_95.get(max(1, n - 1), 1.96)
    half_ci = t_crit * se
    wins = sum(1 for d in diffs if d < 0.0)
    return {
        "n_seeds": n,
        "mean_delta_cs_minus_base": round(mean_d, 5),
        "std_delta": round(std_d, 5),
        "ci95_low": round(mean_d - half_ci, 5),
        "ci95_high": round(mean_d + half_ci, 5),
        "t_stat": round(t_stat, 4),
        "cs_wins": f"{wins}/{n}",
    }


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def extended_boundary_grids(report: dict[str, Any]) -> dict[str, list[float]]:
    """Retest boundary winners on the original grid plus two outward steps."""
    grids = {}
    for name, flagged in report["grid_boundary_warnings"].items():
        if not flagged:
            continue
        grid = sorted({float(row["lr"]) for row in report["lr_sweep"][name]})
        winner = float(report["best_lrs"][name])
        if winner == grid[-1]:
            grids[name] = grid + [winner * 1.5, winner * 2.0]
        elif winner == grid[0]:
            grids[name] = [winner * 0.5, winner / 1.5] + grid
        else:
            raise ValueError(f"Inconsistent grid boundary for {name}")
    return grids


def run_optimizer_lr_sweep(
    *,
    scale: str = "tiny",
    optimizers: list[str] | tuple[str, ...] = ("adamw", "muon_adamw", "lion", "adafactor", "galore_r16", "centroid_steer"),
    lr_grids: Optional[dict[str, list[float]]] = None,
    sweep_steps: int = 10,
    eval_steps: int = 20,
    seeds: list[int] | tuple[int, ...] = (42, 1337, 2026, 777, 1024),
    batch_size: int = 2,
    seq_len: int = 64,
    vocab_size: int = 256,
    rank: int = 16,
    weight_precision: str = "fp32_master",
    shard_dirs: str = "",
    allow_synthetic_fallback: bool = True,
    device: torch.device = torch.device("cpu"),
    progress_path: Optional[Path] = None,
    val_batches_count: int = 32,
    grad_accum: int = 1,
) -> dict[str, Any]:
    """Run fair per-optimizer LR grid search followed by multi-seed evaluation on disjoint val splits."""
    grids = dict(DEFAULT_LR_GRIDS)
    if lr_grids:
        grids.update(lr_grids)

    # Synthetic fallback uses torch.randint, not the sampler's Python RNG.
    if allow_synthetic_fallback:
        torch.manual_seed(int(seeds[0]))
    val_reserve = max(131072, int(val_batches_count) * int(batch_size) * int(seq_len) * 4)
    sweep_sampler = _DomainBalancedShardSampler(
        shard_dirs,
        seq_len=int(seq_len),
        vocab_size=int(vocab_size),
        seed=int(seeds[0]),
        allow_synthetic_fallback=bool(allow_synthetic_fallback),
        val_reserve_tokens=val_reserve,
    )
    ga = max(1, int(grad_accum))
    sweep_batches = [
        sweep_sampler.sample_batch(int(batch_size), device=torch.device("cpu")) for _ in range(max(1, int(sweep_steps)) * ga)
    ]
    # Strictly disjoint, non-overlapping tail halves for Stage A (LR selection) vs Stage B (unbiased test eval)
    sweep_val_batches = sweep_sampler.sample_val_batches(
        max(4, int(val_batches_count) // 2),
        int(batch_size),
        device=torch.device("cpu"),
        seed=int(seeds[0]) + 777,
        split="sweep",
    )
    eval_val_batches = sweep_sampler.sample_val_batches(
        max(4, int(val_batches_count)),
        int(batch_size),
        device=torch.device("cpu"),
        seed=int(seeds[0]) + 99999,
        split="eval",
    )

    # Distinct data order AND initial weights per seed, identical across optimizers on the same seed
    eval_batches_by_seed: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for s in seeds:
        s_sampler = _DomainBalancedShardSampler(
            shard_dirs,
            seq_len=int(seq_len),
            vocab_size=int(vocab_size),
            seed=int(s) + 10000,
            allow_synthetic_fallback=bool(allow_synthetic_fallback),
            val_reserve_tokens=val_reserve,
        )
        eval_batches_by_seed[int(s)] = [
            s_sampler.sample_batch(int(batch_size), device=torch.device("cpu")) for _ in range(max(1, int(eval_steps)) * ga)
        ]

    # Audit exact parameter tier partition once on CPU
    audit_model = build_moe_workload(scale=scale, vocab_size=vocab_size)
    partition_audit = partition_triune_params(audit_model)["audit"]
    del audit_model

    report: dict[str, Any] = {
        "scale": scale,
        "weight_precision": str(weight_precision),
        "sweep_steps": int(sweep_steps),
        "eval_steps": int(eval_steps),
        "schedule": "linear_warmup_10pct_cosine_decay_10pct",
        "grad_clip_norm": 1.0,
        "disjoint_val_splits": True,
        "hyperparams": {opt: DEFAULT_OPT_HYPERPARAMS.get(opt, {}) for opt in optimizers},
        "partition_audit": partition_audit,
        "batch_size": int(batch_size),
        "grad_accum": int(ga),
        "seq_len": int(seq_len),
        "tokens_per_eval_run": int(eval_steps) * int(batch_size) * int(ga) * int(seq_len),
        "sweep_val_tokens": sum(int(x.numel()) for x, _ in sweep_val_batches),
        "eval_val_tokens": sum(int(x.numel()) for x, _ in eval_val_batches),
        "val_reserve_tokens": int(val_reserve),
        "seeds": [int(s) for s in seeds],
        "rank": int(rank),
        "device": str(device),
        "lr_sweep": {},
        "best_lrs": {},
        "grid_boundary_warnings": {},
        "multi_seed": {},
        "paired_vs_centroid_steer": {},
    }

    trials = {}
    if progress_path is not None:
        # Hash the actual CPU batches so changed shards cannot mix results.
        digest = hashlib.sha256()
        for batches in (sweep_batches, sweep_val_batches, eval_val_batches, *eval_batches_by_seed.values()):
            for x, y in batches:
                for tensor in (x, y):
                    digest.update(tensor.contiguous().numpy().tobytes())
        config = dict(report, grids=grids, vocab_size=vocab_size, batches=digest.hexdigest(), version=1)
        signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        if progress_path.exists():
            saved = json.loads(progress_path.read_text(encoding="utf-8"))
            if saved["signature"] != signature:
                raise ValueError(f"Incompatible sweep settings or data; choose another output: {progress_path}")
            trials = saved["trials"]
            print(f"[OptSweep] Restored {len(trials)} completed trials", flush=True)

    def trial(phase, name, **kwargs):
        if progress_path is None:
            return _train_single_run(name, **kwargs)
        key = f"{phase}/{name}/{kwargs['lr']}/{kwargs['seed']}"
        if key not in trials:
            result = _train_single_run(name, **kwargs)
            if result is None:
                return None
            trials[key] = result
            atomic_json(progress_path, {"signature": signature, "trials": trials})
            print(f"[OptSweep] Saved trial {len(trials)}: {key} ({result['elapsed_s']}s)", flush=True)
        return trials[key]

    # Stage A: Independent LR grid sweep per optimizer on sweep_val_batches
    for opt_name in optimizers:
        grid = sorted(float(x) for x in grids.get(opt_name, [1e-4, 3e-4, 1e-3]))
        sweep_rows: list[dict[str, Any]] = []
        best_lr: Optional[float] = None
        best_val = float("inf")
        for lr in grid:
            row = trial("sweep",
                opt_name,
                scale=scale,
                vocab_size=vocab_size,
                lr=float(lr),
                rank=rank,
                weight_precision=weight_precision,
                train_batches=sweep_batches,
                val_batches=sweep_val_batches,
                device=device,
                seed=int(seeds[0]),
                grad_accum=ga,
            )
            if row is None:
                sweep_rows.append({"lr": float(lr), "skipped": True})
                break
            sweep_rows.append(
                {
                    "lr": float(lr),
                    "final_val_loss": row["final_val_loss"],
                    "diverged": row["diverged"],
                    "tokens_trained": row["tokens_trained"],
                }
            )
            if row["final_val_loss"] is not None and float(row["final_val_loss"]) < best_val:
                best_val = float(row["final_val_loss"])
                best_lr = float(lr)
        report["lr_sweep"][opt_name] = sweep_rows
        if best_lr is not None:
            report["best_lrs"][opt_name] = best_lr
            hit_edge = len(grid) >= 3 and (best_lr == grid[0] or best_lr == grid[-1])
            report["grid_boundary_warnings"][opt_name] = bool(hit_edge)
            if hit_edge:
                print(
                    f"[OptSweep WARN] {opt_name} winning lr={best_lr:.1e} hit grid edge ({grid[0]:.1e}..{grid[-1]:.1e}); extend grid before publishing!",
                    flush=True,
                )

    # Stage B: Multi-seed evaluation on DISJOINT eval_val_batches (varying init weights + data order per seed)
    for opt_name, best_lr in report["best_lrs"].items():
        seed_runs: list[dict[str, Any]] = []
        for s in seeds:
            run = trial("eval",
                opt_name,
                scale=scale,
                vocab_size=vocab_size,
                lr=float(best_lr),
                rank=rank,
                weight_precision=weight_precision,
                train_batches=eval_batches_by_seed[int(s)],
                val_batches=eval_val_batches,
                device=device,
                seed=int(s),
                grad_accum=ga,
            )
            if run is not None:
                seed_runs.append(run)
        valid_vals = [float(r["final_val_loss"]) for r in seed_runs if r["final_val_loss"] is not None]
        if not valid_vals:
            report["multi_seed"][opt_name] = {
                "best_lr": float(best_lr), "val_loss_mean": None, "val_loss_std": None,
                "per_seed_val_loss": [], "runs": seed_runs, "status": "no_valid_runs",
            }
            print(f"[OptSweep {opt_name}] no valid evaluation runs", flush=True)
            continue
        mean_val = sum(valid_vals) / len(valid_vals)
        std_val = statistics.stdev(valid_vals) if len(valid_vals) >= 2 else 0.0
        mem_ref = seed_runs[0]["memory"] if seed_runs else {}
        report["multi_seed"][opt_name] = {
            "best_lr": float(best_lr),
            "val_loss_mean": round(mean_val, 5),
            "val_loss_std": round(std_val, 5),
            "per_seed_val_loss": valid_vals,
            "tok_per_s_mean": round(sum(r["tok_per_s"] for r in seed_runs) / max(1, len(seed_runs)), 1),
            "peak_vram_mb_max": max((r["peak_vram_mb"] for r in seed_runs), default=0.0),
            "memory": mem_ref,
            "runs": seed_runs,
        }
        print(
            f"[OptSweep {opt_name:14s}] best_lr={best_lr:.1e} val={mean_val:.4f}+/-{std_val:.4f} "
            f"exp_B/p={mem_ref.get('expert_bytes_per_param', 0.0):.4f} "
            f"tot_B/p={mem_ref.get('total_bytes_per_param', 0.0):.4f}",
            flush=True,
        )

    # Paired comparison of primary Aksa/CentroidSteer variant vs every baseline
    primary_key = next(
        (k for k in ("aksa_v2_kc4", "aksa_nocore_kc4", "centroid_steer") if k in report["multi_seed"]),
        None,
    )
    if primary_key is not None:
        cs_vals = {
            r["seed"]: r["final_val_loss"]
            for r in report["multi_seed"][primary_key]["runs"]
            if r["final_val_loss"] is not None
        }
        for opt_name, entry in report["multi_seed"].items():
            if opt_name == primary_key:
                continue
            b_vals = {r["seed"]: r["final_val_loss"] for r in entry["runs"] if r["final_val_loss"] is not None}
            common = sorted(cs_vals.keys() & b_vals.keys())
            if common:
                report["paired_vs_centroid_steer"][opt_name] = {
                    **paired_t_stat([cs_vals[s] for s in common], [b_vals[s] for s in common]),
                    "reference": primary_key,
                    "paired_seeds": common,
                }

    return report


def main() -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Fair LR-Swept Memory-Matched Optimizer Benchmark (Paper 1).")
    parser.add_argument(
        "--scale",
        type=str,
        choices=["tiny", "moe75m", "moe200m", "mixtral_tiny", "mixtral_moe30m", "mixtral_moe100m", "dense_llama100m", "hf_mixtral_tiny", "hf_mixtral_200m"],
        default="moe75m",
    )
    parser.add_argument(
        "--optimizers",
        type=str,
        default="adamw,adamw_8bit,muon_adamw,lion,adafactor,galore_r16,centroid_steer",
    )
    parser.add_argument("--sweep_steps", type=int, default=500, help="Match eval_steps for paper-grade horizon-aligned LR selection")
    parser.add_argument("--eval_steps", type=int, default=1000)
    parser.add_argument("--seeds", type=str, default="42,1337,2026,777,1024")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation microsteps per optimizer step")
    parser.add_argument("--val_batches", type=int, default=32, help="Number of held-out validation batches (32x8x512 = 131,072 tokens)")
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument(
        "--weight_precision",
        type=str,
        choices=["fp32_master", "bf16_sr"],
        default="fp32_master",
        help="Fair weight rounding mode: fp32_master (FP32 weights + BF16 autocast) or bf16_sr (pure BF16 + stochastic rounding for ALL optimizers)",
    )
    parser.add_argument("--shard_dirs", type=str, default="data/junkie_v2_shards/junkie_stage1:1.0")
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--allow_synthetic_fallback", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output_json", type=Path, default=Path("benchmarks/optimizer_lr_sweep_results.json"))
    parser.add_argument("--resume_trials", action="store_true", help="Save and reuse completed trials beside the report")
    parser.add_argument(
        "--expanded_lr_grid",
        action="store_true",
        help="Use wider LR grids up to 8e-3 (4e-3 Lion / 2e-2 Adafactor) to eliminate upper-boundary clipping",
    )
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cuda":
        set_turbo_mode(True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tok = load_tokenizer(args.tokenizer_path) if args.tokenizer_path.is_file() else None
    vocab_size = int(tok.get_vocab_size()) if (tok is not None and hasattr(tok, "get_vocab_size")) else 32000
    opt_list = [x.strip() for x in args.optimizers.split(",") if x.strip()]
    seed_list = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    progress = args.output_json.with_suffix(".progress.json") if args.resume_trials else None
    res = run_optimizer_lr_sweep(
        progress_path=progress,
        scale=args.scale,
        optimizers=opt_list,
        lr_grids=EXPANDED_LR_GRIDS if args.expanded_lr_grid else None,
        sweep_steps=int(args.sweep_steps),
        eval_steps=int(args.eval_steps),
        seeds=seed_list,
        batch_size=int(args.batch_size),
        seq_len=int(args.seq_len),
        vocab_size=vocab_size,
        rank=int(args.rank),
        weight_precision=str(args.weight_precision),
        shard_dirs=args.shard_dirs,
        allow_synthetic_fallback=bool(args.allow_synthetic_fallback),
        device=device,
        val_batches_count=int(args.val_batches),
        grad_accum=int(args.grad_accum),
    )
    atomic_json(args.output_json, res)
    print(f"Saved LR-swept optimizer benchmark -> {args.output_json}", flush=True)
    return res


if __name__ == "__main__":
    main()

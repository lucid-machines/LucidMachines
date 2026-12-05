from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from lucid_machines.model.norms import RMSNorm


@dataclass
class JEVRoutingResult:
    should_exit: torch.Tensor
    confidence: torch.Tensor
    distance: torch.Tensor


class JEVLatentPredictor(nn.Module):
    def __init__(
        self,
        dim: int,
        d_pred: Optional[int] = None,
        eps: float = 1e-6,
        bias: bool = False,
        normalize_output: bool = True,
        use_residual: bool = False,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")

        self.dim = dim
        self.d_pred = d_pred if d_pred is not None else max(1, dim // 2)
        self.eps = eps
        self.normalize_output = normalize_output
        self.use_residual = use_residual

        self.norm = RMSNorm(dim, eps=eps)
        self.w1 = nn.Linear(dim, self.d_pred, bias=bias)
        self.act = nn.GELU()
        self.w2 = nn.Linear(self.d_pred, dim, bias=bias)
        self.out_norm = RMSNorm(dim, eps=eps) if normalize_output else None

        self.down_proj = self.w1
        self.up_proj = self.w2
        self.in_norm = self.norm

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.w1.weight, a=math.sqrt(5))
        nn.init.normal_(self.w2.weight, mean=0.0, std=0.02)
        if self.w1.bias is not None:
            nn.init.zeros_(self.w1.bias)
        if self.w2.bias is not None:
            nn.init.zeros_(self.w2.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        orig_dtype = z.dtype
        z_norm = self.norm(z)
        h = self.act(self.w1(z_norm))
        z_pred = self.w2(h)

        if self.use_residual:
            z_pred = z_norm + z_pred

        if self.out_norm is not None:
            z_pred = self.out_norm(z_pred)

        return z_pred.to(orig_dtype)


class JEVObjective(nn.Module):
    def __init__(
        self,
        lambda_stp: float = 1.0,
        lambda_cov: float = 0.04,
        eps_tube: float = 0.1,
        eps_sim: float = 1e-8,
        stp_mode: str = "euclidean",
    ) -> None:
        super().__init__()
        self.lambda_stp = float(lambda_stp)
        self.lambda_cov = float(lambda_cov)
        self.eps_tube = float(eps_tube)
        self.eps_sim = float(eps_sim)
        if stp_mode not in ("geodesic", "euclidean", "stiefel"):
            raise ValueError(f"Unsupported stp_mode: {stp_mode}. Must be 'geodesic', 'euclidean', or 'stiefel'.")
        self.stp_mode = stp_mode

        self.last_sim_loss: Optional[float] = None
        self.last_stp_loss: Optional[float] = None
        self.last_cov_loss: Optional[float] = None
        self.last_total_loss: Optional[float] = None

    def compute_sim_loss(self, z_pred: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
        target_sg = z_target.detach().float()
        pred_f = z_pred.float()
        cos_sim = F.cosine_similarity(pred_f, target_sg, dim=-1, eps=self.eps_sim)
        return (1.0 - cos_sim).mean()

    def compute_stp_loss(self, z_pred: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
        target_sg = z_target.detach().float()
        pred_f = z_pred.float()

        if self.stp_mode == "geodesic":
            # Exact Riemannian geodesic distance on the unit sphere S^{D-1}:
            # d_M(z_p, z_t) = arccos(clamp(<z_p/||z_p||, z_t/||z_t||>, -1+eps, 1-eps))
            # Tube loss enforces: d_M^2 <= eps_tube^2 along Riemannian semantic trajectories
            p_unit = F.normalize(pred_f, p=2, dim=-1, eps=self.eps_sim)
            t_unit = F.normalize(target_sg, p=2, dim=-1, eps=self.eps_sim)
            cos_angle = torch.sum(p_unit * t_unit, dim=-1)
            cos_clamped = torch.clamp(cos_angle, -1.0 + 1e-7, 1.0 - 1e-7)
            geodesic_dist = torch.acos(cos_clamped)
            return torch.relu((geodesic_dist**2) - (self.eps_tube**2)).mean()

        elif self.stp_mode == "stiefel":
            # Grassmannian projection metric for subspace frames:
            # d_Gr^2 = r - Tr(Z_p^T Z_t Z_t^T Z_p)
            p_unit = F.normalize(pred_f, p=2, dim=-1, eps=self.eps_sim)
            t_unit = F.normalize(target_sg, p=2, dim=-1, eps=self.eps_sim)
            overlap = torch.sum(p_unit * t_unit, dim=-1) ** 2
            subspace_dist_sq = 1.0 - overlap
            return torch.relu(subspace_dist_sq - (self.eps_tube**2)).mean()

        else:
            # Euclidean tube distance: ||z_p - z_t||_2^2 <= eps_tube^2
            dist_sq = torch.sum((pred_f - target_sg) ** 2, dim=-1)
            return torch.relu(dist_sq - (self.eps_tube**2)).mean()

    def compute_cov_loss(self, z: torch.Tensor) -> torch.Tensor:
        z_flat = z.float().reshape(-1, z.size(-1))
        n_samples, dim = z_flat.shape
        if n_samples <= 1:
            return torch.zeros((), device=z.device, dtype=torch.float32, requires_grad=True)

        z_centered = z_flat - z_flat.mean(dim=0, keepdim=True)
        cov = (z_centered.T @ z_centered) / (n_samples - 1)
        cov_off_diag = cov - torch.diag(torch.diagonal(cov))
        return (cov_off_diag**2).sum() / dim

    def forward(
        self,
        z_pred: torch.Tensor,
        z_target: torch.Tensor,
        return_dict: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        l_sim = self.compute_sim_loss(z_pred, z_target)
        l_stp = self.compute_stp_loss(z_pred, z_target)
        l_cov = self.compute_cov_loss(z_pred)

        total_loss = l_sim + (self.lambda_stp * l_stp) + (self.lambda_cov * l_cov)

        self.last_sim_loss = float(l_sim.detach().item())
        self.last_stp_loss = float(l_stp.detach().item())
        self.last_cov_loss = float(l_cov.detach().item())
        self.last_total_loss = float(total_loss.detach().item())

        if return_dict:
            return total_loss, {
                "l_sim": l_sim,
                "l_stp": l_stp,
                "l_cov": l_cov,
                "total_loss": total_loss,
            }
        return total_loss


class JEVExitRouter(nn.Module):
    def __init__(
        self,
        dim: int,
        threshold: float = 0.85,
        distance_metric: str = "cosine",
        predictor: Optional[JEVLatentPredictor] = None,
        eps_tube: float = 0.1,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if distance_metric not in ("cosine", "euclidean", "geodesic", "stp_tube", "learned"):
            raise ValueError(f"Unsupported distance_metric: {distance_metric}")

        self.dim = dim
        self.threshold = float(threshold)
        self.distance_metric = distance_metric
        self.eps_tube = float(eps_tube)
        self.predictor = predictor

        self.gate = nn.Linear(dim, 1)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gate.bias)

    def compute_latent_distance(
        self,
        z: torch.Tensor,
        z_ref: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z_f = z.float()
        if z_ref is not None:
            ref_f = z_ref.float()
            if self.distance_metric == "cosine":
                cos_sim = F.cosine_similarity(z_f, ref_f, dim=-1, eps=1e-8)
                return (1.0 - cos_sim).clamp(min=0.0, max=2.0)
            elif self.distance_metric == "euclidean":
                return torch.norm(z_f - ref_f, p=2, dim=-1)
            elif self.distance_metric == "geodesic":
                cos_sim = F.cosine_similarity(z_f, ref_f, dim=-1, eps=1e-8).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
                return torch.arccos(cos_sim)
            elif self.distance_metric == "stp_tube":
                dist_sq = torch.sum((z_f - ref_f) ** 2, dim=-1)
                return torch.relu(dist_sq - (self.eps_tube**2))

        return F.softplus(self.gate(z)).squeeze(-1)

    def compute_latent_confidence(
        self,
        z: torch.Tensor,
        z_ref: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if z_ref is not None and self.distance_metric == "cosine":
            return F.cosine_similarity(z.float(), z_ref.float(), dim=-1, eps=1e-8).clamp(0.0, 1.0)
        elif z_ref is not None and self.distance_metric == "geodesic":
            d_geo = self.compute_latent_distance(z, z_ref)
            return (1.0 - (d_geo / math.pi)).clamp(0.0, 1.0)
        elif z_ref is not None and self.distance_metric in ("euclidean", "stp_tube"):
            return torch.exp(-self.compute_latent_distance(z, z_ref))

        return torch.sigmoid(self.gate(z)).squeeze(-1)

    def evaluate_latent_exit(
        self,
        z: torch.Tensor,
        z_target: Optional[torch.Tensor] = None,
        threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        thresh = float(threshold) if threshold is not None else self.threshold
        z_pred = self.predictor(z) if self.predictor is not None else z
        confidence = self.compute_latent_confidence(z_pred, z_target)
        return confidence >= thresh, confidence

    def forward(
        self,
        z: torch.Tensor,
        z_target: Optional[torch.Tensor] = None,
        threshold: Optional[float] = None,
    ) -> JEVRoutingResult:
        thresh = float(threshold) if threshold is not None else self.threshold
        z_pred = self.predictor(z) if self.predictor is not None else z
        distance = self.compute_latent_distance(z_pred, z_target)
        confidence = self.compute_latent_confidence(z_pred, z_target)
        return JEVRoutingResult(
            should_exit=confidence >= thresh,
            confidence=confidence,
            distance=distance,
        )


class EMALatentTargetEncoder(nn.Module):
    """Stop-gradient EMA latent encoder preventing representation collapse in JEV predictors."""

    def __init__(self, dim: int, momentum: float = 0.996, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.momentum = float(momentum)
        self.eps = float(eps)
        self.proj = nn.Linear(self.dim, self.dim, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(self.dim))
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update_from(self, source_linear: Optional[nn.Module] = None) -> None:
        if source_linear is None or not hasattr(source_linear, "weight"):
            return
        src_w = getattr(source_linear, "weight", None)
        if src_w is None:
            return
        m = self.momentum
        if src_w.shape == self.proj.weight.shape:
            target_w = src_w.detach().to(device=self.proj.weight.device, dtype=self.proj.weight.dtype)
        elif src_w.ndim == 1 and src_w.numel() == self.dim:
            target_w = torch.diag(
                src_w.detach().to(device=self.proj.weight.device, dtype=self.proj.weight.dtype)
            )
        else:
            return
        self.proj.weight.mul_(m).add_(target_w, alpha=1.0 - m)

    @torch.no_grad()
    def encode(self, h: torch.Tensor) -> torch.Tensor:
        z = F.linear(h.detach().float(), self.proj.weight.detach().float())
        z = z - z.mean(dim=-1, keepdim=True)
        return F.normalize(z, p=2, dim=-1, eps=self.eps).to(h.dtype)


class DualSignalHaltingGate(nn.Module):
    """Dual halting gate combining fixed-point state delta and stop-grad EMA latent surprise."""

    def __init__(
        self,
        dim: int,
        delta_threshold: float = 0.05,
        surprise_threshold: float = 0.15,
        predictor: Optional[JEVLatentPredictor] = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.delta_threshold = float(delta_threshold)
        self.surprise_threshold = float(surprise_threshold)
        self.predictor = predictor
        self.eps = float(eps)

    def evaluate(
        self,
        h_prev: torch.Tensor,
        h_curr: torch.Tensor,
        ema_target: Optional[EMALatentTargetEncoder] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (should_halt [B], rel_delta [B], surprise [B])."""
        hp_f = h_prev.detach().float()
        hc_f = h_curr.detach().float()
        # Reduce over sequence and hidden dims per batch row
        reduce_dims = tuple(range(1, hc_f.ndim))
        diff_norm = torch.linalg.vector_norm(hc_f - hp_f, dim=reduce_dims)
        curr_norm = torch.linalg.vector_norm(hc_f, dim=reduce_dims).clamp_min(self.eps)
        rel_delta = diff_norm / curr_norm

        if self.predictor is not None:
            z_pred = self.predictor(h_prev).detach().float()
        else:
            z_pred = hp_f
        if ema_target is not None:
            z_tgt = ema_target.encode(h_curr).float()
        else:
            z_tgt = F.normalize(hc_f, p=2, dim=-1, eps=self.eps)
        z_pred_u = F.normalize(z_pred, p=2, dim=-1, eps=self.eps)
        cos_sim = (z_pred_u * z_tgt).sum(dim=-1)
        if cos_sim.ndim > 1:
            cos_sim = cos_sim.mean(dim=tuple(range(1, cos_sim.ndim)))
        surprise = (1.0 - cos_sim).clamp(0.0, 2.0)

        should_halt = (rel_delta <= self.delta_threshold) & (surprise <= self.surprise_threshold)
        return should_halt, rel_delta, surprise


LatentPredictor = JEVLatentPredictor
JointEmbeddingObjective = JEVObjective
ContinuousLatentExitRouter = JEVExitRouter
TriuneLatentPredictor = JEVLatentPredictor
TriuneLatentObjective = JEVObjective
TriuneContinuousExitRouter = JEVExitRouter

__all__ = [
    "JEVLatentPredictor",
    "JEVObjective",
    "JEVExitRouter",
    "JEVRoutingResult",
    "EMALatentTargetEncoder",
    "DualSignalHaltingGate",
    "LatentPredictor",
    "JointEmbeddingObjective",
    "ContinuousLatentExitRouter",
    "TriuneLatentPredictor",
    "TriuneLatentObjective",
    "TriuneContinuousExitRouter",
]

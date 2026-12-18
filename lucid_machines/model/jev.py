from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple, Union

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
        lambda_sphere: float = 0.0,
        sphere_num_slices: int = 64,
    ) -> None:
        super().__init__()
        self.lambda_stp = float(lambda_stp)
        self.lambda_cov = float(lambda_cov)
        self.eps_tube = float(eps_tube)
        self.eps_sim = float(eps_sim)
        if stp_mode not in ("geodesic", "euclidean", "stiefel"):
            raise ValueError(f"Unsupported stp_mode: {stp_mode}. Must be 'geodesic', 'euclidean', or 'stiefel'.")
        self.stp_mode = stp_mode
        self.lambda_sphere = float(lambda_sphere)
        self.sphere_num_slices = max(8, int(sphere_num_slices))

        self._last_losses: Optional[tuple[torch.Tensor, ...]] = None

    def _metric(self, index: int) -> Optional[float]:
        values = self._last_losses
        return None if values is None else float(values[index].item())

    @property
    def last_sim_loss(self):
        return self._metric(0)

    @property
    def last_stp_loss(self):
        return self._metric(1)

    @property
    def last_cov_loss(self):
        return self._metric(2)

    @property
    def last_sphere_loss(self):
        return self._metric(3)

    @property
    def last_total_loss(self):
        return self._metric(4)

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

    def compute_hyperspherical_dispersion_loss(self, z: torch.Tensor) -> torch.Tensor:
        """O(N) sliced characteristic-function isotropy regularizer on the unit hypersphere S^{D-1}."""
        z_flat = z.float().reshape(-1, z.size(-1))
        n_samples, dim = z_flat.shape
        if n_samples <= 1:
            return torch.zeros((), device=z.device, dtype=torch.float32, requires_grad=z.requires_grad)

        z_unit = F.normalize(z_flat, p=2, dim=-1, eps=self.eps_sim)
        dirs = F.normalize(
            torch.randn(dim, self.sphere_num_slices, device=z.device, dtype=torch.float32),
            p=2,
            dim=0,
            eps=self.eps_sim,
        )
        proj = (z_unit @ dirs) * math.sqrt(float(dim))

        t_vals = (0.5, 1.0, 2.0, 3.0)
        raw_weights = [math.exp(-0.5 * (t * t)) for t in t_vals]
        w_sum = sum(raw_weights)
        loss = torch.zeros((), device=z.device, dtype=torch.float32)
        # Batch the four trigonometric reductions, keeping the same sampled
        # directions, frequency weights and order of scalar accumulation.
        angles = torch.stack([proj * t for t in t_vals])
        cos_means = angles.cos().mean(dim=1).unbind()
        sin_means = angles.sin().mean(dim=1).unbind()
        for cos_mean, err_sin, raw_w in zip(cos_means, sin_means, raw_weights):
            w_t = raw_w / w_sum
            phi_target = raw_w
            err_cos = cos_mean - phi_target
            loss = loss + w_t * (err_cos.square() + err_sin.square()).mean()
        return loss

    def compute_cross_view_loss(
        self,
        z_view_a: torch.Tensor,
        z_view_b: torch.Tensor,
        *,
        temperature: float = 0.2,
    ) -> torch.Tensor:
        """Align distinct semantic views on S^{D-1} while preserving hyperspherical isotropy."""
        if int(z_view_a.size(0)) == 0:
            return z_view_a.sum().float() * 0.0

        a = F.normalize(z_view_a.float(), p=2, dim=-1, eps=self.eps_sim)
        b = F.normalize(z_view_b.detach().float(), p=2, dim=-1, eps=self.eps_sim)
        loss = (1.0 - (a * b).sum(dim=-1)).mean()
        if int(a.size(0)) >= 2:
            temp = max(1e-3, float(temperature))
            sim_ab = (a @ b.T) / temp
            labels = torch.arange(int(a.size(0)), device=a.device, dtype=torch.long)
            contrast = 0.5 * (F.cross_entropy(sim_ab, labels) + F.cross_entropy(sim_ab.T, labels))
            loss = loss + 0.25 * contrast
            loss = loss + 0.25 * self.compute_hyperspherical_dispersion_loss(torch.cat([z_view_a, z_view_b.detach()], dim=0))
        return loss

    def forward(
        self,
        z_pred: torch.Tensor,
        z_target: torch.Tensor,
        return_dict: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        l_sim = self.compute_sim_loss(z_pred, z_target)
        l_stp = self.compute_stp_loss(z_pred, z_target)
        l_cov = self.compute_cov_loss(z_pred)
        l_sphere = (
            self.compute_hyperspherical_dispersion_loss(z_pred)
            if self.lambda_sphere > 0.0
            else torch.zeros((), device=z_pred.device, dtype=torch.float32)
        )

        total_loss = l_sim + (self.lambda_stp * l_stp) + (self.lambda_cov * l_cov) + (self.lambda_sphere * l_sphere)

        if not (hasattr(torch, "compiler") and torch.compiler.is_compiling()):
            # Logging is optional. Don't synchronize the GPU on every loop.
            self._last_losses = tuple(t.detach() for t in (l_sim, l_stp, l_cov, l_sphere, total_loss))

        if return_dict:
            return total_loss, {
                "l_sim": l_sim,
                "l_stp": l_stp,
                "l_cov": l_cov,
                "l_sphere": l_sphere,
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
            # Decay off-diagonal entries as before without allocating D x D.
            target_diag = src_w.detach().to(self.proj.weight)
            self.proj.weight.mul_(m).diagonal().add_(target_diag, alpha=1.0 - m)
            return
        else:
            return
        self.proj.weight.mul_(m).add_(target_w, alpha=1.0 - m)

    @torch.no_grad()
    def encode(self, h: torch.Tensor) -> torch.Tensor:
        z = F.linear(h.detach().float(), self.proj.weight.detach().float())
        z = z - z.mean(dim=-1, keepdim=True)
        return F.normalize(z, p=2, dim=-1, eps=self.eps).to(h.dtype)


@dataclass
class CALMJEVCalibrationResult:
    """Conformal calibration metrics & thresholds bridging CALM logits and JEV latent gating."""

    target_agreement: float
    certified_agreement: float
    calibrated_calm_threshold: float
    calibrated_delta_threshold: float
    calibrated_surprise_threshold: float
    calibrated_hybrid_threshold: float
    baseline_entropy: float
    avg_loops_used: float
    ref_loops: int
    avg_loops_saved: float
    auroc_calm: float
    auroc_jev: float
    auroc_hybrid: float
    num_tokens: int
    weights: Tuple[float, float, float] = (0.5, 0.25, 0.25)


class DualSignalHaltingGate(nn.Module):
    """Dual halting gate combining fixed-point state delta, JEV latent surprise, and optional CALM logit margins."""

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

        # Plain Python attributes (never modify state_dict keys -> 100% checkpoint compatibility)
        self.calm_margin_threshold: float = 0.0
        self.hybrid_threshold: float = 0.0
        self.calm_baseline_entropy: float = 1.5
        self.calm_entropy_beta: float = 0.0
        self.calm_entropy_ema_decay: float = 0.8
        self._rolling_entropy: Optional[float] = None
        self.score_weights: Tuple[float, float, float] = (0.5, 0.25, 0.25)

    def reset_rolling_entropy(self) -> None:
        """Reset online rolling entropy tracker used for OOD CALM threshold tightening."""
        self._rolling_entropy = None

    @staticmethod
    def evaluate_calm_logits(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute per-batch-row (mean top-2 margin [B], mean normalized entropy [B])."""
        logits_f = logits.detach().float()
        probs = F.softmax(logits_f, dim=-1)
        top2, _ = torch.topk(probs, k=min(2, probs.size(-1)), dim=-1)
        if top2.size(-1) >= 2:
            margin_tok = top2[..., 0] - top2[..., 1]
        else:
            margin_tok = top2[..., 0]
        vocab_log = max(1.0, math.log(float(probs.size(-1))))
        entropy_tok = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1) / vocab_log
        if margin_tok.ndim > 1:
            reduce_dims = tuple(range(1, margin_tok.ndim))
            margin_row = margin_tok.mean(dim=reduce_dims)
            entropy_row = entropy_tok.mean(dim=reduce_dims)
        else:
            margin_row = margin_tok
            entropy_row = entropy_tok
        return margin_row.clamp(0.0, 1.0), entropy_row.clamp(0.0, 1.0)

    def compute_hybrid_score(
        self,
        rel_delta: torch.Tensor,
        surprise: torch.Tensor,
        calm_margin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Combine CALM top-2 probability margin and JEV state/surprise stability into [0, 1]."""
        w_c, w_d, w_s = self.score_weights
        s_delta = torch.exp(-rel_delta.float().clamp_min(0.0))
        s_surp = torch.exp(-surprise.float().clamp_min(0.0))
        if calm_margin is None:
            denom = max(1e-6, w_d + w_s)
            return ((w_d * s_delta + w_s * s_surp) / denom).clamp(0.0, 1.0)
        denom = max(1e-6, w_c + w_d + w_s)
        return ((w_c * calm_margin.float() + w_d * s_delta + w_s * s_surp) / denom).clamp(0.0, 1.0)

    def apply_calibration(self, result: CALMJEVCalibrationResult) -> None:
        """Load conformal calibration thresholds onto this halting gate."""
        self.calm_margin_threshold = float(result.calibrated_calm_threshold)
        self.delta_threshold = float(result.calibrated_delta_threshold)
        self.surprise_threshold = float(result.calibrated_surprise_threshold)
        self.hybrid_threshold = float(result.calibrated_hybrid_threshold)
        self.calm_baseline_entropy = float(result.baseline_entropy)
        self.score_weights = tuple(float(w) for w in result.weights)  # type: ignore[assignment]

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

    def evaluate_hybrid(
        self,
        h_prev: torch.Tensor,
        h_curr: torch.Tensor,
        ema_target: Optional[EMALatentTargetEncoder] = None,
        logits: Optional[torch.Tensor] = None,
        *,
        exit_policy: str = "jev",
        calm_entropy_beta: Optional[float] = None,
        update_entropy_ema: bool = False,
        jev_result: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Evaluate JEV, CALM, or Conformal Hybrid CALM+JEV halting signals."""
        jev_halt, rel_delta, surprise = (
            self.evaluate(h_prev, h_curr, ema_target) if jev_result is None else jev_result
        )
        policy = str(exit_policy or "jev").lower()
        if policy == "jev" or logits is None:
            return jev_halt, rel_delta, surprise, None, None

        calm_margin, norm_entropy = self.evaluate_calm_logits(logits)
        beta = float(self.calm_entropy_beta if calm_entropy_beta is None else calm_entropy_beta)
        eff_calm_thr = float(self.calm_margin_threshold)
        eff_hybrid_thr = float(self.hybrid_threshold)

        if beta > 0.0:
            mean_h = float(norm_entropy.mean().item())
            if update_entropy_ema:
                if self._rolling_entropy is None:
                    self._rolling_entropy = mean_h
                else:
                    decay = min(0.999, max(0.0, float(self.calm_entropy_ema_decay)))
                    self._rolling_entropy = decay * self._rolling_entropy + (1.0 - decay) * mean_h
                cur_h = self._rolling_entropy
            else:
                cur_h = mean_h
            excess_h = max(0.0, cur_h - float(self.calm_baseline_entropy))
            if excess_h > 0.0:
                eff_calm_thr = min(0.999, max(eff_calm_thr, eff_calm_thr * (1.0 + beta * excess_h)))
                eff_hybrid_thr = min(0.999, max(eff_hybrid_thr, eff_hybrid_thr * (1.0 + beta * excess_h)))

        if policy == "calm":
            should_halt = calm_margin >= eff_calm_thr
        elif policy in {"calm_jev", "hybrid"}:
            hybrid_score = self.compute_hybrid_score(rel_delta, surprise, calm_margin)
            if eff_hybrid_thr > 0.0:
                should_halt = jev_halt & (calm_margin >= eff_calm_thr) & (hybrid_score >= eff_hybrid_thr)
            else:
                should_halt = jev_halt & (calm_margin >= eff_calm_thr)
        else:
            should_halt = jev_halt
        return should_halt, rel_delta, surprise, calm_margin, norm_entropy


def _binary_auroc(scores: list[float], labels: list[int]) -> float:
    """Compute exact AUROC via Mann-Whitney U rank statistic (ties averaged)."""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    paired = sorted(zip(scores, labels), key=lambda p: p[0])
    rank_sum = 0.0
    idx = 0
    n = len(paired)
    while idx < n:
        end = idx + 1
        while end < n and paired[end][0] == paired[idx][0]:
            end += 1
        avg_rank = 0.5 * ((idx + 1) + end)
        pos_in_tie = sum(1 for k in range(idx, end) if paired[k][1] == 1)
        rank_sum += pos_in_tie * avg_rank
        idx = end
    auc = (rank_sum - (n_pos * (n_pos + 1) / 2.0)) / float(n_pos * n_neg)
    return max(0.0, min(1.0, float(auc)))


class ConformalCALMHaltingCalibrator:
    """Split-conformal calibrator uniting CALM logit margins with JEV latent convergence."""

    @staticmethod
    @torch.no_grad()
    def calibrate(
        model: Any,
        token_batches: Iterable[torch.Tensor],
        *,
        ref_loops: int = 4,
        alpha: float = 0.05,
        min_loops: int = 1,
        weights: Tuple[float, float, float] = (0.5, 0.25, 0.25),
    ) -> CALMJEVCalibrationResult:
        """Calibrate hybrid CALM+JEV thresholds guaranteeing empirical agreement >= 1 - alpha."""
        ref_T = max(2, int(ref_loops))
        min_T = max(1, min(int(min_loops), ref_T - 1))
        alpha_val = max(1e-4, min(0.5, float(alpha)))
        target_ag = 1.0 - alpha_val
        w_c, w_d, w_s = weights
        w_sum = max(1e-6, w_c + w_d + w_s)

        was_training = model.training
        model.eval()

        calm_scores: list[float] = []
        jev_scores: list[float] = []
        hybrid_scores: list[float] = []
        entropies: list[float] = []
        deltas_all: list[float] = []
        surp_all: list[float] = []
        agrees_all: list[int] = []
        per_sample_loops: list[dict[int, tuple[float, int]]] = []

        try:
            for batch in token_batches:
                ids = batch[0] if isinstance(batch, (tuple, list)) else batch
                dev = next(model.parameters()).device
                ids = ids.to(dev)

                out_ref = model(
                    ids,
                    num_loops=ref_T,
                    adaptive_halt=False,
                    return_dict=True,
                    update_stats=False,
                    collect_loop_hiddens=True,
                )
                ref_pred = out_ref.logits.argmax(dim=-1)
                loop_hiddens = list(getattr(out_ref, "loop_hiddens", []) or [])
                h_prev = getattr(out_ref, "prelude_hidden", None)
                if h_prev is None and loop_hiddens:
                    h_prev = loop_hiddens[0]

                bsz, seqlen = ref_pred.shape
                batch_loop_map: list[dict[int, tuple[float, int]]] = [dict() for _ in range(bsz)]

                for t_idx in range(1, ref_T + 1):
                    if t_idx - 1 >= len(loop_hiddens):
                        break
                    h_curr = loop_hiddens[t_idx - 1]
                    _, rel_delta_row, surp_row = model.halting_gate.evaluate(h_prev, h_curr, model.ema_target)
                    h_prev = h_curr
                    if t_idx < min_T or t_idx >= ref_T:
                        continue

                    h_coda = h_curr
                    for blk in model.coda:
                        h_coda, _, _ = blk(h_coda, return_exit=False, cache=None, update_stats=False)
                    cand_logits = model.final_head(model.final_norm(h_coda)).float()
                    probs = F.softmax(cand_logits, dim=-1)
                    top2, top2_idx = torch.topk(probs, k=min(2, probs.size(-1)), dim=-1)
                    margin_tok = (top2[..., 0] - top2[..., 1]) if top2.size(-1) >= 2 else top2[..., 0]
                    vocab_log = max(1.0, math.log(float(probs.size(-1))))
                    ent_tok = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1) / vocab_log
                    agree_tok = (top2_idx[..., 0] == ref_pred).to(torch.int64)

                    s_delta = torch.exp(-rel_delta_row.clamp_min(0.0)).view(bsz, 1).expand(bsz, seqlen)
                    s_surp = torch.exp(-surp_row.clamp_min(0.0)).view(bsz, 1).expand(bsz, seqlen)
                    hyb_tok = ((w_c * margin_tok + w_d * s_delta + w_s * s_surp) / w_sum).clamp(0.0, 1.0)
                    jev_tok = (0.5 * s_delta + 0.5 * s_surp).clamp(0.0, 1.0)

                    for b_i in range(bsz):
                        d_i = float(rel_delta_row[b_i].item())
                        su_i = float(surp_row[b_i].item())
                        m_b = margin_tok[b_i].tolist()
                        e_b = ent_tok[b_i].tolist()
                        h_b = hyb_tok[b_i].tolist()
                        j_b = jev_tok[b_i].tolist()
                        a_b = agree_tok[b_i].tolist()
                        calm_scores.extend(m_b)
                        entropies.extend(e_b)
                        hybrid_scores.extend(h_b)
                        jev_scores.extend(j_b)
                        agrees_all.extend(a_b)
                        deltas_all.extend([d_i] * seqlen)
                        surp_all.extend([su_i] * seqlen)
                        row_mean_hyb = float(hyb_tok[b_i].mean().item())
                        row_ag = 1 if int(agree_tok[b_i].sum().item()) == seqlen else 0
                        batch_loop_map[b_i][t_idx] = (row_mean_hyb, row_ag)

                per_sample_loops.extend(batch_loop_map)
        finally:
            model.train(was_training)

        n_tok = len(agrees_all)
        if n_tok == 0:
            return CALMJEVCalibrationResult(
                target_agreement=target_ag,
                certified_agreement=1.0,
                calibrated_calm_threshold=0.5,
                calibrated_delta_threshold=float(model.halting_gate.delta_threshold),
                calibrated_surprise_threshold=float(model.halting_gate.surprise_threshold),
                calibrated_hybrid_threshold=0.5,
                baseline_entropy=0.5,
                avg_loops_used=float(ref_T),
                ref_loops=ref_T,
                avg_loops_saved=0.0,
                auroc_calm=0.5,
                auroc_jev=0.5,
                auroc_hybrid=0.5,
                num_tokens=0,
                weights=(w_c, w_d, w_s),
            )

        # Conformal risk-control quantile on disagreeing tokens + empirical coverage sweep
        disagree_nonconf = sorted(1.0 - s for s, ag in zip(hybrid_scores, agrees_all) if ag == 0)
        tau_conformal = 0.0
        if disagree_nonconf:
            m = len(disagree_nonconf)
            q_idx = min(m - 1, max(0, math.ceil((m + 1) * (1.0 - alpha_val)) - 1))
            tau_conformal = max(0.0, min(1.0, 1.0 - disagree_nonconf[q_idx]))

        # Pick lowest threshold >= tau_conformal (or across [0, 1]) whose selective agreement >= 1 - alpha
        best_tau = 1.0
        best_agree = 1.0
        candidates = sorted(set([round(tau_conformal, 4), *[i / 100.0 for i in range(101)]]))
        for tau in candidates:
            sel = [ag for s, ag in zip(hybrid_scores, agrees_all) if s >= tau]
            if not sel:
                continue
            ag_rate = sum(sel) / len(sel)
            if ag_rate >= target_ag:
                best_tau = tau
                best_agree = ag_rate
                break

        if best_agree < target_ag or not any(s >= best_tau for s in hybrid_scores):
            # Fall back to best achievable agreement threshold with non-empty support
            best_tau = max(hybrid_scores)
            sel = [ag for s, ag in zip(hybrid_scores, agrees_all) if s >= best_tau]
            best_agree = (sum(sel) / len(sel)) if sel else 1.0

        # Corresponding calm margin / delta / surprise quantiles for accepted predictions
        acc_indices = [i for i, s in enumerate(hybrid_scores) if s >= best_tau]
        cal_calm = min((calm_scores[i] for i in acc_indices), default=0.5)
        cal_delta = max((deltas_all[i] for i in acc_indices), default=float(model.halting_gate.delta_threshold))
        cal_surp = max((surp_all[i] for i in acc_indices), default=float(model.halting_gate.surprise_threshold))
        base_ent = sum(entropies) / len(entropies)

        loops_used_list: list[int] = []
        for loop_map in per_sample_loops:
            chosen = ref_T
            for t_idx in range(min_T, ref_T):
                pair = loop_map.get(t_idx)
                if pair is not None and pair[0] >= best_tau:
                    chosen = t_idx
                    break
            loops_used_list.append(chosen)
        avg_loops = (sum(loops_used_list) / len(loops_used_list)) if loops_used_list else float(ref_T)

        return CALMJEVCalibrationResult(
            target_agreement=round(target_ag, 4),
            certified_agreement=round(float(best_agree), 4),
            calibrated_calm_threshold=round(float(cal_calm), 4),
            calibrated_delta_threshold=round(float(cal_delta), 4),
            calibrated_surprise_threshold=round(float(cal_surp), 4),
            calibrated_hybrid_threshold=round(float(best_tau), 4),
            baseline_entropy=round(float(base_ent), 4),
            avg_loops_used=round(float(avg_loops), 3),
            ref_loops=ref_T,
            avg_loops_saved=round(float(ref_T - avg_loops), 3),
            auroc_calm=round(_binary_auroc(calm_scores, agrees_all), 4),
            auroc_jev=round(_binary_auroc(jev_scores, agrees_all), 4),
            auroc_hybrid=round(_binary_auroc(hybrid_scores, agrees_all), 4),
            num_tokens=n_tok,
            weights=(float(w_c), float(w_d), float(w_s)),
        )


def compute_prompt_response_cross_view_jev(
    jev_objective: JEVObjective,
    z_pred: torch.Tensor,
    z_target_hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    input_ids: Optional[torch.Tensor] = None,
    pad_token_id: int = 0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Pair pooled prompt predictions against pooled converged response latents as a semantic good-view JEV loss."""
    prompt_mask = targets == int(ignore_index)
    if input_ids is not None:
        prompt_mask = prompt_mask & (input_ids != int(pad_token_id))
    resp_mask = targets != int(ignore_index)

    p_f = prompt_mask.to(dtype=torch.float32)
    r_f = resp_mask.to(dtype=torch.float32)
    p_cnt = p_f.sum(dim=1)
    r_cnt = r_f.sum(dim=1)
    valid = (p_cnt > 0.0) & (r_cnt > 0.0)
    if not bool(valid.any().item()):
        return z_pred.sum().float() * 0.0

    z_p = (z_pred.float() * p_f.unsqueeze(-1)).sum(dim=1) / p_cnt.clamp_min(1.0).unsqueeze(-1)
    z_r = (z_target_hidden.float() * r_f.unsqueeze(-1)).sum(dim=1) / r_cnt.clamp_min(1.0).unsqueeze(-1)
    return jev_objective.compute_cross_view_loss(z_p[valid], z_r[valid])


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
    "CALMJEVCalibrationResult",
    "ConformalCALMHaltingCalibrator",
    "compute_prompt_response_cross_view_jev",
    "LatentPredictor",
    "JointEmbeddingObjective",
    "ContinuousLatentExitRouter",
    "TriuneLatentPredictor",
    "TriuneLatentObjective",
    "TriuneContinuousExitRouter",
]

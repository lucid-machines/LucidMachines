"""Open-Book Contrastive Memory training objectives for Junkie v3 Memory-CPU."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def compute_jev_memory_infonce(
    z_pred: torch.Tensor,
    pos_latents: torch.Tensor,
    *,
    prompt_mask: Optional[torch.Tensor] = None,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Align JEV predicted latent states with ground-truth supporting memory representations."""
    if z_pred.dim() == 3:
        if prompt_mask is not None and prompt_mask.shape[:2] == z_pred.shape[:2]:
            w = prompt_mask.to(device=z_pred.device, dtype=torch.float32).unsqueeze(-1)
            q_pooled = (z_pred.float() * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        else:
            q_pooled = z_pred.float().mean(dim=1)
    else:
        q_pooled = z_pred.float()

    t_pooled = pos_latents.float().mean(dim=1) if pos_latents.dim() == 3 else pos_latents.float()
    q_norm = F.normalize(q_pooled, p=2, dim=-1, eps=1e-6)
    t_norm = F.normalize(t_pooled.detach(), p=2, dim=-1, eps=1e-6)

    B = int(q_norm.size(0))
    if B <= 1:
        cos = (q_norm * t_norm).sum(dim=-1)
        return (1.0 - cos).mean()

    logits = torch.matmul(q_norm, t_norm.t()) / max(1e-4, float(temperature))
    labels = torch.arange(B, device=logits.device, dtype=torch.long)
    return F.cross_entropy(logits, labels)


def build_distractor_hardened_episodic_batch(
    pos_latents: Optional[torch.Tensor],
    pos_mask: Optional[torch.Tensor],
    *,
    mode: str = "helpful",
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Construct helpful (50%), distractor (25%), or empty (25%) episodic batches for noise-robust gating."""
    norm_mode = str(mode or "helpful").strip().lower()
    if norm_mode == "empty" or pos_latents is None or pos_latents.numel() == 0:
        return None, None
    if norm_mode == "helpful":
        return pos_latents, pos_mask
    if norm_mode == "distractor":
        B = int(pos_latents.size(0))
        if B > 1:
            shifted_lat = torch.roll(pos_latents, shifts=1, dims=0)
            shifted_msk = torch.roll(pos_mask, shifts=1, dims=0) if pos_mask is not None else None
            return shifted_lat, shifted_msk
        # Single-item batch: synthesize random unit-norm orthogonalized distractors of matched RMS scale
        ref_rms = (pos_latents.float().pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
        noise = torch.randn_like(pos_latents, dtype=torch.float32)
        noise_rms = (noise.pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
        distractor = (noise * (ref_rms / noise_rms)).to(dtype=pos_latents.dtype)
        return distractor, pos_mask
    raise ValueError(f"Unknown open-book batch mode: {mode!r}; expected 'helpful', 'distractor', or 'empty'")

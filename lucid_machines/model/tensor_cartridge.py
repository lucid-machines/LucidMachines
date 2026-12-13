"""Low-rank SVD/tensor-contraction cartridge compaction & interference-aware state blending."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch


def compress_state_tensor(
    state: torch.Tensor,
    *,
    rank: int = 24,
    min_energy: float = 0.0,
) -> dict[str, Any]:
    """Factor a 4D DeltaNet state [B, H, D_k, D_v] into low-rank FP16/FP32 SVD factors."""
    if state.ndim != 4:
        raise ValueError(f"Expected 4D state tensor [B, H, D_k, D_v], got shape {tuple(state.shape)}")

    s_f32 = state.detach().float()
    U, S, Vh = torch.linalg.svd(s_f32, full_matrices=False)
    r_avail = int(S.size(-1))
    r_max = max(1, min(int(rank), r_avail))

    r_eff = r_max
    total_energy = S.pow(2).sum(dim=-1, keepdim=True)
    has_energy = total_energy > 1e-12
    if float(min_energy) > 0.0 and bool(has_energy.any().item()):
        target_e = min(1.0, max(0.0, float(min_energy)))
        cum_ratio = S.pow(2).cumsum(dim=-1) / total_energy.clamp_min(1e-12)
        cum_ratio = torch.where(has_energy, cum_ratio, torch.ones_like(cum_ratio))
        worst_head_e = cum_ratio[..., :r_max].amin(dim=tuple(range(cum_ratio.ndim - 1)))
        met = torch.nonzero(worst_head_e >= target_e, as_tuple=False)
        if met.numel() > 0:
            r_eff = max(1, int(met[0].item()) + 1)
        else:
            r_eff = r_max

    if bool(has_energy.any().item()):
        per_head_ret = S[..., :r_eff].pow(2).sum(dim=-1) / total_energy.squeeze(-1).clamp_min(1e-12)
        per_head_ret = torch.where(has_energy.squeeze(-1), per_head_ret, torch.ones_like(per_head_ret))
        energy_retained = float(per_head_ret.mean().item())
    else:
        energy_retained = 1.0

    u_c = U[..., :r_eff].contiguous().cpu()
    s_c = S[..., :r_eff].contiguous().cpu()
    vh_c = Vh[..., :r_eff, :].contiguous().cpu()
    max_abs = max(
        float(u_c.abs().max().item()) if u_c.numel() else 0.0,
        float(s_c.abs().max().item()) if s_c.numel() else 0.0,
        float(vh_c.abs().max().item()) if vh_c.numel() else 0.0,
    )
    store_dtype = torch.float16 if max_abs <= 60000.0 else torch.float32
    return {
        "u": u_c.to(dtype=store_dtype),
        "s": s_c.to(dtype=store_dtype),
        "vh": vh_c.to(dtype=store_dtype),
        "rank": int(r_eff),
        "shape": [int(x) for x in state.shape],
        "energy_retained": float(energy_retained),
    }


def decompress_state_tensor(
    factors: Mapping[str, Any],
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Reconstruct dense 4D DeltaNet state via batched tensor contraction."""
    target_dev = torch.device(device)
    u = factors["u"].to(device=target_dev, dtype=torch.float32)
    s = factors["s"].to(device=target_dev, dtype=torch.float32)
    vh = factors["vh"].to(device=target_dev, dtype=torch.float32)
    dense = torch.einsum("bhdr,bhr,bhrk->bhdk", u, s, vh)
    return dense.to(dtype=dtype)


def interference_blend_states(
    states: Sequence[torch.Tensor],
    weights: Sequence[float],
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Blend cartridge states while canceling anti-aligned destructive interference against primary state."""
    if not states or len(states) != len(weights):
        raise ValueError("states and weights must be non-empty sequences of equal length")
    if len(states) == 1:
        return states[0].detach().float()

    clean_w = [max(0.0, float(w)) for w in weights]
    w_sum = sum(clean_w)
    if w_sum <= 0.0:
        raise ValueError("At least one blend weight must be positive")
    norm_pairs = sorted(
        ((st.detach().float(), w / w_sum) for st, w in zip(states, clean_w) if w > 0.0),
        key=lambda item: item[1],
        reverse=True,
    )
    if len(norm_pairs) == 1:
        return norm_pairs[0][0]

    s0, w0 = norm_pairs[0]
    s0_norm_sq = (s0 * s0).sum(dim=(-2, -1), keepdim=True).clamp_min(eps)
    s0_norm = s0_norm_sq.sqrt()
    acc = float(w0) * s0

    for si, wi in norm_pairs[1:]:
        dot = (si * s0).sum(dim=(-2, -1), keepdim=True)
        si_norm = (si * si).sum(dim=(-2, -1), keepdim=True).clamp_min(eps).sqrt()
        cos_sim = (dot / (s0_norm * si_norm)).clamp(-1.0, 1.0)
        si_par = (dot / s0_norm_sq) * s0
        si_perp = si - si_par
        si_eff = si_perp + torch.relu(cos_sim) * si_par
        acc = acc + float(wi) * si_eff

    return acc

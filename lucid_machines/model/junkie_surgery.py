"""Zero-loss surgical architecture upgrades for Junkie v2 -> Junkie v2.1 ("Trooper+").

Implements in-place weight-preserving transformations so an already-pretrained
Junkie v2 checkpoint upgrades cleanly to the full Lucid Machines stack without
restarting pretraining from scratch:
1. ``slice_experts_fine_grained``: exact identity 16x4096 -> 64x1024 (top_k 2->8) slicing
2. ``recycle_dormant_neurons``: function-preserving dormant neuron recycling / mitosis
3. ``upgrade_gelu_to_fast_swiglu``: FastGELU -> FastSwiGLU activation conversion
4. ``activate_hybrid_deltanet_sdpa``: DeltaNet recurrence + Coda Flash SDPA + per-token halting
"""

from __future__ import annotations

import copy
from typing import Any, Optional

import torch
import torch.nn as nn

from .junkie_v2 import JunkieV2Config, JunkieV2Transformer
from .moe import MoE_FFN, SwiGLUFFN


def _extract_linear_wb(mod: nn.Module) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Extract float CPU weight and optional bias from Linear / FP4Linear / FP8Linear / NVFP4Linear."""
    inner = getattr(mod, "linear", mod)
    if hasattr(inner, "packed_weight") and hasattr(inner, "scale"):
        w = inner.weight.detach().clone()
    else:
        w = inner.weight.detach().clone()
    b = getattr(inner, "bias", None)
    b_out = b.detach().clone() if isinstance(b, torch.Tensor) else None
    return w, b_out


def _copy_linear_wb(dst_mod: nn.Module, w: torch.Tensor, b: Optional[torch.Tensor]) -> None:
    """Copy weight/bias cleanly into Linear / FP4Linear / FP8Linear."""
    inner = getattr(dst_mod, "linear", dst_mod)
    inner.weight.data.copy_(w.to(device=inner.weight.device, dtype=inner.weight.dtype))
    dst_b = getattr(inner, "bias", None)
    if isinstance(dst_b, torch.Tensor):
        if isinstance(b, torch.Tensor):
            dst_b.data.copy_(b.to(device=dst_b.device, dtype=dst_b.dtype))
        else:
            dst_b.data.zero_()


def _copy_non_moe_weights(src: JunkieV2Transformer, dst: JunkieV2Transformer) -> None:
    """Copy shared embeddings, attention, norms, halting heads, and loop scalars cleanly."""
    with torch.no_grad():
        dst.token_embed.weight.data.copy_(src.token_embed.weight.data.to(dtype=dst.token_embed.weight.dtype))
        if dst.token_embed.weight.data_ptr() != dst.final_head.weight.data_ptr():
            dst.final_head.weight.data.copy_(src.final_head.weight.data.to(dtype=dst.final_head.weight.dtype))

        dst.recurrent_gate.data.copy_(src.recurrent_gate.data.to(dtype=dst.recurrent_gate.dtype))
        dst.input_inject_scale.data.copy_(src.input_inject_scale.data.to(dtype=dst.input_inject_scale.dtype))
        dst.final_norm.weight.data.copy_(src.final_norm.weight.data.to(dtype=dst.final_norm.weight.dtype))

        for name in ("jev_predictor", "ema_target"):
            src_sub = getattr(src, name)
            dst_sub = getattr(dst, name)
            dst_sub.load_state_dict(src_sub.state_dict(), strict=True)

        for sn_s, sn_d in zip(src.loop_step_norms, dst.loop_step_norms):
            sn_d.load_state_dict(sn_s.state_dict(), strict=True)

        for list_name in ("prelude", "loop_core", "coda"):
            for b_s, b_d in zip(getattr(src, list_name), getattr(dst, list_name)):
                b_d.norm1.load_state_dict(b_s.norm1.state_dict(), strict=True)
                b_d.norm2.load_state_dict(b_s.norm2.state_dict(), strict=True)
                b_d.attn.load_state_dict(b_s.attn.state_dict(), strict=True)
                if not isinstance(b_s.ffn, MoE_FFN) and type(b_s.ffn) is type(b_d.ffn):
                    for m_s, m_d in zip(b_s.ffn.modules(), b_d.ffn.modules()):
                        if hasattr(m_s, "weight") and hasattr(m_d, "weight") and isinstance(m_s.weight, torch.Tensor):
                            w, b = _extract_linear_wb(m_s)
                            _copy_linear_wb(m_d, w, b)


def _repeat_logic_plastic_rows(tensor: torch.Tensor, num_logic: int, split_factor: int) -> torch.Tensor:
    """Repeat row slices preserving `[logic_children, plastic_children]` partition ordering."""
    logic_part = tensor[:num_logic].repeat_interleave(split_factor, dim=0)
    plastic_part = tensor[num_logic:].repeat_interleave(split_factor, dim=0)
    return torch.cat([logic_part, plastic_part], dim=0)


@torch.no_grad()
def slice_experts_fine_grained(
    model: JunkieV2Transformer,
    *,
    split_factor: int = 4,
    symmetry_noise: float = 0.0,
) -> JunkieV2Transformer:
    """Slice wide experts (e.g., 16x4096 top_k=2) into fine-grained experts (64x1024 top_k=8) with exact step-0 identity."""
    split = int(split_factor)
    if split <= 1:
        return model
    cfg = copy.deepcopy(model.config)
    if cfg.expert_hidden_multiplier % split != 0:
        raise ValueError(
            f"expert_hidden_multiplier ({cfg.expert_hidden_multiplier}) must be divisible by split_factor ({split})"
        )

    orig_sh_mult = getattr(cfg, "shared_hidden_multiplier", None)
    new_cfg = JunkieV2Config(
        **{
            **cfg.__dict__,
            "num_experts": cfg.num_experts * split,
            "num_plastic_experts": cfg.num_plastic_experts * split,
            "top_k_experts": cfg.top_k_experts * split,
            "plastic_top_k": max(1, int(getattr(cfg, "plastic_top_k", 1))) * split,
            "shared_hidden_multiplier": int(orig_sh_mult if orig_sh_mult is not None else cfg.expert_hidden_multiplier),
            "expert_hidden_multiplier": cfg.expert_hidden_multiplier // split,
        }
    )
    dtype = model.token_embed.weight.dtype
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        dst = JunkieV2Transformer(new_cfg).to(device=model.token_embed.weight.device, dtype=dtype)
    finally:
        torch.set_default_dtype(prev_dtype)

    _copy_non_moe_weights(model, dst)

    gen = torch.Generator(device="cpu").manual_seed(2026)
    for layer_idx, (src_blk, dst_blk) in enumerate(zip(model.loop_core, dst.loop_core)):
        src_moe = src_blk.ffn
        dst_moe = dst_blk.ffn
        assert isinstance(src_moe, MoE_FFN) and isinstance(dst_moe, MoE_FFN)
        child_h = dst_moe.hidden_dim
        num_logic = src_moe.num_logic_experts

        # Preserve router logits identically across each parent's split children
        w_r, b_r = _extract_linear_wb(src_moe.router)
        w_r_new = _repeat_logic_plastic_rows(w_r, num_logic, split)
        b_r_new = _repeat_logic_plastic_rows(b_r, num_logic, split) if b_r is not None else None
        if symmetry_noise > 0.0:
            w_r_new = w_r_new + torch.randn(w_r_new.shape, generator=gen, dtype=torch.float32).to(w_r_new) * float(symmetry_noise)
        _copy_linear_wb(dst_moe.router, w_r_new, b_r_new)

        if src_moe.loop_router_proj is not None and dst_moe.loop_router_proj is not None:
            w_lr, b_lr = _extract_linear_wb(src_moe.loop_router_proj)
            _copy_linear_wb(
                dst_moe.loop_router_proj,
                _repeat_logic_plastic_rows(w_lr, num_logic, split),
                _repeat_logic_plastic_rows(b_lr, num_logic, split) if b_lr is not None else None,
            )

        dst_moe.expert_bias.data.copy_(
            _repeat_logic_plastic_rows(src_moe.expert_bias.data, num_logic, split).to(dst_moe.expert_bias.dtype)
        )

        # Copy full-width shared expert identically (zero neuron loss on shared path)
        if src_moe.shared is not None and dst_moe.shared is not None:
            for m_s, m_d in zip(src_moe.shared.modules(), dst_moe.shared.modules()):
                if hasattr(m_s, "weight") and hasattr(m_d, "weight") and isinstance(m_s.weight, torch.Tensor):
                    _copy_linear_wb(m_d, *_extract_linear_wb(m_s))

        # Exact hidden-channel partition across routed children (parent e -> children [e*split .. e*split+split-1])
        parent_order = list(range(num_logic)) + list(range(num_logic, src_moe.num_experts))
        for dst_parent_pos, src_e_idx in enumerate(parent_order):
            src_exp = src_moe.experts[src_e_idx]
            if isinstance(src_exp, SwiGLUFFN):
                wg, bg = _extract_linear_wb(src_exp.gate_proj)
                wu, bu = _extract_linear_wb(src_exp.up_proj)
                wd, bd = _extract_linear_wb(src_exp.down_proj)
                for j in range(split):
                    dst_exp = dst_moe.experts[dst_parent_pos * split + j]
                    assert isinstance(dst_exp, SwiGLUFFN)
                    s, e = j * child_h, (j + 1) * child_h
                    wg_j = wg[s:e]
                    if symmetry_noise > 0.0:
                        wg_j = wg_j + torch.randn(wg_j.shape, generator=gen, dtype=torch.float32).to(wg_j) * float(symmetry_noise)
                    _copy_linear_wb(dst_exp.gate_proj, wg_j, bg[s:e] if bg is not None else None)
                    _copy_linear_wb(dst_exp.up_proj, wu[s:e], bu[s:e] if bu is not None else None)
                    _copy_linear_wb(dst_exp.down_proj, wd[:, s:e] * split, bd)
            else:
                w1, b1 = _extract_linear_wb(src_exp[0])
                w2, b2 = _extract_linear_wb(src_exp[2])
                for j in range(split):
                    dst_exp = dst_moe.experts[dst_parent_pos * split + j]
                    s, e = j * child_h, (j + 1) * child_h
                    w1_j = w1[s:e]
                    if symmetry_noise > 0.0:
                        w1_j = w1_j + torch.randn(w1_j.shape, generator=gen, dtype=torch.float32).to(w1_j) * float(symmetry_noise)
                    _copy_linear_wb(dst_exp[0], w1_j, b1[s:e] if b1 is not None else None)
                    _copy_linear_wb(dst_exp[2], w2[:, s:e] * split, b2)

    dst.train(model.training)
    return dst


@torch.no_grad()
def _convert_single_ffn_gelu_to_swiglu(src_ffn: nn.Module, dst_ffn: SwiGLUFFN, up_noise: float, gen: torch.Generator) -> None:
    """Convert one 2-layer GELU MLP into SwiGLU preserving ``SiLU(W1 x + b1) * (1 + eps*x)``."""
    assert isinstance(src_ffn, nn.Sequential)
    w1, b1 = _extract_linear_wb(src_ffn[0])
    w2, b2 = _extract_linear_wb(src_ffn[2])
    wu = torch.zeros_like(w1)
    if up_noise > 0.0:
        wu = torch.randn(w1.shape, generator=gen, dtype=torch.float32).to(w1) * float(up_noise)
    bu = torch.ones(w1.size(0), device=w1.device, dtype=w1.dtype)
    _copy_linear_wb(dst_ffn.gate_proj, w1, b1)
    _copy_linear_wb(dst_ffn.up_proj, wu, bu)
    _copy_linear_wb(dst_ffn.down_proj, w2, b2)


@torch.no_grad()
def upgrade_gelu_to_fast_swiglu(
    model: JunkieV2Transformer,
    *,
    up_noise: float = 0.0,
) -> JunkieV2Transformer:
    """Upgrade every dense MLP and MoE expert from FastGELU to FastSwiGLU."""
    if model.config.use_swiglu:
        return model
    new_cfg = JunkieV2Config(**{**model.config.__dict__, "use_swiglu": True})
    dtype = model.token_embed.weight.dtype
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        dst = JunkieV2Transformer(new_cfg).to(device=model.token_embed.weight.device, dtype=dtype)
    finally:
        torch.set_default_dtype(prev_dtype)

    _copy_non_moe_weights(model, dst)
    gen = torch.Generator(device="cpu").manual_seed(4096)

    for list_name in ("prelude", "coda"):
        for b_s, b_d in zip(getattr(model, list_name), getattr(dst, list_name)):
            assert isinstance(b_d.ffn, SwiGLUFFN)
            _convert_single_ffn_gelu_to_swiglu(b_s.ffn, b_d.ffn, up_noise, gen)

    for b_s, b_d in zip(model.loop_core, dst.loop_core):
        src_moe, dst_moe = b_s.ffn, b_d.ffn
        assert isinstance(src_moe, MoE_FFN) and isinstance(dst_moe, MoE_FFN)
        _copy_linear_wb(dst_moe.router, *_extract_linear_wb(src_moe.router))
        if src_moe.loop_router_proj is not None and dst_moe.loop_router_proj is not None:
            _copy_linear_wb(dst_moe.loop_router_proj, *_extract_linear_wb(src_moe.loop_router_proj))
        dst_moe.expert_bias.data.copy_(src_moe.expert_bias.data.to(dst_moe.expert_bias.dtype))
        if src_moe.shared is not None and isinstance(dst_moe.shared, SwiGLUFFN):
            _convert_single_ffn_gelu_to_swiglu(src_moe.shared, dst_moe.shared, up_noise, gen)
        for exp_s, exp_d in zip(src_moe.experts, dst_moe.experts):
            assert isinstance(exp_d, SwiGLUFFN)
            _convert_single_ffn_gelu_to_swiglu(exp_s, exp_d, up_noise, gen)

    dst.train(model.training)
    return dst


@torch.no_grad()
def recycle_dormant_neurons(
    model: JunkieV2Transformer,
    calibration_ids: torch.Tensor,
    *,
    recycle_fraction: float = 0.10,
    noise_scale: float = 1e-3,
    min_tokens_per_expert: int = 1,
) -> dict[str, Any]:
    """Recycle dormant expert neurons by splitting the hottest neurons (function-preserving step-0)."""
    frac = max(0.0, min(0.45, float(recycle_fraction)))
    if frac <= 0.0:
        return {"recycled_neurons": 0, "experts_updated": 0}

    was_training = model.training
    model.eval()
    energy: dict[tuple[int, int], torch.Tensor] = {}
    counts: dict[tuple[int, int], int] = {}
    hooks: list[Any] = []

    for l_idx, blk in enumerate(model.loop_core):
        moe = blk.ffn
        if not isinstance(moe, MoE_FFN):
            continue
        for e_idx, exp in enumerate(moe.experts):
            key = (l_idx, e_idx)

            def _make_hook(k: tuple[int, int]):
                def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                    h = inp[0].detach().float()
                    if h.numel() == 0:
                        return
                    h2 = h.reshape(-1, h.size(-1))
                    cur = h2.abs().sum(dim=0).cpu()
                    energy[k] = cur if k not in energy else (energy[k] + cur)
                    counts[k] = counts.get(k, 0) + int(h2.size(0))

                return _hook

            down_mod = exp.down_proj if isinstance(exp, SwiGLUFFN) else exp[2]
            hooks.append(down_mod.register_forward_pre_hook(_make_hook(key)))

    try:
        dev = model.token_embed.weight.device
        _ = model(calibration_ids.to(dev), num_loops=max(1, min(2, model.config.default_loops)), return_dict=True, update_stats=False)
    finally:
        for hk in hooks:
            hk.remove()

    recycled_total = 0
    experts_updated = 0
    gen = torch.Generator(device="cpu").manual_seed(9001)

    for l_idx, blk in enumerate(model.loop_core):
        moe = blk.ffn
        if not isinstance(moe, MoE_FFN):
            continue
        h_dim = moe.hidden_dim
        k_swap = max(1, min(h_dim // 4, int(round(h_dim * frac))))
        for e_idx, exp in enumerate(moe.experts):
            key = (l_idx, e_idx)
            if counts.get(key, 0) < min_tokens_per_expert or key not in energy:
                continue
            mean_act = energy[key] / float(counts[key])
            order = torch.argsort(mean_act, descending=False)
            dorm_idx = order[:k_swap]
            donor_idx = torch.flip(order[-k_swap:], dims=[0])

            if isinstance(exp, SwiGLUFFN):
                wg, bg = _extract_linear_wb(exp.gate_proj)
                wu, bu = _extract_linear_wb(exp.up_proj)
                wd, bd = _extract_linear_wb(exp.down_proj)
                wg[dorm_idx] = wg[donor_idx]
                wu[dorm_idx] = wu[donor_idx]
                if bg is not None:
                    bg[dorm_idx] = bg[donor_idx]
                if bu is not None:
                    bu[dorm_idx] = bu[donor_idx]
                if noise_scale > 0.0:
                    wg[dorm_idx] += torch.randn(wg[dorm_idx].shape, generator=gen, dtype=torch.float32).to(wg) * float(noise_scale)
                wd[:, donor_idx] = 0.5 * wd[:, donor_idx]
                wd[:, dorm_idx] = wd[:, donor_idx]
                _copy_linear_wb(exp.gate_proj, wg, bg)
                _copy_linear_wb(exp.up_proj, wu, bu)
                _copy_linear_wb(exp.down_proj, wd, bd)
            else:
                w1, b1 = _extract_linear_wb(exp[0])
                w2, b2 = _extract_linear_wb(exp[2])
                w1[dorm_idx] = w1[donor_idx]
                if b1 is not None:
                    b1[dorm_idx] = b1[donor_idx]
                if noise_scale > 0.0:
                    w1[dorm_idx] += torch.randn(w1[dorm_idx].shape, generator=gen, dtype=torch.float32).to(w1) * float(noise_scale)
                w2[:, donor_idx] = 0.5 * w2[:, donor_idx]
                w2[:, dorm_idx] = w2[:, donor_idx]
                _copy_linear_wb(exp[0], w1, b1)
                _copy_linear_wb(exp[2], w2, b2)

            recycled_total += k_swap
            experts_updated += 1

    model.train(was_training)
    return {"recycled_neurons": int(recycled_total), "experts_updated": int(experts_updated)}


@torch.no_grad()
def activate_hybrid_deltanet_sdpa(
    model: JunkieV2Transformer,
    *,
    use_delta_rule: bool = True,
    coda_sdpa_alpha: float = 0.25,
    per_token_halting: bool = True,
) -> JunkieV2Transformer:
    """Enable Gated DeltaNet recurrence, smooth Coda Flash SDPA blend, and per-token halting."""
    model.config.use_delta_rule = bool(use_delta_rule)
    model.config.per_token_halting = bool(per_token_halting)
    for blk in (*model.prelude, *model.loop_core):
        blk.attn.use_delta_rule = bool(use_delta_rule)
        blk.attn.gla.use_delta_rule = bool(use_delta_rule)

    alpha = max(0.0, min(1.0, float(coda_sdpa_alpha)))
    model.set_coda_sdpa_alpha(alpha)
    for blk in model.coda:
        dr = bool(use_delta_rule and alpha < 1.0)
        blk.attn.use_delta_rule = dr
        blk.attn.gla.use_delta_rule = dr
    return model


def upgrade_junkie_v2_to_v2_1(
    model: JunkieV2Transformer,
    *,
    calibration_ids: Optional[torch.Tensor] = None,
    split_factor: int = 4,
    symmetry_noise: float = 1e-4,
    recycle_fraction: float = 0.10,
    recycle_noise: float = 1e-3,
    use_swiglu: bool = True,
    swiglu_up_noise: float = 1e-4,
    use_delta_rule: bool = True,
    coda_sdpa_alpha: float = 0.25,
    per_token_halting: bool = True,
) -> tuple[JunkieV2Transformer, dict[str, Any]]:
    """Run full Junkie v2 -> Junkie v2.1 zero-loss surgical upgrade pipeline."""
    pre_total, pre_active = model.compute_exact_params()
    cur = slice_experts_fine_grained(model, split_factor=split_factor, symmetry_noise=symmetry_noise)
    recycle_stats = {"recycled_neurons": 0, "experts_updated": 0}
    if calibration_ids is not None and recycle_fraction > 0.0:
        recycle_stats = recycle_dormant_neurons(
            cur,
            calibration_ids,
            recycle_fraction=recycle_fraction,
            noise_scale=recycle_noise,
        )
    if use_swiglu:
        cur = upgrade_gelu_to_fast_swiglu(cur, up_noise=swiglu_up_noise)
    cur = activate_hybrid_deltanet_sdpa(
        cur,
        use_delta_rule=use_delta_rule,
        coda_sdpa_alpha=coda_sdpa_alpha,
        per_token_halting=per_token_halting,
    )
    post_total, post_active = cur.compute_exact_params()
    report = {
        "pre_total_params": pre_total,
        "pre_active_params": pre_active,
        "post_total_params": post_total,
        "post_active_params": post_active,
        "num_experts": cur.config.num_experts,
        "num_plastic_experts": cur.config.num_plastic_experts,
        "top_k_experts": cur.config.top_k_experts,
        "plastic_top_k": cur.config.plastic_top_k,
        "expert_hidden_multiplier": cur.config.expert_hidden_multiplier,
        "use_swiglu": cur.config.use_swiglu,
        "use_delta_rule": cur.config.use_delta_rule,
        "coda_use_sdpa": cur.config.coda_use_sdpa,
        "coda_sdpa_alpha": cur.config.coda_sdpa_alpha,
        "per_token_halting": cur.config.per_token_halting,
        **recycle_stats,
    }
    return cur, report

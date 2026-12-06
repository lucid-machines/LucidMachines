"""Reusable depth-upscaling / best-layer looping expander for Triune checkpoints.

Expands any TriuneTransformer checkpoint (e.g., Junkie-3B 16L -> Junkie-7B-DUS 36L,
or recursively Junkie-7B-DUS 36L -> 52L+) while strictly preserving Triune structural
invariants:
  - Prefix + Reflex exit layers (0 .. reflex_exit_layer) stay dense & bit-exact.
  - Only MoE layers (reflex_exit_layer + 1 .. num_layers - 1) are looped/expanded.
  - Limbic exit head/norm is transplanted from the source Limbic layer to the
    target Limbic layer, and stripped from intermediate cloned blocks.
  - Residual output projections on newly inserted duplicate blocks can be damped
    by ``--smooth-scale`` (default 0.25) to avoid initial perplexity spikes during
    expansion healing.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lucid_machines.configs.config import build_config
from lucid_machines.data.dynamic_tokenizer import DynamicTokenizer
from lucid_machines.model.junkie_v2 import (
    JunkieV2Config,
    JunkieV2Transformer,
    adapt_state_dict_for_model,
)
from lucid_machines.model.moe import MoE_FFN
from lucid_machines.trainer.checkpoint import (
    _atomic_save_checkpoint,
    compute_checkpoint_fingerprint,
    extract_canonical_semantics,
)

_LAYER_PREFIX_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_EXPERT_WEIGHT_RE = re.compile(r"^ffn\.experts\.(\d+)\.(0|2)\.weight$")
_RESIDUAL_OUT_SUFFIX_RE = re.compile(
    r"^(?:attn\.gla\.out_proj\.(?:weight|bias)|attn\.out_proj\.(?:weight|bias)|ffn\.(?:experts\.\d+|shared)\.2\.(?:weight|bias))$"
)
_ARCH_KEYS = (
    "vocab_size",
    "hidden_dim",
    "num_layers",
    "num_heads",
    "head_dim",
    "num_experts",
    "top_k_experts",
    "shared_expert",
    "shared_expert_scale",
    "expert_hidden_multiplier",
    "rope_max_seq_len",
    "router_prefix_layers",
    "reflex_exit_layer",
    "limbic_exit_layer",
    "target_depth_dist",
    "balance_coef",
)


def _load_target_json(target_spec: str) -> dict[str, Any]:
    cand = Path(target_spec)
    if cand.is_file():
        return json.loads(cand.read_text(encoding="utf-8-sig"))
    repo_root = Path(__file__).resolve().parents[1]
    stem = target_spec if target_spec.endswith(".json") else f"{target_spec}.json"
    cfg_path = repo_root / "models" / "configs" / stem
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    raise FileNotFoundError(f"Target config JSON not found: {target_spec}")


def _parse_loop_range(raw: str | None, valid_indices: Sequence[int]) -> list[int] | None:
    if not raw:
        return None
    parts = raw.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"--loop-range must be START:END (inclusive), got {raw!r}")
    start, end = int(parts[0]), int(parts[1])
    if start > end:
        raise ValueError(f"Invalid --loop-range {raw!r}: start > end")
    valid_set = set(valid_indices)
    chosen = [idx for idx in range(start, end + 1) if idx in valid_set]
    if not chosen:
        raise ValueError(f"--loop-range {raw!r} contains no valid MoE layer indices from {list(valid_indices)}")
    return chosen


def score_moe_layers(state_dict: Mapping[str, torch.Tensor], moe_indices: Sequence[int]) -> dict[int, float]:
    """Score MoE layers by inter-expert specialization and projection signal energy."""
    scores: dict[int, float] = {}
    for idx in moe_indices:
        prefix = f"layers.{idx}."
        w_in: list[torch.Tensor] = []
        w_out: list[torch.Tensor] = []
        attn_rms = 0.0
        for key, tensor in state_dict.items():
            if not key.startswith(prefix) or not isinstance(tensor, torch.Tensor) or tensor.ndim < 2:
                continue
            rel = key[len(prefix) :]
            m = _EXPERT_WEIGHT_RE.match(rel)
            if m:
                t_f = tensor.detach().float()
                if m.group(2) == "0":
                    w_in.append(t_f)
                else:
                    w_out.append(t_f)
            elif rel.startswith("attn.") and rel.endswith(".weight"):
                attn_rms += float(tensor.detach().float().pow(2).mean().sqrt().item())

        dispersion = 0.0
        for group in (w_in, w_out):
            if len(group) >= 2:
                stacked = torch.stack(group, dim=0)
                dispersion += float(stacked.std(dim=0, unbiased=False).mean().item())
            elif len(group) == 1:
                dispersion += float(group[0].std(unbiased=False).item())
        scores[int(idx)] = dispersion + (0.1 * attn_rms)
    return scores


def _tile_contiguous(span: Sequence[int], count: int) -> list[int]:
    if count <= 0:
        return []
    out: list[int] = []
    span_list = list(span)
    while len(out) < count:
        take = min(len(span_list), count - len(out))
        out.extend(span_list[:take])
    return out


def compute_layer_map(
    *,
    src_layers: int,
    target_layers: int,
    reflex_exit_layer: int,
    strategy: str = "best_loop",
    state_dict: Mapping[str, torch.Tensor] | None = None,
    loop_range: str | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Build deterministic src_layer -> dst_layer mapping preserving dense prefix + Reflex."""
    if target_layers <= src_layers:
        raise ValueError(f"target_layers ({target_layers}) must be > src_layers ({src_layers})")
    if reflex_exit_layer + 1 >= src_layers:
        raise ValueError(
            f"Source checkpoint has no MoE layers after reflex_exit_layer={reflex_exit_layer} (src_layers={src_layers})"
        )

    prefix = list(range(0, reflex_exit_layer + 1))
    moe_indices = list(range(reflex_exit_layer + 1, src_layers))
    needed_moe = target_layers - len(prefix)

    explicit_span = _parse_loop_range(loop_range, moe_indices)
    layer_scores = score_moe_layers(state_dict or {}, moe_indices) if state_dict is not None else {}

    if explicit_span is not None:
        if len(moe_indices) >= 2 and needed_moe >= 2:
            head_moe = [moe_indices[0]]
            tail_moe = [moe_indices[-1]]
            middle_needed = needed_moe - 2
            middle_seq = _tile_contiguous(explicit_span, middle_needed)
            moe_map = head_moe + middle_seq + tail_moe
        else:
            moe_map = _tile_contiguous(explicit_span, needed_moe)
        meta: dict[str, Any] = {"loop_span": explicit_span, "layer_scores": layer_scores}
        return prefix + moe_map, meta

    if len(moe_indices) == 1:
        moe_map = [moe_indices[0]] * needed_moe
        return prefix + moe_map, {"loop_span": list(moe_indices), "layer_scores": layer_scores}

    head_moe = [moe_indices[0]]
    tail_moe = [moe_indices[-1]]
    core = moe_indices[1:-1] if len(moe_indices) >= 3 else moe_indices
    middle_needed = needed_moe - 2

    if strategy == "solar_loop":
        # Preserve original interior pass once, then extend from core centered/full passes cleanly.
        if middle_needed <= len(core):
            chosen_span = list(core[:middle_needed])
        else:
            chosen_span = list(core)
        moe_map = head_moe + _tile_contiguous(chosen_span, middle_needed) + tail_moe
        return prefix + moe_map, {"loop_span": chosen_span, "layer_scores": layer_scores}

    if strategy == "best_loop":
        # Choose top-scoring contiguous core window (at least half of core when core >= 2) to loop.
        win_len = max(1, min(len(core), max((len(core) + 1) // 2, len(core) - 2)))
        best_start = 0
        best_score = float("-inf")
        for start in range(0, len(core) - win_len + 1):
            w = core[start : start + win_len]
            s = sum(layer_scores.get(i, 1.0) for i in w)
            if s > best_score:
                best_score = s
                best_start = start
        best_span = list(core[best_start : best_start + win_len])
        # Emit full original core once when room permits, then repeat highest-scoring span.
        if middle_needed >= len(core):
            extra_needed = middle_needed - len(core)
            middle_seq = list(core) + _tile_contiguous(best_span, extra_needed)
        else:
            middle_seq = list(best_span[:middle_needed])
        moe_map = head_moe + middle_seq + tail_moe
        return prefix + moe_map, {"loop_span": best_span, "layer_scores": layer_scores}

    raise ValueError(f"Unsupported expansion strategy {strategy!r}; expected 'solar_loop' or 'best_loop'")


def expand_state_dict_and_config(
    *,
    src_state: Mapping[str, torch.Tensor],
    src_config: Mapping[str, Any],
    target_layers: int | None = None,
    target_config: Mapping[str, Any] | None = None,
    limbic_exit_layer: int | None = None,
    strategy: str = "best_loop",
    loop_range: str | None = None,
    smooth_scale: float = 0.25,
    use_fp8: bool | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
    """Expand a Triune model state_dict and config cleanly into a deeper Triune model."""
    merged_cfg: dict[str, Any] = dict(src_config)
    if target_config:
        for k in _ARCH_KEYS:
            if k in target_config and target_config[k] is not None:
                merged_cfg[k] = target_config[k]
        if target_config.get("model_name"):
            merged_cfg["model_name"] = target_config["model_name"]

    src_layers = int(src_config.get("num_layers", 0))
    if src_layers <= 0:
        inferred = [int(m.group(1)) for k in src_state if (m := _LAYER_PREFIX_RE.match(k))]
        if not inferred:
            raise ValueError("Cannot infer num_layers from source state_dict/config")
        src_layers = max(inferred) + 1

    reflex_exit = int(merged_cfg.get("reflex_exit_layer", src_config.get("reflex_exit_layer", 2)))
    src_limbic_exit = int(src_config.get("limbic_exit_layer", max(reflex_exit + 1, src_layers // 2)))

    if target_layers is not None:
        final_target_layers = int(target_layers)
    elif target_config and target_config.get("num_layers") is not None:
        final_target_layers = int(target_config["num_layers"])
    else:
        raise ValueError("Must provide --target-layers or --target-config with num_layers")

    if limbic_exit_layer is not None:
        final_limbic_exit = int(limbic_exit_layer)
    elif target_config and target_config.get("limbic_exit_layer") is not None:
        final_limbic_exit = int(target_config["limbic_exit_layer"])
    else:
        final_limbic_exit = reflex_exit + max(2, (final_target_layers - reflex_exit) // 3)

    if not (reflex_exit < final_limbic_exit < final_target_layers):
        raise ValueError(
            f"Target hierarchy invalid: must satisfy reflex ({reflex_exit}) < limbic ({final_limbic_exit}) < num_layers ({final_target_layers})"
        )

    merged_cfg["num_layers"] = final_target_layers
    merged_cfg["reflex_exit_layer"] = reflex_exit
    merged_cfg["limbic_exit_layer"] = final_limbic_exit
    if use_fp8 is not None:
        merged_cfg["use_fp8"] = bool(use_fp8)
        if merged_cfg["use_fp8"]:
            merged_cfg["use_fp4"] = False

    new_cfg = build_config(merged_cfg)

    clean_src = {k.removeprefix("_orig_mod."): v for k, v in src_state.items()}
    layer_map, map_meta = compute_layer_map(
        src_layers=src_layers,
        target_layers=final_target_layers,
        reflex_exit_layer=reflex_exit,
        strategy=strategy,
        state_dict=clean_src,
        loop_range=loop_range,
    )

    new_state: dict[str, torch.Tensor] = {}
    for k, v in clean_src.items():
        if not _LAYER_PREFIX_RE.match(k):
            new_state[k] = v.detach().clone()

    per_src_keys: dict[int, list[tuple[str, torch.Tensor]]] = {i: [] for i in range(src_layers)}
    for k, v in clean_src.items():
        m = _LAYER_PREFIX_RE.match(k)
        if m:
            s_idx = int(m.group(1))
            if s_idx in per_src_keys:
                per_src_keys[s_idx].append((m.group(2), v))

    seen_sources: set[int] = set()
    for dst_idx, src_idx in enumerate(layer_map):
        is_duplicate = src_idx in seen_sources
        seen_sources.add(src_idx)
        for suffix, tensor in per_src_keys[src_idx]:
            if suffix.startswith("exit_norm.") or suffix.startswith("exit_head."):
                if dst_idx != reflex_exit:
                    continue
            out_t = tensor.detach().clone()
            if is_duplicate and dst_idx > reflex_exit and smooth_scale != 1.0 and _RESIDUAL_OUT_SUFFIX_RE.match(suffix):
                out_t = out_t * float(smooth_scale)
            new_state[f"layers.{dst_idx}.{suffix}"] = out_t

    limbic_pairs = [
        (suffix, tensor)
        for suffix, tensor in per_src_keys[src_limbic_exit]
        if suffix.startswith("exit_norm.") or suffix.startswith("exit_head.")
    ]
    if not limbic_pairs:
        raise ValueError(
            f"Source Limbic layer layers.{src_limbic_exit} has no exit_norm/exit_head weights to transplant"
        )
    for suffix, tensor in limbic_pairs:
        new_state[f"layers.{final_limbic_exit}.{suffix}"] = tensor.detach().clone()

    expansion_meta = {
        "source_layers": src_layers,
        "target_layers": final_target_layers,
        "reflex_exit_layer": reflex_exit,
        "source_limbic_exit_layer": src_limbic_exit,
        "target_limbic_exit_layer": final_limbic_exit,
        "strategy": strategy,
        "smooth_scale": float(smooth_scale),
        "layer_map": layer_map,
        **map_meta,
    }
    return new_state, new_cfg, expansion_meta


def expand_checkpoint_file(
    *,
    input_path: Path,
    output_path: Path,
    target_layers: int | None = None,
    target_config_spec: str | None = None,
    limbic_exit_layer: int | None = None,
    strategy: str = "best_loop",
    loop_range: str | None = None,
    smooth_scale: float = 0.25,
    use_fp8: bool | None = None,
) -> dict[str, Any]:
    """Load a source Triune checkpoint, depth-expand it, and atomically write Schema-v2 output."""
    ckpt = torch.load(input_path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, Mapping) or "model_state" not in ckpt:
        raise ValueError(f"Expected checkpoint dict containing 'model_state' in {input_path}")

    src_state = ckpt["model_state"]
    src_config = ckpt.get("config") or {}
    target_cfg_json = _load_target_json(target_config_spec) if target_config_spec else None

    new_state, new_cfg, exp_meta = expand_state_dict_and_config(
        src_state=src_state,
        src_config=src_config,
        target_layers=target_layers,
        target_config=target_cfg_json,
        limbic_exit_layer=limbic_exit_layer,
        strategy=strategy,
        loop_range=loop_range,
        smooth_scale=smooth_scale,
        use_fp8=use_fp8,
    )
    exp_meta["source_checkpoint"] = str(input_path)
    exp_meta["source_step"] = ckpt.get("step", 0)

    payload = {
        "step": 0,
        "model_state": new_state,
        "optimizer_state": {},
        "loss": None,
        "best_eval_loss": None,
        "config": new_cfg,
        "schema_version": 2,
        "fingerprint": compute_checkpoint_fingerprint(new_cfg),
        "canonical_semantics": extract_canonical_semantics(new_cfg),
        "depth_usage_ema": ckpt.get("depth_usage_ema"),
        "wandb_run_id": None,
        "expansion_metadata": exp_meta,
    }
    saved = _atomic_save_checkpoint(payload, output_path)
    return {
        "output_path": str(saved),
        "source_layers": exp_meta["source_layers"],
        "target_layers": exp_meta["target_layers"],
        "strategy": strategy,
        "layer_map": exp_meta["layer_map"],
        "fingerprint": payload["fingerprint"],
        "param_count": sum(t.numel() for t in new_state.values()),
    }


def _linear_weight(mod: nn.Module) -> torch.Tensor | None:
    if hasattr(mod, "linear") and isinstance(mod.linear, nn.Module):
        return getattr(mod.linear, "weight", None)
    return getattr(mod, "weight", None)


def _scale_projection_(mod: nn.Module | None, scale: float) -> None:
    if mod is None:
        return
    target = mod.linear if hasattr(mod, "linear") and isinstance(mod.linear, nn.Module) else mod
    with torch.no_grad():
        w = getattr(target, "weight", None)
        if isinstance(w, torch.Tensor):
            w.data.mul_(float(scale))
        b = getattr(target, "bias", None)
        if isinstance(b, torch.Tensor):
            b.data.mul_(float(scale))


def score_junkie_v2_loop_layers(model: JunkieV2Transformer) -> dict[int, float]:
    """Score Junkie v2 loop_core blocks by inter-expert specialization and attention energy."""
    scores: dict[int, float] = {}
    for idx, blk in enumerate(model.loop_core):
        w_in: list[torch.Tensor] = []
        w_out: list[torch.Tensor] = []
        if isinstance(blk.ffn, MoE_FFN):
            for exp in blk.ffn.experts:
                w0 = _linear_weight(exp[0])
                w2 = _linear_weight(exp[2])
                if isinstance(w0, torch.Tensor) and w0.ndim >= 2:
                    w_in.append(w0.detach().float().cpu())
                if isinstance(w2, torch.Tensor) and w2.ndim >= 2:
                    w_out.append(w2.detach().float().cpu())
        dispersion = 0.0
        for group in (w_in, w_out):
            if len(group) >= 2:
                dispersion += float(torch.stack(group, dim=0).std(dim=0, unbiased=False).mean().item())
            elif len(group) == 1:
                dispersion += float(group[0].std(unbiased=False).item())

        attn_rms = 0.0
        gla = getattr(getattr(blk, "attn", None), "gla", None)
        if isinstance(gla, nn.Module):
            for proj_name in ("q_proj", "k_proj", "v_proj", "g_proj", "out_proj"):
                pw = _linear_weight(getattr(gla, proj_name, None)) if hasattr(gla, proj_name) else None
                if isinstance(pw, torch.Tensor):
                    attn_rms += float(pw.detach().float().pow(2).mean().sqrt().item())
        scores[idx] = dispersion + 0.1 * attn_rms
    return scores


def compute_junkie_v2_loop_map(
    src_loop_layers: int,
    target_loop_layers: int,
    *,
    strategy: str = "best_loop",
    layer_scores: Mapping[int, float] | None = None,
) -> list[int]:
    """Compute source -> destination mapping for loop_core depth upscaling."""
    src_n = int(src_loop_layers)
    dst_n = int(target_loop_layers)
    if dst_n < src_n:
        raise ValueError(f"target_loop_layers ({dst_n}) must be >= src_loop_layers ({src_n})")
    if dst_n == src_n:
        return list(range(src_n))
    if src_n <= 0:
        raise ValueError(f"Invalid src_loop_layers={src_n}")
    if src_n == 1:
        return [0] * dst_n

    scores = dict(layer_scores or {})
    if strategy == "interleave":
        base = dst_n // src_n
        rem = dst_n % src_n
        reps = [base] * src_n
        if rem > 0:
            ranked = sorted(range(src_n), key=lambda i: (-scores.get(i, 1.0), abs(i - src_n // 2), i))
            for i in ranked[:rem]:
                reps[i] += 1
        out: list[int] = []
        for idx, count in enumerate(reps):
            out.extend([idx] * count)
        return out

    head = [0]
    tail = [src_n - 1]
    middle_needed = dst_n - 2
    core = list(range(1, src_n - 1)) if src_n >= 3 else [0]

    if strategy == "solar_loop":
        chosen = list(core[:middle_needed]) if middle_needed <= len(core) else list(core)
        return head + _tile_contiguous(chosen, middle_needed) + tail

    if strategy == "best_loop":
        win_len = max(1, min(len(core), max((len(core) + 1) // 2, len(core) - 1)))
        best_start = 0
        best_score = float("-inf")
        for start in range(0, len(core) - win_len + 1):
            w = core[start : start + win_len]
            s = sum(scores.get(i, 1.0) for i in w)
            if s > best_score:
                best_score = s
                best_start = start
        best_span = list(core[best_start : best_start + win_len])
        if middle_needed >= len(core):
            extra = middle_needed - len(core)
            middle_seq = list(core) + _tile_contiguous(best_span, extra)
        else:
            middle_seq = list(best_span[:middle_needed])
        return head + middle_seq + tail

    raise ValueError(f"Unsupported loop upscaling strategy {strategy!r}; expected 'best_loop', 'solar_loop', or 'interleave'")


def _reset_cloned_block_caches(blk: nn.Module) -> None:
    gla = getattr(getattr(blk, "attn", None), "gla", None)
    if gla is not None:
        gla._qkvg_packed_storage = None
        gla._eval_w_qkvg = None
        gla._eval_qkvg_sig = None
    if isinstance(getattr(blk, "ffn", None), MoE_FFN):
        blk.ffn._invalidate_packed_caches()


def upcycle_junkie_v2_model(
    model: JunkieV2Transformer,
    *,
    target_loop_layers: int | None = None,
    target_experts: int | None = None,
    target_plastic_experts: int | None = None,
    strategy: str = "best_loop",
    smooth_scale: float = 0.05,
    noise_scale: float = 1e-3,
) -> tuple[JunkieV2Transformer, dict[str, Any]]:
    """Function-preservingly upcycle JunkieV2Transformer via Expert Mitosis + Loop Core DUS."""
    src_tot, src_act = model.compute_exact_params()
    src_loop_layers = len(model.loop_core)
    src_experts = int(model.num_experts)
    src_plastic = int(model.num_plastic_experts)
    src_logic = src_experts - src_plastic

    dst_experts = int(target_experts if target_experts is not None else src_experts)
    dst_plastic = int(target_plastic_experts if target_plastic_experts is not None else src_plastic)
    dst_logic = dst_experts - dst_plastic
    dst_loop_layers = int(target_loop_layers if target_loop_layers is not None else src_loop_layers)

    if dst_experts < src_experts:
        raise ValueError(f"target_experts ({dst_experts}) must be >= current num_experts ({src_experts})")
    if dst_plastic < src_plastic:
        raise ValueError(f"target_plastic_experts ({dst_plastic}) must be >= current num_plastic_experts ({src_plastic})")
    if dst_logic < src_logic:
        raise ValueError(f"target logic experts ({dst_logic}) must be >= current logic experts ({src_logic})")
    if dst_loop_layers < src_loop_layers:
        raise ValueError(f"target_loop_layers ({dst_loop_layers}) must be >= current loop_core length ({src_loop_layers})")

    # Phase A: Split-Plasticity Expert Mitosis
    mitosis_events: list[dict[str, Any]] = []
    if dst_experts > src_experts:
        for l_idx, blk in enumerate(model.loop_core):
            if not isinstance(blk.ffn, MoE_FFN):
                continue
            orig_logic = blk.ffn.num_logic_experts
            orig_plastic = blk.ffn.num_plastic_experts
            cursor = 0
            while blk.ffn.num_logic_experts < dst_logic and orig_logic > 0:
                ev = blk.ffn.split_expert(
                    cursor % orig_logic,
                    noise_scale=noise_scale,
                    max_experts=dst_experts,
                )
                mitosis_events.append({"loop_layer_idx": l_idx, **ev})
                cursor += 1
            p_cursor = 0
            while blk.ffn.num_plastic_experts < dst_plastic and orig_plastic > 0:
                p_idx = blk.ffn.num_logic_experts + (p_cursor % orig_plastic)
                ev = blk.ffn.split_expert(
                    p_idx,
                    noise_scale=noise_scale,
                    max_experts=dst_experts,
                )
                mitosis_events.append({"loop_layer_idx": l_idx, **ev})
                p_cursor += 1

        model.num_experts = dst_experts
        model.num_plastic_experts = dst_plastic
        model.config.num_experts = dst_experts
        model.config.num_plastic_experts = dst_plastic

    # Phase B: Loop Core Depth Up-Scaling
    layer_scores = score_junkie_v2_loop_layers(model)
    loop_map = compute_junkie_v2_loop_map(
        src_loop_layers,
        dst_loop_layers,
        strategy=strategy,
        layer_scores=layer_scores,
    )
    if dst_loop_layers > src_loop_layers:
        tail_src = src_loop_layers - 1
        canonical_pos: dict[int, int] = {}
        for pos, s_idx in enumerate(loop_map):
            if s_idx == tail_src:
                canonical_pos[s_idx] = pos  # Last placement of tail block stays exact/undamped
            elif s_idx not in canonical_pos:
                canonical_pos[s_idx] = pos

        orig_blocks = list(model.loop_core)
        orig_norms = list(model.loop_step_norms)
        new_blocks: list[nn.Module] = []
        new_norms: list[nn.Module] = []
        s_float = float(smooth_scale)
        s_clamped = max(0.0, min(1.0, s_float))

        for pos, s_idx in enumerate(loop_map):
            if canonical_pos.get(s_idx) == pos:
                new_blocks.append(orig_blocks[s_idx])
                new_norms.append(orig_norms[s_idx])
                continue

            cloned_blk = copy.deepcopy(orig_blocks[s_idx])
            cloned_sn = copy.deepcopy(orig_norms[s_idx])
            _reset_cloned_block_caches(cloned_blk)

            if s_float != 1.0:
                gla = getattr(getattr(cloned_blk, "attn", None), "gla", None)
                if gla is not None:
                    _scale_projection_(getattr(gla, "out_proj", None), s_float)
                ffn = getattr(cloned_blk, "ffn", None)
                if isinstance(ffn, MoE_FFN):
                    for exp in ffn.experts:
                        _scale_projection_(exp[2], s_float)
                    if ffn.shared is not None:
                        _scale_projection_(ffn.shared[2], s_float)
                with torch.no_grad():
                    base_w = cloned_sn.base_norm.weight.data
                    base_w.copy_((1.0 - s_clamped) * torch.ones_like(base_w) + s_clamped * base_w)
                    last_mlp = cloned_sn.step_mlp[-1]
                    if getattr(last_mlp, "weight", None) is not None:
                        last_mlp.weight.data.mul_(s_clamped)
                    if getattr(last_mlp, "bias", None) is not None:
                        last_mlp.bias.data.mul_(s_clamped)

            new_blocks.append(cloned_blk)
            new_norms.append(cloned_sn)

        model.loop_core = nn.ModuleList(new_blocks)
        model.loop_step_norms = nn.ModuleList(new_norms)
        model.config.num_loop_layers = dst_loop_layers

    for i, blk in enumerate((*model.prelude, *model.loop_core, *model.coda)):
        blk.layer_idx = i
    model.num_layers = len(model.prelude) + len(model.loop_core) + len(model.coda)
    model.token_embed.weight = model.final_head.weight

    dst_tot, dst_act = model.compute_exact_params()
    upcycle_meta: dict[str, Any] = {
        "architecture": "JunkieV2Transformer",
        "src_total_params": src_tot,
        "src_active_params": src_act,
        "dst_total_params": dst_tot,
        "dst_active_params": dst_act,
        "src_loop_layers": src_loop_layers,
        "dst_loop_layers": len(model.loop_core),
        "src_experts": src_experts,
        "dst_experts": model.num_experts,
        "src_plastic_experts": src_plastic,
        "dst_plastic_experts": model.num_plastic_experts,
        "loop_map": loop_map,
        "layer_scores": {str(k): round(v, 5) for k, v in layer_scores.items()},
        "strategy": strategy,
        "smooth_scale": float(smooth_scale),
        "noise_scale": float(noise_scale),
        "mitosis_events_count": len(mitosis_events),
    }
    return model, upcycle_meta


def _is_junkie_v2_checkpoint(ckpt: Mapping[str, Any]) -> bool:
    cfg = ckpt.get("model_config")
    return "model_state_dict" in ckpt and isinstance(cfg, Mapping) and "num_loop_layers" in cfg


def upcycle_junkie_v2_checkpoint(
    *,
    input_path: Path,
    output_path: Path,
    target_config_spec: str | None = None,
    target_loop_layers: int | None = None,
    target_experts: int | None = None,
    target_plastic_experts: int | None = None,
    strategy: str = "best_loop",
    smooth_scale: float = 0.05,
    noise_scale: float = 1e-3,
    verify_parity: bool = True,
    dynamic_vocab_rules: Path | None = None,
) -> dict[str, Any]:
    """Load a Junkie v2 checkpoint, upcycle experts + loop_core depth, and save a new checkpoint."""
    ckpt = torch.load(input_path, map_location="cpu", weights_only=False)
    if not _is_junkie_v2_checkpoint(ckpt):
        raise ValueError(f"Expected Junkie v2 checkpoint with 'model_state_dict' and 'model_config' in {input_path}")

    raw_cfg = dict(ckpt["model_config"])
    valid_fields = {f.name for f in dataclasses.fields(JunkieV2Config)}
    cfg = JunkieV2Config(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
    model = JunkieV2Transformer(cfg)
    adapted = adapt_state_dict_for_model(ckpt["model_state_dict"], model)
    model.load_state_dict(adapted, strict=True)

    target_cfg_json = _load_target_json(target_config_spec) if target_config_spec else None
    eff_loop_layers = (
        target_loop_layers
        if target_loop_layers is not None
        else (int(target_cfg_json["num_loop_layers"]) if target_cfg_json and "num_loop_layers" in target_cfg_json else None)
    )
    eff_experts = (
        target_experts
        if target_experts is not None
        else (int(target_cfg_json["num_experts"]) if target_cfg_json and "num_experts" in target_cfg_json else None)
    )
    eff_plastic = (
        target_plastic_experts
        if target_plastic_experts is not None
        else (
            int(target_cfg_json["num_plastic_experts"])
            if target_cfg_json and "num_plastic_experts" in target_cfg_json
            else None
        )
    )

    probe_stats: dict[str, float] = {}
    if verify_parity:
        model.eval()
        probe_gen = torch.Generator(device="cpu").manual_seed(2026)
        probe_ids = torch.randint(0, max(2, model.vocab_size), (1, 16), generator=probe_gen, dtype=torch.long)
        probe_tgt = torch.roll(probe_ids, shifts=-1, dims=1)
        with torch.no_grad():
            pre_out = model(
                probe_ids,
                num_loops=2,
                adaptive_halt=False,
                return_dict=True,
                update_stats=False,
                targets=probe_tgt,
            )
            pre_logits = pre_out.logits.float().clone()
            pre_loss = float(pre_out.lm_loss.item()) if pre_out.lm_loss is not None else 0.0

    upcycled, up_meta = upcycle_junkie_v2_model(
        model,
        target_loop_layers=eff_loop_layers,
        target_experts=eff_experts,
        target_plastic_experts=eff_plastic,
        strategy=strategy,
        smooth_scale=smooth_scale,
        noise_scale=noise_scale,
    )

    if verify_parity:
        upcycled.eval()
        with torch.no_grad():
            post_out = upcycled(
                probe_ids,
                num_loops=2,
                adaptive_halt=False,
                return_dict=True,
                update_stats=False,
                targets=probe_tgt,
            )
            post_logits = post_out.logits.float()
            post_loss = float(post_out.lm_loss.item()) if post_out.lm_loss is not None else 0.0
        probe_stats = {
            "probe_logit_max_diff": float((post_logits - pre_logits).abs().max().item()),
            "probe_loss_delta": float(post_loss - pre_loss),
        }
        up_meta.update(probe_stats)

    composite_id_map: dict[int, int] = {}
    if dynamic_vocab_rules is not None:
        rules_path = Path(dynamic_vocab_rules)
        if not rules_path.is_file():
            raise FileNotFoundError(f"--dynamic-vocab-rules not found: {rules_path}")
        dyn_tok = DynamicTokenizer.load_rules(rules_path)
        prev_vocab = int(upcycled.vocab_size)
        composite_id_map = upcycled.extend_vocabulary_for_tokenizer(dyn_tok)
        dst_tot_ext, dst_act_ext = upcycled.compute_exact_params()
        up_meta["dynamic_vocab_rules"] = str(rules_path)
        up_meta["src_vocab_size"] = prev_vocab
        up_meta["dst_vocab_size"] = int(upcycled.vocab_size)
        up_meta["composite_tokens_added"] = int(upcycled.vocab_size - prev_vocab)
        up_meta["dst_total_params"] = dst_tot_ext
        up_meta["dst_active_params"] = dst_act_ext

    up_meta["source_checkpoint"] = str(input_path)
    up_meta["source_step"] = int(ckpt.get("step", 0))
    target_preset = (
        str(target_cfg_json.get("model_name") or target_cfg_json.get("model_id"))
        if target_cfg_json
        else str(ckpt.get("preset") or "junkie-v2-upcycled")
    )
    payload = {
        "step": 0,
        "tokens_seen": int(ckpt.get("tokens_seen", 0)),
        "best_eval_loss": None,
        "sleep_cycles": 0,
        "preset": target_preset,
        "model_config": dataclasses.asdict(upcycled.config),
        "model_state_dict": upcycled.state_dict(),
        "upcycle_metadata": up_meta,
    }
    if composite_id_map:
        payload["composite_id_map"] = composite_id_map
        payload["dynamic_vocab_rules"] = str(dynamic_vocab_rules)
    saved = _atomic_save_checkpoint(payload, output_path)
    return {
        "output_path": str(saved),
        "preset": target_preset,
        **up_meta,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Expand a Triune or Junkie v2 checkpoint via DUS + Expert Mitosis")
    parser.add_argument("--input", "-i", type=Path, required=True, help="Source .pt checkpoint")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Destination expanded .pt checkpoint")
    parser.add_argument("--target-config", type=str, default=None, help="Target config JSON or preset stem")
    parser.add_argument("--target-layers", type=int, default=None, help="Target layer count (Triune checkpoints)")
    parser.add_argument("--target-loop-layers", type=int, default=None, help="Target loop_core layers (Junkie v2)")
    parser.add_argument("--target-experts", type=int, default=None, help="Target routed experts per loop layer (Junkie v2)")
    parser.add_argument("--target-plastic-experts", type=int, default=None, help="Target plastic experts per loop layer (Junkie v2)")
    parser.add_argument("--limbic-exit-layer", type=int, default=None, help="Override target limbic_exit_layer (Triune)")
    parser.add_argument("--strategy", choices=("best_loop", "solar_loop", "interleave"), default="best_loop")
    parser.add_argument("--loop-range", type=str, default=None, help="Optional explicit inclusive START:END MoE range (Triune)")
    parser.add_argument("--smooth-scale", type=float, default=None, help="Residual scale on duplicate blocks (default 0.25 Triune / 0.05 Junkie v2)")
    parser.add_argument("--noise-scale", type=float, default=1e-3, help="Orthogonal symmetry-breaking scale for Expert Mitosis")
    parser.add_argument("--use-fp8", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--dynamic-vocab-rules", type=Path, default=None, help="Optional frozen DynamicTokenizer JSON rules to extend vocabulary cleanly")
    args = parser.parse_args(argv)

    peek = torch.load(args.input, map_location="cpu", weights_only=False)
    if isinstance(peek, Mapping) and _is_junkie_v2_checkpoint(peek):
        eff_smooth = 0.05 if args.smooth_scale is None else float(args.smooth_scale)
        summary = upcycle_junkie_v2_checkpoint(
            input_path=args.input,
            output_path=args.output,
            target_config_spec=args.target_config,
            target_loop_layers=args.target_loop_layers,
            target_experts=args.target_experts,
            target_plastic_experts=args.target_plastic_experts,
            strategy=args.strategy,
            smooth_scale=eff_smooth,
            noise_scale=float(args.noise_scale),
            dynamic_vocab_rules=args.dynamic_vocab_rules,
        )
    else:
        if args.strategy == "interleave":
            raise ValueError("--strategy interleave is only supported for Junkie v2 checkpoints")
        eff_smooth = 0.25 if args.smooth_scale is None else float(args.smooth_scale)
        summary = expand_checkpoint_file(
            input_path=args.input,
            output_path=args.output,
            target_layers=args.target_layers,
            target_config_spec=args.target_config,
            limbic_exit_layer=args.limbic_exit_layer,
            strategy=args.strategy,
            loop_range=args.loop_range,
            smooth_scale=eff_smooth,
            use_fp8=args.use_fp8,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

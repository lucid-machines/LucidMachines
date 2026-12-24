"""Callable checkpoint loading and text generation utilities."""

from __future__ import annotations

import dataclasses
import gc
import os
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from .cli import resolve_default_checkpoint as resolve_default_checkpoint
from .configs.config import build_config
from .data.tokenizer import load_tokenizer
from .model.factory import build_model

_GEMMA_RMS_NORM_CLASSES = frozenset({"GemmaRMSNorm", "Gemma2RMSNorm", "Gemma3RMSNorm"})
_STD_RMS_NORM_CLASSES = frozenset({"LlamaRMSNorm", "Qwen2RMSNorm", "Qwen3RMSNorm", "MistralRMSNorm"})
_SUPPORTED_HF_CG_CLASSES = frozenset(
    {
        "Gemma3ForCausalLM",
        "Gemma2ForCausalLM",
        "Qwen2ForCausalLM",
        "Qwen3ForCausalLM",
        "LlamaForCausalLM",
        "MistralForCausalLM",
    }
)
_LUCID_STATIC_CACHE_CLS = None


def _torch_load_cpu(path: str | Path, *, weights_only: bool = True, mmap: bool = False) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=weights_only, mmap=mmap)
    except RuntimeError as exc:
        msg = str(exc).lower()
        if mmap and ("zip" in msg or "mmap" in msg or "legacy" in msg):
            return torch.load(path, map_location="cpu", weights_only=weights_only, mmap=False)
        raise


def safe_torch_load(path: str | Path, *, mmap: bool = False) -> Any:
    """Load PyTorch checkpoints with ``weights_only=True``, allowlisting NumPy RNG globals if needed."""
    try:
        return _torch_load_cpu(path, weights_only=True, mmap=mmap)
    except Exception:
        allowed: list[Any] = []
        try:
            import numpy as np

            allowed.extend([np.ndarray, np.dtype])
            for mod_attr in ("_core", "core"):
                sub = getattr(np, mod_attr, None)
                ma = getattr(sub, "multiarray", None) if sub is not None else None
                if ma is not None:
                    for fn_name in ("_reconstruct", "scalar"):
                        fn = getattr(ma, fn_name, None)
                        if fn is not None:
                            allowed.append(fn)
            dtypes_mod = getattr(np, "dtypes", None)
            if dtypes_mod is not None:
                u32 = getattr(dtypes_mod, "UInt32DType", None)
                if u32 is not None:
                    allowed.append(u32)
        except Exception:
            pass
        if not allowed or not hasattr(torch.serialization, "safe_globals"):
            raise
        with torch.serialization.safe_globals(allowed):
            return _torch_load_cpu(path, weights_only=True, mmap=mmap)


def is_junkie_v2_checkpoint(checkpoint: Mapping[str, Any]) -> bool:
    """Return True if a checkpoint payload stores JunkieV2Transformer weights & model_config."""
    cfg = checkpoint.get("model_config")
    return "model_state_dict" in checkpoint and isinstance(cfg, Mapping) and "num_loop_layers" in cfg


def _materialize_meta_buffers(model: torch.nn.Module, device: torch.device | str = "cpu") -> None:
    """Recompute or zero-initialize any non-persistent meta-device buffers left after assign=True loading."""
    from .model.rotary import RotaryEmbedding

    target_dev = torch.device(device)
    for mod in model.modules():
        if isinstance(mod, RotaryEmbedding):
            if any(
                (buf := getattr(mod, bname, None)) is not None and buf.device.type == "meta"
                for bname in ("inv_freq", "cos_cached", "sin_cached")
            ):
                inv_freq = 1.0 / (
                    mod.base ** (torch.arange(0, mod.dim, 2, device=target_dev, dtype=torch.float32) / mod.dim)
                )
                t = torch.arange(mod.max_seq_len, device=target_dev, dtype=torch.float32)
                freqs = torch.einsum("i,j->ij", t, inv_freq)
                emb = torch.cat((freqs, freqs), dim=-1)
                mod.register_buffer("inv_freq", inv_freq, persistent=False)
                mod.register_buffer("cos_cached", emb.cos(), persistent=False)
                mod.register_buffer("sin_cached", emb.sin(), persistent=False)

        for bname, buf in list(mod.named_buffers(recurse=False)):
            if buf is not None and buf.device.type == "meta":
                mod.register_buffer(
                    bname,
                    torch.zeros(buf.shape, dtype=buf.dtype, device=target_dev),
                    persistent=bname not in mod._non_persistent_buffers_set,
                )


def build_junkie_v2_from_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    vocab_size_fallback: int = 32000,
    device: torch.device,
    dtype: torch.dtype | None = None,
    low_cpu_mem: bool = True,
) -> torch.nn.Module:
    """Construct a JunkieV2Transformer and load weights from a Junkie v2 checkpoint dict."""
    from .model.junkie_v2 import (
        JunkieV2Config,
        JunkieV2Transformer,
        adapt_state_dict_for_model,
    )

    raw_cfg = dict(checkpoint.get("model_config") or {})
    valid_fields = {f.name for f in dataclasses.fields(JunkieV2Config)}
    filtered = {k: v for k, v in raw_cfg.items() if k in valid_fields}
    filtered["vocab_size"] = int(raw_cfg.get("vocab_size", vocab_size_fallback))
    has_engram_gate = any(str(k).startswith("engram_gate.") for k in checkpoint["model_state_dict"])
    has_ep_cross = any(str(k).startswith("episodic_cross_attn.") for k in checkpoint["model_state_dict"])
    has_calm_fuser = any(str(k).startswith("calm_logit_fuser.") for k in checkpoint["model_state_dict"])
    has_pointer_copy = any(
        str(k).startswith("pointer_copy_head.") or str(k).startswith("_orig_mod.pointer_copy_head.")
        for k in checkpoint["model_state_dict"]
    )
    filtered["use_memory_gate"] = bool(raw_cfg.get("use_memory_gate", False) or has_engram_gate)
    filtered["use_episodic_cross_attn"] = bool(raw_cfg.get("use_episodic_cross_attn", False) or has_ep_cross)
    filtered["use_calm_logit_fuser"] = bool(raw_cfg.get("use_calm_logit_fuser", False) or has_calm_fuser)
    filtered["use_pointer_copy"] = bool(has_pointer_copy)
    if has_pointer_copy and "pointer_copy_dim" not in filtered:
        ptr_q = checkpoint["model_state_dict"].get("pointer_copy_head.q_proj.weight")
        if isinstance(ptr_q, torch.Tensor) and ptr_q.ndim == 2:
            filtered["pointer_copy_dim"] = int(ptr_q.shape[0])
    if device.type != "cuda":
        filtered["use_fp4"] = False
        filtered["use_fp8"] = False
    cfg = JunkieV2Config(**filtered)

    target_dtype: torch.dtype | None = dtype
    if target_dtype is None and device.type == "cuda" and torch.cuda.is_bf16_supported():
        target_dtype = torch.bfloat16

    if low_cpu_mem:
        init_dtype = target_dtype
        if init_dtype is None:
            init_dtype = next(
                (v.dtype for v in checkpoint["model_state_dict"].values() if isinstance(v, torch.Tensor) and v.is_floating_point()),
                torch.float32,
            )
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(init_dtype)
        try:
            with torch.device("meta"):
                model = JunkieV2Transformer(cfg)
        finally:
            torch.set_default_dtype(prev_dtype)
        adapted = adapt_state_dict_for_model(checkpoint["model_state_dict"], model)
        model.load_state_dict(adapted, strict=True, assign=True)
        _materialize_meta_buffers(model, device="cpu")
        if (
            hasattr(model, "token_embed")
            and hasattr(model, "final_head")
            and model.token_embed.weight.shape == model.final_head.weight.shape
            and model.token_embed.weight.data_ptr() != model.final_head.weight.data_ptr()
            and torch.equal(model.token_embed.weight, model.final_head.weight)
        ):
            model.token_embed.weight = model.final_head.weight
        remaining_meta = [n for n, p in model.named_parameters() if p.device.type == "meta"] + [
            n for n, b in model.named_buffers() if b.device.type == "meta"
        ]
        if remaining_meta:
            raise RuntimeError(f"Unmaterialized meta tensors remain after checkpoint load: {remaining_meta[:8]}")
        if device.type != "cpu":
            model = model.to(device=device, dtype=target_dtype) if target_dtype is not None else model.to(device)
        elif target_dtype is not None:
            model = model.to(dtype=target_dtype)
    else:
        model = JunkieV2Transformer(cfg)
        adapted = adapt_state_dict_for_model(checkpoint["model_state_dict"], model)
        model.load_state_dict(adapted, strict=True)
        if target_dtype is not None:
            model = model.to(device=device, dtype=target_dtype)
        else:
            model = model.to(device)

    model.eval()
    model._is_lucid = True
    model._is_junkie_v2 = True
    return model


_SWIGLU_MLP_CLASSES = frozenset({
    "LlamaMLP",
    "Qwen2MLP",
    "Qwen3MLP",
    "MistralMLP",
    "GemmaMLP",
    "Gemma2MLP",
})


def patch_hf_model_fast_kernels(
    model: torch.nn.Module,
    *,
    for_training: bool = False,
) -> torch.nn.Module:
    """Patch eager HF RMSNorm and SwiGLU MLP layers with fused ``F.rms_norm`` & Triton ``fast_swiglu``.

    - For ``for_training=False`` (inference): preserves gradient-enabled fallback on RMSNorm and caches
      pre-shifted ``(1 + weight)`` Gemma scales as non-persistent buffers.
    - For ``for_training=True`` (LoRA/QLoRA fine-tuning): keeps Gemma ``(1 + weight)`` differentiable
      and patches SiLU-gated MLPs (``gate_proj``, ``up_proj``, ``down_proj``) to ``fast_swiglu``,
      working seamlessly even after ``LoRALayer`` wraps the projections.
    """
    if getattr(model, "_streaming_engine", None) is not None or getattr(model, "_layer_streaming_active", False):
        return model

    has_f_rms = hasattr(F, "rms_norm")
    try:
        from lucid_machines.kernels.fast_swiglu import fast_swiglu as _fast_swiglu
    except Exception:
        _fast_swiglu = None

    for mod in model.modules():
        cls_name = type(mod).__name__

        # 1. RMSNorm fusion (std + Gemma 1+weight)
        if has_f_rms and not getattr(mod, "_lm_rms_fused", False):
            is_gemma = cls_name in _GEMMA_RMS_NORM_CLASSES
            if is_gemma or cls_name in _STD_RMS_NORM_CLASSES:
                weight = getattr(mod, "weight", None)
                if (
                    isinstance(weight, torch.Tensor)
                    and weight.ndim == 1
                    and weight.numel() > 0
                    and weight.device.type != "meta"
                ):
                    eps = float(getattr(mod, "eps", getattr(mod, "variance_epsilon", 1e-6)))
                    norm_shape = (int(weight.shape[0]),)
                    orig_forward = mod.forward

                    if is_gemma:
                        if for_training:
                            def _train_gemma_rms(x: torch.Tensor, _m=mod, _shape=norm_shape, _eps=eps):
                                w = (1.0 + _m.weight.float()).to(device=x.device, dtype=x.dtype)
                                out = F.rms_norm(x, _shape, w, _eps)
                                return out if out.dtype == x.dtype else out.to(dtype=x.dtype)

                            mod.forward = _train_gemma_rms
                        else:
                            w_eff = (1.0 + weight.detach().float()).to(dtype=weight.dtype, device=weight.device)
                            mod.register_buffer("_lm_w_eff", w_eff, persistent=False)

                            def _fused_gemma_rms(x: torch.Tensor, _m=mod, _orig=orig_forward, _shape=norm_shape, _eps=eps):
                                if torch.is_grad_enabled() or _m.training:
                                    return _orig(x)
                                w = _m._lm_w_eff
                                if w.device != x.device or w.dtype != x.dtype:
                                    w = (1.0 + _m.weight.detach().float()).to(device=x.device, dtype=x.dtype)
                                out = F.rms_norm(x, _shape, w, _eps)
                                return out if out.dtype == x.dtype else out.to(dtype=x.dtype)

                            mod.forward = _fused_gemma_rms
                    else:
                        if for_training:
                            def _train_std_rms(x: torch.Tensor, _m=mod, _shape=norm_shape, _eps=eps):
                                w = _m.weight
                                if w.dtype != x.dtype:
                                    w = w.to(dtype=x.dtype)
                                out = F.rms_norm(x, _shape, w, _eps)
                                return out if out.dtype == x.dtype else out.to(dtype=x.dtype)

                            mod.forward = _train_std_rms
                        else:
                            def _fused_std_rms(x: torch.Tensor, _m=mod, _orig=orig_forward, _shape=norm_shape, _eps=eps):
                                if torch.is_grad_enabled() or _m.training:
                                    return _orig(x)
                                w = _m.weight
                                if w.dtype != x.dtype:
                                    w = w.to(dtype=x.dtype)
                                out = F.rms_norm(x, _shape, w, _eps)
                                return out if out.dtype == x.dtype else out.to(dtype=x.dtype)

                            mod.forward = _fused_std_rms
                    mod._lm_rms_fused = True

        # 2. Triton SwiGLU MLP fusion (+ optional Gate+Up linear packing for inference)
        if _fast_swiglu is not None and cls_name in _SWIGLU_MLP_CLASSES and not getattr(mod, "_lm_swiglu_fused", False):
            act_fn = getattr(mod, "act_fn", None)
            act_name = type(act_fn).__name__.lower() if act_fn is not None else ""
            is_silu = isinstance(act_fn, torch.nn.SiLU) or act_name == "siluactivation"
            if (
                is_silu
                and hasattr(mod, "gate_proj")
                and hasattr(mod, "up_proj")
                and hasattr(mod, "down_proj")
            ):
                # Pack Gate+Up into a single linear projection by default for inference
                # (opt out via LUCID_MACHINES_PACK_HF_GATE_UP=0). Releases unfused buffers
                # immediately so VRAM footprint stays identical while halving MLP launches.
                if not for_training and os.environ.get("LUCID_MACHINES_PACK_HF_GATE_UP", "1") != "0":
                    gp, up = mod.gate_proj, mod.up_proj
                    fused_gu = None
                    try:
                        if (
                            type(gp) is type(up)
                            and type(gp).__name__ == "NVFP4Linear"
                            and getattr(gp, "hadamard", False) == getattr(up, "hadamard", False)
                            and gp.bias is None
                            and up.bias is None
                            and gp.packed_weight.numel() > 0
                            and up.packed_weight.numel() > 0
                            and gp.in_features == up.in_features
                        ):
                            fused_gu = type(gp).empty_skeleton(
                                gp.in_features,
                                gp.out_features + up.out_features,
                                bias=False,
                                dtype=gp.dtype,
                                hadamard=gp.hadamard,
                            )
                            fused_gu.packed_weight = torch.cat([gp.packed_weight, up.packed_weight], dim=0).contiguous()
                            fused_gu.scale = torch.cat([gp.scale, up.scale], dim=0).contiguous()
                        elif (
                            type(gp) is type(up)
                            and type(gp).__name__ == "GGMLQuantLinear"
                            and gp.ggml_type == up.ggml_type
                            and gp.bias is None
                            and up.bias is None
                            and gp.packed_weight.numel() > 0
                            and up.packed_weight.numel() > 0
                            and gp.in_features == up.in_features
                        ):
                            fused_gu = type(gp).empty_skeleton(
                                gp.in_features,
                                gp.out_features + up.out_features,
                                gp.ggml_type,
                                bias=False,
                                dtype=gp.dtype,
                            )
                            fused_gu.packed_weight = torch.cat([gp.packed_weight, up.packed_weight], dim=0).contiguous()
                        elif (
                            type(gp) is torch.nn.Linear
                            and type(up) is torch.nn.Linear
                            and gp.bias is None
                            and up.bias is None
                            and gp.weight.device.type != "meta"
                            and gp.in_features == up.in_features
                            and gp.weight.dtype == up.weight.dtype
                            and gp.weight.device == up.weight.device
                        ):
                            fused_gu = torch.nn.Linear(
                                gp.in_features,
                                gp.out_features + up.out_features,
                                bias=False,
                                device=gp.weight.device,
                                dtype=gp.weight.dtype,
                            )
                            with torch.no_grad():
                                fused_gu.weight.copy_(torch.cat([gp.weight, up.weight], dim=0))
                    except Exception:
                        fused_gu = None

                    if fused_gu is not None:
                        gate_dim = int(gp.out_features)
                        mod._lm_gate_up_fused = fused_gu
                        mod._lm_gate_dim = gate_dim
                        # Release redundant unfused buffers so VRAM footprint stays identical
                        del mod.gate_proj
                        del mod.up_proj

                        def _fused_packed_swiglu_mlp(
                            x: torch.Tensor, _m=mod, _sw=_fast_swiglu, _g=gate_dim
                        ):
                            gu = _m._lm_gate_up_fused(x)
                            return _m.down_proj(_sw(gu[..., :_g], gu[..., _g:]))

                        mod.forward = _fused_packed_swiglu_mlp
                        mod._lm_swiglu_fused = True
                        mod._lm_gate_up_packed = True
                        continue

                def _fused_swiglu_mlp(x: torch.Tensor, _m=mod, _sw=_fast_swiglu):
                    return _m.down_proj(_sw(_m.gate_proj(x), _m.up_proj(x)))

                mod.forward = _fused_swiglu_mlp
                mod._lm_swiglu_fused = True

        # 3. Fused QKV linear packing for inference (cuts 3 GEMVs -> 1 per attention layer)
        if (
            not for_training
            and os.environ.get("LUCID_MACHINES_PACK_HF_QKV", "1") != "0"
            and not getattr(mod, "_lm_qkv_packed", False)
            and hasattr(mod, "q_proj")
            and hasattr(mod, "k_proj")
            and hasattr(mod, "v_proj")
        ):
            qp, kp, vp = mod.q_proj, mod.k_proj, mod.v_proj
            fused_qkv = None
            try:
                same_type = type(qp) is type(kp) is type(vp)
                no_bias = (
                    getattr(qp, "bias", None) is None
                    and getattr(kp, "bias", None) is None
                    and getattr(vp, "bias", None) is None
                )
                same_in = (
                    getattr(qp, "in_features", None) is not None
                    and qp.in_features == kp.in_features == vp.in_features
                )
                if same_type and no_bias and same_in:
                    total_out = int(qp.out_features) + int(kp.out_features) + int(vp.out_features)
                    if (
                        type(qp).__name__ == "NVFP4Linear"
                        and getattr(qp, "hadamard", False)
                        == getattr(kp, "hadamard", False)
                        == getattr(vp, "hadamard", False)
                        and qp.packed_weight.numel() > 0
                        and kp.packed_weight.numel() > 0
                        and vp.packed_weight.numel() > 0
                    ):
                        fused_qkv = type(qp).empty_skeleton(
                            qp.in_features,
                            total_out,
                            bias=False,
                            dtype=qp.dtype,
                            hadamard=qp.hadamard,
                        )
                        fused_qkv.packed_weight = torch.cat(
                            [qp.packed_weight, kp.packed_weight, vp.packed_weight], dim=0
                        ).contiguous()
                        fused_qkv.scale = torch.cat([qp.scale, kp.scale, vp.scale], dim=0).contiguous()
                    elif (
                        type(qp) is torch.nn.Linear
                        and qp.weight.device.type != "meta"
                        and qp.weight.dtype == kp.weight.dtype == vp.weight.dtype
                        and qp.weight.device == kp.weight.device == vp.weight.device
                    ):
                        fused_qkv = torch.nn.Linear(
                            qp.in_features,
                            total_out,
                            bias=False,
                            device=qp.weight.device,
                            dtype=qp.weight.dtype,
                        )
                        with torch.no_grad():
                            fused_qkv.weight.copy_(torch.cat([qp.weight, kp.weight, vp.weight], dim=0))
            except Exception:
                fused_qkv = None

            if fused_qkv is not None:
                q_dim = int(qp.out_features)
                k_dim = int(kp.out_features)
                v_dim = int(vp.out_features)
                in_dim = int(qp.in_features)
                mod._lm_qkv_fused = fused_qkv
                mod._lm_qkv_dims = (q_dim, k_dim, v_dim)
                # Shared per-layer call cache; works transparently inside CUDA Graphs (zero-copy narrow views)
                qkv_state: dict = {"x": None, "out": None}

                class _QKVSliceProxy(torch.nn.Module):
                    def __init__(
                        self,
                        fused_proj: torch.nn.Module,
                        state_dict: dict,
                        in_feat: int,
                        start: int,
                        length: int,
                        *,
                        clear_after: bool = False,
                    ):
                        super().__init__()
                        # Store fused_proj outside _modules to avoid duplicating parameters in state_dict
                        object.__setattr__(self, "_fused_proj", fused_proj)
                        object.__setattr__(self, "_state", state_dict)
                        self._start = start
                        self._length = length
                        self._clear_after = clear_after
                        self.in_features = in_feat
                        self.out_features = length

                    def forward(self, x: torch.Tensor) -> torch.Tensor:
                        st = self._state
                        out = st["out"]
                        if out is None or st["x"] is not x:
                            out = self._fused_proj(x)
                            st["x"] = x
                            st["out"] = out
                        res = out.narrow(-1, self._start, self._length)
                        if self._clear_after:
                            st["x"] = None
                            st["out"] = None
                        return res

                del mod.q_proj
                del mod.k_proj
                del mod.v_proj
                mod.q_proj = _QKVSliceProxy(fused_qkv, qkv_state, in_dim, 0, q_dim, clear_after=False)
                mod.k_proj = _QKVSliceProxy(fused_qkv, qkv_state, in_dim, q_dim, k_dim, clear_after=False)
                mod.v_proj = _QKVSliceProxy(fused_qkv, qkv_state, in_dim, q_dim + k_dim, v_dim, clear_after=True)
                mod._lm_qkv_packed = True

    return model


def optimize_hf_model_for_inference(model: torch.nn.Module) -> torch.nn.Module:
    """Patch eager HF RMSNorm and SiLU SwiGLU MLP layers for fast inference."""
    return patch_hf_model_fast_kernels(model, for_training=False)


def _get_static_cache_cls():
    global _LUCID_STATIC_CACHE_CLS
    if _LUCID_STATIC_CACHE_CLS is not None:
        return _LUCID_STATIC_CACHE_CLS
    from transformers.cache_utils import Cache

    class _LucidStaticCache(Cache):
        """Pre-allocated static KV cache supporting multi-token prefill and 1-token CUDA-graph decode."""

        def __init__(
            self,
            n_layers: int,
            n_kv_heads: int,
            head_dim: int,
            max_cache_len: int,
            dtype: torch.dtype,
            device: torch.device,
        ) -> None:
            self.layers = []
            self.keys = [
                torch.zeros(1, n_kv_heads, max_cache_len, head_dim, dtype=dtype, device=device) for _ in range(n_layers)
            ]
            self.values = [
                torch.zeros(1, n_kv_heads, max_cache_len, head_dim, dtype=dtype, device=device) for _ in range(n_layers)
            ]
            self._max_cache_len = int(max_cache_len)
            self._n_layers = int(n_layers)
            self._seen = 0
            self._prefill_mode = True
            self._write_pos = torch.zeros(1, dtype=torch.long, device=device)

        @property
        def max_cache_len(self) -> int:
            return self._max_cache_len

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            k_buf = self.keys[layer_idx]
            if key_states.dtype != k_buf.dtype:
                key_states = key_states.to(dtype=k_buf.dtype)
                value_states = value_states.to(dtype=k_buf.dtype)
            if self._prefill_mode:
                seq_len = key_states.shape[2]
                start = self._seen
                k_buf[:, :, start : start + seq_len].copy_(key_states)
                self.values[layer_idx][:, :, start : start + seq_len].copy_(value_states)
                return k_buf[:, :, : start + seq_len], self.values[layer_idx][:, :, : start + seq_len]
            k_buf.index_copy_(2, self._write_pos, key_states)
            self.values[layer_idx].index_copy_(2, self._write_pos, value_states)
            return k_buf, self.values[layer_idx]

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self._seen

        def get_max_cache_shape(self, layer_idx: int = 0) -> int:
            return self._max_cache_len

        def get_mask_sizes(self, q_len_or_pos, layer_idx: int = 0) -> tuple[int, int]:
            q_len = int(q_len_or_pos.shape[0]) if hasattr(q_len_or_pos, "shape") else int(q_len_or_pos)
            return (self._seen + q_len if self._prefill_mode else self._max_cache_len), 0

        def __len__(self) -> int:
            return self._n_layers

    _LUCID_STATIC_CACHE_CLS = _LucidStaticCache
    return _LUCID_STATIC_CACHE_CLS


class _HFCUDAGraphDecodeRunner:
    """Captures 1-token HF autoregressive decode into a CUDA Graph over preallocated static KV/mask buffers."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        max_cache_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        cfg = getattr(getattr(model, "config", None), "text_config", getattr(model, "config", None))
        n_layers = int(getattr(cfg, "num_hidden_layers", 0))
        n_heads = int(getattr(cfg, "num_attention_heads", 1))
        n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_heads))
        head_dim = int(getattr(cfg, "head_dim", int(getattr(cfg, "hidden_size", n_heads)) // max(1, n_heads)))

        cache_cls = _get_static_cache_cls()
        self.model = model
        self.device = device
        self.dtype = dtype
        self.max_cache_len = int(max_cache_len)
        self.cache = cache_cls(n_layers, n_kv_heads, head_dim, self.max_cache_len, dtype, device)
        self.sliding_window: int | None = getattr(cfg, "sliding_window", None)
        has_layer_types = bool(getattr(cfg, "layer_types", None))
        self.neg_inf = float(torch.finfo(dtype).min)

        self.full_mask = torch.full((1, 1, 1, self.max_cache_len), self.neg_inf, dtype=dtype, device=device)
        self.slide_mask = (
            torch.full((1, 1, 1, self.max_cache_len), self.neg_inf, dtype=dtype, device=device)
            if self.sliding_window is not None
            else None
        )
        if has_layer_types:
            attn_arg: Any = {"full_attention": self.full_mask}
            if self.slide_mask is not None:
                attn_arg["sliding_attention"] = self.slide_mask
            self.attn_arg = attn_arg
        else:
            self.attn_arg = self.slide_mask if self.sliding_window is not None else self.full_mask

        self.static_tok = torch.zeros((1, 1), dtype=torch.long, device=device)
        self.static_pos = torch.zeros((1, 1), dtype=torch.long, device=device)
        self._graph: torch.cuda.CUDAGraph | None = None
        self._static_out: torch.Tensor | None = None
        # Fixed K=5 (1 current + 4 draft) CUDA Graph verifier for lossless prompt-lookup speculation
        self._verify_k = 5
        self._verify_tok = torch.zeros((1, self._verify_k), dtype=torch.long, device=device)
        self._verify_pos = torch.zeros((1, self._verify_k), dtype=torch.long, device=device)
        self._verify_write_pos = torch.zeros((self._verify_k,), dtype=torch.long, device=device)
        self._verify_mask = torch.full(
            (1, 1, self._verify_k, self.max_cache_len), self.neg_inf, dtype=dtype, device=device
        )
        self._verify_causal = torch.triu(
            torch.full((self._verify_k, self._verify_k), self.neg_inf, dtype=dtype, device=device), diagonal=1
        )
        self._verify_arange = torch.arange(self._verify_k, dtype=torch.long, device=device)
        self._verify_attn_arg: Any = (
            {"full_attention": self._verify_mask} if has_layer_types else self._verify_mask
        )
        self._verify_graph: torch.cuda.CUDAGraph | None = None
        self._verify_out: torch.Tensor | None = None
        self._cached_prefix_ids: list[int] = []
        self._prompt_len = 0
        self._prompt_logits = None
        self.prefix_cache_hits: int = 0
        self.prefix_tokens_reused: int = 0
        self.last_prefix_reused: int = 0

    def _clear_exit_acts(self) -> None:
        exit_mgr = getattr(self.model, "_exit_manager", None)
        acts = getattr(exit_mgr, "intermediate_activations", None) if exit_mgr is not None else None
        if isinstance(acts, dict):
            acts.clear()

    def capture(self) -> None:
        self.full_mask.fill_(self.neg_inf)
        self.full_mask[0, 0, 0, 0] = 0.0
        if self.slide_mask is not None:
            self.slide_mask.fill_(self.neg_inf)
            self.slide_mask[0, 0, 0, 0] = 0.0

        self.cache._prefill_mode = False
        self.cache._seen = 1
        # Dedicated scratch slot at max_cache_len - 1 prevents capture/warmup from mutating active KV slots.
        self.cache._write_pos.fill_(self.max_cache_len - 1)
        self.static_pos.fill_(0)
        self.static_tok.fill_(0)

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.amp.autocast("cuda", enabled=False):
            for _ in range(2):
                _ = self.model(
                    input_ids=self.static_tok,
                    attention_mask=self.attn_arg,
                    position_ids=self.static_pos,
                    past_key_values=self.cache,
                    use_cache=True,
                )
                self._clear_exit_acts()
        torch.cuda.current_stream(self.device).wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.amp.autocast("cuda", enabled=False):
            self._static_out = self.model(
                input_ids=self.static_tok,
                attention_mask=self.attn_arg,
                position_ids=self.static_pos,
                past_key_values=self.cache,
                use_cache=True,
            ).logits
        self._clear_exit_acts()
        self._graph = graph

        # Capture fixed K=5 parallel verification graph (skipped if sliding_window is active)
        if self.slide_mask is None and self.max_cache_len > self._verify_k + 2:
            try:
                scratch_start = self.max_cache_len - self._verify_k - 1
                self._verify_mask.fill_(self.neg_inf)
                self._verify_mask[0, 0, :, : self._verify_k].copy_(self._verify_causal)
                self._verify_tok.fill_(0)
                self._verify_pos.copy_(self._verify_arange.unsqueeze(0))
                self._verify_write_pos.copy_(self._verify_arange + scratch_start)
                orig_wp = self.cache._write_pos
                self.cache._write_pos = self._verify_write_pos
                self.cache._prefill_mode = False
                self.cache._seen = self._verify_k

                v_stream = torch.cuda.Stream(device=self.device)
                v_stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(v_stream), torch.amp.autocast("cuda", enabled=False):
                    for _ in range(2):
                        _ = self.model(
                            input_ids=self._verify_tok,
                            attention_mask=self._verify_attn_arg,
                            position_ids=self._verify_pos,
                            past_key_values=self.cache,
                            use_cache=True,
                        )
                        self._clear_exit_acts()
                torch.cuda.current_stream(self.device).wait_stream(v_stream)

                v_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(v_graph), torch.amp.autocast("cuda", enabled=False):
                    self._verify_out = self.model(
                        input_ids=self._verify_tok,
                        attention_mask=self._verify_attn_arg,
                        position_ids=self._verify_pos,
                        past_key_values=self.cache,
                        use_cache=True,
                    ).logits
                self._clear_exit_acts()
                self.cache._write_pos = orig_wp
                self._verify_graph = v_graph
            except Exception:
                self._verify_graph = None
                self._verify_out = None

    def reset_prefix_cache(self) -> None:
        self._cached_prefix_ids = []
        self._prompt_logits = None
        self._prompt_len = 0
        self.last_prefix_reused = 0

    def _prefill_forward(self, chunk_ids: torch.Tensor):
        try:
            return self.model(input_ids=chunk_ids, past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        except TypeError:
            return self.model(input_ids=chunk_ids, past_key_values=self.cache, use_cache=True)

    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        prompt_len = int(input_ids.shape[1])
        prompt_ids_list = input_ids[0].tolist() if prompt_len > 0 else []
        # Replaying just the last token can round differently from batched
        # BF16 prefill. Decode only appends KV slots, so the prompt is intact.
        if (self._prompt_logits is not None and self._prompt_len == prompt_len
                and self._cached_prefix_ids[:prompt_len] == prompt_ids_list):
            self.prefix_cache_hits += 1
            self.prefix_tokens_reused += prompt_len
            self.last_prefix_reused = prompt_len
            self.cache._seen = prompt_len
            del self._cached_prefix_ids[prompt_len:]
            self.full_mask[..., prompt_len:] = self.neg_inf
            if self.slide_mask is not None and self.sliding_window is not None:
                self.slide_mask.fill_(self.neg_inf)
                self.slide_mask[..., max(0, prompt_len - self.sliding_window):prompt_len] = 0.0
            self._clear_exit_acts()
            return self._prompt_logits.clone()
        common = 0
        if self._cached_prefix_ids and prompt_len > 1:
            max_check = min(len(self._cached_prefix_ids), prompt_len - 1, self.max_cache_len - 2)
            while common < max_check and self._cached_prefix_ids[common] == prompt_ids_list[common]:
                common += 1

        self.reset_prefix_cache()  # A failed forward may partially overwrite KV.
        self.cache._prefill_mode = True
        self._clear_exit_acts()
        if common > 0:
            # Reuse KV cache slots [0:common] and only run prefill on the new suffix!
            self.prefix_cache_hits += 1
            self.prefix_tokens_reused += common
            self.last_prefix_reused = common
            self.cache._seen = common
            # Ensure mask marks [0:common] active and [common:] masked
            self.full_mask[0, 0, 0, :common] = 0.0
            self.full_mask[0, 0, 0, common:] = self.neg_inf
            if self.slide_mask is not None and self.sliding_window is not None:
                self.slide_mask.fill_(self.neg_inf)
                win_start = max(0, prompt_len - self.sliding_window)
                self.slide_mask[0, 0, 0, win_start:prompt_len] = 0.0
            suffix_ids = input_ids[:, common:]
            with torch.amp.autocast("cuda", enabled=False):
                out = self._prefill_forward(suffix_ids)
        else:
            self.last_prefix_reused = 0
            self.full_mask.fill_(self.neg_inf)
            if self.slide_mask is not None:
                self.slide_mask.fill_(self.neg_inf)
            self.cache._seen = 0
            with torch.amp.autocast("cuda", enabled=False):
                out = self._prefill_forward(input_ids)
        self._clear_exit_acts()

        self.cache._seen = prompt_len
        self.cache._prefill_mode = False
        self.full_mask[0, 0, 0, :prompt_len] = 0.0
        if self.slide_mask is not None and self.sliding_window is not None:
            win_start = max(0, prompt_len - self.sliding_window)
            self.slide_mask[0, 0, 0, win_start:prompt_len] = 0.0
        self._cached_prefix_ids = prompt_ids_list
        if out.logits.shape[1] == 1:
            self._prompt_len = prompt_len
            self._prompt_logits = out.logits.detach().clone()
        return out.logits

    def decode_step(self, next_input: torch.Tensor, *, token_id: int | None = None) -> torch.Tensor:
        pos = self.cache._seen
        self.static_tok.copy_(next_input)
        self.cache._write_pos.fill_(pos)
        self.static_pos.fill_(pos)
        self.cache._seen = pos + 1
        self.full_mask[0, 0, 0, pos] = 0.0
        if self.slide_mask is not None and self.sliding_window is not None:
            self.slide_mask[0, 0, 0, pos] = 0.0
            if pos >= self.sliding_window:
                self.slide_mask[0, 0, 0, pos - self.sliding_window] = self.neg_inf
        self._graph.replay()
        self.cache._seen = pos + 1
        if len(self._cached_prefix_ids) == pos:
            self._cached_prefix_ids.append(token_id if token_id is not None else int(next_input[0, 0].item()))
        return self._static_out

    def verify_draft(self, token_ids: list[int]) -> tuple[int, torch.Tensor]:
        """Run a single parallel forward pass over ``[last_tok, *draft_tokens]`` for lossless speculative verification."""
        start_pos = self.cache._seen
        seq_len = len(token_ids)
        if self._verify_graph is not None and seq_len == self._verify_k:
            self._verify_tok[0].copy_(torch.tensor(token_ids, dtype=torch.long, device=self.device))
            self._verify_pos[0].copy_(self._verify_arange + start_pos)
            self._verify_write_pos.copy_(self._verify_arange + start_pos)
            self._verify_mask[0, 0, :, :start_pos] = 0.0
            self._verify_mask[0, 0, :, start_pos : start_pos + seq_len].copy_(self._verify_causal)
            if start_pos + seq_len < self.max_cache_len:
                self._verify_mask[0, 0, :, start_pos + seq_len :] = self.neg_inf
            self._verify_graph.replay()
            return start_pos, self._verify_out
        tok_tensor = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        pos_ids = torch.arange(start_pos, start_pos + seq_len, dtype=torch.long, device=self.device).unsqueeze(0)
        self.cache._prefill_mode = True
        with torch.amp.autocast("cuda", enabled=False):
            out = self.model(
                input_ids=tok_tensor,
                position_ids=pos_ids,
                past_key_values=self.cache,
                use_cache=True,
            )
        self._clear_exit_acts()
        self.cache._prefill_mode = False
        return start_pos, out.logits

    def commit_verified(self, start_pos: int, accepted_tokens: list[int]) -> None:
        """Advance static KV cache & attention masks to the exact number of verified accepted tokens."""
        new_seen = start_pos + len(accepted_tokens)
        self.cache._seen = new_seen
        self.full_mask[0, 0, 0, start_pos:new_seen] = 0.0
        if new_seen < self.max_cache_len:
            self.full_mask[0, 0, 0, new_seen:] = self.neg_inf
        if self.slide_mask is not None and self.sliding_window is not None:
            self.slide_mask.fill_(self.neg_inf)
            win_start = max(0, new_seen - self.sliding_window)
            self.slide_mask[0, 0, 0, win_start:new_seen] = 0.0
        del self._cached_prefix_ids[start_pos:]
        self._cached_prefix_ids.extend(accepted_tokens)

    def release(self) -> None:
        self.reset_prefix_cache()
        if self._graph is not None:
            try:
                self._graph.reset()
            except Exception:
                pass
        if self._verify_graph is not None:
            try:
                self._verify_graph.reset()
            except Exception:
                pass
        self._verify_graph = None
        self._verify_out = None
        self._graph = None
        self._static_out = None
        self.cache = None
        self.full_mask = None
        self.slide_mask = None
        self.attn_arg = None
        self.model = None


def release_cuda_graph_runner(model: torch.nn.Module | None) -> None:
    """Release any captured static KV cache and CUDA graph attached to ``model``."""
    if model is None:
        return
    runner = getattr(model, "_lm_cg_runner", None)
    if runner is not None:
        try:
            runner.release()
        except Exception:
            pass
    for attr_name in ("_lm_cg_runner", "_lucid_cg_runner", "_triune_cg_runner"):
        try:
            delattr(model, attr_name)
        except Exception:
            setattr(model, attr_name, None)


def _get_or_create_hf_cg_runner(
    model: torch.nn.Module,
    *,
    prompt_len: int,
    max_new_tokens: int,
    device: torch.device,
) -> _HFCUDAGraphDecodeRunner | None:
    if os.environ.get("LUCID_MACHINES_DISABLE_CUDAGRAPH") or os.environ.get("TRIUNE_DISABLE_CUDAGRAPH"):
        return None
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    if type(model).__name__ not in _SUPPORTED_HF_CG_CLASSES or model.training:
        return None
    if getattr(model, "_layer_streaming_active", False) or getattr(model, "_streaming_engine", None) is not None:
        return None
    if any(getattr(m, "lora_A", None) is not None for m in model.modules()):
        return None

    cfg = getattr(getattr(model, "config", None), "text_config", getattr(model, "config", None))
    if cfg is None:
        return None
    n_layers = int(getattr(cfg, "num_hidden_layers", 0) or 0)
    if n_layers <= 0:
        return None
    max_pos = int(getattr(cfg, "max_position_embeddings", 8192) or 8192)
    required_len = prompt_len + max_new_tokens + 2
    if required_len > max_pos:
        return None

    ref_param = next((p for p in model.parameters() if p.is_floating_point()), None)
    if ref_param is not None and ref_param.device.type == "cuda":
        device = ref_param.device
    elif device.index is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")

    existing = getattr(model, "_lm_cg_runner", None)
    if (
        existing is not None
        and existing.device == device
        and existing.max_cache_len >= required_len
        and existing._graph is not None
    ):
        return existing

    release_cuda_graph_runner(model)

    dtype = ref_param.dtype if ref_param is not None else torch.bfloat16
    dtype_bytes = torch.empty((), dtype=dtype).element_size()
    n_heads = int(getattr(cfg, "num_attention_heads", 1))
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_heads))
    head_dim = int(getattr(cfg, "head_dim", int(getattr(cfg, "hidden_size", n_heads)) // max(1, n_heads)))
    per_tok_bytes = max(1, n_layers * 2 * n_kv_heads * head_dim * dtype_bytes)

    free_vram, _ = torch.cuda.mem_get_info(device)
    # Power-of-2 buckets starting at smallest bucket >= required_len so static-mask SDPA
    # scans ~256-512 slots on short/medium prompts instead of always scanning 2048.
    bucket = 256
    while bucket < required_len and bucket < max_pos:
        bucket *= 2
    bucket = min(max_pos, max(required_len, bucket))
    cap: int | None = None
    for desired, frac in (
        (bucket, 0.40),
        (required_len, 0.50),
    ):
        if desired >= required_len and desired * per_tok_bytes <= int(free_vram * frac):
            cap = desired
            break
    if cap is None:
        return None

    runner = _HFCUDAGraphDecodeRunner(model, max_cache_len=cap, device=device, dtype=dtype)
    try:
        runner.capture()
    except Exception:
        runner.release()
        return None
    model._lm_cg_runner = runner
    model._lucid_cg_runner = runner
    model._triune_cg_runner = runner
    return runner


def load_checkpoint_model(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path = "triune_tokenizer.json",
    *,
    device: str | torch.device | None = None,
    adapter_path: str | Path | None = None,
):
    """Load a training checkpoint for generation and return model plus tokenizer."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = load_tokenizer(tokenizer_path)
    pad_token_id = tokenizer.token_to_id("[PAD]")
    eos_token_id = tokenizer.token_to_id("[SEP]")
    if pad_token_id is None or eos_token_id is None:
        raise ValueError("Tokenizer must define [PAD] and [SEP] special tokens")

    checkpoint = safe_torch_load(checkpoint_path, mmap=True)
    if isinstance(checkpoint, dict) and is_junkie_v2_checkpoint(checkpoint):
        model = build_junkie_v2_from_checkpoint(
            checkpoint,
            vocab_size_fallback=int(tokenizer.get_vocab_size()),
            device=device,
        )
        if adapter_path is not None and Path(adapter_path).exists():
            from lucid_machines.trainer.finetune import LoRAConfig, TriuneFineTuner

            cfg_l = LoRAConfig.from_pretrained(adapter_path)
            tuner = TriuneFineTuner(model, cfg_l)
            tuner.load_adapter(adapter_path)
        return model, tokenizer, checkpoint, device, pad_token_id, eos_token_id
    state_dict = checkpoint.get("model_state", checkpoint)
    if any(str(key).startswith("_orig_mod.") for key in state_dict):
        state_dict = {str(key).removeprefix("_orig_mod."): value for key, value in state_dict.items()}
    saved_config = checkpoint.get("config") or {}
    if not isinstance(saved_config, dict):
        saved_config = {}
    use_fp4 = saved_config.get("use_fp4", any(".ffn.experts." in key and ".linear.weight" in key for key in state_dict))

    import re

    embed_weight = state_dict.get("token_embed.weight")
    inferred_vocab = (
        int(embed_weight.shape[0])
        if embed_weight is not None and embed_weight.ndim == 2
        else tokenizer.get_vocab_size()
    )
    inferred_dim = int(embed_weight.shape[1]) if embed_weight is not None and embed_weight.ndim == 2 else None
    layer_ids = [int(m.group(1)) for k in state_dict if (m := re.match(r"layers\.(\d+)\.", str(k)))]
    expert_ids = [int(m.group(1)) for k in state_dict if (m := re.match(r"layers\.\d+\.ffn\.experts\.(\d+)\.", str(k)))]
    exit_ids = [int(m.group(1)) for k in state_dict if (m := re.match(r"layers\.(\d+)\.exit_head\.weight$", str(k)))]
    inferred_layers = (max(layer_ids) + 1) if layer_ids else None
    inferred_experts = (max(expert_ids) + 1) if expert_ids else None

    hidden_dim = saved_config.get("hidden_dim") or inferred_dim
    num_layers = saved_config.get("num_layers") or inferred_layers
    head_dim = saved_config.get("head_dim") or (
        64 if hidden_dim and hidden_dim % 64 == 0 and hidden_dim < 1536 else 128
    )
    num_heads = saved_config.get("num_heads") or (hidden_dim // head_dim if hidden_dim and head_dim else None)
    reflex_exit = saved_config.get("reflex_exit_layer") or (min(exit_ids) if len(exit_ids) >= 2 else None)
    limbic_exit = saved_config.get("limbic_exit_layer") or (max(exit_ids) if len(exit_ids) >= 2 else None)
    prefix_layers = saved_config.get("router_prefix_layers") or (
        1 if reflex_exit is not None and reflex_exit <= 3 else None
    )

    config = build_config(
        {
            "vocab_size": saved_config.get("vocab_size", inferred_vocab),
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "num_experts": saved_config.get("num_experts") or inferred_experts,
            "router_prefix_layers": prefix_layers,
            "reflex_exit_layer": reflex_exit,
            "limbic_exit_layer": limbic_exit,
            "use_fp4": use_fp4,
        }
    )
    model = build_model(config)
    model.load_state_dict(state_dict)
    model = model.to(device).bfloat16().eval()
    if adapter_path is not None and Path(adapter_path).exists():
        from lucid_machines.trainer.finetune import LoRAConfig, TriuneFineTuner

        cfg = LoRAConfig.from_pretrained(adapter_path)
        tuner = TriuneFineTuner(model, cfg)
        tuner.load_adapter(adapter_path)
    return model, tokenizer, checkpoint, device, pad_token_id, eos_token_id


class _HFInferenceTokenizerAdapter:
    """Wrap Hugging Face AutoTokenizer with LucidMachines' tokenizer.encode().ids & vocab contract."""

    def __init__(self, hf_tokenizer, model_vocab_size: int | None = None):
        self.hf = hf_tokenizer
        self._model_vocab = int(model_vocab_size) if model_vocab_size else None
        self.eos_token_id = hf_tokenizer.eos_token_id if hf_tokenizer.eos_token_id is not None else 2
        self.pad_token_id = hf_tokenizer.pad_token_id if hf_tokenizer.pad_token_id is not None else self.eos_token_id
        self.chat_template = getattr(hf_tokenizer, "chat_template", None)

    def get_vocab_size(self) -> int:
        tok_len = len(self.hf)
        return max(tok_len, self._model_vocab or 0)

    def token_to_id(self, token: str):
        if token == "[PAD]":
            return self.pad_token_id
        if token in ("[SEP]", "[EOS]"):
            return self.eos_token_id
        if token == "[BOS]":
            return getattr(self.hf, "bos_token_id", None)
        return self.hf.convert_tokens_to_ids(token)

    def encode(self, text: str):
        ids = self.hf.encode(text, add_special_tokens=False)

        class _EncResult:
            def __init__(self, tok_ids: list[int]):
                self.ids = tok_ids

        return _EncResult([int(i) for i in ids])

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.hf.decode(token_ids, skip_special_tokens=skip_special_tokens)

    @staticmethod
    def _normalize_chat_messages(messages: list[dict], *, system_as_content_blocks: bool = False) -> list[dict]:
        sys_parts: list[str] = []
        turns: list[dict] = []
        for m in messages or []:
            role = str(m.get("role") or "user").strip().lower()
            content = str(m.get("content") or "").strip()
            if not content:
                continue
            if role == "system":
                sys_parts.append(content)
                continue
            if role not in ("user", "assistant"):
                role = "user"
            # Collapse consecutive same-role messages for strict alternating templates (Gemma / Mistral)
            if turns and turns[-1]["role"] == role:
                turns[-1]["content"] = f"{turns[-1]['content']}\n\n{content}"
            else:
                turns.append({"role": role, "content": content})

        if sys_parts:
            sys_blob = "\n\n".join(sys_parts)
            if system_as_content_blocks:
                return [{"role": "system", "content": [{"type": "text", "text": sys_blob}]}, *turns]
            if turns and turns[0]["role"] == "user":
                turns[0] = {"role": "user", "content": f"{sys_blob}\n\n{turns[0]['content']}"}
            else:
                turns.insert(0, {"role": "user", "content": sys_blob})
        return turns

    def apply_chat_template(self, messages, *, tokenize: bool = False, add_generation_prompt: bool = True,
                            enable_thinking: bool | None = None):
        options = {}
        if enable_thinking is not None and "enable_thinking" in str(self.chat_template):
            options["enable_thinking"] = enable_thinking
        try:
            return self.hf.apply_chat_template(
                messages,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                **options,
            )
        except Exception:
            for as_blocks in (True, False):
                norm = self._normalize_chat_messages(messages, system_as_content_blocks=as_blocks)
                if not norm:
                    continue
                try:
                    return self.hf.apply_chat_template(
                        norm,
                        tokenize=tokenize,
                        add_generation_prompt=add_generation_prompt,
                        **options,
                    )
                except Exception:
                    continue
            raise


def load_model_for_inference(
    source: str | Path,
    tokenizer_path: str | Path = "triune_tokenizer.json",
    *,
    device: str | torch.device | None = None,
    adapter_path: str | Path | None = None,
    quantize: str | None = None,
    disk_stream: bool = False,
    disk_cache_dir: str | Path | None = None,
    quantize_lm_head: bool = False,
    hadamard: bool = True,
    local_files_only: bool = False,
):
    """Unified loader for Lucid .pt checkpoints, NVFP4 disk caches, GGUF archives, and HF repos/dirs."""
    raw_str = str(source).strip()
    src_path = Path(raw_str)
    is_direct_gguf = False
    if src_path.is_file() and src_path.suffix.lower() not in (".pt", ".pth", ".ckpt", ".safetensors"):
        from lucid_machines.runtime.gguf_loader import is_gguf_file

        is_direct_gguf = src_path.suffix.lower() == ".gguf" or is_gguf_file(src_path)

    if raw_str.lower().startswith("ollama:") or is_direct_gguf:
        from lucid_machines.runtime.gguf_loader import load_gguf_hf_model, resolve_ollama_gguf_blob

        gguf_file = src_path if is_direct_gguf else resolve_ollama_gguf_blob(raw_str)
        if gguf_file is None or not gguf_file.is_file():
            raise FileNotFoundError(f"Could not locate local GGUF / Ollama blob for '{raw_str}'.")
        model, tokenizer, metadata, target_dev, pad_id, eos_id = load_gguf_hf_model(
            gguf_file,
            device=device,
            quantize=quantize,
            hadamard=hadamard,
        )
        if adapter_path is not None and Path(adapter_path).exists():
            from lucid_machines.trainer.finetune import LoRAConfig, TriuneFineTuner

            tuner = TriuneFineTuner(
                model,
                LoRAConfig.from_pretrained(adapter_path),
                tokenizer=getattr(tokenizer, "hf", tokenizer),
                adapter_device=target_dev,
            )
            tuner.load_adapter(adapter_path)
        return model, tokenizer, metadata, target_dev, pad_id, eos_id

    if src_path.is_file() and src_path.suffix.lower() in (".pt", ".pth", ".ckpt", ".bin"):
        model, tokenizer, ckpt, dev, pad_id, eos_id = load_checkpoint_model(
            src_path, tokenizer_path, device=device, adapter_path=adapter_path
        )
        if quantize and "nvfp4" in quantize.lower():
            from lucid_machines.kernels.fast_nvfp4 import NVFP4_GROUP_SIZE, NVFP4Linear
            from lucid_machines.model.fp4 import convert_to_nvfp4

            convert_to_nvfp4(model, hadamard=hadamard, protect_sensitive=True)
            if quantize_lm_head:
                lm_head = getattr(model, "lm_head", None)
                if (
                    isinstance(lm_head, torch.nn.Linear)
                    and not isinstance(lm_head, NVFP4Linear)
                    and lm_head.weight.size(1) % NVFP4_GROUP_SIZE == 0
                ):
                    model.lm_head = NVFP4Linear.from_linear(lm_head, hadamard=hadamard)
        return model, tokenizer, ckpt, dev, pad_id, eos_id

    target_dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_disk = bool(disk_stream or (src_path / "manifest.json").is_file() or (quantize and "disk" in quantize.lower()))

    if use_disk:
        from lucid_machines.runtime.disk_streaming import load_disk_streamed_model

        model, engine, resolved_cache = load_disk_streamed_model(
            source,
            cache_dir=disk_cache_dir,
            device=target_dev,
            hadamard=hadamard,
            quantize_lm_head=quantize_lm_head,
            local_files_only=local_files_only,
        )
        tok_source = str(resolved_cache)
        metadata: dict = {
            "source": str(source),
            "disk_cache": str(resolved_cache),
            "streaming_engine": engine,
            "best_eval_loss": "n/a (disk-streamed NVFP4)",
        }
    else:
        from transformers import AutoModelForCausalLM

        dtype = torch.bfloat16 if target_dev.type == "cuda" else torch.float32
        try:
            model = AutoModelForCausalLM.from_pretrained(str(source), dtype=dtype, local_files_only=local_files_only)
        except Exception as exc:
            # Fallback to Triune presets/configs if not an HF CausalLM repo
            try:
                from lucid_machines.model.zoo import load_model

                model = load_model(source)
                if not getattr(model, "_layer_streaming_active", False):
                    model = model.to(device=target_dev, dtype=dtype)
                tok = load_tokenizer(tokenizer_path)
                if quantize and "nvfp4" in quantize.lower():
                    from lucid_machines.model.fp4 import convert_to_nvfp4

                    convert_to_nvfp4(model, hadamard=hadamard, protect_sensitive=True)
                if adapter_path is not None and Path(adapter_path).exists():
                    from lucid_machines.trainer.finetune import LoRAConfig, TriuneFineTuner

                    tuner = TriuneFineTuner(model, LoRAConfig.from_pretrained(adapter_path))
                    tuner.load_adapter(adapter_path)
                model.eval()
                return (
                    model,
                    tok,
                    {"source": str(source), "best_eval_loss": "n/a"},
                    target_dev,
                    tok.token_to_id("[PAD]"),
                    tok.token_to_id("[SEP]"),
                )
            except Exception:
                raise exc
        if not getattr(model, "_layer_streaming_active", False):
            model = model.to(device=target_dev)
        if quantize and "nvfp4" in quantize.lower():
            from lucid_machines.kernels.fast_nvfp4 import NVFP4_GROUP_SIZE, NVFP4Linear
            from lucid_machines.model.fp4 import convert_to_nvfp4

            convert_to_nvfp4(model, hadamard=hadamard, protect_sensitive=True)
            if quantize_lm_head:
                lm_head = getattr(model, "lm_head", None)
                if (
                    isinstance(lm_head, torch.nn.Linear)
                    and not isinstance(lm_head, NVFP4Linear)
                    and lm_head.weight.size(1) % NVFP4_GROUP_SIZE == 0
                ):
                    model.lm_head = NVFP4Linear.from_linear(lm_head, hadamard=hadamard)
        tok_source = str(source)
        metadata = {"source": str(source), "best_eval_loss": "n/a (HF pretrained)"}

    from transformers import AutoTokenizer

    raw_tok = AutoTokenizer.from_pretrained(tok_source, local_files_only=local_files_only)
    cfg_vocab = getattr(getattr(model, "config", None), "vocab_size", None)
    tokenizer = _HFInferenceTokenizerAdapter(raw_tok, model_vocab_size=cfg_vocab)
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)

    extra_eos: set[int] = {eos_id}
    gen_cfg = getattr(model, "generation_config", None)
    cfg_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
    if isinstance(cfg_eos, (list, tuple, set)):
        extra_eos.update(int(x) for x in cfg_eos)
    elif isinstance(cfg_eos, int):
        extra_eos.add(int(cfg_eos))
    model._lm_extra_eos_ids = extra_eos
    model._lucid_extra_eos_ids = extra_eos
    model._triune_extra_eos_ids = extra_eos

    if adapter_path is not None and Path(adapter_path).exists():
        from lucid_machines.trainer.finetune import LoRAConfig, TriuneFineTuner

        tuner = TriuneFineTuner(
            model,
            LoRAConfig.from_pretrained(adapter_path),
            tokenizer=raw_tok,
            adapter_device=target_dev,
        )
        tuner.load_adapter(adapter_path)
    model.eval()
    optimize_hf_model_for_inference(model)
    gc.collect()
    if target_dev.type == "cuda":
        torch.cuda.empty_cache()
    return model, tokenizer, metadata, target_dev, pad_id, eos_id


class IncrementalStreamingDecoder:
    def __init__(self, tokenizer, skip_special_tokens: bool = True):
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self.token_cache: list[int] = []
        self.print_len = 0
        self.cumulative_text = ""

    def step(self, token_id: int) -> tuple[str, str]:
        self.token_cache.append(token_id)
        text = self.tokenizer.decode(self.token_cache, skip_special_tokens=self.skip_special_tokens)
        if text.endswith("\ufffd"):
            return self.cumulative_text, ""
        delta = text[self.print_len :]
        self.cumulative_text += delta
        if text.endswith(" ") or text.endswith("\n") or len(self.token_cache) >= 16:
            self.token_cache = []
            self.print_len = 0
        else:
            self.print_len = len(text)
        return self.cumulative_text, delta

    def flush(self) -> tuple[str, str]:
        if self.token_cache:
            text = self.tokenizer.decode(self.token_cache, skip_special_tokens=self.skip_special_tokens)
            if self.print_len < len(text):
                delta = text[self.print_len :]
                self.cumulative_text += delta
                self.token_cache = []
                self.print_len = 0
                return self.cumulative_text, delta
        return self.cumulative_text, ""


def _extract_exit_hidden(acts: dict, key_name: str, layer_idx: int | None):
    """Fetch captured intermediate hidden states by symbolic tier name or layer index."""
    if not acts:
        return None
    if key_name in acts and acts[key_name] is not None:
        return acts[key_name]
    if layer_idx is not None and layer_idx in acts and acts[layer_idx] is not None:
        return acts[layer_idx]
    return None


def _compute_tier_logits(head: torch.nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """Run an exit projection head cleanly with dtype/device alignment."""
    ref_param = next(head.parameters(), None)
    if ref_param is not None:
        hidden = hidden.to(device=ref_param.device, dtype=ref_param.dtype)
    return head(hidden)


def _confidence_margin(logits: torch.Tensor) -> float:
    """Compute last-token top-1 vs top-2 probability margin for early-exit gating."""
    last = logits[:, -1, :].float()
    probs = torch.softmax(last, dim=-1)
    top2 = torch.topk(probs, k=min(2, probs.size(-1)), dim=-1).values
    if top2.size(-1) < 2:
        return float(top2[0, 0].item())
    return float((top2[0, 0] - top2[0, 1]).item())


def _forward_generation_step(model, ids_step: torch.Tensor, cache, force_depth: int | None, memory_cartridge=None):
    """Execute one generation step transparently across TriuneTransformer, JunkieV2Transformer, and HF CausalLM models."""
    if getattr(model, "_is_junkie_v2", False) or (
        hasattr(model, "loop_core") and hasattr(model, "halting_gate")
    ):
        depth_to_loops = {0: 2, 1: 4, 2: min(6, int(model.config.max_loops))}
        n_loops = min(depth_to_loops.get(force_depth, int(model.config.default_loops)), int(model.config.max_loops))
        out = model(
            ids_step,
            num_loops=n_loops,
            adaptive_halt=(force_depth is None),
            return_dict=True,
            update_stats=False,
            past_key_values=cache,
            use_cache=True,
            **({"memory_cartridge": memory_cartridge} if memory_cartridge is not None else {}),
        )
        return out.logits, out.past_key_values

    if hasattr(model, "init_cache") or getattr(model, "_is_lucid", False) or getattr(model, "_is_triune", False):
        return model(ids_step, cache=cache, force_depth=force_depth)

    exit_mgr = getattr(model, "_exit_manager", None)
    acts = getattr(exit_mgr, "intermediate_activations", None) if exit_mgr is not None else None
    if isinstance(acts, dict):
        acts.clear()

    # Only the last prompt position is sampled. Avoid a full context x vocab
    # projection on the eager fallback when the HF model supports slicing.
    options = {}
    if ids_step.shape[1] > 1:
        import inspect

        try:
            params = inspect.signature(model.forward).parameters
            if "logits_to_keep" in params:
                options["logits_to_keep"] = 1
            elif "num_logits_to_keep" in params:
                options["num_logits_to_keep"] = 1
        except (TypeError, ValueError):
            pass
    out = model(input_ids=ids_step, past_key_values=cache, use_cache=True, **options)
    cortex_logits = out.logits if hasattr(out, "logits") else out[0]
    next_cache = getattr(out, "past_key_values", None)

    is_transmuted = getattr(model, "_lucid_transmuted", False) or getattr(model, "_is_triune_transmuted", False)
    if exit_mgr is not None and is_transmuted and isinstance(acts, dict):
        try:
            r_idx = getattr(model, "reflex_layer_idx", getattr(model, "reflex_exit_layer", None))
            l_idx = getattr(model, "limbic_layer_idx", getattr(model, "limbic_exit_layer", None))
            h_reflex = _extract_exit_hidden(acts, "reflex", r_idx)
            h_limbic = _extract_exit_hidden(acts, "limbic", l_idx)
            reflex_head = getattr(model, "reflex_head", None)
            limbic_head = getattr(model, "limbic_head", None)

            selected_logits = cortex_logits
            chosen_depth = 2
            exits_calibrated = bool(getattr(model, "_exits_calibrated", False))

            if exits_calibrated and force_depth == 0 and h_reflex is not None and reflex_head is not None:
                selected_logits = _compute_tier_logits(reflex_head, h_reflex)
                chosen_depth = 0
            elif exits_calibrated and force_depth == 1 and h_limbic is not None and limbic_head is not None:
                selected_logits = _compute_tier_logits(limbic_head, h_limbic)
                chosen_depth = 1
            elif force_depth is None and exits_calibrated:
                settled = False
                r_thresh = float(getattr(model, "_reflex_exit_threshold", 0.85))
                l_thresh = float(getattr(model, "_limbic_exit_threshold", 0.78))
                if h_reflex is not None and reflex_head is not None:
                    r_logits = _compute_tier_logits(reflex_head, h_reflex)
                    if _confidence_margin(r_logits) >= r_thresh:
                        selected_logits = r_logits
                        chosen_depth = 0
                        settled = True
                if not settled and h_limbic is not None and limbic_head is not None:
                    l_logits = _compute_tier_logits(limbic_head, h_limbic)
                    if _confidence_margin(l_logits) >= l_thresh:
                        selected_logits = l_logits
                        chosen_depth = 1

            model.last_depth_choice = torch.tensor([chosen_depth], device=cortex_logits.device, dtype=torch.long)
            selected_logits = selected_logits.to(dtype=cortex_logits.dtype)
            return selected_logits, next_cache
        finally:
            acts.clear()

    return cortex_logits, next_cache


@torch.inference_mode()
def generate_response(
    model,
    tokenizer,
    prompt: str,
    *,
    device: str | torch.device,
    pad_token_id: int,
    eos_token_id: int,
    force_depth: int | None = None,
    temperature: float = 0.7,
    top_k: int = 50,
    repetition_penalty: float = 1.1,
    max_new_tokens: int = 100,
    prompt_is_formatted: bool = False,
    system_prompt: str | None = None,
    conversation_history: list[dict[str, str]] | None = None,
    seed: int | None = None,
    cancel_event=None,
    on_text=None,
    return_info: bool = False,
    cache=None,
    memory_cartridge=None,
    draft_model=None,
) -> str | dict[str, object]:
    """Generate a response using Triune depth-routing or Hugging Face CausalLM execution."""
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if repetition_penalty <= 0:
        raise ValueError("repetition_penalty must be greater than zero")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if memory_cartridge is not None:
        if cache is not None or not hasattr(model, "loop_core"):
            raise ValueError("A memory cartridge requires a fresh Junkie generation")
        for field in ("hidden_dim", "num_heads", "head_dim"):
            if getattr(memory_cartridge, field) != getattr(model.config, field):
                raise ValueError(f"Cartridge {field} does not match this checkpoint")
        if not (memory_cartridge.states or memory_cartridge.compressed_states):
            raise ValueError("Empty memory cartridge")
    import time

    if seed is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    history_text = "".join(f"{m['role'].capitalize()}: {m['content']}\n" for m in (conversation_history or []))
    fallback = (f"System: {system_prompt}\n" if system_prompt else "") + history_text + f"User: {prompt}\nAssistant:"
    if prompt_is_formatted:
        formatted = prompt
    elif hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        chat_msgs: list[dict[str, str]] = []
        if system_prompt:
            chat_msgs.append({"role": "system", "content": system_prompt})
        chat_msgs.extend(conversation_history or [])
        chat_msgs.append({"role": "user", "content": prompt})
        try:
            formatted = tokenizer.apply_chat_template(
                chat_msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            formatted = fallback
    else:
        formatted = fallback
    token_ids = tokenizer.encode(formatted).ids
    if not token_ids:
        raise ValueError("The configured tokenizer returned no prompt tokens")
    vocab_size = tokenizer.get_vocab_size()
    model_vocab = int(getattr(model, "vocab_size", vocab_size) or vocab_size)
    dynamic_vocab = hasattr(tokenizer, "decomp_rules")
    input_limit = vocab_size if dynamic_vocab else min(vocab_size, model_vocab)
    if any(token_id < 0 or token_id >= input_limit for token_id in token_ids):
        raise ValueError("Tokenizer prompt IDs exceed the active model vocabulary")
    ids = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
    generated: list[int] = []
    is_lucid_model = (
        hasattr(model, "init_cache")
        or getattr(model, "_is_lucid", False)
        or getattr(model, "_is_triune", False)
        or getattr(model, "_lucid_transmuted", False)
        or getattr(model, "_is_triune_transmuted", False)
    )
    if cache is None and hasattr(model, "init_cache"):
        cache = model.init_cache(batch_size=1)
    stop_eos_ids: set[int] = set(
        getattr(model, "_lm_extra_eos_ids", getattr(model, "_triune_extra_eos_ids", (eos_token_id,)))
    )
    stop_eos_ids.add(int(eos_token_id))
    stream_decoder = IncrementalStreamingDecoder(tokenizer) if on_text is not None else None
    started = time.perf_counter()
    first_token_latency_ms: float | None = None
    decode_started: float | None = None
    with torch.inference_mode():
        prompt_len = ids.size(1)
        gen_limit = min(max_new_tokens, 8192)
        cg_runner: _HFCUDAGraphDecodeRunner | None = None
        can_use_cg = (
            cache is None
            and memory_cartridge is None
            and not hasattr(model, "init_cache")
            and not getattr(model, "_is_lucid", False)
            and not getattr(model, "_is_triune", False)
            and force_depth not in (0, 1)
            and not (force_depth is None and getattr(model, "_exits_calibrated", False))
        )
        if can_use_cg:
            cg_runner = _get_or_create_hf_cg_runner(
                model,
                prompt_len=prompt_len,
                max_new_tokens=gen_limit,
                device=torch.device(device),
            )

        draft_cg: _HFCUDAGraphDecodeRunner | None = None
        if draft_model is not None and cg_runner is not None:
            draft_cg = _get_or_create_hf_cg_runner(
                draft_model,
                prompt_len=prompt_len,
                max_new_tokens=gen_limit,
                device=torch.device(device),
            )

        prefill_chunk_size = 1024
        if cg_runner is not None:
            logits = cg_runner.prefill(ids)
            if draft_cg is not None:
                _ = draft_cg.prefill(ids)
            if getattr(model, "_lucid_transmuted", False) or getattr(model, "_is_triune_transmuted", False):
                model.last_depth_choice = torch.tensor([2], device=device, dtype=torch.long)
        elif is_lucid_model and prompt_len > prefill_chunk_size and cache is not None:
            for start_idx in range(0, prompt_len - prefill_chunk_size, prefill_chunk_size):
                if cancel_event is not None and cancel_event.is_set():
                    return (
                        {
                            "text": "",
                            "cancelled": True,
                            "tokens_count": 0,
                            "tokens_per_sec": 0.0,
                            "latency_ms": 0.0,
                            "route": "AUTO",
                        }
                        if return_info
                        else ""
                    )
                chunk_ids = ids[:, start_idx : start_idx + prefill_chunk_size]
                _, cache = _forward_generation_step(model, chunk_ids, cache, force_depth)
            last_start = ((prompt_len - 1) // prefill_chunk_size) * prefill_chunk_size
            rem_ids = ids[:, last_start:]
            logits, cache = _forward_generation_step(model, rem_ids, cache, force_depth)
        else:
            logits, cache = _forward_generation_step(model, ids, cache, force_depth, memory_cartridge)

        # A checkpoint can have a padded or smaller head than the tokenizer.
        # Track exactly the logits we sample, including dynamic composites.
        logits_limit = logits.shape[-1] if dynamic_vocab else min(vocab_size, logits.shape[-1])
        seen = torch.zeros(logits_limit, dtype=torch.bool, device=device)
        token_counts = torch.zeros(logits_limit, dtype=torch.float32, device=device)
        decode_depth = force_depth
        if is_lucid_model and decode_depth is None and getattr(model, "last_depth_choice", None) is not None:
            decode_depth = int(model.last_depth_choice[0].item())

        cancelled = False
        use_pld_spec = (
            cg_runner is not None
            and temperature == 0
            and repetition_penalty == 1.0
            and os.environ.get("LUCID_MACHINES_SPECULATIVE_LOOKUP") == "1"
        )
        ctx_tokens: list[int] = list(token_ids) if use_pld_spec else []
        spec_draft_proposed = 0
        spec_draft_accepted = 0
        pending_bonus_id: int | None = None

        def _find_pld_draft(hist: list[int], max_k: int) -> list[int]:
            n = len(hist)
            if n < 5 or max_k < 4:
                return []
            scan_start = max(0, n - 2048)
            # Only trigger on high-precision 3-gram matches with full 4-token draft
            # so every verification hits the captured K=5 CUDA Graph.
            ngram = 3
            tail = hist[n - ngram :]
            limit = n - ngram - 4
            for idx in range(limit, scan_start - 1, -1):
                if hist[idx : idx + ngram] == tail:
                    return hist[idx + ngram : idx + ngram + 4]
            return []

        step_idx = 0
        while step_idx < gen_limit:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            if pending_bonus_id is not None:
                next_id = pending_bonus_id
                pending_bonus_id = None
                next_input = torch.tensor([[next_id]], dtype=torch.long, device=device)
            else:
                next_logits = logits[0, -1].float()
                if next_logits.numel() > logits_limit:
                    # Guard against unmapped dynamic composite IDs or padded vocab
                    next_logits = next_logits[:logits_limit]
                if temperature > 0:
                    next_logits = next_logits / temperature
                if repetition_penalty != 1.0:
                    penalized = torch.where(
                        next_logits > 0,
                        next_logits / repetition_penalty,
                        next_logits * repetition_penalty,
                    )
                    next_logits = torch.where(seen, penalized, next_logits)
                    next_logits = next_logits - 0.35 * (token_counts - 1.0).clamp_min(0.0)
                if 0 <= pad_token_id < next_logits.numel() and pad_token_id not in stop_eos_ids:
                    next_logits[pad_token_id] = float("-inf")
                if temperature == 0:
                    next_input = torch.argmax(next_logits).view(1, 1)
                    next_id = int(next_input.item())
                else:
                    effective_top_k = min(top_k, next_logits.numel())
                    top_vals, top_indices = torch.topk(next_logits, effective_top_k)
                    sampled_pos = torch.multinomial(torch.softmax(top_vals, dim=-1), 1)
                    next_input = top_indices.gather(0, sampled_pos).view(1, 1)
                    next_id = int(next_input.item())
            if next_id in stop_eos_ids:
                break
            generated.append(next_id)
            if use_pld_spec:
                ctx_tokens.append(next_id)
            if first_token_latency_ms is None:
                decode_started = time.perf_counter()
                first_token_latency_ms = (decode_started - started) * 1000.0
            if stream_decoder is not None:
                cur_tier = 0 if decode_depth is None else int(decode_depth)
                cur_route = (
                    ("AUTO" if decode_depth is None else ("REFLEX", "LIMBIC", "CORTEX")[decode_depth])
                    if is_lucid_model
                    else "HF"
                )

                def _emit_text(txt: str) -> None:
                    if on_text is not None:
                        try:
                            on_text(txt, tier=cur_tier, route=cur_route, token_id=next_id)
                        except TypeError:
                            on_text(txt)

                cum_text, delta = stream_decoder.step(next_id)
                if delta:
                    hit_stop = False
                    for stop_seq in ("\nUser:", "\nSystem:", "User:", "Assistant:"):
                        if stop_seq in cum_text:
                            clean_text = cum_text.split(stop_seq, 1)[0]
                            _emit_text(clean_text)
                            hit_stop = True
                            break
                    if hit_stop:
                        break
                    _emit_text(cum_text)
            step_idx += 1
            # Junkie caches are request-local: no next token needs these logits.
            if step_idx == gen_limit and getattr(model, "_is_junkie_v2", False):
                break
            if repetition_penalty != 1.0:
                seen[next_id] = True
                token_counts[next_id] += 1.0
            if cg_runner is not None:
                if step_idx < gen_limit:
                    rem = gen_limit - step_idx
                    if (
                        draft_cg is not None
                        and rem >= 3
                        and cg_runner.cache._seen + 5 < cg_runner.max_cache_len
                        and draft_cg.cache._seen + 5 < draft_cg.max_cache_len
                    ):
                        draft_start = draft_cg.cache._seen
                        draft_toks: list[int] = []
                        draft_probs: list[torch.Tensor] = []
                        is_pure_greedy = temperature <= 0 and repetition_penalty == 1.0
                        d_in = next_id

                        def _spec_probs(raw_1d: torch.Tensor) -> torch.Tensor:
                            l_vec = raw_1d.float()
                            if repetition_penalty != 1.0 and seen.any():
                                s_vals = l_vec[seen]
                                l_vec = l_vec.clone()
                                l_vec[seen] = torch.where(
                                    s_vals > 0, s_vals / repetition_penalty, s_vals * repetition_penalty
                                )
                            if temperature <= 0:
                                return l_vec
                            l_vec = l_vec / max(float(temperature), 1e-5)
                            if top_k > 0 and top_k < l_vec.numel():
                                kth = torch.topk(l_vec, top_k).values[-1]
                                l_vec = torch.where(l_vec < kth, torch.full_like(l_vec, float("-inf")), l_vec)
                            return F.softmax(l_vec, dim=-1)

                        for _ in range(4):
                            d_t = torch.tensor([[d_in]], dtype=torch.long, device=device)
                            d_logits = draft_cg.decode_step(d_t, token_id=d_in)
                            if is_pure_greedy:
                                d_next = int(torch.argmax(d_logits[0, -1, :logits_limit]).item())
                            else:
                                q_dist = _spec_probs(d_logits[0, -1, :logits_limit])
                                if temperature <= 0:
                                    d_next = int(torch.argmax(q_dist).item())
                                else:
                                    d_next = int(torch.multinomial(q_dist, 1).item())
                                    draft_probs.append(q_dist)
                            draft_toks.append(d_next)
                            d_in = d_next
                        verify_ids = [next_id, *draft_toks]
                        start_pos, v_logits = cg_runner.verify_draft(verify_ids)
                        v_preds = (
                            torch.argmax(v_logits[0, :, :logits_limit].float(), dim=-1).tolist()
                            if is_pure_greedy
                            else []
                        )
                        spec_draft_proposed += 4
                        accepted: list[int] = [next_id]
                        matched_cnt = 0
                        hit_eos_or_stop = False
                        bonus_tok: int | None = None
                        for d_i, d_tok in enumerate(draft_toks):
                            if is_pure_greedy:
                                pred_tok = int(v_preds[d_i])
                                is_accepted = pred_tok == d_tok
                            elif temperature <= 0:
                                p_logits = _spec_probs(v_logits[0, d_i, :logits_limit])
                                pred_tok = int(torch.argmax(p_logits).item())
                                is_accepted = pred_tok == d_tok
                            else:
                                p_dist = _spec_probs(v_logits[0, d_i, :logits_limit])
                                q_dist = draft_probs[d_i]
                                ratio = float((p_dist[d_tok] / q_dist[d_tok].clamp_min(1e-12)).item())
                                is_accepted = ratio >= 1.0 or float(torch.rand((), device=device).item()) < ratio
                                if not is_accepted:
                                    residual = torch.clamp(p_dist - q_dist, min=0.0)
                                    res_sum = float(residual.sum().item())
                                    pred_tok = int(
                                        torch.multinomial(residual / res_sum if res_sum > 1e-12 else p_dist, 1).item()
                                    )
                            if is_accepted:
                                spec_draft_accepted += 1
                                matched_cnt += 1
                                if d_tok in stop_eos_ids:
                                    hit_eos_or_stop = True
                                    break
                                accepted.append(d_tok)
                                generated.append(d_tok)
                                if repetition_penalty != 1.0:
                                    seen[d_tok] = True
                                    token_counts[d_tok] += 1.0
                                step_idx += 1
                                if stream_decoder is not None:
                                    cum_text, delta = stream_decoder.step(d_tok)
                                    if delta:
                                        for stop_seq in ("\nUser:", "\nSystem:", "User:", "Assistant:"):
                                            if stop_seq in cum_text:
                                                _emit_text(cum_text.split(stop_seq, 1)[0])
                                                hit_eos_or_stop = True
                                                break
                                        if hit_eos_or_stop:
                                            break
                                        _emit_text(cum_text)
                                if step_idx >= gen_limit:
                                    break
                            else:
                                bonus_tok = pred_tok
                                break
                        else:
                            if is_pure_greedy:
                                bonus_tok = int(v_preds[4])
                            else:
                                p_last = _spec_probs(v_logits[0, 4, :logits_limit])
                                bonus_tok = int(
                                    torch.argmax(p_last).item()
                                    if temperature <= 0
                                    else torch.multinomial(p_last, 1).item()
                                )
                        cg_runner.commit_verified(start_pos, accepted)
                        if matched_cnt == 4 and not hit_eos_or_stop and step_idx < gen_limit:
                            # Draft ran next_id, d0, d1, d2; feed d3 once so draft KV matches target KV
                            draft_cg.commit_verified(draft_start, accepted[:4])
                            d3_t = torch.tensor([[accepted[4]]], dtype=torch.long, device=device)
                            _ = draft_cg.decode_step(d3_t, token_id=accepted[4])
                        else:
                            draft_cg.commit_verified(draft_start, accepted)
                        if hit_eos_or_stop or step_idx >= gen_limit:
                            break
                        if bonus_tok is not None:
                            pending_bonus_id = bonus_tok
                            continue
                    draft = (
                        _find_pld_draft(ctx_tokens, min(4, rem - 1))
                        if (use_pld_spec and rem >= 3 and cg_runner.cache._seen + 5 < cg_runner.max_cache_len)
                        else []
                    )
                    if draft:
                        verify_ids = [next_id, *draft]
                        start_pos, v_logits = cg_runner.verify_draft(verify_ids)
                        v_preds = torch.argmax(v_logits[0, :, :logits_limit].float(), dim=-1).tolist()
                        spec_draft_proposed += len(draft)
                        accepted: list[int] = [next_id]
                        hit_eos_or_stop = False
                        bonus_tok: int | None = None
                        for d_i, d_tok in enumerate(draft):
                            pred_tok = int(v_preds[d_i])
                            if pred_tok == d_tok:
                                spec_draft_accepted += 1
                                if d_tok in stop_eos_ids:
                                    hit_eos_or_stop = True
                                    break
                                accepted.append(d_tok)
                                generated.append(d_tok)
                                ctx_tokens.append(d_tok)
                                step_idx += 1
                                if stream_decoder is not None:
                                    cum_text, delta = stream_decoder.step(d_tok)
                                    if delta:
                                        for stop_seq in ("\nUser:", "\nSystem:", "User:", "Assistant:"):
                                            if stop_seq in cum_text:
                                                _emit_text(cum_text.split(stop_seq, 1)[0])
                                                hit_eos_or_stop = True
                                                break
                                        if hit_eos_or_stop:
                                            break
                                        _emit_text(cum_text)
                                if step_idx >= gen_limit:
                                    break
                            else:
                                bonus_tok = pred_tok
                                break
                        else:
                            # All K draft tokens matched! Bonus token is v_preds[len(draft)]
                            bonus_tok = int(v_preds[len(draft)])
                        cg_runner.commit_verified(start_pos, accepted)
                        if hit_eos_or_stop or step_idx >= gen_limit:
                            break
                        if bonus_tok is not None:
                            pending_bonus_id = bonus_tok
                            continue
                    logits = cg_runner.decode_step(next_input, token_id=next_id)
            elif cache is not None:
                logits, cache = _forward_generation_step(model, next_input, cache, decode_depth)
            else:
                ids = torch.cat((ids, next_input), dim=1)
                logits, cache = _forward_generation_step(model, ids, None, decode_depth)

        if stream_decoder is not None:
            cum_text, delta = stream_decoder.flush()
            if delta:
                _emit_text(cum_text)

    finished = time.perf_counter()
    elapsed = max(finished - started, 1e-3)
    decode_elapsed = max(finished - decode_started, 1e-3) if decode_started is not None else 0.0
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    for stop_seq in ("\nUser:", "\nSystem:", "User:", "Assistant:"):
        if stop_seq in text:
            text = text.split(stop_seq, 1)[0].strip()
    if not return_info:
        return text
    route_name = (
        ("AUTO" if decode_depth is None else ("REFLEX", "LIMBIC", "CORTEX")[decode_depth]) if is_lucid_model else "HF"
    )
    return {
        "text": text,
        "tokens_count": len(generated),
        "tokens_per_sec": len(generated) / elapsed,
        "latency_ms": round(elapsed * 1000, 1),
        "ttft_ms": round(first_token_latency_ms, 1) if first_token_latency_ms is not None else None,
        "decode_tokens_per_sec": round(max(0, len(generated) - 1) / decode_elapsed, 2) if decode_elapsed else None,
        "route": route_name,
        "cancelled": cancelled,
        "cache": cache,
        "prefix_cached_tokens": int(getattr(cg_runner, "last_prefix_reused", 0)) if cg_runner is not None else 0,
        "speculative_proposed": spec_draft_proposed,
        "speculative_accepted": spec_draft_accepted,
    }

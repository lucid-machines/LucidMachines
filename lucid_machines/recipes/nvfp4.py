"""Transformer Engine NVFP4 precision context."""

from __future__ import annotations

import logging
from typing import Any

import torch

from .bf16 import bf16_autocast

logger = logging.getLogger(__name__)

_NVFP4_RECIPE_CACHE: dict[int, tuple[Any, str]] = {}


def _make_nvfp4_recipe(recipe_cls: Any, fmt_cls: Any, *, disable_rht: bool) -> Any:
    """Construct an NVFP4BlockScaling recipe instance with optional RHT disablement."""
    kwargs: dict[str, Any] = {}
    if disable_rht:
        kwargs["disable_rht"] = True
    try:
        return recipe_cls(fp4_format=fmt_cls.E2M1, **kwargs)
    except TypeError:
        kwargs.pop("disable_rht", None)
        return recipe_cls(fp4_format=fmt_cls.E2M1) if hasattr(fmt_cls, "E2M1") else recipe_cls()
    except Exception:
        return recipe_cls(**kwargs)


def _resolve_nvfp4_recipe(te: Any, recipe_cls: Any, fmt_cls: Any, autocast: Any, device: torch.device) -> tuple[Any, str]:
    """Select the strongest working NVFP4BlockScaling recipe for ``device``, falling back to ``disable_rht=True`` when RHT asserts (e.g. SM120)."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _NVFP4_RECIPE_CACHE.get(dev_idx)
    if cached is not None:
        return cached

    attempts = [
        (False, "NVFP4 BlockScaling (E2M1) active"),
        (True, "NVFP4 BlockScaling (E2M1, disable_rht=True) active"),
    ]
    last_exc: Exception | None = None
    for disable_rht, desc in attempts:
        rec = _make_nvfp4_recipe(recipe_cls, fmt_cls, disable_rht=disable_rht)
        try:
            probe_lin = te.Linear(256, 256, bias=False, params_dtype=torch.bfloat16).to(device)
            x = torch.zeros((64, 256), device=device, dtype=torch.bfloat16, requires_grad=True)
            with autocast(enabled=True, recipe=rec):
                y = probe_lin(x)
            y.sum().backward()
            del probe_lin, x, y
            _NVFP4_RECIPE_CACHE[dev_idx] = (rec, desc)
            return rec, desc
        except Exception as exc:
            last_exc = exc
            if not disable_rht:
                logger.warning(f"TE NVFP4 default RHT failed on {device} ({exc}); retrying with disable_rht=True.")

    raise RuntimeError(f"NVFP4 forward/backward probe failed on {device}: {last_exc}") from last_exc


def build_precision_context(*, use_fp4: bool, device) -> callable:
    """Build the training-forward precision context without entering it yet."""
    if not use_fp4:
        ctx_fn = lambda: bf16_autocast(device.type)
        ctx_fn.description = "BF16 autocast"
        return ctx_fn

    try:
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import Format, NVFP4BlockScaling
    except ImportError as error:
        raise RuntimeError("NVFP4 requires Transformer Engine with NVFP4BlockScaling support") from error

    if device.type != "cuda":
        raise RuntimeError("NVFP4 requires CUDA")
    major, minor = torch.cuda.get_device_capability(device)
    if major < 10:
        raise RuntimeError(f"NVFP4 requires a Blackwell-class GPU (SM100+); found {major}.{minor}")

    autocast = getattr(te, "autocast", None) or getattr(te, "fp8_autocast", None)
    if autocast is None:
        raise RuntimeError("Transformer Engine exposes no autocast context manager")

    recipe, desc = _resolve_nvfp4_recipe(te, NVFP4BlockScaling, Format, autocast, device)
    ctx_fn = lambda: autocast(enabled=True, recipe=recipe)
    ctx_fn.description = desc
    return ctx_fn

"""FP8 linear acceleration shim delegating to canonical ``lucid_machines.model.fp8``.

Preserves public exports (``is_fp8_available``, ``fast_fp8_linear``, ``FastFP8Linear``)
without duplicating ``torch._scaled_mm`` autograd logic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from lucid_machines.model.fp8 import FP8Linear as FastFP8Linear


def is_fp8_available(device: Optional[torch.device] = None) -> bool:
    """Return True when hardware FP8 acceleration via ``torch._scaled_mm`` is supported."""
    if not torch.cuda.is_available():
        return False
    dev = device if device is not None else torch.device("cuda:0")
    if dev.type != "cuda":
        return False
    from lucid_machines.runtime.capabilities import PrecisionCapabilities

    return bool(PrecisionCapabilities.detect(dev).native_scaled_mm)


def fast_fp8_linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Dispatch to canonical ``_FP8MatmulFn`` when supported, with clean ``F.linear`` fallback."""
    if is_fp8_available(x.device) and x.is_cuda and x.numel() > 65536:
        try:
            from lucid_machines.model.fp8 import _FP8MatmulFn

            return _FP8MatmulFn.apply(x, weight, bias, None, None)
        except Exception:
            pass
    w = weight.to(x.dtype) if weight.dtype != x.dtype else weight
    b = bias.to(x.dtype) if (bias is not None and bias.dtype != x.dtype) else bias
    return F.linear(x, w, b)


def __getattr__(name: str):
    """Lazily expose ``FastFP8Linear`` as canonical ``FP8Linear`` to avoid circular imports."""
    if name == "FastFP8Linear":
        from lucid_machines.model.fp8 import FP8Linear

        return FP8Linear
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["is_fp8_available", "fast_fp8_linear", "FastFP8Linear"]

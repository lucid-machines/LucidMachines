"""Triune Transformer neural network modules and architectures (LucidMachines)."""

from __future__ import annotations

from .adapters import WeightTiedExitProjection, attach_early_exits, generate_adaptive
from .attention import HybridAttention, VectorisedGLA
from .base import (
    CANONICAL_MODEL_SPECS,
    MODEL_REGISTRY,
    ModelSpec,
    TriuneModel,
    build_model_from_spec,
    get_model_spec,
    register_model,
)
from .block import TransformerBlock
from .engram_memory import DeltaNetMemoryCartridge, HashEngramMemory, MemoryResidualGate
from .factory import build_model
from .fp4 import FP4Linear
from .fp8 import FP8Linear
from .jev import (
    CALMJEVCalibrationResult,
    ConformalCALMHaltingCalibrator,
    ContinuousLatentExitRouter,
    DualSignalHaltingGate,
    EMALatentTargetEncoder,
    JEVExitRouter,
    JEVLatentPredictor,
    JEVObjective,
    JEVRoutingResult,
    JointEmbeddingObjective,
    LatentPredictor,
    TriuneContinuousExitRouter,
    TriuneLatentObjective,
    TriuneLatentPredictor,
)
from .junkie_v2 import JunkieV2Config, JunkieV2Output, JunkieV2Transformer
from .manifold_embedding import UniversalAdaptiveEmbedding
from .moe import MoE_FFN, RoutingResult
from .mtp import MultiTokenPredictionHead
from .norms import RMSNorm, StepConditionedRMSNorm
from .rotary import RotaryEmbedding, apply_rotary, rotate_half
from .router import GumbelSoftmaxRouter
from .speculative import SelfSpeculativeGenerator
from .transformer import TriuneTransformer
from .zoo import load_model

__all__ = [
    "CANONICAL_MODEL_SPECS",
    "MODEL_REGISTRY",
    "ModelSpec",
    "TriuneModel",
    "TriuneTransformer",
    "SelfSpeculativeGenerator",
    "TransformerBlock",
    "HybridAttention",
    "VectorisedGLA",
    "MoE_FFN",
    "RoutingResult",
    "MultiTokenPredictionHead",
    "RMSNorm",
    "StepConditionedRMSNorm",
    "JunkieV2Config",
    "JunkieV2Output",
    "JunkieV2Transformer",
    "DeltaNetMemoryCartridge",
    "HashEngramMemory",
    "MemoryResidualGate",
    "DualSignalHaltingGate",
    "EMALatentTargetEncoder",
    "CALMJEVCalibrationResult",
    "ConformalCALMHaltingCalibrator",
    "RotaryEmbedding",
    "apply_rotary",
    "rotate_half",
    "GumbelSoftmaxRouter",
    "FP4Linear",
    "FP8Linear",
    "build_model",
    "build_model_from_spec",
    "get_model_spec",
    "load_model",
    "register_model",
    "WeightTiedExitProjection",
    "attach_early_exits",
    "generate_adaptive",
    "UniversalAdaptiveEmbedding",
    "JEVLatentPredictor",
    "JEVObjective",
    "JEVExitRouter",
    "JEVRoutingResult",
    "TriuneLatentPredictor",
    "TriuneLatentObjective",
    "TriuneContinuousExitRouter",
    "ContinuousLatentExitRouter",
    "JointEmbeddingObjective",
    "LatentPredictor",
]

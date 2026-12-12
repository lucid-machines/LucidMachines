"""Trainer package.

Exports are resolved lazily (PEP 562) so importing a light submodule such as
``lucid_machines.trainer.scheduler`` no longer drags in the fine-tuning and
export stack (``transformers``, ``peft``). That chain used to add several
seconds to any process that imported a trainer submodule, including the Studio
API's session-state restore at start-up.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORT_MODULES: dict[str, str] = {
    "DistributedContext": ".distributed",
    "DistributedTrainingEngine": ".distributed",
    "all_reduce_dict": ".distributed",
    "all_reduce_tensor": ".distributed",
    "cleanup_distributed": ".distributed",
    "get_local_rank": ".distributed",
    "get_rank": ".distributed",
    "get_world_size": ".distributed",
    "is_distributed": ".distributed",
    "is_main_process": ".distributed",
    "setup_distributed": ".distributed",
    "wrap_distributed_model": ".distributed",
    "TrainingEngine": ".engine",
    "Engine": ".engine",
    "LoRAConfig": ".finetune",
    "LoRALayer": ".finetune",
    "TriuneFineTuner": ".finetune",
    "export_adapter": ".finetune",
    "list_adapters": ".finetune",
    "merge_adapter_checkpoint": ".finetune",
    "GRPOHarnessTrainer": ".grpo",
    "VerifiableTask": ".grpo",
    "default_verifiable_task_bank": ".grpo",
    "verify_rollout": ".grpo",
    "ProgrammaticSample": ".junkie_evolution",
    "ProgrammaticTaskGenerator": ".junkie_evolution",
    "SleepConsolidationEngine": ".junkie_evolution",
    "VerifiedReplayBuffer": ".junkie_evolution",
    "NullLogger": ".logger",
    "WandbLogger": ".logger",
    "EvolutionGenerationReport": ".self_mutation",
    "MutationCandidateResult": ".self_mutation",
    "SelfMutationEngine": ".self_mutation",
    "Trainer": ".trainer",
}

# Names that were re-exported under a different symbol name.
_ALIASES: dict[str, str] = {"Engine": "TrainingEngine"}

__all__ = [
    "Engine",
    "TrainingEngine",
    "DistributedTrainingEngine",
    "DistributedContext",
    "setup_distributed",
    "cleanup_distributed",
    "is_distributed",
    "get_rank",
    "get_world_size",
    "get_local_rank",
    "is_main_process",
    "all_reduce_tensor",
    "all_reduce_dict",
    "wrap_distributed_model",
    "Trainer",
    "NullLogger",
    "WandbLogger",
    "LoRAConfig",
    "LoRALayer",
    "TriuneFineTuner",
    "list_adapters",
    "export_adapter",
    "merge_adapter_checkpoint",
    "GRPOHarnessTrainer",
    "VerifiableTask",
    "default_verifiable_task_bank",
    "verify_rollout",
    "ProgrammaticSample",
    "ProgrammaticTaskGenerator",
    "VerifiedReplayBuffer",
    "SleepConsolidationEngine",
    "MutationCandidateResult",
    "EvolutionGenerationReport",
    "SelfMutationEngine",
]


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        # Fall back to submodules (``lucid_machines.trainer.finetune``) so that
        # attribute access keeps working without an eager import at package load.
        if not name.startswith("_"):
            try:
                return importlib.import_module(f".{name}", __name__)
            except ImportError:
                pass
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(
        importlib.import_module(module_name, __name__),
        _ALIASES.get(name, name),
    )
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORT_MODULES))

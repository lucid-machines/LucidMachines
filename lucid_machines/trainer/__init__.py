from .distributed import (
    DistributedContext,
    DistributedTrainingEngine,
    all_reduce_dict,
    all_reduce_tensor,
    cleanup_distributed,
    get_local_rank,
    get_rank,
    get_world_size,
    is_distributed,
    is_main_process,
    setup_distributed,
    wrap_distributed_model,
)
from .engine import TrainingEngine
from .engine import TrainingEngine as Engine
from .finetune import (
    LoRAConfig,
    LoRALayer,
    TriuneFineTuner,
    export_adapter,
    list_adapters,
    merge_adapter_checkpoint,
)
from .grpo import GRPOHarnessTrainer, VerifiableTask, default_verifiable_task_bank, verify_rollout
from .junkie_evolution import (
    ProgrammaticSample,
    ProgrammaticTaskGenerator,
    SleepConsolidationEngine,
    VerifiedReplayBuffer,
)
from .logger import NullLogger, WandbLogger
from .self_mutation import (
    EvolutionGenerationReport,
    MutationCandidateResult,
    SelfMutationEngine,
)
from .trainer import Trainer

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

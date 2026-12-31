import math
from typing import Any

import torch

import lucid_machines.model.config as defaults
from lucid_machines.model import MoE_FFN

from .muon import Muon

try:
    from bitsandbytes.optim import AdamW8bit

    HAS_8BIT = True
except ImportError:
    HAS_8BIT = False
    AdamW8bit = None


from lucid_machines.kernels.fast_bf16_sr import bf16_stochastic_round_update_batch_
from lucid_machines.ops.centroid_steer import (
    batched_qr,
    polar_stiefel_retraction,
    subspace_projection,
)
from lucid_machines.ops.centroid_steer import (
    batched_subspace_projection as batched_fast_subspace_projection,
)


def fast_subspace_projection(
    grad: torch.Tensor,
    rank: int,
    niter: int = 2,
    cond_threshold: float = 1e4,
    eps_shift: float = 1e-7,
    orth_tol: float = 1e-4,
) -> tuple[torch.Tensor, str]:
    """High-performance CUDA/CPU Subspace Iteration via condition-monitored QR with Householder fallback.

    Replaces slow cuSOLVER svd_lowrank with direct Tensor Core GEMM + condition-monitored
    Gram orthogonalization and Householder QR fallback.
    """
    m, n = grad.shape
    side = "left" if m <= n else "right"
    proj = subspace_projection(
        grad,
        rank,
        niter=niter,
        cond_threshold=cond_threshold,
        eps_shift=eps_shift,
        orth_tol=orth_tol,
    )
    return proj, side


batched_qr = batched_qr
polar_stiefel_retraction = polar_stiefel_retraction


class _SyncedParamGroup(dict):
    """Dictionary subclass wrapping outer param_groups so that lr_scheduler updates
    immediately cascade to all internal optimizer tiers (Base AdamW, Muon, Expert Centroid)."""

    def __init__(self, optimizer, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._optimizer = optimizer

    def __setitem__(self, key, value):
        old_val = self.get(key, None)
        super().__setitem__(key, value)
        if key == "lr" and getattr(self, "_optimizer", None) is not None:
            if getattr(self._optimizer, "_in_set_lr", False):
                return
            if hasattr(self._optimizer, "base_optimizer") and old_val != value:
                self._optimizer.set_lr(value)


class CentroidSteerOptimizer(torch.optim.Optimizer):
    """LucidMachines CentroidSteer 3-Tier Partitioned Optimizer.

    Partitions model parameters into three specialized optimization tiers:
    1. Tier 1 (Muon): Newton-Schulz 5th-order orthogonalization for 2D hidden linear weights.
    2. Tier 2 (CentroidSteer): Low-rank triangular subspace projection along router centroids for MoE routed experts.
    3. Tier 3 (Base AdamW): Fused AdamW or 8-bit AdamW for 1D parameters, layer norms, biases, and vocabulary embeddings.

    Parameter Role Overrides (`param_roles`):
        Pass a dictionary mapping parameter names (str) or parameter tensors to target roles:
        - "muon", "orthogonal": Routes 2D parameters to Tier 1 Muon.
        - "expert", "centroid", "subspace": Routes 2D+ parameters to Tier 2 CentroidSteer.
        - "base", "adamw", "embedding", "vocab", "head", "router", "1d", "norm": Routes parameters to Tier 3 Base AdamW.
        Explicit `param_roles` possess highest precedence and unconditionally override all automatic module-type,
        naming, tied-weight, and aspect-ratio heuristics.
    """

    batched_qr = staticmethod(batched_qr)

    def __init__(
        self,
        model=None,
        lr=defaults.LR,
        betas=defaults.BETAS,
        weight_decay=defaults.WEIGHT_DECAY,
        rank=defaults.GALORE_RANK,
        update_gap=defaults.GALORE_UPDATE_GAP,
        steer_scale=defaults.STEER_SCALE,
        steer_update_gap=getattr(defaults, "STEER_UPDATE_GAP", 10),
        expert_lr=None,
        expert_betas=defaults.GALORE_BETAS,
        expert_wd=defaults.GALORE_WEIGHT_DECAY,
        use_muon=getattr(defaults, "USE_MUON", True),
        muon_lr: float | None = None,
        muon_momentum=getattr(defaults, "MUON_MOMENTUM", 0.95),
        muon_weight_decay=getattr(defaults, "MUON_WEIGHT_DECAY", 0.01),
        muon_ns_steps=getattr(defaults, "MUON_NS_STEPS", 3),
        muon_rms_target: float | None = None,
        svd_device="auto",
        use_triangular_core=getattr(defaults, "USE_TRIANGULAR_CORE", True),
        use_8bit_base: bool = getattr(defaults, "USE_8BIT_BASE", False),
        subspace_stride: int = 1,
        adaptive_subspace_refresh: bool = False,
        energy_threshold: float = 0.50,
        min_subspace_gap: int = 5,
        max_subspace_gap: int = 50,
        param_roles: dict[str | torch.nn.Parameter, str] | None = None,
        core_mask_mode: str = "full",
        steer_mode: str = "upgraded",
        num_steer_dirs: int = getattr(defaults, "CENTROID_SUBSPACE_DIRS", 4),
        use_rms_steer: bool = False,
        perp_rms_match: bool = False,
        tail_scale: float = 0.0,
        tail_mode: str = "scalar",
        core_scale: float = 1.0,
        use_core: bool = True,
        attach_dense_hooks: bool = False,
        transport_drift_clip: float | None = None,
        surprise_orth_blend: bool = False,
        min_parallel_ratio: float = 0.25,
        max_parallel_ratio: float = 1.0,
        *,
        params=None,
    ):
        if model is None and params is not None:
            model = params
        if model is None:
            raise ValueError("CentroidSteerOptimizer requires 'model' or 'params'")
        if steer_mode == "random_subspace":
            steer_mode = "random_same_mem"
        if steer_mode not in ("upgraded", "legacy", "random_same_mem"):
            raise ValueError(f"Unknown steer_mode={steer_mode!r}; expected 'upgraded', 'legacy', or 'random_same_mem'")
        if expert_lr is None:
            expert_lr = lr
        if muon_lr is None:
            muon_lr = min(0.02, max(0.001, lr * 2.0))
        defaults_dict = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        dummy_param = torch.nn.Parameter(torch.zeros(1))
        initial_group = _SyncedParamGroup(
            self, {"params": [dummy_param], "lr": lr, "betas": betas, "weight_decay": weight_decay}
        )
        super().__init__([initial_group], defaults_dict)
        self.param_groups = [initial_group]
        self.model = model
        self.rank = rank
        self.update_gap = update_gap
        self.step_count = 0
        self.steer_scale = steer_scale
        self.steer_update_gap = steer_update_gap
        self.steer_mode = steer_mode
        self.num_steer_dirs = max(1, int(num_steer_dirs))
        self.use_rms_steer = bool(use_rms_steer)
        self.perp_rms_match = bool(perp_rms_match)
        self.tail_scale = max(0.0, float(tail_scale))
        if tail_mode not in ("scalar", "channel", "whitened"):
            raise ValueError(f"Unknown tail_mode={tail_mode!r}; expected 'scalar', 'channel', or 'whitened'")
        self.tail_mode = str(tail_mode)
        self.core_scale = max(0.0, float(core_scale))
        self.use_core = bool(use_core)
        self.attach_dense_hooks = bool(attach_dense_hooks)
        self._dense_hook_handles: list[Any] = []
        self.transport_drift_clip = (
            float(transport_drift_clip) if transport_drift_clip is not None else None
        )
        self.surprise_orth_blend = bool(surprise_orth_blend)
        self.min_parallel_ratio = max(0.0, min(1.0, float(min_parallel_ratio)))
        self.max_parallel_ratio = max(self.min_parallel_ratio, min(1.0, float(max_parallel_ratio)))
        self._surprise_level: float = 0.0
        self._parallel_ratio: float = self.max_parallel_ratio
        self._surprise_steer_boost: float = 1.0
        self._grassmann_drift_sum: float = 0.0
        self._grassmann_drift_max: float = 0.0
        self._grassmann_drift_count: int = 0
        self._grassmann_damped_count: int = 0
        self.expert_lr = expert_lr
        self.initial_expert_lr = expert_lr
        self.expert_betas = expert_betas
        self.expert_wd = expert_wd
        self.use_muon = use_muon
        self.svd_device = svd_device
        self.initial_base_lr = lr
        self.initial_muon_lr = muon_lr
        self._last_synced_lr = lr
        self.use_triangular_core = use_triangular_core
        if core_mask_mode not in ("full", "triu"):
            raise ValueError(f"Unknown core_mask_mode={core_mask_mode!r}; expected 'full' or 'triu'")
        self.core_mask_mode = core_mask_mode
        self.use_8bit_base = use_8bit_base
        self.subspace_stride = max(1, int(subspace_stride))
        self.adaptive_subspace_refresh = adaptive_subspace_refresh
        self.energy_threshold = energy_threshold
        self.min_subspace_gap = min_subspace_gap
        self.max_subspace_gap = max_subspace_gap
        self.param_roles = param_roles or {}
        self._triangular_buffers = {}
        self._qr_telemetry_gpu: torch.Tensor | None = None
        self.qr_telemetry = {
            "total_qr_calls": 0,
            "cholesky_fast_path_survivals": 0,
            "householder_fallbacks": 0,
            "primary_fallback_reasons": {
                "degenerate_columns": 0,
                "cholesky_non_positive_definite": 0,
                "condition_ratio_exceeded": 0,
                "orthogonality_tolerance_exceeded": 0,
            },
            "overlapping_triggers": {
                "degenerate_columns": 0,
                "cholesky_non_positive_definite": 0,
                "condition_ratio_exceeded": 0,
                "orthogonality_tolerance_exceeded": 0,
            },
        }

        self.non_expert_params = []
        self.muon_params = []
        self.layer_groups = []
        seen_param_ids = set()

        # Build unified explicit parameter role dictionary
        explicit_param_roles: dict[int, str] = {}
        if self.param_roles:
            import fnmatch

            named_map = dict(model.named_parameters()) if isinstance(model, torch.nn.Module) else {}
            for k_role, r_val in self.param_roles.items():
                r_val_norm = str(r_val).lower().strip()
                if isinstance(k_role, str):
                    if "*" in k_role or "?" in k_role or "[" in k_role:
                        matched_any = False
                        for p_name, p_tensor in named_map.items():
                            if fnmatch.fnmatch(p_name, k_role):
                                explicit_param_roles[id(p_tensor)] = r_val_norm
                                matched_any = True
                        if not matched_any:
                            raise KeyError(f"param_roles wildcard pattern '{k_role}' matched zero model parameters.")
                    elif k_role in named_map:
                        explicit_param_roles[id(named_map[k_role])] = r_val_norm
                    else:
                        # Reject ambiguous suffix matches while providing clear error diagnosis
                        matching_suffixes = [p_name for p_name in named_map if p_name.endswith(f".{k_role}")]
                        if len(matching_suffixes) > 1:
                            raise ValueError(
                                f"param_roles key '{k_role}' is ambiguous and matches multiple parameters: {matching_suffixes}. "
                                f"Use exact full parameter names or explicit wildcards (e.g. '*{k_role}')."
                            )
                        elif len(matching_suffixes) == 1:
                            explicit_param_roles[id(named_map[matching_suffixes[0]])] = r_val_norm
                        else:
                            raise KeyError(
                                f"param_roles key '{k_role}' is not an exact parameter name. "
                                f"Use exact full parameter names or explicit wildcards (e.g. '*{k_role}')."
                            )
                elif isinstance(k_role, (torch.nn.Parameter, torch.Tensor)):
                    explicit_param_roles[id(k_role)] = r_val_norm

        if isinstance(model, torch.nn.Module):
            # Precedence Rule 1: User-specified param_roles completely override ALL automatic heuristics
            if explicit_param_roles:
                for name, param in model.named_parameters():
                    if id(param) in explicit_param_roles and param.requires_grad:
                        role = explicit_param_roles[id(param)]
                        seen_param_ids.add(id(param))
                        if role in ("muon", "orthogonal") and param.dim() == 2:
                            self.muon_params.append(param)
                        elif role in ("expert", "centroid", "subspace") and param.dim() >= 2:
                            self.layer_groups.append(
                                {
                                    "module": None,
                                    "expert_idx": None,
                                    "param": param,
                                    "projection": None,
                                    "projection_side": "left" if param.shape[0] <= param.shape[1] else "right",
                                    "proj_step": 0,
                                    "state": {"momentum": None, "variance": None, "step": 0},
                                }
                            )
                        else:
                            # ("adamw", "base", "embedding", "vocab", "1d", "norm")
                            self.non_expert_params.append(param)

            # 1. Module-type detection for embeddings (nn.Embedding, nn.EmbeddingBag) and routers
            router_param_ids = set()
            embedding_param_ids = set()

            for mod_name, module in model.named_modules():
                if isinstance(module, (torch.nn.Embedding, torch.nn.EmbeddingBag)):
                    for p in module.parameters():
                        if id(p) not in seen_param_ids:
                            embedding_param_ids.add(id(p))
                elif isinstance(module, MoE_FFN) and hasattr(module, "router"):
                    for p in module.router.parameters():
                        if id(p) not in seen_param_ids:
                            router_param_ids.add(id(p))
                elif (
                    module.__class__.__name__ in ("GumbelSoftmaxRouter", "Router", "TopKRouter")
                    or "router" in mod_name.lower()
                    or mod_name.endswith(".router")
                ):
                    for p in module.parameters():
                        if id(p) not in seen_param_ids:
                            router_param_ids.add(id(p))

            # 2. Check for tied weights with input embeddings
            input_embed_data_ptrs = set()
            for mod in model.modules():
                if isinstance(mod, (torch.nn.Embedding, torch.nn.EmbeddingBag)) and hasattr(mod, "weight"):
                    input_embed_data_ptrs.add(mod.weight.data_ptr())

            # 3. Naming heuristics and aspect-ratio safeguards
            for name, param in model.named_parameters():
                if id(param) in seen_param_ids:
                    continue

                # Tied weight check
                if param.data_ptr() in input_embed_data_ptrs:
                    embedding_param_ids.add(id(param))
                    continue

                name_lower = name.lower()
                if any(
                    k in name_lower
                    for k in (
                        "embed",
                        "wte",
                        "wpe",
                        "exit_head",
                        "final_head",
                        "lm_head",
                        "classifier",
                        "output_head",
                        "token_table",
                    )
                ):
                    embedding_param_ids.add(id(param))
                    continue

                # Large vocabulary aspect-ratio safeguard: matrices where max dim >= 1000 and ratio >= 4.0
                if param.dim() == 2:
                    d_max = max(param.shape[0], param.shape[1])
                    d_min = min(param.shape[0], param.shape[1])
                    if d_max >= 1000 and (d_max / max(d_min, 1)) >= 4.0:
                        embedding_param_ids.add(id(param))
                        continue

            # 1. Count MoE routed experts
            num_expert_groups = 0
            counting_seen = set()
            for name, module in model.named_modules():
                if isinstance(module, MoE_FFN) or getattr(module, "_centroid_hook_attached", False):
                    for expert_idx, expert in enumerate(module.experts):
                        for subname, submod in expert.named_modules():
                            if hasattr(submod, "weight") and isinstance(submod.weight, torch.nn.Parameter):
                                p = submod.weight
                                if p.requires_grad and p.dim() >= 2 and id(p) not in counting_seen:
                                    counting_seen.add(id(p))
                                    num_expert_groups += 1

            group_idx = 0

            # 1. Populate MoE routed experts (with Centroid Steering)
            for name, module in model.named_modules():
                if isinstance(module, MoE_FFN) or getattr(module, "_centroid_hook_attached", False):
                    for expert_idx, expert in enumerate(module.experts):
                        expert_params = []
                        for subname, submod in expert.named_modules():
                            if hasattr(submod, "weight") and isinstance(submod.weight, torch.nn.Parameter):
                                p = submod.weight
                                if p.requires_grad and p.dim() >= 2 and id(p) not in seen_param_ids:
                                    seen_param_ids.add(id(p))
                                    expert_params.append((subname, p))
                        for pos_idx, (subname, p) in enumerate(expert_params):
                            if "down_proj" in subname or subname == "w2":
                                steer_role = "hidden"
                            elif "gate_proj" in subname or "up_proj" in subname or subname in ("w1", "w3"):
                                steer_role = "input"
                            elif (
                                hasattr(module, "dim")
                                and hasattr(module, "hidden_dim")
                                and module.dim != module.hidden_dim
                                and p.ndim >= 2
                            ):
                                steer_role = "input" if p.shape[1] == module.dim else "hidden"
                            else:
                                steer_role = "input" if pos_idx == 0 else "hidden"
                            self.layer_groups.append(
                                {
                                    "module": module,
                                    "expert_idx": expert_idx,
                                    "expert": expert,
                                    "steer_role": steer_role,
                                    "param": p,
                                    "projection": None,
                                    "projection_side": "left" if p.shape[0] <= p.shape[1] else "right",
                                    "proj_step": 0,
                                    "state": {"momentum": None, "variance": None, "step": 0},
                                }
                            )
                            group_idx += 1

            # Map weight param id -> owning nn.Linear so dense 2D weights (e.g. attention q/k/v/o_proj)
            # can optionally receive activation-subspace hooks when use_muon=False.
            param_to_linear: dict[int, torch.nn.Module] = {}
            for _mname, _mod in model.named_modules():
                if isinstance(_mod, torch.nn.Linear) and getattr(_mod, "weight", None) is not None:
                    param_to_linear[id(_mod.weight)] = _mod

            # 2. Populate remaining 2D parameters
            for name, param in model.named_parameters():
                if param.requires_grad and param.dim() == 2 and id(param) not in seen_param_ids:
                    seen_param_ids.add(id(param))
                    if self.use_muon and id(param) not in router_param_ids and id(param) not in embedding_param_ids:
                        # Hidden 2D linear weight (Attention GLA, Shared Expert, Exit Heads) -> Muon
                        self.muon_params.append(param)
                    elif (
                        not self.use_muon and id(param) not in router_param_ids and id(param) not in embedding_param_ids
                    ):
                        lin_mod = param_to_linear.get(id(param))
                        dense_mod = None
                        dense_e_idx = None
                        if self.attach_dense_hooks and self.steer_scale > 0.0 and lin_mod is not None:
                            if self.steer_mode != "random_same_mem":
                                h_dense = attach_linear_subspace_hook(lin_mod, num_dirs=self.num_steer_dirs)
                                if h_dense is not None:
                                    self._dense_hook_handles.append(h_dense)
                            dense_mod = lin_mod
                            dense_e_idx = 0
                        self.layer_groups.append(
                            {
                                "module": dense_mod,
                                "expert_idx": dense_e_idx,
                                "steer_role": "input",
                                "param": param,
                                "projection": None,
                                "projection_side": "left" if param.shape[0] <= param.shape[1] else "right",
                                "proj_step": 0,
                                "state": {"momentum": None, "variance": None, "step": 0},
                            }
                        )
                        group_idx += 1
                    else:
                        # Router head or token embedding -> Base Optimizer (AdamW)
                        self.non_expert_params.append(param)

            # 3. 1D parameters (RMSNorm, biases) -> Base Optimizer (AdamW)
            for name, param in model.named_parameters():
                if param.requires_grad and id(param) not in seen_param_ids:
                    seen_param_ids.add(id(param))
                    self.non_expert_params.append(param)
        else:
            # Iterable of parameters or parameter groups
            for p in model:
                if isinstance(p, dict) and "params" in p:
                    param_candidates = p["params"]
                else:
                    param_candidates = [p]
                for param in param_candidates:
                    if not isinstance(param, (torch.nn.Parameter, torch.Tensor)):
                        continue
                    if param.requires_grad and id(param) not in seen_param_ids:
                        seen_param_ids.add(id(param))
                        if id(param) in explicit_param_roles:
                            role = explicit_param_roles[id(param)]
                            if role in ("muon", "orthogonal") and param.dim() == 2:
                                self.muon_params.append(param)
                            elif role in ("expert", "centroid", "subspace") and param.dim() >= 2:
                                self.layer_groups.append(
                                    {
                                        "module": None,
                                        "expert_idx": None,
                                        "param": param,
                                        "projection": None,
                                        "projection_side": "left" if param.shape[0] <= param.shape[1] else "right",
                                        "proj_step": 0,
                                        "state": {"momentum": None, "variance": None, "step": 0},
                                    }
                                )
                            else:
                                self.non_expert_params.append(param)
                            continue

                        if self.use_muon and param.dim() == 2:
                            # Vocabulary embedding tables (e.g. [vocab_size, dim]) must stay on base AdamW
                            is_vocab_embedding = (
                                max(param.shape[0], param.shape[1]) >= 1000
                                and max(param.shape[0], param.shape[1]) / min(param.shape[0], param.shape[1]) >= 4.0
                            )
                            if is_vocab_embedding:
                                self.non_expert_params.append(param)
                            else:
                                self.muon_params.append(param)
                        elif param.dim() >= 2:
                            self.layer_groups.append(
                                {
                                    "module": None,
                                    "expert_idx": None,
                                    "param": param,
                                    "projection": None,
                                    "projection_side": "left" if param.shape[0] <= param.shape[1] else "right",
                                    "proj_step": 0,
                                    "state": {"momentum": None, "variance": None, "step": 0},
                                }
                            )
                        else:
                            self.non_expert_params.append(param)

        if self.use_muon and len(self.muon_params) > 0:
            self.muon_optimizer = Muon(
                self.muon_params,
                lr=muon_lr,
                momentum=muon_momentum,
                weight_decay=muon_weight_decay,
                ns_steps=muon_ns_steps,
                rms_target=muon_rms_target,
            )
        else:
            self.muon_optimizer = None

        if len(self.non_expert_params) > 0:
            if (
                self.use_8bit_base
                and HAS_8BIT
                and AdamW8bit is not None
                and torch.cuda.is_available()
                and any(p.is_cuda for p in self.non_expert_params)
            ):
                self.base_optimizer = AdamW8bit(self.non_expert_params, lr=lr, betas=betas, weight_decay=weight_decay)
            elif torch.cuda.is_available() and any(p.is_cuda for p in self.non_expert_params):
                try:
                    self.base_optimizer = torch.optim.AdamW(
                        self.non_expert_params, lr=lr, betas=betas, weight_decay=weight_decay, fused=True
                    )
                except Exception:
                    self.base_optimizer = torch.optim.AdamW(
                        self.non_expert_params, lr=lr, betas=betas, weight_decay=weight_decay
                    )
            elif HAS_8BIT and AdamW8bit is not None and any(p.is_cuda for p in self.non_expert_params):
                self.base_optimizer = AdamW8bit(self.non_expert_params, lr=lr, betas=betas, weight_decay=weight_decay)
            else:
                self.base_optimizer = torch.optim.AdamW(
                    self.non_expert_params, lr=lr, betas=betas, weight_decay=weight_decay
                )
        else:
            self.base_optimizer = None

    def zero_grad(self, set_to_none=True):
        if self.base_optimizer is not None:
            self.base_optimizer.zero_grad(set_to_none=set_to_none)
        if self.muon_optimizer is not None:
            self.muon_optimizer.zero_grad(set_to_none=set_to_none)
        for group in self.layer_groups:
            p = group["param"]
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.detach_()
                    p.grad.zero_()

    def set_lr(self, lr, expert_lr=None):
        if getattr(self, "_in_set_lr", False):
            return
        self._in_set_lr = True
        try:
            self._last_synced_lr = lr
            if hasattr(self, "param_groups") and self.param_groups:
                self.param_groups[0]["lr"] = lr
            if self.base_optimizer is not None:
                for pg in self.base_optimizer.param_groups:
                    pg["lr"] = lr
            if expert_lr is not None:
                self.expert_lr = expert_lr
            elif hasattr(self, "initial_expert_lr") and self.initial_expert_lr is not None:
                ratio = lr / max(1e-12, self.initial_base_lr)
                self.expert_lr = self.initial_expert_lr * ratio
            else:
                self.expert_lr = lr
            if self.muon_optimizer is not None:
                ratio = lr / max(1e-12, self.initial_base_lr)
                for pg in self.muon_optimizer.param_groups:
                    pg["lr"] = self.initial_muon_lr * ratio
        finally:
            self._in_set_lr = False

    def set_surprise_level(self, surprise: float) -> float:
        """Modulate parallel vs. orthogonal subspace balance based on normalized surprise in [0, 1]."""
        s = max(0.0, min(1.0, float(surprise)))
        self._surprise_level = s
        self._parallel_ratio = self.max_parallel_ratio - s * (self.max_parallel_ratio - self.min_parallel_ratio)
        self._surprise_steer_boost = 1.0 + 0.5 * s
        return self._parallel_ratio

    def _effective_steer_scale(self) -> float:
        if getattr(self, "surprise_orth_blend", False):
            return float(self.steer_scale) * float(getattr(self, "_surprise_steer_boost", 1.0))
        return float(self.steer_scale)

    def sync_lr_from_param_groups(self):
        """Automatically synchronizes learning rate changes from outer PyTorch lr_schedulers to internal tiers."""
        if hasattr(self, "param_groups") and self.param_groups:
            current_outer_lr = self.param_groups[0].get("lr", self.initial_base_lr)
            if getattr(self, "_last_synced_lr", None) != current_outer_lr:
                self.set_lr(current_outer_lr)

    @torch.no_grad()
    def step_parameters(self, params: Any, is_global_step_end: bool = False):
        """Executes optimizer step on a specific subset of parameters (e.g. single layer or root components)."""
        self.sync_lr_from_param_groups()
        param_list = list(params) if not isinstance(params, list) else params
        param_ids = {id(p) for p in param_list if p.grad is not None}
        if not param_ids:
            if is_global_step_end:
                self.step_count += 1
            return

        # 1. Step matching parameters in base_optimizer (AdamW / 8-bit AdamW)
        if self.base_optimizer is not None:
            for group in self.base_optimizer.param_groups:
                matching = [p for p in group["params"] if id(p) in param_ids]
                if matching:
                    orig_params = group["params"]
                    group["params"] = matching
                    try:
                        self.base_optimizer.step()
                    finally:
                        group["params"] = orig_params

        # 2. Step matching parameters in muon_optimizer
        if self.muon_optimizer is not None:
            for group in self.muon_optimizer.param_groups:
                matching = [p for p in group["params"] if id(p) in param_ids]
                if matching:
                    orig_params = group["params"]
                    group["params"] = matching
                    try:
                        self.muon_optimizer.step()
                    finally:
                        group["params"] = orig_params

        # 3. Step matching expert parameters in layer_groups (Centroid + GaLore)
        expert_lr = self.expert_lr
        expert_beta1, expert_beta2 = self.expert_betas
        expert_wd = self.expert_wd

        active_groups = []
        for group in self.layer_groups:
            p = group["param"]
            if id(p) in param_ids and p.grad is not None:
                active_groups.append(group)

        if not active_groups:
            if is_global_step_end:
                self.step_count += 1
            return

        with torch.amp.autocast(device_type=active_groups[0]["param"].device.type, enabled=False):
            return self._step_active_groups_unautocast(
                active_groups,
                expert_lr=expert_lr,
                expert_beta1=expert_beta1,
                expert_beta2=expert_beta2,
                expert_wd=expert_wd,
                is_global_step_end=is_global_step_end,
            )

    @torch.no_grad()
    def _step_active_groups_unautocast(
        self,
        active_groups: list[dict[str, Any]],
        *,
        expert_lr: float,
        expert_beta1: float,
        expert_beta2: float,
        expert_wd: float,
        is_global_step_end: bool = False,
    ):
        if self.use_triangular_core:
            if getattr(self, "steer_mode", "upgraded") in ("upgraded", "random_same_mem"):
                return self._step_triangular_direct_sum_v3(active_groups, is_global_step_end=is_global_step_end)
            # Universal Triangular I-Matrix Engine (Legacy v2 mode)
            # Condenses all parameter matrices into (N, rank+1, rank+1) Upper Triangles
            # using dual isometric I-bases (Q_L^T Q_L = I, Q_R^T Q_R = I)
            N = len(active_groups)
            device = active_groups[0]["param"].device
            dtype = active_groups[0]["param"].dtype

            if not hasattr(self, "_triangular_buffers"):
                self._triangular_buffers = {}
            buf_key = ("v2", device, dtype)
            buf = self._triangular_buffers.get(buf_key)
            if buf is None or buf["batch_mom"].size(0) < N:
                alloc_n = max(N, len(self.layer_groups))
                buf = {
                    "batch_mom": torch.zeros(alloc_n, self.rank + 1, self.rank + 1, device=device, dtype=torch.float32),
                    "batch_var": torch.zeros(alloc_n, self.rank + 1, self.rank + 1, device=device, dtype=torch.float32),
                    "R_batch": torch.zeros(alloc_n, self.rank + 1, self.rank + 1, device=device, dtype=dtype),
                    "batch_delta_R": torch.zeros(alloc_n, self.rank + 1, self.rank + 1, device=device, dtype=dtype),
                    "step_vals": torch.zeros(alloc_n, 1, 1, device=device, dtype=torch.float32),
                    "steer_step_vals": torch.zeros(alloc_n, 1, 1, device=device, dtype=torch.float32),
                }
                self._triangular_buffers[buf_key] = buf
            batch_mom = buf["batch_mom"][:N]
            batch_var = buf["batch_var"][:N]
            R_batch = buf["R_batch"][:N]
            batch_delta_R = buf["batch_delta_R"][:N]
            step_vals = buf["step_vals"][:N]
            steer_step_vals = buf["steer_step_vals"][:N]
            R_batch.zero_()
            batch_delta_R.zero_()

            if not hasattr(self, "_bucket_buffers"):
                self._bucket_buffers = {}

            # Group active_groups by (m, n, r, steer_role) so each bucket has uniform geometry & steering axis
            raw_buckets = {}
            for g in active_groups:
                m, n = g["param"].shape
                r = min(self.rank, min(m, n))
                s_role = g.get("steer_role", "input")
                key = (m, n, r, s_role)
                if key not in raw_buckets:
                    raw_buckets[key] = []
                raw_buckets[key].append(g)

            shape_buckets = []
            cursor = 0
            for key, g_list in raw_buckets.items():
                K = len(g_list)
                shape_buckets.append((key, cursor, cursor + K, g_list))
                cursor += K

            def _batched_qr(Y_mat: torch.Tensor, target_dtype: torch.dtype = dtype) -> torch.Tensor:
                Q, diag = batched_qr(
                    Y_mat,
                    cond_threshold=1e4,
                    eps_shift=1e-7,
                    orth_tol=1e-4,
                    return_diagnostics=True,
                    out_dtype=target_dtype,
                )
                self._record_qr_diagnostics(diag)
                return Q

            bucket_cache = []
            step_list = [0.0] * N
            steer_step_list = [0.0] * N
            is_upgraded = getattr(self, "steer_mode", "upgraded") == "upgraded"
            n_steer_dirs = int(getattr(self, "num_steer_dirs", 4))

            # 1 & 2. Batched Subspace Init/Update, Batched Centroid Steering, and Batched Projection
            for (m, n, r, steer_role), start, end, g_list in shape_buckets:
                K = end - start
                d_small = min(m, n)
                d_large = max(m, n)
                side = "left" if m <= n else "right"
                centroid_on_ql = m > n
                in_dim = n

                def _extract_steering_pair(g):
                    mod = g["module"]
                    e_idx = g["expert_idx"]
                    if mod is None or e_idx is None:
                        return None, None
                    if hasattr(mod, "get_expert_steering_directions"):
                        return mod.get_expert_steering_directions(
                            e_idx,
                            steer_role=steer_role,
                            num_dirs=n_steer_dirs,
                            steer_mode=getattr(self, "steer_mode", "upgraded"),
                            device=device,
                            dtype=dtype,
                        )
                    if getattr(mod, "last_centroids", None) is None or e_idx >= mod.last_centroids.size(0):
                        return None, None
                    c_e = mod.last_centroids[e_idx].to(device=device, dtype=dtype)
                    if steer_role == "hidden":
                        if is_upgraded and getattr(mod, "last_hidden_centroids", None) is not None:
                            h_raw = mod.last_hidden_centroids[e_idx]
                            if float(h_raw.float().norm().item()) > 1e-8:
                                h_c = h_raw.to(device=device, dtype=dtype)
                                return h_c, h_c.unsqueeze(-1)
                        exp = g.get("expert")
                        if exp is not None and len(exp) >= 2:
                            with torch.no_grad():
                                h = exp[0](c_e.unsqueeze(0))
                                if len(exp) > 2:
                                    h = exp[1](h)
                                return h.squeeze(0).to(device=device, dtype=dtype), None
                        return None, None
                    return c_e, None

                bkey = ("v2", m, n, r, steer_role, device, dtype)
                bbuf = self._bucket_buffers.get(bkey)
                if bbuf is None or bbuf["QL_stack"].size(0) < K:
                    bbuf = {
                        "QL_stack": torch.zeros(K, d_small, self.rank + 1, device=device, dtype=dtype),
                        "QR_stack": torch.zeros(K, d_large, self.rank + 1, device=device, dtype=dtype),
                    }
                    self._bucket_buffers[bkey] = bbuf
                QL_stack = bbuf["QL_stack"][:K]
                QR_stack = bbuf["QR_stack"][:K]

                G_raw = torch.stack([g["param"].grad.data for g in g_list], dim=0)
                G_stack = G_raw if m <= n else G_raw.transpose(1, 2)  # [K, d_small, d_large]

                init_flags = [g.get("Q_L") is None for g in g_list]
                upd_flags = []
                for b_idx, g in enumerate(g_list):
                    if init_flags[b_idx]:
                        upd_flags.append(False)
                        continue
                    steps_since_proj = self.step_count - g.get("proj_step", 0)
                    time_refresh = steps_since_proj >= self.update_gap
                    energy_refresh = (
                        self.adaptive_subspace_refresh
                        and steps_since_proj >= self.min_subspace_gap
                        and float(g.get("last_energy_ratio", 1.0)) < self.energy_threshold
                    )
                    upd_flags.append(time_refresh or energy_refresh)
                any_refresh = any(init_flags) or any(upd_flags)

                steer_pairs = (
                    [_extract_steering_pair(g) for g in g_list] if self.steer_scale > 0 else [(None, None)] * K
                )

                if any_refresh:
                    # Periodic refresh path (every update_gap steps): performs one boolean vector readback
                    # per shape bucket to filter unrouted zero-gradient experts before batched_qr.
                    # Non-refresh steps (95%–99.5% of training) bypass this block completely with zero host-device syncs.
                    refresh_indices = [b_idx for b_idx in range(K) if init_flags[b_idx] or upd_flags[b_idx]]
                    G_ref_all = G_stack[refresh_indices].float()
                    g_norms = torch.linalg.norm(G_ref_all, dim=(1, 2))
                    nz_flags = (g_norms > 1e-12).tolist()
                    qr_sub_indices = [i for i, nz in enumerate(nz_flags) if nz]
                    qr_bucket_indices = [refresh_indices[i] for i in qr_sub_indices]

                    qr_map: dict[int, int] = {}
                    ql_out: torch.Tensor | None = None
                    qr_out: torch.Tensor | None = None

                    if qr_bucket_indices:
                        G_qr = G_ref_all[qr_sub_indices]
                        has_preset_proj = all(
                            (
                                init_flags[b_idx]
                                and g_list[b_idx].get("projection") is not None
                                and tuple(g_list[b_idx]["projection"].shape) == (d_small, r)
                            )
                            for b_idx in qr_bucket_indices
                        )
                        if has_preset_proj:
                            ql_f32 = torch.stack(
                                [
                                    g_list[b_idx]["projection"].to(device=device, dtype=torch.float32)
                                    for b_idx in qr_bucket_indices
                                ],
                                dim=0,
                            )
                            Z = torch.bmm(G_qr.transpose(1, 2), ql_f32)
                            qr_out = _batched_qr(Z, target_dtype=dtype)
                            ql_out = ql_f32.to(dtype=dtype)
                        else:
                            K_qr = len(qr_bucket_indices)
                            Omega = torch.randn(K_qr, d_large, r, device=device, dtype=torch.float32)
                            G_work = G_qr
                            c_hat_qr: torch.Tensor | None = None
                            if is_upgraded and self.steer_scale > 0:
                                ref_c_vecs = [steer_pairs[b_i][0] for b_i in qr_bucket_indices]
                                if all(c_v is not None and c_v.numel() == in_dim for c_v in ref_c_vecs):
                                    C_qr = torch.stack([c_v.float() for c_v in ref_c_vecs], dim=0)  # [K_qr, in_dim]
                                    c_qr_norm = C_qr.norm(dim=-1, keepdim=True)
                                    c_hat_qr = torch.where(
                                        c_qr_norm > 1e-8, C_qr / c_qr_norm.clamp_min(1e-8), torch.zeros_like(C_qr)
                                    ).unsqueeze(-1)  # [K_qr, in_dim, 1]
                                    if centroid_on_ql:
                                        G_defl = G_qr - torch.bmm(c_hat_qr, torch.bmm(c_hat_qr.transpose(1, 2), G_qr))
                                    else:
                                        G_defl = G_qr - torch.bmm(torch.bmm(G_qr, c_hat_qr), c_hat_qr.transpose(1, 2))
                                    defl_norm = torch.linalg.norm(G_defl, dim=(1, 2), keepdim=True)
                                    G_work = torch.where(defl_norm > 1e-9, G_defl, G_qr)

                                    # Seed leading probe columns with secondary multi-directional activation directions
                                    if r >= 2:
                                        for q_i, b_i in enumerate(qr_bucket_indices):
                                            c_sub_i = steer_pairs[b_i][1]
                                            if c_sub_i is not None and c_sub_i.ndim == 2 and c_sub_i.size(1) >= 2:
                                                k_s = min(c_sub_i.size(1) - 1, max(1, r // 2))
                                                u_sec = c_sub_i[:, 1 : 1 + k_s].float()  # [in_dim, k_s]
                                                if centroid_on_ql:
                                                    v_seed = torch.mm(G_work[q_i].t(), u_sec)  # [d_large, k_s]
                                                else:
                                                    c_h_i = c_hat_qr[q_i]  # [d_large, 1]
                                                    v_seed = u_sec - torch.mm(c_h_i, torch.mm(c_h_i.t(), u_sec))
                                                v_s_norm = v_seed.norm(dim=0, keepdim=True)
                                                valid_s = v_s_norm > 1e-8
                                                Omega[q_i, :, :k_s] = torch.where(
                                                    valid_s, v_seed / v_s_norm.clamp_min(1e-8), Omega[q_i, :, :k_s]
                                                )

                            Y = torch.bmm(G_work, Omega)
                            if c_hat_qr is not None and centroid_on_ql:
                                Y_d = Y - torch.bmm(c_hat_qr, torch.bmm(c_hat_qr.transpose(1, 2), Y))
                                Y = torch.where(torch.linalg.norm(Y_d, dim=1, keepdim=True) > 1e-9, Y_d, Y)
                            ql_f32 = _batched_qr(Y, target_dtype=torch.float32)
                            Z = torch.bmm(G_work.transpose(1, 2), ql_f32)
                            if c_hat_qr is not None and not centroid_on_ql:
                                Z_d = Z - torch.bmm(c_hat_qr, torch.bmm(c_hat_qr.transpose(1, 2), Z))
                                Z = torch.where(torch.linalg.norm(Z_d, dim=1, keepdim=True) > 1e-9, Z_d, Z)
                            qr_f32 = _batched_qr(Z, target_dtype=torch.float32)
                            Y = torch.bmm(G_work, qr_f32)
                            if c_hat_qr is not None and centroid_on_ql:
                                Y_d = Y - torch.bmm(c_hat_qr, torch.bmm(c_hat_qr.transpose(1, 2), Y))
                                Y = torch.where(torch.linalg.norm(Y_d, dim=1, keepdim=True) > 1e-9, Y_d, Y)
                            ql_out = _batched_qr(Y, target_dtype=dtype)
                            qr_out = qr_f32.to(dtype=dtype)
                        qr_map = {b_idx: i for i, b_idx in enumerate(qr_bucket_indices)}

                    aligned_proj_step = (self.step_count // max(1, self.update_gap)) * self.update_gap
                    for b_idx, g in enumerate(g_list):
                        idx = start + b_idx
                        st = g["state"]
                        if init_flags[b_idx] or upd_flags[b_idx]:
                            if b_idx in qr_map and ql_out is not None and qr_out is not None:
                                q_i = qr_map[b_idx]
                                QL_stack[b_idx].zero_()
                                QL_stack[b_idx, :, :r].copy_(ql_out[q_i])
                                QR_stack[b_idx].zero_()
                                QR_stack[b_idx, :, :r].copy_(qr_out[q_i])
                                g["_has_nonzero_grad"] = True
                            elif init_flags[b_idx]:
                                QL_stack[b_idx].zero_()
                                QL_stack[b_idx, :r, :r].copy_(torch.eye(r, device=device, dtype=dtype))
                                QR_stack[b_idx].zero_()
                                QR_stack[b_idx, :r, :r].copy_(torch.eye(r, device=device, dtype=dtype))
                                g["_has_nonzero_grad"] = False
                            else:
                                if g["Q_L"].data_ptr() != QL_stack[b_idx].data_ptr():
                                    QL_stack[b_idx].copy_(g["Q_L"])
                                    QR_stack[b_idx].copy_(g["Q_R"])
                                g["_has_nonzero_grad"] = False
                            g["Q_L"] = QL_stack[b_idx]
                            g["Q_R"] = QR_stack[b_idx]
                            g["projection"] = QL_stack[b_idx, :, :r]
                            g["projection_side"] = side
                            g["proj_step"] = (
                                aligned_proj_step if not self.adaptive_subspace_refresh else self.step_count
                            )
                            batch_mom[idx].zero_()
                            batch_var[idx].zero_()
                            st["momentum"] = batch_mom[idx]
                            st["variance"] = batch_var[idx]
                            st["subspace_step"] = 0
                            st["steer_step"] = 0
                            if init_flags[b_idx]:
                                st["step"] = 0
                        else:
                            if g["Q_L"].data_ptr() != QL_stack[b_idx].data_ptr():
                                QL_stack[b_idx].copy_(g["Q_L"])
                                QR_stack[b_idx].copy_(g["Q_R"])
                                g["Q_L"] = QL_stack[b_idx]
                                g["Q_R"] = QR_stack[b_idx]
                                g["projection"] = QL_stack[b_idx, :, :r]
                            if st["momentum"].data_ptr() != batch_mom[idx].data_ptr():
                                batch_mom[idx].copy_(st["momentum"])
                                batch_var[idx].copy_(st["variance"])
                                st["momentum"] = batch_mom[idx]
                                st["variance"] = batch_var[idx]
                else:
                    for b_idx, g in enumerate(g_list):
                        idx = start + b_idx
                        st = g["state"]
                        if g["Q_L"].data_ptr() != QL_stack[b_idx].data_ptr():
                            QL_stack[b_idx].copy_(g["Q_L"])
                            QR_stack[b_idx].copy_(g["Q_R"])
                            g["Q_L"] = QL_stack[b_idx]
                            g["Q_R"] = QR_stack[b_idx]
                            g["projection"] = QL_stack[b_idx, :, :r]
                        if st["momentum"].data_ptr() != batch_mom[idx].data_ptr():
                            batch_mom[idx].copy_(st["momentum"])
                            batch_var[idx].copy_(st["variance"])
                            st["momentum"] = batch_mom[idx]
                            st["variance"] = batch_var[idx]

                # Batched Centroid Steering with per-group refresh and dual orthonormal vector
                if is_upgraded:
                    group_steer_refresh = [
                        (
                            init_flags[b_idx]
                            or upd_flags[b_idx]
                            or (g.get("last_steer_step") is None)
                            or ((self.step_count - g.get("last_steer_step", 0)) >= self.steer_update_gap)
                        )
                        for b_idx, g in enumerate(g_list)
                    ]
                    needs_steer_refresh = any(group_steer_refresh)
                else:
                    g0 = g_list[0]
                    needs_steer_refresh = (
                        any_refresh
                        or (g0.get("last_steer_step") is None)
                        or ((self.step_count - g0.get("last_steer_step", 0)) >= self.steer_update_gap)
                    )
                    group_steer_refresh = [needs_steer_refresh] * K

                if needs_steer_refresh:
                    # Reset stale 1st/2nd moments on rotated (r+1)-th steering border and reset independent steer_step
                    for b_idx, g in enumerate(g_list):
                        if group_steer_refresh[b_idx]:
                            idx = start + b_idx
                            batch_mom[idx, : r + 1, r].zero_()
                            batch_mom[idx, r, : r + 1].zero_()
                            batch_var[idx, : r + 1, r].zero_()
                            batch_var[idx, r, : r + 1].zero_()
                            if is_upgraded:
                                g["state"]["steer_step"] = 0

                    c_list = [p[0] for p in steer_pairs] if self.steer_scale > 0 else []
                    can_steer = (
                        self.steer_scale > 0
                        and len(c_list) == K
                        and all(c_vec is not None and c_vec.numel() == in_dim for c_vec in c_list)
                    )
                    if can_steer:
                        C_f32 = torch.stack([c_vec.float() for c_vec in c_list], dim=0)
                        C_norm = C_f32.norm(dim=-1, keepdim=True)
                        C_unit = torch.where(C_norm > 1e-8, C_f32 / C_norm.clamp_min(1e-8), torch.zeros_like(C_f32))
                        C = C_unit.to(dtype=dtype).unsqueeze(-1)  # [K, in_dim, 1]
                        QL_r = QL_stack[:, :, :r]
                        QR_r = QR_stack[:, :, :r]
                        if centroid_on_ql:
                            # Input centroid sits on QL (m > n, e.g. e[0] transposed); dual v = G_stack^T c_orth sits on QR
                            c_proj1 = torch.bmm(QL_r, torch.bmm(QL_r.transpose(1, 2), C))
                            c_res1 = C - c_proj1
                            c_proj2 = torch.bmm(QL_r, torch.bmm(QL_r.transpose(1, 2), c_res1))
                            c_res = (c_res1 - c_proj2).squeeze(-1)
                            c_res_norm = c_res.float().norm(dim=-1, keepdim=True)
                            c_orth = torch.where(
                                c_res_norm > 1e-8,
                                (c_res.float() / c_res_norm.clamp_min(1e-8)).to(dtype=dtype),
                                torch.zeros_like(c_res),
                            )
                            if is_upgraded:
                                for b_i, g in enumerate(g_list):
                                    last_c = g.get("last_c_orth")
                                    if (
                                        last_c is not None
                                        and last_c.shape == c_orth[b_i].shape
                                        and last_c.device == c_orth.device
                                    ):
                                        if float(torch.dot(c_orth[b_i].float(), last_c.float()).item()) < 0.0:
                                            c_orth[b_i].neg_()
                                    g["last_c_orth"] = c_orth[b_i].detach().clone()

                            v = torch.bmm(G_stack.transpose(1, 2), c_orth.unsqueeze(-1))
                            v_proj1 = torch.bmm(QR_r, torch.bmm(QR_r.transpose(1, 2), v))
                            v_res1 = v - v_proj1
                            v_proj2 = torch.bmm(QR_r, torch.bmm(QR_r.transpose(1, 2), v_res1))
                            v_res = (v_res1 - v_proj2).squeeze(-1)
                            v_res_norm = v_res.float().norm(dim=-1, keepdim=True)
                            steer_mask = (c_res_norm.squeeze(-1) > 1e-8) & (v_res_norm.squeeze(-1) > 1e-8)
                            ql_vec = torch.where(steer_mask.unsqueeze(-1), c_orth, torch.zeros_like(c_orth))
                            qr_vec = torch.where(
                                steer_mask.unsqueeze(-1),
                                (v_res.float() / v_res_norm.clamp_min(1e-8)).to(dtype=dtype),
                                torch.zeros_like(v_res),
                            )
                        else:
                            # Input centroid sits on QR (m <= n, e[2]); dual u = G_stack v_orth sits on QL
                            v_proj1 = torch.bmm(QR_r, torch.bmm(QR_r.transpose(1, 2), C))
                            v_res1 = C - v_proj1
                            v_proj2 = torch.bmm(QR_r, torch.bmm(QR_r.transpose(1, 2), v_res1))
                            v_res = (v_res1 - v_proj2).squeeze(-1)
                            v_res_norm = v_res.float().norm(dim=-1, keepdim=True)
                            v_orth = torch.where(
                                v_res_norm > 1e-8,
                                (v_res.float() / v_res_norm.clamp_min(1e-8)).to(dtype=dtype),
                                torch.zeros_like(v_res),
                            )
                            if is_upgraded:
                                for b_i, g in enumerate(g_list):
                                    last_c = g.get("last_c_orth")
                                    if (
                                        last_c is not None
                                        and last_c.shape == v_orth[b_i].shape
                                        and last_c.device == v_orth.device
                                    ):
                                        if float(torch.dot(v_orth[b_i].float(), last_c.float()).item()) < 0.0:
                                            v_orth[b_i].neg_()
                                    g["last_c_orth"] = v_orth[b_i].detach().clone()

                            u = torch.bmm(G_stack, v_orth.unsqueeze(-1))
                            u_proj1 = torch.bmm(QL_r, torch.bmm(QL_r.transpose(1, 2), u))
                            u_res1 = u - u_proj1
                            u_proj2 = torch.bmm(QL_r, torch.bmm(QL_r.transpose(1, 2), u_res1))
                            u_res = (u_res1 - u_proj2).squeeze(-1)
                            u_res_norm = u_res.float().norm(dim=-1, keepdim=True)
                            steer_mask = (v_res_norm.squeeze(-1) > 1e-8) & (u_res_norm.squeeze(-1) > 1e-8)
                            ql_vec = torch.where(
                                steer_mask.unsqueeze(-1),
                                (u_res.float() / u_res_norm.clamp_min(1e-8)).to(dtype=dtype),
                                torch.zeros_like(u_res),
                            )
                            qr_vec = torch.where(steer_mask.unsqueeze(-1), v_orth, torch.zeros_like(v_orth))

                        for b_i, g in enumerate(g_list):
                            if group_steer_refresh[b_i]:
                                QL_stack[b_i, :, r].copy_(ql_vec[b_i])
                                QR_stack[b_i, :, r].copy_(qr_vec[b_i])
                                g["steer_applied"] = bool(g.get("_has_nonzero_grad", True)) and bool(
                                    steer_mask[b_i].item()
                                )
                                g["last_steer_step"] = self.step_count
                    else:
                        for b_i, g in enumerate(g_list):
                            if group_steer_refresh[b_i]:
                                QL_stack[b_i, :, r].zero_()
                                QR_stack[b_i, :, r].zero_()
                                g["steer_applied"] = False
                                g["last_steer_step"] = self.step_count

                # Batched isometric projection into R_batch (uncorrupted by steer_scale before AdamW)
                QL_act = QL_stack[:, :, : r + 1]
                QR_act = QR_stack[:, :, : r + 1]
                temp_proj = torch.bmm(G_stack, QR_act)
                S_bmm = torch.bmm(QL_act.transpose(1, 2), temp_proj)

                if self.adaptive_subspace_refresh:
                    s_energies = (S_bmm[:, :r, :r].float() ** 2).sum(dim=(-2, -1))
                    g_energies = (G_stack.float() ** 2).sum(dim=(-2, -1)).clamp_min(1e-12)
                    ratios = s_energies / g_energies
                    for b_idx, g in enumerate(g_list):
                        g["last_energy_ratio"] = ratios[b_idx]

                R_batch[start:end, : r + 1, : r + 1].copy_(
                    torch.triu(S_bmm) if self.core_mask_mode == "triu" else S_bmm
                )

                for b_idx, g in enumerate(g_list):
                    idx = start + b_idx
                    sub_step = g["state"].get("subspace_step", 0) + 1
                    g["state"]["subspace_step"] = sub_step
                    if is_upgraded:
                        str_step = g["state"].get("steer_step", 0) + 1
                    else:
                        str_step = sub_step
                    g["state"]["steer_step"] = str_step
                    g["state"]["step"] += 1
                    step_list[idx] = float(sub_step)
                    steer_step_list[idx] = float(str_step)

                bucket_cache.append(
                    (
                        m,
                        n,
                        r,
                        start,
                        end,
                        g_list,
                        QL_act,
                        QR_act,
                        QL_stack,
                        QR_stack,
                        G_stack,
                        S_bmm,
                        steer_pairs,
                        centroid_on_ql,
                    )
                )

            first_sub = step_list[0]
            if all(s == first_sub for s in step_list):
                step_vals.fill_(first_sub)
            else:
                step_vals.copy_(torch.tensor(step_list, device=device, dtype=torch.float32).view(N, 1, 1))

            first_str = steer_step_list[0]
            if all(s == first_str for s in steer_step_list):
                steer_step_vals.fill_(first_str)
            else:
                steer_step_vals.copy_(torch.tensor(steer_step_list, device=device, dtype=torch.float32).view(N, 1, 1))

            # 3. Unified Fused Triton Core AdamW Step with PyTorch Vectorized Fallback
            from lucid_machines.kernels.fast_triangular import fast_triangular_adamw

            if all(b[2] == self.rank for b in bucket_cache):
                fast_triangular_adamw(
                    R_batch,
                    batch_mom,
                    batch_var,
                    batch_delta_R,
                    step_vals,
                    beta1=expert_beta1,
                    beta2=expert_beta2,
                    eps=1e-8,
                    mask_mode=self.core_mask_mode,
                    steer_step_vals=steer_step_vals if is_upgraded else None,
                    rms_reg=0.35 if is_upgraded else 0.0,
                )
            else:
                for _, _, r_b, b_start, b_end, *_ in bucket_cache:
                    dr_b = r_b + 1
                    fast_triangular_adamw(
                        R_batch[b_start:b_end, :dr_b, :dr_b],
                        batch_mom[b_start:b_end, :dr_b, :dr_b],
                        batch_var[b_start:b_end, :dr_b, :dr_b],
                        batch_delta_R[b_start:b_end, :dr_b, :dr_b],
                        step_vals[b_start:b_end],
                        beta1=expert_beta1,
                        beta2=expert_beta2,
                        eps=1e-8,
                        mask_mode=self.core_mask_mode,
                        steer_step_vals=steer_step_vals[b_start:b_end] if is_upgraded else None,
                        rms_reg=0.35 if is_upgraded else 0.0,
                    )

            # 4. Batched BMM Reconstruction & Fused Multi-Tensor Weight Update
            beta_wd = 1.0 - expert_lr * expert_wd if expert_wd != 0 else 1.0
            alpha_upd = -expert_lr
            for (
                m,
                n,
                r,
                start,
                end,
                g_list,
                QL_act,
                QR_act,
                QL_stack,
                QR_stack,
                G_stack,
                S_bmm,
                steer_pairs,
                centroid_on_ql,
            ) in bucket_cache:
                delta_stack = batch_delta_R[start:end, : r + 1, : r + 1]
                live_ortho_updates: dict[int, torch.Tensor] = {}
                if self.steer_scale > 0:
                    steer_rows = [b_i for b_i, g in enumerate(g_list) if g.get("steer_applied", False)]
                    if steer_rows:
                        if not is_upgraded:
                            s_idx = torch.tensor(steer_rows, dtype=torch.long, device=delta_stack.device)
                            scale_mult = 1.0 + self.steer_scale
                            delta_stack[s_idx, : r + 1, r] = delta_stack[s_idx, : r + 1, r] * scale_mult
                            if self.core_mask_mode == "full":
                                delta_stack[s_idx, r, :r] = delta_stack[s_idx, r, :r] * scale_mult
                        else:
                            # Upgraded multi-directional contrastive & Fisher-alignment-weighted steering
                            for b_i in steer_rows:
                                g = g_list[b_i]
                                mod = g.get("module")
                                e_idx = g.get("expert_idx")
                                util_mult = 1.0
                                if (
                                    mod is not None
                                    and hasattr(mod, "expert_load_ratio")
                                    and e_idx is not None
                                    and e_idx < mod.expert_load_ratio.size(0)
                                ):
                                    load_r = float(mod.expert_load_ratio[e_idx].item())
                                    util_mult = min(1.5, max(0.5, 1.0 + 0.5 * (1.0 - load_r)))

                                g_tot_norm = float(G_stack[b_i].float().norm().item())
                                border_s = S_bmm[b_i, : r + 1, r].float().norm().item()
                                if self.core_mask_mode == "full":
                                    border_s = math.hypot(border_s, S_bmm[b_i, r, :r].float().norm().item())
                                expected_slice = g_tot_norm / max(1.0, math.sqrt(float(r + 1)))
                                align_gain = min(1.5, max(0.15, border_s / max(1e-12, expected_slice)))
                                base_steer = self._effective_steer_scale()
                                eff_steer = base_steer * util_mult * align_gain
                                scale_mult = 1.0 + eff_steer

                                if getattr(self, "surprise_orth_blend", False):
                                    par_ratio = float(getattr(self, "_parallel_ratio", 1.0))
                                    if par_ratio != 1.0:
                                        delta_stack[b_i, :r, :r] = delta_stack[b_i, :r, :r] * par_ratio

                                delta_stack[b_i, : r + 1, r] = delta_stack[b_i, : r + 1, r] * scale_mult
                                if self.core_mask_mode == "full":
                                    delta_stack[b_i, r, :r] = delta_stack[b_i, r, :r] * scale_mult

                                c_sub = steer_pairs[b_i][1]
                                if c_sub is not None and c_sub.ndim == 2 and c_sub.size(1) >= 1 and g_tot_norm > 1e-12:
                                    Q_in = QL_act[b_i] if centroid_on_ql else QR_act[b_i]  # [in_dim, r+1]
                                    W_c = torch.mm(Q_in.transpose(0, 1), c_sub)  # [r+1, k_c]
                                    sub_boost = 0.5 * eff_steer
                                    if centroid_on_ql:
                                        proj_d = torch.mm(W_c, torch.mm(W_c.transpose(0, 1), delta_stack[b_i]))
                                    else:
                                        proj_d = torch.mm(torch.mm(delta_stack[b_i], W_c), W_c.transpose(0, 1))
                                    if self.core_mask_mode == "triu":
                                        proj_d = torch.triu(proj_d)
                                    delta_stack[b_i].add_(proj_d, alpha=sub_boost)

                                    # Live out-of-core activation subspace drift correction between update_gap refreshes
                                    C_perp = c_sub.float() - torch.mm(Q_in.float(), W_c.float())
                                    if float(C_perp.norm().item()) > 1e-5:
                                        G_b_f32 = G_stack[b_i].float()
                                        if centroid_on_ql:
                                            G_perp = torch.mm(C_perp.transpose(0, 1), G_b_f32)  # [k_c, d_large]
                                            dW_perp = torch.mm(G_perp.transpose(0, 1), C_perp.transpose(0, 1))  # [m, n]
                                        else:
                                            G_perp = torch.mm(G_b_f32, C_perp)  # [d_small, k_c]
                                            dW_perp = torch.mm(G_perp, C_perp.transpose(0, 1))  # [m, n]
                                        g_perp_norm = float(G_perp.norm().item())
                                        dw_perp_norm = float(dW_perp.norm().item())
                                        if g_perp_norm > 1e-10 and dw_perp_norm > 1e-10:
                                            rho_perp = min(1.0, g_perp_norm / max(1e-12, g_tot_norm))
                                            live_ortho_updates[b_i] = (
                                                dW_perp.to(dtype=dtype),
                                                dw_perp_norm,
                                                base_steer * util_mult * rho_perp,
                                            )

                if m <= n:
                    temp_recon = torch.bmm(QL_act, delta_stack)
                    delta_W = torch.bmm(temp_recon, QR_act.transpose(1, 2))
                else:
                    temp_recon = torch.bmm(QR_act, delta_stack.transpose(1, 2))
                    delta_W = torch.bmm(temp_recon, QL_act.transpose(1, 2))

                if live_ortho_updates:
                    k_scale = math.sqrt(max(1.0, float(n_steer_dirs)) / max(1.0, float(r + 1)))
                    for b_i, (dw_p, dw_p_norm, gain_p) in live_ortho_updates.items():
                        core_norm = float(delta_W[b_i].float().norm().item())
                        if core_norm > 1e-10:
                            alpha_p = gain_p * k_scale * (core_norm / max(1e-12, dw_p_norm))
                            delta_W[b_i].add_(dw_p, alpha=alpha_p)

                params_b = [g["param"].data for g in g_list]
                if expert_wd != 0:
                    torch._foreach_mul_(params_b, beta_wd)
                torch._foreach_add_(params_b, list(delta_W.unbind(0)), alpha=alpha_upd)

                if N < len(self.layer_groups):
                    # Subset / Layer-Streaming mode: isolate per-group state tensors before CPU offload
                    for b_idx, g in enumerate(g_list):
                        idx = start + b_idx
                        g["Q_L"] = QL_stack[b_idx].clone()
                        g["Q_R"] = QR_stack[b_idx].clone()
                        g["projection"] = g["Q_L"][:, :r]
                        g["state"]["momentum"] = batch_mom[idx].clone()
                        g["state"]["variance"] = batch_var[idx].clone()

            if is_global_step_end:
                self.step_count += 1
            return

        # Ensure all active groups have initialized projection bases
        for group in active_groups:
            p = group["param"]
            grad = p.grad.data
            m, n = grad.shape
            rank = min(self.rank, m, n)
            state = group["state"]

            if group.get("proj_basis") is None:
                target_dim = m if m <= n else n
                group["projection_side"] = "left" if m <= n else "right"
                basis = torch.zeros(target_dim, rank + 1, device=grad.device, dtype=grad.dtype)
                init_p = torch.empty(target_dim, rank, device=grad.device, dtype=torch.float32)
                torch.nn.init.orthogonal_(init_p)
                basis[:, :rank] = init_p.to(dtype=grad.dtype)
                group["projection"] = basis[:, :rank]
                group["proj_basis"] = basis
                state["momentum"] = None
                state["variance"] = None
                state["step"] = 0
                group["last_c_orth"] = None
                group["proj_step"] = self.step_count

        # Group active groups into shape buckets to execute Batched Tensor Core GEMMs (BMM)
        buckets = {}
        for group in active_groups:
            p = group["param"]
            key = (p.shape, p.device, p.dtype)
            if key not in buckets:
                buckets[key] = []
            buckets[key].append(group)

        for (shape, device, dtype), bucket_groups in buckets.items():
            B = len(bucket_groups)
            m, n = shape
            rank = min(self.rank, m, n)
            side = bucket_groups[0].get("projection_side", "left")

            # Periodic subspace update check
            upd_groups = [g for g in bucket_groups if (self.step_count - g["proj_step"]) >= self.update_gap]
            if upd_groups:
                if len(upd_groups) > 1:
                    stacked_grads = torch.stack([g["param"].grad.data for g in upd_groups], dim=0)
                    new_projs, new_side, diag_history = batched_fast_subspace_projection(
                        stacked_grads, rank, niter=2, return_diagnostics=True
                    )
                    for d in diag_history:
                        self._record_qr_diagnostics(d)
                    for i, g in enumerate(upd_groups):
                        new_proj = new_projs[i]
                        new_proj_fp32 = new_proj.float()
                        old_proj = g["projection"].to(device=device, dtype=torch.float32)
                        old_side = g.get("projection_side", "left")
                        st = g["state"]
                        if (
                            st["momentum"] is not None
                            and st["variance"] is not None
                            and old_side == new_side
                            and old_proj.shape == new_proj_fp32.shape
                        ):
                            T_mat = old_proj.T @ new_proj_fp32
                            T_sq = T_mat.pow(2)
                            mom_fp32 = st["momentum"].to(device=device, dtype=torch.float32)
                            var_fp32 = st["variance"].to(device=device, dtype=torch.float32)
                            if new_side == "left" and mom_fp32.size(0) >= rank:
                                mom_r = T_mat.T @ mom_fp32[:rank, :]
                                row_energy = T_sq.sum(dim=0, keepdim=True).T.clamp(0.0, 1.0)
                                var_mean = var_fp32[:rank, :].mean(dim=0, keepdim=True)
                                var_r = (T_sq.T @ var_fp32[:rank, :]) + (1.0 - row_energy) * var_mean
                                mom_fp32 = torch.cat([mom_r, mom_fp32[rank:, :]], dim=0)
                                var_fp32 = torch.cat([var_r, var_fp32[rank:, :]], dim=0)
                            elif new_side == "right" and mom_fp32.size(1) >= rank:
                                mom_r = mom_fp32[:, :rank] @ T_mat
                                col_energy = T_sq.sum(dim=0, keepdim=True).clamp(0.0, 1.0)
                                var_mean = var_fp32[:, :rank].mean(dim=1, keepdim=True)
                                var_r = (var_fp32[:, :rank] @ T_sq) + var_mean * (1.0 - col_energy)
                                mom_fp32 = torch.cat([mom_r, mom_fp32[:, rank:]], dim=1)
                                var_fp32 = torch.cat([var_r, var_fp32[:, rank:]], dim=1)
                            st["momentum"] = mom_fp32.to(dtype=dtype)
                            st["variance"] = var_fp32.to(dtype=dtype)
                        else:
                            st["momentum"] = None
                            st["variance"] = None
                            st["step"] = 0
                        g["projection_side"] = new_side
                        target_dim = m if new_side == "left" else n
                        basis = torch.zeros(target_dim, rank + 1, device=device, dtype=dtype)
                        basis[:, :rank] = new_proj.to(device=device, dtype=dtype)
                        g["projection"] = basis[:, :rank]
                        g["proj_basis"] = basis
                        g["proj_step"] = self.step_count
                else:
                    for g in upd_groups:
                        new_proj, new_side = fast_subspace_projection(g["param"].grad.data, rank, niter=2)
                        new_proj_fp32 = new_proj.float()
                        old_proj = g["projection"].to(device=device, dtype=torch.float32)
                        old_side = g.get("projection_side", "left")
                        st = g["state"]
                        if (
                            st["momentum"] is not None
                            and st["variance"] is not None
                            and old_side == new_side
                            and old_proj.shape == new_proj_fp32.shape
                        ):
                            T_mat = old_proj.T @ new_proj_fp32
                            T_sq = T_mat.pow(2)
                            mom_fp32 = st["momentum"].to(device=device, dtype=torch.float32)
                            var_fp32 = st["variance"].to(device=device, dtype=torch.float32)
                            if new_side == "left" and mom_fp32.size(0) >= rank:
                                mom_r = T_mat.T @ mom_fp32[:rank, :]
                                row_energy = T_sq.sum(dim=0, keepdim=True).T.clamp(0.0, 1.0)
                                var_mean = var_fp32[:rank, :].mean(dim=0, keepdim=True)
                                var_r = (T_sq.T @ var_fp32[:rank, :]) + (1.0 - row_energy) * var_mean
                                mom_fp32 = torch.cat([mom_r, mom_fp32[rank:, :]], dim=0)
                                var_fp32 = torch.cat([var_r, var_fp32[rank:, :]], dim=0)
                            elif new_side == "right" and mom_fp32.size(1) >= rank:
                                mom_r = mom_fp32[:, :rank] @ T_mat
                                col_energy = T_sq.sum(dim=0, keepdim=True).clamp(0.0, 1.0)
                                var_mean = var_fp32[:, :rank].mean(dim=1, keepdim=True)
                                var_r = (var_fp32[:, :rank] @ T_sq) + var_mean * (1.0 - col_energy)
                                mom_fp32 = torch.cat([mom_r, mom_fp32[:, rank:]], dim=1)
                                var_fp32 = torch.cat([var_r, var_fp32[:, rank:]], dim=1)
                            st["momentum"] = mom_fp32.to(dtype=dtype)
                            st["variance"] = var_fp32.to(dtype=dtype)
                        else:
                            st["momentum"] = None
                            st["variance"] = None
                            st["step"] = 0
                        g["projection_side"] = new_side
                        target_dim = m if new_side == "left" else n
                        basis = torch.zeros(target_dim, rank + 1, device=device, dtype=dtype)
                        basis[:, :rank] = new_proj.to(device=device, dtype=dtype)
                        g["projection"] = basis[:, :rank]
                        g["proj_basis"] = basis
                        g["proj_step"] = self.step_count

            # Centroid steering setup for each group in bucket
            for g in bucket_groups:
                proj = g["projection"].to(device=device, dtype=dtype)
                module = g["module"]
                expert_idx = g["expert_idx"]
                centroids = module.last_centroids if module is not None else None
                steer_applied = False

                if (
                    centroids is not None
                    and expert_idx is not None
                    and expert_idx < centroids.size(0)
                    and self.steer_scale > 0
                ):
                    c = centroids[expert_idx]
                    target_dim = m if side == "left" else n
                    if c.size(0) != target_dim:
                        if (
                            getattr(self, "steer_mode", "upgraded") == "upgraded"
                            and getattr(module, "last_hidden_centroids", None) is not None
                            and expert_idx < module.last_hidden_centroids.size(0)
                            and module.last_hidden_centroids.size(1) == target_dim
                            and float(module.last_hidden_centroids[expert_idx].float().norm().item()) > 1e-8
                        ):
                            c_projected = module.last_hidden_centroids[expert_idx].to(
                                device=proj.device, dtype=proj.dtype
                            )
                        else:
                            expert = module.experts[expert_idx]
                            with torch.no_grad():
                                c_in = c.unsqueeze(0).to(device=proj.device, dtype=proj.dtype)
                                if hasattr(expert, "hidden_activation"):
                                    g_w = getattr(getattr(expert, "gate_proj", None), "weight", None)
                                    h = expert.hidden_activation(
                                        c_in.to(dtype=g_w.dtype if isinstance(g_w, torch.Tensor) else proj.dtype)
                                    )
                                else:
                                    h = expert[0](
                                        c_in.to(
                                            dtype=expert[0].weight.dtype if hasattr(expert[0], "weight") else proj.dtype
                                        )
                                    )
                                    if len(expert) > 2:
                                        h = expert[1](h)
                                c_projected = h.squeeze(0).to(device=proj.device, dtype=proj.dtype)
                    else:
                        c_projected = c.to(device=proj.device, dtype=proj.dtype)

                    c_norm = c_projected.norm()
                    if c_norm > 1e-8:
                        c_hat = (c_projected / c_norm).to(device=proj.device, dtype=proj.dtype)
                        c_proj = proj @ (proj.T @ c_hat)
                        c_res = c_hat - c_proj
                        c_res_norm = c_res.norm()
                        if c_res_norm > 1e-8:
                            c_orth = (c_res / c_res_norm).to(device=proj.device, dtype=proj.dtype)
                            last_c = g.get("last_c_orth")
                            if last_c is not None and last_c.shape == c_orth.shape and last_c.device == c_orth.device:
                                if torch.dot(c_orth.view(-1), last_c.view(-1)) < 0:
                                    c_orth = -c_orth
                            g["last_c_orth"] = c_orth.detach()
                            if hasattr(module, "expert_load_ratio") and expert_idx < module.expert_load_ratio.size(0):
                                load_r = module.expert_load_ratio[expert_idx].to(device=proj.device, dtype=proj.dtype)
                                util_mult = torch.clamp(1.0 + (1.0 - load_r), min=0.3, max=2.0)
                            else:
                                util_mult = torch.tensor(1.0, device=proj.device, dtype=proj.dtype)
                            residual_mult = torch.clamp(c_res_norm, min=0.0, max=1.0)
                            effective_steer = (self.steer_scale * util_mult * residual_mult).to(dtype=proj.dtype)
                            basis = g["proj_basis"]
                            basis[:, rank].copy_(c_orth)
                            g["proj_unit"] = basis
                            proj_recon = basis.clone()
                            proj_recon[:, rank].mul_(effective_steer)
                            g["proj_recon"] = proj_recon
                            steer_applied = True

                if not steer_applied:
                    basis = g["proj_basis"]
                    basis[:, rank].zero_()
                    g["proj_unit"] = basis
                    g["proj_recon"] = basis
                    g["last_c_orth"] = None

            if B > 1:
                # Batched Tensor Core GEMMs (BMM) across all expert matrices simultaneously
                batch_grads = torch.stack([g["param"].grad.data for g in bucket_groups], dim=0)
                batch_units = torch.stack([g["proj_unit"] for g in bucket_groups], dim=0)
                batch_recons = torch.stack([g["proj_recon"] for g in bucket_groups], dim=0)

                if side == "left":
                    batch_g_lr = torch.bmm(batch_units.transpose(1, 2), batch_grads)
                else:
                    batch_g_lr = torch.bmm(batch_grads, batch_units)

                for idx, g in enumerate(bucket_groups):
                    st = g["state"]
                    st["step"] += 1
                    g_lr_item = batch_g_lr[idx]
                    if st["momentum"] is None:
                        st["momentum"] = g_lr_item.clone()
                        st["variance"] = g_lr_item.pow(2).clone()
                    else:
                        if st["momentum"].device != g_lr_item.device:
                            st["momentum"] = st["momentum"].to(g_lr_item.device)
                            st["variance"] = st["variance"].to(g_lr_item.device)
                        st["momentum"].mul_(expert_beta1).add_(g_lr_item, alpha=1.0 - expert_beta1)
                        st["variance"].mul_(expert_beta2).addcmul_(g_lr_item, g_lr_item, value=1.0 - expert_beta2)

                batch_mom = torch.stack([g["state"]["momentum"] for g in bucket_groups], dim=0)
                batch_var = torch.stack([g["state"]["variance"] for g in bucket_groups], dim=0)
                step_vals = torch.tensor(
                    [g["state"]["step"] for g in bucket_groups], device=device, dtype=torch.float32
                ).view(B, 1, 1)
                bias_c1 = (1.0 - (expert_beta1**step_vals)).to(dtype=dtype)
                bias_c2 = (1.0 - (expert_beta2**step_vals)).clamp_min(1e-7).to(dtype=dtype)
                batch_m_hat = batch_mom / bias_c1
                batch_v_hat = batch_var / bias_c2
                batch_delta_lr = (batch_m_hat / (batch_v_hat.sqrt() + 1e-8)).to(dtype=batch_recons.dtype)

                if side == "left":
                    batch_dfull = torch.bmm(batch_recons, batch_delta_lr)
                else:
                    batch_dfull = torch.bmm(batch_delta_lr, batch_recons.transpose(1, 2))

                for idx, g in enumerate(bucket_groups):
                    p = g["param"]
                    dfull = batch_dfull[idx].to(dtype=p.dtype)
                    if expert_wd != 0:
                        p.data.mul_(1.0 - expert_lr * expert_wd)
                    p.data.sub_(dfull.reshape(p.shape), alpha=expert_lr)
            else:
                g = bucket_groups[0]
                p = g["param"]
                grad = p.grad.data
                st = g["state"]
                proj_unit = g["proj_unit"]
                proj_recon = g["proj_recon"]

                if side == "left":
                    g_lr = proj_unit.T @ grad
                else:
                    g_lr = grad @ proj_unit

                st["step"] += 1
                if st["momentum"] is None:
                    st["momentum"] = g_lr.clone()
                    st["variance"] = g_lr.pow(2).clone()
                else:
                    if st["momentum"].device != g_lr.device:
                        st["momentum"] = st["momentum"].to(g_lr.device)
                        st["variance"] = st["variance"].to(g_lr.device)
                    st["momentum"].mul_(expert_beta1).add_(g_lr, alpha=1.0 - expert_beta1)
                    st["variance"].mul_(expert_beta2).addcmul_(g_lr, g_lr, value=1.0 - expert_beta2)

                step = st["step"]
                m_hat = st["momentum"] / (1.0 - expert_beta1**step)
                v_hat = st["variance"] / (1.0 - expert_beta2**step)
                delta_lr = (m_hat / (v_hat.sqrt() + 1e-8)).to(dtype=proj_recon.dtype)

                if side == "left":
                    delta_full = proj_recon @ delta_lr
                else:
                    delta_full = delta_lr @ proj_recon.T

                delta_full = delta_full.to(dtype=p.dtype)
                if expert_wd != 0:
                    p.data.mul_(1.0 - expert_lr * expert_wd)
                p.data.sub_(delta_full.reshape(p.shape), alpha=expert_lr)

        if is_global_step_end:
            self.step_count += 1

    @torch.no_grad()
    def _step_triangular_direct_sum_v3(self, active_groups: list[dict[str, Any]], is_global_step_end: bool = False):
        """CentroidSteer v3: Exact Orthogonal Direct-Sum G = G_parallel (+) G_perp with Grassmann Parallel Transport."""
        N = len(active_groups)
        device = active_groups[0]["param"].device
        dtype = active_groups[0]["param"].dtype
        expert_lr = self.expert_lr
        expert_beta1, expert_beta2 = self.expert_betas
        expert_wd = self.expert_wd
        n_steer_dirs = int(getattr(self, "num_steer_dirs", 4))

        use_core = bool(getattr(self, "use_core", True))
        if use_core:
            if not hasattr(self, "_triangular_buffers"):
                self._triangular_buffers = {}
            buf_key = ("v3", device, dtype)
            buf = self._triangular_buffers.get(buf_key)
            if buf is None or buf["batch_mom"].size(0) < N:
                alloc_n = max(N, len(self.layer_groups))
                buf = {
                    "batch_mom": torch.zeros(alloc_n, self.rank, self.rank, device=device, dtype=torch.float32),
                    "batch_var": torch.zeros(alloc_n, self.rank, self.rank, device=device, dtype=torch.float32),
                    "R_batch": torch.zeros(alloc_n, self.rank, self.rank, device=device, dtype=dtype),
                    "batch_delta_R": torch.zeros(alloc_n, self.rank, self.rank, device=device, dtype=dtype),
                    "step_vals": torch.zeros(alloc_n, 1, 1, device=device, dtype=torch.float32),
                }
                self._triangular_buffers[buf_key] = buf
            batch_mom = buf["batch_mom"][:N]
            batch_var = buf["batch_var"][:N]
            R_batch = buf["R_batch"][:N]
            batch_delta_R = buf["batch_delta_R"][:N]
            step_vals = buf["step_vals"][:N]
            R_batch.zero_()
            batch_delta_R.zero_()
        else:
            batch_mom = batch_var = R_batch = batch_delta_R = step_vals = None

        if not hasattr(self, "_bucket_buffers"):
            self._bucket_buffers = {}

        raw_buckets: dict[tuple[int, int, int, str], list[dict[str, Any]]] = {}
        for g in active_groups:
            m, n = g["param"].shape
            r = min(self.rank, min(m, n))
            s_role = g.get("steer_role", "input")
            key = (m, n, r, s_role)
            if key not in raw_buckets:
                raw_buckets[key] = []
            raw_buckets[key].append(g)

        if device.type == "cuda":
            vram_cache = getattr(self, "_cuda_bucket_elem_limit", None)
            if vram_cache is None:
                vram_cache = {}
                self._cuda_bucket_elem_limit = vram_cache
            dev_idx = device.index or 0
            MAX_BUCKET_ELEMS = vram_cache.get(dev_idx)
            if MAX_BUCKET_ELEMS is None:
                total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
                if total_gb >= 70.0:
                    MAX_BUCKET_ELEMS = 64_000_000
                elif total_gb >= 35.0:
                    MAX_BUCKET_ELEMS = 32_000_000
                else:
                    MAX_BUCKET_ELEMS = 16_000_000
                vram_cache[dev_idx] = MAX_BUCKET_ELEMS
        else:
            MAX_BUCKET_ELEMS = 32_000_000
        shape_buckets = []
        cursor = 0
        for key, full_g_list in raw_buckets.items():
            m_k, n_k, _, _ = key
            chunk_k = max(1, MAX_BUCKET_ELEMS // max(1, m_k * n_k))
            for chunk_idx, offset in enumerate(range(0, len(full_g_list), chunk_k)):
                g_chunk = full_g_list[offset : offset + chunk_k]
                K = len(g_chunk)
                shape_buckets.append((key, chunk_idx, cursor, cursor + K, g_chunk))
                cursor += K

        def _batched_qr(Y_mat: torch.Tensor, target_dtype: torch.dtype = dtype) -> torch.Tensor:
            Q, diag = batched_qr(
                Y_mat,
                cond_threshold=1e4,
                eps_shift=1e-7,
                orth_tol=1e-4,
                return_diagnostics=True,
                out_dtype=target_dtype,
            )
            self._record_qr_diagnostics(diag)
            return Q

        from lucid_machines.kernels.fast_aksa_slab import fast_aksa_slab_adamw
        from lucid_machines.kernels.fast_triangular import fast_triangular_adamw

        if not hasattr(self, "_aksa_slabs"):
            self._aksa_slabs = {}

        beta_wd = 1.0 - expert_lr * expert_wd if expert_wd != 0 else 1.0
        alpha_upd = -expert_lr
        eff_steer = float(self._effective_steer_scale())
        step_list = [0.0] * N
        mod_sub_cache: dict[tuple[int, str, int], tuple[torch.Tensor, list[bool]] | None] = {}

        for (m, n, r, steer_role), chunk_idx, start, end, g_list in shape_buckets:
            K = end - start
            d_out, d_in = m, n
            d_small = min(m, n)
            d_large = max(m, n)
            side = "left" if m <= n else "right"
            centroid_on_ql = m > n
            k_c = min(n_steer_dirs, d_in)

            if use_core:
                bkey = ("v3", chunk_idx, m, n, r, steer_role, device, dtype)
                bbuf = self._bucket_buffers.get(bkey)
                if bbuf is None or bbuf["QL_stack"].size(0) < K:
                    bbuf = {
                        "QL_stack": torch.zeros(K, d_small, self.rank + 1, device=device, dtype=dtype),
                        "QR_stack": torch.zeros(K, d_large, self.rank + 1, device=device, dtype=dtype),
                    }
                    self._bucket_buffers[bkey] = bbuf
                QL_stack = bbuf["QL_stack"][:K]
                QR_stack = bbuf["QR_stack"][:K]
            else:
                QL_stack = QR_stack = None

            G_raw = torch.stack([g["param"].grad.data for g in g_list], dim=0)  # [K, d_out, d_in]
            use_bf16_tc = bool(dtype == torch.bfloat16 and device.type == "cuda")
            G_f32 = None if use_bf16_tc else G_raw.float()

            # Persistent zero-copy contiguous slabs for uniform-width [K, d_out, k_c] & [K, d_in, k_c] Aksa state
            slab_key = ("slab", chunk_idx, m, n, k_c, steer_role, device)
            slab = self._aksa_slabs.get(slab_key)
            if slab is None or slab["M_c"].size(0) < K:
                slab = {
                    "C_e": torch.zeros(K, d_in, k_c, device=device, dtype=torch.float32),
                    "M_c": torch.zeros(K, d_out, k_c, device=device, dtype=torch.float32),
                    "V_c": torch.zeros(K, d_out, k_c, device=device, dtype=torch.float32),
                }
                self._aksa_slabs[slab_key] = slab

            # 1. Subspace C_e Refresh & Batched Grassmann/Stiefel Parallel Transport (C_old -> C_new)
            active_s_idx: list[int] = []
            ref_indices: list[int] = []
            if self.steer_scale > 0:
                for b_i, g in enumerate(g_list):
                    mod = g.get("module")
                    e_idx = g.get("expert_idx")
                    if mod is None or e_idx is None:
                        g["steer_applied"] = False
                        continue
                    eff_steer_gap = (
                        self.update_gap if self.steer_mode == "random_same_mem" else self.steer_update_gap
                    )
                    needs_c_ref = (
                        g.get("C_e") is None
                        or g.get("last_steer_step") is None
                        or (self.step_count - g.get("last_steer_step", 0)) >= eff_steer_gap
                    )
                    if needs_c_ref:
                        ref_indices.append(b_i)
                    else:
                        g["steer_applied"] = g.get("C_e") is not None
                        if g["steer_applied"]:
                            active_s_idx.append(b_i)

                if ref_indices:
                    c_cand_map: dict[int, torch.Tensor] = {}
                    if self.steer_mode == "upgraded":
                        eye_pad_full: torch.Tensor | None = None
                        for b_i in ref_indices:
                            mod = g_list[b_i]["module"]
                            e_idx = g_list[b_i]["expert_idx"]
                            mkey = (id(mod), steer_role, k_c)
                            if mkey not in mod_sub_cache:
                                mod_sub_cache[mkey] = (
                                    mod.get_batch_steering_subspaces(
                                        steer_role=steer_role,
                                        num_dirs=k_c,
                                        device=device,
                                        dtype=torch.float32,
                                    )
                                    if hasattr(mod, "get_batch_steering_subspaces")
                                    else None
                                )
                            batch_sub = mod_sub_cache[mkey]
                            sub_mat: torch.Tensor | None = None
                            if batch_sub is not None:
                                sub_all, valid_flags = batch_sub
                                if 0 <= e_idx < len(valid_flags) and valid_flags[e_idx]:
                                    sub_mat = sub_all[e_idx]
                            elif hasattr(mod, "get_expert_steering_directions"):
                                _, sub_cand = mod.get_expert_steering_directions(
                                    e_idx,
                                    steer_role=steer_role,
                                    num_dirs=k_c,
                                    steer_mode="upgraded",
                                    device=device,
                                    dtype=torch.float32,
                                )
                                if sub_cand is not None and sub_cand.ndim == 2 and float(sub_cand.norm().item()) > 1e-8:
                                    sub_mat = sub_cand
                            if sub_mat is not None and sub_mat.ndim == 2:
                                if sub_mat.size(1) >= k_c:
                                    c_cand = sub_mat[:, :k_c].float()
                                else:
                                    k_eff = sub_mat.size(1)
                                    if eye_pad_full is None:
                                        eye_pad_full = torch.eye(d_in, k_c, device=device, dtype=torch.float32)
                                    c_cand = torch.cat([sub_mat.float(), eye_pad_full[:, : k_c - k_eff]], dim=1)
                                c_cand_map[b_i] = c_cand

                        if c_cand_map:
                            cand_keys = list(c_cand_map.keys())
                            C_cand = torch.stack([c_cand_map[b_i] for b_i in cand_keys], dim=0)
                            eye_kc = torch.eye(k_c, device=device, dtype=torch.float32).unsqueeze(0)
                            gram_errs = (torch.bmm(C_cand.transpose(1, 2), C_cand) - eye_kc).norm(dim=(1, 2))
                            need_qr = (gram_errs > 1e-5).nonzero(as_tuple=True)[0].tolist()
                            if need_qr:
                                C_qr = _batched_qr(C_cand[need_qr], target_dtype=torch.float32)
                                for pos, idx_q in enumerate(need_qr):
                                    C_cand[idx_q] = C_qr[pos]
                            for pos, b_i in enumerate(cand_keys):
                                c_cand_map[b_i] = C_cand[pos]
                    else:
                        # Memory-matched random subspace control ("random_same_mem")
                        r_raw = torch.randn(len(ref_indices), d_in, k_c, device=device, dtype=torch.float32)
                        q_rand, r_rand = torch.linalg.qr(r_raw, mode="reduced")
                        r_diag = torch.where(r_rand.diagonal(dim1=-2, dim2=-1) < 0.0, -1.0, 1.0).unsqueeze(1)
                        c_rand_all = q_rand * r_diag
                        for pos, b_i in enumerate(ref_indices):
                            c_cand_map[b_i] = c_rand_all[pos]

                    transport_idx: list[int] = []
                    for b_i in ref_indices:
                        g = g_list[b_i]
                        st = g["state"]
                        c_new = c_cand_map.get(b_i)
                        if c_new is not None:
                            c_old = g.get("C_e")
                            if (
                                c_old is not None
                                and c_old.shape == c_new.shape
                                and st.get("M_c") is not None
                                and st.get("V_c") is not None
                            ):
                                transport_idx.append(b_i)
                            else:
                                if c_old is not None and c_old.shape == c_new.shape:
                                    c_old_f = c_old.to(device=device, dtype=torch.float32)
                                    dots = (c_old_f * c_new).sum(dim=0, keepdim=True)
                                    c_new = c_new * torch.where(dots < 0.0, -1.0, 1.0)
                                slab["M_c"][b_i].zero_()
                                slab["V_c"][b_i].zero_()
                                slab["C_e"][b_i].copy_(c_new)
                                st["M_c"] = slab["M_c"][b_i]
                                st["V_c"] = slab["V_c"][b_i]
                                st["transport_step"] = 0
                                st["steer_step"] = 0
                                g["C_e"] = slab["C_e"][b_i]
                                g["last_steer_step"] = self.step_count
                                g["steer_applied"] = True
                        else:
                            g["steer_applied"] = g.get("C_e") is not None

                    if transport_idx:
                        C_old_b = torch.stack(
                            [g_list[b_i]["C_e"].to(device=device, dtype=torch.float32) for b_i in transport_idx], dim=0
                        )
                        C_new_b = torch.stack([c_cand_map[b_i] for b_i in transport_idx], dim=0)
                        dots_b = (C_old_b * C_new_b).sum(dim=1, keepdim=True)
                        C_new_b = C_new_b * torch.where(dots_b < 0.0, -1.0, 1.0)
                        T_b = torch.bmm(C_old_b.transpose(1, 2), C_new_b)
                        t_sq_b = T_b * T_b
                        col_e_b = t_sq_b.sum(dim=1, keepdim=True).clamp(0.0, 1.0)
                        drift_b = (float(k_c) - t_sq_b.sum(dim=(1, 2))).clamp_min(0.0).sqrt()
                        self._grassmann_drift_sum += float(drift_b.sum().item())
                        self._grassmann_drift_max = max(self._grassmann_drift_max, float(drift_b.max().item()))
                        self._grassmann_drift_count += int(drift_b.numel())
                        M_old_b = torch.stack(
                            [g_list[b_i]["state"]["M_c"].to(device=device, dtype=torch.float32) for b_i in transport_idx],
                            dim=0,
                        )
                        V_old_b = torch.stack(
                            [g_list[b_i]["state"]["V_c"].to(device=device, dtype=torch.float32) for b_i in transport_idx],
                            dim=0,
                        )
                        v_mean_b = V_old_b.mean(dim=2, keepdim=True)
                        M_new_b = torch.bmm(M_old_b, T_b)
                        if self.transport_drift_clip is not None and self.transport_drift_clip > 0.0:
                            clip_val = float(self.transport_drift_clip)
                            damp_b = (clip_val / drift_b.clamp_min(1e-12)).clamp(max=1.0).view(-1, 1, 1)
                            M_new_b = M_new_b * damp_b
                            self._grassmann_damped_count += int((drift_b > clip_val).sum().item())
                        V_new_b = (torch.bmm(V_old_b, t_sq_b) + v_mean_b * (1.0 - col_e_b)).clamp_min_(0.0)
                        for pos, b_i in enumerate(transport_idx):
                            g = g_list[b_i]
                            st = g["state"]
                            slab["M_c"][b_i].copy_(M_new_b[pos])
                            slab["V_c"][b_i].copy_(V_new_b[pos])
                            slab["C_e"][b_i].copy_(C_new_b[pos])
                            st["M_c"] = slab["M_c"][b_i]
                            st["V_c"] = slab["V_c"][b_i]
                            st["steer_step"] = 0
                            st.setdefault("transport_step", 0)
                            g["C_e"] = slab["C_e"][b_i]
                            g["last_steer_step"] = self.step_count
                            g["steer_applied"] = True
                        del C_old_b, C_new_b, T_b, t_sq_b, col_e_b, M_old_b, V_old_b, v_mean_b, M_new_b, V_new_b

                    for b_i in ref_indices:
                        if g_list[b_i].get("steer_applied"):
                            active_s_idx.append(b_i)
                    active_s_idx.sort()
            else:
                for g in g_list:
                    g["steer_applied"] = False

            # 2. Exact Orthogonal Direct-Sum Decomposition: G = G_parallel (+) G_perp
            C_act: torch.Tensor | None = None
            U_c_s_cache: torch.Tensor | None = None
            U_c_norm_cache: torch.Tensor | None = None
            g_c_sq_act: torch.Tensor | None = None
            if active_s_idx:
                all_active = len(active_s_idx) == K
                if all_active:
                    # Ensure restored checkpoint tensors re-attach once into the zero-copy contiguous slab
                    for b_i, g in enumerate(g_list):
                        if g["C_e"].data_ptr() != slab["C_e"][b_i].data_ptr():
                            slab["C_e"][b_i].copy_(g["C_e"].to(device=device, dtype=torch.float32))
                            g["C_e"] = slab["C_e"][b_i]
                        st = g["state"]
                        if st["M_c"].data_ptr() != slab["M_c"][b_i].data_ptr():
                            slab["M_c"][b_i].copy_(st["M_c"].to(device=device, dtype=torch.float32))
                            st["M_c"] = slab["M_c"][b_i]
                        if st["V_c"].data_ptr() != slab["V_c"][b_i].data_ptr():
                            slab["V_c"][b_i].copy_(st["V_c"].to(device=device, dtype=torch.float32))
                            st["V_c"] = slab["V_c"][b_i]
                    C_act = slab["C_e"][:K]
                else:
                    C_act = torch.stack(
                        [g_list[b_i]["C_e"].to(device=device, dtype=torch.float32) for b_i in active_s_idx], dim=0
                    )
                need_gc_sq = self.tail_mode == "channel" and not use_core
                if use_bf16_tc:
                    C_act_bf = C_act.to(dtype=dtype)
                    G_act_bf = G_raw if all_active else G_raw[active_s_idx]
                    G_c_act = torch.bmm(G_act_bf, C_act_bf).float()  # [K_s, d_out, k_c]
                    if need_gc_sq:
                        g_c_sq_act = G_c_act.pow(2).sum(dim=2, keepdim=True)  # [K_s, d_out, 1]
                    G_par_act = torch.bmm(G_c_act.to(dtype=dtype), C_act_bf.transpose(1, 2))  # [K_s, d_out, d_in]
                    if all_active:
                        G_raw.sub_(G_par_act)
                    else:
                        G_raw[active_s_idx] = G_act_bf - G_par_act
                    del C_act_bf, G_act_bf, G_par_act
                else:
                    G_act_f32 = G_f32 if all_active else G_f32[active_s_idx]
                    G_c_act = torch.bmm(G_act_f32, C_act)  # [K_s, d_out, k_c]
                    if need_gc_sq:
                        g_c_sq_act = G_c_act.pow(2).sum(dim=2, keepdim=True)  # [K_s, d_out, 1]
                    G_par_act = torch.bmm(G_c_act, C_act.transpose(1, 2))  # [K_s, d_out, d_in]
                    if all_active:
                        G_perp_f32 = G_act_f32 - G_par_act
                    else:
                        G_perp_f32 = G_f32.clone()
                        G_perp_f32[active_s_idx] = G_act_f32 - G_par_act
                    del G_act_f32, G_par_act

                # 3. Fused Flat-Slab FP32 AdamW + In-Register Per-Row L2 Norm ||U_c[i,:]||_2
                t_steps_list: list[int] = []
                for b_i in active_s_idx:
                    st = g_list[b_i]["state"]
                    st["steer_step"] = st.get("steer_step", 0) + 1
                    ts = st.get("transport_step", 0) + 1
                    st["transport_step"] = ts
                    t_steps_list.append(ts)
                first_ts = t_steps_list[0]
                is_uniform_ts = all(t == first_ts for t in t_steps_list)
                if is_uniform_ts:
                    s_steps = torch.tensor([float(first_ts)], device=device, dtype=torch.float32)
                else:
                    s_steps = torch.tensor(t_steps_list, device=device, dtype=torch.float32)

                if all_active:
                    U_c_s, U_c_norm_cache = fast_aksa_slab_adamw(
                        G_c_act.contiguous(),
                        slab["M_c"][:K],
                        slab["V_c"][:K],
                        s_steps,
                        beta1=expert_beta1,
                        beta2=expert_beta2,
                        eps=1e-8,
                        uniform_step=is_uniform_ts,
                    )
                    if getattr(self, "use_rms_steer", False):
                        target_rms = math.sqrt(float(d_out * k_c))
                        scale_rms = target_rms / U_c_s.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8)
                        U_c_s = U_c_s * scale_rms
                        U_c_norm_cache = U_c_norm_cache * scale_rms
                else:
                    M_c_s = torch.stack(
                        [g_list[b_i]["state"]["M_c"].to(device=device, dtype=torch.float32) for b_i in active_s_idx],
                        dim=0,
                    ).contiguous()
                    V_c_s = torch.stack(
                        [g_list[b_i]["state"]["V_c"].to(device=device, dtype=torch.float32) for b_i in active_s_idx],
                        dim=0,
                    ).contiguous()
                    U_c_s, U_c_norm_cache = fast_aksa_slab_adamw(
                        G_c_act.contiguous(),
                        M_c_s,
                        V_c_s,
                        s_steps,
                        beta1=expert_beta1,
                        beta2=expert_beta2,
                        eps=1e-8,
                        uniform_step=is_uniform_ts,
                    )
                    if getattr(self, "use_rms_steer", False):
                        target_rms = math.sqrt(float(d_out * k_c))
                        scale_rms = target_rms / U_c_s.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8)
                        U_c_s = U_c_s * scale_rms
                        U_c_norm_cache = U_c_norm_cache * scale_rms
                    for k_pos, b_i in enumerate(active_s_idx):
                        st = g_list[b_i]["state"]
                        slab["M_c"][b_i].copy_(M_c_s[k_pos])
                        slab["V_c"][b_i].copy_(V_c_s[k_pos])
                        st["M_c"] = slab["M_c"][b_i]
                        st["V_c"] = slab["V_c"][b_i]
                    del M_c_s, V_c_s
                U_c_s_cache = U_c_s  # [K_s, d_out, k_c]
                del G_c_act
            elif not use_bf16_tc:
                G_perp_f32 = G_f32

            if not use_core:
                # Batched Core-Free Aksa: G = G_parallel (+) G_tail (zero Q_L, Q_R, sCholQR2, or r x r core)
                g_tail = G_raw.float() if use_bf16_tc else G_perp_f32
                if (
                    self.tail_mode in ("channel", "whitened")
                    and active_s_idx
                    and C_act is not None
                    and U_c_s_cache is not None
                    and U_c_norm_cache is not None
                ):
                    g_perp_act = g_tail if len(active_s_idx) == K else g_tail[active_s_idx]
                    if use_bf16_tc:
                        # Remove any BF16 rounding leak along C_act so G_perp _|_ C_act holds in FP32
                        g_perp_act = g_perp_act - torch.bmm(torch.bmm(g_perp_act, C_act), C_act.transpose(1, 2))
                    dW_par = torch.bmm(U_c_s_cache, C_act.transpose(1, 2))
                    if self.tail_mode == "whitened":
                        # Exact rank-k_c K-FAC / AdamW-matched whitening on C_e (+) C_e^perp:
                        # Delta_W[i,:] = sqrt(k_c/d_in) * U_c[i,:] C_e^T
                        #              + sqrt((d_in-k_c)/d_in) * (||U_c[i,:]||_2 / (||G_perp[i,:]||_2 + eps)) * G_perp[i,:]
                        beta_par = math.sqrt(float(k_c) / float(max(1, d_in)))
                        beta_perp = math.sqrt(float(max(0, d_in - k_c)) / float(max(1, d_in)))
                        if self.tail_scale > 0.0 and beta_perp > 0.0:
                            g_perp_norm = g_perp_act.pow(2).sum(dim=2, keepdim=True).sqrt().clamp_min(1e-8)
                            ch_scale = (U_c_norm_cache / g_perp_norm).mul_(beta_perp * self.tail_scale)
                            dW_act = dW_par.mul_(beta_par * eff_steer).add_(g_perp_act * ch_scale)
                            del g_perp_norm, ch_scale
                        else:
                            dW_act = dW_par.mul_(beta_par * eff_steer)
                    elif self.tail_scale > 0.0 and g_c_sq_act is not None:
                        g_perp_sq = g_perp_act.pow(2).sum(dim=2, keepdim=True)
                        g_full_norm = (g_c_sq_act + g_perp_sq).sqrt().clamp_min(1e-8)
                        ch_scale = (U_c_norm_cache / g_full_norm).mul_(self.tail_scale)
                        dW_act = dW_par * eff_steer + g_perp_act * ch_scale
                        del g_perp_sq, g_full_norm, ch_scale
                    else:
                        dW_act = dW_par * eff_steer
                    del dW_par
                    if len(active_s_idx) == K:
                        Delta_W = dW_act
                    else:
                        if self.tail_scale > 0.0:
                            rms_t = g_tail.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
                            Delta_W = (g_tail / rms_t).clamp_(-3.0, 3.0).mul_(self.tail_scale)
                            del rms_t
                        else:
                            Delta_W = torch.zeros_like(g_tail)
                        Delta_W[active_s_idx] = dW_act
                        del dW_act
                else:
                    if self.tail_scale > 0.0:
                        rms_t = g_tail.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
                        Delta_W = (g_tail / rms_t).clamp_(-3.0, 3.0).mul_(self.tail_scale)
                        del rms_t
                    else:
                        Delta_W = torch.zeros_like(g_tail)
                    if active_s_idx and C_act is not None and U_c_s_cache is not None:
                        dw_c = torch.bmm(Delta_W[active_s_idx], C_act)
                        dW_par = torch.bmm(U_c_s_cache, C_act.transpose(1, 2))
                        Delta_W[active_s_idx] = (
                            Delta_W[active_s_idx]
                            - torch.bmm(dw_c, C_act.transpose(1, 2))
                            + dW_par * eff_steer
                        )
                        del dw_c, dW_par
                if dtype == torch.bfloat16 and device.type == "cuda":
                    base_seed = (int(self.step_count) + 1) * 1_000_003
                    bf16_stochastic_round_update_batch_(
                        [g["param"].data for g in g_list],
                        Delta_W.to(dtype=dtype),
                        beta_wd,
                        alpha_upd,
                        base_seed=base_seed + start * 9176,
                    )
                else:
                    delta_w_cast = Delta_W.to(dtype=dtype)
                    params_b = [g["param"].data for g in g_list]
                    if expert_wd != 0:
                        torch._foreach_mul_(params_b, beta_wd)
                    torch._foreach_add_(params_b, list(delta_w_cast.unbind(0)), alpha=alpha_upd)
                    del delta_w_cast
                for g in g_list:
                    g["state"]["step"] = g["state"].get("step", 0) + 1
                del G_raw, Delta_W, g_c_sq_act
                if G_f32 is not None:
                    del G_f32
                if "G_perp_f32" in locals():
                    del G_perp_f32
                continue

            if use_bf16_tc:
                G_stack = G_raw if m <= n else G_raw.transpose(1, 2)
            else:
                G_stack = (G_perp_f32 if m <= n else G_perp_f32.transpose(1, 2)).to(dtype=dtype)

            # 4. Orthogonal Complement Rank-r Krylov Core (Q_L, Q_R) on G_perp
            init_flags = [g.get("Q_L") is None for g in g_list]
            upd_flags = []
            for b_idx, g in enumerate(g_list):
                if init_flags[b_idx]:
                    upd_flags.append(False)
                    continue
                steps_since_proj = self.step_count - g.get("proj_step", 0)
                time_refresh = steps_since_proj >= self.update_gap
                energy_refresh = (
                    self.adaptive_subspace_refresh
                    and steps_since_proj >= self.min_subspace_gap
                    and float(g.get("last_energy_ratio", 1.0)) < self.energy_threshold
                )
                upd_flags.append(time_refresh or energy_refresh)
            any_refresh = any(init_flags) or any(upd_flags)

            if any_refresh:
                refresh_indices = [b_idx for b_idx in range(K) if init_flags[b_idx] or upd_flags[b_idx]]
                G_ref_all = G_stack[refresh_indices].float()
                g_norms = torch.linalg.norm(G_ref_all, dim=(1, 2))
                nz_flags = (g_norms > 1e-12).tolist()
                qr_sub_indices = [i for i, nz in enumerate(nz_flags) if nz]
                qr_bucket_indices = [refresh_indices[i] for i in qr_sub_indices]

                qr_map: dict[int, int] = {}
                ql_out: torch.Tensor | None = None
                qr_out: torch.Tensor | None = None

                if qr_bucket_indices:
                    G_qr = G_ref_all[qr_sub_indices]
                    has_preset_proj = all(
                        (
                            init_flags[b_idx]
                            and g_list[b_idx].get("projection") is not None
                            and tuple(g_list[b_idx]["projection"].shape) == (d_small, r)
                        )
                        for b_idx in qr_bucket_indices
                    )
                    if has_preset_proj:
                        ql_f32 = torch.stack(
                            [
                                g_list[b_idx]["projection"].to(device=device, dtype=torch.float32)
                                for b_idx in qr_bucket_indices
                            ],
                            dim=0,
                        )
                        Z = torch.bmm(G_qr.transpose(1, 2), ql_f32)
                        qr_out = _batched_qr(Z, target_dtype=dtype)
                        ql_out = ql_f32.to(dtype=dtype)
                    else:
                        K_qr = len(qr_bucket_indices)
                        Omega = torch.randn(K_qr, d_large, r, device=device, dtype=torch.float32)
                        C_qr: torch.Tensor | None = None
                        if active_s_idx and d_in >= r + k_c:
                            if all(g_list[b_i].get("C_e") is not None for b_i in qr_bucket_indices):
                                C_qr = torch.stack(
                                    [
                                        g_list[b_i]["C_e"].to(device=device, dtype=torch.float32)
                                        for b_i in qr_bucket_indices
                                    ],
                                    dim=0,
                                )

                        Y = torch.bmm(G_qr, Omega)
                        if C_qr is not None and centroid_on_ql:
                            Y_d = Y - torch.bmm(C_qr, torch.bmm(C_qr.transpose(1, 2), Y))
                            Y = torch.where(torch.linalg.norm(Y_d, dim=1, keepdim=True) > 1e-9, Y_d, Y)
                        ql_f32 = _batched_qr(Y, target_dtype=torch.float32)
                        Z = torch.bmm(G_qr.transpose(1, 2), ql_f32)
                        if C_qr is not None and not centroid_on_ql:
                            Z_d = Z - torch.bmm(C_qr, torch.bmm(C_qr.transpose(1, 2), Z))
                            Z = torch.where(torch.linalg.norm(Z_d, dim=1, keepdim=True) > 1e-9, Z_d, Z)
                        qr_f32 = _batched_qr(Z, target_dtype=torch.float32)
                        Y = torch.bmm(G_qr, qr_f32)
                        if C_qr is not None and centroid_on_ql:
                            Y_d = Y - torch.bmm(C_qr, torch.bmm(C_qr.transpose(1, 2), Y))
                            Y = torch.where(torch.linalg.norm(Y_d, dim=1, keepdim=True) > 1e-9, Y_d, Y)
                        ql_out = _batched_qr(Y, target_dtype=dtype)
                        qr_out = qr_f32.to(dtype=dtype)
                    qr_map = {b_idx: i for i, b_idx in enumerate(qr_bucket_indices)}

                aligned_proj_step = (self.step_count // max(1, self.update_gap)) * self.update_gap
                for b_idx, g in enumerate(g_list):
                    idx = start + b_idx
                    st = g["state"]
                    if init_flags[b_idx] or upd_flags[b_idx]:
                        if b_idx in qr_map and ql_out is not None and qr_out is not None:
                            q_i = qr_map[b_idx]
                            QL_stack[b_idx].zero_()
                            QL_stack[b_idx, :, :r].copy_(ql_out[q_i])
                            QR_stack[b_idx].zero_()
                            QR_stack[b_idx, :, :r].copy_(qr_out[q_i])
                            g["_has_nonzero_grad"] = True
                        elif init_flags[b_idx]:
                            QL_stack[b_idx].zero_()
                            QL_stack[b_idx, :r, :r].copy_(torch.eye(r, device=device, dtype=dtype))
                            QR_stack[b_idx].zero_()
                            QR_stack[b_idx, :r, :r].copy_(torch.eye(r, device=device, dtype=dtype))
                            g["_has_nonzero_grad"] = False
                        else:
                            if g["Q_L"].data_ptr() != QL_stack[b_idx].data_ptr():
                                QL_stack[b_idx].copy_(g["Q_L"])
                                QR_stack[b_idx].copy_(g["Q_R"])
                            g["_has_nonzero_grad"] = False
                        g["Q_L"] = QL_stack[b_idx]
                        g["Q_R"] = QR_stack[b_idx]
                        g["projection"] = QL_stack[b_idx, :, :r]
                        g["projection_side"] = side
                        g["proj_step"] = aligned_proj_step if not self.adaptive_subspace_refresh else self.step_count
                        batch_mom[idx].zero_()
                        batch_var[idx].zero_()
                        st["momentum"] = batch_mom[idx]
                        st["variance"] = batch_var[idx]
                        st["subspace_step"] = 0
                        if init_flags[b_idx]:
                            st["step"] = 0
                            st.setdefault("steer_step", 0)
                    else:
                        if g["Q_L"].data_ptr() != QL_stack[b_idx].data_ptr():
                            QL_stack[b_idx].copy_(g["Q_L"])
                            QR_stack[b_idx].copy_(g["Q_R"])
                            g["Q_L"] = QL_stack[b_idx]
                            g["Q_R"] = QR_stack[b_idx]
                            g["projection"] = QL_stack[b_idx, :, :r]
                        if st["momentum"].data_ptr() != batch_mom[idx].data_ptr():
                            batch_mom[idx].copy_(st["momentum"])
                            batch_var[idx].copy_(st["variance"])
                            st["momentum"] = batch_mom[idx]
                            st["variance"] = batch_var[idx]
            else:
                for b_idx, g in enumerate(g_list):
                    idx = start + b_idx
                    st = g["state"]
                    if g["Q_L"].data_ptr() != QL_stack[b_idx].data_ptr():
                        QL_stack[b_idx].copy_(g["Q_L"])
                        QR_stack[b_idx].copy_(g["Q_R"])
                        g["Q_L"] = QL_stack[b_idx]
                        g["Q_R"] = QR_stack[b_idx]
                        g["projection"] = QL_stack[b_idx, :, :r]
                    if st["momentum"].data_ptr() != batch_mom[idx].data_ptr():
                        batch_mom[idx].copy_(st["momentum"])
                        batch_var[idx].copy_(st["variance"])
                        st["momentum"] = batch_mom[idx]
                        st["variance"] = batch_var[idx]

            need_border_update = (
                bool(ref_indices)
                or any_refresh
                or any(not g_list[b_i].get("_border_ready", False) for b_i in active_s_idx)
            )
            if active_s_idx and need_border_update:
                idx_t = torch.tensor(active_s_idx, device=device, dtype=torch.long)
                c_0 = C_act[:, :, 0]  # [K_s, d_in]
                Q_in = (QL_stack[idx_t, :, :r] if centroid_on_ql else QR_stack[idx_t, :, :r]).float()
                Q_out = (QR_stack[idx_t, :, :r] if centroid_on_ql else QL_stack[idx_t, :, :r]).float()

                u_in = c_0 - torch.bmm(Q_in, torch.bmm(Q_in.transpose(1, 2), c_0.unsqueeze(-1))).squeeze(-1)
                u_in = u_in - torch.bmm(Q_in, torch.bmm(Q_in.transpose(1, 2), u_in.unsqueeze(-1))).squeeze(-1)
                u_in_norm = u_in.norm(dim=1, keepdim=True)
                if bool((u_in_norm <= 1e-6).any().item()):
                    for k_pos in (u_in_norm.squeeze(-1) <= 1e-6).nonzero(as_tuple=True)[0].tolist():
                        q_in_i = Q_in[k_pos]
                        for col_try in range(min(r + 2, q_in_i.size(0))):
                            e_try = torch.zeros_like(u_in[k_pos])
                            e_try[col_try] = 1.0
                            cand = e_try - torch.mv(q_in_i, torch.mv(q_in_i.t(), e_try))
                            cand = cand - torch.mv(q_in_i, torch.mv(q_in_i.t(), cand))
                            nrm = float(cand.norm().item())
                            if nrm > 1e-6:
                                u_in[k_pos].copy_(cand)
                                u_in_norm[k_pos, 0] = nrm
                                break
                q_in_f = u_in / u_in_norm.clamp_min(1e-12)

                G_orig_act_f32 = (
                    torch.stack([g_list[b_i]["param"].grad.data for b_i in active_s_idx], dim=0).float()
                    if G_f32 is None
                    else G_f32[idx_t]
                )
                v_0 = torch.bmm(G_orig_act_f32, q_in_f.unsqueeze(-1)).squeeze(-1)
                del G_orig_act_f32
                u_out = v_0 - torch.bmm(Q_out, torch.bmm(Q_out.transpose(1, 2), v_0.unsqueeze(-1))).squeeze(-1)
                u_out = u_out - torch.bmm(Q_out, torch.bmm(Q_out.transpose(1, 2), u_out.unsqueeze(-1))).squeeze(-1)
                u_out_norm = u_out.norm(dim=1, keepdim=True)
                if bool((u_out_norm <= 1e-6).any().item()):
                    for k_pos in (u_out_norm.squeeze(-1) <= 1e-6).nonzero(as_tuple=True)[0].tolist():
                        q_out_i = Q_out[k_pos]
                        for col_try in range(min(r + 2, q_out_i.size(0))):
                            e_try = torch.zeros(q_out_i.size(0), device=device, dtype=torch.float32)
                            e_try[col_try] = 1.0
                            cand = e_try - torch.mv(q_out_i, torch.mv(q_out_i.t(), e_try))
                            cand = cand - torch.mv(q_out_i, torch.mv(q_out_i.t(), cand))
                            nrm = float(cand.norm().item())
                            if nrm > 1e-6:
                                u_out[k_pos].copy_(cand)
                                u_out_norm[k_pos, 0] = nrm
                                break
                q_out_f = u_out / u_out_norm.clamp_min(1e-12)

                if centroid_on_ql:
                    QL_stack[idx_t, :, r] = q_in_f.to(dtype=dtype)
                    QR_stack[idx_t, :, r] = q_out_f.to(dtype=dtype)
                else:
                    QR_stack[idx_t, :, r] = q_in_f.to(dtype=dtype)
                    QL_stack[idx_t, :, r] = q_out_f.to(dtype=dtype)
                for b_i in active_s_idx:
                    g_list[b_i]["_border_ready"] = True
                del idx_t, Q_in, Q_out, u_in, u_in_norm, q_in_f, v_0, u_out, u_out_norm, q_out_f

            QL_act = QL_stack[:, :, :r]
            QR_act = QR_stack[:, :, :r]
            S_bmm = torch.bmm(QL_act.transpose(1, 2), torch.bmm(G_stack, QR_act))

            if self.adaptive_subspace_refresh:
                s_energies = (S_bmm.float() ** 2).sum(dim=(-2, -1))
                g_energies = (G_stack.float() ** 2).sum(dim=(-2, -1)).clamp_min(1e-12)
                ratios = s_energies / g_energies
                for b_idx, g in enumerate(g_list):
                    g["last_energy_ratio"] = ratios[b_idx]

            R_batch[start:end, :r, :r].copy_(torch.triu(S_bmm) if self.core_mask_mode == "triu" else S_bmm)

            for b_idx, g in enumerate(g_list):
                idx = start + b_idx
                sub_step = g["state"].get("subspace_step", 0) + 1
                g["state"]["subspace_step"] = sub_step
                g["state"]["step"] += 1
                step_list[idx] = float(sub_step)

            tail_upd: torch.Tensor | None = None
            if self.tail_scale > 0.0:
                g_proj = torch.bmm(torch.bmm(QL_act.float(), S_bmm.float()), QR_act.float().transpose(1, 2))
                g_tail = G_stack.float() - g_proj
                if m > n:
                    g_tail = g_tail.transpose(1, 2)
                rms_t = g_tail.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
                tail_upd = (g_tail / rms_t).clamp_(-3.0, 3.0).mul_(self.tail_scale).to(dtype=dtype)
                del g_proj, g_tail, rms_t

            del G_raw, G_f32, G_stack, S_bmm
            if "G_perp_f32" in locals():
                del G_perp_f32

            # 4. Run triangular AdamW & apply update per chunk so transient tail_upd/Delta_W
            #    are freed immediately instead of accumulating across all MoE layers.
            chunk_steps = step_list[start:end]
            if all(s == chunk_steps[0] for s in chunk_steps):
                step_vals[start:end].fill_(chunk_steps[0])
            else:
                step_vals[start:end].copy_(
                    torch.tensor(chunk_steps, device=device, dtype=torch.float32).view(K, 1, 1)
                )

            fast_triangular_adamw(
                R_batch[start:end, :r, :r],
                batch_mom[start:end, :r, :r],
                batch_var[start:end, :r, :r],
                batch_delta_R[start:end, :r, :r],
                step_vals[start:end],
                beta1=expert_beta1,
                beta2=expert_beta2,
                eps=1e-8,
                mask_mode=self.core_mask_mode,
                steer_step_vals=None,
                rms_reg=0.0,
            )

            # 5. Reconstruct Orthogonal Direct-Sum Step: Delta_W = Delta_W_perp + eff_steer * Delta_W_parallel
            perp_scale = (min(4.0, math.sqrt(float(min(m, n)) / float(max(1, r)))) if self.perp_rms_match else 1.0) * float(self.core_scale)
            if dtype == torch.bfloat16 and device.type == "cuda":
                delta_stack_bf = batch_delta_R[start:end, :r, :r].to(dtype=dtype)
                if m <= n:
                    Delta_W = torch.bmm(torch.bmm(QL_act, delta_stack_bf), QR_act.transpose(1, 2))
                else:
                    Delta_W = torch.bmm(torch.bmm(QR_act, delta_stack_bf.transpose(1, 2)), QL_act.transpose(1, 2))
                if perp_scale != 1.0:
                    Delta_W.mul_(perp_scale)
                if tail_upd is not None:
                    Delta_W.add_(tail_upd.to(dtype=dtype))
                if active_s_idx and C_act is not None and U_c_s_cache is not None:
                    C_act_bf = C_act.to(dtype=dtype)
                    dw_perp_c = torch.bmm(Delta_W[active_s_idx], C_act_bf)
                    dW_par_act = torch.bmm(U_c_s_cache.to(dtype=dtype), C_act_bf.transpose(1, 2))
                    Delta_W[active_s_idx] = (
                        Delta_W[active_s_idx]
                        - torch.bmm(dw_perp_c, C_act_bf.transpose(1, 2))
                        + dW_par_act * eff_steer
                    )
                    del C_act_bf, dw_perp_c, dW_par_act
                base_seed = (int(self.step_count) + 1) * 1_000_003
                bf16_stochastic_round_update_batch_(
                    [g["param"].data for g in g_list],
                    Delta_W,
                    beta_wd,
                    alpha_upd,
                    base_seed=base_seed + start * 9176,
                )
                del delta_stack_bf, Delta_W
            else:
                delta_stack_f32 = batch_delta_R[start:end, :r, :r].float()
                if m <= n:
                    Delta_W_perp = torch.bmm(torch.bmm(QL_act.float(), delta_stack_f32), QR_act.float().transpose(1, 2))
                else:
                    Delta_W_perp = torch.bmm(
                        torch.bmm(QR_act.float(), delta_stack_f32.transpose(1, 2)), QL_act.float().transpose(1, 2)
                    )
                if perp_scale != 1.0:
                    Delta_W_perp.mul_(perp_scale)
                if tail_upd is not None:
                    Delta_W_perp.add_(tail_upd.float())

                if active_s_idx and C_act is not None and U_c_s_cache is not None:
                    dw_perp_c = torch.bmm(Delta_W_perp[active_s_idx], C_act)
                    dW_par_act = torch.bmm(U_c_s_cache, C_act.transpose(1, 2))
                    Delta_W_perp[active_s_idx] = (
                        Delta_W_perp[active_s_idx]
                        - torch.bmm(dw_perp_c, C_act.transpose(1, 2))
                        + dW_par_act * eff_steer
                    )
                    del dw_perp_c, dW_par_act

                if dtype == torch.bfloat16:
                    # Exact unbiased BF16 stochastic rounding in-place via fused Triton kernel
                    base_seed = (int(self.step_count) + 1) * 1_000_003
                    bf16_stochastic_round_update_batch_(
                        [g["param"].data for g in g_list],
                        Delta_W_perp,
                        beta_wd,
                        alpha_upd,
                        base_seed=base_seed + start * 9176,
                    )
                else:
                    delta_W = Delta_W_perp.to(dtype=dtype)
                    params_b = [g["param"].data for g in g_list]
                    if expert_wd != 0:
                        torch._foreach_mul_(params_b, beta_wd)
                    torch._foreach_add_(params_b, list(delta_W.unbind(0)), alpha=alpha_upd)
                    del delta_W

                del delta_stack_f32, Delta_W_perp

            if N < len(self.layer_groups):
                for b_idx, g in enumerate(g_list):
                    idx = start + b_idx
                    g["Q_L"] = QL_stack[b_idx].clone()
                    g["Q_R"] = QR_stack[b_idx].clone()
                    g["projection"] = g["Q_L"][:, :r]
                    g["state"]["momentum"] = batch_mom[idx].clone()
                    g["state"]["variance"] = batch_var[idx].clone()

            del tail_upd, C_act, U_c_s_cache

        if is_global_step_end:
            self.step_count += 1

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if isinstance(self.model, torch.nn.Module):
            params_to_step = self.model.parameters()
        else:
            params_to_step = self.muon_params + [g["param"] for g in self.layer_groups] + self.non_expert_params
        self.step_parameters(params_to_step, is_global_step_end=True)
        if hasattr(self.model, "apply_moe_bias_updates"):
            self.model.apply_moe_bias_updates()
        elif isinstance(self.model, torch.nn.Module):
            for mod in self.model.modules():
                if hasattr(mod, "step_bias"):
                    mod.step_bias()
        return loss

    def state_dict(self):
        sd = {
            "base_optimizer": self.base_optimizer.state_dict() if self.base_optimizer is not None else None,
            "muon_optimizer": self.muon_optimizer.state_dict() if self.muon_optimizer is not None else None,
            "step_count": self.step_count,
            "expert_lr": float(self.expert_lr),
            "steer_scale": float(self.steer_scale),
            "steer_mode": getattr(self, "steer_mode", "upgraded"),
            "num_steer_dirs": int(getattr(self, "num_steer_dirs", 4)),
            "steer_update_gap": int(getattr(self, "steer_update_gap", 2)),
            "use_rms_steer": bool(getattr(self, "use_rms_steer", False)),
            "use_core": bool(getattr(self, "use_core", True)),
            "tail_mode": str(getattr(self, "tail_mode", "scalar")),
            "param_groups": [{k: v for k, v in pg.items() if k != "_optimizer"} for pg in self.param_groups],
            "_last_synced_lr": getattr(self, "_last_synced_lr", self.initial_base_lr),
            "layer_groups": [
                {
                    "projection": g["projection"],
                    "projection_side": g.get("projection_side", "left"),
                    "proj_step": g["proj_step"],
                    "Q_L": g.get("Q_L"),
                    "Q_R": g.get("Q_R"),
                    "C_e": g.get("C_e").clone() if isinstance(g.get("C_e"), torch.Tensor) else None,
                    "proj_basis": g.get("proj_basis"),
                    "last_c_orth": g.get("last_c_orth"),
                    "last_steer_step": g.get("last_steer_step"),
                    "steer_applied": g.get("steer_applied", False),
                    "last_energy_ratio": g.get("last_energy_ratio"),
                    "state": {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in g["state"].items()},
                }
                for g in self.layer_groups
            ],
        }
        return sd

    def load_state_dict(self, state_dict):
        assert len(state_dict["layer_groups"]) == len(self.layer_groups), (
            f"Layer group count mismatch: saved {len(state_dict['layer_groups'])}, current {len(self.layer_groups)}"
        )
        for saved, cur in zip(state_dict["layer_groups"], self.layer_groups):
            if saved["projection"] is not None:
                rows, cols = cur["param"].shape
                side = saved.get("projection_side", "left")
                if side == "left":
                    expected_shape = (rows, min(self.rank, rows, cols))
                else:
                    expected_shape = (cols, min(self.rank, rows, cols))
                assert tuple(saved["projection"].shape) == expected_shape, (
                    f"Projection shape mismatch: saved {saved['projection'].shape}, expected {expected_shape}"
                )
        if self.base_optimizer is not None and state_dict.get("base_optimizer") is not None:
            saved_base = state_dict["base_optimizer"]
            saved_states = saved_base.get("state", {}) if isinstance(saved_base, dict) else {}
            first_st = next(iter(saved_states.values()), {}) if saved_states else {}
            is_8bit_cur = type(self.base_optimizer).__name__.endswith("8bit")
            has_8bit_saved = "state1" in first_st
            has_fp_saved = "exp_avg" in first_st
            if (is_8bit_cur and has_fp_saved and not has_8bit_saved) or (
                not is_8bit_cur and has_8bit_saved and not has_fp_saved
            ):
                self.base_optimizer.state.clear()
            else:
                self.base_optimizer.load_state_dict(saved_base)
        if self.muon_optimizer is not None and state_dict.get("muon_optimizer") is not None:
            self.muon_optimizer.load_state_dict(state_dict["muon_optimizer"])
        self.step_count = state_dict.get("step_count", 0)
        if "expert_lr" in state_dict:
            self.expert_lr = state_dict["expert_lr"]
        if "steer_scale" in state_dict:
            self.steer_scale = state_dict["steer_scale"]
        if "steer_mode" in state_dict:
            self.steer_mode = state_dict["steer_mode"]
        if "num_steer_dirs" in state_dict:
            self.num_steer_dirs = int(state_dict["num_steer_dirs"])
        if "steer_update_gap" in state_dict:
            self.steer_update_gap = int(state_dict["steer_update_gap"])
        if "use_rms_steer" in state_dict:
            self.use_rms_steer = bool(state_dict["use_rms_steer"])
        if "use_core" in state_dict:
            self.use_core = bool(state_dict["use_core"])
        if "tail_mode" in state_dict:
            self.tail_mode = str(state_dict["tail_mode"])
        if "_last_synced_lr" in state_dict:
            self._last_synced_lr = state_dict["_last_synced_lr"]
        if "param_groups" in state_dict and len(state_dict["param_groups"]) == len(self.param_groups):
            for cur_pg, saved_pg in zip(self.param_groups, state_dict["param_groups"]):
                for k, v in saved_pg.items():
                    if k != "params":
                        cur_pg[k] = v

        for g, sd in zip(self.layer_groups, state_dict["layer_groups"]):
            target_device = g["param"].device
            target_dtype = g["param"].dtype
            g["projection"] = (
                sd["projection"].to(device=target_device, dtype=target_dtype)
                if sd.get("projection") is not None
                else None
            )
            g["projection_side"] = sd.get("projection_side", "left")
            g["proj_step"] = sd.get("proj_step", 0)
            g["last_steer_step"] = sd.get("last_steer_step")
            g["steer_applied"] = sd.get("steer_applied", False)
            g["last_energy_ratio"] = sd.get("last_energy_ratio")
            g["_border_ready"] = False

            # Restore complete isometric bases Q_L, Q_R, and direct-sum subspace C_e
            if sd.get("Q_L") is not None:
                g["Q_L"] = sd["Q_L"].to(device=target_device, dtype=target_dtype)
            else:
                g["Q_L"] = None

            if sd.get("Q_R") is not None:
                g["Q_R"] = sd["Q_R"].to(device=target_device, dtype=target_dtype)
            else:
                g["Q_R"] = None

            if sd.get("C_e") is not None:
                g["C_e"] = sd["C_e"].to(device=target_device, dtype=torch.float32)
            else:
                g["C_e"] = None

            if sd.get("proj_basis") is not None:
                g["proj_basis"] = sd["proj_basis"].to(device=target_device, dtype=target_dtype)
            else:
                g["proj_basis"] = None

            if sd.get("last_c_orth") is not None:
                g["last_c_orth"] = sd["last_c_orth"].to(device=target_device, dtype=target_dtype)
            else:
                g["last_c_orth"] = None

            g["_basis_dirty"] = True

            restored_state = {}
            for k, v in sd.get("state", {}).items():
                if isinstance(v, torch.Tensor):
                    restored_state[k] = v.to(
                        device=target_device,
                        dtype=torch.float32 if k in ("momentum", "variance", "M_c", "V_c") else v.dtype,
                    )
                else:
                    restored_state[k] = v
            g["state"].update(restored_state)

    def _record_qr_diagnostics(self, diag: dict[str, torch.Tensor]) -> None:
        """Accumulates telemetry from a batched_qr call into a GPU-resident tensor without host-device synchronization during training."""
        fb = diag["fallback_mask"]
        K = fb.numel()
        self.qr_telemetry["total_qr_calls"] += K
        stacked = torch.stack(
            [
                fb,
                diag["primary_degen_mask"],
                diag["primary_cholesky_mask"],
                diag["primary_cond_mask"],
                diag["primary_orth_mask"],
                diag["degen_mask"],
                diag["cholesky_fail_mask"],
                diag["cond_fail_mask"],
                diag["orth_fail_mask"],
            ],
            dim=0,
        ).sum(dim=-1, dtype=torch.long)
        if self._qr_telemetry_gpu is None or self._qr_telemetry_gpu.device != stacked.device:
            if self._qr_telemetry_gpu is not None:
                self._flush_qr_telemetry_gpu()
            self._qr_telemetry_gpu = stacked
        else:
            self._qr_telemetry_gpu.add_(stacked)

    def _flush_qr_telemetry_gpu(self) -> None:
        """Materializes accumulated GPU telemetry counters to CPU dictionary via .tolist() at the reporting boundary."""
        if self._qr_telemetry_gpu is None:
            return
        vals = self._qr_telemetry_gpu.tolist()
        self._qr_telemetry_gpu = None
        fallbacks, p_deg, p_chol, p_cond, p_orth, o_deg, o_chol, o_cond, o_orth = [int(v) for v in vals]
        self.qr_telemetry["householder_fallbacks"] += fallbacks
        self.qr_telemetry["cholesky_fast_path_survivals"] = (
            self.qr_telemetry["total_qr_calls"] - self.qr_telemetry["householder_fallbacks"]
        )
        self.qr_telemetry["primary_fallback_reasons"]["degenerate_columns"] += p_deg
        self.qr_telemetry["primary_fallback_reasons"]["cholesky_non_positive_definite"] += p_chol
        self.qr_telemetry["primary_fallback_reasons"]["condition_ratio_exceeded"] += p_cond
        self.qr_telemetry["primary_fallback_reasons"]["orthogonality_tolerance_exceeded"] += p_orth

        self.qr_telemetry["overlapping_triggers"]["degenerate_columns"] += o_deg
        self.qr_telemetry["overlapping_triggers"]["cholesky_non_positive_definite"] += o_chol
        self.qr_telemetry["overlapping_triggers"]["condition_ratio_exceeded"] += o_cond
        self.qr_telemetry["overlapping_triggers"]["orthogonality_tolerance_exceeded"] += o_orth

    def get_qr_telemetry(self) -> dict[str, Any]:
        """Returns live telemetry of QR fast-path survivals vs Householder fallbacks."""
        self._flush_qr_telemetry_gpu()
        total = self.qr_telemetry["total_qr_calls"]
        fallbacks = self.qr_telemetry["householder_fallbacks"]
        survivals = total - fallbacks
        self.qr_telemetry["cholesky_fast_path_survivals"] = survivals
        return {
            "total_qr_calls": total,
            "cholesky_fast_path_survivals": survivals,
            "cholesky_survival_rate_pct": round(100.0 * survivals / max(1, total), 2),
            "householder_fallbacks": fallbacks,
            "householder_fallback_rate_pct": round(100.0 * fallbacks / max(1, total), 2),
            "primary_fallback_reasons": dict(self.qr_telemetry["primary_fallback_reasons"]),
            "overlapping_triggers": dict(self.qr_telemetry["overlapping_triggers"]),
        }

    def get_telemetry(self) -> dict:
        """Returns detailed parameter breakdown, memory compression metrics, and live tier telemetry."""
        muon_count = sum(p.numel() for p in self.muon_params)
        centroid_count = sum(g["param"].numel() for g in self.layer_groups)
        base_count = sum(p.numel() for p in self.non_expert_params)
        total_count = muon_count + centroid_count + base_count

        uncompressed_bytes = total_count * 8
        muon_bytes = muon_count * 4
        centroid_bytes = 0
        for g in self.layer_groups:
            p = g["param"]
            m, n = p.shape
            r = min(self.rank, m, n)
            if self.use_triangular_core:
                if getattr(self, "steer_mode", "upgraded") == "legacy":
                    basis_bytes = (m + n) * (r + 1) * p.element_size()
                    core_bytes = 2 * ((r + 1) * (r + 1)) * 4
                    centroid_bytes += basis_bytes + core_bytes
                else:
                    basis_bytes = ((m + n) * r * p.element_size()) if self.use_core else 0
                    core_bytes = (2 * (r * r) * 4) if self.use_core else 0
                    sub_bytes = 0
                    if self.steer_scale > 0 and g.get("module") is not None:
                        k_c = min(int(getattr(self, "num_steer_dirs", 4)), n)
                        sub_bytes = (n * k_c * 4) + (2 * m * k_c * 4)
                    centroid_bytes += basis_bytes + core_bytes + sub_bytes
            else:
                side = g.get("projection_side", "left")
                proj_elements = (r * n) if side == "left" else (m * r)
                centroid_bytes += proj_elements * 2 * 4

        base_bytes = base_count * (2 if HAS_8BIT and AdamW8bit is not None else 8)
        lucid_bytes = muon_bytes + centroid_bytes + base_bytes
        compression_ratio = (uncompressed_bytes / max(1, lucid_bytes)) if lucid_bytes > 0 else 1.0
        saved_bytes = max(0, uncompressed_bytes - lucid_bytes)
        expert_compression_pct = round((1.0 - (centroid_bytes / max(1, centroid_count * 8))) * 100, 1)

        return {
            "type": "CentroidSteerOptimizer",
            "name": "3-Tier Partitioned Optimizer",
            "step_count": self.step_count,
            "steer_scale": float(self.steer_scale),
            "rank": int(self.rank),
            "update_gap": int(self.update_gap),
            "expert_lr": float(self.expert_lr),
            "base_lr": float(self.base_optimizer.param_groups[0]["lr"])
            if (self.base_optimizer and self.base_optimizer.param_groups)
            else float(self.initial_base_lr),
            "muon_lr": float(self.muon_optimizer.param_groups[0]["lr"])
            if (self.muon_optimizer and self.muon_optimizer.param_groups)
            else float(self.initial_muon_lr),
            "muon_momentum": float(self.muon_optimizer.param_groups[0]["momentum"])
            if (self.muon_optimizer and self.muon_optimizer.param_groups)
            else 0.95,
            "total_params": total_count,
            "tier1_muon": {
                "name": "5th-Order Newton-Schulz Muon",
                "param_count": muon_count,
                "param_pct": round((muon_count / max(1, total_count)) * 100, 1),
                "target": "2D Attention Projections & Shared Weights",
                "vram_saving": "50% (Zero Variance State)",
                "kernel": "lucid_machines/kernels/fast_muon.py",
            },
            "tier2_centroid": {
                "name": (
                    "Steered Triangular Subspace (sCholQR2)"
                    if self.use_triangular_core
                    else "Single-Sided sCholQR2 CentroidSteer"
                ),
                "param_count": centroid_count,
                "param_pct": round((centroid_count / max(1, total_count)) * 100, 1),
                "target": "MoE Routed Experts (Feed-Forward Blocks)",
                "vram_saving": f"{expert_compression_pct}% State Compression",
                "basis_transport": "Active (T = P_old^T @ P_new)",
                "steer_invariant": "P^T c_orth = 0 (sin θ scaling)",
            },
            "tier3_adamw": {
                "name": "Decoupled AdamW / 8-bit AdamW",
                "param_count": base_count,
                "param_pct": round((base_count / max(1, total_count)) * 100, 1),
                "target": "1D RMSNorm, Biases, Router Gates, Embeddings",
                "vram_saving": "Quantized 8-bit" if (HAS_8BIT and AdamW8bit is not None) else "Uncompressed FP32",
            },
            "memory": {
                "uncompressed_state_mb": round(uncompressed_bytes / (1024 * 1024), 2),
                "lucid_state_mb": round(lucid_bytes / (1024 * 1024), 2),
                "triune_state_mb": round(lucid_bytes / (1024 * 1024), 2),
                "saved_state_mb": round(saved_bytes / (1024 * 1024), 2),
                "compression_ratio": round(compression_ratio, 2),
            },
            "qr_telemetry": self.get_qr_telemetry(),
            "grassmann_transport": {
                "events": int(self._grassmann_drift_count),
                "drift_mean": round(self._grassmann_drift_sum / max(1, self._grassmann_drift_count), 6),
                "drift_max": round(self._grassmann_drift_max, 6),
                "damped_events": int(self._grassmann_damped_count),
                "drift_clip": self.transport_drift_clip,
            },
        }


def profile_rank_sensitivity(
    model: torch.nn.Module,
    target_energy: float = 0.85,
    max_rank: int = 32,
    min_rank: int = 4,
) -> dict[str, Any]:
    """Offline Rank Sensitivity Profiler.

    Analyzes the singular value spectrum across all 2D weight matrices in the model,
    calculating the cumulative spectral Frobenius energy:
        E(k) = sum_{i=1}^k sigma_i^2 / sum_{i=1}^d sigma_i^2
    Determines the minimal rank k required to capture >= target_energy of the operator energy.
    """
    layer_profiles = {}
    total_uncompressed_bytes = 0
    total_low_rank_bytes = 0

    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.dim() >= 2:
                m, n = param.shape
                d_min = min(m, n)
                w_f32 = param.data.float()

                # Compute singular value spectrum
                try:
                    s = torch.linalg.svdvals(w_f32)
                    s_sq = s**2
                    total_energy = s_sq.sum().clamp_min(1e-12)
                    cum_energy = torch.cumsum(s_sq, dim=0) / total_energy

                    # Find minimal k satisfying target_energy
                    idx = (cum_energy >= target_energy).nonzero()
                    if len(idx) > 0:
                        rec_k = int(idx[0].item()) + 1
                    else:
                        rec_k = min(max_rank, d_min)
                except Exception:
                    rec_k = min(max_rank, max(min_rank, d_min // 4))
                    cum_energy = torch.ones(d_min)

                rec_k = max(min_rank, min(max_rank, min(rec_k, d_min)))
                actual_energy = float(cum_energy[rec_k - 1].item()) if rec_k <= len(cum_energy) else 1.0

                uncompressed = m * n
                low_rank = (m + n) * rec_k
                total_uncompressed_bytes += uncompressed * param.element_size()
                total_low_rank_bytes += low_rank * param.element_size()

                layer_profiles[name] = {
                    "shape": [m, n],
                    "recommended_rank": rec_k,
                    "captured_energy": round(actual_energy, 4),
                    "compression_ratio": round(uncompressed / max(1, low_rank), 2),
                }

    return {
        "target_energy": target_energy,
        "max_rank": max_rank,
        "min_rank": min_rank,
        "num_profiled_matrices": len(layer_profiles),
        "total_uncompressed_params": sum(p["shape"][0] * p["shape"][1] for p in layer_profiles.values()),
        "total_low_rank_params": sum(
            (p["shape"][0] + p["shape"][1]) * p["recommended_rank"] for p in layer_profiles.values()
        ),
        "overall_compression_ratio": round(total_uncompressed_bytes / max(1, total_low_rank_bytes), 2),
        "layers": layer_profiles,
    }


def attach_linear_subspace_hook(
    linear_mod: torch.nn.Module,
    *,
    num_dirs: int = 4,
    ema_decay: float = 0.9,
) -> Any | None:
    """Attach a 1-step online Block-Oja input-activation subspace pre-hook to a single dense nn.Linear."""
    if getattr(linear_mod, "_dense_centroid_hook_attached", False):
        return None
    k_c = max(1, int(num_dirs))
    decay = float(ema_decay)
    subspaces: dict[str, dict[int, torch.Tensor]] = {"input": {}}

    @torch.no_grad()
    def _hook(_mod: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
        if not _mod.training or not inputs or not isinstance(inputs[0], torch.Tensor):
            return
        x = inputs[0]
        if x.numel() == 0:
            return
        x2d = x.detach().reshape(-1, x.shape[-1]).float()
        if x2d.size(0) == 0:
            return
        d_in = int(x2d.size(-1))
        k_eff = min(k_c, d_in)
        prev = subspaces["input"].get(0)
        if prev is None or prev.shape != (d_in, k_eff) or prev.device != x2d.device:
            gen = torch.Generator(device="cpu").manual_seed(7919 + d_in)
            q0, _ = torch.linalg.qr(torch.randn(d_in, k_eff, generator=gen, dtype=torch.float32), mode="reduced")
            prev = q0.to(device=x2d.device)
        proj = x2d @ prev
        cov_q = (x2d.t() @ proj) / float(max(1, x2d.size(0)))
        cand = decay * prev + (1.0 - decay) * cov_q
        q_new, _ = torch.linalg.qr(cand, mode="reduced")
        dots = (prev * q_new).sum(dim=0, keepdim=True)
        q_new = q_new * torch.where(dots < 0.0, -1.0, 1.0)
        subspaces["input"][0] = q_new

    def _get_batch_steering_subspaces(
        steer_role: str = "input",
        num_dirs: int = 4,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, list[bool]] | None:
        mat = subspaces["input"].get(0)
        if mat is None:
            return None
        k_req = min(int(num_dirs), int(mat.size(1)))
        dev = device if device is not None else mat.device
        return mat[:, :k_req].to(device=dev, dtype=dtype).unsqueeze(0), [True]

    handle = linear_mod.register_forward_pre_hook(_hook)
    linear_mod._dense_centroid_hook_attached = True  # type: ignore[attr-defined]
    linear_mod.get_batch_steering_subspaces = _get_batch_steering_subspaces  # type: ignore[attr-defined]
    return handle


def attach_centroid_hooks(
    model: torch.nn.Module,
    *,
    num_dirs: int = 4,
    ema_decay: float = 0.9,
) -> list[Any]:
    """Attach lightweight forward pre-hooks to any stock PyTorch / Hugging Face MoE model
    (e.g. MixtralForCausalLM, OlmoeForCausalLM, Qwen2MoeForCausalLM) so ``CentroidSteerOptimizer``
    can read routed expert activation centroids with zero custom model code.
    """
    k_c = max(1, int(num_dirs))
    decay = float(ema_decay)
    handles: list[Any] = []

    for module in model.modules():
        if isinstance(module, MoE_FFN):
            continue
        experts = getattr(module, "experts", None)
        if not isinstance(experts, torch.nn.ModuleList) or len(experts) == 0:
            continue
        if getattr(module, "_centroid_hook_attached", False):
            continue

        num_experts = len(experts)
        subspaces: dict[str, dict[int, torch.Tensor]] = {"input": {}, "hidden": {}}

        def _make_pre_hook(role: str, e_idx: int, store: dict[str, dict[int, torch.Tensor]]):
            @torch.no_grad()
            def _hook(_mod: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
                if not _mod.training or not inputs or not isinstance(inputs[0], torch.Tensor):
                    return
                x = inputs[0]
                if x.numel() == 0:
                    return
                x2d = x.detach().reshape(-1, x.shape[-1]).float()
                if x2d.size(0) == 0:
                    return
                d_in = int(x2d.size(-1))
                k_eff = min(k_c, d_in)
                prev = store[role].get(e_idx)
                if prev is None or prev.shape != (d_in, k_eff) or prev.device != x2d.device:
                    gen = torch.Generator(device="cpu").manual_seed(1337 + e_idx * 31 + d_in)
                    q0, _ = torch.linalg.qr(torch.randn(d_in, k_eff, generator=gen, dtype=torch.float32), mode="reduced")
                    prev = q0.to(device=x2d.device)
                # 1-step online Block-Oja subspace update: Y = X^T (X Q) / N
                proj = x2d @ prev  # [N, k_eff]
                cov_q = (x2d.t() @ proj) / float(max(1, x2d.size(0)))
                cand = decay * prev + (1.0 - decay) * cov_q
                q_new, _ = torch.linalg.qr(cand, mode="reduced")
                dots = (prev * q_new).sum(dim=0, keepdim=True)
                q_new = q_new * torch.where(dots < 0.0, -1.0, 1.0)
                store[role][e_idx] = q_new

            return _hook

        for e_idx, expert in enumerate(experts):
            input_hooked = False
            hidden_hooked = False
            for subname, submod in expert.named_modules():
                if not isinstance(submod, torch.nn.Linear):
                    continue
                if not input_hooked and (subname in ("w1", "gate_proj", "up_proj") or "gate_proj" in subname):
                    handles.append(submod.register_forward_pre_hook(_make_pre_hook("input", e_idx, subspaces)))
                    input_hooked = True
                elif not hidden_hooked and (subname in ("w2", "down_proj") or "down_proj" in subname):
                    handles.append(submod.register_forward_pre_hook(_make_pre_hook("hidden", e_idx, subspaces)))
                    hidden_hooked = True

        def _make_getter(n_exp: int, store: dict[str, dict[int, torch.Tensor]]):
            def _get_batch_steering_subspaces(
                steer_role: str = "input",
                num_dirs: int = 4,
                device: torch.device | None = None,
                dtype: torch.dtype = torch.float32,
            ) -> tuple[torch.Tensor, list[bool]] | None:
                role_map = store.get(steer_role, {})
                if not role_map:
                    return None
                sample = next(iter(role_map.values()))
                d_in = int(sample.size(0))
                k_req = min(int(num_dirs), int(sample.size(1)))
                dev = device if device is not None else sample.device
                out = torch.zeros(n_exp, d_in, k_req, device=dev, dtype=dtype)
                valid = [False] * n_exp
                for e_i, mat in role_map.items():
                    if 0 <= e_i < n_exp:
                        out[e_i].copy_(mat[:, :k_req].to(device=dev, dtype=dtype))
                        valid[e_i] = True
                return out, valid

            return _get_batch_steering_subspaces

        module._centroid_hook_attached = True  # type: ignore[attr-defined]
        module.get_batch_steering_subspaces = _make_getter(num_experts, subspaces)  # type: ignore[attr-defined]

    return handles


class Aksa(CentroidSteerOptimizer):
    """Aksa: Activation-Guided Sub-Byte Whitened Optimizer for Sparse Mixture-of-Experts.

    Drop-in 1-line replacement for ``torch.optim.AdamW`` on both Lucid Machines and
    stock Hugging Face MoEs (Mixtral, OLMoE, Qwen-MoE, DeepSeek-MoE)::

        from lucid_machines.optim import Aksa
        opt = Aksa(model, lr=2.4e-2)

    Defaults to the standalone core-free whitened configuration (``use_core=False``,
    ``tail_mode="whitened"``, ``num_steer_dirs=4``, ``steer_update_gap=20``,
    ``tail_scale=1.0``, ``attach_dense_hooks=True``, ``use_muon=False``,
    ``use_8bit_base=False``) backed by the fused zero-copy flat-slab Triton kernel.
    """

    def __init__(
        self,
        model=None,
        lr: float = 2.4e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.01,
        rank: int = 16,
        num_steer_dirs: int = 4,
        steer_update_gap: int = 20,
        tail_scale: float = 1.0,
        tail_mode: str = "whitened",
        use_core: bool = False,
        attach_dense_hooks: bool = True,
        use_muon: bool = False,
        use_8bit_base: bool = False,
        auto_attach_hooks: bool = True,
        require_experts: bool = False,
        **kwargs: Any,
    ) -> None:
        if auto_attach_hooks and isinstance(model, torch.nn.Module):
            self._hook_handles = attach_centroid_hooks(model, num_dirs=num_steer_dirs)
        else:
            self._hook_handles = []
        kwargs.setdefault("expert_betas", betas)
        kwargs.setdefault("expert_wd", weight_decay)
        kwargs.setdefault("use_triangular_core", True)
        kwargs.setdefault("transport_drift_clip", 1.0)
        kwargs.setdefault("surprise_orth_blend", True)
        super().__init__(
            model=model,
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
            rank=rank,
            num_steer_dirs=num_steer_dirs,
            steer_update_gap=steer_update_gap,
            tail_scale=tail_scale,
            tail_mode=tail_mode,
            use_core=use_core,
            attach_dense_hooks=attach_dense_hooks,
            use_muon=use_muon,
            use_8bit_base=use_8bit_base,
            **kwargs,
        )
        if require_experts or (
            isinstance(model, torch.nn.Module)
            and any(".experts." in n or n.endswith(".experts") for n, _ in model.named_parameters())
        ):
            steered = [g for g in self.layer_groups if g.get("module") is not None and g.get("expert") is not None]
            if not steered:
                raise RuntimeError(
                    "Aksa found 0 steered MoE expert parameters on a model containing `.experts.` weights. "
                    "If using Hugging Face transformers>=5.0 (fused 3D expert tensors), "
                    "use transformers<5.0 (nn.ModuleList experts) or a 2D-expert MoE block."
                )

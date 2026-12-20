"""Junkie v2 ("Trooper"): Sandwich Elastic Fixed-Point Looped Transformer with Split-Plasticity MoE."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from lucid_machines.kernels.fast_cross_entropy import chunked_cross_entropy_from_hidden, fast_cross_entropy

from .block import TransformerBlock
from .engram_memory import MemoryResidualGate
from .jev import DualSignalHaltingGate, EMALatentTargetEncoder, JEVLatentPredictor, JEVObjective
from .memory_cpu import CALMMemoryLogitFuser, JEVEpisodicCrossAttention
from .moe import MoE_FFN
from .norms import RMSNorm, StepConditionedRMSNorm
from .pointer_copy import PointerCopyHead


@dataclass
class JunkieV2Config:
    """Configuration for Sandwich Elastic Fixed-Point Junkie v2 models."""

    vocab_size: int = 32000
    hidden_dim: int = 1024
    num_heads: int = 8
    head_dim: int = 128
    num_prelude_layers: int = 2
    num_loop_layers: int = 4
    num_coda_layers: int = 2
    num_experts: int = 8
    num_plastic_experts: int = 2
    top_k_experts: int = 2
    shared_expert: bool = True
    shared_expert_scale: float = 0.5
    shared_hidden_multiplier: Optional[int] = None
    expert_hidden_multiplier: int = 4
    factored_plastic_routing: bool = True
    loop_step_conditioning: bool = True
    default_loops: int = 4
    min_loops: int = 1
    max_loops: int = 12
    damping_alpha: float = 0.5
    delta_threshold: float = 0.05
    surprise_threshold: float = 0.15
    rope_max_seq_len: int = 8192
    use_fp4: bool = False
    use_fp8: bool = False
    plastic_top_k: int = 1
    use_swiglu: bool = False
    use_delta_rule: bool = False
    coda_use_sdpa: bool = False
    coda_sdpa_alpha: float = 0.0
    per_token_halting: bool = False
    use_memory_gate: bool = False
    use_episodic_cross_attn: bool = False
    use_calm_logit_fuser: bool = False
    unitary_loop_evolution: bool = False
    max_geodesic_angle: float = 1.0472
    use_pointer_copy: bool = False
    pointer_copy_dim: int = 128
    jev_lambda_sphere: float = 0.0
    jev_sphere_slices: int = 64
    jev_loop_foresight_weight: float = 0.0
    pointer_copy_aux_weight: float = 0.0
    pointer_copy_gate_weight: float = 0.0
    use_mtp: bool = False
    mtp_horizons: int = 2

    def validate(self) -> None:
        if self.hidden_dim != self.num_heads * self.head_dim:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must equal num_heads * head_dim ({self.num_heads * self.head_dim})"
            )
        if self.num_loop_layers < 1:
            raise ValueError("num_loop_layers must be >= 1")
        if self.num_plastic_experts < 0 or self.num_plastic_experts >= self.num_experts:
            raise ValueError("num_plastic_experts must be in [0, num_experts - 1]")


@dataclass
class JunkieV2Output:
    """Rich forward output container for JunkieV2Transformer."""

    logits: Optional[torch.Tensor] = None
    loops_used: int = 0
    halted_early: bool = False
    state_deltas: list[float] = field(default_factory=list)
    surprise_scores: list[float] = field(default_factory=list)
    mean_surprise: float = 0.0
    jev_loss: Optional[torch.Tensor] = None
    jev_z_pred: Optional[torch.Tensor] = None
    lm_loss: Optional[torch.Tensor] = None
    converged_hidden: Optional[torch.Tensor] = None
    coda_hidden: Optional[torch.Tensor] = None
    loop_hiddens: list[torch.Tensor] = field(default_factory=list)
    prelude_hidden: Optional[torch.Tensor] = None
    calm_margins: list[float] = field(default_factory=list)
    calm_entropies: list[float] = field(default_factory=list)
    exit_policy: str = "jev"
    engram_hits: int = 0
    episodic_recalls: int = 0
    episodic_slots_used: int = 0
    calm_fusion_lambda_mean: float = 0.0
    pointer_copy_prob_mean: float = 0.0
    copy_surprise: Optional[torch.Tensor | float] = None
    cartridge_routes: list[dict[str, Any]] = field(default_factory=list)
    past_key_values: Optional[dict[str, Any]] = None


class JunkieV2Transformer(nn.Module):
    """Sandwich Prelude -> Elastic Looped Split-Plasticity Limbic Core -> Coda architecture."""

    def __init__(self, config: JunkieV2Config | None = None, **kwargs: Any) -> None:
        super().__init__()
        if config is None:
            config = JunkieV2Config(**kwargs)
        elif kwargs:
            data = {**config.__dict__, **kwargs}
            config = JunkieV2Config(**data)
        config.validate()
        self.config = config

        self.vocab_size = int(config.vocab_size)
        self._base_vocab_size: int = int(config.vocab_size)
        self._composite_id_map: dict[int, int] = {}
        self.hidden_dim = int(config.hidden_dim)
        self.num_heads = int(config.num_heads)
        self.head_dim = int(config.head_dim)
        self.num_experts = int(config.num_experts)
        self.num_plastic_experts = int(config.num_plastic_experts)

        self.token_embed = nn.Embedding(self.vocab_size, self.hidden_dim)

        total_depth = config.num_prelude_layers + config.num_loop_layers + config.num_coda_layers
        self.num_layers = int(total_depth)
        exit_sentinel = [max(1, total_depth + 10)]

        self.prelude = nn.ModuleList(
            [
                TransformerBlock(
                    self.hidden_dim,
                    self.num_heads,
                    i,
                    self.vocab_size,
                    exit_sentinel,
                    num_experts=1,
                    top_k_experts=1,
                    shared_expert=False,
                    expert_hidden_multiplier=config.expert_hidden_multiplier,
                    rope_max_seq_len=config.rope_max_seq_len,
                    use_moe=False,
                    use_fp4=config.use_fp4,
                    use_fp8=config.use_fp8,
                    use_delta_rule=config.use_delta_rule,
                    use_swiglu=config.use_swiglu,
                )
                for i in range(config.num_prelude_layers)
            ]
        )

        self.loop_core = nn.ModuleList(
            [
                TransformerBlock(
                    self.hidden_dim,
                    self.num_heads,
                    config.num_prelude_layers + i,
                    self.vocab_size,
                    exit_sentinel,
                    num_experts=config.num_experts,
                    top_k_experts=config.top_k_experts,
                    shared_expert=config.shared_expert,
                    shared_expert_scale=config.shared_expert_scale,
                    expert_hidden_multiplier=config.expert_hidden_multiplier,
                    rope_max_seq_len=config.rope_max_seq_len,
                    use_moe=True,
                    use_fp4=config.use_fp4,
                    use_fp8=config.use_fp8,
                    use_delta_rule=config.use_delta_rule,
                    use_swiglu=config.use_swiglu,
                    plastic_top_k=config.plastic_top_k,
                    num_plastic_experts=config.num_plastic_experts,
                    factored_plastic_routing=config.factored_plastic_routing,
                    loop_step_conditioning=config.loop_step_conditioning,
                )
                for i in range(config.num_loop_layers)
            ]
        )
        for blk_i, blk in enumerate(self.loop_core):
            sh_mult = config.shared_hidden_multiplier
            if sh_mult is not None and int(sh_mult) != int(config.expert_hidden_multiplier) and isinstance(blk.ffn, MoE_FFN) and blk.ffn.shared is not None:
                sh_dim = self.hidden_dim * int(sh_mult)
                from lucid_machines.kernels.fast_swiglu import FastGELU

                from .fp4 import FP4Linear
                from .fp8 import FP8Linear
                from .moe import SwiGLUFFN

                LinCls = FP8Linear if config.use_fp8 else (FP4Linear if config.use_fp4 else nn.Linear)
                if config.use_swiglu:
                    blk.ffn.shared = SwiGLUFFN(self.hidden_dim, sh_dim, linear_cls=LinCls, bias=True)
                else:
                    blk.ffn.shared = nn.Sequential(LinCls(self.hidden_dim, sh_dim), FastGELU(), LinCls(sh_dim, self.hidden_dim))
        self.loop_step_norms = nn.ModuleList(
            [StepConditionedRMSNorm(self.hidden_dim) for _ in range(config.num_loop_layers)]
        )

        coda_alpha = float(config.coda_sdpa_alpha) if config.coda_use_sdpa else 0.0
        self.coda = nn.ModuleList(
            [
                TransformerBlock(
                    self.hidden_dim,
                    self.num_heads,
                    config.num_prelude_layers + config.num_loop_layers + i,
                    self.vocab_size,
                    exit_sentinel,
                    num_experts=1,
                    top_k_experts=1,
                    shared_expert=False,
                    expert_hidden_multiplier=config.expert_hidden_multiplier,
                    rope_max_seq_len=config.rope_max_seq_len,
                    use_moe=False,
                    use_fp4=config.use_fp4,
                    use_fp8=config.use_fp8,
                    use_delta_rule=bool(config.use_delta_rule and not (config.coda_use_sdpa and coda_alpha >= 1.0)),
                    use_sdpa=config.coda_use_sdpa,
                    sdpa_blend_alpha=coda_alpha,
                    use_swiglu=config.use_swiglu,
                )
                for i in range(config.num_coda_layers)
            ]
        )

        # Curriculum-friendly recurrent gate (initialized closed=0 so step 0 starts as clean base pass)
        self.recurrent_gate = nn.Parameter(torch.zeros(1))
        self.input_inject_scale = nn.Parameter(torch.tensor(0.25))

        # Dual halting & JEV latent surprise predictor
        self.jev_predictor = JEVLatentPredictor(self.hidden_dim, normalize_output=True, use_residual=True)
        self.jev_objective = JEVObjective(
            lambda_stp=0.5,
            lambda_cov=0.04,
            stp_mode="geodesic",
            lambda_sphere=float(config.jev_lambda_sphere),
            sphere_num_slices=int(config.jev_sphere_slices),
        )
        self.ema_target = EMALatentTargetEncoder(self.hidden_dim)
        self.halting_gate = DualSignalHaltingGate(
            self.hidden_dim,
            delta_threshold=config.delta_threshold,
            surprise_threshold=config.surprise_threshold,
            predictor=self.jev_predictor,
        )

        self.final_norm = RMSNorm(self.hidden_dim)
        self.final_head = nn.Linear(self.hidden_dim, self.vocab_size, bias=False)
        self.engram_gate: Optional[MemoryResidualGate] = (
            MemoryResidualGate(self.hidden_dim) if config.use_memory_gate else None
        )
        self.episodic_cross_attn: Optional[JEVEpisodicCrossAttention] = (
            JEVEpisodicCrossAttention(self.hidden_dim, num_heads=self.num_heads)
            if config.use_episodic_cross_attn
            else None
        )
        self.calm_logit_fuser: Optional[CALMMemoryLogitFuser] = (
            CALMMemoryLogitFuser() if config.use_calm_logit_fuser else None
        )
        self.pointer_copy_head: Optional[PointerCopyHead] = (
            PointerCopyHead(self.hidden_dim, copy_dim=int(config.pointer_copy_dim))
            if bool(config.use_pointer_copy)
            else None
        )
        from .mtp import MultiTokenPredictionHead

        self.mtp_head: Optional[MultiTokenPredictionHead] = (
            MultiTokenPredictionHead(self.hidden_dim, num_horizons=max(2, int(config.mtp_horizons)))
            if bool(config.use_mtp)
            else None
        )
        self._expert_pager = None
        self.apply(self._init_weights)
        self.token_embed.weight = self.final_head.weight
        # Re-apply identity & zero inits after apply(_init_weights)
        with torch.no_grad():
            if self.pointer_copy_head is not None:
                self.pointer_copy_head.reset_parameters()
            if self.mtp_head is not None:
                self.mtp_head.reset_parameters()
            nn.init.eye_(self.ema_target.proj.weight)
            self.recurrent_gate.zero_()
            if self.engram_gate is not None:
                nn.init.eye_(self.engram_gate.proj.weight)
                nn.init.zeros_(self.engram_gate.gate[-1].weight)
                nn.init.constant_(self.engram_gate.gate[-1].bias, -2.0)
                self.engram_gate.out_scale.zero_()
            if self.episodic_cross_attn is not None:
                self.episodic_cross_attn.cross_scale.zero_()
            for sn in self.loop_step_norms:
                nn.init.zeros_(sn.step_mlp[-1].weight)
                nn.init.zeros_(sn.step_mlp[-1].bias)
            for blk in self.loop_core:
                if isinstance(blk.ffn, MoE_FFN) and blk.ffn.loop_router_proj is not None:
                    nn.init.zeros_(blk.ffn.loop_router_proj.weight)
                    nn.init.zeros_(blk.ffn.loop_router_proj.bias)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def set_recurrent_gate_value(self, value: float) -> None:
        self.recurrent_gate.fill_(float(value))

    def enable_memory_gate(self) -> MemoryResidualGate:
        """Enable and return the learnable MemoryResidualGate on matching device/dtype."""
        self.config.use_memory_gate = True
        if self.engram_gate is None:
            gate = MemoryResidualGate(self.hidden_dim)
            ref = getattr(self.final_norm, "weight", None)
            if isinstance(ref, torch.Tensor) and ref.device.type != "meta":
                gate = gate.to(device=ref.device, dtype=ref.dtype)
            self.engram_gate = gate
        return self.engram_gate

    def enable_episodic_cross_attn(self) -> JEVEpisodicCrossAttention:
        """Enable and return the zero-initialized JEVEpisodicCrossAttention module."""
        self.config.use_episodic_cross_attn = True
        if self.episodic_cross_attn is None:
            mod = JEVEpisodicCrossAttention(self.hidden_dim, num_heads=self.num_heads)
            ref = getattr(self.final_norm, "weight", None)
            if isinstance(ref, torch.Tensor) and ref.device.type != "meta":
                mod = mod.to(device=ref.device, dtype=ref.dtype)
            self.episodic_cross_attn = mod
        return self.episodic_cross_attn

    def enable_calm_logit_fuser(self, *, max_lambda: float = 0.35) -> CALMMemoryLogitFuser:
        """Enable and return the CALMMemoryLogitFuser gate for sparse memory logit fusion."""
        self.config.use_calm_logit_fuser = True
        if self.calm_logit_fuser is None:
            mod = CALMMemoryLogitFuser(max_lambda=max_lambda)
            ref = getattr(self.final_norm, "weight", None)
            if isinstance(ref, torch.Tensor) and ref.device.type != "meta":
                mod = mod.to(device=ref.device)
            self.calm_logit_fuser = mod
        return self.calm_logit_fuser

    def enable_pointer_copy(self, copy_dim: int = 128) -> PointerCopyHead:
        """Enable and return the causal PointerCopyHead kept in FP32 on matching device."""
        self.config.use_pointer_copy = True
        self.config.pointer_copy_dim = max(16, int(copy_dim))
        ref = getattr(self.final_norm, "weight", None)
        if self.pointer_copy_head is None:
            head = PointerCopyHead(self.hidden_dim, copy_dim=self.config.pointer_copy_dim)
            if isinstance(ref, torch.Tensor) and ref.device.type != "meta":
                head = head.to(device=ref.device, dtype=torch.float32)
            self.pointer_copy_head = head
        else:
            # Keep pointer head weights in FP32 so BF16 ULP rounding cannot stall gate updates.
            if isinstance(ref, torch.Tensor) and ref.device.type != "meta":
                self.pointer_copy_head = self.pointer_copy_head.to(device=ref.device, dtype=torch.float32)
            else:
                self.pointer_copy_head = self.pointer_copy_head.to(dtype=torch.float32)
        return self.pointer_copy_head

    @torch.no_grad()
    def set_coda_sdpa_alpha(self, alpha: float) -> None:
        """Adjust GLA->SDPA blend weight smoothly across all Coda attention layers."""
        clamped = max(0.0, min(1.0, float(alpha)))
        self.config.coda_sdpa_alpha = clamped
        self.config.coda_use_sdpa = clamped > 0.0
        for blk in self.coda:
            blk.attn.use_sdpa = clamped > 0.0
            blk.attn.sdpa_blend_alpha = clamped

    @torch.no_grad()
    def apply_moe_bias_updates(self) -> int:
        """Flush auxiliary-loss-free load-balancing expert_bias updates across all MoE blocks."""
        updated = 0
        for mod in self.modules():
            if hasattr(mod, "step_bias"):
                if getattr(mod, "_pending_bias_update", None) is not None:
                    updated += 1
                mod.step_bias()
        return updated

    def embed_compressed(
        self,
        input_ids: torch.Tensor,
        tokenizer: Any,
        mean_pool: bool = True,
        compress_mode: Optional[str] = None,
    ) -> torch.Tensor:
        """Embed DynamicTokenizer IDs by expanding or order-pooling base embeddings."""
        if compress_mode is not None:
            if compress_mode not in ("mean_pool", "order_pool", "expand"):
                raise ValueError(
                    f"Unknown compress_mode={compress_mode!r}; expected 'mean_pool', 'order_pool', or 'expand'"
                )
            mode = compress_mode
        else:
            mode = "mean_pool" if bool(mean_pool) else "expand"

        uniq, inverse = input_ids.unique(return_inverse=True)
        expansions = [tokenizer.decompress_tokens([t]) for t in uniq.tolist()]
        base_limit = getattr(self, "_base_vocab_size", self.vocab_size)
        bad = [b for e in expansions for b in e if not 0 <= b < base_limit]
        if bad:
            raise ValueError(f"Expanded base id {bad[0]} outside model base vocab_size={base_limit}")
        dev = input_ids.device
        if mode in ("mean_pool", "order_pool"):
            lens = torch.tensor([len(e) for e in expansions], device=dev)
            emb = self.token_embed(torch.tensor([b for e in expansions for b in e], device=dev))
            if mode == "order_pool":
                starts = torch.cumsum(lens, dim=0) - lens
                intra_pos = (torch.arange(emb.size(0), device=dev) - torch.repeat_interleave(starts, lens)).float()
                pair_dim = (emb.size(-1) // 2) * 2
                if pair_dim > 0 and bool((intra_pos > 0).any()):
                    inv_freq = 1.0 / (
                        10000.0 ** (torch.arange(0, pair_dim, 2, device=dev, dtype=torch.float32) / max(pair_dim, 2))
                    )
                    angles = intra_pos.unsqueeze(-1) * inv_freq.unsqueeze(0)
                    cos_a = torch.cos(angles).to(emb.dtype)
                    sin_a = torch.sin(angles).to(emb.dtype)
                    emb_pairs = emb[:, :pair_dim]
                    e0 = emb_pairs[:, 0::2]
                    e1 = emb_pairs[:, 1::2]
                    rot = torch.empty_like(emb_pairs)
                    rot[:, 0::2] = e0 * cos_a - e1 * sin_a
                    rot[:, 1::2] = e0 * sin_a + e1 * cos_a
                    if pair_dim < emb.size(-1):
                        emb = torch.cat([rot, emb[:, pair_dim:]], dim=-1)
                    else:
                        emb = rot
            seg = torch.repeat_interleave(torch.arange(uniq.numel(), device=dev), lens)
            pooled = emb.new_zeros(uniq.numel(), emb.size(-1)).index_add_(0, seg, emb)
            return (pooled / lens.unsqueeze(-1).to(emb.dtype))[inverse]

        by_id = dict(zip(uniq.tolist(), expansions))
        rows = [[b for t in row for b in by_id[t]] for row in input_ids.tolist()]
        if len({len(r) for r in rows}) != 1:
            raise ValueError("compress_mode='expand' requires equal expanded length across batch rows")
        return self.token_embed(torch.tensor(rows, device=dev))

    def extend_vocabulary_for_tokenizer(self, tokenizer: Any) -> dict[int, int]:
        """Extend token_embed and final_head to natively address DynamicTokenizer composite IDs."""
        base_limit = getattr(self, "_base_vocab_size", self.vocab_size)
        candidates = sorted(
            tid
            for tid in (
                set(getattr(tokenizer, "expansion_cache", {}).keys())
                | set(getattr(tokenizer, "decomp_rules", {}).keys())
            )
            if int(tid) >= base_limit and int(tid) not in self._composite_id_map
        )
        valid_pairs: list[tuple[int, list[int]]] = []
        for tid in candidates:
            base_ids = tokenizer.decompress_tokens([tid])
            if base_ids and all(0 <= int(b) < base_limit for b in base_ids):
                valid_pairs.append((int(tid), [int(b) for b in base_ids]))
        if not valid_pairs:
            return dict(self._composite_id_map)

        old_vocab = self.vocab_size
        new_vocab = old_vocab + len(valid_pairs)
        dev = self.token_embed.weight.device
        dtype = self.token_embed.weight.dtype

        with torch.no_grad():
            old_w = self.final_head.weight.detach()
            new_head = nn.Linear(self.hidden_dim, new_vocab, bias=False, device=dev, dtype=dtype)
            new_head.weight[:old_vocab].copy_(old_w)
            for offset, (tid, base_ids) in enumerate(valid_pairs):
                row_idx = old_vocab + offset
                idx_t = torch.tensor(base_ids, device=dev, dtype=torch.long)
                new_head.weight[row_idx].copy_(old_w.index_select(0, idx_t).mean(dim=0))
                self._composite_id_map[tid] = row_idx

            new_embed = nn.Embedding(new_vocab, self.hidden_dim, device=dev, dtype=dtype)
            new_embed.weight = new_head.weight
            self.final_head = new_head
            self.token_embed = new_embed

            for blk in (*self.prelude, *self.loop_core, *self.coda):
                if getattr(blk, "exit_head", None) is not None:
                    old_ex = blk.exit_head
                    has_bias = old_ex.bias is not None
                    new_ex = nn.Linear(self.hidden_dim, new_vocab, bias=has_bias, device=dev, dtype=old_ex.weight.dtype)
                    new_ex.weight[:old_vocab].copy_(old_ex.weight.detach())
                    if has_bias:
                        new_ex.bias[:old_vocab].copy_(old_ex.bias.detach())
                    for offset, (_, base_ids) in enumerate(valid_pairs):
                        row_idx = old_vocab + offset
                        idx_t = torch.tensor(base_ids, device=dev, dtype=torch.long)
                        new_ex.weight[row_idx].copy_(old_ex.weight.detach().index_select(0, idx_t).mean(dim=0))
                        if has_bias:
                            new_ex.bias[row_idx].copy_(old_ex.bias.detach().index_select(0, idx_t).mean(dim=0))
                    blk.exit_head = new_ex

        self.vocab_size = new_vocab
        self.config.vocab_size = new_vocab
        return dict(self._composite_id_map)

    def enable_gradient_checkpointing(self, enabled: bool | str = True, mode: str = "moe") -> None:
        """Toggle selective activation checkpointing across Prelude, Loop Core, and Coda blocks."""
        if isinstance(enabled, str):
            mode = enabled
            enabled = enabled.lower() != "none"
        eff_mode = "none" if (not enabled or str(mode).lower() == "none") else str(mode).lower()
        use_ckpt = eff_mode != "none"
        for blk in (*self.prelude, *self.loop_core, *self.coda):
            blk._use_gradient_checkpointing = use_ckpt
            blk._grad_ckpt_mode = eff_mode

    def _run_loop_pass(
        self,
        h_curr: torch.Tensor,
        h_prelude: torch.Tensor,
        *,
        t_step: int,
        total_loops: int,
        prev_delta: float | torch.Tensor,
        update_stats: bool,
        surprise_bonus: float,
        loop_states: Optional[list[Optional[torch.Tensor]]] = None,
        cache_offset: int = 0,
        active_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        t_norm = float(t_step) / max(1.0, float(total_loops))
        inv_T = 1.0 / max(1.0, float(total_loops))
        h = h_curr
        if t_step > 1:
            inj = torch.tanh(self.input_inject_scale)
            h = h + inj.to(h.dtype) * h_prelude

        # Trick: keep the loop conditioning tensor on-device and reuse it across all
        # MoE layers in this loop pass instead of materializing per layer.
        if isinstance(prev_delta, torch.Tensor):
            pd_t = prev_delta.detach().to(device=h.device, dtype=h.dtype).clamp(0.0, 2.0).reshape(())
            loop_ctx: torch.Tensor = torch.stack([h.new_tensor(t_norm, dtype=h.dtype), pd_t])
        else:
            loop_ctx = h.new_tensor([t_norm, min(2.0, max(0.0, float(prev_delta)))], dtype=h.dtype)
        step_feat = h.new_tensor([t_norm, inv_T])
        for idx, (blk, step_norm) in enumerate(zip(self.loop_core, self.loop_step_norms)):
            h_in = step_norm(h, step_feat=step_feat)
            blk_cache = {"state": loop_states[idx], "offset": int(cache_offset)} if loop_states is not None else None
            h_blk, _, new_cache = blk(
                h_in,
                return_exit=False,
                cache=blk_cache,
                update_stats=update_stats,
                active_mask=active_mask,
                loop_context=loop_ctx,
                surprise_bonus=surprise_bonus,
                validate_fast_plan=(t_step == 1),
            )
            if loop_states is not None and isinstance(new_cache, dict):
                loop_states[idx] = new_cache.get("state")
            h = h_blk

        alpha = float(self.config.damping_alpha)
        if t_step == 1:
            gate: float | torch.Tensor = 1.0
        else:
            gate = torch.sigmoid(self.recurrent_gate).to(h.dtype)

        if t_step > 1 and bool(getattr(self.config, "unitary_loop_evolution", False)):
            h_c = h_curr.float()
            delta = h.float() - h_c
            h_norm = torch.linalg.vector_norm(h_c, dim=-1, keepdim=True).clamp_min(1e-6)
            h_unit = h_c / h_norm
            delta_tan = delta - (delta * h_unit).sum(dim=-1, keepdim=True) * h_unit
            tan_norm = torch.linalg.vector_norm(delta_tan, dim=-1, keepdim=True)
            tan_unit = delta_tan / tan_norm.clamp_min(1e-6)
            gate_f = float(gate) if isinstance(gate, float) else gate.float()
            max_ang = max(1e-4, float(getattr(self.config, "max_geodesic_angle", 1.0472)))
            theta = (gate_f * alpha * (tan_norm / h_norm)).clamp(0.0, max_ang)
            out = (h_norm * (torch.cos(theta) * h_unit + torch.sin(theta) * tan_unit)).to(dtype=h_curr.dtype)
        else:
            damped = alpha * h + (1.0 - alpha) * h_curr
            if isinstance(gate, float):
                out = damped
            else:
                out = h_curr + gate * (damped - h_curr)
        if active_mask is not None and active_mask.shape == out.shape[:2]:
            out = torch.where(active_mask.unsqueeze(-1), out, h_curr)
        return out

    def _run_coda_norm(
        self,
        h: torch.Tensor,
        *,
        update_stats: bool = False,
        memory_cartridge: Optional[Any] = None,
        update_cartridge: bool = False,
        coda_states: Optional[list[Optional[torch.Tensor]]] = None,
        cache_offset: int = 0,
        use_cache: bool = False,
        out_coda_states: Optional[list[Optional[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        h_out = h
        want_cache = bool(use_cache or coda_states is not None or memory_cartridge is not None)
        for idx, blk in enumerate(self.coda):
            if coda_states is not None and idx < len(coda_states):
                init_st = coda_states[idx]
            elif memory_cartridge is not None and float(getattr(blk.attn, "sdpa_blend_alpha", 0.0)) < 1.0:
                init_st = memory_cartridge.get_state(
                    "coda", idx, batch_size=h_out.size(0), device=h_out.device, dtype=h_out.dtype
                )
            else:
                init_st = None
            if not want_cache:
                blk_cache = None
            elif (
                isinstance(init_st, tuple)
                or (isinstance(init_st, dict) and ("gla" in init_st or "sdpa" in init_st))
            ):
                blk_cache = init_st
            else:
                blk_cache = {"state": init_st, "offset": int(cache_offset)}
            h_out, _, new_cache = blk(h_out, return_exit=False, cache=blk_cache, update_stats=update_stats)
            if isinstance(new_cache, dict) and "state" in new_cache:
                st_out = new_cache.get("state")
            else:
                st_out = new_cache
            if out_coda_states is not None:
                out_coda_states.append(st_out)
            if memory_cartridge is not None and update_cartridge and (st_out is None or torch.is_tensor(st_out)):
                memory_cartridge.set_state("coda", idx, st_out)
        return self.final_norm(h_out)

    def _project_head(
        self,
        h: torch.Tensor,
        *,
        update_stats: bool = False,
        memory_cartridge: Optional[Any] = None,
        update_cartridge: bool = False,
        coda_states: Optional[list[Optional[torch.Tensor]]] = None,
        cache_offset: int = 0,
        use_cache: bool = False,
        out_coda_states: Optional[list[Optional[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        return self.final_head(
            self._run_coda_norm(
                h,
                update_stats=update_stats,
                memory_cartridge=memory_cartridge,
                update_cartridge=update_cartridge,
                coda_states=coda_states,
                cache_offset=cache_offset,
                use_cache=use_cache,
                out_coda_states=out_coda_states,
            )
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        num_loops: Optional[int] = None,
        adaptive_halt: bool = False,
        return_dict: bool = False,
        update_stats: bool = True,
        compute_jev_loss: bool = False,
        surprise_bonus: float = 0.0,
        collect_loop_hiddens: bool = False,
        exit_policy: str = "jev",
        calm_entropy_beta: Optional[float] = None,
        targets: Optional[torch.Tensor] = None,
        use_chunked_ce: bool = False,
        ce_chunk_size: int = 1024,
        ignore_index: int = -100,
        memory: Optional[Any] = None,
        memory_cartridge: Optional[Any] = None,
        update_cartridge: bool = False,
        memory_alpha: float = 0.15,
        dynamic_tokenizer: Optional[Any] = None,
        compress_mode: str = "order_pool",
        past_key_values: Optional[dict[str, Any]] = None,
        use_cache: bool = False,
        return_coda_hidden: bool = False,
        cartridge_bank: Optional[Any] = None,
        enable_calm_logit_fusion: bool = False,
        calm_fusion_max_lambda: float = 0.35,
        external_episodic_latents: Optional[torch.Tensor] = None,
        external_episodic_mask: Optional[torch.Tensor] = None,
        skip_halt_metrics: bool = False,
        defer_lm_loss: bool = False,
    ) -> JunkieV2Output | tuple[torch.Tensor, None]:
        T_loops = max(1, min(int(self.config.max_loops), int(num_loops or self.config.default_loops)))
        policy = str(exit_policy or "jev").lower()
        caching = bool(use_cache or past_key_values is not None)
        cache_offset = int(past_key_values.get("offset", 0)) if (caching and past_key_values is not None) else 0
        B_seq, T_seq = input_ids.shape
        if dynamic_tokenizer is None:
            x = self.token_embed(input_ids)
        elif self._composite_id_map:
            comp_mask = input_ids >= self._base_vocab_size
            if not bool(comp_mask.any()):
                x = self.token_embed(input_ids)
            else:
                uniq_comp = torch.unique(input_ids[comp_mask]).tolist()
                if all(int(t) in self._composite_id_map for t in uniq_comp):
                    mapped = input_ids.clone()
                    for t in uniq_comp:
                        mapped[input_ids == int(t)] = int(self._composite_id_map[int(t)])
                    x = self.token_embed(mapped)
                else:
                    x = self.embed_compressed(input_ids, dynamic_tokenizer, compress_mode=compress_mode)
        elif (
            compress_mode != "expand"
            and input_ids.numel() > 0
            and int(input_ids.min().item()) >= 0
            and int(input_ids.max().item()) < self.vocab_size
        ):
            # Reloaded extended-vocab checkpoint already stores trained native embeddings for all IDs < vocab_size.
            x = self.token_embed(input_ids)
        else:
            x = self.embed_compressed(input_ids, dynamic_tokenizer, compress_mode=compress_mode)

        cached_prelude = past_key_values.get("prelude") if (caching and past_key_values is not None) else None
        new_prelude_states: list[Optional[torch.Tensor]] = []
        for idx, blk in enumerate(self.prelude):
            if cached_prelude is not None and idx < len(cached_prelude):
                blk_cache: Optional[dict[str, Any]] = {"state": cached_prelude[idx], "offset": cache_offset}
            elif caching or memory_cartridge is not None:
                init_st = (
                    memory_cartridge.get_state(
                        "prelude", idx, batch_size=x.size(0), device=x.device, dtype=x.dtype
                    )
                    if memory_cartridge is not None
                    else None
                )
                blk_cache = {"state": init_st, "offset": cache_offset}
            else:
                blk_cache = None
            x, _, new_cache = blk(x, return_exit=False, cache=blk_cache, update_stats=update_stats)
            st_out = new_cache.get("state") if isinstance(new_cache, dict) else None
            if caching:
                new_prelude_states.append(st_out)
            if memory_cartridge is not None and update_cartridge and isinstance(new_cache, dict):
                memory_cartridge.set_state("prelude", idx, st_out)

        engram_hits = 0
        new_tail_ids: Optional[torch.Tensor] = None
        lookup_ids = input_ids
        engram_start_pos = 0
        if memory is not None:
            tail_ids = past_key_values.get("tail_ids") if (caching and past_key_values is not None) else None
            if tail_ids is not None and tail_ids.size(0) == B_seq and tail_ids.numel() > 0:
                tail_dev = tail_ids.to(device=input_ids.device, dtype=input_ids.dtype)
                lookup_ids = torch.cat([tail_dev, input_ids], dim=1)
                engram_start_pos = int(tail_dev.size(1))
            delta_eng, engram_hits = memory.retrieve_engram_residual(
                lookup_ids,
                x,
                alpha=float(memory_alpha),
                gate=self.engram_gate,
                start_pos=engram_start_pos,
            )
            if engram_hits > 0:
                x = x + delta_eng.to(device=x.device, dtype=x.dtype)
            if caching:
                ng = getattr(memory, "ngram_sizes", (2, 3)) or (2, 3)
                suf_max_n = int(getattr(getattr(memory, "suffix_memory", None), "max_n", 0) or 0)
                max_tail = max(2, int(max(ng)) - 1, suf_max_n - 1)
                new_tail_ids = lookup_ids[:, -max_tail:].detach().clone()
        elif caching:
            tail_ids = past_key_values.get("tail_ids") if past_key_values is not None else None
            if tail_ids is not None and tail_ids.size(0) == B_seq and tail_ids.numel() > 0:
                lookup_ids = torch.cat([tail_ids.to(device=input_ids.device, dtype=input_ids.dtype), input_ids], dim=1)
                engram_start_pos = int(tail_ids.size(1))
            new_tail_ids = lookup_ids[:, -2:].detach().clone()

        h_prelude = x

        cartridge_routes: list[dict[str, Any]] = []
        if cartridge_bank is not None and memory_cartridge is None and memory is not None and hasattr(memory, "basis"):
            selected_cart, cartridge_routes = cartridge_bank.select_and_blend(
                h_prelude,
                memory.basis,
                top_k=2,
            )
            if selected_cart is not None:
                memory_cartridge = selected_cart

        cached_loop_all = past_key_values.get("loop_core") if (caching and past_key_values is not None) else None
        new_loop_cache: list[list[Optional[torch.Tensor]]] = []
        base_loop_states: Optional[list[Optional[torch.Tensor]]] = None
        if not caching and memory_cartridge is not None:
            base_loop_states = [
                memory_cartridge.get_state(
                    "loop_core", idx, batch_size=x.size(0), device=x.device, dtype=x.dtype
                )
                for idx in range(len(self.loop_core))
            ]

        h = h_prelude
        state_deltas: list[float] = []
        surprise_scores: list[float] = []
        delta_tensors: list[torch.Tensor] = []
        surprise_tensors: list[torch.Tensor] = []
        calm_margins: list[float] = []
        calm_entropies: list[float] = []
        loop_hiddens: list[torch.Tensor] = []
        halted_early = False
        loops_used = 0
        episodic_recalls = 0
        episodic_slots_used = 0
        accum_ep_latents: list[torch.Tensor] = []
        accum_ep_masks: list[torch.Tensor] = []
        prev_delta = 1.0
        jev_losses: list[torch.Tensor] = []
        first_z_pred: Optional[torch.Tensor] = None
        last_z_pred: Optional[torch.Tensor] = None
        precomputed_logits: Optional[torch.Tensor] = None

        init_coda_states = past_key_values.get("coda") if (caching and past_key_values is not None) else None
        new_coda_states: list[Optional[torch.Tensor]] = []
        past_copy_k = past_key_values.get("copy_keys") if (caching and past_key_values is not None) else None
        past_copy_ids = past_key_values.get("copy_ids") if (caching and past_key_values is not None) else None
        new_copy_keys: Optional[torch.Tensor] = None
        new_copy_ids: Optional[torch.Tensor] = None
        copy_prob_mean = 0.0
        active_mask = (
            torch.ones((B_seq, T_seq), dtype=torch.bool, device=x.device)
            if (adaptive_halt and bool(getattr(self.config, "per_token_halting", False)))
            else None
        )

        for t_idx in range(1, T_loops + 1):
            h_prev = h
            if caching:
                if cached_loop_all is not None and (t_idx - 1) < len(cached_loop_all):
                    step_states: Optional[list[Optional[torch.Tensor]]] = list(cached_loop_all[t_idx - 1])
                elif memory_cartridge is not None:
                    step_states = [
                        memory_cartridge.get_state(
                            "loop_core", idx, batch_size=x.size(0), device=x.device, dtype=x.dtype
                        )
                        for idx in range(len(self.loop_core))
                    ]
                else:
                    step_states = [None] * len(self.loop_core)
            else:
                step_states = base_loop_states

            h = self._run_loop_pass(
                h_prev,
                h_prelude,
                t_step=t_idx,
                total_loops=T_loops,
                prev_delta=prev_delta,
                update_stats=update_stats,
                surprise_bonus=surprise_bonus,
                loop_states=step_states,
                cache_offset=cache_offset,
                active_mask=active_mask,
            )
            if caching and step_states is not None:
                new_loop_cache.append(step_states)
            loops_used = t_idx
            if collect_loop_hiddens:
                loop_hiddens.append(h)

            z_pred_step: Optional[torch.Tensor] = None
            if compute_jev_loss or (self.episodic_cross_attn is not None and memory is not None):
                z_pred_step = self.jev_predictor(h_prev)
            if z_pred_step is not None:
                if t_idx == 1:
                    first_z_pred = z_pred_step
                last_z_pred = z_pred_step
            if compute_jev_loss and z_pred_step is not None:
                z_tgt = self.ema_target.encode(h)
                jev_losses.append(self.jev_objective(z_pred_step, z_tgt))

            if skip_halt_metrics and not adaptive_halt and memory is None:
                jev_halt = None
                s_val: float | torch.Tensor = 0.0
            else:
                jev_halt, rel_delta, surprise = self.halting_gate.evaluate(h_prev, h, self.ema_target)
                d_t = rel_delta.detach().float().mean()
                s_t = surprise.detach().float().mean()
                delta_tensors.append(d_t)
                surprise_tensors.append(s_t)
                prev_delta = d_t
                # Keep halting metrics as device tensors during the decode loop; materializing
                # scalars is only needed for memory/statistics paths and is done once at return.
                if update_stats or memory is not None:
                    s_val = float(s_t.item())
                else:
                    s_val = s_t

                if update_stats:
                    for blk in self.loop_core:
                        if isinstance(blk.ffn, MoE_FFN):
                            blk.ffn.record_expert_surprise(float(s_val))

            if self.training and update_stats:
                self.ema_target.update_from(self.final_norm if hasattr(self.final_norm, "weight") else None)

            if (
                self.episodic_cross_attn is not None
                and external_episodic_latents is None
                and memory is not None
                and z_pred_step is not None
                and hasattr(memory, "retrieve_episodic_slots")
                and (t_idx == 1 or s_val >= float(getattr(memory, "recall_surprise_threshold", 0.08)))
            ):
                q_ep = (
                    0.5 * F.normalize(z_pred_step.float(), dim=-1)
                    + 0.5 * F.normalize(h_prelude.float(), dim=-1)
                ).to(dtype=h.dtype)
                ep_lat, ep_msk, ep_hits = memory.retrieve_episodic_slots(q_ep, top_k=4, min_similarity=0.18)
                if bool(ep_msk.any().item()):
                    accum_ep_latents.append(ep_lat)
                    accum_ep_masks.append(ep_msk)
                    episodic_recalls += len(ep_hits)
            elif (
                memory is not None
                and self.episodic_cross_attn is None
                and t_idx < T_loops
                and s_val >= float(getattr(memory, "recall_surprise_threshold", 0.08))
            ):
                delta_ep, ep_hits = memory.retrieve_episodic_residual(
                    h, alpha=float(memory_alpha), gate=self.engram_gate
                )
                if ep_hits:
                    h = h + delta_ep.to(device=h.device, dtype=h.dtype)
                    episodic_recalls += len(ep_hits)

            should_halt = jev_halt if jev_halt is not None else torch.zeros(
                (B_seq,), dtype=torch.bool, device=x.device
            )
            if active_mask is not None and t_idx >= int(self.config.min_loops):
                tok_diff = torch.linalg.vector_norm((h - h_prev).detach().float(), dim=-1)
                tok_norm = torch.linalg.vector_norm(h.detach().float(), dim=-1).clamp_min(1e-6)
                tok_rel = tok_diff / tok_norm
                active_mask = active_mask & (tok_rel > float(self.config.delta_threshold))
                should_halt = ~active_mask.any(dim=1)
            cand_logits: Optional[torch.Tensor] = None
            cand_coda_out: Optional[list[Optional[torch.Tensor]]] = [] if caching else None
            cand_copy_k: Optional[torch.Tensor] = None
            cand_copy_ids: Optional[torch.Tensor] = None
            cand_copy_p: float = 0.0
            if adaptive_halt and t_idx >= int(self.config.min_loops):
                jev_all = bool(jev_halt.all().item()) if policy in {"calm_jev", "hybrid"} else None
                need_calm = policy == "calm" or jev_all is True
                if need_calm:
                    with torch.no_grad():
                        if self.pointer_copy_head is not None:
                            cand_h_norm = self._run_coda_norm(
                                h,
                                update_stats=False,
                                memory_cartridge=memory_cartridge,
                                update_cartridge=False,
                                coda_states=init_coda_states,
                                cache_offset=cache_offset,
                                use_cache=caching,
                                out_coda_states=cand_coda_out,
                            )
                            cand_logits, cand_copy_k, cand_copy_ids, cand_copy_p = self.pointer_copy_head.fuse_logits(
                                self.final_head(cand_h_norm),
                                cand_h_norm,
                                input_ids,
                                past_copy_k=past_copy_k,
                                past_copy_ids=past_copy_ids,
                                jev_surprise=s_val,
                            )
                        else:
                            cand_logits = self._project_head(
                                h,
                                update_stats=False,
                                memory_cartridge=memory_cartridge,
                                update_cartridge=False,
                                coda_states=init_coda_states,
                                cache_offset=cache_offset,
                                use_cache=caching,
                                out_coda_states=cand_coda_out,
                            )
                        should_halt, _, _, c_margin, c_ent = self.halting_gate.evaluate_hybrid(
                            h_prev,
                            h,
                            self.ema_target,
                            logits=cand_logits,
                            exit_policy=policy,
                            calm_entropy_beta=calm_entropy_beta,
                            update_entropy_ema=not self.training,
                            jev_result=(jev_halt, rel_delta, surprise)
                            if not self.training and memory is None and not update_stats
                            else None,
                        )
                    if c_margin is not None:
                        calm_margins.append(float(c_margin.mean().item()))
                    if c_ent is not None:
                        calm_entropies.append(float(c_ent.mean().item()))

                if jev_all is False and active_mask is None:
                    continue
                if bool(should_halt.all().item()):
                    halted_early = t_idx < T_loops
                    if cand_logits is not None and not self.training:
                        precomputed_logits = cand_logits
                        if cand_copy_k is not None:
                            new_copy_keys = cand_copy_k
                            new_copy_ids = cand_copy_ids
                            copy_prob_mean = cand_copy_p
                        if caching and cand_coda_out is not None:
                            new_coda_states = cand_coda_out
                    break

        if caching and len(new_loop_cache) < T_loops:
            for k in range(len(new_loop_cache), T_loops):
                if cached_loop_all is not None and k < len(cached_loop_all):
                    new_loop_cache.append(list(cached_loop_all[k]))
                else:
                    new_loop_cache.append([None] * len(self.loop_core))

        if memory_cartridge is not None and update_cartridge:
            cart_states = new_loop_cache[-1] if (caching and new_loop_cache) else base_loop_states
            if cart_states is not None:
                for idx, st in enumerate(cart_states):
                    memory_cartridge.set_state("loop_core", idx, st)

        if self.episodic_cross_attn is not None:
            if external_episodic_latents is not None:
                h = h + self.episodic_cross_attn(h, external_episodic_latents, external_episodic_mask)
                if external_episodic_mask is not None:
                    episodic_slots_used = int(external_episodic_mask.sum().item())
                else:
                    episodic_slots_used = int(external_episodic_latents.size(0) * external_episodic_latents.size(1))
                if episodic_slots_used > 0:
                    precomputed_logits = None
            elif accum_ep_latents:
                cat_lat = torch.cat(accum_ep_latents, dim=1)[:, :12, :]
                cat_msk = torch.cat(accum_ep_masks, dim=1)[:, :12]
                h = h + self.episodic_cross_attn(h, cat_lat, cat_msk)
                episodic_slots_used = int(cat_msk.sum().item())
                if episodic_slots_used > 0:
                    precomputed_logits = None

        loop_foresight_w = float(getattr(self.config, "jev_loop_foresight_weight", 0.0))
        if compute_jev_loss and first_z_pred is not None and T_loops >= 2 and loop_foresight_w > 0.0:
            z_final_tgt = self.ema_target.encode(h)
            jev_losses.append(loop_foresight_w * self.jev_objective(first_z_pred, z_final_tgt))

        if surprise_tensors:
            mean_surp: float | torch.Tensor = torch.stack(surprise_tensors).mean()
            jev_surprise_for_copy: Optional[torch.Tensor | float] = mean_surp
        else:
            mean_surp = 0.0
            jev_surprise_for_copy = None
        if not surprise_tensors and self.pointer_copy_head is not None and last_z_pred is not None:
            jev_surprise_for_copy = (
                1.0 - F.cosine_similarity(last_z_pred.detach().float(), h.detach().float(), dim=-1)
            ).clamp(0.0, 2.0)

        lm_loss_val: Optional[torch.Tensor] = None
        coda_hidden_val: Optional[torch.Tensor] = None
        calm_fusion_lambda_mean = 0.0
        if defer_lm_loss and not (
            return_dict and return_coda_hidden and targets is not None and use_chunked_ce
            and precomputed_logits is None
        ):
            raise ValueError("Deferred loss requires chunked training with returned coda hidden states")
        if targets is not None and use_chunked_ce and precomputed_logits is None:
            coda_capture: Optional[list[Optional[torch.Tensor]]] = [] if caching else None
            h_norm = self._run_coda_norm(
                h,
                update_stats=update_stats,
                memory_cartridge=memory_cartridge,
                update_cartridge=update_cartridge,
                coda_states=init_coda_states,
                cache_offset=cache_offset,
                use_cache=caching,
                out_coda_states=coda_capture,
            )
            if return_coda_hidden:
                coda_hidden_val = h_norm
            if caching and coda_capture is not None:
                new_coda_states = coda_capture
            if defer_lm_loss:
                # The selective objective computes both its gradient and full-token NLL.
                lm_loss_val = None
            elif self.pointer_copy_head is not None:
                lm_loss_val = self.pointer_copy_head.compute_chunked_loss(
                    h_norm,
                    self.final_head,
                    input_ids,
                    targets,
                    chunk_size=min(256, int(ce_chunk_size)),
                    ignore_index=int(ignore_index),
                    jev_surprise=jev_surprise_for_copy,
                    copy_supervision_weight=float(getattr(self.config, "pointer_copy_aux_weight", 0.0)),
                    copy_gate_target_weight=float(getattr(self.config, "pointer_copy_gate_weight", 0.0)),
                )
            else:
                lm_loss_val = chunked_cross_entropy_from_hidden(
                    h_norm,
                    self.final_head,
                    targets,
                    chunk_size=int(ce_chunk_size),
                    ignore_index=int(ignore_index),
                    force_chunked=True,
                )
            logits = None
        else:
            if precomputed_logits is not None:
                logits = precomputed_logits
            else:
                coda_capture = [] if caching else None
                h_norm_out = self._run_coda_norm(
                    h,
                    update_stats=update_stats,
                    memory_cartridge=memory_cartridge,
                    update_cartridge=update_cartridge,
                    coda_states=init_coda_states,
                    cache_offset=cache_offset,
                    use_cache=caching,
                    out_coda_states=coda_capture,
                )
                logits = self.final_head(h_norm_out)
                if caching and coda_capture is not None:
                    new_coda_states = coda_capture
                if self.pointer_copy_head is not None:
                    logits, new_copy_keys, new_copy_ids, copy_prob_mean = self.pointer_copy_head.fuse_logits(
                        logits,
                        h_norm_out,
                        input_ids,
                        past_copy_k=past_copy_k,
                        past_copy_ids=past_copy_ids,
                        jev_surprise=jev_surprise_for_copy,
                    )
            if (
                logits is not None
                and (enable_calm_logit_fusion or self.calm_logit_fuser is not None)
                and memory is not None
                and hasattr(memory, "retrieve_engram_next_token_dist")
            ):
                tok_ids_m, tok_probs_m, mem_conf_m = memory.retrieve_engram_next_token_dist(
                    lookup_ids, self.vocab_size, start_pos=engram_start_pos
                )
                sem_idx = getattr(memory, "semantic_index", None)
                if (
                    not torch.is_grad_enabled()
                    and sem_idx is not None
                    and len(sem_idx) > 0
                    and hasattr(memory, "basis")
                ):
                    with torch.no_grad():
                        z_pred_final = self.jev_predictor(h)
                        q_sem = (
                            0.5 * F.normalize(z_pred_final.float(), dim=-1)
                            + 0.5 * F.normalize(h_prelude.float(), dim=-1)
                        ).to(dtype=h.dtype)
                        q_tail = q_sem[:, -32:, :] if T_seq > 32 else q_sem
                        tok_ids_s, tok_probs_s, mem_conf_s = sem_idx.retrieve_knn_next_token_dist(
                            q_tail,
                            memory.basis,
                            self.vocab_size,
                            top_k=8,
                            nprobe=4,
                            min_similarity=0.22,
                        )
                    dev_l = logits.device
                    tok_ids_s = tok_ids_s.to(dev_l)
                    tok_probs_s = tok_probs_s.to(dev_l)
                    mem_conf_s = mem_conf_s.to(dev_l)
                    if T_seq > 32:
                        pad_t = T_seq - int(q_tail.size(1))
                        k_s = int(tok_ids_s.size(-1))
                        tok_ids_s = torch.cat(
                            [torch.full((B_seq, pad_t, k_s), -1, dtype=tok_ids_s.dtype, device=dev_l), tok_ids_s],
                            dim=1,
                        )
                        tok_probs_s = torch.cat(
                            [torch.zeros((B_seq, pad_t, k_s), dtype=tok_probs_s.dtype, device=dev_l), tok_probs_s],
                            dim=1,
                        )
                        mem_conf_s = torch.cat(
                            [torch.zeros((B_seq, pad_t), dtype=mem_conf_s.dtype, device=dev_l), mem_conf_s],
                            dim=1,
                        )
                    tok_ids_m = tok_ids_m.to(dev_l)
                    tok_probs_m = tok_probs_m.to(dev_l).float() * mem_conf_m.to(dev_l).float().unsqueeze(-1)
                    tok_probs_s = tok_probs_s.float() * mem_conf_s.float().unsqueeze(-1)
                    tok_ids_m = torch.cat([tok_ids_m, tok_ids_s], dim=-1)
                    tok_probs_m = torch.cat([tok_probs_m, tok_probs_s], dim=-1)
                    c_m = mem_conf_m.to(dev_l).float()
                    c_s = mem_conf_s.float()
                    mem_conf_m = (c_m + c_s - c_m * c_s).clamp(0.0, 1.0)
                fuser = self.calm_logit_fuser or CALMMemoryLogitFuser(max_lambda=float(calm_fusion_max_lambda))
                logits, lam_t = fuser(
                    logits,
                    tok_ids_m,
                    tok_probs_m,
                    mem_conf_m,
                    jev_surprise=mean_surp,
                    max_lambda_override=(float(calm_fusion_max_lambda) if enable_calm_logit_fusion else None),
                )
                calm_fusion_lambda_mean = float(lam_t.mean().item()) if lam_t.numel() > 0 else 0.0
            if targets is not None:
                lm_loss_val = fast_cross_entropy(
                    logits,
                    targets,
                    chunk_size=int(ce_chunk_size),
                    ignore_index=int(ignore_index),
                )

        if not return_dict:
            return (logits if logits is not None else lm_loss_val), None  # type: ignore[return-value]
        # Materialize all per-loop scalar metrics in a single device-to-host transfer.
        metric_parts: list[torch.Tensor] = []
        if delta_tensors:
            metric_parts.append(torch.stack(delta_tensors))
        if surprise_tensors:
            metric_parts.append(torch.stack(surprise_tensors))
        copy_prob_is_tensor = isinstance(copy_prob_mean, torch.Tensor)
        if copy_prob_is_tensor:
            metric_parts.append(copy_prob_mean.reshape(1))
        if metric_parts:
            flat_metrics = torch.cat([p.reshape(-1).detach().float() for p in metric_parts]).to("cpu").tolist()
            pos = 0
            if delta_tensors:
                state_deltas = [float(v) for v in flat_metrics[pos : pos + len(delta_tensors)]]
                pos += len(delta_tensors)
            if surprise_tensors:
                surprise_scores = [float(v) for v in flat_metrics[pos : pos + len(surprise_tensors)]]
                pos += len(surprise_tensors)
            if copy_prob_is_tensor:
                copy_prob_mean = float(flat_metrics[pos])
        mean_surp_out = sum(surprise_scores) / max(1, len(surprise_scores)) if surprise_scores else 0.0
        if isinstance(copy_prob_mean, torch.Tensor):
            copy_prob_mean = float(copy_prob_mean.detach().mean().item())
        jev_loss_val = torch.stack(jev_losses).mean() if jev_losses else None
        out_cache = (
            {
                "offset": cache_offset + T_seq,
                "prelude": new_prelude_states,
                "loop_core": new_loop_cache,
                "coda": new_coda_states,
                "tail_ids": new_tail_ids,
                **(
                    {"copy_keys": new_copy_keys, "copy_ids": new_copy_ids}
                    if self.pointer_copy_head is not None
                    else {}
                ),
            }
            if caching
            else None
        )
        return JunkieV2Output(
            logits=logits,
            loops_used=loops_used,
            halted_early=halted_early,
            state_deltas=state_deltas,
            surprise_scores=surprise_scores,
            mean_surprise=mean_surp_out,
            jev_loss=jev_loss_val,
            jev_z_pred=last_z_pred,
            lm_loss=lm_loss_val,
            converged_hidden=h,
            coda_hidden=coda_hidden_val,
            loop_hiddens=loop_hiddens,
            prelude_hidden=h_prelude if collect_loop_hiddens else None,
            calm_margins=calm_margins,
            calm_entropies=calm_entropies,
            exit_policy=policy,
            engram_hits=int(engram_hits),
            episodic_recalls=int(episodic_recalls),
            episodic_slots_used=int(episodic_slots_used),
            calm_fusion_lambda_mean=calm_fusion_lambda_mean,
            pointer_copy_prob_mean=copy_prob_mean,
            copy_surprise=jev_surprise_for_copy if defer_lm_loss else None,
            cartridge_routes=cartridge_routes,
            past_key_values=out_cache,
        )

    def plastic_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for blk in self.loop_core:
            if isinstance(blk.ffn, MoE_FFN):
                params.extend(blk.ffn.plastic_expert_parameters())
        return params

    def logic_parameters(self) -> list[nn.Parameter]:
        plastic_ids = {id(p) for p in self.plastic_parameters()}
        return [p for p in self.parameters() if id(p) not in plastic_ids]

    def enter_plasticity_mode(self) -> None:
        """Freeze Prelude, Coda, attention, and frozen-logic experts; unfreeze ONLY plastic experts."""
        for p in self.parameters():
            p.requires_grad_(False)
        for p in self.plastic_parameters():
            p.requires_grad_(True)

    def exit_plasticity_mode(self) -> None:
        """Restore requires_grad=True across model parameters (except frozen EMA target)."""
        for p in self.parameters():
            p.requires_grad_(True)
        for p in self.ema_target.parameters():
            p.requires_grad_(False)

    def set_dense_core_only(self, enabled: bool = True) -> int:
        """Toggle dense shared-expert-only execution across all loop_core MoE blocks."""
        updated = 0
        for blk in self.loop_core:
            ffn = getattr(blk, "ffn", None)
            if isinstance(ffn, MoE_FFN):
                ffn.dense_core_only = bool(enabled)
                updated += 1
        return updated

    def enable_expert_qlora(
        self,
        rank: int = 8,
        alpha: float = 16.0,
        *,
        dtype: Optional[torch.dtype] = None,
    ) -> int:
        """Attach stacked batched QLoRA adapters across all routed SwiGLU experts in loop_core."""
        total = 0
        for blk in self.loop_core:
            ffn = getattr(blk, "ffn", None)
            if isinstance(ffn, MoE_FFN):
                total += ffn.enable_grouped_expert_lora(rank=int(rank), alpha=float(alpha), dtype=dtype)
        return total

    def expert_qlora_parameters(self) -> list[nn.Parameter]:
        """Return all grouped expert QLoRA parameters across loop_core."""
        params: list[nn.Parameter] = []
        for blk in self.loop_core:
            ffn = getattr(blk, "ffn", None)
            if isinstance(ffn, MoE_FFN):
                params.extend(ffn.grouped_expert_lora_parameters())
        return params

    def set_routed_expert_scale(self, scale: float = 1.0) -> int:
        """Scale routed MoE residual contribution relative to the shared dense core."""
        updated = 0
        for blk in self.loop_core:
            ffn = getattr(blk, "ffn", None)
            if isinstance(ffn, MoE_FFN):
                ffn.routed_expert_scale = float(scale)
                updated += 1
        return updated

    def move_dense_core_to_device(self, device: torch.device | str) -> tuple[int, int]:
        """Park routed MoE experts/routers on CPU (frozen) and move the active dense core to `device`."""
        target = torch.device(device)
        tied = (
            hasattr(self, "token_embed")
            and hasattr(self, "final_head")
            and self.token_embed.weight.data_ptr() == self.final_head.weight.data_ptr()
        )
        parked_ptrs: set[int] = set()
        for blk in self.loop_core:
            ffn = getattr(blk, "ffn", None)
            if isinstance(ffn, MoE_FFN):
                ffn.dense_core_only = True
                to_park: list[nn.Module] = [ffn.experts, ffn.router]
                if getattr(ffn, "loop_router_proj", None) is not None:
                    to_park.append(ffn.loop_router_proj)
                for sub in to_park:
                    sub.to("cpu")
                    for p in sub.parameters():
                        p.requires_grad_(False)
                        parked_ptrs.add(id(p))

        for name, mod in self.named_children():
            if name == "loop_core":
                continue
            mod.to(target)

        for blk in self.loop_core:
            for child_name, child_mod in blk.named_children():
                if child_name == "ffn" and isinstance(child_mod, MoE_FFN):
                    if getattr(child_mod, "shared", None) is not None:
                        child_mod.shared.to(target)
                else:
                    child_mod.to(target)

        for p_name, p_val in self._parameters.items():
            if p_val is not None:
                self._parameters[p_name].data = p_val.data.to(target)
        for b_name, b_val in self._buffers.items():
            if b_val is not None:
                self._buffers[b_name] = b_val.to(target)

        if tied and hasattr(self, "token_embed") and hasattr(self, "final_head"):
            self.final_head.weight = self.token_embed.weight

        seen_gpu: set[int] = set()
        seen_cpu: set[int] = set()
        gpu_params = 0
        cpu_params = 0
        for p in self.parameters():
            pid = id(p)
            if pid in parked_ptrs:
                if pid not in seen_cpu:
                    seen_cpu.add(pid)
                    cpu_params += int(p.numel())
            else:
                if pid not in seen_gpu:
                    seen_gpu.add(pid)
                    gpu_params += int(p.numel())
        return gpu_params, cpu_params

    @torch.no_grad()
    def snapshot_plastic_weights(self) -> list[torch.Tensor]:
        return [p.detach().clone() for p in self.plastic_parameters()]

    @torch.no_grad()
    def restore_plastic_weights(self, snapshot: list[torch.Tensor]) -> None:
        for p, snap in zip(self.plastic_parameters(), snapshot):
            p.data.copy_(snap.to(device=p.device, dtype=p.dtype))

    def diagnose_overload(self, *, surprise_threshold: float = 0.2) -> list[dict[str, Any]]:
        """Collect per-layer, per-expert overload diagnostics across loop_core MoE blocks."""
        reports: list[dict[str, Any]] = []
        for l_idx, blk in enumerate(self.loop_core):
            if not isinstance(blk.ffn, MoE_FFN):
                continue
            for item in blk.ffn.diagnose_expert_overload(surprise_threshold=surprise_threshold):
                reports.append({"loop_layer_idx": l_idx, **item})
        return reports

    @torch.no_grad()
    def mutate_expert_mitosis(
        self,
        layer_idx: Optional[int] = None,
        *,
        expert_idx: Optional[int] = None,
        surprise_threshold: float = 0.2,
        max_experts: int = 16,
        noise_scale: float = 1e-3,
    ) -> dict[str, Any]:
        """Trigger Expert Mitosis on the chosen (or highest-overload) loop_core MoE block."""
        if layer_idx is None or expert_idx is None:
            diags = self.diagnose_overload(surprise_threshold=surprise_threshold)
            eligible = [
                d
                for d in diags
                if isinstance(self.loop_core[d["loop_layer_idx"]].ffn, MoE_FFN)
                and self.loop_core[d["loop_layer_idx"]].ffn.num_experts < int(max_experts)
            ]
            if not eligible:
                return {"applied": False, "reason": "all_layers_at_max_experts"}
            best = max(eligible, key=lambda d: (d["overload_score"], d["rank_ratio"]))
            layer_idx = int(best["loop_layer_idx"]) if layer_idx is None else int(layer_idx)
            if expert_idx is None:
                expert_idx = int(best["expert_idx"])

        blk = self.loop_core[int(layer_idx)]
        if not isinstance(blk.ffn, MoE_FFN):
            raise TypeError(f"loop_core[{layer_idx}].ffn is not MoE_FFN")
        res = blk.ffn.split_expert(int(expert_idx), noise_scale=noise_scale, max_experts=max_experts)

        counts = [blk_i.ffn.num_experts for blk_i in self.loop_core if isinstance(blk_i.ffn, MoE_FFN)]
        p_counts = [blk_i.ffn.num_plastic_experts for blk_i in self.loop_core if isinstance(blk_i.ffn, MoE_FFN)]
        if counts and len(set(counts)) == 1:
            self.num_experts = counts[0]
            self.config.num_experts = counts[0]
        if p_counts and len(set(p_counts)) == 1:
            self.num_plastic_experts = p_counts[0]
            self.config.num_plastic_experts = p_counts[0]
        return {"applied": True, "loop_layer_idx": int(layer_idx), **res}

    @torch.no_grad()
    def mutate_promote_plastic(
        self,
        layer_idx: Optional[int] = None,
        *,
        plastic_offset: int = 0,
        spawn_fresh_plastic: bool = True,
        max_experts: int = 16,
    ) -> dict[str, Any]:
        """Promote a Plastic Expert to frozen Logic (on one or all loop_core layers)."""
        targets = (
            [self.loop_core[int(layer_idx)]]
            if layer_idx is not None
            else list(self.loop_core)
        )
        events: list[dict[str, Any]] = []
        for idx, blk in enumerate(targets):
            if not isinstance(blk.ffn, MoE_FFN) or blk.ffn.num_plastic_experts < 1:
                continue
            ev = blk.ffn.promote_plastic_expert(
                plastic_offset=plastic_offset,
                spawn_fresh_plastic=spawn_fresh_plastic,
                max_experts=max_experts,
            )
            events.append({"loop_layer_idx": (int(layer_idx) if layer_idx is not None else idx), **ev})

        counts = [blk_i.ffn.num_experts for blk_i in self.loop_core if isinstance(blk_i.ffn, MoE_FFN)]
        p_counts = [blk_i.ffn.num_plastic_experts for blk_i in self.loop_core if isinstance(blk_i.ffn, MoE_FFN)]
        if counts and len(set(counts)) == 1:
            self.num_experts = counts[0]
            self.config.num_experts = counts[0]
        if p_counts and len(set(p_counts)) == 1:
            self.num_plastic_experts = p_counts[0]
            self.config.num_plastic_experts = p_counts[0]
        return {"applied": bool(events), "events": events}

    def compute_skill_compilation_loss(
        self,
        input_ids: torch.Tensor,
        *,
        teacher_loops: int = 8,
        student_loops: int = 2,
        kl_weight: float = 0.5,
        hidden_weight: float = 0.5,
        temperature: float = 1.0,
        memory: Optional[Any] = None,
        memory_cartridge: Optional[Any] = None,
        memory_alpha: float = 0.12,
        student_uses_memory: bool = False,
        dynamic_tokenizer: Optional[Any] = None,
        compress_mode: str = "order_pool",
    ) -> dict[str, torch.Tensor]:
        """Self-distill deep System-2 / memory-augmented convergence into fast System-1 plastic loops."""
        with torch.no_grad():
            teacher_out = self.forward(
                input_ids,
                num_loops=teacher_loops,
                adaptive_halt=False,
                return_dict=True,
                update_stats=False,
                memory=memory,
                memory_cartridge=memory_cartridge,
                update_cartridge=False,
                memory_alpha=float(memory_alpha),
                dynamic_tokenizer=dynamic_tokenizer,
                compress_mode=str(compress_mode),
            )
            assert isinstance(teacher_out, JunkieV2Output)
            t_logits = teacher_out.logits.detach().float()
            t_hidden = teacher_out.converged_hidden.detach().float()

        student_out = self.forward(
            input_ids,
            num_loops=student_loops,
            adaptive_halt=False,
            return_dict=True,
            update_stats=True,
            memory=(memory if student_uses_memory else None),
            memory_cartridge=(memory_cartridge if student_uses_memory else None),
            update_cartridge=False,
            memory_alpha=float(memory_alpha),
            dynamic_tokenizer=dynamic_tokenizer,
            compress_mode=str(compress_mode),
        )
        assert isinstance(student_out, JunkieV2Output)
        s_logits = student_out.logits.float()
        s_hidden = student_out.converged_hidden.float()

        temp = max(0.1, float(temperature))
        p_teacher = F.softmax(t_logits / temp, dim=-1)
        log_p_student = F.log_softmax(s_logits / temp, dim=-1)
        kl_loss = F.kl_div(
            log_p_student.reshape(-1, s_logits.size(-1)),
            p_teacher.reshape(-1, t_logits.size(-1)),
            reduction="batchmean",
        ) * (temp * temp)

        cos_hidden = F.cosine_similarity(s_hidden, t_hidden, dim=-1, eps=1e-8)
        hidden_loss = (1.0 - cos_hidden).mean()
        total_loss = (float(kl_weight) * kl_loss) + (float(hidden_weight) * hidden_loss)
        return {
            "total_loss": total_loss,
            "kl_loss": kl_loss.detach(),
            "hidden_loss": hidden_loss.detach(),
            "student_logits": student_out.logits,
        }

    def compute_exact_params(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        # Inactive routed experts per MoE block
        inactive_per_layer = 0
        if self.loop_core and isinstance(self.loop_core[0].ffn, MoE_FFN):
            moe = self.loop_core[0].ffn
            per_exp = sum(p.numel() for p in moe.experts[0].parameters())
            inactive_experts = max(0, moe.num_experts - moe.top_k)
            inactive_per_layer = inactive_experts * per_exp
        active = total - (inactive_per_layer * len(self.loop_core))
        return int(total), int(active)

    def enable_expert_paging(
        self,
        store_dir: str,
        *,
        max_gpu_experts: int = 16,
        max_ram_experts: int = 64,
        dtype: Optional[torch.dtype] = None,
        export_if_missing: bool = True,
    ):
        """Attach a shared three-tier ``TieredMoEExpertPager`` across all MoE loop layers."""
        from pathlib import Path

        from lucid_machines.runtime.expert_pager import TieredMoEExpertPager

        store_path = Path(store_dir)
        manifest = store_path / "manifest.json"
        if export_if_missing and not manifest.is_file():
            expert_states: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
            for layer_idx, blk in enumerate(self.loop_core):
                if isinstance(blk.ffn, MoE_FFN):
                    for e_idx, exp in enumerate(blk.ffn.experts):
                        expert_states[(layer_idx, e_idx)] = {
                            k: v.detach().to(device="cpu").contiguous()
                            for k, v in exp.state_dict().items()
                        }
            if expert_states:
                TieredMoEExpertPager.save_expert_store(store_path, expert_states)

        ref_param = next((p for p in self.parameters() if p.is_floating_point()), None)
        dev = ref_param.device if ref_param is not None else torch.device("cpu")
        eff_dtype = dtype if dtype is not None else (ref_param.dtype if ref_param is not None else torch.bfloat16)
        pager = TieredMoEExpertPager(
            store_path,
            device=dev,
            max_gpu_experts=int(max_gpu_experts),
            max_ram_experts=int(max_ram_experts),
            dtype=eff_dtype,
        )
        self._expert_pager = pager
        for layer_idx, blk in enumerate(self.loop_core):
            if isinstance(blk.ffn, MoE_FFN):
                blk.ffn.attach_expert_pager(pager, layer_idx=layer_idx)
        return pager

    def disable_expert_paging(self) -> None:
        """Detach ``TieredMoEExpertPager`` from all MoE loop layers and clear caches."""
        for blk in self.loop_core:
            if isinstance(blk.ffn, MoE_FFN):
                blk.ffn.detach_expert_pager()
        if self._expert_pager is not None:
            self._expert_pager.clear()
            self._expert_pager = None

    def pager_telemetry(self) -> dict[str, int | float] | None:
        if self._expert_pager is None:
            return None
        return self._expert_pager.get_telemetry()


def adapt_state_dict_for_model(
    src_state: Mapping[str, Any],
    model: nn.Module,
) -> dict[str, Any]:
    """Adapt Junkie v2 state_dict keys and dtypes across Linear / FP8Linear / FP4Linear variants."""
    target_sd = model.state_dict()
    adapted: dict[str, Any] = {}

    for raw_k, value in src_state.items():
        k = raw_k.removeprefix("_orig_mod.")
        dst_key: Optional[str] = None
        if k in target_sd:
            dst_key = k
        elif k.endswith((".weight", ".bias")):
            stem, leaf = k.rsplit(".", 1)
            cand_to_fp4 = f"{stem}.linear.{leaf}"
            if cand_to_fp4 in target_sd:
                dst_key = cand_to_fp4
            elif stem.endswith(".linear"):
                cand_from_fp4 = f"{stem[:-len('.linear')]}.{leaf}"
                if cand_from_fp4 in target_sd:
                    dst_key = cand_from_fp4

        if dst_key is None:
            continue
        target_v = target_sd[dst_key]
        if isinstance(value, torch.Tensor) and isinstance(target_v, torch.Tensor):
            out_t = value.detach()
            if out_t.dtype != target_v.dtype:
                out_t = out_t.to(dtype=target_v.dtype)
            adapted[dst_key] = out_t
        else:
            adapted[dst_key] = value

    # Preserve Transformer Engine scaling metadata buffers (`_extra_state`) when cross-loading
    # from standard nn.Linear / FP8Linear checkpoints into te.Linear-backed FP4Linear models.
    for target_k, target_v in target_sd.items():
        if target_k not in adapted and target_k.endswith("._extra_state"):
            adapted[target_k] = target_v

    # Materialize backward-compatible defaults for scalar parameters added in later revisions.
    compat_scalar_defaults = {
        "calm_logit_fuser.surprise_threshold": 0.25,
        "calm_logit_fuser.surprise_slope": 2.5,
        "pointer_copy_head.surprise_gate_scale": 0.0,
    }
    for target_k, default_val in compat_scalar_defaults.items():
        if target_k in target_sd and target_k not in adapted:
            target_v = target_sd[target_k]
            adapted[target_k] = torch.tensor(float(default_val), dtype=target_v.dtype, device="cpu")

    return adapted

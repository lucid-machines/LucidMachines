"""Junkie v2 ("Trooper"): Sandwich Elastic Fixed-Point Looped Transformer with Split-Plasticity MoE."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import TransformerBlock
from .jev import DualSignalHaltingGate, EMALatentTargetEncoder, JEVLatentPredictor, JEVObjective
from .moe import MoE_FFN
from .norms import RMSNorm, StepConditionedRMSNorm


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

    logits: torch.Tensor
    loops_used: int
    halted_early: bool
    state_deltas: list[float] = field(default_factory=list)
    surprise_scores: list[float] = field(default_factory=list)
    mean_surprise: float = 0.0
    jev_loss: Optional[torch.Tensor] = None
    converged_hidden: Optional[torch.Tensor] = None
    loop_hiddens: list[torch.Tensor] = field(default_factory=list)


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
                    num_plastic_experts=config.num_plastic_experts,
                    factored_plastic_routing=config.factored_plastic_routing,
                    loop_step_conditioning=config.loop_step_conditioning,
                )
                for i in range(config.num_loop_layers)
            ]
        )
        self.loop_step_norms = nn.ModuleList(
            [StepConditionedRMSNorm(self.hidden_dim) for _ in range(config.num_loop_layers)]
        )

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
                )
                for i in range(config.num_coda_layers)
            ]
        )

        # Curriculum-friendly recurrent gate (initialized closed=0 so step 0 starts as clean base pass)
        self.recurrent_gate = nn.Parameter(torch.zeros(1))
        self.input_inject_scale = nn.Parameter(torch.tensor(0.25))

        # Dual halting & JEV latent surprise predictor
        self.jev_predictor = JEVLatentPredictor(self.hidden_dim, normalize_output=True, use_residual=True)
        self.jev_objective = JEVObjective(lambda_stp=0.5, lambda_cov=0.04, stp_mode="euclidean")
        self.ema_target = EMALatentTargetEncoder(self.hidden_dim)
        self.halting_gate = DualSignalHaltingGate(
            self.hidden_dim,
            delta_threshold=config.delta_threshold,
            surprise_threshold=config.surprise_threshold,
            predictor=self.jev_predictor,
        )

        self.final_norm = RMSNorm(self.hidden_dim)
        self.final_head = nn.Linear(self.hidden_dim, self.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.token_embed.weight = self.final_head.weight
        # Re-apply identity & zero inits after apply(_init_weights)
        with torch.no_grad():
            nn.init.eye_(self.ema_target.proj.weight)
            self.recurrent_gate.zero_()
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

    def enable_gradient_checkpointing(self, enabled: bool = True, mode: str = "full") -> None:
        """Toggle activation checkpointing across Prelude, Loop Core, and Coda blocks."""
        for blk in (*self.prelude, *self.loop_core, *self.coda):
            blk._use_gradient_checkpointing = bool(enabled)
            blk._grad_ckpt_mode = str(mode)

    def _run_loop_pass(
        self,
        h_curr: torch.Tensor,
        h_prelude: torch.Tensor,
        *,
        t_step: int,
        total_loops: int,
        prev_delta: float,
        update_stats: bool,
        surprise_bonus: float,
    ) -> torch.Tensor:
        t_norm = float(t_step) / max(1.0, float(total_loops))
        inv_T = 1.0 / max(1.0, float(total_loops))
        h = h_curr
        if t_step > 1:
            inj = torch.tanh(self.input_inject_scale)
            h = h + inj.to(h.dtype) * h_prelude

        loop_ctx = (t_norm, min(2.0, max(0.0, float(prev_delta))))
        for blk, step_norm in zip(self.loop_core, self.loop_step_norms):
            h_in = step_norm(h, t_norm=t_norm, inv_T=inv_T)
            h_blk, _, _ = blk(
                h_in,
                return_exit=False,
                cache=None,
                update_stats=update_stats,
                loop_context=loop_ctx,
                surprise_bonus=surprise_bonus,
            )
            h = h_blk

        alpha = float(self.config.damping_alpha)
        if t_step == 1:
            gate = 1.0
        else:
            gate = torch.sigmoid(self.recurrent_gate).to(h.dtype)
        damped = alpha * h + (1.0 - alpha) * h_curr
        if isinstance(gate, float):
            return damped
        return h_curr + gate * (damped - h_curr)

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
    ) -> JunkieV2Output | tuple[torch.Tensor, None]:
        T_loops = max(1, min(int(self.config.max_loops), int(num_loops or self.config.default_loops)))
        x = self.token_embed(input_ids)
        for blk in self.prelude:
            x, _, _ = blk(x, return_exit=False, cache=None, update_stats=update_stats)
        h_prelude = x

        h = h_prelude
        state_deltas: list[float] = []
        surprise_scores: list[float] = []
        loop_hiddens: list[torch.Tensor] = []
        halted_early = False
        loops_used = 0
        prev_delta = 1.0
        jev_losses: list[torch.Tensor] = []

        for t_idx in range(1, T_loops + 1):
            h_prev = h
            h = self._run_loop_pass(
                h_prev,
                h_prelude,
                t_step=t_idx,
                total_loops=T_loops,
                prev_delta=prev_delta,
                update_stats=update_stats,
                surprise_bonus=surprise_bonus,
            )
            loops_used = t_idx
            if collect_loop_hiddens:
                loop_hiddens.append(h)

            if compute_jev_loss:
                z_pred = self.jev_predictor(h_prev)
                z_tgt = self.ema_target.encode(h)
                jev_losses.append(self.jev_objective(z_pred, z_tgt))

            should_halt, rel_delta, surprise = self.halting_gate.evaluate(h_prev, h, self.ema_target)
            d_val = float(rel_delta.mean().item())
            s_val = float(surprise.mean().item())
            state_deltas.append(d_val)
            surprise_scores.append(s_val)
            prev_delta = d_val

            if self.training and update_stats:
                self.ema_target.update_from(self.final_norm if hasattr(self.final_norm, "weight") else None)

            if adaptive_halt and t_idx >= int(self.config.min_loops) and bool(should_halt.all().item()):
                halted_early = t_idx < T_loops
                break

        h_out = h
        for blk in self.coda:
            h_out, _, _ = blk(h_out, return_exit=False, cache=None, update_stats=update_stats)

        logits = self.final_head(self.final_norm(h_out))

        if not return_dict:
            return logits, None

        mean_surp = sum(surprise_scores) / max(1, len(surprise_scores))
        jev_loss_val = torch.stack(jev_losses).mean() if jev_losses else None
        return JunkieV2Output(
            logits=logits,
            loops_used=loops_used,
            halted_early=halted_early,
            state_deltas=state_deltas,
            surprise_scores=surprise_scores,
            mean_surprise=mean_surp,
            jev_loss=jev_loss_val,
            converged_hidden=h,
            loop_hiddens=loop_hiddens,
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

    @torch.no_grad()
    def snapshot_plastic_weights(self) -> list[torch.Tensor]:
        return [p.detach().clone() for p in self.plastic_parameters()]

    @torch.no_grad()
    def restore_plastic_weights(self, snapshot: list[torch.Tensor]) -> None:
        for p, snap in zip(self.plastic_parameters(), snapshot):
            p.data.copy_(snap.to(device=p.device, dtype=p.dtype))

    def compute_skill_compilation_loss(
        self,
        input_ids: torch.Tensor,
        *,
        teacher_loops: int = 8,
        student_loops: int = 2,
        kl_weight: float = 0.5,
        hidden_weight: float = 0.5,
        temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Self-distill deep System-2 loop convergence (T=8) into fast System-1 loops (T=2)."""
        with torch.no_grad():
            teacher_out = self.forward(
                input_ids,
                num_loops=teacher_loops,
                adaptive_halt=False,
                return_dict=True,
                update_stats=False,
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

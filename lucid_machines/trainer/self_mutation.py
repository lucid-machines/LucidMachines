"""Verifier-Gated Evolutionary Self-Mutation Engine (JEV+CALM Prescreen + Orthogonal Plasticity + Structural Mitosis)."""

from __future__ import annotations

import contextlib
import copy
import gc
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch

from lucid_machines.model.junkie_v2 import JunkieV2Transformer
from lucid_machines.model.moe import MoE_FFN
from lucid_machines.optim.centroid import CentroidSteerOptimizer
from lucid_machines.trainer.junkie_evolution import SleepConsolidationEngine, VerifiedReplayBuffer


@dataclass
class MutationCandidateResult:
    candidate_id: str
    kind: str  # "orthogonal_es" | "centroid_sleep" | "expert_mitosis" | "plastic_promotion"
    prescreen_passed: bool
    prescreen_reason: str
    jev_loss: float = 0.0
    mean_surprise: float = 0.0
    calm_margin: float = 0.0
    calm_entropy: float = 1.0
    hidden_std: float = 0.0
    verifier_pass_rate: Optional[float] = None
    prog_loss: Optional[float] = None
    anchor_loss: Optional[float] = None
    anchor_delta: Optional[float] = None
    fitness: Optional[float] = None
    accepted: bool = False
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvolutionGenerationReport:
    generation: int
    parent_fitness: float
    parent_anchor_loss: float
    parent_pass_rate: float
    parent_prog_loss: float
    best_fitness: float
    accepted: bool
    accepted_kind: Optional[str]
    candidates: list[dict[str, Any]]
    timestamp: float


class SelfMutationEngine:
    """Proposes plastic & structural mutations, prescreens via JEV+CALM, and selects via objective verifiers."""

    def __init__(
        self,
        model: JunkieV2Transformer,
        replay_buffer: VerifiedReplayBuffer,
        encode_fn: Callable[[list[dict[str, Any]]], tuple[torch.Tensor, torch.Tensor]],
        anchor_eval_fn: Callable[[], float],
        verifier_eval_fn: Callable[[], dict[str, Any]],
        probe_input_ids: torch.Tensor,
        *,
        max_forgetting_tol: float = 0.05,
        ledger_path: Optional[Path] = None,
        device: Optional[torch.device] = None,
        memory: Optional[Any] = None,
        memory_cartridge: Optional[Any] = None,
        memory_alpha: float = 0.12,
        dynamic_tokenizer: Optional[Any] = None,
        compress_mode: str = "order_pool",
    ) -> None:
        self.model = model
        self.replay_buffer = replay_buffer
        self.encode_fn = encode_fn
        self.anchor_eval_fn = anchor_eval_fn
        self.verifier_eval_fn = verifier_eval_fn
        self.probe_input_ids = probe_input_ids
        self.max_forgetting_tol = float(max_forgetting_tol)
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        self.device = device or next(model.parameters()).device
        self.memory = memory
        self.memory_cartridge = memory_cartridge
        self.memory_alpha = float(memory_alpha)
        self.dynamic_tokenizer = dynamic_tokenizer
        self.compress_mode = str(compress_mode)

    @staticmethod
    def compute_fitness(pass_rate: float, prog_loss: float, anchor_delta: float) -> float:
        return float(pass_rate) - 0.15 * float(prog_loss) - 2.0 * max(0.0, float(anchor_delta))

    @torch.no_grad()
    def prescreen_candidate(self, parent_jev_loss: Optional[float] = None) -> tuple[bool, str, dict[str, float]]:
        """Fast JEV+CALM collapse/divergence screen before running expensive objective verifiers."""
        was_training = self.model.training
        self.model.eval()
        try:
            probe = self.probe_input_ids.to(self.device)
            loops = min(4, max(1, int(self.model.config.default_loops)))
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if self.device.type == "cuda"
                else contextlib.nullcontext()
            )
            with amp_ctx:
                out = self.model(
                    probe,
                    num_loops=loops,
                    adaptive_halt=False,
                    return_dict=True,
                    update_stats=False,
                    compute_jev_loss=True,
                    memory=self.memory,
                    memory_cartridge=self.memory_cartridge,
                    update_cartridge=False,
                    memory_alpha=self.memory_alpha,
                    dynamic_tokenizer=self.dynamic_tokenizer,
                    compress_mode=self.compress_mode,
                )
            if not torch.isfinite(out.logits).all():
                return False, "nonfinite_logits", {"jev_loss": 999.0, "hidden_std": 0.0, "calm_entropy": 1.0}

            jev_val = float(out.jev_loss.item()) if out.jev_loss is not None else 0.0
            if not math.isfinite(jev_val):
                return False, "nonfinite_jev", {"jev_loss": 999.0, "hidden_std": 0.0, "calm_entropy": 1.0}

            h_std = (
                float(out.converged_hidden.float().std().item())
                if out.converged_hidden is not None and out.converged_hidden.numel() > 1
                else 1.0
            )
            c_margin, c_ent = self.model.halting_gate.evaluate_calm_logits(out.logits)
            margin_val = float(c_margin.mean().item())
            ent_val = float(c_ent.mean().item())
            surp_val = float(out.mean_surprise)

            if h_std < 1e-3:
                return False, "representation_collapse", {
                    "jev_loss": jev_val,
                    "mean_surprise": surp_val,
                    "calm_margin": margin_val,
                    "calm_entropy": ent_val,
                    "hidden_std": h_std,
                }
            if ent_val > 0.9999:
                return False, "uniform_entropy_collapse", {
                    "jev_loss": jev_val,
                    "mean_surprise": surp_val,
                    "calm_margin": margin_val,
                    "calm_entropy": ent_val,
                    "hidden_std": h_std,
                }
            if parent_jev_loss is not None and jev_val > max(5.0, float(parent_jev_loss) * 2.5 + 1.0):
                return False, "jev_divergence", {
                    "jev_loss": jev_val,
                    "mean_surprise": surp_val,
                    "calm_margin": margin_val,
                    "calm_entropy": ent_val,
                    "hidden_std": h_std,
                }

            return True, "ok", {
                "jev_loss": jev_val,
                "mean_surprise": surp_val,
                "calm_margin": margin_val,
                "calm_entropy": ent_val,
                "hidden_std": h_std,
            }
        finally:
            self.model.train(was_training)

    @torch.no_grad()
    def _apply_orthogonal_plastic_mutation(self, *, noise_scale: float = 5e-3, seed: int = 0) -> None:
        """Perturb ONLY plastic experts along the orthogonal complement of learned activation subspaces."""
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1001)
        for blk in self.model.loop_core:
            ffn = blk.ffn
            if not isinstance(ffn, MoE_FFN):
                continue
            for exp_idx in range(ffn.num_logic_experts, ffn.num_experts):
                exp = ffn.experts[exp_idx]
                w0 = getattr(exp[0], "weight", None)
                if w0 is not None and w0.ndim == 2:
                    delta = torch.randn(w0.shape, generator=gen, dtype=torch.float32).to(device=w0.device)
                    q_in = ffn.last_input_subspace[exp_idx].float().to(device=w0.device)
                    if float(q_in.norm().item()) > 1e-6:
                        delta = delta - (delta @ q_in) @ q_in.T
                    w0.data.add_((delta * float(noise_scale)).to(dtype=w0.dtype))

                w2 = getattr(exp[2], "weight", None)
                if w2 is not None and w2.ndim == 2:
                    delta2 = torch.randn(w2.shape, generator=gen, dtype=torch.float32).to(device=w2.device)
                    q_hid = ffn.last_hidden_subspace[exp_idx].float().to(device=w2.device)
                    if float(q_hid.norm().item()) > 1e-6:
                        delta2 = delta2 - (delta2 @ q_hid) @ q_hid.T
                    w2.data.add_((delta2 * float(noise_scale)).to(dtype=w2.dtype))

    def _snapshot_loop_topology(self) -> tuple[Any, int, int, dict[str, Any]]:
        if self.device.type == "cuda":
            self.model.loop_core.to("cpu")
            torch.cuda.empty_cache()
            try:
                snap_cpu = copy.deepcopy(self.model.loop_core)
            finally:
                self.model.loop_core.to(self.device)
        else:
            snap_cpu = copy.deepcopy(self.model.loop_core)
        return (
            snap_cpu,
            int(self.model.num_experts),
            int(self.model.num_plastic_experts),
            dict(self.model.config.__dict__),
        )

    def _restore_loop_topology(self, snap: tuple[Any, int, int, dict[str, Any]]) -> None:
        loop_core_snap, n_exp, n_plas, cfg_dict = snap
        restored = copy.deepcopy(loop_core_snap)
        if self.device.type == "cuda":
            self.model.loop_core = None  # type: ignore[assignment]
            gc.collect()
            torch.cuda.empty_cache()
            self.model.loop_core = restored.to(self.device)
        else:
            self.model.loop_core = restored
        self.model.num_experts = int(n_exp)
        self.model.num_plastic_experts = int(n_plas)
        for k, v in cfg_dict.items():
            if hasattr(self.model.config, k):
                setattr(self.model.config, k, v)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def run_generation(
        self,
        generation: int = 1,
        *,
        population_size: int = 4,
        top_k_verify: int = 2,
        sleep_steps: int = 2,
        sleep_batch_size: int = 2,
        es_noise_scale: float = 5e-3,
        min_improvement: float = 1e-4,
        enable_mitosis: bool = False,
        enable_promotion: bool = False,
        mitosis_surprise_threshold: float = 0.2,
        promotion_pass_threshold: float = 0.7,
        max_experts: int = 16,
    ) -> EvolutionGenerationReport:
        """Execute one predictor-prescreened, verifier-selected evolution generation."""
        _, _, parent_ps = self.prescreen_candidate(parent_jev_loss=None)
        parent_jev = float(parent_ps.get("jev_loss", 1.0))
        parent_anchor = float(self.anchor_eval_fn())
        parent_v = self.verifier_eval_fn()
        parent_pass = float(parent_v.get("pass_rate", 0.0))
        parent_prog = float(parent_v.get("prog_loss", 10.0))
        parent_fitness = self.compute_fitness(parent_pass, parent_prog, 0.0)

        results: list[MutationCandidateResult] = []
        verified_snapshots: list[tuple[MutationCandidateResult, str, Any]] = []

        # Track best weight-only vs structural candidates
        parent_plastic = self.model.snapshot_plastic_weights()
        buf_stats = self.replay_buffer.stats()
        has_replay = int(buf_stats.get("total_entries", 0)) > 0

        # 1. Plastic-weight candidates (Orthogonal ES + CentroidSteer Sleep Recipes)
        prescreened_plastic: list[tuple[float, MutationCandidateResult, list[torch.Tensor]]] = []
        for idx in range(max(1, int(population_size))):
            self.model.restore_plastic_weights(parent_plastic)
            use_sleep = has_replay and (idx % 2 == 1)
            cid = f"gen{generation}_cand{idx}"
            if use_sleep:
                kind = "centroid_sleep"
                eff_steps = max(1, int(sleep_steps))
                if eff_steps >= 16:
                    sleep_lr = 3e-4 if idx == 1 else 1.5e-4
                else:
                    sleep_lr = 5e-4 if idx == 1 else 2e-4
                sleep_steer = 0.35 if idx == 1 else 0.5
                opt = CentroidSteerOptimizer(
                    self.model,
                    lr=sleep_lr,
                    expert_lr=sleep_lr,
                    rank=min(32, max(4, self.model.hidden_dim // 4)),
                    steer_scale=sleep_steer,
                    use_muon=True,
                    surprise_orth_blend=True,
                    use_triangular_core=True,
                    transport_drift_clip=1.0,
                    use_8bit_base=(self.device.type == "cuda"),
                )
                s_engine = SleepConsolidationEngine(
                    self.model,
                    opt,
                    self.replay_buffer,
                    max_forgetting_tol=self.max_forgetting_tol,
                    metric_mode="loss",
                )
                s_res = s_engine.consolidate(
                    self.encode_fn,
                    steps=eff_steps,
                    batch_size=max(1, int(sleep_batch_size)),
                    compile_from_loops=min(4, self.model.config.max_loops),
                    compile_to_loops=2,
                    anchor_eval_fn=None,
                    device=self.device,
                    memory=self.memory,
                    memory_cartridge=self.memory_cartridge,
                    memory_alpha=self.memory_alpha,
                    dynamic_tokenizer=self.dynamic_tokenizer,
                    compress_mode=self.compress_mode,
                )
                details = {"sleep_steps": s_res["steps_run"], "final_loss": s_res["final_loss"], "steer_scale": sleep_steer}
                del opt, s_engine
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                kind = "orthogonal_es"
                scale = float(es_noise_scale) * (0.5 + 0.5 * idx)
                self._apply_orthogonal_plastic_mutation(noise_scale=scale, seed=generation * 100 + idx)
                details = {"noise_scale": round(scale, 6)}

            ok_ps, reason_ps, ps_metrics = self.prescreen_candidate(parent_jev_loss=parent_jev)
            cand_res = MutationCandidateResult(
                candidate_id=cid,
                kind=kind,
                prescreen_passed=ok_ps,
                prescreen_reason=reason_ps,
                jev_loss=round(float(ps_metrics.get("jev_loss", 0.0)), 4),
                mean_surprise=round(float(ps_metrics.get("mean_surprise", 0.0)), 5),
                calm_margin=round(float(ps_metrics.get("calm_margin", 0.0)), 4),
                calm_entropy=round(float(ps_metrics.get("calm_entropy", 1.0)), 4),
                hidden_std=round(float(ps_metrics.get("hidden_std", 0.0)), 4),
                details=details,
            )
            results.append(cand_res)
            if ok_ps:
                ps_rank = float(ps_metrics.get("calm_margin", 0.0)) - float(ps_metrics.get("jev_loss", 0.0))
                prescreened_plastic.append((ps_rank, cand_res, self.model.snapshot_plastic_weights()))

        self.model.restore_plastic_weights(parent_plastic)

        # Verify top K prescreened plastic candidates via objective verifiers + anchor holdout
        prescreened_plastic.sort(key=lambda t: t[0], reverse=True)
        for _, cand_res, snap in prescreened_plastic[: max(1, int(top_k_verify))]:
            self.model.restore_plastic_weights(snap)
            c_anchor = float(self.anchor_eval_fn())
            anchor_delta = c_anchor - parent_anchor
            c_ver = self.verifier_eval_fn()
            c_pass = float(c_ver.get("pass_rate", 0.0))
            c_prog = float(c_ver.get("prog_loss", 10.0))
            cand_res.anchor_loss = round(c_anchor, 4)
            cand_res.anchor_delta = round(anchor_delta, 4)
            cand_res.verifier_pass_rate = round(c_pass, 4)
            cand_res.prog_loss = round(c_prog, 4)
            if anchor_delta > self.max_forgetting_tol:
                cand_res.prescreen_reason = f"anchor_forgetting_exceeded({anchor_delta:+.4f})"
                cand_res.fitness = round(self.compute_fitness(c_pass, c_prog, anchor_delta) - 10.0, 4)
            else:
                cand_res.fitness = round(self.compute_fitness(c_pass, c_prog, anchor_delta), 4)
            verified_snapshots.append((cand_res, "plastic", snap))

        self.model.restore_plastic_weights(parent_plastic)

        # 2. Optional Structural Mitosis / Plastic-to-Logic Promotion Candidates
        if enable_mitosis and self.model.num_experts < int(max_experts):
            diags = self.model.diagnose_overload(surprise_threshold=mitosis_surprise_threshold)
            overloaded = [d for d in diags if d["surprise_ema"] >= mitosis_surprise_threshold] or diags
            if overloaded:
                topo_snap = self._snapshot_loop_topology()
                m_res = self.model.mutate_expert_mitosis(
                    surprise_threshold=mitosis_surprise_threshold,
                    max_experts=max_experts,
                )
                if m_res.get("applied"):
                    ok_ps, reason_ps, ps_metrics = self.prescreen_candidate(parent_jev_loss=parent_jev)
                    c_res = MutationCandidateResult(
                        candidate_id=f"gen{generation}_mitosis",
                        kind="expert_mitosis",
                        prescreen_passed=ok_ps,
                        prescreen_reason=reason_ps,
                        jev_loss=round(float(ps_metrics.get("jev_loss", 0.0)), 4),
                        mean_surprise=round(float(ps_metrics.get("mean_surprise", 0.0)), 5),
                        calm_margin=round(float(ps_metrics.get("calm_margin", 0.0)), 4),
                        calm_entropy=round(float(ps_metrics.get("calm_entropy", 1.0)), 4),
                        hidden_std=round(float(ps_metrics.get("hidden_std", 0.0)), 4),
                        details=m_res,
                    )
                    if ok_ps:
                        c_anchor = float(self.anchor_eval_fn())
                        a_delta = c_anchor - parent_anchor
                        c_ver = self.verifier_eval_fn()
                        c_pass = float(c_ver.get("pass_rate", 0.0))
                        c_prog = float(c_ver.get("prog_loss", 10.0))
                        c_res.anchor_loss = round(c_anchor, 4)
                        c_res.anchor_delta = round(a_delta, 4)
                        c_res.verifier_pass_rate = round(c_pass, 4)
                        c_res.prog_loss = round(c_prog, 4)
                        c_res.fitness = round(
                            self.compute_fitness(c_pass, c_prog, a_delta)
                            - (10.0 if a_delta > self.max_forgetting_tol else 0.0),
                            4,
                        )
                        verified_snapshots.append((c_res, "topology", self._snapshot_loop_topology()))
                    results.append(c_res)
                self._restore_loop_topology(topo_snap)

        if enable_promotion and parent_pass >= float(promotion_pass_threshold) and self.model.num_plastic_experts >= 1:
            topo_snap = self._snapshot_loop_topology()
            p_res = self.model.mutate_promote_plastic(spawn_fresh_plastic=True, max_experts=max_experts)
            if p_res.get("applied"):
                ok_ps, reason_ps, ps_metrics = self.prescreen_candidate(parent_jev_loss=parent_jev)
                c_res = MutationCandidateResult(
                    candidate_id=f"gen{generation}_promote",
                    kind="plastic_promotion",
                    prescreen_passed=ok_ps,
                    prescreen_reason=reason_ps,
                    jev_loss=round(float(ps_metrics.get("jev_loss", 0.0)), 4),
                    mean_surprise=round(float(ps_metrics.get("mean_surprise", 0.0)), 5),
                    calm_margin=round(float(ps_metrics.get("calm_margin", 0.0)), 4),
                    calm_entropy=round(float(ps_metrics.get("calm_entropy", 1.0)), 4),
                    hidden_std=round(float(ps_metrics.get("hidden_std", 0.0)), 4),
                    details=p_res,
                )
                if ok_ps:
                    c_anchor = float(self.anchor_eval_fn())
                    a_delta = c_anchor - parent_anchor
                    c_ver = self.verifier_eval_fn()
                    c_pass = float(c_ver.get("pass_rate", 0.0))
                    c_prog = float(c_ver.get("prog_loss", 10.0))
                    c_res.anchor_loss = round(c_anchor, 4)
                    c_res.anchor_delta = round(a_delta, 4)
                    c_res.verifier_pass_rate = round(c_pass, 4)
                    c_res.prog_loss = round(c_prog, 4)
                    c_res.fitness = round(
                        self.compute_fitness(c_pass, c_prog, a_delta)
                        - (10.0 if a_delta > self.max_forgetting_tol else 0.0),
                        4,
                    )
                    verified_snapshots.append((c_res, "topology", self._snapshot_loop_topology()))
                results.append(c_res)
            self._restore_loop_topology(topo_snap)

        # 3. Objective Selection & Survival Filter
        eligible = [
            (cand_res, kind_tag, snap)
            for cand_res, kind_tag, snap in verified_snapshots
            if cand_res.fitness is not None
            and cand_res.anchor_delta is not None
            and cand_res.anchor_delta <= self.max_forgetting_tol
        ]
        accepted = False
        accepted_kind: Optional[str] = None
        best_fitness = parent_fitness

        if eligible:
            winner_res, winner_tag, winner_snap = max(eligible, key=lambda item: float(item[0].fitness or -1e9))
            if float(winner_res.fitness or -1e9) > parent_fitness + float(min_improvement):
                if winner_tag == "plastic":
                    self.model.restore_plastic_weights(winner_snap)
                else:
                    self._restore_loop_topology(winner_snap)
                winner_res.accepted = True
                accepted = True
                accepted_kind = winner_res.kind
                best_fitness = float(winner_res.fitness or parent_fitness)

        report = EvolutionGenerationReport(
            generation=int(generation),
            parent_fitness=round(parent_fitness, 4),
            parent_anchor_loss=round(parent_anchor, 4),
            parent_pass_rate=round(parent_pass, 4),
            parent_prog_loss=round(parent_prog, 4),
            best_fitness=round(best_fitness, 4),
            accepted=accepted,
            accepted_kind=accepted_kind,
            candidates=[c.__dict__ for c in results],
            timestamp=time.time(),
        )
        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.ledger_path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(report.__dict__, default=str) + "\n")
        return report


__all__ = [
    "MutationCandidateResult",
    "EvolutionGenerationReport",
    "SelfMutationEngine",
]

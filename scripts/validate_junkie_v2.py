"""Two-Track Local RTX 5070 / CPU Validation Script for Junkie v2 ("Trooper").

Track A: Split-Plasticity MoE + Surprise-Modulated CentroidSteer vs. Dense AdamW Continual Learning.
Track B: Elastic Fixed-Point Loops (T=1..6), JEV Dual Halting, VerifiedReplayBuffer, and Sleep Consolidation.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer
from lucid_machines.optim.centroid import CentroidSteerOptimizer
from lucid_machines.trainer.junkie_evolution import (
    ProgrammaticTaskGenerator,
    SleepConsolidationEngine,
    VerifiedReplayBuffer,
)


def _byte_encode_batch(
    pairs: list[tuple[str, str]],
    *,
    vocab_size: int = 512,
    seq_len: int = 48,
) -> tuple[torch.Tensor, torch.Tensor]:
    input_rows: list[list[int]] = []
    label_rows: list[list[int]] = []
    for prompt, target in pairs:
        p_bytes = [min(vocab_size - 2, b + 4) for b in prompt.encode("utf-8", errors="replace")][: seq_len - 8]
        t_bytes = [min(vocab_size - 2, b + 4) for b in target.encode("utf-8", errors="replace")][:8]
        full = (p_bytes + [2] + t_bytes)[: seq_len + 1]
        while len(full) < seq_len + 1:
            full.append(0)
        inp = full[:-1]
        lbl = full[1:]
        p_len = min(len(p_bytes), seq_len)
        masked_lbl = [(-100 if (idx < p_len or tok == 0) else tok) for idx, tok in enumerate(lbl)]
        input_rows.append(inp)
        label_rows.append(masked_lbl)
    return torch.tensor(input_rows, dtype=torch.long), torch.tensor(label_rows, dtype=torch.long)


@torch.no_grad()
def _eval_loss(model: JunkieV2Transformer, inp: torch.Tensor, lbl: torch.Tensor, *, num_loops: int = 2) -> float:
    was_training = model.training
    model.eval()
    try:
        out = model(inp, num_loops=num_loops, adaptive_halt=False, return_dict=True, update_stats=False)
        loss = F.cross_entropy(out.logits.reshape(-1, out.logits.size(-1)), lbl.reshape(-1), ignore_index=-100)
        return round(float(loss.item()), 4)
    finally:
        model.train(was_training)


def run_track_a(device: torch.device, steps: int = 6) -> dict[str, Any]:
    torch.manual_seed(7)
    cfg = JunkieV2Config(
        vocab_size=512,
        hidden_dim=128,
        num_heads=4,
        head_dim=32,
        num_prelude_layers=1,
        num_loop_layers=2,
        num_coda_layers=1,
        num_experts=4,
        num_plastic_experts=1,
        top_k_experts=2,
        expert_hidden_multiplier=2,
        default_loops=2,
        max_loops=6,
    )
    gen = ProgrammaticTaskGenerator(seed=101)
    t1_samples = gen.generate_batch("modular_chain", 8, difficulty=2)
    t2_samples = gen.generate_batch("graph_shortest_path", 8, difficulty=2)
    t1_inp, t1_lbl = _byte_encode_batch([(s.prompt, s.target) for s in t1_samples], vocab_size=cfg.vocab_size)
    t2_inp, t2_lbl = _byte_encode_batch([(s.prompt, s.target) for s in t2_samples], vocab_size=cfg.vocab_size)
    t1_inp, t1_lbl = t1_inp.to(device), t1_lbl.to(device)
    t2_inp, t2_lbl = t2_inp.to(device), t2_lbl.to(device)

    base_model = JunkieV2Transformer(cfg).to(device)
    base_model.set_recurrent_gate_value(0.5)
    base_opt = torch.optim.AdamW(base_model.parameters(), lr=1e-3)
    base_model.train()
    for _ in range(max(2, steps)):
        base_opt.zero_grad()
        out = base_model(t1_inp, num_loops=2, return_dict=True)
        loss = F.cross_entropy(out.logits.reshape(-1, cfg.vocab_size), t1_lbl.reshape(-1), ignore_index=-100)
        loss.backward()
        base_opt.step()

    # Clone into Split-Plasticity + CentroidSteer model vs Dense AdamW baseline
    plastic_model = copy.deepcopy(base_model).to(device)
    dense_model = copy.deepcopy(base_model).to(device)

    t1_pre = _eval_loss(plastic_model, t1_inp, t1_lbl, num_loops=2)
    t2_pre = _eval_loss(plastic_model, t2_inp, t2_lbl, num_loops=2)

    plastic_model.enter_plasticity_mode()
    cs_opt = CentroidSteerOptimizer(
        plastic_model,
        lr=1e-3,
        expert_lr=2e-3,
        rank=16,
        steer_scale=0.35,
        surprise_orth_blend=True,
    )
    cs_opt.set_surprise_level(0.85)
    plastic_model.train()
    for _ in range(max(2, steps)):
        cs_opt.zero_grad()
        out = plastic_model(t2_inp, num_loops=2, return_dict=True, surprise_bonus=0.25)
        loss = F.cross_entropy(out.logits.reshape(-1, cfg.vocab_size), t2_lbl.reshape(-1), ignore_index=-100)
        loss.backward()
        cs_opt.step()
    plastic_model.exit_plasticity_mode()

    dense_opt = torch.optim.AdamW(dense_model.parameters(), lr=1e-3)
    dense_model.train()
    for _ in range(max(2, steps)):
        dense_opt.zero_grad()
        out = dense_model(t2_inp, num_loops=2, return_dict=True)
        loss = F.cross_entropy(out.logits.reshape(-1, cfg.vocab_size), t2_lbl.reshape(-1), ignore_index=-100)
        loss.backward()
        dense_opt.step()

    cs_t1_post = _eval_loss(plastic_model, t1_inp, t1_lbl, num_loops=2)
    cs_t2_post = _eval_loss(plastic_model, t2_inp, t2_lbl, num_loops=2)
    dn_t1_post = _eval_loss(dense_model, t1_inp, t1_lbl, num_loops=2)
    dn_t2_post = _eval_loss(dense_model, t2_inp, t2_lbl, num_loops=2)

    return {
        "track": "A_split_plasticity_centroid_steer",
        "device": str(device),
        "t1_pre_loss": t1_pre,
        "t2_pre_loss": t2_pre,
        "centroid_steer": {
            "t1_post_loss": cs_t1_post,
            "t2_post_loss": cs_t2_post,
            "t1_forgetting_delta": round(cs_t1_post - t1_pre, 4),
            "t2_adaptation_gain": round(t2_pre - cs_t2_post, 4),
        },
        "dense_adamw": {
            "t1_post_loss": dn_t1_post,
            "t2_post_loss": dn_t2_post,
            "t1_forgetting_delta": round(dn_t1_post - t1_pre, 4),
            "t2_adaptation_gain": round(t2_pre - dn_t2_post, 4),
        },
    }


def run_track_b(device: torch.device, steps: int = 6) -> dict[str, Any]:
    torch.manual_seed(17)
    cfg = JunkieV2Config(
        vocab_size=512,
        hidden_dim=128,
        num_heads=4,
        head_dim=32,
        num_prelude_layers=1,
        num_loop_layers=2,
        num_coda_layers=1,
        num_experts=4,
        num_plastic_experts=1,
        top_k_experts=2,
        expert_hidden_multiplier=2,
        default_loops=4,
        min_loops=1,
        max_loops=8,
    )
    model = JunkieV2Transformer(cfg).to(device)
    model.set_recurrent_gate_value(0.5)
    gen = ProgrammaticTaskGenerator(seed=202)
    trace_samples = gen.generate_batch("python_trace", 6, difficulty=2)
    anchor_samples = gen.generate_batch("modular_chain", 4, difficulty=1)

    sample_inp, sample_lbl = _byte_encode_batch([(s.prompt, s.target) for s in trace_samples], vocab_size=cfg.vocab_size)
    sample_inp, sample_lbl = sample_inp.to(device), sample_lbl.to(device)

    loop_sweep: dict[str, Any] = {}
    for t_loops in (1, 2, 4, 6):
        out = model(sample_inp, num_loops=t_loops, adaptive_halt=False, return_dict=True, compute_jev_loss=True)
        loop_sweep[f"T={t_loops}"] = {
            "loops_used": out.loops_used,
            "final_delta": round(out.state_deltas[-1], 5) if out.state_deltas else 0.0,
            "mean_surprise": round(out.mean_surprise, 5),
            "jev_loss": round(float(out.jev_loss.item()), 4) if out.jev_loss is not None else 0.0,
        }

    with tempfile.TemporaryDirectory() as tmpdir:
        buf = VerifiedReplayBuffer(Path(tmpdir) / "replay.sqlite", surprise_threshold=0.05)
        unverified_res = buf.record(
            "bad prompt", "bad target", loop_count_t=6, surprise_score=0.9, verifier_passed=False
        )
        for s in trace_samples:
            buf.record(
                s.prompt,
                s.target,
                loop_count_t=6,
                surprise_score=0.65,
                verifier_passed=True,
                family=s.family,
                is_anchor=False,
            )
        for s in anchor_samples:
            buf.record(
                s.prompt,
                s.target,
                loop_count_t=2,
                surprise_score=0.25,
                verifier_passed=True,
                family=s.family,
                is_anchor=True,
            )

        cs_opt = CentroidSteerOptimizer(model, lr=1e-3, expert_lr=2e-3, rank=16, steer_scale=0.35, surprise_orth_blend=True)
        anchor_inp, anchor_lbl = _byte_encode_batch([(s.prompt, s.target) for s in anchor_samples], vocab_size=cfg.vocab_size)
        anchor_inp, anchor_lbl = anchor_inp.to(device), anchor_lbl.to(device)

        engine = SleepConsolidationEngine(model, cs_opt, buf, max_forgetting_tol=1.5, metric_mode="loss")
        consol_res = engine.consolidate(
            lambda items: _byte_encode_batch([(it["prompt"], it["target"]) for it in items], vocab_size=cfg.vocab_size),
            steps=max(2, steps),
            batch_size=4,
            compile_from_loops=6,
            compile_to_loops=2,
            anchor_eval_fn=lambda: _eval_loss(model, anchor_inp, anchor_lbl, num_loops=2),
            device=device,
        )
        buf_stats = buf.stats()

    return {
        "track": "B_loops_jev_compilation_replay",
        "device": str(device),
        "loop_sweep": loop_sweep,
        "unverified_rejected": not unverified_res["stored"],
        "replay_stats": buf_stats,
        "sleep_consolidation": consol_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-track local validation for Junkie v2 Trooper architecture.")
    parser.add_argument("--track", choices=["a", "b", "all"], default="all")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-json", type=str, default="")
    args = parser.parse_args()

    if args.device == "cuda":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cpu":
        dev = torch.device("cpu")
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    report: dict[str, Any] = {"device": str(dev), "tracks": {}}
    if args.track in ("a", "all"):
        report["tracks"]["a"] = run_track_a(dev, steps=args.steps)
    if args.track in ("b", "all"):
        report["tracks"]["b"] = run_track_b(dev, steps=args.steps)

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

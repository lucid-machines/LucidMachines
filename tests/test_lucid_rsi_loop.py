"""CPU unit tests for Closed-Loop Generational RSI Orchestrator (scripts/run_lucid_rsi_loop.py)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_lucid_rsi_loop import (  # noqa: E402
    build_frontier_tasks,
    compute_flip_counts,
    evaluate_rsi_gate,
    restore_trainable_cpu,
    run_rsi_generations,
    select_next_difficulty,
    snapshot_trainable_cpu,
)

from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer  # noqa: E402


class _ByteTokenizer:
    """Minimal byte-level tokenizer for deterministic CPU unit tests."""

    eos_token_id = 3
    pad_token_id = 0

    def encode(self, text: str) -> list[int]:
        return [int(b) for b in text.encode("utf-8", errors="ignore")] or [1]

    def decode(self, ids: list[int]) -> str:
        return bytes([int(x) % 256 for x in ids]).decode("utf-8", errors="ignore")


def _tiny_rsi_model() -> JunkieV2Transformer:
    cfg = JunkieV2Config(
        vocab_size=256,
        hidden_dim=64,
        num_heads=4,
        head_dim=16,
        num_prelude_layers=1,
        num_loop_layers=1,
        num_coda_layers=1,
        num_experts=4,
        num_plastic_experts=1,
        top_k_experts=2,
        default_loops=2,
        min_loops=1,
        max_loops=4,
        use_swiglu=True,
        use_pointer_copy=True,
        pointer_copy_dim=16,
        coda_use_sdpa=True,
        coda_sdpa_alpha=1.0,
        jev_lambda_sphere=0.1,
        jev_loop_foresight_weight=0.5,
    )
    return JunkieV2Transformer(cfg).float()


class TestLucidRSILoop(unittest.TestCase):
    def test_select_next_difficulty_boundaries(self) -> None:
        self.assertEqual(select_next_difficulty(1, 0.75), 2)
        self.assertEqual(select_next_difficulty(4, 0.90, max_diff=4), 4)
        self.assertEqual(select_next_difficulty(2, 0.35), 2)
        self.assertEqual(select_next_difficulty(3, 0.10), 2)
        self.assertEqual(select_next_difficulty(1, 0.00, min_diff=1), 1)

    def test_evaluate_rsi_gate_accept_and_reject_rules(self) -> None:
        ok, reason = evaluate_rsi_gate(3.00, 3.02, 0.25, 0.50, 2, max_anchor_regression=0.05)
        self.assertTrue(ok, reason)

        ok_ver, _ = evaluate_rsi_gate(3.00, 3.00, 0.00, 0.00, 3, max_anchor_regression=0.05)
        self.assertTrue(ok_ver)

        bad_anc, r_anc = evaluate_rsi_gate(3.00, 3.12, 0.20, 0.80, 5, max_anchor_regression=0.05)
        self.assertFalse(bad_anc)
        self.assertIn("anchor_regressed", r_anc)

        bad_stag, r_stag = evaluate_rsi_gate(3.00, 3.01, 0.20, 0.20, 0, max_anchor_regression=0.05)
        self.assertFalse(bad_stag)
        self.assertIn("no_frontier_gain", r_stag)

    def test_compute_flip_counts(self) -> None:
        flips = compute_flip_counts([False, True, True, False], [True, False, True, False])
        self.assertEqual(flips["wrong_to_right"], 1)
        self.assertEqual(flips["right_to_wrong"], 1)
        self.assertEqual(flips["net_flips"], 0)
        self.assertEqual(flips["unchanged_right"], 1)
        self.assertEqual(flips["unchanged_wrong"], 1)

    def test_snapshot_and_restore_trainable_cpu_rollback(self) -> None:
        model = _tiny_rsi_model()
        snap = snapshot_trainable_cpu(model)
        self.assertTrue(len(snap) > 0)
        with torch.no_grad():
            for param in model.parameters():
                if param.requires_grad:
                    param.add_(1.25)
        restore_trainable_cpu(model, snap)
        for name, param in model.named_parameters():
            if name in snap:
                self.assertTrue(torch.equal(param.detach().cpu(), snap[name]))

    def test_run_rsi_generations_smoke_and_rollback_on_cpu(self) -> None:
        torch.manual_seed(11)
        model = _tiny_rsi_model()
        tok = _ByteTokenizer()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

        tasks_d1 = build_frontier_tasks(1, 6, seed=19)
        self.assertEqual(len(tasks_d1), 6)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rsi_out"
            pre_snap = snapshot_trainable_cpu(model)
            # Force rollback on negative max_anchor_regression so rollback + LR decay path executes cleanly.
            summary = run_rsi_generations(
                model=model,
                optimizer=opt,
                tokenizer=tok,
                device=torch.device("cpu"),
                output_dir=out_dir,
                generations=2,
                steps_per_gen=1,
                sleep_steps=0,
                group_size=2,
                max_new_tokens=6,
                lr=1.0e-4,
                max_anchor_regression=-1.0,
                use_tir=False,
                frontier_eval_count=2,
                train_task_count=4,
                seed=19,
                save_checkpoints=True,
            )
            self.assertEqual(summary["generations_completed"], 2)
            self.assertEqual(summary["generations_accepted"], 0)
            self.assertEqual(len(summary["history"]), 2)
            for row in summary["history"]:
                self.assertFalse(row["accepted"])
                self.assertTrue(row["rolled_back"])
                self.assertIn("flips", row)
                self.assertIn("wrong_to_right", row["flips"])
                self.assertIn("right_to_wrong", row["flips"])
            self.assertLess(summary["history"][0]["lr"], 1.0e-4)
            self.assertTrue((out_dir / "rsi_generations.json").is_file())
            self.assertTrue((out_dir / "rsi_best.pt").is_file())
            self.assertTrue((out_dir / "rsi_final.pt").is_file())
            self.assertTrue((out_dir / "verified_replay.sqlite").is_file())

            ledger = json.loads((out_dir / "rsi_generations.json").read_text(encoding="utf-8"))
            self.assertEqual(ledger["generations_completed"], 2)
            for name, param in model.named_parameters():
                if name in pre_snap:
                    self.assertTrue(torch.allclose(param.detach().cpu(), pre_snap[name], atol=1e-6))


if __name__ == "__main__":
    unittest.main()

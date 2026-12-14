"""CPU unit tests for the fair LR-swept memory-matched optimizer benchmark (Paper 1)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from benchmark_optimizer_lr_sweep import run_optimizer_lr_sweep  # noqa: E402


class TestOptimizerLRSweep(unittest.TestCase):
    def test_lr_sweep_and_uniform_memory_accounting_on_cpu(self) -> None:
        tiny_grids = {
            "adamw": [1e-3, 3e-3],
            "muon_adamw": [1e-3, 3e-3],
            "lion": [3e-4, 1e-3],
            "adafactor": [1e-3, 3e-3],
            "galore_r16": [1e-3, 3e-3],
            "centroid_steer": [1e-3, 3e-3],
        }
        res = run_optimizer_lr_sweep(
            scale="tiny",
            optimizers=("adamw", "muon_adamw", "lion", "adafactor", "galore_r16", "centroid_steer"),
            lr_grids=tiny_grids,
            sweep_steps=2,
            eval_steps=2,
            seeds=(42, 1337),
            batch_size=2,
            seq_len=16,
            vocab_size=128,
            rank=4,
            allow_synthetic_fallback=True,
            device=torch.device("cpu"),
        )
        for name in ("adamw", "muon_adamw", "lion", "adafactor", "galore_r16", "centroid_steer"):
            self.assertIn(name, res["best_lrs"])
            self.assertIn(name, res["grid_boundary_warnings"])
            self.assertEqual(len(res["lr_sweep"][name]), 2)
            ms = res["multi_seed"][name]
            self.assertEqual(len(ms["per_seed_val_loss"]), 2)
            self.assertGreater(ms["val_loss_mean"], 0.0)
            mem = ms["memory"]
            self.assertGreater(mem["weight_bytes"], 0)
            self.assertGreater(mem["total_state_bytes"], 0)
            self.assertGreater(mem["expert_state_bytes"], 0)
            self.assertGreater(mem["total_weight_plus_state_bytes_per_param"], mem["weight_bytes_per_param"])
            self.assertGreater(mem["expert_bytes_per_param"], 0.0)

        # Memory-matched & low-rank optimizers must use strictly less expert state than FP32 AdamW (8 B/p)
        adamw_exp_bp = res["multi_seed"]["adamw"]["memory"]["expert_bytes_per_param"]
        muon_exp_bp = res["multi_seed"]["muon_adamw"]["memory"]["expert_bytes_per_param"]
        lion_exp_bp = res["multi_seed"]["lion"]["memory"]["expert_bytes_per_param"]
        adaf_exp_bp = res["multi_seed"]["adafactor"]["memory"]["expert_bytes_per_param"]
        cs_exp_bp = res["multi_seed"]["centroid_steer"]["memory"]["expert_bytes_per_param"]
        self.assertAlmostEqual(muon_exp_bp, adamw_exp_bp, places=3)
        self.assertLess(lion_exp_bp, adamw_exp_bp)
        self.assertLess(adaf_exp_bp, adamw_exp_bp)
        self.assertLess(cs_exp_bp, adamw_exp_bp)

        # Paired comparison entries present for every baseline (including Muon+AdamW) with 95% CI
        for base in ("adamw", "muon_adamw", "lion", "adafactor", "galore_r16"):
            self.assertIn(base, res["paired_vs_centroid_steer"])
            self.assertEqual(res["paired_vs_centroid_steer"][base]["n_seeds"], 2)
            self.assertIn("ci95_low", res["paired_vs_centroid_steer"][base])
            self.assertIn("ci95_high", res["paired_vs_centroid_steer"][base])


if __name__ == "__main__":
    unittest.main()

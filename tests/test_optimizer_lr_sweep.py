"""CPU unit tests for the fair LR-swept memory-matched optimizer benchmark (Paper 1)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from benchmark_optimizer_lr_sweep import (  # noqa: E402
    AdafactorOptimizer,
    LionOptimizer,
    build_moe_workload,
    extended_boundary_grids,
    make_optimizer,
    run_optimizer_lr_sweep,
)


class TestOptimizerLRSweep(unittest.TestCase):
    def test_resume_after_interruption(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import benchmark_optimizer_lr_sweep as sweep

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial.progress.json"
            args = dict(optimizers=["adamw"], seeds=[42], sweep_steps=1, eval_steps=1,
                        seq_len=16, vocab_size=128, lr_grids={"adamw": [0.001]}, progress_path=path)
            row = dict(final_val_loss=1.5, diverged=False, tokens_trained=32, elapsed_s=1)
            with patch.object(sweep, "_train_single_run", side_effect=[row, KeyboardInterrupt]):
                with self.assertRaises(KeyboardInterrupt):
                    run_optimizer_lr_sweep(**args)
            with patch.object(sweep, "_train_single_run", wraps=sweep._train_single_run) as run:
                result = run_optimizer_lr_sweep(**args)
                self.assertEqual(run.call_count, 1)
                self.assertEqual(result["lr_sweep"]["adamw"][0]["final_val_loss"], 1.5)
                self.assertEqual(result, run_optimizer_lr_sweep(**args))
                self.assertEqual(run.call_count, 1)
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    run_optimizer_lr_sweep(**dict(args, seeds=[43]))

    def test_boundary_extension_preserves_original_trials(self):
        rows = [{"lr": lr} for lr in (1e-4, 1e-3, 2e-3)]
        grids = extended_boundary_grids({
            "grid_boundary_warnings": {"adamw": True, "lion": True, "interior": False},
            "lr_sweep": {"adamw": rows, "lion": rows},
            "best_lrs": {"adamw": 2e-3, "lion": 1e-4},
        })
        self.assertEqual(grids["adamw"], [1e-4, 1e-3, 2e-3, 3e-3, 4e-3])
        self.assertEqual(grids["lion"], [5e-5, 1e-4 / 1.5, 1e-4, 1e-3, 2e-3])
        self.assertNotIn("interior", grids)
        self.assertEqual(len(rows), 3)

    def test_diverged_run_does_not_count_unprocessed_tokens(self):
        from unittest.mock import patch

        import benchmark_optimizer_lr_sweep as sweep

        batch = torch.zeros((2, 16), dtype=torch.long)
        with patch.object(sweep, "_triune_loss", return_value=torch.tensor(float("nan"))):
            row = sweep._train_single_run(
                "adamw", scale="tiny", vocab_size=128, lr=0.001, rank=4,
                weight_precision="fp32", train_batches=[(batch, batch)] * 2,
                val_batches=[(batch, batch)], device=torch.device("cpu"), seed=42,
            )
        self.assertTrue(row["diverged"])
        self.assertIsNone(row["init_val_loss"])
        self.assertIsNone(row["final_val_loss"])
        self.assertEqual(row["tokens_trained"], 0)
        self.assertEqual(row["tok_per_s"], 0)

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
            for trial in res["lr_sweep"][name]:
                self.assertEqual(trial["tokens_trained"], 2 * 2 * 16)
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
            self.assertEqual(res["paired_vs_centroid_steer"][base]["paired_seeds"], [42, 1337])
            self.assertIn("ci95_low", res["paired_vs_centroid_steer"][base])
            self.assertIn("ci95_high", res["paired_vs_centroid_steer"][base])

        # Partition audit dumped and exact (no attention matrices accidentally put in Tier 3)
        pa = res["partition_audit"]
        self.assertGreater(pa["tier1_muon_count"], 0)
        self.assertGreater(pa["tier2_expert_count"], 0)
        self.assertGreater(pa["tier3_base_count"], 0)
        self.assertTrue(all(".experts." in n for n in pa["tier2_expert_names"]))
        self.assertTrue(res["disjoint_val_splits"])

        # BF16 stochastic rounding parity mode also runs cleanly across all optimizers
        res_sr = run_optimizer_lr_sweep(
            scale="tiny",
            optimizers=("adamw", "muon_adamw", "lion", "adafactor", "centroid_steer"),
            lr_grids=tiny_grids,
            sweep_steps=1,
            eval_steps=1,
            seeds=(42,),
            batch_size=2,
            seq_len=16,
            vocab_size=128,
            rank=4,
            weight_precision="bf16_sr",
            allow_synthetic_fallback=True,
            device=torch.device("cpu"),
        )
        for name in ("adamw", "muon_adamw", "lion", "adafactor", "centroid_steer"):
            self.assertEqual(res_sr["multi_seed"][name]["memory"]["weight_bytes_per_param"], 2.0)

    def test_baseline_fidelity_lion_and_adafactor(self) -> None:
        # 1. Exact closed-form 1-step Lion equation check (Chen et al., 2023)
        p = torch.nn.Parameter(torch.tensor([[1.0, -2.0], [0.5, 3.0]], dtype=torch.float32))
        g = torch.tensor([[0.4, -0.2], [0.1, -0.5]], dtype=torch.float32)
        p.grad = g.clone()
        lr, wd = 0.01, 0.10
        opt = LionOptimizer([p], lr=lr, betas=(0.9, 0.99), weight_decay=wd, use_bf16_sr=False)
        expected = p.detach() * (1.0 - lr * wd) - lr * torch.sign(0.1 * g)
        opt.step()
        self.assertTrue(torch.allclose(p.detach(), expected, atol=1e-6))

        # 2. Adafactor custom fallback produces finite descent step on 2D & 1D tensors
        p2 = torch.nn.Parameter(torch.randn(8, 8))
        p1 = torch.nn.Parameter(torch.randn(8))
        p2.grad = torch.randn_like(p2)
        p1.grad = torch.randn_like(p1)
        a_opt = AdafactorOptimizer([p2, p1], lr=1e-2, weight_decay=0.01, use_bf16_sr=False)
        a_opt.step()
        self.assertTrue(bool(torch.isfinite(p2).all().item()))
        self.assertTrue(bool(torch.isfinite(p1).all().item()))

    def test_centroid_steer_and_muon_adamw_match_muon_lr(self) -> None:
        model = build_moe_workload(scale="tiny", vocab_size=128)
        muon_opt = make_optimizer("muon_adamw", model, lr=1e-3, rank=4, device=torch.device("cpu"))
        cs_opt = make_optimizer("centroid_steer", model, lr=1e-3, rank=4, device=torch.device("cpu"))
        assert muon_opt is not None and cs_opt is not None
        self.assertAlmostEqual(cs_opt.initial_muon_lr, 0.02, places=8)
        self.assertAlmostEqual(cs_opt.initial_muon_lr, muon_opt.initial_muon_lr, places=8)
        muon_opt.set_lr(5e-4)
        cs_opt.set_lr(5e-4)
        self.assertAlmostEqual(muon_opt.muon_optimizer.param_groups[0]["lr"], 0.01, places=8)
        self.assertAlmostEqual(cs_opt.muon_optimizer.param_groups[0]["lr"], 0.01, places=8)


if __name__ == "__main__":
    unittest.main()

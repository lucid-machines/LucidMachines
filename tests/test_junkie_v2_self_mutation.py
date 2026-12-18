"""CPU tests for Conformal CALM+JEV Halting, Expert Mitosis, Plastic Promotion, and SelfMutationEngine."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from lucid_machines.model import (
    CALMJEVCalibrationResult,
    ConformalCALMHaltingCalibrator,
    JunkieV2Config,
    JunkieV2Transformer,
    MoE_FFN,
)
from lucid_machines.trainer import (
    ProgrammaticTaskGenerator,
    SelfMutationEngine,
    VerifiedReplayBuffer,
)


def _tiny_v2_cfg(*, num_experts: int = 4, num_plastic: int = 1, vocab_size: int = 128) -> JunkieV2Config:
    return JunkieV2Config(
        vocab_size=vocab_size,
        hidden_dim=64,
        num_heads=4,
        head_dim=16,
        num_prelude_layers=1,
        num_loop_layers=2,
        num_coda_layers=1,
        num_experts=num_experts,
        num_plastic_experts=num_plastic,
        top_k_experts=2,
        expert_hidden_multiplier=2,
        default_loops=4,
        min_loops=1,
        max_loops=6,
    )


class TestConformalCalmAndStructuralMutation(unittest.TestCase):
    @torch.no_grad()
    def test_hybrid_gate_reuses_jev_without_changing_decision(self) -> None:
        from unittest.mock import patch

        model = JunkieV2Transformer(_tiny_v2_cfg()).eval()
        gate = model.halting_gate
        previous = torch.randn(2, 3, 64)
        current = torch.randn_like(previous)
        kwargs = {"logits": torch.randn(2, 3, 128), "exit_policy": "hybrid"}
        inputs = (previous, current, model.ema_target)
        expected = gate.evaluate_hybrid(*inputs, **kwargs)
        jev_result = gate.evaluate(*inputs)
        with patch.object(gate, "evaluate", side_effect=AssertionError("JEV evaluated twice")):
            actual = gate.evaluate_hybrid(*inputs, jev_result=jev_result, **kwargs)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_conformal_calm_jev_calibration_hybrid_halting_and_state_dict_compat(self) -> None:
        torch.manual_seed(11)
        model = JunkieV2Transformer(_tiny_v2_cfg())
        model.set_recurrent_gate_value(0.5)

        # Verify zero extra persistent state_dict keys vs clean reload
        sd_before = {k: v.clone() for k, v in model.state_dict().items()}
        batches = [torch.randint(0, 128, (2, 8)) for _ in range(3)]

        calib = ConformalCALMHaltingCalibrator.calibrate(model, batches, ref_loops=4, alpha=0.1, min_loops=1)
        self.assertIsInstance(calib, CALMJEVCalibrationResult)
        self.assertGreater(calib.num_tokens, 0)
        self.assertGreaterEqual(calib.certified_agreement, 0.0)
        self.assertLessEqual(calib.certified_agreement, 1.0)
        self.assertGreaterEqual(calib.auroc_calm, 0.0)
        self.assertLessEqual(calib.auroc_calm, 1.0)
        self.assertGreaterEqual(calib.auroc_jev, 0.0)
        self.assertGreaterEqual(calib.auroc_hybrid, 0.0)

        model.halting_gate.apply_calibration(calib)
        model.halting_gate.delta_threshold = 10.0
        model.halting_gate.surprise_threshold = 10.0
        model.halting_gate.calm_margin_threshold = 0.0
        model.halting_gate.hybrid_threshold = 0.0

        # Test hybrid calm_jev & calm policies with OOD entropy tracker
        model.eval()
        out_hj = model(
            batches[0],
            num_loops=4,
            adaptive_halt=True,
            exit_policy="calm_jev",
            calm_entropy_beta=0.5,
            return_dict=True,
            update_stats=False,
        )
        self.assertTrue(out_hj.halted_early)
        self.assertEqual(out_hj.exit_policy, "calm_jev")
        self.assertTrue(out_hj.calm_margins)
        self.assertTrue(out_hj.calm_entropies)
        self.assertIsNotNone(model.halting_gate._rolling_entropy)
        model.halting_gate.reset_rolling_entropy()
        self.assertIsNone(model.halting_gate._rolling_entropy)

        out_calm = model(
            batches[0],
            num_loops=4,
            adaptive_halt=True,
            exit_policy="calm",
            return_dict=True,
            update_stats=False,
        )
        self.assertTrue(out_calm.halted_early)
        self.assertEqual(out_calm.exit_policy, "calm")

        # state_dict keys must match strict=True identically for 500M checkpoint compatibility
        fresh = JunkieV2Transformer(_tiny_v2_cfg())
        fresh.load_state_dict(sd_before, strict=True)
        self.assertEqual(set(fresh.state_dict().keys()), set(model.state_dict().keys()))

    def test_expert_mitosis_preserves_routing_mass_and_trains_cleanly(self) -> None:
        torch.manual_seed(22)
        moe = MoE_FFN(
            dim=32,
            num_experts=4,
            top_k=2,
            shared_expert=True,
            num_plastic_experts=1,
            factored_plastic_routing=True,
            loop_step_conditioning=True,
        )
        x = torch.randn(2, 6, 32)
        # Prime last_counts + packed caches + surprise EMA
        moe.eval()
        _ = moe(x, update_stats=True, loop_context=(0.5, 0.2))
        moe.train()
        _ = moe(x, update_stats=True, loop_context=(0.5, 0.2))
        moe.record_expert_surprise(0.45)

        diags = moe.diagnose_expert_overload(surprise_threshold=0.1)
        self.assertEqual(len(diags), 4)
        self.assertGreater(diags[0]["effective_rank"], 0)

        with torch.no_grad():
            probs_before = F.softmax(moe.router(x), dim=-1)

        split_info = moe.split_expert(0, noise_scale=1e-4, max_experts=8)
        self.assertEqual(split_info["mutation"], "expert_mitosis")
        self.assertEqual(moe.num_experts, 5)
        self.assertEqual(moe.num_logic_experts, 4)
        self.assertEqual(moe.num_plastic_experts, 1)
        self.assertEqual(moe.router.out_features, 5)
        self.assertEqual(moe.loop_router_proj.out_features, 5)
        self.assertEqual(moe.last_centroids.shape[0], 5)
        self.assertEqual(moe.last_hidden_centroids.shape[0], 5)

        # Combined softmax probability of parent (0) + child (3) preserves original parent (0) mass
        with torch.no_grad():
            probs_after = F.softmax(moe.router(x), dim=-1)
        child_idx = split_info["child_idx"]
        combined_mass = probs_after[..., 0] + probs_after[..., child_idx]
        self.assertTrue(torch.allclose(combined_mass, probs_before[..., 0], atol=1e-5))

        # Forward + backward through expanded MoE produces grads on parent & child
        y = moe(x, update_stats=True, loop_context=(0.75, 0.1))
        y.pow(2).mean().backward()
        self.assertIsNotNone(moe.experts[0][0].weight.grad)
        self.assertIsNotNone(moe.experts[child_idx][0].weight.grad)

        # Wrapper on JunkieV2Transformer
        model = JunkieV2Transformer(_tiny_v2_cfg(num_experts=4, num_plastic=1))
        ids = torch.randint(0, 128, (2, 6))
        _ = model(ids, num_loops=2, return_dict=True, update_stats=True)
        m_res = model.mutate_expert_mitosis(layer_idx=0, expert_idx=1, max_experts=8)
        self.assertTrue(m_res["applied"])
        out_post = model(ids, num_loops=2, return_dict=True)
        out_post.logits.pow(2).mean().backward()

    def test_plastic_to_logic_promotion_and_gradient_isolation(self) -> None:
        torch.manual_seed(33)
        model = JunkieV2Transformer(_tiny_v2_cfg(num_experts=4, num_plastic=1))
        ids = torch.randint(0, 128, (2, 6))
        _ = model(ids, num_loops=2, return_dict=True, update_stats=True)

        prom = model.mutate_promote_plastic(spawn_fresh_plastic=True, max_experts=8)
        self.assertTrue(prom["applied"])
        self.assertEqual(model.num_experts, 5)
        self.assertEqual(model.num_plastic_experts, 1)
        for blk in model.loop_core:
            self.assertEqual(blk.ffn.num_logic_experts, 4)
            self.assertEqual(blk.ffn.num_experts, 5)

        # Only the newly spawned plastic expert (idx=4) receives gradients in plasticity mode
        model.enter_plasticity_mode()
        out = model(ids, num_loops=2, return_dict=True)
        out.logits.pow(2).mean().backward()
        for blk in model.loop_core:
            for p in blk.ffn.experts[3].parameters():
                self.assertIsNone(p.grad)
            self.assertTrue(any(p.grad is not None for p in blk.ffn.experts[4].parameters()))
        model.exit_plasticity_mode()


class TestSelfMutationEngineAndEvolutionCli(unittest.TestCase):
    def test_verifier_gated_selection_prescreen_and_anchor_rollback(self) -> None:
        torch.manual_seed(44)
        model = JunkieV2Transformer(_tiny_v2_cfg(num_experts=4, num_plastic=1))
        gen = ProgrammaticTaskGenerator(seed=44)
        samples = gen.generate_batch("modular_chain", 2, difficulty=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            buf = VerifiedReplayBuffer(tmp / "rb.sqlite", surprise_threshold=0.0)
            for s in samples:
                buf.record(s.prompt, s.target, loop_count_t=4, surprise_score=0.8, verifier_passed=True, family=s.family)

            def _encode(items):
                b = len(items)
                return torch.randint(0, 128, (b, 8)), torch.randint(0, 128, (b, 8))

            probe = torch.randint(0, 128, (2, 8))
            snap_orig = model.snapshot_plastic_weights()

            # 1. Artificial anchor forgetting strictly rejects all candidates and preserves parent weights
            call_count = {"a": 0}

            def _forgetting_anchor() -> float:
                call_count["a"] += 1
                return 1.0 if call_count["a"] == 1 else 2.5

            def _improving_verifier() -> dict:
                return {"pass_rate": 0.9, "prog_loss": 0.5, "verified_count": 9, "total_count": 10}

            engine_reject = SelfMutationEngine(
                model,
                buf,
                _encode,
                _forgetting_anchor,
                _improving_verifier,
                probe,
                max_forgetting_tol=0.05,
                ledger_path=tmp / "ledger.jsonl",
            )
            rep_rej = engine_reject.run_generation(generation=1, population_size=2, top_k_verify=2, sleep_steps=1)
            self.assertFalse(rep_rej.accepted)
            for p_now, p_old in zip(model.plastic_parameters(), snap_orig):
                self.assertTrue(torch.allclose(p_now, p_old))

            # 2. Prescreen catches collapsed hidden representations cleanly
            with torch.no_grad():
                for p in model.plastic_parameters():
                    p.zero_()
                # Force severe scale collapse across coda norm to test collapse guard
                saved_norm = model.final_norm.weight.detach().clone()
                model.final_norm.weight.zero_()
            ok_col, reason_col, _ = engine_reject.prescreen_candidate(parent_jev_loss=1.0)
            with torch.no_grad():
                model.final_norm.weight.copy_(saved_norm)
            model.restore_plastic_weights(snap_orig)
            # Note: converged_hidden std is checked prior to final_norm, while uniform_entropy triggers on zeroed final_norm logits!
            self.assertFalse(ok_col)
            self.assertIn(reason_col, {"uniform_entropy_collapse", "representation_collapse"})

            # 3. Clean anchor + improved verifier accepts fittest survivor and logs ledger
            ver_calls = {"v": 0}

            def _stable_anchor() -> float:
                return 1.0

            def _gain_verifier() -> dict:
                ver_calls["v"] += 1
                if ver_calls["v"] == 1:
                    return {"pass_rate": 0.25, "prog_loss": 2.0, "verified_count": 1, "total_count": 4}
                return {"pass_rate": 0.75, "prog_loss": 1.0, "verified_count": 3, "total_count": 4}

            engine_acc = SelfMutationEngine(
                model,
                buf,
                _encode,
                _stable_anchor,
                _gain_verifier,
                probe,
                max_forgetting_tol=0.05,
                ledger_path=tmp / "ledger.jsonl",
            )
            rep_acc = engine_acc.run_generation(
                generation=2,
                population_size=2,
                top_k_verify=2,
                sleep_steps=1,
                enable_mitosis=True,
                enable_promotion=False,
            )
            self.assertTrue(rep_acc.accepted)
            self.assertGreater(rep_acc.best_fitness, rep_acc.parent_fitness)
            self.assertTrue((tmp / "ledger.jsonl").is_file())
            self.assertEqual(len((tmp / "ledger.jsonl").read_text(encoding="utf-8").splitlines()), 2)

    def test_evolve_junkie_v2_cli_cpu_smoke(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        cfg = _tiny_v2_cfg(num_experts=4, num_plastic=1, vocab_size=128)
        model = JunkieV2Transformer(cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ckpt_path = tmp / "init.pt"
            out_dir = tmp / "evolved"
            torch.save(
                {"preset": "junkie-v2-toy", "model_config": cfg.__dict__, "model_state_dict": model.state_dict()},
                ckpt_path,
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "scripts" / "evolve_junkie_v2.py"),
                    "--checkpoint",
                    str(ckpt_path),
                    "--output_dir",
                    str(out_dir),
                    "--seq_len",
                    "32",
                    "--calibrate_calm_jev",
                    "--ref_loops",
                    "3",
                    "--calib_batches",
                    "2",
                    "--generations",
                    "1",
                    "--population_size",
                    "2",
                    "--top_k_verify",
                    "1",
                    "--enable_mitosis",
                    "--device",
                    "cpu",
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=120,
                check=True,
            )
            summary = json.loads(proc.stdout)
            self.assertIn("calibration", summary)
            self.assertIsNotNone(summary["calibration"])
            self.assertEqual(len(summary["generations"]), 1)
            self.assertTrue((out_dir / "calm_jev_calibration.json").is_file())
            self.assertTrue((out_dir / "evolved_best.pt").is_file())
            self.assertTrue((out_dir / "evolution_summary.json").is_file())
            self.assertTrue((out_dir / "mutation_history.jsonl").is_file())

            # Reload evolved checkpoint strictly using saved model_config
            reloaded_ckpt = torch.load(out_dir / "evolved_best.pt", map_location="cpu", weights_only=False)
            re_cfg = JunkieV2Config(**reloaded_ckpt["model_config"])
            re_model = JunkieV2Transformer(re_cfg)
            re_model.load_state_dict(reloaded_ckpt["model_state_dict"], strict=True)

    def test_chunked_ce_parity_and_nvfp4_fp8_selective_ckpt(self) -> None:
        torch.manual_seed(55)
        cfg = _tiny_v2_cfg(num_experts=4, num_plastic=1, vocab_size=128)
        model = JunkieV2Transformer(cfg)
        x = torch.randint(0, 128, (2, 8))
        y = torch.randint(0, 128, (2, 8))

        # 1. Exact parity between full-logits F.cross_entropy and chunked_cross_entropy_from_hidden (eval mode parity)
        model.eval()
        out_full = model(x, num_loops=2, return_dict=True, update_stats=False)
        ref_loss = F.cross_entropy(out_full.logits.float().reshape(-1, 128), y.reshape(-1), ignore_index=-100)

        out_chunk_eval = model(x, num_loops=2, return_dict=True, update_stats=False, targets=y, use_chunked_ce=True, ce_chunk_size=4)
        self.assertIsNone(out_chunk_eval.logits)
        self.assertIsNotNone(out_chunk_eval.lm_loss)
        self.assertAlmostEqual(float(out_chunk_eval.lm_loss.item()), float(ref_loss.item()), places=5)

        model.train()
        model.zero_grad()
        out_chunk = model(x, num_loops=2, return_dict=True, update_stats=False, targets=y, use_chunked_ce=True, ce_chunk_size=4)
        self.assertIsNone(out_chunk.logits)
        self.assertIsNotNone(out_chunk.lm_loss)
        out_chunk.lm_loss.backward()
        self.assertIsNotNone(model.final_head.weight.grad)
        self.assertTrue(any(p.grad is not None for p in model.loop_core[0].parameters()))

        # 2. Selective gradient checkpointing modes ("moe", "half", "none")
        for mode_name, expect_enabled in (("moe", True), ("half", True), ("none", False)):
            model.enable_gradient_checkpointing(True, mode=mode_name)
            self.assertEqual(model.loop_core[0]._use_gradient_checkpointing, expect_enabled)
            self.assertEqual(model.loop_core[0]._grad_ckpt_mode, mode_name)

        # 3. NVFP4 (use_fp4=True) and FP8 (use_fp8=True) forward/backward on CPU
        for kw in ({"use_fp4": True}, {"use_fp8": True}):
            q_cfg = JunkieV2Config(
                vocab_size=128,
                hidden_dim=64,
                num_heads=4,
                head_dim=16,
                num_prelude_layers=1,
                num_loop_layers=2,
                num_coda_layers=1,
                num_experts=4,
                num_plastic_experts=1,
                top_k_experts=2,
                expert_hidden_multiplier=2,
                **kw,
            )
            q_model = JunkieV2Transformer(q_cfg)
            q_model.train()
            q_out = q_model(x, num_loops=2, return_dict=True, targets=y, use_chunked_ce=True, ce_chunk_size=4)
            q_out.lm_loss.backward()
            self.assertIsNotNone(q_model.final_head.weight.grad)

        # 4. Trainer CLI smoke with --use_chunked_ce --grad_checkpoint_mode moe --precision bf16
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            jl = tmp / "fw.jsonl"
            line = json.dumps({"text": "Iterative reasoning and modular verification unite symbolic precision with adaptive depth. " * 4})
            jl.write_text("\n".join([line] * 10) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "scripts" / "train_junkie_v2.py"),
                    "--preset",
                    "junkie-v2-toy",
                    "--checkpoint_dir",
                    str(tmp / "ckpt"),
                    "--fineweb_bin",
                    str(tmp / "u16.bin"),
                    "--fineweb_sources",
                    str(jl),
                    "--batch_size",
                    "1",
                    "--grad_accum_steps",
                    "1",
                    "--seq_len",
                    "32",
                    "--total_steps",
                    "1",
                    "--eval_every",
                    "0",
                    "--sleep_every",
                    "0",
                    "--save_every",
                    "1",
                    "--milestone_every",
                    "0",
                    "--log_every",
                    "1",
                    "--precision",
                    "bf16",
                    "--grad_checkpoint_mode",
                    "moe",
                    "--use_chunked_ce",
                    "--use_triangular_core",
                    "--device",
                    "cpu",
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=120,
                check=True,
            )
            self.assertIn("[Acceleration Stack]", proc.stdout)
            self.assertIn("ChunkedCE=True", proc.stdout)
            self.assertIn("GradCkpt=moe", proc.stdout)


if __name__ == "__main__":
    unittest.main()

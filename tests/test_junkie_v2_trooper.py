"""Tests for Junkie v2 ('Trooper') Architecture, Split-Plasticity MoE, CentroidSteer, and Gates 1-4 Evolution."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F


class TestSplitPlasticityAndCentroidSteer(unittest.TestCase):
    def test_moe_factored_plastic_routing_gradient_isolation_and_loop_conditioning(self) -> None:
        from lucid_machines.model.moe import MoE_FFN

        torch.manual_seed(0)
        moe = MoE_FFN(
            dim=32,
            num_experts=4,
            top_k=2,
            shared_expert=True,
            num_plastic_experts=1,
            factored_plastic_routing=True,
            loop_step_conditioning=True,
        )
        # Zero-init loop_router_proj leaves step identical to loop_context=None initially
        x = torch.randn(2, 5, 32)
        moe.eval()
        with torch.no_grad():
            y_no_ctx = moe(x, update_stats=False)
            y_with_ctx = moe(x, update_stats=False, loop_context=(0.5, 0.1))
        self.assertTrue(torch.allclose(y_no_ctx, y_with_ctx, atol=1e-6))

        # Verify gradient isolation when logic experts are frozen
        moe.train()
        moe.freeze_logic_experts()
        y = moe(x, update_stats=True, loop_context=(0.75, 0.2), surprise_bonus=0.2)
        loss = y.pow(2).mean()
        loss.backward()

        for p in moe.logic_expert_parameters():
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)
        plastic_grads = [p.grad for p in moe.plastic_expert_parameters()]
        self.assertTrue(any(g is not None and float(g.abs().sum().item()) > 0 for g in plastic_grads))

        # Check plasticity stats show plastic tokens routed
        stats = moe.plasticity_stats()
        self.assertEqual(stats["num_logic_experts"], 3)
        self.assertEqual(stats["num_plastic_experts"], 1)
        self.assertGreater(stats["plastic_tokens"], 0)

    def test_centroid_steer_surprise_modulation(self) -> None:
        from lucid_machines.model.moe import MoE_FFN
        from lucid_machines.optim.centroid import CentroidSteerOptimizer

        moe = MoE_FFN(dim=32, num_experts=4, top_k=2, num_plastic_experts=1, factored_plastic_routing=True)
        opt = CentroidSteerOptimizer(
            moe,
            lr=1e-3,
            expert_lr=1e-3,
            rank=8,
            steer_scale=0.3,
            surprise_orth_blend=True,
            min_parallel_ratio=0.25,
            max_parallel_ratio=1.0,
        )
        p_low = opt.set_surprise_level(0.0)
        p_high = opt.set_surprise_level(1.0)
        self.assertAlmostEqual(p_low, 1.0)
        self.assertAlmostEqual(p_high, 0.25)

        x = torch.randn(2, 6, 32)
        moe.train()
        moe(x).pow(2).mean().backward()
        opt.step()


class TestJunkieV2ArchitectureAndConfigs(unittest.TestCase):
    def test_step_conditioned_rmsnorm_identity_at_init(self) -> None:
        from lucid_machines.model.norms import StepConditionedRMSNorm

        sn = StepConditionedRMSNorm(32)
        x = torch.randn(2, 4, 32, requires_grad=True)
        y_base = sn.base_norm(x)
        y_step = sn(x, t_norm=0.75, inv_T=0.25)
        self.assertTrue(torch.allclose(y_base, y_step, atol=1e-6))
        y_step.pow(2).mean().backward()
        self.assertIsNotNone(x.grad)

    def test_junkie_v2_loops_dual_halting_skill_compilation_and_configs(self) -> None:
        from lucid_machines.model import JunkieV2Config, JunkieV2Transformer, get_model_spec

        repo_root = Path(__file__).resolve().parents[1]
        for cfg_name in ("junkie-v2.json", "junkie-v2-toy.json"):
            raw = json.loads((repo_root / "models" / "configs" / cfg_name).read_text(encoding="utf-8"))
            self.assertEqual(raw["architecture"], "JunkieV2Transformer")
        self.assertEqual(get_model_spec("junkie-v2").extra_config["architecture"], "JunkieV2Transformer")
        self.assertEqual(get_model_spec("junkie-v2-toy").extra_config["architecture"], "JunkieV2Transformer")

        toy_raw = json.loads((repo_root / "models" / "configs" / "junkie-v2-toy.json").read_text(encoding="utf-8"))
        cfg = JunkieV2Config(
            vocab_size=256,
            hidden_dim=64,
            num_heads=4,
            head_dim=16,
            num_prelude_layers=1,
            num_loop_layers=2,
            num_coda_layers=1,
            num_experts=toy_raw["num_experts"],
            num_plastic_experts=toy_raw["num_plastic_experts"],
            top_k_experts=toy_raw["top_k_experts"],
            expert_hidden_multiplier=2,
            default_loops=3,
            min_loops=1,
            max_loops=6,
        )
        model = JunkieV2Transformer(cfg)
        tot_p, act_p = model.compute_exact_params()
        self.assertGreater(tot_p, act_p)

        ids = torch.randint(0, 256, (2, 8))
        out1 = model(ids, num_loops=1, return_dict=True)
        out4 = model(ids, num_loops=4, return_dict=True, compute_jev_loss=True)
        self.assertEqual(out1.loops_used, 1)
        self.assertEqual(out4.loops_used, 4)
        self.assertEqual(out4.logits.shape, (2, 8, 256))
        self.assertIsNotNone(out4.jev_loss)
        self.assertEqual(len(out4.state_deltas), 4)
        self.assertEqual(len(out4.surprise_scores), 4)

        # Adaptive halting stops early when thresholds are permissive
        model.halting_gate.delta_threshold = 10.0
        model.halting_gate.surprise_threshold = 10.0
        out_halt = model(ids, num_loops=6, adaptive_halt=True, return_dict=True)
        self.assertTrue(out_halt.halted_early)
        self.assertEqual(out_halt.loops_used, cfg.min_loops)

        # Plasticity mode + skill compilation loss updates only plastic experts
        model.enter_plasticity_mode()
        comp = model.compute_skill_compilation_loss(ids, teacher_loops=4, student_loops=2)
        comp["total_loss"].backward()
        for p in model.logic_parameters():
            self.assertIsNone(p.grad)
        self.assertTrue(any(p.grad is not None for p in model.plastic_parameters()))
        model.exit_plasticity_mode()

    def test_ema_target_1d_and_2d_and_factory_build(self) -> None:
        from lucid_machines.model import JunkieV2Config, JunkieV2Transformer, build_model_from_spec, get_model_spec
        from lucid_machines.model.jev import EMALatentTargetEncoder
        from lucid_machines.model.norms import RMSNorm

        # 1. Verify EMALatentTargetEncoder.update_from works with 1D RMSNorm and 2D nn.Linear
        enc = EMALatentTargetEncoder(dim=8, momentum=0.5)
        norm = RMSNorm(8)
        with torch.no_grad():
            norm.weight.fill_(3.0)
        enc.update_from(norm)
        self.assertTrue(torch.allclose(torch.diag(enc.proj.weight), torch.full((8,), 2.0), atol=1e-6))

        lin = torch.nn.Linear(8, 8, bias=False)
        with torch.no_grad():
            lin.weight.copy_(torch.eye(8) * 4.0)
        enc.update_from(lin)
        self.assertTrue(torch.allclose(torch.diag(enc.proj.weight), torch.full((8,), 3.0), atol=1e-6))

        # 2. Verify build_model_from_spec constructs JunkieV2Transformer cleanly and preserves zero-inits
        built = build_model_from_spec(get_model_spec("junkie-v2-toy"))
        self.assertIsInstance(built, JunkieV2Transformer)
        self.assertEqual(built.num_layers, 4)
        self.assertEqual(float(built.recurrent_gate.item()), 0.0)
        self.assertTrue(torch.allclose(built.ema_target.proj.weight, torch.eye(built.hidden_dim), atol=1e-6))
        built.enable_gradient_checkpointing(True)
        self.assertTrue(all(b._use_gradient_checkpointing for b in built.loop_core))
        built.enable_gradient_checkpointing(False)

        ids = torch.randint(0, built.vocab_size, (1, 6))
        out = built(ids, num_loops=2, return_dict=True)
        self.assertEqual(out.logits.shape, (1, 6, built.vocab_size))
        self.assertEqual(out.loops_used, 2)

        # 3. Verify junkie-v2-500m config/spec and geodesic JEV loss scale
        repo_root = Path(__file__).resolve().parents[1]
        cfg500 = json.loads((repo_root / "models" / "configs" / "junkie-v2-500m.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg500["architecture"], "JunkieV2Transformer")
        self.assertEqual(cfg500["num_loop_layers"], 5)
        spec500 = get_model_spec("junkie-v2-500m")
        self.assertEqual(spec500.extra_config["num_loop_layers"], 5)

        cfg128 = JunkieV2Config(
            vocab_size=256,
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
        )
        m128 = JunkieV2Transformer(cfg128)
        self.assertEqual(m128.jev_objective.stp_mode, "geodesic")
        out128 = m128(torch.randint(0, 256, (2, 8)), num_loops=2, return_dict=True, compute_jev_loss=True)
        self.assertIsNotNone(out128.jev_loss)
        self.assertLess(float(out128.jev_loss.item()), 5.0)


class TestEvolutionPipelineAndValidationScript(unittest.TestCase):
    def test_programmatic_generators_replay_buffer_and_sleep_rollback(self) -> None:
        from lucid_machines.model import JunkieV2Config, JunkieV2Transformer
        from lucid_machines.trainer import (
            ProgrammaticTaskGenerator,
            SleepConsolidationEngine,
            VerifiedReplayBuffer,
        )

        gen = ProgrammaticTaskGenerator(seed=99)
        for fam in ("modular_chain", "python_trace", "graph_shortest_path", "ast_bug_fix"):
            samples = gen.generate_batch(fam, 2, difficulty=2)
            self.assertEqual(len(samples), 2)
            for s in samples:
                self.assertTrue(gen.verify_sample(s, s.target), f"Failed verify on {fam}: {s}")

        with tempfile.TemporaryDirectory() as tmpdir:
            buf = VerifiedReplayBuffer(Path(tmpdir) / "buf.sqlite", surprise_threshold=0.1, simhash_hamming_threshold=3)
            # 1. Hard anti-psychosis guard rejects unverified entries
            rej = buf.record("p1", "t1", loop_count_t=6, surprise_score=0.99, verifier_passed=False)
            self.assertFalse(rej["stored"])
            self.assertEqual(rej["reason"], "unverified")

            # 2. Exact & near-duplicate dedup
            ok1 = buf.record(
                "Compute x2 from x0=3 add 5 mul 2 mod 11",
                "5",
                loop_count_t=6,
                surprise_score=0.7,
                verifier_passed=True,
                family="modular_chain",
            )
            self.assertTrue(ok1["stored"])
            dup = buf.record(
                "Compute x2 from x0=3 add 5 mul 2 mod 11",
                "5",
                loop_count_t=6,
                surprise_score=0.7,
                verifier_passed=True,
                family="modular_chain",
            )
            self.assertFalse(dup["stored"])
            self.assertEqual(dup["reason"], "exact_duplicate")

            buf.record("anchor prompt unique text alpha", "42", loop_count_t=2, surprise_score=0.2, verifier_passed=True, is_anchor=True)
            stats = buf.stats()
            self.assertEqual(stats["total_entries"], 2)
            self.assertEqual(stats["unverified_drops"], 1)

            # 3. SleepConsolidationEngine automatic rollback on anchor regression
            cfg = JunkieV2Config(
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
            )
            model = JunkieV2Transformer(cfg)
            snap_before = [p.detach().clone() for p in model.plastic_parameters()]
            opt = torch.optim.AdamW(model.plastic_parameters(), lr=1e-3)
            eval_calls = {"n": 0}

            def _bad_anchor_eval() -> float:
                eval_calls["n"] += 1
                return 1.0 if eval_calls["n"] == 1 else 2.0  # artificial forgetting > tol

            def _encode(items):
                b = len(items)
                return torch.randint(0, 128, (b, 8)), torch.randint(0, 128, (b, 8))

            engine = SleepConsolidationEngine(model, opt, buf, max_forgetting_tol=0.05, metric_mode="loss")
            res = engine.consolidate(_encode, steps=2, batch_size=2, compile_from_loops=4, compile_to_loops=2, anchor_eval_fn=_bad_anchor_eval)
            self.assertTrue(res["rolled_back"])
            for p_after, p_orig in zip(model.plastic_parameters(), snap_before):
                self.assertTrue(torch.allclose(p_after, p_orig))

    def test_validate_junkie_v2_script_smoke(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, str(repo_root / "scripts" / "validate_junkie_v2.py"), "--track", "all", "--steps", "3", "--device", "cpu"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=90,
            check=True,
        )
        out = json.loads(proc.stdout)
        self.assertIn("a", out["tracks"])
        self.assertIn("b", out["tracks"])
        self.assertTrue(out["tracks"]["b"]["unverified_rejected"])

    def test_train_junkie_v2_cpu_smoke_and_auto_resume(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            jsonl_path = tmp / "mini_fineweb.jsonl"
            sample_line = json.dumps({"text": "Linear algebra and modular arithmetic form clean discrete systems for iterative reasoning. " * 4})
            jsonl_path.write_text("\n".join([sample_line] * 12) + "\n", encoding="utf-8")

            bin_path = tmp / "mini_u16.bin"
            ckpt_dir = tmp / "ckpt"

            base_cmd = [
                sys.executable,
                str(repo_root / "scripts" / "train_junkie_v2.py"),
                "--preset",
                "junkie-v2-toy",
                "--checkpoint_dir",
                str(ckpt_dir),
                "--fineweb_bin",
                str(bin_path),
                "--fineweb_sources",
                str(jsonl_path),
                "--batch_size",
                "1",
                "--grad_accum_steps",
                "1",
                "--seq_len",
                "32",
                "--sleep_every",
                "2",
                "--sleep_steps",
                "1",
                "--sleep_batch_size",
                "1",
                "--eval_every",
                "2",
                "--eval_batches",
                "1",
                "--save_every",
                "1",
                "--milestone_every",
                "0",
                "--log_every",
                "1",
                "--device",
                "cpu",
            ]

            subprocess.run([*base_cmd, "--total_steps", "2"], cwd=str(repo_root), capture_output=True, text=True, timeout=120, check=True)
            self.assertTrue(bin_path.is_file())
            self.assertTrue((ckpt_dir / "latest.pt").is_file())
            self.assertTrue((ckpt_dir / "metrics.jsonl").is_file())
            tel1 = json.loads((ckpt_dir / "telemetry.json").read_text(encoding="utf-8"))
            self.assertEqual(tel1["step"], 2)
            self.assertEqual(tel1["sleep_cycles"], 1)

            subprocess.run([*base_cmd, "--total_steps", "3", "--auto_resume"], cwd=str(repo_root), capture_output=True, text=True, timeout=120, check=True)
            tel2 = json.loads((ckpt_dir / "telemetry.json").read_text(encoding="utf-8"))
            self.assertEqual(tel2["step"], 3)


if __name__ == "__main__":
    unittest.main()

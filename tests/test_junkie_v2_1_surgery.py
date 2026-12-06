"""CPU unit & numerical parity tests for Junkie v2 -> v2.1 surgical upgrades and full-stack export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from lucid_machines.export.junkie_hf_export import export_junkie_v2_to_huggingface
from lucid_machines.inference import build_junkie_v2_from_checkpoint
from lucid_machines.model.junkie_surgery import (
    recycle_dormant_neurons,
    slice_experts_fine_grained,
    upgrade_junkie_v2_to_v2_1,
)
from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer
from lucid_machines.optim.centroid import CentroidSteerOptimizer
from scripts.heal_and_grpo_junkie_v2_1 import _DomainBalancedShardSampler


class TestJunkieV21Surgery(unittest.TestCase):
    def _tiny_v2(self) -> JunkieV2Transformer:
        torch.manual_seed(7)
        cfg = JunkieV2Config(
            vocab_size=96,
            hidden_dim=64,
            num_heads=4,
            head_dim=16,
            num_prelude_layers=1,
            num_loop_layers=2,
            num_coda_layers=1,
            num_experts=4,
            num_plastic_experts=1,
            top_k_experts=2,
            shared_expert=True,
            shared_expert_scale=0.5,
            expert_hidden_multiplier=4,
            factored_plastic_routing=True,
            loop_step_conditioning=True,
            default_loops=2,
            min_loops=1,
            max_loops=4,
            damping_alpha=0.5,
            rope_max_seq_len=128,
        )
        model = JunkieV2Transformer(cfg).float().eval()
        with torch.no_grad():
            model.set_recurrent_gate_value(0.25)
            for idx, blk in enumerate(model.loop_core):
                blk.ffn.expert_bias.copy_(torch.linspace(-0.05, 0.05, cfg.num_experts) * (idx + 1))
                if blk.ffn.loop_router_proj is not None:
                    blk.ffn.loop_router_proj.weight.fill_(0.02)
                    blk.ffn.loop_router_proj.bias.fill_(0.01)
        return model

    def test_fine_grained_expert_slicing_exact_identity(self) -> None:
        base = self._tiny_v2()
        inp = torch.tensor([[3, 12, 41, 8, 77, 15], [9, 22, 6, 51, 30, 84]], dtype=torch.long)

        with torch.no_grad():
            ref_logits = base(inp, num_loops=2, return_dict=True, update_stats=False).logits

        sliced = slice_experts_fine_grained(base, split_factor=4, symmetry_noise=0.0).eval()
        self.assertEqual(sliced.config.num_experts, 16)
        self.assertEqual(sliced.config.num_plastic_experts, 4)
        self.assertEqual(sliced.config.top_k_experts, 8)
        self.assertEqual(sliced.config.plastic_top_k, 4)
        self.assertEqual(sliced.config.expert_hidden_multiplier, 1)

        with torch.no_grad():
            sliced_logits = sliced(inp, num_loops=2, return_dict=True, update_stats=False).logits

        max_diff = float((ref_logits - sliced_logits).abs().max().item())
        self.assertLess(max_diff, 1e-4, f"Fine-grained expert slice step-0 drift too high: {max_diff}")

    def test_dormant_neuron_recycling_function_preserving(self) -> None:
        cal_ids = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], dtype=torch.long)
        for use_swiglu in (False, True):
            with self.subTest(use_swiglu=use_swiglu):
                model = self._tiny_v2()
                if use_swiglu:
                    from lucid_machines.model.junkie_surgery import upgrade_gelu_to_fast_swiglu

                    model = upgrade_gelu_to_fast_swiglu(model, up_noise=0.0)
                with torch.no_grad():
                    # Force the first 25% of hidden units in every routed expert strictly dormant
                    for blk in model.loop_core:
                        for exp in blk.ffn.experts:
                            n_dorm = blk.ffn.hidden_dim // 4
                            if use_swiglu:
                                exp.gate_proj.bias[:n_dorm].fill_(-40.0)
                            else:
                                exp[0].bias[:n_dorm].fill_(-40.0)
                    before = model(cal_ids, num_loops=2, return_dict=True, update_stats=False).logits

                stats = recycle_dormant_neurons(model, cal_ids, recycle_fraction=0.25, noise_scale=0.0)
                self.assertGreater(stats["recycled_neurons"], 0)
                self.assertGreater(stats["experts_updated"], 0)

                with torch.no_grad():
                    after = model(cal_ids, num_loops=2, return_dict=True, update_stats=False).logits
                max_diff = float((before - after).abs().max().item())
                self.assertLess(max_diff, 1e-4, f"Dormant recycling shifted logits by {max_diff}")

    def test_full_v2_1_surgery_forward_backward_and_per_token_halting(self) -> None:
        base = self._tiny_v2()
        ids = torch.tensor([[2, 11, 25, 44, 60, 72], [5, 18, 31, 49, 63, 81]], dtype=torch.long)
        upgraded, report = upgrade_junkie_v2_to_v2_1(
            base,
            calibration_ids=ids,
            split_factor=4,
            symmetry_noise=1e-4,
            recycle_fraction=0.10,
            recycle_noise=1e-3,
            use_swiglu=True,
            swiglu_up_noise=1e-4,
            use_delta_rule=True,
            coda_sdpa_alpha=0.5,
            per_token_halting=True,
        )
        self.assertEqual(report["num_experts"], 16)
        self.assertTrue(report["use_swiglu"])
        self.assertTrue(report["use_delta_rule"])
        self.assertTrue(report["coda_use_sdpa"])
        self.assertTrue(report["per_token_halting"])

        upgraded.train()
        opt = CentroidSteerOptimizer(upgraded, lr=1e-3, use_muon=True, use_triangular_core=True, use_8bit_base=False)
        opt.zero_grad(set_to_none=True)
        out = upgraded(ids[:, :-1], num_loops=2, targets=ids[:, 1:], return_dict=True, update_stats=True)
        loss = out.lm_loss
        self.assertIsNotNone(loss)
        self.assertTrue(bool(torch.isfinite(loss).item()))
        loss.backward()
        opt.step()

        upgraded.eval()
        upgraded.set_coda_sdpa_alpha(1.0)
        with torch.no_grad():
            halt_out = upgraded(ids, num_loops=3, adaptive_halt=True, return_dict=True, update_stats=False)
        self.assertEqual(tuple(halt_out.logits.shape), (2, 6, 96))
        self.assertTrue(bool(torch.isfinite(halt_out.logits).all().item()))

        ckpt = {"model_state_dict": upgraded.state_dict(), "model_config": dict(upgraded.config.__dict__)}
        reloaded = build_junkie_v2_from_checkpoint(ckpt, device=torch.device("cpu"), dtype=torch.float32, low_cpu_mem=True)
        self.assertTrue(reloaded.config.use_swiglu)
        self.assertTrue(reloaded.config.use_delta_rule)

    def test_v2_1_standalone_hf_export_logit_parity(self) -> None:
        base = self._tiny_v2()
        ids = torch.tensor([[4, 15, 29, 41, 55, 66]], dtype=torch.long)
        for alpha in (0.5, 1.0):
            with self.subTest(coda_sdpa_alpha=alpha):
                upgraded, _ = upgrade_junkie_v2_to_v2_1(
                    base,
                    calibration_ids=ids,
                    split_factor=4,
                    symmetry_noise=1e-4,
                    recycle_fraction=0.10,
                    use_swiglu=True,
                    use_delta_rule=True,
                    coda_sdpa_alpha=alpha,
                    per_token_halting=True,
                )
                upgraded.eval()
                with tempfile.TemporaryDirectory() as tmp:
                    out_dir = Path(tmp) / "hf_v2_1"
                    export_junkie_v2_to_huggingface(upgraded, out_dir, dtype="float32")
                    mod_code = (out_dir / "modeling_junkie_v2.py").read_text(encoding="utf-8")
                    self.assertNotIn("lucid_machines", mod_code)
                    self.assertTrue((out_dir / "vllm_serving.json").is_file())
                    vllm_cfg = json.loads((out_dir / "vllm_serving.json").read_text(encoding="utf-8"))
                    self.assertEqual(vllm_cfg["architecture"], "JunkieV2ForCausalLM")

                    hf_model = AutoModelForCausalLM.from_pretrained(str(out_dir), trust_remote_code=True).float().eval()
                    with torch.no_grad():
                        ref_logits = upgraded(ids, num_loops=2, return_dict=True, update_stats=False).logits
                        hf_logits = hf_model(input_ids=ids, use_cache=True).logits
                    max_diff = float((ref_logits - hf_logits).abs().max().item())
                    self.assertLess(max_diff, 1e-4, f"v2.1 HF export logit diff (alpha={alpha}) too high: {max_diff}")

    def test_domain_balanced_shard_sampler_validation_and_weights(self) -> None:
        with self.assertRaises(FileNotFoundError):
            _DomainBalancedShardSampler(
                "nonexistent_dir_a:0.5,nonexistent_dir_b:0.5",
                seq_len=16,
                vocab_size=96,
                allow_synthetic_fallback=False,
            )

        syn = _DomainBalancedShardSampler(
            "nonexistent_dir_a:0.5",
            seq_len=16,
            vocab_size=96,
            allow_synthetic_fallback=True,
        )
        sx, sy = syn.sample_batch(2, torch.device("cpu"))
        self.assertEqual(tuple(sx.shape), (2, 16))
        self.assertEqual(tuple(sy.shape), (2, 16))

        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / "dom1"
            d2 = Path(tmp) / "dom2"
            d1.mkdir()
            d2.mkdir()
            np.arange(0, 500, dtype=np.uint16).tofile(d1 / "shard_0000.bin")
            (np.arange(0, 500, dtype=np.uint16) % 20 + 70).astype(np.uint16).tofile(d2 / "shard_0000.bin")

            sampler = _DomainBalancedShardSampler(
                f"{d1}:0.80,{d2}:0.20",
                seq_len=16,
                vocab_size=96,
                seed=7,
            )
            self.assertEqual(len(sampler.domains), 2)
            self.assertAlmostEqual(sampler.domain_weights[0], 0.80, places=5)
            self.assertAlmostEqual(sampler.domain_weights[1], 0.20, places=5)
            bx, by = sampler.sample_batch(3, torch.device("cpu"))
            self.assertEqual(tuple(bx.shape), (3, 16))
            self.assertEqual(tuple(by.shape), (3, 16))
            val_batches = sampler.sample_val_batches(2, 2, torch.device("cpu"))
            self.assertEqual(len(val_batches), 2)
            self.assertEqual(tuple(val_batches[0][0].shape), (2, 16))


if __name__ == "__main__":
    unittest.main()

"""CPU tests for PointerCopyHead, standalone HF round-trip, and cognitive copy curriculum."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from lucid_machines.export.junkie_hf_export import export_junkie_v2_to_huggingface
from lucid_machines.inference import build_junkie_v2_from_checkpoint
from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer
from lucid_machines.model.pointer_copy import PointerCopyHead
from lucid_machines.optim.centroid import CentroidSteerOptimizer
from lucid_machines.trainer.copy_reading_curriculum import generate_cognitive_copy_examples


class PointerCopyAndCurriculumTests(unittest.TestCase):
    def test_pointer_copy_causality_and_chunked_loss_parity(self) -> None:
        torch.manual_seed(7)
        head = PointerCopyHead(hidden_dim=32, copy_dim=16)
        with torch.no_grad():
            nn.init.normal_(head.gate_proj.weight, std=0.3)
            nn.init.constant_(head.gate_proj.bias, -0.5)
        lm_head = nn.Linear(32, 64, bias=False)
        h_norm = torch.randn(2, 10, 32, requires_grad=True)
        input_ids = torch.randint(0, 64, (2, 10))
        targets = torch.randint(0, 64, (2, 10))
        targets[:, :2] = -100
        # Inject exact copies from earlier context
        targets[:, 5] = input_ids[:, 1]
        targets[:, 8] = input_ids[:, 3]

        # Causality check: modifying future input_ids does not alter prefix logits
        logits_base = lm_head(h_norm.detach())
        out_a, _, _, _ = head.fuse_logits(logits_base, h_norm.detach(), input_ids)
        ids_future_mod = input_ids.clone()
        ids_future_mod[:, 6:] = (ids_future_mod[:, 6:] + 7) % 64
        out_b, _, _, _ = head.fuse_logits(logits_base, h_norm.detach(), ids_future_mod)
        self.assertTrue(torch.allclose(out_a[:, :6], out_b[:, :6], atol=1e-6))

        # Exact parity between chunked loss (zero [B,T,V]) and full fused logits NLL
        full_logits, _, _, _ = head.fuse_logits(lm_head(h_norm), h_norm, input_ids)
        loss_full = F.cross_entropy(full_logits.float().reshape(-1, 64), targets.reshape(-1), ignore_index=-100)
        loss_chunked = head.compute_chunked_loss(
            h_norm, lm_head, input_ids, targets, chunk_size=3, ignore_index=-100
        )
        self.assertLess(abs(float(loss_full.item()) - float(loss_chunked.item())), 1e-4)

        loss_chunked.backward()
        self.assertIsNotNone(head.q_proj.weight.grad)
        self.assertIsNotNone(head.k_proj.weight.grad)
        self.assertIsNotNone(head.gate_proj.weight.grad)
        self.assertIsNotNone(head.gate_proj.bias.grad)
        self.assertTrue(torch.isfinite(head.gate_proj.bias.grad).all())

        # Edge cases: all ignore_index & out-of-vocab IDs
        all_ignored = torch.full_like(targets, -100)
        zero_loss = head.compute_chunked_loss(h_norm.detach(), lm_head, input_ids, all_ignored, ignore_index=-100)
        self.assertEqual(float(zero_loss.item()), 0.0)
        bad_ids = input_ids.clone()
        bad_ids[:, 0] = 999
        logits_bad, _, _, _ = head.fuse_logits(logits_base, h_norm.detach(), bad_ids)
        self.assertTrue(torch.isfinite(logits_bad).all())

    def test_junkie_v2_pointer_copy_grad_cache_and_hf_roundtrip(self) -> None:
        torch.manual_seed(11)
        cfg = JunkieV2Config(
            vocab_size=128,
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
            max_loops=4,
            use_swiglu=True,
            use_pointer_copy=True,
            pointer_copy_dim=16,
            coda_use_sdpa=True,
            coda_sdpa_alpha=1.0,
        )
        model = JunkieV2Transformer(cfg)
        with torch.no_grad():
            nn.init.normal_(model.pointer_copy_head.gate_proj.weight, std=0.2)
            nn.init.constant_(model.pointer_copy_head.gate_proj.bias, -0.5)

        x = torch.randint(0, 128, (2, 8))
        y = x.clone()
        opt = CentroidSteerOptimizer(
            model,
            lr=1e-3,
            rank=8,
            use_muon=True,
            use_triangular_core=True,
            use_8bit_base=False,
            param_roles={f"pointer_copy_head.{n}": "base" for n, _ in model.pointer_copy_head.named_parameters()},
        )
        out_tr = model(x, targets=y, num_loops=2, return_dict=True, use_chunked_ce=True, ce_chunk_size=4)
        self.assertIsNotNone(out_tr.lm_loss)
        out_tr.lm_loss.backward()
        self.assertIsNotNone(model.pointer_copy_head.gate_proj.bias.grad)
        opt.step()
        opt.zero_grad(set_to_none=True)

        # Checkpoint reload preserves PointerCopyHead automatically
        ckpt = {"model_state_dict": model.state_dict(), "model_config": dict(model.config.__dict__)}
        reloaded = build_junkie_v2_from_checkpoint(ckpt, device=torch.device("cpu"))
        self.assertIsNotNone(getattr(reloaded, "pointer_copy_head", None))
        reloaded.eval()
        with torch.no_grad():
            prefill = reloaded(x[:, :-1], num_loops=2, return_dict=True, use_cache=True)
            step_dec = reloaded(x[:, -1:], past_key_values=prefill.past_key_values, num_loops=2, return_dict=True, use_cache=True)
            full_ev = reloaded(x, num_loops=2, return_dict=True, use_cache=False)
        self.assertTrue(torch.allclose(step_dec.logits[:, -1], full_ev.logits[:, -1], atol=1e-4))

        # Standalone HF export round-trip with PointerCopyHead
        try:
            from transformers import AutoModelForCausalLM
        except ImportError:
            return
        with tempfile.TemporaryDirectory() as tmp_dir:
            exp_dir = Path(tmp_dir) / "hf_ptr"
            export_junkie_v2_to_huggingface(reloaded, exp_dir, dtype="float32", model_name="LucidMachines/Junkie-Ptr-Test")
            hf_model = AutoModelForCausalLM.from_pretrained(str(exp_dir), trust_remote_code=True)
            hf_model.eval()
            with torch.no_grad():
                hf_out = hf_model(x, num_loops=2)
                gen = hf_model.generate(x[:1, :4], max_new_tokens=3, do_sample=False)
            self.assertEqual(hf_out.logits.shape, full_ev.logits.shape)
            self.assertLess((hf_out.logits.float() - full_ev.logits.float()).abs().max().item(), 1e-4)
            self.assertEqual(gen.shape, (1, 7))

    def test_cognitive_copy_curriculum_sources(self) -> None:
        rows = generate_cognitive_copy_examples(n_examples=300, seed=123)
        self.assertEqual(len(rows), 300)
        sources = {r["source"] for r in rows}
        self.assertEqual(
            sources,
            {
                "lucid_copy_distractor",
                "lucid_copy_multihop",
                "lucid_copy_abstain",
                "lucid_calc_copy_tir",
                "lucid_python_copy_tir",
                "lucid_multiturn_memory",
            },
        )
        calc_rows = [r for r in rows if r["source"] == "lucid_calc_copy_tir"]
        self.assertTrue(any("<calc>" in r["messages"][-1]["content"] and "\\boxed{" in r["messages"][-1]["content"] for r in calc_rows))
        py_rows = [r for r in rows if r["source"] == "lucid_python_copy_tir"]
        self.assertTrue(any("```python" in r["messages"][-1]["content"] and "<python>" in r["messages"][-1]["content"] for r in py_rows))

    def test_pointer_copy_fp32_updates_under_bf16_model_and_centroid_steer(self) -> None:
        torch.manual_seed(23)
        cfg = JunkieV2Config(
            vocab_size=128,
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
            max_loops=4,
            use_swiglu=True,
            use_pointer_copy=False,
            coda_use_sdpa=True,
            coda_sdpa_alpha=1.0,
        )
        model = JunkieV2Transformer(cfg).to(dtype=torch.bfloat16)
        ptr_head = model.enable_pointer_copy(copy_dim=16)
        self.assertEqual(ptr_head.gate_proj.bias.dtype, torch.float32)
        self.assertEqual(ptr_head.q_proj.weight.dtype, torch.float32)
        self.assertAlmostEqual(float(ptr_head.gate_proj.bias.item()), -1.5, places=6)

        x = torch.randint(0, 128, (2, 12))
        y = x.clone()
        # Force targets to copy prefix tokens verbatim
        y[:, 6:] = x[:, :6]
        opt = CentroidSteerOptimizer(
            model,
            lr=1.2e-4,
            rank=8,
            use_muon=True,
            use_triangular_core=True,
            use_8bit_base=False,
            param_roles={f"pointer_copy_head.{n}": "base" for n, _ in ptr_head.named_parameters()},
        )
        bias_before = float(ptr_head.gate_proj.bias.item())
        out = model(x, targets=y, num_loops=2, return_dict=True, use_chunked_ce=True, ce_chunk_size=4)
        self.assertIsNotNone(out.lm_loss)
        out.lm_loss.backward()
        grad = ptr_head.gate_proj.bias.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(abs(float(grad.item())), 0.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        bias_after = float(ptr_head.gate_proj.bias.item())
        self.assertGreater(abs(bias_after - bias_before), 1e-5)


if __name__ == "__main__":
    unittest.main()

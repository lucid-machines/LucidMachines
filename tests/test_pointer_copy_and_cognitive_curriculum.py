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

    def test_pointer_copy_2gram_span_supervision_opens_gate_and_surprise_coupling(self) -> None:
        torch.manual_seed(31)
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
            pointer_copy_aux_weight=0.5,
            pointer_copy_gate_weight=0.5,
            coda_use_sdpa=True,
            coda_sdpa_alpha=1.0,
        )
        model = JunkieV2Transformer(cfg).float()
        ptr_head = model.pointer_copy_head
        assert ptr_head is not None

        # Prompt contains entity span [42, 77, 88]; assistant answer repeats [42, 77, 88].
        seq = torch.tensor(
            [
                [10, 11, 42, 77, 88, 12, 13, 14, 15, 42, 77, 88, 95],
                [20, 21, 51, 62, 73, 22, 23, 24, 25, 51, 62, 73, 96],
            ],
            dtype=torch.long,
        )
        x = seq[:, :-1]
        y = seq[:, 1:].clone()
        y[:, :8] = -100  # answer targets start predicting [42, 77, 88, 95/96]

        head = model.final_head
        ptr_opt = torch.optim.AdamW(ptr_head.parameters(), lr=5e-2, weight_decay=0.0)
        core_opt = torch.optim.AdamW([p for n, p in model.named_parameters() if not n.startswith("pointer_copy_head.") and p.requires_grad], lr=5e-4)

        with torch.no_grad():
            h_conv0 = model(x, num_loops=2, return_dict=True).converged_hidden
            assert h_conv0 is not None
            h_norm0 = model._run_coda_norm(h_conv0, update_stats=False)
            attn0, _, _, _ = ptr_head.compute_copy_weights(h_norm0, x, jev_surprise=1.0)
            p_span0 = float((0.5 * (attn0[0, 9, 3] + attn0[0, 10, 4])).item())
            eff_gate0 = float((ptr_head.gate_proj.bias + ptr_head.surprise_gate_scale * 1.0).item())

        for step in range(15):
            ptr_opt.zero_grad()
            core_opt.zero_grad()
            out = model(x, targets=y, num_loops=2, return_dict=True, use_chunked_ce=True, ce_chunk_size=16)
            assert out.lm_loss is not None
            out.lm_loss.backward()
            if step == 0:
                self.assertIsNotNone(ptr_head.q_proj.weight.grad)
                self.assertIsNotNone(ptr_head.k_proj.weight.grad)
                self.assertIsNotNone(ptr_head.gate_proj.bias.grad)
                self.assertIsNotNone(ptr_head.surprise_gate_scale.grad)
                self.assertGreater(float(ptr_head.surprise_gate_scale.grad.abs().item()), 0.0)
            ptr_opt.step()
            core_opt.step()

        with torch.no_grad():
            h_conv1 = model(x, num_loops=2, return_dict=True).converged_hidden
            assert h_conv1 is not None
            h_norm1 = model._run_coda_norm(h_conv1, update_stats=False)
            attn1, _, _, _ = ptr_head.compute_copy_weights(h_norm1, x, jev_surprise=1.0)
            p_span1 = float((0.5 * (attn1[0, 9, 3] + attn1[0, 10, 4])).item())
            eff_gate1 = float((ptr_head.gate_proj.bias + ptr_head.surprise_gate_scale * 1.0).item())
        self.assertGreater(p_span1, p_span0)
        self.assertGreater(eff_gate1, eff_gate0)
        self.assertNotAlmostEqual(float(ptr_head.surprise_gate_scale.item()), 0.0, places=4)
        self.assertIs(head.weight, model.token_embed.weight)

    def test_pointer_copy_checkpoint_backward_compat_without_surprise_scale(self) -> None:
        torch.manual_seed(37)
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
        m_ref = JunkieV2Transformer(cfg).eval()
        sd = {k: v.clone() for k, v in m_ref.state_dict().items()}
        sd.pop("pointer_copy_head.surprise_gate_scale", None)

        m_loaded = JunkieV2Transformer(cfg).eval()
        res = m_loaded.load_state_dict(sd, strict=False)
        self.assertEqual(res.missing_keys, ["pointer_copy_head.surprise_gate_scale"])
        self.assertEqual(res.unexpected_keys, [])
        assert m_loaded.pointer_copy_head is not None
        self.assertAlmostEqual(float(m_loaded.pointer_copy_head.surprise_gate_scale.item()), 0.0, places=7)

        x = torch.randint(0, 128, (2, 10))
        with torch.no_grad():
            ref_logits = m_ref(x, num_loops=2, return_dict=True).logits
            loaded_logits = m_loaded(x, num_loops=2, return_dict=True).logits
        self.assertTrue(torch.allclose(ref_logits, loaded_logits, atol=1e-6))


if __name__ == "__main__":
    unittest.main()

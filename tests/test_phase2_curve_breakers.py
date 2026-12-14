"""CPU unit tests for Phase 2 Curve-Breakers:
1. Batched All-Expert QLoRA over NVFP4 SwiGLU experts + exact merge-on-export.
2. Lucid Selective-Token Loss (loop-gain & rho-excess token masking).
3. 4-Step Chunked Multi-Token Prediction (MultiTokenPredictionHead).
4. Retrieval-in-Context prompt injection helper.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evolve_junkie_v2 import _export_standard_state_dict  # noqa: E402
from train_junkie_v4_chat_sft import _inject_retrieval_context_into_messages  # noqa: E402

from lucid_machines.kernels.fast_cross_entropy import (  # noqa: E402
    build_selective_token_targets,
    chunked_cross_entropy_from_hidden,
    compute_per_token_nll_from_hidden,
    selective_chunked_cross_entropy_from_hidden,
    selective_chunked_cross_entropy_with_metrics,
)
from lucid_machines.model.fp4 import convert_to_nvfp4  # noqa: E402
from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer  # noqa: E402
from lucid_machines.model.mtp import MultiTokenPredictionHead  # noqa: E402
from lucid_machines.model.norms import RMSNorm  # noqa: E402


def _tiny_swiglu_junkie() -> JunkieV2Transformer:
    cfg = JunkieV2Config(
        vocab_size=128,
        hidden_dim=64,
        num_heads=4,
        head_dim=16,
        num_prelude_layers=1,
        num_loop_layers=2,
        num_coda_layers=1,
        num_experts=4,
        num_plastic_experts=0,
        top_k_experts=2,
        shared_expert=True,
        shared_expert_scale=0.5,
        expert_hidden_multiplier=2,
        default_loops=2,
        min_loops=1,
        max_loops=4,
        use_swiglu=True,
        coda_use_sdpa=True,
        coda_sdpa_alpha=1.0,
    )
    return JunkieV2Transformer(cfg).float()


class TestPhase2CurveBreakers(unittest.TestCase):
    def test_expert_qlora_step0_identity_gradients_and_exact_merge_export(self) -> None:
        torch.manual_seed(42)
        model = _tiny_swiglu_junkie()
        # Pack ALL 4 experts per layer into 4-bit NVFP4 and freeze base weights
        for blk in model.loop_core:
            for exp in blk.ffn.experts:
                convert_to_nvfp4(exp, hadamard=False, protect_sensitive=False)
        for p in model.parameters():
            p.requires_grad_(False)

        x = torch.randint(1, 128, (2, 12), dtype=torch.long)
        y = torch.randint(1, 128, (2, 12), dtype=torch.long)

        model.eval()
        with torch.no_grad():
            base_logits = model(x, num_loops=2, return_dict=True, update_stats=False).logits

        n_lora = model.enable_expert_qlora(rank=4, alpha=8.0, dtype=torch.float32)
        self.assertGreater(n_lora, 0)
        with torch.no_grad():
            step0_logits = model(x, num_loops=2, return_dict=True, update_stats=False).logits
        self.assertLess(float((step0_logits - base_logits).abs().max().item()), 1e-5)

        # Train ONLY the grouped expert QLoRA adapters while base NVFP4 weights stay frozen
        model.train()
        opt = torch.optim.AdamW(model.expert_qlora_parameters(), lr=2e-2)
        for step in range(4):
            opt.zero_grad()
            out = model(x, targets=y, num_loops=2, return_dict=True, use_chunked_ce=True, ce_chunk_size=16)
            assert out.lm_loss is not None
            out.lm_loss.backward()
            if step == 0:
                b_grads = [
                    p.grad.abs().sum().item()
                    for n, p in model.named_parameters()
                    if ".expert_lora_" in n and n.endswith("_B") and p.grad is not None
                ]
                self.assertEqual(len(b_grads), 6)  # 2 loop layers x 3 projections
                self.assertTrue(all(g > 0.0 for g in b_grads))
            opt.step()

        model.eval()
        with torch.no_grad():
            trained_logits = model(x, num_loops=2, return_dict=True, update_stats=False).logits
        self.assertGreater(float((trained_logits - base_logits).abs().max().item()), 1e-3)

        # Export merged BF16 standard state_dict -> zero expert_lora_* keys & matching logits
        merged_sd = _export_standard_state_dict(model)
        self.assertFalse(any(".expert_lora_" in k for k in merged_sd))

        clean_model = JunkieV2Transformer(model.config).to(dtype=torch.bfloat16)
        res = clean_model.load_state_dict(merged_sd, strict=False)
        self.assertEqual(res.unexpected_keys, [])
        clean_model = clean_model.float().eval()
        with torch.no_grad():
            merged_logits = clean_model(x, num_loops=2, return_dict=True, update_stats=False).logits
        # BF16 cast in _export_standard_state_dict allows tiny bf16 quantization diff (~1e-2)
        self.assertLess(float((merged_logits - trained_logits).abs().max().item()), 5e-2)

    def test_lucid_selective_token_loss_loop_gain_and_rho_excess(self) -> None:
        torch.manual_seed(13)
        targets = torch.arange(1, 21, dtype=torch.long).reshape(2, 10)
        targets[0, 0] = -100  # masked prompt token

        # Create easy filler tokens (0.05), informative tokens (2.5), and one noise outlier (12.0)
        deep_nll = torch.full((2, 10), 0.05)
        deep_nll[0, 5:9] = 2.5
        deep_nll[1, 3:7] = 2.8
        deep_nll[1, 9] = 12.0  # outlier

        # Shallow loop had higher loss on informative tokens -> strong loop gain
        ref_nll = deep_nll.clone()
        ref_nll[0, 5:9] = 5.0
        ref_nll[1, 3:7] = 5.5

        masked = build_selective_token_targets(targets, deep_nll, ref_nll, keep_ratio=0.5, mode="loop_gain")
        self.assertEqual(int(masked[0, 0].item()), -100)
        n_kept = int((masked != -100).sum().item())
        self.assertEqual(n_kept, 10)  # round(19 * 0.5) = 10
        # All 8 high-gain informative tokens must be kept
        self.assertTrue(bool((masked[0, 5:9] != -100).all().item()))
        self.assertTrue(bool((masked[1, 3:7] != -100).all().item()))

        # End-to-end gradient test via selective_chunked_cross_entropy_from_hidden
        h = torch.randn(2, 10, 32, requires_grad=True)
        h_shallow = torch.randn(2, 10, 32)
        lm_head = nn.Linear(32, 64, bias=False)
        loss, kept_frac = selective_chunked_cross_entropy_from_hidden(
            h, lm_head, targets, shallow_hidden=h_shallow, keep_ratio=0.5, mode="loop_gain", chunk_size=8
        )
        self.assertTrue(bool(torch.isfinite(loss).item()))
        self.assertAlmostEqual(kept_frac, 10.0 / 19.0, places=4)
        loss.backward()
        self.assertIsNotNone(h.grad)
        self.assertIsNotNone(lm_head.weight.grad)
        self.assertTrue(bool(torch.isfinite(h.grad).all().item()))

        selected = build_selective_token_targets(
            targets, compute_per_token_nll_from_hidden(h, lm_head, targets, chunk_size=8),
            compute_per_token_nll_from_hidden(h_shallow, lm_head, targets, chunk_size=8),
            keep_ratio=0.5, mode="loop_gain",
        )
        reference = nn.functional.cross_entropy(lm_head(h).flatten(0, 1), selected.flatten())
        torch.testing.assert_close(loss, reference)
        dh, dw = torch.autograd.grad(reference, (h, lm_head.weight))
        torch.testing.assert_close(h.grad, dh)
        torch.testing.assert_close(lm_head.weight.grad, dw)

        empty, fraction = selective_chunked_cross_entropy_from_hidden(h, lm_head, torch.full_like(targets, -100))
        self.assertEqual((empty.item(), fraction), (0.0, 0.0))
        for grad in torch.autograd.grad(empty, (h, lm_head.weight)):
            self.assertEqual(grad.count_nonzero().item(), 0)

        # Hybrid mode retains BOTH high-loop-gain tokens AND hard learnable tokens (gain==0, high loss)
        hard_deep = torch.full((2, 10), 0.1)
        hard_deep[0, 2] = 4.0  # hard learnable token where Loop 1 and Loop T both struggle (gain=0)
        hard_deep[1, 5] = 2.0  # loop-improvable token
        hard_ref = hard_deep.clone()
        hard_ref[1, 5] = 6.0  # strong loop gain
        masked_hyb = build_selective_token_targets(targets, hard_deep, hard_ref, keep_ratio=0.3, mode="hybrid_loop_loss")
        self.assertNotEqual(int(masked_hyb[0, 2].item()), -100)
        self.assertNotEqual(int(masked_hyb[1, 5].item()), -100)

        # Full-token NLL telemetry matches exact full-token CE within 1e-4
        h2 = torch.randn(2, 10, 32, requires_grad=True)
        exact_full = float(chunked_cross_entropy_from_hidden(h2, lm_head, targets, chunk_size=8).detach().item())
        _, kept_hyb, full_nll = selective_chunked_cross_entropy_with_metrics(
            h2, lm_head, targets, shallow_hidden=h_shallow, keep_ratio=0.5, mode="hybrid_loop_loss", chunk_size=8
        )
        self.assertAlmostEqual(kept_hyb, 10.0 / 19.0, places=4)
        self.assertAlmostEqual(full_nll, exact_full, places=4)

    def test_multi_token_prediction_head_4_horizons_zero_init_and_grads(self) -> None:
        torch.manual_seed(29)
        mtp = MultiTokenPredictionHead(hidden_dim=32, num_horizons=4)
        final_norm = RMSNorm(32)
        lm_head = nn.Linear(32, 64, bias=False)
        coda_h = torch.randn(2, 12, 32, requires_grad=True)
        targets = torch.randint(0, 64, (2, 12), dtype=torch.long)
        targets[:, :4] = -100  # assistant-only boundary

        loss = mtp.compute_loss(coda_h, lm_head, targets, final_norm, chunk_size=8, ignore_index=-100)
        self.assertTrue(bool(torch.isfinite(loss).item()))
        self.assertGreater(float(loss.item()), 0.0)
        loss.backward()
        self.assertIsNotNone(coda_h.grad)
        self.assertTrue(bool(torch.isfinite(coda_h.grad).all().item()))
        for proj in mtp.projs:
            self.assertIsNotNone(proj.weight.grad)
            self.assertGreater(float(proj.weight.grad.abs().sum().item()), 0.0)

    def test_retrieval_in_context_injection_helper(self) -> None:
        msgs = [
            {"role": "user", "content": "Where is Station Helios-9?"},
            {"role": "assistant", "content": "Oslo."},
        ]
        with mock.patch("train_junkie_v4_chat_sft.retrieve_rag_context", return_value="<memory>Helios-9 is in Oslo.</memory>"):
            injected = _inject_retrieval_context_into_messages(msgs, model=object(), tok=object(), memory=object())
        self.assertTrue(injected[0]["content"].startswith("<memory>Helios-9 is in Oslo.</memory>"))
        self.assertIn("Where is Station Helios-9?", injected[0]["content"])

        # Should not double-inject if <memory> is already present
        with mock.patch("train_junkie_v4_chat_sft.retrieve_rag_context", return_value="<memory>DUP</memory>") as mocked:
            again = _inject_retrieval_context_into_messages(injected, model=object(), tok=object(), memory=object())
        mocked.assert_not_called()
        self.assertEqual(again[0]["content"], injected[0]["content"])


if __name__ == "__main__":
    unittest.main()

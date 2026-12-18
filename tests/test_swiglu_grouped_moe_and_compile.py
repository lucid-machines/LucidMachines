"""CPU tests for Batched SwiGLUFFN MoE parity and torch.compile-safe block checkpointing."""

from __future__ import annotations

import copy
import os
import unittest
from unittest.mock import patch

import torch

import lucid_machines.model.moe as moe_mod
from lucid_machines.kernels.fast_nvfp4 import (
    nvfp4_dequantize,
    nvfp4_dequantize_3d,
    nvfp4_dequantize_into,
    nvfp4_quantize,
)
from lucid_machines.model.block import TransformerBlock
from lucid_machines.model.fp4 import convert_to_nvfp4
from lucid_machines.model.moe import MoE_FFN


class SwiGLUMoEAndCompileTests(unittest.TestCase):
    def test_nvfp4_dispatch_does_not_unpack_weights(self):
        model = MoE_FFN(dim=32, num_experts=4, top_k=2, use_swiglu=True).eval()
        convert_to_nvfp4(model.experts, hadamard=True)
        with patch.object(moe_mod.NVFP4Linear, "weight", new_callable=unittest.mock.PropertyMock) as weight:
            weight.side_effect = AssertionError("Dispatch decompressed a packed weight")
            self.assertFalse(model._has_fp8_weights())
            self.assertFalse(model._check_swiglu_batchable()[0])
            self.assertTrue(model._check_swiglu_nvfp4_batchable()[0])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.no_grad()
    def test_selected_nvfp4_decode_matches_generic_routing(self):
        if not moe_mod.fused_swiglu_moe_enabled_for(torch.device("cuda"), torch.float16):
            self.skipTest("Triton disabled")
        torch.manual_seed(41)
        for rotate, dtype in ((False, torch.float16), (True, torch.float16), (True, torch.float32)):
            model = MoE_FFN(dim=80, num_experts=4, top_k=2, use_swiglu=True,
                            shared_expert=True, shared_scale=0.5).eval().cuda().to(dtype)
            for expert in model.experts:
                convert_to_nvfp4(expert, hadamard=rotate, protect_sensitive=True)
            x = torch.randn(1, 1, 80, device="cuda", dtype=dtype)
            with patch.dict(os.environ, LUCID_MACHINES_DISABLE_TRITON_MOE="1"):
                expected = model(x)
            actual = model(x)
            self.assertIsNotNone(model._nvfp4_decode_plan)
            torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.02)

    @torch.no_grad()
    def test_decode_reloads_replaced_middle_projection(self):
        model = MoE_FFN(dim=32, num_experts=4, top_k=2, use_swiglu=True).eval()
        x = torch.randn(1, 32)
        for expert in model.experts:
            for layer in (expert.gate_proj, expert.up_proj, expert.down_proj):
                layer.bias = None
        model._get_swiglu_weight_stacks(x, False, False, False)
        proj = model.experts[1].up_proj
        proj.weight = torch.nn.Parameter(torch.ones_like(proj.weight))
        stacks = model._get_swiglu_weight_stacks(x, False, False, False)
        torch.testing.assert_close(stacks[2][1], proj.weight)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.no_grad()
    def test_fused_decode_matches_selected_and_shared_experts(self):
        if not moe_mod.fused_swiglu_moe_enabled_for(torch.device("cuda"), torch.float16):
            self.skipTest("Triton disabled")
        torch.manual_seed(17)
        model = MoE_FFN(dim=80, num_experts=4, top_k=2, use_swiglu=True,
                        shared_expert=True, shared_scale=0.5).cuda().half().eval()
        ids = torch.tensor([3, 1], device="cuda")
        weights = torch.tensor([0.7, 0.3], device="cuda")
        for _ in range(2):
            x = torch.randn(1, 80, device="cuda", dtype=torch.float16)
            expected = 0.7 * model.experts[3](x) + 0.3 * model.experts[1](x) + 0.5 * model.shared(x)
            actual = model._try_fast_single_token_decode(x, ids, weights)
            torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.01)
            model.experts[1].up_proj.weight.zero_()

    def _assert_swiglu_parity(self, *, bias: bool) -> None:
        torch.manual_seed(17)
        ref = MoE_FFN(
            dim=32,
            num_experts=6,
            top_k=2,
            use_swiglu=True,
            shared_expert=True,
            shared_scale=0.5,
        )
        # Ensure bias setting matches both tested modes
        if not bias:
            for e in ref.experts:
                e.gate_proj.bias = None
                e.up_proj.bias = None
                e.down_proj.bias = None
        batched = copy.deepcopy(ref)
        ref._check_swiglu_batchable = lambda **kwargs: (False, False, False, False)  # type: ignore[method-assign]

        ref.train()
        batched.train()
        # N_tok=4 <= capacity=4 so neither path drops tokens differently
        x_base = torch.randn(2, 2, 32)
        x_ref = x_base.clone().detach().requires_grad_(True)
        x_bat = x_base.clone().detach().requires_grad_(True)

        y_ref = ref(x_ref, update_stats=True)
        y_bat = batched(x_bat, update_stats=True)
        self.assertLess((y_ref - y_bat).abs().max().item(), 1e-4)

        w_loss = torch.randn_like(y_ref)
        (y_ref * w_loss).sum().backward()
        (y_bat * w_loss).sum().backward()
        self.assertLess((x_ref.grad - x_bat.grad).abs().max().item(), 1e-4)

        for idx, (e_r, e_b) in enumerate(zip(ref.experts, batched.experts)):
            for attr in ("gate_proj", "up_proj", "down_proj"):
                w_r = getattr(e_r, attr).weight.grad
                w_b = getattr(e_b, attr).weight.grad
                if w_r is None:
                    self.assertTrue(w_b is None or float(w_b.abs().max().item()) == 0.0)
                else:
                    self.assertIsNotNone(w_b, f"missing grad on expert {idx}.{attr}")
                    self.assertLess((w_r - w_b).abs().max().item(), 1e-4)

        # Single-token decode parity (eval mode, N_tok=1)
        ref.eval()
        batched.eval()
        with torch.no_grad():
            x_tok = torch.randn(1, 1, 32)
            out_r1 = ref(x_tok, update_stats=False)
            out_b1 = batched(x_tok, update_stats=False)
        self.assertLess((out_r1 - out_b1).abs().max().item(), 1e-4)

    def test_swiglu_batched_moe_forward_backward_parity(self) -> None:
        self._assert_swiglu_parity(bias=True)
        self._assert_swiglu_parity(bias=False)

    def test_block_checkpointing_torch_compile_safe(self) -> None:
        torch.manual_seed(29)
        for dense_only in (False, True):
            blk = TransformerBlock(
                dim=32,
                heads=4,
                layer_idx=0,
                vocab_size=64,
                exit_layers=[],
                num_experts=4,
                top_k_experts=2,
                use_moe=True,
                use_swiglu=True,
            )
            if dense_only:
                blk.ffn.dense_core_only = True
            blk._use_gradient_checkpointing = True
            blk._grad_ckpt_mode = "half"
            blk.train()

            # Eager with checkpointing
            x_e = torch.randn(2, 4, 32, requires_grad=True)
            out_e, _, _ = blk(x_e, update_stats=False)
            out_e.sum().backward()
            self.assertIsNotNone(x_e.grad)

            # torch.compile (backend="eager" tests full Dynamo trace over checkpoint kwargs)
            if hasattr(torch, "compile"):
                compiled_blk = torch.compile(blk, backend="eager")
                x_c = torch.randn(2, 4, 32, requires_grad=True)
                out_c, _, _ = compiled_blk(x_c, update_stats=False)
                out_c.sum().backward()
                self.assertIsNotNone(x_c.grad)

    def test_nvfp4_dequantize_into_and_3d_parity(self) -> None:
        torch.manual_seed(41)
        w3d = torch.randn(4, 16, 32, dtype=torch.float32)
        p_list, s_list = [], []
        for i in range(4):
            p_i, s_i = nvfp4_quantize(w3d[i])
            p_list.append(p_i)
            s_list.append(s_i)
        p3 = torch.stack(p_list, dim=0)
        s3 = torch.stack(s_list, dim=0)

        deq_3d = nvfp4_dequantize_3d(p3, s3, dtype=torch.float32)
        deq_into = torch.empty((4, 16, 32), dtype=torch.float32)
        nvfp4_dequantize_into(p3, s3, deq_into)
        ref = torch.stack([nvfp4_dequantize(p_list[i], s_list[i], dtype=torch.float32) for i in range(4)], dim=0)
        self.assertTrue(torch.allclose(deq_3d, ref, atol=1e-6))
        self.assertTrue(torch.allclose(deq_into, ref, atol=1e-6))

    def _assert_nvfp4_moe_parity(self, *, hadamard: bool, hybrid_plastic: bool) -> None:
        torch.manual_seed(53 + int(hadamard) * 7 + int(hybrid_plastic) * 13)
        batched = MoE_FFN(
            dim=32,
            num_experts=4,
            top_k=2,
            use_swiglu=True,
            shared_expert=True,
            shared_scale=0.5,
        )
        n_fp4 = 3 if hybrid_plastic else 4
        for idx in range(n_fp4):
            convert_to_nvfp4(batched.experts[idx], hadamard=hadamard, protect_sensitive=True)
            for p in batched.experts[idx].parameters():
                p.requires_grad_(False)

        ok, e_fp4, _, _, _, hg, hu, hd = batched._check_swiglu_nvfp4_batchable()
        self.assertTrue(ok)
        self.assertEqual(e_fp4, n_fp4)
        self.assertEqual((hg, hu, hd), (hadamard, hadamard, hadamard))

        ref = copy.deepcopy(batched)
        ref._check_swiglu_nvfp4_batchable = lambda: (False, 0, False, False, False, False, False, False)  # type: ignore[method-assign]

        old_mult = moe_mod.MOE_CAPACITY_MULTIPLIER
        moe_mod.MOE_CAPACITY_MULTIPLIER = 4.0
        try:
            ref.train()
            batched.train()
            x_base = torch.randn(2, 2, 32)
            x_ref = x_base.clone().detach().requires_grad_(True)
            x_bat = x_base.clone().detach().requires_grad_(True)

            y_ref = ref(x_ref, update_stats=True)
            y_bat = batched(x_bat, update_stats=True)
            self.assertLess((y_ref - y_bat).abs().max().item(), 1e-4)

            loss_w = torch.randn_like(y_ref)
            (y_ref * loss_w).sum().backward()
            (y_bat * loss_w).sum().backward()
            self.assertLess((x_ref.grad - x_bat.grad).abs().max().item(), 1e-4)
            self.assertLess((ref.router.weight.grad - batched.router.weight.grad).abs().max().item(), 1e-4)

            if hybrid_plastic:
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    pr = getattr(ref.experts[3], attr)
                    pb = getattr(batched.experts[3], attr)
                    self.assertIsNotNone(pr.weight.grad)
                    self.assertIsNotNone(pb.weight.grad)
                    self.assertLess((pr.weight.grad - pb.weight.grad).abs().max().item(), 1e-4)
                    self.assertLess((pr.bias.grad - pb.bias.grad).abs().max().item(), 1e-4)

            ref.eval()
            batched.eval()
            with torch.no_grad():
                x_eval = torch.randn(2, 4, 32)
                self.assertLess((ref.sparse_forward(x_eval) - batched.sparse_forward(x_eval)).abs().max().item(), 1e-4)
                x_one = torch.randn(1, 1, 32)
                self.assertLess((ref(x_one, update_stats=False) - batched(x_one, update_stats=False)).abs().max().item(), 1e-4)
                self.assertLess((ref.sparse_forward(x_one) - batched.sparse_forward(x_one)).abs().max().item(), 1e-4)
        finally:
            moe_mod.MOE_CAPACITY_MULTIPLIER = old_mult

    def test_nvfp4_batched_swiglu_all_frozen_forward_backward_and_sparse_parity(self) -> None:
        self._assert_nvfp4_moe_parity(hadamard=False, hybrid_plastic=False)
        self._assert_nvfp4_moe_parity(hadamard=True, hybrid_plastic=False)

    def test_nvfp4_hybrid_split_plasticity_swiglu_forward_and_grad_parity(self) -> None:
        self._assert_nvfp4_moe_parity(hadamard=False, hybrid_plastic=True)
        self._assert_nvfp4_moe_parity(hadamard=True, hybrid_plastic=True)


if __name__ == "__main__":
    unittest.main()

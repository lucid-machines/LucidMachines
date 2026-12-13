"""CPU tests for Batched SwiGLUFFN MoE parity and torch.compile-safe block checkpointing."""

from __future__ import annotations

import copy
import unittest

import torch

from lucid_machines.model.block import TransformerBlock
from lucid_machines.model.moe import MoE_FFN


class SwiGLUMoEAndCompileTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()

"""CPU unit tests for unitary geodesic loop evolution, interference blending, and low-rank tensor cartridges."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lucid_machines.model.engram_memory import DeltaNetMemoryCartridge
from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer
from lucid_machines.model.memory_cpu import DeltaNetCartridgeBank
from lucid_machines.model.tensor_cartridge import (
    compress_state_tensor,
    decompress_state_tensor,
    interference_blend_states,
)


def _tiny_unitary_cfg(**kwargs) -> JunkieV2Config:
    base = dict(
        vocab_size=256,
        hidden_dim=64,
        num_heads=4,
        head_dim=16,
        num_prelude_layers=1,
        num_loop_layers=1,
        num_coda_layers=1,
        num_experts=4,
        num_plastic_experts=2,
        top_k_experts=2,
        default_loops=4,
        max_loops=8,
        use_swiglu=True,
        use_delta_rule=True,
        unitary_loop_evolution=True,
    )
    base.update(kwargs)
    return JunkieV2Config(**base)


class TestTensorCartridgeAndUnitaryLoops(unittest.TestCase):
    def test_unitary_geodesic_loop_preserves_norms_and_gradients(self) -> None:
        torch.manual_seed(11)
        model = JunkieV2Transformer(_tiny_unitary_cfg())
        with torch.no_grad():
            model.recurrent_gate.fill_(1.5)
        inp = torch.randint(0, 256, (2, 10), dtype=torch.long)
        tgt = torch.randint(0, 256, (2, 10), dtype=torch.long)

        out = model(
            inp,
            targets=tgt,
            num_loops=8,
            adaptive_halt=False,
            collect_loop_hiddens=True,
            return_dict=True,
        )
        self.assertEqual(len(out.loop_hiddens), 8)
        ref_norm = torch.linalg.vector_norm(out.loop_hiddens[0].detach().float(), dim=-1)
        for t_idx in range(1, 8):
            cur_norm = torch.linalg.vector_norm(out.loop_hiddens[t_idx].detach().float(), dim=-1)
            rel_err = ((cur_norm - ref_norm).abs() / ref_norm.clamp_min(1e-6)).max().item()
            self.assertLess(rel_err, 1e-4, f"Norm drift at loop {t_idx + 1}: rel_err={rel_err}")

        out.lm_loss.backward()
        self.assertIsNotNone(model.recurrent_gate.grad)
        self.assertTrue(bool(torch.isfinite(model.recurrent_gate.grad).all().item()))

    def test_interference_blending_cancels_anti_alignment(self) -> None:
        torch.manual_seed(23)
        s1 = torch.randn(1, 4, 16, 16)
        s_anti = -s1.clone()

        blended_intf = interference_blend_states([s1, s_anti], [0.7, 0.3])
        cos_intf = F.cosine_similarity(blended_intf.reshape(-1), s1.reshape(-1), dim=0).item()
        self.assertGreater(cos_intf, 0.999)

        # Verify orthogonal secondary component is preserved without canceling s1
        s_orth = torch.randn(1, 4, 16, 16)
        proj = ((s_orth * s1).sum(dim=(-2, -1), keepdim=True) / (s1 * s1).sum(dim=(-2, -1), keepdim=True)) * s1
        s_orth = s_orth - proj
        blended_orth = interference_blend_states([s1, s_orth], [0.7, 0.3])
        expected = 0.7 * s1 + 0.3 * s_orth
        self.assertLess((blended_orth - expected).abs().max().item(), 1e-5)

        c1 = DeltaNetMemoryCartridge(hidden_dim=64, num_heads=4, head_dim=16)
        c2 = DeltaNetMemoryCartridge(hidden_dim=64, num_heads=4, head_dim=16)
        c1.set_state("loop_core", 0, s1)
        c2.set_state("loop_core", 0, s_anti)
        lin = DeltaNetMemoryCartridge.blend([c1, c2], weights=[0.7, 0.3], mode="linear")
        lin_ratio = lin.get_state("loop_core", 0, batch_size=1, device=torch.device("cpu"), dtype=torch.float32).norm() / s1.norm()
        intf = DeltaNetMemoryCartridge.blend([c1, c2], weights=[0.7, 0.3], mode="interference")
        intf_ratio = intf.get_state("loop_core", 0, batch_size=1, device=torch.device("cpu"), dtype=torch.float32).norm() / s1.norm()
        self.assertAlmostEqual(float(lin_ratio.item()), 0.4, places=2)
        self.assertGreater(float(intf_ratio.item()), 0.69)

    def test_low_rank_tensor_cartridge_compression_and_bank_roundtrip(self) -> None:
        torch.manual_seed(37)
        # Construct rank-12 synthetic DeltaNet state matrices
        u_true = torch.randn(1, 8, 64, 12)
        v_true = torch.randn(1, 8, 12, 64)
        low_rank_64 = torch.matmul(u_true, v_true)

        factors = compress_state_tensor(low_rank_64, rank=16, min_energy=0.99)
        self.assertLessEqual(int(factors["rank"]), 16)
        self.assertGreater(float(factors["energy_retained"]), 0.99)
        recon = decompress_state_tensor(factors, device="cpu", dtype=torch.float32)
        rel_err = float((recon - low_rank_64).norm() / low_rank_64.norm())
        self.assertLess(rel_err, 0.02)

        # Verify large D=128 ratio and full DeltaNetCartridgeBank save/load + select_and_blend
        u_big = torch.randn(1, 8, 128, 12)
        v_big = torch.randn(1, 8, 12, 128)
        big_state = torch.matmul(u_big, v_big)
        c_big = DeltaNetMemoryCartridge(hidden_dim=1024, num_heads=8, head_dim=128)
        c_big.set_state("loop_core", 0, big_state)
        c_big.set_state("loop_core", 1, torch.matmul(torch.randn(1, 8, 128, 12), torch.randn(1, 8, 12, 128)))
        stats_big = c_big.compress_low_rank(rank=16)
        self.assertGreaterEqual(float(stats_big["compression_ratio"]), 3.5)

        with tempfile.TemporaryDirectory() as tmp:
            bank_dir = Path(tmp) / "bank"
            bank = DeltaNetCartridgeBank(bank_dir)
            basis = torch.eye(64, 16)
            for idx in range(2):
                cart = DeltaNetMemoryCartridge(hidden_dim=64, num_heads=8, head_dim=64)
                cart.set_state("loop_core", 0, low_rank_64 * (1.0 + 0.25 * idx))
                vec = np.zeros(16, dtype=np.float32)
                vec[idx] = 1.0
                bank.register_cartridge(vec, cart, count=4)
            bank.save(bank_dir)

            reloaded_bank = DeltaNetCartridgeBank.load(bank_dir)
            comp_stats = reloaded_bank.compress_bank(rank=16, save_in_place=True)
            self.assertEqual(comp_stats["num_cartridges"], 2)
            self.assertGreater(float(comp_stats["compression_ratio"]), 1.8)
            self.assertGreater(float(comp_stats["mean_energy_retained"]), 0.99)

            disk_bank = DeltaNetCartridgeBank.load(bank_dir)
            q_hidden = torch.zeros(1, 2, 64)
            q_hidden[:, :, 0] = 1.0
            q_hidden[:, :, 1] = 0.5
            blended_cart, routes = disk_bank.select_and_blend(q_hidden, basis, top_k=2, min_sim=0.1)
            self.assertIsNotNone(blended_cart)
            self.assertEqual(len(routes), 2)
            out_state = blended_cart.get_state("loop_core", 0, batch_size=2, device=torch.device("cpu"), dtype=torch.float32)
            self.assertEqual(tuple(out_state.shape), (2, 8, 64, 64))


if __name__ == "__main__":
    unittest.main()

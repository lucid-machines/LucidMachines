"""Unit tests for Junkie v3 Memory-CPU architecture, training objectives, and verifier search (CPU-safe)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from lucid_machines.export.junkie_hf_export import _SKIP_TOP_PREFIXES
from lucid_machines.inference import build_junkie_v2_from_checkpoint
from lucid_machines.model.engram_memory import DeltaNetMemoryCartridge, HashEngramMemory
from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer
from lucid_machines.model.memory_cpu import (
    CALMMemoryLogitFuser,
    DeltaNetCartridgeBank,
)
from lucid_machines.trainer.open_book_memory import (
    build_distractor_hardened_episodic_batch,
    compute_jev_memory_infonce,
)
from lucid_machines.trainer.verifier_search import (
    safe_verify_math_trace,
    select_verifier_guided_trace,
)


def _tiny_cfg(**kwargs) -> JunkieV2Config:
    base = dict(
        vocab_size=64,
        hidden_dim=64,
        num_heads=4,
        head_dim=16,
        num_prelude_layers=1,
        num_loop_layers=1,
        num_coda_layers=1,
        num_experts=4,
        num_plastic_experts=2,
        top_k_experts=2,
        default_loops=2,
        max_loops=4,
        use_swiglu=True,
        use_delta_rule=True,
    )
    base.update(kwargs)
    return JunkieV2Config(**base)


class TestJunkieV3MemoryCPU(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_calm_memory_logit_fuser_gating_and_identity(self) -> None:
        fuser = CALMMemoryLogitFuser(max_lambda=0.40)
        B, T, V = 1, 2, 32
        logits = torch.zeros((B, T, V), dtype=torch.float32)
        # Position 0: highly confident on token 3; Position 1: near-uniform uncertain
        logits[0, 0, 3] = 12.0
        logits[0, 1, 5] = 0.05

        tok_ids = torch.tensor([[[9, -1], [9, 10]]], dtype=torch.long)
        tok_probs = torch.tensor([[[1.0, 0.0], [0.85, 0.15]]], dtype=torch.float32)
        mem_conf = torch.tensor([[1.0, 1.0]], dtype=torch.float32)

        fused, lam = fuser(logits, tok_ids, tok_probs, mem_conf)
        self.assertEqual(int(fused[0, 0].argmax().item()), 3)
        self.assertLess(float(lam[0, 0].item()), 0.05)
        self.assertGreater(float(lam[0, 1].item()), 0.25)
        self.assertEqual(int(fused[0, 1].argmax().item()), 9)

        # Zero memory confidence preserves logits exactly
        fused_zero, lam_zero = fuser(logits, tok_ids, tok_probs, torch.zeros_like(mem_conf))
        self.assertTrue(torch.allclose(fused_zero, logits))
        self.assertEqual(float(lam_zero.abs().max().item()), 0.0)

        # Gradients flow finitely through learnable thresholds & bias
        fused.sum().backward()
        self.assertTrue(torch.isfinite(fuser.gate_bias.grad))

    def test_deltanet_cartridge_bank_clustering_and_blending(self) -> None:
        R, D = 16, 64
        basis = torch.linalg.qr(torch.randn(D, R), mode="reduced")[0]
        with tempfile.TemporaryDirectory() as td:
            bank_dir = Path(td) / "bank"
            bank = DeltaNetCartridgeBank(bank_dir)

            c0 = DeltaNetMemoryCartridge(preset="tiny", hidden_dim=D, num_heads=4, head_dim=16)
            c0.set_state("loop_core", 0, torch.ones((1, 4, 16, 16)))
            c1 = DeltaNetMemoryCartridge(preset="tiny", hidden_dim=D, num_heads=4, head_dim=16)
            c1.set_state("loop_core", 0, torch.full((1, 4, 16, 16), 3.0))

            v0 = np.eye(1, R, 0, dtype=np.float32)[0]
            v1 = np.eye(1, R, 1, dtype=np.float32)[0]
            bank.register_cartridge(v0, c0, count=5)
            bank.register_cartridge(v1, c1, count=5)

            # Online clustering merges nearby vector and separates orthogonal topic
            idx_near = bank.assign_or_create_cluster(v0 + 0.05 * v1, max_cartridges=8, min_sim=0.35, template=c0)
            self.assertEqual(idx_near, 0)
            idx_new = bank.assign_or_create_cluster(np.eye(1, R, 2, dtype=np.float32)[0], max_cartridges=8, min_sim=0.35, template=c0)
            self.assertEqual(idx_new, 2)
            bank.save(bank_dir)

            reloaded = DeltaNetCartridgeBank.load(bank_dir)
            self.assertEqual(reloaded.num_clusters, 3)

            # Query aligned equally with v0 and v1 in D-space via basis^T
            q_r = torch.from_numpy(((v0 + v1) / np.sqrt(2.0)).astype(np.float32))
            h_pre = torch.matmul(q_r, basis.t()).view(1, 1, D).expand(1, 3, D).clone()
            blended, routes = reloaded.select_and_blend(h_pre, basis, top_k=2, min_sim=0.10)
            self.assertIsNotNone(blended)
            self.assertEqual(len(routes), 2)
            st = blended.get_state("loop_core", 0, batch_size=1, device=torch.device("cpu"), dtype=torch.float32)
            self.assertIsNotNone(st)
            self.assertTrue(torch.allclose(st, torch.full_like(st, 2.0), atol=0.15))

    def test_engram_topk_distribution_and_episodic_slots(self) -> None:
        cfg = _tiny_cfg()
        model = JunkieV2Transformer(cfg)
        mem = HashEngramMemory(hidden_dim=cfg.hidden_dim, rank=16, ngram_sizes=(2,), flat_table_size=256)

        # Pattern [10, 11] -> next token 12 twice, next token 13 once
        seq = torch.tensor([10, 11, 12, 10, 11, 12, 10, 11, 13], dtype=torch.int32)
        mem.ingest_tokens_fast_engram(model, seq, table_size=256, store_topk_next=3)
        self.assertEqual(mem.flat_topk, 3)

        ids_q = torch.tensor([[10, 11, 12]], dtype=torch.long)
        tok_ids, tok_probs, conf = mem.retrieve_engram_next_token_dist(ids_q, cfg.vocab_size)
        self.assertGreater(float(conf[0, 1].item()), 0.0)
        # Position 1 corresponds to [10, 11] and should include next token 12 at top probability
        top_pos = int(tok_probs[0, 1].argmax().item())
        self.assertEqual(int(tok_ids[0, 1, top_pos].item()), 12)
        self.assertAlmostEqual(float(tok_probs[0, 1].sum().item()), 1.0, places=4)

        # Round-trip save/load preserves top-k arrays + fallback works without them
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mem"
            mem.save(p)
            self.assertTrue((p / "flat_topk_ids.npy").is_file())
            rel = HashEngramMemory.load(p)
            self.assertEqual(rel.flat_topk, 3)
            (p / "flat_topk_ids.npy").unlink()
            (p / "flat_topk_counts.npy").unlink()
            rel_legacy = HashEngramMemory.load(p)
            self.assertEqual(rel_legacy.flat_topk, 0)
            l_ids, l_probs, l_conf = rel_legacy.retrieve_engram_next_token_dist(ids_q, cfg.vocab_size)
            self.assertGreater(float(l_conf[0, 1].item()), 0.0)
            self.assertEqual(int(l_ids.shape[-1]), 1)
            self.assertGreater(float(l_probs[0, 1, 0].item()), 0.0)

        # Episodic multi-slot retrieval
        mem.ingest_tokens(model, [10, 11, 12, 14, 15, 16], chunk_size=6, num_loops=1, force_episodic=True)
        q_h = torch.randn(2, 4, cfg.hidden_dim)
        latents, mask, _ = mem.retrieve_episodic_slots(q_h, top_k=3, min_similarity=-1.0)
        self.assertEqual(latents.shape, (2, 3, cfg.hidden_dim))
        self.assertEqual(mask.shape, (2, 3))
        self.assertTrue(bool(mask[:, 0].all().item()))

    def test_episodic_cross_attn_zero_init_safety_and_model_integration(self) -> None:
        cfg = _tiny_cfg()
        model = JunkieV2Transformer(cfg)
        cross = model.enable_episodic_cross_attn()
        fuser = model.enable_calm_logit_fuser(max_lambda=0.35)
        model.enable_memory_gate()
        self.assertIn("episodic_cross_attn.", _SKIP_TOP_PREFIXES)
        self.assertIn("calm_logit_fuser.", _SKIP_TOP_PREFIXES)

        # Empty mask safety
        h_in = torch.randn(2, 5, cfg.hidden_dim, requires_grad=True)
        m_lat = torch.randn(2, 4, cfg.hidden_dim)
        empty_msk = torch.zeros((2, 4), dtype=torch.bool)
        self.assertTrue(torch.allclose(cross(h_in, m_lat, empty_msk), torch.zeros_like(h_in)))

        # Genuine zero-init (cross_scale == 0.0): exact zero output + finite non-zero grad on cross_scale
        full_msk = torch.ones((2, 4), dtype=torch.bool)
        delta = cross(h_in, m_lat, full_msk)
        self.assertTrue(torch.allclose(delta, torch.zeros_like(h_in)))
        (delta * m_lat.mean(dim=1, keepdim=True)).sum().backward()
        self.assertIsNotNone(cross.cross_scale.grad)
        self.assertTrue(torch.isfinite(cross.cross_scale.grad).all())
        self.assertGreater(float(cross.cross_scale.grad.abs().item()), 0.0)

        # Full end-to-end model forward with bank + episodic cross-attn + calm logit fusion
        model.zero_grad(set_to_none=True)
        mem = HashEngramMemory(hidden_dim=cfg.hidden_dim, rank=16, ngram_sizes=(2,), flat_table_size=128)
        mem.ingest_tokens_fast_engram(model, torch.tensor([1, 2, 3, 4, 1, 2, 3, 5], dtype=torch.int32), table_size=128, store_topk_next=2)
        mem.ingest_tokens(model, [1, 2, 3, 4, 5, 6], chunk_size=6, num_loops=1, force_episodic=True)

        bank = DeltaNetCartridgeBank()
        c_t = DeltaNetMemoryCartridge(preset="tiny", hidden_dim=cfg.hidden_dim, num_heads=cfg.num_heads, head_dim=cfg.head_dim)
        c_t.set_state("loop_core", 0, torch.zeros((1, cfg.num_heads, cfg.head_dim, cfg.head_dim)))
        bank.register_cartridge(np.ones((16,), dtype=np.float32), c_t)

        out = model(
            torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
            num_loops=2,
            return_dict=True,
            memory=mem,
            cartridge_bank=bank,
            enable_calm_logit_fusion=True,
        )
        self.assertIsNotNone(out.logits)
        self.assertTrue(torch.isfinite(out.logits).all())
        self.assertGreater(out.episodic_slots_used, 0)
        self.assertIsNotNone(fuser)

        # Checkpoint auto-detection preserves both v3 modules
        cfg_raw = dict(model.config.__dict__)
        for k in ("use_memory_gate", "use_episodic_cross_attn", "use_calm_logit_fuser"):
            cfg_raw.pop(k, None)
        rebuilt = build_junkie_v2_from_checkpoint({"model_state_dict": model.state_dict(), "model_config": cfg_raw}, device=torch.device("cpu"))
        self.assertIsNotNone(rebuilt.episodic_cross_attn)
        self.assertIsNotNone(rebuilt.calm_logit_fuser)

    def test_open_book_infonce_distractor_and_verifier_search(self) -> None:
        z_pred = torch.randn(3, 4, 16, requires_grad=True)
        pos = torch.randn(3, 2, 16)
        loss = compute_jev_memory_infonce(z_pred, pos, prompt_mask=torch.tensor([[1, 1, 0, 0]] * 3))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(z_pred.grad).all())

        pos_lat = torch.arange(24, dtype=torch.float32).view(3, 2, 4)
        pos_msk = torch.ones((3, 2), dtype=torch.bool)
        h_lat, _ = build_distractor_hardened_episodic_batch(pos_lat, pos_msk, mode="helpful")
        d_lat, _ = build_distractor_hardened_episodic_batch(pos_lat, pos_msk, mode="distractor")
        e_lat, e_msk = build_distractor_hardened_episodic_batch(pos_lat, pos_msk, mode="empty")
        self.assertTrue(torch.equal(h_lat, pos_lat))
        self.assertFalse(torch.equal(d_lat, pos_lat))
        self.assertIsNone(e_lat)
        self.assertIsNone(e_msk)

        # AST verifier catches wrong math and ignores unsafe strings
        ok_good, s_good = safe_verify_math_trace("First 12 * 3 = 36 apples, plus 4 = 40 -> #### 40")
        ok_bad, s_bad = safe_verify_math_trace("First 12 * 3 = 99 apples. #### 99")
        ok_unsafe, s_unsafe = safe_verify_math_trace("__import__('os').system('echo hi') = 0")
        self.assertTrue(ok_good and s_good == 1.0)
        self.assertFalse(ok_bad)
        self.assertEqual(s_bad, 0.0)
        self.assertFalse(ok_unsafe and s_unsafe != 0.5)

        traces = [
            {"text": "12 * 3 = 99. #### 99", "mean_logp": -0.2, "mean_surprise": 0.1},
            {"text": "12 * 3 = 36. #### 36", "mean_logp": -0.35, "mean_surprise": 0.1},
        ]
        chosen = select_verifier_guided_trace(traces, extractor=lambda s: "99" if "99" in s else ("36" if "36" in s else None))
        self.assertIn("36", chosen)


if __name__ == "__main__":
    unittest.main()

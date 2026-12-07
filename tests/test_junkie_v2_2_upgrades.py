"""Unit tests for Junkie v2.2 Lucid-native memory, loop depth, lookahead, and eval upgrades."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from lucid_machines.export.junkie_hf_export import _SKIP_TOP_PREFIXES
from lucid_machines.inference import build_junkie_v2_from_checkpoint
from lucid_machines.kernels.fast_cross_entropy import chunked_cross_entropy_from_hidden
from lucid_machines.model.engram_memory import HashEngramMemory, build_canonical_token_map
from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer
from lucid_machines.optim.centroid import CentroidSteerOptimizer


class _DummyTokenizer:
    def __init__(self, tokens: dict[int, str]) -> None:
        self._tokens = dict(tokens)

    def id_to_token(self, tid: int) -> str:
        return self._tokens.get(int(tid), "")

    def decode(self, ids: list[int]) -> str:
        return "".join(self._tokens.get(int(i), "") for i in ids)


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


class TestJunkieV22Upgrades(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(123)

    def test_canonical_token_map_flat_and_roundtrip(self) -> None:
        tok = _DummyTokenizer(
            {
                0: "<eos>",
                1: "hello",
                2: "ĠHello",
                3: "world",
                4: "▁WORLD",
                5: "!",
            }
        )
        cmap = build_canonical_token_map(tok, vocab_size=16)
        self.assertEqual(int(cmap[1]), 1)
        self.assertEqual(int(cmap[2]), 1)
        self.assertEqual(int(cmap[3]), 3)
        self.assertEqual(int(cmap[4]), 3)

        cfg = _tiny_cfg()
        model = JunkieV2Transformer(cfg)
        mem = HashEngramMemory(hidden_dim=cfg.hidden_dim, rank=16, ngram_sizes=(2,), flat_table_size=256)
        mem.set_canonical_token_map(cmap)

        ingest_seq = torch.tensor([1, 3, 5, 1, 3, 5], dtype=torch.int32)
        res = mem.ingest_tokens_fast_engram(model, ingest_seq, table_size=256)
        self.assertGreater(res["active_slots"], 0)

        h = torch.randn(1, 3, cfg.hidden_dim)
        # Query with cased/space-prefixed variants (2='ĠHello', 4='▁WORLD') instead of (1='hello', 3='world')
        delta_hit, hits = mem.retrieve_engram_residual(torch.tensor([[2, 4, 5]], dtype=torch.long), h, alpha=0.15)
        self.assertGreater(hits, 0)
        self.assertGreater(float(delta_hit.abs().sum().item()), 0.0)

        # Verify dict-path canonical lookup + save/load round-trip
        key_hello_world = mem._hash_ngram(mem._canonicalize_seq([1, 3]), 2)
        mem._write_engram(key_hello_world, np.ones((16,), dtype=np.float16), surprise=0.5, next_tok=5)
        with tempfile.TemporaryDirectory() as td:
            pack = Path(td) / "mem_pack"
            mem.save(pack)
            self.assertTrue((pack / "canonical_token_map.npy").is_file())
            reloaded = HashEngramMemory.load(pack)
            self.assertTrue(reloaded.stats()["canonical_keys"])
            delta2, hits2 = reloaded.retrieve_engram_residual(torch.tensor([[2, 4, 5]], dtype=torch.long), h, alpha=0.15)
            self.assertGreater(hits2, 0)
            self.assertTrue(torch.isfinite(delta2).all())

            # Backward compatibility when canonical_token_map.npy is absent
            (pack / "canonical_token_map.npy").unlink()
            reloaded_legacy = HashEngramMemory.load(pack)
            self.assertFalse(reloaded_legacy.stats()["canonical_keys"])

    def test_memory_gate_enable_ckpt_autoload_and_hf_skip(self) -> None:
        cfg = _tiny_cfg(use_memory_gate=False)
        model = JunkieV2Transformer(cfg)
        self.assertIsNone(model.engram_gate)
        gate = model.enable_memory_gate()
        self.assertIsNotNone(model.engram_gate)
        self.assertIn("engram_gate.", _SKIP_TOP_PREFIXES)

        # Attach populated memory and verify gradients flow through MemoryResidualGate via Base AdamW tier
        mem = HashEngramMemory(hidden_dim=cfg.hidden_dim, rank=16, ngram_sizes=(2,))
        key_1_2 = mem._hash_ngram([1, 2], 2)
        mem._write_engram(key_1_2, np.ones((16,), dtype=np.float16), surprise=1.0, next_tok=3)

        param_roles = {f"engram_gate.{n}": "base" for n, _ in gate.named_parameters()}
        opt = CentroidSteerOptimizer(
            model,
            lr=1e-3,
            rank=8,
            use_muon=True,
            use_triangular_core=True,
            use_8bit_base=False,
            param_roles=param_roles,
        )
        # Verify genuine zero-init (out_scale == 0.0) produces finite non-zero gradients and updates cleanly
        inp = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        tgt = torch.tensor([[2, 3, 4, 5, 6, 7]], dtype=torch.long)
        out = model(
            inp,
            num_loops=2,
            return_dict=True,
            targets=tgt,
            use_chunked_ce=True,
            ce_chunk_size=16,
            memory=mem,
            memory_alpha=0.20,
        )
        out.lm_loss.backward()
        self.assertIsNotNone(gate.out_scale.grad)
        self.assertTrue(torch.isfinite(gate.out_scale.grad).all())
        self.assertGreater(float(gate.out_scale.grad.abs().item()), 0.0)
        self.assertTrue(torch.isfinite(gate.proj.weight.grad).all())
        opt.step()
        self.assertTrue(torch.isfinite(gate.out_scale).all())
        self.assertNotEqual(float(gate.out_scale.item()), 0.0)

        # Verify inference auto-detects engram_gate. even if config flag is missing
        cfg_dict = dict(model.config.__dict__)
        cfg_dict.pop("use_memory_gate", None)
        ckpt = {"model_state_dict": model.state_dict(), "model_config": cfg_dict}
        rebuilt = build_junkie_v2_from_checkpoint(ckpt, device=torch.device("cpu"))
        self.assertIsNotNone(rebuilt.engram_gate)

    def test_elastic_loop_hidden_and_training_only_lookahead_loss(self) -> None:
        cfg = _tiny_cfg(default_loops=4, max_loops=4)
        model = JunkieV2Transformer(cfg)
        base_sd_keys = set(model.state_dict().keys())

        inp = torch.randint(0, cfg.vocab_size, (2, 10), dtype=torch.long)
        tgt = torch.randint(0, cfg.vocab_size, (2, 10), dtype=torch.long)
        tgt[:, :2] = -100

        out = model(
            inp,
            num_loops=4,
            return_dict=True,
            collect_loop_hiddens=True,
            return_coda_hidden=True,
            targets=tgt,
            use_chunked_ce=True,
            ce_chunk_size=8,
        )
        self.assertEqual(len(out.loop_hiddens), 4)
        self.assertIsNotNone(out.coda_hidden)
        self.assertEqual(out.coda_hidden.shape, (2, 10, cfg.hidden_dim))

        h_mid_norm = model._run_coda_norm(out.loop_hiddens[1], update_stats=False)
        aux_loss = chunked_cross_entropy_from_hidden(h_mid_norm, model.final_head, tgt, chunk_size=8, ignore_index=-100)

        lookahead_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        nn.init.zeros_(lookahead_proj.weight)
        tgt_la = tgt[:, 1:].clone()
        tgt_la[tgt[:, :-1] == -100] = -100
        h_base = out.coda_hidden[:, :-1, :]
        h_la = model.final_norm(h_base + lookahead_proj(h_base))
        la_loss = chunked_cross_entropy_from_hidden(h_la, model.final_head, tgt_la, chunk_size=8, ignore_index=-100)

        total_loss = out.lm_loss + 0.15 * aux_loss + 0.10 * la_loss
        total_loss.backward()
        self.assertIsNotNone(lookahead_proj.weight.grad)
        self.assertEqual(set(model.state_dict().keys()), base_sd_keys)

    def test_select_surprise_guided_answer(self) -> None:
        eval_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_downstream.py"
        spec = importlib.util.spec_from_file_location("eval_downstream_mod", eval_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["eval_downstream_mod"] = mod
        spec.loader.exec_module(mod)

        traces = [
            {"text": "Let's calculate 2+2 = #### 5", "mean_logp": -0.6, "mean_surprise": 0.90},
            {"text": "Step 1: 2+2=4. #### 4", "mean_logp": -0.4, "mean_surprise": 0.05},
            {"text": "Therefore #### 4", "mean_logp": -0.5, "mean_surprise": 0.10},
        ]
        chosen = mod._select_surprise_guided_answer(traces)
        self.assertIn("#### 4", chosen)


if __name__ == "__main__":
    unittest.main()

"""CPU unit tests for evaluation rigor (acc_norm, BoolQ, BPB, MoE health) and matched Dense vs Junkie ablation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from benchmark_dense_vs_junkie import (  # noqa: E402
    build_matched_models,
    paired_mcnemar_test,
    run_matched_ablation,
)
from eval_downstream import (  # noqa: E402
    _compute_choice_norm_score,
    collect_moe_health_stats,
    evaluate_heldout_bpb,
)

from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer  # noqa: E402


class _ByteTokenizer:
    def encode(self, text: str) -> list[int]:
        return [int(b) for b in text.encode("utf-8", errors="ignore")] or [1]

    def decode(self, ids: list[int]) -> str:
        return bytes([int(x) % 256 for x in ids]).decode("utf-8", errors="ignore")


class TestEvalRigorAndDenseBaseline(unittest.TestCase):
    def test_choice_norm_score_boolq_no_length_bias_and_space_alignment(self) -> None:
        # BoolQ must NOT divide by 3 ("Yes") vs 2 ("No")
        ll = -1.5
        s_yes = _compute_choice_norm_score(ll, " Yes", "boolq")
        s_no = _compute_choice_norm_score(ll, " No", "boolq")
        self.assertAlmostEqual(s_yes, ll, places=7)
        self.assertAlmostEqual(s_no, ll, places=7)
        self.assertAlmostEqual(s_yes, s_no, places=7)

        # ARC-Easy divides by exact scored continuation bytes (" 5" -> 2 bytes, not 1 byte)
        s_arc = _compute_choice_norm_score(-4.0, " 5", "arc_easy")
        self.assertAlmostEqual(s_arc, -2.0, places=7)

    def test_evaluate_heldout_bpb_and_moe_health_stats_on_cpu(self) -> None:
        torch.manual_seed(7)
        cfg = JunkieV2Config(
            vocab_size=256,
            hidden_dim=64,
            num_heads=4,
            head_dim=16,
            num_prelude_layers=1,
            num_loop_layers=2,
            num_coda_layers=1,
            num_experts=4,
            num_plastic_experts=1,
            top_k_experts=2,
            default_loops=2,
            max_loops=4,
            use_swiglu=True,
            coda_use_sdpa=True,
            coda_sdpa_alpha=1.0,
        )
        model = JunkieV2Transformer(cfg).float().eval()
        tok = _ByteTokenizer()
        texts = [
            "Numerical precision and controlled benchmarks prevent false confidence.",
            "def add(a, b):\n    return a + b",
        ]
        bpb_res = evaluate_heldout_bpb(model, tok, texts, torch.device("cpu"), max_seq_len=64, num_loops=2)
        self.assertGreater(bpb_res["bpb"], 0.0)
        self.assertEqual(bpb_res["num_docs"], 2)
        self.assertGreater(bpb_res["total_bytes"], 20)

        sample_ids = torch.randint(1, 256, (2, 24), dtype=torch.long)
        health = collect_moe_health_stats(model, sample_ids, num_loops=2)
        self.assertEqual(health["num_layers_moe"], 2)
        self.assertEqual(health["num_experts_total"], 8)
        self.assertGreaterEqual(health["normalized_router_entropy"], 0.0)
        self.assertLessEqual(health["normalized_router_entropy"], 1.0001)
        # Ensure zero leaked forward hooks remain on any router
        for blk in model.loop_core:
            self.assertEqual(len(blk.ffn.router._forward_hooks), 0)

    def test_paired_mcnemar_exact_p_value(self) -> None:
        same = paired_mcnemar_test([True, False, True], [True, False, True])
        self.assertAlmostEqual(same["p_value"], 1.0, places=7)

        asym = paired_mcnemar_test([False] * 10, [True] * 10)
        self.assertAlmostEqual(asym["p_value"], 2.0 / (2**10), places=9)
        self.assertAlmostEqual(asym["delta_b_minus_a"], 1.0, places=6)

        sym = paired_mcnemar_test([True] * 5 + [False] * 5, [False] * 5 + [True] * 5)
        self.assertAlmostEqual(sym["p_value"], 1.0, places=7)

    def test_matched_dense_gla_junkie_ablation_smoke_on_cpu(self) -> None:
        models = build_matched_models("tiny", vocab_size=256)
        self.assertEqual(set(models.keys()), {"dense_sdpa", "dense_gla", "junkie_looped"})

        res = run_matched_ablation(
            scale="tiny",
            steps=2,
            batch_size=2,
            seq_len=32,
            lr=3.0e-4,
            vocab_size=256,
            tokenizer=_ByteTokenizer(),
            allow_synthetic_fallback=True,
            device=torch.device("cpu"),
            seed=17,
        )
        self.assertEqual(res["tokens_trained"], 2 * 2 * 32)
        for name in ("dense_sdpa", "dense_gla", "junkie_looped"):
            m_res = res["models"][name]
            self.assertGreater(m_res["active_params"], 0)
            self.assertGreater(m_res["final_val_loss"], 0.0)
            self.assertGreater(m_res["heldout_bpb"]["bpb"], 0.0)


if __name__ == "__main__":
    unittest.main()

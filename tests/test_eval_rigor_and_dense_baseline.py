"""CPU unit tests for evaluation rigor (acc_norm, BoolQ, BPB, MoE health) and matched Dense vs Junkie ablation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from benchmark_dense_vs_junkie import (  # noqa: E402
    build_matched_models,
    estimate_training_flops_per_token,
    paired_mcnemar_test,
    run_component_ablation,
    run_matched_ablation,
)
from decontaminate_rag_index import decontaminate_jsonl  # noqa: E402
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
    def test_healing_keeps_earlier_validation_winner(self):
        from unittest.mock import patch
        import heal_and_grpo_junkie_v2_1 as heal

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            model = build_matched_models("tiny", 256)["junkie_looped"]
            model.enable_pointer_copy(32)
            torch.save({"model_config": vars(model.config), "model_state_dict": model.state_dict()}, path / "start.pt")
            argv = ["heal", "--checkpoint", str(path / "start.pt"), "--output_dir", tmp,
                    "--tokenizer_path", str(path / "no_tokenizer"), "--device", "cpu",
                    "--shard_dirs", "", "--allow_synthetic_fallback", "--heal_steps", "2", "--no-freeze_embeddings",
                    "--grad_accum", "1", "--eval_every", "1", "--grpo_steps", "0",
                    "--sft_ratio", "0", "--seq_len", "16", "--selective_token_keep_ratio", "0.55"]
            snapshots = []

            def validation(m, *args, **kwargs):
                snapshots.append(m.final_head.weight.detach().clone())
                return [3., 2., 4.][len(snapshots) - 1]

            with patch.object(sys, "argv", argv), patch.object(heal, "_evaluate_val_loss", validation):
                heal.main()
            winner = torch.load(path / "healed_best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(winner["heal_best_val_loss"], 2.)
            self.assertFalse(torch.equal(snapshots[1], snapshots[2]))
            torch.testing.assert_close(winner["model_state_dict"]["final_head.weight"], snapshots[1])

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
        self.assertEqual(bpb_res["total_bytes"], sum(min(64, len(t)) - 1 for t in texts))

        sample_ids = torch.randint(1, 256, (2, 24), dtype=torch.long)
        health = collect_moe_health_stats(model, sample_ids, num_loops=2)
        self.assertEqual(health["num_layers_moe"], 2)
        self.assertEqual(health["num_experts_total"], 8)
        self.assertGreaterEqual(health["normalized_router_entropy"], 0.0)
        self.assertLessEqual(health["normalized_router_entropy"], 1.0001)
        # Ensure zero leaked forward hooks remain on any router
        for blk in model.loop_core:
            self.assertEqual(len(blk.ffn.router._forward_hooks), 0)
            self.assertFalse(hasattr(blk.ffn, "_route_observer"))
            blk.ffn.factored_plastic_routing = True
            blk.ffn.expert_bias.copy_(torch.tensor([100., 50., 0., -100.]))
        health = collect_moe_health_stats(model, sample_ids, num_loops=2)
        for name, layer in health["per_layer"].items():
            # Factored selection reserves a plastic slot even though it has the lowest bias.
            self.assertEqual(layer["requested_counts"], [96, 0, 0, 96], name)
        model.set_dense_core_only(True)
        skipped = collect_moe_health_stats(model, sample_ids)
        self.assertEqual(skipped["dead_experts"], 0)
        self.assertEqual(skipped["unobserved_experts"], 8)

    def test_selective_pointer_gradient(self):
        from lucid_machines.kernels.fast_cross_entropy import selective_chunked_cross_entropy_with_metrics

        model = build_matched_models("tiny", 256)["junkie_looped"]
        head = model.enable_pointer_copy(32)
        x = torch.arange(32).view(2, 16) % 4
        out = model(x, targets=x, num_loops=2, return_dict=True, use_chunked_ce=True,
                    return_coda_hidden=True, defer_lm_loss=True)
        def objective(mask):
            self.assertEqual(mask.shape, x.shape)
            self.assertEqual(int(mask.ne(-100).sum()), 16)
            return head.compute_chunked_loss(out.coda_hidden, model.final_head, x, mask,
                                             jev_surprise=out.copy_surprise)
        loss, _, _ = selective_chunked_cross_entropy_with_metrics(
            out.coda_hidden, model.final_head, x, keep_ratio=0.5, masked_objective=objective)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters()))

    def test_paired_mcnemar_exact_p_value(self) -> None:
        same = paired_mcnemar_test([True, False, True], [True, False, True])
        self.assertAlmostEqual(same["p_value"], 1.0, places=7)

        asym = paired_mcnemar_test([False] * 10, [True] * 10)
        self.assertAlmostEqual(asym["p_value"], 2.0 / (2**10), places=9)
        self.assertAlmostEqual(asym["delta_b_minus_a"], 1.0, places=6)

        sym = paired_mcnemar_test([True] * 5 + [False] * 5, [False] * 5 + [True] * 5)
        self.assertAlmostEqual(sym["p_value"], 1.0, places=7)

    def test_deferred_head_preserves_selective_loss_and_gradients(self):
        from copy import deepcopy
        from lucid_machines.kernels.fast_cross_entropy import selective_chunked_cross_entropy_with_metrics

        torch.manual_seed(7)
        baseline = build_matched_models("tiny", 256)["junkie_looped"]
        x = torch.randint(0, 256, (2, 32))
        y = x.roll(-1, 1)

        def run(defer):
            model = deepcopy(baseline)
            torch.manual_seed(42)
            out = model(x, targets=y, num_loops=2, compute_jev_loss=True, return_dict=True,
                        use_chunked_ce=True, return_coda_hidden=True, skip_halt_metrics=True,
                        defer_lm_loss=defer)
            self.assertEqual(out.lm_loss is None, defer)
            loss, _, _ = selective_chunked_cross_entropy_with_metrics(
                out.coda_hidden, model.final_head, y, keep_ratio=0.55, mode="top_loss")
            total = loss + 0.05 * out.jev_loss
            total.backward()
            return total.detach(), {k: p.grad for k, p in model.named_parameters() if p.grad is not None}

        torch.testing.assert_close(run(True), run(False))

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
        f_dense = estimate_training_flops_per_token(models["dense_sdpa"], num_loops=2)
        f_junkie = estimate_training_flops_per_token(models["junkie_looped"], num_loops=2)
        self.assertGreater(f_junkie, f_dense)
        for name in ("dense_sdpa", "dense_gla", "junkie_looped"):
            m_res = res["models"][name]
            self.assertGreater(m_res["steady_tok_per_s"], 0)
            self.assertAlmostEqual(m_res["elapsed_s"] + m_res["equal_tokens_eval_s"],
                                   m_res["elapsed_with_mid_eval_s"], delta=0.002)
            self.assertGreater(m_res["active_params"], 0)
            self.assertGreater(m_res["total_params"], 0)
            self.assertGreater(m_res["estimated_flops_per_token"], 0.0)
            self.assertGreater(m_res["final_val_loss"], 0.0)
            self.assertGreater(m_res["heldout_bpb"]["bpb"], 0.0)
            self.assertGreater(m_res["equal_flops_heldout_bpb"]["bpb"], 0.0)
        self.assertGreaterEqual(
            res["models"]["dense_sdpa"]["equal_flops_steps"],
            res["models"]["junkie_looped"]["equal_flops_steps"],
        )

    def test_component_ablation_and_rag_decontamination(self) -> None:
        comp = run_component_ablation(
            scale="tiny",
            steps=2,
            batch_size=2,
            seq_len=32,
            lr=3.0e-4,
            vocab_size=256,
            tokenizer=_ByteTokenizer(),
            allow_synthetic_fallback=True,
            device=torch.device("cpu"),
            seed=23,
        )
        self.assertEqual(
            set(comp["variants"].keys()),
            {"base_ce", "plus_jev", "plus_mtp2", "plus_selective_hybrid", "all_combined"},
        )
        for v_res in comp["variants"].values():
            self.assertGreater(v_res["heldout_bpb"]["bpb"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            in_p = Path(tmp) / "rag_raw.jsonl"
            out_p = Path(tmp) / "rag_clean.jsonl"
            docs = [
                {"text": "Water boils at one hundred degrees Celsius at standard atmospheric pressure near sea level."},
                {
                    "text": (
                        "This leaked passage contains the exact thirteen word benchmark sentence from the test split right here."
                    )
                },
                {"text": "Random prefix before which planet is closest to the sun and trailing text."},
            ]
            in_p.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")
            eval_texts = [
                "contains the exact thirteen word benchmark sentence from the test split right here",
                "Which planet is closest to the sun?",
            ]
            rep = decontaminate_jsonl(in_p, out_p, eval_texts, ngram_n=13)
            self.assertEqual(rep["total_docs"], 3)
            self.assertEqual(rep["removed_docs"], 2)
            self.assertEqual(rep["kept_docs"], 1)
            kept_rows = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(kept_rows), 1)
            self.assertIn("Water boils", kept_rows[0]["text"])


if __name__ == "__main__":
    unittest.main()

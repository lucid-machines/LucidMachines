"""Unit tests for Junkie v4 Original Frontier Stack (CPU-safe, zero external distillation)."""

from __future__ import annotations

import gc
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from lucid_machines.model.engram_memory import DeltaNetMemoryCartridge, HashEngramMemory
from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer
from lucid_machines.model.memory_cpu import DeltaNetCartridgeBank
from lucid_machines.model.semantic_memory import (
    DomainCartridgeRouter,
    NVMeDenseSemanticIndex,
    VariableSuffixMemory,
)
from lucid_machines.trainer.grpo import verify_rollout
from lucid_machines.trainer.jev_tree_search import JEVStepNode, JEVSurpriseTreeSearcher
from lucid_machines.trainer.rlvr_selfplay import (
    ProgrammaticOriginalTaskGenerator,
    SelfBootstrappingRLVRTrainer,
)
from lucid_machines.trainer.tool_reasoning import (
    SafeMathCodeSandbox,
    ToolIntegratedReasoningEngine,
    extract_final_answer,
)
from lucid_machines.trainer.verifier_search import select_verifier_guided_trace


class _ByteTokenizer:
    """Minimal byte-level tokenizer for deterministic CPU unit testing."""

    eos_token_id = 3

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = int(vocab_size)

    def get_vocab_size(self) -> int:
        return self.vocab_size

    def encode(self, text: str) -> list[int]:
        return [b if b != 3 else 32 for b in text.encode("utf-8", errors="replace")]

    def decode(self, ids: list[int]) -> str:
        clean = bytes([int(i) % 256 for i in ids if 0 <= int(i) < 256 and int(i) != 3])
        return clean.decode("utf-8", errors="replace")


def _tiny_v4_cfg(**kwargs) -> JunkieV2Config:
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
        default_loops=2,
        max_loops=4,
        use_swiglu=True,
        use_delta_rule=True,
        use_episodic_cross_attn=True,
        use_calm_logit_fuser=True,
    )
    base.update(kwargs)
    return JunkieV2Config(**base)


class _ScriptedTIRModel(torch.nn.Module):
    """Minimal deterministic LM returning scripted token IDs to verify TIR & JEV tree search."""

    max_seq_len = 512

    def __init__(self, tok: _ByteTokenizer, target_script: str) -> None:
        super().__init__()
        self.tok = tok
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.script_ids = tok.encode(target_script)
        self.cursor = 0

    def forward(self, input_ids: torch.Tensor, **kwargs):
        B, T = input_ids.shape
        logits = torch.full((B, T, 256), -10.0, dtype=torch.float32)
        if self.cursor < len(self.script_ids):
            nxt = self.script_ids[self.cursor]
            self.cursor += 1
        else:
            nxt = 3
        logits[:, -1, nxt] = 10.0
        return logits, {"mean_surprise": 0.72, "loops_used": kwargs.get("num_loops", 2)}


class TestJunkieV4OriginalFrontier(unittest.TestCase):
    def test_nvme_semantic_index_and_autoload_integration(self) -> None:
        rng = np.random.default_rng(7)
        rank = 16
        vecs = rng.normal(size=(40, rank)).astype(np.float32)
        texts = [f"passage topic {i}" for i in range(40)]
        next_ids = np.full((40, 4), -1, dtype=np.int32)
        next_ids[:, 0] = np.arange(10, 50, dtype=np.int32)
        next_probs = np.zeros((40, 4), dtype=np.float16)
        next_probs[:, 0] = np.float16(1.0)

        with tempfile.TemporaryDirectory() as tmp:
            mem = HashEngramMemory(hidden_dim=64, rank=rank, ngram_sizes=(3,))
            idx = NVMeDenseSemanticIndex(rank=rank, next_k=4)
            idx.add_batch(vecs[:20], texts[:20], next_tok_ids=next_ids[:20], next_tok_probs=next_probs[:20])
            idx.add_batch(vecs[20:], texts[20:], next_tok_ids=next_ids[20:], next_tok_probs=next_probs[20:])
            idx.finalize_and_save(Path(tmp) / "semantic_index", num_clusters=6, kmeans_iters=5, seed=7)
            mem.save(tmp)

            loaded_mem = HashEngramMemory.load(tmp)
            self.assertIsNotNone(loaded_mem.semantic_index)
            self.assertEqual(loaded_mem.stats().get("semantic_index_entries"), 40)

            model = JunkieV2Transformer(_tiny_v4_cfg()).eval()
            target_full = loaded_mem.basis @ torch.from_numpy(vecs[15]).float()
            q_hidden = target_full.view(1, 1, 64).expand(1, 3, 64).clone()
            slots, mask, hits = loaded_mem.retrieve_episodic_slots(q_hidden, top_k=4, min_similarity=0.5)
            self.assertEqual(tuple(slots.shape), (1, 4, 64))
            self.assertTrue(bool(mask[0, 0].item()))
            self.assertGreater(len(hits), 0)

            k_ids, k_probs, k_conf = loaded_mem.semantic_index.retrieve_knn_next_token_dist(
                q_hidden, loaded_mem.basis, vocab_size=256, top_k=4, nprobe=6, min_similarity=0.5
            )
            self.assertGreater(float(k_conf[0, 0].item()), 0.5)
            self.assertEqual(int(k_ids[0, 0, 0].item()), int(next_ids[15, 0]))
            self.assertAlmostEqual(float(k_probs[0, 0].sum().item()), 1.0, places=4)

            inp = torch.randint(0, 256, (1, 8), dtype=torch.long)
            out = model(inp, memory=loaded_mem, enable_calm_logit_fusion=True, return_dict=True)
            self.assertEqual(tuple(out.logits.shape), (1, 8, 256))
            self.assertGreater(out.episodic_slots_used, 0)

            # Windows cannot delete memmap-backed files while handles are open.
            del out, model, loaded_mem, idx, mem
            gc.collect()

    def test_variable_suffix_memory_longest_match_and_domain_router(self) -> None:
        from lucid_machines.model.semantic_memory import _hash_ngram_64, _hash_ngrams_64_batch

        seq_hash_test = np.arange(100, 130, dtype=np.int64)
        for n_len in range(3, 13):
            batch_h = _hash_ngrams_64_batch(seq_hash_test[:-1], n_len)
            self.assertEqual(len(batch_h), len(seq_hash_test) - n_len)
            for pos in range(len(batch_h)):
                self.assertEqual(int(batch_h[pos]), _hash_ngram_64(seq_hash_test[pos : pos + n_len], n_len))

        with tempfile.TemporaryDirectory() as tmp:
            mem = HashEngramMemory(hidden_dim=64, rank=16, ngram_sizes=(3,))
            suf = VariableSuffixMemory(min_n=3, max_n=8, topk=4)
            # 3-gram [10, 20, 30] -> 99; longer 6-gram [5, 6, 7, 10, 20, 30] -> 42
            suf.ingest_token_sequence([10, 20, 30, 99, 10, 20, 30, 99])
            suf.ingest_token_sequence([5, 6, 7, 10, 20, 30, 42])
            suf.save(Path(tmp) / "suffix_memory")
            mem.save(tmp)

            loaded = HashEngramMemory.load(tmp)
            self.assertIsNotNone(loaded.suffix_memory)
            q_long = torch.tensor([[5, 6, 7, 10, 20, 30]], dtype=torch.long)
            ids_l, _probs_l, conf_l = loaded.retrieve_engram_next_token_dist(q_long, vocab_size=256, start_pos=5)
            self.assertEqual(int(ids_l[0, 0, 0].item()), 42)
            self.assertGreater(float(conf_l[0, 0].item()), 0.5)

            q_short = torch.tensor([[1, 2, 10, 20, 30]], dtype=torch.long)
            ids_s, _probs_s, _conf_s = loaded.retrieve_engram_next_token_dist(q_short, vocab_size=256, start_pos=4)
            self.assertEqual(int(ids_s[0, 0, 0].item()), 99)

            # DomainCartridgeRouter isolation & routing
            router = DomainCartridgeRouter()
            basis = mem.basis
            c_math = DeltaNetMemoryCartridge(hidden_dim=64, num_heads=4, head_dim=16)
            c_code = DeltaNetMemoryCartridge(hidden_dim=64, num_heads=4, head_dim=16)
            b_math = DeltaNetCartridgeBank(Path(tmp) / "doms" / "math")
            b_code = DeltaNetCartridgeBank(Path(tmp) / "doms" / "code")
            v_math = np.eye(16, dtype=np.float32)[0]
            v_code = np.eye(16, dtype=np.float32)[1]
            b_math.register_cartridge(v_math, c_math, count=5)
            b_code.register_cartridge(v_code, c_code, count=5)
            b_math.save(Path(tmp) / "doms" / "math")
            b_code.save(Path(tmp) / "doms" / "code")

            loaded_router = DomainCartridgeRouter()
            dom_counts = loaded_router.load_domains(Path(tmp) / "doms")
            self.assertEqual(dom_counts, {"code": 1, "math": 1})

            h_code = (basis @ torch.from_numpy(v_code)).view(1, 1, 64)
            cart_auto, info_auto = loaded_router.select_and_blend(h_code, basis, min_sim=0.1)
            self.assertIsNotNone(cart_auto)
            self.assertEqual(info_auto["domain"], "code")
            cart_pin, info_pin = loaded_router.select_and_blend(h_code, basis, domain="math", min_sim=-1.0)
            self.assertIsNotNone(cart_pin)
            self.assertEqual(info_pin["domain"], "math")

    def test_safe_sandbox_and_tir_interception(self) -> None:
        c1 = SafeMathCodeSandbox.eval_calc("15% of 240 + 14")
        self.assertTrue(c1["success"])
        self.assertEqual(c1["result"], "50")

        c2 = SafeMathCodeSandbox.eval_calc("solve(3*x + 7 - 43, x)")
        self.assertTrue(c2["success"])
        self.assertEqual(c2["result"], "12")

        bad_calc = SafeMathCodeSandbox.eval_calc("__import__('os').system('echo hi')")
        self.assertFalse(bad_calc["success"])

        py_ok = SafeMathCodeSandbox.eval_python("import math\nmath.factorial(6)")
        self.assertTrue(py_ok["success"])
        self.assertEqual(py_ok["result"], "720")

        py_bad = SafeMathCodeSandbox.eval_python("import os\nos.listdir('.')")
        self.assertFalse(py_bad["success"])

        self.assertTrue(SafeMathCodeSandbox.symbolic_answers_equal("0.5", "1/2"))
        self.assertTrue(SafeMathCodeSandbox.symbolic_answers_equal("36.0", "36"))

        tok = _ByteTokenizer()
        scripted = _ScriptedTIRModel(tok, "Let us calculate <calc>17*24 - 58</calc> \\boxed{350}")
        engine = ToolIntegratedReasoningEngine(scripted, tok, device=torch.device("cpu"))
        res = engine.generate("Compute (17*24)-58:", max_new_tokens=96, num_loops=2)
        self.assertEqual(res["tool_successes"], 1)
        self.assertIn("<result>350</result>", res["generated_text"])
        self.assertEqual(res["final_answer"], "350")

    def test_jev_tree_search_and_verifier_consensus(self) -> None:
        tok = _ByteTokenizer()
        model = JunkieV2Transformer(_tiny_v4_cfg()).eval()
        engine = ToolIntegratedReasoningEngine(model, tok, device=torch.device("cpu"))
        searcher = JEVSurpriseTreeSearcher(
            engine,
            beam_width=2,
            branch_factor=2,
            max_steps=2,
            step_tokens=10,
            temperature=0.7,
            surprise_escalation_thresh=0.0,
            base_loops=2,
            deep_loops=4,
        )
        # Verify loop escalation fires when equation/tool markers appear
        self.assertTrue(searcher._should_escalate(JEVStepNode(generated_text="x = <calc>2+2</calc>")))
        s_res = searcher.search("Solve 2x = 10:")
        self.assertGreater(s_res["total_nodes_expanded"], 0)
        self.assertGreater(s_res["deep_loop_steps"] + s_res["base_loop_steps"], 0)

        # Symbolic answer clustering in verifier consensus (0.5 and 1/2 pool votes)
        winner = select_verifier_guided_trace(
            [
                {"text": "2 * 3 = 6. #### 1/2", "mean_logp": -0.5, "mean_surprise": 0.1, "tool_successes": 1},
                {"text": "step ok. #### 0.5", "mean_logp": -0.6, "mean_surprise": 0.2, "tool_successes": 0},
                {"text": "2 * 3 = 99. #### 9", "mean_logp": -0.2, "mean_surprise": 0.1, "tool_successes": 0},
            ],
            extractor=extract_final_answer,
        )
        self.assertIn(extract_final_answer(winner), ("1/2", "0.5"))

    def test_original_task_generator_and_selfplay_rlvr(self) -> None:
        gen = ProgrammaticOriginalTaskGenerator(seed=123)
        tasks = gen.generate_mixed_tasks(10)
        self.assertEqual(len(tasks), 10)

        ob_task = gen.generate_open_book_tasks(1)[0]
        r_good, info_good = verify_rollout(ob_task, f"It is located in {ob_task.expected}.")
        self.assertEqual(r_good, 1.0)
        self.assertTrue(info_good["correct"])

        dist_ans = ob_task.arg_substrings["distractor_answer"]
        r_bad, info_bad = verify_rollout(ob_task, f"Maybe {ob_task.expected} or {dist_ans}.")
        self.assertEqual(r_bad, 0.5)
        self.assertTrue(info_bad["copied_distractor"])

        py_task = gen.generate_python_tasks(1)[0]
        r_py, _ = verify_rollout(
            py_task,
            "```python\ndef sum_even_squares(nums):\n    return sum(x*x for x in nums if x % 2 == 0)\n```",
        )
        self.assertEqual(r_py, 1.0)

        tok = _ByteTokenizer()
        model = JunkieV2Transformer(_tiny_v4_cfg())
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        with tempfile.TemporaryDirectory() as tmp:
            trainer = SelfBootstrappingRLVRTrainer(
                model=model,
                optimizer=opt,
                tokenizer=tok,
                device=torch.device("cpu"),
                output_dir=tmp,
                group_size=2,
                max_new_tokens=8,
                rft_every=1,
                use_tir=False,
            )
            math_tasks = gen.generate_math_tasks(2)
            summary = trainer.train(2, math_tasks, log_every=1)
            self.assertEqual(summary["steps"], 2)
            for row in summary["history"]:
                self.assertTrue(np.isfinite(row["loss"]))
            self.assertTrue((Path(tmp) / "rlvr_selfplay_metrics.json").is_file())

    def test_jev_calm_knn_fusion_and_hybrid_kv_cache(self) -> None:
        from lucid_machines.model.memory_cpu import CALMMemoryLogitFuser

        fuser = CALMMemoryLogitFuser(max_lambda=0.45)
        logits = torch.zeros((1, 3, 256), dtype=torch.float32)
        tok_ids = torch.full((1, 3, 2), 42, dtype=torch.long)
        tok_probs = torch.full((1, 3, 2), 0.5, dtype=torch.float32)
        mem_conf = torch.ones((1, 3), dtype=torch.float32)
        _, lam_low = fuser(logits, tok_ids, tok_probs, mem_conf, jev_surprise=0.0)
        _, lam_high = fuser(logits, tok_ids, tok_probs, mem_conf, jev_surprise=0.9)
        self.assertGreater(float(lam_high.mean().item()), float(lam_low.mean().item()))

        rng = np.random.default_rng(19)
        rank = 16
        vecs = rng.normal(size=(24, rank)).astype(np.float32)
        texts = [f"sem knn passage {i}" for i in range(24)]
        next_ids = np.full((24, 4), -1, dtype=np.int32)
        next_ids[:, 0] = 77
        next_probs = np.zeros((24, 4), dtype=np.float16)
        next_probs[:, 0] = np.float16(1.0)

        with tempfile.TemporaryDirectory() as tmp:
            mem = HashEngramMemory(hidden_dim=64, rank=rank, ngram_sizes=(3,))
            idx = NVMeDenseSemanticIndex(rank=rank, next_k=4)
            idx.add_batch(vecs, texts, next_tok_ids=next_ids, next_tok_probs=next_probs)
            idx.finalize_and_save(Path(tmp) / "semantic_index", num_clusters=4, kmeans_iters=5, seed=19)
            suf = VariableSuffixMemory(min_n=3, max_n=12, topk=4)
            suf.ingest_token_sequence(list(range(10, 30)))
            suf.save(Path(tmp) / "suffix_memory")
            mem.save(tmp)

            loaded_mem = HashEngramMemory.load(tmp)
            model = JunkieV2Transformer(_tiny_v4_cfg()).eval()
            with torch.no_grad():
                target_full = loaded_mem.basis @ torch.from_numpy(vecs[3]).float()
                model.jev_predictor.w2.bias = None
                inp = torch.randint(0, 256, (1, 14), dtype=torch.long)
                out = model(
                    inp,
                    memory=loaded_mem,
                    enable_calm_logit_fusion=True,
                    calm_fusion_max_lambda=0.45,
                    return_dict=True,
                )
                self.assertEqual(tuple(out.logits.shape), (1, 14, 256))
                self.assertIsNotNone(out.calm_fusion_lambda_mean)
                self.assertGreaterEqual(float(out.calm_fusion_lambda_mean), 0.0)

                # Verify KV-cache hybrid adaptive depth preserves up to (max_n - 1) = 11 suffix tail IDs
                past = None
                for step_i in range(6):
                    step_tok = torch.tensor([[10 + step_i]], dtype=torch.long) if step_i > 0 else inp
                    step_out = model(
                        step_tok,
                        num_loops=4,
                        adaptive_halt=True,
                        exit_policy="hybrid",
                        memory=loaded_mem,
                        enable_calm_logit_fusion=True,
                        calm_fusion_max_lambda=0.45,
                        past_key_values=past,
                        use_cache=True,
                        return_dict=True,
                    )
                    past = step_out.past_key_values
                    self.assertIsNotNone(past)
                self.assertEqual(int(past["tail_ids"].size(1)), 11)
                self.assertEqual(target_full.numel(), 64)

            del out, step_out, past, model, loaded_mem, idx, mem
            gc.collect()

    def test_backward_compat_checkpoint_load_without_surprise_fuser_keys(self) -> None:
        from lucid_machines.inference import build_junkie_v2_from_checkpoint

        ref_model = JunkieV2Transformer(_tiny_v4_cfg()).eval()
        sd = {k: v.clone() for k, v in ref_model.state_dict().items()}
        sd.pop("calm_logit_fuser.surprise_threshold", None)
        sd.pop("calm_logit_fuser.surprise_slope", None)
        reloaded = build_junkie_v2_from_checkpoint(
            {"model_state_dict": sd, "model_config": dict(ref_model.config.__dict__)},
            device=torch.device("cpu"),
            low_cpu_mem=True,
        )
        self.assertIsNotNone(reloaded.calm_logit_fuser)
        self.assertAlmostEqual(float(reloaded.calm_logit_fuser.surprise_threshold.item()), 0.25, places=5)
        self.assertAlmostEqual(float(reloaded.calm_logit_fuser.surprise_slope.item()), 2.5, places=5)


if __name__ == "__main__":
    unittest.main()

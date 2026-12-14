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
    _hash_ngram_64,
    _hash_ngrams_64_batch,
    retrieve_rag_context,
)
from lucid_machines.trainer.grpo import verify_rollout
from lucid_machines.trainer.jev_tree_search import JEVStepNode, JEVSurpriseTreeSearcher
from lucid_machines.trainer.open_book_memory import (
    build_distractor_hardened_episodic_batch,
    compute_jev_memory_infonce,
)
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
        from lucid_machines.model.semantic_memory import _hash_ngram_64, _hash_ngrams_64_batch, _hash_ngrams_64_torch

        seq_hash_test = np.arange(100, 130, dtype=np.int64)
        seq_t = torch.from_numpy(seq_hash_test[:-1]).unsqueeze(0)
        for n_len in range(3, 13):
            batch_h = _hash_ngrams_64_batch(seq_hash_test[:-1], n_len)
            torch_h = _hash_ngrams_64_torch(seq_t, n_len)[0].numpy().view(np.uint64)
            self.assertEqual(len(batch_h), len(seq_hash_test) - n_len)
            for pos in range(len(batch_h)):
                ref_h = _hash_ngram_64(seq_hash_test[pos : pos + n_len], n_len)
                self.assertEqual(int(batch_h[pos]), ref_h)
                self.assertEqual(int(torch_h[pos]), ref_h)

        # Verify batched ingestion + compile produces sorted uint64 keys & exact top-K rankings
        suf_batch = VariableSuffixMemory(min_n=3, max_n=6, topk=2)
        win_batch = np.asarray(
            [
                [10, 20, 30, 99, 10, 20, 30],
                [10, 20, 30, 99, 10, 20, 30],
                [10, 20, 30, 77, 10, 20, 30],
            ],
            dtype=np.int64,
        )
        added_cnt = suf_batch.ingest_token_batch(win_batch)
        self.assertGreater(added_cnt, 0)
        compiled_m = suf_batch.compile()
        self.assertGreater(compiled_m, 0)
        self.assertTrue(bool(np.all(suf_batch.keys[:-1] <= suf_batch.keys[1:])))
        q_b = torch.tensor([[1, 10, 20, 30]], dtype=torch.long)
        b_ids, b_probs, _ = suf_batch.lookup_longest_match(q_b, vocab_size=256, start_pos=3)
        self.assertEqual(int(b_ids[0, 0, 0].item()), 99)
        self.assertAlmostEqual(float(b_probs[0, 0, 0].item()), 2.0 / 3.0, places=4)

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

    def test_fast_hash_ngrams_64_fnv_parity_and_suffix_batch_compile(self) -> None:
        from lucid_machines.kernels.dispatcher import set_turbo_mode
        from lucid_machines.kernels.fast_engram_hash import fast_hash_ngrams_64_fnv

        rng = np.random.default_rng(7)
        seqs = rng.integers(0, 32000, size=(4, 24), dtype=np.int64)
        devs = [torch.device("cpu")]
        if torch.cuda.is_available():
            set_turbo_mode(True)
            devs.append(torch.device("cuda"))

        for dev in devs:
            seq_t = torch.from_numpy(seqs).to(dev)
            for n in (3, 4, 7, 10, 12):
                out_t = fast_hash_ngrams_64_fnv(seq_t, n).cpu().numpy().view(np.uint64)
                for b in range(seqs.shape[0]):
                    np_ref = _hash_ngrams_64_batch(seqs[b], n)
                    np.testing.assert_array_equal(out_t[b], np_ref)
                    py_ref = np.asarray(
                        [_hash_ngram_64(seqs[b, i : i + n], n) for i in range(seqs.shape[1] - n + 1)],
                        dtype=np.uint64,
                    )
                    np.testing.assert_array_equal(out_t[b], py_ref)

        # Batched VariableSuffixMemory GPU/CPU ingestion & radix compile top-K ranking
        suf = VariableSuffixMemory(min_n=4, max_n=8, topk=4)
        wins = torch.tensor(
            [
                [10, 11, 12, 13, 99, 10, 11, 12, 13, 99],
                [10, 11, 12, 13, 42, 20, 21, 22, 23, 24],
            ],
            dtype=torch.long,
            device=devs[-1],
        )
        added = suf.ingest_token_batch(wins)
        self.assertGreater(added, 0)
        entries = suf.compile()
        self.assertGreater(entries, 0)
        q_t = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
        ids, probs, conf = suf.lookup_longest_match(q_t, vocab_size=256, start_pos=3)
        self.assertGreater(float(conf[0, 0].item()), 0.0)
        self.assertEqual(int(ids[0, 0, 0].item()), 99)
        self.assertAlmostEqual(float(probs[0, 0, 0].item()), 2.0 / 3.0, places=5)
        self.assertEqual(int(ids[0, 0, 1].item()), 42)
        self.assertAlmostEqual(float(probs[0, 0, 1].item()), 1.0 / 3.0, places=5)

    def test_retrieve_rag_context_skips_empty_local_shard_hits(self) -> None:
        cfg = _tiny_v4_cfg()
        model = JunkieV2Transformer(cfg).eval()
        tok = _ByteTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            mem = HashEngramMemory(hidden_dim=64, rank=16, ngram_sizes=(3,))
            idx = NVMeDenseSemanticIndex(rank=16, next_k=4)
            # First 6 vectors match query tightly but have empty text (like local_shards);
            # 7th vector has actual text and should be surfaced via over-fetch.
            q_ids = tok.encode("Quantum electrodynamics tests")
            with torch.no_grad():
                pooled = model.token_embed(torch.tensor(q_ids, dtype=torch.long)).float().mean(dim=0, keepdim=True)
                q_vec = (pooled @ mem.basis.float()).cpu().numpy().astype(np.float32)
            vecs = np.repeat(q_vec, 7, axis=0)
            vecs[6] = vecs[6] * 0.99
            texts = ["", "", "", "", "", "", "QED describes light and matter interactions cleanly."]
            idx.add_batch(vecs, texts)
            idx.finalize_and_save(Path(tmp) / "semantic_index", num_clusters=1, kmeans_iters=2)
            mem.semantic_index = idx
            rag = retrieve_rag_context(model, tok, mem, "Quantum electrodynamics tests", top_k=1, nprobe=1, min_similarity=0.1)
            self.assertIn("QED describes light and matter interactions cleanly.", rag)
            del idx, mem
            gc.collect()

    def test_jev_z_pred_and_open_book_infonce_gradient_flow(self) -> None:
        model = JunkieV2Transformer(_tiny_v4_cfg(hidden_dim=64, num_heads=4, head_dim=16)).train()
        x = torch.randint(0, 256, (2, 12), dtype=torch.long)
        y = torch.randint(0, 256, (2, 12), dtype=torch.long)
        y[:, :4] = -100
        pos_lat = torch.randn(2, 4, 64)
        ep_msk = torch.ones((2, 4), dtype=torch.bool)
        d_lat, d_msk = build_distractor_hardened_episodic_batch(pos_lat, ep_msk, mode="distractor")
        self.assertIsNotNone(d_lat)
        e_lat, e_msk = build_distractor_hardened_episodic_batch(pos_lat, ep_msk, mode="empty")
        self.assertIsNone(e_lat)
        self.assertIsNone(e_msk)

        out = model(
            x,
            targets=y,
            num_loops=2,
            compute_jev_loss=True,
            external_episodic_latents=d_lat,
            external_episodic_mask=d_msk,
            return_dict=True,
        )
        self.assertIsNotNone(out.jev_z_pred)
        infonce = compute_jev_memory_infonce(out.jev_z_pred, pos_lat, prompt_mask=(y == -100))
        self.assertTrue(torch.isfinite(infonce).item())
        total = out.lm_loss + 0.05 * out.jev_loss + 0.05 * infonce
        total.backward()
        grad_norm = sum(float(p.grad.abs().sum().item()) for p in model.jev_predictor.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)

    def test_async_prefetcher_finite_cycle_false_stops_cleanly(self) -> None:
        from lucid_machines.data.dataloader import AsyncDevicePrefetcher

        items = [(torch.tensor([1, 2]), "a"), (torch.tensor([3, 4]), "b")]
        pf = AsyncDevicePrefetcher(items, device="cpu", cycle=False)
        out = list(pf)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0][1], "a")
        self.assertEqual(out[1][0].tolist(), [3, 4])

    def test_flush_hf_encode_batch_multi_window_and_padded_suffix_parity(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "build_semantic_memory_pack",
            Path(__file__).resolve().parents[1] / "scripts" / "build_semantic_memory_pack.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        tok = _ByteTokenizer()
        long_doc = "Alpha beta gamma delta. " * 20  # 480 chars -> > 3 windows of 128
        yielded = list(
            mod._flush_hf_encode_batch(
                "wiki",
                tok,
                [long_doc],
                window_tokens=128,
                min_tokens=8,
                max_windows_per_doc=4,
            )
        )
        self.assertGreaterEqual(len(yielded), 3)
        self.assertLessEqual(len(yielded), 4)
        self.assertTrue(all(len(snip.strip()) > 0 for _, _, snip in yielded))

        # Verify -1-padded variable-length ingest_token_batch matches per-sequence ingest_token_sequence bit-for-bit
        seq1 = [10, 11, 12, 13, 99, 10, 11, 12, 13, 99]
        seq2 = [10, 11, 12, 13, 42, 20, 21]
        suf_seq = VariableSuffixMemory(min_n=4, max_n=8, topk=4)
        suf_seq.ingest_token_sequence(seq1)
        suf_seq.ingest_token_sequence(seq2)
        suf_seq.compile()

        padded = np.full((2, len(seq1)), -1, dtype=np.int64)
        padded[0, : len(seq1)] = seq1
        padded[1, : len(seq2)] = seq2
        suf_bat = VariableSuffixMemory(min_n=4, max_n=8, topk=4)
        suf_bat.ingest_token_batch(padded)
        suf_bat.compile()

        np.testing.assert_array_equal(suf_bat.keys, suf_seq.keys)
        np.testing.assert_array_equal(suf_bat.lengths, suf_seq.lengths)
        np.testing.assert_array_equal(suf_bat.counts, suf_seq.counts)
        np.testing.assert_array_equal(suf_bat.topk_ids, suf_seq.topk_ids)
        np.testing.assert_array_equal(suf_bat.topk_counts, suf_seq.topk_counts)

    def test_atomic_torch_save_resolves_relative_mnt_paths_and_cleans_tmp(self) -> None:
        import sys
        from unittest import mock

        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from evolve_junkie_v2 import _atomic_torch_save

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            target = tmp_root / "sub" / "ckpt.pt"
            staged_files: list[str] = []
            orig_mkstemp = tempfile.mkstemp

            def fake_mkstemp(**kwargs):
                kwargs["dir"] = str(tmp_root)
                fd, name = orig_mkstemp(**kwargs)
                staged_files.append(name)
                return fd, name

            orig_resolve = Path.resolve

            def fake_resolve(p: Path) -> Path:
                if p == target:
                    return Path("/mnt/c/fake/checkpoints/ckpt.pt")
                return orig_resolve(p)

            with (
                mock.patch("evolve_junkie_v2.os.name", "posix"),
                mock.patch("pathlib.Path.resolve", fake_resolve),
                mock.patch("evolve_junkie_v2.tempfile.mkstemp", side_effect=fake_mkstemp),
            ):
                _atomic_torch_save({"x": torch.tensor([1, 2, 3])}, target)

            self.assertEqual(len(staged_files), 1)
            self.assertFalse(Path(staged_files[0]).exists())
            self.assertTrue(target.is_file())
            self.assertFalse(target.with_suffix(".pt.tmp").exists())
            loaded = torch.load(target, map_location="cpu", weights_only=True)
            self.assertEqual(loaded["x"].tolist(), [1, 2, 3])

            # Verify partial .tmp is removed if copy/replace fails on /mnt/
            with (
                mock.patch("evolve_junkie_v2.os.name", "posix"),
                mock.patch("pathlib.Path.resolve", fake_resolve),
                mock.patch("evolve_junkie_v2.tempfile.mkstemp", side_effect=fake_mkstemp),
                mock.patch("evolve_junkie_v2.os.replace", side_effect=OSError("locked")),
                mock.patch("evolve_junkie_v2.time.sleep"),
            ):
                with self.assertRaises(OSError):
                    _atomic_torch_save({"x": torch.tensor([4, 5])}, target)

            self.assertFalse(target.with_suffix(".pt.tmp").exists())
            self.assertFalse(Path(staged_files[-1]).exists())

    def test_hyperspherical_dispersion_distinguishes_collapsed_vs_isotropic(self) -> None:
        from lucid_machines.model.jev import JEVObjective

        torch.manual_seed(42)
        obj = JEVObjective(
            lambda_stp=0.5,
            lambda_cov=0.04,
            stp_mode="geodesic",
            lambda_sphere=0.2,
            sphere_num_slices=64,
        )
        base_dir = torch.randn(1, 64)
        z_collapsed = (base_dir.expand(8, 64) + 1e-4 * torch.randn(8, 64)).clone().detach().requires_grad_(True)
        z_isotropic = torch.randn(8, 64)

        loss_col = obj.compute_hyperspherical_dispersion_loss(z_collapsed)
        loss_iso = obj.compute_hyperspherical_dispersion_loss(z_isotropic)
        self.assertGreater(float(loss_col.item()), 3.0 * float(loss_iso.item()))

        total, parts = obj(z_collapsed, z_isotropic, return_dict=True)
        self.assertIn("l_sphere", parts)
        total.backward()
        self.assertIsNotNone(z_collapsed.grad)
        self.assertTrue(bool(torch.isfinite(z_collapsed.grad).all().item()))
        self.assertGreater(float(z_collapsed.grad.abs().sum().item()), 0.0)

    def test_loop_foresight_and_prompt_response_cross_view_jev(self) -> None:
        from lucid_machines.model.jev import compute_prompt_response_cross_view_jev

        torch.manual_seed(17)
        cfg = _tiny_v4_cfg()
        cfg.jev_lambda_sphere = 0.1
        cfg.jev_loop_foresight_weight = 0.5
        cfg.default_loops = 3
        model = JunkieV2Transformer(cfg)

        x = torch.randint(1, 256, (2, 16), dtype=torch.long)
        y = x.clone()
        y[:, :8] = -100

        out = model(
            x,
            targets=y,
            num_loops=3,
            return_dict=True,
            compute_jev_loss=True,
            use_chunked_ce=True,
            ce_chunk_size=16,
        )
        self.assertIsNotNone(out.lm_loss)
        self.assertIsNotNone(out.jev_loss)
        self.assertIsNotNone(out.jev_z_pred)
        self.assertIsNotNone(out.converged_hidden)

        cv_loss = compute_prompt_response_cross_view_jev(
            model.jev_objective,
            out.jev_z_pred,
            out.converged_hidden,
            y,
            input_ids=x,
            pad_token_id=0,
            ignore_index=-100,
        )
        self.assertTrue(bool(torch.isfinite(cv_loss).item()))
        self.assertGreater(float(cv_loss.item()), 0.0)

        total = out.lm_loss + 0.05 * out.jev_loss + 0.1 * cv_loss
        total.backward()
        self.assertIsNotNone(model.jev_predictor.w1.weight.grad)
        self.assertTrue(bool(torch.isfinite(model.jev_predictor.w1.weight.grad).all().item()))
        self.assertGreater(float(model.jev_predictor.w1.weight.grad.abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()

"""CPU-only verification for 3-Tier Zero-Training Hash+Token Memory, DeltaNet Cartridges, and Sleep Export."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from lucid_machines.data.dataset import CURRICULUM_MIX_PRESETS, _extract_sample_text
from lucid_machines.data.dynamic_tokenizer import DynamicTokenizer
from lucid_machines.inference import build_junkie_v2_from_checkpoint, safe_torch_load
from lucid_machines.kernels.fast_engram_hash import fast_engram_ingest_chunk, fast_engram_lookup_batch
from lucid_machines.model.engram_memory import DeltaNetMemoryCartridge, HashEngramMemory
from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer
from lucid_machines.model.rotary import RotaryEmbedding
from lucid_machines.trainer.junkie_evolution import VerifiedReplayBuffer
from scripts.evolve_junkie_v2 import load_model_from_checkpoint_or_preset
from scripts.evolve_junkie_v2 import main as evolve_main
from scripts.expand_depth import upcycle_junkie_v2_checkpoint
from scripts.ingest_memory import main as ingest_main
from scripts.train_junkie_v2 import greedy_generate
from scripts.train_junkie_v2 import main as train_v2_main


class _SimpleEnc:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class _TestTokenizer:
    def get_vocab_size(self) -> int:
        return 64

    def encode(self, text: str) -> _SimpleEnc:
        return _SimpleEnc([max(1, min(63, (b % 50) + 5)) for b in text.encode("utf-8")])

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(65 + (i % 26)) for i in ids)


class TestEngramMemoryCPU(unittest.TestCase):
    @staticmethod
    def _tiny_cfg(**overrides) -> JunkieV2Config:
        base = dict(
            vocab_size=64,
            hidden_dim=32,
            num_heads=2,
            head_dim=16,
            num_prelude_layers=1,
            num_loop_layers=2,
            num_coda_layers=1,
            num_experts=4,
            num_plastic_experts=1,
            top_k_experts=2,
            expert_hidden_multiplier=2,
            default_loops=2,
            rope_max_seq_len=32,
        )
        base.update(overrides)
        return JunkieV2Config(**base)

    def test_backward_compatibility_and_zero_memory_bit_exact(self) -> None:
        torch.manual_seed(11)
        model = JunkieV2Transformer(self._tiny_cfg())
        for k in model.state_dict():
            self.assertNotIn("engram", k)
            self.assertNotIn("cartridge", k)
            self.assertNotIn("memory_gate", k)

        model.eval()
        x = torch.randint(1, 64, (2, 12), dtype=torch.long)
        with torch.no_grad():
            out_a = model(x, num_loops=2, return_dict=True, update_stats=False)
            out_b = model(
                x,
                num_loops=2,
                return_dict=True,
                update_stats=False,
                memory=None,
                memory_cartridge=None,
            )
        self.assertTrue(torch.equal(out_a.logits, out_b.logits))
        self.assertEqual(out_a.engram_hits, 0)
        self.assertEqual(out_a.episodic_recalls, 0)

    def test_single_pass_three_tier_ingestion_persistence_and_blend(self) -> None:
        torch.manual_seed(22)
        model = JunkieV2Transformer(self._tiny_cfg(rope_max_seq_len=32))
        tok = _TestTokenizer()

        mem = HashEngramMemory(hidden_dim=32, rank=16, ngram_sizes=(2, 3), write_surprise_threshold=0.05)
        cart1 = DeltaNetMemoryCartridge(preset="test-tiny", use_delta_rule=True)
        # Length 80 > rope_max_seq_len (32) proves chunked DeltaNet ingestion never overflows RoPE
        long_seq = [(i * 7) % 55 + 4 for i in range(80)]
        res = mem.ingest_tokens(
            model,
            long_seq,
            chunk_size=16,
            num_loops=2,
            cartridge=cart1,
            use_delta_rule=True,
            source="long_doc",
            text_decoder=tok.decode,
            force_episodic=True,
        )
        self.assertEqual(res["tokens_ingested"], 80)
        self.assertEqual(res["chunks_processed"], 5)
        self.assertGreater(res["engrams_written"], 0)
        self.assertGreater(res["total_episodic"], 0)
        self.assertGreater(cart1.size_bytes(), 0)
        self.assertIn("prelude.0", cart1.states)
        self.assertIn("loop_core.0", cart1.states)
        self.assertIn("coda.0", cart1.states)

        # Blend two cartridges cleanly
        cart2 = DeltaNetMemoryCartridge(preset="test-tiny", use_delta_rule=True)
        mem.ingest_tokens(
            model,
            [12, 19, 25, 31, 40, 44, 15, 22] * 3,
            chunk_size=12,
            cartridge=cart2,
            use_delta_rule=True,
            source="doc2",
        )
        blended = DeltaNetMemoryCartridge.blend([cart1, cart2], weights=[0.7, 0.3])
        self.assertEqual(set(blended.states.keys()), set(cart1.states.keys()))
        self.assertGreater(blended.tokens_ingested, cart1.tokens_ingested)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mem_dir = tmp_dir / "mem_pack"
            cart_path = mem_dir / "cartridge.pt"
            mem.save(mem_dir)
            blended.save(cart_path)

            loaded_mem = HashEngramMemory.load(mem_dir)
            loaded_cart = DeltaNetMemoryCartridge.load(cart_path)
            self.assertEqual(loaded_mem.stats()["num_engrams"], mem.stats()["num_engrams"])
            self.assertEqual(loaded_mem.stats()["num_episodic"], mem.stats()["num_episodic"])
            self.assertEqual(loaded_cart.size_bytes(), blended.size_bytes())

    def test_inter_loop_multihop_recall_and_verified_lesson(self) -> None:
        torch.manual_seed(33)
        model = JunkieV2Transformer(self._tiny_cfg())
        mem = HashEngramMemory(
            hidden_dim=32,
            rank=16,
            ngram_sizes=(2, 3),
            write_surprise_threshold=0.0,
            recall_surprise_threshold=0.0,
        )
        cart = DeltaNetMemoryCartridge(preset="test-tiny", use_delta_rule=True)

        prompt_ids = [10, 14, 18, 22, 26, 30, 34, 38]
        fix_ids = [41, 43, 45, 47, 49, 51]
        mem.ingest_tokens(model, prompt_ids + fix_ids, chunk_size=16, cartridge=cart, force_episodic=True)
        lesson_res = mem.record_verified_lesson(
            model,
            prompt_ids,
            fix_ids,
            error_signature="Fix divide-by-zero guard",
            source="unit_verifier",
        )
        self.assertTrue(lesson_res["verified"])
        self.assertGreater(lesson_res["engrams_written"], 0)

        model.eval()
        q = torch.tensor([prompt_ids], dtype=torch.long)
        with torch.no_grad():
            base_out = model(q, num_loops=3, adaptive_halt=False, return_dict=True, update_stats=False)
            mem_out = model(
                q,
                num_loops=3,
                adaptive_halt=False,
                return_dict=True,
                update_stats=False,
                memory=mem,
                memory_cartridge=cart,
                memory_alpha=0.25,
            )
        self.assertGreater(mem_out.engram_hits, 0)
        self.assertGreater(mem_out.episodic_recalls, 0)
        self.assertTrue(bool(torch.isfinite(mem_out.logits).all().item()))
        self.assertGreater(float((mem_out.logits - base_out.logits).abs().max().item()), 1e-4)

    def test_sleep_consolidation_export_and_cli_roundtrip(self) -> None:
        torch.manual_seed(44)
        tok = _TestTokenizer()
        cfg = self._tiny_cfg()
        model = JunkieV2Transformer(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt_path = tmp_dir / "tiny.pt"
            corpus_path = tmp_dir / "notes.jsonl"
            replay_path = tmp_dir / "replay.sqlite"

            torch.save(
                {
                    "step": 12,
                    "preset": "junkie-v2-tiny",
                    "model_config": dataclasses.asdict(cfg),
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            with open(corpus_path, "w", encoding="utf-8") as fp:
                for i in range(4):
                    fp.write(
                        json.dumps(
                            {
                                "task": f"Inspect module {i}",
                                "thought": "Trace delta rule memory state and hash key",
                                "tool_call": f"check_{i}()",
                                "tool_result": "ok",
                                "final_answer": f"verified_fix_{i}",
                            }
                        )
                        + "\n"
                    )

            for prec in ("fp8", "nvfp4"):
                mem_dir = tmp_dir / f"mem_{prec}"
                summary = ingest_main(
                    [
                        "--checkpoint",
                        str(ckpt_path),
                        "--input",
                        str(corpus_path),
                        "--memory_dir",
                        str(mem_dir),
                        "--precision",
                        prec,
                        "--device",
                        "cpu",
                        "--chunk_size",
                        "24",
                        "--num_loops",
                        "3",
                        "--rank",
                        "16",
                        "--write_surprise_threshold",
                        "0.0",
                        "--recall_surprise_threshold",
                        "0.0",
                        "--force_episodic",
                        "--query",
                        "Inspect module 0 Trace delta rule memory state",
                        "--export_replay",
                        str(replay_path),
                        "--export_min_recalls",
                        "0",
                    ],
                    tokenizer=tok,
                )
                self.assertGreater(summary["tokens_ingested_now"], 0)
                self.assertGreater(summary["cartridge_bytes"], 0)
                self.assertTrue((mem_dir / "memory_meta.json").is_file())
                self.assertTrue((mem_dir / "cartridge.pt").is_file())
                qt = summary["query_telemetry"]
                self.assertIsNotNone(qt)
                self.assertGreater(qt["engram_hits"], 0)
                if prec == "fp8":
                    self.assertGreaterEqual(summary["sleep_exported"], 1)

            rb = VerifiedReplayBuffer(replay_path)
            self.assertGreaterEqual(rb.stats()["total_entries"], 1)

    def test_cli_streaming_hf_preset_zero_disk_raw(self) -> None:
        torch.manual_seed(55)
        tok = _TestTokenizer()
        cfg = self._tiny_cfg()
        model = JunkieV2Transformer(cfg)

        def _fake_stream_factory(repo: str, config: str | None):
            for i in range(4):
                yield {
                    "task": f"Stream task {repo}/{config} #{i}",
                    "thought": "Zero-disk single-pass streaming memory compression",
                    "tool_call": f"eval_step({i})",
                    "tool_result": "pass",
                    "final_answer": f"ans_{i}",
                }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt_path = tmp_dir / "tiny.pt"
            mem_dir = tmp_dir / "stream_mem"
            torch.save(
                {
                    "step": 5,
                    "preset": "junkie-v2-tiny",
                    "model_config": dataclasses.asdict(cfg),
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )

            summary = ingest_main(
                [
                    "--checkpoint",
                    str(ckpt_path),
                    "--hf_preset",
                    "junkie_agentic",
                    "--max_stream_docs",
                    "6",
                    "--max_stream_tokens",
                    "200",
                    "--memory_dir",
                    str(mem_dir),
                    "--device",
                    "cpu",
                    "--precision",
                    "bf16",
                    "--rank",
                    "16",
                    "--write_surprise_threshold",
                    "0.0",
                    "--force_episodic",
                ],
                tokenizer=tok,
                stream_factory=_fake_stream_factory,
            )
            self.assertEqual(summary["files_ingested"], 0)
            self.assertGreater(summary["stream_docs_ingested"], 0)
            self.assertGreater(summary["stream_tokens_ingested"], 0)
            self.assertGreater(summary["engrams_added_now"], 0)
            self.assertTrue((mem_dir / "memory_meta.json").is_file())
            self.assertTrue((mem_dir / "cartridge.pt").is_file())
            self.assertFalse(any(p.suffix in {".jsonl", ".txt"} for p in tmp_dir.rglob("*")))

    def test_train_junkie_v2_mid_run_fluency_shift_to_predictive_ingestion(self) -> None:
        torch.manual_seed(66)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_path = tmp_dir / "tiny_v2.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "model_name": "tiny-v2-fluency-test",
                        "hidden_dim": 64,
                        "num_heads": 2,
                        "head_dim": 32,
                        "num_prelude_layers": 1,
                        "num_loop_layers": 2,
                        "num_coda_layers": 1,
                        "num_experts": 4,
                        "num_plastic_experts": 1,
                        "top_k_experts": 2,
                        "expert_hidden_multiplier": 2,
                        "default_loops": 2,
                    }
                ),
                encoding="utf-8",
            )
            bin_path = tmp_dir / "train_u16.bin"
            np.random.default_rng(66).integers(10, 30000, size=1024, dtype=np.uint16).tofile(bin_path)
            ckpt_dir = tmp_dir / "ckpt"

            train_v2_main(
                [
                    "--preset",
                    str(cfg_path),
                    "--checkpoint_dir",
                    str(ckpt_dir),
                    "--fineweb_bin",
                    str(bin_path),
                    "--total_steps",
                    "4",
                    "--batch_size",
                    "2",
                    "--grad_accum_steps",
                    "1",
                    "--seq_len",
                    "32",
                    "--fixed_loops",
                    "2",
                    "--programmatic_ratio",
                    "0.0",
                    "--eval_every",
                    "2",
                    "--eval_batches",
                    "1",
                    "--save_every",
                    "2",
                    "--milestone_every",
                    "0",
                    "--sleep_every",
                    "0",
                    "--log_every",
                    "1",
                    "--precision",
                    "bf16",
                    "--grad_checkpoint_mode",
                    "none",
                    "--auto_predictive_ingest",
                    "--predictive_ingest_start_step",
                    "2",
                    "--predictive_surprise_threshold",
                    "10.0",
                    "--device",
                    "cpu",
                ]
            )

            telem = json.loads((ckpt_dir / "telemetry.json").read_text(encoding="utf-8"))
            self.assertEqual(telem["training_mode"], "predictive_ingestion")
            self.assertEqual(telem["fluency_triggered_step"], 2)
            self.assertGreater(telem["ingested_tokens_no_grad"], 0)
            self.assertGreater(telem["engram_count"], 0)
            self.assertGreater(telem["predictive_skipped_micros"], 0)
            self.assertTrue((ckpt_dir / "memory_pack" / "memory_meta.json").is_file())
            self.assertTrue((ckpt_dir / "memory_pack" / "cartridge.pt").is_file())

    def test_cli_local_memmap_fineweb_bin_ingestion(self) -> None:
        torch.manual_seed(77)
        tok = _TestTokenizer()
        cfg = self._tiny_cfg()
        model = JunkieV2Transformer(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt_path = tmp_dir / "tiny.pt"
            shard_dir = tmp_dir / "shards"
            shard_dir.mkdir(parents=True, exist_ok=True)
            mem_dir = tmp_dir / "memmap_mem"

            torch.save(
                {
                    "step": 10,
                    "preset": "junkie-v2-tiny",
                    "model_config": dataclasses.asdict(cfg),
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            rng = np.random.default_rng(77)
            rng.integers(5, 60, size=180, dtype=np.uint16).tofile(shard_dir / "shard_0000.bin")
            rng.integers(5, 60, size=180, dtype=np.uint16).tofile(shard_dir / "shard_0001.bin")

            summary = ingest_main(
                [
                    "--checkpoint",
                    str(ckpt_path),
                    "--fineweb_bin",
                    str(shard_dir),
                    "--max_memmap_tokens",
                    "240",
                    "--memory_dir",
                    str(mem_dir),
                    "--device",
                    "cpu",
                    "--precision",
                    "bf16",
                    "--chunk_size",
                    "32",
                    "--num_loops",
                    "2",
                    "--rank",
                    "16",
                    "--write_surprise_threshold",
                    "0.0",
                    "--force_episodic",
                ],
                tokenizer=tok,
            )
            self.assertEqual(summary["files_ingested"], 0)
            self.assertEqual(summary["memmap_tokens_ingested"], 240)
            self.assertEqual(summary["tokens_ingested_now"], 240)
            self.assertGreater(summary["engrams_added_now"], 0)
            self.assertGreater(summary["episodic_added_now"], 0)
            self.assertTrue((mem_dir / "memory_meta.json").is_file())
            self.assertTrue((mem_dir / "cartridge.pt").is_file())

    def test_junkie_v2_dynamic_tokenizer_modes_and_vocab_extension(self) -> None:
        torch.manual_seed(88)
        tok = _TestTokenizer()
        dyn_tok = DynamicTokenizer(base_tokenizer=tok)
        cfg = self._tiny_cfg()
        model = JunkieV2Transformer(cfg)
        model.eval()

        text = "def __init__(self): return self.x + self.y    if __name__ == '__main__': return None"
        enc = dyn_tok.encode(text, compress=True)
        self.assertGreater(len(enc.ids), 2)
        self.assertGreater(enc.compression_ratio, 1.0)
        comp_t = torch.tensor([enc.ids[:16]], dtype=torch.long)

        with torch.no_grad():
            emb_mean = model.embed_compressed(comp_t, dyn_tok, compress_mode="mean_pool")
            emb_order = model.embed_compressed(comp_t, dyn_tok, compress_mode="order_pool")
            emb_expand = model.embed_compressed(comp_t, dyn_tok, compress_mode="expand")
            self.assertEqual(emb_mean.shape, (1, comp_t.size(1), cfg.hidden_dim))
            self.assertEqual(emb_order.shape, (1, comp_t.size(1), cfg.hidden_dim))
            self.assertGreaterEqual(emb_expand.size(1), comp_t.size(1))
            self.assertTrue(bool(torch.isfinite(emb_order).all().item()))

            out_dyn = model(
                comp_t,
                num_loops=2,
                adaptive_halt=False,
                return_dict=True,
                update_stats=False,
                dynamic_tokenizer=dyn_tok,
                compress_mode="order_pool",
            )
            self.assertEqual(out_dyn.logits.shape[:2], (1, comp_t.size(1)))
            self.assertTrue(bool(torch.isfinite(out_dyn.logits).all().item()))

            orig_vocab = model.vocab_size
            id_map = model.extend_vocabulary_for_tokenizer(dyn_tok)
            self.assertGreater(len(id_map), 0)
            self.assertGreater(model.vocab_size, orig_vocab)
            out_ext = model(
                comp_t,
                num_loops=2,
                adaptive_halt=False,
                return_dict=True,
                update_stats=False,
                dynamic_tokenizer=dyn_tok,
                compress_mode="order_pool",
            )
            self.assertEqual(out_ext.logits.shape, (1, comp_t.size(1), model.vocab_size))
            self.assertTrue(bool(torch.isfinite(out_ext.logits).all().item()))

    def test_reloaded_extended_vocab_uses_native_embeddings(self) -> None:
        torch.manual_seed(101)
        tok = _TestTokenizer()
        cfg = self._tiny_cfg()
        dyn_tok = DynamicTokenizer(base_tokenizer=tok, dynamic_id_start=cfg.vocab_size)
        model = JunkieV2Transformer(cfg)

        text = "def __init__(self): return self.x + self.y    if __name__ == '__main__': return None"
        enc = dyn_tok.encode(text, compress=True)
        comp_t = torch.tensor([enc.ids[:16]], dtype=torch.long)

        orig_vocab = model.vocab_size
        id_map = model.extend_vocabulary_for_tokenizer(dyn_tok)
        self.assertGreater(len(id_map), 0)
        with torch.no_grad():
            model.token_embed.weight[orig_vocab:].add_(1.5)

        reloaded = JunkieV2Transformer(model.config)
        reloaded.load_state_dict(model.state_dict())
        reloaded.eval()
        self.assertEqual(reloaded._composite_id_map, {})

        with torch.no_grad():
            out_with_dyn = reloaded(
                comp_t,
                num_loops=2,
                adaptive_halt=False,
                return_dict=True,
                update_stats=False,
                dynamic_tokenizer=dyn_tok,
                compress_mode="order_pool",
            )
            out_no_dyn = reloaded(
                comp_t,
                num_loops=2,
                adaptive_halt=False,
                return_dict=True,
                update_stats=False,
                dynamic_tokenizer=None,
            )
            self.assertTrue(torch.allclose(out_with_dyn.logits, out_no_dyn.logits, atol=1e-5))

    def test_cli_local_memmap_with_dynamic_tokenizer(self) -> None:
        torch.manual_seed(99)
        tok = _TestTokenizer()
        cfg = self._tiny_cfg()
        model = JunkieV2Transformer(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt_path = tmp_dir / "tiny.pt"
            shard_path = tmp_dir / "shard_0000.bin"
            mem_dir = tmp_dir / "dyn_mem"

            torch.save(
                {
                    "step": 10,
                    "preset": "junkie-v2-tiny",
                    "model_config": dataclasses.asdict(cfg),
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            # Repetitive IDs guarantee compression > 1.0x
            pattern = np.array([10, 12, 14, 16, 10, 12, 14, 16] * 32, dtype=np.uint16)
            pattern.tofile(shard_path)

            summary = ingest_main(
                [
                    "--checkpoint",
                    str(ckpt_path),
                    "--fineweb_bin",
                    str(shard_path),
                    "--max_memmap_tokens",
                    "256",
                    "--use_dynamic_tokenizer",
                    "--compress_mode",
                    "order_pool",
                    "--memory_dir",
                    str(mem_dir),
                    "--device",
                    "cpu",
                    "--precision",
                    "bf16",
                    "--chunk_size",
                    "32",
                    "--num_loops",
                    "2",
                    "--rank",
                    "16",
                    "--write_surprise_threshold",
                    "0.0",
                    "--force_episodic",
                    "--query",
                    "def __init__(self): return self.x",
                ],
                tokenizer=tok,
            )
            self.assertTrue(summary["use_dynamic_tokenizer"])
            self.assertEqual(summary["compress_mode"], "order_pool")
            self.assertGreater(summary["dynamic_compression_ratio"], 1.0)
            self.assertEqual(summary["memmap_tokens_ingested"], 256)
            self.assertLess(summary["tokens_ingested_now"], 256)
            self.assertGreater(summary["engrams_added_now"], 0)
            self.assertIsNotNone(summary["query_telemetry"])
            self.assertTrue((mem_dir / "memory_meta.json").is_file())
            self.assertTrue((mem_dir / "cartridge.pt").is_file())

    def test_frozen_dynamic_vocab_fit_save_load_and_upcycle(self) -> None:
        torch.manual_seed(105)
        tok = _TestTokenizer()
        dyn = DynamicTokenizer(base_tokenizer=tok, dynamic_id_start=64, enable_compression=True)
        seqs = [[10, 12, 14, 16, 18, 20] * 12 for _ in range(8)]
        learned = dyn.fit_token_merges(seqs, num_merges=8, min_freq=4, max_vocab_id=65_534)
        self.assertGreater(learned, 0)
        self.assertLessEqual(dyn.next_dynamic_id - 1, 65_534)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rules_path = dyn.save_rules(tmp_dir / "dyn_rules.json")
            reloaded = DynamicTokenizer.load_rules(rules_path, base_tokenizer=tok)
            self.assertEqual(reloaded.vocab_size, dyn.vocab_size)
            self.assertEqual(len(reloaded.merge_rules), len(dyn.merge_rules))

            comp = reloaded.compress_tokens(seqs[0], allow_new_merges=False)
            self.assertLess(len(comp), len(seqs[0]))
            self.assertLess(max(comp), reloaded.vocab_size)
            self.assertEqual(reloaded.decompress_tokens(comp), seqs[0])

            # Upcycle + extend vocabulary cleanly via expand_depth.upcycle_junkie_v2_checkpoint
            cfg = self._tiny_cfg()
            model = JunkieV2Transformer(cfg)
            src_ckpt = tmp_dir / "src.pt"
            out_ckpt = tmp_dir / "upcycled.pt"
            torch.save(
                {
                    "step": 20,
                    "preset": "junkie-v2-tiny",
                    "model_config": dataclasses.asdict(cfg),
                    "model_state_dict": model.state_dict(),
                },
                src_ckpt,
            )
            res = upcycle_junkie_v2_checkpoint(
                input_path=src_ckpt,
                output_path=out_ckpt,
                target_loop_layers=3,
                target_experts=6,
                target_plastic_experts=2,
                verify_parity=True,
                dynamic_vocab_rules=rules_path,
            )
            self.assertEqual(res["dst_vocab_size"], reloaded.vocab_size)
            self.assertGreater(res["composite_tokens_added"], 0)
            loaded_out = torch.load(out_ckpt, map_location="cpu", weights_only=False)
            self.assertEqual(loaded_out["model_config"]["vocab_size"], reloaded.vocab_size)
            self.assertEqual(loaded_out["model_state_dict"]["token_embed.weight"].shape[0], reloaded.vocab_size)

    def test_greedy_generate_repetition_and_ngram_blocking(self) -> None:
        class _LoopingStub(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = type("_Cfg", (), {"rope_max_seq_len": 64})()

            def forward(self, seq: torch.Tensor, **kwargs):
                logits = torch.full((1, seq.size(1), 64), -10.0)
                logits[0, -1, 10] = 5.0
                logits[0, -1, 11] = 4.9
                logits[0, -1, 12] = 4.8
                logits[0, -1, 13] = 4.7
                logits[0, -1, 14] = 4.6
                return type("_Out", (), {"logits": logits})()

        class _IdTok:
            def encode(self, text: str):
                return _SimpleEnc([10, 11])

            def decode(self, ids: list[int]) -> str:
                return ",".join(str(i) for i in ids)

        stub = _LoopingStub()
        tok = _IdTok()
        raw = greedy_generate(
            stub,  # type: ignore[arg-type]
            tok,
            "seed",
            torch.device("cpu"),
            max_new_tokens=6,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
        )
        self.assertEqual(raw, "10,10,10,10,10,10")

        guarded = greedy_generate(
            stub,  # type: ignore[arg-type]
            tok,
            "seed",
            torch.device("cpu"),
            max_new_tokens=6,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
        )
        toks = [int(x) for x in guarded.split(",")]
        self.assertGreater(len(set(toks)), 1)
        trigrams = [tuple(toks[i : i + 3]) for i in range(max(0, len(toks) - 2))]
        self.assertEqual(len(trigrams), len(set(trigrams)))

    def test_adaptive_ema_surprise_gate_lowers_threshold(self) -> None:
        torch.manual_seed(111)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_path = tmp_dir / "tiny_v2.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "model_name": "tiny-v2-adaptive-gate",
                        "hidden_dim": 64,
                        "num_heads": 2,
                        "head_dim": 32,
                        "num_prelude_layers": 1,
                        "num_loop_layers": 2,
                        "num_coda_layers": 1,
                        "num_experts": 4,
                        "num_plastic_experts": 1,
                        "top_k_experts": 2,
                        "expert_hidden_multiplier": 2,
                        "default_loops": 2,
                    }
                ),
                encoding="utf-8",
            )
            bin_path = tmp_dir / "train_u16.bin"
            np.random.default_rng(111).integers(10, 30000, size=1024, dtype=np.uint16).tofile(bin_path)
            ckpt_dir = tmp_dir / "ckpt"

            train_v2_main(
                [
                    "--preset",
                    str(cfg_path),
                    "--checkpoint_dir",
                    str(ckpt_dir),
                    "--fineweb_bin",
                    str(bin_path),
                    "--total_steps",
                    "6",
                    "--batch_size",
                    "2",
                    "--grad_accum_steps",
                    "1",
                    "--seq_len",
                    "32",
                    "--fixed_loops",
                    "2",
                    "--programmatic_ratio",
                    "0.0",
                    "--eval_every",
                    "3",
                    "--eval_batches",
                    "1",
                    "--save_every",
                    "3",
                    "--milestone_every",
                    "0",
                    "--sleep_every",
                    "0",
                    "--log_every",
                    "1",
                    "--precision",
                    "bf16",
                    "--grad_checkpoint_mode",
                    "none",
                    "--auto_predictive_ingest",
                    "--predictive_ingest_start_step",
                    "3",
                    "--predictive_surprise_threshold",
                    "10.0",
                    "--predictive_surprise_mode",
                    "adaptive",
                    "--predictive_surprise_zscore",
                    "0.5",
                    "--predictive_surprise_min_samples",
                    "2",
                    "--device",
                    "cpu",
                ]
            )

            telem = json.loads((ckpt_dir / "telemetry.json").read_text(encoding="utf-8"))
            self.assertEqual(telem["training_mode"], "predictive_ingestion")
            self.assertGreaterEqual(telem["surp_count"], 2)
            self.assertLess(telem["eff_surprise_threshold"], 10.0)

    def test_nvfp4_frozen_logic_experts_pack_train_and_export_roundtrip(self) -> None:
        from lucid_machines.kernels.fast_nvfp4 import NVFP4Linear
        from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer, adapt_state_dict_for_model
        from lucid_machines.optim.centroid import CentroidSteerOptimizer
        from scripts.train_junkie_v2 import _export_standard_state_dict, _pack_logic_experts_nvfp4

        cfg = JunkieV2Config(
            vocab_size=128,
            hidden_dim=64,
            num_heads=4,
            head_dim=16,
            num_prelude_layers=1,
            num_loop_layers=2,
            num_coda_layers=1,
            num_experts=4,
            num_plastic_experts=2,
            top_k_experts=2,
            expert_hidden_multiplier=2,
            default_loops=2,
        )
        model = JunkieV2Transformer(cfg)
        stats = _pack_logic_experts_nvfp4(model, torch.device("cpu"), hadamard=True)
        self.assertEqual(stats["packed_experts"], 4)
        self.assertGreater(stats["packed_params"], 0)
        self.assertGreater(stats["packed_bytes"], 0)

        for blk in model.loop_core:
            for e_idx in range(2):
                self.assertIsInstance(blk.ffn.experts[e_idx][0], NVFP4Linear)
                self.assertIsInstance(blk.ffn.experts[e_idx][2], NVFP4Linear)
            for e_idx in range(2, 4):
                self.assertIsInstance(blk.ffn.experts[e_idx][0], torch.nn.Linear)
                self.assertIsInstance(blk.ffn.experts[e_idx][2], torch.nn.Linear)

        opt = CentroidSteerOptimizer(model, lr=1e-3, use_muon=True, use_triangular_core=True, use_8bit_base=False)
        x = torch.randint(0, 128, (2, 16), dtype=torch.long)
        y = torch.randint(0, 128, (2, 16), dtype=torch.long)
        model.train()
        opt.zero_grad()
        out = model(x, num_loops=2, adaptive_halt=False, return_dict=True, targets=y, compute_jev_loss=True)
        loss = out.lm_loss + 0.1 * out.jev_loss
        loss.backward()

        plastic_grads = [p.grad for p in model.plastic_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
        self.assertGreater(len(plastic_grads), 0)
        self.assertIsNotNone(model.prelude[0].ffn[0].weight.grad)
        opt.step()

        exported_sd = _export_standard_state_dict(model)
        self.assertFalse(any("packed_weight" in k or k.endswith(".scale") for k in exported_sd))
        self.assertIn("loop_core.0.ffn.experts.0.0.weight", exported_sd)

        fresh = JunkieV2Transformer(cfg)
        fresh.load_state_dict(adapt_state_dict_for_model(exported_sd, fresh), strict=True)
        fresh.eval()
        with torch.no_grad():
            f_out = fresh(x, num_loops=2, adaptive_halt=False, return_dict=True)
        self.assertEqual(tuple(f_out.logits.shape), (2, 16, 128))

        from lucid_machines.data.dynamic_tokenizer import DynamicTokenizer
        from scripts.train_junkie_v2 import greedy_generate

        class _StubTok:
            def encode(self, txt: str):
                encoded = [ord(c) % 100 for c in txt] or [1]

                class _Enc:
                    ids = encoded

                return _Enc()

            def decode(self, ids: list[int]) -> str:
                return " ".join(str(i) for i in ids)

        stub_tok = _StubTok()
        dyn = DynamicTokenizer(base_tokenizer=stub_tok, dynamic_id_start=110, _init_curated=False)
        dyn.register_ngram("ab cd", token_id=110)
        sample_txt = greedy_generate(
            model,
            stub_tok,
            "ab cd ef",
            torch.device("cpu"),
            max_new_tokens=6,
            num_loops=2,
            repetition_penalty=1.18,
            no_repeat_ngram_size=3,
            temperature=0.7,
            top_p=0.9,
            seed=42,
            dynamic_tokenizer=dyn,
        )
        self.assertIsInstance(sample_txt, str)

        masked_txt = greedy_generate(
            model,
            stub_tok,
            "ab cd ef",
            torch.device("cpu"),
            max_new_tokens=6,
            num_loops=2,
            temperature=0.45,
            top_p=0.85,
            seed=42,
            dynamic_tokenizer=dyn,
            max_token_id=100,
            compress_prompt=False,
        )
        self.assertIsInstance(masked_txt, str)

    def test_eval_downstream_junkie_v2_synthetic_and_nvfp4_cpu(self) -> None:
        from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer
        from scripts.eval_downstream import main as eval_main

        cfg = JunkieV2Config(
            vocab_size=32000,
            hidden_dim=64,
            num_heads=4,
            head_dim=16,
            num_prelude_layers=1,
            num_loop_layers=2,
            num_coda_layers=1,
            num_experts=4,
            num_plastic_experts=1,
            top_k_experts=2,
            expert_hidden_multiplier=2,
            default_loops=2,
        )
        model = JunkieV2Transformer(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt_path = tmp_dir / "tiny_v2.pt"
            out_json = tmp_dir / "eval_out.json"
            torch.save(
                {
                    "preset": "junkie-v2-tiny-test",
                    "step": 10,
                    "model_config": cfg.__dict__,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            res = eval_main(
                [
                    "--checkpoint",
                    str(ckpt_path),
                    "--device",
                    "cpu",
                    "--nvfp4",
                    "--tasks",
                    "synthetic_mc",
                    "--modes",
                    "loops_2,adaptive_calm",
                    "--max_samples",
                    "4",
                    "--output_json",
                    str(out_json),
                ]
            )
            self.assertEqual(res["model_meta"]["architecture"], "JunkieV2Transformer")
            self.assertTrue(res["model_meta"]["nvfp4"])
            self.assertIn("loops_2", res["modes"])
            self.assertIn("adaptive_calm", res["modes"])
            self.assertEqual(res["modes"]["loops_2"]["by_task"]["synthetic_mc"]["samples"], 4)
            self.assertTrue(out_json.is_file())

    def test_ingest_memory_full_shards_and_cursor_resume(self) -> None:
        from scripts.ingest_memory import main as ingest_main

        class _SimpleTok:
            def get_vocab_size(self) -> int:
                return 256

            def encode(self, txt: str):
                encoded = [ord(c) % 256 for c in txt] or [1]

                class _Enc:
                    ids = encoded

                return _Enc()

            def decode(self, ids: list[int]) -> str:
                return " ".join(str(i) for i in ids)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_path = tmp_dir / "tiny_v2.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "model_name": "tiny-v2-ingest-resume",
                        "hidden_dim": 64,
                        "num_heads": 4,
                        "head_dim": 16,
                        "num_prelude_layers": 1,
                        "num_loop_layers": 2,
                        "num_coda_layers": 1,
                        "num_experts": 4,
                        "num_plastic_experts": 1,
                        "top_k_experts": 2,
                        "expert_hidden_multiplier": 2,
                        "default_loops": 2,
                    }
                ),
                encoding="utf-8",
            )
            shard_dir = tmp_dir / "shards"
            shard_dir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(7)
            rng.integers(5, 250, size=180, dtype=np.uint16).tofile(shard_dir / "shard_0000.bin")
            rng.integers(5, 250, size=180, dtype=np.uint16).tofile(shard_dir / "shard_0001.bin")
            mem_dir = tmp_dir / "mem"

            summary1 = ingest_main(
                [
                    "--preset",
                    str(cfg_path),
                    "--fineweb_bin",
                    str(shard_dir),
                    "--max_memmap_tokens",
                    "0",
                    "--save_every_shards",
                    "1",
                    "--chunk_size",
                    "64",
                    "--memory_dir",
                    str(mem_dir),
                    "--device",
                    "cpu",
                ],
                tokenizer=_SimpleTok(),
            )
            self.assertEqual(summary1["memmap_tokens_ingested"], 360)
            cursor = json.loads((mem_dir / "ingest_cursor.json").read_text(encoding="utf-8"))
            self.assertEqual(cursor["completed_shards"], ["shard_0000.bin", "shard_0001.bin"])

            # Add shard_0002 and verify resume skips shards 0 and 1 cleanly
            rng.integers(5, 250, size=180, dtype=np.uint16).tofile(shard_dir / "shard_0002.bin")
            summary2 = ingest_main(
                [
                    "--preset",
                    str(cfg_path),
                    "--fineweb_bin",
                    str(shard_dir),
                    "--max_memmap_tokens",
                    "0",
                    "--save_every_shards",
                    "1",
                    "--chunk_size",
                    "64",
                    "--memory_dir",
                    str(mem_dir),
                    "--device",
                    "cpu",
                ],
                tokenizer=_SimpleTok(),
            )
            self.assertEqual(summary2["memmap_tokens_ingested"], 180)
            cursor2 = json.loads((mem_dir / "ingest_cursor.json").read_text(encoding="utf-8"))
            self.assertEqual(
                cursor2["completed_shards"],
                ["shard_0000.bin", "shard_0001.bin", "shard_0002.bin"],
            )
            self.assertEqual(cursor2["skipped_resumed_shards"], 2)

    def test_engram_hash_matches_numpy_uint32_layout(self) -> None:
        for n, toks in [(2, [15, 32001]), (3, [0, 12345, 0xFFFFFFFF]), (4, [7, 8, 9, 10])]:
            arr = np.asarray([int(n), *(int(t) & 0xFFFFFFFF for t in toks)], dtype=np.uint32)
            expected = int.from_bytes(hashlib.blake2b(arr.tobytes(), digest_size=8).digest(), "little", signed=False)
            self.assertEqual(HashEngramMemory._hash_ngram(toks, n), expected)

    def test_episodic_bounded_eviction_preserves_verified(self) -> None:
        mem = HashEngramMemory(hidden_dim=32, rank=8, max_episodic=16, write_surprise_threshold=0.0)
        rng = np.random.default_rng(123)
        for i in range(4):
            mem.record_episodic(
                key_comp=rng.standard_normal(8).astype(np.float32),
                val_comp=rng.standard_normal(8).astype(np.float16),
                token_ids=[100 + i, 200 + i],
                surprise=0.2,
                verified=True,
                lesson_kind="failure_fix",
            )
        for i in range(28):
            mem.record_episodic(
                key_comp=rng.standard_normal(8).astype(np.float32),
                val_comp=rng.standard_normal(8).astype(np.float16),
                token_ids=[500 + i, 600 + i],
                surprise=0.05 + 0.01 * i,
                verified=False,
                lesson_kind="fact",
            )
        self.assertLessEqual(len(mem._episodic), 16)
        self.assertIsNotNone(mem._ep_keys)
        self.assertIsNotNone(mem._ep_vals)
        assert mem._ep_keys is not None and mem._ep_vals is not None
        self.assertEqual(mem._ep_keys.shape[0], len(mem._episodic))
        self.assertEqual(mem._ep_vals.shape[0], len(mem._episodic))
        self.assertEqual(sum(1 for r in mem._episodic if r.verified), 4)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ep_mem"
            mem.save(root)
            reloaded = HashEngramMemory.load(root)
            self.assertEqual(reloaded.max_episodic, 16)
            self.assertEqual(len(reloaded._episodic), len(mem._episodic))
            self.assertEqual(sum(1 for r in reloaded._episodic if r.verified), 4)

    def test_batched_ingest_tokens_matches_single_chunk(self) -> None:
        torch.manual_seed(91)
        cfg = JunkieV2Config(
            vocab_size=128,
            hidden_dim=32,
            num_heads=2,
            head_dim=16,
            num_prelude_layers=1,
            num_loop_layers=2,
            num_coda_layers=1,
            num_experts=4,
            num_plastic_experts=1,
            top_k_experts=2,
            expert_hidden_multiplier=2,
            default_loops=2,
            rope_max_seq_len=32,
        )
        model = JunkieV2Transformer(cfg)
        toks = list(range(1, 75))  # 4 full chunks of 16 + 1 remainder chunk of 10

        mem_single = HashEngramMemory(hidden_dim=32, rank=8, write_surprise_threshold=0.0)
        cart_single = DeltaNetMemoryCartridge(preset="tiny", hidden_dim=32, num_heads=2, head_dim=16)
        res_single = mem_single.ingest_tokens(
            model, toks, chunk_size=16, batch_size=1, cartridge=cart_single, force_episodic=True
        )

        mem_batched = HashEngramMemory(hidden_dim=32, rank=8, write_surprise_threshold=0.0)
        cart_batched = DeltaNetMemoryCartridge(preset="tiny", hidden_dim=32, num_heads=2, head_dim=16)
        res_batched = mem_batched.ingest_tokens(
            model, toks, chunk_size=16, batch_size=4, cartridge=cart_batched, force_episodic=True
        )

        self.assertEqual(res_batched["tokens_ingested"], 74)
        self.assertEqual(res_batched["chunks_processed"], res_single["chunks_processed"])
        self.assertEqual(res_batched["engrams_written"], res_single["engrams_written"])
        self.assertEqual(res_batched["episodic_written"], res_single["episodic_written"])
        self.assertEqual(cart_batched.tokens_ingested, 74)

    def test_evolve_junkie_v2_accepts_memory_and_replay_db(self) -> None:
        torch.manual_seed(102)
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
            expert_hidden_multiplier=2,
            default_loops=2,
            rope_max_seq_len=64,
        )
        model = JunkieV2Transformer(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt_path = tmp_dir / "toy.pt"
            torch.save(
                {
                    "preset": "junkie-v2-toy-test",
                    "step": 5,
                    "model_config": dataclasses.asdict(cfg),
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )

            mem = HashEngramMemory(hidden_dim=64, rank=16, write_surprise_threshold=0.0)
            cart = DeltaNetMemoryCartridge(preset="toy", hidden_dim=64, num_heads=4, head_dim=16)
            mem.ingest_tokens(
                model,
                list(range(10, 74)),
                chunk_size=16,
                batch_size=2,
                cartridge=cart,
                force_episodic=True,
            )
            mem_dir = tmp_dir / "mem_pack"
            mem.save(mem_dir)
            cart.save(mem_dir / "cartridge.pt")

            replay_db = tmp_dir / "replay.sqlite"
            buf = VerifiedReplayBuffer(replay_db, surprise_threshold=0.0)
            exported = mem.export_for_sleep_consolidation(buf, min_recalls=0, max_items=8)
            self.assertGreater(exported, 0)

            out_dir = tmp_dir / "evolved"
            summary = evolve_main(
                [
                    "--checkpoint",
                    str(ckpt_path),
                    "--tokenizer_path",
                    str(tmp_dir / "missing_tok.json"),
                    "--output_dir",
                    str(out_dir),
                    "--memory_dir",
                    str(mem_dir),
                    "--replay_db",
                    str(replay_db),
                    "--seq_len",
                    "32",
                    "--calib_batches",
                    "2",
                    "--generations",
                    "1",
                    "--population_size",
                    "2",
                    "--top_k_verify",
                    "1",
                    "--sleep_steps",
                    "1",
                    "--device",
                    "cpu",
                ]
            )
            self.assertTrue((out_dir / "evolved_best.pt").is_file())
            self.assertEqual(summary["memory_dir"], str(mem_dir))
            self.assertEqual(summary["replay_db"], str(replay_db))
            self.assertGreater(summary["replay_stats"]["total_entries"], exported)
            self.assertEqual(len(summary["generations"]), 1)

    def test_extract_sample_text_frontier_2026_schemas(self) -> None:
        self.assertIn("junkie_reasoning_2026", CURRICULUM_MIX_PRESETS)
        self.assertIn("junkie_knowledge_2026", CURRICULUM_MIX_PRESETS)

        s_math = _extract_sample_text({"problem": "2+2?", "generated_solution": "The sum is 4."})
        self.assertIn("2+2?", s_math)
        self.assertIn("The sum is 4.", s_math)

        s_prism = _extract_sample_text({"problem": "Prove x=1", "solution": "By identity."})
        self.assertIn("Prove x=1", s_prism)
        self.assertIn("By identity.", s_prism)

        s_cf = _extract_sample_text({"query": "Sort a list in Python", "answer": "sorted(xs)"})
        self.assertIn("Sort a list in Python", s_cf)
        self.assertIn("sorted(xs)", s_cf)

        s_oc = _extract_sample_text({"input": "Solve DP", "reasoning": "Use memoization", "output": "def dp(): pass"})
        self.assertIn("Solve DP", s_oc)
        self.assertIn("<thought>", s_oc)
        self.assertIn("def dp(): pass", s_oc)

    def test_fast_engram_hash_ingest_and_lookup_cpu(self) -> None:
        torch.manual_seed(303)
        M, V, R = 1024, 128, 16
        toks = torch.randint(0, V, (256,), dtype=torch.int32)
        e_proj = torch.randn(V, R, dtype=torch.float32)

        fk = torch.zeros(M, dtype=torch.int64)
        fvs = torch.zeros(M, R, dtype=torch.float32)
        fc = torch.zeros(M, dtype=torch.int32)
        fnt = torch.full((M,), -1, dtype=torch.int32)
        res = fast_engram_ingest_chunk(toks, e_proj, fk, fvs, fc, fnt, ngram_sizes=(2, 3))
        self.assertGreater(res["engrams_indexed"], 0)
        fv = (fvs / fc.clamp_min(1).unsqueeze(-1).float()).to(torch.float16)

        avg_vecs, hit_mask = fast_engram_lookup_batch(toks[:32].view(2, 16), fk, fv, ngram_sizes=(2, 3))
        self.assertEqual(avg_vecs.shape, (2, 16, R))
        self.assertGreater(int(hit_mask.sum().item()), 20)

        cfg = self._tiny_cfg(vocab_size=V, hidden_dim=32, rope_max_seq_len=32)
        model = JunkieV2Transformer(cfg)
        mem = HashEngramMemory(hidden_dim=32, rank=R, flat_table_size=M)
        ing_res = mem.ingest_tokens_fast_engram(model, toks.numpy(), table_size=M, chunk_tokens=128)
        self.assertEqual(ing_res["tokens_ingested"], 256)
        self.assertGreater(ing_res["active_slots"], 100)

        inp = toks[:16].view(1, 16).long()
        hidden = torch.randn(1, 16, 32)
        delta, hits = mem.retrieve_engram_residual(inp, hidden, alpha=0.15)
        self.assertGreater(hits, 8)
        self.assertTrue(bool(torch.isfinite(delta).all().item()))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fast_mem"
            mem.save(root)
            loaded = HashEngramMemory.load(root)
            self.assertEqual(loaded.stats()["flat_table_size"], M)
            self.assertEqual(loaded.stats()["flat_active_slots"], ing_res["active_slots"])
            delta2, hits2 = loaded.retrieve_engram_residual(inp, hidden, alpha=0.15)
            self.assertEqual(hits2, hits)
            self.assertLess((delta2 - delta).abs().max().item(), 1e-4)

    def test_eval_downstream_batched_greedy_matches_single(self) -> None:
        from scripts.eval_downstream import _generate_greedy_eval, _generate_greedy_eval_batch

        torch.manual_seed(404)
        tok = _TestTokenizer()
        cfg = self._tiny_cfg(vocab_size=64, hidden_dim=32, rope_max_seq_len=64)
        model = JunkieV2Transformer(cfg)
        model.eval()
        prompts = [
            "Compute 2+2",
            "Solve step by step: 14 * 3 + 9",
            "Short",
            "A slightly longer prompt to test mixed lengths in length-sorted batches",
            "Another question: what is the remainder when 97 is divided by 5?",
        ]
        single_out = [
            _generate_greedy_eval(
                model,
                tok,
                p,
                "loops_2",
                max_new_tokens=8,
                max_seq_len=64,
                device=torch.device("cpu"),
                calm_tau=0.20,
                calm_entropy_beta=0.25,
                calm_calib_entropy=3.5,
                base_vocab_limit=64,
            )
            for p in prompts
        ]
        batch_out = _generate_greedy_eval_batch(
            model,
            tok,
            prompts,
            "loops_2",
            batch_size=3,
            max_new_tokens=8,
            max_seq_len=64,
            device=torch.device("cpu"),
            calm_tau=0.20,
            calm_entropy_beta=0.25,
            calm_calib_entropy=3.5,
            base_vocab_limit=64,
        )
        self.assertEqual(batch_out, single_out)

    def test_low_cpu_mem_mmap_checkpoint_load_matches_standard(self) -> None:
        torch.manual_seed(505)
        cfg = self._tiny_cfg(vocab_size=64, hidden_dim=32, rope_max_seq_len=32)
        src_model = JunkieV2Transformer(cfg).to(dtype=torch.bfloat16)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "toy_bf16.pt"
            torch.save(
                {
                    "step": 7,
                    "preset": "junkie-v2-tiny",
                    "model_config": dataclasses.asdict(cfg),
                    "model_state_dict": src_model.state_dict(),
                },
                ckpt_path,
            )
            ckpt_mmap = safe_torch_load(ckpt_path, mmap=True)
            m_low = build_junkie_v2_from_checkpoint(
                ckpt_mmap,
                vocab_size_fallback=64,
                device=torch.device("cpu"),
                dtype=torch.bfloat16,
                low_cpu_mem=True,
            )
            m_std = build_junkie_v2_from_checkpoint(
                ckpt_mmap,
                vocab_size_fallback=64,
                device=torch.device("cpu"),
                dtype=torch.bfloat16,
                low_cpu_mem=False,
            )
            self.assertFalse(any(p.device.type == "meta" for p in m_low.parameters()))
            self.assertFalse(any(b.device.type == "meta" for b in m_low.buffers()))
            self.assertEqual(m_low.token_embed.weight.data_ptr(), m_low.final_head.weight.data_ptr())

            ropes_low = [mod for mod in m_low.modules() if isinstance(mod, RotaryEmbedding)]
            ropes_std = [mod for mod in m_std.modules() if isinstance(mod, RotaryEmbedding)]
            self.assertEqual(len(ropes_low), len(ropes_std))
            for r_low, r_std in zip(ropes_low, ropes_std):
                for bname in ("inv_freq", "cos_cached", "sin_cached"):
                    diff = (getattr(r_low, bname) - getattr(r_std, bname)).abs().max().item()
                    self.assertEqual(diff, 0.0)

            inp = torch.randint(0, 64, (2, 12), dtype=torch.long)
            with torch.no_grad():
                out_low = m_low(inp, num_loops=2, return_dict=True).logits
                out_std = m_std(inp, num_loops=2, return_dict=True).logits
            self.assertLess((out_low.float() - out_std.float()).abs().max().item(), 1e-4)

            evolve_model, _ = load_model_from_checkpoint_or_preset(
                checkpoint_path=ckpt_path,
                preset="junkie-v2-tiny",
                vocab_size=64,
                device=torch.device("cpu"),
            )
            self.assertFalse(any(p.device.type == "meta" for p in evolve_model.parameters()))
            self.assertFalse(any(b.device.type == "meta" for b in evolve_model.buffers()))
            loss = evolve_model(inp, num_loops=2, return_dict=True).logits.float().sum()
            loss.backward()
            self.assertIsNotNone(evolve_model.final_head.weight.grad)

    def test_junkie_v2_incremental_gla_cache_matches_full_forward(self) -> None:
        from scripts.eval_downstream import _generate_greedy_eval_batch

        torch.manual_seed(606)
        tok = _TestTokenizer()
        cfg = self._tiny_cfg(vocab_size=64, hidden_dim=32, rope_max_seq_len=64)
        model = JunkieV2Transformer(cfg).eval()
        inp = torch.randint(4, 60, (2, 16), dtype=torch.long)

        # Build HashEngramMemory with BOTH flat table and _engram_vecs dict populated.
        mem = HashEngramMemory(hidden_dim=32, rank=16, flat_table_size=256)
        mem.ingest_tokens_fast_engram(model, inp[0].numpy(), table_size=256, chunk_tokens=16)
        mem.ingest_tokens(model, inp[0].tolist(), chunk_size=16, batch_size=1)

        with torch.no_grad():
            for active_mem in (None, mem):
                full_logits = model(
                    inp,
                    num_loops=2,
                    return_dict=True,
                    update_stats=False,
                    memory=active_mem,
                ).logits
                out_pre = model(
                    inp[:, :12],
                    num_loops=2,
                    return_dict=True,
                    update_stats=False,
                    memory=active_mem,
                    use_cache=True,
                )
                cache = out_pre.past_key_values
                self.assertIsNotNone(cache)
                step_logits = [out_pre.logits]
                for t in range(12, 16):
                    out_step = model(
                        inp[:, t : t + 1],
                        num_loops=2,
                        return_dict=True,
                        update_stats=False,
                        memory=active_mem,
                        past_key_values=cache,
                        use_cache=True,
                    )
                    cache = out_step.past_key_values
                    step_logits.append(out_step.logits)
                cat_logits = torch.cat(step_logits, dim=1)
                diff = (full_logits - cat_logits).abs().max().item()
                self.assertLess(diff, 1e-4)

        calm_out = _generate_greedy_eval_batch(
            model,
            tok,
            [
                "Short",
                "Mixed length adaptive calm test",
                "Another longer sequence for adaptive calm caching parity",
            ],
            "adaptive_calm",
            batch_size=3,
            max_new_tokens=6,
            max_seq_len=64,
            device=torch.device("cpu"),
            calm_tau=0.20,
            calm_entropy_beta=0.25,
            calm_calib_entropy=3.5,
            memory=mem,
            base_vocab_limit=64,
        )
        self.assertEqual(len(calm_out), 3)
        for txt, loops_used in calm_out:
            self.assertIsInstance(txt, str)
            self.assertGreater(loops_used, 0)

    def test_memory_backed_sleep_consolidation_distills_memory_into_plastic_experts(self) -> None:
        from lucid_machines.optim.centroid import CentroidSteerOptimizer
        from lucid_machines.trainer.junkie_evolution import SleepConsolidationEngine

        torch.manual_seed(707)
        cfg = self._tiny_cfg(vocab_size=64, hidden_dim=32, rope_max_seq_len=64)
        model = JunkieV2Transformer(cfg)
        mem = HashEngramMemory(hidden_dim=32, rank=16, write_surprise_threshold=0.0)
        cart = DeltaNetMemoryCartridge(preset="toy", hidden_dim=32, num_heads=2, head_dim=16)
        mem.ingest_tokens(model, list(range(5, 61)), chunk_size=16, batch_size=2, cartridge=cart, force_episodic=True)

        logic_snap = [p.detach().clone() for p in model.logic_parameters()]
        plastic_snap = model.snapshot_plastic_weights()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            buf = VerifiedReplayBuffer(tmp_dir / "sleep.sqlite", surprise_threshold=0.0)
            buf.record("1+1=?", "2", loop_count_t=4, surprise_score=0.8, verifier_passed=True, family="reasoning_sleep")

            def _enc(items):
                xs = torch.randint(4, 60, (len(items), 16), dtype=torch.long)
                ys = torch.randint(4, 60, (len(items), 16), dtype=torch.long)
                return xs, ys

            opt = CentroidSteerOptimizer(model, lr=1e-3, expert_lr=1e-3, rank=8, steer_scale=0.35)
            engine = SleepConsolidationEngine(model, opt, buf, max_forgetting_tol=0.5)
            s_res = engine.consolidate(
                _enc,
                steps=2,
                batch_size=1,
                compile_from_loops=2,
                compile_to_loops=1,
                jev_weight=0.10,
                device=torch.device("cpu"),
                memory=mem,
                memory_cartridge=cart,
                use_chunked_ce=True,
            )
            self.assertEqual(s_res["steps_run"], 2)
            self.assertGreater(s_res["mean_compile_loss"], 0.0)
            self.assertGreaterEqual(s_res["mean_jev_loss"], 0.0)
            for p_now, p_old in zip(model.logic_parameters(), logic_snap):
                self.assertEqual((p_now - p_old).abs().max().item(), 0.0)
            self.assertTrue(
                any((p_now - p_old).abs().max().item() > 0.0 for p_now, p_old in zip(model.plastic_parameters(), plastic_snap))
            )

            ckpt_path = tmp_dir / "toy.pt"
            torch.save(
                {
                    "step": 3,
                    "preset": "junkie-v2-tiny",
                    "model_config": dataclasses.asdict(cfg),
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            r_bin = tmp_dir / "reasoning.bin"
            np.random.default_rng(707).integers(4, 60, size=512, dtype=np.uint16).tofile(r_bin)
            tok_path = tmp_dir / "tok.json"
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from tokenizers.pre_tokenizers import Whitespace

            vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
            for i in range(4, 64):
                vocab[f"tok{i}"] = i
            t_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
            t_obj.pre_tokenizer = Whitespace()
            t_obj.save(str(tok_path))

            mem_dir = tmp_dir / "mem"
            mem.save(mem_dir)
            cart.save(mem_dir / "cartridge.pt")

            out_dir = tmp_dir / "evolved"
            summary = evolve_main(
                [
                    "--checkpoint",
                    str(ckpt_path),
                    "--tokenizer_path",
                    str(tok_path),
                    "--output_dir",
                    str(out_dir),
                    "--memory_dir",
                    str(mem_dir),
                    "--reasoning_bin",
                    str(r_bin),
                    "--reasoning_replay_items",
                    "4",
                    "--seq_len",
                    "16",
                    "--calib_batches",
                    "2",
                    "--generations",
                    "1",
                    "--population_size",
                    "2",
                    "--top_k_verify",
                    "1",
                    "--sleep_steps",
                    "2",
                    "--device",
                    "cpu",
                ]
            )
            self.assertTrue((out_dir / "evolved_best.pt").is_file())
            self.assertIn("generations", summary)

    def test_flat_engram_anti_saturation_compaction_and_purity_gating(self) -> None:
        torch.manual_seed(123)
        cfg = self._tiny_cfg()
        model = JunkieV2Transformer(cfg).eval()
        # Construct well-separated embeddings so mixed next-tokens have low vector purity (<0.35).
        with torch.no_grad():
            q, _ = torch.linalg.qr(torch.randn(cfg.vocab_size, cfg.hidden_dim))
            model.token_embed.weight.copy_(q)

        mem = HashEngramMemory(hidden_dim=cfg.hidden_dim, rank=16, ngram_sizes=(3,))
        seed_stream: list[int] = []
        # Crisp factual 3-gram (10, 11, 12) -> always predicts 13 (purity ~ 1.0)
        for _ in range(6):
            seed_stream.extend([10, 11, 12, 13, 0])
        # Low-purity stopword 3-gram (20, 21, 22) -> followed by 16 distinct next tokens (low norm)
        for nxt in range(30, 46):
            seed_stream.extend([20, 21, 22, nxt, 0])
        mem.ingest_tokens_fast_engram(
            model,
            seed_stream,
            table_size=512,
            chunk_tokens=256,
            normalize_vectors=True,
        )

        # Now ingest enough diverse 3-grams to push the 512-slot table above 70% load and trigger compaction
        filler_stream: list[int] = []
        for a in range(1, 19):
            for b in range(1, 6):
                filler_stream.extend([a, (a * 3 + b) % 62 + 1, (a * 5 + b * 2) % 62 + 1, (a + b) % 62 + 1])

        res = mem.ingest_tokens_fast_engram(
            model,
            filler_stream,
            table_size=512,
            chunk_tokens=512,
            normalize_vectors=True,
            max_load_factor=0.70,
            min_purity=0.35,
            max_stopword_count=2000,
        )
        self.assertLessEqual(res["load_factor"], 0.70)
        self.assertTrue(mem.flat_normalized)
        self.assertAlmostEqual(mem.min_flat_purity, 0.35, places=5)

        # Align query hidden state slightly with token 13's projected direction so default cosine gating (>0) activates.
        tok13_proj = mem.decompress(
            mem.compress(model.token_embed.weight[13:14].detach().float()),
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        h = (tok13_proj.unsqueeze(0).expand(1, 3, -1) + 0.1).contiguous()
        crisp_ids = torch.tensor([[10, 11, 12]], dtype=torch.long)
        noisy_ids = torch.tensor([[20, 21, 22]], dtype=torch.long)

        delta_crisp, hits_crisp = mem.retrieve_engram_residual(crisp_ids, h, alpha=0.15)
        delta_noisy, hits_noisy = mem.retrieve_engram_residual(noisy_ids, h, alpha=0.15)
        self.assertEqual(hits_crisp, 1)
        self.assertGreater(float(delta_crisp.abs().max().item()), 1e-4)
        self.assertEqual(hits_noisy, 0)
        self.assertEqual(float(delta_noisy.abs().max().item()), 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            save_dir = Path(tmp) / "anti_sat_mem"
            mem.save(save_dir)
            reloaded = HashEngramMemory.load(save_dir)
            self.assertTrue(reloaded.flat_normalized)
            self.assertAlmostEqual(reloaded.min_flat_purity, 0.35, places=5)
            self.assertGreaterEqual(reloaded.min_flat_count, 2)
            d_c2, h_c2 = reloaded.retrieve_engram_residual(crisp_ids, h, alpha=0.15)
            d_n2, h_n2 = reloaded.retrieve_engram_residual(noisy_ids, h, alpha=0.15)
            self.assertEqual(h_c2, 1)
            self.assertEqual(h_n2, 0)
            self.assertTrue(torch.allclose(delta_crisp, d_c2, atol=1e-5))
            self.assertEqual(float(d_n2.abs().max().item()), 0.0)

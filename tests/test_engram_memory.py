"""CPU-only verification for 3-Tier Zero-Training Hash+Token Memory, DeltaNet Cartridges, and Sleep Export."""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

import torch

from lucid_machines.model.engram_memory import DeltaNetMemoryCartridge, HashEngramMemory
from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer
from lucid_machines.trainer.junkie_evolution import VerifiedReplayBuffer
from scripts.ingest_memory import main as ingest_main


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

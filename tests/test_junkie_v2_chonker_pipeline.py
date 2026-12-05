"""CPU-only verification for Rotating Shard Engine, Function-Preserving 500M->1.5B Upcycler, and Precision Cross-Loading."""

from __future__ import annotations

import dataclasses
import gc
import json
import random
import tempfile
import time
import unittest
from pathlib import Path

import torch

from lucid_machines.data.dataset import CURRICULUM_MIX_PRESETS, _extract_sample_text, parse_dataset_mix
from lucid_machines.model.base import CANONICAL_MODEL_SPECS, get_model_spec
from lucid_machines.model.junkie_v2 import (
    JunkieV2Config,
    JunkieV2Transformer,
    adapt_state_dict_for_model,
)
from lucid_machines.optim.centroid import CentroidSteerOptimizer
from scripts.expand_depth import upcycle_junkie_v2_checkpoint
from scripts.prepare_local_dataset import DEFAULT_PRESET_TOKENS, _AsyncStreamPool, prepare_dataset
from scripts.train_junkie_v2 import FineWebMemmapSampler


class _SimpleEnc:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class _DummyByteTokenizer:
    def get_vocab_size(self) -> int:
        return 512

    def token_to_id(self, tok: str) -> int | None:
        return 3 if tok == "[SEP]" else None

    def encode(self, text: str) -> _SimpleEnc:
        return _SimpleEnc([min(510, (b % 250) + 10) for b in text.encode("utf-8")])

    def encode_batch(self, texts: list[str]) -> list[_SimpleEnc]:
        return [self.encode(t) for t in texts]

    def decode(self, ids: list[int]) -> str:
        return bytes((max(32, min(126, i + 22)) for i in ids)).decode("ascii", errors="ignore")


class TestChonkerPipelineCPU(unittest.TestCase):
    def test_agentic_preset_and_rotating_shard_engine_with_live_refresh(self) -> None:
        self.assertIn("junkie_agentic", CURRICULUM_MIX_PRESETS)
        self.assertIn("junkie_agentic", DEFAULT_PRESET_TOKENS)
        self.assertGreater(len(parse_dataset_mix("junkie_agentic")), 0)

        traj_text = _extract_sample_text(
            {
                "task": "Compute 2+2",
                "thought": "Use python calculator",
                "tool_call": "python('print(2+2)')",
                "tool_result": "4",
                "final_answer": "4",
            }
        )
        self.assertIn("<thought>", traj_text)
        self.assertIn("<tool_call>", traj_text)
        self.assertIn("<tool_result>", traj_text)
        self.assertIn("<final>", traj_text)

        tok = _DummyByteTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jsonl_path = tmp_dir / "agentic_corpus.jsonl"
            with open(jsonl_path, "w", encoding="utf-8") as fp:
                for i in range(40):
                    fp.write(
                        json.dumps(
                            {
                                "task": f"Solve step {i}",
                                "thought": "Inspect workspace and verify output " * 6,
                                "tool_call": f"run_check({i})",
                                "tool_result": f"ok_{i}",
                                "final_answer": f"done_{i}",
                            }
                        )
                        + "\n"
                    )

            out_dir = tmp_dir / "shards_root"
            mix = f"{jsonl_path}:default:1.0"
            # Phase 1: bootstrap first 2 shards (256 tokens each)
            res1 = prepare_dataset(
                mix,
                target_tokens=1024,
                output_dir=out_dir,
                batch_docs=8,
                shard_tokens=256,
                max_new_shards=2,
                max_shards_on_disk=3,
                sharded=True,
                tokenizer=tok,
            )
            shard_dir = Path(res1["shard_dir"])
            self.assertEqual(res1["completed_shards"], 2)
            self.assertTrue((shard_dir / "manifest.json").is_file())

            sampler = FineWebMemmapSampler(shard_dir, seq_len=16, eval_windows=4, seed=7, refresh_interval_sec=0.0)
            self.assertEqual(len(sampler._shards), 2)
            anchor_eval_batch = sampler.get_eval_batch(0, 2, torch.device("cpu"))[0].clone()

            # Release sampler mmaps before rotating prune on Windows, then write 2 more shards with cap=2
            sampler.close()
            gc.collect()

            res2 = prepare_dataset(
                mix,
                target_tokens=1024,
                output_dir=out_dir,
                batch_docs=8,
                shard_tokens=256,
                max_new_shards=2,
                max_shards_on_disk=2,
                sharded=True,
                tokenizer=tok,
            )
            manifest = json.loads(Path(res2["manifest_path"]).read_text(encoding="utf-8"))
            self.assertEqual(res2["completed_shards"], 4)
            self.assertLessEqual(len(res2["active_shards"]), 2)
            self.assertIn("shard_0000.bin", res2["active_shards"])
            self.assertGreaterEqual(len(manifest["pruned_shards"]), 1)

            # Recreate sampler and verify stationary anchored eval + live shards work cleanly
            sampler2 = FineWebMemmapSampler(shard_dir, seq_len=16, eval_windows=4, seed=7, refresh_interval_sec=0.0)
            try:
                self.assertTrue(torch.equal(anchor_eval_batch, sampler2.get_eval_batch(0, 2, torch.device("cpu"))[0]))
                xb, yb = sampler2.sample_train_batch(2, torch.device("cpu"))
                self.assertEqual(xb.shape, (2, 16))
                self.assertEqual(yb.shape, (2, 16))
            finally:
                sampler2.close()
                gc.collect()

    def test_junkie_v2_upcycle_exact_function_preservation(self) -> None:
        torch.manual_seed(123)
        cfg = JunkieV2Config(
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
        )
        src_model = JunkieV2Transformer(cfg)
        src_tot, _ = src_model.compute_exact_params()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_ckpt = tmp_dir / "src.pt"
            dst_ckpt = tmp_dir / "dst_exact.pt"
            torch.save(
                {
                    "step": 42,
                    "tokens_seen": 123456,
                    "preset": "junkie-v2-tiny",
                    "model_config": dataclasses.asdict(cfg),
                    "model_state_dict": src_model.state_dict(),
                },
                src_ckpt,
            )

            summary = upcycle_junkie_v2_checkpoint(
                input_path=src_ckpt,
                output_path=dst_ckpt,
                target_loop_layers=4,
                target_experts=8,
                target_plastic_experts=2,
                strategy="best_loop",
                smooth_scale=0.0,
                noise_scale=0.0,
                verify_parity=True,
            )
            self.assertEqual(summary["src_loop_layers"], 2)
            self.assertEqual(summary["dst_loop_layers"], 4)
            self.assertEqual(summary["src_experts"], 4)
            self.assertEqual(summary["dst_experts"], 8)
            self.assertEqual(summary["dst_plastic_experts"], 2)
            self.assertGreater(summary["dst_total_params"], src_tot)
            self.assertLess(summary["probe_logit_max_diff"], 1e-3)
            self.assertLess(abs(summary["probe_loss_delta"]), 1e-3)

            loaded = torch.load(dst_ckpt, map_location="cpu", weights_only=False)
            self.assertEqual(loaded["tokens_seen"], 123456)
            rebuilt_cfg = JunkieV2Config(**loaded["model_config"])
            rebuilt = JunkieV2Transformer(rebuilt_cfg)
            rebuilt.load_state_dict(loaded["model_state_dict"], strict=True)

    def test_junkie_v2_upcycle_fp8_nvfp4_chunked_ce_and_centroid_steer_backward(self) -> None:
        torch.manual_seed(77)
        cfg = JunkieV2Config(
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
        )
        src_model = JunkieV2Transformer(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_ckpt = tmp_dir / "src.pt"
            dst_ckpt = tmp_dir / "dst_smooth.pt"
            torch.save(
                {
                    "step": 10,
                    "tokens_seen": 5000,
                    "model_config": dataclasses.asdict(cfg),
                    "model_state_dict": src_model.state_dict(),
                },
                src_ckpt,
            )

            upcycle_junkie_v2_checkpoint(
                input_path=src_ckpt,
                output_path=dst_ckpt,
                target_loop_layers=4,
                target_experts=8,
                target_plastic_experts=2,
                strategy="interleave",
                smooth_scale=0.05,
                noise_scale=1e-3,
                verify_parity=True,
            )
            up_ckpt = torch.load(dst_ckpt, map_location="cpu", weights_only=False)
            up_cfg_dict = dict(up_ckpt["model_config"])

            for prec_flags in ({"use_fp8": True, "use_fp4": False}, {"use_fp8": False, "use_fp4": True}):
                m_cfg = JunkieV2Config(**{**up_cfg_dict, **prec_flags})
                m = JunkieV2Transformer(m_cfg)
                adapted = adapt_state_dict_for_model(up_ckpt["model_state_dict"], m)
                m.load_state_dict(adapted, strict=True)
                opt = CentroidSteerOptimizer(
                    m,
                    lr=1e-3,
                    expert_lr=1e-3,
                    muon_lr=1e-3,
                    rank=8,
                    use_muon=True,
                    use_triangular_core=True,
                )
                x = torch.randint(0, 64, (2, 12), dtype=torch.long)
                y = torch.roll(x, shifts=-1, dims=1)
                m.train()
                opt.zero_grad()
                out = m(
                    x,
                    num_loops=2,
                    adaptive_halt=False,
                    return_dict=True,
                    compute_jev_loss=True,
                    targets=y,
                    use_chunked_ce=True,
                    ce_chunk_size=6,
                )
                self.assertIsNotNone(out.lm_loss)
                loss = out.lm_loss + 0.05 * out.jev_loss
                self.assertTrue(bool(torch.isfinite(loss).item()))
                loss.backward()

                # Newly upcycled loop layers and new experts receive finite non-zero gradients
                new_loop_blk = m.loop_core[-2]
                exp_grads = [
                    p.grad for exp in new_loop_blk.ffn.experts for p in exp.parameters() if p.grad is not None
                ]
                self.assertGreater(len(exp_grads), 0)
                self.assertTrue(any(float(g.abs().sum().item()) > 0.0 for g in exp_grads))
                opt.step()

    def test_junkie_v2_1_5b_preset_meta_params(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "models" / "configs" / "junkie-v2-1.5b.json"
        self.assertTrue(cfg_path.is_file())
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        spec = get_model_spec("junkie-v2-1.5b")
        self.assertIn("junkie-v2-1.5b", CANONICAL_MODEL_SPECS)
        self.assertEqual(spec.num_experts, 16)
        self.assertEqual(spec.extra_config["num_loop_layers"], 10)

        valid_fields = {f.name for f in dataclasses.fields(JunkieV2Config)}
        cfg = JunkieV2Config(**{k: v for k, v in raw.items() if k in valid_fields})
        with torch.device("meta"):
            m = JunkieV2Transformer(cfg)
        tot, act = m.compute_exact_params()
        self.assertEqual(tot, int(raw["total_params"]))
        self.assertEqual(act, int(raw["active_params"]))
        self.assertGreater(tot, 1_500_000_000)
        self.assertLess(act, 450_000_000)

    def test_async_stream_pool_nonblocking_when_sibling_stalls(self) -> None:
        def _factory(repo: str, _cfg: str | None):
            if repo == "slow_repo":
                yield {"text": "slow initial doc"}
                while True:
                    time.sleep(0.4)
                    yield {"text": "slow delayed doc"}
            else:
                for i in range(40):
                    yield {"text": f"fast doc {i} from {repo}"}

        pool = _AsyncStreamPool(
            "slow_repo:default:0.5,fast_repo:default:0.5",
            _factory,
            batch_docs=4,
            queue_depth=4,
        )
        try:
            rng = random.Random(7)
            pulled: list[str] = []
            t0 = time.perf_counter()
            for _ in range(5):
                batch = pool.pull_batch(rng, wait_timeout=1.0)
                if batch:
                    pulled.extend(batch)
            elapsed = time.perf_counter() - t0
            self.assertGreaterEqual(len(pulled), 8)
            self.assertTrue(any("fast doc" in txt for txt in pulled))
            self.assertLess(elapsed, 0.75)
        finally:
            pool.close()

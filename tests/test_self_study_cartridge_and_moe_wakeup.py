"""Unit tests for usable-model upgrades:
1. Mixed-dtype (BF16 hidden + FP32 lm_head) chunked cross-entropy backward safety.
2. MoE auxiliary-loss-free expert_bias flush waking dead experts via CentroidSteerOptimizer.step().
3. Gradient-compiled Self-Study Neural Cartridges (zero base-weight mutation + save/reload + loss drop).
4. Sandbox-verified TinyGSM Python solver & structured JSON TIR generation.
5. Batched vs batch-1 MC choice scoring exact parity in eval_downstream.py.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_downstream  # noqa: E402

from lucid_machines.kernels.fast_cross_entropy import chunked_cross_entropy_from_hidden  # noqa: E402
from lucid_machines.model.engram_memory import DeltaNetMemoryCartridge  # noqa: E402
from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer  # noqa: E402
from lucid_machines.model.tensor_cartridge import compile_self_study_cartridge  # noqa: E402
from lucid_machines.optim.centroid import CentroidSteerOptimizer  # noqa: E402
from lucid_machines.trainer.copy_reading_curriculum import generate_cognitive_copy_examples  # noqa: E402


class _ByteTok:
    def get_vocab_size(self) -> int:
        return 256

    def encode(self, text: str):
        class _Enc:
            def __init__(self, ids: list[int]) -> None:
                self.ids = ids

        return _Enc([int(b) for b in text.encode("utf-8", errors="ignore")] or [1])

    def decode(self, ids: list[int]) -> str:
        return bytes([int(x) % 256 for x in ids]).decode("utf-8", errors="ignore")


def _tiny_junkie(num_experts: int = 8) -> JunkieV2Transformer:
    cfg = JunkieV2Config(
        vocab_size=256,
        hidden_dim=32,
        num_heads=4,
        head_dim=8,
        num_prelude_layers=1,
        num_loop_layers=1,
        num_coda_layers=1,
        num_experts=num_experts,
        num_plastic_experts=0,
        top_k_experts=2,
        shared_expert=True,
        expert_hidden_multiplier=2,
        default_loops=2,
        min_loops=1,
        max_loops=2,
        use_swiglu=True,
        coda_use_sdpa=False,
    )
    return JunkieV2Transformer(cfg)


class TestSelfStudyCartridgeAndMoEWakeup(unittest.TestCase):
    def test_mixed_dtype_bf16_hidden_fp32_head_chunked_ce(self) -> None:
        torch.manual_seed(7)
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            from lucid_machines.kernels.dispatcher import set_turbo_mode

            set_turbo_mode(True)
            devices.append(torch.device("cuda"))
        for dev in devices:
            h = torch.randn(2, 64, 16, device=dev, dtype=torch.bfloat16, requires_grad=True)
            head = nn.Linear(16, 64, bias=False, device=dev, dtype=torch.float32)
            y = torch.randint(0, 64, (2, 64), device=dev, dtype=torch.long)
            loss = chunked_cross_entropy_from_hidden(h, head, y, chunk_size=16, force_chunked=True)
            loss.backward()
            self.assertIsNotNone(h.grad)
            self.assertEqual(h.grad.dtype, torch.bfloat16)
            self.assertEqual(head.weight.grad.dtype, torch.float32)

    def test_moe_expert_bias_flushed_by_centroid_steer_waking_tied_experts(self) -> None:
        torch.manual_seed(11)
        model = _tiny_junkie(num_experts=8)
        moe = model.loop_core[0].ffn
        # Force all 8 router rows identical to reproduce post-surgery top-k tie collapse onto experts 0 & 1
        with torch.no_grad():
            row0 = moe.router.weight[0:1].clone()
            moe.router.weight.copy_(row0.expand_as(moe.router.weight))
            if moe.router.bias is not None:
                moe.router.bias.zero_()
            moe.expert_bias.zero_()

        opt = CentroidSteerOptimizer(model, lr=1e-3, rank=4, use_muon=False, use_8bit_base=False)
        x = torch.randint(0, 256, (2, 16), dtype=torch.long)
        y = torch.randint(0, 256, (2, 16), dtype=torch.long)
        cum_counts = torch.zeros(8, dtype=torch.float32)
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            out = model(x, targets=y, num_loops=1, return_dict=True, update_stats=True, skip_halt_metrics=True)
            if moe.last_counts is not None:
                cum_counts += moe.last_counts.detach().cpu().float()
            out.lm_loss.backward()
            opt.step()

        # expert_bias must now be actively updated AND wake all 8 tied experts (0 dead experts!)
        self.assertGreater(float(moe.expert_bias.abs().max().item()), 0.0)
        self.assertTrue(bool((cum_counts > 0).all().item()), f"Expected all 8 experts woken, got {cum_counts.tolist()}")

    def test_compile_self_study_cartridge_freezes_base_and_lowers_loss(self) -> None:
        torch.manual_seed(19)
        model = _tiny_junkie(num_experts=4)
        tok = _ByteTok()
        snap_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        docs = [
            "# Architecture Notes\ndef compute_magic_offset(x):\n    return x * 17 + 42\nStation Helios-9 runs niobium.",
            "def validate_cartridge_header(hdr):\n    return hdr.startswith('LUCID_V5')\n",
        ]
        cart, stats = compile_self_study_cartridge(
            model,
            tok,
            docs,
            steps=8,
            lr=8.0e-2,
            batch_size=2,
            seq_len=64,
            num_loops=1,
            compress_rank=4,
            device="cpu",
            seed=19,
        )
        # 100% of base weights must be bitwise unchanged
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, snap_before[k]), f"Base weight mutated: {k}")

        self.assertLess(stats["compiled_cartridge_loss"], stats["no_cartridge_loss"])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "repo.cartridge"
            cart.save(p)
            reloaded = DeltaNetMemoryCartridge.load(p)
            self.assertEqual(reloaded.preset, "self_study")
            st = reloaded.get_state("loop_core", 0, batch_size=2, device=torch.device("cpu"), dtype=torch.float32)
            self.assertIsNotNone(st)
            self.assertEqual(tuple(st.shape), (2, 4, 8, 8))

    def test_kcx_compiles_then_seeds_local_inference(self):
        import dataclasses
        import io
        import json
        from contextlib import redirect_stdout

        from tokenizers import Tokenizer, models

        from lucid_machines.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = _tiny_junkie(4)
            ckpt = root / "tiny.pt"
            torch.save({"model_config": dataclasses.asdict(model.config),
                        "model_state_dict": model.state_dict()}, ckpt)
            tok = root / "tok.json"
            vocab = {"[PAD]": 0, "[SEP]": 1, "[UNK]": 2, **{chr(i): i for i in range(3, 256)}}
            Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="[UNK]")).save(str(tok))
            source = root / "notes.md"
            source.write_text("Station Helios-9 runs niobium. The offset is 42.", encoding="utf-8")
            cart = root / "notes.cartridge"

            def run(*args):
                argv = ["kcx", *args, "--checkpoint", str(ckpt), "--tokenizer", str(tok),
                        "--device", "cpu", "--json"]
                with mock.patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as buf:
                    main()
                return json.loads(buf.getvalue())

            result = run("learn", str(source), "--out", str(cart), "--steps", "2", "--compress-rank", "4")
            self.assertGreater(result["cartridge_bytes"], 0)
            with mock.patch.object(DeltaNetMemoryCartridge, "get_state", autospec=True,
                                   side_effect=DeltaNetMemoryCartridge.get_state) as reader:
                result = run("infer", "Station", "--cartridge", str(cart), "--max-tokens", "2")
                self.assertTrue(reader.called)
                self.assertIn("text", result)

    def test_tinygsm_and_structured_python_tir_generation(self) -> None:
        rows = generate_cognitive_copy_examples(80, seed=77, num_workers=1)
        self.assertEqual(len(rows), 80)
        py_rows = [r for r in rows if r["source"] == "lucid_python_copy_tir"]
        self.assertGreater(len(py_rows), 5)
        self.assertTrue(any("<python>" in r["messages"][1]["content"] and "\\boxed{" in r["messages"][1]["content"] for r in py_rows))

    def test_batched_mc_choice_scoring_matches_batch1_exactly(self) -> None:
        torch.manual_seed(31)
        model = _tiny_junkie(num_experts=4).eval()
        tok = _ByteTok()
        fake_items = [
            {"context": "Capital of Norway:", "choices": ["Oslo", "Zurich", "Kyoto"], "label": 0},
            {"context": "2 + 2 equals:", "choices": ["3", "4", "99"], "label": 1},
            {"context": "Primary metal in spec:", "choices": ["niobium", "wood"], "label": 0},
        ]
        with mock.patch.object(eval_downstream, "_load_task_examples", return_value=fake_items):
            r1 = eval_downstream.evaluate_model_on_tasks(
                model, tok, ["piqa"], modes=["loops_2"], max_samples=3, eval_batch_size=1, device=torch.device("cpu")
            )
            r4 = eval_downstream.evaluate_model_on_tasks(
                model, tok, ["piqa"], modes=["loops_2"], max_samples=3, eval_batch_size=4, device=torch.device("cpu")
            )
        t1 = r1["modes"]["loops_2"]["by_task"]["piqa"]
        t4 = r4["modes"]["loops_2"]["by_task"]["piqa"]
        self.assertEqual(t1["acc"], t4["acc"])
        self.assertEqual(t1["acc_norm"], t4["acc_norm"])


if __name__ == "__main__":
    unittest.main()

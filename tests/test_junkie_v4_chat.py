"""Unit tests for Junkie v4 multi-turn chat template, human chat builder, and JunkieChatSession (CPU-safe)."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import torch

from lucid_machines.chat import JunkieChatSession
from lucid_machines.data.chat_format import (
    ASSISTANT_TAG,
    END_TAG,
    SYSTEM_TAG,
    USER_TAG,
    build_assistant_only_loss_example,
    format_conversation,
    strip_stop_sequences,
)
from lucid_machines.optim.centroid import CentroidSteerOptimizer
from scripts.build_human_chat_sft import generate_programmatic_chat_dialogues
from scripts.train_junkie_v4_chat_sft import (
    _BalancedChatSampler,
    _filter_reasoning_for_chat,
    _load_chat_conversations_with_sources,
    _make_resume_checkpoint,
    _restore_resume_state,
    _save_resume_checkpoint,
    _validate_resume_run_config,
    _warm_start_metadata,
)


class _ByteTokenizer:
    eos_token_id = 3

    def encode(self, text: str) -> list[int]:
        return [b if b != 3 else 32 for b in text.encode("utf-8", errors="replace")]

    def decode(self, ids: list[int]) -> str:
        clean = bytes([int(i) % 256 for i in ids if 0 <= int(i) < 256 and int(i) != 3])
        return clean.decode("utf-8", errors="replace")


class _ScriptedChatModel(torch.nn.Module):
    """Minimal deterministic causal model yielding pre-scripted multi-turn replies for testing."""

    max_seq_len = 512

    def __init__(self, tok: _ByteTokenizer, scripts: list[str]) -> None:
        super().__init__()
        self.tok = tok
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.scripts = [tok.encode(s) for s in scripts]
        self.turn_idx = 0
        self.pos = 0
        self.seen_prompts: list[str] = []

    def forward(self, input_ids: torch.Tensor, **kwargs):
        txt_in = self.tok.decode(input_ids[0].tolist())
        if txt_in.endswith(f"{ASSISTANT_TAG}\n"):
            self.seen_prompts.append(txt_in)
            self.turn_idx = len(self.seen_prompts) - 1
            self.pos = 0
        B, T = input_ids.shape
        logits = torch.full((B, T, 256), -12.0, dtype=torch.float32)
        cur_script = self.scripts[min(self.turn_idx, len(self.scripts) - 1)]
        if self.pos < len(cur_script):
            nxt = cur_script[self.pos]
            self.pos += 1
        else:
            nxt = 3
        logits[:, -1, nxt] = 12.0
        return logits, {"mean_surprise": 0.25}


class TestJunkieV4Chat(unittest.TestCase):
    def test_resume_allows_only_fixed_or_extended_total_steps(self) -> None:
        saved = {"steps": 600, "lr": 6.0e-5, "batch_size": 2}
        _validate_resume_run_config(saved, dict(saved))
        _validate_resume_run_config(saved, {**saved, "steps": 650})
        with self.assertRaisesRegex(ValueError, "cannot reduce saved total"):
            _validate_resume_run_config(saved, {**saved, "steps": 599})
        with self.assertRaisesRegex(ValueError, "lr"):
            _validate_resume_run_config(saved, {**saved, "steps": 650, "lr": 1.0e-4})

    def test_model_only_best_checkpoint_warm_starts_fresh_optimizer_at_next_step(self) -> None:
        best_path = Path("junkie_v4_chat_best.pt")
        checkpoint = {
            "model_state_dict": {},
            "stage": "junkie_v4_chat_sft",
            "step": 150,
            "val_loss": 0.42,
        }
        start_step, best_val, best_step, best_checkpoint_path = _warm_start_metadata(
            checkpoint,
            total_steps=600,
            best_checkpoint_path=best_path,
        )
        self.assertEqual((start_step, best_val, best_step, best_checkpoint_path), (151, 0.42, 150, best_path))
        checkpoint["optimizer_state_dict"] = {}
        with self.assertRaisesRegex(ValueError, "--resume_from"):
            _warm_start_metadata(
                checkpoint,
                total_steps=600,
                best_checkpoint_path=best_path,
            )

    def test_model_only_checkpoint_is_not_resumable(self) -> None:
        with self.assertRaisesRegex(ValueError, "model-only checkpoint"):
            _restore_resume_state(
                {"stage": "junkie_v4_chat_sft", "model_state_dict": {}, "step": 150, "val_loss": 0.4},
                torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1),
                expected_run_config={},
                expected_model_config={},
                device=torch.device("cpu"),
            )

    def test_latest_checkpoint_resume_is_deterministic_on_cpu(self) -> None:
        def run_steps(model: torch.nn.Module, optimizer: torch.optim.Optimizer, first: int, last: int) -> None:
            for _ in range(first, last + 1):
                optimizer.zero_grad()
                inputs = torch.randn(4, 3) + random.random()
                targets = torch.randint(0, 2, (4,))
                loss = torch.nn.functional.cross_entropy(model(inputs), targets)
                loss.backward()
                optimizer.step()

        def setup() -> tuple[torch.nn.Module, torch.optim.Optimizer]:
            model = torch.nn.Linear(3, 2)
            optimizer = CentroidSteerOptimizer(
                list(model.parameters()),
                lr=0.01,
                weight_decay=0.01,
                use_muon=True,
                use_triangular_core=True,
                surprise_orth_blend=True,
                use_8bit_base=False,
            )
            self.assertIsNotNone(optimizer.muon_optimizer)
            self.assertIsNotNone(optimizer.base_optimizer)
            return model, optimizer

        random.seed(13)
        torch.manual_seed(13)
        expected_model, expected_optimizer = setup()
        run_steps(expected_model, expected_optimizer, 1, 4)
        expected_model_state = {key: value.clone() for key, value in expected_model.state_dict().items()}
        expected_optimizer_state = expected_optimizer.state_dict()
        expected_next_python = random.random()
        expected_next_torch = torch.rand(3)

        with tempfile.TemporaryDirectory() as temp_dir:
            random.seed(13)
            torch.manual_seed(13)
            interrupted_model, interrupted_optimizer = setup()
            run_steps(interrupted_model, interrupted_optimizer, 1, 2)
            checkpoint_path = Path(temp_dir) / "latest.pt"
            payload = _make_resume_checkpoint(
                interrupted_model,
                interrupted_optimizer,
                model_config={},
                completed_step=2,
                best_val=0.5,
                best_step=1,
                best_checkpoint_path=Path(temp_dir) / "best.pt",
                history=[{"step": 1.0, "loss": 0.5, "val_loss": 0.5}],
                run_config={"seed": 13},
                device=torch.device("cpu"),
            )
            _save_resume_checkpoint(payload, checkpoint_path)

            resumed_model, resumed_optimizer = setup()
            resumed = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            resumed_model.load_state_dict(resumed["model_state_dict"], strict=True)
            completed_step, best_val, best_step, history, _ = _restore_resume_state(
                resumed,
                resumed_optimizer,
                expected_run_config={"seed": 13},
                expected_model_config={},
                device=torch.device("cpu"),
            )
            self.assertEqual((completed_step, best_val, best_step), (2, 0.5, 1))
            self.assertEqual(len(history), 1)
            run_steps(resumed_model, resumed_optimizer, completed_step + 1, 4)
            actual_next_python = random.random()
            actual_next_torch = torch.rand(3)

        for key, value in expected_model_state.items():
            self.assertTrue(torch.equal(value, resumed_model.state_dict()[key]), key)
        self.assertEqual(expected_optimizer.step_count, resumed_optimizer.step_count)

        def assert_nested_equal(expected, actual, path: str = "optimizer_state") -> None:
            if torch.is_tensor(expected):
                self.assertTrue(torch.equal(expected, actual), path)
            elif isinstance(expected, dict):
                self.assertEqual(expected.keys(), actual.keys(), path)
                for key in expected:
                    assert_nested_equal(expected[key], actual[key], f"{path}.{key}")
            elif isinstance(expected, (list, tuple)):
                self.assertEqual(len(expected), len(actual), path)
                for index, (exp_item, actual_item) in enumerate(zip(expected, actual)):
                    assert_nested_equal(exp_item, actual_item, f"{path}[{index}]")
            else:
                self.assertEqual(expected, actual, path)

        assert_nested_equal(expected_optimizer_state, resumed_optimizer.state_dict())
        self.assertEqual(expected_next_python, actual_next_python)
        self.assertTrue(torch.equal(expected_next_torch, actual_next_torch))

    def test_format_and_assistant_only_loss_masking(self) -> None:
        tok = _ByteTokenizer()
        msgs = [
            {"role": "user", "content": "Hello Junkie"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "Compute 2+2"},
            {"role": "assistant", "content": "4"},
        ]
        rendered = format_conversation(msgs, add_generation_prompt=True)
        self.assertIn(SYSTEM_TAG, rendered)
        self.assertIn(USER_TAG, rendered)
        self.assertIn(ASSISTANT_TAG, rendered)
        self.assertTrue(rendered.endswith(f"{ASSISTANT_TAG}\n"))

        inp, tgt = build_assistant_only_loss_example(tok, msgs, max_seq_len=512)
        self.assertEqual(len(inp), len(tgt))
        self.assertGreater(len(inp), 0)
        # User/system tokens masked with -100 while assistant responses + <|end|> are active
        unmasked_bytes = bytes([t for t in tgt if t != -100]).decode("utf-8")
        self.assertIn("Hi there!", unmasked_bytes)
        self.assertIn("4", unmasked_bytes)
        self.assertNotIn("Hello Junkie", unmasked_bytes)
        self.assertNotIn("Compute 2+2", unmasked_bytes)

        # Truncation keeps the trailing assistant turn targets intact
        short_in, short_tgt = build_assistant_only_loss_example(tok, msgs, max_seq_len=36)
        self.assertEqual(len(short_in), 36)
        self.assertTrue(any(t != -100 for t in short_tgt))

    def test_strip_stop_sequences_and_programmatic_dialogues(self) -> None:
        raw = f"Sure, here is the answer.{END_TAG}\n{USER_TAG}\nhallucinated turn"
        self.assertEqual(strip_stop_sequences(raw), "Sure, here is the answer.")

        rows = generate_programmatic_chat_dialogues(25, seed=7)
        self.assertEqual(len(rows), 25)
        for r in rows:
            self.assertEqual(r["source"], "lucid_programmatic_chat")
            self.assertGreaterEqual(len(r["messages"]), 2)
            self.assertEqual(r["messages"][0]["role"], "user")
            self.assertEqual(r["messages"][-1]["role"], "assistant")

    def test_chat_excludes_undecodable_extension_ids(self):
        from unittest.mock import patch
        tok = _ByteTokenizer()
        tok.get_vocab_size = lambda: 256
        session = JunkieChatSession(_ScriptedChatModel(tok, ["A"]), tok, device=torch.device("cpu"))
        logits = torch.zeros(257)
        logits[256], logits[65] = 100, 50
        with patch.object(session, "_forward_next_logits", return_value=(logits, 0., None)):
            self.assertEqual(session.reply("test", max_new_tokens=1, temperature=0.)["reply"], "A")

    def test_chat_session_multiturn_stop_and_tir(self) -> None:
        tok = _ByteTokenizer()
        model = _ScriptedChatModel(
            tok,
            [
                f"Hello Maya, I noted DeltaCore!{END_TAG}",
                f"It costs <calc>7 * 12</calc> total.{END_TAG}",
            ],
        )
        session = JunkieChatSession(model, tok, device=torch.device("cpu"), use_tir=True, num_loops=2)

        r1 = session.reply("Hi, remember DeltaCore.", max_new_tokens=96, temperature=0.0)
        self.assertEqual(r1["reply"], "Hello Maya, I noted DeltaCore!")
        self.assertEqual(r1["turns"], 1)

        r2 = session.reply("What is 7 * 12?", max_new_tokens=96, temperature=0.0)
        self.assertIn("<result>84</result>", r2["reply"])
        self.assertEqual(len(r2["tool_calls"]), 1)
        self.assertEqual(r2["tool_calls"][0]["result"], "84")
        self.assertEqual(r2["turns"], 2)
        # Second turn prompt retains first turn's multi-turn history
        self.assertIn("DeltaCore", model.seen_prompts[1])

    def test_balanced_chat_sampler_and_reasoning_filter(self) -> None:
        import json

        rows = [
            {"source": "OpenAssistant/oasst1", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello there"}]},
            {"source": "OpenAssistant/oasst2", "messages": [{"role": "user", "content": "help"}, {"role": "assistant", "content": "sure thing"}]},
            {"source": "databricks/databricks-dolly-15k", "messages": [{"role": "user", "content": "explain"}, {"role": "assistant", "content": "details"}]},
            {"source": "lucid_programmatic_chat", "messages": [{"role": "user", "content": "calc"}, {"role": "assistant", "content": "42"}]},
            {"source": "rajpurkar/squad_v2", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "fact"}]},
            {"source": "rajpurkar/squad_v2", "messages": [{"role": "user", "content": "q2"}, {"role": "assistant", "content": "I cannot answer that based on the provided context."}]},
            {"source": "mandarjoshi/trivia_qa", "messages": [{"role": "user", "content": "t"}, {"role": "assistant", "content": "ans"}]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "chat.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            tagged = _load_chat_conversations_with_sources(p)

        srcs = [s for s, _ in tagged]
        self.assertIn("rajpurkar/squad_v2_unanswerable", srcs)
        self.assertIn("rajpurkar/squad_v2", srcs)

        sampler = _BalancedChatSampler(tagged)
        summary = sampler.summary()
        unans_prob = summary["rajpurkar/squad_v2_unanswerable"]["prob"]
        conv_prob = (
            summary["OpenAssistant/oasst1"]["prob"]
            + summary["OpenAssistant/oasst2"]["prob"]
            + summary["databricks/databricks-dolly-15k"]["prob"]
            + summary["lucid_programmatic_chat"]["prob"]
        )
        self.assertLessEqual(unans_prob, 0.03)
        self.assertGreaterEqual(conv_prob, 0.80)

        filtered = _filter_reasoning_for_chat(
            [
                [{"role": "user", "content": "Is the sky blue?"}, {"role": "assistant", "content": "Yes"}],
                [{"role": "user", "content": "Is 2 > 5?"}, {"role": "assistant", "content": "No"}],
                [{"role": "user", "content": "Add 12 + 30"}, {"role": "assistant", "content": "12 + 30 = 42. #### 42"}],
            ]
        )
        self.assertEqual(len(filtered), 1)
        self.assertIn("#### 42", filtered[0][1]["content"])


if __name__ == "__main__":
    unittest.main()

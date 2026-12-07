"""Unit tests for Junkie v4 multi-turn chat template, human chat builder, and JunkieChatSession (CPU-safe)."""

from __future__ import annotations

import unittest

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
from scripts.build_human_chat_sft import generate_programmatic_chat_dialogues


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


if __name__ == "__main__":
    unittest.main()

"""Regression tests for the shared CLI and Studio autoregressive decoder."""

from __future__ import annotations

import unittest

import torch

from lucid_machines.inference import generate_response
from lucid_machines.model.attention import HybridAttention
from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer


class _Tokenizer:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def encode(self, text: str):
        self.prompts.append(text)
        return type("Encoding", (), {"ids": [1, 2]})()

    @staticmethod
    def get_vocab_size() -> int:
        return 8

    @staticmethod
    def decode(ids, skip_special_tokens=True) -> str:
        return " ".join(str(token) for token in ids)


class _Model:
    def __init__(self) -> None:
        self.last_depth_choice = None
        self.force_depths: list[int | None] = []
        self.calls = 0

    @staticmethod
    def init_cache(batch_size: int):
        return {"step": 0}

    def __call__(self, ids, *, cache=None, force_depth=None):
        self.force_depths.append(force_depth)
        self.last_depth_choice = torch.tensor([1])
        logits = torch.full((1, ids.shape[1], 8), -20.0)
        # Emit one normal token, then EOS.
        logits[0, -1, 3 if self.calls == 0 else 7] = 20.0
        self.calls += 1
        if cache is not None:
            return logits, cache
        return logits, None


class TestSharedGeneration(unittest.TestCase):
    def test_resume_with_tokenizer_larger_than_output_head(self):
        tokenizer = _Tokenizer()
        tokenizer.get_vocab_size = lambda: 12
        model = _Model()
        model.vocab_size = 8
        response = generate_response(
            model, tokenizer, "follow up", device="cpu", pad_token_id=0, eos_token_id=7,
            temperature=0, max_new_tokens=3, repetition_penalty=1.2,
            conversation_history=[{"role": "user", "content": "first"}, {"role": "assistant", "content": "reply"}],
        )
        self.assertEqual(response, "3")
        self.assertEqual(tokenizer.prompts, ["User: first\nAssistant: reply\nUser: follow up\nAssistant:"])

    def test_locks_adaptive_route_after_prefill(self) -> None:
        model = _Model()
        tokenizer = _Tokenizer()
        result = generate_response(
            model,
            tokenizer,
            "hello",
            device="cpu",
            pad_token_id=0,
            eos_token_id=7,
            temperature=0,
            max_new_tokens=4,
            return_info=True,
        )
        self.assertEqual(result["text"], "3")
        self.assertEqual(result["route"], "LIMBIC")
        self.assertEqual(model.force_depths, [None, 1])
        self.assertGreaterEqual(result["ttft_ms"], 0)
        self.assertEqual(result["decode_tokens_per_sec"], 0.0)

    def test_emits_decoded_snapshots_as_tokens_are_generated(self) -> None:
        model = _Model()
        tokenizer = _Tokenizer()
        snapshots: list[str] = []
        result = generate_response(
            model,
            tokenizer,
            "hello",
            device="cpu",
            pad_token_id=0,
            eos_token_id=7,
            temperature=0,
            max_new_tokens=4,
            on_text=snapshots.append,
            return_info=True,
        )

        self.assertEqual(snapshots, ["3"])
        self.assertEqual(result["text"], snapshots[-1])
        self.assertGreaterEqual(result["ttft_ms"], 0)

    def test_does_not_reformat_api_conversation_prompt(self) -> None:
        model = _Model()
        tokenizer = _Tokenizer()
        generate_response(
            model,
            tokenizer,
            "System: concise\nUser: hello\nAssistant:",
            device="cpu",
            pad_token_id=0,
            eos_token_id=7,
            temperature=0,
            max_new_tokens=1,
            prompt_is_formatted=True,
        )
        self.assertEqual(tokenizer.prompts, ["System: concise\nUser: hello\nAssistant:"])


class TestHybridAttentionAndJunkieKVCache(unittest.TestCase):
    def test_hybrid_attention_blended_chunked_causal_parity(self) -> None:
        torch.manual_seed(13)
        attn = HybridAttention(dim=32, heads=4, use_sdpa=True, sdpa_blend_alpha=0.5).eval()
        x = torch.randn(1, 10, 32)
        with torch.no_grad():
            full_out, _ = attn(x, cache=None)
            _, cache = attn(x[:, :6], cache={})
            self.assertIsInstance(cache, dict)
            self.assertIsNotNone(cache.get("gla"))
            self.assertIsNotNone(cache.get("sdpa"))

            chunk_out, _ = attn(x[:, 6:], cache=cache)
            self.assertTrue(torch.allclose(chunk_out, full_out[:, 6:], atol=1e-4))

            # Causal mask over multi-token continuation after prefix: token 9 must not leak into token 7
            x_pert = x.clone()
            x_pert[:, 9, :] += 5.0
            _, cache_b = attn(x_pert[:, :6], cache={})
            chunk_pert, _ = attn(x_pert[:, 6:], cache=cache_b)
            self.assertTrue(torch.allclose(chunk_out[:, :2], chunk_pert[:, :2], atol=1e-6))

    def test_junkie_v2_cached_generate_response_matches_uncached_greedy(self) -> None:
        torch.manual_seed(17)
        cfg = JunkieV2Config(
            vocab_size=64,
            hidden_dim=32,
            num_heads=4,
            head_dim=8,
            num_prelude_layers=1,
            num_loop_layers=1,
            num_coda_layers=1,
            num_experts=4,
            num_plastic_experts=1,
            top_k_experts=2,
            default_loops=2,
            max_loops=2,
            use_swiglu=True,
            coda_use_sdpa=True,
            coda_sdpa_alpha=0.5,
        )
        model = JunkieV2Transformer(cfg).eval()
        model._is_junkie_v2 = True

        class _VocabTok:
            @staticmethod
            def encode(text: str):
                return type("Encoding", (), {"ids": [1, 2, 3]})()

            @staticmethod
            def get_vocab_size() -> int:
                return 64

            @staticmethod
            def decode(ids, skip_special_tokens=True) -> str:
                return " ".join(str(t) for t in ids)

        tok = _VocabTok()
        res = generate_response(
            model,
            tok,
            "User: hi\nAssistant:",
            device="cpu",
            pad_token_id=0,
            eos_token_id=63,
            force_depth=0,
            temperature=0.0,
            repetition_penalty=1.0,
            max_new_tokens=5,
            prompt_is_formatted=True,
            return_info=True,
        )
        self.assertIsNotNone(res["cache"])
        self.assertGreaterEqual(res["tokens_count"], 2)
        self.assertIsNotNone(res["decode_tokens_per_sec"])

        cur_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
        expected_ids: list[int] = []
        with torch.no_grad():
            for _ in range(5):
                logits = model(cur_ids, num_loops=2, use_cache=False, return_dict=True).logits
                nxt = int(torch.argmax(logits[0, -1].float()).item())
                if nxt == 63:
                    break
                expected_ids.append(nxt)
                cur_ids = torch.cat([cur_ids, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
        self.assertEqual(res["text"], tok.decode(expected_ids))

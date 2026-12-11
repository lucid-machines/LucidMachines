import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch.nn as nn

from lucid_machines.model.moe import MoE_FFN
from scripts.heal_and_grpo_junkie_v2_1 import _configure_trainable_params
from scripts.train_junkie_v4_chat_sft import _load_chat_conversations, _load_reasoning_as_chat


def _model_with_plastic_experts() -> SimpleNamespace:
    ffn = MoE_FFN(dim=8, num_experts=4, top_k=2, shared_expert=False, num_plastic_experts=3)
    return SimpleNamespace(
        loop_core=[SimpleNamespace(ffn=ffn)],
        token_embed=nn.Embedding(16, 8),
        final_head=nn.Linear(8, 16, bias=False),
    )


def test_configure_trainable_params_caps_plastic_experts_and_freezes_embeddings():
    model = _model_with_plastic_experts()

    _configure_trainable_params(model, max_plastic_experts=1, freeze_embeddings=True)

    ffn = model.loop_core[0].ffn
    assert all(not p.requires_grad for p in ffn.experts[1].parameters())
    assert all(not p.requires_grad for p in ffn.experts[2].parameters())
    assert all(p.requires_grad for p in ffn.experts[3].parameters())
    assert all(not p.requires_grad for p in model.token_embed.parameters())
    assert all(not p.requires_grad for p in model.final_head.parameters())


def test_configure_trainable_params_negative_cap_keeps_all_plastic_experts():
    model = _model_with_plastic_experts()

    _configure_trainable_params(model, max_plastic_experts=-1, freeze_embeddings=False)

    ffn = model.loop_core[0].ffn
    assert all(p.requires_grad for p in ffn.experts[1].parameters())
    assert all(p.requires_grad for p in ffn.experts[2].parameters())
    assert all(p.requires_grad for p in ffn.experts[3].parameters())
    assert all(p.requires_grad for p in model.token_embed.parameters())
    assert all(p.requires_grad for p in model.final_head.parameters())


def test_jsonl_readers_preserve_unicode_line_separators():
    with tempfile.TemporaryDirectory() as tmp:
        chat_path = Path(tmp) / "chat.jsonl"
        chat_path.write_text(
            json.dumps(
                {"messages": [{"role": "user", "content": "first\u2028second"}, {"role": "assistant", "content": "ok"}]},
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        chats = _load_chat_conversations(chat_path)
        assert len(chats) == 1
        assert chats[0][0]["content"] == "first\u2028second"

        reasoning_path = Path(tmp) / "reasoning.jsonl"
        reasoning_path.write_text(
            json.dumps({"prompt": "first\u2028second", "target": "answer"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        reasoning = _load_reasoning_as_chat(reasoning_path)
        assert len(reasoning) == 1
        assert reasoning[0][0]["content"] == "first\u2028second"

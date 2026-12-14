"""Stateful multi-turn chat engine with CALM depth, Memory-CPU routing, and TIR support."""

from __future__ import annotations

import contextlib
from typing import Any, Optional

import torch
import torch.nn.functional as F

from lucid_machines.data.chat_format import (
    DEFAULT_SYSTEM_PROMPT,
    STOP_SEQUENCES,
    format_conversation,
    strip_stop_sequences,
)
from lucid_machines.model.semantic_memory import retrieve_rag_context
from lucid_machines.trainer.tool_reasoning import execute_closed_tool_tags


class JunkieChatSession:
    """Multi-turn conversational runner supporting Memory-CPU, CALM gating, and <calc>/<python> TIR."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        device: torch.device,
        system_prompt: Optional[str] = DEFAULT_SYSTEM_PROMPT,
        memory: Optional[Any] = None,
        cartridge: Optional[Any] = None,
        cartridge_bank: Optional[Any] = None,
        memory_alpha: float = 0.12,
        enable_calm_logit_fusion: Optional[bool] = None,
        calm_fusion_max_lambda: float = 0.35,
        use_tir: bool = True,
        num_loops: int = 4,
        adaptive_calm: bool = True,
        exit_policy: str = "hybrid",
        max_turns: int = 12,
        max_tool_calls: int = 4,
        sandbox_timeout: int = 3,
        use_nvme_rag: bool = True,
        rag_top_k: int = 2,
        rag_min_sim: float = 0.34,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.system_prompt = system_prompt
        self.memory = memory
        self.cartridge = cartridge
        self.cartridge_bank = cartridge_bank
        self.memory_alpha = float(memory_alpha)
        self.enable_calm_logit_fusion = (memory is not None) if enable_calm_logit_fusion is None else bool(enable_calm_logit_fusion)
        self.calm_fusion_max_lambda = float(calm_fusion_max_lambda)
        self.use_tir = bool(use_tir)
        self.num_loops = max(1, int(num_loops))
        self.adaptive_calm = bool(adaptive_calm)
        self.exit_policy = str(exit_policy)
        self.max_turns = max(1, int(max_turns))
        self.max_tool_calls = max(0, int(max_tool_calls))
        self.sandbox_timeout = max(1, int(sandbox_timeout))
        self.use_nvme_rag = bool(use_nvme_rag)
        self.rag_top_k = max(1, int(rag_top_k))
        self.rag_min_sim = float(rag_min_sim)
        self.history: list[dict[str, str]] = []

    def reset(self) -> None:
        """Clear accumulated conversation turns."""
        self.history.clear()

    def _encode(self, text: str) -> list[int]:
        enc = self.tokenizer.encode(text)
        return [int(x) for x in (enc.ids if hasattr(enc, "ids") else enc)]

    def _decode(self, ids: list[int]) -> str:
        return str(self.tokenizer.decode(ids))

    def _forward_next_logits(
        self,
        inp: torch.Tensor,
        *,
        past_key_values: Optional[Any] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, float, Optional[Any]]:
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with amp_ctx:
            try:
                out = self.model(
                    inp,
                    num_loops=self.num_loops,
                    adaptive_halt=self.adaptive_calm,
                    exit_policy=self.exit_policy,
                    return_dict=True,
                    memory=self.memory,
                    memory_cartridge=self.cartridge,
                    cartridge_bank=self.cartridge_bank,
                    memory_alpha=self.memory_alpha,
                    enable_calm_logit_fusion=self.enable_calm_logit_fusion,
                    calm_fusion_max_lambda=self.calm_fusion_max_lambda,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                )
            except TypeError:
                out = self.model(inp)

        if isinstance(out, tuple):
            logits = out[0]
            state = out[1] if len(out) > 1 and isinstance(out[1], dict) else {}
            next_kv = state.get("past_key_values")
        else:
            logits = getattr(out, "logits", out)
            state = out if isinstance(out, dict) else {}
            next_kv = getattr(out, "past_key_values", None)

        surp = 0.0
        if isinstance(state, dict) and state.get("mean_surprise") is not None:
            surp = float(state["mean_surprise"])
        elif hasattr(out, "mean_surprise") and out.mean_surprise is not None:
            surp = float(out.mean_surprise)
        return logits[0, -1].detach().float(), surp, next_kv

    @staticmethod
    def _sample_with_penalty(
        logits: torch.Tensor,
        recent_ids: list[int],
        *,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
    ) -> int:
        scores = logits.clone()
        rep = float(repetition_penalty)
        if rep > 1.0 and recent_ids:
            uniq = torch.tensor(sorted(set(recent_ids[-64:])), dtype=torch.long, device=scores.device)
            uniq = uniq[(uniq >= 0) & (uniq < scores.size(0))]
            if uniq.numel() > 0:
                vals = scores[uniq]
                scores[uniq] = torch.where(vals > 0.0, vals / rep, vals * rep)

        if temperature <= 1e-5:
            return int(torch.argmax(scores).item())

        probs = F.softmax(scores / max(1e-4, float(temperature)), dim=-1)
        if 0.0 < float(top_p) < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_p, dim=-1)
            drop = cdf - sorted_p > float(top_p)
            sorted_p = torch.where(drop, torch.zeros_like(sorted_p), sorted_p)
            p_sum = sorted_p.sum().clamp_min(1e-8)
            pick = int(torch.multinomial(sorted_p / p_sum, num_samples=1).item())
            return int(sorted_idx[pick].item())
        return int(torch.multinomial(probs, num_samples=1).item())

    @torch.no_grad()
    def reply(
        self,
        user_message: str,
        *,
        max_new_tokens: int = 192,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
    ) -> dict[str, Any]:
        """Generate an assistant turn given multi-turn history and record the exchange."""
        user_txt = str(user_message).strip()
        if not user_txt:
            return {"reply": "", "raw_text": "", "tool_calls": [], "mean_surprise": 0.0, "turns": len(self.history) // 2}

        was_training = bool(getattr(self.model, "training", False))
        self.model.eval()
        try:
            prompt_user_txt = user_txt
            if self.use_nvme_rag and self.memory is not None:
                rag_blk = retrieve_rag_context(
                    self.model,
                    self.tokenizer,
                    self.memory,
                    user_txt,
                    top_k=self.rag_top_k,
                    min_similarity=self.rag_min_sim,
                )
                if rag_blk:
                    prompt_user_txt = f"{rag_blk}\n\n{user_txt}"
            turn_msgs = [*self.history, {"role": "user", "content": prompt_user_txt}]
            prompt_str = format_conversation(
                turn_msgs,
                system_prompt=self.system_prompt,
                add_generation_prompt=True,
            )
            prompt_ids = self._encode(prompt_str) or [1]
            max_seq = int(getattr(self.model, "max_seq_len", 1024) or 1024)
            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            # Extended checkpoints can include merged tokens absent from this decoder.
            decoder_size = (int(self.tokenizer.get_vocab_size())
                            if hasattr(self.tokenizer, "get_vocab_size") else None)

            full_ids = list(prompt_ids[-max(16, max_seq - 16) :])
            gen_ids: list[int] = []
            handled_spans: set[tuple[int, int, str]] = set()
            tool_calls: list[dict[str, Any]] = []
            surp_sum = 0.0
            steps = 0
            past_kv: Optional[Any] = None
            pending_ids: list[int] = list(full_ids[-max_seq:])

            while len(gen_ids) < int(max_new_tokens):
                if past_kv is not None and len(full_ids) <= max_seq and pending_ids:
                    inp = torch.tensor(pending_ids, dtype=torch.long, device=self.device).unsqueeze(0)
                    next_logits, surp, past_kv = self._forward_next_logits(
                        inp, past_key_values=past_kv, use_cache=True
                    )
                else:
                    past_kv = None
                    win = full_ids[-max_seq:]
                    inp = torch.tensor(win, dtype=torch.long, device=self.device).unsqueeze(0)
                    next_logits, surp, past_kv = self._forward_next_logits(
                        inp, past_key_values=None, use_cache=True
                    )
                tok = self._sample_with_penalty(
                    next_logits[:decoder_size],
                    gen_ids,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                )
                full_ids.append(tok)
                gen_ids.append(tok)
                pending_ids = [tok]
                surp_sum += surp
                steps += 1

                if tok == (3 if eos_id is None else int(eos_id)):
                    break

                gen_text = self._decode(gen_ids)
                if any(m in gen_text for m in STOP_SEQUENCES):
                    break

                if self.use_tir and len(tool_calls) < self.max_tool_calls and ("</calc>" in gen_text or "</python>" in gen_text):
                    call_info, handled_spans = execute_closed_tool_tags(
                        gen_text,
                        sandbox_timeout=self.sandbox_timeout,
                        already_handled_spans=handled_spans,
                    )
                    if call_info is not None:
                        tool_calls.append(call_info)
                        inj = (
                            f"\n<result>{call_info['result']}</result>\n"
                            if call_info["success"]
                            else f"\n<result>ERROR: {call_info['result']}</result>\n"
                        )
                        inj_ids = self._encode(inj)
                        rem = max(0, int(max_new_tokens) - len(gen_ids))
                        slice_ids = inj_ids[:rem]
                        full_ids.extend(slice_ids)
                        gen_ids.extend(slice_ids)
                        pending_ids.extend(slice_ids)

            raw_text = self._decode(gen_ids)
            clean_reply = strip_stop_sequences(raw_text)
            self.history.append({"role": "user", "content": user_txt})
            self.history.append({"role": "assistant", "content": clean_reply})
            if len(self.history) > 2 * self.max_turns:
                self.history = self.history[-2 * self.max_turns :]
            return {
                "reply": clean_reply,
                "raw_text": raw_text,
                "tool_calls": tool_calls,
                "mean_surprise": surp_sum / max(1, steps),
                "turns": len(self.history) // 2,
            }
        finally:
            if was_training:
                self.model.train()

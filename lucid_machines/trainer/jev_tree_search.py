"""Step-level JEV surprise-guided tree search with tool execution and verifier consensus."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from lucid_machines.trainer.tool_reasoning import (
    ToolIntegratedReasoningEngine,
    execute_closed_tool_tags,
    extract_final_answer,
)
from lucid_machines.trainer.verifier_search import (
    safe_verify_math_trace,
    select_verifier_guided_trace,
)

_ESCALATE_MARKERS = ("=", "<calc>", "<python>", "therefore", "####", "\\boxed")


@dataclass
class JEVStepNode:
    """Single beam/tree search state along a step-by-step reasoning trajectory."""

    token_ids: list[int] = field(default_factory=list)
    generated_text: str = ""
    cum_logp: float = 0.0
    num_tokens: int = 0
    cum_surprise: float = 0.0
    surprise_steps: int = 0
    tool_successes: int = 0
    tool_failures: int = 0
    verified_eq_score: float = 0.5
    finished: bool = False
    final_answer: Optional[str] = None
    score: float = 0.0
    handled_spans: set[tuple[int, int, str]] = field(default_factory=set)

    @property
    def mean_logp(self) -> float:
        return self.cum_logp / max(1, self.num_tokens)

    @property
    def mean_surprise(self) -> float:
        return self.cum_surprise / max(1, self.surprise_steps)


class JEVSurpriseTreeSearcher:
    """Step-level beam/tree search combining CALM/JEV compute scaling, TIR, and AST verification."""

    def __init__(
        self,
        engine: ToolIntegratedReasoningEngine,
        *,
        beam_width: int = 4,
        branch_factor: int = 2,
        max_steps: int = 6,
        step_tokens: int = 48,
        temperature: float = 0.6,
        top_p: float = 0.95,
        surprise_escalation_thresh: float = 0.5,
        base_loops: int = 2,
        deep_loops: int = 4,
    ) -> None:
        self.engine = engine
        self.beam_width = max(1, int(beam_width))
        self.branch_factor = max(1, int(branch_factor))
        self.max_steps = max(1, int(max_steps))
        self.step_tokens = max(8, int(step_tokens))
        self.temperature = max(0.0, float(temperature))
        self.top_p = float(top_p)
        self.surprise_escalation_thresh = float(surprise_escalation_thresh)
        self.base_loops = max(1, int(base_loops))
        self.deep_loops = max(self.base_loops, int(deep_loops))

    def _should_escalate(self, node: JEVStepNode) -> bool:
        if node.surprise_steps > 0 and node.mean_surprise > self.surprise_escalation_thresh:
            return True
        tail = node.generated_text[-96:].lower()
        return any(m in tail for m in _ESCALATE_MARKERS)

    @staticmethod
    def _score_node(node: JEVStepNode) -> float:
        has_eq, eq_score = safe_verify_math_trace(node.generated_text)
        node.verified_eq_score = eq_score
        verify_bonus = (1.0 * eq_score) if has_eq else (-0.75 if eq_score == 0.0 else 0.0)
        return (
            node.mean_logp
            - 0.5 * node.mean_surprise
            + verify_bonus
            + 0.6 * float(node.tool_successes)
            - 0.8 * float(node.tool_failures)
        )

    @torch.no_grad()
    def _expand_node_one_step(
        self,
        prompt_ids: list[int],
        node: JEVStepNode,
        *,
        num_loops: int,
        sample_temp: float,
    ) -> JEVStepNode:
        model = self.engine.model
        max_seq = int(getattr(model, "max_seq_len", 1024) or 1024)
        eos_id = getattr(self.engine.tokenizer, "eos_token_id", None)

        gen_ids = list(node.token_ids)
        full_ids = list(prompt_ids) + gen_ids
        handled = set(node.handled_spans)
        cum_lp = float(node.cum_logp)
        n_tok = int(node.num_tokens)
        cum_surp = float(node.cum_surprise)
        s_steps = int(node.surprise_steps)
        t_succ = int(node.tool_successes)
        t_fail = int(node.tool_failures)
        finished = False
        start_gen_len = len(gen_ids)
        past_key_values: Optional[Any] = None
        pending_ids: list[int] = list(full_ids[-max_seq:])

        for _ in range(self.step_tokens):
            if past_key_values is not None and len(full_ids) <= max_seq and pending_ids:
                inp = torch.tensor(pending_ids, dtype=torch.long, device=self.engine.device).unsqueeze(0)
                logits, surp, past_key_values = self.engine._forward_step_cached(
                    inp,
                    num_loops=num_loops,
                    adaptive_calm=False,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            else:
                past_key_values = None
                win = full_ids[-max_seq:]
                inp = torch.tensor(win, dtype=torch.long, device=self.engine.device).unsqueeze(0)
                logits, surp, past_key_values = self.engine._forward_step_cached(
                    inp,
                    num_loops=num_loops,
                    adaptive_calm=False,
                    past_key_values=None,
                    use_cache=True,
                )
            tok, lp = self.engine._sample_token(logits[0, -1], temperature=sample_temp, top_p=self.top_p)

            full_ids.append(tok)
            gen_ids.append(tok)
            pending_ids = [tok]
            cum_lp += lp
            n_tok += 1
            cum_surp += surp
            s_steps += 1

            step_txt = self.engine.decode(gen_ids)
            if tok == 3 or (eos_id is not None and tok == int(eos_id)):
                finished = True
                break

            if "</calc>" in step_txt or "</python>" in step_txt:
                call_info, handled = execute_closed_tool_tags(
                    step_txt,
                    sandbox_timeout=self.engine.sandbox_timeout,
                    already_handled_spans=handled,
                )
                if call_info is not None:
                    if call_info["success"]:
                        t_succ += 1
                        inj_str = f"\n<result>{call_info['result']}</result>\n"
                    else:
                        t_fail += 1
                        inj_str = f"\n<result>ERROR: {call_info['result']}</result>\n"
                    inj_ids = self.engine.encode(inj_str)
                    full_ids.extend(inj_ids)
                    gen_ids.extend(inj_ids)
                    break

            recent_txt = self.engine.decode(gen_ids[start_gen_len:])
            if re.search(r"\\boxed\{[^{}]+\}\s*$", step_txt) or re.search(r"####\s*[-+]?\d+(?:\.\d+)?\s*\n", step_txt):
                finished = True
                break
            if "\n" in recent_txt and len(gen_ids) - start_gen_len >= 4:
                break

        gen_text = self.engine.decode(gen_ids)
        child = JEVStepNode(
            token_ids=gen_ids,
            generated_text=gen_text,
            cum_logp=cum_lp,
            num_tokens=n_tok,
            cum_surprise=cum_surp,
            surprise_steps=s_steps,
            tool_successes=t_succ,
            tool_failures=t_fail,
            finished=finished,
            final_answer=extract_final_answer(gen_text),
            handled_spans=handled,
        )
        child.score = self._score_node(child)
        return child

    @torch.no_grad()
    def search(self, prompt: str) -> dict[str, Any]:
        """Run step-level beam search over reasoning steps and select best verified trace."""
        self.engine.model.eval()
        prompt_ids = self.engine.encode(prompt) or [1]
        active_beam: list[JEVStepNode] = [JEVStepNode()]
        finished_leaves: list[JEVStepNode] = []
        total_expanded = 0
        deep_loop_steps = 0
        base_loop_steps = 0

        for _step in range(self.max_steps):
            if not active_beam:
                break
            candidates: list[JEVStepNode] = []
            for node in active_beam:
                escalate = self._should_escalate(node)
                loops = self.deep_loops if escalate else self.base_loops
                if escalate:
                    deep_loop_steps += 1
                else:
                    base_loop_steps += 1

                for b_idx in range(self.branch_factor):
                    temp = 0.0 if (b_idx == 0 and len(node.token_ids) == 0) else self.temperature
                    child = self._expand_node_one_step(prompt_ids, node, num_loops=loops, sample_temp=temp)
                    total_expanded += 1
                    if child.finished:
                        finished_leaves.append(child)
                    else:
                        candidates.append(child)

            candidates.sort(key=lambda nd: nd.score, reverse=True)
            active_beam = candidates[: self.beam_width]

        pool = finished_leaves if finished_leaves else active_beam
        if not pool:
            return {
                "best_text": "",
                "final_answer": None,
                "leaves": [],
                "total_nodes_expanded": total_expanded,
                "deep_loop_steps": deep_loop_steps,
                "base_loop_steps": base_loop_steps,
            }

        traces = [
            {
                "text": nd.generated_text,
                "mean_logp": nd.mean_logp,
                "mean_surprise": nd.mean_surprise,
                "tool_successes": nd.tool_successes,
                "tool_failures": nd.tool_failures,
                "score": nd.score,
                "final_answer": nd.final_answer,
            }
            for nd in pool
        ]
        best_gen = select_verifier_guided_trace(traces, extractor=extract_final_answer)
        return {
            "best_text": best_gen,
            "final_answer": extract_final_answer(best_gen),
            "leaves": traces,
            "total_nodes_expanded": total_expanded,
            "deep_loop_steps": deep_loop_steps,
            "base_loop_steps": base_loop_steps,
        }

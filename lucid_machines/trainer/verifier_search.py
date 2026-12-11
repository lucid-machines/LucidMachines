"""AST-safe arithmetic trace verifier & JEV surprise-guided trace selector for Junkie v3."""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any, Callable, Optional

from lucid_machines.trainer.tool_reasoning import SafeMathCodeSandbox

_BIN_OPS: dict[type[ast.AST], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.AST], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_EQ_RE = re.compile(r"([0-9][0-9,\.\s\+\-\*/\(\)%]*)\s*=\s*(-?[0-9][0-9,\.]*)")


def _eval_numeric_ast(node: ast.AST, *, depth: int = 0) -> float:
    if depth > 24:
        raise ValueError("Expression exceeds max AST depth")
    if isinstance(node, ast.Expression):
        return _eval_numeric_ast(node.body, depth=depth + 1)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_numeric_ast(node.operand, depth=depth + 1)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_numeric_ast(node.left, depth=depth + 1)
        right = _eval_numeric_ast(node.right, depth=depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > 20:
            raise ValueError("Exponent too large")
        return float(_BIN_OPS[type(node.op)](left, right))
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def _safe_eval_expr(expr: str) -> Optional[float]:
    cleaned = expr.replace(",", "").strip()
    if not cleaned or len(cleaned) > 120:
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval_numeric_ast(tree)
        return val if math.isfinite(val) else None
    except Exception:
        return None


def safe_verify_math_trace(text: str) -> tuple[bool, float]:
    """Verify inline arithmetic equations (`lhs = rhs`) strictly via AST without executing code.

    Returns ``(has_verified_eq, consistency_score)`` where:
      - ``has_verified_eq`` is True if at least one equation parsed cleanly and passed.
      - ``consistency_score`` is fraction of parsed equations that held accurately (in ``[0.0, 1.0]``),
        or ``0.5`` neutral when no explicit equations appear in the trace.
    """
    matches = _EQ_RE.findall(str(text or ""))
    checked = 0
    passed = 0
    for lhs_raw, rhs_raw in matches:
        lhs_s = lhs_raw.strip()
        if not any(op in lhs_s for op in ("+", "-", "*", "/", "%")):
            continue
        lhs_val = _safe_eval_expr(lhs_s)
        try:
            rhs_val = float(rhs_raw.replace(",", "").strip())
        except Exception:
            rhs_val = None
        if lhs_val is None or rhs_val is None:
            continue
        checked += 1
        tol = max(1e-3, 1e-4 * max(1.0, abs(rhs_val)))
        if abs(lhs_val - rhs_val) <= tol:
            passed += 1

    if checked == 0:
        return False, 0.5
    return (passed > 0), float(passed) / float(checked)


def _cluster_answer_key(ans: str, existing_keys: list[str]) -> str:
    for prev_k in existing_keys:
        if ans == prev_k or SafeMathCodeSandbox.symbolic_answers_equal(ans, prev_k):
            return prev_k
    return ans


def select_verifier_guided_trace(
    traces: list[dict[str, Any]],
    extractor: Optional[Callable[[str], Optional[str]]] = None,
) -> str:
    """Rank candidate traces combining JEV surprise, token log-prob, symbolic AST math, and tool feedback."""
    if not traces:
        return ""
    extract_fn = extractor
    votes: dict[str, float] = {}
    best_by_ans: dict[str, tuple[float, str]] = {}

    for tr in traces:
        txt = str(tr.get("text", ""))
        has_eq, eq_score = safe_verify_math_trace(txt)
        verify_term = (1.0 * eq_score) if has_eq else (-0.75 if eq_score == 0.0 else 0.0)
        t_succ = int(tr.get("tool_successes", 0) or 0)
        t_fail = int(tr.get("tool_failures", 0) or 0)
        t_tot = t_succ + t_fail
        tool_term = (0.5 * (float(t_succ) / float(t_tot)) if t_succ > 0 and t_tot > 0 else 0.0) - (0.4 * float(t_fail))
        raw_log = (
            float(tr.get("mean_logp", -10.0))
            - 0.5 * float(tr.get("mean_surprise", 0.0))
            + verify_term
            + tool_term
        )
        score = math.exp(max(-20.0, min(6.0, raw_log)))
        ans = extract_fn(txt) if callable(extract_fn) else None
        if ans is not None:
            canon_ans = _cluster_answer_key(ans, list(votes.keys()))
            votes[canon_ans] = votes.get(canon_ans, 0.0) + score
            prev = best_by_ans.get(canon_ans)
            if prev is None or score > prev[0]:
                best_by_ans[canon_ans] = (score, txt)

    if votes:
        win_ans = max(votes.items(), key=lambda kv: kv[1])[0]
        return best_by_ans[win_ans][1]

    best_fallback = max(
        traces,
        key=lambda tr: (
            safe_verify_math_trace(str(tr.get("text", "")))[1],
            int(tr.get("tool_successes", 0) or 0) - int(tr.get("tool_failures", 0) or 0),
            float(tr.get("mean_logp", -10.0)) - 0.5 * float(tr.get("mean_surprise", 0.0)),
        ),
    )
    return str(best_fallback.get("text", ""))

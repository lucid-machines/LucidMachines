"""Tool-Integrated Reasoning (TIR) and SymPy/Python sandbox for Junkie v4."""

from __future__ import annotations

import ast
import json
import math
import operator
import os
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from typing import Any, Callable, Optional

import sympy as sp
import torch
import torch.nn.functional as F

from lucid_machines.runtime.sandbox import PythonSandbox, SandboxError

_CALC_BIN_OPS: dict[type[ast.AST], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_CALC_UNARY_OPS: dict[type[ast.AST], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_PY_MODULES = frozenset(
    {
        "math",
        "random",
        "statistics",
        "itertools",
        "functools",
        "collections",
        "fractions",
        "decimal",
        "sympy",
        "json",
        "re",
    }
)
_BANNED_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "breakpoint",
        "input",
        "memoryview",
    }
)

_CALC_TAG_RE = re.compile(r"<calc>(.*?)</calc>", flags=re.DOTALL | re.IGNORECASE)
_PY_TAG_RE = re.compile(r"<python>(.*?)</python>", flags=re.DOTALL | re.IGNORECASE)
_PCT_OF_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*of\s*([-+]?\d+(?:\.\d+)?)", flags=re.IGNORECASE)
_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


@contextmanager
def _calc_timeout(seconds: int = 2):
    if (
        seconds <= 0
        or os.name != "posix"
        or not hasattr(signal, "SIGALRM")
        or threading.current_thread() is not threading.main_thread()
    ):
        yield
        return

    def _on_alarm(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"Expression evaluation timed out after {seconds}s")

    prev_handler = signal.getsignal(signal.SIGALRM)
    prev_timer = signal.setitimer(signal.ITIMER_REAL, float(seconds))
    signal.signal(signal.SIGALRM, _on_alarm)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev_handler)
        if prev_timer[0] > 0.0:
            signal.setitimer(signal.ITIMER_REAL, *prev_timer)


def _format_sympy_val(val: Any) -> tuple[str, Optional[float]]:
    if isinstance(val, (list, tuple)):
        if len(val) == 1:
            return _format_sympy_val(val[0])
        items = [_format_sympy_val(v)[0] for v in val]
        return "[" + ", ".join(items) + "]", None
    try:
        simp = sp.simplify(val)
        if getattr(simp, "is_integer", False):
            iv = int(simp)
            return str(iv), float(iv)
        fv = float(sp.N(simp))
        if math.isfinite(fv):
            if abs(fv - round(fv)) <= 1e-9:
                return str(int(round(fv))), float(round(fv))
            return f"{fv:.10g}", fv
        return str(simp), None
    except Exception:
        return str(val), None


def _eval_calc_ast(node: ast.AST, env: dict[str, Any], funcs: dict[str, Callable[..., Any]], *, depth: int = 0) -> Any:
    if depth > 28:
        raise ValueError("Expression exceeds maximum AST depth")
    if isinstance(node, ast.Expression):
        return _eval_calc_ast(node.body, env, funcs, depth=depth + 1)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return sp.Integer(node.value) if isinstance(node.value, int) else sp.nsimplify(node.value, rational=True)
        raise ValueError(f"Disallowed constant type: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if len(node.id) <= 4 and node.id.isalpha():
            return sp.Symbol(node.id, real=True)
        raise ValueError(f"Disallowed symbol: {node.id!r}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _CALC_UNARY_OPS:
        return _CALC_UNARY_OPS[type(node.op)](_eval_calc_ast(node.operand, env, funcs, depth=depth + 1))
    if isinstance(node, ast.BinOp) and type(node.op) in _CALC_BIN_OPS:
        left = _eval_calc_ast(node.left, env, funcs, depth=depth + 1)
        right = _eval_calc_ast(node.right, env, funcs, depth=depth + 1)
        if isinstance(node.op, ast.Pow):
            try:
                rv = float(sp.N(right))
                if abs(rv) > 64:
                    raise ValueError("Exponent exceeds safe limit")
            except TypeError:
                pass
        if isinstance(node.op, ast.Div):
            return left / right
        return _CALC_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fname = node.func.id
        if fname not in funcs or node.keywords:
            raise ValueError(f"Disallowed function call: {fname!r}")
        if fname == "factorial":
            arg0 = _eval_calc_ast(node.args[0], env, funcs, depth=depth + 1)
            if len(node.args) != 1 or int(sp.N(arg0)) > 200 or int(sp.N(arg0)) < 0:
                raise ValueError("factorial argument out of safe bounds [0, 200]")
        if fname == "binomial":
            b_args = [_eval_calc_ast(a, env, funcs, depth=depth + 1) for a in node.args]
            if len(b_args) != 2 or any(abs(int(sp.N(a))) > 200 for a in b_args):
                raise ValueError("binomial arguments out of safe bounds [-200, 200]")
        args = [_eval_calc_ast(a, env, funcs, depth=depth + 1) for a in node.args]
        return funcs[fname](*args)
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def _validate_python_tool_ast(code_str: str) -> None:
    try:
        tree = ast.parse(code_str)
    except SyntaxError as exc:
        raise SandboxError(f"Syntax error in python tool code: {exc}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in _ALLOWED_PY_MODULES:
                    raise SandboxError(f"Disallowed import: {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in _ALLOWED_PY_MODULES:
                raise SandboxError(f"Disallowed import-from: {node.module!r}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SandboxError(f"Disallowed dunder attribute: {node.attr!r}")
        elif isinstance(node, ast.Name) and node.id.startswith("__") and node.id.endswith("__"):
            raise SandboxError(f"Disallowed dunder identifier: {node.id!r}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _BANNED_CALLS:
            raise SandboxError(f"Disallowed builtin call: {node.func.id!r}")


class SafeMathCodeSandbox:
    """AST-validated SymPy calculator and subprocess Python sandbox for TIR."""

    @staticmethod
    def _preprocess_math_text(expr: str) -> str:
        s = str(expr or "").strip().replace("^", "**")
        s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
        s = _PCT_OF_RE.sub(r"((\1 / 100) * (\2))", s)
        s = _PCT_RE.sub(r"(\1 / 100)", s)
        return s

    @classmethod
    def eval_calc(cls, expr: str, *, timeout: int = 2) -> dict[str, Any]:
        """Evaluate arithmetic, algebra (`solve(3*x + 7 - 43, x)` or `3*x + 7 = 43`), and SymPy calls."""
        raw = cls._preprocess_math_text(expr)
        if not raw or len(raw) > 256:
            return {"success": False, "result": "", "value": None, "error": "Empty or overly long expression"}

        env: dict[str, Any] = {"pi": sp.pi, "E": sp.E, "e": sp.E}
        funcs: dict[str, Callable[..., Any]] = {
            "sqrt": sp.sqrt,
            "abs": sp.Abs,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "log": sp.log,
            "exp": sp.exp,
            "Rational": sp.Rational,
            "simplify": sp.simplify,
            "expand": sp.expand,
            "factor": sp.factor,
            "solve": lambda *a: sp.solve(a[0], a[1]) if len(a) == 2 else sp.solve(a[0]),
            "gcd": sp.gcd,
            "lcm": sp.lcm,
            "factorial": sp.factorial,
            "binomial": sp.binomial,
            "floor": sp.floor,
            "ceiling": sp.ceiling,
            "min": min,
            "max": max,
        }

        try:
            with _calc_timeout(timeout):
                if "=" in raw and "==" not in raw:
                    lhs_s, rhs_s = raw.split("=", 1)
                    lhs_node = ast.parse(lhs_s.strip(), mode="eval")
                    rhs_node = ast.parse(rhs_s.strip(), mode="eval")
                    lhs_expr = _eval_calc_ast(lhs_node, env, funcs)
                    rhs_expr = _eval_calc_ast(rhs_node, env, funcs)
                    diff = lhs_expr - rhs_expr
                    syms = sorted(diff.free_symbols, key=lambda s: s.name)
                    if syms:
                        sol = sp.solve(sp.Eq(lhs_expr, rhs_expr), syms[0])
                        res_str, val_f = _format_sympy_val(sol)
                    else:
                        eq_holds = bool(sp.simplify(diff) == 0)
                        res_str, val_f = ("True", 1.0) if eq_holds else _format_sympy_val(lhs_expr)
                else:
                    tree = ast.parse(raw, mode="eval")
                    out = _eval_calc_ast(tree, env, funcs)
                    res_str, val_f = _format_sympy_val(out)
            return {"success": True, "result": res_str, "value": val_f, "error": None}
        except Exception as exc:
            return {"success": False, "result": "", "value": None, "error": str(exc)}

    @classmethod
    def eval_python(cls, code: str, *, timeout: int = 3) -> dict[str, Any]:
        """Execute AST-validated math/logic Python code in a timeout-bounded subprocess."""
        src = str(code or "").strip()
        if not src or len(src) > PythonSandbox.MAX_CODE_CHARS:
            return {"success": False, "result": "", "stdout": "", "error": "Empty or oversized Python block"}
        try:
            _validate_python_tool_ast(src)
        except SandboxError as exc:
            return {"success": False, "result": "", "stdout": "", "error": str(exc)}

        # Run inside an isolated subprocess capturing stdout and any trailing expression value
        script_body = textwrap.dedent(
            """
            import ast, io, json, sys, traceback
            from contextlib import redirect_stdout
            code_src = sys.stdin.read()
            ns = {}
            buf = io.StringIO()
            try:
                tree = ast.parse(code_src, mode="exec")
                last_expr = None
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    last_expr = ast.Expression(tree.body.pop().value)
                with redirect_stdout(buf):
                    exec(compile(tree, "<tir_python>", "exec"), ns, ns)
                    val = eval(compile(last_expr, "<tir_expr>", "eval"), ns, ns) if last_expr is not None else None
                stdout_str = buf.getvalue().strip()
                res_str = str(val) if val is not None else stdout_str
                print(json.dumps({"success": True, "result": res_str, "stdout": stdout_str, "error": None}))
            except Exception as exc:
                print(json.dumps({"success": False, "result": "", "stdout": buf.getvalue().strip(), "error": str(exc)}))
            """
        )
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
                tmp.write(script_body)
                tmp_path = tmp.name
            proc = subprocess.run(
                [sys.executable, tmp_path],
                input=src,
                capture_output=True,
                text=True,
                timeout=max(1, int(timeout)),
                check=False,
            )
            if proc.returncode != 0 and not proc.stdout.strip():
                return {"success": False, "result": "", "stdout": proc.stdout.strip(), "error": proc.stderr.strip() or f"exit={proc.returncode}"}
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            return json.loads(lines[-1])
        except subprocess.TimeoutExpired:
            return {"success": False, "result": "", "stdout": "", "error": f"Python execution timed out after {timeout}s"}
        except Exception as exc:
            return {"success": False, "result": "", "stdout": "", "error": str(exc)}
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    @classmethod
    def symbolic_answers_equal(cls, pred: str | None, expected: str | None) -> bool:
        """Compare numeric/symbolic answers safely using float tolerance and SymPy equivalence."""
        if pred is None or expected is None:
            return False
        def _clean(s: str) -> str:
            t = str(s).strip()
            t = re.sub(r"^\$+|\$+$", "", t).replace(",", "").strip()
            t = t.rstrip(".").strip()
            if t.startswith("\\frac{"):
                m = re.match(r"\\frac\{([^{}]+)\}\{([^{}]+)\}$", t)
                if m:
                    t = f"({m.group(1)})/({m.group(2)})"
            return cls._preprocess_math_text(t)

        p_c = _clean(pred)
        e_c = _clean(expected)
        if not p_c or not e_c:
            return False
        if p_c == e_c:
            return True
        try:
            if math.isclose(float(p_c), float(e_c), rel_tol=1e-6, abs_tol=1e-9):
                return True
        except ValueError:
            pass
        r_p = cls.eval_calc(p_c)
        r_e = cls.eval_calc(e_c)
        if r_p["success"] and r_e["success"]:
            if r_p["value"] is not None and r_e["value"] is not None:
                if math.isclose(float(r_p["value"]), float(r_e["value"]), rel_tol=1e-6, abs_tol=1e-9):
                    return True
            if r_p["result"] == r_e["result"]:
                return True
        return False


def extract_final_answer(text: str) -> Optional[str]:
    """Extract final numeric or symbolic answer from structured reasoning output."""
    s = str(text or "")
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", s)
    if boxed:
        return boxed[-1].strip()
    m_hash = re.findall(r"####\s*([^\n]+)", s)
    if m_hash:
        return m_hash[-1].replace(",", "").strip()
    m_final = re.findall(r"FINAL:\s*([^\n]+)", s, flags=re.IGNORECASE)
    if m_final:
        return m_final[-1].replace(",", "").strip()
    m_res = re.findall(r"<result>(.*?)</result>", s, flags=re.DOTALL | re.IGNORECASE)
    if m_res:
        val = m_res[-1].strip()
        if val:
            return val
    nums = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", s)
    if nums:
        return nums[-1].replace(",", "").strip()
    return None


def execute_closed_tool_tags(
    text: str,
    *,
    sandbox_timeout: int = 3,
    already_handled_spans: Optional[set[tuple[int, int, str]]] = None,
) -> tuple[Optional[dict[str, Any]], set[tuple[int, int, str]]]:
    """Find the earliest unexecuted closed <calc> or <python> tag and execute it deterministically."""
    handled = set(already_handled_spans or ())
    matches: list[tuple[int, int, str, str]] = []
    for m in _CALC_TAG_RE.finditer(text):
        key = (m.start(), m.end(), "calc")
        if key not in handled:
            matches.append((m.start(), m.end(), "calc", m.group(1)))
    for m in _PY_TAG_RE.finditer(text):
        key = (m.start(), m.end(), "python")
        if key not in handled:
            matches.append((m.start(), m.end(), "python", m.group(1)))

    if not matches:
        return None, handled

    matches.sort(key=lambda item: item[0])
    s_pos, e_pos, kind, payload = matches[0]
    handled.add((s_pos, e_pos, kind))
    if kind == "calc":
        res = SafeMathCodeSandbox.eval_calc(payload)
    else:
        res = SafeMathCodeSandbox.eval_python(payload, timeout=sandbox_timeout)
    return {
        "kind": kind,
        "code": payload.strip(),
        "span": (s_pos, e_pos),
        "success": bool(res.get("success", False)),
        "result": str(res.get("result") or res.get("error") or ""),
        "error": res.get("error"),
    }, handled


class ToolIntegratedReasoningEngine:
    """Interleaves Junkie generation with deterministic <calc>/<python> sandbox execution."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        device: torch.device,
        memory: Optional[Any] = None,
        cartridge: Optional[Any] = None,
        cartridge_bank: Optional[Any] = None,
        memory_alpha: float = 0.12,
        enable_calm_logit_fusion: bool = False,
        calm_fusion_max_lambda: float = 0.35,
        max_tool_calls: int = 6,
        sandbox_timeout: int = 3,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.memory = memory
        self.cartridge = cartridge
        self.cartridge_bank = cartridge_bank
        self.memory_alpha = float(memory_alpha)
        self.enable_calm_logit_fusion = bool(enable_calm_logit_fusion)
        self.calm_fusion_max_lambda = float(calm_fusion_max_lambda)
        self.max_tool_calls = max(0, int(max_tool_calls))
        self.sandbox_timeout = max(1, int(sandbox_timeout))

    def encode(self, text: str) -> list[int]:
        enc = self.tokenizer.encode(text)
        return list(enc.ids if hasattr(enc, "ids") else enc)

    def decode(self, ids: list[int]) -> str:
        return str(self.tokenizer.decode(ids))

    def _amp_ctx(self) -> Any:
        if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _forward_step_cached(
        self,
        input_ids: torch.Tensor,
        *,
        num_loops: int = 4,
        adaptive_calm: bool = False,
        past_key_values: Optional[Any] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, float, Optional[Any]]:
        """Run one forward pass with optional KV/recurrent cache, supporting generic causal models."""
        with self._amp_ctx():
            try:
                out = self.model(
                    input_ids,
                    num_loops=int(num_loops),
                    adaptive_halt=bool(adaptive_calm),
                    return_dict=True,
                    update_stats=False,
                    memory=self.memory,
                    memory_cartridge=self.cartridge,
                    cartridge_bank=(self.cartridge_bank if past_key_values is None else None),
                    memory_alpha=self.memory_alpha,
                    enable_calm_logit_fusion=self.enable_calm_logit_fusion,
                    calm_fusion_max_lambda=self.calm_fusion_max_lambda,
                    past_key_values=past_key_values,
                    use_cache=bool(use_cache),
                )
            except TypeError:
                out = self.model(input_ids)

        if isinstance(out, tuple):
            logits = out[0]
            state = out[1] if len(out) > 1 and isinstance(out[1], dict) else {}
        else:
            logits = getattr(out, "logits", out)
            state = out if isinstance(out, dict) else {}

        surp = 0.0
        if isinstance(state, dict) and state.get("mean_surprise") is not None:
            surp = float(state["mean_surprise"])
        elif hasattr(out, "mean_surprise") and out.mean_surprise is not None:
            surp = float(out.mean_surprise)
        new_pkv = getattr(out, "past_key_values", None) if use_cache else None
        return logits, surp, new_pkv

    def forward_step(
        self,
        input_ids: torch.Tensor,
        *,
        num_loops: int = 4,
        adaptive_calm: bool = False,
    ) -> tuple[torch.Tensor, float]:
        """Run one forward pass supporting JunkieV2Transformer and generic causal models."""
        logits, surp, _ = self._forward_step_cached(
            input_ids,
            num_loops=num_loops,
            adaptive_calm=adaptive_calm,
            past_key_values=None,
            use_cache=False,
        )
        return logits, surp

    @staticmethod
    def _sample_token(next_logits: torch.Tensor, *, temperature: float = 0.0, top_p: float = 0.95) -> tuple[int, float]:
        logits_f = next_logits.detach().float()
        log_probs = F.log_softmax(logits_f, dim=-1)
        if temperature <= 1e-5:
            tok = int(torch.argmax(logits_f).item())
            return tok, float(log_probs[tok].item())
        scaled = logits_f / max(1e-4, float(temperature))
        probs = F.softmax(scaled, dim=-1)
        if 0.0 < float(top_p) < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_p, dim=-1)
            drop = cdf - sorted_p > float(top_p)
            sorted_p = torch.where(drop, torch.zeros_like(sorted_p), sorted_p)
            p_sum = sorted_p.sum().clamp_min(1e-8)
            choice = int(torch.multinomial(sorted_p / p_sum, num_samples=1).item())
            tok = int(sorted_idx[choice].item())
        else:
            tok = int(torch.multinomial(probs, num_samples=1).item())
        return tok, float(log_probs[tok].item())

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 192,
        num_loops: int = 4,
        temperature: float = 0.0,
        top_p: float = 0.95,
        adaptive_calm: bool = False,
        stop_substrings: Optional[tuple[str, ...]] = None,
    ) -> dict[str, Any]:
        """Generate completion while executing <calc>/<python> blocks and injecting <result> tokens."""
        self.model.eval()
        prompt_ids = self.encode(prompt) or [1]
        max_seq = int(getattr(self.model, "max_seq_len", 1024) or 1024)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)

        full_ids = list(prompt_ids)
        gen_ids: list[int] = []
        handled_spans: set[tuple[int, int, str]] = set()
        tool_calls: list[dict[str, Any]] = []
        tool_successes = 0
        tool_failures = 0
        logp_sum = 0.0
        surp_sum = 0.0
        steps_run = 0
        model_tokens = 0
        finished = False
        past_key_values: Optional[Any] = None
        pending_ids: list[int] = list(full_ids[-max_seq:])

        while len(gen_ids) < int(max_new_tokens):
            if past_key_values is not None and len(full_ids) <= max_seq and pending_ids:
                inp = torch.tensor(pending_ids, dtype=torch.long, device=self.device).unsqueeze(0)
                logits, surp, past_key_values = self._forward_step_cached(
                    inp,
                    num_loops=num_loops,
                    adaptive_calm=adaptive_calm,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            else:
                past_key_values = None
                win = full_ids[-max_seq:]
                inp = torch.tensor(win, dtype=torch.long, device=self.device).unsqueeze(0)
                logits, surp, past_key_values = self._forward_step_cached(
                    inp,
                    num_loops=num_loops,
                    adaptive_calm=adaptive_calm,
                    past_key_values=None,
                    use_cache=True,
                )
            tok, lp = self._sample_token(logits[0, -1], temperature=temperature, top_p=top_p)

            full_ids.append(tok)
            gen_ids.append(tok)
            pending_ids = [tok]
            logp_sum += lp
            surp_sum += surp
            steps_run += 1
            model_tokens += 1

            gen_text = self.decode(gen_ids)
            if tok == 3 or (eos_id is not None and tok == int(eos_id)):
                finished = True
                break

            if len(tool_calls) < self.max_tool_calls and ("</calc>" in gen_text or "</python>" in gen_text):
                call_info, handled_spans = execute_closed_tool_tags(
                    gen_text,
                    sandbox_timeout=self.sandbox_timeout,
                    already_handled_spans=handled_spans,
                )
                if call_info is not None:
                    tool_calls.append(call_info)
                    if call_info["success"]:
                        tool_successes += 1
                        inj_str = f"\n<result>{call_info['result']}</result>\n"
                    else:
                        tool_failures += 1
                        inj_str = f"\n<result>ERROR: {call_info['result']}</result>\n"
                    inj_ids = self.encode(inj_str)
                    if inj_ids:
                        rem = max(0, int(max_new_tokens) - len(gen_ids))
                        slice_ids = inj_ids[:rem]
                        full_ids.extend(slice_ids)
                        gen_ids.extend(slice_ids)
                        pending_ids.extend(slice_ids)
                    if stop_substrings and any(s in (gen_text + inj_str) for s in stop_substrings):
                        break
                    continue

            if stop_substrings and any(s in gen_text for s in stop_substrings):
                break
            if re.search(r"\\boxed\{[^{}]+\}\s*$", gen_text) or re.search(r"####\s*[-+]?\d+(?:\.\d+)?\s*\n", gen_text):
                finished = True
                break

        gen_text = self.decode(gen_ids)
        return {
            "text": prompt + gen_text,
            "generated_text": gen_text,
            "token_ids": gen_ids,
            "full_token_ids": full_ids,
            "mean_logp": logp_sum / max(1, model_tokens),
            "mean_surprise": surp_sum / max(1, steps_run),
            "tool_calls": tool_calls,
            "tool_successes": tool_successes,
            "tool_failures": tool_failures,
            "finished": finished,
            "final_answer": extract_final_answer(gen_text),
        }

    @torch.no_grad()
    def generate_batch(
        self,
        prompt: str,
        *,
        group_size: int = 4,
        max_new_tokens: int = 96,
        num_loops: int = 2,
        temperatures: Optional[list[float]] = None,
        top_p: float = 0.95,
        adaptive_calm: bool = False,
    ) -> list[dict[str, Any]]:
        """Generate `group_size` rollouts in one batched KV-cached decode, resuming per-branch only on tool tags."""
        G = max(1, int(group_size))
        n_gen = max(0, int(max_new_tokens))
        if n_gen == 0:
            return [{"token_ids": [], "generated_text": ""} for _ in range(G)]
        temps = (
            (list(temperatures) + [0.7] * G)[:G]
            if temperatures is not None
            else [0.1 if g == 0 else 0.7 for g in range(G)]
        )
        prompt_ids = self.encode(prompt) or [1]
        max_seq = int(getattr(self.model, "max_seq_len", 1024) or 1024)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        pad_tok = int(eos_id) if eos_id is not None else 3

        self.model.eval()
        win = prompt_ids[-max_seq:]
        inp = torch.tensor(win, dtype=torch.long, device=self.device).unsqueeze(0).expand(G, -1).contiguous()
        logits, _, past_key_values = self._forward_step_cached(
            inp,
            num_loops=num_loops,
            adaptive_calm=adaptive_calm,
            past_key_values=None,
            use_cache=True,
        )
        if past_key_values is None:
            return [
                self.generate(
                    prompt,
                    max_new_tokens=n_gen,
                    num_loops=num_loops,
                    temperature=temps[g],
                    top_p=top_p,
                    adaptive_calm=adaptive_calm,
                )
                for g in range(G)
            ]

        gen_ids: list[list[int]] = [[] for _ in range(G)]
        active = [True] * G
        needs_tir = [False] * G
        for step_i in range(n_gen):
            next_toks = [pad_tok] * G
            for g in range(G):
                if not active[g]:
                    continue
                tok, _ = self._sample_token(logits[g, -1], temperature=temps[g], top_p=top_p)
                gen_ids[g].append(tok)
                next_toks[g] = tok
                if tok == 3 or (eos_id is not None and tok == int(eos_id)):
                    active[g] = False
                    continue
                piece = self.decode([tok])
                check_close = (
                    (step_i >= 2 and (">" in piece or "}" in piece or "\n" in piece))
                    or (step_i + 1 >= n_gen)
                )
                if check_close:
                    g_txt = self.decode(gen_ids[g])
                    if self.max_tool_calls > 0 and ("</calc>" in g_txt or "</python>" in g_txt):
                        needs_tir[g] = True
                        active[g] = False
                    elif re.search(r"\\boxed\{[^{}]+\}\s*$", g_txt) or re.search(
                        r"####\s*[-+]?\d+(?:\.\d+)?\s*\n", g_txt
                    ):
                        active[g] = False

            if not any(active) or step_i + 1 >= n_gen or len(win) + step_i + 1 >= max_seq:
                break
            next_inp = torch.tensor([[t] for t in next_toks], dtype=torch.long, device=self.device)
            logits, _, past_key_values = self._forward_step_cached(
                next_inp,
                num_loops=num_loops,
                adaptive_calm=adaptive_calm,
                past_key_values=past_key_values,
                use_cache=True,
            )

        tir_branches = [g for g in range(G) if needs_tir[g]]
        tir_calls: dict[int, Optional[dict[str, Any]]] = {}
        if len(tir_branches) > 1:
            workers = min(len(tir_branches), max(2, os.cpu_count() or 4))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                texts = [self.decode(gen_ids[g]) for g in tir_branches]
                infos = list(
                    pool.map(
                        lambda txt: execute_closed_tool_tags(
                            txt,
                            sandbox_timeout=self.sandbox_timeout,
                            already_handled_spans=set(),
                        )[0],
                        texts,
                    )
                )
            tir_calls = dict(zip(tir_branches, infos))
        elif len(tir_branches) == 1:
            g_only = tir_branches[0]
            call_only, _ = execute_closed_tool_tags(
                self.decode(gen_ids[g_only]),
                sandbox_timeout=self.sandbox_timeout,
                already_handled_spans=set(),
            )
            tir_calls[g_only] = call_only

        for g in tir_branches:
            call_info = tir_calls.get(g)
            if call_info is not None:
                inj_str = (
                    f"\n<result>{call_info['result']}</result>\n"
                    if call_info["success"]
                    else f"\n<result>ERROR: {call_info['result']}</result>\n"
                )
                inj_ids = self.encode(inj_str)
                if inj_ids:
                    rem_inj = max(0, n_gen - len(gen_ids[g]))
                    gen_ids[g].extend(inj_ids[:rem_inj])
            rem = max(0, n_gen - len(gen_ids[g]))
            if rem > 0:
                tail = self.generate(
                    prompt + self.decode(gen_ids[g]),
                    max_new_tokens=rem,
                    num_loops=num_loops,
                    temperature=temps[g],
                    top_p=top_p,
                    adaptive_calm=adaptive_calm,
                )
                gen_ids[g].extend(list(tail["token_ids"])[:rem])

        return [{"token_ids": gen_ids[g], "generated_text": self.decode(gen_ids[g])} for g in range(G)]

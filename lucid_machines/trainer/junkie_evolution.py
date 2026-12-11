"""Clean-Room Programmatic Generators, Verified Hash/SimHash Replay Buffer & Sleep Consolidation Engine."""

from __future__ import annotations

import contextlib
import hashlib
import heapq
import json
import random
import re
import sqlite3
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

from lucid_machines.runtime.sandbox import PythonSandbox


@dataclass
class ProgrammaticSample:
    """Single deterministic, verifier-backed synthetic reasoning sample (zero external LLMs)."""

    task_id: str
    family: str  # "python_trace" | "graph_shortest_path" | "ast_bug_fix" | "modular_chain"
    prompt: str
    target: str
    difficulty: int = 1
    verifier_code: Optional[str] = None


class ProgrammaticTaskGenerator:
    """Deterministic Python/graph/AST/modular task generator with objective verifiers."""

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(int(seed))
        self._counter = 0

    def _next_id(self, family: str) -> str:
        self._counter += 1
        return f"{family}_{self._counter}"

    def generate_modular_chain(self, *, difficulty: int = 2) -> ProgrammaticSample:
        hops = max(1, min(12, int(difficulty) + 1))
        mod = self._rng.choice([7, 11, 13, 17, 19, 23, 29])
        val = self._rng.randint(1, mod - 1)
        ops_desc: list[str] = [f"x0 = {val}"]
        cur = val
        for i in range(1, hops + 1):
            op = self._rng.choice(["add", "mul", "sq_add"])
            k = self._rng.randint(1, mod - 1)
            if op == "add":
                cur = (cur + k) % mod
                ops_desc.append(f"x{i} = (x{i - 1} + {k}) % {mod}")
            elif op == "mul":
                cur = (cur * k) % mod
                ops_desc.append(f"x{i} = (x{i - 1} * {k}) % {mod}")
            else:
                cur = (cur * cur + k) % mod
                ops_desc.append(f"x{i} = (x{i - 1}**2 + {k}) % {mod}")
        prompt = "Compute final value:\n" + "\n".join(ops_desc) + f"\nAnswer x{hops}:"
        return ProgrammaticSample(
            task_id=self._next_id("modular_chain"),
            family="modular_chain",
            prompt=prompt,
            target=str(cur),
            difficulty=difficulty,
        )

    def generate_python_trace(self, *, difficulty: int = 2) -> ProgrammaticSample:
        n_iters = max(2, min(10, int(difficulty) + 2))
        init_a = self._rng.randint(1, 5)
        init_b = self._rng.randint(1, 5)
        step_k = self._rng.randint(1, 4)
        code = (
            f"a, b = {init_a}, {init_b}\n"
            f"for i in range({n_iters}):\n"
            f"    if (a + i) % 2 == 0:\n"
            f"        a += b + {step_k}\n"
            f"    else:\n"
            f"        b += (a % 5) + 1\n"
            f"out = a * 100 + b"
        )
        ns: dict[str, Any] = {}
        exec(compile(code, "<prog_trace>", "exec"), {"__builtins__": {"range": range}}, ns)
        ans = str(ns["out"])
        return ProgrammaticSample(
            task_id=self._next_id("python_trace"),
            family="python_trace",
            prompt=f"Trace Python execution and output `out`:\n```python\n{code}\n```\nAnswer:",
            target=ans,
            difficulty=difficulty,
            verifier_code=f"{code}\nassert out == {ans}",
        )

    def generate_graph_shortest_path(self, *, difficulty: int = 2) -> ProgrammaticSample:
        n_nodes = max(4, min(10, int(difficulty) + 3))
        edges: dict[int, list[tuple[int, int]]] = {u: [] for u in range(n_nodes)}
        # Guarantee at least one forward spine 0 -> ... -> n_nodes-1
        for u in range(n_nodes - 1):
            w = self._rng.randint(1, 6)
            edges[u].append((u + 1, w))
        extra = n_nodes + self._rng.randint(1, max(2, difficulty * 2))
        for _ in range(extra):
            u = self._rng.randrange(0, n_nodes - 1)
            v = self._rng.randrange(u + 1, n_nodes)
            w = self._rng.randint(1, 9)
            edges[u].append((v, w))

        # Exact Dijkstra
        dist = [10**9] * n_nodes
        dist[0] = 0
        pq: list[tuple[int, int]] = [(0, 0)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, w in edges[u]:
                if d + w < dist[v]:
                    dist[v] = d + w
                    heapq.heappush(pq, (dist[v], v))

        edge_strs = [f"{u}->{v}({w})" for u in range(n_nodes) for v, w in edges[u]]
        prompt = f"Graph nodes 0..{n_nodes - 1}, weighted edges: {', '.join(edge_strs)}. Shortest path 0->{n_nodes - 1}:"
        return ProgrammaticSample(
            task_id=self._next_id("graph_shortest_path"),
            family="graph_shortest_path",
            prompt=prompt,
            target=str(dist[n_nodes - 1]),
            difficulty=difficulty,
        )

    def generate_ast_bug_fix(self, *, difficulty: int = 1) -> ProgrammaticSample:
        kind = self._rng.choice(["sum_range", "count_even", "max_diff"])
        if kind == "sum_range":
            buggy = "def solve(n):\n    total = 0\n    for i in range(n):\n        total += i\n    return total"
            fixed = "def solve(n):\n    total = 0\n    for i in range(1, n + 1):\n        total += i\n    return total"
            verifier = "assert solve(0) == 0 and solve(4) == 10 and solve(5) == 15"
        elif kind == "count_even":
            buggy = "def solve(nums):\n    c = 0\n    for x in nums:\n        if x % 2 == 1:\n            c += 1\n    return c"
            fixed = "def solve(nums):\n    c = 0\n    for x in nums:\n        if x % 2 == 0:\n            c += 1\n    return c"
            verifier = "assert solve([1, 2, 3, 4, 6]) == 3 and solve([1, 3]) == 0"
        else:
            buggy = "def solve(a, b):\n    return a + b"
            fixed = "def solve(a, b):\n    return abs(a - b)"
            verifier = "assert solve(3, 10) == 7 and solve(10, 3) == 7"
        return ProgrammaticSample(
            task_id=self._next_id("ast_bug_fix"),
            family="ast_bug_fix",
            prompt=f"Fix the off-by-one/operator bug in `solve`:\n```python\n{buggy}\n```\nFixed code:",
            target=fixed,
            difficulty=difficulty,
            verifier_code=verifier,
        )

    def generate_batch(self, family: str, count: int, *, difficulty: int = 2) -> list[ProgrammaticSample]:
        fn_map = {
            "modular_chain": self.generate_modular_chain,
            "python_trace": self.generate_python_trace,
            "graph_shortest_path": self.generate_graph_shortest_path,
            "ast_bug_fix": self.generate_ast_bug_fix,
        }
        gen = fn_map.get(family)
        if gen is None:
            raise ValueError(f"Unknown programmatic task family: {family!r}")
        return [gen(difficulty=difficulty) for _ in range(max(1, int(count)))]

    @staticmethod
    def verify_sample(sample: ProgrammaticSample, prediction: str, *, sandbox_timeout: int = 4) -> bool:
        pred = str(prediction or "").strip()
        if sample.family == "ast_bug_fix" and sample.verifier_code:
            m = re.search(r"```(?:python)?\s*\n?([\s\S]*?)```", pred, re.I)
            code = m.group(1).strip() if m else pred
            if not code:
                return False
            sb = PythonSandbox(timeout=sandbox_timeout, max_memory_mb=128)
            res = sb.execute_code(f"{code}\n\n{sample.verifier_code}")
            return bool(res.get("success", False))
        # Numeric/exact target comparison
        clean_pred = pred.splitlines()[-1].strip() if pred else ""
        if clean_pred == sample.target:
            return True
        nums = re.findall(r"-?\d+", pred)
        return bool(nums and nums[-1] == sample.target)


def _blake2b_64(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()


def _compute_simhash64(text: str) -> int:
    tokens = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", str(text or "").lower())
    if not tokens:
        return 0
    acc = [0] * 64
    for tok in tokens:
        h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(64):
            acc[bit] += 1 if ((h >> bit) & 1) else -1
    out = 0
    for bit in range(64):
        if acc[bit] > 0:
            out |= 1 << bit
    return out


def _hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class VerifiedReplayBuffer:
    """SQLite-backed deduplicated BLAKE2b + SimHash + zlib compressed verified replay buffer."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        surprise_threshold: float = 0.05,
        simhash_hamming_threshold: int = 3,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.surprise_threshold = float(surprise_threshold)
        self.simhash_hamming_threshold = max(0, int(simhash_hamming_threshold))
        self._lock = threading.Lock()
        self._exact_drops = 0
        self._simhash_drops = 0
        self._unverified_drops = 0
        self._low_surprise_drops = 0
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS replay_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    exact_hash TEXT UNIQUE NOT NULL,
                    simhash_u64 TEXT NOT NULL,
                    family TEXT NOT NULL,
                    is_anchor INTEGER NOT NULL DEFAULT 0,
                    loop_count_t INTEGER NOT NULL DEFAULT 1,
                    surprise_score REAL NOT NULL DEFAULT 0.0,
                    times_replayed INTEGER NOT NULL DEFAULT 0,
                    payload_zlib BLOB NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def record(
        self,
        prompt: str,
        target: str,
        *,
        loop_count_t: int,
        surprise_score: float,
        verifier_passed: bool,
        family: str = "general",
        is_anchor: bool = False,
    ) -> dict[str, Any]:
        # Hard anti-psychosis guard: never record unverified self-play or unverified generations
        if not verifier_passed:
            with self._lock:
                self._unverified_drops += 1
            return {"stored": False, "reason": "unverified"}

        surp = float(surprise_score)
        if not is_anchor and surp < self.surprise_threshold:
            with self._lock:
                self._low_surprise_drops += 1
            return {"stored": False, "reason": "low_surprise"}

        canonical = f"{prompt.strip()}\n---\n{target.strip()}"
        exact = _blake2b_64(canonical)
        sim = _compute_simhash64(canonical)
        sim_hex = f"{sim:016x}"
        blob = zlib.compress(
            json.dumps({"prompt": prompt, "target": target}, ensure_ascii=False).encode("utf-8"),
            level=6,
        )

        with self._lock, self._connect() as conn:
            cur = conn.cursor()
            if cur.execute("SELECT 1 FROM replay_entries WHERE exact_hash = ?", (exact,)).fetchone():
                self._exact_drops += 1
                return {"stored": False, "reason": "exact_duplicate", "exact_hash": exact}

            if self.simhash_hamming_threshold > 0:
                rows = cur.execute(
                    "SELECT simhash_u64 FROM replay_entries WHERE family = ? ORDER BY id DESC LIMIT 512",
                    (family,),
                ).fetchall()
                for (existing_hex,) in rows:
                    existing_sim = int(existing_hex, 16)
                    if _hamming64(sim, existing_sim) <= self.simhash_hamming_threshold:
                        self._simhash_drops += 1
                        return {"stored": False, "reason": "near_duplicate", "simhash": sim_hex}

            cur.execute(
                """
                INSERT INTO replay_entries (
                    exact_hash, simhash_u64, family, is_anchor, loop_count_t, surprise_score, payload_zlib, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exact,
                    sim_hex,
                    str(family),
                    1 if is_anchor else 0,
                    max(1, int(loop_count_t)),
                    surp,
                    blob,
                    time.time(),
                ),
            )
            conn.commit()
        return {
            "stored": True,
            "exact_hash": exact,
            "simhash": sim_hex,
            "compressed_bytes": len(blob),
        }

    def sample_consolidation_batch(
        self,
        batch_size: int = 8,
        *,
        new_ratio: float = 0.8,
        min_loop_count: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        n_total = max(1, int(batch_size))
        n_new = max(1, int(round(n_total * max(0.0, min(1.0, float(new_ratio))))))
        n_anchor = max(0, n_total - n_new)

        with self._lock, self._connect() as conn:
            cur = conn.cursor()
            loop_clause = "AND loop_count_t >= ?" if min_loop_count is not None else ""
            params_new: tuple[Any, ...] = ((int(min_loop_count), n_new) if min_loop_count is not None else (n_new,))
            new_rows = cur.execute(
                f"""
                SELECT id, family, is_anchor, loop_count_t, surprise_score, times_replayed, payload_zlib
                FROM replay_entries
                WHERE is_anchor = 0 {loop_clause}
                ORDER BY (surprise_score * (1.0 + 0.15 * loop_count_t)) / (1.0 + times_replayed) DESC, id DESC
                LIMIT ?
                """,
                params_new,
            ).fetchall()

            anchor_rows = []
            if n_anchor > 0:
                anchor_rows = cur.execute(
                    """
                    SELECT id, family, is_anchor, loop_count_t, surprise_score, times_replayed, payload_zlib
                    FROM replay_entries
                    WHERE is_anchor = 1
                    ORDER BY times_replayed ASC, id DESC
                    LIMIT ?
                    """,
                    (n_anchor,),
                ).fetchall()

            selected = [*new_rows, *anchor_rows]
            if not selected:
                selected = cur.execute(
                    """
                    SELECT id, family, is_anchor, loop_count_t, surprise_score, times_replayed, payload_zlib
                    FROM replay_entries
                    ORDER BY times_replayed ASC, surprise_score DESC
                    LIMIT ?
                    """,
                    (n_total,),
                ).fetchall()

            ids = [r[0] for r in selected]
            if ids:
                qmarks = ",".join("?" for _ in ids)
                cur.execute(f"UPDATE replay_entries SET times_replayed = times_replayed + 1 WHERE id IN ({qmarks})", ids)
                conn.commit()

        out: list[dict[str, Any]] = []
        for row_id, fam, is_anc, lc, surp, rep_n, blob in selected:
            obj = json.loads(zlib.decompress(blob).decode("utf-8"))
            out.append(
                {
                    "id": row_id,
                    "family": fam,
                    "is_anchor": bool(is_anc),
                    "loop_count_t": int(lc),
                    "surprise_score": float(surp),
                    "times_replayed": int(rep_n),
                    "prompt": obj["prompt"],
                    "target": obj["target"],
                }
            )
        return out

    def stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            cur = conn.cursor()
            tot, anc, comp_bytes, high_loop = cur.execute(
                """
                SELECT
                    COUNT(*),
                    COALESCE(SUM(CASE WHEN is_anchor = 1 THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(LENGTH(payload_zlib)), 0),
                    COALESCE(SUM(CASE WHEN loop_count_t >= 4 AND is_anchor = 0 THEN 1 ELSE 0 END), 0)
                FROM replay_entries
                """
            ).fetchone()
            return {
                "total_entries": int(tot or 0),
                "anchor_entries": int(anc or 0),
                "high_loop_candidates": int(high_loop or 0),
                "compressed_bytes": int(comp_bytes or 0),
                "exact_drops": self._exact_drops,
                "simhash_drops": self._simhash_drops,
                "unverified_drops": self._unverified_drops,
                "low_surprise_drops": self._low_surprise_drops,
            }


class SleepConsolidationEngine:
    """Periodic batch GPU consolidation engine (Split-Plasticity + Loop-Count Compilation + Forgetting Rollback)."""

    def __init__(
        self,
        model: Any,
        optimizer: torch.optim.Optimizer,
        replay_buffer: VerifiedReplayBuffer,
        *,
        max_forgetting_tol: float = 0.05,
        metric_mode: str = "loss",
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.replay_buffer = replay_buffer
        self.max_forgetting_tol = float(max_forgetting_tol)
        if metric_mode not in {"loss", "accuracy"}:
            raise ValueError("metric_mode must be 'loss' or 'accuracy'")
        self.metric_mode = metric_mode

    def consolidate(
        self,
        encode_fn: Callable[[list[dict[str, Any]]], tuple[torch.Tensor, torch.Tensor]],
        *,
        steps: int = 8,
        batch_size: int = 4,
        compile_from_loops: int = 6,
        compile_to_loops: int = 2,
        compile_weight: float = 0.35,
        jev_weight: float = 0.10,
        anchor_eval_fn: Optional[Callable[[], float]] = None,
        device: Optional[torch.device] = None,
        memory: Optional[Any] = None,
        memory_cartridge: Optional[Any] = None,
        memory_alpha: float = 0.12,
        use_bf16_autocast: bool = True,
        use_chunked_ce: bool = True,
        dynamic_tokenizer: Optional[Any] = None,
        compress_mode: str = "order_pool",
    ) -> dict[str, Any]:
        dev = device or next(self.model.parameters()).device
        pre_anchor_metric = float(anchor_eval_fn()) if anchor_eval_fn is not None else None
        plastic_snap = self.model.snapshot_plastic_weights() if hasattr(self.model, "snapshot_plastic_weights") else None
        amp_ctx = (
            (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
            if (dev.type == "cuda" and use_bf16_autocast)
            else contextlib.nullcontext
        )

        was_training = self.model.training
        losses: list[float] = []
        compile_losses: list[float] = []
        jev_losses: list[float] = []
        steps_run = 0
        rolled_back = False

        self.model.enter_plasticity_mode()
        self.model.train()
        try:
            for _ in range(max(1, int(steps))):
                batch_items = self.replay_buffer.sample_consolidation_batch(batch_size=batch_size)
                if not batch_items:
                    break
                input_ids, labels = encode_fn(batch_items)
                input_ids = input_ids.to(dev)
                labels = labels.to(dev)

                avg_surprise = sum(float(it.get("surprise_score", 0.0)) for it in batch_items) / max(1, len(batch_items))
                if hasattr(self.optimizer, "set_surprise_level"):
                    self.optimizer.set_surprise_level(min(1.0, max(0.0, avg_surprise)))

                self.optimizer.zero_grad()
                use_jev = float(jev_weight) > 0.0
                jev_val = 0.0
                comp_val = 0.0
                primary_val = 0.0
                with amp_ctx():
                    out = self.model(
                        input_ids,
                        num_loops=compile_to_loops,
                        adaptive_halt=False,
                        return_dict=True,
                        update_stats=True,
                        compute_jev_loss=use_jev,
                        surprise_bonus=0.25,
                        targets=labels,
                        use_chunked_ce=bool(use_chunked_ce),
                        memory=memory,
                        memory_cartridge=memory_cartridge,
                        update_cartridge=False,
                        memory_alpha=float(memory_alpha),
                        dynamic_tokenizer=dynamic_tokenizer,
                        compress_mode=str(compress_mode),
                    )
                    if getattr(out, "lm_loss", None) is not None:
                        ce_loss = out.lm_loss
                    else:
                        logits = out.logits
                        ce_loss = F.cross_entropy(
                            logits.float().reshape(-1, logits.size(-1)),
                            labels.reshape(-1),
                            ignore_index=-100,
                        )

                    primary_loss = ce_loss
                    if use_jev and getattr(out, "jev_loss", None) is not None:
                        primary_loss = primary_loss + float(jev_weight) * out.jev_loss
                        jev_val = float(out.jev_loss.detach().item())
                    primary_val = float(primary_loss.detach().item())

                primary_loss.backward()
                del out, ce_loss, primary_loss

                has_high_loop = any(int(it.get("loop_count_t", 1)) >= compile_to_loops + 1 for it in batch_items)
                if (
                    (has_high_loop or memory is not None or memory_cartridge is not None)
                    and compile_weight > 0
                    and hasattr(self.model, "compute_skill_compilation_loss")
                ):
                    with amp_ctx():
                        comp_res = self.model.compute_skill_compilation_loss(
                            input_ids,
                            teacher_loops=compile_from_loops,
                            student_loops=compile_to_loops,
                            memory=memory,
                            memory_cartridge=memory_cartridge,
                            memory_alpha=float(memory_alpha),
                            student_uses_memory=False,
                            dynamic_tokenizer=dynamic_tokenizer,
                            compress_mode=str(compress_mode),
                        )
                        scaled_comp = float(compile_weight) * comp_res["total_loss"]
                        comp_val = float(comp_res["total_loss"].detach().item())
                    scaled_comp.backward()
                    del comp_res, scaled_comp

                torch.nn.utils.clip_grad_norm_(self.model.plastic_parameters(), 1.0)
                self.optimizer.step()

                losses.append(primary_val + float(compile_weight) * comp_val)
                compile_losses.append(comp_val)
                jev_losses.append(jev_val)
                steps_run += 1
        finally:
            self.model.exit_plasticity_mode()
            self.model.train(was_training)
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        post_anchor_metric = float(anchor_eval_fn()) if anchor_eval_fn is not None else None
        forgetting_delta = 0.0
        if pre_anchor_metric is not None and post_anchor_metric is not None:
            if self.metric_mode == "loss":
                forgetting_delta = post_anchor_metric - pre_anchor_metric
            else:
                forgetting_delta = pre_anchor_metric - post_anchor_metric
            if forgetting_delta > self.max_forgetting_tol and plastic_snap is not None:
                self.model.restore_plastic_weights(plastic_snap)
                rolled_back = True

        return {
            "steps_run": steps_run,
            "initial_loss": round(losses[0], 4) if losses else 0.0,
            "final_loss": round(losses[-1], 4) if losses else 0.0,
            "mean_compile_loss": round(sum(compile_losses) / max(1, len(compile_losses)), 4),
            "mean_jev_loss": round(sum(jev_losses) / max(1, len(jev_losses)), 4),
            "pre_anchor_metric": pre_anchor_metric,
            "post_anchor_metric": post_anchor_metric,
            "forgetting_delta": round(forgetting_delta, 4),
            "rolled_back": rolled_back,
        }

"""100% Original Self-Play RLVR: programmatic SymPy/Python/Open-Book tasks and GRPO + Replay."""

from __future__ import annotations

import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Optional

import sympy as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from lucid_machines.data.chat_format import format_conversation
from lucid_machines.trainer.evaluation import forward_causal_lm
from lucid_machines.trainer.grpo import VerifiableTask, verify_rollout
from lucid_machines.trainer.junkie_evolution import VerifiedReplayBuffer
from lucid_machines.trainer.tool_reasoning import ToolIntegratedReasoningEngine


class ProgrammaticOriginalTaskGenerator:
    """Deterministic generator producing 100% original math, Python, and open-book QA tasks."""

    def __init__(self, *, seed: int = 42) -> None:
        self.rng = random.Random(int(seed))

    def generate_math_tasks(self, n: int) -> list[VerifiableTask]:
        tasks: list[VerifiableTask] = []
        for idx in range(max(0, int(n))):
            kind = idx % 6
            if kind == 0:
                a, b, c = self.rng.randint(12, 95), self.rng.randint(4, 29), self.rng.randint(10, 180)
                ans = a * b - c
                q_body = f"Compute ({a} * {b}) - {c}. Use <calc>...</calc> if helpful and put your final integer inside \\boxed{{...}}."
            elif kind == 1:
                pct = self.rng.choice([5, 10, 12, 15, 20, 25, 30, 40])
                base = self.rng.randint(4, 45) * 20
                ans = (pct * base) // 100
                q_body = f"Find {pct}% of {base}. You may verify with <calc>{pct}% of {base}</calc> and end with \\boxed{{...}}."
            elif kind == 2:
                x_true = self.rng.randint(3, 45)
                a = self.rng.randint(2, 14)
                b = self.rng.randint(5, 60)
                c = a * x_true + b
                x_sym = sp.Symbol("x")
                sol = sp.solve(sp.Eq(a * x_sym + b, c), x_sym)[0]
                ans = int(sol)
                q_body = f"Solve {a}x + {b} = {c} for x. Put the integer solution inside \\boxed{{...}}."
            elif kind == 3:
                x_t = self.rng.randint(2, 20)
                y_t = self.rng.randint(2, 20)
                a1, b1 = self.rng.randint(1, 6), self.rng.randint(1, 6)
                a2, b2 = self.rng.randint(1, 5), -self.rng.randint(1, 5)
                if a1 * b2 == a2 * b1:
                    b2 += 1
                c1 = a1 * x_t + b1 * y_t
                c2 = a2 * x_t + b2 * y_t
                xs, ys = sp.symbols("x y")
                sol = sp.solve([sp.Eq(a1 * xs + b1 * ys, c1), sp.Eq(a2 * xs + b2 * ys, c2)], [xs, ys])
                ans = int(sol[xs] + sol[ys])
                q_body = f"Given {a1}x + {b1}y = {c1} and {a2}x + ({b2})y = {c2}, find x + y inside \\boxed{{...}}."
            elif kind == 4:
                speed = self.rng.randint(35, 90)
                hours = self.rng.randint(2, 9)
                extra = self.rng.randint(15, 75)
                ans = speed * hours + extra
                q_body = f"A train travels at {speed} km/h for {hours} hours and then goes {extra} km more. Total distance in km inside \\boxed{{...}}?"
            else:
                n_val = self.rng.randint(6, 14)
                k_val = self.rng.randint(2, min(4, n_val - 1))
                ans = int(sp.binomial(n_val, k_val))
                q_body = f"How many ways can you choose {k_val} items from {n_val} distinct items? Give the integer inside \\boxed{{...}}."

            prompt = format_conversation([{"role": "user", "content": q_body}], add_generation_prompt=True)

            tasks.append(
                VerifiableTask(
                    task_id=f"orig_math_{idx}",
                    category="math",
                    prompt=prompt,
                    expected=str(ans),
                )
            )
        return tasks

    def generate_python_tasks(self, n: int) -> list[VerifiableTask]:
        specs = [
            (
                "sum_even_squares",
                "Write Python function `sum_even_squares(nums)` returning the sum of squares of even integers in `nums` inside ```python ... ```.",
                "if sum_even_squares([1, 2, 3, 4, 5]) != 20 or sum_even_squares([]) != 0:\n    raise ValueError('failed')",
            ),
            (
                "gcd_pair",
                "Write Python function `my_gcd(a, b)` returning greatest common divisor of positive ints a, b inside ```python ... ```.",
                "if my_gcd(48, 18) != 6 or my_gcd(17, 13) != 1:\n    raise ValueError('failed')",
            ),
            (
                "digit_sum",
                "Write Python function `digit_sum(n)` returning sum of decimal digits of non-negative int n inside ```python ... ```.",
                "if digit_sum(0) != 0 or digit_sum(9875) != 29:\n    raise ValueError('failed')",
            ),
            (
                "prefix_max",
                "Write Python function `prefix_max(arr)` returning list of running maximums over non-empty int list `arr` inside ```python ... ```.",
                "if prefix_max([3, 1, 5, 2, 9]) != [3, 3, 5, 5, 9]:\n    raise ValueError('failed')",
            ),
            (
                "count_palindromes",
                "Write Python function `count_palindromes(words)` returning count of case-insensitive palindrome strings inside ```python ... ```.",
                "if count_palindromes(['Level', 'code', 'Radar', 'noon']) != 3:\n    raise ValueError('failed')",
            ),
        ]
        tasks: list[VerifiableTask] = []
        for idx in range(max(0, int(n))):
            name, desc, test_code = specs[idx % len(specs)]
            tasks.append(
                VerifiableTask(
                    task_id=f"orig_py_{name}_{idx}",
                    category="python",
                    prompt=format_conversation([{"role": "user", "content": desc}], add_generation_prompt=True),
                    test_code=test_code,
                )
            )
        return tasks

    def generate_open_book_tasks(self, n: int) -> list[VerifiableTask]:
        subjects = ["Helios-9", "Borealis-4", "Cygnus-12", "Vesper-7", "Arcturus-3", "Kestrel-5"]
        cities = ["Oslo", "Zurich", "Kyoto", "Reykjavik", "Montreal", "Valletta"]
        elements = ["niobium", "vanadium", "zirconium", "scandium", "gallium", "indium"]
        tasks: list[VerifiableTask] = []
        for idx in range(max(0, int(n))):
            subj = subjects[idx % len(subjects)]
            true_city = cities[(idx + self.rng.randint(0, len(cities) - 1)) % len(cities)]
            dist_city = cities[(cities.index(true_city) + 1) % len(cities)]
            true_el = elements[(idx + self.rng.randint(0, len(elements) - 1)) % len(elements)]
            code_num = self.rng.randint(110, 990)
            prompt = format_conversation(
                [
                    {
                        "role": "user",
                        "content": (
                            f"Supporting Record: Station {subj} is located in {true_city}, specializes in {true_el}, and uses beacon {code_num}.\n"
                            f"Distractor Note: Unrelated Station {subj}-Alt reported in {dist_city} is stale and should be ignored.\n"
                            f"Question: Which city hosts Station {subj}? Answer concisely."
                        ),
                    }
                ],
                add_generation_prompt=True,
            )
            tasks.append(
                VerifiableTask(
                    task_id=f"orig_ob_{idx}",
                    category="open_book_qa",
                    prompt=prompt,
                    expected=true_city,
                    arg_substrings={"distractor_answer": dist_city},
                )
            )
        return tasks

    def generate_curriculum_tasks(self, n: int) -> list[VerifiableTask]:
        """Build Easy (30%) -> Medium (40%) -> Hard (30%) tasks across math, Python, and open-book QA."""
        total = max(1, int(n))
        n_easy = max(1, int(round(total * 0.30)))
        n_med = max(1, int(round(total * 0.40)))
        n_hard = max(0, total - n_easy - n_med)

        # Easy tier: 1-step math, open-book QA, basic Python
        easy: list[VerifiableTask] = []
        easy_py = [t for t in self.generate_python_tasks(max(2, n_easy // 3)) if "digit_sum" in t.task_id or "sum_even_squares" in t.task_id]
        easy_math_raw = self.generate_math_tasks(max(6, n_easy * 2))
        easy_math = [t for idx, t in enumerate(easy_math_raw) if (idx % 6) in (0, 1)][: max(1, n_easy - len(easy_py) - max(1, n_easy // 4))]
        easy_ob = self.generate_open_book_tasks(max(1, n_easy - len(easy_py) - len(easy_math)))
        easy = (easy_math + easy_py + easy_ob)[:n_easy]
        self.rng.shuffle(easy)

        # Medium tier: linear eqs, word problems, binomial, intermediate Python
        med_math_raw = self.generate_math_tasks(max(6, n_med * 2))
        med_math = [t for idx, t in enumerate(med_math_raw) if (idx % 6) in (2, 4, 5)][: max(1, int(round(n_med * 0.6)))]
        med_py_raw = self.generate_python_tasks(max(5, n_med))
        med_py = [t for t in med_py_raw if "gcd_pair" in t.task_id or "prefix_max" in t.task_id or "count_palindromes" in t.task_id][: max(1, int(round(n_med * 0.25)))]
        med_ob = self.generate_open_book_tasks(max(0, n_med - len(med_math) - len(med_py)))
        med = (med_math + med_py + med_ob)[:n_med]
        self.rng.shuffle(med)

        # Hard tier: 2x2 systems, mixed hard math + fib/is_prime Python
        hard_math_raw = self.generate_math_tasks(max(6, n_hard * 2))
        hard_math = [t for idx, t in enumerate(hard_math_raw) if (idx % 6) in (3, 2, 5)][: max(1, int(round(n_hard * 0.65)))]
        hard_py: list[VerifiableTask] = []
        for idx in range(max(1, n_hard - len(hard_math))):
            if idx % 2 == 0:
                hard_py.append(
                    VerifiableTask(
                        task_id=f"orig_py_fib_hard_{idx}",
                        category="python",
                        prompt=format_conversation(
                            [{"role": "user", "content": "Write a Python function `fib(n)` returning the n-th Fibonacci number (fib(0)=0, fib(1)=1) inside ```python ... ```."}],
                            add_generation_prompt=True,
                        ),
                        test_code="if fib(0) != 0 or fib(1) != 1 or fib(10) != 55:\n    raise ValueError('fib failed')",
                    )
                )
            else:
                hard_py.append(
                    VerifiableTask(
                        task_id=f"orig_py_is_prime_hard_{idx}",
                        category="python",
                        prompt=format_conversation(
                            [{"role": "user", "content": "Write a Python function `is_prime(n)` returning True iff integer n >= 2 is prime, inside ```python ... ```."}],
                            add_generation_prompt=True,
                        ),
                        test_code="if is_prime(1) or not is_prime(2) or not is_prime(29) or is_prime(51):\n    raise ValueError('is_prime failed')",
                    )
                )
        hard = (hard_math + hard_py)[:n_hard]
        self.rng.shuffle(hard)
        combined = easy + med + hard
        return combined[:total] if len(combined) >= total else (combined + self.generate_mixed_tasks(total - len(combined)))

    def generate_mixed_tasks(
        self,
        n: int,
        *,
        math_frac: float = 0.60,
        python_frac: float = 0.20,
    ) -> list[VerifiableTask]:
        total = max(1, int(n))
        n_math = int(round(total * max(0.0, float(math_frac))))
        n_py = int(round(total * max(0.0, float(python_frac))))
        n_ob = max(0, total - n_math - n_py)
        all_tasks = (
            self.generate_math_tasks(n_math)
            + self.generate_python_tasks(n_py)
            + self.generate_open_book_tasks(n_ob)
        )
        self.rng.shuffle(all_tasks)
        return all_tasks[:total]


class SelfBootstrappingRLVRTrainer:
    """Zero-distillation Self-Play RLVR trainer: GRPO + TIR + Verified Replay Buffer."""

    def __init__(
        self,
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        tokenizer: Any,
        device: torch.device,
        output_dir: str | Path,
        memory: Optional[Any] = None,
        cartridge_bank: Optional[Any] = None,
        memory_alpha: float = 0.12,
        enable_calm_logit_fusion: bool = False,
        group_size: int = 4,
        max_new_tokens: int = 96,
        kl_coef: float = 0.04,
        clip_eps: float = 0.2,
        temperature: float = 0.7,
        rft_every: int = 4,
        replay_threshold: float = 0.95,
        use_tir: bool = True,
        sandbox_timeout: int = 3,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.memory = memory
        self.cartridge_bank = cartridge_bank
        self.memory_alpha = float(memory_alpha)
        self.enable_calm_logit_fusion = bool(enable_calm_logit_fusion)

        self.group_size = max(2, int(group_size))
        self.max_new_tokens = max(8, int(max_new_tokens))
        self.kl_coef = float(kl_coef)
        self.clip_eps = float(clip_eps)
        self.temperature = max(0.1, float(temperature))
        self.rft_every = max(0, int(rft_every))
        self.replay_threshold = float(replay_threshold)
        self.use_tir = bool(use_tir)
        self.sandbox_timeout = max(1, int(sandbox_timeout))

        self.step_idx = 0
        self.replay_buffer = VerifiedReplayBuffer(self.output_dir / "verified_replay.sqlite")
        self.verified_traces: list[tuple[str, str]] = []
        self.tir_engine = ToolIntegratedReasoningEngine(
            self.model,
            self.tokenizer,
            device=self.device,
            memory=self.memory,
            cartridge_bank=self.cartridge_bank,
            memory_alpha=self.memory_alpha,
            enable_calm_logit_fusion=self.enable_calm_logit_fusion,
            sandbox_timeout=self.sandbox_timeout,
        )

        # Snapshot ONLY trainable parameters on CPU for memory-free reference KL policy
        self._ref_cpu_state: dict[str, torch.Tensor] = {}
        if self.kl_coef > 0.0:
            self._ref_cpu_state = {
                name: p.detach().cpu().clone()
                for name, p in self.model.named_parameters()
                if p.requires_grad
            }

    def _encode(self, text: str) -> list[int]:
        enc = self.tokenizer.encode(text)
        return list(enc.ids if hasattr(enc, "ids") else enc)

    def _decode(self, ids: list[int]) -> str:
        return str(self.tokenizer.decode(ids))

    @contextmanager
    def _temporary_ref_weights(self):
        if not self._ref_cpu_state:
            yield
            return
        cur_saved: dict[str, torch.Tensor] = {}
        param_map = dict(self.model.named_parameters())
        with torch.no_grad():
            for name, ref_cpu in self._ref_cpu_state.items():
                p = param_map.get(name)
                if p is not None:
                    cur_saved[name] = p.detach().cpu().clone()
                    p.copy_(ref_cpu.to(device=p.device, dtype=p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, orig_t in cur_saved.items():
                    p_cur = param_map[name]
                    p_cur.copy_(orig_t.to(device=p_cur.device, dtype=p_cur.dtype))

    @torch.no_grad()
    def _sample_rollouts(self, prompt: str, prompt_ids: list[int]) -> tuple[list[list[int]], list[str]]:
        self.model.eval()
        rollout_comp_ids: list[list[int]] = []
        rollout_texts: list[str] = []

        if self.use_tir:
            temps = [0.1 if g == 0 else self.temperature for g in range(self.group_size)]
            batch_res = self.tir_engine.generate_batch(
                prompt,
                group_size=self.group_size,
                max_new_tokens=self.max_new_tokens,
                num_loops=2,
                temperatures=temps,
            )
            for res in batch_res:
                c_ids = list(res["token_ids"]) or [prompt_ids[-1]]
                rollout_comp_ids.append(c_ids)
                rollout_texts.append(str(res["generated_text"]))
            return rollout_comp_ids, rollout_texts

        prompt_t = torch.tensor(prompt_ids, dtype=torch.long, device=self.device)
        seqs = prompt_t.unsqueeze(0).expand(self.group_size, -1).clone()
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        for _ in range(self.max_new_tokens):
            logits, _ = forward_causal_lm(self.model, seqs, force_depth=2)
            probs = F.softmax(logits[:, -1, :].float() / self.temperature, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            seqs = torch.cat([seqs, next_tok], dim=1)
            if eos_id is not None and bool((next_tok == int(eos_id)).all().item()):
                break
        p_len = len(prompt_ids)
        for g in range(self.group_size):
            c_ids = seqs[g, p_len:].tolist() or [prompt_ids[-1]]
            rollout_comp_ids.append(c_ids)
            rollout_texts.append(self._decode(c_ids))
        return rollout_comp_ids, rollout_texts

    def _amp_ctx(self) -> Any:
        if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _single_sequence_logprobs(
        self, seq: list[int], prompt_len: int, max_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        L = len(seq)
        seq_t = torch.tensor(seq, dtype=torch.long, device=self.device).unsqueeze(0)
        start = min(max_len - 1, max(0, prompt_len - 1))
        end = max(start, min(max_len - 1, L - 1))
        right_pad = max(0, (max_len - 1) - end)
        if end <= start or L < 2:
            zeros = torch.zeros((1, max(0, max_len - 1)), dtype=torch.float32, device=self.device)
            return zeros, zeros

        with self._amp_ctx():
            try:
                out = self.model(
                    seq_t[:, :-1],
                    num_loops=2,
                    return_dict=True,
                    update_stats=False,
                    enable_calm_logit_fusion=False,
                )
                logits = getattr(out, "logits", out[0] if isinstance(out, tuple) else out)
            except TypeError:
                logits, _ = forward_causal_lm(self.model, seq_t[:, :-1], force_depth=2)
        comp_logits = logits[:, start:end, :].float()
        comp_targets = seq_t[:, 1 + start : 1 + end]
        comp_lp = F.log_softmax(comp_logits, dim=-1).gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1)
        tok_lp = F.pad(comp_lp, (start, right_pad))
        mask = F.pad(torch.ones_like(comp_lp), (start, right_pad))
        return tok_lp, mask

    def _sequence_logprobs(self, full_seqs: list[list[int]], prompt_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(s) for s in full_seqs)
        rows_lp: list[torch.Tensor] = []
        rows_mask: list[torch.Tensor] = []
        for seq in full_seqs:
            lp_i, mask_i = self._single_sequence_logprobs(seq, prompt_len, max_len)
            rows_lp.append(lp_i)
            rows_mask.append(mask_i)
        return torch.cat(rows_lp, dim=0), torch.cat(rows_mask, dim=0)

    def _rft_replay_step(self) -> Optional[float]:
        if not self.verified_traces:
            return None
        prompt_t, comp_t = random.choice(self.verified_traces)
        p_ids = self._encode(prompt_t)
        c_ids = self._encode(comp_t)
        if not p_ids or not c_ids:
            return None
        full = torch.tensor(p_ids + c_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        self.model.train()
        self.optimizer.zero_grad()

        inp = full[:, :-1]
        targets = full[:, 1:].clone()
        comp_start = max(0, len(p_ids) - 1)
        if comp_start > 0:
            targets[:, :comp_start] = -100

        loss = None
        with self._amp_ctx():
            try:
                out = self.model(
                    inp,
                    targets=targets,
                    num_loops=2,
                    return_dict=True,
                    use_chunked_ce=True,
                    ce_chunk_size=1024,
                    ignore_index=-100,
                    enable_calm_logit_fusion=False,
                )
                loss = getattr(out, "lm_loss", None)
            except TypeError:
                loss = None
            if loss is None:
                logits, _ = forward_causal_lm(self.model, inp, force_depth=2)
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-100,
                )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.detach().item())

    def train_step(self, task: VerifiableTask) -> dict[str, Any]:
        step_t0 = time.perf_counter()
        prompt_ids = self._encode(task.prompt)
        if not prompt_ids:
            raise ValueError(f"Empty prompt for task {task.task_id}")
        is_first_step = self.step_idx == 0

        t0 = time.perf_counter()
        comp_ids_list, comp_texts = self._sample_rollouts(task.prompt, prompt_ids)
        t_rollout = time.perf_counter() - t0
        if is_first_step:
            print(
                f"[SelfPlay RLVR step1] rollouts done in {t_rollout:.1f}s lens={[len(c) for c in comp_texts]}",
                flush=True,
            )
        full_seqs = [prompt_ids + c_ids for c_ids in comp_ids_list]

        t0 = time.perf_counter()
        if len(comp_texts) > 1:
            workers = min(len(comp_texts), max(2, os.cpu_count() or 4))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                verified_results = list(
                    pool.map(
                        lambda c_str: verify_rollout(task, c_str, sandbox_timeout=self.sandbox_timeout),
                        comp_texts,
                    )
                )
        else:
            verified_results = [
                verify_rollout(task, c_str, sandbox_timeout=self.sandbox_timeout) for c_str in comp_texts
            ]
        rewards: list[float] = []
        for c_str, (r, _info) in zip(comp_texts, verified_results):
            rewards.append(float(r))
            if r >= self.replay_threshold:
                self.verified_traces.append((task.prompt, c_str))
                self.replay_buffer.record(
                    task.prompt,
                    c_str,
                    loop_count_t=2,
                    surprise_score=1.0,
                    verifier_passed=True,
                    family=f"selfplay_{task.category}",
                )
        t_verify = time.perf_counter() - t0
        if is_first_step:
            print(f"[SelfPlay RLVR step1] verify done in {t_verify:.1f}s rewards={rewards}", flush=True)

        reward_t = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        mean_r = reward_t.mean()
        std_r = reward_t.std(unbiased=False)
        if float(std_r.item()) < 1e-6 and float(mean_r.item()) <= 1e-6:
            self.step_idx += 1
            rft_loss = self._rft_replay_step() if self.verified_traces else None
            return {
                "step": float(self.step_idx),
                "task_id": task.task_id,
                "category": task.category,
                "loss": 0.0,
                "pg_loss": 0.0,
                "kl_loss": 0.0,
                "mean_reward": float(mean_r.item()),
                "max_reward": float(reward_t.max().item()),
                "verified_traces": len(self.verified_traces),
                "rft_loss": float(rft_loss) if rft_loss is not None else -1.0,
                "dt": time.perf_counter() - step_t0,
            }
        adv = (reward_t - mean_r) / (std_r + 1e-6)

        t0 = time.perf_counter()
        with torch.no_grad():
            old_lp, mask = self._sequence_logprobs(full_seqs, len(prompt_ids))
            if self._ref_cpu_state:
                with self._temporary_ref_weights():
                    ref_lp, _ = self._sequence_logprobs(full_seqs, len(prompt_ids))
            else:
                ref_lp = old_lp
        t_ref = time.perf_counter() - t0
        if is_first_step:
            print(f"[SelfPlay RLVR step1] old/ref logprobs done in {t_ref:.1f}s", flush=True)

        t0 = time.perf_counter()
        self.model.train()
        self.optimizer.zero_grad()
        max_len = max(len(s) for s in full_seqs)
        denom = mask.sum().clamp_min(1.0)
        pg_loss_val = 0.0
        kl_loss_val = 0.0
        loss_val = 0.0
        for bi, seq in enumerate(full_seqs):
            new_lp_i, mask_i = self._single_sequence_logprobs(seq, len(prompt_ids), max_len)
            ratio_i = torch.exp((new_lp_i - old_lp[bi : bi + 1]).clamp(-10.0, 10.0))
            adv_i = adv[bi].view(1, 1)
            surr1_i = ratio_i * adv_i
            surr2_i = ratio_i.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_i
            pg_loss_i = -(torch.minimum(surr1_i, surr2_i) * mask_i).sum() / denom

            kl_diff_i = (ref_lp[bi : bi + 1] - new_lp_i).clamp(-10.0, 10.0)
            kl_loss_i = ((torch.exp(kl_diff_i) - kl_diff_i - 1.0) * mask_i).sum() / denom
            loss_i = pg_loss_i + self.kl_coef * kl_loss_i
            loss_i.backward()
            pg_loss_val += float(pg_loss_i.detach().item())
            kl_loss_val += float(kl_loss_i.detach().item())
            loss_val += float(loss_i.detach().item())
        t_bwd = time.perf_counter() - t0
        if is_first_step:
            print(f"[SelfPlay RLVR step1] backward done in {t_bwd:.1f}s", flush=True)

        t0 = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        t_opt = time.perf_counter() - t0
        if is_first_step:
            print(f"[SelfPlay RLVR step1] optimizer step done in {t_opt:.1f}s", flush=True)

        self.step_idx += 1
        rft_loss: Optional[float] = None
        if self.rft_every > 0 and self.step_idx % self.rft_every == 0:
            rft_loss = self._rft_replay_step()

        return {
            "step": float(self.step_idx),
            "task_id": task.task_id,
            "category": task.category,
            "loss": loss_val,
            "pg_loss": pg_loss_val,
            "kl_loss": kl_loss_val,
            "mean_reward": float(mean_r.item()),
            "max_reward": float(reward_t.max().item()),
            "verified_traces": len(self.verified_traces),
            "rft_loss": float(rft_loss) if rft_loss is not None else -1.0,
            "dt": time.perf_counter() - step_t0,
        }

    def train(
        self,
        steps: int,
        tasks: list[VerifiableTask],
        *,
        log_every: int = 5,
        start_step: int = 0,
        checkpoint_every: int = 0,
        checkpoint_fn: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        if not tasks:
            raise ValueError("tasks list must be non-empty")
        history: list[dict[str, Any]] = []
        n_steps = max(1, int(steps))
        start_step = max(0, int(start_step))
        self.step_idx = start_step
        total_steps = start_step + n_steps
        for s in range(n_steps):
            task = tasks[s % len(tasks)]
            metrics = self.train_step(task)
            history.append(metrics)
            done = start_step + s + 1
            if s == 0 or done % max(1, int(log_every)) == 0 or done == total_steps:
                print(
                    f"[SelfPlay RLVR {done}/{total_steps}] cat={task.category} reward={metrics['mean_reward']:.3f} "
                    f"loss={metrics['loss']:.4f} verified={metrics['verified_traces']} dt={metrics.get('dt', 0.0):.1f}s",
                    flush=True,
                )
            if (
                checkpoint_fn is not None
                and int(checkpoint_every) > 0
                and done % int(checkpoint_every) == 0
                and done != total_steps
            ):
                checkpoint_fn(
                    {
                        "rlvr_step": done,
                        "verified_traces": len(self.verified_traces),
                        "history": history,
                    }
                )
        summary = {
            "steps": n_steps,
            "verified_traces": len(self.verified_traces),
            "replay_path": str(self.output_dir / "verified_replay.sqlite"),
            "final_mean_reward": history[-1]["mean_reward"] if history else 0.0,
            "history": history,
        }
        (self.output_dir / "rlvr_selfplay_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

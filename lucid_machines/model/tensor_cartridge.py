"""Low-rank SVD/tensor-contraction cartridge compaction & interference-aware state blending."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch


def compress_state_tensor(
    state: torch.Tensor,
    *,
    rank: int = 24,
    min_energy: float = 0.0,
) -> dict[str, Any]:
    """Factor a 4D DeltaNet state [B, H, D_k, D_v] into low-rank FP16/FP32 SVD factors."""
    if state.ndim != 4:
        raise ValueError(f"Expected 4D state tensor [B, H, D_k, D_v], got shape {tuple(state.shape)}")

    s_f32 = state.detach().float()
    U, S, Vh = torch.linalg.svd(s_f32, full_matrices=False)
    r_avail = int(S.size(-1))
    r_max = max(1, min(int(rank), r_avail))

    r_eff = r_max
    total_energy = S.pow(2).sum(dim=-1, keepdim=True)
    has_energy = total_energy > 1e-12
    if float(min_energy) > 0.0 and bool(has_energy.any().item()):
        target_e = min(1.0, max(0.0, float(min_energy)))
        cum_ratio = S.pow(2).cumsum(dim=-1) / total_energy.clamp_min(1e-12)
        cum_ratio = torch.where(has_energy, cum_ratio, torch.ones_like(cum_ratio))
        worst_head_e = cum_ratio[..., :r_max].amin(dim=tuple(range(cum_ratio.ndim - 1)))
        met = torch.nonzero(worst_head_e >= target_e, as_tuple=False)
        if met.numel() > 0:
            r_eff = max(1, int(met[0].item()) + 1)
        else:
            r_eff = r_max

    if bool(has_energy.any().item()):
        per_head_ret = S[..., :r_eff].pow(2).sum(dim=-1) / total_energy.squeeze(-1).clamp_min(1e-12)
        per_head_ret = torch.where(has_energy.squeeze(-1), per_head_ret, torch.ones_like(per_head_ret))
        energy_retained = float(per_head_ret.mean().item())
    else:
        energy_retained = 1.0

    u_c = U[..., :r_eff].contiguous().cpu()
    s_c = S[..., :r_eff].contiguous().cpu()
    vh_c = Vh[..., :r_eff, :].contiguous().cpu()
    max_abs = max(
        float(u_c.abs().max().item()) if u_c.numel() else 0.0,
        float(s_c.abs().max().item()) if s_c.numel() else 0.0,
        float(vh_c.abs().max().item()) if vh_c.numel() else 0.0,
    )
    store_dtype = torch.float16 if max_abs <= 60000.0 else torch.float32
    return {
        "u": u_c.to(dtype=store_dtype),
        "s": s_c.to(dtype=store_dtype),
        "vh": vh_c.to(dtype=store_dtype),
        "rank": int(r_eff),
        "shape": [int(x) for x in state.shape],
        "energy_retained": float(energy_retained),
    }


def decompress_state_tensor(
    factors: Mapping[str, Any],
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Reconstruct dense 4D DeltaNet state via batched tensor contraction."""
    target_dev = torch.device(device)
    u = factors["u"].to(device=target_dev, dtype=torch.float32)
    s = factors["s"].to(device=target_dev, dtype=torch.float32)
    vh = factors["vh"].to(device=target_dev, dtype=torch.float32)
    dense = torch.einsum("bhdr,bhr,bhrk->bhdk", u, s, vh)
    return dense.to(dtype=dtype)


def interference_blend_states(
    states: Sequence[torch.Tensor],
    weights: Sequence[float],
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Blend cartridge states while canceling anti-aligned destructive interference against primary state."""
    if not states or len(states) != len(weights):
        raise ValueError("states and weights must be non-empty sequences of equal length")
    if len(states) == 1:
        return states[0].detach().float()

    clean_w = [max(0.0, float(w)) for w in weights]
    w_sum = sum(clean_w)
    if w_sum <= 0.0:
        raise ValueError("At least one blend weight must be positive")
    norm_pairs = sorted(
        ((st.detach().float(), w / w_sum) for st, w in zip(states, clean_w) if w > 0.0),
        key=lambda item: item[1],
        reverse=True,
    )
    if len(norm_pairs) == 1:
        return norm_pairs[0][0]

    s0, w0 = norm_pairs[0]
    s0_norm_sq = (s0 * s0).sum(dim=(-2, -1), keepdim=True).clamp_min(eps)
    s0_norm = s0_norm_sq.sqrt()
    acc = float(w0) * s0

    for si, wi in norm_pairs[1:]:
        dot = (si * s0).sum(dim=(-2, -1), keepdim=True)
        si_norm = (si * si).sum(dim=(-2, -1), keepdim=True).clamp_min(eps).sqrt()
        cos_sim = (dot / (s0_norm * si_norm)).clamp(-1.0, 1.0)
        si_par = (dot / s0_norm_sq) * s0
        si_perp = si - si_par
        si_eff = si_perp + torch.relu(cos_sim) * si_par
        acc = acc + float(wi) * si_eff

    return acc


# ---------------------------------------------------------------------------
# Gradient-Compiled Self-Study Neural Cartridges (Stanford Cartridges + DeltaNet)
# ---------------------------------------------------------------------------


def build_self_study_examples(
    documents: Sequence[str],
    *,
    max_examples: int = 256,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Generate programmatic Self-Study (prompt, target) pairs from raw code/docs (zero external LLM)."""
    import random
    import re

    rng = random.Random(int(seed))
    examples: list[tuple[str, str]] = []
    code_def_re = re.compile(r"(?m)^([ \t]*(?:async\s+def|def|class|fn|function)\s+[^\n:]+:?)\n((?:[ \t]+[^\n]+\n?){1,18})")
    md_sec_re = re.compile(r"(?m)^(#{1,3}\s+[^\n]+)\n+([^\n#][^\n]*(?:\n[^\n#][^\n]*){0,10})")
    ident_re = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{4,32})\b")

    for raw_doc in documents:
        doc = str(raw_doc or "").strip()
        if len(doc) < 32:
            continue

        # Short continuations provide supervision before the recurrent gates
        # have attenuated the initial state across a long masked prompt.
        examples.append((doc[:1], doc[1:]))

        # 1. Code signature -> body study
        for m in code_def_re.finditer(doc):
            sig = m.group(1).strip()
            body = m.group(2).rstrip()
            if len(body) >= 16:
                examples.append((f"Complete the exact implementation from the studied workspace:\n{sig}\n", body))

        # 2. Markdown / doc heading -> section content study
        for m in md_sec_re.finditer(doc):
            hdr = m.group(1).strip().lstrip("#").strip()
            sec = m.group(2).strip()
            if hdr and len(sec) >= 24:
                examples.append((f"Question: What does the studied documentation state under '{hdr}'?\nAnswer: ", sec))

        # 3. High-information identifier / fact cloze reconstruction
        lines = [ln.strip() for ln in doc.splitlines() if len(ln.strip()) >= 24]
        for idx, ln in enumerate(lines[:24]):
            cands = [tok for tok in ident_re.findall(ln) if tok.lower() not in {"return", "import", "class", "where", "which", "their", "about", "there"}]
            if not cands:
                continue
            target_term = rng.choice(cands)
            masked = ln.replace(target_term, "[BLANK]", 1)
            follow = f"\n{lines[idx + 1]}" if (idx + 1) < len(lines) else ""
            examples.append(
                (
                    f"Fill in [BLANK] from the studied corpus and continue:\n{masked}\nAnswer: ",
                    f"{target_term}{follow}",
                )
            )

        # 4. Chunked prefix -> continuation study
        words = doc.split()
        step = 64
        for w0 in range(0, max(1, len(words) - 24), step):
            seg = words[w0 : w0 + 96]
            if len(seg) < 16:
                continue
            split_at = max(6, len(seg) // 3)
            p_txt = " ".join(seg[:split_at])
            t_txt = " " + " ".join(seg[split_at:])
            examples.append((f"Continue verbatim from the studied document:\n{p_txt}", t_txt))

    if not examples:
        for raw_doc in documents:
            txt = str(raw_doc or "").strip()
            if txt:
                mid = max(1, len(txt) // 3)
                examples.append((txt[:mid], txt[mid:]))

    rng.shuffle(examples)
    return examples[: max(1, int(max_examples))]


def _encode_ids(tokenizer: Any, text: str, vocab_limit: int) -> list[int]:
    if hasattr(tokenizer, "encode"):
        enc = tokenizer.encode(text)
        raw = list(enc.ids) if hasattr(enc, "ids") else (list(enc["input_ids"]) if isinstance(enc, dict) else list(enc))
    else:
        raw = [int(b) for b in text.encode("utf-8", errors="ignore")]
    if vocab_limit > 0 and any(not 0 <= int(t) < vocab_limit for t in raw):
        raise ValueError("Tokenizer IDs exceed the Junkie checkpoint vocabulary")
    return [int(t) for t in raw]


def compile_self_study_cartridge(
    model: torch.nn.Module,
    tokenizer: Any,
    documents: Sequence[str],
    *,
    steps: int = 40,
    lr: float = 5.0e-2,
    batch_size: int = 4,
    seq_len: int = 192,
    num_loops: int = 2,
    compress_rank: int = 24,
    preset: str = "self_study",
    sources: Sequence[str] | None = None,
    device: torch.device | str | None = None,
    seed: int = 42,
) -> tuple[Any, dict[str, Any]]:
    """Compile documents into a gradient-optimized `DeltaNetMemoryCartridge` with 100% frozen model weights.

    Optimizes ONLY the compact `[1, H, D_k, D_v]` recurrent DeltaNet state tensors across Prelude,
    Loop Core, and Coda using programmatic Self-Study QA/cloze/continuation tasks and chunked CE,
    achieving zero base-weight forgetting and O(1) inference memory.
    """
    import math
    import random

    from lucid_machines.model.engram_memory import DeltaNetMemoryCartridge

    dev = torch.device(device) if device is not None else next(model.parameters()).device
    if steps < 1 or batch_size < 1 or seq_len < 16 or compress_rank < 0 or not (0 < lr < math.inf):
        raise ValueError("Require positive steps, batch size and LR, seq_len >= 16 and nonnegative rank")
    if not 1 <= num_loops <= model.config.max_loops:
        raise ValueError("Requested loop count is outside the checkpoint's supported range")


    vocab_lim = int(getattr(model, "vocab_size", 0) or 0)
    pairs = build_self_study_examples(documents, max_examples=max(32, int(steps) * int(batch_size) * 2), seed=seed)
    if not pairs:
        raise ValueError("No non-empty documents provided for Self-Study Cartridge compilation")

    # Tokenize into (input_ids [L], target_ids [L]) with prompt positions masked to -100
    encoded_samples: list[tuple[list[int], list[int]]] = []
    total_tokens = 0
    max_l = max(16, int(seq_len))
    for p_txt, t_txt in pairs:
        p_ids = _encode_ids(tokenizer, p_txt, vocab_lim)
        t_ids = _encode_ids(tokenizer, t_txt, vocab_lim)
        if not t_ids:
            continue
        p_keep = p_ids[-(max_l // 2) :] if p_ids else [1]
        t_keep = t_ids[: max(4, max_l - len(p_keep))]
        full = p_keep + t_keep
        if len(full) < 3:
            continue
        inp = full[:-1]
        tgt = [-100] * max(0, len(p_keep) - 1) + full[max(1, len(p_keep)) :]
        if len(tgt) < len(inp):
            tgt = [-100] * (len(inp) - len(tgt)) + tgt
        elif len(tgt) > len(inp):
            tgt = tgt[: len(inp)]
        if any(y != -100 for y in tgt):
            encoded_samples.append((inp, tgt))
            total_tokens += len(full)

    if not encoded_samples:
        raise ValueError("Failed to tokenize valid Self-Study supervision spans from documents")

    num_heads = int(getattr(model, "num_heads", getattr(getattr(model, "config", None), "num_heads", 8)))
    hidden_dim = int(getattr(model, "hidden_dim", getattr(getattr(model, "config", None), "hidden_dim", 512)))
    head_dim = int(getattr(model, "head_dim", getattr(getattr(model, "config", None), "head_dim", hidden_dim // max(1, num_heads))))

    cart = DeltaNetMemoryCartridge(
        preset=str(preset),
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        head_dim=head_dim,
        tokens_ingested=total_tokens,
        sources=list(sources or []),
    )

    # Freeze 100% of model weights (restore exact requires_grad flags & train/eval state on exit)
    modes = [(module, module.training) for module in model.modules()]
    orig_req_grad = {name: p.requires_grad for name, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    try:
        # 1. Passive warm-start pass over initial samples to seed natural recurrent geometry
        with torch.no_grad():
            warm_inp = torch.tensor([encoded_samples[0][0]], dtype=torch.long, device=dev)
            model(
                warm_inp,
                num_loops=max(1, int(num_loops)),
                return_dict=True,
                update_stats=False,
                memory_cartridge=cart,
                update_cartridge=True,
                skip_halt_metrics=True,
            )

        # 2. Materialize trainable FP32 leaf state tensors across Prelude, Loop Core, and recurrent Coda blocks
        trainable_states: list[torch.Tensor] = []
        sections = [
            ("prelude", len(getattr(model, "prelude", []))),
            ("loop_core", len(getattr(model, "loop_core", []))),
            ("coda", len(getattr(model, "coda", []))),
        ]
        for sec_name, n_blks in sections:
            blks = getattr(model, sec_name, [])
            for idx in range(n_blks):
                if sec_name == "coda" and idx < len(blks):
                    if float(getattr(blks[idx].attn, "sdpa_blend_alpha", 0.0)) >= 1.0:
                        continue
                key = cart._key(sec_name, idx)
                init_t = cart.states.get(key)
                if init_t is not None:
                    leaf = init_t.detach().to(device=dev, dtype=torch.float32).clone().requires_grad_(True)
                else:
                    leaf = torch.zeros((1, num_heads, head_dim, head_dim), device=dev, dtype=torch.float32, requires_grad=True)
                cart.states[key] = leaf
                trainable_states.append(leaf)

        def _collate_batch(batch_rows: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
            b_max = max(len(r[0]) for r in batch_rows)
            x_t = torch.zeros((len(batch_rows), b_max), dtype=torch.long, device=dev)
            y_t = torch.full((len(batch_rows), b_max), -100, dtype=torch.long, device=dev)
            for r_i, (inp_r, tgt_r) in enumerate(batch_rows):
                x_t[r_i, : len(inp_r)] = torch.tensor(inp_r, dtype=torch.long, device=dev)
                y_t[r_i, : len(tgt_r)] = torch.tensor(tgt_r, dtype=torch.long, device=dev)
            return x_t, y_t

        eval_subset = encoded_samples[: min(8, len(encoded_samples))]
        x_eval, y_eval = _collate_batch(eval_subset)

        def study_loss(x, y, cartridge):
            return model(
                x, targets=y, num_loops=max(1, int(num_loops)), return_dict=True,
                update_stats=False, memory_cartridge=cartridge, update_cartridge=False,
                use_chunked_ce=True, ce_chunk_size=512, skip_halt_metrics=True,
            ).lm_loss

        with torch.no_grad():
            no_cart_loss = float(study_loss(x_eval, y_eval, None).item())
            init_cart_loss = float(study_loss(x_eval, y_eval, cart).item())

        opt = torch.optim.AdamW(trainable_states, lr=float(lr), weight_decay=1e-4)
        n_steps = max(1, int(steps))
        bs = max(1, min(int(batch_size), len(encoded_samples)))
        rng = random.Random(int(seed) + 17)

        for step_idx in range(1, n_steps + 1):
            prog = float(step_idx - 1) / float(max(1, n_steps - 1))
            cur_lr = float(lr) * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            batch_rows = [encoded_samples[(step_idx * bs + j) % len(encoded_samples)] for j in range(bs)]
            if len(encoded_samples) > bs and step_idx > 1:
                batch_rows = rng.sample(encoded_samples, bs)
            xb, yb = _collate_batch(batch_rows)

            opt.zero_grad(set_to_none=True)
            loss = study_loss(xb, yb, cart)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_states, 1.0)
            opt.step()



        # Detach back to compact CPU FP16/FP32 storage (and optionally SVD-compress)
        for key in list(cart.states.keys()):
            sec_k, idx_k = key.rsplit(".", 1)
            cart.set_state(sec_k, int(idx_k), cart.states[key].detach())

        comp_stats: dict[str, float] = {}
        if int(compress_rank) > 0:
            comp_stats = cart.compress_low_rank(rank=int(compress_rank))
        with torch.no_grad():
            final_cart_loss = float(study_loss(x_eval, y_eval, cart).item())

    finally:
        for name, p in model.named_parameters():
            p.requires_grad_(orig_req_grad.get(name, True))
        for module, was_training in modes:
            module.training = was_training

    telemetry = {
        "num_documents": len(documents),
        "self_study_examples": len(encoded_samples),
        "steps": int(n_steps),
        "lr": float(lr),
        "no_cartridge_loss": round(no_cart_loss, 5),
        "passive_warm_start_loss": round(init_cart_loss, 5),
        "compiled_cartridge_loss": round(final_cart_loss, 5),
        "loss_delta_vs_no_cartridge": round(final_cart_loss - no_cart_loss, 5),
        "cartridge_bytes": int(cart.size_bytes()),
        "cartridge_kb": round(float(cart.size_bytes()) / 1024.0, 2),
        "compression": comp_stats,
    }
    return cart, telemetry

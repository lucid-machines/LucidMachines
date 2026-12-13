"""Fused Triton GPU N-Gram SplitMix64 Hash Table Kernel & Lookup for HashEngramMemory.

Replaces Python-loop transformer forward passes during Tier 1 Hash Engram indexing with a
single lock-free Triton open-addressed hash kernel (``tl.atomic_cas`` + ``tl.atomic_add``)
that indexes multi-billion-token shards at memory-bandwidth speed on Blackwell/Ada/Hopper GPUs,
with bit-identical vectorized PyTorch CPU/CUDA fallback.
"""

from __future__ import annotations

from typing import Sequence

import torch

from .dispatcher import is_triton_available, is_turbo_mode_enabled

# Signed int64 two's-complement equivalents of SplitMix64 constants:
# 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0x9E3779B97F4A7C15
_MIX_C1: int = -0x40A7B892E31B1A47
_MIX_C2: int = -0x6B2FB644EC4EE4AF
_GOLDEN: int = -0x61C8864680B583EB
_MASK34: int = 0x3FFFFFFFF
_MASK37: int = 0x1FFFFFFFFF
_MASK33: int = 0x1FFFFFFFF
_FNV64_OFFSET_U64: int = 14695981039346656037
_FNV64_PRIME_I64: int = 1099511628211
_FNV_SALT_U64: int = 0x517CC1B727220A95
_FNV_CTOK_I64: int = 0x9E3779B9
_FNV_SM_C2: int = -0x6B2FB644ECCEEE15

if is_triton_available():
    import triton
    import triton.language as tl

    _MIX_C1_TL = tl.constexpr(_MIX_C1)
    _MIX_C2_TL = tl.constexpr(_MIX_C2)
    _GOLDEN_TL = tl.constexpr(_GOLDEN)
    _MASK34_TL = tl.constexpr(_MASK34)
    _MASK37_TL = tl.constexpr(_MASK37)
    _MASK33_TL = tl.constexpr(_MASK33)
    _FNV64_PRIME_TL = tl.constexpr(_FNV64_PRIME_I64)
    _FNV_CTOK_TL = tl.constexpr(_FNV_CTOK_I64)
    _FNV_SM_C2_TL = tl.constexpr(_FNV_SM_C2)

    @triton.jit
    def _triton_hash_ngrams_64_fnv_kernel(
        keys_ptr,
        out_ptr,
        init_val,
        m,
        stride_kb,
        stride_kl,
        stride_ob,
        stride_om,
        NGRAM: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        b = tl.program_id(1)
        offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = offs < m
        row_ptr = keys_ptr + b * stride_kb
        h = tl.full([BLOCK_M], init_val, dtype=tl.int64)
        for k in tl.static_range(NGRAM):
            tok = tl.load(row_ptr + (offs + k) * stride_kl, mask=mask, other=0).to(tl.int64) & 0xFFFFFFFF
            h = (h ^ (tok + _FNV_CTOK_TL)) * _FNV64_PRIME_TL
        h = h ^ ((h >> 30) & _MASK34_TL)
        h = h * _MIX_C1_TL
        h = h ^ ((h >> 27) & _MASK37_TL)
        h = h * _FNV_SM_C2_TL
        h = h ^ ((h >> 31) & _MASK33_TL)
        tl.store(out_ptr + b * stride_ob + offs * stride_om, h, mask=mask)

    @triton.jit
    def _triton_fused_engram_ingest_kernel(
        key_tokens_ptr,
        tokens_ptr,
        e_proj_ptr,
        flat_keys_ptr,
        flat_vec_sums_ptr,
        flat_counts_ptr,
        flat_next_tok_ptr,
        n_items,
        table_mask,
        vocab_size,
        R_actual,
        stride_ev,
        stride_fs,
        NGRAM: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_R: tl.constexpr,
        MAX_PROBES: tl.constexpr,
        MAX_COUNT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t_off = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        active = t_off < n_items

        # Deterministic signed int64 SplitMix64 n-gram hash (0 remapped -> 1 sentinel).
        h = tl.full([BLOCK_T], NGRAM, dtype=tl.int64) * _GOLDEN_TL + _GOLDEN_TL
        for k in tl.static_range(NGRAM):
            tok_k = tl.load(key_tokens_ptr + t_off + k, mask=active, other=0).to(tl.int64)
            h = h ^ ((tok_k + _GOLDEN_TL) * _MIX_C1_TL)
            h = h ^ ((h >> 30) & _MASK34_TL)
            h = h * _MIX_C1_TL
        h = h ^ ((h >> 27) & _MASK37_TL)
        h = h * _FNV_SM_C2_TL
        h = h ^ ((h >> 31) & _MASK33_TL)
        keys = tl.where(h == 0, 1, h)

        # Lock-free open-addressed linear probing (inactive lanes perform harmless no-op CAS(0,0)).
        found = tl.zeros([BLOCK_T], dtype=tl.int1)
        best_slot = tl.zeros([BLOCK_T], dtype=tl.int64)
        zero_i64 = tl.zeros([BLOCK_T], dtype=tl.int64)
        for probe in tl.static_range(MAX_PROBES):
            need = active & (~found)
            slot = tl.where(need, (keys + probe) & table_mask, zero_i64)
            cas_val = tl.where(need, keys, zero_i64).to(tl.int64)
            prev = tl.atomic_cas(flat_keys_ptr + slot, zero_i64, cas_val, sem="relaxed")
            matched = need & ((prev == 0) | (prev == keys))
            best_slot = tl.where(matched, slot, best_slot)
            found = found | matched

        old_cnt = tl.atomic_add(flat_counts_ptr + best_slot, 1, mask=found, sem="relaxed")
        next_tok = tl.load(tokens_ptr + t_off + NGRAM, mask=found, other=-1).to(tl.int64)
        valid_next = found & (next_tok >= 0) & (next_tok < vocab_size)
        tl.store(flat_next_tok_ptr + best_slot, next_tok.to(tl.int32), mask=valid_next)

        can_add = valid_next & (old_cnt < MAX_COUNT)
        r_off = tl.arange(0, BLOCK_R)
        mask_2d = can_add[:, None] & (r_off[None, :] < R_actual)
        safe_next = tl.where(valid_next, next_tok, 0)
        e_ptrs = e_proj_ptr + safe_next[:, None] * stride_ev + r_off[None, :]
        e_vals = tl.load(e_ptrs, mask=mask_2d, other=0.0).to(tl.float32)
        dst_ptrs = flat_vec_sums_ptr + best_slot[:, None] * stride_fs + r_off[None, :]
        tl.atomic_add(dst_ptrs, e_vals, mask=mask_2d, sem="relaxed")

    @triton.jit
    def _triton_fused_engram_lookup_kernel(
        input_ids_ptr,
        flat_keys_ptr,
        flat_vecs_ptr,
        out_vecs_ptr,
        hit_counts_ptr,
        T,
        table_mask,
        R_actual,
        stride_ib,
        stride_it,
        stride_fv,
        stride_ov,
        NGRAM: tl.constexpr,
        BLOCK_R: tl.constexpr,
        MAX_PROBES: tl.constexpr,
    ):
        pos_idx = tl.program_id(0)
        b = pos_idx // T
        t = pos_idx % T
        valid_pos = t + 1 >= NGRAM

        h = tl.full([], NGRAM, dtype=tl.int64) * _GOLDEN_TL + _GOLDEN_TL
        start_t = tl.where(valid_pos, t - NGRAM + 1, 0)
        row_ptr = input_ids_ptr + b * stride_ib + start_t * stride_it
        for k in tl.static_range(NGRAM):
            tok_k = tl.load(row_ptr + k * stride_it, mask=valid_pos, other=0).to(tl.int64)
            h = h ^ ((tok_k + _GOLDEN_TL) * _MIX_C1_TL)
            h = h ^ ((h >> 30) & _MASK34_TL)
            h = h * _MIX_C1_TL
        h = h ^ ((h >> 27) & _MASK37_TL)
        h = h * _FNV_SM_C2_TL
        h = h ^ ((h >> 31) & _MASK33_TL)
        key = tl.where(h == 0, 1, h)

        matched_slot = tl.zeros([], dtype=tl.int64)
        hit = tl.zeros([], dtype=tl.int1)
        for probe in tl.static_range(MAX_PROBES):
            need = valid_pos & (~hit)
            slot = tl.where(need, (key + probe) & table_mask, 0)
            stored = tl.load(flat_keys_ptr + slot, mask=need, other=0)
            is_match = need & (stored == key)
            matched_slot = tl.where(is_match, slot, matched_slot)
            hit = hit | is_match

        r_off = tl.arange(0, BLOCK_R)
        r_mask = hit & (r_off < R_actual)
        vec_vals = tl.load(
            flat_vecs_ptr + matched_slot * stride_fv + r_off, mask=r_mask, other=0.0
        ).to(tl.float32)
        prev_out = tl.load(out_vecs_ptr + pos_idx * stride_ov + r_off, mask=r_mask, other=0.0).to(
            tl.float32
        )
        tl.store(out_vecs_ptr + pos_idx * stride_ov + r_off, prev_out + vec_vals, mask=r_mask)
        prev_c = tl.load(hit_counts_ptr + pos_idx, mask=hit, other=0)
        tl.store(hit_counts_ptr + pos_idx, prev_c + 1, mask=hit)

    @triton.jit
    def _triton_fused_engram_topk_kernel(
        key_tokens_ptr,
        tokens_ptr,
        flat_keys_ptr,
        flat_topk_ids_ptr,
        flat_topk_counts_ptr,
        n_items,
        table_mask,
        vocab_size,
        stride_tk,
        NGRAM: tl.constexpr,
        BLOCK_T: tl.constexpr,
        MAX_PROBES: tl.constexpr,
        TOPK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t_off = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        active = t_off < n_items

        h = tl.full([BLOCK_T], NGRAM, dtype=tl.int64) * _GOLDEN_TL + _GOLDEN_TL
        for k in tl.static_range(NGRAM):
            tok_k = tl.load(key_tokens_ptr + t_off + k, mask=active, other=0).to(tl.int64)
            h = h ^ ((tok_k + _GOLDEN_TL) * _MIX_C1_TL)
            h = h ^ ((h >> 30) & _MASK34_TL)
            h = h * _MIX_C1_TL
        h = h ^ ((h >> 27) & _MASK37_TL)
        h = h * _FNV_SM_C2_TL
        h = h ^ ((h >> 31) & _MASK33_TL)
        keys = tl.where(h == 0, 1, h)

        found = tl.zeros([BLOCK_T], dtype=tl.int1)
        best_slot = tl.zeros([BLOCK_T], dtype=tl.int64)
        for probe in tl.static_range(MAX_PROBES):
            need = active & (~found)
            slot = tl.where(need, (keys + probe) & table_mask, 0)
            stored = tl.load(flat_keys_ptr + slot, mask=need, other=0)
            is_match = need & (stored == keys)
            best_slot = tl.where(is_match, slot, best_slot)
            found = found | is_match

        next_tok = tl.load(tokens_ptr + t_off + NGRAM, mask=found, other=-1).to(tl.int32)
        active_tok = found & (next_tok >= 0) & (next_tok < vocab_size)
        done = tl.zeros([BLOCK_T], dtype=tl.int1)
        neg_one = tl.full([BLOCK_T], -1, dtype=tl.int32)
        never_val = tl.full([BLOCK_T], -999, dtype=tl.int32)

        for j in tl.static_range(TOPK):
            need_j = active_tok & (~done)
            ptr_j = flat_topk_ids_ptr + best_slot * stride_tk + j
            cur_j = tl.load(ptr_j, mask=need_j, other=-999)
            matched_j = need_j & (cur_j == next_tok)
            try_claim = need_j & (cur_j == -1)
            cmp_v = tl.where(try_claim, neg_one, never_val)
            new_v = tl.where(try_claim, next_tok, never_val)
            prev_j = tl.atomic_cas(ptr_j, cmp_v, new_v, sem="relaxed")
            claimed_j = try_claim & ((prev_j == -1) | (prev_j == next_tok))
            hit_j = matched_j | claimed_j
            tl.atomic_add(flat_topk_counts_ptr + best_slot * stride_tk + j, 1, mask=hit_j, sem="relaxed")
            done = done | hit_j


def _next_power_of_two(n: int) -> int:
    val = 1
    target = max(1, int(n))
    while val < target:
        val <<= 1
    return val


def compute_ngram_hashes(tokens: torch.Tensor, ngram: int) -> torch.Tensor:
    """Compute bit-identical signed int64 SplitMix64 hashes for sliding ``ngram`` windows.

    Args:
        tokens: 1-D or 2-D integer tensor of token IDs.
        ngram: N-gram width (>= 1).

    Returns:
        ``torch.int64`` tensor of shape ``(..., L - ngram + 1)`` with ``0`` remapped to ``1``.
    """
    n = max(1, int(ngram))
    if tokens.size(-1) < n:
        empty_shape = (*tokens.shape[:-1], 0)
        return torch.empty(empty_shape, dtype=torch.int64, device=tokens.device)

    win_len = tokens.size(-1) - n + 1
    t64 = tokens.to(torch.int64)
    out_shape = (*tokens.shape[:-1], win_len)
    h = torch.full(out_shape, n, dtype=torch.int64, device=tokens.device) * _GOLDEN + _GOLDEN
    for k in range(n):
        tok_k = t64[..., k : k + win_len]
        h = h ^ ((tok_k + _GOLDEN) * _MIX_C1)
        h = h ^ ((h >> 30) & _MASK34)
        h = h * _MIX_C1
    h = h ^ ((h >> 27) & _MASK37)
    h = h * _FNV_SM_C2
    h = h ^ ((h >> 31) & _MASK33)
    return torch.where(h == 0, torch.ones_like(h), h)


def fast_hash_ngrams_64_fnv(keys: torch.Tensor, ngram: int) -> torch.Tensor:
    """Compute bit-identical signed int64 FNV-1a + SplitMix64 hashes for variable-length suffixes.

    Uses a fused Triton GPU kernel on CUDA when Turbo Mode is active, with a bit-identical
    vectorized PyTorch fallback. Supports 1-D ``[L]`` or 2-D ``[B, L]`` token ID tensors.
    """
    n = int(ngram)
    squeeze_out = keys.ndim == 1
    k2d = keys.unsqueeze(0) if squeeze_out else keys
    if k2d.ndim != 2:
        raise ValueError(f"Expected 1-D or 2-D keys tensor, got shape {tuple(keys.shape)}")

    B, L = int(k2d.size(0)), int(k2d.size(1))
    if n <= 0 or L < n or B <= 0:
        empty = torch.empty((B, 0), dtype=torch.int64, device=keys.device)
        return empty.squeeze(0) if squeeze_out else empty

    m = L - n + 1
    u = (_FNV64_OFFSET_U64 ^ ((n * _FNV_SALT_U64) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
    init_val = u - (1 << 64) if u >= (1 << 63) else u

    if is_turbo_mode_enabled() and is_triton_available() and k2d.is_cuda:
        try:
            k_i64 = k2d.to(torch.int64).contiguous()
            out = torch.empty((B, m), dtype=torch.int64, device=k_i64.device)
            BLOCK_M = 256
            grid = (triton.cdiv(m, BLOCK_M), B)
            _triton_hash_ngrams_64_fnv_kernel[grid](
                k_i64,
                out,
                init_val,
                m,
                int(k_i64.stride(0)),
                int(k_i64.stride(1)),
                int(out.stride(0)),
                int(out.stride(1)),
                NGRAM=n,
                BLOCK_M=BLOCK_M,
            )
            return out.squeeze(0) if squeeze_out else out
        except Exception:
            pass

    h = torch.full((B, m), init_val, dtype=torch.int64, device=k2d.device)
    k_u32 = k2d.to(torch.int64) & 0xFFFFFFFF
    for off in range(n):
        h = (h ^ (k_u32[:, off : off + m] + _FNV_CTOK_I64)) * _FNV64_PRIME_I64
    h = h ^ ((h >> 30) & _MASK34)
    h = h * _MIX_C1
    h = h ^ ((h >> 27) & _MASK37)
    h = h * _FNV_SM_C2
    h = h ^ ((h >> 31) & _MASK33)
    return h.squeeze(0) if squeeze_out else h


def _torch_engram_ingest_fallback(
    tokens: torch.Tensor,
    e_proj: torch.Tensor,
    flat_keys: torch.Tensor,
    flat_vec_sums: torch.Tensor,
    flat_counts: torch.Tensor,
    flat_next_tok: torch.Tensor,
    *,
    key_tokens: torch.Tensor | None = None,
    ngram_sizes: Sequence[int] = (2, 3),
    max_probes: int = 4,
    max_count: int = 4096,
) -> dict[str, int]:
    """Vectorized PyTorch reference/fallback mirroring the Triton linear-probe hash kernel."""
    table_size = int(flat_keys.size(0))
    table_mask = table_size - 1
    vocab_size = int(e_proj.size(0))
    n_tok = int(tokens.numel())
    k_src = tokens if key_tokens is None else key_tokens.reshape(-1)
    written = 0

    for n in ngram_sizes:
        n_int = int(n)
        if n_tok <= n_int:
            continue
        n_items = n_tok - n_int
        keys = compute_ngram_hashes(k_src[: n_tok - 1], n_int)  # [n_items]
        next_toks = tokens[n_int : n_int + n_items].to(torch.int64)
        remaining = torch.ones((n_items,), dtype=torch.bool, device=tokens.device)
        best_slots = torch.zeros((n_items,), dtype=torch.int64, device=tokens.device)
        claimed = torch.zeros((n_items,), dtype=torch.bool, device=tokens.device)

        for probe in range(max(1, int(max_probes))):
            if not bool(remaining.any().item()):
                break
            rem_idx = remaining.nonzero(as_tuple=False).squeeze(-1)
            rem_keys = keys[rem_idx]
            slots = (rem_keys + probe) & table_mask

            cur = flat_keys[slots]
            empty_mask = cur == 0
            if bool(empty_mask.any().item()):
                # Deterministic first-writer-wins per empty slot within chunk
                emp_slots = slots[empty_mask]
                emp_keys = rem_keys[empty_mask]
                flat_keys.scatter_(0, emp_slots, emp_keys)
                cur = flat_keys[slots]

            matched = cur == rem_keys
            matched_idx = rem_idx[matched]
            best_slots[matched_idx] = slots[matched]
            claimed[matched_idx] = True
            remaining[matched_idx] = False

        valid = claimed & (next_toks >= 0) & (next_toks < vocab_size)
        if not bool(valid.any().item()):
            continue
        v_slots = best_slots[valid]
        v_next = next_toks[valid]
        prev_counts = flat_counts[v_slots].clone()
        ones = torch.ones((v_slots.size(0),), dtype=torch.int32, device=tokens.device)
        flat_counts.index_add_(0, v_slots, ones)
        flat_next_tok[v_slots] = v_next.to(torch.int32)

        under_cap = prev_counts < int(max_count)
        if bool(under_cap.any().item()):
            c_slots = v_slots[under_cap]
            c_vecs = e_proj[v_next[under_cap]].float()
            flat_vec_sums.index_add_(0, c_slots, c_vecs)
        written += int(v_slots.size(0))

    return {"engrams_indexed": written, "backend": "pytorch_vectorized"}


def _torch_engram_lookup_fallback(
    input_ids: torch.Tensor,
    flat_keys: torch.Tensor,
    flat_vecs: torch.Tensor,
    *,
    ngram_sizes: Sequence[int] = (2, 3),
    max_probes: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized PyTorch open-addressed lookup matching the Triton lookup kernel."""
    B, T = input_ids.shape
    R = int(flat_vecs.size(1))
    table_mask = int(flat_keys.size(0)) - 1
    out_vecs = torch.zeros((B, T, R), dtype=torch.float32, device=input_ids.device)
    hit_counts = torch.zeros((B, T), dtype=torch.int32, device=input_ids.device)

    for n in ngram_sizes:
        n_int = int(n)
        if T < n_int:
            continue
        keys = compute_ngram_hashes(input_ids, n_int)  # [B, T - n + 1]
        matched = torch.zeros_like(keys, dtype=torch.bool)
        matched_slots = torch.zeros_like(keys, dtype=torch.int64)
        for probe in range(max(1, int(max_probes))):
            cand_slots = (keys + probe) & table_mask
            stored = flat_keys[cand_slots]
            hit_here = (~matched) & (stored == keys)
            matched_slots = torch.where(hit_here, cand_slots, matched_slots)
            matched = matched | hit_here

        if bool(matched.any().item()):
            b_idx, w_idx = matched.nonzero(as_tuple=True)
            t_idx = w_idx + (n_int - 1)
            vecs = flat_vecs[matched_slots[b_idx, w_idx]].float()
            out_vecs[b_idx, t_idx] += vecs
            hit_counts[b_idx, t_idx] += 1

    hit_mask = hit_counts > 0
    avg_vecs = torch.where(hit_mask.unsqueeze(-1), out_vecs / hit_counts.clamp_min(1).unsqueeze(-1).float(), 0.0)
    return avg_vecs, hit_mask


def fast_engram_ingest_chunk(
    tokens: torch.Tensor,
    e_proj: torch.Tensor,
    flat_keys: torch.Tensor,
    flat_vec_sums: torch.Tensor,
    flat_counts: torch.Tensor,
    flat_next_tok: torch.Tensor,
    *,
    key_tokens: torch.Tensor | None = None,
    ngram_sizes: Sequence[int] = (2, 3),
    max_probes: int = 4,
    max_count: int = 4096,
) -> dict[str, object]:
    """Index 1-D chunk of token IDs into open-addressed flat hash arrays (Triton on CUDA, PyTorch fallback)."""
    tok_1d = tokens.reshape(-1).contiguous()
    key_1d = tok_1d if key_tokens is None else key_tokens.reshape(-1).contiguous()
    if int(key_1d.numel()) != int(tok_1d.numel()):
        raise ValueError(f"key_tokens length ({key_1d.numel()}) must match tokens ({tok_1d.numel()})")
    table_size = int(flat_keys.size(0))
    if table_size <= 0 or (table_size & (table_size - 1)) != 0:
        raise ValueError(f"flat_keys length must be a positive power of two, got {table_size}")

    use_triton = (
        is_turbo_mode_enabled()
        and is_triton_available()
        and tok_1d.is_cuda
        and key_1d.is_cuda
        and e_proj.is_cuda
        and flat_keys.is_cuda
        and flat_vec_sums.is_cuda
        and flat_counts.is_cuda
        and flat_next_tok.is_cuda
    )
    if use_triton:
        try:
            n_tok = int(tok_1d.numel())
            R_actual = int(e_proj.size(1))
            BLOCK_T = 64
            BLOCK_R = _next_power_of_two(R_actual)
            written = 0
            e_proj_c = e_proj.contiguous()
            table_mask = table_size - 1
            vocab_size = int(e_proj_c.size(0))
            stride_ev = int(e_proj_c.stride(0))
            stride_fs = int(flat_vec_sums.stride(0))
            for n in ngram_sizes:
                n_int = int(n)
                if n_tok <= n_int:
                    continue
                n_items = n_tok - n_int
                grid = (triton.cdiv(n_items, BLOCK_T),)
                _triton_fused_engram_ingest_kernel[grid](
                    key_1d,
                    tok_1d,
                    e_proj_c,
                    flat_keys,
                    flat_vec_sums,
                    flat_counts,
                    flat_next_tok,
                    n_items,
                    table_mask,
                    vocab_size,
                    R_actual,
                    stride_ev,
                    stride_fs,
                    NGRAM=n_int,
                    BLOCK_T=BLOCK_T,
                    BLOCK_R=BLOCK_R,
                    MAX_PROBES=max(1, int(max_probes)),
                    MAX_COUNT=max(1, int(max_count)),
                )
                written += n_items
            return {"engrams_indexed": written, "backend": "triton"}
        except Exception:
            pass

    return _torch_engram_ingest_fallback(
        tok_1d,
        e_proj,
        flat_keys,
        flat_vec_sums,
        flat_counts,
        flat_next_tok,
        key_tokens=key_1d,
        ngram_sizes=ngram_sizes,
        max_probes=max_probes,
        max_count=max_count,
    )


def fast_engram_lookup_batch(
    input_ids: torch.Tensor,
    flat_keys: torch.Tensor,
    flat_vecs: torch.Tensor,
    *,
    ngram_sizes: Sequence[int] = (2, 3),
    max_probes: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lookup O(1) n-gram engrams in GPU-resident flat hash tables (Triton on CUDA, PyTorch fallback)."""
    B, T = input_ids.shape
    R_actual = int(flat_vecs.size(1))
    table_size = int(flat_keys.size(0))
    if table_size <= 0 or (table_size & (table_size - 1)) != 0:
        raise ValueError(f"flat_keys length must be a positive power of two, got {table_size}")

    use_triton = (
        is_turbo_mode_enabled()
        and is_triton_available()
        and input_ids.is_cuda
        and flat_keys.is_cuda
        and flat_vecs.is_cuda
        and (B * T) > 0
    )
    if use_triton:
        try:
            out_vecs = torch.zeros((B, T, R_actual), dtype=torch.float32, device=input_ids.device)
            hit_counts = torch.zeros((B, T), dtype=torch.int32, device=input_ids.device)
            BLOCK_R = _next_power_of_two(R_actual)
            table_mask = table_size - 1
            stride_ib = int(input_ids.stride(0))
            stride_it = int(input_ids.stride(1))
            stride_fv = int(flat_vecs.stride(0))
            stride_ov = int(out_vecs.stride(1))
            grid = (B * T,)
            for n in ngram_sizes:
                n_int = int(n)
                if T < n_int:
                    continue
                _triton_fused_engram_lookup_kernel[grid](
                    input_ids,
                    flat_keys,
                    flat_vecs,
                    out_vecs,
                    hit_counts,
                    T,
                    table_mask,
                    R_actual,
                    stride_ib,
                    stride_it,
                    stride_fv,
                    stride_ov,
                    NGRAM=n_int,
                    BLOCK_R=BLOCK_R,
                    MAX_PROBES=max(1, int(max_probes)),
                )
            hit_mask = hit_counts > 0
            avg_vecs = torch.where(
                hit_mask.unsqueeze(-1),
                out_vecs / hit_counts.clamp_min(1).unsqueeze(-1).float(),
                0.0,
            )
            return avg_vecs, hit_mask
        except Exception:
            pass

    return _torch_engram_lookup_fallback(
        input_ids,
        flat_keys,
        flat_vecs,
        ngram_sizes=ngram_sizes,
        max_probes=max_probes,
    )


def _torch_engram_topk_fallback(
    tokens: torch.Tensor,
    flat_keys: torch.Tensor,
    flat_topk_ids: torch.Tensor,
    flat_topk_counts: torch.Tensor,
    *,
    key_tokens: torch.Tensor | None = None,
    vocab_size: int,
    ngram_sizes: Sequence[int] = (2, 3),
    max_probes: int = 4,
) -> dict[str, object]:
    """PyTorch fallback updating top-K next-token IDs & counts on CPU or CUDA."""
    table_mask = int(flat_keys.size(0)) - 1
    n_tok = int(tokens.numel())
    k_src = tokens if key_tokens is None else key_tokens.reshape(-1)
    k_width = int(flat_topk_ids.size(1))
    fk_cpu = flat_keys.detach().cpu().numpy()
    tok_cpu = tokens.detach().cpu().numpy()
    tk_ids_cpu = flat_topk_ids.detach().cpu().numpy()
    tk_cnts_cpu = flat_topk_counts.detach().cpu().numpy()

    updated = 0
    for n in ngram_sizes:
        n_int = int(n)
        if n_tok <= n_int:
            continue
        n_items = n_tok - n_int
        hashes = compute_ngram_hashes(k_src[: n_tok - 1].detach().cpu(), n_int).numpy()
        next_toks = tok_cpu[n_int : n_int + n_items]
        matched = fk_cpu[(hashes + 0) & table_mask] == hashes
        slots = (hashes + 0) & table_mask
        for probe in range(1, max(1, int(max_probes))):
            rem = (~matched).nonzero()[0]
            if rem.size == 0:
                break
            cand = (hashes[rem] + probe) & table_mask
            hit = fk_cpu[cand] == hashes[rem]
            if hit.any():
                h_idx = rem[hit]
                slots[h_idx] = cand[hit]
                matched[h_idx] = True

        valid_idx = (matched & (next_toks >= 0) & (next_toks < int(vocab_size))).nonzero()[0]
        for idx in valid_idx.tolist():
            sl = int(slots[idx])
            nt = int(next_toks[idx])
            row_i = tk_ids_cpu[sl]
            row_c = tk_cnts_cpu[sl]
            hit_pos = -1
            empty_pos = -1
            for j in range(k_width):
                cur_id = int(row_i[j])
                if cur_id == nt:
                    hit_pos = j
                    break
                if cur_id < 0 and empty_pos < 0:
                    empty_pos = j
            if hit_pos >= 0:
                row_c[hit_pos] = int(row_c[hit_pos]) + 1
                updated += 1
            elif empty_pos >= 0:
                row_i[empty_pos] = nt
                row_c[empty_pos] = 1
                updated += 1

    flat_topk_ids.copy_(torch.from_numpy(tk_ids_cpu).to(device=flat_topk_ids.device, dtype=flat_topk_ids.dtype))
    flat_topk_counts.copy_(torch.from_numpy(tk_cnts_cpu).to(device=flat_topk_counts.device, dtype=flat_topk_counts.dtype))
    return {"topk_updated": updated, "backend": "pytorch_vectorized"}


def fast_engram_update_topk_chunk(
    tokens: torch.Tensor,
    flat_keys: torch.Tensor,
    flat_topk_ids: torch.Tensor,
    flat_topk_counts: torch.Tensor,
    *,
    key_tokens: torch.Tensor | None = None,
    vocab_size: int,
    ngram_sizes: Sequence[int] = (2, 3),
    max_probes: int = 4,
) -> dict[str, object]:
    """Track Top-K next-token IDs & counts in GPU flat hash table (Triton on CUDA, PyTorch fallback)."""
    tok_1d = tokens.reshape(-1).contiguous()
    key_1d = tok_1d if key_tokens is None else key_tokens.reshape(-1).contiguous()
    table_size = int(flat_keys.size(0))
    if table_size <= 0 or (table_size & (table_size - 1)) != 0:
        raise ValueError(f"flat_keys length must be a positive power of two, got {table_size}")

    top_k = int(flat_topk_ids.size(1))
    use_triton = (
        is_turbo_mode_enabled()
        and is_triton_available()
        and tok_1d.is_cuda
        and key_1d.is_cuda
        and flat_keys.is_cuda
        and flat_topk_ids.is_cuda
        and flat_topk_counts.is_cuda
        and top_k >= 1
    )
    if use_triton:
        try:
            n_tok = int(tok_1d.numel())
            BLOCK_T = 64
            table_mask = table_size - 1
            stride_tk = int(flat_topk_ids.stride(0))
            updated = 0
            for n in ngram_sizes:
                n_int = int(n)
                if n_tok <= n_int:
                    continue
                n_items = n_tok - n_int
                grid = (triton.cdiv(n_items, BLOCK_T),)
                _triton_fused_engram_topk_kernel[grid](
                    key_1d,
                    tok_1d,
                    flat_keys,
                    flat_topk_ids,
                    flat_topk_counts,
                    n_items,
                    table_mask,
                    int(vocab_size),
                    stride_tk,
                    NGRAM=n_int,
                    BLOCK_T=BLOCK_T,
                    MAX_PROBES=max(1, int(max_probes)),
                    TOPK=top_k,
                )
                updated += n_items
            return {"topk_updated": updated, "backend": "triton"}
        except Exception:
            pass

    return _torch_engram_topk_fallback(
        tok_1d,
        flat_keys,
        flat_topk_ids,
        flat_topk_counts,
        key_tokens=key_1d,
        vocab_size=vocab_size,
        ngram_sizes=ngram_sizes,
        max_probes=max_probes,
    )

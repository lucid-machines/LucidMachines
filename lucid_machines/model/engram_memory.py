"""Three-tier zero-training persistent memory for Junkie v2:
Tier 1: Multi-head n-gram blake2b Hash Engram table (O(1) latent key-value recall).
Tier 2: Compact GLA / Gated DeltaNet recurrent fast-weight Memory Cartridges.
Tier 3: JEV surprise-gated Episodic Latent Bank for inter-loop multi-hop retrieval & Sleep export.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import sqlite3
import struct
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lucid_machines.kernels.fast_engram_hash import (
    compute_ngram_hashes,
    fast_engram_ingest_chunk,
    fast_engram_lookup_batch,
    fast_engram_update_topk_chunk,
)

from .tensor_cartridge import (
    compress_state_tensor,
    decompress_state_tensor,
    interference_blend_states,
)


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fp:
        np.save(fp, arr, allow_pickle=False)
    os.replace(tmp, path)


def _clamp_delta(delta: torch.Tensor, ref: torch.Tensor, max_rel_norm: float) -> torch.Tensor:
    """Bound injected memory residual relative to hidden RMS norm so forward dynamics stay stable."""
    if max_rel_norm <= 0.0:
        return torch.zeros_like(delta)
    ref_norm = (ref.float().pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
    d_norm = (delta.float().pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
    cap = float(max_rel_norm) * ref_norm
    scale = torch.clamp(cap / d_norm, max=1.0).detach()
    return (delta.float() * scale).to(dtype=delta.dtype)


@dataclass
class DeltaNetMemoryCartridge:
    """Compact fast-weight GLA / Gated DeltaNet recurrent state snapshot across all layers."""

    preset: str = ""
    hidden_dim: int = 0
    num_heads: int = 0
    head_dim: int = 0
    tokens_ingested: int = 0
    use_delta_rule: bool = True
    sources: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=_now_iso)
    states: dict[str, torch.Tensor] = field(default_factory=dict)
    compressed_states: dict[str, dict[str, Any]] = field(default_factory=dict)
    compression_rank: int = 0

    @staticmethod
    def _key(section: str, idx: int) -> str:
        return f"{section}.{int(idx)}"

    def _resolve_dense_state(
        self,
        key: str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Optional[torch.Tensor]:
        raw = self.states.get(key)
        if raw is not None:
            return raw.to(device=device, dtype=dtype)
        comp = self.compressed_states.get(key)
        if comp is not None:
            return decompress_state_tensor(comp, device=device, dtype=dtype)
        return None

    def get_state(
        self,
        section: str,
        idx: int,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        t = self._resolve_dense_state(self._key(section, idx), device=device, dtype=dtype)
        if t is None:
            return None
        if t.size(0) == 1 and batch_size > 1:
            t = t.expand(batch_size, -1, -1, -1).contiguous()
        elif t.size(0) != batch_size:
            t = t[:1].expand(batch_size, -1, -1, -1).contiguous()
        return t

    def set_state(self, section: str, idx: int, state: Optional[torch.Tensor]) -> None:
        if state is None:
            return
        s = state.detach()
        if not bool(torch.isfinite(s).all().item()):
            return
        if s.size(0) > 1:
            s = s.float().mean(dim=0, keepdim=True)
        else:
            s = s[:1]
        max_abs = float(s.abs().max().item()) if s.numel() > 0 else 0.0
        store_dtype = torch.float16 if max_abs <= 60000.0 else torch.float32
        k = self._key(section, idx)
        self.compressed_states.pop(k, None)
        self.states[k] = s.to(device="cpu", dtype=store_dtype).contiguous()

    def compress_low_rank(self, rank: int = 24, *, min_energy: float = 0.0) -> dict[str, float]:
        """Factor 4D DeltaNet state tensors into low-rank SVD representations."""
        if self.compressed_states:
            self.decompress_all()
        before_bytes = self.size_bytes()
        energies: list[float] = []
        compressed_layers = 0
        for key in list(self.states.keys()):
            tensor = self.states[key]
            if tensor.ndim != 4:
                continue
            factors = compress_state_tensor(tensor, rank=int(rank), min_energy=float(min_energy))
            self.compressed_states[key] = factors
            del self.states[key]
            energies.append(float(factors.get("energy_retained", 1.0)))
            compressed_layers += 1
        if compressed_layers > 0:
            self.compression_rank = int(rank)
        after_bytes = self.size_bytes()
        ratio = (float(before_bytes) / float(after_bytes)) if after_bytes > 0 else 1.0
        mean_energy = (sum(energies) / float(len(energies))) if energies else 1.0
        return {
            "before_bytes": float(before_bytes),
            "after_bytes": float(after_bytes),
            "compression_ratio": float(ratio),
            "mean_energy_retained": float(mean_energy),
            "compressed_layers": float(compressed_layers),
        }

    def decompress_all(self) -> None:
        """Reconstruct compressed factors back into dense state tensors."""
        for key in list(self.compressed_states.keys()):
            comp = self.compressed_states.pop(key)
            self.states[key] = decompress_state_tensor(comp, device="cpu", dtype=torch.float16).contiguous()
        self.compression_rank = 0

    def size_bytes(self) -> int:
        dense_b = sum(int(t.numel()) * int(t.element_size()) for t in self.states.values())
        comp_b = sum(
            int(v.numel()) * int(v.element_size())
            for factors in self.compressed_states.values()
            for v in factors.values()
            if torch.is_tensor(v)
        )
        return dense_b + comp_b

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        payload = {
            "preset": self.preset,
            "hidden_dim": int(self.hidden_dim),
            "num_heads": int(self.num_heads),
            "head_dim": int(self.head_dim),
            "tokens_ingested": int(self.tokens_ingested),
            "use_delta_rule": bool(self.use_delta_rule),
            "sources": list(self.sources),
            "created_at": self.created_at,
            "states": self.states,
            "compressed_states": self.compressed_states,
            "compression_rank": int(self.compression_rank),
        }
        torch.save(payload, tmp)
        os.replace(tmp, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "DeltaNetMemoryCartridge":
        raw = torch.load(Path(path), map_location="cpu", weights_only=False)
        comp_loaded: dict[str, dict[str, Any]] = {}
        for k, factors in (raw.get("compressed_states") or {}).items():
            if not isinstance(factors, dict):
                continue
            comp_loaded[str(k)] = {
                str(fk): (fv.detach().cpu() if torch.is_tensor(fv) else fv)
                for fk, fv in factors.items()
            }
        return cls(
            preset=str(raw.get("preset", "")),
            hidden_dim=int(raw.get("hidden_dim", 0)),
            num_heads=int(raw.get("num_heads", 0)),
            head_dim=int(raw.get("head_dim", 0)),
            tokens_ingested=int(raw.get("tokens_ingested", 0)),
            use_delta_rule=bool(raw.get("use_delta_rule", True)),
            sources=[str(s) for s in raw.get("sources", [])],
            created_at=str(raw.get("created_at", _now_iso())),
            states={str(k): v.detach().cpu() for k, v in (raw.get("states") or {}).items()},
            compressed_states=comp_loaded,
            compression_rank=int(raw.get("compression_rank", 0)),
        )

    @classmethod
    def blend(
        cls,
        cartridges: Sequence["DeltaNetMemoryCartridge"],
        weights: Optional[Sequence[float]] = None,
        *,
        mode: str = "interference",
    ) -> "DeltaNetMemoryCartridge":
        if not cartridges:
            raise ValueError("Need at least one cartridge to blend")
        mode_norm = str(mode or "interference").lower()
        if mode_norm not in {"interference", "linear"}:
            raise ValueError(f"Unsupported cartridge blend mode: {mode!r}")
        w_list = [1.0] * len(cartridges) if weights is None else [max(0.0, float(w)) for w in weights]
        if len(w_list) != len(cartridges):
            raise ValueError("weights length must match cartridges length")
        w_sum = sum(w_list)
        if w_sum <= 0.0:
            raise ValueError("At least one cartridge blend weight must be positive")
        norm_w = [w / w_sum for w in w_list]

        all_keys: set[str] = set()
        for c in cartridges:
            all_keys.update(c.states.keys())
            all_keys.update(c.compressed_states.keys())

        ref = cartridges[0]
        blended = cls(
            preset=ref.preset,
            hidden_dim=ref.hidden_dim,
            num_heads=ref.num_heads,
            head_dim=ref.head_dim,
            tokens_ingested=sum(c.tokens_ingested for c in cartridges),
            use_delta_rule=all(c.use_delta_rule for c in cartridges),
            sources=sorted({s for c in cartridges for s in c.sources}),
        )
        for key in sorted(all_keys):
            present_states: list[torch.Tensor] = []
            present_weights: list[float] = []
            for c, w in zip(cartridges, norm_w):
                if w <= 0.0:
                    continue
                st = c._resolve_dense_state(key, device="cpu", dtype=torch.float32)
                if st is None:
                    continue
                present_states.append(st)
                present_weights.append(float(w))
            if not present_states:
                continue
            active_w = sum(present_weights)
            rel_weights = [pw / active_w for pw in present_weights]
            if mode_norm == "interference":
                merged = interference_blend_states(present_states, rel_weights)
            else:
                merged = torch.zeros_like(present_states[0], dtype=torch.float32)
                for st, rw in zip(present_states, rel_weights):
                    merged = merged + float(rw) * st
            section, idx_s = key.rsplit(".", 1)
            blended.set_state(section, int(idx_s), merged)
        return blended


def build_canonical_token_map(tokenizer: Any, vocab_size: int) -> np.ndarray:
    """Map vocabulary IDs sharing whitespace/case-normalized surface text to one canonical ID."""
    v = max(1, int(vocab_size))
    cmap = np.arange(v, dtype=np.int32)
    first_by_norm: dict[str, int] = {}
    id_to_tok = getattr(tokenizer, "id_to_token", None)
    decode_fn = getattr(tokenizer, "decode", None)

    for tid in range(v):
        piece = ""
        if callable(id_to_tok):
            try:
                raw = id_to_tok(tid)
                piece = "" if raw is None else str(raw)
            except Exception:
                piece = ""
        if not piece and callable(decode_fn):
            try:
                piece = str(decode_fn([tid]))
            except Exception:
                piece = ""
        norm = piece.replace("Ġ", " ").replace("▁", " ").strip().lower()
        if not norm or (norm.startswith("<") and norm.endswith(">")) or (norm.startswith("[") and norm.endswith("]")):
            continue
        prev = first_by_norm.get(norm)
        if prev is None:
            first_by_norm[norm] = tid
        else:
            cmap[tid] = prev
    return cmap


class MemoryResidualGate(nn.Module):
    """Zero-initialized learnable gate for smooth fusion of non-parametric engram residuals."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        mid = max(16, min(128, hidden_dim // 4))
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, mid),
            nn.SiLU(),
            nn.Linear(mid, 1),
        )
        self.out_scale = nn.Parameter(torch.zeros(1))
        with torch.no_grad():
            nn.init.eye_(self.proj.weight)
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.constant_(self.gate[-1].bias, -2.0)

    def forward(self, h: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        h_f = h.float()
        m_f = self.proj(mem.to(dtype=self.proj.weight.dtype, device=self.proj.weight.device)).float()
        g_in = torch.cat([h_f, m_f], dim=-1).to(dtype=self.gate[0].weight.dtype)
        alpha = torch.sigmoid(self.gate(g_in)) * torch.tanh(self.out_scale).float()
        return (alpha.to(dtype=h.dtype) * m_f.to(dtype=h.dtype))


@dataclass
class EpisodicRecord:
    """Single surprise-gated episodic latent entry in Tier 3 memory."""

    entry_id: int
    content_hash: str
    token_ids: list[int]
    text_preview: str
    surprise: float
    recall_count: int = 0
    verified: bool = False
    lesson_kind: str = "fact"
    source: str = ""
    created_at: float = field(default_factory=time.time)


class HashEngramMemory:
    """Unified Tier 1 Hash Engram table + Tier 3 JEV Surprise-Gated Episodic Latent Bank."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        rank: int = 64,
        ngram_sizes: tuple[int, ...] = (2, 3),
        max_engrams: int = 250_000,
        max_episodic: int = 50_000,
        flat_table_size: int = 0,
        flat_normalized: bool = False,
        min_flat_purity: float = 0.0,
        min_flat_count: int = 1,
        write_surprise_threshold: float = 0.10,
        recall_surprise_threshold: float = 0.08,
        seed: int = 2026,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.rank = max(4, min(int(rank), self.hidden_dim))
        self.ngram_sizes = tuple(sorted({max(1, int(n)) for n in ngram_sizes}))
        self.max_engrams = max(64, int(max_engrams))
        self.max_episodic = max(16, int(max_episodic))
        self.flat_table_size = max(0, int(flat_table_size))
        self.flat_normalized = bool(flat_normalized)
        self.min_flat_purity = float(min_flat_purity)
        self.min_flat_count = max(1, int(min_flat_count))
        self.write_surprise_threshold = float(write_surprise_threshold)
        self.recall_surprise_threshold = float(recall_surprise_threshold)
        self.seed = int(seed)

        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        raw_proj = torch.randn(self.hidden_dim, self.rank, generator=gen, dtype=torch.float32)
        q_basis, _ = torch.linalg.qr(raw_proj, mode="reduced")
        self.basis: torch.Tensor = q_basis.contiguous()  # [D, R] orthonormal columns

        # Tier 1: N-gram blake2b Hash Engrams
        self._engram_vecs: dict[int, np.ndarray] = {}
        self._engram_counts: dict[int, int] = {}
        self._engram_surprise: dict[int, float] = {}
        self._engram_next_tok: dict[int, int] = {}

        # Tier 1 (Fast GPU Flat Open-Addressed Hash Table via Triton)
        self._flat_keys: Optional[np.ndarray] = None
        self._flat_vecs: Optional[np.ndarray] = None
        self._flat_counts: Optional[np.ndarray] = None
        self._flat_next_tok: Optional[np.ndarray] = None
        self._flat_topk_ids: Optional[np.ndarray] = None
        self._flat_topk_counts: Optional[np.ndarray] = None
        self.flat_topk: int = 0
        if self.flat_table_size > 0:
            self._init_flat_table(self.flat_table_size)

        # Lazy GPU inference cache for zero-copy Tier 1 & Tier 3 lookup
        self._gpu_device: Optional[torch.device] = None
        self._gpu_flat_keys: Optional[torch.Tensor] = None
        self._gpu_flat_vecs: Optional[torch.Tensor] = None
        self._gpu_flat_counts: Optional[torch.Tensor] = None
        self._gpu_flat_next_tok: Optional[torch.Tensor] = None
        self._gpu_flat_topk_ids: Optional[torch.Tensor] = None
        self._gpu_flat_topk_counts: Optional[torch.Tensor] = None
        self._gpu_basis: Optional[torch.Tensor] = None
        self._gpu_vecs_filtered: bool = False
        self._gpu_ep_keys: Optional[torch.Tensor] = None
        self._gpu_ep_vals: Optional[torch.Tensor] = None
        self._canonical_map: Optional[np.ndarray] = None
        self._gpu_canonical_map: Optional[torch.Tensor] = None

        # Tier 3: JEV Surprise-Gated Episodic Bank
        self._episodic: list[EpisodicRecord] = []
        self._ep_keys_buf: Optional[np.ndarray] = None  # [cap, R] float32
        self._ep_vals_buf: Optional[np.ndarray] = None  # [cap, R] float16
        self._ep_cap: int = 0
        self._ep_keys: Optional[np.ndarray] = None  # [N, R] float32 unit norm
        self._ep_vals: Optional[np.ndarray] = None  # [N, R] float16
        self._ep_hash_to_idx: dict[str, int] = {}
        self._next_entry_id: int = 1
        self.semantic_index: Optional[Any] = None
        self.suffix_memory: Optional[Any] = None

    def attach_semantic_index(self, index: Any) -> None:
        """Attach an optional NVMeDenseSemanticIndex for multi-million passage lookup."""
        self.semantic_index = index

    def attach_suffix_memory(self, suffix_mem: Any) -> None:
        """Attach an optional VariableSuffixMemory for longest-span next-token prediction."""
        self.suffix_memory = suffix_mem

    @staticmethod
    def _next_pow2(n: int) -> int:
        val = 1
        target = max(1, int(n))
        while val < target:
            val <<= 1
        return val

    def _invalidate_gpu_cache(self) -> None:
        self._gpu_device = None
        self._gpu_flat_keys = None
        self._gpu_flat_vecs = None
        self._gpu_flat_counts = None
        self._gpu_flat_next_tok = None
        self._gpu_flat_topk_ids = None
        self._gpu_flat_topk_counts = None
        self._gpu_basis = None
        self._gpu_ep_keys = None
        self._gpu_ep_vals = None
        self._gpu_canonical_map = None

    def set_canonical_token_map(self, cmap: Optional[np.ndarray]) -> None:
        """Attach or clear a vocab canonicalization LUT (int32[V]) for HashEngram keys."""
        if cmap is None:
            self._canonical_map = None
        else:
            arr = np.asarray(cmap, dtype=np.int32).reshape(-1)
            self._canonical_map = arr.copy()
        self._gpu_canonical_map = None

    def _canonicalize_seq(self, tokens: Sequence[int]) -> list[int]:
        cmap = self._canonical_map
        if cmap is None:
            return [int(t) for t in tokens]
        n = int(cmap.shape[0])
        return [int(cmap[t]) if 0 <= int(t) < n else int(t) for t in tokens]

    def _canonicalize_tensor(self, ids: torch.Tensor) -> torch.Tensor:
        if self._canonical_map is None:
            return ids
        if self._gpu_canonical_map is None or self._gpu_canonical_map.device != ids.device:
            self._gpu_canonical_map = torch.from_numpy(self._canonical_map).to(device=ids.device, dtype=torch.int64)
        lut = self._gpu_canonical_map
        n = int(lut.numel())
        ids_i64 = ids.to(torch.int64)
        valid = (ids_i64 >= 0) & (ids_i64 < n)
        safe = torch.where(valid, ids_i64, 0)
        mapped = lut[safe]
        return torch.where(valid, mapped, ids_i64).to(dtype=ids.dtype)

    def _init_flat_table(self, table_size: int) -> int:
        pow2_sz = self._next_pow2(table_size)
        if self._flat_keys is None or int(self._flat_keys.shape[0]) != pow2_sz:
            self._flat_keys = np.zeros((pow2_sz,), dtype=np.int64)
            self._flat_vecs = np.zeros((pow2_sz, self.rank), dtype=np.float16)
            self._flat_counts = np.zeros((pow2_sz,), dtype=np.int32)
            self._flat_next_tok = np.full((pow2_sz,), -1, dtype=np.int32)
            self._flat_topk_ids = None
            self._flat_topk_counts = None
            self.flat_topk = 0
            self.flat_table_size = pow2_sz
            self._invalidate_gpu_cache()
        return pow2_sz

    def _init_flat_topk(self, table_size: int, top_k: int) -> int:
        k = max(1, int(top_k))
        if (
            self._flat_topk_ids is None
            or self._flat_topk_counts is None
            or int(self._flat_topk_ids.shape[0]) != int(table_size)
            or int(self._flat_topk_ids.shape[1]) != k
        ):
            self._flat_topk_ids = np.full((int(table_size), k), -1, dtype=np.int32)
            self._flat_topk_counts = np.zeros((int(table_size), k), dtype=np.uint16)
            self.flat_topk = k
            self._invalidate_gpu_cache()
        return k

    def compact_flat_table(
        self,
        *,
        max_load_factor: float = 0.70,
        min_purity: float = 0.35,
        max_stopword_count: int = 2000,
        max_probes: int = 4,
    ) -> dict[str, Any]:
        """Evict low-purity stopword slots and rehash top-information n-grams to prevent hash saturation."""
        if (
            self._flat_keys is None
            or self._flat_vecs is None
            or self._flat_counts is None
            or self._flat_next_tok is None
        ):
            return {"before": 0, "after": 0, "evicted": 0, "load_factor": 0.0, "mean_purity": 0.0}

        table_size = int(self._flat_keys.shape[0])
        table_mask = table_size - 1
        active_idx = np.flatnonzero(self._flat_keys != 0)
        if active_idx.size == 0:
            return {"before": 0, "after": 0, "evicted": 0, "load_factor": 0.0, "mean_purity": 0.0}

        vecs_f32 = self._flat_vecs[active_idx].astype(np.float32)
        norms = np.linalg.norm(vecs_f32, axis=-1)
        cnts = self._flat_counts[active_idx]

        is_stopword_mush = (cnts >= 3) & (norms < float(min_purity))
        is_hyper_freq = (cnts >= int(max_stopword_count)) & (norms < min(0.85, float(min_purity) + 0.25))
        keep_mask = ~(is_stopword_mush | is_hyper_freq)

        kept_idx = active_idx[keep_mask]
        kept_norms = norms[keep_mask]
        kept_cnts = cnts[keep_mask]

        if kept_idx.size == 0:
            self._flat_keys.fill(0)
            self._flat_vecs.fill(0)
            self._flat_counts.fill(0)
            self._flat_next_tok.fill(-1)
            if self._flat_topk_ids is not None and self._flat_topk_counts is not None:
                self._flat_topk_ids.fill(-1)
                self._flat_topk_counts.fill(0)
            self._invalidate_gpu_cache()
            return {"before": int(active_idx.size), "after": 0, "evicted": int(active_idx.size), "load_factor": 0.0, "mean_purity": 0.0}

        scores = (kept_norms ** 2) * np.log1p(np.minimum(kept_cnts, 512).astype(np.float32))
        order = np.argsort(-scores, kind="mergesort")
        target = max(1, int(table_size * min(0.95, max(0.10, float(max_load_factor)))))
        if order.size > target:
            order = order[:target]

        sel_idx = kept_idx[order]
        sel_keys = self._flat_keys[sel_idx]
        sel_vecs = self._flat_vecs[sel_idx]
        sel_cnts = self._flat_counts[sel_idx]
        sel_next = self._flat_next_tok[sel_idx]

        new_keys = np.zeros((table_size,), dtype=np.int64)
        new_vecs = np.zeros((table_size, self.rank), dtype=np.float16)
        new_counts = np.zeros((table_size,), dtype=np.int32)
        new_next_tok = np.full((table_size,), -1, dtype=np.int32)
        has_tk = self._flat_topk_ids is not None and self._flat_topk_counts is not None
        sel_tk_ids = self._flat_topk_ids[sel_idx] if has_tk and self._flat_topk_ids is not None else None
        sel_tk_cnts = self._flat_topk_counts[sel_idx] if has_tk and self._flat_topk_counts is not None else None
        new_tk_ids = np.full((table_size, self.flat_topk), -1, dtype=np.int32) if has_tk and self.flat_topk > 0 else None
        new_tk_cnts = np.zeros((table_size, self.flat_topk), dtype=np.uint16) if has_tk and self.flat_topk > 0 else None

        placed = np.zeros((sel_keys.size,), dtype=bool)
        for probe in range(max(1, int(max_probes))):
            rem = np.flatnonzero(~placed)
            if rem.size == 0:
                break
            cand_slots = (sel_keys[rem] + probe) & table_mask
            empty = new_keys[cand_slots] == 0
            empty_rem = rem[empty]
            empty_slots = cand_slots[empty]
            if empty_slots.size == 0:
                continue
            _, first_occ = np.unique(empty_slots, return_index=True)
            win_slots = empty_slots[first_occ]
            win_rem = empty_rem[first_occ]
            new_keys[win_slots] = sel_keys[win_rem]
            new_vecs[win_slots] = sel_vecs[win_rem]
            new_counts[win_slots] = sel_cnts[win_rem]
            new_next_tok[win_slots] = sel_next[win_rem]
            if new_tk_ids is not None and new_tk_cnts is not None and sel_tk_ids is not None and sel_tk_cnts is not None:
                new_tk_ids[win_slots] = sel_tk_ids[win_rem]
                new_tk_cnts[win_slots] = sel_tk_cnts[win_rem]
            placed[win_rem] = True

        self._flat_keys = new_keys
        self._flat_vecs = new_vecs
        self._flat_counts = new_counts
        self._flat_next_tok = new_next_tok
        if new_tk_ids is not None and new_tk_cnts is not None:
            self._flat_topk_ids = new_tk_ids
            self._flat_topk_counts = new_tk_cnts
        self._invalidate_gpu_cache()

        after_slots = int((new_keys != 0).sum())
        return {
            "before": int(active_idx.size),
            "after": after_slots,
            "evicted": int(active_idx.size - after_slots),
            "load_factor": round(float(after_slots) / float(table_size), 4),
            "mean_purity": round(float(kept_norms[order].mean()) if order.size > 0 else 0.0, 4),
        }

    @staticmethod
    def _hash_ngram(tokens: Sequence[int], n: int) -> int:
        payload = struct.pack(f"<{len(tokens) + 1}I", int(n), *(int(t) & 0xFFFFFFFF for t in tokens))
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        return int.from_bytes(digest, byteorder="little", signed=False)

    @staticmethod
    def _content_hash(tokens: Sequence[int]) -> str:
        arr = np.asarray([int(t) & 0xFFFFFFFF for t in tokens], dtype=np.uint32)
        return hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()

    def compress(self, h: torch.Tensor) -> np.ndarray:
        h_cpu = h.detach().float().cpu()
        proj = torch.matmul(h_cpu, self.basis)
        return proj.float().numpy().astype(np.float16, copy=False)

    def decompress(self, comp: np.ndarray, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        t = torch.from_numpy(np.asarray(comp, dtype=np.float32)).float()
        full = torch.matmul(t, self.basis.t())
        return full.to(device=device, dtype=dtype)

    def _evict_if_needed(self) -> None:
        if len(self._engram_vecs) <= self.max_engrams:
            return
        drop_n = max(1, len(self._engram_vecs) - self.max_engrams + self.max_engrams // 10)
        scored = sorted(
            self._engram_vecs.keys(),
            key=lambda k: float(self._engram_counts.get(k, 1)) * (1.0 + float(self._engram_surprise.get(k, 0.0))),
        )
        for k in scored[:drop_n]:
            self._engram_vecs.pop(k, None)
            self._engram_counts.pop(k, None)
            self._engram_surprise.pop(k, None)
            self._engram_next_tok.pop(k, None)

    def _write_engram(self, key: int, vec_f16: np.ndarray, surprise: float, next_tok: int = -1) -> None:
        prev = self._engram_vecs.get(key)
        if prev is None:
            self._engram_vecs[key] = np.array(vec_f16, dtype=np.float16, copy=True)
            self._engram_counts[key] = 1
            self._engram_surprise[key] = float(surprise)
            if next_tok >= 0:
                self._engram_next_tok[key] = int(next_tok)
            self._evict_if_needed()
            return
        cnt = self._engram_counts.get(key, 1) + 1
        alpha = 1.0 / float(min(cnt, 16))
        blended = ((1.0 - alpha) * prev.astype(np.float32) + alpha * vec_f16.astype(np.float32)).astype(np.float16)
        self._engram_vecs[key] = blended
        self._engram_counts[key] = cnt
        self._engram_surprise[key] = 0.9 * float(self._engram_surprise.get(key, surprise)) + 0.1 * float(surprise)
        if next_tok >= 0:
            self._engram_next_tok[key] = int(next_tok)

    def record_episodic(
        self,
        *,
        key_comp: np.ndarray,
        val_comp: np.ndarray,
        token_ids: Sequence[int],
        surprise: float,
        verified: bool = False,
        lesson_kind: str = "fact",
        source: str = "",
        text_preview: str = "",
    ) -> EpisodicRecord:
        k_f32 = np.asarray(key_comp, dtype=np.float32).reshape(self.rank)
        k_norm = float(np.linalg.norm(k_f32))
        if k_norm > 1e-8:
            k_f32 = k_f32 / k_norm
        v_f16 = np.asarray(val_comp, dtype=np.float16).reshape(self.rank)

        c_hash = self._content_hash(token_ids)
        existing_idx = self._ep_hash_to_idx.get(c_hash)
        if existing_idx is not None:
            rec = self._episodic[existing_idx]
            rec.surprise = max(rec.surprise, float(surprise))
            rec.verified = rec.verified or bool(verified)
            if verified and lesson_kind != "fact":
                rec.lesson_kind = lesson_kind
            if text_preview and not rec.text_preview:
                rec.text_preview = text_preview[:400]
            assert self._ep_keys is not None and self._ep_vals is not None
            self._ep_keys[existing_idx] = k_f32
            self._ep_vals[existing_idx] = v_f16
            return rec

        rec = EpisodicRecord(
            entry_id=self._next_entry_id,
            content_hash=c_hash,
            token_ids=[int(t) for t in token_ids],
            text_preview=text_preview[:400],
            surprise=float(surprise),
            recall_count=0,
            verified=bool(verified),
            lesson_kind=str(lesson_kind),
            source=str(source),
        )
        self._next_entry_id += 1
        idx = len(self._episodic)
        self._episodic.append(rec)
        self._ep_hash_to_idx[c_hash] = idx

        n_new = idx + 1
        if self._ep_keys_buf is None or self._ep_vals_buf is None or n_new > self._ep_cap:
            new_cap = max(64, self._ep_cap * 2 if self._ep_cap > 0 else 64, n_new)
            new_k = np.empty((new_cap, self.rank), dtype=np.float32)
            new_v = np.empty((new_cap, self.rank), dtype=np.float16)
            if idx > 0 and self._ep_keys_buf is not None and self._ep_vals_buf is not None:
                new_k[:idx] = self._ep_keys_buf[:idx]
                new_v[:idx] = self._ep_vals_buf[:idx]
            self._ep_keys_buf = new_k
            self._ep_vals_buf = new_v
            self._ep_cap = new_cap
        self._ep_keys_buf[idx] = k_f32
        self._ep_vals_buf[idx] = v_f16
        self._ep_keys = self._ep_keys_buf[:n_new]
        self._ep_vals = self._ep_vals_buf[:n_new]
        self._evict_episodic_if_needed()
        return rec

    def _evict_episodic_if_needed(self) -> None:
        n_cur = len(self._episodic)
        if n_cur <= self.max_episodic or self._ep_keys_buf is None or self._ep_vals_buf is None:
            return
        unverified_idx = [i for i, r in enumerate(self._episodic) if not r.verified]
        if not unverified_idx:
            return
        drop_n = min(
            len(unverified_idx),
            max(1, n_cur - self.max_episodic + self.max_episodic // 10),
        )
        unverified_idx.sort(
            key=lambda i: float(self._episodic[i].recall_count) * 2.0 + float(self._episodic[i].surprise)
        )
        drop_set = set(unverified_idx[:drop_n])
        keep_idx = [i for i in range(n_cur) if i not in drop_set]
        self._episodic = [self._episodic[i] for i in keep_idx]
        self._ep_hash_to_idx = {r.content_hash: new_i for new_i, r in enumerate(self._episodic)}
        n_keep = len(keep_idx)
        if n_keep > 0:
            self._ep_keys_buf[:n_keep] = self._ep_keys_buf[keep_idx]
            self._ep_vals_buf[:n_keep] = self._ep_vals_buf[keep_idx]
            self._ep_keys = self._ep_keys_buf[:n_keep]
            self._ep_vals = self._ep_vals_buf[:n_keep]
        else:
            self._ep_keys = None
            self._ep_vals = None

    @staticmethod
    @contextlib.contextmanager
    def _delta_rule_context(model: Any, enable: bool):
        touched: list[tuple[Any, bool]] = []
        was_training = bool(model.training)
        model.eval()
        try:
            if enable:
                for blk in (*model.prelude, *model.loop_core, *model.coda):
                    gla = getattr(getattr(blk, "attn", None), "gla", None)
                    if gla is not None and hasattr(gla, "use_delta_rule"):
                        touched.append((gla, bool(gla.use_delta_rule)))
                        gla.use_delta_rule = True
            yield
        finally:
            for gla, prev in touched:
                gla.use_delta_rule = prev
            model.train(was_training)

    @torch.no_grad()
    def ingest_tokens(
        self,
        model: Any,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        chunk_size: int = 256,
        batch_size: int = 1,
        num_loops: int = 2,
        cartridge: Optional[DeltaNetMemoryCartridge] = None,
        use_delta_rule: bool = True,
        source: str = "stream",
        text_decoder: Optional[Callable[[list[int]], str]] = None,
        force_episodic: bool = False,
        dynamic_tokenizer: Optional[Any] = None,
        compress_mode: str = "order_pool",
    ) -> dict[str, Any]:
        """Ingest a token sequence in batched no-grad forward passes across all three memory tiers."""
        if torch.is_tensor(token_ids):
            toks = [int(t) for t in token_ids.reshape(-1).tolist()]
        else:
            toks = [int(t) for t in token_ids]
        if not toks:
            return {
                "tokens_ingested": 0,
                "chunks_processed": 0,
                "engrams_written": 0,
                "total_engrams": len(self._engram_vecs),
                "episodic_written": 0,
                "total_episodic": len(self._episodic),
                "mean_surprise": 0.0,
                "cartridge_bytes": cartridge.size_bytes() if cartridge is not None else 0,
            }

        device = next(model.parameters()).device
        max_ctx = int(getattr(model.config, "rope_max_seq_len", chunk_size))
        eff_chunk = max(2, min(int(chunk_size), max_ctx))
        eff_bs = max(1, int(batch_size))
        if cartridge is not None:
            if cartridge.hidden_dim == 0:
                cartridge.hidden_dim = int(model.hidden_dim)
                cartridge.num_heads = int(model.num_heads)
                cartridge.head_dim = int(model.head_dim)
            if source and source not in cartridge.sources:
                cartridge.sources.append(source)

        engrams_written = 0
        episodic_written = 0
        chunks_processed = 0
        surprises: list[float] = []

        def _ingest_chunk_group(chunk_group: list[list[int]]) -> None:
            nonlocal engrams_written, episodic_written, chunks_processed
            inp = torch.tensor(chunk_group, dtype=torch.long, device=device)
            fwd_kwargs: dict[str, Any] = {
                "num_loops": int(num_loops),
                "adaptive_halt": False,
                "return_dict": True,
                "update_stats": False,
                "collect_loop_hiddens": True,
                "memory_cartridge": cartridge,
                "update_cartridge": (cartridge is not None),
            }
            if dynamic_tokenizer is not None:
                fwd_kwargs["dynamic_tokenizer"] = dynamic_tokenizer
                fwd_kwargs["compress_mode"] = str(compress_mode)
            out = model(inp, **fwd_kwargs)
            conv_all = out.converged_hidden
            pre_all = out.prelude_hidden if out.prelude_hidden is not None else conv_all
            surp = float(out.mean_surprise)
            surprises.append(surp)
            chunks_processed += len(chunk_group)

            # Compress all batch+token hidden states in one matmul: [B, T, R] float16
            conv_comp_all = self.compress(conv_all)
            want_ep = bool(force_episodic or surp >= self.write_surprise_threshold)
            k_comps: Optional[np.ndarray] = None
            v_comps: Optional[np.ndarray] = None
            if want_ep:
                k_vecs = 0.5 * pre_all.float().mean(dim=1) + 0.5 * conv_all.float().mean(dim=1)
                v_vecs = conv_all.float().mean(dim=1)
                k_comps = self.compress(k_vecs)
                v_comps = self.compress(v_vecs)

            for b_idx, chunk_toks in enumerate(chunk_group):
                t_len = len(chunk_toks)
                key_toks = self._canonicalize_seq(chunk_toks)
                conv_comp = conv_comp_all[b_idx]
                for n in self.ngram_sizes:
                    if t_len < n:
                        continue
                    for t_idx in range(n - 1, t_len):
                        key = self._hash_ngram(key_toks[t_idx - n + 1 : t_idx + 1], n)
                        next_tok = chunk_toks[t_idx + 1] if (t_idx + 1) < t_len else -1
                        self._write_engram(key, conv_comp[t_idx], surp, next_tok=next_tok)
                        engrams_written += 1

                if want_ep and k_comps is not None and v_comps is not None:
                    preview = ""
                    if text_decoder is not None:
                        try:
                            preview = text_decoder(chunk_toks[: min(128, len(chunk_toks))])
                        except Exception:
                            preview = ""
                    self.record_episodic(
                        key_comp=k_comps[b_idx],
                        val_comp=v_comps[b_idx],
                        token_ids=chunk_toks,
                        surprise=surp,
                        verified=False,
                        lesson_kind="fact",
                        source=source,
                        text_preview=preview,
                    )
                    episodic_written += 1

                if cartridge is not None:
                    cartridge.tokens_ingested += t_len

        all_chunks = [toks[start : start + eff_chunk] for start in range(0, len(toks), eff_chunk)]
        full_chunks = [c for c in all_chunks if len(c) == eff_chunk]
        rem_chunks = [c for c in all_chunks if len(c) < eff_chunk]

        with self._delta_rule_context(model, bool(use_delta_rule and cartridge is not None)):
            for b_start in range(0, len(full_chunks), eff_bs):
                _ingest_chunk_group(full_chunks[b_start : b_start + eff_bs])
            for rc in rem_chunks:
                _ingest_chunk_group([rc])

        return {
            "tokens_ingested": len(toks),
            "chunks_processed": chunks_processed,
            "engrams_written": engrams_written,
            "total_engrams": len(self._engram_vecs),
            "episodic_written": episodic_written,
            "total_episodic": len(self._episodic),
            "mean_surprise": round(sum(surprises) / max(1, len(surprises)), 5),
            "cartridge_bytes": cartridge.size_bytes() if cartridge is not None else 0,
        }

    def ingest_from_forward_output(
        self,
        input_ids: torch.Tensor,
        out: Any,
        *,
        source: str = "live_stream",
        force_episodic: bool = False,
    ) -> dict[str, int]:
        """Write Tier 1 hash engrams and Tier 3 episodic entries directly from an existing forward pass."""
        conv_h = getattr(out, "converged_hidden", None)
        if conv_h is None:
            return {"engrams_written": 0, "episodic_written": 0}
        prelude_h = getattr(out, "prelude_hidden", None)
        if prelude_h is None:
            prelude_h = conv_h
        surp = float(getattr(out, "mean_surprise", 0.0))

        comp_all = self.compress(conv_h)  # [B, T, R] float16
        ids_cpu = input_ids.detach().cpu().tolist()
        pre_f = prelude_h.detach().float()
        conv_f = conv_h.detach().float()
        want_ep = bool(force_episodic or surp >= self.write_surprise_threshold)

        engrams_written = 0
        episodic_written = 0
        for b_idx, row in enumerate(ids_cpu):
            t_len = len(row)
            key_row = self._canonicalize_seq(row)
            for n in self.ngram_sizes:
                if t_len < n:
                    continue
                for t_idx in range(n - 1, t_len):
                    key = self._hash_ngram(key_row[t_idx - n + 1 : t_idx + 1], n)
                    next_tok = row[t_idx + 1] if (t_idx + 1) < t_len else -1
                    self._write_engram(key, comp_all[b_idx, t_idx], surp, next_tok=next_tok)
                    engrams_written += 1

            if want_ep and t_len > 0:
                key_vec = (0.5 * pre_f[b_idx] + 0.5 * conv_f[b_idx]).mean(dim=0, keepdim=True)
                val_vec = conv_f[b_idx].mean(dim=0, keepdim=True)
                k_comp = self.compress(key_vec)[0]
                v_comp = self.compress(val_vec)[0]
                self.record_episodic(
                    key_comp=k_comp,
                    val_comp=v_comp,
                    token_ids=row,
                    surprise=surp,
                    verified=False,
                    lesson_kind="fact",
                    source=source,
                )
                episodic_written += 1

        return {"engrams_written": engrams_written, "episodic_written": episodic_written}

    @torch.no_grad()
    def ingest_text(
        self,
        model: Any,
        tokenizer: Any,
        text: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        ids = list(tokenizer.encode(text).ids)
        return self.ingest_tokens(
            model,
            ids,
            text_decoder=getattr(tokenizer, "decode", None),
            **kwargs,
        )

    @torch.no_grad()
    def record_verified_lesson(
        self,
        model: Any,
        prompt_ids: Sequence[int] | torch.Tensor,
        fix_ids: Sequence[int] | torch.Tensor,
        *,
        error_signature: str = "",
        source: str = "verifier",
        num_loops: int = 2,
        text_decoder: Optional[Callable[[list[int]], str]] = None,
    ) -> dict[str, Any]:
        """Store a verified error/task -> working fix transition into Tier 1 & Tier 3."""
        p_toks = [int(t) for t in (prompt_ids.reshape(-1).tolist() if torch.is_tensor(prompt_ids) else prompt_ids)]
        f_toks = [int(t) for t in (fix_ids.reshape(-1).tolist() if torch.is_tensor(fix_ids) else fix_ids)]
        if not p_toks or not f_toks:
            raise ValueError("Both prompt_ids and fix_ids must be non-empty")

        device = next(model.parameters()).device
        max_ctx = int(getattr(model.config, "rope_max_seq_len", 512))
        p_clip = p_toks[-max_ctx:]
        both_clip = (p_toks + f_toks)[-max_ctx:]

        was_training = bool(model.training)
        model.eval()
        try:
            p_out = model(torch.tensor([p_clip], dtype=torch.long, device=device), num_loops=num_loops, return_dict=True, update_stats=False, collect_loop_hiddens=True)
            f_out = model(torch.tensor([both_clip], dtype=torch.long, device=device), num_loops=num_loops, return_dict=True, update_stats=False, collect_loop_hiddens=True)
        finally:
            model.train(was_training)

        h_prompt = p_out.converged_hidden[0]
        h_fix = f_out.converged_hidden[0]
        lesson_surp = max(1.0, self.write_surprise_threshold, float(f_out.mean_surprise))

        fix_comp = self.compress(h_fix[-1:])[0]
        p_clip_keys = self._canonicalize_seq(p_clip)
        engrams_written = 0
        for n in self.ngram_sizes:
            if len(p_clip_keys) >= n:
                key = self._hash_ngram(p_clip_keys[-n:], n)
                self._write_engram(key, fix_comp, lesson_surp, next_tok=f_toks[0])
                engrams_written += 1

        k_comp = self.compress(h_prompt.float().mean(dim=0, keepdim=True))[0]
        v_comp = self.compress(h_fix.float().mean(dim=0, keepdim=True))[0]
        preview = error_signature.strip()
        if not preview and text_decoder is not None:
            try:
                preview = text_decoder(both_clip[:128])
            except Exception:
                preview = ""
        rec = self.record_episodic(
            key_comp=k_comp,
            val_comp=v_comp,
            token_ids=both_clip,
            surprise=lesson_surp,
            verified=True,
            lesson_kind="failure_fix",
            source=source,
            text_preview=preview,
        )
        return {
            "entry_id": rec.entry_id,
            "engrams_written": engrams_written,
            "verified": rec.verified,
            "total_episodic": len(self._episodic),
        }

    @staticmethod
    def _gate_and_clamp_engram(
        h_sel: torch.Tensor,
        decompressed: torch.Tensor,
        *,
        alpha: float,
        min_cosine: float,
        gate: Optional[MemoryResidualGate],
    ) -> torch.Tensor:
        if gate is not None:
            upd = gate(h_sel, decompressed)
        else:
            cos = F.cosine_similarity(h_sel.float(), decompressed.float(), dim=-1, eps=1e-6)
            weight = torch.clamp(cos, min=float(min_cosine), max=1.0).unsqueeze(-1)
            upd = float(alpha) * weight.to(dtype=h_sel.dtype) * decompressed
        return _clamp_delta(upd, h_sel, max_rel_norm=float(alpha))

    @torch.no_grad()
    def ingest_tokens_fast_engram(
        self,
        model: Any,
        token_ids_or_memmap: Sequence[int] | torch.Tensor | np.ndarray,
        *,
        table_size: int = 2_097_152,
        chunk_tokens: int = 4_194_304,
        max_count: int = 4096,
        normalize_vectors: bool = False,
        max_load_factor: float = 0.0,
        min_purity: float = 0.0,
        max_stopword_count: int = 2000,
        store_topk_next: int = 0,
        device: Optional[torch.device] = None,
    ) -> dict[str, Any]:
        """Index massive token streams into the Triton GPU flat hash table using projected token embeddings."""
        dev = device or next(model.parameters()).device
        pow2_sz = self._init_flat_table(table_size if self._flat_keys is None else max(int(self._flat_keys.shape[0]), int(table_size)))
        assert self._flat_keys is not None and self._flat_vecs is not None and self._flat_counts is not None and self._flat_next_tok is not None
        if int(store_topk_next) > 0:
            self._init_flat_topk(pow2_sz, int(store_topk_next))

        tok_emb_w = model.token_embed.weight.detach().float().to(dev)
        basis_dev = self.basis.to(device=dev, dtype=torch.float32)
        e_proj = torch.matmul(tok_emb_w, basis_dev).contiguous()  # [V, R] float32
        if normalize_vectors:
            e_proj = F.normalize(e_proj, p=2, dim=-1, eps=1e-6).contiguous()
            self.flat_normalized = True
        if float(min_purity) > 0.0:
            self.min_flat_purity = float(min_purity)
            self.min_flat_count = max(self.min_flat_count, 2)

        fk_gpu = torch.from_numpy(self._flat_keys).to(dev)
        fc_gpu = torch.from_numpy(self._flat_counts).to(dev)
        fnt_gpu = torch.from_numpy(self._flat_next_tok).to(dev)
        fvs_gpu = (
            torch.from_numpy(self._flat_vecs).to(dev, dtype=torch.float32)
            * fc_gpu.clamp(min=0, max=int(max_count)).unsqueeze(-1).float()
        ).contiguous()

        want_topk = (int(store_topk_next) > 0 or (self._flat_topk_ids is not None and self.flat_topk > 0))
        ftk_ids_gpu: Optional[torch.Tensor] = None
        ftk_cnts_gpu: Optional[torch.Tensor] = None
        if want_topk and self._flat_topk_ids is not None and self._flat_topk_counts is not None:
            ftk_ids_gpu = torch.from_numpy(self._flat_topk_ids).to(dev, dtype=torch.int32).contiguous()
            ftk_cnts_gpu = torch.from_numpy(self._flat_topk_counts.astype(np.int32)).to(dev, dtype=torch.int32).contiguous()

        is_t = torch.is_tensor(token_ids_or_memmap)
        is_np = isinstance(token_ids_or_memmap, np.ndarray)
        total_len = int(token_ids_or_memmap.numel()) if is_t else int(len(token_ids_or_memmap))
        step = max(256, int(chunk_tokens))
        overlap = max(self.ngram_sizes) if self.ngram_sizes else 3
        backend_used = "pytorch_vectorized"
        t0 = time.perf_counter()

        pos = 0
        while pos < total_len:
            end = min(total_len, pos + step)
            # Keep minimal boundary overlap across chunks so boundary n-grams are still indexed
            slice_start = max(0, pos - overlap) if pos > 0 else 0
            if is_t:
                chunk_dev = token_ids_or_memmap.reshape(-1)[slice_start:end].to(device=dev, dtype=torch.int32)
            elif is_np:
                chunk_np = np.asarray(token_ids_or_memmap[slice_start:end], dtype=np.int32)
                chunk_dev = torch.from_numpy(chunk_np).to(dev)
            else:
                chunk_np = np.asarray(token_ids_or_memmap[slice_start:end], dtype=np.int32)
                chunk_dev = torch.from_numpy(chunk_np).to(dev)

            key_chunk_dev = self._canonicalize_tensor(chunk_dev) if self._canonical_map is not None else None
            res = fast_engram_ingest_chunk(
                chunk_dev,
                e_proj,
                fk_gpu,
                fvs_gpu,
                fc_gpu,
                fnt_gpu,
                key_tokens=key_chunk_dev,
                ngram_sizes=self.ngram_sizes,
                max_count=max_count,
            )
            backend_used = str(res.get("backend", backend_used))
            if ftk_ids_gpu is not None and ftk_cnts_gpu is not None:
                fast_engram_update_topk_chunk(
                    chunk_dev,
                    fk_gpu,
                    ftk_ids_gpu,
                    ftk_cnts_gpu,
                    key_tokens=key_chunk_dev,
                    vocab_size=int(e_proj.size(0)),
                    ngram_sizes=self.ngram_sizes,
                )
            pos = end

        flat_vecs_cpu = np.empty((pow2_sz, self.rank), dtype=np.float16)
        row_step = 1_048_576
        max_c_int = int(max_count)
        for r0 in range(0, pow2_sz, row_step):
            r1 = min(pow2_sz, r0 + row_step)
            denom = fc_gpu[r0:r1].clamp(min=1, max=max_c_int).unsqueeze(-1).float()
            fvs_gpu[r0:r1].div_(denom)
            flat_vecs_cpu[r0:r1] = fvs_gpu[r0:r1].to(torch.float16).cpu().numpy()
        self._flat_keys = fk_gpu.cpu().numpy()
        self._flat_vecs = flat_vecs_cpu
        self._flat_counts = fc_gpu.cpu().numpy()
        self._flat_next_tok = fnt_gpu.cpu().numpy()
        if ftk_ids_gpu is not None and ftk_cnts_gpu is not None:
            self._flat_topk_ids = ftk_ids_gpu.cpu().numpy()
            self._flat_topk_counts = ftk_cnts_gpu.clamp(0, 65535).cpu().numpy().astype(np.uint16)
        del fk_gpu, fc_gpu, fnt_gpu, fvs_gpu, e_proj
        if ftk_ids_gpu is not None:
            del ftk_ids_gpu
        if ftk_cnts_gpu is not None:
            del ftk_cnts_gpu
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        self._invalidate_gpu_cache()

        active_slots = int((self._flat_keys != 0).sum())
        comp_stats: Optional[dict[str, Any]] = None
        if float(max_load_factor) > 0.0:
            cur_load = float(active_slots) / float(pow2_sz)
            if cur_load > float(max_load_factor) or (float(min_purity) > 0.0 and cur_load > float(max_load_factor) * 0.90):
                comp_stats = self.compact_flat_table(
                    max_load_factor=float(max_load_factor),
                    min_purity=max(0.0, float(min_purity)),
                    max_stopword_count=int(max_stopword_count),
                )
                active_slots = int(comp_stats["after"])

        elapsed_s = max(1e-6, time.perf_counter() - t0)
        res_out: dict[str, Any] = {
            "tokens_ingested": total_len,
            "active_slots": active_slots,
            "table_size": pow2_sz,
            "load_factor": round(float(active_slots) / float(pow2_sz), 4),
            "backend": backend_used,
            "tok_per_s": round(total_len / elapsed_s, 1),
        }
        if comp_stats is not None:
            res_out["compaction"] = comp_stats
        return res_out

    def _ensure_gpu_flat_tables(
        self,
        dev: torch.device,
        *,
        require_vecs: bool = False,
        require_next_tok: bool = False,
        chunk_rows: int = 524_288,
    ) -> None:
        """Lazily copy flat engram memmap arrays onto `dev` in bounded chunks without CPU spikes."""
        if self._gpu_device != dev:
            self._gpu_flat_keys = None
            self._gpu_flat_vecs = None
            self._gpu_flat_counts = None
            self._gpu_flat_next_tok = None
            self._gpu_flat_topk_ids = None
            self._gpu_flat_topk_counts = None
            self._gpu_basis = None
            self._gpu_vecs_filtered = False
            self._gpu_device = dev

        if self._gpu_flat_keys is None and self._flat_keys is not None:
            self._gpu_flat_keys = torch.from_numpy(np.array(self._flat_keys, copy=True)).to(dev)
        if self._gpu_basis is None:
            self._gpu_basis = self.basis.to(device=dev, dtype=torch.float32)

        need_counts = require_next_tok or (
            require_vecs and self.flat_normalized and self.min_flat_purity > 0.0
        )
        if need_counts and self._gpu_flat_counts is None and self._flat_counts is not None:
            self._gpu_flat_counts = torch.from_numpy(np.array(self._flat_counts, copy=True)).to(dev)

        if require_vecs and self._flat_vecs is not None and (
            self._gpu_flat_vecs is None or not self._gpu_vecs_filtered
        ):
            n_rows = int(self._flat_vecs.shape[0])
            dtype_v = torch.from_numpy(self._flat_vecs[:0]).dtype
            dst = (
                self._gpu_flat_vecs
                if self._gpu_flat_vecs is not None
                else torch.empty(self._flat_vecs.shape, dtype=dtype_v, device=dev)
            )
            do_filter = bool(
                self.flat_normalized
                and self.min_flat_purity > 0.0
                and self._gpu_flat_keys is not None
                and self._gpu_flat_counts is not None
            )
            min_cnt = int(self.min_flat_count)
            min_pur = float(self.min_flat_purity)
            with torch.no_grad():
                for s0 in range(0, n_rows, chunk_rows):
                    s1 = min(n_rows, s0 + chunk_rows)
                    v_chunk = (
                        dst[s0:s1]
                        if self._gpu_flat_vecs is not None
                        else torch.from_numpy(np.array(self._flat_vecs[s0:s1], copy=True)).to(dev)
                    )
                    if do_filter:
                        assert self._gpu_flat_keys is not None and self._gpu_flat_counts is not None
                        v_c = v_chunk.float()
                        norms = torch.linalg.vector_norm(v_c, dim=-1)
                        valid = (
                            (self._gpu_flat_keys[s0:s1] != 0)
                            & (self._gpu_flat_counts[s0:s1] >= min_cnt)
                            & (norms >= min_pur)
                        )
                        self._gpu_flat_keys[s0:s1] = torch.where(valid, self._gpu_flat_keys[s0:s1], 0)
                        w = torch.where(valid, norms.clamp(0.0, 1.0), 0.0)
                        v_chunk = (v_c * w.unsqueeze(-1)).to(dtype_v)
                    dst[s0:s1] = v_chunk
            self._gpu_flat_vecs = dst
            self._gpu_vecs_filtered = True
        elif require_next_tok and self._flat_vecs is not None and self._gpu_flat_vecs is None:
            n_rows = int(self._flat_vecs.shape[0])
            dtype_v = torch.from_numpy(self._flat_vecs[:0]).dtype
            dst = torch.empty(self._flat_vecs.shape, dtype=dtype_v, device=dev)
            for s0 in range(0, n_rows, chunk_rows):
                s1 = min(n_rows, s0 + chunk_rows)
                dst[s0:s1] = torch.from_numpy(np.array(self._flat_vecs[s0:s1], copy=True)).to(dev)
            self._gpu_flat_vecs = dst

        if require_next_tok:
            if self._gpu_flat_next_tok is None and self._flat_next_tok is not None:
                self._gpu_flat_next_tok = torch.from_numpy(np.array(self._flat_next_tok, copy=True)).to(dev)
            if self._flat_topk_ids is not None and self._flat_topk_counts is not None:
                if self._gpu_flat_topk_ids is None:
                    self._gpu_flat_topk_ids = torch.from_numpy(np.array(self._flat_topk_ids, copy=True)).to(dev)
                if self._gpu_flat_topk_counts is None:
                    n_tk = int(self._flat_topk_counts.shape[0])
                    tk_dst = torch.empty(self._flat_topk_counts.shape, dtype=torch.int32, device=dev)
                    for s0 in range(0, n_tk, chunk_rows):
                        s1 = min(n_tk, s0 + chunk_rows)
                        tk_dst[s0:s1] = torch.from_numpy(
                            np.asarray(self._flat_topk_counts[s0:s1], dtype=np.int32)
                        ).to(dev)
                    self._gpu_flat_topk_counts = tk_dst

    def retrieve_engram_residual(
        self,
        input_ids: torch.Tensor,
        current_hidden: torch.Tensor,
        *,
        alpha: float = 0.15,
        min_cosine: float = 0.0,
        gate: Optional[MemoryResidualGate] = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, int]:
        """Lookup O(1) n-gram engrams across the batch and return norm-bounded residual delta."""
        start = max(0, int(start_pos))
        B, T_in = input_ids.shape
        if T_in - start != current_hidden.shape[1]:
            raise ValueError(
                f"retrieve_engram_residual expects input_ids.shape[1] - start_pos ({T_in - start}) "
                f"to match current_hidden.shape[1] ({current_hidden.shape[1]})"
            )

        has_flat = self._flat_keys is not None and self._flat_vecs is not None
        if not has_flat and not self._engram_vecs:
            return torch.zeros_like(current_hidden), 0

        delta = torch.zeros_like(current_hidden)
        total_hits = 0

        if has_flat:
            assert self._flat_keys is not None and self._flat_vecs is not None
            dev = current_hidden.device
            self._ensure_gpu_flat_tables(dev, require_vecs=True, require_next_tok=False)
            lookup_key_ids = self._canonicalize_tensor(input_ids)
            avg_vecs, hit_mask = fast_engram_lookup_batch(
                lookup_key_ids,
                self._gpu_flat_keys,
                self._gpu_flat_vecs,
                ngram_sizes=self.ngram_sizes,
            )
            if start > 0:
                avg_vecs = avg_vecs[:, start:]
                hit_mask = hit_mask[:, start:]
            if current_hidden.is_cuda and torch.is_grad_enabled() and (
                not self._engram_vecs or getattr(self, "prefer_gpu_flat_in_train", True)
            ):
                decompressed = torch.matmul(avg_vecs, self._gpu_basis.t()).to(dtype=current_hidden.dtype)
                upd = self._gate_and_clamp_engram(
                    current_hidden,
                    decompressed,
                    alpha=alpha,
                    min_cosine=min_cosine,
                    gate=gate,
                )
                delta = torch.where(hit_mask.unsqueeze(-1), upd, torch.zeros_like(upd))
                return delta, int(B * current_hidden.size(1))
            n_flat_hits = int(hit_mask.sum().item())
            if n_flat_hits > 0:
                b_idx, t_idx = hit_mask.nonzero(as_tuple=True)
                decompressed = torch.matmul(avg_vecs[b_idx, t_idx], self._gpu_basis.t()).to(
                    dtype=current_hidden.dtype
                )
                upd = self._gate_and_clamp_engram(
                    current_hidden[b_idx, t_idx],
                    decompressed,
                    alpha=alpha,
                    min_cosine=min_cosine,
                    gate=gate,
                )
                delta[b_idx, t_idx] = upd
                total_hits += n_flat_hits

        if not self._engram_vecs:
            return delta, total_hits

        ids_cpu = input_ids.detach().cpu().tolist()
        matched_coords: list[tuple[int, int]] = []
        matched_vecs: list[np.ndarray] = []

        for b in range(B):
            row = self._canonicalize_seq(ids_cpu[b])
            for t in range(start, T_in):
                hits_t: list[np.ndarray] = []
                for n in self.ngram_sizes:
                    if t + 1 < n:
                        continue
                    key = self._hash_ngram(row[t - n + 1 : t + 1], n)
                    vec = self._engram_vecs.get(key)
                    if vec is not None:
                        hits_t.append(vec)
                if hits_t:
                    avg_v = hits_t[0].astype(np.float32)
                    for extra in hits_t[1:]:
                        avg_v = avg_v + extra.astype(np.float32)
                    avg_v = avg_v / float(len(hits_t))
                    matched_coords.append((b, t - start))
                    matched_vecs.append(avg_v)

        if not matched_coords:
            return delta, total_hits

        stacked = np.stack(matched_vecs, axis=0)
        decompressed = self.decompress(stacked, device=current_hidden.device, dtype=current_hidden.dtype)
        b_idx = torch.tensor([c[0] for c in matched_coords], dtype=torch.long, device=current_hidden.device)
        t_idx = torch.tensor([c[1] for c in matched_coords], dtype=torch.long, device=current_hidden.device)
        upd = self._gate_and_clamp_engram(
            current_hidden[b_idx, t_idx],
            decompressed,
            alpha=alpha,
            min_cosine=min_cosine,
            gate=gate,
        )
        delta[b_idx, t_idx] = _clamp_delta(delta[b_idx, t_idx] + upd, current_hidden[b_idx, t_idx], max_rel_norm=float(alpha))
        return delta, total_hits + len(matched_coords)

    @torch.no_grad()
    def retrieve_engram_next_token_dist(
        self,
        input_ids: torch.Tensor,
        vocab_size: int,
        *,
        start_pos: int = 0,
        max_probes: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lookup sparse Top-K next-token distribution & confidence from Tier 1 flat table."""
        start = max(0, int(start_pos))
        B, T_in = input_ids.shape
        T_out = max(0, T_in - start)
        dev = input_ids.device
        if (
            self._flat_keys is None
            or self._flat_counts is None
            or self._flat_next_tok is None
            or T_out == 0
        ):
            if T_out > 0 and self.suffix_memory is not None and hasattr(self.suffix_memory, "lookup_longest_match"):
                return self.suffix_memory.lookup_longest_match(
                    input_ids,
                    vocab_size,
                    start_pos=start,
                    canonical_map=self._canonical_map,
                )
            return (
                torch.full((B, T_out, 1), -1, dtype=torch.long, device=dev),
                torch.zeros((B, T_out, 1), dtype=torch.float32, device=dev),
                torch.zeros((B, T_out), dtype=torch.float32, device=dev),
            )

        self._ensure_gpu_flat_tables(dev, require_vecs=False, require_next_tok=True)

        fk = self._gpu_flat_keys
        fc = self._gpu_flat_counts
        fnt = self._gpu_flat_next_tok
        assert fk is not None and fc is not None and fnt is not None
        table_mask = int(fk.size(0)) - 1
        key_ids = self._canonicalize_tensor(input_ids)
        v_lim = max(1, int(vocab_size))

        cand_id_chunks: list[torch.Tensor] = []
        cand_w_chunks: list[torch.Tensor] = []
        slot_conf_acc = torch.zeros((B, T_in), dtype=torch.float32, device=dev)

        for n in self.ngram_sizes:
            n_int = int(n)
            if T_in < n_int:
                continue
            keys = compute_ngram_hashes(key_ids, n_int)  # [B, T_in - n + 1]
            matched = torch.zeros_like(keys, dtype=torch.bool)
            slots = torch.zeros_like(keys, dtype=torch.int64)
            for probe in range(max(1, int(max_probes))):
                cand = (keys + probe) & table_mask
                hit = (~matched) & (fk[cand] == keys)
                slots = torch.where(hit, cand, slots)
                matched = matched | hit

            w_len = keys.size(1)
            cnt_f = fc[slots].float()
            slot_conf = torch.where(matched, torch.clamp(torch.log1p(cnt_f) / math.log(32.0), 0.0, 1.0), 0.0)
            if self.flat_normalized and self._gpu_flat_vecs is not None:
                vec_norms = torch.linalg.vector_norm(self._gpu_flat_vecs[slots].float(), dim=-1).clamp(0.0, 1.0)
                slot_conf = slot_conf * vec_norms
                if self.min_flat_purity > 0.0:
                    slot_conf = torch.where(vec_norms >= float(self.min_flat_purity), slot_conf, 0.0)
            if self.min_flat_count > 1:
                slot_conf = torch.where(fc[slots] >= int(self.min_flat_count), slot_conf, 0.0)

            padded_conf = torch.zeros((B, T_in), dtype=torch.float32, device=dev)
            padded_conf[:, n_int - 1 : n_int - 1 + w_len] = slot_conf
            slot_conf_acc = torch.maximum(slot_conf_acc, padded_conf)

            # Higher n-grams get proportionally higher weight
            n_scale = float(n_int) / max(1.0, float(max(self.ngram_sizes)))
            if self._gpu_flat_topk_ids is not None and self._gpu_flat_topk_counts is not None:
                k_tk = int(self._gpu_flat_topk_ids.size(1))
                ids_pad = torch.full((B, T_in, k_tk), -1, dtype=torch.long, device=dev)
                w_pad = torch.zeros((B, T_in, k_tk), dtype=torch.float32, device=dev)
                tk_ids = self._gpu_flat_topk_ids[slots].to(torch.long)
                tk_c = self._gpu_flat_topk_counts[slots].float()
                tk_sum = tk_c.sum(dim=-1, keepdim=True).clamp_min(1.0)
                tk_w = (tk_c / tk_sum) * (slot_conf * n_scale).unsqueeze(-1)
                valid_tk = (tk_ids >= 0) & (tk_ids < v_lim) & (tk_c > 0)
                ids_pad[:, n_int - 1 : n_int - 1 + w_len, :] = torch.where(valid_tk, tk_ids, -1)
                w_pad[:, n_int - 1 : n_int - 1 + w_len, :] = torch.where(valid_tk, tk_w, 0.0)
                cand_id_chunks.append(ids_pad)
                cand_w_chunks.append(w_pad)
            else:
                ids_pad = torch.full((B, T_in, 1), -1, dtype=torch.long, device=dev)
                w_pad = torch.zeros((B, T_in, 1), dtype=torch.float32, device=dev)
                nt = fnt[slots].to(torch.long)
                valid_nt = (nt >= 0) & (nt < v_lim)
                ids_pad[:, n_int - 1 : n_int - 1 + w_len, 0] = torch.where(valid_nt, nt, -1)
                w_pad[:, n_int - 1 : n_int - 1 + w_len, 0] = torch.where(valid_nt, slot_conf * n_scale, 0.0)
                cand_id_chunks.append(ids_pad)
                cand_w_chunks.append(w_pad)

        if not cand_id_chunks:
            if self.suffix_memory is not None and hasattr(self.suffix_memory, "lookup_longest_match"):
                return self.suffix_memory.lookup_longest_match(
                    input_ids,
                    vocab_size,
                    start_pos=start,
                    canonical_map=self._canonical_map,
                )
            return (
                torch.full((B, T_out, 1), -1, dtype=torch.long, device=dev),
                torch.zeros((B, T_out, 1), dtype=torch.float32, device=dev),
                torch.zeros((B, T_out), dtype=torch.float32, device=dev),
            )

        all_ids = torch.cat(cand_id_chunks, dim=-1)[:, start:, :]
        all_w = torch.cat(cand_w_chunks, dim=-1)[:, start:, :]
        w_sum = all_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        probs = torch.where(all_w.sum(dim=-1, keepdim=True) > 0, all_w / w_sum, 0.0)
        conf = slot_conf_acc[:, start:].clamp(0.0, 1.0)
        if self.suffix_memory is not None and hasattr(self.suffix_memory, "lookup_longest_match"):
            s_ids, s_probs, s_conf = self.suffix_memory.lookup_longest_match(
                input_ids,
                vocab_size,
                start_pos=start,
                canonical_map=self._canonical_map,
            )
            k_f = int(all_ids.size(-1))
            k_s = int(s_ids.size(-1))
            if k_s < k_f:
                pad_i = torch.full((B, T_out, k_f - k_s), -1, dtype=s_ids.dtype, device=dev)
                pad_p = torch.zeros((B, T_out, k_f - k_s), dtype=s_probs.dtype, device=dev)
                s_ids = torch.cat([s_ids, pad_i], dim=-1)
                s_probs = torch.cat([s_probs, pad_p], dim=-1)
            elif k_f < k_s:
                pad_i = torch.full((B, T_out, k_s - k_f), -1, dtype=all_ids.dtype, device=dev)
                pad_p = torch.zeros((B, T_out, k_s - k_f), dtype=probs.dtype, device=dev)
                all_ids = torch.cat([all_ids, pad_i], dim=-1)
                probs = torch.cat([probs, pad_p], dim=-1)
            prefer_suffix = s_conf > conf
            all_ids = torch.where(prefer_suffix.unsqueeze(-1), s_ids, all_ids)
            probs = torch.where(prefer_suffix.unsqueeze(-1), s_probs, probs)
            conf = torch.maximum(conf, s_conf)
        return all_ids, probs, conf

    @torch.no_grad()
    def retrieve_episodic_slots(
        self,
        query_hidden: torch.Tensor,
        *,
        top_k: int = 8,
        min_similarity: float = 0.20,
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
        """Retrieve individual decompressed episodic latent slots [B, K, D] + boolean mask [B, K]."""
        B, _T, D = query_hidden.shape
        dev = query_hidden.device
        out_dtype = query_hidden.dtype
        k_req = max(1, int(top_k))
        sem_lat: Optional[torch.Tensor] = None
        sem_msk: Optional[torch.Tensor] = None
        sem_hits: list[dict[str, Any]] = []
        if self.semantic_index is not None and hasattr(self.semantic_index, "retrieve_episodic_slots"):
            sem_lat, sem_msk, sem_hits = self.semantic_index.retrieve_episodic_slots(
                query_hidden,
                self.basis,
                top_k=k_req,
                min_similarity=min_similarity,
            )

        if not self._episodic or self._ep_keys is None or self._ep_vals is None:
            if sem_lat is not None and sem_msk is not None:
                return sem_lat, sem_msk, sem_hits
            return (
                torch.zeros((B, k_req, D), device=dev, dtype=out_dtype),
                torch.zeros((B, k_req), device=dev, dtype=torch.bool),
                [],
            )

        q_pooled = query_hidden.detach().float().mean(dim=1)  # [B, D]
        if dev.type == "cuda":
            if (
                self._gpu_device != dev
                or self._gpu_basis is None
                or self._gpu_ep_keys is None
                or self._gpu_ep_vals is None
            ):
                self._gpu_basis = self.basis.to(device=dev, dtype=torch.float32)
                self._gpu_ep_keys = torch.from_numpy(self._ep_keys).to(device=dev, dtype=torch.float32)
                self._gpu_ep_vals = torch.from_numpy(self._ep_vals).to(device=dev, dtype=torch.float32)
                self._gpu_device = dev
            q_r = F.normalize(torch.matmul(q_pooled, self._gpu_basis), p=2, dim=-1, eps=1e-6)
            sims = torch.matmul(q_r, self._gpu_ep_keys.t())  # [B, N]
            k_eff = min(k_req, int(self._gpu_ep_keys.size(0)))
            vals, idxs = torch.topk(sims, k=k_eff, dim=-1)
            mask_eff = vals >= float(min_similarity)
            raw_slots_r = self._gpu_ep_vals[idxs]  # [B, k_eff, R]
            decompressed = torch.matmul(raw_slots_r, self._gpu_basis.t()).to(dtype=out_dtype)
            decompressed = torch.where(mask_eff.unsqueeze(-1), decompressed, 0.0)
            if k_eff < k_req:
                pad_l = torch.zeros((B, k_req - k_eff, D), device=dev, dtype=out_dtype)
                pad_m = torch.zeros((B, k_req - k_eff), device=dev, dtype=torch.bool)
                decompressed = torch.cat([decompressed, pad_l], dim=1)
                mask_eff = torch.cat([mask_eff, pad_m], dim=1)
            if sem_lat is not None and sem_msk is not None:
                fill_mask = (~mask_eff) & sem_msk
                decompressed = torch.where(fill_mask.unsqueeze(-1), sem_lat, decompressed)
                mask_eff = mask_eff | sem_msk
            if torch.is_grad_enabled():
                return decompressed, mask_eff, []
            hit_summaries: list[dict[str, Any]] = []
            idxs_cpu = idxs.cpu().tolist()
            vals_cpu = vals.cpu().tolist()
            for b in range(B):
                for j, sim_v in enumerate(vals_cpu[b]):
                    if sim_v >= float(min_similarity):
                        rec = self._episodic[idxs_cpu[b][j]]
                        rec.recall_count += 1
                        hit_summaries.append({"batch_idx": b, "entry_id": rec.entry_id, "similarity": round(float(sim_v), 4)})
            return decompressed, mask_eff, hit_summaries

        q_raw = self.compress(q_pooled).astype(np.float32)
        q_norms = np.linalg.norm(q_raw, axis=-1, keepdims=True)
        q_norm = np.where(q_norms > 1e-8, q_raw / np.maximum(q_norms, 1e-8), 0.0)
        sims_np = q_norm @ self._ep_keys.T
        k_eff = min(k_req, len(self._episodic))
        out_latents = torch.zeros((B, k_req, D), device=dev, dtype=out_dtype)
        out_mask = torch.zeros((B, k_req), device=dev, dtype=torch.bool)
        hit_summaries = []
        for b in range(B):
            row_sims = sims_np[b]
            cand = np.argsort(-row_sims)[:k_eff]
            kept = [int(i) for i in cand if float(row_sims[i]) >= float(min_similarity)]
            if kept:
                vecs = self.decompress(self._ep_vals[kept], device=dev, dtype=out_dtype)
                out_latents[b, : len(kept)] = vecs
                out_mask[b, : len(kept)] = True
                for i in kept:
                    rec = self._episodic[i]
                    rec.recall_count += 1
                    hit_summaries.append({"batch_idx": b, "entry_id": rec.entry_id, "similarity": round(float(row_sims[i]), 4)})
        if sem_lat is not None and sem_msk is not None:
            fill_mask = (~out_mask) & sem_msk
            out_latents = torch.where(fill_mask.unsqueeze(-1), sem_lat, out_latents)
            out_mask = out_mask | sem_msk
            hit_summaries.extend(sem_hits)
        return out_latents, out_mask, hit_summaries

    def retrieve_episodic_residual(
        self,
        current_hidden: torch.Tensor,
        *,
        top_k: int = 4,
        alpha: float = 0.15,
        min_similarity: float = 0.25,
        gate: Optional[MemoryResidualGate] = None,
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        """Semantic latent lookup over JEV-gated Episodic Bank between loop iterations."""
        if not self._episodic or self._ep_keys is None or self._ep_vals is None:
            return torch.zeros_like(current_hidden), []

        B, T, _D = current_hidden.shape
        k_eff = min(max(1, int(top_k)), len(self._episodic))
        dev = current_hidden.device
        if dev.type == "cuda":
            if (
                self._gpu_device != dev
                or self._gpu_basis is None
                or self._gpu_ep_keys is None
                or self._gpu_ep_vals is None
            ):
                self._gpu_basis = self.basis.to(device=dev, dtype=torch.float32)
                self._gpu_ep_keys = torch.from_numpy(self._ep_keys).to(device=dev, dtype=torch.float32)
                self._gpu_ep_vals = torch.from_numpy(self._ep_vals).to(device=dev, dtype=torch.float32)
                self._gpu_device = dev
            q_r = F.normalize(
                torch.matmul(current_hidden.detach().float().mean(dim=1), self._gpu_basis),
                p=2,
                dim=-1,
                eps=1e-6,
            )
            sims_g = torch.matmul(q_r, self._gpu_ep_keys.t())  # [B, N]
            vals, idxs = torch.topk(sims_g, k=k_eff, dim=-1)  # [B, k_eff]
            kept_mask = vals >= float(min_similarity)
            has_hit = kept_mask.any(dim=-1)  # [B]
            masked_scores = vals.masked_fill(~kept_mask, -1e4)
            attn = F.softmax(masked_scores, dim=-1)
            attn = torch.where(has_hit.unsqueeze(-1), attn, torch.zeros_like(attn))
            v_mix = (attn.unsqueeze(-1) * self._gpu_ep_vals[idxs]).sum(dim=1)  # [B, R]
            v_full = torch.matmul(v_mix, self._gpu_basis.t()).to(dtype=current_hidden.dtype).unsqueeze(1).expand(-1, T, -1)
            if gate is not None:
                upd = gate(current_hidden, v_full)
            else:
                max_sim = vals[:, :1].clamp(0.0, 1.0).unsqueeze(-1).to(dtype=current_hidden.dtype)
                upd = (float(alpha) * max_sim) * v_full
            upd = torch.where(has_hit.view(B, 1, 1), upd, torch.zeros_like(upd))
            delta_g = _clamp_delta(upd, current_hidden, max_rel_norm=float(alpha))
            if torch.is_grad_enabled():
                return delta_g, [{"gpu_fast": True}]
            hit_summaries_g: list[dict[str, Any]] = []
            idxs_cpu = idxs.cpu().tolist()
            vals_cpu = vals.cpu().tolist()
            for b in range(B):
                for j, sim_v in enumerate(vals_cpu[b]):
                    if sim_v >= float(min_similarity):
                        rec = self._episodic[idxs_cpu[b][j]]
                        rec.recall_count += 1
                        hit_summaries_g.append(
                            {
                                "batch_idx": b,
                                "entry_id": rec.entry_id,
                                "similarity": round(float(sim_v), 4),
                                "verified": rec.verified,
                                "lesson_kind": rec.lesson_kind,
                                "source": rec.source,
                            }
                        )
            return delta_g, hit_summaries_g

        q_raw = self.compress(current_hidden.float().mean(dim=1)).astype(np.float32)  # [B, R]
        q_norms = np.linalg.norm(q_raw, axis=-1, keepdims=True)
        q_norm = np.where(q_norms > 1e-8, q_raw / np.maximum(q_norms, 1e-8), 0.0)
        sims = q_norm @ self._ep_keys.T  # [B, N]

        delta = torch.zeros_like(current_hidden)
        hit_summaries: list[dict[str, Any]] = []

        for b in range(B):
            row_sims = sims[b]
            cand_idx = np.argsort(-row_sims)[:k_eff]
            kept_idx = [int(i) for i in cand_idx if float(row_sims[i]) >= float(min_similarity)]
            if not kept_idx:
                continue
            kept_scores = row_sims[kept_idx]
            exps = np.exp(kept_scores - np.max(kept_scores))
            attn = (exps / np.maximum(exps.sum(), 1e-8)).astype(np.float32)
            v_mix = (attn[:, None] * self._ep_vals[kept_idx].astype(np.float32)).sum(axis=0, keepdims=True)
            v_full = self.decompress(v_mix, device=current_hidden.device, dtype=current_hidden.dtype).expand(T, -1)

            max_sim = float(kept_scores[0])
            h_b = current_hidden[b]
            if gate is not None:
                upd = gate(h_b, v_full)
            else:
                upd = (float(alpha) * min(1.0, max_sim)) * v_full
            delta[b] = _clamp_delta(upd, h_b, max_rel_norm=float(alpha))

            for i in kept_idx:
                rec = self._episodic[i]
                rec.recall_count += 1
                hit_summaries.append(
                    {
                        "batch_idx": b,
                        "entry_id": rec.entry_id,
                        "similarity": round(float(row_sims[i]), 4),
                        "verified": rec.verified,
                        "lesson_kind": rec.lesson_kind,
                        "source": rec.source,
                    }
                )

        return delta, hit_summaries

    def export_for_sleep_consolidation(
        self,
        replay_buffer: Any,
        *,
        tokenizer: Any = None,
        min_recalls: int = 1,
        max_items: int = 64,
        include_verified: bool = True,
        loop_count_t: int = 4,
    ) -> int:
        """Push frequently recalled or verified episodic entries into VerifiedReplayBuffer for Sleep distillation."""
        eligible = [
            rec
            for rec in self._episodic
            if (rec.recall_count >= int(min_recalls) or (include_verified and rec.verified))
            and len(rec.token_ids) >= 2
        ]
        if not eligible:
            return 0
        eligible.sort(key=lambda r: (1 if r.verified else 0, r.recall_count, r.surprise), reverse=True)

        min_surp = float(getattr(replay_buffer, "surprise_threshold", 0.25))
        exported = 0
        for rec in eligible[: int(max_items)]:
            half = max(1, len(rec.token_ids) // 2)
            p_ids = rec.token_ids[:half]
            t_ids = rec.token_ids[half:]
            if tokenizer is not None and hasattr(tokenizer, "decode"):
                prompt = str(tokenizer.decode(p_ids)).strip()
                target = str(tokenizer.decode(t_ids)).strip()
            else:
                prompt = " ".join(str(x) for x in p_ids)
                target = " ".join(str(x) for x in t_ids)
            if not prompt or not target:
                continue
            res = replay_buffer.record(
                prompt,
                target,
                loop_count_t=int(loop_count_t),
                surprise_score=max(float(rec.surprise), min_surp),
                verifier_passed=True,
                family=f"memory_{rec.lesson_kind}",
            )
            if res.get("stored"):
                exported += 1
        return exported

    def save(self, dir_path: str | Path) -> Path:
        root = Path(dir_path)
        root.mkdir(parents=True, exist_ok=True)

        if self._engram_vecs:
            keys_sorted = sorted(self._engram_vecs.keys())
            keys_arr = np.asarray(keys_sorted, dtype=np.uint64)
            vecs_arr = np.stack([self._engram_vecs[k] for k in keys_sorted], axis=0).astype(np.float16, copy=False)
            cnts_arr = np.asarray([self._engram_counts.get(k, 1) for k in keys_sorted], dtype=np.int32)
            surp_arr = np.asarray([self._engram_surprise.get(k, 0.0) for k in keys_sorted], dtype=np.float32)
            next_arr = np.asarray([self._engram_next_tok.get(k, -1) for k in keys_sorted], dtype=np.int32)
        else:
            keys_arr = np.empty((0,), dtype=np.uint64)
            vecs_arr = np.empty((0, self.rank), dtype=np.float16)
            cnts_arr = np.empty((0,), dtype=np.int32)
            surp_arr = np.empty((0,), dtype=np.float32)
            next_arr = np.empty((0,), dtype=np.int32)

        _atomic_save_npy(root / "engram_keys.npy", keys_arr)
        _atomic_save_npy(root / "engram_vecs.npy", vecs_arr)
        _atomic_save_npy(root / "engram_counts.npy", cnts_arr)
        _atomic_save_npy(root / "engram_surprise.npy", surp_arr)
        _atomic_save_npy(root / "engram_next_tok.npy", next_arr)

        ep_keys = self._ep_keys if self._ep_keys is not None else np.empty((0, self.rank), dtype=np.float32)
        ep_vals = self._ep_vals if self._ep_vals is not None else np.empty((0, self.rank), dtype=np.float16)
        _atomic_save_npy(root / "episodic_keys.npy", ep_keys.astype(np.float32, copy=False))
        _atomic_save_npy(root / "episodic_vals.npy", ep_vals.astype(np.float16, copy=False))

        has_flat = (
            self._flat_keys is not None
            and self._flat_vecs is not None
            and self._flat_counts is not None
            and self._flat_next_tok is not None
        )
        if has_flat:
            assert self._flat_keys is not None and self._flat_vecs is not None
            assert self._flat_counts is not None and self._flat_next_tok is not None
            _atomic_save_npy(root / "flat_keys.npy", self._flat_keys.astype(np.int64, copy=False))
            _atomic_save_npy(root / "flat_vecs.npy", self._flat_vecs.astype(np.float16, copy=False))
            _atomic_save_npy(root / "flat_counts.npy", self._flat_counts.astype(np.int32, copy=False))
            _atomic_save_npy(root / "flat_next_tok.npy", self._flat_next_tok.astype(np.int32, copy=False))
            if self._flat_topk_ids is not None and self._flat_topk_counts is not None:
                _atomic_save_npy(root / "flat_topk_ids.npy", self._flat_topk_ids.astype(np.int32, copy=False))
                _atomic_save_npy(root / "flat_topk_counts.npy", self._flat_topk_counts.astype(np.uint16, copy=False))

        if self._canonical_map is not None:
            _atomic_save_npy(root / "canonical_token_map.npy", self._canonical_map.astype(np.int32, copy=False))

        db_path = root / "episodic_index.sqlite"
        db_tmp = root / "episodic_index.sqlite.tmp"
        if db_tmp.exists():
            db_tmp.unlink()
        conn = sqlite3.connect(str(db_tmp), timeout=10.0)
        try:
            conn.execute(
                """
                CREATE TABLE episodic_records (
                    idx INTEGER PRIMARY KEY,
                    entry_id INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    token_ids_json TEXT NOT NULL,
                    text_preview TEXT NOT NULL,
                    surprise REAL NOT NULL,
                    recall_count INTEGER NOT NULL,
                    verified INTEGER NOT NULL,
                    lesson_kind TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.executemany(
                """
                INSERT INTO episodic_records
                (idx, entry_id, content_hash, token_ids_json, text_preview, surprise, recall_count, verified, lesson_kind, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        idx,
                        rec.entry_id,
                        rec.content_hash,
                        json.dumps(rec.token_ids),
                        rec.text_preview,
                        rec.surprise,
                        rec.recall_count,
                        1 if rec.verified else 0,
                        rec.lesson_kind,
                        rec.source,
                        rec.created_at,
                    )
                    for idx, rec in enumerate(self._episodic)
                ],
            )
            conn.commit()
        finally:
            conn.close()
        os.replace(db_tmp, db_path)

        meta = {
            "hidden_dim": self.hidden_dim,
            "rank": self.rank,
            "ngram_sizes": list(self.ngram_sizes),
            "max_engrams": self.max_engrams,
            "max_episodic": self.max_episodic,
            "flat_table_size": int(self._flat_keys.shape[0]) if has_flat and self._flat_keys is not None else 0,
            "flat_active_slots": int((self._flat_keys != 0).sum()) if has_flat and self._flat_keys is not None else 0,
            "flat_normalized": bool(self.flat_normalized),
            "canonical_keys": bool(self._canonical_map is not None),
            "flat_topk": int(self.flat_topk),
            "min_flat_purity": float(self.min_flat_purity),
            "min_flat_count": int(self.min_flat_count),
            "write_surprise_threshold": self.write_surprise_threshold,
            "recall_surprise_threshold": self.recall_surprise_threshold,
            "seed": self.seed,
            "num_engrams": len(self._engram_vecs),
            "num_episodic": len(self._episodic),
            "next_entry_id": self._next_entry_id,
            "updated_at": _now_iso(),
        }
        _atomic_write_json(root / "memory_meta.json", meta)
        return root

    @classmethod
    def load(cls, dir_path: str | Path) -> "HashEngramMemory":
        root = Path(dir_path)
        meta = json.loads((root / "memory_meta.json").read_text(encoding="utf-8"))
        mem = cls(
            hidden_dim=int(meta["hidden_dim"]),
            rank=int(meta["rank"]),
            ngram_sizes=tuple(int(n) for n in meta["ngram_sizes"]),
            max_engrams=int(meta["max_engrams"]),
            max_episodic=int(meta.get("max_episodic", 50_000)),
            flat_table_size=int(meta.get("flat_table_size", 0)),
            flat_normalized=bool(meta.get("flat_normalized", False)),
            min_flat_purity=float(meta.get("min_flat_purity", 0.0)),
            min_flat_count=int(meta.get("min_flat_count", 1)),
            write_surprise_threshold=float(meta["write_surprise_threshold"]),
            recall_surprise_threshold=float(meta["recall_surprise_threshold"]),
            seed=int(meta["seed"]),
        )
        mem._next_entry_id = int(meta.get("next_entry_id", 1))
        if int(meta.get("flat_table_size", 0)) > 0 and (root / "flat_keys.npy").is_file():
            mem._flat_keys = np.load(root / "flat_keys.npy", allow_pickle=False).astype(np.int64, copy=True)
            mem._flat_vecs = np.load(root / "flat_vecs.npy", allow_pickle=False).astype(np.float16, copy=True)
            mem._flat_counts = np.load(root / "flat_counts.npy", allow_pickle=False).astype(np.int32, copy=True)
            mem._flat_next_tok = np.load(root / "flat_next_tok.npy", allow_pickle=False).astype(np.int32, copy=True)
            if (root / "flat_topk_ids.npy").is_file() and (root / "flat_topk_counts.npy").is_file():
                mem._flat_topk_ids = np.load(root / "flat_topk_ids.npy", allow_pickle=False).astype(np.int32, copy=True)
                mem._flat_topk_counts = np.load(root / "flat_topk_counts.npy", allow_pickle=False).astype(np.uint16, copy=True)
                mem.flat_topk = int(mem._flat_topk_ids.shape[1]) if mem._flat_topk_ids.ndim == 2 else 0
            mem.flat_table_size = int(mem._flat_keys.shape[0])
            mem._invalidate_gpu_cache()

        keys_arr = np.load(root / "engram_keys.npy", allow_pickle=False)
        vecs_arr = np.load(root / "engram_vecs.npy", allow_pickle=False)
        cnts_arr = np.load(root / "engram_counts.npy", allow_pickle=False)
        surp_arr = np.load(root / "engram_surprise.npy", allow_pickle=False)
        next_arr = np.load(root / "engram_next_tok.npy", allow_pickle=False)

        for i in range(int(keys_arr.shape[0])):
            k = int(keys_arr[i])
            mem._engram_vecs[k] = np.array(vecs_arr[i], dtype=np.float16, copy=True)
            mem._engram_counts[k] = int(cnts_arr[i])
            mem._engram_surprise[k] = float(surp_arr[i])
            nt = int(next_arr[i])
            if nt >= 0:
                mem._engram_next_tok[k] = nt

        ep_keys = np.load(root / "episodic_keys.npy", allow_pickle=False)
        ep_vals = np.load(root / "episodic_vals.npy", allow_pickle=False)
        if ep_keys.shape[0] > 0:
            mem._ep_keys_buf = ep_keys.astype(np.float32, copy=True)
            mem._ep_vals_buf = ep_vals.astype(np.float16, copy=True)
            mem._ep_cap = int(ep_keys.shape[0])
            mem._ep_keys = mem._ep_keys_buf
            mem._ep_vals = mem._ep_vals_buf
        else:
            mem._ep_keys_buf = None
            mem._ep_vals_buf = None
            mem._ep_cap = 0
            mem._ep_keys = None
            mem._ep_vals = None

        db_path = root / "episodic_index.sqlite"
        if db_path.is_file():
            conn = sqlite3.connect(str(db_path), timeout=10.0)
            try:
                rows = conn.execute(
                    """
                    SELECT entry_id, content_hash, token_ids_json, text_preview, surprise, recall_count, verified, lesson_kind, source, created_at
                    FROM episodic_records
                    ORDER BY idx ASC
                    """
                ).fetchall()
            finally:
                conn.close()
            for idx, row in enumerate(rows):
                rec = EpisodicRecord(
                    entry_id=int(row[0]),
                    content_hash=str(row[1]),
                    token_ids=[int(x) for x in json.loads(row[2])],
                    text_preview=str(row[3]),
                    surprise=float(row[4]),
                    recall_count=int(row[5]),
                    verified=bool(row[6]),
                    lesson_kind=str(row[7]),
                    source=str(row[8]),
                    created_at=float(row[9]),
                )
                mem._episodic.append(rec)
                mem._ep_hash_to_idx[rec.content_hash] = idx

        cmap_path = root / "canonical_token_map.npy"
        if cmap_path.is_file():
            mem.set_canonical_token_map(np.load(cmap_path, allow_pickle=False))

        sem_dir = root / "semantic_index"
        if (sem_dir / "index_meta.json").is_file():
            from .semantic_memory import NVMeDenseSemanticIndex

            mem.semantic_index = NVMeDenseSemanticIndex.load(sem_dir)
        suf_dir = root / "suffix_memory"
        if (suf_dir / "suffix_meta.json").is_file():
            from .semantic_memory import VariableSuffixMemory

            mem.suffix_memory = VariableSuffixMemory.load(suf_dir)

        return mem

    def stats(self) -> dict[str, Any]:
        has_flat = self._flat_keys is not None
        table_sz = int(self._flat_keys.shape[0]) if has_flat and self._flat_keys is not None else 0
        active_slots = int((self._flat_keys != 0).sum()) if has_flat and self._flat_keys is not None else 0
        out: dict[str, Any] = {
            "hidden_dim": self.hidden_dim,
            "rank": self.rank,
            "ngram_sizes": list(self.ngram_sizes),
            "num_engrams": len(self._engram_vecs),
            "flat_table_size": table_sz,
            "flat_active_slots": active_slots,
            "flat_load_factor": round(float(active_slots) / float(table_sz), 4) if table_sz > 0 else 0.0,
            "flat_normalized": bool(self.flat_normalized),
            "canonical_keys": bool(self._canonical_map is not None),
            "flat_topk": int(self.flat_topk),
            "min_flat_purity": float(self.min_flat_purity),
            "num_episodic": len(self._episodic),
            "verified_episodic": sum(1 for r in self._episodic if r.verified),
            "total_recalls": sum(r.recall_count for r in self._episodic),
        }
        if self.semantic_index is not None:
            out["semantic_index_entries"] = len(self.semantic_index)
        if self.suffix_memory is not None:
            out["suffix_memory_entries"] = len(self.suffix_memory)
        return out

    def close(self) -> None:
        """Clear cached GPU flat-table handles cleanly."""
        self._invalidate_gpu_cache()
        return None

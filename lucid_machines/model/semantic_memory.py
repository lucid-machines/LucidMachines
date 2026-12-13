"""NVMe-backed dense semantic retrieval, variable-length suffix memory, and domain cartridge routing for Lucid Machines."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

from ..kernels.fast_engram_hash import fast_hash_ngrams_64_fnv
from .engram_memory import DeltaNetMemoryCartridge
from .memory_cpu import DeltaNetCartridgeBank

_FNV64_OFFSET = np.uint64(14695981039346656037)
_FNV64_PRIME = np.uint64(1099511628211)
_SPLITMIX64_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)
_EMPTY_TEXT_REC = b'{"text": ""}\n'


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        np.save(fp, arr, allow_pickle=False)
    os.replace(tmp, path)


def _unit_normalize_rows(vecs: np.ndarray) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-8, arr / np.maximum(norms, 1e-8), 0.0)
    return safe.astype(np.float32, copy=False)


def _hash_ngram_64(seq: Sequence[int] | np.ndarray, n: int) -> int:
    """Deterministic 64-bit FNV-1a + length-salted mix for integer token spans."""
    h = int(_FNV64_OFFSET) ^ (int(n) * 0x517CC1B727220A95)
    for tok in seq:
        t = int(tok) & 0xFFFFFFFF
        h = ((h ^ (t + 0x9E3779B9)) * int(_FNV64_PRIME)) & 0xFFFFFFFFFFFFFFFF
    h ^= (h >> 30)
    h = (h * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    h ^= (h >> 27)
    h = (h * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    h ^= (h >> 31)
    return int(h & 0xFFFFFFFFFFFFFFFF)


def _hash_ngrams_64_batch(key_arr: np.ndarray, n: int) -> np.ndarray:
    """Vectorized NumPy uint64 twin of _hash_ngram_64 for all contiguous n-grams in key_arr."""
    L = int(key_arr.shape[0])
    if n <= 0 or L < n:
        return np.empty((0,), dtype=np.uint64)
    m = L - n + 1
    with np.errstate(over="ignore"):
        init = np.uint64(int(_FNV64_OFFSET) ^ ((int(n) * 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF))
        h = np.full((m,), init, dtype=np.uint64)
        k64 = key_arr.astype(np.uint64, copy=False) & np.uint64(0xFFFFFFFF)
        c_tok = np.uint64(0x9E3779B9)
        fnv_p = np.uint64(_FNV64_PRIME)
        for off in range(n):
            t32 = k64[off : off + m] + c_tok
            h = (h ^ t32) * fnv_p
        h ^= h >> np.uint64(30)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(27)
        h *= np.uint64(0x94D049BB133111EB)
        h ^= h >> np.uint64(31)
    return h


def _hash_ngrams_64_torch(keys_2d: torch.Tensor, n: int) -> torch.Tensor:
    """Delegate variable-suffix FNV-1a + splitmix64 hashing to the fused Triton GPU/PyTorch kernel."""
    return fast_hash_ngrams_64_fnv(keys_2d, n)


class NVMeDenseSemanticIndex:
    """Disk-backed IVF-Flat / CSR dense passage index using read-only NumPy memmaps.

    Designed for multi-million passage semantic search on constrained host RAM:
    cluster centroids remain in memory while float16 vectors reside on NVMe in CSR
    cluster-contiguous order and text snippets are indexed via byte offsets.
    """

    def __init__(self, rank: int = 64, *, next_k: int = 4) -> None:
        self.rank = max(4, int(rank))
        self.next_k = max(0, int(next_k))
        self.root_dir: Optional[Path] = None

        # Unfinalized staging buffers (used during ingestion before finalize_and_save)
        self._stage_vecs: list[np.ndarray] = []
        self._stage_texts: list[str] = []
        self._stage_next_ids: list[np.ndarray] = []
        self._stage_next_probs: list[np.ndarray] = []

        # Finalized / memmap-backed structures
        self.num_entries: int = 0
        self.num_clusters: int = 0
        self.centroids: Optional[np.ndarray] = None  # [C, R] float32 unit norm
        self.cluster_offsets: Optional[np.ndarray] = None  # [C + 1] int64
        self._vectors: Optional[np.ndarray] = None  # memmap/ndarray [N, R] float16
        self._text_offsets: Optional[np.ndarray] = None  # [N] int64 byte offset in texts.jsonl
        self._next_tok_ids: Optional[np.ndarray] = None  # [N, K] int32
        self._next_tok_probs: Optional[np.ndarray] = None  # [N, K] float16

    def __len__(self) -> int:
        if self.num_entries > 0 or self._vectors is not None:
            return int(self.num_entries)
        return int(sum(int(v.shape[0]) for v in self._stage_vecs))

    def add_batch(
        self,
        vecs: np.ndarray,
        texts: Optional[Sequence[str]] = None,
        *,
        next_tok_ids: Optional[np.ndarray] = None,
        next_tok_probs: Optional[np.ndarray] = None,
    ) -> int:
        """Stage a batch of latent vectors (projected to rank R) and optional metadata."""
        arr = _unit_normalize_rows(vecs)
        if arr.shape[1] != self.rank:
            raise ValueError(f"Expected vector rank {self.rank}, got {arr.shape[1]}")
        n = int(arr.shape[0])
        if n == 0:
            return 0
        self._stage_vecs.append(arr.astype(np.float16, copy=False))
        if texts is not None:
            if len(texts) != n:
                raise ValueError(f"texts length {len(texts)} does not match vecs count {n}")
            if isinstance(texts, list) and all(isinstance(t, str) for t in texts):
                self._stage_texts.extend(texts)
            else:
                self._stage_texts.extend(str(t) for t in texts)
        else:
            self._stage_texts.extend([""] * n)

        if next_tok_ids is not None and next_tok_probs is not None and self.next_k > 0:
            ids_a = np.asarray(next_tok_ids, dtype=np.int32)
            probs_a = np.asarray(next_tok_probs, dtype=np.float16)
            if ids_a.ndim == 1:
                ids_a = ids_a[:, None]
                probs_a = probs_a[:, None]
            k_in = int(ids_a.shape[1])
            if k_in < self.next_k:
                pad_w = self.next_k - k_in
                ids_a = np.pad(ids_a, ((0, 0), (0, pad_w)), constant_values=-1)
                probs_a = np.pad(probs_a, ((0, 0), (0, pad_w)), constant_values=0.0)
            elif k_in > self.next_k:
                ids_a = ids_a[:, : self.next_k]
                probs_a = probs_a[:, : self.next_k]
            self._stage_next_ids.append(ids_a)
            self._stage_next_probs.append(probs_a)
        elif self._stage_next_ids and self.next_k > 0:
            self._stage_next_ids.append(np.full((n, self.next_k), -1, dtype=np.int32))
            self._stage_next_probs.append(np.zeros((n, self.next_k), dtype=np.float16))
        return n

    def finalize_and_save(
        self,
        dir_path: str | Path,
        *,
        num_clusters: int = 256,
        kmeans_iters: int = 8,
        seed: int = 42,
    ) -> Path:
        """Cluster staged vectors via spherical k-means, sort into CSR order, and persist to NVMe."""
        root = Path(dir_path)
        root.mkdir(parents=True, exist_ok=True)
        self.root_dir = root

        if self._stage_vecs:
            all_vecs_f16 = np.concatenate(self._stage_vecs, axis=0).astype(np.float16, copy=False)
            self._stage_vecs.clear()
            all_texts = self._stage_texts
            self._stage_texts = []
            has_next = bool(self._stage_next_ids)
            if has_next and len(self._stage_next_ids) < 1:
                has_next = False
            if has_next:
                all_next_ids = np.concatenate(self._stage_next_ids, axis=0)
                all_next_probs = np.concatenate(self._stage_next_probs, axis=0)
            else:
                all_next_ids = None
                all_next_probs = None
            self._stage_next_ids.clear()
            self._stage_next_probs.clear()
            gc.collect()
        elif self._vectors is not None and self.num_entries > 0:
            all_vecs_f16 = np.asarray(self._vectors, dtype=np.float16)
            all_texts = [self._read_text_at(i) for i in range(self.num_entries)]
            all_next_ids = self._next_tok_ids
            all_next_probs = self._next_tok_probs
        else:
            all_vecs_f16 = np.empty((0, self.rank), dtype=np.float16)
            all_texts = []
            all_next_ids = None
            all_next_probs = None

        N = int(all_vecs_f16.shape[0])
        if N == 0:
            centroids = np.empty((0, self.rank), dtype=np.float32)
            offsets = np.zeros((1,), dtype=np.int64)
            vec_path = root / "vectors.bin"
            vec_path.write_bytes(b"")
            texts_path = root / "texts.jsonl"
            texts_path.write_text("", encoding="utf-8")
            text_offsets = np.empty((0,), dtype=np.int64)
            _atomic_save_npy(root / "centroids.npy", centroids)
            _atomic_save_npy(root / "cluster_offsets.npy", offsets)
            _atomic_save_npy(root / "text_offsets.npy", text_offsets)
            self.num_entries = 0
            self.num_clusters = 0
            self.centroids = centroids
            self.cluster_offsets = offsets
            self._vectors = None
            self._text_offsets = text_offsets
            _atomic_write_json(
                root / "index_meta.json",
                {"rank": self.rank, "num_entries": 0, "num_clusters": 0, "next_k": 0},
            )
            return root

        rng = np.random.default_rng(int(seed))
        C = max(1, min(int(num_clusters), N))
        vecs_f32 = _unit_normalize_rows(all_vecs_f16.astype(np.float32))
        del all_vecs_f16
        gc.collect()
        init_idx = rng.choice(N, size=C, replace=False)
        centroids = vecs_f32[init_idx].copy()

        # Spherical mini-batch / chunked k-means (CUDA Tensor Cores when available, else NumPy CPU)
        chunk = max(4096, min(65536, N))
        if N > 500_000:
            km_idx = rng.choice(N, size=500_000, replace=False)
            km_vecs = vecs_f32[km_idx]
        else:
            km_vecs = vecs_f32
        N_km = int(km_vecs.shape[0])

        if torch.cuda.is_available() and N >= 10_000:
            dev_c = torch.device("cuda")
            centroids_g = torch.from_numpy(centroids).to(device=dev_c, dtype=torch.float32)
            km_vecs_g = torch.from_numpy(km_vecs).to(device=dev_c, dtype=torch.float32)
            for _ in range(max(1, int(kmeans_iters))):
                new_cent_g = torch.zeros_like(centroids_g)
                for i0 in range(0, N_km, chunk):
                    i1 = min(N_km, i0 + chunk)
                    kc = km_vecs_g[i0:i1]
                    a_loc = torch.matmul(kc, centroids_g.t()).argmax(dim=1)
                    new_cent_g.index_add_(0, a_loc, kc)
                norms_g = torch.linalg.vector_norm(new_cent_g, dim=-1, keepdim=True)
                empty_idx = torch.nonzero(norms_g[:, 0] <= 1e-8, as_tuple=False).squeeze(1)
                if empty_idx.numel() > 0:
                    refill = torch.randint(0, N_km, (int(empty_idx.numel()),), device=dev_c)
                    new_cent_g[empty_idx] = km_vecs_g[refill]
                    norms_g = torch.linalg.vector_norm(new_cent_g, dim=-1, keepdim=True)
                centroids_g = new_cent_g / norms_g.clamp_min(1e-8)
            del km_vecs_g, km_vecs

            assign = np.zeros((N,), dtype=np.int32)
            g_chunk = max(chunk, 262144)
            centroids_gt = centroids_g.t().contiguous()
            for i0 in range(0, N, g_chunk):
                i1 = min(N, i0 + g_chunk)
                vc = torch.from_numpy(vecs_f32[i0:i1]).to(device=dev_c, dtype=torch.float32)
                assign[i0:i1] = torch.matmul(vc, centroids_gt).argmax(dim=1).cpu().numpy().astype(np.int32, copy=False)
            centroids = centroids_g.cpu().numpy().astype(np.float32, copy=False)
            del centroids_g, centroids_gt
            torch.cuda.empty_cache()
        else:
            km_assign = np.zeros((N_km,), dtype=np.int32)
            for _ in range(max(1, int(kmeans_iters))):
                for i0 in range(0, N_km, chunk):
                    i1 = min(N_km, i0 + chunk)
                    sims = km_vecs[i0:i1] @ centroids.T
                    km_assign[i0:i1] = np.argmax(sims, axis=1).astype(np.int32, copy=False)
                new_cent = np.zeros_like(centroids)
                np.add.at(new_cent, km_assign, km_vecs)
                norms = np.linalg.norm(new_cent, axis=-1, keepdims=True)
                empty = (norms[:, 0] <= 1e-8)
                if np.any(empty):
                    refill = rng.choice(N_km, size=int(empty.sum()), replace=True)
                    new_cent[empty] = km_vecs[refill]
                    norms = np.linalg.norm(new_cent, axis=-1, keepdims=True)
                centroids = (new_cent / np.maximum(norms, 1e-8)).astype(np.float32, copy=False)
            del km_assign, km_vecs
            gc.collect()

            # Final assignment across all N vectors + reorder contiguously by cluster ID
            assign = np.zeros((N,), dtype=np.int32)
            for i0 in range(0, N, chunk):
                i1 = min(N, i0 + chunk)
                assign[i0:i1] = np.argmax(vecs_f32[i0:i1] @ centroids.T, axis=1).astype(np.int32, copy=False)

        order = np.argsort(assign, kind="stable")
        sorted_assign = assign[order]
        counts = np.bincount(sorted_assign, minlength=C).astype(np.int64)
        offsets = np.zeros((C + 1,), dtype=np.int64)
        offsets[1:] = np.cumsum(counts)

        # Write vectors.bin as raw float16 memmap for zero-RAM-overhead streaming reads
        vec_tmp = root / "vectors.bin.tmp"
        mm = np.memmap(vec_tmp, dtype=np.float16, mode="w+", shape=(N, self.rank))
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            mm[i0:i1] = vecs_f32[order[i0:i1]].astype(np.float16, copy=False)
        mm.flush()
        del mm
        os.replace(vec_tmp, root / "vectors.bin")

        # Write texts.jsonl + byte offsets
        texts_tmp = root / "texts.jsonl.tmp"
        text_offsets = np.zeros((N,), dtype=np.int64)
        with open(texts_tmp, "wb", buffering=4 * 1024 * 1024) as fp:
            pos = 0
            for out_idx, src_idx in enumerate(order.tolist()):
                text_offsets[out_idx] = pos
                txt = all_texts[src_idx]
                if not txt:
                    rec_bytes = _EMPTY_TEXT_REC
                else:
                    rec_bytes = (json.dumps({"text": txt}, ensure_ascii=False) + "\n").encode("utf-8")
                fp.write(rec_bytes)
                pos += len(rec_bytes)
        os.replace(texts_tmp, root / "texts.jsonl")
        del all_texts
        gc.collect()

        next_k_eff = 0
        if all_next_ids is not None and all_next_probs is not None:
            next_k_eff = int(all_next_ids.shape[1])
            _atomic_save_npy(root / "next_tok_ids.npy", all_next_ids[order].astype(np.int32, copy=False))
            _atomic_save_npy(root / "next_tok_probs.npy", all_next_probs[order].astype(np.float16, copy=False))
            self._next_tok_ids = np.load(root / "next_tok_ids.npy", mmap_mode="r", allow_pickle=False)
            self._next_tok_probs = np.load(root / "next_tok_probs.npy", mmap_mode="r", allow_pickle=False)

        _atomic_save_npy(root / "centroids.npy", centroids)
        _atomic_save_npy(root / "cluster_offsets.npy", offsets)
        _atomic_save_npy(root / "text_offsets.npy", text_offsets)

        _atomic_write_json(
            root / "index_meta.json",
            {
                "rank": self.rank,
                "num_entries": N,
                "num_clusters": C,
                "next_k": next_k_eff,
            },
        )

        # Clear staging RAM and mount read-only memmap immediately
        self._stage_vecs.clear()
        self._stage_texts.clear()
        self._stage_next_ids.clear()
        self._stage_next_probs.clear()
        self.num_entries = N
        self.num_clusters = C
        self.centroids = centroids
        self.cluster_offsets = offsets
        self._text_offsets = text_offsets
        self._vectors = np.memmap(root / "vectors.bin", dtype=np.float16, mode="r", shape=(N, self.rank))
        return root

    @classmethod
    def load(cls, dir_path: str | Path) -> "NVMeDenseSemanticIndex":
        root = Path(dir_path)
        meta = json.loads((root / "index_meta.json").read_text(encoding="utf-8"))
        rank = int(meta["rank"])
        N = int(meta["num_entries"])
        C = int(meta["num_clusters"])
        next_k = int(meta.get("next_k", 0))
        obj = cls(rank=rank, next_k=next_k if next_k > 0 else 4)
        obj.root_dir = root
        obj.num_entries = N
        obj.num_clusters = C
        obj.centroids = np.load(root / "centroids.npy", allow_pickle=False).astype(np.float32, copy=False)
        obj.cluster_offsets = np.load(root / "cluster_offsets.npy", allow_pickle=False).astype(np.int64, copy=False)
        if (root / "text_offsets.npy").is_file():
            obj._text_offsets = np.load(root / "text_offsets.npy", allow_pickle=False).astype(np.int64, copy=False)
        if N > 0 and (root / "vectors.bin").is_file():
            obj._vectors = np.memmap(root / "vectors.bin", dtype=np.float16, mode="r", shape=(N, rank))
        if next_k > 0 and (root / "next_tok_ids.npy").is_file() and (root / "next_tok_probs.npy").is_file():
            obj._next_tok_ids = np.load(root / "next_tok_ids.npy", mmap_mode="r", allow_pickle=False)
            obj._next_tok_probs = np.load(root / "next_tok_probs.npy", mmap_mode="r", allow_pickle=False)
        return obj

    def _read_text_at(self, row_idx: int) -> str:
        if self.root_dir is None or self._text_offsets is None or row_idx < 0 or row_idx >= len(self._text_offsets):
            return ""
        txt_path = self.root_dir / "texts.jsonl"
        if not txt_path.is_file():
            return ""
        offset = int(self._text_offsets[row_idx])
        with open(txt_path, "rb") as fp:
            fp.seek(offset)
            line = fp.readline()
        try:
            return str(json.loads(line.decode("utf-8")).get("text", ""))
        except Exception:
            return ""

    def search(
        self,
        query_vecs: np.ndarray,
        *,
        top_k: int = 8,
        nprobe: int = 8,
        min_similarity: float = 0.20,
        fetch_texts: bool = False,
    ) -> list[list[dict[str, Any]]]:
        """Probe top CSR clusters on NVMe and return per-query top-K semantic hits."""
        q_norm = _unit_normalize_rows(query_vecs)
        B = int(q_norm.shape[0])
        if (
            self._vectors is None
            or self.centroids is None
            or self.cluster_offsets is None
            or self.num_entries <= 0
            or self.centroids.shape[0] == 0
        ):
            return [[] for _ in range(B)]

        c_sims = q_norm @ self.centroids.T  # [B, C]
        nprobe_eff = max(1, min(int(nprobe), int(self.centroids.shape[0])))
        k_req = max(1, int(top_k))
        results: list[list[dict[str, Any]]] = []

        for b in range(B):
            q_b = q_norm[b]
            top_clusters = np.argsort(-c_sims[b])[:nprobe_eff]
            cand_rows: list[int] = []
            cand_sims: list[float] = []
            for c_id in top_clusters.tolist():
                s0 = int(self.cluster_offsets[c_id])
                s1 = int(self.cluster_offsets[c_id + 1])
                if s1 <= s0:
                    continue
                slice_vecs = self._vectors[s0:s1].astype(np.float32, copy=False)
                sims = slice_vecs @ q_b
                if sims.size == 0:
                    continue
                k_loc = min(k_req, int(sims.shape[0]))
                loc_order = np.argsort(-sims)[:k_loc]
                for li in loc_order.tolist():
                    sv = float(sims[li])
                    if sv >= float(min_similarity):
                        cand_rows.append(s0 + li)
                        cand_sims.append(sv)

            if not cand_rows:
                results.append([])
                continue
            order = np.argsort(-np.asarray(cand_sims, dtype=np.float32))[:k_req]
            hits_b: list[dict[str, Any]] = []
            for idx_pos in order.tolist():
                row_i = cand_rows[idx_pos]
                hit: dict[str, Any] = {
                    "row_idx": int(row_i),
                    "sim": float(cand_sims[idx_pos]),
                    "vec": np.asarray(self._vectors[row_i], dtype=np.float32),
                }
                if fetch_texts:
                    hit["text"] = self._read_text_at(row_i)
                if self._next_tok_ids is not None and self._next_tok_probs is not None:
                    hit["next_tok_ids"] = np.asarray(self._next_tok_ids[row_i], dtype=np.int64)
                    hit["next_tok_probs"] = np.asarray(self._next_tok_probs[row_i], dtype=np.float32)
                hits_b.append(hit)
            results.append(hits_b)
        return results

    @torch.no_grad()
    def retrieve_episodic_slots(
        self,
        query_hidden: torch.Tensor,
        basis: torch.Tensor,
        *,
        top_k: int = 8,
        nprobe: int = 8,
        min_similarity: float = 0.20,
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
        """Search NVMe dense index using projected query_hidden and decompress into [B, top_k, D]."""
        B, _T, D = query_hidden.shape
        dev = query_hidden.device
        out_dtype = query_hidden.dtype
        k_req = max(1, int(top_k))
        if self.num_entries <= 0 or self._vectors is None:
            return (
                torch.zeros((B, k_req, D), device=dev, dtype=out_dtype),
                torch.zeros((B, k_req), device=dev, dtype=torch.bool),
                [],
            )

        pooled = query_hidden.detach().float().mean(dim=1)  # [B, D]
        basis_f32 = basis.detach().to(device=dev, dtype=torch.float32)
        q_r = torch.matmul(pooled, basis_f32).float().cpu().numpy()
        batch_hits = self.search(q_r, top_k=k_req, nprobe=nprobe, min_similarity=min_similarity, fetch_texts=False)

        out_latents = torch.zeros((B, k_req, D), device=dev, dtype=out_dtype)
        out_mask = torch.zeros((B, k_req), device=dev, dtype=torch.bool)
        summaries: list[dict[str, Any]] = []
        basis_cpu = basis.detach().to(device="cpu", dtype=torch.float32)

        for b, hits in enumerate(batch_hits):
            if not hits:
                continue
            vecs_r = torch.from_numpy(np.stack([h["vec"] for h in hits], axis=0)).float()  # [k_h, R]
            full = torch.matmul(vecs_r, basis_cpu.t()).to(device=dev, dtype=out_dtype)
            k_h = int(full.size(0))
            out_latents[b, :k_h] = full
            out_mask[b, :k_h] = True
            for h in hits:
                summaries.append({"batch_idx": b, "row_idx": h["row_idx"], "similarity": round(h["sim"], 4)})
        return out_latents, out_mask, summaries

    @torch.no_grad()
    def retrieve_knn_next_token_dist(
        self,
        query_hidden: torch.Tensor,
        basis: torch.Tensor,
        vocab_size: int,
        *,
        top_k: int = 8,
        nprobe: int = 8,
        temperature: float = 0.10,
        min_similarity: float = 0.20,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute semantic kNN next-token sparse distribution (ids [B, T, K], probs [B, T, K], conf [B, T])."""
        B, T, _D = query_hidden.shape
        dev = query_hidden.device
        v_lim = max(1, int(vocab_size))
        k_next = max(1, int(self._next_tok_ids.shape[1]) if self._next_tok_ids is not None else 1)

        if (
            self.num_entries <= 0
            or self._vectors is None
            or self._next_tok_ids is None
            or self._next_tok_probs is None
            or T <= 0
        ):
            return (
                torch.full((B, T, 1), -1, dtype=torch.long, device=dev),
                torch.zeros((B, T, 1), dtype=torch.float32, device=dev),
                torch.zeros((B, T), dtype=torch.float32, device=dev),
            )

        basis_f32 = basis.detach().to(device=dev, dtype=torch.float32)
        flat_q = query_hidden.detach().float().reshape(B * T, -1)
        q_r = torch.matmul(flat_q, basis_f32).float().cpu().numpy()
        batch_hits = self.search(q_r, top_k=top_k, nprobe=nprobe, min_similarity=min_similarity, fetch_texts=False)

        k_out = min(16, max(4, k_next * 2))
        ids_out = torch.full((B * T, k_out), -1, dtype=torch.long)
        probs_out = torch.zeros((B * T, k_out), dtype=torch.float32)
        conf_out = torch.zeros((B * T,), dtype=torch.float32)
        temp_eff = max(1e-3, float(temperature))

        for pos, hits in enumerate(batch_hits):
            if not hits:
                continue
            sims = np.asarray([h["sim"] for h in hits], dtype=np.float32)
            max_sim = float(np.max(sims))
            exps = np.exp((sims - max_sim) / temp_eff)
            h_weights = exps / np.maximum(exps.sum(), 1e-8)

            tok_mass: dict[int, float] = {}
            for hw, h in zip(h_weights.tolist(), hits):
                n_ids = h.get("next_tok_ids")
                n_probs = h.get("next_tok_probs")
                if n_ids is None or n_probs is None:
                    continue
                for tid_raw, tp_raw in zip(n_ids.tolist(), n_probs.tolist()):
                    tid = int(tid_raw)
                    tp = float(tp_raw)
                    if 0 <= tid < v_lim and tp > 0.0:
                        tok_mass[tid] = tok_mass.get(tid, 0.0) + hw * tp

            if not tok_mass:
                continue
            top_items = sorted(tok_mass.items(), key=lambda kv: kv[1], reverse=True)[:k_out]
            tot_m = sum(v for _, v in top_items)
            if tot_m <= 1e-8:
                continue
            for j, (tid, val) in enumerate(top_items):
                ids_out[pos, j] = tid
                probs_out[pos, j] = float(val / tot_m)
            conf_out[pos] = float(min(1.0, max(0.0, max_sim)))

        return (
            ids_out.view(B, T, k_out).to(dev),
            probs_out.view(B, T, k_out).to(dev),
            conf_out.view(B, T).to(dev),
        )

    def stats(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "num_entries": len(self),
            "num_clusters": int(self.num_clusters),
            "memmap_backed": self._vectors is not None,
            "has_next_token_dist": self._next_tok_ids is not None,
        }


class VariableSuffixMemory:
    """Variable-length suffix match table (3..12+ tokens) favoring longest canonical prefix spans."""

    def __init__(self, *, min_n: int = 3, max_n: int = 12, topk: int = 4) -> None:
        self.min_n = max(1, int(min_n))
        self.max_n = max(self.min_n, int(max_n))
        self.topk = max(1, int(topk))

        # Flat compact tensor staging during ingestion (zero Python dict / Counter overhead)
        self._stage_h: list[torch.Tensor] = []  # int64 (two's-complement uint64) on CPU
        self._stage_n: list[torch.Tensor] = []  # uint8 on CPU
        self._stage_nt: list[torch.Tensor] = []  # int32 on CPU
        self._stage_count: int = 0

        # Compact sorted arrays built on compile()/save()/load()
        self.keys: Optional[np.ndarray] = None  # [M] uint64 sorted ascending
        self.lengths: Optional[np.ndarray] = None  # [M] uint8 matching key order
        self.counts: Optional[np.ndarray] = None  # [M] uint32
        self.topk_ids: Optional[np.ndarray] = None  # [M, K] int32
        self.topk_counts: Optional[np.ndarray] = None  # [M, K] uint16

    def __len__(self) -> int:
        if self._stage_h:
            return int(self.compile())
        if self.keys is not None:
            return int(self.keys.shape[0])
        return 0

    def ingest_token_batch(
        self,
        windows_2d: np.ndarray | torch.Tensor,
        *,
        canonical_map: Optional[np.ndarray | torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> int:
        """Index batched `[B, L]` token windows directly on CUDA GPU or CPU tensors."""
        if torch.is_tensor(windows_2d):
            arr = windows_2d.detach()
            if arr.ndim == 1:
                arr = arr.unsqueeze(0)
            if device is not None and arr.device != device:
                arr = arr.to(device=device, dtype=torch.int64, non_blocking=True)
            else:
                arr = arr.to(dtype=torch.int64)
        else:
            np_arr = np.asarray(windows_2d, dtype=np.int64)
            if np_arr.ndim == 1:
                np_arr = np_arr[None, :]
            target_dev = device if device is not None else torch.device("cpu")
            arr = torch.from_numpy(np_arr).to(device=target_dev, dtype=torch.int64)

        B, L = int(arr.size(0)), int(arr.size(1))
        if B <= 0 or L <= self.min_n:
            return 0

        if canonical_map is not None:
            cmap_t = (
                canonical_map.to(device=arr.device, dtype=torch.int64)
                if torch.is_tensor(canonical_map)
                else torch.from_numpy(np.asarray(canonical_map, dtype=np.int64)).to(device=arr.device)
            )
            if cmap_t.numel() > 0:
                key_seq = cmap_t[arr.clamp(0, int(cmap_t.numel()) - 1)]
            else:
                key_seq = arr
        else:
            key_seq = arr

        prefixes = key_seq[:, :-1]
        max_n_eff = min(self.max_n, L - 1)
        h_parts: list[torch.Tensor] = []
        n_parts: list[torch.Tensor] = []
        nt_parts: list[torch.Tensor] = []
        added = 0
        for n in range(self.min_n, max_n_eff + 1):
            hashes = _hash_ngrams_64_torch(prefixes, n)  # [B, L - n]
            nt = arr[:, n:]
            valid = nt >= 0
            if not bool(valid.any().item()):
                continue
            h_v = hashes[valid]
            nt_v = nt[valid].to(torch.int32)
            cnt_v = int(h_v.numel())
            h_parts.append(h_v)
            n_parts.append(torch.full((cnt_v,), n, dtype=torch.uint8, device=arr.device))
            nt_parts.append(nt_v)
            added += cnt_v

        if added > 0:
            self._stage_h.append(torch.cat(h_parts, dim=0).cpu())
            self._stage_n.append(torch.cat(n_parts, dim=0).cpu())
            self._stage_nt.append(torch.cat(nt_parts, dim=0).cpu())
            self._stage_count += added
        return added

    def ingest_token_sequence(
        self,
        tokens: Sequence[int] | np.ndarray,
        *,
        canonical_map: Optional[np.ndarray | torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> int:
        """Index variable-length token prefixes `[t-n : t]` -> `tokens[t]` for `n in [min_n..max_n]`."""
        arr = np.asarray(tokens, dtype=np.int64).reshape(1, -1)
        return self.ingest_token_batch(arr, canonical_map=canonical_map, device=device)

    def _compile_on_device(
        self,
        h_all: torch.Tensor,
        n_all: torch.Tensor,
        nt_all: torch.Tensor,
        w_all: torch.Tensor,
        exec_dev: torch.device,
    ) -> int:
        # Flip sign bit so signed int64 sort matches uint64 unsigned ascending order
        sign_flip = -1 << 63
        h_ord = (h_all ^ sign_flip).to(exec_dev)
        n_d = n_all.to(exec_dev)
        nt_d = nt_all.to(exec_dev)
        w_d = w_all.to(exec_dev)

        # Step A: Sort by (h_ord, n, nt) and reduce weights for identical (hash, length, next_tok) triples
        sec1 = (n_d.to(torch.int64) << 32) | (nt_d.to(torch.int64) & 0xFFFFFFFF)
        del n_d, nt_d
        p1 = torch.argsort(sec1)
        h_ord = h_ord[p1]
        sec1 = sec1[p1]
        w_d = w_d[p1]
        del p1
        p2 = torch.argsort(h_ord, stable=True)
        h_ord = h_ord[p2]
        sec1 = sec1[p2]
        w_d = w_d[p2]
        del p2

        n_tot = int(h_ord.numel())
        chg1 = torch.empty(n_tot, dtype=torch.bool, device=exec_dev)
        chg1[0] = True
        if n_tot > 1:
            chg1[1:] = (h_ord[1:] != h_ord[:-1]) | (sec1[1:] != sec1[:-1])
        u_idx = torch.nonzero(chg1, as_tuple=False).squeeze(1)
        uid = chg1.to(torch.int64).cumsum(0) - 1
        m_u = int(u_idx.numel())
        u_w = torch.zeros(m_u, dtype=torch.int32, device=exec_dev).scatter_add_(0, uid, w_d)
        u_h_ord = h_ord[u_idx]
        u_sec1 = sec1[u_idx]
        u_n = (u_sec1 >> 32).to(torch.uint8)
        u_nt = (u_sec1 & 0xFFFFFFFF).to(torch.int32)
        del h_ord, sec1, w_d, chg1, u_idx, uid, u_sec1

        # Step B: Sort within each (h_ord, n) group by descending count u_w, ties by ascending u_nt
        sec2 = ((-u_w.to(torch.int64)) << 32) | (u_nt.to(torch.int64) & 0xFFFFFFFF)
        q1 = torch.argsort(sec2)
        u_h_ord = u_h_ord[q1]
        u_n = u_n[q1]
        u_nt = u_nt[q1]
        u_w = u_w[q1]
        del q1, sec2
        q2 = torch.argsort(u_n, stable=True)
        u_h_ord = u_h_ord[q2]
        u_n = u_n[q2]
        u_nt = u_nt[q2]
        u_w = u_w[q2]
        del q2
        q3 = torch.argsort(u_h_ord, stable=True)
        u_h_ord = u_h_ord[q3]
        u_n = u_n[q3]
        u_nt = u_nt[q3]
        u_w = u_w[q3]
        del q3

        g_chg = torch.empty(m_u, dtype=torch.bool, device=exec_dev)
        g_chg[0] = True
        if m_u > 1:
            g_chg[1:] = (u_h_ord[1:] != u_h_ord[:-1]) | (u_n[1:] != u_n[:-1])
        g_starts = torch.nonzero(g_chg, as_tuple=False).squeeze(1)
        m_groups = int(g_starts.numel())
        g_id = g_chg.to(torch.int64).cumsum(0) - 1
        g_counts = torch.zeros(m_groups, dtype=torch.int32, device=exec_dev).scatter_add_(0, g_id, u_w)
        g_ends = torch.empty(m_groups, dtype=torch.int64, device=exec_dev)
        if m_groups > 1:
            g_ends[:-1] = g_starts[1:]
        g_ends[-1] = m_u
        g_len = g_ends - g_starts

        tk_ids = torch.full((m_groups, self.topk), -1, dtype=torch.int32, device=exec_dev)
        tk_cnts = torch.zeros((m_groups, self.topk), dtype=torch.int32, device=exec_dev)
        for k in range(self.topk):
            mk = g_len > k
            if not bool(mk.any().item()):
                break
            sk = g_starts[mk] + k
            tk_ids[mk, k] = u_nt[sk]
            tk_cnts[mk, k] = u_w[sk].clamp(0, 65535).to(torch.int32)

        raw_keys_i64 = (u_h_ord[g_starts] ^ sign_flip).cpu().numpy()
        self.keys = np.ascontiguousarray(raw_keys_i64.view(np.uint64), dtype=np.uint64)
        self.lengths = np.ascontiguousarray(u_n[g_starts].cpu().numpy(), dtype=np.uint8)
        self.counts = np.ascontiguousarray(g_counts.clamp(0, 0x7FFFFFFF).cpu().numpy(), dtype=np.uint32)
        self.topk_ids = np.ascontiguousarray(tk_ids.cpu().numpy(), dtype=np.int32)
        self.topk_counts = np.ascontiguousarray(tk_cnts.cpu().numpy(), dtype=np.uint16)

        del u_h_ord, u_n, u_nt, u_w, g_chg, g_starts, g_id, g_counts, g_ends, g_len, tk_ids, tk_cnts
        if exec_dev.type == "cuda":
            torch.cuda.empty_cache()
        return m_groups

    def compile(self, *, device: Optional[torch.device] = None) -> int:
        """Compile staged flat tensors into sorted arrays via CUDA/CPU radix sorting."""
        if not self._stage_h:
            return int(self.keys.shape[0]) if self.keys is not None else 0

        h_parts: list[torch.Tensor] = list(self._stage_h)
        n_parts: list[torch.Tensor] = list(self._stage_n)
        nt_parts: list[torch.Tensor] = list(self._stage_nt)
        w_parts: list[torch.Tensor] = [torch.ones(int(t.numel()), dtype=torch.int32) for t in self._stage_h]
        self._stage_h.clear()
        self._stage_n.clear()
        self._stage_nt.clear()
        self._stage_count = 0
        gc.collect()

        # Merge existing compiled entries if incremental ingest occurred
        if (
            self.keys is not None
            and self.lengths is not None
            and self.topk_ids is not None
            and self.topk_counts is not None
            and self.keys.size > 0
        ):
            k_width = int(self.topk_ids.shape[1])
            ok_h = torch.from_numpy(self.keys.view(np.int64)).unsqueeze(1).expand(-1, k_width)
            ok_n = torch.from_numpy(self.lengths).unsqueeze(1).expand(-1, k_width)
            ok_nt = torch.from_numpy(self.topk_ids)
            ok_w = torch.from_numpy(self.topk_counts.astype(np.int32, copy=False))
            valid_old = (ok_nt >= 0) & (ok_w > 0)
            if bool(valid_old.any().item()):
                h_parts.append(ok_h[valid_old])
                n_parts.append(ok_n[valid_old])
                nt_parts.append(ok_nt[valid_old])
                w_parts.append(ok_w[valid_old])

        h_all = torch.cat(h_parts, dim=0)
        n_all = torch.cat(n_parts, dim=0)
        nt_all = torch.cat(nt_parts, dim=0)
        w_all = torch.cat(w_parts, dim=0)
        del h_parts, n_parts, nt_parts, w_parts

        if h_all.numel() == 0:
            self.keys = np.empty((0,), dtype=np.uint64)
            self.lengths = np.empty((0,), dtype=np.uint8)
            self.counts = np.empty((0,), dtype=np.uint32)
            self.topk_ids = np.empty((0, self.topk), dtype=np.int32)
            self.topk_counts = np.empty((0, self.topk), dtype=np.uint16)
            return 0

        exec_dev = (
            device
            if device is not None
            else (torch.device("cuda") if (torch.cuda.is_available() and h_all.numel() >= 100_000) else torch.device("cpu"))
        )
        try:
            return self._compile_on_device(h_all, n_all, nt_all, w_all, exec_dev)
        except torch.cuda.OutOfMemoryError:
            if exec_dev.type == "cuda":
                torch.cuda.empty_cache()
                return self._compile_on_device(h_all, n_all, nt_all, w_all, torch.device("cpu"))
            raise

    def save(self, dir_path: str | Path) -> Path:
        root = Path(dir_path)
        root.mkdir(parents=True, exist_ok=True)
        self.compile()
        keys = self.keys if self.keys is not None else np.empty((0,), dtype=np.uint64)
        lengths = self.lengths if self.lengths is not None else np.empty((0,), dtype=np.uint8)
        counts = self.counts if self.counts is not None else np.empty((0,), dtype=np.uint32)
        tk_ids = self.topk_ids if self.topk_ids is not None else np.empty((0, self.topk), dtype=np.int32)
        tk_cnts = self.topk_counts if self.topk_counts is not None else np.empty((0, self.topk), dtype=np.uint16)

        _atomic_save_npy(root / "keys.npy", keys)
        _atomic_save_npy(root / "lengths.npy", lengths)
        _atomic_save_npy(root / "counts.npy", counts)
        _atomic_save_npy(root / "topk_ids.npy", tk_ids)
        _atomic_save_npy(root / "topk_counts.npy", tk_cnts)
        _atomic_write_json(
            root / "suffix_meta.json",
            {
                "min_n": self.min_n,
                "max_n": self.max_n,
                "topk": self.topk,
                "num_entries": int(keys.shape[0]),
            },
        )
        return root

    @classmethod
    def load(cls, dir_path: str | Path) -> "VariableSuffixMemory":
        root = Path(dir_path)
        meta = json.loads((root / "suffix_meta.json").read_text(encoding="utf-8"))
        obj = cls(min_n=int(meta["min_n"]), max_n=int(meta["max_n"]), topk=int(meta["topk"]))
        obj.keys = np.load(root / "keys.npy", allow_pickle=False).astype(np.uint64, copy=False)
        obj.lengths = np.load(root / "lengths.npy", allow_pickle=False).astype(np.uint8, copy=False)
        obj.counts = np.load(root / "counts.npy", allow_pickle=False).astype(np.uint32, copy=False)
        obj.topk_ids = np.load(root / "topk_ids.npy", allow_pickle=False).astype(np.int32, copy=False)
        obj.topk_counts = np.load(root / "topk_counts.npy", allow_pickle=False).astype(np.uint16, copy=False)
        return obj

    def _find_entry(self, key_hash: int, n: int) -> Optional[int]:
        if self.keys is None or self.lengths is None or self.keys.shape[0] == 0:
            return None
        target = np.uint64(key_hash)
        pos = int(np.searchsorted(self.keys, target, side="left"))
        M = int(self.keys.shape[0])
        while pos < M and self.keys[pos] == target:
            if int(self.lengths[pos]) == n:
                return pos
            pos += 1
        return None

    @torch.no_grad()
    def lookup_longest_match(
        self,
        input_ids: torch.Tensor,
        vocab_size: int,
        *,
        start_pos: int = 0,
        canonical_map: Optional[np.ndarray] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Find longest matching suffix [t-n : t] per position, returning (ids, probs, conf)."""
        self.compile()
        B, T_in = input_ids.shape
        start = max(0, int(start_pos))
        T_out = max(0, T_in - start)
        dev = input_ids.device
        v_lim = max(1, int(vocab_size))

        if self.keys is None or self.keys.shape[0] == 0 or T_out == 0:
            return (
                torch.full((B, T_out, self.topk), -1, dtype=torch.long, device=dev),
                torch.zeros((B, T_out, self.topk), dtype=torch.float32, device=dev),
                torch.zeros((B, T_out), dtype=torch.float32, device=dev),
            )

        assert self.counts is not None and self.topk_ids is not None and self.topk_counts is not None
        ids_cpu = input_ids.detach().cpu().numpy().astype(np.int64, copy=False)
        if canonical_map is not None and canonical_map.size > 0:
            clip_ids = np.clip(ids_cpu, 0, canonical_map.shape[0] - 1)
            key_arr = canonical_map[clip_ids]
        else:
            key_arr = ids_cpu

        out_ids = torch.full((B, T_out, self.topk), -1, dtype=torch.long)
        out_probs = torch.zeros((B, T_out, self.topk), dtype=torch.float32)
        out_conf = torch.zeros((B, T_out), dtype=torch.float32)
        norm_len = float(max(6, self.max_n))

        for b in range(B):
            row_keys = key_arr[b].tolist()
            for t in range(start, T_in):
                # Predict next token given prefix ending at index t (window input_ids[b, :t+1])
                avail = t + 1
                if avail < self.min_n:
                    continue
                pos_out = t - start
                max_span = min(self.max_n, avail)
                for n in range(max_span, self.min_n - 1, -1):
                    h = _hash_ngram_64(row_keys[avail - n : avail], n)
                    idx = self._find_entry(h, n)
                    if idx is None:
                        continue
                    total_c = max(1, int(self.counts[idx]))
                    tk_i = self.topk_ids[idx]
                    tk_c = self.topk_counts[idx]
                    valid_mask = (tk_i >= 0) & (tk_i < v_lim) & (tk_c > 0)
                    if not np.any(valid_mask):
                        continue
                    top1_c = int(np.max(tk_c[valid_mask]))
                    purity = float(top1_c) / float(total_c)
                    conf = min(1.0, (float(n) / norm_len) * max(0.25, purity))
                    probs_row = np.where(valid_mask, tk_c.astype(np.float32), 0.0)
                    p_sum = float(probs_row.sum())
                    if p_sum <= 0.0:
                        continue
                    probs_row = probs_row / p_sum
                    out_ids[b, pos_out] = torch.from_numpy(np.where(valid_mask, tk_i, -1).astype(np.int64))
                    out_probs[b, pos_out] = torch.from_numpy(probs_row.astype(np.float32))
                    out_conf[b, pos_out] = float(conf)
                    break

        return out_ids.to(dev), out_probs.to(dev), out_conf.to(dev)

    def stats(self) -> dict[str, Any]:
        return {
            "min_n": self.min_n,
            "max_n": self.max_n,
            "topk": self.topk,
            "num_entries": len(self),
        }


class DomainCartridgeRouter:
    """Route queries across domain-isolated DeltaNetCartridgeBanks (stem, math, code, wiki)."""

    def __init__(self) -> None:
        self.banks: dict[str, DeltaNetCartridgeBank] = {}

    def register_domain(self, name: str, bank: DeltaNetCartridgeBank) -> None:
        key = str(name).strip().lower()
        if not key:
            raise ValueError("Domain name must be non-empty")
        self.banks[key] = bank

    def load_domains(self, root_dir: str | Path, *, max_loaded_per_domain: int = 8) -> dict[str, int]:
        root = Path(root_dir)
        loaded: dict[str, int] = {}
        if not root.is_dir():
            return loaded
        for sub in sorted(root.iterdir()):
            if sub.is_dir() and (sub / "bank_meta.json").is_file():
                bank = DeltaNetCartridgeBank.load(sub, max_loaded=max_loaded_per_domain)
                self.register_domain(sub.name, bank)
                loaded[sub.name.lower()] = bank.num_clusters
        return loaded

    def select_and_blend(
        self,
        prelude_hidden: torch.Tensor,
        basis: torch.Tensor,
        *,
        domain: Optional[str] = None,
        top_k: int = 2,
        min_sim: float = 0.15,
        temperature: float = 0.10,
    ) -> tuple[Optional[DeltaNetMemoryCartridge], dict[str, Any]]:
        """Blend top cartridges within a pinned domain or from the highest-aligned domain bank."""
        if not self.banks:
            return None, {"domain": None, "routes": []}

        if domain is not None:
            key = str(domain).strip().lower()
            bank = self.banks.get(key)
            if bank is None:
                return None, {"domain": key, "routes": [], "missing": True}
            cart, routes = bank.select_and_blend(
                prelude_hidden,
                basis,
                top_k=top_k,
                min_sim=min_sim,
                temperature=temperature,
            )
            return cart, {"domain": key, "routes": routes}

        best_score = -1e9
        best_domain: Optional[str] = None
        best_cart: Optional[DeltaNetMemoryCartridge] = None
        best_routes: list[dict[str, Any]] = []
        for dom_name, bank in self.banks.items():
            cart, routes = bank.select_and_blend(
                prelude_hidden,
                basis,
                top_k=top_k,
                min_sim=min_sim,
                temperature=temperature,
            )
            if cart is None or not routes:
                continue
            top_sim = max(float(r.get("sim", 0.0)) for r in routes)
            if top_sim > best_score:
                best_score = top_sim
                best_domain = dom_name
                best_cart = cart
                best_routes = routes

        return best_cart, {"domain": best_domain, "routes": best_routes}

    def stats(self) -> dict[str, Any]:
        return {
            "domains": {name: bank.stats() for name, bank in self.banks.items()},
            "num_domains": len(self.banks),
        }


@torch.no_grad()
def retrieve_rag_context(
    model: Any,
    tokenizer: Any,
    memory: Any,
    query_text: str,
    *,
    top_k: int = 2,
    nprobe: int = 8,
    min_similarity: float = 0.32,
    max_chars: int = 420,
) -> str:
    """Query NVMeDenseSemanticIndex with query text and format unique retrieved snippets in <memory> tags."""
    sem_idx = getattr(memory, "semantic_index", None) if memory is not None else None
    basis = getattr(memory, "basis", None) if memory is not None else None
    if sem_idx is None or basis is None or len(sem_idx) == 0 or not hasattr(model, "token_embed"):
        return ""
    q_txt = str(query_text or "").strip()
    if not q_txt or tokenizer is None:
        return ""
    enc = tokenizer.encode(q_txt)
    ids = [int(x) for x in (enc.ids if hasattr(enc, "ids") else enc)]
    if not ids:
        return ""

    emb_w = model.token_embed.weight
    v_lim = max(1, int(emb_w.size(0)))
    ids_t = torch.tensor([i % v_lim for i in ids[:128]], dtype=torch.long, device=emb_w.device)
    pooled = emb_w[ids_t].detach().float().mean(dim=0, keepdim=True)
    basis_f32 = basis.detach().to(device=emb_w.device, dtype=torch.float32)
    q_np = torch.matmul(pooled, basis_f32).float().cpu().numpy()

    k_req = max(1, int(top_k))
    hits_batch = sem_idx.search(
        q_np,
        top_k=max(8, k_req * 4),
        nprobe=max(1, int(nprobe)),
        min_similarity=float(min_similarity),
        fetch_texts=True,
    )
    hits = hits_batch[0] if hits_batch else []
    snippets: list[str] = []
    seen: set[str] = set()
    budget = max(80, int(max_chars))
    used = 0
    for hit in hits:
        snip = " ".join(str(hit.get("text") or "").split()).strip()
        if not snip or snip in seen:
            continue
        seen.add(snip)
        room = budget - used
        if room <= 24:
            break
        if len(snip) > room:
            snip = snip[:room].rstrip()
        snippets.append(f"- {snip}")
        used += len(snip) + 3
        if len(snippets) >= k_req:
            break

    if not snippets:
        return ""
    return "<memory>\n" + "\n".join(snippets) + "\n</memory>"

"""Lucid Machines Junkie v3 Memory-CPU core modules:
1. CALMMemoryLogitFuser: CALM margin/entropy-gated sparse logit fusion over injected memory tokens.
2. DeltaNetCartridgeBank: Topic-clustered fast-weight recurrent cartridge router & blender.
3. JEVEpisodicCrossAttention: Full-dimension episodic latent cross-attention before Coda decoding.
"""

from __future__ import annotations

import json
import math
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .engram_memory import DeltaNetMemoryCartridge
from .norms import RMSNorm


class CALMMemoryLogitFuser(nn.Module):
    """Fuse model logits with non-parametric memory distributions gated by CALM confidence."""

    def __init__(
        self,
        *,
        max_lambda: float = 0.35,
        margin_threshold: float = 0.25,
        entropy_threshold: float = 0.35,
        margin_slope: float = 6.0,
        entropy_slope: float = 4.0,
        gate_bias: float = -0.5,
        surprise_threshold: float = 0.25,
        surprise_slope: float = 2.5,
    ) -> None:
        super().__init__()
        self.max_lambda = float(max_lambda)
        self.margin_threshold = nn.Parameter(torch.tensor(float(margin_threshold)))
        self.entropy_threshold = nn.Parameter(torch.tensor(float(entropy_threshold)))
        self.margin_slope = nn.Parameter(torch.tensor(float(margin_slope)))
        self.entropy_slope = nn.Parameter(torch.tensor(float(entropy_slope)))
        self.gate_bias = nn.Parameter(torch.tensor(float(gate_bias)))
        self.surprise_threshold = nn.Parameter(torch.tensor(float(surprise_threshold)))
        self.surprise_slope = nn.Parameter(torch.tensor(float(surprise_slope)))

    def forward(
        self,
        logits: torch.Tensor,
        tok_ids: torch.Tensor,
        tok_probs: torch.Tensor,
        mem_conf: torch.Tensor,
        jev_surprise: Optional[torch.Tensor | float] = None,
        max_lambda_override: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, V = logits.shape
        eff_max_lambda = float(max_lambda_override) if max_lambda_override is not None else float(self.max_lambda)
        if V <= 1 or eff_max_lambda <= 0.0:
            zeros = torch.zeros((B, T), device=logits.device, dtype=torch.float32)
            return logits, zeros

        logits_f = logits.float()
        probs = F.softmax(logits_f, dim=-1)
        top2 = torch.topk(probs, k=min(2, V), dim=-1).values
        margin = (top2[..., 0] - top2[..., 1]) if top2.size(-1) >= 2 else top2[..., 0]
        log_probs = F.log_softmax(logits_f, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1) / max(1e-6, math.log(float(V)))

        dev = logits.device
        gate_logit = (
            self.margin_slope.to(dev) * (self.margin_threshold.to(dev) - margin)
            + self.entropy_slope.to(dev) * (entropy - self.entropy_threshold.to(dev))
            + self.gate_bias.to(dev)
        )
        if jev_surprise is not None:
            if isinstance(jev_surprise, torch.Tensor):
                surp_raw = jev_surprise.detach().to(device=dev, dtype=torch.float32)
                if surp_raw.ndim == 0:
                    surp_t = surp_raw.expand(B, T)
                elif surp_raw.ndim == 1:
                    surp_t = surp_raw.view(-1, 1).expand(B, T)
                else:
                    surp_t = surp_raw.expand(B, T)
            else:
                surp_t = torch.full((B, T), float(jev_surprise), device=dev, dtype=torch.float32)
            gate_logit = gate_logit + self.surprise_slope.to(dev) * (surp_t - self.surprise_threshold.to(dev))
        lam = eff_max_lambda * mem_conf.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0) * torch.sigmoid(gate_logit)

        # Avoid modifying tokens that have zero memory contribution
        if not bool((lam > 1e-6).any().item()):
            return logits, lam

        ids_dev = tok_ids.to(device=dev, dtype=torch.long)
        probs_dev = tok_probs.to(device=dev, dtype=torch.float32).clamp_min(0.0)
        valid = (ids_dev >= 0) & (ids_dev < V) & (probs_dev > 0.0)
        safe_ids = torch.where(valid, ids_dev, 0)
        safe_probs = torch.where(valid, probs_dev, 0.0)
        p_sum = safe_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        norm_mem_p = safe_probs / p_sum

        fused_probs = probs * (1.0 - lam).unsqueeze(-1)
        fused_probs = fused_probs.scatter_add(-1, safe_ids, lam.unsqueeze(-1) * norm_mem_p)
        fused_logits = torch.log(fused_probs.clamp_min(1e-9)).to(dtype=logits.dtype)
        return fused_logits, lam


class DeltaNetCartridgeBank:
    """Topic-clustered bank of sharp DeltaNet memory cartridges with fast centroid lookup."""

    def __init__(self, bank_dir: str | Path | None = None, *, max_loaded: int = 8) -> None:
        self.bank_dir = Path(bank_dir) if bank_dir is not None else None
        self.max_loaded = max(1, int(max_loaded))
        self.centroids: Optional[np.ndarray] = None  # [N, R] float32 unit norm
        self.counts: np.ndarray = np.empty((0,), dtype=np.int64)
        self.filenames: list[str] = []
        self._cache: OrderedDict[int, DeltaNetMemoryCartridge] = OrderedDict()

    @property
    def num_clusters(self) -> int:
        return len(self.filenames)

    @staticmethod
    def _unit_vec(vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v))
        return (v / n) if n > 1e-8 else np.zeros_like(v)

    def _get_cartridge(self, idx: int) -> Optional[DeltaNetMemoryCartridge]:
        if idx in self._cache:
            self._cache.move_to_end(idx)
            return self._cache[idx]
        if self.bank_dir is None or idx < 0 or idx >= len(self.filenames):
            return None
        c_path = self.bank_dir / self.filenames[idx]
        if not c_path.is_file():
            return None
        cart = DeltaNetMemoryCartridge.load(c_path)
        self._cache[idx] = cart
        while len(self._cache) > self.max_loaded:
            ev_idx, ev_cart = self._cache.popitem(last=False)
            if self.bank_dir is not None and 0 <= ev_idx < len(self.filenames):
                self.bank_dir.mkdir(parents=True, exist_ok=True)
                ev_cart.save(self.bank_dir / self.filenames[ev_idx])
        return cart

    def register_cartridge(
        self,
        centroid_vec: np.ndarray,
        cartridge: DeltaNetMemoryCartridge,
        *,
        count: int = 1,
    ) -> int:
        """Append a pre-built cartridge + centroid directly into the bank."""
        u = self._unit_vec(centroid_vec)
        idx = len(self.filenames)
        fname = f"cartridge_{idx:03d}.pt"
        self.filenames.append(fname)
        self.counts = np.append(self.counts, np.int64(max(1, int(count))))
        if self.centroids is None or self.centroids.size == 0:
            self.centroids = u[None, :]
        else:
            self.centroids = np.vstack([self.centroids, u[None, :]])
        self._cache[idx] = cartridge
        if self.bank_dir is not None:
            self.bank_dir.mkdir(parents=True, exist_ok=True)
            cartridge.save(self.bank_dir / fname)
        return idx

    def assign_or_create_cluster(
        self,
        vec_r: np.ndarray,
        *,
        max_cartridges: int = 64,
        min_sim: float = 0.35,
        template: Optional[DeltaNetMemoryCartridge] = None,
    ) -> int:
        """Assign an incoming topic latent to the closest cluster or allocate a new cluster."""
        u = self._unit_vec(vec_r)
        if self.centroids is not None and self.centroids.shape[0] > 0:
            sims = self.centroids @ u
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])
            if best_sim >= float(min_sim) or self.centroids.shape[0] >= max(1, int(max_cartridges)):
                c_old = int(self.counts[best_idx])
                alpha = 1.0 / float(min(c_old + 1, 256))
                updated = self._unit_vec((1.0 - alpha) * self.centroids[best_idx] + alpha * u)
                self.centroids[best_idx] = updated
                self.counts[best_idx] = c_old + 1
                return best_idx

        cart = (
            DeltaNetMemoryCartridge(
                preset=template.preset,
                hidden_dim=template.hidden_dim,
                num_heads=template.num_heads,
                head_dim=template.head_dim,
                use_delta_rule=template.use_delta_rule,
            )
            if template is not None
            else DeltaNetMemoryCartridge()
        )
        return self.register_cartridge(u, cart, count=1)

    def get_or_init_cartridge(self, cluster_idx: int, template: DeltaNetMemoryCartridge) -> DeltaNetMemoryCartridge:
        cart = self._get_cartridge(cluster_idx)
        if cart is None:
            cart = DeltaNetMemoryCartridge(
                preset=template.preset,
                hidden_dim=template.hidden_dim,
                num_heads=template.num_heads,
                head_dim=template.head_dim,
                use_delta_rule=template.use_delta_rule,
            )
            self._cache[cluster_idx] = cart
        return cart

    def select_and_blend(
        self,
        prelude_hidden: torch.Tensor,
        basis: torch.Tensor,
        *,
        top_k: int = 2,
        min_sim: float = 0.15,
        temperature: float = 0.10,
        blend_mode: str = "interference",
    ) -> tuple[Optional[DeltaNetMemoryCartridge], list[dict[str, Any]]]:
        """Select top-K topic cartridges by cosine alignment and blend their recurrent states."""
        if self.centroids is None or self.centroids.shape[0] == 0 or not self.filenames:
            return None, []
        with torch.no_grad():
            pooled = prelude_hidden.detach().float().mean(dim=(0, 1))  # [D]
            q_r = torch.matmul(
                pooled, basis.to(device=pooled.device, dtype=torch.float32)
            ).float().cpu().numpy()
        q_u = self._unit_vec(q_r)
        sims = self.centroids @ q_u
        k_eff = min(max(1, int(top_k)), int(sims.shape[0]))
        order = np.argsort(-sims)[:k_eff]
        kept = [int(i) for i in order if float(sims[i]) >= float(min_sim)]
        if not kept:
            return None, []

        kept_sims = np.asarray([sims[i] for i in kept], dtype=np.float32)
        scaled = (kept_sims - np.max(kept_sims)) / max(1e-4, float(temperature))
        exps = np.exp(scaled)
        weights = (exps / np.maximum(exps.sum(), 1e-8)).tolist()

        carts: list[DeltaNetMemoryCartridge] = []
        valid_weights: list[float] = []
        routes: list[dict[str, Any]] = []
        for idx, w in zip(kept, weights):
            c = self._get_cartridge(idx)
            if c is None:
                continue
            carts.append(c)
            valid_weights.append(float(w))
            routes.append({"cluster": idx, "file": self.filenames[idx], "sim": round(float(sims[idx]), 4), "weight": round(float(w), 4)})
        if not carts:
            return None, []
        blended = (
            carts[0]
            if len(carts) == 1
            else DeltaNetMemoryCartridge.blend(carts, weights=valid_weights, mode=blend_mode)
        )
        return blended, routes

    def compress_bank(
        self,
        rank: int = 24,
        *,
        min_energy: float = 0.0,
        save_in_place: bool = True,
    ) -> dict[str, Any]:
        """Compress every cartridge in the bank into low-rank tensor factors."""
        before_total = 0
        after_total = 0
        energies: list[float] = []
        processed = 0
        for idx, fname in enumerate(self.filenames):
            cart = self._get_cartridge(idx)
            if cart is None:
                continue
            stats = cart.compress_low_rank(rank=int(rank), min_energy=float(min_energy))
            before_total += int(stats["before_bytes"])
            after_total += int(stats["after_bytes"])
            energies.append(float(stats["mean_energy_retained"]))
            processed += 1
            if save_in_place and self.bank_dir is not None:
                self.bank_dir.mkdir(parents=True, exist_ok=True)
                cart.save(self.bank_dir / fname)
        ratio = (float(before_total) / float(after_total)) if after_total > 0 else 1.0
        mean_energy = (sum(energies) / float(len(energies))) if energies else 1.0
        return {
            "num_cartridges": processed,
            "before_bytes": before_total,
            "after_bytes": after_total,
            "compression_ratio": round(ratio, 4),
            "mean_energy_retained": round(mean_energy, 6),
        }

    def save(self, dir_path: str | Path) -> Path:
        root = Path(dir_path)
        root.mkdir(parents=True, exist_ok=True)
        self.bank_dir = root
        for idx, fname in enumerate(self.filenames):
            if idx in self._cache:
                self._cache[idx].save(root / fname)
        cent = self.centroids if self.centroids is not None else np.empty((0, 0), dtype=np.float32)
        tmp_c = root / "centroids.npy.tmp"
        with open(tmp_c, "wb") as fp:
            np.save(fp, cent.astype(np.float32, copy=False), allow_pickle=False)
        os.replace(tmp_c, root / "centroids.npy")
        meta = {
            "num_clusters": len(self.filenames),
            "filenames": list(self.filenames),
            "counts": [int(x) for x in self.counts.tolist()],
            "max_loaded": self.max_loaded,
        }
        tmp_m = root / "bank_meta.json.tmp"
        tmp_m.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp_m, root / "bank_meta.json")
        return root

    @classmethod
    def load(cls, dir_path: str | Path, *, max_loaded: int = 8) -> "DeltaNetCartridgeBank":
        root = Path(dir_path)
        meta = json.loads((root / "bank_meta.json").read_text(encoding="utf-8"))
        bank = cls(root, max_loaded=int(max_loaded or meta.get("max_loaded", 8)))
        bank.filenames = [str(f) for f in meta.get("filenames", [])]
        bank.counts = np.asarray(meta.get("counts", [1] * len(bank.filenames)), dtype=np.int64)
        c_path = root / "centroids.npy"
        if c_path.is_file():
            cent = np.load(c_path, allow_pickle=False).astype(np.float32, copy=False)
            bank.centroids = cent if cent.size > 0 else None
        return bank

    def stats(self) -> dict[str, Any]:
        return {
            "num_clusters": len(self.filenames),
            "total_assignments": int(self.counts.sum()) if self.counts.size else 0,
            "cached_in_ram": len(self._cache),
        }


class JEVEpisodicCrossAttention(nn.Module):
    """Cross-attend hidden states against retrieved full-dimension episodic latent slots."""

    def __init__(self, hidden_dim: int, num_heads: int = 8, *, max_rel_norm: float = 0.25) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        h_eff = max(1, int(num_heads))
        while self.hidden_dim % h_eff != 0 and h_eff > 1:
            h_eff -= 1
        self.num_heads = h_eff
        self.head_dim = self.hidden_dim // self.num_heads
        self.max_rel_norm = float(max_rel_norm)

        self.q_norm = RMSNorm(self.hidden_dim)
        self.kv_norm = RMSNorm(self.hidden_dim)
        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.cross_scale = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        h: torch.Tensor,
        mem_latents: Optional[torch.Tensor],
        mem_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mem_latents is None or mem_latents.numel() == 0 or mem_latents.size(1) == 0:
            return torch.zeros_like(h)

        B, T, D = h.shape
        K_m = mem_latents.size(1)
        if mem_mask is not None:
            has_any = mem_mask.any(dim=1)  # [B]
            if not bool(has_any.any().item()):
                return torch.zeros_like(h)
        else:
            has_any = None

        qn = self.q_norm(h)
        kv = self.kv_norm(mem_latents.to(device=h.device, dtype=h.dtype))

        q = self.q_proj(qn).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv).view(B, K_m, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(B, K_m, self.num_heads, self.head_dim).transpose(1, 2)

        attn_mask: Optional[torch.Tensor] = None
        if mem_mask is not None:
            safe_mask = mem_mask.to(device=h.device, dtype=torch.bool).clone()
            # Unmask slot 0 on all-empty batch rows before SDPA to avoid NaN softmax, then zero out below
            empty_rows = ~safe_mask.any(dim=1)
            if bool(empty_rows.any().item()):
                safe_mask[empty_rows, 0] = True
            attn_mask = safe_mask.view(B, 1, 1, K_m)

        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, D)
        raw_delta = self.out_proj(ctx)
        if has_any is not None and not bool(has_any.all().item()):
            raw_delta = raw_delta * has_any.view(B, 1, 1).to(dtype=raw_delta.dtype)

        scaled = torch.tanh(self.cross_scale).to(dtype=torch.float32) * raw_delta.float()
        if self.max_rel_norm > 0.0:
            # Safe epsilon inside sqrt prevents 0 * inf = NaN when cross_scale == 0.0
            h_rms = (h.float().pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
            d_rms = (scaled.pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
            cap = float(self.max_rel_norm) * h_rms
            clamp_scale = torch.clamp(cap / d_rms, max=1.0).detach()
            scaled = scaled * clamp_scale
        return scaled.to(dtype=h.dtype)

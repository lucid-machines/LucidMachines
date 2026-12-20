"""Three-tier LRU MoE expert pager: GPU VRAM (Hot) -> Pinned RAM (Warm) -> Disk mmap (Cold).

Designed to serve and adapt large sparse MoE checkpoints inside tight laptop VRAM budgets
(e.g. 8 GB RTX 5070 Laptop) by keeping only actively routed experts resident in GPU memory,
retaining recently evicted experts in pinned host RAM for async DMA promotion over a dedicated
CUDA transfer stream, and lazily reading cold experts from per-expert SafeTensors files.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ExpertKey = tuple[int, int]
ExpertState = dict[str, torch.Tensor]


def _expert_filename(layer_idx: int, expert_idx: int) -> str:
    return f"layer_{int(layer_idx)}_expert_{int(expert_idx)}.safetensors"


class TieredMoEExpertPager:
    """Thread-safe Hot (VRAM) / Warm (pinned host RAM) / Cold (disk mmap) MoE expert cache."""

    def __init__(
        self,
        store_dir: str | Path,
        *,
        device: str | torch.device | None = None,
        max_gpu_experts: int = 16,
        max_ram_experts: int = 64,
        pin_memory: bool | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.max_gpu_experts = max(1, int(max_gpu_experts))
        self.max_ram_experts = max(0, int(max_ram_experts))
        self._is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.pin_memory = bool(self._is_cuda) if pin_memory is None else (bool(pin_memory) and self._is_cuda)
        self.dtype = dtype

        self._lock = threading.RLock()
        self._hot: OrderedDict[ExpertKey, ExpertState] = OrderedDict()
        self._warm: OrderedDict[ExpertKey, ExpertState] = OrderedDict()
        self._inflight_gpu: dict[ExpertKey, tuple[ExpertState, torch.cuda.Event]] = {}
        self._cold_paths: dict[ExpertKey, Path] = {}

        self._transfer_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=self.device) if self._is_cuda else None
        )

        # Telemetry counters
        self.hot_hits = 0
        self.warm_hits = 0
        self.cold_hits = 0
        self.hot_evictions = 0
        self.warm_evictions = 0
        self.prefetches_queued = 0

        self._index_cold_store()

    def _index_cold_store(self) -> None:
        self._cold_paths.clear()
        if not self.store_dir.exists():
            return
        manifest_path = self.store_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                for entry in manifest.get("experts", []):
                    key = (int(entry["layer_idx"]), int(entry["expert_idx"]))
                    fpath = self.store_dir / str(entry["file"])
                    if fpath.is_file():
                        self._cold_paths[key] = fpath
                return
            except Exception:
                pass
        for path in sorted(self.store_dir.glob("layer_*_expert_*.safetensors")):
            stem = path.stem
            try:
                parts = stem.split("_")
                layer_idx = int(parts[1])
                expert_idx = int(parts[3])
                self._cold_paths[(layer_idx, expert_idx)] = path
            except (IndexError, ValueError):
                continue

    @staticmethod
    def save_expert_store(
        store_dir: str | Path,
        expert_states: Mapping[ExpertKey, Mapping[str, torch.Tensor]],
    ) -> Path:
        """Persist per-expert state dicts as individual mmap-friendly ``.safetensors`` files."""
        out_dir = Path(store_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, int | str]] = []
        for (layer_idx, expert_idx), state in sorted(expert_states.items()):
            fname = _expert_filename(layer_idx, expert_idx)
            fpath = out_dir / fname
            cpu_state = {k: v.detach().to(device="cpu").contiguous() for k, v in state.items()}
            save_file(cpu_state, str(fpath))
            entries.append(
                {
                    "layer_idx": int(layer_idx),
                    "expert_idx": int(expert_idx),
                    "file": fname,
                }
            )
        manifest = {"format": "lucid_moe_expert_store_v1", "experts": entries}
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return out_dir

    def _to_warm_cpu(self, state: ExpertState) -> ExpertState:
        out: ExpertState = {}
        for k, t in state.items():
            cpu_t = t.detach().to(device="cpu", non_blocking=False)
            if self.pin_memory and not cpu_t.is_pinned():
                cpu_t = cpu_t.contiguous().pin_memory()
            out[k] = cpu_t
        return out

    def _load_from_cold(self, key: ExpertKey) -> ExpertState:
        path = self._cold_paths.get(key)
        if path is None or not path.is_file():
            raise KeyError(f"Expert {key} not found in cold store {self.store_dir}")
        state: ExpertState = {}
        with safe_open(str(path), framework="pt", device="cpu") as sf:
            for name in sf.keys():
                t = sf.get_tensor(name)
                if self.dtype is not None and t.is_floating_point() and t.dtype != self.dtype:
                    t = t.to(dtype=self.dtype)
                if self.pin_memory:
                    t = t.contiguous().pin_memory()
                state[name] = t
        return state

    def _insert_warm_locked(self, key: ExpertKey, state: ExpertState) -> None:
        if self.max_ram_experts <= 0:
            return
        if key in self._warm:
            self._warm.move_to_end(key)
            return
        while len(self._warm) >= self.max_ram_experts:
            self._warm.popitem(last=False)
            self.warm_evictions += 1
        self._warm[key] = state

    def _insert_hot_locked(self, key: ExpertKey, state: ExpertState) -> None:
        if key in self._hot:
            self._hot.move_to_end(key)
            return
        while len(self._hot) >= self.max_gpu_experts:
            evicted_key, evicted_state = self._hot.popitem(last=False)
            self.hot_evictions += 1
            if self.max_ram_experts > 0 and evicted_key not in self._warm:
                self._insert_warm_locked(evicted_key, self._to_warm_cpu(evicted_state))
        self._hot[key] = state

    def _copy_to_device(self, state: ExpertState, *, async_stream: bool = False) -> ExpertState:
        if not self._is_cuda:
            return {
                k: (v.to(device=self.device, dtype=self.dtype) if (self.dtype is not None and v.is_floating_point()) else v.to(device=self.device))
                for k, v in state.items()
            }
        if async_stream and self._transfer_stream is not None:
            with torch.cuda.stream(self._transfer_stream):
                return {
                    k: v.to(
                        device=self.device,
                        dtype=(self.dtype if (self.dtype is not None and v.is_floating_point()) else None),
                        non_blocking=bool(v.is_pinned()),
                    )
                    for k, v in state.items()
                }
        return {
            k: v.to(
                device=self.device,
                dtype=(self.dtype if (self.dtype is not None and v.is_floating_point()) else None),
                non_blocking=bool(v.is_pinned()),
            )
            for k, v in state.items()
        }

    def fetch_expert(self, layer_idx: int, expert_idx: int) -> ExpertState:
        """Fetch an expert's state dict onto ``self.device``, promoting Warm/Cold -> Hot LRU."""
        key: ExpertKey = (int(layer_idx), int(expert_idx))
        with self._lock:
            if key in self._hot:
                self._hot.move_to_end(key)
                self.hot_hits += 1
                return self._hot[key]

            inflight = self._inflight_gpu.pop(key, None)
            if inflight is not None:
                dev_state, ev = inflight
                if self._is_cuda:
                    torch.cuda.current_stream(self.device).wait_event(ev)
                self._insert_hot_locked(key, dev_state)
                self.warm_hits += 1
                return dev_state

            if key in self._warm:
                warm_state = self._warm.pop(key)
                dev_state = self._copy_to_device(warm_state, async_stream=False)
                self._insert_hot_locked(key, dev_state)
                self.warm_hits += 1
                return dev_state

        # Load cold outside lock so concurrent fetches can hit Hot/Warm
        cold_state = self._load_from_cold(key)
        dev_state = self._copy_to_device(cold_state, async_stream=False)
        with self._lock:
            self.cold_hits += 1
            if self.max_ram_experts > 0 and key not in self._warm:
                # Keep a warm copy only on eviction; insert directly into Hot now
                pass
            self._insert_hot_locked(key, dev_state)
        return dev_state

    def fetch_experts(self, layer_idx: int, expert_ids: Sequence[int]) -> dict[int, ExpertState]:
        """Fetch multiple routed experts for ``layer_idx``."""
        return {int(eid): self.fetch_expert(layer_idx, int(eid)) for eid in expert_ids}

    def prefetch_experts(self, layer_idx: int, expert_ids: Sequence[int]) -> None:
        """Queue asynchronous Cold -> Warm -> GPU DMA prefetches on the dedicated CUDA stream."""
        for eid in expert_ids:
            key: ExpertKey = (int(layer_idx), int(eid))
            with self._lock:
                if key in self._hot or key in self._inflight_gpu:
                    continue
                warm_state = self._warm.get(key)
            if warm_state is None:
                if key not in self._cold_paths:
                    continue
                warm_state = self._load_from_cold(key)
                with self._lock:
                    self._insert_warm_locked(key, warm_state)
            with self._lock:
                if key in self._hot or key in self._inflight_gpu:
                    continue
                if self._is_cuda and self._transfer_stream is not None:
                    dev_state = self._copy_to_device(warm_state, async_stream=True)
                    ev = torch.cuda.Event()
                    ev.record(self._transfer_stream)
                    self._inflight_gpu[key] = (dev_state, ev)
                self.prefetches_queued += 1

    def get_telemetry(self) -> dict[str, int | float]:
        """Return tier hit/eviction counters and hit ratios."""
        with self._lock:
            total = self.hot_hits + self.warm_hits + self.cold_hits
            return {
                "hot_hits": self.hot_hits,
                "warm_hits": self.warm_hits,
                "cold_hits": self.cold_hits,
                "hot_evictions": self.hot_evictions,
                "warm_evictions": self.warm_evictions,
                "prefetches_queued": self.prefetches_queued,
                "hot_count": len(self._hot),
                "warm_count": len(self._warm),
                "cold_count": len(self._cold_paths),
                "inflight_count": len(self._inflight_gpu),
                "hit_rate_hot": (self.hot_hits / total) if total > 0 else 0.0,
                "hit_rate_hot_warm": ((self.hot_hits + self.warm_hits) / total) if total > 0 else 0.0,
            }

    def clear(self) -> None:
        """Drop all Hot/Warm cached experts (Cold store on disk remains intact)."""
        with self._lock:
            self._hot.clear()
            self._warm.clear()
            self._inflight_gpu.clear()

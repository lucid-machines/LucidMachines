from __future__ import annotations

import collections
import threading
import time
from typing import Any, Dict, Optional, Tuple

import torch


def _to_host_pinned(obj: Any, pin_memory: bool) -> Any:
    """Recursively detach and move tensors to (optionally pinned) host RAM."""
    if obj is None:
        return None
    if torch.is_tensor(obj):
        cpu_t = obj.detach().cpu()
        if pin_memory and torch.cuda.is_available():
            try:
                cpu_t = cpu_t.contiguous().pin_memory()
            except Exception:
                pass
        return cpu_t
    if isinstance(obj, tuple):
        return tuple(_to_host_pinned(x, pin_memory) for x in obj)
    if isinstance(obj, list):
        return [_to_host_pinned(x, pin_memory) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_host_pinned(v, pin_memory) for k, v in obj.items()}
    return obj


def _to_device_async(obj: Any, device: torch.device) -> Any:
    """Recursively stage tensors onto ``device`` using non-blocking DMA when pinned."""
    if obj is None:
        return None
    if torch.is_tensor(obj):
        return obj.to(device=device, non_blocking=(device.type == "cuda" and obj.is_pinned()))
    if isinstance(obj, tuple):
        return tuple(_to_device_async(x, device) for x in obj)
    if isinstance(obj, list):
        return [_to_device_async(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_device_async(v, device) for k, v in obj.items()}
    return obj


def _tensor_nbytes(obj: Any) -> int:
    """Recursively sum tensor memory footprint in bytes."""
    if torch.is_tensor(obj):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, (tuple, list)):
        return sum(_tensor_nbytes(x) for x in obj)
    if isinstance(obj, dict):
        return sum(_tensor_nbytes(v) for v in obj.values())
    return 0


class SessionRecurrentStateManager:
    """Thread-safe LRU session cache supporting Triune lists, JunkieV2 dicts, and KV tuples."""

    def __init__(
        self,
        max_active_sessions: int = 256,
        session_ttl_seconds: float = 3600.0,
        pin_memory: bool = True,
    ):
        self.max_active_sessions = max_active_sessions
        self.session_ttl_seconds = session_ttl_seconds
        self.pin_memory = pin_memory
        self._lock = threading.Lock()
        self._sessions: collections.OrderedDict[str, Dict[str, Any]] = collections.OrderedDict()

    def get_session_cache(self, session_id: str, device: torch.device) -> Optional[Tuple[Any, Optional[int]]]:
        if not session_id:
            return None

        with self._lock:
            self._purge_expired_locked()
            if session_id not in self._sessions:
                return None

            entry = self._sessions[session_id]
            entry["last_active"] = time.time()
            self._sessions.move_to_end(session_id)
            raw_cache = entry["cache"]
            depth = entry.get("depth")

        if isinstance(raw_cache, list):
            staged_cache: Any = []
            for item in raw_cache:
                if item is None:
                    staged_cache.append((None, 0))
                else:
                    staged_cache.append(_to_device_async(item, device))
            return staged_cache, depth

        return _to_device_async(raw_cache, device), depth

    def update_session_cache(self, session_id: str, cache: Any, depth: Optional[int] = None) -> None:
        if not session_id or cache is None:
            return
        if isinstance(cache, (list, tuple, dict)) and len(cache) == 0:
            return

        if isinstance(cache, list):
            host_cache: Any = [
                (None, 0) if item is None else _to_host_pinned(item, self.pin_memory) for item in cache
            ]
        else:
            host_cache = _to_host_pinned(cache, self.pin_memory)

        with self._lock:
            self._purge_expired_locked()
            self._sessions[session_id] = {
                "cache": host_cache,
                "last_active": time.time(),
                "depth": depth,
            }
            self._sessions.move_to_end(session_id)

            while len(self._sessions) > self.max_active_sessions:
                self._sessions.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()

    def clear_session(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def _purge_expired_locked(self) -> None:
        now = time.time()
        expired = [
            sid for sid, entry in self._sessions.items() if now - entry["last_active"] > self.session_ttl_seconds
        ]
        for sid in expired:
            del self._sessions[sid]

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total_bytes = sum(_tensor_nbytes(entry["cache"]) for entry in self._sessions.values())
            return {
                "active_sessions": len(self._sessions),
                "max_sessions": self.max_active_sessions,
                "total_recurrent_memory_mb": round(total_bytes / (1024 * 1024), 2),
            }


class ServingRequestQueue:
    def __init__(self, max_concurrency: int = 16):
        self.max_concurrency = max_concurrency
        self.active_requests: Dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._semaphore = threading.Semaphore(max_concurrency)

    def set_max_concurrency(self, max_concurrency: int) -> None:
        value = max(1, int(max_concurrency))
        with self._lock:
            if value == self.max_concurrency:
                return
            self.max_concurrency = value
            self._semaphore = threading.Semaphore(value)

    def register_request(self, request_id: str) -> threading.Event:
        cancel_event = threading.Event()
        with self._lock:
            self.active_requests[request_id] = cancel_event
        return cancel_event

    def unregister_request(self, request_id: str) -> None:
        with self._lock:
            self.active_requests.pop(request_id, None)

    def cancel_request(self, request_id: str) -> bool:
        with self._lock:
            event = self.active_requests.get(request_id)
            if event:
                event.set()
                return True
            return False

    def acquire(self, timeout: float = 30.0) -> bool:
        return self._semaphore.acquire(timeout=timeout)

    def release(self) -> None:
        self._semaphore.release()

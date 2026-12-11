"""Download and pre-tokenize multi-billion-token curriculum datasets into sharded uint16 memmaps."""

from __future__ import annotations

import argparse
import json
import os
import queue
import random
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _ensure_hf_env() -> str | None:
    """Ensure HF Hub timeouts and HF_TOKEN (env or .env) are loaded before opening streams."""
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    if token:
        return token
    for env_path in (Path(".env"), Path(__file__).resolve().parents[1] / ".env"):
        if not env_path.is_file():
            continue
        try:
            for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                key = k.strip()
                if key not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                    continue
                val = v.strip().strip('"').strip("'").strip()
                if val:
                    os.environ["HF_TOKEN"] = val
                    return val
        except OSError:
            continue
    return None


_HF_TOKEN_BOOT = _ensure_hf_env()

from datasets import DownloadConfig, load_dataset  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from lucid_machines.data.dataset import _extract_sample_text, parse_dataset_mix  # noqa: E402

DEFAULT_PRESET_TOKENS: dict[str, int] = {
    "junkie_stage1": 20_000_000_000,
    "junkie_stage2": 2_000_000_000,
    "junkie_tool_sft": 500_000_000,
    "junkie_agentic": 1_000_000_000,
    "junkie_reasoning_2026": 15_000_000_000,
    "junkie_knowledge_2026": 55_000_000_000,
}
DEFAULT_SHARD_TOKENS: int = 100_000_000


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _resolve_sep_token_id(tokenizer) -> int:
    for cand in ("[SEP]", "<|endoftext|>", "</s>", "<sep>"):
        try:
            tid = tokenizer.token_to_id(cand)
        except Exception:
            tid = None
        if tid is not None:
            return int(tid)
    return 0


def _encode_texts(tokenizer, texts: list[str]) -> list[list[int]]:
    if hasattr(tokenizer, "encode_batch"):
        return [list(enc.ids) for enc in tokenizer.encode_batch(texts)]
    return [list(tokenizer.encode(t).ids) for t in texts]


def _default_stream_factory(repo: str, cfg: str | None) -> Iterator[dict]:
    local_path = Path(repo)
    if local_path.is_file():
        def _local_iter() -> Iterator[dict]:
            ext = local_path.suffix.lower()
            with open(local_path, "r", encoding="utf-8", errors="replace") as fp:
                for raw in fp:
                    line = raw.strip()
                    if not line:
                        continue
                    if ext in (".jsonl", ".json"):
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(obj, dict):
                            yield obj
                        elif isinstance(obj, str) and obj.strip():
                            yield {"text": obj}
                    else:
                        yield {"text": line}

        return _local_iter()

    token = _ensure_hf_env()
    last_exc: Exception | None = None
    for split_name in ("train", "en", "split_0"):
        try:
            ds = load_dataset(
                repo,
                name=cfg,
                split=split_name,
                streaming=True,
                token=token,
                download_config=DownloadConfig(max_retries=10, resume_download=True),
            )
            return iter(ds)
        except ValueError as exc:
            last_exc = exc
            if "Bad split" in str(exc) or "Unknown split" in str(exc):
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Could not open dataset stream for {repo}/{cfg}")


def _open_weighted_streams(
    preset: str,
    factory: Callable[[str, str | None], Iterator[dict]],
) -> tuple[list[tuple[str, str | None, float]], list[tuple[str, str | None, float, Iterator[dict]]]]:
    stream_specs = parse_dataset_mix(preset)
    active: list[tuple[str, str | None, float, Iterator[dict]]] = []
    for repo, cfg, weight in stream_specs:
        try:
            it = factory(repo, cfg)
            first_doc = next(it)

            def _chain(first, rest):
                yield first
                yield from rest

            active.append((repo, cfg, float(weight), _chain(first_doc, it)))
        except Exception as exc:
            print(f"⚠️ Skipping unavailable stream {repo} ({cfg}): {exc}", flush=True)
    if not active:
        raise RuntimeError(f"All streams for preset {preset!r} failed to initialize")
    return stream_specs, active


class _StreamSlot:
    __slots__ = ("repo", "cfg", "weight", "queue", "alive", "thread")

    def __init__(self, repo: str, cfg: str | None, weight: float, queue_depth: int) -> None:
        self.repo = repo
        self.cfg = cfg
        self.weight = float(weight)
        self.queue: queue.Queue[list[str]] = queue.Queue(maxsize=max(1, int(queue_depth)))
        self.alive = True
        self.thread: threading.Thread | None = None


class _AsyncStreamPool:
    """Per-stream background prefetch queues so a stalled stream never freezes tokenization."""

    def __init__(
        self,
        preset: str,
        factory: Callable[[str, str | None], Iterator[dict]],
        *,
        batch_docs: int = 512,
        queue_depth: int = 4,
        max_consecutive_errors: int = 5,
    ) -> None:
        self.stream_specs = parse_dataset_mix(preset)
        self._factory = factory
        self._batch_docs = max(1, int(batch_docs))
        self._max_errors = max(1, int(max_consecutive_errors))
        self._stop_event = threading.Event()
        self._any_ready = threading.Event()
        self._slots: list[_StreamSlot] = []
        if not self.stream_specs:
            raise RuntimeError(f"Empty stream mix for preset {preset!r}")

        for repo, cfg, wt in self.stream_specs:
            slot = _StreamSlot(repo, cfg, wt, queue_depth=queue_depth)
            self._slots.append(slot)
            t = threading.Thread(
                target=self._producer_loop,
                args=(slot,),
                daemon=True,
                name=f"hf-prefetch-{repo.split('/')[-1]}",
            )
            slot.thread = t
            t.start()

    def _enqueue(self, slot: _StreamSlot, batch: list[str]) -> bool:
        while not self._stop_event.is_set():
            try:
                slot.queue.put(batch, timeout=0.2)
                self._any_ready.set()
                return True
            except queue.Full:
                continue
        return False

    def _producer_loop(self, slot: _StreamSlot) -> None:
        it: Iterator[dict] | None = None
        consecutive_errors = 0
        try:
            while not self._stop_event.is_set():
                if it is None:
                    try:
                        it = self._factory(slot.repo, slot.cfg)
                        consecutive_errors = 0
                    except Exception as exc:
                        consecutive_errors += 1
                        print(
                            f"⚠️ Stream {slot.repo} ({slot.cfg}) connect error ({consecutive_errors}/{self._max_errors}): {exc}",
                            flush=True,
                        )
                        if consecutive_errors >= self._max_errors:
                            print(f"⚠️ Dropping unavailable stream {slot.repo} ({slot.cfg})", flush=True)
                            break
                        self._stop_event.wait(min(5.0, 0.5 * consecutive_errors))
                        continue

                docs_batch: list[str] = []
                exhausted = False
                failed_exc: Exception | None = None
                for _ in range(self._batch_docs):
                    if self._stop_event.is_set():
                        return
                    try:
                        sample = next(it)
                    except StopIteration:
                        exhausted = True
                        break
                    except Exception as exc:
                        failed_exc = exc
                        break
                    txt = _extract_sample_text(sample)
                    if txt.strip():
                        docs_batch.append(txt)

                if docs_batch:
                    consecutive_errors = 0
                    if not self._enqueue(slot, docs_batch):
                        return

                if exhausted:
                    it = None
                elif failed_exc is not None:
                    consecutive_errors += 1
                    print(
                        f"⚠️ Stream {slot.repo} ({slot.cfg}) transient error ({consecutive_errors}/{self._max_errors}): {failed_exc}",
                        flush=True,
                    )
                    if consecutive_errors >= self._max_errors:
                        print(f"⚠️ Dropping failed stream {slot.repo} ({slot.cfg})", flush=True)
                        break
                    it = None
                    self._stop_event.wait(min(5.0, 0.5 * consecutive_errors))
        finally:
            slot.alive = False
            self._any_ready.set()

    def has_pending(self) -> bool:
        return any(s.alive or not s.queue.empty() for s in self._slots)

    def pull_batch(self, rng: random.Random, wait_timeout: float = 0.25) -> list[str] | None:
        while not self._stop_event.is_set():
            ready = [s for s in self._slots if not s.queue.empty()]
            if ready:
                chosen = rng.choices(ready, weights=[s.weight for s in ready], k=1)[0]
                try:
                    return chosen.queue.get_nowait()
                except queue.Empty:
                    continue
            self._any_ready.clear()
            ready = [s for s in self._slots if not s.queue.empty()]
            if ready:
                continue
            if not any(s.alive for s in self._slots):
                return None
            self._any_ready.wait(timeout=wait_timeout)
        return None

    def close(self) -> None:
        self._stop_event.set()
        self._any_ready.set()
        for slot in self._slots:
            while not slot.queue.empty():
                try:
                    slot.queue.get_nowait()
                except queue.Empty:
                    break
        for slot in self._slots:
            if slot.thread is not None and slot.thread.is_alive():
                slot.thread.join(timeout=1.0)


def _write_token_file(
    target_path: Path,
    target_tokens: int,
    *,
    label: str,
    tok,
    sep_token_id: int,
    rng: random.Random,
    batch_docs: int,
    carry_buf: list[int],
    pool: _AsyncStreamPool | None = None,
    active: list[tuple[str, str | None, float, Iterator[dict]]] | None = None,
    factory: Callable[[str, str | None], Iterator[dict]] | None = None,
) -> int:
    """Stream proportional documents until `target_tokens` uint16 tokens are atomically written."""
    if pool is None and active is None:
        raise ValueError("Must supply either `pool` or `active`")

    tmp_path = target_path.with_suffix(".bin.tmp")
    flush_threshold = 1_000_000
    log_interval = 10_000_000 if target_tokens >= 10_000_000 else max(1, target_tokens // 2)
    next_log = log_interval
    total_written = 0
    chunk_buf: list[int] = list(carry_buf)
    carry_buf.clear()
    t_start = time.perf_counter()

    def _has_source() -> bool:
        if pool is not None:
            return pool.has_pending()
        return bool(active)

    try:
        with open(tmp_path, "wb") as fout:
            while total_written < target_tokens and (_has_source() or chunk_buf):
                if len(chunk_buf) < flush_threshold and _has_source():
                    docs_batch: list[str] = []
                    if pool is not None:
                        pulled = pool.pull_batch(rng)
                        if pulled:
                            docs_batch = pulled
                    else:
                        assert active is not None
                        weights = [entry[2] for entry in active]
                        idx = rng.choices(range(len(active)), weights=weights, k=1)[0]
                        repo, cfg, w, it = active[idx]
                        exhausted = False
                        failed = False
                        for _ in range(batch_docs):
                            try:
                                sample = next(it)
                            except StopIteration:
                                exhausted = True
                                break
                            except Exception as exc:
                                print(f"⚠️ Stream {repo} ({cfg}) error ({exc}); dropping stream", flush=True)
                                failed = True
                                break
                            txt = _extract_sample_text(sample)
                            if txt.strip():
                                docs_batch.append(txt)

                        if exhausted:
                            try:
                                assert factory is not None
                                active[idx] = (repo, cfg, w, factory(repo, cfg))
                            except Exception:
                                active.pop(idx)
                        elif failed:
                            active.pop(idx)

                    if docs_batch:
                        for ids in _encode_texts(tok, docs_batch):
                            if not ids:
                                continue
                            chunk_buf.extend(ids)
                            chunk_buf.append(sep_token_id)

                if len(chunk_buf) >= flush_threshold or (total_written + len(chunk_buf) >= target_tokens) or not _has_source():
                    remaining = max(0, target_tokens - total_written)
                    to_write = chunk_buf[:remaining]
                    if len(chunk_buf) > remaining:
                        carry_buf.extend(chunk_buf[remaining:])
                    chunk_buf.clear()
                    if to_write:
                        fout.write(np.asarray(to_write, dtype=np.uint16).tobytes())
                        total_written += len(to_write)
                    if total_written >= next_log or total_written >= target_tokens:
                        elapsed = max(1e-6, time.perf_counter() - t_start)
                        rate = total_written / elapsed
                        eta_s = max(0.0, (target_tokens - total_written) / max(1.0, rate))
                        print(
                            f"[{label}] {total_written / 1e6:.1f}M / {target_tokens / 1e6:.1f}M tokens "
                            f"({rate / 1e3:.1f}k tok/s | ETA {eta_s / 60:.1f}m)",
                            flush=True,
                        )
                        next_log += log_interval

        if total_written == 0:
            raise RuntimeError(f"Zero tokens written for {label!r}")
        tmp_path.replace(target_path)
        return total_written
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def prepare_dataset(
    preset: str,
    target_tokens: int,
    output_dir: str | Path = "/content/data",
    *,
    tokenizer_path: str | Path = "triune_tokenizer.json",
    cache_dir: str | Path | None = None,
    batch_docs: int = 512,
    force: bool = False,
    seed: int = 42,
    sharded: bool = False,
    shard_tokens: int = DEFAULT_SHARD_TOKENS,
    max_new_shards: int | None = None,
    max_shards_on_disk: int | None = None,
    max_disk_gb: float | None = None,
    min_free_gb: float | None = None,
    stream_factory: Callable[[str, str | None], Iterator[dict]] | None = None,
    tokenizer=None,
) -> dict:
    """Stream, proportionally sample, pre-tokenize, and write a uint16 `.bin` file or shard directory."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = preset if preset.isidentifier() else "custom_mix"
    factory = stream_factory or _default_stream_factory
    if stream_factory is None:
        tok_loaded = bool(_ensure_hf_env())
        print(
            "🔑 HF Hub token loaded from environment/.env (timeout=60s)"
            if tok_loaded
            else "ℹ️ No HF_TOKEN found in environment/.env (unauthenticated HF Hub limits apply)",
            flush=True,
        )

    if not sharded:
        bin_path = out_dir / f"{safe_name}.bin"
        meta_path = out_dir / f"{safe_name}.meta.json"
        if not force and bin_path.is_file():
            existing_tokens = bin_path.stat().st_size // 2
            if existing_tokens >= target_tokens:
                print(f"✅ Already prepared {bin_path} ({existing_tokens:,} tokens >= {target_tokens:,})", flush=True)
                return {"preset": preset, "bin_path": str(bin_path), "tokens": existing_tokens, "cached": True}

        if cache_dir is not None:
            cache_bin = Path(cache_dir) / f"{safe_name}.bin"
            cache_meta = Path(cache_dir) / f"{safe_name}.meta.json"
            if not force and cache_bin.is_file() and (cache_bin.stat().st_size // 2) >= target_tokens:
                shutil.copy2(cache_bin, bin_path)
                if cache_meta.is_file():
                    shutil.copy2(cache_meta, meta_path)
                restored_tokens = bin_path.stat().st_size // 2
                print(f"✅ Restored cached shard {cache_bin} -> {bin_path} ({restored_tokens:,} tokens)", flush=True)
                return {"preset": preset, "bin_path": str(bin_path), "tokens": restored_tokens, "cached": True}

        tok = tokenizer if tokenizer is not None else Tokenizer.from_file(str(tokenizer_path))
        vocab_size = int(tok.get_vocab_size())
        if vocab_size > 65535:
            raise ValueError(f"Tokenizer vocab_size={vocab_size} exceeds uint16 max (65535)")
        sep_token_id = _resolve_sep_token_id(tok)
        pool = _AsyncStreamPool(preset, factory, batch_docs=batch_docs)
        stream_specs = pool.stream_specs
        rng = random.Random(seed)
        carry_buf: list[int] = []
        try:
            total_written = _write_token_file(
                bin_path,
                target_tokens,
                label=safe_name,
                pool=pool,
                tok=tok,
                sep_token_id=sep_token_id,
                rng=rng,
                batch_docs=batch_docs,
                carry_buf=carry_buf,
            )
        finally:
            pool.close()
        meta = {
            "preset": preset,
            "tokens": total_written,
            "dtype": "uint16",
            "vocab_size": vocab_size,
            "sep_token_id": sep_token_id,
            "streams": [[r, c, float(wt)] for r, c, wt in stream_specs],
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if cache_dir is not None:
            cache_out = Path(cache_dir)
            cache_out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(bin_path, cache_out / bin_path.name)
            shutil.copy2(meta_path, cache_out / meta_path.name)
        print(f"✅ Wrote {bin_path} ({total_written:,} tokens, {bin_path.stat().st_size / (1024**2):.1f} MiB)", flush=True)
        return {"preset": preset, "bin_path": str(bin_path), "tokens": total_written, "cached": False}

    # Multi-shard directory mode: <output_dir>/<safe_name>/shard_0000.bin ...
    shard_dir = out_dir / safe_name
    shard_dir.mkdir(parents=True, exist_ok=True)
    meta_path = shard_dir / "meta.json"
    manifest_path = shard_dir / "manifest.json"
    eff_shard = max(1, int(shard_tokens))
    num_shards = max(1, (int(target_tokens) + eff_shard - 1) // eff_shard)
    shard_targets = [
        min(eff_shard, int(target_tokens) - idx * eff_shard) for idx in range(num_shards)
    ]

    effective_max_shards: int | None = None
    if max_shards_on_disk is not None:
        effective_max_shards = max(1, int(max_shards_on_disk))
    if max_disk_gb is not None and float(max_disk_gb) > 0.0:
        disk_cap = max(1, int((float(max_disk_gb) * (1024**3)) // max(1, eff_shard * 2)))
        effective_max_shards = disk_cap if effective_max_shards is None else min(effective_max_shards, disk_cap)

    pruned_shards: list[str] = []
    pruned_tokens = 0
    if force:
        for old_shard in shard_dir.glob("shard_*.bin*"):
            old_shard.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)
    elif manifest_path.is_file():
        try:
            prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            pruned_shards = [str(s) for s in prev_manifest.get("pruned_shards", [])]
            pruned_tokens = int(prev_manifest.get("pruned_tokens", 0))
        except Exception:
            pruned_shards = []
            pruned_tokens = 0

    pruned_set = set(pruned_shards)
    missing: list[tuple[int, Path, int]] = []
    ready_tokens = pruned_tokens
    completed_shards = 0
    for idx, s_target in enumerate(shard_targets):
        s_path = shard_dir / f"shard_{idx:04d}.bin"
        if s_path.name in pruned_set:
            completed_shards += 1
            continue
        if not force and cache_dir is not None and not s_path.is_file():
            c_shard = Path(cache_dir) / safe_name / s_path.name
            if c_shard.is_file() and (c_shard.stat().st_size // 2) >= s_target:
                shutil.copy2(c_shard, s_path)
        if not force and s_path.is_file() and (s_path.stat().st_size // 2) >= s_target:
            ready_tokens += s_path.stat().st_size // 2
            completed_shards += 1
        else:
            missing.append((idx, s_path, s_target))

    if not missing:
        active_names = sorted(p.name for p in shard_dir.glob("shard_*.bin") if p.is_file() and p.stat().st_size > 0)
        print(f"✅ All {num_shards} shards already ready in {shard_dir} ({ready_tokens:,} tokens)", flush=True)
        return {
            "preset": preset,
            "shard_dir": str(shard_dir),
            "bin_path": str(shard_dir),
            "tokens": ready_tokens,
            "completed_shards": completed_shards,
            "total_shards": num_shards,
            "active_shards": active_names,
            "pruned_shards": pruned_shards,
            "manifest_path": str(manifest_path),
            "cached": True,
        }

    tok = tokenizer if tokenizer is not None else Tokenizer.from_file(str(tokenizer_path))
    vocab_size = int(tok.get_vocab_size())
    if vocab_size > 65535:
        raise ValueError(f"Tokenizer vocab_size={vocab_size} exceeds uint16 max (65535)")
    sep_token_id = _resolve_sep_token_id(tok)
    pool = _AsyncStreamPool(preset, factory, batch_docs=batch_docs)
    stream_specs = pool.stream_specs
    rng = random.Random(seed)
    carry_buf: list[int] = []
    new_written = 0

    try:
        for idx, s_path, s_target in missing:
            if max_new_shards is not None and new_written >= max_new_shards:
                break
            if not pool.has_pending() and not carry_buf:
                break
            if min_free_gb is not None and float(min_free_gb) > 0.0:
                free_gb = shutil.disk_usage(shard_dir).free / float(1024**3)
                if free_gb < float(min_free_gb):
                    print(
                        f"Stopping cleanly: free disk {free_gb:.1f} GB < min_free_gb={float(min_free_gb):.1f} GB",
                        flush=True,
                    )
                    break
            written_s = _write_token_file(
                s_path,
                s_target,
                label=f"{safe_name}:shard_{idx:04d}/{num_shards - 1:04d}",
                pool=pool,
                tok=tok,
                sep_token_id=sep_token_id,
                rng=rng,
                batch_docs=batch_docs,
                carry_buf=carry_buf,
            )
            ready_tokens += written_s
            completed_shards += 1
            new_written += 1

            if effective_max_shards is not None:
                existing = sorted(p for p in shard_dir.glob("shard_*.bin") if p.is_file())
                while len(existing) > effective_max_shards:
                    victim = existing[1] if (len(existing) > 2 and existing[0].name == "shard_0000.bin") else existing[0]
                    if victim == s_path:
                        alt = next((p for p in existing if p != s_path), None)
                        if alt is None:
                            break
                        victim = alt
                    try:
                        v_toks = victim.stat().st_size // 2
                        victim.unlink()
                    except PermissionError as exc:
                        print(f"⚠️ Skipping prune of locked shard {victim.name}: {exc}", flush=True)
                        break
                    pruned_shards.append(victim.name)
                    pruned_tokens += v_toks
                    existing = [p for p in existing if p != victim]

            active_paths = sorted(p for p in shard_dir.glob("shard_*.bin") if p.is_file() and p.stat().st_size > 0)
            active_tokens = sum(p.stat().st_size // 2 for p in active_paths)
            meta = {
                "preset": preset,
                "tokens_written": ready_tokens,
                "active_tokens": active_tokens,
                "target_tokens": int(target_tokens),
                "shard_tokens": eff_shard,
                "completed_shards": completed_shards,
                "total_shards": num_shards,
                "dtype": "uint16",
                "vocab_size": vocab_size,
                "sep_token_id": sep_token_id,
                "streams": [[r, c, float(wt)] for r, c, wt in stream_specs],
            }
            _atomic_write_json(meta_path, meta)
            manifest = {
                "preset": preset,
                "active_shards": [p.name for p in active_paths],
                "pruned_shards": pruned_shards,
                "pruned_tokens": pruned_tokens,
                "completed_shards": completed_shards,
                "total_shards": num_shards,
                "tokens_written": ready_tokens,
                "active_tokens": active_tokens,
                "target_tokens": int(target_tokens),
                "shard_tokens": eff_shard,
                "max_shards_on_disk": max_shards_on_disk,
                "max_disk_gb": max_disk_gb,
                "dtype": "uint16",
                "vocab_size": vocab_size,
                "sep_token_id": sep_token_id,
                "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            _atomic_write_json(manifest_path, manifest)

            if cache_dir is not None:
                cache_sub = Path(cache_dir) / safe_name
                cache_sub.mkdir(parents=True, exist_ok=True)
                shutil.copy2(s_path, cache_sub / s_path.name)
                shutil.copy2(meta_path, cache_sub / "meta.json")
                shutil.copy2(manifest_path, cache_sub / "manifest.json")
            print(
                f"✅ Completed {s_path} ({completed_shards}/{num_shards} shards | active={len(active_paths)} pruned={len(pruned_shards)} | {ready_tokens / 1e6:.1f}M / {target_tokens / 1e6:.1f}M tokens)",
                flush=True,
            )
    finally:
        pool.close()

    active_names = sorted(p.name for p in shard_dir.glob("shard_*.bin") if p.is_file() and p.stat().st_size > 0)
    return {
        "preset": preset,
        "shard_dir": str(shard_dir),
        "bin_path": str(shard_dir),
        "tokens": ready_tokens,
        "completed_shards": completed_shards,
        "total_shards": num_shards,
        "active_shards": active_names,
        "pruned_shards": pruned_shards,
        "manifest_path": str(manifest_path),
        "cached": False,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pre-download and tokenize Junkie curriculum shards into uint16 .bin")
    parser.add_argument("--preset", type=str, default="junkie_stage1", help="Preset name, 'all', or repo:cfg:weight list")
    parser.add_argument("--target_tokens", type=int, default=None, help="Tokens to collect for single preset")
    parser.add_argument("--stage1_tokens", type=int, default=DEFAULT_PRESET_TOKENS["junkie_stage1"])
    parser.add_argument("--stage2_tokens", type=int, default=DEFAULT_PRESET_TOKENS["junkie_stage2"])
    parser.add_argument("--sft_tokens", type=int, default=DEFAULT_PRESET_TOKENS["junkie_tool_sft"])
    parser.add_argument("--output_dir", type=Path, default=Path("/content/data"))
    parser.add_argument("--cache_dir", type=Path, default=None)
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--batch_docs", type=int, default=512)
    parser.add_argument("--shard_tokens", type=int, default=DEFAULT_SHARD_TOKENS)
    parser.add_argument("--bootstrap_shards", type=int, default=None, help="Stop after writing at most K new shards")
    parser.add_argument("--max_shards_on_disk", type=int, default=None, help="Rotating window cap on resident .bin shards")
    parser.add_argument("--max_disk_gb", type=float, default=None, help="Rotating disk cap (GB) for resident .bin shards")
    parser.add_argument(
        "--min_free_gb",
        type=float,
        default=None,
        help="Stop writing new shards cleanly when free disk drops below this many GB",
    )
    parser.add_argument("--sharded", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> list[dict]:
    args = build_parser().parse_args(argv)
    if args.preset == "all":
        targets = [
            ("junkie_stage1", int(args.stage1_tokens)),
            ("junkie_stage2", int(args.stage2_tokens)),
            ("junkie_tool_sft", int(args.sft_tokens)),
        ]
    else:
        default_n = DEFAULT_PRESET_TOKENS.get(args.preset, DEFAULT_PRESET_TOKENS["junkie_stage1"])
        targets = [(args.preset, int(args.target_tokens or default_n))]

    results = []
    for preset_name, n_tok in targets:
        res = prepare_dataset(
            preset_name,
            n_tok,
            output_dir=args.output_dir,
            tokenizer_path=args.tokenizer_path,
            cache_dir=args.cache_dir,
            batch_docs=args.batch_docs,
            force=args.force,
            sharded=bool(args.sharded),
            shard_tokens=int(args.shard_tokens),
            max_new_shards=args.bootstrap_shards,
            max_shards_on_disk=args.max_shards_on_disk,
            max_disk_gb=args.max_disk_gb,
            min_free_gb=args.min_free_gb,
        )
        results.append(res)
    return results


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

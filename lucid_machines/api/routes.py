"""REST & WebSocket API Routes powering Polysom Studio (Lucid Machines)."""

from __future__ import annotations

import os

os.environ["HF_HUB_DISABLE_XET"] = "1"
import asyncio
import contextlib
import gc
import warnings

warnings.filterwarnings("ignore", message=".*httpx.*")
warnings.filterwarnings("ignore", message=".*starlette.testclient.*")
import hmac
import json
import math
import platform
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    HAS_TORCH = False

from pathlib import Path

try:
    from fastapi import APIRouter, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
    from fastapi.responses import JSONResponse, StreamingResponse
    from pydantic import BaseModel, Field

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False
    APIRouter = None
    HTTPException = None
    Request = None
    Response = None
    JSONResponse = None
    StreamingResponse = None
    WebSocket = None
    WebSocketDisconnect = Exception
    BaseModel = object
    Field = None

def _centroid_steer_optimizer_cls() -> Any:
    """Resolve the CentroidSteer optimizer class on demand.

    Importing ``lucid_machines.optim`` pulls in the model package and the
    centroid-steer kernels, which costs over a second. The Studio process only
    needs it when it inspects an existing optimizer, so the import is deferred
    out of module import and out of start-up.
    """
    try:
        from lucid_machines.optim import CentroidSteerOptimizer as cls
    except ImportError:
        return None
    return cls

try:
    from lucid_machines.execution import ExecutionEngine
except ImportError:
    ExecutionEngine = None

try:
    from lucid_machines.plugins import node_registry
except ImportError:
    node_registry = None

try:
    from lucid_machines.runtime import PythonSandbox, VRAMProfiler
except ImportError:
    VRAMProfiler = None
    try:
        from lucid_machines.runtime.sandbox import PythonSandbox
    except Exception:
        PythonSandbox = None

def _load_lora_classes():
    """Lazy-load trainer LoRA classes so importing API routes avoids pulling transformers/peft eagerly."""
    from lucid_machines.trainer import LoRAConfig, TriuneFineTuner

    return LoRAConfig, TriuneFineTuner

try:
    from lucid_machines.callbacks import global_emitter
except ImportError:
    global_emitter = None

try:
    from lucid_machines.model.transformer import TriuneTransformer
except ImportError:
    TriuneTransformer = None

try:
    from lucid_machines.modules.manager import ModuleManager
except ImportError as module_manager_import_error:
    ModuleManager = None
    MODULE_MANAGER_IMPORT_ERROR = str(module_manager_import_error)
else:
    MODULE_MANAGER_IMPORT_ERROR = ""

HAS_TRIUNE_MODULES = all(x is not None for x in [ExecutionEngine, node_registry, ModuleManager])

if VRAMProfiler is None:

    class FallbackVRAMProfiler:
        @staticmethod
        def get_vram_stats(*args, **kwargs):
            return {
                "allocated_gb": 0.0,
                "reserved_gb": 0.0,
                "max_allocated_gb": 0.0,
                "total_gb": 0.0,
                "allocated": 0.0,
                "reserved": 0.0,
                "total": 0.0,
                "oom_risk": False,
            }

        @staticmethod
        def check_oom_risk(*args, **kwargs):
            return False

    VRAMProfiler = FallbackVRAMProfiler


def _format_tokens(n: int | float | None) -> str:
    """Format token counts consistently across API status and checkpoints."""
    if n is None or n == 0:
        return "0 tok"
    n_int = int(n)
    prefix = "-" if n_int < 0 else ""
    val = abs(n_int)
    if round(val / 1_000_000_000, 2) >= 1.0:
        return f"{prefix}{val / 1_000_000_000:.2f}B tok"
    if round(val / 1_000_000, 2) >= 1.0:
        return f"{prefix}{val / 1_000_000:.2f}M tok"
    return f"{prefix}{val:,} tok"


def sanitize_text(text: str) -> str:
    """Repair common UTF-8 / Windows-1252 Mojibake artifacts in raw datasets and generations."""
    if not text or not isinstance(text, str):
        return ""
    replacements = [
        ("â€™", "'"),
        ("â€˜", "'"),
        ("â€œ", '"'),
        ("â€", '"'),
        ("â€", '"'),
        ("â€“", "-"),
        ("â€”", "--"),
        ("â€¦", "..."),
        ("Ã©", "é"),
        ("Ã¨", "è"),
        ("Ã ", "à"),
        ("Ã¢", "â"),
        ("Ã®", "î"),
        ("Ã´", "ô"),
        ("Ã»", "û"),
        ("Ã§", "ç"),
        ("\ufffd", ""),
    ]
    for bad, good in replacements:
        if bad in text:
            text = text.replace(bad, good)
    return text


def _checkpoint_architecture(checkpoint: Dict[str, Any], fallback: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
    """Resolve the Triune architecture recorded by a checkpoint, including legacy Studio saves.

    Older Studio checkpoints only recorded vocab/width/depth. Recover the remaining
    shape-defining fields from their state-dict keys and use the current architecture
    only for properties that cannot be inferred from tensor shapes (for example the
    GLA head split and router-prefix placement).
    """
    from lucid_machines.model.base import CANONICAL_MODEL_SPECS

    config = checkpoint.get("config", {})
    config = config if isinstance(config, dict) else {}
    state = checkpoint.get("model_state", checkpoint)
    if not isinstance(state, dict):
        raise ValueError("Checkpoint does not contain a model state dictionary.")
    if any(str(key).startswith("_orig_mod.") for key in state):
        state = {str(key).removeprefix("_orig_mod."): value for key, value in state.items()}

    def tensor_shape(key: str) -> tuple[int, ...] | None:
        value = state.get(key)
        shape = getattr(value, "shape", None)
        return tuple(int(dim) for dim in shape) if shape is not None else None

    embed_shape = tensor_shape("token_embed.weight")
    hidden_dim = int(
        config.get("hidden_dim")
        or (embed_shape[1] if embed_shape and len(embed_shape) == 2 else fallback.get("hidden_dim", 256))
    )
    vocab_size = int(
        config.get("vocab_size")
        or (embed_shape[0] if embed_shape and len(embed_shape) == 2 else fallback.get("vocab_size", 32000))
    )

    layer_ids = []
    expert_ids = []
    exit_ids = []
    import re

    for key in state:
        key = str(key).removeprefix("_orig_mod.")
        match = re.match(r"layers\.(\d+)\.", key)
        if match:
            layer_ids.append(int(match.group(1)))
        match = re.match(r"layers\.\d+\.ffn\.experts\.(\d+)\.", key)
        if match:
            expert_ids.append(int(match.group(1)))
        match = re.match(r"layers\.(\d+)\.exit_head\.weight$", key)
        if match:
            exit_ids.append(int(match.group(1)))

    num_layers = int(config.get("num_layers") or (max(layer_ids) + 1 if layer_ids else fallback.get("num_layers", 6)))
    num_experts = int(
        config.get("num_experts") or (max(expert_ids) + 1 if expert_ids else fallback.get("num_experts", 4))
    )
    num_heads = int(config.get("num_heads") or fallback.get("num_heads", 0))
    head_dim = int(config.get("head_dim") or fallback.get("head_dim", 64))
    if hidden_dim != int(fallback.get("hidden_dim", -1)) or num_heads <= 0 or num_heads * head_dim != hidden_dim:
        head_dim = int(config.get("head_dim") or 64)
        if hidden_dim % head_dim:
            raise ValueError(
                f"Cannot infer GLA head dimensions for checkpoint width {hidden_dim}; "
                "the checkpoint must include num_heads and head_dim metadata."
            )
        num_heads = hidden_dim // head_dim

    overrides: Dict[str, Any] = {
        "vocab_size": vocab_size,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "num_experts": num_experts,
        # Legacy checkpoints omit router-prefix metadata; preserve the
        # selected/canonical architecture value instead of the module default.
        "router_prefix_layers": int(config.get("router_prefix_layers") or fallback.get("router_prefix_layers", 1)),
    }
    for key in (
        "router_prefix_layers",
        "reflex_exit_layer",
        "limbic_exit_layer",
        "target_depth_dist",
        "balance_coef",
        "precision",
        "use_fp4",
        "use_fp8",
        "streaming_fp8_weights",
        "use_layer_streaming",
        "chunk_size",
    ):
        if config.get(key) is not None:
            overrides[key] = config[key]
    if len(exit_ids) >= 2:
        overrides.setdefault("reflex_exit_layer", min(exit_ids))
        overrides.setdefault("limbic_exit_layer", max(exit_ids))

    saved_model_id = config.get("model_id") or config.get("preset_id")
    if saved_model_id:
        model_id = str(saved_model_id)
    else:
        # Older checkpoints lack a model ID. Resolve the label from the actual
        # tensor dimensions instead of reusing whichever preset the UI selected
        # before loading (which could otherwise label a Small checkpoint as Base).
        model_id = next(
            (
                spec_id
                for spec_id, spec in CANONICAL_MODEL_SPECS.items()
                if spec.vocab_size == vocab_size
                and spec.hidden_dim == hidden_dim
                and spec.num_layers == num_layers
                and spec.num_heads == num_heads
                and spec.head_dim == head_dim
                and spec.num_experts == num_experts
                and spec.router_prefix_layers == overrides["router_prefix_layers"]
                and spec.reflex_exit_layer == overrides.get("reflex_exit_layer", spec.reflex_exit_layer)
                and spec.limbic_exit_layer == overrides.get("limbic_exit_layer", spec.limbic_exit_layer)
            ),
            "triune-custom",
        )
    if model_id not in CANONICAL_MODEL_SPECS:
        # Preserve the custom architecture values while using a validated base spec.
        model_id = "triune-custom"
    return model_id, overrides


def _derive_junkie_model_id(
    checkpoint: Dict[str, Any],
    checkpoint_path: Path | str | None = None,
) -> str:
    """Resolve a stable, meaningful model id for a Junkie checkpoint.

    Many Junkie training checkpoints omit ``preset``/``model_name``. Falling
    back to the architecture family (``junkie-v2``) made every saved run look
    like the same model in Studio. Prefer explicit metadata, then the
    checkpoint's relative label, then its stage tag.
    """
    cfg = checkpoint.get("model_config")
    cfg_dict = cfg if isinstance(cfg, dict) else {}
    for value in (
        checkpoint.get("preset"),
        checkpoint.get("model_name"),
        checkpoint.get("run_name"),
        checkpoint.get("name"),
        cfg_dict.get("model_name"),
        cfg_dict.get("preset"),
        cfg_dict.get("name"),
    ):
        if isinstance(value, str) and value.strip():
            return value.strip()

    if checkpoint_path is not None:
        try:
            p = Path(checkpoint_path).resolve()
            rel: str | None = None
            try:
                cwd_rel = p.relative_to(Path.cwd().resolve()).as_posix()
                if cwd_rel:
                    rel = cwd_rel
            except ValueError:
                pass
            if rel is None:
                for root_name in ("checkpoints", "checkpoints_full"):
                    try:
                        rel = p.relative_to(Path(root_name).resolve()).as_posix()
                        break
                    except ValueError:
                        continue
            label = rel or p.name
            if label:
                return label
        except Exception:
            pass

    stage = checkpoint.get("stage")
    if isinstance(stage, str) and stage.strip():
        return stage.strip()
    return "junkie-v2"


if HAS_FASTAPI:
    router = APIRouter()
    dag_engine = ExecutionEngine() if ExecutionEngine is not None else None
    dag_execution_lock = asyncio.Lock()
    dag_queue_guard = threading.Lock()
    dag_queue_state: Dict[str, Any] = {"active_run_id": None, "waiting": 0}
    sandbox = PythonSandbox() if PythonSandbox is not None else None

    if ModuleManager is not None:
        module_manager = ModuleManager()
    else:

        class FallbackModuleManager:
            def get_config(self):
                return {"byok_keys": {}, "theme": "retro"}

            def save_config(self, c, **kwargs):
                raise RuntimeError(
                    "Secure Studio configuration is unavailable because ModuleManager could not load"
                    + (f": {MODULE_MANAGER_IMPORT_ERROR}" if MODULE_MANAGER_IMPORT_ERROR else ".")
                )

            def search_marketplace(self, q="", mod_type="all", source="all"):
                return {"results": []}

            def search_modules(self, q, t):
                return []

            def get_installed_modules(self):
                return []

            def list_installed(self):
                return []

            def check_updates(self):
                return []

            def scan_hardware_and_software(self):
                return {"device": "cpu", "status": "nominal"}

            def clone_repository(self, url, mod_type="module", branch="main", name=None):
                return {"status": "error", "message": "ModuleManager unavailable"}

            def git_pull(self, module_id):
                return {"status": "error", "message": "ModuleManager unavailable"}

            def discover_and_register_nodes(self, p):
                return []

            def install_module(self, req):
                return {"status": "error"}

            def uninstall_module(self, mod_id):
                return {"status": "error"}

            def scan_workspace_plugins(self, path=None):
                return []

            def create_custom_plugin_template(self, name, cat="custom", dest=None):
                return {"status": "error"}

        module_manager = FallbackModuleManager()

    class TelemetryConnectionManager:
        def __init__(self) -> None:
            self.active_connections: list[WebSocket] = []

        async def connect(self, websocket: WebSocket, *, accept: bool = True) -> None:
            if accept:
                await websocket.accept()
            self.active_connections.append(websocket)

        def disconnect(self, websocket: WebSocket) -> None:
            if websocket in self.active_connections:
                self.active_connections.remove(websocket)

        async def broadcast(self, data: dict) -> None:
            disconnected: list[WebSocket] = []
            for connection in list(self.active_connections):
                try:
                    await connection.send_json(data)
                except Exception:
                    # A failed send means this connection can no longer receive
                    # telemetry. Retaining it would grow this list indefinitely.
                    disconnected.append(connection)
            for connection in disconnected:
                self.disconnect(connection)

    telemetry_manager = TelemetryConnectionManager()

    # BYOK External Provider Callers
    def _provider_timeout_message() -> str:
        return (
            f"The cloud provider did not respond before Triune's {_provider_request_timeout():g}-second request timeout. "
            "This is provider/network wait time, not local model inference; check provider status and quota, then retry."
        )

    def _byok_error_message(exc: Exception) -> str:
        """Return a provider failure without leaking URLs, request headers, or credentials."""
        if isinstance(exc, urllib.error.HTTPError):
            reason = exc.reason or "request rejected"
            if exc.code == 401:
                return "provider rejected the API key (HTTP 401). Check that the saved key is current, valid, and for this provider; HTTP 401 is an authentication failure, not a rate/quota response."
            if exc.code == 403:
                return "provider denied access (HTTP 403). Check key permissions, project access, and whether this model is enabled."
            if exc.code == 429:
                return "provider rate or quota limit reached (HTTP 429). Check the account's limits and retry after the reset."
            return f"provider returned HTTP {exc.code} ({reason}). Check provider status and request settings."
        if isinstance(exc, urllib.error.URLError):
            if isinstance(exc.reason, (TimeoutError, asyncio.TimeoutError)) or "timed out" in str(exc.reason).lower():
                return _provider_timeout_message()
            return f"could not connect to provider ({exc.reason}). Check network access and try again."
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
            return _provider_timeout_message()
        return f"{type(exc).__name__}: provider request could not be completed."

    def _provider_request_timeout() -> float:
        """Keep slower free-tier cloud responses from failing at the old 30-second cutoff."""
        try:
            raw_timeout = os.environ.get("LUCID_MACHINES_PROVIDER_TIMEOUT_SECONDS") or os.environ.get(
                "TRIUNE_PROVIDER_TIMEOUT_SECONDS", "90"
            )
            configured = float(raw_timeout)
        except (TypeError, ValueError):
            configured = 90.0
        return max(15.0, min(configured, 300.0))

    def _call_openai_api(
        messages: List[Dict[str, str]],
        api_key: str,
        model: str = "gpt-4o-mini",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        url = "https://api.openai.com/v1/chat/completions"
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max(64, min(max_tokens, 8192)),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "PolysomStudio/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=_provider_request_timeout()) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]

    def _call_anthropic_api(
        messages: List[Dict[str, str]],
        api_key: str,
        model: str = "claude-3-5-sonnet-latest",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        url = "https://api.anthropic.com/v1/messages"
        system_msg = ""
        user_msgs = []
        for m in messages:
            if m.get("role") == "system":
                system_msg = m.get("content", "")
            else:
                user_msgs.append({"role": m.get("role", "user"), "content": m.get("content", "")})
        if not user_msgs:
            user_msgs = [{"role": "user", "content": "Hello"}]
        payload_dict = {
            "model": model,
            "messages": user_msgs,
            "max_tokens": max(64, min(max_tokens, 8192)),
        }
        if system_msg:
            payload_dict["system"] = system_msg
        payload = json.dumps(payload_dict).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "User-Agent": "PolysomStudio/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=_provider_request_timeout()) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["content"][0]["text"]

    def _call_gemini_api(
        messages: List[Dict[str, str]],
        api_key: str,
        model: str = "gemini-2.5-flash",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        clean_key = (api_key or "").strip()
        contents = []
        system_instruction = None
        for m in messages:
            role = m.get("role", "user")
            if role == "system":
                system_instruction = {"parts": [{"text": m.get("content", "")}]}
            else:
                api_role = "model" if role == "assistant" else "user"
                contents.append({"role": api_role, "parts": [{"text": m.get("content", "")}]})
        if not contents:
            contents = [{"role": "user", "parts": [{"text": "Hello"}]}]
        payload_dict = {
            "contents": contents,
            "generationConfig": {
                "temperature": max(0.0, min(temperature, 2.0)),
                "maxOutputTokens": max(64, min(max_tokens, 8192)),
            },
        }
        if system_instruction:
            payload_dict["systemInstruction"] = system_instruction
        payload = json.dumps(payload_dict).encode("utf-8")

        models_to_try = [model]
        for fallback in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"):
            if fallback not in models_to_try:
                models_to_try.append(fallback)

        last_err = None
        for current_model in models_to_try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{current_model}:generateContent"
            req = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": clean_key,
                    "User-Agent": "PolysomStudio/1.0",
                },
            )
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(req, timeout=_provider_request_timeout()) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        candidates = data.get("candidates") or []
                        if candidates:
                            first_cand = candidates[0]
                            content_obj = first_cand.get("content") or {}
                            parts = content_obj.get("parts") or []
                            for part in parts:
                                if isinstance(part, dict) and "text" in part:
                                    return part["text"]
                            finish_reason = first_cand.get("finishReason")
                            if finish_reason:
                                return f"[Gemini response completed with reason: {finish_reason}]"
                        prompt_feedback = data.get("promptFeedback") or {}
                        if prompt_feedback.get("blockReason"):
                            return f"[Gemini content blocked: {prompt_feedback.get('blockReason')}]"
                        return "No text returned by Gemini."
                except urllib.error.HTTPError as h_err:
                    last_err = h_err
                    if h_err.code in (503, 429) and attempt < 2:
                        time.sleep(1.0 * (attempt + 1))
                        continue
                    if h_err.code == 404:
                        # Model not found; try next model in fallback cascade
                        break
                    raise
            else:
                continue
            if last_err and getattr(last_err, "code", None) != 404:
                raise last_err

        if last_err:
            raise last_err
        raise RuntimeError("Google Gemini could not be reached with any supported model identifier.")

    class HFRestStreamReader:
        """Streaming reader for Hugging Face datasets via the dataset-server REST API.

        Fetches JSON row pages with offset pagination and loops to the next epoch at
        the end of the split. Client errors (4xx: wrong config/split, gated repo) are
        raised immediately; transient errors are retried with exponential backoff up
        to ``max_retries`` consecutive failures, then raised so callers can surface it.
        """

        def __init__(
            self,
            dataset_name: str,
            config: Optional[str] = "default",
            split: str = "train",
            token: Optional[str] = None,
            page_size: int = 100,
            max_retries: int = 6,
        ):
            self.dataset_name = dataset_name
            self.config = config or "default"
            self.split = split
            self.token = token
            self.page_size = page_size
            self.max_retries = max_retries
            self.offset = 0
            self.epoch = 0
            self.total_rows_yielded = 0
            self.last_error = None

        def __iter__(self):
            headers = {"User-Agent": "PolysomStudio/1.0"}
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"

            failures = 0
            while True:
                url = (
                    f"https://datasets-server.huggingface.co/rows?"
                    f"dataset={urllib.parse.quote(self.dataset_name, safe='')}&"
                    f"config={urllib.parse.quote(self.config, safe='')}&"
                    f"split={urllib.parse.quote(self.split, safe='')}&"
                    f"offset={self.offset}&limit={self.page_size}"
                )
                req = urllib.request.Request(url, headers=headers)
                try:
                    with urllib.request.urlopen(req, timeout=12) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as e:
                    self.last_error = f"HTTP {e.code}: {e.reason}"
                    if 400 <= e.code < 500 and e.code != 429:
                        raise RuntimeError(
                            f"HF dataset-server rejected '{self.dataset_name}' (config={self.config}, split={self.split}): {self.last_error}"
                        )
                    failures += 1
                    if failures > self.max_retries:
                        raise RuntimeError(f"HF stream failed after {self.max_retries} retries: {self.last_error}")
                    time.sleep(min(30.0, 0.5 * (2**failures)))
                    continue
                except Exception as e:
                    self.last_error = str(e)
                    failures += 1
                    if failures > self.max_retries:
                        raise RuntimeError(f"HF stream failed after {self.max_retries} retries: {self.last_error}")
                    time.sleep(min(30.0, 0.5 * (2**failures)))
                    continue

                failures = 0
                rows = data.get("rows", [])
                if not rows:
                    if self.offset == 0:
                        raise RuntimeError(f"HF split '{self.split}' of '{self.dataset_name}' returned no rows")
                    # End of split: wrap around for the next epoch
                    self.epoch += 1
                    self.offset = 0
                    continue
                for r in rows:
                    self.total_rows_yielded += 1
                    self.offset += 1
                    row_data = r.get("row", {})
                    for text_key in ("text", "content", "story", "prompt", "completion", "question"):
                        if text_key in row_data and isinstance(row_data[text_key], str):
                            row_data[text_key] = sanitize_text(row_data[text_key])
                    yield row_data

    # Checkpoint Projects Registry & Chat Sessions Helpers
    PROJECTS_FILE = Path("checkpoints/projects.json")
    CHAT_SESSIONS_FILE = Path("checkpoints/chat_sessions.json")

    def _get_projects_registry() -> Dict[str, Any]:
        """Load project registry and checkpoint assignments."""
        if PROJECTS_FILE.is_file():
            try:
                with open(PROJECTS_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "active_project": "Triune-Base · Adaptive CentroidSteer",
            "projects": [
                {
                    "name": "Triune-Base · Adaptive CentroidSteer",
                    "description": "Active training run with 5th-order Muon & SVD CentroidSteer",
                },
                {"name": "Triune-Base · Phase 5 Pretraining", "description": "Pretraining steps 25,000–28,500"},
                {"name": "Triune-Base · Phase 4 Pretraining", "description": "Pretraining steps 15,500–24,500"},
                {"name": "Lucid Machines CLI Training Runs", "description": "Standalone CLI training experiments"},
                {"name": "Triune-Small · Rapid Iteration", "description": "Compact 6-layer architecture checkpoints"},
                {
                    "name": "Triune-Mid · Early Pretraining",
                    "description": "Intermediate baseline pretraining checkpoints",
                },
                {"name": "Triune Genesis Foundation Run", "description": "Early exploratory foundation training"},
            ],
            "assignments": {},
        }

    def _save_projects_registry(registry: Dict[str, Any]) -> None:
        """Persist project registry to disk."""
        try:
            PROJECTS_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(PROJECTS_FILE, "w", encoding="utf-8") as f:
                json.dump(registry, f, indent=2)
        except Exception:
            pass

    def _infer_project_for_checkpoint(filename: str, size_mb: float, step: Optional[int]) -> str:
        """Intelligently map an unassigned checkpoint to a logical project cohort."""
        low_fn = str(filename).replace("\\", "/").lower()
        if "junkie_v2_1.5b" in low_fn:
            return "Junkie-V2-1.5B · Upcycled Looped MoE"
        if "junkie_v2_500m_evolved" in low_fn:
            return "Junkie-V2-500M · Evolved + Calibrated"
        if "junkie_v2_500m" in low_fn:
            return "Junkie-V2-500M · Blackwell SM120"
        if "/" in low_fn:
            parent_dir = low_fn.split("/", 1)[0].strip()
            if parent_dir:
                return parent_dir.replace("_", "-").title()
        if filename.startswith("triune_step_"):
            return "Lucid Machines CLI Training Runs"
        if "finetun" in low_fn or "adapter" in low_fn:
            return "LoRA & Fine-Tuned Adapters"
        if step is not None:
            if step >= 29000 or size_mb >= 700:
                return "Triune-Base · Adaptive CentroidSteer"
            elif step >= 25000 or size_mb >= 600:
                return "Triune-Base · Phase 5 Pretraining"
            elif step >= 15500 or size_mb >= 530:
                return "Triune-Base · Phase 4 Pretraining"
            elif size_mb < 290 or (14000 <= step <= 15000):
                return "Triune-Small · Rapid Iteration"
            elif 8500 <= step <= 13500:
                return "Triune-Mid · Early Pretraining"
            elif step < 8500:
                return "Triune Genesis Foundation Run"
        return "Triune-Base · Adaptive CentroidSteer"

    def _register_checkpoint_project_assignment(filename: str, project_name: str) -> None:
        """Record a checkpoint file's project assignment."""
        reg = _get_projects_registry()
        reg.setdefault("assignments", {})[filename] = project_name
        if not any(p.get("name") == project_name for p in reg.get("projects", [])):
            reg.setdefault("projects", []).append({"name": project_name, "description": "User created project"})
        _save_projects_registry(reg)

    def _get_chat_sessions() -> List[Dict[str, Any]]:
        from lucid_machines.chat_store import read_sessions

        try:
            return read_sessions(CHAT_SESSIONS_FILE)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=500, detail="Cannot read chat history. Check checkpoints/chat_sessions.json.") from exc

    def _save_chat_sessions(sessions: List[Dict[str, Any]]) -> None:
        from lucid_machines.chat_store import write_sessions

        try:
            write_sessions(CHAT_SESSIONS_FILE, sessions)
        except OSError as exc:
            raise HTTPException(status_code=500, detail="Could not save chat history. Check disk space and permissions.") from exc

    class RealPyTorchEngineState:
        def __init__(self):
            self.step = 0
            self.is_training = False
            self.active_generation_cancel: Optional[threading.Event] = None
            self.model = None
            self.draft_model = None
            self.draft_model_name: Optional[str] = None
            self.model_ejected = False
            self.optimizer = None
            self.tokenizer = None
            self.data_chunks: List[List[int]] = []
            self.data_idx = 0
            self.batch_size = 4
            self.seq_len = 64
            self.grad_accum_steps = 4
            self.gpu_offload_pct = 100
            self.gpu_layers = 8
            self.precision = "bf16"
            self.active_model_id = "triune-small"
            self.architecture_spec: Dict[str, Any] = {
                "preset_id": "triune-small",
                "name": "Triune-Small (Canonical 6L MoE)",
                "tier": "Production Baseline",
                "num_layers": 6,
                "hidden_dim": 256,
                "num_heads": 4,
                "head_dim": 64,
                "num_experts": 4,
                "experts_routed": 4,
                "experts_shared": 1,
                "router_prefix_layers": 1,
                "reflex_exit_layer": 2,
                "limbic_exit_layer": 4,
                "depth_mode": "cortex",
                "balance_loss_weight": 0.3,
            }
            self._token_accumulator: List[int] = []
            self.depth_mode = "cortex"  # "cortex" (full backbone) | "joint" (all 3 exits) | "dynamic" (router) — user-selected, persisted
            self.streaming_engine = None
            self.placement_info: Dict[str, Any] = {}
            self.balance_loss_weight = 0.3
            self.router_temp = 1.0
            self.steer_scale = 0.75
            self.steer_mode = "upgraded"
            self.num_steer_dirs = 4
            self.steer_update_gap = 2
            self.use_rms_steer = False
            self.muon_lr = 0.02
            self.use_triangular_core = True
            self.use_8bit_base = False
            self.centroid_rank = 64
            self.centroid_update_gap = 100
            self.centroid_lr = 5e-4
            self.momentum = 0.95
            self.lr_peak = 5e-4
            self.warmup_steps = 500
            self.min_lr = 1e-5
            self.current_lr = 5e-4
            self.lr_cycle_start_step = 0
            self.lr_cycle_steps = 50000
            self.total_steps = 50000
            self.dataset_path = "data/fineweb_sample.jsonl"
            self.dataset_name = ""
            self.dataset_type = "unloaded"
            self.total_tokens_trained = 0
            self.tokens_trained = 0
            self.current_batch_preview = ""
            self.active_checkpoint: Optional[str] = None
            self.weights_loaded = False
            self.explicit_architecture_active = False
            self.active_runtime = "pytorch"
            self.ollama_model_tag = None
            self.inference_warmup_status = "pending"
            self.inference_warmup_error: Optional[str] = None
            self._inference_warmup_lock = threading.Lock()
            self.active_adapter: Optional[Dict[str, Any]] = None
            self.last_sample_decode = ""
            self._prefetch_thread: Optional[threading.Thread] = None
            self._prefetch_running = True
            # Set once the startup checkpoint restore has finished. The desktop
            # launcher can defer that restore so /healthz and the UI shell are
            # available while multi-GB weights stream from disk.
            self.startup_restore_event = threading.Event()
            self.startup_restore_event.set()

            # Hugging Face Direct Streaming State & Authentication
            self.hf_token = os.environ.get("HF_TOKEN", "") or os.environ.get("HUGGING_FACE_HUB_TOKEN", "")
            if not self.hf_token and hasattr(module_manager, "get_config"):
                try:
                    byok = module_manager.get_config().get("byok_keys", {})
                    self.hf_token = byok.get("huggingface", "")
                    if self.hf_token:
                        os.environ["HF_TOKEN"] = self.hf_token
                        os.environ["HUGGING_FACE_HUB_TOKEN"] = self.hf_token
                except Exception:
                    pass

            # Weights & Biases Experiment Telemetry Integration
            self.wandb_key = os.environ.get("WANDB_API_KEY", "")
            if not self.wandb_key and hasattr(module_manager, "get_config"):
                try:
                    byok = module_manager.get_config().get("byok_keys", {})
                    self.wandb_key = byok.get("wandb", "")
                    if self.wandb_key:
                        os.environ["WANDB_API_KEY"] = self.wandb_key
                except Exception:
                    pass
            self.wandb_run: Any = None
            self.wandb_url: Optional[str] = None
            self.wandb_project: str = "triune-transformer"
            self.active_project: str = "Triune-Base · Adaptive CentroidSteer"
            self.is_streaming_hf = False
            self.hf_dataset_name = ""
            self.hf_config: Optional[str] = "sample-10BT"
            self.hf_split: str = "train"
            self.hf_text_column: str = "text"
            self.hf_stream_dataset: Any = None
            self.hf_stream_iter: Any = None
            self.hf_stream_buffer: deque = deque(maxlen=2000)
            self.hf_stream_stats: Dict[str, Any] = {
                "total_samples_ingested": 0,
                "columns_detected": [],
                "sample_preview": "",
                "last_error": None,
            }

            if HAS_TORCH:
                is_test_runtime = os.environ.get("LUCID_MACHINES_TESTING", "").strip().lower() in {
                    "1",
                    "true",
                    "yes",
                } or os.environ.get("TRIUNE_TESTING", "").strip().lower() in {"1", "true", "yes"}
                self.cuda_init_error: Optional[str] = None
                self.cuda_runtime_version = getattr(torch.version, "cuda", None)
                self.cuda_available = False
                self.device = torch.device("cpu")
                self.device_name = f"CPU ({platform.processor() or 'x86_64'})"
                if not is_test_runtime and torch.cuda.is_available():
                    try:
                        torch.cuda.init()
                        torch.cuda.set_device(0)
                        _cuda_probe = torch.empty(1, device="cuda:0")
                        torch.cuda.synchronize(0)
                        del _cuda_probe
                        self.device = torch.device("cuda:0")
                        self.device_name = torch.cuda.get_device_name(0)
                        self.cuda_available = True
                    except Exception as exc:
                        self.cuda_init_error = f"CUDA initialization failed: {exc}"
                        print(f"[Triune Engine] {self.cuda_init_error}; using CPU.")
                self.pad_token_id = 0
                self.z_loss_coef = 1e-3
                self.loss_fn = nn.CrossEntropyLoss(ignore_index=self.pad_token_id, reduction="none")
                self.router_loss_fn = nn.CrossEntropyLoss()
                self.logs: List[str] = [
                    f"[SYSTEM] PyTorch {torch.__version__} engine initialized on {self.device_name}.",
                    "[ENGINE] TriuneTransformer MoE Engine ready for real training and inference.",
                ]
                if self.cuda_init_error:
                    self.logs.insert(0, f"[GPU] {self.cuda_init_error}")
            else:
                self.device = "cpu"
                self.device_name = f"Host UI Mode ({platform.processor() or 'x86_64'})"
                self.pad_token_id = 0
                self.z_loss_coef = 1e-3
                self.loss_fn = None
                self.router_loss_fn = None
                self.logs: List[str] = [
                    f"[SYSTEM] Studio running in Host UI Mode on {self.device_name}.",
                    "[ENGINE] PyTorch not available in current process. Run with WSL2 for full GPU acceleration.",
                ]
            print(f"[Triune Engine] Initializing Native Engine on: {self.device_name}")

            self.training_engine: Any = None
            self.history: List[Dict[str, Any]] = []
            self.training_task: Optional[asyncio.Task] = None
            self.worker_lock = threading.Lock()
            self.stop_event = threading.Event()
            self.run_id = 0
            self.last_inference_telemetry: Optional[Dict[str, Any]] = None
            self.dag_run_history: deque = deque(maxlen=50)
            self.agent_run_history: deque = deque(maxlen=50)
            self._restore_persisted_session_state()

        def _restore_persisted_session_state(self):
            """Restore cumulative tokens trained, step, and active checkpoint across sessions and reboots."""
            is_test_runtime = os.environ.get("LUCID_MACHINES_TESTING", "").strip().lower() in {
                "1",
                "true",
                "yes",
            } or os.environ.get("TRIUNE_TESTING", "").strip().lower() in {"1", "true", "yes"}
            session_file = Path("checkpoints/session_state.json")
            restored = 0
            explicit_unloaded = False
            if session_file.is_file():
                try:
                    with open(session_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        restored = data.get("total_tokens_trained", data.get("tokens_trained", 0))
                        explicit_unloaded = bool(data.get("model_ejected")) or data.get("weights_loaded") is False
                        if data.get("model_ejected"):
                            self.model_ejected = True
                        if "step" in data and data["step"] > self.step:
                            self.step = data["step"]
                        if data.get("active_checkpoint"):
                            self.active_checkpoint = data["active_checkpoint"]
                        if "active_adapter" in data:
                            self.active_adapter = data["active_adapter"]
                        if data.get("dataset_name"):
                            self.dataset_name = data["dataset_name"]
                        if data.get("hf_dataset_name"):
                            self.hf_dataset_name = data["hf_dataset_name"]
                        if "hf_stream_offset" in data and data["hf_stream_offset"] is not None:
                            self.hf_stream_offset = max(0, int(data["hf_stream_offset"]))
                        saved_path = data.get("local_dataset_path")
                        if not is_test_runtime and saved_path and Path(saved_path).parent in (Path("datasets"), Path("data")):
                            self.dataset_path = saved_path
                        elif not is_test_runtime and _SAFE_HF_REPO_RE.fullmatch(self.dataset_name or ""):
                            self.dataset_path = self.dataset_name
                        if "batch_size" in data and data["batch_size"] > 0:
                            self.batch_size = data["batch_size"]
                        if "seq_len" in data and data["seq_len"] > 0:
                            self.seq_len = data["seq_len"]
                        if "grad_accum_steps" in data and data["grad_accum_steps"] > 0:
                            self.grad_accum_steps = data["grad_accum_steps"]
                        if "gpu_offload_pct" in data:
                            self.gpu_offload_pct = data["gpu_offload_pct"]
                        if "gpu_layers" in data:
                            self.gpu_layers = data["gpu_layers"]
                        if "precision" in data:
                            self.precision = data["precision"]
                        if data.get("active_model_id"):
                            self.active_model_id = data["active_model_id"]
                        if data.get("active_project"):
                            self.active_project = str(data["active_project"])
                        if data.get("architecture_spec"):
                            self.architecture_spec = data["architecture_spec"]
                        if data.get("depth_mode") in ("cortex", "joint", "dynamic"):
                            self.depth_mode = data["depth_mode"]
                        if data.get("lr_peak"):
                            self.lr_peak = float(data["lr_peak"])
                        if "warmup_steps" in data and data["warmup_steps"] is not None:
                            self.warmup_steps = int(data["warmup_steps"])
                        if "lr_cycle_steps" in data and data["lr_cycle_steps"] is not None:
                            saved_cycle = int(data["lr_cycle_steps"])
                            self.lr_cycle_steps = max(50000 if saved_cycle == 25000 else 100, saved_cycle)
                        self.lr_cycle_start_step = 0
                        self.total_steps = max(self.lr_cycle_steps, self.step + 1)
                        self.current_lr = float(self.lr_schedule(self.config, self.step))
                except Exception:
                    pass
            if is_test_runtime:
                self.total_tokens_trained = restored
                self.tokens_trained = restored
                self.current_lr = float(self.lr_schedule(self.config, self.step))
                return

            # Cross-check against latest checkpoint on disk
            from lucid_machines.cli import iter_checkpoint_files

            ckpt_dir = Path("checkpoints")
            ckpts = iter_checkpoint_files(("checkpoints", "checkpoints_full"))
            if ckpts and not self.active_checkpoint:
                try:
                    self.active_checkpoint = str(ckpts[0].relative_to(ckpt_dir)).replace("\\", "/")
                except Exception:
                    self.active_checkpoint = ckpts[0].name

            self.total_tokens_trained = restored
            self.tokens_trained = restored
            self.current_lr = float(self.lr_schedule(self.config, self.step))

            # Auto-restore active checkpoint or transmuted Ollama/GGUF weights on startup
            if HAS_TORCH and not explicit_unloaded:
                saved_ckpt_str = str(self.active_checkpoint or "").strip()
                saved_arch = self.architecture_spec if isinstance(self.architecture_spec, dict) else {}
                if saved_ckpt_str.lower().startswith("ollama:") or saved_ckpt_str.lower().endswith(".gguf"):
                    try:
                        saved_prec = str(saved_arch.get("precision") or "nvfp4").lower()
                        q_arg = "ggml" if saved_prec == "ggml" else "nvfp4"
                        if saved_arch.get("transmute_mode") == "early_exit":
                            self.transmute_hf_model(
                                saved_ckpt_str,
                                quantize=q_arg,
                                active_model_id=self.active_model_id,
                            )
                        else:
                            self.load_hf_model(saved_ckpt_str, quantize=q_arg)
                        print(f"[Triune Engine] Auto-restored local weights: {saved_ckpt_str} ({q_arg})")
                        return
                    except Exception as exc:
                        print(f"[Triune Engine] Could not auto-restore {saved_ckpt_str}: {exc}")
                        self.weights_loaded = False
                        self.model_ejected = True
                        return

            if HAS_TORCH and ckpt_dir.is_dir() and not explicit_unloaded:
                target_ckpt = None
                if self.active_checkpoint:
                    for cand_p in (
                        Path(self.active_checkpoint),
                        ckpt_dir / self.active_checkpoint,
                        Path("checkpoints_full") / self.active_checkpoint,
                    ):
                        if cand_p.is_file():
                            target_ckpt = cand_p
                            break
                if target_ckpt is None and ckpts:
                    target_ckpt = ckpts[0]

                if target_ckpt is not None:
                    defer_restore = os.environ.get("LUCID_MACHINES_DEFER_STARTUP_RESTORE", "").strip().lower() in {
                        "1",
                        "true",
                        "yes",
                        "on",
                    }
                    if defer_restore:
                        self.startup_restore_event.clear()

                        def _deferred_restore() -> None:
                            self._restore_startup_checkpoint(target_ckpt)
                            # The lifespan warmup ran before the weights landed,
                            # so queue kernel warmup again now that they have.
                            try:
                                self.schedule_cuda_inference_warmup()
                            except Exception:
                                pass

                        threading.Thread(
                            target=_deferred_restore,
                            name="studio-startup-restore",
                            daemon=True,
                        ).start()
                        print(f"[Triune Engine] Deferred startup restore queued for {target_ckpt.name}")
                    else:
                        self._restore_startup_checkpoint(target_ckpt)

        def wait_for_startup_restore(self, timeout: Optional[float] = None) -> bool:
            """Block until the (possibly deferred) startup checkpoint restore finishes."""
            return self.startup_restore_event.wait(timeout)

        def _restore_startup_checkpoint(self, target_ckpt: Path) -> None:
            try:
                self.load_model_checkpoint(target_ckpt, restore_optimizer=True)
                if self.total_tokens_trained > 0:
                    msg = f"[Triune Engine] Restored {self.total_tokens_trained:,} historical cumulative trained tokens from previous sessions (step {self.step})."
                    self.logs.insert(0, msg)
                    print(msg)
                loaded_msg = f"[Triune Engine] Auto-restored weights from active checkpoint: {target_ckpt.name}"
                self.logs.insert(0, loaded_msg)
                print(loaded_msg)
            except Exception as exc:
                self.logs.insert(0, f"[Triune Engine] Startup checkpoint {target_ckpt.name} bypassed: {exc}")
            finally:
                self.startup_restore_event.set()

        def _save_persisted_session_state(self):
            """Persist session cumulative tokens and metadata to checkpoints/session_state.json."""
            try:
                session_file = Path("checkpoints/session_state.json")
                repo_session_file = Path(__file__).resolve().parents[2] / "checkpoints" / "session_state.json"
                if (
                    os.environ.get("LUCID_MACHINES_TESTING") == "1"
                    or os.environ.get("TRIUNE_TESTING") == "1"
                    or bool(os.environ.get("PYTEST_CURRENT_TEST"))
                ) and os.path.normcase(os.path.abspath(session_file)) == os.path.normcase(
                    os.path.abspath(repo_session_file)
                ):
                    return
                session_file.parent.mkdir(parents=True, exist_ok=True)
                data = {
                    "total_tokens_trained": self.total_tokens_trained,
                    "tokens_trained": self.tokens_trained,
                    "step": self.step,
                    "active_checkpoint": self.active_checkpoint,
                    "active_adapter": getattr(self, "active_adapter", None),
                    "dataset_name": self.dataset_name,
                    "local_dataset_path": self.dataset_path if self.dataset_type == "local" else None,
                    "hf_dataset_name": self.hf_dataset_name if self.is_streaming_hf else self.dataset_name,
                    "hf_stream_offset": int(
                        getattr(self.hf_stream_dataset, "offset", getattr(self, "hf_stream_offset", 0)) or 0
                    ),
                    "batch_size": self.batch_size,
                    "seq_len": self.seq_len,
                    "grad_accum_steps": self.grad_accum_steps,
                    "gpu_offload_pct": getattr(self, "gpu_offload_pct", 100),
                    "gpu_layers": getattr(self, "gpu_layers", 6),
                    "precision": getattr(self, "precision", "bf16"),
                    "active_model_id": getattr(self, "active_model_id", "triune-small"),
                    "weights_loaded": bool(getattr(self, "weights_loaded", False)),
                    "model_ejected": bool(getattr(self, "model_ejected", False)),
                    "active_project": getattr(self, "active_project", "Triune-Base · Adaptive CentroidSteer"),
                    "architecture_spec": getattr(self, "architecture_spec", {}),
                    "depth_mode": getattr(self, "depth_mode", "dynamic"),
                    "lr_peak": getattr(self, "lr_peak", None),
                    "current_lr": getattr(self, "current_lr", None),
                    "warmup_steps": getattr(self, "warmup_steps", None),
                    "lr_cycle_start_step": getattr(self, "lr_cycle_start_step", 0),
                    "lr_cycle_steps": getattr(self, "lr_cycle_steps", 50000),
                    "updated_at": time.time(),
                }
                with open(session_file, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
            except Exception:
                pass

        def get_scheduled_lr(self, step: int) -> float:
            """Cosine learning rate schedule with linear warmup delegating to canonical scheduler."""
            return float(self.lr_schedule(self.config, step))

        def _detach_prev_streaming_engine(self) -> None:
            prev_disk_eng = getattr(getattr(self, "model", None), "_streaming_engine", None)
            if prev_disk_eng is not None and hasattr(prev_disk_eng, "detach"):
                try:
                    prev_disk_eng.detach()
                except Exception:
                    pass

        def _release_active_model_vram(self) -> None:
            """Release the active model/optimizer/teacher so multi-GB HF/GGUF loads get full VRAM headroom."""
            self._detach_prev_streaming_engine()
            if self.model is not None and HAS_TORCH:
                try:
                    from lucid_machines.inference import release_cuda_graph_runner

                    release_cuda_graph_runner(self.model)
                except Exception:
                    pass
                exit_mgr = getattr(self.model, "_exit_manager", None) or getattr(self.model, "_early_exit_manager", None)
                if exit_mgr is not None:
                    try:
                        if hasattr(exit_mgr, "remove_hooks"):
                            exit_mgr.remove_hooks()
                        exit_mgr.model = None
                    except Exception:
                        pass
                try:
                    self.model.to("cpu")
                except Exception:
                    pass
            if getattr(self, "neuron_scope", None) is not None:
                try:
                    self.neuron_scope.detach()
                    self.neuron_scope.model = None
                except Exception:
                    pass
                self.neuron_scope = None
            finetuner = getattr(self, "active_finetuner", None)
            if finetuner is not None:
                if hasattr(finetuner, "detach_lora"):
                    try:
                        finetuner.detach_lora()
                    except Exception:
                        pass
                self.active_finetuner = None
            self.training_engine = None
            self.model = None
            self.draft_model = None
            self.draft_model_name = None
            self.optimizer = None
            self.distill_teacher = None
            self.tokenizer = None
            self.weights_loaded = False
            gc.collect()
            if HAS_TORCH and getattr(self, "device", None) is not None and self.device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

        def load_draft_model(
            self,
            source: str,
            *,
            quantize: Optional[str] = "nvfp4",
            quantize_lm_head: bool = True,
        ) -> Dict[str, Any]:
            """Load a same-tokenizer draft model for dual-CUDA-Graph speculative decoding."""
            if not HAS_TORCH:
                raise RuntimeError("PyTorch is required to load a speculative draft model.")
            from lucid_machines.inference import load_model_for_inference

            draft, _, _, _, _, _ = load_model_for_inference(
                source,
                device=self.device,
                quantize=quantize,
                quantize_lm_head=quantize_lm_head,
            )
            self.draft_model = draft
            self.draft_model_name = str(source)
            vram = VRAMProfiler.get_vram_stats(self.device)
            return {
                "status": "ok",
                "draft_model": self.draft_model_name,
                "quantize": quantize,
                "vram_gb": vram.get("allocated_gb", 0.0),
            }

        def load_tokenizer(self):
            if self.tokenizer is not None:
                return self.tokenizer
            project_root = Path(__file__).resolve().parent.parent.parent
            for t_path in (
                project_root / "triune_tokenizer.json",
                Path("triune_tokenizer.json"),
                Path("tokenizer.json"),
            ):
                if t_path.is_file():
                    try:
                        from lucid_machines.data.tokenizer import load_tokenizer

                        self.tokenizer = load_tokenizer(t_path)
                        print(
                            f"[Triune Engine] Loaded BPE tokenizer from {t_path} (vocab: {self.tokenizer.get_vocab_size()})"
                        )
                        break
                    except Exception as err:
                        print(f"[Triune Engine] Tokenizer load notice: {err}")
            return self.tokenizer

        def reconfigure_architecture(
            self,
            preset_id: Optional[str] = None,
            *,
            instantiate_model: Optional[bool] = None,
            persist: bool = True,
            **kwargs,
        ) -> Dict[str, Any]:
            """Rebuild TriuneTransformer architecture and optimizer using canonical ModelSpec."""
            from lucid_machines.model.base import build_model_from_spec, get_model_spec

            self.active_runtime = "pytorch"
            self.ollama_model_tag = None
            self.distill_teacher = None

            if getattr(getattr(self, "tokenizer", None), "hf", None) is not None:
                self.tokenizer = None
            self._detach_prev_streaming_engine()

            p_id = preset_id or getattr(self, "active_model_id", "triune-small") or "triune-small"
            spec_overrides = {
                k: kwargs[k]
                for k in (
                    "vocab_size",
                    "num_layers",
                    "hidden_dim",
                    "num_heads",
                    "head_dim",
                    "num_experts",
                    "top_k_experts",
                    "shared_expert",
                    "shared_expert_scale",
                    "expert_hidden_multiplier",
                    "rope_max_seq_len",
                    "router_prefix_layers",
                    "reflex_exit_layer",
                    "limbic_exit_layer",
                    "target_depth_dist",
                    "balance_coef",
                    "depth_mode",
                    "use_fp4",
                    "use_fp8",
                    "precision",
                )
                if k in kwargs and kwargs[k] is not None
            }
            if "balance_loss_weight" in kwargs and kwargs["balance_loss_weight"] is not None:
                spec_overrides["balance_coef"] = float(kwargs["balance_loss_weight"])
                self.balance_loss_weight = float(kwargs["balance_loss_weight"])
            if "depth_mode" in spec_overrides:
                self.depth_mode = str(spec_overrides["depth_mode"])

            spec = get_model_spec(p_id, **spec_overrides)
            base = spec.to_dict()
            base["balance_loss_weight"] = float(getattr(self, "balance_loss_weight", spec.balance_coef))
            self.precision = spec.precision

            if HAS_TORCH and TriuneTransformer is not None:
                self.load_tokenizer()
                total_p, _ = spec.compute_exact_params()
                should_instantiate = (
                    (total_p <= 1_000_000_000) if instantiate_model is None else bool(instantiate_model)
                )
                if not should_instantiate:
                    self._release_active_model_vram()
                else:
                    exec_spec = spec

                    self.model = build_model_from_spec(exec_spec)
                    self.model.model_spec = spec

                    num_layers = spec.num_layers
                    pct = getattr(self, "gpu_offload_pct", 100)
                    if "gpu_layers" in kwargs and kwargs["gpu_layers"] is not None:
                        requested_gpu_layers = max(0, min(num_layers, int(kwargs["gpu_layers"])))
                    elif (
                        total_p <= 150_000_000
                        and not getattr(spec, "use_layer_streaming", False)
                        and self.device.type == "cuda"
                    ):
                        # Sub-150M models fit in <300MB VRAM; keep 100% resident on GPU unless explicitly offloaded
                        requested_gpu_layers = num_layers
                        pct = 100
                        self.gpu_offload_pct = 100
                        self.gpu_layers = num_layers
                    else:
                        requested_gpu_layers = max(0, min(num_layers, int(round((pct / 100.0) * num_layers))))

                    if self.device.type == "cuda":
                        # Only enable activation recomputation when model exceeds 250M params or uses layer streaming;
                        # smaller GPU-resident models keep activations in VRAM to eliminate 2x forward recompute overhead.
                        if (
                            total_p > 250_000_000
                            or requested_gpu_layers < num_layers
                            or getattr(spec, "use_layer_streaming", False)
                        ) and hasattr(self.model, "enable_gradient_checkpointing"):
                            self.model.enable_gradient_checkpointing()
                        target_dtype = (
                            torch.bfloat16
                            if (getattr(self, "precision", "bf16") == "bf16" and torch.cuda.is_bf16_supported())
                            else torch.float32
                        )

                        if (
                            total_p > 150_000_000
                            or requested_gpu_layers < num_layers
                            or getattr(spec, "use_layer_streaming", False)
                        ):
                            layer_bytes = (total_p * 2) / max(1, num_layers)
                            # Allocate up to 2.5GB of GPU VRAM for resident layers, leaving VRAM for embeddings, activations, and buffers
                            max_safe_resident = max(2, min(num_layers, int((2.5 * (1024**3)) / max(1, layer_bytes))))
                            res_layers = min(requested_gpu_layers, max_safe_resident)

                            from lucid_machines.runtime.streaming import LayerStreamingEngine, StreamingConfig

                            streaming_cfg = StreamingConfig(
                                enabled=True,
                                chunk_size=1,
                                pin_memory=False,
                                async_prefetch=True,
                                fp8_weights=(spec.precision == "fp8" or spec.use_fp8),
                                resident_gpu_layers=res_layers,
                            )
                            engine = LayerStreamingEngine(self.model, device=self.device, config=streaming_cfg)
                            engine.attach()
                            self.model._streaming_engine = engine
                        else:
                            self.model = self.model.to(device=self.device, dtype=target_dtype)
                    else:
                        self.model = self.model.to(self.device)

                    from lucid_machines.optim.factory import build_optimizer

                    optim_cfg = {
                        "lr": self.current_lr,
                        "betas": (0.9, 0.95),
                        "weight_decay": 0.01,
                        "galore": True,
                        "galore_rank": getattr(self, "centroid_rank", 64),
                        "galore_update_gap": getattr(self, "centroid_update_gap", 100),
                        "steer_scale": getattr(self, "steer_scale", 0.75),
                        "steer_mode": getattr(self, "steer_mode", "upgraded"),
                        "num_steer_dirs": getattr(self, "num_steer_dirs", 4),
                        "steer_update_gap": getattr(self, "steer_update_gap", 2),
                        "use_rms_steer": getattr(self, "use_rms_steer", False),
                        "galore_lr": getattr(self, "centroid_lr", self.current_lr),
                        "galore_betas": (0.9, 0.999),
                        "galore_weight_decay": 0.01,
                        "use_muon": True,
                        "muon_lr": getattr(self, "muon_lr", 0.02),
                        "muon_momentum": getattr(self, "momentum", 0.95),
                        "muon_weight_decay": 0.01,
                        "use_triangular_core": getattr(self, "use_triangular_core", True),
                        "use_8bit_base": getattr(self, "use_8bit_base", False),
                    }
                    try:
                        self.optimizer = build_optimizer(self.model, optim_cfg)
                        if hasattr(self.optimizer, "use_rms_steer"):
                            self.optimizer.use_rms_steer = bool(getattr(self, "use_rms_steer", False))
                    except Exception:
                        self.optimizer = torch.optim.AdamW(
                            self.model.parameters(), lr=self.current_lr, weight_decay=0.01
                        )

                    if getattr(self.model, "_streaming_engine", None) is not None:
                        self.model._streaming_engine.set_optimizer(self.optimizer)

                    from lucid_machines.trainer.engine import TrainingEngine

                    self.training_engine = TrainingEngine(self)
                    self.training_engine.step = self.step

            if p_id != getattr(self, "active_model_id", None):
                self.history = []
                self.last_exit_usage = None
                self.last_loss = None
                self.active_checkpoint = None

            self.active_model_id = p_id
            self.architecture_spec = base
            self.weights_loaded = False
            self.model_ejected = False
            if "gpu_layers" in kwargs and kwargs["gpu_layers"] is not None:
                self.gpu_layers = max(0, min(base["num_layers"], int(kwargs["gpu_layers"])))
                self.gpu_offload_pct = int(round((self.gpu_layers / max(1, base["num_layers"])) * 100))
            else:
                pct = getattr(self, "gpu_offload_pct", 100)
                self.gpu_layers = max(0, min(base["num_layers"], int(round((pct / 100.0) * base["num_layers"]))))
            if "recommended_batch" in base and "batch_size" not in kwargs:
                self.batch_size = base["recommended_batch"]
            if "recommended_seq" in base and "seq_len" not in kwargs:
                self.seq_len = base["recommended_seq"]
            if "batch_size" in kwargs and kwargs["batch_size"]:
                self.batch_size = kwargs["batch_size"]
            if "seq_len" in kwargs and kwargs["seq_len"]:
                self.seq_len = kwargs["seq_len"]

            if persist:
                self._save_persisted_session_state()

            log_msg = f"[Triune Engine] Architecture active: {base.get('name', p_id)} ({base['num_layers']}L, {base['hidden_dim']}d, {base['num_heads']}H, {base['num_experts']}E, {base['precision'].upper()}). Optimizer rebuilt."
            self.logs.insert(0, log_msg)
            print(log_msg)
            return base

        def _get_current_exit_usage(self) -> Optional[Dict[str, float]]:
            """Return strictly measured exit head usage percentages, or None if unmeasured."""
            if self.history and "exit_usage" in self.history[-1] and self.history[-1]["exit_usage"]:
                return self.history[-1]["exit_usage"]
            if getattr(self, "last_exit_usage", None):
                return self.last_exit_usage
            if getattr(self, "training_engine", None) is not None and hasattr(self.training_engine, "depth_usage_ema"):
                try:
                    ema = self.training_engine.depth_usage_ema
                    if ema is not None and getattr(self, "step", 0) > 0:
                        d_vals = ema.tolist() if torch.is_tensor(ema) else list(ema)
                        if d_vals and len(d_vals) >= 3:
                            tot = sum(d_vals) or 1.0
                            return {
                                "reflex": round((float(d_vals[0]) / tot) * 100.0, 1),
                                "limbic": round((float(d_vals[1]) / tot) * 100.0, 1),
                                "cortex": round((float(d_vals[2]) / tot) * 100.0, 1),
                            }
                except Exception:
                    pass
            return None

        def _get_target_exit_distribution(self) -> Optional[Dict[str, float]]:
            """Return the configured target depth distribution of the active model as percentages."""
            router = getattr(getattr(self, "model", None), "router", None)
            dist = getattr(router, "target_depth_dist", None)
            if dist is None and getattr(self, "architecture_spec", None):
                dist = self.architecture_spec.get("target_depth_dist")
            if dist is None and not getattr(getattr(self, "model", None), "_is_external_hf", False):
                preset_id = getattr(self, "active_model_id", "") or ""
                preset = globals().get("MODEL_PRESETS", {}).get(preset_id)
                if isinstance(preset, dict):
                    dist = preset.get("target_depth_dist")
                if dist is None:
                    try:
                        from lucid_machines.model.config import TARGET_DEPTH_DIST

                        dist = TARGET_DEPTH_DIST
                    except Exception:
                        dist = (0.34, 0.33, 0.33)
            if dist is not None:
                try:
                    d_vals = dist.tolist() if torch.is_tensor(dist) else list(dist)
                    if d_vals and len(d_vals) >= 3:
                        tot = sum(d_vals) or 1.0
                        return {
                            "reflex": round((float(d_vals[0]) / tot) * 100.0, 1),
                            "limbic": round((float(d_vals[1]) / tot) * 100.0, 1),
                            "cortex": round((float(d_vals[2]) / tot) * 100.0, 1),
                        }
                except Exception:
                    pass
            return None

        def _get_current_throughput(self) -> int:
            """Return the latest measured step throughput or 0 if idle."""
            if not getattr(self, "is_training", False):
                return 0
            if self.history and "throughput" in self.history[-1]:
                return int(self.history[-1]["throughput"] or 0)
            return 0

        def _get_last_measured_throughput(self) -> int:
            """Return the last measured step throughput regardless of whether training is active."""
            if self.history and "throughput" in self.history[-1]:
                return int(self.history[-1]["throughput"] or 0)
            return 0

        def load_model_checkpoint(
            self,
            checkpoint_path: str | Path,
            *,
            restore_optimizer: bool = True,
            precision_override: Optional[str] = None,
            persist: bool = True,
        ) -> Dict[str, Any]:
            """Load a checkpoint only after matching the model architecture and validating every weight."""
            if getattr(getattr(self, "tokenizer", None), "hf", None) is not None:
                self.tokenizer = None
            self._detach_prev_streaming_engine()
            from lucid_machines.inference import (
                build_junkie_v2_from_checkpoint,
                is_junkie_v2_checkpoint,
                safe_torch_load,
            )

            p = Path(checkpoint_path).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
            if p.suffix.lower() == ".safetensors":
                from safetensors.torch import load_file

                checkpoint = load_file(str(p), device="cpu")
            else:
                checkpoint = safe_torch_load(p)
            if not isinstance(checkpoint, dict):
                raise ValueError("Checkpoint contents must be a state dictionary or a checkpoint mapping.")

            if is_junkie_v2_checkpoint(checkpoint):
                self.model = build_junkie_v2_from_checkpoint(
                    checkpoint,
                    vocab_size_fallback=32000,
                    device=self.device,
                )
                cfg_dict = dict(checkpoint.get("model_config") or {})
                ckpt_root = Path("checkpoints").resolve()
                try:
                    self.active_checkpoint = str(p.relative_to(ckpt_root)).replace("\\", "/")
                except Exception:
                    self.active_checkpoint = p.name
                self.active_model_id = _derive_junkie_model_id(checkpoint, p)
                self.architecture_spec = {
                    **cfg_dict,
                    "num_layers": int(cfg_dict.get("num_prelude_layers", 2))
                    + int(cfg_dict.get("num_loop_layers", 5))
                    + int(cfg_dict.get("num_coda_layers", 2)),
                    "precision": "bf16" if self.device.type == "cuda" else "fp32",
                    "name": str(
                        cfg_dict.get("name")
                        or checkpoint.get("model_name")
                        or checkpoint.get("preset")
                        or self.active_model_id
                    ),
                }
                self.weights_loaded = True
                self.model_ejected = False
                self.explicit_architecture_active = False
                self.active_runtime = "pytorch"
                self.ollama_model_tag = None
                self.inference_warmup_status = "ready"
                self.inference_warmup_error = None
                self.step = int(checkpoint.get("step", 0) or 0)
                self.total_tokens_trained = int(checkpoint.get("tokens_seen", 0) or 0)
                self.tokens_trained = self.total_tokens_trained
                self.optimizer = None
                saved_loss = float(
                    checkpoint.get("best_eval_loss") or checkpoint.get("eval_loss") or checkpoint.get("loss") or 0.0
                )
                self.history = []
                self.last_loss = saved_loss if saved_loss > 0 else None
                self.last_exit_usage = None
                if persist:
                    self._save_persisted_session_state()
                return {
                    "checkpoint": self.active_checkpoint,
                    "step": self.step,
                    "tokens_trained": self.total_tokens_trained,
                    "loss": self.last_loss,
                    "exit_usage": None,
                    "target_exit_distribution": self._get_target_exit_distribution(),
                    "throughput": 0,
                    "architecture": self.architecture_spec,
                    "active_model": self.active_model_id,
                    "weights_loaded": True,
                    "runtime": "pytorch",
                }

            model_id, arch_overrides = _checkpoint_architecture(checkpoint, self.architecture_spec)
            arch_overrides.update(
                {
                    "depth_mode": checkpoint.get("config", {}).get("depth_mode", self.depth_mode)
                    if isinstance(checkpoint.get("config"), dict)
                    else self.depth_mode,
                    "precision": checkpoint.get("config", {}).get("precision", self.precision)
                    if isinstance(checkpoint.get("config"), dict)
                    else self.precision,
                }
            )
            if precision_override is not None:
                if precision_override not in ("bf16", "fp16", "fp32", "fp8", "fp4"):
                    raise ValueError(f"Unsupported precision override: {precision_override}")
                arch_overrides["precision"] = precision_override
                arch_overrides["use_fp4"] = precision_override == "fp4"
                arch_overrides["use_fp8"] = precision_override == "fp8"
            self.reconfigure_architecture(model_id, persist=persist, **arch_overrides)

            state_dict = checkpoint.get("model_state", checkpoint)
            state_dict = {str(key).removeprefix("_orig_mod."): value for key, value in state_dict.items()}
            self.model.load_state_dict(state_dict, strict=True)
            del state_dict
            if isinstance(checkpoint, dict):
                checkpoint.pop("model_state", None)
            if getattr(self.model, "_streaming_engine", None) is None:
                if self.device.type == "cuda":
                    target_dtype = (
                        torch.bfloat16
                        if (getattr(self, "precision", "bf16") == "bf16" and torch.cuda.is_bf16_supported())
                        else torch.float32
                    )
                    self.model = self.model.to(device=self.device, dtype=target_dtype)
                    total_p = sum(p_t.numel() for p_t in self.model.parameters())
                    if total_p > 250_000_000 and hasattr(self.model, "enable_gradient_checkpointing"):
                        self.model.enable_gradient_checkpointing()
                else:
                    self.model = self.model.to(self.device)

            if "step" in checkpoint:
                self.step = int(checkpoint["step"])
            if self.training_engine is not None:
                self.training_engine.step = self.step
                if checkpoint.get("depth_usage_ema") is not None:
                    try:
                        ema_t = checkpoint["depth_usage_ema"]
                        if not isinstance(ema_t, torch.Tensor):
                            ema_t = torch.tensor(ema_t, dtype=torch.float32)
                        self.training_engine.depth_usage_ema = ema_t.to(device=self.device, dtype=torch.float32)
                    except Exception:
                        pass
            config = checkpoint.get("config", {}) if isinstance(checkpoint.get("config"), dict) else {}
            restored_tokens = checkpoint.get("total_tokens_trained", checkpoint.get("tokens_trained", 0))
            if not restored_tokens and self.step > 0:
                restored_tokens = (
                    self.step
                    * int(config.get("batch_size", checkpoint.get("batch_size", 4)))
                    * int(config.get("seq_len", checkpoint.get("seq_len", 64)))
                    * int(config.get("grad_accum_steps", checkpoint.get("grad_accum_steps", 4)))
                )
            self.total_tokens_trained = max(
                int(getattr(self, "total_tokens_trained", 0) or 0), int(restored_tokens or 0)
            )
            self.tokens_trained = self.total_tokens_trained
            self.active_checkpoint = p.name
            self.weights_loaded = True
            self.model_ejected = False
            self.explicit_architecture_active = False
            self.active_runtime = "pytorch"
            self.ollama_model_tag = None
            self.inference_warmup_status = "pending"
            self.inference_warmup_error = None
            self.current_lr = float(self.lr_schedule(self.config, self.step))
            if self.optimizer is not None:
                self.set_optimizer_lr(self.optimizer, self.current_lr)

            if restore_optimizer and checkpoint.get("optimizer_state") and self.optimizer:
                try:
                    opt_state = checkpoint["optimizer_state"]
                    centroid_cls = _centroid_steer_optimizer_cls()
                    if centroid_cls is not None and isinstance(self.optimizer, centroid_cls):
                        if "layer_groups" in opt_state and "base_optimizer" in opt_state:
                            self.optimizer.load_state_dict(opt_state)
                        elif "state" in opt_state and "param_groups" in opt_state:
                            base_p_count = sum(
                                len(g.get("params", [])) for g in self.optimizer.base_optimizer.param_groups
                            )
                            saved_p_count = sum(len(g.get("params", [])) for g in opt_state.get("param_groups", []))
                            if base_p_count == saved_p_count and len(self.optimizer.base_optimizer.param_groups) == len(
                                opt_state.get("param_groups", [])
                            ):
                                self.optimizer.base_optimizer.load_state_dict(opt_state)
                            else:
                                self.logs.insert(
                                    0,
                                    f"[CHECKPOINT] Optimizer state skipped: schema mismatch ({saved_p_count} vs {base_p_count} params). Re-initialized cleanly.",
                                )
                    else:
                        self.optimizer.load_state_dict(opt_state)
                except Exception as exc:
                    # Inference weights are valid even when an old optimizer schema is not.
                    self.logs.insert(0, f"[CHECKPOINT] Optimizer state not restored: {exc}")
                finally:
                    if isinstance(checkpoint, dict):
                        checkpoint.pop("optimizer_state", None)
            import gc

            gc.collect()

            saved_loss = float(checkpoint.get("loss", 0.0) or 0.0)
            saved_depth_ema = checkpoint.get("depth_usage_ema")
            exit_usage_dict = None
            if saved_depth_ema is not None:
                try:
                    if torch.is_tensor(saved_depth_ema):
                        d_vals = saved_depth_ema.tolist()
                    elif isinstance(saved_depth_ema, (list, tuple)):
                        d_vals = list(saved_depth_ema)
                    else:
                        d_vals = None
                    if d_vals and len(d_vals) >= 3:
                        tot = sum(d_vals) or 1.0
                        exit_usage_dict = {
                            "reflex": round((float(d_vals[0]) / tot) * 100.0, 1),
                            "limbic": round((float(d_vals[1]) / tot) * 100.0, 1),
                            "cortex": round((float(d_vals[2]) / tot) * 100.0, 1),
                        }
                except Exception:
                    pass
            self.history = []
            self.last_loss = saved_loss if saved_loss > 0 else getattr(self, "last_loss", None)
            self.last_exit_usage = exit_usage_dict

            if self.step > 0 and saved_loss > 0:
                self.history.append(
                    {
                        "step": self.step,
                        "loss": round(saved_loss, 4),
                        "lm_loss": round(saved_loss, 4),
                        "router_loss": 0.0,
                        "throughput": 0,
                        "lr": round(self.current_lr, 7),
                        "tokens_trained": self.total_tokens_trained,
                        "exit_usage": exit_usage_dict,
                    }
                )

            if persist:
                self._save_persisted_session_state()
            return {
                "checkpoint": p.name,
                "step": self.step,
                "tokens_trained": self.total_tokens_trained,
                "loss": saved_loss if saved_loss > 0 else None,
                "exit_usage": exit_usage_dict,
                "target_exit_distribution": self._get_target_exit_distribution(),
                "throughput": self._get_current_throughput(),
                "architecture": self.architecture_spec,
                "active_model": self.active_model_id,
                "weights_loaded": True,
                "runtime": "pytorch",
            }

        def load_hf_model(
            self,
            model_source: str | Path,
            *,
            nvfp4: bool = False,
            quantize: Optional[str] = None,
            disk_stream: bool = False,
            quantize_lm_head: bool = False,
            disk_cache_dir: Optional[str] = None,
            local_files_only: bool = False,
            expert_pager: bool = False,
            expert_store: Optional[str] = None,
            max_gpu_experts: int = 16,
            max_ram_experts: int = 64,
            cartridge_path: Optional[str] = None,
            dynamic_tokenizer_path: Optional[str] = None,
        ) -> Dict[str, Any]:
            """Load a Hugging Face repo, local CausalLM directory, or NVFP4 disk cache."""
            from lucid_machines.inference import load_model_for_inference

            with self.worker_lock:
                self._release_active_model_vram()

            self.optimizer = None
            self.active_adapter = None
            self.active_finetuner = None
            self.streaming_engine = None
            self.is_training = False

            if quantize:
                quant_mode = str(quantize).strip().lower()
                if quant_mode in ("none", "bf16", "fp16", "fp32"):
                    quant_mode = None
            else:
                quant_mode = "nvfp4" if (nvfp4 and not disk_stream) else None
            model, tok, metadata, dev, pad_id, _eos_id = load_model_for_inference(
                model_source,
                device=self.device,
                quantize=quant_mode,
                disk_stream=disk_stream,
                disk_cache_dir=disk_cache_dir,
                quantize_lm_head=quantize_lm_head,
                local_files_only=local_files_only,
            )
            if dynamic_tokenizer_path:
                from lucid_machines.data.dynamic_tokenizer import DynamicTokenizer

                base_t = getattr(tok, "hf", tok)
                tok = DynamicTokenizer.load_rules(dynamic_tokenizer_path, base_tokenizer=base_t)
            if expert_pager and hasattr(model, "enable_expert_paging"):
                store_target = expert_store or str(Path("checkpoints") / f"{Path(str(model_source)).stem}_experts")
                model.enable_expert_paging(
                    store_target, max_gpu_experts=int(max_gpu_experts), max_ram_experts=int(max_ram_experts)
                )
            if cartridge_path:
                from lucid_machines.model.engram_memory import DeltaNetMemoryCartridge

                self.active_cartridge = DeltaNetMemoryCartridge.load(cartridge_path)
            self.model = model
            self.tokenizer = tok
            self.pad_token_id = int(pad_id)
            self.eos_token_id = int(_eos_id)
            source_str = str(model_source)
            self.active_checkpoint = Path(source_str).name or source_str
            self.active_model_id = source_str
            self.weights_loaded = True
            self.model_ejected = False
            self.explicit_architecture_active = False
            runtime_label = (
                "ggml"
                if (metadata or {}).get("quantized_ggml")
                else ("nvfp4" if ((metadata or {}).get("quantized_nvfp4") or nvfp4 or disk_stream) else "pytorch")
            )
            self.active_runtime = runtime_label
            self.ollama_model_tag = None
            self.step = 0
            self.total_tokens_trained = 0
            self.history = []

            hf_cfg = getattr(model, "config", None)
            num_layers = int(getattr(hf_cfg, "num_hidden_layers", getattr(hf_cfg, "n_layer", 0)) or 0)
            hidden_dim = int(getattr(hf_cfg, "hidden_size", getattr(hf_cfg, "n_embd", 0)) or 0)
            num_heads = int(getattr(hf_cfg, "num_attention_heads", getattr(hf_cfg, "n_head", 0)) or 0)
            vocab_size = int(getattr(hf_cfg, "vocab_size", 0) or 0)
            head_dim = (hidden_dim // num_heads) if (hidden_dim and num_heads) else 0
            total_params = sum(p_t.numel() for p_t in model.parameters())
            # Triton NVFP4 kernels operate natively under BF16/FP32 autocast rather than TE FP4BlockScaling.
            self.precision = "bf16" if self.device.type == "cuda" else "fp32"
            if not hasattr(model, "init_cache"):
                model._is_external_hf = True
            self.architecture_spec = {
                "preset_id": source_str,
                "name": source_str,
                "tier": "HF NVFP4 Disk-Stream" if disk_stream else ("HF NVFP4" if nvfp4 else "HF CausalLM"),
                "num_layers": num_layers,
                "hidden_dim": hidden_dim,
                "num_heads": num_heads,
                "head_dim": head_dim,
                "vocab_size": vocab_size,
                "num_experts": 0,
                "total_params": total_params,
                "active_params": total_params,
                "precision": "ggml" if (metadata or {}).get("quantized_ggml") else ("nvfp4" if (nvfp4 or disk_stream) else self.precision),
                "disk_stream": bool(disk_stream or (Path(source_str) / "manifest.json").is_file()),
                "nvfp4": bool(nvfp4 or disk_stream),
                "metadata": {k: str(v) for k, v in (metadata or {}).items() if k != "streaming_engine"},
            }
            self._save_persisted_session_state()
            return {
                "checkpoint": self.active_checkpoint,
                "step": 0,
                "tokens_trained": 0,
                "loss": None,
                "exit_usage": None,
                "target_exit_distribution": None,
                "throughput": 0,
                "architecture": self.architecture_spec,
                "active_model": self.active_model_id,
                "weights_loaded": True,
                "runtime": runtime_label,
            }

        def load_ollama_model(self, raw_tag: str) -> Dict[str, Any]:
            """Activate an already-pulled local Ollama model for native Studio loopback inference."""
            from lucid_machines.runtime.model_scanner import (
                _is_tag_live_in_ollama,
                inspect_model_spec_for_upgrade,
                query_ollama_running_tags,
            )

            clean_tag = str(raw_tag or "").strip()
            if clean_tag.lower().startswith("ollama:"):
                clean_tag = clean_tag[len("ollama:") :].strip()
            if not clean_tag:
                raise RuntimeError("Missing Ollama model tag.")

            running_tags = query_ollama_running_tags()
            if not _is_tag_live_in_ollama(clean_tag, running_tags):
                raise RuntimeError(
                    f"{raw_tag} is an Ollama / GGUF binary not currently active in Ollama. Start Ollama (`ollama run {clean_tag}`) or use 'Transmute' to inspect/upgrade."
                )

            if getattr(self, "neuron_scope", None) is not None:
                try:
                    self.neuron_scope.detach()
                    self.neuron_scope.model = None
                except Exception:
                    pass

            # Free PyTorch CUDA weights so local Ollama keeps full GPU VRAM headroom
            with self.worker_lock:
                self._release_active_model_vram()

            inspected = inspect_model_spec_for_upgrade(f"ollama:{clean_tag}")
            if inspected is not None:
                n_layers, h_dim, n_heads, _, vocab_size, arch_family = inspected
            else:
                n_layers, h_dim, n_heads, vocab_size, arch_family = 0, 0, 0, 0, "Ollama GGUF"

            self.active_runtime = "ollama"
            self.ollama_model_tag = clean_tag
            self.active_model_id = f"ollama:{clean_tag}"
            self.active_checkpoint = clean_tag
            self.weights_loaded = True
            self.model_ejected = False
            self.explicit_architecture_active = False
            self.step = 0
            self.total_tokens_trained = 0
            self.history = []
            self.architecture_spec = {
                "preset_id": self.active_model_id,
                "name": clean_tag,
                "tier": f"Ollama Local ({arch_family})",
                "num_layers": int(n_layers),
                "hidden_dim": int(h_dim),
                "num_heads": int(n_heads),
                "head_dim": (int(h_dim) // int(n_heads)) if (h_dim and n_heads) else 0,
                "vocab_size": int(vocab_size),
                "num_experts": 0,
                "total_params": 0,
                "active_params": 0,
                "precision": "gguf",
                "runtime": "ollama",
                "weights_transferred": True,
            }
            self._save_persisted_session_state()
            return {
                "checkpoint": self.active_checkpoint,
                "step": 0,
                "tokens_trained": 0,
                "loss": None,
                "exit_usage": None,
                "target_exit_distribution": None,
                "throughput": 0,
                "architecture": self.architecture_spec,
                "active_model": self.active_model_id,
                "weights_loaded": True,
                "runtime": "ollama",
            }

        def generate_ollama_text(
            self,
            messages: List[Any],
            max_new_tokens: int = 256,
            temperature: float = 0.7,
            cancel_event: Any = None,
            on_text: Any = None,
        ) -> Dict[str, Any]:
            """Stream completions directly from the local Ollama daemon (/api/chat)."""
            from lucid_machines.runtime.model_scanner import stream_ollama_chat

            tag = self.ollama_model_tag or (
                str(self.active_model_id).removeprefix("ollama:")
                if str(self.active_model_id).lower().startswith("ollama:")
                else str(self.active_checkpoint or "")
            )
            if not tag:
                raise RuntimeError("No active Ollama model tag configured.")

            res = stream_ollama_chat(
                tag,
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                cancel_event=cancel_event,
                on_text=on_text,
            )
            res["vram_gb"] = (
                round(torch.cuda.memory_allocated(self.device) / (1024**3), 2)
                if HAS_TORCH and getattr(self.device, "type", "") == "cuda"
                else 0.0
            )
            return res

        def transmute_hf_model(
            self,
            source: str,
            *,
            reflex_ratio: float = 0.25,
            mode: str = "early_exit",
            num_experts: int = 8,
            rank: int = 64,
            quantize: Optional[str] = None,
            disk_stream: bool = False,
            disk_cache_dir: Optional[str] = None,
            use_jev: bool = True,
            jev_threshold: float = 0.85,
            calibrate: bool = False,
            active_model_id: Optional[str] = None,
        ) -> Dict[str, Any]:
            """Load real weights from a local/HF CausalLM and transmute them into a 3-tier Triune model."""
            from lucid_machines.inference import load_model_for_inference
            from lucid_machines.model.transmuter import transfer_weights_to_native_triune, transmute_hf_to_triune

            with self.worker_lock:
                self._release_active_model_vram()

            source_str = str(source).strip()
            mode_norm = str(mode or "early_exit").strip().lower()
            transfer_report: Dict[str, Any] = {}

            if mode_norm == "native_distill":
                teacher_model, tokenizer, metadata, actual_dev, pad_id, eos_id = load_model_for_inference(
                    source_str,
                    device="cpu",
                    quantize=None,
                    disk_stream=False,
                )
                model, transfer_report = transfer_weights_to_native_triune(
                    teacher_model,
                    tokenizer,
                    reflex_ratio=reflex_ratio,
                    num_experts=num_experts,
                )
                # Keep teacher on CPU for optional follow-up distillation steps without blowing GPU VRAM
                self.distill_teacher = teacher_model
                if hasattr(model, "to") and self.device.type == "cuda":
                    try:
                        model = model.to(self.device)
                        actual_dev = self.device
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        model = model.to("cpu")
                        actual_dev = torch.device("cpu")
                if self.device.type == "cuda":
                    gc.collect()
                    torch.cuda.empty_cache()
            else:
                model, tokenizer, metadata, actual_dev, pad_id, eos_id = transmute_hf_to_triune(
                    source_str,
                    reflex_ratio=reflex_ratio,
                    quantize=quantize,
                    disk_stream=disk_stream,
                    disk_cache_dir=disk_cache_dir,
                    rank=int(rank),
                    use_jev=use_jev,
                    jev_threshold=float(jev_threshold),
                    calibrate=bool(calibrate),
                    device=self.device,
                )
                self.distill_teacher = None
                transfer_report = {
                    "weights_transferred": bool(metadata.get("weights_transferred", True)),
                    "transmute_mode": "early_exit",
                    "reflex_exit_layer": metadata.get("reflex_exit_layer"),
                    "limbic_exit_layer": metadata.get("limbic_exit_layer"),
                    "num_layers": metadata.get("num_layers"),
                    "use_jev": bool(metadata.get("use_jev", use_jev)),
                    "exits_calibrated": bool(metadata.get("exits_calibrated", False)),
                    "exit_calibration": metadata.get("exit_calibration"),
                    "needs_distillation": False,
                }

            ckpt_label = (
                source_str if source_str.lower().startswith("ollama:") else (Path(source_str).name or source_str)
            )
            slug_base = (
                source_str.removeprefix("ollama:")
                if source_str.lower().startswith("ollama:")
                else Path(source_str).stem
            )
            with self.worker_lock:
                self.model = model
                self.device = actual_dev
                self.model_device = actual_dev
                self.tokenizer = tokenizer
                self.pad_token_id = int(pad_id)
                self.eos_token_id = int(eos_id)
                self._pad_id = pad_id
                self._eos_id = eos_id
                self.optimizer = None
                self.active_runtime = (
                    "ggml"
                    if (metadata or {}).get("quantized_ggml")
                    else ("nvfp4" if ((metadata or {}).get("quantized_nvfp4") or quantize == "nvfp4" or disk_stream) else "pytorch")
                )
                self.ollama_model_tag = None
                self.active_checkpoint = ckpt_label
                self.active_model_id = active_model_id or f"triune-{slug_base or 'transmuted'}"
                self.weights_loaded = bool(transfer_report.get("weights_transferred", True))
                self.model_ejected = False
                self.explicit_architecture_active = False
                self.step = 0
                self.total_tokens_trained = 0
                self.history = []

                text_cfg = getattr(getattr(model, "config", None), "text_config", getattr(model, "config", None))
                num_layers = int(
                    getattr(model, "num_layers", None)
                    or getattr(text_cfg, "num_hidden_layers", getattr(text_cfg, "n_layer", 0))
                    or 0
                )
                hidden_dim = int(
                    getattr(model, "hidden_dim", None)
                    or getattr(text_cfg, "hidden_size", getattr(text_cfg, "n_embd", 0))
                    or 0
                )
                num_heads = int(
                    getattr(model, "num_heads", None)
                    or getattr(text_cfg, "num_attention_heads", getattr(text_cfg, "n_head", 0))
                    or 0
                )
                vocab_size = int(getattr(model, "vocab_size", None) or getattr(text_cfg, "vocab_size", 0) or 0)
                total_params = sum(p_t.numel() for p_t in model.parameters())
                self.precision = "bf16" if actual_dev.type == "cuda" else "fp32"

                if getattr(self, "neuron_scope", None) is not None:
                    try:
                        self.neuron_scope.detach()
                        self.neuron_scope.model = self.model
                    except Exception:
                        pass

                self.architecture_spec = {
                    "preset_id": self.active_model_id,
                    "name": source_str,
                    "tier": f"Triune Transmuted ({'Native Surgery' if mode_norm == 'native_distill' else '3-Tier Early Exit'})",
                    "num_layers": num_layers,
                    "hidden_dim": hidden_dim,
                    "num_heads": num_heads,
                    "head_dim": (hidden_dim // num_heads) if (hidden_dim and num_heads) else 0,
                    "vocab_size": vocab_size,
                    "num_experts": int(num_experts) if mode_norm == "native_distill" else 0,
                    "reflex_exit_layer": int(
                        getattr(model, "reflex_exit_layer", transfer_report.get("reflex_exit_layer") or 1)
                    ),
                    "limbic_exit_layer": int(
                        getattr(model, "limbic_exit_layer", transfer_report.get("limbic_exit_layer") or 2)
                    ),
                    "total_params": total_params,
                    "active_params": total_params,
                    "precision": (
                        "nvfp4"
                        if (quantize == "nvfp4" or disk_stream or metadata.get("quantized_nvfp4"))
                        else self.precision
                    ),
                    "device": str(actual_dev),
                    "weights_transferred": True,
                    "transmute_mode": mode_norm,
                }
                self._save_persisted_session_state()
            return {
                "active_model_id": self.active_model_id,
                "checkpoint": self.active_checkpoint,
                "architecture": self.architecture_spec,
                "transfer_report": transfer_report,
                "weights_transferred": bool(transfer_report.get("weights_transferred", True)),
            }

        def lazy_init_model(self):
            if not HAS_TORCH or TriuneTransformer is None:
                raise RuntimeError("PyTorch is not installed in this environment.")
            if self.model is not None:
                return
            if self.model_ejected:
                raise RuntimeError("The local model was ejected. Load a checkpoint or select a model first.")
            if getattr(self, "explicit_architecture_active", False):
                spec_dict = getattr(self, "architecture_spec", {}) or {}
                self.reconfigure_architecture(
                    getattr(self, "active_model_id", "triune-small"),
                    instantiate_model=True,
                    num_layers=spec_dict.get("num_layers"),
                    hidden_dim=spec_dict.get("hidden_dim"),
                    num_heads=spec_dict.get("num_heads"),
                    head_dim=spec_dict.get("head_dim"),
                    num_experts=spec_dict.get("num_experts"),
                    precision=getattr(self, "precision", None),
                    depth_mode=getattr(self, "depth_mode", None),
                )
                return
            active_candidates: List[Path] = []
            if self.active_checkpoint:
                active_candidates.append(Path(self.active_checkpoint))
                for folder in ("checkpoints", "checkpoints_full"):
                    active_candidates.append(Path(folder) / self.active_checkpoint)
                    active_candidates.append(Path(folder) / Path(self.active_checkpoint).name)
            active_path = next((path for path in active_candidates if path.is_file()), None)
            if active_path is not None:
                checkpoint_path = active_path
            else:
                from lucid_machines.cli import iter_checkpoint_files

                candidates = iter_checkpoint_files(("checkpoints", "checkpoints_full"))
                checkpoint_path = candidates[0] if candidates else None
            if checkpoint_path is not None:
                try:
                    restored = self.load_model_checkpoint(checkpoint_path)
                except Exception as err:
                    self.weights_loaded = False
                    self.active_checkpoint = None
                    raise RuntimeError(
                        f"Could not restore trained checkpoint {checkpoint_path.name}; local inference was stopped "
                        f"instead of using random weights. {err}"
                    ) from err
                msg = f"[Triune Engine] Auto-restored active weights from {restored['checkpoint']} (step {restored['step']})."
                self.logs.insert(0, msg)
                print(msg)
            elif self.model is None:
                self.reconfigure_architecture(getattr(self, "active_model_id", "triune-small"))

            print(
                f"[Triune Engine] Loaded 6-Layer MoE TriuneTransformer (32k vocab, 4 experts, Centroid+Muon Optimizer) on {self.device_name}."
            )

        def connect_hf_stream(
            self,
            dataset_name: str,
            config: Optional[str] = None,
            split: str = "train",
            text_column: Optional[str] = None,
        ) -> Dict[str, Any]:
            """Connect directly to any Hugging Face dataset via streaming API with optional authentication."""
            self.load_tokenizer()
            canonical_hf_aliases = {
                "fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
                "HuggingFaceFW/fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
                "streaming": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
                "tinystories": ("roneneldan/TinyStories", None, "text"),
                "roneneldan/TinyStories": ("roneneldan/TinyStories", None, "text"),
                "wikitext": ("Salesforce/wikitext", "wikitext-103-raw-v1", "text"),
                "wikitext-103": ("Salesforce/wikitext", "wikitext-103-raw-v1", "text"),
                "wikitext-103-raw-v1": ("Salesforce/wikitext", "wikitext-103-raw-v1", "text"),
                "Salesforce/wikitext": ("Salesforce/wikitext", "wikitext-103-raw-v1", "text"),
                "openwebtext": ("Skylion007/openwebtext", None, "text"),
                "Skylion007/openwebtext": ("Skylion007/openwebtext", None, "text"),
                "gsm8k": ("openai/gsm8k", "main", "question"),
                "openai/gsm8k": ("openai/gsm8k", "main", "question"),
                "c4": ("allenai/c4", "en", "text"),
                "allenai/c4": ("allenai/c4", "en", "text"),
                "falcon-refinedweb": ("tiiuae/falcon-refinedweb", None, "content"),
                "tiiuae/falcon-refinedweb": ("tiiuae/falcon-refinedweb", None, "content"),
            }
            if dataset_name in canonical_hf_aliases:
                canon_name, canon_cfg, canon_col = canonical_hf_aliases[dataset_name]
                dataset_name = canon_name
                if not config:
                    config = canon_cfg
                if not text_column:
                    text_column = canon_col

            token = self.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
            if token and (token.startswith("hf_testtoken") or token == "dummy" or len(token) < 10):
                token = None

            ds = None
            first_sample = None
            resolved_config = config or "default"

            print(
                f"[Triune Engine] Connecting to Hugging Face stream: '{dataset_name}' (config: {resolved_config}, split: {split}, token: {'[ACTIVE]' if token else '[UNAUTHENTICATED]'})..."
            )

            # 1. Primary: Resilient continuous REST streaming reader
            try:
                rest_reader = HFRestStreamReader(dataset_name, config=resolved_config, split=split, token=token)
                test_iter = iter(rest_reader)
                first_sample = next(test_iter)
                ds = rest_reader
            except Exception:
                # Try auto-discovering split configuration if default config wasn't recognized
                try:
                    disc_url = f"https://datasets-server.huggingface.co/splits?dataset={urllib.parse.quote(dataset_name, safe='')}"
                    disc_headers = {"User-Agent": "PolysomStudio/1.0"}
                    if token:
                        disc_headers["Authorization"] = f"Bearer {token}"
                    disc_req = urllib.request.Request(disc_url, headers=disc_headers)
                    with urllib.request.urlopen(disc_req, timeout=10) as resp:
                        splits_data = json.loads(resp.read().decode("utf-8"))
                        matching = [s["config"] for s in splits_data.get("splits", []) if s.get("split") == split]
                        if matching and not config:
                            resolved_config = matching[0]
                            config = resolved_config
                            rest_reader = HFRestStreamReader(
                                dataset_name, config=resolved_config, split=split, token=token
                            )
                            test_iter = iter(rest_reader)
                            first_sample = next(test_iter)
                            ds = rest_reader
                except Exception:
                    pass

            # 2. Secondary: Fall back to native datasets library if REST server unavailable
            if ds is None or first_sample is None:
                try:
                    import datasets

                    load_kwargs = {"split": split, "streaming": True}
                    if resolved_config and resolved_config != "default":
                        load_kwargs["name"] = resolved_config
                    if token:
                        load_kwargs["token"] = token
                    native_ds = datasets.load_dataset(dataset_name, **load_kwargs)
                    test_iter = iter(native_ds)
                    first_sample = next(test_iter)
                    ds = native_ds
                except Exception as nat_err:
                    raise RuntimeError(f"Could not connect to Hugging Face stream '{dataset_name}': {nat_err}")

            keys = list(first_sample.keys()) if isinstance(first_sample, dict) else []
            col = text_column
            if not col:
                candidates = [
                    "text",
                    "content",
                    "story",
                    "prompt",
                    "sentence",
                    "article",
                    "document",
                    "input",
                    "instruction",
                    "body",
                    "code",
                ]
                for c in candidates:
                    if c in first_sample and isinstance(first_sample[c], str) and first_sample[c].strip():
                        col = c
                        break
                if not col:
                    for k, v in first_sample.items():
                        if isinstance(v, str) and len(v.strip()) > 5:
                            col = k
                            break
            if not col and keys:
                col = keys[0]

            raw_preview = (
                str(first_sample.get(col, ""))[:250] if isinstance(first_sample, dict) else str(first_sample)[:250]
            )
            preview = (
                raw_preview.replace("\ufffd", "")
                .replace("Ġ", " ")
                .replace("Ċ", "\n")
                .replace("\n", " ")
                .replace("  ", " ")
                .strip()
            )

            self.current_batch_preview = ""
            self.hf_dataset_name = dataset_name
            self.hf_config = config
            self.hf_split = split
            self.hf_text_column = col or "text"
            self.hf_stream_dataset = ds
            self.hf_stream_iter = test_iter if test_iter is not None else iter(ds)
            self.hf_stream_buffer.clear()
            self._token_accumulator.clear()
            self.is_streaming_hf = True
            self.dataset_name = dataset_name
            self.dataset_type = "hf_streaming"
            self.dataset_path = dataset_name
            self.hf_stream_stats = {
                "source": "huggingface",
                "total_samples_ingested": 1,
                "columns_detected": keys,
                "sample_preview": preview,
                "last_error": None,
            }

            self._refill_stream_buffer(target_chunks=40)
            self._start_prefetch_worker()
            log_msg = f"[HF STREAM] Successfully connected to '{dataset_name}' (split: {split}, col: '{self.hf_text_column}'). Pre-buffered {len(self.hf_stream_buffer)} sequences with background prefetcher."
            self.logs.insert(0, log_msg)
            print(f"[Triune Engine] {log_msg}")

            return {
                "status": "success",
                "is_streaming": True,
                "dataset_name": dataset_name,
                "config": config,
                "split": split,
                "text_column": self.hf_text_column,
                "columns": keys,
                "sample_preview": preview,
                "buffered_chunks": len(self.hf_stream_buffer),
                "message": log_msg,
            }

        def connect_url_stream(self, url: str, text_column: Optional[str] = None) -> Dict[str, Any]:
            """Connect directly to an external dataset file via HTTP/HTTPS URL streaming."""
            from lucid_machines.agents.tools import validate_http_url

            url = validate_http_url(url, allow_local_services=False)
            self.load_tokenizer()
            import datasets

            print(f"[Triune Engine] Connecting to external URL stream: '{url}'...")
            ext = url.split("?")[0].split(".")[-1].lower()
            if ext in ("jsonl", "json"):
                ds = datasets.load_dataset("json", data_files=url, split="train", streaming=True)
            elif ext == "parquet":
                ds = datasets.load_dataset("parquet", data_files=url, split="train", streaming=True)
            elif ext in ("csv", "tsv"):
                ds = datasets.load_dataset("csv", data_files=url, split="train", streaming=True)
            else:
                ds = datasets.load_dataset("text", data_files=url, split="train", streaming=True)

            test_iter = iter(ds)
            first_sample = next(test_iter)
            keys = list(first_sample.keys()) if isinstance(first_sample, dict) else []
            col = text_column or ("text" if "text" in keys else (keys[0] if keys else "text"))
            raw_preview = (
                str(first_sample.get(col, ""))[:250] if isinstance(first_sample, dict) else str(first_sample)[:250]
            )
            preview = raw_preview.replace("\n", " ").strip()

            self.hf_dataset_name = url
            self.hf_config = None
            self.hf_split = "train"
            self.hf_text_column = col
            self.hf_stream_dataset = ds
            self.hf_stream_iter = iter(ds)
            self.hf_stream_buffer.clear()
            self._token_accumulator.clear()
            self.is_streaming_hf = True
            self.dataset_name = url.split("/")[-1] or "Remote URL Stream"
            self.dataset_type = "url_streaming"
            self.dataset_path = url
            self.hf_stream_stats = {
                "source": "url",
                "total_samples_ingested": 1,
                "columns_detected": keys,
                "sample_preview": preview,
                "last_error": None,
            }

            self._refill_stream_buffer(target_chunks=40)
            self._start_prefetch_worker()
            log_msg = f"[URL STREAM] Connected to external dataset '{url}'. Pre-buffered {len(self.hf_stream_buffer)} sequences with background prefetcher."
            self.logs.insert(0, log_msg)
            print(f"[Triune Engine] {log_msg}")

            return {
                "status": "success",
                "is_streaming": True,
                "dataset_name": url,
                "text_column": col,
                "columns": keys,
                "sample_preview": preview,
                "buffered_chunks": len(self.hf_stream_buffer),
                "message": log_msg,
            }

        def _start_prefetch_worker(self):
            """Start asynchronous background stream prefetching thread if not running."""
            if os.environ.get("LUCID_MACHINES_TESTING") == "1" or os.environ.get("TRIUNE_TESTING") == "1":
                return
            if self._prefetch_thread is not None and self._prefetch_thread.is_alive():
                return
            self._prefetch_running = True
            self._prefetch_thread = threading.Thread(
                target=self._prefetch_loop, daemon=True, name="TriuneStreamPrefetcher"
            )
            self._prefetch_thread.start()

        def stop_prefetch_worker(self):
            """Gracefully signal and stop the background stream prefetching worker thread."""
            self._prefetch_running = False
            self.is_streaming_hf = False
            if self._prefetch_thread is not None and self._prefetch_thread.is_alive():
                try:
                    self._prefetch_thread.join(timeout=2.0)
                except Exception:
                    pass
            self._prefetch_thread = None
            self.hf_stream_iter = None
            self.hf_stream_dataset = None

        def _prefetch_loop(self):
            """Background worker thread continuously streaming and tokenizing ahead of GPU execution."""
            while self._prefetch_running:
                try:
                    if self.is_streaming_hf and self.hf_stream_iter is not None and self.tokenizer is not None:
                        if len(self.hf_stream_buffer) < 300:
                            self._refill_stream_buffer(target_chunks=300)
                        else:
                            time.sleep(0.02)
                    else:
                        time.sleep(0.05)
                except Exception:
                    time.sleep(0.1)

        def _is_word_boundary(self, token_id: int) -> bool:
            """Determine if a token represents the start of a whole word, whitespace, or punctuation."""
            if not self.tokenizer:
                return True
            try:
                t = self.tokenizer.id_to_token(token_id)
                if not t:
                    return True
                # Special tokens like [PAD], [CLS], [SEP], [UNK], or Chat tokens
                if (t.startswith("[") and t.endswith("]")) or (t.startswith("<|") and t.endswith("|>")):
                    return True
                # Byte-level BPE space prefix \u0120 or newline \u010a or whitespace
                if t.startswith("Ġ") or t.startswith("Ċ") or t.startswith("\n") or t.startswith(" "):
                    return True
                # Punctuation or symbols
                if not t[0].isalnum():
                    return True
                return False
            except Exception:
                return True

        def init_wandb(self, project: Optional[str] = None, run_name: Optional[str] = None):
            """Initialize or resume a live Weights & Biases experiment run."""
            if self.wandb_run is not None:
                return self.wandb_run
            api_key = self.wandb_key or os.environ.get("WANDB_API_KEY")
            if not api_key:
                return None
            try:
                import wandb

                login = getattr(wandb, "login", None)
                if not callable(login):
                    origin = getattr(wandb, "__file__", None) or "namespace package"
                    raise RuntimeError(
                        "The W&B SDK is unavailable in this Python environment "
                        f"(import resolved to {origin}). Run Studio setup/repair and restart the backend."
                    )
                login(key=api_key, relogin=False)
                proj = project or self.wandb_project or "triune-transformer"
                rname = run_name or f"triune-{getattr(self, 'active_model_id', 'studio')}-step{self.step}"
                self.wandb_run = wandb.init(
                    project=proj,
                    name=rname,
                    config={
                        "model": getattr(self, "active_model_id", "triune"),
                        "batch_size": self.batch_size,
                        "seq_len": self.seq_len,
                        "grad_accum_steps": self.grad_accum_steps,
                        "depth_mode": self.depth_mode,
                        "lr": self.current_lr,
                        "device": self.device_name,
                    },
                    resume="allow",
                )
                self.wandb_url = getattr(self.wandb_run, "url", None)
                self.logs.insert(0, f"[WANDB] Experiment connected to dashboard: {self.wandb_url or proj}")
                return self.wandb_run
            except Exception as exc:
                self.logs.insert(0, f"[WANDB] Notice: Could not init run ({exc})")
                return None

        def _refill_stream_buffer(self, target_chunks: int = 50) -> None:
            """Fill the streaming token buffer from active stream iterator."""
            if not self.hf_stream_iter or not self.tokenizer:
                return

            if not hasattr(self, "_stream_refill_lock"):
                import threading

                self._stream_refill_lock = threading.Lock()

            with self._stream_refill_lock:
                chunk_size = self.seq_len + 1

                # Step 1: Drain any accumulated tokens in _token_accumulator first to prevent RAM bloat
                while len(self._token_accumulator) >= chunk_size and len(self.hf_stream_buffer) < target_chunks:
                    split_idx = chunk_size
                    if split_idx < len(self._token_accumulator) and not self._is_word_boundary(
                        self._token_accumulator[split_idx]
                    ):
                        bt = split_idx
                        while (
                            bt > split_idx - 16 and bt > 0 and not self._is_word_boundary(self._token_accumulator[bt])
                        ):
                            bt -= 1
                        if bt > 0:
                            split_idx = bt

                    chunk = self._token_accumulator[:split_idx]
                    del self._token_accumulator[:split_idx]

                    if len(chunk) < chunk_size:
                        chunk.extend([self.pad_token_id] * (chunk_size - len(chunk)))

                    self.hf_stream_buffer.append(chunk)

                if len(self.hf_stream_buffer) >= target_chunks:
                    return

                # Cap accumulator size to prevent unbounded RAM growth
                if len(self._token_accumulator) > 20000:
                    del self._token_accumulator[20000:]

                sep_id = self.tokenizer.token_to_id("[SEP]") or self.tokenizer.token_to_id("[EOS]") or 2
                attempts = 0

            while len(self.hf_stream_buffer) < target_chunks and attempts < 1000:
                attempts += 1
                try:
                    sample = next(self.hf_stream_iter)
                    self.hf_stream_stats["total_samples_ingested"] += 1
                    if isinstance(sample, dict):
                        if (
                            "question" in sample
                            and "answer" in sample
                            and sample.get("question")
                            and sample.get("answer")
                        ):
                            text = (
                                f"User: {str(sample['question']).strip()}\nAssistant: {str(sample['answer']).strip()}"
                            )
                        elif "instruction" in sample and (sample.get("output") or sample.get("response")):
                            ans = sample.get("output") or sample.get("response")
                            text = f"User: {str(sample['instruction']).strip()}\nAssistant: {str(ans).strip()}"
                        elif "prompt" in sample and (sample.get("completion") or sample.get("response")):
                            ans = sample.get("completion") or sample.get("response")
                            p_str = str(sample["prompt"]).strip()
                            if p_str.startswith("User:"):
                                text = f"{p_str} {str(ans).strip()}"
                            else:
                                text = f"User: {p_str}\nAssistant: {str(ans).strip()}"
                        else:
                            text = sample.get(self.hf_text_column, "")
                            if not text and "text" in sample:
                                text = sample.get("text", "")
                            elif not text and "content" in sample:
                                text = sample.get("content", "")
                            elif not text and "story" in sample:
                                text = sample.get("story", "")
                            elif not text and "question" in sample:
                                text = sample.get("question", "")
                            elif not text and "prompt" in sample:
                                text = sample.get("prompt", "")
                    else:
                        text = str(sample)

                    if not text or not str(text).strip():
                        continue

                    # Update preview directly from raw text sample
                    raw_text_clean = str(text).replace("\n", " ").strip()
                    raw_text_clean = raw_text_clean.replace("\ufffd", "").replace("Ġ", " ").replace("Ċ", "\n").strip()
                    if raw_text_clean and len(self.hf_stream_stats.get("sample_preview", "")) < 5:
                        self.hf_stream_stats["sample_preview"] = raw_text_clean[:250]
                        if not self.current_batch_preview:
                            self.current_batch_preview = raw_text_clean[:120]

                    encoded_ids = self.tokenizer.encode(str(text)).ids
                    if not encoded_ids:
                        continue

                    self._token_accumulator.extend(encoded_ids)
                    self._token_accumulator.append(sep_id)

                    while len(self._token_accumulator) >= chunk_size:
                        split_idx = chunk_size
                        # Word-boundary alignment: ensure next chunk never starts with a severed subword
                        if split_idx < len(self._token_accumulator) and not self._is_word_boundary(
                            self._token_accumulator[split_idx]
                        ):
                            bt = split_idx
                            while (
                                bt > split_idx - 16
                                and bt > 0
                                and not self._is_word_boundary(self._token_accumulator[bt])
                            ):
                                bt -= 1
                            if bt > 0:
                                split_idx = bt

                        chunk = self._token_accumulator[:split_idx]
                        del self._token_accumulator[:split_idx]

                        # Pad chunk to chunk_size if backtracked; CrossEntropyLoss ignores pad_token_id (0)
                        if len(chunk) < chunk_size:
                            chunk.extend([self.pad_token_id] * (chunk_size - len(chunk)))

                        self.hf_stream_buffer.append(chunk)
                        if len(self.hf_stream_buffer) >= target_chunks:
                            break
                except StopIteration:
                    if self.hf_stream_dataset is not None:
                        try:
                            self.hf_stream_iter = iter(self.hf_stream_dataset)
                            continue
                        except Exception:
                            break
                    else:
                        break
                except Exception as err:
                    # The reader already retried internally; record the error, re-arm the
                    # iterator (it resumes from its saved offset) and end this refill pass.
                    self.hf_stream_stats["last_error"] = str(err)
                    if self.hf_stream_dataset is not None:
                        try:
                            self.hf_stream_iter = iter(self.hf_stream_dataset)
                        except Exception:
                            pass
                    break

        def load_training_data(self, dataset_path: Optional[str] = None):
            self.load_tokenizer()
            if dataset_path:
                self.dataset_path = dataset_path

            # Direct HTTP/HTTPS URL streaming
            if self.dataset_path.startswith("http://") or self.dataset_path.startswith("https://"):
                try:
                    self.connect_url_stream(self.dataset_path)
                    return
                except Exception as err:
                    print(f"[Triune Engine] Notice: Could not stream URL '{self.dataset_path}': {err}")

            canonical_hf_aliases = {
                "fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
                "HuggingFaceFW/fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
                "streaming": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
                "tinystories": ("roneneldan/TinyStories", None, "text"),
                "roneneldan/TinyStories": ("roneneldan/TinyStories", None, "text"),
                "wikitext": ("Salesforce/wikitext", "wikitext-103-raw-v1", "text"),
                "wikitext-103": ("Salesforce/wikitext", "wikitext-103-raw-v1", "text"),
                "wikitext-103-raw-v1": ("Salesforce/wikitext", "wikitext-103-raw-v1", "text"),
                "Salesforce/wikitext": ("Salesforce/wikitext", "wikitext-103-raw-v1", "text"),
                "openwebtext": ("Skylion007/openwebtext", None, "text"),
                "Skylion007/openwebtext": ("Skylion007/openwebtext", None, "text"),
                "gsm8k": ("openai/gsm8k", "main", "question"),
                "openai/gsm8k": ("openai/gsm8k", "main", "question"),
                "c4": ("allenai/c4", "en", "text"),
                "allenai/c4": ("allenai/c4", "en", "text"),
                "falcon-refinedweb": ("tiiuae/falcon-refinedweb", None, "content"),
                "tiiuae/falcon-refinedweb": ("tiiuae/falcon-refinedweb", None, "content"),
            }

            if self.dataset_path in canonical_hf_aliases:
                hf_name, hf_cfg, hf_col = canonical_hf_aliases[self.dataset_path]
                try:
                    self.connect_hf_stream(hf_name, config=hf_cfg, text_column=hf_col)
                    return
                except Exception as err:
                    print(
                        f"[Triune Engine] Notice: Could not stream '{hf_name}' directly ({err}). Checking local cached samples."
                    )

            is_hf = "/" in self.dataset_path and not Path(self.dataset_path).is_file()
            if is_hf:
                try:
                    self.connect_hf_stream(self.dataset_path)
                    return
                except Exception as err:
                    print(
                        f"[Triune Engine] Notice: Could not stream '{self.dataset_path}' directly ({err}). Checking local cached samples."
                    )

            raw_ds_path = str(self.dataset_path or "").strip()
            if ".." in Path(raw_ds_path).parts or ".." in raw_ds_path or raw_ds_path.startswith(("\\\\", "//")):
                raise PermissionError(f"Security restriction: path traversal in dataset_path '{raw_ds_path}'")
            p = Path(raw_ds_path)
            if p.exists():
                proj_root = Path(__file__).resolve().parent.parent.parent
                allowed_ds_roots = (
                    (proj_root / "data").resolve(strict=False),
                    (proj_root / "datasets").resolve(strict=False),
                    (Path.cwd() / "data").resolve(strict=False),
                    (Path.cwd() / "datasets").resolve(strict=False),
                )
                p_res = p.resolve(strict=False)
                if not any(p_res == r or p_res.is_relative_to(r) for r in allowed_ds_roots):
                    raise PermissionError(
                        f"Security restriction: local dataset path '{raw_ds_path}' is outside allowed data/ directories."
                    )
            if not p.is_file():
                raise RuntimeError("Dataset unavailable. Select a local file or explicitly connect a stream.")

            texts = []
            if p.is_file():
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                item = json.loads(line)
                                t = (
                                    item.get("text")
                                    or item.get("content")
                                    or item.get("story")
                                    or (item.get("prompt", "") + " " + item.get("completion", ""))
                                )
                                if t:
                                    texts.append(sanitize_text(t))
                            except Exception:
                                texts.append(sanitize_text(line))
                except Exception as err:
                    print(f"[Triune Engine] Error reading dataset {p}: {err}")

            all_token_ids = []
            if self.tokenizer:
                for t in texts:
                    try:
                        all_token_ids.extend(self.tokenizer.encode(t).ids)
                    except Exception:
                        pass

            chunk_size = self.seq_len + 1
            chunks = []
            for i in range(0, len(all_token_ids) - chunk_size + 1, chunk_size):
                chunks.append(all_token_ids[i : i + chunk_size])

            if not chunks:
                raise RuntimeError(
                    f"Dataset '{p.name}' produced {len(all_token_ids)} token IDs; "
                    f"at least {chunk_size} are required for seq_len={self.seq_len}. "
                    "Check the dataset text and configured tokenizer."
                )

            self.stop_prefetch_worker()
            self.hf_stream_buffer.clear()
            self._token_accumulator.clear()
            self.current_batch_preview = ""
            self.dataset_name = p.name
            self.dataset_type = "local"
            self.data_chunks = chunks
            self.data_idx = 0
            self.is_streaming_hf = False
            log_msg = f"[DATASET] Active dataset source: '{self.dataset_name}' ({self.dataset_type}) | {len(chunks)} sequences ({len(all_token_ids):,} tokens)."
            self.logs.insert(0, log_msg)
            print(f"[Triune Engine] {log_msg}")

        def generate_text(
            self,
            prompt: str,
            max_new_tokens: int = 64,
            temperature: float = 0.7,
            force_depth: Optional[int] = None,
            cancel_event: Optional[threading.Event] = None,
            prompt_is_formatted: bool = False,
            on_text=None,
            speculative: bool = False,
            k_draft: int = 3,
            cache: Optional[Any] = None,
            top_p: float = 0.95,
            top_k: int = 50,
            repetition_penalty: float = 1.2,
            logprobs: bool = False,
            top_logprobs: int = 5,
        ) -> Dict[str, Any]:
            if not HAS_TORCH or TriuneTransformer is None:
                return {
                    "text": "[Host UI Mode] PyTorch is not available in current process. Run in WSL2 for full GPU acceleration.",
                    "throughput": 0,
                    "exit_tier": "CPU",
                    "device": self.device_name,
                    "depth": 0,
                    "latency_ms": 0,
                    "tokens_count": 0,
                    "vram_gb": 0.0,
                    "route": "HOST",
                }
            self.lazy_init_model()
            if not self.weights_loaded and not getattr(self, "explicit_architecture_active", False):
                # Auto-check if a compatible checkpoint exists in checkpoints/
                from lucid_machines.cli import iter_checkpoint_files

                for c_path in iter_checkpoint_files(("checkpoints", "checkpoints_full")):
                    try:
                        self.load_model_checkpoint(c_path, restore_optimizer=False)
                        break
                    except Exception:
                        continue
            self.model.eval()

            self.load_tokenizer()
            if self.tokenizer is None:
                raise RuntimeError("Text generation requires the configured Triune tokenizer.")
            eos_id = self.tokenizer.token_to_id("[SEP]")
            if eos_id is None:
                eos_id = self.tokenizer.token_to_id("[EOS]")
            if eos_id is None:
                raise RuntimeError("Tokenizer must define [SEP] or [EOS] for generation.")
            from lucid_machines.inference import generate_response

            pad_id = self.tokenizer.token_to_id("[PAD]")
            if pad_id is None:
                pad_id = self.pad_token_id

            is_triune_model = bool(hasattr(self.model, "init_cache") or getattr(self.model, "_is_triune", False))
            is_junkie_v2 = bool(getattr(self.model, "_is_junkie_v2", False))
            neuron_snapshot: Dict[str, Any] = {}
            scope = None
            if is_triune_model:
                from lucid_machines.runtime.neuron_scope import NeuronScope

                if getattr(self, "neuron_scope", None) is None:
                    self.neuron_scope = NeuronScope(self.model)
                scope = self.neuron_scope
                scope.attach(self.model)

            gen_dev = next((p.device for p in self.model.parameters()), None)
            if gen_dev is None:
                gen_dev = next((b.device for b in self.model.buffers()), None)
            if gen_dev is None:
                gen_dev = self.device
            autocast_ctx = (
                self.model_autocast()
                if (gen_dev.type == "cuda" and (is_triune_model or is_junkie_v2))
                else contextlib.nullcontext()
            )

            if speculative and is_triune_model:
                from lucid_machines.model.speculative import SelfSpeculativeGenerator

                t_spec_start = time.perf_counter()
                spec_gen = SelfSpeculativeGenerator(
                    self.model,
                    self.tokenizer,
                    k_draft=max(1, int(k_draft)),
                    temperature=temperature,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
                accumulated_tokens: List[str] = []

                def _spec_on_tok(t_id: int, t_str: str) -> None:
                    accumulated_tokens.append(t_str)
                    if on_text:
                        on_text("".join(accumulated_tokens))

                try:
                    with autocast_ctx:
                        spec_out = spec_gen.generate(
                            prompt,
                            max_new_tokens=max_new_tokens,
                            on_token=_spec_on_tok if on_text else None,
                        )
                except BaseException:
                    if scope is not None:
                        scope.detach(clear=False)
                    raise
                if scope is not None:
                    neuron_snapshot = scope.get_snapshot()
                    scope.detach(clear=False)
                spec_dt_ms = round((time.perf_counter() - t_spec_start) * 1000, 1)
                spec_text = sanitize_text(str(spec_out["text"]))
                if not self.weights_loaded:
                    banner = "[Notice: Model is running with initialized weights without trained checkpoint. Train this model or load weights in Checkpoints & Weights.]\n\n"
                    spec_text = f"{banner}{spec_text}"
                vram_stats = VRAMProfiler.get_vram_stats(gen_dev)
                return {
                    "text": spec_text,
                    "route": f"SPECULATIVE (K={k_draft}, acc={spec_out['acceptance_rate']:.1%})",
                    "tokens_count": spec_out["tokens_count"],
                    "tokens_per_sec": int(spec_out["tokens_per_second"]),
                    "latency_ms": spec_dt_ms,
                    "ttft_ms": None,
                    "decode_tokens_per_sec": spec_out["tokens_per_second"],
                    "vram_gb": vram_stats.get("allocated_gb", 0.0),
                    "checkpoint": self.active_checkpoint,
                    "weights_loaded": self.weights_loaded,
                    "cancelled": False,
                    "speculative_telemetry": spec_out.get("telemetry", {}),
                    "acceptance_rate": spec_out.get("acceptance_rate", 0.0),
                    "neuron_scope": neuron_snapshot,
                }

            try:
                with autocast_ctx:
                    result = generate_response(
                        self.model,
                        self.tokenizer,
                        prompt,
                        device=gen_dev,
                        pad_token_id=pad_id,
                        eos_token_id=eos_id,
                        force_depth=force_depth,
                        temperature=temperature,
                        top_k=max(1, int(top_k)),
                        repetition_penalty=max(0.1, float(repetition_penalty)),
                        max_new_tokens=max_new_tokens,
                        prompt_is_formatted=prompt_is_formatted,
                        cancel_event=cancel_event,
                        on_text=on_text,
                        return_info=True,
                        cache=cache,
                        draft_model=self.draft_model,
                    )
            except BaseException:
                if scope is not None:
                    scope.detach(clear=False)
                raise
            raw_gen_text = str(result["text"])
            generated_text = sanitize_text(raw_gen_text)
            token_logprobs_payload = None
            if logprobs and raw_gen_text.strip():
                from lucid_machines.api.telemetry_helpers import compute_token_logprobs_and_entropy

                token_logprobs_payload = compute_token_logprobs_and_entropy(
                    self.model,
                    self.tokenizer,
                    raw_gen_text,
                    gen_dev,
                    top_k=max(1, min(int(top_logprobs), 20)),
                )
            if not self.weights_loaded:
                banner = "[Notice: Model is running with initialized weights without trained checkpoint. Train this model or load weights in Checkpoints & Weights.]\n\n"
                generated_text = f"{banner}{generated_text}"
            vram_stats = VRAMProfiler.get_vram_stats(self.device)
            route_str = str(result.get("route", "Cortex")).upper()
            tier_idx = 0 if "REFLEX" in route_str else (1 if "LIMBIC" in route_str else 2)
            if scope is not None:
                scope.record_routing(tier_idx)
                neuron_snapshot = scope.get_snapshot()
                scope.detach(clear=False)
            self.last_inference_telemetry = {
                "route": result["route"],
                "tokens_count": result["tokens_count"],
                "tokens_per_sec": int(result["tokens_per_sec"]),
                "latency_ms": result["latency_ms"],
                "ttft_ms": result.get("ttft_ms"),
                "decode_tokens_per_sec": result.get("decode_tokens_per_sec"),
                "vram_gb": vram_stats.get("allocated_gb", 0.0),
                "weights_loaded": self.weights_loaded,
                "active_model": self.active_model_id,
                "draft_model": self.draft_model_name,
                "speculative_proposed": int(result.get("speculative_proposed", 0) or 0),
                "speculative_accepted": int(result.get("speculative_accepted", 0) or 0),
            }
            return {
                "text": generated_text,
                "route": result["route"],
                "tokens_count": result["tokens_count"],
                "tokens_per_sec": int(result["tokens_per_sec"]),
                "latency_ms": result["latency_ms"],
                "ttft_ms": result.get("ttft_ms"),
                "decode_tokens_per_sec": result.get("decode_tokens_per_sec"),
                "vram_gb": vram_stats.get("allocated_gb", 0.0),
                "checkpoint": self.active_checkpoint,
                "weights_loaded": self.weights_loaded,
                "cancelled": result["cancelled"],
                "cache": result.get("cache"),
                "neuron_scope": neuron_snapshot,
                "token_logprobs": token_logprobs_payload,
                "draft_model": self.draft_model_name,
                "speculative_proposed": int(result.get("speculative_proposed", 0) or 0),
                "speculative_accepted": int(result.get("speculative_accepted", 0) or 0),
            }

        def warmup_inference_kernels(self) -> None:
            """Compile/cache the normal CUDA prefill and recurrent decode kernels once per backend start."""
            if not HAS_TORCH or self.device.type != "cuda" or not self.weights_loaded:
                self.inference_warmup_status = "skipped"
                return
            self.inference_warmup_status = "warming"
            try:
                with self.worker_lock:
                    self.generate_text("Hi", max_new_tokens=2, temperature=0.0)
                self.inference_warmup_status = "ready"
                self.logs.insert(0, "[Inference] CUDA kernels warmed; first-token startup is ready.")
            except Exception as exc:
                self.inference_warmup_error = str(exc)
                self.inference_warmup_status = "failed"
                self.logs.insert(0, f"[Inference] CUDA warmup failed; first request may compile kernels ({exc}).")

        def schedule_cuda_inference_warmup(self) -> None:
            """Queue one background warmup, also usable after a checkpoint is loaded later."""
            if (
                os.environ.get("LUCID_MACHINES_TESTING", "").strip().lower() in {"1", "true", "yes"}
                or os.environ.get("TRIUNE_TESTING", "").strip().lower() in {"1", "true", "yes"}
                or os.environ.get("LUCID_MACHINES_DISABLE_CUDA_PREWARM", "").strip().lower() in {"1", "true", "yes"}
                or os.environ.get("TRIUNE_DISABLE_CUDA_PREWARM", "").strip().lower() in {"1", "true", "yes"}
            ):
                self.inference_warmup_status = "disabled"
                return
            if getattr(self.device, "type", None) != "cuda" or not self.weights_loaded:
                self.inference_warmup_status = "skipped"
                return
            eng = getattr(self.model, "_streaming_engine", None)
            if eng is not None and "Disk" in type(eng).__name__:
                self.inference_warmup_status = "ready"
                return
            with self._inference_warmup_lock:
                if self.inference_warmup_status in {"queued", "warming", "ready", "disabled"}:
                    return
                self.inference_warmup_status = "queued"
                threading.Thread(
                    target=self.warmup_inference_kernels,
                    name="triune-cuda-inference-warmup",
                    daemon=True,
                ).start()

        @property
        def config(self) -> Dict[str, Any]:
            target_dist = [0.50, 0.30, 0.20]
            if (
                self.model is not None
                and hasattr(self.model, "router")
                and hasattr(self.model.router, "target_depth_dist")
            ):
                td = self.model.router.target_depth_dist
                target_dist = td.tolist() if hasattr(td, "tolist") else list(td)
            return {
                "target_depth_dist": target_dist,
                "usage_ema_decay": 0.99,
                "bias_strength": 0.5,
                "balance_coef": float(getattr(self, "balance_loss_weight", 0.3)),
                "exploration": str(getattr(self, "exploration_mode", "cosine")),
                "exploration_steps": int(getattr(self, "exploration_steps", 500)),
                "grad_clip": float(getattr(self, "grad_clip", 1.0)),
                "grad_accum_steps": int(self.grad_accum_steps),
                "total_steps": int(getattr(self, "total_steps", 50000)),
                "depth_mode": str(getattr(self, "depth_mode", "dynamic")),
                "log_every": 10,
                "eval_every": 250,
                "save_every": 500,
                "lr": float(self.lr_peak),
                "min_lr": float(self.min_lr),
                "warmup_steps": int(self.warmup_steps),
                "cycle_start_step": int(getattr(self, "lr_cycle_start_step", 0)),
                "cycle_steps": int(getattr(self, "lr_cycle_steps", 50000)),
            }

        @property
        def vocab_size(self) -> int:
            return int(getattr(self.model, "vocab_size", 32000))

        @property
        def grad_accum(self) -> int:
            return int(self.grad_accum_steps)

        def lr_schedule(self, config: dict, step: int) -> float:
            from lucid_machines.trainer.scheduler import lr_schedule as _canonical_lr_schedule

            return _canonical_lr_schedule(config, step)

        def set_optimizer_lr(self, optimizer, lr: float, expert_lr: Optional[float] = None) -> None:
            from lucid_machines.trainer.scheduler import set_optimizer_lr as _canonical_set_lr

            if expert_lr is None and hasattr(self, "centroid_lr") and self.centroid_lr is not None:
                expert_lr = self.centroid_lr
            _canonical_set_lr(optimizer, lr, expert_lr=expert_lr)

        def model_autocast(self):
            from lucid_machines.recipes import bf16_autocast, build_fp8_precision_context, build_precision_context

            use_fp8 = bool(getattr(self.model, "use_fp8", False) or getattr(self, "precision", "bf16") == "fp8")
            use_fp4 = bool(getattr(self.model, "use_fp4", False) or getattr(self, "precision", "bf16") == "fp4")
            if use_fp8:
                return build_fp8_precision_context(device=self.device)()
            if use_fp4:
                return build_precision_context(use_fp4=True, device=self.device)()
            return bf16_autocast(self.device.type if hasattr(self.device, "type") else "cpu")

        def next_batch(self):
            micro_chunks = []
            if self.is_streaming_hf:
                needed = self.batch_size
                if len(self.hf_stream_buffer) < needed:
                    self._refill_stream_buffer(target_chunks=max(40, needed * self.grad_accum_steps * 2))

                if len(self.hf_stream_buffer) >= needed:
                    for _ in range(needed):
                        micro_chunks.append(self.hf_stream_buffer.popleft())
                elif len(self.hf_stream_buffer) > 0:
                    avail = list(self.hf_stream_buffer)
                    for i in range(needed):
                        micro_chunks.append(avail[i % len(avail)])
                    self._refill_stream_buffer(target_chunks=max(60, needed * self.grad_accum_steps * 2))
                elif self.data_chunks:
                    for _ in range(needed):
                        chunk = self.data_chunks[self.data_idx % len(self.data_chunks)]
                        micro_chunks.append(chunk)
                        self.data_idx += 1
                else:
                    err_detail = self.hf_stream_stats.get("last_error") or "network timeout"
                    raise RuntimeError(
                        f"Streaming buffer starvation on dataset '{self.hf_dataset_name}'. "
                        f"Only {len(self.hf_stream_buffer)}/{needed} sequences buffered. Last error: {err_detail}."
                    )
            else:
                if not self.data_chunks:
                    self.load_training_data()
                for _ in range(self.batch_size):
                    chunk = self.data_chunks[self.data_idx % len(self.data_chunks)]
                    micro_chunks.append(chunk)
                    self.data_idx += 1

            batch = torch.tensor(micro_chunks, dtype=torch.long, device=self.device).clamp(0, self.vocab_size - 1)
            x = batch[:, :-1]
            targets = batch[:, 1:].contiguous()

            if self.tokenizer and (self.step % 5 == 0 or not self.current_batch_preview):
                try:
                    self.current_batch_preview = sanitize_text(
                        self.tokenizer.decode(x[0].tolist(), skip_special_tokens=True).strip()
                    )
                except Exception:
                    self.current_batch_preview = f"Stream token chunk #{self.step}"

            return x, targets

        def _build_checkpoint_payload(self, loss_val: float, to_cpu: bool = True) -> Dict[str, Any]:
            """Build unified checkpoint dictionary shared by auto-save and manual save."""

            def _to_cpu(item):
                if torch.is_tensor(item):
                    return item.detach().to("cpu")
                elif isinstance(item, dict):
                    return {k: _to_cpu(v) for k, v in item.items()}
                elif isinstance(item, list):
                    return [_to_cpu(v) for v in item]
                return item

            depth_ema = None
            if getattr(self, "training_engine", None) is not None and hasattr(self.training_engine, "depth_usage_ema"):
                try:
                    depth_ema = self.training_engine.depth_usage_ema.detach().cpu()
                except Exception:
                    depth_ema = None
            cfg_dict = {
                **(
                    self.model.model_spec.to_dict()
                    if getattr(self.model, "model_spec", None) is not None and hasattr(self.model.model_spec, "to_dict")
                    else dict(self.architecture_spec or {})
                ),
                "vocab_size": int(getattr(self.model, "vocab_size", 32000)),
                "hidden_dim": int(getattr(self.model, "hidden_dim", 256)),
                "num_layers": len(getattr(self.model, "layers", [])),
                "num_heads": int(getattr(self.model, "num_heads", 4)),
                "head_dim": int(getattr(self.model, "head_dim", 64)),
                "num_experts": int(getattr(self.model, "num_experts", 4)),
                "router_prefix_layers": int(getattr(self.model, "router_prefix_layers", 1)),
                "reflex_exit_layer": int(getattr(self.model, "reflex_exit_layer", 2)),
                "limbic_exit_layer": int(getattr(self.model, "limbic_exit_layer", 4)),
                "depth_mode": getattr(self, "depth_mode", "dynamic"),
                "precision": getattr(self, "precision", "bf16"),
                "use_fp4": bool(getattr(self.model, "use_fp4", False)),
                "use_fp8": bool(getattr(self.model, "use_fp8", False)),
                "batch_size": self.batch_size,
                "seq_len": self.seq_len,
                "grad_accum_steps": self.grad_accum_steps,
                "lr_peak": self.lr_peak,
                "current_lr": self.current_lr,
                "warmup_steps": self.warmup_steps,
                "lr_cycle_start_step": getattr(self, "lr_cycle_start_step", 0),
                "lr_cycle_steps": getattr(self, "lr_cycle_steps", 50000),
            }
            m_state = self.model.state_dict()
            opt_state = self.optimizer.state_dict() if self.optimizer else None
            if to_cpu:
                m_state = _to_cpu(m_state)
                opt_state = _to_cpu(opt_state)

            return {
                "step": self.step,
                "project": getattr(self, "active_project", "Triune-Base · Adaptive CentroidSteer"),
                "model_state": m_state,
                "optimizer_state": opt_state,
                "loss": loss_val,
                "total_tokens_trained": self.total_tokens_trained,
                "tokens_trained": self.total_tokens_trained,
                "batch_size": self.batch_size,
                "seq_len": self.seq_len,
                "grad_accum_steps": self.grad_accum_steps,
                "depth_usage_ema": depth_ema,
                "config": cfg_dict,
            }

        def step_once(self) -> Dict[str, Any]:
            if not HAS_TORCH or TriuneTransformer is None:
                raise RuntimeError("PyTorch is unavailable; this process can display Studio but cannot train.")

            if getattr(self.model, "_is_external_hf", False):
                raise RuntimeError(
                    "Active model is an external Hugging Face CausalLM. Use /v1/finetune/start for LoRA/QLoRA fine-tuning."
                )

            self.lazy_init_model()
            if self.optimizer is None:
                raise RuntimeError("This model has no training optimizer. Load a trainable checkpoint or architecture.")
            if not self.data_chunks and not self.is_streaming_hf:
                self.load_training_data()

            if self.training_engine is None:
                from lucid_machines.trainer.engine import TrainingEngine

                self.training_engine = TrainingEngine(self)

            t0 = time.perf_counter()
            self.training_engine.step = self.step
            step_stats = self.training_engine.step_once(advance_step=True)
            self.step = self.training_engine.step
            self.weights_loaded = True
            self.model_ejected = False
            # The in-memory model has diverged from the checkpoint it was restored from.
            self.active_checkpoint = None
            self.current_lr = float(step_stats["lr"])

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            dt = max(0.0001, t1 - t0)
            accum_tokens = int(step_stats["tokens_in_step"])
            tok_per_sec = int(accum_tokens / dt)

            self.total_tokens_trained += accum_tokens
            self.tokens_trained = self.total_tokens_trained
            if self.step % 10 == 0:
                self._save_persisted_session_state()
            if self.step % 50 == 0:
                import gc

                gc.collect()

            vram_stats = VRAMProfiler.get_vram_stats(self.device)
            ema = step_stats["depth_usage_ema"].tolist()
            reflex_pct = round(float(ema[0]) * 100.0, 1) if len(ema) > 0 else 34.0
            limbic_pct = round(float(ema[1]) * 100.0, 1) if len(ema) > 1 else 33.0
            cortex_pct = round(max(0.0, 100.0 - reflex_pct - limbic_pct), 1)

            payload = {
                "step": self.step,
                "loss": round(float(step_stats["loss"]), 4),
                "lm_loss": round(float(step_stats["lm_loss"]), 4),
                "router_loss": round(float(step_stats["router_loss"]), 4),
                "balance_loss": round(float(step_stats["balance_loss"]), 4),
                "z_loss": round(float(step_stats["z_loss"]), 4),
                "overflow": int(step_stats["overflow"]),
                "throughput": tok_per_sec,
                "vram_gb": vram_stats.get("allocated_gb", 0.0),
                "device": self.device_name,
                "exit_usage": {"reflex": reflex_pct, "limbic": limbic_pct, "cortex": cortex_pct},
                "tokens_trained": self.total_tokens_trained,
                "batch_preview": self.current_batch_preview,
                "dataset_name": self.hf_dataset_name if self.is_streaming_hf else self.dataset_name,
                "dataset_type": self.dataset_type,
                "active_checkpoint": self.active_checkpoint,
                "is_streaming": self.is_streaming_hf,
                "grad_accum_steps": self.grad_accum_steps,
                "depth_mode": self.depth_mode,
                "precision": getattr(self, "precision", "bf16"),
                "lr": round(self.current_lr, 7),
                "tokens_in_step": accum_tokens,
                "wandb_url": self.wandb_url,
                "wandb_active": bool(self.wandb_run),
                "active_model": getattr(self, "active_model_id", "triune-base"),
                "architecture": {
                    "num_layers": getattr(self, "architecture_spec", {}).get(
                        "num_layers", getattr(self, "gpu_layers", 8)
                    ),
                    "hidden_dim": getattr(self, "architecture_spec", {}).get("hidden_dim", 384),
                    "num_heads": getattr(self, "architecture_spec", {}).get("num_heads", 6),
                    "num_experts": getattr(self, "architecture_spec", {}).get("num_experts", 4),
                },
            }

            # Log to Weights & Biases if configured
            if self.wandb_run is None and (self.wandb_key or os.environ.get("WANDB_API_KEY")):
                self.init_wandb()

            if self.wandb_run is not None:
                try:
                    import wandb

                    wandb.log(
                        {
                            "train/loss": payload["loss"],
                            "train/lm_loss": payload["lm_loss"],
                            "train/router_loss": payload["router_loss"],
                            "train/balance_loss": payload["balance_loss"],
                            "train/z_loss": payload["z_loss"],
                            "train/lr": payload["lr"],
                            "train/throughput_tok_per_sec": payload["throughput"],
                            "train/total_tokens": payload["tokens_trained"],
                            "system/vram_gb": payload["vram_gb"],
                            "exit/reflex_pct": reflex_pct,
                            "exit/limbic_pct": limbic_pct,
                            "exit/cortex_pct": cortex_pct,
                        },
                        step=self.step,
                    )
                except Exception:
                    pass

            history_entry = {
                k: v
                for k, v in payload.items()
                if k not in ("batch_preview", "architecture", "wandb_url", "dataset_name", "dataset_type", "device")
            }
            self.history.append(history_entry)
            if len(self.history) > 100:
                self.history.pop(0)

            # Periodic auto-checkpoint every 500 steps
            if self.step % 500 == 0:
                try:
                    ckpt_dir = Path("checkpoints")
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    auto_name = f"triune_studio_step_{self.step}.pt"
                    auto_path = ckpt_dir / auto_name
                    auto_tmp = auto_path.with_suffix(".tmp")
                    ckpt_payload = self._build_checkpoint_payload(payload["loss"], to_cpu=True)
                    torch.save(ckpt_payload, auto_tmp)
                    if auto_tmp.exists():
                        auto_tmp.replace(auto_path)
                    del ckpt_payload
                    self.active_checkpoint = auto_name
                    _register_checkpoint_project_assignment(
                        auto_name, getattr(self, "active_project", "Triune-Base · Adaptive CentroidSteer")
                    )
                    self.logs.insert(
                        0,
                        f"[CHECKPOINT] Periodic auto-save: {auto_name} at step {self.step} (Project: {self.active_project}).",
                    )
                except Exception:
                    pass
                finally:
                    import gc

                    gc.collect()

            # Periodically generate a sample every 100 steps
            if self.step > 0 and self.step % 100 == 0:
                try:
                    with torch.inference_mode():
                        sample_res = self.generate_text("The transformer", max_new_tokens=16, temperature=0.7)
                        self.last_sample_decode = sample_res.get("text", "")
                    del sample_res
                except Exception:
                    pass
                finally:
                    self.model.train()
                    import gc

                    gc.collect()

            log_line = f'[STEP {self.step}] Loss: {payload["loss"]:.4f} | LR: {self.current_lr:.2e} | {tok_per_sec} tok/s | Ingesting [{self.dataset_name}]: "{self.current_batch_preview[:36]}..."'
            self.logs.insert(0, log_line)
            if len(self.logs) > 50:
                self.logs.pop()

            if global_emitter is not None:
                global_emitter.emit("train_step", payload)
            return payload

        async def run_training_loop(self, current_run_id: int):
            print(f"[Triune Engine] Background training loop active (run_id={current_run_id}).")

            def _locked_step():
                if self.stop_event.is_set():
                    return None
                with self.worker_lock:
                    if self.stop_event.is_set() or self.run_id != current_run_id:
                        return None
                    return self.step_once()

            last_bcast = 0.0
            while self.is_training and not self.stop_event.is_set() and self.run_id == current_run_id:
                try:
                    step_data = await asyncio.to_thread(_locked_step)
                    if step_data is not None:
                        now_mono = time.monotonic()
                        if last_bcast == 0.0 or (now_mono - last_bcast) >= 0.1:
                            last_bcast = now_mono
                            await telemetry_manager.broadcast({"type": "training_step", "data": step_data})
                except Exception as err:
                    err_msg = f"[Training Error] Step {self.step}: {err}"
                    print(err_msg)
                    self.logs.insert(0, err_msg)
                    if len(self.logs) > 50:
                        self.logs.pop()
                await asyncio.sleep(0.001)
            print(f"[Triune Engine] Background training loop exited (run_id={current_run_id}).")

    _SAFE_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
    pytorch_state = RealPyTorchEngineState()
    import atexit

    atexit.register(pytorch_state.stop_prefetch_worker)

    from lucid_machines.api.srsm import ServingRequestQueue, SessionRecurrentStateManager

    srsm = SessionRecurrentStateManager(max_active_sessions=512, session_ttl_seconds=3600.0)
    serving_queue = ServingRequestQueue(max_concurrency=16)

    async def schedule_cuda_inference_warmup() -> None:
        """Warm the active checkpoint in the background without delaying API health."""
        pytorch_state.schedule_cuda_inference_warmup()

    class ChatCompletionRequest(BaseModel):
        enable_thinking: Optional[bool] = None
        model: str = "triune-base"
        messages: List[Dict[str, str]]
        temperature: float = 0.7
        top_p: float = Field(default=0.95, gt=0.0, le=1.0)
        top_k: int = Field(default=50, ge=1, le=500)
        repetition_penalty: float = Field(default=1.2, gt=0.0, le=5.0)
        max_tokens: int = Field(default=256, ge=1, le=8192)
        stream: bool = False
        route: Optional[str] = None
        force_depth: Optional[int] = None
        speculative: bool = False
        k_draft: int = Field(default=3, ge=1, le=16)
        logprobs: bool = False
        top_logprobs: int = Field(default=5, ge=1, le=20)
        session_id: Optional[str] = None
        user: Optional[str] = None
        workspace_context: Optional[Dict[str, Any]] = None
        enable_tools: bool = False
        enable_skills: bool = False
        workspace_path: Optional[str] = None
        autonomy: str = "autonomous_sandbox"
        max_steps: int = Field(default=8, ge=1, le=25)
        allowed_tools: Optional[List[str]] = None
        attached_files: Optional[List[str]] = None
        use_workspace_index: bool = True

    class DAGExecuteRequest(BaseModel):
        nodes: List[Dict[str, Any]]
        edges: List[Dict[str, Any]]
        run_id: Optional[str] = None

    class FineTuneRequest(BaseModel):
        dataset_path: str = "data/fineweb_sample.jsonl"
        lora_rank: int = 16
        lora_alpha: float = 32.0
        epochs: int = 3
        lr: float = 2e-4
        batch_size: int = 4
        max_steps: Optional[int] = None
        quantization: str = "4-bit NVFP4"
        adapter_name: Optional[str] = None
        model_name_or_path: Optional[str] = None
        seq_len: Optional[int] = None
        grad_accum_steps: int = 1
        stream_layers: bool = False
        disk_stream: bool = False
        nvfp4: bool = False
        max_samples: int = 2000

    _PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    _SAFE_EXPORT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")

    def _has_traversal_syntax(raw_path: str) -> bool:
        s = str(raw_path or "").strip()
        if not s:
            return False
        if "\x00" in s or s.startswith(("\\\\", "//")):
            return True
        norm = s.replace("\\", "/")
        parts = [seg for seg in norm.split("/") if seg]
        return ".." in parts or ".." in Path(s).parts

    def _get_allowed_roots(default_subdirs: tuple[str, ...], env_suffix: str) -> list[Path]:
        roots: list[Path] = []
        for base in (_PROJECT_ROOT, Path.cwd()):
            for sub in default_subdirs:
                cand = (base / sub).resolve(strict=False)
                if cand not in roots:
                    roots.append(cand)
        for prefix in ("LUCID_MACHINES_", "TRIUNE_"):
            extra = os.environ.get(f"{prefix}{env_suffix}", "").strip()
            if extra:
                for item in extra.split(os.pathsep):
                    if item.strip():
                        cand = Path(item.strip()).resolve(strict=False)
                        if cand not in roots:
                            roots.append(cand)
        return roots

    def _is_path_confined(target: Path, allowed_roots: list[Path]) -> bool:
        try:
            resolved = target.resolve(strict=False)
        except (OSError, RuntimeError, ValueError):
            return False
        return any(resolved == root or resolved.is_relative_to(root) for root in allowed_roots)

    def _record_run_history(attr: str, entry: Dict[str, Any]) -> None:
        buf = getattr(pytorch_state, attr, None)
        if isinstance(buf, deque):
            buf.appendleft(entry)
        else:
            new_buf: deque = deque([entry], maxlen=50)
            if isinstance(buf, list):
                new_buf.extend(buf[:49])
            setattr(pytorch_state, attr, new_buf)

    class AdapterExportRequest(BaseModel):
        adapter_path: Optional[str] = None
        format: str = "safetensors"
        export_name: Optional[str] = None
        adapter_name: Optional[str] = None

    class SandboxRunRequest(BaseModel):
        code: str

    finetune_state: Dict[str, Any] = {
        "is_running": False,
        "status": "idle",
        "step": 0,
        "total_steps": 0,
        "loss": 0.0,
        "final_loss": None,
        "trainable_params": 0,
        "output_dir": "",
        "error": None,
    }
    finetune_cancel_event = threading.Event()

    class ModelScanRequest(BaseModel):
        extra_paths: List[str] = []
        include_wsl: bool = True
        max_depth: int = 4

    from lucid_machines.runtime.model_scanner import scan_pc_models as _scan_pc_models

    _MODEL_SCAN_CACHE_TTL_S = 300.0
    _LOCAL_SCAN_CACHE_TTL_S = 15.0
    _model_scan_cache_lock = threading.Lock()
    _model_scan_cache: Dict[str, Any] = {
        "result": None,
        "ts": 0.0,
        "pc_scanned": False,
        "local_result": None,
        "local_ts": 0.0,
    }

    def _invalidate_model_scan_cache() -> None:
        with _model_scan_cache_lock:
            _model_scan_cache["result"] = None
            _model_scan_cache["ts"] = 0.0
            _model_scan_cache["pc_scanned"] = False
            _model_scan_cache["local_result"] = None
            _model_scan_cache["local_ts"] = 0.0

    def _discover_saved_models(
        extra_paths: Optional[List[str]] = None,
        *,
        include_wsl: bool = True,
        max_depth: int = 4,
        include_pc_scan: bool = True,
    ) -> Dict[str, Any]:
        """Scan local checkpoints, Ollama, Hugging Face, vLLM, Hermes, LM Studio, and NVFP4 caches."""
        installed_mods: List[Dict[str, Any]] = []
        try:
            installed_mods = module_manager.get_installed_modules()
        except Exception:
            installed_mods = []
        return _scan_pc_models(
            extra_paths=extra_paths,
            include_wsl=include_wsl,
            max_depth=max_depth,
            installed_modules=installed_mods,
            include_pc_scan=include_pc_scan,
        )

    @router.post("/v1/models/scan")
    async def scan_pc_models_endpoint(req: Optional[ModelScanRequest] = None) -> Dict[str, Any]:
        """Scan the PC for local models across Ollama, Hugging Face, vLLM, Hermes, LM Studio, and checkpoints."""
        req_obj = req or ModelScanRequest()
        safe_extra_paths: List[str] = []
        for raw_ep in req_obj.extra_paths or []:
            ep = str(raw_ep or "").strip()
            if not ep:
                continue
            if _has_traversal_syntax(ep):
                raise HTTPException(
                    status_code=403,
                    detail="Security restriction: traversal, NUL, and UNC/network share paths are not permitted in extra_paths.",
                )
            safe_extra_paths.append(ep)
        scan_res = await asyncio.to_thread(
            _discover_saved_models,
            safe_extra_paths,
            include_wsl=bool(req_obj.include_wsl),
            max_depth=max(1, min(6, int(req_obj.max_depth or 4))),
            include_pc_scan=True,
        )
        if not safe_extra_paths:
            with _model_scan_cache_lock:
                _model_scan_cache["result"] = scan_res
                _model_scan_cache["ts"] = time.monotonic()
                _model_scan_cache["pc_scanned"] = True
        return {"status": "success", "pc_scanned": True, "cached": False, **scan_res}

    @router.get("/v1/models")
    async def list_models(scan: bool = False, include_pc_scan: Optional[bool] = None) -> Dict[str, Any]:
        """List available model presets, local checkpoints, and optionally cached/live PC+WSL models."""
        from lucid_machines.model.base import CANONICAL_MODEL_SPECS

        models = [
            {
                "id": k,
                "object": "model",
                "kind": "preset",
                "source": "triune",
                "description": f"{v.name} ({v.num_layers}L / {v.hidden_dim}D / {v.num_experts}E)",
            }
            for k, v in CANONICAL_MODEL_SPECS.items()
        ]
        want_pc_scan = bool(include_pc_scan) if include_pc_scan is not None else bool(scan)
        cached_hit = False
        pc_scanned = False
        scan_res: Optional[Dict[str, Any]] = None

        if want_pc_scan:
            scan_res = await asyncio.to_thread(
                _discover_saved_models,
                include_wsl=True,
                include_pc_scan=True,
            )
            pc_scanned = True
            with _model_scan_cache_lock:
                _model_scan_cache["result"] = scan_res
                _model_scan_cache["ts"] = time.monotonic()
                _model_scan_cache["pc_scanned"] = True
        else:
            with _model_scan_cache_lock:
                now_m = time.monotonic()
                cached_res = _model_scan_cache.get("result")
                cached_ts = float(_model_scan_cache.get("ts") or 0.0)
                if (
                    cached_res is not None
                    and bool(_model_scan_cache.get("pc_scanned"))
                    and (now_m - cached_ts) < _MODEL_SCAN_CACHE_TTL_S
                ):
                    scan_res = cached_res
                    cached_hit = True
                    pc_scanned = True
                else:
                    local_res = _model_scan_cache.get("local_result")
                    local_ts = float(_model_scan_cache.get("local_ts") or 0.0)
                    if local_res is not None and (now_m - local_ts) < _LOCAL_SCAN_CACHE_TTL_S:
                        scan_res = local_res
                        cached_hit = True
            if scan_res is None:
                scan_res = await asyncio.to_thread(
                    _discover_saved_models,
                    include_wsl=False,
                    include_pc_scan=False,
                )
                with _model_scan_cache_lock:
                    _model_scan_cache["local_result"] = scan_res
                    _model_scan_cache["local_ts"] = time.monotonic()

        saved_models = scan_res["models"]
        active_ckpt_val = (
            str(getattr(pytorch_state, "active_checkpoint", "") or "").replace("\\", "/")
            if getattr(pytorch_state, "weights_loaded", False)
            else ""
        )
        for item in saved_models:
            item_id = str(item.get("id") or "").replace("\\", "/")
            item_path = str(item.get("path") or item_id).replace("\\", "/")
            is_active = bool(active_ckpt_val) and (
                active_ckpt_val in {item_id, item_path}
                or item_id.endswith("/" + active_ckpt_val)
                or item_path.endswith("/" + active_ckpt_val)
            )
            models.append(
                {
                    "id": item["id"],
                    "object": item["object"],
                    "kind": item["kind"],
                    "source": item.get("source", item["kind"]),
                    "path": item.get("path", item["id"]),
                    "has_weights": item.get("has_weights", True),
                    "can_load_direct": item.get("can_load_direct", True),
                    "ollama_running": bool(item.get("ollama_running", False)),
                    "can_transmute": item.get("can_transmute", True),
                    "active": is_active,
                    "description": item["description"],
                }
            )
        return {
            "object": "list",
            "data": models,
            "saved_models": saved_models,
            "counts_by_source": scan_res.get("counts_by_source", {}),
            "scanned_roots": scan_res.get("scanned_roots", []),
            "scan_ms": scan_res.get("scan_ms", 0.0),
            "cached": cached_hit,
            "pc_scanned": pc_scanned,
            "active_model": getattr(pytorch_state, "active_model_id", None),
            "active_checkpoint": getattr(pytorch_state, "active_checkpoint", None)
            if getattr(pytorch_state, "weights_loaded", False)
            else None,
            "weights_loaded": bool(getattr(pytorch_state, "weights_loaded", False)),
            "model_ejected": bool(
                getattr(pytorch_state, "model_ejected", False) and getattr(pytorch_state, "model", None) is None
            ),
        }

    @router.get("/v1/system/diagnostics")
    async def get_system_diagnostics() -> Dict[str, Any]:
        """Return system software stack diagnostics, GPU hardware info, and dependency check."""

        def _collect() -> Dict[str, Any]:
            cuda_avail = bool(getattr(pytorch_state, "cuda_available", False))
            runtime_device = str(getattr(pytorch_state, "device", "cpu"))
            model = getattr(pytorch_state, "model", None)
            first_parameter = next(model.parameters(), None) if model is not None else None
            model_devices = [str(first_parameter.device)] if first_parameter is not None else []
            model_dtypes = [str(first_parameter.dtype).replace("torch.", "")] if first_parameter is not None else []
            allocated_gb = reserved_gb = 0.0
            if HAS_TORCH and cuda_avail:
                try:
                    allocated_gb = round(torch.cuda.memory_allocated(0) / (1024**3), 3)
                    reserved_gb = round(torch.cuda.memory_reserved(0) / (1024**3), 3)
                except Exception:
                    pass
            return {
                "platform": platform.platform(),
                "python_version": platform.python_version(),
                "pytorch_version": torch.__version__ if HAS_TORCH else "not_installed (Host UI Mode)",
                "cuda_available": cuda_avail,
                "cuda_initialized": cuda_avail and runtime_device.startswith("cuda"),
                "cuda_runtime_version": getattr(torch.version, "cuda", None) if HAS_TORCH else None,
                "cuda_init_error": getattr(pytorch_state, "cuda_init_error", None),
                "runtime_device": runtime_device,
                "model_devices": model_devices,
                "model_dtypes": model_dtypes,
                "model_weights_loaded": bool(getattr(pytorch_state, "weights_loaded", False)),
                "active_checkpoint": getattr(pytorch_state, "active_checkpoint", None),
                "vram_allocated_gb": allocated_gb,
                "vram_reserved_gb": reserved_gb,
                "device_name": pytorch_state.device_name,
                "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
                if (HAS_TORCH and cuda_avail)
                else 0.0,
                "software_stack": {
                    "torch": HAS_TORCH,
                    "fastapi": True,
                    "uvicorn": True,
                    "pywebview": True,
                    "triune_framework": True,
                },
            }

        return await asyncio.to_thread(_collect)

    def _build_chat_response(
        content: str,
        model: str,
        route: str,
        latency_ms: float,
        *,
        tool_events: Optional[List[Dict[str, Any]]] = None,
        matched_skills: Optional[List[str]] = None,
        context_index: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        toks = len(content.split())
        payload: Dict[str, Any] = {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "telemetry": {
                "route": route,
                "latency_ms": latency_ms,
                "tokens_per_sec": int(toks / max(0.001, latency_ms / 1000)),
                "tokens_count": toks,
                "vram_gb": 0.0,
            },
        }
        if tool_events:
            payload["tool_events"] = tool_events
        if matched_skills:
            payload["matched_skills"] = matched_skills
        if context_index:
            payload["context_index"] = context_index
        return payload

    def _resolve_chat_workspace_root(req_workspace_path: Optional[str]) -> Path:
        from .workspace_routes import _is_forbidden_workspace_root, workspace_manager

        raw = str(req_workspace_path or "").strip()
        if raw and "\x00" not in raw and not raw.startswith(("\\\\", "//")):
            try:
                cand = Path(raw).expanduser().resolve(strict=True)
                if cand.is_dir() and not _is_forbidden_workspace_root(cand):
                    return cand
            except OSError:
                pass
        return workspace_manager.root

    def _read_attached_workspace_files(ws_root: Path, attached_files: Optional[List[str]]) -> str:
        if not attached_files:
            return ""
        from lucid_machines.agents.tools import _is_protected_workspace_path, _resolve_workspace_path

        chunks: List[str] = []
        root_resolved = ws_root.resolve(strict=False)
        for rel in attached_files[:6]:
            clean_rel = str(rel or "").strip()
            if not clean_rel:
                continue
            try:
                target = _resolve_workspace_path(root_resolved, clean_rel)
                if _is_protected_workspace_path(root_resolved, target):
                    continue
                if not target.is_file():
                    continue
                raw_bytes = target.read_bytes()[:65536]
                if b"\x00" in raw_bytes[:4096]:
                    continue
                text = raw_bytes.decode("utf-8", errors="replace")[:6000]
                rel_disp = str(target.relative_to(root_resolved)).replace("\\", "/")
                chunks.append(f"File: {rel_disp}\n```\n{text}\n```")
            except Exception:
                continue
        if not chunks:
            return ""
        return "[Attached Workspace Files]\n" + "\n\n".join(chunks)

    def _format_workspace_context(ws_ctx: Optional[Dict[str, Any]]) -> str:
        if not isinstance(ws_ctx, dict) or not ws_ctx:
            return ""
        parts: List[str] = []
        ws_root = str(ws_ctx.get("workspace_root") or "").strip()
        if ws_root:
            parts.append(f"Workspace Root: {ws_root[:300]}")
        attached = ws_ctx.get("attached_files")
        if isinstance(attached, list):
            for item in attached[:5]:
                if not isinstance(item, dict):
                    continue
                fpath = str(item.get("path") or "").strip()
                lrange = str(item.get("line_range") or "").strip()
                excerpt = str(item.get("content_excerpt") or "").strip()
                if not fpath and not excerpt:
                    continue
                header = f"File: {fpath[:260]}" + (f" (lines {lrange[:40]})" if lrange else "")
                if excerpt:
                    parts.append(f"{header}\n```\n{excerpt[:2000]}\n```")
                else:
                    parts.append(header)
        if not parts:
            return ""
        return "[Workspace Context]\n" + "\n".join(parts)

    @router.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> Any:
        """Real PyTorch engine or BYOK frontier provider chat completion response."""
        user_prompt = req.messages[-1].get("content", "") if req.messages else ""
        ws_context_text = _format_workspace_context(req.workspace_context)
        ws_root: Optional[Path] = None
        if req.attached_files or req.enable_tools or req.enable_skills or req.workspace_path:
            ws_root = _resolve_chat_workspace_root(req.workspace_path)
        attached_text = _read_attached_workspace_files(ws_root, req.attached_files) if ws_root else ""
        if attached_text:
            ws_context_text = f"{ws_context_text}\n\n{attached_text}".strip() if ws_context_text else attached_text

        matched_skill_names: List[str] = []
        context_index_meta: Optional[Dict[str, Any]] = None
        if req.enable_skills and not req.enable_tools and ws_root is not None:
            try:
                from lucid_machines.agents import AgentHarness

                ephemeral = AgentHarness(workspace=ws_root, allow_shell=False, allow_writes=False)
                matched = ephemeral.skills.match_skills(user_prompt, top_k=3)
                if matched:
                    matched_skill_names = [s.slug for s in matched]
                    skill_lines = [
                        f"- {s.name} (`{s.slug}`): {s.description}\n  {s.instructions[:1200]}"
                        for s in matched
                    ]
                    skill_block = "[Matched Skills]\n" + "\n".join(skill_lines)
                    ws_context_text = f"{skill_block}\n\n{ws_context_text}".strip() if ws_context_text else skill_block
            except Exception:
                pass

        if req.use_workspace_index and not req.enable_tools and (ws_root is not None or req.workspace_context):
            try:
                from lucid_machines.agents.context_index import WorkspaceContextIndex

                idx_root = ws_root or _resolve_chat_workspace_root(None)
                tier_depth = str(req.route or "").strip().lower()
                if tier_depth not in {"reflex", "limbic", "cortex"}:
                    tier_depth = "limbic"
                idx_res = await asyncio.to_thread(
                    WorkspaceContextIndex(idx_root).assemble_context_for_prompt,
                    user_prompt,
                    depth=tier_depth,
                    attached_files=req.attached_files,
                )
                fmt_ctx = str(idx_res.get("formatted_context") or "").strip()
                if fmt_ctx:
                    ws_context_text = f"{ws_context_text}\n\n{fmt_ctx}".strip() if ws_context_text else fmt_ctx
                context_index_meta = {
                    "root_hash": idx_res.get("root_hash"),
                    "hits_count": len(idx_res.get("hits") or []),
                }
            except Exception:
                pass

        if req.enable_tools:
            from lucid_machines.agents import AgentHarness
            from lucid_machines.agents.loops import run_agent_loop

            from .workspace_routes import workspace_manager

            assert ws_root is not None
            raw_m = str(req.model or "").strip()
            low_m = raw_m.lower()
            model_alias = {
                "openai": "gpt-4o-mini",
                "anthropic": "claude-3-5-sonnet-latest",
                "google": "gemini-2.5-flash",
                "gemini": "gemini-2.5-flash",
            }.get(low_m, raw_m)

            chosen_model, local_completion = await asyncio.to_thread(resolve_agent_backend, model_alias)
            calls = []

            def measured_completion(*args, **kwargs):
                reply = local_completion(*args, **kwargs)
                if isinstance(reply, dict) and reply.get("usage"):
                    calls.append(reply["usage"])
                return reply

            def agent_metrics(elapsed_ms):
                # Agent wall time includes tool execution. A final answer's
                # word count is neither the token count nor the decode rate.
                metrics = {"route": "AGENT", "latency_ms": elapsed_ms}
                if calls:
                    total = sum(int(call.get("tokens_count") or 0) for call in calls)
                    metrics.update(
                        tokens_count=total,
                        model_calls=len(calls),
                        tokens_per_sec=round(total * 1000 / max(1, elapsed_ms), 2),
                        vram_gb=calls[-1].get("vram_gb") or 0.0,
                        active_model=getattr(pytorch_state, "active_model_id", None),
                        weights_loaded=bool(getattr(pytorch_state, "weights_loaded", False)),
                        checkpoint=getattr(pytorch_state, "active_checkpoint", None),
                        device=str(getattr(pytorch_state, "device", "")),
                    )
                return metrics

            harness = AgentHarness(
                workspace=ws_root,
                model=chosen_model,
                allow_shell=False,
                allow_writes=True,
                completion_fn=measured_completion if local_completion is not None else None,
            )
            if not req.enable_skills:
                harness.skills._skills = {}

            prior_turns = [
                f"{(m.get('role') or 'user').strip().capitalize()}: {str(m.get('content') or '').strip()}"
                for m in (req.messages[:-1] if req.messages else [])[-6:]
                if str(m.get("content") or "").strip()
            ]
            goal_parts: List[str] = []
            if ws_context_text:
                goal_parts.append(ws_context_text)
            if prior_turns:
                goal_parts.append("[Conversation Context]\n" + "\n".join(prior_turns))
            goal_parts.append(user_prompt)
            agent_goal = "\n\n".join(p for p in goal_parts if p).strip() or user_prompt

            if req.stream:
                loop = asyncio.get_running_loop()
                ev_queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
                run_id = f"chat-agent-{uuid.uuid4().hex[:10]}"
                cancel_ev = workspace_manager.loop_manager.register_run(run_id, "react", agent_goal)

                def _emit_chat_agent(ev: Dict[str, Any]) -> None:
                    loop.call_soon_threadsafe(ev_queue.put_nowait, ev)

                def _agent_worker() -> None:
                    try:
                        run_agent_loop(
                            harness=harness,
                            goal=agent_goal,
                            mode="react",
                            autonomy=req.autonomy or "autonomous_sandbox",
                            active_file=(req.attached_files[0] if req.attached_files else None),
                            max_steps=req.max_steps,
                            run_id=run_id,
                            emit=_emit_chat_agent,
                            cancel_event=cancel_ev,
                            approval_manager=workspace_manager.loop_manager.approvals,
                            allowed_tools=req.allowed_tools,
                        )
                    except Exception as exc:
                        _emit_chat_agent({"type": "error", "message": str(exc)})
                    finally:
                        workspace_manager.loop_manager.mark_finished(run_id)
                        loop.call_soon_threadsafe(ev_queue.put_nowait, None)

                threading.Thread(target=_agent_worker, daemon=True, name=f"ChatAgent-{run_id}").start()

                async def _chat_agent_sse():
                    t0_agent = time.perf_counter()
                    final_answer = ""
                    yield ": triune chat agent connected\n\n"
                    try:
                        while True:
                            try:
                                ev = await asyncio.wait_for(ev_queue.get(), timeout=15.0)
                            except asyncio.TimeoutError:
                                yield ": keep-alive\n\n"
                                continue
                            if ev is None:
                                break
                            ev_type = ev.get("type")
                            if ev_type == "done":
                                final_answer = str(ev.get("answer") or ev.get("final_answer") or final_answer)
                            elif ev_type == "error":
                                err_chunk = {
                                    "id": "chatcmpl-triune",
                                    "object": "chat.completion.chunk",
                                    "model": req.model,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                                    "triune_event": ev,
                                    "error": {"message": str(ev.get("message") or "Agent execution failed")},
                                }
                                yield f"data: {json.dumps(err_chunk, ensure_ascii=False, default=str)}\n\n"
                                continue
                            event_chunk = {
                                "id": "chatcmpl-triune",
                                "object": "chat.completion.chunk",
                                "model": req.model,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                                "triune_event": ev,
                            }
                            yield f"data: {json.dumps(event_chunk, ensure_ascii=False, default=str)}\n\n"

                        if final_answer:
                            text_chunk = {
                                "id": "chatcmpl-triune",
                                "object": "chat.completion.chunk",
                                "model": req.model,
                                "choices": [{"index": 0, "delta": {"content": final_answer}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(text_chunk, ensure_ascii=False)}\n\n"
                        dt_ms = round((time.perf_counter() - t0_agent) * 1000.0, 1)
                        stop_chunk = {
                            "id": "chatcmpl-triune",
                            "object": "chat.completion.chunk",
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "telemetry": agent_metrics(dt_ms),
                        }
                        yield f"data: {json.dumps(stop_chunk, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                    finally:
                        cancel_ev.set()

                return StreamingResponse(
                    _chat_agent_sse(),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )

            collected: List[Dict[str, Any]] = []
            t0_agent = time.perf_counter()
            res_loop = await asyncio.to_thread(
                run_agent_loop,
                harness=harness,
                goal=agent_goal,
                mode="react",
                autonomy=req.autonomy or "autonomous_sandbox",
                active_file=(req.attached_files[0] if req.attached_files else None),
                max_steps=req.max_steps,
                emit=collected.append,
                approval_manager=workspace_manager.loop_manager.approvals,
                allowed_tools=req.allowed_tools,
            )
            dt_ms = round((time.perf_counter() - t0_agent) * 1000.0, 1)
            if res_loop.get("error"):
                raise HTTPException(status_code=502, detail=str(res_loop["error"]))
            answer_txt = str(res_loop.get("answer") or "")
            response = _build_chat_response(
                answer_txt,
                req.model,
                "AGENT",
                dt_ms,
                tool_events=collected,
                matched_skills=matched_skill_names or None,
            )
            response["telemetry"] = agent_metrics(dt_ms)
            return response

        byok_messages = list(req.messages or [])
        if ws_context_text:
            byok_messages = [{"role": "system", "content": ws_context_text}] + byok_messages
        model_name = req.model.lower()

        # Check for BYOK Provider Routing only when the request does not target
        # the locally loaded PyTorch / Hugging Face model.
        active_local_id = str(getattr(pytorch_state, "active_model_id", "") or "").lower()
        active_local_ckpt = str(getattr(pytorch_state, "active_checkpoint", "") or "").lower()
        active_ollama_tag = str(getattr(pytorch_state, "ollama_model_tag", "") or "").lower()
        local_aliases = {
            x
            for x in (
                active_local_id,
                active_local_ckpt,
                active_ollama_tag,
                f"ollama:{active_ollama_tag}" if active_ollama_tag else "",
            )
            if x
        }
        is_loaded_local_model = bool(
            getattr(pytorch_state, "weights_loaded", False)
            and (
                getattr(pytorch_state, "model", None) is not None
                or getattr(pytorch_state, "active_runtime", "pytorch") == "ollama"
            )
            and model_name in local_aliases
        )
        byok_keys = module_manager.get_config().get("byok_keys", {}) if hasattr(module_manager, "get_config") else {}
        if not isinstance(byok_keys, dict):
            byok_keys = {}

        if not is_loaded_local_model and any(model_name.startswith(p) for p in ("openai", "gpt-", "chatgpt")):
            api_key = byok_keys.get("openai", "") or os.environ.get("OPENAI_API_KEY", "")
            if not api_key:
                raise HTTPException(
                    status_code=424,
                    detail="OpenAI key is not configured. Add and save it in BYOK Subscriptions, or set OPENAI_API_KEY.",
                )
            try:
                t0 = time.perf_counter()
                reply_text = await asyncio.to_thread(
                    _call_openai_api,
                    byok_messages,
                    api_key,
                    model="gpt-4o-mini",
                    temperature=req.temperature,
                    max_tokens=req.max_tokens,
                )
                dt = round((time.perf_counter() - t0) * 1000, 1)
                return _build_chat_response(
                    reply_text,
                    req.model,
                    "GPT-4o",
                    dt,
                    matched_skills=matched_skill_names or None,
                    context_index=context_index_meta,
                )
            except Exception as e:
                raise HTTPException(status_code=502, detail=f"OpenAI request failed: {_byok_error_message(e)}") from e

        elif not is_loaded_local_model and any(model_name.startswith(p) for p in ("anthropic", "claude")):
            api_key = byok_keys.get("anthropic", "") or os.environ.get("ANTHROPIC_API_KEY", "")
            if not api_key:
                raise HTTPException(
                    status_code=424,
                    detail="Anthropic key is not configured. Add and save it in BYOK Subscriptions, or set ANTHROPIC_API_KEY.",
                )
            try:
                t0 = time.perf_counter()
                anthropic_model = req.model if req.model.startswith("claude-") else "claude-3-5-sonnet-latest"
                reply_text = await asyncio.to_thread(
                    _call_anthropic_api,
                    byok_messages,
                    api_key,
                    model=anthropic_model,
                    temperature=req.temperature,
                    max_tokens=req.max_tokens,
                )
                dt = round((time.perf_counter() - t0) * 1000, 1)
                return _build_chat_response(
                    reply_text,
                    req.model,
                    "CLAUDE-3.5",
                    dt,
                    matched_skills=matched_skill_names or None,
                    context_index=context_index_meta,
                )
            except Exception as e:
                raise HTTPException(
                    status_code=502, detail=f"Anthropic request failed: {_byok_error_message(e)}"
                ) from e

        elif not is_loaded_local_model and any(model_name.startswith(p) for p in ("google", "gemini")):
            api_key = byok_keys.get("gemini", "") or os.environ.get("GEMINI_API_KEY", "")
            if not api_key:
                raise HTTPException(
                    status_code=424,
                    detail="Google Gemini key is not configured. Add and save it in BYOK Subscriptions, or set GEMINI_API_KEY.",
                )
            try:
                t0 = time.perf_counter()
                gemini_model = req.model if req.model.startswith("gemini-") else "gemini-3.8-flash"
                try:
                    reply_text = await asyncio.to_thread(
                        _call_gemini_api,
                        byok_messages,
                        api_key,
                        model=gemini_model,
                        temperature=req.temperature,
                        max_tokens=req.max_tokens,
                    )
                except Exception as g_err:
                    # Fallback to gemini-1.5-flash if requested model returned 404
                    if gemini_model != "gemini-1.5-flash" and "404" in str(g_err):
                        reply_text = await asyncio.to_thread(
                            _call_gemini_api,
                            byok_messages,
                            api_key,
                            model="gemini-1.5-flash",
                            temperature=req.temperature,
                            max_tokens=req.max_tokens,
                        )
                        gemini_model = "gemini-1.5-flash"
                    else:
                        raise
                dt = round((time.perf_counter() - t0) * 1000, 1)
                return _build_chat_response(
                    reply_text,
                    req.model,
                    "GEMINI",
                    dt,
                    matched_skills=matched_skill_names or None,
                    context_index=context_index_meta,
                )
            except Exception as e:
                raise HTTPException(
                    status_code=502, detail=f"Google Gemini request failed: {_byok_error_message(e)}"
                ) from e

        # Default: Local Triune MoE Engine
        force_depth = req.force_depth
        if force_depth is None and req.route:
            r_low = req.route.lower()
            if r_low == "reflex":
                force_depth = 0
            elif r_low == "limbic":
                force_depth = 1
            elif r_low == "cortex":
                force_depth = 2

        if force_depth is None:
            for cmd, d in (("reflex", 0), ("limbic", 1), ("cortex", 2)):
                if user_prompt.lower().startswith(f"{cmd} ") or req.model.lower().endswith(cmd):
                    force_depth = d
                    if user_prompt.lower().startswith(f"{cmd} "):
                        user_prompt = user_prompt[len(cmd) + 1 :].strip()
                    break

        if pytorch_state.model_ejected and pytorch_state.model is None and pytorch_state.active_runtime != "ollama":
            raise HTTPException(status_code=409, detail="Local model ejected. Load a model before sending a prompt.")

        # Multi-turn conversation prompt assembly (OpenAI / LM Studio style)
        chat_messages = [
            m
            for m in req.messages
            if not (
                (m.get("role") or "").strip().lower() == "system"
                and (m.get("content") or "").strip().startswith("You are Triune, a helpful")
            )
        ]
        is_triune_model = bool(
            pytorch_state.model is None
            or hasattr(pytorch_state.model, "init_cache")
            or getattr(pytorch_state.model, "_is_triune", False)
        )
        session_id = req.session_id or req.user
        cached_cache = None
        prompt_is_formatted = False
        if session_id and is_triune_model:
            cached_session = srsm.get_session_cache(session_id, pytorch_state.device)
            if cached_session is not None:
                cached_cache, cached_depth = cached_session
                if force_depth is None and cached_depth is not None:
                    force_depth = cached_depth
                effective_prompt = f"User: {user_prompt}\nAssistant:"
                prompt_is_formatted = True

        if cached_cache is None:
            tok_ref = getattr(pytorch_state, "tokenizer", None)
            if (
                not is_triune_model
                and tok_ref is not None
                and hasattr(tok_ref, "apply_chat_template")
                and getattr(tok_ref, "chat_template", None)
            ):
                try:
                    effective_prompt = tok_ref.apply_chat_template(
                        chat_messages or req.messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        **({"enable_thinking": req.enable_thinking} if req.enable_thinking is not None
                           and "enable_thinking" in str(tok_ref.chat_template) else {}),
                    )
                    prompt_is_formatted = True
                except Exception:
                    effective_prompt = user_prompt
            elif len(chat_messages) > 1:
                turns = []
                for m in chat_messages:
                    role = (m.get("role") or "user").strip().capitalize()
                    content = (m.get("content") or "").strip()
                    if content:
                        turns.append(f"{role}: {content}")
                turns.append("Assistant:")
                effective_prompt = "\n".join(turns)
                prompt_is_formatted = True
            else:
                effective_prompt = user_prompt

        if ws_context_text:
            effective_prompt = f"{ws_context_text}\n\n{effective_prompt}"
            prompt_is_formatted = True

        if pytorch_state.is_training:
            raise HTTPException(
                status_code=409, detail="Pause training before starting local inference to avoid competing GPU work."
            )
        session_id = req.session_id
        cached_cache = None
        if session_id and is_triune_model:
            cached_session = srsm.get_session_cache(session_id, pytorch_state.device)
            if cached_session is not None:
                cached_cache, _cached_depth = cached_session
                effective_prompt = f"User: {user_prompt}\nAssistant:"
                prompt_is_formatted = True

        request_id = str(uuid.uuid4())
        cancel_event = serving_queue.register_request(request_id)

        def _locked_generate(on_text=None) -> Dict[str, Any]:
            raw_lock_timeout = os.environ.get("LUCID_MACHINES_GENERATION_LOCK_TIMEOUT_SECONDS") or os.environ.get(
                "TRIUNE_GENERATION_LOCK_TIMEOUT_SECONDS", "120"
            )
            lock_timeout = max(5.0, float(raw_lock_timeout))
            if not serving_queue.acquire(timeout=lock_timeout):
                serving_queue.unregister_request(request_id)
                raise RuntimeError(
                    f"The model serving queue is saturated (max {serving_queue.max_concurrency} concurrent requests). Please retry in a few seconds."
                )
            try:
                if not pytorch_state.worker_lock.acquire(timeout=lock_timeout):
                    raise RuntimeError(
                        f"The model engine is busy and did not become available within {lock_timeout:g} seconds. "
                        "Pause training or wait for the current generation to finish."
                    )
                try:
                    if pytorch_state.is_training:
                        raise RuntimeError("Training started while inference was being prepared; pause it and retry.")
                    pytorch_state.active_generation_cancel = cancel_event
                    try:
                        if getattr(pytorch_state, "active_runtime", "pytorch") == "ollama":
                            res = pytorch_state.generate_ollama_text(
                                byok_messages,
                                max_new_tokens=req.max_tokens,
                                temperature=req.temperature,
                                cancel_event=cancel_event,
                                on_text=on_text,
                            )
                        else:
                            prompt_opens_think = effective_prompt.rstrip().endswith("<think>")
                            gen_on_text = on_text
                            if prompt_opens_think and on_text is not None:
                                def _think_prefixed_on_text(cum_text, _cb=on_text, **kw):
                                    t = str(cum_text or "")
                                    if t and not t.lstrip().startswith("<think>"):
                                        t = "<think>\n" + t
                                    return _cb(t, **kw)
                                gen_on_text = _think_prefixed_on_text
                            res = pytorch_state.generate_text(
                                effective_prompt,
                                max_new_tokens=req.max_tokens,
                                temperature=req.temperature,
                                force_depth=force_depth,
                                cancel_event=cancel_event,
                                prompt_is_formatted=prompt_is_formatted,
                                on_text=gen_on_text,
                                speculative=bool(getattr(req, "speculative", False)),
                                k_draft=int(getattr(req, "k_draft", 3)),
                                cache=cached_cache,
                                top_p=float(getattr(req, "top_p", 0.95)),
                                top_k=int(getattr(req, "top_k", 50)),
                                repetition_penalty=float(getattr(req, "repetition_penalty", 1.2)),
                                logprobs=bool(getattr(req, "logprobs", False)),
                                top_logprobs=int(getattr(req, "top_logprobs", 5)),
                            )
                            if prompt_opens_think:
                                raw_t = str(res.get("text") or "")
                                if raw_t and not raw_t.lstrip().startswith("<think>"):
                                    res["text"] = "<think>\n" + raw_t
                        if session_id and is_triune_model and res.get("cache") is not None:
                            route_name = str(res.get("route", "")).upper()
                            tier_code = 0 if "REFLEX" in route_name else (1 if "LIMBIC" in route_name else 2)
                            srsm.update_session_cache(session_id, res["cache"], depth=tier_code)
                        return res
                    finally:
                        if getattr(pytorch_state, "active_generation_cancel", None) is cancel_event:
                            pytorch_state.active_generation_cancel = None
                finally:
                    pytorch_state.worker_lock.release()
            finally:
                serving_queue.release()
                serving_queue.unregister_request(request_id)

        if req.stream:
            # Keep the model call on its worker thread, but forward decoded text
            # snapshots to the HTTP response as soon as tokens are produced.
            loop = asyncio.get_running_loop()
            events: asyncio.Queue = asyncio.Queue(maxsize=32)

            def _enqueue(event: Dict[str, Any]) -> None:
                if events.full():
                    queued = []
                    while not events.empty():
                        queued.append(events.get_nowait())
                    if event["type"] == "text":
                        queued = [item for item in queued if item["type"] != "text"]
                    else:
                        queued = [item for item in queued if item["type"] != "text"]
                    for item in queued:
                        if not events.full():
                            events.put_nowait(item)
                    if events.full():
                        return
                events.put_nowait(event)

            def _publish(event: Dict[str, Any]) -> None:
                try:
                    loop.call_soon_threadsafe(_enqueue, event)
                except RuntimeError:
                    pass

            def _stream_worker() -> None:
                try:
                    result = _locked_generate(lambda text, **kw: _publish({"type": "text", "text": text, **kw}))
                    _publish({"type": "done", "result": result})
                except Exception as exc:
                    _publish({"type": "error", "message": str(exc)})

            async def _stream_events():
                worker = threading.Thread(
                    target=_stream_worker,
                    name="triune-stream-generation",
                    daemon=True,
                )
                worker.start()
                previous_text = ""
                try:
                    yield ": triune stream connected\n\n"
                    while True:
                        try:
                            event = await asyncio.wait_for(events.get(), timeout=15.0)
                        except asyncio.TimeoutError:
                            yield ": keep-alive\n\n"
                            continue
                        if event["type"] == "text":
                            snapshot = str(event["text"])
                            if not snapshot or snapshot == previous_text:
                                continue
                            tier_idx = event.get("tier", 0)
                            route_name = event.get("route", "REFLEX")
                            token_id = event.get("token_id")
                            telemetry_payload = {"tier": tier_idx, "route": route_name, "token_id": token_id}
                            if snapshot.startswith(previous_text):
                                delta = snapshot[len(previous_text) :]
                                if not delta:
                                    continue
                                chunk = {
                                    "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                                    "telemetry": telemetry_payload,
                                }
                            else:
                                chunk = {
                                    "choices": [{"index": 0, "delta": {"content": snapshot}, "finish_reason": None}],
                                    "triune_snapshot": True,
                                    "telemetry": telemetry_payload,
                                }
                            previous_text = snapshot
                            chunk.update(
                                {"id": "chatcmpl-triune", "object": "chat.completion.chunk", "model": req.model}
                            )
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        elif event["type"] == "error":
                            yield f"data: {json.dumps({'error': {'message': event['message']}}, ensure_ascii=False)}\n\n"
                            yield "data: [DONE]\n\n"
                            break
                        else:
                            result = event["result"]
                            final_text = str(result.get("text", ""))
                            if final_text != previous_text:
                                if final_text.startswith(previous_text):
                                    final_delta = final_text[len(previous_text) :]
                                    final_text_chunk = {
                                        "choices": [
                                            {"index": 0, "delta": {"content": final_delta}, "finish_reason": None}
                                        ]
                                    }
                                else:
                                    final_text_chunk = {
                                        "choices": [
                                            {"index": 0, "delta": {"content": final_text}, "finish_reason": None}
                                        ],
                                        "triune_snapshot": True,
                                    }
                                final_text_chunk.update(
                                    {"id": "chatcmpl-triune", "object": "chat.completion.chunk", "model": req.model}
                                )
                                yield f"data: {json.dumps(final_text_chunk, ensure_ascii=False)}\n\n"
                            final_chunk = {
                                "id": "chatcmpl-triune",
                                "object": "chat.completion.chunk",
                                "model": req.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": "cancelled" if result.get("cancelled") else "stop",
                                    }
                                ],
                                "telemetry": {
                                    "route": result["route"],
                                    "latency_ms": result["latency_ms"],
                                    "tokens_per_sec": result["tokens_per_sec"],
                                    "ttft_ms": result.get("ttft_ms"),
                                    "decode_tokens_per_sec": result.get("decode_tokens_per_sec"),
                                    "tokens_count": result["tokens_count"],
                                    "vram_gb": result["vram_gb"],
                                    "weights_loaded": result.get("weights_loaded", False),
                                    "checkpoint": result.get("checkpoint"),
                                    "active_model": pytorch_state.active_model_id,
                                    "device": str(pytorch_state.device),
                                    "device_name": pytorch_state.device_name,
                                    "token_logprobs": result.get("token_logprobs"),
                                },
                            }
                            yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
                            yield "data: [DONE]\n\n"
                            break
                finally:
                    if worker.is_alive():
                        cancel_event.set()

            return StreamingResponse(
                _stream_events(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            res = await asyncio.to_thread(_locked_generate)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

        return {
            "id": "chatcmpl-triune",
            "object": "chat.completion",
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": res["text"]},
                    "finish_reason": "cancelled" if res.get("cancelled") else "stop",
                }
            ],
            "telemetry": {
                "route": res["route"],
                "latency_ms": res["latency_ms"],
                "tokens_per_sec": res["tokens_per_sec"],
                "ttft_ms": res.get("ttft_ms"),
                "decode_tokens_per_sec": res.get("decode_tokens_per_sec"),
                "tokens_count": res["tokens_count"],
                "vram_gb": res["vram_gb"],
                "weights_loaded": res.get("weights_loaded", False),
                "checkpoint": res.get("checkpoint"),
                "active_model": pytorch_state.active_model_id,
                "device": str(pytorch_state.device),
                "device_name": pytorch_state.device_name,
                "token_logprobs": res.get("token_logprobs"),
            },
        }

    class AnthropicMessagesRequest(BaseModel):
        model: str = "lucid-local"
        messages: List[Dict[str, Any]]
        system: Optional[Any] = None
        max_tokens: int = 256
        temperature: float = 0.7
        top_p: float = 0.95
        top_k: int = 50
        repetition_penalty: float = 1.15
        stream: bool = False
        stop_sequences: Optional[List[str]] = None
        session_id: Optional[str] = None

    def _extract_anthropic_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text") or ""))
            return "".join(parts)
        return str(content or "")

    @router.post("/v1/messages")
    async def anthropic_messages(req: AnthropicMessagesRequest) -> Any:
        """Anthropic Messages API compatible endpoint (`/v1/messages`) for Claude Code & coding agents."""
        norm_messages: List[Dict[str, str]] = []
        if req.system:
            sys_txt = _extract_anthropic_text(req.system).strip()
            if sys_txt:
                norm_messages.append({"role": "system", "content": sys_txt})
        for m in req.messages:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user").strip().lower()
            text = _extract_anthropic_text(m.get("content"))
            if text:
                norm_messages.append({"role": role, "content": text})

        user_prompt = next((m["content"] for m in reversed(norm_messages) if m["role"] == "user"), "")
        if not user_prompt:
            raise HTTPException(status_code=400, detail="At least one non-empty user message is required.")

        if pytorch_state.is_training:
            raise HTTPException(
                status_code=409, detail="Pause training before starting local inference to avoid competing GPU work."
            )

        is_triune_model = bool(
            pytorch_state.model is None
            or hasattr(pytorch_state.model, "init_cache")
            or getattr(pytorch_state.model, "_is_triune", False)
        )
        tok_ref = getattr(pytorch_state, "tokenizer", None)
        prompt_is_formatted = False
        if (
            not is_triune_model
            and tok_ref is not None
            and hasattr(tok_ref, "apply_chat_template")
            and getattr(tok_ref, "chat_template", None)
        ):
            try:
                effective_prompt = tok_ref.apply_chat_template(
                    norm_messages, tokenize=False, add_generation_prompt=True
                )
                prompt_is_formatted = True
            except Exception:
                effective_prompt = user_prompt
        elif len(norm_messages) > 1:
            turns = [f"{m['role'].capitalize()}: {m['content'].strip()}" for m in norm_messages if m["content"].strip()]
            turns.append("Assistant:")
            effective_prompt = "\n".join(turns)
            prompt_is_formatted = True
        else:
            effective_prompt = user_prompt

        session_id = req.session_id
        cached_cache = None
        if session_id and is_triune_model:
            cached_session = srsm.get_session_cache(session_id, pytorch_state.device)
            if cached_session is not None:
                cached_cache, _cached_depth = cached_session
                effective_prompt = f"User: {user_prompt}\nAssistant:"
                prompt_is_formatted = True

        request_id = str(uuid.uuid4())
        msg_id = f"msg_{uuid.uuid4().hex[:20]}"
        cancel_event = serving_queue.register_request(request_id)

        def _locked_anthropic_gen(on_text=None) -> Dict[str, Any]:
            raw_lock_timeout = os.environ.get("LUCID_MACHINES_GENERATION_LOCK_TIMEOUT_SECONDS") or os.environ.get(
                "TRIUNE_GENERATION_LOCK_TIMEOUT_SECONDS", "120"
            )
            lock_timeout = max(5.0, float(raw_lock_timeout))
            if not serving_queue.acquire(timeout=lock_timeout):
                serving_queue.unregister_request(request_id)
                raise RuntimeError("The model serving queue is saturated. Please retry shortly.")
            try:
                if not pytorch_state.worker_lock.acquire(timeout=lock_timeout):
                    raise RuntimeError("The model engine is busy. Pause training or wait for the active generation.")
                try:
                    if pytorch_state.is_training:
                        raise RuntimeError("Training started while inference was being prepared; pause it and retry.")
                    pytorch_state.active_generation_cancel = cancel_event
                    try:
                        if getattr(pytorch_state, "active_runtime", "pytorch") == "ollama":
                            return pytorch_state.generate_ollama_text(
                                norm_messages,
                                max_new_tokens=req.max_tokens,
                                temperature=req.temperature,
                                cancel_event=cancel_event,
                                on_text=on_text,
                            )
                        res_ant = pytorch_state.generate_text(
                            effective_prompt,
                            max_new_tokens=req.max_tokens,
                            temperature=req.temperature,
                            cancel_event=cancel_event,
                            prompt_is_formatted=prompt_is_formatted,
                            on_text=on_text,
                            cache=cached_cache,
                            top_p=float(req.top_p),
                            top_k=int(req.top_k),
                            repetition_penalty=float(req.repetition_penalty),
                        )
                        if session_id and is_triune_model and res_ant.get("cache") is not None:
                            route_name = str(res_ant.get("route", "")).upper()
                            tier_code = 0 if "REFLEX" in route_name else (1 if "LIMBIC" in route_name else 2)
                            srsm.update_session_cache(session_id, res_ant["cache"], depth=tier_code)
                        return res_ant
                    finally:
                        if getattr(pytorch_state, "active_generation_cancel", None) is cancel_event:
                            pytorch_state.active_generation_cancel = None
                finally:
                    pytorch_state.worker_lock.release()
            finally:
                serving_queue.release()
                serving_queue.unregister_request(request_id)

        def _trim_stops(text: str) -> tuple[str, str]:
            stop_reason = "end_turn"
            for seq in req.stop_sequences or []:
                if seq and seq in text:
                    text = text.split(seq, 1)[0]
                    stop_reason = "stop_sequence"
                    break
            return text, stop_reason

        in_est = max(1, len(effective_prompt) // 4)

        if req.stream:
            loop = asyncio.get_running_loop()
            events: asyncio.Queue = asyncio.Queue(maxsize=32)

            def _pub(ev: Dict[str, Any]) -> None:
                try:
                    loop.call_soon_threadsafe(
                        lambda: events.put_nowait(ev) if not events.full() else None
                    )
                except RuntimeError:
                    pass

            def _worker() -> None:
                try:
                    result = _locked_anthropic_gen(lambda text, **kw: _pub({"type": "text", "text": text}))
                    _pub({"type": "done", "result": result})
                except Exception as exc:
                    _pub({"type": "error", "message": str(exc)})

            async def _sse():
                t = threading.Thread(target=_worker, name="lucid-anthropic-stream", daemon=True)
                t.start()
                prev = ""
                try:
                    start_ev = {
                        "type": "message_start",
                        "message": {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "model": req.model,
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {"input_tokens": in_est, "output_tokens": 0},
                        },
                    }
                    yield f"event: message_start\ndata: {json.dumps(start_ev, ensure_ascii=False)}\n\n"
                    yield (
                        "event: content_block_start\n"
                        f"data: {json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
                    )
                    while True:
                        try:
                            ev = await asyncio.wait_for(events.get(), timeout=15.0)
                        except asyncio.TimeoutError:
                            yield ": keep-alive\n\n"
                            continue
                        if ev["type"] == "text":
                            snap = str(ev["text"])
                            if snap.startswith(prev) and len(snap) > len(prev):
                                delta = snap[len(prev) :]
                                prev = snap
                                payload = {
                                    "type": "content_block_delta",
                                    "index": 0,
                                    "delta": {"type": "text_delta", "text": delta},
                                }
                                yield f"event: content_block_delta\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                        elif ev["type"] == "error":
                            yield f"event: error\ndata: {json.dumps({'type': 'error', 'error': {'type': 'api_error', 'message': ev['message']}})}\n\n"
                            break
                        else:
                            result = ev["result"]
                            final_text, stop_reason = _trim_stops(str(result.get("text", "")))
                            if final_text.startswith(prev) and len(final_text) > len(prev):
                                delta = final_text[len(prev) :]
                                payload = {
                                    "type": "content_block_delta",
                                    "index": 0,
                                    "delta": {"type": "text_delta", "text": delta},
                                }
                                yield f"event: content_block_delta\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                            out_toks = int(result.get("tokens_count") or max(1, len(final_text) // 4))
                            cache_read = int(result.get("prefix_cached_tokens") or 0)
                            delta_usage: Dict[str, int] = {"output_tokens": out_toks}
                            if cache_read > 0:
                                delta_usage["cache_read_input_tokens"] = cache_read
                            yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': 0})}\n\n"
                            yield (
                                "event: message_delta\n"
                                f"data: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': stop_reason, 'stop_sequence': None}, 'usage': delta_usage})}\n\n"
                            )
                            yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
                            break
                finally:
                    if t.is_alive():
                        cancel_event.set()

            return StreamingResponse(
                _sse(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            res = await asyncio.to_thread(_locked_anthropic_gen)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

        final_text, stop_reason = _trim_stops(str(res.get("text", "")))
        out_toks = int(res.get("tokens_count") or max(1, len(final_text) // 4))
        cache_read = int(res.get("prefix_cached_tokens") or 0)
        usage_out: Dict[str, int] = {"input_tokens": in_est, "output_tokens": out_toks}
        if cache_read > 0:
            usage_out["cache_read_input_tokens"] = cache_read
        return {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": req.model,
            "content": [{"type": "text", "text": final_text}],
            "stop_reason": "max_tokens" if out_toks >= req.max_tokens and stop_reason == "end_turn" else stop_reason,
            "stop_sequence": None,
            "usage": usage_out,
        }

    @router.post("/v1/chat/cancel")
    async def cancel_local_generation() -> Dict[str, Any]:
        """Request cooperative cancellation of the active local token-generation loop."""
        cancel_event = pytorch_state.active_generation_cancel
        if cancel_event is None:
            return {"status": "idle", "message": "No local generation is currently active."}
        cancel_event.set()
        return {"status": "cancelling", "message": "Local generation will stop after the current model step."}

    @router.post("/v1/finetune/start")
    async def start_finetune(req: FineTuneRequest) -> Any:
        """Initiate real LoRA fine-tuning task in the background."""
        if req.adapter_name:
            raw_aname = str(req.adapter_name).strip()
            if _has_traversal_syntax(raw_aname) or "/" in raw_aname or "\\" in raw_aname or ":" in raw_aname:
                return JSONResponse(
                    status_code=403,
                    content={
                        "status": "error",
                        "detail": "Security restriction: invalid adapter_name (path traversal is not permitted).",
                        "message": "Security restriction: invalid adapter_name (path traversal is not permitted).",
                    },
                )
        raw_dpath = str(req.dataset_path or "").strip()
        if raw_dpath and not _SAFE_HF_REPO_RE.fullmatch(raw_dpath):
            if _has_traversal_syntax(raw_dpath) or not _is_path_confined(
                Path(raw_dpath), _get_allowed_roots(("data", "datasets"), "ALLOWED_DATA_ROOTS")
            ):
                return JSONResponse(
                    status_code=403,
                    content={
                        "status": "error",
                        "detail": "Security restriction: dataset_path must reside inside data/ or datasets/.",
                        "message": "Security restriction: dataset_path must reside inside data/ or datasets/.",
                    },
                )
        if req.model_name_or_path:
            raw_mpath = str(req.model_name_or_path).strip()
            if _has_traversal_syntax(raw_mpath) or (
                not _SAFE_HF_REPO_RE.fullmatch(raw_mpath)
                and not _is_path_confined(
                    Path(raw_mpath),
                    _get_allowed_roots(
                        ("checkpoints", "checkpoints_full", "models", "exports", "outputs"), "ALLOWED_MODEL_ROOTS"
                    ),
                )
            ):
                return JSONResponse(
                    status_code=403,
                    content={
                        "status": "error",
                        "detail": "Security restriction: model_name_or_path is outside allowed model directories.",
                        "message": "Security restriction: model_name_or_path is outside allowed model directories.",
                    },
                )
        if finetune_state["is_running"]:
            return {"status": "already_running", "message": "A fine-tuning run is already active."}

        finetune_cancel_event.clear()
        finetune_state["is_running"] = True
        finetune_state["status"] = "running"
        finetune_state["error"] = None
        finetune_state["step"] = 0
        finetune_state["total_steps"] = 0
        finetune_state["loss"] = 0.0
        finetune_state["final_loss"] = None

        adapter_name = req.adapter_name or f"LoRA-r{req.lora_rank}-a{int(req.lora_alpha)}"
        safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", adapter_name.lower()).strip("._") or "lora_adapter"
        out_dir_path = (Path("checkpoints/adapters") / safe_name).resolve(strict=False)
        if not _is_path_confined(
            out_dir_path, _get_allowed_roots(("checkpoints", "checkpoints_full", "outputs"), "ALLOWED_MODEL_ROOTS")
        ):
            finetune_state["is_running"] = False
            finetune_state["status"] = "idle"
            return JSONResponse(
                status_code=403,
                content={
                    "status": "error",
                    "detail": "Security restriction: adapter output directory escapes checkpoints/.",
                    "message": "Security restriction: adapter output directory escapes checkpoints/.",
                },
            )
        out_dir = f"checkpoints/adapters/{safe_name}"

        pytorch_state.active_adapter = {
            "id": f"lora-r{req.lora_rank}",
            "name": adapter_name,
            "rank": req.lora_rank,
            "alpha": req.lora_alpha,
            "quantization": req.quantization,
            "dataset": req.dataset_path,
            "path": out_dir,
        }
        pytorch_state._save_persisted_session_state()

        async def _run_finetune_job():
            try:
                if req.model_name_or_path:
                    await asyncio.to_thread(
                        pytorch_state.load_hf_model,
                        req.model_name_or_path,
                        nvfp4=bool(req.nvfp4),
                        disk_stream=bool(req.disk_stream),
                    )
                else:
                    pytorch_state.lazy_init_model()
                if pytorch_state.tokenizer is None:
                    pytorch_state.load_tokenizer()
                # Detach any previous adapter first
                if getattr(pytorch_state, "active_finetuner", None) is not None:
                    pytorch_state.active_finetuner.detach_lora()
                    pytorch_state.active_finetuner = None

                LoRAConfig, TriuneFineTuner = _load_lora_classes()
                cfg = LoRAConfig(
                    rank=req.lora_rank,
                    alpha=req.lora_alpha,
                    quantization=req.quantization,
                    quantize_base=True if (req.nvfp4 or req.disk_stream) else None,
                )
                finetuner = TriuneFineTuner(
                    pytorch_state.model,
                    cfg,
                    tokenizer=pytorch_state.tokenizer,
                    model_name_or_path=getattr(pytorch_state, "active_model_id", None),
                )
                finetune_state["trainable_params"] = finetuner.count_trainable_parameters()

                dpath = req.dataset_path
                if not Path(dpath).is_file() and "/" not in str(dpath):
                    for cand in ("data/fineweb_sample.jsonl", "data/finetune.jsonl"):
                        if Path(cand).is_file():
                            dpath = cand
                            break

                is_hf_tok = getattr(pytorch_state.tokenizer, "hf", None) is not None
                effective_seq = req.seq_len if req.seq_len is not None else (512 if is_hf_tok else 64)

                def _on_step(cur_step: int, total_s: int, cur_loss: float, lm_loss_val: float):
                    finetune_state["step"] = cur_step
                    finetune_state["total_steps"] = total_s
                    finetune_state["loss"] = round(cur_loss, 4)

                res = await asyncio.to_thread(
                    finetuner.fit,
                    dataset_path=dpath,
                    output_dir=out_dir,
                    epochs=req.epochs,
                    batch_size=req.batch_size,
                    seq_len=effective_seq,
                    lr=req.lr,
                    max_steps=req.max_steps,
                    on_step=_on_step,
                    cancel_event=finetune_cancel_event,
                    tokenizer=pytorch_state.tokenizer,
                    max_samples=req.max_samples,
                    grad_accum_steps=req.grad_accum_steps,
                    stream_layers=req.stream_layers,
                )

                if finetune_cancel_event.is_set():
                    finetune_state["status"] = "cancelled"
                    finetuner.detach_lora()
                    pytorch_state.active_finetuner = None
                    pytorch_state.active_adapter = None
                    pytorch_state._save_persisted_session_state()
                    pytorch_state.logs.insert(0, "[LORA] Fine-tuning run cancelled by user.")
                else:
                    finetune_state["status"] = "completed"
                    finetune_state["final_loss"] = res.get("final_loss", 0.0)
                    finetune_state["output_dir"] = res.get("output_dir", out_dir)
                    finetune_state["step"] = res.get("total_steps", finetune_state["step"])
                    pytorch_state.active_finetuner = finetuner
                    if pytorch_state.active_adapter:
                        pytorch_state.active_adapter["path"] = finetune_state["output_dir"]
                        pytorch_state._save_persisted_session_state()
                    pytorch_state.logs.insert(
                        0,
                        f"[LORA] Fine-tuning finished! Final Loss: {finetune_state['final_loss']} -> {finetune_state['output_dir']}",
                    )
            except Exception as exc:
                finetune_state["status"] = "failed"
                finetune_state["error"] = str(exc)
                if getattr(pytorch_state, "active_finetuner", None) is not None:
                    try:
                        pytorch_state.active_finetuner.detach_lora()
                    except Exception:
                        pass
                    pytorch_state.active_finetuner = None
            finally:
                finetune_state["is_running"] = False

        asyncio.create_task(_run_finetune_job())
        return {
            "status": "started",
            "active_adapter": pytorch_state.active_adapter,
            "message": f"LoRA fine-tuning initiated for {req.epochs} epochs.",
        }

    @router.post("/v1/finetune/cancel")
    async def cancel_finetune() -> Dict[str, Any]:
        """Cancel active fine-tuning run gracefully."""
        if not finetune_state["is_running"]:
            return {"status": "idle", "message": "No fine-tuning run is active."}
        finetune_cancel_event.set()
        return {"status": "cancelling", "message": "Fine-tuning cancellation requested."}

    @router.get("/v1/finetune/status")
    async def get_finetune_status() -> Dict[str, Any]:
        """Return live LoRA fine-tuning progress and status."""
        return {**finetune_state, "active_adapter": getattr(pytorch_state, "active_adapter", None)}

    class AdapterActionRequest(BaseModel):
        action: str = "attach"
        id: Optional[str] = None
        name: Optional[str] = None
        path: Optional[str] = None
        rank: int = 16
        alpha: float = 32.0
        quantization: str = "4-bit NVFP4"

    @router.post("/v1/finetune/adapter")
    async def configure_active_adapter(req: AdapterActionRequest) -> Dict[str, Any]:
        """Attach or detach a LoRA/QLoRA adapter on the live engine state."""
        if req.action.lower() == "detach":
            prev = pytorch_state.active_adapter
            pytorch_state.active_adapter = None
            if getattr(pytorch_state, "active_finetuner", None) is not None:
                try:
                    pytorch_state.active_finetuner.detach_lora()
                except Exception:
                    pass
                pytorch_state.active_finetuner = None
            pytorch_state._save_persisted_session_state()
            msg = f"[LORA] Detached adapter {(prev or {}).get('name', '')}."
            pytorch_state.logs.insert(0, msg)
            return {"status": "success", "action": "detached", "active_adapter": None, "message": msg}

        # Detach previous adapter first to avoid nested wrapping
        if getattr(pytorch_state, "active_finetuner", None) is not None:
            try:
                pytorch_state.active_finetuner.detach_lora()
            except Exception:
                pass
            pytorch_state.active_finetuner = None

        pytorch_state.lazy_init_model()
        explicit_path = req.path
        adapter_path = explicit_path or "checkpoints/lora_adapter"
        if _has_traversal_syntax(adapter_path) or not _is_path_confined(
            Path(adapter_path),
            _get_allowed_roots(
                ("checkpoints", "checkpoints_full", "models", "exports", "outputs"), "ALLOWED_MODEL_ROOTS"
            ),
        ):
            return JSONResponse(
                status_code=403,
                content={
                    "status": "error",
                    "detail": "Security restriction: adapter path is outside allowed checkpoint directories.",
                    "message": "Security restriction: adapter path is outside allowed checkpoint directories.",
                },
            )
        p_cfg = Path(adapter_path)
        LoRAConfig, TriuneFineTuner = _load_lora_classes()
        if explicit_path and not p_cfg.exists():
            return JSONResponse(
                status_code=404,
                content={
                    "status": "error",
                    "detail": f"Adapter path does not exist: {explicit_path}",
                    "message": f"Adapter path does not exist: {explicit_path}",
                },
            )
        if p_cfg.exists() and (
            (p_cfg.is_dir() and (p_cfg / "adapter_config.json").is_file())
            or (p_cfg.is_file() and (p_cfg.parent / "adapter_config.json").is_file())
        ):
            cfg = LoRAConfig.from_pretrained(adapter_path)
            rank_val = cfg.rank
            alpha_val = cfg.alpha
            quant_val = cfg.quantization
        else:
            rank_val = req.rank
            alpha_val = req.alpha
            quant_val = req.quantization
            cfg = LoRAConfig(rank=rank_val, alpha=alpha_val, quantization=quant_val)

        finetuner = TriuneFineTuner(pytorch_state.model, cfg)
        loaded = False
        if p_cfg.exists():
            try:
                finetuner.load_adapter(adapter_path)
                loaded = True
            except Exception as e:
                try:
                    finetuner.detach_lora()
                except Exception:
                    pass
                return JSONResponse(
                    status_code=400,
                    content={
                        "status": "error",
                        "detail": f"Failed to load adapter weights from {adapter_path}: {e}",
                        "message": f"Failed to load adapter weights from {adapter_path}: {e}",
                    },
                )
        else:
            # Explicit fresh in-memory LoRA attachment when no adapter path is supplied
            finetuner.attach_lora()

        pytorch_state.active_finetuner = finetuner
        adapter_info = {
            "id": req.id or f"lora-r{rank_val}",
            "name": req.name or f"LoRA Adapter (r={rank_val}, α={alpha_val})",
            "path": str(adapter_path).replace("\\", "/"),
            "rank": rank_val,
            "alpha": alpha_val,
            "quantization": quant_val,
            "loaded_from_disk": loaded,
        }
        pytorch_state.active_adapter = adapter_info
        pytorch_state._save_persisted_session_state()
        msg = f"[LORA] Attached adapter {adapter_info['name']} ({adapter_info['quantization']})."
        pytorch_state.logs.insert(0, msg)
        return {"status": "success", "action": "attached", "active_adapter": adapter_info, "message": msg}

    @router.post("/v1/finetune/merge")
    async def merge_active_adapter() -> Dict[str, Any]:
        """Merge active LoRA adapter weights permanently into the base model."""
        if (
            getattr(pytorch_state, "active_finetuner", None) is None
            or getattr(pytorch_state, "active_adapter", None) is None
        ):
            return {"status": "error", "message": "No active LoRA adapter is currently attached to merge."}

        adapter_name = pytorch_state.active_adapter.get("name", "LoRA")
        pytorch_state.active_finetuner.merge_and_unload()
        pytorch_state.active_finetuner = None
        pytorch_state.active_adapter = None
        pytorch_state.weights_loaded = True
        pytorch_state._save_persisted_session_state()

        msg = f"[LORA] Merged adapter '{adapter_name}' permanently into base model weights."
        pytorch_state.logs.insert(0, msg)
        return {"status": "success", "message": msg}

    @router.get("/v1/finetune/adapters")
    async def list_available_adapters() -> Dict[str, Any]:
        """List all discovered LoRA/QLoRA adapters on disk."""
        from lucid_machines.trainer.finetune import list_adapters

        raw_adapters = list_adapters()
        for ad in raw_adapters:
            ad["is_active"] = bool(
                pytorch_state.active_adapter is not None
                and (
                    pytorch_state.active_adapter.get("path") == ad["path"]
                    or pytorch_state.active_adapter.get("name") == ad["name"]
                )
            )
        return {"adapters": raw_adapters, "active_adapter": getattr(pytorch_state, "active_adapter", None)}

    @router.post("/v1/finetune/export")
    async def export_adapter(req: AdapterExportRequest) -> Any:
        """Export an adapter as a standalone SafeTensors, PyTorch (.pt), or PEFT directory package."""
        from lucid_machines.trainer.finetune import export_adapter as do_export_adapter

        for candidate_name in (req.adapter_name, req.export_name):
            if candidate_name is not None:
                c_str = str(candidate_name).strip()
                if not c_str or _has_traversal_syntax(c_str) or not _SAFE_EXPORT_ID_RE.fullmatch(c_str):
                    return JSONResponse(
                        status_code=403,
                        content={
                            "status": "error",
                            "detail": "Security restriction: invalid adapter/export identifier.",
                            "message": "Security restriction: invalid adapter/export identifier.",
                        },
                    )

        target_path = (
            req.adapter_path
            or (f"checkpoints/adapters/{req.adapter_name}" if req.adapter_name else None)
            or (pytorch_state.active_adapter.get("path") if pytorch_state.active_adapter else None)
        )
        if not target_path:
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "detail": "No adapter path specified or active.",
                    "message": "No adapter path specified or active.",
                },
            )
        if _has_traversal_syntax(str(target_path)) or not _is_path_confined(
            Path(target_path),
            _get_allowed_roots(
                ("checkpoints", "checkpoints_full", "exports", "models", "outputs"), "ALLOWED_MODEL_ROOTS"
            ),
        ):
            return JSONResponse(
                status_code=403,
                content={
                    "status": "error",
                    "detail": "Security restriction: adapter path is outside allowed workspace directories.",
                    "message": "Security restriction: adapter path is outside allowed workspace directories.",
                },
            )
        if not Path(target_path).exists():
            return JSONResponse(
                status_code=404,
                content={
                    "status": "error",
                    "detail": f"Adapter path does not exist: {target_path}",
                    "message": f"Adapter path does not exist: {target_path}",
                },
            )
        try:
            out_name = (req.export_name or req.adapter_name or "lora_adapter").strip()
            fmt_clean = re.sub(r"[^a-zA-Z0-9]", "", str(req.format or "safetensors").lower()) or "safetensors"
            if fmt_clean not in {"safetensors", "pt", "peft"}:
                return JSONResponse(
                    status_code=400,
                    content={
                        "status": "error",
                        "detail": (
                            f"Unsupported adapter export format '{req.format}'. "
                            "Supported formats: safetensors, pt, peft. (GGUF adapter export is not yet supported.)"
                        ),
                        "message": (
                            f"Unsupported adapter export format '{req.format}'. "
                            "Supported formats: safetensors, pt, peft. (GGUF adapter export is not yet supported.)"
                        ),
                    },
                )
            dest = Path("exports") / (f"{out_name}_peft" if fmt_clean == "peft" else f"{out_name}.{fmt_clean}")
            if not _is_path_confined(dest, _get_allowed_roots(("exports", "outputs"), "ALLOWED_EXPORT_ROOTS")):
                return JSONResponse(
                    status_code=403,
                    content={
                        "status": "error",
                        "detail": "Security restriction: export destination escapes exports/ directory.",
                        "message": "Security restriction: export destination escapes exports/ directory.",
                    },
                )
            exported = do_export_adapter(target_path, dest, fmt=fmt_clean)
            sz_bytes = (
                sum(f.stat().st_size for f in exported.rglob("*") if f.is_file())
                if exported.is_dir()
                else exported.stat().st_size
            )
            return {
                "status": "success",
                "format": fmt_clean,
                "export_path": str(exported).replace("\\", "/"),
                "size_mb": round(sz_bytes / (1024 * 1024), 2),
                "message": f"Adapter exported successfully to {exported}.",
            }
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"status": "error", "detail": str(exc), "message": str(exc)})
        except Exception as exc:
            return {"status": "error", "message": str(exc)}

    @router.post("/v1/dag/execute")
    async def execute_dag(req: DAGExecuteRequest) -> Dict[str, Any]:
        """Queue and execute one graph at a time against the shared model/training state."""
        if dag_engine is None:
            return {
                "status": "needs_torch",
                "message": "DAG execution engine requires PyTorch. Run install.bat or launch with WSL2.",
            }
        run_id = (req.run_id or uuid.uuid4().hex).strip()[:80]
        queue_started = time.perf_counter()
        with dag_queue_guard:
            dag_queue_state["waiting"] += 1
            queue_position = dag_queue_state["waiting"] + (1 if dag_queue_state["active_run_id"] else 0)
        await telemetry_manager.broadcast(
            {
                "type": "dag_event",
                "data": {
                    "event": "run_queued",
                    "run_id": run_id,
                    "queue_position": queue_position,
                    "timestamp": time.time(),
                },
            }
        )
        acquired = False
        try:
            graph_json = {"nodes": req.nodes, "edges": req.edges}
            loop = asyncio.get_running_loop()
            async with dag_execution_lock:
                acquired = True
                queue_wait_ms = round((time.perf_counter() - queue_started) * 1000, 1)
                with dag_queue_guard:
                    dag_queue_state["waiting"] = max(0, dag_queue_state["waiting"] - 1)
                    dag_queue_state["active_run_id"] = run_id

                await telemetry_manager.broadcast(
                    {
                        "type": "dag_event",
                        "data": {
                            "event": "run_started",
                            "run_id": run_id,
                            "queue_wait_ms": queue_wait_ms,
                            "timestamp": time.time(),
                        },
                    }
                )

                def _on_dag_event(event_data: Dict[str, Any]):
                    try:
                        asyncio.run_coroutine_threadsafe(
                            telemetry_manager.broadcast(
                                {
                                    "type": "dag_event",
                                    "data": {**event_data, "run_id": run_id},
                                }
                            ),
                            loop,
                        )
                    except Exception:
                        pass

                dag_engine.register_event_callback(_on_dag_event)
                try:
                    execution_task = asyncio.create_task(
                        asyncio.to_thread(
                            dag_engine.execute_graph,
                            graph_json,
                            initial_context={"_runtime_training_state": pytorch_state},
                        )
                    )
                    try:
                        res = await asyncio.shield(execution_task)
                    except asyncio.CancelledError:
                        await asyncio.shield(execution_task)
                        raise
                finally:
                    dag_engine.unregister_event_callback(_on_dag_event)

                result = {
                    "status": res.get("status", "success"),
                    "results": res.get("results", {}),
                    "context": res.get("context", {}),
                    "error": res.get("error"),
                    "failed_node": res.get("failed_node"),
                    "specification_nodes": res.get("specification_nodes", []),
                    "run_id": run_id,
                    "queue_wait_ms": queue_wait_ms,
                }
                node_meta = {str(n.get("id")): n for n in (req.nodes or []) if isinstance(n, dict) and n.get("id")}
                traces = []
                for nid, nres in (result["results"] or {}).items():
                    meta = node_meta.get(str(nid), {})
                    out_obj = nres.get("output") if isinstance(nres, dict) else {}
                    traces.append(
                        {
                            "node_id": nid,
                            "title": meta.get("title", nid),
                            "type": meta.get("type", "Node"),
                            "status": nres.get("status", "completed") if isinstance(nres, dict) else "completed",
                            "elapsed_ms": round(float(nres.get("elapsed_sec", 0.0) or 0.0) * 1000.0, 2)
                            if isinstance(nres, dict)
                            else 0.0,
                            "error": nres.get("error") if isinstance(nres, dict) else None,
                            "output_keys": sorted(list(out_obj.keys()))[:12] if isinstance(out_obj, dict) else [],
                        }
                    )
                _record_run_history(
                    "dag_run_history",
                    {
                        "run_id": run_id,
                        "timestamp": time.time(),
                        "status": result["status"],
                        "queue_wait_ms": queue_wait_ms,
                        "node_count": len(req.nodes or []),
                        "edge_count": len(req.edges or []),
                        "nodes": req.nodes,
                        "edges": req.edges,
                        "traces": traces,
                        "error": result.get("error"),
                    },
                )
                await telemetry_manager.broadcast(
                    {
                        "type": "dag_event",
                        "data": {
                            "event": "run_finished",
                            "run_id": run_id,
                            "status": result["status"],
                            "timestamp": time.time(),
                        },
                    }
                )
                return result
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "results": {},
                "run_id": run_id,
            }
        finally:
            with dag_queue_guard:
                if acquired:
                    if dag_queue_state["active_run_id"] == run_id:
                        dag_queue_state["active_run_id"] = None
                else:
                    dag_queue_state["waiting"] = max(0, dag_queue_state["waiting"] - 1)

    @router.get("/v1/dag/queue")
    async def get_dag_queue() -> Dict[str, Any]:
        """Expose current graph execution and queue counts for Studio status UI/API clients."""
        with dag_queue_guard:
            return {
                "active_run_id": dag_queue_state["active_run_id"],
                "waiting": dag_queue_state["waiting"],
                "capacity": 1,
            }

    @router.post("/v1/dag/compile_to_training")
    @router.post("/v1/model/compile_dag")
    async def compile_dag_to_training(req: DAGExecuteRequest) -> Dict[str, Any]:
        """Compile visual DAG node graph into live PyTorch engine training configuration."""
        nodes = req.nodes
        applied: Dict[str, Any] = {}

        for n in nodes:
            ntype = n.get("type", "")
            title = n.get("title", n.get("name", ""))
            cfg = n.get("config", {})
            params = n.get("params", {})
            details = n.get("details", "")

            def get_val(*keys, default=None):
                for key in keys:
                    if key in cfg:
                        c = cfg[key]
                        return c.get("value", c) if isinstance(c, dict) else c
                    if key in params:
                        return params[key]
                    if details:
                        for raw_line in str(details).splitlines():
                            line = raw_line.strip()
                            for sep in ("=", ":"):
                                prefix = f"{key}{sep}"
                                prefix_space = f"{key} {sep}"
                                if line.startswith(prefix) or line.startswith(prefix_space):
                                    v_str = line.split(sep, 1)[1].strip()
                                    try:
                                        return json.loads(
                                            v_str.lower() if v_str.lower() in ("true", "false") else v_str
                                        )
                                    except Exception:
                                        return v_str
                return default

            # 0. Model Architecture Reconfiguration (TriuneTransformer / Model)
            if ntype in ("Model", "TriuneTransformer") or any(
                k in title for k in ("Transformer", "Triune", "Architecture", "Model")
            ):
                layers = get_val("num_layers", "layers")
                hidden_dim = get_val("hidden_dim", "hiddenDim", "dim")
                heads = get_val("heads", "num_heads")
                head_dim = get_val("head_dim", "headDim")
                experts = get_val("experts_routed", "num_experts", "experts")
                preset_id = get_val("preset_id", "preset", "model_preset")
                d_mode = get_val("depth_mode", "depth")
                b_weight = get_val("balance_loss_weight", "balance_weight")
                prec_val = get_val("precision", "dtype")
                fp8_val = get_val("use_fp8")
                fp4_val = get_val("use_fp4")

                reconfig_kwargs = {}
                if layers is not None:
                    reconfig_kwargs["num_layers"] = int(layers)
                if hidden_dim is not None:
                    reconfig_kwargs["hidden_dim"] = int(hidden_dim)
                if heads is not None:
                    reconfig_kwargs["num_heads"] = int(heads)
                if head_dim is not None:
                    reconfig_kwargs["head_dim"] = int(head_dim)
                if experts is not None:
                    reconfig_kwargs["num_experts"] = int(experts)
                if d_mode:
                    reconfig_kwargs["depth_mode"] = str(d_mode).lower()
                if b_weight is not None:
                    reconfig_kwargs["balance_loss_weight"] = float(b_weight)
                if prec_val:
                    reconfig_kwargs["precision"] = str(prec_val).lower()
                if fp8_val is not None:
                    reconfig_kwargs["use_fp8"] = bool(fp8_val)
                if fp4_val is not None:
                    reconfig_kwargs["use_fp4"] = bool(fp4_val)

                if preset_id or reconfig_kwargs:
                    arch = pytorch_state.reconfigure_architecture(preset_id=preset_id, **reconfig_kwargs)
                    applied["model_architecture"] = arch

            # 0b. Precision / Quantization Nodes (FP8Linear / NF4Quantizer)
            if ntype in ("Precision", "FP8Linear", "NF4Quantizer") or any(
                k in title for k in ("FP8", "NF4", "Quantiz")
            ):
                raw_dtype = str(get_val("dtype", "precision", "quant_type", default="fp8")).lower()
                if "fp8" in raw_dtype or "e4m3" in raw_dtype or "e5m2" in raw_dtype or "8" in raw_dtype:
                    mapped_prec = "fp8"
                elif "fp4" in raw_dtype or "nf4" in raw_dtype or "int4" in raw_dtype or "4" in raw_dtype:
                    mapped_prec = "fp4"
                elif "32" in raw_dtype:
                    mapped_prec = "fp32"
                else:
                    mapped_prec = "bf16"
                if getattr(pytorch_state, "precision", "bf16") != mapped_prec:
                    cur_arch = getattr(pytorch_state, "architecture_spec", {}) or {}
                    arch = pytorch_state.reconfigure_architecture(
                        preset_id=getattr(pytorch_state, "active_model_id", "triune-small"),
                        num_layers=cur_arch.get("num_layers"),
                        hidden_dim=cur_arch.get("hidden_dim"),
                        num_heads=cur_arch.get("num_heads"),
                        head_dim=cur_arch.get("head_dim"),
                        num_experts=cur_arch.get("num_experts"),
                        precision=mapped_prec,
                        batch_size=pytorch_state.batch_size,
                        seq_len=pytorch_state.seq_len,
                        depth_mode=pytorch_state.depth_mode,
                    )
                    applied["model_architecture"] = arch
                pytorch_state.precision = mapped_prec
                applied["precision"] = mapped_prec

            # 1. Dataset Streaming (only streamer/dataset nodes, not Token IDs or DataLoader)
            is_streamer_node = (
                ntype in ("Dataset", "HuggingFaceStreamer", "HFRestStreamReader")
                or any(k in title for k in ("Streamer", "Dataset", "Reader"))
                or (ntype == "Data" and "Token" not in title and "DataLoader" not in title)
            )
            if is_streamer_node:
                ds_name = get_val("dataset_name", "dataset", "dataset_path", "hf_dataset")
                if ds_name:
                    split = get_val("split", "hf_split", default="train")
                    config_name = get_val("config", "dataset_config", "hf_config")
                    col = get_val("text_column", "column", "hf_text_column", default="text")
                    pytorch_state.dataset_name = ds_name
                    pytorch_state.hf_dataset_name = ds_name
                    pytorch_state.hf_split = split
                    pytorch_state.hf_config = config_name
                    pytorch_state.hf_text_column = col
                    try:
                        res = pytorch_state.connect_hf_stream(ds_name, config=config_name, split=split, text_column=col)
                        applied["dataset"] = {
                            "name": ds_name,
                            "split": split,
                            "config": config_name,
                            "text_column": res.get("text_column", col),
                            "buffered_chunks": res.get("buffered_chunks", 0),
                        }
                    except Exception as err:
                        applied["dataset"] = {
                            "name": ds_name,
                            "split": split,
                            "config": config_name,
                            "text_column": col,
                        }
                        applied["dataset_error"] = str(err)

            # 2. DataLoader & Batch Size
            if ntype in ("DataLoader", "CyclingDataLoader", "Data") or "DataLoader" in title:
                b_size = get_val("batch_size", "batchSize", "micro_batch_size")
                if b_size is not None:
                    pytorch_state.batch_size = max(1, int(b_size))
                    applied["batch_size"] = pytorch_state.batch_size
                s_len = get_val("seq_len", "seqLength", "max_seq_len", "sequence_length")
                if s_len is not None:
                    pytorch_state.seq_len = max(8, int(s_len))
                    applied["seq_len"] = pytorch_state.seq_len

            # 3. Router & Depth Supervision Mode
            if (
                ntype
                in ("ExitRouter", "DepthRouter", "HierarchicalDepthRouter", "Model", "JointExitLoss", "RouterZLoss")
                or "Router" in title
                or "Loss" in title
            ):
                d_mode = get_val("depth_mode", "mode", "depth")
                if d_mode and str(d_mode).lower() in ("cortex", "joint", "dynamic"):
                    pytorch_state.depth_mode = str(d_mode).lower()
                    applied["depth_mode"] = pytorch_state.depth_mode
                b_weight = get_val("balance_loss_weight", "balance_weight", "z_loss_weight")
                if b_weight is not None:
                    pytorch_state.balance_loss_weight = float(b_weight)
                    applied["balance_loss_weight"] = pytorch_state.balance_loss_weight
                r_temp = get_val("temperature", "router_temperature", "temp")
                if r_temp is not None:
                    r_temp_val = float(r_temp)
                    pytorch_state.router_temp = r_temp_val
                    if (
                        pytorch_state.model is not None
                        and hasattr(pytorch_state.model, "router")
                        and pytorch_state.model.router is not None
                    ):
                        pytorch_state.model.router.temperature = r_temp_val
                    applied["temperature"] = r_temp_val

            # 4. Optimizer & Hyperparameters
            if (
                ntype in ("Optimizer", "OptimizerGroup", "CentroidSteerOptimizer", "MuonOptimizer", "AdamWOptimizer")
                or "Optimizer" in title
            ):
                lr = get_val("lr", "learning_rate", "peak_lr")
                if lr is not None:
                    lr_val = float(lr)
                    pytorch_state.current_lr = lr_val
                    pytorch_state.lr_peak = lr_val
                    if pytorch_state.optimizer is not None:
                        if hasattr(pytorch_state.optimizer, "set_lr"):
                            pytorch_state.optimizer.set_lr(lr_val)
                        elif hasattr(pytorch_state.optimizer, "param_groups"):
                            for g in pytorch_state.optimizer.param_groups:
                                g["lr"] = lr_val
                    applied["lr"] = lr_val

                m_lr = get_val("muon_lr", "muon_learning_rate")
                if m_lr is not None:
                    m_lr_val = float(m_lr)
                    pytorch_state.muon_lr = m_lr_val
                    if (
                        pytorch_state.optimizer is not None
                        and hasattr(pytorch_state.optimizer, "muon_optimizer")
                        and pytorch_state.optimizer.muon_optimizer
                    ):
                        pytorch_state.optimizer.muon_optimizer.lr = m_lr_val
                        if hasattr(pytorch_state.optimizer.muon_optimizer, "param_groups"):
                            for g in pytorch_state.optimizer.muon_optimizer.param_groups:
                                g["lr"] = m_lr_val
                    applied["muon_lr"] = m_lr_val

                s_scale = get_val("steer_scale", "centroid_scale", "steer")
                if s_scale is not None:
                    s_scale_val = float(s_scale)
                    pytorch_state.steer_scale = s_scale_val
                    if pytorch_state.optimizer is not None and hasattr(pytorch_state.optimizer, "steer_scale"):
                        pytorch_state.optimizer.steer_scale = s_scale_val
                    applied["steer_scale"] = s_scale_val

                c_lr = get_val("centroid_lr", "expert_lr", "galore_lr")
                if c_lr is not None:
                    c_lr_val = float(c_lr)
                    pytorch_state.centroid_lr = c_lr_val
                    if pytorch_state.optimizer is not None:
                        if hasattr(pytorch_state.optimizer, "expert_lr"):
                            pytorch_state.optimizer.expert_lr = c_lr_val
                        elif hasattr(pytorch_state.optimizer, "centroid_lr"):
                            pytorch_state.optimizer.centroid_lr = c_lr_val
                    applied["centroid_lr"] = c_lr_val

                mom = get_val("momentum", "muon_momentum")
                if mom is not None:
                    mom_val = float(mom)
                    pytorch_state.momentum = mom_val
                    if (
                        pytorch_state.optimizer is not None
                        and hasattr(pytorch_state.optimizer, "muon_optimizer")
                        and pytorch_state.optimizer.muon_optimizer
                    ):
                        pytorch_state.optimizer.muon_optimizer.momentum = mom_val
                        if hasattr(pytorch_state.optimizer.muon_optimizer, "param_groups"):
                            for g in pytorch_state.optimizer.muon_optimizer.param_groups:
                                g["momentum"] = mom_val
                    applied["momentum"] = mom_val

            # 5. Gradient Accumulation & Layer Streaming
            if ntype in ("Runtime", "GradientAccumulator") or "Accumulat" in title:
                ga = get_val("grad_accum_steps", "grad_accum", "accumulation_steps")
                if ga is not None:
                    pytorch_state.grad_accum_steps = max(1, int(ga))
                    applied["grad_accum_steps"] = pytorch_state.grad_accum_steps

            if ntype in ("LayerStreamer", "Streaming") or ("Streamer" in title and not is_streamer_node):
                gl = get_val("gpu_layers", "prefetch_count")
                if gl is not None:
                    total_l = int(getattr(pytorch_state, "architecture_spec", {}).get("num_layers", 6) or 6)
                    pytorch_state.gpu_layers = max(0, min(total_l, int(gl)))
                    pytorch_state.gpu_offload_pct = int(round((pytorch_state.gpu_layers / max(1, total_l)) * 100))
                    applied["gpu_layers"] = pytorch_state.gpu_layers
                    applied["gpu_offload_pct"] = pytorch_state.gpu_offload_pct

            # 6. LoRA / QLoRA Adapter Node
            if ntype in ("Adapter", "LoRAAdapter") or "LoRA" in title:
                rank_val = int(get_val("rank", "lora_rank", default=16))
                alpha_val = float(get_val("alpha", "lora_alpha", default=32.0))
                quant_val = str(get_val("quantization", default="4-bit NVFP4"))
                pytorch_state.active_adapter = {
                    "id": f"lora-r{rank_val}",
                    "name": f"LoRA Adapter (r={rank_val}, α={alpha_val})",
                    "path": "checkpoints/lora_adapter",
                    "rank": rank_val,
                    "alpha": alpha_val,
                    "quantization": quant_val,
                }
                applied["active_adapter"] = pytorch_state.active_adapter

        pytorch_state._save_persisted_session_state()

        return {
            "status": "success",
            "applied_config": applied,
            "applied_count": len(applied),
            "active_model": getattr(pytorch_state, "active_model_id", "triune-small"),
            "architecture": getattr(pytorch_state, "architecture_spec", {}),
            "active_adapter": getattr(pytorch_state, "active_adapter", None),
            "profile": _compute_hardware_profile(),
            "training_config": {
                "batch_size": pytorch_state.batch_size,
                "seq_len": pytorch_state.seq_len,
                "grad_accum_steps": pytorch_state.grad_accum_steps,
                "depth_mode": pytorch_state.depth_mode,
                "current_lr": pytorch_state.current_lr,
                "lr_peak": pytorch_state.lr_peak,
                "warmup_steps": pytorch_state.warmup_steps,
                "precision": getattr(pytorch_state, "precision", "bf16"),
                "gpu_layers": getattr(
                    pytorch_state, "gpu_layers", getattr(pytorch_state, "architecture_spec", {}).get("num_layers", 8)
                ),
                "gpu_offload_pct": getattr(pytorch_state, "gpu_offload_pct", 100),
            },
            "current_engine_state": {
                "step": pytorch_state.step,
                "dataset_name": pytorch_state.dataset_name,
                "is_streaming": pytorch_state.is_streaming_hf,
                "batch_size": pytorch_state.batch_size,
                "seq_len": pytorch_state.seq_len,
                "depth_mode": pytorch_state.depth_mode,
                "balance_loss_weight": getattr(pytorch_state, "balance_loss_weight", 0.3),
                "lr": pytorch_state.current_lr,
                "muon_lr": getattr(
                    getattr(pytorch_state.optimizer, "muon_optimizer", None),
                    "lr",
                    getattr(pytorch_state, "muon_lr", 0.02),
                ),
                "steer_scale": getattr(
                    pytorch_state.optimizer, "steer_scale", getattr(pytorch_state, "steer_scale", 0.2)
                ),
                "centroid_lr": getattr(
                    pytorch_state.optimizer,
                    "expert_lr",
                    getattr(pytorch_state, "centroid_lr", pytorch_state.current_lr),
                ),
                "grad_accum_steps": pytorch_state.grad_accum_steps,
                "precision": getattr(pytorch_state, "precision", "bf16"),
                "active_adapter": getattr(pytorch_state, "active_adapter", None),
            },
            "message": f"Successfully compiled DAG and applied {len(applied)} live parameters to PyTorch engine.",
        }

    @router.post("/v1/dag/execute_node")
    async def execute_dag_node(req: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a single DAG node in isolation with immediate response."""
        if dag_engine is None:
            return {"status": "needs_torch", "message": "DAG execution engine requires PyTorch."}
        run_id = str(req.get("run_id") or uuid.uuid4().hex)[:80]
        try:
            node = req.get("node", req)
            context = req.get("context", {})
            if not isinstance(context, dict):
                raise HTTPException(status_code=400, detail="Node execution context must be a JSON object.")
            context.setdefault("_runtime_training_state", pytorch_state)
            loop = asyncio.get_running_loop()

            def _on_dag_event(event_data: Dict[str, Any]):
                try:
                    asyncio.run_coroutine_threadsafe(
                        telemetry_manager.broadcast({"type": "dag_event", "data": {**event_data, "run_id": run_id}}),
                        loop,
                    )
                except Exception:
                    pass

            async with dag_execution_lock:
                dag_engine.register_event_callback(_on_dag_event)
                try:
                    execution_task = asyncio.create_task(
                        asyncio.to_thread(dag_engine.execute_single_node, node, context)
                    )
                    try:
                        res = await asyncio.shield(execution_task)
                    except asyncio.CancelledError:
                        await asyncio.shield(execution_task)
                        raise
                finally:
                    dag_engine.unregister_event_callback(_on_dag_event)
                return {**res, "run_id": run_id}
        except Exception as e:
            return {"status": "failed", "error": str(e)}

    @router.post("/v1/models/unload")
    async def unload_model_endpoint() -> Dict[str, Any]:
        """Eject the active local model without modifying checkpoint files."""
        def unload() -> Dict[str, Any]:
            if not pytorch_state.worker_lock.acquire(blocking=False):
                raise HTTPException(status_code=409, detail="Wait for the current model operation to finish.")
            try:
                if pytorch_state.is_training or pytorch_state.active_generation_cancel is not None:
                    raise HTTPException(status_code=409, detail="Pause training or stop generation before ejecting.")
                if pytorch_state.active_runtime == "ollama" and pytorch_state.ollama_model_tag:
                    from lucid_machines.runtime.model_scanner import unload_ollama_model

                    try:
                        unload_ollama_model(pytorch_state.ollama_model_tag)
                    except Exception as exc:
                        raise HTTPException(status_code=502, detail="Ollama did not confirm model unload.") from exc
                pytorch_state._release_active_model_vram()
                srsm.clear()
                pytorch_state.active_checkpoint = None
                pytorch_state.active_adapter = None
                pytorch_state.active_runtime = "pytorch"
                pytorch_state.ollama_model_tag = None
                pytorch_state.model_ejected = True
                pytorch_state.inference_warmup_status = "skipped"
                pytorch_state.inference_warmup_error = None
                try:
                    pytorch_state._save_persisted_session_state()
                except Exception:
                    pass
                vram_after = VRAMProfiler.get_vram_stats()
                return {
                    "status": "unloaded",
                    "weights_loaded": False,
                    "vram": {
                        "allocated_gb": float(vram_after.get("allocated_gb", 0.0)),
                        "reserved_gb": float(vram_after.get("reserved_gb", 0.0)),
                        "total_gb": float(vram_after.get("total_gb", 0.0)),
                    },
                }
            finally:
                pytorch_state.worker_lock.release()

        return await asyncio.to_thread(unload)

    @router.get("/v1/vram/stats")
    async def get_vram_stats() -> Dict[str, Any]:
        """Return live VRAM profiling stats and OOM warning status."""

        def _collect() -> Dict[str, Any]:
            stats = VRAMProfiler.get_vram_stats()
            alloc_gb = float(stats.get("allocated_gb", 0.0))
            total_gb = float(stats.get("total_gb", 0.0))
            stats["allocated"] = alloc_gb
            stats["reserved"] = stats["reserved_gb"]
            stats["total"] = total_gb
            stats["oom_risk"] = bool(total_gb > 0.0 and (alloc_gb / total_gb) >= 0.90)
            return stats

        return await asyncio.to_thread(_collect)

    @router.post("/v1/vram/offload")
    @router.post("/v1/vram/purge")
    async def purge_vram() -> Dict[str, Any]:
        """Purge GPU VRAM cache, collect garbage, and reset memory stats."""

        def _purge() -> Dict[str, Any]:
            import gc

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                torch.cuda.reset_peak_memory_stats()
            stats = VRAMProfiler.get_vram_stats()
            stats["allocated"] = stats["allocated_gb"]
            stats["reserved"] = stats["reserved_gb"]
            stats["total"] = stats["total_gb"]
            return {"status": "purged", "stats": stats}

        return await asyncio.to_thread(_purge)

    @router.post("/v1/resource/plan")
    async def plan_resource_budget(config: Dict[str, Any] = None) -> Dict[str, Any]:
        """Estimate VRAM allocation breakdown and recommend training hyperparameters."""
        from lucid_machines.runtime.memory_planner import MemoryPlanner

        cfg = config or {}
        estimate = MemoryPlanner.estimate_vram(cfg)
        return {
            "total_params": estimate.total_params,
            "param_memory_gb": estimate.param_memory_gb,
            "optimizer_memory_gb": estimate.optimizer_memory_gb,
            "activation_memory_gb": estimate.activation_memory_gb,
            "gradient_memory_gb": estimate.gradient_memory_gb,
            "total_vram_gb": estimate.total_vram_gb,
            "recommended_batch_size": estimate.recommended_batch_size,
            "recommended_grad_accum": estimate.recommended_grad_accum,
            "recommended_checkpointing": estimate.recommended_checkpointing,
            "recommended_precision": estimate.recommended_precision,
        }

    class HFEstimateRequest(BaseModel):
        model: str
        available_vram_gb: Optional[float] = None
        available_ram_gb: Optional[float] = None
        local_files_only: bool = False

    @router.post("/v1/resource/estimate_hf")
    async def estimate_hf_resource_budget(req: HFEstimateRequest) -> Dict[str, Any]:
        """Inspect a Hugging Face model config with zero weight download and recommend Triune execution mode."""
        from lucid_machines.runtime.memory_planner import MemoryPlanner

        try:
            plan = await asyncio.to_thread(
                MemoryPlanner.estimate_hf_model,
                req.model,
                available_vram_gb=req.available_vram_gb,
                available_ram_gb=req.available_ram_gb,
                local_files_only=bool(req.local_files_only),
            )
            return {"status": "success", **plan}
        except Exception as exc:
            return {"status": "error", "message": str(exc)}

    @router.post("/v1/resource/assess")
    async def assess_resource_feasibility(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Evaluate VRAM feasibility, safe headroom, and auto-fit recommendations via DynamicResourceManager."""
        import dataclasses

        from lucid_machines.runtime.resource_manager import DynamicResourceManager

        cfg = config or {}
        dev = pytorch_state.device if (HAS_TORCH and getattr(pytorch_state, "device", None) is not None) else None
        mdl = pytorch_state.model if (HAS_TORCH and getattr(pytorch_state, "model", None) is not None) else None
        assessment = DynamicResourceManager.assess_feasibility(
            cfg,
            device=dev,
            model=mdl,
        )
        report = DynamicResourceManager.format_assessment_report(assessment)
        data = dataclasses.asdict(assessment)
        data["report"] = report
        return data

    class HardwareTuneRequest(BaseModel):
        preset: Optional[str] = None
        gpu_offload_pct: Optional[int] = None
        gpu_layers: Optional[int] = None
        batch_size: Optional[int] = None
        seq_len: Optional[int] = None
        grad_accum_steps: Optional[int] = None
        depth_mode: Optional[str] = None
        precision: Optional[str] = None
        lr: Optional[float] = None
        lr_peak: Optional[float] = None
        warmup_steps: Optional[int] = None

    def _apply_model_gpu_residency(state, requested_layers: int) -> int:
        """Apply the requested layer residency to the already-loaded model.

        Hardware presets used to update only the UI/session fields. The live
        LayerStreamingEngine kept its old split, so the app could report 100%
        offload while most layers were still copied over PCIe for every pass.
        Rebuild only the streaming wrapper (not the model or optimizer) while
        the engine is idle, preserving trained weights and optimizer state.
        """
        model = getattr(state, "model", None)
        device = getattr(state, "device", None)
        if model is None or not HAS_TORCH or getattr(device, "type", None) != "cuda":
            return 0

        old_engine = getattr(model, "_streaming_engine", None)
        all_layers = list(old_engine.all_layers) if old_engine is not None else list(getattr(model, "layers", ()))
        if not all_layers:
            return 0
        requested = max(0, min(len(all_layers), int(requested_layers)))

        if old_engine is None:
            parameter_devices = {parameter.device.type for parameter in model.parameters()}
            currently_resident = len(all_layers) if parameter_devices == {"cuda"} else 0
        else:
            currently_resident = len(old_engine.resident_layers)

        try:
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
            free_bytes, _ = torch.cuda.mem_get_info(device)
            cached_free_bytes = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
            resident_layers = old_engine.resident_layers if old_engine is not None else all_layers[:currently_resident]
            current_bytes = sum(p.numel() * p.element_size() for layer in resident_layers for p in layer.parameters())
            total_layer_bytes = sum(p.numel() * p.element_size() for layer in all_layers for p in layer.parameters())
            reserve_bytes = min(2.5 * (1024**3), max(256 * (1024**2), total_layer_bytes * 2))
            usable_bytes = max(0, int(free_bytes + cached_free_bytes + current_bytes - reserve_bytes))
            cumulative_bytes = 0
            max_fit = 0
            for layer in all_layers:
                layer_bytes = sum(p.numel() * p.element_size() for p in layer.parameters())
                if cumulative_bytes + layer_bytes > usable_bytes:
                    break
                cumulative_bytes += layer_bytes
                max_fit += 1
            target = min(requested, max_fit)
        except Exception:
            target = min(requested, currently_resident)

        if target >= len(all_layers):
            if old_engine is not None:
                old_engine.cleanup_resident_layers()
                old_engine.detach()
                model._streaming_engine = None
            if torch.cuda.is_available():
                target_dtype = (
                    torch.bfloat16
                    if (getattr(state, "precision", "bf16") == "bf16" and torch.cuda.is_bf16_supported())
                    else torch.float32
                )
                model.to(device=device, dtype=target_dtype)
            optimizer = getattr(state, "optimizer", None)
            optimizer_state = getattr(optimizer, "state", None)
            if isinstance(optimizer_state, dict):
                for state_dict in optimizer_state.values():
                    if not isinstance(state_dict, dict):
                        continue
                    for k, v in list(state_dict.items()):
                        if torch.is_tensor(v) and torch.cuda.is_available():
                            state_dict[k] = v.to(device=device)
            return len(all_layers)

        if target == currently_resident and old_engine is not None:
            return target

        from lucid_machines.runtime.streaming import LayerStreamingEngine, StreamingConfig

        old_config = getattr(old_engine, "config", None)
        config = StreamingConfig(
            enabled=True,
            chunk_size=1,
            pin_memory=getattr(old_config, "pin_memory", False),
            async_prefetch=getattr(old_config, "async_prefetch", True),
            fp8_weights=bool(getattr(old_config, "fp8_weights", False) or getattr(state, "precision", "bf16") == "fp8"),
            grad_clip=getattr(old_config, "grad_clip", 1.0),
            instant_optimizer=getattr(old_config, "instant_optimizer", True),
            layers_path=getattr(old_config, "layers_path", None),
            resident_gpu_layers=target,
        )
        optimizer = getattr(state, "optimizer", None)

        if old_engine is not None:
            old_engine.cleanup_resident_layers()
            old_engine.detach()
        replacement = LayerStreamingEngine(
            model,
            device=device,
            config=config,
            optimizer=optimizer,
        )
        try:
            replacement.attach(optimizer)
        except Exception:
            replacement.detach()
            if old_engine is not None:
                rollback = LayerStreamingEngine(
                    model,
                    device=device,
                    config=old_config,
                    optimizer=optimizer,
                )
                rollback.attach(optimizer)
            raise
        return len(replacement.resident_layers)

    def _compute_hardware_profile() -> Dict[str, Any]:
        """Inspect active GPU/CPU hardware and construct detailed profile with presets and memory breakdown."""
        total_vram_gb = 0.0
        free_vram_gb = 0.0
        used_vram_gb = 0.0
        device_name = pytorch_state.device_name
        is_cuda = False
        compute_cap = [0, 0]
        supports_bf16 = False
        supports_fp8 = False

        if HAS_TORCH and bool(getattr(pytorch_state, "cuda_available", False)):
            try:
                dev = (
                    pytorch_state.device
                    if hasattr(pytorch_state, "device") and isinstance(pytorch_state.device, torch.device)
                    else torch.device("cuda:0")
                )
                props = torch.cuda.get_device_properties(dev)
                free_bytes, total_bytes = torch.cuda.mem_get_info(dev)
                total_vram_gb = round(total_bytes / (1024**3), 2)
                free_vram_gb = round(free_bytes / (1024**3), 2)
                used_vram_gb = round(total_vram_gb - free_vram_gb, 2)
                device_name = props.name
                is_cuda = True
                compute_cap = [props.major, props.minor]
                supports_bf16 = props.major >= 8
                supports_fp8 = (props.major == 8 and props.minor == 9) or (props.major >= 9)
            except Exception:
                pass

        arch_spec = getattr(pytorch_state, "architecture_spec", {}) or {}
        num_layers = int(
            arch_spec.get("num_layers", 0)
            or (len(getattr(pytorch_state.model, "layers", [])) if pytorch_state.model is not None else 6)
            or 6
        )
        hidden_dim = int(
            arch_spec.get(
                "hidden_dim",
                getattr(pytorch_state.model, "hidden_dim", 256) if pytorch_state.model is not None else 256,
            )
            or 256
        )

        gpu_offload_pct = getattr(pytorch_state, "gpu_offload_pct", 100)
        gpu_layers = getattr(pytorch_state, "gpu_layers", num_layers)
        active_streamer = (
            getattr(pytorch_state.model, "_streaming_engine", None) if pytorch_state.model is not None else None
        )
        if active_streamer is not None:
            gpu_layers = len(active_streamer.resident_layers)
        elif pytorch_state.model is not None and is_cuda:
            layer_modules = list(getattr(pytorch_state.model, "layers", ()))
            if layer_modules:
                gpu_layers = sum(
                    1
                    for layer in layer_modules
                    if (first_p := next(layer.parameters(), None)) is not None and first_p.device.type == "cuda"
                )
        gpu_offload_pct = int(round(100 * gpu_layers / max(1, num_layers))) if is_cuda else 0
        offload_mode = "native_gpu" if gpu_offload_pct >= 100 else ("hybrid" if gpu_offload_pct > 0 else "cpu")

        if total_vram_gb >= 6.0:
            recommended_preset = "turbo"
            turbo_batch, turbo_seq, turbo_accum = 16, 256, 2
            balanced_batch, balanced_seq, balanced_accum = 8, 256, 2
            eco_batch, eco_seq, eco_accum = 4, 128, 4
        elif total_vram_gb >= 3.5:
            recommended_preset = "balanced"
            turbo_batch, turbo_seq, turbo_accum = 4, 128, 4
            balanced_batch, balanced_seq, balanced_accum = 2, 64, 8
            eco_batch, eco_seq, eco_accum = 1, 64, 8
        else:
            recommended_preset = "eco"
            turbo_batch, turbo_seq, turbo_accum = 2, 64, 4
            balanced_batch, balanced_seq, balanced_accum = 1, 64, 8
            eco_batch, eco_seq, eco_accum = 1, 32, 16

        cur_batch = pytorch_state.batch_size
        cur_seq = pytorch_state.seq_len
        cur_accum = pytorch_state.grad_accum_steps

        # Real Dynamic Architecture Parameters Calculation
        spec_total = int(arch_spec.get("total_params", 0) or 0)
        spec_active = int(arch_spec.get("active_params", 0) or 0)
        if spec_total > 0:
            total_params = spec_total
            trainable_params = spec_total
            active_params = spec_active if spec_active > 0 else int(total_params * 0.58)
        elif pytorch_state.model is not None:
            total_params = sum(p.numel() for p in pytorch_state.model.parameters())
            trainable_params = sum(p.numel() for p in pytorch_state.model.parameters() if p.requires_grad)
            active_params = int(total_params * 0.58)
        else:
            total_params = 36_000_000
            trainable_params = total_params
            active_params = 32_900_000
        prec = getattr(pytorch_state, "precision", "bf16")
        bytes_per_param = 1.0 if prec == "fp8" else (0.5 if "4" in str(prec) else (4.0 if prec == "fp32" else 2.0))
        weights_mb = round((total_params * bytes_per_param) / (1024 * 1024), 2)
        # CentroidSteer + Muon stores momentum only on 2D weights (~60% of params), saving ~30-40% over AdamW (8 bytes/param)
        opt_mb = round((trainable_params * 5.5) / (1024 * 1024), 2)
        act_mb = round((cur_batch * cur_seq * hidden_dim * num_layers * 20 * 2) / (1024 * 1024), 2)
        cuda_mb = 450.0 if is_cuda else 35.0
        total_est_mb = round(weights_mb + opt_mb + act_mb + cuda_mb, 2)
        total_est_gb = round(total_est_mb / 1024.0, 2)

        recent_tok_s = [h["throughput"] for h in pytorch_state.history if h.get("throughput") and h["throughput"] > 0]
        empirical_tok_s = int(sum(recent_tok_s[-5:]) / len(recent_tok_s[-5:])) if recent_tok_s else 0

        active_depth = getattr(pytorch_state, "depth_mode", "cortex") or "cortex"
        active_prec = getattr(pytorch_state, "precision", "bf16") or "bf16"

        presets = {
            "turbo": {
                "id": "turbo",
                "name": "⚡ Turbo (Max Throughput)",
                "batch_size": turbo_batch,
                "seq_len": turbo_seq,
                "grad_accum_steps": turbo_accum,
                "depth_mode": active_depth,
                "precision": active_prec,
                "gpu_offload_pct": 100,
                "gpu_layers": num_layers,
                "effective_tokens": turbo_batch * turbo_seq * turbo_accum,
                "estimated_vram_gb": round(
                    (
                        weights_mb
                        + opt_mb
                        + ((turbo_batch * turbo_seq * hidden_dim * num_layers * 40) / (1024 * 1024))
                        + cuda_mb
                    )
                    / 1024,
                    2,
                ),
                "estimated_tok_s": empirical_tok_s or None,
                "throughput_basis": "recent_observed_training_rate" if empirical_tok_s else "not_benchmarked",
                "description": "Maximum throughput: 100% offload, saturates compute units with vectorized matrix tiling.",
            },
            "balanced": {
                "id": "balanced",
                "name": "⚖️ Balanced (Recommended)",
                "batch_size": balanced_batch,
                "seq_len": balanced_seq,
                "grad_accum_steps": balanced_accum,
                "depth_mode": active_depth,
                "precision": active_prec,
                "gpu_offload_pct": 100,
                "gpu_layers": num_layers,
                "effective_tokens": balanced_batch * balanced_seq * balanced_accum,
                "estimated_vram_gb": round(
                    (
                        weights_mb
                        + opt_mb
                        + ((balanced_batch * balanced_seq * hidden_dim * num_layers * 40) / (1024 * 1024))
                        + cuda_mb
                    )
                    / 1024,
                    2,
                ),
                "estimated_tok_s": empirical_tok_s or None,
                "throughput_basis": "recent_observed_training_rate" if empirical_tok_s else "not_benchmarked",
                "description": "Balanced: Stable gradient convergence, modest VRAM footprint, low heat.",
            },
            "eco": {
                "id": "eco",
                "name": "🌱 Eco (Low VRAM)",
                "batch_size": eco_batch,
                "seq_len": eco_seq,
                "grad_accum_steps": eco_accum,
                "depth_mode": active_depth,
                "precision": active_prec,
                "gpu_offload_pct": 100,
                "gpu_layers": num_layers,
                "effective_tokens": eco_batch * eco_seq * eco_accum,
                "estimated_vram_gb": round(
                    (
                        weights_mb
                        + opt_mb
                        + ((eco_batch * eco_seq * hidden_dim * num_layers * 40) / (1024 * 1024))
                        + cuda_mb
                    )
                    / 1024,
                    2,
                ),
                "estimated_tok_s": empirical_tok_s or None,
                "throughput_basis": "recent_observed_training_rate" if empirical_tok_s else "not_benchmarked",
                "description": "Ultra-lightweight: Keeps total VRAM minimal for background multitasking.",
            },
            "streaming": {
                "id": "streaming",
                "name": "🌊 Layer Streaming (<600 MB)",
                "batch_size": 2,
                "seq_len": 64,
                "grad_accum_steps": 4,
                "depth_mode": active_depth,
                "precision": active_prec,
                "gpu_offload_pct": 20,
                "gpu_layers": 1,
                "effective_tokens": 2 * 64 * 4,
                "estimated_vram_gb": round((weights_mb * 0.2 + (opt_mb * 0.25) + 80.0 + cuda_mb) / 1024, 2),
                "estimated_tok_s": empirical_tok_s or None,
                "throughput_basis": "recent_observed_training_rate" if empirical_tok_s else "not_benchmarked",
                "description": "Virtualized layer swap: Swaps layers sequentially from RAM. Ultra low VRAM (<600 MB), PCIe-bound.",
            },
        }

        if not is_cuda:
            for preset in presets.values():
                preset["gpu_offload_pct"] = 0
                preset["gpu_layers"] = 0

        if is_cuda:
            # Choose the fastest profile whose conservative memory estimate
            # fits in currently available VRAM. Leave a 0.5 GiB margin for
            # allocator fragmentation and display/desktop use.
            budget_gb = max(0.0, free_vram_gb - 0.5)
            fitting = [
                key
                for key in ("turbo", "balanced", "eco", "streaming")
                if presets[key]["estimated_vram_gb"] <= budget_gb
            ]
            recommended_preset = fitting[0] if fitting else "streaming"
        else:
            recommended_preset = "eco"

        return {
            "device_name": device_name,
            "device_type": "cuda" if is_cuda else "cpu",
            "is_cuda": is_cuda,
            "total_vram_gb": total_vram_gb,
            "free_vram_gb": free_vram_gb,
            "used_vram_gb": used_vram_gb,
            "compute_capability": compute_cap,
            "supports_bf16": supports_bf16,
            "supports_fp8": supports_fp8,
            "num_layers": num_layers,
            "gpu_layers": gpu_layers,
            "gpu_offload_pct": gpu_offload_pct,
            "offload_mode": offload_mode,
            "recommended_preset": recommended_preset,
            "active_model": getattr(pytorch_state, "active_model_id", "triune-small"),
            "architecture": getattr(pytorch_state, "architecture_spec", {}),
            "current_config": {
                "batch_size": cur_batch,
                "seq_len": cur_seq,
                "grad_accum_steps": cur_accum,
                "depth_mode": pytorch_state.depth_mode,
                "lr": pytorch_state.lr_peak,
                "lr_peak": pytorch_state.lr_peak,
                "current_lr": pytorch_state.current_lr,
                "warmup_steps": pytorch_state.warmup_steps,
                "effective_tokens": cur_batch * cur_seq * cur_accum,
                "precision": getattr(pytorch_state, "precision", "bf16"),
                "gpu_offload_pct": gpu_offload_pct,
                "gpu_layers": gpu_layers,
                "estimated_total_gb": total_est_gb,
                "memory_breakdown": {
                    "weights_mb": weights_mb,
                    "optimizer_mb": opt_mb,
                    "activation_mb": act_mb,
                    "cuda_context_mb": cuda_mb,
                    "total_mb": total_est_mb,
                },
            },
            "presets": presets,
        }

    async def _apply_requested_gpu_layers(requested_layers: int) -> int:
        """Update an idle loaded model's actual streaming split, not just its UI value."""
        if not HAS_TORCH:
            return 0
        if getattr(getattr(pytorch_state, "device", None), "type", None) != "cuda" or pytorch_state.model is None:
            return max(0, int(requested_layers))
        active_engine = getattr(pytorch_state.model, "_streaming_engine", None)
        if active_engine is not None:
            active_layers = len(active_engine.resident_layers)
        else:
            all_layers = list(getattr(pytorch_state.model, "layers", ()))
            active_layers = (
                len(all_layers)
                if all(parameter.device.type == "cuda" for layer in all_layers for parameter in layer.parameters())
                else 0
            )
        if max(0, int(requested_layers)) == active_layers:
            return active_layers
        if pytorch_state.is_training:
            raise HTTPException(status_code=409, detail="Pause training before changing GPU layer residency.")
        if pytorch_state.active_generation_cancel is not None:
            raise HTTPException(
                status_code=409, detail="Wait for local inference to finish before changing GPU layer residency."
            )

        def apply_under_lock() -> int:
            with pytorch_state.worker_lock:
                if pytorch_state.is_training or pytorch_state.active_generation_cancel is not None:
                    raise RuntimeError(
                        "The model became active while GPU settings were being applied; retry when idle."
                    )
                return _apply_model_gpu_residency(pytorch_state, requested_layers)

        try:
            return await asyncio.to_thread(apply_under_lock)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Could not safely apply GPU layer settings: {exc}") from exc

    async def _apply_requested_precision(precision: str) -> None:
        """Apply precision changes without dropping the active checkpoint weights."""
        precision = str(precision).lower()
        current = str(getattr(pytorch_state, "precision", "bf16")).lower()
        if precision == current:
            return
        if pytorch_state.model is None:
            pytorch_state.precision = precision
            if isinstance(pytorch_state.architecture_spec, dict):
                pytorch_state.architecture_spec["precision"] = precision
            return
        if pytorch_state.is_training:
            raise HTTPException(status_code=409, detail="Pause training before changing model precision.")
        if pytorch_state.active_generation_cancel is not None:
            raise HTTPException(
                status_code=409, detail="Wait for local inference to finish before changing model precision."
            )

        checkpoint_path = None
        if pytorch_state.weights_loaded and pytorch_state.active_checkpoint:
            checkpoint_candidates = [
                Path("checkpoints") / pytorch_state.active_checkpoint,
                Path("checkpoints_full") / pytorch_state.active_checkpoint,
            ]
            checkpoint_path = next((candidate for candidate in checkpoint_candidates if candidate.is_file()), None)
            if checkpoint_path is None:
                raise HTTPException(
                    status_code=409,
                    detail="The active checkpoint is unavailable; precision cannot be changed without risking the loaded weights.",
                )

        def apply_under_lock() -> None:
            with pytorch_state.worker_lock:
                if pytorch_state.is_training or pytorch_state.active_generation_cancel is not None:
                    raise RuntimeError("The model became active while precision was being changed; retry when idle.")
                if checkpoint_path is not None:
                    try:
                        pytorch_state.load_model_checkpoint(
                            checkpoint_path,
                            restore_optimizer=True,
                            precision_override=precision,
                        )
                    except Exception:
                        pytorch_state.load_model_checkpoint(
                            checkpoint_path,
                            restore_optimizer=True,
                            precision_override=current,
                        )
                        raise
                else:
                    arch = dict(pytorch_state.architecture_spec or {})
                    pytorch_state.reconfigure_architecture(
                        preset_id=pytorch_state.active_model_id,
                        num_layers=arch.get("num_layers"),
                        hidden_dim=arch.get("hidden_dim"),
                        num_heads=arch.get("num_heads"),
                        head_dim=arch.get("head_dim"),
                        num_experts=arch.get("num_experts"),
                        precision=precision,
                        batch_size=pytorch_state.batch_size,
                        seq_len=pytorch_state.seq_len,
                        depth_mode=pytorch_state.depth_mode,
                    )

        try:
            await asyncio.to_thread(apply_under_lock)
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise HTTPException(status_code=503, detail=f"Could not safely apply precision {precision}: {exc}") from exc

    @router.get("/v1/hardware/profile")
    async def get_hardware_profile() -> Dict[str, Any]:
        """Return comprehensive hardware profile, GPU offload metrics, memory breakdown, and auto-tuning presets."""
        return await asyncio.to_thread(_compute_hardware_profile)

    @router.post("/v1/hardware/tune")
    async def tune_hardware(req: HardwareTuneRequest) -> Dict[str, Any]:
        """Adjust GPU offload ratio, batch size, context window, and accumulation settings in real time."""
        profile = _compute_hardware_profile()
        presets = profile["presets"]

        target_precision = str(getattr(pytorch_state, "precision", "bf16")).lower()
        if req.preset and req.preset in presets:
            target_precision = presets[req.preset]["precision"]
        if req.precision and req.precision.lower() in ("bf16", "fp8", "fp4", "fp16", "fp32"):
            target_precision = req.precision.lower()
        await _apply_requested_precision(target_precision)

        requested_gpu_layers = getattr(pytorch_state, "gpu_layers", profile["num_layers"])
        if req.preset and req.preset in presets:
            requested_gpu_layers = presets[req.preset]["gpu_layers"]
        if req.gpu_offload_pct is not None:
            requested_gpu_layers = int(round(max(0, min(100, req.gpu_offload_pct)) * profile["num_layers"] / 100))
        if req.gpu_layers is not None:
            requested_gpu_layers = req.gpu_layers
        effective_gpu_layers = await _apply_requested_gpu_layers(requested_gpu_layers)

        if req.preset and req.preset in presets:
            p = presets[req.preset]
            pytorch_state.batch_size = p["batch_size"]
            pytorch_state.seq_len = p["seq_len"]
            pytorch_state.grad_accum_steps = p["grad_accum_steps"]
            pytorch_state.depth_mode = p["depth_mode"]
            pytorch_state.gpu_offload_pct = p["gpu_offload_pct"]
            pytorch_state.gpu_layers = p["gpu_layers"]
            pytorch_state.precision = p["precision"]

        if req.batch_size is not None and req.batch_size > 0:
            pytorch_state.batch_size = req.batch_size
        if req.seq_len is not None and req.seq_len > 0:
            old_seq = pytorch_state.seq_len
            pytorch_state.seq_len = req.seq_len
            if old_seq != req.seq_len:
                if pytorch_state.is_streaming_hf:
                    pytorch_state.hf_stream_buffer.clear()
                    pytorch_state._token_accumulator.clear()
                    pytorch_state._refill_stream_buffer(target_chunks=40)
                elif pytorch_state.data_chunks:
                    pytorch_state.load_training_data(pytorch_state.dataset_path)
        if req.grad_accum_steps is not None and req.grad_accum_steps > 0:
            pytorch_state.grad_accum_steps = req.grad_accum_steps
        if req.depth_mode in ("cortex", "joint", "dynamic"):
            pytorch_state.depth_mode = req.depth_mode
            if isinstance(getattr(pytorch_state, "architecture_spec", None), dict):
                pytorch_state.architecture_spec["depth_mode"] = req.depth_mode
            if getattr(pytorch_state, "training_engine", None) is not None and hasattr(
                pytorch_state.training_engine, "config"
            ):
                pytorch_state.training_engine.config["depth_mode"] = req.depth_mode
        if req.precision and req.precision.lower() in ("bf16", "fp8", "fp4", "fp16", "fp32"):
            new_prec = req.precision.lower()
            pytorch_state.precision = new_prec
            if isinstance(getattr(pytorch_state, "architecture_spec", None), dict):
                pytorch_state.architecture_spec["precision"] = new_prec
        if req.gpu_offload_pct is not None:
            pct = max(0, min(100, req.gpu_offload_pct))
            pytorch_state.gpu_offload_pct = pct
            num_layers = profile["num_layers"]
            pytorch_state.gpu_layers = int(round((pct / 100.0) * num_layers))
        if req.gpu_layers is not None:
            num_layers = profile["num_layers"]
            pytorch_state.gpu_layers = effective_gpu_layers
            pytorch_state.gpu_offload_pct = int(round((effective_gpu_layers / max(1, num_layers)) * 100))
        elif req.gpu_offload_pct is not None or (req.preset and req.preset in presets):
            pytorch_state.gpu_layers = effective_gpu_layers
            pytorch_state.gpu_offload_pct = int(round((effective_gpu_layers / max(1, profile["num_layers"])) * 100))

        if req.warmup_steps is not None and req.warmup_steps >= 0:
            pytorch_state.warmup_steps = int(req.warmup_steps)

        target_lr = req.lr if req.lr is not None else req.lr_peak
        if target_lr is not None and target_lr > 0:
            pytorch_state.lr_peak = float(target_lr)
            pytorch_state.lr_cycle_start_step = 0
            pytorch_state.lr_cycle_steps = max(50000, int(getattr(pytorch_state, "lr_cycle_steps", 50000)))
            pytorch_state.total_steps = max(pytorch_state.lr_cycle_steps, pytorch_state.step + 1)
            scheduled_lr = float(pytorch_state.lr_schedule(pytorch_state.config, pytorch_state.step))
            pytorch_state.current_lr = scheduled_lr
            if pytorch_state.optimizer is not None:
                pytorch_state.set_optimizer_lr(pytorch_state.optimizer, scheduled_lr)

        pytorch_state._save_persisted_session_state()

        eff_tokens = pytorch_state.batch_size * pytorch_state.seq_len * pytorch_state.grad_accum_steps
        log_msg = (
            f"[HARDWARE TUNER] Applied configuration: Batch={pytorch_state.batch_size}, "
            f"Context={pytorch_state.seq_len} tok, Accum={pytorch_state.grad_accum_steps}x "
            f"({eff_tokens:,} tokens/step) | GPU Offload={getattr(pytorch_state, 'gpu_offload_pct', 100)}% "
            f"({getattr(pytorch_state, 'gpu_layers', 6)}/{profile['num_layers']} layers) | "
            f"Depth={pytorch_state.depth_mode.upper()} | Precision={getattr(pytorch_state, 'precision', 'bf16').upper()}"
        )
        pytorch_state.logs.insert(0, log_msg)
        print(f"[Triune Engine] {log_msg}")

        return {
            "status": "success",
            "message": log_msg,
            "profile": _compute_hardware_profile(),
        }

    @router.post("/v1/hardware/autotune")
    async def autotune_hardware() -> Dict[str, Any]:
        """Probe the active CUDA device, then apply a conservative training profile."""
        if HAS_TORCH and bool(getattr(pytorch_state, "cuda_available", False)):
            try:
                await asyncio.to_thread(torch.cuda.init)
                await asyncio.to_thread(torch.cuda.synchronize, pytorch_state.device)
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail=f"CUDA GPU probe failed ({pytorch_state.device_name}): {exc}",
                ) from exc

        profile = _compute_hardware_profile()
        rec = profile["recommended_preset"]
        presets = profile["presets"]
        best = presets.get(rec, presets["balanced"])

        effective_gpu_layers = await _apply_requested_gpu_layers(best["gpu_layers"])

        pytorch_state.batch_size = best["batch_size"]
        old_seq = pytorch_state.seq_len
        pytorch_state.seq_len = best["seq_len"]
        pytorch_state.grad_accum_steps = best["grad_accum_steps"]
        pytorch_state.depth_mode = best["depth_mode"]
        pytorch_state.gpu_offload_pct = best["gpu_offload_pct"]
        pytorch_state.gpu_layers = effective_gpu_layers
        pytorch_state.gpu_offload_pct = int(round(effective_gpu_layers * 100 / max(1, profile["num_layers"])))
        pytorch_state.precision = best["precision"]

        if old_seq != pytorch_state.seq_len:
            if pytorch_state.is_streaming_hf:
                pytorch_state.hf_stream_buffer.clear()
                pytorch_state._token_accumulator.clear()
                pytorch_state._refill_stream_buffer(target_chunks=40)
            elif pytorch_state.data_chunks:
                pytorch_state.load_training_data(pytorch_state.dataset_path)

        pytorch_state._save_persisted_session_state()

        eff_tokens = pytorch_state.batch_size * pytorch_state.seq_len * pytorch_state.grad_accum_steps
        device_str = profile["device_name"]
        log_msg = (
            f"[AUTO-TUNE] ⚡ Optimal profile '{rec.upper()}' auto-selected for {device_str} "
            f"({profile['total_vram_gb']} GB VRAM): GPU-resident layers="
            f"{pytorch_state.gpu_layers}/{profile['num_layers']}, Batch={pytorch_state.batch_size}, "
            f"Context={pytorch_state.seq_len}, Accum={pytorch_state.grad_accum_steps}x ({eff_tokens:,} tok/step)."
        )
        pytorch_state.logs.insert(0, log_msg)
        print(f"[Triune Engine] {log_msg}")

        return {
            "status": "success",
            "recommended_preset": rec,
            "gpu_probe": {
                "status": "verified" if profile["is_cuda"] else "unavailable",
                "device": profile["device_name"],
                "cuda_runtime": getattr(torch.version, "cuda", None) if HAS_TORCH else None,
                "free_vram_gb": profile["free_vram_gb"],
            },
            "message": log_msg,
            "profile": _compute_hardware_profile(),
        }

    @router.get("/v1/training/status")
    async def get_training_status() -> Dict[str, Any]:
        """Return real current training state, history, and telemetry logs."""
        tot_tok = pytorch_state.total_tokens_trained
        if tot_tok is None or tot_tok == 0:
            if pytorch_state.step > 0:
                tot_tok = (
                    pytorch_state.step
                    * pytorch_state.batch_size
                    * pytorch_state.seq_len
                    * pytorch_state.grad_accum_steps
                )
                pytorch_state.total_tokens_trained = tot_tok
            else:
                tot_tok = 0
        tokens_fmt = _format_tokens(tot_tok)

        latest_h = pytorch_state.history[-1] if pytorch_state.history else {}
        cur_loss = latest_h.get("loss", getattr(pytorch_state, "last_loss", None))
        cur_throughput = pytorch_state._get_current_throughput()
        cur_exit_usage = pytorch_state._get_current_exit_usage()

        return {
            "is_training": pytorch_state.is_training,
            "step": pytorch_state.step,
            "loss": cur_loss,
            "throughput": cur_throughput,
            "exit_usage": cur_exit_usage,
            "target_exit_distribution": pytorch_state._get_target_exit_distribution(),
            "tokens_trained": tot_tok,
            "tokens_formatted": tokens_fmt,
            "history": pytorch_state.history,
            "logs": pytorch_state.logs,
            "device": pytorch_state.device_name,
            "inference_warmup": getattr(pytorch_state, "inference_warmup_status", "unknown"),
            "inference_warmup_error": getattr(pytorch_state, "inference_warmup_error", None),
            "last_sample": pytorch_state.last_sample_decode,
            "dataset": {
                "name": pytorch_state.hf_dataset_name if pytorch_state.is_streaming_hf else (
                    pytorch_state.dataset_name if pytorch_state.data_chunks else ""
                ),
                "type": pytorch_state.dataset_type,
                "total_tokens": tot_tok,
                "tokens_formatted": tokens_fmt,
                "active_batch_preview": pytorch_state.current_batch_preview,
                "sequences_count": len(pytorch_state.hf_stream_buffer)
                if pytorch_state.is_streaming_hf
                else len(pytorch_state.data_chunks),
                "batch_size": pytorch_state.batch_size,
                "seq_len": pytorch_state.seq_len,
                "grad_accum_steps": pytorch_state.grad_accum_steps,
                "depth_mode": pytorch_state.depth_mode,
                "precision": getattr(pytorch_state, "precision", "bf16"),
                "gpu_offload_pct": getattr(pytorch_state, "gpu_offload_pct", 100),
                "gpu_layers": getattr(
                    pytorch_state, "gpu_layers", getattr(pytorch_state, "architecture_spec", {}).get("num_layers", 8)
                ),
                "num_layers": getattr(pytorch_state, "architecture_spec", {}).get(
                    "num_layers", getattr(pytorch_state, "gpu_layers", 8)
                ),
                "hidden_dim": getattr(pytorch_state, "architecture_spec", {}).get("hidden_dim", 384),
                "num_heads": getattr(pytorch_state, "architecture_spec", {}).get("num_heads", 6),
                "num_experts": getattr(pytorch_state, "architecture_spec", {}).get("num_experts", 4),
                "lr_peak": pytorch_state.lr_peak,
                "warmup_steps": pytorch_state.warmup_steps,
                "current_lr": pytorch_state.current_lr,
                "effective_batch_tokens": pytorch_state.batch_size
                * pytorch_state.seq_len
                * pytorch_state.grad_accum_steps,
                "is_streaming": pytorch_state.is_streaming_hf,
                "hf_config": pytorch_state.hf_config,
                "hf_split": pytorch_state.hf_split,
                "hf_text_column": pytorch_state.hf_text_column,
                "hf_token_configured": bool(pytorch_state.hf_token or os.environ.get("HF_TOKEN")),
            },
            "active_checkpoint": pytorch_state.active_checkpoint if pytorch_state.weights_loaded else None,
            "weights_loaded": bool(getattr(pytorch_state, "weights_loaded", False)),
            "model_ejected": pytorch_state.model_ejected
            and pytorch_state.model is None
            and pytorch_state.active_runtime != "ollama",
            "active_adapter": getattr(pytorch_state, "active_adapter", None),
            "precision": getattr(pytorch_state, "precision", "bf16"),
            "gpu_offload_pct": getattr(pytorch_state, "gpu_offload_pct", 100),
            "gpu_layers": getattr(pytorch_state, "gpu_layers", 6),
            "grad_accum_steps": pytorch_state.grad_accum_steps,
            "depth_mode": pytorch_state.depth_mode,
            "lr_peak": pytorch_state.lr_peak,
            "warmup_steps": pytorch_state.warmup_steps,
            "current_lr": pytorch_state.current_lr,
            "effective_batch_tokens": pytorch_state.batch_size * pytorch_state.seq_len * pytorch_state.grad_accum_steps,
            "active_model": getattr(pytorch_state, "active_model_id", "triune-small"),
            "architecture": getattr(pytorch_state, "architecture_spec", {}),
            "wandb_url": pytorch_state.wandb_url,
            "wandb_active": bool(pytorch_state.wandb_run),
        }

    @router.post("/v1/training/start")
    async def start_training() -> Dict[str, Any]:
        """Start real background PyTorch training loop."""
        if not HAS_TORCH or TriuneTransformer is None:
            raise HTTPException(status_code=503, detail="PyTorch training is unavailable in this backend environment.")
        if not pytorch_state.is_training:
            if pytorch_state.model is not None and pytorch_state.optimizer is None:
                raise HTTPException(status_code=409, detail="Load a trainable checkpoint or architecture first.")
            pytorch_state.is_training = True
            pytorch_state.stop_event.clear()
            pytorch_state.run_id += 1
            pytorch_state.training_task = asyncio.create_task(pytorch_state.run_training_loop(pytorch_state.run_id))
        return {"status": "started", "is_training": True, "run_id": pytorch_state.run_id}

    @router.post("/v1/training/pause")
    async def pause_training() -> Dict[str, Any]:
        """Pause real background PyTorch training loop."""
        pytorch_state.is_training = False
        pytorch_state.stop_event.set()
        if pytorch_state.training_task:
            pytorch_state.training_task.cancel()
            pytorch_state.training_task = None

        # Ensure underlying worker thread has released lock
        def _wait_for_lock():
            with pytorch_state.worker_lock:
                pass

        await asyncio.to_thread(_wait_for_lock)
        return {"status": "paused", "is_training": False, "run_id": pytorch_state.run_id}

    @router.post("/v1/training/step")
    async def run_training_step() -> Dict[str, Any]:
        """Execute 1 REAL PyTorch step or return latest step."""
        if not HAS_TORCH or TriuneTransformer is None:
            raise HTTPException(status_code=503, detail="PyTorch training is unavailable in this backend environment.")
        if pytorch_state.is_training:
            if pytorch_state.history:
                return pytorch_state.history[-1]
            raise HTTPException(status_code=409, detail="Background training has not completed its first step yet.")

        def _locked_step():
            with pytorch_state.worker_lock:
                if pytorch_state.is_training:
                    raise RuntimeError("Background training became active; retry after it is paused.")
                return pytorch_state.step_once()

        try:
            return await asyncio.to_thread(_locked_step)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/v1/training/export")
    async def export_training_data(format: str = "csv", run_id: Optional[str] = None) -> Any:
        """Export full experiment step telemetry in CSV or WandB JSON format."""
        history = list(pytorch_state.history)
        if not history:
            history = [
                {
                    "step": pytorch_state.step,
                    "loss": 3.5,
                    "lm_loss": 3.2,
                    "router_loss": 0.3,
                    "throughput": 0,
                    "vram_gb": 0.0,
                    "tokens_trained": pytorch_state.total_tokens_trained,
                    "exit_usage": {"reflex": 33.3, "limbic": 33.3, "cortex": 33.4},
                    "lr": pytorch_state.current_lr,
                }
            ]

        if format.lower() == "csv":
            import csv
            import io

            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(
                [
                    "step",
                    "loss",
                    "lm_loss",
                    "router_loss",
                    "perplexity",
                    "throughput_tok_s",
                    "vram_gb",
                    "reflex_pct",
                    "limbic_pct",
                    "cortex_pct",
                    "learning_rate",
                    "tokens_trained",
                    "device",
                ]
            )
            for h in history:
                exit_u = h.get("exit_usage") or {}
                lm_l = float(h.get("lm_loss", h.get("loss", 0.0)))
                ppl = round(math.exp(min(lm_l, 20.0)), 2) if lm_l > 0 else 0.0
                writer.writerow(
                    [
                        h.get("step", 0),
                        h.get("loss", 0.0),
                        h.get("lm_loss", 0.0),
                        h.get("router_loss", 0.0),
                        ppl,
                        h.get("throughput", 0),
                        h.get("vram_gb", 0.0),
                        exit_u.get("reflex", 0.0),
                        exit_u.get("limbic", 0.0),
                        exit_u.get("cortex", 0.0),
                        h.get("lr", pytorch_state.current_lr),
                        h.get("tokens_trained", pytorch_state.total_tokens_trained),
                        h.get("device", pytorch_state.device_name),
                    ]
                )
            csv_content = buf.getvalue()
            return Response(
                content=csv_content,
                media_type="text/csv",
                headers={
                    "Content-Disposition": f"attachment; filename=triune_training_run_{run_id or int(time.time())}.csv"
                },
            )

        # WandB-compatible experiment JSON payload
        losses = [float(h.get("loss", 0.0)) for h in history if h.get("loss") is not None]
        throughputs = [int(h.get("throughput", 0)) for h in history if h.get("throughput")]
        return {
            "format": "wandb_experiment_run_v1",
            "run_id": run_id or f"triune-run-{int(time.time())}",
            "project": "TriuneTransformer",
            "model_architecture": {
                "vocab_size": 32000,
                "layers": 6,
                "hidden_dim": 256,
                "heads": 4,
                "experts": 4,
                "depth_mode": pytorch_state.depth_mode,
                "checkpoint": pytorch_state.active_checkpoint,
            },
            "summary": {
                "total_steps": pytorch_state.step,
                "total_tokens_trained": pytorch_state.total_tokens_trained,
                "min_loss": min(losses) if losses else 0.0,
                "final_loss": losses[-1] if losses else 0.0,
                "peak_throughput": max(throughputs) if throughputs else 0,
                "mean_throughput": int(sum(throughputs) / max(1, len(throughputs))) if throughputs else 0,
                "device": pytorch_state.device_name,
                "optimizer": "CentroidSteer + Muon (Hybrid GaLore)",
                "dataset": pytorch_state.hf_dataset_name
                if pytorch_state.is_streaming_hf
                else pytorch_state.dataset_name,
            },
            "history": history,
        }

    class TrainingConfigRequest(BaseModel):
        batch_size: Optional[int] = None
        seq_len: Optional[int] = None
        lr: Optional[float] = None
        lr_peak: Optional[float] = None
        warmup_steps: Optional[int] = None
        grad_accum_steps: Optional[int] = None
        depth_mode: Optional[str] = None
        dataset_path: Optional[str] = None

    class ModelLoadRequest(BaseModel):
        checkpoint_path: Optional[str] = None
        model: Optional[str] = None
        path: Optional[str] = None
        nvfp4: bool = False
        quantize: Optional[str] = None
        disk_stream: bool = False
        quantize_lm_head: bool = False
        disk_cache_dir: Optional[str] = None
        expert_pager: bool = False
        expert_store: Optional[str] = None
        max_gpu_experts: int = 16
        max_ram_experts: int = 64
        cartridge_path: Optional[str] = None
        dynamic_tokenizer_path: Optional[str] = None

    class DraftModelLoadRequest(BaseModel):
        model: str
        quantize: Optional[str] = "nvfp4"
        quantize_lm_head: bool = True

    class CheckpointActionRequest(BaseModel):
        checkpoint_path: Optional[str] = None
        filename: Optional[str] = None
        path: Optional[str] = None

    class CheckpointSaveRequest(BaseModel):
        name: Optional[str] = None

    class CheckpointExportRequest(BaseModel):
        checkpoint_path: str

    class ProjectActionRequest(BaseModel):
        action: str = "set_active"
        name: str
        new_name: Optional[str] = None

    class AssignProjectRequest(BaseModel):
        checkpoint_path: str
        project_name: str

    class PruneProjectRequest(BaseModel):
        project_name: str
        keep_latest: int = 3

    class ChatSessionSaveRequest(BaseModel):
        id: str
        title: str
        parentSessionId: Optional[str] = None
        parentSessionTitle: Optional[str] = None
        parentTurn: Optional[int] = None
        messages: List[Dict[str, Any]] = []
        created_at: Optional[str] = None
        updated_at: Optional[str] = None

    @router.post("/v1/training/save_checkpoint")
    async def save_training_checkpoint(name: Optional[str] = None) -> Dict[str, Any]:
        """Save current real PyTorch model weights and optimizer state to disk."""
        if not HAS_TORCH or pytorch_state.model is None:
            return {"status": "error", "message": "No active PyTorch model loaded."}
        ckpt_dir = Path("checkpoints")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        filename = name or f"triune_studio_step_{pytorch_state.step}.pt"
        if Path(filename).name != filename or "/" in filename or "\\" in filename or filename in {".", ".."}:
            return {"status": "error", "message": "Checkpoint name must be a plain filename without a directory path."}
        if not filename.endswith(".pt"):
            filename += ".pt"
        ckpt_path = ckpt_dir / filename

        loss_val = float(pytorch_state.history[-1]["loss"]) if pytorch_state.history else 0.0
        ckpt = pytorch_state._build_checkpoint_payload(loss_val, to_cpu=True)
        tmp_path = ckpt_path.with_suffix(".tmp")
        await asyncio.to_thread(torch.save, ckpt, tmp_path)
        if tmp_path.exists():
            tmp_path.replace(ckpt_path)
        del ckpt
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        pytorch_state.active_checkpoint = filename
        _register_checkpoint_project_assignment(
            filename, getattr(pytorch_state, "active_project", "Triune-Base · Adaptive CentroidSteer")
        )
        pytorch_state._save_persisted_session_state()
        _invalidate_model_scan_cache()
        size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)
        log_msg = f"[CHECKPOINT] Saved checkpoint to {ckpt_path} ({size_mb} MB) at step {pytorch_state.step}."
        pytorch_state.logs.insert(0, log_msg)
        return {
            "status": "success",
            "path": str(ckpt_path),
            "filename": filename,
            "size_mb": size_mb,
            "step": pytorch_state.step,
            "message": f"Checkpoint successfully saved to {ckpt_path} ({size_mb} MB)",
        }

    @router.post("/v1/training/config")
    async def update_training_config(req: TrainingConfigRequest) -> Dict[str, Any]:
        """Update live training parameters (batch size, seq len, grad accum, depth mode, learning rate, dataset)."""
        if req.batch_size is not None and req.batch_size > 0:
            pytorch_state.batch_size = req.batch_size
        if req.seq_len is not None and req.seq_len > 0:
            pytorch_state.seq_len = req.seq_len
        if req.grad_accum_steps is not None and req.grad_accum_steps > 0:
            pytorch_state.grad_accum_steps = req.grad_accum_steps
        if req.depth_mode in ("cortex", "joint", "dynamic"):
            pytorch_state.depth_mode = req.depth_mode
        if req.warmup_steps is not None and req.warmup_steps >= 0:
            pytorch_state.warmup_steps = req.warmup_steps
        target_lr = req.lr if req.lr is not None else req.lr_peak
        if target_lr is not None and target_lr > 0:
            pytorch_state.lr_peak = float(target_lr)
            pytorch_state.lr_cycle_start_step = 0
            pytorch_state.lr_cycle_steps = max(50000, int(getattr(pytorch_state, "lr_cycle_steps", 50000)))
            scheduled_lr = float(pytorch_state.lr_schedule(pytorch_state.config, pytorch_state.step))
            pytorch_state.current_lr = scheduled_lr
            if pytorch_state.optimizer is not None:
                pytorch_state.set_optimizer_lr(pytorch_state.optimizer, scheduled_lr)
        if req.dataset_path:
            raw_dpath = str(req.dataset_path).strip()
            if _has_traversal_syntax(raw_dpath):
                raise HTTPException(
                    status_code=403,
                    detail="Security restriction: path traversal is not permitted in dataset_path.",
                )
            if not _SAFE_HF_REPO_RE.fullmatch(raw_dpath) and not _is_path_confined(
                Path(raw_dpath), _get_allowed_roots(("data", "datasets"), "ALLOWED_DATA_ROOTS")
            ):
                raise HTTPException(
                    status_code=403,
                    detail="Security restriction: dataset_path must reside inside data/ or datasets/.",
                )
            try:
                pytorch_state.load_training_data(raw_dpath)
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
        pytorch_state._save_persisted_session_state()

        eff_tokens = pytorch_state.batch_size * pytorch_state.seq_len * pytorch_state.grad_accum_steps
        log_msg = f"[CONFIG] Hyperparameters updated: Batch={pytorch_state.batch_size}, SeqLen={pytorch_state.seq_len}, Accum={pytorch_state.grad_accum_steps}x (Tokens/Step={eff_tokens:,}), DepthMode={pytorch_state.depth_mode.upper()}, PeakLR={pytorch_state.lr_peak:.2e}, LiveLR={pytorch_state.current_lr:.2e}"
        pytorch_state.logs.insert(0, log_msg)
        print(f"[Triune Engine] {log_msg}")

        return {
            "status": "updated",
            "batch_size": pytorch_state.batch_size,
            "seq_len": pytorch_state.seq_len,
            "grad_accum_steps": pytorch_state.grad_accum_steps,
            "depth_mode": pytorch_state.depth_mode,
            "lr_peak": pytorch_state.lr_peak,
            "warmup_steps": pytorch_state.warmup_steps,
            "current_lr": pytorch_state.current_lr,
            "effective_batch_tokens": eff_tokens,
            "dataset_path": pytorch_state.dataset_path,
            "message": log_msg,
        }

    class OptimizerConfigRequest(BaseModel):
        lr: Optional[float] = None
        muon_lr: Optional[float] = None
        centroid_lr: Optional[float] = None
        steer_scale: Optional[float] = None
        steer_mode: Optional[str] = None
        num_steer_dirs: Optional[int] = None
        steer_update_gap: Optional[int] = None
        use_rms_steer: Optional[bool] = None
        momentum: Optional[float] = None
        use_triangular_core: Optional[bool] = None
        use_8bit_base: Optional[bool] = None
        rank: Optional[int] = None
        update_gap: Optional[int] = None

    @router.get("/v1/training/optimizer")
    async def get_optimizer_telemetry() -> Dict[str, Any]:
        """Return rich telemetry and parameter breakdown for Triune's 3-Tier Partitioned Optimizer."""
        if pytorch_state.optimizer is not None and hasattr(pytorch_state.optimizer, "get_telemetry"):
            data = pytorch_state.optimizer.get_telemetry()
        else:
            total_p = (
                sum(p.numel() for p in pytorch_state.model.parameters())
                if (HAS_TORCH and pytorch_state.model is not None)
                else 0
            )
            data = {
                "type": "StandardOptimizer",
                "name": "Standard AdamW Baseline",
                "step_count": pytorch_state.step,
                "steer_scale": getattr(pytorch_state, "steer_scale", 0.75),
                "steer_mode": getattr(pytorch_state, "steer_mode", "upgraded"),
                "num_steer_dirs": getattr(pytorch_state, "num_steer_dirs", 4),
                "steer_update_gap": getattr(pytorch_state, "steer_update_gap", 2),
                "use_rms_steer": bool(getattr(pytorch_state, "use_rms_steer", False)),
                "rank": 64,
                "update_gap": 100,
                "expert_lr": getattr(pytorch_state, "centroid_lr", pytorch_state.current_lr),
                "base_lr": pytorch_state.current_lr,
                "muon_lr": getattr(pytorch_state, "muon_lr", 0.02),
                "muon_momentum": getattr(pytorch_state, "momentum", 0.95),
                "total_params": total_p,
                "tier1_muon": {
                    "name": "5th-Order Newton-Schulz Muon",
                    "param_count": 0,
                    "param_pct": 0.0,
                    "target": "2D Attention Projections & Shared Weights",
                    "vram_saving": "Not active",
                    "kernel": "lucid_machines/kernels/fast_muon.py",
                },
                "tier2_centroid": {
                    "name": "Steered Triangular Subspace (sCholQR2)",
                    "param_count": 0,
                    "param_pct": 0.0,
                    "target": "MoE Routed Experts (Feed-Forward Blocks)",
                    "vram_saving": "Not active",
                    "basis_transport": "Not active",
                    "steer_invariant": "Q_L^T c_perp = 0",
                },
                "tier3_adamw": {
                    "name": "Decoupled AdamW",
                    "param_count": total_p,
                    "param_pct": 100.0,
                    "target": "All Parameters (Fallback)",
                    "vram_saving": "0%",
                },
                "memory": {
                    "uncompressed_state_mb": round((total_p * 8) / (1024 * 1024), 2),
                    "triune_state_mb": round((total_p * 8) / (1024 * 1024), 2),
                    "saved_state_mb": 0.0,
                    "compression_ratio": 1.0,
                },
            }
        data.setdefault(
            "steer_mode",
            getattr(pytorch_state.optimizer, "steer_mode", getattr(pytorch_state, "steer_mode", "upgraded")),
        )
        data.setdefault(
            "num_steer_dirs",
            int(getattr(pytorch_state.optimizer, "num_steer_dirs", getattr(pytorch_state, "num_steer_dirs", 4))),
        )
        data.setdefault(
            "steer_update_gap",
            int(getattr(pytorch_state.optimizer, "steer_update_gap", getattr(pytorch_state, "steer_update_gap", 2))),
        )
        data.setdefault(
            "steer_scale",
            float(getattr(pytorch_state.optimizer, "steer_scale", getattr(pytorch_state, "steer_scale", 0.75))),
        )
        data.setdefault(
            "use_rms_steer",
            bool(getattr(pytorch_state.optimizer, "use_rms_steer", getattr(pytorch_state, "use_rms_steer", False))),
        )
        return data

    @router.post("/v1/training/optimizer")
    async def update_optimizer_config(req: OptimizerConfigRequest) -> Dict[str, Any]:
        """Dynamically update CentroidSteer and Muon optimizer parameters."""
        if req.lr is not None and req.lr > 0:
            pytorch_state.lr_peak = float(req.lr)
            pytorch_state.warmup_steps = 0
            pytorch_state.lr_cycle_start_step = pytorch_state.step
            pytorch_state.lr_cycle_steps = max(50000, int(getattr(pytorch_state, "lr_cycle_steps", 50000)))
            pytorch_state.total_steps = max(pytorch_state.lr_cycle_steps, pytorch_state.step + 1)
            scheduled_lr = float(pytorch_state.lr_schedule(pytorch_state.config, pytorch_state.step))
            pytorch_state.current_lr = scheduled_lr
            if pytorch_state.optimizer is not None:
                pytorch_state.set_optimizer_lr(pytorch_state.optimizer, scheduled_lr)

        if req.centroid_lr is not None and req.centroid_lr > 0:
            pytorch_state.centroid_lr = req.centroid_lr
            if pytorch_state.optimizer is not None:
                if hasattr(pytorch_state.optimizer, "expert_lr"):
                    pytorch_state.optimizer.expert_lr = req.centroid_lr
                elif hasattr(pytorch_state.optimizer, "centroid_lr"):
                    pytorch_state.optimizer.centroid_lr = req.centroid_lr

        if req.steer_scale is not None:
            pytorch_state.steer_scale = req.steer_scale
            if pytorch_state.optimizer is not None and hasattr(pytorch_state.optimizer, "steer_scale"):
                pytorch_state.optimizer.steer_scale = req.steer_scale

        if req.muon_lr is not None and req.muon_lr > 0:
            pytorch_state.muon_lr = req.muon_lr
            if (
                pytorch_state.optimizer is not None
                and hasattr(pytorch_state.optimizer, "muon_optimizer")
                and pytorch_state.optimizer.muon_optimizer
            ):
                pytorch_state.optimizer.muon_optimizer.lr = req.muon_lr
                if hasattr(pytorch_state.optimizer.muon_optimizer, "param_groups"):
                    for g in pytorch_state.optimizer.muon_optimizer.param_groups:
                        g["lr"] = req.muon_lr

        if req.momentum is not None:
            pytorch_state.momentum = req.momentum
            if (
                pytorch_state.optimizer is not None
                and hasattr(pytorch_state.optimizer, "muon_optimizer")
                and pytorch_state.optimizer.muon_optimizer
            ):
                pytorch_state.optimizer.muon_optimizer.momentum = req.momentum
                if hasattr(pytorch_state.optimizer.muon_optimizer, "param_groups"):
                    for g in pytorch_state.optimizer.muon_optimizer.param_groups:
                        g["momentum"] = req.momentum

        if req.use_triangular_core is not None:
            pytorch_state.use_triangular_core = req.use_triangular_core
            if pytorch_state.optimizer is not None and hasattr(pytorch_state.optimizer, "use_triangular_core"):
                pytorch_state.optimizer.use_triangular_core = req.use_triangular_core

        if req.use_8bit_base is not None:
            pytorch_state.use_8bit_base = req.use_8bit_base
            if pytorch_state.optimizer is not None and hasattr(pytorch_state.optimizer, "use_8bit_base"):
                pytorch_state.optimizer.use_8bit_base = req.use_8bit_base

        if req.rank is not None and req.rank > 0:
            pytorch_state.centroid_rank = req.rank
            if pytorch_state.optimizer is not None and hasattr(pytorch_state.optimizer, "rank"):
                pytorch_state.optimizer.rank = req.rank

        if req.steer_mode is not None:
            raw_sm = str(req.steer_mode).strip().lower()
            allowed_modes = {"centroid", "upgraded", "legacy", "nosteer", "random_same_mem"}
            if raw_sm not in allowed_modes:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid steer_mode '{req.steer_mode}'. Expected one of: {', '.join(sorted(allowed_modes))}.",
                )
            pytorch_state.steer_mode = raw_sm
            if raw_sm == "nosteer" and req.steer_scale is None:
                pytorch_state.steer_scale = 0.0
                if pytorch_state.optimizer is not None and hasattr(pytorch_state.optimizer, "steer_scale"):
                    pytorch_state.optimizer.steer_scale = 0.0
            if pytorch_state.optimizer is not None and hasattr(pytorch_state.optimizer, "steer_mode"):
                opt_sm = "upgraded" if raw_sm in ("centroid", "nosteer") else raw_sm
                pytorch_state.optimizer.steer_mode = opt_sm

        if req.num_steer_dirs is not None and req.num_steer_dirs > 0:
            pytorch_state.num_steer_dirs = int(req.num_steer_dirs)
            if pytorch_state.optimizer is not None and hasattr(pytorch_state.optimizer, "num_steer_dirs"):
                pytorch_state.optimizer.num_steer_dirs = int(req.num_steer_dirs)

        if req.steer_update_gap is not None and req.steer_update_gap > 0:
            pytorch_state.steer_update_gap = int(req.steer_update_gap)
            if pytorch_state.optimizer is not None and hasattr(pytorch_state.optimizer, "steer_update_gap"):
                pytorch_state.optimizer.steer_update_gap = int(req.steer_update_gap)

        if req.use_rms_steer is not None:
            pytorch_state.use_rms_steer = bool(req.use_rms_steer)
            if pytorch_state.optimizer is not None and hasattr(pytorch_state.optimizer, "use_rms_steer"):
                pytorch_state.optimizer.use_rms_steer = bool(req.use_rms_steer)

        if req.update_gap is not None and req.update_gap > 0:
            pytorch_state.centroid_update_gap = req.update_gap
            if pytorch_state.optimizer is not None and hasattr(pytorch_state.optimizer, "update_gap"):
                pytorch_state.optimizer.update_gap = req.update_gap

        return {
            "status": "success",
            "lr": pytorch_state.current_lr,
            "centroid_lr": getattr(
                pytorch_state.optimizer, "expert_lr", getattr(pytorch_state, "centroid_lr", pytorch_state.current_lr)
            ),
            "steer_scale": getattr(pytorch_state.optimizer, "steer_scale", getattr(pytorch_state, "steer_scale", 0.75)),
            "steer_mode": getattr(
                pytorch_state, "steer_mode", getattr(pytorch_state.optimizer, "steer_mode", "upgraded")
            ),
            "num_steer_dirs": int(
                getattr(pytorch_state.optimizer, "num_steer_dirs", getattr(pytorch_state, "num_steer_dirs", 4))
            ),
            "steer_update_gap": int(
                getattr(pytorch_state.optimizer, "steer_update_gap", getattr(pytorch_state, "steer_update_gap", 2))
            ),
            "use_rms_steer": bool(
                getattr(pytorch_state.optimizer, "use_rms_steer", getattr(pytorch_state, "use_rms_steer", False))
            ),
            "muon_lr": getattr(
                getattr(pytorch_state.optimizer, "muon_optimizer", None), "lr", getattr(pytorch_state, "muon_lr", 0.02)
            ),
            "momentum": getattr(
                getattr(pytorch_state.optimizer, "muon_optimizer", None),
                "momentum",
                getattr(pytorch_state, "momentum", 0.95),
            ),
            "use_triangular_core": getattr(
                pytorch_state.optimizer, "use_triangular_core", getattr(pytorch_state, "use_triangular_core", True)
            ),
            "use_8bit_base": getattr(
                pytorch_state.optimizer, "use_8bit_base", getattr(pytorch_state, "use_8bit_base", False)
            ),
            "rank": getattr(pytorch_state.optimizer, "rank", getattr(pytorch_state, "centroid_rank", 64)),
            "update_gap": getattr(
                pytorch_state.optimizer, "update_gap", getattr(pytorch_state, "centroid_update_gap", 100)
            ),
            "message": "Optimizer hyperparameters updated.",
        }

    class RouterTemperatureRequest(BaseModel):
        temperature: Optional[float] = None
        balance_loss_weight: Optional[float] = None

    @router.post("/v1/model/router/temperature")
    async def update_router_temperature(req: RouterTemperatureRequest) -> Dict[str, Any]:
        """Dynamically update depth router temperature and balance loss weighting."""
        if req.temperature is not None and req.temperature > 0:
            pytorch_state.router_temp = req.temperature
            if (
                pytorch_state.model is not None
                and hasattr(pytorch_state.model, "router")
                and pytorch_state.model.router is not None
            ):
                pytorch_state.model.router.temperature = req.temperature

        if req.balance_loss_weight is not None and req.balance_loss_weight >= 0:
            pytorch_state.balance_loss_weight = req.balance_loss_weight

        current_temp = getattr(
            getattr(pytorch_state.model, "router", None), "temperature", getattr(pytorch_state, "router_temp", 1.0)
        )

        return {
            "status": "success",
            "temperature": current_temp,
            "balance_loss_weight": getattr(pytorch_state, "balance_loss_weight", 0.3),
            "depth_mode": pytorch_state.depth_mode,
            "message": "Router temperature and balance loss weight updated.",
        }

    class ModelPresetRequest(BaseModel):
        preset_id: Optional[str] = None
        num_layers: Optional[int] = None
        hidden_dim: Optional[int] = None
        num_heads: Optional[int] = None
        head_dim: Optional[int] = None
        num_experts: Optional[int] = None
        batch_size: Optional[int] = None
        seq_len: Optional[int] = None
        depth_mode: Optional[str] = None
        precision: Optional[str] = None
        use_fp4: Optional[bool] = None
        use_fp8: Optional[bool] = None

    @router.post("/v1/models/preset")
    @router.post("/v1/model/set_preset")
    async def set_model_preset(req: ModelPresetRequest) -> Dict[str, Any]:
        """Select or configure active model architecture preset and sync PyTorch engine, optimizer, and hardware profile."""
        arch = pytorch_state.reconfigure_architecture(
            preset_id=req.preset_id,
            num_layers=req.num_layers,
            hidden_dim=req.hidden_dim,
            num_heads=req.num_heads,
            head_dim=req.head_dim,
            num_experts=req.num_experts,
            batch_size=req.batch_size,
            seq_len=req.seq_len,
            depth_mode=req.depth_mode,
            precision=req.precision,
            use_fp4=req.use_fp4,
            use_fp8=req.use_fp8,
        )
        pytorch_state.explicit_architecture_active = True
        profile = _compute_hardware_profile()
        return {
            "status": "success",
            "active_model": pytorch_state.active_model_id,
            "architecture": arch,
            "profile": profile,
            "training_config": {
                "batch_size": pytorch_state.batch_size,
                "seq_len": pytorch_state.seq_len,
                "grad_accum_steps": pytorch_state.grad_accum_steps,
                "depth_mode": pytorch_state.depth_mode,
                "current_lr": pytorch_state.current_lr,
                "lr_peak": pytorch_state.lr_peak,
                "warmup_steps": pytorch_state.warmup_steps,
                "precision": getattr(pytorch_state, "precision", "bf16"),
                "gpu_layers": getattr(pytorch_state, "gpu_layers", arch.get("num_layers", 6)),
                "gpu_offload_pct": getattr(pytorch_state, "gpu_offload_pct", 100),
            },
            "message": f"Successfully activated {arch.get('name', req.preset_id)} ({arch.get('num_layers')} layers, {arch.get('hidden_dim')} dim, {arch.get('precision', 'bf16').upper()}).",
        }

    @router.get("/v1/models/draft")
    async def get_draft_model_status() -> Any:
        """Return currently loaded speculative draft model status."""
        vram = VRAMProfiler.get_vram_stats(pytorch_state.device) if HAS_TORCH else {}
        return {
            "loaded": pytorch_state.draft_model is not None,
            "draft_model": pytorch_state.draft_model_name,
            "vram_gb": vram.get("allocated_gb", 0.0),
        }

    @router.post("/v1/models/draft")
    async def load_draft_model_endpoint(req: DraftModelLoadRequest) -> Any:
        """Load a same-tokenizer draft model for dual-CUDA-Graph speculative decoding."""
        if not HAS_TORCH:
            raise HTTPException(status_code=503, detail="PyTorch is not available in current environment.")
        if pytorch_state.is_training:
            raise HTTPException(status_code=409, detail="Pause training before loading a draft model.")
        raw_src = str(req.model or "").strip()
        if not raw_src:
            raise HTTPException(status_code=400, detail="Draft model identifier is required.")
        if _has_traversal_syntax(raw_src):
            raise HTTPException(status_code=403, detail="Security restriction: path traversal is not permitted.")
        try:
            res = await asyncio.to_thread(
                pytorch_state.load_draft_model,
                raw_src,
                quantize=req.quantize or "nvfp4",
                quantize_lm_head=bool(req.quantize_lm_head),
            )
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to load draft model '{raw_src}': {exc}") from exc

    @router.delete("/v1/models/draft")
    async def unload_draft_model_endpoint() -> Any:
        """Unload active speculative draft model and release GPU VRAM."""
        def _unload() -> Dict[str, Any]:
            pytorch_state.draft_model = None
            pytorch_state.draft_model_name = None
            gc.collect()
            if HAS_TORCH and getattr(pytorch_state, "device", None) is not None and pytorch_state.device.type == "cuda":
                torch.cuda.empty_cache()
            vram = VRAMProfiler.get_vram_stats(pytorch_state.device) if HAS_TORCH else {}
            return {"status": "ok", "loaded": False, "draft_model": None, "vram_gb": vram.get("allocated_gb", 0.0)}

        return await asyncio.to_thread(_unload)

    @router.post("/v1/models/load")
    async def load_model_checkpoint_endpoint(req: ModelLoadRequest) -> Any:
        """Load local PyTorch checkpoint, HF model directory/repo, or NVFP4 disk cache."""
        if not HAS_TORCH:
            return {"status": "error", "message": "PyTorch not available in current environment."}
        if pytorch_state.is_training:
            raise HTTPException(status_code=409, detail="Pause training before replacing the active model weights.")
        raw_source = str(req.checkpoint_path or req.model or req.path or "").strip()
        if not raw_source:
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "detail": "Security restriction: checkpoint_path is required.",
                    "message": "Security restriction: checkpoint_path is required.",
                },
            )
        if _has_traversal_syntax(raw_source):
            return JSONResponse(
                status_code=403,
                content={
                    "status": "error",
                    "detail": "Security restriction: path traversal is not permitted.",
                    "message": "Security restriction: path traversal is not permitted.",
                },
            )
        for field, value in (("expert_store", req.expert_store), ("dynamic_tokenizer_path", req.dynamic_tokenizer_path)):
            if not value:
                continue
            allowed = _get_allowed_roots(
                ("checkpoints", "checkpoints_full", "models", "exports", "outputs"), "ALLOWED_MODEL_ROOTS"
            )
            if field == "dynamic_tokenizer_path":
                allowed.extend(_get_allowed_roots(("data", "datasets"), "ALLOWED_DATA_ROOTS"))
            if _has_traversal_syntax(value) or not _is_path_confined(Path(value), allowed):
                raise HTTPException(status_code=403, detail=f"{field} is outside allowed workspace directories.")
        if req.disk_cache_dir:
            if _has_traversal_syntax(req.disk_cache_dir) or not _is_path_confined(
                Path(req.disk_cache_dir),
                _get_allowed_roots(
                    ("checkpoints", "checkpoints_full", "models", "exports", "outputs"), "ALLOWED_MODEL_ROOTS"
                ),
            ):
                return JSONResponse(
                    status_code=403,
                    content={
                        "status": "error",
                        "detail": "Security restriction: disk_cache_dir is outside allowed workspace directories.",
                        "message": "Security restriction: disk_cache_dir is outside allowed workspace directories.",
                    },
                )
        if raw_source.lower().startswith("ollama:"):
            from lucid_machines.runtime.model_scanner import _is_tag_live_in_ollama, query_ollama_running_tags

            native_requested = bool(req.nvfp4 or req.disk_stream or (req.quantize and str(req.quantize).strip()))
            if not native_requested and _is_tag_live_in_ollama(raw_source, query_ollama_running_tags()):
                try:
                    state_info = await asyncio.to_thread(pytorch_state.load_ollama_model, raw_source)
                    return {
                        "status": "success",
                        "message": f"Connected local Ollama engine for {raw_source}",
                        **state_info,
                    }
                except Exception as exc:
                    return {"status": "error", "message": str(exc)}
            # Load the local Ollama GGUF blob natively in Polysom without requiring the Ollama daemon.
            eff_quant = req.quantize or ("nvfp4" if req.nvfp4 else "ggml")
            try:
                state_info = await asyncio.to_thread(
                    pytorch_state.load_hf_model,
                    raw_source,
                    nvfp4=bool(req.nvfp4),
                    quantize=eff_quant,
                    disk_stream=bool(req.disk_stream),
                    quantize_lm_head=bool(req.quantize_lm_head),
                    disk_cache_dir=req.disk_cache_dir,
                    expert_pager=bool(req.expert_pager),
                    expert_store=req.expert_store,
                    max_gpu_experts=int(req.max_gpu_experts),
                    max_ram_experts=int(req.max_ram_experts),
                )
                return {
                    "status": "success",
                    "message": f"Loaded {raw_source} natively in Polysom ({eff_quant})",
                    **state_info,
                }
            except Exception as exc:
                return {"status": "error", "message": str(exc)}
        if Path(raw_source).suffix.lower() == ".gguf":
            gguf_p = Path(raw_source).resolve(strict=False)
            allowed_gguf_roots = _get_allowed_roots(
                ("checkpoints", "checkpoints_full", "models", "exports", "outputs"), "ALLOWED_MODEL_ROOTS"
            )
            if not _is_path_confined(gguf_p, allowed_gguf_roots):
                return JSONResponse(
                    status_code=403,
                    content={
                        "status": "error",
                        "detail": "Security restriction: GGUF path is outside allowed model directories.",
                        "message": "Security restriction: GGUF path is outside allowed model directories.",
                    },
                )
            if not gguf_p.is_file():
                return JSONResponse(
                    status_code=404,
                    content={
                        "status": "error",
                        "detail": f"GGUF file not found: {raw_source}",
                        "message": f"GGUF file not found: {raw_source}",
                    },
                )
            try:
                state_info = await asyncio.to_thread(
                    pytorch_state.load_hf_model,
                    str(gguf_p),
                    nvfp4=bool(req.nvfp4),
                    quantize=req.quantize,
                    disk_stream=bool(req.disk_stream),
                    quantize_lm_head=bool(req.quantize_lm_head),
                    disk_cache_dir=req.disk_cache_dir,
                    expert_pager=bool(req.expert_pager),
                    expert_store=req.expert_store,
                    max_gpu_experts=int(req.max_gpu_experts),
                    max_ram_experts=int(req.max_ram_experts),
                    cartridge_path=req.cartridge_path,
                    dynamic_tokenizer_path=req.dynamic_tokenizer_path,
                )
                return {
                    "status": "success",
                    "message": f"Loaded GGUF model {gguf_p.name} via native GGUF dequantizer.",
                    **state_info,
                }
            except Exception as exc:
                return {"status": "error", "message": f"Failed to load GGUF '{gguf_p.name}': {exc}"}
        p = Path(raw_source).resolve(strict=False)
        allowed_exts = {".pt", ".bin", ".safetensors", ".ckpt"}
        is_hf_dir = p.is_dir() and ((p / "config.json").is_file() or (p / "manifest.json").is_file())
        if (
            p.is_file()
            and p.suffix.lower() in {".safetensors", ".bin"}
            and (
                (p.parent / "manifest.json").is_file()
                or (
                    (p.parent / "config.json").is_file()
                    and p.name.startswith(("model", "pytorch_model", "consolidated"))
                )
            )
        ):
            p = p.parent
            is_hf_dir = True
        is_hf_repo = (
            not p.exists()
            and "/" in raw_source
            and not Path(raw_source).is_absolute()
            and "\\" not in raw_source
            and Path(raw_source).suffix.lower() not in {".pt", ".bin", ".safetensors", ".ckpt", ".py", ".txt", ".json"}
        )

        if p.is_file() and not is_hf_dir and p.suffix.lower() not in allowed_exts:
            if p.suffix.lower() == ".exe":
                return {"status": "error", "message": f"Security restriction: disallowed checkpoint format {p.suffix}"}
            return JSONResponse(
                status_code=403,
                content={
                    "status": "error",
                    "detail": f"Security restriction: disallowed checkpoint format {p.suffix}",
                    "message": f"Security restriction: disallowed checkpoint format {p.suffix}",
                },
            )

        if is_hf_dir and (p / "config.json").is_file():
            try:
                from lucid_machines.runtime.model_scanner import _is_hf_causal_config

                cfg_data = json.loads((p / "config.json").read_text(encoding="utf-8"))
                if isinstance(cfg_data, dict) and not _is_hf_causal_config(cfg_data):
                    arch_label = ", ".join(cfg_data.get("architectures") or []) or str(
                        cfg_data.get("model_type") or "encoder/vision"
                    )
                    return {
                        "status": "error",
                        "message": (
                            f"{raw_source} uses architecture '{arch_label}', which is not an autoregressive "
                            "CausalLM and cannot be run for text generation. Use a decoder CausalLM (e.g. Qwen, Llama, Gemma, Mistral)."
                        ),
                    }
            except Exception:
                pass

        allowed_model_roots = _get_allowed_roots(
            ("checkpoints", "checkpoints_full", "models", "exports", "outputs"), "ALLOWED_MODEL_ROOTS"
        )
        is_synthetic_hf_bundle = (
            is_hf_dir
            and (p / "config.json").is_file()
            and (p / "tokenizer_config.json").is_file()
            and (p / "model.safetensors.index.json").is_file()
        )
        allow_remote_hf = os.environ.get("LUCID_MACHINES_ALLOW_REMOTE_HF_LOAD", "").strip().lower() in {
            "1",
            "true",
            "yes",
        } or os.environ.get("TRIUNE_ALLOW_REMOTE_HF_LOAD", "").strip().lower() in {"1", "true", "yes"}
        if not (
            _is_path_confined(p, allowed_model_roots)
            or is_synthetic_hf_bundle
            or (is_hf_repo and allow_remote_hf and _SAFE_HF_REPO_RE.fullmatch(raw_source))
        ):
            return JSONResponse(
                status_code=403,
                content={
                    "status": "error",
                    "detail": "Security restriction: checkpoint or model path is outside allowed workspace directories.",
                    "message": "Security restriction: checkpoint or model path is outside allowed workspace directories.",
                },
            )

        if not (p.is_file() or is_hf_dir or is_hf_repo):
            if p.exists() and not p.is_file():
                return {
                    "status": "error",
                    "message": f"Directory does not look like a Hugging Face or NVFP4 cache model (missing config.json/manifest.json): {raw_source}",
                }
            return {"status": "error", "message": f"Checkpoint file not found: {raw_source}"}

        source_label = p.name if (p.is_file() or is_hf_dir) else raw_source
        try:

            def _load_checkpoint_safely() -> Dict[str, Any]:
                with pytorch_state.worker_lock:
                    if pytorch_state.is_training:
                        raise RuntimeError(
                            "Training started while the checkpoint was being selected; pause it and retry."
                        )
                    if is_hf_dir or is_hf_repo:
                        return pytorch_state.load_hf_model(
                            p if is_hf_dir else raw_source,
                            nvfp4=bool(req.nvfp4),
                            quantize=req.quantize,
                            disk_stream=bool(req.disk_stream),
                            quantize_lm_head=bool(req.quantize_lm_head),
                            disk_cache_dir=req.disk_cache_dir,
                            expert_pager=bool(req.expert_pager),
                            expert_store=req.expert_store,
                            max_gpu_experts=int(req.max_gpu_experts),
                            max_ram_experts=int(req.max_ram_experts),
                            cartridge_path=req.cartridge_path,
                            dynamic_tokenizer_path=req.dynamic_tokenizer_path,
                        )
                    return pytorch_state.load_model_checkpoint(p)

            restored = await asyncio.to_thread(_load_checkpoint_safely)
            pytorch_state.schedule_cuda_inference_warmup()
            restored_tokens = restored["tokens_trained"]
            tokens_fmt = _format_tokens(restored_tokens)
            log_msg = f"[CHECKPOINT] Loaded {source_label} into {restored['active_model']} (step {restored['step']}, {tokens_fmt})."
            pytorch_state.logs.insert(0, log_msg)

            try:
                await telemetry_manager.broadcast(
                    {
                        "type": "checkpoint_loaded",
                        "data": {
                            "step": restored["step"],
                            "loss": restored.get("loss"),
                            "throughput": restored.get("throughput", pytorch_state._get_current_throughput()),
                            "exit_usage": restored.get("exit_usage", pytorch_state._get_current_exit_usage()),
                            "target_exit_distribution": pytorch_state._get_target_exit_distribution(),
                            "tokens_trained": restored_tokens,
                            "active_checkpoint": source_label,
                            "active_model": restored["active_model"],
                            "architecture": restored["architecture"],
                            "history": pytorch_state.history,
                        },
                    }
                )
            except Exception:
                pass

            return {
                "status": "success",
                "message": log_msg,
                "step": restored["step"],
                "loss": restored.get("loss"),
                "throughput": restored.get("throughput", pytorch_state._get_current_throughput()),
                "exit_usage": restored.get("exit_usage", pytorch_state._get_current_exit_usage()),
                "target_exit_distribution": pytorch_state._get_target_exit_distribution(),
                "checkpoint": source_label,
                "tokens_trained": restored_tokens,
                "tokens_formatted": tokens_fmt,
                "active_model": restored["active_model"],
                "architecture": restored["architecture"],
                "weights_loaded": True,
            }
        except Exception as exc:
            pytorch_state.weights_loaded = False
            msg = str(exc)
            if (
                p.is_file()
                and not is_hf_dir
                and ("state_dict" in msg or "Missing key(s)" in msg or "Unexpected key(s)" in msg)
            ):
                msg = (
                    f"{p.name} is not a compatible Triune checkpoint and no Hugging Face config.json was found in its folder. "
                    "Point directly to a Hugging Face CausalLM folder (containing config.json + weights) or a Triune .pt/.safetensors checkpoint."
                )
            return {"status": "error", "message": f"Failed to load checkpoint: {msg}"}

    @router.get("/v1/checkpoints")
    async def list_checkpoints_endpoint() -> Dict[str, Any]:
        """List all .pt checkpoints on disk with sizes, timestamps, active status, calibrated tokens, and project clubs."""
        ckpts = []
        import re
        from datetime import datetime

        reg = _get_projects_registry()
        assignments = reg.setdefault("assignments", {})
        known_projects = {p.get("name") for p in reg.get("projects", []) if isinstance(p, dict) and p.get("name")}
        registry_dirty = False

        from lucid_machines.cli import iter_checkpoint_files

        for f in iter_checkpoint_files(("checkpoints", "checkpoints_full")):
            try:
                f_str = str(f).replace("\\", "/")
                cdir = "checkpoints_full" if f_str.startswith("checkpoints_full/") else "checkpoints"
                rel_name = str(f.relative_to(Path(cdir))).replace("\\", "/")
                stat = f.stat()
                size_mb = round(stat.st_size / (1024 * 1024), 2)
                size_formatted = f"{size_mb:.1f} MB" if size_mb < 1024 else f"{(size_mb / 1024):.2f} GB"
                mtime_str = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")

                step_match = re.search(r"step_(\d+)", f.name)
                step_num = int(step_match.group(1)) if step_match else None

                tokens_num = None
                tokens_formatted = "—"
                if step_num is not None:
                    eff_tokens = 8192 if "junkie_v2" in rel_name else 1024
                    if pytorch_state.active_checkpoint in {rel_name, f.name} and pytorch_state.total_tokens_trained > 0:
                        tokens_num = pytorch_state.total_tokens_trained
                    else:
                        tokens_num = step_num * eff_tokens

                    if tokens_num >= 1_000_000_000:
                        tokens_formatted = f"{tokens_num / 1_000_000_000:.2f}B tok"
                    elif tokens_num >= 1_000_000:
                        tokens_formatted = f"{tokens_num / 1_000_000:.2f}M tok"
                    elif tokens_num >= 1_000:
                        tokens_formatted = f"{tokens_num / 1_000:.1f}k tok"
                    else:
                        tokens_formatted = f"{tokens_num:,} tok"

                is_active = bool(
                    pytorch_state.weights_loaded
                    and pytorch_state.active_checkpoint in {rel_name, f.name, f_str}
                )

                # Project clubbing
                proj_name = assignments.get(rel_name) or assignments.get(f.name)
                if not proj_name or proj_name == "Triune-Base · Adaptive CentroidSteer":
                    proj_name = _infer_project_for_checkpoint(rel_name, size_mb, step_num)
                    assignments[rel_name] = proj_name
                    registry_dirty = True
                if proj_name not in known_projects:
                    reg.setdefault("projects", []).append(
                        {"name": proj_name, "description": "Auto-inferred cohort"}
                    )
                    known_projects.add(proj_name)
                    registry_dirty = True

                ckpts.append(
                    {
                        "id": f"{cdir}/{rel_name}",
                        "filename": rel_name,
                        "folder": cdir,
                        "path": f_str,
                        "size_mb": size_mb,
                        "size_formatted": size_formatted,
                        "step": step_num,
                        "tokens": tokens_num,
                        "tokens_formatted": tokens_formatted,
                        "mtime": mtime_str,
                        "is_active": is_active,
                        "project": proj_name,
                    }
                )
            except Exception:
                pass

        if registry_dirty:
            _save_projects_registry(reg)

        ckpts.sort(key=lambda x: (not x["is_active"], x["mtime"]), reverse=True)

        active_proj = getattr(pytorch_state, "active_project", "Triune-Base · Adaptive CentroidSteer")

        # Group into project clubs
        projects_dict = {}
        for c in ckpts:
            pname = c["project"]
            if pname not in projects_dict:
                projects_dict[pname] = {
                    "name": pname,
                    "count": 0,
                    "total_size_mb": 0.0,
                    "latest_step": None,
                    "latest_mtime": "",
                    "has_active": False,
                    "checkpoints": [],
                }
            pclub = projects_dict[pname]
            pclub["count"] += 1
            pclub["total_size_mb"] += c["size_mb"]
            if c["step"] is not None and (pclub["latest_step"] is None or c["step"] > pclub["latest_step"]):
                pclub["latest_step"] = c["step"]
            if not pclub["latest_mtime"] or c["mtime"] > pclub["latest_mtime"]:
                pclub["latest_mtime"] = c["mtime"]
            if c["is_active"]:
                pclub["has_active"] = True
            pclub["checkpoints"].append(c)

        for pobj in reg.get("projects", []):
            if isinstance(pobj, dict) and pobj.get("name") and pobj["name"] not in projects_dict:
                projects_dict[pobj["name"]] = {
                    "name": pobj["name"],
                    "count": 0,
                    "total_size_mb": 0.0,
                    "latest_step": None,
                    "latest_mtime": "",
                    "has_active": False,
                    "checkpoints": [],
                }

        projects_list = []
        for pname, pdata in projects_dict.items():
            tot_mb = round(pdata["total_size_mb"], 2)
            pdata["total_size_mb"] = tot_mb
            pdata["total_size_formatted"] = f"{tot_mb:.1f} MB" if tot_mb < 1024 else f"{(tot_mb / 1024):.2f} GB"
            pdata["is_current_active_project"] = pname == active_proj
            pdata["checkpoints"].sort(key=lambda x: (x["step"] or -1, x["mtime"]), reverse=True)
            projects_list.append(pdata)

        projects_list.sort(
            key=lambda x: (not x["is_current_active_project"], not x["has_active"], x["latest_mtime"]), reverse=True
        )

        return {
            "checkpoints": ckpts,
            "projects": projects_list,
            "active_project": active_proj,
            "active_checkpoint": pytorch_state.active_checkpoint if pytorch_state.weights_loaded else None,
            "current_step": pytorch_state.step,
        }

    @router.post("/v1/checkpoints/load")
    async def load_checkpoint_endpoint(req: CheckpointActionRequest) -> Any:
        """Load checkpoint weights into active engine."""
        raw_ckpt = str(req.checkpoint_path or req.filename or req.path or "").strip()
        return await load_model_checkpoint_endpoint(ModelLoadRequest(checkpoint_path=raw_ckpt))

    @router.post("/v1/checkpoints/save")
    async def save_checkpoint_endpoint(req: CheckpointSaveRequest) -> Dict[str, Any]:
        """Save active PyTorch weights to a new checkpoint."""
        return await save_training_checkpoint(name=req.name)

    @router.post("/v1/checkpoints/delete")
    async def delete_checkpoint_endpoint(req: CheckpointActionRequest) -> Dict[str, Any]:
        """Safely delete a checkpoint from checkpoints directory."""
        p = Path(req.checkpoint_path)
        if not p.is_file():
            return {"status": "error", "message": f"File not found: {req.checkpoint_path}"}
        resolved = p.resolve()
        allowed_roots = (Path("checkpoints").resolve(), Path("checkpoints_full").resolve())
        if not any(resolved.is_relative_to(root) for root in allowed_roots):
            return {"status": "error", "message": "Cannot delete files outside checkpoints directories."}
        try:
            resolved.unlink()
            reg = _get_projects_registry()
            if p.name in reg.get("assignments", {}):
                del reg["assignments"][p.name]
                _save_projects_registry(reg)
            log_msg = f"[CHECKPOINT] Deleted checkpoint {p.name}."
            pytorch_state.logs.insert(0, log_msg)
            if pytorch_state.active_checkpoint == p.name:
                pytorch_state.active_checkpoint = None
            _invalidate_model_scan_cache()
            return {"status": "success", "message": log_msg}
        except Exception as e:
            return {"status": "error", "message": f"Failed to delete: {e}"}

    @router.post("/v1/checkpoints/export")
    async def export_checkpoint_endpoint(req: CheckpointExportRequest) -> Dict[str, Any]:
        """Export the selected on-disk checkpoint, not whichever model is active."""
        checkpoint = Path(req.checkpoint_path).resolve()
        allowed_roots = (Path("checkpoints").resolve(), Path("checkpoints_full").resolve())
        if not checkpoint.is_file() or checkpoint.suffix.lower() != ".pt":
            return {"status": "error", "message": "Select an existing .pt checkpoint."}
        if not any(checkpoint.is_relative_to(root) for root in allowed_roots):
            return {"status": "error", "message": "Cannot export files outside the managed checkpoint directories."}
        if not HAS_TORCH:
            raise HTTPException(status_code=503, detail="Checkpoint export requires PyTorch.")
        try:
            payload = await asyncio.to_thread(torch.load, checkpoint, map_location="cpu", weights_only=True)
            state = payload.get("model_state", payload) if isinstance(payload, dict) else payload
            if not isinstance(state, dict):
                raise ValueError("Checkpoint does not contain a model state dictionary.")
            tensors: Dict[str, Any] = {}
            seen_storage = set()
            for key, value in state.items():
                if not isinstance(key, str) or not torch.is_tensor(value):
                    continue
                tensor = value.detach().to(device="cpu").contiguous()
                storage_id = tensor.untyped_storage().data_ptr()
                if storage_id in seen_storage:
                    tensor = tensor.clone()
                else:
                    seen_storage.add(storage_id)
                tensors[key] = tensor
            if not tensors:
                raise ValueError("Checkpoint contains no model tensors to export.")
            out_dir = Path("exports")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{checkpoint.stem}.safetensors"
            try:
                from safetensors.torch import save_file

                await asyncio.to_thread(save_file, tensors, str(out_file))
            except ImportError:
                from lucid_machines.export.exporter import _save_safetensors_fallback

                await asyncio.to_thread(_save_safetensors_fallback, tensors, out_file)
            size_bytes = out_file.stat().st_size
            _invalidate_model_scan_cache()
            return {
                "status": "success",
                "format": "safetensors",
                "source": str(checkpoint),
                "path": str(out_file),
                "size_bytes": size_bytes,
                "message": f"Exported checkpoint {checkpoint.name} to {out_file} ({round(size_bytes / (1024 * 1024), 2)} MB).",
            }
        except ImportError:
            return {
                "status": "error",
                "message": "SafeTensors export requires the 'safetensors' package; no file was written.",
            }
        except Exception as exc:
            return {"status": "error", "message": f"Checkpoint export failed: {exc}"}

    @router.post("/v1/checkpoints/projects")
    async def manage_projects_endpoint(req: ProjectActionRequest) -> Dict[str, Any]:
        """Create, switch active, rename, or delete projects."""
        reg = _get_projects_registry()
        projects = reg.setdefault("projects", [])
        assignments = reg.setdefault("assignments", {})

        if req.action == "set_active":
            pytorch_state.active_project = req.name
            pytorch_state._save_persisted_session_state()
            if not any(p.get("name") == req.name for p in projects if isinstance(p, dict)):
                projects.append({"name": req.name, "description": "Active training project"})
                _save_projects_registry(reg)
            return {"status": "success", "active_project": req.name, "message": f"Active project set to '{req.name}'."}

        elif req.action == "create":
            if any(p.get("name") == req.name for p in projects if isinstance(p, dict)):
                return {"status": "already_exists", "message": f"Project '{req.name}' already exists."}
            projects.append({"name": req.name, "description": "User created project"})
            _save_projects_registry(reg)
            return {"status": "success", "project": req.name, "message": f"Project '{req.name}' created."}

        elif req.action == "rename":
            if not req.new_name:
                return {"status": "error", "message": "new_name is required for rename action."}
            for p in projects:
                if isinstance(p, dict) and p.get("name") == req.name:
                    p["name"] = req.new_name
            for ckpt_k, proj_v in list(assignments.items()):
                if proj_v == req.name:
                    assignments[ckpt_k] = req.new_name
            if getattr(pytorch_state, "active_project", None) == req.name:
                pytorch_state.active_project = req.new_name
                pytorch_state._save_persisted_session_state()
            _save_projects_registry(reg)
            return {"status": "success", "message": f"Project renamed from '{req.name}' to '{req.new_name}'."}

        elif req.action == "delete":
            reg["projects"] = [p for p in projects if isinstance(p, dict) and p.get("name") != req.name]
            fallback_proj = "Triune-Base · Adaptive CentroidSteer"
            for ckpt_k, proj_v in list(assignments.items()):
                if proj_v == req.name:
                    assignments[ckpt_k] = fallback_proj
            if getattr(pytorch_state, "active_project", None) == req.name:
                pytorch_state.active_project = fallback_proj
                pytorch_state._save_persisted_session_state()
            _save_projects_registry(reg)
            return {"status": "success", "message": f"Project '{req.name}' deleted; checkpoints reassigned to default."}

        return {"status": "error", "message": f"Unknown action: {req.action}"}

    @router.post("/v1/checkpoints/assign_project")
    async def assign_project_endpoint(req: AssignProjectRequest) -> Dict[str, Any]:
        """Assign a checkpoint to a project club."""
        if _has_traversal_syntax(req.checkpoint_path):
            raise HTTPException(
                status_code=403,
                detail="Security restriction: path traversal is not permitted in checkpoint_path.",
            )
        filename = Path(req.checkpoint_path).name
        _register_checkpoint_project_assignment(filename, req.project_name)
        return {"status": "success", "filename": filename, "project": req.project_name}

    @router.post("/v1/checkpoints/prune_project")
    async def prune_project_endpoint(req: PruneProjectRequest) -> Dict[str, Any]:
        """Keep the newest N checkpoints in a project club and safely purge older ones."""
        reg = _get_projects_registry()
        assignments = reg.get("assignments", {})

        matching = []
        for cdir in ("checkpoints", "checkpoints_full"):
            p = Path(cdir)
            if p.is_dir():
                for f in p.glob("*.pt"):
                    try:
                        pname = assignments.get(
                            f.name, _infer_project_for_checkpoint(f.name, f.stat().st_size / (1024 * 1024), None)
                        )
                        if pname == req.project_name:
                            import re

                            step_match = re.search(r"step_(\d+)", f.name)
                            step_num = int(step_match.group(1)) if step_match else 0
                            matching.append(
                                {
                                    "path": f,
                                    "name": f.name,
                                    "step": step_num,
                                    "mtime": f.stat().st_mtime,
                                    "size_mb": f.stat().st_size / (1024 * 1024),
                                    "is_active": bool(
                                        pytorch_state.weights_loaded and pytorch_state.active_checkpoint == f.name
                                    ),
                                }
                            )
                    except Exception:
                        pass

        matching.sort(key=lambda x: (x["step"], x["mtime"]), reverse=True)
        keep_count = max(1, req.keep_latest)
        to_prune = matching[keep_count:]
        deleted_count = 0
        freed_mb = 0.0

        for item in to_prune:
            if item["is_active"]:
                continue
            try:
                item["path"].unlink()
                freed_mb += item["size_mb"]
                deleted_count += 1
                if item["name"] in assignments:
                    del assignments[item["name"]]
            except Exception:
                pass

        _save_projects_registry(reg)
        freed_str = f"{freed_mb:.1f} MB" if freed_mb < 1024 else f"{(freed_mb / 1024):.2f} GB"
        log_msg = f"[PRUNE] Project '{req.project_name}': kept {min(len(matching), keep_count)}, pruned {deleted_count} older checkpoints (freed {freed_str})."
        pytorch_state.logs.insert(0, log_msg)
        return {
            "status": "success",
            "project": req.project_name,
            "kept": min(len(matching), keep_count),
            "deleted": deleted_count,
            "freed_mb": round(freed_mb, 2),
            "freed_formatted": freed_str,
            "message": log_msg,
        }

    @router.get("/v1/chat/sessions")
    async def list_chat_sessions_endpoint() -> Dict[str, Any]:
        """List all saved multi-turn conversation sessions."""
        return {"sessions": _get_chat_sessions()}

    @router.post("/v1/chat/sessions")
    async def save_chat_session_endpoint(req: ChatSessionSaveRequest) -> Dict[str, Any]:
        """Save or update a conversation session with message history."""
        sessions = _get_chat_sessions()
        import datetime

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

        found = False
        for s in sessions:
            if s.get("id") == req.id:
                s["title"] = req.title or s.get("title", "New Conversation")
                s["messages"] = req.messages
                s["updated_at"] = now_iso
                found = True
                break
        if not found:
            sessions.insert(
                0,
                {
                    "id": req.id,
                    "title": req.title or "New Conversation",
                    "messages": req.messages,
                    "created_at": req.created_at or now_iso,
                    **{key: getattr(req, key) for key in ("parentSessionId", "parentSessionTitle", "parentTurn")
                       if getattr(req, key) is not None},
                    "updated_at": now_iso,
                },
            )
        _save_chat_sessions(sessions)
        return {"status": "success", "id": req.id, "title": req.title}

    @router.delete("/v1/chat/sessions/{session_id}")
    async def delete_chat_session_endpoint(session_id: str) -> Dict[str, Any]:
        """Delete a conversation session by ID."""
        sessions = _get_chat_sessions()
        filtered = [s for s in sessions if s.get("id") != session_id]
        _save_chat_sessions(filtered)
        return {"status": "success", "session_id": session_id, "message": f"Deleted session {session_id}"}

    class ModelExportRequest(BaseModel):
        model_id: str = "triune-base"
        format: str = "safetensors"
        output_dir: str = "exports"

    class ModelUpgradeRequest(BaseModel):
        model_name: str = "llama-3-8b"
        source_type: Optional[str] = "dense_transformer"
        reflex_ratio: Optional[float] = 0.25
        limbic_experts: Optional[int] = 8
        cortex_gla: Optional[bool] = True
        apply_as_active: Optional[bool] = False
        transfer_weights: Optional[bool] = False
        transfer_mode: Optional[str] = "early_exit"
        quantize: Optional[str] = None
        disk_stream: Optional[bool] = False
        disk_cache_dir: Optional[str] = None
        rank: Optional[int] = 64
        use_jev: Optional[bool] = True
        jev_threshold: Optional[float] = 0.85
        calibrate: Optional[bool] = False

    class ModelDistillRequest(BaseModel):
        teacher_source: Optional[str] = None
        prompts: Optional[List[str]] = None
        steps: int = 3
        lr: float = 1e-4
        temperature: float = 2.0
        max_length: int = 128

    class AgentRunRequest(BaseModel):
        goal: str
        model: Optional[str] = None
        persona: Optional[str] = "auto"
        reasoning_depth: Optional[str] = "auto"
        max_steps: int = 8
        allow_writes: bool = False

    class AgentOrchestrateRequest(BaseModel):
        goal: str
        personas: List[str] = ["architect", "engineer", "sentinel"]
        mode: str = "parallel"
        max_workers: int = 4
        max_steps: int = 6
        model: Optional[str] = None
        allow_writes: bool = False

    class AgentMemoryRequest(BaseModel):
        key: str
        value: str
        category: str = "preference"
        priority: int = 8

    class AgentPersonaRequest(BaseModel):
        name: str
        title: Optional[str] = None
        system_prompt: Optional[str] = None
        default_depth: str = "limbic"
        temperature: float = 0.35

    class AgentSkillCreateRequest(BaseModel):
        name: str
        description: str
        instructions: str = ""
        triggers: Optional[List[str]] = None
        helper_code: Optional[str] = None

    class TokenizeRequest(BaseModel):
        text: str

    class UninstallModuleRequest(BaseModel):
        id: str

    class BYOKSaveRequest(BaseModel):
        keys: Dict[str, str]

    class BYOKTestRequest(BaseModel):
        provider: str
        key: str

    @router.post("/v1/sandbox/run")
    async def run_sandbox_code(req: SandboxRunRequest, request: Request) -> Dict[str, Any]:
        """Run restricted Python code; remote callers must explicitly opt in."""
        from lucid_machines.api.server import _get_env, _is_trusted_loopback_peer

        peer = request.client.host if request.client else None
        allow_remote = _get_env("ALLOW_REMOTE_SANDBOX").strip().lower() in {"1", "true", "yes"}
        is_loopback = _is_trusted_loopback_peer(peer, request.headers)
        if not is_loopback and not allow_remote:
            raise HTTPException(
                status_code=403,
                detail="Python execution is limited to local clients. Direct remote use requires a valid LUCID_MACHINES_API_TOKEN and LUCID_MACHINES_ALLOW_REMOTE_SANDBOX=1.",
            )
        t0 = time.perf_counter()
        try:
            res = await asyncio.to_thread(sandbox.execute_code, req.code)
            t1 = time.perf_counter()
            exec_time = round(t1 - t0, 4)
            if res.get("success", False):
                out = res.get("stdout") or res.get("result") or ""
                exported = [
                    f"{k} = {v}" for k, v in res.items() if k not in ("success", "stdout", "stderr", "result", "error")
                ]
                if exported:
                    out = (out + "\n" if out else "") + "\n".join(exported)
                return {
                    "success": True,
                    "output": out or "Code executed successfully with no stdout output.",
                    "exec_time_sec": exec_time,
                }
            else:
                return {
                    "success": False,
                    "error": res.get("error", "Execution failed"),
                    "output": res.get("stderr", ""),
                }
        except Exception as err:
            return {"success": False, "error": str(err), "output": ""}

    # System Scanner & Config Endpoints
    @router.get("/v1/system/scan")
    async def get_system_scan() -> Dict[str, Any]:
        """Perform comprehensive auto-scan of system hardware, CUDA, Python, and installed packages."""
        return await asyncio.to_thread(module_manager.scan_hardware_and_software)

    def _mask_secret(val: Any) -> str:
        if not val or not isinstance(val, str):
            return ""
        val = val.strip()
        if not val:
            return ""
        if len(val) <= 8:
            return "********"
        return f"{val[:3]}...{val[-4:]}"

    def _is_masked(val: Any) -> bool:
        if not val or not isinstance(val, str):
            return False
        return "..." in val or "********" in val or val.startswith("***")

    @router.get("/v1/system/config")
    async def get_system_config() -> Dict[str, Any]:
        """Load user configuration with sensitive tokens and BYOK credentials securely masked."""
        raw_cfg = await asyncio.to_thread(module_manager.get_config)
        cfg = dict(raw_cfg)
        for tok_key in ("github_token", "hf_token"):
            if tok_key in cfg and cfg[tok_key]:
                cfg[tok_key] = _mask_secret(cfg[tok_key])
        if "byok_keys" in cfg and isinstance(cfg["byok_keys"], dict):
            masked_byok = {}
            for k, v in cfg["byok_keys"].items():
                masked_byok[k] = _mask_secret(v)
            cfg["byok_keys"] = masked_byok
        return cfg

    @router.post("/v1/system/config")
    async def save_system_config(req: Dict[str, Any]) -> Dict[str, Any]:
        """Save updated user configuration while preserving original secrets if masked values passed."""
        current = await asyncio.to_thread(module_manager.get_config)
        clean_req = dict(req)
        for tok_key in ("github_token", "hf_token"):
            if tok_key in clean_req and _is_masked(clean_req[tok_key]):
                clean_req[tok_key] = current.get(tok_key, "")
        if "byok_keys" in clean_req and isinstance(clean_req["byok_keys"], dict):
            existing_byok = current.get("byok_keys", {})
            clean_byok = dict(clean_req["byok_keys"])
            for k, v in clean_byok.items():
                if _is_masked(v):
                    clean_byok[k] = existing_byok.get(k, "")
            clean_req["byok_keys"] = clean_byok
        try:
            saved_cfg = await asyncio.to_thread(module_manager.save_config, clean_req)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        response = dict(saved_cfg)
        for tok_key in ("github_token", "hf_token"):
            if tok_key in response and response[tok_key]:
                response[tok_key] = _mask_secret(response[tok_key])
        if isinstance(response.get("byok_keys"), dict):
            response["byok_keys"] = {key: _mask_secret(value) for key, value in response["byok_keys"].items()}
        return response

    # Modules & Repos Marketplace Endpoints
    @router.get("/v1/modules/search")
    async def search_modules(q: str = "", type: str = "all", source: str = "all") -> Dict[str, Any]:
        """Search curated registry, GitHub, and Hugging Face Hub for available modules."""
        return await asyncio.to_thread(module_manager.search_marketplace, q, type, source)

    @router.get("/v1/modules/installed")
    async def list_installed_modules() -> List[Dict[str, Any]]:
        """List currently installed modules with live disk inspection and Git metadata."""
        return await asyncio.to_thread(module_manager.get_installed_modules)

    @router.get("/v1/modules/updates")
    async def check_module_updates() -> List[Dict[str, Any]]:
        """Check all installed modules for version updates."""
        return await asyncio.to_thread(module_manager.check_updates)

    @router.post("/v1/modules/clone")
    async def clone_module_repo(req: Dict[str, Any]) -> Dict[str, Any]:
        """Clone any Git or Hugging Face repository, inspect contents, and register DAG nodes."""
        url = req.get("url") or req.get("repo_url", "")
        mod_type = req.get("type", "auto")
        branch = req.get("branch", "main")
        name = req.get("name")
        return await asyncio.to_thread(module_manager.clone_repository, url, mod_type, branch, name)

    @router.post("/v1/modules/pull")
    async def pull_module_repo(req: Dict[str, Any]) -> Dict[str, Any]:
        """Perform git pull on a cloned repository to synchronize upstream commits."""
        module_id = req.get("id") or req.get("module_id", "")
        return await asyncio.to_thread(module_manager.git_pull, module_id)

    @router.post("/v1/modules/activate")
    async def activate_module_endpoint(req: Dict[str, Any]) -> Dict[str, Any]:
        """Activate an installed module, discover and register DAG nodes, or bind weights/datasets."""
        module_id = req.get("id") or req.get("module_id", "")
        mods = module_manager.get_installed_modules()
        mod = next((m for m in mods if m["id"] == module_id), None)
        if not mod:
            return {"status": "error", "message": f"Module {module_id} not found."}

        mod_type = mod.get("type", "general")
        expected_path = module_manager._module_path(module_id)
        try:
            p = Path(mod.get("installed_at", "")).resolve()
        except (OSError, RuntimeError):
            return {"status": "error", "message": "Module installation path is invalid."}
        if expected_path is None or p != expected_path or not p.is_dir():
            return {"status": "error", "message": "Module path is outside the managed extensions directory."}
        res: Dict[str, Any] = {"status": "success", "type": mod_type, "name": mod["name"]}

        if mod_type == "plugin" or mod.get("registered_nodes"):
            is_trusted_curated = str(mod.get("download_url", "")).startswith("builtin://")
            if not is_trusted_curated and req.get("confirm_untrusted") is not True:
                return {
                    "status": "confirmation_required",
                    "message": (
                        "This third-party plugin runs Python code inside the Triune process with the "
                        "current user's permissions. Review its source before explicitly activating it."
                    ),
                }
            nodes = await asyncio.to_thread(
                module_manager.discover_and_register_nodes, p, trusted=is_trusted_curated
            )
            if not nodes and not is_trusted_curated:
                return {
                    "status": "error",
                    "type": mod_type,
                    "name": mod["name"],
                    "message": (
                        "No verified DAG plugin nodes were registered. External plugins need a "
                        "trusted Ed25519-signed version-1 manifest, matching entrypoint hashes, "
                        "and must pass the strict safety checks."
                    ),
                }
            await asyncio.to_thread(module_manager.update_module_registered_nodes, module_id, list(nodes))
            res["message"] = f"Activated plugin! {len(nodes)} DAG node(s) registered in Studio."
            res["registered_nodes"] = nodes
        elif mod_type == "model":
            weights = mod.get("artifacts", {}).get("weights", [])
            if weights:
                w_path = p / weights[0]
                if w_path.is_file() and w_path.suffix.lower() in {".pt", ".bin", ".safetensors", ".ckpt"}:
                    pytorch_state.active_checkpoint = w_path.name
                    pytorch_state._save_persisted_session_state()
                    res["active_checkpoint"] = w_path.name
            res["message"] = f"Model weights registered ({', '.join(weights) if weights else 'available in engine'})."
        elif mod_type == "adapter":
            adapter_info = {
                "id": mod["id"],
                "name": mod["name"],
                "path": str(p).replace("\\", "/"),
                "rank": 16,
                "alpha": 32.0,
                "quantization": "4-bit NVFP4",
            }
            pytorch_state.active_adapter = adapter_info
            pytorch_state._save_persisted_session_state()
            res["active_adapter"] = adapter_info
            res["message"] = f"LoRA adapter '{mod['name']}' attached to active engine at {p}."
        elif mod_type == "dataset":
            datasets = mod.get("artifacts", {}).get("datasets", [])
            if datasets:
                d_path = p / datasets[0]
                if d_path.is_file():
                    pytorch_state.load_training_data(str(d_path))
                    res["dataset_name"] = pytorch_state.dataset_name
            res["message"] = f"Dataset active ({datasets[0] if datasets else 'ready for streaming'})."
        else:
            res["message"] = f"Module {mod['name']} active in Studio."
        return res

    @router.post("/v1/modules/install")
    async def install_module_endpoint(req: Dict[str, Any]) -> Dict[str, Any]:
        """Install or update a module from curated registry or GitHub."""
        return await asyncio.to_thread(module_manager.install_module, req)

    @router.post("/v1/modules/uninstall")
    async def uninstall_module_endpoint(req: UninstallModuleRequest) -> Dict[str, Any]:
        """Uninstall a module and remove its directory."""
        return await asyncio.to_thread(module_manager.uninstall_module, req.id)

    @router.post("/v1/modules/scan_local")
    async def scan_local_workspace(req: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Scan workspace for Python scripts defining custom DAG nodes and register them."""
        path = (req or {}).get("path")
        return await asyncio.to_thread(module_manager.scan_workspace_plugins, path)

    @router.post("/v1/modules/create_plugin")
    async def create_plugin_template_endpoint(req: Dict[str, Any]) -> Dict[str, Any]:
        """Create a boilerplate Python plugin file with @register_node decorator."""
        name = req.get("name", "CustomNode")
        category = req.get("category", "Custom")
        dest = req.get("destination_dir")
        return await asyncio.to_thread(module_manager.create_custom_plugin_template, name, category, dest)

    # Engine Turbo Mode & Custom Kernel Accelerator Endpoints
    class TurboModeRequest(BaseModel):
        enabled: bool = True

    class BenchmarkRunRequest(BaseModel):
        mode: str = "quick"
        persist: bool = False

    _latest_live_benchmark_lock = threading.Lock()
    _latest_live_benchmark: Optional[Dict[str, Any]] = None

    def _measure_kernel_op(fn, *, use_cuda: bool, warmup: int, reps: int) -> tuple[float, Optional[float]]:
        """Execute warmup + timed reps for a callable and return (mean_ms, peak_delta_vram_mb)."""
        for _ in range(warmup):
            fn()
        if use_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_alloc = torch.cuda.memory_allocated()
            t0 = time.perf_counter()
            for _ in range(reps):
                fn()
            torch.cuda.synchronize()
            elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, reps)
            peak_delta = max(0.0, (torch.cuda.max_memory_allocated() - base_alloc) / (1024.0 * 1024.0))
            return round(elapsed_ms, 4), round(peak_delta, 3)

        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, reps)
        return round(elapsed_ms, 4), None

    def _execute_live_kernel_benchmarks(mode: str = "quick") -> Dict[str, Any]:
        """Run genuine micro-benchmarks across all 7 Triune kernels against PyTorch (and External Baseline if CUDA+available)."""
        if not HAS_TORCH:
            return {
                "status": "unavailable",
                "source": "live_api_runner",
                "measured_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "device": "Host UI Mode",
                "device_type": "none",
                "dtype": "none",
                "backend": "unavailable",
                "vram_measured": False,
                "triune_kernel_path": None,
                "external_baseline": {
                    "status": "unavailable",
                    "available": False,
                    "speedup": None,
                    "vram_reduction_pct": None,
                    "total_time_ms": None,
                    "reason": "PyTorch is not installed in the current process.",
                },
                "standard_pytorch": None,
                "per_kernel_timings": {},
                "benchmarks_vs_baselines": {
                    "status": "unavailable",
                    "message": "PyTorch is not available in the current runtime.",
                },
                "message": "PyTorch is not available in the current runtime.",
            }

        from lucid_machines.kernels import (
            chunked_cross_entropy_from_hidden,
            fast_chunk_gla,
            fast_lora_forward,
            fast_rmsnorm,
            fast_rope,
            fast_swiglu,
            fast_zeropower_via_newtonschulz5,
            get_kernel_backend,
        )

        mode_norm = "full" if str(mode or "quick").strip().lower() == "full" else "quick"
        use_cuda = bool(torch.cuda.is_available())
        device = torch.device("cuda:0" if use_cuda else "cpu")
        if use_cuda and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
            dtype_name = "bfloat16"
        else:
            dtype = torch.float32
            dtype_name = "float32"

        warmup = 4 if mode_norm == "full" else 2
        reps = 10 if mode_norm == "full" else 5
        measured_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"

        if use_cuda:
            ce_n, ce_d, ce_v = (2048, 512, 16384) if mode_norm == "full" else (1024, 256, 8192)
            norm_b, norm_s, norm_d = (8, 512, 1024) if mode_norm == "full" else (4, 256, 512)
            gla_b, gla_t, gla_h, gla_hd = (2, 256, 4, 64) if mode_norm == "full" else (1, 128, 4, 64)
            muon_m, muon_n = (256, 256) if mode_norm == "full" else (128, 128)
            lora_n, lora_in, lora_out, lora_r = (1024, 512, 512, 16) if mode_norm == "full" else (512, 256, 256, 16)
        else:
            ce_n, ce_d, ce_v = (512, 128, 4096) if mode_norm == "full" else (256, 128, 2048)
            norm_b, norm_s, norm_d = (4, 128, 256) if mode_norm == "full" else (2, 64, 256)
            gla_b, gla_t, gla_h, gla_hd = (1, 128, 4, 32) if mode_norm == "full" else (1, 64, 2, 32)
            muon_m, muon_n = (128, 128) if mode_norm == "full" else (64, 64)
            lora_n, lora_in, lora_out, lora_r = (256, 256, 256, 16) if mode_norm == "full" else (128, 128, 128, 8)

        import sys

        external_ce_fn = None
        external_norm_fn = None
        external_swiglu_fn = None
        if not use_cuda:
            external_reason = "CPU host mode"
        elif mode_norm != "full" and "unsloth" not in sys.modules:
            external_reason = "External Baseline comparison deferred in quick mode (pass mode='full' to benchmark External Baseline)."
        else:
            external_reason = "external baseline not installed"
            try:
                from unsloth.kernels.cross_entropy_loss import fast_cross_entropy_loss as _u_ce

                external_ce_fn = _u_ce
            except Exception as exc:
                external_reason = str(exc)
            try:
                from unsloth.kernels.rms_layernorm import fast_rms_layernorm as _u_norm

                external_norm_fn = _u_norm
            except Exception:
                pass
            try:
                from unsloth.kernels.swiglu import swiglu_fg_kernel as _u_swiglu

                external_swiglu_fn = _u_swiglu
            except Exception:
                pass

        per_kernel: Dict[str, Dict[str, Any]] = {}

        def _record_kernel(
            key: str,
            triune_fn,
            pytorch_fn,
            external_fn=None,
        ) -> None:
            t_ms, t_vram = _measure_kernel_op(triune_fn, use_cuda=use_cuda, warmup=warmup, reps=reps)
            p_ms, p_vram = _measure_kernel_op(pytorch_fn, use_cuda=use_cuda, warmup=warmup, reps=reps)
            u_ms: Optional[float] = None
            u_vram: Optional[float] = None
            if external_fn is not None:
                try:
                    u_ms, u_vram = _measure_kernel_op(external_fn, use_cuda=use_cuda, warmup=warmup, reps=reps)
                except Exception:
                    u_ms, u_vram = None, None
            speedup = round(p_ms / max(t_ms, 1e-6), 3) if t_ms > 0 else None
            vram_saved = None
            if use_cuda and p_vram is not None and t_vram is not None and p_vram > 0:
                vram_saved = round(((p_vram - t_vram) / p_vram) * 100.0, 2)
            per_kernel[key] = {
                "status": "measured",
                "triune_ms": t_ms,
                "pytorch_ms": p_ms,
                "external_ms": u_ms,
                "speedup_vs_pytorch": speedup,
                "triune_vram_mb": t_vram,
                "pytorch_vram_mb": p_vram,
                "external_vram_mb": u_vram,
                "vram_saved_pct": vram_saved,
                "measured_at": measured_at,
            }

        with torch.no_grad():
            # 1. fast_cross_entropy
            ce_h = torch.randn(ce_n, ce_d, device=device, dtype=dtype)
            ce_w = torch.randn(ce_v, ce_d, device=device, dtype=dtype)
            ce_y = torch.randint(0, ce_v, (ce_n,), device=device, dtype=torch.long)

            def _triune_ce():
                return chunked_cross_entropy_from_hidden(ce_h, ce_w, ce_y, chunk_size=max(128, ce_n // 2), force_chunked=True)

            def _pytorch_ce():
                logits = torch.nn.functional.linear(ce_h, ce_w)
                return torch.nn.functional.cross_entropy(logits.float(), ce_y)

            _external_ce = None
            if external_ce_fn is not None:
                def _external_ce_call():
                    logits = torch.nn.functional.linear(ce_h, ce_w)
                    return external_ce_fn(logits.unsqueeze(0), ce_y.unsqueeze(0))

                _external_ce = _external_ce_call

            _record_kernel("fast_cross_entropy", _triune_ce, _pytorch_ce, _external_ce)

            # 2. fast_rmsnorm
            rn_x = torch.randn(norm_b, norm_s, norm_d, device=device, dtype=dtype)
            rn_w = torch.ones(norm_d, device=device, dtype=dtype)

            def _triune_rn():
                return fast_rmsnorm(rn_x, rn_w, 1e-6)

            def _pytorch_rn():
                xf = rn_x.float()
                return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(rn_x.dtype) * rn_w

            _external_rn = None
            if external_norm_fn is not None:
                class _NormStub:
                    def __init__(self, w):
                        self.weight = w
                        self.variance_epsilon = 1e-6

                _rn_stub = _NormStub(rn_w)
                _external_rn = lambda: external_norm_fn(_rn_stub, rn_x)

            _record_kernel("fast_rmsnorm", _triune_rn, _pytorch_rn, _external_rn)

            # 3. fast_swiglu
            sw_g = torch.randn(norm_b, norm_s, norm_d * 2, device=device, dtype=dtype)
            sw_u = torch.randn(norm_b, norm_s, norm_d * 2, device=device, dtype=dtype)

            def _triune_sw():
                return fast_swiglu(sw_g, sw_u)

            def _pytorch_sw():
                return torch.nn.functional.silu(sw_g) * sw_u

            _external_sw = (lambda: external_swiglu_fn(sw_g, sw_u)) if external_swiglu_fn is not None else None
            _record_kernel("fast_swiglu", _triune_sw, _pytorch_sw, _external_sw)

            # 4. fast_gla
            gl_q = torch.randn(gla_b, gla_t, gla_h, gla_hd, device=device, dtype=dtype)
            gl_k = torch.randn(gla_b, gla_t, gla_h, gla_hd, device=device, dtype=dtype)
            gl_v = torch.randn(gla_b, gla_t, gla_h, gla_hd, device=device, dtype=dtype)
            gl_g = -torch.rand(gla_b, gla_t, gla_h, gla_hd, device=device, dtype=dtype)

            def _triune_gla():
                return fast_chunk_gla(gl_q, gl_k, gl_v, gl_g, chunk_size=min(64, gla_t))

            def _pytorch_gla():
                return torch.nn.functional.scaled_dot_product_attention(
                    gl_q.transpose(1, 2), gl_k.transpose(1, 2), gl_v.transpose(1, 2), is_causal=True
                )

            _record_kernel("fast_gla", _triune_gla, _pytorch_gla)

            # 5. fast_rope
            rp_q = torch.randn(gla_b, gla_h, gla_t, gla_hd, device=device, dtype=dtype)
            rp_k = torch.randn(gla_b, gla_h, gla_t, gla_hd, device=device, dtype=dtype)
            rp_cos = torch.ones(gla_t, gla_hd, device=device, dtype=dtype)
            rp_sin = torch.zeros(gla_t, gla_hd, device=device, dtype=dtype)
            rp_cos_4d = rp_cos.unsqueeze(0).unsqueeze(1)
            rp_sin_4d = rp_sin.unsqueeze(0).unsqueeze(1)

            def _triune_rope():
                return fast_rope(rp_q, rp_k, rp_cos, rp_sin)

            def _pytorch_rope():
                q1, q2 = rp_q.chunk(2, dim=-1)
                k1, k2 = rp_k.chunk(2, dim=-1)
                qr = rp_q * rp_cos_4d + torch.cat((-q2, q1), dim=-1) * rp_sin_4d
                kr = rp_k * rp_cos_4d + torch.cat((-k2, k1), dim=-1) * rp_sin_4d
                return qr, kr

            _record_kernel("fast_rope", _triune_rope, _pytorch_rope)

            # 6. fast_muon
            mu_g = torch.randn(muon_m, muon_n, device=device, dtype=dtype)

            def _triune_muon():
                return fast_zeropower_via_newtonschulz5(mu_g)

            def _pytorch_muon():
                u, _, vh = torch.linalg.svd(mu_g.float(), full_matrices=False)
                return (u @ vh).to(mu_g.dtype)

            _record_kernel("fast_muon", _triune_muon, _pytorch_muon)

            # 7. fast_lora
            lr_x = torch.randn(lora_n, lora_in, device=device, dtype=dtype)
            lr_a = torch.randn(lora_r, lora_in, device=device, dtype=dtype)
            lr_b = torch.randn(lora_out, lora_r, device=device, dtype=dtype)

            def _triune_lora():
                return fast_lora_forward(lr_x, lr_a, lr_b, 2.0)

            def _pytorch_lora():
                return 2.0 * torch.matmul(torch.matmul(lr_x, lr_a.t()), lr_b.t())

            _record_kernel("fast_lora", _triune_lora, _pytorch_lora)

        total_triune_ms = round(sum(float(v["triune_ms"]) for v in per_kernel.values()), 3)
        total_pytorch_ms = round(sum(float(v["pytorch_ms"]) for v in per_kernel.values()), 3)
        overall_speedup = round(total_pytorch_ms / max(total_triune_ms, 1e-6), 3)

        triune_vram_vals = [float(v["triune_vram_mb"]) for v in per_kernel.values() if v["triune_vram_mb"] is not None]
        pytorch_vram_vals = [float(v["pytorch_vram_mb"]) for v in per_kernel.values() if v["pytorch_vram_mb"] is not None]
        triune_peak_vram = round(max(triune_vram_vals), 3) if triune_vram_vals else None
        pytorch_peak_vram = round(max(pytorch_vram_vals), 3) if pytorch_vram_vals else None
        triune_total_vram = sum(triune_vram_vals) if triune_vram_vals else 0.0
        pytorch_total_vram = sum(pytorch_vram_vals) if pytorch_vram_vals else 0.0
        triune_vram_red_pct = (
            round(((pytorch_total_vram - triune_total_vram) / pytorch_total_vram) * 100.0, 2)
            if (use_cuda and pytorch_total_vram > 0.0)
            else None
        )

        external_matched = [v for v in per_kernel.values() if v.get("external_ms") is not None]
        if external_matched:
            u_total_ms = round(sum(float(v["external_ms"]) for v in external_matched), 3)
            p_matched_ms = sum(float(v["pytorch_ms"]) for v in external_matched)
            u_speedup = round(p_matched_ms / max(u_total_ms, 1e-6), 3)
            u_vram_vals = [float(v["external_vram_mb"]) for v in external_matched if v.get("external_vram_mb") is not None]
            p_u_vram_vals = [float(v["pytorch_vram_mb"]) for v in external_matched if v.get("pytorch_vram_mb") is not None]
            u_vram_red_pct = (
                round(((sum(p_u_vram_vals) - sum(u_vram_vals)) / sum(p_u_vram_vals)) * 100.0, 2)
                if (use_cuda and p_u_vram_vals and sum(p_u_vram_vals) > 0.0)
                else None
            )
            external_baseline = {
                "status": "measured",
                "available": True,
                "kernels_measured": len(external_matched),
                "speedup": u_speedup,
                "vram_reduction_pct": u_vram_red_pct,
                "total_time_ms": u_total_ms,
                "peak_vram_mb": round(max(u_vram_vals), 3) if u_vram_vals else None,
            }
        else:
            u_speedup = None
            u_vram_red_pct = None
            external_baseline = {
                "status": "unavailable",
                "available": False,
                "speedup": None,
                "vram_reduction_pct": None,
                "total_time_ms": None,
                "reason": external_reason,
            }

        benchmarks_vs_baselines = {
            "status": "measured",
            "source": "live_api_runner",
            "device": device_name,
            "measured_at": measured_at,
            "triune_native_speedup": overall_speedup,
            "triune_vram_reduction_pct": triune_vram_red_pct,
            "external_speedup": u_speedup,
            "external_vram_reduction_pct": u_vram_red_pct,
            "vanilla_pytorch_speedup": 1.0,
        }

        return {
            "status": "measured",
            "source": "live_api_runner",
            "mode": mode_norm,
            "measured_at": measured_at,
            "device": device_name,
            "device_type": "cuda" if use_cuda else "cpu",
            "dtype": dtype_name,
            "backend": get_kernel_backend(),
            "vram_measured": use_cuda,
            "triune_kernel_path": {
                "status": "measured",
                "speedup": overall_speedup,
                "total_time_ms": total_triune_ms,
                "peak_vram_mb": triune_peak_vram,
                "vram_reduction_pct": triune_vram_red_pct,
            },
            "external_baseline": external_baseline,
            "standard_pytorch": {
                "status": "measured",
                "speedup": 1.0,
                "total_time_ms": total_pytorch_ms,
                "peak_vram_mb": pytorch_peak_vram,
                "vram_reduction_pct": 0.0 if use_cuda else None,
            },
            "per_kernel_timings": per_kernel,
            "benchmarks_vs_baselines": benchmarks_vs_baselines,
        }

    def _normalize_benchmark_artifact(raw: Dict[str, Any], results_path: Path) -> Dict[str, Any]:
        """Normalize benchmarks/benchmark_results.json while preserving its 5 raw benchmark sections."""
        mtime_iso = datetime.fromtimestamp(results_path.stat().st_mtime, tz=timezone.utc).isoformat().replace(
            "+00:00", "Z"
        )
        ce_rows = (raw.get("cross_entropy") or {}).get("results") or []
        ce_last = ce_rows[-1] if ce_rows else {}
        gla_rows = (raw.get("attention_scaling") or {}).get("results") or []
        gla_last = gla_rows[-1] if gla_rows else {}
        opt = raw.get("optimizer") or {}
        fused = raw.get("fused_activations") or {}

        per_kernel: Dict[str, Dict[str, Any]] = {}
        if ce_last:
            per_kernel["fast_cross_entropy"] = {
                "status": "measured",
                "triune_ms": ce_last.get("triune_time_ms"),
                "pytorch_ms": ce_last.get("standard_time_ms"),
                "external_ms": ce_last.get("unsloth_time_ms"),
                "speedup_vs_pytorch": ce_last.get("speedup"),
                "triune_vram_mb": ce_last.get("triune_vram_mb"),
                "pytorch_vram_mb": ce_last.get("standard_vram_mb"),
                "external_vram_mb": ce_last.get("unsloth_vram_mb"),
                "vram_saved_pct": ce_last.get("vram_saved_pct"),
                "measured_at": mtime_iso,
            }
        if fused:
            rn_p = fused.get("pytorch_rms_norm_time_ms") or fused.get("standard_norm_time_ms")
            rn_t = fused.get("triune_norm_time_ms")
            per_kernel["fast_rmsnorm"] = {
                "status": "measured",
                "triune_ms": rn_t,
                "pytorch_ms": rn_p,
                "external_ms": fused.get("unsloth_norm_time_ms"),
                "speedup_vs_pytorch": round(float(rn_p) / max(float(rn_t), 1e-6), 3) if (rn_p and rn_t) else fused.get("norm_speedup"),
                "triune_vram_mb": fused.get("triune_norm_vram_mb"),
                "pytorch_vram_mb": fused.get("standard_norm_vram_mb"),
                "external_vram_mb": fused.get("unsloth_norm_vram_mb"),
                "vram_saved_pct": fused.get("norm_vram_saved_pct"),
                "measured_at": mtime_iso,
            }
            sw_p = fused.get("standard_swiglu_time_ms")
            sw_t = fused.get("triune_swiglu_time_ms")
            sw_p_v = fused.get("standard_swiglu_vram_mb")
            sw_t_v = fused.get("triune_swiglu_vram_mb")
            per_kernel["fast_swiglu"] = {
                "status": "measured",
                "triune_ms": sw_t,
                "pytorch_ms": sw_p,
                "external_ms": fused.get("unsloth_swiglu_time_ms"),
                "speedup_vs_pytorch": fused.get("swiglu_speedup"),
                "triune_vram_mb": sw_t_v,
                "pytorch_vram_mb": sw_p_v,
                "external_vram_mb": fused.get("unsloth_swiglu_vram_mb"),
                "vram_saved_pct": round(((float(sw_p_v) - float(sw_t_v)) / float(sw_p_v)) * 100.0, 2)
                if (sw_p_v and sw_t_v is not None)
                else None,
                "measured_at": mtime_iso,
            }
        if gla_last:
            per_kernel["fast_gla"] = {
                "status": "measured",
                "triune_ms": gla_last.get("triune_gla_time_ms"),
                "pytorch_ms": gla_last.get("standard_time_ms"),
                "external_ms": None,
                "speedup_vs_pytorch": gla_last.get("speedup"),
                "triune_vram_mb": gla_last.get("triune_vram_mb"),
                "pytorch_vram_mb": gla_last.get("standard_vram_mb"),
                "external_vram_mb": None,
                "vram_saved_pct": gla_last.get("vram_saved_pct"),
                "measured_at": mtime_iso,
            }
        if opt:
            m_t = opt.get("muon_step_ms")
            s_p = opt.get("standard_svd_ms")
            per_kernel["fast_muon"] = {
                "status": "measured",
                "triune_ms": m_t,
                "pytorch_ms": s_p,
                "external_ms": None,
                "speedup_vs_pytorch": round(float(s_p) / max(float(m_t), 1e-6), 3) if (m_t and s_p) else opt.get("subspace_algo_speedup"),
                "triune_vram_mb": opt.get("centroid_steer_state_mb"),
                "pytorch_vram_mb": opt.get("adamw_fp32_state_mb"),
                "external_vram_mb": None,
                "vram_saved_pct": opt.get("memory_reduction_vs_fp32_pct"),
                "measured_at": mtime_iso,
            }

        for missing_key in ("fast_rope", "fast_lora"):
            per_kernel.setdefault(
                missing_key,
                {
                    "status": "not_in_artifact",
                    "triune_ms": None,
                    "pytorch_ms": None,
                    "external_ms": None,
                    "speedup_vs_pytorch": None,
                    "triune_vram_mb": None,
                    "pytorch_vram_mb": None,
                    "external_vram_mb": None,
                    "vram_saved_pct": None,
                    "measured_at": mtime_iso,
                },
            )

        t_times = [float(v["triune_ms"]) for v in per_kernel.values() if v.get("triune_ms") is not None]
        p_times = [float(v["pytorch_ms"]) for v in per_kernel.values() if v.get("pytorch_ms") is not None]
        total_t = round(sum(t_times), 3) if t_times else None
        total_p = round(sum(p_times), 3) if p_times else None
        speedup = round(total_p / max(total_t, 1e-6), 3) if (total_t and total_p) else None
        vram_saved_vals = [float(v["vram_saved_pct"]) for v in per_kernel.values() if v.get("vram_saved_pct") is not None]
        avg_vram_saved = round(sum(vram_saved_vals) / len(vram_saved_vals), 2) if vram_saved_vals else None

        external_rows = [v for v in per_kernel.values() if v.get("external_ms") is not None]
        if external_rows:
            u_total = round(sum(float(v["external_ms"]) for v in external_rows), 3)
            p_u_total = sum(float(v["pytorch_ms"]) for v in external_rows if v.get("pytorch_ms") is not None)
            u_speedup = round(p_u_total / max(u_total, 1e-6), 3) if u_total > 0 and p_u_total > 0 else None
            u_vram_vals = [float(v["external_vram_mb"]) for v in external_rows if v.get("external_vram_mb") is not None]
            p_u_vram_vals = [float(v["pytorch_vram_mb"]) for v in external_rows if v.get("pytorch_vram_mb") is not None]
            u_vram_red = (
                round(((sum(p_u_vram_vals) - sum(u_vram_vals)) / sum(p_u_vram_vals)) * 100.0, 2)
                if (p_u_vram_vals and sum(p_u_vram_vals) > 0)
                else None
            )
            external_baseline = {
                "status": "measured",
                "available": True,
                "kernels_measured": len(external_rows),
                "speedup": u_speedup,
                "vram_reduction_pct": u_vram_red,
                "total_time_ms": u_total,
                "peak_vram_mb": round(max(u_vram_vals), 3) if u_vram_vals else None,
            }
        else:
            u_speedup = None
            u_vram_red = None
            external_baseline = {
                "status": "unavailable",
                "available": False,
                "speedup": None,
                "vram_reduction_pct": None,
                "total_time_ms": None,
                "reason": "Not recorded in benchmark_results.json",
            }

        benchmarks_vs_baselines = {
            "status": "measured",
            "source": "benchmarks/benchmark_results.json",
            "device": "recorded_artifact",
            "measured_at": mtime_iso,
            "triune_native_speedup": speedup,
            "triune_vram_reduction_pct": avg_vram_saved,
            "external_speedup": u_speedup,
            "external_vram_reduction_pct": u_vram_red,
            "vanilla_pytorch_speedup": 1.0,
        }

        out = dict(raw)
        out.update(
            {
                "status": "measured",
                "source": "benchmarks/benchmark_results.json",
                "measured_at": mtime_iso,
                "device": "recorded_artifact",
                "triune_kernel_path": {
                    "status": "measured",
                    "speedup": speedup,
                    "total_time_ms": total_t,
                    "vram_reduction_pct": avg_vram_saved,
                },
                "external_baseline": external_baseline,
                "standard_pytorch": {
                    "status": "measured",
                    "speedup": 1.0,
                    "total_time_ms": total_p,
                    "vram_reduction_pct": 0.0,
                },
                "per_kernel_timings": per_kernel,
                "benchmarks_vs_baselines": benchmarks_vs_baselines,
            }
        )
        return out

    @router.get("/v1/engine/kernels")
    async def get_kernels_telemetry_endpoint() -> Dict[str, Any]:
        """Return comprehensive live status and benchmark comparison of Triune custom kernels."""
        from lucid_machines.kernels.dispatcher import get_kernel_telemetry

        telemetry = get_kernel_telemetry()
        with _latest_live_benchmark_lock:
            live = dict(_latest_live_benchmark) if _latest_live_benchmark is not None else None
        if live is not None:
            telemetry["benchmarks_vs_baselines"] = dict(live.get("benchmarks_vs_baselines") or {})
            telemetry["per_kernel_timings"] = dict(live.get("per_kernel_timings") or {})
        return telemetry

    @router.post("/v1/engine/turbo_mode")
    async def toggle_turbo_mode_endpoint(req: TurboModeRequest) -> Dict[str, Any]:
        """Enable or disable Engine Turbo Mode (fused kernel acceleration suite)."""
        from lucid_machines.kernels.dispatcher import get_kernel_telemetry, set_turbo_mode

        new_val = set_turbo_mode(req.enabled)
        msg = (
            "Engine Turbo Mode enabled (Fused Kernels + Zero-Allocation Backprop)."
            if new_val
            else "Engine Turbo Mode disabled (Vanilla PyTorch fallback)."
        )
        pytorch_state.logs.insert(0, f"[ACCELERATOR] {msg}")
        return {"status": "success", "turbo_mode": new_val, "message": msg, "telemetry": get_kernel_telemetry()}

    @router.post("/v1/engine/benchmarks/run")
    async def run_competitive_benchmarks_endpoint(req: Optional[BenchmarkRunRequest] = None) -> Dict[str, Any]:
        """Execute genuine live micro-benchmarks across all 7 Triune kernels."""
        global _latest_live_benchmark
        mode = (req.mode if req else "quick") or "quick"
        persist = bool(req.persist) if req else False
        result = await asyncio.to_thread(_execute_live_kernel_benchmarks, mode)
        with _latest_live_benchmark_lock:
            _latest_live_benchmark = result
        if persist and result.get("status") == "measured":
            results_path = Path("benchmarks/benchmark_results.json")
            try:
                existing = json.loads(results_path.read_text(encoding="utf-8")) if results_path.is_file() else {}
                if isinstance(existing, dict):
                    merged = dict(existing)
                    merged["live_kernel_suite"] = result
                    results_path.parent.mkdir(parents=True, exist_ok=True)
                    results_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
            except Exception:
                pass
        return result

    @router.get("/v1/engine/benchmarks")
    async def get_competitive_benchmarks_endpoint() -> Dict[str, Any]:
        """Return the latest live benchmark run or normalized recorded benchmark artifact."""
        with _latest_live_benchmark_lock:
            if _latest_live_benchmark is not None:
                return dict(_latest_live_benchmark)

        results_path = Path("benchmarks/benchmark_results.json")
        if results_path.is_file():
            try:
                with open(results_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    return _normalize_benchmark_artifact(raw, results_path)
            except Exception as exc:
                return {"status": "error", "message": str(exc)}
        return {
            "status": "not_run",
            "source": "none",
            "measured_at": None,
            "triune_kernel_path": None,
            "external_baseline": None,
            "standard_pytorch": None,
            "per_kernel_timings": {},
            "message": "Run POST /v1/engine/benchmarks/run or python scripts/benchmark_competitors.py to generate live benchmarks.",
        }

    # Model Export Endpoints
    @router.post("/v1/models/export")
    async def export_model_endpoint(req: ModelExportRequest) -> Any:
        """Export active model weights to SafeTensors, ONNX, Ollama, or vLLM config."""
        from lucid_machines.export.exporter import export_model

        export_format = req.format.strip().lower()
        raw_model_id = str(req.model_id or "").strip()
        raw_output_dir = str(req.output_dir or "exports").strip()
        if (
            not raw_model_id
            or _has_traversal_syntax(raw_model_id)
            or not _SAFE_EXPORT_ID_RE.fullmatch(raw_model_id)
            or _has_traversal_syntax(raw_output_dir)
            or not _is_path_confined(
                Path(raw_output_dir),
                _get_allowed_roots(("exports", "outputs", "checkpoints"), "ALLOWED_EXPORT_ROOTS"),
            )
        ):
            return JSONResponse(
                status_code=403,
                content={
                    "status": "error",
                    "detail": "Security restriction: export output_dir or model_id is outside allowed export directories.",
                    "message": "Security restriction: export output_dir or model_id is outside allowed export directories.",
                },
            )

        out_dir = Path(raw_output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if export_format == "ollama":
            pytorch_state.lazy_init_model()
            model_cls_name = type(pytorch_state.model).__name__
            is_custom_arch = bool(
                hasattr(pytorch_state.model, "init_cache")
                or getattr(pytorch_state.model, "_is_triune", False)
                or model_cls_name in {"TriuneTransformer", "JunkieV2Transformer"}
            )
            if is_custom_arch:
                return JSONResponse(
                    status_code=400,
                    content={
                        "status": "error",
                        "detail": (
                            f"Ollama does not natively load custom {model_cls_name} SafeTensors weights. "
                            "Use 'kcx launch' (OpenAI + Anthropic local server), 'Export vLLM', or 'Export Hugging Face' instead."
                        ),
                        "message": (
                            f"Ollama does not natively load custom {model_cls_name} SafeTensors weights. "
                            "Use 'kcx launch' (OpenAI + Anthropic local server), 'Export vLLM', or 'Export Hugging Face' instead."
                        ),
                    },
                )
            st_path = out_dir / f"{raw_model_id}.safetensors"
            if not st_path.is_file():
                await asyncio.to_thread(export_model, pytorch_state.model, st_path, "safetensors")
            modelfile_path = out_dir / f"Modelfile.{raw_model_id}"
            modelfile_content = f"""# Lucid Machines Ollama Modelfile
FROM ./{raw_model_id}.safetensors

TEMPLATE \"\"\"{{{{ if .System }}}}<|system|>
{{{{ .System }}}}<|end|>
{{{{ end }}}}{{{{ if .Prompt }}}}<|user|>
{{{{ .Prompt }}}}<|end|>
{{{{ end }}}}<|assistant|>
{{{{ .Response }}}}<|end|>\"\"\"

PARAMETER stop "<|end|>"
PARAMETER stop "<|eos|>"
PARAMETER temperature 0.7
PARAMETER top_p 0.90
PARAMETER num_ctx 4096
"""
            modelfile_path.write_text(modelfile_content, encoding="utf-8")
            cmd = f"ollama create {raw_model_id} -f {modelfile_path.as_posix()}"
            msg = f"Generated Ollama Modelfile at {modelfile_path}. Run: '{cmd}' to serve in Ollama."
            pytorch_state.logs.insert(0, f"[EXPORT] {msg}")
            return {
                "status": "success",
                "format": "ollama",
                "modelfile_path": str(modelfile_path),
                "command": cmd,
                "message": msg,
            }

        if export_format == "vllm":
            from lucid_machines.export.vllm_bridge import export_vllm_bundle

            pytorch_state.lazy_init_model()
            vllm_dir = out_dir / f"{raw_model_id}_vllm"
            try:
                bundle_dir = await asyncio.to_thread(
                    export_vllm_bundle,
                    pytorch_state.model,
                    vllm_dir,
                    model_id=raw_model_id,
                    tokenizer=getattr(pytorch_state, "tokenizer", None),
                )
                vllm_cfg_path = Path(bundle_dir) / "vllm_serving.json"
                vllm_cfg = json.loads(vllm_cfg_path.read_text(encoding="utf-8")) if vllm_cfg_path.is_file() else {}
                _invalidate_model_scan_cache()
                msg = f"Exported vLLM serving bundle (weights + config) to {bundle_dir}."
                pytorch_state.logs.insert(0, f"[EXPORT] {msg}")
                return {
                    "status": "success",
                    "format": "vllm",
                    "path": str(bundle_dir),
                    "config_path": str(vllm_cfg_path),
                    "config": vllm_cfg,
                    "message": msg,
                }
            except Exception as e:
                return {"status": "error", "message": str(e)}

        if export_format == "gguf":
            return {
                "status": "error",
                "message": (
                    "GGUF export is not yet supported for custom Triune/Junkie architectures; "
                    "use Hugging Face, vLLM, or SafeTensors format, or run existing GGUFs directly via /v1/models/load or kcx launch."
                ),
            }
        if export_format in {"hf", "huggingface"}:
            pytorch_state.lazy_init_model()
            hf_dir = out_dir / raw_model_id
            try:
                if type(pytorch_state.model).__name__ == "JunkieV2Transformer":
                    from lucid_machines.export.junkie_hf_export import export_junkie_v2_to_huggingface

                    tok_path = Path("triune_tokenizer.json")
                    await asyncio.to_thread(
                        export_junkie_v2_to_huggingface,
                        pytorch_state.model,
                        hf_dir,
                        tokenizer_path=tok_path if tok_path.is_file() else None,
                    )
                    res_path = hf_dir
                else:
                    from lucid_machines.export.hf_compat import export_to_huggingface

                    res_path = await asyncio.to_thread(
                        export_to_huggingface,
                        pytorch_state.model,
                        hf_dir,
                        tokenizer=getattr(pytorch_state, "tokenizer", None),
                    )
                total_bytes = sum(f.stat().st_size for f in res_path.glob("**/*") if f.is_file())
                _invalidate_model_scan_cache()
                return {
                    "status": "success",
                    "format": "huggingface",
                    "path": str(res_path),
                    "size_bytes": total_bytes,
                    "message": f"Successfully exported {raw_model_id} to Hugging Face format at {res_path} ({round(total_bytes / (1024 * 1024), 2)} MB)",
                }
            except Exception as e:
                return {"status": "error", "message": str(e)}
        if export_format not in {"safetensors", "onnx"}:
            return {"status": "error", "message": f"Unsupported export format: {req.format}"}

        pytorch_state.lazy_init_model()
        ext = ".safetensors" if export_format == "safetensors" else ".onnx"
        out_file = out_dir / f"{raw_model_id}{ext}"
        try:
            res_path = await asyncio.to_thread(export_model, pytorch_state.model, out_file, export_format)
            size_bytes = res_path.stat().st_size if res_path.exists() else 0
            _invalidate_model_scan_cache()
            return {
                "status": "success",
                "format": export_format,
                "path": str(res_path),
                "size_bytes": size_bytes,
                "message": f"Successfully exported {raw_model_id} to {res_path} ({round(size_bytes / (1024 * 1024), 2)} MB)",
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def _inspect_upgrade_source_spec(raw_source: str) -> Optional[tuple[int, int, int, int, int, str]]:
        """Inspect any saved checkpoint, Ollama model, GGUF binary, NVFP4 cache, or HF repo ID."""
        from lucid_machines.runtime.model_scanner import inspect_model_spec_for_upgrade

        return inspect_model_spec_for_upgrade(
            raw_source,
            checkpoint_arch_fn=_checkpoint_architecture,
            fallback_spec=pytorch_state.architecture_spec,
        )

    @router.post("/v1/models/upgrade_to_triune")
    async def upgrade_to_triune_endpoint(req: ModelUpgradeRequest) -> Dict[str, Any]:
        """Convert standard dense Transformer architectures or saved checkpoints/HF models into Triune 3-tier layouts."""
        import re as _re

        raw_name = (req.model_name or "llama-3-8b").strip()
        if _has_traversal_syntax(raw_name):
            raise HTTPException(
                status_code=403,
                detail="Security restriction: path traversal or UNC paths are not permitted in model_name.",
            )
        model_name = raw_name.lower()
        source_type = (req.source_type or "dense_transformer").strip().lower()
        reflex_ratio = max(0.05, min(0.60, float(req.reflex_ratio if req.reflex_ratio is not None else 0.25)))
        limbic_experts = max(2, min(64, int(req.limbic_experts or 8)))
        cortex_gla = bool(req.cortex_gla if req.cortex_gla is not None else True)

        inspected = await asyncio.to_thread(_inspect_upgrade_source_spec, raw_name)
        if inspected is not None:
            layers, hidden_dim, heads, ffn_dim, vocab_size, arch_family = inspected
        elif "llama-3-8b" in model_name or "llama-8b" in model_name:
            layers, hidden_dim, heads, ffn_dim, vocab_size = 32, 4096, 32, 14336, 128256
            arch_family = "Llama 3 Dense"
        elif "llama-70b" in model_name:
            layers, hidden_dim, heads, ffn_dim, vocab_size = 80, 8192, 64, 28672, 128256
            arch_family = "Llama 3 70B Dense"
        elif "mistral" in model_name:
            layers, hidden_dim, heads, ffn_dim, vocab_size = 32, 4096, 32, 14336, 32000
            arch_family = "Mistral 7B Dense"
        elif "qwen" in model_name:
            layers, hidden_dim, heads, ffn_dim, vocab_size = 28, 3584, 28, 18944, 152064
            arch_family = "Qwen 2.5 7B Dense"
        elif "gpt2-xl" in model_name:
            layers, hidden_dim, heads, ffn_dim, vocab_size = 48, 1600, 25, 6400, 50257
            arch_family = "GPT-2 XL Dense"
        elif "gpt2-medium" in model_name:
            layers, hidden_dim, heads, ffn_dim, vocab_size = 24, 1024, 16, 4096, 50257
            arch_family = "GPT-2 Medium Dense"
        elif "gpt2" in model_name:
            layers, hidden_dim, heads, ffn_dim, vocab_size = 12, 768, 12, 3072, 50257
            arch_family = "GPT-2 Dense"
        elif "deepseek" in model_name:
            layers, hidden_dim, heads, ffn_dim, vocab_size = 61, 7168, 128, 18432, 129280
            arch_family = "DeepSeek V3 Dense"
        elif "gemma" in model_name:
            layers, hidden_dim, heads, ffn_dim, vocab_size = 42, 3584, 16, 14336, 256000
            arch_family = "Gemma 2 9B Dense"
        elif "triune-small" in model_name:
            layers, hidden_dim, heads, ffn_dim, vocab_size = 6, 256, 4, 1024, 4000
            arch_family = "Triune Micro Dense"
        elif "triune-large" in model_name:
            layers, hidden_dim, heads, ffn_dim, vocab_size = 24, 1024, 16, 4096, 16384
            arch_family = "Triune Large Dense"
        else:
            layers, hidden_dim, heads, ffn_dim, vocab_size = 32, 4096, 32, 11008, 32000
            arch_family = "Generic Dense Transformer"

        reflex_layers = max(1, int(round(layers * reflex_ratio)))
        cortex_layers = max(1, int(round(layers * 0.25))) if (cortex_gla and layers >= 3) else 0
        if reflex_layers + cortex_layers >= layers:
            cortex_layers = max(1, layers - reflex_layers - 1) if layers > 2 else 0
        limbic_layers = max(1, layers - reflex_layers - cortex_layers)

        while reflex_layers + limbic_layers + cortex_layers > layers:
            if limbic_layers > 1:
                limbic_layers -= 1
            elif cortex_layers > 1:
                cortex_layers -= 1
            else:
                reflex_layers = max(1, reflex_layers - 1)
        while reflex_layers + limbic_layers + cortex_layers < layers:
            limbic_layers += 1

        is_swiglu = "gpt2" not in arch_family.lower() and "gpt2" not in model_name
        ffn_mult = 3 if is_swiglu else 2
        attn_params_layer = 4 * hidden_dim * hidden_dim
        ffn_params_layer = ffn_mult * hidden_dim * ffn_dim
        embed_params = vocab_size * hidden_dim

        dense_params_total = (attn_params_layer + ffn_params_layer) * layers + embed_params

        reflex_params = reflex_layers * (attn_params_layer + ffn_params_layer)
        router_params = hidden_dim * limbic_experts
        limbic_total_params = limbic_layers * (attn_params_layer + ffn_params_layer * limbic_experts + router_params)
        limbic_active_ffn = ffn_params_layer * 2
        limbic_active_params = limbic_layers * (attn_params_layer + limbic_active_ffn + router_params)
        gla_params_layer = int(3.2 * hidden_dim * hidden_dim) if cortex_gla else attn_params_layer
        cortex_params = cortex_layers * (gla_params_layer + ffn_params_layer)

        upgraded_total_capacity = reflex_params + limbic_total_params + cortex_params + embed_params
        upgraded_active_params = reflex_params + limbic_active_params + cortex_params + embed_params

        avg_tokens_exiting_reflex = 0.45
        weighted_active_params = (
            reflex_params + embed_params + (1.0 - avg_tokens_exiting_reflex) * (limbic_active_params + cortex_params)
        )

        layer_mapping = []
        for i in range(layers):
            if i < reflex_layers:
                tier = "reflex"
                tier_label = "Reflex Tier (Early Exit)"
                mechanism = "Dense MHA + Speculative Token Bypass Head"
                complexity = "O(S^2) Softmax Attention"
                sparsity = 0.0
                active_exp = 1
                tot_exp = 1
                exit_prob = round((i + 1) / reflex_layers * 0.45, 2)
            elif i < reflex_layers + limbic_layers:
                tier = "limbic"
                tier_label = f"Limbic MoE Tier ({limbic_experts} Experts)"
                mechanism = f"CentroidSteer Riemannian Manifold MoE (Top-2 of {limbic_experts})"
                complexity = "O(S^2) Attention + Sparse FFN"
                sparsity = round((1.0 - (2.0 / limbic_experts)) * 100, 1)
                active_exp = 2
                tot_exp = limbic_experts
                exit_prob = 0.0
            else:
                tier = "cortex"
                tier_label = "Cortex Tier (GLA Reasoning)"
                mechanism = (
                    "Gated Linear Attention O(S) Recurrent State Scan" if cortex_gla else "Deep Softmax Reasoning"
                )
                complexity = "O(S) Linear Gated Attention" if cortex_gla else "O(S^2) Softmax"
                sparsity = 0.0
                active_exp = 1
                tot_exp = 1
                exit_prob = 1.0

            layer_mapping.append(
                {
                    "layer_index": i,
                    "original_name": f"transformer.layers.{i}",
                    "original_type": "DenseTransformerBlock",
                    "upgraded_tier": tier,
                    "upgraded_label": tier_label,
                    "mechanism": mechanism,
                    "attention_complexity": complexity,
                    "sparsity_pct": sparsity,
                    "total_experts": tot_exp,
                    "active_experts": active_exp,
                    "reflex_early_exit_prob": exit_prob,
                    "active_flops_ratio": round(active_exp / tot_exp if tier == "limbic" else 1.0, 2),
                }
            )

        def _fmt(n: int) -> str:
            if n >= 1_000_000_000:
                return f"{n / 1_000_000_000:.2f}B"
            return f"{n / 1_000_000:.1f}M"

        activated = False
        weights_transferred = False
        activation_kind = "preview_only"
        active_model_id = None
        transfer_report: Optional[Dict[str, Any]] = None
        summary_msg = (
            f"Built a Triune architecture profile for {arch_family} ({_fmt(dense_params_total)}). "
            "Source weights were not converted or transferred; train the new model or load a compatible checkpoint."
        )

        if getattr(req, "apply_as_active", False):
            if ":" in raw_name or Path(raw_name).exists() or "\\" in raw_name or "/" in raw_name:
                clean_raw = raw_name.removeprefix("ollama:")
                slug_src = Path(clean_raw).stem if (Path(clean_raw).exists() or "\\" in clean_raw) else clean_raw
                slug = _re.sub(r"[^a-zA-Z0-9._-]+", "-", slug_src).strip("-") or "saved"
            else:
                slug = model_name
            target_active_id = f"triune-{slug}"

            _is_local_gguf_or_ollama = raw_name.lower().startswith("ollama:") or Path(raw_name).suffix.lower() == ".gguf"
            if not _is_local_gguf_or_ollama and not Path(raw_name).exists():
                # Auto-resolve bare names like 'qwen3-4b' or 'triune-qwen3-4b' to a matching local Ollama GGUF blob
                from lucid_machines.runtime.gguf_loader import resolve_ollama_gguf_blob

                bare = raw_name.lower().removeprefix("triune-")
                for cand_tag in (f"ollama:{bare}", f"ollama:{bare.replace('-', ':', 1)}"):
                    if resolve_ollama_gguf_blob(cand_tag) is not None:
                        raw_name = cand_tag
                        _is_local_gguf_or_ollama = True
                        break
            if (bool(getattr(req, "transfer_weights", False)) or _is_local_gguf_or_ollama) and HAS_TORCH:
                from lucid_machines.model.transmuter import ollama_to_hf_candidate
                from lucid_machines.runtime.model_scanner import _is_tag_live_in_ollama, query_ollama_running_tags

                # Blueprint preset IDs without downloadable weights on disk cannot execute weight transfer directly
                blueprint_presets = {
                    "active",
                    "llama-3-8b",
                    "mistral-7b",
                    "qwen-2.5-7b",
                    "llama-70b",
                    "deepseek-v3",
                    "gemma-2-9b",
                    "triune-nano",
                    "triune-small",
                    "triune-base",
                    "triune-medium",
                    "triune-large",
                    "triune-1.5b",
                    "triune-3b",
                    "triune-7b",
                }
                resolved_source = raw_name
                p_src = Path(raw_name)
                if raw_name.lower() in blueprint_presets and not p_src.exists():
                    return {
                        "status": "error",
                        "activated": False,
                        "weights_transferred": False,
                        "message": (
                            f"'{raw_name}' is an architecture layout blueprint with no saved weights on disk. "
                            "Select a local Ollama/GGUF model, Hugging Face model, or checkpoint first (or click 'Transmute & Run' for a fresh Triune skeleton)."
                        ),
                    }

                # Native Triune checkpoints (.pt/.pth/.ckpt or standalone .safetensors) already are 3-tier Triune weights
                if p_src.is_file() and (
                    p_src.suffix.lower() in {".pt", ".pth", ".ckpt"}
                    or (p_src.suffix.lower() == ".safetensors" and not (p_src.parent / "config.json").is_file())
                ):
                    try:
                        loaded = await asyncio.to_thread(
                            lambda: pytorch_state.load_model_checkpoint(p_src, restore_optimizer=False)
                        )
                        activated = True
                        weights_transferred = True
                        activation_kind = "triune_checkpoint_loaded"
                        active_model_id = str(loaded.get("active_model") or target_active_id)
                        summary_msg = f"Loaded native Triune checkpoint '{p_src.name}' directly into the 3-tier engine."
                        transfer_report = {
                            "weights_transferred": True,
                            "transmute_mode": "native_checkpoint",
                            "exits_calibrated": True,
                        }
                    except Exception as exc:
                        return {
                            "status": "error",
                            "activated": False,
                            "weights_transferred": False,
                            "message": f"Failed to load Triune checkpoint '{raw_name}': {exc}",
                        }
                else:
                    if (
                        p_src.is_file()
                        and p_src.suffix.lower() in {".safetensors", ".bin"}
                        and (p_src.parent / "config.json").is_file()
                    ):
                        resolved_source = str(p_src.parent)
                    elif (
                        raw_name.lower().startswith("ollama:")
                        or p_src.suffix.lower() == ".gguf"
                        or (p_src.is_file() and p_src.suffix == "")
                    ):
                        from lucid_machines.runtime.gguf_loader import is_gguf_file, resolve_ollama_gguf_blob

                        local_blob = p_src if is_gguf_file(p_src) else resolve_ollama_gguf_blob(raw_name)
                        if local_blob is not None and local_blob.is_file():
                            resolved_source = raw_name if raw_name.lower().startswith("ollama:") else str(local_blob)
                        else:
                            hf_cand = ollama_to_hf_candidate(raw_name)
                            if not hf_cand:
                                is_live_ol = raw_name.lower().startswith("ollama:") and _is_tag_live_in_ollama(
                                    raw_name, query_ollama_running_tags()
                                )
                                return {
                                    "status": "error",
                                    "activated": False,
                                    "weights_transferred": False,
                                    "ollama_running": is_live_ol,
                                    "message": (
                                        f"Cannot locate local GGUF weights or HF repo for '{raw_name}'. "
                                        + (
                                            "Click 'Run Ollama' to chat using your live local Ollama model directly."
                                            if is_live_ol
                                            else "Load a local GGUF / Hugging Face / SafeTensors model for weight transfer."
                                        )
                                    ),
                                }
                            # Prefer matching locally cached HF directories discovered by the scanner before network lookup
                            try:
                                local_scan = await asyncio.to_thread(_discover_saved_models)
                                cand_leaf = hf_cand.split("/")[-1].lower()
                                for entry in local_scan.get("models", []):
                                    if entry.get("kind") in {
                                        "hf_cache",
                                        "hf",
                                        "huggingface",
                                        "vllm",
                                        "hermes",
                                    } and entry.get("can_load_direct", True):
                                        eid = str(entry.get("id") or "").lower()
                                        if hf_cand.lower() in eid or cand_leaf in eid:
                                            resolved_source = str(entry.get("path") or entry.get("id"))
                                            break
                                else:
                                    resolved_source = hf_cand
                            except Exception:
                                resolved_source = hf_cand

                    transfer_mode = str(getattr(req, "transfer_mode", "early_exit") or "early_exit").strip().lower()
                    if transfer_mode not in {"early_exit", "native_distill"}:
                        transfer_mode = "early_exit"

                    try:
                        tx_res = await asyncio.to_thread(
                            pytorch_state.transmute_hf_model,
                            resolved_source,
                            reflex_ratio=reflex_ratio,
                            mode=transfer_mode,
                            num_experts=limbic_experts,
                            rank=int(getattr(req, "rank", 64) or 64),
                            quantize=getattr(req, "quantize", None) or ("nvfp4" if _is_local_gguf_or_ollama else None),
                            disk_stream=bool(getattr(req, "disk_stream", False)),
                            disk_cache_dir=getattr(req, "disk_cache_dir", None),
                            use_jev=bool(
                                getattr(req, "use_jev", True) if getattr(req, "use_jev", None) is not None else True
                            ),
                            jev_threshold=float(getattr(req, "jev_threshold", 0.85) or 0.85),
                            calibrate=bool(getattr(req, "calibrate", False)),
                            active_model_id=target_active_id,
                        )
                        activated = True
                        weights_transferred = bool(tx_res.get("weights_transferred", True))
                        activation_kind = f"transferred_{transfer_mode}"
                        active_model_id = str(tx_res.get("active_model_id") or target_active_id)
                        transfer_report = tx_res.get("transfer_report") or {}
                        summary_msg = (
                            f"Transferred real weights from {resolved_source} into {active_model_id} "
                            f"({transfer_mode}; Reflex layer {transfer_report.get('reflex_exit_layer')}, "
                            f"Limbic layer {transfer_report.get('limbic_exit_layer')})."
                        )
                    except Exception as exc:
                        is_live_ol = raw_name.lower().startswith("ollama:") and _is_tag_live_in_ollama(
                            raw_name, query_ollama_running_tags()
                        )
                        hint = (
                            f" Because '{raw_name}' is already running locally in Ollama, you can click 'Run Ollama' to chat directly."
                            if is_live_ol
                            else ""
                        )
                        return {
                            "status": "error",
                            "activated": False,
                            "weights_transferred": False,
                            "ollama_running": is_live_ol,
                            "message": f"Real weight transfer failed for '{resolved_source}': {exc}.{hint}",
                        }
            else:
                try:
                    active_model_id = target_active_id
                    safe_layers = min(layers, 12)
                    safe_dim = 256 if hidden_dim <= 512 else (512 if hidden_dim <= 2048 else 768)
                    safe_heads = 4 if safe_dim == 256 else (8 if safe_dim == 512 else 12)
                    pytorch_state.reconfigure_architecture(
                        preset_id="triune-small",
                        num_layers=safe_layers,
                        hidden_dim=safe_dim,
                        num_heads=safe_heads,
                        num_experts=limbic_experts,
                        reflex_exit_layer=max(1, int(safe_layers * reflex_ratio)),
                        limbic_exit_layer=max(
                            2, safe_layers - (max(1, int(round(safe_layers * 0.25))) if cortex_gla else 0)
                        ),
                    )
                    pytorch_state.active_model_id = active_model_id
                    # Reconfiguration builds fresh Triune weights; it does not import
                    # or map tensors from the selected dense source architecture.
                    pytorch_state.weights_loaded = False
                    pytorch_state.explicit_architecture_active = True
                    pytorch_state.active_checkpoint = None
                    if getattr(pytorch_state, "model", None) is not None and hasattr(pytorch_state.model, "model_spec"):
                        pytorch_state.model.model_spec.model_id = active_model_id
                    if getattr(pytorch_state, "neuron_scope", None) is not None and pytorch_state.model is not None:
                        pytorch_state.neuron_scope.detach()
                        pytorch_state.neuron_scope.model = pytorch_state.model
                    activated = True
                    activation_kind = "fresh_architecture"
                except Exception as e:
                    activated = False
                    active_model_id = None
                    print(f"[Triune Engine] Model upgrade activation failed: {e}")

        return {
            "status": "success",
            "message": summary_msg,
            "activated": activated,
            "weights_transferred": weights_transferred,
            "activation_kind": activation_kind,
            "active_model_id": active_model_id,
            "checkpoint": pytorch_state.active_checkpoint if activated else None,
            "architecture": pytorch_state.architecture_spec if activated else None,
            "transfer_report": transfer_report,
            "model_name": req.model_name,
            "source_type": source_type,
            "architecture_family": arch_family,
            "parameter_count": {
                "original_dense": dense_params_total,
                "original_dense_str": _fmt(dense_params_total),
                "upgraded_capacity": upgraded_total_capacity,
                "upgraded_capacity_str": _fmt(upgraded_total_capacity),
                "upgraded_active": int(upgraded_active_params),
                "upgraded_active_str": _fmt(int(upgraded_active_params)),
                "weighted_inference_active": int(weighted_active_params),
                "weighted_inference_active_str": _fmt(int(weighted_active_params)),
            },
            "tier_summary": {
                "total_layers": layers,
                "reflex_layers": reflex_layers,
                "limbic_layers": limbic_layers,
                "cortex_layers": cortex_layers,
                "limbic_experts": limbic_experts,
                "cortex_gla": cortex_gla,
                "hidden_dim": hidden_dim,
                "num_heads": heads,
                "ffn_dim": ffn_dim,
            },
            "estimated_active_parameter_ratio": round(weighted_active_params / max(1, dense_params_total), 3),
            "throughput_status": "not_benchmarked",
            "ttft_status": "not_benchmarked",
            "layer_mapping": layer_mapping,
            "transmutation_summary": {
                "early_exit_assumption": "45% (model estimate; not measured)",
                "moe_expert_reduction": f"Top-2 of {limbic_experts} ({round((1 - 2 / limbic_experts) * 100, 1)}% FFN sparsity)",
                "gla_linear_memory": "O(1) KV cache footprint per token" if cortex_gla else "O(S) standard KV",
                "message": summary_msg,
            },
        }

    class ExitCalibrationRequest(BaseModel):
        texts: Optional[List[str]] = None
        steps: int = Field(default=20, ge=1, le=1000)
        lr: float = Field(default=3e-3, gt=0, le=1)
        topk: int = Field(default=64, ge=2, le=4096)
        min_agreement: float = Field(default=0.80, gt=0, le=1)

    @router.post("/v1/models/calibrate_exits")
    async def calibrate_exits_endpoint(req: ExitCalibrationRequest) -> Any:
        """Calibrate frozen-backbone Reflex/Limbic early-exit heads on the active transmuted model."""
        if pytorch_state.model is None or getattr(pytorch_state.model, "_exit_manager", None) is None:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "message": "No transmuted model with early-exit heads is currently loaded."},
            )
        from lucid_machines.model.transmuter import calibrate_transmuted_exits

        target = pytorch_state.model

        def calibrate():
            if not pytorch_state.worker_lock.acquire(blocking=False):
                raise HTTPException(status_code=409, detail="Wait for the current model operation to finish.")
            try:
                if pytorch_state.is_training or pytorch_state.model is not target:
                    raise HTTPException(status_code=409, detail="Calibration requires an idle, unchanged model.")
                return calibrate_transmuted_exits(
                    target,
                    pytorch_state.tokenizer,
                    texts=req.texts,
                    steps=int(req.steps),
                    lr=float(req.lr),
                    topk=int(req.topk),
                    min_agreement=float(req.min_agreement),
                    device=pytorch_state.device,
                )
            finally:
                pytorch_state.worker_lock.release()

        try:
            report = await asyncio.to_thread(calibrate)
            return {"status": "success", "calibration": report}
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})

    @router.post("/v1/models/distill")
    async def distill_native_triune_endpoint(req: ModelDistillRequest) -> Dict[str, Any]:
        """Run on-device KL teacher-student distillation to align surgical native Triune models."""
        raw_teacher = str(req.teacher_source).strip() if req.teacher_source else ""
        if raw_teacher and _has_traversal_syntax(raw_teacher):
            raise HTTPException(
                status_code=403,
                detail="Security restriction: path traversal or UNC paths are not permitted in teacher_source.",
            )
        if not HAS_TORCH:
            return {"status": "error", "message": "PyTorch not available in current environment."}
        if pytorch_state.is_training:
            raise HTTPException(status_code=409, detail="Pause training before running weight distillation.")
        student = getattr(pytorch_state, "model", None)
        if student is None or not isinstance(student, TriuneTransformer):
            return {
                "status": "error",
                "message": "Active model must be a native TriuneTransformer converted with transfer_mode='native_distill'.",
            }
        teacher = getattr(pytorch_state, "distill_teacher", None)
        loaded_temp_teacher = False
        if teacher is None:
            if not raw_teacher:
                return {
                    "status": "error",
                    "message": "No teacher model retained in session; provide teacher_source (HF repo/directory) to distill against.",
                }
            from lucid_machines.inference import load_model_for_inference

            teacher, _, _, _, _, _ = await asyncio.to_thread(
                load_model_for_inference, raw_teacher, device="cpu", quantize=None, disk_stream=False
            )
            loaded_temp_teacher = True

        def _run_distill() -> Dict[str, Any]:
            from lucid_machines.model.transmuter import distill_native_triune_step

            with pytorch_state.worker_lock:
                student_dev = next(student.parameters()).device
                teacher_prev_dev = next(
                    (p.device for p in teacher.parameters() if p.device.type != "meta"), torch.device("cpu")
                )
                if hasattr(teacher, "to") and teacher_prev_dev != student_dev:
                    teacher.to(student_dev)
                opt = torch.optim.AdamW(student.parameters(), lr=max(1e-6, float(req.lr)))
                tok = getattr(pytorch_state, "tokenizer", None)
                sample_texts = req.prompts or [
                    "Explain why adaptive early-exit inference reduces compute while preserving answer quality.",
                    "Summarize how grouped-query attention transfers into gated linear attention layers.",
                    "Write a concise Python function to compute Fibonacci numbers iteratively.",
                ]
                encoded_batches: list[torch.Tensor] = []
                for txt in sample_texts:
                    if hasattr(tok, "encode"):
                        enc = tok.encode(txt)
                        ids = list(getattr(enc, "ids", enc))
                    else:
                        ids = [ord(c) % int(getattr(student, "vocab_size", 4000)) for c in txt]
                    ids = ids[: max(8, int(req.max_length))]
                    if len(ids) >= 2:
                        encoded_batches.append(torch.tensor([ids], dtype=torch.long, device=student_dev))

                metrics_history: list[Dict[str, float]] = []
                n_steps = max(1, min(50, int(req.steps)))
                for step_i in range(n_steps):
                    batch = encoded_batches[step_i % len(encoded_batches)]
                    m = distill_native_triune_step(student, teacher, batch, opt, temperature=req.temperature)
                    metrics_history.append(m)

                student.eval()
                if not loaded_temp_teacher and hasattr(teacher, "to") and student_dev.type == "cuda":
                    teacher.to("cpu")
                pytorch_state.weights_loaded = True
                pytorch_state.step += n_steps
                pytorch_state._save_persisted_session_state()
                return {
                    "status": "success",
                    "steps_completed": n_steps,
                    "metrics": metrics_history,
                    "final_loss": metrics_history[-1]["loss"] if metrics_history else None,
                }

        try:
            return await asyncio.to_thread(_run_distill)
        except Exception as exc:
            return {"status": "error", "message": f"Distillation failed: {exc}"}

    # Autonomous Cognitive Agent Harness Endpoints
    @router.get("/v1/agents/state")
    async def get_agent_harness_state() -> Dict[str, Any]:
        """Return active personas, user profile preferences, synthesized skills, and tool mastery stats."""
        from lucid_machines.agents import AgentHarness

        harness = AgentHarness(workspace=".", allow_shell=False, allow_writes=False)
        return {
            "status": "success",
            "default_model": harness.model,
            "active_providers": harness.providers.list_active_providers(),
            "personas": {k: v.to_dict() for k, v in harness.state_controller.personas.items()},
            "skills": harness.skills.summarize_catalog(),
            "preferences": [
                {"key": p.key, "value": p.value, "category": p.category, "priority": p.priority}
                for p in harness.memory.preferences.values()
            ],
            "lessons": [
                {"lesson_id": l.lesson_id, "lesson": l.lesson, "confidence": l.confidence}
                for l in harness.memory.lessons[-20:]
            ],
            "tool_stats": {
                k: {
                    "calls": s.calls,
                    "success_rate": round(s.success_rate, 3),
                    "calibrated_reliability": round(s.calibrated_reliability(), 3),
                    "avg_latency_ms": round(s.avg_latency_ms, 1),
                    "learned_tips": s.learned_tips,
                }
                for k, s in harness.memory.tool_stats.items()
            },
        }

    @router.post("/v1/agents/memory")
    async def upsert_agent_memory(req: AgentMemoryRequest) -> Dict[str, Any]:
        """Store a user preference, constraint, or goal into the persistent agent memory store."""
        from lucid_machines.agents import AgentMemoryStore

        store = AgentMemoryStore()
        pref = store.remember_preference(req.key, req.value, category=req.category, priority=req.priority)
        return {"status": "success", "preference": {"key": pref.key, "value": pref.value, "category": pref.category}}

    @router.delete("/v1/agents/memory/{key}")
    async def delete_agent_memory_key(key: str) -> Dict[str, Any]:
        """Remove a specific stored user preference from the persistent agent memory store."""
        from lucid_machines.agents import AgentMemoryStore

        store = AgentMemoryStore()
        deleted = store.delete_preference(key)
        return {"status": "success" if deleted else "not_found", "deleted": deleted, "key": key}

    @router.post("/v1/agents/memory/clear")
    async def clear_agent_memory_endpoint(scope: str = "preferences") -> Dict[str, Any]:
        """Clear stored preferences, lessons, or full harness memory ('preferences' | 'lessons' | 'all')."""
        from lucid_machines.agents import AgentMemoryStore

        store = AgentMemoryStore()
        clean_scope = scope.strip().lower()
        if clean_scope == "lessons":
            removed = {"lessons": store.clear_lessons()}
        elif clean_scope == "all":
            removed = store.clear_all()
        else:
            removed = {"preferences": store.clear_preferences()}
        return {"status": "success", "scope": clean_scope, "removed": removed}

    @router.post("/v1/agents/persona")
    async def register_agent_persona(req: AgentPersonaRequest) -> Dict[str, Any]:
        """Create or update a specialized persona inside the Agent Harness."""
        from lucid_machines.agents import StateController

        ctrl = StateController("checkpoints/agent_harness")
        if req.system_prompt:
            prof = ctrl.register_persona(
                req.name,
                req.title or req.name.title(),
                req.system_prompt,
                default_depth=req.default_depth,
                temperature=req.temperature,
            )
            return {"status": "success", "persona": prof.to_dict()}
        st = ctrl.shift(persona=req.name, reasoning_depth=req.default_depth)
        return {"status": "success", "state": {"persona": st.persona, "reasoning_depth": st.reasoning_depth}}

    @router.get("/v1/agents/skills")
    async def list_agent_skills(workspace_path: Optional[str] = None) -> Dict[str, Any]:
        """List all skills available in the active workspace."""
        from lucid_machines.agents import AgentHarness

        ws_root = _resolve_chat_workspace_root(workspace_path)
        harness = AgentHarness(workspace=ws_root, allow_shell=False, allow_writes=False)
        return {"status": "success", "workspace": str(ws_root), "skills": harness.skills.summarize_catalog()}

    @router.get("/v1/agents/skills/{slug}")
    async def get_agent_skill_detail(slug: str, workspace_path: Optional[str] = None) -> Any:
        """Return full instructions and helper code for a skill slug."""
        from lucid_machines.agents import AgentHarness

        ws_root = _resolve_chat_workspace_root(workspace_path)
        harness = AgentHarness(workspace=ws_root, allow_shell=False, allow_writes=False)
        skill = harness.skills.get(slug)
        if skill is None:
            raise HTTPException(status_code=404, detail=f"Skill '{slug}' not found.")
        return {"status": "success", "skill": skill.to_dict()}

    @router.post("/v1/agents/skills")
    async def upsert_agent_skill(req: AgentSkillCreateRequest) -> Dict[str, Any]:
        """Create or update a procedural skill inside the active workspace."""
        from lucid_machines.agents import AgentHarness

        ws_root = _resolve_chat_workspace_root(None)
        harness = AgentHarness(workspace=ws_root, allow_shell=False, allow_writes=False)
        skill = harness.skills.create_skill(
            name=req.name,
            description=req.description,
            instructions=req.instructions,
            triggers=req.triggers,
            helper_code=req.helper_code,
        )
        return {"status": "success", "skill": skill.to_dict()}

    @router.delete("/v1/agents/skills/{slug}")
    async def delete_agent_skill(slug: str) -> Dict[str, Any]:
        """Delete a skill from the active workspace skill library."""
        from lucid_machines.agents import AgentHarness

        ws_root = _resolve_chat_workspace_root(None)
        harness = AgentHarness(workspace=ws_root, allow_shell=False, allow_writes=False)
        deleted = harness.skills.delete_skill(slug)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Skill '{slug}' not found.")
        return {"status": "success", "deleted": True, "slug": slug}

    _EXTERNAL_AGENT_MODEL_PREFIXES = (
        "ollama:",
        "gpt-",
        "o1-",
        "o3-",
        "openai/",
        "openrouter/",
        "claude-",
        "anthropic/",
        "gemini-",
        "gemini/",
    )

    def _is_external_model_ref(req_model: Optional[str]) -> bool:
        low = str(req_model or "").strip().lower()
        return bool(low) and low.startswith(_EXTERNAL_AGENT_MODEL_PREFIXES)

    def _match_local_triune_spec(req_model: str) -> tuple[bool, str]:
        """Determine whether req_model refers to a local Triune/Junkie preset or active PyTorch model."""
        from lucid_machines.model.base import _LEGACY_PRESET_ALIASES, CANONICAL_MODEL_SPECS

        low = req_model.strip().lower()
        candidate = low
        for prefix in ("lucid-machines/", "lucid/", "triune/", "junkie/"):
            if low.startswith(prefix):
                tail = low[len(prefix) :].strip()
                if prefix == "junkie/" and f"junkie-{tail}" in CANONICAL_MODEL_SPECS:
                    candidate = f"junkie-{tail}"
                elif prefix == "junkie/" and f"junkie-{tail}" in _LEGACY_PRESET_ALIASES:
                    candidate = f"junkie-{tail}"
                elif prefix == "triune/" and f"triune-{tail}" in CANONICAL_MODEL_SPECS:
                    candidate = f"triune-{tail}"
                elif prefix == "triune/" and f"triune-{tail}" in _LEGACY_PRESET_ALIASES:
                    candidate = f"triune-{tail}"
                else:
                    candidate = tail
                break

        if candidate in CANONICAL_MODEL_SPECS or candidate in _LEGACY_PRESET_ALIASES:
            return True, candidate
        if re.match(r"^(?:triune|junkie|lucid)(?:$|[-_/])", low):
            return True, candidate

        if getattr(pytorch_state, "active_runtime", "pytorch") == "pytorch":
            active_id = str(getattr(pytorch_state, "active_model_id", "") or "").strip().lower()
            active_ckpt = str(getattr(pytorch_state, "active_checkpoint", "") or "").strip().lower()
            if (active_id and low == active_id) or (active_ckpt and low == active_ckpt):
                return True, active_id or candidate

        return False, candidate

    def _ensure_local_triune_model(req_model: str, candidate_id: str) -> str:
        """Ensure local Triune model + tokenizer are initialized without mutating session_state.json."""
        if not HAS_TORCH or TriuneTransformer is None:
            return req_model

        from lucid_machines.model.base import _LEGACY_PRESET_ALIASES, CANONICAL_MODEL_SPECS, get_model_spec

        with pytorch_state.worker_lock:
            if pytorch_state.model_ejected and pytorch_state.model is None:
                raise HTTPException(status_code=409, detail="Local model ejected. Load a model first.")
            if candidate_id in CANONICAL_MODEL_SPECS or candidate_id in _LEGACY_PRESET_ALIASES:
                target_id = candidate_id
            else:
                if (
                    getattr(pytorch_state, "model", None) is not None
                    and getattr(pytorch_state, "active_runtime", "pytorch") == "pytorch"
                ):
                    pytorch_state.load_tokenizer()
                    return str(getattr(pytorch_state, "active_model_id", None) or req_model)
                target_id = str(getattr(pytorch_state, "active_model_id", None) or "triune-small").strip().lower()

            if (
                getattr(pytorch_state, "model", None) is not None
                and getattr(pytorch_state, "active_runtime", "pytorch") == "pytorch"
            ):
                cur_id = str(getattr(pytorch_state, "active_model_id", "") or "").strip().lower()
                target_canon = _LEGACY_PRESET_ALIASES.get(target_id, target_id)
                cur_canon = _LEGACY_PRESET_ALIASES.get(cur_id, cur_id)
                if target_id == cur_id or target_canon == cur_canon:
                    pytorch_state.load_tokenizer()
                    return str(getattr(pytorch_state, "active_model_id", None) or req_model)

            spec = get_model_spec(target_id)
            total_p, _ = spec.compute_exact_params()
            if total_p > 1_000_000_000:
                if (
                    getattr(pytorch_state, "model", None) is not None
                    and getattr(pytorch_state, "active_runtime", "pytorch") == "pytorch"
                ):
                    pytorch_state.load_tokenizer()
                    return str(getattr(pytorch_state, "active_model_id", None) or req_model)
                pytorch_state.reconfigure_architecture("triune-small", instantiate_model=True, persist=False)
                pytorch_state.explicit_architecture_active = True
                return req_model

            pytorch_state.reconfigure_architecture(target_id, instantiate_model=True, persist=False)
            pytorch_state.explicit_architecture_active = True
            return req_model

    def resolve_agent_backend(req_model: Optional[str]) -> tuple[Optional[str], Optional[Any]]:
        """Resolve agent model references across external providers and local Triune/Junkie runtimes."""

        def _local_pt_completion(messages, **_kwargs):
            recent = (
                [messages[0], *messages[-6:]] if len(messages) > 7 else list(messages)
            ) if messages else []
            prompt_txt = "\n\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}" for m in recent
            ).strip() or "Hello"
            is_cpu = getattr(getattr(pytorch_state, "device", None), "type", "cpu") == "cpu"
            default_max = 384 if is_cpu else 1024
            raw_max = int(_kwargs.get("max_new_tokens") or _kwargs.get("max_tokens") or default_max)
            max_tok = max(64, min(512 if is_cpu else 2048, raw_max))
            temp = _kwargs.get("temperature")
            temperature = float(0.35 if temp is None else temp)
            with pytorch_state.worker_lock:
                # The harness already supplies the tool catalog and JSON action
                # protocol. Preserve roles instead of wrapping it all as one user.
                tok = getattr(pytorch_state, "tokenizer", None)
                formatted = False
                if recent and getattr(tok, "chat_template", None):
                    opts = {"enable_thinking": False} if "enable_thinking" in str(tok.chat_template) else {}
                    try:
                        prompt_txt = tok.apply_chat_template(
                            recent, tokenize=False, add_generation_prompt=True, **opts
                        )
                        formatted = True
                    except Exception:
                        pass
                res = pytorch_state.generate_text(
                    prompt_txt,
                    max_new_tokens=max_tok,
                    temperature=temperature,
                    prompt_is_formatted=formatted,
                )
            reply = {"content": str(res.get("text") or ""), "tool_calls": []}
            if res.get("tokens_count") is not None:
                reply["usage"] = {
                    "tokens_count": int(res.get("tokens_count") or 0),
                    "vram_gb": res.get("vram_gb") or 0.0,
                }
            return reply

        raw_model = str(req_model).strip() if req_model is not None else ""
        if not raw_model:
            has_loaded = bool(
                getattr(pytorch_state, "weights_loaded", False)
                or getattr(pytorch_state, "model", None) is not None
            )
            if has_loaded:
                if getattr(pytorch_state, "active_runtime", "pytorch") == "ollama" and pytorch_state.ollama_model_tag:
                    return f"ollama:{pytorch_state.ollama_model_tag}", None
                if HAS_TORCH:
                    pytorch_state.load_tokenizer()
                return (getattr(pytorch_state, "active_model_id", None) or "triune-small"), _local_pt_completion
            return None, None

        if _is_external_model_ref(raw_model):
            return raw_model, None

        is_local, candidate_id = _match_local_triune_spec(raw_model)
        if not is_local:
            return raw_model, None

        chosen_model = _ensure_local_triune_model(raw_model, candidate_id)
        return chosen_model, _local_pt_completion

    _resolve_agent_backend = resolve_agent_backend

    @router.post("/v1/agents/run")
    async def run_agent_harness_endpoint(req: AgentRunRequest) -> Any:
        """Execute an autonomous AgentHarness reasoning & tool-use loop for a goal."""
        from lucid_machines.agents import AgentHarness
        from lucid_machines.api.server import _get_env
        from lucid_machines.api.workspace_routes import workspace_manager

        allow_agent_writes = _get_env("ALLOW_AGENT_WRITES").strip().lower() in {"1", "true", "yes"}
        if req.allow_writes and not allow_agent_writes:
            return JSONResponse(
                status_code=403,
                content={
                    "status": "error",
                    "detail": "Security restriction: agent workspace writes via API are disabled by default (set LUCID_MACHINES_ALLOW_AGENT_WRITES=1).",
                    "message": "Security restriction: agent workspace writes via API are disabled by default (set LUCID_MACHINES_ALLOW_AGENT_WRITES=1).",
                },
            )
        chosen_model, local_completion = await asyncio.to_thread(resolve_agent_backend, req.model)
        harness = AgentHarness(
            workspace=workspace_manager.root,
            model=chosen_model,
            allow_shell=False,
            allow_writes=bool(req.allow_writes and allow_agent_writes),
            completion_fn=local_completion,
        )
        auto_persona = str(req.persona or "auto").lower() == "auto"
        auto_depth = str(req.reasoning_depth or "auto").lower() == "auto"
        if not auto_persona:
            harness.state_controller.shift(
                persona=str(req.persona),
                reasoning_depth=None if auto_depth else str(req.reasoning_depth),
                reason="API request",
            )
        elif not auto_depth:
            harness.state_controller.shift(reasoning_depth=str(req.reasoning_depth), reason="API request")

        t0_agent = time.perf_counter()
        try:
            result = await asyncio.to_thread(
                harness.run_goal,
                req.goal,
                max_steps=max(1, min(20, int(req.max_steps))),
                auto_persona=auto_persona,
                auto_depth=auto_depth,
            )
            elapsed_ms = round((time.perf_counter() - t0_agent) * 1000.0, 1)
            run_record = {
                "run_id": f"agent-{uuid.uuid4().hex[:10]}",
                "kind": "single",
                "timestamp": time.time(),
                "goal": req.goal,
                "persona": req.persona,
                "reasoning_depth": req.reasoning_depth,
                "status": "success",
                "elapsed_ms": elapsed_ms,
                "steps": result.get("trace", result.get("steps", [])),
                "final_answer": result.get("final_answer", result.get("answer", "")),
            }
            _record_run_history("agent_run_history", run_record)
            return {"status": "success", "run_id": run_record["run_id"], "elapsed_ms": elapsed_ms, **result}
        except Exception as exc:
            _record_run_history(
                "agent_run_history",
                {
                    "run_id": f"agent-{uuid.uuid4().hex[:10]}",
                    "kind": "single",
                    "timestamp": time.time(),
                    "goal": req.goal,
                    "persona": req.persona,
                    "status": "error",
                    "error": str(exc),
                    "steps": [],
                },
            )
            return {"status": "error", "message": str(exc)}

    @router.post("/v1/agents/orchestrate")
    async def orchestrate_agent_team_endpoint(req: AgentOrchestrateRequest) -> Any:
        """Dispatch a parallel or sequential specialist team via MultiAgentOrchestrator."""
        from lucid_machines.agents import AgentHarness, MultiAgentOrchestrator
        from lucid_machines.api.server import _get_env
        from lucid_machines.api.workspace_routes import workspace_manager

        allow_agent_writes = _get_env("ALLOW_AGENT_WRITES").strip().lower() in {"1", "true", "yes"}
        if req.allow_writes and not allow_agent_writes:
            return JSONResponse(
                status_code=403,
                content={
                    "status": "error",
                    "detail": "Security restriction: agent workspace writes via API are disabled by default (set LUCID_MACHINES_ALLOW_AGENT_WRITES=1).",
                    "message": "Security restriction: agent workspace writes via API are disabled by default (set LUCID_MACHINES_ALLOW_AGENT_WRITES=1).",
                },
            )
        chosen_model, local_completion = await asyncio.to_thread(resolve_agent_backend, req.model)
        harness = AgentHarness(
            workspace=workspace_manager.root,
            model=chosen_model,
            allow_shell=False,
            allow_writes=bool(req.allow_writes and allow_agent_writes),
            completion_fn=local_completion,
        )
        orchestrator = MultiAgentOrchestrator(harness=harness)
        t0_orch = time.perf_counter()
        try:
            summary = await asyncio.to_thread(
                orchestrator.orchestrate_team,
                req.goal,
                list(req.personas),
                mode=req.mode,
                model=chosen_model,
                max_workers=max(1, min(8, int(req.max_workers))),
                max_steps=max(1, min(16, int(req.max_steps))),
            )
            elapsed_ms = round((time.perf_counter() - t0_orch) * 1000.0, 1)
            run_record = {
                "run_id": f"orch-{uuid.uuid4().hex[:10]}",
                "kind": "orchestrate",
                "mode": req.mode,
                "timestamp": time.time(),
                "goal": req.goal,
                "personas": list(req.personas),
                "status": "success",
                "elapsed_ms": elapsed_ms,
                "steps": summary.get("worker_results", summary.get("results", [])),
                "final_answer": summary.get("synthesis", summary.get("final_answer", "")),
            }
            _record_run_history("agent_run_history", run_record)
            return {"status": "success", "run_id": run_record["run_id"], "elapsed_ms": elapsed_ms, **summary}
        except Exception as exc:
            _record_run_history(
                "agent_run_history",
                {
                    "run_id": f"orch-{uuid.uuid4().hex[:10]}",
                    "kind": "orchestrate",
                    "mode": req.mode,
                    "timestamp": time.time(),
                    "goal": req.goal,
                    "personas": list(req.personas),
                    "status": "error",
                    "error": str(exc),
                    "steps": [],
                },
            )
            return {"status": "error", "message": str(exc)}

    # Tokenizer Endpoint
    @router.post("/v1/tokenizer/tokenize")
    async def tokenize_text_endpoint(req: TokenizeRequest) -> Dict[str, Any]:
        """Tokenize text using active tokenizer or character/word hashing fallback."""
        text = req.text
        if not text:
            return {"tokens": [], "vocab_size": 4000, "tokenizer": "none"}
        tokenizer = None
        project_root = Path(__file__).resolve().parent.parent.parent
        for t_path in (project_root / "triune_tokenizer.json", "triune_tokenizer.json", "tokenizer.json"):
            p = Path(t_path)
            if p.is_file():
                try:
                    from lucid_machines.data.tokenizer import load_tokenizer

                    tokenizer = load_tokenizer(p)
                    break
                except Exception:
                    pass
        if tokenizer:
            encoded = tokenizer.encode(text)
            tokens = []
            for tid in encoded.ids:
                t_str = tokenizer.decode([tid])
                if not t_str or "\ufffd" in t_str:
                    tok_sym = tokenizer.id_to_token(tid)
                    t_str = tok_sym.replace("Ġ", " ").replace("Ċ", "\n") if tok_sym else f"[{tid}]"
                else:
                    t_str = t_str.replace("Ġ", " ").replace("Ċ", "\n")
                tokens.append({"id": tid, "text": t_str})
            return {"status": "success", "tokens": tokens, "vocab_size": tokenizer.get_vocab_size(), "tokenizer": "BPE"}
        else:
            return {
                "status": "unavailable",
                "tokens": [],
                "tokenizer": None,
                "message": "No Triune tokenizer is configured. Load a tokenizer to preview real token IDs.",
            }

    # Datasets Endpoint
    @router.get("/v1/datasets")
    async def list_datasets() -> Dict[str, Any]:
        """List active datasets, local files, and streaming presets."""
        datasets = [
            {
                "id": "fineweb-edu",
                "name": "HuggingFaceFW/fineweb-edu",
                "config": "sample-10BT",
                "tokens": "10,000,000,000",
                "status": "Streaming Preset",
                "type": "streaming",
            },
            {
                "id": "tinystories",
                "name": "roneneldan/TinyStories",
                "config": "",
                "tokens": "470,000,000",
                "status": "Streaming Preset",
                "type": "streaming",
            },
            {
                "id": "wikitext-103",
                "name": "Salesforce/wikitext",
                "config": "wikitext-103-raw-v1",
                "tokens": "103,000,000",
                "status": "Streaming Preset",
                "type": "streaming",
            },
            {
                "id": "openwebtext",
                "name": "Skylion007/openwebtext",
                "config": "",
                "tokens": "8,000,000,000",
                "status": "Streaming Preset",
                "type": "streaming",
            },
            {
                "id": "gsm8k",
                "name": "openai/gsm8k",
                "config": "main",
                "tokens": "8,500",
                "status": "Streaming Preset",
                "type": "streaming",
            },
        ]
        seen_paths = set()
        for d_dir in ("data", "datasets"):
            p = Path(d_dir)
            if p.is_dir():
                for ext in ("*.jsonl", "*.parquet", "*.json", "*.txt", "*.csv"):
                    for f in p.glob(ext):
                        full_str = str(f).replace("\\", "/")
                        if full_str in seen_paths:
                            continue
                        seen_paths.add(full_str)
                        size_mb = round(f.stat().st_size / (1024 * 1024), 2)
                        tokens_est = int(size_mb * 250000)
                        tokens_str = (
                            f"~{tokens_est / 1_000_000:.1f}M (est)"
                            if tokens_est >= 1_000_000
                            else f"~{tokens_est:,} (est)"
                        )
                        datasets.append(
                            {
                                "id": f.stem,
                                "name": f.name,
                                "path": full_str,
                                "tokens": tokens_str,
                                "status": f"Local File ({size_mb} MB)",
                                "type": "local",
                            }
                        )
        return {"datasets": datasets}

    class DatasetRegisterLocalRequest(BaseModel):
        path: str
        name: Optional[str] = None

    @router.post("/v1/datasets/local/register")
    async def register_local_dataset(req: DatasetRegisterLocalRequest) -> Any:
        """Register a local file (jsonl, parquet, txt, json) for dataset streaming or loading."""
        raw_path = str(req.path or "").strip()
        if (
            not raw_path
            or _has_traversal_syntax(raw_path)
            or not _is_path_confined(
                Path(raw_path),
                _get_allowed_roots(("data", "datasets"), "ALLOWED_DATA_ROOTS"),
            )
        ):
            return JSONResponse(
                status_code=403,
                content={
                    "status": "error",
                    "detail": "Security restriction: local dataset path must reside inside data/ or datasets/.",
                    "message": "Security restriction: local dataset path must reside inside data/ or datasets/.",
                },
            )
        p = Path(raw_path).resolve(strict=False)
        allowed_ds_exts = {".jsonl", ".json", ".parquet", ".txt", ".csv", ".tsv"}
        if p.suffix.lower() not in allowed_ds_exts:
            return JSONResponse(
                status_code=403,
                content={
                    "status": "error",
                    "detail": f"Security restriction: disallowed dataset format {p.suffix}",
                    "message": f"Security restriction: disallowed dataset format {p.suffix}",
                },
            )
        if not p.is_file():
            return {"status": "error", "message": f"Local file not found: {req.path}"}
        size_mb = round(p.stat().st_size / (1024 * 1024), 2)
        tokens_est = int(size_mb * 250000)
        tokens_str = (
            f"~{tokens_est / 1_000_000:.1f}M tokens (est)"
            if tokens_est >= 1_000_000
            else f"~{tokens_est:,} tokens (est)"
        )
        ds_name = req.name or p.name
        log_msg = f"[DATASET] Registered local dataset file '{ds_name}' ({size_mb} MB, {tokens_str})."
        pytorch_state.logs.insert(0, log_msg)
        return {
            "status": "success",
            "id": p.stem,
            "name": ds_name,
            "path": str(p).replace("\\", "/"),
            "size_mb": size_mb,
            "tokens": tokens_str,
            "message": log_msg,
        }

    class DatasetSelectRequest(BaseModel):
        dataset_path: str
        config: Optional[str] = None
        split: str = "train"
        text_column: Optional[str] = None

    class DatasetStreamConnectRequest(BaseModel):
        dataset_name: str
        config: Optional[str] = None
        split: str = "train"
        text_column: Optional[str] = None

    class CacheRequest(DatasetStreamConnectRequest):
        rows: int = 1000

    @router.post("/v1/datasets/cache")
    async def cache_dataset(req: CacheRequest):
        from lucid_machines.api.hub_cache import cache_text

        repo = req.dataset_name.strip()
        if not _SAFE_HF_REPO_RE.fullmatch(repo) or ".." in repo or not 1 <= req.rows <= 10000:
            raise HTTPException(400, "Use owner/dataset and 1–10000 rows.")
        try:
            path, count, reused = await asyncio.to_thread(
                cache_text, repo, req.config, req.split, req.text_column, req.rows,
                pytorch_state.hf_token or os.getenv("HF_TOKEN"),
            )
        except Exception as exc:
            # Hub errors may include signed download URLs.
            reason = "Check Hub access, split, configuration and text column."
            if isinstance(exc, ValueError) and str(exc).startswith("Text exceeds 32 MiB"):
                reason = "Text exceeds 32 MiB. Choose fewer rows."
            raise HTTPException(422, reason) from None
        return {"path": path.as_posix(), "name": path.name, "type": "local", "rows": count, "reused": reused}

    @router.post("/v1/datasets/select")
    async def select_dataset_endpoint(req: DatasetSelectRequest) -> Any:
        """Activate dataset for live training, LoRA, and DAG pipeline."""
        from lucid_machines.agents.tools import validate_http_url

        p_str = req.dataset_path.strip()
        if p_str.startswith("http://") or p_str.startswith("https://"):
            try:
                validate_http_url(p_str, allow_local_services=False)
                res = await asyncio.to_thread(pytorch_state.connect_url_stream, p_str, req.text_column)
                return res
            except (PermissionError, ValueError) as ssrf_err:
                return JSONResponse(
                    status_code=403,
                    content={
                        "status": "error",
                        "detail": f"Security restriction: {ssrf_err}",
                        "message": f"Security restriction: {ssrf_err}",
                    },
                )
            except Exception as err:
                return {"status": "error", "message": f"Failed to stream from URL '{p_str}': {err}"}

        canonical_hf_aliases = {
            "fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
            "HuggingFaceFW/fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
            "streaming": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
            "tinystories": ("roneneldan/TinyStories", None, "text"),
            "roneneldan/TinyStories": ("roneneldan/TinyStories", None, "text"),
            "wikitext": ("Salesforce/wikitext", "wikitext-103-raw-v1", "text"),
            "wikitext-103": ("Salesforce/wikitext", "wikitext-103-raw-v1", "text"),
            "wikitext-103-raw-v1": ("Salesforce/wikitext", "wikitext-103-raw-v1", "text"),
            "Salesforce/wikitext": ("Salesforce/wikitext", "wikitext-103-raw-v1", "text"),
            "openwebtext": ("Skylion007/openwebtext", None, "text"),
            "Skylion007/openwebtext": ("Skylion007/openwebtext", None, "text"),
            "gsm8k": ("openai/gsm8k", "main", "question"),
            "openai/gsm8k": ("openai/gsm8k", "main", "question"),
            "c4": ("allenai/c4", "en", "text"),
            "allenai/c4": ("allenai/c4", "en", "text"),
            "falcon-refinedweb": ("tiiuae/falcon-refinedweb", None, "content"),
            "tiiuae/falcon-refinedweb": ("tiiuae/falcon-refinedweb", None, "content"),
        }

        if p_str in canonical_hf_aliases:
            canon_name, canon_cfg, canon_col = canonical_hf_aliases[p_str]
            cfg = req.config or canon_cfg
            col = req.text_column or canon_col
            try:
                res = await asyncio.to_thread(pytorch_state.connect_hf_stream, canon_name, cfg, req.split, col)
                return res
            except Exception as err:
                return {"status": "error", "message": f"Failed to stream Hugging Face dataset '{canon_name}': {err}"}

        if _has_traversal_syntax(p_str):
            return JSONResponse(
                status_code=403,
                content={
                    "status": "error",
                    "detail": "Security restriction: path traversal is not permitted in dataset_path.",
                    "message": "Security restriction: path traversal is not permitted in dataset_path.",
                },
            )

        is_hf = bool(_SAFE_HF_REPO_RE.fullmatch(p_str) and not Path(p_str).exists())
        if is_hf:
            try:
                res = await asyncio.to_thread(
                    pytorch_state.connect_hf_stream, p_str, req.config, req.split, req.text_column
                )
                return res
            except Exception as err:
                return {"status": "error", "message": f"Failed to stream Hugging Face dataset '{p_str}': {err}"}

        if not _is_path_confined(Path(p_str), _get_allowed_roots(("data", "datasets"), "ALLOWED_DATA_ROOTS")):
            return JSONResponse(
                status_code=403,
                content={
                    "status": "error",
                    "detail": "Security restriction: dataset_path must reside inside data/ or datasets/.",
                    "message": "Security restriction: dataset_path must reside inside data/ or datasets/.",
                },
            )

        def activate_local():
            with pytorch_state.worker_lock:
                if pytorch_state.is_training:
                    raise HTTPException(409, "Pause training before changing datasets.")
                if not Path(p_str).is_file():
                    raise HTTPException(404, "Dataset file not found.")
                previous = pytorch_state.dataset_path
                try:
                    pytorch_state.load_training_data(p_str)
                    pytorch_state._save_persisted_session_state()
                except Exception:
                    pytorch_state.dataset_path = previous
                    raise HTTPException(422, "Cannot prepare this file. Check text and sequence length.") from None

        await asyncio.to_thread(activate_local)
        return {
            "status": "success",
            "dataset_path": pytorch_state.dataset_path,
            "sequences": len(pytorch_state.data_chunks),
            "message": f"Active dataset set to {pytorch_state.dataset_path}",
        }

    @router.post("/v1/datasets/stream/connect")
    async def connect_dataset_stream_endpoint(req: DatasetStreamConnectRequest) -> Any:
        """Connect directly to any Hugging Face dataset or HTTP URL for live training streaming."""
        from lucid_machines.agents.tools import validate_http_url

        name = req.dataset_name.strip()
        if not name:
            return {"status": "error", "message": "Dataset identifier or URL cannot be empty."}

        try:
            if name.startswith("http://") or name.startswith("https://"):
                validate_http_url(name, allow_local_services=False)
                res = await asyncio.to_thread(pytorch_state.connect_url_stream, name, req.text_column)
            else:
                if _has_traversal_syntax(name):
                    return JSONResponse(
                        status_code=403,
                        content={
                            "status": "error",
                            "detail": "Security restriction: invalid dataset stream identifier.",
                            "message": "Security restriction: invalid dataset stream identifier.",
                        },
                    )
                res = await asyncio.to_thread(
                    pytorch_state.connect_hf_stream, name, req.config, req.split, req.text_column
                )
            return res
        except (PermissionError, ValueError) as ssrf_err:
            return JSONResponse(
                status_code=403,
                content={
                    "status": "error",
                    "detail": f"Security restriction: {ssrf_err}",
                    "message": f"Security restriction: {ssrf_err}",
                },
            )
        except Exception as exc:
            return {"status": "error", "message": f"Could not stream from '{name}': {exc}"}

    @router.get("/v1/datasets/stream/status")
    async def get_dataset_stream_status() -> Dict[str, Any]:
        """Get live telemetry and buffer status of active dataset stream."""
        return {
            "is_streaming": pytorch_state.is_streaming_hf,
            "dataset_name": pytorch_state.hf_dataset_name
            if pytorch_state.is_streaming_hf
            else (pytorch_state.dataset_name if pytorch_state.data_chunks else ""),
            "dataset_type": pytorch_state.dataset_type,
            "config": pytorch_state.hf_config if pytorch_state.is_streaming_hf else None,
            "split": pytorch_state.hf_split if pytorch_state.is_streaming_hf else None,
            "text_column": pytorch_state.hf_text_column if pytorch_state.is_streaming_hf else None,
            "buffered_chunks": len(pytorch_state.hf_stream_buffer),
            "stats": pytorch_state.hf_stream_stats if pytorch_state.is_streaming_hf else {},
            "hf_token_configured": bool(pytorch_state.hf_token or os.environ.get("HF_TOKEN")),
            "active_batch_preview": pytorch_state.current_batch_preview,
        }

    # BYOK Provider Credentials Endpoints
    @router.post("/v1/byok/save")
    async def save_byok_keys(req: BYOKSaveRequest) -> Dict[str, Any]:
        """Save API provider keys to Studio configuration and the active runtime environment."""
        supported = {"openai", "anthropic", "gemini", "huggingface", "wandb"}
        unknown = set(req.keys) - supported
        if unknown:
            raise HTTPException(
                status_code=400, detail=f"Unsupported credential provider(s): {', '.join(sorted(unknown))}"
            )
        cfg = await asyncio.to_thread(module_manager.get_config)
        existing_byok = cfg.get("byok_keys", {})
        merged_byok = dict(existing_byok) if isinstance(existing_byok, dict) else {}
        for k, v in req.keys.items():
            value = v.strip()
            if value and not _is_masked(value):
                merged_byok[k] = value
        cfg["byok_keys"] = merged_byok
        explicitly_entered = {
            f"byok:{provider}"
            for provider, value in req.keys.items()
            if value.strip() and not _is_masked(value.strip())
        }
        try:
            await asyncio.to_thread(
                module_manager.save_config,
                cfg,
                force_secure_secrets=explicitly_entered,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        hf_tok = req.keys.get("huggingface", "").strip()
        if hf_tok and not _is_masked(hf_tok):
            os.environ["HF_TOKEN"] = hf_tok
            os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_tok
            pytorch_state.hf_token = hf_tok
            log_msg = "[AUTH] Hugging Face Access Token registered and active in runtime."
            pytorch_state.logs.insert(0, log_msg)
        else:
            hf_tok = ""

        openai_k = req.keys.get("openai", "").strip()
        if openai_k and not _is_masked(openai_k):
            os.environ["OPENAI_API_KEY"] = openai_k

        anthropic_k = req.keys.get("anthropic", "").strip()
        if anthropic_k and not _is_masked(anthropic_k):
            os.environ["ANTHROPIC_API_KEY"] = anthropic_k

        gemini_k = req.keys.get("gemini", "").strip()
        if gemini_k and not _is_masked(gemini_k):
            os.environ["GEMINI_API_KEY"] = gemini_k

        wandb_k = req.keys.get("wandb", "").strip()
        if wandb_k and not _is_masked(wandb_k):
            os.environ["WANDB_API_KEY"] = wandb_k
            pytorch_state.wandb_key = wandb_k
            log_msg = "[AUTH] Weights & Biases API Key registered and active in runtime."
            pytorch_state.logs.insert(0, log_msg)
        else:
            wandb_k = ""

        if hf_tok and wandb_k:
            return {
                "status": "saved",
                "message": "BYOK credentials saved. Hugging Face is active; verify W&B separately to confirm its SDK and account access.",
            }
        if hf_tok:
            return {
                "status": "saved",
                "message": "BYOK credentials saved. Hugging Face Access Token activated for this runtime.",
            }
        if wandb_k:
            return {
                "status": "saved",
                "message": "W&B key saved for this runtime. Verify the connection to confirm the SDK and account access.",
            }
        return {"status": "saved", "message": "BYOK credentials saved to Studio configuration."}

    @router.post("/v1/byok/test")
    async def test_byok_key(req: BYOKTestRequest) -> Dict[str, Any]:
        """Verify provider credentials with a lightweight authenticated API request."""
        provider = req.provider.lower()
        key = req.key.strip()
        if provider not in {"openai", "anthropic", "gemini", "huggingface", "wandb"}:
            raise HTTPException(status_code=400, detail=f"Unsupported credential provider: {provider}")
        if not key or _is_masked(key):
            try:
                cfg = await asyncio.to_thread(module_manager.get_config)
                saved_keys = cfg.get("byok_keys", {}) if isinstance(cfg, dict) else {}
                if isinstance(saved_keys, dict):
                    key = str(saved_keys.get(provider, "") or "").strip()
                    if _is_masked(key):
                        key = ""
            except Exception:
                key = ""
            if not key:
                env_names = {
                    "openai": ("OPENAI_API_KEY",),
                    "anthropic": ("ANTHROPIC_API_KEY",),
                    "gemini": ("GEMINI_API_KEY",),
                    "huggingface": ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"),
                    "wandb": ("WANDB_API_KEY",),
                }
                key = next(
                    (
                        os.environ.get(name, "").strip()
                        for name in env_names[provider]
                        if os.environ.get(name, "").strip()
                    ),
                    "",
                )
        if not key:
            return {
                "provider": provider,
                "status": "empty",
                "message": "No saved key is configured. Enter a key and save it first.",
            }

        if provider == "wandb":
            if len(key) < 20:
                return {
                    "provider": provider,
                    "status": "invalid",
                    "message": "Weights & Biases API key is typically a 40-character hexadecimal string.",
                }
            try:
                import wandb

                login = getattr(wandb, "login", None)
                if not callable(login):
                    return {
                        "provider": provider,
                        "status": "unavailable",
                        "message": "W&B key is saved, but the W&B SDK is not installed or is being shadowed by a local 'wandb' folder. Run Studio setup/repair, then restart the backend.",
                    }
                await asyncio.to_thread(login, key=key, relogin=True)
                os.environ["WANDB_API_KEY"] = key
                pytorch_state.wandb_key = key
                return {
                    "provider": provider,
                    "status": "valid",
                    "message": "✓ Weights & Biases authenticated successfully. Live metrics will sync to your W&B dashboard.",
                }
            except Exception as w_err:
                if isinstance(w_err, (ImportError, AttributeError, ModuleNotFoundError)):
                    return {
                        "provider": provider,
                        "status": "unavailable",
                        "message": (
                            "The W&B SDK is unavailable in this backend environment; "
                            "the key remains saved. Run Studio setup/repair, then restart the backend."
                        ),
                    }
                return {
                    "provider": provider,
                    "status": "error",
                    "message": f"W&B verification could not complete: {w_err}. Check network access and the key, then retry.",
                }
        if provider == "huggingface":
            if not (key.startswith("hf_") or len(key) >= 15):
                return {
                    "provider": provider,
                    "status": "invalid",
                    "message": "Hugging Face tokens typically start with hf_",
                }
            # Live verification with Hugging Face Hub whoami endpoint
            try:
                hf_req = urllib.request.Request(
                    "https://huggingface.co/api/whoami-v2",
                    headers={"Authorization": f"Bearer {key}", "User-Agent": "PolysomStudio/1.0"},
                )
                with urllib.request.urlopen(hf_req, timeout=10.0) as resp:
                    if resp.status == 200:
                        user_info = json.loads(resp.read().decode("utf-8"))
                        username = user_info.get("name", "user")
                        user_type = user_info.get("type", "user")
                        orgs = [o.get("name") for o in user_info.get("orgs", []) if o.get("name")]
                        org_str = f" • Orgs: {', '.join(orgs)}" if orgs else ""

                        # Apply to live environment
                        os.environ["HF_TOKEN"] = key
                        os.environ["HUGGING_FACE_HUB_TOKEN"] = key
                        pytorch_state.hf_token = key

                        return {
                            "provider": provider,
                            "status": "valid",
                            "user": username,
                            "message": f"✓ Authenticated as @{username} [{user_type}]{org_str}. Full gated dataset streaming enabled!",
                        }
            except urllib.error.HTTPError as hf_err:
                if hf_err.code in (401, 403):
                    return {
                        "provider": provider,
                        "status": "invalid",
                        "message": f"Authentication failed: Invalid Hugging Face token (HTTP {hf_err.code}).",
                    }
                return {
                    "provider": provider,
                    "status": "warning",
                    "message": f"Hugging Face Hub returned HTTP {hf_err.code}.",
                }
            except urllib.error.URLError:
                return {
                    "provider": provider,
                    "status": "warning",
                    "message": "Could not reach Hugging Face Hub; token was not verified.",
                }
            except Exception:
                return {
                    "provider": provider,
                    "status": "warning",
                    "message": "Could not verify token because the Hub response was unavailable or malformed.",
                }

        if provider == "openai":
            check_req = urllib.request.Request(
                "https://api.openai.com/v1/models",
                headers={"Authorization": f"Bearer {key}", "User-Agent": "PolysomStudio/1.0"},
            )
        elif provider == "anthropic":
            check_req = urllib.request.Request(
                "https://api.anthropic.com/v1/models?limit=1",
                headers={"x-api-key": key, "anthropic-version": "2023-06-01", "User-Agent": "PolysomStudio/1.0"},
            )
        else:
            check_req = urllib.request.Request(
                "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1",
                headers={"x-goog-api-key": key, "User-Agent": "PolysomStudio/1.0"},
            )
        try:
            with urllib.request.urlopen(check_req, timeout=10.0) as resp:
                if resp.status == 200:
                    return {
                        "provider": provider,
                        "status": "valid",
                        "message": f"{provider.upper()} authenticated successfully.",
                    }
                return {
                    "provider": provider,
                    "status": "warning",
                    "message": f"Provider returned HTTP {resp.status}; credential was not confirmed.",
                }
        except urllib.error.HTTPError as provider_err:
            if provider_err.code in (401, 403):
                return {
                    "provider": provider,
                    "status": "invalid",
                    "message": f"Authentication rejected (HTTP {provider_err.code}). Check the key and its permissions.",
                }
            if provider_err.code == 429:
                return {
                    "provider": provider,
                    "status": "warning",
                    "message": "Provider accepted the request but rate-limited the check; review quota and try again.",
                }
            return {
                "provider": provider,
                "status": "warning",
                "message": f"Provider returned HTTP {provider_err.code}; check provider availability and account access.",
            }
        except urllib.error.URLError:
            return {
                "provider": provider,
                "status": "warning",
                "message": "Could not reach provider; credential was not verified. Check network access and try again.",
            }
        except Exception:
            return {
                "provider": provider,
                "status": "warning",
                "message": "Provider response could not be verified. Check provider availability and try again.",
            }

    @router.get("/api/plugins/nodes")
    @router.get("/v1/plugins/nodes")
    @router.get("/v1/plugins")
    async def get_plugin_nodes() -> List[Dict[str, Any]]:
        """Return serializable node definitions for Polysom Studio Node Graph UI."""
        if node_registry is not None and hasattr(node_registry, "list_nodes"):
            return node_registry.list_nodes()
        return []

    @router.get("/v1/nodes/catalog")
    async def get_nodes_catalog() -> List[Dict[str, Any]]:
        """Return strongly-typed node catalog with port contracts and execution vs specification types."""
        if node_registry is not None and hasattr(node_registry, "get_catalog"):
            return node_registry.get_catalog()
        if node_registry is not None and hasattr(node_registry, "list_nodes"):
            return node_registry.list_nodes()
        return []

    @router.get("/v1/models/active")
    @router.get("/v1/playground/neurons")
    async def get_playground_neurons() -> Dict[str, Any]:
        """Return real-time active model architecture spec and NeuronScope telemetry."""
        from lucid_machines.ops._c_bridge import get_native_c_info
        from lucid_machines.runtime.neuron_scope import NeuronScope

        scope = getattr(pytorch_state, "neuron_scope", None)
        current_model = getattr(pytorch_state, "model", None)
        if current_model is not None:
            if scope is None:
                scope = NeuronScope(current_model)
                pytorch_state.neuron_scope = scope
            elif getattr(scope, "model", None) is not current_model:
                scope.detach()
                scope.model = current_model

        has_cuda = bool(HAS_TORCH and torch is not None and torch.cuda.is_available())
        graphics_interop = "CPU-rendered canvas; CUDA device detected" if has_cuda else "CPU-rendered canvas"

        arch_spec = getattr(pytorch_state, "architecture_spec", {}) or {}
        active_id = getattr(pytorch_state, "active_model_id", "triune-base") or "triune-base"
        num_layers = int(arch_spec.get("num_layers", 8) or 8)
        num_heads = int(arch_spec.get("num_heads", 6) or 6)
        num_experts = int(arch_spec.get("num_experts", 4) or 4)
        hidden_dim = int(arch_spec.get("hidden_dim", 384) or 384)
        reflex_exit = int(arch_spec.get("reflex_exit_layer", 2) or 2)
        limbic_exit = int(arch_spec.get("limbic_exit_layer", 5) or 5)

        layer_mapping = []
        for i in range(num_layers):
            if i == 0:
                tier = "reflex"
                lbl = "Prefix Dense Block"
                mech = "RoPE Multi-Head Attention + GELU FFN"
                is_moe = False
            elif i <= reflex_exit:
                tier = "reflex"
                lbl = f"Reflex Block {i}" + (" [Early Exit]" if i == reflex_exit else "")
                mech = (
                    "RoPE Attention + Early Exit Classification Tap"
                    if i == reflex_exit
                    else "RoPE Attention + Dense FFN"
                )
                is_moe = False
            elif i <= limbic_exit:
                tier = "limbic"
                lbl = f"Limbic MoE Block {i} ({num_experts} Experts)" + (" [Mid Exit]" if i == limbic_exit else "")
                mech = f"CentroidSteer Riemannian Manifold MoE (Top-2 of {num_experts} Experts)"
                is_moe = True
            else:
                tier = "cortex"
                lbl = f"Cortex GLA Block {i}"
                mech = "Vectorised Gated Linear Attention (GLA) Recurrent Memory"
                is_moe = False

            layer_mapping.append(
                {
                    "layer_index": i,
                    "original_name": f"transformer.layers.{i}",
                    "original_type": "DenseTransformerBlock",
                    "upgraded_tier": tier,
                    "upgraded_label": lbl,
                    "mechanism": mech,
                    "attention_complexity": "O(S) Linear Recurrent"
                    if tier == "cortex"
                    else "O(S^2) Scaled Dot-Product",
                    "sparsity_pct": 75 if is_moe else 0,
                    "total_experts": num_experts if is_moe else 0,
                    "active_experts": 2 if is_moe else 0,
                    "is_moe": is_moe,
                    "reflex_early_exit_prob": 0.82 if i == reflex_exit else 0.0,
                    "active_flops_ratio": round(2 / num_experts if is_moe else 1.0, 2),
                }
            )

        tier_summary = {
            "reflex_layers": reflex_exit + 1,
            "limbic_layers": max(1, limbic_exit - reflex_exit),
            "cortex_layers": max(1, num_layers - limbic_exit - 1),
            "limbic_experts": num_experts,
        }

        active_model_spec = {
            "model_id": active_id,
            "model_name": arch_spec.get("name", active_id),
            "num_layers": num_layers,
            "hidden_dim": hidden_dim,
            "num_heads": num_heads,
            "num_experts": num_experts,
            "reflex_exit_layer": reflex_exit,
            "limbic_exit_layer": limbic_exit,
            "tier_summary": tier_summary,
            "layer_mapping": layer_mapping,
            "performance_status": "not_benchmarked",
        }

        if scope is not None:
            snap = scope.get_snapshot()
            snap["num_layers"] = num_layers
            snap["graphics_interop"] = graphics_interop
            snap["cuda_active"] = has_cuda
            snap["graphics_api"] = "Canvas 2D"
            snap["active_model_id"] = active_id
            snap["architecture"] = arch_spec
            snap["active_model_spec"] = active_model_spec
            return snap
        return {
            "layers": {},
            "layer_bins": {},
            "num_layers": num_layers,
            "router_history": [],
            "active_tier": 0,
            "active_tier_name": "Reflex",
            "native_c_engine": get_native_c_info(),
            "graphics_interop": graphics_interop,
            "cuda_active": has_cuda,
            "graphics_api": "Canvas 2D",
            "active_model_id": active_id,
            "architecture": arch_spec,
            "active_model_spec": active_model_spec,
        }

    @router.get("/v1/telemetry/gpu")
    async def get_gpu_telemetry() -> Dict[str, Any]:
        """Return real live GPU/VRAM and latest inference timing telemetry."""
        from lucid_machines.api.telemetry_helpers import collect_gpu_telemetry

        return await asyncio.to_thread(collect_gpu_telemetry, pytorch_state, VRAMProfiler)

    @router.get("/v1/telemetry/mind")
    async def get_mind_telemetry() -> Dict[str, Any]:
        """Return Polysom 'Look Into The Mind' telemetry: 3-tier routing, CentroidSteer energy/drift, and MoE experts."""
        from lucid_machines.api.telemetry_helpers import collect_mind_telemetry

        return await asyncio.to_thread(collect_mind_telemetry, pytorch_state)

    @router.post("/v1/infer")
    async def infer_endpoint(req: ChatCompletionRequest) -> Any:
        """Convenience alias for /v1/chat/completions supporting full sampling and logprobs controls."""
        return await chat_completions(req)

    class TokenInspectRequest(BaseModel):
        text: str = ""
        top_k: int = Field(default=5, ge=1, le=20)
        max_tokens: int = Field(default=128, ge=1, le=512)

    @router.post("/v1/tokenizer/inspect")
    async def inspect_token_logprobs_endpoint(req: TokenInspectRequest) -> Dict[str, Any]:
        """Return real token probabilities, Shannon entropy (bits), and top-k candidates from the active model."""
        from lucid_machines.api.telemetry_helpers import compute_token_logprobs_and_entropy

        pytorch_state.load_tokenizer()
        if pytorch_state.model is None or pytorch_state.tokenizer is None:
            return {
                "available": False,
                "reason": "Active PyTorch model and tokenizer are not initialized; load or initialize a model first.",
                "tokens": [],
            }
        with pytorch_state.worker_lock:
            return await asyncio.to_thread(
                compute_token_logprobs_and_entropy,
                pytorch_state.model,
                pytorch_state.tokenizer,
                req.text,
                pytorch_state.device,
                top_k=req.top_k,
                max_tokens=req.max_tokens,
            )

    @router.get("/v1/dag/history")
    async def get_dag_run_history() -> Dict[str, Any]:
        """Return recent DAG execution runs with step-by-step node traces for replay."""
        return {"runs": list(getattr(pytorch_state, "dag_run_history", []))}

    @router.post("/v1/dag/replay/{run_id}")
    async def replay_dag_run(run_id: str) -> Any:
        """Re-execute a previously recorded DAG run by run_id."""
        history = list(getattr(pytorch_state, "dag_run_history", []))
        target = next((r for r in history if r.get("run_id") == run_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail=f"DAG run '{run_id}' not found in recent history.")
        replay_req = DAGExecuteRequest(
            nodes=target.get("nodes") or [],
            edges=target.get("edges") or [],
            run_id=f"replay-{uuid.uuid4().hex[:8]}",
        )
        return await execute_dag(replay_req)

    @router.get("/v1/agents/history")
    async def get_agent_run_history() -> Dict[str, Any]:
        """Return recent AgentHarness & MultiAgentOrchestrator run traces."""
        return {"runs": list(getattr(pytorch_state, "agent_run_history", []))}

    @router.get("/v1/configs")
    async def list_model_configs_endpoint() -> Dict[str, Any]:
        """List JSON model architecture presets inside models/configs/."""
        from lucid_machines.api.telemetry_helpers import list_model_configs

        roots = _get_allowed_roots(("models/configs",), "ALLOWED_CONFIG_ROOTS")
        return {"configs": list_model_configs(roots)}

    @router.get("/v1/configs/{config_name}")
    async def read_model_config_endpoint(config_name: str) -> Any:
        """Read a single confined model architecture JSON from models/configs/."""
        from lucid_machines.api.telemetry_helpers import resolve_confined_config_path

        roots = _get_allowed_roots(("models/configs",), "ALLOWED_CONFIG_ROOTS")
        target = resolve_confined_config_path(config_name, roots, _has_traversal_syntax, _is_path_confined)
        if target is None:
            raise HTTPException(status_code=403, detail="Security restriction: invalid or unconfined config name.")
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Config not found: {config_name}")
        try:
            data = json.loads(target.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid config JSON: {exc}") from exc
        return {"filename": target.name, "id": target.stem, "config": data}

    class ModelConfigUpdateRequest(BaseModel):
        config: Dict[str, Any]
        apply_to_engine: bool = False

    @router.post("/v1/configs/{config_name}")
    async def update_model_config_endpoint(config_name: str, req: ModelConfigUpdateRequest) -> Any:
        """Validate and update an existing JSON config inside models/configs/."""
        from lucid_machines.api.telemetry_helpers import resolve_confined_config_path

        roots = _get_allowed_roots(("models/configs",), "ALLOWED_CONFIG_ROOTS")
        target = resolve_confined_config_path(config_name, roots, _has_traversal_syntax, _is_path_confined)
        if target is None:
            raise HTTPException(status_code=403, detail="Security restriction: invalid or unconfined config name.")
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Config not found: {config_name}")
        cfg = dict(req.config or {})
        try:
            num_layers = int(cfg.get("num_layers", 4))
            hidden_dim = int(cfg.get("hidden_dim", 256))
            num_heads = int(cfg.get("num_heads", 4))
            num_experts = int(cfg.get("num_experts", 2))
            vocab_size = int(cfg.get("vocab_size", 32000))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Numeric architecture fields invalid: {exc}") from exc
        if num_layers < 4 or hidden_dim <= 0 or num_heads < 1 or num_experts < 1 or vocab_size < 256:
            raise HTTPException(
                status_code=422,
                detail="Architecture validation failed: require num_layers>=4, hidden_dim>0, num_heads>=1, num_experts>=1, vocab_size>=256.",
            )
        target.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        if req.apply_to_engine:
            pytorch_state.reconfigure_architecture(
                preset_id=target.stem,
                num_layers=num_layers,
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                head_dim=cfg.get("head_dim"),
                num_experts=num_experts,
            )
        return {"status": "saved", "filename": target.name, "applied": bool(req.apply_to_engine), "config": cfg}

    @router.get("/v1/datasets/preview")
    async def preview_dataset_endpoint(path: str = "", limit: int = 10) -> Any:
        """Preview sample records from a confined local dataset inside data/ or datasets/."""
        from lucid_machines.api.telemetry_helpers import preview_dataset_file

        roots = _get_allowed_roots(("data", "datasets"), "ALLOWED_DATA_ROOTS")
        code, payload = preview_dataset_file(path, roots, _has_traversal_syntax, _is_path_confined, limit=limit)
        if code != 200:
            return JSONResponse(status_code=code, content=payload)
        return payload

    class LaunchJunkieRequest(BaseModel):
        preset: str = "junkie"
        dataset_path: Optional[str] = None
        batch_size: Optional[int] = None
        seq_len: Optional[int] = None
        grad_accum_steps: Optional[int] = None
        precision: Optional[str] = None
        depth_mode: Optional[str] = None
        steer_mode: Optional[str] = None
        target_depth_dist: Optional[List[float]] = None
        top_k_experts: Optional[int] = None
        start: bool = False

    @router.post("/v1/training/launch_junkie")
    async def launch_junkie_training_endpoint(req: Optional[LaunchJunkieRequest] = None) -> Any:
        """Configure and optionally launch Lucid Machines' Junkie flagship preset from models/configs/."""
        from lucid_machines.api.telemetry_helpers import resolve_confined_config_path

        req_obj = req or LaunchJunkieRequest()
        allowed_presets = {"junkie", "junkie-mini", "junkie-1b", "junkie-3b", "junkie-7b"}
        preset_id = str(req_obj.preset or "junkie").strip().lower()
        if preset_id.endswith(".json"):
            preset_id = preset_id[:-5]
        if preset_id not in allowed_presets:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid Junkie preset '{req_obj.preset}'. Expected one of: {', '.join(sorted(allowed_presets))}.",
            )

        roots = _get_allowed_roots(("models/configs",), "ALLOWED_CONFIG_ROOTS")
        junkie_path = resolve_confined_config_path(f"{preset_id}.json", roots, _has_traversal_syntax, _is_path_confined)
        if junkie_path is None or not junkie_path.is_file():
            raise HTTPException(status_code=404, detail=f"models/configs/{preset_id}.json not found.")
        junkie_cfg = json.loads(junkie_path.read_text(encoding="utf-8-sig"))

        if req_obj.dataset_path:
            raw_dp = str(req_obj.dataset_path).strip()
            if _has_traversal_syntax(raw_dp) or (
                not _SAFE_HF_REPO_RE.fullmatch(raw_dp)
                and not _is_path_confined(Path(raw_dp), _get_allowed_roots(("data", "datasets"), "ALLOWED_DATA_ROOTS"))
            ):
                raise HTTPException(
                    status_code=403,
                    detail="Security restriction: dataset_path must reside inside data/ or datasets/.",
                )
            pytorch_state.load_training_data(raw_dp)

        if req_obj.steer_mode is not None:
            raw_sm = str(req_obj.steer_mode).strip().lower()
            allowed_modes = {"centroid", "upgraded", "legacy", "nosteer", "random_same_mem"}
            if raw_sm not in allowed_modes:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid steer_mode '{req_obj.steer_mode}'. Expected one of: {', '.join(sorted(allowed_modes))}.",
                )
            pytorch_state.steer_mode = "upgraded" if raw_sm == "centroid" else raw_sm
            if raw_sm == "nosteer":
                pytorch_state.steer_scale = 0.0

        arch = pytorch_state.reconfigure_architecture(
            preset_id=preset_id,
            instantiate_model=bool(req_obj.start),
            num_layers=junkie_cfg.get("num_layers"),
            hidden_dim=junkie_cfg.get("hidden_dim"),
            num_heads=junkie_cfg.get("num_heads"),
            head_dim=junkie_cfg.get("head_dim"),
            num_experts=junkie_cfg.get("num_experts"),
            top_k_experts=req_obj.top_k_experts
            if req_obj.top_k_experts is not None
            else junkie_cfg.get("top_k_experts"),
            shared_expert=junkie_cfg.get("shared_expert"),
            shared_expert_scale=junkie_cfg.get("shared_expert_scale"),
            expert_hidden_multiplier=junkie_cfg.get("expert_hidden_multiplier"),
            rope_max_seq_len=junkie_cfg.get("rope_max_seq_len"),
            target_depth_dist=req_obj.target_depth_dist or junkie_cfg.get("target_depth_dist"),
            batch_size=req_obj.batch_size,
            seq_len=req_obj.seq_len,
            depth_mode=req_obj.depth_mode,
            precision=req_obj.precision,
        )
        if req_obj.grad_accum_steps is not None and req_obj.grad_accum_steps > 0:
            pytorch_state.grad_accum_steps = int(req_obj.grad_accum_steps)
        pytorch_state.explicit_architecture_active = True
        pytorch_state.active_project = f"{junkie_cfg.get('name', preset_id)} · Triune Flagship"

        started = False
        if req_obj.start:
            if not HAS_TORCH or TriuneTransformer is None:
                raise HTTPException(
                    status_code=503, detail="PyTorch training is unavailable in this backend environment."
                )
            if not pytorch_state.is_training:
                pytorch_state.is_training = True
                pytorch_state.stop_event.clear()
                pytorch_state.run_id += 1
                pytorch_state.training_task = asyncio.create_task(pytorch_state.run_training_loop(pytorch_state.run_id))
            started = True

        return {
            "status": "started" if started else "configured",
            "model_id": preset_id,
            "preset": preset_id,
            "model_name": junkie_cfg.get("name", "Junkie"),
            "architecture": arch,
            "steer_mode": getattr(pytorch_state, "steer_mode", "upgraded"),
            "is_training": bool(pytorch_state.is_training),
            "run_id": pytorch_state.run_id,
            "message": (
                f"{junkie_cfg.get('name', preset_id)} flagship training started on Triune architecture."
                if started
                else f"{junkie_cfg.get('name', preset_id)} flagship architecture configured from models/configs/{preset_id}.json (ready to train)."
            ),
        }

    @router.websocket("/ws/telemetry")
    async def websocket_telemetry(websocket: WebSocket) -> None:
        """Real-time training telemetry stream."""
        from lucid_machines.api.server import _get_env, _is_allowed_host, _is_allowed_origin, _is_trusted_loopback_peer

        host_hdr = websocket.headers.get("host", "")
        origin_hdr = websocket.headers.get("origin", "")
        if (host_hdr and not _is_allowed_host(host_hdr)) or (
            origin_hdr and not _is_allowed_origin(origin_hdr, host_hdr)
        ):
            await websocket.close(code=1008, reason="Origin or Host not allowed")
            return

        peer = websocket.client.host if websocket.client else None
        is_loopback = _is_trusted_loopback_peer(peer, websocket.headers)
        if not is_loopback:
            api_token = _get_env("API_TOKEN", "")
            if len(api_token) < 32:
                await websocket.close(code=1013, reason="Remote API token is not configured")
                return
            auth_hdr = websocket.headers.get("authorization", "")
            scheme, _, hdr_cred = auth_hdr.partition(" ")
            if scheme.lower() == "bearer" and hmac.compare_digest(hdr_cred, api_token):
                await telemetry_manager.connect(websocket)
            else:
                await websocket.accept()
                try:
                    supplied = await asyncio.wait_for(websocket.receive_text(), timeout=5.0)
                except (asyncio.TimeoutError, WebSocketDisconnect):
                    await websocket.close(code=1008, reason="Authentication timed out")
                    return
                if not hmac.compare_digest(supplied, api_token):
                    await websocket.close(code=1008, reason="Invalid bearer token")
                    return
                await telemetry_manager.connect(websocket, accept=False)
        else:
            await telemetry_manager.connect(websocket)

        try:
            latest_h = pytorch_state.history[-1] if pytorch_state.history else {}
            cur_loss = latest_h.get("loss", getattr(pytorch_state, "last_loss", None))
            cur_exit = pytorch_state._get_current_exit_usage()
            cur_thru = pytorch_state._get_current_throughput()
            snapshot_msg = {
                "type": "telemetry_snapshot",
                "data": {
                    "step": pytorch_state.step,
                    "loss": cur_loss,
                    "throughput": cur_thru,
                    "exit_usage": cur_exit,
                    "target_exit_distribution": pytorch_state._get_target_exit_distribution(),
                    "tokens_trained": pytorch_state.total_tokens_trained,
                    "active_checkpoint": pytorch_state.active_checkpoint,
                    "active_model": pytorch_state.active_model_id,
                    "is_training": pytorch_state.is_training,
                    "history": pytorch_state.history[-100:] if pytorch_state.history else [],
                    "batch_preview": pytorch_state.current_batch_preview,
                },
            }
            await websocket.send_text(json.dumps(snapshot_msg))
        except Exception:
            pass

        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            telemetry_manager.disconnect(websocket)

    @router.get("/v1/system/update/check")
    async def check_system_update() -> Dict[str, Any]:
        """Check GitHub Releases for a newer stable Polysom Studio / KCX release."""
        from lucid_machines.updates import check_update

        try:
            info = await asyncio.to_thread(check_update)
            return {"status": "ok", **info}
        except Exception as exc:
            return {"status": "error", "available": False, "message": str(exc)}

    @router.post("/v1/system/update/apply")
    async def apply_system_update(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Download, SHA-256 verify, and install the latest stable release (wheel or clean git checkout)."""
        from lucid_machines.updates import check_update, install_update

        if pytorch_state.is_training or pytorch_state.active_generation_cancel is not None:
            raise HTTPException(
                status_code=409, detail="Pause training or stop active generation before installing updates."
            )

        force_refresh = bool((payload or {}).get("force", False))

        def _do_update() -> Dict[str, Any]:
            info = check_update()
            if not info.get("available") and not force_refresh:
                return {
                    "status": "up_to_date",
                    "current": info.get("current"),
                    "latest": info.get("latest"),
                    "install_mode": info.get("install_mode"),
                    "restart_required": False,
                    "message": f"Already running latest stable version ({info.get('current')}).",
                }
            outcome = install_update(info, force=force_refresh)
            method = outcome.get("method", info.get("install_mode", "wheel"))
            native_note = " + native kernels rebuilt" if outcome.get("native_rebuilt") else ""
            return {
                "status": "updated",
                "current": info.get("current"),
                "latest": info.get("latest"),
                "install_mode": method,
                "native_rebuilt": bool(outcome.get("native_rebuilt", False)),
                "restart_required": True,
                "message": f"Updated to {info.get('latest')} via {method}{native_note}. Restart Polysom Studio to apply.",
            }

        try:
            return await asyncio.to_thread(_do_update)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Update failed: {exc}") from exc
else:
    router = None

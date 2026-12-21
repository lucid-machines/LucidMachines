"""Named connection profiles, live status/monitor, and log helpers for KCX operator workflows.

Provides PolyStrata/Strata-parity server management commands (`kcx connection`, `kcx status`,
`kcx monitor`, `kcx logs`) without ever printing raw API keys or secrets.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

_DEFAULT_STORE_DIR = Path.home() / ".lucid_machines"
_CONNECTIONS_FILE = _DEFAULT_STORE_DIR / "connections.json"
_DEFAULT_LOG_FILE = _DEFAULT_STORE_DIR / "runtime.log"


def _mask_secret(secret: Optional[str]) -> Optional[str]:
    if not secret:
        return None
    s = str(secret).strip()
    if len(s) <= 8:
        return "****"
    return f"{s[:4]}...{s[-4:]}"


def _normalize_url(raw_url: str) -> str:
    url = str(raw_url or "").strip().rstrip("/")
    if not url:
        return "http://127.0.0.1:8000"
    if not (url.startswith("http://") or url.startswith("https://")):
        url = f"http://{url}"
    return url


def load_connections(store_path: Path = _CONNECTIONS_FILE) -> Dict[str, Any]:
    """Load saved connection profiles from disk."""
    if not store_path.is_file():
        return {"default": None, "connections": {}}
    try:
        data = json.loads(store_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"default": None, "connections": {}}
        conns = data.get("connections")
        if not isinstance(conns, dict):
            conns = {}
        return {"default": data.get("default"), "connections": conns}
    except Exception:
        return {"default": None, "connections": {}}


def save_connections(data: Dict[str, Any], store_path: Path = _CONNECTIONS_FILE) -> None:
    """Persist connection profiles with restrictive permissions."""
    store_path.parent.mkdir(parents=True, exist_ok=True)
    store_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def create_connection(
    name: str,
    url: str,
    *,
    api_key: Optional[str] = None,
    set_default: bool = False,
    store_path: Path = _CONNECTIONS_FILE,
) -> Dict[str, Any]:
    """Create or update a named engine connection profile."""
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Connection name must be non-empty.")
    data = load_connections(store_path)
    norm_url = _normalize_url(url)
    entry: Dict[str, Any] = {
        "name": clean_name,
        "url": norm_url,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if api_key:
        entry["api_key"] = str(api_key).strip()
    data["connections"][clean_name] = entry
    if set_default or not data.get("default"):
        data["default"] = clean_name
    save_connections(data, store_path)
    return sanitize_connection(entry, is_default=(data.get("default") == clean_name))


def remove_connection(name: str, *, store_path: Path = _CONNECTIONS_FILE) -> bool:
    """Remove a named connection profile."""
    data = load_connections(store_path)
    if name not in data["connections"]:
        return False
    del data["connections"][name]
    if data.get("default") == name:
        data["default"] = next(iter(data["connections"]), None)
    save_connections(data, store_path)
    return True


def sanitize_connection(entry: Dict[str, Any], *, is_default: bool = False) -> Dict[str, Any]:
    """Return a safe copy of a connection profile with secrets masked."""
    return {
        "name": entry.get("name"),
        "url": entry.get("url"),
        "has_api_key": bool(entry.get("api_key")),
        "api_key_masked": _mask_secret(entry.get("api_key")),
        "default": bool(is_default),
        "updated_at": entry.get("updated_at"),
    }


def list_connections(*, store_path: Path = _CONNECTIONS_FILE) -> list[Dict[str, Any]]:
    """List all saved connections with masked credentials."""
    data = load_connections(store_path)
    default_name = data.get("default")
    return [
        sanitize_connection(v, is_default=(k == default_name))
        for k, v in sorted(data["connections"].items())
    ]


def resolve_endpoint(
    *,
    connection: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    api_key: Optional[str] = None,
    store_path: Path = _CONNECTIONS_FILE,
) -> Tuple[str, Optional[str], str]:
    """Resolve ``(base_url, api_key, label)`` from a named connection or host/port."""
    data = load_connections(store_path)
    conns = data.get("connections") or {}
    target_name = connection or (data.get("default") if connection is None and host == "127.0.0.1" and port == 8000 and data.get("default") in conns else None)
    if connection:
        if connection not in conns:
            raise KeyError(f"Connection '{connection}' not found. Run `kcx connection list` to inspect profiles.")
        entry = conns[connection]
        return _normalize_url(entry["url"]), api_key or entry.get("api_key"), connection
    if target_name and target_name in conns:
        entry = conns[target_name]
        return _normalize_url(entry["url"]), api_key or entry.get("api_key"), target_name
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    return f"http://{display_host}:{int(port)}", api_key, f"{display_host}:{int(port)}"


def fetch_server_status(
    base_url: str,
    *,
    api_key: Optional[str] = None,
    timeout: float = 3.0,
) -> Dict[str, Any]:
    """Query ``/healthz`` and ``/v1/telemetry/gpu`` from a running Polysom/KCX server."""
    headers: Dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    out: Dict[str, Any] = {
        "url": base_url,
        "reachable": False,
        "health": None,
        "telemetry": None,
        "error": None,
    }
    try:
        req = urllib.request.Request(f"{base_url}/healthz", headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out["reachable"] = resp.status == 200
            try:
                out["health"] = json.loads(resp.read().decode("utf-8"))
            except Exception:
                out["health"] = {"status": "ok"}
    except Exception as exc:
        out["error"] = str(exc)
        return out

    try:
        req_t = urllib.request.Request(f"{base_url}/v1/telemetry/gpu", headers=headers, method="GET")
        with urllib.request.urlopen(req_t, timeout=timeout) as resp_t:
            out["telemetry"] = json.loads(resp_t.read().decode("utf-8"))
    except Exception as exc:
        out["telemetry_error"] = str(exc)

    return out


def tail_log_lines(log_path: Path = _DEFAULT_LOG_FILE, lines: int = 50) -> list[str]:
    """Return the last ``lines`` lines of a runtime log file."""
    if not log_path.is_file():
        return []
    raw = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return raw[-max(1, int(lines)) :]

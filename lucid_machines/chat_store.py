"""Shared Polysom and KCX conversation format. Never repair by overwriting."""
import json
from datetime import datetime
from pathlib import Path


def read_sessions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = raw.get("sessions") if isinstance(raw, dict) else raw
    if isinstance(rows, dict):
        rows = [dict(row, id=key) if isinstance(row, dict) else row for key, row in rows.items()]
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("id"), str)
        or not isinstance(row.get("messages", []), list)
        or any(not isinstance(msg, dict) for msg in row.get("messages", []))
        for row in rows
    ):
        raise ValueError(f"Invalid conversation file: {path}. Original file left untouched.")
    return rows


def recent_sessions(rows: list[dict], query: str = "") -> list[dict]:
    """Match Polysom's history search and newest-first order across legacy timestamps."""
    def updated(row: dict) -> float:
        value = row.get("updated_at")
        if isinstance(value, (float, int)):
            return value
        try:
            return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
        except (ValueError, OSError, OverflowError):
            return 0

    q = query.strip().lower()
    if q:
        rows = [s for s in rows if q in s["id"].lower() or q in str(s.get("title", "")).lower()
                or any(q in str(m.get("text") or m.get("content") or "").lower() for m in s.get("messages", []))]
    return sorted(rows, key=updated, reverse=True)


def write_sessions(path: Path, rows: list[dict]) -> None:
    from lucid_machines.agents._storage import atomic_write_json

    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, rows)


def turns(row: dict) -> list[dict[str, str]]:
    history = []
    for msg in row.get("messages", []):
        text = str(msg.get("text") or msg.get("content") or "")
        if not text.strip() or msg.get("sender") in ("System", "Triune Studio", "Polysom Studio"):
            continue
        assistant = msg.get("isAssistant") or msg.get("role") == "assistant"
        history.append({"role": "assistant" if assistant else "user", "content": text})
    return history

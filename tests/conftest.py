"""Global pytest fixtures for preserving workspace artifacts across test runs."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

# Transformers chooses this path at import, before fixtures can run. Keep
# dynamically imported model exports out of the user's persistent cache.
_modules = tempfile.TemporaryDirectory(prefix="lucid-hf-modules-")
os.environ["HF_MODULES_CACHE"] = _modules.name
os.environ["HF_DATASETS_CACHE"] = str(Path(_modules.name) / "datasets")

# Keep test runs hermetic on developer machines: importing the API module must
# not auto-run the user's saved startup checkpoint restore or touch GPU weights.
# Individual tests that exercise production restore paths override these vars.
os.environ.setdefault("LUCID_MACHINES_TESTING", "1")
os.environ.setdefault("TRIUNE_TESTING", "1")


@pytest.fixture(scope="session", autouse=True)
def preserve_session_state():
    """Snapshot and restore checkpoints/session_state.json around the full pytest session."""
    session_file = Path(__file__).resolve().parents[1] / "checkpoints" / "session_state.json"
    backup = session_file.read_bytes() if session_file.is_file() else None
    yield
    if backup is not None:
        session_file.write_bytes(backup)

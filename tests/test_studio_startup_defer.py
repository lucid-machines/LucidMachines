"""Startup deferral: the UI shell must be reachable while weights restore."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

import lucid_machines.api.server as server


def test_restore_marks_event_even_when_checkpoint_load_fails():
    from lucid_machines.api.routes import RealPyTorchEngineState

    event = threading.Event()
    event.clear()

    def _boom(*_args, **_kwargs):
        raise RuntimeError("corrupt checkpoint")

    stub = SimpleNamespace(
        startup_restore_event=event,
        total_tokens_trained=0,
        logs=[],
        load_model_checkpoint=_boom,
    )

    RealPyTorchEngineState._restore_startup_checkpoint(stub, Path("missing.pt"))

    assert event.is_set()
    assert any("bypassed" in line for line in stub.logs)


def test_api_waits_for_deferred_restore_while_static_stays_fast(monkeypatch):
    event = threading.Event()
    event.clear()
    monkeypatch.setattr(server, "pytorch_state", SimpleNamespace(startup_restore_event=event))

    app = server.create_app()
    client = TestClient(app)

    # The shell and health probe must not block on the restore.
    t0 = time.perf_counter()
    assert client.get("/healthz").status_code == 200
    static_response = client.get("/static/style.css")
    assert static_response.status_code == 200
    assert time.perf_counter() - t0 < 2.0

    threading.Timer(0.3, event.set).start()
    t1 = time.perf_counter()
    response = client.get("/v1/does-not-exist")
    elapsed = time.perf_counter() - t1

    assert response.status_code == 200
    assert elapsed >= 0.25
    assert event.is_set()

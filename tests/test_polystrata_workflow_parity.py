"""Tests for PolyStrata/Strata workflow parity in KCX CLI, connection profiles, and telemetry."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

from lucid_machines import cli
from lucid_machines.api.telemetry_helpers import collect_gpu_telemetry
from lucid_machines.connections import (
    create_connection,
    fetch_server_status,
    list_connections,
    remove_connection,
    resolve_endpoint,
    tail_log_lines,
)


def test_connection_profile_lifecycle_and_secret_masking(tmp_path: Path) -> None:
    store = tmp_path / "connections.json"
    saved = create_connection(
        "workstation",
        "127.0.0.1:8080",
        api_key="sk-super-secret-token-9999",
        set_default=True,
        store_path=store,
    )
    assert saved["name"] == "workstation"
    assert saved["url"] == "http://127.0.0.1:8080"
    assert saved["has_api_key"] is True
    assert "super-secret" not in str(saved["api_key_masked"])
    assert saved["default"] is True

    items = list_connections(store_path=store)
    assert len(items) == 1
    assert items[0]["name"] == "workstation"
    assert "super-secret" not in json.dumps(items)

    url, tok, label = resolve_endpoint(connection="workstation", store_path=store)
    assert url == "http://127.0.0.1:8080"
    assert tok == "sk-super-secret-token-9999"
    assert label == "workstation"

    assert remove_connection("workstation", store_path=store) is True
    assert list_connections(store_path=store) == []


def test_fetch_server_status_and_tail_logs(tmp_path: Path) -> None:
    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/healthz":
                body = json.dumps({"status": "ok"}).encode("utf-8")
            elif self.path == "/v1/telemetry/gpu":
                body = json.dumps(
                    {
                        "status": "ok",
                        "runtime": "ggml",
                        "active_model": "qwen3:4b",
                        "vram": {"allocated_gb": 3.4, "total_gb": 8.0},
                        "ram": {"used_gb": 12.1, "total_gb": 32.0, "percent": 37.8},
                        "prefix_cache": {"hits": 3, "tokens_reused": 412, "last_reused": 128},
                    }
                ).encode("utf-8")
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        snap = fetch_server_status(f"http://127.0.0.1:{port}", timeout=2.0)
        assert snap["reachable"] is True
        assert snap["telemetry"]["runtime"] == "ggml"
        assert snap["telemetry"]["prefix_cache"]["hits"] == 3
    finally:
        server.shutdown()
        server.server_close()

    log_file = tmp_path / "runtime.log"
    log_file.write_text("\n".join(f"line-{i}" for i in range(20)) + "\n", encoding="utf-8")
    tail = tail_log_lines(log_file, lines=5)
    assert tail == ["line-15", "line-16", "line-17", "line-18", "line-19"]


def test_collect_gpu_telemetry_exposes_ram_runtime_prefix_cache_and_pager() -> None:
    class _FakeVRAM:
        @staticmethod
        def get_vram_stats():
            return {"allocated_gb": 2.5, "reserved_gb": 3.0, "total_gb": 8.0}

    class _FakeModel:
        _lm_hf_cg_runner = SimpleNamespace(prefix_cache_hits=4, prefix_tokens_reused=512, last_prefix_reused=128)

        @staticmethod
        def pager_telemetry():
            return {"gpu_hits": 12, "ram_hits": 4, "misses": 1, "prefetches_queued": 2}

    fake_state = SimpleNamespace(
        device_name="RTX 5070",
        active_runtime="nvfp4",
        active_model_id="qwen3:4b",
        weights_loaded=True,
        active_checkpoint="qwen3:4b",
        is_training=False,
        step=0,
        last_inference_telemetry={"tokens_per_second": 42.5, "ttft_ms": 18.2},
        model=_FakeModel(),
        _get_current_throughput=lambda: 0.0,
    )
    tel = collect_gpu_telemetry(fake_state, _FakeVRAM)
    assert tel["runtime"] == "nvfp4"
    assert "ram" in tel and "total_gb" in tel["ram"]
    assert tel["prefix_cache"] == {"hits": 4, "tokens_reused": 512, "last_reused": 128}
    assert tel["expert_pager"]["gpu_hits"] == 12


def test_cli_parses_polystrata_parity_commands() -> None:
    parser = cli.build_cli_parser(prog="kcx")
    a1 = parser.parse_args(["launch", "ollama:qwen3:4b", "--auto-tier", "--ggml"])
    assert a1.command == "launch"
    assert a1.auto_tier is True
    assert a1.ggml is True

    a2 = parser.parse_args(["connection", "create", "local", "--url", "http://127.0.0.1:8000", "--default"])
    assert a2.command == "connection"
    assert a2.conn_action == "create"
    assert a2.default is True

    a3 = parser.parse_args(["status", "--connection", "local", "--json"])
    assert a3.command == "status"
    assert a3.connection == "local"
    assert a3.json is True

    a4 = parser.parse_args(["monitor", "--once", "--interval", "0.5", "--json"])
    assert a4.command == "monitor"
    assert a4.once is True

    a5 = parser.parse_args(["logs", "--lines", "25", "--json"])
    assert a5.command == "logs"
    assert a5.lines == 25

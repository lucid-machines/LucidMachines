"""Unit tests for the `kcx engine` CLI bridge to Polysom Studio."""

from __future__ import annotations

import contextlib
import http.server
import io
import json
import socket
import tempfile
import threading
import unittest
from pathlib import Path

from lucid_machines.cli import build_cli_parser
from lucid_machines.cli_ui import COMMAND_GROUPS
from lucid_machines.engine_client import run


def _make_stub_handler(state: dict[str, object]):
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: object) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/healthz":
                self._send_json(200, {"service": state.get("service", "polysom-studio")})
                return
            if self.path == "/openapi.json":
                self._send_json(
                    200,
                    {
                        "paths": {
                            "/v1/chat/completions": {"post": {"summary": "Chat", "requestBody": {"$ref": "#/components/schemas/ChatReq"}}},
                            "/api/training/status": {"get": {"summary": "Training status"}, "post": {"summary": "Update training"}},
                            "/docs": {"get": {"summary": "Docs"}},
                        },
                        "components": {
                            "schemas": {
                                "ChatReq": {"type": "object", "properties": {"messages": {"type": "array"}}}
                            }
                        },
                    },
                )
                return
            if self.path == "/api/training/status":
                self._send_json(200, {"status": "idle", "step": 42})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else None
            state["last_post"] = (self.path, body)
            if self.path == "/v1/chat/completions":
                if isinstance(body, dict) and body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    chunks = [
                        {"choices": [{"delta": {"content": "Hello "}}]},
                        {"choices": [{"delta": {"content": "Lucid"}}], "telemetry": {"route": "AUTO", "tokens_per_sec": 88.5, "tokens_count": 2, "ttft_ms": 12.0, "latency_ms": 22.0, "vram_gb": 1.5, "device": "cpu"}},
                    ]
                    for ev in chunks:
                        self.wfile.write(b"data: " + json.dumps(ev).encode("utf-8") + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                self._send_json(200, {"choices": [{"message": {"content": "JSON reply"}}], "echo": body})
                return
            if self.path == "/api/training/status":
                self._send_json(200, {"accepted": True, "payload": body})
                return
            self._send_json(404, {"error": "not found"})

    return _Handler


@contextlib.contextmanager
def _running_stub(state: dict[str, object] | None = None):
    st = state if state is not None else {}
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_stub_handler(st))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], st
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


class TestEngineClient(unittest.TestCase):
    def test_parser_and_command_group_registration(self) -> None:
        self.assertIn("engine", COMMAND_GROUPS["Studio and workspace"])
        parser = build_cli_parser("kcx")
        args = parser.parse_args(["engine", "chat", "hi", "--port", "8123", "--max-tokens", "64", "--json"])
        self.assertEqual(args.command, "engine")
        self.assertEqual(args.operation, "chat")
        self.assertEqual(args.target, "hi")
        self.assertEqual(args.port, 8123)
        self.assertEqual(args.max_tokens, 64)
        self.assertTrue(args.json)

    def test_list_describe_chat_stream_json_and_file_body(self) -> None:
        parser = build_cli_parser("kcx")
        with _running_stub() as (port, state):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run(parser.parse_args(["engine", "list", "training", "--port", str(port), "--json"]))
            rows = json.loads(buf.getvalue())
            self.assertEqual(rows, ["GET    /api/training/status", "POST   /api/training/status"])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run(parser.parse_args(["engine", "describe", "/v1/chat/completions", "--port", str(port)]))
            desc = json.loads(buf.getvalue())
            self.assertIn("#/components/schemas/ChatReq", desc["schemas"])

            # Streaming chat path + telemetry bar
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run(parser.parse_args(["engine", "chat", "ping", "--port", str(port)]))
            self.assertIn("Hello Lucid", buf.getvalue())
            self.assertEqual(state["last_post"], ("/v1/chat/completions", {"messages": [{"role": "user", "content": "ping"}], "stream": True, "max_tokens": 128}))

            # Non-streaming JSON chat path
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run(parser.parse_args(["engine", "chat", "ping", "--port", str(port), "--json"]))
            chat_json = json.loads(buf.getvalue())
            self.assertEqual(chat_json["choices"][0]["message"]["content"], "JSON reply")

            # POST with @file.json body on /api/ route
            with tempfile.TemporaryDirectory() as tmp:
                body_path = Path(tmp) / "req.json"
                body_path.write_text(json.dumps({"lr": 1e-4}), encoding="utf-8-sig")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    run(parser.parse_args(["engine", "post", "/api/training/status", "--port", str(port), "--body", f"@{body_path}"]))
                posted = json.loads(buf.getvalue())
                self.assertEqual(posted, {"accepted": True, "payload": {"lr": 1e-4}})

    def test_validation_and_error_guards(self) -> None:
        parser = build_cli_parser("kcx")
        with self.assertRaises(ValueError):
            run(parser.parse_args(["engine", "list", "--port", "0"]))
        with self.assertRaises(ValueError):
            run(parser.parse_args(["engine", "list", "--port", "70000"]))

        with _running_stub() as (port, state):
            with self.assertRaises(ValueError):
                run(parser.parse_args(["engine", "chat", "hi", "--port", str(port), "--body", "{}"]))
            with self.assertRaises(ValueError):
                run(parser.parse_args(["engine", "get", "/api/../secret", "--port", str(port)]))
            with self.assertRaises(ValueError):
                run(parser.parse_args(["engine", "get", "/api/training/status#frag", "--port", str(port)]))

            state["service"] = "other-server"
            with self.assertRaisesRegex(RuntimeError, "Polysom Studio"):
                run(parser.parse_args(["engine", "list", "--port", str(port)]))

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            closed_port = sock.getsockname()[1]
        with self.assertRaisesRegex(RuntimeError, "kcx serve"):
            run(parser.parse_args(["engine", "list", "--port", str(closed_port)]))


if __name__ == "__main__":
    unittest.main()

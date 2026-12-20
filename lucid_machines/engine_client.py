"""CLI bridge to the same local HTTP operations that Polysom Studio uses."""
from __future__ import annotations

import http.client
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit


def _request(port, method, path, body=None, *, stream=False, api_key=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3 if path == "/healthz" else 180)
    try:
        payload = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"}
        token = api_key if api_key is not None else (os.environ.get("LUCID_MACHINES_API_TOKEN") or "")
        if token.strip():
            headers["Authorization"] = f"Bearer {token.strip()}"
        conn.request(method, path, body=payload, headers=headers)
        response = conn.getresponse()
        if not 200 <= response.status < 300:
            raise RuntimeError(f"{method} {path.split('?')[0]}: HTTP {response.status} {response.reason}")
        kind = response.getheader("Content-Type", "")
        if "text/event-stream" in kind:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    if stream:
                        print()
                    return
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                if stream:
                    for item in event.get("choices", []):
                        print(item.get("delta", {}).get("content") or "", end="", flush=True)
                    if event.get("telemetry"):
                        print()
                        _metrics(event["telemetry"])
                else:
                    print(json.dumps(event), flush=True)
            raise RuntimeError("Studio stream ended before completion.")
        raw = response.read()
        if not raw:
            return None
        if "application/json" in kind:
            return json.loads(raw)
        if kind.startswith("text/") and "html" not in kind:
            return raw.decode()
        raise RuntimeError("Expected JSON or text from Polysom.")
    except ConnectionRefusedError as exc:
        raise RuntimeError(f"No Polysom engine on port {port}. Start kcx serve or specify --port.") from exc
    except http.client.HTTPException as exc:
        raise RuntimeError(f"Polysom connection failed: {exc}") from exc
    finally:
        conn.close()


def _metrics(info):
    from lucid_machines.cli_ui import render_telemetry_bar

    render_telemetry_bar(info.get("route", "AUTO"), tok_sec=info.get("tokens_per_sec"),
                         tokens=info.get("tokens_count"), ttft_ms=info.get("ttft_ms"),
                         latency_ms=info.get("latency_ms"), vram_gb=info.get("vram_gb"),
                         extra=info.get("device"))


def _body(source):
    if source is None:
        return None
    if source == "-":
        source = sys.stdin.read()
    elif source.startswith("@"):
        source = Path(source[1:]).read_text(encoding="utf-8-sig")
    return json.loads(source)


class Hub:
    """Control the running Studio engine without duplicating credentials or model state."""

    def __init__(self, port=8000, api_key=None):
        self.port = port
        self.api_key = api_key

    def call(self, action, target="", **options):
        from urllib.parse import urlencode

        if _request(self.port, "GET", "/healthz", api_key=self.api_key).get("service") != "polysom-studio":
            raise RuntimeError("Expected Polysom Studio.")
        if action == "status":
            return _request(self.port, "GET", "/v1/datasets/stream/status", api_key=self.api_key)
        if not target:
            raise ValueError("Supply a search query, repository ID or local file.")
        if action == "search":
            query = urlencode({"source": "huggingface", "q": target})
            return _request(self.port, "GET", "/v1/modules/search?" + query, api_key=self.api_key)["huggingface"]
        path, body = {
            "cache": ("datasets/cache", {"dataset_name": target}),
            "activate": ("datasets/select", {"dataset_path": target}),
            "stream": ("datasets/stream/connect", {"dataset_name": target}),
            "disk-stream": ("models/load", {"model": target, "disk_stream": True}),
        }[action]
        result = _request(self.port, "POST", "/v1/" + path, {**body, **options}, api_key=self.api_key)
        if result.get("status") == "error":
            raise RuntimeError(result.get("message", "Hub operation failed"))
        return result


def run(args):
    op = args.operation.lower()
    target = args.target or ""
    api_key = getattr(args, "api_key", None)
    if not 1 <= args.port <= 65535:
        raise ValueError("Invalid port")
    if op not in ("list", "describe", "chat", "get", "post", "put", "patch", "delete"):
        raise ValueError("Run kcx engine --help for supported operations.")
    if op != "list" and not target:
        raise ValueError(f"Provide a prompt or route for {op}.")
    if _request(args.port, "GET", "/healthz", api_key=api_key).get("service") != "polysom-studio":
        raise RuntimeError("The selected port does not identify as Polysom Studio.")
    path = "/" + target.lstrip("/")
    if not path.startswith(("/v1/", "/api/")):
        path = "/v1" + path
    if op in ("list", "describe"):
        schema = _request(args.port, "GET", "/openapi.json", api_key=api_key)
        paths = schema["paths"]
        if op == "list":
            rows = [f"{verb.upper():6} {route}" for route in sorted(paths)
                    if route.startswith(("/v1/", "/api/")) and target.lower() in route.lower()
                    for verb in paths[route] if verb in ("get", "post", "put", "patch", "delete")]
            print(json.dumps(rows) if args.json else "\n".join(rows) or "No matching operations.")
            return
        if path not in paths:
            raise ValueError("Unknown route. Use kcx engine list to find its exact path.")
        result = paths[path]
        refs = {}

        def collect(value):
            if isinstance(value, dict):
                ref = value.get("$ref", "")
                if ref.startswith("#/components/schemas/") and ref not in refs:
                    refs[ref] = schema["components"]["schemas"][ref.split("/")[-1]]
                    collect(refs[ref])
                for child in value.values():
                    collect(child)
            elif isinstance(value, list):
                for child in value:
                    collect(child)

        collect(result)
        result = {"operations": result, "schemas": refs}
    elif op == "chat":
        if args.body:
            raise ValueError("For a custom chat body use post chat/completions --body @file.json.")
        body = {"messages": [{"role": "user", "content": target}],
                "stream": not args.json, "max_tokens": args.max_tokens}
        result = _request(args.port, "POST", "/v1/chat/completions", body, stream=not args.json, api_key=api_key)
        if not args.json and isinstance(result, dict) and result.get("choices"):
            print(result["choices"][0]["message"]["content"])
            if result.get("telemetry"):
                _metrics(result["telemetry"])
            return
    else:
        if ".." in urlsplit(path).path.split("/") or "#" in path:
            raise ValueError("Use an absolute Studio API route without fragments or parent segments.")
        result = _request(args.port, op.upper(), path, _body(args.body), api_key=api_key)
    if result is not None:
        print(result if isinstance(result, str) and not args.json else json.dumps(result, indent=2))

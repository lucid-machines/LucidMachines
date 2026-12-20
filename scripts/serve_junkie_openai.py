#!/usr/bin/env python3
"""OpenAI-compatible HTTPS/HTTP inference server for Junkie v5 Memory-CPU + Conformal CALM+JEV."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import torch
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from heal_and_grpo_junkie_v2_1 import _pack_frozen_experts_nvfp4  # noqa: E402

from lucid_machines.chat import JunkieChatSession  # noqa: E402
from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.data.chat_format import DEFAULT_SYSTEM_PROMPT  # noqa: E402
from lucid_machines.inference import build_junkie_v2_from_checkpoint, safe_torch_load  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.model.engram_memory import HashEngramMemory  # noqa: E402
from lucid_machines.model.memory_cpu import DeltaNetCartridgeBank  # noqa: E402
from lucid_machines.runtime.capabilities import PrecisionCapabilities  # noqa: E402


def _apply_calm_calibration(model: Any, calm_calib: Optional[dict[str, Any]]) -> bool:
    """Apply calibrated Conformal CALM+JEV thresholds onto model.halting_gate if available."""
    if not isinstance(calm_calib, dict):
        return False
    gate = getattr(model, "halting_gate", None)
    if gate is None:
        return False
    applied = False
    for src_key, attr in (
        ("calibrated_calm_threshold", "calm_threshold"),
        ("calibrated_delta_threshold", "delta_threshold"),
        ("calibrated_surprise_threshold", "surprise_threshold"),
        ("calibrated_hybrid_threshold", "hybrid_threshold"),
    ):
        val = calm_calib.get(src_key)
        if val is not None and hasattr(gate, attr):
            setattr(gate, attr, float(val))
            applied = True
    return applied


def _format_tools_prompt(tools: Optional[list[dict[str, Any]]]) -> str:
    """Render OpenAI tool schemas cleanly into system prompt guidance without external template assumptions."""
    if not tools:
        return ""
    lines = ["[Available Tools]"]
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict):
            fn = t if isinstance(t, dict) else {}
        name = str(fn.get("name") or "tool").strip()
        desc = str(fn.get("description") or "").strip()
        params = json.dumps(fn.get("parameters") or {}, ensure_ascii=False)
        lines.append(f"- {name}: {desc} | params={params}")
    return "\n".join(lines)


def _split_openai_messages(
    messages: list[dict[str, Any]],
    *,
    tools: Optional[list[dict[str, Any]]] = None,
    default_system: str = DEFAULT_SYSTEM_PROMPT,
) -> tuple[str, list[dict[str, str]], str]:
    """Extract effective system prompt, multi-turn history, and final user prompt."""
    sys_parts: list[str] = []
    convo: list[dict[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        raw_content = msg.get("content")
        if isinstance(raw_content, list):
            txt = "\n".join(
                str(part.get("text") or "")
                for part in raw_content
                if isinstance(part, dict) and part.get("type") == "text"
            ).strip()
        else:
            txt = str(raw_content or "").strip()
        if not txt:
            continue
        if role == "system":
            sys_parts.append(txt)
        elif role in {"user", "assistant", "tool"}:
            mapped = "user" if role == "tool" else role
            convo.append({"role": mapped, "content": txt})

    base_sys = "\n\n".join(sys_parts) if sys_parts else default_system
    tools_blk = _format_tools_prompt(tools)
    eff_sys = f"{base_sys}\n\n{tools_blk}".strip() if tools_blk else base_sys

    if not convo:
        return eff_sys, [], ""
    if convo[-1]["role"] == "user":
        return eff_sys, convo[:-1], convo[-1]["content"]
    return eff_sys, convo, "Continue."


def _apply_stop_sequences(text: str, stops: Optional[list[str] | str]) -> tuple[str, str]:
    """Truncate text at the earliest caller stop sequence and return (clean_text, finish_reason)."""
    if not stops:
        return text, "stop"
    stop_list = [stops] if isinstance(stops, str) else [str(s) for s in stops if s]
    cut_idx = len(text)
    hit = False
    for s in stop_list:
        pos = text.find(s)
        if 0 <= pos < cut_idx:
            cut_idx = pos
            hit = True
    return text[:cut_idx], ("stop" if hit else "stop")


def _count_tokens(tok: Any, text: str) -> int:
    if not text:
        return 0
    try:
        enc = tok.encode(text)
        return len(enc.ids if hasattr(enc, "ids") else enc)
    except Exception:
        return max(1, len(text.split()))


def create_junkie_openai_app(
    model: Any,
    tokenizer: Any,
    *,
    device: torch.device | str = "cpu",
    model_name: str = "LucidMachines/Junkie-v5-2.1B",
    memory: Optional[Any] = None,
    cartridge_bank: Optional[Any] = None,
    calm_calib: Optional[dict[str, Any]] = None,
    api_key: Optional[str] = None,
    num_loops: int = 4,
    adaptive_calm: bool = True,
    use_tir: bool = True,
    use_nvme_rag: bool = True,
) -> FastAPI:
    """Create a FastAPI app exposing OpenAI-compatible `/v1/models` & `/v1/chat/completions`."""
    dev = torch.device(device)
    calibrated = _apply_calm_calibration(model, calm_calib)
    eff_key = (
        api_key
        if api_key is not None
        else (os.environ.get("LUCID_MACHINES_API_TOKEN") or os.environ.get("LUCID_MACHINES_API_KEY"))
    )
    created_ts = int(time.time())
    infer_lock = asyncio.Lock()

    app = FastAPI(title="Lucid Machines Junkie OpenAI API", version="5.0.0")

    def _check_auth(authorization: Optional[str]) -> None:
        if not eff_key:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing or invalid Bearer token.")
        token = authorization[7:].strip()
        if not hmac.compare_digest(token.encode("utf-8"), str(eff_key).encode("utf-8")):
            raise HTTPException(status_code=401, detail="Invalid API key.")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        sem_idx = getattr(memory, "semantic_index", None) if memory is not None else None
        suf_mem = getattr(memory, "suffix_memory", None) if memory is not None else None
        return {
            "status": "ok",
            "model": model_name,
            "device": str(dev),
            "memory": {
                "loaded": memory is not None,
                "semantic_passages": int(len(sem_idx)) if sem_idx is not None else 0,
                "suffix_entries": int(len(suf_mem)) if suf_mem is not None else 0,
            },
            "cartridges": {
                "loaded": cartridge_bank is not None,
                "count": int(len(getattr(cartridge_bank, "cartridges", []))) if cartridge_bank is not None else 0,
            },
            "calibrated": calibrated,
        }

    @app.get("/v1/models")
    async def list_models(authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
        _check_auth(authorization)
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "created": created_ts,
                    "owned_by": "lucid-machines",
                }
            ],
        }

    def _run_sync_completion(payload: dict[str, Any]) -> dict[str, Any]:
        messages = payload.get("messages") or []
        tools = payload.get("tools")
        sys_prompt, history, user_msg = _split_openai_messages(messages, tools=tools)
        if not user_msg:
            raise HTTPException(status_code=422, detail="At least one non-empty user message is required.")

        temperature = float(payload.get("temperature", 0.7))
        top_p = float(payload.get("top_p", 0.9))
        max_tokens = int(payload.get("max_completion_tokens") or payload.get("max_tokens") or 192)
        max_tokens = max(1, min(max_tokens, 2048))
        rep_pen = float(payload.get("repetition_penalty", 1.15))

        session = JunkieChatSession(
            model,
            tokenizer,
            device=dev,
            system_prompt=sys_prompt,
            memory=memory,
            cartridge_bank=cartridge_bank,
            use_tir=use_tir,
            num_loops=num_loops,
            adaptive_calm=adaptive_calm,
            exit_policy="hybrid" if adaptive_calm else "jev",
            use_nvme_rag=use_nvme_rag,
        )
        session.history = list(history[-2 * session.max_turns :])

        t_start = time.perf_counter()
        res = session.reply(
            user_msg,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=rep_pen,
        )
        dt = max(1e-4, time.perf_counter() - t_start)

        raw_reply = str(res.get("reply") or "")
        clean_reply, finish_reason = _apply_stop_sequences(raw_reply, payload.get("stop"))
        prompt_text = "\n".join(str(m.get("content") or "") for m in messages if isinstance(m, dict))
        prompt_toks = _count_tokens(tokenizer, prompt_text)
        comp_toks = _count_tokens(tokenizer, clean_reply)
        if comp_toks >= max_tokens:
            finish_reason = "length"
        tps = float(comp_toks) / dt
        ttft_ms = (dt * 1000.0) / max(1, comp_toks)

        return {
            "content": clean_reply,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "total_tokens": prompt_toks + comp_toks,
            "ttft_ms": round(ttft_ms, 2),
            "tok_per_sec": round(tps, 2),
            "mean_surprise": round(float(res.get("mean_surprise", 0.0)), 4),
            "tool_calls": len(res.get("tool_calls") or []),
            "req_model": str(payload.get("model") or model_name),
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> Any:
        _check_auth(authorization)
        try:
            payload = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON request body.") from None
        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="Request body must be a JSON object.")

        async with infer_lock:
            result = await asyncio.to_thread(_run_sync_completion, payload)

        comp_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        headers = {
            "X-Lucid-TTFT-Ms": str(result["ttft_ms"]),
            "X-Lucid-Tok-Per-Sec": str(result["tok_per_sec"]),
            "X-Lucid-Mean-Surprise": str(result["mean_surprise"]),
            "X-Lucid-Tool-Calls": str(result["tool_calls"]),
        }

        if bool(payload.get("stream", False)):

            async def _event_stream() -> AsyncIterator[str]:
                role_chunk = {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": result["req_model"],
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(role_chunk, ensure_ascii=False)}\n\n"
                text = result["content"]
                step = 16
                for i in range(0, max(1, len(text)), step):
                    piece = text[i : i + step]
                    if not piece and len(text) > 0:
                        continue
                    chunk = {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": result["req_model"],
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                end_chunk = {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": result["req_model"],
                    "choices": [{"index": 0, "delta": {}, "finish_reason": result["finish_reason"]}],
                    "usage": {
                        "prompt_tokens": result["prompt_tokens"],
                        "completion_tokens": result["completion_tokens"],
                        "total_tokens": result["total_tokens"],
                    },
                }
                yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_event_stream(), media_type="text/event-stream", headers=headers)

        body = {
            "id": comp_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": result["req_model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result["content"]},
                    "finish_reason": result["finish_reason"],
                }
            ],
            "usage": {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["total_tokens"],
            },
        }
        return JSONResponse(content=body, headers=headers)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Junkie v5 Memory-CPU over OpenAI-compatible HTTP/SSE API.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--memory_dir", type=Path, default=None)
    parser.add_argument("--cartridge_bank", type=Path, default=None)
    parser.add_argument("--calm_calib_json", type=Path, default=None)
    parser.add_argument("--model_name", type=str, default="LucidMachines/Junkie-v5-2.1B")
    parser.add_argument("--nvfp4", action="store_true")
    parser.add_argument("--unitary_loops", action="store_true")
    parser.add_argument("--num_loops", type=int, default=4)
    parser.add_argument("--adaptive_calm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_tir", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_nvme_rag", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cuda":
        set_turbo_mode(True)
    caps = PrecisionCapabilities.detect(device)
    load_dtype = torch.bfloat16 if (device.type == "cuda" and caps.bf16_supported) else torch.float32

    ckpt = safe_torch_load(Path(args.checkpoint), mmap=True)
    model = build_junkie_v2_from_checkpoint(
        ckpt,
        device=(torch.device("cpu") if (args.nvfp4 and device.type == "cuda") else device),
        dtype=load_dtype,
        low_cpu_mem=True,
    )
    if args.nvfp4 and device.type == "cuda":
        _pack_frozen_experts_nvfp4(model, device, max_trainable_plastic=0)
    model = model.to(device).eval()
    if args.unitary_loops and hasattr(model, "config"):
        model.config.unitary_loop_evolution = True

    tokenizer = load_tokenizer(args.tokenizer_path)
    memory = (
        HashEngramMemory.load(args.memory_dir)
        if args.memory_dir is not None and (Path(args.memory_dir) / "memory_meta.json").is_file()
        else None
    )
    cart_bank = (
        DeltaNetCartridgeBank.load(args.cartridge_bank)
        if args.cartridge_bank is not None and (Path(args.cartridge_bank) / "bank_meta.json").is_file()
        else None
    )
    calm_calib = (
        json.loads(Path(args.calm_calib_json).read_text(encoding="utf-8"))
        if args.calm_calib_json is not None and Path(args.calm_calib_json).is_file()
        else None
    )

    import uvicorn

    app = create_junkie_openai_app(
        model,
        tokenizer,
        device=device,
        model_name=args.model_name,
        memory=memory,
        cartridge_bank=cart_bank,
        calm_calib=calm_calib,
        num_loops=int(args.num_loops),
        adaptive_calm=bool(args.adaptive_calm),
        use_tir=bool(args.use_tir),
        use_nvme_rag=bool(args.use_nvme_rag),
    )
    print(
        f"[JunkieOpenAI] Serving {args.model_name} on http://{args.host}:{args.port} "
        f"(device={device} SM={caps.compute_capability[0]}.{caps.compute_capability[1]} "
        f"nvfp4={bool(args.nvfp4)} memory={memory is not None})",
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=int(args.port))


if __name__ == "__main__":
    main()

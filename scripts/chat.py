"""Interactive terminal chat entry point backed by Lucid Machines inference, transmutation, and local Ollama."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lucid_machines.cli_ui import (
    ensure_utf8_stdio,
    input_prompt,
    render_telemetry_bar,
    render_banner,
    render_kv_panel,
    render_markdown,
    render_notice,
    render_table,
    render_tool_call_card,
    render_tool_result_card,
    render_workspace_header,
    route_badge_ansi,
    status_spinner,
)
from lucid_machines.inference import (
    generate_response,
    load_checkpoint_model,
    load_model_for_inference,
    resolve_default_checkpoint,
)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser shared by scripts/chat.py and `lucid-machines chat`."""
    parser = argparse.ArgumentParser(
        description="Chat with a Lucid Machines checkpoint, HF/transmuted model, BYOK frontier API, or local Ollama"
    )
    parser.add_argument(
        "--model",
        default=None,
        help="HF model repo ID, local HF directory, NVFP4 cache, BYOK model, or ollama:<tag>",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Model checkpoint path (auto-resolves active/latest checkpoint when omitted)",
    )
    parser.add_argument("--tokenizer_path", default="triune_tokenizer.json")
    parser.add_argument("--adapter", default=None, help="LoRA adapter directory or safetensors path to attach")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--repetition_penalty", type=float, default=1.1)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--speculative", action="store_true", help="Enable Reflex-to-Cortex self-speculative decoding")
    parser.add_argument("--k-draft", type=int, default=3, help="Number of draft tokens per speculative cycle")
    parser.add_argument("--nvfp4", action="store_true", help="Quantize linear blocks to Hadamard-rotated NVFP4")
    parser.add_argument("--ggml", action="store_true")
    parser.add_argument("--quantize", choices=("nvfp4", "ggml", "none"))
    parser.add_argument("--dynamic-tokenizer")
    parser.add_argument("--expert-pager", action="store_true")
    parser.add_argument("--expert-store")
    parser.add_argument("--max-gpu-experts", type=int, default=16)
    parser.add_argument("--max-ram-experts", type=int, default=64)
    parser.add_argument("--disk-stream", action="store_true", help="Stream NVFP4 layers directly from NVMe disk")
    parser.add_argument("--disk-cache", default=None, help="Optional directory for NVFP4 disk cache")
    parser.add_argument("--transmute", action="store_true", help="Attach Triune 3-tier early-exit heads to HF weights")
    parser.add_argument("--reflex-ratio", type=float, default=0.25, help="Reflex exit layer fraction for --transmute")
    parser.add_argument(
        "--depth",
        default="auto",
        choices=("auto", "reflex", "limbic", "cortex"),
        help="Initial routing depth override (default: auto)",
    )
    parser.add_argument("--device", default=None, help="Target device (cuda / cpu)")
    parser.add_argument("--tools", action="store_true", help="Enable workspace & agent tools inside chat")
    parser.add_argument("--skills", action="store_true", help="Inject matching workspace SKILL.md procedures")
    parser.add_argument("--workspace", default=".", help="Workspace directory for tools, skills & Merkle index")
    parser.add_argument("--attach", action="append", default=None, help="Attach relative workspace file (repeatable)")
    parser.add_argument("--session-id", default=None, help="Persist chat session under this ID")
    parser.add_argument("--resume", default=None, help="Resume saved chat session ID from checkpoints/chat_sessions.json")
    parser.add_argument("--autonomy", default="autonomous_sandbox", choices=("supervised", "autonomous_sandbox", "full_auto"))
    parser.add_argument("--max-steps", type=int, default=8)
    return parser


_CHAT_COMMANDS = [
    ["/help", "Show interactive slash commands"],
    ["/route <tier>", "Switch depth tier: auto | reflex | limbic | cortex"],
    ["/temp <float>", "Set sampling temperature (e.g. /temp 0.3)"],
    ["/tokens <int>", "Set max generated tokens per turn (e.g. /tokens 512)"],
    ["/speculative", "Toggle Reflex-to-Cortex speculative decoding (native Triune)"],
    ["/tools", "Toggle workspace & agent tools mode in chat"],
    ["/skills", "Toggle procedural skill injection & list skills"],
    ["/attach <path>", "Attach or detach a relative workspace file"],
    ["/files [dir]", "List files in active workspace"],
    ["/workspace <path>", "Rebind chat workspace directory"],
    ["/index [--sync]", "Inspect or sync the Merkle-AST workspace index"],
    ["/map [query]", "Display Merkle-stamped structural RepoMap"],
    ["/sessions [query]", "Find saved chats by title, message or ID"],
    ["/resume <id>", "Continue a saved conversation with the current model"],
    ["/scan", "List live Ollama, Hugging Face & local models on this PC"],
    ["/clear", "Reset conversation history"],
    ["/exit", "Exit chat session (or type 'quit')"],
]


def _render_chat_help() -> None:
    render_table(
        "Interactive Chat Commands",
        columns=[("Command", "left", "bold cyan"), ("Action", "left", "white")],
        rows=_CHAT_COMMANDS,
    )


def main(argv: list[str] | None = None, *, initial_prompt: str | None = None) -> None:
    """Run an interactive terminal chat loop with live streaming, workspace tools, and telemetry."""
    ensure_utf8_stdio()
    args = build_parser().parse_args(argv)
    ws_dir = Path(getattr(args, "workspace", ".") or ".").expanduser().resolve(strict=False)
    tools_enabled = bool(getattr(args, "tools", False))
    skills_enabled = bool(getattr(args, "skills", False))
    attached_files = list(getattr(args, "attach", None) or [])
    session_id = getattr(args, "resume", None) or getattr(args, "session_id", None)

    from lucid_machines.cli import (
        _assemble_cli_workspace_context,
        _chat_sessions_file,
        _is_byok_or_api_model_name,
        _load_chat_session_messages,
        _save_chat_session_messages,
    )

    history = _load_chat_session_messages(ws_dir, args.resume, new_id=args.session_id)
    is_byok = _is_byok_or_api_model_name(getattr(args, "model", None))
    is_auto_tool_mode = bool(tools_enabled and (not args.model or str(args.model).strip().lower() == "auto"))

    if not args.model and not tools_enabled:
        try:
            args.checkpoint = str(resolve_default_checkpoint(args.checkpoint))
        except FileNotFoundError as exc:
            render_notice(str(exc), level="error")
            raise SystemExit(1) from exc
    source = args.model or args.checkpoint or "triune-local-fallback"
    depth_map: dict[str, int | None] = {"auto": None, "reflex": 0, "limbic": 1, "cortex": 2}
    active_depth: int | None = depth_map.get(args.depth)
    active_temp = float(args.temperature)
    active_max_tokens = int(args.max_new_tokens)
    use_speculative = bool(args.speculative)

    is_ollama = bool(args.model and str(args.model).strip().lower().startswith("ollama:"))
    model: Any = None
    tokenizer: Any = None
    metadata: dict[str, Any] = {}
    device: Any = "ollama"
    pad_id = 0
    eos_id = 0

    if is_ollama:
        from lucid_machines.runtime.model_scanner import _is_tag_live_in_ollama, query_ollama_running_tags

        ollama_tag = str(args.model).strip()
        if not _is_tag_live_in_ollama(ollama_tag, query_ollama_running_tags()):
            render_notice(
                f"'{ollama_tag}' is not currently running in local Ollama. "
                f"Run `ollama run {ollama_tag.removeprefix('ollama:')}` or run `lucid-machines scan` to inspect live models.",
                level="error",
            )
            raise SystemExit(1)
        mode_label = "Ollama Live Runtime"
    elif is_byok or is_auto_tool_mode:
        device = "cloud" if is_byok else "agent-runtime"
        mode_label = "BYOK Cloud API" if is_byok else "Workspace Agent Chat"
    else:
        from lucid_machines.cli import _apply_local_options

        quantize = args.quantize or ("ggml" if args.ggml else "nvfp4" if args.nvfp4 else None)
        if quantize == "none":
            quantize = None
        try:
            with status_spinner(f"Loading model '{source}'..."):
                if getattr(args, "transmute", False) and (args.model or Path(source).is_dir()):
                    from lucid_machines.model import transmuter as _transmuter

                    _transmute_fn = getattr(_transmuter, "transmute_hf_to_triune", None) or getattr(
                        _transmuter, "transmute_hf_to_lucid", None
                    )
                    model, tokenizer, metadata, device, pad_id, eos_id = _transmute_fn(
                        source,
                        reflex_ratio=args.reflex_ratio,
                        quantize=quantize,
                        disk_stream=args.disk_stream,
                        disk_cache_dir=args.disk_cache,
                        device=args.device,
                        tokenizer_path=args.tokenizer_path,
                    )
                    mode_label = "Triune 3-Tier Transmuted HF"
                elif args.model is not None or quantize or args.disk_stream or Path(source).is_dir():
                    model, tokenizer, metadata, device, pad_id, eos_id = load_model_for_inference(
                        source,
                        args.tokenizer_path,
                        device=args.device,
                        adapter_path=args.adapter,
                        quantize=quantize,
                        disk_stream=args.disk_stream,
                        disk_cache_dir=args.disk_cache,
                    )
                    mode_label = "Triune Native" if hasattr(model, "init_cache") else "HF / NVFP4 PyTorch"
                else:
                    model, tokenizer, metadata, device, pad_id, eos_id = load_checkpoint_model(
                        args.checkpoint, args.tokenizer_path, device=args.device, adapter_path=args.adapter
                    )
                    mode_label = "Triune Checkpoint"
                tokenizer = _apply_local_options(args, source, model, tokenizer)
        except (FileNotFoundError, OSError, RuntimeError, ValueError, EOFError, KeyError) as exc:
            render_notice(f"Failed to load model '{source}': {exc}", level="error")
            raise SystemExit(1) from exc

    is_triune_model = bool(
        not is_ollama
        and not is_byok
        and not is_auto_tool_mode
        and (
            hasattr(model, "init_cache")
            or getattr(model, "_is_triune", False)
            or getattr(model, "_is_triune_transmuted", False)
        )
    )
    has_chat_tmpl = bool(
        not is_ollama
        and not is_byok
        and not is_auto_tool_mode
        and hasattr(tokenizer, "apply_chat_template")
        and getattr(tokenizer, "chat_template", None)
    )

    render_banner("LUCID MACHINES CHAT", subtitle=str(source), badge=mode_label)
    if tools_enabled or skills_enabled or attached_files or is_byok:
        from lucid_machines.agents.context_index import WorkspaceContextIndex

        idx_st = WorkspaceContextIndex(ws_dir).status() if ws_dir.is_dir() else {}
        render_workspace_header(
            str(ws_dir),
            str(source),
            "chat+tools" if tools_enabled else "chat",
            args.autonomy,
            "engineer" if tools_enabled else "assistant",
            args.depth,
            0,
            0,
            merkle_hash=idx_st.get("root_hash"),
        )
    session_rows: list[tuple[str, Any]] = [
        ("Device / Runtime", str(device)),
        ("Route", args.depth.upper() if is_triune_model else mode_label.upper()),
        ("Sampling", f"temp={active_temp}  ·  max_tokens={active_max_tokens}  ·  rep={args.repetition_penalty}"),
    ]
    if session_id:
        session_rows.append(("Conversation", f"{session_id} · {len(history)} messages restored"))
    if tools_enabled or skills_enabled:
        session_rows.append(("Agent Features", f"tools={'on' if tools_enabled else 'off'}  ·  skills={'on' if skills_enabled else 'off'}  ·  attached={len(attached_files)}"))
    if args.adapter:
        session_rows.append(("LoRA Adapter", args.adapter))
    if metadata.get("reflex_exit_layer") is not None:
        session_rows.append(
            (
                "Exit Layers",
                f"Reflex L{metadata['reflex_exit_layer']}  ·  Limbic L{metadata.get('limbic_exit_layer')}",
            )
        )
    if metadata.get("best_eval_loss") is not None:
        session_rows.append(("Best Eval Loss", metadata["best_eval_loss"]))
    render_kv_panel(
        "Session Ready",
        session_rows,
        border_style="cyan",
        footer="Type `/help` for slash commands, `/clear` to reset context, or `exit` to quit.",
    )

    from lucid_machines.launcher import command_reader

    read_turn = command_reader(
        {cmd.split()[0][1:]: desc for cmd, desc in _CHAT_COMMANDS},
        input_prompt("you", "You: "), "Message model  /  commands",
    )

    try:
        while True:
            try:
                if initial_prompt is not None:
                    raw_prompt, initial_prompt = initial_prompt, None
                else:
                    raw_prompt = read_turn()
            except (EOFError, KeyboardInterrupt):
                print()
                render_notice("Session ended.", level="info")
                return

            prompt = raw_prompt.strip()
            if not prompt:
                continue
            low = prompt.lower()
            if low in {"exit", "quit", "/exit", "/quit"}:
                render_notice("Goodbye.", level="info")
                return

            if low in {"/help", "help", "?"}:
                _render_chat_help()
                continue

            if low in {"/clear", "clear"}:
                history.clear()
                if session_id:
                    session_id = f"session_{time.time_ns()}"
                    render_notice(f"Previous conversation preserved. New session: {session_id}", level="info")
                render_notice("Conversation history cleared.", level="success")
                continue

            if low == "/tools":
                tools_enabled = not tools_enabled
                render_notice(f"Workspace tools {'enabled' if tools_enabled else 'disabled'}", level="success")
                continue

            if low == "/skills":
                skills_enabled = not skills_enabled
                render_notice(f"Procedural skills matching {'enabled' if skills_enabled else 'disabled'}", level="success")
                continue

            if low.startswith("/attach "):
                rel = prompt.split(None, 1)[1].strip()
                if rel in attached_files:
                    attached_files.remove(rel)
                    render_notice(f"Detached `{rel}`", level="info")
                else:
                    attached_files.append(rel)
                    render_notice(f"Attached `{rel}` ({len(attached_files)} total)", level="success")
                continue

            if low == "/files" or low.startswith("/files "):
                sub = prompt.split(None, 1)[1].strip() if " " in prompt else "."
                from lucid_machines.agents.tools import _resolve_workspace_path

                try:
                    tdir = _resolve_workspace_path(ws_dir, sub)
                    if tdir.is_dir():
                        entries = sorted(tdir.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
                        print("\n".join(e.name + ("/" if e.is_dir() else "") for e in entries[:80]))
                    else:
                        render_notice(f"Not a directory: {sub}", level="error")
                except Exception as exc:
                    render_notice(str(exc), level="error")
                continue

            if low.startswith("/workspace "):
                cand = Path(prompt.split(None, 1)[1].strip()).expanduser().resolve(strict=False)
                if cand.is_dir():
                    ws_dir = cand
                    attached_files.clear()
                    render_notice(f"Workspace rebound to {ws_dir}", level="success")
                else:
                    render_notice(f"Directory does not exist: {cand}", level="error")
                continue

            if low == "/index" or low.startswith("/index "):
                from lucid_machines.agents.context_index import WorkspaceContextIndex

                idx = WorkspaceContextIndex(ws_dir)
                res_idx = idx.sync() if "sync" in low else idx.status()
                render_kv_panel("Workspace Merkle-AST Index", [(k, v) for k, v in res_idx.items()], border_style="cyan")
                continue

            if low == "/map" or low.startswith("/map "):
                from lucid_machines.agents.context_index import WorkspaceContextIndex

                focus_q = prompt.split(None, 1)[1].strip() if " " in prompt else ""
                print(WorkspaceContextIndex(ws_dir).build_repo_map(focus_query=focus_q))
                continue

            if low == "/resume" or low.startswith("/resume "):
                target = prompt.partition(" ")[2].strip()
                if not target:
                    render_notice("Use /sessions to find an ID, then /resume <id>.", level="info")
                    continue
                if history and not session_id:
                    render_notice("This chat is unsaved. Use /clear first if you want to discard it.", level="warn")
                    continue
                try:
                    restored = _load_chat_session_messages(ws_dir, target)
                except (ValueError, OSError) as exc:
                    render_notice(str(exc), level="error")
                    continue
                history = restored
                session_id = target
                attached_files.clear()
                render_notice(f"Resumed {target} with {len(history)} messages. Model unchanged.", level="success")
                continue

            if low == "/sessions" or low.startswith("/sessions "):
                from lucid_machines.chat_store import read_sessions, recent_sessions

                sf = _chat_sessions_file(ws_dir)
                if sf.is_file():
                    try:
                        sdata = recent_sessions(read_sessions(sf), prompt.partition(" ")[2])
                        if not sdata:
                            render_notice("No matching conversations.", level="info")
                            continue
                        render_table(
                            f"Saved Chat Sessions ({len(sdata)})",
                            [("Session ID", "left", "cyan"), ("Title", "left", "white")],
                            [[s["id"], str(s.get("title") or s["id"])[:60]] for s in sdata],
                        )
                    except Exception:
                        render_notice("Could not parse chat_sessions.json.", level="warn")
                else:
                    render_notice("No saved chat sessions yet.", level="info")
                continue

            if low == "/scan":
                from lucid_machines.runtime.model_scanner import scan_pc_models

                scan_data = scan_pc_models()
                rows = [
                    [
                        m.get("source", m.get("kind", "")),
                        m.get("name") or m.get("id"),
                        "LIVE" if m.get("ollama_running") else ("Direct" if m.get("can_load_direct") else "Transmute"),
                    ]
                    for m in scan_data.get("models", [])[:20]
                ]
                render_table(
                    f"Discovered Models ({len(scan_data.get('models', []))} found)",
                    [("Source", "left", "cyan"), ("Model", "left", "white"), ("Status", "left", "green")],
                    rows,
                )
                continue

            if low.startswith("/temp "):
                try:
                    active_temp = max(0.0, min(2.0, float(prompt.split(None, 1)[1])))
                    render_notice(f"Temperature updated to {active_temp:.2f}", level="success")
                except ValueError:
                    render_notice("Usage: /temp <float> (e.g. /temp 0.7)", level="warn")
                continue

            if low.startswith("/tokens "):
                try:
                    active_max_tokens = max(1, int(prompt.split(None, 1)[1]))
                    render_notice(f"Max tokens updated to {active_max_tokens}", level="success")
                except ValueError:
                    render_notice("Usage: /tokens <int> (e.g. /tokens 256)", level="warn")
                continue

            if low.startswith("/route "):
                tier = low.split(None, 1)[1].strip()
                if tier in depth_map:
                    active_depth = depth_map[tier]
                    render_notice(f"Route set to {tier.upper()}", level="success")
                else:
                    render_notice("Usage: /route <auto|reflex|limbic|cortex>", level="warn")
                continue

            if low == "/speculative":
                use_speculative = not use_speculative
                render_notice(
                    f"Speculative decoding {'enabled' if use_speculative else 'disabled'}",
                    level="success",
                )
                continue

            ws_ctx_block, _ms, _rh = _assemble_cli_workspace_context(
                ws_dir,
                prompt,
                attached_files=attached_files,
                use_skills=skills_enabled,
                depth=args.depth if args.depth != "auto" else "limbic",
            )

            if tools_enabled:
                import json as _json

                from lucid_machines.agents import AgentHarness
                from lucid_machines.agents.loops import ApprovalGateManager, run_agent_loop

                harness = AgentHarness(
                    workspace=ws_dir,
                    model=None if is_auto_tool_mode else str(args.model or ""),
                    allow_shell=False,
                    allow_writes=True,
                )
                if not skills_enabled:
                    harness.skills._skills = {}
                if harness.model is None and harness.completion_fn is None:
                    def _chat_fallback(messages, **_kw):
                        tool_msgs = [m for m in messages if m.get("role") == "tool"]
                        if not tool_msgs and "list_dir" in harness.tools._tools:
                            return {"content": _json.dumps({"thought": "Inspect workspace", "action": "list_dir", "arguments": {"path": "."}})}
                        obs = str(tool_msgs[-1].get("content", "") if tool_msgs else "Done.")
                        return {"content": _json.dumps({"thought": "Reply cleanly", "action": "final", "answer": obs[:1200]})}
                    harness.completion_fn = _chat_fallback
                    harness.model = "triune-local-fallback"

                prior_ctx = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in history[-6:])
                goal_parts = [p for p in (ws_ctx_block, f"[Conversation]\n{prior_ctx}" if prior_ctx else "", prompt) if p]
                res_tool = run_agent_loop(
                    harness=harness,
                    goal="\n\n".join(goal_parts),
                    mode="react",
                    autonomy=args.autonomy,
                    active_file=attached_files[0] if attached_files else None,
                    max_steps=int(getattr(args, "max_steps", 8)),
                    emit=lambda ev: (
                        render_tool_call_card(ev.get("step", "?"), ev.get("tool", ""), ev.get("arguments"))
                        if ev.get("type") == "tool_call"
                        else (
                            render_tool_result_card(
                                ev.get("step", "?"),
                                ev.get("tool", ""),
                                bool(ev.get("ok")),
                                ev.get("result") if ev.get("ok") else ev.get("error"),
                                ev.get("latency_ms"),
                            )
                            if ev.get("type") == "tool_result"
                            else None
                        )
                    ),
                    approval_manager=ApprovalGateManager(),
                )
                ans = str(res_tool.get("answer") or "")
                render_markdown(ans, title=f"Assistant ({res_tool.get('steps', 0)} steps)", border_style="cyan")
                history.append({"role": "user", "content": prompt})
                history.append({"role": "assistant", "content": ans})
                if session_id:
                    _save_chat_session_messages(ws_dir, session_id, harness.model or str(source), history)
                continue

            if is_byok:
                from lucid_machines.agents.providers import ProviderManager

                pm = ProviderManager()
                msgs = ([{"role": "system", "content": ws_ctx_block}] if ws_ctx_block else []) + history[-8:] + [{"role": "user", "content": prompt}]
                try:
                    byok_res = pm.complete_chat(str(args.model), msgs, temperature=active_temp, max_tokens=active_max_tokens)
                    ans = str(byok_res.get("content") or "")
                    render_markdown(ans, title=str(args.model), border_style="cyan")
                    history.append({"role": "user", "content": prompt})
                    history.append({"role": "assistant", "content": ans})
                    if session_id:
                        _save_chat_session_messages(ws_dir, session_id, str(args.model), history)
                except Exception as exc:
                    render_notice(f"BYOK request failed: {exc}", level="error")
                continue

            turn_depth = active_depth
            if is_triune_model:
                for command, depth in (("reflex ", 0), ("limbic ", 1), ("cortex ", 2)):
                    if low.startswith(command):
                        turn_depth, prompt = depth, prompt[len(command) :]
                        break
                else:
                    if low.startswith("auto "):
                        turn_depth, prompt = None, prompt[5:]

            if is_ollama:
                from lucid_machines.runtime.model_scanner import stream_ollama_chat

                ol_hist = ([{"role": "system", "content": ws_ctx_block}] if ws_ctx_block else []) + history + [{"role": "user", "content": prompt}]
                history.append({"role": "user", "content": prompt})
                sys.stdout.write(f"{route_badge_ansi('OLLAMA')} ")
                sys.stdout.flush()
                try:
                    ol_res = stream_ollama_chat(
                        str(args.model),
                        ol_hist,
                        max_new_tokens=active_max_tokens,
                        temperature=active_temp,
                        on_text=lambda d: (sys.stdout.write(d), sys.stdout.flush()),
                    )
                    print()
                    history.append({"role": "assistant", "content": ol_res["text"]})
                    if session_id:
                        _save_chat_session_messages(ws_dir, session_id, str(args.model), history)
                    render_telemetry_bar("OLLAMA", tok_sec=ol_res.get("tokens_per_sec"),
                                         tokens=ol_res.get("tokens_count"), ttft_ms=ol_res.get("ttft_ms"))
                except Exception as exc:
                    print()
                    history.pop()
                    render_notice(f"Ollama generation failed: {exc}", level="error")
                continue

            if use_speculative and hasattr(model, "init_cache"):
                from lucid_machines.model.speculative import SelfSpeculativeGenerator

                spec_gen = SelfSpeculativeGenerator(
                    model,
                    tokenizer,
                    k_draft=args.k_draft,
                    temperature=active_temp,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
                previous = "".join(f"{m['role'].capitalize()}: {m['content']}\n" for m in history[-8:])
                spec_prompt = f"{previous}User: {prompt}\nAssistant:" if previous else prompt
                spec_res = spec_gen.generate(spec_prompt, max_new_tokens=active_max_tokens)
                history.extend([{"role": "user", "content": prompt}, {"role": "assistant", "content": str(spec_res["text"])}])
                if session_id:
                    _save_chat_session_messages(ws_dir, session_id, str(source), history)
                print(f"{route_badge_ansi('SPEC')} {spec_res['text']}")
                render_telemetry_bar("SPEC", tok_sec=spec_res.get("tokens_per_second"),
                                     extra=f"K={args.k_draft}  acceptance {spec_res['acceptance_rate']:.1%}")
                continue

            effective_prompt = prompt
            prompt_is_formatted = False
            if has_chat_tmpl and not hasattr(model, "init_cache"):
                history.append({"role": "user", "content": prompt})
                msgs_tmpl = ([{"role": "system", "content": ws_ctx_block}] if ws_ctx_block else []) + history
                effective_prompt = tokenizer.apply_chat_template(msgs_tmpl, tokenize=False, add_generation_prompt=True)
                prompt_is_formatted = True

            initial_label = {0: "REFLEX", 1: "LIMBIC", 2: "CORTEX"}.get(
                turn_depth, "TRIUNE" if is_triune_model else "HF"
            )
            sys.stdout.write(f"{route_badge_ansi(initial_label)} ")
            sys.stdout.flush()
            printed_len = [0]

            def _stream_delta(cum_text: Any, **_: Any) -> None:
                chunk = str(cum_text)[printed_len[0] :]
                if chunk:
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                    printed_len[0] = len(str(cum_text))

            res = generate_response(
                model,
                tokenizer,
                effective_prompt,
                device=device,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                force_depth=turn_depth,
                temperature=active_temp,
                repetition_penalty=args.repetition_penalty,
                max_new_tokens=active_max_tokens,
                prompt_is_formatted=prompt_is_formatted,
                system_prompt=ws_ctx_block or None,
                conversation_history=history[-8:] if not prompt_is_formatted else None,
                on_text=_stream_delta,
                return_info=True,
            )
            print()
            if has_chat_tmpl and not hasattr(model, "init_cache"):
                history.append({"role": "assistant", "content": str(res["text"])})
            else:
                history.append({"role": "user", "content": prompt})
                history.append({"role": "assistant", "content": str(res["text"])})
            if session_id:
                _save_chat_session_messages(ws_dir, session_id, str(source), history)
            render_telemetry_bar(res.get("route", initial_label), tok_sec=res.get("tokens_per_sec"),
                                 tokens=res.get("tokens_count"), ttft_ms=res.get("ttft_ms"))
    finally:
        if getattr(model, "_streaming_engine", None) is not None:
            model._streaming_engine.detach()
        if getattr(model, "_exit_manager", None) is not None and hasattr(model._exit_manager, "remove_hooks"):
            model._exit_manager.remove_hooks()


if __name__ == "__main__":
    main()

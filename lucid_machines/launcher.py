"""Interactive KCX entry point. Keep model imports off the launch path."""
from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess
import sys

from lucid_machines.cli_ui import COMMAND_GROUPS, _color, render_help_overview

_COMMANDS = {
    "open": "Switch project folder and resolve its checkpoint",
    "send": "Send the held draft to the selected model",
    "discard": "Forget the held draft",
    "model": "Select an Ollama, hosted or local model",
    "resume": "Continue a conversation by ID",
    "sessions": "Find saved conversations",
    "agent": "Open the workspace agent",
    "studio": "Open Polysom Studio",
    "help": "Search all commands",
    "exit": "Return to the shell",
}
for group in COMMAND_GROUPS.values():
    for name, description in group.items():
        _COMMANDS.setdefault(name, description)


def command_reader(commands, fallback="kcx > ", placeholder="Message KCX", context=None):
    show_cover = bool(context)

    def plain():
        nonlocal show_cover
        if show_cover:
            folder, target = context()
            print(f"KCX  /  {folder}  /  {target or 'No checkpoint. Use /open or /scan.'}")
            show_cover = False
        return input(fallback)

    if not _color():
        return plain

    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import Completer, Completion
        from prompt_toolkit.styles import Style
    except ImportError:
        return plain

    class Commands(Completer):
        def get_completions(self, document, complete_event):
            prefix = document.text_before_cursor
            if not prefix.startswith("/") or " " in prefix:
                return
            for name, desc in commands.items():
                if name.startswith(prefix[1:]):
                    yield Completion("/" + name, start_position=-len(prefix), display_meta=desc)

    session = PromptSession(
        completer=Commands(), complete_while_typing=True, reserve_space_for_menu=6,
        style=Style.from_dict({
            "prompt": "bold #d98660",
            "completion-menu.completion": "bg:#221e1a #f4eee6",
            "completion-menu.meta.completion": "bg:#221e1a #c8bcae",
            "completion-menu.completion.current": "bg:#d98660 #171310 bold",
            "completion-menu.meta.completion.current": "bg:#d98660 #171310",
        }),
    )
    from threading import Thread
    from lucid_machines.updates import notify

    notice = []

    def announce(latest):
        notice.append(("bold #d98660", f"  KCX {latest} available   /update --apply   Restart after installing\n"))
        session.app.invalidate()

    Thread(target=notify, args=(announce,), daemon=True).start()

    def message():
        prefix = []
        if show_cover and not session.app.is_done:
            from lucid_machines.terminal_cover import cover

            size = session.app.output.get_size()
            pos = session.default_buffer.cursor_position if "NO_ANIMATION" not in os.environ else 0
            prefix = cover(size.columns, size.rows, *context(), pos)
        return prefix + notice + [("class:prompt", "  >  ")]

    def read():
        nonlocal show_cover
        line = session.prompt(message, placeholder=[("#8993a1", placeholder)])
        if line.strip():
            show_cover = False
        return line

    return read


def launch() -> None:
    original = Path.cwd()
    try:
        _run_launcher()
    finally:
        os.chdir(original)


def _run_launcher() -> None:
    from lucid_machines.cli import resolve_default_checkpoint

    model = None
    draft = None

    def project():
        try:
            return resolve_default_checkpoint().name
        except FileNotFoundError:
            return None

    default = project()
    # Windows Terminal normally starts in HOME. Only consider KCX's own
    # source checkout there, never override a deliberately chosen project.
    if not default and Path.cwd() == Path.home():
        root = Path(__file__).resolve().parents[1]
        if (root / "pyproject.toml").is_file() and (root / "triune_tokenizer.json").is_file():
            os.chdir(root)
            default = project()
            if not default:
                os.chdir(Path.home())
    read = command_reader(_COMMANDS, context=lambda: (str(Path.cwd()), model or default))
    while True:
        try:
            line = read().strip()
            if not line:
                continue
            if line in ("/exit", "/quit"):
                return
            head, _, args = line.partition(" ")
            name = head[1:] if line.startswith("/") else ""
            args = args.strip()
            if name == "discard":
                draft = None
                print("No draft pending.")
                continue
            if name == "send" and not draft:
                print("No draft pending. Type a message to start.")
                continue
            if line == "/" or name == "help":
                render_help_overview("kcx", args)
            elif name == "open":
                if not args:
                    print("Use /open <project folder>. Current folder:", Path.cwd())
                    continue
                os.chdir(Path(args.strip('"\'')).expanduser())
                default = project()
                model = None
                print("Workspace:", Path.cwd())
                print("Model:", default or "No checkpoint. Use /scan or /model <name>.")
            elif name == "model":
                if args:
                    model = None if args == "local" else args
                    if not model:
                        default = project()
                print("Model:", model or default or "No checkpoint. Use /scan or /open.")
                if not args:
                    print("Use /model ollama:tag, /model org/repo or /model local. Find models with /scan.")
            elif name == "resume" and not args:
                print("Choose an ID below, then type /resume ID.")
                subprocess.run([sys.executable, "-m", "lucid_machines", "sessions", "--limit", "5"])
            elif not line.startswith("/") or name in ("resume", "send") or (name == "chat" and not args):
                if not name:
                    draft = line
                if not model and not default:
                    default = project()
                    if not default:
                        print("No checkpoint in this folder. Use /open <folder> or /scan then /model <name>.")
                        if draft:
                            print("Message held locally. Use /send after choosing a model, or /discard.")
                        continue
                from scripts.chat import main as chat

                options = ["--model", model] if model else []
                if name == "resume":
                    options += ["--resume", args]
                sending = not name or name == "send"
                chat(options, initial_prompt=draft if sending else None)
                if sending:
                    draft = None
            elif name in _COMMANDS:
                # Isolate subcommands that replace sys.argv or own the event loop.
                parts = shlex.split(args, posix=os.name != "nt")
                if os.name == "nt":
                    parts = [p[1:-1] if p[:1] in ('"', "'") and p.endswith(p[0]) else p for p in parts]
                subprocess.run([sys.executable, "-m", "lucid_machines", name, *parts])
            else:
                print("Unknown command. Type /help to search.")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        except SystemExit:
            if draft:
                print("Draft retained. Use /send to retry or /discard.")
            continue
        except (ValueError, OSError, RuntimeError) as exc:
            print(f"KCX: {exc}")

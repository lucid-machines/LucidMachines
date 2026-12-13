"""Interactive KCX entry point. Keep model imports off the launch path."""
from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess
import sys
import textwrap

from lucid_machines import __version__
from lucid_machines.cli_ui import COMMAND_GROUPS, _color, _ink, _terminal_width, render_help_overview

_COMMANDS = {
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


def _header(target: str) -> None:
    width = min(96, _terminal_width() - 2)
    # Pixel-cut wordmark, drawn with background cells rather than glyphs.
    letters = (
        "10001  01111  10001",
        "10010  10000  01010",
        "11100  10000  00100",
        "10010  10000  01010",
        "10001  01111  10001",
    )
    wide = _color() and width >= 78
    space = width - 44 if wide else width - 2
    cwd = str(Path.cwd())
    if cwd.startswith(str(Path.home()) + os.sep):
        cwd = "~" + cwd[len(str(Path.home())):]
    lines = [f"KCX   /   Lucid Machines   {__version__}", "", cwd, target, ""]
    print()
    for i, line in enumerate(lines):
        if wide:
            mark = "".join("\033[48;2;217;134;96m  \033[0m" if bit == "1" else "  " for bit in letters[i])
            print("  " + mark + "    ", end="")
        elif not line:
            continue
        safe = "".join(c for c in line if c.isprintable())
        if len(safe) > space:
            safe = "..." + safe[-(space - 3):]
        print(_ink(safe, "1" if i == 0 else "0") if wide else "  " + safe)
    print()
    print(textwrap.fill("  Ask a question, or type / to browse commands.", width))
    print(_ink("-" * width, "2"))


def command_reader(commands, fallback="kcx > ", placeholder="Message KCX"):
    if not _color():
        return lambda: input(fallback)
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import Completer, Completion
        from prompt_toolkit.styles import Style
    except ImportError:
        return lambda: input(fallback)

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
    return lambda: session.prompt([("class:prompt", "  >  ")], placeholder=placeholder)


def launch() -> None:
    from lucid_machines.cli import resolve_default_checkpoint

    model = None
    try:
        default = resolve_default_checkpoint().name
    except FileNotFoundError:
        default = "No checkpoint   /model to select"
    _header(default)
    read = command_reader(_COMMANDS)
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
            if line == "/" or name == "help":
                render_help_overview("kcx", args)
            elif name == "model":
                if args:
                    model = None if args == "local" else args
                print("Model:", model or default)
                if not args:
                    print("Use /model ollama:tag, /model org/repo or /model local. Find models with /scan.")
            elif name == "resume" and not args:
                print("Choose an ID below, then type /resume ID.")
                subprocess.run([sys.executable, "-m", "lucid_machines", "sessions", "--limit", "5"])
            elif not line.startswith("/") or name == "resume" or (name == "chat" and not args):
                from scripts.chat import main as chat

                options = ["--model", model] if model else []
                if name == "resume":
                    options += ["--resume", args]
                chat(options, initial_prompt=None if name else line)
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
            continue
        except (ValueError, OSError, RuntimeError) as exc:
            print(f"KCX: {exc}")

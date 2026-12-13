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
    def plain():
        if context:
            folder, target = context()
            print(f"KCX  /  {folder}  /  {target or 'No checkpoint. Use /open or /scan.'}")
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
    def message():
        prefix = []
        if context and not session.app.is_done:
            from lucid_machines.terminal_cover import cover

            size = session.app.output.get_size()
            pos = session.default_buffer.cursor_position if "NO_ANIMATION" not in os.environ else 0
            prefix = cover(size.columns, size.rows, *context(), pos)
        return prefix + [("class:prompt", "  >  ")]

    return lambda: session.prompt(message, placeholder=[("#8993a1", placeholder)])


def launch() -> None:
    from lucid_machines.cli import resolve_default_checkpoint

    model = None
    def project():
        try:
            return resolve_default_checkpoint().name
        except FileNotFoundError:
            return None

    default = project()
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
            if line == "/" or name == "help":
                render_help_overview("kcx", args)
            elif name == "open":
                if not args:
                    print("Use /open <project folder>. Current folder:", Path.cwd())
                    continue
                os.chdir(Path(args.strip('"')).expanduser())
                default = project()
                model = None
            elif name == "model":
                if args:
                    model = None if args == "local" else args
                print("Model:", model or default or "No checkpoint. Use /scan or /open.")
                if not args:
                    print("Use /model ollama:tag, /model org/repo or /model local. Find models with /scan.")
            elif name == "resume" and not args:
                print("Choose an ID below, then type /resume ID.")
                subprocess.run([sys.executable, "-m", "lucid_machines", "sessions", "--limit", "5"])
            elif not line.startswith("/") or name == "resume" or (name == "chat" and not args):
                if not model and not default:
                    default = project()
                    if not default:
                        print("Open your project with /open <folder> or run /scan then /model <name>.")
                        continue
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

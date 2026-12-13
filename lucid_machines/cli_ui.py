"""Terminal visual system and Rich component helpers for the Lucid Machines CLI."""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import sys
from typing import Any, Iterable

try:
    from rich import box
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.rule import Rule
    from rich.syntax import Syntax
    from rich.table import Table
    from rich.text import Text

    HAS_RICH = True
except ImportError:  # pragma: no cover - fallback for bare environments without rich
    HAS_RICH = False

_POLYSOM_TERRACOTTA = "#c65a3a"
_POLYSOM_AMBER = "#f59e0b"
_POLYSOM_CYAN = "cyan"
_POLYSOM_EMERALD = "green"


def ensure_utf8_stdio() -> None:
    """Reconfigure Windows stdio streams to UTF-8 so Unicode tables render cleanly."""
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            try:
                if hasattr(stream, "reconfigure"):
                    stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def is_tty() -> bool:
    try:
        return bool(sys.stdout.isatty())
    except Exception:
        return False


def _terminal_width() -> int:
    try:
        cols = shutil.get_terminal_size(fallback=(104, 30)).columns
        return max(32, min(140, int(cols)))
    except Exception:
        return 104


def _make_render_console(width: int | None = None, capture: bool = True) -> tuple[Any, io.StringIO]:
    buf = io.StringIO()
    tty = is_tty() and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"
    # Allow explicit override cleanly while respecting non-TTY redirected output
    color_sys = "truecolor" if tty else None
    console = Console(
        file=buf if capture else sys.stdout,
        force_terminal=tty,
        color_system=color_sys,
        no_color=not tty,
        width=width or _terminal_width(),
        legacy_windows=False,
        soft_wrap=True,
    )
    return console, buf


def emit_renderable(renderable: Any) -> None:
    """Render a Rich object (or string) and print via built-in print() for clean testability."""
    if not HAS_RICH:
        print(str(renderable))
        return
    console, buf = _make_render_console()
    console.print(renderable)
    rendered = buf.getvalue()
    if rendered.endswith("\n"):
        rendered = rendered[:-1]
    print(rendered)


def route_badge_markup(route: str) -> str:
    """Return a styled Rich markup badge for a Triune routing tier or Ollama."""
    r = str(route or "AUTO").upper()
    if "REFLEX" in r:
        return "[bold cyan][REFLEX][/]"
    if "LIMBIC" in r:
        return "[bold yellow][LIMBIC][/]"
    if "CORTEX" in r:
        return "[bold magenta][CORTEX][/]"
    if "OLLAMA" in r:
        return "[bold green][OLLAMA][/]"
    if "SPEC" in r:
        return "[bold bright_cyan][SPECULATIVE][/]"
    return f"[bold green][{r}][/]"


def route_badge_ansi(route: str) -> str:
    """Return a colored ANSI route badge for interactive prompt headers."""
    r = str(route or "AUTO").upper()
    tty = is_tty()
    if not tty:
        return f"[{r}]"
    if "REFLEX" in r:
        return "\033[1;36m[REFLEX]\033[0m"
    if "LIMBIC" in r:
        return "\033[1;33m[LIMBIC]\033[0m"
    if "CORTEX" in r:
        return "\033[1;35m[CORTEX]\033[0m"
    if "OLLAMA" in r:
        return "\033[1;32m[OLLAMA]\033[0m"
    return f"\033[1;32m[{r}]\033[0m"


def render_banner(title: str = "LUCID MACHINES", subtitle: str | None = None, badge: str | None = None) -> None:
    """A compact header that also works on light and narrow terminals."""
    import textwrap
    width = _terminal_width()
    header = title + (f"  /  {badge}" if badge else "")
    if not HAS_RICH:
        print(textwrap.fill(header, width))
        if subtitle:
            print(textwrap.fill(subtitle, width))
        return
    line = Text(textwrap.fill(header, width), style="bold cyan")
    if subtitle:
        line.append("\n" + textwrap.fill(subtitle, width))
    emit_renderable(line)


def render_workspace_header(
    workspace: str,
    model: str | None,
    mode: str,
    autonomy: str,
    persona: str,
    depth: str,
    skill_count: int,
    tool_count: int,
    *,
    branch: str | None = None,
    merkle_hash: str | None = None,
) -> None:
    """Render a compact Polysom workspace + runtime status header."""
    ws_name = os.path.basename(os.path.normpath(workspace)) or workspace
    git_tag = f" git:{branch}" if branch and branch != "-" else ""
    idx_tag = f" merkle:{merkle_hash[:8]}" if merkle_hash else ""
    model_str = model or "local-fallback"

    if not HAS_RICH:
        print(
            f"[Workspace: {ws_name}{git_tag}{idx_tag}] | Model: {model_str} | "
            f"Mode: {mode}/{autonomy} | Persona: {persona}/{str(depth).upper()} | "
            f"Tools: {tool_count} | Skills: {skill_count}"
        )
        return

    top = Text()
    top.append("WORKSPACE ", style="bold dim")
    top.append(ws_name, style="bold")
    if git_tag:
        top.append(git_tag, style="cyan")
    if idx_tag:
        top.append(idx_tag, style=_POLYSOM_TERRACOTTA)
    top.append("   |   ", style="dim")
    top.append("MODEL ", style="bold dim")
    top.append(model_str, style="bold green" if model else "yellow")

    bottom = Text()
    bottom.append("LOOP ", style="bold dim")
    bottom.append(f"{mode.upper()} ({autonomy})")
    bottom.append("   |   ", style="dim")
    bottom.append("PERSONA ", style="bold dim")
    bottom.append(f"{persona} / {str(depth).upper()}", style="cyan")
    bottom.append("   |   ", style="dim")
    bottom.append(f"tools={tool_count}  skills={skill_count}", style="dim")

    grid = Table.grid(expand=True)
    grid.add_column()
    grid.add_row(top)
    grid.add_row(bottom)
    emit_renderable(
        Panel(
            grid,
            box=box.ROUNDED,
            border_style="bright_black",
            padding=(0, 2),
        )
    )


def render_markdown(text: str, title: str | None = None, *, border_style: str = "bright_black") -> None:
    """Render Markdown response content with clean formatting and plain-text fallback."""
    body = str(text or "").strip()
    if not body:
        return
    if not HAS_RICH:
        if title:
            print(f"\n[{title}]")
        print(body)
        return
    md = Markdown(body)
    if title:
        emit_renderable(
            Panel(
                md,
                title=f"[bold white]{title}[/]",
                title_align="left",
                box=box.ROUNDED,
                border_style=border_style,
                padding=(0, 2),
            )
        )
    else:
        emit_renderable(md)


def render_tool_call_card(step: int | str, tool: str, arguments: dict[str, Any] | None = None) -> None:
    """Render an inline tool invocation card."""
    args_items = list((arguments or {}).items())
    args_str = ", ".join(f"{k}={repr(v)[:70]}" for k, v in args_items[:6])
    if len(args_items) > 6:
        args_str += ", ..."
    if not HAS_RICH:
        print(f"  [{step}] > {tool}({args_str})")
        return
    line = Text()
    line.append(f"  [step {step}] ", style="dim")
    line.append("> ", style=f"bold {_POLYSOM_TERRACOTTA}")
    line.append(str(tool), style="bold cyan")
    line.append(f"({args_str})", style="dim")
    emit_renderable(line)


def render_tool_result_card(
    step: int | str,
    tool: str,
    ok: bool,
    detail: Any,
    duration_ms: float | None = None,
) -> None:
    """Render a compact tool outcome badge with latency and preview."""
    if isinstance(detail, (dict, list)):
        import json as _json

        try:
            detail_str = _json.dumps(detail, ensure_ascii=False, default=str)
        except Exception:
            detail_str = str(detail)
    else:
        detail_str = str(detail or "")
    preview = " ".join(detail_str.splitlines())[:190]
    dur_part = f" {duration_ms:.1f}ms" if duration_ms is not None else ""
    if not HAS_RICH:
        tag = "OK" if ok else "ERR"
        print(f"     [{tag}{dur_part}] {preview}")
        return
    line = Text()
    line.append("     ")
    line.append("[OK]" if ok else "[ERR]", style="bold green" if ok else "bold red")
    if dur_part:
        line.append(f" [{dur_part.strip()}]", style="dim")
    line.append(f" {tool}: ", style="bold white" if ok else "bold red")
    line.append(preview or "(no output)", style="dim" if ok else "red")
    emit_renderable(line)


def render_diff_panel(path: str, diff_text: str) -> None:
    """Render a syntax-highlighted unified diff panel."""
    txt = str(diff_text or "").strip()
    if not txt:
        render_notice(f"No diff for {path}", level="info")
        return
    if not HAS_RICH:
        print(f"\n--- diff: {path} ---\n{txt}\n")
        return
    syn = Syntax(txt[:6000], "diff", theme="monokai", word_wrap=True)
    emit_renderable(
        Panel(
            syn,
            title=f"[bold white]Diff: {path}[/]",
            title_align="left",
            box=box.ROUNDED,
            border_style=_POLYSOM_TERRACOTTA,
            padding=(0, 1),
        )
    )


def render_plan_panel(steps: list[str]) -> None:
    """Render a structured numbered execution plan panel."""
    if not steps:
        return
    if not HAS_RICH:
        print("\n[Execution Plan]")
        for i, s in enumerate(steps, 1):
            print(f"  {i}. {s}")
        return
    txt = "\n".join(f"[bold cyan]{i}.[/] {s}" for i, s in enumerate(steps, 1))
    emit_renderable(
        Panel(
            Text.from_markup(txt),
            title="[bold white]Execution Plan[/]",
            title_align="left",
            box=box.ROUNDED,
            border_style="cyan",
            padding=(0, 2),
        )
    )


def render_approval_prompt_panel(
    action_id: str,
    tool: str,
    summary: str,
    detail: str | None = None,
) -> None:
    """Render a human-in-the-loop approval prompt panel."""
    if not HAS_RICH:
        print(f"\n[APPROVAL REQUIRED: {action_id}] tool={tool}\n  {summary}")
        if detail:
            print(f"  {detail[:400]}")
        return
    body = Text()
    body.append(f"Action ID: {action_id}\n", style="dim")
    body.append("Tool: ", style="bold dim")
    body.append(f"{tool}\n", style="bold yellow")
    body.append(f"{summary}", style="white")
    if detail:
        body.append(f"\n\n{detail[:600]}", style="dim")
    emit_renderable(
        Panel(
            body,
            title="[bold yellow]Approval Gate[/]",
            title_align="left",
            box=box.ROUNDED,
            border_style="yellow",
            padding=(0, 2),
        )
    )


def render_kv_panel(
    title: str,
    rows: Iterable[tuple[str, Any]],
    *,
    border_style: str = "bright_black",
    footer: str | None = None,
) -> None:
    """Display an aligned key-value configuration or hardware card."""
    rows_list = list(rows)
    if not HAS_RICH:
        print(f"\n[{title}]")
        w = max((len(str(k)) for k, _ in rows_list), default=12)
        for k, v in rows_list:
            print(f"  {str(k):<{w}} : {v}")
        if footer:
            print(f"  {footer}")
        print()
        return

    grid = Table.grid(padding=(0, 2), expand=False)
    grid.add_column(style="bold", max_width=max(10, _terminal_width() // 3))
    grid.add_column(overflow="fold")
    for key, val in rows_list:
        grid.add_row(str(key), str(val))

    if footer:
        grid.add_row("", "")
        grid.add_row(Text("Note", style="bold yellow"), Text(footer, style="dim"))

    emit_renderable(
        Panel(
            grid,
            title=Text(title, style="bold"),
            title_align="left",
            box=box.ROUNDED,
            border_style=border_style,
            padding=(0, 1),
            expand=False,
        )
    )


def render_table(
    title: str,
    columns: list[tuple[str, str, str]],
    rows: list[list[Any]],
    *,
    caption: str | None = None,
    border_style: str = "bright_black",
) -> None:
    """Render a rounded multi-column table. Columns are (header, justify, style)."""
    if not HAS_RICH:
        print(f"\n{title}")
        print("-" * 76)
        for row in rows:
            print("  " + " | ".join(str(x) for x in row))
        if caption:
            print(caption)
        print()
        return

    table = Table(
        title=Text(title, style="bold"),
        title_justify="left",
        box=box.SIMPLE_HEAD,
        border_style=border_style,
        header_style="bold cyan",
        caption=f"[dim]{caption}[/]" if caption else None,
        caption_justify="left",
        show_lines=False,
        pad_edge=True,
    )
    for col_name, col_justify, col_style in columns:
        table.add_column(col_name, justify=col_justify, style="default" if col_style == "white" else col_style)

    for r in rows:
        table.add_row(*(str(c) for c in r))

    emit_renderable(table)


def render_notice(message: str, level: str = "info") -> None:
    """Print a styled status line (info / success / warn / error)."""
    labels = {"info": "Info", "success": "OK", "warn": "Warning", "error": "Error"}
    styles = {"info": "cyan", "success": "bold green", "warn": "bold yellow", "error": "bold red"}
    label = labels.get(level, "Info")
    if not HAS_RICH:
        print(f"{label}: {message}")
        return
    style = styles.get(level, "white")
    emit_renderable(Text.assemble((f"{label}: ", style), message))


def render_telemetry_bar(
    route: str,
    *,
    tok_sec: float = 0.0,
    ttft_ms: float | None = None,
    tokens: int = 0,
    latency_ms: float = 0.0,
    vram_gb: float = 0.0,
    load_s: float | None = None,
    extra: str | None = None,
) -> None:
    """Render a crisp single-row telemetry pill footer."""
    ttft_str = f"{ttft_ms:.1f}ms" if ttft_ms else "N/A"
    parts = [
        route_badge_markup(route),
        f"[bold cyan]{tok_sec:.1f} tok/s[/]",
        f"[dim]TTFT[/] [yellow]{ttft_str}[/]",
        f"[dim]Tokens[/] [white]{tokens}[/] [dim]({latency_ms:.0f}ms)[/]",
        f"[dim]VRAM[/] [white]{vram_gb:.2f} GB[/]",
    ]
    if load_s is not None:
        parts.append(f"[dim]Load[/] [white]{load_s:.2f}s[/]")
    if extra:
        parts.append(f"[dim]{extra}[/]")

    if not HAS_RICH:
        print(
            f"Telemetry: [{route}] | {tok_sec:.1f} tok/s | TTFT: {ttft_str} | {tokens} tok in {latency_ms:.0f}ms | VRAM: {vram_gb:.2f} GB"
        )
        return

    emit_renderable(
        Panel(
            Text.from_markup("  [dim]│[/]  ".join(parts)),
            box=box.ROUNDED,
            border_style="bright_black",
            padding=(0, 2),
        )
    )


def render_rule(title: str = "") -> None:
    if not HAS_RICH:
        print(f"\n--- {title} ---" if title else "\n" + "-" * 60)
        return
    emit_renderable(Rule(f"[dim]{title}[/]" if title else "", style="bright_black"))


@contextlib.contextmanager
def status_spinner(message: str):
    """Display an animated terminal spinner on TTYs, or a clean status note otherwise."""
    if HAS_RICH and is_tty():
        console = Console(force_terminal=True, color_system="truecolor", legacy_windows=False)
        with console.status(f"[bold cyan]{message}[/]", spinner="dots"):
            yield
    else:
        print(f"• {message}", flush=True)
        yield


def resolve_cli_prog() -> str:
    """Resolve the active CLI executable name dynamically (e.g. kcx, polysom, lucid-machines)."""
    raw = os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else ""
    stem = raw
    for suffix in (".exe", "-script.py", ".py"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
    if stem.lower() in ("", "__main__", "cli", "python", "python3", "pytest"):
        return "kcx"
    return stem


def render_sessions(items: list[dict], prog: str) -> None:
    import textwrap
    width = _terminal_width()
    render_banner("Conversations", badge=str(len(items)))
    for item in items:
        count = item["turns"]
        suffix = f"  /  {count} turn" + ("" if count == 1 else "s")
        title = textwrap.shorten(str(item["title"]), width=width - len(suffix), placeholder="...")
        print(title + suffix)
        print(textwrap.fill(str(item["id"]), width=width, initial_indent="  ", subsequent_indent="  "))
    print()
    print(textwrap.fill(f"Continue: {prog} chat --resume <ID>", width))


# Mirrors the top-level parser; the contract test catches missing commands.
COMMAND_GROUPS = {
    "Chat and inference": {
        "chat": "Start or resume a conversation",
        "sessions": "Search Polysom chat history",
        "infer": "Generate a single reply",
        "scan": "Find local models and runtimes",
        "models": "Browse architecture presets",
        "transmute": "Adapt model weights for Triune",
    },
    "Studio and workspace": {
        "studio": "Open Polysom Studio",
        "serve": "Start the API and web interface",
        "agent": "Run a workspace agent",
        "workspace": "Search files, Git and the index",
        "skills": "Manage agent skills",
        "auth": "Manage provider credentials",
    },
    "Training and evaluation": {
        "train": "Pretrain a model",
        "finetune": "Fine-tune with LoRA or QLoRA",
        "eval": "Evaluate a checkpoint",
        "checkpoint": "Inspect or export saved weights",
        "adapter": "Merge or export adapters",
        "tokenizer": "Train a BPE tokenizer",
        "export": "Convert model formats",
    },
    "Hardware and setup": {
        "doctor": "Diagnose the environment",
        "gpucheck": "Check CUDA and GPU memory",
        "plan-memory": "Estimate VRAM and RAM needs",
        "benchmark": "Measure runtime performance",
        "profile": "Inspect step time and memory",
        "config": "Validate model configuration",
        "cache-nvfp4": "Prepare an NVFP4 disk cache",
        "install": "Set up the environment",
        "build-native": "Build desktop installers",
    },
}


def render_help_overview(prog: str | None = None, query: str = "") -> None:
    """A searchable, width-aware command index, including for plain terminals."""
    import textwrap

    from lucid_machines import __version__

    prog = prog or resolve_cli_prog()
    width = _terminal_width()
    color = is_tty() and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"

    def accent(text: str, code: str = "1") -> str:
        return f"\033[{code}m{text}\033[0m" if color else text

    def paragraph(text: str) -> None:
        print(textwrap.fill(text, width=width, break_on_hyphens=False))

    print(accent("KCX", "1;36") + f"  /  Lucid Machines  {__version__}")
    terms = query.lower().split()
    if not terms:
        paragraph(f"Open Studio: {prog} studio    Find a chat: {prog} sessions")
    found = False
    for group, commands in COMMAND_GROUPS.items():
        matches = [(name, desc) for name, desc in commands.items()
                   if all(term in f"{group} {name} {desc}".lower() for term in terms)]
        if not matches:
            continue
        found = True
        print("\n" + accent(group))
        columns = 2 if width >= 102 + 2 * len(prog) and not terms else 1
        cell = width // columns
        for i in range(0, len(matches), columns):
            parts = []
            for name, desc in matches[i:i + columns]:
                prefix = f"  {prog} {name:<14}"
                if len(prefix) + 14 > cell:
                    paragraph(f"{prog} {name}")
                    print(textwrap.fill(desc, width=width, initial_indent="  ", subsequent_indent="  "))
                    continue
                wrapped = textwrap.wrap(desc, width=cell - len(prefix), break_on_hyphens=False)
                body = ("\n" + " " * len(prefix)).join(wrapped)
                parts.append(accent(prefix, "36") + body + " " * max(0, cell - len(prefix) - len(body)))
            if parts:
                print("".join(parts).rstrip())
    if not found:
        paragraph(f"No matching commands. Run {prog} --help to see all commands.")
    print()
    paragraph(f"Usage: {prog} <command> --help    Search: {prog} help <words>")

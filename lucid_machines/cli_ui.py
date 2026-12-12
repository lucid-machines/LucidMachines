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
    if not is_tty():
        try:
            cols = shutil.get_terminal_size(fallback=(140, 30)).columns
            return max(140, int(cols))
        except Exception:
            return 140
    try:
        cols = shutil.get_terminal_size(fallback=(104, 30)).columns
        return max(72, min(140, int(cols)))
    except Exception:
        return 104


def _make_render_console(width: int | None = None, capture: bool = True) -> tuple[Any, io.StringIO]:
    buf = io.StringIO()
    tty = is_tty()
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
    """Display a sleek compact Lucid Machines header panel."""
    if not HAS_RICH:
        badge_part = f"  [{badge}]" if badge else ""
        sub_part = f" — {subtitle}" if subtitle else ""
        print(f"\n// {title}{badge_part}{sub_part}")
        return

    grid = Table.grid(expand=True)
    grid.add_column(justify="left", ratio=3)
    grid.add_column(justify="right", ratio=1)

    left = Text()
    left.append("/// ", style=f"bold {_POLYSOM_TERRACOTTA}")
    left.append(title, style="bold white")
    if subtitle:
        left.append(f"  |  {subtitle}", style="dim")

    right = Text(f"[{badge}]" if badge else "", style=f"bold {_POLYSOM_AMBER}")
    grid.add_row(left, right)

    emit_renderable(
        Panel(
            grid,
            box=box.ROUNDED,
            border_style=_POLYSOM_TERRACOTTA,
            padding=(0, 2),
        )
    )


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
    top.append(ws_name, style="bold white")
    if git_tag:
        top.append(git_tag, style="cyan")
    if idx_tag:
        top.append(idx_tag, style=_POLYSOM_TERRACOTTA)
    top.append("   |   ", style="dim")
    top.append("MODEL ", style="bold dim")
    top.append(model_str, style="bold green" if model else "yellow")

    bottom = Text()
    bottom.append("LOOP ", style="bold dim")
    bottom.append(f"{mode.upper()} ({autonomy})", style="white")
    bottom.append("   |   ", style="dim")
    bottom.append("COGNITION ", style="bold dim")
    bottom.append(f"{persona} / {str(depth).upper()}", style="magenta")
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
    grid.add_column(style="bold dim", no_wrap=True)
    grid.add_column(style="white", overflow="fold")
    for key, val in rows_list:
        grid.add_row(str(key), str(val))

    if footer:
        grid.add_row("", "")
        grid.add_row(Text("Note", style="bold yellow"), Text(footer, style="dim"))

    emit_renderable(
        Panel(
            grid,
            title=f"[bold white]{title}[/]",
            title_align="left",
            box=box.ROUNDED,
            border_style=border_style,
            padding=(0, 2),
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
        title=f"[bold white]{title}[/]",
        title_justify="left",
        box=box.ROUNDED,
        border_style=border_style,
        header_style="bold #f59e0b",
        caption=f"[dim]{caption}[/]" if caption else None,
        caption_justify="left",
        show_lines=False,
        pad_edge=True,
    )
    for col_name, col_justify, col_style in columns:
        table.add_column(col_name, justify=col_justify, style=col_style)

    for r in rows:
        table.add_row(*(str(c) for c in r))

    emit_renderable(table)


def render_notice(message: str, level: str = "info") -> None:
    """Print a styled status line (info / success / warn / error)."""
    icons = {"info": "•", "success": "✓", "warn": "!", "error": "✗"}
    styles = {"info": "cyan", "success": "bold green", "warn": "bold yellow", "error": "bold red"}
    icon = icons.get(level, "•")
    if not HAS_RICH:
        print(f"{icon} {message}")
        return
    style = styles.get(level, "white")
    emit_renderable(Text.from_markup(f"[{style}]{icon}[/] {message}"))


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


def render_help_overview(prog: str | None = None) -> None:
    """Render the grouped flagship CLI command dashboard."""
    cmd_prog = prog or resolve_cli_prog()
    render_banner(
        "POLYSOM KCX · LUCID MACHINES CLI",
        subtitle="Triune 3-Tier Adaptive MoE + Weight Transmutation & Local Runtime Engine",
        badge="v1.0.0",
    )

    groups: list[tuple[str, list[tuple[str, str]]]] = [
        (
            "Inference & Local Models",
            [
                (
                    "agent",
                    "Self-learning cognitive agent harness (adaptive personas, skills, memory, --workspace, --mode)",
                ),
                ("chat", "Interactive terminal chat (supports checkpoints, HF, NVFP4, --transmute, or ollama:tag)"),
                ("sessions", "Find a Polysom conversation to resume with chat --resume <ID>"),
                ("infer", "Single-turn streaming generation with Reflex / Limbic / Cortex telemetry"),
                ("scan", "Scan PC for Ollama (live status), Hugging Face, vLLM, Hermes, LM Studio & checkpoints"),
                ("transmute", "Convert HF/SafeTensors into 3-Tier Triune (early-exit heads or native surgical KL)"),
            ],
        ),
        (
            "Polysom Studio, API & Workspace",
            [
                ("studio", "Launch Polysom Studio native desktop / browser workspace"),
                ("serve", "Start the embedded FastAPI + OpenAI-compatible server"),
                ("workspace", "Status, tree, read, search, diff, git, run, and Merkle-AST context index"),
                ("skills", "List, inspect, create, or delete workspace SKILL.md procedural skills"),
                ("auth", "Inspect, configure, and test BYOK API keys via OS secure keyring"),
            ],
        ),
        (
            "Training, Evaluation & Weights",
            [
                ("finetune", "LoRA / 4-bit NVFP4 QLoRA & layer-streamed fine-tuning"),
                ("train", "Run full pre-training or distributed training scripts"),
                ("eval", "Evaluate a checkpoint on a validation dataset and optional sample prompt"),
                ("adapter", "List, merge, or export LoRA/QLoRA adapters"),
                ("checkpoint", "Inspect and export local .pt training checkpoints"),
                ("export", "Export checkpoints directly to SafeTensors, ONNX, or HF"),
                ("tokenizer", "Build or train a domain BPE tokenizer"),
            ],
        ),
        (
            "Zoo, Configs & Diagnostics",
            [
                ("models", "List canonical Triune & Junkie Model Zoo presets with active params"),
                ("config", "List, inspect, and validate model configs and session state"),
                ("doctor", "Full diagnostic dashboard (CUDA, C/AVX2 engine, Ollama, session state)"),
                ("gpucheck", "CUDA device, compute capability, VRAM, and PyTorch check"),
                ("plan-memory", "Estimate VRAM/RAM & NVFP4 disk-stream budget for Triune/Junkie or HF models"),
                ("cache-nvfp4", "Pack HF SafeTensors shards into an NVMe NVFP4 stream cache (~0.625 B/param)"),
                ("benchmark", "Benchmark kernel, optimizer, streaming, context, or inference latency"),
                ("profile", "Profile step compute & memory breakdowns"),
                ("install", "Run environment setup or native installer wizard"),
                ("build-native", "Package desktop installers for Windows, Linux, or macOS"),
            ],
        ),
    ]

    if not HAS_RICH:
        for grp_title, cmds in groups:
            print(f"\n[{grp_title}]")
            for cmd, desc in cmds:
                print(f"  {cmd:<14} {desc}")
        print("\nExamples:")
        print(f"  {cmd_prog} scan")
        print(f"  {cmd_prog} chat --model ollama:gemma3:4b")
        print(f'  {cmd_prog} transmute --model Qwen/Qwen2.5-1.5B-Instruct --prompt "Hello!"')
        print(f"  {cmd_prog} studio\n")
        return

    for grp_title, cmds in groups:
        render_table(
            grp_title,
            columns=[
                ("Command", "left", "bold cyan"),
                ("Description", "left", "white"),
            ],
            rows=[[f"{cmd_prog} {cmd}", desc] for cmd, desc in cmds],
            border_style="bright_black",
        )

    examples = [
        ("Scan local runtimes", f"{cmd_prog} scan"),
        ("Chat with live Ollama", f"{cmd_prog} chat --model ollama:gemma3:4b"),
        ("Zero-loss 3-tier transmute", f"{cmd_prog} transmute --model <hf_dir_or_repo> --mode early-exit"),
        ("Run diagnostics", f"{cmd_prog} doctor"),
        ("Launch desktop IDE", f"{cmd_prog} studio"),
    ]
    render_kv_panel(
        "Quickstart Examples",
        examples,
        border_style="cyan",
        footer=f"Run `{cmd_prog} <command> --help` for detailed flags on any subcommand.",
    )

import re
from pathlib import Path

import pytest

from lucid_machines import cli_ui as ui


@pytest.mark.parametrize("width", [32, 48, 64, 80, 108, 140])
def test_terminal_index(monkeypatch, capsys, width):
    monkeypatch.setattr(ui, "is_tty", lambda: True)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("COLUMNS", str(width))
    ui.render_help_overview("kcx")
    output = re.sub(r"\033\[[0-9;]*m", "", capsys.readouterr().out)
    assert "(o)" not in output
    assert max(map(len, output.splitlines())) <= width
    for commands in ui.COMMAND_GROUPS.values():
        for command in commands:
            assert f"kcx {command}" in output


def test_no_color_and_optional_measurements(monkeypatch, capsys):
    monkeypatch.setattr(ui, "is_tty", lambda: True)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLUMNS", "32")
    with ui.status_spinner("Loading [checkpoint]"):
        print(ui.input_prompt("you", "You: "))
    ui.render_telemetry_bar("REFLEX", tok_sec=12.5, ttft_ms=0, tokens=8)
    output = capsys.readouterr().out
    assert "\x1b" not in output and "VRAM" not in output
    assert "[REFLEX]" in output and "TTFT 0.0ms" in output
    assert max(map(len, output.splitlines())) <= 32


def test_interactive_launcher_routes_once(monkeypatch, tmp_path):
    from lucid_machines import launcher
    from scripts import chat

    monkeypatch.chdir(tmp_path)
    inputs = iter(["/model ollama:demo", "hello", "/resume session-1", "/exit"])
    monkeypatch.setattr(launcher, "command_reader", lambda commands, **kwargs: lambda: next(inputs))
    calls = []
    monkeypatch.setattr(chat, "main", lambda options, initial_prompt: calls.append((options, initial_prompt)))
    launcher.launch()
    assert calls == [
        (["--model", "ollama:demo"], "hello"),
        (["--model", "ollama:demo", "--resume", "session-1"], None),
    ]


@pytest.mark.parametrize("location", ["home", "project", "empty"])
def test_home_discovery_and_draft(monkeypatch, tmp_path, location):
    from lucid_machines import launcher
    from scripts import chat

    home = tmp_path / "home"
    home.mkdir()
    repo = tmp_path / "checkout"
    (repo / "checkpoints").mkdir(parents=True)
    for file in ("pyproject.toml", "triune_tokenizer.json", "checkpoints/latest.pt"):
        (repo / file).touch()
    monkeypatch.setattr(launcher, "__file__", str(repo / "lucid_machines/launcher.py"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    start = home if location == "home" else tmp_path
    if location == "project":
        (start / "checkpoints").mkdir()
        (start / "checkpoints/best.pt").touch()
    monkeypatch.chdir(start)
    inputs = iter(["yo", "/model ollama:demo", "/send", "/send", "/exit"])
    monkeypatch.setattr(launcher, "command_reader", lambda *a, **kw: lambda: next(inputs))
    calls = []
    monkeypatch.setattr(chat, "main", lambda options, initial_prompt: calls.append((Path.cwd(), options, initial_prompt)))
    launcher.launch()
    assert calls == [(repo if location == "home" else start,
                      ["--model", "ollama:demo"] if location == "empty" else [], "yo")]
    assert Path.cwd() == start


@pytest.mark.parametrize("width,height", [(32, 12), (79, 24), (80, 24), (120, 30)])
def test_cover_fits_terminal(width, height):
    from prompt_toolkit.utils import get_cwidth
    from lucid_machines.terminal_cover import cover

    frames = []
    for cursor in (0, 8, 75):
        frame = cover(width, height, "project/" * 40, None, cursor)
        lines = "".join(s for _, s in frame).splitlines()
        assert max(map(get_cwidth, lines)) < width
        assert len(lines) < height
        assert "/open" in "".join(lines)
        frames.append(frame)
    if width >= 79:
        assert frames[0] != frames[1] != frames[2]

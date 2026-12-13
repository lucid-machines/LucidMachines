import json
import sys

import pytest

from lucid_machines import cli
from lucid_machines.chat_store import read_sessions


def test_command_index_coverage_and_width(monkeypatch, capsys):
    from lucid_machines import __version__, cli_ui

    commands = {name for group in cli_ui.COMMAND_GROUPS.values() for name in group}
    choices = cli.build_cli_parser()._subparsers._group_actions[0].choices
    assert {choices[name] for name in commands} == set(choices.values())
    for width in (36, 72, 110, 140):
        monkeypatch.setenv("COLUMNS", str(width))
        cli_ui.render_help_overview("kcx")
        output = capsys.readouterr().out
        assert __version__ in output and "kcx workspace" in output
        assert max(map(len, output.splitlines())) <= width
        assert "\x1b" not in output
    cli_ui.render_help_overview("polysom", "gpu")
    output = capsys.readouterr().out
    assert "polysom gpucheck" in output and "polysom chat" not in output


def test_search_newest_first_with_mixed_timestamps(tmp_path, monkeypatch, capsys):
    from lucid_machines.chat_store import write_sessions

    rows = [
        {"id": "old", "title": "Experiment", "updated_at": 1700000000},
        {"id": "new", "updated_at": "2026-01-01T12:00:00Z", "messages": [{"text": "EXPERIMENT notes"}]},
        {"id": "unrelated", "updated_at": "2026-02-01T12:00:00Z"},
    ]
    write_sessions(cli._chat_sessions_file(tmp_path), rows)
    monkeypatch.setattr(sys, "argv", ["kcx", "sessions", "experiment", "--limit", "1", "--workspace", str(tmp_path), "--json"])
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result == {"sessions": [{"id": "new", "title": "new", "turns": 1}]}


def test_studio_kcx_roundtrip(tmp_path, monkeypatch, capsys):
    path = cli._chat_sessions_file(tmp_path)
    path.parent.mkdir()
    welcome = {"sender": "Polysom Studio", "text": "Welcome", "isAssistant": True}
    question = {"sender": "User", "text": "first"}
    answer = {"sender": "Model", "text": "second", "isAssistant": True, "telemetry": {"route": "REFLEX"}}
    other = {"id": "other", "messages": []}
    path.write_text(json.dumps([other, {"id": "demo", "messages": [welcome, question, answer], "title": "Custom"}]))
    history = cli._load_chat_session_messages(tmp_path, "demo")
    assert history == [{"role": "user", "content": "first"}, {"role": "assistant", "content": "second"}]
    history.append({"role": "user", "content": "third"})
    cli._save_chat_session_messages(tmp_path, "demo", "model", history)
    current, untouched = read_sessions(path)
    assert untouched == other
    assert current["title"] == "Custom"
    assert current["messages"][:3] == [welcome, question, answer]
    monkeypatch.setattr(sys, "argv", ["kcx", "sessions", "--workspace", str(tmp_path), "--json"])
    cli.main()
    assert json.loads(capsys.readouterr().out)["sessions"][0] == {"id": "demo", "title": "Custom", "turns": 2}


def test_legacy_and_invalid_history(tmp_path):
    path = cli._chat_sessions_file(tmp_path)
    path.parent.mkdir()
    row = {"messages": [{"role": "user", "content": "old"}]}
    path.write_text(json.dumps({"sessions": {"old": row}}))
    assert cli._load_chat_session_messages(tmp_path, "old") == row["messages"]
    with pytest.raises(ValueError, match="already exists"):
        cli._load_chat_session_messages(tmp_path, None, new_id="old")
    with pytest.raises(ValueError, match="changed"):
        cli._save_chat_session_messages(tmp_path, "old", "test", [])
    with pytest.raises(ValueError, match="not found"):
        cli._load_chat_session_messages(tmp_path, "absent")
    for bad in ("{", "null", "[42]"):
        path.write_text(bad)
        with pytest.raises(ValueError):
            cli._save_chat_session_messages(tmp_path, "new", "test", [])
        assert path.read_text() == bad

"""Tests for Polysom Studio workflow fixes, tool-call hardening, provider normalization, and HITL checkpoints."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient


def _parse_sse_events(raw_text: str) -> list[dict]:
    events: list[dict] = []
    for line in raw_text.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            payload = line[len("data:") :].strip()
            if payload and payload != "[DONE]":
                events.append(json.loads(payload))
    return events


class TestToolParsingAndResilience(unittest.TestCase):
    def test_think_tags_tool_call_xml_nested_braces_and_flat_args(self) -> None:
        from lucid_machines.agents.engine import _parse_model_turn

        # 1. <think> containing phantom JSON must be stripped; <tool_call> tag extracted cleanly
        raw_think = (
            '<think>Let me consider {"action": "delete_file", "arguments": {"path": "x.py"}} first.</think>\n'
            '<tool_call>{"name": "read_file", "parameters": {"path": "app.py", "start": 1}}</tool_call>'
        )
        thought, calls, ans = _parse_model_turn({"content": raw_think})
        self.assertIsNone(ans)
        self.assertIn("delete_file", thought)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "read_file")
        self.assertEqual(calls[0]["arguments"]["path"], "app.py")

        # 2. Nested-dict trap: unescaped newline inside "content" with inner {} dict must still repair outer action
        broken_outer = (
            '{"thought": "write dict", "action": "write_file", "arguments": {"path": "d.py", '
            '"content": "cfg = {\'a\': 1}\nprint(cfg)"}}'
        )
        _, calls_nested, ans_nested = _parse_model_turn({"content": broken_outer})
        self.assertIsNone(ans_nested)
        self.assertEqual(calls_nested[0]["name"], "write_file")
        self.assertEqual(calls_nested[0]["arguments"]["path"], "d.py")
        self.assertIn("print(cfg)", calls_nested[0]["arguments"]["content"])

        # 3. Flattened top-level arguments without nested "arguments" wrapper
        flat_call = '{"thought": "check", "action": "read_file", "path": "README.md", "start_line": 1}'
        _, calls_flat, _ = _parse_model_turn({"content": flat_call})
        self.assertEqual(calls_flat[0]["name"], "read_file")
        self.assertEqual(calls_flat[0]["arguments"]["path"], "README.md")
        self.assertEqual(calls_flat[0]["arguments"]["start_line"], 1)

    def test_tool_aliases_edit_resilience_and_search_regex_fallback(self) -> None:
        from lucid_machines.agents import AgentHarness

        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            store = ws / ".store"
            harness = AgentHarness(
                workspace=ws,
                store_dir=store,
                allow_writes=True,
                completion_fn=lambda *_, **__: {"content": "ok"},
            )
            # write_file with "file_content" alias
            w_res = harness.tools.execute(
                "write_file",
                {"file_path": "mod.py", "file_content": "def calc(x):\r\n    return x + 1\r\n"},
            )
            self.assertTrue(w_res["ok"], w_res)

            # edit_file with old_content/new_content aliases and LF vs CRLF / whitespace normalization
            e_res = harness.tools.execute(
                "edit_file",
                {
                    "path": "mod.py",
                    "old_content": "def calc(x):\nreturn x + 1",
                    "new_content": "def calc(x):\n    return x + 2",
                },
            )
            self.assertTrue(e_res["ok"], e_res)
            self.assertIn("return x + 2", (ws / "mod.py").read_text(encoding="utf-8"))

            # search_code with invalid regex chars falls back to literal match without crashing
            s_res = harness.tools.execute("search_code", {"pattern": "calc(x", "directory": "."})
            self.assertTrue(s_res["ok"], s_res)
            self.assertTrue(any("mod.py" in hit for hit in s_res["result"]))


class TestProviderNormalization(unittest.TestCase):
    def test_anthropic_and_gemini_message_and_schema_normalization(self) -> None:
        from lucid_machines.agents.providers import ProviderManager

        pm = ProviderManager.__new__(ProviderManager)
        pm.providers = {}
        pm.register_provider("anthropic", api_key="sk-ant-test")
        pm.register_provider("gemini", api_key="gm-test")

        msgs = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "Goal"},
            {"role": "assistant", "content": "Call tool"},
            {"role": "tool", "content": "Obs 1"},
            {"role": "user", "content": "Reflection"},
        ]

        captured: dict = {}

        class _FakeResp:
            def __init__(self, obj: dict) -> None:
                self._raw = json.dumps(obj).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_urlopen(req, timeout=120):
            captured["anthropic_body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp({"content": [{"type": "text", "text": "ok"}]})

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            pm._call_anthropic("claude-3-5-sonnet-latest", msgs)

        ant_roles = [m["role"] for m in captured["anthropic_body"]["messages"]]
        self.assertEqual(ant_roles, ["user", "assistant", "user"])
        self.assertIn("Obs 1", captured["anthropic_body"]["messages"][2]["content"])
        self.assertIn("Reflection", captured["anthropic_body"]["messages"][2]["content"])

        def _fake_post(url, payload, headers=None, timeout=120):
            captured["gemini_body"] = payload
            return {"candidates": [{"content": {"parts": [{"text": "gemini ok"}]}}]}

        empty_param_tools = [
            {"type": "function", "function": {"name": "git_status", "description": "git", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "read_file", "description": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
        ]
        with patch.object(pm, "_post_json", side_effect=_fake_post):
            pm._call_gemini("gemini-2.5-flash", msgs, tools=empty_param_tools)

        gm_body = captured["gemini_body"]
        self.assertIn("systemInstruction", gm_body)
        self.assertEqual([c["role"] for c in gm_body["contents"]], ["user", "model", "user"])
        decls = gm_body["tools"][0]["functionDeclarations"]
        self.assertNotIn("parameters", decls[0])
        self.assertIn("parameters", decls[1])


class TestWorkflowSessionsFollowupsAndDagTemplates(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from lucid_machines.api.server import create_app

        cls.repo_root = Path(__file__).resolve().parents[1]
        cls.app = create_app()
        cls.client = TestClient(cls.app, client=("127.0.0.1", 43210))

    def test_session_history_live_steering_plan_approval_and_continuation(self) -> None:
        from lucid_machines.api.workspace_routes import workspace_manager

        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir).resolve()
            (ws / "notes.txt").write_text("alpha\n", encoding="utf-8")
            orig_root = workspace_manager.root
            self.client.post("/v1/workspace/open", json={"path": str(ws)})
            try:
                # 1. Persistent session_id across two runs
                sid = "sess-test-persist"
                seen_prompts: list[str] = []

                def _fake_chat(model_ref, messages, **kwargs):
                    seen_prompts.append(json.dumps(messages))
                    return {"content": json.dumps({"thought": "done", "action": "final", "answer": f"Reply #{len(seen_prompts)}"})}

                with patch("lucid_machines.agents.providers.ProviderManager.complete_chat", side_effect=_fake_chat):
                    r1 = self.client.post(
                        "/v1/agents/loop/stream",
                        json={"goal": "First task alpha", "mode": "react", "model": "ollama:gemma3:4b", "session_id": sid},
                    )
                    self.assertEqual(r1.status_code, 200)
                    e1 = _parse_sse_events(r1.text)
                    self.assertEqual(e1[-1]["type"], "done")
                    self.assertIn("suggested_followups", e1[-1])

                    r2 = self.client.post(
                        "/v1/agents/loop/stream",
                        json={"goal": "Follow up on alpha", "mode": "react", "model": "ollama:gemma3:4b", "session_id": sid},
                    )
                    self.assertEqual(r2.status_code, 200)
                    self.assertIn("First task alpha", seen_prompts[-1])
                    self.assertIn("Reply #1", seen_prompts[-1])

                sess_get = self.client.get(f"/v1/agents/loop/session/{sid}")
                self.assertEqual(len(sess_get.json()["messages"]), 4)
                self.client.delete(f"/v1/agents/loop/session/{sid}")
                self.assertEqual(self.client.get(f"/v1/agents/loop/session/{sid}").json()["messages"], [])

                # 2. Interactive PEV plan_approval + step continuation + live steering
                from lucid_machines.agents import AgentHarness
                from lucid_machines.agents.loops import AgentLoopManager, run_agent_loop

                mgr = AgentLoopManager(workspace=ws)
                events: list[dict] = []
                turn_idx = {"n": 0}
                steering_seen: list[str] = []
                rid = "loop-hitl-test"
                mgr.register_run(rid, "pev", "Interactive PEV")

                def _interactive_completion(messages, **_kw):
                    turn_idx["n"] += 1
                    joined = "\n".join(str(m.get("content") or "") for m in messages)
                    if "pivot to notes.txt" in joined:
                        steering_seen.append("yes")
                    if turn_idx["n"] == 1:
                        return {"content": "1. Check workspace\n2. Finish"}
                    if turn_idx["n"] == 2:
                        mgr.inject_followup(rid, "pivot to notes.txt")
                        return {"content": json.dumps({"thought": "step1", "action": "list_dir", "arguments": {"path": "."}})}
                    if turn_idx["n"] == 3:
                        return {"content": json.dumps({"thought": "step2", "action": "read_file", "arguments": {"path": "notes.txt"}})}
                    return {"content": json.dumps({"thought": "done", "action": "final", "answer": "Extended & steered cleanly"})}

                harness = AgentHarness(workspace=ws, store_dir=ws / ".store", completion_fn=_interactive_completion)

                def _emit_hitl(ev: dict) -> None:
                    events.append(ev)
                    if ev.get("type") == "approval_required":
                        kind = ev.get("kind")
                        aid = ev["action_id"]
                        if kind == "plan_approval":
                            threading.Thread(
                                target=lambda: (time.sleep(0.02), mgr.approvals.resolve(aid, approved=True, reason="Approve Plan")),
                                daemon=True,
                            ).start()
                        elif kind == "continuation":
                            threading.Thread(
                                target=lambda: (time.sleep(0.02), mgr.approvals.resolve(aid, approved=True, reason="Continue (+8 steps)")),
                                daemon=True,
                            ).start()

                res = run_agent_loop(
                    harness=harness,
                    goal="Interactive PEV",
                    mode="pev",
                    autonomy="supervised",
                    max_steps=1,
                    run_id=rid,
                    emit=_emit_hitl,
                    approval_manager=mgr.approvals,
                    interactive_checkpoints=True,
                    followup_drain=lambda: mgr.drain_followups(rid),
                )
                self.assertEqual(res["answer"], "Extended & steered cleanly")
                self.assertTrue(any(e.get("type") == "approval_required" and e.get("kind") == "plan_approval" for e in events))
                self.assertTrue(any(e.get("type") == "approval_required" and e.get("kind") == "continuation" for e in events))
                self.assertTrue(any(e.get("type") == "user_followup" for e in events))
                self.assertTrue(steering_seen)
            finally:
                self.client.post("/v1/workspace/open", json={"path": str(orig_root)})

    def test_studio_agent_workflow_templates_pass_dag_validation(self) -> None:
        from lucid_machines.execution.dag import DAGParser

        app_js = (self.repo_root / "studio" / "src" / "app.js").read_text(encoding="utf-8")
        m = re.search(r"const AGENT_WORKFLOW_TEMPLATES = (\{[\s\S]*?\n  \});", app_js)
        self.assertIsNotNone(m, "Could not locate AGENT_WORKFLOW_TEMPLATES in studio/src/app.js")

        node_script = (
            "const templates = " + m.group(1) + ";\n"
            "console.log(JSON.stringify(templates));\n"
        )
        proc = subprocess.run(
            ["node", "-e", node_script],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        templates = json.loads(proc.stdout)
        self.assertEqual(set(templates.keys()), {"train_monitor_eval", "code_pytest_diff", "dual_model_arena"})
        for tpl_id, tpl in templates.items():
            parsed = DAGParser.parse({"nodes": tpl["nodes"], "edges": tpl["edges"]})
            self.assertEqual(len(parsed["execution_order"]), len(tpl["nodes"]), f"Template {tpl_id} failed parse")


if __name__ == "__main__":
    unittest.main()

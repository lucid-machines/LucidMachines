"""Regression tests for Studio Inference/Workspace overhaul, Merkle-AST context index, agent fixes, and kcx CLI parity."""

from __future__ import annotations

import inspect
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch


class TestMerkleAstWorkspaceContextIndex(unittest.TestCase):
    def test_merkle_tree_cache_hits_ast_query_and_protected_exclusions(self) -> None:
        from lucid_machines.agents.context_index import WorkspaceContextIndex

        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir) / "proj"
            ws.mkdir(parents=True)
            store = Path(tmpdir) / "store"
            (ws / "checkpoints").mkdir()
            (ws / "checkpoints" / "secret.txt").write_text("do_not_index_secret_checkpoint", encoding="utf-8")
            (ws / ".env").write_text("SECRET_KEY=super_secret_value", encoding="utf-8")
            (ws / "engine.py").write_text(
                '"""Core routing engine."""\n\ndef handleWorkspaceAgentLoop(user_goal: str, max_steps: int = 8) -> dict:\n    return {"goal": user_goal, "steps": max_steps}\n',
                encoding="utf-8",
            )
            (ws / "ui.js").write_text(
                "import { helperFn } from './engine.py';\nexport function renderAgentPanel(events) {\n  return events.length;\n}\n",
                encoding="utf-8",
            )

            idx = WorkspaceContextIndex(ws, store_dir=store)
            st1 = idx.sync()
            self.assertEqual(st1["file_count"], 2)
            self.assertGreaterEqual(st1["symbol_count"], 2)
            self.assertTrue(st1["root_hash"])

            # Stat gate: second sync has zero updates
            st2 = idx.sync()
            self.assertEqual(st2["root_hash"], st1["root_hash"])
            self.assertEqual(st2["unchanged"], 2)
            self.assertEqual(st2["added"], 0)

            # Content-addressable cache hit on copied file
            (ws / "engine_copy.py").write_text((ws / "engine.py").read_text(encoding="utf-8"), encoding="utf-8")
            st3 = idx.sync()
            self.assertEqual(st3["added"], 1)
            self.assertEqual(st3["cache_hits"], 1)
            self.assertNotEqual(st3["root_hash"], st1["root_hash"])

            # CamelCase / FTS5 / symbol query
            hits = idx.query("workspace agent loop", top_k=5, depth="cortex")
            self.assertTrue(any("engine.py" in h["path"] for h in hits))
            self.assertFalse(any("secret" in h["path"] for h in hits))

            # Merkle-stamped RepoMap excludes protected paths
            rmap = idx.build_repo_map(focus_query="workspace agent")
            self.assertIn("merkle:", rmap)
            self.assertIn("handleWorkspaceAgentLoop", rmap)
            self.assertNotIn("secret.txt", rmap)

            # Single-file refresh invalidation
            (ws / "ui.js").write_text("export function updatedPanel() { return 1; }\n", encoding="utf-8")
            ref = idx.refresh_file("ui.js")
            self.assertNotEqual(ref["root_hash"], st3["root_hash"])


class TestAgentCoreFixesAndLoops(unittest.TestCase):
    def test_tool_arg_normalization_skill_boundaries_and_json_recovery(self) -> None:
        from lucid_machines.agents import AgentHarness
        from lucid_machines.agents.engine import _extract_json_objects, _parse_model_turn
        from lucid_machines.agents.loops import run_agent_loop

        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir) / "ws"
            ws.mkdir()
            (ws / "hello.txt").write_text("alpha=1\n", encoding="utf-8")
            store = Path(tmpdir) / "store"

            harness = AgentHarness(workspace=ws, store_dir=store, allow_writes=True, completion_fn=lambda *_, **__: {"content": "ok"})
            # Alias normalization + extra kwarg tolerance + type coercion
            read_res = harness.tools.execute(
                "read_file",
                {"file_path": "hello.txt", "start": "1", "end": "5", "extra_llm_field": "ignored"},
                memory=harness.memory,
            )
            self.assertTrue(read_res["ok"])
            self.assertIn("alpha=1", read_res["result"]["content"])

            # Instructions-only skill helper should succeed gracefully
            harness.skills.create_skill(
                name="Audit Notes",
                description="Audit workspace files carefully before editing.",
                instructions="1. Read file\n2. Verify contents.",
                triggers=["audit", "to"],
            )
            matched_noise = harness.skills.match_skills("how to bake a cake")
            self.assertEqual(matched_noise, [])
            matched_real = harness.skills.match_skills("Please audit workspace notes")
            self.assertTrue(any(s.slug == "audit-notes" for s in matched_real))

            sk_res = harness.tools.execute("run_skill_helper", {"name_or_slug": "audit-notes"}, memory=harness.memory)
            self.assertTrue(sk_res["ok"])
            self.assertEqual(sk_res["result"]["mode"], "instructions_only")

            # Multi-block + malformed JSON extraction
            objs = _extract_json_objects('```json\n{"thought":"a","action":"list_dir","arguments":{"path":"."}}\n```\n{"thought":"b","action":"final","answer":"ok"}')
            self.assertEqual(len(objs), 2)
            _th, bad_calls, _ans = _parse_model_turn({"content": '{"thought": "cut off", "action": "read_file", "arguments": {'})
            self.assertEqual(bad_calls[0]["name"], "__parse_error__")

            # PEV loop honors allowed_tools & assigns harness.tools
            turns = iter(
                [
                    {"content": "1. List workspace files\n2. Summarize result"},
                    {"content": json.dumps({"thought": "Check files", "action": "list_dir", "arguments": {"path": "."}})},
                    {"content": json.dumps({"thought": "Done", "action": "final", "answer": "Found hello.txt"})},
                ]
            )
            harness.completion_fn = lambda *_, **__: next(turns)
            loop_res = run_agent_loop(
                harness=harness,
                goal="Inspect hello.txt",
                mode="pev",
                allowed_tools=["list_dir", "read_file"],
                max_steps=4,
                emit=lambda _ev: None,
            )
            self.assertEqual(loop_res["answer"], "Found hello.txt")
            self.assertIn("list_dir", harness.tools.names())
            self.assertNotIn("write_file", harness.tools.names())

            # Builtin Windows inspection fallback via shell=False
            from lucid_machines.agents.loops import _run_validated_terminal

            term_res = _run_validated_terminal(ws, "ls .")
            self.assertTrue(term_res["ok"])
            self.assertIn("hello.txt", term_res["stdout"])

            # rebind_workspace updates context_index and tools root
            ws2 = Path(tmpdir) / "ws2"
            ws2.mkdir()
            (ws2 / "other.txt").write_text("beta\n", encoding="utf-8")
            harness.rebind_workspace(ws2)
            self.assertEqual(harness.context_index.workspace, ws2.resolve())
            self.assertIn("other.txt", harness.tools.execute("list_dir", {"path": "."})["result"])


class TestStudioApiAndKcxCliOverhaul(unittest.TestCase):
    def test_chat_completions_tools_skills_index_and_skill_crud(self) -> None:
        from fastapi.testclient import TestClient
        from lucid_machines.api.server import create_app

        client_kwargs = {"client": ("127.0.0.1", 43210)} if "client" in inspect.signature(TestClient).parameters else {}
        client = TestClient(create_app(), **client_kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir) / "studio_ws"
            ws.mkdir()
            (ws / "sample.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

            try:
                open_res = client.post("/v1/workspace/open", json={"path": str(ws)})
                self.assertEqual(open_res.status_code, 200)

                # Index endpoints
                sync_res = client.post("/v1/workspace/index/sync")
                self.assertEqual(sync_res.status_code, 200)
                self.assertTrue(sync_res.json()["ok"])
                self.assertEqual(sync_res.json()["file_count"], 1)

                q_res = client.post("/v1/workspace/index/query", json={"query": "greet", "top_k": 3})
                self.assertEqual(q_res.status_code, 200)
                self.assertTrue(any("sample.py" in h["path"] for h in q_res.json()["hits"]))

                # Skill CRUD endpoints
                sk_post = client.post(
                    "/v1/agents/skills",
                    json={"name": "Sample Skill", "description": "Greeting check", "instructions": "Check sample.py"},
                )
                self.assertEqual(sk_post.status_code, 200)
                self.assertEqual(client.get("/v1/agents/skills/sample-skill").status_code, 200)
                self.assertIn("sample-skill", [s["slug"] for s in client.get("/v1/agents/skills").json()["skills"]])

                # Tool-enabled /v1/chat/completions (non-streaming + streaming)
                turns_nonstream = iter(
                    [
                        {"content": json.dumps({"thought": "Read sample.py", "action": "read_file", "arguments": {"path": "sample.py"}})},
                        {"content": json.dumps({"thought": "Reply", "action": "final", "answer": "greet returns hi"})},
                    ]
                )
                with patch(
                    "lucid_machines.agents.providers.ProviderManager.complete_chat",
                    side_effect=lambda *_, **__: next(turns_nonstream),
                ):
                    chat_res = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "gpt-4o-mini",
                            "messages": [{"role": "user", "content": "What does greet do?"}],
                            "enable_tools": True,
                            "enable_skills": True,
                            "attached_files": ["sample.py"],
                            "stream": False,
                        },
                    )
                self.assertEqual(chat_res.status_code, 200)
                body = chat_res.json()
                self.assertEqual(body["choices"][0]["message"]["content"], "greet returns hi")
                self.assertTrue(len(body.get("tool_events") or []) >= 2)

                turns_stream = iter(
                    [
                        {"content": json.dumps({"thought": "List files", "action": "list_dir", "arguments": {"path": "."}})},
                        {"content": json.dumps({"thought": "Finish", "action": "final", "answer": "Streamed tool answer"})},
                    ]
                )
                with patch(
                    "lucid_machines.agents.providers.ProviderManager.complete_chat",
                    side_effect=lambda *_, **__: next(turns_stream),
                ):
                    s_res = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "gpt-4o-mini",
                            "messages": [{"role": "user", "content": "List workspace files"}],
                            "enable_tools": True,
                            "stream": True,
                        },
                    )
                self.assertEqual(s_res.status_code, 200)
                self.assertIn("triune_event", s_res.text)
                self.assertIn("Streamed tool answer", s_res.text)
                self.assertIn("data: [DONE]", s_res.text)

                self.assertEqual(client.delete("/v1/agents/skills/sample-skill").status_code, 200)
            finally:
                client.post("/v1/workspace/open", json={"path": str(Path(__file__).resolve().parents[1])})

    def test_kcx_cli_skills_auth_workspace_index_agent_and_lazy_torch(self) -> None:
        from lucid_machines.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir) / "cli_ws"
            ws.mkdir()
            (ws / "app.py").write_text("def compute_route(x):\n    return x + 1\n", encoding="utf-8")
            store = Path(tmpdir) / "store"

            def _run_cli(args: list[str]) -> dict:
                buf = io.StringIO()
                with patch.object(sys, "argv", ["kcx", *args]), redirect_stdout(buf):
                    cli_main()
                return json.loads(buf.getvalue())

            # 1. kcx workspace index/context/map/search --json
            idx_data = _run_cli(["workspace", "index", "--path", str(ws), "--sync", "--json"])
            self.assertEqual(idx_data["file_count"], 1)
            ctx_data = _run_cli(["workspace", "context", "compute_route", "--path", str(ws), "--json"])
            self.assertTrue(any("app.py" in h["path"] for h in ctx_data["hits"]))
            search_data = _run_cli(["workspace", "search", "compute_route", "--path", str(ws), "--json"])
            self.assertEqual(search_data["count"], 1)

            # 2. kcx skills CRUD --json
            sk_c = _run_cli(["skills", "create", "Route Helper", "--description", "Check routes", "--workspace", str(ws), "--store-dir", str(store), "--json"])
            self.assertEqual(sk_c["skill"]["slug"], "route-helper")
            sk_l = _run_cli(["skills", "list", "--workspace", str(ws), "--store-dir", str(store), "--json"])
            self.assertTrue(any(s["slug"] == "route-helper" for s in sk_l["skills"]))
            sk_d = _run_cli(["skills", "delete", "route-helper", "--workspace", str(ws), "--store-dir", str(store), "--json"])
            self.assertTrue(sk_d["deleted"])

            # 3. kcx agent --mode pev --output-format json offline deterministic termination
            with patch("lucid_machines.agents.providers.ProviderManager.pick_default_model", return_value=None):
                ag_res = _run_cli(
                    [
                        "agent",
                        "--workspace",
                        str(ws),
                        "--store-dir",
                        str(store),
                        "--mode",
                        "pev",
                        "--allowed-tools",
                        "list_dir,read_file",
                        "--output-format",
                        "json",
                        "-g",
                        "Inspect files in workspace",
                    ]
                )
            self.assertEqual(ag_res["status"], "ok")
            self.assertTrue(ag_res["answer"])

            # 4. Torch-free startup verification for auth status --json
            repo_root = Path(__file__).resolve().parents[1]
            sub = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import json, sys; from lucid_machines.cli import main; sys.argv=['kcx','auth','status','--json']; main(); assert 'torch' not in sys.modules",
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(sub.returncode, 0, msg=sub.stderr)
            self.assertIn('"providers"', sub.stdout)

    def test_ask_user_interactive_and_non_interactive(self) -> None:
        from lucid_machines.agents.engine import AgentHarness
        from lucid_machines.agents.loops import ApprovalGateManager, run_agent_loop

        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            store = ws / ".store"
            mgr = ApprovalGateManager()
            events: list[dict] = []

            turns = iter(
                [
                    {
                        "content": json.dumps(
                            {
                                "thought": "Need count",
                                "action": "ask_user",
                                "arguments": {"question": "How many tracks?", "options": ["3", "5"]},
                            }
                        )
                    },
                    {"content": json.dumps({"thought": "Got answer", "action": "final", "answer": "Will download 5."})},
                ]
            )
            harness = AgentHarness(
                workspace=ws,
                store_dir=store,
                completion_fn=lambda *_, **__: next(turns),
            )

            def _emit(ev: dict) -> None:
                events.append(ev)
                if ev.get("type") == "approval_required" and ev.get("kind") == "question":
                    mgr.resolve(ev["action_id"], approved=True, reason="5")

            res = run_agent_loop(
                harness=harness,
                goal="Download songs script",
                mode="react",
                autonomy="supervised",
                emit=_emit,
                approval_manager=mgr,
            )
            self.assertEqual(res["answer"], "Will download 5.")
            self.assertTrue(any(e.get("type") == "approval_required" and e.get("kind") == "question" for e in events))

            # Non-interactive autonomous fallback should execute without error
            turns_auto = iter(
                [
                    {"content": json.dumps({"thought": "Ask", "action": "ask_user", "arguments": {"question": "Count?"}})},
                    {"content": json.dumps({"thought": "Done", "action": "final", "answer": "Used defaults"})},
                ]
            )
            res_auto = run_agent_loop(
                harness=AgentHarness(workspace=ws, store_dir=store, completion_fn=lambda *_, **__: next(turns_auto)),
                goal="Download songs script",
                mode="react",
                autonomy="autonomous_sandbox",
                emit=lambda _ev: None,
            )
            self.assertEqual(res_auto["answer"], "Used defaults")

    def test_json_repair_double_escaped_and_truncated(self) -> None:
        from lucid_machines.agents.engine import _parse_model_turn

        double_escaped = r'{\"thought\": \"Write script\", \"action\": \"write_file\", \"arguments\": {\"path\": \"dl.py\", \"content\": \"print(1)\"}}'
        thought1, calls1, ans1 = _parse_model_turn({"content": double_escaped})
        self.assertIsNone(ans1)
        self.assertEqual(calls1[0]["name"], "write_file")
        self.assertEqual(calls1[0]["arguments"]["path"], "dl.py")

        truncated = '{"thought": "Save file", "action": "write_file", "arguments": {"path": "a.py", "content": "x=1",}'
        _, calls2, ans2 = _parse_model_turn({"content": truncated})
        self.assertIsNone(ans2)
        self.assertEqual(calls2[0]["name"], "write_file")
        self.assertEqual(calls2[0]["arguments"]["path"], "a.py")

    def test_parse_error_does_not_spam_tool_cards_or_loop(self) -> None:
        from lucid_machines.agents.engine import AgentHarness
        from lucid_machines.agents.loops import run_agent_loop

        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            events: list[dict] = []
            # Unrecoverable truncated action key string
            bad_json = '{"thought": "oops", "action": '
            harness = AgentHarness(
                workspace=ws,
                store_dir=ws / ".store",
                completion_fn=lambda *_, **__: {"content": bad_json},
            )
            res = run_agent_loop(
                harness=harness,
                goal="Write hello.py",
                mode="react",
                autonomy="autonomous_sandbox",
                max_steps=6,
                emit=events.append,
            )
            self.assertFalse(any(e.get("type") == "tool_call" and e.get("tool") == "__parse_error__" for e in events))
            reflections = [e for e in events if e.get("type") == "reflection" and e.get("reason") == "json_format_retry"]
            self.assertEqual(len(reflections), 2)
            self.assertIn("Stopped after 2 malformed tool JSON responses", res["answer"])

    def test_workspace_coding_loop_omits_create_skill_noise(self) -> None:
        from lucid_machines.agents.engine import AgentHarness
        from lucid_machines.agents.loops import run_agent_loop

        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            harness = AgentHarness(
                workspace=ws,
                store_dir=ws / ".store",
                completion_fn=lambda *_, **__: {"content": json.dumps({"action": "final", "answer": "ok"})},
            )
            run_agent_loop(
                harness=harness,
                goal="Create a python script to download songs",
                mode="react",
                autonomy="autonomous_sandbox",
                emit=lambda _e: None,
            )
            self.assertNotIn("create_skill", harness.tools.names())
            self.assertIn("write_file", harness.tools.names())
            self.assertIn("ask_user", harness.tools.names())

    def test_local_pt_completion_budget(self) -> None:
        from pathlib import Path as _P

        routes_src = (_P(__file__).resolve().parents[1] / "lucid_machines" / "api" / "routes.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("default_max = 384 if is_cpu else 1024", routes_src)

    def test_model_scanner_bounded_walk_and_gguf_cache(self) -> None:
        import struct
        from lucid_machines.runtime.model_scanner import _GGUF_HEADER_CACHE, _walk_model_root, parse_gguf_header

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / ".git").mkdir()
            (root / ".git" / "bad.gguf").write_bytes(b"NOPE")
            model_dir = root / "org" / "my-model"
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")

            gguf_path = root / "tiny.gguf"
            # Construct minimal valid GGUF v3 header with 1 string KV ("general.architecture" = "llama")
            buf = bytearray(b"GGUF")
            buf += struct.pack("<IQQ", 3, 0, 1)
            k = b"general.architecture"
            buf += struct.pack("<Q", len(k)) + k
            buf += struct.pack("<I", 8)  # GGUF string
            v = b"llama"
            buf += struct.pack("<Q", len(v)) + v
            gguf_path.write_bytes(bytes(buf))

            cfg_dirs, gguf_files = _walk_model_root(root, max_depth=4)
            self.assertEqual([p.name for p in cfg_dirs], ["my-model"])
            self.assertEqual([p.name for p in gguf_files], ["tiny.gguf"])

            _GGUF_HEADER_CACHE.clear()
            m1 = parse_gguf_header(gguf_path)
            self.assertIsNotNone(m1)
            self.assertEqual(m1["architecture"], "llama")
            self.assertGreaterEqual(len(_GGUF_HEADER_CACHE), 1)
            m2 = parse_gguf_header(gguf_path)
            self.assertEqual(m1, m2)


if __name__ == "__main__":
    unittest.main()

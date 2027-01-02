"""Tests for Brick 16: Researcher agent, headless mode, web/shell/git tools, and wiring."""

from __future__ import annotations

import importlib.util
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock

from omen import PROJECT_ROOT
from omen import headless as headless_mod
from omen import main as chat
from omen.agents.planner import run_planner
from omen.agents.researcher import DEFAULT_RESEARCHER_MODEL, RESEARCH_PROMPT, RESEARCHER_TOOLS, run_researcher
from omen.db.event_bus import get_recent_events
from omen.db.task_queue import enqueue_task, get_connection
from omen.tools import CODER_TOOLS, fetch_url, git_diff, git_log, git_status, run_shell


class _HtmlHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"<html><head><style>x{}</style></head><body><h1>Hello Omen</h1><p>" + (b"word " * 50) + b"</p></body></html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


def test_fetch_url_real_local_server():
    server = HTTPServer(("127.0.0.1", 0), _HtmlHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        full = fetch_url(f"http://127.0.0.1:{port}/", max_chars=4000, backend="static")
        assert "Hello Omen" in full and "<h1>" not in full
        short = fetch_url(f"http://127.0.0.1:{port}/", max_chars=25, backend="static")
        assert short.endswith("...[truncated]")
        assert fetch_url("http://127.0.0.1:1/unreachable", backend="static").startswith("[via: static] Error fetching ")
    finally:
        server.shutdown()
        server.server_close()


def test_run_shell_real_subprocess_logs_event_and_handles_timeout(tmp_path):
    events_db = tmp_path / "events.db"
    out = run_shell('python -c "print(123)"', db_path=events_db)
    assert "stdout:\n123" in out and "exit code: 0" in out

    timed = run_shell('python -c "import time; time.sleep(2)"', timeout_seconds=1, db_path=events_db)
    assert timed == "Command timed out after 1s"

    shell_events = [e for e in get_recent_events(limit=10, db_path=events_db) if e["status"] == "shell_exec"]
    assert len(shell_events) == 2


def test_researcher_tool_loop_and_events(tmp_path, monkeypatch):
    assert [t["function"]["name"] for t in RESEARCHER_TOOLS] == ["fetch_url", "run_shell"]
    monkeypatch.delenv("RESEARCHER_MODEL", raising=False)

    tc = SimpleNamespace(function=SimpleNamespace(name="run_shell", arguments={"command": 'python -c "print(77)"'}))
    mock_client = MagicMock()
    mock_client.chat.side_effect = [
        {"message": {"content": "", "tool_calls": [tc]}},
        {"message": {"content": "SHELVE: needs Docker on Windows."}},
        {"message": {"content": ""}},
    ]
    events_db = tmp_path / "events.db"
    reply = run_researcher("Evaluate tool", client=mock_client, db_path=events_db, env_path=tmp_path / ".env")
    assert reply == "SHELVE: needs Docker on Windows."
    assert mock_client.chat.call_args_list[0].kwargs["model"] == DEFAULT_RESEARCHER_MODEL
    assert mock_client.chat.call_args_list[0].kwargs["keep_alive"] == "5m"
    assert mock_client.chat.call_args_list[2].kwargs["keep_alive"] == 0
    edges = [(e["from_agent"], e["to_agent"], e["status"]) for e in reversed(get_recent_events(limit=10, db_path=events_db))]
    assert ("omen", "researcher", "in_progress") in edges and ("researcher", "omen", "done") in edges


def test_planner_and_main_researcher_dispatch(tmp_path, monkeypatch):
    tc = SimpleNamespace(function=SimpleNamespace(name="enqueue_subtask", arguments={"payload": "eval lib", "agent": "researcher"}))
    p_client = MagicMock()
    p_client.chat.side_effect = [{"message": {"content": "", "tool_calls": [tc]}}, {"message": {"content": "Planned."}}, {"message": {"content": ""}}]
    tasks_db, events_db = tmp_path / "tasks.db", tmp_path / "events.db"
    run_planner("research lib", client=p_client, db_path=events_db, tasks_db_path=tasks_db)
    with get_connection(tasks_db) as conn:
        rows = conn.execute("SELECT payload, agent_required FROM tasks").fetchall()
    assert [(r["payload"], r["agent_required"]) for r in rows] == [("eval lib", "researcher")]

    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    monkeypatch.setattr(chat, "run_planner", lambda *a, **kw: "planned")
    monkeypatch.setattr(chat, "run_guardian", lambda *a, **kw: "Guardian clean: 0 issues.")
    monkeypatch.setattr(chat, "run_researcher", lambda p, **kw: f"Researched: {p}")
    c_client = MagicMock()
    c_client.chat.return_value = {"message": {"content": "Done."}}
    inputs = iter(["/code research lib", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    chat.run_chat(client=c_client, model="gemma3:4b", soul_path=soul_file, db_path=events_db, tasks_db_path=tasks_db)
    synth_prompt = c_client.chat.call_args.kwargs["messages"][-2]["content"]
    assert "Task: eval lib\nResearcher output:\nResearched: eval lib" in synth_prompt


def test_headless_and_cli_invoke_researcher_and_log_memory(tmp_path, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *a: (_ for _ in ()).throw(AssertionError("stdin used")))
    mem_calls = []
    monkeypatch.setattr(headless_mod, "append_memory", lambda col, entry, **kw: mem_calls.append((col, entry)))
    monkeypatch.setattr(headless_mod, "run_researcher", lambda prompt, **kw: f"Result for {prompt[:10]}")
    out = headless_mod.run_headless("Check status", db_path=tmp_path / "events.db")
    assert out.startswith("Result for") and mem_calls and mem_calls[0][0] == "projects"

    spec = importlib.util.spec_from_file_location("run_headless_task", PROJECT_ROOT / "scripts" / "run_headless_task.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    cli_mem, seen = [], {}
    monkeypatch.setattr(mod, "append_memory", lambda col, entry, **kw: cli_mem.append((col, entry)))
    monkeypatch.setattr(mod, "run_researcher", lambda prompt, **kw: seen.update({"prompt": prompt}) or "ADOPT: native")
    assert mod.main(["--mode", "research"], client=MagicMock(), db_path=tmp_path / "cli_events.db") == 0
    assert seen["prompt"] == RESEARCH_PROMPT and cli_mem and cli_mem[0][0] == "projects"


def test_git_ops_read_only_and_no_commit_push_in_coder_tools():
    assert not git_log(n=3, cwd=str(PROJECT_ROOT)).startswith("Error running git")
    assert isinstance(git_diff(cwd=str(PROJECT_ROOT)), str)
    assert isinstance(git_status(cwd=str(PROJECT_ROOT)), str)
    names = [t["function"]["name"] for t in CODER_TOOLS]
    assert {"git_diff", "git_log", "git_status"}.issubset(names)
    assert all("commit" not in n and "push" not in n for n in names)

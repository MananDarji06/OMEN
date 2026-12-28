"""Tests for Brick 15: Analyst execution tool, agent, queue dispatch, and Planner routing."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

from omen import main as chat
from omen.agents.analyst import DEFAULT_ANALYST_MODEL, run_analyst
from omen.agents.planner import run_planner
from omen.db.event_bus import get_recent_events
from omen.db.task_queue import enqueue_task, get_connection
from omen.tools import ANALYST_TOOLS, run_python
from omen.tools import execution as exec_mod


def test_run_python_stdout_stderr_and_timeout(tmp_path, monkeypatch):
    out = run_python("print('hello analyst')", workspace_root=tmp_path)
    assert "stdout:\nhello analyst" in out
    assert "exit code: 0" in out
    assert list(tmp_path.glob("*.py")) == []

    err_out = run_python("import sys; print('bad', file=sys.stderr); sys.exit(2)", workspace_root=tmp_path)
    assert "stderr:\nbad" in err_out
    assert "exit code: 2" in err_out

    def fake_timeout(*a, **kw):
        raise subprocess.TimeoutExpired(cmd="python", timeout=3)

    monkeypatch.setattr(exec_mod.subprocess, "run", fake_timeout)
    t_out = run_python("while True: pass", workspace_root=tmp_path, timeout_seconds=3)
    assert t_out == "Execution timed out after 3s"
    assert list(tmp_path.glob("*.py")) == []


def test_analyst_tools_and_run_analyst(tmp_path, monkeypatch):
    tool_names = [t["function"]["name"] for t in ANALYST_TOOLS]
    assert tool_names == ["run_python", "read_file", "list_files"]
    monkeypatch.delenv("ANALYST_MODEL", raising=False)

    tc = SimpleNamespace(function=SimpleNamespace(name="run_python", arguments={"code": "print(6 * 7)"}))
    mock_client = MagicMock()
    mock_client.chat.side_effect = [
        {"message": {"content": "", "tool_calls": [tc]}},
        {"message": {"content": "Verified result: 42."}},
        {"message": {"content": ""}},
    ]
    events_db = tmp_path / "events.db"

    reply = run_analyst(
        "Compute 6 * 7", client=mock_client, db_path=events_db, env_path=tmp_path / ".env", workspace_root=tmp_path
    )
    assert reply == "Verified result: 42."
    assert mock_client.chat.call_count == 3
    assert mock_client.chat.call_args_list[0].kwargs["model"] == DEFAULT_ANALYST_MODEL
    assert mock_client.chat.call_args_list[0].kwargs["keep_alive"] == "5m"
    assert mock_client.chat.call_args_list[2].kwargs["keep_alive"] == 0

    events = get_recent_events(limit=10, db_path=events_db)
    edges = [(e["from_agent"], e["to_agent"], e["status"]) for e in reversed(events)]
    assert edges == [("omen", "analyst", "in_progress"), ("analyst", "omen", "done")]


def test_main_mixed_queue_dispatches_coder_and_analyst(tmp_path, monkeypatch):
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    events_db, tasks_db = tmp_path / "events.db", tmp_path / "tasks.db"

    enqueue_task("omen", "coder", "write parser", priority=5, assigned_machine="yasman", db_path=tasks_db)
    enqueue_task("omen", "analyst", "verify counts", priority=5, assigned_machine="yasman", db_path=tasks_db)

    monkeypatch.setattr(chat, "run_planner", lambda *a, **kw: "planned")
    monkeypatch.setattr(chat, "run_guardian", lambda *a, **kw: "Guardian clean: 0 issues.")
    coder_calls, analyst_calls = [], []
    monkeypatch.setattr(chat, "run_coder", lambda p, **kw: coder_calls.append(p) or "def parse(): pass")
    monkeypatch.setattr(chat, "run_analyst", lambda p, **kw: analyst_calls.append(p) or "Verified: 42 rows")

    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": "Both done."}}
    inputs = iter(["/code run mixed batch", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    chat.run_chat(client=mock_client, model="gemma3:4b", soul_path=soul_file, db_path=events_db, tasks_db_path=tasks_db)

    assert coder_calls == ["write parser"]
    assert analyst_calls == ["verify counts"]
    synth_prompt = mock_client.chat.call_args.kwargs["messages"][-2]["content"]
    assert "Task: write parser\nCoder output:\ndef parse(): pass" in synth_prompt
    assert "Task: verify counts\nAnalyst output:\nVerified: 42 rows" in synth_prompt


def test_planner_routes_analyst_and_defaults_to_coder(tmp_path):
    tc_a = SimpleNamespace(
        function=SimpleNamespace(name="enqueue_subtask", arguments={"payload": "calc mean", "agent": "analyst"})
    )
    tc_c = SimpleNamespace(
        function=SimpleNamespace(name="enqueue_subtask", arguments={"payload": "add endpoint"})
    )
    mock_client = MagicMock()
    mock_client.chat.side_effect = [
        {"message": {"content": "", "tool_calls": [tc_a, tc_c]}},
        {"message": {"content": "Planned 2 subtasks."}},
        {"message": {"content": ""}},
    ]
    tasks_db = tmp_path / "tasks.db"
    run_planner("analyze and implement", client=mock_client, db_path=tmp_path / "events.db", tasks_db_path=tasks_db)

    with get_connection(tasks_db) as conn:
        rows = conn.execute("SELECT payload, agent_required FROM tasks ORDER BY id ASC").fetchall()
    assert [(r["payload"], r["agent_required"]) for r in rows] == [
        ("calc mean", "analyst"),
        ("add endpoint", "coder"),
    ]

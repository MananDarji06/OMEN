"""Tests for Brick 8: Shared _tool_loop, Planner agent, and multi-subtask main.py flow."""

from __future__ import annotations

from contextlib import closing
from unittest.mock import MagicMock

from omen import main as chat
from omen.agents._tool_loop import run_tool_loop
from omen.agents.planner import PLANNER_TOOLS, run_planner
from omen.db.event_bus import get_recent_events
from omen.db.task_queue import enqueue_task, get_connection


def test_run_tool_loop_isolated():
    """Verify run_tool_loop executes tools, feeds role:'tool', and unloads with keep_alive=0."""
    mock_client = MagicMock()
    mock_client.chat.side_effect = [
        {"message": {"content": "", "tool_calls": [{"function": {"name": "ping", "arguments": {"x": 1}}}]}},
        {"message": {"content": "pong done"}},
        {"message": {"content": ""}},
    ]
    seen: list[tuple[str, dict]] = []

    def executor(name: str, args: dict) -> str:
        seen.append((name, args))
        return "pong:1"

    result = run_tool_loop(
        client=mock_client,
        model="qwen3:8b",
        system_prompt="sys",
        user_task="do ping",
        tools=[{"type": "function", "function": {"name": "ping"}}],
        tool_executor=executor,
    )

    assert result == "pong done"
    assert seen == [("ping", {"x": 1})]
    assert mock_client.chat.call_count == 3
    assert mock_client.chat.call_args_list[0].kwargs["keep_alive"] == "5m"
    assert mock_client.chat.call_args_list[0].kwargs["think"] is True
    assert mock_client.chat.call_args_list[1].kwargs["keep_alive"] == "5m"
    assert mock_client.chat.call_args_list[1].kwargs["think"] is True
    assert mock_client.chat.call_args_list[2].kwargs == {"model": "qwen3:8b", "messages": [], "keep_alive": 0}
    tool_msgs = [m for m in mock_client.chat.call_args_list[1].kwargs["messages"] if m["role"] == "tool"]
    assert tool_msgs == [{"role": "tool", "content": "pong:1"}]


def test_run_planner_enqueues_multiple_subtasks(tmp_path):
    """Verify run_planner enqueues multiple coder subtasks in tasks.db and logs events."""
    events_db = tmp_path / "events.db"
    tasks_db = tmp_path / "tasks.db"
    mock_client = MagicMock()
    mock_client.chat.side_effect = [
        {
            "message": {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "enqueue_subtask", "arguments": {"payload": "Write parser.py", "priority": 8}}},
                    {"function": {"name": "enqueue_subtask", "arguments": {"payload": "Write test_parser.py", "priority": 5}}},
                ],
            }
        },
        {"message": {"content": "Queued 2 subtasks."}},
        {"message": {"content": ""}},
    ]

    result = run_planner(
        "Build a parser with tests",
        client=mock_client,
        model="llama3.2:3b",
        db_path=events_db,
        tasks_db_path=tasks_db,
    )

    assert result == "Queued 2 subtasks."
    assert mock_client.chat.call_args_list[0].kwargs["tools"] == PLANNER_TOOLS
    with closing(get_connection(tasks_db)) as conn:
        rows = conn.execute("SELECT * FROM tasks ORDER BY id ASC").fetchall()
    assert len(rows) == 2
    assert [(r["agent_required"], r["priority"], r["payload"], r["status"]) for r in rows] == [
        ("coder", 8, "Write parser.py", "queued"),
        ("coder", 5, "Write test_parser.py", "queued"),
    ]
    events = get_recent_events(limit=10, db_path=events_db)
    assert [(e["from_agent"], e["to_agent"], e["status"]) for e in reversed(events)] == [
        ("omen", "planner", "in_progress"),
        ("planner", "omen", "done"),
    ]


def test_main_runs_planner_then_all_queued_coder_subtasks(tmp_path, monkeypatch):
    """Verify Planner -> claim loop runs Coder twice, marks both done, and synthesizes both."""
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    tasks_db = tmp_path / "tasks.db"

    def fake_planner(task: str, **kwargs) -> str:
        enqueue_task("omen", "coder", "step 1: model", priority=7, assigned_machine="yasman", db_path=tasks_db)
        enqueue_task("omen", "coder", "step 2: tests", priority=5, assigned_machine="yasman", db_path=tasks_db)
        return "Planned 2 steps."

    coder_calls: list[str] = []

    def fake_coder(task: str, **kwargs) -> str:
        coder_calls.append(task)
        return f"output_for({task})"

    synth_prompts: list[str] = []

    def fake_send_turn(client, model, history, user_text):
        synth_prompts.append(user_text)
        return "Combined final answer."

    monkeypatch.setattr(chat, "run_planner", fake_planner)
    monkeypatch.setattr(chat, "run_coder", fake_coder)
    monkeypatch.setattr(chat, "send_turn", fake_send_turn)
    inputs = iter(["/code build feature", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    chat.run_chat(
        client=MagicMock(),
        model="gemma3:4b",
        soul_path=soul_file,
        db_path=tmp_path / "events.db",
        tasks_db_path=tasks_db,
    )

    assert coder_calls == ["step 1: model", "step 2: tests"]
    with closing(get_connection(tasks_db)) as conn:
        statuses = [r["status"] for r in conn.execute("SELECT status FROM tasks ORDER BY id ASC").fetchall()]
    assert statuses == ["done", "done"]
    assert len(synth_prompts) == 1
    assert "output_for(step 1: model)" in synth_prompts[0]
    assert "output_for(step 2: tests)" in synth_prompts[0]

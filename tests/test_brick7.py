"""Tests for Brick 7: Wire priority task queue into main.py live flow."""

from __future__ import annotations

from contextlib import closing
from unittest.mock import MagicMock

import pytest

from omen import main as chat
from omen.db.task_queue import enqueue_task, get_connection


def test_task_flows_through_queue_claim_coder_and_complete(tmp_path, monkeypatch):
    """Verify enqueue -> claim -> run_coder(claimed payload) -> complete_task('done')."""
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    events_db = tmp_path / "events.db"
    tasks_db = tmp_path / "tasks.db"

    coder_payloads: list[str] = []

    def fake_run_coder(task: str, **kwargs) -> str:
        coder_payloads.append(task)
        with closing(get_connection(tasks_db)) as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = 1").fetchone()
            assert row["status"] == "running"
            assert row["project_id"] == "omen"
            assert row["agent_required"] == "coder"
            assert row["priority"] == 5
            assert row["assigned_machine"] == "yasman"
        return "def fib(n): return n"

    monkeypatch.setattr(
        chat,
        "run_planner",
        lambda p, **kw: str(enqueue_task("omen", "coder", p, priority=5, assigned_machine="yasman", db_path=tasks_db)),
    )
    monkeypatch.setattr(chat, "run_coder", fake_run_coder)

    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": "Here is fib(n)."}}
    inputs = iter(["/code write fib in python", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    chat.run_chat(
        client=mock_client,
        model="gemma3:4b",
        soul_path=soul_file,
        db_path=events_db,
        tasks_db_path=tasks_db,
    )

    assert coder_payloads == ["write fib in python"]
    with closing(get_connection(tasks_db)) as conn:
        row = conn.execute("SELECT * FROM tasks WHERE id = 1").fetchone()
        assert row["status"] == "done"
        assert row["payload"] == "write fib in python"


def test_task_marks_failed_when_coder_raises(tmp_path, monkeypatch):
    """Verify complete_task marks row 'failed' if run_coder raises."""
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    tasks_db = tmp_path / "tasks.db"

    def boom(task: str, **kwargs) -> str:
        raise RuntimeError("coder crashed")

    monkeypatch.setattr(
        chat,
        "run_planner",
        lambda p, **kw: str(enqueue_task("omen", "coder", p, priority=5, assigned_machine="yasman", db_path=tasks_db)),
    )
    monkeypatch.setattr(chat, "run_coder", boom)
    monkeypatch.setattr("builtins.input", lambda _: "/code crash test")

    with pytest.raises(RuntimeError, match="coder crashed"):
        chat.run_chat(
            client=MagicMock(),
            model="gemma3:4b",
            soul_path=soul_file,
            db_path=tmp_path / "events.db",
            tasks_db_path=tasks_db,
        )

    with closing(get_connection(tasks_db)) as conn:
        row = conn.execute("SELECT * FROM tasks WHERE id = 1").fetchone()
        assert row["status"] == "failed"

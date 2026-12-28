"""Tests for Brick 13: episodic memory auto-logging for tasks and conversations."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from omen import main as chat
from omen.db.task_queue import enqueue_task


def _setup_chat(tmp_path, monkeypatch, inputs_list, reply_text="Short reply"):
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    events_db, tasks_db = tmp_path / "events.db", tmp_path / "tasks.db"

    logged: list[tuple[str, str, dict]] = []

    def fake_append(collection, entry, **kw):
        logged.append((collection, entry, kw))
        return tmp_path / f"{collection}.md"

    monkeypatch.setattr(chat, "append_memory", fake_append)
    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": reply_text}}
    inputs = iter(inputs_list)
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    return soul_file, events_db, tasks_db, mock_client, logged


def test_task_success_logs_projects_and_conversations_truncated(tmp_path, monkeypatch):
    long_code = "x = 1\n" * 120
    long_reply = "Done! " + ("details " * 80)
    soul, events_db, tasks_db, client, logged = _setup_chat(
        tmp_path, monkeypatch, ["/code build widget", "/exit"], reply_text=long_reply
    )
    enqueue_task("omen", "coder", "build widget", priority=5, assigned_machine="yasman", db_path=tasks_db)
    monkeypatch.setattr(chat, "run_planner", lambda *a, **kw: "planned")
    monkeypatch.setattr(chat, "run_coder", lambda *a, **kw: long_code)

    chat.run_chat(client=client, model="gemma3:4b", soul_path=soul, db_path=events_db, tasks_db_path=tasks_db)

    proj = [(c, e) for c, e, _ in logged if c == "projects"]
    conv = [(c, e) for c, e, _ in logged if c == "conversations"]
    assert len(proj) == 1
    assert "Task: build widget" in proj[0][1]
    assert len(proj[0][1]) < len(long_code)
    assert len(conv) == 1
    assert "User: /code build widget" in conv[0][1]
    assert len(conv[0][1]) < len(long_reply)


def test_task_failure_logs_projects_and_reraises(tmp_path, monkeypatch):
    soul, events_db, tasks_db, client, logged = _setup_chat(tmp_path, monkeypatch, ["/code break it", "/exit"])
    enqueue_task("omen", "coder", "break it", priority=5, assigned_machine="yasman", db_path=tasks_db)
    monkeypatch.setattr(chat, "run_planner", lambda *a, **kw: "planned")

    def boom(*a, **kw):
        raise RuntimeError("coder exploded")

    monkeypatch.setattr(chat, "run_coder", boom)

    with pytest.raises(RuntimeError, match="coder exploded"):
        chat.run_chat(client=client, model="gemma3:4b", soul_path=soul, db_path=events_db, tasks_db_path=tasks_db)

    proj = [(c, e) for c, e, _ in logged if c == "projects"]
    assert len(proj) == 1
    assert "Task: break it" in proj[0][1]
    assert "FAILED" in proj[0][1]
    assert "coder exploded" in proj[0][1]


def test_chat_branch_logs_conversations_truncated(tmp_path, monkeypatch):
    long_reply = "Here is a long answer: " + ("word " * 100)
    soul, events_db, tasks_db, client, logged = _setup_chat(
        tmp_path, monkeypatch, ["hey omen, how are you?", "/exit"], reply_text=long_reply
    )
    monkeypatch.setattr(chat, "route_input", lambda *a, **kw: ("chat", "hey omen, how are you?"))

    chat.run_chat(client=client, model="gemma3:4b", soul_path=soul, db_path=events_db, tasks_db_path=tasks_db)

    conv = [(c, e) for c, e, _ in logged if c == "conversations"]
    assert len(conv) == 1
    assert "User: hey omen, how are you?" in conv[0][1]
    assert len(conv[0][1]) < len(long_reply)
    assert all(c != "projects" for c, _, _ in logged)

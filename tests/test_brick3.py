"""Unit tests for Brick 3 (SQLite WAL event bus and chat.py integration)."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from omen import main as chat
from omen.db import event_bus


def _fake_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(message=SimpleNamespace(content=text))


def test_init_db_enables_wal_and_creates_schema(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "events.db"
    resolved = event_bus.init_db(db_file)
    assert resolved == db_file
    assert db_file.exists()

    with closing(event_bus.get_connection(db_file)) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert mode.lower() == "wal"
        cols = [row["name"] for row in conn.execute("PRAGMA table_info(events);").fetchall()]
        assert cols == [
            "id",
            "timestamp",
            "project_id",
            "from_agent",
            "to_agent",
            "completed",
            "handing_off",
            "next_task",
            "status",
        ]


def test_get_db_path_reads_env_and_defaults(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("EVENTS_DB_PATH", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("EVENTS_DB_PATH=custom/bus.db\n", encoding="utf-8")
    assert event_bus.get_db_path(env_file) == event_bus.BASE_DIR / "custom/bus.db"

    monkeypatch.delenv("EVENTS_DB_PATH", raising=False)
    missing_env = tmp_path / "missing.env"
    assert event_bus.get_db_path(missing_env) == event_bus.BASE_DIR / "data/events.db"


def test_log_and_query_recent_events(tmp_path: Path) -> None:
    db_file = tmp_path / "events.db"
    event_bus.init_db(db_file)

    first_id = event_bus.log_event(
        from_agent="user",
        to_agent="omen",
        completed="hi",
        handing_off="hello",
        project_id="alpha",
        db_path=db_file,
    )
    second_id = event_bus.log_event(
        from_agent="omen",
        to_agent="coder",
        completed="plan ready",
        handing_off="write module",
        next_task="test_module",
        status="in_progress",
        project_id="beta",
        db_path=db_file,
    )
    assert second_id > first_id

    recent_all = event_bus.get_recent_events(limit=10, db_path=db_file)
    assert [e["id"] for e in recent_all] == [second_id, first_id]

    recent_alpha = event_bus.get_recent_events(limit=10, project_id="alpha", db_path=db_file)
    assert len(recent_alpha) == 1
    assert recent_alpha[0]["completed"] == "hi"

    with pytest.raises(ValueError):
        event_bus.log_event("user", "omen", status="bogus", db_path=db_file)


def test_detect_conflicts(tmp_path: Path) -> None:
    db_file = tmp_path / "events.db"
    event_bus.log_event("user", "omen", completed="ok", status="done", project_id="p1", db_path=db_file)
    conflict_id = event_bus.log_event(
        "coder",
        "omen",
        completed="edit failed",
        next_task="resolve merge",
        status="conflict",
        project_id="p1",
        db_path=db_file,
    )
    event_bus.log_event(
        "analyst",
        "omen",
        completed="blocked",
        status="conflict",
        project_id="p2",
        db_path=db_file,
    )

    all_conflicts = event_bus.detect_conflicts(db_path=db_file)
    assert len(all_conflicts) == 2

    p1_conflicts = event_bus.detect_conflicts(project_id="p1", db_path=db_file)
    assert [c["id"] for c in p1_conflicts] == [conflict_id]


def test_chat_logs_turns_and_reloads_history(tmp_path: Path, monkeypatch) -> None:
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("Test soul", encoding="utf-8")
    db_file = tmp_path / "chat_events.db"

    client_1 = MagicMock()
    client_1.chat.return_value = _fake_response("First DB reply")
    inputs_1 = iter(["hello omen", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs_1))
    chat.run_chat(client=client_1, model="gemma3:4b", soul_path=soul_file, db_path=db_file)

    rows = event_bus.get_recent_events(limit=5, db_path=db_file)
    assert len(rows) == 1
    assert rows[0]["from_agent"] == "user"
    assert rows[0]["to_agent"] == "omen"
    assert rows[0]["completed"] == "hello omen"
    assert rows[0]["handing_off"] == "First DB reply"

    client_2 = MagicMock()
    client_2.chat.return_value = _fake_response("Second DB reply")
    inputs_2 = iter(["follow up", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs_2))
    chat.run_chat(client=client_2, model="gemma3:4b", soul_path=soul_file, db_path=db_file)

    sent_messages = client_2.chat.call_args.kwargs["messages"]
    assert sent_messages[0]["role"] == "system"
    assert sent_messages[0]["content"].startswith("Test soul")
    assert "[LIVE SYSTEM STATE]" in sent_messages[0]["content"]
    assert sent_messages[1:] == [
        {"role": "user", "content": "hello omen"},
        {"role": "assistant", "content": "First DB reply"},
        {"role": "user", "content": "follow up"},
        {"role": "assistant", "content": "Second DB reply"},
    ]


def test_chat_history_command(tmp_path: Path, monkeypatch, capsys) -> None:
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("Test soul", encoding="utf-8")
    db_file = tmp_path / "history_events.db"

    for i in range(1, 7):
        event_bus.log_event(
            from_agent="user",
            to_agent="omen",
            completed=f"msg-{i}",
            handing_off=f"reply-{i}",
            db_path=db_file,
        )

    mock_client = MagicMock()
    inputs = iter(["/history", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    chat.run_chat(client=mock_client, model="gemma3:4b", soul_path=soul_file, db_path=db_file)

    mock_client.chat.assert_not_called()
    out = capsys.readouterr().out
    assert "msg-1" not in out
    for i in range(2, 7):
        assert f"msg-{i}" in out

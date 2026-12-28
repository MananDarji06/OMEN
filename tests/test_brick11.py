"""Tests for Brick 11: live conflict detection and YasMan Wake-on-LAN wiring."""

from __future__ import annotations

from unittest.mock import MagicMock

from omen import main as chat
from omen.db.event_bus import get_recent_events
from omen.db.task_queue import enqueue_task
from omen.network import yasman_bridge


def test_conflict_detection_logs_and_reaches_synthesis_prompt(tmp_path, monkeypatch):
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    events_db, tasks_db = tmp_path / "events.db", tmp_path / "tasks.db"

    enqueue_task("omen", "coder", "fix parser", priority=5, assigned_machine="yasman", db_path=tasks_db)
    monkeypatch.setattr(chat, "run_planner", lambda *a, **kw: "planned")
    monkeypatch.setattr(chat, "run_coder", lambda *a, **kw: "def parse(): pass")
    monkeypatch.setattr(
        chat,
        "detect_conflicts",
        lambda **kw: [{"id": 99, "from_agent": "coder", "to_agent": "omen", "handing_off": "bad edit"}],
    )

    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": "Watch out, conflict detected."}}
    inputs = iter(["/code fix parser", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    chat.run_chat(
        client=mock_client, model="gemma3:4b", soul_path=soul_file, db_path=events_db, tasks_db_path=tasks_db
    )

    synth_prompt = mock_client.chat.call_args.kwargs["messages"][-2]["content"]
    assert "[CONFLICT NOTICE]" in synth_prompt
    assert "conflict(s) detected" in synth_prompt
    conflicts = [e for e in get_recent_events(limit=10, db_path=events_db) if e["status"] == "conflict_notice"]
    assert len(conflicts) == 1


def test_ensure_yasman_awake_wakes_only_when_unhealthy(monkeypatch):
    wake_calls = 0
    health_seq = iter([True])

    def fake_health(**kw):
        return next(health_seq)

    def fake_wake(**kw):
        nonlocal wake_calls
        wake_calls += 1
        return b"wol"

    monkeypatch.setattr(yasman_bridge, "check_yasman_health", fake_health)
    monkeypatch.setattr(yasman_bridge, "wake_yasman", fake_wake)
    monkeypatch.setattr(yasman_bridge.time, "sleep", lambda _: None)

    assert yasman_bridge.ensure_yasman_awake() is True
    assert wake_calls == 0

    health_seq = iter([False, False, True])
    assert yasman_bridge.ensure_yasman_awake(timeout_seconds=10.0, poll_interval=0.1) is True
    assert wake_calls == 1


def test_default_client_wakes_yasman_and_skips_dispatch_if_unresponsive(tmp_path, monkeypatch, capsys):
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    events_db, tasks_db = tmp_path / "events.db", tmp_path / "tasks.db"

    mock_client = MagicMock()
    monkeypatch.setattr(chat.ollama, "Client", lambda: mock_client)
    monkeypatch.setattr(yasman_bridge, "check_yasman_health", lambda **kw: False)
    woken = []
    monkeypatch.setattr(yasman_bridge, "wake_yasman", lambda **kw: woken.append(True) or b"wol")
    monkeypatch.setattr(yasman_bridge.time, "sleep", lambda _: None)
    monkeypatch.setattr(yasman_bridge.time, "monotonic", iter([0.0, 5.0, 35.0]).__next__)
    coder_called = []
    monkeypatch.setattr(chat, "run_coder", lambda *a, **kw: coder_called.append(True) or "")

    inputs = iter(["/code write hi", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    chat.run_chat(client=None, model="gemma3:4b", soul_path=soul_file, db_path=events_db, tasks_db_path=tasks_db)

    assert woken == [True]
    assert coder_called == []
    assert "YasMan isn't responding" in capsys.readouterr().out


def test_explicit_client_skips_yasman_health_and_wake(tmp_path, monkeypatch):
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    events_db, tasks_db = tmp_path / "events.db", tmp_path / "tasks.db"

    monkeypatch.setattr(
        yasman_bridge,
        "check_yasman_health",
        lambda **kw: (_ for _ in ()).throw(AssertionError("should not check health")),
    )
    monkeypatch.setattr(
        yasman_bridge,
        "wake_yasman",
        lambda **kw: (_ for _ in ()).throw(AssertionError("should not wake")),
    )
    monkeypatch.setattr(chat, "run_planner", lambda *a, **kw: "")
    monkeypatch.setattr(chat, "run_coder", lambda *a, **kw: "ok")

    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": "Done."}}
    inputs = iter(["/code write hi", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    chat.run_chat(
        client=mock_client, model="gemma3:4b", soul_path=soul_file, db_path=events_db, tasks_db_path=tasks_db
    )

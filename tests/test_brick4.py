"""Tests for Brick 4: Coder worker agent, keep_alive=0, and intent routing."""

from __future__ import annotations

from unittest.mock import MagicMock

from omen import main as chat
from omen.agents.coder import CODER_SYSTEM_PROMPT, get_coder_model, run_coder
from omen.agents.router import classify_intent, route_input
from omen.db.event_bus import get_recent_events


def test_get_coder_model_reads_env_and_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("CODER_MODEL", raising=False)
    missing_env = tmp_path / "missing.env"
    assert get_coder_model(env_path=missing_env) == "qwen3:8b"

    custom_env = tmp_path / ".env"
    custom_env.write_text("CODER_MODEL=qwen2.5-coder:3b\n", encoding="utf-8")
    assert get_coder_model(env_path=custom_env) == "qwen2.5-coder:3b"


def test_run_coder_passes_keep_alive_zero_and_logs_handoff(tmp_path, monkeypatch):
    monkeypatch.delenv("CODER_MODEL", raising=False)
    db_file = tmp_path / "events.db"
    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": "def add(a, b): return a + b"}}

    result = run_coder(
        "Write an add function in Python",
        client=mock_client,
        model="qwen3:8b",
        db_path=db_file,
    )

    assert result == "def add(a, b): return a + b"
    assert mock_client.chat.call_count == 2
    first_kwargs = mock_client.chat.call_args_list[0].kwargs
    assert first_kwargs["model"] == "qwen3:8b"
    assert first_kwargs["think"] is True
    assert first_kwargs["keep_alive"] == "5m"
    assert first_kwargs["messages"][0] == {"role": "system", "content": CODER_SYSTEM_PROMPT}
    assert first_kwargs["messages"][1] == {"role": "user", "content": "Write an add function in Python"}
    unload_kwargs = mock_client.chat.call_args_list[1].kwargs
    assert unload_kwargs["keep_alive"] == 0
    assert unload_kwargs["messages"] == []

    events = get_recent_events(limit=10, db_path=db_file)
    assert len(events) == 2
    assert events[0]["from_agent"] == "coder"
    assert events[0]["to_agent"] == "omen"
    assert events[0]["status"] == "done"
    assert events[1]["from_agent"] == "omen"
    assert events[1]["to_agent"] == "coder"
    assert events[1]["status"] == "in_progress"


def test_router_distinguishes_chat_from_coding_tasks():
    assert classify_intent("bhai aaj dimaag kharab ho gaya") == "chat"
    assert classify_intent("yaar I am so tired of debugging life today") == "chat"
    assert classify_intent("write a python function to parse json") == "task"
    assert classify_intent("fix the sql query bug in events") == "task"
    assert route_input("/code build a regex for emails") == ("task", "build a regex for emails")
    assert route_input("/code") == ("task", "")


def test_run_chat_casual_never_triggers_coder(tmp_path, monkeypatch):
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    db_file = tmp_path / "events.db"

    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": "Kya hua bhai, bata."}}
    inputs = iter(["bhai aaj mood off hai", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    chat.run_chat(client=mock_client, model="gemma3:4b", soul_path=soul_file, db_path=db_file)

    assert mock_client.chat.call_count == 2
    assert "keep_alive" not in mock_client.chat.call_args.kwargs
    events = get_recent_events(limit=10, db_path=db_file)
    assert len(events) == 1
    assert events[0]["from_agent"] == "user"
    assert events[0]["to_agent"] == "omen"


def test_run_chat_code_command_and_task_trigger_coder(tmp_path, monkeypatch):
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    db_file = tmp_path / "events.db"

    mock_client = MagicMock()
    mock_client.chat.side_effect = [
        {"message": {"content": "def sq(x): return x * x"}},
        {"message": {"content": ""}},
        {"message": {"content": "Ye le bhai:\n```python\ndef sq(x): return x * x\n```"}},
    ]
    inputs = iter(["/code write a square function in python", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    monkeypatch.setenv("CODER_MODEL", "qwen3:8b")
    monkeypatch.setattr(chat, "run_planner", lambda *a, **kw: "")

    chat.run_chat(
        client=mock_client,
        model="gemma3:4b",
        soul_path=soul_file,
        db_path=db_file,
        tasks_db_path=tmp_path / "tasks.db",
    )

    assert mock_client.chat.call_count == 3
    coder_call = mock_client.chat.call_args_list[0].kwargs
    unload_call = mock_client.chat.call_args_list[1].kwargs
    omen_call = mock_client.chat.call_args_list[2].kwargs
    assert coder_call["model"] == "qwen3:8b"
    assert coder_call["keep_alive"] == "5m"
    assert unload_call["keep_alive"] == 0
    assert omen_call["model"] == "gemma3:4b"

    events = get_recent_events(limit=10, db_path=db_file)
    edges = [(e["from_agent"], e["to_agent"], e["status"]) for e in reversed(events)]
    assert edges == [
        ("omen", "coder", "in_progress"),
        ("coder", "omen", "done"),
        ("guardian", "omen", "done"),
        ("user", "omen", "done"),
    ]

"""Tests for Brick 14: memory retrieval path fix and read-only continuous Guardian."""

from __future__ import annotations

from unittest.mock import MagicMock

from omen import main as chat
from omen.agents import guardian
from omen.db.event_bus import get_recent_events, init_db, log_event
from omen.db.task_queue import enqueue_task


def test_build_system_prompt_receives_mem_kw(tmp_path, monkeypatch):
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    events_db, tasks_db = tmp_path / "events.db", tmp_path / "tasks.db"

    captured_kw: dict = {}
    orig_build = chat.build_system_prompt

    def spy_build(base_soul, **kw):
        captured_kw.update(kw)
        return orig_build(base_soul, **kw)

    monkeypatch.setattr(chat, "build_system_prompt", spy_build)
    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": "Hi."}}
    inputs = iter(["hello", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    chat.run_chat(client=mock_client, model="gemma3:4b", soul_path=soul_file, db_path=events_db, tasks_db_path=tasks_db)

    assert captured_kw["docs_dir"] == tmp_path / "memory"
    assert captured_kw["chroma_dir"] == tmp_path / "chroma"


def test_guardian_auto_remediate_false_skips_protected_file_across_runs(tmp_path, monkeypatch):
    events_db = init_db(tmp_path / "events.db")
    tasks_db = tmp_path / "tasks.db"
    log_event(
        from_agent="coder",
        to_agent="omen",
        completed="edit",
        handing_off="stale conflict",
        next_task="fix",
        status="conflict",
        project_id="omen",
        db_path=events_db,
    )

    writes = []
    monkeypatch.setattr(guardian, "update_protected_file", lambda *a, **kw: writes.append((a, kw)))
    monkeypatch.setattr(guardian, "_check_tracked_env", lambda _repo: [])

    out1 = guardian.run_guardian(
        project_id="omen", db_path=events_db, tasks_db_path=tasks_db, repo_dir=tmp_path, auto_remediate=False
    )
    out2 = guardian.run_guardian(
        project_id="omen", db_path=events_db, tasks_db_path=tasks_db, repo_dir=tmp_path, auto_remediate=False
    )

    assert "Guardian flagged" in out1 and "Guardian flagged" in out2
    assert writes == []
    guardian_events = [e for e in get_recent_events(limit=20, db_path=events_db) if e["from_agent"] == "guardian"]
    assert len(guardian_events) >= 2 and all(e["status"] == "conflict" for e in guardian_events)

    guardian.run_guardian(
        project_id="omen", db_path=events_db, tasks_db_path=tasks_db, repo_dir=tmp_path, auto_remediate=True
    )
    assert len(writes) >= 1


def _run_code_turn(tmp_path, monkeypatch, guardian_return: str) -> tuple[str, list[dict]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    events_db, tasks_db = tmp_path / "events.db", tmp_path / "tasks.db"
    enqueue_task("omen", "coder", "do work", priority=5, assigned_machine="yasman", db_path=tasks_db)

    calls: list[dict] = []
    monkeypatch.setattr(chat, "run_planner", lambda *a, **kw: "planned")
    monkeypatch.setattr(chat, "run_coder", lambda *a, **kw: "ok")
    monkeypatch.setattr(chat, "run_guardian", lambda **kw: calls.append(kw) or guardian_return)

    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": "Final reply."}}
    inputs = iter(["/code do work", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    chat.run_chat(client=mock_client, model="gemma3:4b", soul_path=soul_file, db_path=events_db, tasks_db_path=tasks_db)
    return mock_client.chat.call_args.kwargs["messages"][-2]["content"], calls


def test_main_auto_guardian_dirty_adds_report_and_clean_omits_it(tmp_path, monkeypatch):
    dirty_prompt, dirty_calls = _run_code_turn(
        tmp_path / "dirty", monkeypatch, "Guardian flagged 1 finding(s):\n- Failed task #1"
    )
    assert len(dirty_calls) == 1 and dirty_calls[0]["auto_remediate"] is False
    assert "[GUARDIAN REPORT]" in dirty_prompt
    assert "Failed task #1" in dirty_prompt

    clean_prompt, clean_calls = _run_code_turn(
        tmp_path / "clean", monkeypatch, "Guardian clean: 0 unresolved conflicts, 0 failed tasks, no tracked .env."
    )
    assert len(clean_calls) == 1 and clean_calls[0]["auto_remediate"] is False
    assert "[GUARDIAN REPORT]" not in clean_prompt

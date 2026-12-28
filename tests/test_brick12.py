"""Tests for Brick 12: conflict snowball fix (Part 0) and read-only dashboard (Part A)."""

from __future__ import annotations

from unittest.mock import MagicMock

from omen import main as chat
from omen.dashboard.data import active_conflicts, recent_events, task_summary
from omen.dashboard.server import render_dashboard_html
from omen.db.event_bus import detect_conflicts, get_recent_events, init_db, log_event
from omen.db.task_queue import claim_next_task, complete_task, enqueue_task, init_tasks_db


def test_real_detect_conflicts_no_snowball_across_sequential_tasks(tmp_path, monkeypatch):
    """Real event_bus.detect_conflicts must not snowball or re-report on task 2."""
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    events_db = init_db(tmp_path / "events.db")
    tasks_db = init_tasks_db(tmp_path / "tasks.db")

    enqueue_task("omen", "coder", "task one", priority=5, assigned_machine="yasman", db_path=tasks_db)
    enqueue_task("omen", "coder", "task two", priority=5, assigned_machine="yasman", db_path=tasks_db)

    call_idx = 0

    def fake_coder(payload, **kw):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            log_event("coder", "omen", completed=payload, handing_off="file clash", status="conflict", project_id="omen", db_path=events_db)
        return f"done:{payload}"

    monkeypatch.setattr(chat, "run_planner", lambda *a, **kw: "planned")
    monkeypatch.setattr(chat, "run_coder", fake_coder)
    monkeypatch.setattr(chat, "run_guardian", lambda *a, **kw: "Guardian clean: 0 unresolved conflicts.")

    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": "Summary reply."}}
    inputs = iter(["/code run both tasks", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    chat.run_chat(
        client=mock_client, model="gemma3:4b", soul_path=soul_file, db_path=events_db, tasks_db_path=tasks_db
    )

    synth_prompt = mock_client.chat.call_args.kwargs["messages"][-2]["content"]
    assert synth_prompt.count("[CONFLICT NOTICE]") == 1
    assert "1 conflict(s) detected" in synth_prompt

    all_events = get_recent_events(limit=20, db_path=events_db)
    statuses = [e["status"] for e in all_events]
    assert statuses.count("conflict") == 1
    assert statuses.count("conflict_notice") == 1

    # Guardian's full-audit call still sees the 1 real conflict, never the notice.
    real_conflicts = detect_conflicts(project_id="omen", db_path=events_db)
    assert len(real_conflicts) == 1
    assert detect_conflicts(project_id="omen", db_path=events_db, since_event_id=real_conflicts[0]["id"]) == []


def test_dashboard_data_and_html_render(tmp_path):
    """Verify recent_events, task_summary, active_conflicts, and HTML rendering."""
    events_db = init_db(tmp_path / "events.db")
    tasks_db = init_tasks_db(tmp_path / "tasks.db")

    id1 = log_event("omen", "coder", completed="init", status="done", project_id="omen", db_path=events_db)
    id2 = log_event("guardian", "omen", completed="check", handing_off="leaked .env", status="conflict", project_id="omen", db_path=events_db)
    id3 = log_event("omen", "omen", completed="notice", handing_off="1 conflict", status="conflict_notice", project_id="omen", db_path=events_db)

    enqueue_task("omen", "coder", "q1", priority=5, assigned_machine="yasman", db_path=tasks_db)
    enqueue_task("omen", "coder", "c1", priority=9, assigned_machine="yasman", db_path=tasks_db)
    claimed = claim_next_task("yasman", agent_required="coder", db_path=tasks_db)
    assert claimed is not None

    enqueue_task("omen", "coder", "d1", priority=8, assigned_machine="yasman", db_path=tasks_db)
    done_row = claim_next_task("yasman", agent_required="coder", db_path=tasks_db)
    complete_task(done_row["id"], status="done", db_path=tasks_db)

    enqueue_task("omen", "researcher", "f1", priority=5, assigned_machine="spare", db_path=tasks_db)
    fail_row = claim_next_task("spare", agent_required="researcher", db_path=tasks_db)
    complete_task(fail_row["id"], status="failed", db_path=tasks_db)

    events = recent_events(limit=2, db_path=events_db)
    assert [e["id"] for e in events] == [id3, id2]
    assert id1 not in [e["id"] for e in events]

    conflicts = active_conflicts(db_path=events_db)
    assert [c["id"] for c in conflicts] == [id2]

    summary = task_summary(db_path=tasks_db)
    assert summary["yasman"] == {"queued": 1, "claimed": 1, "done": 1, "failed": 0}
    assert summary["spare"] == {"queued": 0, "claimed": 0, "done": 0, "failed": 1}

    page = render_dashboard_html(events_db_path=events_db, tasks_db_path=tasks_db)
    assert "<title>Omen Dashboard</title>" in page
    assert "leaked .env" in page
    assert "yasman" in page

"""Pure read-only data queries for Omen's local dashboard (stdlib + existing DB helpers)."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Any

from omen.db.event_bus import detect_conflicts, get_recent_events
from omen.db.task_queue import VALID_MACHINES, get_connection, init_tasks_db

_STATUS_MAP = {
    "queued": "queued",
    "running": "claimed",
    "done": "done",
    "failed": "failed",
}


def recent_events(limit: int = 20, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return up to `limit` most recent events from events.db (newest first)."""
    return get_recent_events(limit=limit, db_path=db_path)


def task_summary(db_path: Path | str | None = None) -> dict[str, dict[str, int]]:
    """Return counts of queued, claimed, done, and failed tasks per assigned_machine."""
    summary: dict[str, dict[str, int]] = {
        machine: {"queued": 0, "claimed": 0, "done": 0, "failed": 0}
        for machine in VALID_MACHINES
    }
    resolved = init_tasks_db(db_path)
    with closing(get_connection(resolved)) as conn:
        rows = conn.execute(
            "SELECT assigned_machine, status, COUNT(*) AS cnt FROM tasks GROUP BY assigned_machine, status"
        ).fetchall()
    for row in rows:
        machine = row["assigned_machine"]
        bucket = summary.setdefault(machine, {"queued": 0, "claimed": 0, "done": 0, "failed": 0})
        key = _STATUS_MAP.get(row["status"], row["status"])
        bucket[key] = bucket.get(key, 0) + int(row["cnt"])
    return summary


def active_conflicts(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return unresolved conflict rows (status='conflict' only, excluding conflict_notice)."""
    return detect_conflicts(db_path=db_path)

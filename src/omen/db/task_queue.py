"""SQLite WAL-mode priority task queue for Omen's two-machine split."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from omen import PROJECT_ROOT as BASE_DIR
from omen.db.event_bus import _load_env_file

DEFAULT_TASKS_DB_PATH = Path("data/tasks.db")
VALID_STATUSES = ("queued", "running", "done", "failed")
VALID_MACHINES = ("yasman", "spare")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY,
    project_id TEXT NOT NULL,
    agent_required TEXT NOT NULL,
    priority INTEGER NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed')),
    assigned_machine TEXT NOT NULL CHECK (assigned_machine IN ('yasman', 'spare'))
);
"""


def get_tasks_db_path(env_path: Path | None = None) -> Path:
    """Resolve TASKS_DB_PATH from environment/.env, defaulting to data/tasks.db."""
    _load_env_file(env_path)
    raw = os.environ.get("TASKS_DB_PATH", "").strip()
    candidate = Path(raw) if raw else DEFAULT_TASKS_DB_PATH
    return candidate if candidate.is_absolute() else (BASE_DIR / candidate)


def get_connection(
    db_path: Path | str | None = None,
    env_path: Path | None = None,
) -> sqlite3.Connection:
    """Open a SQLite connection to tasks.db with WAL mode and Row factory."""
    path = Path(db_path) if db_path is not None else get_tasks_db_path(env_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_tasks_db(
    db_path: Path | str | None = None,
    env_path: Path | None = None,
) -> Path:
    """Initialize tasks.db with the tasks table in WAL mode."""
    path = Path(db_path) if db_path is not None else get_tasks_db_path(env_path)
    with closing(get_connection(path)) as conn:
        conn.executescript(_SCHEMA_SQL)
        conn.commit()
    return path


def enqueue_task(
    project_id: str,
    agent_required: str,
    payload: str,
    priority: int = 5,
    assigned_machine: str = "yasman",
    db_path: Path | str | None = None,
    env_path: Path | None = None,
) -> int:
    """Insert a queued task into tasks.db and return its row id."""
    if assigned_machine not in VALID_MACHINES:
        raise ValueError(f"Invalid assigned_machine: {assigned_machine!r}")
    path = init_tasks_db(db_path, env_path)
    with closing(get_connection(path)) as conn:
        cur = conn.execute(
            """
            INSERT INTO tasks (
                project_id, agent_required, priority, payload, status, assigned_machine
            ) VALUES (?, ?, ?, ?, 'queued', ?)
            """,
            (project_id, agent_required, int(priority), payload, assigned_machine),
        )
        conn.commit()
        return int(cur.lastrowid)


def claim_next_task(
    machine: str,
    agent_required: str | None = None,
    db_path: Path | str | None = None,
    env_path: Path | None = None,
) -> dict[str, Any] | None:
    """Atomically claim the highest-priority queued task for `machine` (and optional agent)."""
    if machine not in VALID_MACHINES:
        raise ValueError(f"Invalid machine: {machine!r}")
    path = init_tasks_db(db_path, env_path)
    with closing(get_connection(path)) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        row = conn.execute(
            """
            SELECT * FROM tasks
            WHERE assigned_machine = ? AND status = 'queued'
              AND (? IS NULL OR agent_required = ?)
            ORDER BY priority DESC, id ASC
            LIMIT 1
            """,
            (machine, agent_required, agent_required),
        ).fetchone()
        if row is None:
            conn.commit()
            return None
        conn.execute(
            "UPDATE tasks SET status = 'running' WHERE id = ?",
            (row["id"],),
        )
        updated = conn.execute(
            "SELECT * FROM tasks WHERE id = ?",
            (row["id"],),
        ).fetchone()
        conn.commit()
        return dict(updated) if updated is not None else None


def complete_task(
    task_id: int,
    status: str = "done",
    db_path: Path | str | None = None,
    env_path: Path | None = None,
) -> bool:
    """Mark a task as 'done' or 'failed'; returns True if a row was updated."""
    if status not in ("done", "failed"):
        raise ValueError(f"Completion status must be 'done' or 'failed', got {status!r}")
    path = init_tasks_db(db_path, env_path)
    with closing(get_connection(path)) as conn:
        cur = conn.execute(
            "UPDATE tasks SET status = ? WHERE id = ?",
            (status, int(task_id)),
        )
        conn.commit()
        return cur.rowcount > 0

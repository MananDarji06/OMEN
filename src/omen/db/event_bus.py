"""SQLite WAL-mode message bus for Omen agent events."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from omen import PROJECT_ROOT as BASE_DIR

DEFAULT_DB_PATH = Path("data/events.db")
VALID_STATUSES = ("in_progress", "done", "waiting", "conflict", "conflict_notice", "shell_exec")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    timestamp TEXT NOT NULL,
    project_id TEXT NOT NULL,
    from_agent TEXT NOT NULL,
    to_agent TEXT NOT NULL,
    completed TEXT NOT NULL,
    handing_off TEXT NOT NULL,
    next_task TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('in_progress', 'done', 'waiting', 'conflict', 'conflict_notice', 'shell_exec'))
);
"""


def _load_env_file(env_path: Path | None = None) -> None:
    """Populate os.environ from .env without overwriting existing variables."""
    path = env_path or (BASE_DIR / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_db_path(env_path: Path | None = None) -> Path:
    """Resolve EVENTS_DB_PATH from environment/.env, defaulting to data/events.db."""
    _load_env_file(env_path)
    raw = os.environ.get("EVENTS_DB_PATH", "").strip()
    candidate = Path(raw) if raw else DEFAULT_DB_PATH
    return candidate if candidate.is_absolute() else (BASE_DIR / candidate)


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with WAL mode and Row factory enabled."""
    path = Path(db_path) if db_path is not None else get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Create events table or migrate CHECK constraint to include conflict_notice."""
    conn.executescript(_SCHEMA_SQL)
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='events'").fetchone()
    if row and "shell_exec" not in (row["sql"] or ""):
        conn.executescript(
            _SCHEMA_SQL.replace("IF NOT EXISTS events", "events_new")
            + "INSERT INTO events_new SELECT * FROM events; DROP TABLE events; ALTER TABLE events_new RENAME TO events;"
        )


def init_db(db_path: Path | str | None = None) -> Path:
    """Initialize the events database and return its resolved Path."""
    path = Path(db_path) if db_path is not None else get_db_path()
    with closing(get_connection(path)) as conn:
        _ensure_schema(conn)
        conn.commit()
    return path


def log_event(
    from_agent: str, to_agent: str, completed: str = "", handing_off: str = "",
    next_task: str = "", status: str = "done", project_id: str = "omen",
    db_path: Path | str | None = None, timestamp: str | None = None,
) -> int:
    """Insert an event row into events.db and return its new row id."""
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid status {status!r}; expected one of {VALID_STATUSES}")
    ts = timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(get_connection(db_path)) as conn:
        _ensure_schema(conn)
        cursor = conn.execute(
            "INSERT INTO events (timestamp, project_id, from_agent, to_agent, completed, handing_off, next_task, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (ts, project_id, from_agent, to_agent, completed, handing_off, next_task, status),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_recent_events(
    limit: int = 10,
    project_id: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return up to `limit` most recent events (newest first)."""
    with closing(get_connection(db_path)) as conn:
        conn.executescript(_SCHEMA_SQL)
        rows = (
            conn.execute("SELECT * FROM events WHERE project_id = ? ORDER BY id DESC LIMIT ?", (project_id, limit)).fetchall()
            if project_id is not None
            else conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        )
        return [dict(row) for row in rows]


def detect_conflicts(
    project_id: str | None = None,
    db_path: Path | str | None = None,
    since_event_id: int | None = None,
) -> list[dict[str, Any]]:
    """Return events marked with status='conflict' (newest first), optionally after `since_event_id`."""
    clauses = ["status = 'conflict'"]
    params: list[Any] = []
    if project_id is not None:
        clauses.append("project_id = ?")
        params.append(project_id)
    if since_event_id is not None:
        clauses.append("id > ?")
        params.append(since_event_id)
    sql = f"SELECT * FROM events WHERE {' AND '.join(clauses)} ORDER BY id DESC"
    with closing(get_connection(db_path)) as conn:
        _ensure_schema(conn)
        return [dict(row) for row in conn.execute(sql, params).fetchall()]


def get_system_state_summary(db_path: Path | str | None = None, limit: int = 5) -> str:
    """Return a compact 3-line summary of recent events and active conflicts."""
    events = get_recent_events(limit=limit, db_path=db_path)
    if not events:
        return "No active tasks or recent agent handoffs."
    conflicts = detect_conflicts(db_path=db_path)
    line1 = f"Recent events ({len(events)}): " + "; ".join(f"{e['from_agent']}->{e['to_agent']}({e['status']})" for e in events)
    detail = events[0]["completed"] or events[0]["next_task"] or events[0]["handing_off"] or "none"
    line2 = f"Latest project={events[0]['project_id']}: {detail}"[:140]
    line3 = f"Active conflicts ({len(conflicts)}): " + (", ".join(f"#{c['id']} {c['project_id']}" for c in conflicts) if conflicts else "none")
    return f"{line1}\n{line2}\n{line3}"

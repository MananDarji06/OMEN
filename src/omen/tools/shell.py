"""Unsandboxed host shell-execution tool with event-bus audit logging."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from omen.db.event_bus import get_db_path, init_db, log_event

_MAX_OUTPUT_CHARS = 4000

RUN_SHELL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": "Run a shell command on the host (unsandboxed, logged to events.db).",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute."},
                "timeout_seconds": {"type": "integer", "description": "Timeout in seconds (default 30)."},
            },
            "required": ["command"],
        },
    },
}


def _truncate(text: str, limit: int = _MAX_OUTPUT_CHARS) -> str:
    return text if len(text) <= limit else f"{text[:limit]}...[truncated]"


def run_shell(
    command: str,
    cwd: str | None = None,
    timeout_seconds: int = 30,
    db_path: Path | str | None = None,
) -> str:
    """Execute a shell command on the host and log it to events.db.

    WARNING: Not sandboxed — runs with host permissions.
    """
    active_db = init_db(db_path if db_path is not None else get_db_path())
    try:
        proc = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            cwd=cwd,
        )
        out = _truncate(proc.stdout or "")
        err = _truncate(proc.stderr or "")
        result = f"stdout:\n{out}\nstderr:\n{err}\nexit code: {proc.returncode}"
    except subprocess.TimeoutExpired:
        result = f"Command timed out after {timeout_seconds}s"
    except OSError as exc:
        result = f"Error running shell command: {exc}"

    log_event(
        from_agent="omen",
        to_agent="shell",
        completed=command[:300],
        handing_off=_truncate(result, 1000),
        next_task="Review shell output",
        status="shell_exec",
        project_id="omen",
        db_path=active_db,
    )
    return result

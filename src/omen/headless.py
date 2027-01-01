"""Headless unattended entry point for Omen (Brick 16)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omen.agents.researcher import run_researcher
from omen.db.event_bus import get_db_path, init_db, log_event
from omen.memory.store import append_memory


def run_headless(
    prompt: str,
    env_path: str | None = None,
    client: Any = None,
    model: str | None = None,
    db_path: Path | str | None = None,
) -> str:
    """Run Omen headlessly without interactive stdin, logging start/end to events.db."""
    resolved_env = Path(env_path) if env_path is not None else None
    active_db = init_db(db_path if db_path is not None else get_db_path(resolved_env))

    log_event(
        from_agent="headless",
        to_agent="omen",
        completed="",
        handing_off=prompt[:300],
        next_task="Run headless researcher",
        status="in_progress",
        project_id="omen",
        db_path=active_db,
    )
    try:
        result = run_researcher(
            prompt,
            project_id="omen",
            client=client,
            model=model,
            db_path=active_db,
            env_path=resolved_env,
        )
    except Exception as exc:
        log_event(
            from_agent="omen",
            to_agent="headless",
            completed=prompt[:300],
            handing_off=f"FAILED: {exc}",
            next_task="Inspect headless failure",
            status="conflict",
            project_id="omen",
            db_path=active_db,
        )
        raise

    append_memory(
        "projects",
        f"Headless: {prompt[:150]}\nOutcome: {result[:400]}",
        docs_dir=active_db.parent / "memory",
        chroma_dir=active_db.parent / "chroma",
    )
    log_event(
        from_agent="omen",
        to_agent="headless",
        completed=prompt[:300],
        handing_off=result[:500],
        next_task="Headless cycle complete",
        status="done",
        project_id="omen",
        db_path=active_db,
    )
    return result

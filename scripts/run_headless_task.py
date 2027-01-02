"""CLI wrapper for running Omen headlessly (e.g., from Windows Task Scheduler)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from omen.agents.researcher import RESEARCH_PROMPT, run_researcher
from omen.db.event_bus import get_db_path, init_db, log_event
from omen.memory.store import append_memory


def main(argv: list[str] | None = None, client: Any = None, db_path: Path | str | None = None) -> int:
    """Parse CLI args, run the selected headless mode, log to events.db, and return 0/1."""
    parser = argparse.ArgumentParser(description="Run Omen headless tasks.")
    parser.add_argument("--mode", choices=["research"], required=True, help="Headless execution mode.")
    parser.add_argument("--env-path", default=None, help="Optional path to .env file.")
    args = parser.parse_args(argv)

    env_path = Path(args.env_path) if args.env_path else None
    active_db = init_db(db_path if db_path is not None else get_db_path(env_path))

    log_event(
        from_agent="cli",
        to_agent="omen",
        completed="",
        handing_off=f"mode={args.mode}",
        next_task="Execute headless task",
        status="in_progress",
        project_id="omen",
        db_path=active_db,
    )
    try:
        output = run_researcher(
            RESEARCH_PROMPT,
            project_id="omen",
            client=client,
            db_path=active_db,
            env_path=env_path,
        )
    except Exception as exc:
        log_event(
            from_agent="omen",
            to_agent="cli",
            completed=f"mode={args.mode}",
            handing_off=f"FAILED: {exc}",
            next_task="Inspect headless CLI failure",
            status="conflict",
            project_id="omen",
            db_path=active_db,
        )
        print(f"Headless task failed: {exc}", file=sys.stderr)
        return 1

    append_memory(
        "projects",
        f"Headless ({args.mode}): {output[:400]}",
        docs_dir=active_db.parent / "memory",
        chroma_dir=active_db.parent / "chroma",
    )
    log_event(
        from_agent="omen",
        to_agent="cli",
        completed=f"mode={args.mode}",
        handing_off=output[:500],
        next_task="Headless task finished",
        status="done",
        project_id="omen",
        db_path=active_db,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

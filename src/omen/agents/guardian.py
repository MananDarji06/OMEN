"""Deterministic Guardian agent: checks conflicts, failed tasks, and tracked .env."""

from __future__ import annotations

import subprocess
from contextlib import closing
from pathlib import Path

from omen import PROJECT_ROOT as BASE_DIR
from omen.db.event_bus import detect_conflicts, get_db_path, init_db, log_event
from omen.db.task_queue import get_connection as get_tasks_connection
from omen.db.task_queue import init_tasks_db
from omen.security.rule_guard import update_protected_file


def _check_tracked_env(repo_dir: Path) -> list[str]:
    """Return findings if .env is tracked by git in `repo_dir`; ignore non-git dirs."""
    try:
        proc = subprocess.run(
            ["git", "ls-files"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return []
    if proc.returncode != 0:
        return []
    leaked = [line.strip() for line in proc.stdout.splitlines() if Path(line.strip()).name == ".env"]
    return [f"Leaked secret file tracked in git: {path}" for path in leaked]


def _check_failed_tasks(tasks_db: Path) -> list[str]:
    """Return findings for all tasks currently marked 'failed' in tasks.db."""
    with closing(get_tasks_connection(tasks_db)) as conn:
        rows = conn.execute(
            "SELECT id, agent_required, payload FROM tasks WHERE status = 'failed' ORDER BY id ASC"
        ).fetchall()
    return [f"Failed task #{r['id']} ({r['agent_required']}): {r['payload']}" for r in rows]


def _resolve_agents_file(repo_dir: Path, agents_path: Path | str | None) -> Path:
    """Resolve target AGENTS.md path under `repo_dir`."""
    if agents_path is not None:
        return Path(agents_path)
    docs_agents = repo_dir / "docs" / "AGENTS.md"
    return docs_agents if docs_agents.exists() else (repo_dir / "AGENTS.md")


def run_guardian(
    project_id: str = "omen",
    db_path: Path | str | None = None,
    tasks_db_path: Path | str | None = None,
    env_path: Path | None = None,
    repo_dir: Path | str | None = None,
    agents_path: Path | str | None = None,
    auto_remediate: bool = True,
) -> str:
    """Run deterministic Guardian checks, log findings, and update AGENTS.md."""
    active_db = init_db(db_path if db_path is not None else get_db_path(env_path))
    active_tasks_db = init_tasks_db(tasks_db_path, env_path=env_path)
    active_repo = Path(repo_dir).resolve() if repo_dir is not None else BASE_DIR

    conflicts = detect_conflicts(project_id=project_id, db_path=active_db)
    findings: list[str] = [
        f"Unresolved conflict #{c['id']} ({c['from_agent']}->{c['to_agent']}): "
        f"{c['handing_off'] or c['next_task'] or 'unspecified'}"
        for c in conflicts
    ]
    findings.extend(_check_failed_tasks(active_tasks_db))
    findings.extend(_check_tracked_env(active_repo))

    if not findings:
        summary = "Guardian clean: 0 unresolved conflicts, 0 failed tasks, no tracked .env."
        log_event(
            from_agent="guardian",
            to_agent="omen",
            completed="guardian check",
            handing_off=summary,
            next_task="Continue normal operations",
            status="done",
            project_id=project_id,
            db_path=active_db,
        )
        return summary

    target_agents = _resolve_agents_file(active_repo, agents_path)
    for finding in findings:
        log_event(
            from_agent="guardian",
            to_agent="omen",
            completed="guardian check",
            handing_off=finding,
            next_task="Resolve guardian finding",
            status="conflict",
            project_id=project_id,
            db_path=active_db,
        )
        if auto_remediate:
            update_protected_file(
                target_agents,
                f"- [Guardian] {finding}",
                reason="guardian finding",
                repo_dir=active_repo,
            )

    return f"Guardian flagged {len(findings)} finding(s):\n" + "\n".join(f"- {f}" for f in findings)

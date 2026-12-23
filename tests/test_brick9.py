"""Tests for Brick 9: agent_required queue filter and deterministic Guardian agent."""

from __future__ import annotations

import subprocess
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock

from omen import main as chat
from omen.agents.guardian import run_guardian
from omen.db.event_bus import get_recent_events
from omen.db.task_queue import claim_next_task, enqueue_task, get_connection


def _init_git_repo(repo: Path) -> Path:
    """Create a throwaway git repo with initial AGENTS.md commit."""
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@omen.local"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Omen Test"], cwd=repo, check=True, capture_output=True)
    agents_file = repo / "AGENTS.md"
    agents_file.write_text("# Rules\n", encoding="utf-8")
    subprocess.run(["git", "add", "AGENTS.md"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    return agents_file


def test_claim_next_task_filters_by_agent_required(tmp_path):
    """claim_next_task('yasman', agent_required='coder') only claims coder rows."""
    tasks_db = tmp_path / "tasks.db"
    enqueue_task("omen", "analyst", "analyze logs", priority=9, assigned_machine="yasman", db_path=tasks_db)
    enqueue_task("omen", "coder", "write api.py", priority=5, assigned_machine="yasman", db_path=tasks_db)

    claimed = claim_next_task("yasman", agent_required="coder", db_path=tasks_db)
    assert claimed is not None
    assert claimed["agent_required"] == "coder"
    assert claimed["payload"] == "write api.py"
    assert claim_next_task("yasman", agent_required="coder", db_path=tasks_db) is None

    with closing(get_connection(tasks_db)) as conn:
        analyst_row = conn.execute("SELECT status FROM tasks WHERE agent_required = 'analyst'").fetchone()
    assert analyst_row["status"] == "queued"


def test_guardian_flags_tracked_env_and_commits_agents_md(tmp_path):
    """Tracked .env in a git repo is flagged, logged as conflict, and committed to AGENTS.md."""
    repo = tmp_path / "repo"
    agents_file = _init_git_repo(repo)
    (repo / ".env").write_text("SECRET=123\n", encoding="utf-8")
    subprocess.run(["git", "add", ".env"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "oops tracked env"], cwd=repo, check=True, capture_output=True)

    events_db = tmp_path / "events.db"
    tasks_db = tmp_path / "tasks.db"
    report = run_guardian(db_path=events_db, tasks_db_path=tasks_db, repo_dir=repo)

    assert "Leaked secret file tracked in git: .env" in report
    assert "Leaked secret file tracked in git: .env" in agents_file.read_text(encoding="utf-8")
    log = subprocess.run(["git", "log", "-1", "--pretty=%s"], cwd=repo, check=True, capture_output=True, text=True)
    assert log.stdout.strip() == "guard: update AGENTS.md (guardian finding)"

    events = get_recent_events(limit=5, db_path=events_db)
    assert events[0]["from_agent"] == "guardian"
    assert events[0]["to_agent"] == "omen"
    assert events[0]["status"] == "conflict"


def test_guardian_clean_repo_logs_done_without_writing_agents(tmp_path):
    """Clean repo with no conflicts/failures writes nothing to AGENTS.md and logs done."""
    repo = tmp_path / "clean_repo"
    agents_file = _init_git_repo(repo)
    events_db = tmp_path / "events.db"
    tasks_db = tmp_path / "tasks.db"

    report = run_guardian(db_path=events_db, tasks_db_path=tasks_db, repo_dir=repo)

    assert "Guardian clean" in report
    assert agents_file.read_text(encoding="utf-8") == "# Rules\n"
    log = subprocess.run(["git", "log", "-1", "--pretty=%s"], cwd=repo, check=True, capture_output=True, text=True)
    assert log.stdout.strip() == "init"
    events = get_recent_events(limit=5, db_path=events_db)
    assert events[0]["from_agent"] == "guardian"
    assert events[0]["status"] == "done"


def test_guardian_repl_command_in_main(tmp_path, monkeypatch):
    """Verify /guardian command in main.py runs Guardian and synthesizes via Omen."""
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    monkeypatch.setattr(chat, "run_guardian", lambda **kw: "Guardian clean: all good.")

    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": "Sab clear hai bhai."}}
    inputs = iter(["/guardian", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    chat.run_chat(
        client=mock_client,
        model="gemma3:4b",
        soul_path=soul_file,
        db_path=tmp_path / "events.db",
        tasks_db_path=tmp_path / "tasks.db",
    )

    assert mock_client.chat.call_count == 1
    sent_prompt = mock_client.chat.call_args.kwargs["messages"][-2]["content"]
    assert "Guardian clean: all good." in sent_prompt

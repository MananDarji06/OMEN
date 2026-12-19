"""Tests for Option B: live state grounding, Markdown memory, and rule guard."""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock

import pytest

from omen import main as chat
from omen.db.event_bus import get_system_state_summary, init_db, log_event
from omen.memory.store import append_memory, retrieve_memories
from omen.security.rule_guard import update_protected_file


def test_live_state_summary_empty_and_populated(tmp_path):
    db_file = init_db(tmp_path / "events.db")
    assert get_system_state_summary(db_path=db_file) == "No active tasks or recent agent handoffs."

    log_event("omen", "coder", completed="Built router", status="done", project_id="omen", db_path=db_file)
    log_event("coder", "omen", completed="Merge issue", status="conflict", project_id="omen", db_path=db_file)
    summary = get_system_state_summary(db_path=db_file)
    lines = summary.splitlines()
    assert len(lines) == 3
    assert "coder->omen(conflict)" in lines[0]
    assert "project=omen" in lines[1]
    assert "#2 omen" in lines[2]


def test_chat_injects_live_system_state_into_system_prompt(tmp_path, monkeypatch):
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    db_file = init_db(tmp_path / "events.db")
    log_event("omen", "coder", completed="Fixed WAL bus", status="done", project_id="omen", db_path=db_file)

    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": "Sab set hai."}}
    inputs = iter(["status?", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    chat.run_chat(client=mock_client, model="gemma3:4b", soul_path=soul_file, db_path=db_file)

    sys_prompt = mock_client.chat.call_args.kwargs["messages"][0]["content"]
    assert "[LIVE SYSTEM STATE]" in sys_prompt
    assert "ONLY reference tasks, events, or agents explicitly listed in [LIVE SYSTEM STATE]" in sys_prompt
    assert "Fixed WAL bus" in sys_prompt


def test_markdown_memory_save_and_retrieve(tmp_path):
    docs_dir = tmp_path / "docs"
    chroma_dir = tmp_path / "chroma"

    pref_md = append_memory("preferences", "Manan prefers Mumbai Hinglish replies", docs_dir=docs_dir, chroma_dir=chroma_dir)
    append_memory("projects", "Omen Brick 4 uses qwen2.5-coder:7b", docs_dir=docs_dir, chroma_dir=chroma_dir)

    assert pref_md.name == "preferences.md"
    assert "Manan prefers Mumbai Hinglish replies" in pref_md.read_text(encoding="utf-8")
    assert (docs_dir / "conversations.md").exists()
    assert (docs_dir / "people.md").exists()

    hits = retrieve_memories("Hinglish replies", k=3, docs_dir=docs_dir, chroma_dir=chroma_dir)
    assert len(hits) >= 1
    assert hits[0]["collection"] == "preferences"
    assert "Mumbai Hinglish" in hits[0]["text"]


def test_chat_remember_command_saves_and_grounds_next_turn(tmp_path, monkeypatch):
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    db_file = init_db(tmp_path / "events.db")

    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": "Got it, concise pytest."}}
    inputs = iter(["/remember Manan likes concise pytest examples", "pytest tips?", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    chat.run_chat(client=mock_client, model="gemma3:4b", soul_path=soul_file, db_path=db_file)

    sys_prompt = mock_client.chat.call_args.kwargs["messages"][0]["content"]
    assert "[RELEVANT MEMORY]" in sys_prompt
    assert "Manan likes concise pytest examples" in sys_prompt


def test_update_protected_file_blocks_env_and_commits_allowed_rule(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("OMEN_MODEL=gemma3:4b\n", encoding="utf-8")
    with pytest.raises(PermissionError):
        update_protected_file(env_file, "BAD=1", "should fail")

    non_git_agents = tmp_path / "plain" / "AGENTS.md"
    non_git_agents.parent.mkdir()
    non_git_agents.write_text("# Rules\n", encoding="utf-8")
    update_protected_file(non_git_agents, "- Keep modules small.", "non-git test")
    assert "- Keep modules small." in non_git_agents.read_text(encoding="utf-8")

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@omen.local"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Omen Test"], cwd=repo, check=True, capture_output=True)
    agents_file = repo / "AGENTS.md"
    agents_file.write_text("# Rules\n", encoding="utf-8")
    subprocess.run(["git", "add", "AGENTS.md"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    update_protected_file(agents_file, "- Never leak secrets.", "guardian lesson", repo_dir=repo)
    assert "- Never leak secrets." in agents_file.read_text(encoding="utf-8")
    log = subprocess.run(["git", "log", "-1", "--pretty=%s"], cwd=repo, check=True, capture_output=True, text=True)
    assert log.stdout.strip() == "guard: update AGENTS.md (guardian lesson)"

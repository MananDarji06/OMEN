"""Shared pytest fixtures for Omen tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_events_db(tmp_path, monkeypatch) -> None:
    """Keep tests isolated from workspace data/events.db and memory/docs by default."""
    monkeypatch.setenv("EVENTS_DB_PATH", str(tmp_path / "events.db"))
    monkeypatch.setenv("TASKS_DB_PATH", str(tmp_path / "tasks.db"))
    monkeypatch.setattr("omen.memory.store.DEFAULT_DOCS_DIR", tmp_path / "memory_docs")
    monkeypatch.setattr("omen.memory.store.DEFAULT_CHROMA_DIR", tmp_path / "chroma")

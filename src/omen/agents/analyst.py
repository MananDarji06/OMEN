"""Analyst worker agent (Brick 15): verifies numeric and data claims via Python execution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ollama

from omen.agents._tool_loop import run_tool_loop
from omen.agents.coder import _load_env_var
from omen.db.event_bus import get_db_path, init_db, log_event
from omen.network.yasman_bridge import get_yasman_url
from omen.tools import ANALYST_TOOLS, execute_analyst_tool

DEFAULT_ANALYST_MODEL = "nemotron-3-nano:4b"

ANALYST_SYSTEM_PROMPT = (
    "You are Omen's Analyst agent. Always run Python code via run_python to compute and "
    "verify any numeric, statistical, or data claim before stating it as fact. "
    "You may inspect files with read_file and list_files, but never edit repository files. "
    "Return concise, verified technical findings with zero conversational fluff."
)


def get_analyst_model(env_path: Path | None = None) -> str:
    """Return configured ANALYST_MODEL or fall back to DEFAULT_ANALYST_MODEL."""
    return _load_env_var("ANALYST_MODEL", env_path=env_path) or DEFAULT_ANALYST_MODEL


def run_analyst(
    task: str,
    project_id: str = "omen",
    client: Any = None,
    model: str | None = None,
    db_path: Path | str | None = None,
    env_path: Path | None = None,
    workspace_root: Path | None = None,
    max_iterations: int = 10,
) -> str:
    """Delegate an analysis task to Analyst via shared tool-calling loop."""
    clean_task = task.strip()
    if not clean_task:
        raise ValueError("Analyst task must not be empty.")

    active_model = model or get_analyst_model(env_path=env_path)
    active_db = init_db(db_path if db_path is not None else get_db_path(env_path))
    active_client = (
        client if client is not None else ollama.Client(host=get_yasman_url(env_path=env_path))
    )

    log_event(
        from_agent="omen",
        to_agent="analyst",
        completed="",
        handing_off=clean_task,
        next_task=clean_task,
        status="in_progress",
        project_id=project_id,
        db_path=active_db,
    )

    result = run_tool_loop(
        client=active_client,
        model=active_model,
        system_prompt=ANALYST_SYSTEM_PROMPT,
        user_task=clean_task,
        tools=ANALYST_TOOLS,
        tool_executor=lambda name, args: execute_analyst_tool(name, args, workspace_root=workspace_root),
        max_iterations=max_iterations,
    )

    log_event(
        from_agent="analyst",
        to_agent="omen",
        completed=clean_task,
        handing_off=result,
        next_task="Synthesize response for user",
        status="done",
        project_id=project_id,
        db_path=active_db,
    )
    return result

"""Researcher worker agent (Brick 16): web fetch + low-risk shell checks via tool loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import ollama

from omen.agents._tool_loop import run_tool_loop
from omen.agents.coder import _load_env_var
from omen.db.event_bus import get_db_path, init_db, log_event
from omen.network.yasman_bridge import get_yasman_url
from omen.tools.shell import RUN_SHELL_SCHEMA, run_shell
from omen.tools.web import FETCH_URL_SCHEMA, fetch_url

DEFAULT_RESEARCHER_MODEL = "qwen2.5:3b"

RESEARCH_PROMPT = (
    "Evaluate whether github.com/context-dot-dev/blood-browser is worth adopting "
    "as Omen's web-fetch tool, replacing the static-HTML-only fetch_url. "
    "Fetch its README. Check this machine: is `node`/`npx` available? "
    "Is this Windows (native CLI is experimental, needs AVX2; full capability "
    "needs WSL or Docker)? Note that this project currently avoids Docker for "
    "agent tool execution. Conclude with one of: ADOPT (works natively, no "
    "Docker needed), DEFER (needs WSL/Docker, revisit later), or SHELVE (not "
    "worth the friction). Write your reasoning, not just the verdict."
)

RESEARCHER_SYSTEM_PROMPT = (
    "You are Omen's Researcher agent. Investigate questions using fetch_url and verify "
    "environment facts or low-risk setup checks (e.g., tool availability, versions, config) "
    "with run_shell. Never touch protected files (.env, AGENTS.md, soul.md). "
    "Always include clear reasoning and evidence alongside your verdict."
)

RESEARCHER_TOOLS: list[dict[str, Any]] = [FETCH_URL_SCHEMA, RUN_SHELL_SCHEMA]


def get_researcher_model(env_path: Path | None = None) -> str:
    """Return configured RESEARCHER_MODEL or fall back to DEFAULT_RESEARCHER_MODEL."""
    return _load_env_var("RESEARCHER_MODEL", env_path=env_path) or DEFAULT_RESEARCHER_MODEL


def _execute_researcher_tool(
    name: str,
    arguments: dict[str, Any] | str,
    db_path: Path | str | None = None,
) -> str:
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments)
        except json.JSONDecodeError as exc:
            return f"Error: Invalid JSON arguments for '{name}': {exc}"
    else:
        args = dict(arguments or {})

    if name == "fetch_url":
        return fetch_url(
            str(args.get("url", "")),
            max_chars=int(args.get("max_chars", 4000)),
            backend=str(args.get("backend", "auto")),
            db_path=db_path,
        )
    if name == "run_shell":
        return run_shell(
            str(args.get("command", "")),
            timeout_seconds=int(args.get("timeout_seconds", 30)),
            db_path=db_path,
        )
    return f"Error: Unknown tool '{name}'"


def run_researcher(
    user_input: str,
    project_id: str = "omen",
    client: Any = None,
    model: str | None = None,
    db_path: Path | str | None = None,
    env_path: Path | None = None,
    max_iterations: int = 10,
) -> str:
    """Delegate a research task to Researcher via shared tool-calling loop."""
    clean_task = user_input.strip()
    if not clean_task:
        raise ValueError("Researcher task must not be empty.")

    resolved_env = Path(env_path) if env_path is not None else None
    active_model = model or get_researcher_model(env_path=resolved_env)
    active_db = init_db(db_path if db_path is not None else get_db_path(resolved_env))
    active_client = (
        client if client is not None else ollama.Client(host=get_yasman_url(env_path=resolved_env))
    )

    log_event(
        from_agent="omen",
        to_agent="researcher",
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
        system_prompt=RESEARCHER_SYSTEM_PROMPT,
        user_task=clean_task,
        tools=RESEARCHER_TOOLS,
        tool_executor=lambda name, args: _execute_researcher_tool(name, args, db_path=active_db),
        max_iterations=max_iterations,
    )

    log_event(
        from_agent="researcher",
        to_agent="omen",
        completed=clean_task,
        handing_off=result,
        next_task="Synthesize response for user",
        status="done",
        project_id=project_id,
        db_path=active_db,
    )
    return result

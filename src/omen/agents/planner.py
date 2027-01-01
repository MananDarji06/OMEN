"""Planner agent: breaks coding tasks into 1-5 queued subtasks for Coder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import ollama

from omen.agents._tool_loop import run_tool_loop
from omen.agents.coder import _load_env_var, get_coder_model
from omen.db.event_bus import get_db_path, init_db, log_event
from omen.db.task_queue import enqueue_task
from omen.network.yasman_bridge import get_yasman_url

MAX_SUBTASKS = 5

PLANNER_SYSTEM_PROMPT = (
    "You are Omen's Planner agent. Break the incoming task into 1-5 concrete, "
    "independently-executable subtasks and pick the right agent ('coder', 'analyst', or 'researcher') "
    "for each. Call enqueue_subtask once per subtask (never more than 5). "
    "Once all subtasks are enqueued, reply with a brief summary."
)

PLANNER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "enqueue_subtask",
            "description": "Enqueue one concrete subtask for Coder, Analyst, or Researcher on YasMan.",
            "parameters": {
                "type": "object",
                "properties": {
                    "payload": {"type": "string", "description": "Concrete subtask."},
                    "priority": {"type": "integer", "description": "Priority 1-10 (default 5)."},
                    "agent": {
                        "type": "string",
                        "enum": ["coder", "analyst", "researcher"],
                        "description": (
                            "Which agent handles this subtask: coder for writing/editing code or files, "
                            "analyst for data analysis/computation without editing the repo, or "
                            "researcher for web research and environment/tool evaluation."
                        ),
                    },
                },
                "required": ["payload"],
            },
        },
    }
]


def get_planner_model(env_path: Path | None = None) -> str:
    """Return configured PLANNER_MODEL or fall back to CODER_MODEL."""
    return _load_env_var("PLANNER_MODEL", env_path=env_path) or get_coder_model(env_path=env_path)


def run_planner(
    task: str,
    project_id: str = "omen",
    client: Any = None,
    model: str | None = None,
    db_path: Path | str | None = None,
    env_path: Path | None = None,
    tasks_db_path: Path | str | None = None,
) -> str:
    """Break `task` into 1-5 queued subtasks for Coder and log bus events."""
    clean_task = task.strip()
    if not clean_task:
        raise ValueError("Planner task must not be empty.")

    active_model = model or get_planner_model(env_path=env_path)
    active_db = init_db(db_path if db_path is not None else get_db_path(env_path))
    active_client = (
        client if client is not None else ollama.Client(host=get_yasman_url(env_path=env_path))
    )

    log_event(
        from_agent="omen",
        to_agent="planner",
        completed="",
        handing_off=clean_task,
        next_task=clean_task,
        status="in_progress",
        project_id=project_id,
        db_path=active_db,
    )

    enqueued_count = 0

    def _execute_planner_tool(name: str, raw_args: Any) -> str:
        nonlocal enqueued_count
        if name != "enqueue_subtask":
            return f"Error: Unknown tool '{name}'"
        if enqueued_count >= MAX_SUBTASKS:
            return f"Error: Maximum of {MAX_SUBTASKS} subtasks reached."
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                return f"Error: Invalid JSON arguments: {exc}"
        else:
            args = dict(raw_args or {})
        subtask_payload = str(args.get("payload", "")).strip()
        if not subtask_payload:
            return "Error: Subtask payload must not be empty."
        priority = int(args.get("priority", 5))
        agent = str(args.get("agent") or "coder").strip().lower()
        if agent not in ("coder", "analyst", "researcher"):
            agent = "coder"
        task_id = enqueue_task(
            project_id,
            agent,
            subtask_payload,
            priority=priority,
            assigned_machine="yasman",
            db_path=tasks_db_path,
            env_path=env_path,
        )
        enqueued_count += 1
        return f"Enqueued {agent} subtask #{task_id} (priority={priority})"

    result = run_tool_loop(
        client=active_client,
        model=active_model,
        system_prompt=PLANNER_SYSTEM_PROMPT,
        user_task=clean_task,
        tools=PLANNER_TOOLS,
        tool_executor=_execute_planner_tool,
    )

    log_event(
        from_agent="planner",
        to_agent="omen",
        completed=clean_task,
        handing_off=result,
        next_task="Execute queued subtasks",
        status="done",
        project_id=project_id,
        db_path=active_db,
    )
    return result

"""Coder worker agent (Brick 4) using Qwen2.5-Coder with keep_alive=0."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import ollama

from omen import PROJECT_ROOT as BASE_DIR
from omen.db.event_bus import get_db_path, init_db, log_event
from omen.network.yasman_bridge import get_yasman_url
from omen.tools import CODER_TOOLS, execute_tool_call

DEFAULT_CODER_MODEL = "qwen2.5-coder:7b"

CODER_SYSTEM_PROMPT = (
    "You are Omen's Coder agent. Return clean, working code and concise "
    "technical explanations. Zero conversational fluff, greetings, or stage directions."
)


def _load_env_var(key: str, env_path: Path | None = None) -> str:
    """Read `key` from os.environ or fall back to parsing .env."""
    value = os.environ.get(key, "").strip()
    if value:
        return value
    path = env_path or (BASE_DIR / ".env")
    if not path.exists():
        return ""
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        env_key, env_val = line.split("=", 1)
        if env_key.strip() == key:
            return env_val.strip().strip('"').strip("'")
    return ""


def get_coder_model(env_path: Path | None = None) -> str:
    """Return configured CODER_MODEL or fall back to DEFAULT_CODER_MODEL."""
    return _load_env_var("CODER_MODEL", env_path=env_path) or DEFAULT_CODER_MODEL


def _extract_content(response: Any) -> str:
    """Extract assistant text from either an ollama response object or dict."""
    if isinstance(response, dict):
        return response.get("message", {}).get("content", "") or ""
    return getattr(response.message, "content", "") or ""


def _extract_tool_calls(response: Any) -> list[Any]:
    """Extract tool_calls list from either an ollama response object or dict."""
    if isinstance(response, dict):
        return list(response.get("message", {}).get("tool_calls") or [])
    return list(getattr(response.message, "tool_calls", None) or [])


def _parse_tool_call(tc: Any) -> tuple[str, Any]:
    """Return (tool_name, arguments) from a dict or ollama ToolCall object."""
    fn = tc["function"] if isinstance(tc, dict) else tc.function
    name = fn["name"] if isinstance(fn, dict) else fn.name
    args = fn.get("arguments", {}) if isinstance(fn, dict) else fn.arguments
    return name, args


def run_coder(
    task: str,
    project_id: str = "omen",
    client: Any = None,
    model: str | None = None,
    db_path: Path | str | None = None,
    env_path: Path | None = None,
    workspace_root: Path | None = None,
    max_iterations: int = 10,
) -> str:
    """Delegate a coding task to Coder with tool-calling loop and keep_alive=0."""
    clean_task = task.strip()
    if not clean_task:
        raise ValueError("Coder task must not be empty.")

    active_model = model or get_coder_model(env_path=env_path)
    active_db = init_db(db_path if db_path is not None else get_db_path(env_path))
    active_client = (
        client
        if client is not None
        else ollama.Client(host=get_yasman_url(env_path=env_path))
    )

    log_event(
        from_agent="omen",
        to_agent="coder",
        completed="",
        handing_off=clean_task,
        next_task=clean_task,
        status="in_progress",
        project_id=project_id,
        db_path=active_db,
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": CODER_SYSTEM_PROMPT},
        {"role": "user", "content": clean_task},
    ]
    result = ""
    for _ in range(max_iterations):
        response = active_client.chat(
            model=active_model,
            messages=list(messages),
            tools=CODER_TOOLS,
            keep_alive="5m",
        )
        result = _extract_content(response)
        tool_calls = _extract_tool_calls(response)
        if not tool_calls:
            break
        messages.append({"role": "assistant", "content": result, "tool_calls": tool_calls})
        for tc in tool_calls:
            name, args = _parse_tool_call(tc)
            tool_output = execute_tool_call(name, args, workspace_root=workspace_root)
            messages.append({"role": "tool", "content": tool_output})

    # Unload the model from VRAM once the tool-calling loop finishes.
    active_client.chat(model=active_model, messages=[], keep_alive=0)

    log_event(
        from_agent="coder",
        to_agent="omen",
        completed=clean_task,
        handing_off=result,
        next_task="Synthesize response for user",
        status="done",
        project_id=project_id,
        db_path=active_db,
    )
    return result

"""Read-only git visibility tools for Coder (excludes commit/push by design)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from omen import PROJECT_ROOT

_MAX_OUTPUT_CHARS = 4000

GIT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Show unstaged git diff in the repository (read-only).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_log",
            "description": "Show recent git commit log entries (read-only).",
            "parameters": {
                "type": "object",
                "properties": {"n": {"type": "integer", "description": "Number of commits (default 10)."}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_status",
            "description": "Show git working tree status (read-only).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def _run_git(args: list[str], cwd: str | None = None) -> str:
    work_dir = Path(cwd) if cwd is not None else PROJECT_ROOT
    try:
        proc = subprocess.run(["git", *args], cwd=work_dir, capture_output=True, text=True, check=False)
    except OSError as exc:
        return f"Error running git: {exc}"
    out = (proc.stdout or proc.stderr or "").strip()
    if not out:
        return "(clean)" if args[0] == "status" else "(no output)"
    return out if len(out) <= _MAX_OUTPUT_CHARS else f"{out[:_MAX_OUTPUT_CHARS]}...[truncated]"


def git_diff(cwd: str | None = None) -> str:
    """Return read-only `git diff` output."""
    return _run_git(["diff"], cwd=cwd)


def git_log(n: int = 10, cwd: str | None = None) -> str:
    """Return read-only `git log --oneline -n <n>` output."""
    return _run_git(["log", "--oneline", f"-n{int(n)}"], cwd=cwd)


def git_status(cwd: str | None = None) -> str:
    """Return read-only `git status --short` output."""
    return _run_git(["status", "--short"], cwd=cwd)


def execute_git_tool(name: str, args: dict[str, Any], workspace_root: Path | None = None) -> str:
    """Dispatch read-only git tool calls."""
    cwd = str(workspace_root) if workspace_root is not None else None
    if name == "git_diff":
        return git_diff(cwd=cwd)
    if name == "git_log":
        return git_log(n=int(args.get("n", 10)), cwd=cwd)
    if name == "git_status":
        return git_status(cwd=cwd)
    return f"Error: Unknown git tool '{name}'"

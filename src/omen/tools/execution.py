"""Python execution tool and toolset for Omen's Analyst agent."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from omen import PROJECT_ROOT
from omen.tools.filesystem import CODER_TOOLS, execute_tool_call

DEFAULT_SCRATCH_DIR = PROJECT_ROOT / "data" / "analyst_scratch"
_MAX_OUTPUT_CHARS = 4000

RUN_PYTHON_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": "Execute a Python snippet in a scratch directory and return stdout, stderr, and exit code.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python source code to execute."},
                "timeout_seconds": {"type": "integer", "description": "Execution timeout in seconds (default 10)."},
            },
            "required": ["code"],
        },
    },
}

ANALYST_TOOLS: list[dict[str, Any]] = [
    RUN_PYTHON_SCHEMA,
    *[t for t in CODER_TOOLS if t["function"]["name"] in ("read_file", "list_files")],
]


def _truncate(text: str, limit: int = _MAX_OUTPUT_CHARS) -> str:
    return text if len(text) <= limit else f"{text[:limit]}...[truncated]"


def run_python(
    code: str,
    workspace_root: Path | str | None = None,
    timeout_seconds: int = 10,
) -> str:
    """Write `code` to a temp .py file inside workspace_root, run it, and return output."""
    root = Path(workspace_root).resolve() if workspace_root is not None else DEFAULT_SCRATCH_DIR
    root.mkdir(parents=True, exist_ok=True)
    script_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", dir=root, delete=False, encoding="utf-8"
        ) as fh:
            fh.write(code)
            script_path = Path(fh.name)
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            cwd=root,
        )
        out = _truncate(proc.stdout or "")
        err = _truncate(proc.stderr or "")
        return f"stdout:\n{out}\nstderr:\n{err}\nexit code: {proc.returncode}"
    except subprocess.TimeoutExpired:
        return f"Execution timed out after {timeout_seconds}s"
    finally:
        if script_path is not None:
            script_path.unlink(missing_ok=True)


def execute_analyst_tool(
    name: str,
    arguments: dict[str, Any] | str,
    workspace_root: Path | None = None,
) -> str:
    """Dispatch Analyst tool calls (run_python, read_file, list_files; never write_file)."""
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments)
        except json.JSONDecodeError as exc:
            return f"Error: Invalid JSON arguments for '{name}': {exc}"
    else:
        args = dict(arguments or {})

    if name == "run_python":
        return run_python(
            args.get("code", ""),
            workspace_root=workspace_root,
            timeout_seconds=int(args.get("timeout_seconds", 10)),
        )
    if name in ("read_file", "list_files"):
        return execute_tool_call(name, args, workspace_root=workspace_root)
    return f"Error: Unknown tool '{name}'"

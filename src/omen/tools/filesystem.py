"""Filesystem tool schemas and executors for Omen's Coder agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omen import PROJECT_ROOT
from omen.tools.git_ops import GIT_TOOLS, execute_git_tool

PROTECTED_NAMES = {"agents.md", "soul.md", ".env"}

CODER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the UTF-8 contents of a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative or workspace file path."}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write UTF-8 content to a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative or workspace file path."},
                    "content": {"type": "string", "description": "Full text content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and directories at a path inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Directory path (default '.')."}},
                "required": ["path"],
            },
        },
    },
    *GIT_TOOLS,
]

def _resolve_safe_path(raw_path: str, workspace_root: Path | None = None) -> Path:
    """Resolve `raw_path` within `workspace_root`, rejecting path traversal."""
    root = (workspace_root or PROJECT_ROOT).resolve()
    candidate = Path(raw_path)
    target = (candidate if candidate.is_absolute() else (root / candidate)).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Access denied: '{raw_path}' is outside workspace root.") from exc
    return target


def _is_secret_path(target: Path, root: Path) -> bool:
    """Block reading or writing secret files such as .env."""
    rel_parts = [p.lower() for p in target.relative_to(root).parts]
    return target.name.lower() == ".env" or ".env" in rel_parts


def _is_protected_path(target: Path, root: Path) -> bool:
    """Block writes to protected rule/identity/secret paths."""
    rel_parts = [p.lower() for p in target.relative_to(root).parts]
    return (
        _is_secret_path(target, root)
        or target.name.lower() in PROTECTED_NAMES
        or ".git" in rel_parts
        or "rules" in rel_parts
    )
def read_file(path: str, workspace_root: Path | None = None) -> str:
    """Read a workspace file and return its contents or an error message."""
    try:
        root = (workspace_root or PROJECT_ROOT).resolve()
        target = _resolve_safe_path(path, root)
        if _is_secret_path(target, root):
            return f"Error: '{path}' is protected and cannot be read by read_file."
        if not target.is_file():
            return f"Error: File not found: {path}"
        return target.read_text(encoding="utf-8")
    except Exception as exc:
        return f"Error reading '{path}': {exc}"
def write_file(path: str, content: str, workspace_root: Path | None = None) -> str:
    """Write content to a non-protected workspace file."""
    try:
        root = (workspace_root or PROJECT_ROOT).resolve()
        target = _resolve_safe_path(path, root)
        if _is_protected_path(target, root):
            return f"Error: '{path}' is protected and cannot be modified by write_file."
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {path}"
    except Exception as exc:
        return f"Error writing '{path}': {exc}"


def list_files(path: str = ".", workspace_root: Path | None = None) -> str:
    """List entries in a workspace directory."""
    try:
        target = _resolve_safe_path(path or ".", workspace_root)
        if not target.is_dir():
            return f"Error: Directory not found: {path}"
        entries = sorted(
            f"{p.name}/" if p.is_dir() else p.name
            for p in target.iterdir()
        )
        return "\n".join(entries) if entries else "(empty directory)"
    except Exception as exc:
        return f"Error listing '{path}': {exc}"


def execute_tool_call(
    name: str,
    arguments: dict[str, Any] | str,
    workspace_root: Path | None = None,
) -> str:
    """Dispatch a single tool call by name and return string output."""
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments)
        except json.JSONDecodeError as exc:
            return f"Error: Invalid JSON arguments for '{name}': {exc}"
    else:
        args = dict(arguments or {})

    if name == "read_file":
        return read_file(args.get("path", ""), workspace_root=workspace_root)
    if name == "write_file":
        return write_file(args.get("path", ""), args.get("content", ""), workspace_root=workspace_root)
    if name == "list_files":
        return list_files(args.get("path", "."), workspace_root=workspace_root)
    if name in ("git_diff", "git_log", "git_status"):
        return execute_git_tool(name, args, workspace_root=workspace_root)
    return f"Error: Unknown tool '{name}'"

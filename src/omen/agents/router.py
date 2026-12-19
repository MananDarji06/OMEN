"""Lightweight intent classification and command routing for Omen (Brick 4)."""

from __future__ import annotations

import re

_ACTION_VERBS = (
    "write",
    "implement",
    "build",
    "create",
    "fix",
    "debug",
    "refactor",
    "optimize",
    "review",
    "convert",
    "test",
    "generate",
    "parse",
)

_CODE_TARGETS = (
    "code",
    "function",
    "class",
    "script",
    "module",
    "api",
    "endpoint",
    "bug",
    "error",
    "traceback",
    "exception",
    "sql",
    "query",
    "regex",
    "python",
    "javascript",
    "typescript",
    "bash",
    "powershell",
    "html",
    "css",
    "pytest",
    "dockerfile",
    "yaml",
    "json",
    "snippet",
    "algorithm",
)

_STRONG_CODE_RE = re.compile(
    r"(```|syntax error|stack trace|unit test|\bdef\s+\w+|\bimport\s+\w+|\bSELECT\b|\bCREATE TABLE\b)",
    re.IGNORECASE,
)


def classify_intent(user_input: str) -> str:
    """Classify user input as 'task' (coding) or 'chat' (casual conversation)."""
    text = user_input.strip()
    if not text:
        return "chat"
    if text == "/code" or text.startswith("/code "):
        return "task"
    if _STRONG_CODE_RE.search(text):
        return "task"

    lowered = text.lower()
    has_verb = any(re.search(rf"\b{verb}\b", lowered) for verb in _ACTION_VERBS)
    has_target = any(re.search(rf"\b{target}\b", lowered) for target in _CODE_TARGETS)
    if has_verb and has_target:
        return "task"
    return "chat"


def route_input(user_input: str) -> tuple[str, str]:
    """Return (intent, payload) where /code prefixes are stripped from payload."""
    text = user_input.strip()
    if text == "/code":
        return ("task", "")
    if text.startswith("/code "):
        return ("task", text[6:].strip())
    return (classify_intent(text), text)

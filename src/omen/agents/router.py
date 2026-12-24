"""Lightweight intent classification and command routing for Omen (Brick 4)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import re
from typing import Any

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


_INTENT_SYSTEM_PROMPT = (
    "Classify the user message as 'task' (wants code written, edited, debugged, "
    "analyzed, or files manipulated) or 'chat' (casual conversation, venting, "
    'or general banter). Return ONLY strict JSON: {"intent": "task"} or {"intent": "chat"}.'
)


def classify_intent_fallback(user_input: str) -> str:
    """Regex fallback classifying user input as 'task' (coding) or 'chat' (casual)."""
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


# Preserve classify_intent alias for callers/tests targeting the deterministic fallback.
classify_intent = classify_intent_fallback


def classify_intent_llm(
    user_input: str,
    client: Any,
    model: str,
    timeout: float = 5.0,
) -> str:
    """Classify user intent via constrained JSON LLM call, returning 'task' or 'chat'."""
    messages = [
        {"role": "system", "content": _INTENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_input.strip()},
    ]
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            client.chat,
            model=model,
            messages=messages,
            format="json",
        )
        response = future.result(timeout=timeout)
    content = (
        response.get("message", {}).get("content", "")
        if isinstance(response, dict)
        else getattr(response.message, "content", "")
    )
    data = json.loads(content or "")
    intent = data.get("intent") if isinstance(data, dict) else None
    if intent not in ("task", "chat"):
        raise ValueError(f"Invalid intent JSON payload: {data!r}")
    return intent


def route_input(
    user_input: str,
    client: Any = None,
    model: str | None = None,
) -> tuple[str, str]:
    """Return (intent, payload) where /code prefixes are stripped from payload."""
    text = user_input.strip()
    if text == "/code":
        return ("task", "")
    if text.startswith("/code "):
        return ("task", text[6:].strip())
    if not text:
        return ("chat", "")
    if client is not None and model:
        try:
            return (classify_intent_llm(text, client, model), text)
        except Exception:
            pass
    return (classify_intent_fallback(text), text)

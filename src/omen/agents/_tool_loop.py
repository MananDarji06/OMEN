"""Shared Ollama tool-calling loop with VRAM keep_alive management."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def model_supports_thinking(model: str) -> bool:
    """Return True if the model supports Ollama thinking mode (qwen3 family)."""
    return model.strip().lower().startswith("qwen3")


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


def run_tool_loop(
    client: Any,
    model: str,
    system_prompt: str,
    user_task: str,
    tools: list[dict[str, Any]],
    tool_executor: Callable[[str, Any], str],
    max_iterations: int = 10,
) -> str:
    """Run an Ollama tool-calling loop until no tool_calls remain, then unload VRAM."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_task},
    ]
    result = ""
    for _ in range(max_iterations):
        chat_kwargs: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "tools": tools,
            "keep_alive": "5m",
        }
        if model_supports_thinking(model):
            chat_kwargs["think"] = True
        response = client.chat(**chat_kwargs)
        result = _extract_content(response)
        tool_calls = _extract_tool_calls(response)
        if not tool_calls:
            break
        messages.append({"role": "assistant", "content": result, "tool_calls": tool_calls})
        for tc in tool_calls:
            name, args = _parse_tool_call(tc)
            messages.append({"role": "tool", "content": tool_executor(name, args)})

    # Unload the model from VRAM once the tool-calling loop finishes.
    client.chat(model=model, messages=[], keep_alive=0)
    return result

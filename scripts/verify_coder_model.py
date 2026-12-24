"""Standalone verification script for qwen3:8b native tool calling & thinking mode."""

from __future__ import annotations

import ollama

from omen.network.yasman_bridge import get_yasman_url
from omen.tools import CODER_TOOLS


def main() -> None:
    client = ollama.Client(host=get_yasman_url())
    messages = [
        {
            "role": "system",
            "content": "You are Omen's Coder agent. Use your tools to inspect and write files.",
        },
        {
            "role": "user",
            "content": "Read docs/AGENTS.md, then write a hello.py file that prints hello.",
        },
    ]
    try:
        response = client.chat(
            model="qwen3:8b",
            messages=messages,
            tools=CODER_TOOLS,
            think=True,
            keep_alive=0,
        )
    finally:
        # Ensure VRAM is released even if chat raises.
        try:
            client.chat(model="qwen3:8b", messages=[], keep_alive=0)
        except Exception:
            pass

    tool_calls = getattr(response.message, "tool_calls", None)
    content = getattr(response.message, "content", "") or ""
    thinking = getattr(response.message, "thinking", None)

    print("tool_calls:", tool_calls)
    print("content repr:", repr(content))
    print("has thinking field:", bool(thinking))

    assert tool_calls, f"Expected populated tool_calls, got {tool_calls!r} (content={content!r})"
    assert "<think>" not in content.lower(), f"Raw <think> tag leaked into content: {content!r}"
    print("PASS: qwen3:8b returned structured tool_calls with no <think> leak in content.")


if __name__ == "__main__":
    main()

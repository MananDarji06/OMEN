"""Tests for Brick 10: qwen3:8b thinking mode & LLM-based intent classification."""

from __future__ import annotations

from unittest.mock import MagicMock

from omen.agents._tool_loop import model_supports_thinking, run_tool_loop
from omen.agents.coder import DEFAULT_CODER_MODEL
from omen.agents.router import classify_intent_llm, route_input


def test_default_coder_model_and_thinking_helper():
    assert DEFAULT_CODER_MODEL == "qwen3:8b"
    assert model_supports_thinking("qwen3:8b") is True
    assert model_supports_thinking("qwen3:4b") is True
    assert model_supports_thinking("qwen2.5:3b") is False
    assert model_supports_thinking("llama3.2:3b") is False
    assert model_supports_thinking("gemma3:4b") is False


def test_run_tool_loop_omits_think_for_non_qwen3_models():
    mock_client = MagicMock()
    mock_client.chat.side_effect = [
        {"message": {"content": "done"}},
        {"message": {"content": ""}},
    ]
    out = run_tool_loop(
        client=mock_client,
        model="qwen2.5:3b",
        system_prompt="sys",
        user_task="hi",
        tools=[],
        tool_executor=lambda n, a: "",
    )
    assert out == "done"
    assert "think" not in mock_client.chat.call_args_list[0].kwargs


def test_route_input_uses_llm_json_when_available():
    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": '{"intent": "task"}'}}

    intent, payload = route_input("can you help me with my messy script?", client=mock_client, model="gemma3:4b")

    assert intent == "task"
    assert payload == "can you help me with my messy script?"
    assert mock_client.chat.call_args.kwargs["format"] == "json"
    assert mock_client.chat.call_args.kwargs["model"] == "gemma3:4b"

    mock_client.chat.return_value = {"message": {"content": '{"intent": "chat"}'}}
    assert classify_intent_llm("how is your day?", mock_client, "gemma3:4b") == "chat"


def test_route_input_falls_back_to_regex_on_llm_error_or_bad_json():
    failing_client = MagicMock()
    failing_client.chat.side_effect = RuntimeError("ollama offline")

    assert route_input("write a python function to parse json", client=failing_client, model="gemma3:4b") == (
        "task",
        "write a python function to parse json",
    )
    assert route_input("bhai aaj dimaag kharab ho gaya", client=failing_client, model="gemma3:4b") == (
        "chat",
        "bhai aaj dimaag kharab ho gaya",
    )

    bad_json_client = MagicMock()
    bad_json_client.chat.return_value = {"message": {"content": "not valid json"}}
    assert route_input("fix the sql query bug", client=bad_json_client, model="gemma3:4b") == (
        "task",
        "fix the sql query bug",
    )

    invalid_intent_client = MagicMock()
    invalid_intent_client.chat.return_value = {"message": {"content": '{"intent": "unknown"}'}}
    assert route_input("hello there", client=invalid_intent_client, model="gemma3:4b") == (
        "chat",
        "hello there",
    )

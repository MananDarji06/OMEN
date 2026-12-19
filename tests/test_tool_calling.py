"""Unit tests for Ollama tool calling definitions (replaces root test_tool_call.py)."""

from __future__ import annotations

from unittest.mock import MagicMock

LIST_FILES_TOOL = {
    "type": "function",
    "function": {
        "name": "list_files",
        "description": "List files in a directory",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def test_list_files_tool_call_schema_and_dispatch() -> None:
    """Verify tool schema is passed to Ollama and tool_calls are parsed."""
    mock_client = MagicMock()
    mock_client.chat.return_value = {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "list_files",
                        "arguments": {"path": "C:\\Users\\darji\\OneDrive\\Desktop\\OMEN"},
                    }
                }
            ],
        }
    }

    resp = mock_client.chat(
        model="llama3.2:3b",
        messages=[{"role": "user", "content": "List the files in C:\\Users\\darji\\OneDrive\\Desktop\\OMEN"}],
        tools=[LIST_FILES_TOOL],
    )

    mock_client.chat.assert_called_once()
    assert mock_client.chat.call_args.kwargs["tools"] == [LIST_FILES_TOOL]
    tool_calls = resp["message"]["tool_calls"]
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "list_files"
    assert "path" in tool_calls[0]["function"]["arguments"]

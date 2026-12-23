"""Tests for Brick 6: Coder tool-calling loop (list_files, read_file, write_file)."""

from __future__ import annotations

from unittest.mock import MagicMock

from omen.agents.coder import run_coder
from omen.db.event_bus import get_recent_events
from omen.tools import CODER_TOOLS, execute_tool_call


def test_coder_multi_turn_tool_loop(tmp_path):
    """Verify multi-turn tool execution -> role:'tool' feedback -> final answer."""
    (tmp_path / "hello.py").write_text("print('hi')\n", encoding="utf-8")
    db_file = tmp_path / "events.db"

    mock_client = MagicMock()
    mock_client.chat.side_effect = [
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "list_files", "arguments": {"path": "."}}}],
            }
        },
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "hello.py"}}}],
            }
        },
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "write_file",
                            "arguments": {"path": "out.py", "content": "print('updated')\n"},
                        }
                    }
                ],
            }
        },
        {"message": {"role": "assistant", "content": "Created out.py based on hello.py."}},
    ]

    result = run_coder(
        "Inspect workspace and create out.py",
        client=mock_client,
        model="llama3.2:3b",
        db_path=db_file,
        workspace_root=tmp_path,
    )

    assert result == "Created out.py based on hello.py."
    assert mock_client.chat.call_count == 4

    for call in mock_client.chat.call_args_list:
        assert call.kwargs["model"] == "llama3.2:3b"
        assert call.kwargs["tools"] == CODER_TOOLS
        assert call.kwargs["keep_alive"] == 0

    final_messages = mock_client.chat.call_args_list[-1].kwargs["messages"]
    tool_msgs = [m for m in final_messages if m["role"] == "tool"]
    assert len(tool_msgs) == 3
    assert "hello.py" in tool_msgs[0]["content"]
    assert "print('hi')" in tool_msgs[1]["content"]
    assert "Wrote 17 chars to out.py" in tool_msgs[2]["content"]
    assert (tmp_path / "out.py").read_text(encoding="utf-8") == "print('updated')\n"

    events = get_recent_events(limit=10, db_path=db_file)
    assert [(e["from_agent"], e["to_agent"], e["status"]) for e in reversed(events)] == [
        ("omen", "coder", "in_progress"),
        ("coder", "omen", "done"),
    ]


def test_tool_safety_guards(tmp_path):
    """Verify path traversal and protected rule/secret files are blocked."""
    (tmp_path / "AGENTS.md").write_text("# rules", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")

    traversal = execute_tool_call("read_file", {"path": "../secret.txt"}, workspace_root=tmp_path)
    assert "Access denied" in traversal

    agents_write = execute_tool_call(
        "write_file",
        {"path": "AGENTS.md", "content": "hacked"},
        workspace_root=tmp_path,
    )
    assert "protected" in agents_write
    assert (tmp_path / "AGENTS.md").read_text(encoding="utf-8") == "# rules"

    env_write = execute_tool_call(
        "write_file",
        {"path": ".env", "content": "HACKED=1"},
        workspace_root=tmp_path,
    )
    assert "protected" in env_write

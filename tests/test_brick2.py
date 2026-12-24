"""Unit tests for Brick 2 (soul.md, .env model config, and chat.py)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from omen import main as chat


def _fake_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(message=SimpleNamespace(content=text))


def test_load_soul_contains_identity_and_guardrails() -> None:
    soul = chat.load_soul()
    assert "Prathamesh" in soul
    assert "Mumbai Hinglish" in soul
    assert "stage directions" in soul
    for agent in ("Planner", "Researcher", "Coder", "Analyst", "Generator", "Guardian"):
        assert agent in soul


def test_get_model_reads_env_and_defaults(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("OMEN_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("OMEN_MODEL=llama3.2:3b\n", encoding="utf-8")
    assert chat.get_model(env_file) == "llama3.2:3b"

    monkeypatch.delenv("OMEN_MODEL", raising=False)
    missing_env = tmp_path / "missing.env"
    assert chat.get_model(missing_env) == "gemma3:4b"


def test_send_turn_updates_history_and_calls_ollama() -> None:
    mock_client = MagicMock()
    mock_client.chat.return_value = _fake_response("Haan bol, kya scene hai?")
    history = [{"role": "system", "content": "You are Omen."}]

    reply = chat.send_turn(mock_client, "gemma3:4b", history, "Hey Omen")

    assert reply == "Haan bol, kya scene hai?"
    assert history == [
        {"role": "system", "content": "You are Omen."},
        {"role": "user", "content": "Hey Omen"},
        {"role": "assistant", "content": "Haan bol, kya scene hai?"},
    ]
    mock_client.chat.assert_called_once_with(model="gemma3:4b", messages=history)


def test_run_chat_exits_on_command_and_preserves_history(tmp_path, monkeypatch) -> None:
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("Test soul prompt", encoding="utf-8")
    env_file = tmp_path / ".env"
    env_file.write_text("OMEN_MODEL=gemma3:4b\n", encoding="utf-8")
    monkeypatch.delenv("OMEN_MODEL", raising=False)

    mock_client = MagicMock()
    mock_client.chat.side_effect = [
        _fake_response('{"intent": "chat"}'),
        _fake_response("First reply"),
        _fake_response('{"intent": "chat"}'),
        _fake_response("Second reply"),
    ]
    inputs = iter(["hello", "status?", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    chat.run_chat(client=mock_client, soul_path=soul_file, env_path=env_file)

    assert mock_client.chat.call_count == 4
    sent_messages = mock_client.chat.call_args.kwargs["messages"]
    assert sent_messages[0]["role"] == "system"
    assert sent_messages[0]["content"].startswith("Test soul prompt")
    assert [m["role"] for m in sent_messages] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_run_chat_exits_cleanly_on_ctrl_c(tmp_path, monkeypatch) -> None:
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("Test soul prompt", encoding="utf-8")
    mock_client = MagicMock()

    def raise_interrupt(_prompt: str = "") -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", raise_interrupt)
    chat.run_chat(client=mock_client, model="gemma3:4b", soul_path=soul_file)
    mock_client.chat.assert_not_called()

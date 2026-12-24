"""Multi-turn grounding checks to prevent hallucinated state or memory."""

from __future__ import annotations

from unittest.mock import MagicMock

from omen import main as chat
from omen.db.event_bus import init_db, log_event


def test_multi_turn_grounding_refreshes_live_state_and_guardrails(tmp_path, monkeypatch) -> None:
    """Each turn refreshes [LIVE SYSTEM STATE] and keeps anti-hallucination guardrails."""
    soul_file = tmp_path / "soul.md"
    soul_file.write_text("You are Omen.", encoding="utf-8")
    db_file = init_db(tmp_path / "events.db")

    seen_system_prompts: list[str] = []
    replies = iter(["No tasks yet.", "Coder finished task-1."])

    def fake_chat(*, model, messages, **kwargs):
        if kwargs.get("format") == "json":
            return {"message": {"content": '{"intent": "chat"}'}}
        seen_system_prompts.append(messages[0]["content"])
        if len(seen_system_prompts) == 1:
            log_event(
                from_agent="coder",
                to_agent="omen",
                completed="Implemented task-1",
                status="done",
                project_id="omen",
                db_path=db_file,
            )
        return {"message": {"content": next(replies)}}

    mock_client = MagicMock()
    mock_client.chat.side_effect = fake_chat
    inputs = iter(["any active tasks?", "check again", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    chat.run_chat(client=mock_client, model="gemma3:4b", soul_path=soul_file, db_path=db_file)

    assert len(seen_system_prompts) == 2
    for prompt in seen_system_prompts:
        assert "ONLY reference tasks, events, or agents explicitly listed in [LIVE SYSTEM STATE]" in prompt
        assert "Never invent project names or fake status." in prompt

    assert "No active tasks or recent agent handoffs." in seen_system_prompts[0]
    assert "coder->omen(done)" in seen_system_prompts[1]

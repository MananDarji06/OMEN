"""Omen orchestrator helpers: model default, chat reply, and task synthesis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omen import PROJECT_ROOT as BASE_DIR
from omen.db.event_bus import get_system_state_summary
from omen.memory.store import retrieve_memories

DEFAULT_OMEN_MODEL = "gemma3:4b"


def load_soul(soul_path: Path | None = None) -> str:
    """Read Omen's system prompt from soul.md."""
    return (soul_path or (BASE_DIR / "prompts" / "soul.md")).read_text(encoding="utf-8").strip()


def _extract_content(response: Any) -> str:
    """Extract assistant text from either an ollama response object or dict."""
    return response["message"]["content"] if isinstance(response, dict) else response.message.content


def send_turn(client: Any, model: str, history: list[dict[str, str]], user_text: str) -> str:
    """Append a user turn, call Ollama chat, append assistant reply, and return it."""
    history.append({"role": "user", "content": user_text})
    reply = _extract_content(client.chat(model=model, messages=history))
    history.append({"role": "assistant", "content": reply})
    return reply


def build_system_prompt(
    base_soul: str,
    db_path: Path | None = None,
    query: str = "",
    docs_dir: Path | None = None,
    chroma_dir: Path | None = None,
) -> str:
    """Attach [LIVE SYSTEM STATE] and relevant memories to Omen's system prompt."""
    state = get_system_state_summary(db_path=db_path)
    grounding = (
        "ONLY reference tasks, events, or agents explicitly listed in [LIVE SYSTEM STATE] below. "
        "Never invent project names or fake status."
    )
    sections = [base_soul, grounding, f"[LIVE SYSTEM STATE]\n{state}"]
    memories = retrieve_memories(query, k=3, docs_dir=docs_dir, chroma_dir=chroma_dir) if query else []
    if memories:
        sections.append("[RELEVANT MEMORY]\n" + "\n".join(f"- ({m['collection']}) {m['text']}" for m in memories))
    return "\n\n".join(sections)


def build_chat_reply(
    user_input: str,
    client: Any,
    model: str,
    soul_path: Path | None = None,
    db_path: Path | None = None,
    env_path: Path | None = None,
    history: list[dict[str, str]] | None = None,
    turn_fn: Any = None,
    **mem_kw: Any,
) -> str:
    """Build system prompt with live state/memories and generate a chat reply."""
    del env_path  # reserved for parity with other agent entrypoints
    sender = turn_fn or send_turn
    if history is None:
        sys_prompt = build_system_prompt(load_soul(soul_path), db_path=db_path, query=user_input, **mem_kw)
        messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        return sender(client, model, messages, user_input)
    return sender(client, model, history, user_input)


def synthesize_task_reply(
    outputs: list[tuple[str, str, str]],
    guardian_report: str,
    client: Any,
    model: str,
    conflict_notes: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
    turn_fn: Any = None,
) -> str:
    """Synthesize completed worker outputs and Guardian/conflict notices into Omen's voice."""
    sender = turn_fn or send_turn
    body = "\n\n".join(f"Task: {tp}\n{lbl} output:\n{out}" for lbl, tp, out in outputs)
    conflict_block = ("\n\n[CONFLICT NOTICE]\n" + "\n".join(conflict_notes)) if conflict_notes else ""
    guardian_block = (
        ""
        if (not guardian_report or guardian_report.startswith("Guardian clean"))
        else f"\n\n[GUARDIAN REPORT]\n{guardian_report}"
    )
    prompt = f"{body}{conflict_block}{guardian_block}\n\nPresent this to Manan in your voice, preserving all code."
    target_history = history if history is not None else []
    return sender(client, model, target_history, prompt)

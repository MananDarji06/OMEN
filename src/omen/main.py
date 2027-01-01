"""Minimal terminal chat loop for Omen (Brick 2)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import ollama

from omen import PROJECT_ROOT as BASE_DIR
from omen.agents.analyst import run_analyst
from omen.agents.coder import run_coder
from omen.agents.guardian import run_guardian
from omen.agents.planner import run_planner
from omen.agents.researcher import run_researcher
from omen.agents.router import route_input
from omen.db.event_bus import _load_env_file, detect_conflicts, get_db_path, get_recent_events, get_system_state_summary, init_db, log_event
from omen.db.task_queue import claim_next_task, complete_task
from omen.memory.store import append_memory, retrieve_memories
from omen.network.yasman_bridge import ensure_yasman_awake

DEFAULT_MODEL = "gemma3:4b"

def load_env(env_path: Path | None = None) -> None:
    """Load key=value pairs from a .env file into os.environ if unset."""
    _load_env_file(env_path)

def get_model(env_path: Path | None = None) -> str:
    """Return the configured OMEN_MODEL or fall back to DEFAULT_MODEL."""
    load_env(env_path)
    return os.environ.get("OMEN_MODEL", "").strip() or DEFAULT_MODEL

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
def build_system_prompt(base_soul: str, db_path: Path | None = None, query: str = "", docs_dir: Path | None = None, chroma_dir: Path | None = None) -> str:
    """Attach [LIVE SYSTEM STATE] and relevant memories to Omen's system prompt."""
    state = get_system_state_summary(db_path=db_path)
    grounding = "ONLY reference tasks, events, or agents explicitly listed in [LIVE SYSTEM STATE] below. Never invent project names or fake status."
    sections = [base_soul, grounding, f"[LIVE SYSTEM STATE]\n{state}"]
    memories = retrieve_memories(query, k=3, docs_dir=docs_dir, chroma_dir=chroma_dir) if query else []
    if memories:
        sections.append("[RELEVANT MEMORY]\n" + "\n".join(f"- ({m['collection']}) {m['text']}" for m in memories))
    return "\n\n".join(sections)
def load_history(soul_path: Path | None = None, db_path: Path | None = None, limit: int = 10) -> list[dict[str, str]]:
    """Build initial chat history from soul.md and recent persisted turns."""
    history: list[dict[str, str]] = [{"role": "system", "content": load_soul(soul_path)}]
    for e in reversed(get_recent_events(limit=limit, project_id="omen", db_path=db_path)):
        if e["from_agent"] == "user" and e["to_agent"] == "omen":
            if e["completed"]:
                history.append({"role": "user", "content": e["completed"]})
            if e["handing_off"]:
                history.append({"role": "assistant", "content": e["handing_off"]})
    return history
def print_history(db_path: Path | None = None, limit: int = 5) -> None:
    """Print the last `limit` logged events from events.db."""
    events = get_recent_events(limit=limit, db_path=db_path)
    for e in reversed(events):
        print(f"[{e['id']}] {e['timestamp']} | {e['from_agent']} -> {e['to_agent']} ({e['status']}) | {e['completed']}")
    print("" if events else "No events logged yet.\n")
def run_chat(client: Any = None, model: str | None = None, soul_path: Path | None = None, env_path: Path | None = None, db_path: Path | None = None, tasks_db_path: Path | None = None) -> None:
    """Run the interactive terminal chat loop until /exit or Ctrl+C."""
    active_model = model or get_model(env_path)
    active_db = init_db(db_path if db_path is not None else get_db_path(env_path))
    mem_kw = {"docs_dir": active_db.parent / "memory", "chroma_dir": active_db.parent / "chroma"}
    history = load_history(soul_path=soul_path, db_path=active_db)
    active_client = client if client is not None else ollama.Client()
    base_soul, last_conflict_id = history[0]["content"], None

    print(f"Omen online ({active_model}). Type /code <task>, /remember <fact>, /history, /guardian, or /exit.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nOmen: Catch you later.")
            break
        if not user_input:
            continue
        if user_input == "/exit":
            print("Omen: Catch you later.")
            break
        if user_input == "/history":
            print_history(db_path=active_db, limit=5)
            continue
        if user_input == "/guardian":
            report = run_guardian(project_id="omen", db_path=active_db, tasks_db_path=tasks_db_path, env_path=env_path)
            reply = send_turn(active_client, active_model, history, f"Guardian audit:\n{report}\n\nPresent clearly in your voice.")
            print(f"Omen: {reply}\n")
            continue
        if user_input == "/remember" or user_input.startswith("/remember "):
            fact = user_input[9:].strip()
            if fact:
                append_memory("preferences", fact, **mem_kw)
            print("Remembered in preferences.md.\n" if fact else "Usage: /remember <fact>\n")
            continue
        history[0]["content"] = build_system_prompt(base_soul, db_path=active_db, query=user_input, **mem_kw)
        intent, payload = route_input(user_input, client=active_client, model=active_model)
        if intent == "task":
            if not payload:
                print("Usage: /code <task>\n")
                continue
            if client is None and not ensure_yasman_awake(env_path=env_path):
                print("Omen: YasMan isn't responding, is it powered on and on the network?\n")
                continue
            run_planner(payload, project_id="omen", client=active_client, db_path=active_db, env_path=env_path, tasks_db_path=tasks_db_path)
            outputs, conflict_notes = [], []
            while (claimed := claim_next_task("yasman", agent_required=None, db_path=tasks_db_path, env_path=env_path)) is not None:
                task_payload = claimed["payload"]
                agent = claimed.get("agent_required") or "coder"
                label, runner = {"analyst": ("Analyst", run_analyst), "researcher": ("Researcher", run_researcher)}.get(agent, ("Coder", run_coder))
                try:
                    coder_out = runner(task_payload, project_id="omen", client=active_client, db_path=active_db, env_path=env_path)
                except Exception as exc:
                    complete_task(claimed["id"], status="failed", db_path=tasks_db_path, env_path=env_path)
                    append_memory("projects", f"Task: {task_payload}\nOutcome: FAILED ({str(exc)[:200]})", **mem_kw)
                    raise
                complete_task(claimed["id"], status="done", db_path=tasks_db_path, env_path=env_path)
                append_memory("projects", f"Task: {task_payload}\nOutcome: {coder_out[:300]}", **mem_kw)
                outputs.append((label, task_payload, coder_out))
                if conflicts := detect_conflicts(project_id="omen", db_path=active_db, since_event_id=last_conflict_id):
                    last_conflict_id = max(c["id"] for c in conflicts)
                    note = f"{len(conflicts)} conflict(s) detected after task #{claimed['id']}"
                    log_event(from_agent="omen", to_agent="omen", completed=task_payload, handing_off=note, next_task="Review conflict", status="conflict_notice", project_id="omen", db_path=active_db)
                    conflict_notes.append(note)
            body = "\n\n".join(f"Task: {tp}\n{lbl} output:\n{out}" for lbl, tp, out in outputs) if outputs else f"Task: {payload}\nCoder output:\n{run_coder(payload, project_id='omen', client=active_client, db_path=active_db, env_path=env_path)}"
            conflict_block = ("\n\n[CONFLICT NOTICE]\n" + "\n".join(conflict_notes)) if conflict_notes else ""
            guardian_report = run_guardian(project_id="omen", db_path=active_db, tasks_db_path=tasks_db_path, env_path=env_path, auto_remediate=False)
            guardian_block = "" if guardian_report.startswith("Guardian clean") else f"\n\n[GUARDIAN REPORT]\n{guardian_report}"
            reply = send_turn(active_client, active_model, history, f"{body}{conflict_block}{guardian_block}\n\nPresent this to Manan in your voice, preserving all code.")
        else:
            reply = send_turn(active_client, active_model, history, user_input)
        log_event(from_agent="user", to_agent="omen", completed=user_input, handing_off=reply, status="done", project_id="omen", db_path=active_db)
        append_memory("conversations", f"User: {user_input[:200]}\nOmen: {reply[:300]}", **mem_kw)
        print(f"Omen: {reply}\n")

if __name__ == "__main__":
    run_chat()

# Omen Build State

Track progress strictly Brick by Brick (see [ARCHITECTURE.md](ARCHITECTURE.md) and [AGENTS.md](AGENTS.md)).

- [x] **Brick 1 — Ollama running on YasMan:** Install Ollama on YasMan, pull `llama3.2:3b`, and verify `ollama run llama3.2:3b` responds.
- [x] **Brick 2 — Give Omen an identity:** `soul.md` + minimal `chat.py` loading `soul.md` as system prompt + `pytest` test.
- [x] **Brick 3 — A real message bus:** SQLite `events.db` in WAL mode replacing in-memory chat history + `pytest` test.
- [x] **Brick 4 — The first real agent:** Coder (`Qwen2.5-Coder-7B`) as a second Ollama call with `keep_alive=0` + `pytest` test.
- [x] **Option B — Grounding, Memory & Rule Guard:** Live state grounding in `events.db`, Markdown-first memory (`memory/docs/` + vector index), and git-committing `update_protected_file` + `pytest` test.
- [x] **Brick 5 — Bring in the spare laptop:** Wire `DESKTOP-I9RN5QR` as always-on Mission Control via Tailscale + Wake-on-LAN + `pytest` test.
- [x] **Brick 6 — Give Coder real tool access:** `read_file`, `write_file`, and `list_files` schemas & workspace-safe executors (blocking `.env` reads/writes while keeping rules readable) + multi-turn tool-calling loop in `coder.py` (`keep_alive="5m"` during tool turns, `keep_alive=0` unload on completion) + `pytest` test.
- [x] **Brick 7 — Wire priority task queue into live flow:** `main.py` task branch enqueues (`tasks.db`), claims (`yasman`), runs `run_coder`, and marks `done`/`failed` via `complete_task` + `pytest` test.
- [x] **Brick 8 — Shared tool loop & Planner agent:** Extracted `_tool_loop.py` (`keep_alive="5m"` + final `keep_alive=0`), added `planner.py` (`enqueue_subtask`, 1–5 subtasks), and wired Planner → multi-task Coder loop → combined synthesis into `main.py` + `pytest` tests.
- [x] **Brick 9 — `agent_required` queue filter & deterministic Guardian:** Filtered `claim_next_task(..., agent_required="coder")` in `task_queue.py`/`main.py`, added deterministic `guardian.py` (conflicts, failed tasks, tracked `.env`) + `/guardian` REPL command + `pytest` tests.
- [x] **Brick 10 — Coder model swap (`qwen3:8b`) & LLM intent classifier:** Swapped `DEFAULT_CODER_MODEL` to `qwen3:8b` with `model_supports_thinking` (`think=True` in `_tool_loop.py`), verified live `tool_calls` via `scripts/verify_coder_model.py`, added `classify_intent_llm` (`format="json"` + regex fallback) in `router.py`, wired into `main.py` + `pytest` tests.
- [x] **Brick 11 — Live conflict checks, Wake-on-LAN wiring & ARCHITECTURE.md update:** Added automatic `detect_conflicts` logging (`status="conflict"`) and `[CONFLICT NOTICE]` synthesis injection after each completed Coder task in `main.py`, added `ensure_yasman_awake` (WoL + 30s backoff polling, skipped when explicit `client` is provided) in `yasman_bridge.py`/`main.py`, updated `docs/ARCHITECTURE.md` (dropped LangGraph rationale + `gemma3:4b` orchestrator note), + `pytest` tests.
- [x] **Brick 12 — Conflict snowball fix & local read-only dashboard:** Added `conflict_notice` status + `since_event_id` filter to `event_bus.detect_conflicts`, tracked `last_conflict_id` in `main.py` so sequential tasks never re-report/snowball old conflicts, and built stdlib-only `src/omen/dashboard/` (`data.py`, `server.py` on `127.0.0.1:8420`, `__main__.py`) + `pytest` tests.
- [x] **Brick 13 — Episodic memory auto-logging:** Auto-logged completed and failed Coder tasks to `projects` and chat/synthesis turns to `conversations` via `append_memory` (with truncated recall summaries) in `main.py` + `pytest` tests.

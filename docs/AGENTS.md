# Omen Workspace Rules (`AGENTS.md`)

Read [ARCHITECTURE.md](ARCHITECTURE.md) and [STATE.md](STATE.md) before making changes. Never parse the raw PDF.

## 1. Strict Brick-by-Brick Execution
Build in order; do not skip ahead or build future bricks prematurely:
- **Brick 1:** Ollama running `llama3.2:3b` on YasMan (manual verification on GPU machine).
- **Brick 2:** `soul.md` + minimal `chat.py` terminal loop against local Ollama.
- **Brick 3:** SQLite `events.db` message bus in WAL mode (`PRAGMA journal_mode=WAL`).
- **Brick 4:** Coder agent as a second Ollama call (`Qwen2.5-Coder-7B`) with `keep_alive=0`.
- **Brick 5:** Wire spare laptop (`DESKTOP-I9RN5QR`) as always-on Mission Control via Tailscale + Wake-on-LAN.

## 2. Hardware Guardrails (YasMan: NVIDIA RTX 4050, 6 GB VRAM)
- Always pass `keep_alive=0` on GPU worker calls (e.g., Coder, Analyst, Generator) so models unload immediately after a task and only one model occupies the 6 GB VRAM ceiling at a time.

## 3. Security Guardrails
- `soul.md` and rule files (`AGENTS.md`, agent rule files) are **never** freely writable by agents or tools. Any automated update (e.g., by Guardian) must go through a single controlled, logged, git-committing function.
- Keep all API keys, Tailscale auth keys, and secrets in `.env` (git-ignored) — never hardcoded, never logged.
- Keep all services Tailscale-only with no public-facing ports.

## 4. Token-Saving Coding Discipline
- Keep Python modules small and modular (**< 150 lines** per file).
- Make surgical edits to existing files instead of rewriting working files.
- Write and pass a `pytest` test for each Brick before marking it done in `STATE.md`.

## 5. Scheduled Headless Research (Windows Task Scheduler)
- Run daily at `09:00` via Windows Task Scheduler (one-time manual registration):
  ```powershell
  schtasks /create /tn "OMEN-Headless-Research" /tr "C:\Users\darji\OneDrive\Desktop\OMEN\.venv\Scripts\python.exe C:\Users\darji\OneDrive\Desktop\OMEN\scripts\run_headless_task.py --mode research" /sc daily /st 09:00 /f
  ```

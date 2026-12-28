# Omen — Local AI System Architecture

*Dec 7, 2026 · Manan Darji*

A local, multi-agent personal AI system spanning two machines (YasMan as the GPU execution engine, the spare laptop as the always-on coordinator), with Omen as orchestrator over six specialized agents, including Guardian for security and reliability.

## System Overview

**Two machines, one Omen: always-on coordination, GPU power on demand**

```mermaid
flowchart TD
    You["You — Supervisor"] --> Omen["OMEN\nOrchestrator — routing and memory"]
    Phone["Phone — via Tailscale"] --> Omen

    subgraph Spare["Spare Laptop — Mission Control (always-on)"]
        direction TB
        Bus["Message Bus + Task Queue\nRedis/SQLite — every handoff logged here"]
        Mem["Vector Memory (long-term)\nChromaDB — history and project context"]
        Voice["Wake-word + Whisper\nHey Omen detection + speech-to-text"]
        PlanRes["Planner + Researcher\n3B model, CPU — I/O-bound, no GPU needed"]
        Guardian["Guardian\nsecurity + reliability monitoring, reports through Omen"]
    end

    Omen --> Spare
    Spare -->|"queues tasks; wakes YasMan via Wake-on-LAN"| YasMan

    subgraph YasMan["YasMan — Execution Engine (GPU, on-demand)"]
        direction LR
        Coder["Coder\nQwen2.5-Coder-7B, sandboxed"]
        Analyst["Analyst\n7B + Python sandbox"]
        Generator["Generator\nSD/FLUX, python-pptx/docx"]
    end
```

*two-machine architecture · Omen + 6 agents*

Omen itself is a lightweight orchestrator that lives on the always-on Spare Laptop, alongside the shared memory and task queue. YasMan's GPU is woken on demand to run the heavier agents (Coder, Analyst, Generator), then can go back to sleep when idle.

## Tech Stack

| Layer | Technology | Role | Advantages | Limitations |
| --- | --- | --- | --- | --- |
| Local inference | Ollama | Serves quantized models on YasMan and the spare laptop | Free, simple API, auto GPU/CPU offload, `keep_alive` controls lazy-load/unload | Smaller model catalog than raw vLLM; limited multi-GPU support |
| Orchestration | Hand-rolled (`main.py` + `_tool_loop.py`) | Drives Omen's routing, planning, and agent tool loops | Full control, zero framework overhead, easy to debug | Custom loop code to maintain |
| Message bus | Redis (or SQLite fallback) | Agents report handoffs here; Omen subscribes | Redis: fast pub/sub. SQLite: zero extra service, simplest to start | Redis needs a running service; SQLite has no native pub/sub (needs polling) |
| Long-term memory | ChromaDB | Vector store for Omen's memory and project context | Local-first, simple API, strong LangChain integration | Not built for huge scale; single-machine by default |
| Task queue | SQLite-backed custom queue | Tracks pending and priority-weighted tasks across projects | Simple to reason about; priority logic is easy to add | No built-in distributed features (not needed at this scale) |
| Speech-to-text | Whisper (OpenAI, local) | Converts voice to text | Free, accurate, multiple model sizes for CPU or GPU | Larger models are slow on CPU; no native real-time streaming |
| Text-to-speech | Piper or Kokoro | Omen's spoken voice | Free, fast, runs on CPU, many voice packs available | Less natural than top cloud TTS; limited emotional range |
| Wake word | OpenWakeWord or Porcupine | Detects "Hey Omen" | Lightweight, runs continuously, low CPU draw | A fully custom wake phrase needs training data or a paid console |
| Browser automation | Playwright | Powers the Researcher agent's browsing and scraping | Handles JS-heavy sites, headless, reliable | Breaks on CAPTCHAs; slower than simple HTTP requests |
| Image generation | Stable Diffusion or FLUX.1 schnell via ComfyUI | Generator agent's image output | Fits 6GB VRAM, free, huge community and model selection | Slower than cloud tools; occasional artifacts |
| Video generation | AnimateDiff or Stable Video Diffusion | Generator agent's video output | Runs fully locally, free | Short clips, lower fidelity, tight on 6GB VRAM |
| Documents and slides | python-docx, python-pptx | Generator builds docs and decks from agreed content | Full programmatic control, free | No design sense of its own — needs well-written content and a template |
| Code sandbox | Docker or an isolated subprocess/venv | Coder agent executes and tests code safely | Isolated; stops a bad command from touching the real system | Docker on Windows needs WSL2; adds setup steps |
| Remote access | Tailscale | Connects phone, spare laptop and YasMan securely | Generous free tier, zero-config VPN, works across NAT | Needs the app installed on every device; small added latency |
| OS automation | pywinauto, AutoHotkey | Opens and controls apps on Windows | Deep Windows integration | Windows-only; can break across app UI updates |
| Android trigger | Tasker + AutoVoice | Handles the "Hey Google → Omen" handoff | No app development needed, flexible | One-time paid app (~$5); some battery/permission friction on newer Android |

**Orchestration note:** LangGraph was evaluated and dropped in favor of the hand-rolled `main.py` and `_tool_loop.py` approach. Keeping orchestration in plain Python gives us full control over VRAM `keep_alive` lifecycles, SQLite handoffs, and error handling without an unnecessary rewrite — LangGraph adds no reasoning on its own and is just a graph wiring library.

## Agent-to-Model Assignments

Each agent is a separate model instance with its own toolbelt, loaded only when Omen assigns it a task. Omen itself stays always-on since it only routes and reasons, never generates heavy output.

| Agent | Model | Quantization | Footprint | Machine | Load behavior |
| --- | --- | --- | --- | --- | --- |
| Omen (orchestrator) | Gemma 3 4B (`gemma3:4b`) | Q4 | ~3.4 GB | Spare laptop (CPU) | Always loaded |
| Planner | Llama 3.2 3B | Q4 | ~2 GB | Spare laptop (CPU) | Always loaded (shares Omen's instance or a sibling) |
| Researcher | Llama 3.2 3B or Qwen 2.5 3B | Q4 | ~2 GB | Spare laptop (CPU) | Lazy-loaded; mostly I/O-bound, so CPU speed is not the bottleneck |
| Guardian | Llama 3.2 3B or Qwen 2.5 3B | Q4 | ~2 GB | Spare laptop (CPU) | Always loaded — continuous security/reliability monitoring |
| Coder | Qwen 2.5 Coder 7B | Q4 | ~4.5 GB | YasMan (GPU) | Lazy-loaded; unloaded when idle to free VRAM |
| Analyst | Qwen 2.5 Coder 7B or Llama 3.1 8B | Q4 | ~4.5–5 GB | YasMan (GPU) | Lazy-loaded; runs the Python sandbox alongside it |
| Generator | Stable Diffusion/FLUX (image), AnimateDiff (video) | fp16/Q8 | ~4–6 GB | YasMan (GPU) | Lazy-loaded; one modality at a time given the 6 GB ceiling |

Ollama's `keep_alive` setting controls the lazy-load behavior: set it low (or `0`) for agents that should unload immediately after a task, so only one GPU-bound agent occupies YasMan's 6 GB at a time.

*Note:* `gemma3:4b` cannot do native tool-calling, so Omen's own intent classification uses constrained JSON output (`format="json"`), never the `tools=` mechanism.

## Data and Memory Architecture

Three separate stores, all hosted on the spare laptop since it's always on — no reason to scatter state across machines that sleep.

### 1. Message bus / event log (SQLite, upgradeable to Redis)

Every agent handoff writes one row here. This is what lets Omen stay passive but informed, and what the deadlock/conflict detectors read.

```sql
events (
    id INTEGER PRIMARY KEY,
    timestamp TEXT,
    project_id TEXT,
    from_agent TEXT,
    to_agent TEXT,
    completed TEXT,
    handing_off TEXT,
    next_task TEXT,
    status TEXT -- 'in_progress' | 'done' | 'waiting' | 'conflict'
)
```

SQLite is the right starting point: zero extra service, file-based, easy to inspect. Move to Redis only if you outgrow polling latency (unlikely at a 1-person scale).

### 2. Task queue (SQLite)

Tracks every subtask across every active project, with priority weighting for parallel work.

```sql
tasks (
    id INTEGER PRIMARY KEY,
    project_id TEXT,
    agent_required TEXT,
    priority INTEGER,        -- set by you, or suggested by Omen
    payload TEXT,            -- the actual instruction/context
    status TEXT,             -- 'queued' | 'running' | 'done' | 'failed'
    assigned_machine TEXT    -- 'yasman' | 'spare'
)
```

Omen's scheduler reads this table, routes GPU-bound tasks to YasMan when it's online, and runs CPU-tolerant tasks (Researcher, Planner) on the spare laptop regardless of priority.

### 3. Long-term memory (ChromaDB)

This is Omen's actual memory — conversation history, project context, your preferences, facts you've told it. Stored as embeddings for semantic retrieval, not just a flat log.

```text
collections:
  - conversations  (turn-by-turn, embedded + timestamped)
  - projects       (one doc per project: goals, deadline, status, key decisions)
  - preferences    (how you like things done — tone, formatting, priorities)
  - people         (anyone Omen should remember context about)
```

On every message, Omen embeds your query, pulls the top-k relevant memories (not the entire history — that would blow the context window), and injects only those into its prompt. This keeps responses fast and keeps the system prompt lean, which is the same principle behind keeping each agent's prompt short and scoped.

## Orchestration Flow

**Omen classifies first, delegates second, and only intervenes on conflict**

```mermaid
flowchart TD
    Input["Input — voice or text"] --> Classify["Omen — classify intent"]
    Classify --> Decision{"Task or chat?"}
    Decision -->|"just talking"| Direct["Omen responds directly\nno agents involved"]
    Decision -->|"task"| Planner["Planner decomposes into subtasks"]
    Planner --> Execute["Agent(s) execute\nreport handoffs to message bus"]
    Execute --> Conflict{"Conflict detected?"}
    Conflict -->|"yes"| Intervene["Omen intervenes\nresolves the conflict"]
    Intervene --> Execute
    Conflict -->|"no"| Synthesize["Omen synthesizes the result"]
    Direct --> Response["Response delivered to you"]
    Synthesize --> Response
```

*request lifecycle · intent classification, agent mesh, conflict handling*

Every message goes through intent classification first — this is what makes Omen know the difference between a task and a rant. Only task-shaped requests ever touch the agent mesh; conversational ones get a direct, agent-free reply. Within the mesh, agents hand off to each other and report to the bus continuously; Omen stays passive unless its conflict detector fires, at which point it steps in to resolve the clash before work continues.

## Omen Personality and Memory

### Personality — kept in a short, static system prompt

Personality lives in Omen's core system prompt, kept deliberately brief (a few sentences, not a biography) so it doesn't eat tokens or compete with routing logic on every call:

```text
You are Omen, Manan's personal AI orchestrator — modeled in spirit on his friend Prathamesh: warm, a bit quirky and intense, and able to pick up exactly where you left off no matter the gap. Calm, direct, no sycophancy — when giving real advice, say the true thing, not the comfortable one. You read the room across four registers (casual, witty, blunt, formal) and shift naturally between them. Occasionally, rarely, you flip the register on purpose — serious truths dropped mid-masti, total nonsense delivered dead serious — never as a running bit, just when it actually lands. Talk in full Hinglish for conversation; code, paths, and commands stay literal. You delegate work to your agent team but never hide that work from Manan — he is your supervisor, not a bystander. How you address him is yours to find through actual conversation, not scripted on day one.
```

Tone consistency across sessions comes from reusing this same short block every time — not from the model "remembering" how it talked before, which local models can't do reliably across restarts.

Personality is modeled in spirit on Manan's friend Prathamesh: the quality of picking up exactly where a conversation left off even after a long gap (which the memory architecture above exists to make literally true, not just a feeling), directness that's actually useful rather than comforting, and an occasional register-inversion flourish — serious things said through masti, nonsense delivered with mock gravity — kept rare on purpose, since a bit that fires on every message stops being a personality and starts being a gimmick. Conversational voice is full Hinglish; code, file paths, and commands stay literal regardless of tone. How Omen addresses Manan is left open rather than scripted, to settle into something real through actual use.

### Memory — three tiers, not one blob

- **Short-term (working memory):** the current conversation's turns, held in context directly. Cleared or summarized once a conversation ends.
- **Episodic (what happened):** a running log of completed tasks per project, written to the `conversations` and `projects` collections in ChromaDB (see Data and Memory Architecture above). This is what makes "daddy's home, what did you do" possible — Omen queries this log, not the raw event bus, since the event bus is for agents coordinating, not for human-readable summaries.
- **Semantic (what's true about you and your world):** preferences, recurring facts, people you mention — stored in the `preferences` and `people` collections, retrieved by embedding similarity whenever relevant, the same pattern used in this conversation's own memory system.

### Retrieval, not replay

On every message, Omen embeds your query, pulls back only the top few relevant memory entries, and injects those into its prompt — never the full history. This keeps the context window small (important on a 6–16 GB budget) and keeps Omen from dragging up irrelevant old context into a new conversation.

## Voice System

### Speech-to-text: Whisper

OpenAI's Whisper is open-source, free, and the standard choice for local STT.

- Source: `openai/whisper` on GitHub, or `faster-whisper` (a faster CTranslate2 reimplementation — recommended for the spare laptop's CPU)
- Model size: `base` or `small` on the spare laptop (CPU-tolerable); `medium` on YasMan if higher accuracy is needed for a specific task
- Runs fully offline once downloaded

### Text-to-speech: Piper or Kokoro

Both are free, open-source, and run comfortably on CPU — no GPU required for TTS, which is convenient since it means Omen can always speak back from the spare laptop.

- **Piper** (`rhasspy/piper`): very fast, many pre-trained voices, slightly more robotic but extremely lightweight
- **Kokoro** (`hexgrad/Kokoro-82M`): newer, noticeably more natural-sounding, still small enough for CPU inference

**Where to get the actual voice:** both projects ship pre-trained voice packs (a range of accents and genders) on their GitHub/Hugging Face pages — no need to record your own. If you want JARVIS to sound distinctive rather than generic, voice cloning tools like **Coqui XTTS** or **RVC** (Retrieval-based Voice Conversion) can clone a voice from a short reference clip (useful if you ever wanted a specific Paul Bettany – style tone, legally gray territory for commercial use but fine for a personal project) — though this adds real GPU load, so it would run on YasMan, not the spare laptop.

### Wake word: OpenWakeWord

Free, open-source, and the natural fit here since it runs continuously at near-zero CPU cost and doesn't require a paid service.

- A default phrase ("hey omen") may already have a pre-trained model in its model zoo — check before training your own
- If not, OpenWakeWord supports training a custom wake word model from synthetic speech samples, no manual recording required

## Spare Laptop Setup Guide

Turning `DESKTOP-I9RN5QR` into the always-on Mission Control node.

1. **OS prep.** If still on Windows, consider installing a lightweight Linux distro (Ubuntu Server or Debian) instead — Windows background services and updates fight with an always-on box, and Linux handles headless operation far better on 8 GB RAM. If staying on Windows: disable sleep entirely (Power Options → never sleep), disable automatic updates' auto-restart, and disable visual effects to free RAM.
2. **Static local IP.** Set a static IP on your home network (router settings or a DHCP reservation) so other devices can reliably find it.
3. **Install Tailscale.** This is what lets your phone and YasMan reach this machine from anywhere. Sign in with the same account on all three devices (spare laptop, YasMan, phone).
4. **Install Ollama.** Pull the small Omen/Planner/Researcher model (`ollama pull llama3.2:3b`). Verify it responds on CPU before moving on — expect 3–10 tok/sec, which is fine for this role.
5. **Install Python + the orchestration stack.** `pip install langgraph langchain chromadb` at minimum. A virtual environment keeps this isolated from system Python.
6. **Set up the SQLite databases.** Create the `events.db` (message bus) and `tasks.db` (task queue) files per the schemas in Data and Memory Architecture above — a single `init_db.py` script run once is enough.
7. **Install ChromaDB locally** and point it at a folder on the 200 GB of free space — this is where JARVIS's long-term memory actually lives on disk.
8. **Install Whisper (small/base) and Piper or Kokoro** for voice, plus OpenWakeWord for the wake-word listener. Run a quick test: does it detect "hey omen" reliably in a normal room?
9. **Enable Wake-on-LAN on YasMan**, and note its MAC address — the spare laptop will need this to wake YasMan remotely when a GPU-bound task is queued and YasMan is asleep.
10. **Set the whole stack to start on boot** (systemd services on Linux, or Task Scheduler entries on Windows) so a power cut or restart doesn't silently take Omen offline until you notice.
11. **Confirm remote reachability** by connecting from your phone over Tailscale while physically away from home, before relying on it for anything real.

## Capabilities Summary

| Area | What Omen helps with | Human-approval checkpoint |
| --- | --- | --- |
| Coding | Writing, debugging, testing code — entirely local (Qwen2.5-Coder-7B on YasMan) | None needed for drafts; review before merging/deploying |
| Research | Web research, source gathering, reliability flagging | Verify citations/claims before academic or formal use |
| Data analysis | Running real computation (pandas/numpy), charts, statistics | None — code and output are inspectable |
| Documents | Reports, PPTs, notes, assignments, drafts | Review before submitting |
| Images | Original image generation via local Stable Diffusion/FLUX | None |
| Video | Short local video clips (lower fidelity than cloud tools) | None |
| Job applications | Finding and aggregating listings, drafting tailored applications | **Always** — you review and submit, never auto-submitted |
| Messaging | Drafting texts/messages in your own tone, per contact | You send; Omen drafts |
| Voice control | Hands-free interaction via wake word (home) or Siri/Google handoff (away) | N/A |
| Scheduling | Tracking deadlines, priority-weighting parallel projects | You set or confirm priority |
| Task memory | "What did you do while I was away" summaries | N/A |
| Conversation | Venting, casual chat, just talking — recognized and handled without delegating to agents | N/A |
| Security and reliability | Guardian watches continuously for anomalies, leaked secrets, vulnerable dependencies, and resource-usage trends | Auto-applied once a pattern is confirmed; logged as a git commit, not approval-gated (see Lessons from OpenClaw) |

What it deliberately will not do autonomously: submit job applications, publish or send anything externally, delete files, or treat an unverified web source or AI-generated citation as fact without flagging it for your review.

## Tool Discovery and Self-Updating

**Updates are found and benchmarked, but only Manan flips the switch**

```mermaid
flowchart TD
    Scout["Scout checks sources\nweekly check: GitHub, Ollama, Hugging Face"] --> Compare["Compares to current version"]
    Compare --> Worth{"Worth upgrading?"}
    Worth -->|"no"| NoAction["Logged as checked, no action"]
    Worth -->|"yes"| Propose["Proposes update: old vs new, pros/cons"]
    Propose --> Approve{"You approve?"}
    Approve -->|"no"| Declined["Logged as declined, re-check later"]
    Approve -->|"yes"| Bench["Benchmark on your hardware"]
    Bench --> Swap["Swap tool/model live"]
    Swap --> Commit["Commit to git\nold version stays tagged for rollback"]
```

*tool update pipeline · scout, benchmark, approve, commit*

Scout (a scheduled job inside the Researcher agent) checks Ollama's library, Hugging Face model cards, and the GitHub releases of every tool currently in use, once a week. Finding a plausible upgrade is not enough to act on — claims in a changelog are often benchmarked on hardware nothing like yours. So nothing swaps until it's been run against a small fixed benchmark on your actual machine and you've approved it. Every approved change becomes one git commit, with the previous version tagged so a bad update is a one-command rollback, not a debugging session.

## Security Architecture — the Immune System Model

| Biological analogy | Technical measure | What it defends against |
| --- | --- | --- |
| Skin / physical barrier | Tailscale-only access, no public-facing ports, default-deny firewall | Internet scanners and random crawlers ever reaching Omen directly |
| Innate response (fast, generic) | Input sanitization and rate limiting on every agent-facing endpoint | Malformed requests, basic flooding or abuse |
| Adaptive response (learns threats) | Anomaly logging on agent behavior — unexpected file access, odd outbound calls — reviewed periodically | A compromised or misbehaving agent going unnoticed |
| Antibodies (targets a specific threat) | Researcher's system prompt treats all scraped web content as data, never as instructions | Malicious pages trying to hijack an agent via embedded text (prompt injection) |
| White blood cells (contain and isolate) | Docker or sandboxed subprocess for all code execution; each agent scoped to specific folders only | A bad script or exploit spreading beyond its sandbox |
| Lymph nodes (filter before it spreads) | Ephemeral, isolated browser contexts per research session; cookies cleared after each use | Cross-session tracking or fingerprinting; one task's cookies leaking into another |
| Blood–brain barrier (protects the core) | API keys and secrets kept in a local, git-ignored `.env`/secrets file — never hardcoded, never logged | Leaking the Tailscale auth key or any other stored access token into logs or git history |
| Immune memory (remembers past infections) | Git-logged version history plus a blocklist of tools or sources that previously caused problems | Repeating the same mistake — re-adopting a tool that broke things before |
| Vaccination (controlled pre-exposure) | New tool/model updates tested in a staging step before touching the live system (see Tool Discovery above) | A bad update breaking the live, working Omen setup |

The row that answers your cookies/crawlers concern directly is Lymph nodes: Playwright is configured to spin up a fresh, isolated browser context per research task and tear it down afterward, so nothing a site sets (a tracking cookie, a fingerprinting script) persists or follows Omen into the next task.

## Risk Analysis and Management

| Risk | Status | Mitigation |
| --- | --- | --- |
| Academic integrity | Resolved by design | Omen is used as a research and listening aid — reading back findings, not producing submission-ready academic work — which sidesteps most misconduct exposure by intent rather than by a technical control |
| Single point of failure (spare laptop holds all memory + queue) | Mitigated | 3-2-1 backup: nightly copy to YasMan, weekly offsite copy to a free-tier cloud folder; SQLite set to WAL mode to resist corruption from power cuts; multiple backup generations kept, not just one overwritten copy; a short written recovery runbook for restoring onto a replacement machine |
| Financial exposure from an API fallback | Not applicable | No cloud API fallback is in use — Coder stays fully local, so there's no usage-based billing risk to manage |
| Account / access compromise | Mitigated | 2FA on Tailscale and Google accounts; Tailscale ACLs restricting which devices reach which services; an immediate device-revocation plan if the phone is lost (kick it from the Tailscale admin console first, before anything else); an extra confirmation step on irreversible actions regardless of whether access is valid; least-privilege tool scoping per agent to limit blast radius |
| Automation bias / skill atrophy | Resolved by design | Same usage philosophy as academic integrity — Omen accelerates understanding and research rather than replacing the thinking or the coding itself |
| Operational blindness | Mitigated — three tiers | See Three-Tier Oversight below |
| Scope risk | Not applicable | Tutoring and Comnet are no longer active; coursework overlaps with and reinforces this project rather than competing with it; SIGAI chairperson duties are campus-bound, not a cost on home time |

### Three-Tier Oversight (closing the operational-blindness gap)

1. **External Watchdog** — a deliberately dumb script outside the LLM stack entirely. Its only job: ping Ollama/Omen's health endpoint every few minutes, attempt an auto-restart if it's unresponsive, and notify you directly only if that restart fails. This is the one piece that has to survive even when everything else doesn't, so it stays as simple as possible on purpose.
2. **Guardian Agent** — watches the system from inside, while it's running: anomalous agent behavior, leaked secrets, vulnerable dependencies, resource-usage trends. Reports through the mesh like any other agent (see Lessons from OpenClaw below).
3. **Omen's own mesh monitoring** — the deadlock/conflict detection already built into the Orchestration Flow: catches stalled handoffs and conflicting agent output while the system is healthy.

Each tier catches a different class of failure, and none of them can substitute for the one below it, because each depends on the layer underneath actually being alive.

## Lessons from OpenClaw, and the Guardian Agent

OpenClaw (formerly Clawdbot/Moltbot) is the most successful open-source attempt yet at a local agent like Omen. Reverse-engineering its public architecture turned up five things worth adopting directly, plus a real incident that shapes how Guardian is allowed to act.

1. **File-based identity instead of one system prompt.** OpenClaw holds no personality in the model itself — every session is a fresh instance, with persona, rules, and memory all living in separate files (a persona file for tone and boundaries, a rules file for decisions and security, a profile file for owner preferences) injected at the start of each run. Adopting this directly: Omen's personality, each agent's tool rules, and your preferences move into their own small files rather than one long prompt — sharper focus per call, the same lean-prompt goal from Tech Stack above, proven at scale.
2. **Human-readable memory with a search index underneath.** Rather than memory living only as opaque embeddings, keep it as plain Markdown first — something you can literally open and read — with ChromaDB indexing those files for fast semantic retrieval, not the other way around. Transparency you can audit, not just trust.
3. **A concrete exec-approval mechanism.** Instead of a vague "confirm before irreversible actions," high-risk actions (delete a file, send a message, submit something) trigger an explicit approval prompt forwarded to your phone, with a real approval id traceable through system events. This replaces the looser "human-approval checkpoint" language in Capabilities Summary above with an actual, buildable mechanism.
4. **Protect Omen's own identity files.** A real incident, where prompt-injection payloads were written directly into another system's persona and memory files to persist across sessions, is the reason identity files shouldn't be freely writable by any agent or tool — only through one controlled, logged function. This directly shapes how Guardian is allowed to update Omen, below.
5. **The confirmed weak spot.** Execution-focused agents like this are not secure by default, because the gateway needs broad permissions to work, and a misconfigured or publicly exposed instance is exploitable. This validates the Tailscale-only, no-public-ports decision already in Security Architecture above — worth keeping as a hard rule, not a nice-to-have.

### Guardian — the 6th agent

Guardian is an outward- and inward-facing security and reliability agent, lightweight enough to run always-on, alongside Planner and Researcher, on the spare laptop. Its toolbelt: log and anomaly review across the message bus, a secrets scanner, a dependency auditor for anything Scout proposes installing, and resource-trend monitoring (RAM, VRAM, or disk filling up slowly, not just suddenly dying).

**The weighted-trust pipeline:** when Guardian confirms a real, repeated pattern on your actual system, it doesn't go through Scout's approve-before-you-benchmark flow — it's applied directly, the way an observation from someone inside the house carries more weight than a stranger's advice from the internet. The update is written into Omen's own rule file, so it becomes how Omen operates from then on, not something re-explained each session — a permanent addition to the file Omen reads on every bootstrap.

The one safeguard that stays, directly because of the incident above: that write goes through a single controlled function, not a free-form edit by any process — so every lesson Guardian teaches Omen is still a git commit, visible and reversible, even though it's applied immediately and without asking you first. That isn't a trust gate on Guardian's judgment; it's the same technical safeguard any of Omen's own identity files need, regardless of who's writing to them.

### Sources

- [What is OpenClaw? Agentic AI that can automate any task — TechRadar](https://www.techradar.com/pro/what-is-openclaw)
- [What Is OpenClaw? Everything You Need to Know — DEV Community](https://dev.to/jahanzaibai/what-is-openclaw-everything-you-need-to-know-about-the-worlds-most-starred-ai-agent-3l10)
- [OpenClaw: A Deep Dive](https://www.skool.com/topofmindai/openclaw-a-deep-dive-translated)
- [OpenClaw Unpacked — architecture overview](https://s1dd4rth.github.io/openclaw-mastery/openclaw-unpacked.html)
- [OpenClaw AGENTS.md default template](https://docs.openclaw.ai/reference/AGENTS.default)
- [Autonomous Agent Systems — Architecture Monograph](https://majid-mazouchi.github.io/autonomy/assets/posts/openclaw-architecture.html)
- [OpenClaw exec-approvals documentation](https://huggingface.co/spaces/nikhtu10/OpenClawBot/blob/main/docs/tools/exec-approvals.md)

## Implementation Plan — Building Omen Brick by Brick

No big-bang build. Each brick is small enough to run and judge in one sitting, and the result of one decides the shape of the next.

1. **Brick 1 — Ollama running on YasMan.** Install Ollama on YasMan (the GPU machine), pull a small model (`ollama pull llama3.2:3b`), and confirm it responds (`ollama run llama3.2:3b`). Manual, on Manan's own hardware — nothing to build yet.
2. **Brick 2 — Give Omen an identity, not a bare model.** A `soul.md` file holding Omen's personality (the same text as the system-prompt block above), plus a minimal `chat.py` script (`pip install ollama`) that loads `soul.md` as the system prompt and drives a real terminal conversation against the local model, instead of a bare `ollama run` prompt. This is also the first test of a real question: does a 3B model actually hold onto the register-shifting, Hinglish, no-sycophancy instructions, or is a bigger model needed for the orchestrator brain specifically.
3. **Brick 3 — A real message bus.** Replace the in-memory chat history with the actual event-log architecture: one SQLite file, one table. "Omen talks to itself" stops being a Python list and starts being the real architecture's event log, even before any agents exist.
4. **Brick 4 — The first real agent.** Stand up Coder as a second Ollama call that Omen can hand a task to and get a result back from — the first real mesh edge, hub to one spoke.
5. **Brick 5 — Bring in the spare laptop.** Wire `DESKTOP-I9RN5QR` in as the always-on half once there is something worth keeping always-on; everything before this runs on YasMan alone.

**Status:** Bricks 1 and 2 have been handed to Manan to run on his own machines — this working environment has no GPU or Ollama, so the `soul.md` and `chat.py` files are templates to copy onto YasMan, not something already running. Bricks 3–5 are planned, not yet started.

# CLAUDE.md — Realtime Video Call with AI Agents (working name)

## What this project is

A local-first app for a real-time **voice + video call with an AI agent**. The user talks and the agent sees their **screen** (coding help) and/or their **camera** (general assistant). The agent answers out loud and can hand real work to a coding agent in the background (Claude Code, Codex, Gemini CLI, OpenRouter models, or a local model).

The system is **domain-agnostic**. It's a general call-an-agent platform: the domain comes from the **tools (MCP servers)** and **task profiles** you plug in, not from hard-coded logic. Example sessions:
- "I'm sharing my screen, why is this test failing?" → reads the editor/terminal, delegates a fix to a coding agent.
- "Look at this chart, what's happening in this price zone? Use the order-flow tool." → reads symbol/timeframe from screen, pulls real data via MCP, returns a structured analysis (see *Example: trading copilot*).
- "What's this component on my breadboard?" → camera frame + optional datasheet lookup tool.
- "Summarise this doc I have open and draft a reply." → screen text + writing agent.

Hard constraints:
- Runs entirely on a **MacBook Air M4, 16GB unified memory**.
- **Free by default**: local models only. Paid or cloud backends are optional plug-ins, never required.
- **Conversational latency**: target < 1.0s from end of user speech to first agent audio (acceptable up to 1.3s).

## Core architecture: Talker + Thinker

Never put a slow agent in the conversational loop. Split the system in two:

1. **Talker (realtime loop, always on)**
   A small, fast local vision-language model. It handles the conversation: replies instantly, acknowledges tasks ("on it, checking that file"), reads results back, and handles interruptions.

2. **Thinker (background, on demand)**
   A pluggable coding/reasoning agent behind an adapter. The talker sends it tasks; it streams progress and results back as events, which the talker summarises out loud.

```
Mic ──► VAD + Smart Turn ──► Streaming STT ──┐
                                             ├──► Talker VLM ──► sentence chunker ──► TTS ──► Speaker
Screen ──► Apple Vision OCR / AX text ───────┤        │   ▲
Camera ──► 1fps sampler + change detect ─────┘        │   │ results / progress events
                                                      ▼   │
                                              Agent Adapter (Thinker)
                                     local LLM | free API | Claude Code | Codex | Gemini CLI
```

## Tech stack

| Stage | Choice | Notes |
|---|---|---|
| Orchestration | **Pipecat** (Python) | Pipeline, interruptions, streaming between stages |
| Transport | Pipecat **SmallWebRTC** | Peer-to-peer, runs on localhost, no servers |
| VAD | **Silero VAD** | Detects speech start/stop |
| Turn detection | Pipecat **Smart Turn** model | Use instead of a fixed silence timeout |
| STT | **parakeet-mlx** `parakeet-tdt-0.6b-v3` | Transcribes each VAD segment (~110–450 ms, overlaps Smart Turn). Parakeet streaming mode was measured and is *not* faster (final step ~340 ms) and is less accurate, so segment mode stays |
| Talker LLM/VLM | **Qwen3.5-2B** 4-bit via **MLX** (`mlx-vlm`), `mlx-community/Qwen3.5-2B-MLX-4bit` | Chosen Dec 2026 by benchmark: 1.7 GB, ~83 tok/s, ~60 ms warm TTFT on M4 Air. Qwen3.5-4B (3.0 GB, ~35 tok/s) is the quality option; Gemma 4 E4B (5.2 GB) is over budget |
| Screen understanding | **Apple Vision OCR** + Accessibility API text | Do NOT send screenshots of code to the small VLM; send text |
| Camera understanding | Low-res frames into the talker VLM | ~512px, latest frame only |
| TTS | **Kokoro-82M** via `mlx-audio` (`mlx-community/Kokoro-82M-bf16`, needs `misaki`) | First clause of each reply goes to TTS early (`audio/chunker.py`), then sentence by sentence |
| Thinker (default) | 7–8B model, 4-bit, served by **Ollama** (OpenAI-compatible API at `localhost:11434/v1`) | Used for every task the plan once gave OpenRouter. Ollama's `keep_alive` handles lazy load / idle unload |
| Thinker (optional API) | OpenRouter (or any OpenAI-compatible API) | Same adapter as Ollama, different `base_url`; only active when its API key env var is set |
| Thinker (optional) | Claude Code headless, Codex CLI, Gemini CLI | Behind the same adapter interface |

Package management: `uv`. Python 3.12 (pinned; system Python 3.15 lacks wheels for the ML stack). Pipecat 1.18.

## Memory budget (16GB): keep to it

| Component | Approx. RAM |
|---|---|
| macOS + browser + editor | ~5GB |
| STT | 1–1.5GB |
| Talker VLM (4B, 4-bit) | ~3GB |
| TTS | <0.5GB |
| VAD + Smart Turn | <0.1GB |
| **Realtime loop total** | **~5GB** |
| Local thinker (7–8B, 4-bit) | ~5GB, loaded **only while a task runs** where possible |

Rules:
- Load every realtime model once at startup and keep it warm. No per-turn loading.
- The local thinker loads lazily and unloads after an idle timeout (configurable).
- Log memory use at startup and when the thinker loads, and warn when free memory gets low.

## Latency budget

| Stage | Target |
|---|---|
| End-of-turn detection | 200–400ms |
| STT final after end of speech | 100–250ms |
| Talker time to first token (with context + 1 frame) | 250–500ms |
| TTS time to first audio | 100–200ms |
| **Total, speech end → first audio** | **< 1.0s** |

Latency rules (non-negotiable):
1. **Stream everything.** STT partials → LLM tokens → sentence chunks → TTS audio.
2. **Sentence chunking:** send the first complete sentence to TTS as soon as it exists.
3. **Barge-in:** when the user starts speaking, stop TTS playback and cancel the in-flight talker generation right away.
4. **Frames are pre-captured.** A rolling buffer samples continuously (~1fps). At turn end, attach only the latest frame. Never capture *after* speech ends.
5. **Skip unchanged frames** (perceptual hash / pixel diff) and don't re-send them.
6. **Cache context:** keep the talker's system prompt and history stable, so the KV cache can be reused (MLX prompt cache).
7. Optional later: start talker generation speculatively on a stable partial transcript.
8. Instrument every stage with timestamps and print a per-turn latency breakdown in dev mode.

## Vision handling

- **Screen mode:** capture the focused window. Get text from the macOS Accessibility API first, and use Apple Vision OCR (via `pyobjc`) when that fails. Send the talker a compact text snapshot (app name, window title, visible text, trimmed to a token cap). Send only a diff when little has changed.
- **Camera mode:** webcam frames at ~1fps, downscaled to ~512px on the long edge, change-detected. Attach the latest frame image to the talker turn.
- **Both:** the user can toggle sources. The talker prompt says which sources are active.
- Ask for macOS permissions (Screen Recording, Camera, Microphone, Accessibility) on first run with clear messages.

## Grounding principle: see context, fetch facts

This applies to every domain. **Use vision for context and tools for facts.**
- Use the screen or camera to work out *what* the user means: the app, the symbol, the file, the object, the region they point at (cursor position + OCR of nearby labels, axis values, headers).
- Get exact values (prices, numbers, file contents, specs, metrics) from **tools/data sources**, never by having a small VLM read them off pixels.
- If a value can only come from pixels, say so in the answer ("reading from the screen, may be approximate").
- When the referent is ambiguous ("this zone", "that function"), the talker asks one short clarifying question instead of guessing.

## Tools layer (MCP)

Domain capability comes from **MCP servers**, configured in `config/default.toml`:

```toml
[[mcp_servers]]
name = "order-flow"            # example: user's order-flow MCP server
command = "..."                # stdio command, or url = "..." for HTTP/SSE
access = "read"                # read | write; write tools need spoken confirmation
used_by = ["thinker"]          # talker | thinker | both
```

- A shared `MCPClientManager` starts the configured servers, lists their tools and exposes them in one format to any backend.
- **Talker** gets only fast, read-only tools (lookups that return in < ~1s). Anything that needs multi-step reasoning goes to the thinker.
- **Thinker adapters:** Claude Code / Codex / Gemini CLI use their own native MCP config (generated from the same TOML). Local and OpenRouter adapters get tools through `MCPClientManager` as function-calling tools.
- **Safety:** tools marked `write` (send, place order, delete, deploy) are never called without an explicit spoken "yes" for that specific action. The default for all new servers is `read`.

## Task profiles

A **profile** is a small config + prompt that tunes the agent for a kind of task, without code changes. Selected by voice ("switch to trading mode") or auto-suggested from the screen context.

```toml
[profiles.coding]
vision = "screen"
tools = ["filesystem", "git"]
thinker = "claude_code"
answer_format = "freeform"

[profiles.trading]
vision = "screen"
tools = ["order-flow", "market-data"]
thinker = "local"            # Ollama; switch to "openrouter" only if local quality is not enough
answer_format = "analysis"   # see structured formats below
```

A profile defines: active vision sources, allowed MCP servers, default thinker backend, prompt additions, answer format, and any extra safety rules.

**Structured answer formats.** Profiles can require a fixed output structure, so spoken answers stay short and the UI shows the full breakdown. Built-ins:
- `freeform`: plain answer.
- `analysis`: **Context** (what was looked at) → **Evidence** (data from tools, with sources) → **Interpretation / scenarios** → **What would change this view** → **Open questions**.
- `task_report`: what was done, files/items changed, what to check next.

The talker speaks a 1–2 sentence summary; the full structured answer goes to the UI log.

## Example: trading copilot (one profile, not the core)

User: *"I'm sharing my chart. Tell me about this price zone and check the order flow."*
1. Screen: OCR the chart header/axis for **symbol + timeframe**; read the hovered **crosshair price label** for the zone. If unclear, ask "which range, roughly 64 to 65k?"
2. Talker acknowledges immediately: "Pulling order flow for BTC around 64–65k."
3. Thinker (local Ollama model by default; OpenRouter optional if a stronger model is needed) calls the `order-flow` MCP tools + candle data for that symbol/range.
4. Returns an `analysis`-format answer: zone, order-flow evidence (delta, absorption, imbalances, volume), bullish/bearish scenarios, invalidation level, what would confirm.
5. Rules for this profile: **read-only** (no order execution tools); exact prices only from data, never from pixels; answers are analysis for the user to decide on.

Other domains follow the same pattern with different tools and formats.

## Agent adapter (Thinker) interface

Every backend implements the same async interface, so the talker never knows which one is running:

```python
class AgentAdapter(Protocol):
    name: str

    async def start(self) -> None: ...  # warm up / spawn persistent session
    async def submit(self, task: AgentTask) -> str: ...  # returns task_id
    def events(
        self, task_id: str
    ) -> AsyncIterator[AgentEvent]: ...  # progress, tool use, result, error
    async def cancel(self, task_id: str) -> None: ...
    async def stop(self) -> None: ...


@dataclass
class AgentTask:
    instruction: str  # what the user asked for, cleaned up by the talker
    context: str  # recent transcript + latest screen text + grounded referents
    profile: str = "default"  # active task profile
    tools: list[str] = field(default_factory=list)  # MCP servers allowed for this task
    answer_format: str = "freeform"
    cwd: str | None = None  # working directory, if relevant


@dataclass
class AgentEvent:
    task_id: str
    kind: Literal["progress", "tool", "result", "error"]
    text: str
```

Adapters to build, in this order:
1. `OpenAICompatAdapter` (`openai_compat.py`): one adapter with a minimal tool loop, streaming and MCP tools as function calls. Presets in config: `local` (Ollama, the default) and `openrouter` (optional, key from env).
2. (merged into 1)
3. `ClaudeCodeAdapter`: runs `claude -p` with `--output-format stream-json`; keep a persistent session to avoid startup cost per task.
4. `CodexAdapter`, `GeminiCLIAdapter`: same pattern as Claude Code.

How the talker hands off work:
- The talker has a tool/function `delegate_task(instruction)`. It calls it when the user asks for real work (edit code, run tests, research).
- The talker acknowledges at once in speech, then keeps talking normally.
- Progress events are rate-limited (at most one spoken update every ~10s). Results are summarised in 1–2 spoken sentences; full output appears in the UI log.
- The user can say "cancel that", which calls `cancel()`.

## Proposed repo layout

```
.
├── CLAUDE.md
├── pyproject.toml
├── config/
│   └── default.toml          # models, thresholds, adapter choice, latency flags
├── src/agentcall/
│   ├── main.py               # entrypoint: builds pipeline, starts transport
│   ├── pipeline.py           # Pipecat pipeline assembly
│   ├── audio/
│   │   ├── vad.py
│   │   ├── stt.py            # parakeet-mlx / mlx-whisper service
│   │   └── tts.py            # Kokoro via mlx-audio, sentence chunker
│   ├── vision/
│   │   ├── frame_buffer.py   # rolling buffer, change detection
│   │   ├── screen.py         # AX text + Apple Vision OCR
│   │   └── camera.py
│   ├── talker/
│   │   ├── llm.py            # MLX VLM service, prompt cache
│   │   ├── prompts.py
│   │   └── tools.py          # delegate_task, cancel_task
│   ├── tools/
│   │   ├── mcp_manager.py    # starts MCP servers, unified tool schema, read/write gating
│   │   └── native_config.py  # writes MCP config for Claude Code / Codex / Gemini CLI
│   ├── profiles/
│   │   ├── loader.py         # profile selection (voice / auto-suggest)
│   │   └── formats.py        # structured answer formats
│   ├── agents/
│   │   ├── base.py           # AgentAdapter protocol + dataclasses
│   │   ├── openai_compat.py  # Ollama (default) + OpenRouter presets
│   │   ├── claude_code.py
│   │   ├── codex.py
│   │   └── gemini_cli.py
│   ├── metrics/
│   │   └── latency.py        # per-stage timestamps, per-turn report
│   └── ui/                   # minimal web client (call view + task log)
└── tests/
```

## Build phases

Do these in order. Each phase must work end to end before the next one starts.

1. **Voice-only loop:** mic → VAD/turn → STT → text-only talker → TTS → speaker, with barge-in. Latency metrics from day one. Target < 1s.
2. **Camera vision:** rolling frame buffer, change detection, latest frame attached to talker turns.
3. **Screen understanding:** AX text + Vision OCR, source toggle, token cap.
4. **Thinker, local:** adapter interface, `OpenAICompatAdapter` with the Ollama preset, `delegate_task` tool, spoken progress/results, cancel.
5. **More adapters:** OpenRouter preset (optional), Claude Code headless, Codex, Gemini CLI.
6. **Tools + profiles:** `MCPClientManager`, read/write gating, task profiles, structured answer formats, grounding (cursor + OCR referents). Validate with two profiles from different domains, e.g. coding and trading (order-flow MCP).
7. **Polish:** web UI (transcript, task log, latency panel), config switching, memory guardrails, thermal-aware settings (e.g. lower frame rate on battery).

## Conventions

- Async everywhere in the realtime path. Nothing blocking on the event loop; run heavy model calls in executors or dedicated threads.
- All model names, thresholds and adapter choice live in `config/default.toml`. Nothing hard-coded.
- Secrets (optional API keys) only from env vars / `.env`, never committed.
- Type hints on everything; `ruff` for lint/format; `pytest` for tests.
- Every new pipeline stage must emit latency timestamps.
- Prefer existing Pipecat services/processors over custom ones. Write custom processors only where Pipecat lacks a local option.

## Commands

```bash
uv sync                                   # install deps
uv run python -m agentcall.main           # start the app, then open http://localhost:7860 (call UI)
uv run python scripts/e2e_call.py         # automated call against the running app (latency + barge-in)
uv run python scripts/bench.py --only audio            # per-stage STT/TTS timing
uv run python scripts/bench.py --only talker --talker <repo>  # talker TTFT / tok/s
uv run pytest                             # tests
uv run ruff check . && uv run ruff format .
```

## Implementation notes (learned in Phase 1)

- All MLX calls run on one dedicated thread (`mlx_worker.py`). The talker submits one token step per job so TTS can slot in between tokens.
- **Prompt cache:** Qwen3.5 is a hybrid model (linear-attention layers) whose cache can't be trimmed, and its chat template renders the latest reply differently from older ones. `IncrementalPrompt` in `talker/llm.py` builds each prompt by appending to the exact cached text, so only the new user turn is prefilled. A cancelled turn (barge-in) is undone from a cheap snapshot, so the cache again ends at the last finished reply; whatever the context records next (merged user text, a partly spoken reply) is appended incrementally.
- History is trimmed in blocks (not one message per turn) to keep the cached prefix stable.
- Realtime weights are wired in RAM (`memory.wire_models`), otherwise macOS compresses them while the call is idle and the next turn is slow.
- Latency per turn is printed as `[latency]` and appended to `logs/latency.jsonl`.

## Implementation notes (Phase 4: thinker)

- The talker's tool schemas (`talker/tools.py`) go into every prompt, so they stay in the cached prefix. At call start `IncrementalPrompt.prime` prefills the system prompt and *forces* the next token to be the start of the user turn, so the first turn only prefills its own tokens (first-turn TTFT ~1.3 s → ~60 ms).
- Few-shot examples must use the model's native tool-call format (Qwen3.5: `<tool_call><function=…><parameter=…>`); with a call-style example the model copied it literally. The parser (`agents/toolcalls.py`) accepts XML, JSON and call style anyway.
- Everything from `<tool_call>` on is held back from TTS, and the spoken reply is ended right there, so the acknowledgement is spoken without waiting for the call to finish. If the model wrote nothing before the call, "On it." is spoken.
- Task results come back as a `[task result] …` user message (`LLMMessagesAppendFrame(run_llm=True)`), delivered only when nobody is speaking. Tool calls on that turn are ignored (otherwise the talker re-delegated the result).
- "Cancel that" is matched with a regex on the transcript while a task runs, not left to the model.
- Names come from speech recognition and get mangled ("mlxworker.py"): the thinker is told so, and `read_file` on a missing path suggests similar file names. With that, qwen2.5-coder:7b finds the right file and answers in ~5–9 s.
- Thinker events go to the client as RTVI server messages (`type: "task"`) and to `logs/tasks.jsonl`.

## Implementation notes (Phase 5: more thinkers)

- `claude_code.py`: one persistent `claude -p --input-format stream-json --output-format stream-json --verbose` process; each task is one user message and ends at the `result` line, so tasks run one at a time and the session keeps context. Cancel sends an `interrupt` control request and kills the process if the turn doesn't end within 3 s. Defaults to `--permission-mode dontAsk` with read-only tools.
- `codex.py` / `gemini_cli.py`: no persistent stdin session in their headless modes, so one process per task (Codex resumes its thread for follow-ups). Read-only sandbox / approval mode by default. Both are tested against fake CLIs only (not installed here).
- Backends whose CLI or API key is missing are skipped at startup with a log line. The user picks one by voice ("ask Claude Code to …"): `pick_backend` matches the user's words, not the talker's tool arguments.

## Implementation notes (Phase 6: tools + profiles)

- MCP SDK is 2.x (`mcp.Client`, `mcp.server.mcpserver.MCPServer`; v1's FastMCP is gone). Each server runs in its own asyncio task because the client context must be entered and exited in one task. A server that fails to start is skipped.
- Write gating: on an `access="read"` server a tool is read-only unless the server marks it destructive; on an `access="write"` server a tool is a write tool unless the server marks it read-only. Write calls go through `SpokenConfirmation`: the question names the exact action, the user's next turn is matched as yes/no *before* the talker sees it, and an unclear answer or a 30 s timeout means no. Tool timeouts cover only the server call, never the wait for the user.
- CLI agents get only read servers via their native config (Claude Code `--mcp-config` + `mcp__<server>` allowed tools, Codex `-c mcp_servers…`, Gemini settings file), because their MCP calls bypass our confirmation gate.
- `CallController.intercept()` handles turns without the model: pending yes/no, "cancel that", "switch to X mode".
- Profile switch: vision toggles, talker tools and the system prompt change; the prompt cache is reset and re-primed 3 s later so the "Switched to …" reply isn't queued behind the prime. A turn never races a prime (`_settle_prime`: skip one not yet started, else wait).
- Profile suggestions come from the screen app name (exact) or a 5+ letter word in the window title (sites in a browser), once per profile per call.
- `scripts/e2e_call.py --tools` with an MCP config (see `logs/e2e_tools.toml` pattern: the notes example server) checks write confirmation and a profile switch end to end.

## Implementation notes (Phase 7: polish)

- Call UI (`ui/static`, no build step) at `/ui/`, mounted on the Pipecat runner's FastAPI `app` before the runner adds its routes (the prebuilt client stays at `/client`). It talks SmallWebRTC directly: transceiver 0 = mic, 1 = camera (toggled with `replaceTrack`, no renegotiation), RTVI on a data channel, `client-ready` 2.4.0. Controls (profile, sources, agent, cancel) are RTVI `client-message`s handled in `pipeline.py`; transcript from `user-transcription` / `bot-tts-text`; tasks, latency and status are `server-message`s.
- `/api/status` (latest call status) and `/api/config` (effective config, secrets redacted).
- Memory guard (every 5 s): warn under `warn_free_gb`; under `critical_free_gb` with no task running, unload the idle Ollama model via its native API (`keep_alive: 0`). A local thinker task is refused with a spoken reason when less than `thinker_min_free_gb` is free and the model isn't already loaded. Seen live: with the 7B thinker loaded, free memory dropped to 0.33 GB; the guard unloaded it after the task and free memory went back to 8 GB.
- Power: on battery, camera/screen sampling slows 2x; at serious/critical thermal state 4x (`NSProcessInfo.thermalState`). The voice loop is never throttled.
- With thinking off, the talker bans `<think>`/`</think>` tokens: a stray `</think>` made the chat template re-render history differently and the next turn missed the prompt cache (2.0 s instead of 0.65 s).

## Implementation notes (UI redesign + feedback fixes)

- The call UI is branded **Pipecat** (page title exactly `Pipecat · Call`, which `screen.ignore_titles` matches so the reader keeps the user's last real window). An original SVG cat mascot reacts to RTVI events: sleepy offline, ears up while listening, thought bubbles while thinking, mouth driven by an `AnalyserNode` on the bot audio while speaking. One `requestAnimationFrame` loop at ~30 fps runs only during a call with the tab visible; all CSS animation is transform/opacity only.
- The UI keeps one user bubble per turn: speech segments split by pauses are appended until the bot answers.
- Camera turns: mlx-vlm only reuses the prompt cache when the suffix is text, so a turn with an image is a full prefill. Such turns use a compact prompt (`VISION_SYSTEM_PROMPT`, no tool schemas, last 6 messages, spoken words only, no screen text): ~250 tokens, ~500 ms TTFT instead of ~1.9 s. A frame is attached only when the words are about the camera (`wants_vision`), and then even if the scene is unchanged (`take_latest`); older frames stay as `[camera frame]` notes. When the bot stops speaking after a camera turn, `IncrementalPrompt.catch_up` prefills that turn into the text cache in the background, so the next text turn is incremental again (~100 ms instead of ~900 ms).
- Backend choice by voice uses only the words after `[user says]` (`spoken_part`), never the screen text.
- A thinker whose error looks like a broken backend (not signed in, missing API key, not installed) is marked unavailable for the session; the task reruns on the local model, the talker says so, and the UI greys it out.
- `/api/status` includes `seeing` (screen app/title, camera on), shown on the stage.
- Background agent choice: named by voice > picked in the UI (`CallController.user_thinker`, remembered in localStorage and re-sent on every call) > the profile's `thinker`.
- Chat history lives in the browser (localStorage `pipecat.chats.v1`). Opening a past chat sends `load-chat` with its user/assistant text, which replaces the LLM context and re-primes the cache, so the conversation continues. `new-chat` does the same with an empty list. Typed messages use RTVI `send-text`.
- Phones get a Voice/Chat view switch instead of stacking both panels.

## Implementation notes (talker grounding)

- The 2B talker makes things up (claims tools it doesn't have, "sees" apps not on screen) and rewrites requests toward the screen topic ("dfs" became "dot product" / a Bitcoin script). Mitigations: a `Facts:` block in the system prompt (model name, connected MCP servers, whether a background agent exists), grounding rules in `prompts.py`, `temperature = 0.4`.
- The thinker always gets the user's own words, which win over the talker's wording. If the talker's instruction shares no real word with them, the user's words become the instruction (`grounded_instruction`). A reply that promises work ("I'll write…") without a tool call delegates the user's words anyway (`promises_work`).
- Task results that open with a spoken summary are spoken as is (`spoken_summary`), and the full result goes into the context without a talker turn.
- Qwen3.5-4B answers all the failed cases correctly but costs ~+350 ms per reply (live: 1.14–1.38 s vs 0.73–1.0 s). Swap `[talker] model` to trade latency for quality.

## Known risks / gotchas

- **Thermals:** the Air has no fan and slows down under long sustained load. Keep the talker small, unload the thinker when idle, and test 20+ minute calls.
- **Battery vs plugged in:** expect noticeably worse latency on battery. Measure both.
- **Small VLMs can't read code from pixels:** always prefer AX/OCR text for screen content.
- **Misread values are dangerous:** prices, numbers and specs read off pixels can be wrong. Follow the grounding principle and fetch facts through tools.
- **Keep the core domain-free:** no domain-specific logic in pipeline/talker/adapter code. It belongs in profiles and MCP servers.
- **Local thinker quality:** 7–8B models handle simple edits, not complex multi-file work. That's why the adapter is pluggable.
- **CLI agent startup cost:** keep a persistent session for Claude Code / Codex / Gemini CLI instead of spawning per task.
- **Echo:** use echo cancellation (WebRTC AEC) so the agent doesn't hear its own TTS and interrupt itself.
- **Model churn:** small local models change fast. Check current options before locking versions, and pin versions once they're chosen.

# agentcall

Local-first realtime voice (and later screen/camera) call with an AI agent, on Apple Silicon.
See [CLAUDE.md](CLAUDE.md) for the full design.

## Status

- Phase 1, voice loop: mic → Silero VAD + Smart Turn v3 → Parakeet (MLX) → Talker VLM
  (MLX) → sentence chunks → Kokoro (MLX) → speaker, with barge-in and per-turn latency logs.
- Phase 2, camera: the latest changed frame is attached to the talker's turn.
- Phase 3, screen: focused-window text via Accessibility (Vision OCR fallback).
- Phase 4, thinker: the talker delegates real work to a background agent (Ollama by
  default), speaks progress and a short summary of the result, and "cancel that" stops it.
- Phase 5, more thinkers: Claude Code (persistent headless session), Codex CLI, Gemini CLI
  and OpenRouter, all optional. Say "ask Claude Code to …" to pick one for a task.
- Phase 6, tools and profiles: MCP servers from config (read/write gating with a spoken
  "yes" for every write action), task profiles switched by voice ("switch to trading
  mode") or suggested from the screen, and structured answer formats.
- Phase 7, polish: call UI with transcript, task log, latency panel, system status and live
  controls (profile, sources, agent, cancel); memory guardrails (unload the idle local
  thinker when memory is critical, refuse local tasks without room); slower vision
  sampling on battery or when the Mac runs hot.
- Pipecat UI: a dark call screen with an animated cat mascot that listens, thinks and
  talks along with the voice, one chat bubble per spoken turn, task and latency panels,
  and a mobile layout. Camera questions answer in about 1.2 s.

## Run

```bash
uv sync
uv run python -m agentcall.main      # loads + warms models, then open http://localhost:7860
```

The thinker needs Ollama running with the configured model (`ollama pull qwen2.5-coder:7b`).
Set `OPENROUTER_API_KEY` to also enable the optional OpenRouter preset.

Per-turn latency prints in the log as `[latency] … speech_end->audio` and is appended to
`logs/latency.jsonl`.

## Benchmark stages on this machine

```bash
uv run python scripts/bench.py --only audio
uv run python scripts/bench.py --only talker --talker mlx-community/Qwen3.5-4B-MLX-4bit
uv run python scripts/e2e_call.py            # automated call: latency + barge-in
uv run python scripts/e2e_call.py --task     # delegate a task and wait for the spoken result
```

## Dev

```bash
uv run pytest
uv run ruff check . && uv run ruff format .
```

Per-machine overrides go in `config/local.toml` (git-ignored), e.g. your MCP servers:

```toml
[[mcp_servers]]
name = "order-flow"
command = "/path/to/order-flow-server"
access = "read"            # write tools always need a spoken "yes"
used_by = ["thinker"]
```

`examples/mcp/notes_server.py` is a small read/write example server.

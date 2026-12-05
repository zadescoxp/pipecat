# agentcall

Local-first realtime voice (and later screen/camera) call with an AI agent, on Apple Silicon.
See [CLAUDE.md](CLAUDE.md) for the full design.

## Status

Phase 1 (voice-only loop): mic → Silero VAD + Smart Turn v3 → Parakeet (MLX) → Talker VLM
(MLX) → sentence chunks → Kokoro (MLX) → speaker, with barge-in and per-turn latency logs.

## Run

```bash
uv sync
uv run python -m agentcall.main      # loads + warms models, then open http://localhost:7860/client
```

Per-turn latency prints in the log as `[latency] … speech_end->audio` and is appended to
`logs/latency.jsonl`.

## Benchmark stages on this machine

```bash
uv run python scripts/bench.py --only audio
uv run python scripts/bench.py --only talker --talker mlx-community/Qwen3.5-4B-MLX-4bit
```

## Dev

```bash
uv run pytest
uv run ruff check . && uv run ruff format .
```

Per-machine overrides go in `config/local.toml` (git-ignored).

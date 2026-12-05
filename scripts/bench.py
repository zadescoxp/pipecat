"""Per-stage latency benchmark on this machine (no mic / browser needed).

    uv run python scripts/bench.py                                   # models from config
    uv run python scripts/bench.py --talker mlx-community/Qwen3.5-4B-MLX-4bit
    uv run python scripts/bench.py --only talker --talker A --talker B

Measures: STT on a ~3s utterance, talker TTFT (cold, then warm with prompt cache on a
follow-up turn), decode speed, TTS time to first sentence audio, and memory.
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

from agentcall.config import load_config
from agentcall.metrics.memory import log_memory
from agentcall.mlx_worker import run_mlx_sync
from agentcall.talker.prompts import TALKER_SYSTEM_PROMPT

UTTERANCE = "Hey, can you tell me why my unit test keeps failing on the login function?"
HISTORY = [
    {"role": "user", "content": "Hi there, are you able to hear me okay?"},
    {"role": "assistant", "content": "Yes, I can hear you clearly. What can I help with?"},
]


def ms(t: float) -> str:
    return f"{1000 * t:.0f} ms"


def bench_tts(cfg):
    from agentcall.audio.tts import KokoroModel

    t = cfg["tts"]
    m = KokoroModel(t["model"], t["voice"], t["lang_code"], t["speed"])
    times = []
    for s in ["Sure, let me take a look at that.", "On it, checking the file now.", "Okay."]:
        t0 = time.perf_counter()
        audio = run_mlx_sync(m.synthesize, s)
        times.append(time.perf_counter() - t0)
        print(f"  TTS '{s}' -> {ms(times[-1])} for {len(audio) / m.sample_rate:.2f}s audio")
    print(f"TTS first-sentence median: {ms(statistics.median(times))}")
    return m


def bench_stt(cfg, tts):
    from agentcall.audio.stt import ParakeetModel

    m = ParakeetModel(cfg["stt"]["model"])
    audio24 = run_mlx_sync(tts.synthesize, UTTERANCE)
    # naive resample 24k -> 16k (fine for a benchmark)
    idx = np.arange(0, len(audio24), tts.sample_rate / m.sample_rate).astype(int)
    audio = audio24[idx[idx < len(audio24)]]
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        text = run_mlx_sync(m.transcribe, audio)
        times.append(time.perf_counter() - t0)
    print(f"  STT text: {text!r}")
    print(f"STT on {len(audio) / m.sample_rate:.1f}s audio: median {ms(statistics.median(times))}")


def bench_talker(repo: str, cfg):
    from agentcall.talker.llm import IncrementalPrompt, TalkerModel

    print(f"\n== Talker {repo}")
    tm = TalkerModel(repo, enable_thinking=cfg["talker"]["enable_thinking"])
    log_memory("talker loaded")
    run_mlx_sync(tm.warm, TALKER_SYSTEM_PROMPT)

    def turn(messages, pr):
        prompt, _inc = pr.build(messages)
        cache = pr.cache
        t0 = time.perf_counter()
        first = None
        out = []
        n = 0
        cached = 0
        prompt_tokens = 0
        for r in tm.stream(prompt, max_tokens=80, temperature=0.0, cache=cache):
            if first is None:
                first = time.perf_counter() - t0
                cached = r.cached_tokens or 0
                prompt_tokens = r.prompt_tokens
            out.append(r.text or "")
            n += 1
        total = time.perf_counter() - t0
        pr.commit(messages, "".join(out).strip())
        tps = (n - 1) / (total - first) if n > 1 else 0
        return first, tps, "".join(out).strip(), prompt_tokens, cached

    sys_msg = {"role": "system", "content": TALKER_SYSTEM_PROMPT}
    cache = IncrementalPrompt(tm)
    msgs1 = [sys_msg, *HISTORY, {"role": "user", "content": UTTERANCE}]
    ttft1, tps1, reply1, p1, c1 = run_mlx_sync(turn, msgs1, cache)
    print(f"  turn 1 (cold): TTFT {ms(ttft1)}, {tps1:.0f} tok/s, prompt {p1} tok, cached {c1}")
    print(f"    reply: {reply1[:160]!r}")
    msgs2 = [
        *msgs1,
        {"role": "assistant", "content": reply1},
        {"role": "user", "content": "Okay, and how would I fix that quickly?"},
    ]
    ttft2, tps2, reply2, p2, c2 = run_mlx_sync(turn, msgs2, cache)
    print(f"  turn 2 (cache): TTFT {ms(ttft2)}, {tps2:.0f} tok/s, prompt {p2} tok, cached {c2}")
    print(f"    reply: {reply2[:160]!r}")
    msgs3 = [
        *msgs2,
        {"role": "assistant", "content": reply2},
        {"role": "user", "content": "Thanks. One more thing, what time zone are you in?"},
    ]
    ttft3, _, reply3, p3, c3 = run_mlx_sync(turn, msgs3, cache)
    print(f"  turn 3 (cache): TTFT {ms(ttft3)}, prompt {p3} tok, cached {c3}")
    ttft2 = (ttft2 + ttft3) / 2
    log_memory("after talker bench")
    import gc

    import mlx.core as mx

    gc.collect()
    mx.clear_cache()
    return ttft1, ttft2, tps2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--talker", action="append", help="talker repo(s) to compare")
    ap.add_argument("--only", choices=["audio", "talker"], default=None)
    args = ap.parse_args()
    cfg = load_config()
    log_memory("start")
    if args.only != "talker":
        tts = bench_tts(cfg)
        bench_stt(cfg, tts)
    results = {}
    if args.only != "audio":
        for repo in args.talker or [cfg["talker"]["model"]]:
            results[repo] = bench_talker(repo, cfg)
        print("\n== Talker summary (TTFT cold / warm, decode)")
        for repo, (a, b, c) in results.items():
            print(f"  {repo}: {ms(a)} / {ms(b)}, {c:.0f} tok/s")


if __name__ == "__main__":
    main()

"""Per-turn latency breakdown, measured from frames flowing through the pipeline.

Timeline of one turn (all wall-clock, seconds):
  speech_end     user actually stopped talking  (VAD stop time minus VAD stop_secs)
  vad_stop       VAD confirmed silence
  stt_final      transcript ready
  turn_end       Smart Turn decided the user is done
  llm_first      talker's first token
  tts_first      first synthesized audio chunk
  bot_audio      output transport started playing

The headline number is speech_end -> bot_audio (target < 1.0s).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed

STAGES = ("vad_stop", "stt_final", "turn_end", "llm_first", "tts_first", "bot_audio")


@dataclass
class TurnTimes:
    speech_end: float
    vad_stop: float
    stt_final: float | None = None
    turn_end: float | None = None
    llm_first: float | None = None
    tts_first: float | None = None
    bot_audio: float | None = None
    text: str = ""
    extra: dict[str, float] = field(default_factory=dict)


class LatencyObserver(BaseObserver):
    def __init__(self, *, log_path: Path | None = None, print_report: bool = True, **kwargs):
        super().__init__(**kwargs)
        self._turn: TurnTimes | None = None
        self._seen: set[int] = set()
        self._log_path = log_path
        self._print = print_report
        self.history: list[TurnTimes] = []
        self.on_report: Callable[[dict], None] | None = None  # e.g. send to the UI

    async def on_push_frame(self, data: FramePushed):
        f = data.frame
        if f.id in self._seen:
            return
        self._seen.add(f.id)
        if len(self._seen) > 50_000:
            self._seen.clear()
        now = time.time()

        if isinstance(f, VADUserStartedSpeakingFrame):
            # User is (still) talking: anything measured so far belongs to an
            # unfinished turn, unless the bot already answered it.
            if self._turn and self._turn.bot_audio is None and self._turn.turn_end is None:
                self._turn = None
        elif isinstance(f, VADUserStoppedSpeakingFrame):
            if self._turn is None or self._turn.turn_end is not None:
                self._turn = TurnTimes(speech_end=f.timestamp - f.stop_secs, vad_stop=f.timestamp)
            else:  # user resumed and stopped again inside the same turn
                self._turn.speech_end = f.timestamp - f.stop_secs
                self._turn.vad_stop = f.timestamp
        elif self._turn is None:
            return
        elif isinstance(f, TranscriptionFrame):
            self._turn.stt_final = now
            self._turn.text = (self._turn.text + " " + f.text).strip()
        elif isinstance(f, UserStoppedSpeakingFrame) and self._turn.turn_end is None:
            self._turn.turn_end = now
        elif isinstance(f, LLMTextFrame) and self._turn.turn_end and self._turn.llm_first is None:
            self._turn.llm_first = now
        elif (
            isinstance(f, TTSAudioRawFrame) and self._turn.turn_end and self._turn.tts_first is None
        ):
            self._turn.tts_first = now
        elif isinstance(f, BotStartedSpeakingFrame) and self._turn.turn_end:
            if self._turn.bot_audio is None:
                self._turn.bot_audio = now
                self._report(self._turn)
                self._turn = None

    def _report(self, t: TurnTimes) -> None:
        self.history.append(t)
        rel = {s: getattr(t, s) for s in STAGES}
        parts = []
        prev = t.speech_end
        for s, v in rel.items():
            if v is None:
                parts.append(f"{s}=  -  ")
                continue
            parts.append(f"{s} +{1000 * (v - prev):.0f}")
            prev = v
        total = 1000 * (t.bot_audio - t.speech_end) if t.bot_audio else float("nan")
        flag = "OK" if total < 1000 else ("SLOW" if total < 1300 else "TOO SLOW")
        if self._print:
            logger.info(
                f"[latency] {total:.0f} ms speech_end->audio [{flag}] | "
                + " | ".join(parts)
                + f' | "{t.text[:60]}"'
            )
        row = asdict(t) | {"total_ms": total}
        if self._log_path:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        if self.on_report is not None:
            stages = {}
            prev = t.speech_end
            for s, v in rel.items():
                if v is not None:
                    stages[s] = round(1000 * (v - prev))
                    prev = v
            self.on_report(
                {"type": "latency", "total_ms": round(total), "stages": stages, "text": t.text}
            )

    def summary(self) -> str:
        done = [t for t in self.history if t.bot_audio]
        if not done:
            return "no completed turns"
        totals = sorted(1000 * (t.bot_audio - t.speech_end) for t in done)
        p50 = totals[len(totals) // 2]
        return f"{len(done)} turns, p50 {p50:.0f} ms, max {totals[-1]:.0f} ms"

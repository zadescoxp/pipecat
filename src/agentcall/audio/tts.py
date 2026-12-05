"""Kokoro-82M (mlx-audio) text-to-speech as a Pipecat TTS service.

Pipecat's TTSService does the sentence chunking: it collects LLM tokens and calls
run_tts as soon as one sentence is complete, so the first sentence is spoken while
the talker is still writing the rest.
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator

import numpy as np
from loguru import logger
from mlx_audio.tts.utils import load as load_tts
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.tts_service import TTSService

from agentcall.audio.chunker import FirstClauseAggregator
from agentcall.mlx_worker import run_mlx, run_mlx_sync


class KokoroModel:
    """Loaded once at startup, shared by every call."""

    def __init__(self, repo: str, voice: str, lang_code: str, speed: float):
        t = time.perf_counter()
        self.model = run_mlx_sync(load_tts, repo)
        self.voice, self.lang_code, self.speed = voice, lang_code, speed
        self.sample_rate = int(getattr(self.model, "sample_rate", 24000))
        run_mlx_sync(self.synthesize, "Warming up.")
        logger.info(f"TTS {repo} loaded + warmed in {time.perf_counter() - t:.1f}s")

    def synthesize(self, text: str) -> np.ndarray:
        chunks = [
            np.asarray(r.audio, dtype=np.float32)
            for r in self.model.generate(
                text=text, voice=self.voice, speed=self.speed, lang_code=self.lang_code
            )
        ]
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


class KokoroTTSService(TTSService):
    def __init__(self, *, model: KokoroModel, **kwargs):
        super().__init__(
            sample_rate=model.sample_rate,
            push_start_frame=True,
            push_stop_frames=True,
            **kwargs,
        )
        self._model = model
        self._text_aggregator = FirstClauseAggregator(
            aggregation_type=self._text_aggregation_mode,
            language=self._text_aggregator.language,
        )

    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        text = text.strip()
        if not text:
            return
        try:
            await self.start_tts_usage_metrics(text)
            audio = await run_mlx(self._model.synthesize, text)
            await self.stop_ttfb_metrics()
            pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
            yield TTSAudioRawFrame(
                audio=pcm,
                sample_rate=self._model.sample_rate,
                num_channels=1,
                context_id=context_id,
            )
        except Exception as e:  # noqa: BLE001
            yield ErrorFrame(error=f"Kokoro TTS error: {e}")
        finally:
            await self.stop_ttfb_metrics()

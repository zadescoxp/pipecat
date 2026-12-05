"""Parakeet (MLX) speech-to-text as a Pipecat segmented STT service.

Pipecat buffers the utterance and calls run_stt when VAD reports the user stopped
speaking. That runs in parallel with Smart Turn's end-of-turn decision, so by the
time the turn ends the transcript is usually ready already.
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator

import mlx.core as mx
import numpy as np
from loguru import logger
from parakeet_mlx import from_pretrained
from parakeet_mlx.audio import get_logmel
from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.utils.time import time_now_iso8601

from agentcall.mlx_worker import run_mlx, run_mlx_sync


class ParakeetModel:
    """Loaded once at startup, shared by every call."""

    def __init__(self, repo: str):
        t = time.perf_counter()
        self.model = run_mlx_sync(from_pretrained, repo)
        self.sample_rate = self.model.preprocessor_config.sample_rate
        run_mlx_sync(self.transcribe, np.zeros(16000, dtype=np.float32))  # warm up
        logger.info(f"STT {repo} loaded + warmed in {time.perf_counter() - t:.1f}s")

    def transcribe(self, audio: np.ndarray) -> str:
        if len(audio) < self.model.preprocessor_config.hop_length * 2:
            return ""
        mel = get_logmel(mx.array(audio, dtype=mx.float32), self.model.preprocessor_config)
        return self.model.generate(mel)[0].text.strip()


class ParakeetSTTService(SegmentedSTTService):
    def __init__(self, *, model: ParakeetModel, **kwargs):
        super().__init__(**kwargs)
        self._model = model

    def can_generate_metrics(self) -> bool:
        return True

    @property
    def segment_sample_rate(self) -> int:
        return self._model.sample_rate

    @property
    def wants_wav_segments(self) -> bool:  # we want raw PCM, not a WAV container
        return False

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        try:
            await self.start_processing_metrics()
            pcm = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
            text = await run_mlx(self._model.transcribe, pcm)
            await self.stop_processing_metrics()
            if text:
                logger.debug(f"Transcription: [{text}]")
                yield TranscriptionFrame(text, self._user_id, time_now_iso8601())
        except Exception as e:  # noqa: BLE001
            yield ErrorFrame(error=f"Parakeet STT error: {e}")

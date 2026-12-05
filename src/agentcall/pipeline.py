"""Pipecat pipeline assembly for one call.

mic -> Silero VAD + Smart Turn v3 -> Parakeet STT -> Talker (MLX) -> sentence chunks
    -> Kokoro TTS -> speaker, with barge-in.

Models are loaded once by `Models.load()` and shared across calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from loguru import logger
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from agentcall.audio.stt import ParakeetModel, ParakeetSTTService
from agentcall.audio.tts import KokoroModel, KokoroTTSService
from agentcall.config import ROOT
from agentcall.metrics.latency import LatencyObserver
from agentcall.metrics.memory import log_memory
from agentcall.mlx_worker import run_mlx_sync
from agentcall.talker.extras import CameraProvider
from agentcall.talker.llm import MLXTalkerService, TalkerModel
from agentcall.talker.prompts import TALKER_SYSTEM_PROMPT
from agentcall.vision.frame_buffer import FrameBuffer, FrameBufferProcessor
from agentcall.vision.screen import ScreenReader
from agentcall.vision.screen_provider import ScreenProvider


@dataclass
class Models:
    stt: ParakeetModel
    talker: TalkerModel
    tts: KokoroModel

    @classmethod
    def load(cls, cfg: dict[str, Any]) -> Models:
        warn = cfg["memory"]["warn_free_gb"]
        log_memory("before model load", warn)
        stt = ParakeetModel(cfg["stt"]["model"])
        log_memory("after STT", warn)
        talker = TalkerModel(
            cfg["talker"]["model"], enable_thinking=cfg["talker"]["enable_thinking"]
        )
        run_mlx_sync(talker.warm, TALKER_SYSTEM_PROMPT)
        log_memory("after talker", warn)
        t = cfg["tts"]
        tts = KokoroModel(t["model"], t["voice"], t["lang_code"], t["speed"])
        if cfg["memory"].get("wire_models", True):
            import mlx.core as mx

            # Keep realtime weights resident: otherwise macOS compresses them while the
            # call is idle and the next turn pays to page them back in.
            limit = int(mx.get_active_memory() * 1.25)
            mx.set_wired_limit(limit)
            logger.info(f"[memory] wired limit set to {limit / 1e9:.1f} GB")
        log_memory("after TTS (realtime loop ready)", warn)
        return cls(stt=stt, talker=talker, tts=tts)


def vad_analyzer(cfg: dict[str, Any]) -> SileroVADAnalyzer:
    v = cfg["vad"]
    return SileroVADAnalyzer(
        params=VADParams(
            confidence=v["confidence"],
            start_secs=v["start_secs"],
            stop_secs=v["stop_secs"],
            min_volume=v["min_volume"],
        )
    )


async def run_call(transport: BaseTransport, models: Models, cfg: dict[str, Any]) -> None:
    cam = cfg["camera"]
    frames = FrameBuffer(
        max_edge=cam["max_edge"],
        change_threshold=cam["change_threshold"],
        color_threshold=cam["color_threshold"],
        max_age=cam["max_age_secs"],
    )
    providers: list = [CameraProvider(frames)] if cam["enabled"] else []
    scr = cfg["screen"]
    screen = None
    if scr["enabled"]:
        screen = ScreenProvider(
            ScreenReader(ignore_titles=tuple(scr["ignore_titles"]), ocr=scr["ocr_fallback"]),
            interval=scr["interval_secs"],
            max_chars=scr["max_chars"],
        )
        providers.append(screen)
    stt = ParakeetSTTService(model=models.stt)
    talker_cfg = cfg["talker"]
    llm = MLXTalkerService(
        model=models.talker,
        system_prompt=TALKER_SYSTEM_PROMPT,
        max_tokens=talker_cfg["max_tokens"],
        temperature=talker_cfg["temperature"],
        history_turns=talker_cfg["history_turns"],
        prompt_cache=talker_cfg["prompt_cache"],
        providers=providers,
    )
    tts = KokoroTTSService(model=models.tts)

    context = LLMContext()
    turn = LocalSmartTurnAnalyzerV3(params=SmartTurnParams(stop_secs=cfg["turn"]["stop_secs"]))
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=vad_analyzer(cfg),
            user_turn_strategies=UserTurnStrategies(
                stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=turn)]
            ),
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            FrameBufferProcessor(frames, sources=("camera",)),
            stt,
            aggregators.user(),
            llm,
            tts,
            transport.output(),
            aggregators.assistant(),
        ]
    )

    latency = LatencyObserver(
        log_path=ROOT / "logs" / "latency.jsonl", print_report=cfg["app"]["dev_mode"]
    )
    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=cfg["audio"]["in_sample_rate"],
            audio_out_sample_rate=models.tts.sample_rate,
            enable_metrics=True,
        ),
        observers=[latency],
    )

    @transport.event_handler("on_client_connected")
    async def _on_connected(_transport, _client):
        logger.info("Client connected")
        if screen is not None:
            await screen.start()

    @transport.event_handler("on_client_disconnected")
    async def _on_disconnected(_transport, _client):
        logger.info(f"Client disconnected. Latency: {latency.summary()}")
        if screen is not None:
            await screen.stop()
        log_memory("call end", cfg["memory"]["warn_free_gb"])
        await task.cancel()

    await PipelineRunner(handle_sigint=False).run(task)

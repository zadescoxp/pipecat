"""Pipecat pipeline assembly for one call.

mic -> Silero VAD + Smart Turn v3 -> Parakeet STT -> Talker (MLX) -> sentence chunks
    -> Kokoro TTS -> speaker, with barge-in. The talker can hand work to a background
thinker (TaskManager); results come back as context messages it summarizes aloud.

Models are loaded once by `Models.load()` and shared across calls.
"""

from __future__ import annotations

import asyncio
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

from agentcall.agents.bridge import CallController, SpeakingState, build_adapters, call_hooks
from agentcall.agents.manager import TaskManager
from agentcall.audio.stt import ParakeetModel, ParakeetSTTService
from agentcall.audio.tts import KokoroModel, KokoroTTSService
from agentcall.config import ROOT
from agentcall.metrics.guard import MemoryGuard
from agentcall.metrics.latency import LatencyObserver
from agentcall.metrics.memory import log_memory
from agentcall.metrics.monitor import CallMonitor
from agentcall.metrics.power import VisionRates
from agentcall.mlx_worker import run_mlx_sync
from agentcall.profiles.loader import Profile, ProfileManager
from agentcall.talker.extras import CameraProvider, ProfileHintProvider
from agentcall.talker.llm import MLXTalkerService, TalkerModel
from agentcall.talker.prompts import TALKER_SYSTEM_PROMPT, VISION_SYSTEM_PROMPT
from agentcall.talker.tools import DELEGATION_PROMPT, TALKER_TOOLS
from agentcall.tools.mcp_manager import MCPClientManager
from agentcall.vision.frame_buffer import FrameBuffer, FrameBufferProcessor
from agentcall.vision.screen import ScreenReader
from agentcall.vision.screen_provider import ScreenProvider


def thinker_enabled(cfg: dict[str, Any]) -> bool:
    return bool(cfg.get("thinker", {}).get("enabled", False))


def system_prompt(cfg: dict[str, Any]) -> str:
    return TALKER_SYSTEM_PROMPT + (DELEGATION_PROMPT if thinker_enabled(cfg) else "")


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
            cfg["talker"]["model"],
            enable_thinking=cfg["talker"]["enable_thinking"],
            tools=TALKER_TOOLS if thinker_enabled(cfg) else None,
        )
        run_mlx_sync(talker.warm, system_prompt(cfg))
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
    camera = CameraProvider(frames) if cam["enabled"] else None
    scr = cfg["screen"]
    screen = None
    if scr["enabled"]:
        screen = ScreenProvider(
            ScreenReader(ignore_titles=tuple(scr["ignore_titles"]), ocr=scr["ocr_fallback"]),
            interval=scr["interval_secs"],
            max_chars=scr["max_chars"],
        )
    profiles = ProfileManager.from_config(cfg)
    providers: list = [p for p in (camera, screen) if p is not None]
    if screen is not None and any(p.match_apps for p in profiles.profiles.values()):
        providers.append(ProfileHintProvider(profiles, screen))

    mcp = None
    if cfg.get("mcp_servers"):
        mcp = MCPClientManager.from_config(cfg)
        await mcp.start()

    manager = None
    if thinker_enabled(cfg):
        th = cfg["thinker"]
        adapters = build_adapters(
            cfg,
            mcp_tools=mcp.tool_source() if mcp is not None else None,
            runtime_dir=ROOT / "logs" / "mcp",
        )
        if th["default"] in adapters:
            manager = TaskManager(
                adapters,
                th["default"],
                progress_interval=th["progress_interval_secs"],
                log_path=ROOT / "logs" / "tasks.jsonl",
            )
            logger.info(f"Thinkers: {list(adapters)} (default {th['default']})")
        else:
            logger.warning(f"Default thinker '{th['default']}' unavailable; delegation off")

    guard = MemoryGuard.from_config(cfg)
    controller = CallController(
        manager=manager,
        profiles=profiles,
        mcp=mcp,
        cwd=str((ROOT / cfg.get("thinker", {}).get("workspace", ".")).resolve()),
        grounding=screen.grounding if screen is not None else None,
        local_gate=guard.can_start_local_thinker,
    )

    def talker_tools() -> list[dict] | None:
        tools = (list(TALKER_TOOLS) if manager else []) + controller.talker_tool_schemas()
        return tools or None

    def talker_prompt() -> str:
        base = TALKER_SYSTEM_PROMPT + (DELEGATION_PROMPT if manager else "")
        return base + "\n" + call_facts() + "\n" + profiles.active.talker_prompt()

    def call_facts() -> str:
        """Plain facts the talker must not contradict (it otherwise invents capabilities)."""
        model = cfg["talker"]["model"].split("/")[-1].replace("-MLX-4bit", "")
        servers = sorted(mcp.server_names) if mcp is not None else []
        return (
            "Facts:\n"
            f"- You run on {model}, a small language model running locally on the user's Mac.\n"
            f"- Connected tools (MCP servers): {', '.join(servers) if servers else 'none'}.\n"
            "- "
            + (
                "A background agent can read files and search the web for you."
                if manager
                else "There is no background agent in this call."
            )
        )

    def apply_vision(profile: Profile) -> None:
        if camera is not None:
            camera.enabled = profile.camera
        if screen is not None:
            screen.enabled = profile.screen

    apply_vision(profiles.active)
    models.talker.tools = talker_tools()
    stt = ParakeetSTTService(model=models.stt)
    talker_cfg = cfg["talker"]
    llm = MLXTalkerService(
        model=models.talker,
        system_prompt=talker_prompt(),
        vision_prompt=VISION_SYSTEM_PROMPT,
        tool_handler=controller,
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
            frame_proc := FrameBufferProcessor(frames, sources=("camera",)),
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
        observers=[latency, speaking := SpeakingState()],
    )
    hooks = call_hooks(task, speaking)
    controller.attach(hooks)

    def send_ui(row: dict) -> None:
        asyncio.ensure_future(hooks.to_ui(row))

    latency.on_report = send_ui

    def apply_rates(rates: VisionRates) -> None:
        frame_proc.min_interval = rates.camera_interval
        if screen is not None:
            screen.interval = rates.screen_interval

    power_cfg = {
        "camera_fps": cam["fps"],
        "screen_interval_secs": scr["interval_secs"],
        **cfg.get("power", {}),
    }

    def restored_messages(raw: Any, limit: int = 30) -> list[dict[str, str]]:
        """A past chat sent by the UI, reduced to plain user/assistant text."""
        out = []
        for m in raw if isinstance(raw, list) else []:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
                text = str(m.get("content", "")).strip()[:2000]
                if text:
                    out.append({"role": m["role"], "content": text})
        return out[-limit:]

    def _seeing() -> dict:
        """What the talker can see right now, for the UI."""
        snap = screen.latest if screen is not None and screen.enabled else None
        return {
            "screen": {"app": snap.app, "title": snap.title[:80]} if snap else None,
            "camera": bool(camera is not None and camera.enabled),
        }

    monitor = CallMonitor(
        guard=guard,
        power_cfg=power_cfg,
        apply_rates=apply_rates,
        send=hooks.to_ui,
        task_running=controller.has_running,
        extra=lambda: {**controller.status(), "seeing": _seeing()},
        interval=cfg.get("power", {}).get("check_interval_secs", 5.0),
    )

    @task.rtvi.event_handler("on_client_message")
    async def _on_ui_message(_rtvi, msg):
        """Controls from the call UI (see ui/static/app.js)."""
        data = msg.data or {}
        if msg.type == "switch-profile":
            await hooks.say(await controller.switch_profile(str(data.get("name", ""))))
        elif msg.type == "set-source":
            on = bool(data.get("enabled"))
            if data.get("source") == "camera" and camera is not None:
                camera.enabled = on
            elif data.get("source") == "screen" and screen is not None:
                screen.enabled = on
            logger.info(f"UI: {data.get('source')} {'on' if on else 'off'}")
        elif msg.type == "set-thinker":
            controller.set_default_thinker(str(data.get("name", "")))
        elif msg.type == "cancel-task":
            if await controller.cancel():
                await hooks.say("Okay, I stopped that task.")
        elif msg.type in ("new-chat", "load-chat"):
            await task.rtvi.interrupt_bot()
            context.set_messages(restored_messages(data.get("messages")))
            await llm.new_conversation()
            logger.info(f"UI: {msg.type} ({len(context.get_messages())} messages)")
        await monitor.tick()

    async def on_profile(profile: Profile) -> None:
        logger.info(f"Profile -> {profile.name} (vision {profile.vision})")
        apply_vision(profile)
        models.talker.tools = talker_tools()
        await llm.set_system_prompt(talker_prompt())

    controller.on_profile = on_profile

    @transport.event_handler("on_client_connected")
    async def _on_connected(_transport, _client):
        logger.info("Client connected")
        if screen is not None:
            await screen.start()
        await monitor.start()

    @transport.event_handler("on_client_disconnected")
    async def _on_disconnected(_transport, _client):
        logger.info(f"Client disconnected. Latency: {latency.summary()}")
        if screen is not None:
            await screen.stop()
        await monitor.stop()
        await controller.stop()
        log_memory("call end", cfg["memory"]["warn_free_gb"])
        await task.cancel()

    await PipelineRunner(handle_sigint=False).run(task)

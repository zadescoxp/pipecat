"""Glue between a call's pipeline and the thinker's TaskManager.

- build_adapters(): thinker backends from config ([thinkers.*]); backends whose API key
  isn't set are skipped with a log line, never an error.
- SpeakingState: an observer that knows when the user or the bot is talking, so task
  updates never talk over anyone.
- TalkerTaskHandler: what the talker's delegate_task / cancel_task tools call.
"""

from __future__ import annotations

from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    LLMMessagesAppendFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame

from agentcall.agents.base import AgentAdapter, AgentTask
from agentcall.agents.manager import CallHooks, TaskManager
from agentcall.agents.openai_compat import OpenAICompatAdapter

OPENAI_COMPAT = {"local", "openrouter"}


def build_adapters(cfg: dict[str, Any]) -> dict[str, AgentAdapter]:
    adapters: dict[str, AgentAdapter] = {}
    for name, tcfg in cfg.get("thinkers", {}).items():
        kind = tcfg.get("kind", "openai_compat" if name in OPENAI_COMPAT else name)
        try:
            if kind == "openai_compat":
                if not tcfg.get("model"):
                    logger.info(f"thinker '{name}' has no model configured; skipped")
                    continue
                adapters[name] = OpenAICompatAdapter.from_config(name, tcfg)
            else:
                logger.debug(f"thinker '{name}' (kind {kind}) not available yet")
        except RuntimeError as e:  # missing API key etc.
            logger.info(f"thinker '{name}' skipped: {e}")
    return adapters


class SpeakingState(BaseObserver):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.user = False
        self.bot = False

    async def on_push_frame(self, data: FramePushed):
        f = data.frame
        if isinstance(f, UserStartedSpeakingFrame):
            self.user = True
        elif isinstance(f, UserStoppedSpeakingFrame):
            self.user = False
        elif isinstance(f, BotStartedSpeakingFrame):
            self.bot = True
        elif isinstance(f, BotStoppedSpeakingFrame):
            self.bot = False

    def quiet(self) -> bool:
        return not (self.user or self.bot)


def call_hooks(task: PipelineTask, speaking: SpeakingState) -> CallHooks:
    async def say(text: str) -> None:
        await task.queue_frame(TTSSpeakFrame(text))

    async def inject_result(text: str) -> None:
        msg = {"role": "user", "content": text}
        await task.queue_frame(LLMMessagesAppendFrame(messages=[msg], run_llm=True))

    async def to_ui(row: dict) -> None:
        await task.queue_frame(RTVIServerMessageFrame(data=row))

    return CallHooks(say=say, inject_result=inject_result, to_ui=to_ui, can_speak=speaking.quiet)


class TalkerTaskHandler:
    def __init__(
        self,
        manager: TaskManager,
        *,
        cwd: str | None = None,
        profile: str = "default",
        answer_format: str = "freeform",
        tools: list[str] | None = None,
    ):
        self.manager = manager
        self.cwd = cwd
        self.profile = profile
        self.answer_format = answer_format
        self.tools = tools or []

    def has_running(self) -> bool:
        return bool(self.manager.running())

    async def delegate(self, instruction: str, context: str) -> None:
        task = AgentTask(
            instruction=instruction,
            context=context,
            profile=self.profile,
            tools=list(self.tools),
            answer_format=self.answer_format,
            cwd=self.cwd,
        )
        try:
            await self.manager.delegate(task)
        except Exception as e:  # noqa: BLE001
            logger.exception("delegate failed")
            if self.manager.hooks:
                await self.manager.hooks.say(f"Sorry, I couldn't start that task: {e}")

    async def cancel(self) -> bool:
        return await self.manager.cancel_latest() is not None

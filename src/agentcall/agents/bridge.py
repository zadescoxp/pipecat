"""Glue between a call's pipeline and the thinker, tools and profiles.

- build_adapters(): thinker backends from config ([thinkers.*]); backends whose CLI or
  API key is missing are skipped with a log line, never an error. CLI agents get the
  read-only MCP servers through their native config.
- SpeakingState: an observer that knows when the user or the bot is talking, so task
  updates never talk over anyone.
- CallController: what the talker calls: delegate / cancel tasks, quick MCP lookups, and
  `intercept()` for turns handled without the model (yes/no for a pending write action,
  "cancel that", "switch to trading mode").
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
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
from agentcall.agents.claude_code import ClaudeCodeAdapter
from agentcall.agents.codex import CodexAdapter
from agentcall.agents.gemini_cli import GeminiCLIAdapter
from agentcall.agents.manager import CallHooks, TaskManager
from agentcall.agents.openai_compat import OpenAICompatAdapter
from agentcall.profiles.loader import Profile, ProfileManager
from agentcall.talker.extras import spoken_part
from agentcall.talker.tools import is_cancel_request
from agentcall.tools import native_config
from agentcall.tools.confirm import SpokenConfirmation
from agentcall.tools.mcp_manager import MCPClientManager, MCPServerConfig

OPENAI_COMPAT = {"local", "openrouter"}
CLI_KINDS = {
    "claude_code": ClaudeCodeAdapter,
    "codex": CodexAdapter,
    "gemini_cli": GeminiCLIAdapter,
}
QUICK_TOOL_TIMEOUT = 2.0  # talker tools must be fast lookups

# Spoken names -> backend key, matched on the user's words ("ask Claude Code to ...").
BACKEND_ALIASES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bclaude(?: code)?\b", re.I), "claude_code"),
    (re.compile(r"\bcodex\b", re.I), "codex"),
    (re.compile(r"\bgemini\b", re.I), "gemini_cli"),
    (re.compile(r"\bopen ?router\b", re.I), "openrouter"),
    (re.compile(r"\b(local|ollama|offline) (model|agent)\b", re.I), "local"),
]


def pick_backend(text: str, available: set[str]) -> str | None:
    """The backend the user named, if any and if it's available."""
    for pattern, key in BACKEND_ALIASES:
        if pattern.search(text or "") and key in available:
            return key
    return None


def build_adapters(
    cfg: dict[str, Any],
    *,
    mcp_tools: Callable[[Any], Any] | None = None,
    runtime_dir: Path | None = None,
) -> dict[str, AgentAdapter]:
    servers = [MCPServerConfig.from_dict(d) for d in cfg.get("mcp_servers", [])]
    cli_mcp = native_config.cli_servers(servers)
    adapters: dict[str, AgentAdapter] = {}
    for name, tcfg in cfg.get("thinkers", {}).items():
        kind = tcfg.get("kind", "openai_compat" if name in OPENAI_COMPAT else name)
        try:
            if not tcfg.get("enabled", True):
                continue
            if kind == "openai_compat":
                if not tcfg.get("model"):
                    logger.info(f"thinker '{name}' has no model configured; skipped")
                    continue
                adapters[name] = OpenAICompatAdapter.from_config(name, tcfg, extra_tools=mcp_tools)
            elif kind in CLI_KINDS:
                adapter = CLI_KINDS[kind].from_config(name, tcfg)
                if cli_mcp and runtime_dir is not None:
                    _attach_native_mcp(adapter, cli_mcp, runtime_dir)
                adapters[name] = adapter
            else:
                logger.warning(f"thinker '{name}' has unknown kind '{kind}'")
        except RuntimeError as e:  # missing API key, CLI not installed, ...
            logger.info(f"thinker '{name}' skipped: {e}")
    return adapters


def _attach_native_mcp(adapter: Any, servers: list[MCPServerConfig], out: Path) -> None:
    if isinstance(adapter, ClaudeCodeAdapter):
        path, allowed = native_config.claude_code_config(servers, out)
        adapter.set_mcp_config(str(path), allowed)
    elif isinstance(adapter, CodexAdapter):
        adapter.add_args(native_config.codex_overrides(servers))
    elif isinstance(adapter, GeminiCLIAdapter):
        path = native_config.gemini_settings(servers, out)
        adapter.set_env({"GEMINI_CLI_SYSTEM_SETTINGS_PATH": str(path)})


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

    async def add_context(text: str) -> None:
        msg = {"role": "user", "content": text}
        await task.queue_frame(LLMMessagesAppendFrame(messages=[msg], run_llm=False))

    async def to_ui(row: dict) -> None:
        await task.queue_frame(RTVIServerMessageFrame(data=row))

    return CallHooks(
        say=say,
        inject_result=inject_result,
        to_ui=to_ui,
        can_speak=speaking.quiet,
        add_context=add_context,
    )


_STOP = frozenset(
    "the and for you can that this with what are how write code make give please okay "
    "just some about your from into have like want need python function script "
    "program file".split()
)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in _STOP}


def grounded_instruction(instruction: str, said: str) -> str:
    """The talker's wording, unless it shares no real word with what the user said.

    The small talker sometimes rewrites a request into a different one ("dfs" became
    "dot product"); then the user's own words are the task.
    """
    said = said.strip()
    if not said or _words(instruction) & _words(said):
        return instruction
    return said


class CallController:
    """Everything the talker can trigger besides talking. All parts are optional."""

    def __init__(
        self,
        *,
        manager: TaskManager | None = None,
        profiles: ProfileManager | None = None,
        mcp: MCPClientManager | None = None,
        cwd: str | None = None,
        grounding: Callable[[], str] | None = None,
        on_profile: Callable[[Profile], Awaitable[None]] | None = None,
        local_gate: Callable[[], Awaitable[tuple[bool, str]]] | None = None,
    ):
        self.manager = manager
        self.user_thinker: str | None = None
        self.profiles = profiles
        self.mcp = mcp
        self.cwd = cwd
        self.grounding = grounding
        self.on_profile = on_profile
        self.local_gate = local_gate  # memory check before the local (Ollama) thinker
        self.hooks: CallHooks | None = None
        self.confirmation: SpokenConfirmation | None = None
        self._pending: set[asyncio.Task] = set()

    def attach(self, hooks: CallHooks) -> None:
        """Connect to a running call (speech, context injection, UI)."""
        self.hooks = hooks
        if self.manager is not None:
            self.manager.hooks = hooks
        self.confirmation = SpokenConfirmation(hooks.say)
        if self.mcp is not None:
            self.mcp.confirm = self.confirmation.ask

    @property
    def profile(self) -> Profile | None:
        return self.profiles.active if self.profiles else None

    # --- turns handled without the model -----------------------------------
    async def intercept(self, user_text: str) -> str | None:
        if self.confirmation is not None:
            reply = self.confirmation.answer(user_text)
            if reply is not None:
                return reply
        if self.has_running() and is_cancel_request(user_text):
            return "Okay, I stopped that task." if await self.cancel() else "Nothing is running."
        if self.profiles is not None:
            p = self.profiles.match_switch(user_text)
            if p is not None:
                return await self.switch_profile(p.name)
        return None

    async def switch_profile(self, name: str) -> str:
        """Switch profile (by voice or from the UI); returns the line to say."""
        if self.profiles is None or name not in self.profiles.profiles:
            return f"There's no {name} mode."
        if self.profiles.active.name == name:
            return f"We're already in {name} mode."
        p = self.profiles.select(name)
        if self.on_profile is not None:
            await self.on_profile(p)
        if self.hooks is not None:
            await self.hooks.to_ui({"type": "profile", "name": p.name})
        return f"Switched to {p.name} mode."

    def set_default_thinker(self, name: str) -> bool:
        if (
            self.manager is None
            or name not in self.manager.adapters
            or name in self.manager.unavailable
        ):
            return False
        self.manager.default = name
        self.user_thinker = name  # the user's own choice beats the profile's default
        logger.info(f"Default thinker -> {name}")
        return True

    def status(self) -> dict[str, Any]:
        """For the UI status feed."""
        m = self.manager
        return {
            "profile": self.profile.name if self.profile else None,
            "thinkers": [a for a in m.adapters if a not in m.unavailable] if m else [],
            "thinker": m.default if m else None,
            "running_tasks": len(m.running()) if m else 0,
        }

    # --- background tasks ----------------------------------------------------
    def has_running(self) -> bool:
        return self.manager is not None and bool(self.manager.running())

    async def delegate(self, instruction: str, context: str, user_text: str = "") -> None:
        if self.manager is None:
            if self.hooks is not None:
                await self.hooks.say("Sorry, no background agent is available.")
            return
        p = self.profile
        said = spoken_part(user_text) if user_text else ""
        parts = [
            f'The user\'s own words, which win if the task wording disagrees: "{said}"'
            if said
            else "",
            context,
        ]
        if self.grounding is not None and (g := self.grounding()):
            parts.append(f"Latest screen snapshot:\n{g}")
        if p is not None and p.thinker_rules:
            parts.append(f"Rules for this task ({p.name} profile):\n{p.thinker_rules}")
        task = AgentTask(
            instruction=grounded_instruction(instruction, said),
            context="\n\n".join(x for x in parts if x),
            profile=p.name if p else "default",
            tools=list(p.tools) if p else [],
            answer_format=p.answer_format if p else "freeform",
            cwd=self.cwd,
        )
        available = set(self.manager.adapters)
        # Named out loud > picked in the UI > the profile's default.
        backend = pick_backend(f"{user_text} {instruction}", available)
        if backend is None and self.user_thinker in available:
            backend = self.user_thinker
        if backend is None and p is not None and p.thinker in available:
            backend = p.thinker
        if (backend or self.manager.default) == "local" and self.local_gate is not None:
            ok, why = await self.local_gate()
            if not ok:
                logger.warning(f"local thinker refused: {why}")
                if self.hooks is not None:
                    await self.hooks.say(f"I can't start that right now: {why}.")
                return
        try:
            await self.manager.delegate(task, backend)
        except Exception as e:  # noqa: BLE001
            logger.exception("delegate failed")
            if self.hooks is not None:
                await self.hooks.say(f"Sorry, I couldn't start that task: {e}")

    async def cancel(self) -> bool:
        return self.manager is not None and await self.manager.cancel_latest() is not None

    # --- quick talker tools (fast MCP lookups) -----------------------------
    def talker_tool_schemas(self) -> list[dict]:
        if self.mcp is None:
            return []
        allowed = self.profile.tools if self.profile and self.profile.tools else None
        return self.mcp.schemas(role="talker", servers=allowed)

    @property
    def has_manager(self) -> bool:
        return self.manager is not None

    def is_quick_tool(self, name: str) -> bool:
        return self.mcp is not None and self.mcp.find(name) is not None

    async def quick_tool(self, name: str, args: dict[str, Any]) -> None:
        assert self.mcp is not None
        allowed = self.profile.tools if self.profile and self.profile.tools else None
        out = await self.mcp.call(
            name, args, role="talker", servers=allowed, timeout=QUICK_TOOL_TIMEOUT
        )
        if out.startswith("error:") and "took longer" in out:
            out += "; offer to hand it to the background agent"
        if self.hooks is not None:
            await self.hooks.to_ui({"type": "tool", "name": name, "args": args, "result": out})
            await self.hooks.inject_result(f"[tool result] {name}: {out[:1500]}")

    async def stop(self) -> None:
        if self.manager is not None:
            await self.manager.stop()
        if self.mcp is not None:
            await self.mcp.stop()

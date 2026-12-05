"""Runs thinker tasks for the call and turns their events into speech and UI updates.

- delegate(): submit to the configured backend, return at once (the talker already
  acknowledged out loud).
- progress/tool events: at most one short spoken update every `progress_interval`
  seconds, and only while neither the user nor the bot is speaking.
- result/error: injected into the talker's context as a "[task ...]" message and the
  talker is asked to summarize it in one or two sentences. The full output goes to the
  UI (RTVI server message) and logs/tasks.jsonl.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from agentcall.agents.base import AgentAdapter, AgentEvent, AgentTask

SPOKEN_RESULT_CHARS = 700  # what the talker sees; the UI gets everything

# Errors that mean the backend can't work at all this session (not a task problem).
BACKEND_BROKEN = re.compile(
    r"authenticat|oauth|log ?in|not logged|api key|unauthori[sz]ed|401|403|"
    r"not installed|not on path|connection refused",
    re.I,
)

NICE_NAMES = {
    "claude_code": "Claude Code",
    "codex": "Codex",
    "gemini_cli": "Gemini",
    "openrouter": "OpenRouter",
    "local": "the local model",
}


@dataclass
class TaskInfo:
    id: str
    backend: str
    instruction: str
    started: float = field(default_factory=time.time)
    last_spoken: float = field(default_factory=time.time)
    done: bool = False
    task: AgentTask | None = None


@dataclass
class CallHooks:
    """How the manager reaches the call (provided by the pipeline)."""

    say: Callable[[str], Awaitable[None]]  # speak a short fixed line
    inject_result: Callable[[str], Awaitable[None]]  # add to context + let the talker speak
    to_ui: Callable[[dict], Awaitable[None]]  # full event to the client UI
    can_speak: Callable[[], bool]  # neither user nor bot is speaking
    add_context: Callable[[str], Awaitable[None]] | None = None  # record without replying


class TaskManager:
    def __init__(
        self,
        adapters: dict[str, AgentAdapter],
        default: str,
        *,
        progress_interval: float = 10.0,
        log_path: Path | None = None,
    ):
        self.adapters = adapters
        self.default = default
        self.progress_interval = progress_interval
        self.tasks: dict[str, TaskInfo] = {}
        self.hooks: CallHooks | None = None
        self._consumers: dict[str, asyncio.Task] = {}
        self._log_path = log_path
        self.unavailable: dict[str, str] = {}  # backend -> why (for this session)

    def running(self) -> list[TaskInfo]:
        return [t for t in self.tasks.values() if not t.done]

    async def delegate(self, task: AgentTask, backend: str | None = None) -> str:
        name = backend or self.default
        if name in self.unavailable or name not in self.adapters:
            name = self.fallback(name)
        adapter = self.adapters[name]
        task_id = await adapter.submit(task)
        info = TaskInfo(task_id, adapter.name, task.instruction, task=task)
        self.tasks[task_id] = info
        self._consumers[task_id] = asyncio.create_task(self._consume(adapter, info))
        logger.info(f"[task {task_id}] {adapter.name}: {task.instruction}")
        await self._ui(AgentEvent(task_id, "progress", f"started on {adapter.name}"), info)
        return task_id

    def fallback(self, broken: str) -> str:
        """A working backend to use instead of `broken` (local first)."""
        for name in ("local", self.default, *self.adapters):
            if name != broken and name in self.adapters and name not in self.unavailable:
                return name
        return broken

    async def cancel_latest(self) -> TaskInfo | None:
        running = self.running()
        if not running:
            return None
        info = max(running, key=lambda t: t.started)
        await self.adapters[info.backend].cancel(info.id)
        info.done = True
        logger.info(f"[task {info.id}] cancelled by user")
        return info

    async def stop(self) -> None:
        for t in self._consumers.values():
            t.cancel()
        for a in self.adapters.values():
            await a.stop()

    async def _consume(self, adapter: AgentAdapter, info: TaskInfo) -> None:
        async for ev in adapter.events(info.id):
            await self._ui(ev, info)
            if ev.kind in ("progress", "tool"):
                await self._maybe_progress(info)
            elif ev.kind == "result":
                info.done = True
                await self._deliver(
                    info, f"[task result] {_clip(ev.text)}", spoken_summary(ev.text)
                )
            elif ev.kind == "error" and ev.text != "cancelled":
                info.done = True
                if await self._retry_elsewhere(info, ev.text):
                    return
                await self._deliver(info, f"[task failed] {_clip(ev.text)}")
        info.done = True

    async def _retry_elsewhere(self, info: TaskInfo, error: str) -> bool:
        """The backend itself is broken (e.g. not signed in): rerun on another one."""
        if info.task is None or not BACKEND_BROKEN.search(error):
            return False
        self.unavailable[info.backend] = error[:200]
        if self.default == info.backend:
            self.default = self.fallback(info.backend)
        other = self.fallback(info.backend)
        if other == info.backend:
            return False
        logger.warning(f"[task {info.id}] {info.backend} unavailable ({error[:80]}); -> {other}")
        if self.hooks is not None:
            await self.hooks.say(
                f"{NICE_NAMES.get(info.backend, info.backend)} isn't available right now, "
                f"so I'm using {NICE_NAMES.get(other, other)} instead."
            )
        await self.delegate(info.task, other)
        return True

    async def _maybe_progress(self, info: TaskInfo) -> None:
        h = self.hooks
        now = time.time()
        if h is None or now - info.last_spoken < self.progress_interval or not h.can_speak():
            return
        info.last_spoken = now
        await h.say("Still working on that.")

    async def _deliver(self, info: TaskInfo, text: str, spoken: str | None = None) -> None:
        h = self.hooks
        if h is None:
            return
        # Don't talk over the user: wait (up to a minute) for a quiet moment.
        for _ in range(600):
            if h.can_speak():
                break
            await asyncio.sleep(0.1)
        took = time.time() - info.started
        full = f"{text}\n(task: {info.instruction}; took {took:.0f}s)"
        if spoken and h.add_context is not None:
            # The agent wrote its own spoken summary: say it as is (the small talker
            # tends to garble long results), and keep the full result in the context.
            await h.add_context(full)
            await h.say(spoken)
        else:
            await h.inject_result(full)

    async def _ui(self, ev: AgentEvent, info: TaskInfo) -> None:
        row = {
            "type": "task",
            "id": ev.task_id,
            "backend": info.backend,
            "kind": ev.kind,
            "text": ev.text,
            "instruction": info.instruction,
            "ts": time.time(),
        }
        if self._log_path:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        if self.hooks is not None:
            try:
                await self.hooks.to_ui(row)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"task UI update failed: {e}")


_MD = re.compile(r"[*_`#>]+")


def spoken_summary(text: str, max_chars: int = 260) -> str | None:
    """The agent's opening summary sentence, cleaned up for speech (None if unusable)."""
    for line in (text or "").splitlines():
        line = _MD.sub("", line).strip().lstrip("-• ").strip()
        if not line or line.endswith(":") or len(line.split()) < 4:
            continue
        if len(line) > max_chars:
            cut = max(line.rfind(". ", 0, max_chars), line.rfind("? ", 0, max_chars))
            line = line[: cut + 1] if cut > 40 else line[:max_chars].rsplit(" ", 1)[0] + "."
        return line
    return None


def _clip(text: str) -> str:
    text = text.strip()
    return text if len(text) <= SPOKEN_RESULT_CHARS else text[:SPOKEN_RESULT_CHARS] + " ..."

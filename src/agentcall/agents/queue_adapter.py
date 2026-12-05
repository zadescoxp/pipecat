"""Shared plumbing for adapters: one asyncio task + one event queue per submitted task."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator

from loguru import logger

from agentcall.agents.base import AgentEvent, AgentTask, new_task_id

_DONE = object()


class QueueAdapter:
    """Subclasses implement `_run(task_id, task)` and call `self._emit(...)`."""

    name = "base"

    def __init__(self) -> None:
        self._queues: dict[str, asyncio.Queue] = {}
        self._tasks: dict[str, asyncio.Task] = {}

    async def start(self) -> None:  # most backends need no warm-up
        return None

    async def submit(self, task: AgentTask) -> str:
        task_id = new_task_id()
        self._queues[task_id] = asyncio.Queue()
        self._tasks[task_id] = asyncio.create_task(self._wrap(task_id, task))
        return task_id

    async def _wrap(self, task_id: str, task: AgentTask) -> None:
        try:
            await self._run(task_id, task)
        except asyncio.CancelledError:
            self._emit(task_id, "error", "cancelled")
            raise
        except Exception as e:  # noqa: BLE001
            logger.exception(f"[{self.name}] task {task_id} failed")
            self._emit(task_id, "error", f"{type(e).__name__}: {e}")
        finally:
            q = self._queues.get(task_id)
            if q is not None:
                q.put_nowait(_DONE)

    async def _run(self, task_id: str, task: AgentTask) -> None:  # pragma: no cover
        raise NotImplementedError

    def _emit(self, task_id: str, kind: str, text: str) -> None:
        q = self._queues.get(task_id)
        if q is not None:
            q.put_nowait(AgentEvent(task_id, kind, text))  # type: ignore[arg-type]

    async def events(self, task_id: str) -> AsyncIterator[AgentEvent]:
        q = self._queues.get(task_id)
        if q is None:
            return
        while True:
            ev = await q.get()
            if ev is _DONE:
                break
            yield ev
        self._queues.pop(task_id, None)
        self._tasks.pop(task_id, None)

    async def cancel(self, task_id: str) -> None:
        t = self._tasks.get(task_id)
        if t is not None and not t.done():
            t.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t

    async def stop(self) -> None:
        for task_id in list(self._tasks):
            await self.cancel(task_id)

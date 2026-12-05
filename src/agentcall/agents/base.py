"""Thinker interface: every background agent backend implements AgentAdapter.

The talker never knows which backend runs a task. It submits an AgentTask and reads
AgentEvents (progress, tool use, result, error) back.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

EventKind = Literal["progress", "tool", "result", "error"]


@dataclass
class AgentTask:
    instruction: str  # what the user asked for, cleaned up by the talker
    context: str  # recent transcript + latest screen text + grounded referents
    profile: str = "default"  # active task profile
    tools: list[str] = field(default_factory=list)  # MCP servers allowed for this task
    answer_format: str = "freeform"
    cwd: str | None = None  # working directory, if relevant


@dataclass
class AgentEvent:
    task_id: str
    kind: EventKind
    text: str


@runtime_checkable
class AgentAdapter(Protocol):
    name: str

    async def start(self) -> None: ...

    async def submit(self, task: AgentTask) -> str: ...

    def events(self, task_id: str) -> AsyncIterator[AgentEvent]: ...

    async def cancel(self, task_id: str) -> None: ...

    async def stop(self) -> None: ...


def new_task_id() -> str:
    return uuid.uuid4().hex[:8]

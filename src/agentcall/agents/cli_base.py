"""Shared helpers for CLI coding agents (Claude Code, Codex, Gemini CLI).

- task_prompt(): one prompt format for every CLI agent: the instruction, the call
  context, the answer format, and the "first sentence is read aloud" rule.
- JsonlProcess: runs a CLI that prints one JSON object per line, with a large line
  limit, stderr drained in the background (kept for error messages) and a clean kill
  on cancel.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
from collections import deque
from collections.abc import AsyncIterator
from typing import Any

from loguru import logger

from agentcall.agents.base import AgentTask

LINE_LIMIT = 16 * 1024 * 1024  # tool results can be big single lines

FORMATS = {
    "freeform": "",
    "task_report": (
        "Format the answer as a task report: Done (what you did or found), Changes "
        "(files/items changed), Check next."
    ),
    "analysis": (
        "Format the answer as: Context (what was looked at), Evidence (data from tools, "
        "with sources), Interpretation / scenarios, What would change this view, Open "
        "questions. Exact numbers must come from tool data, never guessed."
    ),
}

VOICE_NOTE = (
    "You were handed this task by a voice assistant on a live call. Start your final "
    "answer with ONE short plain sentence that summarizes the outcome (it is read "
    "aloud), then give the details. The task came from speech recognition, so file and "
    "symbol names may be misheard: look for the closest match before giving up."
)


def task_prompt(task: AgentTask) -> str:
    parts = [f"Task: {task.instruction}"]
    if task.context:
        parts.append(f"Context from the call (recent transcript and screen):\n{task.context}")
    fmt = FORMATS.get(task.answer_format, "")
    if fmt:
        parts.append(fmt)
    parts.append(VOICE_NOTE)
    return "\n\n".join(parts)


def require_binary(command: str) -> str:
    path = shutil.which(command)
    if path is None:
        raise RuntimeError(f"'{command}' is not installed or not on PATH")
    return path


class JsonlProcess:
    """A subprocess whose stdout is JSON lines."""

    def __init__(self, cmd: list[str], *, cwd: str | None, stdin: bool = False):
        self.cmd = cmd
        self.cwd = cwd
        self._stdin = stdin
        self.proc: asyncio.subprocess.Process | None = None
        self.stderr_tail: deque[str] = deque(maxlen=20)
        self._stderr_task: asyncio.Task | None = None

    async def start(self) -> None:
        logger.debug(f"spawn: {' '.join(self.cmd[:6])} ... (cwd={self.cwd})")
        self.proc = await asyncio.create_subprocess_exec(
            *self.cmd,
            cwd=self.cwd,
            stdin=asyncio.subprocess.PIPE if self._stdin else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=LINE_LIMIT,
        )
        self._stderr_task = asyncio.create_task(self._drain_stderr())

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def _drain_stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        async for line in self.proc.stderr:
            self.stderr_tail.append(line.decode(errors="replace").rstrip())

    async def send(self, obj: dict[str, Any]) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(obj) + "\n").encode())
        await self.proc.stdin.drain()

    async def lines(self) -> AsyncIterator[dict[str, Any]]:
        """JSON objects from stdout until EOF; non-JSON lines are logged and skipped."""
        assert self.proc is not None and self.proc.stdout is not None
        while True:
            raw = await self.proc.stdout.readline()
            if not raw:
                return
            text = raw.decode(errors="replace").strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                logger.debug(f"non-JSON output: {text[:200]}")
                continue
            if isinstance(obj, dict):
                yield obj

    def error_text(self, fallback: str) -> str:
        tail = " | ".join(line for line in self.stderr_tail if line)[-500:]
        return f"{fallback}: {tail}" if tail else fallback

    async def kill(self) -> None:
        if self.proc is not None and self.proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self.proc.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.proc.wait(), 5)
        if self._stderr_task is not None:
            self._stderr_task.cancel()

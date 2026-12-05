"""Claude Code as a thinker: one persistent headless session.

    claude -p --input-format stream-json --output-format stream-json --verbose

The process stays alive between tasks (no startup cost per task, and the session
keeps its context), so tasks run one at a time. Each task is one user message;
stdout then streams `assistant` messages (text and tool_use blocks) and ends with a
`result` message. Cancel sends an interrupt control request and, if the session doesn't
finish the turn quickly, kills the process (the next task starts a fresh one).

Safety: the default permission mode is `dontAsk` with read-only tools, so nothing is
changed without the user opting in through config (e.g. permission_mode = "acceptEdits").
"""

from __future__ import annotations

import asyncio
import itertools
import json
from typing import Any

from loguru import logger

from agentcall.agents.base import AgentTask
from agentcall.agents.cli_base import JsonlProcess, require_binary, task_prompt
from agentcall.agents.queue_adapter import QueueAdapter

READ_ONLY_TOOLS = ["Read", "Grep", "Glob", "LS"]


def summarize_tool(name: str, args: dict[str, Any]) -> str:
    for key in ("file_path", "path", "pattern", "command", "url", "query"):
        if key in args:
            return f"{name} {str(args[key])[:160]}"
    return f"{name} {json.dumps(args)[:160]}"


class ClaudeCodeAdapter(QueueAdapter):
    def __init__(
        self,
        *,
        name: str = "claude_code",
        command: str = "claude",
        model: str | None = None,
        permission_mode: str = "dontAsk",
        allowed_tools: list[str] | None = None,
        mcp_config: str | None = None,
        extra_args: list[str] | None = None,
        cwd: str | None = None,
        interrupt_timeout: float = 3.0,
    ):
        super().__init__()
        self.name = name
        self._command = command
        self._model = model
        self._permission_mode = permission_mode
        self._allowed = READ_ONLY_TOOLS if allowed_tools is None else allowed_tools
        self._mcp_config = mcp_config
        self._extra = extra_args or []
        self._cwd = cwd
        self._interrupt_timeout = interrupt_timeout
        self._proc: JsonlProcess | None = None
        self._lock = asyncio.Lock()
        self._req_ids = itertools.count(1)

    @classmethod
    def from_config(cls, name: str, cfg: dict[str, Any], **kw: Any) -> ClaudeCodeAdapter:
        require_binary(cfg.get("command", "claude"))
        return cls(
            name=name,
            command=cfg.get("command", "claude"),
            model=cfg.get("model") or None,
            permission_mode=cfg.get("permission_mode", "dontAsk"),
            allowed_tools=cfg.get("allowed_tools"),
            extra_args=cfg.get("extra_args"),
            **kw,
        )

    def build_command(self) -> list[str]:
        cmd = [
            self._command,
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--permission-mode",
            self._permission_mode,
        ]
        if self._model:
            cmd += ["--model", self._model]
        if self._allowed:
            cmd += ["--allowedTools", ",".join(self._allowed)]
        if self._mcp_config:
            cmd += ["--mcp-config", self._mcp_config]
        return cmd + list(self._extra)

    async def start(self) -> None:
        await self._ensure(self._cwd)

    async def _ensure(self, cwd: str | None) -> JsonlProcess:
        if self._proc is not None and self._proc.alive and self._proc.cwd == cwd:
            return self._proc
        if self._proc is not None:
            await self._proc.kill()
        self._proc = JsonlProcess(self.build_command(), cwd=cwd, stdin=True)
        await self._proc.start()
        return self._proc

    async def stop(self) -> None:
        await super().stop()
        if self._proc is not None:
            await self._proc.kill()
            self._proc = None

    def set_mcp_config(self, path: str | None, allowed_tools: list[str] | None = None) -> None:
        """Read-only MCP servers for the session (takes effect when it next starts)."""
        self._mcp_config = path
        for t in allowed_tools or []:
            if t not in self._allowed:
                self._allowed = [*self._allowed, t]

    async def _run(self, task_id: str, task: AgentTask) -> None:
        async with self._lock:
            proc = await self._ensure(task.cwd or self._cwd)
            self._emit(
                task_id, "progress", f"Started with Claude Code ({self._model or 'default'})"
            )
            await proc.send(
                {"type": "user", "message": {"role": "user", "content": task_prompt(task)}}
            )
            try:
                await self._read_turn(task_id, proc)
            except asyncio.CancelledError:
                await self._interrupt(proc)
                raise

    async def _read_turn(self, task_id: str, proc: JsonlProcess) -> None:
        last_text = ""
        async for msg in proc.lines():
            kind = msg.get("type")
            if kind == "assistant":
                for block in (msg.get("message") or {}).get("content") or []:
                    if block.get("type") == "text" and block.get("text", "").strip():
                        last_text = block["text"].strip()
                        self._emit(task_id, "progress", last_text.splitlines()[0][:200])
                    elif block.get("type") == "tool_use":
                        args = block.get("input") or {}
                        self._emit(task_id, "tool", summarize_tool(block.get("name", "?"), args))
            elif kind == "result":
                text = str(msg.get("result") or last_text or "").strip()
                if msg.get("is_error") or msg.get("subtype", "success") != "success":
                    self._emit(task_id, "error", text or f"Claude Code: {msg.get('subtype')}")
                else:
                    self._emit(task_id, "result", text or "(no answer)")
                return
        # stdout closed before a result: the process died.
        self._emit(task_id, "error", proc.error_text("Claude Code exited"))
        await proc.kill()

    async def _interrupt(self, proc: JsonlProcess) -> None:
        """Stop the current turn but keep the session if it finishes quickly."""
        try:
            await proc.send(
                {
                    "type": "control_request",
                    "request_id": f"req_{next(self._req_ids)}",
                    "request": {"subtype": "interrupt"},
                }
            )

            async def drain() -> None:
                async for msg in proc.lines():
                    if msg.get("type") == "result":
                        return

            await asyncio.wait_for(drain(), self._interrupt_timeout)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[{self.name}] interrupt failed ({e}); restarting the session")
            await proc.kill()

"""OpenAI Codex CLI as a thinker.

    codex exec --json --sandbox read-only [-m MODEL] PROMPT
    codex exec --json ... resume THREAD_ID PROMPT     (follow-up tasks, same thread)

`codex exec` has no long-lived stdin session, so each task is one process; with
`resume = true` follow-up tasks continue the same thread, which keeps its context.
JSONL events: thread.started, item.started / item.completed (agent_message,
command_execution, file_change, mcp_tool_call, reasoning), turn.completed, turn.failed,
error. The sandbox defaults to read-only.

Not verified on this machine (Codex isn't installed); the parser ignores unknown events.
"""

from __future__ import annotations

import asyncio
from typing import Any

from agentcall.agents.base import AgentTask
from agentcall.agents.cli_base import JsonlProcess, require_binary, task_prompt
from agentcall.agents.queue_adapter import QueueAdapter


def describe_item(item: dict[str, Any]) -> tuple[str, str] | None:
    """(event kind, text) for a completed Codex item, or None to skip it."""
    t = item.get("type") or item.get("item_type")
    if t in ("agent_message", "assistant_message"):
        return "message", str(item.get("text") or "")
    if t == "command_execution":
        return "tool", f"run {str(item.get('command') or '')[:160]}"
    if t == "file_change":
        paths = [c.get("path", "?") for c in item.get("changes") or []]
        return "tool", f"edit {', '.join(paths)[:160]}"
    if t == "mcp_tool_call":
        return "tool", f"{item.get('server', '')}.{item.get('tool', '')}"
    if t == "web_search":
        return "tool", f"search {str(item.get('query') or '')[:160]}"
    if t == "reasoning":
        return "progress", str(item.get("text") or "").splitlines()[0][:200] if item.get(
            "text"
        ) else None
    return None


class CodexAdapter(QueueAdapter):
    def __init__(
        self,
        *,
        name: str = "codex",
        command: str = "codex",
        model: str | None = None,
        sandbox: str = "read-only",
        resume: bool = True,
        extra_args: list[str] | None = None,
    ):
        super().__init__()
        self.name = name
        self._command = command
        self._model = model
        self._sandbox = sandbox
        self._resume = resume
        self._extra = extra_args or []
        self._thread_id: str | None = None
        self._lock = asyncio.Lock()

    @classmethod
    def from_config(cls, name: str, cfg: dict[str, Any], **kw: Any) -> CodexAdapter:
        require_binary(cfg.get("command", "codex"))
        return cls(
            name=name,
            command=cfg.get("command", "codex"),
            model=cfg.get("model") or None,
            sandbox=cfg.get("sandbox", "read-only"),
            resume=cfg.get("resume", True),
            extra_args=cfg.get("extra_args"),
            **kw,
        )

    def add_args(self, args: list[str]) -> None:
        """Extra CLI arguments, e.g. MCP server overrides from the tools layer."""
        self._extra = [*self._extra, *args]

    def build_command(self, prompt: str) -> list[str]:
        cmd = [self._command, "exec", "--json", "--skip-git-repo-check"]
        cmd += ["--sandbox", self._sandbox]
        if self._model:
            cmd += ["-m", self._model]
        cmd += list(self._extra)
        if self._resume and self._thread_id:
            cmd += ["resume", self._thread_id]
        return [*cmd, prompt]

    async def _run(self, task_id: str, task: AgentTask) -> None:
        async with self._lock:  # one task at a time keeps the resumed thread consistent
            proc = JsonlProcess(self.build_command(task_prompt(task)), cwd=task.cwd)
            await proc.start()
            self._emit(task_id, "progress", f"Started with Codex ({self._model or 'default'})")
            try:
                await self._read(task_id, proc)
            finally:
                await proc.kill()

    async def _read(self, task_id: str, proc: JsonlProcess) -> None:
        last_message = ""
        async for ev in proc.lines():
            t = ev.get("type", "")
            if t == "thread.started" and ev.get("thread_id"):
                self._thread_id = ev["thread_id"]
            elif t == "item.completed":
                d = describe_item(ev.get("item") or {})
                if d is None:
                    continue
                kind, text = d
                if kind == "message":
                    last_message = text.strip() or last_message
                elif text:
                    self._emit(task_id, kind, text)
            elif t == "turn.failed":
                err = (ev.get("error") or {}).get("message") or "turn failed"
                self._emit(task_id, "error", f"Codex: {err}")
                return
            elif t == "error":
                self._emit(task_id, "error", f"Codex: {ev.get('message') or ev}")
                return
            elif t == "turn.completed":
                self._emit(task_id, "result", last_message or "(no answer)")
                return
        if last_message:
            self._emit(task_id, "result", last_message)
        else:
            self._emit(task_id, "error", proc.error_text("Codex exited without an answer"))

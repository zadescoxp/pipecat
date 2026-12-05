"""Google Gemini CLI as a thinker.

    gemini -p PROMPT --output-format stream-json [-m MODEL] [--approval-mode MODE]

Headless Gemini CLI has no long-lived stdin session, so each task is one process.
JSONL events: init (session_id, model), message (role, content, delta), tool_use
(tool_name, parameters), tool_result (status), error, result (status, stats). Assistant
message deltas are joined into the answer.

Approval mode defaults to "default" (anything that needs approval is refused in
headless mode), so nothing is changed unless the user opts in through config.
Not verified on this machine (Gemini CLI isn't installed); unknown events are ignored.
"""

from __future__ import annotations

import json
from typing import Any

from agentcall.agents.base import AgentTask
from agentcall.agents.cli_base import JsonlProcess, require_binary, task_prompt
from agentcall.agents.queue_adapter import QueueAdapter


class GeminiCLIAdapter(QueueAdapter):
    def __init__(
        self,
        *,
        name: str = "gemini_cli",
        command: str = "gemini",
        model: str | None = None,
        approval_mode: str = "default",
        extra_args: list[str] | None = None,
    ):
        super().__init__()
        self.name = name
        self._command = command
        self._model = model
        self._approval = approval_mode
        self._extra = extra_args or []
        self._env: dict[str, str] = {}

    def set_env(self, env: dict[str, str]) -> None:
        """Extra environment, e.g. the MCP settings file from the tools layer."""
        self._env.update(env)

    @classmethod
    def from_config(cls, name: str, cfg: dict[str, Any], **kw: Any) -> GeminiCLIAdapter:
        require_binary(cfg.get("command", "gemini"))
        return cls(
            name=name,
            command=cfg.get("command", "gemini"),
            model=cfg.get("model") or None,
            approval_mode=cfg.get("approval_mode", "default"),
            extra_args=cfg.get("extra_args"),
            **kw,
        )

    def build_command(self, prompt: str) -> list[str]:
        cmd = [self._command, "-p", prompt, "--output-format", "stream-json"]
        cmd += ["--approval-mode", self._approval]
        if self._model:
            cmd += ["-m", self._model]
        return cmd + list(self._extra)

    async def _run(self, task_id: str, task: AgentTask) -> None:
        proc = JsonlProcess(
            self.build_command(task_prompt(task)), cwd=task.cwd, env=self._env or None
        )
        await proc.start()
        self._emit(task_id, "progress", f"Started with Gemini CLI ({self._model or 'default'})")
        try:
            await self._read(task_id, proc)
        finally:
            await proc.kill()

    async def _read(self, task_id: str, proc: JsonlProcess) -> None:
        parts: list[str] = []
        async for ev in proc.lines():
            t = ev.get("type")
            if t == "message" and ev.get("role") == "assistant":
                text = str(ev.get("content") or "")
                if ev.get("delta"):
                    parts.append(text)
                else:
                    parts = [text]
            elif t == "tool_use":
                args = json.dumps(ev.get("parameters") or {})[:160]
                self._emit(task_id, "tool", f"{ev.get('tool_name', '?')} {args}")
            elif t == "error":
                self._emit(task_id, "error", f"Gemini CLI: {ev.get('message') or ev}")
                return
            elif t == "result":
                answer = "".join(parts).strip()
                if ev.get("status", "success") != "success":
                    err = (ev.get("error") or {}).get("message") or ev.get("status")
                    self._emit(task_id, "error", f"Gemini CLI: {err}")
                else:
                    self._emit(task_id, "result", answer or "(no answer)")
                return
        answer = "".join(parts).strip()
        if answer:
            self._emit(task_id, "result", answer)
        else:
            self._emit(task_id, "error", proc.error_text("Gemini CLI exited without an answer"))

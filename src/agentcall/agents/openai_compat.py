"""OpenAI-compatible thinker: Ollama (default, local, free) or OpenRouter (optional).

One adapter, presets in config:
    [thinkers.local]       base_url = "http://localhost:11434/v1", model = "..."
    [thinkers.openrouter]  base_url = "https://openrouter.ai/api/v1", api_key_env = "..."

Minimal tool loop: the model may call tools (workspace read-only tools now, MCP tools in
Phase 6); results are fed back until it answers or max_steps is reached.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from loguru import logger

from agentcall.agents.base import AgentTask
from agentcall.agents.queue_adapter import QueueAdapter
from agentcall.agents.toolcalls import ToolCall, parse_tool_calls, strip_tool_calls
from agentcall.agents.workspace_tools import SCHEMAS as WORKSPACE_SCHEMAS
from agentcall.agents.workspace_tools import WorkspaceTools
from agentcall.metrics.memory import log_memory

# (schemas, executor) for extra tools, e.g. MCP. executor(name, args) -> result text.
ToolSource = Callable[
    [AgentTask], tuple[list[dict[str, Any]], Callable[[str, dict], Awaitable[str]]]
]

FORMAT_INSTRUCTIONS = {
    "freeform": "Answer directly and completely.",
    "task_report": (
        "Answer as a task report with sections: Done (what you did or found), "
        "Changes (files/items, with exact code if you propose edits), Check next."
    ),
    "analysis": (
        "Answer with sections: Context (what was looked at), Evidence (data from tools, "
        "with sources), Interpretation / scenarios, What would change this view, "
        "Open questions. Exact numbers must come from tool data, never guessed."
    ),
}

SYSTEM = """You are a background agent working for a user who is on a live voice call with \
an assistant. The assistant handed you a task. Work it out carefully and reply with your \
final answer. Start with ONE short plain sentence that summarizes the outcome (it will be \
read aloud), then the details. You can't modify files; if a change is needed, show the \
exact code to change. {fmt}{tools}"""

TOOLS_RULE = (
    "\nYou have tools. NEVER describe a file, data or result you haven't fetched with a tool "
    "in this conversation: call the tool first (e.g. read_file before explaining a file), "
    "then answer from what it returned. The task came from speech recognition, so file "
    "and symbol names may be misheard (e.g. 'mlxworker' for 'mlx_worker'): if something "
    "isn't found, use list_files or a shorter search to find the closest match before "
    "giving up. To call a tool reply with only: "
    '{"name": "<tool>", "arguments": {...}}'
)


class OpenAICompatAdapter(QueueAdapter):
    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        model: str,
        api_key: str | None = None,
        temperature: float = 0.2,
        max_steps: int = 8,
        timeout: float = 300.0,
        extra_tools: ToolSource | None = None,
    ):
        super().__init__()
        self.name = name
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._temperature = temperature
        self._max_steps = max_steps
        self._timeout = timeout
        self._extra_tools = extra_tools
        self._client: httpx.AsyncClient | None = None

    @classmethod
    def from_config(cls, name: str, cfg: dict[str, Any], **kw) -> OpenAICompatAdapter:
        key = None
        if cfg.get("api_key_env"):
            key = os.environ.get(cfg["api_key_env"])
            if not key:
                raise RuntimeError(f"thinker '{name}' needs env var {cfg['api_key_env']}")
        return cls(name=name, base_url=cfg["base_url"], model=cfg["model"], api_key=key, **kw)

    async def start(self) -> None:
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        self._client = httpx.AsyncClient(timeout=self._timeout, headers=headers)

    async def stop(self) -> None:
        await super().stop()
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _chat(self, messages: list[dict], tools: list[dict]) -> dict:
        if self._client is None:
            await self.start()
        assert self._client is not None
        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "stream": False,
        }
        if tools:
            body["tools"] = tools
        r = await self._client.post(f"{self._base_url}/chat/completions", json=body)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]

    async def _run(self, task_id: str, task: AgentTask) -> None:
        ws = WorkspaceTools(task.cwd) if task.cwd and os.path.isdir(task.cwd) else None
        tools: list[dict] = list(WORKSPACE_SCHEMAS) if ws else []
        extra_exec = None
        if self._extra_tools is not None:
            extra_schemas, extra_exec = self._extra_tools(task)
            tools += extra_schemas
        fmt = FORMAT_INSTRUCTIONS.get(task.answer_format, FORMAT_INSTRUCTIONS["freeform"])
        user = f"Task: {task.instruction}"
        if task.cwd:
            user += f"\nWorkspace: {task.cwd}"
        if task.context:
            user += f"\n\nContext from the call:\n{task.context}"
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": SYSTEM.format(fmt=fmt, tools=TOOLS_RULE if tools else ""),
            },
            {"role": "user", "content": user},
        ]
        t0 = time.perf_counter()
        self._emit(task_id, "progress", f"Started with {self._model}")
        for step in range(self._max_steps):
            msg = await self._chat(messages, tools)
            if step == 0:
                log_memory(f"thinker {self.name} first response {time.perf_counter() - t0:.1f}s")
            content = msg.get("content") or ""
            calls = [
                ToolCall(
                    c["function"]["name"],
                    _loads(c["function"].get("arguments")),
                    c.get("id"),
                )
                for c in (msg.get("tool_calls") or [])
            ]
            native = bool(calls)
            if not calls and tools:
                calls = parse_tool_calls(content)
            if not calls:
                self._emit(task_id, "result", strip_tool_calls(content) or "(no answer)")
                return
            messages.append(
                {"role": "assistant", "content": content, "tool_calls": msg["tool_calls"]}
                if native
                else {"role": "assistant", "content": content}
            )
            for c in calls:
                self._emit(task_id, "tool", f"{c.name} {json.dumps(c.arguments)[:200]}")
                if ws is not None and c.name in ("list_files", "read_file", "search"):
                    out = ws.call(c.name, c.arguments)
                elif extra_exec is not None:
                    out = await extra_exec(c.name, c.arguments)
                else:
                    out = f"error: tool {c.name} is not available"
                if native:
                    messages.append(
                        {"role": "tool", "tool_call_id": c.id or c.name, "content": out}
                    )
                else:
                    messages.append({"role": "user", "content": f"Result of {c.name}:\n{out}"})
        logger.warning(f"[{self.name}] task {task_id} hit max_steps")
        msg = await self._chat(
            messages + [{"role": "user", "content": "Stop using tools. Give your final answer."}],
            [],
        )
        self._emit(task_id, "result", strip_tool_calls(msg.get("content") or "(no answer)"))


def _loads(v: Any) -> dict:
    if isinstance(v, dict):
        return v
    try:
        d = json.loads(v or "{}")
        return d if isinstance(d, dict) else {}
    except json.JSONDecodeError:
        return {}

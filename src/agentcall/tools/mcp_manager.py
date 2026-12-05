"""Starts the configured MCP servers and exposes their tools to any backend.

Config (config/default.toml):

    [[mcp_servers]]
    name = "notes"
    command = "uv"                      # stdio server, or url = "http://..." (streamable HTTP)
    args = ["run", "python", "examples/mcp/notes_server.py"]
    access = "read"                     # read | write
    used_by = ["thinker"]               # talker | thinker | both

- Tools are exposed in one OpenAI function-calling format, named "<server>__<tool>".
- Read/write gating: on an access="read" server every tool is read-only, except a tool
  the server itself marks destructive. On an access="write" server every tool is a write
  tool unless the server marks it read-only. A write tool is only called after an
  explicit spoken "yes" for that exact action (the `confirm` callback); without a
  confirm callback write tools are refused.
- Each server runs in its own asyncio task (the MCP client's context must be entered
  and exited in the same task); a server that fails to start is logged and skipped.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

ConfirmFn = Callable[[str], Awaitable[bool]]  # spoken question -> user said yes?

TOOL_TIMEOUT = 60.0
MAX_RESULT_CHARS = 12_000


@dataclass
class MCPServerConfig:
    name: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    access: str = "read"
    used_by: list[str] = field(default_factory=lambda: ["thinker"])
    cwd: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MCPServerConfig:
        access = d.get("access", "read")
        if access not in ("read", "write"):
            raise ValueError(f"MCP server {d.get('name')}: access must be read or write")
        used_by = d.get("used_by", ["thinker"])
        if isinstance(used_by, str):
            used_by = [used_by]
        return cls(
            name=d["name"],
            command=d.get("command"),
            args=list(d.get("args", [])),
            env=dict(d.get("env", {})),
            url=d.get("url"),
            access=access,
            used_by=used_by,
            cwd=d.get("cwd"),
        )

    def used_by_role(self, role: str) -> bool:
        return role in self.used_by or "both" in self.used_by


@dataclass
class MCPTool:
    server: str
    name: str
    description: str
    schema: dict[str, Any]
    write: bool

    @property
    def qualified(self) -> str:
        return re.sub(r"[^A-Za-z0-9_-]", "_", f"{self.server}__{self.name}")[:64]

    def openai_schema(self) -> dict[str, Any]:
        desc = self.description or self.name
        if self.write:
            desc = "[WRITE: needs the user's spoken confirmation] " + desc
        return {
            "type": "function",
            "function": {
                "name": self.qualified,
                "description": desc[:1000],
                "parameters": self.schema or {"type": "object", "properties": {}},
            },
        }


def is_write_tool(server_access: str, annotations: Any) -> bool:
    read_only = getattr(annotations, "read_only_hint", None) if annotations else None
    destructive = getattr(annotations, "destructive_hint", None) if annotations else None
    if server_access == "write":
        return read_only is not True
    return destructive is True and read_only is not True


def result_text(result: Any) -> str:
    parts = []
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(text)
        else:
            parts.append(f"[{getattr(block, 'type', 'content')}]")
    structured = getattr(result, "structured_content", None)
    if not parts and structured is not None:
        parts.append(json.dumps(structured)[:MAX_RESULT_CHARS])
    text = "\n".join(parts) or "(empty result)"
    if getattr(result, "is_error", False):
        text = f"error: {text}"
    return text[:MAX_RESULT_CHARS]


def describe_call(tool: MCPTool, args: dict[str, Any]) -> str:
    """Short spoken description of a write action, for the confirmation question."""
    shown = ", ".join(f"{k} {str(v)[:60]}" for k, v in list(args.items())[:4])
    return f"{tool.name.replace('_', ' ')} on {tool.server}" + (f" with {shown}" if shown else "")


class _Server:
    def __init__(self, cfg: MCPServerConfig):
        self.cfg = cfg
        self.client: Any = None
        self.tools: list[MCPTool] = []
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None
        self.error: str | None = None

    def _target(self) -> Any:
        if self.cfg.url:
            return self.cfg.url
        from mcp.client.stdio import StdioServerParameters

        if not self.cfg.command:
            raise ValueError(f"MCP server {self.cfg.name}: needs command or url")
        return StdioServerParameters(
            command=self.cfg.command,
            args=self.cfg.args,
            env=self.cfg.env or None,
            cwd=self.cfg.cwd,
        )

    async def run(self) -> None:
        from mcp import Client

        try:
            async with Client(self._target()) as client:
                self.client = client
                listed = await client.list_tools()
                self.tools = [
                    MCPTool(
                        server=self.cfg.name,
                        name=t.name,
                        description=t.description or "",
                        schema=t.input_schema,
                        write=is_write_tool(self.cfg.access, t.annotations),
                    )
                    for t in listed.tools
                ]
                self._ready.set()
                await self._stop.wait()
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.client = None
            self._ready.set()

    async def start(self, timeout: float) -> None:
        self._task = asyncio.create_task(self.run())
        try:
            await asyncio.wait_for(self._ready.wait(), timeout)
        except TimeoutError:
            self.error = f"did not start within {timeout:.0f}s"

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._task, 5)
            if not self._task.done():
                self._task.cancel()


class MCPClientManager:
    def __init__(self, servers: list[MCPServerConfig], *, start_timeout: float = 20.0):
        self.configs = servers
        self.confirm: ConfirmFn | None = None
        self._servers: dict[str, _Server] = {}
        self._start_timeout = start_timeout

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> MCPClientManager:
        return cls([MCPServerConfig.from_dict(d) for d in cfg.get("mcp_servers", [])])

    async def start(self) -> None:
        servers = [_Server(c) for c in self.configs]
        await asyncio.gather(*(s.start(self._start_timeout) for s in servers))
        for s in servers:
            if s.client is None:
                logger.warning(f"[mcp] {s.cfg.name} unavailable: {s.error}")
                await s.stop()
                continue
            self._servers[s.cfg.name] = s
            writes = [t.name for t in s.tools if t.write]
            logger.info(
                f"[mcp] {s.cfg.name}: {len(s.tools)} tools ({s.cfg.access}"
                + (f"; write tools: {writes}" if writes else "")
                + ")"
            )

    async def stop(self) -> None:
        for s in self._servers.values():
            await s.stop()
        self._servers.clear()

    @property
    def server_names(self) -> list[str]:
        return list(self._servers)

    def tools(self, *, role: str = "thinker", servers: list[str] | None = None) -> list[MCPTool]:
        out = []
        for s in self._servers.values():
            if not s.cfg.used_by_role(role):
                continue
            if servers is not None and s.cfg.name not in servers:
                continue
            out.extend(s.tools)
        return out

    def schemas(self, *, role: str = "thinker", servers: list[str] | None = None) -> list[dict]:
        return [t.openai_schema() for t in self.tools(role=role, servers=servers)]

    def find(self, qualified: str) -> MCPTool | None:
        for s in self._servers.values():
            for t in s.tools:
                if t.qualified == qualified:
                    return t
        return None

    async def call(
        self,
        qualified: str,
        args: dict[str, Any],
        *,
        role: str = "thinker",
        servers: list[str] | None = None,
        timeout: float = TOOL_TIMEOUT,
    ) -> str:
        """Call a tool. `timeout` covers the server call, not the user's confirmation."""
        tool = self.find(qualified)
        if tool is None:
            return f"error: unknown tool {qualified}"
        server = self._servers[tool.server]
        if not server.cfg.used_by_role(role) or (
            servers is not None and tool.server not in servers
        ):
            return f"error: tool {qualified} is not allowed here"
        if tool.write:
            if self.confirm is None:
                return f"error: {qualified} changes things and needs spoken confirmation"
            if not await self.confirm(describe_call(tool, args)):
                return "error: the user did not approve this action; do not retry it"
        if server.client is None:
            return f"error: MCP server {tool.server} is not running"
        try:
            result = await asyncio.wait_for(server.client.call_tool(tool.name, args or {}), timeout)
        except TimeoutError:
            return f"error: {qualified} took longer than {timeout:.0f}s"
        except Exception as e:  # noqa: BLE001
            return f"error: {type(e).__name__}: {e}"
        return result_text(result)

    def tool_source(self) -> Callable[[Any], tuple[list[dict], Callable[..., Awaitable[str]]]]:
        """For OpenAICompatAdapter: the task's allowed servers' tools + an executor."""

        def source(task: Any):
            allowed = list(task.tools) if getattr(task, "tools", None) else None

            async def run(name: str, args: dict[str, Any]) -> str:
                return await self.call(name, args, servers=allowed)

            return self.schemas(servers=allowed), run

        return source

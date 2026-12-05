"""Write MCP config for CLI agents from the same [[mcp_servers]] TOML.

CLI agents (Claude Code, Codex, Gemini CLI) call MCP tools themselves, outside our
spoken-confirmation gate, so only access="read" servers used by the thinker are passed
to them. Write-capable servers stay with the local / OpenRouter thinkers, where every
write call needs a spoken "yes".

- Claude Code: a JSON file for --mcp-config, plus "mcp__<server>" allowed-tool entries.
- Codex: `-c mcp_servers.<name>.<key>=<value>` overrides for `codex exec`.
- Gemini CLI: a settings.json with "mcpServers" (point GEMINI_CLI_SYSTEM_SETTINGS_PATH
  at it, or copy it to .gemini/settings.json).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentcall.tools.mcp_manager import MCPServerConfig


def cli_servers(
    servers: list[MCPServerConfig], allowed: list[str] | None = None
) -> list[MCPServerConfig]:
    return [
        s
        for s in servers
        if s.access == "read" and s.used_by_role("thinker") and (not allowed or s.name in allowed)
    ]


def _entry(s: MCPServerConfig) -> dict[str, Any]:
    if s.url:
        return {"type": "http", "url": s.url}
    d: dict[str, Any] = {"command": s.command, "args": s.args}
    if s.env:
        d["env"] = s.env
    if s.cwd:
        d["cwd"] = s.cwd
    return d


def claude_code_config(servers: list[MCPServerConfig], out_dir: Path) -> tuple[Path, list[str]]:
    """(path of the --mcp-config file, allowedTools entries for those servers)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "claude_mcp.json"
    path.write_text(json.dumps({"mcpServers": {s.name: _entry(s) for s in servers}}, indent=2))
    return path, [f"mcp__{s.name}" for s in servers]


def codex_overrides(servers: list[MCPServerConfig]) -> list[str]:
    args: list[str] = []
    for s in servers:
        prefix = f"mcp_servers.{s.name}"
        if s.url:
            args += ["-c", f"{prefix}.url={json.dumps(s.url)}"]
            continue
        args += ["-c", f"{prefix}.command={json.dumps(s.command)}"]
        args += ["-c", f"{prefix}.args={json.dumps(s.args)}"]
        for k, v in s.env.items():
            args += ["-c", f"{prefix}.env.{k}={json.dumps(v)}"]
    return args


def gemini_settings(servers: list[MCPServerConfig], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "gemini_settings.json"
    entries = {}
    for s in servers:
        e = _entry(s)
        if s.url:
            e = {"httpUrl": s.url}
        entries[s.name] = e
    path.write_text(json.dumps({"mcpServers": entries}, indent=2))
    return path

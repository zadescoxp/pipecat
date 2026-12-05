"""A tiny example MCP server: searchable notes, with one read and one write tool.

Used by the tests and as a template for your own servers. Notes live in a JSON file
(NOTES_FILE env var, default ./notes.json).

    uv run python examples/mcp/notes_server.py      # stdio
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations

server = MCPServer("notes")


def _path() -> Path:
    return Path(os.environ.get("NOTES_FILE", "notes.json"))


def _load() -> list[str]:
    p = _path()
    return json.loads(p.read_text()) if p.exists() else []


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def search_notes(query: str) -> str:
    """Find notes containing the query (case-insensitive)."""
    hits = [n for n in _load() if query.lower() in n.lower()]
    return "\n".join(hits) if hits else "(no matching notes)"


@server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False))
def add_note(text: str) -> str:
    """Save a new note."""
    notes = _load()
    notes.append(text)
    _path().write_text(json.dumps(notes, indent=1))
    return f"saved note #{len(notes)}"


if __name__ == "__main__":
    server.run("stdio")

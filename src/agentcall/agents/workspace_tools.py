"""Built-in read-only workspace tools for function-calling thinkers (local / OpenRouter).

Read-only on purpose: CLAUDE.md requires an explicit spoken "yes" for any write action,
so edits go through MCP write tools with confirmation (Phase 6) or through a CLI agent
with its own permission model (Claude Code / Codex / Gemini). Paths can't escape the
workspace root.
"""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path
from typing import Any

MAX_READ = 12_000
MAX_LIST = 300
SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".mypy_cache", ".ruff_cache"}

SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a directory of the workspace (recursive).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative dir, default '.'"},
                    "pattern": {"type": "string", "description": "Glob like '*.py'"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Find lines containing a string in workspace files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "pattern": {"type": "string", "description": "Glob filter, e.g. '*.py'"},
                },
                "required": ["query"],
            },
        },
    },
]


class WorkspaceTools:
    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root).expanduser().resolve()

    def _resolve(self, rel: str) -> Path:
        p = (self.root / (rel or ".")).resolve()
        if p != self.root and self.root not in p.parents:
            raise ValueError(f"path outside workspace: {rel}")
        return p

    def _walk(self, base: Path):
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
            for f in filenames:
                yield Path(dirpath) / f

    def list_files(self, path: str = ".", pattern: str = "*") -> str:
        base = self._resolve(path)
        if not base.is_dir():
            top = sorted(p.name for p in self.root.iterdir() if not p.name.startswith("."))
            return f"error: no directory '{path}'. Top level of the workspace: {', '.join(top)}"
        out = []
        for f in self._walk(base):
            if fnmatch.fnmatch(f.name, pattern or "*"):
                out.append(str(f.relative_to(self.root)))
                if len(out) >= MAX_LIST:
                    out.append("... (truncated)")
                    break
        return "\n".join(sorted(out)) or "(no files)"

    def read_file(self, path: str) -> str:
        p = self._resolve(path)
        if not p.is_file():
            stem = re.sub(r"[^a-z0-9]", "", p.stem.lower())
            near = [
                str(f.relative_to(self.root))
                for f in self._walk(self.root)
                if stem and stem in re.sub(r"[^a-z0-9]", "", f.stem.lower())
            ][:10]
            hint = f" Similar files: {', '.join(near)}" if near else ""
            return f"error: no file '{path}'.{hint}"
        text = p.read_text(errors="replace")
        if len(text) > MAX_READ:
            text = text[:MAX_READ] + f"\n... (truncated, {len(text)} chars total)"
        return text

    def search(self, query: str, pattern: str = "*") -> str:
        hits = []
        for f in self._walk(self.root):
            if not fnmatch.fnmatch(f.name, pattern or "*"):
                continue
            try:
                for i, line in enumerate(f.read_text(errors="ignore").splitlines(), 1):
                    if query in line:
                        hits.append(f"{f.relative_to(self.root)}:{i}: {line.strip()[:200]}")
                        if len(hits) >= 100:
                            return "\n".join(hits) + "\n... (truncated)"
            except OSError:
                continue
        return "\n".join(hits) or "(no matches)"

    def call(self, name: str, args: dict[str, Any]) -> str:
        fn = {"list_files": self.list_files, "read_file": self.read_file, "search": self.search}
        if name not in fn:
            return f"error: unknown tool {name}"
        try:
            return fn[name](**{k: v for k, v in (args or {}).items() if v is not None})
        except Exception as e:  # noqa: BLE001
            return f"error: {e}"

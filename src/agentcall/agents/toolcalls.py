"""Parse tool calls that models write as text.

Seen in practice:
- Qwen3.5 XML style:
    <tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>
- JSON style:         <tool_call>{"name": ..., "arguments": {...}}</tool_call>
- Bare JSON content:  {"name": ..., "arguments": {...}}   (e.g. qwen2.5-coder via Ollama)
- Call style:         <tool_call> NAME(key="value", ...) </tool_call>  (copied from prompts)
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any

_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_FUNC = re.compile(r"<function=([\w\-.]+)>(.*?)(?:</function>|$)", re.S)
_CALL = re.compile(r"^\s*([A-Za-z_][\w\-.]*)\s*\((.*)\)\s*$", re.S)
_KWARG = re.compile(r"""(\w+)\s*=\s*("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')""", re.S)
_PARAM = re.compile(r"<parameter=([\w\-.]+)>\s*(.*?)\s*(?:</parameter>|$)", re.S)


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str | None = None


def _from_json(s: str) -> ToolCall | None:
    s = s.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None
    try:
        d = json.loads(s)
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict) or "name" not in d:
        return None
    args = d.get("arguments", d.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"input": args}
    return ToolCall(str(d["name"]), args if isinstance(args, dict) else {})


def _from_call(s: str) -> ToolCall | None:
    m = _CALL.match(s)
    if not m:
        return None
    args = {}
    for k, v in _KWARG.findall(m.group(2)):
        try:
            args[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            args[k] = v[1:-1]
    return ToolCall(m.group(1), args)


def parse_tool_calls(text: str) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for block in _BLOCK.findall(text or ""):
        funcs = _FUNC.findall(block)
        if funcs:
            for name, body in funcs:
                calls.append(ToolCall(name, {k: v for k, v in _PARAM.findall(body)}))
        else:
            c = _from_json(block) or _from_call(block)
            if c:
                calls.append(c)
    if not calls:
        c = _from_json(text or "")
        if c:
            calls.append(c)
    return calls


def strip_tool_calls(text: str) -> str:
    """The text the model said around its tool calls."""
    return _BLOCK.sub("", text or "").strip()

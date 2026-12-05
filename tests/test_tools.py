"""MCP manager (against the example notes server), spoken confirmation, native configs."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from agentcall.agents.base import AgentTask
from agentcall.tools import native_config
from agentcall.tools.confirm import SpokenConfirmation, parse_yes_no
from agentcall.tools.mcp_manager import MCPClientManager, MCPServerConfig, is_write_tool

ROOT = Path(__file__).resolve().parents[1]


def notes_server(tmp_path, **kw) -> MCPServerConfig:
    return MCPServerConfig(
        name=kw.pop("name", "notes"),
        command=sys.executable,
        args=[str(ROOT / "examples" / "mcp" / "notes_server.py")],
        env={"NOTES_FILE": str(tmp_path / "notes.json"), "PATH": os.environ["PATH"]},
        **kw,
    )


@pytest.fixture
async def mcp(tmp_path):
    m = MCPClientManager(
        [
            notes_server(tmp_path, access="write", used_by=["both"]),
            notes_server(tmp_path, name="readonly", access="read", used_by=["thinker"]),
        ]
    )
    await m.start()
    yield m
    await m.stop()


async def test_write_tools_need_spoken_yes(mcp, tmp_path):
    tools = {t.qualified: t.write for t in mcp.tools()}
    assert tools["notes__add_note"] is True
    assert tools["notes__search_notes"] is False  # server marks it read-only
    assert tools["readonly__add_note"] is False  # read server: not destructive -> read

    out = await mcp.call("notes__add_note", {"text": "buy milk"})
    assert out.startswith("error") and "confirmation" in out  # no confirm hook -> refused

    asked = []

    async def no(question):
        asked.append(question)
        return False

    mcp.confirm = no
    out = await mcp.call("notes__add_note", {"text": "buy milk"})
    assert "did not approve" in out and "add note" in asked[0] and "buy milk" in asked[0]
    assert not (tmp_path / "notes.json").exists()

    async def yes(_q):
        return True

    mcp.confirm = yes
    assert await mcp.call("notes__add_note", {"text": "buy milk"}) == "saved note #1"
    assert await mcp.call("notes__search_notes", {"query": "MILK"}) == "buy milk"


async def test_roles_and_server_filters(mcp):
    assert {t.server for t in mcp.tools(role="talker")} == {"notes"}
    assert mcp.schemas(servers=["readonly"])[0]["function"]["name"].startswith("readonly__")
    out = await mcp.call("readonly__search_notes", {"query": "x"}, role="talker")
    assert "not allowed" in out
    schemas, run = mcp.tool_source()(AgentTask(instruction="", context="", tools=["notes"]))
    assert {s["function"]["name"] for s in schemas} == {"notes__add_note", "notes__search_notes"}
    assert "not allowed" in await run("readonly__search_notes", {"query": "x"})


async def test_unavailable_server_is_skipped():
    m = MCPClientManager([MCPServerConfig(name="broken", command="/nonexistent/server")])
    await m.start()
    assert m.server_names == [] and m.tools() == []
    await m.stop()


def test_write_classification():
    class Ann:
        def __init__(self, ro=None, destructive=None):
            self.read_only_hint, self.destructive_hint = ro, destructive

    assert is_write_tool("write", None) is True
    assert is_write_tool("write", Ann(ro=True)) is False
    assert is_write_tool("read", None) is False
    assert is_write_tool("read", Ann(destructive=True)) is True


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Yes", True),
        ("yeah go ahead", True),
        ("Okay, do it.", True),
        ("no", False),
        ("No, don't.", False),
        ("wait", False),
        ("what was the price again?", None),
    ],
)
def test_parse_yes_no(text, expected):
    assert parse_yes_no(text) is expected


async def test_spoken_confirmation_flow():
    said = []

    async def say(t):
        said.append(t)

    c = SpokenConfirmation(say, timeout=2)
    assert c.answer("yes") is None  # nothing pending: not intercepted
    ask = asyncio.create_task(c.ask("send the email to Sam"))
    await asyncio.sleep(0.01)
    assert "send the email to Sam" in said[0] and c.pending
    assert c.answer("hmm what?").startswith("Sorry")  # unclear: ask again, still pending
    assert c.pending
    assert c.answer("yes please") == "Okay, going ahead."
    assert await ask is True and not c.pending


async def test_confirmation_times_out_as_no():
    async def say(_t):
        return None

    assert await SpokenConfirmation(say, timeout=0.05).ask("delete the file") is False


def test_native_configs_only_get_read_servers(tmp_path):
    servers = [
        MCPServerConfig(name="flow", command="flow-server", args=["--x"], access="read"),
        MCPServerConfig(name="mail", command="mail-server", access="write"),
        MCPServerConfig(name="web", url="http://localhost:9000/mcp", access="read"),
        MCPServerConfig(name="talky", command="t", access="read", used_by=["talker"]),
    ]
    cli = native_config.cli_servers(servers)
    assert [s.name for s in cli] == ["flow", "web"]

    path, allowed = native_config.claude_code_config(cli, tmp_path)
    data = json.loads(path.read_text())["mcpServers"]
    assert data["flow"] == {"command": "flow-server", "args": ["--x"]}
    assert data["web"] == {"type": "http", "url": "http://localhost:9000/mcp"}
    assert allowed == ["mcp__flow", "mcp__web"]

    args = native_config.codex_overrides(cli)
    assert 'mcp_servers.flow.command="flow-server"' in args
    assert 'mcp_servers.web.url="http://localhost:9000/mcp"' in args

    g = json.loads(native_config.gemini_settings(cli, tmp_path).read_text())["mcpServers"]
    assert g["web"] == {"httpUrl": "http://localhost:9000/mcp"} and "mail" not in g

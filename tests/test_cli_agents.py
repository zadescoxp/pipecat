"""CLI thinker adapters against fake CLIs that print the documented JSONL events."""

import asyncio
import json
import stat
import sys
import textwrap

from agentcall.agents.base import AgentTask
from agentcall.agents.bridge import pick_backend
from agentcall.agents.claude_code import ClaudeCodeAdapter
from agentcall.agents.cli_base import task_prompt
from agentcall.agents.codex import CodexAdapter
from agentcall.agents.gemini_cli import GeminiCLIAdapter


def fake_cli(tmp_path, name: str, body: str) -> str:
    p = tmp_path / name
    p.write_text(f"#!{sys.executable}\nimport json, sys, time\n" + textwrap.dedent(body))
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


async def collect(adapter, task: AgentTask, timeout: float = 10.0):
    task_id = await adapter.submit(task)

    async def run():
        return [(e.kind, e.text) async for e in adapter.events(task_id)]

    return await asyncio.wait_for(run(), timeout)


CLAUDE = """
def out(o):
    print(json.dumps(o), flush=True)
out({"type": "system", "subtype": "init"})
n = 0
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("type") == "control_request":
        out({"type": "result", "subtype": "error_during_execution", "is_error": True})
        continue
    n += 1
    text = msg["message"]["content"]
    if "slow" in text:
        time.sleep(30)
    out({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "name": "Read", "input": {"file_path": "a.py"}}]}})
    out({"type": "assistant", "message": {"content": [{"type": "text", "text": f"Answer {n}"}]}})
    out({"type": "result", "subtype": "success", "is_error": False, "result": f"Answer {n}"})
"""


async def test_claude_code_persistent_session(tmp_path):
    cli = fake_cli(tmp_path, "claude", CLAUDE)
    a = ClaudeCodeAdapter(command=cli, cwd=str(tmp_path))
    ev1 = await collect(a, AgentTask(instruction="one", context="", cwd=str(tmp_path)))
    ev2 = await collect(a, AgentTask(instruction="two", context="", cwd=str(tmp_path)))
    assert ("tool", "Read a.py") in ev1
    assert ev1[-1] == ("result", "Answer 1")
    assert ev2[-1] == ("result", "Answer 2")  # same process: the session kept its count
    await a.stop()


async def test_claude_code_reports_auth_errors(tmp_path):
    cli = fake_cli(
        tmp_path,
        "claude",
        """
for line in sys.stdin:
    print(json.dumps({"type": "result", "subtype": "success", "is_error": True,
                      "result": "Failed to authenticate"}), flush=True)
""",
    )
    a = ClaudeCodeAdapter(command=cli)
    ev = await collect(a, AgentTask(instruction="x", context=""))
    assert ev[-1] == ("error", "Failed to authenticate")
    await a.stop()


async def test_claude_code_cancel_keeps_working(tmp_path):
    cli = fake_cli(tmp_path, "claude", CLAUDE)
    a = ClaudeCodeAdapter(command=cli, interrupt_timeout=0.5)
    task_id = await a.submit(AgentTask(instruction="slow", context=""))
    await asyncio.sleep(0.5)
    await a.cancel(task_id)
    ev = await collect(a, AgentTask(instruction="next", context=""))
    assert ev[-1][0] == "result"  # a fresh session after the stuck one was killed
    await a.stop()


CODEX = """
args = sys.argv[1:]
resumed = "resume" in args
events = [
    {"type": "thread.started", "thread_id": "th_1"},
    {"type": "item.completed", "item": {"type": "command_execution", "command": "ls"}},
    {"type": "item.completed", "item": {"type": "agent_message",
                                        "text": "resumed" if resumed else "fresh"}},
    {"type": "turn.completed", "usage": {}},
]
for e in events:
    print(json.dumps(e), flush=True)
"""


async def test_codex_events_and_resume(tmp_path):
    cli = fake_cli(tmp_path, "codex", CODEX)
    a = CodexAdapter(command=cli)
    ev1 = await collect(a, AgentTask(instruction="one", context=""))
    ev2 = await collect(a, AgentTask(instruction="two", context=""))
    assert ("tool", "run ls") in ev1 and ev1[-1] == ("result", "fresh")
    assert ev2[-1] == ("result", "resumed")
    assert a.build_command("p")[-3:] == ["resume", "th_1", "p"]


GEMINI = """
for e in [
    {"type": "init", "session_id": "s1", "model": "m"},
    {"type": "tool_use", "tool_name": "read_file", "parameters": {"path": "a.py"}},
    {"type": "message", "role": "assistant", "content": "Hel", "delta": True},
    {"type": "message", "role": "assistant", "content": "lo.", "delta": True},
    {"type": "result", "status": "success", "stats": {}},
]:
    print(json.dumps(e), flush=True)
"""


async def test_gemini_cli_events(tmp_path):
    cli = fake_cli(tmp_path, "gemini", GEMINI)
    a = GeminiCLIAdapter(command=cli)
    ev = await collect(a, AgentTask(instruction="x", context=""))
    assert ev[1][0] == "tool" and ev[1][1].startswith("read_file")
    assert ev[-1] == ("result", "Hello.")


async def test_cli_exits_without_answer(tmp_path):
    cli = fake_cli(tmp_path, "gemini", "sys.stderr.write('boom\\n')\n")
    ev = await collect(GeminiCLIAdapter(command=cli), AgentTask(instruction="x", context=""))
    assert ev[-1][0] == "error" and "boom" in ev[-1][1]


def test_task_prompt_and_backend_choice():
    p = task_prompt(AgentTask(instruction="Fix it", context="user: hi", answer_format="analysis"))
    assert p.startswith("Task: Fix it") and "Evidence" in p and "read aloud" in p
    avail = {"local", "claude_code"}
    assert pick_backend("ask Claude Code to fix the tests", avail) == "claude_code"
    assert pick_backend("use codex for this", avail) is None  # not installed
    assert pick_backend("fix the tests", avail) is None
    assert json.dumps(p)  # serializable for stdin

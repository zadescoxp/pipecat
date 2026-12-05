import asyncio

import pytest

from agentcall.agents.base import AgentTask
from agentcall.agents.manager import CallHooks, TaskManager
from agentcall.agents.queue_adapter import QueueAdapter
from agentcall.agents.toolcalls import parse_tool_calls, strip_tool_calls
from agentcall.agents.workspace_tools import WorkspaceTools
from agentcall.talker.llm import speakable_end
from agentcall.talker.tools import is_cancel_request


def test_parse_qwen_xml():
    text = (
        "On it.\n<tool_call>\n<function=delegate_task>\n<parameter=instruction>\n"
        "Fix utils.py\n</parameter>\n</function>\n</tool_call>"
    )
    calls = parse_tool_calls(text)
    assert [(c.name, c.arguments) for c in calls] == [
        ("delegate_task", {"instruction": "Fix utils.py"})
    ]
    assert strip_tool_calls(text) == "On it."


def test_parse_json_styles():
    a = parse_tool_calls('<tool_call>{"name": "read_file", "arguments": {"path": "x"}}</tool_call>')
    b = parse_tool_calls('{"name": "read_file", "arguments": "{\\"path\\": \\"x\\"}"}')
    assert a[0].arguments == b[0].arguments == {"path": "x"}
    assert parse_tool_calls("Just a normal answer.") == []


def test_parse_call_style():
    calls = parse_tool_calls(
        'Sure. <tool_call> delegate_task(instruction="Read \\"a.py\\" now") </tool_call>'
    )
    assert [(c.name, c.arguments) for c in calls] == [
        ("delegate_task", {"instruction": 'Read "a.py" now'})
    ]
    assert parse_tool_calls("<tool_call> cancel_task() </tool_call>")[0].name == "cancel_task"


def test_speakable_end_holds_back_tool_calls():
    assert speakable_end("Sure thing.") == (11, False)
    assert speakable_end("On it. <tool") == (7, False)  # may become <tool_call>
    assert speakable_end("a < b") == (5, False)
    assert speakable_end("On it.<tool_call>\n<function") == (6, True)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("cancel that", True),
        ("Okay, stop that task please.", True),
        ("abort", True),
        ("stop the background job", True),
        ("what time is it?", False),
        ("stop talking about it", False),
    ],
)
def test_cancel_regex(text, expected):
    assert is_cancel_request(text) is expected


def test_workspace_tools(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\nneedle = 2\n")
    ws = WorkspaceTools(tmp_path)
    assert "src/a.py" in ws.call("list_files", {"pattern": "*.py"})
    assert "needle = 2" in ws.call("read_file", {"path": "src/a.py"})
    assert "src/a.py:2" in ws.call("search", {"query": "needle"})
    assert ws.call("read_file", {"path": "../../etc/passwd"}).startswith("error")
    assert "src/a.py" in ws.call("read_file", {"path": "A.py"})  # misheard name -> hint
    assert ws.call("list_files", {"path": "nope"}).startswith("error: no directory")


class FakeAdapter(QueueAdapter):
    name = "fake"

    def __init__(self, delay: float = 0.0):
        super().__init__()
        self.delay = delay

    async def _run(self, task_id: str, task: AgentTask) -> None:
        self._emit(task_id, "progress", "thinking")
        await asyncio.sleep(self.delay)
        self._emit(task_id, "result", f"done: {task.instruction}")


def _hooks(log: list):
    async def say(t):
        log.append(("say", t))

    async def inject(t):
        log.append(("inject", t))

    async def ui(row):
        log.append(("ui", row["kind"]))

    return CallHooks(say=say, inject_result=inject, to_ui=ui, can_speak=lambda: True)


async def test_manager_delivers_result():
    log: list = []
    m = TaskManager({"fake": FakeAdapter()}, "fake")
    m.hooks = _hooks(log)
    await m.delegate(AgentTask(instruction="fix it", context=""))
    for _ in range(50):
        if any(k == "inject" for k, _ in log):
            break
        await asyncio.sleep(0.01)
    injected = [t for k, t in log if k == "inject"]
    assert injected and injected[0].startswith("[task result] done: fix it")
    assert not m.running()


async def test_manager_cancel():
    log: list = []
    m = TaskManager({"fake": FakeAdapter(delay=5)}, "fake")
    m.hooks = _hooks(log)
    await m.delegate(AgentTask(instruction="slow", context=""))
    await asyncio.sleep(0.05)
    info = await m.cancel_latest()
    assert info is not None and info.instruction == "slow"
    await asyncio.sleep(0.05)
    assert not m.running()
    assert not any(k == "inject" for k, _ in log)  # a cancelled task says nothing more
    await m.stop()


class BrokenAdapter(QueueAdapter):
    name = "claude_code"

    async def _run(self, task_id: str, task: AgentTask) -> None:
        self._emit(task_id, "error", "Invalid API key · Please run /login")


async def test_manager_falls_back_when_backend_is_broken():
    log: list = []
    local = FakeAdapter()
    local.name = "local"
    m = TaskManager({"local": local, "claude_code": BrokenAdapter()}, "claude_code")
    m.hooks = _hooks(log)
    await m.delegate(AgentTask(instruction="fix it", context=""))
    for _ in range(100):
        if any(k == "inject" for k, _ in log):
            break
        await asyncio.sleep(0.01)
    said = [t for k, t in log if k == "say"]
    assert said and "Claude Code isn't available" in said[0]
    injected = [t for k, t in log if k == "inject"]
    assert injected and injected[0].startswith("[task result] done: fix it")
    assert "claude_code" in m.unavailable and m.default == "local"
    await m.stop()


def test_spoken_summary_takes_the_opening_sentence():
    from agentcall.agents.manager import spoken_summary

    text = "**It's the single MLX worker thread.** Every model call runs there.\n\n## Details\n- x"
    assert spoken_summary(text) == "It's the single MLX worker thread. Every model call runs there."
    assert spoken_summary("## Result:\n\n```python\ndef dfs(): ...\n```") is None


def test_garbled_instruction_falls_back_to_the_users_words():
    from agentcall.agents.bridge import grounded_instruction

    said = "Okay, so uh write a code for dfs in python."
    wrong = "Write a Python function that calculates the dot product of two vectors"
    assert grounded_instruction(wrong, said) == said
    right = "Read config.py and explain the talker settings"
    assert grounded_instruction(right, "what does config.py set for the talker") == right
    assert grounded_instruction(right, "") == right


def test_promised_work_is_detected():
    from agentcall.talker.extras import promises_work

    assert promises_work("I can write that code for you.")
    assert promises_work("Sure, let me look into it.")
    assert not promises_work("I'll check if there's a Pinterest window open.")
    assert promises_work("I’ll look into it.")
    assert not promises_work("Yes, I can hear you.")
    assert not promises_work("I can see Chrome with a BTCUSD chart.")

"""Profiles, answer formats and the call controller (intercepts, profile-aware delegation)."""

import asyncio

import pytest

from agentcall.agents.base import AgentTask
from agentcall.agents.bridge import CallController
from agentcall.agents.manager import CallHooks, TaskManager
from agentcall.agents.queue_adapter import QueueAdapter
from agentcall.config import load_config
from agentcall.profiles.formats import format_instruction, missing_sections
from agentcall.profiles.loader import Profile, ProfileManager


def test_default_config_profiles():
    pm = ProfileManager.from_config(load_config())
    assert pm.active.name == "general" and pm.active.camera and pm.active.screen
    trading = pm.profiles["trading"]
    assert trading.answer_format == "analysis" and not trading.camera
    assert "order" in trading.thinker_rules.lower()
    assert "never" in trading.prompt.lower()


@pytest.mark.parametrize(
    "text,name",
    [
        ("Switch to trading mode.", "trading"),
        ("okay, go back to the coding profile", "coding"),
        ("can you change to code mode", "coding"),
        ("switch to general mode", "general"),
        ("switch to banana mode", None),
        ("what mode is the chart in?", None),
    ],
)
def test_voice_switch(text, name):
    pm = ProfileManager.from_config(load_config())
    p = pm.match_switch(text)
    assert (p.name if p else None) == name


def test_screen_suggestions_once_and_strict():
    pm = ProfileManager.from_config(load_config())
    assert pm.suggest("Google Chrome", "BTCUSD 1h — TradingView").name == "trading"
    assert pm.suggest("Google Chrome", "BTCUSD 1h — TradingView") is None  # only once
    assert pm.suggest("Claude", "Claude Code docs") is None  # "Code" must be the app
    assert pm.suggest("Code", "pipeline.py — agentcall").name == "coding"


def test_bad_profile_config():
    with pytest.raises(ValueError):
        Profile.from_dict("x", {"vision": "radar"})
    with pytest.raises(ValueError):
        ProfileManager({"a": Profile("a")}, "missing")


def test_formats():
    assert "Evidence" in format_instruction("analysis")
    assert format_instruction("nonsense") == format_instruction("freeform")
    ans = "Context: chart. Evidence: delta. Interpretation: up. Open questions: none."
    assert missing_sections("analysis", ans) == ["What would change this view"]
    assert missing_sections("freeform", "anything") == []


class RecordingAdapter(QueueAdapter):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.tasks: list[AgentTask] = []

    async def _run(self, task_id, task):
        self.tasks.append(task)
        await asyncio.sleep(10 if "slow" in task.instruction else 0)
        self._emit(task_id, "result", "ok")


def make_controller():
    log: list = []

    async def say(t):
        log.append(("say", t))

    async def inject(t):
        log.append(("inject", t))

    async def ui(row):
        log.append(("ui", row))

    adapters = {"local": RecordingAdapter("local"), "claude_code": RecordingAdapter("claude_code")}
    pm = ProfileManager.from_config(load_config())
    switched: list[str] = []

    async def on_profile(p):
        switched.append(p.name)

    c = CallController(
        manager=TaskManager(adapters, "local"),
        profiles=pm,
        cwd="/tmp",
        grounding=lambda: "[screen] TradingView — BTCUSD 1h",
        on_profile=on_profile,
    )
    c.attach(CallHooks(say=say, inject_result=inject, to_ui=ui, can_speak=lambda: True))
    return c, adapters, log, switched


async def test_profile_switch_and_profile_aware_delegation():
    c, adapters, log, switched = make_controller()
    assert await c.intercept("switch to trading mode") == "Switched to trading mode."
    assert switched == ["trading"]
    assert await c.intercept("switch to trading mode") == "We're already in trading mode."
    assert await c.intercept("what's this zone?") is None  # normal turn

    await c.delegate("Analyze 64-65k", "user: what's this zone?", "what's this zone?")
    await asyncio.sleep(0.05)
    task = adapters["local"].tasks[0]
    assert task.profile == "trading" and task.answer_format == "analysis"
    assert task.tools == ["order-flow", "market-data"]
    assert "TradingView" in task.context and "no order execution" in task.context

    await c.delegate("Fix the tests", "", "ask Claude Code to fix the tests")
    await asyncio.sleep(0.05)
    assert adapters["claude_code"].tasks[0].instruction == "Fix the tests"  # named by voice
    await c.stop()


async def test_cancel_and_confirmation_intercepts():
    c, adapters, log, _ = make_controller()
    assert await c.intercept("cancel that") is None  # nothing running: let the model answer
    await c.delegate("slow job", "", "")
    await asyncio.sleep(0.05)
    assert await c.intercept("cancel that") == "Okay, I stopped that task."

    ask = asyncio.create_task(c.confirmation.ask("add note on notes"))
    await asyncio.sleep(0.01)
    assert await c.intercept("switch to trading mode") == (
        "Sorry, I need a clear yes or no. Should I go ahead?"
    )  # a pending question comes first
    assert await c.intercept("no") == "Okay, I won't do that."
    assert await ask is False
    await c.stop()


async def test_ui_thinker_choice_beats_profile_default():
    c, adapters, _, _ = make_controller()
    await c.intercept("switch to trading mode")  # trading's default thinker is local
    assert c.set_default_thinker("claude_code")
    await c.delegate("Look into the chart", "", "look into the chart")
    await asyncio.sleep(0.05)
    assert [t.instruction for t in adapters["claude_code"].tasks] == ["Look into the chart"]
    assert adapters["local"].tasks == []
    await c.stop()

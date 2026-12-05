"""Memory guard, power policy, UI routes and latency reports."""

from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from agentcall.metrics import guard as guard_mod
from agentcall.metrics.guard import MemoryGuard, OllamaControl
from agentcall.metrics.monitor import LATEST_STATUS
from agentcall.metrics.power import PowerState, read_power, vision_rates
from agentcall.ui.server import install, redact


def fake_vm(monkeypatch, available_gb: float):
    vm = SimpleNamespace(available=available_gb * 1e9, total=17.2e9)
    monkeypatch.setattr(guard_mod.psutil, "virtual_memory", lambda: vm)


class FakeOllama(OllamaControl):
    def __init__(self, loaded_models):
        super().__init__("http://localhost:11434/v1")
        self.models = list(loaded_models)
        self.unloaded: list[str] = []

    async def loaded(self):
        return [{"name": m} for m in self.models]

    async def unload(self, model):
        self.unloaded.append(model)
        self.models.remove(model)


def test_ollama_root_url():
    assert OllamaControl("http://localhost:11434/v1/").root == "http://localhost:11434"


async def test_critical_memory_unloads_idle_thinker_only(monkeypatch):
    ollama = FakeOllama(["qwen2.5-coder:7b"])
    g = MemoryGuard(critical_free_gb=0.8, ollama=ollama, ollama_model="qwen2.5-coder:7b")
    fake_vm(monkeypatch, 0.5)
    assert (await g.check(task_running=True)).level == "critical"
    assert ollama.unloaded == []  # never pull the model out from under a running task
    await g.check(task_running=False)
    assert ollama.unloaded == ["qwen2.5-coder:7b"]
    fake_vm(monkeypatch, 3.0)
    assert (await g.check(task_running=False)).level == "ok"


async def test_local_thinker_gate(monkeypatch):
    ollama = FakeOllama([])
    g = MemoryGuard(thinker_min_free_gb=4.0, ollama=ollama, ollama_model="m")
    fake_vm(monkeypatch, 2.0)
    ok, why = await g.can_start_local_thinker()
    assert not ok and "2.0 GB" in why
    ollama.models.append("m")  # already resident: no new memory needed
    assert (await g.can_start_local_thinker())[0]
    fake_vm(monkeypatch, 6.0)
    ollama.models.clear()
    assert (await g.can_start_local_thinker())[0]


def test_vision_rates_follow_power_state():
    cfg = {"camera_fps": 1.0, "screen_interval_secs": 1.0}
    plugged = vision_rates(PowerState(False, 80, "nominal"), cfg)
    battery = vision_rates(PowerState(True, 40, "nominal"), cfg)
    hot = vision_rates(PowerState(False, 80, "serious"), cfg)
    assert (plugged.camera_interval, plugged.screen_interval) == (1.0, 1.0)
    assert (battery.camera_interval, battery.screen_interval) == (2.0, 2.0)
    assert hot.camera_interval == 4.0 and "thermal" in hot.reason


def test_read_power_on_this_machine():
    p = read_power()
    assert p.thermal in ("nominal", "fair", "serious", "critical", "unknown")
    assert isinstance(p.on_battery, bool)


def test_redact_hides_secrets_but_keeps_env_var_names():
    cfg = {
        "thinkers": {"openrouter": {"api_key_env": "OPENROUTER_API_KEY", "api_key": "sk-1"}},
        "mcp_servers": [{"name": "x", "env": {"TOKEN": "abc"}}],
        "app": {"port": 7860},
    }
    r = redact(cfg)
    assert r["thinkers"]["openrouter"] == {"api_key_env": "OPENROUTER_API_KEY", "api_key": "***"}
    assert r["mcp_servers"][0]["env"] == {"TOKEN": "***"}
    assert r["app"]["port"] == 7860


def test_ui_routes():
    app = FastAPI()
    install(app, {"profiles": {"general": {}}, "thinkers": {"local": {"api_key": "x"}}})
    c = TestClient(app)
    assert c.get("/", follow_redirects=False).headers["location"] == "/ui/"
    assert "Pipecat · Call" in c.get("/ui/").text
    assert c.get("/ui/app.js").status_code == 200
    assert c.get("/api/config").json()["thinkers"]["local"]["api_key"] == "***"
    assert c.get("/api/status").json() == {"type": "status", "call": "idle"}
    LATEST_STATUS.update({"type": "status", "profile": "trading"})
    try:
        assert c.get("/api/status").json()["profile"] == "trading"
    finally:
        LATEST_STATUS.clear()


def test_vision_words_and_spoken_part():
    from agentcall.talker.extras import SAYS_MARK, spoken_part, wants_vision

    assert wants_vision("Can you see me right now?")
    assert wants_vision("What am I holding?")
    assert not wants_vision("Fix the bug in utils.py")
    assert spoken_part(f"[screen] app: Claude Code\n{SAYS_MARK}fix it") == "fix it"
    assert spoken_part("just words") == "just words"


def test_take_latest_resends_unchanged_frame():
    from PIL import Image

    from agentcall.vision.frame_buffer import FrameBuffer

    fb = FrameBuffer(max_edge=64, change_threshold=6, color_threshold=12, max_age=5)
    fb.add("camera", Image.new("RGB", (64, 48), "red"))
    assert fb.take_if_changed("camera") is not None
    assert fb.take_if_changed("camera") is None  # unchanged: not sent twice
    assert fb.take_latest("camera") is not None  # unless the user asks about it

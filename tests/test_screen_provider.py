from agentcall.vision.screen import ScreenSnapshot
from agentcall.vision.screen_provider import ScreenProvider, compact_text, format_snapshot

CODE = [
    "def login(user, password):",
    "    token = auth.check(user, password)",
    "    return token is not None",
    "File",
    "Edit",
    "Run tests",
]


def test_compact_prefers_content_over_labels():
    out = compact_text(CODE, max_chars=96)
    assert "def login(user, password):" in out
    assert "File" not in out


def test_format_has_header_grounding_and_diff():
    a = ScreenSnapshot(app="Code", title="auth.py", text="\n".join(CODE), selected="login")
    full = format_snapshot(a, 1200, None)
    assert full.startswith("[screen] Code — auth.py")
    assert "Selected: login" in full and "Visible text:" in full
    b = ScreenSnapshot(app="Code", title="auth.py", text="\n".join(CODE + ["    log(user)"]))
    upd = format_snapshot(b, 1200, a)
    assert upd.startswith("[screen update]") and "log(user)" in upd and "def login" not in upd


class _Reader:
    def snapshot(self):  # not used: we set _latest directly
        raise AssertionError


def test_provider_only_sends_changes_and_undo():
    p = ScreenProvider(_Reader())
    p._latest = ScreenSnapshot(app="Code", title="a.py", text="x = 1")
    assert p.take() is not None
    assert p.take() is None  # unchanged
    p.undo()  # turn cancelled
    assert p.take() is not None
    p.enabled = False
    p._latest = ScreenSnapshot(app="Code", title="b.py", text="y = 2")
    assert p.take() is None

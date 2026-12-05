"""Screen understanding: what the user is looking at, as compact text.

Order of preference (CLAUDE.md "Vision handling"):
1. macOS Accessibility (AX) text of the focused window: exact, cheap, no pixels.
2. Apple Vision OCR of the focused window when AX gives (almost) nothing.

The snapshot also carries grounding hints: the selected text and the element under the
mouse pointer, so "this function" / "this zone" can be resolved.

Everything here is blocking pyobjc code; call it from a worker thread.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field

from loguru import logger

try:  # macOS only
    import ApplicationServices as AS
    import Quartz
    from AppKit import NSWorkspace

    _HAVE_PYOBJC = True
except ImportError:  # pragma: no cover - non-macOS
    _HAVE_PYOBJC = False

TEXT_ROLES_SKIP = {"AXScrollBar", "AXValueIndicator", "AXImage", "AXSplitter"}
# Electron/Chromium apps only expose their AX tree when asked.
_ENHANCED_ATTRS = ("AXManualAccessibility", "AXEnhancedUserInterface")


@dataclass
class ScreenSnapshot:
    app: str = ""
    title: str = ""
    selected: str = ""
    under_cursor: str = ""
    text: str = ""
    source: str = "ax"  # ax | ocr | none
    ts: float = field(default_factory=time.time)

    def key(self) -> tuple[str, str]:
        return (self.app, self.title)


def permissions_status() -> dict[str, bool]:
    if not _HAVE_PYOBJC:
        return {"accessibility": False, "screen_recording": False}
    return {
        "accessibility": bool(AS.AXIsProcessTrusted()),
        "screen_recording": bool(Quartz.CGPreflightScreenCaptureAccess()),
    }


def request_permissions() -> dict[str, bool]:
    """Trigger the macOS prompts (first run) and log clear instructions."""
    st = permissions_status()
    if not _HAVE_PYOBJC:
        logger.warning("[screen] pyobjc not available: screen understanding disabled")
        return st
    if not st["accessibility"]:
        AS.AXIsProcessTrustedWithOptions({AS.kAXTrustedCheckOptionPrompt: True})
        logger.warning(
            "[screen] Accessibility permission missing: System Settings > Privacy & Security >"
            " Accessibility, enable the app that runs agentcall (Terminal / your IDE), then"
            " restart. Without it the agent can't read your screen's text."
        )
    if not st["screen_recording"]:
        Quartz.CGRequestScreenCaptureAccess()
        logger.warning(
            "[screen] Screen Recording permission missing: System Settings > Privacy & Security"
            " > Screen Recording, enable the app that runs agentcall, then restart. Without it"
            " the OCR fallback (apps that expose no accessible text) is off."
        )
    return permissions_status()


def _attr(el, name):
    err, val = AS.AXUIElementCopyAttributeValue(el, name, None)
    return val if err == 0 else None


def _str(v) -> str:
    if v is None:
        return ""
    s = str(v)
    return s if isinstance(v, str) or not s.startswith("<") else ""


def _visible_text(el) -> str:
    """For big text areas (editors), only the visible part."""
    rng = _attr(el, "AXVisibleCharacterRange")
    if rng is not None:
        err, s = AS.AXUIElementCopyParameterizedAttributeValue(el, "AXStringForRange", rng, None)
        if err == 0 and s:
            return str(s)
    return _str(_attr(el, "AXValue"))


def _collect(el, out: list[str], budget: dict, depth: int = 0) -> None:
    if depth > 40 or budget["nodes"] <= 0 or time.perf_counter() > budget["deadline"]:
        return
    budget["nodes"] -= 1
    role = _str(_attr(el, "AXRole"))
    if role in TEXT_ROLES_SKIP:
        return
    if role in ("AXTextArea", "AXTextField", "AXStaticText", "AXWebArea", "AXHeading", "AXCell"):
        txt = _visible_text(el) if role == "AXTextArea" else _str(_attr(el, "AXValue"))
        if txt.strip():
            out.append(txt.strip())
            if role == "AXTextArea":
                return  # don't descend into an editor's children; we have its text
    else:
        for name in ("AXTitle", "AXDescription"):
            t = _str(_attr(el, name)).strip()
            if t and len(t) > 1:
                out.append(t)
                break
    for child in _attr(el, "AXChildren") or []:
        _collect(child, out, budget, depth + 1)


def _dedupe(lines: list[str]) -> list[str]:
    seen, out = set(), []
    for line in lines:
        for part in line.splitlines():
            p = part.strip()
            if p and p not in seen:
                seen.add(p)
                out.append(p)
    return out


def _element_text(el) -> str:
    if el is None:
        return ""
    for name in ("AXSelectedText", "AXValue", "AXTitle", "AXDescription"):
        t = _str(_attr(el, name)).strip()
        if t:
            return t[:300]
    return ""


def _under_cursor() -> str:
    try:
        loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        sysw = AS.AXUIElementCreateSystemWide()
        err, el = AS.AXUIElementCopyElementAtPosition(sysw, loc.x, loc.y, None)
        if err != 0 or el is None:
            return ""
        t = _element_text(el)
        if not t:  # often a container: take the parent's label
            t = _element_text(_attr(el, "AXParent"))
        return t
    except Exception:  # noqa: BLE001
        return ""


def _window_id(pid: int, title: str) -> int | None:
    info = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID,
    )
    best = None
    for w in info or []:
        if w.get("kCGWindowOwnerPID") != pid or w.get("kCGWindowLayer", 0) != 0:
            continue
        if title and w.get("kCGWindowName") == title:
            return int(w["kCGWindowNumber"])
        best = best or int(w["kCGWindowNumber"])
    return best


def ocr_window(pid: int, title: str) -> str:
    """Apple Vision OCR of one window (needs Screen Recording permission)."""
    import Vision
    from Foundation import NSURL

    wid = _window_id(pid, title)
    if wid is None:
        return ""
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        r = subprocess.run(
            ["screencapture", "-x", "-o", "-l", str(wid), path], capture_output=True, timeout=5
        )
        if r.returncode != 0 or os.path.getsize(path) == 0:
            return ""
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        req.setUsesLanguageCorrection_(False)
        handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(
            NSURL.fileURLWithPath_(path), None
        )
        ok, _err = handler.performRequests_error_([req], None)
        if not ok:
            return ""
        lines = []
        for obs in req.results() or []:
            cand = obs.topCandidates_(1)
            if cand:
                lines.append(str(cand[0].string()))
        return "\n".join(lines)
    finally:
        os.unlink(path)


class ScreenReader:
    """Reads the focused window. Skips our own call page so the agent sees the user's work."""

    def __init__(
        self,
        *,
        ignore_titles: tuple[str, ...] = ("Pipecat · Call", "agentcall"),
        max_nodes: int = 3000,
        time_budget: float = 0.4,
        ocr_min_chars: int = 40,
        ocr: bool = True,
    ):
        self.ignore_titles = ignore_titles
        self.max_nodes = max_nodes
        self.time_budget = time_budget
        self.ocr_min_chars = ocr_min_chars
        self.ocr = ocr
        self._enhanced: set[int] = set()
        self._own_pid = os.getpid()
        self._last_pid: int | None = None

    def _target_app(self):
        ws = NSWorkspace.sharedWorkspace()
        front = ws.frontmostApplication()
        if front is None:
            return None, ""
        pid = int(front.processIdentifier())
        app_el = AS.AXUIElementCreateApplication(pid)
        win = _attr(app_el, "AXFocusedWindow")
        title = _str(_attr(win, "AXTitle")) if win is not None else ""
        if pid == self._own_pid or any(t.lower() in title.lower() for t in self.ignore_titles):
            # The user is looking at the call page; keep reading the last real app.
            if self._last_pid is None:
                return None, ""
            pid = self._last_pid
        else:
            self._last_pid = pid
        return pid, front.localizedName() if pid == int(front.processIdentifier()) else ""

    def snapshot(self) -> ScreenSnapshot:
        if not _HAVE_PYOBJC:
            return ScreenSnapshot(source="none")
        pid, app_name = self._target_app()
        if pid is None:
            return ScreenSnapshot(source="none")
        app_el = AS.AXUIElementCreateApplication(pid)
        if pid not in self._enhanced:
            for a in _ENHANCED_ATTRS:
                AS.AXUIElementSetAttributeValue(app_el, a, True)
            self._enhanced.add(pid)
        if not app_name:
            from AppKit import NSRunningApplication

            ra = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
            app_name = str(ra.localizedName()) if ra else ""
        win = _attr(app_el, "AXFocusedWindow") or _attr(app_el, "AXMainWindow")
        title = _str(_attr(win, "AXTitle")) if win is not None else ""
        focused = _attr(app_el, "AXFocusedUIElement")
        selected = _str(_attr(focused, "AXSelectedText")).strip() if focused is not None else ""

        lines: list[str] = []
        if win is not None:
            budget = {"nodes": self.max_nodes, "deadline": time.perf_counter() + self.time_budget}
            _collect(win, lines, budget)
        text = "\n".join(_dedupe(lines))
        source = "ax"
        if len(text) < self.ocr_min_chars and self.ocr and permissions_status()["screen_recording"]:
            try:
                text, source = ocr_window(pid, title), "ocr"
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[screen] OCR failed: {e}")
        return ScreenSnapshot(
            app=app_name,
            title=title,
            selected=selected[:600],
            under_cursor=_under_cursor(),
            text=text,
            source=source,
        )

"""Turns screen snapshots into compact talker context, only when the screen changed.

A background task snapshots the focused window ~1/s (pre-capture: we never read the
screen after the user stops talking). At the end of a user turn the talker gets:
- nothing, if the screen is unchanged since the last snapshot it was sent;
- a short "[screen update]" with only the new lines, if the same window changed a little;
- a full compact "[screen]" snapshot otherwise.
Everything is capped at max_chars, with grounding hints (selection, element under the
mouse) first and real content preferred over short UI labels.
"""

from __future__ import annotations

import asyncio
import contextlib

from loguru import logger

from agentcall.talker.extras import TurnExtras
from agentcall.vision.screen import ScreenReader, ScreenSnapshot


def _content_score(line: str) -> int:
    """Real content (sentences, code) beats UI chrome (one-word labels)."""
    words = len(line.split())
    code = any(c in line for c in "(){}[]=;:<>/.")
    return 2 if (words >= 4 or (code and len(line) > 8)) else (1 if words >= 2 else 0)


def compact_text(lines: list[str], max_chars: int) -> str:
    """Keep the best lines (in original order) within max_chars."""
    if sum(len(x) + 1 for x in lines) <= max_chars:
        return "\n".join(lines)
    keep: set[int] = set()
    used = 0
    for score in (2, 1, 0):
        for i, line in enumerate(lines):
            if i in keep or _content_score(line) != score:
                continue
            cost = min(len(line), 300) + 1
            if used + cost > max_chars:
                continue
            keep.add(i)
            used += cost
    return "\n".join(lines[i][:300] for i in sorted(keep))


def format_snapshot(snap: ScreenSnapshot, max_chars: int, prev: ScreenSnapshot | None) -> str:
    head = f"[screen] {snap.app}" + (f" — {snap.title}" if snap.title else "")
    if snap.source == "ocr":
        head += " (OCR, may be inexact)"
    parts = [head]
    if snap.selected:
        parts.append(f"Selected: {snap.selected[:400]}")
    if snap.under_cursor:
        parts.append(f"Under mouse: {snap.under_cursor[:200]}")
    budget = max(0, max_chars - sum(len(p) + 1 for p in parts))
    lines = [x for x in snap.text.splitlines() if x.strip()]
    if prev is not None and prev.key() == snap.key():
        old = set(prev.text.splitlines())
        new_lines = [x for x in lines if x not in old]
        if len(new_lines) <= max(3, len(lines) // 3):  # small change: send only the diff
            parts[0] = parts[0].replace("[screen]", "[screen update]", 1)
            if new_lines:
                parts.append("New on screen:\n" + compact_text(new_lines, budget))
            return "\n".join(parts)
    if lines:
        parts.append("Visible text:\n" + compact_text(lines, budget))
    return "\n".join(parts)


class ScreenProvider:
    name = "screen"

    def __init__(
        self,
        reader: ScreenReader,
        *,
        interval: float = 1.0,
        max_chars: int = 1200,
        enabled: bool = True,
    ):
        self._reader = reader
        self.interval = interval  # seconds; raised on battery / under thermal pressure
        self._max_chars = max_chars
        self.enabled = enabled
        self._latest: ScreenSnapshot | None = None
        self._sent: ScreenSnapshot | None = None
        self._prev_sent: ScreenSnapshot | None = None
        self._task: asyncio.Task | None = None

    # --- background capture -------------------------------------------------
    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _loop(self) -> None:
        while True:
            if self.enabled:
                try:
                    snap = await asyncio.to_thread(self._reader.snapshot)
                    if snap.source != "none":
                        self._latest = snap
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"[screen] snapshot failed: {e}")
            await asyncio.sleep(self.interval)

    @property
    def latest(self) -> ScreenSnapshot | None:
        return self._latest if self.enabled else None

    def grounding(self, max_chars: int = 3000) -> str:
        """The latest full snapshot, for the thinker's task context."""
        snap = self.latest
        return format_snapshot(snap, max_chars, None) if snap is not None else ""

    # --- TurnExtrasProvider --------------------------------------------------
    def take(self) -> TurnExtras | None:
        snap = self._latest
        if not self.enabled or snap is None:
            return None
        s = self._sent
        if (
            s is not None
            and s.key() == snap.key()
            and s.text == snap.text
            and s.selected == snap.selected
            and s.under_cursor == snap.under_cursor
        ):
            return None
        text = format_snapshot(snap, self._max_chars, s)
        self._prev_sent, self._sent = s, snap
        return TurnExtras(text=text)

    def undo(self) -> None:
        self._sent = self._prev_sent

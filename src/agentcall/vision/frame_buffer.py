"""Rolling latest-frame buffer with change detection.

The transport samples each video source at ~1 fps. Every frame is downscaled once and
hashed (dHash). Only the latest frame per source is kept. At the end of a user turn the
talker asks for the latest frame *if it changed* since the last one it was sent, so a
static scene costs one image turn, not one per turn (latency rules 4 and 5).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from PIL import Image
from pipecat.frames.frames import Frame, InputImageRawFrame, UserImageRawFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


def dhash(img: Image.Image, size: int = 8) -> int:
    """64-bit difference hash: robust to small noise, changes when the scene changes."""
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR))
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def thumb(img: Image.Image, size: int = 16) -> np.ndarray:
    """Tiny colour thumbnail; catches colour changes a gradient hash can't see."""
    return np.asarray(img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), np.int16)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def downscale(img: Image.Image, max_edge: int) -> Image.Image:
    w, h = img.size
    scale = max_edge / max(w, h)
    if scale >= 1:
        return img
    return img.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS
    )


@dataclass
class StoredFrame:
    image: Image.Image
    hash: int
    thumb: np.ndarray
    ts: float


class FrameBuffer:
    """Latest frame per source + what was last sent to the talker."""

    def __init__(
        self,
        *,
        max_edge: int = 448,
        change_threshold: int = 6,
        color_threshold: float = 12.0,
        max_age: float = 3.0,
    ):
        self.max_edge = max_edge
        self.change_threshold = change_threshold
        self.color_threshold = color_threshold
        self.max_age = max_age
        self._latest: dict[str, StoredFrame] = {}
        self._sent: dict[str, StoredFrame] = {}
        self._prev_sent: dict[str, StoredFrame | None] = {}

    def _changed(self, a: StoredFrame, b: StoredFrame) -> bool:
        if hamming(a.hash, b.hash) >= self.change_threshold:
            return True
        return float(np.abs(a.thumb - b.thumb).mean()) >= self.color_threshold

    def add(self, source: str, img: Image.Image, now: float | None = None) -> bool:
        """Store a frame. Returns True if it differs from the stored one."""
        now = time.time() if now is None else now
        small = downscale(img.convert("RGB"), self.max_edge)
        new = StoredFrame(small, dhash(small), thumb(small), now)
        cur = self._latest.get(source)
        if cur is not None and not self._changed(cur, new):
            cur.ts = now  # unchanged: keep the old frame, just mark the source as live
            return False
        self._latest[source] = new
        return True

    def active(self, source: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        f = self._latest.get(source)
        return f is not None and now - f.ts <= self.max_age

    def take_if_changed(self, source: str, now: float | None = None) -> Image.Image | None:
        """Latest frame if the source is live and the frame changed since the last take."""
        if not self.active(source, now):
            return None
        f = self._latest[source]
        last = self._sent.get(source)
        if last is not None and not self._changed(last, f):
            return None
        self._prev_sent[source] = last
        self._sent[source] = f
        return f.image

    def take_latest(self, source: str, now: float | None = None) -> Image.Image | None:
        """Latest frame if the source is live, even if it was sent before."""
        if not self.active(source, now):
            return None
        f = self._latest[source]
        self._prev_sent[source] = self._sent.get(source)
        self._sent[source] = f
        return f.image

    def unsend(self, source: str) -> None:
        """Undo the last take (the turn that used it was cancelled)."""
        if source in self._prev_sent:
            prev = self._prev_sent.pop(source)
            if prev is None:
                self._sent.pop(source, None)
            else:
                self._sent[source] = prev


class FrameBufferProcessor(FrameProcessor):
    """Consumes incoming video frames into a FrameBuffer; passes everything else on."""

    def __init__(
        self,
        buffer: FrameBuffer,
        sources: tuple[str, ...] = ("camera",),
        min_interval: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._buffer = buffer
        self._sources = sources
        self.min_interval = min_interval  # raised on battery / under thermal pressure
        self._last_kept: dict[str, float] = {}

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, (UserImageRawFrame, InputImageRawFrame)):
            source = frame.transport_source or "camera"
            now = time.monotonic()
            if (
                source in self._sources
                and frame.format in ("RGB", None)
                and now - self._last_kept.get(source, 0.0) >= self.min_interval
            ):
                self._last_kept[source] = now
                img = Image.frombytes("RGB", frame.size, frame.image)
                self._buffer.add(source, img)
            return  # never forward raw video down the voice pipeline
        await self.push_frame(frame, direction)

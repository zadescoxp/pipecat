"""Per-turn extras the talker attaches to the user's message: images and text context.

Providers (camera, screen, ...) are asked once per user turn. They return something
only when it changed since they were last used, so unchanged scenes cost nothing and
the KV cache keeps hitting. If the turn is cancelled (barge-in) the talker calls undo()
so the same extras are offered again next turn.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

IMAGE_MARK = "[camera frame] "


@dataclass
class TurnExtras:
    image: Any = None  # PIL image sent to the VLM for this turn
    text: str | None = None  # context text prepended to the user's message (kept in history)


class TurnExtrasProvider(Protocol):
    name: str

    def take(self) -> TurnExtras | None: ...

    def undo(self) -> None: ...


class CameraProvider:
    """Latest camera frame from the FrameBuffer, only when the scene changed."""

    name = "camera"

    def __init__(self, buffer: Any, source: str = "camera"):
        self._buffer = buffer
        self._source = source

    def take(self) -> TurnExtras | None:
        img = self._buffer.take_if_changed(self._source)
        return TurnExtras(image=img) if img is not None else None

    def undo(self) -> None:
        self._buffer.unsend(self._source)

    def active(self) -> bool:
        return self._buffer.active(self._source)

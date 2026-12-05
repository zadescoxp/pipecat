"""Spoken confirmation for write actions.

A write tool (send, place order, delete, deploy, ...) only runs after the user says
"yes" to a question that names that exact action. The question is spoken; the user's
next turn is matched against yes/no before the talker sees it. Anything else, or no
answer within the timeout, counts as "no".
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable

_YES = re.compile(
    r"^\W*(yes|yeah|yep|yup|sure|ok(ay)?|go ahead|do it|confirm(ed)?|approved?|please do)\b",
    re.I,
)
_NO = re.compile(r"^\W*(no|nope|nah|don'?t|do not|cancel|stop|wait|never ?mind)\b", re.I)


def parse_yes_no(text: str) -> bool | None:
    t = (text or "").strip()
    if _NO.search(t):
        return False
    if _YES.search(t):
        return True
    return None


class SpokenConfirmation:
    def __init__(self, say: Callable[[str], Awaitable[None]], *, timeout: float = 30.0):
        self._say = say
        self._timeout = timeout
        self._pending: asyncio.Future[bool] | None = None
        self._lock = asyncio.Lock()
        self.question: str | None = None

    @property
    def pending(self) -> bool:
        return self._pending is not None and not self._pending.done()

    async def ask(self, action: str) -> bool:
        """Ask about one action and wait for the user's answer (False on timeout)."""
        async with self._lock:  # one question at a time
            loop = asyncio.get_running_loop()
            self._pending = loop.create_future()
            self.question = f"The agent wants to {action}. Should I go ahead?"
            await self._say(self.question)
            try:
                return await asyncio.wait_for(asyncio.shield(self._pending), self._timeout)
            except TimeoutError:
                return False
            finally:
                if not self._pending.done():
                    self._pending.cancel()
                self._pending = None
                self.question = None

    def answer(self, text: str) -> str | None:
        """Handle the user's turn while a question is pending.

        Returns the fixed reply to speak, or None if no question is pending.
        """
        if not self.pending:
            return None
        assert self._pending is not None
        verdict = parse_yes_no(text)
        if verdict is None:
            return "Sorry, I need a clear yes or no. Should I go ahead?"
        self._pending.set_result(verdict)
        return "Okay, going ahead." if verdict else "Okay, I won't do that."

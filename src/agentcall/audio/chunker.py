"""Text chunking for TTS: speak the first clause early, then whole sentences.

Pipecat's default aggregator waits for a complete sentence. At ~35 tok/s a long
first sentence can take a second to write, all of it dead air. For the first chunk of
each reply we cut at the first clause break (, ; : —) once there are a few words, or
at a word boundary after max_first_words; later chunks are full sentences, which
sound more natural.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from pipecat.utils.text.base_text_aggregator import Aggregation, TextType
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator

CLAUSE_BREAKS = ",;:—–"


class FirstClauseAggregator(SimpleTextAggregator):
    def __init__(self, *, min_first_words: int = 4, max_first_words: int = 10, **kwargs):
        super().__init__(**kwargs)
        self._min_words = min_first_words
        self._max_words = max_first_words
        self._first_sent = False

    async def aggregate(self, text: str) -> AsyncIterator[Aggregation]:
        if self._aggregation_type == TextType.TOKEN or self._first_sent:
            async for agg in super().aggregate(text):
                self._first_sent = True
                yield agg
            return
        for char in text:
            self._text += char
            result = await self._check_sentence_with_lookahead(char)
            if result:
                self._first_sent = True
                yield result
                continue
            if self._first_sent:
                continue
            words = len(self._text.split())
            early = (char in CLAUSE_BREAKS and words >= self._min_words) or (
                char.isspace() and words >= self._max_words
            )
            if early:
                chunk = self._text.strip()
                self._text = ""
                self._first_sent = True
                yield Aggregation(text=chunk, type=TextType.SENTENCE)

    async def flush(self) -> Aggregation | None:
        self._first_sent = False
        return await super().flush()

    async def handle_interruption(self):
        self._first_sent = False
        await super().handle_interruption()

    async def reset(self):
        self._first_sent = False
        await super().reset()

"""Talker: a small MLX vision-language model as a Pipecat LLM service.

- Loaded once at startup and warmed.
- Streams tokens; each token step is one short job on the shared MLX thread, so TTS
  can run between tokens.
- Barge-in: Pipecat cancels this coroutine on interruption; we then close the MLX
  generator so no more GPU time is spent on the abandoned reply.
- A PromptCacheState keeps the KV cache between turns, so only the new part of the
  conversation is prefilled each turn (system prompt + history stay cached).
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any

from loguru import logger
from mlx_vlm import load as load_vlm
from mlx_vlm.generate import PromptCacheState, stream_generate
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService

from agentcall.mlx_worker import run_mlx, run_mlx_sync

_MARKDOWN = re.compile(r"[*#`_]+")
_SENTINEL = object()


class TalkerModel:
    """MLX VLM weights + processor, loaded once."""

    def __init__(self, repo: str, *, enable_thinking: bool = False):
        t = time.perf_counter()
        self.repo = repo
        self.model, self.processor = run_mlx_sync(load_vlm, repo)
        self.enable_thinking = enable_thinking
        logger.info(f"Talker {repo} loaded in {time.perf_counter() - t:.1f}s")

    def format_prompt(self, messages: list[dict[str, str]]) -> str:
        tok = getattr(self.processor, "tokenizer", self.processor)
        template_owner = self.processor if hasattr(self.processor, "apply_chat_template") else tok
        return template_owner.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )

    def decode(self, ids: list[int]) -> str:
        tok = getattr(self.processor, "tokenizer", self.processor)
        return tok.decode(ids, skip_special_tokens=False)

    def stream(self, prompt: str, *, max_tokens: int, temperature: float, cache: Any):
        return stream_generate(
            self.model,
            self.processor,
            prompt,
            image=None,
            max_tokens=max_tokens,
            temperature=temperature,
            prompt_cache_state=cache,
        )

    def warm(self, system_prompt: str) -> None:
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": "Hi"}]
        for _ in self.stream(self.format_prompt(msgs), max_tokens=4, temperature=0.0, cache=None):
            pass


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # OpenAI-style content parts
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content or "")


def build_messages(raw: list[Any], system_prompt: str, max_history: int) -> list[dict[str, str]]:
    """Turn Pipecat context messages into a clean chat for the talker.

    History is trimmed in blocks of max_history // 2 rather than one message at a
    time, so the prompt prefix stays identical for many turns and the KV cache hits.
    """
    msgs: list[dict[str, str]] = []
    for m in raw:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        text = _text_of(m.get("content")).strip()
        if not text:
            continue
        if msgs and msgs[-1]["role"] == role:  # merge consecutive same-role messages
            msgs[-1]["content"] += " " + text
        else:
            msgs.append({"role": role, "content": text})
    if len(msgs) > max_history:
        block = max(2, max_history // 2)
        n_drop = ((len(msgs) - max_history - 1) // block + 1) * block
        msgs = msgs[n_drop:]
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    return [{"role": "system", "content": system_prompt}, *msgs]


class IncrementalPrompt:
    """Builds each turn's prompt by appending to the exact text already in the KV cache.

    Chat templates often render the latest assistant reply differently from older ones
    (e.g. Qwen adds an empty <think></think> block only to the reply being generated).
    Re-rendering the whole chat then changes the prefix and the cache misses; hybrid
    models (linear-attention layers) can't trim their cache back, so a miss means a full
    re-prefill. Instead we keep the cached token text and append only the rendered new
    user turn(s), so the prefix always matches and only new tokens are prefilled.
    """

    def __init__(self, talker: TalkerModel):
        self._talker = talker
        self.cache: PromptCacheState = PromptCacheState()
        self._last_msgs: list[dict[str, str]] | None = None
        self._last_reply: str | None = None

    def reset(self) -> None:
        self.cache = PromptCacheState()
        self._last_msgs = None
        self._last_reply = None

    def commit(self, messages: list[dict[str, str]], reply: str) -> None:
        """Record a finished turn: the messages that were prompted and the raw reply."""
        self._last_msgs = [dict(m) for m in messages]
        self._last_reply = reply

    def prewarm_after_interrupt(self, messages: list[dict[str, str]], partial: str) -> None:
        """Rebuild the cache for an interrupted turn (runs on the MLX thread).

        Prefills the interrupted turn's prompt plus what the talker had generated so
        far, so the user's next turn after a barge-in is incremental, not cold.
        """
        self.reset()
        cache = PromptCacheState()
        prompt = self._talker.format_prompt(messages) + partial
        out = [
            r.text or ""
            for r in self._talker.stream(prompt, max_tokens=1, temperature=0.0, cache=cache)
        ]
        self.cache = cache
        self.commit(messages, (partial + "".join(out)).strip())

    def snapshot(self) -> list[tuple[str, Any]] | None:
        """Cheap snapshot of the cache before a turn, so a cancelled turn can be undone.

        Attention layers (KVCache) are restored by trimming back to the saved offset;
        recurrent layers (ArraysCache) by restoring their state references, which the
        model rebinds rather than mutating in place.
        """
        layers = self.cache.cache
        if not layers or not self.cache.token_ids:
            return None
        snap: list[tuple[str, Any]] = []
        for c in layers:
            if hasattr(c, "trim") and getattr(c, "is_trimmable", lambda: False)():
                snap.append(("trim", c.offset))
            elif isinstance(getattr(c, "cache", None), list):
                snap.append(("arrays", list(c.cache)))
            else:
                return None
        return snap

    def restore(self, snap: list[tuple[str, Any]] | None) -> bool:
        """Undo a cancelled turn (runs on the MLX thread). False if not possible."""
        layers = self.cache.cache
        if snap is None or not layers or len(layers) != len(snap):
            self.reset()
            return False
        for c, (kind, value) in zip(layers, snap, strict=True):
            if kind == "trim":
                extra = c.offset - value
                if extra > 0:
                    c.trim(extra)
            else:
                c.cache = list(value)
        return True

    def build(self, messages: list[dict[str, str]]) -> tuple[str, bool]:
        """Return (prompt, incremental?)."""
        inc = self._incremental(messages)
        if inc is not None:
            return inc, True
        return self._talker.format_prompt(messages), False

    def _incremental(self, messages: list[dict[str, str]]) -> str | None:
        last, reply, ids = self._last_msgs, self._last_reply, self.cache.token_ids
        if not last or not reply or not ids:
            return None
        n = len(last)
        if len(messages) <= n + 1 or messages[:n] != last:
            return None  # history was trimmed or changed
        if messages[n]["role"] != "assistant" or any(
            m["role"] != "user" for m in messages[n + 1 :]
        ):
            return None
        subst = [*messages[:n], {"role": "assistant", "content": reply}, *messages[n + 1 :]]
        full = self._talker.format_prompt(subst)
        j = full.rfind(reply)
        if j < 0:
            return None
        suffix = full[j + len(reply) :]
        cached_text = self._talker.decode(ids)
        # The cache may already end with the end-of-turn token the suffix starts with.
        for k in range(min(len(suffix), 64), 0, -1):
            if suffix[:k].startswith("<") and cached_text.endswith(suffix[:k]):
                suffix = suffix[k:]
                break
        return cached_text + suffix


class MLXTalkerService(LLMService):
    def __init__(
        self,
        *,
        model: TalkerModel,
        system_prompt: str,
        max_tokens: int = 200,
        temperature: float = 0.7,
        history_turns: int = 12,
        prompt_cache: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._talker = model
        self._system_prompt = system_prompt
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._history_messages = history_turns * 2
        self._use_cache = prompt_cache
        self._prompter = IncrementalPrompt(model)
        self._prewarm: asyncio.Task | None = None

    def can_generate_metrics(self) -> bool:
        return True

    def _build_messages(self, context: LLMContext) -> list[dict[str, str]]:
        return build_messages(context.get_messages(), self._system_prompt, self._history_messages)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            await self._generate(frame.context)
        else:
            await self.push_frame(frame, direction)

    async def _generate(self, context: LLMContext) -> None:
        messages = self._build_messages(context)
        if len(messages) < 2:
            return
        if self._prewarm is not None:
            await asyncio.shield(self._prewarm)  # same MLX thread; just keep ordering
            self._prewarm = None
        if self._use_cache:
            prompt, incremental = self._prompter.build(messages)
        else:
            prompt, incremental = self._talker.format_prompt(messages), False
        raw_reply: list[str] = []
        snap = self._prompter.snapshot() if self._use_cache and incremental else None

        await self.push_frame(LLMFullResponseStartFrame())
        await self.start_processing_metrics()
        await self.start_ttfb_metrics()

        gen = None
        finished = False
        cancelled = False
        t0 = time.perf_counter()
        n_tokens = 0
        cached = 0
        try:
            gen = await run_mlx(
                self._talker.stream,
                prompt,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                cache=self._prompter.cache if self._use_cache else None,
            )
            while True:
                res = await run_mlx(next, gen, _SENTINEL)
                if res is _SENTINEL:
                    break
                if n_tokens == 0:
                    await self.stop_ttfb_metrics()
                    cached = getattr(res, "cached_tokens", 0) or 0
                    logger.debug(
                        f"Talker TTFT {1000 * (time.perf_counter() - t0):.0f} ms "
                        f"(prompt {res.prompt_tokens} tok, cached {cached}, "
                        f"incremental={incremental})"
                    )
                n_tokens += 1
                raw_reply.append(res.text or "")
                text = _MARKDOWN.sub("", res.text or "")
                if text:
                    await self._push_llm_text(text)
            finished = True
            if self._use_cache:
                self._prompter.commit(messages, "".join(raw_reply).strip())
            logger.debug(
                f"Talker done: {n_tokens} tok in {1000 * (time.perf_counter() - t0):.0f} ms"
            )
        except asyncio.CancelledError:
            cancelled = True
            logger.debug(f"Talker interrupted after {n_tokens} tokens")
            raise
        except Exception as e:  # noqa: BLE001
            logger.exception("Talker generation failed")
            await self.push_error(ErrorFrame(error=f"Talker error: {e}"))
        finally:
            if gen is not None and not finished:
                # Stop the abandoned generation on the MLX thread. The cache may now
                # hold tokens that aren't in the history: if nothing was said yet, undo
                # the turn from the snapshot; if a partial reply was spoken, rebuild the
                # cache with it in the background while the user is still talking.
                await asyncio.shield(run_mlx(gen.close))
                if not raw_reply and snap is not None:
                    ok = await asyncio.shield(run_mlx(self._prompter.restore, snap))
                    logger.debug(f"Talker cache restored after cancel: {ok}")
                else:
                    self._prompter.reset()
                if cancelled and self._use_cache and raw_reply:
                    self._prewarm = asyncio.create_task(
                        run_mlx(
                            self._prompter.prewarm_after_interrupt, messages, "".join(raw_reply)
                        )
                    )
            await self.stop_ttfb_metrics()
            await self.stop_processing_metrics()
            if not cancelled:
                await self.push_frame(LLMFullResponseEndFrame())

"""Talker: a small MLX vision-language model as a Pipecat LLM service.

- Loaded once at startup and warmed.
- Streams tokens; each token step is one short job on the shared MLX thread, so TTS
  can run between tokens.
- Barge-in: Pipecat cancels this coroutine on interruption; we then close the MLX
  generator so no more GPU time is spent on the abandoned reply.
- A PromptCacheState keeps the KV cache between turns, so only the new part of the
  conversation is prefilled each turn (system prompt + history stay cached).
- Vision: providers attach the latest *changed* camera frame to the user's turn. Only
  one image lives in the KV cache at a time; older image turns are rendered as a text
  note ("[camera frame] ..."), so a re-render never pairs old image slots with new
  pixels. An image turn is a full prefill; the text turns after it hit the cache again.
- Tools: the talker may call delegate_task / cancel_task. Text after "<tool_call>" is
  held back from TTS; calls are parsed when the reply ends and handed to a
  TalkerToolHandler. "cancel that" is also matched deterministically on the transcript.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from collections.abc import Awaitable
from typing import Any, Protocol

from loguru import logger
from mlx_vlm import load as load_vlm
from mlx_vlm.generate import PromptCacheState, stream_generate
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    ErrorFrame,
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService

from agentcall.agents.toolcalls import ToolCall, parse_tool_calls
from agentcall.mlx_worker import run_mlx, run_mlx_sync
from agentcall.talker.extras import (
    IMAGE_MARK,
    SAYS_MARK,
    TurnExtrasProvider,
    promises_work,
    spoken_part,
    wants_vision,
)

# Markdown markers and emoji/pictographs: nothing the TTS should try to pronounce.
_MARKDOWN = re.compile(r"[*#`_]+|[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]+")
_SENTINEL = object()
_TOOL_TAG = "<tool_call>"
CONTEXT_MESSAGES = 6  # recent messages handed to the thinker as context
VISION_HISTORY = 6  # recent messages in a camera-frame turn
PRIME_DELAY_AFTER_SWITCH = 3.0  # seconds; let the "Switched to ..." reply be spoken first


class TalkerToolHandler(Protocol):
    """What the talker's tools do (implemented by agents.bridge.CallController)."""

    @property
    def has_manager(self) -> bool: ...
    async def intercept(self, user_text: str) -> str | None: ...
    async def delegate(self, instruction: str, context: str, user_text: str = "") -> None: ...
    async def cancel(self) -> bool: ...
    def is_quick_tool(self, name: str) -> bool: ...
    async def quick_tool(self, name: str, args: dict[str, Any]) -> None: ...


def speakable_end(raw: str) -> tuple[int, bool]:
    """How much of the raw reply can go to TTS: (end index, tool call started?).

    Everything from "<tool_call>" on is held back, and so is a trailing "<..." that may
    still become that tag.
    """
    i = raw.find(_TOOL_TAG)
    if i >= 0:
        return i, True
    j = raw.rfind("<")
    if j >= 0 and _TOOL_TAG.startswith(raw[j:]):
        return j, False
    return len(raw), False


class TalkerModel:
    """MLX VLM weights + processor, loaded once."""

    def __init__(
        self, repo: str, *, enable_thinking: bool = False, tools: list[dict] | None = None
    ):
        t = time.perf_counter()
        self.repo = repo
        self.model, self.processor = run_mlx_sync(load_vlm, repo)
        self.enable_thinking = enable_thinking
        self.tools = tools  # rendered into every prompt (stable, so it stays cached)
        # With thinking off, a stray </think> in a reply makes the chat template re-render
        # history differently (it treats it as a reasoning delimiter), which breaks the
        # cached prefix; it also tends to start a second reply. Never generate them.
        self._banned = [] if enable_thinking else self._single_token_ids("<think>", "</think>")
        logger.info(f"Talker {repo} loaded in {time.perf_counter() - t:.1f}s")

    def format_prompt(self, messages: list[dict[str, Any]], *, use_tools: bool = True) -> str:
        tok = getattr(self.processor, "tokenizer", self.processor)
        template_owner = self.processor if hasattr(self.processor, "apply_chat_template") else tok
        kw: dict[str, Any] = {"tools": self.tools} if self.tools and use_tools else {}
        return template_owner.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
            **kw,
        )

    def _single_token_ids(self, *texts: str) -> list[int]:
        ids = []
        for t in texts:
            enc = self.encode(t)
            if len(enc) == 1:
                ids.append(enc[0])
        return ids

    def _ban_tokens(self, _tokens: Any, logits: Any) -> Any:
        import mlx.core as mx

        mask = mx.zeros(logits.shape, dtype=logits.dtype)
        mask[..., self._banned] = -mx.inf
        return logits + mask

    def encode(self, text: str) -> list[int]:
        tok = getattr(self.processor, "tokenizer", self.processor)
        return tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        tok = getattr(self.processor, "tokenizer", self.processor)
        return tok.decode(ids, skip_special_tokens=False)

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        cache: Any,
        image: Any = None,
        **kw: Any,
    ):
        procs = list(kw.pop("logits_processors", None) or [])
        if self._banned:
            procs.append(self._ban_tokens)
        return stream_generate(
            self.model,
            self.processor,
            prompt,
            image=image,
            max_tokens=max_tokens,
            temperature=temperature,
            prompt_cache_state=cache,
            logits_processors=procs or None,
            **kw,
        )

    def warm(self, system_prompt: str, image_size: tuple[int, int] | None = (448, 336)) -> None:
        """Run a text turn and an image turn once, so the first real turns don't pay
        one-time kernel compilation (the vision path costs ~1 s the first time)."""
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": "Hi"}]
        for _ in self.stream(self.format_prompt(msgs), max_tokens=4, temperature=0.0, cache=None):
            pass
        if image_size is None:
            return
        from PIL import Image

        img = Image.new("RGB", image_size, "gray")
        content = [{"type": "image"}, {"type": "text", "text": "What is this?"}]
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}]
        for _ in self.stream(
            self.format_prompt(msgs), max_tokens=2, temperature=0.0, cache=None, image=[img]
        ):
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

    def prime(self, system_prompt: str) -> bool:
        """Prefill the system prompt (+ tool schemas) before the first turn (MLX thread).

        The system block is prefilled and the one generated token is forced to be the
        token that starts the next turn ("<|im_start|>" for Qwen), so the cache ends
        exactly where the first user turn begins and that turn only prefills its own
        tokens. If that doesn't line up, the cache is dropped and the first turn is a
        normal full prefill.
        """
        probe = "\u2063PROBE\u2063"
        full = self._talker.format_prompt(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": probe}]
        )
        cut = full.rfind(probe)
        head = full[:cut]
        j = max(head.rfind("<|im_start|>"), head.rfind("<start_of_turn>"))
        prefix = head[:j] if j > 0 else ""
        if not prefix:
            return False
        expected = self._talker.encode(head)
        n_prefix = len(self._talker.encode(prefix))
        if n_prefix >= len(expected):
            return False
        forced = expected[n_prefix]

        def force(_tokens: Any, logits: Any) -> Any:
            import mlx.core as mx

            mask = mx.full(logits.shape, -mx.inf, dtype=logits.dtype)
            mask[..., forced] = 0
            return logits + mask

        self.reset()
        for _ in self._talker.stream(
            prefix, max_tokens=1, temperature=0.0, cache=self.cache, logits_processors=[force]
        ):
            pass
        ids = self.cache.token_ids or []
        if ids != expected[: len(ids)]:
            self.reset()
            return False
        return True

    def catch_up(self, messages: list[dict[str, str]], reply: str) -> bool:
        """Put a finished turn the cache never saw (a camera-frame turn) into the cache.

        Prefills the turn's text prompt plus the reply and forces the end-of-turn token,
        so the cache ends exactly as if the turn had been generated on the text path
        and the next turn is incremental again. Runs while nobody is speaking.
        """
        probe = "\u2063PROBE\u2063"
        full = self._talker.format_prompt(
            [*messages, {"role": "assistant", "content": reply}, {"role": "user", "content": probe}]
        )
        j = full.rfind(reply)
        end_ids = self._talker.encode(full[j + len(reply) :]) if j >= 0 and reply else []
        if not end_ids:
            return False
        forced = end_ids[0]

        def force(_tokens: Any, logits: Any) -> Any:
            import mlx.core as mx

            mask = mx.full(logits.shape, -mx.inf, dtype=logits.dtype)
            mask[..., forced] = 0
            return logits + mask

        prompt, _ = self.build(messages)
        for _ in self._talker.stream(
            prompt + reply,
            max_tokens=1,
            temperature=0.0,
            cache=self.cache,
            logits_processors=[force],
        ):
            pass
        self.commit(messages, reply)
        return True

    def commit(self, messages: list[dict[str, str]], reply: str) -> None:
        """Record a finished turn: the messages that were prompted and the raw reply."""
        self._last_msgs = [dict(m) for m in messages]
        self._last_reply = reply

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
        if messages[n]["role"] != "assistant":
            return None  # the cached reply must be followed by whatever came next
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
        providers: list[TurnExtrasProvider] | None = None,
        tool_handler: TalkerToolHandler | None = None,
        vision_prompt: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._tools = tool_handler
        self._pending: set[asyncio.Task] = set()
        self._prime_task: asyncio.Future | None = None
        self._prime_started = False
        self._catchup: tuple[list[dict[str, Any]], str] | None = None
        self._providers = providers or []
        self._vision_prompt = vision_prompt or system_prompt
        self._talker = model
        self._system_prompt = system_prompt
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._history_messages = history_turns * 2
        self._use_cache = prompt_cache
        self._prompter = IncrementalPrompt(model)

    def can_generate_metrics(self) -> bool:
        return True

    async def start(self, frame: StartFrame):
        await super().start(frame)
        self._schedule_prime(0.0)

    async def new_conversation(self) -> None:
        """Start over (or from a restored chat): drop the prompt cache and prime again."""
        await self._settle_prime()
        self._catchup = None
        await run_mlx(self._prompter.reset)
        self._schedule_prime(0.0)

    async def set_system_prompt(self, prompt: str) -> None:
        """Change the system prompt mid-call (e.g. a profile switch) and re-prime.

        The prime waits a moment so the short spoken reply to the switch isn't queued
        behind it on the MLX thread.
        """
        if prompt == self._system_prompt:
            return
        self._system_prompt = prompt
        await run_mlx(self._prompter.reset)
        self._schedule_prime(PRIME_DELAY_AFTER_SWITCH)

    def _schedule_prime(self, delay: float) -> None:
        self._schedule_cache_job(delay, "primed", lambda: self._prompter.prime(self._system_prompt))

    def _schedule_cache_job(self, delay: float, label: str, job: Any) -> None:
        """Background work on the prompt cache; a turn waits for it or skips it."""
        if not self._use_cache:
            return
        if self._prime_task is not None and not self._prime_task.done():
            self._prime_task.cancel()
        self._prime_started = False
        self._prime_task = asyncio.ensure_future(self._cache_job(delay, label, job))

    async def _cache_job(self, delay: float, label: str, job: Any) -> None:
        if delay > 0:
            await asyncio.sleep(delay)
        self._prime_started = True
        t = time.perf_counter()
        ok = await asyncio.shield(run_mlx(job))
        logger.debug(f"Talker prompt {label}={ok} in {1000 * (time.perf_counter() - t):.0f} ms")

    async def _settle_prime(self) -> None:
        """A turn must not race the prime (both replace the prompt cache): skip a prime
        that hasn't started yet, or wait for one that has."""
        task = self._prime_task
        if task is None or task.done():
            return
        if not self._prime_started:
            task.cancel()
            return
        with contextlib.suppress(Exception):
            await task

    def _build_messages(self, context: LLMContext) -> list[dict[str, Any]]:
        # Earlier camera frames stay in history as a "[camera frame]" text note.
        return build_messages(context.get_messages(), self._system_prompt, self._history_messages)

    def _vision_messages(self, context: LLMContext) -> list[dict[str, Any]]:
        """A compact prompt for a turn that carries a camera frame.

        The model library can only reuse the prompt cache when everything after the
        cached prefix is text, so a turn with a new image is always processed in full.
        Keeping that prompt small (short rules + recent history, no tool schemas) cuts
        it from ~1.9 s to ~0.5 s; the main text cache is left untouched.
        """
        msgs = build_messages(context.get_messages(), self._vision_prompt, VISION_HISTORY)
        # Only what was said: screen text would add hundreds of tokens to a prompt that
        # can't be cached.
        for m in msgs[1:]:
            if m["role"] == "user" and isinstance(m["content"], str):
                m["content"] = spoken_part(m["content"])
        msgs[-1] = {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": msgs[-1]["content"]}],
        }
        return msgs

    def _collect_extras(self, context: LLMContext) -> tuple[Any, list]:
        """Ask providers for this turn's extras and annotate the last user message."""
        image, texts, used = None, [], []
        spoken = self._last_user_text(context)
        for p in self._providers:
            ex = p.take()
            if ex is None:
                continue
            used.append(p)
            if ex.image is not None and image is None:
                if wants_vision(spoken):
                    image = ex.image
                else:
                    # Not about what the camera sees: keep the fast cached text path and
                    # leave the frame unsent for a later turn that needs it.
                    p.undo()
                    if not ex.text:
                        used.pop()
            if ex.text:
                texts.append(ex.text)
        if image is None and wants_vision(spoken):
            # A question about the camera with an unchanged scene: older frames are only
            # text notes in history, so show the current frame again.
            for p in self._providers:
                ex = p.take_latest() if hasattr(p, "take_latest") else None
                if ex is not None and ex.image is not None:
                    image = ex.image
                    if p not in used:
                        used.append(p)
                    break
        if image is None and not texts:
            return None, used
        last_user = next(
            (
                m
                for m in reversed(context.get_messages())
                if isinstance(m, dict) and m.get("role") == "user"
            ),
            None,
        )
        if last_user is None or not isinstance(last_user.get("content"), str):
            for p in used:
                p.undo()
            return None, []
        prefix = IMAGE_MARK if image is not None else ""
        if texts:
            prefix += "\n".join(texts) + "\n" + SAYS_MARK
        if not last_user["content"].startswith(prefix):
            last_user["content"] = prefix + last_user["content"]
        return image, used

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            await self._generate(frame.context)
        else:
            if isinstance(frame, BotStoppedSpeakingFrame) and self._catchup is not None:
                msgs, reply = self._catchup
                self._catchup = None
                self._schedule_cache_job(
                    0.0, "caught up", lambda: self._prompter.catch_up(msgs, reply)
                )
            await self.push_frame(frame, direction)

    async def _say_fixed(self, text: str) -> None:
        """A reply that doesn't need the model (still recorded in the context)."""
        await self.push_frame(LLMFullResponseStartFrame())
        await self.push_frame(LLMTextFrame(text))
        await self.push_frame(LLMFullResponseEndFrame())

    def _spawn(self, coro: Awaitable[Any]) -> None:
        t = asyncio.ensure_future(coro)
        self._pending.add(t)
        t.add_done_callback(self._pending.discard)

    def _last_user_text(self, context: LLMContext) -> str:
        for m in reversed(context.get_messages()):
            if isinstance(m, dict) and m.get("role") == "user":
                return spoken_part(_text_of(m.get("content")))
        return ""

    def _task_context(self, messages: list[dict[str, Any]]) -> str:
        lines = []
        for m in messages[1:][-CONTEXT_MESSAGES:]:
            lines.append(f"{m['role']}: {_text_of(m['content']).replace(IMAGE_MARK, '')}")
        return "\n".join(lines)

    async def _handle_tool_calls(
        self, calls: list[ToolCall], messages: list[dict[str, Any]]
    ) -> None:
        assert self._tools is not None
        for c in calls:
            if c.name == "delegate_task":
                instruction = str(c.arguments.get("instruction") or "").strip()
                if not instruction:
                    instruction = self._last_user_text_from(messages)
                self._spawn(
                    self._tools.delegate(
                        instruction,
                        self._task_context(messages),
                        self._last_user_text_from(messages),
                    )
                )
            elif c.name == "cancel_task":
                self._spawn(self._tools.cancel())
            elif self._tools.is_quick_tool(c.name):
                self._spawn(self._tools.quick_tool(c.name, c.arguments))
            else:
                logger.warning(f"Talker called unknown tool {c.name}")

    @staticmethod
    def _last_user_text_from(messages: list[dict[str, Any]]) -> str:
        """What the user actually said last (without screen/camera context)."""
        for m in reversed(messages):
            if m["role"] == "user":
                return spoken_part(_text_of(m["content"]))
        return ""

    async def _generate(self, context: LLMContext) -> None:
        await self._settle_prime()
        self._catchup = None
        if self._tools is not None:
            # Yes/no for a pending write action, "cancel that", "switch to X mode".
            fixed = await self._tools.intercept(self._last_user_text(context))
            if fixed:
                await self._say_fixed(fixed)
                return
        image, used_providers = self._collect_extras(context)
        messages = self._build_messages(context)
        if len(messages) < 2:
            return
        use_cache = self._use_cache and image is None
        if use_cache:
            prompt, incremental = self._prompter.build(messages)
        else:  # camera-frame turn: compact prompt, main cache untouched
            vmsgs = self._vision_messages(context) if image is not None else messages
            prompt = self._talker.format_prompt(vmsgs, use_tools=image is None)
            incremental = False
        raw_reply: list[str] = []
        pushed = 0  # chars of the raw reply already sent to TTS
        in_tool = False
        spoke = False
        ended = False
        from_task = self._last_user_text(context).lstrip().startswith(("[task", "[tool result]"))
        snap = self._prompter.snapshot() if use_cache else None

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
                cache=self._prompter.cache if use_cache else None,
                image=[image] if image is not None else None,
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
                        f"incremental={incremental}, image={image is not None})"
                    )
                n_tokens += 1
                raw_reply.append(res.text or "")
                if in_tool:
                    continue
                raw = "".join(raw_reply)
                end, in_tool = speakable_end(raw)
                if end > pushed:
                    text = _MARKDOWN.sub("", raw[pushed:end])
                    pushed = end
                    if text.strip():
                        spoke = True
                    if text:
                        await self._push_llm_text(text)
                if in_tool:
                    if not spoke and not from_task:
                        await self._push_llm_text("On it.")  # never delegate silently
                        spoke = True
                    # Nothing after the tool call is spoken: end the spoken reply now so
                    # TTS flushes the acknowledgement instead of waiting for the call.
                    await self.push_frame(LLMFullResponseEndFrame())
                    ended = True
            finished = True
            raw = "".join(raw_reply).strip()
            if use_cache:
                self._prompter.commit(messages, raw)
            elif image is not None and self._use_cache and raw:
                self._catchup = (messages, raw)  # added to the text cache once idle
            calls = parse_tool_calls(raw) if in_tool and self._tools is not None else []
            if calls and from_task:
                # A task result must be summarized, never turned into another task.
                logger.info(f"Talker tool calls ignored on a task update: {calls}")
                if not spoke:
                    await self._push_llm_text("The background task has finished.")
            elif calls:
                logger.info(f"Talker tool calls: {[(c.name, c.arguments) for c in calls]}")
                await self._handle_tool_calls(calls, messages)
            elif (
                not from_task
                and image is None
                and self._tools is not None
                and getattr(self._tools, "has_manager", False)
                and promises_work(raw)
            ):
                # It said it would do the work but wrote no tool call: hand the
                # user's own words to the background agent, as promised.
                said = self._last_user_text_from(messages)
                logger.info(f"Talker promised work without a tool call; delegating {said!r}")
                await self._handle_tool_calls(
                    [ToolCall("delegate_task", {"instruction": said})], messages
                )
            logger.debug(
                f"Talker done: {n_tokens} tok in {1000 * (time.perf_counter() - t0):.0f} ms: "
                f"{raw[:300]!r}"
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
                # Stop the abandoned generation on the MLX thread, then undo the turn
                # from the snapshot so the cache again ends at the last finished
                # reply. Whatever the context records next (a merged user message, a
                # partly spoken reply) is appended incrementally on the next turn.
                await asyncio.shield(run_mlx(gen.close))
                if use_cache:
                    ok = await asyncio.shield(run_mlx(self._prompter.restore, snap))
                    logger.debug(f"Talker cache restored after cancel: {ok}")
                for p in used_providers:
                    p.undo()
            await self.stop_ttfb_metrics()
            await self.stop_processing_metrics()
            if not cancelled and not ended:
                await self.push_frame(LLMFullResponseEndFrame())

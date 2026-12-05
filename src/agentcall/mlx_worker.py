"""One dedicated thread for every MLX call (STT, talker, TTS).

MLX models share the GPU; running them from one thread avoids stream/thread-safety
problems. Jobs are kept small (the talker submits one token step at a time), so a TTS
sentence can slot in between talker tokens and the stages still overlap.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")


async def run_mlx(fn: Callable[..., T], *args: object, **kwargs: object) -> T:
    """Run fn on the MLX thread without blocking the event loop."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_executor, lambda: fn(*args, **kwargs))


def run_mlx_sync(fn: Callable[..., T], *args: object, **kwargs: object) -> T:
    """Run fn on the MLX thread from sync code (startup loading)."""
    return _executor.submit(lambda: fn(*args, **kwargs)).result()

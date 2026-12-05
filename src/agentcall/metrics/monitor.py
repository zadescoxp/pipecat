"""Per-call monitor: memory guard, power/thermal policy and a status feed for the UI."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from typing import Any

from loguru import logger

from agentcall.metrics.guard import MemoryGuard
from agentcall.metrics.power import VisionRates, read_power, vision_rates

# Latest status of the running call, also served at GET /api/status.
LATEST_STATUS: dict[str, Any] = {}


class CallMonitor:
    def __init__(
        self,
        *,
        guard: MemoryGuard,
        power_cfg: dict[str, Any],
        apply_rates: Callable[[VisionRates], None],
        send: Callable[[dict], Awaitable[None]],
        task_running: Callable[[], bool],
        extra: Callable[[], dict[str, Any]] = dict,
        interval: float = 5.0,
    ):
        self._guard = guard
        self._power_cfg = power_cfg
        self._apply_rates = apply_rates
        self._send = send
        self._task_running = task_running
        self._extra = extra
        self._interval = interval
        self._rates: VisionRates | None = None
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        LATEST_STATUS.clear()

    async def _loop(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[monitor] tick failed: {e}")
            await asyncio.sleep(self._interval)

    async def tick(self) -> dict[str, Any]:
        mem = await self._guard.check(task_running=self._task_running())
        power = await asyncio.to_thread(read_power)
        rates = vision_rates(power, self._power_cfg)
        if self._power_cfg.get("adaptive", True) and rates != self._rates:
            self._apply_rates(rates)
            logger.info(
                f"[power] {rates.reason}: camera every {rates.camera_interval:.1f}s, "
                f"screen every {rates.screen_interval:.1f}s"
            )
            self._rates = rates
        status = {
            "type": "status",
            "memory": mem.as_dict(),
            "power": power.as_dict(),
            "vision": {
                "camera_interval": round(rates.camera_interval, 1),
                "screen_interval": round(rates.screen_interval, 1),
                "reason": rates.reason,
            },
            **self._extra(),
        }
        LATEST_STATUS.clear()
        LATEST_STATUS.update(status)
        await self._send(status)
        return status

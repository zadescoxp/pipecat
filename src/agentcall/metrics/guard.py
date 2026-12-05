"""Memory guardrails for 16 GB: watch free memory, shed the thinker when it gets tight.

- Every check reads system available memory (and MLX active memory).
- Below `warn_free_gb`: warn (log + UI status).
- Below `critical_free_gb` and no task running: unload the local Ollama thinker model
  (it's the biggest optional user of memory and reloads on the next task).
- `can_start_local_thinker()`: refuse a local thinker task when there isn't room for the
  model, so the call stays responsive; the task fails with a clear spoken reason.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx
import psutil
from loguru import logger


@dataclass
class MemoryState:
    available_gb: float
    total_gb: float
    mlx_active_gb: float
    level: str  # ok | low | critical

    def as_dict(self) -> dict[str, Any]:
        return {
            "available_gb": round(self.available_gb, 2),
            "total_gb": round(self.total_gb, 1),
            "mlx_active_gb": round(self.mlx_active_gb, 2),
            "level": self.level,
        }


def read_memory(warn_free_gb: float, critical_free_gb: float) -> MemoryState:
    vm = psutil.virtual_memory()
    avail = vm.available / 1e9
    try:
        import mlx.core as mx

        mlx_gb = mx.get_active_memory() / 1e9
    except Exception:  # noqa: BLE001
        mlx_gb = 0.0
    level = "critical" if avail < critical_free_gb else ("low" if avail < warn_free_gb else "ok")
    return MemoryState(avail, vm.total / 1e9, mlx_gb, level)


class OllamaControl:
    """Load/unload control through Ollama's native API (the OpenAI API can't unload)."""

    def __init__(self, base_url: str, timeout: float = 5.0):
        # base_url is the OpenAI-compatible one (http://host:11434/v1)
        self.root = base_url.rstrip("/").removesuffix("/v1")
        self._timeout = timeout

    async def loaded(self) -> list[dict[str, Any]]:
        async with httpx.AsyncClient(timeout=self._timeout) as c:
            r = await c.get(f"{self.root}/api/ps")
            r.raise_for_status()
            return r.json().get("models", [])

    async def unload(self, model: str) -> None:
        async with httpx.AsyncClient(timeout=self._timeout) as c:
            r = await c.post(f"{self.root}/api/generate", json={"model": model, "keep_alive": 0})
            r.raise_for_status()


class MemoryGuard:
    def __init__(
        self,
        *,
        warn_free_gb: float = 1.5,
        critical_free_gb: float = 0.8,
        thinker_min_free_gb: float = 4.0,
        ollama: OllamaControl | None = None,
        ollama_model: str | None = None,
    ):
        self.warn_free_gb = warn_free_gb
        self.critical_free_gb = critical_free_gb
        self.thinker_min_free_gb = thinker_min_free_gb
        self._ollama = ollama
        self._model = ollama_model
        self._last_level = "ok"
        self._last_unload = 0.0
        self.last: MemoryState | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> MemoryGuard:
        m = cfg.get("memory", {})
        local = cfg.get("thinkers", {}).get("local", {})
        ollama = OllamaControl(local["base_url"]) if local.get("base_url") else None
        return cls(
            warn_free_gb=m.get("warn_free_gb", 1.5),
            critical_free_gb=m.get("critical_free_gb", 0.8),
            thinker_min_free_gb=m.get("thinker_min_free_gb", 4.0),
            ollama=ollama,
            ollama_model=local.get("model") or None,
        )

    async def check(self, *, task_running: bool) -> MemoryState:
        st = read_memory(self.warn_free_gb, self.critical_free_gb)
        self.last = st
        if st.level != self._last_level:
            log = logger.info if st.level == "ok" else logger.warning
            log(
                f"[memory] {st.level}: {st.available_gb:.2f} GB available "
                f"(MLX {st.mlx_active_gb:.2f} GB)"
            )
            self._last_level = st.level
        if st.level == "critical" and not task_running:
            await self._unload_thinker()
        return st

    async def _unload_thinker(self) -> None:
        if self._ollama is None or not self._model or time.time() - self._last_unload < 60:
            return
        self._last_unload = time.time()
        try:
            names = [m.get("name") or m.get("model") for m in await self._ollama.loaded()]
            if self._model in names:
                await self._ollama.unload(self._model)
                logger.warning(f"[memory] critical: unloaded idle thinker model {self._model}")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[memory] could not unload {self._model}: {e}")

    async def can_start_local_thinker(self) -> tuple[bool, str]:
        """Enough room to run the local thinker (or is it loaded already)?"""
        st = read_memory(self.warn_free_gb, self.critical_free_gb)
        if st.available_gb >= self.thinker_min_free_gb:
            return True, ""
        if self._ollama is not None and self._model:
            try:
                names = [m.get("name") or m.get("model") for m in await self._ollama.loaded()]
                if self._model in names:
                    return True, ""  # already resident: no new memory needed
            except Exception:  # noqa: BLE001
                pass
        return False, (
            f"only {st.available_gb:.1f} GB of memory is free and the local model needs "
            f"about {self.thinker_min_free_gb:.0f} GB; close some apps or use another agent"
        )

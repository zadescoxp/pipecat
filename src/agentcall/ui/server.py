"""The call UI: a static page plus two small JSON endpoints, on the runner's FastAPI app.

    /ui/          call view: transcript, task log, latency panel, status, controls
    /api/status   latest status of the running call (memory, power, profile, tasks)
    /api/config   the effective config, with secrets left out

The page talks to the bot over the same SmallWebRTC offer endpoint (/api/offer) and
RTVI messages on the data channel; the runner's prebuilt client stays at /client.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from agentcall.metrics.monitor import LATEST_STATUS

STATIC = Path(__file__).parent / "static"
SECRET_HINTS = ("key", "token", "secret", "password")


def redact(cfg: Any) -> Any:
    """Config without anything that looks like a secret (env var *names* are kept)."""
    if isinstance(cfg, dict):
        out = {}
        for k, v in cfg.items():
            lk = k.lower()
            if any(h in lk for h in SECRET_HINTS) and not lk.endswith("_env"):
                out[k] = "***"
            elif lk == "env" and isinstance(v, dict):
                out[k] = {name: "***" for name in v}
            else:
                out[k] = redact(v)
        return out
    if isinstance(cfg, list):
        return [redact(v) for v in cfg]
    return copy.copy(cfg)


def install(app: FastAPI, cfg: dict[str, Any]) -> None:
    """Register the UI routes. Call before the runner adds its own (first match wins)."""
    safe = redact(cfg)

    @app.get("/", include_in_schema=False)
    async def _root() -> RedirectResponse:
        return RedirectResponse(url="/ui/")

    @app.get("/api/status")
    async def _status() -> JSONResponse:
        return JSONResponse(LATEST_STATUS or {"type": "status", "call": "idle"})

    @app.get("/api/config")
    async def _config() -> JSONResponse:
        return JSONResponse(safe)

    app.mount("/ui", StaticFiles(directory=STATIC, html=True), name="agentcall-ui")

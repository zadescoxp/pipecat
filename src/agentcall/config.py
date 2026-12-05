"""Load config/default.toml, merged with an optional local override."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "config" / "default.toml"
LOCAL_PATH = ROOT / "config" / "local.toml"


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return the config dict: default.toml, then local.toml, then AGENTCALL_CONFIG / path."""
    with DEFAULT_PATH.open("rb") as f:
        cfg = tomllib.load(f)
    extra = [LOCAL_PATH]
    env_path = os.environ.get("AGENTCALL_CONFIG")
    if env_path:
        extra.append(Path(env_path))
    if path:
        extra.append(Path(path))
    for p in extra:
        if p.exists():
            with p.open("rb") as f:
                cfg = _merge(cfg, tomllib.load(f))
    return cfg

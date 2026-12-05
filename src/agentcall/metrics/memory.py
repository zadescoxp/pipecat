"""Memory logging and low-memory warnings."""

from __future__ import annotations

import os

import psutil
from loguru import logger


def log_memory(stage: str, warn_free_gb: float = 1.5) -> None:
    vm = psutil.virtual_memory()
    rss = psutil.Process(os.getpid()).memory_info().rss
    avail = vm.available / 1e9
    try:
        import mlx.core as mx

        mlx_gb = mx.get_active_memory() / 1e9
    except Exception:  # noqa: BLE001
        mlx_gb = float("nan")
    msg = (
        f"[memory] {stage}: process RSS {rss / 1e9:.2f} GB, MLX active {mlx_gb:.2f} GB, "
        f"system available {avail:.2f} GB / {vm.total / 1e9:.1f} GB"
    )
    if avail < warn_free_gb:
        logger.warning(msg + "  <-- LOW MEMORY")
    else:
        logger.info(msg)

"""Battery and thermal state, and the vision sampling rates that follow from them.

The MacBook Air has no fan: under sustained load it throttles, and on battery every
watt counts. Vision sampling is the easiest load to shed (the voice loop is not
touched): camera frames and screen snapshots are taken less often on battery and
much less often when macOS reports serious thermal pressure.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import psutil

# NSProcessInfoThermalState
THERMAL_STATES = ["nominal", "fair", "serious", "critical"]


@dataclass
class PowerState:
    on_battery: bool
    battery_percent: float | None
    thermal: str  # nominal | fair | serious | critical | unknown

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def thermal_state() -> str:
    try:
        from Foundation import NSProcessInfo

        i = int(NSProcessInfo.processInfo().thermalState())
        return THERMAL_STATES[i] if 0 <= i < len(THERMAL_STATES) else "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def read_power() -> PowerState:
    batt = None
    try:
        batt = psutil.sensors_battery()
    except Exception:  # noqa: BLE001
        batt = None
    on_battery = bool(batt is not None and not batt.power_plugged)
    return PowerState(
        on_battery=on_battery,
        battery_percent=round(batt.percent, 0) if batt is not None else None,
        thermal=thermal_state(),
    )


@dataclass
class VisionRates:
    camera_interval: float  # minimum seconds between camera frames kept
    screen_interval: float  # seconds between screen snapshots
    reason: str


def vision_rates(state: PowerState, cfg: dict[str, Any]) -> VisionRates:
    """Sampling intervals for the current power state (config [power])."""
    base_cam = 1.0 / max(cfg.get("camera_fps", 1.0), 0.01)
    base_screen = cfg.get("screen_interval_secs", 1.0)
    if state.thermal in ("serious", "critical"):
        f = cfg.get("thermal_slowdown", 4.0)
        return VisionRates(base_cam * f, base_screen * f, f"thermal {state.thermal}")
    if state.on_battery:
        f = cfg.get("battery_slowdown", 2.0)
        return VisionRates(base_cam * f, base_screen * f, "on battery")
    return VisionRates(base_cam, base_screen, "plugged in")

"""Task profiles: config + prompt that tune the agent for a kind of task, no code changes.

    [profiles.trading]
    description = "chart and order-flow analysis"
    vision = "screen"                 # screen | camera | both | none
    tools = ["order-flow"]            # MCP servers the thinker may use ([] = all configured)
    thinker = "local"                 # default backend for this profile
    answer_format = "analysis"        # freeform | task_report | analysis
    prompt = "..."                    # added to the talker's system prompt
    thinker_rules = "..."             # extra rules given to the thinker with every task
    match_apps = ["TradingView"]      # screen app/title words that suggest this profile

Selected by voice ("switch to trading mode") or suggested from what's on screen.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

VISIONS = {"screen", "camera", "both", "none"}

_SWITCH = re.compile(
    r"\b(?:switch|change|go|move|set)\s+(?:back\s+)?(?:to|into)\s+(?:the\s+)?"
    r"([\w\- ]{2,30}?)\s+(?:mode|profile)\b",
    re.I,
)


@dataclass
class Profile:
    name: str
    description: str = ""
    vision: str = "both"
    tools: list[str] = field(default_factory=list)
    thinker: str | None = None
    answer_format: str = "freeform"
    prompt: str = ""
    thinker_rules: str = ""
    match_apps: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, name: str, d: dict[str, Any]) -> Profile:
        vision = d.get("vision", "both")
        if vision not in VISIONS:
            raise ValueError(f"profile {name}: vision must be one of {sorted(VISIONS)}")
        return cls(
            name=name,
            description=d.get("description", ""),
            vision=vision,
            tools=list(d.get("tools", [])),
            thinker=d.get("thinker") or None,
            answer_format=d.get("answer_format", "freeform"),
            prompt=d.get("prompt", "").strip(),
            thinker_rules=d.get("thinker_rules", "").strip(),
            match_apps=list(d.get("match_apps", [])),
        )

    @property
    def camera(self) -> bool:
        return self.vision in ("camera", "both")

    @property
    def screen(self) -> bool:
        return self.vision in ("screen", "both")

    def talker_prompt(self) -> str:
        """The profile section of the talker's system prompt."""
        sources = {"both": "screen and camera", "none": "none"}.get(self.vision, self.vision)
        lines = [f"Active profile: {self.name}. Active vision sources: {sources}."]
        if self.prompt:
            lines.append(self.prompt)
        return "\n".join(lines)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _stem(s: str) -> str:
    """Crude stem so spoken variants match: coding/code -> cod, trading/trade -> trad."""
    for suffix in ("ing", "er", "e", "s"):
        if s.endswith(suffix) and len(s) - len(suffix) >= 3:
            return s[: -len(suffix)]
    return s


class ProfileManager:
    def __init__(self, profiles: dict[str, Profile], default: str):
        if default not in profiles:
            raise ValueError(f"default profile '{default}' is not defined")
        self.profiles = profiles
        self.active = profiles[default]
        self._suggested: set[str] = set()

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> ProfileManager:
        raw = cfg.get("profiles") or {}
        profiles = {n: Profile.from_dict(n, d) for n, d in raw.items()}
        if not profiles:
            profiles["default"] = Profile(name="default")
        return cls(profiles, cfg.get("app", {}).get("profile") or next(iter(profiles)))

    def find(self, spoken: str) -> Profile | None:
        """Profile by spoken name ("trading", "coding", "code" -> coding)."""
        key = _norm(spoken)
        if not key:
            return None
        for p in self.profiles.values():
            n = _norm(p.name)
            if key == n or _stem(key) == _stem(n):
                return p
        return None

    def match_switch(self, text: str) -> Profile | None:
        """A spoken request to switch profile, e.g. "switch to trading mode"."""
        m = _SWITCH.search(text or "")
        return self.find(m.group(1)) if m else None

    def select(self, name: str) -> Profile:
        self.active = self.profiles[name]
        return self.active

    def suggest(self, app: str, title: str = "") -> Profile | None:
        """A profile the screen suggests, once per profile, if it isn't active already."""
        app_l, title_l = app.lower(), title.lower()
        for p in self.profiles.values():
            if p is self.active or p.name in self._suggested:
                continue
            # Exact app name, or a distinctive word (5+ chars) in the window title
            # (a site like TradingView runs inside a browser).
            if any(
                w.lower() == app_l or (len(w) >= 5 and w.lower() in title_l) for w in p.match_apps
            ):
                self._suggested.add(p.name)
                return p
        return None

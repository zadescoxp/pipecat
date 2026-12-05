"""Structured answer formats a profile can require from the thinker.

The thinker writes the full structured answer (shown in the UI task log); its first
sentence is a plain summary the talker reads out in one or two sentences.
"""

from __future__ import annotations

FORMATS: dict[str, str] = {
    "freeform": "Answer directly and completely.",
    "task_report": (
        "Format the answer as a task report with these sections: Done (what you did or "
        "found), Changes (files/items changed or proposed, with exact code for proposed "
        "edits), Check next."
    ),
    "analysis": (
        "Format the answer with these sections: Context (what was looked at), Evidence "
        "(data from tools, with sources), Interpretation / scenarios, What would change "
        "this view, Open questions. Exact numbers must come from tool data, never guessed "
        "or read off the screen; if a value only comes from the screen, say it may be "
        "approximate."
    ),
}

SECTIONS: dict[str, list[str]] = {
    "task_report": ["Done", "Changes", "Check next"],
    "analysis": [
        "Context",
        "Evidence",
        "Interpretation",
        "What would change this view",
        "Open questions",
    ],
}


def format_instruction(name: str) -> str:
    return FORMATS.get(name, FORMATS["freeform"])


def missing_sections(name: str, answer: str) -> list[str]:
    """Sections a structured answer should have but doesn't (case-insensitive)."""
    low = answer.lower()
    return [s for s in SECTIONS.get(name, []) if s.lower() not in low]

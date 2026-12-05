"""Talker tools: hand work to the thinker, cancel it.

The talker (a small fast model) never does real work itself. When the user asks for
something that needs editing, running, research or live data it calls delegate_task,
says a short acknowledgement and keeps talking. Cancelling is also matched
deterministically on the transcript, so "cancel that" works even if the model misses it.
"""

from __future__ import annotations

import re

DELEGATE_TASK = {
    "type": "function",
    "function": {
        "name": "delegate_task",
        "description": (
            "Hand real work to a background agent: editing or writing code, running tests "
            "or scripts, research, multi-step analysis, looking up live data or files. "
            "Not for chit-chat or simple questions you can answer yourself."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": "Clear, self-contained description of the work to do",
                }
            },
            "required": ["instruction"],
        },
    },
}

CANCEL_TASK = {
    "type": "function",
    "function": {
        "name": "cancel_task",
        "description": "Cancel the running background task when the user asks to stop it.",
        "parameters": {"type": "object", "properties": {}},
    },
}

TALKER_TOOLS = [DELEGATE_TASK, CANCEL_TASK]

DELEGATION_PROMPT = """
Background agent:
- You can't edit files, run code, browse or look things up yourself. For any of that
  (fixing or writing code, running tests, scripts, research, analysis, live data or
  file contents) call delegate_task. Say a very short acknowledgement first ("On it."),
  then write the tool call in the same reply: saying you'll do it without the call does
  nothing. Then keep talking normally; results come back later.
- The instruction is the user's request in their own words. Keep their terms and
  abbreviations exactly as said ("dfs" stays "dfs"); never swap in a topic from the
  screen. Don't restate the task in the acknowledgement either.
- Files, code and data the user mentions can be read by the background agent even if
  they aren't in the screen text: delegate instead of saying you can't see them.
- The background agent is far more capable than you. Questions that need real
  analysis, research, current news, data or code go to it; don't answer them yourself.
- For chit-chat and simple questions you already know, just answer.
- A message starting with "[task" or "[tool result]" is a background update, not the
  user speaking. Tell the user the outcome in one or two short spoken sentences. Never
  call a tool in reply to it.
- If a task failed, say so plainly and don't start it again unless the user asks.
- If the user says no, stop or "don't do anything", don't start any task.
- Other tools you may have are quick lookups: use them for facts the user asks about.
Examples:
User: Fix the bug in utils.py.
Assistant: On it, fixing utils.py.
<tool_call>
<function=delegate_task>
<parameter=instruction>
Fix the bug in utils.py
</parameter>
</function>
</tool_call>
User: Can you look at config.py and tell me what it does?
Assistant: Sure, reading it now.
<tool_call>
<function=delegate_task>
<parameter=instruction>
Read config.py and explain what it does
</parameter>
</function>
</tool_call>
User: Okay so write a bfs in go.
Assistant: On it.
<tool_call>
<function=delegate_task>
<parameter=instruction>
Write a bfs in go
</parameter>
</function>
</tool_call>
User: What's two plus two?
Assistant: Four.
"""

_CANCEL = re.compile(
    r"\b(cancel|abort)\b|\b(stop|kill|forget)\b.{0,20}\b(task|job|agent|working on|that task)\b",
    re.I,
)


def is_cancel_request(text: str) -> bool:
    return bool(_CANCEL.search(text or ""))

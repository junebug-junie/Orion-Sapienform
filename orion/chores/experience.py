"""One chore moment Orion can look back on.

The words are written by code. They are not Orion's voice. The sky and the
letter read the row; they do not need a second letter.
"""

from __future__ import annotations

from typing import Any, Optional

VERDICTS = ("offered", "refused", "taken", "review", "blocked", "done")
SUBJECT_REF = "orion:chores"
EVENT_PREFIX = "chore:"


def event_id(day: str, issue: int, verdict: str) -> str:
    return f"{EVENT_PREFIX}{source_ref(day, issue, verdict)}"


def source_ref(day: str, issue: int, verdict: str) -> str:
    return f"{day}:{int(issue)}:{verdict}"


def label(verdict: str, issue: int) -> str:
    return f"{verdict} issue #{int(issue)}"


def payload(*, issue: int, verdict: str, day: str, act_id: Optional[str] = None,
            pr_url: Optional[str] = None) -> dict[str, Any]:
    return {
        "issue": int(issue),
        "verdict": verdict,
        "act_id": act_id,
        "pr_url": pr_url,
        "day": day,
    }

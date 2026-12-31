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
            pr_url: Optional[str] = None, merged_at: Optional[str] = None,
            noticed_at: Optional[str] = None, concern_id: Optional[str] = None,
            seated: Optional[bool] = None) -> dict[str, Any]:
    """The stored body. A done row also keeps GitHub's merge time and when Hub saw it.

    An offered row also keeps Prime's concern id and whether that concern held a slot when
    Prime sent the row. seated False means it was waiting. A later seat opens a grammar act on
    ``prime_concern:<concern_id>`` unless the self-monitor gate refuses the bet. The row itself
    is not rewritten.

    occurred_at is the merge. noticed_at is the board read that wrote the row,
    so a merge seen hours later says so in the row itself.
    """
    body: dict[str, Any] = {
        "issue": int(issue),
        "verdict": verdict,
        "act_id": act_id,
        "pr_url": pr_url,
        "day": day,
    }
    if merged_at:
        body["merged_at"] = str(merged_at)[:40]
    if noticed_at:
        body["noticed_at"] = str(noticed_at)[:40]
    if verdict == "offered":
        if concern_id:
            cid = str(concern_id).strip()
            if cid:
                body["concern_id"] = cid[:64]
        if seated is not None:
            body["seated"] = bool(seated)
    return body

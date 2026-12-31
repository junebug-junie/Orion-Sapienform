"""What Orion changed their mind about that day, for the daily letter (WAY_ROUND_IN_LETTER_ENABLED, Hub's switch).

Contract: docs/superpowers/plans/2026-12-31-way-round-build.md, part 6d. Read once, when the day is gathered, and rendered from the
material: same material, same bytes. Only a change whose row holds the old words, and never an untested belief
(orion/curiosity/mind_change.py). Held out of the "Who am I now?" sitting while issue #5679 is open.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from orion.curiosity.mind_change import TOLD_CHANGES_SQL, change_text
from orion.schemas.orion_day import MindChangeDayItemV1, MindChangesDayV1

# Not "what I changed": a row can be by an unknown hand.
CHANGES_HEADING = "## What changed in my beliefs, findings and concepts"
CHANGES_SHOWN = 12
SENTENCE_CHARS = 400


def _no_marks(text: str) -> str:
    """Square brackets are how a letter names a record: words from the graph may not plant one."""
    return text.replace("[", "(").replace("]", ")")


async def gather_mind_changes(conn: Any, start: datetime, end: datetime) -> MindChangesDayV1 | None:
    rows = await conn.fetch(TOLD_CHANGES_SQL, start, end)
    if not rows:
        return None
    return MindChangesDayV1(
        items=[MindChangeDayItemV1(change_id=r["change_id"], at=r["created_at"], text=_no_marks(change_text(r, limit=SENTENCE_CHARS)))
               for r in rows[-CHANGES_SHOWN:]],
        left_out=max(0, len(rows) - CHANGES_SHOWN),
    )


def changes_section(day: MindChangesDayV1 | None) -> str:
    if day is None:
        return ""
    lines = [CHANGES_HEADING, *(f"- {i.text}" for i in day.items)]
    if day.left_out:
        lines.append(f"- {day.left_out} more, earlier in the day, are not shown here.")
    return "\n".join(lines)


def strip_changes_section_for_self_now(letter_md: str) -> str:
    """The letter without that section, for "Who am I now?". A letter without it comes back as it is."""
    if CHANGES_HEADING not in letter_md:
        return letter_md
    out: list[str] = []
    skipping = False
    for line in letter_md.splitlines():
        if line.startswith("## "):
            skipping = line.strip().startswith(CHANGES_HEADING)
        if not skipping:
            out.append(line)
    return "\n".join(out)

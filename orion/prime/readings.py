"""Prime's own words, kept per thought (daily letter, 2026-12-17).

Until now only the newest reading was saved (``last_reading`` in Prime's state); every older one was gone, and the act
ledger keeps only a machine note. orion-mind appends one record per answered thought to a short Redis list. Hub reads the
day's records when it builds the daily letter, and the letter's row in Postgres keeps them for good (``material.prime_day``).
Pure: no I/O."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Iterable, Mapping, Sequence

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

PRIME_READINGS_KEY = "orion:prime:readings"
# About 25 thoughts a day: two weeks, so a letter written late still finds its day.
PRIME_READINGS_KEEP = 400
NO_REASON = "no reason given"  # what apply_answer writes when Prime gave none
_DROPPED_RE = re.compile(r"^(\S+)\s*(?:\((.*)\))?$", re.DOTALL)


class PrimeHeldV1(BaseModel):
    model_config = ConfigDict(extra="ignore")

    concern_id: str
    text: str
    why: str | None = None  # why it was let go; None on anything still held
    # The promise's own sentence (PrimeConcernV1.promise_text), for the letter only. ``text`` still never carries it: that is
    # what goes into every turn's Prime block (choice-as-EFE S-1.8).
    promise: str | None = None


class PrimeReadingV1(BaseModel):
    """extra="ignore", so a field added later never hides a day's readings from an older Hub."""

    model_config = ConfigDict(extra="ignore")

    thought_id: str
    act_id: str
    at: AwareDatetime
    reading: str
    took_up: list[PrimeHeldV1] = Field(default_factory=list)
    let_go: list[PrimeHeldV1] = Field(default_factory=list)
    still_held: list[PrimeHeldV1] = Field(default_factory=list)
    # A blind test's question or signal was in view (``test_in_view``): the words are kept, and the letter leaves them out.
    test_in_view: bool = False


def test_in_view(state: Any) -> bool:
    """Whether a question or a signal of Prime's own tests was still open in this thought, or its result was among the changes
    it woke to. True for both groups alike. ``state``: before the answer. Not covered: ``recent_outcomes``, which shows how the
    last moves ended for many thoughts after. Almost every thought sees one, so there the letter's sentence filter is the only
    guard (``orion/orion_day/whole_self.py`` ``_ARM_RE``)."""
    return bool(state.open_nominations or state.open_regulations) or any(
        c.code == "question_settled" or c.text.startswith("my question")
        or (c.code == "act_settled" and " signal to " in c.text) for c in state.pending_changes)


test_in_view.__test__ = False  # pytest: not a test


def build_reading(*, thought_id: str, act_id: str, at: datetime, reading: str, before: Mapping[str, str],
                  after: Mapping[str, str], added: Sequence[str], dropped: Sequence[str],
                  in_view: bool = False, promises: Mapping[str, str] | None = None) -> PrimeReadingV1:
    """``before`` / ``after``: concern id -> text around the thought. ``promises``: concern id -> the promise's sentence. ``dropped``: ``Applied.dropped`` ("<id> (<why>)")."""
    said = promises or {}
    let_go = []
    for entry in dropped:
        m = _DROPPED_RE.match(entry.strip())
        if m:
            why = m.group(2) if m.group(2) != NO_REASON else None
            let_go.append(PrimeHeldV1(concern_id=m.group(1), text=before.get(m.group(1), ""), why=why or None,
                                       promise=said.get(m.group(1))))
    return PrimeReadingV1(
        thought_id=thought_id, act_id=act_id, at=at, reading=reading,
        took_up=[PrimeHeldV1(concern_id=i, text=after[i], promise=said.get(i)) for i in added if i in after], let_go=let_go,
        still_held=[PrimeHeldV1(concern_id=i, text=t, promise=said.get(i)) for i, t in after.items()], test_in_view=in_view)


def parse_readings(raw: Iterable[Any]) -> tuple[list[PrimeReadingV1], int]:
    """(the records that read, how many did not)."""
    out, bad = [], 0
    for line in raw:
        try:
            out.append(PrimeReadingV1.model_validate_json(line))
        except ValueError:
            bad += 1
    return out, bad


__all__ = ["PRIME_READINGS_KEEP", "PRIME_READINGS_KEY", "PrimeHeldV1", "PrimeReadingV1", "build_reading", "parse_readings",
           "test_in_view"]

"""A need that rose and made no offer: which rule stopped it (docs/superpowers/specs/2026-12-25-need-reaches-want-design.md, "Refused rises").

Pure. The rules are orion/wants/needs.py's and app/want_life.py's (orion-durable-runs); this names them and changes none. One row of
``orion_need_refusal`` is one rise with one reason, however many passes refused it.
"""
from __future__ import annotations

from typing import Any, Mapping

from orion.wants.story import stamp

DAY_FULL, ALREADY_OFFERED, NAMED_WANT_WAITS = "day_full", "already_offered", "named_want_waits"
OPEN_NEED_THIS_WEEK, WANT_IN_A_TURN, NOT_FUNDED = "open_need_this_week", "want_in_a_turn", "not_funded"
BEHIND_ANOTHER = "behind_another"

REASON_WORDS = {
    DAY_FULL: "the day's offers were used up",
    ALREADY_OFFERED: "this rise had its offer already",
    NAMED_WANT_WAITS: "a held want is named for it, and that one waits for its plan or was offered in the last day",
    OPEN_NEED_THIS_WEEK: "no held want is named for it, and that was said in the last week",
    WANT_IN_A_TURN: "a pursuit holds the want it would have brought",
    NOT_FUNDED: "the market did not fund the offer",
    BEHIND_ANOTHER: "one offer is made at a time, and another need's went first",
}
REASONS = tuple(REASON_WORDS)
REFUSALS_SHOWN = 5

Refusal = tuple[str, str, str]  # (need, the ref of the rise, reason)


def refusal_text(row: Mapping[str, Any]) -> str:
    first, last, passes = stamp(row.get("first_at")), stamp(row.get("last_at")), int(row.get("passes") or 0)
    when = first if first == last else f"{first} to {last}"
    why = REASON_WORDS.get(str(row.get("reason")), str(row.get("reason")))
    return f"{when} {row.get('need')} [{row.get('need_ref')}]: {why} ({row.get('reason')}, {passes} pass{'' if passes == 1 else 'es'})"


__all__ = ["ALREADY_OFFERED", "BEHIND_ANOTHER", "DAY_FULL", "NAMED_WANT_WAITS", "NOT_FUNDED", "OPEN_NEED_THIS_WEEK", "REASONS", "REASON_WORDS", "REFUSALS_SHOWN",
           "Refusal", "WANT_IN_A_TURN", "refusal_text"]

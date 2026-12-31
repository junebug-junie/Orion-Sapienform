"""One feeling: Orion's arousal has stayed at a level for longer than is usual for them. Pure, plus one read-only statement.

Design: docs/superpowers/specs/2026-12-24-feeling-joined-design.md (mind design step 6). It uses one sensor, the arousal
reading, and says how long a level has lasted. The good-to-bad axis Juniper approved on 2026-12-21 is another mechanism
(docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md); nothing here reads or writes it, and no emotion is named.
Two things read this one, each behind its own switch, both off:

* Attention (``apply_to_ranking``): while a ``strained`` or ``engaged`` spell is past its usual length, a source that is only
  "high" for itself does not get in. One that is "unusual" does. It only holds back; it never lets more in. Juniper's chat,
  alarms, a game Orion chose to watch, and a camera with a floor of its own are never held.
* Understanding (``shift_words``): the stored event that opened the spell says how it compares with Orion's own earlier ones.
  The words are about the spell. Whether another claim is true is never asked of this module.

"Usual" is the 90th percentile of the closed spells at the same level that started in the 30 days before this one. A spell cut by
an outage is not one of them, because its end was not seen. Fewer than 20: no feeling, and the reason says so. The line does not move while a spell lasts, so what was said of it stays true.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, Optional, Sequence

HISTORY = timedelta(days=30)
# Read further back than HISTORY, so the oldest spell that counts has its true start in the rows.
READ_BACK = timedelta(days=45)
MIN_SPELLS = 20
USUAL_QUANTILE = 0.9
LEVELS = frozenset({"idle", "engaged", "strained"})
ATTENTION_LEVELS = frozenset({"engaged", "strained"})
AROUSAL_KIND = "arousal_transition"

# For orion-durable-runs, which owns the table (psycopg style). SPELL_ROWS_SQL_NAMED is the same statement for SQLAlchemy's
# text(), through the view that every other service reads.
SPELL_ROWS_SQL = """
SELECT event_id, occurred_at, payload_json->>'to' AS level,
  coalesce(payload_json->'reading'->'reasons' @> '["prev_dropped:gap"]', false) AS after_gap
FROM temporal_self_event
WHERE source_kind = 'arousal_transition' AND occurred_at > %(since)s AND occurred_at <= %(until)s
ORDER BY occurred_at, event_id
"""
SPELL_ROWS_SQL_NAMED = """
SELECT event_id, occurred_at, payload_json->>'to' AS level,
  coalesce(payload_json->'reading'->'reasons' @> '["prev_dropped:gap"]', false) AS after_gap
FROM orion_scope.temporal_self_event
WHERE source_kind = 'arousal_transition' AND occurred_at > :since AND occurred_at <= :until
ORDER BY occurred_at, event_id
"""


@dataclass(frozen=True)
class Spell:
    level: str
    since: datetime
    until: Optional[datetime]  # None: it had not ended in the rows
    event_id: str  # the stored event that opened it
    cut: bool = False  # the readings stopped while it lasted, so ``until`` is when they came back and not its end


@dataclass(frozen=True)
class Shift:
    """A spell with the length that is usual for its level. It is a feeling from ``crosses_at`` until the spell ends."""

    spell: Spell
    usual_sec: float
    earlier_spells: int

    @property
    def crosses_at(self) -> datetime:
        return self.spell.since + timedelta(seconds=self.usual_sec)

    def crossed_by(self, at: datetime) -> bool:
        """A spell that was cut never counts: nobody saw whether it was still going at its line."""
        return self.crosses_at <= at and not self.spell.cut and (self.spell.until is None or self.spell.until > self.crosses_at)


@dataclass(frozen=True)
class FeelingNow:
    """What the attention contest gets. ``shift`` None: nothing is held back, and ``why`` says why."""

    shift: Optional[Shift]
    why: str


def spells(rows: Iterable[Mapping[str, Any]]) -> list[Spell]:
    """Rows oldest first. An ``:at:`` row says a spell goes on, so it starts nothing. Every other row starts a new one, also at the
    level of the last: that is written when the readings come back after an outage. ``unknown`` ends a spell and is none itself."""
    out: list[Spell] = []
    for row in rows:
        event_id, level, at = str(row["event_id"]), str(row["level"] or ""), row["occurred_at"]
        if ":at:" in event_id:
            continue
        if out and out[-1].until is None:
            out[-1] = replace(out[-1], until=at, cut=bool(row.get("after_gap")) or level == out[-1].level)
        if level in LEVELS:
            out.append(Spell(level, at, None, event_id))
    return out


def shift_of(spell: Spell, known: Sequence[Spell]) -> tuple[Optional[Shift], str]:
    """(the spell with its usual length, "") or (None, why there is none)."""
    earlier = sorted((s.until - s.since).total_seconds() for s in known
                     if s.level == spell.level and s.until is not None and not s.cut and s.until <= spell.since
                     and s.since >= spell.since - HISTORY)
    if len(earlier) < MIN_SPELLS:
        return None, f"{len(earlier)} earlier {spell.level} spells in 30 days, {MIN_SPELLS} needed"
    return Shift(spell, earlier[math.ceil(USUAL_QUANTILE * len(earlier)) - 1], len(earlier)), ""


def feeling_now(rows: Iterable[Mapping[str, Any]], *, live_level: Optional[str], now: datetime) -> FeelingNow:
    """``live_level``: the level of the fresh reading, None when it could not be read. The rows alone are not enough: after an
    outage the last one would look like a spell that never ends."""
    if live_level is None:
        return FeelingNow(None, "the arousal reading is not known")
    known = spells(rows)
    if not known or known[-1].until is not None or known[-1].level != live_level:
        return FeelingNow(None, f"no stored start for the {live_level} spell")
    shift, why = shift_of(known[-1], known)
    if shift is None:
        return FeelingNow(None, why)
    if not shift.crossed_by(now):
        return FeelingNow(None, f"{live_level} for no longer than usual")
    return FeelingNow(shift, f"{live_level} for longer than usual")


# --- to Attention -------------------------------------------------------------------------------------------------------------


def held_back(source_id: str, band: str, hunger: Optional[float]) -> bool:
    """While a strained or engaged feeling lasts: may this source, let in otherwise, not win? The replay in
    scripts/analysis/mind_reactions_and_feeling.py asks this same function."""
    from orion.prediction.alarm_nodes import is_alarm_node
    from orion.schemas.attention_candidate import ATTENTION_MIN_BAND_BY_NODE_ID, WORLD_CHAT_SOURCE_ID

    # A source with a floor of its own is let in by its middle rank, because its strict band can not reach "unusual".
    return not (band == "unusual" or hunger is not None or source_id == WORLD_CHAT_SOURCE_ID or is_alarm_node(source_id)
                or source_id in ATTENTION_MIN_BAND_BY_NODE_ID)


def apply_to_ranking(ranking: Any, feeling: FeelingNow) -> dict[str, Any]:
    """Holds sources back in ``ranking`` (orion.attention.world_first.WorldFirstRanking) and returns what to trace.

    ``winner_without`` is the winner this same tick would have had. It is the removal check: over many ticks, if it is always
    the winner, this feeling changes nothing and goes."""
    before = ranking.winner.candidate.source_id if ranking.winner else None
    shift = feeling.shift
    if shift is None or shift.spell.level not in ATTENTION_LEVELS:
        why = feeling.why if shift is None else f"{feeling.why}, which holds nothing back"
        return {"on": False, "why": why, "winner_without": before, "held": []}

    held = [v for v in ranking.eligible if held_back(v.candidate.source_id, v.band, v.candidate.hunger)]
    ranking.eligible[:] = [v for v in ranking.eligible if v not in held]
    ranking.ineligible.extend(
        replace(v, eligible=False, reason=f"held back: {feeling.why}, and this is only {v.band} for itself") for v in held)
    return {"on": True, "why": feeling.why, "level": shift.spell.level, "event_id": shift.spell.event_id,
            "usual_sec": round(shift.usual_sec, 1), "winner_without": before, "held": [v.candidate.source_id for v in held]}


# --- to Understanding ---------------------------------------------------------------------------------------------------------


def _length(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes} min" if minutes < 120 else f"{seconds / 3600:.1f} h"


def shift_words(shift: Shift) -> str:
    """Fixed when the spell crosses its line. With ``arousal transition: strained | `` before it, it fits a citation's label (280
    characters), and ``said_in_labels`` reads it back from there."""
    return (f"{shift.spell.level} went on for more than {_length(shift.usual_sec)}; nine in ten of the {shift.earlier_spells} "
            f"earlier {shift.spell.level} spells in the 30 days before had ended by then")


def shifts_by_event(rows: Iterable[Mapping[str, Any]], *, now: datetime) -> dict[str, Shift]:
    """The opening event of every spell that is, or was, a feeling by ``now``."""
    known = spells(rows)
    found = ((s, shift_of(s, known)[0]) for s in known)
    return {s.event_id: shift for s, shift in found if shift is not None and shift.crossed_by(now)}


def crossed_between(shifts: Iterable[Shift], since: datetime, until: datetime) -> list[Shift]:
    """The ones that crossed their line in the window, the oldest first."""
    return sorted((s for s in shifts if since < s.crosses_at <= until), key=lambda s: s.crosses_at)


def understanding_arm(trigger_ref: str) -> str:
    """``shown`` or ``held_back``, half each. Made from the trigger, which every version and miss stores, so the comparison can
    be read later without a column of its own."""
    return "held_back" if hashlib.sha256(f"feeling-to-understanding|{trigger_ref}".encode()).digest()[0] % 2 else "shown"


def said_in_labels(claims: Iterable[Any]) -> dict[str, str]:
    """event_id -> the shift words a stored claim was judged with. They are in its citation's label, and only there: whether a
    spell is a feeling depends on when one asks, and a held-back run was never told. So nobody works them out a second time."""
    out: dict[str, str] = {}
    for claim in claims:
        for cite in claim.citations:
            words = (cite.label or "").partition(" | ")[2] if cite.source_kind == AROUSAL_KIND else ""
            if words:
                out[cite.event_id] = words
    return out


def with_words(bodies: Mapping[str, Mapping[str, Any]], words: Mapping[str, str]) -> dict[str, Mapping[str, Any]]:
    """An arousal event has no other body (orion/understanding/evidence.py)."""
    return {**bodies, **{event_id: {"shift": said} for event_id, said in words.items()}}


__all__ = ["AROUSAL_KIND", "ATTENTION_LEVELS", "FeelingNow", "HISTORY", "MIN_SPELLS", "READ_BACK", "SPELL_ROWS_SQL", "SPELL_ROWS_SQL_NAMED",
           "Shift", "Spell", "apply_to_ranking", "crossed_between", "feeling_now", "held_back", "said_in_labels", "shift_of", "shift_words",
           "shifts_by_event", "spells", "understanding_arm", "with_words"]

"""Orion's claims as lines a reader can show: what each one expects, by when, and how its guesses went. Pure: no database, no clock.

Design: docs/superpowers/specs/2026-12-24-expecting-loop-design.md, part 5 "Reach Prime". The picture's own text (orion/understanding/picture.py)
gives the claims and the guesses, and puts what it gets back behind each claim.

A claim is a mapping with claim_id and claim_text, and may have expects, expect_by and ends_when (a claim stored before 2026-12-25 has
none). A guess is one row of mind_expectation, with its result joined when it has one: root_claim_ids, usual_n, weight, result, item_text,
word, orion_can_cause, settled_at, event_id. Only guesses made with the picture belong here."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.expecting.misses import expected, set_aside
from orion.expecting.score import RECORD_LOST, counts_for_record, record

# How a record reads in words. Set by hand, for words only: nothing is decided by them.
CLEARLY, SLIGHTLY = 1.0, 0.1


@dataclass(frozen=True)
class Tally:
    """One claim's guesses. Counted: settled, on a usual rate that rests on enough cases, and not "as usual"."""

    counted: int = 0
    better: int = 0  # did better than the usual rate: what the claim made more likely, happened
    record: float = 0.0
    thin: int = 0  # settled, and not counted because the usual rate rests on too few cases
    unknown: int = 0
    waiting: int = 0
    can_cause: int = 0  # of the counted ones, how many Orion can bring about
    last_miss: Optional[Mapping[str, Any]] = None


@dataclass(frozen=True)
class ViewLine:
    text: str
    claim_id: str
    notes: str = ""  # the same line without the claim: orion/understanding/picture.py puts it behind its own words for the claim
    refs: tuple[str, ...] = ()  # event ids that stand in the text as [experience:<id>], so a reader can cite them


def _when(value: Any) -> Optional[datetime]:
    if value is None or isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def tally(root_claim_id: str, guesses: Iterable[Mapping[str, Any]], answers: Iterable[Mapping[str, Any]] = ()) -> Tally:
    """``answers``: rows of understanding_miss_answer. A miss they take off the record is not counted here either."""
    mine = [g for g in guesses if root_claim_id in (g.get("root_claim_ids") or ())]
    settled = [g for g in mine if g.get("weight") is not None and g["weight"] != 0]
    fair = [g for g in settled if counts_for_record(int(g["usual_n"]), g["weight"])]
    aside = set_aside(fair, answers) if answers else set()
    counted = [g for g in fair if (g["expectation_id"], root_claim_id) not in aside] if aside else fair
    misses = [g for g in counted if g["weight"] < 0]
    return Tally(
        counted=len(counted), better=len(counted) - len(misses), record=record(float(g["weight"]) for g in counted),
        thin=len(settled) - len(fair), unknown=sum(g.get("result") == "unknown" for g in mine),
        waiting=sum(g.get("result") is None for g in mine), can_cause=sum(bool(g.get("orion_can_cause")) for g in counted),
        last_miss=max(misses, key=lambda g: _when(g["settled_at"]), default=None))


def record_words(t: Tally) -> str:
    """"expected 4 things, 3 came true, slightly better than usual". The usual is what the usual rate alone would have said."""
    if not t.counted:
        parts = ["nothing it expected has been checked yet"]
    else:
        how = ("no better than usual" if abs(t.record) < SLIGHTLY else
               f"{'clearly' if abs(t.record) >= CLEARLY else 'slightly'} {'better' if t.record > 0 else 'worse'} than usual")
        if t.record <= RECORD_LOST:
            how = "far worse than usual"
        parts = [f"expected {t.counted} thing{'s' if t.counted != 1 else ''}, {t.better or 'none'} came true, {how}"]
        if t.can_cause:
            parts.append(f"{t.can_cause} of them you can bring about yourself")
    if t.waiting:
        parts.append(f"{t.waiting} still open")
    if t.thin:
        parts.append(f"{t.thin} not counted, too few earlier cases to know what is usual")
    if t.unknown:
        parts.append(f"{t.unknown} could not be seen")
    return "; ".join(parts)


def _span(seconds: float) -> str:
    minutes = max(1, int(seconds // 60))
    return f"{minutes} min" if minutes < 120 else f"{minutes // 60} h" if minutes < 48 * 60 else f"{minutes // 1440} days"


def expects_words(claim: Mapping[str, Any], now: datetime) -> str:
    """What the claim expects and by when, or "" when it says nothing about the time ahead."""
    expects = " ".join(str(claim.get("expects") or "").split())
    if not expects:
        return ""
    by = _when(claim.get("expect_by"))
    if by is None:
        return f'expects: "{expects}"'
    left = (by - now).total_seconds()
    return f'expects: "{expects}", ' + (f"by {by.astimezone(timezone.utc):%b %d %H:%M}Z (in {_span(left)})" if left > 0 else
                                       f"and its time was up {_span(-left)} ago")


def miss_words(guess: Mapping[str, Any], cause: str = "") -> str:
    what = "it happened" if guess["result"] == "happened" else "it did not happen"
    cite = f" [experience:{guess['event_id']}]" if guess.get("event_id") else ""
    return f"last wrong about {expected(' '.join(str(guess['item_text']).split()), guess['word'])}, and {what}{cite}" + (f" ({cause})" if cause else "")


def claim_line(claim: Mapping[str, Any], t: Tally, *, now: datetime, cause: str = "") -> ViewLine:
    parts = [f"- {' '.join(str(claim['claim_text']).split())}"]
    if ahead := expects_words(claim, now):
        parts.append(ahead)
    if ends := " ".join(str(claim.get("ends_when") or "").split()):
        parts.append(f'ends when: "{ends}"')
    parts.append(record_words(t))
    refs: tuple[str, ...] = ()
    if t.last_miss is not None:
        parts.append(miss_words(t.last_miss, cause))
        refs = (str(t.last_miss["event_id"]),) if t.last_miss.get("event_id") else ()
    return ViewLine(" | ".join(parts), str(claim["claim_id"]), " | ".join(parts[1:]), refs)


def soonest(claims: Iterable[Mapping[str, Any]], now: datetime, limit: int) -> list[Mapping[str, Any]]:
    """The claims whose time comes first, for a reader with little room. One that expects nothing, or whose time is up, is left out."""
    ahead = [c for c in claims if c.get("expects") and (by := _when(c.get("expect_by"))) is not None and by > now]
    return sorted(ahead, key=lambda c: (_when(c["expect_by"]), str(c["claim_id"])))[:max(0, limit)]


def picture_lines(claims: Sequence[Mapping[str, Any]], guesses: Sequence[Mapping[str, Any]], *, now: datetime,
                  roots: Optional[Mapping[str, str]] = None, causes: Optional[Mapping[str, str]] = None,
                  answers: Sequence[Mapping[str, Any]] = ()) -> list[ViewLine]:
    """One line for each claim, in the order given. ``roots``: claim id -> the first claim with those exact words, whose record it has
    (none given: itself). ``causes``: a guess's family -> what is known of why (orion/expecting/unexplained.py why_words)."""
    out = []
    for claim in claims:
        t = tally((roots or {}).get(claim["claim_id"], claim["claim_id"]), guesses, answers)
        cause = (causes or {}).get(str(t.last_miss.get("family") or ""), "") if t.last_miss is not None else ""
        out.append(claim_line(claim, t, now=now, cause=cause))
    return out

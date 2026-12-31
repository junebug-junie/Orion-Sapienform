"""When a need of Orion's reaches for one of their wants (design docs/superpowers/specs/2026-12-25-need-reaches-want-design.md).

Pure: rows in, decisions out. No database, no clock of its own, no model. The loop is services/orion-durable-runs/app/want_life.py.

A need is what orion/prime/hunger.py says it is: its rules are imported and there is no second definition here. When one passes the bar
that wakes Prime, ``due_reach`` says what to offer: one held want that Orion named for that need, or, when no held want is named for it,
the open need itself. Code never guesses what a want is for. ``judge_rises`` also says which rises a rule refused, and which rule.

One row of ``orion_need_reach`` is one offer. ``gone_quiet`` says which needs stopped rising since; that is a time beside the offer, and
nothing here or anywhere else reads it as an effect of what Orion did.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.prime.hunger import (REF_CAP, THRESHOLD, connection_needs, learning_drive, learning_needs, surprise_needs)
from orion.prime.wants import FOR_A_NEED, NEED_FAMILY, NEED_OFFERS_A_DAY, need_offer_ref, rise_ref
from orion.schemas.orion_want import WANT_NEEDS, need_reach_id
from orion.schemas.temporal_self import HUNGER_SURPRISES_CAP
from orion.wants import offers as wo
from orion.wants.refusals import ALREADY_OFFERED, BEHIND_ANOTHER, DAY_FULL, NAMED_WANT_WAITS, OPEN_NEED_THIS_WEEK, Refusal
from orion.wants.story import HeldWant, as_time, stamp

PRODUCER = "orion-durable-runs.need_reach"
OPEN_NEED_EVERY = timedelta(days=7)  # for each need: that no want is for it is said once a week, not at every rise
WANT_EVERY = wo.OFFER_LIFE  # a want is brought by a need at most once in this time, whatever else offered it
LINE_CHARS = 300
OPEN_WORDS = "no want you hold is for this"
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
# What the frame's own line says after the fact itself: her last message, the id to cite, the note on the models.
_AFTER_THE_FACT = re.compile(r"(?: Her last message: .*|, with the same models on both sides \[[^\]]*\]| \[experience:[^\]]*\])$", re.S)

Risen = tuple[str, str, str, float]  # (need, need_ref, line, drive)


def risen(inputs: Optional[Mapping[str, Any]], learning: Optional[Mapping[str, Any]], now: datetime) -> list[Risen]:
    """The needs at or over the bar that wakes Prime, strongest first. ``inputs``: the body of GET /temporal-self/hunger; ``learning``: GET
    /learning-progress. None is unread, and gives no need. A sentinel's change counts when orion-durable-runs lets it (its body says so)."""
    found = dict(inputs) if inputs is not None else None
    rows = [*connection_needs(found, now), *surprise_needs(found, sentinel_road=True),
            *learning_needs(dict(learning) if learning is not None else None)]
    out = [(str(r[0]), str(r[3])[:REF_CAP], _AFTER_THE_FACT.sub("", " ".join(str(r[2]).split()))[:LINE_CHARS], float(r[1]))
           for r in rows if r[1] >= THRESHOLD]
    return sorted(out, key=lambda n: (-n[3], n[0], n[1]))


def gone_quiet(reaches: Iterable[Mapping[str, Any]], inputs: Optional[Mapping[str, Any]], learning: Optional[Mapping[str, Any]],
               now: datetime) -> list[str]:
    """The reach ids whose need no longer rises, by what was read this pass. What could not be read, or not judged, is unknown and stays
    as it was."""
    up = {(need, ref) for need, ref, _line, _drive in risen(inputs, learning, now)}
    return [str(r["reach_id"]) for r in reaches
            if r.get("quiet_at") is None and _is_quiet(str(r["need"]), str(r["need_ref"]).split("#", 1)[0], up, inputs, learning, now)]


def _is_quiet(need: str, ref: str, up: set[tuple[str, str]], inputs: Optional[Mapping[str, Any]],
              learning: Optional[Mapping[str, Any]], now: datetime) -> bool:
    if (need, ref) in up:
        return False
    if need == "learning":
        series = next((s for s in (learning or {}).get("series") or [] if ref.rsplit(":", 1)[0] == f"learning:{s.get('series_id')}"), None)
        return series is not None and (series.get("direction") == "flat" or learning_drive(series.get("direction"), series.get("p_value")) > 0)
    if inputs is None:
        return False
    if need == "surprise":
        # The read holds only so many: past that, one that is missing may just have been crowded out.
        return len(inputs.get("surprises") or []) < HUNGER_SURPRISES_CAP
    # The ref is her last message. While it is still her last, the silence goes on, though her usual gap may move a little under it.
    last = (inputs.get("juniper") or {}).get("last_chat_id")
    return last is not None and ref != f"chat_history_log:{last}"[:REF_CAP]


# --- the offer -------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Reach:
    reach_id: str
    need: str
    need_ref: str
    line: str
    want_id: Optional[str]

    @property
    def family(self) -> str:
        return wo.FAMILY if self.want_id else NEED_FAMILY

    @property
    def event_ref(self) -> str:
        return need_offer_ref(self.need, self.reach_id, self.want_id)

    def row(self, reached_at: datetime) -> dict[str, Any]:
        return {"reach_id": self.reach_id, "need": self.need, "need_ref": self.need_ref, "line": self.line, "want_id": self.want_id,
                "reached_at": reached_at}


def reach_of(row: Mapping[str, Any]) -> Reach:
    return Reach(str(row["reach_id"]), str(row["need"]), str(row["need_ref"]), str(row["line"]), row.get("want_id") or None)


def reach_label(reach: Reach, words: Optional[str], reached_at: Any) -> str:
    """What Prime reads: the want's words, the need's name and its line, or the line and that no want is for it. At most LABEL_CHARS. The
    line of a silence counts hours and is read for up to a day, so it says as of when. A need's words hold no " | ", which divides the
    label."""
    as_of = f"As of {stamp(reached_at)}, " if reach.need == "connection" else ""
    line = as_of + reach.line.replace(" | ", ", ")
    if words is None:
        return f"{wo.clip(line, wo.LABEL_CHARS - len(OPEN_WORDS) - 3)} | {OPEN_WORDS}"
    return wo.clip(f"{wo.clip(words, wo.WORDS_CHARS)} | {FOR_A_NEED}{reach.need}. {line}", wo.LABEL_CHARS)


def next_rise(need: str, need_ref: str, reaches: Iterable[Mapping[str, Any]]) -> Optional[str]:
    """The ref of this rise, or None when it already had its offer. One silence and one surprise rise once. A forecast series keeps its
    ref, so after it went quiet its next move is a new rise."""
    had = [r for r in reaches if r["need"] == need and str(r["need_ref"]).split("#", 1)[0] == need_ref]
    if not had:
        return need_ref
    if need != "learning" or any(r.get("quiet_at") is None for r in had):
        return None
    return rise_ref(need_ref, len(had) + 1)


def as_offers(reaches: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The reaches that brought a want, in the form of ``orion_want_offer`` rows, so one rule can space the offers of a want."""
    return [{"offer_id": r["reach_id"], "want_id": r["want_id"], "reason": "need", "touch_ids": [], "offered_at": r["reached_at"]}
            for r in reaches if r.get("want_id")]


def pick_want(need: str, held: Iterable[HeldWant], reaches: Iterable[Mapping[str, Any]], now: datetime,
              offers: Iterable[Mapping[str, Any]] = ()) -> Optional[HeldWant]:
    """The held want to bring for a need: of those Orion named for it, the one offered longest ago, for any reason. A turn order, not a
    ranking. Left out: a want offered within WANT_EVERY, and one that waits for a plan, because Orion said when to come back to it."""
    last: dict[str, datetime] = {}
    for o in (*offers, *as_offers(reaches)):
        want_id, at = str(o["want_id"]), as_time(o["offered_at"])
        last[want_id] = max(at, last.get(want_id, at))
    free = [w for w in held if need in w.serves and not w.wait_for and (w.want_id not in last or now - last[w.want_id] >= WANT_EVERY)]
    return min(free, key=lambda w: (last.get(w.want_id, _EPOCH), w.held_at or _EPOCH, w.want_id), default=None)


def judge_rises(needs: Sequence[Risen], *, held: Sequence[HeldWant], reaches: Sequence[Mapping[str, Any]],
                offers: Sequence[Mapping[str, Any]] = (), now: datetime) -> tuple[Optional[Reach], list[Refusal]]:
    """(the one offer to make now, or None; each rise a rule refused, with the rule). ``needs``: ``risen``. ``reaches``: every row of
    orion_need_reach. ``offers``: the orion_want_offer rows of the last day at least. The need offered longest ago goes first, so a day of
    surprises leaves room for a silence. A want that is named for the need but can not come now means wait: the need is not open.

    A rise that had its offer is refused as that, on a full day too. One that stands behind the offer of now is listed as that:
    when the offer in front is held back pass after pass, it would wait as long and leave no trace."""
    last = {need: max((as_time(r["reached_at"]) for r in reaches if r["need"] == need), default=_EPOCH) for need in WANT_NEEDS}
    today = [r for r in reaches if now - as_time(r["reached_at"]) < wo.OFFER_LIFE]
    full = len(today) >= NEED_OFFERS_A_DAY or len(today) + sum(now - as_time(o["offered_at"]) < wo.OFFER_LIFE for o in offers) >= wo.OFFERS_A_DAY
    reach: Optional[Reach] = None
    refused: list[Refusal] = []
    for need, base_ref, line, drive in sorted(needs, key=lambda n: (last[n[0]], -n[3], n[1])):
        need_ref = next_rise(need, base_ref, reaches)
        if need_ref is None:
            had = sum(r["need"] == need and str(r["need_ref"]).split("#", 1)[0] == base_ref for r in reaches)
            refused.append((need, rise_ref(base_ref, had), ALREADY_OFFERED))
            continue
        if full:
            refused.append((need, need_ref, DAY_FULL))
            continue
        want = pick_want(need, held, reaches, now, offers)
        if want is None and any(need in w.serves for w in held):
            refused.append((need, need_ref, NAMED_WANT_WAITS))
            continue
        if want is None and any(r["need"] == need and not r.get("want_id") and now - as_time(r["reached_at"]) < OPEN_NEED_EVERY for r in reaches):
            refused.append((need, need_ref, OPEN_NEED_THIS_WEEK))
            continue
        if reach is None:
            want_id = want.want_id if want else None
            reach = Reach(need_reach_id(need, need_ref, want_id), need, need_ref, line, want_id)
        else:
            refused.append((need, need_ref, BEHIND_ANOTHER))
    return reach, refused


def due_reach(needs: Sequence[Risen], *, held: Sequence[HeldWant], reaches: Sequence[Mapping[str, Any]],
              offers: Sequence[Mapping[str, Any]] = (), now: datetime) -> Optional[Reach]:
    """The one offer to make now, or None: ``judge_rises`` without the refusals."""
    return judge_rises(needs, held=held, reaches=reaches, offers=offers, now=now)[0]


__all__ = ["NEED_FAMILY", "NEED_OFFERS_A_DAY", "OPEN_NEED_EVERY", "PRODUCER", "WANT_EVERY", "Reach", "as_offers", "due_reach", "gone_quiet",
           "judge_rises", "next_rise", "pick_want", "reach_label", "reach_of", "risen"]

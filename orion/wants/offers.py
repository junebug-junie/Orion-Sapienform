"""What touches a held want, and when it is offered to Prime (design docs/superpowers/specs/2026-12-24-life-of-a-want-design.md).

Pure: rows in, decisions out. No database, no clock of its own, no model. The loop is
services/orion-durable-runs/app/want_life.py. Times may be datetimes or ISO text.

**A touch** is one stored record that points at an anchor of the want by an exact id. Likeness of words never counts. What
began before the want was held is not news, and a status repeated unchanged is one touch.

**An offer** brings the want to Prime with what touched it, or because its plan came due. At most one per want in 24 hours.
A plan Orion made for Juniper's next chat or a clock time is the exception: it comes at its moment, at most 3 times a day.

* A want with a plan waits for its plan: Orion said when to come back, so another touch does not come first. What touched it
  meanwhile is read with that offer.
* **What Orion made never starts an offer** (``self_made``): a cite by any of Orion's organs, an act for the want, a dream, a
  link Orion drew, a diary row of their own making. Prime answers an offer with a thought and an act, so counting those would
  offer the same want again every day, for ever. They stay touches, are in the story, and are read with the next offer.
* A touch Orion marked as not about the want never starts one either.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.schemas.orion_someone import person_of_ref
from orion.schemas.orion_want import WAIT_AT_PREFIX, WAIT_JUNIPER_CHAT, WAIT_NEXT_TOUCH
from orion.wants.story import HeldWant, as_list, as_time, newest_marks, wait_words

FAMILY = "want.touched"
REF_PREFIX = "want:"
PRODUCER = "orion-durable-runs.want_touch"
OFFERS_A_DAY = 6  # over all wants together: a quarter of Prime's 24 thoughts (acceptance check 3). What is over it waits, and is not lost
PLAN_PATIENCE = timedelta(days=7)  # a plan whose moment never came is brought back, so it can not sit armed and unseen
SOMEONE_PATIENCE = timedelta(days=28)  # somebody else has their own life: a week of silence from them is no news
OFFER_LIFE = timedelta(hours=24)  # also the least time between two offers of one want, unless Orion's own plan says sooner
PLAN_OFFERS_A_DAY = 3  # a plan for Juniper's next chat or a clock time keeps its moment; this stops wait, offer, wait from looping
LABEL_CHARS = 200
WORDS_CHARS = 110  # of the label: the rest says why now
VISIT_GAP = timedelta(hours=1)
# Diary kinds that tell of something other than Orion's own doing: a person, a place, a machine. Every other kind counts as Orion's own
# making, so a new kind starts no offer until it is put here (tests/test_offers.py names every kind).
OUTSIDE_KINDS = frozenset({
    "chat_turn", "memory_episode", "presence_transition", "room_arrival", "office_session", "street_event", "vision_percept", "hub_browse",
    "retro_play", "camera_switch", "body_binding", "faculty_status_changed", "embodied_body_event", "prediction_surprise"})
REPEAT_MARK = ":at:"
# Fixed, not measured: nothing here can say how unusual a touch is. It only has to be above 0 for the market to fund an offer
# that holds no lane. Under 0.9 on purpose: an orion-mind from before this family wakes on any event at 0.9 or more.
SALIENCE = 0.5


def _short_id(prefix: str, *parts: str) -> str:
    return prefix + hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


def touch_id_for(want_id: str, record_ref: str) -> str:
    return _short_id("wanttouch_", want_id, record_ref)


def offer_ref(want_id: str, offer_id: str) -> str:
    return f"{REF_PREFIX}{want_id}:{offer_id}"


def goal_ref(want_id: str) -> str:
    return f"{REF_PREFIX}{want_id}"


# --- touches -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Touch:
    want_id: str
    record_ref: str
    anchor_ref: str
    kind: str  # conversation, dream, reverie or curiosity (a memory's channel) | diary | camera | cite | act | link (Orion drew it)
    label: str
    touched_at: datetime

    def row(self) -> dict[str, Any]:
        return {"touch_id": touch_id_for(self.want_id, self.record_ref), "want_id": self.want_id, "record_ref": self.record_ref,
                "anchor_ref": self.anchor_ref, "kind": self.kind, "label": self.label, "touched_at": self.touched_at}


def self_made(touch: Mapping[str, Any]) -> bool:
    """Orion's own making, so it can not start an offer. The kind ``conversation`` is a chat with a person."""
    if touch["kind"] == "diary":
        return str(touch["record_ref"]).split(":", 1)[0] not in OUTSIDE_KINDS
    return touch["kind"] not in ("conversation", "camera")


def same_fact(event_id: str) -> str:
    """A keepalive row carries the id of the change it repeats, then ":at:<time>": both are one fact."""
    return event_id.split(REPEAT_MARK, 1)[0]


def fresh_facts(rows: Iterable[Mapping[str, Any]], held_at: datetime) -> list[Mapping[str, Any]]:
    """The first row of each fact, for facts that began after the want was held. A row may carry ``base_at``: when the change it
    repeats happened, for a change too old to be among the rows."""
    first: dict[str, Mapping[str, Any]] = {}
    old: set[str] = set()
    for r in sorted(rows, key=lambda r: as_time(r["occurred_at"])):
        fact, base_at = same_fact(str(r["event_id"])), as_time(r.get("base_at"))
        if as_time(r["occurred_at"]) <= held_at or (base_at is not None and base_at <= held_at):
            old.add(fact)
        first.setdefault(fact, r)
    return [r for fact, r in first.items() if fact not in old]


def fresh_visits(rows: Iterable[Mapping[str, Any]], held_at: datetime, known: Iterable[str] = ()) -> list[Mapping[str, Any]]:
    """Camera sessions that start within an hour of the one before are one visit, kept as its first. A visit that began before
    the want was held is not news. ``known``: event ids already stored as touches. A session can be stored late and turn out to
    be the start of a visit that is already one of them, and it must not count again."""
    known, visits = set(known), []
    last: Optional[datetime] = None
    for r in sorted(rows, key=lambda r: (as_time(r["occurred_at"]), str(r["event_id"]))):
        at = as_time(r["occurred_at"])
        if last is None or at - last >= VISIT_GAP:
            visits.append([])
        visits[-1].append(r)
        last = at
    return [v[0] for v in visits if as_time(v[0]["occurred_at"]) > held_at and not known & {str(r["event_id"]) for r in v}]


# --- offers --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Offer:
    offer_id: str
    want_id: str
    reason: str  # touch | plan
    touch_ids: tuple[str, ...]
    label: str

    def row(self, offered_at: datetime) -> dict[str, Any]:
        return {"offer_id": self.offer_id, "want_id": self.want_id, "reason": self.reason, "touch_ids": list(self.touch_ids),
                "label": self.label, "offered_at": offered_at}


def clip(text: Any, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def offer_label(words: str, touches: Sequence[Mapping[str, Any]], wait_for: Optional[str] = None, *, in_vain: bool = False,
                ended: Optional[str] = None, read: bool = True) -> str:
    """The want's words, then the plan that came due or the newest thing that touched it. At most LABEL_CHARS. ``ended``: why nobody is
    waited for any more."""
    head = clip(words, WORDS_CHARS)
    passed = "it could not be read whether you got " if not read else "28 days passed without " if person_of_ref(wait_for) else "a week passed without "
    parts = [f"your plan came due: {clip(ended, 70) if ended else (passed if in_vain else '') + wait_words(wait_for)}"] if wait_for else []
    if touches:
        more = f" (and {len(touches) - 1} more)" if len(touches) > 1 else ""
        said = "; touched by " if parts else "touched by "
        room = LABEL_CHARS - len(head) - len(" | ") - len("".join(parts)) - len(said) - len(more)
        if room >= 12:
            parts.append(said + clip(touches[-1].get("label") or touches[-1].get("kind"), room) + more)
    return clip(f"{head} | {''.join(parts)}", LABEL_CHARS)


def plan_is_due(want: HeldWant, new_touches: Sequence[Mapping[str, Any]], juniper_chat_at: Optional[datetime], now: datetime, *,
                someone_at: Optional[datetime] = None, someone_ended: Optional[str] = None, someone_read: bool = True) -> bool:
    """Its moment came, or it has waited PLAN_PATIENCE (SOMEONE_PATIENCE for somebody) for one that did not. A clock time always comes.
    ``someone_ended``: Orion let the one it waits for go, or said it did not survive. The want is brought once, with that, and Orion decides.
    Not ``someone_read``: what they said could not be read on this pass (the switch is off, or it failed), so nobody can say that they said
    nothing. It waits a week more, and is then brought with exactly that."""
    patience = SOMEONE_PATIENCE if someone_read else SOMEONE_PATIENCE + PLAN_PATIENCE
    return _moment_came(want, new_touches, juniper_chat_at, now, someone_at) or (
        want.wait_for in (WAIT_NEXT_TOUCH, WAIT_JUNIPER_CHAT) and now - want.plan_at >= PLAN_PATIENCE) or (
        person_of_ref(want.wait_for) is not None and (bool(someone_ended) or now - want.plan_at >= patience))


def _moment_came(want: HeldWant, new_touches: Sequence[Mapping[str, Any]], juniper_chat_at: Optional[datetime], now: datetime,
                 someone_at: Optional[datetime] = None) -> bool:
    """``new_touches``: those that may start an offer. ``juniper_chat_at``: her first chat turn after the plan's own turn. ``someone_at``:
    the first words after it of the somebody the plan names."""
    if person_of_ref(want.wait_for) is not None:
        return someone_at is not None and someone_at > want.plan_at
    if want.wait_for == WAIT_NEXT_TOUCH:
        return any(as_time(t["touched_at"]) > want.plan_at for t in new_touches)
    if want.wait_for == WAIT_JUNIPER_CHAT:
        return juniper_chat_at is not None and juniper_chat_at > want.plan_at
    if (want.wait_for or "").startswith(WAIT_AT_PREFIX):
        due = as_time(want.wait_for[len(WAIT_AT_PREFIX):])
        return due is not None and due <= now
    return False


def has_a_moment(want: HeldWant) -> bool:
    """Its plan is for a moment Orion chose, so an offer of the last day does not hold it back."""
    return want.wait_for == WAIT_JUNIPER_CHAT or (want.wait_for or "").startswith(WAIT_AT_PREFIX) or person_of_ref(want.wait_for) is not None


def due_offer(want: HeldWant, *, touches: Iterable[Mapping[str, Any]], marks: Iterable[Mapping[str, Any]],
              offers: Iterable[Mapping[str, Any]], juniper_chat_at: Optional[datetime], now: datetime,
              someone_at: Optional[datetime] = None, someone_ended: Optional[str] = None, someone_read: bool = True) -> Optional[Offer]:
    """The offer to make for one held want now, or None. ``want`` comes from ``held_wants(events, offers)``, so a plan an earlier
    offer answered is already gone. The id is the same until the offer is made, so a bid the market defers is the same want again."""
    mine = [o for o in offers if o["want_id"] == want.want_id]
    lately = [o for o in mine if now - as_time(o["offered_at"]) < OFFER_LIFE]
    if lately and not has_a_moment(want):
        return None
    if sum(o.get("reason") == "plan" for o in lately) >= PLAN_OFFERS_A_DAY:
        return None
    read = {str(t) for o in mine for t in as_list(o.get("touch_ids"))}
    about = newest_marks(marks)
    unread = sorted((t for t in touches if t["want_id"] == want.want_id and str(t["touch_id"]) not in read
                     and about.get(str(t["touch_id"])) is not False
                     # A link is new when Orion drew it, however old the record is.
                     and as_time((t.get("written_at") if t["kind"] == "link" else None) or t["touched_at"]) > want.held_at),
                    key=lambda t: (as_time(t["touched_at"]), str(t["touch_id"])))
    new = [t for t in unread if not self_made(t)]
    if want.wait_for:
        if not plan_is_due(want, new, juniper_chat_at, now, someone_at=someone_at, someone_ended=someone_ended, someone_read=someone_read):
            return None
        reason, cause = "plan", want.plan_event_id
        came = _moment_came(want, new, juniper_chat_at, now, someone_at)
    elif new:
        reason, cause = "touch", min(new, key=lambda t: (as_time(t.get("written_at") or t["touched_at"]), str(t["touch_id"])))["touch_id"]
    else:
        return None
    return Offer(offer_id=_short_id("wantoffer_", want.want_id, str(cause)), want_id=want.want_id, reason=reason,
                 touch_ids=tuple(str(t["touch_id"]) for t in unread),
                 label=offer_label(want.words, new or unread, want.wait_for if reason == "plan" else None,
                                   in_vain=reason == "plan" and not came, ended=someone_ended if reason == "plan" and not came else None, read=someone_read))


__all__ = ["FAMILY", "LABEL_CHARS", "OFFER_LIFE", "OUTSIDE_KINDS", "PRODUCER", "REF_PREFIX", "SALIENCE", "Offer", "Touch", "clip", "due_offer",
           "fresh_facts", "fresh_visits", "goal_ref", "has_a_moment", "offer_label", "offer_ref", "plan_is_due", "same_fact", "self_made", "touch_id_for"]

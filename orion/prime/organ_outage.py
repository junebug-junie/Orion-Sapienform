"""One of Orion's organs stopped working, and Orion hears of it as one Prime concern. Today: conversation threads.

Design: docs/superpowers/specs/2026-12-24-conversation-threads-design.md, section 4. orion-durable-runs finds the outage and stores it
(services/orion-durable-runs/app/chat_threads_watch.py). Only orion-mind changes Prime's state, so it reads ``GET /chat-threads/outage`` and calls
``apply_outage``. Pure: no I/O, no clock of its own.

* One concern for each outage, with an id made from the outage's. It takes a free slot or waits, and never pushes another concern out. The change
  line is noted once either way, so Prime's next thought has it even with every slot full.
* **It does not come back.** Prime's lists forget: a waiting concern can be dropped from a full list with no record, and only the last 60 ended ones
  are kept. So the outages Prime was told about have a record of their own (``TOLD_KEY``), like guard 6's memory. It is not a field on the state,
  because other services read that and refuse a field they do not know. Let go, faded or displaced: gone, also while the outage goes on. The chat
  prompt's own first line still says that threads are broken.
* When the outage is over, a concern still held or waiting closes as settled, with a line of its own. One that Orion let go gets no line.
* A read that failed changes nothing.

The ref ``outage:chat_threads:<outage id>`` has no adapter of its own: Prime may take it on like any other thing (own_choice).
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from typing import Mapping, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from orion.prime.slots import known_ids, seat_or_wait
from orion.prime.state import CONCERN_OUTCOME_SETTLED_PREFIX, PrimeConcernV1, PrimeStateV1, close_concern, note_change
from orion.schemas.chat_thread import ThreadOutageV1

OUTAGE_PATH = "/chat-threads/outage"
TOLD_KEY = "orion:prime:organ_outages"
CHECK_SEC = 300.0                          # the check behind it runs every 15 minutes
PREFIX = "outage:chat_threads:"
TELL_WITHIN = timedelta(hours=48)          # an outage that began longer ago is no news
TOLD_KEPT = 2 * TELL_WITHIN

_WHAT = {
    "no_receipt": "the list of open threads no longer reaches the chat prompt",
    "block_unread": "the chat prompt says that the threads could not be read",
    "not_kept": "new chat messages are not being sorted into threads",
    "too_hot": "new chat messages have waited 12 hours to be sorted into threads, because the machines are too hot",
}
_ENDED = {
    "works_again": "conversation threads work again",
    "switched_off": "conversation threads were switched off, so the check no longer looks at them",
    "became_other": "another problem with conversation threads has taken its place, and is a concern of its own",
    "not_seen": "the check finds nothing wrong with conversation threads now, but it has seen nothing go right yet either",
}


class OutageReport(BaseModel):
    """What orion-durable-runs answers. A 503 there means that it does not know."""

    model_config = ConfigDict(extra="ignore")

    checked_at: AwareDatetime
    open: Optional[ThreadOutageV1]
    recently_closed: list[ThreadOutageV1]


class OutagesToldV1(BaseModel):
    """Concern id -> when Prime was told. Only orion-mind reads or writes it."""

    model_config = ConfigDict(extra="ignore")

    told: dict[str, AwareDatetime] = Field(default_factory=dict)


def event_ref(outage: ThreadOutageV1) -> str:
    return f"{PREFIX}{outage.outage_id}"


def concern_id(outage: ThreadOutageV1) -> str:
    return hashlib.sha256(event_ref(outage).encode()).hexdigest()[:16]


def concern_text(outage: ThreadOutageV1) -> str:
    """Facts, in plain words and in nobody's voice. At most 300 characters."""
    n = int(outage.detail.get("messages") or 0)
    count = f" ({n} message{'' if n == 1 else 's'} so far)" if n else ""
    return (f"Conversation threads have stopped: {_WHAT[outage.reason]}{count}. Found {outage.started_at:%Y-%m-%d %H:%M} UTC. The chats themselves are "
            "not touched, and their recent turns still reach the prompt.")


def apply_outage(state: PrimeStateV1, report: Optional[OutageReport], now: datetime,
                 told: Mapping[str, datetime]) -> tuple[PrimeStateV1, dict[str, datetime]]:
    """(state, the outages Prime was told about). ``report`` None: the read failed, so nothing is known and nothing changes."""
    told = dict(told)
    if report is None:
        return state, told
    told = {cid: at for cid, at in told.items() if now - at <= TOLD_KEPT}
    if report.open is not None and now - report.open.started_at <= TELL_WITHIN:
        cid = concern_id(report.open)
        if cid not in told:
            told[cid] = now
            if cid not in known_ids(state):     # known: told just before a restart, and only the record of it was not saved
                concern = PrimeConcernV1(concern_id=cid, text=concern_text(report.open), event_ref=event_ref(report.open), opened_at=now, last_evidence_at=now)
                state, _seated = seat_or_wait(state, concern, now)
                state = note_change(state, concern.text, code="organ_outage", ref=concern.event_ref, at=now)
    for outage in report.recently_closed:
        concern = next((c for c in (*state.concerns, *state.waiting) if c.concern_id == concern_id(outage)), None)
        if concern is None:
            continue
        words = _ENDED.get(str(outage.detail.get("ended")), _ENDED["not_seen"])
        state = close_concern(state, concern, end="settled", now=now, note=f"{CONCERN_OUTCOME_SETTLED_PREFIX} the outage is over; {words}")
        state = state.model_copy(update={"concerns": [c for c in state.concerns if c.concern_id != concern.concern_id],
                                         "waiting": [w for w in state.waiting if w.concern_id != concern.concern_id]})
        state = note_change(state, f"the outage is over: {words}", code="organ_recovered", ref=concern.event_ref, at=now)
    return state, told


__all__ = ["CHECK_SEC", "OUTAGE_PATH", "OutageReport", "OutagesToldV1", "PREFIX", "TOLD_KEY", "apply_outage", "concern_id", "concern_text", "event_ref"]

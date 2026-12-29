"""Why Prime woke, as data (presence and mesh design, build step 2; issue #5156).

A waiting change is a record: a fixed code, the record behind it, and when it was noticed. A thought that a wake started
stores four fields (``wake_road``, ``wake_reason``, ``wake_ref``, ``wake_also``) in its Temporal Self payload, so both
daily limits can be recounted from stored rows. The sentence stays for reading.

How the fields travel: they are the last part of the thought act's close note (``WAKE_MARK`` and one line of JSON), and the
Temporal Self adapter lifts them into the payload (orion/temporal_self/sources.py). The act's own schema is not widened: it
refuses unknown fields, and orion-mind is rebuilt before orion-sql-writer, so a new field would lose acts on each deploy.

Pure: no I/O, no clock of its own."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Literal, Optional, Sequence

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from orion.schemas.agenda import THREAD_REF, AgendaThreadV1, RipeReason

WakeRoad = Literal["hunger", "change", "agenda"]
ChangeCode = Literal[
    "promise_made", "promise_took_slot", "concern_answered", "concern_lapsed", "question_settled", "act_settled",
    "taken_on_moved", "project_step", "concern_displaced", "concern_faded", "concern_slot_expired", "waiting_list_full",
    "letter_written", "letter_named_thread", "dream_reviewed_concerns", "sitting_open", "sitting_ended", "first_wake",
    "project_choice", "concern_undecided", "organ_outage", "organ_recovered",
]
CHANGE_CODES: frozenset[str] = frozenset(ChangeCode.__args__)  # type: ignore[attr-defined]
NEED_CODES: frozenset[str] = frozenset({"need:horizon", "need:surprise", "need:connection", "need:learning"})
AGENDA_CODES: frozenset[str] = frozenset(RipeReason.__args__)  # type: ignore[attr-defined]
UNLISTED = "unlisted"  # a reason outside the list: still counted on its road, and reported as a fault
REASONS = CHANGE_CODES | NEED_CODES | AGENDA_CODES

CHANGE_TEXT_CAP = 1000
REF_CAP = 200
WAKE_MARK = " | wake_data: "
WAKE_DATA_CAP = 2400  # 20 waiting changes with their refs fit; past it the list is cut and the number cut is stored


class PrimeChangeV1(BaseModel):
    """One change waiting for Prime's next thought. A state saved before this record held plain sentences: each loads as
    ``unlisted`` with no ref and no time."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(max_length=CHANGE_TEXT_CAP)
    code: str = Field(default=UNLISTED, max_length=60)  # a str, so a code added later never blanks an older reader
    ref: Optional[str] = Field(default=None, max_length=REF_CAP)
    at: Optional[AwareDatetime] = None
    detail: Optional[str] = Field(default=None, max_length=60)  # question_settled: the result; a turn's kind otherwise

    @model_validator(mode="before")
    @classmethod
    def _plain_sentence(cls, value: Any) -> Any:
        return {"text": value[:CHANGE_TEXT_CAP]} if isinstance(value, str) else value


def change(text: str, *, code: str, ref: Optional[str], at: datetime, detail: Optional[str] = None) -> PrimeChangeV1:
    return PrimeChangeV1(text=text[:CHANGE_TEXT_CAP], code=code if code in CHANGE_CODES else UNLISTED,
                         ref=ref[:REF_CAP] if ref else None, at=at, detail=detail)


def _entry(code: str, ref: Optional[str], detail: Optional[str] = None) -> dict[str, Any]:
    return {"reason": code[:60], "ref": ref[:REF_CAP] if ref else None, **({"detail": detail[:60]} if detail else {})}


def wake_fields(changes: Sequence[PrimeChangeV1], *, woke_need: Any = None, needs: Sequence[Any] = (),
                dropped: int = 0, threads: Sequence[AgendaThreadV1] = ()) -> Optional[dict[str, Any]]:
    """The thought's wake as data, or None when nothing was waiting. ``woke_need``: the need that woke it (hunger goes
    first); else the oldest waiting change is the reason; else the thread that has been ripe longest (``threads``, in that order).
    ``needs``: every other need past its threshold now."""
    rows = [_entry(c.code, c.ref, c.detail) for c in changes]
    other = [_entry(f"need:{n.name}", n.ref) for n in needs if woke_need is None or n.key != woke_need.key]
    ripe = [_entry(t.ripe_reason or UNLISTED, THREAD_REF + t.thread_id) for t in threads]
    if woke_need is not None:
        road, first, also = "hunger", _entry(f"need:{woke_need.name}", woke_need.ref), [*rows, *ripe, *other]
    elif rows:
        road, first, also = "change", rows[0], [*rows[1:], *ripe, *other]
    elif ripe:
        road, first, also = "agenda", ripe[0], [*ripe[1:], *other]
    else:
        return None
    out: dict[str, Any] = {"wake_road": road, "wake_reason": first["reason"], "wake_ref": first["ref"]}
    if first.get("detail"):
        out["wake_detail"] = first["detail"]
    out["wake_also"] = also
    if dropped:
        out["wake_dropped"] = dropped  # changes the list of 20 had no room for
    return out


def wake_note(fields: Optional[dict[str, Any]]) -> str:
    """The note's last part. Cut by whole entries, never inside one, so it always parses."""
    if not fields:
        return ""
    also = list(fields.get("wake_also") or [])
    for n in range(len(also), -1, -1):
        body = {**fields, "wake_also": also[:n], **({"wake_also_cut": len(also) - n} if n < len(also) else {})}
        text = json.dumps(body, separators=(",", ":"), ensure_ascii=False)
        if len(text) <= WAKE_DATA_CAP:
            return WAKE_MARK + text
    return WAKE_MARK + json.dumps({"wake_road": fields["wake_road"], "wake_reason": fields["wake_reason"], "wake_ref": None,
                                   "wake_also": [], "wake_also_cut": len(also)}, separators=(",", ":"))


WAKE_KEYS = ("wake_road", "wake_reason", "wake_ref", "wake_detail", "wake_also", "wake_also_cut", "wake_dropped")
UNREADABLE = {"wake_unreadable": True}  # the note held wake data that does not read. No key at all: the thought had no wake data


def split_wake(note: Optional[str]) -> tuple[str, dict[str, Any]]:
    """(the note without its wake data, the fields). A note with none gives no fields; one that does not parse says so."""
    text = str(note or "")
    head, mark, tail = text.rpartition(WAKE_MARK)
    if not mark:
        return text, {}
    try:
        data = json.loads(tail)
    except ValueError:
        return head, dict(UNREADABLE)
    if not isinstance(data, dict) or data.get("wake_road") not in WakeRoad.__args__:  # type: ignore[attr-defined]
        return head, dict(UNREADABLE)
    return head, {k: data[k] for k in WAKE_KEYS if k in data}


__all__ = ["AGENDA_CODES", "CHANGE_CODES", "ChangeCode", "NEED_CODES", "PrimeChangeV1", "REASONS", "UNLISTED", "WAKE_DATA_CAP", "WAKE_KEYS",
           "WAKE_MARK", "WakeRoad", "change", "split_wake", "wake_fields", "wake_note"]

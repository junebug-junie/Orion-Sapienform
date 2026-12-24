"""Who is at a room camera right now, in the words Orion may use.

orion-sql-writer keeps one ``vision_office_session`` row per visit to a room camera and rewrites it every
minute while the visit is open. Its ``who`` says who and on what ground: Juniper named them, the album
matched, their face fits their labelled pictures, or only the camera's habit ("probably"). Chat reads
that row in two places (the Room line of the situation brief, and the day cue of the stance step), and
both must say the same thing. This is the one place that turns the row into words.

Only the person the camera's prior names is ever named here. Anyone else Orion may know is "someone
else": the chat's camera lines carry no other person's name (``PerceptionContextV1``).

This is not ``identity_confirmed`` (orion-vision-window), which means "the live face check matched the
enrolled face": other readers act on that. These are words with their ground attached, nothing more.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping, Optional

# How each ground is said after a name. orion-sql-writer writes the row with these same words.
BASIS_WORDS = {"named": "", "matched": " (matched)", "face": " (from the face)", "prior": " (probably)",
               "likely": " (maybe)"}
# Grounds that are a look at the person, not a habit or a loose guess.
SEEN_BASES = frozenset({"named", "matched", "face"})
# The writer rewrites an open visit every minute. Older than this it has stopped, and its "who" is history.
FRESH = timedelta(minutes=5)
# "Now" is the last ten minutes, for the writer's ``who.now`` and for the caption quoted beside it. People can
# change places without the camera ever seeing an empty chair.
LOOK = timedelta(minutes=10)
# "(from the face)" may be said on any lead over the next person. To take away Orion's question "is that you?" the lead
# must be this clear, and the newest minutes must lead too (the longer average can keep her name on a chair she left): on 2026-12-24 the first live chat turns went quiet on leads of 0.005 to 0.048, on a night when
# somebody else Juniper had labelled was in the room too.
CLEAR_LEAD = 0.05
# Before the words on an open day arc: they are about now, the arc's times are about the whole stretch.
NOW_PREFIX = "now: "

# No parameters, so SQLAlchemy and psycopg run the same text. The age test is in ``current_visits``.
OPEN_VISITS_SQL = (
    "SELECT session_id, stream_id, started_at, updated_at, who FROM vision_office_session "
    "WHERE status = 'open' AND ended_at IS NULL ORDER BY updated_at DESC LIMIT 20"
)


@dataclass(frozen=True)
class RoomVisit:
    stream_id: str
    started_at: Optional[datetime]
    words: str               # "Juniper (from the face)", "someone I don't know", ... ("" = nothing to say)
    basis: Optional[str]     # the ground for the prior's person, None when they are not said to be there
    several: bool = False    # more than one person: "have been", not "has been"
    held: bool = False       # "face" carried over a small dip: said, but no ground to skip a question
    ref: str = ""            # the row and the minute the words came from: "<session_id>@<updated_at>"

    face_fit: str = ""       # basis "face" only: "clear", "near_tie" or "unmeasured" (a number is missing)
    reading: str = ""        # the face numbers behind the words, so a near-tie can be told from a clean fit

    @property
    def seen(self) -> bool:
        return self.basis in SEEN_BASES

    @property
    def near_tie(self) -> bool:
        """The words rest on a face that is not clearly this person's: said, never a reason not to ask."""
        return self.face_fit in ("near_tie", "unmeasured")


def _aware(value: Any) -> Optional[datetime]:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _now_part(who: Any) -> Mapping[str, Any]:
    if isinstance(who, str):
        try:
            who = json.loads(who)
        except ValueError:
            who = None
    who = who.get("now") if isinstance(who, Mapping) else None
    return who if isinstance(who, Mapping) else {}


def who_words(who: Any) -> tuple[str, Optional[str], bool]:
    """(words, basis of the prior's person, more than one person) from a visit's stored ``who``, read from
    its ``now`` (the last ten minutes). The rest of ``who`` is about the whole visit and is never said as now;
    a row without ``now`` says nothing."""
    who = _now_part(who)
    usual = str(who.get("prior_dominant") or "").strip().casefold()
    parts: list[str] = []
    basis: Optional[str] = None
    others = 0
    for p in who.get("people") or []:
        name = str(p.get("name") or "").strip() if isinstance(p, Mapping) else ""
        if not name:
            continue
        if usual and name.casefold() == usual and str(p.get("basis")) in BASIS_WORDS:
            basis = str(p["basis"])
            parts.append(name + BASIS_WORDS[basis])
        else:
            others += 1
    if others:
        parts.append("someone else" if others == 1 else f"{others} other people")
    try:
        unknown = int(who.get("unknown") or 0)
    except (TypeError, ValueError):
        unknown = 0
    if unknown > 0:
        parts.append("someone I don't know" if unknown == 1 else f"{unknown} people I don't know")
    text = parts[0] if len(parts) == 1 else (", ".join(parts[:-1]) + " and " + parts[-1] if parts else "")
    return text, basis, (basis is not None) + others + max(0, unknown) > 1


def face_reading(face: Any) -> str:
    """"fits score=0.612 lead=0.004 newest=0.603 newest_lead=0.002 held" from a row's ``now.face``; "" without one.
    The row is rewritten every minute, so a chat turn keeps this with its words."""
    if not isinstance(face, Mapping) or not face.get("verdict"):
        return ""
    numbers = [f"{k}={face[k]}" for k in ("score", "lead", "newest", "newest_lead") if face.get(k) is not None]
    return " ".join([str(face["verdict"]), *numbers, *(["held"] if face.get("held") else [])])


def _face_fit(face: Any) -> str:
    """"unmeasured" is kept apart from "near_tie" so the two can be counted; both leave the question open."""
    lead, newest = (face.get("lead"), face.get("newest_lead")) if isinstance(face, Mapping) else (None, None)
    if not isinstance(lead, (int, float)) or not isinstance(newest, (int, float)):
        return "unmeasured"
    return "clear" if lead >= CLEAR_LEAD and newest > 0 else "near_tie"


def current_visits(rows: Iterable[Mapping[str, Any]], now: datetime) -> dict[str, RoomVisit]:
    """stream -> the visit going on there now. A row the writer stopped refreshing is left out."""
    out: dict[str, RoomVisit] = {}
    for r in rows:
        stream, updated = str(r.get("stream_id") or ""), _aware(r.get("updated_at"))
        if not stream or stream in out or updated is None or now - updated > FRESH:
            continue
        words, basis, several = who_words(r.get("who"))
        if words:
            face = _now_part(r.get("who")).get("face")
            held = isinstance(face, Mapping) and bool(face.get("held"))
            out[stream] = RoomVisit(stream, _aware(r.get("started_at")), words, basis, several, held,
                                    f"{r.get('session_id') or ''}@{updated.isoformat(timespec='seconds')}",
                                    _face_fit(face) if basis == "face" else "", face_reading(face))
    return out


def label_open_company(frame: Mapping[str, Any], visits: Mapping[str, RoomVisit]) -> dict[str, Any]:
    """The day frame with each OPEN company arc carrying who is there, hedge and all. A name a confirmed
    presence row already gave stays. Returns a copy; the stored frame is never touched."""
    def label(arc: Any) -> Any:
        if not isinstance(arc, Mapping) or arc.get("kind") != "company" or arc.get("status") != "open" \
                or str(arc.get("subject_label") or "").strip():
            return arc
        visit = visits.get(str(arc.get("subject_ref") or ""))
        return {**arc, "subject_label": NOW_PREFIX + visit.words} if visit else arc

    out = dict(frame)
    if isinstance(frame.get("active_by_kind"), Mapping):
        out["active_by_kind"] = {k: label(a) for k, a in frame["active_by_kind"].items()}
    if isinstance(frame.get("arcs_today"), list):
        out["arcs_today"] = [label(a) for a in frame["arcs_today"]]
    return out

"""Which stored feeling changes are offered to attention, and what became of the ones that won. Pure: no I/O, no clock.

Design: docs/superpowers/specs/2026-12-30-noticing-a-feeling-design.md, point 2 and "Build contract". Every change is stored.
Only one that stands out among its own kind is offered. Nothing here judges a feeling, and nothing here is shown to Orion.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Mapping, Optional, Sequence

from orion.feeling.baselines import utc

NOTICED_KIND = "feeling_noticed"

OFFERED_KINDS = frozenset({"onset", "escalation", "recovered"})  # the drifts and reminders are held back
LOOKBACK = timedelta(days=30)
MIN_OF_KIND = 5            # fewer earlier changes of its kind: not held back for size
LARGER_HALF = 0.5
LEVEL_BAND = 0.05          # a smaller move in pleasantness is "level"
# What other parts of Orion already say about the body: how awake or strained it is, and how full its lanes are.
BODY_CAUSES = ("embodied_", "lanes_")

RUN_WAIT = timedelta(minutes=10)     # from the win to a step of a run
CHAT_WAIT = timedelta(minutes=30)    # from the feeling to the first step of a chat turn
WRITE_SLACK = timedelta(minutes=2)   # a step taken at the last moment is still being written down
HELD_REASONS = frozenset({"quiet_hours", "one_per_chat", "no_facts"})


@dataclass(frozen=True)
class StoredChange:
    """One stored ``feeling_transition``: what the rules need of it."""

    at: datetime
    kind: str
    valence: Optional[float]
    activation: Optional[float]


@dataclass(frozen=True)
class OfferDecision:
    offered: bool
    reason: str                 # "offered" | "kind" | "body_only" | "smaller_half"
    size: Optional[float]       # None: no stored change before it
    direction: str              # "up" | "down" | "level"


def change_size(before: Optional[StoredChange], now: StoredChange) -> Optional[float]:
    """Distance from the stored change before it. Not from ``prev_valence``: on an onset that is the reading two minutes earlier,
    so a feeling that built up slowly would look tiny."""
    if before is None or None in (before.valence, before.activation, now.valence, now.activation):
        return None
    return math.hypot(now.valence - before.valence, now.activation - before.activation)


def change_direction(before: Optional[StoredChange], now: StoredChange) -> str:
    """Which way pleasantness moved since the stored change before it; from the middle when there is none."""
    move = (now.valence or 0.0) - ((before.valence or 0.0) if before is not None else 0.0)
    return "level" if abs(move) < LEVEL_BAND else "up" if move > 0 else "down"


def body_only(causes: Sequence[Any]) -> bool:
    """Every stored cause is a reading of the body. No cause at all is not "only the body"."""
    return bool(causes) and all(str(c).startswith(BODY_CAUSES) for c in causes)


def offer_decision(change: StoredChange, causes: Sequence[Any], earlier: Sequence[StoredChange]) -> OfferDecision:
    """``earlier``: the stored changes before it. One from before the 30 days only serves to size the first one inside them."""
    at = utc(change.at)
    past = sorted((e for e in earlier if utc(e.at) < at), key=lambda e: utc(e.at))
    last = past[-1] if past else None
    size, direction = change_size(last, change), change_direction(last, change)

    def held(reason: str) -> OfferDecision:
        return OfferDecision(False, reason, size, direction)

    if change.kind not in OFFERED_KINDS:
        return held("kind")
    if body_only(causes):
        return held("body_only")
    sizes = [s for before, e in zip([None, *past], past)
             if e.kind == change.kind and utc(e.at) >= at - LOOKBACK and (s := change_size(before, e)) is not None]
    if size is not None and len(sizes) >= MIN_OF_KIND and sum(s <= size for s in sizes) / len(sizes) < LARGER_HALF:
        return held("smaller_half")
    return OfferDecision(True, "offered", size, direction)


# --- what became of a win --------------------------------------------------------------------------

def _at(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return utc(value)
    try:
        return utc(datetime.fromisoformat(str(value).replace("Z", "+00:00")))
    except ValueError:
        return None


def parse_won(raw: Any) -> Optional[dict[str, Any]]:
    """The Redis value ``FEELING_WON_REDIS_KEY`` (attention.py), or None when it does not name a change and when it won."""
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", errors="replace")
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return None
    if not isinstance(data, Mapping) or not data.get("transition_id") or _at(data.get("won_at")) is None:
        return None
    return dict(data)


def reach_ends_at(won: Mapping[str, Any]) -> datetime:
    """After this no run and no chat can meet it any more."""
    won_at, at = _at(won.get("won_at")), _at(won.get("at"))
    if won_at is None:
        raise ValueError("a win without won_at")
    return max(won_at + RUN_WAIT, (at or won_at) + CHAT_WAIT) + WRITE_SLACK


def noticed_payload(won: Mapping[str, Any], files: Mapping[str, Mapping[str, Any]], now: datetime) -> dict[str, Any]:
    """The payload of one ``feeling_noticed`` row. ``files``: what the offer's folder holds, by name; empty when there is none."""
    words = files.get("words.json") or {}
    text = words.get("text") if str(words.get("text") or "").strip() else None
    reached, taken = [], False
    for where, name in (("run", "run.json"), ("chat", "chat.json")):
        met = files.get(name)
        taken = taken or met is not None
        # Taken is not given: a step can die before its line goes out. Words from that turn say that it did go out.
        if met and met.get("turn_id") and (met.get("given_at") or (text and words.get("turn_id") == met["turn_id"])):
            reached.append({"where": where, "turn_id": str(met["turn_id"]), "kind": met.get("kind"), "at": met.get("at")})
    held = str((files.get("held.json") or {}).get("reason") or "")
    if reached:
        why = None
    elif held == "no_facts" or not won.get("kind") or not won.get("direction") or not won.get("causes"):
        why = "no_facts"
    elif utc(now) <= reach_ends_at(won):
        why = "waiting"
    elif taken:
        why = "not_given"
    elif held in HELD_REASONS:
        why = held
    else:
        why = "ended" if "ended" in files else "no_run"
    return {
        "transition_id": str(won["transition_id"]),
        "transition_event_id": f"feeling_transition:{won['transition_id']}",
        "won_at": won.get("won_at"),
        "at": won.get("at"),
        "kind": won.get("kind"),
        "direction": won.get("direction"),
        "causes": list(won.get("causes") or ()),
        "reached": reached,
        "why_none": why,
        "words": text,
        "words_turn_id": str(words["turn_id"]) if text and words.get("turn_id") else None,
    }


def keep_known(stored: Mapping[str, Any], fresh: Mapping[str, Any]) -> dict[str, Any]:
    """``fresh``, with what the stored row knows and the files no longer say. Files can go, and an offer can be made again; the first
    turn a feeling reached, and what Orion wrote there, stay. Only the same turn can say its words again."""
    out = dict(fresh)
    places = {r["where"]: r for r in fresh["reached"]}
    for r in stored.get("reached") or []:
        if isinstance(r, Mapping) and r.get("where") and r.get("turn_id") != places.get(r["where"], {}).get("turn_id"):
            places[r["where"]] = dict(r)
    out["reached"] = sorted(places.values(), key=lambda r: r["where"] != "run")
    known = stored.get("why_none")
    if out["reached"]:
        out["why_none"] = None
    elif known not in (None, "waiting") and not (known == "no_run" and fresh["why_none"] in HELD_REASONS | {"not_given"}):
        out["why_none"] = known    # "no_run" may only mean that the files could not be seen then
    if stored.get("words") and not (fresh.get("words") and fresh.get("words_turn_id") == stored.get("words_turn_id")):
        out["words"], out["words_turn_id"] = stored["words"], stored.get("words_turn_id")
    return out


def with_take_back(payload: Mapping[str, Any], stored: Mapping[str, Any], taken_at: Optional[str],
                   words_file: Mapping[str, Any]) -> dict[str, Any]:
    """``payload`` with ``withdrawn_at`` when Orion took its words back, and otherwise without that key, so that no other row changes. The words
    stay. ``taken_at``: the take-back on file, else the stored one holds. Words that the same turn said again later stand."""
    out = {k: v for k, v in payload.items() if k != "withdrawn_at"}
    back = taken_at or stored.get("withdrawn_at")
    if not back or not payload.get("words"):
        return out
    said = _at(words_file.get("at")) if words_file.get("turn_id") == payload.get("words_turn_id") else None
    return out if said is not None and said > _at(back) else {**out, "withdrawn_at": back}


def without_taken_back(payload: Mapping[str, Any]) -> dict[str, Any]:
    """``payload`` for a reader that shows a row's fields as they are stored: words that Orion took back are not in it. The older labels never are:
    they quote what stood before, also when Orion took that back and then said something else. Only `dig feelings` shows words taken back,
    to Orion."""
    out = {k: v for k, v in payload.items() if k != "words" or not payload.get("withdrawn_at")}
    if isinstance(old := out.get("supersedes"), list):
        out["supersedes"] = [{k: v for k, v in o.items() if k != "label"} for o in old if isinstance(o, Mapping)]
    return out


def is_final(payload: Mapping[str, Any], now: datetime) -> bool:
    """Nobody else can meet it. Orion's words may still come after this."""
    return payload.get("why_none") != "waiting" and utc(now) > reach_ends_at(payload)


__all__ = [
    "NOTICED_KIND",
    "OfferDecision",
    "StoredChange",
    "body_only",
    "change_direction",
    "change_size",
    "is_final",
    "keep_known",
    "noticed_payload",
    "offer_decision",
    "parse_won",
    "reach_ends_at",
    "with_take_back",
    "without_taken_back",
]

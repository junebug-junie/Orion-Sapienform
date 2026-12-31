"""Feeling Patch 2 joins: budgeted feeling news for Attention, and Understanding's holdback. Pure.

Design: docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md Patch 2.

Continuous Feeling never competes. Only a stored ``feeling_transition`` does, as
``node:substrate.feeling`` at 1.0 for attention's orienting window, then 0.0.
Understanding may cite the same row. Half of the runs are held back by a hash of the trigger.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Tuple

from orion.attention.sustained import EVENT_ORIENTING_WINDOW_SEC

FEELING_NODE_ID = "node:substrate.feeling"
FEELING_NEWS_REDIS_KEY = "orion:feeling:news"
# The last feeling that won attention, for the run Orion is in (design 2026-12-30-noticing-a-feeling, build contract).
FEELING_WON_REDIS_KEY = "orion:feeling:won"
FEELING_WON_TTL_SEC = 2400
# Where a contest row says which transition won: frame.debug.world_first.<this>.
WON_ID_KEY = "feeling_transition_id"
EVENT_VALUE = 1.0
REST_VALUE = 0.0
KIND = "feeling_transition"


def feeling_transition_arm(trigger_ref: str) -> str:
    """``shown`` or ``held_back``, half each, from the trigger every Understanding run already stores."""
    digest = hashlib.sha256(f"feeling-transition-to-understanding|{trigger_ref}".encode()).digest()
    return "held_back" if digest[0] % 2 else "shown"


def news_from_transition(tx: Mapping[str, Any], *, size: Optional[float] = None,
                         direction: Optional[str] = None) -> dict[str, Any]:
    """The Redis payload substrate-runtime reads. No region words. ``direction`` comes with an offer (noticed.py)."""
    at = tx.get("at")
    if isinstance(at, datetime):
        at_s = at.astimezone(timezone.utc).isoformat()
    else:
        at_s = str(at or "")
    news = {
        "transition_id": str(tx.get("transition_id") or ""),
        "kind": str(tx.get("kind") or ""),
        "at": at_s,
        "valence": tx.get("valence"),
        "activation": tx.get("activation"),
    }
    if direction is not None:
        news.update(size=size, causes=list(tx.get("causes") or ()), direction=direction)
    return news


def won_from_news(news: Mapping[str, Any], won_at: datetime) -> dict[str, Any]:
    """The Redis payload of a win. Facts only: no size, no valence, no activation."""
    return {
        "transition_id": str(news.get("transition_id") or ""),
        "kind": str(news.get("kind") or ""),
        "at": str(news.get("at") or ""),
        "won_at": won_at.astimezone(timezone.utc).isoformat(),
        "direction": news.get("direction"),
        "causes": [str(c) for c in news.get("causes") or ()],
    }


def parse_news(raw: object) -> Optional[dict[str, Any]]:
    if raw is None:
        return None
    try:
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", errors="replace")
        data = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(data, dict):
            return None
        tid = str(data.get("transition_id") or "")
        if not tid:
            return None
        return data
    except Exception:  # noqa: BLE001 -- malformed is unknown, never a pulse
        return None


def already_fired(news: Optional[Mapping[str, Any]], last_event_at: Optional[datetime]) -> bool:
    """Was this news already spent before a restart? Only the recorded 1.0 survives one, not the transition id.

    The 1.0 is recorded after its transition, and the next transition comes at least FEELING_NEWS_MIN_GAP_SEC later,
    so news no newer than the last recorded 1.0 is the news that made it (or older)."""
    at = _parse_at((news or {}).get("at"))
    return at is not None and last_event_at is not None and at <= last_event_at


def _parse_at(value: object) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def tick_value(
    news: Optional[Mapping[str, Any]],
    *,
    last_seen_id: Optional[str],
    last_event_at: Optional[datetime],
    now: datetime,
    window_sec: float = EVENT_ORIENTING_WINDOW_SEC,
) -> Tuple[Optional[float], Optional[str]]:
    """(node value or None to write nothing, last seen transition id).

    A new transition id fires 1.0. The same id stays 1.0 through the orienting window, then 0.0.
    No news and no prior event: write 0.0 so the node has a calm history. Unknown news writes nothing.
    """
    if news is None:
        if last_event_at is None:
            return REST_VALUE, last_seen_id
        age = (now - last_event_at).total_seconds()
        return (EVENT_VALUE if age < window_sec else REST_VALUE), last_seen_id
    tid = str(news.get("transition_id") or "")
    if not tid:
        return None, last_seen_id
    at = _parse_at(news.get("at")) or now
    news_age = (now - at).total_seconds()
    if tid != last_seen_id:
        # A restart must not re-fire news whose orienting window has already passed.
        if news_age >= window_sec:
            return REST_VALUE, tid
        return EVENT_VALUE, tid
    age = (now - (last_event_at or at)).total_seconds()
    return (EVENT_VALUE if age < window_sec else REST_VALUE), last_seen_id

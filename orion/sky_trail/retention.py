"""How long each ref kind lives, and the gap a pruned ref gets.

orion-durable-runs ``TemporalSelfStore.retention`` deletes experiences and citations past
TEMPORAL_SELF_EVENT_RETENTION_DAYS and CLOSED arcs past TEMPORAL_SELF_ARC_RETENTION_DAYS; open arcs and names
(organ, service, link) never go. The gap never quotes a day count: it reads the oldest row still kept from the
data, so it stays true when the setting changes or an older database is restored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from orion.sky_trail.db import SkyDb, SkyDbError
from orion.sky_trail.relations import rel

RETENTION_SERVICE = "orion-durable-runs"


@dataclass(frozen=True)
class Retention:
    what: str
    setting: Optional[str]
    oldest_sql: Optional[str]
    table: Optional[str]


_EVENT = Retention("experience", "TEMPORAL_SELF_EVENT_RETENTION_DAYS",
                   f"SELECT min(occurred_at) AS oldest FROM {rel('temporal_self_event')}", "temporal_self_event")
RETENTION: dict[str, Retention] = {
    "experience": _EVENT,
    "corr": _EVENT,
    "cite": Retention("citation", "TEMPORAL_SELF_EVENT_RETENTION_DAYS",
                      f"SELECT min(cited_at) AS oldest FROM {rel('experience_use')}", "experience_use"),
    "arc": Retention("closed arc", "TEMPORAL_SELF_ARC_RETENTION_DAYS",
                     f"SELECT min(coalesce(ended_at, began_at)) AS oldest FROM {rel('temporal_self_arc')} "
                     "WHERE status = 'closed'", "temporal_self_arc"),
    "organ": Retention("organ", None, None, None),
    "service": Retention("service", None, None, None),
    "link": Retention("link", None, None, None),
    # The SQL mirror is not deleted by the temporal retention job. A missing brief was never stored.
    "review_brief": Retention("review brief", None, None, None),
    "rb": Retention("review brief", None, None, None),
    # Nothing deletes stored choices.
    "personality_choice": Retention("choice", None, None, None),
}


def retention_gap(kind: str, db: SkyDb) -> str:
    r = RETENTION[kind]
    if r.oldest_sql is None:
        return "not found (names are never pruned, so this one was never seen)"
    pointer = f"retention: {r.setting} in {RETENTION_SERVICE}"
    try:
        rows = db.query(r.oldest_sql)
    except SkyDbError as exc:
        return f"past retention? not found, and the oldest kept {r.what} could not be read ({exc}); {pointer}"
    oldest = rows[0].get("oldest") if rows else None
    if not oldest:
        return f"past retention? not found, and no {r.what} rows are kept at all; {pointer}"
    day = str(oldest)[:10]
    extra = "; open arcs are never deleted" if kind == "arc" else ""
    return (f"past retention: not found. The oldest {r.what} still kept is from {day}; older ones are deleted, "
            f"so this one was probably pruned{extra} ({pointer})")

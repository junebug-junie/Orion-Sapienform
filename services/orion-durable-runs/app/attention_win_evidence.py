"""What happened when a source won Orion's attention: the source's own stored row, in words (attention winner design, step 2).

Design: docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md. An offer never carries only a label like "Room
camera scene change": with no row saying what happened, ``find`` returns None, the win is not offered, and the miss is counted.

Each lookup reads only rows at or before the win. The text is copied into ``attention_win_offer``, because some of these
tables keep 7 days.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Mapping, Optional, Sequence

from orion.feeling.attention import FEELING_NODE_ID

LOOK_BACK = timedelta(minutes=30)
STRAIN_LOOK_BACK = timedelta(hours=24)
SCENE_NOW = timedelta(minutes=10)
SCENE_BEFORE = timedelta(hours=1)
# The contest scores these two sources on their short forecasts only (orion/substrate/prediction_surprise.py). A day-ahead
# forecast is off by degrees on any day, so it would always look like the biggest miss and would not be why this won.
SCORED_HORIZONS_MAX_MIN = 15
MIN_SHARE = 0.05  # a reading with less of a joint miss than this is not worth naming
SERIES = {"node:prediction.room": "office.temp_c", "node:prediction.body": "athena.cabinet_temp_c"}
JOINT_FAMILY = {"node:prediction.room_joint": "family_a_room", "node:prediction.body_joint": "family_a_body"}
LABEL_KIND = {"node:substrate.street": "street_event", "node:substrate.room_arrival": "room_arrival"}
UNITS = {"_c": " °C", "_pct": " %", "_ppm": " ppm", "_watts": " W", "_mm": " mm"}


@dataclass(frozen=True)
class Found:
    text: str
    ref: str
    evidence: dict[str, Any] = field(default_factory=dict)


FORECAST_SQL = """
SELECT forecast_id, horizon_min, point, actual, in_80, target_ts,
       abs_error / NULLIF((quantiles->>'0.9')::float - (quantiles->>'0.1')::float, 0) AS miss
  FROM prediction_forecast
 WHERE series_id = %(series)s AND role = 'champion' AND score_status = 'scored' AND horizon_min <= %(max_h)s
   AND scored_at > %(since)s AND scored_at <= %(at)s AND actual IS NOT NULL
 ORDER BY miss DESC NULLS LAST, target_ts DESC LIMIT 1
"""
JOINT_SQL = """
SELECT joint_id, horizon_min, target_ts, excess, top_shares FROM prediction_joint_surprise
 WHERE family = %(family)s AND status = 'scored' AND scored_at > %(since)s AND scored_at <= %(at)s AND excess IS NOT NULL
 ORDER BY excess DESC LIMIT 1
"""
# The row that OPENED the strained episode (same ``since``): a later row can say only "still holding".
STRAIN_SQL = """
WITH last AS (
  SELECT payload_json->'reading'->>'since' AS since FROM temporal_self_event
   WHERE source_kind = 'arousal_transition' AND payload_json->>'to' = 'strained'
     AND occurred_at > %(since)s AND occurred_at <= %(at)s
   ORDER BY occurred_at DESC LIMIT 1)
SELECT e.event_id, e.occurred_at, e.payload_json->'reading'->'reasons' AS reasons FROM temporal_self_event e, last
 WHERE e.source_kind = 'arousal_transition' AND e.payload_json->>'to' = 'strained'
   AND e.payload_json->'reading'->>'since' = last.since AND e.occurred_at > %(since)s
 ORDER BY e.occurred_at LIMIT 1
"""
HUB_SQL = """
SELECT payload_json->>'path' AS path, count(*) AS n, max(event_id) AS event_id, max(occurred_at) AS at
  FROM temporal_self_event WHERE source_kind = 'hub_browse' AND occurred_at > %(since)s AND occurred_at <= %(at)s
 GROUP BY 1 ORDER BY max(occurred_at) DESC LIMIT 4
"""
LABEL_SQL = """
SELECT event_id, occurred_at, label FROM temporal_self_event
 WHERE source_kind = %(kind)s AND occurred_at > %(since)s AND occurred_at <= %(at)s ORDER BY occurred_at DESC LIMIT 1
"""
# The change that won, by the id its contest row carries. The newest change can be one that was never offered.
FEELING_SQL = """
SELECT event_id, label FROM temporal_self_event
 WHERE event_id = 'feeling_transition:' || %(transition_id)s AND occurred_at <= %(at)s
"""
SCENE_SQL = """
SELECT observed_at > %(split)s AS recent, array_agg(DISTINCT l.label) AS labels
  FROM vision_scene_inventory s CROSS JOIN LATERAL jsonb_array_elements_text(s.believed_labels) AS l(label)
 WHERE s.stream_id = 'cam0' AND observed_at > %(since)s AND observed_at <= %(at)s GROUP BY 1
"""
SEEN_SQL = """
SELECT event_id, event_type, narrative, created_at FROM vision_events
 WHERE stream_id = %(stream)s AND event_type = ANY(%(types)s) AND narrative <> ''
   AND created_at > %(since)s AND created_at <= %(at)s
 ORDER BY (event_type = 'attention_worthy') DESC, created_at DESC LIMIT 1
"""


def reading_words(series: str) -> tuple[str, str]:
    """('office temp', ' °C') for 'office.temp_c'."""
    for suffix, unit in UNITS.items():
        if series.endswith(suffix):
            return " ".join(series[:-len(suffix)].replace(".", " ").replace("_", " ").split()), unit
    return " ".join(series.replace(".", " ").replace("_", " ").split()), ""


def forecast_text(series: str, row: Mapping[str, Any]) -> Found:
    name, unit = reading_words(series)
    out = " (outside its likely range)" if row.get("in_80") is False else ""
    return Found(f"{name}: I forecast {row['point']:.1f}{unit} {row['horizon_min']} min ahead and it was "
                 f"{row['actual']:.1f}{unit}{out}", f"prediction_forecast:{row['forecast_id']}",
                 {"point": row["point"], "actual": row["actual"], "horizon_min": row["horizon_min"]})


def joint_text(row: Mapping[str, Any]) -> Optional[Found]:
    shares = row.get("top_shares")
    if not isinstance(shares, Mapping) or not shares:
        return None
    top = [kv for kv in sorted(shares.items(), key=lambda kv: -float(kv[1])) if float(kv[1]) >= MIN_SHARE][:3]
    if not top:
        return None
    names = ", ".join(f"{reading_words(k)[0]} ({float(v):.0%} of the miss)" for k, v in top)
    return Found(f"several readings moved together in a way I did not forecast, mostly {names}",
                 f"prediction_joint_surprise:{row['joint_id']}", {"excess": row["excess"], "top_shares": dict(top)})


def scene_text(scene: Sequence[Mapping[str, Any]], seen: Optional[Mapping[str, Any]]) -> Optional[Found]:
    sets = {bool(r["recent"]): set(r["labels"] or []) for r in scene}
    parts = []
    evidence: dict[str, Any] = {}
    if len(sets) == 2:  # both halves were seen: an empty half is a dead camera, not a changed room
        new, gone = sorted(sets[True] - sets[False]), sorted(sets[False] - sets[True])
        if new:
            parts.append(f"newly in view: {', '.join(new[:5])}")
        if gone:
            parts.append(f"no longer in view: {', '.join(gone[:5])}")
        evidence = {"new": new, "gone": gone}
    ref = ""
    if seen is not None:
        parts.append(f"it saw: {' '.join(str(seen['narrative']).split())[:180]}")
        ref = f"vision_events:{seen['event_id']}"
    if not parts:
        return None
    return Found("the office camera's view changed; " + "; ".join(parts), ref or "vision_scene_inventory:cam0", evidence)


KNOWN = frozenset({*SERIES, *JOINT_FAMILY, *LABEL_KIND, FEELING_NODE_ID, "node:substrate.strain", "world:hub", "node:substrate.perception",
                   "node:substrate.perception_walkway"})  # the sources ``find`` can look up


async def find(conn: Any, source: str, at: datetime, transition_id: Optional[str] = None, *,
               feelings_noticed: bool = True) -> Optional[Found]:
    """The row that says what happened for ``source`` at or before ``at``, or None. ``transition_id``: the feeling change the win
    carries. A feeling win without one finds nothing while FEELING_NOTICED_ENABLED is on. With it off no win carries one, every
    stored change is offered, and the newest one is the one that won."""
    async def rows(sql: str, **p: Any) -> list[Mapping[str, Any]]:
        return await (await conn.execute(sql, {"since": at - LOOK_BACK, "at": at, **p})).fetchall()

    if source in SERIES:
        got = await rows(FORECAST_SQL, series=SERIES[source], max_h=SCORED_HORIZONS_MAX_MIN)
        return forecast_text(SERIES[source], got[0]) if got and got[0]["miss"] is not None else None
    if source in JOINT_FAMILY:
        got = await rows(JOINT_SQL, family=JOINT_FAMILY[source])
        return joint_text(got[0]) if got else None
    if source == "node:substrate.strain":
        got = await rows(STRAIN_SQL, since=at - STRAIN_LOOK_BACK)
        reasons = [str(r).replace("_", " ") for r in (got[0]["reasons"] or [])] if got else []
        return Found(f"my body went under strain at {got[0]['occurred_at']:%H:%M}Z: {', '.join(reasons[:4])}",
                     f"temporal_self_event:{got[0]['event_id']}", {"reasons": reasons}) if reasons else None
    if source == "world:hub":
        got = [r for r in await rows(HUB_SQL) if r["path"]]
        pages = ", ".join(str(r["path"]) + (f" ({r['n']} times)" if r["n"] > 1 else "") for r in got)
        return Found(f"Juniper is browsing the Hub: {pages}"[:280], f"temporal_self_event:{got[0]['event_id']}",
                     {"pages": {str(r["path"]): r["n"] for r in got}}) if got else None
    if source in LABEL_KIND:
        got = [r for r in await rows(LABEL_SQL, kind=LABEL_KIND[source]) if (r["label"] or "").strip()]
        return Found(str(got[0]["label"])[:280], f"temporal_self_event:{got[0]['event_id']}") if got else None
    if source == FEELING_NODE_ID:
        if transition_id:
            got = await rows(FEELING_SQL, transition_id=transition_id)
        else:
            got = [] if feelings_noticed else await rows(LABEL_SQL, kind="feeling_transition")
        got = [r for r in got if (r["label"] or "").strip()]
        return Found(str(got[0]["label"])[:280], f"temporal_self_event:{got[0]['event_id']}") if got else None
    if source == "node:substrate.perception":
        scene = await rows(SCENE_SQL, split=at - SCENE_NOW, since=at - SCENE_NOW - SCENE_BEFORE)
        seen = await rows(SEEN_SQL, stream="cam0", types=["visual_observation", "camera_caption", "attention_worthy"])
        return scene_text(scene, seen[0] if seen else None)
    if source == "node:substrate.perception_walkway":
        got = await rows(SEEN_SQL, stream="walkway", types=["camera_caption", "attention_worthy"])
        return Found(f"the walkway camera's view changed; it saw: {' '.join(str(got[0]['narrative']).split())[:200]}",
                     f"vision_events:{got[0]['event_id']}") if got else None
    return None

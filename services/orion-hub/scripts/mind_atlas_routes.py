"""Read-only Mind Atlas for the Inner Sky card.

The picture is the stored token partition, plus message clouds grouped on read from the
stored message contacts. Message counts and GPU seconds are other lenses. They are never added to the tokens. Doors are rails, not nodes.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Optional

from fastapi import APIRouter, HTTPException, Query

from orion.mind_atlas.contacts import GRAIN_SECONDS, floor_time
from orion.mind_atlas.message_groups import message_groups
from orion.mind_atlas.normalize import is_door, normalize_node

logger = logging.getLogger("orion-hub.mind-atlas")

router = APIRouter(prefix="/api/mind-atlas", tags=["mind-atlas"])

GRAINS = ("1h", "6h", "1d")
DEFAULT_GRAIN = "6h"
LENSES = ("tokens", "gpu", "messages")
DEFAULT_LENS = "tokens"

# The two blanks are different facts. The column unattributed_share is their sum
# and is not a substitute for either one.
NO_CORRELATION_LABEL = "no path possible: caller sends no correlation id"
UNMATCHED_LABEL = "the id had no first publisher"
PARTIAL_LABEL = "This window is partial. It is an undercount."
GAP_LABEL = "missing window (issue #5028). Not a quiet hour."
CITE_GAP_LABEL = "this kind does not stamp a correlation id (issue #4566)"
JOIN_MISS_LABEL = "no experience row for this cite"
NEAR_LABEL = "near in time, not on a path"
ORDER_LABEL = "order of arrival, not cause"
CITE_AGE_LABEL = "cite age, not a call duration"
CLOUD_BORN_NOTE = "This born is the cloud row. It is not a family-tree birth."
FROZEN_NOTE = "frozen"
NO_REGIONS_NOTE = "no regions"
REST_NOTE = "not a calm state"
LOOKED_EMPTY = "looked and attached nothing"
FAMILY_TREE = True

_LENS_FIELD = {"tokens": "work_tokens", "gpu": "work_gpu_sec", "messages": "count"}
_NEAR_SEC = 300


def lens_weight(contact: Mapping[str, Any], lens: str) -> float:
    """One lens. Tokens, GPU seconds, and message counts are never added.

    Message weight is bus traffic only. A model call's count is not a message.
    GPU weight is a hold. Token weight is prompt plus completion.
    """
    if lens not in _LENS_FIELD:
        raise ValueError(lens)
    rail = str(contact.get("rail") or "")
    if lens == "messages" and rail not in ("bus_publish", "bus_hop"):
        return 0.0
    if lens == "gpu" and rail != "gpu_hold":
        return 0.0
    if lens == "tokens" and rail not in ("", "model_call"):
        return 0.0
    return float(contact.get(_LENS_FIELD[lens]) or 0.0)


def _num(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _json(value: Any, fallback: Any) -> Any:
    if value is None:
        return fallback
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str) and value:
        try:
            return json.loads(value)
        except ValueError:
            return fallback
    return fallback


def _iso(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(value)


def _parse_time(text: Optional[str], name: str) -> Optional[datetime]:
    if text is None or text == "":
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(400, f"{name} is not a time") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _grain(value: Optional[str]) -> str:
    grain = value or DEFAULT_GRAIN
    if grain not in GRAINS:
        raise HTTPException(400, "grain is 1h, 6h, or 1d")
    return grain


def _lens(value: Optional[str]) -> str:
    lens = value or DEFAULT_LENS
    if lens not in LENSES:
        raise HTTPException(400, "lens is tokens, gpu, or messages")
    return lens


def concept_name(row: Mapping[str, Any], members: Mapping[str, Any]) -> str:
    terms = str(row.get("name_terms") or "").strip()
    if terms:
        return terms
    ranked = sorted(members, key=lambda key: (-float(members[key] or 0), key))
    picked = " · ".join(ranked[:2])
    return picked or str(row.get("concept_id") or "")


def shape_members(raw: Any) -> dict[str, float]:
    """Drop doors. A door is not a node, so it cannot be a member on the picture."""
    data = _json(raw, {})
    if not isinstance(data, dict):
        return {}
    out: dict[str, float] = {}
    for key, weight in data.items():
        if is_door(str(key)):
            continue
        name = normalize_node(str(key))
        if not name or is_door(name):
            continue
        out[name] = float(weight or 0.0)
    return out


def shape_concept(row: Mapping[str, Any]) -> dict[str, Any]:
    """One stored concept. No floor badge. A cloud's born is not a family birth."""
    members = shape_members(row.get("members"))
    level = int(row.get("level") or 0)
    event = str(row.get("event") or "")
    family = level == 0
    note = CLOUD_BORN_NOTE if level == 1 and event == "born" else None
    parents = _json(row.get("parent_ids"), [])
    if not isinstance(parents, list):
        parents = []
    concept_id = str(row.get("concept_id") or "")
    name = concept_name(row, members)
    shaped = {
        "concept_id": concept_id,
        "window_start": _iso(row.get("window_start")),
        "grain": row.get("grain"),
        "level": level,
        "name": name,
        "name_is_id": name == concept_id,
        "mass": float(row.get("mass") or 0.0),
        "event": event,
        "family_event": family,
        "event_note": note,
        "parent_ids": [str(item) for item in parents],
        "members": members,
    }
    return shaped


def shape_contact(row: Mapping[str, Any], lens: str) -> Optional[dict[str, Any]]:
    """None when either end is a door. Weight is the one lens, never a sum."""
    src_raw = str(row.get("src") or "")
    dst_raw = str(row.get("dst") or "")
    if is_door(src_raw) or is_door(dst_raw):
        return None
    src = normalize_node(src_raw)
    dst = normalize_node(dst_raw)
    if not src or not dst or is_door(src) or is_door(dst):
        return None
    rail = str(row.get("rail") or "")
    latency = _num(row.get("latency_mean_sec"))
    shaped = {
        "bucket_start": _iso(row.get("bucket_start") or row.get("window_start")),
        "rail": rail,
        "src_kind": row.get("src_kind"),
        "src": src,
        "dst_kind": row.get("dst_kind"),
        "dst": dst,
        "count": int(row.get("count") or 0),
        "work_tokens": float(row.get("work_tokens") or 0.0),
        "work_gpu_sec": float(row.get("work_gpu_sec") or 0.0),
        "latency_mean_sec": latency,
        "latency_means": CITE_AGE_LABEL if rail == "cite" else None,
        "weight": lens_weight(row, lens),
    }
    return shaped


def measure_notes(measures: Mapping[str, Any]) -> dict[str, str]:
    """Contact Q, frozen links, and rest_share each say what they are.

    rest_share is not calm. A low Q means no regions. Turnover 0 means frozen.
    """
    notes: dict[str, str] = {}
    q = _num(measures.get("contact_q"))
    if q is not None and q < 0.05:
        notes["contact_q"] = NO_REGIONS_NOTE
    turnover = measures.get("link_turnover")
    if turnover is not None and float(turnover) == 0.0:
        notes["link_turnover"] = FROZEN_NOTE
    if "rest_share" in measures:
        notes["rest_share"] = REST_NOTE
    return notes


def shape_dark_rails(raw: Any) -> list[dict[str, Any]]:
    """Copied from the window. Unlit. No edges are invented."""
    items = _json(raw, [])
    if not isinstance(items, list):
        return []
    out = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        out.append({
            "rail": item.get("rail"),
            "producer": item.get("producer"),
            "note": item.get("note"),
            "label": item.get("note") or item.get("rail"),
            "lit": False,
        })
    return out


def shape_window(row: Mapping[str, Any], concepts: list[Mapping[str, Any]], contacts: list[Mapping[str, Any]], lens: str) -> dict[str, Any]:
    measures = _json(row.get("measures"), {})
    if not isinstance(measures, dict):
        measures = {}
    rail = _json(row.get("rail_share"), {})
    if not isinstance(rail, dict):
        rail = {}
    start = row.get("window_start")
    shaped_contacts = []
    for contact in contacts:
        one = shape_contact(contact, lens)
        if one is not None:
            shaped_contacts.append(one)
    partial = bool(row.get("partial"))
    roles = measures.get("roles") if isinstance(measures.get("roles"), dict) else {}
    return {
        "gap": False,
        "window_start": _iso(start),
        "window_end": _iso(row.get("window_end")),
        "grain": row.get("grain"),
        "partial": partial,
        "partial_label": PARTIAL_LABEL if partial else None,
        "unattributed_share": _num(row.get("unattributed_share")),
        "no_correlation_share": _num(rail.get("no_correlation_share")),
        "no_correlation_label": NO_CORRELATION_LABEL,
        "unmatched_share": _num(rail.get("unmatched_share")),
        "unmatched_label": UNMATCHED_LABEL,
        "rail_share": {
            "http_door_share": _num(rail.get("http_door_share")),
            "service_share": _num(rail.get("service_share")),
            "model_tokens": _num(rail.get("model_tokens")),
            "gpu_sec": _num(rail.get("gpu_sec")),
            "message_count": _num(rail.get("message_count")),
        },
        "measures": {key: measures.get(key) for key in (
            "lens", "contact_q", "link_turnover", "events", "class_counts",
            "tract_size", "cite_depth_sec", "skipped_partial_buckets",
            "read_failures", "lonely_concepts",
        ) if key in measures or key in ("contact_q", "link_turnover")},
        "measure_notes": measure_notes(measures),
        "roles": {str(key): int(value) for key, value in roles.items()},
        "dark_rails": shape_dark_rails(row.get("dark_rails")),
        "concepts": [shape_concept(dict(concept, window_start=concept.get("window_start") or start, grain=concept.get("grain") or row.get("grain"))) for concept in concepts],
        "contacts": shaped_contacts,
        "family_tree": FAMILY_TREE,
    }


def gap_window(start: datetime, grain: str) -> dict[str, Any]:
    end = start + timedelta(seconds=GRAIN_SECONDS[grain])
    return {
        "gap": True,
        "label": GAP_LABEL,
        "window_start": _iso(start),
        "window_end": _iso(end),
        "grain": grain,
        "partial": False,
        "partial_label": None,
        "quiet": False,
        "concepts": [],
        "contacts": [],
        "dark_rails": [],
        "family_tree": FAMILY_TREE,
    }


def fill_gaps(windows: list[dict[str, Any]], grain: str) -> list[dict[str, Any]]:
    """A missing slot between stored windows is a gap, not a quiet hour."""
    if not windows:
        return []
    stamped = []
    for window in windows:
        start = _parse_time(window.get("window_start"), "window_start")
        if start is None:
            continue
        stamped.append((floor_time(start, grain), window))
    stamped.sort(key=lambda item: item[0])
    if not stamped:
        return []
    have = {start: window for start, window in stamped}
    first, last = stamped[0][0], stamped[-1][0]
    step = timedelta(seconds=GRAIN_SECONDS[grain])
    out = []
    cursor = first
    while cursor <= last:
        out.append(have.get(cursor) or gap_window(cursor, grain))
        cursor = cursor + step
    return out


def assemble_windows(rows: list[Mapping[str, Any]], concepts: list[Mapping[str, Any]], contacts: list[Mapping[str, Any]], *, grain: str, lens: str) -> dict[str, Any]:
    by_start: dict[str, list] = {}
    for concept in concepts:
        by_start.setdefault(_iso(concept.get("window_start")), []).append(concept)
    contacts_by: dict[str, list] = {}
    for contact in contacts:
        contacts_by.setdefault(_iso(contact.get("bucket_start")), []).append(contact)
    shaped = [
        shape_window(row, by_start.get(_iso(row.get("window_start")), []), contacts_by.get(_iso(row.get("window_start")), []), lens)
        for row in rows
    ]
    return {
        "grain": grain,
        "lens": lens,
        "default_grain": DEFAULT_GRAIN,
        "zoom_grain": "1h",
        "family_tree": FAMILY_TREE,
        "message_groups": message_groups(contact for window in shaped for contact in window["contacts"]),
        "windows": fill_gaps(shaped, grain),
    }


def model_work(calls: Any, enriched_at: Any) -> dict[str, Any]:
    """JSON null and a null enriched_at means the reducer has not looked.

    An empty list with enriched_at set means it looked and attached nothing.
    Do not say there was no model work before that.
    """
    if enriched_at is None:
        return {"looked": False, "say_no_model_work": False, "text": None}
    parsed = calls
    if isinstance(calls, str):
        parsed = _json(calls, None)
    if isinstance(parsed, list):
        if len(parsed) == 0:
            return {"looked": True, "say_no_model_work": True, "text": LOOKED_EMPTY}
        return {"looked": True, "say_no_model_work": False, "text": None}
    return {"looked": True, "say_no_model_work": False, "text": None}


def shape_work_list(raw: Any) -> Optional[list]:
    """A model call stays a call. A door holder is not copied out as a node name."""
    if raw is None:
        return None
    parsed = raw if isinstance(raw, list) else _json(raw, None)
    if not isinstance(parsed, list):
        return None
    out = []
    for item in parsed:
        if not isinstance(item, Mapping):
            continue
        copied = dict(item)
        holder = copied.get("holder")
        if is_door(None if holder is None else str(holder)):
            copied.pop("holder", None)
            copied["door"] = True
        out.append(copied)
    return out


def shape_step(step: Mapping[str, Any]) -> dict[str, Any]:
    """A door step is not a node, and its name is not copied onto the picture."""
    organ = step.get("organ")
    door = is_door(None if organ is None else str(organ))
    return {
        "organ": None if door else normalize_node(None if organ is None else str(organ)),
        "door": door,
        "node": not door and bool(organ),
        "channel": step.get("channel"),
        "offset_ms": step.get("offset_ms"),
    }


def shape_tract(correlation_id: str, segments: list[Mapping[str, Any]], source_rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    shaped_segments = []
    for segment in segments:
        calls = shape_work_list(segment.get("calls"))
        gpu_parsed = shape_work_list(segment.get("gpu"))
        steps = _json(segment.get("steps"), [])
        if not isinstance(steps, list):
            steps = []
        shaped_segments.append({
            "segment_started_at": _iso(segment.get("segment_started_at")),
            "ended_at": _iso(segment.get("ended_at")),
            "closed_by": segment.get("closed_by"),
            "step_count": segment.get("step_count"),
            "organ_count": segment.get("organ_count"),
            "truncated": bool(segment.get("truncated")),
            "steps": [shape_step(step) for step in steps if isinstance(step, Mapping)],
            "calls": calls if isinstance(calls, list) else None,
            "gpu": gpu_parsed if isinstance(gpu_parsed, list) else None,
            "enriched_at": _iso(segment.get("enriched_at")),
            "model_work": model_work(segment.get("calls"), segment.get("enriched_at")),
            "gpu_work": model_work(segment.get("gpu"), segment.get("enriched_at")),
        })
    sources = []
    for row in source_rows:
        event_id = str(row.get("event_id") or "")
        if not event_id:
            continue
        sources.append({
            "ref": f"experience:{event_id}",
            "event_id": event_id,
            "source_kind": row.get("source_kind"),
            "occurred_at": _iso(row.get("occurred_at")),
        })
    return {
        "correlation_id": correlation_id,
        "order_note": ORDER_LABEL,
        "segments": shaped_segments,
        "source_rows": sources,
    }


def blank_groups(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One group per cite whose kind never stamps a correlation id.

    Two cites of the same kind keep two times. A later cite must not borrow
    an earlier cite's neighbours.
    """
    by_kind: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        kind = str(row.get("source_kind") or "").strip() or "unknown-kind"
        by_kind.setdefault(kind, []).append(row)
    groups = []
    for kind, group in sorted(by_kind.items()):
        if any(row.get("correlation_id") for row in group):
            continue
        for row in group:
            when = row.get("cited_at") or row.get("occurred_at")
            event_id = str(row.get("event_id") or "")
            groups.append({
                "kind": kind,
                "when": when,
                "own": {event_id} if event_id else set(),
                "rows": [row],
            })
    return groups


def sibling_names(names: list[Any], organ: str) -> list[str]:
    """Dotted or colon suffixes of this node. They are other nodes, not this one."""
    dot = organ + "."
    colon = organ + ":"
    found = set()
    for name in names:
        text = str(name or "")
        if text.startswith(dot) or text.startswith(colon):
            found.add(text)
    return sorted(found)


def cite_gaps(rows: list[Mapping[str, Any]], neighbours: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """A kind with no correlation id is a labelled gap, not a silent end.

    Neighbours are near in time. They are not on a path.
    """
    by_kind: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        kind = str(row.get("source_kind") or "").strip() or "unknown-kind"
        by_kind.setdefault(kind, []).append(row)
    gaps = []
    for kind, group in sorted(by_kind.items()):
        if any(row.get("correlation_id") for row in group):
            continue
        when = next((row.get("cited_at") or row.get("occurred_at") for row in group), None)
        near = []
        for item in neighbours:
            near.append({
                "ref": f"experience:{item['event_id']}" if item.get("event_id") else None,
                "source_kind": item.get("source_kind"),
                "occurred_at": _iso(item.get("occurred_at")),
                "label": NEAR_LABEL,
            })
        gaps.append({
            "kind": kind,
            "label": JOIN_MISS_LABEL if kind == "unknown-kind" else CITE_GAP_LABEL,
            "cited_at": _iso(when),
            "near": near,
        })
    return gaps


def _engine():
    from scripts.self_brain_routes import _engine as hub_engine

    return hub_engine()


def _rows(sql: str, params: Mapping[str, Any], timeout_ms: Optional[int] = None) -> list[dict[str, Any]]:
    engine = _engine()
    if engine is None:
        raise HTTPException(503, "postgres_uri_not_configured")
    from sqlalchemy import text

    try:
        with engine.connect() as conn:
            if timeout_ms is not None:
                conn.execute(text(f"SET LOCAL statement_timeout = {int(timeout_ms)}"))
            found = conn.execute(text(sql), dict(params)).mappings().all()
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("mind-atlas read failed: %s", exc)
        raise HTTPException(503, "mind_atlas_read_failed") from exc
    return [dict(row) for row in found]


def _bounds(grain: str, start: Optional[datetime], end: Optional[datetime]) -> tuple[datetime, datetime]:
    if start is not None and end is not None and start >= end:
        raise HTTPException(400, "from is not before to")
    if start is None or end is None:
        span = _rows(
            "SELECT min(window_start) AS first, max(window_end) AS last "
            "FROM mind_atlas_window WHERE grain = :grain",
            {"grain": grain},
        )
        first = span[0]["first"] if span else None
        last = span[0]["last"] if span else None
        if first is None or last is None:
            now = datetime.now(timezone.utc)
            return now, now
        start = start or first
        end = end or last
    return start, end


def fetch_windows(grain: str, start: datetime, end: datetime) -> tuple[list[dict], list[dict], list[dict]]:
    params = {"grain": grain, "start": start, "end": end}
    windows = _rows(
        """
        SELECT window_start, window_end, grain, partial, unattributed_share,
               measures, rail_share, dark_rails
        FROM mind_atlas_window
        WHERE grain = :grain AND window_start >= :start AND window_start < :end
        ORDER BY window_start
        """,
        params,
    )
    concepts = _rows(
        """
        SELECT window_start, grain, concept_id, level, name_terms, name_from,
               members, mass, parent_ids, event
        FROM mind_atlas_concept
        WHERE grain = :grain AND window_start >= :start AND window_start < :end
        ORDER BY window_start, level, mass DESC
        """,
        params,
    )
    contacts = _rows(
        """
        SELECT bucket_start, grain, rail, src_kind, src, dst_kind, dst,
               count, work_tokens, work_gpu_sec, latency_mean_sec
        FROM mind_atlas_contact
        WHERE grain = :grain AND bucket_start >= :start AND bucket_start < :end
        """,
        params,
    )
    return windows, concepts, contacts


def fetch_concept(concept_id: str) -> dict[str, Any]:
    rows = _rows(
        """
        SELECT window_start, grain, concept_id, level, name_terms, name_from,
               members, mass, parent_ids, event
        FROM mind_atlas_concept
        WHERE concept_id = :concept_id
        ORDER BY window_start
        """,
        {"concept_id": concept_id},
    )
    if not rows:
        raise HTTPException(404, "no concept")
    shaped = [shape_concept(row) for row in rows]
    latest = rows[-1]
    inside_ids = _json(latest.get("parent_ids"), [])
    inside: list[dict[str, Any]] = []
    if isinstance(inside_ids, list) and inside_ids and int(latest.get("level") or 0) == 1:
        wanted = {str(item) for item in inside_ids}
        held = _rows(
            """
            SELECT window_start, grain, concept_id, level, name_terms, name_from,
                   members, mass, parent_ids, event
            FROM mind_atlas_concept
            WHERE window_start = :window_start AND grain = :grain
            ORDER BY mass DESC
            """,
            {"window_start": latest["window_start"], "grain": latest["grain"]},
        )
        inside = [shape_concept(row) for row in held if str(row.get("concept_id")) in wanted]
    return {
        "concept_id": concept_id,
        "family_tree": FAMILY_TREE,
        "rows": shaped,
        "inside": inside,
    }


def fetch_organ(organ: str, start: datetime, end: datetime, grain: str, lens: str) -> dict[str, Any]:
    name = normalize_node(organ)
    if not name or is_door(organ) or is_door(name):
        raise HTTPException(404, "doors are not nodes")
    params = {"organ": name, "start": start, "end": end, "grain": grain}
    contacts = _rows(
        """
        SELECT bucket_start, grain, rail, src_kind, src, dst_kind, dst,
               count, work_tokens, work_gpu_sec, latency_mean_sec
        FROM mind_atlas_contact
        WHERE grain = :grain AND bucket_start >= :start AND bucket_start < :end
          AND (src = :organ OR dst = :organ)
        ORDER BY bucket_start, rail
        """,
        params,
    )
    tract_sql = """
        SELECT correlation_id, segment_started_at, ended_at, step_count, organ_count
        FROM bus_tract
        WHERE segment_started_at >= :start AND segment_started_at < :end
          AND EXISTS (
            SELECT 1 FROM jsonb_array_elements(steps) AS step
            WHERE regexp_replace(lower(btrim(coalesce(step->>'organ', ''))), '^orion-', '') = :organ
          )
          AND {source_clause}
        ORDER BY segment_started_at DESC
        LIMIT 21
    """
    # A path with a source row comes first, so the last click has somewhere to land.
    # The clause is fixed text. The organ name stays a bound parameter.
    sourced = _rows(
        tract_sql.format(source_clause=(
            "EXISTS (SELECT 1 FROM temporal_self_event e "
            "WHERE e.correlation_id = bus_tract.correlation_id)"
        )),
        params,
    )
    unsourced = _rows(
        tract_sql.format(source_clause=(
            "NOT EXISTS (SELECT 1 FROM temporal_self_event e "
            "WHERE e.correlation_id = bus_tract.correlation_id)"
        )),
        params,
    )
    sourced_capped = len(sourced) > 20
    unsourced_capped = len(unsourced) > 20
    sourced = sourced[:20]
    unsourced = unsourced[:20]
    tracts = [(row, True) for row in sourced] + [(row, False) for row in unsourced]
    cites = _rows(
        """
        SELECT e.source_kind, e.correlation_id, e.occurred_at, e.event_id, u.cited_at
        FROM experience_use u
        LEFT JOIN temporal_self_event e ON e.event_id = u.event_id
        WHERE u.cited_at >= :start AND u.cited_at < :end
          AND regexp_replace(lower(btrim(coalesce(u.citing_organ, ''))), '^orion-', '') = :organ
        ORDER BY u.cited_at
        """,
        params,
    )
    sibling_rows = _rows(
        """
        SELECT src, dst
        FROM mind_atlas_contact
        WHERE grain = :grain AND bucket_start >= :start AND bucket_start < :end
          AND (
            left(src, char_length(:organ) + 1) = :organ || '.'
            OR left(src, char_length(:organ) + 1) = :organ || ':'
            OR left(dst, char_length(:organ) + 1) = :organ || '.'
            OR left(dst, char_length(:organ) + 1) = :organ || ':'
          )
        """,
        params,
    )
    siblings = sibling_names(
        [row.get("src") for row in sibling_rows] + [row.get("dst") for row in sibling_rows],
        name,
    )
    cite_gap_rows: list[dict[str, Any]] = []
    for group in blank_groups(cites):
        neighbours = []
        moment = group["when"]
        if moment is not None:
            found = _rows(
                """
                SELECT event_id, source_kind, occurred_at
                FROM temporal_self_event
                WHERE occurred_at >= :start AND occurred_at < :end
                ORDER BY occurred_at
                LIMIT 24
                """,
                {"start": moment - timedelta(seconds=_NEAR_SEC), "end": moment + timedelta(seconds=_NEAR_SEC)},
            )
            own = group["own"]
            neighbours = [row for row in found if str(row.get("event_id")) not in own][:8]
        cite_gap_rows.extend(cite_gaps(group["rows"], neighbours))
    shaped = []
    for contact in contacts:
        one = shape_contact(contact, lens)
        if one is not None:
            shaped.append(one)
    return {
        "organ": name,
        "grain": grain,
        "lens": lens,
        "contacts": shaped,
        "tracts_capped": sourced_capped or unsourced_capped,
        "tracts": [
            {
                "correlation_id": row["correlation_id"],
                "segment_started_at": _iso(row["segment_started_at"]),
                "ended_at": _iso(row["ended_at"]),
                "step_count": row["step_count"],
                "organ_count": row["organ_count"],
                "has_source": has_source,
            }
            for row, has_source in tracts
        ],
        "siblings": siblings,
        "cite_gaps": cite_gap_rows,
    }


def fetch_tract(correlation_id: str) -> dict[str, Any]:
    segments = _rows(
        """
        SELECT correlation_id, segment_started_at, ended_at, closed_by, steps,
               step_count, organ_count, truncated, calls, gpu, enriched_at
        FROM bus_tract
        WHERE correlation_id = :correlation_id
        ORDER BY segment_started_at
        LIMIT 100
        """,
        {"correlation_id": correlation_id},
    )
    if not segments:
        raise HTTPException(404, "no tract")
    sources = _rows(
        """
        SELECT event_id, source_kind, occurred_at
        FROM temporal_self_event
        WHERE correlation_id = :correlation_id
        ORDER BY occurred_at DESC
        LIMIT 13
        """,
        {"correlation_id": correlation_id},
    )
    capped = len(sources) > 12
    shaped = shape_tract(correlation_id, segments, sources[:12])
    shaped["source_capped"] = capped
    return shaped


def _windows_route(
    grain: Optional[str] = Query(default=None),
    lens: Optional[str] = Query(default=None),
    start: Optional[str] = Query(default=None, alias="from"),
    end: Optional[str] = Query(default=None, alias="to"),
) -> dict[str, Any]:
    chosen = _grain(grain)
    chosen_lens = _lens(lens)
    parsed_start = _parse_time(start, "from")
    parsed_end = _parse_time(end, "to")
    bound_start, bound_end = _bounds(chosen, parsed_start, parsed_end)
    rows, concepts, contacts = fetch_windows(chosen, bound_start, bound_end)
    return assemble_windows(rows, concepts, contacts, grain=chosen, lens=chosen_lens)


router.add_api_route("/windows", _windows_route, methods=["GET"])


@router.get("/concept/{concept_id:path}")
def concept(concept_id: str) -> dict[str, Any]:
    ident = concept_id.strip()
    if not ident:
        raise HTTPException(404, "no concept")
    return fetch_concept(ident)


@router.get("/organ/{organ:path}")
def organ(
    organ: str,
    grain: Optional[str] = Query(default=None),
    lens: Optional[str] = Query(default=None),
    start: Optional[str] = Query(default=None, alias="from"),
    end: Optional[str] = Query(default=None, alias="to"),
) -> dict[str, Any]:
    if is_door(organ) or is_door(normalize_node(organ)):
        raise HTTPException(404, "doors are not nodes")
    chosen = _grain(grain)
    chosen_lens = _lens(lens)
    parsed_start = _parse_time(start, "from")
    parsed_end = _parse_time(end, "to")
    bound_start, bound_end = _bounds(chosen, parsed_start, parsed_end)
    return fetch_organ(organ, bound_start, bound_end, chosen, chosen_lens)


@router.get("/tract/{correlation_id:path}")
def tract(correlation_id: str) -> dict[str, Any]:
    ident = correlation_id.strip()
    if not ident:
        raise HTTPException(404, "no tract")
    return fetch_tract(ident)

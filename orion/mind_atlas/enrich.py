"""Attach model calls and GPU holds to a closed thought path.

The path keeps this work after the source tables are pruned. An empty list
means the join was run and found nothing. A path with no enriched_at has
not been looked at yet.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone


def first_publishers(tracts: list[dict]) -> dict[str, tuple[str, str]]:
    """Earliest step of the earliest segment for each correlation id."""
    best: dict[str, tuple] = {}
    for tract in tracts:
        cid = (tract.get("correlation_id") or "").strip()
        steps = tract.get("steps") or []
        if not cid or not steps:
            continue
        started = tract.get("segment_started_at")
        first = min(steps, key=lambda step: int(step.get("offset_ms") or 0))
        organ = first.get("organ") or ""
        channel = first.get("channel") or ""
        key = (started, int(first.get("offset_ms") or 0))
        current = best.get(cid)
        if current is None or key < current[0]:
            best[cid] = (key, organ, channel)
    return {cid: (organ, channel) for cid, (_, organ, channel) in best.items()}


def enrich_tracts(tracts: list[dict], calls: list[dict], gpu_events: list[dict]) -> list[dict]:
    """One update per tract that has not been enriched yet."""
    calls_by: dict[str, list] = defaultdict(list)
    for call in calls:
        cid = (call.get("correlation_id") or "").strip()
        if cid:
            calls_by[cid].append(call)
    gpu_by: dict[str, list] = defaultdict(list)
    for event in gpu_events:
        if (event.get("event") or "") != "released":
            continue
        cid = (event.get("turn_correlation_id") or "").strip()
        if cid:
            gpu_by[cid].append(event)
    updates = []
    for tract in tracts:
        if tract.get("enriched_at"):
            continue
        cid = (tract.get("correlation_id") or "").strip()
        if not cid:
            continue
        start = tract.get("segment_started_at")
        end = tract.get("ended_at")
        kept_calls = []
        for call in calls_by.get(cid, []):
            if not _inside(call.get("recorded_at"), start, end):
                continue
            kept_calls.append({
                "call_id": call.get("call_id"),
                "model": call.get("model"),
                "prompt_tokens": int(call.get("prompt_tokens") or 0),
                "completion_tokens": int(call.get("completion_tokens") or 0),
                "holder": call.get("holder"),
            })
        kept_gpu = []
        for event in gpu_by.get(cid, []):
            if not _inside(event.get("generated_at"), start, end):
                continue
            kept_gpu.append({
                "lease_id": event.get("lease_id") or event.get("event_id"),
                "held_sec": float(event.get("held_ms") or 0.0) / 1000.0,
                "holder": event.get("holder"),
                "lane": (event.get("role") or event.get("work_class") or "") or "unspecified",
            })
        updates.append({
            "correlation_id": cid,
            "segment_started_at": start,
            "calls": kept_calls,
            "gpu": kept_gpu,
        })
    return updates


def _inside(value, start, end) -> bool:
    """True when a stamp falls inside the path, or when one of the times is missing.

    A reused correlation id opens a new path. Work from the other path stays there.
    """
    stamp = _time(value)
    opened = _time(start)
    closed = _time(end)
    if stamp is None or opened is None or closed is None:
        return True
    return opened <= stamp <= closed


def _time(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        ts = value
    else:
        try:
            ts = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)

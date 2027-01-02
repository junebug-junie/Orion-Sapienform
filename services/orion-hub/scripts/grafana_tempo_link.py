"""Grafana Explore deep links for Tempo trace-id search (spec Phase 1).

Explore URLs include ``orgId`` (default from ``HUB_OTEL_GRAFANA_ORG_ID``) for
single-org setups; set the env when the Tempo datasource lives in another org.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

from .otel_trace_id import is_valid_otel_trace_id, normalize_otel_trace_id

GRAFANA_EXPLORE_DEFAULT_ORG_ID = 1
# Live Tempo 2027-01-02: /status/config reports block_retention 336h. The yaml
# file omits the line, so that value is Tempo's running default. A 15-minute
# window misses a finished turn once Hub's five-minute cache has dropped it.
_AROUND_BEFORE = timedelta(hours=2)
_AROUND_AFTER = timedelta(hours=6)


def _as_utc(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        stamp = value
    elif isinstance(value, (int, float)):
        stamp = datetime.fromtimestamp(float(value), tz=timezone.utc)
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            stamp = datetime.fromisoformat(text)
        except ValueError:
            try:
                stamp = datetime.fromtimestamp(float(text), tz=timezone.utc)
            except ValueError:
                return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


def build_grafana_tempo_trace_explore_url(
    *,
    grafana_base_url: str,
    trace_id: str,
    datasource_uid: str = "tempo",
    grafana_org_id: int = GRAFANA_EXPLORE_DEFAULT_ORG_ID,
    around: Any = None,
) -> str | None:
    """Return Explore URL for Tempo trace-by-id, or None if trace id is invalid."""
    tid = normalize_otel_trace_id(trace_id)
    if not is_valid_otel_trace_id(tid):
        return None
    base = grafana_base_url.strip().rstrip("/")
    if not base:
        return None
    stamp = _as_utc(around)
    if stamp is None:
        time_range = {"from": "now-14d", "to": "now"}
    else:
        start = stamp - _AROUND_BEFORE
        end = stamp + _AROUND_AFTER
        time_range = {
            "from": str(int(start.timestamp() * 1000)),
            "to": str(int(end.timestamp() * 1000)),
        }
    left = {
        "datasource": datasource_uid,
        "queries": [{"query": tid, "queryType": "traceId"}],
        "range": time_range,
    }
    encoded = quote(json.dumps(left, separators=(",", ":")))
    return f"{base}/explore?orgId={int(grafana_org_id)}&left={encoded}"

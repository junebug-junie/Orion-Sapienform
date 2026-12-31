"""GET /rhythm/clocks — the registry plus stored measures (Layer A1).

The store is the checkpointer pool. When that pool is not open the routes
answer 503. Tests replace ``get_rhythm_store``.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from orion.rhythm.measure import coverage_share, is_partial_coverage
from orion.rhythm.registry import ClockEntry, load_clock_registry
from orion.rhythm.store import PgRhythmStore

router = APIRouter()


def get_rhythm_store() -> PgRhythmStore:
    from app import main

    pool = main._checkpointer_cm
    if pool is None:
        raise HTTPException(status_code=503, detail="rhythm store is not open")
    return PgRhythmStore(pool)


# Sentinel: a caller that omits the measure does not want a status.
_OMIT_MEASURE = object()


def _measure_status(entry: ClockEntry, measure: dict[str, Any] | None) -> str:
    """How to read one stored window.

    ``uninstrumented`` is the source, even when a skip row is stored.
    ``skipped`` is a row with a reason. ``silent`` is a real query that came
    back burst or with fewer than two ticks. ``measured`` has a period.
    """
    source = entry.source
    if source.table == "UNVERIFIED" or source.time_column == "UNVERIFIED":
        return "uninstrumented"
    if not measure:
        return "no_row"
    if measure.get("skip_reason"):
        return "skipped"
    tick_count = int(measure.get("tick_count") or 0)
    if measure.get("burst") or tick_count < 2:
        return "silent"
    return "measured"


def clock_payload(
    entry: ClockEntry,
    measure: dict[str, Any] | None | object = _OMIT_MEASURE,
) -> dict[str, Any]:
    source = entry.source
    payload: dict[str, Any] = {
        "id": entry.id,
        "organ": entry.organ,
        "band": entry.band,
        "configured_sec": entry.configured_sec,
        "configured_from": entry.configured_from,
        "notes": entry.notes,
        "source": {
            "table": source.table,
            "time_column": source.time_column,
            "tick_key": source.tick_key,
            "filter_sql": source.filter_sql,
            "temporal_source_kind": source.temporal_source_kind,
        },
    }
    if measure is _OMIT_MEASURE:
        return payload
    row = measure if isinstance(measure, dict) else None
    payload["measure_status"] = _measure_status(entry, row)
    if row is not None:
        payload["tick_count"] = row.get("tick_count")
        payload["burst"] = row.get("burst")
        payload["skip_reason"] = row.get("skip_reason")
        share = row.get("coverage_share")
        if share is None:
            share = coverage_share(
                row.get("source_coverage_sec"), row.get("window_length_sec")
            )
        partial = row.get("partial_coverage")
        if partial is None:
            partial = is_partial_coverage(
                row.get("source_coverage_sec"),
                row.get("window_length_sec"),
                burst=bool(row.get("burst")),
                skip_reason=row.get("skip_reason"),
            )
        payload["coverage_share"] = share
        payload["partial_coverage"] = bool(partial)
    return payload


def census_emit_enabled() -> bool:
    """Whether the chronicle may insert ``rhythm_measure``. Read from settings.

    Orion cannot see the host ``.env``. This flag is the surface they can GET.
    """
    from app.settings import get_settings

    return bool(get_settings().rhythm_census_emit_enabled)


@router.get("/rhythm/clocks")
async def list_clocks(store: PgRhythmStore = Depends(get_rhythm_store)) -> dict[str, Any]:
    """Every registry clock, and its latest measure (null when none is stored)."""
    registry = load_clock_registry()
    measures = await store.latest_measures(list(registry.clocks))
    return {
        "census_emit_enabled": census_emit_enabled(),
        "clocks": [
            clock_payload(entry, measures.get(entry.id))
            for entry in registry.clocks.values()
        ],
        "measures": measures,
    }


@router.get("/rhythm/clocks/{clock_id}")
async def one_clock(
    clock_id: str,
    limit: int = Query(14, ge=1, le=366),
    store: PgRhythmStore = Depends(get_rhythm_store),
) -> dict[str, Any]:
    """One clock and its recent measures, newest window first. Default last 14."""
    registry = load_clock_registry()
    entry = registry.clocks.get(clock_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"unknown clock {clock_id}")
    measures = await store.recent_measures(clock_id, limit)
    latest = measures[0] if measures else None
    return {
        "clock": clock_payload(entry, latest),
        "measures": measures,
    }

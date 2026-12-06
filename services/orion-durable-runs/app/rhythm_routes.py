"""GET /rhythm/clocks — the registry plus stored measures (Layer A1).

The store is the checkpointer pool. When that pool is not open the routes
answer 503. Tests replace ``get_rhythm_store``.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from orion.rhythm.registry import ClockEntry, load_clock_registry
from orion.rhythm.store import PgRhythmStore

router = APIRouter()


def get_rhythm_store() -> PgRhythmStore:
    from app import main

    pool = main._checkpointer_cm
    if pool is None:
        raise HTTPException(status_code=503, detail="rhythm store is not open")
    return PgRhythmStore(pool)


def _measure_status(entry: ClockEntry, measure_present: bool) -> str:
    source = entry.source
    if source.table == "UNVERIFIED" or source.time_column == "UNVERIFIED":
        return "uninstrumented"
    if not measure_present:
        return "no_row"
    return "measured"


def clock_payload(entry: ClockEntry, *, measure_present: bool | None = None) -> dict[str, Any]:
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
    if measure_present is not None:
        payload["measure_status"] = _measure_status(entry, measure_present)
    return payload


@router.get("/rhythm/clocks")
async def list_clocks(store: PgRhythmStore = Depends(get_rhythm_store)) -> dict[str, Any]:
    """Every registry clock, and its latest measure (null when none is stored)."""
    registry = load_clock_registry()
    measures = await store.latest_measures(list(registry.clocks))
    return {
        "clocks": [
            clock_payload(entry, measure_present=measures.get(entry.id) is not None)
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
    return {
        "clock": clock_payload(entry, measure_present=bool(measures)),
        "measures": measures,
    }

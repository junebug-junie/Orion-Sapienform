"""Read-only body voyage & interactive lens routes for the Inner Sky Body tab.

Reads ONLY the structure-only carried atlas cache file (``HUB_BODY_LENS_CACHE_PATH``,
default ``/mnt/orion-fcc/body_lens/atlas_latest.json``, outside ``self/``).
Hub never rebuilds the atlas and never opens or names any
self ledger. A missing or failed cache is UNREAD, never an empty body. A cache older than
36 hours is still drawn with ``cache_stale: true`` so the page prints a not-current banner.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from orion.body_atlas.cache import (
    STALE_HOURS,
    BodyLensCacheV1,
    read_cache,
    snapshot_from_cached,
)
from orion.body_atlas.lenses import (
    CARRIED_CUTOVER_DATE,
    DEFAULT_PROJECTION,
    LensError,
    LensSpecV1,
    build_lens,
)
from orion.body_atlas.voyage import build_voyage

from .settings import settings

router = APIRouter(prefix="/api/inner-sky", tags=["inner-sky"])

_NO_CACHE = {"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0", "Pragma": "no-cache"}


def _cache_path() -> Path:
    raw = str(getattr(settings, "HUB_BODY_LENS_CACHE_PATH", "") or "").strip()
    return Path(raw or "/mnt/orion-fcc/body_lens/atlas_latest.json")


def _unread_voyage(detail: str, *, cache_status: str = "unread",
                   cache_written_at: str | None = None,
                   cache_age_hours: float | None = None,
                   cache_stale: bool = False) -> dict[str, Any]:
    return {
        "schema_version": "body_voyage.v1",
        "source": "unread",
        "atlas_as_of": None,
        "cache_as_of": None,
        "cache_written_at": cache_written_at,
        "cache_age_hours": cache_age_hours,
        "cache_stale": cache_stale,
        "cache_stale_threshold_hours": STALE_HOURS,
        "cache_status": cache_status,
        "cache_detail": detail,
        "cutover_date": CARRIED_CUTOVER_DATE,
        "available_moments": [],
        "unread": [{"source": "body_lens_cache", "detail": detail, "status": "unread"}],
        "frames": [],
    }


def _moments_summary(cache: BodyLensCacheV1) -> list[dict[str, Any]]:
    return [
        {
            "episode": s.episode,
            "taken_at": s.taken_at,
            "date": s.taken_at[:10],
            "id_space": s.id_space,
            "default_visible": s.taken_at[:10] >= CARRIED_CUTOVER_DATE,
        }
        for s in cache.snapshots
    ]


def _snapshot_dicts_for_voyage(cache: BodyLensCacheV1) -> list[dict[str, Any]]:
    return [
        {
            "episode": s.episode,
            "taken_at": s.taken_at,
            "atlas_as_of": s.atlas_as_of,
            "id_space": s.id_space,
            "parts": dict(s.parts),
            "organs": [{"organ_id": o["organ_id"], "members": list(o.get("members") or [])}
                       for o in s.organs if o.get("organ_id")],
        }
        for s in cache.snapshots
    ]


def _load_valid_cache() -> tuple[BodyLensCacheV1 | None, float | None, bool, str]:
    path = _cache_path()
    cache, age_h, is_stale = read_cache(path)
    if cache is None:
        return None, None, False, f"cache missing or unreadable ({path.name})"
    if cache.atlas is None:
        return None, age_h, is_stale, cache.detail or "cache has no atlas (last rebuild UNREAD)"
    return cache, age_h, is_stale, cache.detail


@router.get("/body-voyage")
async def body_voyage() -> JSONResponse:
    cache, age_h, is_stale, detail = _load_valid_cache()
    if cache is None or cache.atlas is None:
        return JSONResponse(
            content=_unread_voyage(detail, cache_age_hours=age_h, cache_stale=is_stale),
            headers=_NO_CACHE,
        )
    snaps = _snapshot_dicts_for_voyage(cache)
    payload = build_voyage(
        cache.atlas,
        reading=cache.capacities,
        snapshot=snaps[-1] if snaps else None,
        snapshots=snaps,
    )
    payload["source"] = "cache"
    payload["cache_as_of"] = cache.atlas_as_of
    payload["cache_written_at"] = cache.written_at
    payload["cache_age_hours"] = age_h
    payload["cache_stale"] = is_stale
    payload["cache_stale_threshold_hours"] = STALE_HOURS
    payload["cache_status"] = cache.status
    payload["cache_detail"] = detail
    payload["cutover_date"] = CARRIED_CUTOVER_DATE
    payload["available_moments"] = _moments_summary(cache)
    if cache.status == "unread" and detail:
        payload["unread"] = list(payload.get("unread") or []) + [
            {"source": "cache_refresh", "detail": detail, "status": "unread"}
        ]
    return JSONResponse(content=payload, headers=_NO_CACHE)


@router.get("/body-lens")
async def body_lens(
    rung: str = Query(..., description="parts | flows | organs | capacities | portrait"),
    projection: str | None = Query(None, description="structure | placement | status | time | vsm"),
    focus_id: str | None = Query(None, description="Optional stable node id to focus"),
    at: str = Query("now", description="'now' or a cached snapshot date/timestamp"),
    join_at: str | None = Query(None, description="Second moment for time projection"),
) -> JSONResponse:
    cache, age_h, is_stale, detail = _load_valid_cache()
    if cache is None or cache.atlas is None:
        return JSONResponse(
            status_code=503,
            content={
                "schema_version": "body_lens.v1",
                "source": "unread",
                "detail": detail,
                "unread": [{"source": "body_lens_cache", "detail": detail}],
            },
            headers=_NO_CACHE,
        )

    if at and at != "now":
        return JSONResponse(
            status_code=400,
            content={
                "detail": f"single-moment historical at={at!r} is not supported yet; use at=now with projection=time and join_at={at}",
                "rung": rung,
                "projection": projection or DEFAULT_PROJECTION.get(rung, "structure"),
            },
            headers=_NO_CACHE,
        )

    eff_projection = projection or DEFAULT_PROJECTION.get(rung, "structure")
    past_snap = None
    past_space = None
    eff_join_at = join_at

    if eff_projection == "time":
        if rung in ("flows", "capacities", "portrait") and not eff_join_at:
            eff_join_at = "none"
        elif eff_join_at:
            matched = next(
                (s for s in reversed(cache.snapshots)
                 if s.taken_at == eff_join_at or s.episode == eff_join_at or s.taken_at.startswith(eff_join_at)),
                None,
            )
            if matched is not None:
                past_snap = snapshot_from_cached(matched)
                past_space = matched.id_space
                eff_join_at = matched.taken_at
        elif cache.snapshots:
            carried = [s for s in cache.snapshots if s.id_space == "carried"]
            chosen = carried[-1] if carried else cache.snapshots[-1]
            past_snap = snapshot_from_cached(chosen)
            past_space = chosen.id_space
            eff_join_at = chosen.taken_at

    try:
        spec = LensSpecV1.model_construct(
            rung=rung,
            projection=eff_projection,
            focus_id=focus_id or None,
            at=at or "now",
            join_at=eff_join_at,
        )
        lens = build_lens(
            cache.atlas,
            spec,
            capacities=cache.capacities,
            past=past_snap,
            id_space=cache.id_space,
            past_id_space=past_space,
        )
    except (LensError, ValueError) as exc:
        return JSONResponse(
            status_code=400,
            content={"detail": str(exc), "rung": rung, "projection": eff_projection},
            headers=_NO_CACHE,
        )

    body = lens.model_dump(mode="json")
    body["source"] = "cache"
    body["cache_as_of"] = cache.atlas_as_of
    body["cache_written_at"] = cache.written_at
    body["cache_age_hours"] = age_h
    body["cache_stale"] = is_stale
    body["cache_stale_threshold_hours"] = STALE_HOURS
    body["cache_status"] = cache.status
    body["cache_detail"] = detail
    body["cutover_date"] = CARRIED_CUTOVER_DATE
    body["available_moments"] = _moments_summary(cache)
    if cache.status == "unread" and detail:
        body["unread"] = list(body.get("unread") or []) + [
            {"source": "cache_refresh", "detail": detail}
        ]
    return JSONResponse(content=body, headers=_NO_CACHE)

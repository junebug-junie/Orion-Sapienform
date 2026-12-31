"""Read-only body voyage & interactive lens routes for the Inner Sky Body tab.

Reads ONLY the structure-only carried atlas cache file (``HUB_BODY_LENS_CACHE_PATH``,
default ``/mnt/orion-fcc/body_lens/atlas_latest.json``, outside ``self/``).
Hub never rebuilds the atlas and never opens or names any
self ledger. A missing or failed cache is UNREAD, never an empty body, and says why (missing, malformed, or written
by a build whose models differ). A cache older than 36 hours is still drawn with ``cache_stale: true`` so the page
prints a not-current banner.

The parsed file is kept until the writer replaces it. The routes are plain functions, so the first parse runs on a
worker thread and not on Hub's event loop.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from orion.body_atlas.cache_read import (
    STALE_HOURS,
    BodyLensCacheV1,
    CachedSnapshotV1,
    archive_days,
    read_archive_day,
    read_cache_why,
)
from orion.body_atlas.lenses import (
    CARRIED_CUTOVER_DATE,
    DEFAULT_PROJECTION,
    LensError,
    LensSpecV1,
    build_lens,
    build_past_lens,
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


def _archive_summary() -> list[str]:
    """Days the flows and capacities rungs can be joined across (the daily archive, Patch 6)."""
    return archive_days(_cache_path())


def _past_of(entry: CachedSnapshotV1) -> dict[str, Any]:
    """A cached day in the shape ``build_lens`` takes. There is no name in the cache to carry."""
    return {
        "episode": entry.episode,
        "taken_at": entry.taken_at,
        "atlas_as_of": entry.atlas_as_of,
        "parts": dict(entry.parts),
        "organs": [{"organ_id": o["organ_id"], "members": list(o.get("members") or [])}
                   for o in entry.organs if o.get("organ_id")],
    }


def _extra_unread(cache: BodyLensCacheV1, detail: str) -> list[dict[str, str]]:
    """What the file itself could not read: the last refresh, or the ledgers behind the Time frame."""
    out = []
    if cache.status == "unread" and detail:
        out.append({"source": "cache_refresh", "detail": detail, "status": "unread"})
    if cache.history_status != "read":
        out.append({"source": "body_history", "detail": cache.history_detail, "status": cache.history_status})
    return out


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


def _tab_enabled() -> bool:
    return bool(getattr(settings, "HUB_BODY_TAB_ENABLED", True))


def _disabled_response() -> JSONResponse:
    return JSONResponse(
        status_code=404,
        content={"detail": "Body tab is disabled (HUB_BODY_TAB_ENABLED=false)", "disabled": True},
        headers=_NO_CACHE,
    )


def _load_valid_cache() -> tuple[BodyLensCacheV1 | None, float | None, bool, str]:
    cache, age_h, is_stale, why = read_cache_why(_cache_path(), reuse=True)
    if cache is None:
        return None, None, False, why
    if cache.atlas is None:
        return None, age_h, is_stale, cache.detail or "cache has no atlas (last rebuild UNREAD)"
    return cache, age_h, is_stale, cache.detail


@router.get("/body-voyage")
def body_voyage() -> JSONResponse:
    if not _tab_enabled():
        return _disabled_response()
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
        snapshots_total=max(len(cache.snapshots), cache.snapshots_total),
        id_space=cache.id_space,
        words=cache.words,
    )
    payload["source"] = "cache"
    payload["archive_days"] = _archive_summary()
    payload["cache_as_of"] = cache.atlas_as_of
    payload["cache_written_at"] = cache.written_at
    payload["cache_age_hours"] = age_h
    payload["cache_stale"] = is_stale
    payload["cache_stale_threshold_hours"] = STALE_HOURS
    payload["cache_status"] = cache.status
    payload["cache_detail"] = detail
    payload["cutover_date"] = CARRIED_CUTOVER_DATE
    payload["available_moments"] = _moments_summary(cache)
    extra = _extra_unread(cache, detail)
    payload["unread"] = list(payload.get("unread") or []) + extra
    if cache.history_status == "unread" and payload.get("frames"):
        time_frame = payload["frames"][-1]
        time_frame["unread"] = list(time_frame["unread"]) + extra
        time_frame["note"] = f"UNREAD: the earlier days could not be read ({cache.history_detail})."
    return JSONResponse(content=payload, headers=_NO_CACHE)


@router.get("/body-lens")
def body_lens(
    rung: str = Query(..., description="parts | flows | organs | capacities | portrait"),
    projection: str | None = Query(None, description="structure | placement | status | time | vsm"),
    focus_id: str | None = Query(None, description="Optional stable node id to focus"),
    at: str = Query("now", description="'now' or a cached snapshot date/timestamp"),
    join_at: str | None = Query(None, description="Second moment for time projection"),
) -> JSONResponse:
    if not _tab_enabled():
        return _disabled_response()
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

    eff_projection = projection or DEFAULT_PROJECTION.get(rung, "structure")
    if at and at != "now":
        return _one_past_day(cache, rung, eff_projection, focus_id, at, age_h, is_stale, detail)
    past_snap = None
    past_space = None
    eff_join_at = join_at

    past_atlas = None
    past_capacities = None
    if eff_projection == "time" and rung in ("flows", "capacities"):
        # Patch 6: these two rungs join across days through the daily archive, not the reminiscence snapshots.
        days = archive_days(_cache_path())
        today = (cache.atlas_as_of or "")[:10]
        asked = (eff_join_at or "")[:10] if eff_join_at and eff_join_at != "none" else ""
        day = asked or next((d for d in reversed(days) if d < today), "")
        if day:
            got, why = read_archive_day(_cache_path(), day)
            if got is None or got.atlas is None:
                return JSONResponse(status_code=400, content={"detail": why or f"no archived atlas for {day}",
                                                              "rung": rung, "projection": eff_projection},
                                    headers=_NO_CACHE)
            past_atlas, past_capacities, past_space, eff_join_at = got.atlas, got.capacities, got.id_space, day
        else:
            eff_join_at = "none"
    elif eff_projection == "time":
        if rung == "portrait" and not eff_join_at:
            eff_join_at = "none"
        elif eff_join_at:
            matched = next(
                (s for s in reversed(cache.snapshots)
                 if s.taken_at == eff_join_at or s.episode == eff_join_at or s.taken_at.startswith(eff_join_at)),
                None,
            )
            if matched is not None:
                past_snap = _past_of(matched)
                past_space = matched.id_space
                eff_join_at = matched.taken_at
        elif cache.snapshots:
            carried = [s for s in cache.snapshots if s.id_space == "carried"]
            chosen = carried[-1] if carried else cache.snapshots[-1]
            past_snap = _past_of(chosen)
            past_space = chosen.id_space
            eff_join_at = chosen.taken_at
        else:
            eff_join_at = "none"  # no earlier day in the cache: the lens answers UNREAD, not a refusal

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
            past_atlas=past_atlas,
            past_capacities=past_capacities,
            words=cache.words,
        )
    except (LensError, ValueError) as exc:
        return JSONResponse(
            status_code=400,
            content={"detail": str(exc), "rung": rung, "projection": eff_projection},
            headers=_NO_CACHE,
        )

    return JSONResponse(content=_decorate(lens, cache, age_h, is_stale, detail, eff_projection, rung),
                        headers=_NO_CACHE)


def _decorate(lens: Any, cache: BodyLensCacheV1, age_h: float | None, is_stale: bool, detail: str,
              eff_projection: str, rung: str) -> dict[str, Any]:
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
    body["archive_days"] = _archive_summary()
    if (body.get("spec") or {}).get("at", "now") == "now":  # the last refresh says nothing about an earlier day
        body["unread"] = list(body.get("unread") or []) + _extra_unread(cache, detail)
    if eff_projection == "time" and rung in ("parts", "organs"):
        days_total = max(len(cache.snapshots), cache.snapshots_total)
        if days_total > 0:
            body["counts"] = list(body.get("counts") or []) + [{
                "what": "days",
                "shown": len(cache.snapshots),
                "total": days_total,
                "picked_by": f"newest {len(cache.snapshots)} days",
            }]
        if cache.history_status == "unread":
            body["note"] = f"UNREAD: the earlier days could not be read ({cache.history_detail})."
    return body


def _one_past_day(cache: BodyLensCacheV1, rung: str, projection: str, focus_id: str | None, at: str,
                  age_h: float | None, is_stale: bool, detail: str) -> JSONResponse:
    """``at=<day>``: one earlier day on its own. The daily archive draws every rung; a reminiscence snapshot alone
    draws parts and organs. A day neither holds is a 400 that says so."""
    day = str(at)[:10]
    bad = lambda msg: JSONResponse(status_code=400, content={"detail": msg, "rung": rung, "projection": projection},  # noqa: E731
                                   headers=_NO_CACHE)
    if projection == "time":
        return bad("at=<day> is one earlier day on its own; for a change across days use projection=time with join_at")
    spec = LensSpecV1.model_construct(rung=rung, projection=projection, focus_id=focus_id or None, at=day,
                                      join_at=None)
    try:
        if day in archive_days(_cache_path()):
            got, why = read_archive_day(_cache_path(), day)
            if got is None or got.atlas is None:
                return bad(why or f"no archived atlas for {day}")
            lens = build_lens(got.atlas, spec, capacities=got.capacities, id_space=got.id_space)
        else:
            snap = next((s for s in reversed(cache.snapshots) if s.taken_at.startswith(day) or s.episode == day), None)
            if snap is None:
                return bad(f"no archived atlas or snapshot for {day}")
            lens = build_past_lens(_past_of(snap), spec, id_space=snap.id_space)
    except (LensError, ValueError) as exc:
        return bad(str(exc))
    return JSONResponse(content=_decorate(lens, cache, age_h, is_stale, detail, projection, rung), headers=_NO_CACHE)

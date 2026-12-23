"""Saved pictures of people: look at them, and delete them for good (issue #5753).

Part of the "People Orion knows" card (static/js/saved-pictures.js), for every camera.

- ``GET  /api/saved-pictures?scope=person|individual&id=...``: the pictures, newest first, and the counts.
- ``GET  /api/saved-pictures/count?scope=crop|individual|person&id=...``: what a delete would remove, read again
  right before she confirms.
- ``GET  /api/saved-pictures/unnamed``: people nobody named, by camera, last seen first.
- ``POST /api/saved-pictures/delete`` ``{scope, id}``: asks orion-sql-writer, which owns the rows and has
  orion-vision-host remove the files. Hub itself cannot do either: it may only SELECT these tables and its
  mount of the pictures is read-only.

``ok: true`` comes only from orion-sql-writer's reply that files and rows are gone. No reply is reported as no
reply, never as deleted.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field, ValidationError

from orion.core.bus.async_service import RpcNoListener
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.person_model.saved_pictures import counts_sql, crops_sql
from orion.schemas.vision import (
    SAVED_PICTURES_DELETE_CHANNEL,
    SAVED_PICTURES_DELETE_KIND,
    SAVED_PICTURES_DELETE_REPLY_PREFIX,
    VisionSavedPicturesDeleteResultV1,
    VisionSavedPicturesDeleteV1,
)

from scripts import ask_routes
from scripts.gpu_pool_routes import CSRF_HEADER_VALUE, _rpc_bus
from scripts.settings import settings

logger = logging.getLogger("orion-hub.saved_pictures")

router = APIRouter(prefix="/api/saved-pictures", tags=["saved-pictures"])

PAGE = 60
Scope = Literal["crop", "individual", "person"]

_LIST_SQL = {scope: (
    "SELECT c.crop_id, c.stream_id, c.observed_at, c.thumb_ref, c.face_thumb_ref, "
    "c.face_embedding IS NOT NULL AS face_vector FROM vision_crop_observation c "
    f"WHERE c.crop_id IN ({crops_sql(scope, '$1::text')}) "
    "AND ($3::timestamptz IS NULL OR (c.observed_at, c.crop_id) < ($3, $4::text)) "
    "ORDER BY c.observed_at DESC, c.crop_id DESC LIMIT $2")
    for scope in ("individual", "person")}
_COUNT_SQL = {scope: counts_sql(scope, "$1::text") for scope in ("crop", "individual", "person")}

# Things that belong to the person (their dog, their car) are their own groups: never deleted with the
# person, so they are listed to be deleted one at a time.
_BELONGINGS_SQL = """
SELECT i.individual_id, i.kind, i.label, i.stream_id FROM person_link l
JOIN vision_individual i ON i.individual_id = l.source_ref
WHERE l.source_kind = 'vision_belonging' AND l.revoked_at IS NULL
  AND l.person_id IN (SELECT p.person_id FROM person p WHERE $1::text IN (p.person_id, p.merged_into))
  AND EXISTS (SELECT 1 FROM vision_individual_sighting s WHERE s.individual_id = i.individual_id
              AND (s.thumb_ref IS NOT NULL OR s.face_thumb_ref IS NOT NULL))
ORDER BY lower(i.label), i.individual_id
"""

_UNNAMED_SQL = """
SELECT i.individual_id, i.stream_id, i.last_seen_at, i.sighting_count,
       s.ref AS image_ref
FROM vision_individual i
LEFT JOIN LATERAL (
  SELECT coalesce(s.face_thumb_ref, s.thumb_ref) AS ref FROM vision_individual_sighting s
  WHERE s.individual_id = i.individual_id AND (s.face_thumb_ref IS NOT NULL OR s.thumb_ref IS NOT NULL)
  ORDER BY (s.face_thumb_ref IS NOT NULL) DESC, s.ended_at DESC LIMIT 1) s ON true
WHERE i.kind = 'person' AND coalesce(btrim(i.label), '') = '' AND ($1::text IS NULL OR i.stream_id = $1)
  AND ($3::timestamptz IS NULL OR (i.last_seen_at, i.individual_id) < ($3, $4::text))
ORDER BY i.last_seen_at DESC, i.individual_id DESC LIMIT $2
"""
_UNNAMED_CAMERAS_SQL = """
SELECT stream_id, count(*) AS people FROM vision_individual
WHERE kind = 'person' AND coalesce(btrim(label), '') = '' GROUP BY 1 ORDER BY 1
"""


class DeleteBody(BaseModel):
    scope: Scope
    id: str = Field(min_length=1, max_length=300)


def _iso(value: Any) -> Optional[str]:
    if isinstance(value, datetime):
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat()
    return value


def _counts(row: Any) -> dict[str, int]:
    return {k: int(row[k]) for k in ("crops", "pictures", "face_vectors", "individuals", "unmatched")}


def _next(rows: Any, at: str, key: str) -> Optional[dict[str, Any]]:
    """Where the next page starts: after the last one shown, not at a number (deleting would shift it)."""
    return {"at": _iso(rows[-1][at]), "id": rows[-1][key]} if len(rows) == PAGE else None


@router.get("")
async def saved_pictures(request: Request, scope: Literal["individual", "person"], id: str = Query(max_length=300),
                         after_at: Optional[datetime] = None,
                         after_id: str = Query("", max_length=300)) -> dict[str, Any]:
    pool = ask_routes._pool(request)
    try:
        async with pool.acquire() as conn:
            counts = _counts(await conn.fetchrow(_COUNT_SQL[scope], id))
            rows = await conn.fetch(_LIST_SQL[scope], id, PAGE, after_at, after_id)
            belongings = await conn.fetch(_BELONGINGS_SQL, id) if scope == "person" and after_at is None else []
    except Exception as exc:
        ask_routes._raise_store_http(exc)
    return {"ok": True, "counts": counts, "next": _next(rows, "observed_at", "crop_id"),
            "crops": [{"crop_id": r["crop_id"], "camera": r["stream_id"], "at": _iso(r["observed_at"]),
                       "image_ref": r["thumb_ref"] or r["face_thumb_ref"], "face_vector": r["face_vector"]}
                      for r in rows],
            "belongings": [{"individual_id": r["individual_id"], "kind": r["kind"], "label": r["label"],
                            "camera": r["stream_id"]} for r in belongings]}


@router.get("/count")
async def count(request: Request, scope: Scope, id: str = Query(max_length=300)) -> dict[str, Any]:
    pool = ask_routes._pool(request)
    try:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(_COUNT_SQL[scope], id)
    except Exception as exc:
        ask_routes._raise_store_http(exc)
    return {"ok": True, "counts": _counts(row)}


@router.get("/unnamed")
async def unnamed(request: Request, camera: Optional[str] = Query(None, max_length=200),
                  after_at: Optional[datetime] = None,
                  after_id: str = Query("", max_length=300)) -> dict[str, Any]:
    pool = ask_routes._pool(request)
    try:
        async with pool.acquire() as conn:
            cameras = await conn.fetch(_UNNAMED_CAMERAS_SQL)
            rows = await conn.fetch(_UNNAMED_SQL, camera or None, PAGE, after_at, after_id)
    except Exception as exc:
        ask_routes._raise_store_http(exc)
    return {"ok": True, "cameras": [{"camera": r["stream_id"], "people": int(r["people"])} for r in cameras],
            "next": _next(rows, "last_seen_at", "individual_id"),
            "people": [{"individual_id": r["individual_id"], "camera": r["stream_id"], "visits": int(r["sighting_count"]),
                        "last_seen_at": _iso(r["last_seen_at"]), "image_ref": r["image_ref"]} for r in rows]}


@router.post("/delete")
async def delete(request: Request, body: DeleteBody,
                 x_requested_with: Optional[str] = Header(default=None)) -> dict[str, Any]:
    # Cannot be undone, so no other web page may send it from her browser (same guard as the GPU pool controls).
    if x_requested_with != CSRF_HEADER_VALUE or "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(403, "saved_pictures_delete_requires_hub_page")
    bus = _rpc_bus()
    reply = f"{SAVED_PICTURES_DELETE_REPLY_PREFIX}{uuid.uuid4().hex}"
    env = BaseEnvelope(kind=SAVED_PICTURES_DELETE_KIND,
                       source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION),
                       correlation_id=uuid.uuid4(), reply_to=reply,
                       payload=VisionSavedPicturesDeleteV1(scope=body.scope, target_id=body.id).model_dump(mode="json"))
    try:
        raw = await bus.rpc_request(SAVED_PICTURES_DELETE_CHANNEL, env, reply_channel=reply,
                                    timeout_sec=float(settings.HUB_SAVED_PICTURES_DELETE_TIMEOUT_SEC),
                                    health_label="saved_pictures", require_listener=True)
    except RpcNoListener as exc:
        raise HTTPException(503, "saved_pictures_delete_not_running") from exc
    except asyncio.TimeoutError as exc:
        # It may still be working: say so, never "deleted" and never "not deleted".
        raise HTTPException(504, "saved_pictures_delete_no_answer_yet") from exc
    decoded = bus.codec.decode(raw.get("data"))
    try:
        if not decoded.ok:
            raise ValueError("undecodable")
        out = VisionSavedPicturesDeleteResultV1.model_validate(decoded.envelope.payload)
    except (ValueError, ValidationError) as exc:
        raise HTTPException(502, "saved_pictures_delete_reply_undecodable") from exc
    # The target's id only: no names in the log.
    logger.info("saved_pictures_delete scope=%s id=%s ok=%s crops=%d error=%s", body.scope, body.id, out.ok,
                out.crops_deleted, out.error)
    return out.model_dump(mode="json")

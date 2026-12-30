"""Emergence graph locked-door routes and Juniper's Research Telescope (Swing 2).

Spec: docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md.

Two strictly separated sides:
  * **Orion's side (`/api/orion/emergence/...`)**: Docker-network callers from a live Hub turn ONLY
    (guarded by ``pursuit_routes._turn_mark``). Orion can knock on the door (opening one
    ``orion_ask`` card of kind ``emergence_unlock``), list/read ONLY their approved, unexpired,
    blind-stripped ``emergence_unlock`` snapshots, and list or decline Juniper's invitations.
    Never exposes raw ``emergence_sighting`` rows or projector counts.
  * **Juniper's side (`/api/asks/{id}/emergence-approve|decline`, `/api/emergence/...`, `/emergence`)**:
    Refuses Docker-network callers (``_her_page_only``) and requires ``X-Requested-With: orion-hub``
    on mutating POSTs. Approving an ask builds a scoped, ``unblinded()`` snapshot and writes one
    ``emergence_unlock`` row in the same transaction that closes the ask — which also wakes any
    ``orion_pursuit`` waiting on ``record:emergence_unlock:<unlock_id>``.

All DB calls are awaited on ``app.state.memory_pg_pool`` (never blocks the event loop).
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Optional

from fastapi import APIRouter, Header, HTTPException, Path, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from orion.emergence.door import (
    MAX_SNAPSHOT_SIGHTINGS,
    build_unlock_snapshot,
    contains_blind_experiment_mention,
    is_blind_row,
    next_hop_refs,
    sanitize_sighting_for_unlock,
    scope_sightings,
)
from orion.schemas.emergence import (
    EMERGENCE_UNLOCK_ASK_KIND,
    INVITATION_ID_RE,
    SEED_REF_RE,
    UNLOCK_ID_RE,
    EmergenceUnlockAskRequestV1,
    new_invitation_id,
    new_unlock_id,
)
from orion.schemas.orion_pursuit import ENDED_STATES, PURSUIT_ID_RE
from scripts import ask_routes
from scripts.pursuit_routes import _her_page_only, _live_reader, _turn_mark
from scripts.rest_mode_routes import CSRF_HEADER_VALUE
from scripts.settings import settings

logger = logging.getLogger("orion-hub.emergence")

router = APIRouter(tags=["emergence"])

UnlockId = Path(pattern=UNLOCK_ID_RE.pattern + "$")
InvitationId = Path(pattern=INVITATION_ID_RE.pattern + "$")
DEFAULT_ASK_TTL_DAYS = 7
#: The most visible sightings one hop of an unlock may use. Each hop looks for one more, so a cut is always seen.
SIGHTING_SCAN_LIMIT = 5000


class EmergenceDeclineBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="", max_length=400)


class EmergenceRevokeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="revoked by Juniper", max_length=400)


class EmergenceInvitationCreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed_ref: str = Field(min_length=3, max_length=256)
    note: str = Field(min_length=1, max_length=600)
    sighting_id: Optional[str] = Field(default=None, max_length=64)
    ttl_hours: Optional[int] = Field(default=None, ge=1, le=720)


class OrionInvitationDeclineBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(min_length=1, max_length=300)


def _door_enabled() -> bool:
    return bool(getattr(settings, "ORION_EMERGENCE_DOOR_ENABLED", True))


def _unlock_ttl_hours() -> int:
    raw = int(getattr(settings, "ORION_EMERGENCE_UNLOCK_TTL_HOURS", 72))
    return max(1, min(720, raw))


def _require_door_enabled() -> None:
    if not _door_enabled():
        raise HTTPException(503, "emergence_door_disabled")


def _require_hub_csrf(request: Request, x_requested_with: str | None) -> None:
    if x_requested_with != CSRF_HEADER_VALUE or "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(403, "emergence_action_requires_hub_page")


def _iso(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.isoformat()
    return str(val)


def _json_obj(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return {}


async def _read_scoped_rows(conn: Any, seed_ref: str, max_hops: int) -> tuple[list[dict[str, Any]], bool, bool]:
    """Read only the sightings reachable from the seed: ``(rows, seed_hop_cut, any_hop_cut)``."""
    rows: list[dict[str, Any]] = []
    frontier = {seed_ref}
    seen_refs = {seed_ref}
    seed_cut = any_cut = False
    for hop in range(1, max_hops + 1):
        visible: list[dict[str, Any]] = []
        # The cap counts visible rows only: a cap that blind rows helped to fill would show that they are there.
        while True:
            found = await conn.fetch(
                "SELECT sighting_id, run_id, invariant, domain_kind, seed_ref, surfaces, path_refs, "
                "       observed_at, scaffolding_account, surplus_summary, epistemic_verified, metrics "
                "FROM emergence_sighting "
                "WHERE (seed_ref = ANY($1::text[]) OR path_refs && $1::text[]) "
                "  AND NOT (sighting_id = ANY($2::text[])) "
                "ORDER BY observed_at DESC NULLS LAST, sighting_id DESC LIMIT $3",
                sorted(frontier),
                [r["sighting_id"] for r in (*rows, *visible)],
                SIGHTING_SCAN_LIMIT + 1,
            )
            page = [dict(r) for r in found]
            blind = await asyncio.to_thread(lambda: [is_blind_row(r) for r in page])
            rows.extend(r for r, hidden in zip(page, blind) if hidden)  # kept only for Juniper's withheld count
            visible.extend(r for r, hidden in zip(page, blind) if not hidden)
            if len(found) <= SIGHTING_SCAN_LIMIT or len(visible) > SIGHTING_SCAN_LIMIT:
                break
        if len(visible) > SIGHTING_SCAN_LIMIT:
            any_cut = True
            seed_cut = seed_cut or hop == 1
        new = visible[:SIGHTING_SCAN_LIMIT]
        rows.extend(new)
        frontier = await asyncio.to_thread(next_hop_refs, new, seen_refs)
        seen_refs |= frontier
        if not frontier:
            break
    return rows, seed_cut, any_cut


async def _expire_stale_rows(conn: Any, now: datetime) -> None:
    """Lazily close unlocks that passed TTL or whose linked pursuit ended, plus expired invitations."""
    await conn.execute(
        "UPDATE emergence_unlock "
        "SET status = 'expired', closed_at = COALESCE(closed_at, $1), closed_reason = COALESCE(closed_reason, 'ttl_elapsed') "
        "WHERE status = 'open' AND expires_at <= $1",
        now,
    )
    await conn.execute(
        "UPDATE emergence_unlock u "
        "SET status = 'closed', closed_at = COALESCE(u.closed_at, $1), closed_reason = COALESCE(u.closed_reason, 'pursuit_ended') "
        "FROM orion_pursuit p "
        "WHERE u.status = 'open' AND u.pursuit_id IS NOT NULL "
        "  AND p.pursuit_id = u.pursuit_id AND p.state = ANY($2::text[])",
        now,
        list(ENDED_STATES),
    )
    await conn.execute(
        "UPDATE emergence_invitation "
        "SET status = 'expired', closed_at = COALESCE(closed_at, $1) "
        "WHERE status = 'open' AND expires_at <= $1",
        now,
    )


# ---------------------------------------------------------------------------
# Orion's side (Docker-network live turn ONLY)
# ---------------------------------------------------------------------------


@router.post("/api/orion/emergence/ask")
async def orion_knock(req: EmergenceUnlockAskRequestV1, request: Request) -> dict[str, Any]:
    """Orion knocks on the locked door from a live turn -> opens one 'Orion is asking' card in Hub."""
    _require_door_enabled()
    mark, why = _turn_mark(request, req.turn_id)
    if mark is None:
        raise HTTPException(403, why or "live_turn_required")
    if contains_blind_experiment_mention(req.seed_ref):
        raise HTTPException(403, "seed_ref_blind_blocked")

    pool = ask_routes._pool(request)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(days=DEFAULT_ASK_TTL_DAYS)
    question = (
        f"Unlock emergence sightings around {req.seed_ref} (up to {req.max_hops} hops)? "
        f"Why I am asking: {req.because}"
    )

    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                # Idempotent: reuse an existing open ask for the same seed_ref rather than spamming Juniper.
                existing = await conn.fetchrow(
                    "SELECT ask_id, answer_detail FROM orion_ask "
                    "WHERE source_kind = $1 AND source_ref = $2 AND status = 'open' "
                    "  AND (expires_at IS NULL OR expires_at > $3) "
                    "ORDER BY created_at DESC LIMIT 1",
                    EMERGENCE_UNLOCK_ASK_KIND,
                    req.seed_ref,
                    now,
                )
                if existing is not None:
                    detail = _json_obj(existing["answer_detail"])
                    unlock_id = str(detail.get("unlock_id") or "")
                    return {
                        "ok": True,
                        "status": "already_open",
                        "ask_id": existing["ask_id"],
                        "unlock_id": unlock_id,
                        "seed_ref": req.seed_ref,
                        "max_hops": int(detail.get("max_hops") or req.max_hops),
                        "pursuit_hint": (
                            f"python -P -m orion.dig pursue \"Explore emergence unlock {req.seed_ref}\" "
                            f"--about question --because \"{req.because[:120]}\" --ref emergence_unlock:{unlock_id}"
                            if unlock_id else ""
                        ),
                    }

                ask_id = f"emgask_{uuid.uuid4().hex[:12]}"
                unlock_id = new_unlock_id()
                detail = {
                    "unlock_id": unlock_id,
                    "seed_ref": req.seed_ref,
                    "max_hops": req.max_hops,
                    "because": req.because,
                    "turn_id": req.turn_id,
                    "pursuit_id": req.pursuit_id,
                    "invitation_id": req.invitation_id,
                }
                await conn.execute(
                    "INSERT INTO orion_ask "
                    "(ask_id, asked_of, question, evidence_refs, image_refs, status, created_at, expires_at, "
                    " source_kind, source_ref, answer_detail) "
                    "VALUES ($1, 'juniper', $2, $3::jsonb, '[]'::jsonb, 'open', $4, $5, $6, $7, $8::jsonb)",
                    ask_id,
                    question[:1000],
                    json.dumps([req.seed_ref]),
                    now,
                    expires_at,
                    EMERGENCE_UNLOCK_ASK_KIND,
                    req.seed_ref,
                    json.dumps(detail),
                )
                if req.invitation_id:
                    await conn.execute(
                        "UPDATE emergence_invitation "
                        "SET status = 'knocked', ask_id = $2, closed_at = $3 "
                        "WHERE invitation_id = $1 AND status = 'open'",
                        req.invitation_id,
                        ask_id,
                        now,
                    )
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)

    logger.info("emergence_door_knock ask_id=%s unlock_id=%s seed=%s", ask_id, unlock_id, req.seed_ref[:64])
    return {
        "ok": True,
        "status": "asked",
        "ask_id": ask_id,
        "unlock_id": unlock_id,
        "seed_ref": req.seed_ref,
        "max_hops": req.max_hops,
        "pursuit_hint": (
            f"python -P -m orion.dig pursue \"Explore emergence unlock {req.seed_ref}\" "
            f"--about question --because \"{req.because[:120]}\" --ref emergence_unlock:{unlock_id}"
        ),
        "wait_hint": (
            f"python -P -m orion.dig pursue next --wait record:emergence_unlock:{unlock_id} "
            "--because \"wait for Juniper to approve the emergence unlock\""
        ),
    }


@router.get("/api/orion/emergence/unlocks")
async def orion_list_unlocks(
    request: Request,
    turn_id: str = Query(min_length=1, max_length=300),
) -> dict[str, Any]:
    """List ONLY Orion's open, unexpired unlocks and open Juniper invitations. Never raw sightings."""
    _require_door_enabled()
    _live_reader(request, turn_id)
    pool = ask_routes._pool(request)
    now = datetime.now(timezone.utc)
    try:
        async with pool.acquire() as conn:
            await _expire_stale_rows(conn, now)
            unlock_rows = await conn.fetch(
                "SELECT unlock_id, ask_id, seed_ref, max_hops, because, pursuit_id, status, "
                "       sighting_count, approved_at, expires_at "
                "FROM emergence_unlock "
                "WHERE status = 'open' AND expires_at > $1 "
                "ORDER BY approved_at DESC LIMIT 20",
                now,
            )
            inv_rows = await conn.fetch(
                "SELECT invitation_id, seed_ref, note, created_at, expires_at "
                "FROM emergence_invitation "
                "WHERE status = 'open' AND expires_at > $1 "
                "ORDER BY created_at DESC LIMIT 20",
                now,
            )
            pending_asks = await conn.fetch(
                "SELECT ask_id, source_ref, answer_detail, created_at, expires_at "
                "FROM orion_ask "
                "WHERE source_kind = $1 AND status = 'open' AND (expires_at IS NULL OR expires_at > $2) "
                "ORDER BY created_at DESC LIMIT 20",
                EMERGENCE_UNLOCK_ASK_KIND,
                now,
            )
            closed_unlock_rows = await conn.fetch(
                "SELECT unlock_id, ask_id, seed_ref, status, closed_reason, closed_at "
                "FROM emergence_unlock "
                "WHERE status IN ('closed', 'expired', 'revoked') "
                "ORDER BY COALESCE(closed_at, expires_at) DESC LIMIT 20"
            )
            closed_knock_rows = await conn.fetch(
                "SELECT ask_id, source_ref, status, answer_detail, answered_at, expires_at "
                "FROM orion_ask "
                "WHERE source_kind = $1 AND (status IN ('dismissed', 'expired') "
                "  OR (status = 'open' AND expires_at IS NOT NULL AND expires_at <= $2)) "
                "ORDER BY COALESCE(answered_at, expires_at, created_at) DESC LIMIT 20",
                EMERGENCE_UNLOCK_ASK_KIND,
                now,
            )
            closed_inv_rows = await conn.fetch(
                "SELECT invitation_id, seed_ref, status, closed_at "
                "FROM emergence_invitation "
                "WHERE status IN ('declined', 'expired', 'knocked') "
                "ORDER BY COALESCE(closed_at, expires_at) DESC LIMIT 20"
            )
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)

    def _knock_closed_reason(row: Any) -> str:
        st = str(row["status"] or "")
        if st == "dismissed":
            return "declined_by_juniper"
        return "ask_expired"

    return {
        "ok": True,
        "unlocks": [
            {
                "unlock_id": r["unlock_id"],
                "ask_id": r["ask_id"],
                "seed_ref": r["seed_ref"],
                "max_hops": r["max_hops"],
                "because": r["because"],
                "pursuit_id": r["pursuit_id"],
                "sighting_count": r["sighting_count"],
                "approved_at": _iso(r["approved_at"]),
                "expires_at": _iso(r["expires_at"]),
            }
            for r in unlock_rows
        ],
        "pending_knocks": [
            {
                "ask_id": r["ask_id"],
                "unlock_id": _json_obj(r["answer_detail"]).get("unlock_id"),
                "seed_ref": r["source_ref"],
                "created_at": _iso(r["created_at"]),
                "expires_at": _iso(r["expires_at"]),
            }
            for r in pending_asks
        ],
        "invitations": [
            {
                "invitation_id": r["invitation_id"],
                "seed_ref": r["seed_ref"],
                "note": r["note"],
                "created_at": _iso(r["created_at"]),
                "expires_at": _iso(r["expires_at"]),
            }
            for r in inv_rows
        ],
        # Closed items carry status and structured closed_reason ONLY — zero sighting counts and zero prose.
        "closed_unlocks": [
            {
                "unlock_id": r["unlock_id"],
                "ask_id": r["ask_id"],
                "seed_ref": r["seed_ref"],
                "status": r["status"],
                "closed_reason": r["closed_reason"] or r["status"],
                "closed_at": _iso(r["closed_at"]),
            }
            for r in closed_unlock_rows
        ],
        "closed_knocks": [
            {
                "ask_id": r["ask_id"],
                "unlock_id": _json_obj(r["answer_detail"]).get("unlock_id"),
                "seed_ref": r["source_ref"],
                "status": "expired" if r["status"] == "open" else r["status"],
                "closed_reason": _knock_closed_reason(r),
                "closed_at": _iso(r["answered_at"] or r["expires_at"]),
            }
            for r in closed_knock_rows
        ],
        "closed_invitations": [
            {
                "invitation_id": r["invitation_id"],
                "seed_ref": r["seed_ref"],
                "status": r["status"],
                "closed_at": _iso(r["closed_at"]),
            }
            for r in closed_inv_rows
        ],
    }


@router.get("/api/orion/emergence/unlocks/{unlock_id}")
async def orion_read_unlock(
    request: Request,
    unlock_id: str = UnlockId,
    turn_id: str = Query(min_length=1, max_length=300),
) -> dict[str, Any]:
    """Return one approved, unexpired, blind-stripped unlock snapshot to a live Orion turn."""
    _require_door_enabled()
    _live_reader(request, turn_id)
    pool = ask_routes._pool(request)
    now = datetime.now(timezone.utc)
    try:
        async with pool.acquire() as conn:
            await _expire_stale_rows(conn, now)
            row = await conn.fetchrow(
                "SELECT unlock_id, ask_id, seed_ref, max_hops, because, pursuit_id, status, "
                "       sighting_count, sanitized_snapshot, approved_by, approved_at, expires_at, "
                "       closed_at, closed_reason "
                "FROM emergence_unlock WHERE unlock_id = $1",
                unlock_id,
            )
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)

    if row is None:
        raise HTTPException(404, "unlock_not_found")
    if row["status"] != "open":
        raise HTTPException(410, f"unlock_{row['status']}")

    snap = dict(_json_obj(row["sanitized_snapshot"]))
    # Never leak per-seed dropped blind-row counts (row-existence experiments like cooling_act would leak arm);
    # redacted_sighting_count stays visible because inline [redacted] markers are already in the returned text.
    snap.pop("dropped_blind_count", None)

    return {
        "ok": True,
        "unlock": {
            "unlock_id": row["unlock_id"],
            "ask_id": row["ask_id"],
            "seed_ref": row["seed_ref"],
            "max_hops": row["max_hops"],
            "because": row["because"],
            "pursuit_id": row["pursuit_id"],
            "status": row["status"],
            "sighting_count": row["sighting_count"],
            "sanitized_snapshot": snap,
            "approved_by": row["approved_by"],
            "approved_at": _iso(row["approved_at"]),
            "expires_at": _iso(row["expires_at"]),
        },
    }


@router.post("/api/orion/emergence/invitations/{invitation_id}/decline")
async def orion_decline_invitation(
    body: OrionInvitationDeclineBody,
    request: Request,
    invitation_id: str = InvitationId,
) -> dict[str, Any]:
    """Orion declines a Juniper tap-the-glass invitation. Orion's no is an answer, not an error."""
    _live_reader(request, body.turn_id)
    pool = ask_routes._pool(request)
    now = datetime.now(timezone.utc)
    try:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "UPDATE emergence_invitation "
                "SET status = 'declined', closed_at = $2 "
                "WHERE invitation_id = $1 AND status = 'open' "
                "RETURNING invitation_id, seed_ref, status",
                invitation_id,
                now,
            )
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)

    if row is None:
        raise HTTPException(404, "invitation_not_open_or_missing")
    logger.info("emergence_invitation_declined invitation_id=%s", invitation_id)
    return {"ok": True, "invitation_id": row["invitation_id"], "seed_ref": row["seed_ref"], "status": row["status"]}


# ---------------------------------------------------------------------------
# Juniper's side (Hub browser ONLY — refuses Docker callers)
# ---------------------------------------------------------------------------


@router.post("/api/asks/{ask_id}/emergence-approve")
async def juniper_approve_unlock(
    ask_id: str,
    request: Request,
    x_requested_with: str | None = Header(default=None),
) -> dict[str, Any]:
    """Juniper approves an 'emergence_unlock' ask in Orion is asking -> writes sanitized emergence_unlock."""
    _require_door_enabled()
    _her_page_only(request)
    _require_hub_csrf(request, x_requested_with)

    pool = ask_routes._pool(request)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(hours=_unlock_ttl_hours())

    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                ask = await conn.fetchrow(
                    "SELECT ask_id, status, expires_at, source_kind, source_ref, answer_detail "
                    "FROM orion_ask WHERE ask_id = $1 FOR UPDATE",
                    ask_id,
                )
                if ask is None:
                    raise HTTPException(404, "ask_not_found")
                if ask["source_kind"] != EMERGENCE_UNLOCK_ASK_KIND:
                    raise HTTPException(409, "ask_not_emergence_unlock")
                if ask["status"] != "open":
                    raise HTTPException(409, f"ask_not_open:{ask['status']}")
                if ask["expires_at"] is not None and ask["expires_at"] <= now:
                    raise HTTPException(409, "ask_expired")

                detail = _json_obj(ask["answer_detail"])
                seed_ref = str(detail.get("seed_ref") or ask["source_ref"] or "").strip()
                if not seed_ref or contains_blind_experiment_mention(seed_ref):
                    raise HTTPException(409, "seed_ref_blind_blocked")
                max_hops = max(1, min(3, int(detail.get("max_hops") or 2)))
                because = str(detail.get("because") or "requested via Orion is asking").strip()[:600]
                pursuit_id = detail.get("pursuit_id") or None
                if pursuit_id and not PURSUIT_ID_RE.fullmatch(str(pursuit_id)):
                    pursuit_id = None
                unlock_id = str(detail.get("unlock_id") or "").strip()
                if not UNLOCK_ID_RE.fullmatch(unlock_id):
                    unlock_id = new_unlock_id()

                # 1. Read hop by hop from the seed, so the table's growth never cuts the reach.
                rows, seed_truncated, scan_truncated = await _read_scoped_rows(conn, seed_ref, max_hops)

                # 2. Resolve provenance for the exact run_id(s) that produced the matched sightings
                #    (never including dropped blind rows, so a dropped row's run_id cannot leak).
                scoped, _ = await asyncio.to_thread(scope_sightings, seed_ref, rows, max_hops=max_hops)
                used_run_ids = sorted(
                    {
                        m.run_id
                        for _, r in scoped[:MAX_SNAPSHOT_SIGHTINGS]
                        if (m := sanitize_sighting_for_unlock(r)[0]) is not None and m.run_id
                    }
                )
                runs_used_rows: list[Any] = []
                if used_run_ids:
                    runs_used_rows = await conn.fetch(
                        "SELECT run_id, status, window_days, turn_window_days, read_back_to, error "
                        "FROM emergence_projector_run "
                        "WHERE run_id = ANY($1::text[]) "
                        "ORDER BY stored_at DESC",
                        used_run_ids,
                    )
                primary_run = runs_used_rows[0] if runs_used_rows else await conn.fetchrow(
                    "SELECT run_id, status, window_days, turn_window_days, read_back_to, error "
                    "FROM emergence_projector_run ORDER BY stored_at DESC LIMIT 1"
                )
                runs_used = [
                    {
                        "run_id": r["run_id"],
                        "status": r["status"],
                        "window_days": int(r["window_days"]),
                        "turn_window_days": int(r["turn_window_days"]),
                        "read_back_to": _json_obj(r["read_back_to"]),
                        "problem": r["error"] if r["status"] == "partial" else None,
                    }
                    for r in runs_used_rows
                ]

                snapshot = await asyncio.to_thread(
                    build_unlock_snapshot,
                    seed_ref,
                    rows,
                    max_hops=max_hops,
                    now=now,
                    projector_run_id=primary_run["run_id"] if primary_run is not None else None,
                    projector_status=primary_run["status"] if primary_run is not None else None,
                    window_days=int(primary_run["window_days"]) if primary_run is not None else None,
                    turn_window_days=int(primary_run["turn_window_days"]) if primary_run is not None else None,
                    read_back_to=_json_obj(primary_run["read_back_to"]) if primary_run is not None else {},
                    projector_problem=primary_run["error"] if primary_run is not None else None,
                    runs_used=runs_used,
                    sighting_scan_truncated=scan_truncated,
                    seed_scan_truncated=seed_truncated,
                    sighting_scan_limit=SIGHTING_SCAN_LIMIT,
                )
                snapshot_dict = snapshot.model_dump(mode="json")

                await conn.execute(
                    "INSERT INTO emergence_unlock "
                    "(unlock_id, ask_id, seed_ref, max_hops, because, pursuit_id, status, "
                    " sighting_count, sanitized_snapshot, approved_by, approved_at, expires_at) "
                    "VALUES ($1, $2, $3, $4, $5, $6, 'open', $7, $8::jsonb, 'juniper', $9, $10)",
                    unlock_id,
                    ask_id,
                    seed_ref,
                    max_hops,
                    because,
                    pursuit_id,
                    len(snapshot.matched_sightings),
                    json.dumps(snapshot_dict),
                    now,
                    expires_at,
                )

                # Keep blind-drop counts and closed sighting counts off orion_ask.answer_detail (orion_ask is readable).
                updated_detail = dict(detail)
                updated_detail.update(
                    {
                        "unlock_id": unlock_id,
                        "expires_at": expires_at.isoformat(),
                    }
                )
                closed_row = await conn.fetchrow(
                    "UPDATE orion_ask "
                    "SET status = 'answered', answer = 'approved', answered_at = $2, answer_detail = $3::jsonb "
                    "WHERE ask_id = $1 AND status = 'open' "
                    "RETURNING ask_id, status, answer, answered_at, source_kind, source_ref",
                    ask_id,
                    now,
                    json.dumps(updated_detail),
                )
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)

    published = False
    if closed_row is not None:
        published = await ask_routes._publish_answered(ask_routes._event_from_row(closed_row))

    logger.info("emergence_unlock_approved ask_id=%s unlock_id=%s", ask_id, unlock_id)
    return {
        "ok": True,
        "ask_id": ask_id,
        "unlock_id": unlock_id,
        "seed_ref": seed_ref,
        "sighting_count": len(snapshot.matched_sightings),
        "dropped_blind_count": snapshot.dropped_blind_count,
        "sighting_scan_truncated": snapshot.sighting_scan_truncated,
        "pursuit_id": pursuit_id,
        "expires_at": expires_at.isoformat(),
        "published": published,
    }


@router.post("/api/asks/{ask_id}/emergence-decline")
async def juniper_decline_unlock(
    ask_id: str,
    body: EmergenceDeclineBody,
    request: Request,
    x_requested_with: str | None = Header(default=None),
) -> dict[str, Any]:
    """Juniper declines an 'emergence_unlock' ask. Closes the card and creates no unlock."""
    _her_page_only(request)
    _require_hub_csrf(request, x_requested_with)

    pool = ask_routes._pool(request)
    now = datetime.now(timezone.utc)
    reason = body.reason.strip()[:400]
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                ask = await conn.fetchrow(
                    "SELECT ask_id, status, source_kind, answer_detail "
                    "FROM orion_ask WHERE ask_id = $1 FOR UPDATE",
                    ask_id,
                )
                if ask is None:
                    raise HTTPException(404, "ask_not_found")
                if ask["source_kind"] != EMERGENCE_UNLOCK_ASK_KIND:
                    raise HTTPException(409, "ask_not_emergence_unlock")
                if ask["status"] != "open":
                    raise HTTPException(409, f"ask_not_open:{ask['status']}")
                detail = _json_obj(ask["answer_detail"])
                if reason:
                    detail["declined_reason"] = reason
                closed_row = await conn.fetchrow(
                    "UPDATE orion_ask "
                    "SET status = 'dismissed', answer = NULL, answered_at = $2, answer_detail = $3::jsonb "
                    "WHERE ask_id = $1 AND status = 'open' "
                    "RETURNING ask_id, status, answer, answered_at, source_kind, source_ref",
                    ask_id,
                    now,
                    json.dumps(detail),
                )
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)

    if closed_row is not None:
        await ask_routes._publish_answered(ask_routes._event_from_row(closed_row))
    logger.info("emergence_unlock_declined ask_id=%s", ask_id)
    return {"ok": True, "ask_id": ask_id, "status": "dismissed"}


@router.get("/api/emergence/telescope")
async def juniper_telescope(
    request: Request,
    invariant: Optional[str] = Query(default=None, max_length=64),
    domain_kind: Optional[Literal["cognitive", "physical"]] = Query(default=None),
    epistemic_verified: Optional[Literal["true", "false", "unknown"]] = Query(default=None),
    seed_ref: Optional[str] = Query(default=None, max_length=256),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    """Juniper's Research Telescope JSON feed: latest projector run, filtered sightings, unlocks, invitations."""
    _her_page_only(request)
    pool = ask_routes._pool(request)
    now = datetime.now(timezone.utc)

    clauses: list[str] = []
    params: list[Any] = []
    if invariant:
        params.append(invariant.strip())
        clauses.append(f"invariant = ${len(params)}")
    if domain_kind:
        params.append(domain_kind)
        clauses.append(f"domain_kind = ${len(params)}")
    if epistemic_verified == "true":
        clauses.append("epistemic_verified IS TRUE")
    elif epistemic_verified == "false":
        clauses.append("epistemic_verified IS FALSE")
    elif epistemic_verified == "unknown":
        clauses.append("epistemic_verified IS NULL")
    if seed_ref and seed_ref.strip():
        params.append(seed_ref.strip())
        clauses.append(f"(seed_ref = ${len(params)} OR ${len(params)} = ANY(path_refs))")
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(limit)
    limit_param = f"${len(params)}"

    try:
        async with pool.acquire() as conn:
            await _expire_stale_rows(conn, now)
            latest_run = await conn.fetchrow(
                "SELECT run_id, window_days, turn_window_days, node_count, edge_count, "
                "       designed_edge_count, observed_edge_count, total_episodes, "
                "       routine_zero_episodes, routine_zero_ratio, sightings_by_invariant, "
                "       elapsed_sec, status, error, read_back_to, stored_at "
                "FROM emergence_projector_run ORDER BY stored_at DESC LIMIT 1"
            )
            sighting_rows = await conn.fetch(
                f"SELECT sighting_id, run_id, invariant, domain_kind, seed_ref, surfaces, path_refs, "
                f"       observed_at, scaffolding_account, surplus_summary, epistemic_verified, "
                f"       metrics, first_seen_at, last_seen_at "
                f"FROM emergence_sighting {where} "
                f"ORDER BY last_seen_at DESC, observed_at DESC NULLS LAST LIMIT {limit_param}",
                *params,
            )
            unlock_rows = await conn.fetch(
                "SELECT unlock_id, ask_id, seed_ref, max_hops, because, pursuit_id, status, "
                "       sighting_count, approved_by, approved_at, expires_at, closed_at, closed_reason "
                "FROM emergence_unlock ORDER BY approved_at DESC LIMIT 50"
            )
            inv_rows = await conn.fetch(
                "SELECT invitation_id, seed_ref, sighting_id, note, status, ask_id, created_at, expires_at, closed_at "
                "FROM emergence_invitation ORDER BY created_at DESC LIMIT 50"
            )
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)

    run_dict = None
    if latest_run is not None:
        run_dict = {
            "run_id": latest_run["run_id"],
            "window_days": latest_run["window_days"],
            "turn_window_days": latest_run["turn_window_days"],
            "node_count": latest_run["node_count"],
            "edge_count": latest_run["edge_count"],
            "designed_edge_count": latest_run["designed_edge_count"],
            "observed_edge_count": latest_run["observed_edge_count"],
            "total_episodes": latest_run["total_episodes"],
            "routine_zero_episodes": latest_run["routine_zero_episodes"],
            "routine_zero_ratio": float(latest_run["routine_zero_ratio"]),
            "sightings_by_invariant": _json_obj(latest_run["sightings_by_invariant"]),
            "elapsed_sec": float(latest_run["elapsed_sec"]),
            "status": latest_run["status"],
            "error": latest_run["error"],
            "read_back_to": _json_obj(latest_run["read_back_to"]),
            "stored_at": _iso(latest_run["stored_at"]),
        }

    return {
        "ok": True,
        "door_enabled": _door_enabled(),
        "latest_run": run_dict,
        "sightings": [
            {
                "sighting_id": r["sighting_id"],
                "run_id": r["run_id"],
                "invariant": r["invariant"],
                "domain_kind": r["domain_kind"],
                "seed_ref": r["seed_ref"],
                "surfaces": list(r["surfaces"] or ()),
                "path_refs": list(r["path_refs"] or ()),
                "observed_at": _iso(r["observed_at"]),
                "scaffolding_account": r["scaffolding_account"],
                "surplus_summary": r["surplus_summary"],
                "epistemic_verified": r["epistemic_verified"],
                "metrics": _json_obj(r["metrics"]),
                "first_seen_at": _iso(r["first_seen_at"]),
                "last_seen_at": _iso(r["last_seen_at"]),
            }
            for r in sighting_rows
        ],
        "unlocks": [
            {
                "unlock_id": r["unlock_id"],
                "ask_id": r["ask_id"],
                "seed_ref": r["seed_ref"],
                "max_hops": r["max_hops"],
                "because": r["because"],
                "pursuit_id": r["pursuit_id"],
                "status": r["status"],
                "sighting_count": r["sighting_count"],
                "approved_by": r["approved_by"],
                "approved_at": _iso(r["approved_at"]),
                "expires_at": _iso(r["expires_at"]),
                "closed_at": _iso(r["closed_at"]),
                "closed_reason": r["closed_reason"],
            }
            for r in unlock_rows
        ],
        "invitations": [
            {
                "invitation_id": r["invitation_id"],
                "seed_ref": r["seed_ref"],
                "sighting_id": r["sighting_id"],
                "note": r["note"],
                "status": r["status"],
                "ask_id": r["ask_id"],
                "created_at": _iso(r["created_at"]),
                "expires_at": _iso(r["expires_at"]),
                "closed_at": _iso(r["closed_at"]),
            }
            for r in inv_rows
        ],
    }


@router.post("/api/emergence/invitations")
async def juniper_create_invitation(
    body: EmergenceInvitationCreateBody,
    request: Request,
    x_requested_with: str | None = Header(default=None),
) -> dict[str, Any]:
    """Juniper 'taps the glass': marks a specific seed_ref invitable so Orion can knock or decline."""
    _require_door_enabled()
    _her_page_only(request)
    _require_hub_csrf(request, x_requested_with)

    seed = body.seed_ref.strip()
    if not SEED_REF_RE.fullmatch(seed):
        raise HTTPException(422, "seed_ref_must_be_kind_colon_id")
    if contains_blind_experiment_mention(seed) or contains_blind_experiment_mention(body.note):
        raise HTTPException(422, "invitation_blind_blocked")

    pool = ask_routes._pool(request)
    now = datetime.now(timezone.utc)
    ttl = body.ttl_hours or _unlock_ttl_hours()
    expires_at = now + timedelta(hours=ttl)
    inv_id = new_invitation_id()
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO emergence_invitation "
                "(invitation_id, seed_ref, sighting_id, note, status, created_at, expires_at) "
                "VALUES ($1, $2, $3, $4, 'open', $5, $6)",
                inv_id,
                seed,
                body.sighting_id,
                body.note.strip(),
                now,
                expires_at,
            )
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)

    logger.info("emergence_invitation_created invitation_id=%s seed=%s", inv_id, seed[:64])
    return {
        "ok": True,
        "invitation_id": inv_id,
        "seed_ref": seed,
        "status": "open",
        "expires_at": expires_at.isoformat(),
    }


@router.post("/api/emergence/unlocks/{unlock_id}/revoke")
async def juniper_revoke_unlock(
    body: EmergenceRevokeBody,
    request: Request,
    unlock_id: str = UnlockId,
    x_requested_with: str | None = Header(default=None),
) -> dict[str, Any]:
    """Juniper revokes an active unlock immediately."""
    _her_page_only(request)
    _require_hub_csrf(request, x_requested_with)
    pool = ask_routes._pool(request)
    now = datetime.now(timezone.utc)
    try:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "UPDATE emergence_unlock "
                "SET status = 'revoked', closed_at = $2, closed_reason = $3 "
                "WHERE unlock_id = $1 AND status = 'open' "
                "RETURNING unlock_id, status",
                unlock_id,
                now,
                body.reason.strip() or "revoked by Juniper",
            )
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)

    if row is None:
        raise HTTPException(409, "unlock_not_open_or_missing")
    logger.info("emergence_unlock_revoked unlock_id=%s", unlock_id)
    return {"ok": True, "unlock_id": row["unlock_id"], "status": row["status"]}


_TELESCOPE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Emergence Research Telescope — Orion Hub</title>
  <style>
    body{font-family:system-ui,-apple-system,sans-serif;max-width:72rem;margin:1.5rem auto;padding:0 1rem;background:#0d1117;color:#e6edf3;line-height:1.45}
    a{color:#79c0ff}
    h1,h2{margin:0.4rem 0}
    .bar{display:flex;flex-wrap:wrap;gap:0.6rem;align-items:center;margin:1rem 0;padding:0.75rem;background:#161b22;border:1px solid #30363d;border-radius:0.6rem}
    .grid{display:grid;grid-template-columns:1fr 1fr;gap:0.75rem}
    @media (max-width:720px){.grid{grid-template-columns:1fr}}
    .card{background:#161b22;border:1px solid #30363d;border-radius:0.6rem;padding:0.9rem;margin-bottom:0.75rem}
    .muted{color:#8b949e;font-size:0.85rem}
    .badge{display:inline-block;padding:0.12rem 0.5rem;border-radius:999px;font-size:0.75rem;border:1px solid #30363d;background:#21262d;margin-right:0.35rem}
    .ok{border-color:#238636;color:#7ee787}.warn{border-color:#9e6a03;color:#e3b341}.bad{border-color:#da3633;color:#ff7b72}
    .split{display:grid;grid-template-columns:1fr 1fr;gap:0.6rem;margin-top:0.5rem}
    .box{background:#0d1117;border:1px solid #30363d;border-radius:0.45rem;padding:0.55rem;font-size:0.85rem;overflow-wrap:anywhere}
    select,input,button{background:#21262d;color:#e6edf3;border:1px solid #30363d;border-radius:0.4rem;padding:0.35rem 0.6rem;font-size:0.85rem}
    button{cursor:pointer}button:hover{background:#30363d}button:disabled{opacity:0.5;cursor:default}
  </style>
</head>
<body>
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem">
    <div>
      <h1>Emergence Research Telescope</h1>
      <div class="muted">Structural surplus over designed scaffolding across Orion's surfaces (not a sentience claim). Closed to Orion by default; unlocked one scoped request at a time via Orion is asking.</div>
    </div>
    <div><a href="/">← Back to Hub</a></div>
  </div>
  <div id="runBox" class="card" style="margin-top:1rem">Loading latest projector run…</div>
  <div class="bar">
    <label>Invariant
      <select id="fInv">
        <option value="">All</option>
        <option value="unprompted_drilldown">unprompted_drilldown</option>
        <option value="self_modeling_cycle">self_modeling_cycle</option>
        <option value="diachronic_reach">diachronic_reach</option>
        <option value="cross_surface_bridge">cross_surface_bridge</option>
        <option value="topology_divergence">topology_divergence</option>
        <option value="counter_envelope_motif">counter_envelope_motif</option>
      </select>
    </label>
    <label>Domain
      <select id="fDomain">
        <option value="">All</option>
        <option value="cognitive">cognitive</option>
        <option value="physical">physical</option>
      </select>
    </label>
    <label>Epistemic
      <select id="fVer">
        <option value="">All</option>
        <option value="true">verified</option>
        <option value="false">unverified</option>
        <option value="unknown">unknown</option>
      </select>
    </label>
    <label>Seed ref <input id="fSeed" placeholder="turn:... or pursuit:..." size="24"></label>
    <button id="fGo" type="button">Filter</button>
    <span id="statusMsg" class="muted" role="status"></span>
  </div>
  <div class="grid">
    <div><h2>Sightings</h2><div id="sightingsList"></div></div>
    <div>
      <h2>Approved Unlocks</h2><div id="unlocksList"></div>
      <h2 style="margin-top:1rem">Tap-the-Glass Invitations</h2><div id="invList"></div>
    </div>
  </div>
  <script>
    (function () {
      function el(tag, cls, text) {
        const n = document.createElement(tag);
        if (cls) n.className = cls;
        if (text !== undefined) n.textContent = text;
        return n;
      }
      function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
      async function postJson(url, body) {
        const r = await fetch(url, {
          method: "POST",
          headers: {"Content-Type": "application/json", "X-Requested-With": "orion-hub"},
          body: JSON.stringify(body || {}),
        });
        const data = await r.json().catch(function () { return {}; });
        return {ok: r.ok, status: r.status, data: data};
      }
      async function load() {
        const st = document.getElementById("statusMsg");
        st.textContent = "Loading…";
        const qs = new URLSearchParams();
        const inv = document.getElementById("fInv").value;
        const dom = document.getElementById("fDomain").value;
        const ver = document.getElementById("fVer").value;
        const seed = document.getElementById("fSeed").value.trim();
        if (inv) qs.set("invariant", inv);
        if (dom) qs.set("domain_kind", dom);
        if (ver) qs.set("epistemic_verified", ver);
        if (seed) qs.set("seed_ref", seed);
        const r = await fetch("/api/emergence/telescope?" + qs.toString());
        if (!r.ok) { st.textContent = "Error loading telescope (" + r.status + ")"; return; }
        const data = await r.json();
        st.textContent = "Showing " + (data.sightings || []).length + " sighting(s).";

        const runBox = document.getElementById("runBox");
        clear(runBox);
        if (!data.latest_run) {
          runBox.appendChild(el("div", "muted", "No projector run recorded yet."));
        } else {
          const run = data.latest_run;
          const pct = (Number(run.routine_zero_ratio || 0) * 100).toFixed(2) + "% quiet";
          runBox.appendChild(el("div", "", "Latest run: " + run.run_id + " · status=" + run.status + " · " + pct +
            " (" + run.routine_zero_episodes + "/" + run.total_episodes + " episodes) · " +
            run.node_count + " nodes / " + run.edge_count + " edges · " + run.elapsed_sec + "s"));
          runBox.appendChild(el("div", "muted", "Window: " + run.window_days + "d (turns: " + run.turn_window_days + "d) · stored " + (run.stored_at || "") +
            " · counts: " + JSON.stringify(run.sightings_by_invariant || {})));
        }

        const sList = document.getElementById("sightingsList");
        clear(sList);
        (data.sightings || []).forEach(function (s) {
          const c = el("div", "card");
          const top = el("div", "");
          top.appendChild(el("span", "badge", s.invariant));
          top.appendChild(el("span", "badge", s.domain_kind));
          if (s.epistemic_verified === true) top.appendChild(el("span", "badge ok", "verified"));
          else if (s.epistemic_verified === false) top.appendChild(el("span", "badge bad", "unverified"));
          else top.appendChild(el("span", "badge warn", "unknown"));
          top.appendChild(el("span", "muted", s.seed_ref + (s.observed_at ? " · " + s.observed_at : "")));
          c.appendChild(top);
          const split = el("div", "split");
          const left = el("div", "box");
          left.appendChild(el("div", "muted", "Deterministic scaffolding"));
          left.appendChild(el("div", "", s.scaffolding_account));
          const right = el("div", "box");
          right.appendChild(el("div", "muted", "Observed surplus"));
          right.appendChild(el("div", "", s.surplus_summary));
          split.appendChild(left);
          split.appendChild(right);
          c.appendChild(split);
          const act = el("div", "muted");
          act.style.marginTop = "0.5rem";
          const btn = el("button", "", "Tap the glass (invite Orion)");
          btn.type = "button";
          btn.addEventListener("click", async function () {
            const note = window.prompt("Optional note for Orion about " + s.seed_ref + ":", "Spotted an interesting structural divergence around " + s.seed_ref + " — knock if you want to explore it.");
            if (!note || !note.trim()) return;
            btn.disabled = true;
            const res = await postJson("/api/emergence/invitations", {seed_ref: s.seed_ref, sighting_id: s.sighting_id, note: note.trim()});
            btn.textContent = res.ok ? "Invited (" + res.data.invitation_id + ")" : "Failed (" + res.status + ")";
            if (res.ok) load();
          });
          act.appendChild(btn);
          c.appendChild(act);
          sList.appendChild(c);
        });

        const uList = document.getElementById("unlocksList");
        clear(uList);
        (data.unlocks || []).forEach(function (u) {
          const c = el("div", "card");
          c.appendChild(el("div", "", u.unlock_id + " · " + u.seed_ref + " · " + u.status + " (" + u.sighting_count + " sightings)"));
          c.appendChild(el("div", "muted", "Why: " + u.because));
          c.appendChild(el("div", "muted", "Expires: " + (u.expires_at || "") + (u.pursuit_id ? " · pursuit=" + u.pursuit_id : "")));
          if (u.status === "open") {
            const rev = el("button", "", "Revoke");
            rev.type = "button";
            rev.style.marginTop = "0.4rem";
            rev.addEventListener("click", async function () {
              rev.disabled = true;
              const res = await postJson("/api/emergence/unlocks/" + encodeURIComponent(u.unlock_id) + "/revoke", {reason: "revoked from telescope"});
              if (res.ok) load(); else rev.disabled = false;
            });
            c.appendChild(rev);
          }
          uList.appendChild(c);
        });
        if (!(data.unlocks || []).length) uList.appendChild(el("div", "muted", "No unlocks yet."));

        const iList = document.getElementById("invList");
        clear(iList);
        (data.invitations || []).forEach(function (i) {
          const c = el("div", "card");
          c.appendChild(el("div", "", i.invitation_id + " · " + i.seed_ref + " · " + i.status));
          c.appendChild(el("div", "muted", i.note));
          iList.appendChild(c);
        });
        if (!(data.invitations || []).length) iList.appendChild(el("div", "muted", "No invitations yet."));
      }
      document.getElementById("fGo").addEventListener("click", load);
      load();
    })();
  </script>
</body>
</html>
"""


@router.get("/emergence", response_class=HTMLResponse)
async def juniper_telescope_page(request: Request) -> HTMLResponse:
    """Juniper's standalone Emergence Research Telescope UI (refuses Docker callers)."""
    _her_page_only(request)
    return HTMLResponse(_TELESCOPE_HTML, headers={"Cache-Control": "no-store"})

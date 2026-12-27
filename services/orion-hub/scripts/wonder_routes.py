"""Hub reads for wonder pages. Positions stay off this API until test 2 is read."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

router = APIRouter(tags=["wonder"])


def _pool(request: Request):
    hub = getattr(request.app.state, "hub", None) or getattr(request.app.state, "curiosity", None)
    pool = getattr(hub, "_pool_provider", lambda: None)()
    if pool is None:
        raise HTTPException(503, "wonder store is not ready")
    return pool


@router.get("/api/wonder")
async def wonder_index(request: Request):
    pool = _pool(request)
    pages = await pool.fetch(
        "SELECT page_id, thread_id, sitting_id, words, created_at, withdrawn_at FROM wonder_page ORDER BY created_at DESC LIMIT 50"
    )
    threads = await pool.fetch(
        "SELECT thread_id, kind, words, status FROM wonder_thread ORDER BY thread_id"
    )
    line = await pool.fetchrow("SELECT state, at FROM wonder_line_state WHERE id = 1")
    sittings = await pool.fetch(
        "SELECT sitting_id, kind, thread_id, queued_at, started_at, finished_at, outcome FROM wonder_sitting ORDER BY queued_at DESC LIMIT 50"
    )
    return {
        "line": dict(line) if line else {"state": "off"},
        "threads": [dict(r) for r in threads],
        "pages": [dict(r) for r in pages],
        "sittings": [dict(r) for r in sittings],
    }


@router.get("/api/wonder/sittings/{sitting_id}")
async def wonder_sitting(sitting_id: str, request: Request):
    pool = _pool(request)
    sitting = await pool.fetchrow("SELECT * FROM wonder_sitting WHERE sitting_id = $1", sitting_id)
    if sitting is None:
        raise HTTPException(404, "no such sitting")
    turns = await pool.fetch(
        "SELECT n, shown, reply, at FROM wonder_turn WHERE sitting_id = $1 ORDER BY n", sitting_id
    )
    return {"sitting": dict(sitting), "turns": [dict(t) for t in turns]}

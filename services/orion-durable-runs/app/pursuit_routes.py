"""HTTP for Orion's pursuits (app/pursuit_store.py). Callers: the cortex verb skills.pursuit.v1 (acts), Hub (steps, reads, a turn's end,
Juniper's stop). A refusal is a 200 with ``status: refused`` and its reason. 503: nobody knows whether it was stored."""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Optional

from fastapi import APIRouter, HTTPException, Path, Query

from app.pursuit_store import Pursuits
from orion.schemas.orion_pursuit import (
    PURSUIT_ID_RE, PursuitActRequestV1, PursuitAnswerV1, PursuitListV1, PursuitStepRequestV1, PursuitTrailReadV1, PursuitTrailV1, PursuitTurnEndV1,
)

logger = logging.getLogger("orion-durable-runs.pursuit")

PursuitId = Path(pattern=PURSUIT_ID_RE.pattern + "$")


def build_pursuit_router(desk: Callable[[], Optional[Pursuits]]) -> APIRouter:
    router = APIRouter(prefix="/pursuits", tags=["pursuits"])

    async def call(do: Callable[[Pursuits], Awaitable[Any]]) -> Any:
        pursuits = desk()
        if pursuits is None:
            raise HTTPException(503, "pursuits are not running: no database pool yet")
        try:
            return await do(pursuits)
        except Exception as exc:  # noqa: BLE001 -- one plain answer. The words of a request are never logged
            logger.warning("pursuit_failed err=%s", type(exc).__name__)
            raise HTTPException(503, f"pursuits could not be read or stored: {type(exc).__name__}") from exc

    async def trail(pursuit_id: str, turn_id: Optional[str], whole: bool) -> PursuitTrailV1:
        found = await call(lambda p: p.trail(pursuit_id, turn_id, whole=whole))
        if found is None:
            raise HTTPException(404, f"there is no pursuit {pursuit_id}")
        return found

    @router.post("/acts", response_model=PursuitAnswerV1)
    async def act(req: PursuitActRequestV1) -> PursuitAnswerV1:
        return await call(lambda p: p.act(req))

    @router.post("/steps", response_model=PursuitAnswerV1)
    async def step(req: PursuitStepRequestV1) -> PursuitAnswerV1:
        return await call(lambda p: p.step(req))

    @router.post("/turns/ended")
    async def turn_ended(end: PursuitTurnEndV1) -> dict[str, Any]:
        return {"held": await call(lambda p: p.turn_ended(end))}

    @router.get("", response_model=PursuitListV1)
    async def listing(ended: int = Query(20, ge=0, le=200)) -> PursuitListV1:
        return await call(lambda p: p.listing(ended))

    @router.get("/{pursuit_id}", response_model=PursuitTrailV1)
    async def show(pursuit_id: str = PursuitId, whole: bool = False) -> PursuitTrailV1:
        return await trail(pursuit_id, None, whole)

    @router.post("/{pursuit_id}/read", response_model=PursuitTrailV1)
    async def read(req: PursuitTrailReadV1, pursuit_id: str = PursuitId, whole: bool = False) -> PursuitTrailV1:
        """The same trail, read by one of Orion's turns. The read is kept, so the outside mark travels to that turn."""
        return await trail(pursuit_id, req.turn_id, whole)

    return router

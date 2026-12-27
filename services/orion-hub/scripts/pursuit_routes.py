"""Orion's pursuits over HTTP: Orion's own side (`dig pursue`) and Juniper's (the Hub page).

Spec: docs/superpowers/specs/2026-12-25-orion-pursuit-design.md. orion-durable-runs owns the rows (app/pursuit_routes.py there).

* ``/api/orion/pursuits`` answers only a caller on a Docker network (Orion's turn sandbox), and only for a turn that is running on this Hub
  now: a turn from Juniper's Hub chat, or one of Orion's own runs (body_roam_routes.turn_origin). Choices (open, next, pick up) are acts, so
  they go through cortex as skills.pursuit.v1. Steps and reads go to orion-durable-runs directly.
* ``/api/pursuits`` is Juniper's: read, and stop one with a reason. Her stop is the same verb. It refuses callers on a Docker network:
  what is read there leaves no mark on the turn that read it, and a stop is hers.

An answer is ``stored`` or ``refused`` with its reason. When nobody knows whether something was stored, the route answers 503 and says so.
It never retries. The same choice sent twice is stored once. No log line here carries a word of Orion's or hers.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, Optional

import httpx
from fastapi import APIRouter, HTTPException, Path, Query, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orion.hub import live_turns
from orion.schemas.orion_pursuit import (
    BECAUSE_CHARS, PURSUIT_ID_RE, PURSUIT_SKILL, PursuitActRequestV1, PursuitAnswerV1, PursuitListV1, PursuitStepRequestV1, PursuitTrailReadV1,
    PursuitTrailV1,
)

from .body_move_routes import skill_result_from
from .body_roam_routes import CHAT_ORIGIN, turn_origin
from .docker_caller_guard import is_docker_network_caller
from .settings import settings

logger = logging.getLogger("orion-hub.pursuits")

router = APIRouter(tags=["pursuits"])

RPC_TIMEOUT_SEC = 30.0
RUNS_TIMEOUT_SEC = 10.0
UNKNOWN = "whether it was stored is unknown"
PursuitId = Path(pattern=PURSUIT_ID_RE.pattern + "$")
Ended = Query(20, ge=0, le=200)


class StopBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    because: str = Field(min_length=1, max_length=BECAUSE_CHARS)


def _cortex_client() -> Any:
    from scripts import main as hub_main

    return getattr(hub_main, "cortex_client", None)


def _from_docker(request: Request) -> bool:
    return is_docker_network_caller(getattr(getattr(request, "client", None), "host", None))


def _refused(reason: str, pursuit_id: Optional[str] = None) -> PursuitAnswerV1:
    return PursuitAnswerV1(status="refused", reason=reason, pursuit_id=pursuit_id, summary=f"Refused: {reason}")


def _her_page_only(request: Request) -> None:
    if _from_docker(request):
        raise HTTPException(403, "this route is Juniper's page. In a turn, use dig pursue")


def _turn_mark(request: Request, turn_id: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """(the origin mark for the verb, None), or (None, why this turn may not)."""
    if not _from_docker(request):
        return None, "this route answers only Orion's turn sandbox"
    turn = live_turns.lookup(turn_id, max_age_s=live_turns.LONGEST_TURN_S)
    if turn is None:
        return None, "this turn was stopped" if live_turns.is_stopped(turn_id) else "this turn is not running on this Hub now"
    if turn.at_the_car:
        return None, "this turn came from the car. A pursuit is read and chosen in Juniper's Hub chat or in one of Orion's own runs"
    mark = turn_origin(turn)
    return (mark, None) if mark else (None, "this turn is neither Juniper's Hub chat nor one of Orion's own runs (an API or game turn)")


def _live_reader(request: Request, turn_id: str) -> None:
    if why := _turn_mark(request, turn_id)[1]:
        raise HTTPException(403, why)


# --- choices: through cortex -------------------------------------------------------------------------------------------------


def build_act_request(act: PursuitActRequestV1, *, corr: str, mark: str) -> Any:
    from orion.schemas.cortex.contracts import CortexChatRequest

    return CortexChatRequest(
        prompt=f"pursuit {act.op}", mode="brain", route_intent="none", verb=PURSUIT_SKILL, trace_id=corr,
        recall={"enabled": False, "required": False}, options={"skip_brain_reply_context": True},
        # utterance_origin says which kind of turn the act is inside. It is a mark for the verb's own check, not authorship.
        metadata={"skill_args": {"act": act.model_dump(mode="json", exclude_none=True)}, "utterance_origin": mark})


async def _send(act: PursuitActRequestV1, mark: str) -> PursuitAnswerV1:
    client = _cortex_client()
    if client is None:
        return _refused("the Hub has no Cortex client, so nothing was sent", act.pursuit_id)
    corr = str(uuid.uuid4())
    try:
        resp = await client.chat(build_act_request(act, corr=corr, mark=mark), correlation_id=corr, rpc_timeout_sec=RPC_TIMEOUT_SEC)
    except (TimeoutError, asyncio.TimeoutError) as exc:
        logger.warning("pursuit_act_unknown op=%s corr=%s err=timeout", act.op, corr)
        raise HTTPException(503, f"no answer from Cortex within {RPC_TIMEOUT_SEC:g} s: {UNKNOWN}") from exc
    except Exception as exc:  # noqa: BLE001 -- one plain answer, never a 500
        logger.warning("pursuit_act_unknown op=%s corr=%s err=%s", act.op, corr, type(exc).__name__)
        raise HTTPException(503, f"the Cortex call failed ({type(exc).__name__}): {UNKNOWN}") from exc
    said, _ = skill_result_from(getattr(resp, "cortex_result", None), PURSUIT_SKILL)
    status = said.get("status") if isinstance(said, dict) else None
    logger.info("pursuit_act op=%s corr=%s status=%s", act.op, corr, status)
    if status in ("stored", "refused"):
        try:
            if said.get("answer"):
                answer = PursuitAnswerV1.model_validate(said["answer"])
                if answer.status == status:
                    return answer
            elif status == "refused":       # refused before orion-durable-runs was asked
                return _refused(str(said.get("reason") or "no reason was given"), act.pursuit_id)
        except ValidationError:
            pass
    raise HTTPException(503, f"{(said or {}).get('reason') or 'Cortex answered without the verb’s result'}: {UNKNOWN}")


# --- steps and reads: orion-durable-runs --------------------------------------------------------------------------------------


async def _runs(method: str, path: str, *, body: Optional[dict[str, Any]] = None, params: Optional[dict[str, Any]] = None) -> httpx.Response:
    base = str(settings.HUB_CURIOSITY_DURABLE_RUNS_URL or "").strip().rstrip("/")
    async with httpx.AsyncClient(timeout=RUNS_TIMEOUT_SEC) as client:
        return await client.request(method, f"{base}{path}", json=body, params=params)


async def _read(method: str, path: str, **sent: Any) -> Any:
    try:
        resp = await _runs(method, path, **sent)
        if resp.status_code == 200:
            return resp.json()
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        raise HTTPException(503, f"pursuits could not be read ({type(exc).__name__})") from exc
    if resp.status_code == 404 and PURSUIT_ID_RE.search(path):
        raise HTTPException(404, "there is no pursuit with that id")
    raise HTTPException(503, f"pursuits could not be read (orion-durable-runs answered {resp.status_code})")


async def _store_step(step: PursuitStepRequestV1) -> PursuitAnswerV1:
    try:
        resp = await _runs("POST", "/pursuits/steps", body=step.model_dump(mode="json"))
        if resp.status_code == 200:
            return PursuitAnswerV1.model_validate(resp.json())
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        raise HTTPException(503, f"orion-durable-runs gave no usable answer ({type(exc).__name__}): {UNKNOWN}") from exc
    if 400 <= resp.status_code < 500:
        return _refused(f"orion-durable-runs did not take it ({resp.status_code})", step.pursuit_id)
    raise HTTPException(503, f"orion-durable-runs failed ({resp.status_code}): {UNKNOWN}")


# --- Orion's side -------------------------------------------------------------------------------------------------------------


@router.post("/api/orion/pursuits/acts", response_model=PursuitAnswerV1)
async def orion_act(act: PursuitActRequestV1, request: Request) -> PursuitAnswerV1:
    if act.op == "stop":
        return _refused("a stop is Juniper's or Prime's. You can finish it, or let it go", act.pursuit_id)
    mark, why = _turn_mark(request, act.turn_id)
    return _refused(why or "", act.pursuit_id) if mark is None else await _send(act, mark)


@router.post("/api/orion/pursuits/steps", response_model=PursuitAnswerV1)
async def orion_step(step: PursuitStepRequestV1, request: Request) -> PursuitAnswerV1:
    mark, why = _turn_mark(request, step.turn_id)
    return _refused(why or "", step.pursuit_id) if mark is None else await _store_step(step)


@router.get("/api/orion/pursuits", response_model=PursuitListV1)
async def orion_list(request: Request, turn_id: str = Query(min_length=1, max_length=300), ended: int = Ended) -> Any:
    _live_reader(request, turn_id)
    return await _read("GET", "/pursuits", params={"ended": ended})


@router.post("/api/orion/pursuits/{pursuit_id}/read", response_model=PursuitTrailV1)
async def orion_read(req: PursuitTrailReadV1, request: Request, pursuit_id: str = PursuitId, whole: bool = False) -> Any:
    """The read is kept, so the mark of outside content travels to the turn that read it."""
    _live_reader(request, req.turn_id)
    return await _read("POST", f"/pursuits/{pursuit_id}/read", body=req.model_dump(mode="json"), params={"whole": whole})


# --- Juniper's side -----------------------------------------------------------------------------------------------------------


@router.get("/api/pursuits", response_model=PursuitListV1)
async def her_list(request: Request, ended: int = Ended) -> Any:
    _her_page_only(request)
    return await _read("GET", "/pursuits", params={"ended": ended})


@router.get("/api/pursuits/{pursuit_id}", response_model=PursuitTrailV1)
async def her_trail(request: Request, pursuit_id: str = PursuitId, whole: bool = False) -> Any:
    _her_page_only(request)
    return await _read("GET", f"/pursuits/{pursuit_id}", params={"whole": whole})


@router.post("/api/pursuits/{pursuit_id}/stop", response_model=PursuitAnswerV1)
async def her_stop(body: StopBody, request: Request, pursuit_id: str = PursuitId) -> PursuitAnswerV1:
    _her_page_only(request)
    try:
        act = PursuitActRequestV1(op="stop", pursuit_id=pursuit_id, because=body.because, stopped_by="juniper")
    except ValidationError:
        return _refused("a stop needs a reason", pursuit_id)
    return await _send(act, CHAT_ORIGIN)


__all__ = ["StopBody", "build_act_request", "router"]

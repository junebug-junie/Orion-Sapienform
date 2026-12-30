"""Orion's tests on their own mind, for the card on Hub's main page: ``GET /api/self-tests``, Juniper's yes to one test, and her stop.

Design: docs/superpowers/specs/2026-12-30-orion-runs-experiments-on-their-own-mind-design.md. The answers never say which run drew what, and
give no count before the end. The page is hers: Orion reads and stops tests with ``dig self-test``, and a yes is never Orion's to give.
"""
from __future__ import annotations

import logging
from typing import Any, Awaitable, Optional

from fastapi import APIRouter, HTTPException, Path, Query, Request

from .docker_caller_guard import is_docker_network_caller

logger = logging.getLogger("orion-hub.self-tests")

router = APIRouter(prefix="/api/self-tests", tags=["self-tests"])
TestId = Path(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _desk(request: Request) -> Any:
    if is_docker_network_caller(getattr(getattr(request, "client", None), "host", None)):
        raise HTTPException(403, "this route is Juniper's page. In a turn, use dig self-test")
    return getattr(request.app.state, "self_test_desk", None)


async def _asked(step: str, work: Awaitable[Any]) -> Any:
    try:
        return await work
    except Exception as exc:  # noqa: BLE001 -- never shown as done, and never as "no tests"
        logger.warning("self_test_%s_failed err=%s: %s", step, type(exc).__name__, str(exc)[:200])
        raise HTTPException(status_code=503, detail=f"self_tests_{step}_unknown") from exc


async def _change(request: Request, step: str, test_id: str, size: Optional[float] = None) -> dict[str, Any]:
    desk = _desk(request)
    if desk is None:
        raise HTTPException(409, "tests on Orion's own mind are switched off")
    if step == "yes":
        lacks = await _asked(step, desk.say_yes(test_id, size))
    else:
        lacks = [] if await _asked(step, desk.stop_test(test_id)) else ["There is no such open test."]
    if lacks:
        raise HTTPException(409, " ".join(lacks))
    logger.info("self_test_%s test=%s by=juniper", step, test_id)
    return {"ok": True}


@router.get("")
async def tests(request: Request) -> dict[str, Any]:
    desk = _desk(request)
    if desk is None:                         # HUB_SELF_TESTS_ENABLED=false: the page hides the tile
        return {"ok": True, "enabled": False}
    return await _asked("read", desk.card())


@router.post("/{test_id}/yes")
async def yes(request: Request, test_id: str = TestId, size: Optional[float] = Query(None)) -> dict[str, Any]:
    """``size``: Orion's number as the card showed it. The yes is refused when it has changed since."""
    return await _change(request, "yes", test_id, size)


@router.post("/{test_id}/stop")
async def stop(request: Request, test_id: str = TestId) -> dict[str, Any]:
    return await _change(request, "stop", test_id)

"""Intent's head start (Understanding Step 2): on Juniper's own turns the stance starts from what Orion already holds.

Design: docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md, "Build order" and rule 3. Today every message waits for a
full Mind run before the stance. With ``INTENT_HEAD_START_ENABLED`` two short reads run side by side instead: Orion's standing
picture (orion-durable-runs GET /understanding/picture) and Prime's block (Redis). When both are there, and the picture is
younger than ``INTENT_HEAD_START_MAX_AGE_SEC``, their text goes into the stance prompt and this message runs no Mind.

Anything else falls back to the Mind run exactly as before, with a named reason. Mind's background work between turns is not
touched by this: only the run a message waits for is.

orion-durable-runs hands out no picture while an attention winner test is open (none is since 2026-12-24; reason ``attention_test_open``): a changed stance
changes the reply, and Prime reads the reply's first line and its promises in its hand-back (orion/prime/handback.py).

Every such message leaves one row (``intent_head_start``), sent in the background. scripts/analysis/intent_head_start_timing.py reads it.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import httpx

from orion.prime.block import PrimeBlockV1, fetch_prime_block
from orion.schemas.understanding import IntentHeadStartV1, UnderstandingPictureReadV1

from .open_promises_cue import is_juniper_turn
from .settings import settings

logger = logging.getLogger("orion-thought.intent_head_start")

PICTURE_ROUTE = "/understanding/picture"
RECORD_ROUTE = "/understanding/intent-start"
RECORD_TIMEOUT_SEC = 5.0
LIVE_TURN_ROUTE = "/turns/live"  # orion-mind
LIVE_TURN_TIMEOUT_SEC = 2.0
# One mark lasts this long and is sent again while the stance runs. So a stance of any length is covered (orion-mind takes a mark of at most
# 600 s, LiveTurnV1), an orion-mind that restarted hears of the turn again, and a turn whose end is lost stops holding Prime back soon.
LIVE_TURN_MARK_SEC = 90.0
LIVE_TURN_RENEW_SEC = 30.0
_RECORD_TASKS: set[asyncio.Task] = set()  # everything here that runs beside the turn


@dataclass(frozen=True)
class HeadStart:
    """``text``: what the stance reads. None: run Mind, and ``reason`` says why."""

    text: Optional[str]
    reason: Optional[str]
    gather_ms: float
    version_id: Optional[str] = None
    picture_age_sec: Optional[float] = None


def _transport() -> httpx.AsyncBaseTransport | None:
    """Seam for tests to inject an httpx.MockTransport. None in production."""
    return None


def _client(timeout_sec: float, base_url: Optional[str] = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=(base_url or settings.temporal_self_frame_url).rstrip("/"), timeout=httpx.Timeout(timeout_sec),
                             transport=_transport())


def applies(stance_inputs: Any) -> bool:
    """Only a turn that would wait for Mind can be spared the wait."""
    return bool(settings.intent_head_start_enabled and settings.mind_enrichment_enabled) and is_juniper_turn(stance_inputs)


async def _picture(timeout_sec: float) -> tuple[Optional[UnderstandingPictureReadV1], str]:
    async def get() -> httpx.Response:
        async with _client(timeout_sec) as client:
            return await client.get(PICTURE_ROUTE)

    try:
        resp = await asyncio.wait_for(get(), timeout_sec)
        if resp.status_code != 200:
            return None, f"picture_http_{resp.status_code}"
        return UnderstandingPictureReadV1.model_validate(resp.json()), ""
    except (asyncio.TimeoutError, httpx.TimeoutException):
        return None, "picture_timeout"
    except httpx.HTTPError:
        return None, "picture_unreachable"
    except ValueError:  # not JSON, or a shape this build does not know: no picture, never a guess
        logger.warning("intent_head_start_picture_unknown_shape")
        return None, "picture_unreadable"


def _choose(picture: Optional[UnderstandingPictureReadV1], unread: str, prime: PrimeBlockV1) -> Optional[str]:
    """The reason to fall back, or None."""
    if picture is None:
        return unread
    if not picture.usable:
        return picture.reason
    if picture.age_sec > settings.intent_head_start_max_age_sec:
        return "picture_too_old"
    return None if prime.status == "ok" else f"prime_{prime.status}"


async def build_head_start(redis: Any, correlation_id: str) -> HeadStart:
    """Never raises, and never takes much longer than two times INTENT_HEAD_START_TIMEOUT_SEC: the reads, then the first mark. A turn that
    orion-mind did not mark runs Mind, which marks it by itself: else Prime could think in the middle of it."""
    began = time.perf_counter()
    timeout = settings.intent_head_start_timeout_sec
    picture: Optional[UnderstandingPictureReadV1] = None
    text = None
    try:
        (picture, unread), prime = await asyncio.gather(_picture(timeout), fetch_prime_block(redis, timeout_sec=timeout))
        reason = _choose(picture, unread, prime)
        if reason is None and (why := await _first_mark(correlation_id, timeout)):
            logger.warning("intent_head_start_turn_not_marked corr=%s %s: this message runs Mind", correlation_id, why)
            reason = "turn_not_marked"
        if reason is None:
            text = f"{picture.text}\n\n{prime.text}"
    except Exception as exc:  # noqa: BLE001 -- the turn runs Mind instead
        logger.warning("intent_head_start_failed corr=%s err=%s", correlation_id, type(exc).__name__)
        reason = "failed"
    start = HeadStart(text=text, reason=reason, gather_ms=round((time.perf_counter() - began) * 1000.0, 1),
                      version_id=picture.version_id if picture else None, picture_age_sec=picture.age_sec if picture else None)
    logger.info("intent_head_start corr=%s outcome=%s reason=%s version=%s picture_age_sec=%s gather_ms=%s", correlation_id,
                "used" if text else "fallback", reason or "-", start.version_id or "-", start.picture_age_sec, start.gather_ms)
    return start


async def _post_record(rec: IntentHeadStartV1) -> bool:
    async def post() -> httpx.Response:
        async with _client(RECORD_TIMEOUT_SEC) as client:
            return await client.post(RECORD_ROUTE, json=rec.model_dump(mode="json"))

    try:
        resp = await asyncio.wait_for(post(), RECORD_TIMEOUT_SEC)
        if resp.status_code == 200:
            return True
        why = f"status={resp.status_code}"
    except Exception as exc:  # noqa: BLE001 -- a lost row must never fail the turn
        why = f"err={type(exc).__name__}"
    logger.warning("intent_head_start_unrecorded corr=%s %s", rec.correlation_id, why)
    return False


async def _tell_mind(correlation_id: str, seconds: float, timeout_sec: float = LIVE_TURN_TIMEOUT_SEC) -> str:
    """"" when orion-mind took the mark, else why not."""
    async def post() -> httpx.Response:
        async with _client(timeout_sec, settings.mind_base_url) as client:
            return await client.post(LIVE_TURN_ROUTE, json={"correlation_id": correlation_id, "seconds": seconds})

    try:
        resp = await asyncio.wait_for(post(), timeout_sec)
        return "" if resp.status_code == 200 else f"status={resp.status_code}"
    except Exception as exc:  # noqa: BLE001 -- the turn goes on; Prime may take the card beside it
        return f"err={type(exc).__name__}"


async def _first_mark(correlation_id: str, timeout_sec: float) -> str:
    """As _tell_mind. An answer that came too late can stand for a mark that was taken, so it is ended: else it would hold Prime back
    for LIVE_TURN_MARK_SEC, long after a short turn. The Mind run that follows has a hold of its own."""
    why = "cancelled"
    try:
        why = await _tell_mind(correlation_id, LIVE_TURN_MARK_SEC, timeout_sec)
        return why
    finally:
        if why:
            task = asyncio.create_task(_tell_mind(correlation_id, 0), name=f"live-turn-end-{correlation_id}")
            _RECORD_TASKS.add(task)
            task.add_done_callback(_RECORD_TASKS.discard)


async def _keep_marked(correlation_id: str, longest_sec: float, done: asyncio.Event) -> None:
    """One task sends every mark, so the end can not overtake the start."""
    until = time.monotonic() + longest_sec
    said = False
    while not done.is_set() and (left := until - time.monotonic()) > 0:
        why = await _tell_mind(correlation_id, min(LIVE_TURN_MARK_SEC, left))
        if why and not said:
            logger.warning("intent_head_start_turn_mark_lost corr=%s %s: tried again every %s s", correlation_id, why, LIVE_TURN_RENEW_SEC)
        said = said or bool(why)
        try:
            await asyncio.wait_for(done.wait(), min(LIVE_TURN_RENEW_SEC, left))
        except asyncio.TimeoutError:
            pass
    if why := await _tell_mind(correlation_id, 0):
        logger.warning("intent_head_start_turn_end_not_told corr=%s %s: its mark runs out within %s s", correlation_id, why, LIVE_TURN_MARK_SEC)


def hold_live_turn(correlation_id: str, longest_sec: float) -> Callable[[], None]:
    """Juniper first: Prime learns of her turn from its Mind run, and a turn with a head start has none. So orion-mind, which
    took the first mark before the head start was used, is told that her stance has the card, again and again until the returned function is called, or ``longest_sec`` (the stance's own
    timeout) is over. Never waited for."""
    done = asyncio.Event()
    task = asyncio.create_task(_keep_marked(correlation_id, longest_sec, done), name=f"live-turn-{correlation_id}")
    _RECORD_TASKS.add(task)
    task.add_done_callback(_RECORD_TASKS.discard)
    return done.set


def schedule_record(correlation_id: str, start: HeadStart, *, mind_ms: Optional[float]) -> Optional[asyncio.Task]:
    """The row for this message, in the background. ``mind_ms``: what the fallback's Mind run took."""
    try:
        rec = IntentHeadStartV1(correlation_id=correlation_id, at=datetime.now(timezone.utc), outcome="used" if start.text else "fallback",
                                reason=start.reason, version_id=start.version_id, picture_age_sec=start.picture_age_sec,
                                gather_ms=start.gather_ms, mind_ms=mind_ms)
        task = asyncio.create_task(_post_record(rec), name=f"intent-head-start-{correlation_id}")
        _RECORD_TASKS.add(task)
        task.add_done_callback(_RECORD_TASKS.discard)
        return task
    except Exception as exc:  # noqa: BLE001
        logger.warning("intent_head_start_unrecorded corr=%s err=%s", correlation_id, type(exc).__name__)
        return None

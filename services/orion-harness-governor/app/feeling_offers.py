"""A feeling that won Orion's attention is put where the hooks of a running turn can take it (orion/fcc/feeling_hook.py).

Design: docs/superpowers/specs/2026-12-30-noticing-a-feeling-design.md, "Build contract", step 3. The motor has no bus.
So this loop reads Redis for it: ``orion:feeling:won`` becomes one offer on disk, and an offer that no chat has met yet is
marked ``ended`` once the feeling is over. Logs hold ids and outcomes, never what a line says.
"""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import suppress
from datetime import datetime
from typing import Any, Mapping, Optional

from orion.core.bus.async_service import OrionBusAsync
from orion.fcc import feeling_hook
from orion.feeling.news import CALM_ACTIVATION, CALM_VALENCE
from orion.schemas.feeling import FEELING_STATE_REDIS_KEY, parse_feeling_frame

from .settings import settings

logger = logging.getLogger("orion-harness-governor.feeling")

WON_KEY = "orion:feeling:won"
NEWS_KEY = "orion:feeling:news"
POLL_SEC = 10.0


def _object(raw: Any) -> dict[str, Any]:
    try:
        data = json.loads(raw) if raw else {}
    except (ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def is_over(offer: Mapping[str, Any], *, news: Mapping[str, Any], frame: Any) -> bool:
    """A later change came, or Orion has been read as calm since. An unknown reading says nothing."""
    at = feeling_hook.parse_at(offer.get("at"))
    if at is None:
        return True
    later = feeling_hook.parse_at(news.get("at"))
    if later is not None and later > at and news.get("transition_id") != offer.get("transition_id"):
        return True
    if frame is None or frame.observed_at <= at:
        return False
    r = frame.readout
    return (r.status != "unknown" and r.valence is not None and r.activation is not None and not r.mixed
            and r.activation < CALM_ACTIVATION and abs(r.valence) < CALM_VALENCE)


async def poll_once(redis: Any) -> None:
    won = _object(await redis.get(WON_KEY))
    if won.get("transition_id"):
        if await asyncio.to_thread(feeling_hook.write_offer, won, root=feeling_hook.DEFAULT_ROOT):
            logger.info("feeling_offer_written id=%s", won["transition_id"])
    waiting = await asyncio.to_thread(feeling_hook.waiting_for_chat, feeling_hook.DEFAULT_ROOT)
    if not waiting:
        return
    news, frame = _object(await redis.get(NEWS_KEY)), parse_feeling_frame(await redis.get(FEELING_STATE_REDIS_KEY))
    for folder, offer in waiting:
        if is_over(offer, news=news, frame=frame):
            with suppress(FileNotFoundError):    # the store took the folder away meanwhile
                (folder / "ended").touch()


async def run_feeling_offers(stop_event: asyncio.Event) -> None:
    if not (settings.feeling_noticed_enabled and settings.orion_bus_enabled and settings.orion_harness_governor_enabled):
        logger.info("feeling offers idle (switch, bus or governor off)")
        return
    bus = OrionBusAsync(url=settings.orion_bus_url)
    await bus.connect()
    logger.info("feeling offers started every_sec=%s", POLL_SEC)
    try:
        while not stop_event.is_set():
            try:
                await poll_once(bus.redis)
            except Exception:  # noqa: BLE001 - the next round tries again
                logger.warning("feeling_offer_poll_failed", exc_info=True)
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop_event.wait(), timeout=POLL_SEC)
    finally:
        await bus.close()


# --- the turns that may get one --------------------------------------------------------------------

def _may_notice(request: Any) -> bool:
    """Round-ups, promises, pursuits, outreach, consults and chat with Juniper. Never a reading or a wonder sitting; helpers,
    evals and the self-inquiry sittings have other workflow names."""
    return (settings.feeling_noticed_enabled and bool(getattr(request, "correlation_id", None))
            and getattr(request, "wonder_binding", None) is None and not getattr(request, "reading_only", False)
            and feeling_hook.run_label(getattr(request, "workflow", None)) is not None)


def _session(request: Any) -> Optional[str]:
    return getattr(getattr(request, "thought_event", None), "session_id", None)


async def register(request: Any, *, now: Optional[datetime] = None) -> None:
    """Never raises: without it the turn just gets no line."""
    if not _may_notice(request):
        return
    try:
        await asyncio.to_thread(
            feeling_hook.register_turn, str(request.correlation_id), str(request.workflow), session_id=_session(request),
            quiet=(settings.hub_endogenous_outreach_quiet_start_hour, settings.hub_endogenous_outreach_quiet_end_hour),
            tz=settings.hub_endogenous_outreach_tz, now=now, root=feeling_hook.DEFAULT_ROOT)
    except Exception:  # noqa: BLE001
        logger.warning("feeling_turn_register_failed corr=%s", request.correlation_id, exc_info=True)


async def unregister(request: Any) -> None:
    if request is None or not _may_notice(request):
        return
    try:
        await asyncio.to_thread(feeling_hook.unregister_turn, str(request.correlation_id), root=feeling_hook.DEFAULT_ROOT)
    except Exception:  # noqa: BLE001
        logger.warning("feeling_turn_unregister_failed corr=%s", request.correlation_id, exc_info=True)

"""A feeling that won Orion's attention is put where the hooks of a running turn can take it (orion/fcc/feeling_hook.py).

Design: docs/superpowers/specs/2026-12-30-noticing-a-feeling-design.md, "Build contract", step 3. The motor has no bus.
So this loop reads Redis for it: ``orion:feeling:won`` becomes one offer on disk, and an offer that no chat has met yet is
marked ``ended`` once the feeling is over. Logs hold ids and outcomes, never what a line says.
"""
from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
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
    """A later change came, or Orion has been read as calm since. An unknown reading says nothing. ``recovered`` is the change to
    calm, so there a calm reading is the feeling going on, and any other known reading ends it."""
    at = feeling_hook.parse_at(offer.get("at"))
    if at is None:
        return True
    later = feeling_hook.parse_at(news.get("at"))
    if later is not None and later > at and news.get("transition_id") != offer.get("transition_id"):
        return True
    if frame is None or frame.observed_at <= at:
        return False
    r = frame.readout
    if r.status == "unknown" or r.valence is None or r.activation is None:
        return False
    calm = not r.mixed and r.activation < CALM_ACTIVATION and abs(r.valence) < CALM_VALENCE
    return calm is not (offer.get("kind") == "recovered")


async def poll_once(redis: Any) -> None:
    won = _object(await redis.get(WON_KEY))
    # Without a direction it came from orion-durable-runs with the switch off. Nothing could be said of it, and nobody would clear it up.
    if won.get("transition_id") and won.get("direction"):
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


def log_the_install() -> None:
    """Starts the hook once, with no turn, as Claude Code would. Said in the log because Orion can read that, and can not go in here."""
    try:
        out = subprocess.run([sys.executable, "-S", feeling_hook.__file__], input="{}", capture_output=True, text=True, timeout=10)
        ok, said = out.returncode == 0 and not (out.stdout + out.stderr).strip(), (out.stdout + out.stderr).strip()[:200]
    except (OSError, subprocess.TimeoutExpired) as exc:
        ok, said = False, type(exc).__name__
    logger.log(logging.INFO if ok else logging.ERROR, "feeling_hook_check ok=%s folder=%s said=%r", ok,
               feeling_hook.folder_id(feeling_hook.DEFAULT_ROOT), said)


async def run_feeling_offers(stop_event: asyncio.Event) -> None:
    if not (settings.feeling_noticed_enabled and settings.orion_bus_enabled and settings.orion_harness_governor_enabled):
        logger.info("feeling offers idle (switch, bus or governor off)")
        return
    await asyncio.to_thread(log_the_install)
    bus = None
    try:
        while not stop_event.is_set():
            try:
                if bus is None:    # in the loop: Redis may still be starting when the governor does
                    bus = await _connected()
                    logger.info("feeling offers started every_sec=%s", POLL_SEC)
                await poll_once(bus.redis)
            except Exception:  # noqa: BLE001 - the next round tries again
                logger.warning("feeling_offer_poll_failed", exc_info=True)
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop_event.wait(), timeout=POLL_SEC)
    finally:
        if bus is not None:
            await bus.close()


async def _connected() -> OrionBusAsync:
    bus = OrionBusAsync(url=settings.orion_bus_url)
    try:
        await bus.connect()
    except BaseException:
        with suppress(Exception):
            await bus.close()
        raise
    return bus


# --- the turns that may get one --------------------------------------------------------------------

def _may_notice(request: Any) -> bool:
    """Round-ups, promises, pursuits, outreach, consults and chat with Juniper. Never a reading or a wonder sitting; helpers
    and the self-inquiry sittings have other workflow names. An eval through /api/chat is called "chat" too: ``no_write`` tells it."""
    workflow = str(getattr(request, "workflow", None) or "").strip()
    return (settings.feeling_noticed_enabled and bool(getattr(request, "correlation_id", None))
            and getattr(request, "wonder_binding", None) is None and not getattr(request, "reading_only", False)
            and not (workflow == feeling_hook.CHAT_KIND and getattr(request, "no_write", False))
            and feeling_hook.run_label(workflow) is not None)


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

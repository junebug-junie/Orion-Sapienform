"""Put untold with-you events into a full turn, and mark them told only after the reply is stored."""
from __future__ import annotations

import contextvars
import logging
from typing import Any, Optional

from orion.with_you.prompt import format_untold

logger = logging.getLogger(__name__)

_UNTOLD_IDS: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("with_you_untold", default=())
_POOL = None


def set_pool_provider(provider) -> None:
    global _POOL
    _POOL = provider


def _pool():
    if _POOL is None:
        return None
    try:
        return _POOL()
    except Exception:  # noqa: BLE001 -- fail open
        return None


async def situation_with_with_you(situation_prompt_fragment: str | None, *, correlation_id: str | None = None) -> str | None:
    """Append the untold block. Fail-open: never raise into the turn. Does not mark told."""
    _UNTOLD_IDS.set(())
    pool = _pool()
    if pool is None:
        return situation_prompt_fragment
    try:
        from scripts.with_you_store import PostgresStore

        events = await PostgresStore(pool).untold()
    except Exception:
        logger.warning("with_you_untold_read_failed corr=%s", correlation_id, exc_info=True)
        return situation_prompt_fragment
    block = format_untold(events)
    if not block:
        return situation_prompt_fragment
    _UNTOLD_IDS.set(tuple(str(e["event_id"]) for e in events if e.get("event_id")))
    logger.info("with_you_untold_inject corr=%s events=%d", correlation_id, len(events))
    return f"{situation_prompt_fragment}\n{block}" if situation_prompt_fragment else block


async def mark_told_after_reply(*, correlation_id: str, saved_now: bool) -> None:
    """Mark the events this turn was shown, only when that turn stored a reply."""
    ids = list(_UNTOLD_IDS.get())
    _UNTOLD_IDS.set(())
    if not saved_now or not ids:
        return
    pool = _pool()
    if pool is None:
        return
    try:
        from scripts.with_you_store import PostgresStore

        await PostgresStore(pool).mark_told(ids, corr=correlation_id)
    except Exception:
        logger.warning("with_you_mark_told_failed corr=%s", correlation_id, exc_info=True)

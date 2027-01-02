"""Put untold with-you events into a full turn, and mark them told only after the reply is stored."""
from __future__ import annotations

import contextvars
import logging
from typing import Any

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


def _postgres_store(pool):
    """Hub's writer. Looked up on each call: Hub tests can reload ``scripts`` between turns."""
    from scripts.with_you_store import PostgresStore

    return PostgresStore(pool)


async def situation_with_with_you(
    situation_prompt_fragment: str | None,
    *,
    correlation_id: str | None = None,
    bus: Any = None,
    persist_id: str | None = None,
) -> str | None:
    """Append the untold block. Fail-open: never raise into the turn. Does not mark told.

    The ids are kept on the bus under ``persist_id``, so a restarted Hub can mark them
    after it finds the stored reply.
    """
    _UNTOLD_IDS.set(())
    pool = _pool()
    if pool is None:
        return situation_prompt_fragment
    try:
        events = await _postgres_store(pool).untold()
    except Exception:
        logger.warning("with_you_untold_read_failed corr=%s", correlation_id, exc_info=True)
        return situation_prompt_fragment
    block = format_untold(events)
    if not block:
        return situation_prompt_fragment
    ids = tuple(str(e["event_id"]) for e in events if e.get("event_id"))
    _UNTOLD_IDS.set(ids)
    keep_id = persist_id or correlation_id
    if bus is not None and keep_id:
        from orion.hub.chat_turn_idempotency import (
            EFFECT_CHAT_TURN, FACT_WITH_YOU_UNTOLD, chat_turn_effect_done, chat_turn_fact, keep_chat_turn_fact,
        )

        # A retry after the reply is stored must not replace the ids that reply was shown.
        already = await chat_turn_fact(bus, fact=FACT_WITH_YOU_UNTOLD, chat_correlation_id=keep_id)
        if not (already and await chat_turn_effect_done(bus, effect=EFFECT_CHAT_TURN, chat_correlation_id=keep_id)):
            await keep_chat_turn_fact(bus, fact=FACT_WITH_YOU_UNTOLD, chat_correlation_id=keep_id, value=list(ids))
    logger.info("with_you_untold_inject corr=%s events=%d", correlation_id, len(events))
    return f"{situation_prompt_fragment}\n{block}" if situation_prompt_fragment else block


async def mark_told_after_reply(*, correlation_id: str, saved_now: bool, bus: Any = None) -> None:
    """Mark the events this turn was shown, only when that turn stored a reply."""
    ids = list(_UNTOLD_IDS.get())
    _UNTOLD_IDS.set(())
    if bus is not None:
        from orion.hub.chat_turn_idempotency import FACT_WITH_YOU_UNTOLD, chat_turn_fact

        kept = await chat_turn_fact(bus, fact=FACT_WITH_YOU_UNTOLD, chat_correlation_id=correlation_id)
        if isinstance(kept, list) and kept:
            ids = [str(i) for i in kept if i]
    if not saved_now or not ids:
        return
    pool = _pool()
    if pool is None:
        return
    try:
        await _postgres_store(pool).mark_told(ids, corr=correlation_id)
    except Exception:
        logger.warning("with_you_mark_told_failed corr=%s", correlation_id, exc_info=True)

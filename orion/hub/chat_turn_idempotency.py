"""Per-effect "done for this chat_correlation_id" guards for durable chat turns.

Design: docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md.

When a durable chat turn retries (after a governor or Hub restart), every write must land at most
once per ``chat_correlation_id``:

* ``chat_history_log`` already upserts on ``id = chat_correlation_id`` in ``orion-sql-writer``.
* ``chat_turn`` (``orion:chat:history:turn``), ``reply_say_act``, ``promise_acts``, and ``tts``
  each claim their own per-effect key here before running.

Persistence:
* When ``bus`` exposes an async Redis client (every live Hub process), claims are written with
  ``SET key "1" NX EX ttl`` so the guard survives a Hub restart between attempts.
* Each ``bus`` (or TTS client when ``bus`` is absent) also keeps a bounded in-process cache so
  same-process retries dedupe without an extra round-trip (and still dedupe if Redis is briefly
  unreachable or in unit tests with an in-memory bus).
* Scoping the in-process cache to the owner object avoids cross-test pollution when unrelated unit
  tests reuse placeholder correlation ids like ``"c1"`` on fresh fake buses.
"""

from __future__ import annotations

import json
import logging
import time
from collections import OrderedDict
from typing import Any
from weakref import WeakKeyDictionary

logger = logging.getLogger("orion.hub.chat_turn_idempotency")

KEY_PREFIX = "orion:hub:chat_turn:done"
DEFAULT_TTL_SEC = 7 * 24 * 3600
_LOCAL_MAX_ENTRIES = 4096

EFFECT_CHAT_TURN = "chat_turn"
EFFECT_REPLY_SAY_ACT = "reply_say_act"
EFFECT_PROMISE_ACTS = "promise_acts"
EFFECT_TTS = "tts"
# Her message was counted: its ``hub.chat`` trace, and "she just spoke" in the conversation clock (issue #5669).
EFFECT_HEARD_TRACE = "heard_trace"
EFFECT_HEARD_TURN = "heard_turn"
# Facts of one attempt that a later attempt, or a restarted Hub, needs again (``keep_chat_turn_fact``).
FACT_SAVED_TURN = "saved_turn"
FACT_CONVERSATION_PHASE = "conversation_phase"
FACT_SHOWN_PICTURES = "shown_pictures"
# What Orion said first to a message, kept under that message's own id for the turn that answers it.
FACT_FIRST_REPLY = "first_reply"
# Untold with-you event ids this message's turn was shown, so recovery can mark them after a stored reply.
FACT_WITH_YOU_UNTOLD = "with_you_untold"

_LOCAL_BY_OWNER: WeakKeyDictionary[Any, OrderedDict[tuple[str, str], float]] = WeakKeyDictionary()


def idempotency_redis_key(effect: str, chat_correlation_id: str) -> str:
    return f"{KEY_PREFIX}:{effect}:{chat_correlation_id}"


def _clean_id(chat_correlation_id: Any) -> str:
    cleaned = str(chat_correlation_id or "").strip()
    return "" if cleaned == "-" else cleaned


def _redis_of(bus: Any) -> Any:
    """``bus.redis``, or None. The property RAISES on a bus that is not connected; a claim must then fall
    back to the local cache, never fail the turn."""
    try:
        return getattr(bus, "redis", None)
    except Exception:  # noqa: BLE001
        return None


def _bucket_for(owner: Any) -> OrderedDict[tuple[str, str], float] | None:
    if owner is None:
        return None
    try:
        bucket = _LOCAL_BY_OWNER.get(owner)
        if bucket is None:
            bucket = OrderedDict()
            _LOCAL_BY_OWNER[owner] = bucket
        return bucket
    except TypeError:
        return None


def _prune_and_has(bucket: OrderedDict[tuple[str, str], float], key: tuple[str, str], now: float) -> bool:
    exp = bucket.get(key)
    if exp is None:
        return False
    if exp <= now:
        bucket.pop(key, None)
        return False
    bucket.move_to_end(key)
    return True


def _mark_local(bucket: OrderedDict[tuple[str, str], float] | None, key: tuple[str, str], ttl_sec: int) -> None:
    if bucket is None:
        return
    now = time.monotonic()
    bucket[key] = now + max(1, int(ttl_sec))
    bucket.move_to_end(key)
    while len(bucket) > _LOCAL_MAX_ENTRIES:
        bucket.popitem(last=False)


def claim_chat_turn_effect_local(
    owner: Any,
    *,
    effect: str,
    chat_correlation_id: Any,
    ttl_sec: int = DEFAULT_TTL_SEC,
) -> bool:
    """Synchronous in-process claim scoped to ``owner`` (e.g. ``bus`` or ``tts_client``).

    Returns True if newly claimed, False if already claimed for ``(effect, chat_correlation_id)``.
    """
    cid = _clean_id(chat_correlation_id)
    if not cid:
        return True
    bucket = _bucket_for(owner)
    if bucket is None:
        return True
    key = (effect, cid)
    if _prune_and_has(bucket, key, time.monotonic()):
        return False
    _mark_local(bucket, key, ttl_sec)
    return True


def release_chat_turn_effect_local(owner: Any, *, effect: str, chat_correlation_id: Any) -> None:
    cid = _clean_id(chat_correlation_id)
    if not cid:
        return
    bucket = _bucket_for(owner)
    if bucket is not None:
        bucket.pop((effect, cid), None)


async def claim_chat_turn_effect_redis(
    bus: Any,
    *,
    effect: str,
    chat_correlation_id: Any,
    ttl_sec: int = DEFAULT_TTL_SEC,
) -> bool | None:
    """Attempt an atomic Redis ``SET NX EX`` claim via ``bus.redis``.

    Returns:
      * ``True`` when Redis newly created the key (claimed).
      * ``False`` when Redis reports the key already exists (already done).
      * ``None`` when ``bus`` has no usable Redis client or Redis errored (caller falls back to
        local state).
    """
    cid = _clean_id(chat_correlation_id)
    if not cid or bus is None:
        return None
    redis = _redis_of(bus)
    setter = getattr(redis, "set", None) if redis is not None else None
    if not callable(setter):
        return None
    try:
        res = await setter(idempotency_redis_key(effect, cid), "1", nx=True, ex=max(1, int(ttl_sec)))
    except Exception as exc:  # noqa: BLE001 -- fail open to local cache on transient Redis error
        logger.warning(
            "chat_turn_idempotency_redis_failed effect=%s corr=%s err=%s",
            effect,
            cid,
            exc,
        )
        return None
    if res is False or res is None:
        return False
    if res is True or res in ("OK", b"OK"):
        return True
    # Non-Redis test double (e.g. AsyncMock returning a child mock): let caller use local bucket.
    return None


async def claim_chat_turn_effect(
    bus: Any,
    *,
    effect: str,
    chat_correlation_id: Any,
    ttl_sec: int = DEFAULT_TTL_SEC,
) -> bool:
    """Claim ``(effect, chat_correlation_id)`` once across retries and Hub restarts.

    Returns True if this caller should perform the side effect, False if already done.
    """
    cid = _clean_id(chat_correlation_id)
    if not cid:
        return True
    bucket = _bucket_for(bus)
    key = (effect, cid)
    if bucket is not None and _prune_and_has(bucket, key, time.monotonic()):
        return False
    redis_claimed = await claim_chat_turn_effect_redis(
        bus,
        effect=effect,
        chat_correlation_id=cid,
        ttl_sec=ttl_sec,
    )
    if redis_claimed is False:
        _mark_local(bucket, key, ttl_sec)
        return False
    _mark_local(bucket, key, ttl_sec)
    return True


async def chat_turn_effect_done(bus: Any, *, effect: str, chat_correlation_id: Any) -> bool:
    """Whether ``(effect, chat_correlation_id)`` was already claimed. Reads only; False when unknown."""
    cid = _clean_id(chat_correlation_id)
    if not cid:
        return False
    bucket = _bucket_for(bus)
    if bucket is not None and _prune_and_has(bucket, (effect, cid), time.monotonic()):
        return True
    getter = getattr(_redis_of(bus), "get", None)
    if not callable(getter):
        return False
    try:
        return await getter(idempotency_redis_key(effect, cid)) in ("1", b"1")
    except Exception as exc:  # noqa: BLE001 -- unknown reads as not done: at-least-once
        logger.warning("chat_turn_idempotency_read_failed effect=%s corr=%s err=%s", effect, cid, exc)
        return False


async def release_chat_turn_effect(
    bus: Any,
    *,
    effect: str,
    chat_correlation_id: Any,
) -> None:
    """Release a claim after a failed publish so a retry can still perform the write."""
    cid = _clean_id(chat_correlation_id)
    if not cid:
        return
    release_chat_turn_effect_local(bus, effect=effect, chat_correlation_id=cid)
    redis = _redis_of(bus)
    deleter = getattr(redis, "delete", None) if redis is not None else None
    if not callable(deleter):
        return
    try:
        await deleter(idempotency_redis_key(effect, cid))
    except Exception:  # noqa: BLE001 -- best-effort cleanup
        logger.debug("chat_turn_idempotency_release_failed effect=%s corr=%s", effect, cid, exc_info=True)


_LOCAL_FACTS: WeakKeyDictionary[Any, OrderedDict[tuple[str, str], Any]] = WeakKeyDictionary()


async def keep_chat_turn_fact(bus: Any, *, fact: str, chat_correlation_id: Any, value: Any,
                              ttl_sec: int = DEFAULT_TTL_SEC) -> None:
    """Keep one small JSON value for this message, for its later attempts. The newest value wins. Never raises."""
    cid = _clean_id(chat_correlation_id)
    if not cid or bus is None:
        return
    try:
        local = _LOCAL_FACTS.setdefault(bus, OrderedDict())
        local[(fact, cid)] = value
        while len(local) > _LOCAL_MAX_ENTRIES:
            local.popitem(last=False)
    except TypeError:    # a bus that can not be weakly referenced: Redis alone keeps it
        pass
    setter = getattr(_redis_of(bus), "set", None)
    if not callable(setter):
        return
    try:
        await setter(idempotency_redis_key(f"fact:{fact}", cid), json.dumps(value), ex=max(1, int(ttl_sec)))
    except Exception as exc:  # noqa: BLE001
        logger.warning("chat_turn_fact_keep_failed fact=%s corr=%s err=%s", fact, cid, exc)


async def chat_turn_fact(bus: Any, *, fact: str, chat_correlation_id: Any) -> Any:
    """The kept value, or None when there is none or it can not be read."""
    cid = _clean_id(chat_correlation_id)
    if not cid or bus is None:
        return None
    getter = getattr(_redis_of(bus), "get", None)
    if callable(getter):
        try:
            raw = await getter(idempotency_redis_key(f"fact:{fact}", cid))
            if isinstance(raw, (str, bytes)):
                return json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            logger.warning("chat_turn_fact_read_failed fact=%s corr=%s err=%s", fact, cid, exc)
    try:
        return _LOCAL_FACTS.get(bus, {}).get((fact, cid))
    except TypeError:
        return None


async def shown_pictures_of(bus: Any, *, chat_correlation_id: Any) -> list[dict[str, str]]:
    """The pictures Orion showed in any attempt at this message, in the form the final frame and the saved row carry."""
    kept = await chat_turn_fact(bus, fact=FACT_SHOWN_PICTURES, chat_correlation_id=chat_correlation_id)
    return [dict(p) for p in kept if isinstance(p, dict) and p.get("sha256")] if isinstance(kept, list) else []

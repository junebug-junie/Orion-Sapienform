"""Last AI Town train decision, stored in Redis so a Hub recreate does not erase it.

Hub's topic-foundry scheduler logs each AI Town train skip or trigger and then
forgets it. Container logs die on recreate. These two keys keep the latest
answer. They have no TTL. The next write replaces the previous one.

Keys (read with redis-cli; there is no HTTP route):

    redis-cli GET orion:hub:topic_foundry:aitown:last_train_decision
    redis-cli GET orion:hub:topic_foundry:aitown:last_train_ok

``last_train_decision`` is written on every call. ``last_train_ok`` is written
only when ``triggered`` is True and ``run_id`` is non-empty.

``record_aitown_train_decision`` calls ``redis.set(key, json_str)`` on a sync
client and returns None. Hub's live client is ``OrionBusAsync.redis``
(``aioredis``): that ``set`` returns a coroutine. In that case this function
returns a finisher the caller must await. Do not wrap the async client in
``asyncio.to_thread`` — the coroutine would be created off the loop and the
key would not be stored.

``redis`` may be None. ``set`` may raise. Either case logs a warning and does
not raise to the caller. The returned finisher does not raise either.
"""

from __future__ import annotations

import inspect
import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger("orion-hub.topic_foundry_aitown_ledger")

LAST_TRAIN_DECISION_KEY = "orion:hub:topic_foundry:aitown:last_train_decision"
LAST_TRAIN_OK_KEY = "orion:hub:topic_foundry:aitown:last_train_ok"


def _iso_ts(ts: Any) -> str:
    if ts is None or ts == "":
        return datetime.now(timezone.utc).isoformat()
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            return ts.replace(tzinfo=timezone.utc).isoformat()
        return ts.isoformat()
    return str(ts)


def _run_id_nonempty(run_id: Any) -> bool:
    if run_id is None:
        return False
    if isinstance(run_id, str):
        return bool(run_id.strip())
    return True


def _close_awaitables(pending: list[tuple[str, Any]]) -> None:
    for _key, result in pending:
        close = getattr(result, "close", None)
        if not callable(close):
            continue
        try:
            close()
        except Exception:
            logger.warning(
                "substrate_topic_foundry_aitown_train_ledger_close_failed key=%s",
                _key,
            )


def record_aitown_train_decision(
    redis: Any,
    *,
    triggered: Any,
    run_id: Any,
    status: Any,
    reason: Any,
    orion_run_id: Any,
    orion_status: Any,
    active_runs: Any,
    catchup_pending: Any,
    catchup_attempt: Any,
    ts: Optional[Any] = None,
) -> Any:
    """Store the last AI Town train decision. See the module docstring.

    Returns None when the write finished (sync client, or nothing to do).
    Returns an awaitable when ``redis.set`` is async. The caller must await it.
    """
    try:
        payload = {
            "ts": _iso_ts(ts),
            "triggered": triggered,
            "run_id": run_id,
            "status": status,
            "reason": reason,
            "orion_run_id": orion_run_id,
            "orion_status": orion_status,
            "active_runs": active_runs,
            "catchup_pending": catchup_pending,
            "catchup_attempt": catchup_attempt,
        }
        encoded = json.dumps(payload, default=str)
    except Exception as exc:
        logger.warning(
            "substrate_topic_foundry_aitown_train_ledger_skipped reason=encode_failed error=%s",
            exc,
        )
        return None

    if redis is None:
        logger.warning(
            "substrate_topic_foundry_aitown_train_ledger_skipped reason=redis_unavailable"
        )
        return None

    keys = [LAST_TRAIN_DECISION_KEY]
    if triggered is True and _run_id_nonempty(run_id):
        keys.append(LAST_TRAIN_OK_KEY)

    pending: list[tuple[str, Any]] = []
    for key in keys:
        try:
            result = redis.set(key, encoded)
        except Exception as exc:
            logger.warning(
                "substrate_topic_foundry_aitown_train_ledger_write_failed key=%s error=%s",
                key,
                exc,
            )
            _close_awaitables(pending)
            return None
        if inspect.isawaitable(result):
            pending.append((key, result))

    if not pending:
        return None

    async def _finish() -> None:
        for index, (key, result) in enumerate(pending):
            try:
                await result
            except Exception as exc:
                logger.warning(
                    "substrate_topic_foundry_aitown_train_ledger_write_failed key=%s error=%s",
                    key,
                    exc,
                )
                _close_awaitables(pending[index + 1 :])
                return

    return _finish()

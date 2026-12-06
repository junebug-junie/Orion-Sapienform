"""Last AI Town train decision, stored in Redis so a Hub recreate does not erase it.

Hub's topic-foundry scheduler logs each AI Town train skip or trigger and then
forgets it. Container logs die on recreate. These two keys keep the latest
answer. They have no TTL. The next write replaces the previous one.

Key inventory (this module is the registry; there is no HTTP route yet):

- ``LAST_TRAIN_DECISION_KEY`` = ``orion:hub:topic_foundry:aitown:last_train_decision``
- ``LAST_TRAIN_OK_KEY`` = ``orion:hub:topic_foundry:aitown:last_train_ok``

``last_train_decision`` is written on every call (skip, trigger result, or
trigger failure). ``last_train_ok`` is written only when ``triggered`` is True
and ``run_id`` is non-empty. That means "Hub asked and topic-foundry returned
a run_id", **not** "embeds ran this tick" — ``status=complete`` is often a
same-day ``spec_hash`` dedup of an older train.

Payload fields of note:

- ``reason_kind``: ``gate`` (Hub census/policy), ``trigger`` (topic-foundry
  response reason), or ``trigger_error`` (the POST raised).
- ``ok_means``: always ``trigger_returned_run_id`` on ``last_train_ok``.
- ``scheduler_boot_ts``: ISO time when this Hub scheduler loop started (ages
  a stale record across Hub recreates that somehow skip a write).
- ``catchup_pending`` / ``catchup_attempt``: the catch-up wait that *preceded*
  this tick (snapshot before the flag is consumed), not the post-success zero.

``record_aitown_train_decision`` calls ``redis.set(key, json_str)`` on a sync
client and returns None. Hub's live client is ``OrionBusAsync.redis``
(``aioredis``): that ``set`` returns a coroutine. In that case this function
returns a finisher the caller must await. Do not wrap the async client in
``asyncio.to_thread`` — the coroutine would be created off the loop and the
key would not be stored.

``redis`` may be None. ``set`` may raise. Either case logs a warning and does
not raise to the caller. The returned finisher does not raise either. A
successful write logs ``substrate_topic_foundry_aitown_train_ledger_wrote``.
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
    reason_kind: Any = "gate",
    scheduler_boot_ts: Optional[Any] = None,
    ts: Optional[Any] = None,
) -> Any:
    """Store the last AI Town train decision. See the module docstring.

    Returns None when the write finished (sync client, or nothing to do).
    Returns an awaitable when ``redis.set`` is async. The caller must await it.
    """
    write_ok = triggered is True and _run_id_nonempty(run_id)
    try:
        payload = {
            "ts": _iso_ts(ts),
            "triggered": triggered,
            "run_id": run_id,
            "status": status,
            "reason": reason,
            "reason_kind": reason_kind,
            "orion_run_id": orion_run_id,
            "orion_status": orion_status,
            "active_runs": active_runs,
            "catchup_pending": catchup_pending,
            "catchup_attempt": catchup_attempt,
            "scheduler_boot_ts": (
                _iso_ts(scheduler_boot_ts) if scheduler_boot_ts not in (None, "") else None
            ),
            "ok_means": "trigger_returned_run_id" if write_ok else None,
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
    if write_ok:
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
        logger.info(
            "substrate_topic_foundry_aitown_train_ledger_wrote keys=%s triggered=%s "
            "reason_kind=%s reason=%s run_id=%s",
            keys,
            triggered,
            reason_kind,
            reason,
            run_id,
        )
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
        logger.info(
            "substrate_topic_foundry_aitown_train_ledger_wrote keys=%s triggered=%s "
            "reason_kind=%s reason=%s run_id=%s",
            keys,
            triggered,
            reason_kind,
            reason,
            run_id,
        )

    return _finish()

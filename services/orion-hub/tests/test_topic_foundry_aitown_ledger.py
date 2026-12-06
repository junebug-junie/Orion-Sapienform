"""Durable Redis ledger for the AI Town train skip / success decision.

The writer is pure aside from ``redis.set``. The scheduler loop in ``main.py``
is pinned by source, the same way ``test_topic_foundry_scheduler_policy.py``
pins the census gate, so a revert that only logs again fails here.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(HUB_ROOT), str(HUB_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from topic_foundry_aitown_ledger import (  # noqa: E402
    LAST_TRAIN_DECISION_KEY,
    LAST_TRAIN_OK_KEY,
    record_aitown_train_decision,
)

DECISION_FIELDS = {
    "ts",
    "triggered",
    "run_id",
    "status",
    "reason",
    "reason_kind",
    "holding_run_id",
    "error",
    "orion_run_id",
    "orion_status",
    "active_runs",
    "catchup_pending",
    "catchup_attempt",
    "scheduler_boot_ts",
    "ok_means",
}


class FakeRedis:
    def __init__(self) -> None:
        self.sets: list[tuple[str, str]] = []

    def set(self, key: str, value: str) -> bool:
        self.sets.append((key, value))
        return True


class RaisingRedis:
    def set(self, key: str, value: str) -> None:
        raise RuntimeError(f"redis down writing {key}")


class AsyncRedis:
    def __init__(self, *, fail_key: str | None = None) -> None:
        self.sets: list[tuple[str, str]] = []
        self.fail_key = fail_key

    def set(self, key: str, value: str):
        async def _do() -> bool:
            if key == self.fail_key:
                raise RuntimeError(f"redis down writing {key}")
            self.sets.append((key, value))
            return True

        return _do()


def _record(redis, **overrides):
    fields = dict(
        triggered=False,
        run_id=None,
        status=None,
        reason="vector_host_busy",
        reason_kind="gate",
        orion_run_id="orion-1",
        orion_status="complete",
        active_runs=[{"run_id": "x", "status": "queued", "stage": None}],
        catchup_pending=True,
        catchup_attempt=2,
        scheduler_boot_ts="2026-12-05T00:00:00+00:00",
        ts="2026-12-05T00:00:00+00:00",
    )
    fields.update(overrides)
    return record_aitown_train_decision(redis, **fields)


def test_skip_writes_decision_only(caplog: pytest.LogCaptureFixture) -> None:
    redis = FakeRedis()
    with caplog.at_level(logging.INFO):
        assert _record(redis) is None
    assert [key for key, _raw in redis.sets] == [LAST_TRAIN_DECISION_KEY]
    body = json.loads(redis.sets[0][1])
    assert set(body) == DECISION_FIELDS
    assert body["triggered"] is False
    assert body["run_id"] is None
    assert body["status"] is None
    assert body["reason"] == "vector_host_busy"
    assert body["reason_kind"] == "gate"
    assert body["holding_run_id"] is None
    assert body["error"] is None
    assert body["orion_run_id"] == "orion-1"
    assert body["orion_status"] == "complete"
    assert body["active_runs"] == [{"run_id": "x", "status": "queued", "stage": None}]
    assert body["catchup_pending"] is True
    assert body["catchup_attempt"] == 2
    assert body["scheduler_boot_ts"] == "2026-12-05T00:00:00+00:00"
    assert body["ok_means"] is None
    assert body["ts"] == "2026-12-05T00:00:00+00:00"
    assert "train_ledger_wrote" in caplog.text


def test_success_writes_both_keys_with_the_same_payload() -> None:
    redis = FakeRedis()
    assert (
        _record(
            redis,
            triggered=True,
            run_id="run-9",
            status="queued",
            reason=None,
            reason_kind="trigger",
            catchup_pending=False,
            catchup_attempt=0,
        )
        is None
    )
    assert [key for key, _raw in redis.sets] == [LAST_TRAIN_DECISION_KEY, LAST_TRAIN_OK_KEY]
    decision = json.loads(redis.sets[0][1])
    ok = json.loads(redis.sets[1][1])
    assert decision == ok
    assert decision["triggered"] is True
    assert decision["run_id"] == "run-9"
    assert decision["status"] == "queued"
    assert decision["reason_kind"] == "trigger"
    assert decision["ok_means"] == "trigger_returned_run_id"


def test_triggered_without_run_id_does_not_write_last_ok() -> None:
    redis = FakeRedis()
    _record(redis, triggered=True, run_id="  ", status="queued", reason="ok", reason_kind="trigger")
    assert [key for key, _raw in redis.sets] == [LAST_TRAIN_DECISION_KEY]


def test_omitted_ts_is_utc_iso() -> None:
    redis = FakeRedis()
    _record(redis, ts=None)
    body = json.loads(redis.sets[0][1])
    assert "T" in body["ts"]
    assert body["ts"].endswith("+00:00")


def test_redis_none_logs_and_does_not_raise(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert _record(None) is None
    assert "redis_unavailable" in caplog.text


def test_set_raising_logs_and_does_not_raise(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert _record(RaisingRedis()) is None
    assert "write_failed" in caplog.text


def test_async_set_writes_both_keys_when_awaited() -> None:
    redis = AsyncRedis()
    pending = _record(
        redis,
        triggered=True,
        run_id="run-9",
        status="queued",
        reason="ok",
        reason_kind="trigger",
        catchup_pending=False,
        catchup_attempt=0,
    )
    assert pending is not None
    asyncio.run(pending)
    assert [key for key, _raw in redis.sets] == [LAST_TRAIN_DECISION_KEY, LAST_TRAIN_OK_KEY]


def test_async_set_raising_does_not_raise(caplog: pytest.LogCaptureFixture) -> None:
    redis = AsyncRedis(fail_key=LAST_TRAIN_OK_KEY)
    pending = _record(
        redis,
        triggered=True,
        run_id="run-9",
        status="queued",
        reason="ok",
        reason_kind="trigger",
    )
    with caplog.at_level(logging.WARNING):
        asyncio.run(pending)
    # Decision key completes before ok; partial write is logged, not discarded.
    assert [key for key, _raw in redis.sets] == [LAST_TRAIN_DECISION_KEY]
    assert "write_failed" in caplog.text
    assert "train_ledger_partial" in caplog.text


def test_mill_busy_fields_round_trip() -> None:
    redis = FakeRedis()
    _record(
        redis,
        triggered=False,
        reason="vector_host_busy",
        reason_kind="gate",
        holding_run_id="hold-1",
        error=None,
    )
    body = json.loads(redis.sets[0][1])
    assert body["reason"] == "vector_host_busy"
    assert body["reason_kind"] == "gate"
    assert body["holding_run_id"] == "hold-1"


def test_main_loop_records_aitown_train_decision_on_skip_and_success() -> None:
    """Both branches of the AI Town train gate must call the ledger.

    A revert that only logs ``triggered=False`` would leave the policy tests
    green and drop the durable key again.
    """
    source = (HUB_ROOT / "scripts" / "main.py").read_text()
    body = source.split("_run_substrate_topic_foundry_scheduler")[1].split("async def ")[0]
    aitown = body.split("if not aitown_train_ok:", 1)[1]
    skip_side, after_trigger = aitown.split("trigger_topic_foundry_aitown_training_run", 1)
    success_side = after_trigger.split("trigger_topic_foundry_aitown_enrichment", 1)[0]
    assert "record_aitown_train_decision(" in skip_side
    assert "record_aitown_train_decision(" in success_side
    assert "triggered=False" in skip_side
    # Orion R1 Q1: dropping the await leaves an unawaited aioredis set coroutine
    # and every unit test still green. Pin both awaits + isawaitable checks.
    assert "inspect.isawaitable(_ledger_pending)" in skip_side
    assert "await _ledger_pending" in skip_side
    assert "inspect.isawaitable(_ledger_pending)" in success_side
    assert "await _ledger_pending" in success_side
    assert "reason_kind=\"gate\"" in skip_side or "reason_kind='gate'" in skip_side
    assert "train_trigger_failed" in success_side
    assert "holding_run_id" in success_side
    assert "_TF_AITOWN_CATCHUP_REASONS" in success_side
    assert "aitown_catchup_pending = True" in success_side
    # Orion R3 Q1: must increment like the census path, not assign 1 (which
    # pinned recurring 409s below AITOWN_CATCHUP_MAX_ATTEMPTS forever).
    assert "aitown_catchup_attempt += 1" in success_side
    assert "aitown_catchup_attempt = 1" not in success_side
    assert "ledger_catchup_pending" in body
    assert "aitown_scheduler_boot_ts" in body
    ledger = (HUB_ROOT / "scripts" / "topic_foundry_aitown_ledger.py").read_text()
    assert LAST_TRAIN_DECISION_KEY in ledger
    assert LAST_TRAIN_OK_KEY in ledger
    assert "Key inventory" in ledger
    assert "trigger_returned_run_id" in ledger
    assert "holding_run_id" in ledger

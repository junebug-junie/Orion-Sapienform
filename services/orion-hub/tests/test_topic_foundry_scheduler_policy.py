"""Pins the behaviour branch 3 is actually selling.

Review finding 2026-08-28: nothing tested the sleep-ordering change. Reverting
the loop to its old unconditional `await asyncio.sleep(interval)` left all 33
hub tests green -- the headline fix was unpinned. The timing/retry decision now
lives in a pure module so it can be asserted directly.

The bug: at SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_INTERVAL_SEC=86400 the loop slept
a full day BEFORE its first tick, so it needed 24 unbroken hours of Hub uptime
to fire even once. Confirmed live: it never had.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(HUB_ROOT), str(HUB_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from topic_foundry_scheduler_policy import (  # noqa: E402
    AITOWN_CATCHUP_DELAY_SEC,
    AITOWN_CATCHUP_MAX_ATTEMPTS,
    AITOWN_CATCHUP_REASONS,
    RETRYABLE_TRIGGER_REASONS,
    STARTUP_TICK_DELAY_SEC,
    STARTUP_TICK_MAX_ATTEMPTS,
    next_wait_seconds,
    run_holds_vector_host,
    should_retry_startup_tick,
    should_trigger_aitown_train,
)

PROD_INTERVAL = 86400.0


def test_first_wait_is_the_startup_delay_not_a_whole_interval() -> None:
    """This single assertion is the patch. If it regresses, the scheduler is
    back to needing a day of uptime to run once."""
    wait = next_wait_seconds(startup_pending=True, interval_sec=PROD_INTERVAL)
    assert wait == STARTUP_TICK_DELAY_SEC
    assert wait < PROD_INTERVAL


def test_steady_state_still_uses_the_configured_interval() -> None:
    assert next_wait_seconds(startup_pending=False, interval_sec=PROD_INTERVAL) == PROD_INTERVAL


def test_aitown_catchup_shortens_steady_state_wait() -> None:
    wait = next_wait_seconds(
        startup_pending=False,
        interval_sec=PROD_INTERVAL,
        aitown_catchup_pending=True,
        aitown_catchup_attempt=0,
    )
    assert wait == AITOWN_CATCHUP_DELAY_SEC
    assert wait < PROD_INTERVAL


def test_aitown_catchup_falls_back_after_max_attempts() -> None:
    wait = next_wait_seconds(
        startup_pending=False,
        interval_sec=PROD_INTERVAL,
        aitown_catchup_pending=True,
        aitown_catchup_attempt=AITOWN_CATCHUP_MAX_ATTEMPTS,
    )
    assert wait == PROD_INTERVAL


def test_startup_retries_back_off_but_stay_well_inside_one_interval() -> None:
    waits = [
        next_wait_seconds(startup_pending=True, interval_sec=PROD_INTERVAL, attempt=a)
        for a in range(STARTUP_TICK_MAX_ATTEMPTS)
    ]
    # Hand-computed from a 30s base: 30, 60, 120, 240.
    assert waits == [30.0, 60.0, 120.0, 240.0]
    assert sum(waits) < PROD_INTERVAL


def test_a_backed_off_retry_never_waits_longer_than_the_normal_cadence() -> None:
    """On a short configured interval the interval tick is the better deal."""
    assert next_wait_seconds(startup_pending=True, interval_sec=10.0, attempt=9) == 10.0


@pytest.mark.parametrize("reason", sorted(RETRYABLE_TRIGGER_REASONS))
def test_a_tick_that_could_not_reach_topic_foundry_is_retried(reason: str) -> None:
    """Hub and orion-topic-foundry come up together; the first tick can easily
    land before topic-foundry is answering."""
    assert should_retry_startup_tick({"triggered": False, "reason": reason}, attempt=0) is True


def test_a_raising_tick_is_retried() -> None:
    assert should_retry_startup_tick(None, attempt=0) is True


def test_a_successful_tick_is_not_retried() -> None:
    assert should_retry_startup_tick({"triggered": True, "run_id": "r"}, attempt=0) is False


def test_a_non_transient_failure_is_not_retried() -> None:
    """"Nothing to do" is not "could not reach it"."""
    assert (
        should_retry_startup_tick(
            {"triggered": False, "reason": "enrich_limit_non_positive"}, attempt=0
        )
        is False
    )


def test_retries_are_bounded() -> None:
    reason = sorted(RETRYABLE_TRIGGER_REASONS)[0]
    summary = {"triggered": False, "reason": reason}
    assert should_retry_startup_tick(summary, attempt=STARTUP_TICK_MAX_ATTEMPTS - 2) is True
    assert should_retry_startup_tick(summary, attempt=STARTUP_TICK_MAX_ATTEMPTS - 1) is False
    assert should_retry_startup_tick(None, attempt=STARTUP_TICK_MAX_ATTEMPTS) is False


def test_main_loop_waits_via_the_policy_rather_than_a_bare_interval_sleep() -> None:
    """Guards the wiring, not just the policy: a revert to the old
    unconditional `await asyncio.sleep(topic_foundry_interval_sec)` would leave
    every assertion above green while restoring the bug."""
    source = (HUB_ROOT / "scripts" / "main.py").read_text()
    body = source.split("_run_substrate_topic_foundry_scheduler")[1].split("async def ")[0]
    assert "_tf_next_wait_seconds(" in body
    assert "aitown_catchup_pending=" in body
    assert "await asyncio.sleep(topic_foundry_interval_sec)" not in body


def test_queued_run_holds_vector_host() -> None:
    assert run_holds_vector_host({"status": "queued", "stage": None}) is True


def test_training_run_holds_vector_host() -> None:
    from datetime import datetime, timezone

    young = datetime.now(timezone.utc).isoformat()
    assert run_holds_vector_host({"status": "running", "stage": "training", "created_at": young}) is True
    assert run_holds_vector_host({"status": "running", "stage": "mill_hold", "created_at": young}) is True
    assert run_holds_vector_host({"status": "running", "stage": None, "created_at": young}) is True


def test_aged_mill_hold_does_not_hold_vector_host() -> None:
    """Stranded drift hold past mill age must not starve AI Town (Orion R3)."""
    aged = "2026-01-01T00:00:00+00:00"
    assert run_holds_vector_host({"status": "running", "stage": "mill_hold", "started_at": aged}) is False
    assert run_holds_vector_host({"status": "running", "stage": "training", "created_at": aged}) is False


def test_enriching_run_does_not_hold_vector_host() -> None:
    """enrichment.py sets running/enriching with no embedding calls."""
    assert run_holds_vector_host({"status": "running", "stage": "enriching"}) is False


def test_unknown_status_fails_closed_on_census_row() -> None:
    assert run_holds_vector_host({"status": "weird_future_status"}) is True


def test_aitown_train_allowed_when_census_clear_and_orion_complete() -> None:
    ok, reason = should_trigger_aitown_train(
        orion_train_summary={"triggered": True, "status": "complete", "run_id": "r"},
        active_runs=[],
    )
    assert ok is True
    assert reason == "ok"


def test_aitown_catchup_budget_covers_observed_max_mill_hold() -> None:
    """Last short catch-up wait is (MAX-1)×900s; must clear the mill age bound."""
    from scripts.topic_foundry_scheduler_policy import MILL_HOLDER_MAX_AGE_SEC

    assert AITOWN_CATCHUP_DELAY_SEC * (AITOWN_CATCHUP_MAX_ATTEMPTS - 1) >= MILL_HOLDER_MAX_AGE_SEC


def test_aitown_train_waits_on_live_vector_host_busy() -> None:
    ok, reason = should_trigger_aitown_train(
        orion_train_summary={"triggered": True, "status": "complete", "run_id": "r"},
        active_runs=[{"run_id": "x", "status": "queued", "stage": None}],
    )
    assert ok is False
    assert reason == "vector_host_busy"


def test_aitown_train_allows_when_only_enriching_is_active() -> None:
    ok, reason = should_trigger_aitown_train(
        orion_train_summary={"triggered": True, "status": "complete", "run_id": "r"},
        active_runs=[{"run_id": "x", "status": "running", "stage": "enriching"}],
    )
    assert ok is True
    assert reason == "ok"


def test_aitown_train_fails_closed_without_census() -> None:
    ok, reason = should_trigger_aitown_train(
        orion_train_summary={"triggered": True, "status": "complete", "run_id": "r"},
        active_runs=None,
    )
    assert ok is False
    assert reason == "active_runs_census_unavailable"


def test_aitown_train_skips_retryable_orion_failure() -> None:
    ok, reason = should_trigger_aitown_train(
        orion_train_summary={"triggered": False, "reason": "train_trigger_failed"},
        active_runs=[],
    )
    assert ok is False
    assert reason == "orion_train_retryable_failure"


def test_aitown_train_fails_closed_on_missing_orion_status() -> None:
    ok, reason = should_trigger_aitown_train(
        orion_train_summary={"triggered": True, "run_id": "r"},
        active_runs=[],
    )
    assert ok is False
    assert reason == "orion_train_status_missing"


def test_aitown_train_fails_closed_on_unknown_orion_status() -> None:
    ok, reason = should_trigger_aitown_train(
        orion_train_summary={"triggered": True, "status": "limbo", "run_id": "r"},
        active_runs=[],
    )
    assert ok is False
    assert reason == "orion_train_status_unknown"


def test_aitown_train_belt_and_braces_on_just_queued_orion() -> None:
    """If census races ahead of the just-queued Orion row, summary still blocks."""
    ok, reason = should_trigger_aitown_train(
        orion_train_summary={"triggered": True, "status": "queued", "run_id": "r"},
        active_runs=[],
    )
    assert ok is False
    assert reason == "orion_train_active"


def test_census_unavailable_and_retryable_are_catchup_reasons() -> None:
    assert "active_runs_census_unavailable" in AITOWN_CATCHUP_REASONS
    assert "orion_train_retryable_failure" in AITOWN_CATCHUP_REASONS


def test_main_loop_gates_aitown_train_through_live_census() -> None:
    source = (HUB_ROOT / "scripts" / "main.py").read_text()
    body = source.split("_run_substrate_topic_foundry_scheduler")[1].split("async def ")[0]
    assert "_tf_should_trigger_aitown_train(" in body
    assert "_tf_list_active_runs" in body
    assert "active_runs=active_runs" in body
    assert "aitown_catchup_pending = True" in body
    assert "aitown_catchup_attempt" in body
    policy = Path(HUB_ROOT / "scripts" / "topic_foundry_scheduler_policy.py").read_text()
    assert "vector_host_busy" in policy
    assert "active_runs_census_unavailable" in policy
    client = Path(HUB_ROOT / "scripts" / "topic_foundry_client.py").read_text()
    assert '"items" not in payload' in client or '"items" in payload' in client
    assert 'elif "runs" in payload' not in client
    assert "ACTIVE_RUNS_TIMEOUT_SEC" in client

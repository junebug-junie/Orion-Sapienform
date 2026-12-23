"""Deterministic unit, rule, sweeper, guard, Postgres-store, and SQL-contract tests for the shared model-call counter (Step 7a/7b, issues #5159, #5570, #5571)."""

from __future__ import annotations

import itertools
import os
import re
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional
from zoneinfo import ZoneInfo

import pytest

from orion import sql_migration_drift as drift
from orion.exploration import call_budget
from orion.exploration.call_budget import (
    ACTIVE_COUNTS_SQL,
    BAND_GROUPS,
    BUDGET_STATUS_META_SQL,
    CALL_BUDGET_LOCK_KEY,
    CALLER_MISTAKE_REASONS,
    COUNTED_USES,
    DAILY_TOTAL_LIMIT,
    DAYTIME_HOURLY_LIMIT,
    DEFAULT_BAND_LIMITS,
    DEFAULT_EXPLORATION_SHARE,
    DEFAULT_HOURLY_STALE_AFTER_SEC,
    DEFAULT_UNCLAIMED_STALE_AFTER_SEC,
    EXPLORATION_SHARE_ENV,
    EXPLORATION_SHARE_MAX,
    INSERT_EVENT_SQL,
    INSERT_REFUSAL_SQL,
    LOCK_SQL,
    MARK_CONSUMED_SQL,
    MARK_DISPATCHED_SQL,
    NON_COUNTED_USES,
    PRUNE_REFUSALS_SQL,
    REASON_BAND_LIMIT_EXHAUSTED,
    REASON_CALL_NOT_FOUND,
    REASON_CALL_NOT_RESERVED,
    REASON_CALL_SWEPT,
    REASON_DAILY_TOTAL_EXHAUSTED,
    REASON_DAYTIME_HOURLY_EXHAUSTED,
    REASON_EXPLORATION_SHARE_EXHAUSTED,
    REASON_EXPLORATION_SHARE_ZERO,
    REASON_ORPHANED,
    REASON_HELD_TOO_LONG,
    REASON_SWEPT_SENT,
    REFUND_CALL_SQL,
    REFUSAL_REASONS,
    SELECT_EVENT_FOR_CLAIM_SQL,
    SELECT_RESERVED_FOR_SWEEP_SQL,
    STAMP_HOURLY_CLAIM_SQL,
    SWEEP_COUNT_SENT_CALLS_SQL,
    SWEEP_REFUND_CALLS_SQL,
    CallBudgetConfig,
    CallBudgetEvent,
    InMemoryCallBudget,
    PostgresCallBudget,
    band_group_for,
    gateway_outcome_reached_model,
    guard_reserved_call,
    is_counted_use,
    is_denver_daytime,
    reserved_model_call,
    snapshot_from_counts_row,
)

REPO = Path(__file__).resolve().parents[3]
DENVER = ZoneInfo("America/Denver")
_WORK = itertools.count(1)


def new_work() -> str:
    """A ``caller_ref`` nobody used before: each ask is its own piece of work."""
    return f"test:{next(_WORK)}"


def _denver(year: int, month: int, day: int, hour: int, minute: int = 0, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=DENVER).astimezone(timezone.utc)


# --- Config & input validation ----------------------------------------------------------------------------------------


def test_default_config_sets_exploration_share_to_zero_and_spec_limits() -> None:
    cfg = CallBudgetConfig()
    assert cfg.daily_total_limit == 600
    assert cfg.exploration_share == 0
    assert cfg.daytime_hourly_limit == 15
    assert cfg.daytime_start_hour == 6
    assert cfg.daytime_end_hour == 19
    assert cfg.timezone_name == "America/Denver"
    assert dict(cfg.band_limits) == {
        "bands_0_1": 100,
        "band_2": 250,
        "band_3": 150,
        "bands_4_5": 100,
    }
    assert sum(cfg.band_limits.values()) == DAILY_TOTAL_LIMIT

    env_cfg = CallBudgetConfig.from_env({})
    assert env_cfg.exploration_share == DEFAULT_EXPLORATION_SHARE == 0
    assert CallBudgetConfig.from_env({EXPLORATION_SHARE_ENV: ""}).exploration_share == 0
    assert CallBudgetConfig.from_env({EXPLORATION_SHARE_ENV: "120"}).exploration_share == EXPLORATION_SHARE_MAX


@pytest.mark.parametrize("raw", ["-1", "121", "999", "abc", "12.5"])
def test_env_exploration_share_rejects_out_of_range_or_invalid_values(raw: str) -> None:
    with pytest.raises(ValueError):
        CallBudgetConfig.from_env({EXPLORATION_SHARE_ENV: raw})


def test_counted_vs_non_counted_uses() -> None:
    for use in COUNTED_USES:
        assert is_counted_use(use) is True
    for use in NON_COUNTED_USES:
        assert is_counted_use(use) is False

    budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=120))
    now = _denver(2026, 12, 20, 22, 0)
    for excluded in NON_COUNTED_USES:
        with pytest.raises(ValueError, match="use_kind"):
            budget.reserve_call(excluded, band=2, now=now, caller_ref=new_work())


@pytest.mark.parametrize(
    ("band", "expected"),
    [(0, "bands_0_1"), (1, "bands_0_1"), (2, "band_2"), (3, "band_3"), (4, "bands_4_5"), (5, "bands_4_5")],
)
def test_band_group_mapping(band: int, expected: str) -> None:
    assert band_group_for(band) == expected


@pytest.mark.parametrize("bad_band", [-1, 6, True, False, "2"])
def test_invalid_band_rejected(bad_band: Any) -> None:
    with pytest.raises(ValueError):
        band_group_for(bad_band)


# --- Exploration share (default 0, cap 120, asymmetric sharing) -------------------------------------------------------


def test_default_zero_exploration_share_blocks_explorers_and_investigations_but_allows_replicants() -> None:
    budget = InMemoryCallBudget(CallBudgetConfig.from_env({}))
    night = _denver(2026, 12, 20, 22, 0)

    exp = budget.reserve_call("explorer", band=2, now=night, caller_ref=new_work())
    assert exp.allowed is False
    assert exp.reason == REASON_EXPLORATION_SHARE_ZERO
    assert exp.call_ids == ()

    inv = budget.reserve_call("investigation", band=3, now=night, caller_ref=new_work())
    assert inv.allowed is False
    assert inv.reason == REASON_EXPLORATION_SHARE_ZERO

    rep = budget.reserve_call("replicant", band=2, now=night, caller_ref=new_work())
    assert rep.allowed is True
    assert rep.snapshot.total_used_24h == 1
    assert rep.snapshot.replicant_used_24h == 1
    assert rep.snapshot.exploration_used_24h == 0


def test_exploration_stops_at_share_120_even_while_replicants_have_calls_left() -> None:
    budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=120))
    night = _denver(2026, 12, 20, 21, 0)

    for _ in range(80):
        res = budget.reserve_call("explorer", band=2, now=night, caller_ref=new_work())
        assert res.allowed is True
    for _ in range(40):
        res = budget.reserve_call("investigation", band=3, now=night, caller_ref=new_work())
        assert res.allowed is True

    # 121st exploration call refused even though 480 total calls remain and bands 2 & 3 have room.
    blocked_exp = budget.reserve_call("explorer", band=2, now=night, caller_ref=new_work())
    assert blocked_exp.allowed is False
    assert blocked_exp.reason == REASON_EXPLORATION_SHARE_EXHAUSTED
    assert blocked_exp.snapshot.exploration_used_24h == 120
    assert blocked_exp.snapshot.exploration_remaining_24h == 0
    assert blocked_exp.snapshot.total_remaining_24h == 480

    blocked_inv = budget.reserve_call("investigation", band=3, now=night, caller_ref=new_work())
    assert blocked_inv.allowed is False
    assert blocked_inv.reason == REASON_EXPLORATION_SHARE_EXHAUSTED

    # Replicants still use the remaining capacity freely.
    rep = budget.reserve_call("replicant", band=2, now=night, caller_ref=new_work())
    assert rep.allowed is True
    assert rep.snapshot.total_used_24h == 121


def test_unused_exploration_share_stays_available_to_replicants_up_to_600() -> None:
    budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=120))
    night = _denver(2026, 12, 20, 21, 0)

    # Replicants use all 600 calls across the four band groups while exploration uses 0.
    for band, limit in ((0, 100), (2, 250), (3, 150), (5, 100)):
        for _ in range(limit):
            assert budget.reserve_call("replicant", band=band, now=night, caller_ref=new_work()).allowed is True

    snap = budget.snapshot(night)
    assert snap.total_used_24h == 600
    assert snap.total_remaining_24h == 0
    assert snap.replicant_used_24h == 600
    assert snap.exploration_used_24h == 0


# --- Rolling 24h ceiling & band limits --------------------------------------------------------------------------------


def test_band_limits_enforced_across_shared_groups_0_1_and_4_5() -> None:
    budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=120))
    night = _denver(2026, 12, 20, 22, 0)

    # Bands 0 and 1 share a 100-call 24h limit.
    for _ in range(60):
        assert budget.reserve_call("replicant", band=0, now=night, caller_ref=new_work()).allowed is True
    for _ in range(40):
        assert budget.reserve_call("replicant", band=1, now=night, caller_ref=new_work()).allowed is True
    blocked_b0 = budget.reserve_call("replicant", band=0, now=night, caller_ref=new_work())
    blocked_b1 = budget.reserve_call("replicant", band=1, now=night, caller_ref=new_work())
    assert blocked_b0.allowed is False and blocked_b0.reason == REASON_BAND_LIMIT_EXHAUSTED
    assert blocked_b1.allowed is False and blocked_b1.reason == REASON_BAND_LIMIT_EXHAUSTED

    # Band 2 limit = 250.
    for _ in range(250):
        assert budget.reserve_call("replicant", band=2, now=night, caller_ref=new_work()).allowed is True
    blocked_b2 = budget.reserve_call("replicant", band=2, now=night, caller_ref=new_work())
    assert blocked_b2.allowed is False and blocked_b2.reason == REASON_BAND_LIMIT_EXHAUSTED

    # Band 3 limit = 150.
    for _ in range(150):
        assert budget.reserve_call("replicant", band=3, now=night, caller_ref=new_work()).allowed is True
    blocked_b3 = budget.reserve_call("replicant", band=3, now=night, caller_ref=new_work())
    assert blocked_b3.allowed is False and blocked_b3.reason == REASON_BAND_LIMIT_EXHAUSTED

    # Bands 4 and 5 share a 100-call 24h limit.
    for _ in range(50):
        assert budget.reserve_call("replicant", band=4, now=night, caller_ref=new_work()).allowed is True
    for _ in range(50):
        assert budget.reserve_call("replicant", band=5, now=night, caller_ref=new_work()).allowed is True
    blocked_b4 = budget.reserve_call("replicant", band=4, now=night, caller_ref=new_work())
    blocked_b5 = budget.reserve_call("replicant", band=5, now=night, caller_ref=new_work())
    assert blocked_b4.allowed is False and blocked_b4.reason == REASON_BAND_LIMIT_EXHAUSTED
    assert blocked_b5.allowed is False and blocked_b5.reason == REASON_BAND_LIMIT_EXHAUSTED


def test_rolling_24h_total_ceiling_600_and_exact_rolling_window_expiry() -> None:
    # Give each band extra room so we isolate the 600 daily total refusal reason directly.
    cfg = CallBudgetConfig(
        daily_total_limit=600,
        exploration_share=120,
        band_limits={"bands_0_1": 600, "band_2": 600, "band_3": 600, "bands_4_5": 600},
    )
    budget = InMemoryCallBudget(cfg)
    t0 = _denver(2026, 12, 20, 21, 0)

    for _ in range(600):
        made = budget.reserve_call("replicant", band=2, now=t0, caller_ref=new_work())
        assert made.allowed is True and budget.mark_consumed(made.call_id, t0) is True

    # At t0 + 23h 59m 59s, still full (no midnight reset). Check band 3 (0 used in band 3) so
    # the 600 daily total ceiling itself is what refuses, not band 2's limit.
    almost_24h = t0 + timedelta(hours=23, minutes=59, seconds=59)
    blocked = budget.reserve_call("replicant", band=3, now=almost_24h, caller_ref=new_work())
    assert blocked.allowed is False
    assert blocked.reason == REASON_DAILY_TOTAL_EXHAUSTED

    # Exactly 24h later, the t0 calls roll out of the rolling 24h window.
    at_24h = t0 + timedelta(hours=24)
    allowed = budget.reserve_call("replicant", band=3, now=at_24h, caller_ref=new_work())
    assert allowed.allowed is True
    assert allowed.snapshot.total_used_24h == 1


# --- Denver daytime 15/h cap vs night (MST & MDT) ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("month", "day", "hour", "minute", "expected_daytime"),
    [
        # Winter (MST, UTC-7)
        (12, 20, 5, 59, False),
        (12, 20, 6, 0, True),
        (12, 20, 12, 30, True),
        (12, 20, 18, 59, True),
        (12, 20, 19, 0, False),
        (12, 20, 23, 0, False),
        # Summer (MDT, UTC-6)
        (7, 15, 5, 59, False),
        (7, 15, 6, 0, True),
        (7, 15, 18, 59, True),
        (7, 15, 19, 0, False),
    ],
)
def test_denver_daytime_boundaries_mst_and_mdt(
    month: int, day: int, hour: int, minute: int, expected_daytime: bool
) -> None:
    ts = _denver(2026, month, day, hour, minute)
    assert is_denver_daytime(ts) is expected_daytime


def test_daytime_hourly_cap_is_15_and_night_is_uncapped() -> None:
    budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=120))
    daytime = _denver(2026, 12, 20, 10, 0)

    for idx in range(DAYTIME_HOURLY_LIMIT):
        use = "explorer" if idx < 5 else "replicant"
        res = budget.reserve_call(use, band=2, now=daytime, caller_ref=new_work())
        assert res.allowed is True

    # 16th call in the same Denver daytime hour is refused across all uses.
    blocked = budget.reserve_call("replicant", band=2, now=daytime + timedelta(minutes=59), caller_ref=new_work())
    assert blocked.allowed is False
    assert blocked.reason == REASON_DAYTIME_HOURLY_EXHAUSTED
    assert blocked.snapshot.hourly_used_1h == 15
    assert blocked.snapshot.hourly_remaining_1h == 0

    # Once 1 hour rolls past, the daytime hour opens again.
    next_hour = daytime + timedelta(hours=1)
    reopened = budget.reserve_call("replicant", band=2, now=next_hour, caller_ref=new_work())
    assert reopened.allowed is True
    assert reopened.snapshot.hourly_used_1h == 1
    assert reopened.snapshot.hourly_remaining_1h == 14

    # At 19:00 Denver (night), more than 15 calls in one hour are allowed.
    night = _denver(2026, 12, 20, 19, 0)
    for _ in range(30):
        res = budget.reserve_call("replicant", band=2, now=night, caller_ref=new_work())
        assert res.allowed is True
    assert budget.snapshot(night).is_daytime_denver is False
    assert budget.snapshot(night).hourly_remaining_1h is None


# --- Reserve, consume, refund, and planned investigation batch --------------------------------------------------------


def test_refund_releases_24h_share_band_and_hourly_quota_while_consumed_stays_counted() -> None:
    budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=120))
    daytime = _denver(2026, 12, 20, 14, 0)

    # Fill the daytime hourly cap with 14 replicant calls + 1 explorer call.
    for _ in range(14):
        assert budget.reserve_call("replicant", band=2, now=daytime, caller_ref=new_work()).allowed is True
    exp = budget.reserve_call("explorer", band=2, now=daytime, caller_ref=new_work())
    assert exp.allowed is True and exp.call_id is not None

    # Hour is now full.
    assert budget.reserve_call("replicant", band=2, now=daytime, caller_ref=new_work()).reason == REASON_DAYTIME_HOURLY_EXHAUSTED

    # The explorer call never reached a model -> refund it.
    assert budget.refund_call(exp.call_id, daytime + timedelta(seconds=5), reason="gpu_pool_denied") is True
    # Second refund is a clean False no-op.
    assert budget.refund_call(exp.call_id, daytime + timedelta(seconds=6)) is False

    ev = budget.get_event(exp.call_id)
    assert ev is not None and ev.status == "refunded" and ev.refund_reason == "gpu_pool_denied"

    snap = budget.snapshot(daytime + timedelta(seconds=10))
    assert snap.total_used_24h == 14
    assert snap.exploration_used_24h == 0
    assert snap.band_used_24h["band_2"] == 14
    assert snap.hourly_used_1h == 14
    assert snap.hourly_remaining_1h == 1

    # Now a new call fits in the refunded slot, reaches a model (consumed), and cannot be refunded even if it errored.
    new_call = budget.reserve_call("explorer", band=2, now=daytime + timedelta(seconds=15), caller_ref=new_work())
    assert new_call.allowed is True and new_call.call_id is not None
    assert budget.mark_consumed(new_call.call_id, daytime + timedelta(seconds=16)) is True
    assert budget.refund_call(new_call.call_id, daytime + timedelta(seconds=17), reason="model_error") is False
    assert budget.snapshot(daytime + timedelta(seconds=18)).total_used_24h == 15


def test_planned_investigation_reserves_24h_up_front_and_claims_hourly_one_call_at_a_time() -> None:
    budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=120))
    daytime = _denver(2026, 12, 20, 11, 0)

    # 13 calls already used in the current daytime hour.
    for _ in range(13):
        assert budget.reserve_call("replicant", band=2, now=daytime, caller_ref=new_work()).allowed is True

    # Investigation reserves 10 planned calls in band 3 up front against 24h/band/share (does not take hourly slots yet).
    plan = budget.reserve_planned_calls(
        "investigation", band=3, count=10, now=daytime, caller_ref="run:work-inv-1"
    )
    assert plan.allowed is True
    assert len(plan.call_ids) == 10
    assert plan.snapshot.total_used_24h == 23
    assert plan.snapshot.exploration_used_24h == 10
    assert plan.snapshot.band_used_24h["band_3"] == 10
    assert plan.snapshot.hourly_used_1h == 13

    # Claim hourly slots one call at a time: first 2 succeed, 3rd waits for the hour to clear.
    c1 = budget.claim_hourly_slot(plan.call_ids[0], daytime + timedelta(minutes=1))
    c2 = budget.claim_hourly_slot(plan.call_ids[1], daytime + timedelta(minutes=2))
    c3 = budget.claim_hourly_slot(plan.call_ids[2], daytime + timedelta(minutes=3))
    assert c1.allowed is True
    assert c2.allowed is True
    assert c3.allowed is False and c3.reason == REASON_DAYTIME_HOURLY_EXHAUSTED
    # Idempotent re-claim on an already-claimed reserved call stays allowed.
    assert budget.claim_hourly_slot(plan.call_ids[0], daytime + timedelta(minutes=3)).allowed is True

    # Mark first 2 consumed, refund remaining 8 because investigation finished early.
    assert budget.mark_consumed(plan.call_ids[0], daytime + timedelta(minutes=2)) is True
    assert budget.mark_consumed(plan.call_ids[1], daytime + timedelta(minutes=3)) is True
    refunded = budget.refund_calls(plan.call_ids[2:], daytime + timedelta(minutes=4), reason="finished_early")
    assert refunded == 8

    after = budget.snapshot(daytime + timedelta(minutes=5))
    assert after.total_used_24h == 15
    assert after.exploration_used_24h == 2
    assert after.band_used_24h["band_3"] == 2
    assert after.hourly_used_1h == 15


def test_ten_calls_inside_one_gpu_hold_count_as_ten() -> None:
    budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=120))
    night = _denver(2026, 12, 20, 22, 0)
    shared_lease_id = "gpu-lease-hold-999"

    call_ids: list[str] = []
    for idx in range(10):
        res = budget.reserve_call(
            "investigation",
            band=3,
            now=night + timedelta(seconds=idx),
            caller_ref="run:inv-hold-batch",
            gpu_lease_id=shared_lease_id,
        )
        assert res.allowed is True and res.call_id is not None
        assert budget.mark_consumed(res.call_id, night + timedelta(seconds=idx + 1)) is True
        call_ids.append(res.call_id)

    assert len(set(call_ids)) == 10
    assert all(budget.get_event(cid).gpu_lease_id == shared_lease_id for cid in call_ids)  # type: ignore[union-attr]
    snap = budget.snapshot(night + timedelta(seconds=20))
    assert snap.total_used_24h == 10
    assert snap.investigation_used_24h == 10
    assert snap.exploration_used_24h == 10
    assert snap.band_used_24h["band_3"] == 10
    assert snap.hourly_used_1h == 10


# --- PostgresCallBudget store tests (deterministic fake psycopg connection) -------------------------------------------


class _FakeCursor:
    def __init__(self, row: Any = None, rows: Optional[list[Any]] = None) -> None:
        self._row = row
        self._rows = list(rows) if rows is not None else ([] if row is None else [row])

    def fetchone(self) -> Any:
        return self._row

    def fetchall(self) -> list[Any]:
        return list(self._rows)


class _FakePostgresConn:
    """In-memory psycopg-compatible fake that executes the exact SQL constants of PostgresCallBudget."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.refusal_rows: list[dict[str, Any]] = []
        self.locks_taken: list[int] = []
        self.in_tx: bool = False
        self.tx_count: int = 0

    @contextmanager
    def transaction(self):
        self.in_tx = True
        self.tx_count += 1
        try:
            yield self
        finally:
            self.in_tx = False

    def execute(self, sql: str, params: Optional[Mapping[str, Any]] = None) -> _FakeCursor:
        p = dict(params or {})
        if sql == LOCK_SQL:
            assert self.in_tx is True
            self.locks_taken.append(int(p["lock_key"]))
            return _FakeCursor((None,))
        if sql == ACTIVE_COUNTS_SQL:
            now = p["now"]
            day_cutoff = p["day_cutoff"]
            hour_cutoff = p["hour_cutoff"]
            active_day = [
                r for r in self.rows.values()
                if r["reserved_at"] <= now
                and (
                    r["status"] == "reserved"
                    or (r["status"] == "consumed" and (r["reserved_at"] > day_cutoff or r["consumed_at"] > day_cutoff))
                )
            ]
            active_hour = [
                r for r in self.rows.values()
                if r["status"] != "refunded"
                and r["hourly_claimed_at"] is not None
                and hour_cutoff < r["hourly_claimed_at"] <= now
            ]
            return _FakeCursor(
                {
                    "total_used_24h": len(active_day),
                    "replicant_used_24h": sum(1 for r in active_day if r["use_kind"] == "replicant"),
                    "explorer_used_24h": sum(1 for r in active_day if r["use_kind"] == "explorer"),
                    "investigation_used_24h": sum(1 for r in active_day if r["use_kind"] == "investigation"),
                    "bands_0_1_used_24h": sum(1 for r in active_day if r["band_group"] == "bands_0_1"),
                    "band_2_used_24h": sum(1 for r in active_day if r["band_group"] == "band_2"),
                    "band_3_used_24h": sum(1 for r in active_day if r["band_group"] == "band_3"),
                    "bands_4_5_used_24h": sum(1 for r in active_day if r["band_group"] == "bands_4_5"),
                    "hourly_used_1h": len(active_hour),
                }
            )
        if sql == BUDGET_STATUS_META_SQL:
            now = p["now"]
            day_cutoff = p["day_cutoff"]
            observations: list[tuple[datetime, int, int]] = []
            day_shares: list[int] = []
            for r in self.rows.values():
                if r["exploration_share_at_reserve"] is not None and r["reserved_at"] <= now:
                    val = int(r["exploration_share_at_reserve"])
                    observations.append((r["reserved_at"], 0, val))
                    if day_cutoff < r["reserved_at"] <= now:
                        day_shares.append(val)
            for rr in self.refusal_rows:
                if rr["last_refused_at"] <= now:
                    val = int(rr["exploration_share_at_refusal"])
                    observations.append((rr["last_refused_at"], 1, val))
                    if day_cutoff < rr["last_refused_at"] <= now:
                        day_shares.append(val)
            effective_share = None
            if observations:
                observations.sort(key=lambda item: (item[0], -item[1]), reverse=True)
                effective_share = observations[0][2]
            day_refusals = [
                rr for rr in self.refusal_rows if day_cutoff < rr["last_refused_at"] <= now
            ]
            by_reason: dict[str, int] = {}
            for reason, work in {(rr["reason"], rr["work_key"]) for rr in day_refusals}:
                by_reason[reason] = by_reason.get(reason, 0) + max(
                    int(rr["requested_count"])
                    for rr in day_refusals
                    if (rr["reason"], rr["work_key"]) == (reason, work)
                )
            said_no = [rr for rr in day_refusals if rr["reason"] not in CALLER_MISTAKE_REASONS]
            works = {rr["work_key"] for rr in said_no}
            return _FakeCursor(
                {
                    "exploration_share_effective": effective_share,
                    "refused_24h": sum(
                        max(int(rr["requested_count"]) for rr in said_no if rr["work_key"] == work)
                        for work in works
                    ),
                    "refused_by_reason_24h": by_reason,
                    "refused_events_24h": sum(rr["attempts"] for rr in said_no),
                    "refused_work_24h": len(works),
                    "exploration_share_min_24h": min(day_shares) if day_shares else None,
                    "exploration_share_max_24h": max(day_shares) if day_shares else None,
                }
            )
        if sql == INSERT_EVENT_SQL:
            assert self.in_tx is True
            cid = p["call_id"]
            assert cid not in self.rows
            self.rows[cid] = {
                "call_id": cid,
                "use_kind": p["use_kind"],
                "band": p["band"],
                "band_group": p["band_group"],
                "status": "reserved",
                "reserved_at": p["reserved_at"],
                "hourly_claimed_at": p["hourly_claimed_at"],
                "consumed_at": None,
                "refunded_at": None,
                "refund_reason": None,
                "caller_ref": p["caller_ref"],
                "gpu_lease_id": p["gpu_lease_id"],
                "plan_batch_id": p["plan_batch_id"],
                "exploration_share_at_reserve": p["exploration_share_at_reserve"],
                "dispatched_at": None,
            }
            return _FakeCursor(None)
        if sql == INSERT_REFUSAL_SQL:
            assert self.in_tx is True
            for rr in self.refusal_rows:
                if rr["refusal_id"] == p["refusal_id"]:
                    rr["attempts"] += 1
                    rr["last_refused_at"] = max(rr["last_refused_at"], p["refused_at"])
                    rr["requested_count"] = max(rr["requested_count"], p["requested_count"])
                    rr["call_id"] = p["call_id"] or rr["call_id"]
                    return _FakeCursor(None)
            self.refusal_rows.append(
                {
                    "refusal_id": p["refusal_id"],
                    "refused_at": p["refused_at"],
                    "op": p["op"],
                    "use_kind": p["use_kind"],
                    "band": p["band"],
                    "band_group": p["band_group"],
                    "requested_count": p["requested_count"],
                    "reason": p["reason"],
                    "exploration_share_at_refusal": p["exploration_share_at_refusal"],
                    "caller_ref": p["caller_ref"],
                    "call_id": p["call_id"],
                    "work_key": p["work_key"],
                    "attempts": 1,
                    "last_refused_at": p["refused_at"],
                }
            )
            return _FakeCursor(None)
        if sql == PRUNE_REFUSALS_SQL:
            assert self.in_tx is True
            if not self.refusal_rows:
                return _FakeCursor(rows=[])
            newest = max(self.refusal_rows, key=lambda r: (r["last_refused_at"], r["refusal_id"]))
            gone = [r for r in self.refusal_rows if r is not newest and r["last_refused_at"] <= p["cutoff"]]
            self.refusal_rows = [r for r in self.refusal_rows if r not in gone]
            return _FakeCursor(rows=[{"refusal_id": r["refusal_id"]} for r in gone])
        if sql == SELECT_EVENT_FOR_CLAIM_SQL:
            r = self.rows.get(p["call_id"])
            if r is None:
                return _FakeCursor(None)
            return _FakeCursor(
                {
                    "call_id": r["call_id"],
                    "status": r["status"],
                    "hourly_claimed_at": r["hourly_claimed_at"],
                    "use_kind": r["use_kind"],
                    "band": r["band"],
                    "band_group": r["band_group"],
                    "caller_ref": r["caller_ref"],
                    "refund_reason": r["refund_reason"],
                    "plan_batch_id": r["plan_batch_id"],
                    "dispatched_at": r["dispatched_at"],
                }
            )
        if sql == MARK_DISPATCHED_SQL:
            r = self.rows.get(p["call_id"])
            if r and r["status"] == "reserved" and r["hourly_claimed_at"] and not r["dispatched_at"]:
                r["dispatched_at"] = p["now"]
                return _FakeCursor({"call_id": r["call_id"]})
            return _FakeCursor(None)
        if sql == STAMP_HOURLY_CLAIM_SQL:
            r = self.rows.get(p["call_id"])
            if r and r["status"] == "reserved" and r["hourly_claimed_at"] is None:
                r["hourly_claimed_at"] = p["now"]
            return _FakeCursor(None)
        if sql == MARK_CONSUMED_SQL:
            r = self.rows.get(p["call_id"])
            if r and (
                r["status"] == "reserved"
                or (r["status"], r["refund_reason"]) in call_budget.SWEPT_STATES
            ):
                if r["refund_reason"] == REASON_SWEPT_SENT:
                    r["refund_reason"] = None
                r["status"] = "consumed"
                r["consumed_at"] = p["now"]
                if r["hourly_claimed_at"] is None:
                    r["hourly_claimed_at"] = p["now"]
                return _FakeCursor({"call_id": r["call_id"]})
            return _FakeCursor(None)
        if sql == REFUND_CALL_SQL:
            r = self.rows.get(p["call_id"])
            if r and (r["status"] == "reserved" or (r["status"], r["refund_reason"]) == ("consumed", REASON_SWEPT_SENT)) and (
                r.get("dispatched_at") is None or p["sent_but_no_model_ran"]
            ):
                r["status"], r["consumed_at"] = "refunded", None
                r["refunded_at"] = p["now"]
                r["refund_reason"] = p["reason"]
                return _FakeCursor({"call_id": r["call_id"]})
            return _FakeCursor(None)
        if sql == SELECT_RESERVED_FOR_SWEEP_SQL:
            reserved = sorted(
                (r for r in self.rows.values() if r["status"] == "reserved"),
                key=lambda r: (r["reserved_at"], r["call_id"]),
            )
            return _FakeCursor(
                rows=[
                    {
                        "call_id": r["call_id"],
                        "reserved_at": r["reserved_at"],
                        "hourly_claimed_at": r["hourly_claimed_at"],
                        "plan_batch_id": r["plan_batch_id"],
                        "dispatched_at": r.get("dispatched_at"),
                    }
                    for r in reserved
                ]
            )
        if sql == SWEEP_REFUND_CALLS_SQL:
            assert self.in_tx is True
            refunded: list[dict[str, Any]] = []
            for cid in p["call_ids"]:
                r = self.rows.get(cid)
                if r and r["status"] == "reserved" and r.get("dispatched_at") is None:
                    r["status"] = "refunded"
                    r["refunded_at"] = p["now"]
                    r["refund_reason"] = p["reason"]
                    refunded.append({"call_id": cid})
            return _FakeCursor(rows=refunded)
        if sql == SWEEP_COUNT_SENT_CALLS_SQL:
            assert self.in_tx is True
            sent = [r for r in map(self.rows.get, p["call_ids"])
                    if r and r["status"] == "reserved" and r.get("dispatched_at")]
            for r in sent:
                r["status"], r["consumed_at"], r["refund_reason"] = "consumed", p["now"], REASON_SWEPT_SENT
            return _FakeCursor(rows=[{"call_id": r["call_id"]} for r in sent])
        raise AssertionError(f"unexpected SQL: {sql}")


def _make_store(kind: str, config: CallBudgetConfig) -> tuple[Any, Optional[_FakePostgresConn]]:
    if kind == "memory":
        return InMemoryCallBudget(config), None
    conn = _FakePostgresConn()
    return PostgresCallBudget(conn, config), conn


def test_postgres_call_budget_takes_advisory_lock_and_enforces_reserve_claim_consume_refund() -> None:
    conn = _FakePostgresConn()
    store = PostgresCallBudget(conn, CallBudgetConfig(exploration_share=120))
    daytime = _denver(2026, 12, 20, 15, 0)

    # Reserve 10 calls under one GPU hold via reserve_planned_calls, claim 1, consume 1, refund 9.
    batch = store.reserve_planned_calls(
        "investigation",
        band=3,
        count=10,
        now=daytime,
        caller_ref="run:inv-pg-1",
        gpu_lease_id="lease-pg-1",
    )
    assert batch.allowed is True
    assert len(batch.call_ids) == 10
    assert CALL_BUDGET_LOCK_KEY in conn.locks_taken
    assert batch.snapshot.total_used_24h == 10
    assert batch.snapshot.hourly_used_1h == 0
    assert batch.snapshot.exploration_share_effective == 120
    assert conn.rows[batch.call_ids[0]]["exploration_share_at_reserve"] == 120

    claim = store.claim_hourly_slot(batch.call_ids[0], daytime + timedelta(seconds=10))
    assert claim.allowed is True
    assert claim.snapshot.hourly_used_1h == 1
    assert store.mark_consumed(batch.call_ids[0], daytime + timedelta(seconds=12)) is True
    assert store.refund_call(batch.call_ids[0], daytime + timedelta(seconds=15)) is False
    assert store.refund_calls(batch.call_ids[1:], daytime + timedelta(seconds=20), reason="stopped") == 9

    after = store.snapshot(daytime + timedelta(seconds=25))
    assert after.total_used_24h == 1
    assert after.investigation_used_24h == 1
    assert after.hourly_used_1h == 1

    # Missing & non-reserved hourly claims return clear reasons and record refusals.
    missing = store.claim_hourly_slot("does-not-exist", daytime + timedelta(seconds=30))
    assert missing.allowed is False and missing.reason == REASON_CALL_NOT_FOUND
    consumed_claim = store.claim_hourly_slot(batch.call_ids[0], daytime + timedelta(seconds=30))
    assert consumed_claim.allowed is False and consumed_claim.reason == REASON_CALL_NOT_RESERVED
    assert consumed_claim.snapshot.refused_24h == 0  # caller mistakes, not the budget saying no
    assert consumed_claim.snapshot.refused_by_reason_24h == {
        REASON_CALL_NOT_FOUND: 1,
        REASON_CALL_NOT_RESERVED: 1,
    }

    # Immediate reserve_call records gpu_lease_id, exploration_share_at_reserve, and takes advisory lock.
    single = store.reserve_call("replicant", band=2, now=daytime + timedelta(seconds=35), gpu_lease_id="lease-pg-2", caller_ref=new_work())
    assert single.allowed is True and single.call_id is not None
    assert conn.rows[single.call_id]["gpu_lease_id"] == "lease-pg-2"
    assert conn.rows[single.call_id]["exploration_share_at_reserve"] == 120


# --- Step 7b (issue #5570): Caller try/finally guard & stale-reservation sweeper -------------------------------------


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_reserved_model_call_guard_consumes_on_model_outcome_and_refunds_on_pre_model_or_exception(
    backend: str,
) -> None:
    store, conn = _make_store(backend, CallBudgetConfig(exploration_share=60))
    t0 = _denver(2026, 12, 20, 14, 0)

    # 1. Normal completion -> consumed on exit.
    with reserved_model_call(store, "explorer", band=2, now=t0, caller_ref="run:exp-ok") as guard:
        assert guard.allowed is True and guard.call_id is not None
        assert guard.record_gateway_outcome({"choices": [{"text": "ok"}]}, served_by="circe:agent") is True
    assert guard.settled is True and guard.outcome == "consumed"
    assert store.snapshot(t0 + timedelta(seconds=1)).total_used_24h == 1

    # 2. Pre-model gateway error -> refunded with clear reason, quota released.
    with reserved_model_call(store, "explorer", band=2, now=t0 + timedelta(seconds=2), caller_ref="run:exp-pre") as guard2:
        assert guard2.allowed is True and guard2.call_id is not None
        reached = guard2.record_gateway_outcome(
            {"error": "gpu_pool_unavailable", "details": {"reason": "deadline"}},
            served_by=None,
        )
        assert reached is False
    assert guard2.settled is True and guard2.outcome == "refunded"
    assert guard2.refund_reason == "pre_model:gpu_pool_unavailable"
    assert store.snapshot(t0 + timedelta(seconds=3)).total_used_24h == 1

    # 3. Caller exception BEFORE reaching a model -> refunded, exception propagates, no leaked reserved row.
    with pytest.raises(RuntimeError, match="dispatch boom"):
        with reserved_model_call(
            store, "explorer", band=2, now=t0 + timedelta(seconds=4), caller_ref="run:exp-crash"
        ) as guard3:
            assert guard3.allowed is True and guard3.call_id is not None
            raise RuntimeError("dispatch boom")
    assert guard3.settled is True and guard3.outcome == "refunded"
    assert guard3.refund_reason == "caller_exception:RuntimeError"
    if backend == "memory":
        ev3 = store.get_event(guard3.call_id)
        assert ev3 is not None and ev3.status == "refunded" and ev3.refund_reason == "caller_exception:RuntimeError"
    else:
        assert conn is not None
        assert conn.rows[guard3.call_id]["status"] == "refunded"
        assert conn.rows[guard3.call_id]["refund_reason"] == "caller_exception:RuntimeError"
    assert store.snapshot(t0 + timedelta(seconds=5)).total_used_24h == 1

    # 4. Caller exception AFTER reaching a model -> still consumed (stays counted), exception propagates.
    with pytest.raises(ValueError, match="bad json"):
        with reserved_model_call(
            store, "explorer", band=2, now=t0 + timedelta(seconds=6), caller_ref="run:exp-post-crash"
        ) as guard4:
            assert guard4.allowed is True and guard4.call_id is not None
            guard4.confirm_reached_model()
            raise ValueError("bad json")
    assert guard4.settled is True and guard4.outcome == "consumed"
    assert store.snapshot(t0 + timedelta(seconds=7)).total_used_24h == 2

    # 5. Early exit without calling a model -> refunded with not_reached_model.
    with reserved_model_call(store, "explorer", band=2, now=t0 + timedelta(seconds=8), caller_ref=new_work()) as guard5:
        assert guard5.allowed is True
    assert guard5.settled is True and guard5.outcome == "refunded"
    assert guard5.refund_reason == "not_reached_model"
    assert store.snapshot(t0 + timedelta(seconds=9)).total_used_24h == 2


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_reserved_model_call_guard_handles_refused_reservation_and_planned_guard(backend: str) -> None:
    store, _ = _make_store(backend, CallBudgetConfig(exploration_share=0))
    t0 = _denver(2026, 12, 20, 14, 0)

    # Refused reservation: guard.allowed is False, __exit__ is a clean no-op.
    with reserved_model_call(store, "explorer", band=2, now=t0, caller_ref=new_work()) as guard:
        assert guard.allowed is False
        assert guard.call_id is None
        assert guard.reservation is not None
        assert guard.reservation.reason == REASON_EXPLORATION_SHARE_ZERO
    assert guard.settled is False and guard.outcome is None

    # Planned call wrapped via guard_reserved_call settles cleanly on post-grant timeout.
    plan = store.reserve_planned_calls("replicant", band=2, count=1, now=t0, caller_ref="run:rep-plan")
    assert plan.allowed is True
    cid = plan.call_ids[0]
    assert store.claim_hourly_slot(cid, t0 + timedelta(seconds=1)).allowed is True
    clock_times = [t0 + timedelta(seconds=5)]
    with guard_reserved_call(store, cid, clock=lambda: clock_times[0]) as planned_guard:
        assert planned_guard.allowed is True and planned_guard.call_id == cid
        assert (
            planned_guard.record_gateway_outcome(
                {"error": "timeout", "details": {"reason": "caller_budget_exhausted"}},
                served_by="circe:agent",
            )
            is True
        )
    assert planned_guard.settled is True and planned_guard.outcome == "consumed"
    assert store.snapshot(t0 + timedelta(seconds=10)).total_used_24h == 1


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_swept_call_that_later_reaches_a_model_is_counted_again(backend: str) -> None:
    """Orion's PR #5581 question 8: a swept slot must not let one share be spent twice unseen."""
    store, conn = _make_store(backend, CallBudgetConfig(exploration_share=1))
    t0 = _denver(2026, 12, 20, 14, 0)
    swept_at = t0 + timedelta(seconds=DEFAULT_HOURLY_STALE_AFTER_SEC)
    with reserved_model_call(store, "explorer", band=2, now=t0, caller_ref=new_work()) as guard:
        assert guard.call_id is not None
        assert store.sweep_orphaned_reservations(swept_at).refunded_call_ids == (guard.call_id,)
        # The freed slot is taken by a second call while the first caller is still waiting.
        second = store.reserve_call("explorer", band=2, now=swept_at, caller_ref=new_work())
        assert second.allowed is True and second.call_id is not None
        guard.confirm_reached_model()
    assert guard.outcome == "consumed"
    # The row still says it was swept, and when.
    row = conn.rows[guard.call_id] if conn is not None else vars(store.get_event(guard.call_id))
    assert (row["status"], row["refund_reason"], row["refunded_at"]) == ("consumed", REASON_ORPHANED, swept_at)
    snap = store.snapshot(swept_at + timedelta(seconds=1))
    assert snap.exploration_used_24h == 2 and snap.exploration_remaining_24h == 0
    assert store.reserve_call("explorer", band=2, now=swept_at + timedelta(seconds=2), caller_ref=new_work()).reason == (
        REASON_EXPLORATION_SHARE_EXHAUSTED
    )
    # Only the sweeper's guess is reversible: a caller's own refund stays final.
    assert store.refund_call(second.call_id, swept_at + timedelta(seconds=3), reason="pre_model") is True
    assert store.mark_consumed(second.call_id, swept_at + timedelta(seconds=4)) is False


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_model_call_that_skipped_its_hourly_claim_is_still_counted(backend: str) -> None:
    """A swept, never-claimed planned call cannot claim a slot; if its caller calls a model anyway, it counts."""
    store, _ = _make_store(backend, CallBudgetConfig())
    t0 = _denver(2026, 12, 20, 10, 0)
    plan = store.reserve_planned_calls("replicant", band=2, count=1, now=t0, plan_batch_id="dead")
    cid = plan.call_ids[0]
    for i in range(15):
        assert store.reserve_call("replicant", band=3, now=t0 + timedelta(seconds=i), caller_ref=new_work()).allowed is True
    at = t0 + timedelta(minutes=5)
    assert store.sweep_orphaned_reservations(at, live_plan_ids=[]).refunded_call_ids == (cid,)
    claim = store.claim_hourly_slot(cid, at)
    # The sweeper took the slot, so this is the budget saying no and it counts in the headline.
    assert claim.allowed is False and claim.reason == REASON_CALL_SWEPT
    assert claim.snapshot.refused_24h == 1

    assert store.mark_consumed(cid, at) is True
    snap = store.snapshot(at)
    assert snap.hourly_used_1h == 16 and snap.hourly_remaining_1h == 0
    denied = store.reserve_call("replicant", band=3, now=at, caller_ref=new_work())
    assert denied.reason == REASON_DAYTIME_HOURLY_EXHAUSTED
    assert denied.snapshot.refused_24h == 2

    # Now the call is settled. Claiming it again is a caller mistake: listed by reason, not in the headline.
    again = store.claim_hourly_slot(cid, at)
    assert again.reason == REASON_CALL_NOT_RESERVED
    assert again.snapshot.refused_24h == 2
    assert dict(again.snapshot.refused_by_reason_24h) == {
        REASON_CALL_SWEPT: 1,
        REASON_DAYTIME_HOURLY_EXHAUSTED: 1,
        REASON_CALL_NOT_RESERVED: 1,
    }


def test_guard_reports_already_settled_and_warns_if_sweeper_refunded_while_caller_hung(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = InMemoryCallBudget(CallBudgetConfig(exploration_share=60))
    t0 = _denver(2026, 12, 20, 14, 0)
    with caplog.at_level("WARNING", logger="orion.exploration.call_budget"):
        with reserved_model_call(store, "explorer", band=2, now=t0, caller_ref=new_work()) as guard:
            assert guard.allowed is True and guard.call_id is not None
            # Sweeper runs after 31 minutes while the caller is hung.
            swept = store.sweep_orphaned_reservations(t0 + timedelta(seconds=DEFAULT_HOURLY_STALE_AFTER_SEC))
            assert swept.refunded_call_ids == (guard.call_id,)
            # Caller wakes up without reaching a model: its own refund finds the row already refunded.
            guard.mark_refund("pre_model:gpu_pool_unavailable")
    assert guard.settled is True
    assert guard.outcome == "already_settled"
    assert any("model_call_budget_guard_already_settled" in rec.message for rec in caplog.records)


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_orphan_sweeper_full_lifecycle_crash_restores_all_quotas(
    backend: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Lifecycle test (issue #5570): reserve -> crash -> quota held -> sweep after 31m -> all 4 quotas restored."""
    cfg = CallBudgetConfig(
        daily_total_limit=15,
        exploration_share=1,
        band_limits={"bands_0_1": 100, "band_2": 15, "band_3": 150, "bands_4_5": 100},
        daytime_hourly_limit=15,
    )
    store, conn = _make_store(backend, cfg)
    t0 = _denver(2026, 12, 20, 10, 0)

    # Fill 14 replicant slots (consumed) + 1 explorer slot that simulates a caller crash (stays reserved).
    for idx in range(14):
        r = store.reserve_call("replicant", band=2, now=t0 + timedelta(seconds=idx), caller_ref=new_work())
        assert r.allowed is True and r.call_id is not None
        assert store.mark_consumed(r.call_id, t0 + timedelta(seconds=idx + 1)) is True

    crashed = store.reserve_call("explorer", band=2, now=t0 + timedelta(seconds=20), caller_ref="explorer:crashed")
    assert crashed.allowed is True and crashed.call_id is not None
    crashed_id = crashed.call_id

    # Verify all four quotas (24h total, exploration share, band 2, daytime 15/h) are held by the crashed row.
    held = store.snapshot(t0 + timedelta(minutes=1))
    assert held.total_used_24h == 15 and held.total_remaining_24h == 0
    assert held.exploration_used_24h == 1 and held.exploration_remaining_24h == 0
    assert held.band_used_24h["band_2"] == 15 and held.band_remaining_24h["band_2"] == 0
    assert held.hourly_used_1h == 15 and held.hourly_remaining_1h == 0

    # Sweep 1 second BEFORE the 31-minute (1860s) stale window -> must NOT sweep prematurely.
    just_before = t0 + timedelta(seconds=20 + DEFAULT_HOURLY_STALE_AFTER_SEC - 1)
    early = store.sweep_orphaned_reservations(just_before)
    assert early.total_refunded == 0
    assert early.refunded_call_ids == ()
    assert early.hourly_refunded == 0 and early.unclaimed_refunded == 0
    assert store.snapshot(just_before).total_used_24h == 15

    # Sweep AT the 31-minute stale window -> refunds crashed row with reason='orphaned', restores all 4 quotas.
    at_stale = t0 + timedelta(seconds=20 + DEFAULT_HOURLY_STALE_AFTER_SEC)
    with caplog.at_level("INFO", logger="orion.exploration.call_budget"):
        swept = store.sweep_orphaned_reservations(at_stale)

    assert swept.refunded_call_ids == (crashed_id,)
    assert swept.hourly_refunded == 1
    assert swept.unclaimed_refunded == 0
    assert swept.checked_at == at_stale
    assert any(
        "model_call_budget_swept_orphans" in rec.message
        and "total_refunded=1" in rec.message
        and "hourly_refunded=1" in rec.message
        and "held_too_long_refunded=0" in rec.message
        and crashed_id in rec.message
        for rec in caplog.records
    )

    if backend == "memory":
        ev = store.get_event(crashed_id)
        assert ev is not None and ev.status == "refunded" and ev.refund_reason == REASON_ORPHANED
    else:
        assert conn is not None
        assert conn.rows[crashed_id]["status"] == "refunded"
        assert conn.rows[crashed_id]["refund_reason"] == REASON_ORPHANED

    restored = store.snapshot(at_stale + timedelta(seconds=1))
    assert restored.total_used_24h == 14 and restored.total_remaining_24h == 1
    assert restored.exploration_used_24h == 0 and restored.exploration_remaining_24h == 1
    assert restored.band_used_24h["band_2"] == 14 and restored.band_remaining_24h["band_2"] == 1
    assert restored.hourly_used_1h == 14 and restored.hourly_remaining_1h == 1

    # A fresh explorer call immediately succeeds in the restored slot.
    fresh = store.reserve_call("explorer", band=2, now=at_stale + timedelta(seconds=2), caller_ref=new_work())
    assert fresh.allowed is True


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_orphan_sweeper_handles_planned_unclaimed_liveness_and_fallback_ceiling(backend: str) -> None:
    store, _ = _make_store(backend, CallBudgetConfig(exploration_share=120))
    t0 = _denver(2026, 12, 20, 10, 0)

    active_batch = store.reserve_planned_calls(
        "investigation", band=3, count=3, now=t0, plan_batch_id="batch-live"
    )
    dead_batch = store.reserve_planned_calls(
        "investigation", band=3, count=2, now=t0, plan_batch_id="batch-dead"
    )
    assert active_batch.allowed is True and dead_batch.allowed is True

    # 1. With no liveness signal at t0 + 10 min, neither planned batch is swept prematurely.
    t_10m = t0 + timedelta(minutes=10)
    none_swept = store.sweep_orphaned_reservations(t_10m)
    assert none_swept.total_refunded == 0
    assert store.snapshot(t_10m).exploration_used_24h == 5

    # 2. With live_plan_ids={"batch-live"}, only dead_batch's 2 unclaimed rows are swept immediately.
    by_ids = store.sweep_orphaned_reservations(t_10m, live_plan_ids={"batch-live"})
    assert by_ids.unclaimed_refunded == 2
    assert by_ids.hourly_refunded == 0
    assert set(by_ids.refunded_call_ids) == set(dead_batch.call_ids)
    assert store.snapshot(t_10m).exploration_used_24h == 3

    # 3. With is_batch_live predicate saying batch-live is still alive, active_batch stays intact
    #    even PAST the 4h fallback ceiling (long daytime investigation waiting for 15/h slots),
    #    and the predicate is evaluated only once per plan_batch_id (not once per call row).
    predicate_calls: list[str] = []

    def _check_live(bid: str) -> bool:
        predicate_calls.append(bid)
        return bid == "batch-live"

    still_live = store.sweep_orphaned_reservations(
        t0 + timedelta(hours=6),
        is_batch_live=_check_live,
    )
    assert still_live.total_refunded == 0
    assert predicate_calls == ["batch-live"]
    assert store.snapshot(t0 + timedelta(hours=6)).exploration_used_24h == 3

    still_live_ids = store.sweep_orphaned_reservations(
        t0 + timedelta(hours=6, minutes=5),
        live_plan_ids={"batch-live"},
    )
    assert still_live_ids.total_refunded == 0
    assert store.snapshot(t0 + timedelta(hours=6, minutes=5)).exploration_used_24h == 3

    # 4. Once unclaimed_stale_after_sec fallback ceiling expires, a sweep WITHOUT a liveness signal sweeps it.
    at_ceiling = t0 + timedelta(seconds=DEFAULT_UNCLAIMED_STALE_AFTER_SEC)
    by_ceiling = store.sweep_orphaned_reservations(at_ceiling)
    assert by_ceiling.unclaimed_refunded == 3
    assert set(by_ceiling.refunded_call_ids) == set(active_batch.call_ids)
    assert store.snapshot(at_ceiling).exploration_used_24h == 0


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_orphan_sweeper_liveness_does_not_sweep_inflight_oneshot_or_null_plan_rows(backend: str) -> None:
    """Orion PR #5581 round 3 Q1: passing live_plan_ids/is_batch_live never kills one-shot or NULL-plan rows early."""
    store, conn = _make_store(backend, CallBudgetConfig(exploration_share=120))
    t0 = _denver(2026, 12, 20, 10, 0)

    # One-shot reserved_model_call stamps hourly_claimed_at=t0 and plan_batch_id=None.
    with reserved_model_call(store, "explorer", band=2, now=t0, caller_ref="run:exp-oneshot") as guard:
        assert guard.allowed is True and guard.call_id is not None
        # Even with empty live_plan_ids and an always-False predicate at t0 + 5 min, the one-shot call survives.
        tick = store.sweep_orphaned_reservations(
            t0 + timedelta(minutes=5),
            live_plan_ids=set(),
            is_batch_live=lambda _bid: False,
        )
        assert tick.total_refunded == 0
        assert store.snapshot(t0 + timedelta(minutes=5)).exploration_used_24h == 1
        guard.confirm_reached_model()
    assert guard.outcome == "consumed"

    # A hypothetical unclaimed row with plan_batch_id=None is also governed only by the 4h fallback ceiling,
    # never immediately swept by batch liveness.
    orphan_no_plan = "mc-null-plan-unclaimed"
    if backend == "memory":
        store._events[orphan_no_plan] = CallBudgetEvent(
            call_id=orphan_no_plan,
            use_kind="explorer",
            band=2,
            band_group="band_2",
            status="reserved",
            reserved_at=t0,
            hourly_claimed_at=None,
            plan_batch_id=None,
            exploration_share_at_reserve=120,
        )
    else:
        assert conn is not None
        conn.rows[orphan_no_plan] = {
            "call_id": orphan_no_plan,
            "use_kind": "explorer",
            "band": 2,
            "band_group": "band_2",
            "status": "reserved",
            "reserved_at": t0,
            "hourly_claimed_at": None,
            "consumed_at": None,
            "refunded_at": None,
            "refund_reason": None,
            "caller_ref": "null-plan",
            "gpu_lease_id": None,
            "plan_batch_id": None,
            "exploration_share_at_reserve": 120,
        }
    early = store.sweep_orphaned_reservations(
        t0 + timedelta(minutes=5),
        live_plan_ids=set(),
        is_batch_live=lambda _bid: False,
    )
    assert early.total_refunded == 0
    late = store.sweep_orphaned_reservations(
        t0 + timedelta(seconds=DEFAULT_UNCLAIMED_STALE_AFTER_SEC),
        live_plan_ids=set(),
        is_batch_live=lambda _bid: False,
    )
    assert late.refunded_call_ids == (orphan_no_plan,)
    assert late.unclaimed_refunded == 1


@pytest.mark.parametrize("bad_sec", [0, -1, -0.5, True, False, float("nan"), float("inf")])
def test_orphan_sweeper_rejects_invalid_stale_windows(bad_sec: Any) -> None:
    budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=120))
    now = _denver(2026, 12, 20, 12, 0)
    with pytest.raises(ValueError, match="hourly_stale_after_sec"):
        budget.sweep_orphaned_reservations(now, hourly_stale_after_sec=bad_sec)
    with pytest.raises(ValueError, match="unclaimed_stale_after_sec"):
        budget.sweep_orphaned_reservations(now, unclaimed_stale_after_sec=bad_sec)


@pytest.mark.parametrize("bad_ids", ["batch-1", b"batch-1"])
def test_orphan_sweeper_rejects_bare_string_live_plan_ids(bad_ids: Any) -> None:
    budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=120))
    now = _denver(2026, 12, 20, 12, 0)
    with pytest.raises(TypeError, match="live_plan_ids"):
        budget.sweep_orphaned_reservations(now, live_plan_ids=bad_ids)


def test_snapshot_from_counts_row_parses_tuple_meta_row() -> None:
    now = _denver(2026, 12, 20, 12, 0)
    snap = snapshot_from_counts_row(
        (4, 1, 2, 1, 0, 2, 2, 0, 3),
        now,
        config=CallBudgetConfig(exploration_share=30),
        meta_row=(30, 13, '{"exploration_share_zero": 13}', 2, 0, 30),
    )
    assert snap.exploration_share_effective == 30
    assert snap.refused_24h == 13
    assert snap.refused_events_24h == 2
    assert dict(snap.refused_by_reason_24h) == {REASON_EXPLORATION_SHARE_ZERO: 13}
    assert snap.exploration_share_min_24h == 0
    assert snap.exploration_share_max_24h == 30


# --- Step 7b (issue #5571): Effective exploration share & counted-not-carded refusals --------------------------------


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_effective_share_and_counted_not_carded_refusals_across_backends(backend: str) -> None:
    t0 = _denver(2026, 12, 20, 10, 0)
    store, conn = _make_store(backend, CallBudgetConfig(exploration_share=0))

    # Before any caller runs: exploration_share_effective is None and refusal counts are 0.
    empty = store.snapshot(t0)
    assert empty.exploration_share_effective is None
    assert empty.exploration_share_min_24h is None
    assert empty.exploration_share_max_24h is None
    assert empty.refused_24h == 0
    assert empty.refused_events_24h == 0
    assert dict(empty.refused_by_reason_24h) == {}

    # Explorer refused under share=0 -> stamps exploration_share_effective=0, records counted-not-carded refusal,
    # and does NOT consume any active quota.
    r1 = store.reserve_call("explorer", band=2, now=t0 + timedelta(seconds=1), caller_ref="run:exp-1")
    assert r1.allowed is False and r1.reason == REASON_EXPLORATION_SHARE_ZERO
    assert r1.snapshot.exploration_share_effective == 0
    assert r1.snapshot.exploration_share_min_24h == 0
    assert r1.snapshot.exploration_share_max_24h == 0
    assert r1.snapshot.refused_24h == 1
    assert r1.snapshot.refused_events_24h == 1
    assert dict(r1.snapshot.refused_by_reason_24h) == {REASON_EXPLORATION_SHARE_ZERO: 1}
    assert r1.snapshot.total_used_24h == 0

    # Planned investigation of 5 calls refused under share=0 -> adds 5 refused calls (+1 refusal event) without
    # consuming active quota.
    r2 = store.reserve_planned_calls("investigation", band=3, count=5, now=t0 + timedelta(seconds=2), caller_ref="run:inv-1")
    assert r2.allowed is False and r2.reason == REASON_EXPLORATION_SHARE_ZERO
    assert r2.snapshot.refused_24h == 6
    assert r2.snapshot.refused_events_24h == 2
    assert dict(r2.snapshot.refused_by_reason_24h) == {REASON_EXPLORATION_SHARE_ZERO: 6}
    assert r2.snapshot.total_used_24h == 0

    # Flip config to exploration_share=1: subsequent reservation stamps 1, 24h spread shows 0..1 disagreement/change,
    # and 2nd explorer hits share exhausted.
    store.config = CallBudgetConfig(exploration_share=1)
    ok = store.reserve_call("explorer", band=2, now=t0 + timedelta(seconds=10), caller_ref="run:exp-2")
    assert ok.allowed is True
    assert ok.snapshot.exploration_share_effective == 1
    assert ok.snapshot.exploration_share_min_24h == 0
    assert ok.snapshot.exploration_share_max_24h == 1
    assert ok.snapshot.total_used_24h == 1
    assert ok.snapshot.refused_24h == 6
    assert ok.snapshot.refused_events_24h == 2

    r3 = store.reserve_call("explorer", band=2, now=t0 + timedelta(seconds=11), caller_ref="run:exp-3")
    assert r3.allowed is False and r3.reason == REASON_EXPLORATION_SHARE_EXHAUSTED
    assert r3.snapshot.exploration_share_effective == 1
    assert r3.snapshot.exploration_share_min_24h == 0
    assert r3.snapshot.exploration_share_max_24h == 1
    assert r3.snapshot.refused_24h == 7
    assert r3.snapshot.refused_events_24h == 3
    assert dict(r3.snapshot.refused_by_reason_24h) == {
        REASON_EXPLORATION_SHARE_ZERO: 6,
        REASON_EXPLORATION_SHARE_EXHAUSTED: 1,
    }
    assert r3.snapshot.total_used_24h == 1

    # Rolling 24h expiry drops old refusals and 24h share spread cleanly while keeping effective share visible.
    after_24h = store.snapshot(t0 + timedelta(hours=24, minutes=1))
    assert after_24h.refused_24h == 0
    assert after_24h.refused_events_24h == 0
    assert dict(after_24h.refused_by_reason_24h) == {}
    assert after_24h.exploration_share_effective == 1
    assert after_24h.exploration_share_min_24h is None
    assert after_24h.exploration_share_max_24h is None

    if backend == "postgres":
        assert conn is not None and len(conn.refusal_rows) == 3
        assert conn.refusal_rows[1]["op"] == "reserve_planned_calls"
        assert conn.refusal_rows[1]["requested_count"] == 5
        assert conn.refusal_rows[1]["exploration_share_at_refusal"] == 0


# --- SQL migration, orion_scope view, and grant contract checks -------------------------------------------------------


def test_sql_migration_v1_and_v2_are_additive_idempotent_and_pass_drift_gate() -> None:
    mig_v1_path = REPO / "services/orion-sql-db/manual_migration_model_call_budget_v1.sql"
    sql_v1 = mig_v1_path.read_text(encoding="utf-8")
    assert drift.auto_apply_refusals(sql_v1, set()) == []
    rb1 = drift.parse_required_by(sql_v1)
    assert rb1 is not None and rb1.errors == [] and rb1.services == ("orion-durable-runs",)
    assert "CREATE TABLE IF NOT EXISTS model_call_budget_event" in sql_v1
    for col in (
        "call_id",
        "use_kind",
        "band",
        "band_group",
        "status",
        "reserved_at",
        "hourly_claimed_at",
        "consumed_at",
        "refunded_at",
        "refund_reason",
        "caller_ref",
        "gpu_lease_id",
        "plan_batch_id",
    ):
        assert col in sql_v1
    assert "GRANT " not in sql_v1
    assert "CREATE OR REPLACE VIEW" not in sql_v1

    mig_v2_path = REPO / "services/orion-sql-db/manual_migration_model_call_budget_v2.sql"
    sql_v2 = mig_v2_path.read_text(encoding="utf-8")
    # Passes auto-apply additive-only check both on an empty catalog and when v1's table already exists.
    assert drift.auto_apply_refusals(sql_v2, set()) == []
    assert drift.auto_apply_refusals(sql_v2, {"model_call_budget_event"}) == []
    rb2 = drift.parse_required_by(sql_v2)
    assert rb2 is not None and rb2.errors == [] and rb2.services == ("orion-durable-runs",)
    assert "ADD COLUMN IF NOT EXISTS exploration_share_at_reserve" in sql_v2
    assert "CREATE TABLE IF NOT EXISTS model_call_budget_refusal" in sql_v2
    for col in (
        "refusal_id",
        "refused_at",
        "op",
        "use_kind",
        "band",
        "band_group",
        "requested_count",
        "reason",
        "exploration_share_at_refusal",
        "caller_ref",
        "call_id",
    ):
        assert col in sql_v2
    # The CHECK and the code hold the same closed list of refusal reasons.
    check = re.search(r"reason text NOT NULL CHECK \(reason IN \((.*?)\)\)", sql_v2, re.S)
    assert check is not None
    assert set(re.findall(r"'(\w+)'", check.group(1))) == REFUSAL_REASONS
    in_code = {v for k, v in vars(call_budget).items() if k.startswith("REASON_")}
    assert in_code - {REASON_ORPHANED, REASON_HELD_TOO_LONG, REASON_SWEPT_SENT} == REFUSAL_REASONS
    assert "GRANT " not in sql_v2
    assert "CREATE OR REPLACE VIEW" not in sql_v2


def test_sql_migration_v3_adds_the_work_columns_and_is_safe_to_auto_apply() -> None:
    sql_v3 = (REPO / "services/orion-sql-db/manual_migration_model_call_budget_v3.sql").read_text(encoding="utf-8")
    assert drift.auto_apply_refusals(sql_v3, {"model_call_budget_event", "model_call_budget_refusal"}) == []
    rb3 = drift.parse_required_by(sql_v3)
    assert rb3 is not None and rb3.errors == [] and rb3.services == ("orion-durable-runs",)
    for col in ("work_key text", "attempts integer NOT NULL DEFAULT 1", "last_refused_at timestamptz"):
        assert f"ADD COLUMN IF NOT EXISTS {col};" in sql_v3
    assert "GRANT " not in sql_v3


def test_sql_migration_v4_indexes_consumed_at_and_is_safe_to_auto_apply() -> None:
    sql_v4 = (REPO / "services/orion-sql-db/manual_migration_model_call_budget_v4.sql").read_text(encoding="utf-8")
    assert drift.auto_apply_refusals(sql_v4, {"model_call_budget_event", "model_call_budget_refusal"}) == []
    rb4 = drift.parse_required_by(sql_v4)
    assert rb4 is not None and rb4.errors == [] and rb4.services == ("orion-durable-runs",)


# --- Issue #5676: a call held longer than 24 hours ----------------------------------------------------------------------


def _check_a_call_held_past_24_hours(store: Any, now: datetime) -> None:
    """Planned 25 h ago: counts while held, counts for 24 h from the send, and goes back at the maximum hold."""
    before = store.snapshot(now)
    sent, waiting, late = store.reserve_planned_calls(
        "investigation", band=3, count=3, now=now - timedelta(hours=25), plan_batch_id="held-run"
    ).call_ids

    def used(at: datetime) -> tuple[int, int, int]:
        s = store.snapshot(at)
        return (
            s.total_used_24h - before.total_used_24h,
            s.exploration_used_24h - before.exploration_used_24h,
            s.band_used_24h["band_3"] - before.band_used_24h["band_3"],
        )

    assert used(now) == (3, 3, 3)
    assert store.claim_hourly_slot(sent, now).allowed and store.mark_dispatched(sent, now)
    assert store.mark_consumed(sent, now) is True
    assert used(now) == (3, 3, 3)

    # The run is live, so under 24 h of hold nothing goes back; past it only the unsent calls do.
    fresh = store.reserve_planned_calls(
        "investigation", band=3, count=1, now=now - timedelta(hours=23, minutes=59), plan_batch_id="held-run"
    ).call_ids
    swept = store.sweep_orphaned_reservations(now, live_plan_ids={"held-run"})
    assert sorted(swept.refunded_call_ids) == sorted((waiting, late))
    assert (swept.held_too_long_refunded, swept.unclaimed_refunded, swept.hourly_refunded) == (2, 0, 0)
    assert used(now) == (2, 2, 2)
    assert store.claim_hourly_slot(waiting, now).reason == REASON_CALL_SWEPT
    # A caller that skipped the claim and did reach a model is still counted.
    assert store.mark_consumed(late, now) is True
    assert used(now) == (3, 3, 3)

    assert store.refund_calls(fresh, now) == 1
    assert used(now + timedelta(hours=23, minutes=59)) == (2, 2, 2)
    assert used(now + timedelta(hours=24)) == (0, 0, 0)


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_a_call_held_past_24_hours_still_counts_and_goes_back_at_the_maximum_hold(backend: str) -> None:
    store, conn = _make_store(backend, CallBudgetConfig(exploration_share=120))
    _check_a_call_held_past_24_hours(store, _denver(2026, 12, 20, 22, 0))
    reasons = [r["refund_reason"] for r in conn.rows.values()] if conn else [e.refund_reason for e in store.events]
    assert sorted(str(r) for r in reasons) == ["None", "held_too_long", "held_too_long", "not_reached_model"]


def test_a_call_settled_after_the_asked_moment_was_still_held_at_that_moment() -> None:
    # Two services' clocks can differ: a call consumed a second "from now" is not a free call.
    store = InMemoryCallBudget(CallBudgetConfig())
    now = _denver(2026, 12, 20, 22, 0)
    cid = store.reserve_planned_calls("replicant", band=3, count=1, now=now - timedelta(hours=30), caller_ref=new_work()).call_ids[0]
    assert store.mark_consumed(cid, now + timedelta(seconds=1)) is True
    assert store.snapshot(now).total_used_24h == 1


# --- Step 7b (issue #5620): refused work, not retries; retention -------------------------------------------------------


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_one_call_refused_twenty_times_reads_as_one_piece_of_work_and_twenty_attempts(backend: str) -> None:
    store, conn = _make_store(backend, CallBudgetConfig(exploration_share=120))
    t0 = _denver(2026, 12, 20, 10, 0)
    for _ in range(15):
        assert store.reserve_call("replicant", band=2, now=t0, caller_ref=new_work()).allowed is True
    plan = store.reserve_planned_calls("investigation", band=3, count=2, now=t0, caller_ref="run:run-1")
    for i in range(20):
        last = store.claim_hourly_slot(plan.call_ids[0], t0 + timedelta(seconds=30 * i))
        assert last.reason == REASON_DAYTIME_HOURLY_EXHAUSTED
    snap = last.snapshot
    assert (snap.refused_work_24h, snap.refused_24h, snap.refused_events_24h) == (1, 1, 20)
    assert dict(snap.refused_by_reason_24h) == {REASON_DAYTIME_HOURLY_EXHAUSTED: 1}
    rows = conn.refusal_rows if conn is not None else [vars(r) for r in store.refusals]
    assert len(rows) == 1
    assert (rows[0]["work_key"], rows[0]["attempts"], rows[0]["refused_at"], rows[0]["last_refused_at"]) == (
        "run:run-1", 20, t0, t0 + timedelta(seconds=570),
    )

    # The next clock hour is a new row but the same piece of work. Another job is another piece of work.
    later = t0 + timedelta(minutes=60)
    for i in range(15):
        assert store.reserve_call("replicant", band=2, now=later, caller_ref=new_work()).allowed is True
    again = store.claim_hourly_slot(plan.call_ids[1], later).snapshot
    assert (again.refused_work_24h, again.refused_24h, again.refused_events_24h) == (1, 1, 21)
    other = store.reserve_call("replicant", band=2, now=later, caller_ref="run:run-2").snapshot
    assert (other.refused_work_24h, other.refused_24h, other.refused_events_24h) == (2, 2, 22)
    # Two asks for new work are two more pieces of work.
    for _ in range(2):
        nameless = store.reserve_call("replicant", band=2, now=later, caller_ref=new_work()).snapshot
    assert (nameless.refused_work_24h, nameless.refused_events_24h) == (4, 24)


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_a_call_names_its_piece_of_work_or_is_not_reserved(backend: str) -> None:
    store, _ = _make_store(backend, CallBudgetConfig(exploration_share=0))
    t0 = _denver(2026, 12, 20, 10, 0)
    for bad in (None, "", "explorer", "explorer:", "explorer:  ", ":7f3a", 7):
        with pytest.raises(ValueError, match="caller_ref"):
            store.reserve_call("explorer", band=2, now=t0, caller_ref=bad)
        with pytest.raises(ValueError, match="caller_ref"):
            store.reserve_planned_calls("explorer", band=2, count=2, now=t0, caller_ref=bad)
        with pytest.raises(ValueError, match="caller_ref"):
            with reserved_model_call(store, "explorer", band=2, now=t0, caller_ref=bad):
                pytest.fail("a call without a piece of work was reserved")
    # A run id does not excuse a bare service name.
    with pytest.raises(ValueError, match="caller_ref"):
        store.reserve_planned_calls("explorer", band=2, count=2, now=t0, caller_ref="explorer", plan_batch_id="run-1")
    # Two picks refused in one hour are two pieces of work; asking again for the first is not a third.
    for pick in ("a", "b", "a"):
        snap = store.reserve_call("explorer", band=2, now=t0, caller_ref=f"explorer:{pick}").snapshot
    assert (snap.refused_work_24h, snap.refused_events_24h) == (2, 3)


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_a_share_change_within_the_hour_keeps_both_stamps(backend: str) -> None:
    store, _ = _make_store(backend, CallBudgetConfig(exploration_share=0))
    t0 = _denver(2026, 12, 20, 10, 0)
    store.reserve_planned_calls("explorer", band=2, count=5, now=t0, caller_ref="run:run-1")
    store.config = CallBudgetConfig(exploration_share=3)
    snap = store.reserve_planned_calls(
        "explorer", band=2, count=9, now=t0 + timedelta(minutes=1), caller_ref="run:run-1"
    ).snapshot
    assert (snap.exploration_share_min_24h, snap.exploration_share_max_24h, snap.exploration_share_effective) == (0, 3, 3)
    # One piece of work, its largest ask; the reasons keep their own numbers.
    assert (snap.refused_work_24h, snap.refused_24h, snap.refused_events_24h) == (1, 9, 2)
    assert dict(snap.refused_by_reason_24h) == {
        REASON_EXPLORATION_SHARE_ZERO: 5, REASON_EXPLORATION_SHARE_EXHAUSTED: 9,
    }


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_prune_refusals_deletes_old_rows_but_keeps_the_newest_share_stamp(backend: str) -> None:
    store, _ = _make_store(backend, CallBudgetConfig(exploration_share=0))
    t0 = _denver(2026, 12, 1, 10, 0)
    assert store.prune_refusals(t0) == 0
    for i in range(3):
        store.reserve_call("explorer", band=2, now=t0 + timedelta(minutes=i), caller_ref=f"run:run-{i}")
    assert store.prune_refusals(t0 + timedelta(days=6)) == 0
    late = t0 + timedelta(days=30)
    assert store.prune_refusals(late) == 2
    assert store.prune_refusals(late) == 0
    assert store.snapshot(late).exploration_share_effective == 0
    with pytest.raises(ValueError, match="retention"):
        store.prune_refusals(late, retention=timedelta(hours=23))


# --- Step 7b (issue #5619): claim before dispatch, unknown outcome, unknown batch --------------------------------------


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_planned_guard_claims_the_hour_and_leaves_a_waiting_call_reserved(backend: str) -> None:
    store, conn = _make_store(backend, CallBudgetConfig())
    t0 = _denver(2026, 12, 20, 10, 0)

    def row(cid: str) -> Any:
        return conn.rows[cid] if conn is not None else vars(store.get_event(cid))

    plan = store.reserve_planned_calls("replicant", band=2, count=1, now=t0, caller_ref="run:run-1")
    cid = plan.call_ids[0]
    for _ in range(15):
        assert store.reserve_call("replicant", band=3, now=t0, caller_ref=new_work()).allowed is True
    with guard_reserved_call(store, cid, now=t0) as full:
        assert full.allowed is False and full.refusal_reason == REASON_DAYTIME_HOURLY_EXHAUSTED
        with pytest.raises(RuntimeError, match=REASON_DAYTIME_HOURLY_EXHAUSTED):
            full.mark_dispatched()
    assert full.outcome is None and row(cid)["status"] == "reserved"

    later = t0 + timedelta(hours=1)
    with guard_reserved_call(store, cid, now=later) as open_hour:
        assert open_hour.allowed is True and open_hour.refusal_reason is None
        assert row(cid)["hourly_claimed_at"] == later
        open_hour.mark_dispatched()
        open_hour.record_gateway_outcome({"choices": []}, served_by="circe:agent")
    assert open_hour.outcome == "consumed"


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_after_dispatch_only_a_pre_model_gateway_error_refunds(backend: str) -> None:
    store, _ = _make_store(backend, CallBudgetConfig())
    t0 = _denver(2026, 12, 20, 22, 0)
    with pytest.raises(TimeoutError):
        with reserved_model_call(store, "replicant", band=2, now=t0, caller_ref=new_work()) as timed_out:
            timed_out.mark_dispatched()
            raise TimeoutError("caller gave up waiting")
    assert timed_out.outcome == "consumed"
    with reserved_model_call(store, "replicant", band=2, now=t0, caller_ref=new_work()) as no_reply:
        no_reply.mark_dispatched()
        assert no_reply.record_gateway_outcome(None) is True
    assert no_reply.outcome == "consumed"
    with reserved_model_call(store, "replicant", band=2, now=t0, caller_ref=new_work()) as silent:
        silent.mark_dispatched()
    assert silent.outcome == "consumed"
    with pytest.raises(ValueError):
        with reserved_model_call(store, "replicant", band=2, now=t0, caller_ref=new_work()) as refused:
            refused.mark_dispatched()
            assert refused.record_gateway_outcome({"error": "gpu_pool_unavailable"}) is False
            raise ValueError("no seat")
    assert refused.outcome == "refunded" and refused.refund_reason == "pre_model:gpu_pool_unavailable"
    with reserved_model_call(store, "replicant", band=2, now=t0, caller_ref=new_work()) as no_grant:
        no_grant.mark_dispatched()
        assert no_grant.record_gateway_outcome({"error": "no_pool_grant", "route": "agent"}) is False
    assert no_grant.outcome == "refunded"
    assert store.snapshot(t0).total_used_24h == 3


def _check_a_crash_after_the_send(store: Any, t0: datetime, status: Any) -> None:
    """The sender dies with no settle. Nobody sends that call twice, and the sweeper counts it."""
    cid = store.reserve_planned_calls("replicant", band=2, count=1, now=t0, plan_batch_id="run-1").call_ids[0]
    assert store.mark_dispatched(cid, t0) is False  # no hour claimed yet
    first = guard_reserved_call(store, cid, now=t0).__enter__()
    twin = guard_reserved_call(store, cid, now=t0).__enter__()
    first.mark_dispatched()
    with pytest.raises(RuntimeError, match="already sent"):
        first.mark_dispatched()
    # A second guard that entered before the send: it may not send, and its exit leaves the row alone.
    with pytest.raises(RuntimeError, match="may not be sent"):
        twin.mark_dispatched()
    assert twin.__exit__(RuntimeError, None, None) is False and status(cid) == "reserved"
    # The resumed run asks again.
    with guard_reserved_call(store, cid, now=t0 + timedelta(minutes=30)) as resumed:
        assert resumed.allowed is False and resumed.refusal_reason == REASON_CALL_NOT_RESERVED
    assert status(cid) == "reserved"
    stale = t0 + timedelta(seconds=DEFAULT_HOURLY_STALE_AFTER_SEC)
    swept = store.sweep_orphaned_reservations(stale, is_batch_live=lambda _b: False)
    assert (swept.counted_call_ids, swept.refunded_call_ids) == ((cid,), ())
    assert status(cid) == "consumed" and store.snapshot(stale).total_used_24h == 1


def _check_a_late_answer_settles_a_call_counted_without_a_receipt(store: Any, t0: datetime, status: Any) -> None:
    """The sweeper marks what it counted on suspicion. A late receipt clears the mark; a pre-model error refunds."""
    def sent_then_swept(run: str) -> str:
        cid = store.reserve_planned_calls("replicant", band=2, count=1, now=t0, plan_batch_id=run).call_ids[0]
        guard_reserved_call(store, cid, now=t0).__enter__().mark_dispatched()
        return cid

    receipt, refused = sent_then_swept("run-r"), sent_then_swept("run-x")
    stale = t0 + timedelta(seconds=DEFAULT_HOURLY_STALE_AFTER_SEC)
    assert set(store.sweep_orphaned_reservations(stale).counted_call_ids) == {receipt, refused}
    assert (status(receipt, "refund_reason"), status(refused, "refund_reason")) == (REASON_SWEPT_SENT,) * 2
    assert store.mark_consumed(receipt, stale) is True and store.mark_consumed(receipt, stale) is False
    assert (status(receipt), status(receipt, "refund_reason")) == ("consumed", None)
    assert store.refund_call(receipt, stale) is False  # receipted: final
    assert store.refund_call(refused, stale) is False  # sent: only its sender knows that no model ran
    assert store.refund_call(refused, stale, reason="pre_model:no_pool_grant", sent_but_no_model_ran=True) is True
    assert (status(refused), status(refused, "consumed_at")) == ("refunded", None)
    assert store.snapshot(stale).total_used_24h == 1


def _check_only_the_sender_gives_a_sent_call_back(store: Any, t0: datetime, status: Any) -> None:
    """A resumed run cleans up its whole old plan, and a second guard leaves: neither frees a call that was sent."""
    plan = store.reserve_planned_calls("replicant", band=2, count=3, now=t0, plan_batch_id="run-1").call_ids
    sender = guard_reserved_call(store, plan[0], now=t0).__enter__()
    twin = guard_reserved_call(store, plan[0], now=t0).__enter__()
    sender.mark_dispatched()
    twin.__exit__(None, None, None)
    assert twin.outcome == "already_settled" and status(plan[0]) == "reserved"
    stale = t0 + timedelta(seconds=DEFAULT_HOURLY_STALE_AFTER_SEC)
    assert store.sweep_orphaned_reservations(stale, is_batch_live=lambda _b: True).counted_call_ids == (plan[0],)
    assert store.refund_calls(plan, stale) == 2
    assert (status(plan[0]), store.snapshot(stale).total_used_24h) == ("consumed", 1)
    sender.confirm_reached_model()
    assert sender.settle(stale) == "consumed" and status(plan[0], "refund_reason") is None


def _check_a_late_send_gets_its_own_31_minutes(store: Any, t0: datetime, status: Any) -> None:
    cid = store.reserve_planned_calls("replicant", band=2, count=1, now=t0, caller_ref=new_work()).call_ids[0]
    assert store.claim_hourly_slot(cid, t0).allowed is True
    with guard_reserved_call(store, cid, now=t0 + timedelta(minutes=30)) as late:
        late.mark_dispatched()
        swept = store.sweep_orphaned_reservations(t0 + timedelta(minutes=32))
        assert (swept.counted_call_ids, swept.refunded_call_ids) == ((), ())
        late.record_gateway_outcome({"error": "gpu_pool_unavailable"})
    assert status(cid) == "refunded"
    # Swept between the claim and the send: the slot is gone, so the call may not be sent.
    lost = store.reserve_planned_calls("replicant", band=2, count=1, now=t0, caller_ref=new_work()).call_ids[0]
    guard = guard_reserved_call(store, lost, now=t0).__enter__()
    assert store.sweep_orphaned_reservations(t0 + timedelta(minutes=32)).refunded_call_ids == (lost,)
    with pytest.raises(RuntimeError, match="may not be sent"):
        guard.mark_dispatched()


def _check_one_run_can_plan_twice(store: Any, t0: datetime) -> None:
    plans = [
        store.reserve_planned_calls("replicant", band=3, count=2, now=t0, plan_batch_id="run-2") for _ in range(2)
    ]
    assert len({cid for p in plans for cid in p.call_ids}) == 4
    ended = store.sweep_orphaned_reservations(t0, is_batch_live=lambda b: b != "run-2")
    assert set(ended.refunded_call_ids) == {cid for p in plans for cid in p.call_ids}


def _check_a_refused_plan_counts_under_its_run(store: Any, t0: datetime) -> None:
    before = store.snapshot(t0)
    for _ in range(3):
        refused = store.reserve_planned_calls("replicant", band=2, count=251, now=t0, plan_batch_id="run-3")
        assert refused.reason == REASON_BAND_LIMIT_EXHAUSTED
    after = refused.snapshot
    assert after.refused_work_24h - before.refused_work_24h == 1
    assert after.refused_24h - before.refused_24h == 251
    assert after.refused_events_24h - before.refused_events_24h == 3


@pytest.mark.parametrize("backend", ["memory", "postgres"])
@pytest.mark.parametrize("check", [
    _check_a_crash_after_the_send,
    _check_a_late_answer_settles_a_call_counted_without_a_receipt,
    _check_only_the_sender_gives_a_sent_call_back,
    _check_a_late_send_gets_its_own_31_minutes,
])
def test_a_sent_call_is_remembered_in_the_row(backend: str, check: Any) -> None:
    store, conn = _make_store(backend, CallBudgetConfig())

    def status(cid: str, col: str = "status") -> Any:
        return conn.rows[cid][col] if conn is not None else getattr(store.get_event(cid), col)

    check(store, _denver(2026, 12, 20, 22, 0), status)


@pytest.mark.parametrize("backend", ["memory", "postgres"])
@pytest.mark.parametrize("check", [_check_one_run_can_plan_twice, _check_a_refused_plan_counts_under_its_run])
def test_a_run_id_is_enough_for_a_planning_caller(backend: str, check: Any) -> None:
    check(_make_store(backend, CallBudgetConfig())[0], _denver(2026, 12, 20, 22, 0))


@pytest.mark.parametrize("backend", ["memory", "postgres"])
def test_a_batch_the_registry_does_not_know_waits_for_the_fallback_ceiling(backend: str) -> None:
    store, _ = _make_store(backend, CallBudgetConfig())
    t0 = _denver(2026, 12, 20, 10, 0)
    plan = store.reserve_planned_calls("replicant", band=2, count=2, now=t0, caller_ref=new_work())
    early = store.sweep_orphaned_reservations(t0 + timedelta(minutes=5), is_batch_live=lambda _b: None)
    assert early.total_refunded == 0
    late = store.sweep_orphaned_reservations(
        t0 + timedelta(seconds=DEFAULT_UNCLAIMED_STALE_AFTER_SEC), is_batch_live=lambda _b: None
    )
    assert set(late.refunded_call_ids) == set(plan.call_ids)


def test_orion_readonly_view_and_durable_runs_grant_sql_shape() -> None:
    ro_path = REPO / "scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql"
    ro_sql = ro_path.read_text(encoding="utf-8")
    assert "REVOKE ALL ON public.model_call_budget_event FROM orion_readonly;" in ro_sql
    assert "REVOKE ALL ON public.model_call_budget_refusal FROM orion_readonly;" in ro_sql
    assert "CREATE OR REPLACE VIEW orion_scope.model_call_budget_event AS" in ro_sql
    assert "CREATE OR REPLACE VIEW orion_scope.model_call_budget_status AS" in ro_sql
    assert "GRANT SELECT ON orion_scope.model_call_budget_event TO orion_readonly;" in ro_sql
    assert "GRANT SELECT ON orion_scope.model_call_budget_status TO orion_readonly;" in ro_sql
    for expected_token in (
        "600::integer",
        "120::integer",
        "100::integer",
        "250::integer",
        "150::integer",
        "15::integer",
        "America/Denver",
        "exploration_share_at_reserve",
        "exploration_share_effective",
        "exploration_remaining_effective_24h",
        "refused_24h",
        "refused_by_reason_24h",
        "exploration_share_observed_at",
        "refused_events_24h",
        "exploration_share_min_24h",
        "exploration_share_max_24h",
        "refused_work_24h",
    ):
        assert expected_token in ro_sql
    # Never grant direct base-table SELECT to orion_readonly.
    assert not re.search(r"GRANT\s+SELECT\s+ON\s+public\.model_call_budget_", ro_sql, re.I)

    dr_path = REPO / "scripts/sql/2026-12-20_grant_orion_durable_runs_model_call_budget.sql"
    dr_sql = dr_path.read_text(encoding="utf-8")
    assert "GRANT SELECT, INSERT, UPDATE ON public.model_call_budget_event TO orion_durable_runs;" in dr_sql
    assert "GRANT SELECT, INSERT ON public.model_call_budget_refusal TO orion_durable_runs;" in dr_sql


def test_real_postgres_v1_v2_views_and_call_budget_lifecycle_if_throwaway_db_configured() -> None:
    """Apply v1 + v2 + orion_readonly view SQL against a throwaway Postgres when configured in CI."""
    uri = os.environ.get("BLIND_ARM_GUARD_TEST_POSTGRES_URI")
    if not uri:
        if os.environ.get("GITHUB_WORKFLOW") == "orion_readonly blind-arm guard":
            pytest.fail("the workflow lost BLIND_ARM_GUARD_TEST_POSTGRES_URI")
        pytest.skip("no throwaway Postgres configured (BLIND_ARM_GUARD_TEST_POSTGRES_URI unset)")
    if "55432" in uri or "/conjourney" in uri:
        pytest.fail("BLIND_ARM_GUARD_TEST_POSTGRES_URI points at the live database")
    import psycopg

    def _stmts(sql: str) -> list[str]:
        lines = [ln.split("--", 1)[0] for ln in sql.splitlines() if not ln.lstrip().startswith("--")]
        return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]

    v1_sql = (REPO / "services/orion-sql-db/manual_migration_model_call_budget_v1.sql").read_text(encoding="utf-8")
    v2_sql = (REPO / "services/orion-sql-db/manual_migration_model_call_budget_v2.sql").read_text(encoding="utf-8")
    v3_sql = (REPO / "services/orion-sql-db/manual_migration_model_call_budget_v3.sql").read_text(encoding="utf-8")
    v4_sql = (REPO / "services/orion-sql-db/manual_migration_model_call_budget_v4.sql").read_text(encoding="utf-8")
    ro_sql = (REPO / "scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql").read_text(encoding="utf-8")
    ro_sql += (REPO / "scripts/sql/2026-12-22_grant_orion_readonly_model_call_budget_refusal.sql").read_text(
        encoding="utf-8"
    )
    svc_sql = (REPO / "scripts/sql/2026-12-22_grant_model_call_budget_refusal_services.sql").read_text(encoding="utf-8")

    with psycopg.connect(uri, autocommit=True) as conn:
        try:
            for role in ("orion_readonly", "orion_durable_runs", "orion_hub"):
                conn.execute(f"DO $$ BEGIN CREATE ROLE {role}; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
            conn.execute("DROP VIEW IF EXISTS orion_scope.model_call_budget_refusal")
            conn.execute("DROP VIEW IF EXISTS orion_scope.model_call_budget_status")
            conn.execute("DROP VIEW IF EXISTS orion_scope.model_call_budget_event")
            conn.execute("DROP TABLE IF EXISTS public.model_call_budget_refusal CASCADE")
            conn.execute("DROP TABLE IF EXISTS public.model_call_budget_event CASCADE")

            # Apply v1, then v2 and v3 twice (idempotency), then views twice (idempotency).
            for stmt in _stmts(v1_sql):
                conn.execute(stmt)
            for _ in range(2):
                for stmt in _stmts(v2_sql) + _stmts(v3_sql) + _stmts(v4_sql):
                    conn.execute(stmt)
            for _ in range(2):
                for stmt in _stmts(ro_sql) + _stmts(svc_sql):
                    conn.execute(stmt)

            # Empty view read as orion_readonly: 1 row, effective share/spread NULL, refused_24h = 0.
            with conn.transaction():
                conn.execute("SET LOCAL ROLE orion_readonly")
                row = conn.execute(
                    "SELECT exploration_share_effective, exploration_remaining_effective_24h, "
                    "refused_24h, refused_by_reason_24h, refused_events_24h, "
                    "exploration_share_min_24h, exploration_share_max_24h "
                    "FROM orion_scope.model_call_budget_status"
                ).fetchone()
                assert row == (None, None, 0, {}, 0, None, None)

            # Exercise PostgresCallBudget end-to-end (single + planned-batch refusal, reserve, sweep).
            store = PostgresCallBudget(conn, CallBudgetConfig(exploration_share=0))
            now = datetime.now(timezone.utc)
            denied = store.reserve_call("explorer", band=2, now=now, caller_ref="run:pg-smoke")
            assert denied.allowed is False and denied.reason == REASON_EXPLORATION_SHARE_ZERO
            assert denied.snapshot.exploration_share_effective == 0
            assert denied.snapshot.refused_24h == 1
            assert denied.snapshot.refused_events_24h == 1
            denied_plan = store.reserve_planned_calls(
                "investigation", band=3, count=12, now=now, caller_ref="run:pg-smoke-plan"
            )
            assert denied_plan.allowed is False and denied_plan.reason == REASON_EXPLORATION_SHARE_ZERO
            assert denied_plan.snapshot.refused_24h == 13
            assert denied_plan.snapshot.refused_events_24h == 2

            store.config = CallBudgetConfig(exploration_share=10)
            res = store.reserve_call("explorer", band=2, now=now - timedelta(minutes=35), caller_ref="run:pg-orphan")
            assert res.allowed is True and res.call_id is not None
            swept = store.sweep_orphaned_reservations(now)
            assert swept.refunded_call_ids == (res.call_id,)
            assert swept.hourly_refunded == 1
            invalid = conn.execute(
                "SELECT c.relname FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                "WHERE c.relname LIKE 'idx_model_call_budget_%' AND NOT i.indisvalid"
            ).fetchall()
            assert invalid == []

            with conn.transaction():
                conn.execute("SET LOCAL ROLE orion_readonly")
                row2 = conn.execute(
                    "SELECT exploration_share_effective, refused_24h, refused_by_reason_24h, refunded_24h, "
                    "exploration_share_observed_at, refused_events_24h, "
                    "exploration_share_min_24h, exploration_share_max_24h "
                    "FROM orion_scope.model_call_budget_status"
                ).fetchone()
                assert row2 == (0, 13, {REASON_EXPLORATION_SHARE_ZERO: 13}, 1, now, 2, 0, 10)
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    with conn.transaction():
                        conn.execute("SELECT 1 FROM public.model_call_budget_event")
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    with conn.transaction():
                        conn.execute("SELECT 1 FROM public.model_call_budget_refusal")

            # The swept caller was only slow: its call is counted after all, on the real CHECK constraints.
            assert store.mark_consumed(res.call_id, now) is True
            snap_after = store.snapshot(now)
            assert (
                snap_after.exploration_used_24h,
                snap_after.exploration_share_min_24h,
                snap_after.exploration_share_max_24h,
            ) == (1, 0, 10)

            # A caller mistake stays out of the headline, in the view and in the code.
            gone = store.claim_hourly_slot("no-such-call", now)
            assert gone.reason == REASON_CALL_NOT_FOUND
            by_reason = {REASON_EXPLORATION_SHARE_ZERO: 13, REASON_CALL_NOT_FOUND: 1}
            assert (gone.snapshot.refused_24h, gone.snapshot.refused_events_24h, dict(gone.snapshot.refused_by_reason_24h)) == (
                13,
                2,
                by_reason,
            )
            with conn.transaction():
                conn.execute("SET LOCAL ROLE orion_readonly")
                assert conn.execute(
                    "SELECT refused_24h, refused_by_reason_24h, refused_events_24h FROM orion_scope.model_call_budget_status"
                ).fetchone() == (13, by_reason, 2)
                assert conn.execute(
                    "SELECT status, refund_reason, refunded_at FROM orion_scope.model_call_budget_event "
                    "WHERE call_id = %s",
                    (res.call_id,),
                ).fetchone() == ("consumed", REASON_ORPHANED, now)
                # Orion can read the reason list without opening the table.
                listed = conn.execute(
                    "SELECT string_agg(pg_get_constraintdef(oid), ' ') FROM pg_constraint "
                    "WHERE conrelid = to_regclass('public.model_call_budget_refusal') AND contype = 'c'"
                ).fetchone()[0]
                assert all(f"'{reason}'" in listed for reason in REFUSAL_REASONS)
            # A claim on a swept call says so, on the real row.
            lost = store.reserve_planned_calls("replicant", band=3, count=1, now=now, caller_ref=new_work())
            assert store.sweep_orphaned_reservations(now, live_plan_ids=[]).refunded_call_ids == lost.call_ids
            assert store.claim_hourly_slot(lost.call_ids[0], now).reason == REASON_CALL_SWEPT
            # An in-flight one-shot call and a confirmed-live planned batch past 4h both survive a liveness sweep.
            inflight = store.reserve_call("replicant", band=3, now=now, caller_ref="run:pg-inflight")
            assert inflight.allowed is True and inflight.call_id is not None
            long_plan = store.reserve_planned_calls(
                "investigation", band=3, count=1, now=now - timedelta(hours=6), plan_batch_id="run:pg-live-batch"
            )
            assert long_plan.allowed is True
            assert (
                store.sweep_orphaned_reservations(
                    now, live_plan_ids={"run:pg-live-batch"}
                ).refunded_call_ids
                == ()
            )
            assert store.mark_consumed(inflight.call_id, now) is True
            assert store.refund_calls(long_plan.call_ids, now, reason="cleanup") == 1
            # A planned call that never claimed its hour is still counted in the hour it reached a model.
            planned = store.reserve_planned_calls("replicant", band=3, count=1, now=now, caller_ref=new_work())
            used = planned.snapshot.hourly_used_1h
            assert store.mark_consumed(planned.call_ids[0], now) is True
            assert store.snapshot(now).hourly_used_1h == used + 1
            # The same crash, late-send, replan and refused-plan checks as above, on real SQL.
            def status(cid: str, col: str = "status") -> Any:
                return conn.execute(
                    f"SELECT {col} FROM orion_scope.model_call_budget_event WHERE call_id = %s", (cid,)
                ).fetchone()[0]

            # Issue #5676: the view and the code agree on every daily count, for calls older than 24 h too.
            conn.execute("TRUNCATE public.model_call_budget_event")
            store.config = CallBudgetConfig(exploration_share=120)
            now = conn.execute("SELECT now()").fetchone()[0]
            old = now - timedelta(hours=25)
            held, used_late, used_old, back = store.reserve_planned_calls("explorer", band=2, count=4, now=old, caller_ref=new_work()).call_ids
            assert store.mark_consumed(used_old, old) and store.mark_consumed(used_late, now)
            assert store.refund_call(back, now)
            assert store.reserve_planned_calls("replicant", band=5, count=2, now=now, caller_ref=new_work()).allowed
            assert store.reserve_planned_calls("investigation", band=0, count=1, now=old, caller_ref=new_work()).allowed
            assert store.reserve_planned_calls("replicant", band=3, count=1, now=now, caller_ref=new_work()).allowed
            code = store.snapshot(now)
            assert (code.total_used_24h, code.explorer_used_24h, code.investigation_used_24h) == (6, 2, 1)
            assert conn.execute(
                "SELECT total_used_24h, replicant_used_24h, explorer_used_24h, investigation_used_24h, "
                "exploration_used_24h, bands_0_1_used_24h, band_2_used_24h, band_3_used_24h, bands_4_5_used_24h, "
                "hourly_used_1h, refunded_24h FROM orion_scope.model_call_budget_status"
            ).fetchone() == (
                code.total_used_24h, code.replicant_used_24h, code.explorer_used_24h, code.investigation_used_24h,
                code.exploration_used_24h, *(code.band_used_24h[g] for g in call_budget.BAND_GROUPS),
                code.hourly_used_1h, 1,
            )
            conn.execute("TRUNCATE public.model_call_budget_event")
            _check_a_call_held_past_24_hours(store, now)
            for check in (
                _check_a_crash_after_the_send,
                _check_a_late_answer_settles_a_call_counted_without_a_receipt,
                _check_only_the_sender_gives_a_sent_call_back,
                _check_a_late_send_gets_its_own_31_minutes,
            ):
                conn.execute("TRUNCATE public.model_call_budget_event")
                check(store, _denver(2026, 12, 20, 22, 0), status)
            # That check left a refusal in the past, which the retention check at the end would count.
            conn.execute("DELETE FROM public.model_call_budget_refusal WHERE refused_at < %s", (now - timedelta(hours=1),))
            for check in (_check_one_run_can_plan_twice, _check_a_refused_plan_counts_under_its_run):
                check(store, now)
            # Issue #5620 on real SQL: 20 tries of one call are one piece of work; code and view agree.
            view_sql = (
                "SELECT refused_work_24h, refused_24h, refused_events_24h, refused_by_reason_24h "
                "FROM orion_scope.model_call_budget_status"
            )
            before = conn.execute(view_sql).fetchone()
            store.config = CallBudgetConfig(exploration_share=0)
            for i in range(20):
                tried = store.reserve_call(
                    "explorer", band=2, now=now - timedelta(milliseconds=i), caller_ref="run:pg-retry", call_id=f"try-{i}"
                )
            assert tried.allowed is False
            after = conn.execute(view_sql).fetchone()
            assert (after[0] - before[0], after[1] - before[1], after[2] - before[2]) == (1, 1, 20)
            s = store.snapshot(now)
            assert after == (s.refused_work_24h, s.refused_24h, s.refused_events_24h, dict(s.refused_by_reason_24h))
            # Two rows only if the 20 milliseconds cross a clock hour.
            kept = conn.execute(
                "SELECT sum(attempts), max(last_refused_at) FROM public.model_call_budget_refusal WHERE work_key = 'run:pg-retry'"
            ).fetchone()
            assert kept == (20, now)
            # Orion reads which work was refused, without the table. A row from before v3 has no work_key.
            conn.execute(
                "INSERT INTO public.model_call_budget_refusal "
                "(refusal_id, refused_at, op, requested_count, reason, exploration_share_at_refusal) "
                "VALUES ('pre-v3', %s, 'reserve_call', 1, %s, 0)",
                (now, REASON_EXPLORATION_SHARE_ZERO),
            )
            with conn.transaction():
                conn.execute("SET LOCAL ROLE orion_readonly")
                assert conn.execute(
                    "SELECT caller_ref, reason, sum(attempts), max(last_refused_at) "
                    "FROM orion_scope.model_call_budget_refusal WHERE work_key = 'run:pg-retry' GROUP BY 1, 2"
                ).fetchall() == [("run:pg-retry", REASON_EXPLORATION_SHARE_ZERO, 20, now)]
                assert conn.execute(
                    "SELECT work_key, last_refused_at, attempts FROM orion_scope.model_call_budget_refusal "
                    "WHERE refusal_id = 'pre-v3'"
                ).fetchone() == ("pre-v3", now, 1)
            # The kept share stamp can be months old. Orion's row view does not show it as a current refusal.
            conn.execute(
                "UPDATE public.model_call_budget_refusal SET refused_at = %(old)s WHERE refusal_id = 'pre-v3'",
                {"old": now - timedelta(days=8)},
            )
            assert conn.execute(
                "SELECT count(*) FROM orion_scope.model_call_budget_refusal WHERE refusal_id = 'pre-v3'"
            ).fetchone() == (0,)
            conn.execute("DELETE FROM public.model_call_budget_refusal WHERE refusal_id = 'pre-v3'")
            # The two service logins hold exactly what the sweeper, the upsert and Hub's read need.
            held = conn.execute(
                "SELECT has_table_privilege('orion_durable_runs', 'public.model_call_budget_refusal', p), "
                "has_table_privilege('orion_hub', 'public.model_call_budget_refusal', p) "
                "FROM unnest(ARRAY['SELECT', 'INSERT', 'UPDATE', 'DELETE']) p"
            ).fetchall()
            assert held == [(True, False)] * 4
            assert conn.execute(
                "SELECT has_table_privilege('orion_hub', 'orion_scope.model_call_budget_refusal', 'SELECT')"
            ).fetchone() == (True,)
            for reason in sorted(REFUSAL_REASONS):
                store._record_refusal_in_tx(utc_now=now, op="claim_hourly_slot", reason=reason)
            with pytest.raises(psycopg.errors.CheckViolation):
                store._record_refusal_in_tx(utc_now=now, op="claim_hourly_slot", reason="caller_exception:ValueError")
            # Retention keeps exactly the newest row, so the share stamp does not move.
            stamp = store.snapshot(now + timedelta(days=8)).exploration_share_effective
            assert store.prune_refusals(now + timedelta(days=6)) == 0
            assert store.prune_refusals(now + timedelta(days=8)) > 0
            assert conn.execute("SELECT count(*) FROM public.model_call_budget_refusal").fetchone() == (1,)
            assert store.snapshot(now + timedelta(days=8)).exploration_share_effective == stamp
        finally:
            conn.execute("DROP VIEW IF EXISTS orion_scope.model_call_budget_refusal")
            conn.execute("DROP VIEW IF EXISTS orion_scope.model_call_budget_status")
            conn.execute("DROP VIEW IF EXISTS orion_scope.model_call_budget_event")
            conn.execute("DROP TABLE IF EXISTS public.model_call_budget_refusal CASCADE")
            conn.execute("DROP TABLE IF EXISTS public.model_call_budget_event CASCADE")


def test_refusals_emit_structured_log_line(caplog: pytest.LogCaptureFixture) -> None:
    budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=0))
    now = datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc)
    with caplog.at_level("INFO", logger="orion.exploration.call_budget"):
        res = budget.reserve_call("explorer", 2, now, caller_ref="explorer:test-1")
    assert res.allowed is False
    assert res.reason == REASON_EXPLORATION_SHARE_ZERO
    assert any(
        "model_call_budget_refused" in rec.message
        and "reason=exploration_share_zero" in rec.message
        and "caller_ref=explorer:test-1" in rec.message
        for rec in caplog.records
    )


def test_gateway_outcome_reached_model_classifies_pre_model_vs_post_grant_errors() -> None:
    # Pre-model failures -> refund (False)
    assert (
        gateway_outcome_reached_model(
            {"error": "gpu_pool_unavailable", "details": {"reason": "deadline"}},
            served_by=None,
        )
        is False
    )
    assert (
        gateway_outcome_reached_model(
            {"error": "gpu_pool_unavailable", "details": {"reason": "shed"}},
            served_by=None,
        )
        is False
    )
    assert (
        gateway_outcome_reached_model(
            {"error": "resource_lease_rejected", "details": {"reason": "stale_generation"}},
            served_by=None,
        )
        is False
    )
    assert gateway_outcome_reached_model(None, served_by=None) is False

    # Post-grant failures and completions -> consume (True)
    assert (
        gateway_outcome_reached_model(
            {"error": "timeout", "details": {"reason": "caller_budget_exhausted"}},
            served_by="circe:agent",
        )
        is True
    )
    assert (
        gateway_outcome_reached_model(
            {"error": "gpu_pool_recalled", "details": {"reason": "lease_recalled"}},
            served_by="circe:agent",
        )
        is True
    )
    assert gateway_outcome_reached_model({"choices": [{"text": "ok"}]}, served_by="circe:agent") is True

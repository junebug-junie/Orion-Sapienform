"""Deterministic unit, rule, Postgres-store, and SQL-contract tests for the shared model-call counter (Step 7a, issue #5159)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional
from zoneinfo import ZoneInfo

import pytest

from orion import sql_migration_drift as drift
from orion.exploration.call_budget import (
    ACTIVE_COUNTS_SQL,
    BAND_GROUPS,
    CALL_BUDGET_LOCK_KEY,
    COUNTED_USES,
    DAILY_TOTAL_LIMIT,
    DAYTIME_HOURLY_LIMIT,
    DEFAULT_BAND_LIMITS,
    DEFAULT_EXPLORATION_SHARE,
    EXPLORATION_SHARE_ENV,
    EXPLORATION_SHARE_MAX,
    INSERT_EVENT_SQL,
    LOCK_SQL,
    MARK_CONSUMED_SQL,
    NON_COUNTED_USES,
    REASON_BAND_LIMIT_EXHAUSTED,
    REASON_CALL_NOT_FOUND,
    REASON_CALL_NOT_RESERVED,
    REASON_DAILY_TOTAL_EXHAUSTED,
    REASON_DAYTIME_HOURLY_EXHAUSTED,
    REASON_EXPLORATION_SHARE_EXHAUSTED,
    REASON_EXPLORATION_SHARE_ZERO,
    REFUND_CALL_SQL,
    SELECT_EVENT_FOR_CLAIM_SQL,
    STAMP_HOURLY_CLAIM_SQL,
    CallBudgetConfig,
    CallBudgetEvent,
    InMemoryCallBudget,
    PostgresCallBudget,
    band_group_for,
    is_counted_use,
    is_denver_daytime,
)

REPO = Path(__file__).resolve().parents[3]
DENVER = ZoneInfo("America/Denver")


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
            budget.reserve_call(excluded, band=2, now=now)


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

    exp = budget.reserve_call("explorer", band=2, now=night)
    assert exp.allowed is False
    assert exp.reason == REASON_EXPLORATION_SHARE_ZERO
    assert exp.call_ids == ()

    inv = budget.reserve_call("investigation", band=3, now=night)
    assert inv.allowed is False
    assert inv.reason == REASON_EXPLORATION_SHARE_ZERO

    rep = budget.reserve_call("replicant", band=2, now=night)
    assert rep.allowed is True
    assert rep.snapshot.total_used_24h == 1
    assert rep.snapshot.replicant_used_24h == 1
    assert rep.snapshot.exploration_used_24h == 0


def test_exploration_stops_at_share_120_even_while_replicants_have_calls_left() -> None:
    budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=120))
    night = _denver(2026, 12, 20, 21, 0)

    for _ in range(80):
        res = budget.reserve_call("explorer", band=2, now=night)
        assert res.allowed is True
    for _ in range(40):
        res = budget.reserve_call("investigation", band=3, now=night)
        assert res.allowed is True

    # 121st exploration call refused even though 480 total calls remain and bands 2 & 3 have room.
    blocked_exp = budget.reserve_call("explorer", band=2, now=night)
    assert blocked_exp.allowed is False
    assert blocked_exp.reason == REASON_EXPLORATION_SHARE_EXHAUSTED
    assert blocked_exp.snapshot.exploration_used_24h == 120
    assert blocked_exp.snapshot.exploration_remaining_24h == 0
    assert blocked_exp.snapshot.total_remaining_24h == 480

    blocked_inv = budget.reserve_call("investigation", band=3, now=night)
    assert blocked_inv.allowed is False
    assert blocked_inv.reason == REASON_EXPLORATION_SHARE_EXHAUSTED

    # Replicants still use the remaining capacity freely.
    rep = budget.reserve_call("replicant", band=2, now=night)
    assert rep.allowed is True
    assert rep.snapshot.total_used_24h == 121


def test_unused_exploration_share_stays_available_to_replicants_up_to_600() -> None:
    budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=120))
    night = _denver(2026, 12, 20, 21, 0)

    # Replicants use all 600 calls across the four band groups while exploration uses 0.
    for band, limit in ((0, 100), (2, 250), (3, 150), (5, 100)):
        for _ in range(limit):
            assert budget.reserve_call("replicant", band=band, now=night).allowed is True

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
        assert budget.reserve_call("replicant", band=0, now=night).allowed is True
    for _ in range(40):
        assert budget.reserve_call("replicant", band=1, now=night).allowed is True
    blocked_b0 = budget.reserve_call("replicant", band=0, now=night)
    blocked_b1 = budget.reserve_call("replicant", band=1, now=night)
    assert blocked_b0.allowed is False and blocked_b0.reason == REASON_BAND_LIMIT_EXHAUSTED
    assert blocked_b1.allowed is False and blocked_b1.reason == REASON_BAND_LIMIT_EXHAUSTED

    # Band 2 limit = 250.
    for _ in range(250):
        assert budget.reserve_call("replicant", band=2, now=night).allowed is True
    blocked_b2 = budget.reserve_call("replicant", band=2, now=night)
    assert blocked_b2.allowed is False and blocked_b2.reason == REASON_BAND_LIMIT_EXHAUSTED

    # Band 3 limit = 150.
    for _ in range(150):
        assert budget.reserve_call("replicant", band=3, now=night).allowed is True
    blocked_b3 = budget.reserve_call("replicant", band=3, now=night)
    assert blocked_b3.allowed is False and blocked_b3.reason == REASON_BAND_LIMIT_EXHAUSTED

    # Bands 4 and 5 share a 100-call 24h limit.
    for _ in range(50):
        assert budget.reserve_call("replicant", band=4, now=night).allowed is True
    for _ in range(50):
        assert budget.reserve_call("replicant", band=5, now=night).allowed is True
    blocked_b4 = budget.reserve_call("replicant", band=4, now=night)
    blocked_b5 = budget.reserve_call("replicant", band=5, now=night)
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
        assert budget.reserve_call("replicant", band=2, now=t0).allowed is True

    # At t0 + 23h 59m 59s, still full (no midnight reset). Check band 3 (0 used in band 3) so
    # the 600 daily total ceiling itself is what refuses, not band 2's limit.
    almost_24h = t0 + timedelta(hours=23, minutes=59, seconds=59)
    blocked = budget.reserve_call("replicant", band=3, now=almost_24h)
    assert blocked.allowed is False
    assert blocked.reason == REASON_DAILY_TOTAL_EXHAUSTED

    # Exactly 24h later, the t0 calls roll out of the rolling 24h window.
    at_24h = t0 + timedelta(hours=24)
    allowed = budget.reserve_call("replicant", band=3, now=at_24h)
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
        res = budget.reserve_call(use, band=2, now=daytime)
        assert res.allowed is True

    # 16th call in the same Denver daytime hour is refused across all uses.
    blocked = budget.reserve_call("replicant", band=2, now=daytime + timedelta(minutes=59))
    assert blocked.allowed is False
    assert blocked.reason == REASON_DAYTIME_HOURLY_EXHAUSTED
    assert blocked.snapshot.hourly_used_1h == 15
    assert blocked.snapshot.hourly_remaining_1h == 0

    # Once 1 hour rolls past, the daytime hour opens again.
    next_hour = daytime + timedelta(hours=1)
    reopened = budget.reserve_call("replicant", band=2, now=next_hour)
    assert reopened.allowed is True
    assert reopened.snapshot.hourly_used_1h == 1
    assert reopened.snapshot.hourly_remaining_1h == 14

    # At 19:00 Denver (night), more than 15 calls in one hour are allowed.
    night = _denver(2026, 12, 20, 19, 0)
    for _ in range(30):
        res = budget.reserve_call("replicant", band=2, now=night)
        assert res.allowed is True
    assert budget.snapshot(night).is_daytime_denver is False
    assert budget.snapshot(night).hourly_remaining_1h is None


# --- Reserve, consume, refund, and planned investigation batch --------------------------------------------------------


def test_refund_releases_24h_share_band_and_hourly_quota_while_consumed_stays_counted() -> None:
    budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=120))
    daytime = _denver(2026, 12, 20, 14, 0)

    # Fill the daytime hourly cap with 14 replicant calls + 1 explorer call.
    for _ in range(14):
        assert budget.reserve_call("replicant", band=2, now=daytime).allowed is True
    exp = budget.reserve_call("explorer", band=2, now=daytime)
    assert exp.allowed is True and exp.call_id is not None

    # Hour is now full.
    assert budget.reserve_call("replicant", band=2, now=daytime).reason == REASON_DAYTIME_HOURLY_EXHAUSTED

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
    new_call = budget.reserve_call("explorer", band=2, now=daytime + timedelta(seconds=15))
    assert new_call.allowed is True and new_call.call_id is not None
    assert budget.mark_consumed(new_call.call_id, daytime + timedelta(seconds=16)) is True
    assert budget.refund_call(new_call.call_id, daytime + timedelta(seconds=17), reason="model_error") is False
    assert budget.snapshot(daytime + timedelta(seconds=18)).total_used_24h == 15


def test_planned_investigation_reserves_24h_up_front_and_claims_hourly_one_call_at_a_time() -> None:
    budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=120))
    daytime = _denver(2026, 12, 20, 11, 0)

    # 13 calls already used in the current daytime hour.
    for _ in range(13):
        assert budget.reserve_call("replicant", band=2, now=daytime).allowed is True

    # Investigation reserves 10 planned calls in band 3 up front against 24h/band/share (does not take hourly slots yet).
    plan = budget.reserve_planned_calls(
        "investigation", band=3, count=10, now=daytime, caller_ref="work-inv-1"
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
            caller_ref="inv-hold-batch",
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
    def __init__(self, row: Any = None) -> None:
        self._row = row

    def fetchone(self) -> Any:
        return self._row


class _FakePostgresConn:
    """In-memory psycopg-compatible fake that executes the exact SQL constants of PostgresCallBudget."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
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
                if r["status"] != "refunded" and day_cutoff < r["reserved_at"] <= now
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
            }
            return _FakeCursor(None)
        if sql == SELECT_EVENT_FOR_CLAIM_SQL:
            r = self.rows.get(p["call_id"])
            if r is None:
                return _FakeCursor(None)
            return _FakeCursor(
                {"call_id": r["call_id"], "status": r["status"], "hourly_claimed_at": r["hourly_claimed_at"]}
            )
        if sql == STAMP_HOURLY_CLAIM_SQL:
            r = self.rows.get(p["call_id"])
            if r and r["status"] == "reserved" and r["hourly_claimed_at"] is None:
                r["hourly_claimed_at"] = p["now"]
            return _FakeCursor(None)
        if sql == MARK_CONSUMED_SQL:
            r = self.rows.get(p["call_id"])
            if r and r["status"] == "reserved":
                r["status"] = "consumed"
                r["consumed_at"] = p["now"]
                if r["hourly_claimed_at"] is None:
                    r["hourly_claimed_at"] = p["now"]
                return _FakeCursor({"call_id": r["call_id"]})
            return _FakeCursor(None)
        if sql == REFUND_CALL_SQL:
            r = self.rows.get(p["call_id"])
            if r and r["status"] == "reserved":
                r["status"] = "refunded"
                r["refunded_at"] = p["now"]
                r["refund_reason"] = p["reason"]
                return _FakeCursor({"call_id": r["call_id"]})
            return _FakeCursor(None)
        raise AssertionError(f"unexpected SQL: {sql}")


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
        caller_ref="inv-pg-1",
        gpu_lease_id="lease-pg-1",
    )
    assert batch.allowed is True
    assert len(batch.call_ids) == 10
    assert CALL_BUDGET_LOCK_KEY in conn.locks_taken
    assert batch.snapshot.total_used_24h == 10
    assert batch.snapshot.hourly_used_1h == 0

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

    # Missing & non-reserved hourly claims return clear reasons.
    missing = store.claim_hourly_slot("does-not-exist", daytime + timedelta(seconds=30))
    assert missing.allowed is False and missing.reason == REASON_CALL_NOT_FOUND
    consumed_claim = store.claim_hourly_slot(batch.call_ids[0], daytime + timedelta(seconds=30))
    assert consumed_claim.allowed is False and consumed_claim.reason == REASON_CALL_NOT_RESERVED

    # Immediate reserve_call records gpu_lease_id and takes advisory lock.
    single = store.reserve_call("replicant", band=2, now=daytime + timedelta(seconds=35), gpu_lease_id="lease-pg-2")
    assert single.allowed is True and single.call_id is not None
    assert conn.rows[single.call_id]["gpu_lease_id"] == "lease-pg-2"


# --- SQL migration, orion_scope view, and grant contract checks -------------------------------------------------------


def test_sql_migration_is_additive_idempotent_and_passes_drift_gate() -> None:
    mig_path = REPO / "services/orion-sql-db/manual_migration_model_call_budget_v1.sql"
    sql = mig_path.read_text(encoding="utf-8")

    # Passes auto-apply additive-only check (no GRANT / VIEW / DROP / ALTER).
    assert drift.auto_apply_refusals(sql, set()) == []
    rb = drift.parse_required_by(sql)
    assert rb is not None and rb.errors == [] and rb.services == ()
    assert "CREATE TABLE IF NOT EXISTS model_call_budget_event" in sql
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
        assert col in sql
    assert "GRANT " not in sql
    assert "CREATE OR REPLACE VIEW" not in sql


def test_orion_readonly_view_and_durable_runs_grant_sql_shape() -> None:
    ro_path = REPO / "scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql"
    ro_sql = ro_path.read_text(encoding="utf-8")
    assert "REVOKE ALL ON public.model_call_budget_event FROM orion_readonly;" in ro_sql
    assert "CREATE OR REPLACE VIEW orion_scope.model_call_budget_event AS" in ro_sql
    assert "CREATE OR REPLACE VIEW orion_scope.model_call_budget_status AS" in ro_sql
    assert "GRANT SELECT ON orion_scope.model_call_budget_event TO orion_readonly;" in ro_sql
    assert "GRANT SELECT ON orion_scope.model_call_budget_status TO orion_readonly;" in ro_sql
    for expected_token in ("600::integer", "120::integer", "100::integer", "250::integer", "150::integer", "15::integer", "America/Denver"):
        assert expected_token in ro_sql

    dr_path = REPO / "scripts/sql/2026-12-20_grant_orion_durable_runs_model_call_budget.sql"
    dr_sql = dr_path.read_text(encoding="utf-8")
    assert "GRANT SELECT, INSERT, UPDATE ON public.model_call_budget_event TO orion_durable_runs;" in dr_sql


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
    from orion.exploration.call_budget import gateway_outcome_reached_model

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

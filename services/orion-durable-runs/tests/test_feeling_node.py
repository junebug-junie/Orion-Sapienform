"""Feeling Patch 1 shadow runtime tests in orion-durable-runs.

Covers:
1. Graph wiring (feeling node after self_monitor, before chronicle) and CARRIED_KEYS midnight carry.
2. Live arousal read exclusively via orion/regulation/arousal_read.py + arousal_view.py (no duplicate
   age gate, no DB fallback when stale/missing/failed), and evidence ref ``arousal_transition:<since>:<level>``
   opening against the exact ``event_id`` written by ``regulation_store.transition_row``.
3. Stored freshness audit (Orion Round 3 Q3): ``arousal_age_sec`` (None when stale/missing/failed) and
   ``arousal_read_failures_today`` (local-day count, reset at local midnight) stamped on every
   ``FeelingFrameV1`` and every persisted ``feeling_transition`` row in ``temporal_self_event``.
4. Env-configurable ``FeelingNewsConfig`` thresholds, Redis caching, failure isolation, and timeout safety.
5. Restart safety: warm checkpoint restart AND cold restart seeded from persisted ``feeling_transition`` rows.
6. ``GET /feeling/state`` route behavior and zero quadrant ``region`` words on every surface.
7. Patch 1 shadow non-goals: ``feeling_transition`` excluded from ``GET /temporal-self/now`` and Prime catch-up.
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, get_args
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("langgraph")

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from app import feeling_store, regulation_store  # noqa: E402
from app.temporal_self_driver import CARRIED_KEYS, TemporalSelfDriver  # noqa: E402
from app.temporal_self_graph import NODES, TemporalSelfDeps  # noqa: E402
from orion.feeling.baselines import NeedSnapshot  # noqa: E402
from orion.feeling.evidence import BodyConstraintsInput  # noqa: E402
from orion.feeling.news import FeelingNewsConfig  # noqa: E402
from orion.schemas.feeling import (  # noqa: E402
    FEELING_STATE_REDIS_KEY,
    FeelingFrameV1,
    FeelingTransitionV1,
    QuadrantRegion,
    parse_feeling_frame,
)
from orion.schemas.regulation import (  # noqa: E402
    REGULATION_STATE_REDIS_KEY,
    ArousalInputsV1,
    ArousalReadingV1,
    RegulationStateV1,
    regulation_state_redis_json,
)
from orion.temporal_self import catchup as temporal_catchup  # noqa: E402
from orion.temporal_self import sources as temporal_sources  # noqa: E402

T0 = datetime(2026, 12, 21, 18, 0, tzinfo=timezone.utc)  # 11:00 America/Denver
DENVER = ZoneInfo("America/Denver")
BANNED_QUADRANT_WORDS = set(get_args(QuadrantRegion)) - {"mixed", "unknown"}


class _FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.fail_get = False
        self.fail_set = False

    async def get(self, key: str) -> Optional[str]:
        if self.fail_get:
            raise ConnectionError("redis get failed")
        return self.store.get(key)

    async def setex(self, key: str, ttl: int, val: str) -> None:
        if self.fail_set:
            raise ConnectionError("redis setex failed")
        self.store[key] = val
        self.ttls[key] = ttl


class _FakeBus:
    def __init__(self, redis: _FakeRedis) -> None:
        self.redis = redis


def _reg_json(
    *,
    generated_at: datetime,
    level: str = "idle",
    since: Optional[datetime] = None,
    reasons: Optional[list[str]] = None,
) -> str:
    since_dt = since or (generated_at - timedelta(minutes=20))
    reading = ArousalReadingV1(
        arousal_level=level,  # type: ignore[arg-type]
        since=since_dt,
        observed_at=generated_at,
        reasons=reasons or (["no_juniper_turn_45m"] if level == "idle" else ["cabinet_hot"]),
    )
    return regulation_state_redis_json(RegulationStateV1(generated_at=generated_at, arousal=reading))


def _need_history(now: datetime, *, prev_h: float, cur_h: float) -> list[NeedSnapshot]:
    return [
        NeedSnapshot(
            tick_id=f"physiology:{(now - timedelta(minutes=60)).isoformat()}",
            observed_at=now - timedelta(minutes=60),
            deficits={"horizon": prev_h, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0},
        ),
        NeedSnapshot(
            tick_id=f"physiology:{now.isoformat()}",
            observed_at=now,
            deficits={"horizon": cur_h, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0},
        ),
    ]


class _FeelingWorld:
    """Controllable in-memory world for the temporal_self.update feeling shadow node."""

    def __init__(self) -> None:
        self.now = T0
        self.redis = _FakeRedis()
        self.bus = _FakeBus(self.redis)
        self.arousal_enabled = True
        self.prev_horizon = 0.0
        self.cur_horizon = 0.0
        self.include_needs = True
        self.include_body = True
        self.projected_frames: list[FeelingFrameV1] = []
        self.persisted_rows: list[dict[str, Any]] = []
        self.arousal_rows_by_id: dict[str, dict[str, Any]] = {}
        self.fail_project_feeling = False
        self.fail_record_feeling = False
        self.read_delay_sec = 0.0
        self.read_error: Optional[Exception] = None
        self.auto_refresh_arousal = True
        self.seed_calls = 0

    async def read_reg_inputs(self, now, prev, last_turn_at):
        return ArousalInputsV1(
            observed_at=now,
            juniper_turn_read_ok=True,
            minutes_since_juniper_turn=300.0,
            cabinet_read_ok=True,
            cabinet_thermal_state="normal",
            gpu_state_age_sec=2.0,
            gpu_queue_depth=0,
            gpu_queue_sustained_sec=0.0,
        )

    async def read_drives(self, now):
        return [], []

    async def project_reg(self, model: RegulationStateV1):
        if self.auto_refresh_arousal:
            await self.redis.setex(REGULATION_STATE_REDIS_KEY, 360, regulation_state_redis_json(model))

    async def record_reg_transition(self, prev, new: ArousalReadingV1, day_id: str) -> bool:
        row = regulation_store.transition_row(prev, new, day_id)
        self.arousal_rows_by_id[row["event_id"]] = row
        return True

    async def read_feeling_inputs(self, now: datetime) -> feeling_store.FeelingInputsBundle:
        if self.read_delay_sec > 0:
            await asyncio.sleep(self.read_delay_sec)
        if self.read_error is not None:
            raise self.read_error
        arousal, view, read_failed, ar_warnings = await feeling_store.read_live_arousal(
            self.bus,
            now,
            enabled=self.arousal_enabled,
            max_age_sec=360.0,
        )
        snaps = _need_history(now, prev_h=self.prev_horizon, cur_h=self.cur_horizon) if self.include_needs else []
        body = (
            BodyConstraintsInput(
                tick_id=f"physiology:{now.isoformat()}",
                observed_at=now - timedelta(seconds=10),
                readable_lane_count=6,
            )
            if self.include_body
            else None
        )
        return feeling_store.FeelingInputsBundle(
            need_history=snaps,
            body_constraints=body,
            relief_rules=[],
            act_outcomes=[],
            turn_changes=[],
            faculty_changes=[],
            arousal=arousal,
            arousal_view=view,
            arousal_read_failed=read_failed,
            warnings=ar_warnings,
        )

    async def project_feeling(self, frame: FeelingFrameV1) -> None:
        if self.fail_project_feeling:
            raise ConnectionError("redis down")
        await self.redis.setex(FEELING_STATE_REDIS_KEY, 360, frame.model_dump_json())
        self.projected_frames.append(frame)

    async def record_feeling_transition(self, tx: FeelingTransitionV1) -> bool:
        if self.fail_record_feeling:
            return False
        self.persisted_rows.append(feeling_store.transition_row(tx, DENVER))
        return True

    async def load_feeling_seed(self, now: datetime) -> list[FeelingTransitionV1]:
        self.seed_calls += 1
        return [FeelingTransitionV1.model_validate_json(r["payload"]) for r in self.persisted_rows]

    def deps(self, **kw: Any) -> TemporalSelfDeps:
        base: dict[str, Any] = dict(
            read_inputs=self.read_reg_inputs,
            read_drives=self.read_drives,
            project=self.project_reg,
            record_transition=self.record_reg_transition,
            now=lambda: self.now,
            arousal_enabled=self.arousal_enabled,
            read_feeling_inputs=self.read_feeling_inputs,
            project_feeling=self.project_feeling,
            record_feeling_transition=self.record_feeling_transition,
            load_feeling_seed=self.load_feeling_seed,
            feeling_tz_name="America/Denver",
        )
        base.update(kw)
        return TemporalSelfDeps(**base)


def _driver(world: _FeelingWorld, saver: Any = None, **kw: Any) -> TemporalSelfDriver:
    return TemporalSelfDriver(
        checkpointer=saver or InMemorySaver(),
        deps=world.deps(**kw),
        timezone_name="America/Denver",
        tick_sec=120.0,
    )


def _tick(driver: TemporalSelfDriver) -> dict[str, Any]:
    return asyncio.run(driver.step({"event_id": f"tick:{driver._deps.now().isoformat()}", "kind": "tick"}))


# --- 1. Graph wiring & midnight carry -----------------------------------------------------------


def test_feeling_node_placement_and_carried_keys():
    assert NODES.index("self_monitor") < NODES.index("feeling") < NODES.index("chronicle")
    assert {"feeling_news", "feeling_arousal_failures"} <= set(CARRIED_KEYS)
    assert "feeling_rollup" not in CARRIED_KEYS  # Postgres holds authoritative daily rollup via atomic delta upsert


# --- 2. Canonical arousal reader, ref opening, and stale -> unknown (no DB fallback) ------------


def test_live_arousal_evidence_ref_opens_regulation_transition_row():
    """The embodied evidence ref ``arousal_transition:<since>:<level>`` built from canonical
    ``arousal_read`` + ``arousal_view`` must match ``regulation_store.transition_row``'s
    ``event_id`` byte-for-byte so it opens directly in ``temporal_self_event``."""
    w = _FeelingWorld()
    d = _driver(w)
    _tick(d)

    assert len(w.projected_frames) == 1
    frame = w.projected_frames[-1]
    emb_items = [it for it in frame.evidence if it.family == "embodied" and it.source_table == "temporal_self_event"]
    assert len(emb_items) == 1
    ref = emb_items[0].source_ref
    assert ref == f"arousal_transition:{T0.isoformat()}:idle"
    # Opens the exact row regulate wrote to temporal_self_event!
    assert ref in w.arousal_rows_by_id
    opened = w.arousal_rows_by_id[ref]
    assert opened["label"] == "idle"
    assert frame.arousal_age_sec is not None and frame.arousal_age_sec == pytest.approx(0.0, abs=0.2)
    assert frame.arousal_read_failures_today == 0


def test_stale_missing_and_failed_redis_arousal_read_unknown_with_no_db_fallback():
    """Stale/missing/failed Redis arousal must read unknown with arousal_age_sec=None and
    increment arousal_read_failures_today; never fall back to a DB arousal_transition row."""
    w = _FeelingWorld()
    w.auto_refresh_arousal = False
    w.include_needs = False
    w.include_body = False
    # Seed a DB row that a forbidden fallback would have found — prove it is NOT used.
    stale_reading = ArousalReadingV1(
        arousal_level="idle",
        since=T0 - timedelta(hours=2),
        observed_at=T0 - timedelta(minutes=10),
        reasons=["no_juniper_turn_45m"],
    )
    row = regulation_store.transition_row(None, stale_reading, "2026-12-21")
    w.arousal_rows_by_id[row["event_id"]] = row

    # 1. Stale Redis value (400 s > 360 s max_age_sec).
    w.redis.store[REGULATION_STATE_REDIS_KEY] = _reg_json(
        generated_at=T0 - timedelta(seconds=400),
        level="idle",
        since=T0 - timedelta(hours=2),
    )
    d = _driver(w)
    _tick(d)
    f1 = w.projected_frames[-1]
    assert f1.readout.status == "unknown"
    assert f1.readout.valence is None and f1.readout.activation is None
    assert f1.arousal_age_sec is None
    assert f1.arousal_read_failures_today == 1
    assert "arousal_view:stale" in f1.warnings
    assert "arousal_unknown" in f1.warnings

    # 2. Missing Redis value (expired).
    w.redis.store.clear()
    w.now += timedelta(seconds=120)
    _tick(d)
    f2 = w.projected_frames[-1]
    assert f2.readout.status == "unknown"
    assert f2.arousal_age_sec is None
    assert f2.arousal_read_failures_today == 2
    assert "arousal_view:absent" in f2.warnings

    # 3. Redis connection error.
    w.redis.fail_get = True
    w.now += timedelta(seconds=120)
    _tick(d)
    f3 = w.projected_frames[-1]
    assert f3.readout.status == "unknown"
    assert f3.arousal_age_sec is None
    assert f3.arousal_read_failures_today == 3
    assert "arousal_view:read_failed" in f3.warnings

    # 4. Fresh Redis recovers -> arousal_age_sec stamped, failure counter preserved for the day.
    w.redis.fail_get = False
    w.redis.store[REGULATION_STATE_REDIS_KEY] = _reg_json(
        generated_at=w.now - timedelta(seconds=42),
        level="engaged",
        since=w.now - timedelta(minutes=5),
        reasons=["juniper_turn_recent"],
    )
    w.now += timedelta(seconds=120)
    _tick(d)
    f4 = w.projected_frames[-1]
    assert f4.readout.status == "partial"  # embodied known, needs excluded in this test
    assert f4.arousal_age_sec == pytest.approx(162.0, abs=0.2)
    assert f4.arousal_read_failures_today == 3


def test_arousal_disabled_does_not_count_as_read_failure():
    w = _FeelingWorld()
    w.arousal_enabled = False
    d = _driver(w)
    _tick(d)
    f = w.projected_frames[-1]
    assert f.arousal_age_sec is None
    assert f.arousal_read_failures_today == 0
    assert "arousal_view:disabled" in f.warnings


# --- 3. Freshness audit stamped on durable feeling_transition + midnight reset ------------------


def test_feeling_transition_persists_freshness_audit_and_round_trips_through_source_adapter():
    w = _FeelingWorld()
    w.auto_refresh_arousal = False
    # First tick: one stale arousal read -> failures_today = 1.
    w.redis.store[REGULATION_STATE_REDIS_KEY] = _reg_json(generated_at=T0 - timedelta(seconds=500))
    d = _driver(w)
    _tick(d)
    assert w.projected_frames[-1].arousal_read_failures_today == 1

    # Second tick: fresh arousal (15 s old) + sharp horizon rise -> emits feeling_transition onset!
    w.now += timedelta(seconds=120)
    w.redis.store[REGULATION_STATE_REDIS_KEY] = _reg_json(
        generated_at=w.now - timedelta(seconds=15),
        level="engaged",
        since=w.now - timedelta(minutes=5),
        reasons=["juniper_turn_recent"],
    )
    w.prev_horizon, w.cur_horizon = 0.05, 0.70
    out = _tick(d)
    assert out["feeling"]["transition_kind"] == "onset"
    assert isinstance(out["feeling"]["elapsed_ms"], float) and out["feeling"]["elapsed_ms"] >= 0.0
    assert len(w.persisted_rows) == 1

    row = w.persisted_rows[0]
    payload = json.loads(row["payload"])
    assert payload["arousal_age_sec"] == pytest.approx(15.0, abs=0.2)
    assert payload["arousal_read_failures_today"] == 1
    assert payload["domain_statuses"]["homeostatic_velocity"] == "known"
    assert payload["domain_statuses"]["embodied"] == "known"
    assert payload["domain_statuses"]["relational"] == "no_recent_event"
    expected_arousal_ref = f"arousal_transition:{(w.now - timedelta(minutes=5)).isoformat()}:engaged"
    assert expected_arousal_ref in row["related_refs"]
    assert "region" not in payload
    assert not [bw for bw in BANNED_QUADRANT_WORDS if bw in row["payload"].lower()]

    # Round-trip through orion/temporal_self/sources.py adapter (used by chronicle).
    ev = temporal_sources.feeling_transition(
        {"event_id": row["event_id"], "occurred_at": row["occurred_at"], "payload_json": row["payload"]},
        tz_name="America/Denver",
    )
    assert ev is not None
    assert ev.source_kind == "feeling_transition"
    assert ev.source_table == "feeling"
    assert ev.verdict == "onset"
    assert expected_arousal_ref in ev.related_refs
    assert ev.payload["domain_statuses"]["relational"] == "no_recent_event"
    assert ev.payload["arousal_age_sec"] == pytest.approx(15.0, abs=0.2)
    assert ev.payload["arousal_read_failures_today"] == 1
    assert "region" not in ev.payload


def test_local_midnight_resets_arousal_read_failures_today_and_carries_news_state():
    w = _FeelingWorld()
    w.auto_refresh_arousal = False
    w.now = datetime(2026, 12, 22, 6, 58, tzinfo=timezone.utc)  # 23:58 Denver on 2026-12-21
    w.redis.store[REGULATION_STATE_REDIS_KEY] = _reg_json(generated_at=w.now - timedelta(seconds=500))
    d = _driver(w)
    _tick(d)
    assert w.projected_frames[-1].arousal_read_failures_today == 1

    # Cross Denver midnight (00:02 on 2026-12-22) with fresh arousal -> counter resets to 0.
    w.now += timedelta(minutes=4)
    w.redis.store[REGULATION_STATE_REDIS_KEY] = _reg_json(generated_at=w.now - timedelta(seconds=10))
    _tick(d)
    assert w.projected_frames[-1].arousal_read_failures_today == 0


# --- 4. Restart safety (warm checkpoint & cold Postgres seed) + write failure retry -------------


def test_warm_and_cold_restarts_emit_no_duplicate_transitions_and_recover_failure_count():
    w = _FeelingWorld()
    w.auto_refresh_arousal = False
    saver = InMemorySaver()

    # Step 1: stale arousal -> failures_today = 1.
    w.redis.store[REGULATION_STATE_REDIS_KEY] = _reg_json(generated_at=T0 - timedelta(seconds=500))
    d1 = _driver(w, saver)
    _tick(d1)

    # Step 2: fresh arousal + salient horizon rise -> emits onset (events_today=1, failures_today=1).
    w.now += timedelta(seconds=120)
    w.redis.store[REGULATION_STATE_REDIS_KEY] = _reg_json(generated_at=w.now - timedelta(seconds=10))
    w.prev_horizon, w.cur_horizon = 0.05, 0.70
    _tick(d1)
    assert len(w.persisted_rows) == 1

    # Warm restart: new driver on SAME saver checkpoint -> no duplicate onset, failures_today stays 1.
    w.now += timedelta(seconds=120)
    w.redis.store[REGULATION_STATE_REDIS_KEY] = _reg_json(generated_at=w.now - timedelta(seconds=10))
    d2 = _driver(w, saver)
    _tick(d2)
    assert len(w.persisted_rows) == 1
    assert w.projected_frames[-1].arousal_read_failures_today == 1

    # Cold restart: new driver on EMPTY saver (checkpoint wiped) -> seeds from persisted Postgres rows!
    w.now += timedelta(seconds=120)
    w.redis.store[REGULATION_STATE_REDIS_KEY] = _reg_json(generated_at=w.now - timedelta(seconds=10))
    d3 = _driver(w, InMemorySaver())
    _tick(d3)
    assert w.seed_calls >= 1
    assert len(w.persisted_rows) == 1  # episode already open from seed -> zero duplicate onset
    assert w.projected_frames[-1].arousal_read_failures_today == 1


def test_transition_write_failure_retries_on_next_tick_and_redis_failure_keeps_db_write():
    w = _FeelingWorld()
    w.prev_horizon, w.cur_horizon = 0.05, 0.70
    w.fail_record_feeling = True
    d = _driver(w)
    out1 = _tick(d)
    assert "feeling_transition_write_failed" in out1["warnings"]
    assert w.persisted_rows == []
    assert out1["feeling"]["events_today"] == 0

    # Next tick: DB recovers, Redis fails -> transition persists, Redis warning logged.
    w.now += timedelta(seconds=120)
    w.fail_record_feeling = False
    w.fail_project_feeling = True
    out2 = _tick(d)
    assert "feeling_project_failed" in out2["warnings"]
    assert len(w.persisted_rows) == 1
    assert out2["feeling"]["transition_kind"] == "onset"


def test_env_configurable_news_thresholds_and_failure_isolation():
    w = _FeelingWorld()
    w.prev_horizon, w.cur_horizon = 0.05, 0.70
    # Very high salient_valence=0.95 prevents onset on a ~0.55 valence drop.
    strict_cfg = FeelingNewsConfig(salient_valence=0.95, salient_activation=0.95)
    d = _driver(w, feeling_news_config=strict_cfg)
    _tick(d)
    assert w.persisted_rows == []

    # Timeout / error in feeling node never breaks regulate.
    w.now += timedelta(seconds=120)
    w.read_delay_sec = 0.5
    out = _tick(_driver(w, feeling_timeout_sec=0.05))
    assert "feeling_failed" in out["warnings"]
    assert out["feeling"]["error"].startswith("timeout")
    assert out["regulation"]["arousal"]["arousal_level"] == "idle"
    # The timeout hit during the input read, before any rollup upsert started.
    async def never_reached(_delta: feeling_store.FeelingDailyRollup) -> int:
        raise AssertionError("rollup upsert must not start before the read finishes")

    out = _tick(_driver(w, feeling_timeout_sec=0.05, record_feeling_rollup=never_reached))
    assert out["feeling"]["rollup_written"] is False
    assert "feeling_rollup_write_not_attempted" in out["feeling"]["store_warnings"]
    assert "feeling_rollup_write_failed" not in out["feeling"]["store_warnings"]


def test_timeout_during_slow_rollup_write_still_reports_the_store_failure():
    """Orion PR #5639 r3 Q2: a slow (not refusing) Postgres can hold the rollup upsert past
    feeling_timeout_sec. The timeout return must still say the rollup did not commit."""
    w = _FeelingWorld()

    async def slow_record(_delta: feeling_store.FeelingDailyRollup) -> int:
        await asyncio.sleep(0.5)
        return 1

    out = _tick(_driver(w, InMemorySaver(), record_feeling_rollup=slow_record, feeling_timeout_sec=0.05))
    assert out["feeling"]["error"].startswith("timeout")
    assert out["feeling"]["rollup_written"] is False
    assert "feeling_rollup_write_failed" in out["feeling"]["store_warnings"]
    assert "feeling_rollup_write_failed" in out["warnings"]
    assert out["regulation"]["arousal"]["arousal_level"] == "idle"

    # Issue #5646: a timeout that cancels the rollup write must still leave the day's marker.
    marked: list[tuple[str, str]] = []

    async def mark(day_id: str, error_class: str) -> bool:
        marked.append((day_id, error_class))
        return True

    w3 = _FeelingWorld()
    out_mark = _tick(_driver(
        w3, InMemorySaver(),
        record_feeling_rollup=slow_record,
        record_feeling_rollup_lane_failed=mark,
        feeling_timeout_sec=0.05,
    ))
    assert out_mark["feeling"]["error"].startswith("timeout")
    assert marked == [("2026-12-21", "TimeoutError")]

    # A timeout before the rollup write starts must not write the marker.
    marked.clear()
    w4 = _FeelingWorld()
    w4.read_delay_sec = 0.5
    out_early = _tick(_driver(
        w4, InMemorySaver(),
        record_feeling_rollup_lane_failed=mark,
        feeling_timeout_sec=0.05,
    ))
    assert out_early["feeling"]["error"].startswith("timeout")
    assert marked == []

    # A committed rollup write reports rollup_written True and no write warning.
    w2 = _FeelingWorld()

    async def ok_record(_delta: feeling_store.FeelingDailyRollup) -> int:
        return 1

    out_ok = _tick(_driver(w2, InMemorySaver(), record_feeling_rollup=ok_record))
    assert out_ok["feeling"]["rollup_written"] is True
    assert out_ok["feeling"]["store_warnings"] == []

    # No rollup recorder wired: rollup_written is None, not False.
    out_none = _tick(_driver(_FeelingWorld(), InMemorySaver(), record_feeling_rollup=None))
    assert out_none["feeling"]["rollup_written"] is None


def test_shadow_disabled_skips_feeling_node():
    w = _FeelingWorld()
    d = _driver(w, read_feeling_inputs=None)
    out = _tick(d)
    assert out.get("feeling") is None
    assert w.projected_frames == []
    assert w.persisted_rows == []


# --- 5. GET /feeling/state route & Patch 1 shadow non-goals -------------------------------------


def test_feeling_state_route_and_shadow_non_goal_isolation(monkeypatch):
    from fastapi import HTTPException

    monkeypatch.setenv("POSTGRES_URI", "postgresql://test:test@localhost:5432/test")
    import app.main as main_mod

    # Patch 2: feeling_transition is a catch-up beat and is no longer shadow-excluded from the now.
    assert "feeling_transition" not in main_mod.SHADOW_NOW_EXCLUDED_KINDS
    assert "feeling_transition" not in temporal_catchup.EXCLUDED_KINDS
    assert "feeling_transition" in temporal_catchup.EPISODE_KINDS
    assert "feeling_transition" not in temporal_catchup.SENSING_KINDS

    fake_redis = _FakeRedis()
    fake_bus = _FakeBus(fake_redis)
    monkeypatch.setattr(main_mod, "rpc_bus", fake_bus)

    # Disabled -> 503.
    monkeypatch.setattr(main_mod._settings, "feeling_shadow_enabled", False)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(main_mod.feeling_state())
    assert exc.value.status_code == 503

    # Enabled, absent in Redis -> 404.
    monkeypatch.setattr(main_mod._settings, "feeling_shadow_enabled", True)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(main_mod.feeling_state())
    assert exc.value.status_code == 404

    # Malformed Redis payload -> 502.
    fake_redis.store[FEELING_STATE_REDIS_KEY] = "{not-valid-feeling-json"
    with pytest.raises(HTTPException) as exc:
        asyncio.run(main_mod.feeling_state())
    assert exc.value.status_code == 502

    # Valid cached FeelingFrameV1 -> 200, shadow=True, no quadrant region key anywhere.
    w = _FeelingWorld()
    _tick(_driver(w))
    cached_json = w.redis.store[FEELING_STATE_REDIS_KEY]
    assert parse_feeling_frame(cached_json) is not None
    fake_redis.store[FEELING_STATE_REDIS_KEY] = cached_json
    body = asyncio.run(main_mod.feeling_state())
    assert body["ok"] is True and body["known"] is True and body["status"] == "known" and body["shadow"] is False
    assert "region" not in body and "region" not in body["frame"] and "region" not in body["frame"]["readout"]
    assert body["frame"]["arousal_read_failures_today"] == 0
    assert body["frame"]["arousal_age_sec"] is not None
    assert body["daily_rollup"] is None  # no Postgres pool in this test
    assert body["rollup_lane_failed"] is None
    assert body["rollup_lane_failed_unread"] is True  # no pool is unread, not "no marker"
    # Strip evidence item direction="neutral" before scanning for banned quadrant place words.
    cleaned = json.loads(json.dumps(body))
    for it in cleaned["frame"]["evidence"]:
        it.pop("direction", None)
    assert not [bw for bw in BANNED_QUADRANT_WORDS if bw in json.dumps(cleaned).lower()]

    # Partial readout (needs missing, fresh embodied arousal present) -> ok=True, known=True, status="partial".
    w_part = _FeelingWorld()
    w_part.include_needs = False
    _tick(_driver(w_part))
    fake_redis.store[FEELING_STATE_REDIS_KEY] = w_part.redis.store[FEELING_STATE_REDIS_KEY]
    part_body = asyncio.run(main_mod.feeling_state())
    assert part_body["ok"] is True and part_body["known"] is True and part_body["status"] == "partial"
    assert part_body["frame"]["readout"]["valence"] is not None

    # Mixed readout (positive progress + negative strain simultaneously) -> ok=True, known=True, status="mixed".
    from orion.feeling.evidence import ActOutcomeInput

    w_mix = _FeelingWorld()
    w_mix.prev_horizon, w_mix.cur_horizon = 0.85, 0.20  # strong positive homeostatic drop
    orig_read = w_mix.read_feeling_inputs

    async def read_mixed(now: datetime):
        b = await orig_read(now)
        return feeling_store.FeelingInputsBundle(
            need_history=b.need_history,
            body_constraints=b.body_constraints,
            relief_rules=b.relief_rules,
            act_outcomes=[
                ActOutcomeInput(
                    act_id="act-miss-route",
                    actor="hub.promise",
                    signal_id="promise_kept",
                    closed_at=now - timedelta(minutes=5),
                    predicted=0.90,
                    outcome_value=0.0,
                    surprise_nats=2.4,
                )
            ],
            turn_changes=b.turn_changes,
            faculty_changes=b.faculty_changes,
            arousal=b.arousal,
            arousal_view=b.arousal_view,
            arousal_read_failed=b.arousal_read_failed,
            warnings=b.warnings,
        )

    w_mix.read_feeling_inputs = read_mixed  # type: ignore[method-assign]
    _tick(_driver(w_mix))
    fake_redis.store[FEELING_STATE_REDIS_KEY] = w_mix.redis.store[FEELING_STATE_REDIS_KEY]
    mix_body = asyncio.run(main_mod.feeling_state())
    assert mix_body["ok"] is True and mix_body["known"] is True and mix_body["status"] == "mixed"
    assert mix_body["frame"]["readout"]["mixed"] is True

    # Unknown readout frame -> HTTP 200 (diagnostic payload still inspectable) with ok=False, known=False.
    w_unk = _FeelingWorld()
    w_unk.auto_refresh_arousal = False
    w_unk.include_needs = False
    w_unk.include_body = False
    _tick(_driver(w_unk))
    fake_redis.store[FEELING_STATE_REDIS_KEY] = w_unk.redis.store[FEELING_STATE_REDIS_KEY]
    unk_body = asyncio.run(main_mod.feeling_state())
    assert unk_body["ok"] is False and unk_body["known"] is False and unk_body["status"] == "unknown"
    assert unk_body["frame"]["readout"]["valence"] is None
    assert unk_body["frame"]["arousal_read_failures_today"] == 1


# --- 6. feeling_store Postgres loaders & independent failure isolation --------------------------


class _FakePool:
    """Fake psycopg pool routing queries by table name, with per-table failure injection."""

    def __init__(self, rows_by_table: dict[str, list[dict[str, Any]]], fail_tables: set[str] | None = None) -> None:
        self.rows_by_table = rows_by_table
        self.fail_tables = fail_tables or set()
        self.executed: list[str] = []

    def connection(self):
        outer = self

        class _Tx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

        class _Conn:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def transaction(self):
                return _Tx()

            async def execute(self, sql, params=None):
                outer.executed.append(sql)
                low = sql.lower()
                if "set transaction" in low or "set local" in low:
                    rows: list[dict[str, Any]] = []
                elif "insert into temporal_self_event" in low:
                    if "insert_fail" in outer.fail_tables:
                        raise RuntimeError("db write failed")
                    rows = []
                else:
                    matched = None
                    for tbl in (
                        "physiology_state",
                        "physiology_need_relief",
                        "grammar_acts",
                        "chat_history_log",
                        "temporal_self_event",
                    ):
                        if f"from {tbl}" in low:
                            matched = tbl
                            break
                    if matched in outer.fail_tables:
                        raise RuntimeError(f"relation {matched} unavailable")
                    rows = list(outer.rows_by_table.get(matched or "", []))

                class _Cur:
                    async def fetchall(self_inner):
                        return rows

                return _Cur()

        return _Conn()


def test_feeling_store_loaders_and_per_source_failure_isolation():
    phys_rows = [
        {
            "tick_id": "phys:1",
            "generated_at": T0 - timedelta(minutes=60),
            "needs": {"needs": [{"need": "horizon", "deficit": 0.2}, {"need": "surprise", "deficit": 0.0}]},
            "constraints": [{"constraint": "lane:agent", "price": {"bind_state": "slack"}}],
        },
        {
            "tick_id": "phys:2",
            "generated_at": T0 - timedelta(seconds=30),
            "needs": {"needs": [{"need": "horizon", "deficit": 0.65}, {"need": "surprise", "deficit": 0.0}]},
            "constraints": [
                {"constraint": "lane:agent", "price": {"bind_state": "binding"}},
                {"constraint": "lane:diffusion", "price": {"bind_state": "slack"}},
            ],
        },
    ]
    redis = _FakeRedis()
    redis.store[REGULATION_STATE_REDIS_KEY] = _reg_json(generated_at=T0 - timedelta(seconds=10))
    bus = _FakeBus(redis)

    # Inject failures in grammar_acts and chat_history_log only -> other families still succeed!
    pool = _FakePool(
        rows_by_table={"physiology_state": phys_rows, "physiology_need_relief": [], "temporal_self_event": []},
        fail_tables={"grammar_acts", "chat_history_log"},
    )
    bundle = asyncio.run(feeling_store.read_feeling_inputs(pool, bus, T0, arousal_enabled=True, max_arousal_age_sec=360.0))
    assert len(bundle.need_history) == 2
    assert bundle.body_constraints is not None
    assert bundle.body_constraints.binding_lanes == ("lane:agent",)
    assert bundle.body_constraints.readable_lane_count == 2
    assert bundle.act_outcomes is None
    assert bundle.turn_changes is None
    assert bundle.faculty_changes == []
    assert bundle.arousal.level == "idle"
    assert not bundle.arousal_read_failed
    assert "grammar_acts_read_failed" in bundle.warnings
    assert "chat_history_read_failed" in bundle.warnings
    # Never queries arousal_transition from temporal_self_event!
    assert not any("arousal_transition" in sql for sql in pool.executed)


def test_feeling_env_keys_match_across_env_example_compose_and_settings():
    import re
    import yaml
    from app.settings import Settings

    expected_keys = {
        "FEELING_SHADOW_ENABLED",
        "FEELING_REDIS_TTL_SEC",
        "FEELING_NEWS_MIN_GAP_SEC",
        "FEELING_NEWS_MAX_PER_DAY",
        "FEELING_NEWS_RESERVED_FOR_NEWS",
        "FEELING_NEWS_SALIENT_VALENCE",
        "FEELING_NEWS_SALIENT_ACTIVATION",
        "FEELING_NEWS_RECOVERY_HOLD_SEC",
        "FEELING_NEWS_STAGNATION_REMINDER_SEC",
    }
    env_text = (SERVICE_ROOT / ".env_example").read_text(encoding="utf-8")
    env_map = dict(re.findall(r"^([A-Z][A-Z0-9_]*)=(.*)$", env_text, flags=re.MULTILINE))
    assert expected_keys <= set(env_map)

    compose = yaml.safe_load((SERVICE_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    env_list = compose["services"]["durable-runs"]["environment"]
    compose_keys = {item.split("=", 1)[0] for item in env_list if isinstance(item, str) and "=" in item}
    assert expected_keys <= compose_keys

    settings_aliases = {f.alias for f in Settings.model_fields.values() if f.alias}
    assert expected_keys <= settings_aliases


# --- 7. Code-review regression tests (M1-M4, m1-m5) ---------------------------------------------


def test_explorer_skips_feeling_transition_during_patch1_shadow():
    """M1: orion-explorer must not open feeling_transition or surface it onto Prime's agenda."""
    import importlib.util

    path = REPO_ROOT / "services/orion-explorer/app/readers.py"
    spec = importlib.util.spec_from_file_location("orion_explorer_readers_check", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "feeling_transition" not in mod.SKIP_KINDS
    assert "feeling_transition" in mod.CHRONICLE_KINDS


def test_cold_restart_seed_db_failure_fails_closed_and_retries_next_tick():
    """M2: if load_feeling_seed fails (returns None) on cold restart, do NOT poison the checkpoint
    with an empty FeelingNewsState or emit a duplicate onset; retry seeding on the next tick."""
    w = _FeelingWorld()
    w.prev_horizon, w.cur_horizon = 0.05, 0.70

    # Tick 1 on first driver: persists onset with events_today=1.
    d1 = _driver(w, InMemorySaver())
    _tick(d1)
    assert len(w.persisted_rows) == 1

    # Cold restart onto empty saver while Postgres seed read fails (returns None).
    seed_ok = False

    async def flaky_seed(now: datetime):
        w.seed_calls += 1
        if not seed_ok:
            return None
        return [FeelingTransitionV1.model_validate_json(r["payload"]) for r in w.persisted_rows]

    cold_saver = InMemorySaver()
    d2 = _driver(w, cold_saver, load_feeling_seed=flaky_seed)
    w.now += timedelta(seconds=120)
    out_fail = _tick(d2)
    assert "feeling_seed_read_failed" in out_fail["warnings"]
    assert len(w.persisted_rows) == 1  # NO duplicate onset!
    assert out_fail.get("feeling_news") is None  # checkpoint stayed unseeded!
    assert out_fail.get("feeling_arousal_failures") is None

    # Next tick: DB seed recovers -> retries seeding, sees open episode, still NO duplicate onset.
    seed_ok = True
    w.now += timedelta(seconds=120)
    out_ok = _tick(d2)
    assert "feeling_seed_read_failed" not in out_ok.get("warnings", [])
    assert len(w.persisted_rows) == 1
    assert out_ok["feeling"]["events_today"] == 1
    assert out_ok.get("feeling_news") is not None


def test_arousal_event_ref_handles_non_utc_microseconds_skew_and_360s_boundary():
    """m1/m5: non-UTC tzinfo + microseconds match regulation_store.transition_row byte-for-byte,
    small negative clock skew clamps to 0.0, and 360.0 s boundary is accepted by arousal_view alone."""
    since_denver = datetime(2026, 12, 21, 10, 15, 30, 123456, tzinfo=DENVER)
    now = since_denver.astimezone(timezone.utc) + timedelta(minutes=20)
    reading = ArousalReadingV1(
        arousal_level="strained",
        since=since_denver,
        observed_at=now - timedelta(seconds=360),
        reasons=["cabinet_hot"],
    )
    reg_row = regulation_store.transition_row(None, reading, "2026-12-21")
    redis = _FakeRedis()
    redis.store[REGULATION_STATE_REDIS_KEY] = regulation_state_redis_json(
        RegulationStateV1(generated_at=now - timedelta(seconds=360), arousal=reading)
    )
    ar, view, failed, warns = asyncio.run(
        feeling_store.read_live_arousal(_FakeBus(redis), now, enabled=True, max_age_sec=360.0)
    )
    assert not failed and view.known and warns == []
    assert ar.event_id == reg_row["event_id"]

    # Small negative clock skew (-10 s) accepted by arousal_view -> observed_at clamped cleanly to now.
    redis.store[REGULATION_STATE_REDIS_KEY] = regulation_state_redis_json(
        RegulationStateV1(generated_at=now + timedelta(seconds=10), arousal=reading)
    )
    ar_skew, view_skew, failed_skew, _ = asyncio.run(
        feeling_store.read_live_arousal(_FakeBus(redis), now, enabled=True, max_age_sec=360.0)
    )
    assert not failed_skew and view_skew.known
    assert ar_skew.observed_at == now


def test_feeling_store_happy_path_loaders_malformed_row_isolation_and_record_seed():
    """m3/m5: non-empty parsing for all 5 loaders, malformed row isolated to its family,
    and record_transition + load_recent_transitions round-trip."""
    tx = FeelingTransitionV1(
        transition_id="feeling_tx:onset:2026-12-21T18:00:00+00:00",
        kind="onset",
        at=T0,
        valence=-0.42,
        activation=0.65,
        mixed=False,
        events_today=1,
        causes=["need_rising:horizon"],
        evidence_refs=["physiology_state:phys:2"],
        arousal_age_sec=12.5,
        arousal_read_failures_today=2,
        summary="feeling onset: valence=-0.42, activation=0.65 (known; need_rising:horizon)",
    )
    row = feeling_store.transition_row(tx, DENVER)
    rows_by_table = {
        "physiology_state": [
            {
                "tick_id": "phys:2",
                "generated_at": T0 - timedelta(seconds=20),
                "needs": {"needs": [{"need": "horizon", "deficit": 0.5}]},
                "constraints": [{"constraint": "lane:agent", "price": {"bind_state": "slack"}}],
            }
        ],
        "physiology_need_relief": [
            {"family": "durable.intention", "need": "horizon", "r": 0.25, "learned": True, "bh_pass": True, "computed_at": T0 - timedelta(hours=1)}
        ],
        "grammar_acts": [
            {"act_id": "act_1", "actor": "hub.promise", "signal_id": "promise_kept", "closed_at": T0 - timedelta(minutes=5),
             "predicted": 0.5, "outcome_value": 1.0, "outcome_source": "graded", "surprise_nats": 0.7, "surprise_kind": "surprisal"}
        ],
        "chat_history_log": [
            {"correlation_id": "corr-1", "created_at": T0 - timedelta(minutes=10),
             "appraisal": {"shift_kind": "STANCE", "novelty_score": 0.6, "confidence": 0.85, "turn_change_status": "ok"}}
        ],
        "temporal_self_event": [
            {"event_id": "faculty_status_changed:f1", "occurred_at": T0 - timedelta(minutes=15),
             "subject_ref": "faculty:vision", "label": "broken",
             "payload_json": {"faculty": "vision", "from": "reliable", "to": "broken", "keepalive": False}}
        ],
    }
    redis = _FakeRedis()
    redis.store[REGULATION_STATE_REDIS_KEY] = _reg_json(generated_at=T0 - timedelta(seconds=5))
    pool = _FakePool(rows_by_table=rows_by_table)
    bundle = asyncio.run(feeling_store.read_feeling_inputs(pool, _FakeBus(redis), T0))
    assert len(bundle.relief_rules or []) == 1 and bundle.relief_rules[0].learned is True
    assert len(bundle.act_outcomes or []) == 1 and bundle.act_outcomes[0].act_id == "act_1"
    assert len(bundle.turn_changes or []) == 1 and bundle.turn_changes[0].shift_kind == "STANCE"
    assert len(bundle.faculty_changes or []) == 1 and bundle.faculty_changes[0].to_status == "broken"

    # Malformed confidence string in chat_history_log must only mark turns unread, not raise!
    bad_turns_pool = _FakePool(
        rows_by_table={
            **rows_by_table,
            "chat_history_log": [
                {"correlation_id": "bad-1", "created_at": T0, "appraisal": {"confidence": "not-a-float"}}
            ],
        }
    )
    bad_bundle = asyncio.run(feeling_store.read_feeling_inputs(bad_turns_pool, _FakeBus(redis), T0))
    assert bad_bundle.turn_changes is None
    assert "chat_history_read_failed" in bad_bundle.warnings
    assert len(bad_bundle.act_outcomes or []) == 1

    # record_transition + load_recent_transitions happy path & DB error -> None.
    assert asyncio.run(feeling_store.record_transition(pool, row)) is True
    fail_write_pool = _FakePool(rows_by_table={}, fail_tables={"insert_fail"})
    assert asyncio.run(feeling_store.record_transition(fail_write_pool, row)) is False

    seed_pool = _FakePool(rows_by_table={"temporal_self_event": [{"payload_json": row["payload"]}]})
    loaded = asyncio.run(feeling_store.load_recent_transitions(seed_pool, T0))
    assert loaded is not None and len(loaded) == 1 and loaded[0].transition_id == tx.transition_id

    fail_seed_pool = _FakePool(rows_by_table={}, fail_tables={"temporal_self_event"})
    assert asyncio.run(feeling_store.load_recent_transitions(fail_seed_pool, T0)) is None


def test_feeling_state_route_503_on_no_bus_and_redis_error(monkeypatch):
    from fastapi import HTTPException

    monkeypatch.setenv("POSTGRES_URI", "postgresql://test:test@localhost:5432/test")
    import app.main as main_mod

    monkeypatch.setattr(main_mod._settings, "feeling_shadow_enabled", True)
    monkeypatch.setattr(main_mod, "rpc_bus", None)
    with pytest.raises(HTTPException) as exc1:
        asyncio.run(main_mod.feeling_state())
    assert exc1.value.status_code == 503

    bad_redis = _FakeRedis()
    bad_redis.fail_get = True
    monkeypatch.setattr(main_mod, "rpc_bus", _FakeBus(bad_redis))
    with pytest.raises(HTTPException) as exc2:
        asyncio.run(main_mod.feeling_state())
    assert exc2.value.status_code == 503


# --- 8. Orion PR #5635 Round 1 review regression tests (Q5, Q6, Q10) ----------------------------


def test_cold_restart_seed_walks_back_to_last_recovered_past_48h():
    """Q5: a chronic episode that opened 72 h ago (>48 h) must remain in_episode=True on cold
    restart instead of re-firing onset and resetting the stagnation clock."""
    w = _FeelingWorld()
    onset_at = T0 - timedelta(hours=72)
    old_onset = FeelingTransitionV1(
        transition_id=f"feeling_tx:onset:{onset_at.isoformat()}",
        kind="onset",
        at=onset_at,
        valence=-0.45,
        activation=0.55,
        mixed=False,
        events_today=1,
        causes=["need_rising:horizon"],
        evidence_refs=["physiology_state:phys:old"],
        arousal_age_sec=10.0,
        arousal_read_failures_today=0,
        summary="feeling onset: valence=-0.45, activation=0.55 (known; need_rising:horizon)",
    )
    w.persisted_rows.append(feeling_store.transition_row(old_onset, DENVER))
    # Verify SQL query walks back to last recovered bounded by 30 d retention (both CTE and outer).
    cte_part = feeling_store.RECENT_FEELING_TRANSITIONS_SQL.split("SELECT payload_json")[0]
    assert "verdict = 'recovered'" in cte_part
    assert "occurred_at >= %(max_since)s" in cte_part
    assert "max_since" in feeling_store.RECENT_FEELING_TRANSITIONS_SQL

    # Cold restart at T0 with sustained horizon deficit (not escalated, not calm): must NOT re-fire onset.
    w.prev_horizon, w.cur_horizon = 0.05, 0.70
    d = _driver(w, InMemorySaver())
    out = _tick(d)
    assert w.seed_calls >= 1
    assert out["feeling"]["transition_kind"] != "onset"
    assert not any(json.loads(r["payload"])["kind"] == "onset" and r["occurred_at"] == T0 for r in w.persisted_rows)


def test_commit_window_crash_between_insert_and_checkpoint_emits_no_duplicate():
    """Q6: if tick 1 writes a feeling_transition row to Postgres and crashes before LangGraph
    commits the checkpoint, tick 2 (2 min later on the stale pre-tick-1 checkpoint) must reconcile
    from Postgres and emit zero duplicate transitions."""
    w = _FeelingWorld()
    saver_pre_crash = InMemorySaver()
    # Tick 0 (calm) creates a real checkpoint with prev_news = FeelingNewsState(events_today=0).
    d0 = _driver(w, saver_pre_crash)
    _tick(d0)
    assert w.persisted_rows == []

    # Simulate tick 1 inserting onset directly into Postgres (with arousal_read_failures_today=3),
    # then crashing BEFORE checkpoint commit (so saver_pre_crash still holds Tick 0's prev_news with
    # last_event_at=None, in_episode=False, and failures=0).
    w.now += timedelta(seconds=120)
    w.prev_horizon, w.cur_horizon = 0.05, 0.70
    d_crashed = _driver(w, InMemorySaver())  # separate saver so saver_pre_crash stays stale!
    _tick(d_crashed)
    assert len(w.persisted_rows) == 1
    row_payload = json.loads(w.persisted_rows[0]["payload"])
    assert row_payload["kind"] == "onset"
    row_payload["arousal_read_failures_today"] = 3
    w.persisted_rows[0]["payload"] = json.dumps(row_payload)

    # First, verify fail-closed if reconcile read fails right before insert.
    async def failing_seed(now: datetime):
        return None

    w.now += timedelta(seconds=120)
    d_reconcile_fail = _driver(w, saver_pre_crash, load_feeling_seed=failing_seed)
    out_fail = _tick(d_reconcile_fail)
    assert "feeling_reconcile_read_failed" in out_fail["warnings"]
    assert len(w.persisted_rows) == 1  # did NOT emit duplicate when reconcile DB read failed!

    # Now tick 2 runs on saver_pre_crash (stale checkpoint) with working Postgres reconcile.
    w.now += timedelta(seconds=120)
    d_recover = _driver(w, saver_pre_crash)
    out_ok = _tick(d_recover)
    assert len(w.persisted_rows) == 1  # semantic duplicate suppressed!
    assert out_ok["feeling"]["transition_kind"] is None
    assert out_ok["feeling"]["events_today"] == 1
    assert out_ok["feeling_news"]["in_episode"] is True
    assert out_ok["feeling_news"]["events_today"] == 1
    # Orion PR #5635 r2 Q4: Redis projection must reflect the merged DB failure count on this very tick!
    cached = parse_feeling_frame(w.redis.store[FEELING_STATE_REDIS_KEY])
    assert cached is not None and cached.arousal_read_failures_today == 3
    assert out_ok["feeling"]["arousal_read_failures_today"] == 3


def test_commit_window_reconcile_after_long_outage_emits_legitimate_new_transition():
    """Orion PR #5635 r2 Q3: if a crash between INSERT and checkpoint commit lasts past MIN_GAP
    (e.g. 45 min) and the system recovers into a genuinely new transition (valence_up), post-reconcile
    re-evaluation must catch up to the prior onset and emit the new transition cleanly."""
    w = _FeelingWorld()
    saver_pre_crash = InMemorySaver()
    # Tick 0 (calm) creates a real checkpoint with prev_news = FeelingNewsState(events_today=0).
    _tick(_driver(w, saver_pre_crash))
    assert w.persisted_rows == []

    # Tick 1 inserts onset at T0 + 2 min, then crashes before checkpoint commit.
    w.now += timedelta(seconds=120)
    w.prev_horizon, w.cur_horizon = 0.05, 0.70
    _tick(_driver(w, InMemorySaver()))
    assert len(w.persisted_rows) == 1
    assert json.loads(w.persisted_rows[0]["payload"])["kind"] == "onset"

    # Tick 2 resumes 45 minutes later (> 30 min MIN_GAP) on the stale pre-crash checkpoint while
    # horizon drops sharply (0.80 -> 0.15): stale checkpoint proposes onset, reconcile catches up
    # to the DB onset, and re-evaluation emits a legitimate valence_up (events_today=2)!
    w.now += timedelta(minutes=45)
    w.prev_horizon, w.cur_horizon = 0.80, 0.15
    out = _tick(_driver(w, saver_pre_crash))
    assert len(w.persisted_rows) == 2
    assert [json.loads(r["payload"])["kind"] for r in w.persisted_rows] == ["onset", "valence_up"]
    assert out["feeling"]["transition_kind"] == "valence_up"
    assert out["feeling"]["events_today"] == 2
    assert out["feeling_news"]["in_episode"] is True
    assert out["feeling_news"]["events_today"] == 2


# --- 9. Daily shadow rollup (issue #5636, Orion PR #5635 Round 1 Q3) ----------------------------


def test_daily_rollup_distinguishes_calm_day_from_broken_day_and_survives_cold_restart():
    """Quiet calm day vs broken/unknown day produce distinct Postgres rollup rows via atomic delta
    upsert; cold restart continues counting without zeroing, and midnight rolls over cleanly."""
    rollups_by_day: dict[str, feeling_store.FeelingDailyRollup] = {}

    async def load_rollup(day_id: str):
        return rollups_by_day.get(day_id, feeling_store.empty_daily_rollup(day_id))

    async def record_rollup(delta: feeling_store.FeelingDailyRollup) -> int:
        prev = rollups_by_day.get(delta.day_id, feeling_store.empty_daily_rollup(delta.day_id))
        merged = feeling_store.merge_daily_rollups(prev, delta)
        rollups_by_day[delta.day_id] = merged
        return merged.ticks_evaluated

    # 1. Quiet calm day: 2 ticks evaluated, 0 transitions, relational/capability empty, relief unread.
    w = _FeelingWorld()
    d = _driver(w, InMemorySaver(), load_feeling_rollup=load_rollup, record_feeling_rollup=record_rollup)
    _tick(d)
    w.now += timedelta(seconds=120)
    out2 = _tick(d)
    assert out2["feeling"]["ticks_today"] == 2
    assert w.persisted_rows == []
    r = rollups_by_day["2026-12-21"]
    assert r.ticks_evaluated == 2
    assert r.ticks_known == 2 and r.ticks_unknown == 0
    assert r.transitions_emitted == 0
    assert r.arousal_read_failures_today == 0
    assert r.per_source_known_ticks["homeostatic_velocity"] == 2
    assert r.per_source_known_ticks["embodied"] == 2
    assert r.per_source_empty_ticks["relational"] == 2
    assert r.per_source_unread_ticks["relief"] == 2
    assert "region" not in json.dumps(feeling_store.serialize_daily_rollup(r))

    # 2. Cold restart (empty checkpoint) on the SAME day merges atomically -> ticks_evaluated == 3.
    w.now += timedelta(seconds=120)
    d_cold = _driver(w, InMemorySaver(), load_feeling_rollup=load_rollup, record_feeling_rollup=record_rollup)
    out3 = _tick(d_cold)
    assert out3["feeling"]["ticks_today"] == 3
    assert rollups_by_day["2026-12-21"].ticks_evaluated == 3

    # 3. Broken/unknown ticks on the next Denver day: clearly marked unknown + arousal failures,
    #    and a subsequent cold restart on that zero-transition day restores arousal_read_failures_today!
    w.now = datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc)  # 11:00 Denver on 2026-12-22
    w.auto_refresh_arousal = False
    w.redis.store.clear()
    w.include_needs = False
    w.include_body = False
    _tick(d_cold)
    r_next = rollups_by_day["2026-12-22"]
    assert r_next.ticks_evaluated == 1
    assert r_next.ticks_unknown == 1 and r_next.ticks_known == 0
    assert r_next.arousal_read_failures_today == 1
    assert r_next.per_source_unread_ticks["homeostatic_velocity"] == 1
    assert r_next.per_source_unread_ticks["embodied"] == 1
    assert r_next.transitions_emitted == 0
    # Cold restart on 2026-12-22 restores failures_base=1 from feeling_daily_rollup -> 2nd failure == 2.
    w.now += timedelta(seconds=120)
    out_cold_next = _tick(_driver(w, InMemorySaver(), load_feeling_rollup=load_rollup, record_feeling_rollup=record_rollup))
    assert out_cold_next["feeling"]["arousal_read_failures_today"] == 2
    assert rollups_by_day["2026-12-22"].arousal_read_failures_today == 2
    assert rollups_by_day["2026-12-22"].ticks_evaluated == 2
    # Previous day's counts stayed intact.
    assert rollups_by_day["2026-12-21"].ticks_evaluated == 3


def test_daily_rollup_never_rewinds_on_commit_window_crash_and_counts_seed_failed_arousal_failures():
    """Review M2 & M3: atomic delta upsert never rewinds transitions_emitted on a stale-checkpoint
    reconcile, and a seed_failed tick with arousal_read_failed still increments rollup failures."""
    rollups_by_day: dict[str, feeling_store.FeelingDailyRollup] = {}

    async def load_rollup(day_id: str):
        return rollups_by_day.get(day_id, feeling_store.empty_daily_rollup(day_id))

    async def record_rollup(delta: feeling_store.FeelingDailyRollup) -> int:
        prev = rollups_by_day.get(delta.day_id, feeling_store.empty_daily_rollup(delta.day_id))
        merged = feeling_store.merge_daily_rollups(prev, delta)
        rollups_by_day[delta.day_id] = merged
        return merged.ticks_evaluated

    w = _FeelingWorld()
    saver_pre_crash = InMemorySaver()
    # Tick 0 (calm) commits checkpoint with events_today=0.
    _tick(_driver(w, saver_pre_crash, load_feeling_rollup=load_rollup, record_feeling_rollup=record_rollup))
    assert rollups_by_day["2026-12-21"].ticks_evaluated == 1
    assert rollups_by_day["2026-12-21"].transitions_emitted == 0

    # Tick 1 emits onset and writes rollup (ticks=2, transitions_emitted=1), then crashes before checkpoint commit.
    w.now += timedelta(seconds=120)
    w.prev_horizon, w.cur_horizon = 0.05, 0.70
    _tick(_driver(w, InMemorySaver(), load_feeling_rollup=load_rollup, record_feeling_rollup=record_rollup))
    assert rollups_by_day["2026-12-21"].ticks_evaluated == 2
    assert rollups_by_day["2026-12-21"].transitions_emitted == 1

    # Tick 2 resumes from stale saver_pre_crash -> reconciles onset (no duplicate), atomic rollup adds +1 tick
    # and NEVER rewinds transitions_emitted back to 0!
    w.now += timedelta(seconds=120)
    _tick(_driver(w, saver_pre_crash, load_feeling_rollup=load_rollup, record_feeling_rollup=record_rollup))
    assert rollups_by_day["2026-12-21"].ticks_evaluated == 3
    assert rollups_by_day["2026-12-21"].transitions_emitted == 1

    # Review M3: cold restart where load_feeling_seed fails (seed_failed=True) AND Redis arousal fails ->
    # rollup still records +1 tick and +1 arousal_read_failures_today!
    async def fail_seed(_now: datetime):
        return None

    w.now += timedelta(seconds=120)
    w.auto_refresh_arousal = False
    w.redis.store.clear()
    out_seed_fail = _tick(
        _driver(
            w,
            InMemorySaver(),
            load_feeling_seed=fail_seed,
            load_feeling_rollup=load_rollup,
            record_feeling_rollup=record_rollup,
        )
    )
    assert "feeling_seed_read_failed" in out_seed_fail["warnings"]
    assert rollups_by_day["2026-12-21"].ticks_evaluated == 4
    assert rollups_by_day["2026-12-21"].arousal_read_failures_today == 1


def test_daily_rollup_tracks_suppressions_and_isolates_read_write_exceptions():
    """Review m4 & m7: end-to-end gap/cap suppression deltas and raising load/record callbacks never
    break feeling or regulate."""
    rollups_by_day: dict[str, feeling_store.FeelingDailyRollup] = {}

    async def load_rollup(day_id: str):
        return rollups_by_day.get(day_id, feeling_store.empty_daily_rollup(day_id))

    async def record_rollup(delta: feeling_store.FeelingDailyRollup) -> int:
        prev = rollups_by_day.get(delta.day_id, feeling_store.empty_daily_rollup(delta.day_id))
        merged = feeling_store.merge_daily_rollups(prev, delta)
        rollups_by_day[delta.day_id] = merged
        return merged.ticks_evaluated

    # Gap suppression end-to-end: onset at T0, then sharp valence_up 2 min later (<30 min min_gap) -> suppressed_by_gap=1.
    w = _FeelingWorld()
    w.prev_horizon, w.cur_horizon = 0.05, 0.70
    cfg_tight = FeelingNewsConfig(min_gap=timedelta(minutes=30), max_events_per_day=1, reserved_for_news=0)
    d = _driver(w, InMemorySaver(), feeling_news_config=cfg_tight, load_feeling_rollup=load_rollup, record_feeling_rollup=record_rollup)
    _tick(d)
    assert rollups_by_day["2026-12-21"].transitions_emitted == 1
    w.now += timedelta(minutes=2)
    w.prev_horizon, w.cur_horizon = 0.80, 0.15
    _tick(d)
    assert rollups_by_day["2026-12-21"].suppressed_by_gap == 1
    # After min_gap passes (35 min), daily cap (1) blocks it -> suppressed_by_cap=1.
    w.now += timedelta(minutes=35)
    _tick(d)
    assert rollups_by_day["2026-12-21"].suppressed_by_cap == 1

    # Raising load_feeling_rollup and failing/raising record_feeling_rollup never abort feeling or regulate.
    async def raising_load(_day_id: str):
        raise RuntimeError("boom on load")

    async def raising_record(_delta: feeling_store.FeelingDailyRollup):
        raise RuntimeError("boom on write")

    w2 = _FeelingWorld()
    marked: list[tuple[str, str]] = []

    async def mark(day_id: str, error_class: str) -> bool:
        marked.append((day_id, error_class))
        return True

    out_err = _tick(_driver(
        w2, InMemorySaver(),
        load_feeling_rollup=raising_load,
        record_feeling_rollup=raising_record,
        record_feeling_rollup_lane_failed=mark,
    ))
    assert "feeling_rollup_read_failed" in out_err["warnings"]
    assert "feeling_rollup_write_failed" in out_err["warnings"]
    assert out_err["feeling"]["error"] is None
    assert marked == [("2026-12-21", "RuntimeError")]
    # Orion PR #5639 r2 Q4: store outages reach /health's feeling summary, apart from the
    # appraisal's own frame warnings, and ticks_today is null (not 0) when the write failed.
    assert out_err["feeling"]["store_warnings"] == ["feeling_rollup_read_failed", "feeling_rollup_write_failed"]
    assert out_err["feeling"]["ticks_today"] is None
    assert not any(wn.startswith("feeling_rollup") for wn in w2.projected_frames[-1].warnings)
    assert out_err["regulation"]["arousal"]["arousal_level"] == "idle"


def test_rollup_write_failure_writes_one_marker_for_the_local_day():
    """Issue #5646: a quiet day whose rollup lane failed must leave a Postgres marker."""
    marked: list[tuple[str, str]] = []

    async def fail_record(_delta: feeling_store.FeelingDailyRollup):
        return None

    async def mark(day_id: str, error_class: str) -> bool:
        marked.append((day_id, error_class))
        return True

    w = _FeelingWorld()
    out = _tick(_driver(
        w, InMemorySaver(),
        record_feeling_rollup=fail_record,
        record_feeling_rollup_lane_failed=mark,
    ))
    assert "feeling_rollup_write_failed" in out["feeling"]["store_warnings"]
    assert marked == [("2026-12-21", "rollup_write_failed")]

    marked.clear()
    w.now += timedelta(seconds=120)
    _tick(_driver(
        w, InMemorySaver(),
        record_feeling_rollup=fail_record,
        record_feeling_rollup_lane_failed=mark,
    ))
    assert marked == [("2026-12-21", "rollup_write_failed")]

    marked.clear()

    async def ok_record(_delta: feeling_store.FeelingDailyRollup) -> int:
        return 1

    _tick(_driver(
        _FeelingWorld(), InMemorySaver(),
        record_feeling_rollup=ok_record,
        record_feeling_rollup_lane_failed=mark,
    ))
    assert marked == []


def test_with_no_daily_limit_the_ninth_change_of_a_day_is_stored_and_the_rollup_counts_nothing():
    """FEELING_NOTICED_ENABLED: only the 30-minute gap holds a change back, and "blocked by the limit" is unknown, not 0."""
    deltas: list[feeling_store.FeelingDailyRollup] = []

    async def record_rollup(delta: feeling_store.FeelingDailyRollup) -> int:
        deltas.append(delta)
        return len(deltas)

    synced: list[datetime] = []

    async def sync(now: datetime) -> int:
        synced.append(now)
        return 0

    w = _FeelingWorld()
    d = _driver(w, InMemorySaver(), feeling_news_config=FeelingNewsConfig(max_events_per_day=None),
                record_feeling_rollup=record_rollup, sync_feeling_noticed=sync)
    for i in range(12):
        w.prev_horizon, w.cur_horizon = (0.05, 0.80) if i % 2 == 0 else (0.80, 0.05)
        _tick(d)
        w.now += timedelta(minutes=31)
    assert len(w.persisted_rows) > 8 and len({r["day_id"] for r in w.persisted_rows}) == 1
    assert {x.suppressed_by_cap for x in deltas} == {0} and len(synced) == 12
    assert all(json.loads(r["payload"])["no_daily_limit"] is True for r in w.persisted_rows)


def test_daily_rollup_store_sql_round_trip_and_migration_grant_column_parity():
    """Verify load_daily_rollup + record_daily_rollup SQL execution with real psycopg3 date/datetime
    types, plus exact 1-to-1 column parity and zero blind-arm columns between migration and grant SQL."""
    from datetime import date as py_date
    import re
    from orion.dream.introspect_sql import BLIND_FORBIDDEN_COLUMNS

    w = _FeelingWorld()
    _tick(_driver(w))
    r2 = feeling_store.advance_daily_rollup(
        feeling_store.empty_daily_rollup("2026-12-21"),
        w.projected_frames[-1],
        delta_gap=2,
        delta_cap=1,
        emitted_transition=True,
        elapsed_ms=145.5,
        now=T0,
    )
    assert r2.ticks_evaluated == 1 and r2.suppressed_by_gap == 2 and r2.suppressed_by_cap == 1
    assert r2.transitions_emitted == 1 and r2.last_elapsed_ms == 145.5
    # datetime passed as day_id must be rejected cleanly by deserialize_daily_rollup.
    assert feeling_store.deserialize_daily_rollup({"day_id": T0}) is None

    class _RollupPool:
        def __init__(self, rows: list[dict[str, Any]], fail: bool = False) -> None:
            self.rows = rows
            self.fail = fail
            self.sqls: list[str] = []

        def connection(self):
            outer = self

            class _Tx:
                async def __aenter__(self):
                    return self

                async def __aexit__(self, *a):
                    return False

            class _Conn:
                async def __aenter__(self):
                    return self

                async def __aexit__(self, *a):
                    return False

                def transaction(self):
                    return _Tx()

                async def execute(self, sql, params=None):
                    outer.sqls.append(sql)
                    if outer.fail and "feeling_daily_rollup" in sql.lower():
                        raise RuntimeError("db err")

                    class _Cur:
                        async def fetchall(self_inner):
                            if "returning ticks_evaluated" in sql.lower():
                                return [{"ticks_evaluated": 7}]
                            return list(outer.rows)

                    return _Cur()

            return _Conn()

    # Real psycopg3 row shape: datetime.date for day_id, datetime.datetime for last_tick_at.
    pg_row = {**feeling_store.serialize_daily_rollup(r2), "day_id": py_date(2026, 12, 21), "last_tick_at": T0}
    ok_pool = _RollupPool(rows=[pg_row])
    loaded = asyncio.run(feeling_store.load_daily_rollup(ok_pool, "2026-12-21"))
    assert loaded == r2
    assert asyncio.run(feeling_store.record_daily_rollup(ok_pool, r2)) == 7
    assert any("feeling_daily_rollup.ticks_evaluated + EXCLUDED.ticks_evaluated" in s for s in ok_pool.sqls)
    assert any("feeling_daily_rollup.arousal_read_failures_today + EXCLUDED.arousal_read_failures_today" in s for s in ok_pool.sqls)
    assert all("GREATEST(" not in s for s in ok_pool.sqls)
    assert any("|| jsonb_build_object(" in s for s in ok_pool.sqls)
    assert any("DELETE FROM feeling_daily_rollup" in s for s in ok_pool.sqls)
    # Orion R1 Q4: main.py uses feeling_store.ROLLUP_RETENTION_DAYS (decoupled from temporal_self_event_retention_days).
    main_src = (REPO_ROOT / "services/orion-durable-runs/app/main.py").read_text(encoding="utf-8")
    assert "retention_days=feeling_store.ROLLUP_RETENTION_DAYS" in main_src

    empty_pool = _RollupPool(rows=[])
    assert asyncio.run(feeling_store.load_daily_rollup(empty_pool, "2026-12-21")) == feeling_store.empty_daily_rollup("2026-12-21")

    err_pool = _RollupPool(rows=[], fail=True)
    assert asyncio.run(feeling_store.load_daily_rollup(err_pool, "2026-12-21")) is None
    with pytest.raises(RuntimeError, match="db err"):
        asyncio.run(feeling_store.record_daily_rollup(err_pool, r2))

    # Exact 1-to-1 column parity between migration and grant SQL + zero blind-arm or region columns.
    mig = (REPO_ROOT / "services/orion-sql-db/manual_migration_feeling_daily_rollup_v1.sql").read_text(encoding="utf-8")
    grant = (REPO_ROOT / "scripts/sql/2026-12-21_grant_feeling_daily_rollup.sql").read_text(encoding="utf-8")
    assert "ORION-MIGRATION-REQUIRED-BY: orion-durable-runs" in mig
    assert "SET LOCAL lock_timeout = '10s';" in grant
    assert "REVOKE SELECT ON public.feeling_daily_rollup FROM orion_readonly;" in grant
    mig_cols = re.findall(r"^\s{4}([a-z_]+)\s+(?:date|integer|jsonb|timestamptz|text|double precision)\b", mig, re.M)
    grant_block = re.search(r"GRANT SELECT \((.*?)\) ON public\.feeling_daily_rollup TO orion_readonly;", grant, re.S)
    assert grant_block is not None
    grant_cols = [c.strip().rstrip(",") for c in grant_block.group(1).splitlines() if c.strip()]
    assert mig_cols == grant_cols and len(mig_cols) == 20
    assert "region" not in mig_cols
    assert not (set(mig_cols) & set(BLIND_FORBIDDEN_COLUMNS))

def test_feeling_state_serves_todays_daily_rollup_and_fails_open(monkeypatch):
    """Orion PR #5639 r2 Q2/Q6: GET /feeling/state carries today's rollup with updated_at and any
    stored family key outside EVIDENCE_FAMILIES; a rollup read error leaves the frame readable."""
    import app.main as main_mod

    fake_redis = _FakeRedis()
    monkeypatch.setattr(main_mod, "rpc_bus", _FakeBus(fake_redis))
    monkeypatch.setattr(main_mod._settings, "feeling_shadow_enabled", True)
    w = _FeelingWorld()
    _tick(_driver(w))
    fake_redis.store[FEELING_STATE_REDIS_KEY] = w.redis.store[FEELING_STATE_REDIS_KEY]
    monkeypatch.setattr(main_mod, "_checkpointer_cm", object())
    seen: list[str] = []
    stamp = datetime(2026, 12, 21, 18, 5, tzinfo=timezone.utc)

    async def fake_load(_pool, day_id: str):
        seen.append(day_id)
        return feeling_store.FeelingDailyRollup(
            day_id=day_id, ticks_evaluated=4, ticks_known=4,
            per_source_known_ticks={"retired_family_x": 3}, updated_at=stamp)

    monkeypatch.setattr(feeling_store, "load_daily_rollup", fake_load)
    body = asyncio.run(main_mod.feeling_state())
    assert len(seen) == 1 and body["daily_rollup"]["day_id"] == seen[0]
    assert body["daily_rollup"]["ticks_evaluated"] == 4
    assert body["daily_rollup"]["updated_at"] == stamp.isoformat()
    assert body["daily_rollup"]["per_source_known_ticks"]["retired_family_x"] == 3

    async def raising_load(_pool, _day_id: str):
        raise RuntimeError("relation feeling_daily_rollup does not exist")

    monkeypatch.setattr(feeling_store, "load_daily_rollup", raising_load)
    body = asyncio.run(main_mod.feeling_state())
    assert body["daily_rollup"] is None and body["frame"] is not None


def test_transition_row_stores_no_reading_when_numbers_are_missing():
    """Explorer reads temporal_self_event.label raw. The stored word must match the now."""
    from orion.feeling.news import _causes_and_summary
    from orion.feeling.reducer import reduce_feeling_frame

    frame = reduce_feeling_frame(T0, need_history=[], arousal=None)
    _causes, summary = _causes_and_summary(frame, "onset")
    tx = FeelingTransitionV1(
        transition_id="feeling_tx:onset:2026-12-21T18:00:00+00:00",
        kind="onset",
        at=T0,
        valence=None,
        activation=None,
        mixed=False,
        events_today=1,
        causes=["need_rising:horizon"],
        evidence_refs=["physiology_state:phys:2"],
        summary=summary,
    )
    row = feeling_store.transition_row(tx, DENVER)
    assert "valence=no reading" in row["label"]
    assert "activation=no reading" in row["label"]
    assert "valence=unknown" not in row["label"]
    assert "activation=unknown" not in row["label"]


def test_feeling_state_reports_todays_rollup_lane_marker(monkeypatch):
    """Issue #5646: GET /feeling/state is a reader of the quiet-day marker."""
    monkeypatch.setenv("POSTGRES_URI", "postgresql://test:test@localhost:5432/test")
    import app.main as main_mod

    fake_redis = _FakeRedis()
    monkeypatch.setattr(main_mod, "rpc_bus", _FakeBus(fake_redis))
    monkeypatch.setattr(main_mod._settings, "feeling_shadow_enabled", True)
    w = _FeelingWorld()
    _tick(_driver(w))
    fake_redis.store[FEELING_STATE_REDIS_KEY] = w.redis.store[FEELING_STATE_REDIS_KEY]
    monkeypatch.setattr(main_mod, "_checkpointer_cm", object())

    async def no_rollup(_pool, _day_id: str):
        return None

    seen_days: list[str] = []

    async def marker_present(_pool, day_id: str):
        seen_days.append(day_id)
        return {"day_id": day_id, "error_class": "UndefinedTable", "first_failed_at": T0.isoformat()}

    monkeypatch.setattr(feeling_store, "load_daily_rollup", no_rollup)
    monkeypatch.setattr(feeling_store, "load_rollup_lane_failed", marker_present)
    body = asyncio.run(main_mod.feeling_state())
    today = datetime.now(ZoneInfo(main_mod._settings.orion_situation_timezone)).date().isoformat()
    assert seen_days == [today]
    assert body["daily_rollup"] is None
    assert body["rollup_lane_failed"]["day_id"] == today
    assert body["rollup_lane_failed"]["error_class"] == "UndefinedTable"
    assert body["rollup_lane_failed_unread"] is False

    async def marker_absent(_pool, _day_id: str):
        return None

    monkeypatch.setattr(feeling_store, "load_rollup_lane_failed", marker_absent)
    body = asyncio.run(main_mod.feeling_state())
    assert body["rollup_lane_failed"] is None
    assert body["rollup_lane_failed_unread"] is False

    async def marker_unread(_pool, _day_id: str):
        raise RuntimeError("marker read timed out")

    monkeypatch.setattr(feeling_store, "load_rollup_lane_failed", marker_unread)
    body = asyncio.run(main_mod.feeling_state())
    assert body["rollup_lane_failed"] is None
    assert body["rollup_lane_failed_unread"] is True
    assert body["frame"] is not None


def test_load_rollup_lane_failed_reads_inside_a_read_only_timeout():
    """The marker read must use the same read-only, bounded helper as the other Feeling reads."""

    class _Tx:
        def __init__(self, conn: "_Conn") -> None:
            self.conn = conn

        async def __aenter__(self) -> "_Conn":
            self.conn.in_tx = True
            return self.conn

        async def __aexit__(self, *_exc: object) -> None:
            self.conn.in_tx = False

    class _Conn:
        def __init__(self) -> None:
            self.in_tx = False
            self.saw_readonly = False
            self.timeout_in_tx = False

        def transaction(self) -> _Tx:
            return _Tx(self)

        async def execute(self, sql: str, _params: object = None) -> "_Conn":
            if "SET TRANSACTION READ ONLY" in sql:
                self.saw_readonly = True
            if "statement_timeout" in sql:
                self.timeout_in_tx = self.in_tx
            return self

        async def fetchall(self) -> list[dict[str, Any]]:
            return [{"payload_json": {
                "day_id": "2026-12-21",
                "error_class": "rollup_write_failed",
                "first_failed_at": T0.isoformat(),
            }}]

    class _Pool:
        def __init__(self, conn: _Conn) -> None:
            self.conn = conn

        def connection(self) -> "_Pool":
            return self

        async def __aenter__(self) -> _Conn:
            return self.conn

        async def __aexit__(self, *_exc: object) -> None:
            return None

    conn = _Conn()
    loaded = asyncio.run(feeling_store.load_rollup_lane_failed(_Pool(conn), "2026-12-21"))
    assert loaded == {
        "day_id": "2026-12-21",
        "error_class": "rollup_write_failed",
        "first_failed_at": T0.isoformat(),
    }
    assert conn.saw_readonly
    assert conn.timeout_in_tx

    class _FailConn(_Conn):
        async def fetchall(self) -> list[dict[str, Any]]:
            raise RuntimeError("marker table unread")

    try:
        asyncio.run(feeling_store.load_rollup_lane_failed(_Pool(_FailConn()), "2026-12-21"))
    except RuntimeError as exc:
        assert "marker table unread" in str(exc)
    else:
        raise AssertionError("a failed marker read must not look like no marker")

    class _BadConn(_Conn):
        async def fetchall(self) -> list[dict[str, Any]]:
            return [{"payload_json": []}]

    try:
        asyncio.run(feeling_store.load_rollup_lane_failed(_Pool(_BadConn()), "2026-12-21"))
    except ValueError as exc:
        assert "not a mapping" in str(exc)
    else:
        raise AssertionError("a malformed marker payload must not look like no marker")


def test_build_feeling_wires_the_rollup_lane_marker(monkeypatch):
    """Dropping the writer from _build_feeling would skip the marker: the graph treats None as unwired."""
    monkeypatch.setenv("POSTGRES_URI", "postgresql://test:test@localhost:5432/test")
    import app.main as main_mod

    built = main_mod._build_feeling()
    assert callable(built["record_feeling_rollup_lane_failed"])

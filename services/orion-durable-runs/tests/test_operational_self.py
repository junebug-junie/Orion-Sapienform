"""The producer of Orion's live operational self-state (evolving self, Patch 6), app/operational_self.py.

Fakes for when it runs; an isolated Postgres schema for its SQL when ORION_ADMISSION_TEST_DSN is set (CI).
"""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("langgraph")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_self_monitor_node import (  # noqa: E402
    DSN, EVENT_MIGRATION, HISTORY_MIGRATION, World, _with_schema, driver, rec, tick,
)

from app import operational_self as mod  # noqa: E402
from app.operational_self import OperationalSelf  # noqa: E402
from orion.schemas.operational_self import OperationalSelfStateV1  # noqa: E402
from orion.schemas.self_monitor import SelfMonitorStateV1  # noqa: E402
from orion.self_state.operational import KEY_TTL_SEC, MAX_AGE_SEC, OPERATIONAL_SELF_REDIS_KEY, operational_lines  # noqa: E402

NOW = datetime(2026, 12, 23, 5, 20, tzinfo=timezone.utc)


class Redis:
    def __init__(self):
        self.values, self.ttl, self.fail = {}, {}, False

    async def set(self, key, value, ex=None):
        if self.fail:
            raise ConnectionError("redis down")
        self.values[key], self.ttl[key] = value, ex

    def state(self) -> OperationalSelfStateV1:
        return OperationalSelfStateV1.model_validate_json(self.values[OPERATIONAL_SELF_REDIS_KEY])


async def _no_pool_state():
    return None


def _event(kind="faculty_status_changed"):
    return SimpleNamespace(source_kind=kind)


def _organ(redis, monkeypatch, reads, now=lambda: NOW):
    async def read_rows(_pool, _now):
        reads.append(1)
        await asyncio.sleep(0)
        return dict(monitor_rows=[], transition_rows=[], watermark_rows=[], host_rows=[], rest_rows=[], car_link_rows=[])

    monkeypatch.setattr(mod, "read_rows", read_rows)
    return OperationalSelf(pool=lambda: None, redis=lambda: redis, pool_state=_no_pool_state, now=now)


async def _settle(organ):
    while organ._task is not None and not organ._task.done():
        await asyncio.sleep(0)


def test_the_node_rebuilds_it_after_its_rows_are_written_and_not_on_a_skipped_step():
    w, seen = World(), []

    async def refresh(reason):
        seen.append((reason, len(w.history), len(w.events)))

    w.candidates = {"act.make.walkway_grade": "broken"}
    d = driver(w, refresh_operational=refresh)
    tick(d)
    assert seen == [("self_monitor", 1, 1)]   # the history row and the change row were already there
    w.now += timedelta(minutes=2)
    tick(d)
    assert len(seen) == 1


def test_a_failed_evaluation_still_rebuilds_it_and_a_failing_rebuild_never_breaks_the_step():
    w, seen = World(), []
    w.collect_error = RuntimeError("db down")

    async def refresh(reason):
        seen.append(reason)
        raise RuntimeError("redis down")

    out = tick(driver(w, refresh_operational=refresh))
    assert seen == ["self_monitor"] and "self_monitor_failed" in out["warnings"]


def test_the_chronicle_starts_one_for_a_change_and_every_ten_minutes(monkeypatch):
    async def main():
        redis, reads, clock = Redis(), [], [NOW]
        organ = _organ(redis, monkeypatch, reads, now=lambda: clock[0])
        for minutes, kind, expected in ((0, "chat_turn", 1), (2, "chat_turn", 1), (4, "faculty_status_changed", 2),
                                        (6, "rest_transition", 3), (8, "embodied_body_event", 4), (17, "chat_turn", 4),
                                        (18, "chat_turn", 5)):
            clock[0] = NOW + timedelta(minutes=minutes)
            organ.committed([_event(kind)], clock[0])
            await _settle(organ)
            assert len(reads) == expected, (minutes, kind)
        assert redis.ttl[OPERATIONAL_SELF_REDIS_KEY] == KEY_TTL_SEC > MAX_AGE_SEC

    asyncio.run(main())


def test_a_change_that_lands_during_a_read_gets_its_own_pass(monkeypatch):
    async def main():
        reads = []
        organ = _organ(Redis(), monkeypatch, reads)
        organ.committed([_event()], NOW)
        organ.committed([_event()], NOW)
        organ.committed([_event("chat_turn")], NOW)
        await _settle(organ)
        assert len(reads) == 2

    asyncio.run(main())


def test_a_redis_that_is_down_is_reported_and_raises_nowhere(monkeypatch):
    async def main():
        redis = Redis()
        redis.fail = True
        organ = _organ(redis, monkeypatch, [])
        assert await organ.refresh("tick") is None
        assert organ.last_error.startswith("ConnectionError") and organ.last_written_at is None
        monkeypatch.setattr(mod, "DISABLE_RETRY_SEC", 0)
        off = asyncio.create_task(organ.write_disabled())
        for _ in range(5):
            await asyncio.sleep(0)
        assert not off.done() and not redis.values
        redis.fail = False   # it keeps trying, or the old snapshot would go on printing
        await off
        assert redis.state().enabled is False

    asyncio.run(main())


def test_switched_off_leaves_one_snapshot_that_prints_nothing(monkeypatch):
    async def main():
        redis = Redis()
        await _organ(redis, monkeypatch, []).write_disabled()
        assert redis.ttl[OPERATIONAL_SELF_REDIS_KEY] is None   # it must outlast a day, or readers say "absent"
        payload = {"state": json.loads(redis.values[OPERATIONAL_SELF_REDIS_KEY]), "reason": "fresh"}
        assert operational_lines(payload, now=NOW + timedelta(days=30)) == []

    asyncio.run(main())


@pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
def test_rows_to_snapshot_on_postgres_and_a_lost_key_comes_back_the_same():
    from app import self_monitor_store
    from orion.self_monitor.host import FacultyChange, event_row

    async def scenario(pool):
        now = datetime.now(timezone.utc)
        async with pool.connection() as conn:
            for sql in (EVENT_MIGRATION.read_text(), HISTORY_MIGRATION.read_text()):
                await conn.execute(sql, prepare=False)
            await conn.execute('CREATE TABLE orion_biometrics_summary (id text, node text, "timestamp" text)')
            for host, ago in (("athena", 1), ("hecate", 200), ("gone", 60 * 24 * 9)):
                await conn.execute("INSERT INTO orion_biometrics_summary VALUES (%s, %s, %s)",
                                   (host, host, str(now - timedelta(minutes=ago))))
            await conn.execute("CREATE TABLE temporal_self_state (state_id text, watermark timestamptz)")
            await conn.execute("INSERT INTO temporal_self_state VALUES ('orion', %s)", (now - timedelta(minutes=6),))
            await conn.execute("CREATE TABLE embodied_body_event (event_id text, kind text, observed_at timestamptz)")
            await conn.execute("INSERT INTO embodied_body_event VALUES ('pbs-1', 'link_lost', %s), "
                               "('pbs-2', 'control_changed', %s)", (now - timedelta(days=3), now))
            for i, (to, frm) in enumerate((("resting", "awake"), ("awake", "resting"), ("resting", "awake"))):
                at = now - timedelta(hours=30 - 13 * i)
                await conn.execute(
                    "INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, source_table, "
                    "source_ref, subject_ref, label, payload_json) VALUES (%s, '2026-12-23', %s, 'rest_transition', "
                    "'rest_mode', %s, 'orion:body:hecate', %s, %s::jsonb)",
                    (f"rest:{i}", at, f"r{i}", f"hecate {to}", json.dumps({"host": "hecate", "to": to, "from": frm})))
        broken = rec("act.make.walkway_grade", "broken", now=now)
        await self_monitor_store.record_history(
            pool, SelfMonitorStateV1(computed_at=now, window_days=7.0, faculties=[broken], source_errors=[]),
            retention_days=30)
        rows = [event_row(FacultyChange(broken.faculty, "reliable", "broken", now, record=broken), day_id="d", now=now),
                event_row(FacultyChange(broken.faculty, "broken", "broken", now, keepalive=True, record=broken),
                          day_id="d", now=now)]
        assert await self_monitor_store.record_events(pool, rows)

        redis = Redis()
        organ = OperationalSelf(pool=lambda: pool, redis=lambda: redis, pool_state=_no_pool_state)
        assert await organ.refresh("self_monitor") is not None
        state = redis.state()
        assert [(f.faculty, f.status, f.flips_24h) for f in state.notable] == [(broken.faculty, "broken", 1)]
        assert [t.evidence_ref for t in state.recent_transitions] == [rows[0]["event_id"], "rest:2", "rest:1"]
        assert {h.host: h.status for h in state.hosts} == {"athena": "up", "hecate": "resting"}
        assert (state.transitions_source.known, state.transitions_source.as_of) == (True, now - timedelta(minutes=6))
        assert state.car_link.evidence_ref == "embodied_body_event:pbs-1"
        assert (state.models_source.known, state.models_source.reason) == (False, "read_failed")

        redis.values.clear()
        await organ.refresh("tick")
        again = redis.state()
        assert (again.recent_transitions, again.notable, again.car_link) == (
            state.recent_transitions, state.notable, state.car_link)

        # A table that is missing costs its own section and nothing else.
        async with pool.connection() as conn:
            await conn.execute("DROP TABLE orion_biometrics_summary")
        await organ.refresh("tick")
        assert redis.state().hosts_source.reason == "read_failed" and redis.state().notable == state.notable

    asyncio.run(_with_schema(scenario))

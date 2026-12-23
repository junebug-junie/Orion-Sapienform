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
REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPORAL_SELF_MIGRATION = REPO_ROOT / "services/orion-sql-db/manual_migration_temporal_self_v1.sql"
BODY_MIGRATION = REPO_ROOT / "services/orion-sql-db/manual_migration_embodied_body_v1.sql"
BIOMETRICS_MODEL = REPO_ROOT / "services/orion-sql-writer/app/models/biometrics_summary.py"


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
        return dict(monitor_rows=[], transition_rows=[], watermark_rows=[], host_rows=[], rest_rows=[], car_link_rows=[],
                    car_last_rows=[])

    monkeypatch.setattr(mod, "read_rows", read_rows)
    return OperationalSelf(pool=lambda: None, redis=lambda: redis, pool_state=_no_pool_state, now=now)


async def _settle(organ):
    while organ._task is not None and not organ._task.done():
        await asyncio.sleep(0)


def test_the_node_rebuilds_it_after_its_rows_are_written_and_not_on_a_skipped_step():
    w, seen = World(), []

    def refresh(reason):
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

    def refresh(reason):
        seen.append(reason)
        raise RuntimeError("no loop")

    out = tick(driver(w, refresh_operational=refresh))
    assert seen == ["self_monitor"] and "self_monitor_failed" in out["warnings"]


def test_the_chronicle_starts_one_for_a_change_only(monkeypatch):
    async def main():
        redis, reads = Redis(), []
        organ = _organ(redis, monkeypatch, reads)
        for kind, expected in (("chat_turn", 0), ("faculty_status_changed", 1), ("rest_transition", 2),
                               ("embodied_body_event", 3), ("chat_turn", 3)):
            organ.committed([_event(kind)])
            await _settle(organ)
            assert len(reads) == expected, kind
        assert redis.ttl[OPERATIONAL_SELF_REDIS_KEY] == KEY_TTL_SEC > MAX_AGE_SEC

    asyncio.run(main())


def test_its_own_timer_rebuilds_it_with_no_graph_and_through_a_failed_write(monkeypatch):
    async def main():
        redis, reads, stop = Redis(), [], asyncio.Event()
        redis.fail = True
        monkeypatch.setattr(mod, "REFRESH_SEC", 0.001)
        organ = _organ(redis, monkeypatch, reads)
        timer = asyncio.create_task(organ.run_forever(stop))
        while not reads:
            await asyncio.sleep(0.001)
        assert not redis.values and not timer.done()
        redis.fail = False
        while len(reads) < 4:
            await asyncio.sleep(0.001)
        stop.set()
        await asyncio.wait_for(timer, 5)
        assert redis.state().computed_at == NOW and organ.last_error is None

    asyncio.run(main())


def test_a_read_that_never_returns_is_cut_reported_and_lets_the_next_one_through(monkeypatch):
    async def main():
        organ = _organ(Redis(), monkeypatch, [])
        real = mod.read_rows

        async def hang(_pool, _now):
            await asyncio.Event().wait()

        monkeypatch.setattr(mod, "REBUILD_TIMEOUT_SEC", 0.01)
        monkeypatch.setattr(mod, "read_rows", hang)
        assert await organ.refresh("tick") is None and organ.last_error.startswith("TimeoutError")
        monkeypatch.setattr(mod, "REBUILD_TIMEOUT_SEC", 5)
        monkeypatch.setattr(mod, "read_rows", real)
        assert await organ.refresh("tick") is not None and organ.last_error is None

    asyncio.run(main())


def test_the_service_starts_that_timer_without_the_temporal_self_graph(monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://test:test@127.0.0.1:1/none")   # app.main reads it at import
    from app import main as service

    async def main():
        ran = []

        async def run_forever(self, stop):
            ran.append(stop)

        monkeypatch.setattr(OperationalSelf, "run_forever", run_forever)
        monkeypatch.setattr(service, "operational_self", None)
        monkeypatch.setattr(service, "_operational_self_task", None)
        monkeypatch.setattr(service._settings, "operational_self_state_enabled", True)
        service._build_operational_self()
        await service._operational_self_task
        assert ran == [service._stop] and service.operational_self is not None

    asyncio.run(main())


def test_a_change_that_lands_during_a_read_gets_its_own_pass(monkeypatch):
    async def main():
        reads = []
        organ = _organ(Redis(), monkeypatch, reads)
        organ.committed([_event()])
        organ.committed([_event()])
        organ.committed([_event("chat_turn")])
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
            # The other tables as the repo's own files make them, so a renamed or retyped column fails here. The
            # biometrics table has no migration (orion-sql-writer's model creates it): its three columns below.
            await conn.execute(TEMPORAL_SELF_MIGRATION.read_text().split("COMMIT;")[0] + "COMMIT;", prepare=False)
            await conn.execute(BODY_MIGRATION.read_text(), prepare=False)
            model = BIOMETRICS_MODEL.read_text()
            for column in ("timestamp = Column(String, nullable=False)", "node = Column(String, nullable=True)"):
                assert column in model
            await conn.execute('CREATE TABLE orion_biometrics_summary (id varchar PRIMARY KEY, node varchar, '
                               '"timestamp" varchar NOT NULL)')
            for host, ago in (("athena", 1), ("hecate", 200), ("gone", 60 * 24 * 9)):
                await conn.execute("INSERT INTO orion_biometrics_summary VALUES (%s, %s, %s)",
                                   (host, host, str(now - timedelta(minutes=ago))))
            await conn.execute("INSERT INTO temporal_self_state (state_id, watermark, origin, reducer_version, state_gz) "
                               "VALUES ('orion', %s, %s, 'v1', '')", (now - timedelta(minutes=6), now))
            # As live has it: the car opened its link and reported, and no link row was ever stored.
            await conn.execute("INSERT INTO embodied_body_event (event_id, body_id, kind, detail, observed_at) VALUES "
                               "('pbs-0', 'hermes', 'session_opened', '{}', %s), "
                               "('pbs-3', 'hermes', 'control_changed', '{\"also\": [{\"kind\": \"session_opened\", \"to\": \"s1\"}]}', %s), "
                               "('pbs-2', 'hermes', 'control_changed', '{}', %s)",
                               (now - timedelta(days=12), now - timedelta(days=10), now - timedelta(days=9)))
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
        assert (state.car_link_source.reason, state.car_last_record_at) == ("absent", now - timedelta(days=9))
        assert state.car_last_opened_at == now - timedelta(days=10)
        async with pool.connection() as conn:
            await conn.execute("INSERT INTO embodied_body_event (event_id, body_id, kind, observed_at) "
                               "VALUES ('pbs-1', 'hermes', 'link_lost', %s)", (now - timedelta(days=3),))
        await organ.refresh("tick")
        state = redis.state()
        assert state.car_link.evidence_ref == "embodied_body_event:pbs-1"
        assert state.car_last_record_at == now - timedelta(days=3)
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

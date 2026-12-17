"""The Prime tick opens a project concern, and skips that read when the kill switch is off."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.prime_loop import (
    _ACTIVE_PROJECTS_SQL_BARE,
    _active_project_rows,
    _fetch_active_projects,
)
from orion.dig.project import ENABLED_ENV
from orion.prime.project_concerns import ACTIVE_PROJECTS_SQL
from orion.prime.state import PrimeStateV1
from orion.prime.thought import _concern_line
from test_prime_loop import T0, runtime

PID = "proj_aaaaaaaaaaaa"
ROW = {"project_id": PID, "title": "Ridge map", "why": "the next ridge is unmapped", "status": "active"}


def test_an_empty_dsn_reads_no_projects():
    assert _active_project_rows("") == []


def test_active_project_read_passes_the_latest_step_time_and_falls_back_without_the_table():
    assert "last_step_closed_at" in ACTIVE_PROJECTS_SQL
    assert "orion_project_step" in ACTIVE_PROJECTS_SQL

    class _Cur:
        def __init__(self):
            self.sqls = []

        def execute(self, sql):
            self.sqls.append(sql)
            if "orion_project_step" in sql:
                raise RuntimeError('relation "orion_project_step" does not exist')

        def fetchall(self):
            return [{"project_id": PID, "title": "Ridge map", "why": "w", "status": "active"}]

    cur = _Cur()
    rows = _fetch_active_projects(cur)
    assert rows == [{"project_id": PID, "title": "Ridge map", "why": "w", "status": "active"}]
    assert len(cur.sqls) == 2 and "orion_project_step" not in cur.sqls[1]
    assert "active_slot" not in _ACTIVE_PROJECTS_SQL_BARE
    assert "active_slot" not in cur.sqls[1]
    assert "ORDER BY opened_at ASC" in _ACTIVE_PROJECTS_SQL_BARE


def test_a_missing_column_is_not_read_as_a_missing_table():
    """The bare read has no daily cap, so it must not stand in for a table that only lacks migration v5."""
    sqls = []

    class _Cur:
        def execute(self, sql):
            sqls.append(sql)
            if "review_verdict" in sql:
                raise RuntimeError('column r.review_verdict does not exist\n'
                                   "LINE 1: ...SELECT r.review_verdict FROM orion_project_step r")

        def fetchall(self):
            return [ROW]

    with pytest.raises(RuntimeError, match="review_verdict"):
        _fetch_active_projects(_Cur())
    assert len(sqls) == 1


def test_prime_sees_a_standing_stop_on_the_concern_it_may_take_on(monkeypatch, caplog):
    """Issue #5272: a project whose newest review said stop was offered again without a word of it."""
    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.state = PrimeStateV1()
    now = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
    rt.read_active_projects = lambda: [
        {**ROW, "last_verdict": "stop", "last_verdict_at": datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc)}]
    with caplog.at_level("INFO"):
        asyncio.run(rt._open_project_concerns(now))
    [held] = rt.state.concerns
    assert f"said_stop={held.concern_id}" in caplog.text
    line = _concern_line(held, now, take_on=True)
    assert ("Ridge map (my review of 2026-11-02 said stop; my own judgement, not checked): "
            "the next ridge is unmapped") in line
    assert "you can take this on" in line  # said, not blocked


def test_upkeep_opens_a_concern_for_an_active_project(monkeypatch):
    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.state = PrimeStateV1()
    seen = {"n": 0}

    def read():
        seen["n"] += 1
        return [ROW]

    rt.read_active_projects = read
    asyncio.run(rt._upkeep())
    assert seen["n"] == 1
    assert [c.event_ref for c in rt.state.concerns] == [f"project:{PID}"]
    assert "Ridge map" in rt.state.concerns[0].text


def test_upkeep_skips_the_opener_when_the_switch_is_off(monkeypatch):
    monkeypatch.setenv(ENABLED_ENV, "off")
    rt = runtime(answer={})
    rt.state = PrimeStateV1()

    def read():
        raise AssertionError("the opener read projects while the switch was off")

    rt.read_active_projects = read
    asyncio.run(rt._upkeep())
    assert rt.state.concerns == []


def test_opener_counts_a_failed_project_intention_closed_today(monkeypatch):
    """The tick passes intentions.done into the daily cap, not only step rows."""
    from orion.prime.intention import PrimeIntentionDoneV1, PrimeIntentionsStateV1
    from orion.prime.project_concerns import concern_id_for

    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_INTENTION_TAKE_ON_ENABLED": True})
    rt.state = PrimeStateV1()
    rt.read_active_projects = lambda: [ROW]
    now = datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)
    rt.intentions = PrimeIntentionsStateV1(done=[PrimeIntentionDoneV1(
        concern_id=concern_id_for(PID, now, set()), source="project_step", outcome="not_carried",
        taken_at=now, closed_at=now, act_id="act-1",
    )])
    asyncio.run(rt._open_project_concerns(now))
    assert rt.state.concerns == []


def test_the_tick_frees_a_project_stuck_on_an_id_already_carried_out(monkeypatch):
    """Issue #5263, live 2026-12-16: the held concern's id was carried on 12-11, so every take-on was refused."""
    from datetime import timedelta

    from orion.prime.intention import PrimeIntentionDoneV1, PrimeIntentionsStateV1, take_on_refusal
    from orion.prime.project_concerns import concern_ids_for
    from orion.prime.state import PrimeConcernV1

    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_INTENTION_TAKE_ON_ENABLED": True})
    rt.read_active_projects = lambda: [ROW]
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    old_ids = sorted(concern_ids_for(PID))
    rt.intentions = PrimeIntentionsStateV1(done=[PrimeIntentionDoneV1(
        concern_id=cid, source="project_step", outcome="carried", taken_at=now - timedelta(days=4),
        closed_at=now - timedelta(days=4), act_id=f"act-{cid}") for cid in old_ids[:30]])
    stuck = PrimeConcernV1(concern_id=old_ids[0], text="Ridge map", event_ref=f"project:{PID}",
                           opened_at=now - timedelta(hours=12), last_evidence_at=now - timedelta(hours=12))
    rt.state = PrimeStateV1(concerns=[stuck])
    assert take_on_refusal(old_ids[0], rt.state, rt.intentions, now, enabled=True) is not None
    asyncio.run(rt._open_project_concerns(now))
    [fresh] = rt.state.concerns
    assert fresh.concern_id not in old_ids and fresh.event_ref == f"project:{PID}"
    assert take_on_refusal(fresh.concern_id, rt.state, rt.intentions, now, enabled=True) is None


def test_the_tick_never_mints_an_id_that_was_already_carried_out(monkeypatch):
    from datetime import timedelta

    from orion.prime.intention import PrimeIntentionDoneV1, PrimeIntentionsStateV1
    from orion.prime.project_concerns import concern_id_for

    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_INTENTION_TAKE_ON_ENABLED": True})
    rt.state = PrimeStateV1()
    rt.read_active_projects = lambda: [ROW]
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    carried = concern_id_for(PID, now, set())
    rt.intentions = PrimeIntentionsStateV1(done=[PrimeIntentionDoneV1(
        concern_id=carried, source="project_step", outcome="carried", taken_at=now - timedelta(days=4),
        closed_at=now - timedelta(days=4), act_id="act-1")])
    asyncio.run(rt._open_project_concerns(now))
    [fresh] = rt.state.concerns
    assert fresh.concern_id != carried


def test_a_take_on_act_outlives_the_run_it_orders(monkeypatch):
    """The run's deadline counts from the order, so the act's must too: the concern here is 3 days old."""
    from datetime import timedelta

    from orion.prime.state import PrimeConcernV1

    rt = runtime(answer={})
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    cid = "0123456789abcdef"
    rt.state = PrimeStateV1(concerns=[PrimeConcernV1(
        concern_id=cid, text="Ridge map", event_ref=f"project:{PID}", opened_at=now - timedelta(days=3),
        last_evidence_at=now)])

    async def opened(*_a, **_k):
        return True

    async def ordered(*_a, **_k):
        return None

    monkeypatch.setattr(rt, "_open", opened)
    monkeypatch.setattr(rt, "_order_intention", ordered)
    move = SimpleNamespace(concern_id=cid, not_before=None, why="the next ridge")
    asyncio.run(rt._take_on(move, thought_id="t", now=now))
    [op] = rt.intentions.open
    assert op.horizon_at == now + timedelta(days=7)
    assert op.act_horizon_sec == timedelta(days=7, hours=1).total_seconds()

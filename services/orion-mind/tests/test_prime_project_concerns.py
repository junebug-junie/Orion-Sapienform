"""The Prime tick opens a project concern, and skips that read when the kill switch is off."""
from __future__ import annotations

import asyncio

from app.prime_loop import (
    _ACTIVE_PROJECTS_SQL,
    _active_project_rows,
    _fetch_active_projects,
)
from orion.dig.project import ENABLED_ENV
from orion.prime.state import PrimeStateV1
from test_prime_loop import T0, runtime

PID = "proj_aaaaaaaaaaaa"
ROW = {"project_id": PID, "title": "Ridge map", "why": "the next ridge is unmapped", "status": "active"}


def test_an_empty_dsn_reads_no_projects():
    assert _active_project_rows("") == []


def test_active_project_read_passes_the_latest_step_time_and_falls_back_without_the_table():
    assert "last_step_closed_at" in _ACTIVE_PROJECTS_SQL
    assert "orion_project_step" in _ACTIVE_PROJECTS_SQL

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

"""Tests for ProjectSessionLoop and HTTP routes in orion-durable-runs (spec 2026-12-16 part 3)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.project_session_loop import ProjectSessionLoop, build_project_session_router
from orion.projects.hecate_session import DEFAULT_CONFIG_PATH, load_config
from orion.schemas.orion_project_session import OrionProjectSessionV1, ProjectSessionStartRequestV1

T0 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
MIN = timedelta(minutes=1)


class FakeStore:
    def __init__(self) -> None:
        self.rows: dict[str, OrionProjectSessionV1] = {}
        self.cab_state: str = "normal"
        self.cab_temp: Optional[float] = 27.0
        self.cab_age: Optional[float] = 15.0
        self.closet_temp: Optional[float] = 28.5
        self.project_status: str = "active"
        self.workdir: Optional[str] = None

    async def insert(self, session: OrionProjectSessionV1) -> None:
        self.rows[session.session_id] = session

    async def save(self, session: OrionProjectSessionV1) -> None:
        self.rows[session.session_id] = session

    async def get(self, session_id: str) -> Optional[OrionProjectSessionV1]:
        return self.rows.get(session_id)

    async def active_for_project(self, project_id: str) -> Optional[OrionProjectSessionV1]:
        for s in self.rows.values():
            if s.project_id == project_id and s.state != "ended":
                return s
        return None

    async def list_active(self) -> list[OrionProjectSessionV1]:
        return [s for s in self.rows.values() if s.state != "ended"]

    async def list_recent(self, *, since: datetime) -> list[OrionProjectSessionV1]:
        return [s for s in self.rows.values() if (s.woke_at or s.asked_at) >= since]

    async def read_cabinet_heat(self, *, now: datetime, max_age_sec: float = 300.0):
        return self.cab_state, self.cab_temp, self.cab_age

    async def read_closet_temp(self, *, now: datetime, max_age_sec: float = 300.0):
        return self.closet_temp

    async def read_project_info(self, project_id: str):
        return self.project_status, self.workdir


class FakeRedis:
    def __init__(self, hb: Optional[datetime] = None, rest_json: Optional[str] = None) -> None:
        self.hb = hb
        self.rest_json = rest_json

    async def hgetall(self, key: str) -> dict[bytes, bytes]:
        if self.hb is None:
            return {}
        import json
        return {b"agent-deep": json.dumps({"node": "hecate", "last_seen": self.hb.isoformat()}).encode()}

    async def get(self, key: str) -> Optional[bytes]:
        return self.rest_json.encode() if self.rest_json else None


@pytest.mark.asyncio
async def test_loop_start_wake_ready_run_and_restart_survival():
    now = [T0]
    store = FakeStore()
    redis = FakeRedis(hb=T0 + 2 * MIN)
    notes: list[tuple[str, str]] = []
    dispatched: list[str] = []
    shutdowns: list[str] = []
    model_ready = [False]

    async def notify(title: str, body: str) -> bool:
        notes.append((title, body))
        return True

    async def dispatch(s: OrionProjectSessionV1) -> str:
        dispatched.append(s.session_id)
        return f"run-{len(dispatched)}"

    async def shutdown(s: OrionProjectSessionV1) -> None:
        shutdowns.append(s.session_id)

    def make_loop() -> ProjectSessionLoop:
        return ProjectSessionLoop(
            store=store,
            redis_of=lambda: redis,
            pool_state_fetcher=lambda: _async({"leases": []}),
            model_prober=lambda: _async(model_ready[0]),
            step_dispatcher=dispatch,
            run_status_reader=lambda rid: _async("completed"),
            shutdown_fn=shutdown,
            notifier=notify,
            clock=lambda: now[0],
            cfg=load_config(DEFAULT_CONFIG_PATH),
        )

    loop = make_loop()
    res = await loop.start_session(ProjectSessionStartRequestV1(project_id="proj_1", concern_id="c1"))
    assert res.ok and res.status == "opened" and res.session_id
    sid = res.session_id
    assert len(notes) == 1  # Juniper notified on Part 3 start

    # Tick 1 at T0+2m: heartbeat seen -> waking
    now[0] = T0 + 2 * MIN
    await loop.tick_once()
    s = store.rows[sid]
    assert s.state == "waking" and s.woke_at == T0 + 2 * MIN and s.woken_by == "unknown"

    # Tick 2 at T0+4m: model answers -> running
    now[0] = T0 + 4 * MIN
    model_ready[0] = True
    await loop.tick_once()
    assert store.rows[sid].state == "running" and store.rows[sid].ready_at == T0 + 4 * MIN

    # Tick 3 at T0+5m: dispatches step 1
    now[0] = T0 + 5 * MIN
    await loop.tick_once()
    assert len(dispatched) == 1

    # Simulate durable-runs restart: brand-new ProjectSessionLoop instance backed only by store!
    loop_after_restart = make_loop()
    now[0] = T0 + 182 * MIN  # past 180 min end_by
    await loop_after_restart.tick_once()
    assert store.rows[sid].state == "closing"
    assert store.rows[sid].end_reason == "time_limit"

    # Next tick closes without shutting hecate down (woken_by == "unknown" in Part 3) and notifies Juniper.
    now[0] = T0 + 183 * MIN
    await loop_after_restart.tick_once()
    assert store.rows[sid].state == "ended"
    assert store.rows[sid].shutdown_at is None
    assert shutdowns == []
    assert len(notes) == 2


@pytest.mark.asyncio
async def test_start_refused_on_missing_heat_and_fourth_session():
    store = FakeStore()
    store.cab_temp = None
    store.cab_age = None
    loop = ProjectSessionLoop(
        store=store,
        redis_of=lambda: None,
        pool_state_fetcher=lambda: _async(None),
        clock=lambda: T0,
        cfg=load_config(DEFAULT_CONFIG_PATH),
    )
    res = await loop.start_session(ProjectSessionStartRequestV1(project_id="proj_1"))
    assert not res.ok and res.status == "refused"
    assert "no_cabinet_reading" in (res.detail or "")

    # Restore fresh reading, but fill 3 sessions in last 7 days -> 4th refused with "3/3".
    store.cab_temp = 26.0
    store.cab_age = 10.0
    for i in (1, 2, 3):
        store.rows[f"hsess_00000000000{i}"] = OrionProjectSessionV1(
            session_id=f"hsess_00000000000{i}",
            project_id="proj_old",
            state="ended",
            asked_at=T0 - timedelta(days=i),
            woke_at=T0 - timedelta(days=i),
            ended_at=T0 - timedelta(days=i) + 30 * MIN,
            end_reason="finished",
            updated_at=T0 - timedelta(days=i),
        )
    res2 = await loop.start_session(ProjectSessionStartRequestV1(project_id="proj_1"))
    assert not res2.ok and res2.status == "refused"
    assert "3/3" in (res2.detail or "")


def test_http_router_start_and_budget():
    store = FakeStore()
    loop = ProjectSessionLoop(
        store=store,
        redis_of=lambda: None,
        pool_state_fetcher=lambda: _async(None),
        clock=lambda: T0,
        cfg=load_config(DEFAULT_CONFIG_PATH),
    )
    app = FastAPI()
    app.include_router(build_project_session_router(lambda: loop))
    client = TestClient(app)

    b = client.get("/project-sessions/budget")
    assert b.status_code == 200
    assert b.json()["sessions_left"] == 3

    r = client.post("/project-sessions/start", json={"project_id": "proj_abc", "concern_id": "c1"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["status"] == "opened"

    g = client.get(f"/project-sessions/{body['session_id']}")
    assert g.status_code == 200
    assert g.json()["project_id"] == "proj_abc"

    att = client.post(f"/project-sessions/{body['session_id']}/attach-run", json={"run_id": "intention-1"})
    assert att.status_code == 200
    assert att.json()["active_run_id"] == "intention-1"


@pytest.mark.asyncio
async def test_store_reads_dict_rows_and_notifier_exception_does_not_500():
    from app.project_session_store import ProjectSessionStore, _row_to_session

    dict_row = {
        "session_id": "hsess_dict00000001",
        "project_id": "proj_dict",
        "concern_id": "c1",
        "correlation_id": "corr-1",
        "state": "asked",
        "asked_at": T0,
        "woke_at": None,
        "woke_source": None,
        "ready_at": None,
        "end_by": None,
        "closing_at": None,
        "shutdown_at": None,
        "ended_at": None,
        "woken_by": "unknown",
        "steps_run": 0,
        "active_run_id": None,
        "active_lease_ids": [],
        "leases_seen": None,
        "heat_verdict": None,
        "heat_stale_since": None,
        "peak_cabinet_temp_c": None,
        "closet_temp_start_c": None,
        "closet_temp_peak_c": None,
        "end_reason": None,
        "notified_juniper_at": None,
        "updated_at": T0,
    }
    parsed = _row_to_session(dict_row)
    assert parsed.session_id == "hsess_dict00000001" and parsed.project_id == "proj_dict"

    class _Cur:
        def __init__(self, rows):
            self._rows = rows
        async def fetchall(self):
            return self._rows
        async def fetchone(self):
            return self._rows[0] if self._rows else None

    class _Conn:
        def __init__(self, rows):
            self._rows = rows
        async def execute(self, sql, params=None):
            return _Cur(self._rows)
        async def __aenter__(self):
            return self
        async def __aexit__(self, *a):
            return False

    class _Pool:
        def __init__(self, rows):
            self._rows = rows
        def connection(self):
            return _Conn(self._rows)

    st_cab = ProjectSessionStore(lambda: _Pool([{"ts": T0 - timedelta(seconds=10), "temp_c": 27.5}]))
    state, temp, age = await st_cab.read_cabinet_heat(now=T0)
    assert state == "normal" and temp == 27.5 and age == pytest.approx(10.0)

    st_closet = ProjectSessionStore(lambda: _Pool([{"ts": T0, "closet_temp_c": 29.8}]))
    assert await st_closet.read_closet_temp(now=T0) == 29.8

    # Notifier raising an exception must not fail start_session.
    async def boom(title: str, body: str) -> bool:
        raise RuntimeError("notify down")

    fake = FakeStore()
    loop = ProjectSessionLoop(
        store=fake,
        redis_of=lambda: None,
        pool_state_fetcher=lambda: _async(None),
        notifier=boom,
        clock=lambda: T0,
        cfg=load_config(DEFAULT_CONFIG_PATH),
    )
    res = await loop.start_session(ProjectSessionStartRequestV1(project_id="proj_ok"))
    assert res.ok and res.status == "opened"


async def _async(val: Any) -> Any:
    return val

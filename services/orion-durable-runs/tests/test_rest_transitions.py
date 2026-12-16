"""Each change in the rest record becomes one experience row, once, and a failed write is retried."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from app.rest_transitions import RestTransitionCopier
from orion.rest_mode.state import set_status
from orion.schemas.rest_mode import RestModeStateV1
from orion.temporal_self.sources import rest_transition

T = datetime(2026, 12, 15, 4, 0, tzinfo=timezone.utc)


def test_copies_each_transition_once_and_the_adapter_reads_it():
    state = set_status(RestModeStateV1(), "circe", "resting", now=T, by="juniper", correlation_id="trace-1")
    state = set_status(state, "circe", "awake", now=T + timedelta(hours=8), by="heartbeat", reason="its heartbeats came back")
    rows, broken = [], [True]

    async def get(key):
        return state.model_dump_json()

    class Conn:
        async def execute(self, sql, row):
            if broken[0]:
                raise ConnectionError("no database")
            rows.append(row)

    @asynccontextmanager
    async def connection():
        yield Conn()

    copier = RestTransitionCopier(lambda: SimpleNamespace(connection=connection),
                                  lambda: SimpleNamespace(get=get), ZoneInfo("America/Denver"))
    assert asyncio.run(copier.step()) == 0
    broken[0] = False
    assert asyncio.run(copier.step()) == 2
    assert asyncio.run(copier.step()) == 0
    assert [r["day_id"] for r in rows] == ["2026-12-14", "2026-12-15"]
    assert [(r["correlation_id"], json.loads(r["payload"])["correlation_id"]) for r in rows] == [("trace-1", "trace-1"), (None, None)]
    events = [rest_transition({**r, "payload_json": r["payload"]}) for r in rows]
    assert [e.label for e in events] == ["circe went to rest", "circe is awake again: its heartbeats came back"]
    assert [e.event_id for e in events] == [r["event_id"] for r in rows], "a new id would be folded again every step"


def test_no_redis_copies_nothing_and_never_raises():
    def gone():
        raise RuntimeError("bus not connected")

    assert asyncio.run(RestTransitionCopier(lambda: None, gone, ZoneInfo("UTC")).step()) == 0

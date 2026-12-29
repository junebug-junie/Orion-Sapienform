"""relief_store: the learner's fold and write shape (needs-not-cost Patch 3)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from app import relief_store as rs

T0 = datetime(2026, 11, 1, tzinfo=timezone.utc)


def test_compute_folds_stored_rows_and_rows_for_matches_the_insert():
    heat = {"constraint": "heat", "unit": "c", "level": 31.0, "budget": 30.0, "budget_kind": "soft_line"}
    ticks = [{"generated_at": (T0 + timedelta(minutes=15 * i)).replace(tzinfo=None), "heat": heat, "energy": None,
              "lanes": {"lane:agent": "slack"}, "needs": None} for i in range(4 * 24 * 3)]
    inputs = {"ticks": ticks, "closes": [{"actor": "prime", "closed_at": T0 + timedelta(hours=30), "horizon_sec": 3600}],
              "hours": [], "prices": [], "msgs": [], "surprises": []}
    est, source, counts = rs.compute(inputs, lo=T0, hi=T0 + timedelta(days=3), tz=ZoneInfo("UTC"), allowance=30.0,
                                     family_lanes={"prime": []})
    assert counts["ticks"] == len(ticks) and counts["closes"] == 1
    # heat rebuilt from ticks; connection and surprise rebuilt (as all-rest / no-history) from empty reads.
    assert {e.need for e in est if e.status != "no_series"} == {"heat", "surprise"}
    # Needs with no series still get one row per family, marked no_series (never a test, never in BH).
    assert {e.need for e in est if e.status == "no_series"} == {"connection", "energy", "horizon", "learning"}
    assert source["connection"] == "none:reconstructed:chat_history_log"
    assert all(e.r == 0.0 for e in est)          # one close proves nothing
    rows = rs.rows_for(est, source, computed_at=T0, lo=T0, hi=T0 + timedelta(days=3))
    import re
    cols = [c.strip() for c in re.search(r"\(([^)]+)\)\s*VALUES", rs.INSERT_SQL, re.S).group(1).split(",")]
    assert set(rows[0]) == set(cols)


@pytest.mark.asyncio
async def test_learner_failure_is_recorded_not_raised():
    class Boom:
        def connection(self):
            raise RuntimeError("db down")

    loop = rs.ReliefLoop(pool_getter=lambda: Boom(), families_getter=lambda: None, tz="UTC", allowance=30.0,
                         interval_sec=0.01)
    import asyncio
    stop = asyncio.Event()
    task = asyncio.create_task(loop.run_forever(stop))
    await asyncio.sleep(0.05)
    stop.set()
    await asyncio.wait_for(task, 1)
    assert loop.last["error"].startswith("RuntimeError")


def test_the_learner_asks_for_surprises_at_the_bar_hunger_uses(monkeypatch):
    """A stated chance of exactly 10% scores ln 10 only by luck of the float path: hunger reads it with SURPRISE_BAR_FLOOR, so the learner does."""
    import asyncio
    from contextlib import asynccontextmanager
    from datetime import datetime, timezone

    from app import relief_store
    from orion.prime.hunger import SURPRISE_BAR_FLOOR

    asked = {}

    class Conn:
        @asynccontextmanager
        async def transaction(self): yield
        async def execute(self, *a): pass

    class Pool:
        @asynccontextmanager
        async def connection(self): yield Conn()

    async def rows(conn, sql, args):
        asked[sql] = args
        return []

    monkeypatch.setattr(relief_store, "_rows", rows)
    at = datetime(2026, 12, 25, tzinfo=timezone.utc)
    asyncio.run(relief_store.read_inputs(Pool(), lo=at, hi=at, own_kinds=[], registered_kinds=[]))
    assert asked[relief_store.SURPRISE_SQL]["bar"] == SURPRISE_BAR_FLOOR

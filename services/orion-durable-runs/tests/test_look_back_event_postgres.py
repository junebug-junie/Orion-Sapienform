"""The look_back_day row on a real Postgres: stored once, read back by its own query, and shown to the readers of Orion's now.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI does)."""
from __future__ import annotations

import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("psycopg")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.look_back_event import store_day  # noqa: E402
from orion.temporal_self.now import HELD_FROM_READERS, now_label  # noqa: E402

TZ, DAY, AT = "America/Denver", date(2026, 12, 20), datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc)


@pytest.mark.skipif(not os.getenv("ORION_ADMISSION_TEST_DSN"), reason="isolated ORION_ADMISSION_TEST_DSN required")
def test_it_is_stored_once_and_read_back_by_its_own_query():
    from app.temporal_self_sources import SourceReader
    from test_temporal_self_chronicle_postgres import with_db

    async def scenario(pool):
        store = SimpleNamespace(looked_back_at=lambda day: (["act_1", "act_2"], AT.isoformat()))
        assert await store_day(pool, store, DAY, TZ) is True and await store_day(pool, store, DAY, TZ) is False
        assert await store_day(pool, SimpleNamespace(looked_back_at=lambda day: None), DAY, TZ) is False
        _, events = await SourceReader(pool, TZ).read(AT, AT + timedelta(minutes=1), ticks=False, kinds=["look_back_day"])
        [event] = [e for e in events if e is not None]
        assert event.payload == {"day": "2026-12-20", "act_ids": ["act_1", "act_2"]} and event.related_refs == ["act:act_1", "act:act_2"]
        async with pool.connection() as conn:
            row = await (await conn.execute("SELECT * FROM temporal_self_event WHERE source_kind = 'look_back_day'")).fetchone()
        assert (row["event_id"], row["salience"], row["verdict"], row["label"]) == ("look_back_day:2026-12-20", None, None, event.label)
        assert now_label("look_back_day", label=row["label"], verdict=None, payload=row["payload_json"]).endswith(event.label)

    with_db(scenario)


def test_it_is_held_from_the_running_trial_alone():
    assert {o for o, kinds in HELD_FROM_READERS.items() if "look_back_day" in kinds} == {"curiosity"}

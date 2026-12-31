"""A change of mind on a real Postgres: orion-hub's row becomes one wordless event, and what each reader of it sees.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI does). Every sentence is invented."""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("POSTGRES_URI", os.getenv("ORION_ADMISSION_TEST_DSN") or "postgresql://unused")

from test_experience_graph_postgres import event, run_sql  # noqa: E402
from test_experience_now_postgres import REPO_ROOT, pytestmark, with_db  # noqa: E402, F401

TZ = "America/Denver"
INSERT = """INSERT INTO mind_change (change_id, node_key, kind, old_words, new_words, reason, made_by, run_id, between_from, between_to, event_ids, created_at)
VALUES (%s, 'prior:tea', %s, 'Tea cools fast', 'Tea cools slowly', 'I timed it', %s, %s, %s, %s, %s, %s)"""


def test_hubs_rows_become_wordless_events_and_an_added_reason_is_none():
    async def go(pool):
        from app.temporal_self_sources import SourceReader

        at = datetime.now(timezone.utc) - timedelta(minutes=30)
        lo, hi = at - timedelta(hours=1), at + timedelta(hours=1)

        async def read(**kw):
            _, events = await SourceReader(pool, TZ, **kw).read(lo, hi, ticks=False, kinds=["mind_change"])
            return events

        assert await read() == []                     # the table is not there yet: nothing fails
        async with pool.connection() as conn:
            await conn.execute((REPO_ROOT / "services/orion-sql-db/manual_migration_mind_change_v1.sql").read_text(), prepare=False)
        for n, (kind, by, run, about) in enumerate((("words", "run", "aaaaaa", ["curiosity_run:aaaaaa"]), ("closed", "unknown", None, []),
                                                    ("reason_added", "orion_dig", None, ["mind_change:mc_0"]))):
            await run_sql(pool, (INSERT, (f"mc_{n}", kind, by, run, at, at, about, at + timedelta(seconds=n))))
        events = await read()
        assert [(e.event_id, e.label) for e in events] == [("mind_change:mc_0", "changed a belief"),
                                                          ("mind_change:mc_1", "a belief was closed, by an unknown hand")]
        assert "Tea" not in "".join(e.model_dump_json() for e in events) and "timed" not in "".join(e.model_dump_json() for e in events)
        assert await read(exclude_kinds=("mind_change",)) == []
    with_db(go)


@pytest.mark.parametrize("on", [True, False])
def test_who_is_shown_one_and_nobody_is_while_it_is_off(monkeypatch, on):
    async def go(pool):
        import app.main as main

        at = datetime.now(timezone.utc) - timedelta(minutes=30)
        await event(pool, "mind_change:mc_0", at)
        await run_sql(pool, ("INSERT INTO experience_shown (shown_id, reader_organ, event_ids, since, shown_at, closed_at)"
                             " VALUES ('floor', 'prime_catchup', '{}', %s, %s, now())", (at, at - timedelta(days=1))))
        monkeypatch.setattr(main, "_checkpointer_cm", pool)
        monkeypatch.setattr(main._settings, "way_round_changes_enabled", on)

        async def told(organ):
            body = await main.temporal_self_now(organ, since=(at - timedelta(hours=1)).isoformat())
            return [i["event_id"] for i in body["items"]]

        async def list_of(knows):
            return [e["source_kind"] for e in (await main.temporal_self_catch_up(knows=knows))["episodes"]]

        assert await told("curiosity") == []          # held until issue #5679 closes
        assert await told("prime") == (["mind_change:mc_0"] if on else [])
        assert await list_of("mind_change") == (["mind_change"] if on else [])
        assert await list_of("who_told") == []         # an older orion-mind loses no page over it
    with_db(go)


def test_the_switch_is_off_unless_somebody_turns_it_on():
    from app.settings import Settings

    assert Settings.model_fields["way_round_changes_enabled"].default is False
    assert "\nWAY_ROUND_CHANGES_ENABLED=false\n" in (REPO_ROOT / "services/orion-durable-runs/.env_example").read_text()
    assert "WAY_ROUND_CHANGES_ENABLED=${WAY_ROUND_CHANGES_ENABLED:-false}" in (REPO_ROOT / "services/orion-durable-runs/docker-compose.yml").read_text()

"""A noticed feeling on a real Postgres: what Orion's now, Prime's in-order list and Orion's read login see of it.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI does)."""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("POSTGRES_URI", os.getenv("ORION_ADMISSION_TEST_DSN") or "postgresql://unused")

from test_experience_graph_postgres import event, run_sql  # noqa: E402
from test_experience_now_postgres import REPO_ROOT, pytestmark, with_db  # noqa: E402, F401

SAID = "Something in me leaned away from the long quiet."
VIEWS = REPO_ROOT / "scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql"


def noticed(tid: str, at: datetime, *, met: bool = True, words: str | None = None) -> dict:
    reached = [{"where": "run", "turn_id": f"turn-{tid}", "kind": "session_roundup", "at": at.isoformat()}] if met else []
    return {"transition_id": tid, "transition_event_id": f"feeling_transition:{tid}", "won_at": at.isoformat(), "at": at.isoformat(),
            "kind": "onset", "direction": "down", "causes": ["need_rising:horizon"], "reached": reached,
            "why_none": None if met else "no_run", "words": words, "words_turn_id": f"turn-{tid}" if words else None}


async def store(pool, payload: dict, at: datetime) -> None:
    from app.feeling_noticed_store import UPSERT_SQL, noticed_row

    async with pool.connection() as conn:
        await conn.execute(UPSERT_SQL, noticed_row(payload, "America/Denver"))
        await conn.execute("UPDATE temporal_self_event SET ingested_at = %s WHERE event_id = %s",
                           (at, f"feeling_noticed:{payload['transition_id']}"))


async def three_feelings(pool) -> datetime:
    """met: won and reached a run. missed: won and reached nobody. small: never won."""
    at = datetime.now(timezone.utc) - timedelta(minutes=30)
    for i, tid in enumerate(("met", "missed", "small")):
        await event(pool, f"feeling_transition:{tid}", at + timedelta(minutes=i), kind="onset", valence=-0.5, activation=0.4)
    await store(pool, noticed("met", at, words=SAID), at + timedelta(minutes=4))
    await store(pool, noticed("missed", at, met=False), at + timedelta(minutes=4))
    return at


@pytest.mark.parametrize("on", [True, False])
def test_the_now_tells_a_feeling_once(monkeypatch, on):
    async def go(pool):
        import app.main as main

        at = await three_feelings(pool)
        monkeypatch.setattr(main, "_checkpointer_cm", pool)
        monkeypatch.setattr(main._settings, "feeling_noticed_enabled", on)

        async def told(organ):
            body = await main.temporal_self_now(organ, since=(at - timedelta(hours=1)).isoformat())
            return {i["event_id"]: i["label"] for i in body["items"]}

        assert await told("curiosity") == {}  # held from the running trial
        # A win that reached nobody was not noticed: the change itself is still told.
        await run_sql(pool, "UPDATE temporal_self_event SET occurred_at = occurred_at - interval '9 days', ingested_at = ingested_at"
                            " - interval '9 days' WHERE source_ref = 'small'")
        now = await told("prime")
        assert set(now) == {"feeling_transition:missed", "feeling_noticed:met" if on else "feeling_transition:met"}
        assert any(SAID in text for text in now.values()) is on
    with_db(go)


@pytest.mark.parametrize("on", [True, False])
def test_primes_list_has_one_line_a_feeling(monkeypatch, on):
    async def go(pool):
        import app.main as main

        at = await three_feelings(pool)
        await run_sql(pool, ("INSERT INTO experience_shown (shown_id, reader_organ, event_ids, since, shown_at, closed_at)"
                             " VALUES ('floor', 'prime_catchup', '{}', %s, %s, now())", (at, at - timedelta(days=1))))
        await event(pool, "dream_day:before", at - timedelta(minutes=5))
        await event(pool, "dream_day:after", at + timedelta(minutes=9))
        monkeypatch.setattr(main, "_checkpointer_cm", pool)
        monkeypatch.setattr(main._settings, "feeling_noticed_enabled", on)
        page = await main.temporal_self_catch_up(knows="who_told,feeling_noticed")
        kinds = [e["source_kind"] for e in page["episodes"]]
        counted = sum(g["sensing"].get("feeling_transition", 0) for g in page["gaps"])
        if on:
            assert kinds == ["dream_day", "feeling_noticed", "dream_day"] and SAID in page["episodes"][1]["text"]
            assert counted == 2  # one shares its second with the noticed line, and a gap leaves its ends out
        else:
            assert kinds == ["dream_day", *["feeling_transition"] * 3, "dream_day"] and counted == 0
        older = await main.temporal_self_catch_up(knows="who_told")
        assert "feeling_noticed" not in [e["source_kind"] for e in older["episodes"]]
    with_db(go)


def test_orions_read_login_reads_the_words_back_and_the_counts():
    async def go(pool):
        at = await three_feelings(pool)
        async with pool.connection() as conn:
            schema = (await (await conn.execute("SELECT current_schema() AS s")).fetchone())["s"]
            await conn.execute("CREATE TABLE IF NOT EXISTS look_back_open (act_id text, cover_until timestamptz)")
            sql = VIEWS.read_text()
            view = sql[sql.index("CREATE OR REPLACE VIEW orion_scope.temporal_self_event AS"):]
            view = view[:view.index("now();") + 6].replace("orion_scope.temporal_self_event", "scoped_event").replace("public.", "")
            await conn.execute(view)
            await conn.execute("DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly')"
                               " THEN CREATE ROLE orion_readonly; END IF; END $$")
            await conn.execute(f'GRANT USAGE ON SCHEMA "{schema}" TO orion_readonly')
            await conn.execute("GRANT SELECT ON scoped_event TO orion_readonly")
            async with conn.transaction():
                await conn.execute("SET LOCAL ROLE orion_readonly")
                row = await (await conn.execute("SELECT payload_json FROM scoped_event WHERE event_id = 'feeling_noticed:met'")).fetchone()
            assert row["payload_json"]["words"] == SAID and row["payload_json"]["reached"][0]["turn_id"] == "turn-met"

            for name in ("v1", "no_limit_v1"):
                await conn.execute((REPO_ROOT / f"services/orion-sql-db/manual_migration_feeling_daily_rollup_{name}.sql").read_text(),
                                   prepare=False)
            await conn.execute("INSERT INTO feeling_daily_rollup (day_id, suppressed_by_cap) VALUES (%s, NULL)", (at.date(),))
            query = (REPO_ROOT / "scripts/analysis/feeling_noticed_reach.sql").read_text()
            got = await (await conn.execute(query)).fetchone()
        assert got == {"happened": 3, "won": 2, "reached_a_run": 1, "reached_a_chat": 0, "met": 1, "got_words": 1,
                       "held_back_today": "no limit"}
    with_db(go)


def test_switched_off_again_the_list_is_not_filled_with_the_changes_of_the_days_it_was_on(monkeypatch):
    async def go(pool):
        import app.main as main
        from app import feeling_store

        now = datetime.now(timezone.utc)
        on_day, off_day = now - timedelta(days=6), now - timedelta(days=2)
        tz = ZoneInfo(main._settings.orion_situation_timezone)
        await run_sql(pool, ("INSERT INTO experience_shown (shown_id, reader_organ, event_ids, since, shown_at, closed_at)"
                             " VALUES ('floor', 'prime_catchup', '{}', %s, %s, now())", (now, now - timedelta(days=9))))
        for i in range(14):
            await event(pool, f"feeling_transition:on{i}", on_day + timedelta(seconds=i), kind="onset", valence=-0.5, activation=0.4)
        await event(pool, "feeling_transition:off", off_day, kind="onset", valence=-0.5, activation=0.4)
        await event(pool, "dream_day:last", off_day + timedelta(minutes=1))
        monkeypatch.setattr(main, "_checkpointer_cm", pool)
        monkeypatch.setattr(main._settings, "feeling_noticed_enabled", False)

        assert await feeling_store.check_no_limit_migration(pool) is False  # no table at all
        assert await feeling_store.days_without_limit(pool, now) == set()   # and the list still comes
        migration = REPO_ROOT / "services/orion-sql-db"
        async with pool.connection() as conn:
            await conn.execute((migration / "manual_migration_feeling_daily_rollup_v1.sql").read_text(), prepare=False)
            assert await feeling_store.check_no_limit_migration(pool) is False
            await conn.execute((migration / "manual_migration_feeling_daily_rollup_no_limit_v1.sql").read_text(), prepare=False)
            assert await feeling_store.check_no_limit_migration(pool) is True
            for day, held in ((on_day, None), (off_day, 3)):
                await conn.execute("INSERT INTO feeling_daily_rollup (day_id, suppressed_by_cap) VALUES (%s, %s)",
                                   (day.astimezone(tz).date(), held))
        page = await main.temporal_self_catch_up(knows="who_told,feeling_noticed")
        assert [e["episode_id"] for e in page["episodes"]] == ["feeling_transition:off", "dream_day:last"] and page["remaining"] == 0
    with_db(go)

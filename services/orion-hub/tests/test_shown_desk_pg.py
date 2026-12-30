"""What Orion set for their own runs, against a real Postgres (issue #3291): the migration (twice), a choice from the acts
`dig shown` files to the prompt, a restart, a reason that lands late, and what happened since. Skipped without
ORION_TEST_PG_URI (a throwaway database: the test makes and drops its own schema). Made-up words only."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")

SQL = Path(__file__).resolve().parents[3] / "services/orion-sql-db"
MIGRATIONS = ["manual_migration_orion_shown_choice_v1.sql"] * 2 + ["manual_migration_curiosity_finding_register_v1.sql"]
# The columns of grammar_acts the copy reads (the live table has more).
GRAMMAR_ACTS = """CREATE TABLE grammar_acts (act_id varchar PRIMARY KEY, actor varchar, verb varchar, object_ref text,
  test_before text, session_id varchar, opened_at timestamptz, outcome_note text, created_at timestamptz DEFAULT now())"""


def _text(shown) -> str:
    return " ".join(shown.section("investigate", graph=True))


async def _file(conn, setting, level, why, at) -> str:
    """The act of one `dig shown set`, as the ledger stores it."""
    from orion.dig.shown import set_choice

    sent: list = []
    set_choice(setting, level, why, publish=sent.extend, now=at, session_id="turn-1", hub_reading=True)
    act, note = sent[0].act, sent[1].act.outcome.note
    await conn.execute("INSERT INTO grammar_acts (act_id, actor, verb, object_ref, test_before, session_id, opened_at, outcome_note) "
                       "VALUES ($1,$2,$3,$4,$5,$6,$7,$8)", act.act_id, act.actor, act.verb, act.object_ref, act.test_before, "turn-1", at, note)
    return act.act_id


@pytest.mark.asyncio
async def test_a_choice_from_the_act_to_the_run_and_back():
    asyncpg = pytest.importorskip("asyncpg")
    from orion.curiosity.shown import CHOICE_ROWS_IN_USE_SQL, READING_SQL
    from orion.dig.shown import WAITING_SQL
    from scripts.shown_desk import ShownDesk

    schema = "shown_test_" + uuid4().hex[:10]
    admin = await asyncpg.connect(DSN)
    await admin.execute(f'CREATE SCHEMA "{schema}"')
    pool = None
    try:
        pool = await asyncpg.create_pool(DSN, min_size=1, max_size=2, server_settings={"search_path": schema})
        desk = ShownDesk(pool_provider=lambda: pool)
        assert await desk.for_run("r0") is None        # no tables yet: a normal run
        async with pool.acquire() as conn:
            for name in MIGRATIONS:
                await conn.execute((SQL / name).read_text())
            await conn.execute(GRAMMAR_ACTS)
            assert await desk.for_run("r0") is None    # nothing ever set
            now = datetime.now(timezone.utc)
            act = await _file(conn, "feed", "off", "made-up reason", now - timedelta(hours=2))
            await conn.execute("UPDATE grammar_acts SET outcome_note = NULL WHERE act_id = $1", act)   # the close has not landed
            assert len(await conn.fetch(WAITING_SQL)) == 1

            shown = await desk.for_run("r1")
            assert shown.levels == {"feed": "off"} and "Your reason has not reached the table" in _text(shown)
            await desk.record_run("r1", "investigate", shown)
            await desk.record_run("r1", "investigate", shown)
            assert await conn.fetch(WAITING_SQL) == []
            await conn.execute("UPDATE grammar_acts SET outcome_note = 'shown feed off: made-up reason' WHERE act_id = $1", act)

            again = ShownDesk(pool_provider=lambda: pool)     # Hub restarted
            shown = await again.for_run("r2")
            text = _text(shown)
            assert shown.levels == {"feed": "off"} and 'Your reason: "made-up reason"' in text
            assert "1 curiosity run, 0 with a novelty score that can be compared" in text and "Too few" in text

            cols = {r["column_name"]: r for r in await conn.fetch(
                "SELECT column_name, data_type, is_nullable, column_default FROM information_schema.columns "
                "WHERE table_schema = $1 AND table_name = 'curiosity_finding_register'", schema)}

            async def scored(run_id, at, novelty):
                row = {"run_id": run_id, "line": "investigate", "created_at": at, "novelty": novelty}
                for name, c in cols.items():
                    if name not in row and c["is_nullable"] == "NO" and c["column_default"] is None:
                        row[name] = {"ARRAY": [], "jsonb": "{}", "integer": 0, "boolean": False, "double precision": 0.0,
                                     "timestamp with time zone": at}.get(c["data_type"], "x")
                keys = list(row)
                await conn.execute(f"INSERT INTO curiosity_finding_register ({', '.join(keys)}) VALUES "
                                   f"({', '.join(f'${i + 1}' for i in range(len(keys)))})", *row.values())

            for i in range(10):
                await scored(f"old{i}", now - timedelta(days=3), 0.6)
                await again.record_run(f"new{i}", "investigate", shown)
                await scored(f"new{i}", now, 0.4)
            await scored("ancient", now - timedelta(days=60), 0.9)
            text = _text(await again.for_run("r3"))
            assert "11 curiosity runs, 10 with a novelty score that can be compared. Middle score 0.40, and 0.60 over the 10 scored runs" in text
            assert "does not show the cause" in text

            # the stamp: fresh now, old once Hub has stopped reading, and then the stance line has no rows
            assert await conn.fetch(READING_SQL) and len(await conn.fetch(CHOICE_ROWS_IN_USE_SQL)) == 1
            await conn.execute("UPDATE orion_shown_desk SET read_at = now() - interval '6 minutes'")
            assert not await conn.fetch(READING_SQL) and not await conn.fetch(CHOICE_ROWS_IN_USE_SQL)

            await _file(conn, "feed", "normal", None, now)    # undo
            shown = await again.for_run("r4")
            assert shown.levels == {} and "normal since" in _text(shown)
            card = await again.card()
            assert card["changed"] == 0 and card["history_total"] == 2 and card["history"][0]["level"] == "normal"
            await conn.execute("DROP TABLE orion_shown_choice")
            assert await again.for_run("r5") is None   # unreadable: a normal run
    finally:
        if pool is not None:
            await pool.close()
        await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
        await admin.close()

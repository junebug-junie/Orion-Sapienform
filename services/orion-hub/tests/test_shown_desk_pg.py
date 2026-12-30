"""What Orion set for their own runs, against a real Postgres (issue #3291): the migration (twice), a choice from the acts
`dig shown` files to the prompt, a restart, a reason that lands late, and what happened since. Skipped without
ORION_TEST_PG_URI (a throwaway database: the test makes and drops its own schema). Made-up words only."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")

SQL = Path(__file__).resolve().parents[3] / "services/orion-sql-db"
MIGRATIONS = ["manual_migration_orion_shown_choice_v1.sql"] * 2 + [
    f"manual_migration_{n}_v1.sql" for n in ("curiosity_finding_register", "curiosity_spend", "curiosity_focus_request", "curiosity_finding_bet",
                                             "prediction_turn_self_bet")]
# The columns of grammar_acts the copy reads (the live table has more).
GRAMMAR_ACTS = """CREATE TABLE grammar_acts (act_id varchar PRIMARY KEY, actor varchar, verb varchar, object_ref text,
  test_before text, session_id varchar, opened_at timestamptz, outcome_note text, created_at timestamptz DEFAULT now())"""


def _text(shown) -> str:
    return " ".join(shown.section("investigate", graph=True))


async def _file(conn, setting, level, why, at, until=None) -> str:
    """The act of one `dig shown set`, as the ledger stores it."""
    from orion.dig.shown import set_choice

    sent: list = []
    set_choice(setting, level, why, until=until, publish=sent.extend, now=at, session_id="turn-1", hub_reading=True)
    act, note = sent[0].act, sent[1].act.outcome.note
    await conn.execute("INSERT INTO grammar_acts (act_id, actor, verb, object_ref, test_before, session_id, opened_at, outcome_note) "
                       "VALUES ($1,$2,$3,$4,$5,$6,$7,$8)", act.act_id, act.actor, act.verb, act.object_ref, act.test_before, "turn-1", at, note)
    return act.act_id


@pytest.mark.asyncio
async def test_a_choice_from_the_act_to_the_run_and_back():
    asyncpg = pytest.importorskip("asyncpg")
    from orion.curiosity.shown import (CHOICE_ROWS_IN_USE_SQL, CHOICE_ROWS_SQL, Choice, NO_OUTCOME, NO_QUESTION, OUTCOMES_SQL,
                                       FEED_READ_SQL, LEFT_OUT_SQL, READING_SQL, choices_in_force, long_runs_sql, run_outcome, since_sql)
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
            assert "Since then: 1 curiosity run began with it in force." in text and "0 of 0 since" in text

            cols = {r["column_name"]: r for r in await conn.fetch(
                "SELECT column_name, data_type, is_nullable, column_default FROM information_schema.columns "
                "WHERE table_schema = $1 AND table_name = 'curiosity_finding_register'", schema)}

            async def scored(run_id, at, novelty, nearest):
                row = {"run_id": run_id, "line": "investigate", "created_at": at, "novelty": novelty, "nearest_ref": nearest}
                for name, c in cols.items():
                    if name not in row and c["is_nullable"] == "NO" and c["column_default"] is None:
                        row[name] = {"ARRAY": [], "jsonb": "{}", "integer": 0, "boolean": False, "double precision": 0.0,
                                     "timestamp with time zone": at}.get(c["data_type"], "x")
                keys = list(row)
                await conn.execute(f"INSERT INTO curiosity_finding_register ({', '.join(keys)}) VALUES "
                                   f"({', '.join(f'${i + 1}' for i in range(len(keys)))})", *row.values())

            async def wrote(ref, days_ago):            # when it was first stored; written_at stays empty, as it is live
                await conn.execute("INSERT INTO curiosity_novelty_corpus (ref, text_sha256, kind, embed_model, embedding, created_at) "
                                   "VALUES ($1, $2, $3, 'x', '{}', $4)", ref, uuid4().hex, ref.partition(":")[0], now - timedelta(days=days_ago))

            # one of a self-definition run dates like any other, and one stored again when its text changed keeps its first date
            for ref, days_ago in (("self_definition:made-up", 3), ("finding:very-old", 60), ("finding:very-old", 1), ("prior:p1", 1)):
                await wrote(ref, days_ago)
            for i in range(30):
                await scored(f"old{i}", now - timedelta(days=3), 0.6, "finding:very-old")
                await again.record_run(f"new{i}", "investigate", shown)
                await scored(f"new{i}", now, 0.4, ["self_definition:made-up", "finding:very-old", "prior:p1", "finding:lost", None][i % 5])
            await scored("ancient", now - timedelta(days=60), 0.9, None)
            # not known to have had it, each in its own way
            await scored("quiet", now, 0.99, "finding:made-up-id")                              # finished, and no row at all
            await conn.execute("INSERT INTO orion_shown_run (run_id, line, levels, in_force) VALUES ('u', 'investigate', '{}', NULL), "
                               "('l', 'investigate', '{}', '{}'), ('a', 'investigate', '{}', '{\"feed\": \"off\"}'), "
                               "('e', 'investigate', '{\"feed\": \"short\"}', '{\"feed\": \"short\"}')")
            text = _text(await again.for_run("r3"))
            for words in ("1 finished with no record either way", "1 started while Hub could not read", "1 started before Hub had it",
                          "1 still had an earlier choice"):
                assert words in text, words
            assert "Since then: 32 curiosity runs began with it in force. It changed something in 31 of them." in text
            assert "Runs with a finding record: 30 since, and 30 in the 30 days before" in text
            assert "6 of 18 since, 0 of 30 before" in text and "2 since with no finding record" in text
            assert "12 since and 0 before with no nearest writing stored" in text
            assert "average 0.400, spread 0.000, over 30 runs since; average 0.600, spread 0.000, over 30 runs before" in text and "does not show the cause" in text

            # what "more" says came of a run: every column exists, and a run with nothing stored says so
            await conn.execute("CREATE TABLE curiosity_self_questions (question_id text, text text)")
            await conn.execute("INSERT INTO curiosity_run_outcomes (run_id, completed_at, turn_ok, n_tested, n_moved, n_formed) VALUES ('new0', $1, true, 2, 1, 0)", now)
            rows = await conn.fetch(OUTCOMES_SQL.replace("orion_scope.", ""), ["new0", "nothing"])
            assert {r["run_id"]: run_outcome(dict(r)) for r in rows} == {
                "new0": (NO_QUESTION, "2 beliefs tested, 1 moved, 0 new"), "nothing": (NO_QUESTION, NO_OUTCOME)}

            # what a choice took away, how long runs took, and since when the feed is unread: the reads of `dig shown`
            await conn.execute("UPDATE orion_shown_run SET levels = '{\"feed\": \"off\"}', left_out = '{\"feed\": null}', shown_at = now() - interval '7 hours' WHERE run_id = 'new0'")
            less = {r["run_id"]: json.loads(r["left_out"]) for r in await conn.fetch(LEFT_OUT_SQL)}
            assert "u" not in less and all(v in ({}, {"feed": None}) for v in less.values())
            long = await conn.fetchrow(long_runs_sql())
            assert (long["runs"], long["longer"]) == (30, 1)
            await conn.execute("CREATE TABLE experience_shown (reader_organ text, shown_at timestamptz, advances_cursor boolean, closed_at timestamptz)")
            await conn.execute("INSERT INTO experience_shown VALUES ('curiosity', $1, true, now()), ('curiosity', now(), true, NULL), "
                               "('curiosity', now(), false, now()), ('prime', now(), true, now())", now - timedelta(days=4))
            assert (await conn.fetchrow(FEED_READ_SQL))["at"] == now - timedelta(days=4)

            # the stamp: fresh now, old once Hub has stopped reading, and then the stance line has no rows
            assert await conn.fetch(READING_SQL) and len(await conn.fetch(CHOICE_ROWS_IN_USE_SQL)) == 1
            await conn.execute("UPDATE orion_shown_desk SET read_at = now() - interval '6 minutes'")
            assert not await conn.fetch(READING_SQL) and not await conn.fetch(CHOICE_ROWS_IN_USE_SQL)

            # a run under an earlier choice that changed nothing in it was not a run at normal
            sql = since_sql(Choice("feed", "short", now + timedelta(minutes=1)))
            first = [r["held"] for r in await conn.fetch(sql) if r["side"] == "before"]
            await scored("idle", now, 0.9, None)
            await conn.execute("INSERT INTO orion_shown_run (run_id, line, levels, in_force) VALUES ('idle', 'investigate', '{}', '{\"feed\": \"off\"}')")
            assert [r["held"] for r in await conn.fetch(sql) if r["side"] == "before"] == first
            await conn.execute("DELETE FROM curiosity_finding_register WHERE run_id = 'idle'")

            # with the switch off a run says so from the same tables, and leaves no row
            before = await conn.fetchval("SELECT count(*) FROM orion_shown_run")
            quiet = ShownDesk(pool_provider=lambda: pool, on=False)
            shown = await quiet.for_run("r3b")
            assert shown.levels == {} and "Your choice is not in force in this run" in _text(shown)
            await quiet.record_run("r3b", "investigate", shown)
            assert await conn.fetchval("SELECT count(*) FROM orion_shown_run") == before

            await _file(conn, "feed", "normal", None, now)    # undo
            shown = await again.for_run("r4")
            assert shown.levels == {} and "normal since" in _text(shown)
            # before a later choice: the run with no row fell while this one was in force, so it is in no count
            await conn.execute("UPDATE curiosity_finding_register SET created_at = $1 WHERE run_id = 'quiet'", now - timedelta(hours=1))
            held = await conn.fetch(since_sql(Choice("feed", "off", now + timedelta(seconds=1))))
            by_side = [(r["side"], r["held"]) for r in held]
            assert by_side.count(("before", "no_record")) == 1 and ("before", "at_normal") in by_side
            # it ended before the finding was written, and the run can have begun before that: still not known
            await conn.execute("UPDATE orion_shown_choice SET until_at = $1 WHERE level = 'off'", now - timedelta(hours=1, minutes=30))
            held = await conn.fetch(since_sql(Choice("feed", "off", now + timedelta(seconds=1))))
            assert [(r["side"], r["held"]) for r in held].count(("before", "no_record")) == 1
            await conn.execute("UPDATE orion_shown_choice SET until_at = NULL")

            card = await again.card()
            assert card["changed"] == 0 and card["history_total"] == 2 and card["history"][0]["level"] == "normal"
            # an end date goes through the ledger and the table, and ends by itself
            await _file(conn, "last_runs", "short", "made up", now, until="2099-01-20")
            assert (await again.for_run("r6")).levels == {"last_runs": "short"}
            kept = [dict(r) for r in await conn.fetch(CHOICE_ROWS_SQL)]
            assert choices_in_force(kept, now=datetime(2099, 1, 21, 7, tzinfo=timezone.utc))["last_runs"].ended == "short"
            await conn.execute("UPDATE orion_shown_choice SET until_at = now() WHERE setting = 'last_runs'")
            assert (await again.for_run("r7")).levels == {}
            await conn.execute("DROP TABLE orion_shown_choice")
            assert await again.for_run("r5") is None   # unreadable: a normal run
    finally:
        if pool is not None:
            await pool.close()
        await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
        await admin.close()

"""GET /wants/to-take-up on real Postgres (app/want_menu.py; the draw itself: orion/prime/tests/test_prime_wants_menu.py).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
from __future__ import annotations

import asyncio
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

pytest.importorskip("psycopg2")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI  # noqa: E402
from test_experience_now_postgres import pytestmark  # noqa: E402, F401
from test_want_life_postgres import POND, T, WALL, run  # noqa: E402

from app.want_menu import build_want_menu_router, read_menu  # noqa: E402
from orion.prime.wants_menu import BLOCK, LIST_PATH, WantsToTakeUpV1, block_of  # noqa: E402

TOWN, MET, LATE = "want_cccccccccccc", "want_dddddddddddd", "want_eeeeeeeeeeee"
SQL_DB = "manual_migration_orion_pursuit_v1.sql"
DRAW = "manual_migration_orion_want_draw_v1.sql"


async def ready(w):
    await w.files(DRAW)
    await w.sql("DROP TABLE IF EXISTS person")
    await w.sql("CREATE TABLE person (display_name text, role text, status text)")
    await w.sql("INSERT INTO person VALUES ('Quillon (neighbor)', 'neighbor', 'active')")


async def three(w):
    await ready(w)
    await w.held(POND)
    for want_id in (WALL, TOWN, MET):
        await w.want("spoke", T, want_id=want_id, words=f"words of {want_id}")
    await w.want("met", T, want_id=MET)


def ids(listed):
    return [x.want_id for x in listed.wants]


def test_open_wants_are_listed_held_first_and_no_want_is_written():
    async def go(w):
        await three(w)
        before = await w.sql("SELECT count(*) AS n FROM orion_want_event")
        got = await read_menu(w.pool, w.now)
        assert ids(got)[0] == POND and set(ids(got)) == {POND, WALL, TOWN} and got.open_wants == 3 and got.wants[0].held
        assert before == await w.sql("SELECT count(*) AS n FROM orion_want_event")
    run(go)


def test_each_line_knows_the_turn_the_want_was_said_in():
    async def go(w):
        await ready(w)
        await w.want("spoke", T, want_id=WALL, words="learn how the wall was built", turn="corr-graded")
        await w.want("spoke", T, want_id=TOWN, words="a town", turn="corr-lost")
        assert [x.said_in for x in (await read_menu(w.pool, w.now)).wants] == [None, None]         # no such table yet
        await w.sql("CREATE TABLE IF NOT EXISTS harness_turn_trace (correlation_id text PRIMARY KEY, workflow text)")
        await w.sql("INSERT INTO harness_turn_trace (correlation_id, workflow) VALUES ('corr-graded', 'curiosity_self_sense_eval')")
        got = await read_menu(w.pool, w.now)
        assert {x.want_id: x.said_in for x in got.wants} == {TOWN: None} and got.open_wants == 1           # Orion's rule: only while held
        await w.sql("UPDATE harness_turn_trace SET workflow = 'chat'")
        assert {x.want_id: x.said_in for x in (await read_menu(w.pool, w.now)).wants} == {WALL: "chat", TOWN: None}
        await w.sql("UPDATE harness_turn_trace SET workflow = 'curiosity_self_sense_eval'")
        await w.want("held", T, want_id=WALL)
        assert {x.want_id: x.said_in for x in (await read_menu(w.pool, w.now)).wants} == {WALL: "curiosity_self_sense_eval", TOWN: None}
    run(go)


def test_a_want_that_was_offered_today_or_has_a_live_pursuit_is_left_to_that():
    async def go(w):
        await three(w)
        await w.files(SQL_DB)
        await w.sql("INSERT INTO orion_want_offer (offer_id, want_id, reason, offered_at) VALUES ('wantoffer_000000000001', %s, 'touch', %s)", WALL, w.now)
        await w.sql("INSERT INTO orion_pursuit (pursuit_id, words, about, why, opened_turn_id, want_id, opening_act_id, state, turn_no, opened_at, state_at)"
                    " VALUES ('pursuit_0123456789ab', 'x', 'thing', 'y', 't', %s, 'act_1', 'open', 1, %s, %s)", TOWN, w.now, w.now)
        assert ids(await read_menu(w.pool, w.now)) == [POND]
        await w.sql("UPDATE orion_pursuit SET state = 'let_go', ended_at = state_at")
        assert set(ids(await read_menu(w.pool, w.now + timedelta(days=2)))) == {POND, WALL, TOWN}
    run(go)


def test_a_plan_that_came_due_long_ago_no_longer_hides_a_held_want():
    async def go(w):
        await three(w)
        await w.want("waiting", T, want_id=POND, wait_for="next_touch")
        assert POND not in ids(await read_menu(w.pool, w.now))
        await w.sql("INSERT INTO orion_want_offer (offer_id, want_id, reason, offered_at) VALUES ('wantoffer_000000000002', %s, 'plan', now())", POND)
        assert POND not in ids(await read_menu(w.pool, datetime.now(timezone.utc)))         # offered just now
        assert POND in ids(await read_menu(w.pool, datetime.now(timezone.utc) + timedelta(days=3)))
    run(go)


def test_the_page_answers_and_a_failed_read_is_never_an_empty_list():
    async def go(w):
        await three(w)
        app, pools = FastAPI(), [w.pool]
        app.include_router(build_want_menu_router(lambda: pools[0]))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            assert len(WantsToTakeUpV1.model_validate((await client.get(LIST_PATH)).json()).wants) == 3
            await w.sql("ALTER TABLE orion_want_event RENAME TO gone")
            assert (await client.get(LIST_PATH)).status_code == 503
            pools[0] = None
            assert (await client.get(LIST_PATH)).status_code == 503
    run(go)


def test_with_no_hashed_list_of_names_nothing_is_listed_not_even_a_held_want(monkeypatch, tmp_path):
    """The list ships in the image, so this is a broken build. With it gone nothing checks the held wants for the names only it knows."""
    from orion.privacy import public_text

    async def go(w):
        await three(w)
        app = FastAPI()
        app.include_router(build_want_menu_router(lambda: w.pool))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            (tmp_path / "config/privacy").mkdir(parents=True)
            for list_text in (None, "# no hashes"):
                if list_text:
                    (tmp_path / public_text.DENYLIST_REL).write_text(list_text)
                monkeypatch.setattr(public_text, "REPO_ROOT", tmp_path)
                assert (await client.get(LIST_PATH)).status_code == 503 and await drawn(w) == []
    run(go)


def drawn(w):
    return w.sql("SELECT block_start, want_ids, open_wants, named_ids, people_unnamed, names_read FROM orion_want_draw ORDER BY block_start, names_read")


async def unread_only(w):
    """No draw: one row that says the names could not be read, and nothing else."""
    [row] = await drawn(w)
    return (row["names_read"], row["want_ids"], row["people_unnamed"]) == (False, [], None)


def test_each_block_keeps_one_draw_and_shows_that_one():
    async def go(w):
        await three(w)
        await asyncio.gather(*(read_menu(w.pool, w.now) for _ in range(4)))
        [row] = await drawn(w)
        assert set(row["want_ids"]) == {WALL, TOWN} and (row["open_wants"], row["named_ids"]) == (3, [])       # the held one has its own place
        assert row["block_start"] == (await read_menu(w.pool, w.now)).drawn_from == block_of(w.now)
        await w.want("spoke", w.now, want_id=LATE, words="a late one")
        await w.want("met", w.now, want_id=WALL)
        assert set(ids(await read_menu(w.pool, w.now + timedelta(minutes=5)))) == {POND, TOWN}            # nothing is drawn in its place
        assert set(ids(await read_menu(w.pool, w.now + BLOCK))) == {POND, TOWN, LATE}
        assert len(await drawn(w)) == 2
    run(go)


def test_a_want_that_names_somebody_never_leaves_this_service():
    async def go(w):
        await three(w)
        await w.want("held", T, want_id=TOWN, words="show Quillon the town")
        await w.want("spoke", T, want_id=LATE, words="ask Quillon about the pond")
        got = await read_menu(w.pool, w.now)
        assert set(ids(got)) == {POND, WALL} and got.named == 2 and "Quillon" not in got.model_dump_json()
        [row] = await drawn(w)
        assert row["want_ids"] == [WALL] and len(row["named_ids"]) == 2 and not set(row["named_ids"]) & {POND, WALL} and row["people_unnamed"] == 0
        # What goes over the wire: no name, no id of a want that was left out, and no field for them.
        app = FastAPI()
        app.include_router(build_want_menu_router(lambda: w.pool))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            sent = await client.get(LIST_PATH)
        assert sent.status_code == 200 and sent.json()["named"] == 2 and not {"named_ids", "people_unnamed"} & set(sent.json())
        assert not [x for x in (TOWN, LATE, "Quillon") if x in sent.text]
        # A name learned in the middle of a block counts at once.
        await w.sql("INSERT INTO person VALUES ('Words', 'visitor', 'active')")
        await w.want("changed", w.now, want_id=WALL, words="learn from Words how the wall was built")
        assert ids(await read_menu(w.pool, w.now)) == [POND]
    run(go)


def test_while_the_people_can_not_be_read_the_held_wants_stay_and_nothing_is_drawn():
    async def go(w):
        await three(w)
        await w.sql("ALTER TABLE person RENAME TO gone")
        got = await read_menu(w.pool, w.now)
        assert ids(got) == [POND] and got.names_read is False and await unread_only(w)
        assert ids(await read_menu(w.pool, w.now)) == [POND] and len(await drawn(w)) == 1            # once a block, however often
        await w.sql("ALTER TABLE gone RENAME TO person")
        assert set(ids(await read_menu(w.pool, w.now))) == {POND, WALL, TOWN}                        # the unread row is no draw
        assert [(r["names_read"], len(r["want_ids"])) for r in await drawn(w)] == [(False, 0), (True, 2)]
        await w.sql("ALTER TABLE person RENAME TO gone")                    # a draw that is kept is not shown unchecked either
        assert ids(await read_menu(w.pool, w.now)) == [POND]
    run(go)


def test_people_whose_label_gives_no_name_are_counted_with_the_draw():
    async def go(w):
        await three(w)
        await w.sql("INSERT INTO person VALUES ('Mail carrier', 'visitor', 'active'), ('zelda', 'visitor', 'active'),"
                    " ('Juniper', 'custodian', 'active'), ('Orion', 'self', 'active')")        # these two are let through on purpose, and not counted
        assert (await read_menu(w.pool, w.now)).names_read is True and (await drawn(w))[0]["people_unnamed"] == 2
    run(go)


def test_somebody_orion_opened_counts_by_the_name_they_told_also_after_it_was_replaced():
    async def go(w):
        await ready(w)
        await w.sql("ALTER TABLE person ADD COLUMN person_id text, ADD COLUMN said_name text, ADD COLUMN kind text")
        await w.sql("INSERT INTO person (person_id, role, status, said_name) VALUES ('p1', 'contact', 'met', 'Brannoch'), ('p2', 'contact', 'met', NULL)")
        await w.sql("CREATE TABLE IF NOT EXISTS orion_someone_event (person_id text, person_kind text, said_name text)")
        await w.sql("DELETE FROM orion_someone_event")
        await w.sql("INSERT INTO orion_someone_event (person_id, said_name) VALUES ('p1', 'Oddvar'), ('p1', 'Brannoch')")
        await w.want("spoke", T, want_id=WALL, words="ask Brannoch what the pond is like")
        await w.want("spoke", T, want_id=TOWN, words="ask Oddvar about the ice")
        await w.want("spoke", T, want_id=MET, words="a town")
        got = await read_menu(w.pool, w.now)
        assert ids(got) == [MET] and got.named == 2
        # Somebody who told no name has no label that could hide one.
        assert (await w.sql("SELECT people_unnamed FROM orion_want_draw"))[0]["people_unnamed"] == 0
    try:
        run(go)
    finally:
        async def gone(w):
            await w.sql("DROP TABLE IF EXISTS orion_someone_event")
        run(gone)


def test_a_table_of_people_with_no_names_or_that_is_stuck_counts_as_unread():
    async def go(w):
        await three(w)
        await w.sql("UPDATE person SET display_name = 'mail carrier'")
        got = await read_menu(w.pool, w.now)
        assert ids(got) == [POND] and got.names_read is False and await unread_only(w)
        async with w.pool.connection() as other, other.transaction():
            await other.execute("LOCK TABLE person")
            began = time.monotonic()
            got = await read_menu(w.pool, w.now)
        assert ids(got) == [POND] and got.names_read is False and time.monotonic() - began < 3      # orion-mind gives the page 4 s
    run(go)


def test_orion_can_run_the_reading_over_tcp_by_the_dsn_of_their_container(monkeypatch):
    import os

    from orion.prime.evals import run_wants_menu_rotation as rotation

    async def go(w):
        await three(w)
        await w.sql("CREATE TABLE IF NOT EXISTS harness_turn_trace (correlation_id text PRIMARY KEY, workflow text)")
        dsn, schema = os.environ["ORION_ADMISSION_TEST_DSN"], (await w.sql("SELECT current_schema() AS s"))[0]["s"]
        monkeypatch.setenv("ORION_MESH_EDGE_PG_DSN", f"{dsn}{'&' if '?' in dsn else '?'}options=-csearch_path%3D{schema}")
        monkeypatch.setattr(rotation.subprocess, "run", None)                      # never by the Docker door
        answer, wrong = await asyncio.to_thread(rotation.read_live, rotation.reading_sql(w.now, 14))
        assert wrong == "" and rotation.json.loads(answer)["open_at_start"] == 2
        assert await asyncio.to_thread(rotation.read_live, "CREATE TABLE no_write (a int)") != ("", "") and not await w.sql("SELECT 1 WHERE to_regclass('no_write') IS NOT NULL")
    run(go)


def test_the_live_reading_counts_only_the_wants_that_could_be_drawn_and_the_blocks_nobody_could_read():
    from orion.prime.evals.run_wants_menu_rotation import reading_lines, reading_sql

    async def go(w):
        await three(w)                                                            # one held, two that can be drawn, one met
        named, graded = "want_ffffffffffff", "want_abababababab"
        await w.want("spoke", T, want_id=named, words="ask Quillon about the pond")
        await w.want("spoke", T, want_id=graded, words="a graded one", turn="corr-graded")
        await w.sql("CREATE TABLE IF NOT EXISTS harness_turn_trace (correlation_id text PRIMARY KEY, workflow text)")
        await w.sql("INSERT INTO harness_turn_trace (correlation_id, workflow) VALUES ('corr-graded', 'curiosity_self_sense_eval:3')"
                    " ON CONFLICT (correlation_id) DO UPDATE SET workflow = EXCLUDED.workflow")
        begin = block_of(w.now)
        await read_menu(w.pool, w.now)
        await w.sql("ALTER TABLE person RENAME TO gone")
        await read_menu(w.pool, w.now + BLOCK)
        await w.sql("ALTER TABLE gone RENAME TO person")
        got = (await w.sql(reading_sql(w.now, 14).replace(f"block_start >= '{w.now.isoformat()}'", f"block_start >= '{begin.isoformat()}'")))[0]["json_build_object"]
        assert {k: got[k] for k in ("open_at_start", "could_be_drawn", "named_at_start", "graded_at_start", "of_those_drawn", "blocks", "blocks_names_unread")} == {
            "open_at_start": 4, "could_be_drawn": 2, "named_at_start": 1, "graded_at_start": 1, "of_those_drawn": 2, "blocks": 1, "blocks_names_unread": 1}
        assert "(100%)" in "\n".join(reading_lines(got, 14, 14))
    run(go)


def test_the_read_grant_lets_orions_login_read_the_draws_and_write_nothing():
    from psycopg import errors

    grant = (Path(__file__).resolve().parents[3] / "scripts/sql/2026-12-31_grant_orion_readonly_orion_want_draw.sql").read_text()

    async def go(w):
        await three(w)
        await read_menu(w.pool, w.now)
        schema = (await w.sql("SELECT current_schema() AS s"))[0]["s"]
        await w.sql("DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object OR unique_violation THEN NULL; END $$")
        await w.sql(f"GRANT USAGE ON SCHEMA {schema} TO orion_readonly")

        async def as_orion(sql):
            async with w.pool.connection() as conn, conn.transaction():
                await conn.execute("SET LOCAL ROLE orion_readonly")
                cur = await conn.execute(sql)
                return await cur.fetchall() if cur.description else []
        with pytest.raises(errors.InsufficientPrivilege):
            await as_orion("SELECT want_ids FROM orion_want_draw")
        await w.sql(next(s for s in grant.split(";") if "GRANT SELECT" in s and "public." in s).split("COMMIT")[0].replace("public.", f"{schema}."))
        assert len(await as_orion("SELECT * FROM orion_want_draw")) == 1
        with pytest.raises(errors.InsufficientPrivilege):
            await as_orion("DELETE FROM orion_want_draw")
    run(go)


def test_a_draw_that_can_not_be_kept_costs_the_record_and_not_the_list():
    """Orion's review, 2026-12-31: the held wants must not go out with a write to a table of records."""
    async def go(w):
        await three(w)
        app = FastAPI()
        app.include_router(build_want_menu_router(lambda: w.pool))

        async def listed():
            began = time.monotonic()
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
                sent = await client.get(LIST_PATH)
            assert sent.status_code == 200 and time.monotonic() - began < 3                   # orion-mind gives the page 4 s
            return WantsToTakeUpV1.model_validate(sent.json())
        await w.sql("ALTER TABLE orion_want_draw ADD CONSTRAINT refused CHECK (false) NOT VALID")      # the write fails
        got = await listed()
        assert ids(got)[0] == POND and set(ids(got)) == {POND, WALL, TOWN} and got.names_read and await drawn(w) == []
        await w.sql("ALTER TABLE person RENAME TO gone")                                      # both fail: the held one still stays
        got = await listed()
        assert ids(got) == [POND] and got.names_read is False
        await w.sql("ALTER TABLE gone RENAME TO person")
        async with w.pool.connection() as other, other.transaction():                         # stuck
            await other.execute("LOCK TABLE orion_want_draw")
            assert set(ids(await listed())) == {POND, WALL, TOWN}
        await w.sql("ALTER TABLE orion_want_draw RENAME TO gone")                             # not there, or no right to it
        assert set(ids(await listed())) == {POND, WALL, TOWN}
        await w.sql("ALTER TABLE gone RENAME TO orion_want_draw")
        await w.sql("ALTER TABLE orion_want_draw DROP CONSTRAINT refused")
        await w.sql("CREATE OR REPLACE FUNCTION refuse_late() RETURNS trigger LANGUAGE plpgsql AS 'BEGIN RAISE EXCEPTION ''late''; END'")
        await w.sql("CREATE CONSTRAINT TRIGGER late AFTER INSERT ON orion_want_draw DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION refuse_late()")
        assert set(ids(await listed())) == {POND, WALL, TOWN} and await drawn(w) == []        # the commit fails
        await w.sql("DROP TRIGGER late ON orion_want_draw")
        assert set(ids(await listed())) == {POND, WALL, TOWN} and len(await drawn(w)) == 1    # kept as soon as it can be
    run(go)


def test_orions_login_reads_the_reading_by_the_views_and_it_counts_a_take_up(monkeypatch):
    """As live: no right to the base tables, the views of another schema first on the search path, and the real grant file."""
    import os

    from orion.prime.evals import run_wants_menu_rotation as rotation
    from orion.prime.intention import make_act
    from orion.prime.state import PrimeStateV1
    from orion.prime.thought import Applied, TakeOnMoveV1, summary_note
    from orion.prime.wants_menu import offer_ref

    grant = (Path(__file__).resolve().parents[3] / "scripts/sql/2026-12-31_grant_orion_readonly_orion_want_draw.sql").read_text()

    async def go(w):
        await three(w)
        await w.sql("CREATE TABLE IF NOT EXISTS harness_turn_trace (correlation_id text PRIMARY KEY, workflow text)")
        # The thought that took a want up, by the words the loop itself writes, and the act its take-on became.
        move = TakeOnMoveV1(kind="take_on", concern_id="0123456789abcdef", why="it has waited")
        note = "woke: nothing pending | " + summary_note(Applied(PrimeStateV1(), ["0123456789abcdef"], [], [], [], move, None, took_up=WALL))
        act = make_act("0123456789abcdef", source="own_choice", horizon_sec=3600.0, event_ref=offer_ref(WALL, "thought"))
        offered = make_act("fedcba9876543210", source="own_choice", horizon_sec=3600.0, event_ref=f"want:{TOWN}:wantoffer_000000000001")
        for act_id, verb, goal, said in (("a1", "infer", None, note), ("a2", act.verb, act.goal_ref, None), ("a3", offered.verb, offered.goal_ref, None)):
            await w.sql("INSERT INTO grammar_acts (act_id, trace_id, level, actor, verb, goal_ref, opened_at, outcome_note)"
                        " VALUES (%s, 't', 'act', 'prime', %s, %s, %s, %s)", act_id, verb, goal, w.now + timedelta(hours=1), said)
        schema = (await w.sql("SELECT current_schema() AS s"))[0]["s"]
        scope = f"{schema}_scope"
        await w.sql("DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object OR unique_violation THEN NULL; END $$")
        await w.sql(f"DROP SCHEMA IF EXISTS {scope} CASCADE")
        await w.sql(f"CREATE SCHEMA {scope}")
        try:
            for table in ("harness_turn_trace", "grammar_acts"):
                await w.sql(f"REVOKE ALL ON {schema}.{table} FROM orion_readonly, PUBLIC")
                await w.sql(f"CREATE VIEW {scope}.{table} AS SELECT * FROM {schema}.{table}")
                await w.sql(f"GRANT SELECT ON {scope}.{table} TO orion_readonly")
            await w.sql(f"GRANT USAGE ON SCHEMA {schema}, {scope} TO orion_readonly")
            await w.sql(f"GRANT SELECT ON {schema}.orion_want_event TO orion_readonly")
            dsn = os.environ["ORION_ADMISSION_TEST_DSN"]

            def by(path):
                monkeypatch.setenv("ORION_MESH_EDGE_PG_DSN", f"{dsn}{'&' if '?' in dsn else '?'}options=-csearch_path%3D{path}%20-crole%3Dorion_readonly")
                return asyncio.to_thread(rotation.read_live, rotation.reading_sql(w.now, 14))
            await w.sql(f"REVOKE ALL ON {schema}.orion_want_draw FROM orion_readonly")
            assert "permission denied for table orion_want_draw" in (await by(f"{scope},{schema}"))[1]
            await w.sql(next(s for s in grant.split(";") if "GRANT SELECT" in s and "public." in s).split("COMMIT")[0].replace("public.", f"{schema}."))
            answer, wrong = await by(f"{scope},{schema}")
            assert wrong == ""
            got = rotation.json.loads(answer)
            assert (got["read_as"], got["taken_up"], got["take_ons"]) == ("orion_readonly", 1, 2)        # one from the list, one that was offered
            assert "permission denied" in (await by(schema))[1]                                          # the base tables are closed to it
        finally:
            await w.sql(f"DROP SCHEMA IF EXISTS {scope} CASCADE")
    run(go)

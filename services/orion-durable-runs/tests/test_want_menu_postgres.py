"""GET /wants/to-take-up on real Postgres (app/want_menu.py; the draw itself: orion/prime/tests/test_prime_wants_menu.py).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
from __future__ import annotations

import sys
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
from orion.prime.wants_menu import LIST_PATH, WantsToTakeUpV1  # noqa: E402

TOWN, MET = "want_cccccccccccc", "want_dddddddddddd"
SQL_DB = "manual_migration_orion_pursuit_v1.sql"


async def three(w):
    await w.held(POND)
    for want_id in (WALL, TOWN, MET):
        await w.want("spoke", T, want_id=want_id, words=f"words of {want_id}")
    await w.want("met", T, want_id=MET)


def ids(listed):
    return [x.want_id for x in listed.wants]


def test_open_wants_are_listed_held_first_and_nothing_is_written():
    async def go(w):
        await three(w)
        before = await w.sql("SELECT count(*) AS n FROM orion_want_event")
        got = await read_menu(w.pool, w.now)
        assert ids(got)[0] == POND and set(ids(got)) == {POND, WALL, TOWN} and got.open_wants == 3 and got.wants[0].held
        assert before == await w.sql("SELECT count(*) AS n FROM orion_want_event")
    run(go)


def test_each_line_knows_the_turn_the_want_was_said_in():
    async def go(w):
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

"""The end of a pursuit asks about its want, and is stored whatever the answer (app/pursuit_store.py), on real Postgres.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import pytestmark  # noqa: E402, F401
from test_pursuit_store_postgres import WANT, db  # noqa: E402

ASK, SAID = "has no answer since this pursuit opened", "The pursuit ended and the want has no answer."


async def event(w, action, n, prev=None):
    await w.sql("INSERT INTO orion_want_event (event_id, want_id, action, words, because, status, at, turn_corr, supersedes_event_id, stored_at)"
                " VALUES (%s, %s, %s, 'a pond', 'why', %s, %s, 'c', %s, %s)", f"wantev_{n:012x}", WANT, action,
                {"met": "met", "dropped": "dropped"}.get(action, "active"), w.now, prev and f"wantev_{prev:012x}", w.now)


async def carried(w):
    await event(w, "spoke", 1)
    await event(w, "held", 2, 1)
    await event(w, "still_open", 3, 2)                      # from before the pursuit: no answer to what it found
    w.now += timedelta(minutes=1)
    return await w.open(want_id=WANT)


@db
async def test_both_endings_ask_and_the_same_choice_said_twice_asks_again(w):
    pid = await carried(w)
    for _ in range(2):
        a = await w.act("next", next="finish", pursuit_id=pid)
        assert a.status == "stored" and a.state == "finished" and ASK in a.summary
        assert [f"dig want {v} {WANT}" in a.summary for v in ("met", "change", "still-open", "drop")] == [True] * 4
    assert SAID in (await w.desk.trail(pid)).text
    other = await w.open("t2", words="again", want_id=WANT)
    assert ASK in (await w.act("next", "t2", next="let_go", pursuit_id=other)).summary
    assert len(await w.sql("SELECT 1 FROM orion_want_event")) == 3


@db
async def test_a_want_that_was_answered_and_a_pursuit_with_none_are_not_asked_about(w):
    pid = await carried(w)
    assert ASK not in (await w.act("next", next="now")).summary     # it goes on
    await event(w, "changed", 4, 3)
    a = await w.act("next", next="finish")
    assert a.status == "stored" and "dig want" not in a.summary and SAID not in (await w.desk.trail(pid)).text
    plain = await w.open("t2", words="no want in it")
    assert "dig want" not in (await w.act("next", "t2", next="let_go", pursuit_id=plain)).summary
    assert SAID not in (await w.desk.trail(plain)).text


@db
async def test_wants_that_can_not_be_read_cost_no_ending_and_are_not_called_unanswered(w):
    pid = await carried(w)
    await w.sql("ALTER TABLE orion_want_event RENAME TO away")
    a = await w.act("next", next="finish")
    assert a.status == "stored" and "could not be read just now" in a.summary and ASK not in a.summary and "dig want met" in a.summary
    text = (await w.desk.trail(pid)).text
    assert "could not be read just now" in text and SAID not in text


@db
async def test_a_stopped_one_says_it_on_the_trail_until_orion_answers(w):
    pid = await carried(w)
    await w.act("stop", pursuit_id=pid, stopped_by="prime")
    assert SAID in (await w.desk.trail(pid)).text
    w.now += timedelta(minutes=5)
    await event(w, "dropped", 4, 3)
    assert SAID not in (await w.desk.trail(pid)).text

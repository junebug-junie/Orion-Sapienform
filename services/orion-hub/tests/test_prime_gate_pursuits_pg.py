"""Juniper hears by email that Orion took something up, and what they asked on its trail (scripts/prime_gate_pursuits.py), against a REAL
Postgres with the real migrations. How to run it: tests/test_prime_gate_pg.py, whose world this uses."""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import pytest_asyncio

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_prime_gate_pg import BASE, OFFLINE, REPO, SQL, T0, plain, pytestmark, w as gate_world  # noqa: E402, F401

from scripts.prime_gate_routes import list_page, record_page  # noqa: E402

P, ASK = "pursuit_aaaaaaaaaaaa", "pstep_bbbbbbbbbbbb"


@pytest_asyncio.fixture
async def w(gate_world):
    async with gate_world.pool.acquire() as conn:
        await conn.execute("DROP TABLE IF EXISTS orion_pursuit_step, orion_pursuit_moment, orion_pursuit_trail_read, orion_pursuit CASCADE")
        await conn.execute((SQL / "manual_migration_orion_pursuit_v1.sql").read_text())
    return gate_world


async def opened(w, pid=P, at=T0, words="grow a pond\nin the <b>yard</b>", why="I want to see frogs"):
    async with w.pool.acquire() as conn:
        await conn.execute("INSERT INTO orion_pursuit (pursuit_id, words, about, why, opened_turn_id, opening_act_id, state, opened_at, state_at)"
                           " VALUES ($1, $2, 'make', $3, 'turn-1', 'act_open', 'open', $4, $4)", pid, words, why, at)


async def step(w, sid=ASK, kind="ask", at=T0, pid=P, words="Is the yard wet in spring?"):
    async with w.pool.acquire() as conn:
        await conn.execute("INSERT INTO orion_pursuit_step (step_id, pursuit_id, turn_no, turn_id, kind, words, because, at)"
                           " VALUES ($1, $2, 1, 'turn-1', $3, $4, 'the frogs need water', $5)", sid, pid, kind, words, at)


async def minute(w):
    """What the gate's loop does each minute."""
    await w.gate.tell_pursuits()
    await w.gate.sweep()


async def test_a_pursuit_that_opens_is_one_email_in_orions_words_and_a_restart_sends_no_second(w):
    await opened(w)
    await minute(w)
    [mail] = w.notify.got
    assert mail.title == "Orion (took something up): grow a pond in the <b>yard</b>" and mail.recipient_group == "juniper_primary"
    assert "> grow a pond in the <b>yard</b>" in mail.body_text and "> I want to see frogs" in mail.body_text and "<b>yard" not in mail.body_html
    assert "frogs" not in plain(mail) and "Nothing is asked of you" in plain(mail) and f"{BASE}/prime/gate/{P}" in mail.body_text
    row = await w.row(P)
    assert (row["kind"], row["actor"], row["act_id"], row["event_ref"], row["decided_at"]) == ("pursuit", "orion", "act_open", f"pursuit:{P}", T0)
    assert row["thought_id"] is None and row["run_id"] is None and row["ended_at"] == w.now
    w.later(minutes=1)
    w.new()
    await minute(w)
    assert len(w.notify.got) == 1 and await w.states() == {"message": "sent"}


async def test_each_question_is_its_own_email_and_no_other_step_is_one(w):
    await opened(w)
    await minute(w)
    for n, kind in enumerate(("think", "try", "next_step", "note")):
        await step(w, sid=f"pstep_{n}", kind=kind)
    await step(w)
    await minute(w)
    [_, mail] = w.notify.got
    assert mail.title == "Orion (a question): Is the yard wet in spring?"
    assert "> Is the yard wet in spring?" in mail.body_text and "> the frogs need water" in mail.body_text and "> grow a pond in the" in mail.body_text
    assert "no reminder follows" in plain(mail)
    w.later(hours=1)
    await step(w, sid="pstep_second", at=w.now, words="And in autumn?")
    await minute(w)
    assert [m.title for m in w.notify.got[2:]] == ["Orion (a question): And in autumn?"]


async def test_an_email_that_surely_did_not_go_is_tried_again_and_an_old_pursuit_is_not_told_late(w):
    await opened(w, pid="pursuit_old", at=T0 - timedelta(hours=25))
    await opened(w)
    w.notify.say = [OFFLINE, "sent"]
    await minute(w)
    assert await w.states() == {"message": "pending"}
    w.later(minutes=2)
    await minute(w)
    assert await w.states() == {"message": "sent"} and await w.row("pursuit_old") is None and len(w.notify.got) == 2


async def test_with_the_emails_switched_off_the_row_says_so_and_nothing_goes(w):
    w.new(email_enabled=False)
    await opened(w)
    await minute(w)
    assert w.notify.got == [] and await w.states() == {"message": "switched_off"}


async def test_before_the_pursuits_migration_the_gate_goes_on_as_before(w):
    async with w.pool.acquire() as conn:
        await conn.execute("DROP TABLE orion_pursuit_step")
    await w.gate.tell_pursuits()
    assert await w.emails() == []


async def test_prime_is_not_counted_for_either_and_the_pages_do_not_call_a_pursuit_done(w):
    await opened(w)
    await step(w)
    await minute(w)
    async with w.pool.acquire() as conn:
        await conn.execute("DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
        await conn.execute((REPO / "scripts/sql/2026-12-24_grant_orion_readonly_prime_gate.sql").read_text())
        [day] = await conn.fetch("SELECT * FROM prime_gate_daily")
    assert (day["acts_started"], day["messages_alone"], day["messages_beside_a_move"], day["moves_refused"], day["emails_sent"]) == (0, 0, 0, 0, 2)
    page = record_page(await w.gate.record(ASK)).body.decode()
    assert "Is the yard wet in spring?" in page and "which says how it stands" in page and "<dd>done</dd>" not in page and 'id="stop"' not in page
    listed = list_page(*await w.gate.recent()).body.decode()
    assert "Is the yard wet in spring?" in listed and "grow a pond" in listed and ": done" not in listed

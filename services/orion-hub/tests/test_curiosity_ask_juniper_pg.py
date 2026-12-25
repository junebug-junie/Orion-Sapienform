"""Orion's question for Juniper: asked, shown, answered, and shown to Orion once, in real Postgres
(docs/superpowers/specs/2026-12-25-old-memories-dice-canary-ask-juniper-design.md, acceptance checks 5 and 6).

Set ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server). Synthetic rows only.
"""

from __future__ import annotations

import asyncpg
import pytest
from test_ask_names_pg import ADMIN_DSN, SQL_DIR, _run  # noqa: F401 -- same throwaway database

from orion.curiosity.ask_juniper import ASK_VIEW, AskForJuniper, answers_section
from scripts import curiosity_ask_juniper as caj

pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")

ANSWER = "Wet soil.\n\nAnd MINT, by the gate.  " + "It was early. " * 60


def _ask(question="What did the garden smell like that morning?"):
    return AskForJuniper(question=question, why="I only have the picture.", found="Two old memories.", known_by="person")


async def _open(pool, run_id, question="What did the garden smell like that morning?"):
    return await caj.open_card(pool, run_id=run_id, ask=_ask(question),
                               refs=[f"reverie_question:{run_id}", f"curiosity_focus:f-{run_id}"])


async def _wants(pool):
    await pool.execute("CREATE TABLE orion_want_event (event_id text PRIMARY KEY, want_id text, about text[] DEFAULT '{}')")


def test_a_question_goes_the_whole_way(monkeypatch):
    async def body(pool, client, published):
        await _wants(pool)
        for i in range(25):  # more camera cards than the panel asks for: this one must still be on it
            await pool.execute("INSERT INTO orion_ask (ask_id, question, status, source_kind, source_ref, created_at) VALUES "
                               "($1, 'who is this?', 'open', 'vision_individual', $1, now() + interval '1 minute')", f"cam{i}")
        assert await _open(pool, "aa11") == "asked"
        assert await _open(pool, "aa11") is None  # the same run never makes a second row

        card = (await client.get("/api/asks")).json()["asks"][0]
        assert card["source_kind"] == "curiosity_question" and card["source_ref"] == "curiosity_run:aa11"
        assert card["why"] == "I only have the picture." and card["found"] == "Two old memories."
        assert await caj.take_answers(pool, run_id="bb22") == []  # still open: nothing to show yet

        assert len(ANSWER) > 500
        r = await client.post(f"/api/asks/{card['ask_id']}/answer", json={"answer": ANSWER})
        assert r.status_code == 200, r.text
        r = await client.post("/api/asks/cam1/answer", json={"answer": "x" * 501})
        assert r.status_code == 422 and r.json()["detail"] == "answer_too_long"

        first = await caj.take_answers(pool, run_id="bb22")
        assert [a["answer"] for a in first] == [ANSWER.strip()]
        assert await caj.take_answers(pool, run_id="cc33") == []  # once
        await caj.release_answers(pool, run_id="bb22")  # that run never saw its prompt
        again = await caj.take_answers(pool, run_id="cc33")
        assert len(again) == 1 and "And MINT, by the gate." in "\n".join(answers_section(again))
        # Nobody confirmed or released it (Hub died in between): offered again after a day, and not before.
        assert await caj.take_answers(pool, run_id="dd44") == []
        await pool.execute("UPDATE orion_ask SET answer_detail = answer_detail || "
                           "jsonb_build_object('claimed_at', now() - interval '25 hours') WHERE applied_at IS NULL "
                           "AND answer_detail ? 'claimed_at'")
        assert len(await caj.take_answers(pool, run_id="dd44")) == 1
        await caj.confirm_answers(pool, run_id="dd44")  # that turn ended: Orion saw it
        await pool.execute("UPDATE orion_ask SET answer_detail = answer_detail || "
                           "jsonb_build_object('claimed_at', now() - interval '25 hours') WHERE applied_at IS NOT NULL")
        await caj.release_answers(pool, run_id="dd44")  # too late to take back
        assert await caj.take_answers(pool, run_id="ee55") == []
    _run(body, monkeypatch)


def test_one_a_day_one_open_and_never_the_same_twice(monkeypatch):
    async def body(pool, client, published):
        await _wants(pool)
        assert await _open(pool, "a1") == "asked"
        assert await _open(pool, "a2", "Why did the old song make you laugh?") == "not_asked"
        (kept,) = await caj.take_answers(pool, run_id="b1")
        assert kept["status"] == "withdrawn" and kept["not_asked"] == caj.ALREADY_OPEN
        assert "She was not asked" in "\n".join(answers_section([kept]))
        assert len((await client.get("/api/asks")).json()["asks"]) == 1

        await client.post(f"/api/asks/{caj.ask_id_for('a1')}/dismiss")
        assert await _open(pool, "a3", "Which walk was the longest one?") == "not_asked"  # one that day already
        await pool.execute("UPDATE orion_ask SET created_at = created_at - interval '25 hours'")
        assert await _open(pool, "a4") == "not_asked"  # she passed on it
        rows = await caj.take_answers(pool, run_id="b2")
        assert [r["status"] for r in rows] == ["dismissed", "withdrawn", "withdrawn"]
        assert rows[1]["not_asked"] == caj.ONE_TODAY
        # Refused by name: the card that blocked it, and its words.
        assert rows[2]["not_asked"] == (f'{caj.ASKED_BEFORE}: "What did the garden smell like that morning?" '
                                        f"({caj.ask_id_for('a1')})")
        words = "\n".join(answers_section(rows[:1]))
        assert "She passed on this one. That is not a no" in words
        assert await _open(pool, "a5", "Why did the old song make you laugh?") == "asked"  # never asked before
    _run(body, monkeypatch)


def test_a_finished_run_whose_end_was_missed_is_found_until_it_has_its_card(monkeypatch):
    async def body(pool, client, published):
        await _wants(pool)
        await pool.execute("CREATE TABLE curiosity_focus_request (offered_run_id text, chat_correlation_id text, status text, "
                           "outcome_stamped_at timestamptz)")
        await pool.executemany(
            "INSERT INTO curiosity_focus_request VALUES ($1, $2, $3, now() - make_interval(mins => $4))",
            [("r1", "reverie:q1", "ran", 30), ("r2", "reverie:q2", "ran", 2), ("r3", "chat-1", "ran", 30),
             ("r4", "reverie:q4", "failed", 30), ("r5", "reverie:q5", "ran", 60 * 72)])
        assert await caj.runs_without_a_card(pool) == ["r1"]
        await _open(pool, "r1")
        assert await caj.runs_without_a_card(pool) == []
    _run(body, monkeypatch)


def test_an_expired_card_is_no_answer_and_not_a_pass(monkeypatch):
    async def body(pool, client, published):
        await _wants(pool)
        await _open(pool, "a1")
        await pool.execute("UPDATE orion_ask SET expires_at = now() - interval '1 minute'")
        assert (await client.get("/api/asks")).json()["asks"] == []
        (row,) = await caj.take_answers(pool, run_id="b1")
        assert row["status"] == "expired" and "She did not pass on it" in "\n".join(answers_section([row]))
    _run(body, monkeypatch)


def test_a_question_that_belongs_to_a_want_or_a_person_card_is_left_to_it(monkeypatch):
    async def body(pool, client, published):
        await _wants(pool)
        # The key a want can really carry (PR #5908): the diary's subject_ref of this run's focus.
        await pool.execute("INSERT INTO orion_want_event VALUES ('e1', 'w1', ARRAY['curiosity_focus:f-a1'])")
        assert await _open(pool, "a1") == "not_asked"
        await pool.execute("INSERT INTO orion_ask (ask_id, question, status, source_kind, source_ref) VALUES "
                           "('p1', 'Who is Sam to you?', 'dismissed', 'person_fact', 'sam|relation')")
        assert await _open(pool, "a2", "Who is Sam to you?") == "not_asked"
        assert [r["not_asked"] for r in await caj.take_answers(pool, run_id="b1")] == [
            caj.HAS_A_WANT, f"{caj.ASKED_BEFORE}: a 'who is this' card (p1)"]  # no words: that kind is closed to Orion
        await pool.execute("DELETE FROM orion_ask")
        # Before PR #5908 the table has no ``about`` column: the question is simply asked.
        await pool.execute("ALTER TABLE orion_want_event DROP COLUMN about")
        assert await _open(pool, "a3") == "asked"
    _run(body, monkeypatch)


@pytest.mark.parametrize("kind, status, age_days, want", [
    ("curiosity_question", "dismissed", 400, "not_asked"),  # she passed: never again
    ("curiosity_question", "expired", 20, "not_asked"),
    ("curiosity_question", "expired", 31, "asked"),         # nobody answered: that is not a pass
    ("curiosity_question", "open", 31, "asked"),            # past its week, not yet marked expired
    ("curiosity_question", "answered", 20, "not_asked"),
    ("curiosity_question", "answered", 31, "asked"),
    ("curiosity_question", "withdrawn", 1, "asked"),        # she was never shown it
    ("person_fact", "dismissed", 31, "asked"),
])
def test_how_long_an_earlier_question_counts(monkeypatch, kind, status, age_days, want):
    async def body(pool, client, published):
        await _wants(pool)
        await pool.execute(
            "INSERT INTO orion_ask (ask_id, question, status, source_kind, source_ref, created_at, expires_at) VALUES "
            "('old', 'What did the garden smell like that morning?', $1, $2, 'x', now() - make_interval(days => $3), "
            "now() - make_interval(days => $3 - 7))", status, kind, age_days)
        assert await _open(pool, "a1") == want
    _run(body, monkeypatch)


def test_a_run_with_no_outcome_note_leaves_a_line_and_no_card(monkeypatch):
    async def body(pool, client, published):
        await _wants(pool)
        await caj.note_missing_outcome(pool, run_id="aa11")
        await caj.note_missing_outcome(pool, run_id="aa11")
        assert (await client.get("/api/asks")).json()["asks"] == []
        (row,) = await caj.take_answers(pool, run_id="b1")
        words = "\n".join(answers_section([row]))
        assert "curiosity-question-aa11" in words and "whether you asked her something is not known" in words
        assert "You asked" not in words and "You wanted to ask" not in words
        assert await _open(pool, "a2") == "asked"  # it uses up nothing
    _run(body, monkeypatch)


def test_orion_can_read_back_their_own_questions_and_nothing_else_there(monkeypatch):
    grant = (SQL_DIR.parents[1] / "scripts/sql/2026-12-25_grant_orion_readonly_curiosity_question.sql").read_text()

    async def body(pool, client, published):
        await _wants(pool)
        await _open(pool, "aa11")
        await client.post(f"/api/asks/{caj.ask_id_for('aa11')}/answer", json={"answer": "Wet soil."})
        await pool.execute("INSERT INTO orion_ask (ask_id, question, status, source_kind, source_ref) VALUES "
                           "('p1', 'Who is Sam to you?', 'open', 'person_fact', 'sam|relation')")
        for role in ("orion_readonly", "orion_hub"):
            await pool.execute(f"DO $$ BEGIN CREATE ROLE {role}; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
        await pool.execute(grant)
        await pool.execute(grant)  # idempotent
        async with pool.acquire() as conn:
            await conn.execute("SET ROLE orion_readonly")
            try:
                (row,) = await conn.fetch(f"SELECT * FROM {ASK_VIEW}")
                assert (row["ask_id"], row["answer"], row["why"]) == (
                    "curiosity-question-aa11", "Wet soil.", "I only have the picture.")
                with pytest.raises(asyncpg.InsufficientPrivilegeError):
                    await conn.fetch("SELECT question FROM orion_ask")
            finally:
                await conn.execute("RESET ROLE")
    _run(body, monkeypatch)


def test_an_answer_shown_once_can_still_be_found_by_its_id(monkeypatch):
    async def body(pool, client, published):
        await _wants(pool)
        await pool.execute(
            "INSERT INTO orion_ask (ask_id, question, status, source_kind, source_ref, created_at, expires_at, applied_at, answer) VALUES "
            "('told', 'Q1', 'answered', 'curiosity_question', 'x', now() - interval '20 days', now(), now(), 'Wet soil.'), "
            "('late', 'Q2', 'open', 'curiosity_question', 'x', now() - interval '8 days', now() - interval '1 day', NULL, NULL), "
            "('now', 'Q3', 'answered', 'curiosity_question', 'x', now(), now(), NULL, 'Mint.'), "
            "('old', 'Q4', 'answered', 'curiosity_question', 'x', now() - interval '31 days', now(), now(), 'No.'), "
            "('p1', 'Who is Sam to you?', 'answered', 'person_fact', 'x', now(), now(), now(), 'A friend.')")
        await caj.note_missing_outcome(pool, run_id="aa11")  # no question there: not a card
        cards = await caj.recent_cards(pool, but=["now"])
        assert [(c["ask_id"], c["status"]) for c in cards] == [("late", "expired"), ("told", "answered")]
        assert all(set(c) == {"ask_id", "created_at", "status"} for c in cards)
    _run(body, monkeypatch)

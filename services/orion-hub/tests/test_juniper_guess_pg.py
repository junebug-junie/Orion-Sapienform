"""The guess, the stranger and what a later run sees, on real Postgres (design of 2026-12-29).

Set ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server). Synthetic rows only."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import asyncpg
import pytest
from test_ask_names_pg import ADMIN_DSN, SQL_DIR, _run
from test_juniper_card_memory_pg import ANSWER, card, memory_tables

from orion.curiosity.ask_juniper import AskForJuniper, answers_section, stranger_prompt
from scripts import curiosity_ask_juniper as caj
from scripts import curiosity_investigation as ci
from scripts import juniper_guess as jg

pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")

MINE, THEIRS = "You'll say the blue one.", "You'll say the loud one."
ASK = AskForJuniper(question="Which kettle do you reach for?", why="I only have the picture.", found="Two kettles on one shelf.",
                    known_by="person", guess=MINE, because="It is on the shelf.", rests_on="belief-7")


class Bus:
    """One reply for one call, and a record of what was sent."""

    def __init__(self, text=THEIRS, *, ok=True, boom=None, during=None):
        self.sent, self.text, self.ok, self.boom, self.during = [], text, ok, boom, during
        self.codec = SimpleNamespace(decode=lambda raw: SimpleNamespace(ok=True, envelope=SimpleNamespace(payload=raw)))

    async def rpc_request(self, channel, envelope, **kw):
        self.sent.append((channel, envelope.payload))
        if self.during:
            await self.during()
        if self.boom:
            raise self.boom
        return {"data": {"ok": self.ok, "final_text": self.text}}


async def ready(pool, *, guess=True, run_id="aa11"):
    await memory_tables(pool)
    await pool.execute("CREATE TABLE orion_want_event (event_id text PRIMARY KEY, want_id text, about text[] DEFAULT '{}')")
    ask = ASK if guess else AskForJuniper(ASK.question, ASK.why, ASK.found, ASK.known_by)
    assert await caj.open_card(pool, run_id=run_id, ask=ask, with_guess=True) == "asked"
    return caj.ask_id_for(run_id)


async def stranger(pool, bus, ask_id):
    (waiting,) = [c for c in await jg.cards_waiting_for_a_stranger(pool) if c["ask_id"] == ask_id]
    return await jg.ask_the_stranger(pool, bus, waiting, route="agent", source=ci.ServiceRef(name="t", version="0", node="t"),
                                     request_channel="req", result_prefix="res")


def test_the_stranger_gets_one_call_on_the_same_route_with_the_cards_words_only(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool)
        bus = Bus()
        assert await stranger(pool, bus, ask_id) == "guessed"
        ((channel, sent),) = bus.sent
        want = stranger_prompt(ASK.question, ASK.why, ASK.found)
        assert channel == "req" and sent["verb"] == "juniper_card_stranger" and sent["options"]["llm_route"] == "agent"
        assert [m["content"] for m in sent["context"]["messages"]] == [want] and sent["context"]["raw_user_text"] == want
        assert sent["options"]["caller_messages_verbatim"] is True and sent["recall"]["enabled"] is False
        assert "blue one" not in str(sent) and "belief-7" not in str(sent) and "Juniper" not in want and "Orion" not in want
        row = await pool.fetchrow("SELECT * FROM juniper_guess")
        assert (row["guess"], row["stranger_guess"], row["stranger_route"]) == (MINE, THEIRS, "agent")
        assert row["left_is"] in ("orion", "stranger") and row["rests_on"] == "belief-7"
        assert await jg.cards_waiting_for_a_stranger(pool) == []  # once
    _run(body, monkeypatch)


@pytest.mark.parametrize("bus, reason", [
    (Bus(boom=TimeoutError()), "the call failed (TimeoutError)"),
    (Bus(ok=False), "the model gave no usable reply"),
    (Bus(text="They would pick the tin one."), "the reply was not in the agreed form"),
])
def test_a_stranger_that_fails_leaves_a_reason_and_the_card_still_works(monkeypatch, bus, reason):
    async def body(pool, client, published):
        ask_id = await ready(pool)
        assert await stranger(pool, bus, ask_id) == reason
        assert await pool.fetchval("SELECT stranger_missing_reason FROM juniper_guess") == reason
        r = await client.post(f"/api/asks/{ask_id}/answer", json={"answer": ANSWER})
        assert r.status_code == 200
        assert await jg.open_envelope(pool, ask_id) == {"orion": MINE, "alone": True}
        assert await jg.pick_closer(pool, ask_id, "left") is None  # one guess is no pair
    _run(body, monkeypatch)


def test_a_guess_that_comes_after_her_answer_is_not_kept(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool)

        async def she_answers():
            assert (await client.post(f"/api/asks/{ask_id}/answer", json={"answer": ANSWER})).status_code == 200

        assert await stranger(pool, Bus(during=she_answers), ask_id) is None
        row = await pool.fetchrow("SELECT * FROM juniper_guess")
        assert row["stranger_guess"] is None and row["stranger_missing_reason"] == jg.TOO_LATE
    _run(body, monkeypatch)


def test_with_no_second_guess_the_next_run_sees_the_guess_at_once(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool)
        # Answered while the second guess was never made and no reason was kept.
        await pool.execute("UPDATE orion_ask SET status = 'answered', answer = $1, answered_at = now()", ANSWER)
        (shown,) = await _loop(pool, {})._take_juniper_answers("b1b1b1")
        assert shown["guess"] == MINE and "There was no second guess" in "\n".join(answers_section([shown])), ask_id
    _run(body, monkeypatch)


def test_a_guess_that_cannot_be_stored_does_not_cost_the_card(monkeypatch, caplog):
    async def body(pool, client, published):
        await memory_tables(pool)
        await pool.execute("CREATE TABLE orion_want_event (event_id text PRIMARY KEY, want_id text, about text[] DEFAULT '{}')")
        await pool.execute("DROP TABLE juniper_guess")
        assert await caj.open_card(pool, run_id="aa11", ask=ASK, with_guess=True) == "asked"
        assert await pool.fetchval("SELECT status FROM orion_ask") == "open"
        lines = [r.getMessage() for r in caplog.records if "juniper_guess_not_stored" in r.getMessage()]
        assert lines == ["juniper_guess_not_stored run=aa11 err=UndefinedTableError"]
        # With the table there and no row in it, no model is asked for a second guess.
        await pool.execute((SQL_DIR / "manual_migration_juniper_guess_v1.sql").read_text())
        bus = Bus()
        assert await jg.ask_the_stranger(pool, bus, {"ask_id": caj.ask_id_for("aa11"), "question": "x"}, route="agent",
                                         source=None, request_channel="q", result_prefix="r") is None
        assert bus.sent == []
    _run(body, monkeypatch)


def test_no_guess_no_envelope_and_the_card_still_goes_out(monkeypatch):
    async def body(pool, client, published):
        await ready(pool, guess=False)
        assert await pool.fetchval("SELECT count(*) FROM juniper_guess") == 0
        assert await pool.fetchval("SELECT status FROM orion_ask") == "open"
    _run(body, monkeypatch)


def test_left_and_right_are_drawn_for_each_card():
    drawn = [jg.draw_side() for _ in range(400)]
    assert set(drawn) == {"orion", "stranger"} and 130 < drawn.count("orion") < 270


def test_a_later_run_sees_it_all_and_leaves_one_line_of_its_own(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool)
        await stranger(pool, Bus(), ask_id)
        await client.post(f"/api/asks/{ask_id}/answer", json={"answer": ANSWER})
        loop = _loop(pool, {"ask_took": "She picks by sound, not by looks.", "ask_took_id": ask_id})
        (shown,) = await loop._take_juniper_answers("b1b1b1")
        # She has not tapped, and Hub shows her the prompts it kept: no guess in this one.
        assert (shown["answer"], shown["guess"], shown["because"], shown["rests_on"]) == (ANSWER, None, None, None)
        assert MINE not in "\n".join(answers_section([shown])) and "not said yet" in "\n".join(answers_section([shown]))
        await loop._confirm_juniper_answers("b1b1b1")
        row = await pool.fetchrow("SELECT took, took_run_id, took_voice FROM juniper_guess")
        assert tuple(row) == ("She picks by sound, not by looks.", "b1b1b1", "orion_thought")
        # Acceptance check 5: her own words are the only thing stored in her voice, and the table refuses any other voice.
        assert await pool.fetchval("SELECT count(*) FROM episode_memory WHERE voice = 'juniper_said'") == 1
        assert "by sound" not in await pool.fetchval("SELECT statement FROM episode_memory")
        with pytest.raises(asyncpg.CheckViolationError):
            await pool.execute("UPDATE juniper_guess SET took_voice = 'juniper_said'")

        # A run that was not shown an answer writes nothing about it.
        assert await jg.keep_what_was_taken(pool, run_id="c2c2c2", ask_id=ask_id, line="Something else.") is False
        assert await loop._take_juniper_answers("c2c2c2") == ()

        # Her tap and her correction come later: one more run is told, once.
        assert await jg.pick_closer(pool, ask_id, "both") == {"pick": "both", "left_is": (await pool.fetchval(
            "SELECT left_is FROM juniper_guess"))}
        assert await jg.correct(pool, ask_id, "It is the NOISE.") == "ok"
        (again,) = await loop._take_juniper_answers("d3d3d3")
        assert again["news"] and (again["pick"], again["correction"]) == ("both", "It is the NOISE.")
        assert (again["guess"], again["because"], again["rests_on"]) == (MINE, "It is on the shelf.", "belief-7")
        assert again["took"] == "She picks by sound, not by looks."
        await loop._release_juniper_answers("d3d3d3")  # that run never saw it
        assert len(await loop._take_juniper_answers("e4e4e4")) == 1
        await loop._confirm_juniper_answers("e4e4e4")
        assert await loop._take_juniper_answers("f5f5f5") == ()
    _run(body, monkeypatch)


def test_a_skip_opens_the_guess_to_one_more_run(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool)
        await stranger(pool, Bus(), ask_id)
        await client.post(f"/api/asks/{ask_id}/answer", json={"answer": ANSWER})
        loop = _loop(pool, {})
        await loop._take_juniper_answers("b1b1b1")
        await loop._confirm_juniper_answers("b1b1b1")
        # A correction alone is told, and still without the guess.
        assert await jg.correct(pool, ask_id, "It is the NOISE.") == "ok"
        (told,) = await loop._take_juniper_answers("c2c2c2")
        assert told["news"] and told["guess"] is None and told["guess_waits"]
        await loop._confirm_juniper_answers("c2c2c2")
        assert (await jg.pick_closer(pool, ask_id, "skip"))["pick"] == "skip"
        (last,) = await loop._take_juniper_answers("d3d3d3")
        assert (last["guess"], last["pick"]) == (MINE, "skip")
        await loop._confirm_juniper_answers("d3d3d3")
        assert await loop._take_juniper_answers("e4e4e4") == ()
    _run(body, monkeypatch)


def test_switched_off_it_is_as_before(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool)
        from scripts.settings import settings  # here, not at the top: other Hub tests drop scripts.* from sys.modules
        monkeypatch.setattr(settings, "HUB_JUNIPER_GUESS_ENABLED", False)
        await client.post(f"/api/asks/{ask_id}/answer", json={"answer": ANSWER})
        loop = _loop(pool, {"ask_took": "x", "ask_took_id": ask_id})
        (shown,) = await loop._take_juniper_answers("b1b1b1")
        assert "guess" not in shown
        await loop._confirm_juniper_answers("b1b1b1")
        assert await pool.fetchval("SELECT took FROM juniper_guess") is None and loop._bus.sent == []
    _run(body, monkeypatch)


def test_a_restart_before_the_second_guess_is_made_up_at_the_next_kickoff(monkeypatch):
    async def body(pool, client, published):
        await ready(pool)
        loop = _loop(pool, {})
        await loop._take_juniper_answers("b1b1b1")
        await asyncio.gather(*loop._stranger_tasks.values())
        assert await pool.fetchval("SELECT stranger_guess FROM juniper_guess") == THEIRS and len(loop._bus.sent) == 1
    _run(body, monkeypatch)


def _loop(pool, outcome):
    loop = ci.CuriosityInvestigation.__new__(ci.CuriosityInvestigation)
    loop.ask_juniper_enabled, loop.llm_route = False, "agent"
    loop._pool_provider, loop._bus = (lambda: pool), Bus()
    loop._source_ref = ci.ServiceRef(name="t", version="0", node="t")
    loop.cortex_request_channel, loop.cortex_result_prefix = "req", "res"
    loop._reader = SimpleNamespace(query=lambda cypher: [outcome])
    return loop

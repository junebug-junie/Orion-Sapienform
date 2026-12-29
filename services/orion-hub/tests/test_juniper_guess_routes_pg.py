"""The card and the page "Questions between us" over the real routes and real Postgres (design of 2026-12-29, acceptance
checks 1, 3 and 7). Set ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server). Synthetic rows only."""
from __future__ import annotations

import pytest
from test_ask_names_pg import ADMIN_DSN, _run as _run_asks
from test_juniper_card_memory_pg import ANSWER, card
from test_juniper_guess_pg import MINE, THEIRS, Bus, ready, stranger

from orion.curiosity.ask_juniper import AskForJuniper, cards_section
from orion.curiosity.wonder import WONDER_ASK_KIND
from orion.memory.episode.card_answer import FORGOTTEN_STATEMENT, memory_id_for
from orion.memory.lived_memory import EPISODE_ENDED_SQL, EPISODE_SQL
from scripts import curiosity_ask_juniper as caj
from scripts import juniper_guess as jg
from scripts import juniper_guess_routes

pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
HERS = {"X-Requested-With": "orion-hub"}


def _run(body, monkeypatch):
    async def with_routes(pool, client, published):
        client._transport.app.include_router(juniper_guess_routes.router)
        await body(pool, client, published)
    _run_asks(with_routes, monkeypatch)


async def _page(client):
    r = await client.get("/api/asks/between-us")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    return r.json()


def test_no_guess_leaves_hub_before_her_answer_and_no_name_before_her_tap(monkeypatch):
    async def body(pool, client, published):
        await card(pool, "cam", "vision_individual", question="Who is this?")
        ask_id = await ready(pool)
        await stranger(pool, Bus(), ask_id)
        for url in ("/api/asks", "/api/asks?status=answered", "/api/asks/between-us"):
            text = (await client.get(url)).text
            assert "blue one" not in text and "loud one" not in text and "on the shelf." not in text, url
        first = (await client.get("/api/asks")).json()["asks"][0]
        assert first["ask_id"] == ask_id and first["has_guess"] is True  # above the camera card, and only the fact of it
        assert (await client.post(f"/api/asks/{ask_id}/closer", json={"pick": "left"})).status_code == 409

        said = (await client.post(f"/api/asks/{ask_id}/answer", json={"answer": ANSWER})).json()
        assert set(said["guesses"]) == {"left", "right"} and set(said["guesses"].values()) == {MINE, THEIRS}
        (shown,) = (await _page(client))["cards"]
        assert shown["guesses"] == said["guesses"] and shown["pick"] is None
        assert not {"left_is", "because"} & set(shown)
        await caj.take_answers(pool, run_id="b1b1b1")
        assert await jg.keep_what_was_taken(pool, run_id="b1b1b1", ask_id=ask_id, line="I said blue. Wrong.")
        assert "I said blue" not in (await client.get("/api/asks/between-us")).text  # the line names the guess: after her tap

        told = (await client.post(f"/api/asks/{ask_id}/closer", json={"pick": "left"})).json()
        assert told["left_is"] == ("orion" if said["guesses"]["left"] == MINE else "stranger") == told["pick"]
        assert (await client.post(f"/api/asks/{ask_id}/closer", json={"pick": "right"})).status_code == 409  # once
        page = await _page(client)
        assert page["cards"][0]["took"] == "I said blue. Wrong."
        assert page["cards"][0]["pick"] == told["pick"] and page["counts"]["pairs"] == 0 and page["counts"]["not_checked"] == 1
    _run(body, monkeypatch)


@pytest.mark.parametrize("left_is, pick, who", [("orion", "right", "stranger"), ("stranger", "right", "orion"),
                                                ("stranger", "left", "stranger"), ("orion", "neither", "neither")])
def test_a_tap_on_a_side_is_a_tap_on_who_stood_there(monkeypatch, left_is, pick, who):
    async def body(pool, client, published):
        ask_id = await ready(pool)
        monkeypatch.setattr(jg, "draw_side", lambda: left_is)
        await stranger(pool, Bus(), ask_id)
        said = (await client.post(f"/api/asks/{ask_id}/answer", json={"answer": ANSWER})).json()["guesses"]
        assert said["left"] == (MINE if left_is == "orion" else THEIRS)
        assert (await client.post(f"/api/asks/{ask_id}/closer", json={"pick": pick})).json()["pick"] == who
        counts = (await _page(client))["counts"]
        # No run record here, so the tap on a side stands but is not counted (test_juniper_guess_counts_pg.py has those that are).
        assert counts["pairs"] == 0 and counts["not_checked"] == (0 if who == "neither" else 1) and counts["neither"] == (who == "neither")
    _run(body, monkeypatch)


async def _every_word_in_the_database(pool):
    tables = [r["tablename"] for r in await pool.fetch("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")]
    return "\n".join([str(r[0]) for t in tables for r in await pool.fetch(f'SELECT to_jsonb(x)::text FROM "{t}" x')])


def test_forget_this_leaves_none_of_the_words(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool)
        await stranger(pool, Bus(), ask_id)
        await client.post(f"/api/asks/{ask_id}/answer", json={"answer": ANSWER})
        await client.post(f"/api/asks/{ask_id}/closer", json={"pick": "both"})
        assert (await client.post(f"/api/asks/{ask_id}/correct", json={"words": "First the ZEBRA stripes."})).status_code == 200
        assert (await client.post(f"/api/asks/{ask_id}/correct", json={"words": "It is the NOISE it makes."})).status_code == 200
        assert await pool.fetchval("SELECT earlier_corrections FROM juniper_guess") == ["First the ZEBRA stripes."]  # still guarded
        await client.post(f"/api/asks/{ask_id}/correct", json={"words": "It is the NOISE it makes."})  # the same again adds none
        assert await pool.fetchval("SELECT cardinality(earlier_corrections) FROM juniper_guess") == 1
        await caj.take_answers(pool, run_id="b1b1b1")
        assert await jg.keep_what_was_taken(pool, run_id="b1b1b1", ask_id=ask_id, line="She picks by sound.")
        question = await pool.fetchval("SELECT question FROM orion_ask WHERE ask_id = $1", ask_id)
        assert await caj.open_card(pool, run_id="d4d4d4", ask=AskForJuniper(question + " Again?", "The rattle.", "", "")) is not None
        assert (await pool.fetchrow("SELECT status FROM orion_ask WHERE ask_id = 'curiosity-question-d4d4d4'"))["status"] == "withdrawn"
        words = ("kettle", "rattle", "tin one", "blue one", "loud one", "shelf", "NOISE", "ZEBRA", "by sound", "belief-7", "picture")
        before = await _every_word_in_the_database(pool)
        assert all(w in before for w in words)

        assert (await client.post(f"/api/asks/{ask_id}/forget", json={})).status_code == 403  # only Hub's own page
        assert (await client.post(f"/api/asks/{ask_id}/forget", json={}, headers=HERS)).status_code == 200
        after = await _every_word_in_the_database(pool)
        assert [w for w in words if w.lower() in after.lower()] == []
        assert await pool.fetch(EPISODE_SQL) == [] and await pool.fetch(EPISODE_ENDED_SQL) == []  # recall serves neither
        row = await pool.fetchrow("SELECT status, invalid_reason, statement FROM episode_memory")
        assert tuple(row) == ("retired", "forgotten", FORGOTTEN_STATEMENT)

        (left,) = (await _page(client))["cards"]
        assert set(left) == {"ask_id", "kind", "asked_at", "forgotten", "forgotten_at"} and left["forgotten"] is True
        assert "took it back" in "\n".join(cards_section(await caj.recent_cards(pool)))  # Orion knows that much
        (told,) = await caj.take_answers(pool, run_id="c2c2c2")  # only the question held back as a near copy, without its words
        assert told["ask_id"] == "curiosity-question-d4d4d4" and told["question"] == jg.QUESTION_TAKEN_BACK
        assert await caj.remember_card_answers(pool) == 0
        for path, want in (("correct", 409), ("closer", 409), ("forget", 200)):
            sent = {"correct": {"words": "x"}, "closer": {"pick": "both"}, "forget": {}}[path]
            assert (await client.post(f"/api/asks/{ask_id}/{path}", json=sent, headers=HERS)).status_code == want
        assert await jg.keep_what_was_taken(pool, run_id="b1b1b1", ask_id=ask_id, line="Back again.") is False
        assert "Back again" not in await _every_word_in_the_database(pool)
    _run(body, monkeypatch)


def test_the_nightly_page_is_told_which_record_was_taken_back(monkeypatch):
    """Check 7's open point: the fold is due again, and its two reads name the forgotten memory and nothing else."""
    async def body(pool, client, published):
        import psycopg
        from psycopg.rows import dict_row

        from orion.memory.pages.guard_sql import RECORD_SQL, TAKEN_BACK_SQL, records_from_rows
        from orion.memory.pages.juniper import EPISODE_MEMORY_SQL, EPISODE_SCOPE_SQL

        await ready(pool, guess=False)
        for ask_id in ("c1", "c2"):
            await card(pool, ask_id, status="answered", answer=ANSWER)
        await caj.remember_card_answers(pool)
        await pool.execute("UPDATE episode_memory SET updated_at = now() - interval '2 days', created_at = now() - interval '2 days'")
        assert (await client.post("/api/asks/c1/forget", json={}, headers=HERS)).status_code == 200
        ids = [memory_id_for("c1"), memory_id_for("c2")]
        with psycopg.connect(ADMIN_DSN.rsplit("/", 1)[0] + "/" + await pool.fetchval("SELECT current_database()"),
                             row_factory=dict_row) as conn:
            newest = conn.execute(f"SELECT max(greatest(created_at, updated_at)) > now() - interval '1 hour' AS due "
                                  f"FROM episode_memory WHERE {EPISODE_SCOPE_SQL}").fetchone()
            assert newest["due"] is True
            assert [str(r["memory_id"]) for r in conn.execute(EPISODE_MEMORY_SQL).fetchall()] == [ids[1]]
            assert [r["ref"] for r in conn.execute(TAKEN_BACK_SQL, {"ids": ids}).fetchall()] == [f"episode_memory:{ids[0]}"]
            refs = [f"episode_memory:{i}" for i in ids]
            states = records_from_rows(refs, conn.execute(RECORD_SQL["episode_memory"], {"ids": ids}).fetchall())
        assert [states[r].taken_back for r in refs] == [True, False] and states[refs[0]].gone_at and not states[refs[1]].gone_at
    _run(body, monkeypatch)


def test_a_wonder_card_and_an_old_answer_are_on_the_page_without_a_guess(monkeypatch):
    async def body(pool, client, published):
        await ready(pool)
        await card(pool, "w1", WONDER_ASK_KIND)
        await card(pool, "old", status="answered", answer="The blue door.")
        opened = {a["ask_id"]: a for a in (await client.get("/api/asks")).json()["asks"]}
        assert opened["w1"]["has_guess"] is False and opened["w1"]["why"]
        long = "It is a long story. " * 60
        said = (await client.post("/api/asks/w1/answer", json={"answer": long})).json()
        assert "guesses" not in said
        cards = {c["ask_id"]: c for c in (await _page(client))["cards"]}
        assert set(cards) == {"w1", "old"} and cards["w1"]["answer"] == long.strip()
        assert all(c["guesses"] is None for c in cards.values())
        assert (await client.post("/api/asks/w1/correct", json={"words": "  "})).status_code == 422
        assert (await client.post("/api/asks/nope/correct", json={"words": "x"})).status_code == 404
        waiting = caj.ask_id_for("aa11")
        assert (await client.post(f"/api/asks/{waiting}/forget", json={}, headers=HERS)).status_code == 409  # not answered
        cam = await client.post("/api/asks/cam/forget", json={}, headers=HERS)
        assert cam.status_code == 404
    _run(body, monkeypatch)


def test_every_exchange_can_be_reached_a_page_at_a_time(monkeypatch):
    async def body(pool, client, published):
        await ready(pool, guess=False)
        monkeypatch.setattr(jg.between_us, "__kwdefaults__", {"offset": 0, "limit": 2})
        for i in range(5):  # the same answered_at for all of them, one of them forgotten
            await card(pool, f"c{i}", status="answered", answer="The blue door.")
        assert (await client.post("/api/asks/c4/forget", json={}, headers=HERS)).status_code == 200
        pages = [(await client.get(f"/api/asks/between-us?offset={n}")).json() for n in (0, 2, 4)]
        assert [p["more"] for p in pages] == [True, True, False]
        assert sorted(c["ask_id"] for p in pages for c in p["cards"]) == ["c0", "c1", "c2", "c3", "c4"]
        assert (await client.get("/api/asks/between-us?offset=-1")).status_code == 422
    _run(body, monkeypatch)


def test_switched_off_no_card_says_there_is_a_guess(monkeypatch):
    async def body(pool, client, published):
        ask_id = await ready(pool)
        await stranger(pool, Bus(), ask_id)
        from scripts.settings import settings  # here, not at the top: other Hub tests drop scripts.* from sys.modules
        monkeypatch.setattr(settings, "HUB_JUNIPER_GUESS_ENABLED", False)
        assert (await client.get("/api/asks")).json()["asks"][0]["has_guess"] is False
        assert "guesses" not in (await client.post(f"/api/asks/{ask_id}/answer", json={"answer": ANSWER})).json()
        r = await client.post(f"/api/asks/{ask_id}/closer", json={"pick": "left"})
        assert (r.status_code, r.json()["detail"]) == (404, "juniper_guess_off")
        page = await _page(client)
        assert page["counts"] is None and page["cards"][0]["guesses"] is None and page["cards"][0]["answer"] == ANSWER
        assert MINE not in str(page) and THEIRS not in str(page)
        assert await pool.fetchval("SELECT count(*) FROM episode_memory") == 1  # the memory has its own switch
        assert (await client.post(f"/api/asks/{ask_id}/correct", json={"words": "x"})).status_code == 200
        assert (await client.post(f"/api/asks/{ask_id}/forget", json={}, headers=HERS)).status_code == 200
    _run(body, monkeypatch)

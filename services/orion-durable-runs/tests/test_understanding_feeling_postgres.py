"""AROUSAL_SPELL_UNDERSTANDING_ENABLED through the real store on a throwaway Postgres (ORION_ADMISSION_TEST_DSN)."""
from __future__ import annotations

import asyncio
import re
import sys
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, InProcessPool, with_database
from test_understanding_run_postgres import boot, run
from understanding_world import MINUTE, Model, add_event, add_turn, bus, claim, make_tables, now_utc, rows

from app import understanding_store as store_mod
from app.understanding_shadow import grades as latest_grades
from orion.feeling.shift import understanding_arm
from orion.schemas.understanding import UnderstandingRunBriefV1

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
OPEN = "arousal_transition:open"
WORDS = "strained went on for more than 10 min; nine in ten of the 25 earlier strained spells in the 30 days before had ended by then"
SHOWN = next(f"chat_turn:{i}" for i in range(50) if understanding_arm(f"chat_turn:{i}") == "shown")
HELD = next(f"chat_turn:{i}" for i in range(50) if understanding_arm(f"chat_turn:{i}") == "held_back")


class Citing(Model):
    """Its first answer is one claim about the spell, by whatever handle the prompt gave it."""

    async def __call__(self, verb, metadata, llm_route, **kwargs):
        if not self.answers:
            line = next(x for x in metadata["understanding_prompt"].splitlines() if "strained" in x and "E" in x)
            self.answers.append({"claims": [claim("My body has been under load for a good while now, and nobody asked why.",
                                                  re.search(r"E\d+", line).group())]})
        return await super().__call__(verb, metadata, llm_route, **kwargs)


async def world(pool, now):
    """25 strained spells of ten minutes, and one that began 30 minutes ago, goes on, and crossed its line 20 minutes ago."""
    await make_tables(pool)
    at = now - timedelta(days=5)
    for i in range(25):
        await add_event(pool, f"arousal_transition:s{i}", "arousal_transition", "strained", at=at, payload_json={"to": "strained"})
        await add_event(pool, f"arousal_transition:i{i}", "arousal_transition", "idle", at=at + 10 * MINUTE, payload_json={"to": "idle"})
        at += 60 * MINUTE
    await add_event(pool, "arousal_transition:open", "arousal_transition", "strained", at=now - 30 * MINUTE, payload_json={"to": "strained"})
    await add_turn(pool, "t", at=now - 5 * MINUTE)


async def gathered(pool, trigger, now, feeling=True):
    brief = UnderstandingRunBriefV1.model_validate({"understanding": "mind.understanding", "trigger_kind": "chat_turn",
                                                    "trigger_ref": trigger, "trigger_at": now.isoformat(), "timeout_sec": 60})
    return await store_mod.gather_run(pool, bus().redis.get, brief, "run", now=now, feeling=feeling)


def test_the_switch_ships_off(monkeypatch):
    from app.settings import Settings

    monkeypatch.delenv("AROUSAL_SPELL_UNDERSTANDING_ENABLED", raising=False)
    assert Settings(_env_file=None, POSTGRES_URI="x").arousal_spell_understanding_enabled is False


def test_off_reads_no_spell_and_a_held_back_run_gets_the_same_prompt_byte_for_byte(monkeypatch):
    async def scenario(pool, saver, store):
        now = now_utc()
        await world(pool, now)

        async def never(*a, **k):
            raise AssertionError("a spell was read with the switch off")

        with monkeypatch.context() as m:
            m.setattr(store_mod, "feeling_part", never)
            off = await gathered(pool, SHOWN, now, feeling=False)
        assert "feeling" not in off and "told" not in off and "went on for more than" not in off["shown"]["prompt"]
        held = await gathered(pool, HELD, now)
        assert held["shown"]["prompt"].encode() == off["shown"]["prompt"].encode() and "told" not in held
        assert held["feeling"] == {"arm": "held_back", "event_ids": [OPEN], "seated": []}
    asyncio.run(with_database(scenario))


def test_the_spell_keeps_its_seat_when_newer_arousal_rows_fill_the_window():
    async def scenario(pool, saver, store):
        now = now_utc()
        await world(pool, now)
        # Newer rows of the same organ. ":at:" rows, so the spell goes on.
        for i in range(6):
            at = now - (15 - i) * MINUTE
            await add_event(pool, f"{OPEN}:at:{i}", "arousal_transition", "strained", at=at, payload_json={"to": "strained"})
        shown, held = await gathered(pool, SHOWN, now), await gathered(pool, HELD, now)
        assert shown["feeling"] == {"arm": "shown", "event_ids": [OPEN], "seated": [OPEN]} and WORDS in shown["shown"]["prompt"]
        assert held["feeling"]["seated"] == [] and WORDS not in held["shown"]["prompt"]
    asyncio.run(with_database(scenario))


def test_a_spell_older_than_the_window_is_brought_in_once_when_it_crosses():
    async def scenario(pool, saver, store):
        now = now_utc()
        await world(pool, now)
        async with pool.connection() as conn:
            late = await store_mod.feeling_part(conn, SHOWN, since=now - 25 * MINUTE, as_of=now)
            before = await store_mod.feeling_part(conn, SHOWN, since=now - 29 * MINUTE, as_of=now - 21 * MINUTE)
            after = await store_mod.feeling_part(conn, SHOWN, since=now - 15 * MINUTE, as_of=now)
        assert [r["event_id"] for r in late["rows"]] == [OPEN] == list(late["words"])
        assert before["words"] == after["words"] == {} and before["rows"] == after["rows"] == []
    asyncio.run(with_database(scenario))


@pytest.mark.parametrize("trigger, told", [(SHOWN, True), (HELD, False)])
def test_the_whole_run_and_its_grade_read_the_words_that_were_shown_and_no_others(trigger, told):
    """The real graph, store and grader read. The model cites the spell; the spell is long past its line by the time of the grade."""
    async def scenario(pool, saver, store):
        now = now_utc()
        await world(pool, now)
        await add_event(pool, trigger, "chat_turn", at=now - 4 * MINUTE)
        model = Citing()
        rt = boot(pool, saver, store, await InProcessPool().boot(), model)
        rt.settings.arousal_spell_understanding_enabled = True
        assert await run(rt, store, "mind-understanding-f", trigger, now - 4 * MINUTE) == "completed"
        assert (WORDS in model.calls[0].prompt) is told
        rt.settings.arousal_spell_understanding_enabled = False
        [version] = await rows(pool, "SELECT * FROM understanding_version")
        async with pool.connection() as conn:
            [stored] = await store_mod.read_claims(conn, version["version_id"])
        [cite] = stored.citations
        assert cite.event_id == OPEN and (WORDS in cite.label) is told
        seen = await latest_grades(pool, version["version_id"], now_utc())
        assert seen["real"][0]["evidence"] == [cite.label]

        # The next run, with the switch off: the earlier claim keeps what it was told, and nothing new is told.
        second = await add_turn(pool, "t9", at=now_utc(), message="And now?", reply="Still here.")
        model.answers = [{"keep": ["P1"], "claims": [], "dropped": []}]
        assert await run(rt, store, "mind-understanding-g", second, now_utc()) == "completed"
        assert (WORDS in model.calls[-1].prompt) is told
        await rt.close()
    asyncio.run(with_database(scenario))

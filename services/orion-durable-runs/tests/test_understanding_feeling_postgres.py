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
from test_expecting_postgres import in_timeline, went_wrong
from test_understanding_findings_postgres import SENTENCE, A, B, C, add_explored, find, switch
from test_understanding_replies_postgres import CONTEXT, add_reply, new_tables
from test_understanding_run_postgres import boot, run
from understanding_world import MINUTE, Model, add_event, add_turn, bus, claim, make_tables, now_utc, rows

from app import understanding_store as store_mod
from app.understanding_shadow import grades as latest_grades
from orion.feeling.attention import feeling_transition_arm
from orion.feeling.shift import understanding_arm
from orion.schemas.understanding import UnderstandingRunBriefV1

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
OPEN = "arousal_transition:open"
WORDS = "strained went on for more than 10 min; nine in ten of the 25 earlier strained spells in the 30 days before had ended by then"
SHOWN = next(f"chat_turn:{i}" for i in range(50) if understanding_arm(f"chat_turn:{i}") == "shown")
HELD = next(f"chat_turn:{i}" for i in range(50) if understanding_arm(f"chat_turn:{i}") == "held_back")
MISS_SHOWN, MISS_HELD = (next(f"g{i}" for i in range(50) if understanding_arm(f"expectation:g{i}") == arm) for arm in ("shown", "held_back"))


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


async def gathered(pool, trigger, now, feeling=True, kind="chat_turn", **more):
    brief = UnderstandingRunBriefV1.model_validate({"understanding": "mind.understanding", "trigger_kind": kind,
                                                    "trigger_ref": trigger, "trigger_at": now.isoformat(), "timeout_sec": 60, **more})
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
        assert held["feeling"] == {"arm": "held_back", "event_ids": [OPEN], "seated": [], "displaced": []}
    asyncio.run(with_database(scenario))


def test_a_run_counts_the_feeling_transitions_in_its_window_in_both_halves():
    """FEELING_UNDERSTANDING_ENABLED: the held-back half must say there was something to hold back, or it has no denominator."""
    async def scenario(pool, saver, store):
        now = now_utc()
        await make_tables(pool)
        await add_turn(pool, "t", at=now - 5 * MINUTE)
        await add_event(pool, "feeling_transition:x", "feeling_transition", "feeling onset", at=now - 10 * MINUTE,
                        payload_json={"kind": "onset", "valence": -0.55, "activation": 0.21, "causes": ["need_rising:horizon"]})
        words = "feeling onset: valence=-0.55, activation=0.21 (need_rising:horizon)"
        by_arm = {feeling_transition_arm(f"chat_turn:{i}"): f"chat_turn:{i}" for i in range(50)}

        async def got(trigger, on=True):
            brief = UnderstandingRunBriefV1.model_validate({"understanding": "mind.understanding", "trigger_kind": "chat_turn",
                                                            "trigger_ref": trigger, "trigger_at": now.isoformat(), "timeout_sec": 60})
            return await store_mod.gather_run(pool, bus().redis.get, brief, "run", now=now, feeling_transitions=on)

        shown, held, off = await got(by_arm["shown"]), await got(by_arm["held_back"]), await got(by_arm["shown"], on=False)
        assert shown["feeling_transitions"] == {"arm": "shown", "in_window": 1, "event_ids": ["feeling_transition:x"], "seated": 1} and words in shown["shown"]["prompt"]
        assert held["feeling_transitions"] == {"arm": "held_back", "in_window": 1, "event_ids": ["feeling_transition:x"], "seated": 0}
        assert "feeling_transition" not in held["counts"]["seen_by_kind"] and "feeling_transitions" not in off
        assert held["shown"]["prompt"] == off["shown"]["prompt"] and words not in off["shown"]["prompt"]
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
        assert shown["feeling"] == {"arm": "shown", "event_ids": [OPEN], "seated": [OPEN], "displaced": []} and WORDS in shown["shown"]["prompt"]
        assert held["feeling"]["seated"] == [] and WORDS not in held["shown"]["prompt"]
    asyncio.run(with_database(scenario))


def test_a_full_run_names_the_event_that_lost_its_seat_to_the_spell(monkeypatch):
    """A seat before all others is a seat taken from another. The run says whose."""
    async def scenario(pool, saver, store):
        now = now_utc()
        await world(pool, now)
        real = store_mod.gather
        monkeypatch.setattr(store_mod, "gather", lambda *a, **k: real(*a, **{**k, "max_events": 1}))  # one seat, and the chat turn had it
        shown, held = await gathered(pool, SHOWN, now), await gathered(pool, HELD, now)
        [had_it] = held["shown"]["events"].values()
        assert had_it != OPEN and list(shown["shown"]["events"].values()) == [OPEN]
        assert [d["event_id"] for d in shown["feeling"]["displaced"]] == [had_it] and shown["feeling"]["displaced"][0]["source_kind"]
        assert held["feeling"]["displaced"] == []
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


@pytest.mark.parametrize("guess, arm", [(MISS_SHOWN, "shown"), (MISS_HELD, "held_back")])
def test_a_run_for_a_guess_that_went_wrong_asks_about_it_and_the_spell_keeps_its_seat(guess, arm):
    """Expecting's own trigger (expectation_miss). The two do not get in each other's way, and off is what Expecting alone gives."""
    async def scenario(pool, saver, store):
        now = now_utc()
        await world(pool, now)
        first = await add_turn(pool, "t0", at=now - 40 * MINUTE)
        rt = boot(pool, saver, store, await InProcessPool().boot(), Model({"claims": [claim()]}))
        assert await run(rt, store, "mind-understanding-f", first, now - 40 * MINUTE) == "completed"
        await rt.close()
        # That picture is 25 minutes old: the spell crossed its line after it, and the guess it made went wrong.
        await rows(pool, "UPDATE understanding_version SET created_at = %s RETURNING version_id", (now - 25 * MINUTE,))
        [stored] = await rows(pool, "UPDATE understanding_claim SET created_at = %s RETURNING claim_id", (now - 25 * MINUTE,))
        await went_wrong(pool, guess, stored["claim_id"], at=now - 10 * MINUTE)
        await in_timeline(pool, guess, now - 10 * MINUTE)
        for i in range(6):  # newer rows of the spell's own organ
            at = now - (15 - i) * MINUTE
            await add_event(pool, f"{OPEN}:at:{i}", "arousal_transition", "strained", at=at, payload_json={"to": "strained"})

        trigger = {"kind": "expectation_miss", "wake_line": 0.3}
        on, off = [await gathered(pool, f"expectation:{guess}", now, feeling=f, **trigger) for f in (True, False)]
        for got in (on, off):
            assert got["ask"] and got["wake_line"] == 0.3 and "M1 (from P1)" in got["shown"]["prompt"]
            assert [m["expectation_id"] for m in got["shown"]["misses"].values()] == [guess]
            assert f"expectation_result:{guess}" in got["shown"]["events"].values()
        assert "feeling" not in off and "told" not in off and WORDS not in off["shown"]["prompt"]
        assert on["feeling"] == {"arm": arm, "event_ids": [OPEN], "seated": [OPEN] if arm == "shown" else [], "displaced": []}
        if arm == "shown":
            assert WORDS in on["shown"]["prompt"] and on["events_shown"] <= 24
        else:
            assert on["shown"] == off["shown"]
    asyncio.run(with_database(scenario))


@pytest.mark.parametrize("trigger", [SHOWN, HELD])
def test_the_spell_a_finding_and_the_reply_line_meet_in_one_run_and_none_takes_another_out(trigger, monkeypatch):
    """Three switches meet in gather_run: this one, UNDERSTANDING_FINDINGS_ENABLED and UNDERSTANDING_REPLY_OUTCOMES_ENABLED."""
    async def scenario(pool, saver, store):
        now = now_utc()
        await world(pool, now)
        await add_explored(pool)
        await new_tables(pool)
        await find(pool, "f1", [A, B, C], at=now - 10 * MINUTE)
        for i in range(3):
            await add_reply(pool, f"r{i}", at=now - (100 + i) * MINUTE, value=1.0)
        switch(monkeypatch, False)  # booting sets it; this puts it back after the test
        rt = boot(pool, saver, store, await InProcessPool().boot(), Model())
        brief = UnderstandingRunBriefV1.model_validate({"understanding": "mind.understanding", "trigger_kind": "chat_turn", "trigger_ref": trigger,
                                                        "trigger_at": now.isoformat(), "timeout_sec": 60})
        clock = rt.now

        async def prompt(spell, others):
            rt.settings.arousal_spell_understanding_enabled = spell
            rt.settings.understanding_findings_enabled = rt.settings.understanding_reply_outcomes_enabled = others
            rt.now = clock
            deps = rt._understanding_deps(rt.runner)
            if others:
                rt.understanding_replies.now = lambda: now - 5 * MINUTE  # recorded before the run's window ends
                await rt.understanding_replies.tick()
            rt.now = lambda: now
            return await deps.gather(brief, "run")

        off, alone, others, both = [await prompt(*x) for x in ((False, False), (True, False), (False, True), (True, True))]
        line = "Recorded since the last picture: 3 of Orion's chat replies."
        told = trigger == SHOWN
        for got, spell, more in ((off, False, False), (alone, told, False), (others, False, True), (both, told, True)):
            text = got["shown"]["prompt"]
            assert (WORDS in text) is spell and (SENTENCE in text) is more and (CONTEXT + line in text) is more
            assert (OPEN in got["shown"]["events"].values()) or not spell
        assert "feeling" not in off and "feeling" not in others and both["feeling"]["arm"] == ("shown" if told else "held_back")
        if not told:
            assert both["shown"] == others["shown"] and alone["shown"] == off["shown"]
        await rt.close()
    asyncio.run(with_database(scenario))

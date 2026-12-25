"""EXPLORER_WORDS_ENABLED (issues #5717 and #5744): off, a model is sent what it was sent before; on, the words of the stored records."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

import app.main as main
from app.coordinator import START_WORDLESS
from app.readers import Readers
from app.settings import Settings
from conftest import NOW, migration, play as play_at_rest
from orion.exploration.rules import Start
from orion.schemas.exploration import ExplorationPickAnswerV1

pytestmark = pytest.mark.usefixtures("db")
M = "memory_episode:"
START, FAN, HOUR, WAIT = "organ:finding_bet", "finding_bet:fan", "energy_hour:hecate:20261216T09", "gpu_wait:g"


class Real(Readers):
    """The service's own reads of a real database. Only where a look may start is given."""
    begin: list = []
    base = None

    def fresh(self):
        one = Real(self.pool, role=None, now=self.now)
        one.base = self.base or self
        return one

    async def starts(self, clock_kinds):
        return list(self.begin)


def tables(db):
    db.execute("CREATE TABLE episode_memory (memory_id uuid PRIMARY KEY, statement text, status text, invalid_at timestamptz)")
    db.execute("CREATE TABLE episode_memory_referent (memory_id uuid, node_id text, referent_key text)")
    db.execute("CREATE TABLE chat_history_log (id text PRIMARY KEY, prompt text, response text)")
    db.execute("CREATE TABLE orion_energy_attribution_hourly (host text, hour_start timestamptz, rest_wh float8, above_rest_wh float8)")
    db.execute("INSERT INTO orion_energy_attribution_hourly VALUES ('hecate', '2026-12-16 09:00+00', 80, 12)")


def event(db, ref, label="", at=NOW, payload="{}"):
    db.execute("INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, source_ref, label, payload_json) "
               "VALUES (%s, 'd', %s, %s, %s, %s, %s::jsonb)", (ref, at, ref.split(":")[0], ref.split(":", 1)[1], label, payload))


def edge(db, a, b):
    db.execute("INSERT INTO experience_edge (from_ref, to_ref, kind, weight, evidence_ref, written_by, origin, observed_at) "
               "VALUES (%s, %s, 'about', 1, 'e', 'memory', 'self', %s)", (a, b, NOW))


def look(db, *, start=START, to=(FAN, HOUR, WAIT), **settings):
    """One look by the real readers. Returns what the model was sent, and the look."""
    sent = []

    async def pick(want):
        sent.append(want.model_dump(mode="json"))
        return ExplorationPickAnswerV1(pick_id=want.pick_id, outcome="picked", ref=want.options[-1].ref, served_by="w")

    async def go(co, world, clock, presence):
        real = Real(co.store.pool, role=None, now=clock)
        real.begin = [Start(start, "memory", NOW - timedelta(days=3), NOW - timedelta(days=3))]
        co.readers, co.pick = real, pick
        await co.one_pass()
        await co.settle()
        return (await co.store.work("true", {}))[0]
    for ref in to:
        edge(db, start, ref)
    return sent, play_at_rest(go, **settings)


def test_on_the_model_reads_the_words_of_the_stored_rows_and_the_rest_say_why_not(db):
    tables(db)
    event(db, FAN, "The fan will fail this week")
    event(db, WAIT)
    sent, work = look(db, EXPLORER_WORDS_ENABLED=True)
    first = sent[0]
    assert first["start"]["label"].startswith("finding bet: ") and first["start"]["label"].endswith("the newest from 2026-12-16 12:00 UTC")
    assert {o["ref"]: o["label"] for o in first["options"]} == {
        FAN: "The fan will fail this week", HOUR: "hecate in the hour from 2026-12-16 09:00 UTC: 80 Wh at rest and 12 Wh above it"}
    step = work.steps_json[0]
    assert step.pick.outcome == "picked" and step.pick.model_took == step.took and WAIT not in step.pick.options
    # The words are for the model only. Nothing of them is stored.
    assert "fail this week" not in work.model_dump_json()


def test_off_the_same_look_asks_nobody_as_before(db):
    tables(db)
    event(db, FAN, "The fan will fail this week")
    event(db, WAIT)
    sent, work = look(db)
    assert sent == [] and work.steps_json[0].pick.reason == START_WORDLESS == "start_wordless: the start has no words"


def test_off_the_request_is_the_one_from_the_labels_alone(db, monkeypatch):
    """Byte for byte what LABELS_SQL gives, and the new reader is never called."""
    async def never(*_a, **_k):
        raise AssertionError("the switch is off")
    monkeypatch.setattr("app.readers.read_words", never)
    monkeypatch.setattr("app.readers.read_finding_words", never)
    tables(db)
    a, b = M + "11111111-1111-1111-1111-111111111111", M + "22222222-2222-2222-2222-222222222222"
    db.execute("INSERT INTO episode_memory VALUES (%s, 'The fan rattles', 'active', NULL), (%s, 'The fan is quiet', 'superseded', NULL)",
               (a.split(":")[1], b.split(":")[1]))
    event(db, a)
    event(db, b)
    event(db, FAN, "The fan will fail this week")
    sent, work = look(db, start=FAN, to=(a, b))
    del sent[0]["pick_id"]
    assert sent == [{"start": {"ref": FAN, "kind": "finding_bet", "label": "The fan will fail this week"},
                     "options": [{"ref": a, "kind": "memory", "label": "The fan rattles"},
                                 {"ref": b, "kind": "memory", "label": "(replaced) The fan is quiet"}]}]


def test_on_a_start_or_a_tie_without_words_says_which_and_why(db):
    tables(db)
    event(db, WAIT)
    _, work = look(db, start=WAIT, to=(FAN, HOUR), EXPLORER_WORDS_ENABLED=True)
    assert work.steps_json[0].pick.reason == START_WORDLESS + " (bookkeeping)"
    assert all(s.pick is None for s in work.steps_json[1:])         # and it is not asked again in that look


def test_on_too_few_options_with_words_names_the_kinds(db):
    tables(db)
    event(db, WAIT)
    event(db, FAN, "The fan will fail this week")
    sent, work = look(db, start=FAN, to=(HOUR, WAIT, "gpu_wait:h"), EXPLORER_WORDS_ENABLED=True)
    assert sent == [] and work.steps_json[0].pick.reason == (
        "no_labels: fewer than two have words (1 gpu_wait bookkeeping, 1 gpu_wait not_found)")


def test_on_a_read_that_fails_is_no_record_without_words_and_rests(db):
    """With no episode_memory a memory can not be read. That says nothing about the start, so the look is not marked wordless."""
    event(db, FAN, "The fan will fail this week")
    sent, work = look(db, start=FAN, to=(M + "11111111-1111-1111-1111-111111111111", HOUR), EXPLORER_WORDS_ENABLED=True)
    asked = [s.pick for s in work.steps_json if s.pick]
    assert sent == [] and len(asked) == 1 and asked[0].reason.startswith("unasked: RuntimeError: ") and "unread: UndefinedTable" in asked[0].reason


def test_the_reads_of_one_question_share_one_limit():
    async def go():
        eyes, asked = Readers(None, role=None), []

        async def slow(sql, **params):
            asked.append(eyes._limit_sec)
            await asyncio.sleep(0.2)
            return []
        eyes.rows = slow
        with pytest.raises(TimeoutError):
            await eyes.words(["want:w", "project:p", "organ:o", FAN], limit_sec=0.5)
        assert asked == [0.5] * 3 and eyes._limit_sec == 10.0
    asyncio.run(go())


@pytest.mark.parametrize("on", [False, True])
def test_the_chain_route_says_a_finding_in_words_only_when_on_and_never_what_a_chat_said(db, monkeypatch, on):
    tables(db)
    a, b, c = (M + f"{i}1111111-1111-1111-1111-111111111111" for i in range(1, 4))
    talk = "chat_turn:t"
    for ref, words in ((a, "The fan rattles"), (b, "Juniper oiled the fan"), (c, "The house was quiet")):
        db.execute("INSERT INTO episode_memory VALUES (%s, %s, 'active', NULL)", (ref.split(":")[1], words))
    db.execute("INSERT INTO chat_history_log VALUES ('t', 'Is the car charged?', 'Not yet.')")
    event(db, talk, payload='{"speaker": "juniper"}')

    async def go(co, world, clock, presence):
        monkeypatch.setattr(main, "coordinator", co)
        for one, two, three in ((a, b, c), (talk, "want:w", "want:x")):
            world.add(one, two, at=NOW - timedelta(days=9))
            world.add(two, three, at=NOW)
            world.add(three, at=NOW - timedelta(days=40))
            world.start(one, "memory")
        await co.one_pass()
        await co.settle()
        clock.on(hours=1)
        await co.one_pass()
        await co.settle()
        co.readers = Real(co.store.pool, role=None, now=clock)
        return [await main.exploration_chain(w.chain_id) for w in await co.store.work("state = 'done'", {})]
    got = [g for g in play_at_rest(go, EXPLORER_WORDS_ENABLED=on) if g["findings"]]
    assert got
    if not on:
        assert all(set(g) == {"chain", "work", "findings", "fields_hidden"} for g in got)
        return
    said = {g["findings"][0]["things"][0]: g["finding_words"][g["findings"][0]["finding_id"]] for g in got}
    assert said[a]["text"] == 'the memory "The fan rattles" and the memory "The house was quiet" are joined through the memory "Juniper oiled the fan"'
    assert [p["ref"] for p in said[a]["parts"]] == [a, b, c]
    assert "car" not in str(got) and all(s["why"] == f"no_words: {talk}: private_chat" for r, s in said.items() if r == talk)


def test_every_statement_runs_on_the_columns_the_migrations_make(db):
    from orion.exploration import words

    for name in ("episode_memory_v1", "episode_memory_temporal_v1", "referent_alias_v1", "orion_want_v1", "orion_project_v1"):
        db.execute(migration(name))
        db.execute("RESET ALL")
    for sql in (words.MEMORY_SQL, words.REFERENT_SQL, words.WANT_SQL, words.PROJECT_SQL, words.ORGAN_SQL, words.SCOUT_SQL):
        db.execute(sql, {"ids": ["x"]})


def test_the_switch_is_off_unless_it_is_set():
    assert Settings(POSTGRES_URI="p", ORION_BUS_URL="r").words_enabled is False

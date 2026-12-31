"""EXPLORER_WORDS_ENABLED (issues #5717 and #5744): off, a model is sent what it was sent before; on, the words of the stored records."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

import app.main as main
from app.coordinator import LOOK_TIME_SPENT, START_WORDLESS
from app.readers import Readers
from app.settings import Settings
from conftest import NOW, migration, play as play_at_rest
from orion.exploration import words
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
    assert step.pick.withheld == {WAIT: "bookkeeping"}      # why it was not shown, and no text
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
    assert work.steps_json[0].pick.reason == START_WORDLESS + " (bookkeeping)" and work.steps_json[0].pick.withheld == {WAIT: "bookkeeping", FAN: "not_found"}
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
    assert sent == [] and len(asked) == 1 and asked[0].reason.startswith("unasked: WordsUnread: ") and "unread: UndefinedTable" in asked[0].reason


def test_on_a_read_that_is_too_slow_is_not_called_wordless_and_is_logged(db, monkeypatch, caplog):
    async def slow(*_a, **_k):
        await asyncio.sleep(5)
    monkeypatch.setattr("app.readers.read_words", slow)
    monkeypatch.setattr("app.coordinator.WORDS_SEC", 0.1)
    tables(db)
    event(db, FAN, "The fan will fail this week")
    sent, work = look(db, start=FAN, to=(HOUR, WAIT), EXPLORER_WORDS_ENABLED=True)
    asked = [s.pick for s in work.steps_json if s.pick]
    assert sent == [] and len(asked) == 1 and asked[0].reason.startswith("unasked: TimeoutError")
    assert f"explorer_pick_unasked pick_id={asked[0].pick_id} start={FAN} reason=unasked: TimeoutError" in caplog.text


@pytest.mark.parametrize("fails, cause", [("slow", "read_too_slow"), ("stopped", "read_too_slow"), ("both", "read_too_slow"), ("broken", "UndefinedTable"), ("http", "TimeoutError")])
def test_health_counts_a_slow_read_apart_from_everything_else_that_was_not_asked(db, monkeypatch, fails, cause):
    """The share of slow reads among the questions says whether WORDS_SEC is too tight. An error of the request itself is not one."""
    async def slow(*_a, **_k):
        await asyncio.sleep(5)
    tables(db)
    event(db, FAN, "The fan will fail this week")
    edge(db, START, FAN)
    edge(db, START, HOUR)
    if fails == "slow":
        monkeypatch.setattr("app.coordinator.WORDS_SEC", 0.1)
        monkeypatch.setattr("app.readers.read_words", slow)
    if fails in ("stopped", "both"):    # the server ends one statement, long before the whole limit is over
        monkeypatch.setitem(words._BY_ID, "organ", ("SELECT pg_cancel_backend(pg_backend_pid()), pg_sleep(1)", words._organ))
    if fails in ("broken", "both"):     # the energy hour is read first
        db.execute("DROP TABLE orion_energy_attribution_hourly")

    async def go(co, world, clock, presence):
        real = Real(co.store.pool, role=None, now=clock)
        real.begin = [Start(START, "memory", NOW - timedelta(days=3), NOW - timedelta(days=3))]

        async def pick(_want):
            raise TimeoutError("orion-durable-runs did not answer")
        co.readers, co.pick = real, pick
        await co.one_pass()
        await co.settle()
        seen.extend(s.pick.reason for w in await co.store.work("true", {}) for s in w.steps_json if s.pick)
        return co.health()["model_picks"]
    seen: list[str] = []
    got = play_at_rest(go, EXPLORER_WORDS_ENABLED=True)
    assert got["refused_by_reason"] == {"unasked": 1} and got["unasked_by_cause"] == {cause: 1}
    if fails in ("stopped", "both"):
        assert "organ unread: QueryCanceled" in seen[0]


def test_on_a_name_made_from_an_id_is_shown_as_only_a_name(db):
    tables(db)
    event(db, FAN, "The fan will fail this week")
    sent, _ = look(db, start=FAN, to=(HOUR, "prior:self:sleeps-badly"), EXPLORER_WORDS_ENABLED=True)
    assert {o["ref"]: o["label"] for o in sent[0]["options"]}["prior:self:sleeps-badly"] == 'known only by its name: "self sleeps badly"'


def test_an_energy_hour_is_read_as_the_live_role_with_its_column_grant(db):
    """Orion's role holds columns of this table and not the table, so has_table_privilege says false and the read works."""
    import re
    from pathlib import Path
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool
    from conftest import DSN, REPO

    grants = (Path(REPO) / "scripts/sql/2026-12-16_grant_orion_readonly_energy_tables.sql").read_text()
    grant = re.search(r"GRANT SELECT \(([^)]*)\)\s+ON public\.orion_energy_attribution_hourly TO orion_readonly;", grants)
    tables(db)
    for col in (c.strip() for c in grant[1].split(",")):
        db.execute(f"ALTER TABLE orion_energy_attribution_hourly ADD COLUMN IF NOT EXISTS {col} text")
    db.execute("DO $$ BEGIN CREATE ROLE orion_readonly NOLOGIN; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
    db.execute("GRANT USAGE ON SCHEMA public TO orion_readonly")

    async def read():
        async with AsyncConnectionPool(conninfo=DSN, min_size=1, open=False, kwargs={"autocommit": True, "row_factory": dict_row}) as pool:
            return (await Readers(pool).words([HOUR], limit_sec=5.0))[HOUR]
    assert asyncio.run(read()).why == "unread: InsufficientPrivilege"
    db.execute(grant[0])
    assert db.execute("SELECT has_table_privilege('orion_readonly', 'orion_energy_attribution_hourly', 'SELECT')").fetchone()[0] is False
    assert asyncio.run(read()).text.startswith("hecate in the hour from 2026-12-16 09:00 UTC")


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
        eyes.limit(2.0)
        with pytest.raises(TimeoutError):
            await eyes.words(["want:w", "project:p", "organ:o", FAN], limit_sec=0.5)
        assert eyes._limit_sec == 2.0       # what it was, not a fixed number
    asyncio.run(go())


@pytest.mark.parametrize("left, reads", [(0.0, 0), (-1.5, 0), (0.1, 1)])
def test_a_look_that_spent_its_own_time_does_not_blame_the_database(db, monkeypatch, left, reads):
    """Nothing is read with no time left. A read cut off by what was left is named so too, is no slow read, and rests nobody."""
    called = []

    async def slow(*_a, **_k):
        called.append(1)
        await asyncio.sleep(5)
    monkeypatch.setattr("app.readers.read_words", slow)

    async def go(co, world, clock, presence):
        async def never(_want):
            raise AssertionError("nobody is asked")
        co.pick = never
        got = await co._ask_model(START, [FAN, HOUR], Real(co.store.pool, role=None, now=clock), words_sec=left)
        return got, co.health()["model_picks"], co._pick_after
    got, counts, rest = play_at_rest(go, EXPLORER_WORDS_ENABLED=True)
    assert got.outcome == "refused" and got.reason.startswith(f"{LOOK_TIME_SPENT} {max(0.0, left):.2f} s left") and len(called) == reads
    assert counts["refused_by_reason"] == {"look_time_spent": 1} and counts["unasked_by_cause"] == {} and rest is None


def test_a_real_look_that_runs_out_while_it_opens_a_record_reads_no_words(db, monkeypatch):
    async def never(*_a, **_k):
        raise AssertionError("no time is left")
    monkeypatch.setattr("app.readers.read_words", never)
    opened = Real.open

    async def dear(self, *a, **k):
        got = await opened(self, *a, **k)
        self.seconds += 1000.0
        return got
    monkeypatch.setattr(Real, "open", dear)
    tables(db)
    event(db, FAN, "The fan will fail this week")
    sent, work = look(db, EXPLORER_WORDS_ENABLED=True)
    assert sent == [] and work.steps_json[0].pick.reason.startswith(LOOK_TIME_SPENT) and work.reason.startswith("database_time")


def test_off_the_time_left_changes_nothing(db):
    async def go(co, world, clock, presence):
        sent = []

        async def pick(want):
            sent.append(want)
            return ExplorationPickAnswerV1(pick_id=want.pick_id, outcome="picked", ref=want.options[-1].ref, served_by="w")
        co.pick = pick
        return (await co._ask_model("a:1", ["b:1", "b:2"], world, words_sec=-1.0)).outcome, len(sent)
    assert play_at_rest(go) == ("picked", 1)


@pytest.mark.parametrize("on", [False, True])
def test_the_chain_route_says_a_finding_in_words_only_when_on_and_never_what_a_chat_or_a_memory_said(db, monkeypatch, on):
    tables(db)
    a, b, c = "finding_bet:a", "finding_bet:b", "finding_bet:c"
    for ref, words in ((a, "The fan rattles"), (b, "The fan was oiled"), (c, "The house was quiet"), *((f"finding_bet:{x}", f"Bet {x} is open") for x in "defg")):
        event(db, ref, words)
    talk, told = "chat_turn:t", M + "11111111-1111-1111-1111-111111111111"
    db.execute("INSERT INTO episode_memory VALUES (%s, 'Juniper asked whether the car was charged', 'active', NULL)", (told.split(":")[1],))
    db.execute("INSERT INTO chat_history_log VALUES ('t', 'Is the car charged?', 'Not yet.')")
    event(db, talk, payload='{"speaker": "juniper"}')

    async def go(co, world, clock, presence):
        monkeypatch.setattr(main, "coordinator", co)
        for one, two, three in ((a, b, c), (talk, "finding_bet:d", "finding_bet:e"), (told, "finding_bet:f", "finding_bet:g")):
            world.add(one, two, at=NOW - timedelta(days=9))
            world.add(two, three, at=NOW)
            world.add(three, at=NOW - timedelta(days=40))
            world.start(one, "memory")
        for _ in range(3):
            await co.one_pass()
            await co.settle()
            clock.on(hours=1)
        co.readers = Real(co.store.pool, role=None, now=clock)
        return [await main.exploration_chain(w.chain_id) for w in await co.store.work("state = 'done'", {})]
    got = [g for g in play_at_rest(go, EXPLORER_WORDS_ENABLED=on) if g["findings"]]
    assert len(got) == 3    # one each from the bet, the chat and the memory
    if not on:
        assert all(set(g) == {"chain", "work", "findings", "fields_hidden"} for g in got)
        return
    said = {g["chain"]["root_ref"]: g["finding_words"][g["findings"][0]["finding_id"]] for g in got}
    assert said[a]["text"] == 'the finding bet "The fan rattles" and the finding bet "The house was quiet" are joined through the finding bet "The fan was oiled", by 1 separate stored link'
    assert [p["ref"] for p in said[a]["parts"]] == [a, b, c]
    assert "car" not in str(got) and said[talk]["why"] == f"no_words: {talk}: private_chat" and said[told]["why"] == f"no_words: {told}: private_memory"
    assert {p["ref"]: p["why"] for s in said.values() for p in s["parts"] if p["why"]} == {talk: "private_chat", told: "private_memory"}


def test_every_statement_runs_on_the_columns_the_migrations_make(db):
    from orion.exploration import words

    for name in ("episode_memory_v1", "episode_memory_temporal_v1", "referent_alias_v1", "orion_want_v1", "orion_project_v1"):
        db.execute(migration(name))
        db.execute("RESET ALL")
    for sql in (words.MEMORY_SQL, words.REFERENT_SQL, words.WANT_SQL, words.PROJECT_SQL, words.ORGAN_SQL, words.SCOUT_SQL):
        db.execute(sql, {"ids": ["x"]})


def test_the_switch_is_off_unless_it_is_set():
    assert Settings(POSTGRES_URI="p", ORION_BUS_URL="r").words_enabled is False

"""The keeper against a real (disposable) Postgres. Invented words only, and a scripted model.

Same ORION_MEMORY_EPISODE_TEST_DATABASE_URL contract as test_missed_turns_pg.py.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
ADMIN_DSN = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")

for _key in list(sys.modules):
    if _key == "app" or _key.startswith("app."):
        del sys.modules[_key]
sys.path.insert(0, str(SERVICE_ROOT))
ct = importlib.import_module("app.chat_threads")

from orion.gpu_pool.shed_backoff import ShedBackoff  # noqa: E402
from orion.memory.threads import store  # noqa: E402
from orion.memory.threads.fold import fold, move_id_for  # noqa: E402
from orion.memory.threads.keeper import CallFailed, NotAsked, Reply, prompt_again, sha  # noqa: E402
from orion.memory.threads.score import fixture_turns  # noqa: E402
from orion.memory.threads.source import turn_from_row  # noqa: E402
from orion.memory.threads.tests.oracle import Oracle  # noqa: E402
from orion.schemas.chat_thread import ThreadKeepV1, ThreadMoveV1, ThreadTellingV1  # noqa: E402

START = datetime(2026, 3, 2, 16, 0, tzinfo=timezone.utc)
TABLES = """
CREATE TABLE chat_history_log (id varchar PRIMARY KEY, correlation_id varchar, source varchar, session_id varchar, turn_origin text, client_meta jsonb,
  created_at timestamp without time zone, prompt text, response text);
CREATE TABLE chat_turn_path (chat_correlation_id text PRIMARY KEY, path text NOT NULL, session_id text NOT NULL, claimed_at timestamptz NOT NULL, message text);
"""


def answer(*moves):
    return json.dumps({"moves": [{"half": h, "quote": q, "kind": k, "thread": t, **more} for h, q, k, t, more in moves]})


class Model:
    """Gives what it was told to, in order. A function is called with the prompt."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    async def __call__(self, prompt, options):
        self.prompts.append(prompt)
        given = self.answers.pop(0) if self.answers else '{"moves": []}'
        if callable(given):
            given = given(prompt)
            given = await given if asyncio.iscoroutine(given) else given
        if isinstance(given, Exception):
            raise given
        return given if isinstance(given, Reply) else Reply(given, "scripted", 5)


class World:
    def __init__(self, dsn):
        self.dsn, self.now, self.conns = dsn, START, []

    async def connect(self):
        import asyncpg

        self.conns.append(await asyncpg.connect(self.dsn))
        return self.conns[-1]

    def keeper(self, model, **more):
        return ct.ChatThreadKeeper(connect=self.connect, ask=model, clock=lambda: self.now, backoff=ShedBackoff(name="test", clock=lambda: self.now.timestamp(), rng=lambda: 0.5),
                                   **more)

    async def say(self, turn_id, juniper, orion, minutes=0, *, at=None, source="hub_orion", session="s1", origin=None, meta=None):
        at = at or START + timedelta(minutes=minutes)
        await self.db.execute("INSERT INTO chat_history_log VALUES ($1, $1, $2, $3, $4, $5::jsonb, $6, $7, $8)", turn_id, source, session, origin,
                              json.dumps(meta) if meta is not None else None, at.astimezone(timezone.utc).replace(tzinfo=None), juniper, orion)

    async def durable(self, turn_id, message, minutes=0):
        await self.db.execute("INSERT INTO chat_turn_path VALUES ($1, 'durable', 's1', $2, $3)", turn_id, START + timedelta(minutes=minutes), message)

    async def rows(self):
        return [store.from_row(ThreadKeepV1, r) for r in await self.db.fetch("SELECT * FROM chat_thread_keep ORDER BY turn_id, read_no")]

    async def moves(self):
        return await store.load_moves(self.db)

    async def states(self):
        return fold(await self.moves(), self.now, await store.load_threads(self.db))


def world(test, *, tables=True):
    import asyncpg

    async def go():
        name = f"keeper_{uuid.uuid4().hex[:12]}"
        admin = await asyncpg.connect(ADMIN_DSN)
        await admin.execute(f"CREATE DATABASE {name}")
        w = World(ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}")
        try:
            w.db = await w.connect()
            await w.db.execute(TABLES)
            if tables:
                await w.db.execute((REPO_ROOT / "services/orion-sql-db/manual_migration_chat_threads_v1.sql").read_text(encoding="utf-8"))
            await test(w)
        finally:
            for c in w.conns:
                await c.close()
            await admin.execute(f"DROP DATABASE {name} WITH (FORCE)")
            await admin.close()

    ct.STATUS.update(state="off", last_problem=None)
    asyncio.run(go())


LIMP = answer(("juniper", "The dog's been limping.", "opens", "new1", {"title": "The dog"}), ("orion", "Which leg?", "asks", "new1", {"owed_by": "juniper"}))


def test_a_turn_is_kept_once_with_its_row():
    async def test(w):
        await w.say("t1", "The dog's been limping.", "Which leg?")
        w.now = START + timedelta(minutes=11)
        model = Model(LIMP)
        assert await w.keeper(model).look() == ct.CATCH_UP_SEC and await w.keeper(model).look() == ct.CATCH_UP_SEC
        [row] = await w.rows()
        assert (row.outcome, row.attempts, row.read_no, row.model) == ("kept", 1, 1, "scripted") and row.raw_answer == LIMP and len(model.prompts) == 1
        [state] = (await w.states()).values()
        assert state.title == "The dog" and [(o.by, o.quote) for o in state.owed] == [("juniper", "Which leg?")] and [m.by_model for m in state.moves] == ["scripted"] * 2

    world(test)


def test_a_reply_that_never_came_leaves_orion_owing():
    async def test(w):
        await w.say("t1", "Which vet is open?", "")
        w.now = START + timedelta(minutes=31)
        await w.keeper(Model(answer(("juniper", "Which vet is open?", "asks", "new1", {"owed_by": "orion"})))).look()
        [state] = (await w.states()).values()
        assert [o.by for o in state.owed] == ["orion"] and (await w.rows())[0].orion_sha256 is None

    world(test)


def test_a_durable_turn_is_read_from_its_message_and_again_when_the_reply_is_saved():
    """Review focus 1. The second read adds Orion's half, and what she said is not there twice."""
    async def test(w):
        await w.durable("t1", "Which vet is open?")
        her = ("juniper", "Which vet is open?", "asks", "new1", {"owed_by": "orion"})
        model = Model(answer(her), answer(("juniper", "Which vet is open?", "adds", "t1", {}), ("orion", "The one on Elm.", "answers", "t1", {"answers": "q1"})))
        keeper = w.keeper(model)
        w.now = START + timedelta(minutes=29)
        await keeper.look()
        assert await w.rows() == []
        w.now = START + timedelta(minutes=31)
        await keeper.look()
        assert [r.read_no for r in await w.rows()] == [1] and len(await w.moves()) == 1
        await w.say("t1", "Which vet is open?", "The one on Elm.")      # an hour later
        w.now = START + timedelta(minutes=75)
        await keeper.look()
        await keeper.look()
        first, second = await w.rows()
        assert first.orion_sha256 is None and second.read_no == 2 and second.orion_sha256 and [d.reason for d in second.dropped] == ["read_before"]
        [state] = (await w.states()).values()
        assert state.owed == () and [m.quote for m in state.moves] == ["Which vet is open?", "The one on Elm."] and len(model.prompts) == 2
        await _all_rebuild(w)

    world(test)


def test_what_is_not_hers_is_not_read_and_what_orion_sent_her_is():
    async def test(w):
        await w.say("guest", "hi", "hello", source="hub_guest")
        await w.say("car", "hi", "hello", origin="car_clock")
        await w.say("room", "hi", "hello", meta={"external_room": {"platform": "town"}})
        await w.say("lost", "hi", "hello", source=None)
        await w.say("consult", "hi", "hello", session="consult-1")
        await w.say("unasked", None, "I saw a fox.", source=None, meta={"unsolicited": True})
        w.now = START + timedelta(minutes=11)
        await w.keeper(Model(answer(("orion", "I saw a fox.", "opens", "new1", {})))).look()
        assert [r.turn_id for r in await w.rows()] == ["unasked"] and [s.title for s in (await w.states()).values()] == ["I saw a fox."]

    world(test)


def test_a_missed_event_is_found_for_three_days():
    async def test(w):
        await w.say("old", "a", "b", minutes=-1)
        await w.say("kept", "a", "b", minutes=1)
        w.now = START + timedelta(hours=72)
        await w.keeper(Model()).look()
        assert [r.turn_id for r in await w.rows()] == ["kept"]

    world(test)


def test_the_event_makes_a_fresh_turn_ready_and_the_oldest_goes_first():
    async def test(w):
        for n in (3, 1, 2):
            await w.say(f"t{n}", f"word {n}", "b", minutes=n)
        model = Model()
        keeper = w.keeper(model)
        w.now = START + timedelta(minutes=4)
        await keeper.look()
        assert model.prompts == []
        for n in (3, 2, 1):
            keeper.wake(f"t{n}")
        await keeper.look()
        assert [next(n for n in "123" if f"word {n}" in p[p.rindex("NEW ["):]) for p in model.prompts] == ["1", "2", "3"]

    world(test)


def test_three_bad_answers_fail_the_turn_and_a_refusal_between_them_is_no_try():
    async def test(w):
        await w.say("t1", "a", "b")
        w.now = START + timedelta(minutes=11)
        model = Model("no json", NotAsked("shed:cabinet_hot"), CallFailed("timeout"), "no json", LIMP)
        keeper = w.keeper(model)
        rest = await keeper.look()
        [row] = await w.rows()
        assert (row.outcome, row.attempts, row.refused, row.last_refusal, row.finished_at) == ("waiting", 1, 1, "shed:cabinet_hot", None)
        assert row.raw_answer == "no json" and 0 < rest <= 180      # what the first try gave is still there
        assert await keeper.look() > 0 and len(model.prompts) == 2      # it does not ask while it is hot
        w.now += timedelta(seconds=rest + 1)
        await keeper.look()
        await keeper.look()
        [row] = await w.rows()
        assert (row.outcome, row.attempts, row.refused, row.last_refusal) == ("failed", 3, 1, "shed:cabinet_hot") and len(model.prompts) == 4
        assert [d.reason.split(":")[0] for d in row.dropped] == ["not_json"] and await w.moves() == []

    world(test)


def test_a_hot_afternoon_shows_every_turn_as_waiting():
    """Review focus 5. It is weather, not a fault, and each turn says so."""
    async def test(w):
        for n in range(3):
            await w.say(f"t{n}", "a", "b", minutes=n)
        w.now = START + timedelta(minutes=30)
        model = Model(*[NotAsked("shed:cabinet_hot")] * 50)
        keeper = w.keeper(model)
        for _ in range(40):
            w.now += timedelta(seconds=await keeper.look() + 1)
        rows = await w.rows()
        assert [r.outcome for r in rows] == ["waiting"] * 3 and all(r.attempts == 0 for r in rows) and rows[0].refused == 40 and rows[1].refused == 1
        assert all(w.now - r.asked_at < timedelta(minutes=30) for r in rows) and ct.STATUS["state"] == "waiting"
        model.answers.clear()
        w.now += timedelta(minutes=4)
        await keeper.look()
        assert [r.outcome for r in await w.rows()] == ["nothing"] * 3 and ct.STATUS["state"] == "working"

    world(test)


def test_a_correction_during_the_call_is_kept_and_the_row_says_it_was_not_seen():
    """Review focus 4."""
    async def test(w):
        await w.say("t1", "The dog's been limping.", "Which leg?")
        await w.say("t2", "ok so back left", "Poor thing.", minutes=5)
        w.now = START + timedelta(minutes=20)
        fixed = []

        async def slow(prompt):
            [opened, *_] = await w.moves()
            f = uuid.uuid4()
            move = ThreadMoveV1(move_id=move_id_for("t1", None, "stands", None, opened.thread_id, fix_id=f), thread_id=opened.thread_id, kind="stands", turn_id="t1",
                                made_by="orion", fix_id=f, because="it is right", made_in_turn="o1", said_at=w.now, created_at=w.now)
            other = await w.connect()
            async with other.transaction():
                await store.save_moves(other, [], [move])
            fixed.append(move.move_id)
            return answer(("juniper", "ok so back left", "answers", "t1", {"answers": "q1"}))

        await w.keeper(Model(LIMP, slow)).look()
        moves = await w.moves()
        fix = next(m for m in moves if m.move_id == fixed[0])
        assert [m.kind for m in moves] == ["opens", "asks", "stands", "answers"] and (await w.rows())[1].shown.seen_through_seq == fix.seq - 1
        await _all_rebuild(w)

    world(test)


def test_a_turn_nobody_read_in_three_days_gets_a_row_and_is_counted():
    """It was waiting, or the machinery was broken and it had no row, or its late reply was never read."""
    async def test(w):
        await w.say("before", "a", "b", minutes=-60 * 24 * 9)      # said long before the keeper's first look
        await w.say("done", "a", "b")
        await w.durable("late", "Which vet is open?")
        w.now = START + timedelta(minutes=31)
        keeper = w.keeper(Model())
        await keeper.look()
        await w.say("late", "Which vet is open?", "The one on Elm.")
        await w.say("hot", "a", "b", minutes=40)
        await w.say("norow", "a", "b", minutes=41)
        await w.say("tried", "a", "b", minutes=42)
        w.now = START + timedelta(hours=1)
        await store.save_keep(w.db, ThreadKeepV1(turn_id="hot", outcome="waiting", attempts=0, refused=4, last_refusal="shed:cabinet_hot", asked_at=w.now))
        [done] = [r for r in await w.rows() if r.turn_id == "done"]
        await store.save_keep(w.db, done.model_copy(update={"turn_id": "tried", "outcome": "failed", "raw_answer": "no json"}))
        w.now = START + timedelta(hours=73)
        keeper = w.keeper(Model(*[ct.NotReached("upstream_connect")] * 9))      # still away: it is counted all the same
        await keeper.look()
        await keeper.look()
        rows = {(r.turn_id, r.read_no): r for r in await w.rows()}
        assert {k: r.outcome for k, r in rows.items()} == {("done", 1): "nothing", ("late", 1): "nothing", ("late", 2): "missed", ("hot", 1): "missed",
                                                           ("norow", 1): "missed", ("tried", 1): "failed"}
        assert rows[("hot", 1)].refused == 4 and rows[("hot", 1)].finished_at == w.now and keeper.counts["missed"] == 3 and ct.STATUS["counts"]["missed"] == 3

    world(test)


def test_a_turn_that_waits_for_its_whole_first_three_days_is_counted_too():
    """Then every row there is waits, and the time of the first look can not be read from them."""
    async def test(w):
        await w.say("t1", "a", "b")
        keeper = w.keeper(Model(*[NotAsked("shed:cabinet_hot")] * 2000))
        w.now = START + timedelta(minutes=11)
        while w.now < START + timedelta(hours=74):
            await keeper.look()
            w.now += timedelta(minutes=30)
        [row] = await w.rows()
        assert row.outcome == "missed" and row.last_refusal == "shed:cabinet_hot" and keeper.counts["missed"] == 1

    world(test)


@pytest.mark.parametrize("restarts", [False, True])
def test_turns_lost_before_the_first_answer_ever_are_counted(restarts):
    """The likeliest time for broken machinery is the first deploy. Then no row tells when the first look was."""
    async def test(w):
        await w.say("before", "a", "b", minutes=-60 * 73)
        down = lambda: Model(*[ct.NotReached("upstream_connect")] * 999)
        w.now, keeper = START, w.keeper(down())
        for hour in range(0, 121, 4):
            w.now = START + timedelta(hours=hour)
            if hour % 12 == 0:
                await w.say(f"h{hour}", "a", "b", minutes=hour * 60 - 20)
            if restarts and hour % 28 == 0:
                keeper = w.keeper(down())
            await keeper.look()
        w.now = START + timedelta(hours=200)
        await w.keeper(Model()).look()
        assert {r.turn_id: r.outcome for r in await w.rows()} == {f"h{h}": "missed" for h in range(0, 121, 12)}

    world(test)


def test_when_the_count_fails_the_reading_goes_on_and_it_shows(monkeypatch):
    async def test(w):
        await w.db.execute("ALTER TABLE chat_thread_keep ADD CHECK (outcome <> 'missed')")
        await w.say("old", "a", "b")
        w.now = START
        keeper = w.keeper(Model())
        await keeper.look()
        await w.say("new", "a", "b", minutes=60 * 73)
        w.now = START + timedelta(hours=73, minutes=11)
        await keeper.look()
        assert [(r.turn_id, r.outcome) for r in await w.rows()] == [("new", "nothing")]
        assert ct.STATUS["state"] == "broken" and ct.STATUS["last_problem"] == "missed_not_counted (CheckViolationError:23514)"
        await w.say("hot", "a", "b", minutes=60 * 73 + 1)
        w.now += timedelta(minutes=10)
        await w.keeper(Model(NotAsked("shed:cabinet_hot"))).look()      # another process: its own first look is too late for "old"
        await keeper.look()
        assert ct.STATUS["count_problem"] == "CheckViolationError:23514"
        await w.db.execute("DELETE FROM chat_history_log WHERE id = 'old'")
        w.now += timedelta(minutes=30)
        await keeper.look()
        assert ct.STATUS["count_problem"] is None and ct.STATUS["state"] == "working"

    world(test)


def test_the_count_is_one_a_turn_once_an_hour_and_fourteen_days_back():
    async def test(w):
        await w.say("first", "a", "b", minutes=-60 * 24 * 20)
        w.now = START - timedelta(days=20) + timedelta(minutes=11)      # the keeper has run since long before
        await w.keeper(Model(answer())).look()
        await w.say("twin", "a", "b", minutes=1)
        await w.say("twin2", "a", "b", minutes=1)
        await w.db.execute("UPDATE chat_history_log SET correlation_id = 'twin' WHERE id = 'twin2'")
        await w.say("thirteen", "a", "b", minutes=-60 * 24 * 10)
        await w.say("fifteen", "a", "b", minutes=-60 * 24 * 12)
        w.now = START + timedelta(hours=73)
        keeper = w.keeper(Model(*[ct.NotReached("upstream_connect")] * 9))
        await keeper.look()
        assert {r.turn_id for r in await w.rows()} == {"first", "twin", "thirteen"} and keeper.counts["missed"] == 2
        await w.say("next", "a", "b", minutes=65)
        w.now = START + timedelta(hours=73, minutes=50)
        assert await keeper.count_missed(w.db, w.now) == 0      # past 72 hours only in a little while
        w.now = START + timedelta(hours=74, minutes=10)
        await keeper.look()
        assert "next" in {r.turn_id for r in await w.rows()}

    world(test)


def test_two_keepers_at_once_make_one_row():
    async def test(w):
        await w.say("t1", "The dog's been limping.", "Which leg?")
        w.now = START + timedelta(minutes=11)

        async def slow(prompt):
            await asyncio.sleep(0.3)
            return LIMP

        models = Model(slow), Model(slow)
        await asyncio.gather(*(w.keeper(m).look() for m in models))
        assert sum(len(m.prompts) for m in models) == 1 and len(await w.rows()) == 1
        # And when the lock was lost, the row that is finished wins, and the other keeper's moves are not saved.
        [row], keeper = await w.rows(), w.keeper(Model())
        with pytest.raises(ct.AlreadyKept):
            await keeper.save(w.db, row, [], [(await w.moves())[0].model_copy(update={"move_id": uuid.uuid4()})])
        assert len(await w.moves()) == 2

    world(test)


def test_when_the_row_is_refused_the_moves_are_not_there_either():
    async def test(w):
        await w.say("t1", "The dog's been limping.", "Which leg?")
        await w.db.execute("ALTER TABLE chat_thread_keep ADD CONSTRAINT no_kept CHECK (outcome <> 'kept')")
        w.now = START + timedelta(minutes=11)
        await w.keeper(Model(LIMP, LIMP, LIMP)).look()
        [row] = await w.rows()
        assert await w.moves() == [] and await store.load_threads(w.db) == []
        assert (row.outcome, row.attempts, row.raw_answer) == ("failed", 3, LIMP) and row.dropped[-1].reason == "not_saved:23514"

    world(test)


def test_an_answer_our_own_checks_fall_over_is_saved(monkeypatch):
    from orion.memory.threads import keeper as shared

    def falls_over(*a, **k):
        raise KeyError("words from a chat")

    monkeypatch.setattr(shared, "check_moves", falls_over)

    async def test(w):
        await w.say("t1", "a", "b")
        w.now = START + timedelta(minutes=11)
        await w.keeper(Model(LIMP, LIMP, LIMP)).look()
        [row] = await w.rows()
        assert (row.outcome, row.raw_answer, [d.reason for d in row.dropped]) == ("failed", LIMP, ["check_crashed:KeyError"])

    world(test)


def test_machinery_that_does_not_work_is_not_a_try_and_is_never_silent():
    async def test(w):
        await w.say("t1", "a", "b")
        await w.say("t2", "c", "d", minutes=1)
        w.now = START + timedelta(minutes=20)
        await w.say("t3", "e", "f", minutes=2)
        model = Model(*[ct.NotReached("upstream_connect")] * 60)
        keeper = w.keeper(model)
        for n in range(1, 31):                                                # a whole day away
            assert await keeper.look() == ct.CATCH_UP_SEC and len(model.prompts) == n * ct.MISSES
            assert await w.rows() == [] and ct.STATUS["state"] == "broken" and ct.STATUS["last_problem"] == "upstream_connect"
        await keeper.look()
        assert [(r.outcome, r.attempts) for r in await w.rows()] == [("nothing", 1)] * 3 and ct.STATUS["state"] == "working"

    world(test)


@pytest.mark.parametrize("what", ["not_reached", "our own code"])
def test_one_turn_that_never_reaches_a_model_does_not_keep_the_others_waiting(what, monkeypatch, caplog):
    async def test(w):
        for n in range(1, 7):
            await w.say(f"t{n}", "poison" if n in (1, 2) else f"word {n}", "b", minutes=n)
        w.now = START + timedelta(minutes=30)

        async def ask(prompt, options):
            if "poison" in prompt[prompt.rindex("NEW ["):]:
                raise ct.NotReached("upstream_http_5xx")
            return Reply('{"moves": []}', "scripted", 5)

        if what == "our own code":
            real = ct.keep_turn

            def falls_over(turn, *a, **k):
                if turn.juniper == "poison":
                    raise AttributeError("secret words")
                return real(turn, *a, **k)

            monkeypatch.setattr(ct, "keep_turn", falls_over)
        keeper = w.keeper(ask)
        for _ in range(5):
            await keeper.look()
            assert ct.STATUS["state"] == "broken"
        await keeper.look()
        assert {r.turn_id for r in await w.rows() if r.outcome == "nothing"} == {"t3", "t4", "t5", "t6"}
        for n in range(7, 20):
            await w.say(f"t{n}", f"word {n}", "b", minutes=n)
            await keeper.look()
        rows = {r.turn_id: r for r in await w.rows()}
        assert len(rows) == (19 if what == "not_reached" else 17) and "secret words" not in caplog.text
        if what == "not_reached":
            assert [(rows[t].outcome, rows[t].attempts, rows[t].dropped[0].reason) for t in ("t1", "t2")] == [("failed", 3, "not_reached")] * 2
            assert ct.STATUS["state"] == "working"
        else:
            assert "AttributeError" in ct.STATUS["last_problem"]      # it never became a row, and it shows

    world(test)


def test_no_call_goes_out_when_it_was_stopped_first():
    async def test(w):
        await w.say("t1", "The dog's been limping.", "Which leg?")
        await w.say("t2", "The dog again.", "b", minutes=60 * 24 * 9)
        w.now = START + timedelta(minutes=11)
        await w.keeper(Model(LIMP)).look()
        w.now = START + timedelta(days=9, minutes=11)
        model = Model()

        def slow(text):
            time.sleep(0.5)
            return None

        task = asyncio.create_task(w.keeper(model, embed=slow).look())
        await asyncio.sleep(0.3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(1)
        assert model.prompts == []

    world(test)


def test_a_call_that_is_under_way_ends_when_the_keeper_is_stopped():
    async def test(w):
        await w.say("t1", "a", "b")
        w.now = START + timedelta(minutes=11)
        ended = []

        async def hangs(prompt):
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                ended.append(True)
                raise

        task = asyncio.create_task(w.keeper(Model(hangs)).look())
        await asyncio.sleep(0.4)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.1)
        assert ended == [True]

    world(test)


def test_a_message_of_somebody_elses_session_that_was_never_saved_is_not_read():
    async def test(w):
        for session in ct.OTHER_SESSIONS:
            await w.db.execute("INSERT INTO chat_turn_path VALUES ($1, 'durable', $2, $3, 'words')", f"x-{session}", f"{session}9", START)
        w.now = START + timedelta(minutes=40)
        model = Model()
        await w.keeper(model).look()
        assert model.prompts == [] and await w.rows() == []

    world(test)


def test_a_prompt_can_be_made_again_after_an_earlier_turn_got_its_reply():
    async def test(w):
        await w.durable("t0", "Is the vet open?")
        await w.say("t1", "Which vet is open?", "")
        await w.say("t2", "The dog's been limping.", "Which leg?", minutes=1)
        w.now = START + timedelta(minutes=35)
        await w.keeper(Model()).look()
        await w.db.execute("UPDATE chat_history_log SET response = 'The one on Elm.' WHERE id = 't1'")
        await w.keeper(Model()).look()
        rows = await _all_rebuild(w, but=("t0",))
        assert next(r for r in rows if r.turn_id == "t2").shown.recent_halves["t1"][1] is None

    world(test)


def test_the_row_says_which_telling_of_a_thread_was_seen():
    async def test(w):
        await w.say("t1", "The dog's been limping.", "Which leg?")
        w.now = START + timedelta(minutes=11)
        await w.keeper(Model(LIMP)).look()
        [thread] = await store.load_threads(w.db)
        telling = ThreadTellingV1(thread_id=thread.thread_id, version=3, title="The dog", gist="A limp.", why_now="first", created_at=w.now,
                                  story=[{"id": "s1", "text": "A limp.", "messages": [{"id": "t1", "side": "juniper"}], "basis": "said"}])
        await store.save_telling(w.db, telling)
        await w.say("t2", "Back left.", "b", minutes=12)
        w.now = START + timedelta(minutes=23)
        await w.keeper(Model()).look()
        assert (await w.rows())[1].shown.tellings == {thread.thread_id: 3}

    world(test)


def test_tables_that_are_not_there_show_as_broken_and_it_goes_on():
    async def test(w):
        await w.say("t1", "a", "b")
        w.now = START + timedelta(minutes=20)
        stop = asyncio.Event()
        task = asyncio.create_task(w.keeper(Model()).run_forever(stop))
        await asyncio.sleep(0.5)
        assert ct.STATUS["state"] == "broken" and "UndefinedTable" in ct.STATUS["last_problem"] and not task.done()
        stop.set()
        await asyncio.wait_for(task, 5)

    world(test, tables=False)


def test_it_looks_at_once_wakes_on_the_event_and_stops_while_a_call_hangs():
    async def test(w):
        await w.say("t1", "a", "b")
        w.now = START + timedelta(minutes=11)

        async def hangs(prompt):
            await asyncio.sleep(3600)

        keeper = w.keeper(Model('{"moves": []}', hangs))
        task = asyncio.create_task(keeper.run_forever(asyncio.Event()))
        await asyncio.sleep(0.4)
        assert [r.turn_id for r in await w.rows()] == ["t1"]
        await w.say("t2", "c", "d", minutes=10)
        keeper.wake("t2")
        await asyncio.sleep(0.4)
        assert len(keeper.ask.prompts) == 2
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)

    world(test)


def test_the_log_holds_no_word_of_a_chat(caplog):
    async def test(w):
        await w.say("t1", "The dog's been limping.", "Which leg?")
        await w.say("t2", "secretword one", "secretword two", minutes=1)
        w.now = START + timedelta(minutes=20)
        await w.keeper(Model(LIMP, "secretword no json", NotAsked("shed:cabinet_hot"))).look()

    with caplog.at_level(logging.DEBUG):
        world(test)
    assert "chat_threads_kept turn=t1" in caplog.text and "chat_threads_waiting" in caplog.text
    for word in ("limping", "leg", "secretword", "The dog"):
        assert word not in caplog.text


# --- the prompt can be made again --------------------------------------------------------------


async def _all_rebuild(w, but=()):
    turns = {t.turn_id: t for t in (turn_from_row(dict(r)) for r in await w.db.fetch("SELECT * FROM chat_history_log"))}
    moves, threads, rows = await w.moves(), await store.load_threads(w.db), await w.rows()
    for row in (r for r in rows if r.turn_id not in but):
        assert sha(prompt_again(row, turns, moves, threads)) == row.input_sha256, row.turn_id
    return rows


def test_every_prompt_can_be_made_again_with_a_late_turn_and_a_join():
    async def test(w):
        oracle = Oracle()

        async def ask(prompt, options):
            return oracle(prompt, options)

        keeper = w.keeper(ask)
        turns = sorted(fixture_turns(), key=lambda t: t.said_at)
        late = turns[3]
        for n, t in enumerate(turns):
            if t is late:
                continue
            await w.say(t.turn_id, t.juniper, t.orion, at=t.said_at, source="hub_orion" if t.juniper else None, meta=None if t.juniper else {"unsolicited": True})
            w.now = t.said_at + timedelta(minutes=11)
            await keeper.look()
            if n == 6:      # saved hours after it was said, when later turns are already kept
                await w.say(late.turn_id, late.juniper, late.orion, at=late.said_at)
                await keeper.look()
            if n == 8:
                a, b = list((await w.states()).values())[:2]
                f = uuid.uuid4()
                join = ThreadMoveV1(move_id=move_id_for(t.turn_id, None, "join", None, a.thread_id, fix_id=f, other_thread=b.thread_id), thread_id=a.thread_id, kind="join",
                                    other_thread=b.thread_id, turn_id=t.turn_id, made_by="orion", fix_id=f, because="one thing", made_in_turn="o", said_at=w.now, created_at=w.now)
                async with w.db.transaction():
                    await store.save_moves(w.db, [], [join])
        rows = await _all_rebuild(w)
        assert len(rows) == len(turns) and sum(bool(r.shown.open_threads) for r in rows) > 5
        assert any(m.kind == "join" for m in await w.moves())

    world(test)

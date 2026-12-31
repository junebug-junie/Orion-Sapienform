"""A pursuit on real Postgres: opened -> trail -> choice -> the turn's end -> picked up -> ended (app/pursuit_store.py).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import REPO_ROOT, pytestmark, with_db  # noqa: E402, F401

from app.pursuit_store import STALE_TURN, Pursuits, keep_marked_shown  # noqa: E402
from orion.schemas.orion_pursuit import PursuitActRequestV1, PursuitStepRequestV1, PursuitTurnEndV1  # noqa: E402

SQL_DB = REPO_ROOT / "services/orion-sql-db"
MIGRATIONS = ("orion_want_v1", "orion_want_life_v1", "orion_pursuit_v1", "orion_pursuit_v1", "orion_pursuit_turn_v1", "orion_pursuit_turn_v1", "orion_pursuit_second_hand_v1", "orion_pursuit_second_hand_v1", "orion_pursuit_step_ways_v1", "orion_pursuit_step_ways_v1")     # twice: safe to run again
T = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
WANT = "want_aaaaaaaaaaaa"
TABLES = """
DROP TABLE IF EXISTS chat_history_log;
CREATE TABLE chat_history_log (id text, correlation_id text, source text, prompt text, created_at timestamp, reply_turn_id text, speaker text);
DROP TABLE IF EXISTS chat_turn_path;
CREATE TABLE chat_turn_path (chat_correlation_id text PRIMARY KEY, claimed_at timestamptz);
DROP TABLE IF EXISTS cockpit_turn_sighting;
CREATE TABLE cockpit_turn_sighting (correlation_id text, seq int, created_at timestamp);
DROP TABLE IF EXISTS durable_admission_runs;
CREATE TABLE durable_admission_runs (run_id text PRIMARY KEY, request jsonb, terminal text);
DROP TABLE IF EXISTS durable_resource_events;
CREATE TABLE durable_resource_events (entry_id text PRIMARY KEY, run_id text, event text, payload jsonb);
CREATE TABLE orion_project (project_id text);
DROP TABLE IF EXISTS harness_turn_trace;
CREATE TABLE harness_turn_trace (correlation_id text PRIMARY KEY, run_artifact jsonb);
ALTER TABLE grammar_acts ADD COLUMN IF NOT EXISTS closed_at timestamptz;
"""


class World:
    def __init__(self, pool):
        self.pool, self.now, self.sent, self.up = pool, T, [], True
        self.desk = Pursuits(pool, self.publish, now=lambda: self.now)

    async def publish(self, channel, kind, model, corr):
        if self.up:
            self.sent.append(model)
        return self.up

    async def sql(self, sql, *params):
        async with self.pool.connection() as conn:
            cur = await conn.execute(sql, params or None)
            return await cur.fetchall() if cur.description else []

    async def setup(self):
        import temporal_self_fixture_db as fdb

        async with self.pool.connection() as conn:
            for text in (TABLES, *((SQL_DB / f"manual_migration_{n}.sql").read_text() for n in MIGRATIONS)):
                for s in fdb.statements(text):
                    await conn.execute(s)
        return self

    async def act(self, op, turn="t1", because="it matters", **kw):
        self.now += timedelta(seconds=1)
        return await self.desk.act(PursuitActRequestV1(op=op, turn_id=turn, because=because, **kw))

    async def open(self, turn="t1", words="why does the pond freeze", **kw):
        a = await self.act("open", turn, words=words, about=kw.pop("about", "question"), **kw)
        assert a.status == "stored", a.reason
        return a.pursuit_id

    async def step(self, turn="t1", kind="note", words="read the log", because="it may show", **kw):
        self.now += timedelta(seconds=1)
        return await self.desk.step(PursuitStepRequestV1(turn_id=turn, kind=kind, words=words, because=because, **kw))

    async def end(self, turn="t1", sources=()):
        self.now += timedelta(seconds=1)
        return await self.desk.turn_ended(PursuitTurnEndV1(turn_id=turn, outside_sources=None if sources is None else list(sources)))

    async def state(self, pid):
        return (await self.desk.trail(pid)).pursuit


def db(fn):
    def run():
        async def go(pool):
            await fn(await World(pool).setup())
        with_db(go)
    run.__name__, run.__doc__ = fn.__name__, fn.__doc__
    return run


@db
async def test_a_turn_that_ends_with_no_choice_leaves_it_paused_and_next_steps_change_nothing(w):
    pid = await w.open()
    for n in range(3):
        assert (await w.step(kind="next_step", words=f"todo {n}")).status == "stored"
    assert await w.end() == [pid]
    p = await w.state(pid)
    assert (p.state, p.next_kind, p.active_turn_id) == ("paused", None, None)
    w.now += timedelta(days=1)
    await w.desk.sweep()
    assert (await w.state(pid)).state == "paused"
    assert await w.end() == []      # said twice: the first one counted


@db
async def test_a_choice_is_kept_through_the_end_and_the_answer_says_turns_do_not_start_yet(w):
    pid = await w.open()
    a = await w.act("next", next="at", at=T + timedelta(hours=3))
    assert a.status == "stored" and "do not start by themselves now" in a.summary
    assert (await w.act("next", next="at", at=T + timedelta(hours=3))).moment_id == a.moment_id   # cortex sent it twice
    await w.end()
    p = await w.state(pid)
    assert (p.state, p.next_kind, p.wake_at) == ("waiting", "at", T + timedelta(hours=3))
    assert (await w.act("next", "t9", next="now")).reason.startswith("this turn holds no pursuit")
    assert "does not hold it" in (await w.act("next", "t9", next="now", pursuit_id=pid)).reason


@db
async def test_a_time_that_has_passed_and_a_record_nobody_can_see_are_refused(w):
    await w.open()
    assert "has passed" in (await w.act("next", next="at", at=T - timedelta(hours=1))).reason
    assert "no kind of record" in (await w.act("next", next="wait", wait_ref="record:wish:1")).reason
    assert "a person is not something" in (await w.act("next", next="wait", wait_ref="record:person:x")).reason
    assert (await w.act("next", next="wait", wait_ref="record:act:act_not_there_yet")).status == "stored"


@db
async def test_acts_are_filed_after_the_commit_and_again_when_the_ledger_never_got_them(w):
    w.up = False
    pid = await w.open()
    assert w.sent == []
    w.up = True
    w.now += timedelta(minutes=5)
    assert (await w.desk.sweep())["acts_filed_again"] == 1
    assert [e.event_kind for e in w.sent] == ["act_opened", "act_closed"] and w.sent[0].act.object_ref == f"pursuit:{pid}"
    [row] = await w.sql("SELECT opening_act_id FROM orion_pursuit")
    assert row["opening_act_id"] == w.sent[0].act.act_id


@db
async def test_the_sixth_open_one_is_refused_and_a_paused_one_needs_a_free_place(w):
    first = await w.open("t0")
    await w.end("t0")
    for n in range(5):
        await w.open(f"o{n}", words=f"thing {n}")
    assert "5 pursuits are open already" in (await w.act("open", "o9", words="one more", about="thing")).reason
    assert "5 pursuits are open already" in (await w.act("pick_up", "o9", pursuit_id=first)).reason
    assert (await w.act("open", "o1", words="thing 1", about="thing")).status == "stored"       # the same one again


@db
async def test_the_outside_mark_travels_and_a_marked_trail_opens_nothing(w):
    pid = await w.open()
    await w.step()
    await w.act("next", next="now")
    await w.end(sources=["WebFetch"])
    got = await w.act("pick_up", "t2", pursuit_id=pid)
    assert got.status == "stored" and "written after outside content" in got.trail
    assert "cannot open another" in (await w.act("open", "t2", words="something new", about="thing")).reason
    await w.act("next", "t2", next="now")
    await w.end("t2")       # it read nothing outside itself
    t = await w.desk.trail(pid)
    assert t.marked_turns == [1, 2]
    assert [m.outside_sources for m in t.moments if m.verdict == "turn_ended"] == [["WebFetch"], [f"trail:{pid}"]]
    # A chat that only opened the trail is marked too, but may open one of its own.
    await w.desk.trail(pid, "t3")
    other = await w.open("t3", words="another")
    await w.end("t3")
    assert (await w.desk.trail(other)).marked_turns == [1]


@db
async def test_a_turn_whose_prompt_held_marked_words_carries_the_mark_to_what_it_opens(w):
    pid = await w.open()
    await w.end(sources=["WebFetch"])
    await keep_marked_shown(w.pool, "letter", [pid])
    await keep_marked_shown(w.pool, "letter", [pid])        # a try that is made again
    other = await w.open("letter", words="another")
    await w.end("letter")
    t = await w.desk.trail(other)
    assert t.marked_turns == [1] and [m.outside_sources for m in t.moments if m.verdict == "turn_ended"] == [[f"trail:{pid}"]]


@db
async def test_a_clean_trail_is_not_marked_and_an_unknown_end_is(w):
    a, b = await w.open("a", words="a"), await w.open("b", words="b")
    await w.end("a")
    await w.end("b", sources=None)
    assert (await w.desk.trail(a)).marked_turns == [] and (await w.desk.trail(b)).marked_turns == [1]
    assert (await w.act("pick_up", "c", pursuit_id=a)).status == "stored"
    assert (await w.act("open", "c", words="new", about="thing")).status == "stored"


@db
async def test_a_second_question_waits_for_her_own_later_message(w):
    await w.open()
    q = await w.step(kind="ask", words="may I use the pump data?")
    assert "not answered yet" in (await w.step(kind="ask", words="did you see my question?")).reason
    close = dict(kind="note", words="she said yes", closes_step_id=q.step_id)
    assert "Nothing else is closed" in (await w.step(**close, closed_as="dropped")).reason
    assert "name the chat turn" in (await w.step(**close, closed_as="answered")).reason
    await w.sql("INSERT INTO chat_history_log VALUES ('c0', 'early', 'hub_orion', 'hi', %s::timestamptz AT TIME ZONE 'UTC', NULL)", T - timedelta(hours=1))
    assert "sent after the question" in (await w.step(**close, closed_as="answered", refs=["chat:early"])).reason
    await w.sql("INSERT INTO chat_history_log VALUES ('c1', 'late', 'hub_orion', 'yes', %s::timestamptz AT TIME ZONE 'UTC', NULL)", w.now + timedelta(minutes=1))
    assert (await w.step(**close, closed_as="answered", refs=["chat:late"])).status == "stored"
    assert (await w.step(kind="ask", words="and the shed data?")).status == "stored"


@db
async def test_the_message_orion_was_answering_when_they_asked_is_not_her_answer(w):
    """The order of the live rows (read 2026-12-26): a chat row is stored when its turn ends, minutes after she wrote."""
    utc = "%s::timestamptz AT TIME ZONE 'UTC'"
    await w.open("att-1")
    q = await w.step("att-1", kind="ask", words="may I use the pump data?")
    asked = w.now
    await w.end("att-1")

    async def chat(corr, attempt, sent, stored, claimed=True):
        await w.sql(f"INSERT INTO chat_history_log VALUES (%s, %s, 'hub_orion', 'hi', {utc}, %s)", corr, corr, stored, attempt)
        if claimed:
            await w.sql("INSERT INTO chat_turn_path VALUES (%s, %s)", corr, sent)
        else:
            await w.sql(f"INSERT INTO cockpit_turn_sighting VALUES (%s, 0, {utc})", attempt, sent)

    m = timedelta(minutes=1)
    await chat("msg-1", "att-1", asked - 4 * m, asked + 3 * m)                      # the asking turn itself
    await chat("msg-2", "att-2", asked - 2 * m, asked + 5 * m)                      # sent before, answered beside it
    await chat("msg-3", "att-3", asked - 2 * m, asked + 6 * m, claimed=False)       # the same, before chat was durable
    await chat("msg-4", "att-4", asked + 7 * m, asked + 12 * m)
    w.now = asked + 20 * m
    [pid] = [r["pursuit_id"] for r in await w.sql("SELECT pursuit_id FROM orion_pursuit")]
    await w.act("pick_up", "att-5", pursuit_id=pid)
    close = dict(kind="note", words="she said yes", closes_step_id=q.step_id, closed_as="answered")
    for ref in ("msg-1", "att-1", "msg-2", "att-2", "msg-3", "att-3"):
        assert "sent after the question" in (await w.step("att-5", **close, refs=[f"chat:{ref}"])).reason, ref
    assert (await w.step("att-5", **close, refs=["chat:msg-4"])).status == "stored"


@db
async def test_every_choice_sent_twice_is_stored_once(w):
    pid = await w.open()
    for kw in ({"next": "now"}, {"next": "at", "at": T + timedelta(hours=3)}, {"next": "wait", "wait_ref": "juniper_chat"}, {"next": "finish"}):
        first, again = await w.act("next", **kw, pursuit_id=pid), await w.act("next", **kw, pursuit_id=pid)
        assert first.status == again.status == "stored" and first.moment_id == again.moment_id, kw
    a = await w.open("t2", words="two")
    one = await w.step("t2", refs=[f"pursuit:{a}"])
    assert (await w.step("t2", refs=[f"pursuit:{a}"])).step_id == one.step_id
    assert (await w.step("t2", refs=[f"pursuit:{pid}"])).step_id != one.step_id      # another record is another step


@db
async def test_words_from_a_turn_that_did_not_pick_it_up_are_judged_by_that_turn(w):
    gone, rule, clean = [await w.open(f"o{n}", words=f"thing {n}") for n in range(3)]
    for n in range(3):
        await w.end(f"o{n}")
    assert (await w.act("next", "web", "PLANTED", next="let_go", pursuit_id=gone)).status == "stored"
    assert (await w.step("web", kind="broke_my_rule", words="PLANTED", pursuit_id=rule)).status == "stored"
    assert "does not hold it" in (await w.step("web", words="more", pursuit_id=rule)).reason        # saying that is not picking it up
    assert "does not hold it" in (await w.act("next", "web", next="now", pursuit_id=rule)).reason
    assert "another turn is working on it" in (await w.step("else", kind="broke_my_rule", words="x", pursuit_id=rule)).reason
    await w.end("web", ["WebFetch"])
    assert (await w.act("next", "chat", next="let_go", pursuit_id=clean)).status == "stored"
    await w.end("chat")
    assert [(await w.desk.trail(p)).marked_turns for p in (gone, rule, clean)] == [[2], [2], []]
    assert [(await w.state(p)).state for p in (gone, rule, clean)] == ["let_go", "paused", "let_go"]
    assert "written after outside content" in (await w.act("pick_up", "t9", pursuit_id=rule)).trail


@db
async def test_a_turn_can_pick_up_what_it_just_said_broke_the_rule(w):
    pid = await w.open()
    await w.end()
    await w.step("t2", kind="broke_my_rule", words="it was about a silence", pursuit_id=pid)
    assert (await w.act("pick_up", "t2", pursuit_id=pid)).state == "open"
    assert (await w.step("t2")).status == "stored"
    p = await w.state(pid)
    assert (p.turn_no, p.active_turn_id, p.broke_my_rule) == (2, "t2", True)


@db
async def test_endings_name_only_what_exists_and_are_looked_at_again(w):
    pid, other = await w.open(), await w.open("t2", words="other")
    assert "not on record" in (await w.act("next", next="finish", left_refs=["pursuit:pursuit_ffffffffffff"])).reason
    assert "no kind of record" in (await w.act("next", next="finish", left_refs=["wish:1"])).reason
    assert "not in your sandbox" in (await w.act("next", next="finish", left_refs=["file:notes/pond.md"])).reason
    a = await w.act("next", next="finish", left_refs=["file:notes/pond.md", f"pursuit:{other}"], seen_in_sandbox=["file:notes/pond.md"])
    assert a.status == "stored" and a.state == "finished"
    await w.end()
    assert [(x.ref[:5], x.status) for x in (await w.desk.trail(pid)).left_now] == [("file:", "could_not_check"), ("pursu", "there")]
    await w.sql("DELETE FROM orion_pursuit WHERE pursuit_id = %s", other)
    t = await w.desk.trail(pid)
    assert t.left_now[1].status == "gone" and t.pursuit.left_refs[1].status == "there" and "gone since" in t.text
    assert "it has ended" in (await w.act("pick_up", "t5", pursuit_id=pid)).reason
    bare = await w.open("t6", words="bare")
    assert "told only" in (await w.act("next", "t6", next="let_go", pursuit_id=bare)).summary


@db
async def test_a_trail_is_not_what_its_ending_left_behind(w):
    pid = await w.open()
    mine = (await w.step(kind="next_step", words="read the pond log")).step_id
    other = await w.open("t2", words="other")
    theirs = (await w.step("t2", words="a note")).step_id
    [m] = (await w.desk.trail(pid)).moments
    for ref in (f"step:{mine}", f"step:{theirs}", f"pursuit:{pid}", f"act:{m.act_id}"):
        a = await w.act("next", next="finish", left_refs=[f"pursuit:{other}", ref])
        assert a.status == "refused" and "on a trail" in a.reason, ref
    assert (await w.state(pid)).state == "open"
    await w.sql("INSERT INTO grammar_acts (act_id) VALUES ('act_0000000a')")
    assert (await w.act("next", next="finish", left_refs=["act:act_0000000a"])).status == "stored"
    text = (await w.desk.trail(pid)).text
    assert "Next steps left open when it ended" in text and "you left yourself" not in text


@db
async def test_a_stop_ends_it_keeps_the_trail_and_only_primes_is_an_act(w):
    pid, two = await w.open(), await w.open("t2", words="two")
    await w.step()
    n = len(w.sent)
    s = await w.act("stop", None, "the house needs the GPU", pursuit_id=pid, stopped_by="juniper")
    assert s.state == "stopped" and s.act_id is None and len(w.sent) == n
    assert "it has ended: stopped by juniper" in (await w.step(words="more", pursuit_id=pid)).reason
    await w.end()
    t = await w.desk.trail(pid)
    assert t.pursuit.state == "stopped" and len(t.steps) == 1 and "the house needs the GPU" in t.text
    p = await w.act("stop", None, "not now", pursuit_id=two, stopped_by="prime")
    assert len(w.sent) == n + 2 and p.act_id == w.sent[-1].act.act_id


@db
async def test_a_want_has_to_be_held_and_carries_one_pursuit(w):
    ask = dict(words="the pond", about="thing", want_id=WANT)
    assert "not a want you hold" in (await w.act("open", **ask)).reason
    for n, action in enumerate(("spoke", "held")):
        at = T + timedelta(seconds=n)
        await w.sql("INSERT INTO orion_want_event (event_id, want_id, action, words, because, status, at, turn_corr, supersedes_event_id, stored_at, about)"
                    " VALUES (%s, %s, %s, 'a pond', 'why', 'active', %s, 'x', %s, %s, '{}')", f"wantev_{n:012x}", WANT, action, at,
                    f"wantev_{0:012x}" if n else None, at)
    pid = await w.open(**ask)
    assert w.sent[0].act.goal_ref == f"want:{WANT}"
    assert "already has an open pursuit" in (await w.act("open", "t2", **{**ask, "words": "the pond again"})).reason
    assert (await w.act("next", next="wait", wait_ref="next_touch", pursuit_id=pid)).status == "stored"
    await w.open("t3", words="no want")
    assert "needs a want" in (await w.act("next", "t3", next="wait", wait_ref="next_touch")).reason


@db
async def test_a_turn_nobody_reported_ends_after_hours_and_counts_as_marked(w):
    pid = await w.open()
    w.now += STALE_TURN - timedelta(minutes=1)
    assert (await w.desk.sweep())["stale_turns"] == 0
    await w.step(words="still here")
    w.now += timedelta(minutes=5)
    assert (await w.desk.sweep())["stale_turns"] == 0       # it wrote a step a moment ago
    w.now += STALE_TURN
    assert (await w.desk.sweep())["stale_turns"] == 1
    t = await w.desk.trail(pid)
    assert t.pursuit.state == "paused" and t.marked_turns == [1]


@db
async def test_a_pursuit_opened_in_a_take_on_names_primes_act(w):
    # The shape of a live row (read 2026-12-26): the turn runs under the attempt's id, not the request's correlation_id.
    act, request_corr, turn = "act_" + "2" * 24, "97503a55-d421-5f7d-aa8a-1eb6fd77d6d8", "0ab7124a-2b00-5263-93dd-893c5f95caa5"
    await w.sql("INSERT INTO durable_admission_runs VALUES ('intention-4ae6ca29bff325f9', jsonb_build_object('workflow', 'intention.carry',"
                " 'correlation_id', %s::text, 'brief', jsonb_build_object('prime_act_id', %s::text)), NULL)", request_corr, act)
    await w.sql("INSERT INTO durable_resource_events VALUES ('e1', 'intention-4ae6ca29bff325f9', 'run.started',"
                " jsonb_build_object('detail', jsonb_build_object('step_correlation_id', %s::text)))", turn)
    await w.open(turn)
    assert w.sent[0].act.parent_act_id == act
    await w.open("another-turn", words="something else")
    assert w.sent[-1].act.parent_act_id is None


@db
async def test_the_list_names_the_pursuits_whose_opening_words_followed_outside_content(w):
    clean, web, unknown = [await w.open(f"m{n}", words=f"thing {n}") for n in range(3)]
    now_open = await w.open("m9", words="still in its first turn")
    await w.end("m0")
    await w.end("m1", ["WebFetch"])
    await w.end("m2", None)
    await w.act("pick_up", "m3", pursuit_id=clean)
    await w.end("m3", ["WebFetch"])         # a later turn does not change who wrote the opening words
    assert set((await w.desk.listing()).marked) == {web, unknown, now_open}


@db
async def test_opens_at_once_cannot_all_take_the_last_place(w):
    for n in range(4):
        await w.open(f"o{n}", words=f"thing {n}")
    got = await asyncio.gather(*(w.desk.act(PursuitActRequestV1(op="open", turn_id=f"r{n}", because="b", words=f"race {n}", about="thing")) for n in range(3)))
    assert sorted(a.status for a in got) == ["refused", "refused", "stored"]


def made(*quotes, offer=False):
    return [{"quote": q, "offer": offer, "force": "offers" if offer else "commits", "doer": "orion", "done_when": "a file with the count exists", "settles_in": "run"} for q in quotes]


@db
async def test_a_promise_of_its_turns_stays_owed_on_the_trail_also_after_a_stop(w):
    from orion.grammar.promise_acts import promise_act_id, promise_ref

    async def trace(turn, items):
        await w.sql("INSERT INTO harness_turn_trace VALUES (%s, %s::jsonb)", turn, json.dumps({"reflection": {"promises_made": items}} if items is not None else {}))
    pid = await w.open("t1")
    await trace("t1", [*made("I could also paint it.", offer=True), *made("I'll count the frogs tonight.", "I'll write\nthe count down.")])
    assert "frogs" not in (await w.desk.trail(pid)).text       # the turn that made it still runs
    await w.act("next", "t1", next="wait", wait_ref="juniper_chat")
    await w.desk.turn_ended(PursuitTurnEndV1(turn_id="t1", outside_sources=[], ran=True))
    text = (await w.desk.trail(pid)).text
    assert "[promise:t1/1] turn 1" in text and "> I'll count the frogs tonight." in text and "[promise:t1/2]" in text and "paint" not in text

    await w.act("pick_up", "t2", pursuit_id=pid)
    sent = (await w.desk.trail(pid)).promises                 # what Juniper's page draws, the same list as the text
    assert sent.read and [(o.ref, o.turn_no) for o in sent.owed] == [("promise:t1/1", 1), ("promise:t1/2", 1)] and sent.owed[0].quote == "I'll count the frogs tonight."
    assert "not on record" in (await w.step("t2", refs=["promise:t1/7"])).reason
    assert "not on record" in (await w.step("t2", refs=["promise:t1/0"])).reason       # an offer is no promise
    assert (await w.step("t2", words="counted 4 frogs", refs=["promise:t1/1"])).status == "stored"
    await w.act("stop", None, "enough", pursuit_id=pid, stopped_by="juniper")
    await w.desk.turn_ended(PursuitTurnEndV1(turn_id="t2", outside_sources=[], ran=True))
    text = (await w.desk.trail(pid)).text
    assert "[promise:t1/1]" not in text and "> I'll write the count down." in text and "No list of promises is stored for turn 2" in text

    act = promise_act_id(promise_ref("t1", 2))
    cols = {r["column_name"] for r in await w.sql("SELECT column_name FROM information_schema.columns WHERE table_name = 'grammar_acts' AND is_nullable = 'NO' AND column_default IS NULL")}
    row = {**{c: "x" for c in cols if c not in ("created_at", "updated_at")}, **{c: T for c in cols if c in ("created_at", "updated_at")}, "act_id": act, "outcome_value": 0.0, "closed_at": T}
    await w.sql(f"INSERT INTO grammar_acts ({', '.join(row)}) VALUES ({', '.join(['%s'] * len(row))})", *row.values())
    assert "its time is over" in (await w.desk.trail(pid)).text
    await w.sql("UPDATE grammar_acts SET outcome_value = 1 WHERE act_id = %s", act)
    assert "promised" not in (await w.desk.trail(pid)).text.split("No list of promises")[0]


@db
async def test_promises_that_can_not_be_read_are_not_read_as_none(w):
    pid = await w.open("t1")
    await w.desk.turn_ended(PursuitTurnEndV1(turn_id="t1", outside_sources=[], ran=True))
    await w.sql("DROP TABLE harness_turn_trace")
    assert "could not be read just now" in (await w.desk.trail(pid, "t2")).text

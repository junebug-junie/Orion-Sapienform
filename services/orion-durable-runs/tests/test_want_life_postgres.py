"""The life of a want on real Postgres: held -> touched -> offered -> on Prime's list -> answered (app/want_life.py).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
from __future__ import annotations

import asyncio
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import REPO_ROOT, pytestmark, with_db  # noqa: E402, F401

from app.event_wants_menu import read_menu  # noqa: E402
from app.want_life import WantLifeLoop, read_story  # noqa: E402
from orion.physiology.families import load_families  # noqa: E402

SQL_DB = REPO_ROOT / "services/orion-sql-db"
FAMS, _ = load_families(REPO_ROOT / "config/physiology/families.yaml")
T = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
M, H = timedelta(minutes=1), timedelta(hours=1)
POND, WALL = "want_aaaaaaaaaaaa", "want_bbbbbbbbbbbb"
NODE = "referent-000000000001"
TABLES = """
DROP TABLE IF EXISTS chat_history_log;
CREATE TABLE chat_history_log (id text, correlation_id text, source text, prompt text, created_at timestamp, reply_turn_id text, speaker text, client_meta jsonb);
DROP TABLE IF EXISTS episode_memory;
CREATE TABLE episode_memory (memory_id text PRIMARY KEY, episode_id text, channel text, statement text, occurred_at timestamptz,
  created_at timestamptz, invalid_at timestamptz);
CREATE TABLE episode_memory_referent (memory_id text, referent_key text, role text, node_id text);
CREATE TABLE episode_memory_evidence (memory_id text, source_kind text, source_id text, verified boolean);
CREATE TABLE orion_project (project_id text, title text, status text, opened_at timestamptz);
DROP TABLE IF EXISTS vision_office_session;
CREATE TABLE vision_office_session (session_id text PRIMARY KEY, stream_id text, status text, started_at timestamptz, ended_at timestamptz,
  who jsonb, unknown_people integer);
DROP TABLE IF EXISTS vision_scene_inventory;
CREATE TABLE vision_scene_inventory (window_id text PRIMARY KEY, stream_id text, observed_at timestamptz, counts jsonb);
ALTER TABLE grammar_acts ADD COLUMN IF NOT EXISTS goal_ref text, ADD COLUMN IF NOT EXISTS closed_at timestamptz,
  ADD COLUMN IF NOT EXISTS outcome_note text, ADD COLUMN IF NOT EXISTS outcome_value double precision;
"""


class Market:
    """Decides as told and stores the decision, as the real market's ledger does."""

    def __init__(self, sql):
        self.outcome, self.bids, self.released, self.sql, self.lose_next = "funded", [], [], sql, False

    async def bid(self, want, now):
        self.bids.append(want)
        if self.lose_next:  # the real one still answers "funded" when its publish failed: the ledger row is lost
            self.lose_next = False
            return SimpleNamespace(outcome=self.outcome, reason="r")
        await self.sql("INSERT INTO want_ledger (decision_id, want_id, family, producer, verb, tier, decided_at, outcome, reason, net, shadow,"
                       " decision) VALUES (%s, %s, %s, %s, 'infer', 2, %s, %s, 'r', 0.5, false, %s::jsonb)", f"d{len(self.bids)}", want.want_id,
                       want.family, want.producer, now, self.outcome, json.dumps({"want": want.model_dump(mode="json")}))
        return SimpleNamespace(outcome=self.outcome, reason="r")

    def release(self, want_id):
        self.released.append(want_id)


class World:
    def __init__(self, pool, **kw):
        self.pool, self.now, self.n = pool, T + H, 0
        self.market = Market(self.sql)
        self.loop = WantLifeLoop(pool, lambda: self.market, now=lambda: self.now, **kw)

    async def sql(self, sql, *params):
        async with self.pool.connection() as conn:
            cur = await conn.execute(sql, params or None)
            return await cur.fetchall() if cur.description else []

    async def files(self, *names):
        import temporal_self_fixture_db as fdb

        async with self.pool.connection() as conn:
            for name in names:
                for s in fdb.statements((SQL_DB / name).read_text()):
                    await conn.execute(s)

    async def setup(self, life=True):
        import temporal_self_fixture_db as fdb

        async with self.pool.connection() as conn:
            for s in fdb.statements(TABLES):
                await conn.execute(s)
        await self.files("manual_migration_orion_want_v1.sql", "manual_migration_want_ledger_v1.sql")
        if life:
            await self.files("manual_migration_orion_want_life_v1.sql", "manual_migration_orion_need_reach_v1.sql",
                             "manual_migration_orion_need_refusal_v1.sql")

    async def want(self, action, at, *, want_id=POND, words="a garden with a pond", about=(), wait_for=None, turn=""):
        self.n += 1
        eid = f"wantev_{self.n:012x}"
        status = {"dropped": "dropped", "met": "met"}.get(action, "active")
        prev = await self.sql("SELECT event_id FROM orion_want_event WHERE want_id = %s ORDER BY at DESC LIMIT 1", want_id)
        await self.sql("INSERT INTO orion_want_event (event_id, want_id, action, words, because, status, at, turn_corr, supersedes_event_id,"
                       " stored_at, about, wait_for) VALUES (%s, %s, %s, %s, 'why', %s, %s, %s, %s, %s, %s, %s)", eid, want_id, action, words,
                       status, at, turn, prev[0]["event_id"] if prev else None, at, list(about), wait_for)
        return eid

    async def held(self, want_id=POND, about=("place:garden",), at=T, **kw):
        first = await self.want("spoke", at - H, want_id=want_id, turn="corr-said", **kw)
        await self.want("held", at, want_id=want_id, about=about, turn="corr-held", **kw)
        return first

    async def talk(self, episode, at, *, stored=None, ref="place:garden", node=NODE, text="the pond froze", corr=None, channel="chat", retry=None):
        self.n += 1
        m = f"m{self.n}"
        await self.sql("INSERT INTO episode_memory VALUES (%s, %s, %s, %s, %s, %s, NULL)", m, episode, channel, text, at, stored or at + 9 * H)
        if ref:
            await self.sql("INSERT INTO episode_memory_referent VALUES (%s, %s, 'about', %s)", m, ref, node)
        await self.chat(f"c-{m}", at, corr or f"corr-{m}", retry=retry)
        await self.sql("INSERT INTO episode_memory_evidence VALUES (%s, 'chat_prompt', %s, true)", m, f"c-{m}")
        return m

    async def chat(self, cid, at, corr, prompt="hello", retry=None):
        """retry: the id a retried turn ran under. The row keeps the message's own id."""
        await self.sql("INSERT INTO chat_history_log VALUES (%s, %s, 'hub_orion', %s, %s::timestamptz AT TIME ZONE 'UTC', %s)", cid, corr, prompt, at,
                       retry)

    async def diary(self, eid, at, *, subject=None, label="x", **payload):
        kind, ref = eid.split(":", 1)
        await self.sql("INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, source_table, source_ref, related_refs,"
                       " subject_ref, label, payload_json, ingested_at) VALUES (%s, 'd', %s, %s, 't', %s, '{}', %s, %s, %s::jsonb, %s)",
                       eid, at, kind, ref, subject, label, json.dumps(payload), at)

    async def visit(self, name, minutes, heads, *, unknown=1, peak=2, step=10):
        """A closed camera visit. heads: how many people each window saw, one window each ``step`` seconds."""
        at = T + minutes * M
        await self.diary(f"office_session:{name}", at, subject="cam0", label="someone in the office", unknown_people=unknown)
        await self.sql("INSERT INTO vision_office_session VALUES (%s, 'cam0', 'closed', %s, %s, %s::jsonb, %s)", name, at, at + 15 * M,
                       json.dumps({"peak_people": peak}), unknown)
        for i, n in enumerate(heads):
            await self.sql("INSERT INTO vision_scene_inventory VALUES (%s, 'cam0', %s, %s::jsonb)", f"{name}-{i}", at + i * timedelta(seconds=step),
                           json.dumps({"person": n}))

    async def mark(self, ref, at, *, want_id=POND, about=True, link=False, touch_id=None):
        from orion.wants.offers import touch_id_for

        self.n += 1
        await self.sql("INSERT INTO orion_want_touch_mark (mark_id, touch_id, about_this, want_id, record_ref, at, turn_corr, stored_at)"
                       " VALUES (%s, %s, %s, %s, %s, %s, 'c', %s)", f"wantmark_{self.n}", touch_id or touch_id_for(want_id, ref), about,
                       want_id if link else None, ref if link else None, at, at)

    async def tick(self, at=None):
        self.now = at or self.now
        await self.loop.tick()
        assert self.loop.errors == {}

    async def touches(self, want_id=POND):
        rows = await self.sql("SELECT * FROM orion_want_touch WHERE want_id = %s ORDER BY touched_at", want_id)
        return {r["record_ref"]: r for r in rows}

    async def menu(self, at=None):
        return (await read_menu(self.pool, FAMS, now=at or self.now, hours=24, limit=8)).wants


def run(fn, *, life=True, **kw):
    async def go(pool):
        w = World(pool, **kw)
        await w.setup(life)
        await fn(w)
    with_db(go)


def test_without_the_migration_the_loop_says_so_once_and_waits(caplog):
    async def go(w):
        for _ in range(3):
            await w.tick()
        assert w.loop.health()["state"] == "waiting_for_tables" and w.market.bids == []
        await w.files("manual_migration_orion_want_life_v1.sql")
        await w.tick()
        assert w.loop.health()["state"] == "running" and w.loop.health()["last"]["held"] == 0
    run(go, life=False)
    assert caplog.text.count("want_life_waiting") == 1


def test_a_day_has_room_for_six_offers_over_all_wants_and_a_plan_goes_first():
    async def go(w):
        ids = [f"want_{i:012x}" for i in range(1, 9)]
        for i in ids:
            await w.held(want_id=i)
        await w.want("waiting", T + M, want_id=ids[-1], wait_for="juniper_chat", turn="corr-plan")
        await w.chat("later", T + 30 * M, "corr-later")
        await w.talk("new", T + 40 * M)
        await w.tick(T + 2 * H)
        got = await w.sql("SELECT want_id, reason FROM orion_want_offer")
        assert len(got) == 6 and {"want_id": ids[-1], "reason": "plan"} in got and w.loop.totals["held_by_day_cap"] == 2
        await w.tick(T + 27 * H)  # the two that waited come the next day
        assert {r["want_id"] for r in await w.sql("SELECT want_id FROM orion_want_offer")} == set(ids)
    run(go)


def test_a_conversation_touches_a_held_want_once_and_only_when_it_began_after_the_hold():
    async def go(w):
        await w.held()
        await w.talk("before", T - 2 * H, stored=T + 2 * H)                       # lived before, written down after
        await w.talk("straddles", T - 5 * M, ref=None)                            # began before the hold; only a later part names it
        await w.talk("straddles", T + 5 * M)
        await w.talk("said-in", T + 10 * M, corr="corr-said")
        await w.talk("held-in-a-retried-turn", T + 10 * M, corr="corr-message", retry="corr-held")
        await w.talk("other-thing", T + H, ref="place:kitchen", node="referent-2")
        await w.talk("new", T + H, text="the pond froze")
        await w.talk("new", T + 2 * H, text="we could cover it")
        await w.talk("dream_day:2026-12-20", T + 3 * H, channel="dream", text="a pond of glass")
        await w.tick(T + 20 * H)
        got = await w.touches()
        assert set(got) == {"episode:new", "episode:dream_day:2026-12-20"}
        new = got["episode:new"]
        assert new["touched_at"] == T + H and new["anchor_ref"] == "place:garden" and new["kind"] == "conversation"
        assert new["label"] == "a conversation: the pond froze" and got["episode:dream_day:2026-12-20"]["kind"] == "dream"
        await w.tick()
        assert len(await w.touches()) == 2 and w.loop.totals["touches"] == 2
    run(go)


def test_an_anchor_can_be_the_things_node_and_a_want_with_no_anchor_is_touched_by_nothing():
    async def go(w):
        await w.held(about=(f"referent:{NODE}",))
        await w.held(WALL, about=())
        await w.talk("new", T + H)
        await w.tick(T + 20 * H)
        assert (await w.touches())["episode:new"]["anchor_ref"] == f"referent:{NODE}" and await w.touches(WALL) == {}
        assert w.loop.health()["last"]["held"] == 2 and w.loop.health()["last"]["nothing_can_touch"] == 1
    run(go)


def test_diary_rows_touch_by_subject_and_a_repeated_status_is_one():
    async def go(w):
        await w.held(about=("faculty:pump", "orion:feeling"))
        await w.diary("faculty_status_changed:pump:1:broken", T - 9 * 24 * H, subject="faculty:pump", label="broken")
        await w.diary("faculty_status_changed:pump:1:broken:at:9", T + H, subject="faculty:pump", label="broken")
        await w.diary("faculty_status_changed:pump:2:fine", T + 2 * H, subject="faculty:pump", label="fine")
        await w.diary("faculty_status_changed:pump:2:fine:at:3", T + 14 * H, subject="faculty:pump", label="fine")
        await w.diary("faculty_status_changed:fan:2:fine", T + 2 * H, subject="faculty:fan", label="fine")
        await w.diary("feeling_transition:1", T + 2 * H, subject="orion:feeling")  # Patch 2: Prime is shown this kind
        await w.tick(T + 20 * H)
        got = await w.touches()
        assert set(got) == {"faculty_status_changed:pump:2:fine", "feeling_transition:1"}
        assert got["faculty_status_changed:pump:2:fine"]["touched_at"] == T + 2 * H
    run(go)


async def forecast(w, n, at, verdict="crossed", nats=0.1, series="athena.cabinet_temp_c"):
    eid = f"prediction_surprise:{n}"
    await w.diary(eid, at, label=f"{series} shed > 34.0: {verdict}", series_id=series, surprise_nats=nats)
    await w.sql("UPDATE temporal_self_event SET verdict = %s, surprise_nats = %s WHERE event_id = %s", verdict, nats, eid)


def test_a_forecast_that_was_wrong_touches_once_a_spell_and_a_right_one_never():
    async def go(w):
        await w.held(about=("faculty:forecast.athena.cabinet_temp_c", "concept:forecast-error"))
        await forecast(w, 1, T - H)                                              # a spell that began before the hold is not news
        for n in range(2, 7):
            await forecast(w, n, T + n * H)
        for n in range(10, 40):
            await forecast(w, n, T + 40 * H + n * 5 * M, "not_crossed", 0.01)
        await forecast(w, 50, T + 45 * H, series="office.temp_c")
        await w.tick(T + 48 * H)
        assert await w.touches() == {} and w.market.bids == []
        for n in range(60, 80):                                                  # two rows in one minute, then on and on
            await forecast(w, n, T + 50 * H + (n // 2) * 5 * M)
        await w.tick(T + 60 * H)
        got = await w.touches()
        assert set(got) == {"prediction_surprise:60"} and len(w.market.bids) == 1        # and it starts an offer
        assert got["prediction_surprise:60"]["anchor_ref"] == "faculty:forecast.athena.cabinet_temp_c"
        await forecast(w, 59, T + 49 * H)                                        # the true first row, stored late, is no second touch
        await w.tick(T + 60 * H + 5 * M)
        assert set(await w.touches()) == {"prediction_surprise:60"}
        # Five more days of heat stay the same spell, also when its first row is older than the lookback.
        for n in range(100, 112):
            await forecast(w, n, T + 60 * H + (n - 99) * 10 * H)
        await w.tick(T + 185 * H)
        assert set(await w.touches()) == {"prediction_surprise:60"}
        await forecast(w, 200, T + 230 * H, "not_crossed", 2.0)                  # very wrong without a crossing, a day and more after the last
        await w.tick(T + 231 * H)
        assert set(await w.touches()) == {"prediction_surprise:60", "prediction_surprise:200"}
    run(go)


def test_a_visit_where_somebody_unknown_stayed_touches_a_want_about_them():
    async def go(w):
        await w.held(about=("person:unknown",))
        await w.visit("before", -20, [2, 2, 2])
        await w.visit("goes-on", 20, [2, 2, 2])                          # the same visit, an hour not yet gone by
        await w.visit("known", 300, [1, 1, 1], unknown=0, peak=1)
        await w.visit("a", 400, [1, 2, 2, 2, 1])
        await w.visit("b", 450, [2, 2, 2])
        await w.tick(T + 20 * H)
        got = await w.touches()
        assert set(got) == {"office_session:a"}
        assert got["office_session:a"]["anchor_ref"] == "person:unknown" and got["office_session:a"]["kind"] == "camera"
        assert len(w.market.bids) == 1 and w.loop.health()["camera_visits"] == {"stayed": 4, "too_brief": 0}
    run(go)


def test_a_flicker_of_one_more_head_is_no_visit():
    async def go(w):
        await w.held(about=("person:unknown",))
        await w.visit("apart", 100, [2, 1, 2, 1, 2, 2])                  # the row's own count needs two windows, anywhere
        await w.visit("gaps", 300, [2, 2, 2], step=90)                   # each seen, but nothing between them
        await w.visit("unread", 500, [])
        await w.tick(T + 20 * H)
        assert await w.touches() == {} and w.market.bids == []
        await w.visit("three-then-two", 700, [3, 2, 2], unknown=2, peak=3)  # with one person known, two heads are enough for a stranger
        await w.visit("alone", 900, [1, 1, 1], peak=1)
        await w.tick(T + 21 * H)
        assert set(await w.touches()) == {"office_session:three-then-two", "office_session:alone"}
    run(go)


@pytest.mark.parametrize("peak", [None, "two"])
def test_a_visit_with_no_readable_peak_is_never_a_touch(peak):
    async def go(w):
        await w.held(about=("person:unknown",))
        await w.visit("no-peak", 100, [1, 1, 1, 2, 2, 2], peak=peak)
        await w.tick(T + 20 * H)
        assert await w.touches() == {} and w.market.bids == []
    run(go)


def test_a_link_orion_drew_becomes_a_touch_and_a_new_touch_never_undoes_a_mark():
    async def go(w):
        await w.held()
        await w.held(WALL, about=("place:wall",))
        await w.want("rested", T + M, want_id=WALL)
        await w.talk("old-talk", T - 50 * H, text="glass can hold water")
        await w.diary("finding_bet:1", T + H, label="ponds freeze from the top")
        await w.mark("episode:old-talk", T + H, link=True)
        await w.mark("finding_bet:1", T + H, want_id=WALL, link=True)       # not held, and still a touch
        await w.mark("episode:x", T + H, link=True, touch_id="wanttouch_000000000000")
        assert [x["what"] for x in (await read_story(w.pool, POND))["lines"]].count("linked") == 2  # before the loop made its touches
        await w.tick(T + 2 * H)
        got = await w.touches()
        assert set(got) == {"episode:old-talk"} and got["episode:old-talk"]["kind"] == "link"
        assert got["episode:old-talk"]["touched_at"] == T - 50 * H and got["episode:old-talk"]["label"] == "glass can hold water"
        assert (await w.touches(WALL))["finding_bet:1"]["label"].endswith("ponds freeze from the top")
        assert w.market.bids == [] and w.loop.health()["links_refused"] == 1
        # Orion says a touch is not about the want before the next passes see it again: it stays so.
        await w.mark("episode:new-talk", T + 2 * H, about=False)
        await w.talk("new-talk", T + 3 * H)
        for h in (13, 14):
            await w.tick(T + h * H)
        assert "episode:new-talk" in await w.touches() and w.market.bids == []
        assert "NOT about this want" in (await read_story(w.pool, POND))["text"]
        assert w.loop.health()["marked_by_kind"] == {"conversation": {"marked": 1, "about": 0}}
    run(go)


def test_cites_and_closed_acts_touch_the_want_but_do_not_offer_it():
    async def go(w):
        first = await w.held()
        for ref in ("prime_thought:act_1", f"orion_want:{first}"):
            await w.sql("INSERT INTO experience_edge VALUES (%s, %s, 'cites', 1, %s, 'cites', 'earned', %s, now())", ref, f"orion_want:{first}", ref, T + H)
        for aid, closed in (("act_done", T + 2 * H), ("act_open", None), ("act_before", T - M)):
            await w.sql("INSERT INTO grammar_acts (act_id, trace_id, level, actor, verb, goal_ref, opened_at, closed_at, outcome_note)"
                        " VALUES (%s, 't', 'act', 'durable.intention', 'make', %s, %s, %s, 'completed')", aid, f"want:{POND}", T - H, closed)
        await w.tick(T + 3 * H)
        got = await w.touches()
        assert set(got) == {"prime_thought:act_1", "act:act_done"} and "completed" in got["act:act_done"]["label"]
        assert w.market.bids == []
        await w.diary("reading_turn:1", T + 3 * H, label="a page on ponds")       # any organ of Orion's: their own making too
        await w.sql("INSERT INTO experience_edge VALUES ('reading_turn:1', %s, 'cites', 1, 'e', 'cites', 'earned', %s, now())",
                    f"orion_want:{first}", T + 3 * H)
        await w.tick(T + 4 * H)
        assert w.market.bids == [] and (await w.touches())["reading_turn:1"]["label"] == "cited by reading turn: a page on ponds"
        await w.talk("pond-talk", T + 4 * H)                                      # something outside: now they are all read with it
        await w.tick(T + 15 * H)
        [offer] = await w.sql("SELECT * FROM orion_want_offer")
        assert len(offer["touch_ids"]) == 4 and "the pond froze" in offer["label"]
    run(go)


def test_the_whole_life_held_touched_offered_shown_answered():
    async def go(w):
        await w.held()
        await w.held(WALL, words="paint the wall", about=("place:wall",))
        await w.talk("pond-talk", T + H, stored=T + 3 * H)
        await w.tick(T + 4 * H)
        [offer] = await w.sql("SELECT * FROM orion_want_offer")
        [bid] = w.market.bids
        assert bid.event_ref == f"want:{POND}:{offer['offer_id']}" and bid.family == "want.touched" and bid.producer == "orion-durable-runs.want_touch"
        assert bid.window.latest == w.now + 24 * H and bid.cost.gpu_slot_s_by_lane == {} and w.market.released == [bid.want_id]
        [line] = await w.menu()
        assert line.event_ref == bid.event_ref and line.expires_at == w.now + 24 * H
        assert line.label == offer["label"] == "a garden with a pond | touched by a conversation: the pond froze"
        # A second want is touched while Prime ignores the first: both are on the list, and neither is offered twice.
        await w.talk("wall-talk", T + 5 * H, ref="place:wall", node="referent-3", text="blue would be good")
        await w.talk("pond-again", T + 5 * H)
        await w.tick(T + 15 * H)
        assert sorted(x.event_ref.split(":")[1] for x in await w.menu()) == [POND, WALL] and len(w.market.bids) == 2
        # New words are no answer. Putting it back is, and its line goes.
        await w.want("changed", T + 16 * H, words="a small pond")
        assert len(await w.menu(T + 16 * H)) == 2
        await w.want("rested", T + 17 * H)
        assert [x.event_ref.split(":")[1] for x in await w.menu(T + 17 * H)] == [WALL]
        await w.tick(T + 60 * H)
        assert len(w.market.bids) == 2  # not held: never offered, whatever touched it
        story = await read_story(w.pool, POND)
        assert [x["what"] for x in story["lines"]] == ["said", "held", "touched", "offered", "touched", "changed", "rested"] or \
            sorted(x["what"] for x in story["lines"]) == ["changed", "held", "offered", "rested", "said", "touched", "touched"]
        assert story["held"] is False and story["unread"] == [] and "the pond froze" in story["text"]
        assert await read_story(w.pool, "want_cccccccccccc") is None
    run(go)


def test_a_deferred_offer_is_not_stored_and_is_bid_again_as_the_same_want():
    async def go(w):
        await w.held()
        await w.talk("pond-talk", T + H)
        w.market.outcome = "deferred"
        await w.tick(T + 12 * H)
        assert await w.sql("SELECT * FROM orion_want_offer") == [] and await w.menu() == []
        w.market.outcome = "funded"
        await w.tick(T + 13 * H)
        assert len({b.want_id for b in w.market.bids}) == 1 and len(await w.menu()) == 1
        await w.tick(T + 14 * H)
        assert len(w.market.bids) == 2
        # Funded, but its row was never stored: Prime has nothing to read, so there is no line.
        await w.sql("DELETE FROM orion_want_offer")
        assert await w.menu() == []
    run(go)


def test_a_plan_for_her_next_chat_turn_is_not_met_by_the_turn_it_was_made_in():
    async def go(w):
        await w.held()
        await w.want("waiting", T + H, wait_for="juniper_chat", turn="corr-plan")
        await w.chat("c1", T + H + 2 * M, "corr-plan")            # the plan's own turn is stored after the plan
        await w.chat("c2", T + 2 * H, "corr-empty", prompt=" ")   # Orion's own message has no prompt
        await w.tick(T + 3 * H)
        assert w.market.bids == []
        await w.chat("c3", T + 4 * H, "corr-next")
        await w.tick(T + 5 * H)
        [offer] = await w.sql("SELECT * FROM orion_want_offer")
        assert offer["reason"] == "plan" and offer["touch_ids"] == [] and "Juniper's next chat turn" in offer["label"]
        # Prime takes it on and plans again: that answers the offer, so its line goes.
        await w.want("waiting", T + 6 * H, wait_for="at:2026-12-22T09:00:00+00:00", turn="corr-plan2")
        assert await w.menu(T + 7 * H) == []
        await w.tick(T + 31 * H)
        assert len(w.market.bids) == 1
        await w.tick(datetime(2026, 12, 22, 9, 1, tzinfo=timezone.utc))
        assert len(w.market.bids) == 2
    run(go)


def test_a_plan_made_in_a_retried_turn_is_not_met_by_that_turn():
    async def go(w):
        await w.held()
        await w.want("waiting", T + H, wait_for="juniper_chat", turn="corr-retry")
        await w.chat("c1", T + H + 2 * M, "corr-message", retry="corr-retry")
        await w.tick(T + 3 * H)
        assert w.market.bids == []
        await w.chat("c2", T + 4 * H, "corr-next")
        await w.tick(T + 5 * H)
        assert len(w.market.bids) == 1
    run(go)


def test_an_offer_whose_decision_was_lost_is_bid_again_until_prime_can_see_it():
    async def go(w):
        await w.held()
        await w.talk("pond-talk", T + H)
        w.market.lose_next = True
        await w.tick(T + 12 * H)
        [offer] = await w.sql("SELECT * FROM orion_want_offer")
        assert await w.menu() == []                                              # stored, and nobody can see it
        await w.tick(T + 13 * H)
        first, again = w.market.bids
        assert (again.want_id, again.event_ref, again.window.latest) == (first.want_id, first.event_ref, offer["offered_at"] + 24 * H)
        [line] = await w.menu()
        assert line.label == offer["label"] and line.expires_at == T + 36 * H    # its first window, not a new day
        await w.tick(T + 14 * H)
        assert len(w.market.bids) == 2 and w.loop.health()["since_boot"]["bid_again"] == 1
        assert len(await w.sql("SELECT * FROM orion_want_offer")) == 1
    run(go)


@pytest.mark.parametrize("after", ["waiting", "paused"])
def test_a_want_is_quiet_while_a_turn_holds_its_pursuit_and_speaks_again_after_that_turn(after):
    """One timer (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, Wants). What came meanwhile is kept, not lost. A pursuit that
    only waits starts no turn yet, so it must not silence the plan of its want."""
    async def go(w):
        await w.held()
        await w.held(WALL, at=T)
        await w.want("waiting", T + H, wait_for="at:2026-12-20T15:00:00+00:00")
        await w.files("manual_migration_orion_pursuit_v1.sql")
        await w.sql("INSERT INTO orion_pursuit (pursuit_id, words, about, why, opened_turn_id, want_id, opening_act_id, state, next_kind, opened_at,"
                    " state_at, active_turn_id) VALUES ('pursuit_aaaaaaaaaaaa', 'w', 'question', 'b', 't', %s, 'act_1', 'open', NULL, %s, %s, 't')", POND, T, T)
        await w.talk("pond-talk", T + 2 * H)
        for state, at in (("open", 4), ("waiting", 5)):
            await w.sql("UPDATE orion_pursuit SET state = %s, next_kind = 'now'", state)
            await w.tick(T + at * H)
            assert [r["want_id"] for r in await w.sql("SELECT want_id FROM orion_want_offer")] == [WALL]     # the other want is not held back
        assert "episode:pond-talk" in await w.touches() and w.loop.health()["since_boot"]["quiet_for_pursuit"] == 2
        await w.sql("UPDATE orion_pursuit SET state = %s, active_turn_id = NULL", after)
        await w.tick(T + 6 * H)
        [offer] = await w.sql("SELECT * FROM orion_want_offer WHERE want_id = %s", POND)
        assert offer["reason"] == "plan" and len(offer["touch_ids"]) == 1
    run(go)


def test_a_lost_offer_past_its_day_is_not_bid_again():
    async def go(w):
        await w.held()
        await w.talk("pond-talk", T + H)
        w.market.lose_next = True
        await w.tick(T + 12 * H)
        await w.tick(T + 36 * H)
        assert len(w.market.bids) == 1
    run(go)


def test_a_link_to_a_feeling_transition_keeps_the_words_prime_is_shown():
    async def go(w):
        await w.held()
        await w.diary("feeling_transition:1", T + H, label="feeling onset: valence=-0.40, activation=0.50")
        await w.mark("feeling_transition:1", T + H, link=True)
        await w.talk("pond-talk", T + 2 * H)
        await w.tick(T + 12 * H)
        assert (await w.touches())["feeling_transition:1"]["label"].startswith("feeling ")
        [offer] = await w.sql("SELECT * FROM orion_want_offer")
        assert len(offer["touch_ids"]) == 2
    run(go)


def test_switched_off_the_touches_are_kept_and_nothing_is_offered():
    async def go(w):
        await w.held()
        await w.talk("pond-talk", T + H)
        await w.tick(T + 12 * H)
        assert set(await w.touches()) == {"episode:pond-talk"} and w.market.bids == []
        assert w.loop.health()["offers_enabled"] is False
        # A plan that comes due while it is off is kept, and comes back when it is on again.
        await w.want("waiting", T + 13 * H, wait_for=f"at:{(T + 14 * H).isoformat()}")
        await w.tick(T + 15 * H)
        assert w.market.bids == []
        w.loop.offers_enabled = True
        await w.tick(T + 40 * H)
        assert [r["reason"] for r in await w.sql("SELECT reason FROM orion_want_offer")] == ["plan"]
    run(go, offers_enabled=False)


def test_one_broken_read_or_a_failed_bid_stops_nothing_and_logs_no_words(caplog):
    caplog.set_level(logging.DEBUG)

    async def go(w):
        await w.held()
        await w.talk("pond-talk", T + H)

        async def boom(want, now):
            raise RuntimeError("the pond froze")

        real, w.market.bid = w.market.bid, boom
        w.now = T + 12 * H
        await w.loop.tick()
        assert w.loop.errors == {"offer:RuntimeError": 1} and w.loop.state == "running" and len(w.market.released) == 1
        w.market.bid = real
        await w.sql("DROP TABLE grammar_acts")
        await w.loop.tick()                                       # its touches can not be read, but what is stored is still offered
        assert w.loop.errors["touch:UndefinedTable"] == 1 and len(await w.menu()) == 1
        assert (await read_story(w.pool, POND))["unread"] == ["acts"]
        said = "\n".join(r.getMessage() for r in caplog.records if "want_life" in r.name) + json.dumps(w.loop.health())
        assert "want_life_pass" in said and "pond" not in said
    run(go)


def test_the_story_route_reads_the_same_rows_and_refuses_what_is_no_want(monkeypatch):
    from fastapi import HTTPException

    async def go(w):
        import app.main as main

        await w.held(about=())
        monkeypatch.setattr(main, "_checkpointer_cm", w.pool)
        body = await main.want_story(POND)
        assert body["held"] and [x["what"] for x in body["lines"]] == ["said", "held"] and body["nothing_can_touch"]
        for bad, code in (("want_nope", 422), ("want_cccccccccccc", 404)):
            with pytest.raises(HTTPException) as exc:
                await main.want_story(bad)
            assert exc.value.status_code == code
    run(go)

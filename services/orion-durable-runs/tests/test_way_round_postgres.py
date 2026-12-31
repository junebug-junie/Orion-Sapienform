"""The way round, 6a and 6b, on real Postgres: GET /temporal-self/now with its real SQL, words in, linked seats, their clocks and holds.

Made-up rows only. Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import REPO_ROOT, pytestmark, with_db  # noqa: E402, F401

from orion.way_round.seats import pair_touch_id  # noqa: E402

SQL_DB = REPO_ROOT / "services/orion-sql-db"
MIGRATIONS = ["orion_want_v1", "orion_want_life_v1", "orion_need_reach_v1",
              "orion_pursuit_v1", "understanding_v1", "understanding_v2_expecting", "curiosity_finding_bet_v1", "curiosity_finding_bet_v2_prior_links",
              "way_round_seats_v1", "mind_answer_v1"]
TABLES = """
CREATE TABLE orion_project (project_id text);
CREATE TABLE IF NOT EXISTS substrate_durable_run_state (run_id text, workflow text, node text, detail jsonb);
ALTER TABLE episode_memory ADD COLUMN IF NOT EXISTS voice text, ADD COLUMN IF NOT EXISTS said_by text, ADD COLUMN IF NOT EXISTS status text,
  ADD COLUMN IF NOT EXISTS confirmation_state text, ADD COLUMN IF NOT EXISTS invalid_at timestamptz, ADD COLUMN IF NOT EXISTS statement text;
"""
RUN, BLANK, UNKNOWN = "aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"
MINE, HERS = "11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222"
RAIN, WANT, PURSUIT = "prior:self:rain:helps", "want_aaaaaaaaaaaa", "pursuit_aaaaaaaaaaaa"
H = timedelta(hours=1)


class World:
    def __init__(self, pool, main, monkeypatch):
        self.pool, self.main, self.set = pool, main, monkeypatch.setattr
        self.t = datetime.now(timezone.utc) - timedelta(minutes=10)
        self.set(main, "_checkpointer_cm", pool)
        self.set(main, "_way_round_graph", self)
        self.asked, self.nodes, self.graph_up = [], [], True

    def query(self, cypher):  # the graph
        self.asked.append(cypher)
        if not self.graph_up:
            raise RuntimeError("away")
        return [n for n in self.nodes if ("Finding" in cypher) == ("text" in n)]

    async def sql(self, sql, *params):
        async with self.pool.connection() as conn:
            cur = await conn.execute(sql, params or None)
            return await cur.fetchall() if cur.description else []

    async def event(self, kind, ref, *, ago=H, refs=(), label="", **payload):
        at = self.t - ago
        await self.sql("INSERT INTO temporal_self_event (event_id, source_kind, source_table, source_ref, occurred_at, day_id, ingested_at,"
                       " label, related_refs, payload_json) VALUES (%s, %s, 't', %s, %s, '2026-12-31', %s, %s, %s, %s::jsonb)",
                       f"{kind}:{ref}", kind, ref, at, at, label, list(refs), json.dumps(payload))

    def switches(self, *, words=False, seats=False):
        self.set(self.main._settings, "way_round_words_enabled", words)
        self.set(self.main._settings, "way_round_seats_enabled", seats)

    async def now(self, organ="prime", about=None, **kw):
        body = await self.main.temporal_self_now(organ=organ, about=about, since=kw.pop("since", (self.t - 24 * H).isoformat()), **kw)
        return body

    async def close(self, body):
        await self.sql("UPDATE experience_shown SET closed_at = now() WHERE shown_id = %s", body["shown_id"])

    async def stored(self, body):
        return (await self.sql("SELECT about_seats, event_ids FROM experience_shown WHERE shown_id = %s", body["shown_id"]))[0]


def scene(monkeypatch, fn):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    from app import main
    from temporal_self_fixture_db import statements

    async def scenario(pool):
        w = World(pool, main, monkeypatch)
        async with pool.connection() as conn:
            for stmt in statements(TABLES):
                await conn.execute(stmt, prepare=False)
            for name in MIGRATIONS:
                await conn.execute((SQL_DB / f"manual_migration_{name}.sql").read_text(), prepare=False)
        await fn(w)
    with_db(scenario)


def items(body):
    return {i["event_id"]: i for i in body["items"]}


def same(body):
    """All of a body but its own id and clock."""
    return json.dumps({k: v for k, v in body.items() if k not in ("shown_id", "as_of")})


async def runs_and_memories(w):
    for run, text in ((RUN, "x"), (BLANK, "")):
        await w.event("curiosity_run", run, refs=["prior-offered"], n_tested=1, n_moved=0, n_formed=0, arm="treatment")
        await w.sql("INSERT INTO substrate_durable_run_state (run_id, workflow, node, detail) VALUES (%s, 'curiosity.investigate', 'finish', %s::jsonb)", run, json.dumps({"finding_text": text}))
    w.nodes = [{"run_id": r, "text": f"The pump hums in {r[:3]}.", "evidence": "log", "written_at": 5} for r in (RUN, BLANK, UNKNOWN)]
    for memory, voice in ((MINE, "orion_thought"), (HERS, "juniper_said")):
        await w.event("memory_episode", memory, purpose="chat")
        await w.sql("INSERT INTO episode_memory (memory_id, statement, voice, status) VALUES (%s, 'The plant needs water.', %s, 'active')", memory, voice)


def test_words_in_the_now_and_none_where_they_are_held(monkeypatch):
    async def go(w):
        await runs_and_memories(w)
        w.switches()
        old = await w.now()
        assert w.asked == [], "off: the graph is not read"
        w.switches(words=True)
        got = items(await w.now())
        assert got[f"curiosity_run:{RUN}"]["label"] == items(old)[f"curiosity_run:{RUN}"]["label"] + ". it reported (evidence stored): The pump hums in aaa."
        assert got[f"curiosity_run:{BLANK}"] == items(old)[f"curiosity_run:{BLANK}"], "blanked on purpose: today's line"
        assert "my own thought: The plant" in got[f"memory_episode:{MINE}"]["label"]
        assert "what Juniper said: The plant" in got[f"memory_episode:{HERS}"]["label"]
        assert all(BLANK not in q and "arm" not in q for q in w.asked) and "treatment" not in json.dumps(got)
        w.asked.clear()
        for organ in ("play", "curiosity"):
            held = await w.now(organ=organ)
            assert "pump" not in json.dumps(held) and "plant" not in json.dumps(held) and w.asked == []
        w.graph_up = False
        away = items(await w.now())
        assert away[f"curiosity_run:{RUN}"] == items(old)[f"curiosity_run:{RUN}"] and "The plant" in away[f"memory_episode:{MINE}"]["label"]
        assert not await w.sql("SELECT 1 FROM temporal_self_event WHERE label LIKE '%%pump%%' OR label LIKE '%%plant%%'")
    scene(monkeypatch, go)


async def linked_world(w):
    """One tested belief, one held want with a touch, one live pursuit; and rows nothing links."""
    await w.event("curiosity_run", RUN, ago=30 * H, refs=["x"], n_tested=1)
    await w.event("curiosity_run", BLANK, ago=30 * H, refs=["self:rain:helps", RAIN], n_tested=1)
    await w.sql("INSERT INTO curiosity_run_outcomes (run_id, completed_at, per_prior) VALUES (%s, %s, %s)", RUN, w.t - 30 * H,
                json.dumps([{"kind": "tested", "prior_id": "self:rain:helps"}]))
    for n, action in enumerate(("spoke", "held")):
        await w.sql("INSERT INTO orion_want_event (event_id, want_id, action, words, because, status, at, turn_corr, supersedes_event_id) VALUES (%s, %s, %s, 'to hear rain', 'b', 'active', %s, 't', %s)",
                    f"wantev_00000000000{n}", WANT, action, w.t - (60 - n) * H, "wantev_000000000000" if n else None)
    await w.event("office_session", "o1", ago=40 * H)
    await w.sql("INSERT INTO orion_want_touch (touch_id, want_id, record_ref, anchor_ref, kind, touched_at) VALUES (%s, %s, 'office_session:o1', 'a:b', 'camera', now())",
                pair_touch_id(f"want:{WANT}", "office_session:o1"), WANT)
    await w.sql("INSERT INTO orion_pursuit (pursuit_id, words, about, about_ref, why, opened_turn_id, opening_act_id, state, opened_at, state_at) "
                "VALUES (%s, 'w', 'thing', 'thing:1', 'y', 't', 'act_1', 'open', %s, %s)", PURSUIT, w.t - 25 * 24 * H, w.t - 25 * 24 * H)
    await w.event("project_step", "p1", ago=20 * 24 * H, refs=[f"pursuit:{PURSUIT}"])
    for i in range(3):
        await w.event("reading_turn", f"r{i}", ago=(i + 1) * H)


def test_seats_come_from_stored_links_and_only_when_asked(monkeypatch):
    async def go(w):
        await linked_world(w)
        w.switches()
        off = await w.now(about=[RAIN])
        assert same(off) == same(await w.now()) and "about_refs" not in json.dumps(off)
        w.switches(seats=True)
        silent = await w.now()
        assert same(silent) == same(off), "a caller that did not ask gets the old body"
        assert (await w.sql("SELECT count(*) AS n FROM experience_shown WHERE about_seats IS NOT NULL"))[0]["n"] == 0
        got = await w.now(about=[RAIN])
        by = items(got)
        assert by[f"curiosity_run:{RUN}"]["about_refs"] == [RAIN]
        assert by["office_session:o1"]["about_refs"] == [f"want:{WANT}"], "the server adds the held wants"
        assert by["project_step:p1"]["about_refs"] == [f"pursuit:{PURSUIT}"], "and the live pursuits, whose clock stands still"
        assert f"curiosity_run:{BLANK}" not in by, "offered is not about"
        assert {i["event_id"] for i in got["items"][:3]} == {e for e, i in by.items() if i.get("about_refs")}
        assert (await w.stored(got))["about_seats"] == {e: i["about_refs"] for e, i in by.items() if i.get("about_refs")}
        assert set(items(await w.now(about=[""]))) >= {"office_session:o1", "project_step:p1"}, "an empty about= asks for those"
        for organ in ("curiosity", "play"):
            assert "about_refs" not in json.dumps(await w.now(organ=organ, about=[RAIN]))
    scene(monkeypatch, go)


def test_a_seat_ends_after_two_closed_showings_and_a_mark_ends_the_pair(monkeypatch):
    async def go(w):
        await linked_world(w)
        w.switches(seats=True)
        run = f"curiosity_run:{RUN}"
        first = await w.now(about=[RAIN])
        assert run in items(await w.now(about=[RAIN])), "a showing nobody closed does not count"
        await w.close(first)
        second = await w.now(about=[RAIN])
        assert run in items(second)
        await w.close(second)
        third = items(await w.now(about=[RAIN]))
        assert run not in third and "office_session:o1" not in third and "project_step:p1" in third, "the live pursuit's stays"
        assert run in items(await w.now(organ="dream", about=[RAIN])), "the count is each reader's own"
        await w.event("finding_bet", "curiosity.finding:" + RUN, ago=timedelta(0))
        await w.sql("INSERT INTO curiosity_finding_bet (run_id, line, placed_at, status, prior_ids, observable, expected_op, expected_a, deadline, stated_p)"
                    " VALUES (%s, 'l', %s, 'placed', %s, 'o', '>', 1, now(), 0.6)", RUN, w.t - 30 * H, ["self:rain:helps"])
        await w.sql("UPDATE experience_shown SET shown_at = shown_at - interval '1 hour' WHERE closed_at IS NOT NULL")  # so the bet came after them
        again = items(await w.now(about=[RAIN]))
        assert again["finding_bet:curiosity.finding:" + RUN]["about_refs"] == [RAIN], "a result starts it again"
        await w.sql("INSERT INTO orion_want_touch_mark (mark_id, touch_id, about_this, record_ref, about_ref, at, turn_corr) VALUES ('m1', %s, false, %s, %s, now(), 't')",
                    pair_touch_id(RAIN, run), run, RAIN)
        assert run not in items(await w.now(organ="dream", about=[RAIN]))
        await w.sql("INSERT INTO orion_want_touch_mark (mark_id, touch_id, about_this, record_ref, about_ref, at, turn_corr, stored_at) VALUES ('m2', %s, true, %s, %s, now(), 't', now() + interval '1 s')",
                    pair_touch_id(RAIN, run), run, RAIN)
        assert run in items(await w.now(organ="dream", about=[RAIN])), "the newest mark counts"
    scene(monkeypatch, go)


def test_an_answer_ends_a_seat_and_silence_does_not(monkeypatch):
    async def go(w):
        await linked_world(w)
        w.switches(seats=True)
        run, said = f"curiosity_run:{RUN}", ("INSERT INTO mind_answer (answer_id, source_ref, about_ref, run_id, shown_count, answer, answered_at)"
                                             " VALUES (%s, 'curiosity_finding_bet:x', %s, %s, 1, %s, now())")
        assert run in items(await w.now(organ="dream", about=[RAIN]))
        await w.sql(said, "ma_1", RAIN, "r1", "not_answered")
        assert run in items(await w.now(organ="dream", about=[RAIN])), "silence is no answer"
        await w.sql(said, "ma_2", RAIN, "r2", "not_sure")
        assert run not in items(await w.now(organ="dream", about=[RAIN])), "not_sure is a full answer"
    scene(monkeypatch, go)


def test_without_the_answers_table_the_seats_go_on(monkeypatch, caplog):
    async def go(w):
        await linked_world(w)
        w.switches(seats=True)
        await w.sql("DROP TABLE mind_answer")
        assert {f"curiosity_run:{RUN}", "office_session:o1", "project_step:p1"} <= set(items(await w.now(organ="dream", about=[RAIN])))
        assert "way_round_answers_unread" in caplog.text
    scene(monkeypatch, go)


def test_a_claim_is_found_by_its_words_family_and_never_for_prime(monkeypatch):
    async def go(w):
        await w.sql("ALTER TABLE understanding_claim DROP CONSTRAINT IF EXISTS understanding_claim_version_id_fkey")
        for claim, ago in (("uc_root", 60), ("uc_kept", 50)):
            await w.sql("INSERT INTO understanding_claim (claim_id, version_id, claim_text, citations_json, created_at) VALUES (%s, 'v', 'It will rain.', '[]', %s)", claim, w.t - ago * H)
        await w.event("expectation_result", "exp_1", ago=30 * H, refs=["understanding_claim:uc_kept"])
        w.switches(seats=True)
        got = items(await w.now(organ="dream", about=["understanding_claim:uc_kept"]))
        assert got["expectation_result:exp_1"]["about_refs"] == ["understanding_claim:uc_root"]
        prime = await w.now(about=["understanding_claim:uc_root"])
        assert "expectation_result:exp_1" not in items(prime) and "understanding_claim" not in json.dumps([i.get("about_refs") for i in prime["items"]])
    scene(monkeypatch, go)


def test_a_read_that_fails_leaves_the_old_now(monkeypatch):
    async def go(w):
        await linked_world(w)
        w.switches()
        off = await w.now()
        w.switches(seats=True, words=True)
        await w.sql("DROP TABLE orion_want_touch")
        assert same(await w.now(about=[RAIN])) == same(off)
    scene(monkeypatch, go)

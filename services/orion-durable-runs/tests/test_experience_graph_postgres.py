"""Link writers, the working context, the shuffle mark and its view, on real Postgres (issue #5155, A4 to A8).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import REPO_ROOT, pytestmark, with_db  # noqa: E402, F401

from app import experience_graph as G  # noqa: E402

NOW = datetime.now(timezone.utc)
M = ["00000000-0000-0000-0000-00000000000%d" % i for i in range(1, 5)]
OVEN = "referent-999dff74-15fd-5bf5-8866-080a62db7f57"
ACT = "act_" + "a" * 24
EXTRA = """
ALTER TABLE world_pulse_read_seed ADD COLUMN request_json jsonb, ADD COLUMN handoff_json jsonb, ADD COLUMN handoff_at timestamptz;
ALTER TABLE reverie_question ADD COLUMN IF NOT EXISTS outcome_at timestamptz;
CREATE TABLE episode_memory_referent (memory_id uuid, referent_key text, role text, node_id text);
CREATE TABLE episode_memory_evidence (memory_id uuid, source_kind text, source_id text, quote text, verified boolean);
CREATE TABLE curiosity_focus_request (focus_id uuid, refs jsonb, offered_run_id text);
CREATE TABLE dream_day (day date, memory_ids text[], created_at timestamptz);
"""
SQL_DB = REPO_ROOT / "services/orion-sql-db"
WANT_COLS = "(event_id, want_id, action, words, because, status, at, turn_corr)"


async def run_sql(pool, *stmts):
    async with pool.connection() as conn:
        for s in stmts:
            await conn.execute(*(s if isinstance(s, tuple) else (s,)))


async def event(pool, eid, at, *, related=(), **payload):
    kind, ref = eid.split(":", 1)
    await run_sql(pool, (
        "INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, source_table, source_ref, related_refs,"
        " label, payload_json, ingested_at) VALUES (%s, 'd', %s, %s, 't', %s, %s, 'x', %s::jsonb, %s)",
        (eid, at, kind, ref, list(related), json.dumps(payload), at)))


async def seed(pool):
    """A talk about the oven, the memory kept from it, an older memory of the same thing, a reading a curiosity run asked
    for, the run's belief, a reverie question that sent the run, a want, a dream and Prime's cite."""
    import temporal_self_fixture_db as fdb

    ago = lambda **k: NOW - timedelta(**k)  # noqa: E731
    async with pool.connection() as conn:
        for s in fdb.statements(EXTRA + (SQL_DB / "manual_migration_orion_want_v1.sql").read_text()):
            await conn.execute(s)
    # The turn itself is in the chat log at once; the diary row comes minutes later.
    await run_sql(pool, ("INSERT INTO chat_history_log (id, source, prompt, created_at) VALUES"
                         " ('c-now', 'hub_orion', 'hi', %s::timestamptz AT TIME ZONE 'UTC')", (ago(minutes=5),)))
    await event(pool, f"prime_thought:{ACT}", ago(minutes=50), related=[f"act:{ACT}", "prime_thought:t1"])
    for i, (m, at) in enumerate(((M[0], ago(minutes=4)), (M[1], ago(days=20)))):
        await run_sql(pool, ("INSERT INTO episode_memory (memory_id, occurred_at, created_at) VALUES (%s, %s, %s)", (m, at, at)),
                      ("INSERT INTO episode_memory_referent VALUES (%s, 'service:oven', 'about', %s)", (m, OVEN)),
                      ("INSERT INTO episode_memory_referent VALUES (%s, 'concept:unresolved', 'about', NULL)", (m,)),
                      ("INSERT INTO episode_memory_evidence VALUES (%s, 'chat_prompt', %s, 'q', true)", (m, ("c-now", "c-old")[i])),
                      ("INSERT INTO episode_memory_evidence VALUES (%s, 'chat_response', 'never-checked', 'q', false)", (m,)))
    await run_sql(
        pool,
        ("INSERT INTO grammar_acts (act_id, actor, verb, correlation_id, opened_at, closed_at) VALUES"
         " ('act_read', 'hub.world_pulse_read', 'look', '00000000-0000-0000-0000-0000000000aa', %s, %s)", (ago(hours=3), ago(hours=2))),
        ("INSERT INTO world_pulse_read_seed (seed_id, request_json, handoff_json, handoff_at) VALUES"
         " ('reading:00000000-0000-0000-0000-0000000000aa', %s::jsonb, %s::jsonb, %s)",
         (json.dumps({"parent_run_id": "run1"}),
          json.dumps({"concept_candidates": [{"label": " Heat  Pumps! "}, {"label": "--"}]}), ago(hours=2))),
        ("INSERT INTO curiosity_run_outcomes (run_id, completed_at, per_prior) VALUES ('run1', %s, %s::jsonb)",
         (ago(hours=4), json.dumps([{"prior_id": "self:ovens_cool_slowly"}, {"prior_id": ""}]))),
        ("INSERT INTO curiosity_focus_request VALUES (%s, %s::jsonb, 'run1')", (M[2], json.dumps([{"kind": "arc", "id": "ab" * 8}]))),
        ("INSERT INTO reverie_question (question_id, thread_id, thread_key, seed_kind, seed_refs, question, created_at, outcome,"
         " outcome_at) VALUES ('q1', 't', 't', 's', %s, 'why?', %s, %s::jsonb, %s)",
         ([f"episode_memory:{M[1]}"], ago(hours=6), json.dumps({"run_id": "run1"}), ago(hours=4))),
        (f"INSERT INTO orion_want_event {WANT_COLS} VALUES ('w1', 'want', 'spoke', 'a warm kitchen', 'b', 'active', %s, 'c-now')",
         (ago(minutes=3),)),
        ("INSERT INTO dream_day VALUES ('2026-12-14', %s, %s)", ([M[1]], ago(hours=9))),
        "INSERT INTO experience_shown (shown_id, reader_organ, event_ids, since, shown_at) VALUES ('s', 'prime', '{}', now(), now())")
    for uid, organ, ref in (("u0", "projects", "correlation:z"), ("u1", "prime", "prime_thought:t1"), ("u2", "prime", "prime_thought:unknown"),
                            ("u3", "chat", "thought_decision:z|arc:1"), ("u4", "field_goals", "field_goal:g")):
        await run_sql(pool, ("INSERT INTO experience_use (use_id, event_id, citing_organ, citing_ref, shown_id, cited_at)"
                             " VALUES (%s, 'chat_turn:c-now', %s, %s, 's', %s)", (uid, organ, ref, ago(minutes=2))))


async def edges(pool):
    async with pool.connection() as conn:
        return {(r["from_ref"], r["kind"], r["to_ref"]): r for r in
                await (await conn.execute("SELECT * FROM experience_edge")).fetchall()}


def test_every_writer_links_by_exact_id_once_and_marks_what_came_before_it():
    async def go(pool):
        await seed(pool)
        report = await G.write_links(pool, NOW)
        assert all("failed" not in r for r in report.values()), report
        got = await edges(pool)
        run, mem, old = "curiosity_run:run1", f"memory_episode:{M[0]}", f"memory_episode:{M[1]}"
        assert set(got) == {
            (mem, "about", f"referent:{OVEN}"), (old, "about", f"referent:{OVEN}"),
            (mem, "cites", "chat_turn:c-now"), (old, "cites", "chat_turn:c-old"),
            ("reading_turn:act_read", "about", "reading_concept:heat-pumps"), (run, "caused", "reading_turn:act_read"),
            (run, "about", "prior:self:ovens_cool_slowly"), (run, "about", "arc:" + "ab" * 8),
            ("reverie_question:q1", "caused", run), ("reverie_question:q1", "about", old),
            ("orion_want:w1", "cites", "chat_turn:c-now"), ("dream_day:2026-12-14", "cites", old),
            (f"prime_thought:{ACT}", "cites", "chat_turn:c-now")}
        assert all(r["origin"] == "backfill:" + r["written_by"] for r in got.values())
        assert got[(mem, "cites", "chat_turn:c-now")]["observed_at"] == NOW - timedelta(minutes=4)
        # Again: nothing twice. A record stored after the switch is earned.
        later = datetime.now(timezone.utc) + timedelta(seconds=1)
        await run_sql(pool, (f"INSERT INTO orion_want_event {WANT_COLS} VALUES ('w2', 'want2', 'spoke', 'w', 'b', 'active', %s, 'c-new')",
                             (later,)))
        again = await G.write_links(pool, later + timedelta(seconds=1))
        assert sum(r["stored"] for r in again.values()) == 1
        assert (await edges(pool))[("orion_want:w2", "cites", "chat_turn:c-new")]["origin"] == "earned"
    with_db(go)


def test_a_room_sighting_is_linked_to_the_visit_it_was_seen_in(caplog):
    async def go(pool):
        await seed(pool)
        at = lambda m: NOW - timedelta(minutes=m)  # noqa: E731

        async def visit(sid, start, end, *, stream="cam0", closed=None, evidence=()):
            await run_sql(pool, (
                "INSERT INTO vision_office_session (session_id, stream_id, status, started_at, last_seen_at, ended_at, closed_at,"
                " evidence_refs) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)",
                (sid, stream, "open" if closed is None else "closed", at(start), at(end), at(end),
                 None if closed is None else at(closed), json.dumps(list(evidence)))))

        async def seen(vid, m, stream="cam0"):
            await event(pool, f"vision_percept:{vid}", at(m), entities=["chair", "desk", "door", "table"])
            await run_sql(pool, ("INSERT INTO vision_events (event_id, event_type, entities, created_at, stream_id) VALUES"
                                 " (%s, 'visual_observation', '[\"chair\"]', %s, %s)", (vid, at(m), stream)))

        # The two days the camera read a pile of boxes as a person: a visit, a sighting and an arrival, none of them linked.
        box = (NOW - datetime(2026, 11, 16, 12, tzinfo=timezone.utc)).total_seconds() / 60
        await visit("boxes", box, box - 20, closed=box - 30, evidence=["vision_presence_transition:boxes"])
        await event(pool, "presence_transition:boxes", at(box))
        await seen("a-box", box - 5)
        came = ["vision_presence_transition:came", "vision_presence_transition:never-stored", "thumb:x"]
        await visit("long", 1620, 1560, closed=1550, evidence=came)
        await visit("still-here", 20, 15)
        # Another camera, and an open visit, neither of which makes "long" a copy.
        await visit("other-room", 1630, 1500, stream="cam9", closed=1490)
        await visit("never-closed", 1640, 1500)
        await event(pool, "presence_transition:came", at(1620))
        for vid, m, stream in (("early", 1600, "cam0"), ("late", 1570, "cam0"), ("empty-room", 1540, "cam0"),
                               ("street", 1600, "walkway"), ("open", 18, "cam0")):
            await seen(vid, m, stream)
        assert (await G.write_links(pool, NOW))["sight"] == {"read": 3, "stored": 3, "refused": 0, "sources": 2}
        want = {("vision_percept:early", "about", "office_session:long"), ("vision_percept:late", "about", "office_session:long"),
                ("office_session:long", "cites", "presence_transition:came")}
        got = {k: r for k, r in (await edges(pool)).items() if r["written_by"] == "sight"}
        assert set(got) == want
        # Known only once the visit closed, never at the moment of the sighting.
        assert {r["observed_at"] for r in got.values()} == {at(1550)}
        # A day later a cut-down copy of the same visit is stored. It began inside the real one, so it links nothing.
        await visit("copy", 1590, 1560, closed=100, evidence=came)
        assert (await G.write_links(pool, NOW))["sight"] == {"read": 3, "stored": 0, "refused": 0, "sources": 2}
        assert {k for k, r in (await edges(pool)).items() if r["written_by"] == "sight"} == want
        async with pool.connection() as conn:
            every, graded = await G.load_links(conn, NOW), await G.load_links(conn, NOW, skip_writers=("sight",))
        assert len(every) - len(graded) == 3 and not any("office_session:long" in (x.from_ref, x.to_ref) for x in graded)
        # Visits and no diary rows to join them to is not a quiet week: the counts differ, and it is logged.
        await run_sql(pool, "DELETE FROM temporal_self_event WHERE source_kind IN ('vision_percept', 'presence_transition')")
        caplog.clear()
        assert (await G.write_links(pool, NOW))["sight"] == {"read": 0, "stored": 0, "refused": 0, "sources": 2}
        assert "experience_links_starved writer=sight sources=2" in caplog.text
        await run_sql(pool, "DELETE FROM vision_office_session")
        caplog.clear()
        assert (await G.write_links(pool, NOW))["sight"] == {"read": 0, "stored": 0, "refused": 0, "sources": 0}
        assert "starved" not in caplog.text
    with_db(go)


def test_a_held_want_is_one_node_joined_to_its_anchors_and_holds_the_context(caplog):
    """Before the migration the writer is skipped and said once; after it, the want is held by its first event's node."""
    import temporal_self_fixture_db as fdb

    async def go(pool):
        await seed(pool)
        G._skips_told.clear()
        for _ in range(2):
            assert (await G.write_links(pool, NOW))["want"] == {"read": 0, "stored": 0, "refused": 0, "skipped": 1}
        assert caplog.text.count("experience_links_skipped writer=want") == 1
        async with pool.connection() as conn:
            await conn.execute("CREATE TABLE orion_project (project_id text)")
            for s in fdb.statements((SQL_DB / "manual_migration_orion_want_life_v1.sql").read_text()):
                await conn.execute(s)
        for eid, action, m, about in (("w1b", "changed", 2, []), ("w1c", "held", 1, ["service:oven", "person:unknown"])):
            await run_sql(pool, (
                "INSERT INTO orion_want_event (event_id, want_id, action, words, because, status, at, turn_corr, about)"
                " VALUES (%s, 'want', %s, 'a warm kitchen', 'b', 'active', %s, '', %s)", (eid, action, NOW - timedelta(minutes=m), about)))
        assert (await G.write_links(pool, NOW))["want"] == {"read": 4, "stored": 4, "refused": 0}
        got = {k for k, r in (await edges(pool)).items() if r["written_by"] == "want"}
        assert got == {("orion_want:w1b", "about", "orion_want:w1"), ("orion_want:w1c", "about", "orion_want:w1"),
                       ("orion_want:w1", "about", f"referent:{OVEN}"), ("orion_want:w1", "about", "person:unknown")}
        async with pool.connection() as conn:
            held = [h.ref for h in await G.load_held(conn, NOW, []) if h.why == "want"]
            before = [h.ref for h in await G.load_held(conn, NOW - timedelta(seconds=90), []) if h.why == "want"]
        assert (held, before) == (["orion_want:w1"], [])  # by its node, and only since Orion held it
        async with pool.connection() as conn:
            await conn.execute("DELETE FROM chat_history_log")  # no running turn: only the held want is left to spread from
            await conn.execute("INSERT INTO rhythm_clock_measure (clock_id, window_end, rate_period_sec) VALUES"
                               " ('orion-hub.chat_turn', %s, 4858)", (NOW - timedelta(days=2),))
        ctx = await loop_for(pool).at(NOW, 50)
        assert f"referent:{OVEN}" in {t.ref for t in ctx.things if t.context > 0}
    with_db(go)


def test_one_broken_source_never_stops_the_others():
    async def go(pool):
        await seed(pool)
        await run_sql(pool, "DROP TABLE dream_day")
        report = await G.write_links(pool, NOW)
        assert report["held"] == {"failed": 1} and report["memory"]["stored"] == 2 and report["cites"]["stored"] == 1
    with_db(go)


class Redis:
    raw = None

    async def get(self, key):
        return self.raw


def loop_for(pool, **kw):
    return G.ExperienceGraphLoop(pool, lambda: Redis(), **kw)


def test_a_pass_stores_links_and_a_context_and_any_past_moment_can_be_rebuilt():
    async def go(pool):
        await seed(pool)
        for i in range(21):
            await event(pool, f"memory_episode:x{i}", NOW - timedelta(days=1, hours=i))
        Redis.raw = json.dumps({"concerns": [{"concern_id": "k", "text": "heat", "event_ref": f"episode_memory:{M[1]}",
                                             "opened_at": NOW.isoformat(), "last_evidence_at": NOW.isoformat()}]})
        await run_sql(pool, ("INSERT INTO rhythm_clock_measure (clock_id, window_end, rate_period_sec) VALUES"
                             " ('orion-hub.chat_turn', %s, 4858)", (NOW - timedelta(days=2),)))
        loop = loop_for(pool)
        await loop.tick()
        assert loop.last_error is None and loop.can_mark_shuffles and loop.health()["steers"] is False
        async with pool.connection() as conn:
            [snap] = await (await conn.execute("SELECT * FROM working_context_snapshot")).fetchall()
        assert [(h["why"], h["ref"]) for h in snap["held"]] == [
            ("turn", "chat_turn:c-now"), ("concern", f"memory_episode:{M[1]}")]  # an active want nobody holds is not held
        ctx = await loop.at(None, 50)
        warm = {t.ref: t for t in ctx.things if t.context > 0}
        assert f"referent:{OVEN}" in warm and warm[f"referent:{OVEN}"].fed_by and not ctx.steers
        assert warm[f"memory_episode:{M[1]}"].own < warm[f"memory_episode:{M[0]}"].own  # 20 days older
        # Yesterday, as it stood: today's talk, memory and want are not in it, and the question was open.
        then = await loop.at(NOW - timedelta(hours=5), 50)
        refs = {t.ref for t in then.things}
        assert f"memory_episode:{M[0]}" not in refs and f"memory_episode:{M[1]}" in refs
        assert [h.ref for h in then.held] == ["reverie_question:q1"] and then.concerns_read is False
        # Prime's concerns come back for a moment a snapshot covers.
        soon = await loop.at(datetime.now(timezone.utc) + timedelta(minutes=1), 5)
        assert soon.concerns_read and len(soon.things) == 5
    with_db(go)


def test_unread_concerns_are_said_never_an_empty_hand():
    assert G.concern_refs(None) is None and G.concern_refs("not json") is None and G.concern_refs('{"concerns": []}') == []


def test_old_snapshots_lose_what_was_warm_and_keep_what_was_held():
    async def go(pool):
        for days, sid in ((1, "new"), (40, "old"), (200, "gone")):
            await run_sql(pool, (
                "INSERT INTO working_context_snapshot VALUES (%s, %s, 'r', '[{\"ref\": \"arc:1\", \"why\": \"concern\"}]',"
                " '[{\"ref\": \"a:b\"}]', 1, 1, true)", (sid, NOW - timedelta(days=days))))
        async with pool.connection() as conn:
            await loop_for(pool)._prune(conn, NOW)
            rows = await (await conn.execute("SELECT * FROM working_context_snapshot ORDER BY at")).fetchall()
        assert [(r["snapshot_id"], bool(r["things"]), bool(r["held"])) for r in rows] == [("old", False, True), ("new", True, True)]
    with_db(go)


# --- the shuffled reads ---------------------------------------------------------------------------------------------------


def test_the_route_draws_stores_the_mark_apart_and_says_nothing(monkeypatch, caplog):
    async def go(pool):
        import app.main as main

        await seed(pool)
        monkeypatch.setattr(main, "_checkpointer_cm", pool)
        loop = loop_for(pool)
        monkeypatch.setattr(main, "experience_graph", loop)
        monkeypatch.setattr(main.random, "random", lambda: 0.05)  # under the share: shuffled
        # A fixed "shuffle" that is never in sorted order: a real one is, 1 time in 24, and then this test failed by chance.
        monkeypatch.setattr(main.random, "shuffle", lambda rows: rows.sort(key=lambda c: str(c["event_id"]), reverse=True))
        for kind in ("reading_turn", "chat_turn", "memory_episode", "visual_run"):
            await event(pool, f"{kind}:1", NOW - timedelta(minutes=30))

        async def marks():
            async with pool.connection() as conn:
                return await (await conn.execute("SELECT shown_id, shuffled, share FROM experience_shown_shuffle")).fetchall()

        # Until the mark can be stored, nothing is shuffled.
        await main.temporal_self_now("curiosity", run_ref="curiosity_run:0")
        assert await marks() == []
        loop.can_mark_shuffles = True
        for organ, ref in (("play", "retro_line:1"), ("field_goals", "field_goal:1"), ("projects", "correlation:1"), ("curiosity", None)):
            await main.temporal_self_now(organ, run_ref=ref)
        assert await marks() == []
        body = await main.temporal_self_now("curiosity", run_ref="curiosity_run:1", held=["chat_turn:1"])
        [mark] = await marks()
        assert mark["shown_id"] == body["shown_id"] and mark["shuffled"] is True and mark["share"] == 0.1
        assert "shuffl" not in json.dumps(body) and "shuffl" not in caplog.text
        async with pool.connection() as conn:
            row = await (await conn.execute("SELECT s.event_ids, x.* FROM experience_shown s JOIN experience_shown_shuffle x"
                                            " USING (shown_id) WHERE shown_id = %s", (body["shown_id"],))).fetchone()
        shown = [i["event_id"] for i in body["items"]]
        assert row["pinned_ids"] == [] and row["held_ids"] == ["chat_turn:1"] == shown[:1] and row["shown_order"] == shown
        assert row["event_ids"] == sorted(shown) != shown  # what Orion can read gives no order, so no hint
        monkeypatch.setattr(main.random, "random", lambda: 0.5)
        await main.temporal_self_now("curiosity", run_ref="curiosity_run:2")
        assert [m["shuffled"] for m in await marks()].count(False) == 1  # a read that drew "no" is stored too
        # A thought starting stores what was within reach.
        await main.temporal_self_now("prime", run_ref="prime_thought:9")
        await asyncio.gather(*loop._tasks)
        async with pool.connection() as conn:
            assert (await (await conn.execute("SELECT reason FROM working_context_snapshot")).fetchone())["reason"] == "prime_thought:9"
    with_db(go)


def test_the_hidden_mark_opens_by_itself_once_a_hundred_usable_reads_are_in():
    """The real grant file, as a role with the same limits: hidden before the window closes, every row after."""
    sql = (REPO_ROOT / "scripts/sql/2026-12-15_grant_orion_readonly_rhythm.sql").read_text()

    async def go(pool):
        from psycopg.errors import InsufficientPrivilege

        async with pool.connection() as conn:
            schema = (await (await conn.execute("SELECT current_schema() AS s")).fetchone())["s"]
            role, scope = f"ro_{schema}", f"scope_{schema}"
            body = "\n".join(x for x in sql.splitlines() if not x.startswith("--"))
            body = re.sub(r"\bpublic\.", f"{schema}.", body).replace("orion_scope", scope).replace("orion_readonly", role)
            await conn.execute(f"CREATE ROLE {role}")
            await conn.execute(f"GRANT USAGE ON SCHEMA {schema} TO {role}")
            try:
                for stmt in body.split(";"):
                    if stmt.strip():
                        await conn.execute(stmt)
                view = f"SELECT shuffled FROM {scope}.experience_shown_shuffle"

                async def as_orion(q):
                    await conn.execute(f"SET ROLE {role}")
                    try:
                        return await (await conn.execute(q)).fetchall()
                    finally:
                        await conn.execute("RESET ROLE")

                for i in range(100):
                    await conn.execute("INSERT INTO experience_shown (shown_id, reader_organ, event_ids, since, shown_at, closed_at)"
                                       " VALUES (%s, %s, '{a:1,b:2}', now(), now(), now())", (f"s{i}", "reverie" if i == 99 else "dream"))
                    await conn.execute("INSERT INTO experience_shown_shuffle VALUES (%s, true, 0.1, '{}', '{}', '{}', now())", (f"s{i}",))
                    await conn.execute("INSERT INTO experience_use (use_id, event_id, citing_organ, citing_ref, shown_id, cited_at)"
                                       " VALUES (%s, 'a:1', 'dream', 'x:1', %s, now())", (f"u{i}", f"s{i}"))
                assert await G.count_shuffled(conn, NOW) == 99  # reverie's is not counted
                assert await as_orion(view) == []
                with pytest.raises(InsufficientPrivilege):
                    await as_orion("SELECT * FROM experience_shown_shuffle")
                await conn.execute("UPDATE experience_shown SET reader_organ = 'dream'")
                assert await G.count_shuffled(conn, NOW) == 100 == await G.count_shuffled(conn, NOW + timedelta(days=9))
                assert len(await as_orion(view)) == 100
                closes = await as_orion(f"SELECT closes_at FROM {schema}.experience_blind_window")
                assert [c["closes_at"] for c in closes] == [NOW]  # the first close stands
            finally:
                for stmt in (f"DROP SCHEMA IF EXISTS {scope} CASCADE", f"DROP OWNED BY {role}", f"DROP ROLE {role}"):
                    await conn.execute(stmt)
    with_db(go)


def test_the_replay_counts_by_default_and_refuses_to_grade_early_or_twice(monkeypatch, capsys, tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("replay_wc", REPO_ROOT / "scripts/replay_working_context.py")
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)

    async def go(pool):
        from test_experience_now_postgres import DSN

        await seed(pool)
        await G.write_links(pool, NOW)
        for i in range(2):  # one read shows what Juniper's talk just now is linked to, one shows nothing linked
            eid = (f"memory_episode:{M[0]}", "memory_episode:alone")[i]
            await event(pool, eid, NOW - timedelta(minutes=4))
            await event(pool, f"dream_day:x{i}", NOW - timedelta(hours=5))
            await run_sql(pool, ("INSERT INTO experience_shown (shown_id, reader_organ, event_ids, since, shown_at, closed_at)"
                                 " VALUES (%s, 'curiosity', %s, now(), %s, now())", (f"r{i}", [eid, f"dream_day:x{i}"], NOW)),
                          ("INSERT INTO experience_use (use_id, event_id, citing_organ, citing_ref, shown_id, cited_at)"
                           " VALUES (%s, %s, 'curiosity', 'curiosity_run:9', %s, now())", (f"ru{i}", eid, f"r{i}")))
        async with pool.connection() as conn:
            schema = (await (await conn.execute("SELECT current_schema() AS s")).fetchone())["s"]
        sep = "&" if "?" in DSN else "?"
        monkeypatch.setenv("POSTGRES_URI", f"{DSN}{sep}options=-csearch_path%3D{schema}")
        # Links first stored after these reads: the count has not reached them.
        assert await replay.main([]) == 0 and json.loads(capsys.readouterr().out)["usable_reads"] == 0
        await run_sql(pool, ("UPDATE experience_edge SET written_at = %s", (NOW - timedelta(hours=1),)))
        assert await replay.main([]) == 0
        counts = json.loads(capsys.readouterr().out)
        assert (counts["usable_reads"], counts["cited_one_and_left_one"]) == (1, 2) and "scores" not in counts
        assert await replay.main(["--grade"]) == 2 and "Nothing was scored" in capsys.readouterr().out
        async with pool.connection() as conn:
            for origin, earned in (("backfill:memory", 0), ("earned", 1)):
                await conn.execute("UPDATE experience_edge SET origin = %s", (origin,))
                _, _, (read,) = await replay.collect(conn, NOW - timedelta(days=1), NOW + timedelta(days=1), score=True)
                assert (read.reached, read.reached_earned) == (1, earned)
            # A writer added after the test was fixed is never graded.
            await conn.execute("UPDATE experience_edge SET written_by = 'sight'")
            assert (await replay.collect(conn, NOW - timedelta(days=1), NOW + timedelta(days=1), score=True))[2] == []
        await run_sql(pool, "DELETE FROM experience_edge")
        assert await replay.main([]) == 2 and "has not started" in capsys.readouterr().out
        monkeypatch.setattr(replay, "RESULT", tmp_path / "graded.json")
        replay.RESULT.write_text("{}")
        assert await replay.main(["--grade"]) == 2 and "already graded" in capsys.readouterr().out
        assert await replay.main(["--older"]) == 0 and json.loads(capsys.readouterr().out)["older_reads"] == 0
    with_db(go)


def test_the_backlog_query_counts_what_the_catch_up_counts_and_what_it_will_never_offer():
    from app.temporal_self_store import ExperienceStore
    from orion.temporal_self.catchup import EPISODE_KINDS, plan_stretch

    sql = (REPO_ROOT / "scripts/analysis/prime_catchup_backlog.sql").read_text()
    listed = re.search(r"source_kind IN \(([^)]*)\)", sql).group(1)
    assert set(re.findall(r"'(\w+)'", listed)) == set(EPISODE_KINDS)

    async def go(pool):
        now = datetime.now(timezone.utc)
        await run_sql(pool, ("INSERT INTO experience_shown (shown_id, reader_organ, event_ids, since, shown_at, closed_at)"
                             " VALUES ('floor', 'prime_catchup', '{}', %s, %s, now())", (now, now - timedelta(days=60))))
        for eid, days, extra in (
            ("dream_day:before_the_start", 70, {}), ("dream_day:lost", 40, {}), ("reading_turn:read_then", 40, {}),
            ("dream_day:waits", 2, {}), ("reading_turn:read", 2, {}), ("curiosity_run:moved", 2, {"n_moved": 1}),
            ("curiosity_run:nothing", 2, {"n_moved": 0}),
            ("body_change_review:a1", 3, {"pr_number": 7, "round_index": 1}),
            ("body_change_review:a2", 2, {"pr_number": 7, "round_index": 2}),
            ("body_change_review:b1", 3, {"pr_number": 8, "round_index": 1}),
            ("body_change_review:b2", 2, {"pr_number": 8, "round_index": 2})):
            await event(pool, eid, now - timedelta(days=days), **extra)
        shown = "{reading_turn:read_then,reading_turn:read,body_change_review:b2}"
        await run_sql(pool, ("INSERT INTO experience_shown (shown_id, reader_organ, event_ids, since, shown_at, closed_at)"
                             " VALUES ('s', 'prime_catchup', %s, %s, %s, now())", (shown, now, now - timedelta(days=1))),
                      ("INSERT INTO experience_shown (shown_id, reader_organ, event_ids, since, shown_at)"
                       " VALUES ('open', 'prime_catchup', '{dream_day:waits}', %s, %s)", (now, now)))
        async with pool.connection() as conn:
            rows = {r["source_kind"]: (r["waiting"], r["never_shown"]) for r in await (await conn.execute(sql)).fetchall()}
        assert rows == {"dream_day": (1, 1), "curiosity_run": (1, 0), "body_change_review": (1, 0)}
        got, lived = await ExperienceStore(pool).catchup_rows(lo=now - timedelta(days=30), as_of=now, kinds=EPISODE_KINDS)
        plan = plan_stretch(got, lived_shown=lived)
        assert len(plan.frame) + plan.remaining == sum(w for w, _ in rows.values())
    with_db(go)


def test_a_missing_migration_never_breaks_a_read(monkeypatch):
    async def go(pool):
        import app.main as main

        await run_sql(pool, "DROP TABLE experience_shown_shuffle", "DROP TABLE experience_edge", "DROP TABLE working_context_snapshot")
        monkeypatch.setattr(main, "_checkpointer_cm", pool)
        loop = loop_for(pool)
        await loop.tick()
        monkeypatch.setattr(main, "experience_graph", loop)
        monkeypatch.setattr(main.random, "random", lambda: 0.0)
        await event(pool, "memory_episode:1", NOW - timedelta(minutes=30))
        assert loop.last_error and loop.can_mark_shuffles is False
        body = await main.temporal_self_now("curiosity", run_ref="curiosity_run:1")
        assert [i["event_id"] for i in body["items"]] == ["memory_episode:1"]
        assert (await main.temporal_self_catch_up(run_ref="prime_thought:1"))["episodes"] is not None
    with_db(go)


def test_a_memory_moved_to_another_thing_is_linked_to_it_only_from_then_on():
    async def go(pool):
        await seed(pool)
        await G.write_links(pool, NOW)
        await run_sql(pool, ("UPDATE episode_memory_referent SET node_id = 'referent-new' WHERE memory_id = %s AND node_id = %s", (M[0], OVEN)))
        await G.write_links(pool, NOW)
        got = await edges(pool)
        assert got[(f"memory_episode:{M[0]}", "about", "referent:referent-new")]["observed_at"] == NOW
        assert got[(f"memory_episode:{M[0]}", "about", f"referent:{OVEN}")]["observed_at"] == NOW - timedelta(minutes=4)
    with_db(go)


def test_flags_ship_as_decided():
    from app.settings import Settings

    f = Settings.model_fields
    assert f["experience_graph_enabled"].default is True and f["now_shuffle_share"].default == 0.1
    assert f["working_context_steers"].default is False
    root = REPO_ROOT / "services/orion-durable-runs"
    for line in ("NOW_SHUFFLE_SHARE=0.1", "EXPERIENCE_GRAPH_ENABLED=true", "WORKING_CONTEXT_STEERS=false"):
        key, value = line.split("=")
        assert line in (root / ".env_example").read_text()
        assert f"{key}=${{{key}:-{value}}}" in (root / "docker-compose.yml").read_text()

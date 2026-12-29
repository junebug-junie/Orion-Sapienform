"""What the rest of Orion sees of a pursuit, on real Postgres: its moments in the diary, its node in the experience graph, and a
want that stays quiet while a pursuit for it is under way. The rows are made by the store itself (app/pursuit_store.py).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""

from __future__ import annotations

import re
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_pursuit_store_postgres import REPO_ROOT, T, WANT, db, pytestmark  # noqa: E402, F401

from app import experience_graph as G  # noqa: E402
from app.temporal_self_sources import SourceReader  # noqa: E402
from orion.experience_graph.refs import parse_ref  # noqa: E402

GRANT = "\n".join((REPO_ROOT / f"scripts/sql/2026-12-26_grant_orion_readonly_{n}.sql").read_text() for n in ("orion_pursuit", "orion_pursuit_turn"))
WRITER = next(w for w in G.WRITERS if w.name == "pursuit")


async def moments(w):
    # No other source's table matters here, and the window is a day either side.
    _, events = await SourceReader(w.pool, "America/Denver").read(T - timedelta(days=1), T + timedelta(days=1), ticks=False, kinds=("pursuit_moment",))
    return events


async def hold_a_want(w, want_id=WANT):
    for n, action in enumerate(("spoke", "held")):
        await w.sql("INSERT INTO orion_want_event (event_id, want_id, action, words, because, status, at, turn_corr, stored_at)"
                    " VALUES (%s, %s, %s, 'a pond', 'b', 'active', %s, '', %s)", f"wantev_{n}", want_id, action, T, T)


async def links(w):
    async with w.pool.connection() as conn:
        assert (await G._rows(conn, WRITER.needs))[0]["y"]
        rows = await G._rows(conn, WRITER.sql, lo=T - timedelta(days=1), hi=T + timedelta(days=1))
    edges, refused = G.edges_from_rows(rows, "pursuit", switched_on=T)
    assert refused == 0 and all(parse_ref(r, require_known_kind=True) for e in edges for r in (e.from_ref, e.to_ref))
    return edges


@db
async def test_a_chat_that_opens_one_and_chooses_makes_two_moments_and_a_self_started_end_one_more(w):
    pid = await w.open()
    await w.act("next", next="at", at=T + timedelta(hours=3))
    await w.end()
    assert [(e.verdict, e.payload["pursuit_id"]) for e in sorted(await moments(w), key=lambda e: e.occurred_at)] == [("opened", pid), ("waiting", pid)]
    await w.sql("UPDATE orion_pursuit_moment SET self_started = true WHERE verdict = 'turn_ended'")     # what part 2 writes
    assert sorted(e.verdict for e in await moments(w)) == ["opened", "turn_ended", "waiting"]


@db
async def test_the_now_says_what_is_known_about_the_words_a_pursuit_began_with(w):
    seen = (["Agent", "WebFetch"], ["Agent", "dig_marks_unread", "unchecked_page:x@1"], None, [])
    pids = [await w.open(f"m{n}", words=f"thing {n}") for n in range(len(seen) + 1)]
    for n, sources in enumerate(seen):
        await w.end(f"m{n}", sources)
    mark = {e.payload["pursuit_id"]: e.payload["words_mark"] for e in await moments(w) if e.verdict == "opened"}
    assert [mark[p] for p in pids] == ["marked", "unseen", "unseen", "clean", "unchecked"]
    label = {e.payload["pursuit_id"]: e.label for e in await moments(w) if e.verdict == "opened"}
    assert all(label[p].endswith(f": thing {n}") for n, p in enumerate(pids))


@db
async def test_without_the_tables_the_diary_goes_on(w):
    await w.sql("DROP TABLE orion_pursuit_moment, orion_pursuit, orion_pursuit_step, orion_pursuit_trail_read")
    assert await moments(w) == []
    async with w.pool.connection() as conn:
        assert not (await G._rows(conn, WRITER.needs))[0]["y"]


@db
async def test_one_lasting_node_is_joined_to_its_want_its_turns_what_began_it_and_what_it_left(w):
    await hold_a_want(w)
    await w.sql("INSERT INTO chat_history_log (id, correlation_id, source, prompt, created_at, reply_turn_id) VALUES"
                " ('c1', 't1', 'hub_orion', 'hi', %s::timestamptz AT TIME ZONE 'UTC', NULL),"
                " ('c2', 'other', 'hub_orion', 'hi', %s::timestamptz AT TIME ZONE 'UTC', 't2')", T, T + timedelta(hours=1))
    pid = await w.open(want_id=WANT)
    await w.sql("UPDATE orion_pursuit SET parent_act_id = 'act_took_it_on'")
    await w.act("next", next="now")
    await w.end()
    await w.act("pick_up", "t2", pursuit_id=pid)        # t2: a retried turn, kept under the message's own id
    await w.sql("INSERT INTO grammar_acts (act_id, actor, verb, opened_at) VALUES ('act_made_it', 'x', 'make', now())")
    a = await w.act("next", "t2", next="finish", left_refs=["act:act_made_it", "file:notes/pond.md"], seen_in_sandbox=["file:notes/pond.md"])
    assert a.status == "stored", a.reason
    await w.end("t2")
    node = f"pursuit:{pid}"
    edges = await links(w)
    assert {(e.from_ref, e.kind, e.to_ref) for e in edges if not e.from_ref.startswith("pursuit_moment:")} == {
        (node, "about", "orion_want:wantev_0"), ("act:act_took_it_on", "caused", node), (node, "cites", "chat_turn:c1"), (node, "cites", "chat_turn:c2"),
        (node, "caused", "act:act_made_it")}
    told = [e for e in edges if e.from_ref.startswith("pursuit_moment:")]
    assert {e.from_ref for e in told} == {e.event_id for e in await moments(w)} and {e.to_ref for e in told} == {node}
    # The chat row of t2 came after the moment: the link is not known before the row was there.
    assert next(e for e in edges if e.to_ref == "chat_turn:c2").observed_at == T + timedelta(hours=1)


@db
async def test_the_read_grant_names_every_column_of_the_four_tables(w):
    body = re.sub(r"--[^\n]*", "", GRANT)
    named = {t: {c.strip() for c in cols.split(",")} for cols, t in re.findall(r"GRANT SELECT \(([^)]*)\) ON public\.(\w+) TO orion_readonly;", body)}
    assert body.count("GRANT") == len(named) == 5
    for table, cols in named.items():
        there = {r["column_name"] for r in await w.sql(
            "SELECT column_name FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = %s", table)}
        assert there == cols, table


@db
async def test_a_record_of_a_pursuit_can_be_waited_for_now_that_the_graph_knows_the_kind(w):
    pid = await w.open()
    other = await w.open("t2", "another")
    assert (await w.act("next", next="wait", wait_ref=f"record:pursuit:{other}", pursuit_id=pid)).status == "stored"
    assert (await w.act("next", "t2", next="wait", wait_ref="record:pursuit_moment:pmoment_not_yet", pursuit_id=other)).status == "stored"
    assert "not on record" in (await w.act("next", next="finish", left_refs=["pursuit:pursuit_ffffffffffff"], pursuit_id=pid)).reason

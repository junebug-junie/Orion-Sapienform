"""C8 and C9 (issue #5157): what one read gives, and that a read which fails is never "nothing there"."""

from __future__ import annotations

import ast
import asyncio
from datetime import timedelta
from types import SimpleNamespace

import pytest

from app.readers import DEGREE_SQL, DOMAIN_OF, OPENABLE, SKIP_KINDS, Readers, domain_of, openable
from conftest import DSN, NOW, SERVICE, needs_pg

MEMORY = "memory_episode:11111111-1111-1111-1111-111111111111"


def run(scenario, **kw):
    async def go():
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool

        async with AsyncConnectionPool(conninfo=DSN, min_size=1, max_size=2, open=False,
                                       kwargs={"autocommit": True, "row_factory": dict_row}) as pool:
            return await scenario(Readers(pool, role=None, now=lambda: NOW, **kw))
    return asyncio.run(go())


def event(db, ref, kind, *, at=NOW, corr=None, subject=None, related=()):
    db.execute("INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, correlation_id, subject_ref, related_refs) "
               "VALUES (%s, 'd', %s, %s, %s, %s, %s)", (ref, at, kind, corr, subject, list(related)))


def edge(db, a, b, by="memory", kind="about", evidence="e"):
    db.execute("INSERT INTO experience_edge (from_ref, to_ref, kind, weight, evidence_ref, written_by, origin, observed_at) "
               "VALUES (%s, %s, %s, 1, %s, %s, 'self', %s)", (a, b, kind, evidence, by, NOW))


def test_a_record_points_by_edge_by_its_own_refs_and_by_its_run(db):
    event(db, "curiosity_run:a", "curiosity_run", corr="run-1", subject="prior:sleep", related=["not a ref", "hub_browse:x"])
    event(db, "visual_run:b", "visual_run", corr="run-1")
    event(db, "attention_row:c", "attention_row", corr="run-1")
    edge(db, "curiosity_run:a", "want:w", by="curiosity")
    edge(db, "reading_turn:z", "curiosity_run:a", by="cites", kind="cites")
    edge(db, "want:w", "prior:p")

    async def go(r):
        got = await r.open("curiosity_run:a", domain="organ")
        assert got.status == "opened" and {x.b for x in got.links} == {"prior:sleep", "visual_run:b", "want:w", "reading_turn:z"}
        assert {x.evidence for x in got.links if x.b == "visual_run:b"} == {"correlation:run-1"}
        assert got.facts["upstream"] == "run-1" and got.db_seconds > 0 and got.degree["want:w"] == 2
        held = Readers(r.pool, role=None, skip_writers=("cites",))
        assert "reading_turn:z" not in {x.b for x in (await held.open("curiosity_run:a", domain="organ")).links}
        # A thing with a name and no record of its own is its neighborhood.
        assert {x.b for x in (await r.open("prior:p", domain="organ")).links} == {"want:w"}
        missing = await r.open("curiosity_run:none", domain="organ")
        assert (missing.status, missing.links) == ("not_found", [])
        assert await r.joined("prior:sleep", "want:w") is False and await r.joined("curiosity_run:a", "want:w") is True
    run(go)


def test_that_orion_looked_back_at_an_act_is_no_news_about_the_act(db):
    from app.readers import NAMED_SQL, NO_NEWS
    event(db, "look_back_day:2026-12-16", "look_back_day", related=["act:a", "act:b"])
    event(db, "curiosity_run:n", "curiosity_run", related=["act:b"])

    async def go(r):
        got = await r.rows(NAMED_SQL, refs=["act:a", "act:b"], lo=NOW - timedelta(hours=1), skip=[], no=sorted(NO_NEWS))
        assert [x["ref"] for x in got] == ["act:b"]
    run(go)
    assert openable("look_back_day:2026-12-16") is None


def test_a_read_that_fails_is_unavailable_with_its_reason(db):
    async def go(r):
        got = await r.open(MEMORY, domain="memory")             # episode_memory is not in this database
        assert got.status == "unavailable" and "UndefinedTable" in got.reason and got.links == []
        got = await r.open("referent:referent-1", domain="graph")  # no graph user
        assert got.status == "unavailable" and "graph user" in got.reason
        db.execute("ALTER TABLE experience_edge RENAME TO edge_real")
        db.execute("CREATE VIEW experience_edge AS SELECT from_ref, to_ref, kind, written_by, evidence_ref, observed_at + pg_sleep(1)::text::interval "
                   "AS observed_at FROM (SELECT * FROM edge_real UNION ALL SELECT 'prior:p', 'want:w', 'about', 1, 'e', 'memory', 'self', now(), now()) x")
        got = await r.open("prior:p", domain="memory", limit_sec=0.2)
        assert got.status == "unavailable" and got.db_seconds < 1.5
    run(go)


def test_a_silence_leads_to_the_organ_that_fell_silent(db):
    event(db, "reading_turn:last", "reading_turn", at=NOW - timedelta(days=1))
    db.execute("INSERT INTO scout_look (look_id, scout, region_id, upstream, changed_since, forecast_json, forecast_at, read_at, status, opened_json, "
               "surprise_nats, raw_nats, reach, picked_by, grading_json, independent) VALUES ('s', 'organ', 'chronicle:reading_turn', 'reading_turn', "
               "%s, '{}', %s, %s, 'changed', '{\"refs\": []}', 5, 6, 0.5, 'explore', '{}', true)", (NOW, NOW, NOW))

    async def go(r):
        got = await r.open("scout_look:s", domain="organ")
        assert (got.status, [x.b for x in got.links]) == ("opened", ["organ:reading_turn"])
        assert [x.b for x in (await r.open("organ:reading_turn", domain="organ")).links] == ["reading_turn:last"]
    run(go)


def test_no_read_can_write(db):
    async def go(r):
        with pytest.raises(Exception, match="read-only"):
            await r.rows("INSERT INTO experience_edge SELECT * FROM experience_edge RETURNING from_ref")
    run(go)


def test_touches_name_the_record_each_was_made_from(db):
    event(db, "curiosity_run:a", "curiosity_run", at=NOW - timedelta(days=2), corr="t1")
    event(db, "reading_turn:b", "reading_turn", at=NOW - timedelta(days=1))
    event(db, "reading_turn:old", "reading_turn", at=NOW - timedelta(days=90))
    for ref in ("curiosity_run:a", "reading_turn:b", "reading_turn:old"):
        edge(db, ref, "referent:r")
    edge(db, "reading_turn:b", "curiosity_run:a", by="chat", kind="cites")

    async def go(r):
        rows, fed = await r.touches("referent:r", NOW - timedelta(days=28))
        assert [x["record"] for x in rows] == ["reading_turn:b", "curiosity_run:a"]
        assert set(fed) == {("reading_turn:b", "curiosity_run:a"), ("curiosity_run:a", "correlation:t1")}
    run(go)


def test_a_graph_look_reads_three_hops_of_one_thing_and_names_its_edges(monkeypatch):
    import orion.substrate.neighborhood_backends as backends

    def end(i):
        return SimpleNamespace(node_id=i)
    res = SimpleNamespace(degraded=False, missing_focal_node_ids=(), reason=None, truncated=True, boundary_edges=[], internal_edges=[
        SimpleNamespace(edge_id="e1", source=end("referent-1"), target=end("referent-2")),
        SimpleNamespace(edge_id="e2", source=end("concept-9"), target=end("referent-1"))])
    monkeypatch.setattr(backends, "read_falkor_neighborhood", lambda *_: res)

    class NoRows(Readers):
        async def rows(self, sql, **kw):
            return [{"ref": "referent:referent-2", "n": 3}] if sql is DEGREE_SQL else []
    graph = SimpleNamespace(graph_query=lambda sql, params: [{"id": i, "n": 400} for i in params["ids"] if i == "concept-9"])
    got = asyncio.run(NoRows(None, graph=graph).open("referent:referent-1", domain="graph"))
    assert [(x.b, x.evidence) for x in got.links] == [("referent:referent-2", "graph_edge:e1"), ("graph_node:concept-9", "graph_edge:e2")]
    assert got.more and got.status == "opened"
    # 400 edges in the graph and none in experience_edge is still a hub.
    assert got.degree == {"graph_node:concept-9": 400, "referent:referent-2": 3}
    res.degraded, res.reason = True, "timeout"
    got = asyncio.run(NoRows(None, graph=graph).open("referent:referent-1", domain="graph"))
    assert (got.status, got.links) == ("unavailable", []) and "timeout" in got.reason
    res.missing_focal_node_ids, res.internal_edges = ("referent-1",), []
    assert asyncio.run(NoRows(None, graph=graph).open("referent:referent-1", domain="graph")).status == "not_found"


def test_the_blind_kinds_and_the_two_names_of_one_record():
    assert openable("dream_hypothesis:x") is None and "dream_hypothesis" in SKIP_KINDS
    assert openable("exploration_finding:x") is None                             # the explorers' own output
    assert not SKIP_KINDS & OPENABLE
    assert openable("promise:p1") == "act:p1" and openable("temporal_self_event:curiosity_run:a") == "curiosity_run:a"
    assert domain_of("memory_episode:a") == "memory" and domain_of("gpu_wait:a") == "body" and domain_of("want:a") == "intention"
    assert domain_of("curiosity_run:a") == "organ" and set(DOMAIN_OF) <= OPENABLE


def test_no_dig_command_is_started_and_no_model_is_called():
    """Explorers import the dig kit's query builders. They start no process, write no thought episode and ask no model."""
    for path in (SERVICE / "app").glob("*.py"):
        tree, text = ast.parse(path.read_text()), path.read_text()
        names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | names
        assert not {m for m in mods if m.split(".")[0] in ("subprocess", "openai", "httpx") or "dig.cli" in m or "wild" in m or "cortex" in m}, path
        assert "thought_episode (" not in text and "INTO thought_episode" not in text, path


@needs_pg
def test_a_domain_that_can_not_be_listed_stops_no_other_one(db):
    event(db, "curiosity_run:a", "curiosity_run", at=NOW - timedelta(days=1))

    async def go(r):
        got = await r.starts({})
        assert [(s.ref, s.domain) for s in got] == []            # rhythm_clock_measure is not in this database either
        assert set(r.starts_unread) == {"memory", "graph", "body", "organ", "intention"} and "UndefinedTable" in r.starts_unread["body"]
        db.execute("CREATE TABLE rhythm_clock_measure (clock_id text, rate_period_sec float8, window_end timestamptz)")
        assert [(s.ref, s.domain) for s in await r.starts({})] == [("organ:curiosity_run", "organ")]
        assert "organ" not in r.starts_unread
    run(go)


@needs_pg
def test_readers_never_take_a_stored_ref_as_sql(db):
    async def go(r):
        got = await r.open("want:x'; DROP TABLE experience_edge; --", domain="intention")
        assert got.status in ("not_found", "unavailable")
        assert (await r.rows("SELECT to_regclass('experience_edge') IS NOT NULL AS there"))[0]["there"]
    run(go)


def test_health_says_the_graph_login_is_gone_and_since_when(monkeypatch):
    """FalkorDB forgets the user at a restart (issue #5267). A client that was built is no proof of a login."""
    from orion.substrate import neighborhood_backends

    class NoRows(Readers):
        async def rows(self, sql, **kw):
            return []

    def refused(*_):
        raise PermissionError("invalid username-password pair")
    r = NoRows(None, graph=object(), now=lambda: NOW.replace(microsecond=0))
    assert r.graph_state() == "not read yet"
    monkeypatch.setattr(neighborhood_backends, "read_falkor_neighborhood", refused)
    got = asyncio.run(r.fresh().open("referent:referent-1", domain="graph"))
    assert got.status == "unavailable"
    assert r.graph_state() == f"failing since {NOW.replace(microsecond=0).isoformat()}: PermissionError: invalid username-password pair"
    r.graph_read.update(error=None, since=None)
    assert r.graph_state() == "ok"


@pytest.mark.parametrize("answer", ["WRONGPASS invalid username-password pair or user is disabled.", "NOAUTH Authentication required."])
def test_what_a_lost_login_stores_is_what_the_debt_looks_for(answer):
    """From what FalkorDB answers to the reason in the row, with nothing faked between (issue #6025). Other words, and nothing would be owed."""
    from redis._parsers.base import BaseParser

    from orion.exploration.rules import OUTAGE_REASONS

    class NoRows(Readers):
        async def rows(self, sql, **kw):
            return []

    def refused(*_, **__):
        raise BaseParser.parse_error(answer)
    got = asyncio.run(NoRows(None, graph=SimpleNamespace(graph_query=refused)).open("referent:referent-1", domain="graph"))
    assert got.status == "unavailable" and OUTAGE_REASONS[0] in got.reason
    none = asyncio.run(NoRows(None, graph=None).open("referent:referent-1", domain="graph"))
    assert none.status == "unavailable" and OUTAGE_REASONS[1] in none.reason

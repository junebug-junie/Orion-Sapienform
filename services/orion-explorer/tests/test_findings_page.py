"""D2 (issue #5158): GET /exploration/findings, what it joins, what it refuses to guess, and the message after the commit."""

from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from types import SimpleNamespace
from urllib.parse import urlencode

import pytest

import app.main as main
from app import agenda_page
from app.readers import SKIP_KINDS, Readers, openable
from app.settings import Settings
from conftest import NOW, play
from orion.exploration.trail import HUB_OVER
from orion.prime.acts import ACTOR
from orion.prime.agenda import no_support
from orion.schemas.agenda import AgendaFindingsPageV1
from orion.schemas.exploration import ExplorationFindingV1, ExplorationWorkV1, WorkChainV1
from orion.schemas.registry import resolve
from test_coordinator import add_look
from test_readers import edge, event

pytestmark = pytest.mark.usefixtures("db")
A, B, C = (f"memory_episode:{c * 8}-1111-1111-1111-111111111111" for c in "abc")
LATER = timedelta(minutes=1)
BEFORE = NOW - timedelta(days=1)


def page(scenario):
    """``scenario(co, get)``: ``get`` is the route itself, on the test's database."""
    async def go(co, world, clock, presence):
        readers = co.readers
        co.readers = Readers(co.store.pool, role=None, now=clock)
        was, main.coordinator = main.coordinator, co

        async def get(since=BEFORE, limit=200) -> AgendaFindingsPageV1:
            return await main.exploration_findings(since, limit)
        try:
            return await scenario(co, get)
        finally:
            main.coordinator, co.readers = was, readers
    return play(go)


async def found(co, n, things, *, kind="connection", evidence=None, at=NOW, chain=None, work=None, upstream="u", prime=False, asked_by=None,
                state="done", reason=None, look_id=None, measure=1.0, detail=None, parent=None, make=True):
    chain, work = chain or f"chain{n}", work or f"work{n}"
    row = ExplorationWorkV1(work_id=work, chain_id=chain, parent_id=parent, domain="memory", start_ref="want:start", mode="request", depth=1, why="t",
                            asked_by=asked_by, limits_json={}, state=state, reason=reason, requested_at=at, admitted_at=at)
    await co.store.add_work(row, WorkChainV1(chain_id=chain, root_ref="want:start", root_kind="thing", started_by_prime=prime, limits_json={},
                                            state="open", opened_at=at))
    if make:
        await co.store.add_finding(ExplorationFindingV1(
            finding_id=f"f{n}", kind=kind, things=things, evidence_refs=evidence or things, measure=measure, measure_json=detail or {}, work_id=work,
            look_id=look_id, chain_id=chain, upstream=upstream, found_at=at))


def test_a_page_is_oldest_first_says_when_there_is_more_and_never_cuts_one_instant_in_two():
    async def go(co, get):
        for n, at in ((3, NOW + 2 * LATER), (1, NOW), (2, NOW + LATER), (4, NOW + 2 * LATER)):
            await found(co, n, [A, "referent:r", B], at=at)
        got = await get(limit=2)
        assert [f.finding_id for f in got.findings] == ["f1", "f2"] and got.more is True
        got = await get(since=got.findings[-1].found_at, limit=1)
        assert [f.finding_id for f in got.findings] == ["f3", "f4"] and got.more is False
        assert (await get(since=NOW + timedelta(hours=1))).findings == []
        assert got.regions == {} and got.looks == []
    page(go)


def test_the_route_wants_a_time_with_a_zone_and_a_limit_it_can_keep():
    def status(**params) -> int:
        """One request to the app itself, which is not started."""
        sent = []

        async def receive():
            return {"type": "http.request", "body": b""}

        async def send(message):
            sent.append(message)
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http", "path": "/exploration/findings",
                 "raw_path": b"/exploration/findings", "query_string": urlencode(params).encode(), "headers": [], "server": ("t", 80), "client": ("t", 1)}
        asyncio.run(main.app(scope, receive, send))
        return sent[0]["status"]
    assert status(since="2026-12-16T00:00:00", limit=5) == 422
    assert [status(since=NOW.isoformat(), limit=n) for n in (0, 501)] == [422, 422]
    assert status(since=NOW.isoformat()) == 503      # not started: never an empty page


def test_linked_is_a_stored_link_and_never_a_name_and_hubs_are_left_out(db):
    event(db, A, "memory_episode", subject="want:own", related=["hub_browse:skipped", "exploration_finding:skipped", "no ref"], corr="run-1")
    event(db, "reading_turn:same-run", "reading_turn", corr="run-1")
    event(db, "attention_row:same-run", "attention_row", corr="run-1")
    event(db, "reading_turn:named", "reading_turn", subject="prior:charger")
    edge(db, A, "referent:near")
    edge(db, "reading_turn:back", A, by="cites", kind="cites")
    edge(db, "memory_episode:far", "referent:near")
    edge(db, "memory_episode:other", "referent:charger")     # the same word in another thing's id
    for i in range(HUB_OVER + 1):
        edge(db, f"reading_turn:{i}", "referent:hub")
    edge(db, A, "referent:hub")
    edge(db, "referent:graphhub", "memory_episode:of-the-hub")
    db.execute("INSERT INTO grammar_acts VALUES ('act_1', 'x', 'ask', NULL, 'want:goal', NULL, 'run-2', now(), NULL)")

    async def go(co, get):
        await found(co, 1, [A, "referent:hub", "prior:charger", "act:act_1"])
        await found(co, 2, ["referent:hub"])
        await found(co, 3, ["referent:graphhub", B], detail={"hubs": ["referent:graphhub"]})
        one, two, three = (await get()).findings
        assert one.hub_things == ["referent:hub"] == two.hub_things and three.hub_things == ["referent:graphhub"]
        assert set(one.linked_refs) == {"referent:near", "reading_turn:back", "want:own", "reading_turn:same-run", "want:goal"}
        assert two.linked_refs == [] == three.linked_refs
    page(go)


def test_the_thread_a_reverie_started_from_is_named_first_so_the_agenda_can_tell_an_echo(db):
    event(db, "reverie_question:1", "reverie_question", related=["thread:abc", "want:own"])

    async def go(co, get):
        await found(co, 1, ["reverie_question:1", A])
        [one] = (await get()).findings
        assert one.linked_refs[0] == "thread:abc" and "want:own" in one.linked_refs
    page(go)


def test_the_thread_is_also_a_source_of_what_a_curiosity_run_made_of_that_question(db):
    event(db, "reverie_question:1", "reverie_question", related=["thread:abc"])
    event(db, "curiosity_run:1", "curiosity_run")
    edge(db, "curiosity_run:1", "reverie_question:1", kind="cites")

    async def go(co, get):
        await found(co, 1, ["curiosity_run:1", A], evidence=["curiosity_run:1"])
        [one] = (await get()).findings
        assert "thread:abc" in one.source_keys[:2]
    page(go)


def test_every_thing_gets_its_turn_when_the_links_are_cut():
    links = agenda_page.Links()
    for i in range(80):
        links.add("want:many", f"memory_episode:{i}")
    links.add("want:few", "memory_episode:only")
    got = links.linked(["want:many", "want:few"], [])
    assert len(got) == 60 and "memory_episode:only" in got


def test_the_sources_go_back_through_what_fed_what_and_the_page_does_not_change_them(db):
    event(db, A, "memory_episode", corr="talk")
    edge(db, A, B, by="chat", kind="cites")
    edge(db, B, C, by="chat", kind="caused")
    edge(db, A, "referent:r")               # about: a subject, not a source
    edge(db, "memory_episode:unrelated", B, by="chat", kind="cites")

    async def go(co, get):
        await found(co, 1, [A, "referent:r"], evidence=[A])
        alone = (await get()).findings[0].source_keys
        await found(co, 2, [C, "referent:r"], evidence=[C], upstream="v")
        await found(co, 3, ["memory_episode:unrelated"], upstream="w")
        one, two, three = (await get()).findings
        assert one.source_keys == alone and set(alone) == {"u", A, B, C, "correlation:talk"}
        assert set(one.source_keys) & set(two.source_keys) == {C}       # two steps back, they rest on one record
        assert "memory_episode:unrelated" not in one.source_keys and B in three.source_keys
    page(go)


def test_the_sources_do_not_depend_on_what_else_is_on_the_page(db):
    chain = [f"memory_episode:{n}" for n in range(12)]
    for a, b in zip(chain, chain[1:]):
        edge(db, a, b, by="chat", kind="cites")

    async def go(co, get):
        await found(co, 1, [chain[0], A], evidence=[chain[0]])
        alone = (await get()).findings[0].source_keys
        await found(co, 2, [chain[4], A], evidence=[chain[4]], upstream="v")
        assert (await get()).findings[0].source_keys == alone and set(alone) == {"u", *chain[:agenda_page.FED_HOPS + 1]}
    page(go)


def test_a_row_the_page_can_not_hold_is_never_stored_and_one_that_is_there_is_named(db, caplog):
    from fastapi import HTTPException

    row = ExplorationFindingV1(finding_id="f", kind="gap", things=["want:a"], evidence_refs=["want:a"], measure=2, measure_json={}, work_id="w",
                               chain_id="c", upstream="u", found_at=NOW)
    agenda_page.check_readable(row)
    for bad in ({"measure": float("inf")}, {"things": ["want:" + "x" * 500]}):
        with pytest.raises(ValueError):
            agenda_page.check_readable(row.model_copy(update=bad))

    async def go(co, get):
        await found(co, 1, ["want:" + "x" * 500], evidence=["want:a"])
        with pytest.raises(HTTPException) as err:
            await get()
        assert err.value.status_code == 503 and "finding f1 does not fit" in caplog.text
    page(go)


def test_a_look_that_does_not_fit_the_page_costs_the_looks_and_not_the_findings(db):
    async def go(co, get):
        await found(co, 1, [A, B])
        await found(co, 2, [], asked_by="prime_request:" + "r" * 900, at=NOW + LATER, make=False)
        got = await get()
        assert got.looks is None and len(got.findings) == 1
    page(go)


def test_a_full_page_that_ends_in_ties_still_fits(db):
    async def go(co, get):
        await found(co, 0, [A, B])
        db.execute("INSERT INTO exploration_finding SELECT (jsonb_populate_record(f, jsonb_build_object('finding_id', 'g' || n, "
                   "'found_at', f.found_at + least(n, 499) * interval '1 second'))).* FROM exploration_finding f, generate_series(1, 510) n")
        one = await get(limit=500)
        two = await get(since=one.findings[-1].found_at, limit=500)
        assert one.more is True and two.more is False and len(one.findings) + len(two.findings) == 511
    page(go)


def test_a_read_that_fails_is_a_503_or_a_null_and_never_an_empty_list(db):
    from fastapi import HTTPException

    async def go(co, get):
        await found(co, 1, [A, B])
        assert (await get()).regions == {}
        db.execute("ALTER TABLE scout_look RENAME TO gone")
        got = await get()
        assert got.regions is None and len(got.findings) == 1
        await found(co, 2, ["chronicle:x"], kind="deviation", look_id="l", evidence=["scout_look:l"], at=NOW + LATER)
        with pytest.raises(HTTPException) as err:       # a change whose look can not be read
            await get()
        assert err.value.status_code == 503
        db.execute("ALTER TABLE gone RENAME TO scout_look")
        assert len((await get()).findings) == 2
        db.execute("ALTER TABLE experience_edge RENAME TO gone")
        with pytest.raises(HTTPException) as err:
            await get()
        assert err.value.status_code == 503
    page(go)


def graded(actor="curiosity.x", found_=1, untraced=(), checked=3):
    return json.dumps({"acts": [{"id": "a", "actor": actor}], "untraced_acts": [{"id": "b", "actor": a} for a in untraced], "acts_checked": checked,
                       "acts_found": found_, "acts_untraced": len(untraced)})


def test_a_change_says_how_its_region_is_now_and_what_its_grading_record_holds(db):
    refs = json.dumps({"refs": ["temporal_self_event:reading_turn:counted"], "rows": 1})
    hour = timedelta(hours=1)
    for region, records in {"chronicle:a": [("a1", {"grading_json": graded(actor=ACTOR), "independent": False}), ("a2", {"status": "stable", "surprise_nats": 0})],
                            "chronicle:b": [("b1", {"grading_json": graded(), "opened_json": refs}),
                                            ("b2", {"status": "inconclusive", "surprise_nats": None, "reason": "r"})],
                            "chronicle:c": [("c1", {"grading_json": graded(found_=30)})],
                            "chronicle:d": [("d1", {"grading_json": graded(untraced=[ACTOR]), "independent": None})],
                            "chronicle:e": [("e1", {"status": "unavailable", "surprise_nats": None, "reason": "r"})]}.items():
        for n, (look_id, kw) in enumerate(records):
            add_look(db, look_id, region_id=region, forecast_at=NOW + n * hour, **kw)

    async def go(co, get):
        for n, r in enumerate("abcde"):
            await found(co, n, [f"chronicle:{r}"], kind="deviation", look_id=f"{r}1", evidence=[f"scout_look:{r}1"], measure=4.5, at=NOW + n * LATER)
        await found(co, 9, ["chronicle:z"], kind="deviation", look_id="lost", evidence=["scout_look:lost"], at=NOW + 9 * LATER,
                    detail={"independent": True})
        got = await get()
        # c is still changed; b's newest look could not be graded, so its last grade stands; e and z have none.
        assert got.regions == {"chronicle:a": "stable", "chronicle:b": "changed", "chronicle:c": "changed", "chronicle:d": "changed",
                               "chronicle:e": "unread", "chronicle:z": "unread"}
        a, b, c, d, e, z = got.findings
        assert [f.region_status for f in got.findings] == list(got.regions.values()) and {f.surprise_kind for f in got.findings} == {"surprisal"}
        assert [f.names_prime_act for f in (a, b, c, d, e, z)] == [True, False, None, True, None, None]
        assert (b.independent, b.acts_checked, b.surprise_nats) == (True, 3, 4.5) and z.acts_checked is None and z.independent is True
        assert [no_support(f) for f in (a, b, c, z)] == ["names_prime_act", None, "grading_unknown", "grading_unknown"]
        # The change is joined to the organ it watches and to what it counted, and rests on what it counted.
        assert b.linked_refs == ["organ:b", "reading_turn:counted"] and "reading_turn:counted" in b.source_keys
    page(go)


def test_the_look_prime_asked_for_is_named_on_all_its_chain_found_and_its_end_is_reported(db):
    async def go(co, get):
        ask = lambda r: f"prime_request:{r}"  # noqa: E731
        await found(co, 1, [A, B], chain="c", work="root", asked_by=ask("r1"), prime=True)
        await found(co, 2, [A, C], chain="c", work="child", parent="root", asked_by="finding:f1", at=NOW + LATER)
        await found(co, 3, [B, C], at=NOW + 2 * LATER)
        for n, (state, reason) in enumerate({"refused": "repeat: so", "admitted": None, "failed": "unavailable: down", "stopped": "enough"}.items(), 4):
            await found(co, n, [], asked_by=ask(f"r{n}"), state=state, reason=reason, at=NOW + n * LATER, make=False)
        await found(co, 8, [], asked_by=ask("r8"), state="stopped", reason="expired: waited on database_time", at=NOW + 8 * LATER, make=False)
        db.execute("UPDATE work_chain SET state = 'closed' WHERE chain_id = 'c'")
        got = await get()
        assert [(f.request_id, f.started_by_prime, f.chain_closed) for f in got.findings] == [("r1", True, True), ("r1", True, True), (None, False, False)]
        assert {f.start_ref for f in got.findings} == {"want:start"} and {f.domain for f in got.findings} == {"memory"}
        assert [(k.request_id, k.state, k.reason) for k in got.looks] == [
            ("r1", "done", None), ("r4", "refused", "repeat: so"), ("r5", "admitted", None), ("r6", "done", "failed: unavailable: down"),
            ("r7", "done", "stopped: enough"), ("r8", "expired", "expired: waited on database_time")]
        assert [k.request_id for k in (await get(since=NOW + 6 * LATER)).looks] == ["r7", "r8"]
    page(go)


def test_the_label_is_made_from_the_finding_for_every_kind():
    for kind, things, measure, detail, says in (
            ("deviation", ["chronicle:x"], 5.04, {}, "chronicle:x changed: 5.0 nats"), ("connection", [A, "referent:r", B], 1, {}, "through referent:r"),
            ("bridge", ["want:a", "want:b", "want:c"], 1, {}, "want:a and want:c are both joined to want:b"),
            ("convergence", ["want:a"], 3, {"organs": ["reading", "memory"]}, "3 organs wrote about want:a in the same days: reading, memory"),
            ("contradiction", ["want:new", "want:old"], 2.5, {}, "want:new corrects want:old, which had stood 2.5 days"),
            ("gap", ["want:a"], 2.04, {}, "want:a has been silent 2.0 times")):
        row = ExplorationFindingV1(finding_id="f", kind=kind, things=things, evidence_refs=things, measure=measure, measure_json=detail, work_id="w",
                                   chain_id="c", upstream="u", found_at=NOW)
        assert says in agenda_page.label_of(row)
        assert len(agenda_page.label_of(row.model_copy(update={"things": ["want:" + "x" * 400] * 3}))) == 300


# --- the explorers' own output --------------------------------------------------------------------------------------------------


def test_an_explorer_never_starts_from_its_own_findings_and_never_counts_them_as_evidence(db):
    """The kind itself comes with task D4. Rows of it are enough to show what is left out."""
    assert "exploration_finding" in SKIP_KINDS and openable("exploration_finding:x") is None
    event(db, "exploration_finding:x", "exploration_finding", corr="run", subject="want:w")
    event(db, "reading_turn:r", "reading_turn", corr="run")
    db.execute("CREATE TABLE rhythm_clock_measure (clock_id text, rate_period_sec float8, window_end timestamptz)")
    for ref in ("exploration_finding:x", "reading_turn:r"):
        edge(db, ref, "want:w")

    async def go(co, get):
        r = co.readers
        assert {s.ref for s in await r.starts({}) if s.domain == "organ"} == {"organ:reading_turn"}
        for ref in ("reading_turn:r", "prior:p"):
            assert "exploration_finding:x" not in {x.b for x in (await r.open(ref, domain="organ")).links}
        assert [x["record"] for x in (await r.touches("want:w", BEFORE))[0]] == ["reading_turn:r"]
        assert (await r.open("exploration_finding:x", domain="organ")).status == "not_found"
        assert (await r.open("organ:exploration_finding", domain="organ")).status == "not_found"
    page(go)


def test_only_a_later_record_of_something_else_brings_a_thing_back(db):
    event(db, "reading_turn:old", "reading_turn", at=NOW - LATER, subject="want:a")
    event(db, "prime_thought:t", "prime_thought", at=NOW + LATER, related=["want:a"])
    event(db, "exploration_finding:f", "exploration_finding", at=NOW + LATER, related=["want:a"])
    event(db, "reading_turn:n", "reading_turn", at=NOW + LATER, related=["want:b"])
    event(db, "reading_turn:s", "reading_turn", at=NOW + 2 * LATER, subject="want:b")

    async def go(co, get):
        assert await co.readers.named_at(["want:a", "want:b", "referent:e"], NOW) == {"want:b": NOW + 2 * LATER}
        edge(db, "prime_thought:t", "want:a", by="cites")
        edge(db, "memory_episode:m", "want:a")                      # seen at NOW: not later than the answer
        assert "want:a" not in await co.readers.named_at(["want:a"], NOW)
        assert (await co.readers.named_at(["want:a"], NOW - LATER))["want:a"] == NOW
    page(go)


# --- the message ----------------------------------------------------------------------------------------------------------------


def a_find(world):
    world.add("memory_episode:a", "memory_episode:b", at=NOW - timedelta(days=9))
    world.add("memory_episode:b", "memory_episode:c", at=NOW)
    world.add("memory_episode:c", at=NOW - timedelta(days=40))
    world.start("memory_episode:a", "memory")


def test_the_message_goes_out_when_the_row_can_be_read_and_a_lost_one_costs_nothing(db):
    async def go(co, world, clock, presence):
        a_find(world)
        seen = []

        async def tell(row):
            seen.append((row.finding_id, db.execute("SELECT count(*) FROM exploration_finding WHERE finding_id = %s", (row.finding_id,)).fetchone()[0]))
            if len(seen) > 1:
                raise ConnectionError("no bus")
        co.tell = tell
        await co.one_pass()
        await co.settle()
        assert len(seen) == 1 and seen[0][1] == 1 and (co.health()["findings_told"], co.health()["tell_error"]) == (1, None)
        db.execute("TRUNCATE exploration_work, work_chain, exploration_finding")
        co._starts_at = None
        await co.one_pass()
        await co.settle()
        assert len(await co.store.findings(BEFORE)) == 1 and (await co.store.work("true", {}))[0].state == "done"
        assert co.health()["findings_told"] == 1 and co.health()["tell_error"] == "ConnectionError: no bus"
    play(go)


def test_a_hub_that_only_the_graph_knows_is_kept_with_the_finding():
    async def go(co, world, clock, presence):
        world.add("memory_episode:a", "memory_episode:b", at=NOW - timedelta(days=9), degree={"memory_episode:a": HUB_OVER + 1, "memory_episode:b": 2})
        world.add("memory_episode:b", "memory_episode:c", at=NOW)
        world.add("memory_episode:c", at=NOW - timedelta(days=40))
        world.start("memory_episode:a", "memory")
        await co.one_pass()
        await co.settle()
        f, = await co.store.findings(BEFORE)
        assert "memory_episode:a" in f.things and f.measure_json["hubs"] == ["memory_episode:a"]
    play(go)


def test_the_message_is_the_one_in_the_catalog():
    sent = []

    async def publish(channel, env):
        sent.append((channel, env))
    row = ExplorationFindingV1(finding_id="f", kind="gap", things=["want:a"], evidence_refs=["want:a"], measure=2, measure_json={}, work_id="w",
                               chain_id="c", upstream="u", found_at=NOW)
    asyncio.run(main.teller(Settings(POSTGRES_URI="p", ORION_BUS_URL="r"), SimpleNamespace(publish=publish))(row))
    (channel, env), = sent
    assert (channel, env.kind) == ("orion:exploration:finding", "exploration.finding.stored.v1") and env.source.name == "orion-explorer"
    assert resolve("ExplorationFindingStoredV1").model_validate(env.payload).finding_ids == ["f"]


def test_the_saved_agenda_that_can_not_be_read_says_why():
    async def go():
        async def broken(_):
            raise ConnectionError("down")

        async def value(key):
            return {"orion:prime:agenda": "{}"}[key]
        assert await main.Agenda(SimpleNamespace(get=broken))() == (None, "ConnectionError: down")
        assert await main.Agenda(SimpleNamespace(get=value))() == ("{}", None)
    asyncio.run(go())

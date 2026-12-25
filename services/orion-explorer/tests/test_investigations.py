"""The record of an investigation (issue #5159, step 7b): what it may open, what a repeat does, and that no explorer ever takes one."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

import app.main as main
from app.investigations import Investigations, NotThere, Refused, work_id_for
from app.settings import Settings
from conftest import NOW, needs_pg, play
from orion.schemas.exploration import ExplorationFindingV1, WorkChainV1
from orion.schemas.exploration_commission import InvestigationAnswerV1, InvestigationEndV1, InvestigationOpenV1, InvestigationStepV1

pytestmark = needs_pg
ASK = InvestigationOpenV1(request_id="r1", finding_ids=["f1"], question="Is it the dream runs?")
ANSWER = InvestigationAnswerV1(verdict="connected", claim="They belong together.", refs_for=["prior:heat"], would_be_false_if="a night without", opened=2)


async def found(c, finding_id="f1", things=("prior:heat", "prior:fans"), evidence=("prior:heat", "embodied_action:walk")):
    chain = WorkChainV1(chain_id=f"c-{finding_id}", root_ref=things[0], root_kind="thing", limits_json={}, state="closed", opened_at=NOW, closed_at=NOW)
    async with c.store.pool.connection() as conn:
        from app.store import INSERT_CHAIN
        await conn.execute(INSERT_CHAIN, c.store._params(chain))
    await c.store.add_finding(ExplorationFindingV1(finding_id=finding_id, kind="connection", things=list(things), evidence_refs=list(evidence), measure=1.0,
                                                   measure_json={}, work_id="w0", chain_id=chain.chain_id, upstream=evidence[0], found_at=NOW))


def scene(go):
    async def scenario(c, world, clock, presence):
        world.add("prior:heat", "prior:night", "prior:hub", degree={"prior:hub": 500})
        world.add("embodied_action:walk", "prior:fans")
        world.add("prior:night")
        await found(c)
        return await go(Investigations(c.store, world, clock), c, world, clock, presence)
    return play(scenario)


def test_it_opens_what_the_findings_rest_on_and_what_those_point_at_and_ends_once(db):
    async def go(inv, c, world, clock, presence):
        page = await inv.open(ASK)
        assert [o.ref for o in page.options] == ["prior:heat", "embodied_action:walk"] and page.records == []
        assert page.findings[0].label == "“words of prior:heat” and “words of prior:fans” are joined through "
        page = await inv.step(page.work_id, InvestigationStepV1(n=1, ref="prior:heat"))
        assert [o.ref for o in page.options] == ["embodied_action:walk", "prior:night"]     # the hub is not offered
        with pytest.raises(Refused, match="not one it could open"):
            await inv.step(page.work_id, InvestigationStepV1(n=2, ref="prior:elsewhere"))
        page = await inv.step(page.work_id, InvestigationStepV1(n=2, ref="prior:night"))
        reads = len(world.read)
        assert await inv.step(page.work_id, InvestigationStepV1(n=2, ref="prior:night")) == page and len(world.read) == reads
        assert await inv.open(ASK) == page                       # asked again: the same row, as it is now

        with pytest.raises(Refused, match="did not open"):
            await inv.end(page.work_id, InvestigationEndV1(state="done", answer=ANSWER.model_copy(update={"refs_against": ["embodied_action:walk"]})))
        done = await inv.end(page.work_id, InvestigationEndV1(state="done", answer=ANSWER))
        assert done.state == "done" and done.options == []
        assert (await inv.end(page.work_id, InvestigationEndV1(state="failed", reason="late"))).state == "done"
        with pytest.raises(Refused, match="over"):
            await inv.step(page.work_id, InvestigationStepV1(n=3, ref="embodied_action:walk"))
        chain, [work], _ = await c.store.chain(page.work_id)
        assert chain.state == "closed" and chain.started_by_prime and work.kind == "investigator"
        assert work.result_json["answer"]["claim"] == ANSWER.claim and work.opened_refs == ["prior:heat", "prior:night"]
    scene(go)


def test_a_record_that_could_not_be_read_is_a_step_and_not_an_open_record(db):
    async def go(inv, c, world, clock, presence):
        world.add("prior:heat", status="unavailable")
        page = await inv.open(ASK)
        page = await inv.step(page.work_id, InvestigationStepV1(n=1, ref="prior:heat"))
        assert (page.records[0].status, page.records[0].reason) == ("unavailable", "down")
        with pytest.raises(Refused, match="did not open"):
            await inv.end(page.work_id, InvestigationEndV1(state="done", answer=ANSWER))
    scene(go)


def test_every_finding_gets_its_turn_and_half_of_what_is_offered_lies_outside_them(db):
    async def go(inv, c, world, clock, presence):
        for n in range(4):
            await found(c, f"g{n}", evidence=[f"prior:g{n}{x}" for x in "abc"])
        world.add("prior:g0a", *(f"prior:out{n}" for n in range(6)))
        page = await inv.open(ASK.model_copy(update={"finding_ids": [f"g{n}" for n in range(4)]}))
        assert [o.ref for o in page.options[:4]] == [f"prior:g{n}a" for n in range(4)]
        page = await inv.step(page.work_id, InvestigationStepV1(n=1, ref="prior:g0a"))
        assert sum(o.ref.startswith("prior:out") for o in page.options[:8]) == 4 and len(page.options) == 17
    scene(go)


def test_the_next_one_on_the_thread_stands_in_the_same_chain(db):
    async def go(inv, c, world, clock, presence):
        one = await inv.open(ASK)
        await inv.end(one.work_id, InvestigationEndV1(state="expired", reason="no place in the hour"))
        two = await inv.open(ASK.model_copy(update={"request_id": "r2", "parent_request_id": "r1"}))
        chain, work, _ = await c.store.chain(one.work_id)
        assert chain.state == "open" and [(w.work_id, w.parent_id, w.depth) for w in work] == [(one.work_id, None, 1), (two.work_id, one.work_id, 2)]
        assert (work[0].state, work[0].reason) == ("stopped", "no place in the hour")
    scene(go)


def test_the_coordinator_never_takes_one_and_no_explorer_waits_behind_it(db):
    async def go(inv, c, world, clock, presence):
        page = await inv.open(ASK)
        assert await c.store.recover() == 0 and await c.store.next_in_line() is None and await c.store.starts_in_line() == set()
        clock.on(hours=100)
        assert await c.store.expire(1, clock()) == 0
        assert (await inv.page(page.work_id)).state == "running"
        await inv.end(page.work_id, InvestigationEndV1(state="failed", reason="x"))
        clock.on(hours=1)
        assert await c.store.cost(NOW) == []
        from app.agenda_page import ASKED_SQL
        assert await c.store._do(ASKED_SQL, {"p": "prime_request:", "since": NOW.replace(year=2025)}) == []     # not a look Prime asked for
    scene(go)


def test_evidence_is_words_and_opens_nothing(db):
    async def go(inv, c, world, clock, presence):
        got = await inv.evidence(["f1"])
        assert got.words["embodied_action:walk"] == "words of embodied_action:walk" and world.read == []
        with pytest.raises(NotThere):
            await inv.evidence(["gone"])
    scene(go)


def test_switched_off_the_routes_say_so_and_store_nothing(db):
    assert Settings(POSTGRES_URI="p", ORION_BUS_URL="r").investigations_enabled is False and main.investigations is None
    with pytest.raises(HTTPException) as no:
        asyncio.run(main.investigation_open(ASK))
    assert no.value.status_code == 503 and "EXPLORER_INVESTIGATIONS_ENABLED" in no.value.detail
    assert db.execute("SELECT count(*) FROM exploration_work").fetchone()[0] == 0


def test_the_routes_say_which_no_is_final(db, monkeypatch):
    async def go(inv, c, world, clock, presence):
        monkeypatch.setattr(main, "investigations", inv)
        page = await main.investigation_open(ASK)
        for call, code in ((main.investigation_step(page.work_id, InvestigationStepV1(n=9, ref="prior:heat")), 409),
                           (main.investigation_page(work_id_for("other")), 404)):
            with pytest.raises(HTTPException) as no:
                await call
            assert no.value.status_code == code
        async def broken(*_):
            raise ConnectionError
        monkeypatch.setattr(c.store, "work", broken)
        with pytest.raises(HTTPException) as no:
            await main.investigation_page(page.work_id)
        assert no.value.status_code == 503
    scene(go)

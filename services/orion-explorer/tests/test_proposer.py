"""C11 (issue #5157): possible links from names and from stored vectors, checked only by opening both records."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

from app.proposer import Proposer, check_domain
from app.readers import JOINED_PAIRS_SQL, NAMES_SQL, NEW_RECORDS_SQL, UNLINKED_MEMORIES_SQL
from conftest import NOW, World, play
from orion.schemas.exploration import LinkCandidateV1

pytestmark = pytest.mark.usefixtures("db")


class Records(World):
    """The four reads of the proposer, from lists."""

    new, known, joined_pairs, alone = [], [], [], []

    async def rows(self, sql, **kw):
        self.seconds += 0.01
        if sql is NEW_RECORDS_SQL:
            return [r for r in self.new if r["ingested_at"] > kw["since"]][: kw["n"]]
        return {NAMES_SQL: self.known, JOINED_PAIRS_SQL: self.joined_pairs, UNLINKED_MEMORIES_SQL: self.alone}[sql]


def record(ref, label, at=NOW, **kw):
    return {"event_id": ref, "label": label, "subject_ref": None, "related_refs": [], "ingested_at": at, **kw}


def name(ref, key, n=2):
    return {"ref": ref, "key": key, "n": n}


def test_a_name_in_a_new_record_is_a_possible_link_until_both_records_are_opened():
    async def go(co, _, clock, presence):
        eyes = Records()
        eyes.new = [record("curiosity_run:a", "Why the closet heater hums"), record("curiosity_run:b", "nothing known here")]
        eyes.known = [name("referent:referent-1", "closet heater")]
        p = Proposer(co.store, eyes, "http://none", http=lambda *_: [])
        assert await p.by_name(clock()) == 1
        assert await p.by_name(clock()) == 0
        clock.on(minutes=6)
        assert await p.by_name(clock()) == 0                     # nothing new, and the pair is already there
        c = (await co.store.candidates("true", {}))[0]
        assert (c.a_ref, c.b_ref, c.state, c.proposed_by) == ("curiosity_run:a", "referent:referent-1", "open", "name")
        assert check_domain(c) == "organ"

        # The check: opened on both sides, and a record joins them.
        co.readers.add("curiosity_run:a", "chat_turn:t")
        co.readers.add("referent:referent-1", "chat_turn:t")
        assert await co.one_pass() == 1
        await co.settle()
        c = (await co.store.candidates("true", {}))[0]
        work = (await co.store.work("mode = 'check'", {}))[0]
        assert c.state == "confirmed" and c.work_id == work.work_id and set(c.opened_refs) == {c.a_ref, c.b_ref} and c.evidence_refs
        assert (work.state, work.asked_by, len(work.steps_json)) == ("done", f"link_candidate:{c.candidate_id}", 2)
    play(go)


def test_an_unread_side_leaves_it_open_and_a_side_that_is_gone_rejects_it():
    async def go(co, world, clock, presence):
        for i, other in enumerate(("want:down", "want:gone")):
            await co.store.add_candidate(LinkCandidateV1(candidate_id=f"c{i}", a_ref="curiosity_run:a", b_ref=other, proposed_by="vector",
                                                         proposed_from="v", proposed_at=NOW - timedelta(hours=2 - i)))
        world.add("curiosity_run:a")
        world.add("want:down", status="unavailable")
        for _ in range(4):                                       # a check, then a turn for the draw, then a check
            await co.one_pass()
            await co.settle()
            clock.on(minutes=1)
        got = {c.candidate_id: c for c in await co.store.candidates("true", {})}
        assert got["c0"].state == "open" and got["c0"].checked_at is None
        assert got["c1"].state == "rejected" and got["c1"].opened_refs == ["curiosity_run:a"] and got["c1"].evidence_refs == []
    play(go)


def test_a_rejected_link_is_reopened_only_by_a_record_its_check_never_saw():
    async def go(co, _, clock, presence):
        both = {"subject_ref": "referent:referent-1", "related_refs": ["referent:referent-2"]}
        old = LinkCandidateV1(candidate_id="c", a_ref="referent:referent-1", b_ref="referent:referent-2", proposed_by="name", proposed_from="x",
                              proposed_at=NOW, state="rejected", opened_refs=["referent:referent-1", "referent:referent-2", "curiosity_run:seen"],
                              work_id="w", checked_at=NOW)
        await co.store.add_candidate(old)
        eyes = Records()
        eyes.known = [name("referent:referent-1", "closet heater"), name("referent:referent-2", "office heater")]
        p = Proposer(co.store, eyes, "http://none", http=lambda *_: [])
        eyes.new = [record("curiosity_run:seen", "closet heater and office heater", **both), record("curiosity_run:half", "closet heater")]
        await p.by_name(clock())
        assert (await co.store.candidates("candidate_id = 'c'", {}))[0].state == "rejected"
        clock.on(minutes=6)
        eyes.new = [record("curiosity_run:outside", "closet heater and office heater", at=NOW + timedelta(minutes=1), **both)]
        await p.by_name(clock())
        again = (await co.store.candidates("candidate_id = 'c'", {}))[0]
        assert (again.state, again.proposed_from) == ("open", "curiosity_run:outside")
    play(go)


def test_the_nearest_stored_vectors_propose_once_a_day_and_confirm_nothing():
    a, b, c = (f"{str(i) * 8}-1111-1111-1111-111111111111" for i in (1, 2, 3))
    near = {a: [b, c], b: [a, c], c: [b, a]}

    def chroma(url, body=None):
        if url.endswith("/collections"):
            return [{"name": "orion_lived_memory", "id": "col"}]
        ids = [i.split(":")[1] for i in body.get("ids", [])] or [e[0] for e in body["query_embeddings"]]
        if url.endswith("/get"):
            return {"ids": [f"episode_memory:{i}" for i in ids], "embeddings": [[i] for i in ids]}
        return {"ids": [[f"episode_memory:{x}" for x in [i, *near[i]]] for i in ids]}

    async def go(co, _, clock, presence):
        eyes = Records()
        eyes.alone = [{"id": a}]
        p = Proposer(co.store, eyes, "http://chroma", http=chroma)
        assert await p.by_vector(clock()) == 1
        got = await co.store.candidates("true", {})
        assert [(x.a_ref, x.b_ref, x.state, x.proposed_by) for x in got] == [(f"memory_episode:{a}", f"memory_episode:{b}", "open", "vector")]
        assert await p.by_vector(clock()) == 0
        assert eyes.seconds > 0
    play(go)


def test_a_source_that_is_down_stops_no_look():
    async def go(co, world, clock, presence):
        def down(*_):
            raise ConnectionError("no route")
        eyes = Records()
        eyes.alone = [{"id": "1"}]
        co.proposer = Proposer(co.store, eyes, "http://chroma", http=down)
        world.add("want:w")
        world.start("want:w", "intention")
        assert await co.one_pass() == 1
        await co.settle()
        assert "ConnectionError" in co.health()["possible_links_error"]
    play(go)

"""D7 (issue #5158): what Prime answers changes the next step, the next start, and what counts."""

from __future__ import annotations

from datetime import timedelta

import pytest

from app import agenda_page
from app.readers import Readers
from conftest import NOW, play
from orion.prime import agenda as rules
from orion.schemas.agenda import AgendaAnswerV1, AgendaDirectionV1, CommissionedLookV1, PrimeAgendaV1
from orion.schemas.exploration import ExplorationRequestV1
from test_coordinator import a_line, all_work

pytestmark = pytest.mark.usefixtures("db")
H = timedelta(hours=1)


def said(action="narrow", about=("memory_episode:m0",), at=NOW - timedelta(minutes=1), by="prime", **kw):
    return AgendaDirectionV1(action=action, at=at, by=by, applies_to=list(about), direction_id="d1", **kw)


def asked(request_id="r1", start="memory_episode:m0", **kw):
    return CommissionedLookV1(**{"request_id": request_id, "start_ref": start, "domain": "memory", "why": "the dock, please", "asked_at": NOW,
                                 "thought_id": "t", "due_at": NOW + 72 * H, **kw})


def put(world, *directions, looks=()):
    world.agenda.update(raw=PrimeAgendaV1(epoch="e", as_of=NOW, directions=list(directions), looks=list(looks)).model_dump_json(), failed=None)


async def run(co, clock, n=1):
    for _ in range(n):
        await co.one_pass()
        await co.settle()
        clock.on(minutes=1)


def after_reads(world, n, do):
    """``do()`` once, when ``n`` records were opened."""
    fresh, real = world.fresh, type(world).open

    def eyes():
        one = fresh()

        async def open_(ref, **kw):
            got = await real(one, ref, **kw)
            if len(world.read) == n:
                do()
            return got
        one.open = open_
        return one
    world.fresh = eyes


def test_no_look_starts_while_nobody_knows_what_prime_said_and_a_failed_read_keeps_the_last():
    async def go(co, world, clock, presence):
        a_line(world, 2)
        a_line(world, 1, prefix="memory_episode:n")
        world.agenda["failed"] = "ConnectionError: down"
        await co._open_chain(ExplorationRequestV1(start_ref="want:w", why="t"), clock(), root_kind="thing", domain="intention", mode="coverage")
        for _ in range(3):
            assert await co.one_pass() == 0
            clock.on(hours=30)
        held = (await all_work(co))[0]
        assert (held.state, held.waiting_on, held.waited_seconds) == ("admitted", "agenda_unread", 0.0) and world.read == []
        assert co.last["idle"] == "agenda_unread: ConnectionError: down"
        assert co.health()["agenda"]["known"] is False and co.health()["agenda"]["error"] == "ConnectionError: down"
        put(world, said(avoid_refs=["memory_episode:m0"], at=clock()))
        await co.read_agenda()
        for broken in ({"failed": "TimeoutError: "}, {"raw": None, "failed": None}, {"raw": "{", "failed": None}):
            world.agenda.update(broken)
            await run(co, clock, 2)
            assert "memory_episode:m0" not in world.read and co.health()["agenda"]["known"] and co.health()["agenda"]["error"]
        assert "memory_episode:n0" in world.read        # looks go on, by the last answer that was read
    play(go)


def test_an_answer_changes_the_next_step_of_a_look_that_is_running():
    """The same web twice. Without the answer the second step is b; with it, given while the first is read, it is c."""
    async def go(co, world, clock, presence):
        world.add("want:s", "memory_episode:b", "memory_episode:c", "curiosity_run:d")
        for r in ("memory_episode:b", "memory_episode:c", "curiosity_run:d"):
            world.add(r)
        world.start("want:s", "intention")
        fresh = world.fresh
        steps = []
        for answer in (None, said(about=["want:s"], avoid_refs=["memory_episode:b"]), said(about=["want:s"], prefer_refs=["memory_episode:c"]),
                       said(about=["want:s"], domains=["organ"])):
            await co.store._do("TRUNCATE exploration_work, work_chain, exploration_finding")
            world.read.clear()
            world.agenda["raw"], world.fresh, co._starts_at = None, fresh, None
            co.agenda = type(co.agenda)()
            if answer:
                after_reads(world, 1, lambda: put(world, answer))
            await run(co, clock)
            w, = await all_work(co)
            assert w.state == "done" and [s.took for s in w.steps_json] == [*[s.ref for s in w.steps_json][1:], None]
            steps.append([s.ref for s in w.steps_json][1:])
        b, c, d = "memory_episode:b", "memory_episode:c", "curiosity_run:d"
        assert steps == [[d, b, c], [d, c], [c, d, b], [d]]
    play(go)


def test_an_answer_that_comes_after_the_step_was_chosen_chooses_again():
    async def go(co, world, clock, presence):
        world.add("want:s", "memory_episode:b", "memory_episode:c")
        world.add("memory_episode:b")
        world.add("memory_episode:c")
        world.start("want:s", "intention")
        real = co.store.save_work

        async def save(work):
            await real(work)
            if len(work.steps_json) == 1 and not world.agenda["raw"]:
                assert work.steps_json[0].took == "memory_episode:b"
                put(world, said(about=["work_chain:" + work.chain_id], prefer_refs=["memory_episode:c"]))
        co.store.save_work = save
        await run(co, clock)
        w, = await all_work(co)
        assert [s.ref for s in w.steps_json] == ["want:s", "memory_episode:c", "memory_episode:b"] and w.steps_json[0].took == "memory_episode:c"
    play(go)


def test_a_stop_ends_the_look_with_primes_reason_and_it_asks_for_nothing_more():
    async def go(co, world, clock, presence):
        for i in range(60):
            world.add(f"memory_episode:m{i}", *[f"memory_episode:m{j}" for j in (3 * i + 1, 3 * i + 2, 3 * i + 3) if j < 60], at=NOW - timedelta(days=i))
        world.start("memory_episode:m0", "memory")

        async def stop():
            chain = (await all_work(co))[0].chain_id
            return said("stop", about=["work_chain:" + chain], reason="enough of this")
        real = co.store.save_work

        async def save(work):
            await real(work)
            if len(work.steps_json) == 4 and not world.agenda["raw"]:
                put(world, await stop())
        co.store.save_work = save
        await run(co, clock)
        w, = await all_work(co)
        assert (w.state, w.reason, len(w.steps_json)) == ("stopped", "enough of this", 4)
        assert w.result_json["requests"] == [] and len(w.result_json["findings"]) == 1      # what it had opened still counts
        assert (await co.store._do("SELECT state FROM work_chain"))[0]["state"] == "closed"
        assert world.read == w.opened_refs
    play(go)


def test_what_waits_in_line_is_stopped_at_its_first_step_when_an_answer_rules_it_out():
    async def go(co, world, clock, presence):
        for ref in ("memory_episode:p", "memory_episode:x", "memory_episode:y", "memory_episode:z"):
            world.add(ref)
        parent = await co._open_chain(ExplorationRequestV1(start_ref="memory_episode:p", why="t"), clock(), root_kind="thing", domain="memory", mode="request")
        await run(co, clock)
        for ref in ("memory_episode:x", "memory_episode:y"):
            await co._admit(ExplorationRequestV1(start_ref=ref, why="t", finding_id="f"), parent, None, clock(), domain="memory", asked_by="finding:f")
        put(world, said(about=["work_chain:" + parent.chain_id], avoid_refs=["memory_episode:x"]))
        await run(co, clock, 2)
        got = {w.start_ref: (w.state, w.reason) for w in await all_work(co) if w.parent_id}
        assert got == {"memory_episode:x": ("stopped", "an answer rules out where it starts"), "memory_episode:y": ("done", None)}
        assert world.read == ["memory_episode:p", "memory_episode:y"]
    play(go)


def test_a_ruled_out_start_is_not_drawn_until_a_newer_record_names_it():
    async def go(co, world, clock, presence):
        a_line(world, 1)
        put(world, said("set_aside", avoid_refs=["memory_episode:m0"], reason="r", finding_ids=["f"]))
        await run(co, clock, 2)
        assert await all_work(co) == []
        world.named["memory_episode:m0"] = NOW + timedelta(minutes=5)
        clock.on(minutes=5)
        await run(co, clock)
        assert [w.start_ref for w in await all_work(co)] == ["memory_episode:m0"]
    play(go)


def test_waiting_for_a_newer_record_does_not_use_up_the_database_time():
    async def go(co, world, clock, presence):
        a_line(world, 1)
        put(world, said(avoid_refs=["memory_episode:m0"]))
        for _ in range(60):             # 15 minutes of passes with nothing to do
            await co.one_pass()
            clock.on(seconds=15)
        assert world.named_reads == 3 and world.seconds == 3 * world.cost
    play(go)


def test_an_answer_that_allows_only_memory_starts_a_named_thing_there():
    async def go(co, world, clock, presence):
        for ref in ("referent:wished", "referent:drawn", "referent:out"):
            world.add(ref)
            world.start(ref, "graph")
        put(world, said(about=["referent:wished"], domains=["memory"], prefer_refs=["referent:wished"]), said(about=["referent:drawn"], domains=["memory"]),
            said(about=["referent:out"], domains=["organ"]))
        for _ in range(4):
            await run(co, clock)
            clock.on(hours=25)
        got = [(w.start_ref, w.domain) for w in await all_work(co)]
        assert got[0] == ("referent:wished", "memory") and ("referent:drawn", "memory") in got and "referent:out" not in dict(got)
    play(go)


def test_a_wish_that_was_met_is_not_looked_up_again():
    async def go(co, world, clock, presence):
        a_line(world, 1)
        put(world, said(about=["want:other"], prefer_refs=["memory_episode:m0", "memory_episode:no-start"]))
        asked_for, real = [], co.store.opened_at

        async def opened_at(refs, since):
            asked_for.append(sorted(refs))
            return await real(refs, since)
        co.store.opened_at = opened_at
        await run(co, clock)
        clock.on(hours=25)
        await run(co, clock, 5)
        clock.on(hours=25)
        await run(co, clock, 5)
        assert asked_for == [["memory_episode:m0"]] * 2     # before the look, and once after it
    play(go)


def test_when_the_newer_records_can_not_be_read_what_was_ruled_out_stays_out():
    async def go(co, world, clock, presence):
        a_line(world, 1)

        async def broken(refs, since):
            raise TimeoutError
        world.named_at = broken
        put(world, said(avoid_refs=["memory_episode:m0"]))
        await run(co, clock, 2)
        assert await all_work(co) == [] and co.last_error is None
    play(go)


@pytest.mark.parametrize("by", ["prime", "juniper"])
def test_a_preferred_start_goes_first_once_and_its_chain_says_who_started_it(by):
    async def go(co, world, clock, presence):
        for n in range(3):
            world.add(f"memory_episode:{n}")
            world.start(f"memory_episode:{n}", "memory", at=NOW - timedelta(days=9 - n))
        put(world, said(about=["want:other"], prefer_refs=["memory_episode:2"], by=by))
        await run(co, clock, 2)
        first, second = await all_work(co)
        assert (first.start_ref, first.mode, first.asked_by) == ("memory_episode:2", "request", "agenda_direction:d1")
        assert second.start_ref == "memory_episode:0" and second.mode == "due"          # and then it is an ordinary start
        chains = {r["root_ref"]: r["started_by_prime"] for r in await co.store._do("SELECT root_ref, started_by_prime FROM work_chain")}
        assert chains == {"memory_episode:2": by == "prime", "memory_episode:0": False}
        clock.on(hours=30)
        await run(co, clock)
        assert (await all_work(co))[-1].asked_by is None
    play(go)


def test_a_preferred_start_that_can_not_be_read_is_not_tried_for_ever():
    async def go(co, world, clock, presence):
        world.add("memory_episode:bad", status="unavailable")
        world.start("memory_episode:bad", "memory")
        put(world, said(about=["want:other"], prefer_refs=["memory_episode:bad"]))
        for _ in range(4):
            await run(co, clock, 2)
            clock.on(hours=25)
        assert [w.asked_by for w in await all_work(co)].count("agenda_direction:d1") == 1
    play(go)


def test_a_preferred_thing_that_is_no_start_is_looked_at_from_the_threads_own_start_once(caplog):
    """Live 2026-12-24 (PR #5853): Prime's first direction preferred a project step. A step is not a start, so no look opened and nothing said
    so. Now the look starts from the thread's own start, goes to the step first, and carries the direction's id."""
    async def go(co, world, clock, presence):
        caplog.set_level("INFO")
        world.add("project:p1", "project_step:far")
        world.add("project_step:far")
        world.add("project_step:s1")
        world.start("project:p1", "intention")
        put(world, said(about=["project:p1", "work_chain:c9"], prefer_refs=["project_step:s1"]))
        await run(co, clock, 2)
        first = (await all_work(co))[0]
        assert (first.start_ref, first.mode, first.asked_by) == ("project:p1", "request", "agenda_direction:d1")
        assert "an answer says to look at project_step:s1 first" in first.why
        assert first.opened_refs[:2] == ["project:p1", "project_step:s1"]      # the preferred step, before the one the start is joined to
        assert co.health()["agenda"]["directions_no_look"] == {}
        # Opened by the look this answer opened: the only outcome that proves this path. It is told once, with the look.
        assert co.health()["agenda"]["directions_met"] == {"own_look": 1}
        assert caplog.text.count(f"direction_met direction=agenda_direction:d1 by=own_look work={first.work_id} boot={co._boot}") == 1
        assert (await co.report(hide=True))["direction_looks"] == {"looks": 1, "by_state": {"done": 1}, "findings": 0}
        for _ in range(3):
            clock.on(hours=25)
            co._direction_asked, co._opened = {}, {}        # as after a restart: what was read about the answer is gone
            await run(co, clock, 2)
        assert [w.asked_by for w in await all_work(co)].count("agenda_direction:d1") == 1
        assert co.health()["agenda"]["directions_no_look"] == {}
    play(go)


def test_a_preferred_thing_waits_for_the_threads_start_and_says_so_until_then(caplog):
    async def go(co, world, clock, presence):
        caplog.set_level("INFO")
        world.add("project:p1")
        world.add("project_step:s1")
        world.start("project:p1", "intention")
        await co._open_chain(ExplorationRequestV1(start_ref="project:p1", why="t"), NOW, root_kind="thing", domain="intention", mode="coverage")
        put(world, said(about=["project:p1"], prefer_refs=["project_step:s1"], at=clock()))
        await co.read_agenda()
        assert await co._preferred(clock()) is None
        assert co.health()["agenda"]["directions_no_look"] == {"thread_start_not_free": 1}
        assert "direction_no_look direction=agenda_direction:d1 why=thread_start_not_free" in caplog.text
        # The look in line is not this answer's. Once it has ended without opening the step, the answer's own look is made.
        await co.store._do("UPDATE exploration_work SET state = 'done', finished_at = %(t)s", {"t": NOW})
        clock.on(minutes=1)
        await run(co, clock)
        assert [w.asked_by for w in await all_work(co)] == [None, "agenda_direction:d1"]
    play(go)


def test_a_look_that_never_got_to_the_thing_says_so_and_is_not_made_again(caplog):
    """The answer's one look ended and the thing was not in it. No second look, also after a restart, and health says why."""
    async def go(co, world, clock, presence):
        caplog.set_level("INFO")
        world.add("project:p1")                     # project_step:s1 is no record: the step is asked for and not found
        world.start("project:p1", "intention")
        put(world, said(about=["project:p1"], prefer_refs=["project_step:s1"]))
        await run(co, clock, 2)
        assert [(w.asked_by, w.state) for w in await all_work(co)] == [("agenda_direction:d1", "done")]
        assert co.health()["agenda"]["directions_no_look"] == {"look_ended_without_it": 1}
        for _ in range(2):
            clock.on(hours=25)
            co._direction_asked, co._opened, co.direction_held = {}, {}, {}     # as after a restart: only the stored look says it was made
            await run(co, clock, 2)
        assert [w.asked_by for w in await all_work(co)].count("agenda_direction:d1") == 1
        assert co.health()["agenda"]["directions_no_look"] == {"look_ended_without_it": 1}
        assert caplog.text.count("direction_no_look direction=agenda_direction:d1 why=look_ended_without_it") == 3     # once a process
    play(go)


def test_a_thing_some_other_look_opened_since_the_answer_opens_no_look_and_is_told_as_another_looks(caplog):
    """Orion asked (PR #5874): a clean health after a deploy must not read as proof. This is the case where nothing of this path ran."""
    async def go(co, world, clock, presence):
        caplog.set_level("INFO")
        world.add("project:p1", "project_step:s1")
        world.add("project_step:s1")
        world.start("project:p1", "intention")
        put(world)                                  # no answer yet: an ordinary look from the start opens the step
        await run(co, clock, 2)
        [ordinary] = await all_work(co)
        assert ordinary.asked_by is None and "project_step:s1" in ordinary.opened_refs
        put(world, said(about=["project:p1"], prefer_refs=["project_step:s1"], at=NOW - timedelta(minutes=30)))
        clock.on(hours=25)
        await run(co, clock, 2)
        assert not [w for w in await all_work(co) if w.asked_by]
        assert co.health()["agenda"]["directions_met"] == {"another_look": 1} and co.health()["agenda"]["directions_no_look"] == {}
        assert co.health()["agenda"]["directions_named"] == 1      # the path ran and had one answer to look at: not "nothing to do"
        assert "direction_met direction=agenda_direction:d1 by=another_look work=-" in caplog.text
        assert (await co.report(hide=True))["direction_looks"]["looks"] == 0
    play(go)


@pytest.mark.parametrize("wish_by, aside_by, withdrawn", [("prime", "prime", True), ("prime", "juniper", True), ("juniper", "prime", False)])
def test_a_thread_that_was_set_aside_after_the_wish_gets_no_look(wish_by, aside_by, withdrawn):
    """Live 2026-12-24: Prime named a step at 08:45Z and set the same thread aside at 09:39Z. No look is spent on a thread that was set aside.
    Prime does not take back a wish of Juniper's."""
    async def go(co, world, clock, presence):
        world.add("project:p1")
        world.add("project_step:s1")
        world.start("project:p1", "intention")
        wish = said(action="keep", about=["project:p1"], prefer_refs=["project_step:s1"], at=NOW - timedelta(minutes=9), by=wish_by, thread_id="t1")
        aside = said(action="set_aside", about=["project:p1"], by=aside_by, thread_id="t1").model_copy(update={"direction_id": "d2"})
        put(world, wish, aside)
        await run(co, clock, 2)
        assert bool([w for w in await all_work(co) if w.asked_by]) is not withdrawn
        assert co.health()["agenda"]["directions_no_look"] == ({"set_aside_since": 1} if withdrawn else {})
    play(go)


def test_with_no_agenda_read_the_counts_are_not_known():
    async def go(co, world, clock, presence):
        world.agenda.update(raw=None, failed="the bus is down")
        await run(co, clock)
        got = co.health()["agenda"]
        assert (got["known"], got["directions_named"], got["directions_no_look"], got["directions_met"]) == (False, None, None, None)
        assert "bus is down" in got["error"]
    play(go)


def test_a_look_whose_start_can_not_be_read_says_the_look_failed():
    async def go(co, world, clock, presence):
        world.add("project:p1", status="failed")
        world.add("project_step:s1")
        world.start("project:p1", "intention")
        put(world, said(about=["project:p1"], prefer_refs=["project_step:s1"]))
        await run(co, clock, 2)
        assert [(w.asked_by, w.state) for w in await all_work(co)] == [("agenda_direction:d1", "failed")]
        assert co.health()["agenda"]["directions_no_look"] == {"look_failed": 1}
        assert (await co.report(hide=True))["direction_looks"]["by_state"] == {"failed": 1}
    play(go)


def test_an_answer_that_names_a_start_and_a_thing_gets_a_look_for_each():
    """The look from the preferred start carries the answer's id too. It is not taken for the look that goes to the thing."""
    async def go(co, world, clock, presence):
        world.add("project:p1")
        world.add("project_step:s1")
        world.add("want:charger")
        world.start("project:p1", "intention")
        world.start("want:charger", "intention")
        put(world, said(about=["project:p1"], prefer_refs=["want:charger", "project_step:s1"]))
        await run(co, clock, 4)
        mine = [w for w in await all_work(co) if w.asked_by == "agenda_direction:d1"]
        assert [w.start_ref for w in mine] == ["want:charger", "project:p1"]
        assert "project_step:s1" in mine[1].opened_refs and co.health()["agenda"]["directions_no_look"] == {}
        co._direction_asked, co._opened = {}, {}
        clock.on(hours=25)
        await run(co, clock, 3)
        assert len([w for w in await all_work(co) if w.asked_by == "agenda_direction:d1"]) == 2
    play(go)


def test_a_thing_the_look_from_a_preferred_start_went_to_is_met_by_the_answers_own_look():
    """Orion asked (PR #5874): an answer names its thread's start and a thing. The look goes from the start and takes the thing first. That
    is this answer's look, so the thing is met by it: no second look, and no day of thread_start_not_free."""
    async def go(co, world, clock, presence):
        world.add("project:p1")
        world.add("project_step:s1")
        world.start("project:p1", "intention")
        put(world, said(about=["project:p1"], prefer_refs=["project:p1", "project_step:s1"]))
        await run(co, clock, 3)
        [only] = [w for w in await all_work(co) if w.asked_by]
        assert only.start_ref == "project:p1" and "project_step:s1" in only.opened_refs
        got = co.health()["agenda"]
        assert (got["directions_named"], got["directions_met"], got["directions_no_look"]) == (1, {"own_look": 1}, {})
    play(go)


def test_an_older_answers_thing_that_a_newer_answers_look_opened_is_not_called_waiting():
    async def go(co, world, clock, presence):
        world.add("project:p1")
        world.add("project_step:s1")
        world.add("project_step:s2")
        world.start("project:p1", "intention")
        older = said(about=["project:p1"], prefer_refs=["project_step:s1"], at=NOW - timedelta(minutes=5))
        newer = said(about=["project:p1"], prefer_refs=["project_step:s2"]).model_copy(update={"direction_id": "d2"})
        put(world, older, newer)
        await run(co, clock, 3)
        [only] = [w for w in await all_work(co) if w.asked_by]
        assert only.asked_by == "agenda_direction:d2" and {"project_step:s1", "project_step:s2"} <= set(only.opened_refs)
        assert co.health()["agenda"]["directions_no_look"] == {}
        # The older answer's thing was opened, and not by a look of its own: counted apart, so it is not read as proof of its own look.
        assert co.health()["agenda"]["directions_met"] == {"own_look": 1, "another_look": 1}
    play(go)


@pytest.mark.parametrize("about, prefer, kw, why", [
    (["want:nowhere"], ["project_step:s1"], {}, "no_thread_start"),
    (["want:nowhere"], ["nonsense:x"], {}, "not_openable"),
    # promise:abc is the record act:abc. A look stores what it opened as act:abc, so the wish would be asked for and never found.
    (["project:p1"], ["promise:abc"], {}, "not_openable"),
    (["project:p1"], ["project_step:s1"], {"avoid_refs": ["project:p1"]}, "ruled_out"),
])
def test_a_direction_that_opens_no_look_says_why(about, prefer, kw, why, caplog):
    async def go(co, world, clock, presence):
        caplog.set_level("INFO")
        world.add("project:p1")
        world.add("project_step:s1")
        world.start("project:p1", "intention")
        put(world, said(action="keep", about=about, prefer_refs=prefer, **kw))
        await run(co, clock, 3)
        assert not [w for w in await all_work(co) if w.asked_by]
        assert co.health()["agenda"]["directions_no_look"] == {why: 1}
        assert caplog.text.count(f"direction_no_look direction=agenda_direction:d1 why={why} boot={co._boot}") == 1    # once, not on every pass
        assert (await co.report(hide=True))["direction_looks"] == {"looks": 0, "by_state": {}, "findings": 0}
    play(go)


# --- looks Prime asks for --------------------------------------------------------------------------------------------------------


async def the_page(co):
    return await agenda_page.findings_page(Readers(co.store.pool, role=None), NOW - 24 * H, 200)


def test_a_look_prime_asked_for_goes_first_and_its_name_goes_with_what_it_finds():
    async def go(co, world, clock, presence):
        world.add("memory_episode:a", "memory_episode:b", "memory_episode:x", at=NOW - timedelta(days=9))
        world.add("memory_episode:b", "memory_episode:c", at=NOW)
        world.add("memory_episode:c", at=NOW - timedelta(days=40))
        world.add("memory_episode:old")
        world.start("memory_episode:old", "memory")
        await co._open_chain(ExplorationRequestV1(start_ref="memory_episode:old", why="t"), NOW - H, root_kind="thing", domain="memory", mode="coverage")
        look = asked(start="memory_episode:a", avoid_refs=["memory_episode:x"])
        put(world, looks=[look])
        co.s = co.s.model_copy(update={"db_seconds_per_day": 30.0})
        await co.store._do("UPDATE exploration_work SET db_seconds = 30")
        assert await co.one_pass() == 0                                 # no time left: admitted all the same, so Prime hears of it
        assert [(k.state, k.request_id) for k in (await the_page(co)).looks] == [("admitted", "r1")]
        co.s = co.s.model_copy(update={"db_seconds_per_day": 86400.0})
        await run(co, clock, 3)
        work = {w.start_ref: w for w in await all_work(co)}
        assert world.read[:3] == ["memory_episode:a", "memory_episode:b", "memory_episode:c"] and "memory_episode:x" not in world.read
        assert work["memory_episode:a"].asked_by == "prime_request:r1" and work["memory_episode:a"].why == "the dock, please"
        assert [w.start_ref for w in await all_work(co)].count("memory_episode:a") == 1     # asked for once, however often it is read
        got = await the_page(co)
        f, = got.findings
        assert (f.request_id, f.started_by_prime, f.chain_closed) == ("r1", True, True) and rules.no_support(f) == "started_by_prime"
        (end,) = got.looks
        assert (end.state, end.chain_id) == ("done", f.chain_id)
        # And the agenda takes it as it is: the look has ended, and the answer joins though nothing else is held.
        agenda = rules.new_agenda(NOW).model_copy(update={"looks": [look]})
        agenda = rules.admit(rules.hear_looks(agenda, got.looks, clock()), got.findings, held=(), now=clock())
        assert agenda.looks[0].state == "done" and [i.request_id for i in agenda.items] == ["r1"]
    play(go)


def test_a_look_prime_asked_for_goes_before_one_that_was_cut_and_is_older():
    async def go(co, world, clock, presence):
        for ref in ("memory_episode:cut", "memory_episode:a"):
            world.add(ref)
        cut = await co._open_chain(ExplorationRequestV1(start_ref="memory_episode:cut", why="t"), NOW - H, root_kind="thing", domain="memory", mode="request")
        await co.store._do("UPDATE exploration_work SET started_at = %(t)s WHERE work_id = %(w)s", {"t": NOW - H, "w": cut.work_id})
        put(world, looks=[asked(start="memory_episode:a")])
        await run(co, clock, 2)
        assert world.read == ["memory_episode:a", "memory_episode:cut"]
    play(go)


def test_a_look_that_can_not_be_made_is_refused_with_the_reason_and_asked_once():
    async def go(co, world, clock, presence):
        a_line(world, 1)
        put(world, looks=[asked("r0")])
        await run(co, clock)
        put(world, said("stop", about=["prime_request:r3"], reason="not now"),
            looks=[asked("r1"), asked("r2", "hub_browse:x"), asked("r3", "want:s"), asked("r4", "want:late", due_at=NOW), asked("r5", "want:w", state="expired")])
        await run(co, clock, 3)
        assert [(k.request_id, k.state, (k.reason or "-").split(":")[0]) for k in (await the_page(co)).looks] == [
            ("r0", "done", "-"), ("r1", "refused", "repeat"), ("r2", "refused", "an explorer can not open such a record"), ("r3", "refused", "stopped before it began")]
    play(go)


def test_a_look_that_can_not_be_stored_holds_up_no_other_and_a_nul_is_left_out():
    async def go(co, world, clock, presence):
        for ref in ("memory_episode:a", "memory_episode:b"):
            world.add(ref)
        real = co.store.add_work

        async def add_work(work, chain=None):
            if work.asked_by == "prime_request:bad":
                raise ValueError("no")
            await real(work, chain)
        co.store.add_work = add_work
        written_out = chr(92) + "u0000"         # the six characters, which are not a NUL
        put(world, looks=[asked("bad", "memory_episode:b"), asked("r1", "memory_episode:a", why="the" + chr(0) + " dock " + written_out)])
        await run(co, clock)
        w, = await all_work(co)
        assert (w.asked_by, w.state, w.why) == ("prime_request:r1", "done", "the dock " + written_out)
        assert co.health()["asked_look_error"] == "bad: ValueError: no"
    play(go)


def a_web(world):
    world.add("want:s", "memory_episode:b", "memory_episode:c", "memory_episode:d")
    for r in "bcd":
        world.add(f"memory_episode:{r}")
    world.start("want:s", "intention")


def test_a_look_asked_for_right_after_the_same_look_is_made_and_goes_another_way():
    async def go(co, world, clock, presence):
        a_web(world)
        await run(co, clock)
        first, = await all_work(co)
        went = [s.ref for s in first.steps_json][1]
        put(world, looks=[asked(start="want:s", domain="intention", avoid_refs=[went])])
        await run(co, clock)
        _, second = await all_work(co)
        assert (second.start_ref, second.state, second.asked_by) == (first.start_ref, "done", "prime_request:r1") and first.mode == "due"
        assert second.steps_json[1].ref != went and went not in second.opened_refs
        # Asked for again within the day: a repeat. A day after it: not.
        put(world, looks=[asked("r2", "want:s")])
        await run(co, clock)
        assert (await all_work(co))[-1].reason == "repeat: a look from the same start was asked for within 24 h"
        clock.on(hours=24)
        put(world, looks=[asked("r3", "want:s")])
        await run(co, clock)
        assert [w.state for w in await all_work(co) if w.asked_by == "prime_request:r3"] == ["done"]
    play(go)


def test_of_two_looks_asked_for_at_once_from_one_start_the_second_is_a_repeat():
    async def go(co, world, clock, presence):
        a_web(world)
        put(world, looks=[asked("r1", "want:s"), asked("r2", "want:s")])
        await run(co, clock)
        assert {k.request_id: k.state for k in (await the_page(co)).looks} == {"r1": "done", "r2": "refused"}
    play(go)


@pytest.mark.parametrize("state", ["admitted", "running"])
def test_an_asked_for_look_waits_for_the_one_from_the_same_start_and_is_then_made(state):
    async def go(co, world, clock, presence):
        a_web(world)
        # Older than the window: it waits or runs all the same.
        old = await co._open_chain(ExplorationRequestV1(start_ref="want:s", why="t"), NOW - 30 * H, root_kind="thing", domain="intention", mode="coverage")
        await co.store._do("UPDATE exploration_work SET state = %(s)s", {"s": state})
        put(world, said(about=["want:other"], prefer_refs=["want:s"]), looks=[asked("r1", "want:s")])
        await co.read_agenda()
        for _ in range(2):
            await co._take_asked_looks(clock())
            assert await co._preferred(clock()) is None
        assert [w.work_id for w in await all_work(co)] == [old.work_id] and co.health()["asked_looks_waiting"] == 1
        assert (await the_page(co)).looks == []                     # nothing to report: on the agenda it is still asked for
        await co.store._do("UPDATE exploration_work SET state = 'done', finished_at = %(t)s", {"t": NOW})
        assert await co._preferred(clock()) is None                 # what Prime asked for goes before the wish
        await co._take_asked_looks(clock())
        assert [(w.asked_by, w.state) for w in await all_work(co)][1:] == [("prime_request:r1", "admitted")]
        assert co.health()["asked_looks_waiting"] == 0
    play(go)


def test_a_wish_goes_before_the_repeat_rule_once_and_the_wish_is_itself_asked_for():
    async def go(co, world, clock, presence):
        a_web(world)
        await run(co, clock)
        put(world, said(about=["want:other"], prefer_refs=["want:s"], at=clock()))
        clock.on(minutes=1)
        await run(co, clock, 3)
        assert [w.asked_by for w in await all_work(co)] == [None, "agenda_direction:d1"]
        put(world, looks=[asked("r1", "want:s")])
        await run(co, clock)
        assert [(w.asked_by, w.state) for w in await all_work(co)][2:] == [("prime_request:r1", "refused")]
    play(go)


def test_a_wish_waits_for_a_look_in_line_and_a_second_wish_within_the_day_waits_without_a_row():
    async def go(co, world, clock, presence):
        a_web(world)
        await co._open_chain(ExplorationRequestV1(start_ref="want:s", why="t"), NOW, root_kind="thing", domain="intention", mode="coverage")
        put(world, said(about=["want:other"], prefer_refs=["want:s"], at=clock()))
        await co.read_agenda()
        assert await co._preferred(clock()) is None
        await co.store._do("UPDATE exploration_work SET state = 'done', finished_at = %(t)s", {"t": NOW})
        clock.on(minutes=1)
        await run(co, clock)
        assert [w.asked_by for w in await all_work(co)] == [None, "agenda_direction:d1"]
        put(world, said(about=["want:other"], prefer_refs=["want:s"], at=clock()))     # said again
        clock.on(minutes=1)
        await run(co, clock, 3)
        assert len(await all_work(co)) == 2
        clock.on(hours=24)
        await run(co, clock)
        assert [w.asked_by for w in await all_work(co)][2:3] == ["agenda_direction:d1"]
    play(go)


def test_an_automatic_look_is_still_a_repeat_after_any_look_from_that_start():
    async def go(co, world, clock, presence):
        a_web(world)
        put(world, looks=[asked("r1", "want:s")])
        await run(co, clock)
        ask = ExplorationRequestV1(start_ref="want:s", why="t")
        for asked_by in (None, "finding:f"):
            assert await co._open_chain(ask, clock(), root_kind="thing", domain="intention", mode="request", asked_by=asked_by) is None
        assert (await all_work(co))[-1].reason == "repeat: the same start was looked at or is in line within 24 h"
        before = len(await all_work(co))
        await run(co, clock, 2)
        assert len(await all_work(co)) == before            # and it is not drawn
    play(go)


def test_a_look_prime_stopped_in_line_ends_before_it_reads_anything():
    async def go(co, world, clock, presence):
        a_line(world, 2)
        put(world, looks=[asked()])
        await co.read_agenda()
        await co._take_asked_looks(clock())
        put(world, said("stop", about=["prime_request:r1"], reason="never mind"), looks=[asked(state="admitted")])
        await run(co, clock)
        w = (await all_work(co))[0]
        assert (w.state, w.reason, world.read) == ("stopped", "never mind", [])
        assert (await the_page(co)).looks[0].reason == "stopped: never mind"
    play(go)


# --- a finding that was set aside ------------------------------------------------------------------------------------------------


def test_a_set_aside_finding_stops_counting_and_stays_so_when_the_agenda_has_forgotten():
    async def go(co, world, clock, presence):
        world.add("memory_episode:a", "memory_episode:b", at=NOW - timedelta(days=9))
        world.add("memory_episode:b", "memory_episode:c", at=NOW)
        world.add("memory_episode:c", "memory_episode:d", at=NOW - timedelta(days=40))
        world.add("memory_episode:d", at=NOW - timedelta(days=39))
        world.start("memory_episode:a", "memory")
        await run(co, clock)
        one, = await co.store.findings(NOW - H)
        refs = ["memory_episode:a", "memory_episode:b", "memory_episode:c", "memory_episode:d"]
        assert await co.store.visits(refs) == dict.fromkeys(refs, 1)
        rests_on = set(one.evidence_refs)
        assert 2 < len(rests_on) <= 4
        put(world, said("set_aside", reason="r", finding_ids=[one.finding_id, "gone"]))
        await run(co, clock)
        want = {r: 1 for r in refs if r not in rests_on}
        assert await co.store.visits(refs) == want
        put(world)                                                      # the agenda forgets
        await run(co, clock)
        assert await co.store.visits(refs) == want
        work = (await all_work(co))[0]
        assert work.result_json["set_aside"] == [one.finding_id] and work.result_json["findings"] == [one.finding_id]
        assert await co.store.set_aside([one.finding_id]) == 0          # once
        # Another finding of the same look that still stands, on one of the same records: that one counts again.
        await co.store.add_finding(one.model_copy(update={"finding_id": "stands", "evidence_refs": ["memory_episode:a"]}))
        assert await co.store.visits(refs) == {**want, "memory_episode:a": 1}
        assert await co.store.visited(NOW - H)      # it was there all the same: the place is still held down
    play(go)


def test_a_finding_set_aside_while_its_look_still_runs_is_marked_when_it_has_ended():
    async def go(co, world, clock, presence):
        a_line(world, 3)
        await run(co, clock)
        f, = await co.store.findings(NOW - H)
        await co.store._do("UPDATE exploration_work SET state = 'running'")
        assert await co.store.set_aside([f.finding_id]) == 0
        await co.store._do("UPDATE exploration_work SET state = 'done'")
        assert await co.store.set_aside([f.finding_id]) == 1
    play(go)


# --- the whole loop --------------------------------------------------------------------------------------------------------------


def test_a_find_a_thread_an_answer_and_a_next_look_that_differs_from_the_same_look_without_it(db):
    """The real coordinator, the real route code and the real agenda. Only Prime's answer is written here."""
    charger, dock, talk, note, other = "referent:charger", "referent:dock", "memory_episode:talk", "memory_episode:note", "memory_episode:z"

    async def go(co, world, clock, presence):
        world.add("want:car", charger, dock)
        world.add(charger, talk, note)
        world.add(talk, charger, at=NOW - timedelta(days=3))
        world.add(note, charger, at=NOW)
        world.add(dock, other)
        world.add(other)
        world.start("want:car", "intention")
        await run(co, clock)
        agenda = rules.admit(rules.new_agenda(NOW), (await the_page(co)).findings, held={charger}, now=clock())
        thread, = agenda.threads
        assert agenda.items[0].start_ref == "want:car" and charger in thread.core_refs
        first = [s.ref for s in (await all_work(co))[0].steps_json]
        assert first[:2] == ["want:car", charger]
        answered, refused = rules.answer(agenda, [AgendaAnswerV1(action="set_aside", thread_id=thread.thread_id, reason="this is the dock", at=clock(),
                                                                 by="prime", prefer_refs=[dock], avoid_refs=[charger])],
                                         shown_threads=[thread.thread_id], shown_items=[i.item_id for i in agenda.items], now=clock())
        assert refused == []
        nexts = {}
        saved = await co.store._do("SELECT work_id FROM exploration_work")
        for name, value in (("without", agenda), ("with", answered)):
            await co.store._do("DELETE FROM exploration_work WHERE NOT (work_id = ANY(%(w)s))", {"w": [r["work_id"] for r in saved]})
            await co.store._do("DELETE FROM exploration_finding WHERE NOT (work_id = ANY(%(w)s))", {"w": [r["work_id"] for r in saved]})
            world.agenda.update(raw=value.model_dump_json())
            co.agenda, co._starts_at = type(co.agenda)(), None
            clock.on(hours=25)
            await run(co, clock)
            w = (await all_work(co))[-1]
            assert w.start_ref == "want:car"
            nexts[name] = [s.ref for s in w.steps_json]
        assert nexts["without"][1] == charger and nexts["with"][1] == dock and charger not in nexts["with"]
    play(go)

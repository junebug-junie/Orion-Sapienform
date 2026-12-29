"""memory.thread_night, with real LangGraph waits and checkpoints, the fake GPU pool of test_admitted_graph and an invented day."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parents[1]), str(Path(__file__).parent)]

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from test_admitted_graph import CFG, World
from thread_night_world import BREAD, DAY, DOG, END, MISSED, MORNING, MOVES, NIGHT, NOTHING, TURNS, Memory, Model, graph, initial
from app.admission_runtime import WORK_NODES, AdmissionRuntime
from app.admitted_graph import HoldLost
from app.thread_night_graph import finish_detail, night_row, time_is_up
from orion.memory.threads.checks import Turn
from orion.memory.threads.tests.helpers import move, thread, tid
from orion.schemas.chat_thread_night import THREAD_NIGHT_WORKFLOW
from orion.schemas.durable_run import DurableRunRequestV1


def go(*answers, memory=None, minutes=0, granted=True, deadline=None, **brief):
    """One whole night. Gives the pool, the memory, the model and the last state."""
    async def run():
        pool, model, mem, saver = World(), Model(*answers), memory or Memory(), InMemorySaver()
        pool.now = NIGHT + timedelta(minutes=minutes)
        if granted:
            pool.grant()
        g = graph(pool, saver, mem, model)
        first = initial(**brief)
        if deadline:
            first["admission"]["deadline_at"] = deadline.isoformat()
        state = await g.ainvoke(first, CFG)
        for _ in range(12):
            if not (await g.aget_state(CFG)).next:
                break
            pool.now += timedelta(minutes=5)
            pool.grant()
            state = await g.ainvoke(Command(resume={}), CFG)
        return pool, mem, model, state
    return asyncio.run(run())


def test_a_night_adds_what_was_missed_tells_what_was_touched_and_writes_one_row():
    pool, mem, model, state = go(MISSED, BREAD, DOG)
    [saved] = mem.saved
    assert state["status"] == "completed" and [p for p, _, _ in model.asked] == ["chat_thread_second_look", "chat_thread_tell", "chat_thread_tell"]
    assert [(m.quote, m.made_by) for m in saved["moves"]] == [("The bread was late.", "night")] and "The bread was late." in model.asked[1][1]      # told with what was just added
    assert [(t.thread_id, t.version, t.why_now, t.created_at) for t in saved["tellings"]] == [(tid("bread"), 1, "first", NIGHT), (tid("dog"), 1, "first", NIGHT)]
    night = saved["night"]
    assert (night.day, night.outcome, night.turns_read, night.moves_added, night.told, night.untold, night.model) == (DAY, "done", 2, 1, 2, 0, "local-model")
    assert saved["seen_through_seq"] == 2 and pool.releases == ["save"]
    assert model.asked[0][2].llm_route == "memory_distill" and model.asked[0][2].timeout_sec == 90


def test_nothing_said_and_nothing_due_takes_no_gpu_and_still_writes_its_row():
    pool, mem, model, state = go(memory=Memory(turns=[], threads=[], moves=[]), granted=False)
    assert state["status"] == "completed" and pool.requests == [] and mem.saved[0]["night"].outcome == "done" and model.asked == []


def test_a_restart_goes_on_from_the_last_answer():
    async def run():
        pool, saver, mem = World(), InMemorySaver(), Memory()
        pool.now = NIGHT
        pool.grant()

        class Dies(BaseException):
            pass

        first = Model(MISSED, Dies())
        with pytest.raises(Dies):
            await graph(pool, saver, mem, first).ainvoke(initial(), CFG)
        second = Model(BREAD, DOG)
        state = await graph(pool, saver, mem, second).ainvoke(None, CFG)
        kept = (await graph(pool, saver, mem, second).aget_state(CFG)).values
        assert state["status"] == "completed" and [p for p, _, _ in second.asked] == ["chat_thread_tell"] * 2 and mem.saved[0]["night"].moves_added == 1
        assert "HOW I TOLD" not in json.dumps(kept, default=str) and "raw" not in kept["looks"][0]
    asyncio.run(run())


def test_a_call_that_fails_is_tried_again_and_then_counted():
    down = RuntimeError("gateway_error")
    pool, mem, model, _ = go(NOTHING, down, BREAD, DOG)
    assert mem.saved[0]["night"].told == 2 and mem.saved[0]["night"].outcome == "done"
    pool, mem, model, state = go(NOTHING, down, down, down, down, DOG)
    night = mem.saved[0]["night"]
    assert (night.outcome, night.told, night.untold, state["status"]) == ("partly_read", 1, 1, "completed")
    assert [d.offered for d in night.refused if d.reason.startswith("not_told:not_read")] == [{"thread_id": str(tid("bread"))}]


def test_a_day_that_could_not_be_read_is_a_failed_night():
    down = RuntimeError("gateway_error")
    _, mem, _, state = go(down, down, down, down, BREAD, DOG)
    assert (mem.saved[0]["night"].outcome, mem.saved[0]["night"].turns_skipped, state["status"]) == ("failed", 2, "failed")


def test_an_answer_nobody_can_read_is_not_asked_for_again():
    _, mem, model, _ = go(NOTHING, RuntimeError("answer_cut_at_max_tokens:1800"), "not json", )
    night = mem.saved[0]["night"]
    assert len(model.asked) == 3 and (night.told, night.untold, night.outcome) == (0, 2, "partly_read")


def test_a_refused_telling_waits_and_the_night_is_still_done():
    _, mem, _, _ = go(NOTHING, {**BREAD, "story": []}, DOG)
    night = mem.saved[0]["night"]
    assert (night.outcome, night.told, night.untold) == ("done", 1, 1) and any(d.reason == "not_told:no_story" for d in night.refused)


def test_a_night_with_no_call_by_its_end_says_not_run_and_one_by_hand_has_no_end():
    late = int((END - NIGHT).total_seconds() // 60) + 1
    pool, mem, model, state = go(minutes=late)
    assert (mem.saved[0]["night"].outcome, state["status"], model.asked) == ("not_run", "failed", []) and "not_started_by" in mem.saved[0]["night"].refused[0].reason
    assert pool.releases == ["out_of_time"]
    _, mem, _, state = go(NOTHING, BREAD, DOG, minutes=late, start_by=None)
    assert (mem.saved[0]["night"].outcome, state["status"]) == ("done", "completed")


def test_a_refused_seat_leaves_a_row():
    async def run():
        pool, mem = World(), Memory()
        pool.now, pool.pool_status = NIGHT, "refused"
        g = graph(pool, InMemorySaver(), mem, Model())
        pool.register = _refused(pool)
        g = graph(pool, InMemorySaver(), mem, Model())
        return mem, await g.ainvoke(initial(), CFG)

    def _refused(pool):
        async def register(state):
            return {"status": "waiting_resource", "hold": {"request_id": "r", "lease_id": "hold-1"}, "hold_seq": 1}
        return register

    mem, state = asyncio.run(run())
    assert state["status"] == "failed" and mem.saved[0]["night"].outcome == "not_run" and "gpu_pool_unavailable" in mem.saved[0]["night"].refused[0].reason


def test_no_more_work_than_the_night_has_time_for():
    async def run():
        pool, mem = World(), Memory()
        pool.now = NIGHT
        pool.grant()

        class Slow(Model):
            async def __call__(self, *a, **kw):
                pool.now += timedelta(minutes=20)
                return await super().__call__(*a, **kw)

        await graph(pool, InMemorySaver(), mem, Slow(NOTHING, BREAD, DOG)).ainvoke(initial(), CFG)
        return mem.saved[0]["night"]
    night = asyncio.run(run())
    assert (night.told, night.waiting, night.untold) == (1, 1, 0)


def test_a_night_that_loses_its_seat_saves_what_it_has_when_its_time_is_over():
    async def run():
        pool, mem = World(), Memory()
        pool.now = NIGHT
        pool.grant()

        class Taken(Model):
            async def __call__(self, *a, **kw):
                got = await super().__call__(*a, **kw)
                if len(self.asked) == 2:
                    pool.pool_status = "queued"      # after the first telling the seat is gone, and none is given again
                return got

        async def execute(state, node):
            if pool.pool_status != "granted":
                raise HoldLost("gpu_hold_requeued:urgent")
            return await node(state)

        pool.execute = execute
        g = graph(pool, InMemorySaver(), mem, Taken(NOTHING, BREAD, DOG))
        await g.ainvoke(initial(), CFG)
        assert (await g.aget_state(CFG)).next == ("resource_wait",) and mem.saved == []
        values = (await g.aget_state(CFG)).values
        assert time_is_up(values, NIGHT + timedelta(minutes=29)) is None and time_is_up(values, NIGHT + timedelta(minutes=31))
        driver = SimpleNamespace(now=lambda: pool.now, settings=SimpleNamespace(retry_max_sec=900), _guessing=lambda *a: False)
        pool.now += timedelta(minutes=31)
        assert AdmissionRuntime._carry_past_deadline(driver, THREAD_NIGHT_WORKFLOW, values)
        deadline = {**values, "admission": {"deadline_at": pool.now.isoformat()}}
        assert AdmissionRuntime._driver_deadline(driver, THREAD_NIGHT_WORKFLOW, deadline) > pool.now
        state = await g.ainvoke(Command(resume={}), CFG)
        return mem.saved[0], state, (await g.aget_state(CFG)).next

    saved, state, left = asyncio.run(run())
    assert (saved["night"].told, saved["night"].waiting, state["status"], left) == (1, 1, "completed", ()) and [t.thread_id for t in saved["tellings"]] == [tid("bread")]
    assert saved["night"].outcome == "partly_read" and "the_night_ran_out_of_time" in [d.reason for d in saved["night"].refused]


def test_a_night_that_ended_before_it_told_anything_is_not_done():
    """A day with no chat and two threads due: the row says that the night did not get through, and why."""
    waiting = {**initial(), "turn_ids": [], "pieces": 0, "looks": [], "chosen": True, "queue": [{"thread_id": str(tid(n))} for n in ("bread", "dog")], "told": [], "status": "running",
               "last_error": "RuntimeError: the gateway is gone"}
    night = night_row(waiting, NIGHT)
    assert (night.outcome, night.told, night.waiting, [d.reason for d in night.refused]) == ("failed", 0, 2, ["RuntimeError: the gateway is gone"])
    assert night_row({**waiting, "queue": []}, NIGHT).outcome == "done"


def test_a_night_that_stops_early_still_counts_what_waits():
    late = int((END - NIGHT).total_seconds() // 60) + 1
    _, mem, _, _ = go(minutes=late)
    assert mem.saved[0]["night"].waiting == 2


def test_messages_that_are_too_long_or_gone_are_said_and_not_called_a_failure():
    _, mem, model, state = go(memory=Memory([Turn("a", "word " * 5000, "", MORNING)], [], []))
    assert (mem.saved[0]["night"].outcome, mem.saved[0]["night"].turns_skipped, state["status"], model.asked) == ("partly_read", 1, "completed", [])

    class Vanishing(Memory):
        def deps(self, model):
            made = super().deps(model)

            async def gone(ids):
                return []

            return replace(made, turns=gone)

    _, mem, model, _ = go(memory=Vanishing())
    assert mem.saved[0]["night"].outcome in ("failed", "partly_read") and "messages_gone" in str(mem.saved[0]["night"].refused) and model.asked == []


def test_twelve_a_night_and_the_rest_wait():
    threads = [thread(f"s{n}", when=MORNING) for n in range(15)]
    moves = [move("opens", f"s{n}", MORNING, "a", f"subject {n}", seq=n + 1) for n in range(15)]
    turns = [Turn("a", " ".join(m.quote for m in moves), "", MORNING)]
    _, mem, _, _ = go(NOTHING, *[DOG] * 12, memory=Memory(turns, threads, moves))
    assert (mem.saved[0]["night"].told, mem.saved[0]["night"].waiting) == (12, 3)


def test_a_thread_whose_messages_are_gone_is_never_told_from_nothing():
    _, mem, model, _ = go(NOTHING, memory=Memory(turns=[TURNS[1]], moves=[MOVES[0]]))
    assert [d.reason for d in mem.saved[0]["night"].refused] == ["not_told:no_messages"] and len(model.asked) == 1


def test_the_finish_line_holds_counts_and_no_words():
    _, _, _, state = go(MISSED, BREAD, DOG)
    line = finish_detail(state)
    assert line["told"] == 2 and line["day"] == "2026-03-02" and not any(w in json.dumps(line).lower() for w in ("oven", "bread", "title", "dog"))


def test_the_contract():
    assert WORK_NODES[THREAD_NIGHT_WORKFLOW] == {"look", "tell"}
    good = {"run_id": "thread-night-x", "workflow": THREAD_NIGHT_WORKFLOW, "correlation_id": "c", "brief": initial()["brief"], "admission": {"resource": "llm.route.memory_distill", "preferred_lane": "memory_distill"}}
    assert type(DurableRunRequestV1.model_validate(good).brief).__name__ == "ThreadNightBriefV1"
    for bad in ({**good, "admission": None}, {**good, "workflow": "dream.day"}):
        with pytest.raises(ValueError):
            DurableRunRequestV1.model_validate(bad)


def test_the_night_gives_its_seat_to_a_chat_turn_and_goes_on_after_it():
    pool, mem, model, state = go(NOTHING, BREAD, DOG, memory=Memory(chat=[False, True, True, True, False]))
    assert pool.releases == ["gave_way_to_chat", "save"] and len(pool.requests) == 2      # nothing is asked for while the turn is open
    assert state["status"] == "completed" and [p for p, _, _ in model.asked] == ["chat_thread_second_look", "chat_thread_tell", "chat_thread_tell"]
    assert mem.saved[0]["night"].outcome == "done" and mem.saved[0]["night"].told == 2
    assert finish_detail(state)["gave_way_sec"] == 900 and finish_detail(state)["calls"] == 3      # three waits of five minutes in this test


def test_time_given_to_a_chat_turn_is_not_the_nights_own():
    _, mem, _, state = go(NOTHING, BREAD, DOG, memory=Memory(chat=[False] + [True] * 4 + [False]), work_sec=600)
    assert (mem.saved[0]["night"].outcome, mem.saved[0]["night"].told, finish_detail(state)["gave_way_sec"]) == ("done", 2, 1200)


def test_a_chat_that_goes_on_past_the_nights_end_leaves_a_row_with_what_was_read():
    pool, mem, model, state = go(NOTHING, memory=Memory(chat=[False] + [True] * 40), minutes=0, deadline=NIGHT + timedelta(minutes=30))
    night = mem.saved[0]["night"]
    assert (night.outcome, night.turns_read, night.told, night.waiting) == ("partly_read", 2, 0, 2) and len(model.asked) == 1
    assert any(d.reason == "workflow_deadline" for d in night.refused)


def test_a_chat_from_before_the_first_call_to_the_end_of_the_hours_is_not_run():
    _, mem, model, _ = go(memory=Memory(chat=[True] * 60), start_by=(NIGHT + timedelta(minutes=30)).isoformat())
    assert (mem.saved[0]["night"].outcome, model.asked) == ("not_run", []) and "not_started_by" in mem.saved[0]["night"].refused[0].reason


def test_the_time_given_away_is_counted_once_and_also_when_the_night_ends_in_it():
    _, mem, _, state = go(NOTHING, memory=Memory(chat=[False] + [True] * 40), minutes=0, deadline=NIGHT + timedelta(minutes=30))
    assert finish_detail(state)["gave_way_sec"] > 1500 and state["gave_way_since"] is None


def test_waiting_to_get_the_seat_back_after_a_chat_is_not_the_nights_own_time():
    """A chat of a few minutes, and then something else holds the seat for longer than the night may work."""
    async def run():
        from langgraph.checkpoint.memory import InMemorySaver

        pool, model, mem, saver = World(), Model(NOTHING, BREAD, DOG), Memory(chat=[False, True, False]), InMemorySaver()
        pool.now = NIGHT
        pool.grant()
        g = graph(pool, saver, mem, model)
        await g.ainvoke(initial(work_sec=600), CFG)
        for minutes in (5, 25, 5):
            pool.now += timedelta(minutes=minutes)
            if minutes == 5 and pool.now > NIGHT + timedelta(minutes=20):
                pool.grant()
            state = await g.ainvoke(Command(resume={}), CFG)
        return mem, state
    mem, state = asyncio.run(run())
    assert (mem.saved[0]["night"].outcome, mem.saved[0]["night"].told, finish_detail(state)["gave_way_sec"]) == ("done", 2, 2100)


def test_after_a_failed_call_no_seat_is_asked_for_while_a_chat_is_open():
    pool, mem, _, state = go(RuntimeError("away"), NOTHING, BREAD, DOG, memory=Memory(chat=[False, True, True, False]))
    assert pool.releases == ["attempt_failed", "save"] and len(pool.requests) == 2
    assert mem.saved[0]["night"].outcome == "done" and finish_detail(state)["gave_way_sec"] > 0


def test_when_it_cannot_see_whether_a_chat_is_open_the_night_goes_on():
    _, mem, _, _ = go(NOTHING, BREAD, DOG, memory=Memory(chat=[RuntimeError("away")] * 3))
    assert mem.saved[0]["night"].outcome == "done"

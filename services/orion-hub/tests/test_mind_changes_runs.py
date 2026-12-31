"""Hub's curiosity runs and the last known words: off, the runs do what they did; on, each run is compared at its start and its end."""
from __future__ import annotations

import asyncio
import re
import time

import pytest

from orion.curiosity.journal import INVESTIGATION_TAG
from orion.curiosity.self_inquiry import SELF_INQUIRY_TAG
from scripts.mind_changes import OpenTurns
from test_curiosity_investigation import _FakeBus, _FakeReader, _graph_loop
from test_curiosity_spend_log import _request


class Desk:
    def __init__(self, broken=False):
        self.turns, self.compared, self.broken, self.hours = OpenTurns(), [], broken, 0

    async def compare(self, why):
        self.compared.append((why, sorted(t.run_id for t in self.turns.all() if t.ended_at is None)))
        if self.broken:
            raise RuntimeError("store away")

    async def hourly(self):
        self.hours += 1
        if self.broken:
            raise RuntimeError("store away")


def test_off_no_run_reads_one_thing_more():
    """The same queries, the same prompt: with no desk nothing of part 6d runs."""
    seen = []
    for desk in (None, Desk()):
        reader = _FakeReader()
        loop = _graph_loop(_FakeBus(), reader=reader, mind_changes=desk)
        asyncio.run(loop.tick())
        run_id = next(iter(re.findall(r"run_id = '([0-9a-f]{12})'", " ".join(reader.queries))))
        seen.append([text.replace(run_id, "RUN") for text in (*reader.queries, loop.seen_prompt)])
    assert seen[0] == seen[1], "a desk reads through its own reader, so the run's own reads and prompt stay as they were"
    assert _graph_loop(_FakeBus()).mind_changes is None and _graph_loop(_FakeBus()).mind_changes_in_story is False


@pytest.mark.parametrize("tag, times", [(INVESTIGATION_TAG, 2), (SELF_INQUIRY_TAG, 2), ("some_other_line", 0)])
def test_a_curiosity_turn_is_compared_at_both_ends_while_it_counts_as_open(tag, times):
    desk = Desk()
    loop = _graph_loop(_FakeBus(), mind_changes=desk)
    result = asyncio.run(loop._turn_result_for(_request("d1b2c3d4e5f6", source_tag=tag), hold_lock=False))
    assert result.ok and desk.compared == [("run_start", ["d1b2c3d4e5f6"]), ("run_end", ["d1b2c3d4e5f6"])][:times]
    assert all(t.ended_at for t in desk.turns.all())


def test_a_run_that_fails_is_compared_too_and_a_broken_store_never_stops_a_run():
    desk = Desk()
    loop = _graph_loop(_FakeBus(), mind_changes=desk)

    async def fails(*a, **k):
        raise RuntimeError("no writer")

    loop._generate = fails
    assert not asyncio.run(loop._turn_result_for(_request("d1b2c3d4e5f6"), hold_lock=False)).ok
    assert [w for w, _ in desk.compared] == ["run_start", "run_end"]
    broken = Desk(broken=True)
    loop = _graph_loop(_FakeBus(), mind_changes=broken)
    assert asyncio.run(loop._turn_result_for(_request("e1b2c3d4e5f6"), hold_lock=False)).ok and len(broken.compared) == 2


def test_a_slow_store_does_not_take_a_finished_answer_past_the_turns_limit():
    desk = Desk()
    loop = _graph_loop(_FakeBus(), mind_changes=desk)
    request = _request("f1b2c3d4e5f6").model_copy(update={"timeout_sec": 0.3})

    async def slow(why):
        desk.compared.append(why)
        await asyncio.sleep(5)

    desk.compare = slow
    started = time.monotonic()
    result = asyncio.run(loop._turn_result_for(request, hold_lock=False))
    assert result.ok and desk.compared == ["run_start"] and time.monotonic() - started < 3


def test_an_in_process_run_is_compared_too():
    desk = Desk()
    loop = _graph_loop(_FakeBus(), mind_changes=desk)
    asyncio.run(loop.tick())
    assert [w for w, _ in desk.compared] == ["run_start", "run_end"]


@pytest.mark.parametrize("broken", [False, True])
def test_the_loop_asks_for_the_hourly_pass_after_each_tick_also_when_the_tick_failed(broken):
    desk = Desk(broken)
    loop = _graph_loop(_FakeBus(), mind_changes=desk, tick_interval_sec=0.01)

    async def bad_tick():
        raise RuntimeError("bad tick")

    loop.tick = bad_tick

    async def go():
        task = asyncio.create_task(loop._run())
        await asyncio.sleep(0.1)
        loop._stop.set()
        await task

    asyncio.run(go())
    assert desk.hours >= 2

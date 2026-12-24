"""A run that stops after a step's results are saved and before the next checkpoint row (issue #5801).

LangGraph saves a node's writes against the checkpoint it started from, then saves a new checkpoint. Between the two,
`aget_state().next` is empty and `.tasks` still holds the node. The sweep read "no next" as "finished", so a run that
died there was never picked up again and nothing said so.

The saver below stops exactly there: once the named node's writes are saved, saving the next checkpoint waits. A killed
process is then a new runner on a copy of what was saved at that moment (cancelling the driver would not do: LangGraph
waits for its saves before it lets go). Or the save raises: the process lives and the database dropped the connection.
"""

from __future__ import annotations

import asyncio
import copy
import sys
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT), str(Path(__file__).resolve().parent)]

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from orion.schemas.durable_run import CURIOSITY_NODES  # noqa: E402

from test_curiosity_graph_resume import _World, _request, _swap_fake_graph  # noqa: E402

RUN = "run-between"
#: What the fake world records when each step runs. "finish" calls nothing outside.
CALLS = {"harness_turn": "turn:1", "read_turn_result": "read", "publish_attention_row": "row", "journal": "journal"}


class _StopsBetween(InMemorySaver):
    def __init__(self, node: str, *, raises: bool = False, outage: bool = False) -> None:
        super().__init__()
        self.node, self.raises, self.outage = node, raises, outage
        self.armed, self.reached, self.go_on = True, asyncio.Event(), asyncio.Event()

    async def aput_writes(self, config, writes, task_id, task_path=""):
        await super().aput_writes(config, writes, task_id, task_path)
        if self.armed and self.node in task_path and any(ch != "__error__" for ch, _ in writes):
            self.reached.set()

    async def aput(self, config, checkpoint, metadata, new_versions):
        if self.armed and self.reached.is_set():
            if self.raises:
                self.armed = self.outage     # False: one lost save, the later ones go through
                raise ConnectionError("the connection is lost")
            await self.go_on.wait()
        return await super().aput(config, checkpoint, metadata, new_versions)


def _runner(monkeypatch, saver, world):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    monkeypatch.setenv("ORION_BUS_ENABLED", "false")
    import app.settings as settings_mod
    settings_mod._settings = None
    from app.runner import DurableRunner

    runner = DurableRunner(settings_mod.get_settings(), bus=None, checkpointer=saver)
    _swap_fake_graph(runner, world.deps(), saver)
    events: list[tuple[str, str]] = []
    real = runner._emit_state

    async def recorded(state, **kw):
        events.append((kw["node"], kw["status"]))
        await real(state, **kw)

    runner._emit_state = recorded
    return runner, events


async def _snap(runner):
    return await runner._spec_for("curiosity.investigate").graph.aget_state(runner._config(RUN))


async def _settle(runner) -> None:
    await asyncio.wait_for(asyncio.gather(*runner._active.values(), return_exceptions=True), 10)


async def _drive_into_the_gap(runner, saver) -> None:
    await runner.start_run(_request(RUN))
    await asyncio.wait_for(saver.reached.wait(), 10)
    snap = await _snap(runner)
    assert snap.next == () and [t.name for t in snap.tasks] == [saver.node]    # the gap itself


async def _killed_there(monkeypatch, runner, saver):
    """(new runner, its events, its world) on what the database held when the process was killed."""
    left = InMemorySaver()
    left.storage, left.writes, left.blobs = (copy.deepcopy(x) for x in (saver.storage, saver.writes, saver.blobs))
    saver.armed = False
    saver.go_on.set()       # let the first runner's task end; it writes to its own saver, not to the copy
    await _settle(runner)
    world = _World()
    after, events = _runner(monkeypatch, left, world)
    return after, events, world


@pytest.mark.parametrize("node", CURIOSITY_NODES)
def test_a_run_that_died_in_the_gap_is_found_and_finished_without_redoing_the_step(monkeypatch, node) -> None:
    async def scenario():
        saver, world = _StopsBetween(node), _World()
        runner, events = _runner(monkeypatch, saver, world)
        await _drive_into_the_gap(runner, saver)
        # A sweep while the run is still driven: listed, left alone, and not remembered as finished.
        assert await runner.resume_unfinished() == {"resumed": 0, "abandoned": 0, "active": 1}
        assert not runner._sweep_heads[RUN].finished
        runner, events, world = await _killed_there(monkeypatch, runner, saver)
        assert [(t, n) for t, n, *_ in await runner.unfinished_threads()] == [(RUN, node)]
        assert (await runner.resume_unfinished())["resumed"] == 1
        await _settle(runner)
        later = CURIOSITY_NODES[CURIOSITY_NODES.index(node) + 1:]
        assert world.calls == [CALLS[n] for n in later if n in CALLS]          # the saved step did not run again
        snap = await _snap(runner)
        assert (snap.next, snap.tasks, snap.values["status"]) == ((), (), "completed")
        # The receipt, then one row for every step from the saved one on, under its own name.
        assert [n for n, _ in events] == [node, node, *later]
        assert events[0][1] == "resumed" and events[-1] == ("finish", "completed")
        assert await runner.unfinished_threads() == []

    asyncio.run(scenario())


def test_a_run_too_old_to_resume_is_abandoned_once(monkeypatch) -> None:
    async def scenario():
        saver, world = _StopsBetween("journal"), _World()
        first, _ = _runner(monkeypatch, saver, world)
        await _drive_into_the_gap(first, saver)
        runner, events, world = await _killed_there(monkeypatch, first, saver)
        monkeypatch.setattr(runner._settings, "max_age_hours", -1.0)
        assert (await runner.resume_unfinished())["abandoned"] == 1
        assert (await runner.resume_unfinished())["abandoned"] == 0
        assert events == [("journal", "abandoned")]
        assert (await _snap(runner)).values["status"] == "abandoned"

    asyncio.run(scenario())


def test_asking_again_for_a_run_in_the_gap_resumes_it(monkeypatch) -> None:
    async def scenario():
        saver, world = _StopsBetween("journal"), _World()
        first, _ = _runner(monkeypatch, saver, world)
        await _drive_into_the_gap(first, saver)
        runner, _events, world = await _killed_there(monkeypatch, first, saver)
        await runner.start_run(_request(RUN))
        await _settle(runner)
        assert world.calls == [] and (await _snap(runner)).values["status"] == "completed"
        await runner.start_run(_request(RUN))                                   # finished: nothing to do
        assert runner._active == {}

    asyncio.run(scenario())


@pytest.mark.parametrize("node", CURIOSITY_NODES)
def test_a_save_that_fails_while_the_process_lives_does_not_redo_the_step(monkeypatch, node) -> None:
    """The failure is reported at the step whose results are saved. Reading an empty ``next`` as "the first node" sent
    the run back to a new 10-40 minute turn."""
    async def scenario():
        saver, world = _StopsBetween(node, raises=True, outage=True), _World()
        runner, events = _runner(monkeypatch, saver, world)
        await runner.start_run(_request(RUN))
        await _settle(runner)
        assert (await _snap(runner)).next == () and events[-1] == (node, "failed")
        saver.armed = False
        assert (await runner.resume_unfinished())["resumed"] == 1
        await _settle(runner)
        assert world.calls.count("turn:1") == 1 and "turn:2" not in world.calls
        assert (await _snap(runner)).values["status"] == "completed" and events[-1] == ("finish", "completed")
        assert await runner.unfinished_threads() == []

    asyncio.run(scenario())


@pytest.mark.parametrize("node", CURIOSITY_NODES)
def test_one_lost_save_does_not_run_a_finished_run_again(monkeypatch, node) -> None:
    """LangGraph raises the lost save at the end, after the later saves went through: the run can be finished by then."""
    async def scenario():
        saver, world = _StopsBetween(node, raises=True), _World()
        runner, events = _runner(monkeypatch, saver, world)
        await runner.start_run(_request(RUN))
        await _settle(runner)
        await runner.resume_unfinished()
        await _settle(runner)
        assert "turn:2" not in world.calls
        assert (await _snap(runner)).values["status"] == "completed"
        assert events.count(("finish", "completed")) == 1 and events[-1] == ("finish", "completed")

    asyncio.run(scenario())


def test_a_run_that_ends_while_the_sweep_is_listing_is_not_called_resumed(monkeypatch) -> None:
    async def scenario():
        saver, world = _StopsBetween("journal"), _World()
        first, _ = _runner(monkeypatch, saver, world)
        await _drive_into_the_gap(first, saver)
        runner, events, world = await _killed_there(monkeypatch, first, saver)
        listed = [(RUN, "journal", None, "curiosity.investigate")]
        await runner.start_run(_request(RUN))
        await _settle(runner)
        events.clear()

        async def stale():
            return listed

        monkeypatch.setattr(runner, "unfinished_threads", stale)
        assert await runner.resume_unfinished() == {"resumed": 0, "abandoned": 0, "active": 0}
        assert events == [] and runner._active == {}

    asyncio.run(scenario())

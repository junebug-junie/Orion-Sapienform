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
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip("langgraph")

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT), str(Path(__file__).resolve().parent)]

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from orion.schemas.durable_run import (  # noqa: E402
    CURIOSITY_NODES, SELF_SENSE_EVAL_NODES, CuriosityRunBriefV1, DurableRunRequestV1,
)
from orion.schemas.self_sense import SELF_SENSE_QUESTIONS  # noqa: E402

from app.runner import SELF_SENSE_EVAL_WORKFLOW, WorkflowSpec  # noqa: E402
from app.self_sense_graph import build_self_sense_graph, finish_detail as self_sense_finish_detail  # noqa: E402

import test_self_sense_graph as self_sense  # noqa: E402
from test_curiosity_graph_resume import _World, _request, _swap_fake_graph  # noqa: E402

RUN = "run-between"
#: What the fake world records when each step runs. "finish" calls nothing outside.
CALLS = {"harness_turn": "turn:1", "read_turn_result": "read", "publish_attention_row": "row", "journal": "journal"}


class _Stops:
    def stop_at(self, node: str, *, raises: bool = False, outage: bool = False) -> None:
        self.node, self.raises, self.outage = node, raises, outage
        self.armed, self.started, self.reached, self.go_on = True, asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def aput_writes(self, config, writes, task_id, task_path=""):
        ours = self.armed and self.node in task_path and any(ch != "__error__" for ch, _ in writes)
        if ours:
            self.started.set()
        await super().aput_writes(config, writes, task_id, task_path)
        if ours:
            self.reached.set()

    async def aput(self, config, checkpoint, metadata, new_versions):
        if self.armed and self.started.is_set():
            await self.reached.wait()       # LangGraph does not wait for the results before it starts this save
            if self.raises:
                self.armed = self.outage     # False: one lost save, the later ones go through
                raise ConnectionError("the connection is lost")
            await self.go_on.wait()
        return await super().aput(config, checkpoint, metadata, new_versions)


class _StopsBetween(_Stops, InMemorySaver):
    def __init__(self, node: str, **how) -> None:
        super().__init__()
        self.stop_at(node, **how)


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
    # Snapshot the open-run list at the same moment as the checkpoints. Letting the first runner
    # finish afterwards writes to its own saver and would mark the live list terminal.
    held = copy.deepcopy(getattr(runner._open_runs, "_rows", {}))
    saver.armed = False
    saver.go_on.set()       # let the first runner's task end; it writes to its own saver, not to the copy
    await _settle(runner)
    world = _World()
    after, events = _runner(monkeypatch, left, world)
    from orion.durable_runs.open_run_store import MemoryOpenRunStore
    store = MemoryOpenRunStore()
    store._rows = held
    after._open_runs = store
    return after, events, world


def _use_self_sense(runner, world, saver) -> DurableRunRequestV1:
    runner._workflows[SELF_SENSE_EVAL_WORKFLOW] = WorkflowSpec(
        workflow=SELF_SENSE_EVAL_WORKFLOW, graph=build_self_sense_graph(world.deps(), saver),
        nodes=list(SELF_SENSE_EVAL_NODES), finish_detail=self_sense_finish_detail)
    return DurableRunRequestV1(run_id=RUN, workflow=SELF_SENSE_EVAL_WORKFLOW,
                               correlation_id="7dcc3944-29bb-5d8f-915f-90f4e6968d47",
                               brief=CuriosityRunBriefV1(**self_sense._brief()))


@pytest.mark.parametrize("node", CURIOSITY_NODES)
def test_a_run_that_died_in_the_gap_is_found_and_finished_without_redoing_the_step(monkeypatch, node) -> None:
    async def scenario():
        saver, world = _StopsBetween(node), _World()
        runner, events = _runner(monkeypatch, saver, world)
        await _drive_into_the_gap(runner, saver)
        # A sweep while the run is still driven: listed, left alone, and not remembered as finished.
        assert await runner.resume_unfinished() == {"resumed": 0, "abandoned": 0, "active": 1}
        assert [row["run_id"] for row in await runner._open_runs.list_unfinished()] == [RUN]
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
        assert ("finish", "completed") not in events                   # an end is reported only once it is saved
        saver.armed = False
        assert (await runner.resume_unfinished())["resumed"] == 1
        await _settle(runner)
        assert world.calls == ["turn:1", "read", "row", "journal"]     # each once, before or after the outage
        assert (await _snap(runner)).values["status"] == "completed" and events[-1] == ("finish", "completed")
        assert await runner.unfinished_threads() == []

    asyncio.run(scenario())


@pytest.mark.parametrize("node", CURIOSITY_NODES)
def test_one_lost_save_does_not_send_the_run_back_to_its_first_step(monkeypatch, node) -> None:
    """The database is back when the failure is handled, so a wrong "new attempt" stamp would go through."""
    async def scenario():
        saver, world = _StopsBetween(node, raises=True), _World()
        runner, events = _runner(monkeypatch, saver, world)
        await runner.start_run(_request(RUN))
        await _settle(runner)
        await runner.resume_unfinished()
        await _settle(runner)
        assert world.calls == ["turn:1", "read", "row", "journal"]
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


def test_a_failure_with_an_unreadable_thread_does_not_send_it_back_either(monkeypatch) -> None:
    """The save fails and the read that asks where the run stands fails too. Unknown is not "at the first step"."""
    async def scenario():
        saver, world = _StopsBetween("journal", raises=True), _World()
        runner, events = _runner(monkeypatch, saver, world)
        graph = runner._spec_for("curiosity.investigate").graph
        real, failed = graph.aget_state, []

        async def reads(config):
            if saver.reached.is_set() and not failed:
                failed.append(1)
                raise ConnectionError("still down")
            return await real(config)

        monkeypatch.setattr(graph, "aget_state", reads)
        await runner.start_run(_request(RUN))
        await _settle(runner)
        assert failed and events[-1][1] == "failed"
        assert (await runner.resume_unfinished())["resumed"] == 1
        await _settle(runner)
        assert world.calls == ["turn:1", "read", "row", "journal"] and events[-1] == ("finish", "completed")

    asyncio.run(scenario())


@pytest.mark.parametrize("answers", [True, False])
def test_a_run_that_ended_before_its_end_was_reported_is_reported_as_what_it_was(monkeypatch, answers) -> None:
    async def scenario():
        saver = InMemorySaver()
        world = self_sense._World(fail_keys=set() if answers else {k for k, _ in SELF_SENSE_QUESTIONS})
        runner, events = _runner(monkeypatch, saver, _World())
        request = _use_self_sense(runner, world, saver)
        graph = runner._spec_for(SELF_SENSE_EVAL_WORKFLOW).graph
        real, failed = graph.aget_state, []

        async def reads(config):
            snap = await real(config)
            if snap.values and not snap.next and not snap.tasks and not failed:
                failed.append(1)
                raise ConnectionError("the read after the last step is lost")
            return snap

        monkeypatch.setattr(graph, "aget_state", reads)
        await runner.start_run(request)
        await _settle(runner)
        assert failed and events[-1] == ("finish", "completed" if answers else "failed")
        assert len([e for e in events if e[0] == "finish"]) == 1
        assert await runner.unfinished_threads() == [] and len(world.turn_calls) == len(SELF_SENSE_QUESTIONS)

    asyncio.run(scenario())


def test_a_run_whose_last_step_is_done_ends_completed_however_old_it_is(monkeypatch) -> None:
    async def scenario():
        saver, world = _StopsBetween("finish"), _World()
        first, _ = _runner(monkeypatch, saver, world)
        await _drive_into_the_gap(first, saver)
        runner, events, world = await _killed_there(monkeypatch, first, saver)
        monkeypatch.setattr(runner._settings, "max_age_hours", -1.0)
        assert await runner.resume_unfinished() == {"resumed": 1, "abandoned": 0, "active": 0}
        await _settle(runner)
        assert events[-1] == ("finish", "completed") and world.calls == []

    asyncio.run(scenario())


@pytest.mark.parametrize("workflow", ["curiosity.investigate", SELF_SENSE_EVAL_WORKFLOW])
def test_a_run_killed_with_only_its_input_saved_starts_in_its_own_graph(monkeypatch, workflow) -> None:
    """The first checkpoint has the input under ``__start__``, so ``workflow`` is not where later ones have it. A
    self-sense run read there as curiosity's was driven through the wrong graph and ended with nothing done."""
    async def scenario():
        saver, curiosity, sense = InMemorySaver(), _World(), self_sense._World()
        runner, events = _runner(monkeypatch, saver, curiosity)
        request = _use_self_sense(runner, sense, saver)
        if workflow != SELF_SENSE_EVAL_WORKFLOW:
            request = _request(RUN)
        await runner.start_run(request)
        await _settle(runner)
        saved = saver.storage[RUN][""]
        for checkpoint_id in sorted(saved)[1:]:
            del saved[checkpoint_id]
        # The drive finished, then the test kept only the input save: that is a kill with only input saved.
        held = runner._open_runs._rows.get(RUN)
        if held is not None:
            held["terminal"] = None
        curiosity.calls.clear(), sense.turn_calls.clear(), events.clear()

        recorded, correlations = runner._emit_state, set()

        async def emit(state, **kw):
            correlations.add(state["correlation_id"])
            await recorded(state, **kw)

        runner._emit_state = emit
        nodes = runner._spec_for(workflow).nodes
        assert [(t, n, w) for t, n, _ts, w in await runner.unfinished_threads()] == [(RUN, nodes[0], workflow)]
        assert (await runner.resume_unfinished())["resumed"] == 1
        await _settle(runner)
        assert correlations == {request.correlation_id}
        assert events[0] == (nodes[0], "resumed") and events[-1] == ("finish", "completed")
        asked = 0 if workflow != SELF_SENSE_EVAL_WORKFLOW else len(SELF_SENSE_QUESTIONS)
        assert len(sense.turn_calls) == asked and bool(curiosity.calls) == (asked == 0)

    asyncio.run(scenario())


def test_a_request_that_arrives_while_the_sweep_picks_the_run_up_does_not_drive_it_twice(monkeypatch) -> None:
    async def scenario():
        saver, world = InMemorySaver(), _World(fail_journal_once=True)
        runner, events = _runner(monkeypatch, saver, world)
        await runner.start_run(_request(RUN))
        await _settle(runner)
        recorded, asked = runner._emit_state, []

        async def emit(state, **kw):
            await recorded(state, **kw)
            if kw["status"] == "resumed" and not asked:
                asked.append(1)
                await runner.start_run(_request(RUN))      # the same run asked for while the receipt goes out

        runner._emit_state = emit
        await runner.resume_unfinished()
        await _settle(runner)
        assert asked and world.calls.count("journal") == 2 and len(world.journal_entries) == 1
        assert events.count(("finish", "completed")) == 1

    asyncio.run(scenario())


def test_an_old_end_that_cannot_be_saved_is_tried_once_then_abandoned(monkeypatch) -> None:
    async def scenario():
        saver, world = _StopsBetween("finish", raises=True, outage=True), _World()
        runner, events = _runner(monkeypatch, saver, world)
        await runner.start_run(_request(RUN))
        await _settle(runner)
        monkeypatch.setattr(runner._settings, "max_age_hours", -1.0)
        assert (await runner.resume_unfinished())["resumed"] == 1
        await _settle(runner)
        assert events[-1] == ("finish", "failed")                      # still refused
        saver.armed = False
        assert await runner.resume_unfinished() == {"resumed": 0, "abandoned": 1, "active": 0}
        assert await runner.unfinished_threads() == []

    asyncio.run(scenario())


def test_an_abandoned_run_that_cannot_be_marked_is_reported_once_and_the_rest_are_still_reached(monkeypatch, caplog) -> None:
    other = "run-after-it"

    async def scenario():
        saver, world = InMemorySaver(), _World(turn_ok=False)
        runner, events = _runner(monkeypatch, saver, world)
        for run_id in (RUN, other):
            await runner.start_run(_request(run_id))
        await _settle(runner)
        monkeypatch.setattr(runner._settings, "max_age_hours", -1.0)
        real, refused = saver.aput, {RUN, other}

        async def aput(config, *args, **kw):
            if config["configurable"]["thread_id"] in refused:
                raise ConnectionError("the save is refused")
            return await real(config, *args, **kw)

        monkeypatch.setattr(saver, "aput", aput)
        events.clear()
        for _ in range(3):
            assert (await runner.resume_unfinished())["abandoned"] == 0
        assert events == [("harness_turn", "abandoned")] * 2          # one row per run, not one per sweep
        assert caplog.text.count("durable_run_abandon_unsaved") == 6
        refused.clear()
        assert (await runner.resume_unfinished())["abandoned"] == 2
        assert len(events) == 2 and await runner.unfinished_threads() == []

    asyncio.run(scenario())


def test_a_first_step_that_always_fails_is_abandoned_by_the_age_of_its_request(monkeypatch) -> None:
    async def scenario():
        saver, world = InMemorySaver(), _World(turn_ok=False)
        runner, events = _runner(monkeypatch, saver, world)
        young = _request(RUN)
        old = _request("run-old").model_copy(update={"requested_at": datetime.now(timezone.utc) - timedelta(hours=25)})
        for request in (young, old):
            await runner.start_run(request)
        await _settle(runner)                       # both failed just now, so both checkpoints are seconds old
        events.clear()
        assert await runner.resume_unfinished() == {"resumed": 1, "abandoned": 1, "active": 0}
        await _settle(runner)
        assert [t for t, *_ in await runner.unfinished_threads()] == [RUN]
        assert world.calls == ["turn:1", "turn:1", "turn:2"]

    asyncio.run(scenario())


@pytest.mark.parametrize("max_age, status", [(24.0, "resumed"), (-1.0, "abandoned")])
def test_a_run_from_the_gap_says_so_and_an_ordinary_one_does_not(monkeypatch, caplog, max_age, status) -> None:
    async def told(runner) -> dict:
        seen, real = [], runner._emit_state

        async def emit(state, **kw):
            seen.append((kw["status"], kw.get("detail") or {}))
            await real(state, **kw)

        runner._emit_state = emit
        monkeypatch.setattr(runner._settings, "max_age_hours", max_age)
        await runner.resume_unfinished()
        await _settle(runner)
        assert seen[0][0] == status
        return seen[0][1]

    async def scenario():
        caplog.set_level("INFO")
        saver = _StopsBetween("journal")
        runner, _events = _runner(monkeypatch, saver, _World())
        await _drive_into_the_gap(runner, saver)
        after, _events, _world = await _killed_there(monkeypatch, runner, saver)
        assert (await told(after)).get("checkpoint_missing") is True
        plain, _events = _runner(monkeypatch, InMemorySaver(), _World(fail_journal_once=True))
        await plain.start_run(_request(RUN))
        await _settle(plain)
        assert "checkpoint_missing" not in await told(plain)
        if status == "resumed":
            assert [caplog.text.count(f"checkpoint_missing={x}") for x in (True, False)] == [1, 1]

    asyncio.run(scenario())


def test_a_step_that_raised_stays_on_next_with_its_error_saved(monkeypatch) -> None:
    """The other shape. A step that raised keeps its place on ``next``: LangGraph saves the error against the task and
    does not count it as a result, and no checkpoint follows a raise, so there is none to lose."""
    async def scenario():
        saver, world = InMemorySaver(), _World(turn_ok=False)
        runner, _events = _runner(monkeypatch, saver, world)
        with pytest.raises(Exception):
            async for _ in runner._spec_for("curiosity.investigate").graph.astream(
                    {"run_id": RUN, "correlation_id": "c", "workflow": "curiosity.investigate", "attempt": 0,
                     "brief": _request(RUN).brief.model_dump(mode="json")}, runner._config(RUN), durability="sync"):
                pass
        snap = await _snap(runner)
        assert snap.next == ("harness_turn",) and [(t.name, bool(t.error)) for t in snap.tasks] == [("harness_turn", True)]

    asyncio.run(scenario())


DSN = os.getenv("ORION_ADMISSION_TEST_DSN")


@asynccontextmanager
async def _postgres():
    pytest.importorskip("langgraph.checkpoint.postgres")
    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    schema = "gap_test_" + uuid4().hex[:10]
    async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
        await conn.execute(f'CREATE SCHEMA "{schema}"')
    try:
        async with AsyncConnectionPool(DSN, min_size=1, max_size=4, open=False, kwargs={
                "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                "options": f"-c search_path={schema}"}) as pool:
            yield pool, schema
    finally:
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')


@pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
@pytest.mark.parametrize("node", CURIOSITY_NODES)
def test_on_postgres_the_gap_has_the_same_shape_survives_the_prune_and_is_resumed(monkeypatch, node) -> None:
    async def scenario():
        async with _postgres() as (pool, schema):
            import psycopg
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
            from psycopg.rows import dict_row

            from app.checkpoint_prune import apply_plan, build_plan
            from app.main import _sweep_saver

            class Stops(_Stops, AsyncPostgresSaver):
                pass

            saver = Stops(pool)
            await saver.setup()
            async with pool.connection() as conn:
                await conn.execute(
                    (REPO_ROOT / "services/orion-sql-db"
                     / "manual_migration_durable_runner_open_runs_v1.sql").read_text(),
                    prepare=False)
            saver.stop_at(node, raises=True, outage=True)
            first, _ = _runner(monkeypatch, saver, _World())
            await first.start_run(_request(RUN))
            await _settle(first)

            def prune() -> int:
                with psycopg.connect(DSN, row_factory=dict_row, options=f"-c search_path={schema}") as conn:
                    plan = build_plan(conn)
                    conn.commit()
                    return apply_plan(conn, plan)["checkpoints"]

            # A new process on what the database holds, after the pruner has been over it.
            pruned = await asyncio.to_thread(prune)
            assert pruned > 0 or node == CURIOSITY_NODES[0]
            left, world = AsyncPostgresSaver(pool), _World()
            runner, events = _runner(monkeypatch, left, world)
            runner._sweep_checkpointer = _sweep_saver(left)
            snap = await _snap(runner)
            assert snap.next == () and [t.name for t in snap.tasks] == [node]
            assert (await runner.resume_unfinished())["resumed"] == 1
            await _settle(runner)
            later = CURIOSITY_NODES[CURIOSITY_NODES.index(node) + 1:]
            assert world.calls == [CALLS[n] for n in later if n in CALLS]
            assert events[-1] == ("finish", "completed") and await runner.unfinished_threads() == []

    asyncio.run(scenario())

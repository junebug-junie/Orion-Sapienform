"""Issue #5335 on the real thing: the resume trace through AsyncPostgresSaver, the real registry store
and outbox, the real workflow graphs and the in-process GPU pool (Orion, PR #5642 round 2).

test_durable_run_resume_trace.py covers the same rules in memory, without a database.
"""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from psycopg_pool import PoolTimeout

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, InProcessPool, request, runtime, until, with_database
from orion.schemas.durable_run import DURABLE_RUN_STATE_KIND, DurableRunRequestV1

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")


async def _state_rows(rt, run_id):
    await rt._publish_outbox()
    return [m for kind, m in rt.runner.events if kind == DURABLE_RUN_STATE_KIND and m.run_id == run_id]


async def _checkpoint_id(rt, graph, run_id):
    """What the live saver says the current checkpoint is, checked against its own table."""
    snap = await graph.aget_state(rt.config(run_id))
    ckpt = snap.config["configurable"]["checkpoint_id"]
    async with rt.store.pool.connection() as conn:
        row = await (await conn.execute(
            "SELECT 1 AS ok FROM checkpoints WHERE thread_id=%s AND checkpoint_id=%s", (run_id, ckpt))).fetchone()
    assert ckpt and row, "aget_state must name a checkpoint that is really stored"
    return snap, ckpt


async def _kill(rt, driver):
    """A crash: no graceful harness cancel reaches anyone."""
    async def crashed(*_args, **_kwargs):
        return None
    rt._cancel_harness = crashed
    driver.cancel()
    await asyncio.gather(driver, return_exceptions=True)


def _carry_request(trigger_id, now):
    from orion.schemas.dream_carry import DREAM_CARRY_WORKFLOW, DreamCarryBriefV1, dream_carry_run_id

    return DurableRunRequestV1(
        run_id=dream_carry_run_id(trigger_id), workflow=DREAM_CARRY_WORKFLOW, correlation_id=str(uuid4()),
        brief=DreamCarryBriefV1(trigger_id=trigger_id, timeout_sec=5.0),
        admission={"resource": "llm.route.metacog_background", "preferred_lane": "metacog_background",
                   "deadline_at": now + timedelta(hours=4)})


def test_kill_between_steps_on_the_real_carry_graph_names_the_step_it_resumes():
    """Image hops hold nothing and wake on a poll, across a restart too: no row. Then a kill entering
    finish_dream (no hold, no interrupt) leaves one row, keyed on the checkpoint Postgres stored."""
    from test_dream_carry_graph import Dream
    from test_reverie_visual_graph import Thought
    from test_reverie_visual_postgres import PoolView
    from orion.schemas.dream_carry import DREAM_CARRY_WORKFLOW

    async def scenario(pool, saver, store):
        gpu = await InProcessPool().boot()
        clock = [datetime.now(timezone.utc)]
        thought = Thought(PoolView(), caption=[("done", {"caption": "A white railing in fog."})])
        dream, finishing = Dream(), asyncio.Event()

        async def dies_in_finish(req, budget_sec=None):
            if req.step == "finish":
                finishing.set()
                await asyncio.Event().wait()
            return await dream(req, budget_sec)

        def boot(step):
            rt = runtime(pool, saver, store, gpu=gpu)
            rt.now = lambda: clock[0]
            rt.runner._run_dream_carry_step = step
            rt.runner._run_reverie_visual_step = thought
            return rt

        rt = boot(dies_in_finish)
        req = _carry_request("sleep-kill", clock[0])
        await rt.submit(req)
        graph, image_waits, driver = rt._graph_for(DREAM_CARRY_WORKFLOW), 0, None
        for _ in range(40):
            for row in await store.list_pending():
                driver = asyncio.create_task(rt._drive(row))
                finish = asyncio.create_task(finishing.wait())
                await asyncio.wait({driver, finish}, return_when=asyncio.FIRST_COMPLETED)
                finish.cancel()
                if finishing.is_set():
                    break
                await driver
            if finishing.is_set():
                break
            snap = await graph.aget_state(rt.config(req.run_id))
            if snap.next == ("image_wait",):
                # _drive reads "a lease in the checkpoint" as "the last worker died holding it". A lease
                # carried across an image hop would be released and reported as a restart on every poll.
                assert snap.tasks[0].interrupts and snap.values.get("lease") is None
                image_waits += 1
                if image_waits == 1:
                    rt = boot(dies_in_finish)   # a restart that lands on a wait is still only a wake
                    graph = rt._graph_for(DREAM_CARRY_WORKFLOW)
            clock[0] += timedelta(seconds=31)
        assert finishing.is_set() and image_waits >= 3
        assert await _state_rows(rt, req.run_id) == []
        await _kill(rt, driver)
        snap, ckpt = await _checkpoint_id(rt, graph, req.run_id)
        assert snap.next == ("finish_dream",) and snap.values.get("lease") is None

        alive = boot(dream)
        await alive._drive(await store.get_run(req.run_id))
        resumed, done = await _state_rows(alive, req.run_id)
        assert (resumed.status, resumed.resumed_from_node) == ("resumed", "finish_dream")
        assert resumed.entry_id == f"{req.run_id}:resumed:{ckpt}:state"
        assert resumed.detail["reason"] == "checkpoint_restart" and resumed.detail["checkpoint_id"] == ckpt
        assert resumed.detail["boot_id"] == alive._runtime_boot_id() != rt._runtime_boot_id()
        assert done.status == "completed" and done.detail["hops_made"] == 6
        await alive.close()
    asyncio.run(with_database(scenario))


def test_kill_mid_turn_on_the_real_curiosity_graph_names_the_turn():
    async def scenario(pool, saver, store):
        gpu = await InProcessPool().boot()
        dead = runtime(pool, saver, store, asyncio.Event(), gpu=gpu)
        req = request("trace-mid-turn")
        await dead.submit(req)
        driver = asyncio.create_task(dead._drive(await store.get_run(req.run_id)))
        await until(lambda: dead.runner.calls)
        await _kill(dead, driver)

        alive = runtime(pool, saver, store, gpu=gpu)
        await alive._drive(await store.get_run(req.run_id))
        resumed, done = await _state_rows(alive, req.run_id)
        assert (resumed.status, resumed.resumed_from_node) == ("resumed", "harness_turn")
        assert resumed.detail["reason"] == "worker_recovery" and resumed.detail["checkpoint_id"]
        assert done.status == "completed"
        await alive.close()
    asyncio.run(with_database(scenario))


def test_a_pool_timeout_under_a_hold_is_not_a_restart():
    """The common live failure: a PoolTimeout while the checkpoint names a lease (harness_step,
    reading_turn, harness_turn). The next tick recovers the hold in the SAME process, on a NEW
    checkpoint. Nothing restarted, so no row may say so."""
    async def scenario(pool, saver, store):
        rt = runtime(pool, saver, store, gpu=await InProcessPool().boot())
        req = request("trace-pool-timeout")
        await rt.submit(req)
        real, failed = store.record_event, []

        async def flaky(run_id, event, detail, **kw):
            if detail == {"node": "resource_wait"} and not failed:
                # The bookkeeping write right after the grant's checkpoint landed.
                failed.append(event)
                raise PoolTimeout("couldn't get a connection after 30.00 sec")
            return await real(run_id, event, detail, **kw)

        store.record_event = flaky
        await rt._drive(await store.get_run(req.run_id))
        snap = await rt.graph.aget_state(rt.config(req.run_id))
        assert failed and snap.values["lease"], "the failure must land while a lease is checkpointed"
        for _ in range(3):
            await rt._drive(await store.get_run(req.run_id))
        assert [m.status for m in await _state_rows(rt, req.run_id)] == ["completed"]
        await rt.close()
    asyncio.run(with_database(scenario))

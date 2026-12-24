"""chat.orion_turn holds no GPU (admission.lease_scope "call"), on the real run store, graph and GPU pool.

Design: docs/superpowers/specs/2026-12-23-durable-chat-cutover-design.md, stage F."""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from pool_fixture import InProcessPool
from test_admission_runtime_postgres import DSN, runtime, until, with_database
from orion.hub.durable_chat_submit import build_durable_chat_run_request
from orion.schemas.chat_turn_run import CHAT_ORION_TURN_WORKFLOW, ChatOrionTurnBriefV1
from orion.schemas.durable_run import CuriosityTurnResultV1
from orion.schemas.gpu_pool import GpuLeaseRequestV1

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")


def _request():
    now = datetime.now(timezone.utc)
    brief = ChatOrionTurnBriefV1(chat=CHAT_ORION_TURN_WORKFLOW, chat_correlation_id=str(uuid4()), session_id="s1",
                                 message="is the camera up?", sent_at=now, timeout_sec=600)
    return build_durable_chat_run_request(brief, deadline_at=now + timedelta(hours=1))


def _chat_runtime(pool, saver, store, gpu, turn):
    calls = []

    async def run_turn(req):
        calls.append(req)
        return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, text=await turn(req))

    rt = runtime(pool, saver, store, gpu=gpu)
    rt.runner.calls, rt.runner._run_turn = calls, run_turn
    return rt


async def _hangs(_req):
    await asyncio.Event().wait()


async def _answers(_req):
    return "It is up."


async def _acquire(gpu, name, kind, holder, priority):
    return await gpu.dispatch(GpuLeaseRequestV1(verb="acquire", request_id=name, kind=kind, holder=holder,
                                                work_class="chat", priority=priority, retryable=True))


def test_her_message_is_answered_in_a_round_ups_gap():
    """The round-up keeps its hold on the chat card, idle between two calls."""
    async def scenario(pool, saver, store):
        gpu, statuses = await InProcessPool().boot(), []
        round_up = await _acquire(gpu, "round-up:1", "hold", "durable-runs:session-roundup-1", "system")
        assert (round_up.status, round_up.grant.role) == ("granted", "chat")

        async def turn(_req):
            call = await _acquire(gpu, "call:1", "request", "llm-gateway", "interactive")
            statuses.append(call.status)
            return "It is up."

        rt, req = _chat_runtime(pool, saver, store, gpu, turn), _request()
        await rt.submit(req)
        await asyncio.wait_for(rt._drive(await store.get_run(req.run_id)), 10)
        assert statuses == ["granted"]
        assert (await store.get_run(req.run_id))["terminal"] == "completed"
        assert rt.runner.calls[0].gpu_lease is None
        assert gpu.leases(holder=f"durable-runs:{req.run_id}") == []
        assert (await gpu.lease(round_up.lease_id))["status"] == "granted"    # and the round-up lost nothing
        # What a run-long hold gets here, and why a chat run asks for none.
        assert (await _acquire(gpu, "held:1", "hold", "durable-runs:other-chat", "interactive")).status != "granted"
        await rt.close()

    asyncio.run(with_database(scenario))


def test_a_restart_in_mid_turn_cancels_the_old_turn_and_runs_a_new_one():
    async def scenario(pool, saver, store):
        gpu = await InProcessPool().boot()
        first, req = _chat_runtime(pool, saver, store, gpu, _hangs), _request()
        await first.submit(req)
        driver = asyncio.create_task(first._drive(await store.get_run(req.run_id)))
        await until(lambda: first.runner.calls)
        driver.cancel()
        await asyncio.gather(driver, return_exceptions=True)

        second = _chat_runtime(pool, saver, store, gpu, _answers)
        await asyncio.wait_for(second._drive(await store.get_run(req.run_id)), 10)
        [old], [new] = first.runner.calls, second.runner.calls
        assert old.correlation_id in second.runner.cancels() and new.correlation_id != old.correlation_id
        assert new.attempt == 1    # a restart is not a failed attempt
        assert (await store.get_run(req.run_id))["terminal"] == "completed"
        for rt in (first, second):
            await rt.close()

    asyncio.run(with_database(scenario))


def test_stop_ends_the_turn_and_asks_the_pool_nothing():
    async def scenario(pool, saver, store):
        gpu = await InProcessPool().boot()
        rt, req = _chat_runtime(pool, saver, store, gpu, _hangs), _request()
        await rt.submit(req)
        await rt.reconcile()
        await until(lambda: rt.runner.calls)
        await rt.control(req.run_id, "cancel")
        assert rt.runner.calls[0].correlation_id in rt.runner.cancels()
        assert gpu.requests == []
        await rt._drive(await store.get_run(req.run_id))
        assert (await store.get_run(req.run_id))["terminal"] == "cancelled"
        await rt.close()

    asyncio.run(with_database(scenario))

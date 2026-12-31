"""/v1/mind/run must not freeze the event loop (2026-11-13: /health timed out for minutes while a
world-pulse read ran, the container went unhealthy, and Prime's ticks and Claude-tool consent asks
stalled with it)."""

from __future__ import annotations

import asyncio
import threading
import time
from uuid import uuid4

import httpx
import pytest
import uvicorn
from fastapi import HTTPException

from app import main
from orion.mind.v1 import MindRunRequestV1, MindRunResultV1


@pytest.fixture(autouse=True)
def _fresh_lock(monkeypatch):
    # asyncio.Lock binds to the loop of its first contended wait; each test (own asyncio.run) gets its own.
    monkeypatch.setattr(main, "_MIND_RUN_LOCK", asyncio.Lock())
    monkeypatch.setattr(main, "_MIND_LIVE_LOCK", asyncio.Lock())


class _Caller:
    """The request, as far as mind_run reads it: is the caller still listening?"""

    def __init__(self, gone: bool = False) -> None:
        self.gone = gone

    async def is_disconnected(self) -> bool:
        return self.gone


def _req(name: str, *, live: bool = False) -> MindRunRequestV1:
    return MindRunRequestV1(
        correlation_id=name, trigger="user_turn", utterance_origin="juniper" if live else "orion"
    )


def _done(body: MindRunRequestV1) -> MindRunResultV1:
    return MindRunResultV1(mind_run_id=uuid4(), ok=True, snapshot_hash=body.correlation_id)


def test_health_answers_while_a_mind_run_is_in_flight(monkeypatch):
    async def _scenario():
        started = threading.Event()

        def slow_run(body):
            started.set()
            time.sleep(0.6)  # a synchronous model wait, as run_mind does
            return _done(body)

        monkeypatch.setattr(main, "_run_mind_sync", slow_run)
        run = asyncio.create_task(main.mind_run(_req("a"), _Caller()))
        while not started.is_set():
            await asyncio.sleep(0.01)
        t0 = time.monotonic()
        health = await asyncio.wait_for(main.health(), timeout=0.2)
        assert health["ok"] is True and time.monotonic() - t0 < 0.2
        assert not run.done()  # the run was still going when health answered
        assert health["mind_runs_in_progress"] == {"live": False, "background": True}
        assert (await run).snapshot_hash == "a"
        assert (await main.health())["mind_runs_in_progress"] == {"live": False, "background": False}

    asyncio.run(_scenario())



@pytest.mark.parametrize("live", [False, True])
def test_runs_of_one_kind_stay_one_at_a_time(monkeypatch, live):
    async def _scenario():
        active = 0
        peak = 0
        lock = threading.Lock()

        def run(body):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.1)
            with lock:
                active -= 1
            return _done(body)

        monkeypatch.setattr(main, "_run_mind_sync", run)
        out = await asyncio.gather(*(main.mind_run(_req(i, live=live), _Caller()) for i in "abc"))
        assert [r.snapshot_hash for r in out] == ["a", "b", "c"] and peak == 1
        waits = [r.timing_ms_by_phase[main.SLOT_WAIT_KEY] for r in out]
        assert waits[0] < 50 and waits[1] >= 90 and waits[2] >= 190  # each stored how long it waited

    asyncio.run(_scenario())



def test_a_juniper_turn_is_tracked_from_the_worker_thread(monkeypatch):
    seen = []
    monkeypatch.setattr(main, "run_mind", lambda body, **kw: seen.append(main.JUNIPER_TURNS.active()) or _done(body))
    assert asyncio.run(main.mind_run(_req("a", live=True), _Caller())).ok
    assert seen == [True] and main.JUNIPER_TURNS.active() is False


def test_a_cancelled_request_keeps_the_next_run_waiting_for_its_thread(monkeypatch):
    async def _scenario():
        active = 0
        peak = 0
        lock = threading.Lock()
        first_started = threading.Event()

        def run(body):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            if body.correlation_id == "first":
                first_started.set()
            time.sleep(0.3)
            with lock:
                active -= 1
            return _done(body)

        monkeypatch.setattr(main, "_run_mind_sync", run)
        first = asyncio.create_task(main.mind_run(_req("first"), _Caller()))
        while not first_started.is_set():
            await asyncio.sleep(0.01)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert (await main.mind_run(_req("second"), _Caller())).snapshot_hash == "second"
        assert peak == 1


    asyncio.run(_scenario())


def test_a_juniper_turn_does_not_wait_behind_background_runs(monkeypatch):
    """Issue #5284: one background run in progress and one queued; her turn starts at once, beside them."""

    async def _scenario():
        order = []
        release = threading.Event()

        def run(body):
            order.append(body.correlation_id)
            if body.correlation_id.startswith("bg"):
                release.wait(5)
            return _done(body)

        monkeypatch.setattr(main, "_run_mind_sync", run)
        background = [asyncio.create_task(main.mind_run(_req(n), _Caller())) for n in ("bg1", "bg2")]
        while not order:
            await asyncio.sleep(0.01)
        try:
            hers = await asyncio.wait_for(main.mind_run(_req("hers", live=True), _Caller()), timeout=2)
            assert order == ["bg1", "hers"]  # bg2 still waits its turn
            assert hers.timing_ms_by_phase[main.SLOT_WAIT_KEY] < 50
        finally:
            release.set()
        await asyncio.gather(*background)
        assert order == ["bg1", "hers", "bg2"]

    asyncio.run(_scenario())


def test_a_run_whose_caller_left_before_it_started_is_never_run(monkeypatch):
    """Issue #5295: it must not call a model, and it must give the lane to the next run."""
    ran = []
    monkeypatch.setattr(main, "_run_mind_sync", lambda body: ran.append(body.correlation_id) or _done(body))

    async def _scenario():
        with pytest.raises(HTTPException) as gone:
            await main.mind_run(_req("gone"), _Caller(gone=True))
        assert gone.value.status_code == 499
        await asyncio.wait_for(main.mind_run(_req("next"), _Caller()), timeout=2)

    asyncio.run(_scenario())
    assert ran == ["next"]


@pytest.mark.parametrize("body_kb", [0, 300])
def test_a_caller_that_times_out_over_http_while_waiting_is_skipped(monkeypatch, body_kb):
    """The same over a real socket: an httpx read timeout, as orion-thought has, must reach is_disconnected().
    uvicorn stops reading a connection with more than 64 KB unread, so a large body is its own case."""
    ran = []
    release = threading.Event()

    def run(body):
        ran.append(body.correlation_id)
        if body.correlation_id == "first":
            release.wait(10)
        return _done(body)

    monkeypatch.setattr(main, "_run_mind_sync", run)

    async def _scenario():
        server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=0, lifespan="off", log_level="warning"))
        serving = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]

            async def post(name, timeout):
                payload = _req(name).model_dump(mode="json") | {"snapshot_inputs": {"user_text": "x" * 1024 * body_kb}}
                async with httpx.AsyncClient(timeout=timeout) as client:
                    return await client.post(f"http://127.0.0.1:{port}/v1/mind/run", json=payload)

            first = asyncio.create_task(post("first", 10))
            while not ran:
                await asyncio.sleep(0.01)
            with pytest.raises(httpx.ReadTimeout):
                await post("gave_up", 0.3)
            last = asyncio.create_task(post("last", 10))
            await asyncio.sleep(0.2)
            release.set()
            assert (await first).status_code == 200 and (await last).status_code == 200
            assert ran == ["first", "last"]
        finally:
            release.set()
            server.should_exit = True
            await serving

    asyncio.run(_scenario())

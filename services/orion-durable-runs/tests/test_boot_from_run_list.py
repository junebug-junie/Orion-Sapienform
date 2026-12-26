"""Boot finds unfinished work from run lists. It does not open every saved thread.

Live 2026-12-25 (issue #5903): after restart, `_sweep_heads` is empty, so the boot sweep
listed 15,595 checkpoint threads and `aget_tuple`d each head. 15,545 were `not_ours`
(admitted, situation, temporal-self). Unfinished was 0. The port stayed closed for
14 min 37 s. A SQL filter of those threads would still be a scan.

These tests fail on that walk: a finished or admitted thread must not be `aget_tuple`d
at boot, `GET /runs/unfinished` must not do a cold read of every thread, an unadmitted
unfinished run still resumes from the short list, and an in-flight admitted run still
resumes from `durable_admission_runs`.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import sys
from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip("langgraph")

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT), str(Path(__file__).resolve().parent)]

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from test_curiosity_graph_resume import _World, _request, _swap_fake_graph  # noqa: E402


FINISHED = "run-finished"
ADMITTED = "run-admitted"
STUCK = "run-stuck"
DUMMY_PREFIX = "finished-thread-"


def _runner(monkeypatch, saver, world, open_runs=None):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    monkeypatch.setenv("ORION_BUS_ENABLED", "false")
    import app.settings as settings_mod
    settings_mod._settings = None
    from app.runner import DurableRunner

    kwargs = {}
    if open_runs is not None:
        kwargs["open_runs"] = open_runs
    runner = DurableRunner(settings_mod.get_settings(), bus=None, checkpointer=saver, **kwargs)
    _swap_fake_graph(runner, world.deps(), saver)
    return runner


def _count_reads(saver) -> list[str]:
    reads: list[str] = []
    real = saver.aget_tuple

    async def counted(config):
        reads.append(str(config["configurable"]["thread_id"]))
        return await real(config)

    saver.aget_tuple = counted
    return reads


async def _settle(runner) -> None:
    await asyncio.gather(*runner._active.values(), return_exceptions=True)


async def _clone_thread(saver, source_id: str, new_id: str, *, admission: bool = False) -> None:
    """Copy one thread's newest checkpoint onto a new id. Optional admission mark."""
    tup = await saver.aget_tuple({"configurable": {"thread_id": source_id}})
    assert tup is not None
    checkpoint = copy.deepcopy(tup.checkpoint)
    checkpoint["id"] = str(uuid4())
    values = checkpoint.setdefault("channel_values", {})
    values["run_id"] = new_id
    if admission:
        values["admission"] = {"resource": "llm.route.agent"}
        values["workflow"] = "curiosity.investigate"
    cfg = {"configurable": {"thread_id": new_id, "checkpoint_ns": ""}}
    await saver.aput(cfg, checkpoint, tup.metadata or {}, {})


async def _plant_noise(saver, finished_id: str, n_finished: int) -> list[str]:
    ids = []
    for i in range(n_finished):
        thread_id = f"{DUMMY_PREFIX}{i}"
        await _clone_thread(saver, finished_id, thread_id)
        ids.append(thread_id)
    await _clone_thread(saver, finished_id, ADMITTED, admission=True)
    ids.append(ADMITTED)
    return ids


def test_boot_does_not_read_a_finished_or_admitted_thread(monkeypatch) -> None:
    """The live bug: boot opened every saved head, including finished and admitted ones."""

    async def scenario():
        saver, world = InMemorySaver(), _World()
        runner = _runner(monkeypatch, saver, world)
        await runner.start_run(_request(FINISHED))
        await _settle(runner)
        noise = await _plant_noise(saver, FINISHED, 40)
        reads = _count_reads(saver)
        await runner.resume_unfinished()
        opened = set(reads)
        assert FINISHED not in opened
        assert ADMITTED not in opened
        assert not (opened & set(noise))

    asyncio.run(scenario())


def test_unadmitted_unfinished_run_resumes_from_the_short_list(monkeypatch) -> None:
    """A run that died mid-graph is on the short list. Resume opens that id, not every save."""

    async def scenario():
        saver, world = InMemorySaver(), _World()
        runner = _runner(monkeypatch, saver, world)
        await runner.start_run(_request(FINISHED))
        await _settle(runner)
        noise = await _plant_noise(saver, FINISHED, 25)
        world.fail_journal_once = True
        await runner.start_run(_request(STUCK))
        await _settle(runner)
        listed = await runner.unfinished_threads()
        assert [(t, n) for t, n, *_ in listed] == [(STUCK, "journal")]

        reads = _count_reads(saver)
        counts = await runner.resume_unfinished()
        await _settle(runner)
        assert counts["resumed"] == 1
        # FINISHED journals once; STUCK fails journal once, then journals on resume.
        assert world.calls.count("journal") == 3
        opened = set(reads)
        assert STUCK in opened
        assert not (opened & set(noise))
        assert FINISHED not in opened
        assert await runner.unfinished_threads() == []

    asyncio.run(scenario())


def test_get_runs_unfinished_does_not_cold_read_every_thread(monkeypatch) -> None:
    """GET /runs/unfinished used the same cold walk as boot. It must not."""

    async def scenario():
        saver, world = InMemorySaver(), _World()
        runner = _runner(monkeypatch, saver, world)
        await runner.start_run(_request(FINISHED))
        await _settle(runner)
        noise = await _plant_noise(saver, FINISHED, 30)
        world.fail_journal_once = True
        await runner.start_run(_request(STUCK))
        await _settle(runner)

        import app.main as main_mod
        main_mod.runner = runner
        reads = _count_reads(saver)
        body = await main_mod.unfinished()
        assert [row["thread_id"] for row in body["threads"]] == [STUCK]
        opened = set(reads)
        assert not (opened & set(noise))
        assert FINISHED not in opened
        assert ADMITTED not in opened

    asyncio.run(scenario())


def test_lifespan_does_not_await_a_checkpoint_sweep() -> None:
    import app.main as main_mod

    source = inspect.getsource(main_mod.lifespan)
    # Resume still runs, but as a background task. Lifespan must not await it before serving.
    assert "async def _resume_on_boot" in source
    assert source.index("async def _resume_on_boot") < source.index("await runner.resume_unfinished()")
    assert "_resume_boot_task = asyncio.create_task(_resume_on_boot()" in source
    shutdown = inspect.getsource(main_mod.lifespan)
    assert "_resume_boot_task.cancel()" in shutdown
    # Admission still starts; GPU-booked unfinished work is list_pending, not the sweep.
    assert "admission.run" in source or "_admission_task" in source


def test_in_flight_admitted_run_still_resumes_from_the_admission_list(monkeypatch) -> None:
    """GPU-booked unfinished work is `durable_admission_runs` where terminal IS NULL.

    The runner sweep must not be the thing that finds it. AdmissionRuntime.reconcile
    reads list_pending and drives that run id.
    """
    from types import SimpleNamespace

    from orion.durable_runs.registry_store import DurableRunRegistryStore
    from app.admission_runtime import AdmissionRuntime
    import app.settings as settings_mod

    source = inspect.getsource(DurableRunRegistryStore.list_pending)
    assert "terminal IS NULL" in source

    async def scenario():
        saver, world = InMemorySaver(), _World()
        runner = _runner(monkeypatch, saver, world)
        await runner.start_run(_request(FINISHED))
        await _settle(runner)
        await _clone_thread(saver, FINISHED, ADMITTED, admission=True)

        pending = [{"run_id": ADMITTED, "terminal": None, "control": None,
                    "request": {"workflow": "curiosity.investigate"}}]
        driven: list[str] = []

        class Store:
            async def list_pending(self, limit=100):
                return list(pending)

            async def abandons_pending(self, limit=100):
                return []

            async def outreach_holds_pending(self, max_age_seconds):
                return []

            async def pending_outbox(self, limit=100):
                return []

        settings_mod._settings = None
        settings = settings_mod.get_settings()
        holds = SimpleNamespace(hold_ttl_sec=90.0)
        rt = AdmissionRuntime(settings, runner, pool=None, store=Store(), holds=holds)

        async def drive(row):
            driven.append(row["run_id"])

        rt._drive = drive
        reads = _count_reads(saver)
        await runner.resume_unfinished()
        await rt.reconcile()
        await asyncio.sleep(0)
        if rt.active:
            await asyncio.gather(*rt.active.values(), return_exceptions=True)
        assert driven == [ADMITTED]
        assert ADMITTED not in set(reads)

    asyncio.run(scenario())


def test_a_run_inserted_before_its_first_save_is_still_unfinished(monkeypatch) -> None:
    """start_run inserts before the drive. A kill before the first checkpoint still leaves the id."""

    async def scenario():
        saver, world = InMemorySaver(), _World()
        runner = _runner(monkeypatch, saver, world)
        await runner._open_runs.record_start("run-new", "curiosity.investigate")
        listed = await runner.unfinished_threads()
        assert [(t, n) for t, n, *_ in listed] == [("run-new", "harness_turn")]

    asyncio.run(scenario())


def test_a_run_that_died_between_two_saves_is_still_on_the_short_list(monkeypatch) -> None:
    """Issue #5801: writes saved, next checkpoint not. Discovery is the list, then that id."""
    from test_run_stopped_between_writes_and_checkpoint import (
        RUN, _StopsBetween, _drive_into_the_gap, _killed_there, _runner as gap_runner, _settle as gap_settle,
    )

    async def scenario():
        saver, world = _StopsBetween("harness_turn"), _World()
        runner, _events = gap_runner(monkeypatch, saver, world)
        await _drive_into_the_gap(runner, saver)
        runner, _events, world = await _killed_there(monkeypatch, runner, saver)
        listed = await runner.unfinished_threads()
        assert [t for t, *_ in listed] == [RUN]
        assert (await runner.resume_unfinished())["resumed"] == 1
        await gap_settle(runner)

    asyncio.run(scenario())

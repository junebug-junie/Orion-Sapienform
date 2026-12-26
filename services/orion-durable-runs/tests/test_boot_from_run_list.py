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
import os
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


DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
OPEN_RUNS_SQL = REPO_ROOT / "services/orion-sql-db/manual_migration_durable_runner_open_runs_v1.sql"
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


# --- Orion's review of PR #5970: one driver per run id, and a list write that fails ---


def _record_events(runner) -> list[tuple[str, str]]:
    events: list[tuple[str, str]] = []
    real = runner._emit_state

    async def emit(state, *, node, status, **kw):
        events.append((status, str((kw.get("detail") or {}).get("error") or "")))
        await real(state, node=node, status=status, **kw)

    runner._emit_state = emit
    return events


def test_a_request_that_lands_while_boot_resumes_the_same_run_drives_it_once(monkeypatch) -> None:
    async def scenario():
        saver, world = InMemorySaver(), _World(fail_journal_once=True)
        runner = _runner(monkeypatch, saver, world)
        await runner.start_run(_request(STUCK))
        await _settle(runner)
        events = _record_events(runner)
        reading, go_on, real = asyncio.Event(), asyncio.Event(), runner._resume_one

        async def held(*args):
            reading.set()
            await go_on.wait()
            return await real(*args)

        runner._resume_one = held
        boot = asyncio.create_task(runner.resume_unfinished())
        await asyncio.wait_for(reading.wait(), 5)
        await runner.start_run(_request(STUCK))      # the port is open: the same id is asked for mid-list
        assert runner._active == {}
        go_on.set()
        assert (await boot)["resumed"] == 1
        await _settle(runner)
        assert world.calls.count("journal") == 2      # the failed try, then one resume
        assert [s for s, _ in events].count("resumed") == 2                # pickup, and the first step after it
        assert [s for s, _ in events].count("completed") == 1

    asyncio.run(scenario())


def test_a_sweep_between_the_insert_and_the_drive_leaves_the_new_run_alone(monkeypatch) -> None:
    """Without the claim the sweep drove the id with no input, and the real start then found it "already active"."""

    async def scenario():
        saver, world = InMemorySaver(), _World()
        runner = _runner(monkeypatch, saver, world)
        real = runner._open_runs.record_start
        swept: list[dict] = []

        async def insert_then_sweep(*args):
            await real(*args)
            swept.append(await runner.resume_unfinished())

        runner._open_runs.record_start = insert_then_sweep
        await runner.start_run(_request("run-new"))
        await _settle(runner)
        assert swept == [{"resumed": 0, "abandoned": 0, "active": 1}]
        assert world.calls == ["turn:1", "read", "row", "journal"]
        assert await runner.unfinished_threads() == []

    asyncio.run(scenario())


@pytest.mark.parametrize("down_at", ["list", "read"])
def test_a_run_that_cannot_be_read_or_listed_is_refused_with_a_failed_event(monkeypatch, down_at) -> None:
    async def scenario():
        saver, world = InMemorySaver(), _World()
        runner = _runner(monkeypatch, saver, world)
        events = _record_events(runner)

        async def down(*_args):
            raise ConnectionError("database away")

        if down_at == "list":
            runner._open_runs.record_start = down
        else:
            saver.aget_tuple = down
        await runner.start_run(_request("run-refused"))
        assert runner._active == {} and world.calls == []
        why = "open_run_not_recorded" if down_at == "list" else "run_state_not_read"
        assert events == [("failed", f"{why}: ConnectionError: database away")]
        assert not runner._claimed("run-refused")      # it can be asked for again

    asyncio.run(scenario())


@pytest.mark.parametrize("broken", ["mark", "read"])
def test_a_finished_run_whose_mark_fails_is_reported_once_and_never_driven_again(monkeypatch, broken) -> None:
    """The row stays listed until a sweep can mark it. The end is in the checkpoint, so no step runs twice, and the
    other runs on the list are still resumed."""

    async def scenario():
        saver, world = InMemorySaver(), _World()
        runner = _runner(monkeypatch, saver, world)
        events = _record_events(runner)
        real_mark, real_check = runner._open_runs.mark_terminal, runner._mark_if_ended

        async def down(*_args):
            raise ConnectionError("database away")

        if broken == "mark":
            runner._open_runs.mark_terminal = down
        else:
            async def unread(spec, run_id):
                real_read, spec.graph.aget_state = spec.graph.aget_state, down
                try:
                    await real_check(spec, run_id)
                finally:
                    spec.graph.aget_state = real_read

            runner._mark_if_ended = unread
        await runner.start_run(_request(FINISHED))
        await _settle(runner)
        assert [s for s, _ in events].count("completed") == 1
        assert [r["run_id"] for r in await runner._open_runs.list_unfinished()] == [FINISHED]

        runner._open_runs.mark_terminal = down
        world.fail_journal_once = True
        await runner.start_run(_request(STUCK))
        await _settle(runner)
        calls = list(world.calls)
        assert (await runner.resume_unfinished())["resumed"] == 1      # STUCK, past the row that cannot be marked
        await _settle(runner)
        assert world.calls == calls + ["journal"]
        assert [r["run_id"] for r in await runner._open_runs.list_unfinished()] == [FINISHED, STUCK]

        runner._open_runs.mark_terminal = real_mark
        assert (await runner.resume_unfinished())["resumed"] == 0
        assert world.calls == calls + ["journal"]
        assert [s for s, _ in events].count("completed") == 2      # one for each run
        assert await runner._open_runs.list_unfinished() == []

    asyncio.run(scenario())


def test_a_listed_run_with_no_save_ends_once_with_a_receipt(monkeypatch) -> None:
    """Killed between the insert and the first save. There is no brief to run from: driving it failed at every sweep."""

    async def scenario():
        saver, world = InMemorySaver(), _World()
        runner = _runner(monkeypatch, saver, world)
        events = _record_events(runner)
        await runner._open_runs.record_start("run-new", "curiosity.investigate")
        assert await runner.resume_unfinished() == {"resumed": 0, "abandoned": 1, "active": 0}
        assert await runner.resume_unfinished() == {"resumed": 0, "abandoned": 0, "active": 0}
        assert [s for s, _ in events] == ["abandoned"] and world.calls == []
        await runner.start_run(_request("run-new"))      # asked for again: listed again, and it runs
        assert [r["run_id"] for r in await runner._open_runs.list_unfinished()] == ["run-new"]
        await _settle(runner)
        assert world.calls == ["turn:1", "read", "row", "journal"]
        # A later try of the same id that dies the same way is said again.
        world.calls.clear()
        events.clear()
        await runner._listed(runner._spec_for("curiosity.investigate"), _request("run-new"), {}, "harness_turn", terminal=True)
        saver.storage.clear()
        assert (await runner.resume_unfinished())["abandoned"] == 1
        assert [s for s, _ in events] == ["abandoned"] and world.calls == []

    asyncio.run(scenario())


def test_a_request_that_lands_while_its_unsaved_run_is_being_ended_still_runs(monkeypatch) -> None:
    async def scenario():
        saver, world = InMemorySaver(), _World()
        runner = _runner(monkeypatch, saver, world)
        await runner._open_runs.record_start("run-new", "curiosity.investigate")
        real = runner._open_runs.mark_terminal

        async def asked_again_then_mark(run_id, status):
            if not world.calls:
                await runner.start_run(_request(run_id))      # the asker sends it again, with its brief
            await real(run_id, status)

        runner._open_runs.mark_terminal = asked_again_then_mark
        assert (await runner.resume_unfinished())["abandoned"] == 1
        assert "run-new" in runner._active
        await _settle(runner)
        assert world.calls == ["turn:1", "read", "row", "journal"]
        assert runner._asked_again == {} and await runner._open_runs.list_unfinished() == []

    asyncio.run(scenario())


def test_the_live_runner_keeps_its_list_in_postgres_whatever_the_saver_is(monkeypatch) -> None:
    import app.main as main_mod
    from orion.durable_runs.open_run_store import PostgresOpenRunStore

    pool = object()
    monkeypatch.setattr(main_mod, "_checkpointer_cm", pool)
    runner = main_mod._build_runner(InMemorySaver())      # a saver with no `conn`
    assert type(runner._open_runs) is PostgresOpenRunStore and runner._open_runs.pool is pool


def test_boot_stops_before_any_run_is_driven_when_the_list_is_not_ready(monkeypatch) -> None:
    import app.admission_runtime as admission_mod
    import app.main as main_mod
    import app.runner as runner_mod

    class Store:
        async def ensure_ready(self) -> None:
            raise PermissionError("durable_runner_open_runs: this login lacks INSERT")

    class Quiet:
        _open_runs = Store()

        def __init__(self, *_a, **_k) -> None: ...
        async def start_background(self) -> None: ...

    async def opened():
        return object()

    def built(*_a, **_k):
        raise AssertionError("admission was built before the list was checked")

    for key, value in dict(enabled=True, orion_bus_enabled=False, admission_enabled=True).items():
        monkeypatch.setattr(main_mod._settings, key, value)
    monkeypatch.setattr(main_mod, "HeartbeatOnly", Quiet)
    monkeypatch.setattr(main_mod, "_open_checkpointer", opened)
    monkeypatch.setattr(main_mod, "_checkpointer_cm", None)
    monkeypatch.setattr(main_mod, "runner", None)
    monkeypatch.setattr(main_mod, "heartbeat", None)
    monkeypatch.setattr(runner_mod, "DurableRunner", Quiet)
    monkeypatch.setattr(admission_mod, "AdmissionRuntime", built)

    async def go() -> None:
        async with main_mod.lifespan(main_mod.app):
            raise AssertionError("the service started")

    with pytest.raises(PermissionError, match="lacks INSERT"):
        asyncio.run(go())


@pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
def test_on_postgres_boot_refuses_a_list_it_cannot_write_and_a_second_ask_is_listed_again() -> None:
    from psycopg import AsyncConnection, errors
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    from orion.durable_runs.open_run_store import PostgresOpenRunStore

    async def scenario():
        name = "open_runs_" + uuid4().hex[:10]
        options = f"-c search_path={name}"

        def pool_as(extra: str = ""):
            return AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False, kwargs={
                "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row, "options": options + extra})

        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{name}"')
            await conn.execute(f'CREATE ROLE "{name}"')
            await conn.execute(f'GRANT USAGE ON SCHEMA "{name}" TO "{name}"')
            try:
                async with pool_as() as pool, pool_as(f" -c role={name}") as limited:
                    store, login = PostgresOpenRunStore(pool), PostgresOpenRunStore(limited)
                    with pytest.raises(errors.UndefinedTable):
                        await store.ensure_ready()
                    await conn.execute(f'SET search_path TO "{name}"')
                    await conn.execute(OPEN_RUNS_SQL.read_text(), prepare=False)
                    await store.ensure_ready()
                    with pytest.raises(errors.InsufficientPrivilege):      # migration in, grant not
                        await login.ensure_ready()
                    await conn.execute(f'GRANT SELECT ON durable_runner_open_runs TO "{name}"')
                    with pytest.raises(PermissionError, match="INSERT, UPDATE"):
                        await login.ensure_ready()
                    await conn.execute(f'GRANT INSERT, UPDATE ON durable_runner_open_runs TO "{name}"')
                    await login.ensure_ready()

                    await login.record_start("run-1", "curiosity.investigate")
                    first = (await login.list_unfinished())[0]["started_at"]
                    await login.record_start("run-1", "curiosity.investigate")
                    assert [r["started_at"] for r in await login.list_unfinished()] == [first]
                    await login.mark_terminal("run-1", "abandoned")
                    assert await login.list_unfinished() == []
                    await login.record_start("run-1", "curiosity.investigate")
                    assert (await login.list_unfinished())[0]["started_at"] > first
            finally:
                await conn.execute(f'DROP SCHEMA "{name}" CASCADE')
                await conn.execute(f'DROP OWNED BY "{name}"')
                await conn.execute(f'DROP ROLE "{name}"')

    asyncio.run(scenario())

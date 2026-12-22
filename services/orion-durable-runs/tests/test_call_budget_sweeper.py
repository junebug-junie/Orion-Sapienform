"""The model-call sweeper: orphaned slots go back, old refusals go away, a bad pass never stops the loop (issue #5619)."""

from __future__ import annotations

import asyncio
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import DSN, REPO_ROOT, pytestmark as needs_postgres  # noqa: E402

from app import call_budget_sweeper as sweeper  # noqa: E402
from app.settings import Settings  # noqa: E402
from orion.exploration.call_budget import CallBudgetConfig, PostgresCallBudget  # noqa: E402

NOW = datetime.now(timezone.utc).replace(microsecond=0)
REPORT = {"at": NOW.isoformat(), "refunded": 2, "hourly_refunded": 1, "unclaimed_refunded": 1, "sent_counted": 0,
          "refusals_pruned": 3, "prune_error": None}


def drive(loop: sweeper.CallBudgetSweeper, passes: int) -> None:
    """Run the loop until the runner has been called ``passes`` times, then stop it."""
    async def scenario() -> None:
        stop, runner, seen = asyncio.Event(), loop._runner, 0
        running = asyncio.get_running_loop()

        def counted(dsn: str):
            nonlocal seen
            seen += 1
            if seen >= passes:
                running.call_soon_threadsafe(stop.set)
            return runner(dsn)

        loop._runner = counted
        await asyncio.wait_for(loop.run_forever(stop), timeout=5)
        assert seen == passes
    asyncio.run(scenario())


def test_the_first_pass_runs_at_boot_not_after_the_interval() -> None:
    loop = sweeper.CallBudgetSweeper("dsn", interval_sec=3600, runner=lambda dsn: dict(REPORT))
    drive(loop, 1)
    assert loop.health() == {"enabled": True, "interval_sec": 3600, "passes": 1, "refunded_total": 2,
                             "last": REPORT, "last_error": None}


def test_a_failed_pass_is_said_and_the_next_one_still_runs() -> None:
    results = [RuntimeError("database is away"), dict(REPORT)]

    def runner(dsn: str):
        out = results.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    loop = sweeper.CallBudgetSweeper("dsn", interval_sec=0.01, runner=runner)
    asyncio.run(loop.tick())
    assert (loop.passes, loop.last_error) == (0, "RuntimeError: database is away")
    drive(loop, 1)
    assert (loop.passes, loop.last_error) == (1, None)


def test_a_failed_prune_keeps_the_sweep_and_shows_on_health() -> None:
    bad = REPORT | {"refusals_pruned": None, "prune_error": "InsufficientPrivilege: no DELETE"}
    loop = sweeper.CallBudgetSweeper("dsn", runner=lambda dsn: bad)
    asyncio.run(loop.tick())
    assert (loop.passes, loop.refunded_total, loop.last_error) == (1, 2, "InsufficientPrivilege: no DELETE")


@pytest.mark.parametrize("enabled", [False, True])
def test_main_starts_it_shows_it_on_health_and_cancels_it(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/none")
    import app.runner as runner_mod
    from app import main

    seen: list[str] = []

    class Quiet:
        active_run_ids: list[str] = []

        def __init__(self, *_a, **_k) -> None: ...
        async def start_background(self) -> None: ...
        async def stop(self) -> None: ...

        async def sweep_forever(self, stop: asyncio.Event) -> None:
            await stop.wait()

    class Loop(sweeper.CallBudgetSweeper):
        async def run_forever(self, stop: asyncio.Event) -> None:
            seen.append("started")
            try:
                await asyncio.Event().wait()     # only a cancel ends it
            except asyncio.CancelledError:
                seen.append("cancelled")
                raise

    async def no_pool() -> object:
        return object()

    for key, value in dict(enabled=True, orion_bus_enabled=False, resume_on_boot=False, admission_enabled=False,
                           situation_graph_enabled=False, temporal_self_enabled=False, personality_enabled=False,
                           checkpoint_prune_mode="off", call_budget_sweeper_enabled=enabled).items():
        monkeypatch.setattr(main._settings, key, value)
    monkeypatch.setattr(main, "HeartbeatOnly", Quiet)
    monkeypatch.setattr(main, "_open_checkpointer", no_pool)
    monkeypatch.setattr(main, "_checkpoint_dsn", lambda: "dsn")
    monkeypatch.setattr(main, "_checkpointer_cm", None)
    monkeypatch.setattr(main, "call_budget_sweeper", None)
    monkeypatch.setattr(main, "_call_budget_sweeper_task", None)
    monkeypatch.setattr(runner_mod, "DurableRunner", Quiet)
    monkeypatch.setattr(sweeper, "CallBudgetSweeper", Loop)

    async def go() -> dict:
        async with main.lifespan(main.app):
            await asyncio.sleep(0.01)
            body = await main.health()
        await asyncio.sleep(0.01)
        return body

    body = asyncio.run(go())
    assert body["call_budget_sweeper"]["enabled"] is enabled
    assert body["model_call_exploration_share"] == main._settings.exploration_call_share
    assert seen == (["started", "cancelled"] if enabled else [])


def test_the_settings_ship_the_sweeper_on_and_the_share_at_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("MODEL_CALL_SWEEPER_ENABLED", "MODEL_CALL_EXPLORATION_SHARE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/none")
    s = Settings(_env_file=None)
    assert (s.call_budget_sweeper_enabled, s.exploration_call_share) == (True, 0)
    for bad in ("-1", "121"):
        monkeypatch.setenv("MODEL_CALL_EXPLORATION_SHARE", bad)
        with pytest.raises(ValidationError):
            Settings(_env_file=None)


# --- real Postgres ----------------------------------------------------------------------------------------------


def _statements(name: str) -> list[str]:
    text = (REPO_ROOT / "services/orion-sql-db" / name).read_text()
    code = "\n".join(ln.split("--", 1)[0] for ln in text.splitlines())
    return [s.strip() for s in code.split(";") if s.strip()]


@contextmanager
def counter_db():
    """A throwaway schema holding the counter (v1 to v3) and the run registry."""
    import psycopg

    schema = "call_budget_sweeper_test"
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        conn.execute(f"CREATE SCHEMA {schema}")
        conn.execute(f"SET search_path TO {schema}")
        try:
            for version in ("v1", "v2", "v3"):
                for stmt in _statements(f"manual_migration_model_call_budget_{version}.sql"):
                    conn.execute(stmt.replace("public.", f"{schema}."))
            conn.execute("CREATE TABLE durable_admission_runs (run_id text PRIMARY KEY, terminal text)")

            @contextmanager
            def connect(dsn: str):
                with psycopg.connect(dsn, autocommit=True) as own:
                    own.execute(f"SET search_path TO {schema}")
                    yield own

            yield conn, connect
        finally:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


@needs_postgres
def test_real_postgres_pass_asks_the_run_registry_and_prunes_old_refusals() -> None:
    with counter_db() as (conn, connect):
        conn.execute("INSERT INTO durable_admission_runs VALUES ('done', 'completed'), ('running', NULL)")
        store = PostgresCallBudget(conn, CallBudgetConfig(exploration_share=0))

        def plan(run_id: str, age: timedelta) -> str:
            made = store.reserve_planned_calls("replicant", band=3, count=1, now=NOW - age, plan_batch_id=run_id)
            assert made.allowed
            return made.call_ids[0]

        given_back = {
            "finished run": plan("done", timedelta(minutes=1)),
            "unknown run past 4 h": plan("never-seen-old", timedelta(hours=5)),
        }
        kept = {
            "live run past 4 h": plan("running", timedelta(hours=6)),
            "unknown run, young": plan("never-seen-new", timedelta(hours=1)),
        }
        one_shot = store.reserve_call("replicant", band=2, now=NOW - timedelta(minutes=32), caller_ref="died")
        in_flight = store.reserve_call("replicant", band=2, now=NOW - timedelta(minutes=5), caller_ref="busy")
        assert store.reserve_call("explorer", band=2, now=NOW - timedelta(days=8), caller_ref="old").allowed is False
        assert store.reserve_call("explorer", band=2, now=NOW, caller_ref="new").allowed is False

        report = sweeper.run_once(DSN, connect=connect, now=NOW)

        assert report == {"at": NOW.isoformat(), "refunded": 3, "hourly_refunded": 1, "unclaimed_refunded": 2,
                          "sent_counted": 0, "refusals_pruned": 1, "prune_error": None}
        state = dict(conn.execute("SELECT call_id, status FROM model_call_budget_event").fetchall())
        assert {k: state[v] for k, v in given_back.items()} == dict.fromkeys(given_back, "refunded")
        assert {k: state[v] for k, v in kept.items()} == dict.fromkeys(kept, "reserved")
        assert (state[one_shot.call_id], state[in_flight.call_id]) == ("refunded", "reserved")
        assert conn.execute("SELECT caller_ref FROM model_call_budget_refusal").fetchall() == [("new",)]
        assert sweeper.run_once(DSN, connect=connect, now=NOW)["refunded"] == 0


@needs_postgres
def test_real_postgres_a_prune_that_fails_does_not_undo_the_sweep() -> None:
    with counter_db() as (conn, connect):
        store = PostgresCallBudget(conn, CallBudgetConfig())
        lost = store.reserve_call("replicant", band=2, now=NOW - timedelta(minutes=32), caller_ref="died")
        conn.execute("DROP TABLE model_call_budget_refusal")
        report = sweeper.run_once(DSN, connect=connect, now=NOW)
        assert report["refunded"] == 1 and report["refusals_pruned"] is None
        assert report["prune_error"].startswith("UndefinedTable")
        assert conn.execute("SELECT status FROM model_call_budget_event WHERE call_id = %s",
                            (lost.call_id,)).fetchone() == ("refunded",)


@needs_postgres
def test_real_postgres_the_default_connection_autocommits() -> None:
    with sweeper._connect(DSN) as conn:
        assert conn.autocommit is True and conn.execute("SELECT 1").fetchone() == (1,)

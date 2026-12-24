"""integration.measure on the service side: its own process, the graph, the store, the weekly clock, the front door and its own
place among the drivers (issue #3296, patch 3). No database: the child is a stand-in, or the real one is not started."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("langgraph")

SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(SERVICE_ROOT), str(Path(__file__).resolve().parent)]

from langgraph.checkpoint.memory import InMemorySaver

from app import integration_measure_child as child
from app import integration_measure_clock as clock
from app import integration_measure_graph as graph_mod
from app.integration_measure_graph import (
    IntegrationMeasureDeps, MeasureFailed, build_integration_measure_graph, finish_detail, run_measure_process,
)
from app.integration_measure_store import COLUMNS, INSERT_SQL, store_measure
from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.integration_measure import INTEGRATION_MEASURE_SKILL, IntegrationMeasureV1, run_id_for, window_bounds

END = date(2026, 12, 28)
NOW = datetime(2026, 12, 28, 14, tzinfo=timezone.utc)
FOUND = {"outcome": "none_seen", "sentence": "No integration seen: made up.", "size_bits_per_step": 0.002, "size_low": -0.001,
         "size_high": 0.005, "weakest_cut": "prime | seeing", "p_real": 0.6, "detectable": "made up", "detectable_multiplier": 1.5,
         "detectable_bits_per_step": 0.03, "parts_used": ["prime", "seeing"], "controls_runs": 100, "spec_revision": "r",
         "parts_hash": "h", "code_revision": "sha256:x"}


def request(end=END, **over) -> DurableRunRequestV1:
    body = {"run_id": run_id_for(end), "workflow": "integration.measure", "correlation_id": run_id_for(end),
            "brief": {"integration_measure": "integration.measure", "window_end": end.isoformat()},
            "admission": {"resource": "llm.route.agent", "preferred_lane": "agent"}}
    return DurableRunRequestV1.model_validate({**body, **over})


# --- the process ------------------------------------------------------------------------------------------


def go(script: str, limit: float = 20.0):
    return asyncio.run(run_measure_process(END, dsn="made-up", workers=2, time_limit_sec=limit, command=(sys.executable, "-c", script)))


def test_the_process_gets_its_order_and_its_answer_comes_back():
    out = go("import json,sys; a=json.load(sys.stdin); print('a line for the log', file=sys.stderr); print(json.dumps({'asked': a}))")
    assert out == {"asked": {"dsn": "made-up", "window_end": "2026-12-28", "workers": 2}}


@pytest.mark.parametrize("script,why", [
    ("import sys; sys.stdin.read(); raise SystemExit('read failed: permission denied')", "exit 1: read failed: permission denied"),
    ("import sys; sys.stdin.read(); print('not json')", "could not be read"),
])
def test_a_process_that_breaks_is_a_failure_with_its_last_words(script, why):
    with pytest.raises(MeasureFailed, match=why):
        go(script)


def test_the_real_command_starts_and_a_database_that_is_away_is_a_failure_not_a_row():
    """The command the service runs, unmocked, as far as its first read. The port is closed: nothing is read."""
    with pytest.raises(MeasureFailed, match="connection"):
        asyncio.run(run_measure_process(END, dsn="postgresql://nobody@127.0.0.1:1/none?connect_timeout=2", workers=1, time_limit_sec=120.0))


def gone(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


@pytest.mark.parametrize("how", ["time limit", "cancel"])
def test_the_whole_process_group_dies_at_the_limit_and_on_a_cancel(tmp_path, how):
    """The workers are the child's children: killing only the child would leave them burning CPU for hours."""
    pids = tmp_path / "pids"
    script = ("import os,subprocess,sys,time; sys.stdin.read(); p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
              f"open({str(pids)!r}+'.t','w').write(f'{{os.getpid()}} {{p.pid}}'); os.rename({str(pids)!r}+'.t',{str(pids)!r}); time.sleep(60)")

    async def main():
        task = asyncio.create_task(run_measure_process(END, dsn="", workers=1, time_limit_sec=8.0 if how == "time limit" else 60.0,
                                                       command=(sys.executable, "-c", script)))
        while not pids.exists():
            await asyncio.sleep(0.05)
            assert not task.done()
        begun = time.monotonic()
        if how == "cancel":
            task.cancel()
        with pytest.raises(asyncio.TimeoutError if how == "time limit" else asyncio.CancelledError):
            await task
        # A worker left alive holds the pipes, so the wait would last until it ends by itself, 60 s on.
        assert time.monotonic() - begun < 40, "the run waited for a worker that was not killed"
        for _ in range(100):
            if all(gone(int(p)) for p in pids.read_text().split()):
                return
            await asyncio.sleep(0.05)
        pytest.fail("a process outlived the run")
    asyncio.run(main())


def test_the_child_lowers_its_priority_and_hands_the_worker_count_on(monkeypatch, capsys):
    from io import StringIO

    from orion.substrate import integration_measure as im
    from orion.substrate import integration_rung_load as load

    seen = {}
    monkeypatch.setattr(os, "nice", lambda n: seen.setdefault("nice", n))
    monkeypatch.setattr(load, "pool_runner", lambda world, workers: seen.setdefault("workers", workers))
    monkeypatch.setattr(im, "measure", lambda read, end, *, runner, say: (runner("world"), {"window": end.isoformat()})[1])
    monkeypatch.setattr(sys, "stdin", StringIO(json.dumps({"dsn": "x", "window_end": "2026-12-28", "workers": 2})))
    assert child.main() == 0
    said = json.loads(capsys.readouterr().out)
    assert said.pop("wall_sec") >= 0 and said.pop("cpu_sec") > 0
    assert seen == {"nice": 19, "workers": 2} and said == {"window": "2026-12-28"}


def test_the_reader_is_read_only_and_answers_like_psql():
    asked = {}

    class Conn:
        def __enter__(self): return self
        def __exit__(self, *a): asked["closed"] = True
        def execute(self, sql): asked["sql"] = sql; return self
        def fetchall(self): return [("a", None, True, False, 1.5, 3)]

    read = child.reader("dsn", connect=lambda dsn, options: asked.update(dsn=dsn, options=options) or Conn())
    assert read("SELECT 'x%'") == [["a", "", "t", "f", "1.5", "3"]]
    assert "default_transaction_read_only=on" in asked["options"] and "timezone=UTC" in asked["options"] and asked["closed"]


# --- the graph --------------------------------------------------------------------------------------------


class Admission:
    def __init__(self): self.reasons = []
    async def release(self, state, reason): self.reasons.append(reason); return {}


class Table:
    def __init__(self, down=0): self.rows, self.down = {}, down
    async def store(self, row):
        if self.down:
            self.down -= 1
            raise RuntimeError("the database is away")
        return self.rows.setdefault(row.run_id, row) is row


def lifecycle(answers, table=None, saver=None, *, state=True):
    """Runs the graph with a child that gives one answer a try. Returns (state, table, tries, sleeps, admission)."""
    table, tries, sleeps, admission = table or Table(), [], [], Admission()

    async def run_child(end):
        tries.append(end)
        a = answers[min(len(tries), len(answers)) - 1]
        if isinstance(a, BaseException):
            raise a
        return a

    async def sleep(sec): sleeps.append(sec)

    deps = IntegrationMeasureDeps(run_child=run_child, store=table.store, time_limit_sec=43200.0, now=lambda: NOW, sleep=sleep)
    graph = build_integration_measure_graph(admission, saver or InMemorySaver(), deps=deps)
    first = {"run_id": run_id_for(END), "brief": request().brief.model_dump(mode="json"), "status": "queued"} if state else None
    out = asyncio.run(graph.ainvoke(first, {"configurable": {"thread_id": "t"}}))
    return out, table, tries, sleeps, admission


def test_one_run_gives_one_row_and_a_repeat_of_it_writes_nothing():
    out, table, tries, sleeps, admission = lifecycle([FOUND])
    [row] = table.rows.values()
    assert out["status"] == "completed" and out["stored"] and row.run_id == "integration-measure-20261228" and row.finished_at == NOW
    assert (row.window_start, row.window_end) == window_bounds(END) and tries == [END] and admission.reasons == ["completed"]
    assert finish_detail(out) == {"line": "integration_measure", "window_end": "2026-12-28", "outcome": "none_seen", "tries": 1, "stored": True}
    again = lifecycle([{**FOUND, "p_real": 0.99}], table)[0]
    assert again["stored"] is False and [r.p_real for r in table.rows.values()] == [0.6]  # the first row stands


def test_a_failed_try_waits_and_is_tried_again_then_the_row_says_why():
    ok = lifecycle([MeasureFailed("exit 1: the read broke"), FOUND])
    assert ok[1].rows and ok[0]["outcome"] == "none_seen" and ok[3] == [600.0] and len(ok[2]) == 2
    out, table, tries, sleeps, _ = lifecycle([MeasureFailed("exit 1: permission denied for table x")])
    [row] = table.rows.values()
    assert len(tries) == 5 and sleeps == [600.0, 3600.0, 10800.0, 21600.0] and out["status"] == "completed"
    assert row.outcome == "could_not_measure" and "failed 5 times" in row.why and "permission denied for table x" in row.why
    assert row.size_bits_per_step is None and row.parts_hash == "af1e21cb88478157"


def test_a_process_that_cannot_start_is_a_failed_try_not_a_lost_week():
    from app.integration_measure_graph import run_measure_process

    with pytest.raises(MeasureFailed, match="could not start: FileNotFoundError"):
        asyncio.run(run_measure_process(END, dsn="made-up", workers=2, time_limit_sec=5.0, command=("/no/such/program",)))


def test_the_time_limit_is_a_reason_and_is_not_tried_again():
    _, table, tries, _, _ = lifecycle([asyncio.TimeoutError()])
    [row] = table.rows.values()
    assert len(tries) == 1 and row.outcome == "could_not_measure" and "time limit of 12.0 hours" in row.why


def test_a_result_that_breaks_the_contract_never_becomes_a_row_with_a_number():
    _, table, tries, _, _ = lifecycle([{**FOUND, "size_low": None}])
    [row] = table.rows.values()
    assert len(tries) == 5 and row.outcome == "could_not_measure" and "a measured row needs its size" in row.why


def test_a_row_that_could_not_be_stored_is_stored_later_without_measuring_again(caplog):
    saver, table = InMemorySaver(), Table(down=1)
    with pytest.raises(RuntimeError, match="database is away"):
        lifecycle([FOUND], table, saver)
    assert "integration_measure_row_would_not_store run=integration-measure-20261228 outcome=none_seen" in caplog.text
    out, _, tries, _, _ = lifecycle([FOUND], table, saver, state=False)  # the driver resumes from the checkpoint
    assert out["status"] == "completed" and tries == [] and len(table.rows) == 1


def test_a_restart_in_the_middle_measures_again_and_still_writes_one_row():
    saver, table = InMemorySaver(), Table()

    async def cut_off():
        begun = asyncio.Event()

        async def run_child(_end):
            begun.set()
            await asyncio.sleep(60)

        graph = build_integration_measure_graph(Admission(), saver, deps=IntegrationMeasureDeps(run_child=run_child, store=table.store, time_limit_sec=60.0))
        first = {"run_id": run_id_for(END), "brief": request().brief.model_dump(mode="json"), "status": "queued"}
        task = asyncio.create_task(graph.ainvoke(first, {"configurable": {"thread_id": "t"}}))
        await begun.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(cut_off())
    assert table.rows == {}
    out, _, tries, _, _ = lifecycle([FOUND], table, saver, state=False)
    assert len(tries) == 1 and out["status"] == "completed" and len(table.rows) == 1


def test_the_insert_names_every_field_and_never_overwrites():
    assert COLUMNS == tuple(IntegrationMeasureV1.model_fields) and INSERT_SQL.endswith("ON CONFLICT (run_id) DO NOTHING")
    ran = []

    class Conn:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def execute(self, sql, args): ran.append((sql, args)); return SimpleNamespace(rowcount=0)

    start, end = window_bounds(END)
    row = IntegrationMeasureV1(run_id=run_id_for(END), window_start=start, window_end=end, finished_at=NOW, **FOUND)
    assert asyncio.run(store_measure(SimpleNamespace(connection=Conn), row)) is False
    [(sql, args)] = ran
    assert set(args) == set(COLUMNS) and args["parts_used"].obj == ["prime", "seeing"] and args["window_end"] == end


# --- the request and the front door ------------------------------------------------------------------------


def test_the_request_ties_the_run_id_to_the_window_and_refuses_the_fixed_one():
    assert request().brief.window_end == END
    for over in ({"run_id": "integration-measure-20270104"}, {"admission": None}, {"workflow": "dream.day"}):
        with pytest.raises(ValueError):
            request(**over)
    with pytest.raises(ValueError, match="scored once"):
        request(date(2026, 12, 22))
    with pytest.raises(ValueError, match="a Monday"):
        request(date(2026, 12, 29))
    a, b = request(), request()
    drop = lambda r: {k: v for k, v in r.model_dump(mode="json").items() if k != "requested_at"}  # noqa: E731
    assert drop(a) == drop(b)  # the run store takes a repeat only when nothing but requested_at differs


def runtime(rows=(), **settings):
    from test_urgent_preemption import Holds, Store, bare_runtime

    rt = bare_runtime(Holds(), Store(list(rows)))
    rt.settings = SimpleNamespace(**{"integration_measure_enabled": True, **settings})
    rt.now = lambda: NOW
    return rt


def test_the_front_door_refuses_a_window_that_is_not_over_and_a_measure_that_is_off():
    taken = []

    async def submit(payload):
        taken.append(payload["run_id"])
        return {}

    async def main():
        for rt, end, why in ((runtime(), date(2027, 1, 4), "not settled"), (runtime(integration_measure_enabled=False), END, "switched off")):
            rt.store.submit = submit
            with pytest.raises(ValueError, match=why):
                await rt.submit(request(end))
        early = runtime()
        early.store.submit, early.now = submit, lambda: datetime(2026, 12, 28, 8, 59, tzinfo=timezone.utc)
        with pytest.raises(ValueError, match="not settled"):  # its last rows are still arriving, and its id is spent once
            await early.submit(request())
        assert taken == []
        rt = runtime()
        rt.store.submit, rt._wake = submit, asyncio.Event()
        receipt = await rt.submit(request())
        assert taken == [run_id_for(END)] and receipt["run_id"] == run_id_for(END) and receipt["requested_resource"] == "llm.route.agent"
    asyncio.run(main())


def test_a_measure_never_takes_a_background_place_and_two_never_run_at_once():
    from app.admission_runtime import MAX_CONCURRENT_DRIVERS
    from test_urgent_preemption import _driving, _row, _settle

    def measure(i):
        row = _row(f"m-{i}")
        return {**row, "request": {**(row.get("request") or {}), "workflow": "integration.measure"}}

    async def main():
        rt = runtime([_row(f"bg-{i}") for i in range(6)] + [measure(1), measure(2)])
        order, gate = _driving(rt)
        await rt.reconcile()
        await _settle()
        assert "m-1" in rt.active and "m-2" not in rt.active
        assert sum(r.startswith("bg-") for r in rt.active) == MAX_CONCURRENT_DRIVERS  # all four, beside the measure
        gate.set()
        await asyncio.gather(*rt.active.values())
        assert rt._measure_drivers == set()
    asyncio.run(main())


# --- the weekly clock ------------------------------------------------------------------------------------


def at(*a):
    return datetime(*a, tzinfo=timezone.utc)


@pytest.mark.parametrize("now,end", [
    (at(2026, 12, 23, 20), None),            # deploy week: nothing, and never the window that ends 2026-12-22
    (at(2026, 12, 28, 8, 59), None), (at(2026, 12, 28, 9), date(2026, 12, 28)), (at(2027, 1, 3, 23), date(2026, 12, 28)),
    (at(2027, 1, 4, 8), date(2026, 12, 28)), (at(2027, 1, 4, 9), date(2027, 1, 4)),
])
def test_the_due_window_is_the_last_monday_and_never_before_the_first(now, end):
    assert clock.due_window_end(now, start_hour_utc=9, first=END) == end


class Pool:
    """Answers the clock's two questions: is there a run, is there a row."""

    def __init__(self, run=None, row=None): self.answers, self.asked = {"durable_admission_runs": run, "integration_measure": row}, []
    def connection(self): return self
    async def __aenter__(self): return self
    async def __aexit__(self, *a): pass
    async def execute(self, sql, args):
        self.asked.append(args[0])
        found = next(v for k, v in self.answers.items() if f"FROM {k}" in sql)
        async def fetchone(): return found
        return SimpleNamespace(fetchone=fetchone)


def tick(pool, now=NOW, answer=None):
    asked = []

    async def ask(payload):
        asked.append(payload)
        return answer or {"ok": True, "status": "success"}

    c = clock.IntegrationMeasureClock(settings=SimpleNamespace(integration_measure_first_window_end=END, integration_measure_start_hour_utc=9),
                                      pool=pool, ask=ask, now=lambda: now)
    return asyncio.run(c.tick_once()), asked


def test_the_clock_asks_cortex_once_for_the_due_window():
    from orion.schemas.cortex.contracts import CortexClientRequest

    said, [payload] = tick(Pool())
    order = CortexClientRequest.model_validate(payload)
    assert said["did"] == "asked" and order.verb == INTEGRATION_MEASURE_SKILL
    assert order.context.metadata["skill_args"] == {"window_end": "2026-12-28"} and order.recall.enabled is False
    for pool, did in ((Pool(run={"terminal": None, "error": None}), "asked_before"), (Pool(row={"found": 1}), "measured"),
                      (Pool(run={"terminal": "completed", "error": None}, row={"found": 1}), "measured")):
        said, asked = tick(pool)
        assert said["did"] == did and asked == []
    said, asked = tick(Pool(), now=NOW - timedelta(days=5))
    assert said["did"] == "waiting_for_the_first_window" and said["first_window_end"] == "2026-12-28" and asked == []
    assert tick(Pool(), answer={"ok": False, "status": "fail", "error": "x"})[0]["did"] == "refused"


def test_a_week_that_is_over_and_left_no_row_is_named_with_its_error_and_logged_once(caplog):
    """Orion, review 3 of PR #5852: a row that would not store showed only as asked_before."""
    async def ask(_):
        raise AssertionError("a spent week is not asked for again")

    c = clock.IntegrationMeasureClock(settings=SimpleNamespace(integration_measure_first_window_end=END, integration_measure_start_hour_utc=9),
                                      pool=Pool(run={"terminal": "failed", "error": "InsufficientPrivilege: no"}), ask=ask, now=lambda: NOW)
    with caplog.at_level("ERROR"):
        asyncio.run(c.tick_once())
        said = asyncio.run(c.tick_once())
    assert (said["did"], said["run"], said["error"]) == ("week_has_no_row", "failed", "InsufficientPrivilege: no") and c.health() == said
    assert [r.message for r in caplog.records].count("integration_measure_week_has_no_row run=integration-measure-20261228 terminal=failed error=InsufficientPrivilege: no") == 1


def test_a_cancelled_week_is_named_too_without_an_error():
    said, asked = tick(Pool(run={"terminal": "cancelled", "error": None}))
    assert (said["did"], said["run"], said["error"], asked) == ("week_has_no_row", "cancelled", None, [])


def test_a_failed_tick_shows_in_health_and_the_clock_goes_on():
    async def main():
        stop, calls = asyncio.Event(), []

        async def ask(_):
            calls.append(1)
            stop.set()
            raise RuntimeError("cortex away")

        c = clock.IntegrationMeasureClock(settings=SimpleNamespace(integration_measure_first_window_end=END, integration_measure_start_hour_utc=9),
                                          pool=Pool(), ask=ask, now=lambda: NOW)
        await asyncio.wait_for(c.run_forever(stop), 5)
        assert calls == [1] and c.health()["did"] == "tick_failed" and "cortex away" in c.health()["error"]
    asyncio.run(main())


def test_a_missing_table_spends_no_run_id_and_the_week_is_asked_for_once_it_is_there(monkeypatch):
    """Orion, review 2 of PR #5852: a late migration must not cost the week. The clock reads the table before it asks."""
    import psycopg

    import app.integration_measure_store as store

    real, asked = store.has_measure, []

    async def ask(payload):
        asked.append(payload)
        return {"ok": True, "status": "success"}

    async def no_table(*_):
        raise psycopg.errors.UndefinedTable('relation "integration_measure" does not exist')

    async def main():
        c = clock.IntegrationMeasureClock(settings=SimpleNamespace(integration_measure_first_window_end=END, integration_measure_start_hour_utc=9),
                                          pool=Pool(), ask=ask, now=lambda: NOW)
        monkeypatch.setattr(store, "has_measure", no_table)
        with pytest.raises(psycopg.errors.UndefinedTable):
            await c.tick_once()
        assert asked == []
        monkeypatch.setattr(store, "has_measure", real)
        assert (await c.tick_once())["did"] == "asked" and len(asked) == 1
    asyncio.run(main())


def test_the_settings_ship_on_and_low_in_every_place():
    from app.settings import Settings

    env, compose = (SERVICE_ROOT / ".env_example").read_text(), (SERVICE_ROOT / "docker-compose.yml").read_text()
    for key, value in (("ENABLED", "true"), ("START_HOUR_UTC", "9"), ("WORKERS", "2"), ("TIME_LIMIT_SEC", "43200"), ("FIRST_WINDOW_END", "2026-12-28")):
        name = f"INTEGRATION_MEASURE_{key}"
        assert f"\n{name}={value}\n" in env and f"- {name}=${{{name}:-{value}}}\n" in compose
        assert str(Settings.model_fields[name.lower()].default).lower().removesuffix(".0") == value


# --- Prime's frame ---------------------------------------------------------------------------------------


def test_primes_frame_is_the_same_with_and_without_the_row(monkeypatch):
    """Acceptance 9. With the exclusion switched off the frame does change, so the comparison means something."""
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    from fastapi.testclient import TestClient
    from test_experience_now import MemDB, World

    import app.temporal_self_store as store_mod
    from app import main
    from orion.prime.state import PrimeStateV1
    from orion.prime.thought import FrameInputs, build_frame
    from orion.temporal_self.now import SHADOW_NOW_EXCLUDED_KINDS

    now = datetime.now(timezone.utc)

    def frame(with_row: bool) -> str:
        db = MemDB(World(now))
        for kind in ("memory_episode", "reading_turn") + (("integration_measure",) if with_row else ()):
            db.meta[f"{kind}:1"] = {
                "event_id": f"{kind}:1", "source_kind": kind, "occurred_at": now - timedelta(minutes=10), "ingested_at": now - timedelta(minutes=10),
                "label": f"words of {kind}", "verdict": None, "payload": "{}", "related_refs": [], "salience": None, "surprise_nats": None,
                "correlation_id": None, "subject_ref": None, "source_ref": "1"}
        monkeypatch.setattr(store_mod, "ExperienceStore", lambda _pool: db)
        body = TestClient(main.app).get("/temporal-self/now", params={"organ": "prime", "since": (now - timedelta(hours=1)).isoformat()}).json()
        return build_frame(PrimeStateV1(), FrameInputs(now=now, orion_now={**body, "shown_id": "s", "as_of": now.isoformat()}))

    monkeypatch.setattr(main, "_checkpointer_cm", object())
    assert "words of reading_turn" in frame(True) and frame(True) == frame(False)
    monkeypatch.setattr(main, "SHADOW_NOW_EXCLUDED_KINDS", SHADOW_NOW_EXCLUDED_KINDS - {"integration_measure"})
    assert "words of integration_measure" in frame(True)

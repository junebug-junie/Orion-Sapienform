"""integration.measure: one durable run that measures how linked Orion's organs were over 27 days (issue #3296, patch 3).

    measure -> store -> finish
    measure -> measure   the program failed or a read failed: again, MAX_ATTEMPTS times in all
    (failed is entered only by the driver, when the row cannot be stored)

``measure`` starts app/integration_measure_child.py, a separate low-priority process group with a time limit, and waits for
it. A restart loses that work and starts the step again; the result is checkpointed before ``store``, so storing it is
tried again without measuring again. ``store`` writes one row, or finds it there.

A measurement that is not possible is a row too (could_not_measure, with why). Nothing here returns a stand-in number.
No model and no GPU: the run asks the pool for no place. ``finish`` gives back a hold only if one exists. (An operator's cancel
still checks with the pool, as it does for every run.)
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, TypedDict

from orion.schemas.integration_measure import IntegrationMeasureRunBriefV1, IntegrationMeasureV1, run_id_for, window_bounds

logger = logging.getLogger("orion-durable-runs.integration_measure")

# A row that says "the program failed" is final, so a short fault must not use up the tries: about 10 hours in all.
RETRY_AFTER_SEC = (600.0, 3600.0, 10800.0, 21600.0)
MAX_ATTEMPTS = len(RETRY_AFTER_SEC) + 1
SERVICE_ROOT = Path(__file__).resolve().parents[1]
CHILD = (sys.executable, "-m", "app.integration_measure_child")


class MeasureFailed(RuntimeError):
    """The measuring process ended without a result."""


@dataclass
class IntegrationMeasureDeps:
    run_child: Callable[[date], Awaitable[dict]]
    store: Callable[[IntegrationMeasureV1], Awaitable[bool]]
    time_limit_sec: float
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep


async def run_measure_process(window_end: date, *, dsn: str, workers: int, time_limit_sec: float,
                              command: tuple[str, ...] = CHILD) -> dict:
    """The child's answer. Whatever ends the wait early (the limit, a cancel, a shutdown) kills its whole process group."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            cwd=str(SERVICE_ROOT), start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    except OSError as exc:  # no memory or no process to be had: tried again like any other failure
        raise MeasureFailed(f"the process could not start: {type(exc).__name__}: {exc}"[:400]) from exc
    last: list[str] = []

    async def follow() -> None:
        # Its progress goes to this service's log; the end of it is the error when it fails.
        async for raw in proc.stderr:
            line = raw.decode(errors="replace").rstrip()
            if line:
                last[:] = [*last[-4:], line]
                logger.info("integration_measure_child pid=%s %s", proc.pid, line[:400])

    async def talk() -> bytes:
        proc.stdin.write(json.dumps({"dsn": dsn, "window_end": window_end.isoformat(), "workers": workers}).encode())
        await proc.stdin.drain()
        proc.stdin.close()
        out, _ = await asyncio.gather(proc.stdout.read(), follow())
        await proc.wait()
        return out

    try:
        out = await asyncio.wait_for(talk(), timeout=time_limit_sec)
    except (BrokenPipeError, ConnectionResetError) as exc:
        raise MeasureFailed(f"the process ended before it read its order: {type(exc).__name__}") from exc
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # also a worker that outlived the child
        except ProcessLookupError:
            pass
        await proc.wait()
    if proc.returncode != 0:
        raise MeasureFailed(f"exit {proc.returncode}: {last[-1] if last else 'it said nothing'}"[:400])
    try:
        return json.loads(out)
    except ValueError as exc:
        raise MeasureFailed(f"its answer could not be read: {exc}"[:400]) from exc


def _could_not(why: str) -> dict:
    from orion.substrate.integration_measure import could_not

    return could_not(why)


def _row(window_end: date, found: dict, at: datetime) -> IntegrationMeasureV1:
    start, end = window_bounds(window_end)
    return IntegrationMeasureV1(run_id=run_id_for(window_end), window_start=start, window_end=end, finished_at=at, **found)


async def measure_window(state: dict[str, Any], deps: IntegrationMeasureDeps) -> dict:
    window_end = IntegrationMeasureRunBriefV1.model_validate(state["brief"]).window_end
    tries = int(state.get("tries") or 0) + 1
    try:
        row = _row(window_end, await deps.run_child(window_end), deps.now())
    except asyncio.TimeoutError:
        # Not tried again: the next try would run into the same limit after the same hours.
        why = f"it took longer than its time limit of {deps.time_limit_sec / 3600:.1f} hours"
    except (MeasureFailed, ValueError) as exc:  # ValueError: a result that breaks the row's contract
        error = f"{type(exc).__name__}: {exc}"[:400]
        logger.warning("integration_measure_try_failed run=%s try=%s err=%s", state.get("run_id"), tries, error)
        if tries < MAX_ATTEMPTS:
            await deps.sleep(RETRY_AFTER_SEC[tries - 1])
            return {"tries": tries, "last_error": error, "status": "retrying"}
        why = f"the measuring program failed {tries} times, last with {error}"
    else:
        return {"tries": tries, "row": row.model_dump(mode="json"), "outcome": row.outcome, "last_error": None, "status": "running"}
    row = _row(window_end, await asyncio.to_thread(_could_not, why), deps.now())
    return {"tries": tries, "row": row.model_dump(mode="json"), "outcome": row.outcome, "last_error": why, "status": "running"}


async def store_row(state: dict[str, Any], deps: IntegrationMeasureDeps) -> dict:
    row = IntegrationMeasureV1.model_validate(state["row"])
    try:
        wrote = await deps.store(row)
    except Exception as exc:
        # The driver tries again, and in the end fails the run. The measured row stays in the run's checkpoint.
        logger.error("integration_measure_row_would_not_store run=%s outcome=%s err=%s: %s", row.run_id, row.outcome, type(exc).__name__, str(exc)[:300])
        raise
    logger.info("integration_measure_%s run=%s outcome=%s why=%s", "stored" if wrote else "already_stored", row.run_id, row.outcome, row.why)
    return {"stored": wrote}


def finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    return {"line": "integration_measure", "window_end": (state.get("brief") or {}).get("window_end"),
            "outcome": state.get("outcome"), "tries": state.get("tries"), "stored": bool(state.get("stored"))}


class IntegrationMeasureState(TypedDict, total=False):
    run_id: str
    correlation_id: str
    workflow: str
    brief: dict[str, Any]
    admission: dict[str, Any]
    requested_at: str
    status: str
    attempt: int
    tries: int
    last_error: str | None
    outcome: str | None
    row: dict[str, Any] | None
    stored: bool
    lease: dict[str, Any] | None
    hold: dict[str, Any] | None


def build_integration_measure_graph(admission: Any, checkpointer: Any, *, deps: IntegrationMeasureDeps):
    from langgraph.graph import END, START, StateGraph

    async def measure(state: IntegrationMeasureState) -> dict:
        return await measure_window(state, deps)

    async def store(state: IntegrationMeasureState) -> dict:
        return await store_row(state, deps)

    async def finish(state: IntegrationMeasureState) -> dict:
        return {**await admission.release(dict(state), "completed"), "status": "completed"}

    async def failed(state: IntegrationMeasureState) -> dict:
        return {**await admission.release(dict(state), "failed"), "status": "failed"}

    g: StateGraph = StateGraph(IntegrationMeasureState)
    for name, node in (("measure", measure), ("store", store), ("finish", finish), ("failed", failed)):
        g.add_node(name, node)
    g.add_edge(START, "measure")
    g.add_conditional_edges("measure", lambda s: "store" if s.get("row") else "measure", ["measure", "store"])
    g.add_edge("store", "finish")
    g.add_edge("finish", END)
    g.add_edge("failed", END)
    return g.compile(checkpointer=checkpointer)

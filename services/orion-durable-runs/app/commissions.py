"""Work Prime commissions: who may start a run, what a run reads, and what orion-mind is told (issue #5159, step 7b).

``POST /exploration/commissions`` starts one ``exploration.commission`` run or says why not. ``GET /exploration/commissions`` says how each stands. The run is
app/commission_graph.py. Both kinds are off by default, each with its own switch: EXPLORATION_INVESTIGATIONS_ENABLED and EXPLORATION_REVIEWS_ENABLED.

Refused here, with the reason, before anything is stored: switched off; a request that comes too late; for an investigation too small an exploration share, one under way, or four in the last 24 hours; for a review, a
review of that thread under way. What changes by the minute (Prime's state, the body, a full lane, a full hour) is no refusal: the run waits for it.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable, Optional, Sequence

import httpx
from pydantic import ValidationError

from app.commission_calls import ROUTE, CommissionCalls, Wait
from orion.exploration.investigation import CALLS_PLANNED
from app.commission_graph import CLOSE_GIVE_UP, CommissionDeps, Final
from orion.durable_runs.registry_store import SubmissionConflict
from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.exploration_commission import (EXPLORATION_COMMISSION_WORKFLOW, CommissionReceiptV1, CommissionReportsV1, CommissionReportV1,
                                                  CommissionRequestV1, EvidencePageV1, ExplorationCommissionBriefV1, InvestigationEndV1,
                                                  InvestigationPageV1, START_BY, commission_run_id, investigation_work_id)
from orion.schemas.resource_admission import ResourceRequirementV1

logger = logging.getLogger("orion-durable-runs.commission")

INVESTIGATIONS_A_DAY = 4
ENDS_AFTER = timedelta(hours=24)
DAY = timedelta(hours=24)
HTTP_SEC = 40.0             # a step may use 10 s of database time, after waiting for another one
CLOSE_WAIT_SEC = 1.0        # for one GET of reports, however many rows it closes. orion-mind gives the whole answer 4 s (app/prime_loop.py HTTP_TIMEOUT_SEC)
HUB_SEC = 60.0              # Hub's runs page took up to 44 s live (services/orion-mind/app/prime_loop.py)
RUNS_DAYS, RUNS_KEPT = 14, 6
RUN_FIELDS = ("run_id", "started_at", "started_at_iso", "outcome_kind", "status", "focus", "finding_text")

LIKE = commission_run_id("%")
RECENT_SQL = """
SELECT run_id, terminal IS NULL AS open, created_at, request->'brief'->'request'->>'ask' AS ask, request->'brief'->'request'->>'thread_id' AS thread_id
FROM durable_admission_runs WHERE run_id LIKE %(like)s AND (terminal IS NULL OR created_at > %(since)s)
"""
LAST_END_SQL = """
SELECT max(updated_at) AS at FROM durable_admission_runs
WHERE run_id LIKE %(like)s AND run_id <> %(run_id)s AND terminal = 'completed' AND updated_at > %(since)s
  AND request->'brief'->'request'->>'ask' = %(ask)s
"""
OUTCOMES_SQL = """
SELECT run_id, turn_ok, realized_nats::float8 AS realized_nats, per_prior FROM curiosity_run_outcomes WHERE run_id = ANY(%(ids)s)
"""


async def _json(method: str, url: str, *, seconds: float, **kw: Any) -> Any:
    """The answer, or ``Wait`` when it may work later, or ``Final`` when it was understood and refused."""
    who = url.split("/")[2].split(":")[0]
    try:
        async with httpx.AsyncClient(timeout=seconds) as client:
            got = await client.request(method, url, **kw)
        detail = got.json().get("detail") if got.status_code >= 400 and got.headers.get("content-type", "").startswith("application/json") else None
        if got.status_code in (404, 409, 422):
            raise Final(f"{who} refused it: {str(detail or got.status_code)[:200]}")
        if got.status_code >= 400:
            raise Wait(f"{who}: {got.status_code} {str(detail or '')[:160]}".strip())
        return got.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise Wait(f"{who}: {type(exc).__name__}") from exc


def _read_as(model: Any, body: Any) -> Any:
    try:
        return model.model_validate(body)
    except ValidationError as exc:
        raise Final(f"orion-explorer's answer could not be read as {model.__name__}") from exc


class CommissionReads:
    """What a run reads and keeps, over orion-explorer, Hub and the database."""

    def __init__(self, *, explorer_url: str, hub_url: str, pool: Callable[[], Any]) -> None:
        self.explorer, self.hub, self.pool = explorer_url.rstrip("/"), hub_url.rstrip("/"), pool

    async def _work(self, path: str, body: Any) -> InvestigationPageV1:
        return _read_as(InvestigationPageV1, await _json("POST", f"{self.explorer}/exploration/investigations{path}", seconds=HTTP_SEC,
                                                         json=body.model_dump(mode="json")))

    async def open_work(self, ask: Any) -> InvestigationPageV1:
        return await self._work("", ask)

    async def step(self, work_id: str, step: Any) -> InvestigationPageV1:
        return await self._work(f"/{work_id}/steps", step)

    async def end_work(self, work_id: str, end: InvestigationEndV1) -> InvestigationPageV1:
        return await self._work(f"/{work_id}/end", end)

    async def evidence(self, finding_ids: Sequence[str]) -> EvidencePageV1:
        return _read_as(EvidencePageV1, await _json("GET", f"{self.explorer}/exploration/evidence", seconds=HTTP_SEC,
                                                    params={"finding_id": list(finding_ids)}))

    async def rows(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        async with self.pool().connection() as conn:
            return await (await conn.execute(sql, params)).fetchall()

    async def curiosity_runs(self) -> dict[str, Any]:
        """The newest investigate runs with their scores. Hub unread is ``Wait``; scores unread are named in the prompt."""
        body = await _json("GET", f"{self.hub}/curiosity/api/runs", seconds=HUB_SEC, params={"days": RUNS_DAYS, "line": "investigate"})
        runs = body.get("runs") if isinstance(body, dict) else None
        if not isinstance(runs, list):
            raise Wait("hub: its answer has no list of runs")
        newest = sorted((r for r in runs if isinstance(r, dict)), key=lambda r: r.get("started_at") or 0, reverse=True)[:RUNS_KEPT]
        got: dict[str, Any] = {"runs": [{k: r.get(k) for k in RUN_FIELDS} for r in newest], "outcomes": None, "outcomes_error": None}
        try:
            scored = await self.rows(OUTCOMES_SQL, {"ids": [str(r.get("run_id")) for r in newest]})
            got["outcomes"] = {str(r["run_id"]): dict(r) for r in scored}
        except Exception as exc:  # noqa: BLE001
            got["outcomes_error"] = type(exc).__name__
        return got

    async def want_since(self, run_id: str, req: CommissionRequestV1) -> datetime:
        """Since when this kind of work was wanted: the end of the last one that gave an answer, a day at most. The body ranks a want by its age, so
        work that has just been done waits longer than work that has not been done all day."""
        since = req.asked_at - DAY
        try:
            [row] = await self.rows(LAST_END_SQL, {"like": LIKE, "run_id": run_id, "since": since, "ask": req.ask})
        except Exception as exc:  # noqa: BLE001
            raise Wait(f"registry: {type(exc).__name__}") from exc
        return row["at"] or since


def request_of(ask: CommissionRequestV1) -> DurableRunRequestV1:
    """The same request always makes the same run."""
    run_id, ends_by = commission_run_id(ask.request_id), ask.asked_at + ENDS_AFTER
    return DurableRunRequestV1(
        run_id=run_id, workflow=EXPLORATION_COMMISSION_WORKFLOW, correlation_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"orion:{run_id}")),
        requested_at=ask.asked_at, brief=ExplorationCommissionBriefV1(exploration=EXPLORATION_COMMISSION_WORKFLOW, request=ask, ends_by=ends_by),
        # It holds no GPU: its calls ask the pool one by one. The run ends itself at ``ends_by``; the driver's deadline is the backstop.
        admission=ResourceRequirementV1(resource=f"llm.route.{ROUTE}", preferred_lane=ROUTE, priority="background",
                                        deadline_at=ends_by + 2 * CLOSE_GIVE_UP))


class Commissions:
    def __init__(self, *, is_on: Callable[[str], bool], share: int, reads: CommissionReads, submit: Callable[[DurableRunRequestV1], Awaitable[Any]],
                 state_of: Callable[[str], Awaitable[Optional[dict[str, Any]]]], now: Callable[[], datetime]) -> None:
        self.is_on, self.share, self.reads, self._submit, self._state_of, self.now = is_on, share, reads, submit, state_of, now
        self._one = asyncio.Lock()
        self._closing: dict[str, asyncio.Task[Optional[str]]] = {}      # by run_id: closing the explorer's row of a run that ended without doing it
        self.counts: dict[str, int] = {}

    async def ask(self, req: CommissionRequestV1) -> CommissionReceiptV1:
        """Raises when the registry could not be read or written: then nobody knows, and the caller asks ``reports``."""
        async with self._one:       # two requests at once must not both be the only one
            why = await self._refusal(req)
            if why is None:
                try:
                    await self._submit(request_of(req))
                except (SubmissionConflict, ValueError) as exc:
                    why = f"the run was refused: {str(exc)[:200]}"
        key = f"{req.ask}:{'refused' if why else 'accepted'}"
        self.counts[key] = self.counts.get(key, 0) + 1
        logger.info("commission_asked request=%s ask=%s thread=%s refused=%s", req.request_id, req.ask, req.thread_id, why)
        return CommissionReceiptV1(request_id=req.request_id, status="refused" if why else "accepted", reason=why)

    async def _refusal(self, req: CommissionRequestV1) -> Optional[str]:
        if not self.is_on(req.ask):
            return f"{'investigations' if req.ask == 'investigate' else 'reviews'} are switched off"
        if req.ask == "investigate" and self.share <= 0:       # a review is a replicant's call: counted in the day and its band, not in the share
            return "exploration_share_zero: no model call is set aside for exploration"
        if req.ask == "investigate" and self.share < CALLS_PLANNED:
            return f"exploration_share_small: an investigation plans {CALLS_PLANNED} model calls, and {self.share} a day are set aside for exploration"
        now, run_id = self.now(), commission_run_id(req.request_id)
        rows = await self.reads.rows(RECENT_SQL, {"like": LIKE, "since": now - DAY})
        if any(r["run_id"] == run_id for r in rows):
            return None         # the same request again: ``submit`` finds its run, or refuses other words under the same id
        if now - req.asked_at > START_BY:
            return f"it came {int((now - req.asked_at).total_seconds())} s after it was asked for, and by then it is given up"
        same = [r for r in rows if r["ask"] == req.ask]
        if req.ask == "review":
            return "a review of this thread is under way" if any(r["open"] and r["thread_id"] == req.thread_id for r in same) else None
        if any(r["open"] for r in same):
            return "another investigation is under way"
        if sum(r["created_at"] > now - DAY for r in same) >= INVESTIGATIONS_A_DAY:
            return f"{INVESTIGATIONS_A_DAY} investigations were started in the last 24 hours"
        return None

    async def reports(self, request_ids: Sequence[str]) -> CommissionReportsV1:
        found, unknown, close_by = [], [], asyncio.get_running_loop().time() + CLOSE_WAIT_SEC
        for rid in dict.fromkeys(request_ids):
            rows = await self.reads.rows("SELECT * FROM durable_admission_runs WHERE run_id = %(run_id)s", {"run_id": commission_run_id(rid)})
            if not rows:
                unknown.append(rid)
                continue
            state = await self._state_of(rows[0]["run_id"]) or {}
            found.append(await self._report(rows[0], state, close_by))
        return CommissionReportsV1(reports=found, unknown=unknown)

    async def _report(self, row: dict[str, Any], state: dict[str, Any], close_by: float) -> CommissionReportV1:
        req = CommissionRequestV1.model_validate(row["request"]["brief"]["request"])
        about = {"request_id": req.request_id, "ask": req.ask, "at": row["updated_at"]}
        if not row["terminal"]:
            # A paused run is driven by nobody, so it does not end at its own time either (README, "A paused investigation").
            return CommissionReportV1(state="running", waits_for="an operator paused it" if row.get("control") == "paused" else state.get("waits_for"), **about)
        if row["terminal"] == "completed" and state.get("answer"):
            return CommissionReportV1(state="done", answer=state["answer"], **about)
        reason = str((state.get("end") or {}).get("reason") or state.get("last_error") or f"the run ended as {row['terminal']}")[:300]
        if req.ask == "investigate" and not state.get("closed") and (state.get("planned") or not state):
            # The driver or an operator ended it, so the run never closed the explorer's row. Until that is done the end is not told: nobody asks again.
            closing = self._close_row(row["run_id"], req.request_id, reason)
            if self.now() < req.asked_at + ENDS_AFTER + CLOSE_GIVE_UP:
                await asyncio.wait({closing}, timeout=max(0.0, close_by - asyncio.get_running_loop().time()))
                if why := closing.result() if closing.done() else "orion-explorer has not answered yet":
                    return CommissionReportV1(state="running", waits_for=f"it ended, and its record is not closed yet: {why}"[:300], **about)
            # Past that time the end is told at once. The last try to close the row goes on by itself.
            closing.add_done_callback(lambda _: self._closing.pop(row["run_id"], None))
        return CommissionReportV1(state="failed", reason=reason, **about)

    def _close_row(self, run_id: str, request_id: str, reason: str) -> asyncio.Task[Optional[str]]:
        """The try under way, or a new one when the last one failed. It says why the row is not closed, or None. An explorer that hangs holds only this task."""
        async def close() -> Optional[str]:
            try:
                await self.reads.end_work(investigation_work_id(request_id), InvestigationEndV1(state="failed", reason=reason))
            except Final as exc:        # no such row, so nothing is open
                logger.info("commission_row_not_there run=%s err=%s", run_id, exc)
            except Exception as exc:  # noqa: BLE001 -- the next read of the reports tries again
                logger.warning("commission_row_not_closed run=%s err=%s", run_id, exc)
                return str(exc) or type(exc).__name__
            return None
        task = self._closing.get(run_id)
        if task is None or (task.done() and (task.cancelled() or task.result() is not None)):
            task = self._closing[run_id] = asyncio.create_task(close(), name=f"commission-close-{run_id}")
        return task

    def health(self) -> dict[str, Any]:
        return {"investigate": self.is_on("investigate"), "review": self.is_on("review"), "counts": dict(self.counts)}


def build_deps(settings: Any, *, pool: Callable[[], Any], dsn: Callable[[], str], market: Callable[[], Any], call: Callable[..., Awaitable[dict[str, Any]]],
               prime_no: Callable[[], Awaitable[Optional[str]]], now: Callable[[], datetime]) -> tuple[CommissionDeps, CommissionReads]:
    reads = CommissionReads(explorer_url=getattr(settings, "exploration_explorer_url", ""), hub_url=getattr(settings, "exploration_hub_url", ""), pool=pool)
    calls = CommissionCalls(dsn, getattr(settings, "exploration_call_share", 0), market=market, call=call, prime_no=prime_no, now=now)
    return CommissionDeps(calls=calls, is_on=lambda ask: is_on(settings, ask), open_work=reads.open_work, step=reads.step, end_work=reads.end_work,
                          evidence=reads.evidence, curiosity_runs=reads.curiosity_runs, want_since=reads.want_since, now=now), reads


def is_on(settings: Any, ask: str) -> bool:
    return bool(getattr(settings, f"exploration_{'investigations' if ask == 'investigate' else 'reviews'}_enabled", False))


__all__ = ["CommissionReads", "Commissions", "build_deps", "is_on", "request_of"]

"""The grader's own loop: one second-model check of each stored ``mind.understanding`` version, after the fact.

It never holds up a version, and never changes one: it only adds rows to ``understanding_version_grade`` and
``understanding_grader_check``. Its call runs outside every run's hold on route ``understanding_judge`` (class of the same name,
``system``): a call that carried the run's hold or turn id would be lowered to background and never run.

A version that could not be graded keeps its reason (``lag_reason``); a new row is added only when the reason changes."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional

from app.exploration_pick import gateway_reply
from app.understanding_store import PRIME_STATE_KEY, _all, read_bodies, read_claims, read_events
from orion.core.bus.async_service import RpcPublishedToNobody
from orion.gpu_pool.shed_backoff import gateway_shed_refusal
from orion.schemas.durable_run import CHAT_ORION_TURN_WORKFLOW
from orion.understanding.evidence import ALLOWED_KINDS
from orion.understanding.grader import (
    POOL_WINDOW, SAME_MODEL, EventPool, GradeReplyError, Sheet, build_grade_prompt, build_pool, grader_untrusted, make_sheet,
    parse_verdicts,
)
from orion.understanding.verify import standing_text

logger = logging.getLogger("orion-durable-runs.understanding.grade")

GRADE_VERB = "understanding_grade_v1"
GRADE_ROUTE = "understanding_judge"
LOOK_SEC = 120.0
SEAT_WAIT_SEC = 180.0
CALL_TIMEOUT_SEC = 420.0
RETRY_AFTER = timedelta(minutes=10)
POOL_FRESH = timedelta(hours=1)
THROW_OUT_WINDOW = timedelta(days=7)
PER_LOOK = 4

UNGRADED_SQL = """
SELECT v.version_id, v.created_at, v.model_id FROM understanding_version v
WHERE v.created_at > %(since)s AND NOT EXISTS (
  SELECT 1 FROM understanding_version_grade g WHERE g.version_id = v.version_id AND (g.thrown_out OR g.grade_status = 'graded'))
ORDER BY v.created_at DESC
"""
LAST_LAG_SQL = """
SELECT lag_reason FROM understanding_version_grade WHERE version_id = %(id)s ORDER BY recorded_at DESC LIMIT 1
"""
# A chat turn Juniper is waiting for. One that has been open for hours is stuck, and must not silence the grader.
TURN_ACTIVE_SQL = """
SELECT 1 AS yes FROM durable_admission_runs
WHERE terminal IS NULL AND request->>'workflow' = %(workflow)s AND created_at > %(since)s LIMIT 1
"""
POOL_SQL = """
SELECT event_id, source_kind, occurred_at, label, verdict, related_refs, payload_json, source_table, source_ref,
       correlation_id, subject_ref
FROM temporal_self_event WHERE occurred_at > %(since)s AND occurred_at <= %(until)s AND source_kind = ANY(%(kinds)s)
"""
ARCS_SQL = """
SELECT arc_id, kind, subject_ref, arc_json->'evidence_refs' AS evidence_refs FROM temporal_self_arc
WHERE coalesce(ended_at, now()) > %(since)s
"""
EASY_VERDICTS_SQL = """
SELECT judge_verdict, count(*) AS n FROM understanding_grader_check
WHERE pair_tier = 'easy' AND checked_at > %(since)s GROUP BY 1
"""
THROW_OUT_SQL = """
SELECT DISTINCT c.version_id, c.producer_model_id FROM understanding_grader_check c
WHERE c.checked_at > %(since)s AND NOT EXISTS (
  SELECT 1 FROM understanding_version_grade g WHERE g.version_id = c.version_id AND g.thrown_out)
"""
GRADE_COLUMNS = ("grade_event_id", "version_id", "grade_status", "producer_model_id", "judge_model_id", "judge_role",
                 "grade_summary", "lag_reason", "thrown_out", "thrown_out_at", "thrown_out_reason", "recorded_at")
CHECK_COLUMNS = ("check_id", "version_id", "claim_id", "wrong_event_id", "producer_model_id", "judge_model_id", "judge_role",
                 "judge_verdict", "pair_tier", "wrong_event_kind", "same_kind", "hours_to_nearest_citation", "arc_adjacent",
                 "evidence_sha256", "checked_at")


def _insert(table: str, columns: tuple[str, ...]) -> str:
    return (f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join(f'%({c})s' for c in columns)}) "
            f"ON CONFLICT ({columns[0]}) DO NOTHING")


INSERT_GRADE_SQL = _insert("understanding_version_grade", GRADE_COLUMNS)
INSERT_CHECK_SQL = _insert("understanding_grader_check", CHECK_COLUMNS)


def _id(prefix: str, *parts: Any) -> str:
    return prefix + hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:24]


def grade_row(version: Mapping[str, Any], status: str, now: datetime, **more: Any) -> dict[str, Any]:
    from psycopg.types.json import Jsonb

    # One 'graded' and one 'thrown_out' row can exist per version; a waiting row is new each time the reason changes.
    once = status in ("graded", "thrown_out")
    row = {c: None for c in GRADE_COLUMNS} | {
        "grade_event_id": _id("ug_", version["version_id"], status, *([] if once else [more.get("lag_reason"), now.isoformat()])),
        "version_id": version["version_id"], "grade_status": status, "producer_model_id": version["model_id"],
        "grade_summary": {}, "thrown_out": False, "recorded_at": now, **more}
    return {**row, "grade_summary": Jsonb(row["grade_summary"])}


def check_rows(version: Mapping[str, Any], sheet: Sheet, verdicts: Optional[list[str]], now: datetime, *,
               judge_model_id: str, judge_role: Optional[str]) -> list[dict[str, Any]]:
    """``verdicts`` None: the judge was the producer's own model, so its answer counts for nothing."""
    common = {"version_id": version["version_id"], "producer_model_id": version["model_id"], "judge_model_id": judge_model_id,
              "judge_role": judge_role, "checked_at": now}
    out = []
    for i, pair in enumerate(sheet.pairs):
        if pair.event is None:
            continue
        verdict = SAME_MODEL if verdicts is None else verdicts[i]
        out.append({**common, "check_id": _id("uk_", version["version_id"], pair.tier, pair.event.event_id,
                                              *([SAME_MODEL] if verdicts is None else [])),
                    "claim_id": pair.claim_id, "wrong_event_id": pair.event.event_id, "judge_verdict": verdict,
                    "pair_tier": pair.tier, "wrong_event_kind": pair.event.kind, "same_kind": pair.same_kind,
                    "hours_to_nearest_citation": pair.hours, "arc_adjacent": pair.arc_adjacent, "evidence_sha256": pair.sha256})
    if verdicts is not None:
        for i, slot in enumerate(sheet.empty):
            out.append({c: None for c in CHECK_COLUMNS} | common | {
                "check_id": _id("uk_", version["version_id"], slot.tier, slot.verdict, i), "claim_id": slot.claim_id,
                "judge_verdict": slot.verdict, "pair_tier": slot.tier})
    return out


class UnderstandingGrader:
    def __init__(self, pool: Any, redis_getter: Callable[[], Any], call: Callable[..., Awaitable[dict[str, Any]]], *,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.pool, self.redis_getter, self.call, self.now = pool, redis_getter, call, now
        self._wake = asyncio.Event()
        self._not_before: dict[str, datetime] = {}
        self._events: Optional[tuple[datetime, EventPool]] = None
        self.graded_total = 0
        self.last_error: Optional[str] = None
        self.last_look: Optional[str] = None

    def wake(self) -> None:
        self._wake.set()

    async def look(self) -> int:
        """Grades what is waiting. Returns how many versions got their grade."""
        now, done = self.now(), 0
        async with self.pool.connection() as conn:
            waiting = await _all(conn, UNGRADED_SQL, {"since": now - POOL_WINDOW})
        self._not_before = {k: t for k, t in self._not_before.items() if t > now}
        due = [v for v in waiting if v["version_id"] not in self._not_before]
        for version in due[:PER_LOOK]:
            async with self.pool.connection() as conn:
                busy = await _all(conn, TURN_ACTIVE_SQL, {"workflow": CHAT_ORION_TURN_WORKFLOW, "since": now - timedelta(hours=2)})
            if busy:
                for v in due:  # each keeps its reason; none is skipped for the next look
                    await self._lag(v, "turn_active")
                break
            try:
                lag = await self._grade(version)
            except Exception as exc:  # noqa: BLE001 -- one version that cannot be graded must not stop the others
                logger.warning("understanding_grade_failed version=%s", version["version_id"], exc_info=True)
                self.last_error, lag = f"{type(exc).__name__}: {exc}"[:300], "judge_error"
            if lag is None:
                done += 1
                self.graded_total += 1
                continue
            self._not_before[version["version_id"]] = self.now() + RETRY_AFTER
            await self._lag(version, lag)
            if lag in ("no_seat", "heat_shed"):
                break  # the next one would be refused too
        self.last_look = self.now().isoformat()
        return done

    async def _lag(self, version: Mapping[str, Any], reason: str) -> None:
        async with self.pool.connection() as conn:
            last = await _all(conn, LAST_LAG_SQL, {"id": version["version_id"]})
            if not last or last[0]["lag_reason"] != reason:
                await conn.execute(INSERT_GRADE_SQL, grade_row(version, "not_checked_yet", self.now(), lag_reason=reason))

    async def _pool(self) -> EventPool:
        now = self.now()
        if self._events is None or now - self._events[0] > POOL_FRESH:
            async with self.pool.connection() as conn:
                rows = await _all(conn, POOL_SQL, {"since": now - POOL_WINDOW, "until": now, "kinds": sorted(ALLOWED_KINDS)})
                bodies = await read_bodies(conn, rows)
                arcs = await _all(conn, ARCS_SQL, {"since": now - POOL_WINDOW})
            self._events = (now, await asyncio.to_thread(build_pool, rows, bodies, arcs))
        return self._events[1]

    async def _concern_refs(self) -> dict[str, list[str]]:
        """concern id -> its refs, for the concerns Prime holds now. A concern let go since keeps only its own id."""
        from orion.prime.state import PrimeStateV1

        raw = await asyncio.wait_for(self.redis_getter().get(PRIME_STATE_KEY), timeout=5.0)
        if not raw:
            return {}
        state = PrimeStateV1.model_validate(json.loads(raw))
        return {c.concern_id: [r for r in (c.event_ref, f"arc:{c.arc_id}" if c.arc_id else None) if r] for c in state.concerns}

    async def _grade(self, version: Mapping[str, Any]) -> Optional[str]:
        """None when graded, else why not."""
        async with self.pool.connection() as conn:
            claims = await read_claims(conn, version["version_id"])
            events, bodies = await read_events(conn, sorted({c.event_id for claim in claims for c in claim.citations}))
        words = standing_text(claims, events=events, bodies=bodies, as_of=self.now())
        sheet = await asyncio.to_thread(make_sheet, version["version_id"], claims, words, await self._pool(),
                                        concern_refs=await self._concern_refs())
        if not any(p.tier == "real" for p in sheet.pairs):
            return "evidence_gone"  # nothing it cites can be read any more: there is nothing to judge it by
        try:
            payload = await self.call(GRADE_VERB, {"understanding_grade_prompt": build_grade_prompt(sheet)}, GRADE_ROUTE,
                                      seat_wait_sec=SEAT_WAIT_SEC, timeout_sec=CALL_TIMEOUT_SEC, options={})
        except RpcPublishedToNobody:
            return "judge_error"
        raw, served_by = gateway_reply(payload)
        if gateway_shed_refusal({"raw": raw}):
            return "heat_shed"
        if str((raw or {}).get("error") or "") in ("gpu_pool_unavailable", "no_pool_grant", "resource_lease_rejected"):
            return "no_seat"
        judge = str((payload.get("metadata") or {}).get("model") or "").strip()
        if not payload.get("ok") or not judge:
            self.last_error = f"judge: {payload.get('error') or payload.get('status') or 'no model named'}"[:300]
            return "judge_error"
        now = self.now()
        if judge == version["model_id"]:
            await self._store(check_rows(version, sheet, None, now, judge_model_id=judge, judge_role=served_by))
            return SAME_MODEL
        try:
            verdicts = parse_verdicts(str(payload.get("final_text") or ""), len(sheet.pairs))
        except GradeReplyError as exc:
            self.last_error = str(exc)
            return "judge_error"
        real = {p.claim_id: {"verdict": v, "evidence_sha256": p.sha256} for p, v in zip(sheet.pairs, verdicts) if p.tier == "real"}
        summary = {"claims": real, "unread_claims": [c.claim_id for c in claims if c.claim_id not in real],
                   "counts": dict(Counter(v["verdict"] for v in real.values()))}
        await self._store(
            check_rows(version, sheet, verdicts, now, judge_model_id=judge, judge_role=served_by),
            grade_row(version, "graded", now, judge_model_id=judge, judge_role=served_by, grade_summary=summary))
        await self._throw_out(now)
        return None

    async def _store(self, checks: list[dict[str, Any]], grade: Optional[dict[str, Any]] = None) -> None:
        async with self.pool.connection() as conn:
            async with conn.transaction():
                for row in checks:
                    await conn.execute(INSERT_CHECK_SQL, row)
                if grade is not None:
                    await conn.execute(INSERT_GRADE_SQL, grade)

    async def _throw_out(self, now: datetime) -> None:
        """A judge that says yes to wrong pairs has checked nothing: every version it checked in the 7 days is thrown out."""
        since = {"since": now - THROW_OUT_WINDOW}
        async with self.pool.connection() as conn:
            easy = {r["judge_verdict"]: int(r["n"]) for r in await _all(conn, EASY_VERDICTS_SQL, since)}
            if not grader_untrusted(easy):
                return
            why = f"the judge supported {easy.get('supported', 0)} of {sum(easy.get(v, 0) for v in ('supported', 'not_supported', 'restatement'))} wrong pairs in 7 days"
            for v in await _all(conn, THROW_OUT_SQL, since):
                await conn.execute(INSERT_GRADE_SQL, grade_row(
                    {"version_id": v["version_id"], "model_id": v["producer_model_id"]}, "thrown_out", now, thrown_out=True,
                    thrown_out_at=now, thrown_out_reason=why))
        logger.warning("understanding_versions_thrown_out reason=%s", why)

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            self._wake.clear()
            try:
                await self.look()
            except Exception as exc:  # noqa: BLE001 -- e.g. the database is away: say so, look again
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                logger.exception("understanding_grade_look_failed")
            waits = [asyncio.ensure_future(stop.wait()), asyncio.ensure_future(self._wake.wait())]
            _, pending = await asyncio.wait(waits, timeout=LOOK_SEC, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()

    def health(self) -> dict[str, Any]:
        return {"last_look": self.last_look, "graded_since_start": self.graded_total, "waiting_to_retry": len(self._not_before),
                "last_error": self.last_error}


"""A curiosity run Prime asks for now, in Hub's gate (scripts/prime_gate.py; rules in orion/prime/run_now.py; design
docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md).

Prime's request is one row, written down and answered at once. The run is started beside it (``attempt``), so nobody waits for
curiosity. An ask that is held stays a waiting row; the gate's sweep asks again every five minutes.

**Never a second run.** The question itself is the lock: curiosity writes it as taken by its run before the run leaves Hub
(``carry_focus``). ``attempt`` looks there first, so a run Hub started and did not manage to record is found again, not repeated.
A run that was handed over with no receipt keeps the row at "starting" until orion-durable-runs knows it, or ten minutes have shown
that it never arrived.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta
from typing import Any, Callable, Mapping, Optional

from orion.curiosity.focus import ORIGIN_SELF, UNREGISTERED_AFTER, CarriedQuestion, focus_id_for
from orion.prime import gate, run_now
from orion.prime.acts import RUN_HORIZON_SEC, chat_correlation_id
from orion.schemas.intention import INTENTION_CARRY_STEP_KEY
from orion.schemas.prime_gate import CURIOSITY_NOW, PrimeGateCuriosityV1, PrimeGateRequestV1, PrimeGateRunNowAskV1
from scripts.curiosity_investigation import CARRY_ALREADY_ASKED_REASON, PACING_ONLY_REASONS

logger = logging.getLogger("orion-hub.prime_gate")

WORKFLOW = "curiosity.investigate"
ACCEPTED = "orion-durable-runs accepted the run"
UNCONFIRMED = "Hub handed the run over and has no receipt for it yet, so it may already be on its way"
NOT_ASKED_YET = "Hub is asking curiosity"
# Prime reads what became of its asks from here. Longer than an ask can wait and its run can take.
SHOWN_FOR = timedelta(days=4)

QUESTION_SQL = "UPDATE prime_gate_event SET focus_id = $2, question = $3, refs = $4::jsonb WHERE gate_id = $1 AND focus_id IS NULL"
ROW_SQL = """
SELECT e.*, f.offered_run_id AS taken_by, f.offered_at AS taken_at
  FROM prime_gate_event e LEFT JOIN curiosity_focus_request f USING (focus_id) WHERE e.gate_id = $1
"""
# The one count that stops a run (Orion can read it here): the ones that started today, and any that may have.
USED_SQL = f"""
SELECT count(*) FROM prime_gate_event WHERE kind = '{CURIOSITY_NOW}' AND gate_id <> $2
   AND (started_at >= $1 OR (started_at IS NULL AND run_id IS NOT NULL AND ended_at IS NULL))
"""
TAKEN_BY_SQL = "SELECT offered_run_id FROM curiosity_focus_request WHERE focus_id = $1"
# A stop that came before Hub had written down which run it started: the question knows the run.
STOPPED_UNRECORDED_SQL = f"""
SELECT e.gate_id, f.offered_run_id AS run_id, f.offered_at < $1 AS settled
  FROM prime_gate_event e JOIN curiosity_focus_request f USING (focus_id)
 WHERE e.kind = '{CURIOSITY_NOW}' AND e.state = 'stopped' AND e.run_id IS NULL AND f.offered_run_id IS NOT NULL
"""
# Written with the question's claim, before the run leaves Hub: a run that is cancelled elsewhere takes its id off the question.
# "waiting" until it is handed over, also when an earlier run was lost.
CLAIMED_SQL = "UPDATE prime_gate_event SET run_id = $2, state = 'waiting', reason = $3 WHERE gate_id = $1 AND ended_at IS NULL"
RUN_ID_SQL = "UPDATE prime_gate_event SET run_id = $2 WHERE gate_id = $1 AND run_id IS NULL"
WAIT_SQL = """
UPDATE prime_gate_event SET state = 'waiting', reason = $2, run_id = NULL, deadline_at = decided_at + $3::interval
 WHERE gate_id = $1 AND ended_at IS NULL AND started_at IS NULL RETURNING *
"""
# Also on a row that ended while curiosity was being asked (a stop): its run must be known to be cancelled.
START_SQL = """
UPDATE prime_gate_event
   SET run_id = $2, started_at = coalesce(started_at, $4),
       deadline_at = CASE WHEN run_id = $2 AND state = 'starting' AND $4::timestamptz IS NULL THEN deadline_at ELSE $5 END,
       state = CASE WHEN ended_at IS NULL THEN 'starting' ELSE state END,
       reason = CASE WHEN ended_at IS NULL THEN $3 ELSE reason END,
       stop_asked_at = CASE WHEN ended_at IS NULL THEN stop_asked_at ELSE $6 END
 WHERE gate_id = $1 RETURNING *
"""
# An email that was already told goes again, as a new one, only when the last word to her was the other one (a run she was told of was
# lost), or ``$4``: another run starts than the one she was told of. In the normal path neither is ever so.
TELL_AGAIN_SQL = """
UPDATE prime_gate_email m SET status = 'pending', created_at = $3, next_try_at = NULL, combined = false, detail = 'an earlier run was lost'
 WHERE m.gate_id = $1 AND m.step = $2 AND ($4 OR EXISTS (
   SELECT 1 FROM prime_gate_email n WHERE n.gate_id = m.gate_id AND n.step IN ('waiting', 'starting') AND n.step <> m.step
      AND n.created_at > m.created_at))
"""
RECENT_SQL = f"""
SELECT gate_id, focus_id::text AS focus_id, state, reason, run_id FROM prime_gate_event
 WHERE kind = '{CURIOSITY_NOW}' AND decided_at > $1 ORDER BY decided_at DESC LIMIT 50
"""
FINISH_SQL = """
SELECT status, detail::jsonb AS detail FROM substrate_durable_run_state
 WHERE run_id = $1 AND status = ANY($2::text[]) ORDER BY generated_at DESC LIMIT 1
"""
JOURNAL_SQL = "SELECT body FROM journal_entries WHERE entry_id = $1"
# One read from the thought to what the run did with its question. Orion can run it as orion_readonly.
JOINED_SQL = """
SELECT e.gate_id, e.thought_id, e.act_id, e.state, e.focus_id, e.run_id, f.question, f.status AS question_status, f.offered_run_id,
       f.disposition, f.disposition_raw
  FROM prime_gate_event e LEFT JOIN curiosity_focus_request f USING (focus_id) WHERE e.gate_id = $1
"""


def _json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


class RunNow:
    def __init__(self, owner: Any, curiosity_provider: Callable[[], Any]) -> None:
        self.gate = owner
        self._curiosity = curiosity_provider
        self._lock = asyncio.Lock()      # one start at a time, so the count can not be passed
        self._busy: set[str] = set()     # asks on their way through curiosity

    # --- Prime's request -----------------------------------------------------------------------------------------------

    async def ask(self, req: PrimeGateRequestV1) -> tuple[str, int]:
        """Write it down. The same request again finds the same row."""
        from scripts.prime_gate import INSERT_SQL, LOCK_SQL

        now, asked = self.gate._clock(), req.curiosity
        text = gate.clean(req.to_juniper.text) if req.to_juniper is not None else ""
        subject = gate.clean(req.to_juniper.subject) if req.to_juniper is not None else ""
        question, why = (t.replace("\x00", "") for t in (asked.question, asked.why))  # not stripped: the question's id is made of them
        async with self.gate._pool().acquire() as conn, conn.transaction():
            made = await conn.execute(
                INSERT_SQL, req.gate_id, req.actor, req.thought_id, req.concern_id, req.act_id, CURIOSITY_NOW, req.beside_move, "waiting",
                NOT_ASKED_YET, why, text or None, subject or None, gate.clean(req.concern_name) or None, None, req.event_ref, None,
                req.at + run_now.WAIT_FOR, req.at, None, None)
            if str(made).endswith(" 1"):
                await conn.execute(QUESTION_SQL, req.gate_id, focus_id_for(question, why, ORIGIN_SELF, chat_correlation_id(req.thought_id)),
                                   question, json.dumps([r.model_dump() for r in asked.refs]))
            row = await conn.fetchrow(LOCK_SQL, req.gate_id)
        self.kick(req.gate_id)
        return str(row["state"]), len(row["to_juniper"] or "")

    async def take_back(self, req: PrimeGateRequestV1) -> tuple[str, int]:
        """Prime lets a waiting ask go. Only one with no run and none on its way: the state in the answer says which it was."""
        from scripts.prime_gate import INSERT_SQL, LOCK_SQL

        now, why = self.gate._clock(), gate.clean(req.reason) or "no reason given"
        async with self.gate._pool().acquire() as conn, conn.transaction():
            # An ask that is still on its way to Hub must find that it was taken back.
            await conn.execute(INSERT_SQL, req.gate_id, req.actor, req.thought_id, req.concern_id, req.act_id, CURIOSITY_NOW, False, "stopped",
                               f"Orion let it go: {why}", None, None, None, None, None, None, None, None, req.at, None, now)
            row = await conn.fetchrow(LOCK_SQL, req.gate_id)
            if row["ended_at"] is None:
                if (req.gate_id in self._busy or row["run_id"] is not None or row["started_at"] is not None
                        or await conn.fetchval(TAKEN_BY_SQL, row["focus_id"])):
                    self.kick(req.gate_id)
                    # "waiting": Hub is trying to start it right now, and whether a run comes of it is not known yet.
                    return ("starting" if row["state"] == "starting" else "waiting"), len(row["to_juniper"] or "")
                row = await self.gate._close(conn, row, gate.End("stopped", f"Orion let it go: {why}"), now) or row
        return str(row["state"]), len(row["to_juniper"] or "")

    # --- starting ------------------------------------------------------------------------------------------------------

    def kick(self, gate_id: str) -> None:
        """Try to start it beside whatever is going on."""
        if gate_id not in self._busy:
            self.gate._later("run_now", self.attempt(gate_id))

    async def attempt(self, gate_id: str) -> None:
        if gate_id in self._busy:
            return
        self._busy.add(gate_id)
        try:
            async with self._lock:
                await self._attempt(gate_id)
        finally:
            self._busy.discard(gate_id)

    async def _attempt(self, gate_id: str) -> None:
        now = self.gate._clock()
        async with self.gate._pool().acquire() as conn:
            row = await conn.fetchrow(ROW_SQL, gate_id)
            if row is None or row["ended_at"] is not None or row["started_at"] is not None or row["stop_asked_at"] is not None:
                return
            used = int(await conn.fetchval(USED_SQL, gate.day_start(now), gate_id) or 0)
        run_id = row["run_id"] or row["taken_by"]
        if run_id:
            if await self.gate._durable.get_run(run_id) is not None:  # raises when it can not be read: asked again later
                return await self._started(row, run_id, ACCEPTED, now, accepted=True)
            if row["taken_by"] and row["taken_at"] is not None and now - row["taken_at"] < UNREGISTERED_AFTER:
                if row["state"] != "starting":
                    await self._started(row, run_id, UNCONFIRMED, now, accepted=False)
                return
            # It never arrived. Curiosity frees the question itself, and only then can another run have it.
        # However many runs were lost, an ask is not older than a question can wait: it is not tried for ever.
        limit = row["decided_at"] + run_now.WAIT_FOR
        if now >= min(row["deadline_at"] or limit, limit):
            end = (gate.End("lost", "Hub handed the run over, and orion-durable-runs has no record of it") if row["run_id"] else
                   gate.End("did_not_work", f"it never started: {row['reason'] or 'no reason recorded'}"))
            async with self.gate._pool().acquire() as conn, conn.transaction():
                await self.gate._close(conn, row, end, now)
            return self.gate._later("send", self.gate.send_due())
        hold = gate.curiosity_now_wait(used) or self.why_not()
        if hold is None:
            try:
                result = await self._curiosity().tick(carry=CarriedQuestion(
                    question=row["question"], why=row["why"], correlation_id=chat_correlation_id(row["thought_id"]),
                    refs=tuple(_json(row["refs"]) or ())), skip=PACING_ONLY_REASONS, claimed=lambda run_id: self._claimed(gate_id, run_id))
            except Exception as exc:  # noqa: BLE001 -- nothing was handed over, so it can be asked again
                logger.exception("prime_gate_run_now_failed gate=%s", gate_id)
                hold = f"curiosity could not be asked ({type(exc).__name__})"
            else:
                logger.info("prime_gate_run_now gate=%s state=%s run=%s hold=%s", gate_id, result.state, result.run_id, result.hold)
                now = self.gate._clock()
                if result.state != "held":
                    sure = result.state == "started"
                    return await self._started(row, result.run_id, ACCEPTED if sure else UNCONFIRMED, now, accepted=sure)
                if result.hold == CARRY_ALREADY_ASKED_REASON and result.earlier_run_id:
                    return await self._started(row, result.earlier_run_id, UNCONFIRMED, now, accepted=False)
                hold = run_now.hold_words(result.hold)
        await self._waits(row, hold, now)

    async def _claimed(self, gate_id: str, run_id: str) -> None:
        async with self.gate._pool().acquire() as conn:
            await conn.execute(CLAIMED_SQL, gate_id, run_id, NOT_ASKED_YET)

    async def _waits(self, row: Mapping[str, Any], hold: str, now: datetime) -> None:
        from scripts.prime_gate import EMAIL_SQL

        if row["run_id"]:
            hold = f"the run Hub handed over never arrived, so it waits again: {hold}"
        async with self.gate._pool().acquire() as conn, conn.transaction():
            kept = await conn.fetchrow(WAIT_SQL, row["gate_id"], hold, run_now.WAIT_FOR)
            if kept is not None and kept["stop_asked_at"] is None:
                await conn.execute(TELL_AGAIN_SQL, row["gate_id"], "waiting", now, False)
                await conn.execute(EMAIL_SQL, row["gate_id"], "waiting", "pending", now, None)
        self.gate._later("send", self.gate.send_due())

    async def _started(self, row: Mapping[str, Any], run_id: str, reason: str, now: datetime, *, accepted: bool) -> None:
        from scripts.prime_gate import EMAIL_SQL

        async with self.gate._pool().acquire() as conn, conn.transaction():
            kept = await conn.fetchrow(START_SQL, row["gate_id"], run_id, reason, now if accepted else None,
                                       now + timedelta(seconds=RUN_HORIZON_SEC), now)
            stopped = kept["stop_asked_at"] is not None
            if kept["ended_at"] is None and not stopped:
                if accepted:  # a try with no receipt is not told again: it can be lost as well, for two days
                    await conn.execute(TELL_AGAIN_SQL, row["gate_id"], "starting", now, row["run_id"] not in (None, run_id))
                await conn.execute(EMAIL_SQL, row["gate_id"], "starting", "pending", now, None)
        if stopped:  # pressed, or taken back, while curiosity was being asked
            self.gate._later("cancel", self.gate._cancel(dict(kept)))
            return
        self.gate._later("send", self.gate.send_due())
        if accepted:  # it may have ended while nobody listened
            self.gate._later("check", self.gate.check_run(run_id))

    async def with_run(self, row: Mapping[str, Any]) -> dict[str, Any]:
        """The row, with the run its question was given when Hub had no time to write that down."""
        row = dict(row)
        if row["run_id"] is None and row.get("focus_id") is not None:
            async with self.gate._pool().acquire() as conn:
                row["run_id"] = await conn.fetchval(TAKEN_BY_SQL, row["focus_id"])
                if row["run_id"]:
                    await conn.execute(RUN_ID_SQL, row["gate_id"], row["run_id"])
        return row

    async def cancel_stopped(self) -> None:
        """Runs whose act was stopped before the run was on its record. Asked again until the run is known, or surely never came."""
        async with self.gate._pool().acquire() as conn:
            rows = await conn.fetch(STOPPED_UNRECORDED_SQL, self.gate._clock() - UNREGISTERED_AFTER)
        for row in rows:
            if await self.gate._durable.cancel(row["run_id"]) or row["settled"]:
                async with self.gate._pool().acquire() as conn:
                    await conn.execute(RUN_ID_SQL, row["gate_id"], row["run_id"])

    # --- its end -------------------------------------------------------------------------------------------------------

    async def end_of(self, row: Mapping[str, Any], run: Optional[Mapping[str, Any]], now: datetime, *,
                     detail: Optional[Mapping[str, Any]] = None) -> tuple[Optional[gate.End], dict[str, Any]]:
        """(the end or None, the run in the shape the Docker door's reader takes). ``detail``: from the end that was just announced."""
        rest: Optional[str] = ""
        async with self.gate._pool().acquire() as conn:
            record = None
            if run and detail and (detail.get("finding_text") or detail.get("error")):
                record = {"status": str(run.get("status") or ""), "detail": detail}
            else:
                found = await conn.fetchrow(FINISH_SQL, row["run_id"], sorted(gate.TERMINAL))
                record = {"status": found["status"], "detail": _json(found["detail"]) or {}} if found is not None else None
            said = (record or {}).get("detail") or {}
            text = str(said.get("finding_text") or "")
            if len(text) >= run_now.KEPT_REPLY_CHARS:
                # The journal strips what it stores, and its entry can come after the run's end.
                head, body = text.strip(), str(await conn.fetchval(JOURNAL_SQL, str(said.get("journal_entry_id"))) or "")
                at = body.find(head)
                rest = body[at + len(head):] if at >= 0 else None
        end = run_now.end_of_run(run, record, rest, now=now, deadline_at=row["deadline_at"])
        return end, {"harness_steps": {INTENTION_CARRY_STEP_KEY: {"turn_correlation_id": said.get("turn_correlation_id")}}}

    # --- reads ---------------------------------------------------------------------------------------------------------

    def why_not(self) -> Optional[str]:
        """Why no run can be asked for at all, or None."""
        curiosity = self._curiosity()
        if curiosity is None:
            return "curiosity is not running in Hub yet"
        if not curiosity.enabled:
            return run_now.hold_words("disabled")
        if not (curiosity.kickoff_via_cortex and curiosity.durable_admission_enabled):
            return "Hub runs curiosity without orion-durable-runs, so a run could not be followed or stopped"
        if not (curiosity.focus_enabled and curiosity.graph_enabled):
            return "curiosity can not take a question of its own"
        return None

    async def view(self) -> PrimeGateCuriosityV1:
        now, why_not, hold = self.gate._clock(), self.why_not(), None
        async with self.gate._pool().acquire() as conn:
            used = int(await conn.fetchval(USED_SQL, gate.day_start(now), "") or 0)
            asks = await conn.fetch(RECENT_SQL, now - SHOWN_FOR)
        if why_not is None:
            held_by = await self._curiosity().carried_hold_now()
            hold = run_now.hold_words(held_by)[:300] if held_by else None
        return PrimeGateCuriosityV1(enabled=why_not is None, why_not=why_not, per_day=gate.CURIOSITY_NOW_PER_DAY, started_today=used, hold=hold,
                                    asks=[PrimeGateRunNowAskV1(**dict(a)) for a in asks])

    async def joined(self, gate_id: str) -> dict[str, Any]:
        async with self.gate._pool().acquire() as conn:
            row = await conn.fetchrow(JOINED_SQL, gate_id)
        return dict(row) if row is not None else {}


__all__ = ["JOINED_SQL", "RunNow", "WORKFLOW"]

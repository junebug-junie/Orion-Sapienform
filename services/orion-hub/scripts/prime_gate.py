"""The gate every act of Prime's passes in Hub: one row for each act, and one email at each step Juniper should hear about.

Design: docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md. The rules are pure, in orion/prime/gate.py; the words
are in scripts/prime_gate_email.py; the pages and routes in scripts/prime_gate_routes.py. Tables:
services/orion-sql-db/manual_migration_prime_gate_v1.sql, _v2_run_now.sql and _v3_found_and_gpu.sql.

**A run is told three times.** Accepted ("queued"), on the GPU ("starting"), and finished, with what Orion found ("done"). orion-durable-runs
announces only the end, so the minute's pass asks it whether a queued run has the GPU.

**The gate never stands in front of an act.** A take-on is recorded right after its order was answered
(``IntentionDesk.order``), so nothing here can keep a run from starting or start it twice: the same run id is what
orion-durable-runs goes by. No database, no table and no orion-notify each cost a record or an email, never the act. Two things
do hold an act back, and both are asked before the start: Juniper pressed "stop this", or Prime says another general take-on is
still running (``PrimeGateNoticeV1.waits_for``).

**An email is sent once.** The row is claimed and committed before the send. An unclear send is never repeated; notify's own
record settles it later. A send that surely did not leave is tried again for 24 hours.

**Every start gets an end.** The run-state listener and the deliver route look at a run as it ends. A sweep every five minutes, and
one when Hub starts, looks at every run whose row is still open.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional
from uuid import NAMESPACE_URL, UUID, uuid5

from orion.hub.runtime_activity import get_runtime_activity
from orion.physiology.attention_pacing import CAP_EXEMPT_DOOR_POLICIES, CAP_EXEMPT_SOURCES
from orion.prime import gate
from orion.prime.intention import adapter_for
from orion.schemas.intention import (
    INTENTION_CARRY_STEP_KEY, INTENTION_CARRY_TAG, INTENTION_CARRY_WORKFLOW, IntentionDeliverResultV1, IntentionDeliverV1, IntentionOrderResultV1, IntentionOrderV1,
)
from orion.schemas.prime_gate import (
    CURIOSITY_NOW, GATE_KINDS, PROMISE, TAKE_ON, TELL_JUNIPER, UNDECIDED, PrimeGateAnswerV1, PrimeGateRequestV1, PrimeGateResultV1, PrimeGateTodayV1,
)

from scripts import prime_gate_email as mail
from scripts import prime_gate_pursuits as pursuits
from scripts import prime_gate_run_now as run_now

logger = logging.getLogger("orion-hub.prime_gate")

TICK_SEC = 60.0            # emails that are due
SWEEP_SEC = 300.0          # open runs, stuck emails, stops that did not reach the run
# How long an order waits for the gate's tables. Past it the act goes on without them.
DB_WAIT_SEC = 5.0
# A row that never got a deadline from an order (a promise says none until Hub accepts it): its concern's life, and room.
NO_DEADLINE = timedelta(hours=80)
STOPPED = "Juniper stopped it"
NAMED_FOR = timedelta(days=7)

_OPEN = "ended_at IS NULL AND state IN ('waiting', 'starting')"

INSERT_SQL = """
INSERT INTO prime_gate_event (gate_id, actor, thought_id, concern_id, act_id, kind, beside_move, state, reason, why, to_juniper,
                              subject, concern_name, source, event_ref, run_id, deadline_at, decided_at, started_at, ended_at)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19, $20)
ON CONFLICT (gate_id) DO NOTHING
"""
LOCK_SQL = "SELECT * FROM prime_gate_event WHERE gate_id = $1 FOR UPDATE"
# Words, a source and a deadline that came later fill a gap. They never replace what is stored.
FOLLOW_SQL = f"""
UPDATE prime_gate_event
   SET state = $2, reason = $3, started_at = coalesce(started_at, $4), run_id = coalesce(run_id, $5), source = coalesce(source, $6),
       deadline_at = coalesce($7, deadline_at), to_juniper = coalesce(to_juniper, $8), subject = coalesce(subject, $9)
 WHERE gate_id = $1 AND {_OPEN}
"""
CLOSE_SQL = f"""
UPDATE prime_gate_event SET state = $2, reason = $3, ask = $4, door_fact = $5, ended_at = $6, found = $7
 WHERE gate_id = $1 AND {_OPEN} RETURNING *
"""
# A block the chore's own email told stays told, whatever the rest of that delivery answers.
DELIVERY_SQL = f"""
UPDATE prime_gate_event SET delivery = $2, delivery_detail = $3 WHERE run_id = $1 AND {_OPEN} AND delivery IS DISTINCT FROM '{gate.BLOCK_TOLD}'
"""
GPU_SQL = f"UPDATE prime_gate_event SET gpu_at = $2 WHERE gate_id = $1 AND gpu_at IS NULL AND {_OPEN} RETURNING gate_id"
# A run that was stopped is not told as starting afterwards.
STOPPED_SQL = "UPDATE prime_gate_email SET status = 'already_told', detail = 'it was stopped first' WHERE gate_id = $1 AND step = 'working' AND status = 'pending'"
QUEUED_SQL = f"SELECT * FROM prime_gate_event WHERE {_OPEN} AND run_id IS NOT NULL AND started_at IS NOT NULL AND gpu_at IS NULL ORDER BY decided_at"
# Runs a page may show: every open one, and the ones of the last days.
NAMES_SQL = f"""
SELECT * FROM prime_gate_event WHERE run_id IS NOT NULL AND kind <> '{TELL_JUNIPER}' AND (ended_at IS NULL OR ended_at > $1) ORDER BY decided_at
"""
EMAIL_SQL = """
INSERT INTO prime_gate_email (gate_id, step, status, created_at, detail) VALUES ($1, $2, $3, $4, $5)
ON CONFLICT (gate_id, step) DO NOTHING
"""
# The same need: the same event, else the same concern. An email of the last 24 h that went out, or may have or still may.
SAME_NEED_SQL = """
SELECT m.gate_id, coalesce(m.sent_at, m.created_at) AS told_at FROM prime_gate_email m JOIN prime_gate_event e USING (gate_id)
 WHERE m.step = 'needs_juniper' AND m.status IN ('pending', 'sending', 'sent', 'unknown') AND m.created_at > $1
   AND m.gate_id <> $2 AND coalesce(e.event_ref, e.concern_id, e.gate_id) = $3
 ORDER BY m.created_at DESC LIMIT 1
"""
NEED_LOCK_SQL = "SELECT pg_advisory_xact_lock(hashtext('prime_gate_need:' || $1::text))"
OPEN_SQL = f"SELECT * FROM prime_gate_event WHERE {_OPEN} AND kind <> '{TELL_JUNIPER}' ORDER BY decided_at"
STOP_SQL = f"UPDATE prime_gate_event SET stop_asked_at = coalesce(stop_asked_at, $2) WHERE gate_id = $1 AND {_OPEN} RETURNING *"
# A start still on its way when she pressed stop can reach orion-durable-runs after the first cancel found no run.
STOP_AGAIN_SQL = "SELECT run_id FROM prime_gate_event WHERE stop_asked_at > $1 AND state = 'stopped' AND run_id IS NOT NULL"
STOP_ASKED_SQL = "SELECT stop_asked_at IS NOT NULL AS stopped FROM prime_gate_event WHERE gate_id = $1"

# One email in order: an earlier step that is still unsent is not sent after a later one. A run that was lost can be told as waiting
# after it was told as starting (scripts/prime_gate_run_now.py), so of those two the newer one counts. Every email carries Orion's words and when
# the act was accepted, so the later one says it all.
FOLD_SQL = """
UPDATE prime_gate_email m SET status = 'already_told', detail = 'the email about the next step carries this'
 WHERE m.status = 'pending' AND m.step IN ('waiting', 'starting', 'working') AND EXISTS (
   SELECT 1 FROM prime_gate_email n WHERE n.gate_id = m.gate_id AND n.status IN ('pending', 'sending', 'sent', 'unknown')
      AND (n.step IN ('needs_juniper', 'did_not_work', 'done')
           OR (n.step = 'working' AND m.step <> 'working')
           OR (n.step IN ('waiting', 'starting') AND n.step <> m.step AND m.step <> 'working'
               AND (n.created_at > m.created_at OR (n.created_at = m.created_at AND n.step = 'starting')))))
"""
EXPIRE_SQL = """
UPDATE prime_gate_email SET status = 'expired', detail = 'not sent in 24 hours: ' || coalesce(detail, 'no answer')
 WHERE status = 'pending' AND created_at <= $1 RETURNING gate_id, step
"""
SWITCHED_OFF_SQL = "UPDATE prime_gate_email SET status = 'switched_off', detail = 'gate emails are switched off' WHERE status = 'pending'"
DUE_SQL = """
SELECT m.gate_id AS email_gate_id, m.step, m.tries, m.combined, e.* FROM prime_gate_email m JOIN prime_gate_event e USING (gate_id)
 WHERE m.status = 'pending' AND coalesce(m.next_try_at, m.created_at) <= $1 ORDER BY m.created_at, m.gate_id, m.step
"""
# Emails, not rows: the one that carries many rows has one id.
LAST_HOUR_SQL = """
SELECT count(*) AS n, min(claimed_at) AS oldest FROM (
  SELECT notification_ids[cardinality(notification_ids)] AS nid, min(claimed_at) AS claimed_at
    FROM prime_gate_email WHERE claimed_at > $1 AND status IN ('sending', 'sent', 'unknown') GROUP BY 1) t
"""
HOLD_SQL = f"""
UPDATE prime_gate_email SET combined = true, next_try_at = $1, detail = 'held: more than {gate.EMAILS_PER_HOUR} emails in one hour'
 WHERE status = 'pending' AND (combined = false OR next_try_at IS NULL OR next_try_at <= $2)
"""
CLAIM_SQL = """
UPDATE prime_gate_email SET status = 'sending', claimed_at = $4, tries = tries + 1, notification_ids = notification_ids || $5::uuid, title = $6
 WHERE gate_id = $1 AND step = $2 AND status = 'pending' AND tries = $3 RETURNING gate_id
"""
# Only the try that is still the newest one may say how it went.
STAMP_SQL = """
UPDATE prime_gate_email SET status = $3, detail = $4, next_try_at = $5, sent_at = CASE WHEN $3 = 'sent' THEN $6 ELSE sent_at END
 WHERE gate_id = $1 AND step = $2 AND status = ANY($7::text[]) AND notification_ids[cardinality(notification_ids)] = $8::uuid
 RETURNING gate_id
"""
DOUBTS_SQL = """
SELECT gate_id, step, title FROM prime_gate_email
 WHERE status = 'unknown' AND doubt_told_at IS NULL AND claimed_at < $1 ORDER BY claimed_at
"""
DOUBT_TOLD_SQL = "UPDATE prime_gate_email SET doubt_told_at = $3 WHERE gate_id = $1 AND step = $2 AND doubt_told_at IS NULL"
UNSETTLED_SQL = """
SELECT gate_id, step, status, notification_ids, tries, title, claimed_at FROM prime_gate_email
 WHERE (status = 'sending' AND claimed_at <= $1) OR (status = 'unknown' AND claimed_at > $2) ORDER BY claimed_at
"""
RECORDS_SQL = "SELECT notification_id, status, drop_reason FROM notify_requests WHERE notification_id = ANY($1::text[])"
DOOR_SQL = """
SELECT count(*) AS n, array_agg(DISTINCT method || ' ' || path || ' (' || reason || ')') AS what
  FROM orion_docker_call WHERE decision = 'refuse' AND claimed_turn = $1
"""
EMAILS_TODAY_SQL = """
SELECT count(DISTINCT notification_ids[cardinality(notification_ids)]) FROM prime_gate_email WHERE status = 'sent' AND sent_at >= $1
"""
# The page's list and Orion's frame count the same rows. An email that was switched off is no fault and is in neither.
UNCLEAR = "status IN ('unknown', 'expired', 'skipped')"
UNCLEAR_FOR = timedelta(days=14)
# recent: from yesterday on, because an email expires 24 hours after it was written.
EMAILS_UNCLEAR_SQL = f"""
SELECT count(*) AS n, count(*) FILTER (WHERE created_at >= $1::timestamptz - interval '1 day') AS recent
  FROM prime_gate_email WHERE {UNCLEAR} AND created_at > $2
"""
# The same rows Hub's daily cap counts (scripts/endogenous_outreach_decisions.py count_sent_on).
CHAT_TODAY_SQL = """
SELECT count(*) FROM endogenous_outreach_decisions
 WHERE reason = 'sent' AND NOT forced AND decided_at >= $1
   AND coalesce(result_json->>'source', '') <> ALL($2::text[]) AND coalesce(result_json->>'door_policy', '') <> ALL($3::text[])
"""


class PrimeGate:
    def __init__(self, *, enabled: bool, email_enabled: bool, pool_provider: Callable[[], Any], durable: Any, notify: Any,
                 outreach_provider: Callable[[], Any] = lambda: None, curiosity_provider: Callable[[], Any] = lambda: None, public_base: str = "",
                 clock: Callable[[], datetime] | None = None) -> None:
        self.enabled, self.email_enabled = bool(enabled), bool(email_enabled)
        self._pool_provider, self._durable, self._notify = pool_provider, durable, notify
        self._outreach_provider = outreach_provider
        self.public_base = str(public_base or "").strip().rstrip("/")
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._send_lock = asyncio.Lock()
        self._task: Optional[asyncio.Task] = None
        self._background: set[asyncio.Task] = set()
        self.run_now = run_now.RunNow(self, curiosity_provider)

    # --- lifecycle -----------------------------------------------------------------------------------------------

    async def start(self) -> None:
        if not self.enabled:
            logger.warning("prime_gate_disabled")
            return
        self._task = asyncio.create_task(self._run())
        logger.info("prime_gate_started email=%s base_set=%s", self.email_enabled, bool(self.public_base))

    async def stop_loop(self) -> None:
        tasks = [t for t in (self._task, *self._background) if t is not None]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._task = None

    async def _run(self) -> None:
        last_sweep: Optional[datetime] = None
        while True:
            now = self._clock()
            await self._quietly("pursuits", self.tell_pursuits())
            due = last_sweep is None or (now - last_sweep).total_seconds() >= SWEEP_SEC
            if due:
                last_sweep = now
            await self._quietly("sweep" if due else "send", self.sweep() if due else self.send_due())
            await self._quietly("look", self.look())
            await asyncio.sleep(TICK_SEC)

    async def _quietly(self, what: str, work: Any) -> None:
        try:
            await work
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 -- the next pass tries again
            logger.warning("prime_gate_%s_failed err=%s: %s", what, type(exc).__name__, exc)

    def _later(self, what: str, work: Any) -> None:
        task = asyncio.create_task(self._quietly(what, work))
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def settle(self) -> None:
        """Wait for the work started in the background (tests, and a clean stop)."""
        while self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)

    def _pool(self) -> Any:
        pool = self._pool_provider()
        if pool is None:
            raise RuntimeError("no database pool")
        return pool

    @staticmethod
    async def _bounded(work: Any) -> Any:
        """The answer within DB_WAIT_SEC, or TimeoutError. It does not wait for the cancelled work: a connection that hangs also hangs
        its own cleanup, and an act would wait with it."""
        task = asyncio.ensure_future(work)
        try:
            done, _ = await asyncio.wait({task}, timeout=DB_WAIT_SEC)
        except asyncio.CancelledError:
            task.cancel()
            raise
        if not done:
            task.cancel()
            task.add_done_callback(lambda t: t.cancelled() or t.exception())
            raise TimeoutError(f"no answer from the database in {DB_WAIT_SEC:g} s")
        return task.result()

    # --- take-ons (called by IntentionDesk) ------------------------------------------------------------------------

    async def stopped(self, order: IntentionOrderV1) -> bool:
        """Juniper pressed "stop this" for this act. Unknown counts as no: a database that is away must not hold an act back."""
        if not self.enabled:
            return False
        try:
            async def read() -> Any:
                async with self._pool().acquire() as conn:
                    return await conn.fetchval(STOP_ASKED_SQL, order.prime_act_id)
            return bool(await self._bounded(read()))
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_gate_stop_unread gate=%s err=%s: %s", order.prime_act_id, type(exc).__name__, exc)
            return False

    async def record_take_on(self, order: IntentionOrderV1, result: IntentionOrderResultV1, *, waiting: Optional[str] = None) -> PrimeGateAnswerV1:
        """One order was answered. Never raises, and never changes the answer."""
        if not self.enabled:
            return PrimeGateAnswerV1(stored=False, detail="the gate is switched off in Hub")
        try:
            state, chars = await self._bounded(self._record_take_on(order, result, waiting))
        except Exception as exc:  # noqa: BLE001 -- the act has started, or was answered, without this
            logger.warning("prime_gate_take_on_unrecorded gate=%s run=%s order=%s err=%s: %s", order.prime_act_id, order.run_id,
                           result.status, type(exc).__name__, exc)
            return PrimeGateAnswerV1(stored=False, detail=f"{type(exc).__name__}: {exc}"[:300])
        logger.info("prime_gate_take_on gate=%s run=%s order=%s state=%s to_juniper_chars=%d", order.prime_act_id, order.run_id,
                    result.status, state, chars)
        # "exists": it may have ended while nobody listened
        self._later("send", self._check_then_send(order.run_id) if result.status == "exists" else self.send_due())
        self._later("names", self.show_names())
        return PrimeGateAnswerV1(stored=True, state=state, to_juniper_chars=chars)

    async def _record_take_on(self, order: IntentionOrderV1, result: IntentionOrderResultV1, waiting: Optional[str]) -> tuple[str, int]:
        now, note = self._clock(), order.gate
        accepted = result.status in ("submitted", "exists")
        words = note.to_juniper if note is not None else None
        text, subject = (gate.clean(words.text) or None, gate.clean(words.subject) or None) if words is not None else (None, None)
        if accepted:
            state, reason, step = "starting", "orion-durable-runs accepted the run", "starting"
        elif result.status == "refused":
            state, reason, step = "refused", gate.clean(result.detail) or "refused", None
        elif waiting is not None:
            state, reason, step = "waiting", gate.clean(waiting), "waiting"
        else:
            state, reason, step = "starting", f"not accepted yet: {gate.clean(result.detail) or 'no answer'}", "starting"
        deadline, source = result.horizon_at or order.horizon_at, result.source or adapter_for(order.event_ref).SOURCE
        cancel = False
        async with self._pool().acquire() as conn, conn.transaction():
            made = await conn.execute(
                INSERT_SQL, order.prime_act_id, "prime", note.thought_id if note else None, order.concern_id, order.prime_act_id, TAKE_ON,
                False, state, reason, gate.clean(order.why) or None, text, subject, gate.clean(note.concern_name) or None if note else None,
                source, order.event_ref, order.run_id, deadline or now + NO_DEADLINE, now, now if accepted else None,
                now if state == "refused" else None)
            row = await conn.fetchrow(LOCK_SQL, order.prime_act_id)
            if not str(made).endswith(" 1") and row["ended_at"] is None:
                if state == "refused":
                    # She may have been told that it starts or waits, so this is its end and not a quiet refusal.
                    await self._close(conn, row, gate.End("stopped" if row["stop_asked_at"] else "did_not_work",
                                                          STOPPED if row["stop_asked_at"] else f"it never started: {reason}"), now)
                elif row["started_at"] is None or accepted:
                    await conn.execute(FOLLOW_SQL, order.prime_act_id, state, reason, now if accepted else None, order.run_id, source,
                                       deadline, text, subject)
            row = await conn.fetchrow(LOCK_SQL, order.prime_act_id)
            if row["ended_at"] is None and step is not None and (accepted or row["started_at"] is None):
                await conn.execute(EMAIL_SQL, order.prime_act_id, step, "pending", now, None)
            cancel = accepted and row["stop_asked_at"] is not None
        if cancel:  # she pressed stop while the order was on its way
            self._later("cancel", self._cancel(dict(row)))
        return str(row["state"]), len(row["to_juniper"] or "")

    # --- everything else Prime tells the gate ------------------------------------------------------------------------

    async def ask(self, req: PrimeGateRequestV1) -> PrimeGateResultV1:
        if not self.enabled:
            return PrimeGateResultV1(gate_id=req.gate_id, status="unavailable", detail="the gate is switched off in Hub")
        try:
            state, chars = await self._bounded(self._ask(req))
        except Exception as exc:  # noqa: BLE001 -- Prime kept the request and sends it again
            logger.warning("prime_gate_ask_failed gate=%s what=%s err=%s: %s", req.gate_id, req.what, type(exc).__name__, exc)
            return PrimeGateResultV1(gate_id=req.gate_id, status="unavailable", detail=f"{type(exc).__name__}: {exc}"[:300])
        logger.info("prime_gate_ask gate=%s what=%s kind=%s state=%s to_juniper_chars=%d", req.gate_id, req.what, req.kind, state, chars)
        late_start = req.what == "started" and req.kind == TAKE_ON and req.run_id  # it may have ended already
        self._later("send", self._check_then_send(str(req.run_id)) if late_start else self.send_due())
        return PrimeGateResultV1(gate_id=req.gate_id, status="stored", state=state, to_juniper_chars=chars)

    async def _ask(self, req: PrimeGateRequestV1) -> tuple[Optional[str], int]:
        if req.kind == CURIOSITY_NOW and req.what == "ended":
            return await self.run_now.take_back(req)
        if req.kind == CURIOSITY_NOW and req.what == "start" and req.curiosity is not None:
            return await self.run_now.ask(req)
        now = self._clock()
        text = gate.clean(req.to_juniper.text) if req.to_juniper is not None else ""
        subject = gate.clean(req.to_juniper.subject) if req.to_juniper is not None else ""
        why_not = gate.clean(req.reason) or "no reason given"
        async with self._pool().acquire() as conn, conn.transaction():
            if req.what == "ended":
                row = await conn.fetchrow(LOCK_SQL, req.gate_id)
                if row is None:  # it never reached Hub, so nobody was told that it began
                    return None, 0
                end = (gate.End("stopped", f"Orion let it go: {why_not}") if req.let_go
                       else gate.End("did_not_work", why_not))
                closed = await self._close(conn, row, end, now)
                return str((closed or row)["state"]), len(row["to_juniper"] or "")
            message = req.what == "start" and req.kind == TELL_JUNIPER
            left = req.what == "promise_left" and req.kind == PROMISE
            step, email, ended = None, "pending", now
            if message:
                state, reason, step = "done", "a message to Juniper" if text else "the message was empty, so nothing was sent", "message"
                email = "pending" if text else "empty"
            elif left:
                # Ended as it is written down, so the email is not tied to the row being open. The id is the concern's: a second send adds nothing.
                state, reason, step = "promise_left", why_not, "did_not_work"
            elif req.what == "refused":
                state, reason = ("undecided" if req.kind == UNDECIDED else "refused"), why_not   # time that ran out is not Orion's no
            elif req.what == "waiting" and req.kind == TAKE_ON:
                state, reason, step, ended = "waiting", why_not, "waiting", None
            elif req.what == "started" and req.kind == TAKE_ON and req.run_id:
                # Hub accepted the order and could not record it then. The run is already on its way.
                state, reason, step, ended = "starting", "orion-durable-runs accepted the run", "starting", None
            else:
                state = "refused"
                reason = (f"Hub does not start {req.kind} here" if req.kind in GATE_KINDS
                          else f"Hub does not know the act {req.kind!r}") + ", so nothing ran"
            await conn.execute(INSERT_SQL, req.gate_id, req.actor, req.thought_id, req.concern_id, req.act_id, req.kind, req.beside_move, state,
                               reason, gate.clean(req.why) or None, text or None, subject or None, gate.clean(req.concern_name) or None,
                               req.source, req.event_ref, req.run_id, (req.deadline_at or now + NO_DEADLINE) if ended is None else None, req.at,
                               req.at if message or step == "starting" else None, ended)
            row = await conn.fetchrow(LOCK_SQL, req.gate_id)
            if step == "starting" and row["ended_at"] is None:
                await conn.execute(FOLLOW_SQL, req.gate_id, state, reason, req.at, req.run_id, req.source, req.deadline_at, text or None, subject or None)
            if step is not None and (message or left or row["ended_at"] is None) and not (step == "waiting" and row["started_at"] is not None):
                await conn.execute(EMAIL_SQL, req.gate_id, step, email, now, None)
            row = await conn.fetchrow(LOCK_SQL, req.gate_id)
        return str(row["state"]), len(row["to_juniper"] or "")

    # --- ends ---------------------------------------------------------------------------------------------------------

    async def _close(self, conn: Any, row: Mapping[str, Any], end: gate.End, now: datetime, *, door: Optional[str] = None) -> Any:
        """The first end wins. Writes the end and, when Juniper should hear of it, its email row, in the caller's transaction."""
        closed = await conn.fetchrow(CLOSE_SQL, row["gate_id"], end.state, end.reason, end.ask, door, now, end.found)
        if closed is not None and end.state == "stopped":
            await conn.execute(STOPPED_SQL, row["gate_id"])
        if closed is None or end.state not in ("needs_juniper", "did_not_work", "not_confirmed", "lost", "done"):
            return closed
        step = end.state if end.state in ("needs_juniper", "done") else "did_not_work"
        status, detail = "pending", None
        if end.told_by is not None:
            status, detail = "already_told", f"told by {end.told_by}"
        elif step == "needs_juniper":
            need = str(row["event_ref"] or row["concern_id"] or row["gate_id"])
            await conn.execute(NEED_LOCK_SQL, need)
            before = await conn.fetchrow(SAME_NEED_SQL, now - gate.SAME_NEED, row["gate_id"], need)
            if before is not None:
                status, detail = "already_told", f"the same need was told {before['told_at']:%Y-%m-%d %H:%M} UTC ({before['gate_id']})"
        await conn.execute(EMAIL_SQL, row["gate_id"], step, status, now, detail)
        logger.info("prime_gate_ended gate=%s run=%s state=%s email=%s", row["gate_id"], row["run_id"], end.state, status)
        return closed

    async def on_run_state(self, state: Any) -> None:
        """Hook for Hub's durable run-state listener. Never blocks it."""
        if (not self.enabled or getattr(state, "workflow", None) not in (INTENTION_CARRY_WORKFLOW, run_now.WORKFLOW)
                or getattr(state, "status", None) not in gate.TERMINAL):
            return
        self._later("check", self.check_run(str(state.run_id), detail=getattr(state, "detail", None)))

    async def delivered(self, req: IntentionDeliverV1, result: IntentionDeliverResultV1) -> None:
        """The deliver route answered. Stored before Prime hears it, because Prime can close the act on it and never ask again. Never
        raises, and costs the answer at most DB_WAIT_SEC."""
        if self.enabled and result.status not in ("not_ready", "unavailable"):
            await self._delivery(req.run_id, (result.status, gate.clean(result.detail)))

    async def block_told(self, run_id: str) -> None:
        """The chore's own email about its block was accepted. Said before the rest of that delivery, which can keep failing."""
        if self.enabled:
            await self._delivery(run_id, (gate.BLOCK_TOLD, ""))

    async def _delivery(self, run_id: str, answer: tuple[str, str]) -> None:

        async def store() -> None:
            async with self._pool().acquire() as conn:
                await conn.execute(DELIVERY_SQL, run_id, *answer)
        try:
            await self._bounded(store())
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_gate_delivery_unrecorded run=%s err=%s: %s", run_id, type(exc).__name__, exc)
        self._later("check", self.check_run(run_id, delivered=answer))

    async def _check_then_send(self, run_id: str) -> None:
        """A start whose run may have ended already. The check comes first, so that one email says both. A failed check holds nothing back."""
        await self._quietly("check", self.check_run(run_id))
        await self.send_due()

    async def check_run(self, run_id: str, *, delivered: Optional[tuple[str, str]] = None, detail: Optional[Mapping[str, Any]] = None) -> None:
        async with self._pool().acquire() as conn:
            rows = await conn.fetch(f"SELECT * FROM prime_gate_event WHERE run_id = $1 AND {_OPEN}", run_id)
        for row in rows:
            await self._check(row, delivered=delivered, detail=detail)

    async def _check(self, row: Mapping[str, Any], *, delivered: Optional[tuple[str, str]] = None, detail: Optional[Mapping[str, Any]] = None) -> None:
        if row["kind"] == CURIOSITY_NOW and row["started_at"] is None:
            return self.run_now.kick(row["gate_id"])
        run = await self._durable.get_run(row["run_id"]) if row["run_id"] else None  # raises when it cannot be read: asked again later
        now, on_gpu, over = self._clock(), gate.gpu_at(run), str((run or {}).get("status") or "") in gate.TERMINAL
        if row["delivery"] == gate.BLOCK_TOLD:
            delivered = None  # the row knows better than a later answer
        delivered = delivered or ((row["delivery"], row["delivery_detail"] or "") if row["delivery"] else None)
        if row["kind"] == CURIOSITY_NOW:
            end, run = await self.run_now.end_of(row, run, now, detail=detail)
        else:
            end = gate.end_of_run(row["source"], run, now=now, deadline_at=row["deadline_at"], delivered=delivered)
        if end is not None and end.state == "stopped" and row["stop_asked_at"] is not None:
            end = gate.End("stopped", STOPPED)
        if end is not None and end.state == "lost" and row["started_at"] is None:
            end = gate.End("did_not_work", f"it never started: {row['reason'] or 'no reason recorded'}")
        if end is None:
            if run is not None and row["started_at"] is None:  # it runs, and the answer that said so was lost
                async with self._pool().acquire() as conn:
                    await conn.execute(FOLLOW_SQL, row["gate_id"], "starting", "orion-durable-runs has the run", now, row["run_id"], None, None, None, None)
            if on_gpu is not None and row["gpu_at"] is None and not over:
                async with self._pool().acquire() as conn, conn.transaction():
                    first = await conn.fetchval(GPU_SQL, row["gate_id"], on_gpu)
                    if first is not None and row["stop_asked_at"] is None:
                        await conn.execute(EMAIL_SQL, row["gate_id"], "working", "pending", now, None)
                if first is not None:
                    self._later("send", self.send_due())
            return
        door = await self._door_fact(run) if end.state == "needs_juniper" else None
        async with self._pool().acquire() as conn, conn.transaction():
            if on_gpu is not None:  # a short run can end between two looks
                await conn.fetchval(GPU_SQL, row["gate_id"], on_gpu)
            closed = await self._close(conn, row, end, now, door=door)
        if closed is not None:
            if on_gpu is None and end.state in ("done", "needs_juniper"):  # it did run, so its history should have the event
                logger.warning("prime_gate_no_gpu_time run=%s: no %s in its history, so no starting email", row["run_id"], gate.GRANT_EVENT)
            self._later("send", self.send_due())

    async def _door_fact(self, run: Optional[Mapping[str, Any]]) -> Optional[str]:
        """What the Docker door refused in that run's turn, from the door's own record. Never costs her the email."""
        turn = (((run or {}).get("harness_steps") or {}).get(INTENTION_CARRY_STEP_KEY) or {}).get("turn_correlation_id")
        if not turn:
            return None
        try:
            async with self._pool().acquire() as conn:
                row = await conn.fetchrow(DOOR_SQL, str(turn))
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_gate_door_unread turn=%s err=%s: %s", turn, type(exc).__name__, exc)
            return None
        if row is None or not row["n"]:
            return None
        what = list(row["what"] or [])
        return (f"The Docker door's record shows {row['n']} refused call(s) in that run: {'; '.join(what[:3])}"
                f"{'; and others' if len(what) > 3 else ''}. The record can miss some, and they may have nothing to do with what is needed.")

    # --- "stop this" ----------------------------------------------------------------------------------------------------

    async def stop(self, gate_id: str) -> tuple[str, str]:
        """(state, a plain sentence). From here on nothing starts for this act, also when its run could not be reached."""
        async with self._pool().acquire() as conn:
            row = await conn.fetchrow(STOP_SQL, gate_id, self._clock())
            if row is None:
                row = await conn.fetchrow("SELECT * FROM prime_gate_event WHERE gate_id = $1", gate_id)
                if row is None:
                    raise KeyError(gate_id)
                return str(row["state"]), f"It had already ended: {str(row['state']).replace('_', ' ')}."
        logger.info("prime_gate_stop_asked gate=%s run=%s", gate_id, row["run_id"])
        try:
            return await self._cancel(dict(row))
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_gate_stop_unconfirmed gate=%s run=%s err=%s: %s", gate_id, row["run_id"], type(exc).__name__, exc)
            return str(row["state"]), "The stop is saved and nothing new starts for it. Its run could not be reached yet, so Hub asks again every 5 minutes."

    async def _cancel(self, row: Mapping[str, Any]) -> tuple[str, str]:
        run = None
        if row["kind"] == CURIOSITY_NOW:
            row = await self.run_now.with_run(row)
        if row["run_id"] and await self._durable.cancel(row["run_id"]):
            run = await self._durable.get_run(row["run_id"])
        if run is not None and str(run.get("status") or "") in gate.TERMINAL - {"cancelled"}:
            async with self._pool().acquire() as conn:  # there was nothing to stop, so its reply may still be used
                await conn.execute("UPDATE prime_gate_event SET stop_asked_at = NULL WHERE gate_id = $1", row["gate_id"])
            await self.check_run(row["run_id"])
            return str(row["state"]), "Its run had already finished before the stop reached it."
        async with self._pool().acquire() as conn, conn.transaction():
            closed = await self._close(conn, row, gate.End("stopped", STOPPED), self._clock())
        return "stopped", "Stopped." if closed is not None else "It had already ended."

    # --- what the pages show, and who has the GPU ------------------------------------------------------------------------

    async def look(self) -> None:
        """Every minute: which queued run has the GPU now. One that cannot be read ends this pass: the next would wait as long."""
        async with self._pool().acquire() as conn:
            rows = await conn.fetch(QUEUED_SQL)
        try:
            for row in rows:
                await self._check(row)
        finally:
            await self.show_names()

    async def names(self) -> dict[str, dict[str, str]]:
        """run id -> what the run is, in words, and the page about it."""
        async with self._pool().acquire() as conn:
            rows = await conn.fetch(NAMES_SQL, self._clock() - NAMED_FOR)
        return {str(r["run_id"]): {"name": mail.run_name(r), "url": f"/prime/gate/{r['gate_id']}"} for r in rows}

    async def show_names(self) -> None:
        """The words for the strip at the top of Hub, which knows a carried run only by its concern's id. Kept in memory there, so
        they are said again every minute: a Hub that was restarted has them back."""
        async with self._pool().acquire() as conn:
            rows = await conn.fetch(NAMES_SQL, self._clock())
        for row in rows:
            if row["kind"] == TAKE_ON and row["concern_id"]:
                get_runtime_activity().set_source_label(f"{INTENTION_CARRY_TAG}:{row['concern_id']}", mail.run_name(row), url=f"/prime/gate/{row['gate_id']}")

    # --- the sweep ------------------------------------------------------------------------------------------------------

    async def sweep(self) -> None:
        async with self._pool().acquire() as conn:
            rows = await conn.fetch(OPEN_SQL)
            again = await conn.fetch(STOP_AGAIN_SQL, self._clock() - gate.TRY_FOR)
        for row in rows:
            await self._quietly("check", self._cancel(dict(row)) if row["stop_asked_at"] is not None else self._check(row))
        for row in again:
            await self._quietly("stop", self._durable.cancel(row["run_id"]))
        await self._quietly("stop", self.run_now.cancel_stopped())
        await self._quietly("settle", self._settle_emails())
        await self.send_due()

    async def _settle_emails(self) -> None:
        now = self._clock()
        async with self._pool().acquire() as conn:
            rows = await conn.fetch(UNSETTLED_SQL, now - gate.STUCK_AFTER, now - gate.TRY_FOR)
            if not rows:
                return
            ids = sorted({str(n) for r in rows for n in r["notification_ids"]})
            records = {str(r["notification_id"]): (str(r["status"]), r["drop_reason"]) for r in await conn.fetch(RECORDS_SQL, ids)}
        sent: dict[str, list[Mapping[str, Any]]] = {}
        for row in rows:
            tries = [str(n) for n in row["notification_ids"]]
            status = gate.status_from_record(tries, records)
            if status == row["status"]:
                continue
            why = records.get(tries[-1], (None, None))[1] if tries else None
            detail = f"settled from orion-notify's record: {why or records.get(tries[-1], ('none',))[0]}" if status != "unknown" else "no clear answer, and orion-notify has no record of it yet"
            if await self._stamp([row], status, detail, tries[-1], now, tries=row["tries"], was=[row["status"]]) and status == "sent":
                sent.setdefault(tries[-1], []).append(row)
        for nid, group in sent.items():
            self._history(nid, group)

    async def _stamp(self, rows: list[Mapping[str, Any]], status: str, detail: Optional[str], nid: str, now: datetime, *, tries: int, was: list[str]) -> int:
        done = 0
        async with self._pool().acquire() as conn, conn.transaction():
            for row in rows:
                done += await conn.fetchval(STAMP_SQL, row["gate_id"], row["step"], status, (detail or "")[:500] or None,
                                            gate.next_try(tries, now) if status == "pending" else None, now, was, UUID(nid)) is not None
        return done

    async def tell_pursuits(self) -> None:
        """What Orion took up, and what they asked on its trail, since the last look (scripts/prime_gate_pursuits.py)."""
        async with self._pool().acquire() as conn:
            new = await pursuits.write_rows(conn, self._clock())
        if new:
            logger.info("prime_gate_pursuits new=%s", ",".join(new))

    # --- sending --------------------------------------------------------------------------------------------------------

    async def send_due(self) -> int:
        """Send what is due. Returns how many emails went to orion-notify."""
        async with self._send_lock:
            now = self._clock()
            async with self._pool().acquire() as conn:
                if not self.email_enabled:
                    await conn.execute(SWITCHED_OFF_SQL)
                    return 0
                await conn.execute(FOLD_SQL)
                for row in await conn.fetch(EXPIRE_SQL, now - gate.TRY_FOR):
                    logger.error("prime_gate_email_expired gate=%s step=%s", row["gate_id"], row["step"])
                rows = await conn.fetch(DUE_SQL, now)
            held = [r for r in rows if r["combined"]]
            # What was held goes first. Behind the new ones it would lose each freed place to them, until it is too old to send.
            batches = ([held] if held else []) + [[r] for r in rows if not r["combined"]]
            sent = 0
            for batch in batches:
                async with self._pool().acquire() as conn:
                    hour = await conn.fetchrow(LAST_HOUR_SQL, self._clock() - gate.HOUR)
                    if hour["n"] >= gate.EMAILS_PER_HOUR:
                        logger.error("prime_gate_email_flood n=%s: the rest of this hour goes in one email", hour["n"])
                        await conn.execute(HOLD_SQL, hour["oldest"] + gate.HOUR, self._clock())
                        break
                sent += await self._send(batch)
            return sent

    async def _send(self, batch: list[Mapping[str, Any]]) -> int:
        now = self._clock()
        key = "|".join(f"{r['gate_id']}:{r['step']}:{r['tries'] + 1}" for r in batch)
        nid, tries = uuid5(NAMESPACE_URL, f"orion:prime_gate_email:{key}"), max(r["tries"] for r in batch) + 1
        async with self._pool().acquire() as conn, conn.transaction():
            batch = [r for r in batch if await conn.fetchval(CLAIM_SQL, r["gate_id"], r["step"], r["tries"], now, nid, mail.title(r, r["step"]))]
        if not batch:
            return 0
        async with self._pool().acquire() as conn:
            doubts = [d for d in await conn.fetch(DOUBTS_SQL, now - gate.DOUBT_AFTER)]
        names = [str(d["title"] or "a notice") for d in doubts]
        status, detail = "unknown", None
        try:
            request = (mail.build(batch[0], batch[0]["step"], notification_id=nid, base=self.public_base, doubts=names) if len(batch) == 1
                       else mail.build_combined([(r, r["step"]) for r in batch], notification_id=nid, base=self.public_base, doubts=names))
        except Exception as exc:  # noqa: BLE001 -- nothing left this process, so it may be tried again
            logger.exception("prime_gate_email_unbuildable gate=%s", key)
            status, detail = "pending", f"the email could not be written: {type(exc).__name__}"
        else:
            try:
                answer = await asyncio.to_thread(self._notify.post, request)
                status, detail = gate.status_after(answer.email_status, answer.detail), answer.detail
            except Exception as exc:  # noqa: BLE001
                status = "pending" if self._notify.never_reached(exc) else "unknown"
                detail = f"orion-notify gave no answer: {type(exc).__name__}: {exc}"
        now = self._clock()
        await self._stamp(batch, status, detail, str(nid), now, tries=tries, was=["sending"])
        logger.log(logging.INFO if status == "sent" else logging.WARNING, "prime_gate_email gate=%s id=%s status=%s detail=%s", key, nid,
                   status, detail)
        if status == "sent":
            async with self._pool().acquire() as conn:
                for d in doubts:
                    await conn.execute(DOUBT_TOLD_SQL, d["gate_id"], d["step"], now)
            self._history(str(nid), batch)
        return 1

    def _history(self, notification_id: str, rows: list[Mapping[str, Any]]) -> None:
        """One row in the shared record of what Orion sent her. prime_gate_email stays the exact one: this can miss a row."""
        outreach = self._outreach_provider()
        try:
            if outreach is None:
                raise RuntimeError("outreach is not ready")
            outreach.record_gate_email(notification_id=notification_id, gate_ids=[f"{r['gate_id']}:{r['step']}" for r in rows])
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_gate_history_unwritten id=%s err=%s: %s", notification_id, type(exc).__name__, exc)

    # --- reads -----------------------------------------------------------------------------------------------------------

    async def today(self) -> PrimeGateTodayV1:
        start = gate.day_start(self._clock())
        async with self._pool().acquire() as conn:
            emails = await conn.fetchval(EMAILS_TODAY_SQL, start)
            unclear = await conn.fetchrow(EMAILS_UNCLEAR_SQL, start, self._clock() - UNCLEAR_FOR)
            chat = await conn.fetchval(CHAT_TODAY_SQL, start, list(CAP_EXEMPT_SOURCES), list(CAP_EXEMPT_DOOR_POLICIES))
        return PrimeGateTodayV1(day=f"{start:%Y-%m-%d}", emails_sent=int(emails or 0), emails_unclear=unclear["n"], emails_unclear_recent=unclear["recent"],
                                chat_sends_on_the_cap=int(chat or 0))

    async def record(self, gate_id: str) -> Optional[dict[str, Any]]:
        async with self._pool().acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM prime_gate_event WHERE gate_id = $1", gate_id)
            if row is None:
                return None
            emails = await conn.fetch("SELECT * FROM prime_gate_email WHERE gate_id = $1 ORDER BY created_at, step", gate_id)
        asked = await self.run_now.joined(gate_id) if row["kind"] == CURIOSITY_NOW else None
        return {**dict(row), "emails": [dict(e) for e in emails], **({"asked": asked} if asked else {})}

    async def recent(self, limit: int = 100) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """(the newest acts, every email of the last 14 days that Hub cannot say reached her)."""
        async with self._pool().acquire() as conn:
            acts = await conn.fetch("SELECT * FROM prime_gate_event ORDER BY decided_at DESC LIMIT $1", limit)
            bad = await conn.fetch("SELECT * FROM prime_gate_email WHERE " + UNCLEAR + " AND created_at > $1 "
                                   "ORDER BY created_at DESC", self._clock() - UNCLEAR_FOR)
        return [dict(a) for a in acts], [dict(b) for b in bad]


__all__ = ["DB_WAIT_SEC", "PrimeGate", "STOPPED", "SWEEP_SEC", "TICK_SEC"]

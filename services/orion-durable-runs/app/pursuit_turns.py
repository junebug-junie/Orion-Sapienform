"""The next turn of a pursuit: carries out a choice Orion stored, when it is due (design docs/superpowers/specs/2026-12-25-orion-pursuit-design.md).

* ``one``: one pursuit, one pass. Due and inside the budget: claim the turn, then submit its run. Else write what holds it.
* ``begin``: called when the turn has its GPU seat, before the harness runs. It takes the pursuit for that turn and gives the prompt its trail.
* ``PursuitTurnRunner``: the harness step of the workflow pursuit.turn. It calls ``begin``, shows Orion their now, then runs the turn.

Only a stored choice starts a turn. A turn that ends with none leaves the pursuit paused. Every write is made under the lock of
app/pursuit_store.py, and submits and cancels are sent after the commit. A crash between the two is mended by the next pass: the claim holds
the exact request, and the registry gives back the stored run for a run id it knows.

Logs and /health carry ids, counts and error types only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable, Literal, Optional
from zoneinfo import ZoneInfo

from app.harness_step import TURN_NOT_RUN_ERRORS, HarnessTurnRefused
from app.pursuit_now import PursuitNow, render
from app.pursuit_store import LOCK_SQL, SENT_AT, Pursuits, _insert, _rows
from orion.pursuit.turn_prompt import fill, turn_prompt
from orion.schemas.durable_run import CuriosityTurnRequestV1, CuriosityTurnResultV1, DurableRunRequestV1
from orion.schemas.orion_pursuit import (
    PURSUIT_TURN_MARKED_TAG, PURSUIT_TURN_TAG, PURSUIT_TURN_WORKFLOW, WAIT_RECORD_PREFIX, OrionPursuitTurnV1, OrionPursuitV1, PursuitTurnBriefV1,
    PursuitTurnEndV1, pursuit_turn_run_id,
)
from orion.schemas.orion_want import WAIT_JUNIPER_CHAT, WAIT_NEXT_TOUCH
from orion.schemas.resource_admission import ResourceRequirementV1
from orion.schemas.said import speaker_is_juniper_sql
from orion.wants.offers import self_made

logger = logging.getLogger("orion-durable-runs.pursuit")

DENVER = ZoneInfo("America/Denver")
MORNING_HOUR = 6
TURNS_A_DAY, TURNS_IN_A_ROW = 8, 4      # Juniper, 2026-12-25. Review after two weeks of real use
TICK_SEC = 15.0
STARVED_AFTER = timedelta(hours=24)
RUN_DEADLINE = timedelta(hours=28)      # past the starving, so a turn that began late keeps its whole time and its retries
PASS_TIMEOUT_SEC = 120.0                # a pass that hangs is cut off, and the next one starts. What it left half done is mended then
STALLED_AFTER = timedelta(minutes=5)    # no whole pass for this long: nothing starts, so nothing may say that it does
END_GRACE = timedelta(minutes=2)        # Hub reports a turn's end next to its answer. After this nobody will
OUTSIDE_WAITS = (WAIT_JUNIPER_CHAT, WAIT_NEXT_TOUCH)    # what arrived was not Orion's own making. A record: may be, so it does not count
DAY_HELD = f"the limit of {TURNS_A_DAY} turns a day that start by themselves"
ROW_HELD = f"the limit of {TURNS_IN_A_ROW} turns in a row for one pursuit, until {MORNING_HOUR}:00 in Denver"

# What came due first goes first, or the same few would take the day's places every day. LEFT_OVER_SQL: a crash between an end and its cancel.
PIDS_SQL = """
SELECT p.pursuit_id FROM orion_pursuit p LEFT JOIN orion_pursuit_turn t ON t.pursuit_id = p.pursuit_id AND t.ended_at IS NULL
WHERE p.state = 'waiting' OR t.run_id IS NOT NULL OR EXISTS (SELECT 1 FROM orion_pursuit_turn o JOIN durable_admission_runs r USING (run_id)
  WHERE o.pursuit_id = p.pursuit_id AND o.ended_at IS NOT NULL AND r.terminal IS NULL)
ORDER BY t.due_at NULLS LAST, p.state_at, p.pursuit_id
"""
LEFT_OVER_SQL = """
SELECT run_id FROM orion_pursuit_turn t JOIN durable_admission_runs r USING (run_id)
WHERE t.pursuit_id = %(p)s AND t.ended_at IS NOT NULL AND r.terminal IS NULL LIMIT 1
"""
# Her next message, by the time she sent it: one she wrote before the choice is not the one it waits for, though its row is stored later.
JUNIPER_WROTE_SQL = f"""
SELECT 1 AS y FROM chat_history_log c WHERE c.source = 'hub_orion' AND btrim(coalesce(c.prompt, '')) <> '' AND {speaker_is_juniper_sql("c")}
  AND c.created_at > (%(since)s::timestamptz AT TIME ZONE 'UTC') AND {SENT_AT} > (%(since)s::timestamptz AT TIME ZONE 'UTC')
  AND c.correlation_id IS DISTINCT FROM %(own_turn)s AND c.reply_turn_id IS DISTINCT FROM %(own_turn)s LIMIT 1
"""
# What the earlier tries of this turn took in. A try that never reached Hub took in nothing.
TRIES_SQL = """
SELECT turn_id, ran, outside_sources FROM orion_pursuit_moment WHERE pursuit_id = %(p)s AND verdict = 'turn_ended' AND turn_id = ANY(%(turns)s::text[])
"""
OPEN_SQL = "SELECT * FROM orion_pursuit_turn WHERE pursuit_id = %(p)s AND ended_at IS NULL"
RUN_SQL = "SELECT terminal, updated_at FROM durable_admission_runs WHERE run_id = %(r)s"
DAY_SQL = """
SELECT count(*) AS n FROM orion_pursuit_turn
WHERE began_at >= %(day)s OR (claimed_at IS NOT NULL AND began_at IS NULL AND ended_at IS NULL)
"""
ROW_SQL = """
SELECT count(*) AS n FROM orion_pursuit_turn WHERE pursuit_id = %(p)s AND began_at >= greatest(%(morning)s::timestamptz,
  (SELECT max(due_at) FROM orion_pursuit_turn WHERE pursuit_id = %(p)s AND next_kind = 'wait' AND wait_ref = ANY(%(outside)s::text[])))
"""
WAITING_IN_SQL = "SELECT turn_id FROM orion_pursuit_moment WHERE pursuit_id = %(p)s AND verdict = 'waiting' ORDER BY at DESC, moment_id DESC LIMIT 1"
LAST_CHOICE_SQL = """
SELECT turn_id FROM orion_pursuit_moment WHERE pursuit_id = %(p)s AND said_by = 'orion' ORDER BY at DESC, moment_id DESC LIMIT 1
"""
TOUCHES_SQL = "SELECT kind, record_ref FROM orion_want_touch WHERE want_id = %(w)s AND touched_at > %(since)s"
HELD_AT_SQL = """
SELECT event, payload->'detail'->>'reason' AS reason FROM durable_resource_events
WHERE run_id = %(r)s AND event IN ('run.economy_held', 'run.economy_admitted', 'run.waiting_resource') ORDER BY generated_at DESC LIMIT 1
"""


def day_start(now: datetime) -> datetime:
    return now.astimezone(DENVER).replace(hour=0, minute=0, second=0, microsecond=0)


def last_morning(now: datetime) -> datetime:
    local = now.astimezone(DENVER)
    morning = local.replace(hour=MORNING_HOUR, minute=0, second=0, microsecond=0)
    return morning if morning <= local else morning - timedelta(days=1)


@dataclass(frozen=True)
class Begun:
    """``go``: run the turn. ``done``: an earlier attempt already stored a choice. ``refused``: this turn is not wanted any more."""

    status: Literal["go", "done", "refused"]
    why: str = ""
    pursuit_id: str = ""
    text: str = ""
    marked: bool = False


class PursuitTurns:
    """``runs``: the process's AdmissionRuntime (submit, control), or None while durable admission is off: then nothing starts."""

    def __init__(self, desk: Pursuits, runs: Callable[[], Any], *, enabled: bool = True) -> None:
        self.desk, self.runs, self.enabled = desk, runs, bool(enabled)
        self.counts: dict[str, int] = {}
        self.last_error: Optional[str] = None
        self.last_pass_at: Optional[datetime] = None
        self._since, self._said_stalled = desk.now(), False
        self._tasks: set[asyncio.Task] = set()
        desk.turns_start, desk.on_stopped = self.starting, self.stopped

    def on(self) -> bool:
        return self.enabled and self.runs() is not None

    def stalled(self) -> bool:
        return self.on() and self.desk.now() - (self.last_pass_at or self._since) >= STALLED_AFTER

    def starting(self) -> bool:
        """Whether a due choice really starts a turn: switched on, and the loop still passes. Orion's list, Prime's frame and the card say this,
        and a want is quiet for its waiting pursuit only while it holds (app/want_life.py)."""
        stalled = self.stalled()
        if stalled and not self._said_stalled:
            logger.error("pursuit_turns_stalled last_pass_at=%s last_error=%s", self.last_pass_at, self.last_error)
        self._said_stalled = stalled
        return self.on() and not stalled

    # --- one pass ----------------------------------------------------------------------------------------------------

    async def tick(self) -> None:
        async with self.desk.pool.connection() as conn:
            pids = [r["pursuit_id"] for r in await _rows(conn, PIDS_SQL)]
        failed = None
        for pid in pids:
            try:
                await self.one(pid)
            except Exception as exc:  # noqa: BLE001 -- one pursuit never stops the others. The next pass tries it again
                failed = type(exc).__name__
                self._count("errors")
                logger.warning("pursuit_turn_pass_failed pursuit=%s err=%s", pid, failed)
        self.last_error, self.last_pass_at = failed, self.desk.now()

    async def one(self, pursuit_id: str) -> None:
        async with self.desk.pool.connection() as conn, conn.transaction():
            await conn.execute(LOCK_SQL)
            p = await self.desk._get(conn, pursuit_id)
            open_ = await _rows(conn, OPEN_SQL, p=pursuit_id)
            left = await _rows(conn, LEFT_OVER_SQL, p=pursuit_id)
            if left:        # its run is not over, so nothing new is claimed before this cancel has worked
                send = ("cancel", left[0]["run_id"])
            else:
                send = await (self._settle(conn, p, OrionPursuitTurnV1.model_validate(open_[0])) if open_ else self._due(conn, p))
        if send is None:
            return
        what, value = send
        if (runs := self.runs()) is None:
            return
        if what == "submit":
            await runs.submit(DurableRunRequestV1.model_validate(value))
        else:
            await runs.control(value, "cancel")
        self._count(what)
        logger.info("pursuit_turn_%s pursuit=%s", what, pursuit_id)

    async def _due(self, conn: Any, p: OrionPursuitV1) -> Optional[tuple[str, Any]]:
        # While a turn holds it, the choice can still be changed: "go on now" waits for the turn that said it.
        if p.state != "waiting" or p.active_turn_id is not None or not self.on() or not await self._is_due(conn, p):
            return None
        now = self.desk.now()       # after the read
        [n] = await _rows(conn, "SELECT coalesce(max(claim_no), 0) + 1 AS n FROM orion_pursuit_turn WHERE pursuit_id = %(p)s", p=p.pursuit_id)
        t = OrionPursuitTurnV1(run_id=pursuit_turn_run_id(p.pursuit_id, n["n"]), pursuit_id=p.pursuit_id, claim_no=n["n"], choice_at=p.state_at,
                               next_kind=p.next_kind, wait_ref=p.wait_ref, due_at=now)
        await conn.execute(_insert("orion_pursuit_turn", row := t.model_dump(mode="python", exclude={"request"})), row)
        p = await self.desk._set(conn, p, due_seen_at=now)
        return await self._claim(conn, p, t, now)

    async def _is_due(self, conn: Any, p: OrionPursuitV1) -> bool:
        if p.next_kind == "now":
            return True
        if p.next_kind == "at":
            return p.wake_at is not None and p.wake_at <= self.desk.now()
        ref = p.wait_ref or ""
        if ref.startswith(WAIT_RECORD_PREFIX):
            return (await self.desk._look(conn, ref[len(WAIT_RECORD_PREFIX):]))[0] == "there"
        if ref == WAIT_JUNIPER_CHAT:
            said_in = await _rows(conn, WAITING_IN_SQL, p=p.pursuit_id)
            return bool(await _rows(conn, JUNIPER_WROTE_SQL, since=p.state_at, own_turn=said_in[0]["turn_id"] if said_in else None))
        if ref == WAIT_NEXT_TOUCH and p.want_id:
            return any(not self_made(t) for t in await _rows(conn, TOUCHES_SQL, w=p.want_id, since=p.state_at))
        return False

    async def _budget(self, conn: Any, p: OrionPursuitV1, now: datetime) -> tuple[Optional[str], int, int]:
        """(what holds it, turns begun in a row, turns begun or on their way today)."""
        [today] = await _rows(conn, DAY_SQL, day=day_start(now))
        [row] = await _rows(conn, ROW_SQL, p=p.pursuit_id, morning=last_morning(now), outside=list(OUTSIDE_WAITS))
        held = ROW_HELD if row["n"] >= TURNS_IN_A_ROW else DAY_HELD if today["n"] >= TURNS_A_DAY else None
        return held, row["n"], today["n"]

    async def _claim(self, conn: Any, p: OrionPursuitV1, t: OrionPursuitTurnV1, now: datetime) -> Optional[tuple[str, Any]]:
        held, _, _ = await self._budget(conn, p, now)
        if held:
            if held != t.held_by:
                await self._mark(conn, t, held_by=held)
                self._count("held")
            return None
        request = DurableRunRequestV1(
            run_id=t.run_id, workflow=PURSUIT_TURN_WORKFLOW, correlation_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"orion:{t.run_id}")), requested_at=now,
            brief=PursuitTurnBriefV1(pursuit=PURSUIT_TURN_WORKFLOW, pursuit_id=p.pursuit_id, claim_no=t.claim_no, retrieval_query=p.words),
            admission=ResourceRequirementV1(resource="llm.route.agent", preferred_lane="agent", priority="background",
                                            deadline_at=now + RUN_DEADLINE)).model_dump(mode="json")
        await self._mark(conn, t, claimed_at=now, request=json.dumps(request), held_by=None)
        return "submit", request

    async def _settle(self, conn: Any, p: OrionPursuitV1, t: OrionPursuitTurnV1) -> Optional[tuple[str, Any]]:
        now = self.desk.now()
        run = (await _rows(conn, RUN_SQL, r=t.run_id) or [None])[0] if t.claimed_at else None
        over = run["terminal"] if run else None
        cancel = ("cancel", t.run_id) if run and not over else None
        if not t.turn_ids:
            wanted = p.state == "waiting" and p.state_at == t.choice_at
            if not wanted:
                await self._end(conn, t, "not_needed", f"the pursuit is {p.state.replace('_', ' ')} now")
                return cancel
            # Counted from the claim: while Orion's own limits hold it, the house has refused it nothing.
            if t.claimed_at is not None and now - t.claimed_at >= STARVED_AFTER:
                await self._starve(conn, p, t, now)
                return cancel
            if over:
                why = f"the turn could not start: its run ended as {over}"
                await self._end(conn, t, "could_not_start", why)
                await self._pause(conn, p, t, why, now)
                return None
            if not self.on():
                await self._end(conn, t, "switched_off", "turns do not start by themselves now")
                await self.desk._set(conn, p, due_seen_at=None)
                return cancel
            if t.claimed_at is None:
                return None if p.active_turn_id is not None else await self._claim(conn, p, t, now)
            return ("submit", t.request) if run is None else None
        mine = p.turn_no == t.turn_no and p.active_turn_id in (None, *t.turn_ids)
        if not over:
            # Stopped, or another turn picked it up between two attempts. A turn that chose an ending itself is only finishing its reply.
            if p.state == "stopped":
                return cancel
            # A try that has ended needs no cancel: its run is finishing, and if it tries again ``begin`` refuses it.
            tries = await _rows(conn, TRIES_SQL, p=p.pursuit_id, turns=t.turn_ids)
            return None if mine or t.turn_ids[-1] in {r["turn_id"] for r in tries} else cancel
        if mine and p.active_turn_id is not None:
            if run["updated_at"] is not None and now - run["updated_at"] < END_GRACE:
                return None
            await self.desk._turn_ended(conn, PursuitTurnEndV1(turn_id=p.active_turn_id, note="nobody reported how this turn ended"))
            p, now = await self.desk._get(conn, p.pursuit_id), self.desk.now()     # the pause comes after that end
        await self._end(conn, t, "ran", f"its run ended as {over}")
        if mine and p.state == "open":
            await self._pause(conn, p, t, "the turn ended with no choice of what is next" if over == "completed"
                              else f"the turn did not finish, and stored no choice: its run ended as {over}", now)
        return None

    async def _starve(self, conn: Any, p: OrionPursuitV1, t: OrionPursuitTurnV1, now: datetime) -> None:
        held = "its run was never accepted"
        if await _rows(conn, RUN_SQL, r=t.run_id):
            last = await _rows(conn, HELD_AT_SQL, r=t.run_id)
            held = f"the body economy: {last[0]['reason'] or 'no reason given'}" if last and last[0]["event"] == "run.economy_held" else "no free seat in the GPU pool"
        await self._end(conn, t, "starved", held)
        p = await self._rest(conn, p, "starved", now)
        await self.desk._moment(conn, p, "starved", "code", [], because=None, run_id=t.run_id, self_started=True, held_by=held,
                                held_sec=(now - t.due_at).total_seconds(), ran=False, at=now)
        self._count("starved")

    async def _pause(self, conn: Any, p: OrionPursuitV1, t: OrionPursuitTurnV1, why: str, now: datetime) -> None:
        p = await self._rest(conn, p, "paused", now)
        await self.desk._moment(conn, p, "paused", "code", [], because=why, turn_id=t.turn_ids[-1] if t.turn_ids else None, run_id=t.run_id,
                                self_started=True, at=now)

    async def _rest(self, conn: Any, p: OrionPursuitV1, state: str, now: datetime) -> OrionPursuitV1:
        return await self.desk._set(conn, p, state=state, state_at=now, next_kind=None, next_because=None, wake_at=None, wait_ref=None, due_seen_at=None)

    async def _end(self, conn: Any, t: OrionPursuitTurnV1, how: str, note: Optional[str]) -> None:
        await self._mark(conn, t, ended_at=self.desk.now(), ended_as=how, end_note=note)

    async def _mark(self, conn: Any, t: OrionPursuitTurnV1, **new: Any) -> None:
        # The names are this module's own keywords, never input.
        await conn.execute(f"UPDATE orion_pursuit_turn SET {', '.join(f'{k} = %({k})s' for k in new)} WHERE run_id = %(_id)s", {**new, "_id": t.run_id})

    # --- the turn itself ---------------------------------------------------------------------------------------------

    async def begin(self, run_id: str, turn_id: str) -> Begun:
        async with self.desk.pool.connection() as conn, conn.transaction():
            await conn.execute(LOCK_SQL)
            return await self._begin(conn, run_id, turn_id)

    async def _begin(self, conn: Any, run_id: str, turn_id: str) -> Begun:
        rows = await _rows(conn, "SELECT * FROM orion_pursuit_turn WHERE run_id = %(r)s", r=run_id)
        if not rows:
            return Begun("refused", "no pursuit claimed this run")
        t = OrionPursuitTurnV1.model_validate(rows[0])
        p, now, again = await self.desk._get(conn, t.pursuit_id), self.desk.now(), bool(t.turn_ids)
        if t.ended_at is not None:
            return Begun("refused", f"this turn is over: {t.ended_as}", p.pursuit_id)
        if not again:
            if not self.on():
                return Begun("refused", "turns do not start by themselves now", p.pursuit_id)
            if p.state != "waiting" or p.state_at != t.choice_at:
                return Begun("refused", "the choice it was for has changed", p.pursuit_id)
            if p.active_turn_id is not None:        # it only says that a rule was broken. The choice stands and is claimed again after that turn
                await self._end(conn, t, "not_needed", "another turn was writing on the trail. The choice stands, and comes due again after it")
                return Begun("refused", "another turn is writing on the trail", p.pursuit_id)
        else:
            said = await _rows(conn, LAST_CHOICE_SQL, p=p.pursuit_id)
            if p.state != "open" and p.state != "stopped" and p.turn_no == t.turn_no and said and said[0]["turn_id"] in t.turn_ids:
                return Begun("done", "an earlier try at this turn stored a choice", p.pursuit_id)
            if p.state != "open" or p.turn_no != t.turn_no or p.active_turn_id not in (None, *t.turn_ids):
                return Begun("refused", "the pursuit was stopped, or another turn took it up", p.pursuit_id)
            if p.active_turn_id is not None:
                await self.desk._turn_ended(conn, PursuitTurnEndV1(turn_id=p.active_turn_id, note="it was cut off, and the turn was tried again"))
                p = await self.desk._get(conn, p.pursuit_id)
        # This try is given what the ones before it had got to, also when they left no word on the trail.
        tries = {r["turn_id"]: r for r in await _rows(conn, TRIES_SQL, p=p.pursuit_id, turns=t.turn_ids)}
        took_in = any((r := tries.get(x)) is None or (r["ran"] is not False and (r["outside_sources"] is None or r["outside_sources"])) for x in t.turn_ids)
        _, in_row, today = await self._budget(conn, p, now)
        # Until it begins, this turn is in the day's count and not in the row's. A second try is in both already.
        in_row += 0 if again else 1
        p = await self.desk._set(conn, p, state="open", state_at=now, turn_no=p.turn_no + 1, active_turn_id=turn_id, active_since=now, next_kind=None,
                                 next_because=None, wake_at=None, wait_ref=None, due_seen_at=None, turns_in_row=in_row)
        await self._mark(conn, t, began_at=t.began_at or now, turn_no=p.turn_no, turn_ids=[*t.turn_ids, turn_id])
        trail = await self.desk._trail(conn, p, turn_id, took_in=took_in)       # keeps the read, so the outside mark travels to this turn
        await self.desk._moment(conn, p, "picked_up", "code", [], because=None, turn_id=turn_id, run_id=run_id, self_started=True, at=now)
        self._count("began_again" if again else "began")
        marked = took_in or bool(trail.marked_turns)
        return Begun("go", pursuit_id=p.pursuit_id, marked=marked, text=turn_prompt(
            p, t, trail.text, marked=marked, in_row=in_row, in_row_max=TURNS_IN_A_ROW, today=today, today_max=TURNS_A_DAY, again=again))

    # --- upkeep ------------------------------------------------------------------------------------------------------

    def stopped(self, pursuit_id: str) -> None:
        """A stop was stored: end its turn now, not on the next pass."""
        async def go() -> None:
            try:
                await self.one(pursuit_id)
            except Exception as exc:  # noqa: BLE001 -- the loop does it again within TICK_SEC
                logger.warning("pursuit_stop_not_sent_yet pursuit=%s err=%s", pursuit_id, type(exc).__name__)
        task = asyncio.get_running_loop().create_task(go())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await asyncio.wait_for(self.tick(), PASS_TIMEOUT_SEC)
            except Exception as exc:  # noqa: BLE001 -- the next pass tries again; /health says what is wrong
                if self.last_error != type(exc).__name__:
                    logger.warning("pursuit_turns_failed err=%s", type(exc).__name__)
                self.last_error = type(exc).__name__
            try:
                await asyncio.wait_for(stop.wait(), TICK_SEC)
            except asyncio.TimeoutError:
                pass

    def health(self) -> dict[str, Any]:
        return {"on": self.on(), "stalled": self.stalled(), "counts": dict(self.counts), "last_error": self.last_error,
                "last_pass_at": self.last_pass_at.isoformat() if self.last_pass_at else None}

    def _count(self, key: str) -> None:
        self.counts[key] = self.counts.get(key, 0) + 1


class PursuitTurnRunner:
    """``RunTurn`` for pursuit.turn. ``turns`` is None until the service has started: the attempt fails, and is tried again."""

    def __init__(self, turns: Callable[[], Optional[PursuitTurns]], run_turn: Callable[[CuriosityTurnRequestV1], Awaitable[CuriosityTurnResultV1]],
                 now: PursuitNow) -> None:
        self.turns, self.run_turn, self.now = turns, run_turn, now

    async def __call__(self, request: CuriosityTurnRequestV1) -> CuriosityTurnResultV1:
        if (turns := self.turns()) is None:
            raise RuntimeError("pursuits are not running yet")
        begun = await turns.begin(request.run_id, request.correlation_id)
        if begun.status == "refused":
            raise HarnessTurnRefused(f"pursuit_turn_not_wanted: {begun.why}")
        if begun.status == "done":
            return CuriosityTurnResultV1(run_id=request.run_id, correlation_id=request.correlation_id, ok=True,
                                         text=f"(Written by code: {begun.why}, so it was not run again.)")
        tag = PURSUIT_TURN_MARKED_TAG if begun.marked else PURSUIT_TURN_TAG
        now = await self.now.read(request.run_id)
        text = "\n\n".join(part for part in (begun.text, render(now)) if part)
        result = await self.run_turn(request.model_copy(update={"prompt": fill(request.prompt, text), "source_tag": f"{tag}:{begun.pursuit_id}"}))
        if now is not None and result.ok and result.text:
            await self.now.close(request.run_id, now, result.text)
        if not result.ok and result.error in TURN_NOT_RUN_ERRORS:
            await turns.desk.turn_ended(PursuitTurnEndV1(turn_id=request.correlation_id, ran=False, note="the turn never reached Hub"))
        return result


__all__ = ["Begun", "PursuitTurnRunner", "PursuitTurns", "TURNS_A_DAY", "TURNS_IN_A_ROW", "day_start", "last_morning"]

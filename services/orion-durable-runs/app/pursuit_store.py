"""Orion's pursuits: the writer of the four orion_pursuit tables (design docs/superpowers/specs/2026-12-25-orion-pursuit-design.md).
The next turn of one is app/pursuit_turns.py, which writes through this class and under the same lock.

* ``act``: a choice (open, pick up, next, stop), sent by the cortex verb skills.pursuit.v1. Stored with its moment in one transaction, and
  only then filed as an act. A refusal stores nothing and says why.
* ``step``: one step of the trail. A record, not an act.
* ``turn_ended``: what Hub saw when a turn ended. A pursuit its turn left with no choice is paused here. That is never read as "go on".
* ``sweep``: ends the turns whose end nobody reported, and files again the acts the ledger never got.

Each turn number of a pursuit belongs to one turn, so the end of that turn says whether its words followed outside content. A turn that lets a
resting pursuit go, or says it broke their rule, without picking it up gets a number of its own for that.

Every write takes one advisory lock, so the count of open pursuits and the state a choice was made in cannot change under it. Writes are rare
(a few a turn), so they wait for each other.

Logs and /health carry ids, counts and error types only: a pursuit's words can name people.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional, Sequence

from psycopg import DataError
from psycopg import Error as PgError
from psycopg import sql as pgsql

from orion.experience_graph.refs import kind_spec, parse_ref
from orion.grammar.publish import GRAMMAR_EVENT_CHANNEL
from orion.pursuit.acts import act_events, act_id_for, files_an_act
from orion.pursuit.promises import PROMISE_KIND, TurnPromises, act_ids, ended_turns, firm, parse_step_ref, turn_promises
from orion.pursuit.trail import marked_turns, open_question, second_hand_turns, trail_text
from orion.pursuit.want_answer import answer_words
from orion.schemas.intention import INTENTION_CARRY_WORKFLOW
from orion.schemas.orion_pursuit import (
    ENDED_STATES, LIVE_STATES, MAX_OPEN, RESTING_STATES, WAIT_RECORD_PREFIX, OrionPursuitMomentV1, OrionPursuitStepV1, OrionPursuitV1,
    PursuitActRequestV1, PursuitAnswerV1, PursuitLeftRefV1, PursuitListV1, PursuitOwedPromiseV1, PursuitPromisesV1, PursuitStepRequestV1,
    PursuitTrailV1, PursuitTurnEndV1,
    names_a_person, new_pursuit_id,
)
from orion.schemas.orion_want import WAIT_NEXT_TOUCH
from orion.schemas.said import speaker_is_juniper_sql
from orion.schemas.understanding import UNDERSTANDING_RUN_PREFIX
from orion.wants.story import answered_since, held_wants

logger = logging.getLogger("orion-durable-runs.pursuit")

GRAMMAR_EVENT_KIND = "grammar.event.v1"
SWEEP_SEC = 60.0
# A turn that has held a pursuit this long with no step and no end is gone: the longest turn is an hour (ConsultOrionTurnBriefV1.timeout_sec).
STALE_TURN = timedelta(hours=3)
ACT_REPAIR_AFTER, ACT_REPAIR_UNTIL = timedelta(minutes=3), timedelta(days=2)
# Things only Orion's sandbox can show. dig looks there and says which it saw; this service cannot.
SANDBOX_KINDS = frozenset({"file", "commit", "page"})
CHAT_KINDS = ("chat", "chat_turn", "turn")
# Records of Orion's own mind that are no node of the experience graph: kind -> (table, its id). A pursuit can be about one.
OWN_RECORDS = {"step": ("orion_pursuit_step", "step_id"), "pursuit": ("orion_pursuit", "pursuit_id"),
               "understanding_claim": ("understanding_claim", "claim_id"), "mind_expectation": ("mind_expectation", "expectation_id")}

# The word of the caller is not enough: a picture run is a run of this service, and its own row says that it is going on now.
# What picture runs are opening at this moment: run id -> (what it is about, its words). Only the step answer_back fills it, from what the run was
# asked and answered (app/mind_answers.py), in this same process. So nobody outside can open one in a run's name, about a thing it was never shown.
PICTURE_ASKS: dict[str, set[tuple[Optional[str], str]]] = {}
PICTURE_RUN_SQL = "SELECT 1 AS y FROM durable_admission_runs WHERE run_id = %(r)s AND terminal IS NULL"

LOCK_SQL = "SELECT pg_advisory_xact_lock(hashtext('orion_pursuit'))"
WANT_EVENTS_SQL = "SELECT * FROM orion_want_event WHERE want_id = %(want_id)s"
# A take-on's turn runs under the id of its attempt, which only its run.started event names. The request's own correlation_id is another id.
TAKE_ON_SQL = """
SELECT DISTINCT r.request->'brief'->>'prime_act_id' AS act_id FROM durable_admission_runs r JOIN durable_resource_events e USING (run_id)
WHERE r.terminal IS NULL AND r.request->>'workflow' = %(workflow)s AND e.event = 'run.started'
  AND e.payload->'detail'->>'step_correlation_id' = %(turn)s LIMIT 2
"""
# A chat row is stored when its turn ends, minutes after she wrote. So the message Orion was answering when they asked has a created_at later than
# the question. When she sent it: the claim of the message (durable chat), or the turn's first cockpit stage. The asking turn never counts.
SENT_AT = """least(c.created_at, (SELECT p.claimed_at AT TIME ZONE 'UTC' FROM chat_turn_path p WHERE p.chat_correlation_id = c.correlation_id),
            (SELECT min(s.created_at) FROM cockpit_turn_sighting s WHERE s.correlation_id IN (c.correlation_id, c.reply_turn_id)))"""
JUNIPER_SAID_SQL = f"""
SELECT 1 AS y FROM chat_history_log c
WHERE (c.correlation_id = ANY(%(ids)s::text[]) OR c.id = ANY(%(ids)s::text[]) OR c.reply_turn_id = ANY(%(ids)s::text[]))
  AND c.source = 'hub_orion' AND btrim(coalesce(c.prompt, '')) <> '' AND {speaker_is_juniper_sql("c")}
  AND c.id IS DISTINCT FROM %(asked_in)s AND c.correlation_id IS DISTINCT FROM %(asked_in)s AND c.reply_turn_id IS DISTINCT FROM %(asked_in)s
  AND {SENT_AT}
      > (%(since)s::timestamptz AT TIME ZONE 'UTC') LIMIT 1
"""
# What Orion promised in a turn, as the turn's own record has it. Index: the primary key.
PROMISES_SQL = """
SELECT correlation_id AS turn_id, run_artifact->'reflection'->'promises_made' AS made FROM harness_turn_trace WHERE correlation_id = ANY(%(turns)s::text[])
"""
PROMISE_ACTS_SQL = "SELECT act_id, outcome_value, closed_at FROM grammar_acts WHERE act_id = ANY(%(ids)s::text[])"
MOMENT_COLS_BASE = ("moment_id, pursuit_id, turn_no, verdict, said_by, because, turn_id, run_id, self_started, "
                    "next_kind, wake_at, wait_ref, held_by, held_sec, ran, outside_sources, left_refs, act_id, at")
MOMENT_COLS = ("moment_id, pursuit_id, turn_no, verdict, said_by, because, turn_id, run_id, self_started, "
               "next_kind, wake_at, wait_ref, held_by, held_sec, ran, outside_sources, second_hand, left_refs, act_id, at")
MOMENT_COLS_BASE_M = ", ".join(f"m.{c.strip()}" for c in MOMENT_COLS_BASE.split(","))
MOMENT_COLS_M = ", ".join(f"m.{c.strip()}" for c in MOMENT_COLS.split(","))
STEP_COLS_BASE = ("step_id, pursuit_id, turn_no, turn_id, kind, words, because, expected, result, refs, "
                  "act_id, closes_step_id, closed_as, at")
STEP_COLS = ("step_id, pursuit_id, turn_no, turn_id, kind, words, because, expected, result, way_ref, outcome, refs, "
             "act_id, closes_step_id, closed_as, at")
STEP_WAYS_COLS_SQL = """
SELECT count(*) AS n FROM information_schema.columns
WHERE table_schema = current_schema() AND table_name = 'orion_pursuit_step' AND column_name IN ('way_ref', 'outcome')
"""
MISSING_ACTS_SQL_BASE = f"""
SELECT {MOMENT_COLS_BASE_M}, p.want_id AS p_want_id, p.parent_act_id AS p_parent_act_id FROM orion_pursuit_moment m JOIN orion_pursuit p USING (pursuit_id)
WHERE m.act_id IS NOT NULL AND m.at < %(before)s AND m.at > %(after)s
  AND NOT EXISTS (SELECT 1 FROM grammar_acts a WHERE a.act_id = m.act_id AND a.closed_at IS NOT NULL) ORDER BY m.at LIMIT 20
"""
MISSING_ACTS_SQL = f"""
SELECT {MOMENT_COLS_M}, p.want_id AS p_want_id, p.parent_act_id AS p_parent_act_id FROM orion_pursuit_moment m JOIN orion_pursuit p USING (pursuit_id)
WHERE m.act_id IS NOT NULL AND m.at < %(before)s AND m.at > %(after)s
  AND NOT EXISTS (SELECT 1 FROM grammar_acts a WHERE a.act_id = m.act_id AND a.closed_at IS NOT NULL) ORDER BY m.at LIMIT 20
"""
TRAIL_READ_SQL_BASE = """
INSERT INTO orion_pursuit_trail_read (turn_id, pursuit_id, marked, at) VALUES (%s, %s, %s, %s)
ON CONFLICT (turn_id, pursuit_id) DO UPDATE SET marked = orion_pursuit_trail_read.marked OR EXCLUDED.marked
"""
TRAIL_READ_SQL = """
INSERT INTO orion_pursuit_trail_read (turn_id, pursuit_id, marked, second_hand, at) VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (turn_id, pursuit_id) DO UPDATE SET
    marked = orion_pursuit_trail_read.marked OR EXCLUDED.marked,
    second_hand = orion_pursuit_trail_read.second_hand OR EXCLUDED.second_hand
"""
SECOND_HAND_COLS_SQL = """
SELECT count(*) AS n FROM information_schema.columns
WHERE table_schema = current_schema() AND table_name IN ('orion_pursuit_moment', 'orion_pursuit_trail_read') AND column_name = 'second_hand'
"""
STALE_SQL = """
SELECT p.active_turn_id FROM orion_pursuit p WHERE p.active_turn_id IS NOT NULL AND p.active_since < %(before)s
  AND NOT EXISTS (SELECT 1 FROM orion_pursuit_step s WHERE s.pursuit_id = p.pursuit_id AND s.turn_id = p.active_turn_id AND s.at >= %(before)s)
"""

Publish = Callable[[str, str, Any, Any], Awaitable[bool]]


class Refused(Exception):
    """Understood, and not done. The words reach Orion."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _insert(table: str, row: dict[str, Any]) -> pgsql.Composed:
    return pgsql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
        pgsql.Identifier(table), pgsql.SQL(", ").join(map(pgsql.Identifier, row)), pgsql.SQL(", ").join(map(pgsql.Placeholder, row)))


def _params(row: dict[str, Any]) -> dict[str, Any]:
    return {k: json.dumps(v) if k == "left_refs" else v for k, v in row.items()}


async def _rows(conn: Any, sql: Any, **params: Any) -> list[dict[str, Any]]:
    return [dict(r) for r in await (await conn.execute(sql, params)).fetchall()]


async def keep_marked_shown(pool: Any, turn_id: str, pursuit_ids: Sequence[str]) -> None:
    """This turn's prompt held marked words of these pursuits, so the outside mark travels to what it opens or writes."""
    async with pool.connection() as conn:
        for pursuit_id in pursuit_ids:
            await conn.execute(TRAIL_READ_SQL_BASE, (turn_id, pursuit_id, True, datetime.now(timezone.utc)))


class Pursuits:
    def __init__(self, pool: Any, publish: Optional[Publish], *, turns_start: Callable[[], bool] = lambda: False,
                 now: Callable[[], datetime] = _utc_now) -> None:
        self.pool, self.publish, self.turns_start, self.now = pool, publish, turns_start, now
        self.counts: dict[str, int] = {}
        self.on_stopped: Callable[[str], None] = lambda pursuit_id: None     # app/pursuit_turns.py ends the turn that is running
        self.last_error: Optional[str] = None
        self.last_sweep_at: Optional[datetime] = None
        self._has_second_hand: bool = False
        self._has_step_ways: bool = False

    async def _supports_second_hand(self, conn: Any) -> bool:
        """True once manual_migration_orion_pursuit_second_hand_v1 has added both columns (cached once True)."""
        if self._has_second_hand:
            return True
        rows = await _rows(conn, SECOND_HAND_COLS_SQL)
        if rows and int(rows[0].get("n") or 0) >= 2:
            self._has_second_hand = True
        return self._has_second_hand

    async def _supports_step_ways(self, conn: Any) -> bool:
        """True once manual_migration_orion_pursuit_step_ways_v1 has added way_ref and outcome (cached once True)."""
        if self._has_step_ways:
            return True
        rows = await _rows(conn, STEP_WAYS_COLS_SQL)
        if rows and int(rows[0].get("n") or 0) >= 2:
            self._has_step_ways = True
        return self._has_step_ways

    # --- choices -----------------------------------------------------------------------------------------------------

    async def act(self, req: PursuitActRequestV1) -> PursuitAnswerV1:
        do = {"open": self._open, "next": self._next, "pick_up": self._pick_up, "stop": self._stop}[req.op]
        filed: list[tuple[OrionPursuitMomentV1, OrionPursuitV1]] = []
        try:
            async with self.pool.connection() as conn, conn.transaction():
                await conn.execute(LOCK_SQL)
                answer = await do(conn, req, filed)
        except Refused as exc:
            answer = PursuitAnswerV1(status="refused", reason=str(exc), pursuit_id=req.pursuit_id, summary=f"Refused: {exc}")
        self._count(f"{req.op}:{answer.status}")
        logger.info("pursuit_act op=%s status=%s pursuit=%s turn=%s", req.op, answer.status, answer.pursuit_id, req.turn_id)
        for moment, pursuit in filed:       # after the commit: an act never says "stored" of something that was rolled back
            await self._file(moment, pursuit.want_id, pursuit.parent_act_id)
        if req.op == "stop" and answer.status == "stored":
            self.on_stopped(str(req.pursuit_id))
        return answer

    async def _open(self, conn: Any, req: PursuitActRequestV1, filed: list) -> PursuitAnswerV1:
        now, turn = self.now(), str(req.turn_id)
        same = await _rows(conn, "SELECT * FROM orion_pursuit WHERE opened_turn_id = %(t)s AND words = %(w)s", t=turn, w=req.words)
        if same:
            p = OrionPursuitV1.model_validate(same[0])
            return self._stored(p, f"This turn already opened it: {p.pursuit_id}.", act_id=p.opening_act_id)
        if turn.startswith(UNDERSTANDING_RUN_PREFIX) and not await self._rows_or_none(conn, PICTURE_RUN_SQL, r=turn):
            raise Refused(f"no picture run {turn} is going on")
        if turn.startswith(UNDERSTANDING_RUN_PREFIX) and (req.about_ref, req.words) not in PICTURE_ASKS.get(turn, ()):
            raise Refused(f"the picture run {turn} did not ask for this")
        await self._refuse_from_a_marked_trail(conn, turn)
        await self._refuse_when_full(conn)
        if req.about_ref:
            status, why = await self._look(conn, req.about_ref)
            if status == "gone":
                raise Refused(f"what it is about is not on record: {why}")
        if req.want_id:
            await self._held_want(conn, req.want_id)
            if await _rows(conn, "SELECT 1 AS y FROM orion_pursuit WHERE want_id = %(w)s AND state = ANY(%(live)s)", w=req.want_id, live=list(LIVE_STATES)):
                raise Refused(f"{req.want_id} already has an open pursuit")
        took_on = await self._rows_or_none(conn, TAKE_ON_SQL, workflow=INTENTION_CARRY_WORKFLOW, turn=turn)
        pid, mid = new_pursuit_id(), self._moment_id()
        p = OrionPursuitV1(
            pursuit_id=pid, words=req.words, about=req.about, about_ref=req.about_ref, why=req.because, opened_turn_id=turn, want_id=req.want_id,
            parent_act_id=took_on[0]["act_id"] if took_on and len(took_on) == 1 else None, opening_act_id=act_id_for(mid), state="open", turn_no=1,
            turns_in_row=0, active_turn_id=turn, active_since=now, opened_at=now, state_at=now)
        await conn.execute(_insert("orion_pursuit", row := p.model_dump(mode="python")), _params(row))
        await self._moment(conn, p, "opened", "orion", filed, moment_id=mid, because=req.because, turn_id=turn, at=now)
        return self._stored(p, f"Opened {pid}. Before this turn ends, say what is next: dig pursue next. With no choice it is paused.", moment_id=mid)

    async def _pick_up(self, conn: Any, req: PursuitActRequestV1, filed: list) -> PursuitAnswerV1:
        now, turn, p = self.now(), str(req.turn_id), await self._get(conn, str(req.pursuit_id))
        self._refuse_ended(p)
        if p.active_turn_id == turn and p.state in LIVE_STATES:
            return self._stored(p, "This turn already holds it.", trail=(await self._trail(conn, p, turn)).text)
        if p.active_turn_id not in (None, turn):
            raise Refused(f"another turn is working on it since {p.active_since:%Y-%m-%d %H:%M} UTC")
        if p.state in RESTING_STATES:
            await self._refuse_when_full(conn)
        had = p.next_kind if p.state == "waiting" else None
        p = await self._set(conn, p, state="open", state_at=now, **self._own_number(p, turn, now), next_kind=None, next_because=None,
                            wake_at=None, wait_ref=None, due_seen_at=None)
        # Read before the moment is written, so the trail shows the last reason and not this one.
        trail = await self._trail(conn, p, turn)
        m = await self._moment(conn, p, "picked_up", "orion", filed, because=req.because, turn_id=turn, at=now)
        lost = " What you had chosen before is cleared by this." if had else ""
        return self._stored(p, f"You hold {p.pursuit_id} in this turn.{lost} Before it ends, say what is next. With no choice it is paused.",
                            moment_id=m.moment_id, trail=trail.text)

    async def _next(self, conn: Any, req: PursuitActRequestV1, filed: list) -> PursuitAnswerV1:
        now, turn = self.now(), str(req.turn_id)
        p = await self._get(conn, req.pursuit_id) if req.pursuit_id else await self._held_by(conn, turn)
        ending = {"finish": "finished", "let_go": "let_go"}.get(str(req.next))
        verdict = ending or "waiting"
        cols = MOMENT_COLS if await self._supports_second_hand(conn) else MOMENT_COLS_BASE
        again = await _rows(conn, f"SELECT {cols} FROM orion_pursuit_moment WHERE pursuit_id = %(p)s AND turn_id = %(t)s ORDER BY at DESC, moment_id DESC LIMIT 1",
                            p=p.pursuit_id, t=turn)
        if again and (m := OrionPursuitMomentV1.model_validate(again[0])).verdict == verdict and m.because == req.because and (
                ending or (m.next_kind, None if req.next == "now" else m.wake_at, m.wait_ref) == (req.next, req.at, req.wait_ref)):
            return self._stored(p, "That choice is already stored." + (await self._ask_about_the_want(conn, p) if ending else ""), moment_id=m.moment_id)
        self._refuse_ended(p)
        if p.active_turn_id is not None and p.active_turn_id != turn:
            raise Refused("another turn is working on it now")
        if req.next != "let_go" and not (p.active_turn_id == turn and p.state in LIVE_STATES):
            raise Refused(f"this turn does not hold it. Pick it up first: dig pursue pick-up {p.pursuit_id}")
        if ending:
            left = await self._left(conn, p, req.left_refs, req.seen_in_sandbox)
            p = await self._set(conn, p, **self._own_number(p, turn, now), state=ending, state_at=now, ended_at=now, next_kind=None, next_because=None, wake_at=None, wait_ref=None,
                                due_seen_at=None, left_refs=[x.model_dump() for x in left])
            m = await self._moment(conn, p, ending, "orion", filed, because=req.because, turn_id=turn, at=now, left_refs=left)
            said = "Finished." if ending == "finished" else "Let go."
            return self._stored(p, said + ("" if left else " Nothing on record was named as left behind, so it is shown as told only.")
                                + await self._ask_about_the_want(conn, p), moment_id=m.moment_id)
        if req.at is not None and req.at <= now:
            raise Refused(f"that time has passed (it is {now:%Y-%m-%d %H:%M} UTC)")
        if req.wait_ref == WAIT_NEXT_TOUCH:
            if not p.want_id:
                raise Refused("next_touch needs a want: this pursuit serves none")
            await self._held_want(conn, p.want_id)
        elif req.wait_ref and req.wait_ref.startswith(WAIT_RECORD_PREFIX):
            await self._can_see(conn, req.wait_ref[len(WAIT_RECORD_PREFIX):])
        p = await self._set(conn, p, state="waiting", state_at=now, next_kind=req.next, next_because=req.because, wake_at=now if req.next == "now" else req.at,
                            wait_ref=req.wait_ref, due_seen_at=None)
        m = await self._moment(conn, p, "waiting", "orion", filed, because=req.because, turn_id=turn, at=now, next_kind=req.next, wake_at=p.wake_at,
                               wait_ref=req.wait_ref)
        later = "" if self.turns_start() else (" It is stored, but turns do not start by themselves now: that is switched off, or its loop has stopped. "
                                               "Until it runs, a later turn can pick this up.")
        return self._stored(p, f"Stored: {req.next}.{later}", moment_id=m.moment_id)

    async def _want_answered(self, conn: Any, p: OrionPursuitV1) -> Optional[bool]:
        """Whether Orion answered the pursuit's want since it opened. None: that could not be read."""
        events = await self._rows_or_none(conn, WANT_EVENTS_SQL, want_id=p.want_id)
        return None if events is None else answered_since(events, p.opened_at)

    async def _ask_about_the_want(self, conn: Any, p: OrionPursuitV1) -> str:
        """Added to the reply when a pursuit with a want ends and the want has no answer. The ending is stored either way."""
        answered = await self._want_answered(conn, p) if p.want_id else True
        if answered:
            return ""
        lead = (f" Your want {p.want_id} has no answer since this pursuit opened." if answered is False
                else f" Whether your want {p.want_id} has an answer since this pursuit opened could not be read just now.")
        return f"{lead} {answer_words(str(p.want_id))}"

    async def _stop(self, conn: Any, req: PursuitActRequestV1, filed: list) -> PursuitAnswerV1:
        now, p = self.now(), await self._get(conn, str(req.pursuit_id))
        if p.state == "stopped" and p.stopped_by == req.stopped_by:
            return self._stored(p, "It is already stopped.")
        self._refuse_ended(p)
        # active_turn_id stays: the turn that is running still has an end to be written.
        p = await self._set(conn, p, state="stopped", state_at=now, ended_at=now, stopped_by=req.stopped_by, stopped_why=req.because, next_kind=None,
                            next_because=None, wake_at=None, wait_ref=None, due_seen_at=None)
        m = await self._moment(conn, p, "stopped", str(req.stopped_by), filed, because=req.because, turn_id=req.turn_id, at=now)
        return self._stored(p, f"Stopped {p.pursuit_id}. What is on the trail stays.", moment_id=m.moment_id, act_id=m.act_id)

    # --- the trail ---------------------------------------------------------------------------------------------------

    async def step(self, req: PursuitStepRequestV1) -> PursuitAnswerV1:
        try:
            async with self.pool.connection() as conn, conn.transaction():
                await conn.execute(LOCK_SQL)
                answer = await self._step(conn, req)
        except Refused as exc:
            answer = PursuitAnswerV1(status="refused", reason=str(exc), pursuit_id=req.pursuit_id, summary=f"Refused: {exc}")
        self._count(f"step:{answer.status}")
        return answer

    async def _step(self, conn: Any, req: PursuitStepRequestV1) -> PursuitAnswerV1:
        now, turn = self.now(), req.turn_id
        p = await self._get(conn, req.pursuit_id) if req.pursuit_id else await self._held_by(conn, turn)
        if req.kind != "broke_my_rule":     # that word can be said at any time, also after the end
            self._refuse_ended(p)
            if p.active_turn_id != turn or p.state not in LIVE_STATES:
                raise Refused(f"this turn does not hold it. Pick it up first: dig pursue pick-up {p.pursuit_id}")
        elif p.active_turn_id not in (None, turn):
            raise Refused("another turn is working on it now. Say it when that turn has ended")
        steps = await self._steps(conn, p.pursuit_id)
        for s in steps:
            if (s.turn_no, s.kind, s.words, s.because, s.expected, s.result, s.refs, s.act_id, s.closes_step_id) == (
                    p.turn_no, req.kind, req.words, req.because, req.expected, req.result, req.refs, req.act_id, req.closes_step_id):
                return self._stored(p, "That step is already on the trail.", step_id=s.step_id, way_ref=s.way_ref)
        if req.kind == "ask" and (asked := open_question(steps)):
            raise Refused(f"your question {asked.step_id} to Juniper is not answered yet. A silence is not followed up")
        await self._check_close(conn, req, steps)
        for ref in [*req.refs, *([f"act:{req.act_id}"] if req.act_id else [])]:
            if ref.split(":", 1)[0] in CHAT_KINDS or ref.split(":", 1)[0] in SANDBOX_KINDS:
                continue
            status, why = await (self._look_promise(conn, ref) if ref.startswith(f"{PROMISE_KIND}:") else self._look(conn, ref, pursuit_id=p.pursuit_id))
            if status == "gone":
                raise Refused(f"not on record: {why}. A record can take a few seconds to land")
        has_step_ways = await self._supports_step_ways(conn)
        if not has_step_ways and (req.way_ref is not None or req.outcome is not None):
            raise Refused("orion_pursuit_step does not have way_ref/outcome yet. Nothing was stored")
        if req.kind == "broke_my_rule":
            p = await self._set(conn, p, **self._own_number(p, turn, now), broke_my_rule=True)
        s = OrionPursuitStepV1(step_id=f"pstep_{uuid.uuid4().hex[:12]}", pursuit_id=p.pursuit_id, turn_no=p.turn_no, at=now,
                               **req.model_dump(exclude={"pursuit_id"}))
        row = s.model_dump(mode="python")
        if not has_step_ways:
            row.pop("way_ref", None)
            row.pop("outcome", None)
        await conn.execute(_insert("orion_pursuit_step", row), row)
        return self._stored(p, f"On the trail: {s.kind} {s.step_id}.", step_id=s.step_id, way_ref=s.way_ref)

    async def _check_close(self, conn: Any, req: PursuitStepRequestV1, steps: Sequence[OrionPursuitStepV1]) -> None:
        if not req.closes_step_id:
            return
        target = next((s for s in steps if s.step_id == req.closes_step_id), None)
        if target is None:
            raise Refused(f"{req.closes_step_id} is not a step of this pursuit")
        if any(s.closes_step_id == target.step_id for s in steps):
            raise Refused(f"{target.step_id} is closed already")
        if target.kind == "next_step" and req.closed_as in ("done", "dropped"):
            return
        if target.kind != "ask" or req.closed_as != "answered":
            raise Refused("a next_step is closed as done or dropped, and an ask as answered. Nothing else is closed")
        # Only Juniper's own later message answers a question. Dropping it would let the same pursuit ask again into a silence.
        ids = [r.split(":", 1)[1] for r in req.refs if r.split(":", 1)[0] in CHAT_KINDS]
        said = await self._rows_or_none(conn, JUNIPER_SAID_SQL, ids=ids, since=target.at, asked_in=target.turn_id) if ids else []
        if said is None:
            raise Refused("her chat could not be read just now, so the answer could not be checked. Nothing was stored")
        if not said:
            raise Refused("name the chat turn she answered in: --ref chat:<turn id>. It has to be hers, and sent after the question. "
                          "Her message goes on record when its turn ends, so a turn after that one can close the question")

    async def trail(self, pursuit_id: str, turn_id: Optional[str] = None, *, whole: bool = False) -> Optional[PursuitTrailV1]:
        """One pursuit. With a turn's id the read is kept, so that the outside mark travels to that turn."""
        async with self.pool.connection() as conn, conn.transaction():
            try:
                p = await self._get(conn, pursuit_id)
            except Refused:
                return None
            return await self._trail(conn, p, turn_id, whole=whole)

    async def _trail(self, conn: Any, p: OrionPursuitV1, turn_id: Optional[str], *, whole: bool = False, took_in: bool = False) -> PursuitTrailV1:
        """``took_in``: this turn was given more than the trail, and that may hold outside content."""
        moments, steps = await self._moments(conn, p.pursuit_id), await self._steps(conn, p.pursuit_id)
        marked = marked_turns(p, moments, steps)
        sh_turns = second_hand_turns(p, moments, steps)
        left_now = []
        for x in p.left_refs:
            status, _ = ("could_not_check", None) if x.ref.split(":", 1)[0] in SANDBOX_KINDS else await self._look(conn, x.ref)
            left_now.append(PursuitLeftRefV1(ref=x.ref, status=status, checked_by="orion-durable-runs"))
        if turn_id:
            if await self._supports_second_hand(conn):
                await conn.execute(TRAIL_READ_SQL, (turn_id, p.pursuit_id, took_in or bool(marked), bool(sh_turns), self.now()))
            else:
                await conn.execute(TRAIL_READ_SQL_BASE, (turn_id, p.pursuit_id, took_in or bool(marked), self.now()))
        owed = await self._promises(conn, moments, steps)
        answered = await self._want_answered(conn, p) if p.want_id and p.state in ENDED_STATES else True
        text = trail_text(p, moments, steps, left_now=left_now, promises=owed, want_answered=answered, **({"limit": 10**9} if whole else {}))
        return PursuitTrailV1(pursuit=p, moments=moments, steps=steps, marked_turns=marked, second_hand_turns=sh_turns, left_now=left_now, text=text,
                              promises=PursuitPromisesV1(owed=[PursuitOwedPromiseV1(**asdict(x)) for x in owed.owed], unlisted=list(owed.unlisted), read=owed.read))

    async def _promises(self, conn: Any, moments: Sequence[OrionPursuitMomentV1], steps: Sequence[OrionPursuitStepV1]) -> TurnPromises:
        turns = ended_turns(moments)
        if not turns:
            return TurnPromises()
        rows = await self._rows_or_none(conn, PROMISES_SQL, turns=list(turns))
        made = {r["turn_id"]: r["made"] for r in rows or ()}
        ids = act_ids(made)
        acts = await self._rows_or_none(conn, PROMISE_ACTS_SQL, ids=ids) if ids else []
        if rows is None or acts is None:        # without the acts a kept promise would read as owed
            return TurnPromises(read=False)
        return turn_promises(turns, made, {a["act_id"]: a for a in acts}, steps)

    async def listing(self, ended: int = 20) -> PursuitListV1:
        async with self.pool.connection() as conn:
            rows = [OrionPursuitV1.model_validate(r) for r in await _rows(
                conn, "(SELECT * FROM orion_pursuit WHERE NOT state = ANY(%(e)s)) UNION ALL (SELECT * FROM orion_pursuit WHERE state = ANY(%(e)s)"
                      " ORDER BY ended_at DESC LIMIT %(n)s)", e=list(ENDED_STATES), n=ended)]
            clean = {r["pursuit_id"] for r in await _rows(
                conn, "SELECT pursuit_id FROM orion_pursuit_moment WHERE verdict = 'turn_ended' AND turn_no = 1 AND cardinality(outside_sources) = 0")}
        rows.sort(key=lambda p: p.state_at, reverse=True)
        return PursuitListV1(live=[p for p in rows if p.state in LIVE_STATES], resting=[p for p in rows if p.state in RESTING_STATES],
                             ended=[p for p in rows if p.state in ENDED_STATES], turns_start_by_themselves=self.turns_start(),
                             marked=[p.pursuit_id for p in rows if p.pursuit_id not in clean])

    # --- the end of a turn -------------------------------------------------------------------------------------------

    async def turn_ended(self, end: PursuitTurnEndV1) -> list[str]:
        """The ids of the pursuits this turn held. Said twice, the first one counts."""
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute(LOCK_SQL)
            return await self._turn_ended(conn, end)

    async def _turn_ended(self, conn: Any, end: PursuitTurnEndV1) -> list[str]:
        now = self.now()
        held = [OrionPursuitV1.model_validate(r) for r in await _rows(conn, "SELECT * FROM orion_pursuit WHERE active_turn_id = %(t)s", t=end.turn_id)]
        if not held:
            return []
        has_sh = await self._supports_second_hand(conn)
        if has_sh:
            shown = await _rows(conn, "SELECT pursuit_id, marked, second_hand FROM orion_pursuit_trail_read WHERE turn_id = %(t)s AND (marked OR second_hand) ORDER BY pursuit_id", t=end.turn_id)
        else:
            shown = await _rows(conn, "SELECT pursuit_id, marked, false AS second_hand FROM orion_pursuit_trail_read WHERE turn_id = %(t)s AND marked ORDER BY pursuit_id", t=end.turn_id)
        sources = None if end.outside_sources is None else sorted({*end.outside_sources, *(f"trail:{r['pursuit_id']}" for r in shown if r["marked"])})
        sh_trails = [f"trail:{r['pursuit_id']}" for r in shown if r["second_hand"]]
        second_hand = (sorted({*(end.second_hand or ()), *sh_trails})
                       if (end.second_hand is not None or sh_trails)
                       else ([] if end.outside_sources is not None else None))
        # A turn that started by itself can be tried again by its run. So this pursuit stays open, and app/pursuit_turns.py pauses it when the run is over.
        runs = {r["pursuit_id"]: r for r in await _rows(
            conn, "SELECT pursuit_id, run_id, ended_at FROM orion_pursuit_turn WHERE %(t)s = ANY(turn_ids)", t=end.turn_id)}
        for p in held:
            run = runs.get(p.pursuit_id)
            await self._moment(conn, p, "turn_ended", "code", [], because=end.note, turn_id=end.turn_id, at=now, ran=end.ran,
                               outside_sources=sources, second_hand=second_hand,
                               run_id=run["run_id"] if run else None, self_started=run is not None)
            unsaid = p.state == "open" and (run is None or run["ended_at"] is not None)
            p = await self._set(conn, p, active_turn_id=None, active_since=None, **({"state": "paused", "state_at": now} if unsaid else {}))
            if unsaid:
                await self._moment(conn, p, "paused", "code", [], because="the turn ended with no choice of what is next", turn_id=end.turn_id, at=now)
        logger.info("pursuit_turn_ended turn=%s held=%d marked=%s", end.turn_id, len(held), sources is None or bool(sources))
        return [p.pursuit_id for p in held]

    # --- upkeep ------------------------------------------------------------------------------------------------------

    async def sweep(self) -> dict[str, int]:
        now, out = self.now(), {"stale_turns": 0, "acts_filed_again": 0}
        async with self.pool.connection() as conn:
            stale = {r["active_turn_id"] for r in await _rows(conn, STALE_SQL, before=now - STALE_TURN)}
        for turn in sorted(stale):
            out["stale_turns"] += len(await self.turn_ended(PursuitTurnEndV1(turn_id=turn, note="nobody reported how this turn ended")))
        async with self.pool.connection() as conn:
            sql = MISSING_ACTS_SQL if await self._supports_second_hand(conn) else MISSING_ACTS_SQL_BASE
            missing = await _rows(conn, sql, before=now - ACT_REPAIR_AFTER, after=now - ACT_REPAIR_UNTIL)
        for r in missing:
            want_id, parent = r.pop("p_want_id"), r.pop("p_parent_act_id")
            out["acts_filed_again"] += await self._file(OrionPursuitMomentV1.model_validate(r), want_id, parent)
        self.last_sweep_at = now
        return out

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                did = await self.sweep()
                self.last_error = None
                if any(did.values()):
                    logger.info("pursuit_sweep %s", did)
            except Exception as exc:  # noqa: BLE001 -- the next pass tries again; /health says what is wrong
                if self.last_error != type(exc).__name__:
                    logger.warning("pursuit_sweep_failed err=%s", type(exc).__name__)
                self.last_error = type(exc).__name__
            try:
                await asyncio.wait_for(stop.wait(), SWEEP_SEC)
            except asyncio.TimeoutError:
                pass

    def health(self) -> dict[str, Any]:
        return {"turns_start_by_themselves": self.turns_start(), "counts": dict(self.counts), "last_error": self.last_error,
                "last_sweep_at": self.last_sweep_at.isoformat() if self.last_sweep_at else None}

    async def _file(self, m: OrionPursuitMomentV1, want_id: Optional[str], parent_act_id: Optional[str]) -> bool:
        if self.publish is None or not m.act_id:
            return False
        corr = uuid.uuid5(uuid.NAMESPACE_URL, f"orion:{m.moment_id}")
        try:
            return all([await self.publish(GRAMMAR_EVENT_CHANNEL, GRAMMAR_EVENT_KIND, e, corr)
                        for e in act_events(m, want_id=want_id, parent_act_id=parent_act_id)])
        except Exception as exc:  # noqa: BLE001 -- the choice is stored; sweep files the act again
            logger.warning("pursuit_act_not_filed moment=%s err=%s", m.moment_id, type(exc).__name__)
            return False

    # --- small parts -------------------------------------------------------------------------------------------------

    def _count(self, key: str) -> None:
        self.counts[key] = self.counts.get(key, 0) + 1

    @staticmethod
    def _moment_id() -> str:
        return f"pmoment_{uuid.uuid4().hex[:16]}"

    @staticmethod
    def _stored(p: OrionPursuitV1, summary: str, **ids: Any) -> PursuitAnswerV1:
        if ids.get("moment_id") and "act_id" not in ids:
            ids["act_id"] = act_id_for(ids["moment_id"])
        return PursuitAnswerV1(status="stored", pursuit_id=p.pursuit_id, state=p.state, summary=summary, **ids)

    async def _moment(self, conn: Any, p: OrionPursuitV1, verdict: str, said_by: str, filed: list, *, moment_id: Optional[str] = None,
                      left_refs: Sequence[PursuitLeftRefV1] = (), **got: Any) -> OrionPursuitMomentV1:
        mid = moment_id or self._moment_id()
        act = files_an_act(verdict, said_by)
        m = OrionPursuitMomentV1(moment_id=mid, pursuit_id=p.pursuit_id, turn_no=p.turn_no, verdict=verdict, said_by=said_by,
                                 act_id=act_id_for(mid) if act else None, left_refs=list(left_refs), **got)
        row = m.model_dump(mode="python")
        if not await self._supports_second_hand(conn):
            row.pop("second_hand", None)
        await conn.execute(_insert("orion_pursuit_moment", row), _params(row))
        if act:
            filed.append((m, p))
        return m

    async def _set(self, conn: Any, p: OrionPursuitV1, **new: Any) -> OrionPursuitV1:
        stmt = pgsql.SQL("UPDATE orion_pursuit SET {} WHERE pursuit_id = {}").format(
            pgsql.SQL(", ").join(pgsql.SQL("{} = {}").format(pgsql.Identifier(k), pgsql.Placeholder(k)) for k in new), pgsql.Placeholder("_id"))
        await conn.execute(stmt, {**_params(new), "_id": p.pursuit_id})
        return OrionPursuitV1.model_validate({**p.model_dump(mode="python"), **new})

    @staticmethod
    def _own_number(p: OrionPursuitV1, turn: str, now: datetime) -> dict[str, Any]:
        """A turn that does not hold the pursuit gets the next number and holds it, so its own end says what it had seen."""
        return {} if p.active_turn_id == turn else {"turn_no": p.turn_no + 1, "active_turn_id": turn, "active_since": now}

    async def _get(self, conn: Any, pursuit_id: str) -> OrionPursuitV1:
        rows = await _rows(conn, "SELECT * FROM orion_pursuit WHERE pursuit_id = %(p)s", p=pursuit_id)
        if not rows:
            raise Refused(f"there is no pursuit {pursuit_id}")
        return OrionPursuitV1.model_validate(rows[0])

    async def _held_by(self, conn: Any, turn: str) -> OrionPursuitV1:
        rows = await _rows(conn, "SELECT * FROM orion_pursuit WHERE active_turn_id = %(t)s AND state = ANY(%(live)s)", t=turn, live=list(LIVE_STATES))
        if len(rows) != 1:
            raise Refused("this turn holds no pursuit. Open one, or pick one up" if not rows else f"this turn holds {len(rows)}: say which one by its id")
        return OrionPursuitV1.model_validate(rows[0])

    async def _moments(self, conn: Any, pursuit_id: str) -> list[OrionPursuitMomentV1]:
        cols = MOMENT_COLS if await self._supports_second_hand(conn) else MOMENT_COLS_BASE
        return [OrionPursuitMomentV1.model_validate(r) for r in await _rows(
            conn, f"SELECT {cols} FROM orion_pursuit_moment WHERE pursuit_id = %(p)s ORDER BY at, moment_id", p=pursuit_id)]

    async def _steps(self, conn: Any, pursuit_id: str) -> list[OrionPursuitStepV1]:
        cols = STEP_COLS if await self._supports_step_ways(conn) else STEP_COLS_BASE
        return [OrionPursuitStepV1.model_validate(r) for r in await _rows(
            conn, f"SELECT {cols} FROM orion_pursuit_step WHERE pursuit_id = %(p)s ORDER BY at, step_id", p=pursuit_id)]

    @staticmethod
    def _refuse_ended(p: OrionPursuitV1) -> None:
        if p.state in ENDED_STATES:
            raise Refused(f"it has ended: {p.state.replace('_', ' ')}" + (f" by {p.stopped_by}" if p.stopped_by else ""))

    async def _refuse_when_full(self, conn: Any) -> None:
        [row] = await _rows(conn, "SELECT count(*) AS n FROM orion_pursuit WHERE state = ANY(%(live)s)", live=list(LIVE_STATES))
        if row["n"] >= MAX_OPEN:
            raise Refused(f"{MAX_OPEN} pursuits are open already. Finish one or let one go first")

    async def _refuse_from_a_marked_trail(self, conn: Any, turn: str) -> None:
        """A planted sentence must not multiply: a turn that began from words written after outside content opens nothing new."""
        rows = await _rows(conn, "SELECT r.pursuit_id FROM orion_pursuit_trail_read r JOIN orion_pursuit p USING (pursuit_id) WHERE r.turn_id = %(t)s"
                                 " AND r.marked AND p.active_turn_id = %(t)s LIMIT 1", t=turn)
        if rows:
            raise Refused(f"this turn works from the trail of {rows[0]['pursuit_id']}, which was written after outside content. Such a turn cannot open another")

    async def _held_want(self, conn: Any, want_id: str) -> None:
        events = await self._rows_or_none(conn, WANT_EVENTS_SQL, want_id=want_id)
        if events is None:
            raise Refused("your wants could not be read just now. Nothing was stored")
        if not any(w.want_id == want_id for w in held_wants(events)):
            raise Refused(f"{want_id} is not a want you hold now. Hold it first (dig want hold), or open the pursuit without it")

    async def _left(self, conn: Any, p: OrionPursuitV1, refs: Sequence[str], seen: Sequence[str]) -> list[PursuitLeftRefV1]:
        """A pursuit's own record is no work it left behind: a step of any trail, the pursuit itself, its moments and the acts of its choices.
        An act that a step names as the try itself is work, and counts."""
        own = {p.pursuit_id, p.opening_act_id, *(x for m in await self._moments(conn, p.pursuit_id) for x in (m.moment_id, m.act_id))} - {None}
        out = []
        for ref in refs:
            if ref.split(":", 1)[0] in SANDBOX_KINDS:
                if ref not in seen:
                    raise Refused(f"{ref} is not in your sandbox")
                out.append(PursuitLeftRefV1(ref=ref, status="there", checked_by="dig"))
                continue
            if ref.split(":", 1)[0] == "step" or any(x in ref for x in own):
                raise Refused(f"{ref} is a note or a choice on a trail, and not something this left behind. Name what exists apart from the trail, or end "
                              "with no --left: then it is shown as told only, which is fine")
            status, why = await self._look(conn, ref)
            if status == "gone":
                raise Refused(f"not on record: {why}. Name only what exists")
            out.append(PursuitLeftRefV1(ref=ref, status=status, checked_by="orion-durable-runs"))
        return out

    async def _can_see(self, conn: Any, ref: str) -> None:
        if names_a_person(ref):
            raise Refused("a person is not something to wait for")
        parsed = parse_ref(ref)
        known = parsed is not None and (parsed.kind == "pursuit" or kind_spec(parsed.kind) is not None)
        status, why = await self._look(conn, ref) if known else ("could_not_check", f"{ref} (no kind of record has that name)")
        if status == "could_not_check":
            raise Refused(f"nothing here could see that record arrive: {why}")

    async def _look(self, conn: Any, ref: str, *, pursuit_id: Optional[str] = None) -> tuple[str, str]:
        """(there | gone | could_not_check, what was looked for), by exact id. A kind nobody knows is gone: there is no such record."""
        kind, _, ident = ref.partition(":")
        if kind in OWN_RECORDS:
            table, column = OWN_RECORDS[kind]
            rows = await self._rows_or_none(conn, f"SELECT * FROM {table} WHERE {column} = %(i)s", i=ident)
            if rows is None:
                return "could_not_check", ref
            ok = bool(rows) and (kind != "step" or pursuit_id is None or rows[0]["pursuit_id"] == pursuit_id)
            return ("there" if ok else "gone"), ref
        parsed = parse_ref(ref)
        spec = kind_spec(parsed.kind) if parsed else None
        if spec is None:
            return "gone", f"{ref} (no kind of record has that name)"
        if not (spec.store and spec.id_column):
            return "could_not_check", f"{ref} is not kept in a table"
        stmt = pgsql.SQL("SELECT 1 AS y FROM {} WHERE {} = %(i)s LIMIT 1").format(pgsql.Identifier(spec.store), pgsql.Identifier(spec.id_column))
        try:
            async with conn.transaction():      # a savepoint: a table this login cannot read must not undo the rest
                rows = await _rows(conn, stmt, i=parsed.canonical if spec.is_experience else parsed.id)
        except DataError:
            return "gone", ref
        except PgError as exc:
            return "could_not_check", f"{ref} ({type(exc).__name__})"
        return ("there" if rows else "gone"), ref

    async def _look_promise(self, conn: Any, ref: str) -> tuple[str, str]:
        """Like ``_look``, and only for a step: a promise is nothing to wait for, and nothing an ending left behind."""
        named = parse_step_ref(ref)
        rows = await self._rows_or_none(conn, PROMISES_SQL, turns=[named[0]]) if named else []
        if rows is None:
            return "could_not_check", ref
        return ("there" if any(i == named[1] for r in rows for i, _ in firm(r["made"])) else "gone"), ref

    @staticmethod
    async def _rows_or_none(conn: Any, sql: str, **params: Any) -> Optional[list[dict[str, Any]]]:
        """None when the table could not be read. The transaction goes on."""
        try:
            async with conn.transaction():
                return await _rows(conn, sql, **params)
        except PgError as exc:
            logger.warning("pursuit_read_failed err=%s", type(exc).__name__)
            return None


__all__ = ["Pursuits", "Refused", "SANDBOX_KINDS", "STALE_TURN", "keep_marked_shown"]

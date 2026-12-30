"""The keeper at work: every saved turn of Juniper's chat is read once, and its moves are kept.

The event only wakes it. What is unread is asked of the tables, oldest first, so a lost event costs minutes and not a turn. One
keeper works at a time, held by a lock in Postgres. orion/memory/threads/keeper.py does the reading; here is only what is due,
the call, and the save.

Four things can come of a call, and they are not the same:

- an answer: the turn is ``kept``, ``nothing``, or ``failed`` when nobody could use it. That is a try, and there are three.
- the GPU pool had no seat (hot or busy): ``waiting``. Not a try. Every turn that is due gets such a row, so all of them show as waiting.
- the machinery did not work (cortex silent, the model server or the pool away, our own code fell over before an answer): no row. It is logged,
  shown on /health, and asked again later. A turn with no row is what the outage check looks for. It costs no try as long as nothing else gets
  an answer either. A turn that fails this way while another one is answered has to do with the turn: the next time counts as a try.
- the keeper is off: no call and no row.

A turn that nobody read in 72 hours is not looked at again. It gets a row all the same, ``missed``, so what was lost can be counted.

Logs hold ids and counts, never words from a chat, and never an error's message, which can quote a row.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional
from uuid import uuid4

import asyncpg

from orion.cognition.cortex_payload_extract import gateway_chat_fields_from_cortex_payload
from orion.core.bus.bus_schemas import BaseEnvelope, LLMMessage, ServiceRef
from orion.gpu_pool.shed_backoff import ShedBackoff, gateway_error_reason
from orion.memory import mesh_edge
from orion.memory.threads import store
from orion.memory.threads.checks import Turn, Unreadable
from orion.memory.threads.embed import HostEmbed
from orion.memory.threads.fold import fold
from orion.memory.threads.keeper import RECENT_TURNS, CallFailed, Embed, Kept, NotAsked, Reply, find_older, keep_turn
from orion.memory.threads.retell import with_titles
from orion.memory.threads.source import OTHER_SESSIONS, is_juniper_chat, turn_from_row
from orion.schemas.chat_thread import DroppedV1, ThreadKeepV1
from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, RecallDirective

logger = logging.getLogger("orion-memory-consolidation.chat_threads")

VERB = "chat_thread_keep"
# The routes on lane agent that only ever reach a card with the model that did best in the trial. On lane background the gateway would send
# the call to the smaller model, which failed it.
ROUTES = frozenset({"memory_distill"})
CATCH_UP_SEC = 900.0
SEAT_RETRY_SEC = 60.0
LOOK_BACK = timedelta(hours=72)
COUNT_BACK = timedelta(days=14)              # how far back it goes to count what it missed, after being off or broken
READY_AFTER = timedelta(minutes=10)          # with no event: a chat row is built from several events
NO_REPLY_AFTER = timedelta(minutes=30)       # a turn with no reply yet. A long reply can take 20 minutes
TRIES = 3
MISSES = 2                                   # calls in a row that reached no model: then the look ends
# What the pool says when it is hot or busy. Anything else it says (unreachable, no such class, no card can serve it) is a fault, not weather.
NO_SEAT = ("shed", "deadline", "backlog")
RPC_MARGIN_SEC = 75.0                        # cortex waits 15 s longer than the call at each of three hops
KEEPER_LOCK = 7_203_118_400_517_301          # one keeper at a time. Not the lock on moves (store.MOVES_LOCK_KEY)

STATUS: dict[str, Any] = {"enabled": False, "state": "off", "last_look": None, "due": None, "last_problem": None, "last_problem_at": None, "count_problem": None, "counts": {}}

_CHATS = """
SELECT correlation_id, source, session_id, turn_origin, created_at, coalesce(prompt, '') AS prompt, coalesce(response, '') AS response,
       CASE WHEN jsonb_typeof(client_meta::jsonb) = 'object' THEN client_meta::jsonb - 'outreach_provenance' ELSE client_meta::jsonb END AS client_meta
FROM chat_history_log
"""
SAVED_SQL = _CHATS + "WHERE created_at > $1 AND created_at <= $2 AND correlation_id IS NOT NULL ORDER BY created_at, correlation_id"
BEFORE_SQL = _CHATS + "WHERE created_at <= $1 AND correlation_id IS NOT NULL AND correlation_id <> $2 ORDER BY created_at DESC, correlation_id DESC LIMIT 60"
# Her message is kept when a durable run takes it. Only her own browser turns go that way (websocket_handler._durable_chat_applies).
UNSAVED_SQL = """
SELECT p.chat_correlation_id, p.session_id, p.claimed_at, p.message FROM chat_turn_path p
WHERE p.claimed_at > $1 AND p.claimed_at <= $2 AND coalesce(btrim(p.message), '') <> ''
  AND NOT EXISTS (SELECT 1 FROM chat_history_log h WHERE h.id = p.chat_correlation_id)
ORDER BY p.claimed_at, p.chat_correlation_id
"""


class NotReached(RuntimeError):
    """The call did not get to a model, and not because the pool said no."""


class AlreadyKept(RuntimeError):
    """Another keeper finished this turn first."""


@dataclass(frozen=True)
class Due:
    turn: Turn
    read_no: int = 1
    before: Optional[ThreadKeepV1] = None        # the row of this read, when it waits or failed
    her_half_was_read: bool = False

    @property
    def key(self) -> tuple[str, int]:
        return self.turn.turn_id, self.read_no


AskAsync = Callable[[str, dict], Awaitable[Reply]]


# --- the call ----------------------------------------------------------------------------------


def keep_request(prompt: str, options: Mapping[str, Any], *, route: str, seat_wait_sec: float, trace_id: str) -> CortexClientRequest:
    return CortexClientRequest(
        mode="brain", route_intent="none", verb=VERB, packs=[],
        options={
            "llm_route": route, "llm_lane": "agent",      # without the lane, the background execution lane would choose the smaller model
            "execution_lane": "background",               # which cortex-exec worker carries it: not the one that chat uses
            "caller_messages_verbatim": True, "skip_brain_reply_context": True, "skip_unified_beliefs": True, "skip_autonomy_context": True,
            "skip_chat_stance_inputs": True, "skip_spark_candidate_publish": True, "no_write": True, "purpose": "chat_threads",
            "temperature": options["temperature"], "max_tokens": options["max_tokens"], "return_json": True,
            "chat_template_kwargs": {"enable_thinking": False}, "gateway_read_timeout_sec": float(options["timeout_sec"])},
        gateway_pool_wait_sec=seat_wait_sec, recall=RecallDirective(enabled=False),
        context=CortexClientContext(messages=[LLMMessage(role="user", content=prompt)], trace_id=trace_id, metadata={"purpose": "chat_threads"}))


def _gateway_block(result: Mapping[str, Any]) -> Mapping[str, Any]:
    for step in reversed(result.get("steps") or []):
        block = (step.get("result") or {}).get("LLMGatewayService") if isinstance(step, Mapping) else None
        if isinstance(block, Mapping):
            return block
    return {}


def read_reply(result: Mapping[str, Any], total_ms: int) -> Reply:
    """The answer in a cortex result, with the model that really gave it: the one its server names, never the one asked for."""
    fields = gateway_chat_fields_from_cortex_payload(dict(result))
    raw, text, block = fields["raw"], fields["content"], _gateway_block(result)
    waited = (block.get("meta") or {}).get("pool_wait_ms")
    latency = max(0, total_ms - int(waited)) if isinstance(waited, (int, float)) else total_ms
    model = str(raw.get("model") or "")
    choice = next(iter(raw.get("choices") or []), None)
    if isinstance(choice, Mapping) and choice.get("finish_reason") == "length":
        raise _took(Unreadable("cut_off", text or None, model or None), latency)
    if text:
        if not model:
            raise NotReached("the answer does not name its model")
        return Reply(text, model, latency)

    refused = gateway_error_reason({"raw": raw})
    error = str(raw.get("error") or "")
    if error == "gpu_pool_recalled" or (refused or "").startswith(NO_SEAT):
        raise NotAsked(refused or error)
    if refused:
        raise NotReached(f"the pool gave no seat ({refused})")
    if error in ("timeout", "upstream_timeout"):      # a server that hangs would use up every turn's tries
        raise NotReached("timeout")
    details = raw.get("details") if isinstance(raw.get("details"), Mapping) else {}
    if details.get("answer_refused"):      # the model answered, and the gateway did not pass on what
        raise _took(Unreadable(str(details["answer_refused"])), latency)
    if error in ("upstream_http_4xx", "context_overflow"):      # asking the same again gets the same
        raise _took(CallFailed(error), latency)
    if not error and model:
        raise _took(Unreadable("no_text", None, model), latency)
    raise NotReached(error or "cortex gave no answer from a model")


def _took(exc: Exception, ms: int) -> Exception:
    exc.latency_ms = ms      # type: ignore[attr-defined]
    return exc


def cortex_ask(bus: Any, settings: Any) -> AskAsync:
    async def ask(prompt: str, options: dict) -> Reply:
        corr = str(uuid4())
        reply_to = f"{settings.CHANNEL_CORTEX_RESULT_PREFIX}:{corr}"
        seat = float(settings.CHAT_THREADS_SEAT_WAIT_SEC)
        request = keep_request(prompt, options, route=route_of(settings), seat_wait_sec=seat, trace_id=corr)
        env = BaseEnvelope(kind="cortex.orch.request", source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION, node=settings.NODE_NAME),
                           correlation_id=corr, reply_to=reply_to, payload=request.model_dump(mode="json"))
        began = time.monotonic()
        try:
            msg = await bus.rpc_request(settings.CHANNEL_CORTEX_REQUEST, env, reply_channel=reply_to, timeout_sec=seat + options["timeout_sec"] + RPC_MARGIN_SEC)
            decoded = bus.codec.decode(msg.get("data"))
            result = decoded.envelope.payload if decoded.ok else None
            result = json.loads(result) if isinstance(result, str) else result
        except Exception as exc:
            raise NotReached(f"no reply from cortex ({type(exc).__name__})") from None
        if not isinstance(result, dict):
            raise NotReached("cortex sent something that is not a result")
        return read_reply(result, int((time.monotonic() - began) * 1000))

    return ask


def route_of(settings: Any) -> str:
    route = str(settings.CHAT_THREADS_KEEP_ROUTE or "").strip().lower()
    if route not in ROUTES:
        logger.warning("chat_threads_route_refused asked=%s used=memory_distill", route)
        return "memory_distill"
    return route


# --- what is due -------------------------------------------------------------------------------


def _naive(at: datetime) -> datetime:
    return at.astimezone(timezone.utc).replace(tzinfo=None)      # chat_history_log.created_at is UTC with no zone


def _finished(row: Optional[ThreadKeepV1]) -> bool:
    return row is not None and (row.outcome in ("kept", "nothing", "missed") or (row.outcome == "failed" and row.attempts >= TRIES))


def is_due(turn: Turn, rows: Mapping[int, ThreadKeepV1], now: datetime, told: bool) -> Optional[Due]:
    first, second = rows.get(1), rows.get(2)
    has_reply = bool(turn.orion.strip())
    if _finished(first):
        # A reply that was saved after the first read. Orion's half has not been read by anybody.
        if first.outcome != "missed" and first.orion_sha256 is None and has_reply and not _finished(second):
            return Due(turn, 2, second, her_half_was_read=first.outcome != "failed")
        return None
    old_enough = now - turn.said_at >= (READY_AFTER if has_reply else NO_REPLY_AFTER)
    return Due(turn, 1, first) if old_enough or (told and has_reply) else None


# --- the worker --------------------------------------------------------------------------------


class ChatThreadKeeper:
    """``connect`` opens a connection of the keeper's own. It holds the lock while it works, and a GPU seat can take 15 minutes, so it is
    not taken from the pool that the rest of the service lives on."""

    def __init__(self, *, connect: Callable[[], Awaitable[Any]], ask: AskAsync, embed: Optional[Embed] = None,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc), backoff: Optional[ShedBackoff] = None):
        self.connect, self.ask, self.embed, self.clock = connect, ask, embed, clock
        self.backoff = backoff or ShedBackoff(name="chat_threads")
        self._woken = asyncio.Event()
        self._told: dict[str, datetime] = {}
        self._missed: set[tuple[str, int]] = set()      # reached no model the last time it was asked
        self._its_own_fault: set[tuple[str, int]] = set()      # and another turn did in that same look
        self._fault: Optional[str] = None
        self._counted_at: Optional[datetime] = None
        self._began: Optional[datetime] = None
        self._call: Any = None
        self.counts: Counter = Counter()

    def wake(self, turn_id: str) -> None:
        """A turn was saved. Only an alarm clock: whether it is Juniper's, and unread, is asked of the tables."""
        now = self.clock()
        self._told = {k: at for k, at in self._told.items() if now - at < timedelta(hours=1)} | {str(turn_id): now}
        self._woken.set()

    async def run_forever(self, stop: asyncio.Event) -> None:
        """The first look is at once: a service that keeps restarting still gets one."""
        STATUS.update(enabled=True, state="working")
        try:
            while not stop.is_set():
                self._woken.clear()
                try:
                    rest = await self.look()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._problem(f"{type(exc).__name__}{_sqlstate(exc)}")
                    rest = CATCH_UP_SEC
                waits = [asyncio.create_task(self._woken.wait()), asyncio.create_task(stop.wait())]
                try:
                    await asyncio.wait(waits, timeout=rest, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for w in waits:
                        w.cancel()
        finally:
            STATUS.update(state="stopped")

    def _problem(self, what: str) -> None:
        logger.error("chat_threads_keeper_problem what=%s", what)
        STATUS.update(state="broken", last_problem=what, last_problem_at=self.clock().isoformat())

    async def look(self) -> float:
        """Read everything that is due. Gives how many seconds to rest."""
        wait, token = self.backoff.admit("keep")
        if wait is not None:
            return wait
        conn, answered, missed, counted = None, False, [], True
        self._began = self._began or self.clock()
        try:
            conn = await self.connect()
            if not await conn.fetchval("SELECT pg_try_advisory_lock($1)", KEEPER_LOCK):
                logger.info("chat_threads_another_keeper_works")
                return CATCH_UP_SEC
            try:
                await self.count_missed(conn, self.clock())      # first, so that it also happens when no model can be reached
                STATUS.update(count_problem=None)
            except Exception as exc:      # and it never stops the reading
                counted = False
                STATUS.update(count_problem=f"{type(exc).__name__}{_sqlstate(exc)}")      # a hot GPU does not write over this one
                self._problem(f"missed_not_counted ({STATUS['count_problem']})")
            while due := [d for d in await self.next_turns(conn, self.clock()) if d.key not in missed]:
                STATUS.update(due=len(due) + len(missed), last_look=self.clock().isoformat())
                # Until something is answered, a turn that reached no model the last time goes last: it may be the turn, and then it would
                # keep all the others waiting.
                item = due[0] if answered else min(due, key=lambda d: d.key in self._missed)
                try:
                    await self._read_one(conn, item)
                except NotAsked as exc:
                    reason = _word(exc)
                    self.backoff.resolve("keep", reason, token=token)
                    await self._all_wait(conn, item, due, reason)
                    return self.backoff.remaining("keep") or SEAT_RETRY_SEC
                except NotReached as exc:
                    self._problem(_word(exc))
                    self._missed.add(item.key)
                    missed.append(item.key)
                    if len(missed) >= MISSES:
                        return CATCH_UP_SEC
                    continue
                self._missed.discard(item.key)
                self.backoff.resolve("keep", None, token=token)
                answered, token = True, None
            STATUS.update(due=len(missed), last_look=self.clock().isoformat())
            if not missed and counted:
                STATUS.update(state="working")
            return CATCH_UP_SEC
        finally:
            if answered:
                self._its_own_fault.update(missed)
            self.backoff.abandon("keep", token=token)
            if conn is not None:
                await conn.close()      # and with it the lock

    async def next_turns(self, conn: Any, now: datetime) -> list[Due]:
        """Oldest first."""
        return await self._due(conn, now - LOOK_BACK, now + timedelta(days=1), now)      # a clock can be a little ahead of ours

    async def count_missed(self, conn: Any, now: datetime) -> int:
        """Give a ``missed`` row to each turn that went past 72 hours unread. Once an hour. Turns that were
        older than that at the keeper's first look are not its."""
        if self._counted_at and now - self._counted_at < timedelta(hours=1):
            return 0
        # Nothing may have been answered since the first look, and then no row tells when it was. This process knows its own. The rows made
        # here carry it over a restart: from the first of them, the 72 hours go back to that first look.
        began = min(filter(None, (self._began, await conn.fetchval("SELECT min(coalesce(asked_at, finished_at)) FROM chat_thread_keep"))), default=now)
        past = [d for d in await self._due(conn, now - COUNT_BACK, now - LOOK_BACK, now) if d.before or d.turn.said_at >= began - LOOK_BACK]
        lost = [d for d in past if d.before is None or d.before.outcome == "waiting"]      # one that failed has its row, and is counted there
        new = 0
        for d in lost:
            old = d.before.model_dump() if d.before else {"turn_id": d.turn.turn_id, "read_no": d.read_no, "attempts": 0}
            new += bool(await store.save_keep(conn, ThreadKeepV1.model_validate({**old, "outcome": "missed", "finished_at": now})))
        self._counted_at = now
        if new:
            self.counts["missed"] += new
            STATUS["counts"] = dict(self.counts)
            logger.error("chat_threads_missed turns=%s", new)
        return new

    async def _due(self, conn: Any, since: datetime, until: datetime, now: datetime) -> list[Due]:
        turns = [turn_from_row(r) for r in map(dict, await conn.fetch(SAVED_SQL, _naive(since), _naive(until))) if is_juniper_chat(r)]
        turns += [Turn(r["chat_correlation_id"], r["message"], "", r["claimed_at"]) for r in await conn.fetch(UNSAVED_SQL, since, until)
                  if not str(r["session_id"]).startswith(OTHER_SESSIONS)]
        turns = [t for t in turns if t.juniper.strip() or t.orion.strip()]
        rows: dict[str, dict[int, ThreadKeepV1]] = {}
        for r in await conn.fetch("SELECT * FROM chat_thread_keep WHERE turn_id = ANY($1::text[])", [t.turn_id for t in turns]):
            rows.setdefault(r["turn_id"], {})[r["read_no"]] = store.from_row(ThreadKeepV1, r)
        found = [is_due(t, rows.get(t.turn_id, {}), now, t.turn_id in self._told) for t in sorted(turns, key=lambda t: (t.said_at, t.turn_id))]
        return [d for d in found if d is not None]

    async def _read_one(self, conn: Any, due: Due) -> None:
        turn, before = due.turn, due.before
        rows = [dict(r) for r in await conn.fetch(BEFORE_SQL, _naive(turn.said_at), turn.turn_id)]
        recent = [turn_from_row(r) for r in rows if is_juniper_chat(r)][:RECENT_TURNS]
        threads, moves, tellings = await store.load_threads(conn), await store.load_moves(conn), await store.load_newest_tellings(conn)
        loop, gone = asyncio.get_running_loop(), threading.Event()

        def ask(prompt: str, options: dict) -> Reply:
            if gone.is_set():      # stopped while the thread was still looking for older threads
                raise NotReached("stopped")
            self._call = call = asyncio.run_coroutine_threadsafe(self._ask(due, prompt, options), loop)
            if gone.is_set():
                call.cancel()
            return call.result()

        def work() -> Kept:
            states = with_titles(fold(moves, turn.said_at, threads), moves)
            older = find_older(turn, [s for s in states.values() if s.standing in ("resting", "settled")], {i: t.gist for i, t in tellings.items()}, self.embed)
            return keep_turn(turn, recent, states, older, ask, attempt=(before.attempts if before else 0) + 1, read_no=due.read_no,
                             her_half_was_read=due.her_half_was_read, seen_through_seq=store.newest_seq(moves),
                             tellings={i: t.version for i, t in tellings.items()}, now=self.clock)

        try:
            kept = await asyncio.to_thread(work)
        except (NotAsked, NotReached):
            raise
        except Exception as exc:      # ours, and before any answer. Only its type: the message can hold chat words
            raise NotReached(f"fell over before an answer ({type(exc).__name__})") from None
        finally:
            gone.set()
            if self._call is not None:
                self._call.cancel()      # when this task is cancelled the thread is still waiting on it
                self._call = None
        self._its_own_fault.discard(due.key)      # one try for each time it is shown to be the turn
        keep = kept.keep
        if before is not None:
            keep = keep.model_copy(update={"refused": before.refused, "last_refusal": before.last_refusal})
        try:
            new = await self.save(conn, keep, kept.threads, kept.moves)
        except AlreadyKept:
            logger.warning("chat_threads_kept_by_another turn=%s read=%s", turn.turn_id, due.read_no)
            return
        except (asyncpg.IntegrityConstraintViolationError, asyncpg.DataError) as exc:
            # The database would not have the moves. The answer is saved all the same, and that it failed.
            self._problem(f"not_saved{_sqlstate(exc)}")
            keep = keep.model_copy(update={"outcome": "failed", "dropped": [*keep.dropped, DroppedV1(reason=f"not_saved{_sqlstate(exc)}")]})
            new = await self.save(conn, keep, [], [])
        self.counts[keep.outcome] += 1
        STATUS["counts"] = dict(self.counts)
        logger.info("chat_threads_kept turn=%s read=%s outcome=%s try=%s moves=%s dropped=%s model=%s ms=%s", turn.turn_id, due.read_no, keep.outcome, keep.attempts,
                    new, len(keep.dropped), keep.model, keep.latency_ms)
        if self._fault:      # it cost a try, and still no model was reached
            why, self._fault = self._fault, None
            raise NotReached(why)

    async def _ask(self, due: Due, prompt: str, options: dict) -> Reply:
        try:
            return await self.ask(prompt, options)
        except NotReached as exc:
            if due.key not in self._its_own_fault:
                raise
            self._fault = _word(exc)
            raise CallFailed("not_reached") from None

    async def save(self, conn: Any, keep: ThreadKeepV1, threads: list, moves: list) -> int:
        """The moves and the row that says where they came from, or neither. Gives how many moves are new."""
        async with conn.transaction():
            new = await store.save_moves(conn, threads, moves)
            if not await store.save_keep(conn, keep):
                raise AlreadyKept(keep.turn_id)
        return new

    async def _all_wait(self, conn: Any, asked: Due, due: list[Due], reason: str) -> None:
        """No seat. One was refused, and the rest stand behind it. What an earlier try left in the row stays."""
        now = self.clock()
        for d in due:
            old = d.before.model_dump() if d.before else {"turn_id": d.turn.turn_id, "read_no": d.read_no, "attempts": 0, "refused": 0}
            row = {**old, "outcome": "waiting", "finished_at": None, "asked_at": now, "last_refusal": reason, "refused": max(1, old["refused"] + (d is asked))}
            await store.save_keep(conn, ThreadKeepV1.model_validate(row))
        STATUS.update(state="waiting", last_problem=reason, last_problem_at=now.isoformat())
        logger.info("chat_threads_waiting turns=%s reason=%s", len(due), reason)


def _word(exc: Exception) -> str:
    return re.sub(r"[^\w:. ()-]", "", str(exc))[:120] or type(exc).__name__


def _sqlstate(exc: Exception) -> str:
    state = getattr(exc, "sqlstate", None)
    return f":{state}" if state else ""


def what_is_missing() -> list[str]:
    """What has to be in the code before the first word of a chat is kept. Both come with the same later pull request (PR #6037), so until that is
    merged and this service is built from it, the switch alone starts nothing. It looks at this service's own copy: that the Hub runs the same one
    is a step of the switch-on."""
    try:  # Named in full, not getattr: the grant scan then sees that this service reads one list, and none of the guard's own queries.
        guarded = set(mesh_edge.THREAD_TABLES)
    except AttributeError:
        guarded = set()
    missing = [] if {"chat_thread", "chat_thread_move", "chat_thread_keep"} <= guarded else ["leak_guard"]
    return missing if importlib.util.find_spec("orion.memory.threads.outage") else [*missing, "outage_check"]


def start_keeper(*, dsn: str, bus: Any, settings: Any) -> Optional[ChatThreadKeeper]:
    """The keeper, or None when it is switched off or may not start yet. The second one is loud: somebody switched it on."""
    if not settings.CHAT_THREADS_KEEP_ENABLED:
        return None
    if missing := what_is_missing():
        what = f"not started, missing: {', '.join(missing)}"
        logger.error("chat_threads_keeper_refused %s", what)
        STATUS.update(enabled=True, state="broken", last_problem=what, last_problem_at=datetime.now(timezone.utc).isoformat())
        return None
    return build_keeper(dsn=dsn, bus=bus, settings=settings)


def build_keeper(*, dsn: str, bus: Any, settings: Any) -> ChatThreadKeeper:
    async def connect() -> Any:
        return await asyncpg.connect(dsn=dsn)

    url = str(settings.CRYSTALLIZER_EMBED_HOST_URL or "").strip()
    return ChatThreadKeeper(connect=connect, ask=cortex_ask(bus, settings), embed=HostEmbed(url, timeout_sec=settings.CRYSTALLIZER_EMBED_TIMEOUT_MS / 1000) if url else None)

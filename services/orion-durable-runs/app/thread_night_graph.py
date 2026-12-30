"""memory.thread_night: Orion looks back over one day of chat, and tells the threads it touched again.

    load -> resource_request -> resource_wait -> look (one piece of the day a pass) -> choose -> tell (one thread a pass) -> save -> finish
     |                                           look, tell (a failed call) -> retry_wait -> resource_request
     +-> save, when there is nothing to read and nothing to tell

Design: docs/superpowers/specs/2026-12-24-conversation-threads-design.md, section 5. The rules are pure code in
``orion/memory/threads/``. This file is the order of the steps and what a restart keeps.

* Each pass makes one model call, and what code kept of the answer is checkpointed before the next. A restart asks at most one again.
* The checkpoint holds message ids, moves and tellings. It never holds a model's raw answer.
* Everything is saved at the end, in one transaction. A day has its whole night or none of it.
* A call that fails is tried again. After the last try that piece is ``not read``, or that thread waits, and the night goes on.
* An answer that nobody can read is not asked for again: the same words would be sent.
* A night that made no call by ``start_by`` stops, and its row says ``not_run``.
* While a chat turn of Juniper's is open the night makes no new call. It gives its seat back, and asks again when the turn is over. The judge of
  a turn uses the same seat, so without this it could wait for a call of the night. The time until it has the seat again is not taken from the night's own.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Optional, Sequence, TypedDict
from uuid import UUID

from app.admitted_graph import (
    AdmissionDeps, HoldLost, HoldRecalled, RunControlPending, WorkflowDeadline, listener_wait, replay_if_requeued, resource_nodes, taken_back)
from orion.memory.threads.checks import Person, Turn, Unreadable, cut_pairs
from orion.memory.threads.fold import fold
from orion.memory.threads.keeper import Reply, prompt_version
from orion.memory.threads.night import LOOK_PROMPT, MAX_TOLD, Looked, corrections_of, look_at, pieces, tell
from orion.memory.threads.retell import due, tellings_of, with_titles
from orion.memory.threads.source import day_bounds
from orion.schemas.chat_thread import ChatThreadV1, CheckedMoveV1, DroppedV1, ThreadMoveV1, ThreadNightV1, ThreadTellingV1
from orion.schemas.chat_thread_night import ThreadNightBriefV1
from orion.schemas.gpu_pool import GpuLeaseRefV1

logger = logging.getLogger("orion-durable-runs.thread_night")

TRIES = 4                      # of one call, as the episode memories
CALL_MARGIN_SEC = 45.0         # the gateway call waits 30 s past the model's own time
LOOK_PURPOSE, TELL_PURPOSE = "chat_thread_second_look", "chat_thread_tell"
GIVE_WAY = timedelta(seconds=60)      # how often it looks whether the chat turn is over
NOT_TOLD = "not_told"          # refused rows of a night: which threads were asked for and not told, by id


@dataclass(frozen=True)
class World:
    """The thread tables, as they were when the night began."""

    threads: list[ChatThreadV1]
    moves: list[ThreadMoveV1]
    tellings: dict[UUID, list[ThreadTellingV1]]


@dataclass
class ThreadNightDeps:
    day_turns: Callable[[date], Awaitable[list[Turn]]]                  # Juniper's chats of that day, in order
    turns: Callable[[Sequence[str]], Awaitable[list[Turn]]]            # the same, by id
    world: Callable[[Optional[int]], Awaitable[World]]                  # the moves up to that number. None: all
    people: Callable[[], Awaitable[list[Person]]]
    refused_before: Callable[[date], Awaitable[list[UUID]]]             # threads the night before asked for and did not tell
    save: Callable[..., Awaitable[dict[str, Any]]]
    call_llm: Callable[..., Awaitable[dict[str, Any]]]
    chat_live: Callable[[], Awaitable[bool]]                            # a chat turn of Juniper's is open, or ended a moment ago


class ThreadNightState(TypedDict, total=False):
    run_id: str
    correlation_id: str
    workflow: str
    brief: dict[str, Any]
    admission: dict[str, Any]
    requested_at: str
    attempt: int
    hold_takebacks: int
    listener_waits: int
    lease: dict[str, Any] | None
    hold: dict[str, Any] | None
    hold_seq: int
    turn_fence: int
    retry_at: str | None
    retry_node: str | None
    tail_attempts: dict[str, int]
    status: str
    last_error: str | None
    at: str                             # the moment the tables were read. It is the time of every row the night makes
    seen_through_seq: int
    turn_ids: list[str]
    pieces: int
    too_long: int                       # messages too long for any piece
    looks: list[dict[str, Any]]
    chosen: bool
    queue: list[dict[str, Any]]
    waiting: int
    told: list[dict[str, Any]]
    tries: int                          # of the call that is now being made
    calls: int                          # answered, over the whole night
    work_started_at: str | None
    gave_way_since: str | None          # it holds no seat, because a chat turn is open
    gave_way_sec: float                 # given away since its first call
    late: bool
    saved: dict[str, Any] | None


class _Asking(Exception):
    """Carries the prompt out of the pure code, which asks as if the answer were at hand."""


async def with_one_call(work: Callable[[Callable], Any], call: Callable[[str, dict], Awaitable[Reply]]) -> Any:
    """Run ``work`` up to its question, ask it without blocking anything, and run it again with the answer. ``work`` starts afresh each time."""
    asked: list[tuple[str, dict]] = []

    def stop(prompt: str, options: dict) -> Reply:
        asked.append((prompt, options))
        raise _Asking

    try:
        return work(stop)
    except _Asking:
        pass
    try:
        reply: Any = await call(*asked[0])
    except Unreadable as exc:
        reply = exc

    def answer(prompt: str, options: dict) -> Reply:
        if isinstance(reply, Exception):
            raise reply
        return reply

    return work(answer)


def _rows(items: Sequence[Any]) -> list[dict[str, Any]]:
    return [x.model_dump(mode="json") for x in items]


def _look_state(looked: Looked) -> dict[str, Any]:
    return {"moves": _rows(looked.moves), "threads": _rows(looked.threads), "checked": _rows(looked.checked), "refused": _rows(looked.refused), "unanswered": looked.unanswered,
            "turns_read": looked.turns_read, "turns_skipped": looked.turns_skipped, "joins": looked.joins, "doubted": looked.doubted, "models": looked.models,
            "latency_ms": sum(looked.latency_ms)}


def added(state: dict[str, Any]) -> tuple[list[ChatThreadV1], list[ThreadMoveV1]]:
    """What the second look found, each once."""
    threads = {t["thread_id"]: ChatThreadV1.model_validate(t) for look in state.get("looks") or [] for t in look["threads"]}
    moves = {m["move_id"]: ThreadMoveV1.model_validate(m) for look in state.get("looks") or [] for m in look["moves"]}
    return list(threads.values()), list(moves.values())


def night_row(state: dict[str, Any], now: datetime) -> ThreadNightV1:
    looks, told = state.get("looks") or [], state.get("told") or []
    read, skipped = sum(x["turns_read"] for x in looks), sum(x["turns_skipped"] for x in looks) + int(state.get("too_long") or 0)
    good = [t for t in told if t.get("telling")]
    unseen = max(0, len(state.get("turn_ids") or []) - read - skipped)        # pieces the night never came to
    not_read = [t for t in told if str(t.get("refused") or "").startswith("not_read")]
    models = [m for x in looks for m in x["models"]] + [t["model"] for t in told if t.get("model")]
    refused = [DroppedV1.model_validate(d) for x in [*looks, *told] for d in x.get("refused_parts") or x.get("dropped") or x.get("refused") or [] if isinstance(d, dict)]
    refused += [DroppedV1(reason=f"{NOT_TOLD}:{t['refused']}", offered={"thread_id": t["thread_id"]}) for t in told if not t.get("telling")]
    if state.get("status") == "failed" or state.get("late"):
        refused.append(DroppedV1(reason=str(state.get("last_error") or "not_started_in_time")[:300]))
    asked = bool(looks or told)
    left = max(0, len(state.get("queue") or []) - len(told))        # asked for, and the night ended before it came to them
    if left and state.get("status") != "failed" and not state.get("late"):
        refused.append(DroppedV1(reason=str(state.get("last_error") or "the_night_ran_out_of_time")[:300]))
    outcome = ("not_run" if state.get("late") or state.get("status") == "failed" and not asked
               else "failed" if state.get("turn_ids") and not read and state.get("pieces") or left and not read and not good      # too long to read is not a call that failed
               else "partly_read" if skipped or unseen or not_read or left or state.get("status") == "failed" or not state.get("chosen") else "done")
    _, moves = added(state)
    return ThreadNightV1(
        day=ThreadNightBriefV1.model_validate(state["brief"]).day, outcome=outcome, turns_read=read, turns_skipped=skipped + unseen,
        moves_added=sum(m.kind != "join" and not (m.kind == "doubts" and m.responds_to is not None) for m in moves), joins=sum(m.kind == "join" for m in moves),
        joins_doubted=sum(m.kind == "doubts" and m.responds_to is not None for m in moves), told=len(good), waiting=int(state.get("waiting") or 0) + left,
        untold=len(told) - len(good), checked=[CheckedMoveV1.model_validate(c) for x in looks for c in x["checked"]], refused=refused, model=models[0] if models else None,
        prompt_version=prompt_version(LOOK_PROMPT), latency_ms=sum(x["latency_ms"] for x in [*looks, *told]), finished_at=now)


GRACE_SEC = 900.0       # how long after its own end the driver waits before it ends the run itself


def time_is_up(state: dict[str, Any], now: datetime) -> Optional[str]:
    """Why the night must end now, or nothing. It is asked before each step and while the run waits for a seat, and the driver
    asks it too (admission_runtime._carry_past_deadline), so a night that lost its seat still saves what it has."""
    brief, started = ThreadNightBriefV1.model_validate(state["brief"]), state.get("work_started_at")
    worked_until = datetime.fromisoformat(state["gave_way_since"]) if state.get("gave_way_since") else now
    if started and (worked_until - datetime.fromisoformat(started)).total_seconds() - float(state.get("gave_way_sec") or 0) >= brief.work_sec:
        return "the_night_ran_out_of_time"
    if not started and brief.start_by is not None and now > brief.start_by:
        return f"not_started_by:{brief.start_by.isoformat()}"
    deadline = (state.get("admission") or {}).get("deadline_at")
    return "workflow_deadline" if deadline and now >= datetime.fromisoformat(deadline) else None


def finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    """Counts only. No word of a chat, and no title."""
    saved = state.get("saved") or {}
    return {"line": "thread_night", "day": (state.get("brief") or {}).get("day"), "outcome": saved.get("outcome"), "saved": saved.get("saved"),
            **{k: saved.get(k) for k in ("turns_read", "turns_skipped", "moves_added", "joins", "joins_doubted", "told", "waiting", "untold")},
            "calls": int(state.get("calls") or 0), "takebacks": int(state.get("hold_takebacks") or 0), "gave_way_sec": round(float(state.get("gave_way_sec") or 0))}


def build_thread_night_graph(deps: ThreadNightDeps, admission: AdmissionDeps, checkpointer: Any):
    from langgraph.graph import END, START, StateGraph

    resource_request, resource_wait, after_wait = resource_nodes(admission)

    def brief_of(state: dict) -> ThreadNightBriefV1:
        return ThreadNightBriefV1.model_validate(state["brief"])

    async def load(state: ThreadNightState) -> dict:
        brief = brief_of(state)
        world = await deps.world(None)
        turns = await deps.day_turns(brief.day)
        at = admission.now()             # after the read: what is saved from here on is news for the next night
        parts, too_long = pieces(turns)
        start, end = day_bounds(brief.day)
        work = parts or due(fold(world.moves, at, world.threads), world.moves, world.tellings, start, end)
        return {"at": at.isoformat(), "seen_through_seq": max((m.seq or 0 for m in world.moves), default=0), "turn_ids": [t.turn_id for t in turns], "pieces": len(parts),
                "too_long": len(too_long), "looks": [], "queue": [], "told": [], "waiting": 0, "tries": 0, "calls": 0, "work_started_at": None, "gave_way_since": None, "gave_way_sec": 0.0, "late": False,
                "chosen": not work, "status": "running"}

    async def call(state: dict, prompt: str, options: dict, purpose: str) -> Reply:
        lease = state["lease"]
        ref = GpuLeaseRefV1.model_validate({k: lease[k] for k in ("lease_id", "generation", "role", "holder")})
        brief = brief_of(state)
        asked = SimpleNamespace(llm_route=brief.llm_route, timeout_sec=brief.timeout_sec, max_tokens=int(options["max_tokens"]))
        try:
            got = await deps.call_llm(prompt, brief=asked, run_id=state["run_id"], correlation_id=state["correlation_id"], gpu_lease=ref, purpose=purpose,
                                      temperature=float(options["temperature"]))
        except RuntimeError as exc:
            if str(exc).startswith(("answer_cut_at_max_tokens", "gateway_empty_text")):
                raise Unreadable(str(exc)) from exc
            raise
        if got.get("finish_reason") == "length":
            raise Unreadable(f"answer_cut_at_max_tokens:{options['max_tokens']}")
        return Reply(str(got.get("text") or ""), str(got.get("model") or "unknown"), int(got.get("latency_ms") or 0))

    async def day_piece(state: dict) -> list[Turn]:
        """Empty when the messages are gone since the night began."""
        return next(iter(pieces(await deps.turns(state["turn_ids"]))[0][len(state["looks"]):]), [])

    async def look_op(state: dict) -> dict:
        world, part, at = await deps.world(state["seen_through_seq"]), await day_piece(state), datetime.fromisoformat(state["at"])
        states = with_titles(fold(world.moves, at, world.threads), world.moves)
        if not part:
            return {"looks": [*state["looks"], _look_state(Looked(refused=[DroppedV1(reason="piece_not_read:messages_gone")]))]}

        def work(ask: Callable) -> Looked:
            out = Looked()
            look_at(part, states, ask, at, out)
            return out

        looked = await with_one_call(work, lambda p, o: call(state, p, o, LOOK_PURPOSE))
        return {"looks": [*state["looks"], _look_state(looked)]}

    async def look_given_up(state: dict, error: str) -> dict:
        part = await day_piece(state)
        return {"looks": [*state["looks"], _look_state(Looked(turns_skipped=len(part), refused=[DroppedV1(reason=f"piece_not_read:{error}"[:300])]))]}

    async def seen(state: dict) -> World:
        """The tables as they were, with what the second look added."""
        world = await deps.world(state["seen_through_seq"])
        threads, moves = added(state)
        known_threads, known = {t.thread_id for t in world.threads}, {m.move_id for m in world.moves}
        return World([*world.threads, *(t for t in threads if t.thread_id not in known_threads)], [*world.moves, *(m for m in moves if m.move_id not in known)], world.tellings)

    async def choose(state: ThreadNightState) -> dict:
        brief, world, at = brief_of(state), await seen(dict(state)), datetime.fromisoformat(state["at"])
        start, end = day_bounds(brief.day)
        todo = due(fold(world.moves, at, world.threads), world.moves, world.tellings, start, end, refused_before=await deps.refused_before(brief.day))
        return {"queue": [{"thread_id": str(d.thread_id), "why_now": d.why_now} for d in todo[:MAX_TOLD]], "waiting": max(0, len(todo) - MAX_TOLD), "chosen": True, "tries": 0}

    async def tell_op(state: dict) -> dict:
        item, world, at = state["queue"][len(state["told"])], await seen(state), datetime.fromisoformat(state["at"])
        thread = fold(world.moves, at, world.threads).get(UUID(item["thread_id"]))
        turns = await deps.turns(sorted({m.turn_id for m in thread.moves if m.turn_id})) if thread is not None else []
        if not turns:      # never told from nothing
            return {"told": [*state["told"], {"thread_id": item["thread_id"], "telling": None, "refused": "no_messages", "latency_ms": 0}]}
        people = await deps.people()
        got = await with_one_call(
            lambda ask: tell(thread, turns, corrections_of(thread, world.moves), tellings_of(thread, world.tellings), ask, people=people, run_id=state["run_id"],
                             cuts=cut_pairs(world.moves), why_now=item["why_now"], now=lambda: at),
            lambda p, o: call(state, p, o, TELL_PURPOSE))
        return {"told": [*state["told"], {
            "thread_id": item["thread_id"], "telling": got.telling.model_dump(mode="json") if got.telling else None, "owed": got.owed.model_dump(mode="json") if got.owed else None,
            "refused": got.refused, "dropped": _rows(got.dropped), "model": got.model, "latency_ms": got.latency_ms}]}

    async def tell_given_up(state: dict, error: str) -> dict:
        return {"told": [*state["told"], {"thread_id": state["queue"][len(state["told"])]["thread_id"], "telling": None, "refused": f"not_read:{error}"[:300], "latency_ms": 0}]}

    def ended(why: str) -> dict:
        """No call was made: the night was late, or never got a seat."""
        return {"late": why.startswith("not_started_by"), "status": "running" if why.startswith("not_started_by") else "failed", "last_error": why}

    async def seat_wait(state: ThreadNightState) -> dict:
        state = dict(state)
        if why := time_is_up(state, admission.now()):
            released = await admission.release(state, "out_of_time") if state.get("lease") is not None or state.get("hold") is not None else {}
            return {**released, "lease": None, "hold": None, **({"status": "running", "last_error": why} if state.get("work_started_at") else ended(why))}
        return await resource_wait(state)

    def after_seat(state: dict) -> str:
        if not state.get("lease") and (state.get("late") or time_is_up(state, admission.now())):
            return end(state)
        got = after_wait(state)
        return end(state) if got == "failed" else got

    def end(state: dict) -> str:
        """What is due is counted before the row is written, so a night that stopped early never reads as "nothing waiting"."""
        return "save" if state.get("chosen") else "choose"

    async def chat_is_open(state: dict) -> bool:
        try:
            return await deps.chat_live()
        except Exception as exc:  # noqa: BLE001 -- not known: the night goes on, as it did before it looked
            logger.warning("thread_night_chat_unread run=%s error=%s", state["run_id"], type(exc).__name__)
            return False

    def step(op: Callable[[dict], Awaitable[dict]], give_up: Callable[[dict, str], Awaitable[dict]]):
        async def node(state: ThreadNightState) -> dict:
            state = dict(state)
            brief, now = brief_of(state), admission.now()
            if not state.get("work_started_at") and (why := time_is_up(state, now)):
                return ended(why)
            if await chat_is_open(state):
                released = await admission.release(state, "gave_way_to_chat")
                return {**released, "status": "retrying", "retry_node": None, "gave_way_since": now.isoformat(), "retry_at": (now + GIVE_WAY).isoformat()}
            begun = {"work_started_at": state.get("work_started_at") or now.isoformat()}
            try:
                result = await admission.execute({**state, "node_timeout_sec": brief.timeout_sec + CALL_MARGIN_SEC}, op)
                return {**result, **begun, "calls": int(state.get("calls") or 0) + 1, "tries": 0, "status": "running", "last_error": None}
            except WorkflowDeadline:
                released = await admission.release(state, "workflow_deadline")
                return {**released, **begun, "status": "failed", "last_error": "workflow_deadline"}
            except RunControlPending:
                raise
            except HoldRecalled:
                return {"status": "waiting_resource", "lease": None, "hold": None}
            except HoldLost as exc:
                return await taken_back(admission, state, exc.release_reason, f"{type(exc).__name__}: {exc}", {"status": "waiting_resource"})
            except Exception as exc:  # noqa: BLE001 -- a real try of one call failed
                parked = await listener_wait(admission, state, exc, waiting={"status": "retrying", "retry_node": None})
                if parked is not None:
                    return parked
                replay = await replay_if_requeued(admission, state, {"status": "waiting_resource"})
                if replay is not None:
                    return replay
                tries, error = int(state.get("tries") or 0) + 1, f"{type(exc).__name__}: {exc}"[:200]
                logger.warning("thread_night_call_failed run=%s try=%s error=%s", state["run_id"], tries, type(exc).__name__)
                if tries >= TRIES:
                    return {**await give_up(state, error), **begun, "tries": 0, "status": "running", "last_error": error}
                released = await admission.release(state, "attempt_failed", keep_requeued=True)
                delay = min(admission.retry_max_seconds, admission.retry_base_seconds * 2 ** (tries - 1))
                return {**released, **begun, "status": "retrying", "tries": tries, "attempt": int(state.get("attempt") or 0) + 1, "last_error": error, "retry_node": None,
                        "retry_at": (admission.now() + timedelta(seconds=delay)).isoformat()}
        return node

    async def retry_wait(state: ThreadNightState) -> dict:
        from langgraph.types import interrupt

        if admission.now() < datetime.fromisoformat(state["retry_at"]):
            interrupt({"reason": "retrying", "until": state["retry_at"]})
        now = admission.now()
        if time_is_up(state, now) is None and await chat_is_open(dict(state)):      # after a failed call too: no seat is asked for while a turn goes on
            return {"status": "retrying", "gave_way_since": state.get("gave_way_since") or now.isoformat(), "retry_at": (now + GIVE_WAY).isoformat()}
        return {"status": "waiting_resource"}

    def back(state: dict) -> dict:
        """It has a seat again, or it ends. The wait to get the seat back is part of what was given away."""
        since = state.get("gave_way_since")
        away = (admission.now() - datetime.fromisoformat(since)).total_seconds() if since and state.get("work_started_at") else 0.0
        return {"gave_way_since": None, "gave_way_sec": float(state.get("gave_way_sec") or 0) + away}

    def out_of_time(state: dict) -> bool:
        return bool(state.get("work_started_at")) and time_is_up(state, admission.now()) is not None

    def next_step(state: dict) -> str:
        if state.get("status") == "failed" or state.get("late"):
            return end(state)
        if state.get("status") == "waiting_resource":
            return "resource_request"
        if state.get("status") == "retrying":
            return "retry_wait"
        if not state.get("chosen"):
            return "look" if len(state["looks"]) < state["pieces"] and not out_of_time(state) else "choose"
        return "tell" if len(state["told"]) < len(state["queue"]) and not out_of_time(state) else "save"

    async def save(state: ThreadNightState) -> dict:
        state = dict(state)
        released = await admission.release(state, "save") if state.get("lease") is not None or state.get("hold") is not None else {}
        threads, moves = added(state)
        night = night_row(state, admission.now())
        saved = await deps.save(
            night=night, threads=threads, moves=moves, tellings=[ThreadTellingV1.model_validate(t["telling"]) for t in state["told"] if t.get("telling")],
            owed=[ThreadMoveV1.model_validate(t["owed"]) for t in state["told"] if t.get("owed")], seen_through_seq=state["seen_through_seq"])
        return {**released, **back(state), "saved": saved}

    async def finish(state: ThreadNightState) -> dict:
        outcome = (state.get("saved") or {}).get("outcome")
        if outcome in ("failed", "not_run"):       # the run shows red too, and the clock may try the day again
            return {"status": "failed", "last_error": state.get("last_error") or f"night_{outcome}"}
        return {"status": "completed"}

    async def failed(state: ThreadNightState) -> dict:
        """The end of a night that failed. The runtime writes here too, when it has to end a run itself; the clock then leaves the day's row."""
        released = await admission.release(dict(state), "failed") if state.get("lease") is not None or state.get("hold") is not None else {}
        return {**released, "status": "failed"}

    g = StateGraph(ThreadNightState)
    for name, node in {"load": load, "resource_request": resource_request, "resource_wait": seat_wait, "look": step(look_op, look_given_up), "choose": choose,
                       "tell": step(tell_op, tell_given_up), "retry_wait": retry_wait, "save": save, "finish": finish, "failed": failed}.items():
        g.add_node(name, node)
    # "ready" holds no work: from a seat just granted, the state says what is next.
    g.add_node("ready", lambda state: {"status": "running", **back(state)})
    steps = {n: n for n in ("look", "choose", "tell", "save", "resource_request", "retry_wait")}
    g.add_edge(START, "load")
    g.add_conditional_edges("load", lambda s: "save" if s["chosen"] else "resource_request", {"save": "save", "resource_request": "resource_request"})
    ends = {"save": "save", "choose": "choose"}
    g.add_conditional_edges("resource_request", lambda s: end(s) if s.get("status") == "failed" else "resource_wait", {**ends, "resource_wait": "resource_wait"})
    g.add_conditional_edges("resource_wait", after_seat, {**ends, "granted": "ready", "request": "resource_request"})
    for name in ("ready", "look", "choose", "tell"):
        g.add_conditional_edges(name, next_step, steps)
    g.add_conditional_edges("retry_wait", lambda s: "retry_wait" if s.get("status") == "retrying" else "resource_request", {"retry_wait": "retry_wait", "resource_request": "resource_request"})
    g.add_edge("save", "finish")
    g.add_conditional_edges("finish", lambda s: "failed" if s.get("status") == "failed" else END, {"failed": "failed", END: END})
    g.add_edge("failed", END)
    return g.compile(checkpointer=checkpointer)

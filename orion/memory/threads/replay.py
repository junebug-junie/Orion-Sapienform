"""Run the keeper and the night over days that are past, in memory. Nothing live is read by it or changed by it.

``run_days`` is the whole loop with the model passed in. ``LeasedAsk`` is the model: a GPU pool seat taken as background work, one
at a time, that waits when the machines are hot or busy. ``totals`` is what may be printed: counts, times, model names.
"""

from __future__ import annotations

import contextlib
import json
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional, Sequence
from uuid import UUID, uuid5

from orion.memory.threads.checks import Person, Turn, Unreadable, cut_pairs
from orion.memory.threads.fold import RETURNS, ThreadState, fold, move_id_for
from orion.memory.threads.keeper import Ask, CallFailed, Embed, Kept, NotAsked, Reply, find_older, keep_turn, prompt_again, prompt_version, sha
from orion.memory.threads.night import LOOK_PROMPT, MAX_TOLD, Told, corrections_of, second_look, tell
from orion.memory.threads.source import day_bounds, local_day
from orion.schemas.chat_thread import ChatThreadV1, ThreadKeepV1, ThreadMoveV1, ThreadNightV1, ThreadTellingV1

TRIES = 3
CHAT_ENDS_AFTER = timedelta(hours=3)      # about when a chat closes today
_NS = UUID("0d5a5bd5-6c1b-4c0e-8a57-0f7c1d2b9e44")


@dataclass
class World:
    """What the tables would hold."""

    turns: dict[str, Turn] = field(default_factory=dict)
    threads: list[ChatThreadV1] = field(default_factory=list)
    moves: list[ThreadMoveV1] = field(default_factory=list)
    keeps: list[ThreadKeepV1] = field(default_factory=list)          # every try. The last one for a turn is its row
    tellings: dict[UUID, list[ThreadTellingV1]] = field(default_factory=dict)
    nights: list[ThreadNightV1] = field(default_factory=list)
    unanswered: int = 0
    relabelled: Counter = field(default_factory=Counter)
    refused_tellings: Counter = field(default_factory=Counter)
    tell_ms: list[int] = field(default_factory=list)
    prompts_rebuilt: int = 0
    waiting: list[UUID] = field(default_factory=list)                # to be told the next night
    raw: list[str] = field(default_factory=list)

    def add(self, moves: Iterable[ThreadMoveV1], threads: Iterable[ChatThreadV1] = ()) -> int:
        known, names, before = {m.move_id for m in self.moves}, {t.thread_id for t in self.threads}, len(self.moves)
        self.threads += [t for t in threads if t.thread_id not in names]
        for m in moves:
            if m.move_id not in known:
                known.add(m.move_id)
                self.moves.append(m.model_copy(update={"seq": len(self.moves) + 1}))
        return len(self.moves) - before

    def states(self, now: datetime) -> dict[UUID, ThreadState]:
        return fold(self.moves, now, self.threads)

    def rows(self) -> dict[str, ThreadKeepV1]:
        return {k.turn_id: k for k in self.keeps}

    def dump(self) -> str:
        def one(x: Any) -> Any:
            return x.model_dump(mode="json")

        return json.dumps({
            "turns": [{"turn_id": t.turn_id, "juniper": t.juniper, "orion": t.orion, "said_at": t.said_at.isoformat()} for t in self.turns.values()],
            "threads": [one(t) for t in self.threads], "moves": [one(m) for m in self.moves], "keeps": [one(k) for k in self.keeps],
            "tellings": {str(k): [one(t) for t in v] for k, v in self.tellings.items()}, "nights": [one(n) for n in self.nights], "unanswered": self.unanswered,
            "relabelled": self.relabelled, "refused_tellings": self.refused_tellings, "tell_ms": self.tell_ms, "prompts_rebuilt": self.prompts_rebuilt,
            "waiting": [str(t) for t in self.waiting], "raw": self.raw}, ensure_ascii=False)

    @classmethod
    def load(cls, text: str) -> "World":
        d = json.loads(text)
        return cls(
            turns={t["turn_id"]: Turn(t["turn_id"], t["juniper"], t["orion"], datetime.fromisoformat(t["said_at"])) for t in d["turns"]},
            threads=[ChatThreadV1.model_validate(t) for t in d["threads"]], moves=[ThreadMoveV1.model_validate(m) for m in d["moves"]],
            keeps=[ThreadKeepV1.model_validate(k) for k in d["keeps"]],
            tellings={UUID(k): [ThreadTellingV1.model_validate(t) for t in v] for k, v in d["tellings"].items()},
            nights=[ThreadNightV1.model_validate(n) for n in d["nights"]], unanswered=d["unanswered"], relabelled=Counter(d["relabelled"]),
            refused_tellings=Counter(d["refused_tellings"]), tell_ms=d["tell_ms"], prompts_rebuilt=d["prompts_rebuilt"], waiting=[UUID(t) for t in d.get("waiting", [])], raw=d["raw"])


def run_days(turns: Sequence[Turn], ask: Ask, *, people: Sequence[Person] = (), embed: Optional[Embed] = None, run_id: str = "replay",
             say: Callable[[str], None] = lambda s: None) -> World:
    """Every turn in the order it was said, and a night after each day that had one."""
    world = World()
    ordered = sorted(turns, key=lambda t: (t.said_at, t.turn_id))
    for day in sorted({local_day(t.said_at) for t in ordered}):
        today = [t for t in ordered if local_day(t.said_at) == day]
        for n, turn in enumerate(today, start=1):
            keep_one(world, turn, ask, embed)
            say(f"{day}: kept {n} of {len(today)}")
        night(world, day, today, ask, people, run_id)
        say(f"{day}: night done")
    return world


def keep_one(world: World, turn: Turn, ask: Ask, embed: Optional[Embed]) -> None:
    recent = [t for t in world.turns.values() if t.said_at <= turn.said_at]
    world.turns[turn.turn_id] = turn
    states = world.states(turn.said_at)
    gists = {i: told[-1].gist for i, told in world.tellings.items() if told}
    older = find_older(turn, [s for s in states.values() if s.standing in ("resting", "settled")], gists, embed)
    for attempt in range(1, TRIES + 1):
        got: Kept = keep_turn(turn, recent, states, older, ask, attempt=attempt, seen_through_seq=len(world.moves), now=lambda: turn.said_at)
        world.keeps.append(got.keep)
        if got.keep.outcome != "failed":
            break
    world.add(got.moves, got.threads)
    world.prompts_rebuilt += sha(prompt_again(got.keep, world.turns, world.moves, world.threads)) == got.keep.input_sha256


def night(world: World, day: date, today: Sequence[Turn], ask: Ask, people: Sequence[Person], run_id: str) -> None:
    at = day_bounds(day)[1] + timedelta(hours=1)      # 01:00, after the day is over
    looked = second_look(today, world.states(at), ask, now=lambda: at)
    added = [m for m in looked.moves if m.kind != "join" and not (m.kind == "doubts" and m.responds_to)]
    world.add(looked.moves, looked.threads)
    world.unanswered += looked.unanswered
    world.raw += looked.raw

    states = world.states(at)
    ids = {t.turn_id for t in today}
    touched = sorted((s for s in states.values() if s.standing != "not_kept" and any(m.turn_id in ids and m.kind in RETURNS for m in s.moves)),
                     key=lambda s: (s.came_back == 0, s.opened_at, str(s.thread_id)))
    waited = [s for s in states.values() if s.standing != "not_kept" and set(world.waiting) & {s.thread_id, *s.joined}]      # these go first
    touched = waited + [s for s in touched if s not in waited]
    world.waiting = [s.thread_id for s in touched[MAX_TOLD:]]
    not_read = 0
    told, refused, models = 0, list(looked.refused), list(looked.models)
    ms = sum(looked.latency_ms)
    for state in touched[:MAX_TOLD]:
        earlier = [t for i in (state.thread_id, *state.joined) for t in world.tellings.get(i, [])]
        got: Told = tell(state, list(world.turns.values()), corrections_of(state, world.moves), sorted(earlier, key=lambda t: t.created_at), ask, people=people,
                         run_id=run_id, cuts=cut_pairs(world.moves), now=lambda: at)
        world.relabelled.update(got.relabelled)
        world.tell_ms.append(got.latency_ms)
        ms += got.latency_ms
        refused += got.dropped
        if got.raw:
            world.raw.append(got.raw)
        if got.model:
            models.append(got.model)
        if got.telling is None:
            world.refused_tellings[str(got.refused)] += 1
            world.waiting.append(state.thread_id)
            not_read += str(got.refused).startswith("not_read")
            continue
        world.tellings.setdefault(state.thread_id, []).append(got.telling)
        world.add([got.owed] if got.owed else [])
        told += 1
    world.nights.append(ThreadNightV1(
        day=day, outcome="failed" if today and not looked.turns_read else "partly_read" if looked.turns_skipped or not_read else "done", turns_read=looked.turns_read,
        turns_skipped=looked.turns_skipped, moves_added=len(added), joins=looked.joins, joins_doubted=looked.doubted, told=told,
        waiting=max(0, len(touched) - MAX_TOLD), untold=min(len(touched), MAX_TOLD) - told, checked=looked.checked, refused=refused, model=models[0] if models else None,
        prompt_version=prompt_version(LOOK_PROMPT), latency_ms=ms, finished_at=at))


# --- the simplest rule, to compare with --------------------------------------------------------


def one_chat_one_thread(turns: Sequence[Turn], ask: Ask, *, people: Sequence[Person] = ()) -> World:
    """A chat ends after three quiet hours, and each chat is one thread. Told by the same model, with the same checks."""
    world = World(turns={t.turn_id: t for t in turns})
    last: Optional[Turn] = None
    thread: Optional[ChatThreadV1] = None
    moves: list[ThreadMoveV1] = []
    for t in sorted(turns, key=lambda t: (t.said_at, t.turn_id)):
        if thread is None or t.said_at - last.said_at >= CHAT_ENDS_AFTER:
            words = " ".join((t.juniper or t.orion).split()[:6])
            thread = ChatThreadV1(thread_id=uuid5(_NS, t.turn_id), title=words[:60], opened_turn=t.turn_id, created_at=t.said_at)
            world.threads.append(thread)
        for side in ("juniper", "orion"):
            quote = t.half(side).strip()[:200].strip()
            if quote:
                moves.append(ThreadMoveV1(move_id=move_id_for(t.turn_id, side, "adds", quote, thread.thread_id), thread_id=thread.thread_id, kind="adds", turn_id=t.turn_id,
                                          side=side, quote=quote, made_by="code", said_at=t.said_at, created_at=t.said_at))
        last = t
    world.add(moves)
    if last is None:
        return world
    at = day_bounds(local_day(last.said_at))[1] + timedelta(hours=1)
    for state in list(world.states(at).values())[:MAX_TOLD]:
        got = tell(state, turns, [], [], ask, people=people, now=lambda: at)
        world.tell_ms.append(got.latency_ms)
        if got.telling:
            world.tellings[state.thread_id] = [got.telling]
        else:
            world.refused_tellings[str(got.refused)] += 1
    return world


# --- totals. Counts, times and names of models only --------------------------------------------


def _times(ms: Sequence[int]) -> dict[str, float]:
    if not ms:
        return {}
    ordered = sorted(ms)
    return {"median_s": round(statistics.median(ordered) / 1000, 1), "p95_s": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))] / 1000, 1),
            "longest_s": round(ordered[-1] / 1000, 1)}


def _reason(text: str) -> str:
    return text.split(":")[0]


def totals(world: World) -> dict[str, Any]:
    rows = world.rows()
    now = max((n.finished_at for n in world.nights), default=datetime.now(timezone.utc))
    states = world.states(now)
    answers = [c.belongs for n in world.nights for c in n.checked]
    return {
        "turns": len(world.turns), "turns_by_outcome": dict(Counter(k.outcome for k in rows.values())), "keeper_calls": len(world.keeps),
        "keeper_times": _times([k.latency_ms for k in world.keeps if k.latency_ms]),
        "moves": len(world.moves), "moves_by_kind": dict(Counter(m.kind for m in world.moves)), "moves_by_maker": dict(Counter(m.made_by for m in world.moves)),
        "keeper_dropped": dict(Counter(_reason(d.reason) for k in world.keeps for d in k.dropped)),
        "left_out": {"open": sum(len(k.left_out.open_threads) for k in rows.values()), "older": sum(len(k.left_out.older_threads) for k in rows.values())},
        "threads": len(states), "threads_by_standing": dict(Counter(s.standing for s in states.values())), "in_doubt": sum(s.in_doubt for s in states.values()),
        "messages_on_two_or_more_threads": sum(len({s.thread_id for s in states.values() if any(m.turn_id == t for m in s.moves)}) > 1 for t in world.turns),
        "nights": [{"outcome": n.outcome, "read": n.turns_read, "skipped": n.turns_skipped, "added": n.moves_added, "joins": n.joins, "doubted": n.joins_doubted,
                    "told": n.told, "waiting": n.waiting, "untold": n.untold, "seconds": round(n.latency_ms / 1000, 1)} for n in world.nights],
        "night_checks": {"yes": answers.count(True), "no": answers.count(False), "not_answered": world.unanswered},
        "night_refused": dict(Counter(_reason(d.reason) for n in world.nights for d in n.refused)), "tellings": sum(len(v) for v in world.tellings.values()),
        "tellings_refused": dict(world.refused_tellings), "sentences_made_orions_reading": dict(world.relabelled), "tell_times": _times([x for x in world.tell_ms if x]),
        "prompts_rebuilt_from_ids": world.prompts_rebuilt,
        "models": dict(Counter(k.model for k in world.keeps if k.model) + Counter(t.model for v in world.tellings.values() for t in v if t.model)),
    }


# --- the model ---------------------------------------------------------------------------------


class GaveUp(RuntimeError):
    """No seat within the time allowed."""


class LeasedAsk:
    """``ask`` over the GPU pool. It holds at most one seat, taken when first needed, and gives it back with ``release``. When the pool
    refuses or takes the seat back it waits and asks again, until ``wait_sec`` of waiting is used up."""

    def __init__(self, lane: str, *, wait_sec: float = 7200.0, holder: str = "operator:chat-threads-replay", say: Callable[[str], None] = lambda s: None,
                 open_lane: Any = None, sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.lane_name, self.wait_sec, self.holder, self.say, self.sleep, self.clock = lane, wait_sec, holder, say, sleep, clock
        self._open, self._stack, self._lane = open_lane, None, None
        self.waited = 0.0
        self.calls: Counter = Counter()
        self.models: Counter = Counter()
        self.seats: list[dict[str, Any]] = []

    def _seat(self) -> Any:
        from orion.evals.leased_llm import LaneUnavailable, operator_lane_sync

        while self._lane is None:
            left = self.wait_sec - self.waited
            if left <= 0:
                raise GaveUp(f"no seat on {self.lane_name} after waiting {self.waited / 60:.0f} minutes")
            began, stack = self.clock(), contextlib.ExitStack()
            try:
                self._lane = stack.enter_context((self._open or operator_lane_sync)(self.lane_name, holder=self.holder, queue_wait_sec=max(30.0, left)))
                self._stack = stack
            except LaneUnavailable as exc:
                self.calls["seat_refused"] += 1
                self.say(f"no seat yet: {exc}")
                self.sleep(60.0)
            self.waited += self.clock() - began
        return self._lane

    def _note_seat(self, lane: Any) -> None:
        grant = lane.lease.grant
        seat = {"lane": lane.lane, "route": lane.route, "role": grant.role, "profile": grant.profile_name}
        if seat not in self.seats:
            self.seats.append(seat)

    def release(self) -> None:
        if self._stack is not None:
            stack, self._stack, self._lane = self._stack, None, None
            stack.close()

    def __enter__(self) -> "LeasedAsk":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.release()

    def __call__(self, prompt: str, options: dict) -> Reply:
        from orion.evals.leased_llm import LaneCallError, LaneRecalled

        body = {"messages": [{"role": "user", "content": prompt}], "temperature": options["temperature"], "max_tokens": options["max_tokens"],
                "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}}
        while True:
            lane = self._seat()
            self._note_seat(lane)
            began = self.clock()
            try:
                self.calls["asked"] += 1
                got = lane.chat(body, timeout_sec=options["timeout_sec"])
            except LaneRecalled:
                self.calls["seat_taken_back"] += 1
                self.release()
                self.sleep(15.0)      # somebody live wants it
                self.waited += 15.0
                continue
            except LaneCallError as exc:
                text = f"{exc} {exc.body}"       # it can quote the prompt, so only our own words leave here
                gone = exc.status is None and "Timeout" not in str(exc)      # the gateway itself is away, a restart for example: no model was asked
                if exc.status == 503 or gone:
                    self.calls["gateway_away" if gone else "refused"] += 1
                    self.release()
                    if self.waited >= self.wait_sec:
                        raise GaveUp("the gateway kept refusing") from None
                    self.sleep(60.0)
                    self.waited += 60.0
                    continue
                if "finish_reason=length" in text:
                    self.calls["cut_off"] += 1
                    raise _took(Unreadable("cut_off"), self.clock() - began) from None
                why = "timeout" if "Timeout" in str(exc) else f"http_{exc.status}"
                self.calls[why] += 1
                raise _took(CallFailed(why), self.clock() - began) from None
            choice, used = (got.get("choices") or [{}])[0], got.get("usage") or {}
            text, model = str((choice.get("message") or {}).get("content") or ""), str(got.get("model") or "")
            self.models[model] += 1
            if choice.get("finish_reason") == "length":
                self.calls["cut_off"] += 1
                raise _took(Unreadable("cut_off", text, model), self.clock() - began)
            return Reply(text, model, int((self.clock() - began) * 1000), int(used.get("prompt_tokens") or 0), int(used.get("completion_tokens") or 0))


def _took(exc: Exception, seconds: float) -> Exception:
    exc.latency_ms = int(seconds * 1000)
    return exc


class HostEmbed:
    """The embedding server that recall uses, on this host. It only computes. When it does not answer the search goes by words only,
    and ``missed`` counts how often."""

    def __init__(self, url: str = "http://127.0.0.1:8320/embedding", post: Any = None):
        import httpx

        self.url, self.post, self.known, self.asked, self.missed = url, post or httpx.post, {}, 0, 0

    def __call__(self, text: str) -> Optional[list[float]]:
        if not text.strip():
            return None
        if text not in self.known:
            self.asked += 1
            try:
                reply = self.post(self.url, json={"doc_id": "chat-threads-replay", "text": text}, timeout=20.0)
                reply.raise_for_status()
                self.known[text] = [float(x) for x in reply.json()["embedding"]]
            except Exception:      # any failure at all is "by words only", never a lost run
                self.missed += 1
                return None
        return self.known[text]

    def report(self) -> dict[str, int]:
        return {"asked": self.asked, "not_answered": self.missed}


__all__ = ["GaveUp", "LeasedAsk", "NotAsked", "World", "HostEmbed", "one_chat_one_thread", "run_days", "totals"]

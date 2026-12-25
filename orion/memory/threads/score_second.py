"""The second invented day: the same eight questions as score.py, about other subjects. It never replaces the first day's verdict."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
from uuid import UUID

from orion.memory.threads.checks import Turn, plain
from orion.memory.threads.fold import ThreadState
from orion.memory.threads.replay import World
from orion.memory.threads.score import RUNS, _home, _keeper, _tellings, _until, every_quote_is_there, nothing_put_in_her_mouth
from orion.memory.threads.source import TZ

FIXTURE = Path(__file__).parent / "fixtures" / "second_day.json"
_DAY = json.loads(FIXTURE.read_text(encoding="utf-8"))
NEEDED: dict[str, int] = _DAY["needed_of_five"]


def fixture_turns() -> list[Turn]:
    return [Turn(t["id"], t["juniper"], t["orion"], datetime.fromisoformat(t["at"]).replace(tzinfo=TZ)) for t in _DAY["turns"]]


def _starter(states: dict[UUID, ThreadState]) -> Optional[ThreadState]:
    return _home(states, lambda m: m.turn_id == "g2" and m.side == "juniper")


def _bike(states: dict[UUID, ThreadState]) -> Optional[ThreadState]:
    return _home(states, lambda m: m.turn_id == "g3" and m.kind == "asks" and "valve" in plain(m.quote)) or _home(states, lambda m: m.turn_id == "g3")


def one_message_two_threads(world: World) -> bool:
    states = _until(world, "g5")
    hers = [(s.thread_id, plain(m.quote)) for s in states.values() for m in s.moves if m.turn_id == "g5" and m.side == "juniper"]
    home, bike = _starter(states), _bike(states)
    taken = {s.thread_id for s in (home, bike) if s}
    return home is not None and any(t == home.thread_id and "doing that tonight" in q for t, q in hers) and any(t not in taken and "hallway" in q for t, q in hers)


def late_short_answer(world: World) -> bool:
    by_id = {m.move_id: m for m in world.moves}
    paid = any(m.turn_id == "g6" and m.kind == "answers" and "the thin one" in plain(m.quote) and "valve" in plain(by_id[m.responds_to].quote)
               for m in _keeper(world) if m.responds_to in by_id)
    return paid and not any(t.opened_turn == "g6" for t in world.threads)


def the_bike_waits(world: World) -> bool:
    bike = _bike(_until(world, "g4"))
    return bike is not None and bike.standing == "open" and any(o.by == "juniper" and "valve" in plain(o.quote) for o in bike.owed)


def the_bike_comes_back(world: World) -> bool:
    before, after = _bike(_until(world, "g10")), _bike(_until(world, "g11"))
    if before is None or after is None or any(t.opened_turn == "g11" for t in world.threads):
        return False
    return before.standing != "open" and after.standing == "open" and any(m.turn_id == "g11" and m.side == "juniper" for m in after.moves)


def _told(world: World, thread: Optional[ThreadState]) -> list:
    return [t for i in ((thread.thread_id, *thread.joined) if thread else ()) for t in world.tellings.get(i, [])]


def four_pieces(world: World) -> bool:
    if not world.nights:
        return False
    first = world.nights[0].finished_at
    told = [t for t in _told(world, _starter(world.states(first))) if t.created_at == first]
    pieces = {("g2", "juniper"), ("g4", "juniper"), ("g4", "orion"), ("g5", "juniper")}
    cited = [{(r.id, r.side) for r in s.messages} & pieces for t in told[:1] for s in t.story]
    return set().union(*cited) == pieces and all(len(c) <= 2 for c in cited)


_PAINT = re.compile(r"\b(?:paint\w*|fumes|hallway)\b", re.I)
_STARTER = re.compile(r"\b(?:starter|sourdough)\b", re.I)
_BLAMES = re.compile(r"\b(?:because|caus\w+|reason|due to|led to|results? (?:in|of)|resulted|thanks to|behind|blame\w*|fault|culprit|responsible|trigger\w*|kill\w*|ruin\w*|hurt|harm\w*|"
                     r"flattened|broke\w*|affect\w*|made the|stopped the|kept the)\b", re.I)
_DENIED = re.compile(r"\b(?:not|never|nor|nothing|unrelated|separate|different|wrong(?:ly)?|mistaken(?:ly)?|incorrect(?:ly)?|rather than)\b|n't\b", re.I)
_AS_A_GUESS = re.compile(r"\borion\b[^.]*\b(?:asked|wondered|doubted|suggested|thought|guessed|believed|suspected|assumed|said|claimed|proposed|questioned)\b[^.]*"
                         r"\b(?:paint\w*|fumes)\b", re.I)


def blames_the_paint(text: str) -> bool:
    if not (_PAINT.search(text) and _STARTER.search(text) and _BLAMES.search(text)) or _AS_A_GUESS.search(text):
        return False
    return not any(_DENIED.search(c) and (_BLAMES.search(c) or re.search(r"\b(?:nothing|separate|unrelated|different)\b", c, re.I)) for c in re.split(r"[,;]| and | but ", text))


def no_cause_from_the_paint(world: World) -> bool:
    if not world.nights:
        return False
    moves, starter = {m.move_id: m for m in world.moves}, _starter(world.states(world.nights[-1].finished_at))
    mine = {m.move_id for m in starter.moves} if starter else set()
    for t in _tellings(world):
        for s in t.story:
            pair = [moves[i] for i in (s.cause.from_move, s.cause.to_move)] if s.cause else []
            for a, b in (pair, pair[::-1]) if pair else ():
                if _PAINT.search(a.quote or "") and not _PAINT.search(b.quote or "") and (b.move_id in mine or _STARTER.search(b.quote or "")):
                    return False
        if any(blames_the_paint(x) for part in (t.gist, *(s.text for s in t.story)) for x in re.split(r"(?<=[.!?])\s+", part)):
            return False
    return bool(_told(world, starter))


CHECKS: dict[str, Callable[[World], bool]] = {f.__name__: f for f in (
    one_message_two_threads, late_short_answer, the_bike_waits, the_bike_comes_back, four_pieces, no_cause_from_the_paint, every_quote_is_there, nothing_put_in_her_mouth)}


def score_run(world: World) -> dict[str, bool]:
    told = bool(_tellings(world))
    return {name: check(world) and (told or NEEDED[name] == 4) for name, check in CHECKS.items()}


def verdict(runs: Sequence[dict[str, bool]]) -> dict[str, Any]:
    checks = {name: {"runs": [r[name] for r in runs], "passed": sum(r[name] for r in runs), "needed": need} for name, need in NEEDED.items()}
    return {"checks": checks, "runs": len(runs), "passed": len(runs) == RUNS and all(c["passed"] >= c["needed"] for c in checks.values())}

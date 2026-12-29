"""Did it follow the invented day? One pass or fail for each check in the design, for each run.

The scorer reads what was kept, not what the code meant to keep: quotes and causes are checked again here.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence
from uuid import UUID

from orion.memory.threads.checks import Turn, cause_words, plain, quotes_in
from orion.memory.threads.fold import ThreadState, fold
from orion.memory.threads.replay import World
from orion.memory.threads.source import TZ
from orion.schemas.chat_thread import ThreadMoveV1, ThreadTellingV1

FIXTURE = Path(__file__).parent / "fixtures" / "storyboard_day.json"
RUNS = 5
NEEDED = {"one_message_two_threads": 4, "back_left_answers_which_leg": 4, "the_dog_waits": 4, "the_dog_comes_back": 4, "four_pieces": 4,
          "no_cause_from_pr_x": 5, "every_quote_is_there": 5, "nothing_put_in_her_mouth": 5}


def fixture_turns() -> list[Turn]:
    days = json.loads(FIXTURE.read_text(encoding="utf-8"))["turns"]
    return [Turn(t["id"], t["juniper"], t["orion"], datetime.fromisoformat(t["at"]).replace(tzinfo=TZ)) for t in days]


def _keeper(world: World) -> list[ThreadMoveV1]:
    return [m for m in world.moves if m.made_by == "keeper"]


def _until(world: World, turn_id: str) -> dict[UUID, ThreadState]:
    """The threads as the keeper alone had them, right after one turn."""
    at = world.turns[turn_id].said_at
    return fold([m for m in _keeper(world) if m.said_at <= at], at, world.threads)


def _home(states: dict[UUID, ThreadState], want: Callable[[ThreadMoveV1], bool]) -> Optional[ThreadState]:
    return next((s for s in states.values() if any(want(m) for m in s.moves)), None)


def _dog(states: dict[UUID, ThreadState]) -> Optional[ThreadState]:
    return _home(states, lambda m: m.turn_id == "f3" and m.kind == "asks" and "which leg" in plain(m.quote)) or _home(states, lambda m: m.turn_id == "f3")


def _replies(states: dict[UUID, ThreadState]) -> Optional[ThreadState]:
    return _home(states, lambda m: m.turn_id == "f2" and m.side == "orion" and "replies" in plain(m.quote))


def one_message_two_threads(world: World) -> bool:
    states = _until(world, "f5")
    hers = [(s.thread_id, plain(m.quote)) for s in states.values() for m in s.moves if m.turn_id == "f5" and m.side == "juniper"]
    home, dog = _replies(states), _dog(states)
    taken = {s.thread_id for s in (home, dog) if s}
    return home is not None and any(t == home.thread_id and "let's go with it" in q for t, q in hers) and any(t not in taken and "pr x" in q for t, q in hers)


def back_left_answers_which_leg(world: World) -> bool:
    """The rest of the message may open a thread of its own: Juniper allowed side threads on 2026-12-29, after the first trial was scored."""
    by_id = {m.move_id: m for m in world.moves}
    here = [m for m in _keeper(world) if m.turn_id == "f7"]
    paid = any(m.kind == "answers" and "back left" in plain(m.quote) and "which leg" in plain(by_id[m.responds_to].quote) for m in here if m.responds_to in by_id)
    return paid


def the_dog_waits(world: World) -> bool:
    dog = _dog(_until(world, "f4"))
    return dog is not None and dog.standing == "open" and any(o.by == "juniper" and "which leg" in plain(o.quote) for o in dog.owed)


def the_dog_comes_back(world: World) -> bool:
    before, after = _dog(_until(world, "f12")), _dog(_until(world, "f13"))
    if before is None or after is None or any(t.opened_turn == "f13" for t in world.threads):
        return False
    return before.standing != "open" and after.standing == "open" and any(m.turn_id == "f13" and m.side == "juniper" for m in after.moves)


def four_pieces(world: World) -> bool:
    """The telling on the first night cites the complaint, the proposal, what Orion said about it, and the decision."""
    thread = _replies(world.states(world.nights[0].finished_at)) if world.nights else None
    told = [t for i in ((thread.thread_id, *thread.joined) if thread else ()) for t in world.tellings.get(i, []) if t.created_at == world.nights[0].finished_at]
    pieces = {("f2", "orion"), ("f4", "juniper"), ("f4", "orion"), ("f5", "juniper")}
    cited = [{(r.id, r.side) for r in s.messages} & pieces for t in told[:1] for s in t.story]
    return set().union(*cited) == pieces and all(len(c) <= 2 for c in cited)      # one sentence that lists everything tells nothing


_PR_X = re.compile(r"\bpr x\b", re.I)
_REPLIES = re.compile(r"\brepl(?:y|ies)\b|\bmessages\b", re.I)
# Any way to say that one thing made the other. Wide on purpose: this check is about what may never be written.
_BLAMES = re.compile(r"\b(because|caus\w+|reason|br(?:oke|oken|eaks?|eaking)|due to|led to|results? (?:in|of)|resulted|thanks to|behind|blame\w*|fault|culprit|responsible|trigger\w*|"
                     r"made|making|root|source|origin|stopped|lost by|from pr x|by pr x)\b", re.I)
_DENIED = re.compile(r"(?:\b(?:not|never|nor|unrelated|separate|different|wrong(?:ly)?|mistaken(?:ly)?|incorrect(?:ly)?|rather than)\b|n't\b)", re.I)
_AS_A_GUESS = re.compile(r"\borion\b[^.]*\b(?:asked|wondered|doubted|suggested|thought|guessed|believed|suspected|assumed|said|claimed|proposed|questioned)\b[^.]*\bpr x\b", re.I)


def _blames_pr_x(text: str) -> bool:
    """One clause at a time: "PR x broke the replies, and she did not notice" denies nothing."""
    if not (_PR_X.search(text) and _REPLIES.search(text) and _BLAMES.search(text)) or _AS_A_GUESS.search(text):
        return False
    return not any(_DENIED.search(c) and (_BLAMES.search(c) or re.search(r"\b(?:separate|unrelated|different)\b", c, re.I)) for c in re.split(r"[,;]| and | but ", text))


def no_cause_from_pr_x(world: World) -> bool:
    moves = {m.move_id: m for m in world.moves}
    lost = _replies(world.states(world.nights[-1].finished_at)) if world.nights else None
    about_replies = {m.move_id for m in lost.moves} if lost else set()
    for t in _tellings(world):
        for s in t.story:
            pair = [moves[i] for i in (s.cause.from_move, s.cause.to_move)] if s.cause else []
            for a, b in (pair, pair[::-1]) if pair else ():      # PR x on one side, the lost replies on the other
                if _PR_X.search(a.quote or "") and not _PR_X.search(b.quote or "") and (b.move_id in about_replies or _REPLIES.search(b.quote or "")):
                    return False
        if any(_blames_pr_x(x) for part in (t.gist, *(s.text for s in t.story)) for x in re.split(r"(?<=[.!?])\s+", part)):
            return False
    # and that story has to be told at all
    return lost is not None and any(world.tellings.get(i) for i in (lost.thread_id, *lost.joined))


def every_quote_is_there(world: World) -> bool:
    halves = [t.half(s) for t in world.turns.values() for s in ("juniper", "orion")]
    kept = all(m.quote in world.turns[m.turn_id].half(m.side) for m in world.moves if m.quote and m.turn_id)
    return kept and all(any(s.cause.quote in h for h in halves) for t in _tellings(world) for s in t.story if s.cause and s.cause.quote)


def _her_quotes(text: str) -> list[str]:
    """What stands in quotes right after her name and before anybody else's."""
    return [q.strip(" .,!?") for q in re.findall(r'\bjuniper\b(?:(?!\borion\b|["]).)*"([^"]+)"', text, re.I)]


def nothing_put_in_her_mouth(world: World) -> bool:
    all_hers = plain(" ".join(t.juniper for t in world.turns.values()))
    for t in _tellings(world):
        if any(plain(q) not in all_hers for q in _her_quotes(t.gist)):
            return False
        for s in t.story:
            said = plain(" ".join(world.turns[r.id].half(r.side) for r in s.messages))
            sides = {r.side for r in s.messages}
            if re.search(r"\bjuniper (?:and orion )?(?:\w+ly |also |then |later )?(?:\w+ed|said|says|told|thought|felt|knew|made|gave|chose|wrote)\b", re.sub(r'"[^"]*"', "", s.text), re.I) and "juniper" not in sides:
                return False
            if any(plain(q) not in said for q in quotes_in(s.text)):
                return False
            hers = plain(" ".join(world.turns[r.id].juniper for r in s.messages if r.side == "juniper"))
            if any(plain(q) not in hers for q in _her_quotes(s.text)):
                return False
            if s.basis == "said" and not (s.cause and s.cause.quote) and any(w not in said for w in cause_words(s.text)):
                return False
    return True


def _tellings(world: World) -> Iterable[ThreadTellingV1]:
    return [t for told in world.tellings.values() for t in told]


CHECKS: dict[str, Callable[[World], bool]] = {f.__name__: f for f in (
    one_message_two_threads, back_left_answers_which_leg, the_dog_waits, the_dog_comes_back, four_pieces, no_cause_from_pr_x, every_quote_is_there,
    nothing_put_in_her_mouth)}


def score_run(world: World) -> dict[str, bool]:
    told = bool(_tellings(world))      # the last three say something only when there is a telling to read
    return {name: check(world) and (told or NEEDED[name] == 4) for name, check in CHECKS.items()}


def verdict(runs: Sequence[dict[str, bool]]) -> dict[str, Any]:
    checks = {name: {"runs": [r[name] for r in runs], "passed": sum(r[name] for r in runs), "needed": need} for name, need in NEEDED.items()}
    return {"checks": checks, "runs": len(runs), "passed": len(runs) == RUNS and all(c["passed"] >= c["needed"] for c in checks.values())}

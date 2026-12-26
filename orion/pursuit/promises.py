"""What Orion promised in the turns of a pursuit and is still owed, for its trail.

A promise made in such a turn opens no concern of Prime (orion/prime/handback.py), or the work would go on outside the pursuit's budget. So
the trail shows it, also after a stop. Nothing here keeps a promise, reminds of one, or judges one.

Pure. The promises are the turn's own stored list (``harness_turn_trace.run_artifact.reflection.promises_made``, exact quotes of the reply).
One leaves the list when its act says it was kept (orion/grammar/promise_acts.py), or when a later step of the pursuit names it. Only a
promise Juniper read has an act, so for a turn that started by itself the step is the only way.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from pydantic import ValidationError

from orion.grammar.promise_acts import is_firm_ledger_promise, promise_act_id, promise_ref
from orion.schemas.harness_finalize import PromiseV1
from orion.schemas.orion_pursuit import OrionPursuitMomentV1, OrionPursuitStepV1

PROMISE_KIND = "promise"            # promise:<turn id>/<place in its list>
_REF = re.compile(r"promise:(?P<turn>[^\s/]{1,200})/(?P<i>\d{1,3})")
KEPT = 1.0


@dataclass(frozen=True)
class OwedPromise:
    ref: str
    turn_no: int
    quote: str
    ended: bool = False     # its act closed and nobody saw it kept


@dataclass(frozen=True)
class TurnPromises:
    """``unlisted``: turns that ended with no stored list, so nobody knows whether they promised anything. ``read`` False: nothing could be read."""

    owed: Sequence[OwedPromise] = field(default_factory=tuple)
    unlisted: Sequence[int] = field(default_factory=tuple)
    read: bool = True


def step_ref(turn_id: str, index: int) -> str:
    return f"{PROMISE_KIND}:{turn_id}/{int(index)}"


def parse_step_ref(ref: str) -> Optional[tuple[str, int]]:
    m = _REF.fullmatch(ref or "")
    return (m["turn"], int(m["i"])) if m else None


def firm(made: Any) -> list[tuple[int, str]]:
    """(place in the list, exact quote) of each promise. An offer is not one, and neither is an item that can not be read."""
    out = []
    for i, item in enumerate(made if isinstance(made, list) else ()):
        try:
            promise = PromiseV1.model_validate(item)
        except ValidationError:
            continue
        if is_firm_ledger_promise(promise):
            out.append((i, promise.quote))
    return out


def ended_turns(moments: Iterable[OrionPursuitMomentV1]) -> dict[str, int]:
    """turn id -> its number, for every turn that ended after it had begun."""
    return {m.turn_id: m.turn_no for m in moments if m.verdict == "turn_ended" and m.turn_id and m.ran is not False}


def act_ids(made: Mapping[str, Any]) -> list[str]:
    return [promise_act_id(promise_ref(turn, i)) for turn, items in made.items() for i, _ in firm(items)]


def turn_promises(turns: Mapping[str, int], made: Mapping[str, Any], acts: Mapping[str, Mapping[str, Any]],
                  steps: Iterable[OrionPursuitStepV1]) -> TurnPromises:
    """``made``: turn id -> its stored list. ``acts``: act_id -> its outcome_value and closed_at."""
    named = {ref for s in steps for ref in s.refs}
    owed = []
    for turn, no in turns.items():
        for i, quote in firm(made.get(turn)):
            act = acts.get(promise_act_id(promise_ref(turn, i))) or {}
            if step_ref(turn, i) in named or act.get("outcome_value") == KEPT:
                continue
            owed.append(OwedPromise(ref=step_ref(turn, i), turn_no=no, quote=quote, ended=act.get("closed_at") is not None))
    return TurnPromises(owed=sorted(owed, key=lambda p: -p.turn_no), unlisted=sorted(no for turn, no in turns.items() if not isinstance(made.get(turn), list)))


__all__ = ["OwedPromise", "PROMISE_KIND", "TurnPromises", "act_ids", "ended_turns", "firm", "parse_step_ref", "step_ref", "turn_promises"]

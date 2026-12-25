"""Eval: the 2-hour rule on the concerns that really came, 11-17 20:01Z..11-24 02:00Z (design 2026-12-24-prime-two-hour-rule-design.md).

The arrivals are those of the contest replay (``fixtures/concern_contest_live_2026-11-17_24.json``: letters, dreams, promises and what
Prime named; no text). The real functions run every minute with the slots Prime has now. The mind is a stand-in: the replay says how often
the rule asks and how long things stay, NOT what Orion would decide. The project loop was not running then, so its concerns are not in it.

Four runs: a mind that decides nothing, a mind that lets go of all it is asked about, the first one with no model for 6 h each day (in
these three every ask costs its own wake, so the wakes are an upper bound for these arrivals), and the first one with the thoughts Prime
really had then, which are told what is due too and so save wakes.

Checks (exit 1 on any failure):
* cleared -- nothing is held longer than the rule and one tick, or, after an outage, than one thought;
* unseen  -- nothing left undecided that no thought was told to decide on;
* wakes   -- at most WAKES_MAX on any day. That number is the measured worst day (7) and one more. It is there to catch a change that makes the
             rule ask more often; it is not a target. The plan expected at most 5, from data of the time with 3 slots;
* told    -- each promise from a chat that left has exactly one notice, and no other concern has one.

Run: ``PYTHONPATH=. python orion/prime/evals/run_concern_decide_replay.py``."""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from statistics import median

from orion.prime import decide, gate
from orion.prime import handback as hb
from orion.prime import intention as it
from orion.prime import slots
from orion.prime.day_letter import thread_concerns
from orion.prime.evals.run_concern_contest_replay import FIXTURE, TICK, _signals, _t
from orion.prime.state import PrimeConcernV1, PrimeStateV1, close_concern

RULE = decide.Rule.of(2)
NO_WORK = it.PrimeIntentionsStateV1()
WAKES_MAX = 8


@dataclass
class Run:
    wakes: Counter = field(default_factory=Counter)
    held_min: list[float] = field(default_factory=list)
    unseen: list[str] = field(default_factory=list)
    chat: set[str] = field(default_factory=set)
    record: decide.PrimeDecideStateV1 = field(default_factory=decide.PrimeDecideStateV1)


def replay(fx: dict, *, lets_go: bool, outage: bool = False, thoughts: bool = False) -> Run:
    events = sorted([*((_t(p["at"]), "promise", p) for p in fx["promises"]), *((_t(o["at"]), "open", o) for o in fx["opens"]),
                     *((_t(x["at"]), "letter", x) for x in fx["letters"])], key=lambda e: e[0])
    run, now, end = Run(), _t(fx["start"]), _t(fx["end"])
    turns, asked, live = hb.PrimeTurnsStateV1(), set(), [_t(x) for x in fx["thoughts"]] if thoughts else []
    state = PrimeStateV1(concerns=[PrimeConcernV1(concern_id=c["concern_id"], text="held", event_ref=c["event_ref"], opened_at=now, last_evidence_at=now)
                                   for c in fx["initial"]])
    while now <= end:
        while events and events[0][0] <= now:
            at, kind, ev = events.pop(0)
            if kind == "promise":
                state, turns, _ = hb.fold_turn_signals(state, turns, _signals(ev), at, taken_on=frozenset(), contest=True)
            elif kind == "letter":
                state, _, _ = thread_concerns(state, date.fromisoformat(ev["letter_date"]), [f"thread {k}" for k in range(ev["threads"])], at)
            else:
                state, _ = slots.seat_or_wait(state, PrimeConcernV1(concern_id=ev["concern_id"], text=ev["kind"], event_ref=ev["event_ref"],
                                                                    opened_at=at, last_evidence_at=at), at)
        state = state.model_copy(update={"pending_changes": [c for c in state.pending_changes if c.code == decide.CODE]})   # only the rule wakes here
        before = {c.concern_id: c for c in state.concerns}
        state, run.record, gone = decide.sweep(state, run.record, NO_WORK, RULE, now)
        run.unseen += [c.concern_id for c in gone if c.concern_id not in asked]
        state = decide.ask(state, run.record, NO_WORK, RULE, now)
        state, _ = slots.run_contest(state, now)
        run.chat |= {c.concern_id for c in [*state.concerns, *state.waiting] if decide.is_chat_promise(c)}
        run.record, _ = decide.reconcile(run.record, state, NO_WORK, now)
        had = bool(live) and live[0] <= now
        while live and live[0] <= now:
            live.pop(0)
        if had or state.pending_changes and not (outage and now.hour < 6):
            run.wakes[gate.denver_day(now)] += not had
            told = {c.concern_id for c in decide.due(state, NO_WORK, RULE, now)}
            asked |= told
            run.record = decide.mark_thought(run.record, state, asked=told, tried={}, thought_id="t", frame_at=now)
            state = state.model_copy(update={"pending_changes": [], "last_thought_at": now})
            if lets_go:
                for c in [c for c in state.concerns if c.concern_id in told]:
                    state = close_concern(state, c, end="dropped", now=now, note="dropped unresolved: a stand-in")
                state = state.model_copy(update={"concerns": [c for c in state.concerns if c.concern_id not in told]})
        still = {c.concern_id for c in state.concerns}
        run.held_min += [(now - c.opened_at).total_seconds() / 60 for cid, c in before.items() if cid not in still]
        now += TICK
    run.record, _ = decide.reconcile(run.record, state, NO_WORK, now)
    run.chat -= {c.concern_id for c in [*state.concerns, *state.waiting]}
    return run


def main() -> int:
    fx = json.loads(FIXTURE.read_text())
    days = (_t(fx["end"]) - _t(fx["start"])) / timedelta(days=1)
    good = True
    for name, kw, most in (("decides nothing", {"lets_go": False}, 121), ("lets go of all it is asked about", {"lets_go": True}, 121),
                           ("decides nothing, no model 00-06 UTC", {"lets_go": False, "outage": True}, 6 * 60 + 122),
                           ("decides nothing, with the thoughts of then", {"lets_go": False, "thoughts": True}, 121)):
        r = replay(fx, **kw)
        owed = sorted(q.gate_id for q in r.record.owed)
        checks = {"cleared": bool(r.held_min) and max(r.held_min) <= most, "unseen": not r.unseen, "wakes": 0 < max(r.wakes.values()) <= WAKES_MAX,
                  "told": bool(r.chat) and owed == sorted(gate.promise_id(c) for c in r.chat)}
        good &= all(checks.values())
        print(f"{name}: {len(r.held_min)} left in {days:.1f} days; held median {median(r.held_min):.0f} min, longest {max(r.held_min):.0f} min; "
              f"wakes {sum(r.wakes.values()) / days:.1f} a day, most {max(r.wakes.values())}; {len(owed)} promise notices")
        print("  " + " ".join(f"{'PASS' if ok else 'FAIL'} {k}" for k, ok in checks.items()))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Planted truth for the two joining checks, with no database (issue #5157, task C10). Exit 1 when one does not hold.

Convergence: organs that touch a thing at their own random times must fire in about 1 case of 20 (the rule's own p <= 0.05), and a
planted meeting of three organs must be found. Organs fed by one record are one organ. Bridge: a planted middle is found, a hub is not.
"""

from __future__ import annotations

import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from orion.exploration.findings import Touch, bridges, convergence  # noqa: E402

NOW = datetime(2026, 12, 16, tzinfo=timezone.utc)
CASES = 400


def touches(rng: random.Random, organs: int, each: int, *, meet: int = 0, one_source: bool = False) -> list[Touch]:
    out = []
    for o in range(organs):
        ats = [NOW - timedelta(days=rng.uniform(0.01, 27.9)) for _ in range(each)]
        if o < meet:
            ats[0] = NOW - timedelta(days=10, hours=rng.uniform(0, 12))
        out += [Touch(f"r{o}_{i}", f"organ{o}", at, "same" if one_source else f"r{o}_{i}") for i, at in enumerate(ats)]
    return out


def rate(seed: int, **kw) -> float:
    rng, hits = random.Random(seed), 0
    for n in range(CASES):
        got = touches(rng, **kw)
        hits += convergence(f"thing{n}", got, [t.record for t in got], NOW) is not None
    return hits / CASES


def main() -> int:
    bad = []

    def say(name: str, value: float, ok: bool) -> None:
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {value:.3f}")
        bad.extend([] if ok else [name])
    for organs, each in ((2, 1), (2, 3), (3, 2), (4, 4)):
        r = rate(organs * 10 + each, organs=organs, each=each)
        say(f"random times, {organs} organs with {each} each: share that fires (at most 0.08)", r, r <= 0.08)
    r = rate(7, organs=3, each=1, meet=3)
    say("three organs planted within 12 h: share found (at least 0.9)", r, r >= 0.9)
    r = rate(8, organs=3, each=1, meet=3, one_source=True)
    say("the same, fed by one record: share that fires (0)", r, r == 0)

    a, b, c = "referent:a", "referent:b", "referent:c"
    mine, before = {"memory_episode:1": [a, b]}, {"memory_episode:2": [b, c]}
    say("a planted middle is found", len(bridges([a], mine, before, {b: 2})), len(bridges([a], mine, before, {b: 2})) == 1)
    say("a hub in the middle is not", len(bridges([a], mine, before, {b: 500})), not bridges([a], mine, before, {b: 500}))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

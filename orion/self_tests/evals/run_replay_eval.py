"""Can a test on Orion's own mind give an answer? Replay the real draw and the real grading on past runs (issue #3291).

    python -m orion.self_tests.evals.run_replay_eval <runs.jsonl> [--trials 1000] [--redraws 2000]

The input is private and is never committed. One line for each past start, oldest first:

    {"line": "investigate", "date": "2026-11-15", "novelty": 0.41, "eligible": ["feed", "notes"]}

``novelty`` null: the start left no score. ``eligible``: what ``orion.self_tests.draw.may_lose`` allows it to lose. No text of Orion's
is read or printed: the output is counts and shares.

Each trial takes eight weeks of starts in their real order, from a random place (the list wraps, so with less than eight weeks of
history some starts come twice). It draws them in blocks of eight with both tests open, adds a made-up effect to the scores of
the runs that lost one section, and grades. The effect is in standard deviations of the scores in the same stratum, which is what
the grading measures in. Runs that may lose nothing do not count toward it.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from orion.self_tests.draw import BLOCK, FEED, NOTES, SECTIONS, in_play, next_loss, stratum
from orion.self_tests.grade import Start, grade

WEEKS = 8
EFFECTS = (0.0, 0.2, 0.3, 0.4, 0.5)
EXPECTS = {NOTES: "up", FEED: "down"}


def load(path: str | Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        extra = set(r) - {"line", "date", "novelty", "eligible"}
        if extra:
            raise ValueError(f"fields this eval must not hold: {sorted(extra)}")
        if not set(r["eligible"]) <= set(SECTIONS):
            raise ValueError(f"unknown section in {r['eligible']}")
    if any(a["date"] > b["date"] for a, b in zip(rows, rows[1:])):
        raise ValueError("the starts must be oldest first")
    return rows


def spread(rows: Sequence[dict]) -> dict[str, float]:
    """The standard deviation of the scores in each stratum."""
    scores: dict[str, list[float]] = {}
    for r in rows:
        if r["eligible"]:
            scores.setdefault(stratum(r["line"], r["eligible"]), []).extend([r["novelty"]] if r["novelty"] is not None else [])
    return {name: float(np.std(got, ddof=1)) if len(got) > 1 else 0.0 for name, got in scores.items()}


def draw_all(rows: Sequence[dict], rng: random.Random, effect: float = 0.0, on: Optional[str] = None,
             sd: Optional[dict[str, float]] = None) -> list[Start]:
    """The real draw, start by start. ``effect`` is added to the score of each run that lost ``on``."""
    open_blocks: dict[str, list[Optional[str]]] = {}
    numbers: Counter = Counter()
    out = []
    for r in rows:
        sections = in_play(r["eligible"], SECTIONS)
        if not sections:
            continue
        name = stratum(r["line"], sections)
        block = open_blocks.setdefault(name, [])
        if len(block) == BLOCK:
            block.clear()
            numbers[name] += 1
        lost, place = next_loss(block, sections, rng), len(block)
        block.append(lost)
        score = r["novelty"]
        if score is not None and lost == on and on is not None:
            score += effect * sd[name]
        out.append(Start(name, numbers[name], place, sections, lost, score))
    return out


def one_trial(job: tuple) -> tuple[str, float, str, bool, bool, int, int]:
    rows, n, section, size, redraws, seed = job
    rng = random.Random(seed)
    at = rng.randrange(len(rows))
    window = [rows[(at + i) % len(rows)] for i in range(n)]
    sd = spread(rows)
    sign = 1 if EXPECTS[section] == "up" else -1
    got = grade(draw_all(window, rng, sign * size, section, sd), section, EXPECTS[section], redraws=redraws, seed=seed)
    past_bar = got.p_chance is not None and got.p_chance <= 0.025
    return section, size, got.verdict, past_bar, got.missing.differs, got.missing.lost_starts, got.lost_scored


def replay(rows: Sequence[dict], trials: int, redraws: int, seed: int = 1, workers: int = 4,
           effects: Sequence[float] = EFFECTS) -> list[dict]:
    days = (date.fromisoformat(rows[-1]["date"]) - date.fromisoformat(rows[0]["date"])).days + 1
    n = round(len(rows) * WEEKS * 7 / days)
    jobs = [(rows, n, section, size, redraws, seed + 1_000_003 * i + 101 * j + k)
            for k, section in enumerate(SECTIONS) for j, size in enumerate(effects) for i in range(trials)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            done = list(pool.map(one_trial, jobs, chunksize=20))
    else:
        done = [one_trial(j) for j in jobs]
    out = []
    for section in SECTIONS:
        for size in effects:
            mine = [d for d in done if d[0] == section and d[1] == size]
            verdicts = Counter(d[2] for d in mine)
            out.append({"section": section, "effect": size, "starts": n, "lost": float(np.mean([d[5] for d in mine])),
                        "lost_scored": float(np.mean([d[6] for d in mine])), "past_bar": float(np.mean([d[3] for d in mine])),
                        "missing_differs": float(np.mean([d[4] for d in mine])),
                        **{v: verdicts[v] / len(mine) for v in ("held_up", "was_wrong", "could_not_tell")}})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs")
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--redraws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    rows = load(a.runs)
    print(f"{len(rows)} starts, {rows[0]['date']} to {rows[-1]['date']}, {sum(r['novelty'] is None for r in rows)} without a score")
    print("standard deviation of the scores: " + ", ".join(f"{name} {v:.3f}" for name, v in sorted(spread(rows).items())))
    for (line, sections), n in sorted(Counter((r["line"], "+".join(sorted(r["eligible"])) or "nothing") for r in rows).items()):
        print(f"  {line}: may lose {sections}: {n}")
    results = replay(rows, a.trials, a.redraws, a.seed, a.workers)
    print("section effect | runs without it (scored) | past the bar | held up | was wrong | could not tell | missing differs")
    for r in results:
        print(f"{r['section']:7} {r['effect']:>5} | {r['lost']:.0f} ({r['lost_scored']:.0f}) | {r['past_bar']:.1%} | {r['held_up']:.1%} | "
              f"{r['was_wrong']:.1%} | {r['could_not_tell']:.1%} | {r['missing_differs']:.1%}")
    # With no effect the bar must hold: 2.5%, and what luck in this many trials allows.
    room = 0.025 + 3 * (0.025 * 0.975 / a.trials) ** 0.5
    bad = [r["section"] for r in results if r["effect"] == 0 and r["past_bar"] > room]
    print(f"bar: {'BROKEN for ' + ', '.join(bad) if bad else 'holds'} (at most {room:.1%} past it with no effect)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

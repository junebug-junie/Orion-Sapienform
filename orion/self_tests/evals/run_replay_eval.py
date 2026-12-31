"""Can a test on Orion's own mind give an answer? Replay the real draw and the real grading on past runs (issue #3291).

    python -m orion.self_tests.evals.run_replay_eval <runs.jsonl> [--losses 1 2] [--trials 1000] [--redraws 2000]

The input is private and is never committed. One line for each past start, oldest first:

    {"kind": "investigate", "date": "2026-11-15", "novelty": 0.41, "label": "operational", "eligible": true}

``novelty`` null: the start left no score. ``label``: the judge's word for the finding, or null. ``eligible``: ``orion.self_tests.never_touch.reason`` gives no reason. No text of Orion's is
read or printed: the output is counts and shares.

Each trial takes eight weeks of starts in their real order, from a random place (the list wraps, so with less than eight weeks of
history some starts come twice). It draws them, adds a made-up effect to the scores of the runs without the feed, and grades. The
effect is in standard deviations of the scores of the same kind of run. ``held`` is added to each run right after one without the
feed, because its feed is larger. The grading leaves those runs out, so this must not push it past the bar. ``relabel``: this share of
the runs without the feed gets the other label (operational or philosophical). ``gone``: this share of them is labelled no finding. Both leave the
score alone, so they show what the two checks that the groups are alike can see.

The three words are counted for each size in SIZES that Orion could name as the smallest that counts.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Sequence

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # the trials are the parallel part: 96 threads each only fight

import numpy as np  # noqa: E402

from orion.self_tests.draw import BLOCK, next_loss  # noqa: E402
from orion.self_tests.grade import BAR, NO_FINDING, Start, decide, grade  # noqa: E402

WEEKS = 8
SIZES = (0.2, 0.4, 0.8)
# effect, held, relabel, gone
CASES = ((0.0, 0.0, 0.0, 0.0), (0.0, 0.5, 0.0, 0.0), (0.2, 0.0, 0.0, 0.0), (0.3, 0.0, 0.0, 0.0), (0.4, 0.0, 0.0, 0.0), (0.5, 0.0, 0.0, 0.0), (0.8, 0.0, 0.0, 0.0),
         (0.0, 0.0, 0.1, 0.0), (0.0, 0.0, 0.2, 0.0), (0.0, 0.0, 0.3, 0.0), (0.0, 0.0, 0.0, 0.05), (0.0, 0.0, 0.0, 0.1))
FIELDS = {"kind", "date", "novelty", "label", "eligible"}
OTHER = {"operational": "philosophical", "philosophical": "operational"}
WORDS = ("held_up", "was_wrong", "could_not_tell")


def load(path: str | Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        if set(r) != FIELDS or not isinstance(r["eligible"], bool):
            raise ValueError(f"a line holds {sorted(FIELDS)} and nothing else, not {sorted(r)}")
    if any(a["date"] > b["date"] for a, b in zip(rows, rows[1:])):
        raise ValueError("the starts must be oldest first")
    return rows


def spread(rows: Sequence[dict]) -> dict[str, float]:
    """The standard deviation of the scores in each kind of run that may draw."""
    scores: dict[str, list[float]] = {}
    for r in rows:
        if r["eligible"] and r["novelty"] is not None:
            scores.setdefault(r["kind"], []).append(r["novelty"])
    return {name: float(np.std(got, ddof=1)) if len(got) > 1 else 0.0 for name, got in scores.items()}


def draw_all(rows: Sequence[dict], losses: int, rng: random.Random, effect: float = 0.0, held: float = 0.0,
             sd: dict[str, float] | None = None, relabel: float = 0.0, gone: float = 0.0) -> list[Start]:
    """The real draw, start by start."""
    blocks: dict[str, list[bool]] = {}
    numbers: Counter = Counter()
    out: list[Start] = []
    for r in rows:
        if not r["eligible"]:
            continue
        kind = r["kind"]
        block = blocks.setdefault(kind, [])
        if len(block) == BLOCK:
            block.clear()
            numbers[kind] += 1
        lost, place = next_loss(block, losses, rng), len(block)
        block.append(lost)
        score = r["novelty"]
        if score is not None and sd:
            score += sd[kind] * (effect if lost else held if out and out[-1].lost else 0.0)
        label = r["label"]
        if lost and label and relabel and rng.random() < relabel:
            label = OTHER.get(label, label)
        if lost and gone and rng.random() < gone:
            label = NO_FINDING
        out.append(Start(len(out), kind, numbers[kind], place, lost, score, label))
    return out


def one_trial(job: tuple) -> tuple:
    rows, n, losses, (effect, held, relabel, gone), sizes, redraws, seed = job
    rng = random.Random(seed)
    at = rng.randrange(len(rows))
    window = [rows[(at + i) % len(rows)] for i in range(n)]
    # Orion expects novelty to go down without the feed.
    got = grade(draw_all(window, losses, rng, -effect, held, spread(rows), relabel, gone), "down", sizes[0], losses=losses, redraws=redraws, seed=seed)
    past = got.p_chance is not None and got.p_chance <= BAR
    alike = not (got.missing.differs or got.labels.differs)
    words = tuple(decide("down", size, got.low_sd, got.high_sd, alike=alike) for size in sizes)
    wide = 0.0 if got.low_sd is None else got.high_sd - got.low_sd
    holds = got.low_sd is not None and got.low_sd <= -effect <= got.high_sd
    return words, past, got.missing.differs, got.labels.differs, holds, wide, got.missing.lost_starts, got.lost_scored, got.usual_scored, got.left_out_after


def replay(rows: Sequence[dict], losses: int, trials: int, redraws: int, seed: int = 1, workers: int = 4,
           cases: Sequence[tuple[float, float, float, float]] = CASES, sizes: Sequence[float] = SIZES) -> list[dict]:
    days = (date.fromisoformat(rows[-1]["date"]) - date.fromisoformat(rows[0]["date"])).days + 1
    n = round(len(rows) * WEEKS * 7 / days)
    jobs = [(rows, n, losses, case, sizes, redraws, seed + 1_000_003 * i + 101 * j) for j, case in enumerate(cases) for i in range(trials)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            done = list(pool.map(one_trial, jobs, chunksize=20))
    else:
        done = [one_trial(j) for j in jobs]
    out = []
    names = ("past_bar", "no_finding_differs", "labels_differ", "range_holds", "range_width", "lost", "lost_scored", "usual_scored", "after")
    for j, case in enumerate(cases):
        words, *numbers = zip(*done[j * trials:(j + 1) * trials])
        share = [Counter(w) for w in zip(*words)]
        out.append({**dict(zip(("effect", "held", "relabel", "gone"), case)), "starts": n, **{k: float(np.mean(x)) for k, x in zip(names, numbers)},
                    "words": {size: {w: got[w] / trials for w in WORDS} for size, got in zip(sizes, share)}})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs")
    ap.add_argument("--losses", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--redraws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    rows = load(a.runs)
    print(f"{len(rows)} starts, {rows[0]['date']} to {rows[-1]['date']}, {sum(r['novelty'] is None for r in rows)} without a score")
    print("standard deviation of the scores: " + ", ".join(f"{name} {v:.3f}" for name, v in sorted(spread(rows).items())))
    for (kind, may), n in sorted(Counter((r["kind"], r["eligible"]) for r in rows).items()):
        print(f"  {kind}: {'may draw' if may else 'never touched'}: {n}")
    # With no effect the bar must hold: 2.5%, and what luck in this many trials allows.
    room, broken = BAR + 3 * (BAR * (1 - BAR) / a.trials) ** 0.5, False
    for losses in a.losses:
        print(f"{losses} in {BLOCK}\neffect held relabel gone | without (scored) usual after | range width, holds the truth | past the bar | not alike: no finding, labels | "
              + ", ".join(f"counts from {s}: held up/was wrong/could not tell" for s in SIZES))
        for r in replay(rows, losses, a.trials, a.redraws, a.seed, a.workers):
            print(f"{r['effect']:6} {r['held']:4} {r['relabel']:7} {r['gone']:4} | {r['lost']:.0f} ({r['lost_scored']:.0f}) {r['usual_scored']:.0f} {r['after']:.0f} | "
                  f"{r['range_width']:.2f} {r['range_holds']:.1%} | {r['past_bar']:.1%} | {r['no_finding_differs']:.1%} {r['labels_differ']:.1%} | "
                  + ", ".join("/".join(f"{w[x]:.0%}" for x in WORDS) for w in r["words"].values()))
            broken |= r["effect"] == 0 and r["past_bar"] > room
    print(f"bar: {'BROKEN' if broken else 'holds'} (at most {room:.1%} past it with no effect)")
    return int(broken)


if __name__ == "__main__":
    raise SystemExit(main())

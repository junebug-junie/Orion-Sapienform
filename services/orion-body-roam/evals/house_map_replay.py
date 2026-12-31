"""Does a map of routes predict the car's next place better than counting? An offline test on stored roams.

Read-only. Each step is scored only from the steps before it. A step runs from one look (the moment
the picture was taken) to the next. Design: docs/superpowers/specs/2026-12-29-body-house-map-design.md,
section "The first test".

Export the rows first (one JSON object a line), then run it on that folder with a Python that has numpy:
  dec.jsonl: select row_to_json(t) from (select roam_id, decided_at, look_taken_at, place_id, options
             from body_roam_decision order by decided_at) t
             (once the map's columns exist, add: place_refused, embedding_model)
  seg.jsonl: select row_to_json(t) from (select roam_id, started_at, ended_at, trace, events
             from embodied_roam_segment order by started_at) t
  python services/orion-body-roam/evals/house_map_replay.py <folder> [runs] [--since 2026-12-30T00:00:00+00:00]
--since takes only roams that began after that moment: the gate reads new roams only.
--store http://localhost:8132 gives the gate's result to orion-prediction, which keeps the first reading at 25, 90 and
180 minutes and tells Orion. Only with --since, and only when there is enough driving to read the gate.
Keep the export out of the repo: "options" names things seen in a private home. Nothing here prints them.
"""
import argparse
import json
import math
import sys
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from orion.embodiment.roam.house_map_result import GATE_MINUTES, GATE_RANGE, GATE_ROAMS, gate_step  # noqa: E402

# How slowly the map is trusted: a route's own counts weigh as much as counting after K tries.
# Fixed on 2026-12-29 for roams driven after that day: in the made-up drives below it finds the most real maps and
# invents one in 5 percent of short drives, less in longer ones. The first 12 roams were seen before it was
# picked, so they cannot count as its proof.
K_FIXED = 64
K_ALL = (4, 16, 64)
# The gate's numbers are in orion/embodiment/roam/house_map_result.py. The gated model is "place + what the car did",
# because routes are stored by both.
GATE_MODEL = 2
NEW = "NEW"  # "a place not seen before": both sides may predict it, and both learn how often it happens
# Counting = with some chance nothing changed, else any place in proportion to how often it is seen. It learns
# that chance. A big place is seen twice in a row more often, and that alone must not look like a map.
STAY = np.linspace(0, 0.95, 20)
# Mean left minus right motor power, over the time the motors ran, that counts as a turn; and the mean forward power
# under which the car is backing. Fixed on 2026-12-29 with the sweep printed below.
TURN_POWER, BACK_POWER = 15, -15
TURN_SWEEP = (5, 10, 15, 25, 40, 60, 100)
WAYS = ("L", "S", "R")


def ts(s):
    return datetime.fromisoformat(s).timestamp()


def way(m, cut=TURN_POWER):
    """What the motors were told between two looks. Samples with the motors off do not water a turn down."""
    m = [x for x in m if x[0] or x[1]]
    if not m:
        return "N"
    left, right = np.mean(m, 0)
    return "B" if (left + right) / 2 < BACK_POWER else "L" if left - right < -cut else "R" if left - right > cut else "S"


def read(folder, name):
    return [json.loads(line) for line in open(f"{folder}/{name}") if line.strip()]


def read_looks(folder, since=None):
    """{roam: its decision rows}, only roams that began after since."""
    roams = defaultdict(list)
    for d in read(folder, "dec.jsonl"):
        roams[d["roam_id"]].append(d)
    if since:
        roams = {r: d for r, d in roams.items() if min(ts(x["decided_at"]) for x in d) >= ts(since)}
    return roams


def left_out(roams):
    """Looks that name no place are never scored: nobody can say where they were. This counts them, so that the gate's
    population is seen to shrink. An export without the map's columns cannot say why, and that is said."""
    why = lambda d: ("reason not exported" if not {"place_refused", "embedding_model"} <= d.keys() else
                     "refused" if d["place_refused"] else "forgotten" if d["embedding_model"] else
                     "blurred" if any("blurred" in (o.get("summary") or "") for o in d.get("options") or []) else "not read")
    return Counter(why(d) for looks in roams.values() for d in looks if not d["place_id"])


def load(folder, since=None):
    motion, bad, end, roams = defaultdict(list), defaultdict(list), {}, read_looks(folder, since)
    for g in read(folder, "seg.jsonl"):
        r, t0 = g["roam_id"], ts(g["started_at"])
        bad[r] += [t0 + e[0] / 1000 for e in g["events"] if e[1] in ("stuck", "blind")]
        motion[r] += [(t0 + m[0] / 1000, m[1], m[2]) for m in g["trace"]]
        end[r] = max(end.get(r, 0), ts(g["ended_at"]))
    steps = []
    for r in sorted(roams, key=lambda r: roams[r][0]["decided_at"]):
        looks = sorted(roams[r], key=lambda d: d["look_taken_at"] or d["decided_at"])
        at = [ts(d["look_taken_at"] or d["decided_at"]) for d in looks]
        for i, d in enumerate(looks):
            a, b = at[i], at[i + 1] if i + 1 < len(looks) else end.get(r, 0)
            if b <= a or not d["place_id"]:
                continue
            m = [x[1:] for x in motion[r] if a <= x[0] < b]
            ahead = next((o for o in d["options"] if o["option_id"] == "ahead"), {})
            steps.append(dict(
                roam=r, place=d["place_id"], next=looks[i + 1]["place_id"] if i + 1 < len(looks) else None,
                did=way(m), motors=m,
                trouble=any(a < t <= b for t in bad[r]), free=ahead.get("free"), seconds=b - a))
    return steps


def score(moves, k):
    """moves: (roam, place, did, next place), in order. One row a move:
    loss of counting, map, map + what the car did; then the same split into "did it move" and "where to"."""
    marg, seen, trust = Counter(), set(), np.full(len(STAY), 1 / len(STAY))
    by_place, by_did, out = defaultdict(Counter), defaultdict(Counter), []
    for _, cur, did, nxt in moves:
        seen.add(cur)
        y = nxt if nxt in seen else NEW
        n, total = len(seen) + 1, sum(marg.values())
        m = lambda x: (marg[x] + 1 / n) / (total + 1)
        s = float(trust @ STAY)
        count = lambda x: s * (x == cur) + (1 - s) * m(x)
        row, row2 = by_place[cur], by_did[(cur, did)]
        n1, n2 = sum(row.values()), sum(row2.values())
        place = lambda x: (row[x] + k * count(x)) / (n1 + k)
        both = lambda x: (row2[x] + k * place(x)) / (n2 + k)
        line = []
        for p in (count, place, both):
            here, v = p(cur), p(y)
            line += [-math.log(v), -math.log(here if y == cur else 1 - here),
                     0.0 if y == cur else -math.log(v / (1 - here))]
        out.append(line + [y != cur])
        trust = trust * (STAY * (y == cur) + (1 - STAY) * m(y))
        trust /= trust.sum()
        marg[y] += 1
        row[y] += 1
        row2[y] += 1
        seen.add(nxt)
    return np.array(out, float)


def spread(diff, roam, rng, draws=2000, share=90):
    """Mean difference and its range (90 percent, or share), by resampling whole roams."""
    ids = {r: i for i, r in enumerate(dict.fromkeys(roam))}
    idx = np.array([ids[r] for r in roam])
    total, n = np.bincount(idx, diff, len(ids)), np.bincount(idx, minlength=len(ids))
    pick = rng.integers(len(ids), size=(draws, len(ids)))
    size = n[pick].sum(1)
    b = total[pick].sum(1)[size > 0] / size[size > 0]
    return diff.mean(), *np.percentile(b, [50 - share / 2, 50 + share / 2])


def show(name, base, other, roam, rng):
    d, lo, hi = spread(other - base, roam, rng)
    print(f"  {name:<34} counting {base.mean():.3f}  map {other.mean():.3f}  diff {d:+.3f} ({lo:+.3f} to {hi:+.3f})")


def next_place(steps, rng):
    moves = [(s["roam"], s["place"], s["did"], s["next"]) for s in steps if s["next"]]
    roam = np.array([m[0] for m in moves], object)
    for k in K_ALL:
        o = score(moves, k)
        moved = o[:, 9] == 1
        print(f"== next place, K={k}{' (fixed)' if k == K_FIXED else ''}: {len(o)} steps, {int(moved.sum())} moved")
        for j, name in ((1, "place"), (2, "place + what the car did")):
            show(f"{name}: all", o[:, 0], o[:, 3 * j], roam, rng)
            show(f"{name}: did it move", o[:, 1], o[:, 3 * j + 1], roam, rng)
            show(f"{name}: where to, when moved", o[moved, 2], o[moved, 3 * j + 2], roam[moved], rng)
    return moves


def gate(steps, rng):
    """The one number that may open the map's predictions to Kev. Returns it when there is enough driving to read it."""
    moves = [(s["roam"], s["place"], s["did"], s["next"]) for s in steps if s["next"]]
    roam, minutes = [m[0] for m in moves], sum(s["seconds"] for s in steps) / 60
    o = score(moves, K_FIXED)
    d, lo, hi = spread(o[:, 3 * GATE_MODEL] - o[:, 0], roam, rng, 20000, GATE_RANGE)
    enough = gate_step(len(set(roam)), minutes) is not None
    print(f"== the gate: place + what the car did, K={K_FIXED}: {d:+.4f} ({GATE_RANGE}% {lo:+.4f} to {hi:+.4f}), "
          f"{len(set(roam))} roams, {minutes:.1f} min: "
          + ("not enough driving to read it" if not enough else "WON" if hi < 0 else "not won"))
    return dict(what="check", roams=len(set(roam)), minutes=float(minutes), effect=float(d), ci_lo=float(lo),
                ci_hi=float(hi)) if enough else None


def store(result, url, opener=urllib.request.urlopen):
    """Give the gate's result to orion-prediction. It keeps the first one of each check."""
    if result is None:
        return "not stored: not enough driving to read the gate"
    ask = urllib.request.Request(f"{url.rstrip('/')}/house-map/results", json.dumps(result).encode(),
                                 {"Content-Type": "application/json"})
    with opener(ask, timeout=10) as answer:
        got = json.load(answer)
    return f"{'stored' if got['stored'] else 'NOT stored, this check was already read once'}: {got['summary']}"


def turn_sweep(steps, rng):
    """Does the result hang on where a turn begins? Same steps, other cuts."""
    print(f"== the turn cut, K={K_FIXED} (fixed at {TURN_POWER}): share of ways, and the gated model against counting")
    for cut in TURN_SWEEP:
        moves = [(s["roam"], s["place"], way(s["motors"], cut), s["next"]) for s in steps if s["next"]]
        n, o = Counter(m[2] for m in moves), score(moves, K_FIXED)
        d, lo, hi = spread(o[:, 6] - o[:, 0], [m[0] for m in moves], np.random.default_rng(0))
        print(f"  cut {cut:>3}  " + " ".join(f"{w} {n[w]:>3}" for w in "LSRBN") + f"   {d:+.3f} ({lo:+.3f} to {hi:+.3f})")


def trouble(steps, rng, k=K_FIXED):
    free = lambda s: "none" if s["free"] is None else int(min(0.999, s["free"]) * 4)
    models = {"free floor ahead": [free], "place": [lambda s: s["place"]],
              "place + what the car did": [lambda s: s["place"], lambda s: (s["place"], s["did"])]}
    n, tabs, base, loss = [1.0, 1.0], {m: defaultdict(lambda: [0.0, 0.0]) for m in models}, [], defaultdict(list)
    for s in steps:
        y, rate = int(s["trouble"]), n[1] / sum(n)
        base.append((rate - y) ** 2)
        for name, fns in models.items():
            q = rate
            for j, fn in enumerate(fns):
                c = tabs[name][(j, fn(s))]
                q = (c[1] + k * q) / (sum(c) + k)
            loss[name].append((q - y) ** 2)
        for name, fns in models.items():
            for j, fn in enumerate(fns):
                tabs[name][(j, fn(s))][y] += 1
        n[y] += 1
    print(f"== trouble (stuck or blind) before the next look, Brier, K={k}: {len(steps)} steps, {sum(s['trouble'] for s in steps)} with trouble")
    for name in models:
        show(name, np.array(base), np.array(loss[name]), [s["roam"] for s in steps], rng)


def made_up_house(size, stay, rng):
    """Places as big as the real ones, each joined to a few others. The walk spends the real share of time
    in each (Metropolis steps), and it stays put at least as often as the real car."""
    n = len(size)
    order = rng.permutation(n)
    near = [set() for _ in range(n)]
    for a, b in list(zip(order, np.roll(order, 1))) + [rng.choice(n, 2, replace=False) for _ in range(n // 2)]:
        near[a].add(int(b))
        near[b].add(int(a))
    near = [sorted(x) for x in near]
    P = np.zeros((n, n))
    for i in range(n):
        for j in near[i]:
            P[i, j] = min(1, size[j] * len(near[i]) / (size[i] * len(near[j]))) / len(near[i])
        P[i, i] = 1 - P[i].sum()
    leave = 1 - float(size @ np.diag(P))
    P *= min(1.0, (1 - stay) / leave)
    P[np.diag_indices(n)] = 0
    P[np.diag_indices(n)] = 1 - P.sum(1)
    return P


def planted(size, stay, lengths, looks, misread, real_map, rng, ways=(1, 1, 1), wrong_way=1.0):
    """A made-up drive. The car walks the house; each LOOK is taken for some other place with chance misread.
    With real_map False there are no routes: where it goes does not depend on where it is.
    Each neighbour of a place lies one way from it (left, straight or right). The step is filed under that way, or,
    with chance wrong_way and on every step that goes nowhere, under a way drawn from the real shares (ways).
    wrong_way 1: the way says nothing, which is the hardest case for a map keyed by it."""
    P = made_up_house(size, stay, rng) if real_map else None
    share = np.array(ways, float).cumsum() / sum(ways)
    lies = None if P is None else [{int(j): int(w) for j, w in zip(np.flatnonzero(P[i]), (np.arange(len(P)) + rng.integers(3)) % 3)}
                                   for i in range(len(P))]
    n, cum, moves, roam = len(size), None if P is None else P.cumsum(1), [], 0
    big = size.cumsum()
    draw = lambda c: min(int(np.searchsorted(c, rng.random())), n - 1)
    while len(moves) < looks:
        at, seen, did = draw(big), None, None
        for _ in range(int(rng.choice(lengths)) + 1):
            read = draw(big) if rng.random() < misread else at
            if seen is not None and len(moves) < looks:
                moves.append((roam, seen, did, read))
            seen, was = read, at
            at = draw(cum[at]) if real_map else (at if rng.random() < stay else draw(big))
            known = real_map and at != was and rng.random() >= wrong_way
            did = WAYS[lies[was][at] if known else min(int(np.searchsorted(share, rng.random())), 2)]
        roam += 1
    return moves


def one_drive(job):
    size, stay, lengths, looks, misread, real_map, ways, wrong_way, t = job
    drive = planted(size, stay, lengths, looks, misread, real_map, np.random.default_rng([t, looks]), ways, wrong_way)
    o, roam = score(drive, K_FIXED), [m[0] for m in drive]
    return [spread(o[:, 3 * j] - o[:, 0], roam, np.random.default_rng(t), 2000, GATE_RANGE)[2] < 0 for j in (1, 2)]


def power(moves, seconds, runs):
    size = np.array(sorted(Counter(m[1] for m in moves).values(), reverse=True), float)
    size /= size.sum()
    stay = float(np.mean([m[1] == m[3] for m in moves]))
    lengths = list(Counter(m[0] for m in moves).values())
    n = Counter(m[2] for m in moves)
    ways = [n[w] for w in WAYS]
    drives = [len(moves)] + [round(m * 60 / seconds) for m in (GATE_MINUTES[0], 45, *GATE_MINUTES[1:])]
    print(f"== could the gate see a map? Share of {runs} made-up drives where the whole {GATE_RANGE}% range is below zero, K={K_FIXED}")
    print(f"   {len(size)} places, the biggest {size[0]:.0%} of looks, stays put {stay:.0%}, {seconds:.1f} s a look, ways L/S/R {ways}")
    print("   place = place alone; gated = place + what the car did")
    cases = [(True, mis, wrong) for wrong in (0.25, 1.0) for mis in (0.0, 0.1, 0.2, 0.4)] + [(False, 0.0, 1.0)]
    with ProcessPoolExecutor() as pool:
        for real_map, misread, wrong in cases:
            what = (f"misread {misread:.0%}, " + ("way says nothing" if wrong == 1 else f"way wrong {wrong:.0%}")
                    if real_map else "NO MAP (false finds)")
            line = []
            for looks in drives:
                won = np.mean(list(pool.map(one_drive, [(size, stay, lengths, looks, misread, real_map, ways, wrong, t)
                                                        for t in range(runs)], chunksize=5)), 0)
                line.append(f"{looks * seconds / 60:.0f} min {won[0]:>4.0%} / {won[1]:>4.0%}")
            print(f"  {what:<32} " + "   ".join(line), flush=True)


def main():
    rng = np.random.default_rng(0)
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("runs", nargs="?", type=int, default=100)
    p.add_argument("--since")
    p.add_argument("--store", metavar="URL")
    a = p.parse_args()
    if a.store and not a.since:
        p.error("--store needs --since: only new roams count")
    steps = load(a.folder, a.since)
    roams = read_looks(a.folder, a.since)
    unscored = len(roams) - len({s["roam"] for s in steps if s["next"]})
    print("looks that name no place, not scored: " + (", ".join(f"{n} {w}" for w, n in left_out(roams).items()) or "none")
          + f". Roams with no scored step: {unscored} (they do not count toward the {GATE_ROAMS})")
    if not any(s["next"] for s in steps):
        raise SystemExit("no steps to score")
    sizes = Counter(s["place"] for s in steps).most_common()
    print(f"{len(steps)} steps, {len(set(s['roam'] for s in steps))} roams, {len(sizes)} places, biggest {sizes[0][1]}, "
          f"{sum(s['seconds'] for s in steps) / 60:.1f} min")
    moves = next_place(steps, rng)
    result = gate(steps, rng)
    if a.store:
        print(store(result, a.store))
    turn_sweep(steps, rng)
    trouble(steps, rng)
    routes = Counter((m[1], m[3]) for m in moves if m[1] != m[3])
    print(f"routes {len(routes)}, driven twice or more {sum(v > 1 for v in routes.values())}")
    power(moves, float(np.median([s["seconds"] for s in steps])), a.runs)


if __name__ == "__main__":
    main()

"""Does a map of routes predict the car's next place better than counting? An offline test on stored roams.

Read-only. Each step is scored only from the steps before it. A step runs from one look (the moment
the picture was taken) to the next. Design: docs/superpowers/specs/2026-12-29-body-house-map-design.md,
section "The first test".

Export the rows first (one JSON object a line), then run it on that folder with a Python that has numpy:
  dec.jsonl: select row_to_json(t) from (select roam_id, decided_at, look_taken_at, place_id, options
             from body_roam_decision order by decided_at) t
  seg.jsonl: select row_to_json(t) from (select roam_id, started_at, ended_at, trace, events
             from embodied_roam_segment order by started_at) t
  python services/orion-body-roam/evals/house_map_replay.py <folder> [runs]
Keep the export out of the repo: "options" names things seen in a private home. Nothing here prints them.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

# How slowly the map is trusted: a route's own counts weigh as much as counting after K tries.
# Fixed on 2026-12-29 for roams driven after that day: in the made-up drives below it finds the most real maps and
# invents one in 5 percent of short drives, less in longer ones. The first 12 roams were seen before it was
# picked, so they cannot count as its proof.
K_FIXED = 64
K_ALL = (4, 16, 64)
NEW = "NEW"  # "a place not seen before": both sides may predict it, and both learn how often it happens
# Counting = with some chance nothing changed, else any place in proportion to how often it is seen. It learns
# that chance. A big place is seen twice in a row more often, and that alone must not look like a map.
STAY = np.linspace(0, 0.95, 20)
TURN_POWER = 15  # mean left minus right motor power that counts as a turn


def ts(s):
    return datetime.fromisoformat(s).timestamp()


def load(folder):
    read = lambda f: [json.loads(line) for line in open(f"{folder}/{f}") if line.strip()]
    motion, bad, end, roams = defaultdict(list), defaultdict(list), {}, defaultdict(list)
    for g in read("seg.jsonl"):
        r, t0 = g["roam_id"], ts(g["started_at"])
        bad[r] += [t0 + e[0] / 1000 for e in g["events"] if e[1] in ("stuck", "blind")]
        motion[r] += [(t0 + m[0] / 1000, m[1], m[2]) for m in g["trace"]]
        end[r] = max(end.get(r, 0), ts(g["ended_at"]))
    for d in read("dec.jsonl"):
        roams[d["roam_id"]].append(d)
    steps = []
    for r in sorted(roams, key=lambda r: roams[r][0]["decided_at"]):
        looks = sorted(roams[r], key=lambda d: d["look_taken_at"] or d["decided_at"])
        at = [ts(d["look_taken_at"] or d["decided_at"]) for d in looks]
        for i, d in enumerate(looks):
            a, b = at[i], at[i + 1] if i + 1 < len(looks) else end.get(r, 0)
            if b <= a or not d["place_id"]:
                continue
            m = [x[1] - x[2] for x in motion[r] if a <= x[0] < b]
            turn = float(np.mean(m)) if m else 0.0
            ahead = next((o for o in d["options"] if o["option_id"] == "ahead"), {})
            steps.append(dict(
                roam=r, place=d["place_id"], next=looks[i + 1]["place_id"] if i + 1 < len(looks) else None,
                did="L" if turn < -TURN_POWER else "R" if turn > TURN_POWER else "S",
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


def spread(diff, roam, rng, draws=2000):
    """Mean difference and its 90 percent range, by resampling whole roams."""
    ids = {r: i for i, r in enumerate(dict.fromkeys(roam))}
    idx = np.array([ids[r] for r in roam])
    total, n = np.bincount(idx, diff, len(ids)), np.bincount(idx, minlength=len(ids))
    pick = rng.integers(len(ids), size=(draws, len(ids)))
    size = n[pick].sum(1)
    b = total[pick].sum(1)[size > 0] / size[size > 0]
    return diff.mean(), *np.percentile(b, [5, 95])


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


def planted(size, stay, lengths, looks, misread, real_map, rng):
    """A made-up drive. The car walks the house; each LOOK is taken for some other place with chance misread.
    With real_map False there are no routes: where it goes does not depend on where it is."""
    P = made_up_house(size, stay, rng) if real_map else None
    n, cum, moves, roam = len(size), None if P is None else P.cumsum(1), [], 0
    big = size.cumsum()
    draw = lambda c: min(int(np.searchsorted(c, rng.random())), n - 1)
    while len(moves) < looks:
        at, seen = draw(big), None
        for _ in range(int(rng.choice(lengths)) + 1):
            read = draw(big) if rng.random() < misread else at
            if seen is not None and len(moves) < looks:
                moves.append((roam, seen, "S", read))
            seen = read
            at = draw(cum[at]) if real_map else (at if rng.random() < stay else draw(big))
        roam += 1
    return moves


def power(moves, seconds, runs):
    size = np.array(sorted(Counter(m[1] for m in moves).values(), reverse=True), float)
    size /= size.sum()
    stay = float(np.mean([m[1] == m[3] for m in moves]))
    lengths = list(Counter(m[0] for m in moves).values())
    print(f"== could this test see a map? Share of {runs} made-up drives where the whole 90% range is below zero")
    print(f"   {len(size)} places, the biggest {size[0]:.0%} of looks, stays put {stay:.0%}, {seconds:.1f} s a look")
    for real_map in (True, False):
        for misread in ((0.0, 0.1, 0.2, 0.4) if real_map else (0.0,)):
            for looks in (len(moves), 450, 900, 1800, 3600):
                won = Counter()
                for t in range(runs):
                    drive = planted(size, stay, lengths, looks, misread, real_map, np.random.default_rng([t, looks]))
                    for k in K_ALL:
                        o = score(drive, k)
                        won[k] += spread(o[:, 3] - o[:, 0], [m[0] for m in drive], np.random.default_rng(t), 500)[2] < 0
                what = f"misread {misread:.0%}" if real_map else "NO MAP (false finds)"
                print(f"  {what:<21} {looks:>5} looks {looks * seconds / 60:>4.0f} min  " + "  ".join(f"K={k} {won[k] / runs:>4.0%}" for k in K_ALL), flush=True)


def main():
    rng = np.random.default_rng(0)
    steps = load(sys.argv[1])
    sizes = Counter(s["place"] for s in steps).most_common()
    print(f"{len(steps)} steps, {len(set(s['roam'] for s in steps))} roams, {len(sizes)} places, biggest {sizes[0][1]}, "
          f"{sum(s['seconds'] for s in steps) / 60:.1f} min")
    moves = next_place(steps, rng)
    trouble(steps, rng)
    routes = Counter((m[1], m[3]) for m in moves if m[1] != m[3])
    print(f"routes {len(routes)}, driven twice or more {sum(v > 1 for v in routes.values())}")
    power(moves, float(np.median([s["seconds"] for s in steps])), int(sys.argv[2]) if len(sys.argv) > 2 else 100)


if __name__ == "__main__":
    main()

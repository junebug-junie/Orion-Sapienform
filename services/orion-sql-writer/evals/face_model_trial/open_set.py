#!/usr/bin/env python3
"""Eval: which clue names a known person without naming strangers? (2026-12-23)

docs/superpowers/specs/2026-12-23-face-teaches-body-person-learning-design.md

Every known person is hidden in turn and treated as a stranger, so this asks the
question the live camera asks: "is this anyone I know?". Three clues are scored on
the SAME visits: the face model running today (facenet), AdaFace, and the body vector.

- visit: one person, one cluster, one local day. A visit is matched against other
  days only. Pairs the live clusterer had already grouped are dropped, because that
  grouping was itself made from the body vector.
- known score: best match to any album person. Right only when that is the true one.
- stranger score: best match with the visitor's own album hidden.
- the bar for a person is set WITHOUT that person's stranger visits (cross-fitted), so
  the stranger rate printed is out of sample. "in-sample" uses one bar for everyone.

Limit: the strangers are people Juniper has named, not real passers-by.

Input: a bundle directory from export.py + embed.py. Offline: no database, no network.

    python3 evals/face_model_trial/open_set.py <bundle dir> [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

CLUES = ("facenet", "adaface", "body")
STRANGER_RATES = (0.01, 0.05, 0.10)


class Visits(NamedTuple):
    person: np.ndarray            # int code per visit
    cluster: np.ndarray           # str; unique per visit when the crop has no cluster
    day: np.ndarray               # local date
    vecs: Dict[str, np.ndarray]   # clue -> (visits, dim), unit length


class Known(NamedTuple):
    score: float
    right: bool
    person: int


class Stranger(NamedTuple):
    score: float
    person: int


def _mean_unit(x: np.ndarray) -> np.ndarray:
    m = x.mean(0)
    return m / np.linalg.norm(m)


def build_visits(meta: Sequence[dict], facenet: np.ndarray, adaface: np.ndarray, body: np.ndarray) -> Visits:
    """Visits where all three clues exist, each clue averaged over the visit. Both face
    clues use the same pictures; the body clue uses every crop of the visit."""
    groups: Dict[Tuple[int, Optional[str], str], List[int]] = defaultdict(list)
    for i, m in enumerate(meta):
        groups[(m["p"], m["ind"], m["day"])].append(i)
    person, cluster, day = [], [], []
    vecs: Dict[str, List[np.ndarray]] = {c: [] for c in CLUES}
    for n, ((p, ind, d), ix) in enumerate(groups.items()):
        faces = [i for i in ix if np.isfinite(adaface[i, 0]) and np.isfinite(facenet[i, 0])]
        bodies = [i for i in ix if np.isfinite(body[i, 0])]
        if not faces or not bodies:
            continue
        person.append(p)
        cluster.append(ind or f"none:{n}")
        day.append(d)
        for clue, x, idx in (("facenet", facenet, faces), ("adaface", adaface, faces), ("body", body, bodies)):
            vecs[clue].append(_mean_unit(x[idx]))
    return Visits(np.array(person), np.array(cluster), np.array(day), {c: np.array(v) for c, v in vecs.items()})


def scores(v: Visits, clue: str) -> Tuple[List[Known], List[Stranger]]:
    x = v.vecs[clue]
    sim = x @ x.T
    known: List[Known] = []
    strangers: List[Stranger] = []
    for i in range(len(x)):
        allowed = (v.day != v.day[i]) & (v.cluster != v.cluster[i])
        best = {int(p): float(sim[i, allowed & (v.person == p)].max()) for p in set(v.person[allowed])}
        me = int(v.person[i])
        others = [s for p, s in best.items() if p != me]
        if others:
            strangers.append(Stranger(max(others), me))
        if me in best:
            top = max(best, key=best.__getitem__)
            known.append(Known(best[top], top == me, me))
    return known, strangers


def bar_at(stranger_scores: Sequence[float], rate: float) -> float:
    """Smallest seen score that at most ``rate`` of these strangers are strictly above."""
    if not len(stranger_scores):
        return math.inf
    s = sorted(stranger_scores, reverse=True)
    return s[min(int(rate * len(s)), len(s) - 1)]


def tally(known: Sequence[Known], strangers: Sequence[Stranger], rate: float, crossfit: bool) -> dict:
    everyone = bar_at([s.score for s in strangers], rate)
    bars: Dict[int, float] = defaultdict(lambda: everyone)
    if crossfit:
        for p in {k.person for k in known} | {s.person for s in strangers}:
            bars[p] = bar_at([s.score for s in strangers if s.person != p], rate)
    named = [s for s in strangers if s.score > bars[s.person]]
    per_person = Counter(s.person for s in strangers)
    hit = Counter(s.person for s in named)
    return {
        "known_visits": len(known),
        "right": sum(k.right and k.score > bars[k.person] for k in known),
        "wrong": sum((not k.right) and k.score > bars[k.person] for k in known),
        "stranger_visits": len(strangers),
        "strangers_named": len(named),
        "strangers_named_per_person_mean": round(float(np.mean([hit[p] / n for p, n in per_person.items()])), 3),
        "people_named_as_stranger": len(hit),
    }


def bootstrap_right(known: Sequence[Known], strangers: Sequence[Stranger], rate: float,
                    rounds: int = 2000, seed: int = 0) -> Optional[List[float]]:
    """2.5 / 50 / 97.5 percentiles of the right-name rate, resampling whole PEOPLE and
    refitting one in-sample bar per draw. Visits of one person are not independent."""
    rng = np.random.RandomState(seed)
    ks, ss = defaultdict(list), defaultdict(list)
    for k in known:
        ks[k.person].append(k)
    for s in strangers:
        ss[s.person].append(s.score)
    people = sorted(ss)
    out = []
    for _ in range(rounds):
        pick = rng.choice(people, len(people))
        kk = [k for p in pick for k in ks.get(int(p), [])]
        if kk:
            bar = bar_at([x for p in pick for x in ss[int(p)]], rate)
            out.append(np.mean([k.right and k.score > bar for k in kk]))
    return [round(float(q), 2) for q in np.percentile(out, [2.5, 50, 97.5])] if out else None


def report(v: Visits, rounds: int = 2000) -> dict:
    per_person = sorted(Counter(v.person.tolist()).values(), reverse=True)
    out: dict = {"visits": len(v.person), "people": len(per_person), "visits_per_person": per_person, "clues": {}}
    for clue in CLUES:
        known, strangers = scores(v, clue)
        out["clues"][clue] = {
            "right_person_first": sum(k.right for k in known),
            "known_visits": len(known),
            "crossfit": {str(r): tally(known, strangers, r, True) for r in STRANGER_RATES},
            "in_sample": {str(r): tally(known, strangers, r, False) for r in STRANGER_RATES},
            "right_at_0.05_by_person_95": bootstrap_right(known, strangers, 0.05, rounds),
        }
    return out


def load_bundle(d: Path) -> Visits:
    meta = json.loads((d / "meta.json").read_text())["meta"]
    with np.load(d / "vec.npz") as vec, np.load(d / "ada.npz") as ada:
        return build_visits(meta, vec["face"], ada["emb"], vec["body"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    v = load_bundle(a.bundle)
    if len(set(v.person.tolist())) < 3:
        print("nothing to evaluate: fewer than 3 people have a face")
        return 2
    r = report(v)
    print(f"{r['visits']} visits with a face, {r['people']} people, visits per person {r['visits_per_person']}")
    for clue, c in r["clues"].items():
        print(f"{clue}: right person first {c['right_person_first']}/{c['known_visits']}; "
              f"named right at 5% by person, 95% range {c['right_at_0.05_by_person_95']}")
        for mode in ("crossfit", "in_sample"):
            for rate, t in c[mode].items():
                print(f"  {mode:9s} bar at {rate}: right {t['right']}/{t['known_visits']} wrong {t['wrong']}; strangers named "
                      f"{t['strangers_named']}/{t['stranger_visits']} ({t['people_named_as_stranger']} people, "
                      f"per-person mean {t['strangers_named_per_person_mean']})")
    if a.json:
        a.json.write_text(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

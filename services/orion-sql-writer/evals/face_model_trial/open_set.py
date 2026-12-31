#!/usr/bin/env python3
"""Eval: which clue names a known person without naming strangers? (2026-12-23)

docs/superpowers/specs/2026-12-23-face-teaches-body-person-learning-design.md

Every known person is hidden in turn and treated as a stranger, so this asks the
question the live camera asks: "is this anyone I know?". Three clues are scored on
the SAME visits: the face model running today (facenet), AdaFace, and the body vector.

- visit: one person, one cluster, one local day. Matched against other days only.
- pairs the live clusterer had already grouped: scored both ways, because each way is
  unfair to someone. The clusterer joins on facenet (0.60) and on the body vector (0.90),
  so grouped pairs are the ones those two find easy. "hard" drops them, which is unfair
  to facenet and body. "all" keeps them, which is unfair to AdaFace. The truth is between.
- known score: best match to any album person. Right only when that is the true one.
- stranger score: best match with the visitor's own album hidden.
- the bar for a person is set WITHOUT that person's stranger visits (cross-fitted), so
  the stranger rate printed is out of sample. "in-sample" uses one bar for everyone.

- a visit with a face picture where AdaFace found no usable face counts as "not named".

Limits: the strangers are people Juniper has named, not real passers-by. The answer key
is Juniper's named clusters, and a cluster can hold a picture that joined on clothes.

Input: a bundle directory from export.py + embed.py. Offline: no database, no network.

    python3 evals/face_model_trial/open_set.py <bundle dir> [--weighted] [--json out.json]
    python3 evals/face_model_trial/open_set.py <export.py --live bundle> --live [--face-px LO HI] [--json out.json]

--live answers with real strangers: groups in no album. Everything is per camera, each with that camera's own bar.
Each clue is scored twice: on every crop it can read, and on the crops all three can read ("same crops"). Only the second
compares the clues. "unread" counts the crops each clue could not read.
One group is one stranger, however often it came by. Pairs the clusterer had grouped are left out ("hard"). A mix-up between two album people is "wrong", never a stranger.
"lookalikes" hides each album person in turn from the finished albums, so a familiar face stays in the count.
Before a bar is used, Juniper sees the best-scoring unnamed groups (--top). The ones she names join the
albums: export again, and keep both outputs. Removing them alone would only loosen the bar.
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
    no_adaface: int = 0           # visits facenet and body could score and AdaFace could not
    cam: Optional[np.ndarray] = None   # str; cameras of the visit, joined with + if there were several


class Known(NamedTuple):
    score: float
    right: bool
    person: int
    cam: str = ""
    same_cam: bool = False        # the album visit it matched came from the same camera


class Stranger(NamedTuple):
    score: float
    person: int
    cam: str = ""


def _mean_unit(x: np.ndarray) -> np.ndarray:
    m = x.mean(0)
    return m / np.linalg.norm(m)


def _cameras(meta: Sequence[dict], ix: Sequence[int]) -> str:
    return "+".join(sorted({str(meta[i].get("cam", "")) for i in ix}))


def build_visits(meta: Sequence[dict], facenet: np.ndarray, adaface: np.ndarray, body: np.ndarray) -> Visits:
    """Visits where all three clues exist, each clue averaged over the visit. Both face
    clues use the same pictures; the body clue uses every crop of the visit."""
    groups: Dict[Tuple[int, Optional[str], str], List[int]] = defaultdict(list)
    for i, m in enumerate(meta):
        groups[(m["p"], m["ind"], m["day"])].append(i)
    person, cluster, day, cam = [], [], [], []
    vecs: Dict[str, List[np.ndarray]] = {c: [] for c in CLUES}
    no_adaface = 0
    for n, ((p, ind, d), ix) in enumerate(groups.items()):
        faces = [i for i in ix if np.isfinite(adaface[i, 0]) and np.isfinite(facenet[i, 0])]
        bodies = [i for i in ix if np.isfinite(body[i, 0])]
        if not faces or not bodies:
            no_adaface += bool(bodies and not faces and any(m.get("fthumb") and np.isfinite(facenet[i, 0])
                                                            for i, m in ((i, meta[i]) for i in ix)))
            continue
        person.append(p)
        cluster.append(ind or f"none:{n}")
        day.append(d)
        cam.append(_cameras(meta, ix))
        for clue, x, idx in (("facenet", facenet, faces), ("adaface", adaface, faces), ("body", body, bodies)):
            vecs[clue].append(_mean_unit(x[idx]))
    return Visits(np.array(person), np.array(cluster), np.array(day), {c: np.array(v) for c, v in vecs.items()},
                  no_adaface, np.array(cam))


def losses(meta: Sequence[dict], facenet: np.ndarray, adaface: np.ndarray, body: np.ndarray) -> Dict[str, Dict[str, int]]:
    """Per camera: where the labelled visits went. Each visit is counted once, at the first thing it lacks."""
    groups: Dict[Tuple[int, Optional[str], str], List[int]] = defaultdict(list)
    for i, m in enumerate(meta):
        groups[(m["p"], m["ind"], m["day"])].append(i)
    out: Dict[str, Counter] = defaultdict(Counter)
    for ix in groups.values():
        face = [i for i in ix if np.isfinite(facenet[i, 0])]
        saved = [i for i in face if meta[i].get("fthumb")]
        if not face:
            why = "no face found by today's filter"
        elif not saved:
            why = "face found, no picture saved"
        elif not any(np.isfinite(adaface[i, 0]) for i in saved):
            why = "picture saved, AdaFace could not read it"
        elif not any(np.isfinite(body[i, 0]) for i in ix):
            why = "no body vector"
        else:
            why = "usable"
        row = out[_cameras(meta, ix)]
        row["labelled"] += 1
        row[why] += 1
    return {cam: dict(row) for cam, row in out.items()}


def true_pairs(v: Visits) -> Dict[str, int]:
    """Same person, different days: how many pairs, and how many the clusterer had grouped."""
    pair = np.triu((v.person[:, None] == v.person[None]) & (v.day[:, None] != v.day[None]), 1)
    return {"all": int(pair.sum()), "already_grouped": int((pair & (v.cluster[:, None] == v.cluster[None])).sum())}


def scores(v: Visits, clue: str, grouped: bool = False) -> Tuple[List[Known], List[Stranger]]:
    x = v.vecs[clue]
    sim = x @ x.T
    cam = v.cam if v.cam is not None else np.full(len(x), "")
    known: List[Known] = []
    strangers: List[Stranger] = []
    for i in range(len(x)):
        allowed = v.day != v.day[i]
        if not grouped:
            allowed &= v.cluster != v.cluster[i]
        best = {int(p): float(sim[i, allowed & (v.person == p)].max()) for p in set(v.person[allowed])}
        me = int(v.person[i])
        others = [s for p, s in best.items() if p != me]
        if others:
            strangers.append(Stranger(max(others), me, str(cam[i])))
        if me in best:
            top = max(best, key=best.__getitem__)
            match = int(np.argmax(np.where(allowed & (v.person == top), sim[i], -np.inf)))
            known.append(Known(best[top], top == me, me, str(cam[i]), bool(cam[match] == cam[i])))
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
    said = [k for k in known if k.score > bars[k.person]]
    per_person = Counter(s.person for s in strangers)
    hit = Counter(s.person for s in named)
    return {
        "known_visits": len(known),
        "right": sum(k.right for k in said),
        "wrong": sum(not k.right for k in said),
        "stranger_visits": len(strangers),
        "strangers_named": len(named),
        "strangers_named_per_person_mean": round(float(np.mean([hit[p] / n for p, n in per_person.items()])), 3),
        "people_named_as_stranger": len(hit),
        # one pooled bar, counted at each camera: a pooled total can hide a bad camera
        "by_camera": {cam: {
            "known_visits": sum(k.cam == cam for k in known),
            "right": sum(k.right for k in said if k.cam == cam),
            "right_matched_on_same_camera": sum(k.right and k.same_cam for k in said if k.cam == cam),
            "wrong": sum(not k.right for k in said if k.cam == cam),
            "stranger_visits": sum(s.cam == cam for s in strangers),
            "strangers_named": sum(s.cam == cam for s in named),
            "people_named_as_stranger": len({s.person for s in named if s.cam == cam}),
        } for cam in sorted({x.cam for x in (*known, *strangers)})},
    }


def bootstrap_right(known: Sequence[Known], strangers: Sequence[Stranger], rate: float,
                    rounds: int = 2000, seed: int = 0) -> Optional[List[float]]:
    """2.5 / 50 / 97.5 percentiles of the cross-fitted right-name rate, resampling whole PEOPLE:
    visits of one person are not independent. A person's bar never uses a copy of them."""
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
        right = total = 0
        for p, copies in Counter(int(p) for p in pick).items():
            mine = ks.get(p, [])
            if mine:
                bar = bar_at([x for q in pick if q != p for x in ss[int(q)]], rate)
                right += copies * sum(k.right and k.score > bar for k in mine)
                total += copies * len(mine)
        if total:
            out.append(right / total)
    return [round(float(q), 2) for q in np.percentile(out, [2.5, 50, 97.5])] if out else None


def report(v: Visits, rounds: int = 1000, grouped: bool = False) -> dict:
    per_person = sorted(Counter(v.person.tolist()).values(), reverse=True)
    out: dict = {"visits": len(v.person), "people": len(per_person), "visits_per_person": per_person,
                 "true_pairs": true_pairs(v), "visits_adaface_could_not_read": v.no_adaface,
                 "pairs": "all" if grouped else "hard", "clues": {}}
    for clue in CLUES:
        known, strangers = scores(v, clue, grouped)
        out["clues"][clue] = {
            "right_person_first": sum(k.right for k in known),
            "known_visits": len(known),
            "crossfit": {str(r): tally(known, strangers, r, True) for r in STRANGER_RATES},
            "in_sample": {str(r): tally(known, strangers, r, False) for r in STRANGER_RATES},
            "right_at_0.05_by_person_95": bootstrap_right(known, strangers, 0.05, rounds),
        }
    return out


def live_report(meta: Sequence[dict], vec: np.ndarray, rate: float = 0.05, px: Optional[Tuple[float, float]] = None,
               top: int = 20) -> Dict[str, dict]:
    """Per camera, for one clue: the bar real strangers set there, and what it would do to the album people."""
    groups: Dict[Tuple[int, Optional[str], str, str], List[int]] = defaultdict(list)
    for i, m in enumerate(meta):
        if np.isfinite(vec[i, 0]) and (px is None or px[0] <= (m.get("px") or 0) < px[1]):
            groups[(m["p"], m["ind"], m["day"], str(m["cam"]))].append(i)
    keys = list(groups)
    if not keys:
        return {}
    x = np.array([_mean_unit(vec[ix]) for ix in groups.values()])
    who = np.array([k[0] for k in keys])
    album = who >= 0
    v = Visits(who[album], np.array([k[1] or f"none:{n}" for n, k in enumerate(keys)])[album],
               np.array([k[2] for k in keys])[album], {"clue": x[album]}, 0, np.array([k[3] for k in keys])[album])
    known, lookalikes = scores(v, "clue") if album.any() else ([], [])
    best: Dict[Tuple[str, str], Tuple[float, int]] = {}
    for i in np.flatnonzero(~album) if album.any() else ():
        s = x[album] @ x[i]
        cam, group = keys[i][3], str(keys[i][1])
        best[(cam, group)] = max(best.get((cam, group), (-2.0, -1)), (float(s.max()), int(who[album][s.argmax()])))
    out = {}
    for cam in sorted({k[3] for k in keys}):
        mine = sorted(((s, p, g) for (c, g), (s, p) in best.items() if c == cam), reverse=True)
        seen = [s for s, _, _ in mine]
        bar = bar_at(seen, rate)
        said = [k for k in known if k.cam == cam and k.score > bar]
        hidden = [s for s in lookalikes if s.cam == cam]
        out[cam] = {
            "bar": bar if math.isfinite(bar) else None, "strangers": len(seen),
            # each stranger against a bar set without them: the honest count
            "strangers_named": sum(s > bar_at(seen[:i] + seen[i + 1:], rate) for i, s in enumerate(seen)),
            "known_visits": sum(k.cam == cam for k in known),
            "right": sum(k.right for k in said), "wrong": sum(not k.right for k in said),
            "lookalike_visits": len(hidden), "lookalikes_named": sum(s.score > bar for s in hidden),
            "top_unnamed": [{"group": g, "score": round(s, 3), "looks_like": p} for s, p, g in mine[:top]],
        }
    return out


def norm_gap(live: np.ndarray, saved: np.ndarray) -> Optional[dict]:
    """The quality length on the full-size frame against the same face's saved 160 px copy."""
    both = np.isfinite(live) & np.isfinite(saved)
    if not both.any():
        return None
    d = live[both] - saved[both]
    return {"pairs": int(both.sum()), "live_minus_saved_median": round(float(np.median(d)), 2),
            "p10": round(float(np.percentile(d, 10)), 2), "p90": round(float(np.percentile(d, 90)), 2)}


def run_live(a: argparse.Namespace) -> int:
    bundle = json.loads((a.bundle / "meta.json").read_text())
    if not bundle.get("live"):
        print("not a live bundle: export it with export.py --live")
        return 2
    meta = bundle["meta"]
    with np.load(a.bundle / "vec.npz") as vec, np.load(a.bundle / "ada.npz") as ada:
        clues, norm = {"facenet": vec["face"], "adaface": ada["emb"], "body": vec["body"]}, ada["qual"]
    saved = a.bundle / "ada_saved.npz"
    gap = None
    if saved.exists():
        with np.load(saved) as s:
            gap = norm_gap(norm, s["qual"])
    band = tuple(a.face_px) if a.face_px else None
    readable = {clue: np.isfinite(x[:, 0]) for clue, x in clues.items()}
    shared = np.logical_and.reduce(list(readable.values()))
    unread = {cam: {"crops": len(ix), **{clue: int((~ok[ix]).sum()) for clue, ok in readable.items()}}
              for cam in sorted({str(m["cam"]) for m in meta})
              for ix in [[i for i, m in enumerate(meta) if str(m["cam"]) == cam]]}

    def score(vectors: Dict[str, np.ndarray]) -> dict:
        return {clue: {str(r): live_report(meta, x, r, band, a.top) for r in STRANGER_RATES} for clue, x in vectors.items()}

    out = score(clues)
    same = score({clue: np.where(shared[:, None], x, np.nan) for clue, x in clues.items()})
    print(f"crops each clue could not read: {unread}")
    print(f"face size band {band or 'all'}; quality length, full frame against saved copy: {gap or 'not measured'}")
    for title, part in (("same crops", same), ("all it can read", out)):
        for clue, rate, cam, c in ((q, r, cam, c) for q, by in part.items() for r, cams in by.items() for cam, c in cams.items()):
            print(f"[{title}] {clue} bar at {rate} {cam}: right {c['right']}/{c['known_visits']} wrong {c['wrong']}; real strangers named "
                  f"{c['strangers_named']}/{c['strangers']}; lookalikes named {c['lookalikes_named']}/{c['lookalike_visits']}; "
                  f"bar {'none' if c['bar'] is None else round(c['bar'], 3)}")
    for cam, c in out["adaface"][str(STRANGER_RATES[1])].items():
        print(f"{cam}: best-scoring unnamed groups for Juniper: {[(t['group'], t['score']) for t in c['top_unnamed']]}")
    if a.json:
        # Counts only: group ids stay on the screen.
        slim, slim_same = ({clue: {r: {cam: {k: v for k, v in c.items() if k != "top_unnamed"} for cam, c in cams.items()}
                                   for r, cams in by_rate.items()} for clue, by_rate in part.items()} for part in (out, same))
        a.json.write_text(json.dumps({"live": True, "face_px": band, "norm_gap": gap, "unread": unread,
                                      "coverage": bundle.get("coverage"), "clues": slim,
                                      "clues_same_crops": slim_same}, indent=1))
    return 0


def load_bundle(d: Path, weighted: bool = False) -> Tuple[Visits, Dict[str, Dict[str, int]]]:
    """``weighted``: average a visit's AdaFace vectors by their own length (its quality sign)."""
    meta = json.loads((d / "meta.json").read_text())["meta"]
    with np.load(d / "vec.npz") as vec, np.load(d / "ada.npz") as ada:
        facenet, body, emb = vec["face"], vec["body"], ada["emb"]
        if weighted:
            emb = emb * ada["qual"][:, None]
    return build_visits(meta, facenet, emb, body), losses(meta, facenet, emb, body)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--weighted", action="store_true", help="weight AdaFace vectors by their length")
    ap.add_argument("--live", action="store_true", help="real strangers, from an export.py --live bundle")
    ap.add_argument("--face-px", type=float, nargs=2, metavar=("LO", "HI"), help="--live: only faces LO <= px < HI")
    ap.add_argument("--top", type=int, default=20, help="--live: how many unnamed groups to list per camera")
    a = ap.parse_args()
    if a.live:
        return run_live(a)
    v, lost = load_bundle(a.bundle, a.weighted)
    for cam, row in sorted(lost.items()):
        print(f"{cam}: {row}")
    if len(set(v.person.tolist())) < 3:
        print("nothing to evaluate: fewer than 3 people have a face")
        return 2
    both = [report(v), report(v, grouped=True)]
    r = both[0]
    print(f"{r['visits']} visits every clue could read, {r['people']} people, visits per person {r['visits_per_person']}; "
          f"{r['visits_adaface_could_not_read']} more had a face AdaFace could not read; true pairs {r['true_pairs']}")
    for pairs, clue, c in ((r["pairs"], k, c) for r in both for k, c in r["clues"].items()):
        print(f"[{pairs} pairs] "
              f"{clue}: right person first {c['right_person_first']}/{c['known_visits']}; "
              f"named right at 5% by person, 95% range {c['right_at_0.05_by_person_95']}")
        for mode in ("crossfit", "in_sample"):
            for rate, t in c[mode].items():
                print(f"  {mode:9s} bar at {rate}: right {t['right']}/{t['known_visits']} wrong {t['wrong']}; strangers named "
                      f"{t['strangers_named']}/{t['stranger_visits']} ({t['people_named_as_stranger']} people, "
                      f"per-person mean {t['strangers_named_per_person_mean']})")
                if mode == "crossfit":
                    for cam, b in t["by_camera"].items():
                        print(f"      {cam}: right {b['right']}/{b['known_visits']} ({b['right_matched_on_same_camera']} matched on the same "
                              f"camera) wrong {b['wrong']}; strangers named {b['strangers_named']}/{b['stranger_visits']} "
                              f"({b['people_named_as_stranger']} people)")
    if a.json:
        a.json.write_text(json.dumps({"losses": lost, "weighted": a.weighted, "reports": both}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

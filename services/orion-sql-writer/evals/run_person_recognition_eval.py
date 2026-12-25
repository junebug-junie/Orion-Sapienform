#!/usr/bin/env python3
"""Eval: is Orion learning who people are? (person learning, Phase 1)

docs/superpowers/specs/2026-10-20-walkway-person-learning-design.md,
"Acceptance checks". Leave-one-cluster-out over every cluster Juniper's
answers put in an album: the cluster's crops are removed from every album,
every bar is refitted without them, and the cluster is then guessed like an
unnamed one. Outcomes:

- correct accept: "probably <its own person>" (the cluster AND its person's
  other crops from the same days are held out, so clothes cannot carry it);
- WRONG accept: "probably <someone else>" -- the gate is zero of these;
- unsure: Orion would ask; reject: no person fits; no album: its person has
  no other cluster to learn from (cannot be recognised yet).

Also reported: street accepts, how many unnamed clusters get "probably X"
with the full album. An armed bar lets about alpha / people of the street
through by construction, so treat that number as likely wrong accepts until
answers confirm them. Alpha is split across labels that are one real person
(``not_a_person`` names excluded); face bars calibrate on the longer face
street (``face_candidate_days``). Per channel: cross-day separation, the AUC of genuine CLUSTER
scores (each of a person's clusters held out with every album crop from its
days) against impostor cluster scores (the street, other people, ruled-out
clusters), the populations the accept bar is fitted on. 0.5 = no better than
chance. A channel that only separates same-day clothes shows ~0.5 here.

Album rule is the live one (``desired_exemplars``: named clusters that pass
the purity split, plus "different" pictures as -1, plus "same" pictures as +1
unless --no-picture-same, the rule before 2026-11-24). READ ONLY on --live unless
--write, which inserts one ``vision_person_model_eval`` row. With a previous
row of a different model_version, the two are compared on the same clusters
with an exact McNemar test: a new version must be better at p < 0.05, not
just have a higher average.

    python evals/run_person_recognition_eval.py --live postgresql://postgres:...@localhost:55432/conjourney [--write]

Age-band veto (2026-11-13, docs/superpowers/specs/2026-11-13-person-age-band-soft-veto-design.md):
every held-out cluster is guessed twice in the same pass, veto off and veto on
(``person_bands`` from Juniper's stated ages; clusters on prior cameras
exempt, as live). The top-level counts are the veto-off arm (comparable with
older rows); ``age_veto`` holds both arms, how many wrong / right top guesses
the veto struck, and how many guesses it turned from wrong to right or right
to wrong. The gate needs 0 wrong accepts in BOTH arms, and the veto-on arm
must not name the right person less often than the veto-off arm.

Uniform veto (2026-12-24, docs/superpowers/specs/2026-11-24-walkway-clue-evidence-design.md):
``uniform_veto`` is the age-veto arm with the live uniform rule added. It holds the outcomes, each
person's median reading and kind (so a drift shows before it changes the rule), each bar with the days it rests on
(``bars``), each person's own spread (``spread``), the unnamed groups whose
question it drops or weakens and why, and ``own_days_since``: how often the rule speaks against the
right person on album days after it was tuned, each judged by the days before it. Reported, not part of the gate. The clue veto is not applied.

Self-check: each held-out group's scores are computed a second time by the plain rule.
So is what every bar is made of (``BarCheck``). A difference over 1e-9 fails the gate
(``scorer.self_check`` in the row names the groups and bars). Smaller ones are reported.

Exit: 0 = gate passed; 1 = wrong accepts or a failed self-check; 2 = nothing to evaluate.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import AbstractSet, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

# Before numpy is imported: on 96 cores a threaded OpenBLAS mostly spins on products
# this size (2026-12-23: this eval used 35 cores for hours). Set, not defaulted: a value
# the shell or cron already exports must not bring that back. The row's ``run`` says how
# many cores were really used.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[3]))

from app import vision_person_model as pm  # noqa: E402

# How many nearest album crops the scorer remembers per crop (pm.Scorer): speed only,
# never the result. A held-out cluster rarely removes this many of a crop's nearest.
NEIGHBOURS = 32
SELF_CHECK_TOLERANCE = 1e-9
# The uniform rule was tuned on answers up to 2026-12-24. Its cost is judged on album days from here on: a group
# on a camera on a day counts once, at least this many, at most this share held against the right person.
# (Answered cards cannot judge it: a question the rule drops is never asked, so it is never answered.)
UNIFORM_JUDGED_FROM = "2026-12-25"
UNIFORM_MIN_OWN_DAYS, UNIFORM_MAX_OWN_COST, UNIFORM_COST_LUCK = 20, 0.05, 0.01


def auc(pos: Sequence[float], neg: Sequence[float]) -> Optional[float]:
    """P(random genuine > random impostor), ties count half."""
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar: b, c = discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _finite(x: float):
    """JSON (and so the jsonb row) has no infinity."""
    return x if math.isfinite(x) else "a score is missing on one side"


def _apart(a: Sequence[float], b: Sequence[float]) -> float:
    """Largest gap between two score lists in rank order; infinite when one has more scores."""
    if len(a) != len(b):
        return math.inf
    return max((abs(x - y) for x, y in zip(sorted(a), sorted(b))), default=0.0)


def uniform_own_days(days: Sequence[pm.UniformDay], since: str = UNIFORM_JUDGED_FROM,
                     exempt_streams: AbstractSet[str] = frozenset()) -> dict:
    """How often the uniform rule would speak against the right person, on album group-days from ``since`` on.

    Each is judged by what the album held BEFORE that day: with later days in the bar, a person who starts to
    dress differently would lift their own bar and the cost would never show. Only days the rule could speak
    about are counted. A person (or all together) with enough of them fails when their share is over the
    limit by more than luck explains."""
    rows: Dict[str, dict] = {}
    bars: Dict[Tuple[str, str, str], Optional[Tuple[str, float]]] = {}
    for name, stream, day, v in sorted(days, key=lambda d: (d[0], d[2], d[1])):     # oldest day first, on any camera
        if day < since or stream in exempt_streams:
            continue
        key = (name, stream, day)
        if key not in bars:
            bars[key] = pm.uniform_bar(name, stream, [d for d in days if d[2] < day])
        if bars[key] is None:
            continue
        why, bar = bars[key]
        row = rows.setdefault(name, {"why": why, "group_days": 0, "held_against": 0})
        row["why"] = why                       # their kind as of their newest judged day
        row["group_days"] += 1
        row["held_against"] += v < bar if why == "no_uniform" else v > bar

    def verdict(n: int, lost: int) -> str:
        if n < UNIFORM_MIN_OWN_DAYS:
            return "too few days"
        p = UNIFORM_MAX_OWN_COST
        # In logs: the window never closes, and math.comb of 1,030 days no longer fits a float.
        luck = sum(math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                            + k * math.log(p) + (n - k) * math.log1p(-p)) for k in range(lost, n + 1))
        return "costs too much" if lost / n > p and luck < UNIFORM_COST_LUCK else "ok"

    for row in rows.values():
        row["verdict"] = verdict(row["group_days"], row["held_against"])
    n, lost = (sum(r[k] for r in rows.values()) for k in ("group_days", "held_against"))
    seen = {verdict(n, lost), *(r["verdict"] for r in rows.values())}
    return {"since": since, "group_days": n, "held_against_right_person": lost, "by_person": rows,
            "over_the_limit": sorted(name for name, r in rows.items() if r["verdict"] == "costs too much"),
            "verdict": next(v for v in ("costs too much", "ok", "too few days") if v in seen)}


def uniform_bars(days: Sequence[pm.UniformDay], exempt_streams: AbstractSet[str] = frozenset()) -> List[dict]:
    """One row per person and camera the rule can speak about: the bar, and whose days it rests on."""
    out = []
    cameras = {d[1] for d in days} - set(exempt_streams)
    for name, stream in sorted((n, s) for n in {d[0] for d in days} for s in cameras):   # also where they have no days
        found = pm.uniform_pools(name, stream, days)
        if found is None:
            continue
        _wears, ref, own = found
        why, bar = pm.uniform_bar(name, stream, days)
        others: Dict[str, int] = {}
        for n, _v in ref:
            others[n] = others.get(n, 0) + 1
        out.append({"name": name, "camera": stream, "why": why, "bar": round(bar, 4), "reference_days": len(ref),
                    "reference_days_by_person": others, "own_days": len(own)})
    return out


def uniform_spread(days: Sequence[pm.UniformDay]) -> Dict[str, dict]:
    """name -> camera -> {days, low, median, high}: 5%, 50% and 99% of that person's own readings there."""
    import numpy as np

    by: Dict[Tuple[str, str], List[float]] = {}
    for name, stream, _day, v in days:
        by.setdefault((name, stream), []).append(v)
    out: Dict[str, dict] = {}
    for (name, stream), vs in sorted(by.items()):
        low, mid, high = (round(float(q), 4) for q in np.quantile(vs, [pm.UNIFORM_WEARER_Q, 0.5, pm.UNIFORM_STREET_Q]))
        out.setdefault(name, {})[stream] = {"days": len(vs), "low": low, "median": mid, "high": high}
    return out


class BarCheck:
    """Are the scores a bar is made of, and the bounds they give, what they should be?

    - full album: every bar's own-visit and impostor scores (other people, ruled-out
      groups, the street) one group at a time by the plain rule;
    - each held-out album: one bar of the person whose crops were held out (the channels
      take turns), by full products instead of remembered neighbours. All three channels
      cost another 200 s of a core; the plain rule here would cost what this eval cost
      before (hours).

    ``max_bound_difference`` is over the accept bound BEFORE the arming rules, so it says
    something on a night with no armed bar, and over the reject bound."""

    def __init__(self, album: dict, cfg: pm.PersonModelConfig, street: dict, face_street: dict,
                 not_people: AbstractSet[str], scorer: pm.Scorer):
        self.album, self.cfg, self.street, self.face_street = album, cfg, street, face_street
        self.not_people, self.scorer = not_people, scorer
        self.full = pm.Scorer(album, cfg, street, face_street)          # no neighbours: full products
        self.out = {k: {"bars": 0, "scores_compared": 0, "max_score_difference": 0.0, "max_bound_difference": 0.0}
                    for k in ("full_album_plain_rule", "held_out_full_products")}
        self.off: List[str] = []
        self._turn = 0

    def _pool(self, channel: str) -> dict:
        return self.face_street if channel == "face" else self.street

    def _compare(self, kind: str, name: str, album: dict, fit: pm.Fit, own: List[float], impostor: List[float],
                 reject_below: Optional[float]) -> None:
        alpha = self.cfg.alpha / pm.people_count(album, self.cfg, self.not_people)
        scores = max(_apart(fit.genuine_clusters, own), _apart(fit.impostor_clusters, impostor))
        bounds = 0.0
        for a, b in ((pm.conformal_accept_at(fit.impostor_clusters, alpha), pm.conformal_accept_at(impostor, alpha)),
                     (fit.bar.reject_below, reject_below)):
            bounds = max(bounds, math.inf if (a is None) != (b is None) else abs((a or 0.0) - (b or 0.0)))
        o = self.out[kind]
        o["bars"] += 1
        o["scores_compared"] += len(own) + len(impostor)
        o["max_score_difference"] = max(o["max_score_difference"], scores)
        o["max_bound_difference"] = max(o["max_bound_difference"], bounds)
        if max(scores, bounds) > SELF_CHECK_TOLERANCE:
            self.off.append(name)

    def held_out(self, cid: str, person: str, album: dict) -> None:
        has = [ch for ch in pm.CHANNELS if any(ch in c.vecs for c in album[person][1])]
        if not has:
            return
        ch = has[self._turn % len(has)]
        self._turn += 1
        a, b = (pm.fit_bar(person, ch, album, self.cfg, self._pool(ch), self.not_people, s)
                for s in (self.scorer, self.full))
        self._compare("held_out_full_products", f"{cid} {person} {ch}", album, a,
                      b.genuine_clusters, b.impostor_clusters, b.bar.reject_below)

    def full_album(self) -> None:
        def by_cluster(crops) -> Dict[str, List[pm.Crop]]:
            out: Dict[str, List[pm.Crop]] = {}
            for c in crops:
                out.setdefault(c.cluster, []).append(c)
            return out

        for person, pols in self.album.items():
            own, ruled = by_cluster(pols.get(1, [])), by_cluster(pols.get(-1, []))
            named = by_cluster(c for p, other in self.album.items() if p != person for c in other.get(1, []))
            for ch in pm.CHANNELS:
                if not any(ch in c.vecs for c in pols.get(1, [])):
                    continue
                groups = [*named.values(), *ruled.values(),
                          *(cs for cid, cs in self._pool(ch).items() if cid not in own and cid not in ruled)]
                visits = []
                for cs in own.values():
                    days = {c.day for c in cs}
                    rest = {person: {**pols, 1: [c for c in pols[1] if c.day not in days]}}
                    visits.append(pm.score_cluster(cs, person, ch, rest, self.cfg))
                impostor = [pm.score_cluster(cs, person, ch, self.album, self.cfg) for cs in groups]
                fit = pm.fit_bar(person, ch, self.album, self.cfg, self._pool(ch), self.not_people, self.scorer)
                # The reject bound is made of single crops, not groups: full products here too.
                reject = pm.fit_bar(person, ch, self.album, self.cfg, self._pool(ch), self.not_people, self.full).bar
                self._compare("full_album_plain_rule", f"full album {person} {ch}", self.album, fit,
                              [s for s in visits if s is not None], [s for s in impostor if s is not None],
                              reject.reject_below)

    def report(self) -> dict:
        return {**{k: {n: _finite(v) for n, v in o.items()} for k, o in self.out.items()}, "bars_off": self.off}


def evaluate(album: Dict[str, Dict[int, List[pm.Crop]]], cfg: pm.PersonModelConfig,
             street: Dict[str, List[pm.Crop]], face_street: Optional[Dict[str, List[pm.Crop]]] = None,
             not_people: AbstractSet[str] = frozenset(), person_bands: Optional[Dict[str, str]] = None,
             veto_exempt_streams: AbstractSet[str] = frozenset(),
             blocked: Optional[Dict[str, AbstractSet[str]]] = None) -> dict:
    """``blocked``: names Juniper ruled out per group, as live. Used only for the list of street groups the
    uniform rule speaks against; the older counts stay comparable with older rows."""
    face_street = street if face_street is None else face_street
    clusters: Dict[str, Tuple[str, List[pm.Crop]]] = {}
    for person, pol in album.items():
        for c in pol.get(1, []):
            clusters.setdefault(c.cluster, (person, []))[1].append(c)
    per_cluster = {}
    counts = {"correct_accept": 0, "wrong_accept": 0, "unsure": 0, "unsure_right_person": 0,
              "reject": 0, "no_album": 0}
    on_counts = dict(counts)
    veto = {"clusters_with_band": 0, "clusters_struck": 0, "struck_wrong_top_guess": 0,
            "struck_right_top_guess": 0, "wrong_to_right": 0, "right_to_wrong": 0, "all_struck": 0}

    def bands_for(cl: Dict[str, List[pm.Crop]]) -> Dict[str, str]:
        if not person_bands:
            return {}
        return {c: b for c, b in pm.cluster_age_bands(cl).items()
                if pm.cluster_stream(cl[c]) not in veto_exempt_streams}

    # Uniform veto arm: every album group's days once, so a held-out album is a filter and not a new read.
    # A failure here (stale text vectors, say) costs this report and never the row: live fails open too.
    uni_error: List[str] = []

    def guarded(work, otherwise):
        if not uni_error:
            try:
                return work()
            except Exception as exc:  # noqa: BLE001
                uni_error.append(str(exc)[:200])
        return otherwise

    uniform_by_group = guarded(lambda: {
        (p, cid): pm.uniform_days({p: {1: [c for c in pol.get(1, []) if c.cluster == cid]}}, not_people)
        for p, pol in album.items() for cid in {c.cluster for c in pol.get(1, [])}}, {})
    uniform_all = [d for ds in uniform_by_group.values() for d in ds]
    uni_counts = dict(counts)
    uni = {"held_against_right_guess": 0, "held_against_wrong_guess": 0, "dropped": 0, "weakened": 0}

    def uniform_reads(cl: Dict[str, List[pm.Crop]]) -> Dict[str, float]:
        reads = {c: pm.uniform_mean(cs) for c, cs in cl.items()
                 if pm.cluster_stream(cs) not in veto_exempt_streams}
        return {c: r for c, r in reads.items() if r is not None}

    def outcome_of(guess: List[dict], truth: str) -> str:
        if not guess:
            return "reject"
        if guess[0]["band"] == "accept":
            return "correct_accept" if guess[0]["person_label"] == truth else "wrong_accept"
        return "unsure"
    # One scorer for every held-out album: only what a held-out cluster changes is redone.
    scorer = pm.Scorer(album, cfg, street, face_street, neighbours=NEIGHBOURS)
    # Every held-out group is also scored by the plain rule (pm.score_cluster), one
    # person at a time, against the same held-out album: the look-up must never be wrong quietly.
    check = {"scores_compared": 0, "max_difference": 0.0, "groups_off": []}
    bar_check = BarCheck(album, cfg, street, face_street, not_people, scorer)

    def self_check(cid: str, crops: List[pm.Crop], held: dict, bars: dict) -> None:
        off = 0.0
        for person in held:
            ch = pm.pick_channel(crops, person, bars, held, cfg)
            if ch is None:
                continue
            fast = scorer.cluster_score(crops, person, ch, held)
            plain = pm.score_cluster(crops, person, ch, held, cfg)
            check["scores_compared"] += 1
            off = max(off, math.inf if (fast is None) != (plain is None) else abs((fast or 0.0) - (plain or 0.0)))
        check["max_difference"] = max(check["max_difference"], off)
        if off > SELF_CHECK_TOLERANCE:
            check["groups_off"].append(cid)

    for cid, (truth, crops) in sorted(clusters.items()):
        # Hold out the cluster AND every crop of its person from the same days
        # (same clothes), as fit_bar's own gate does.
        days = {c.day for c in crops}
        held = {p: {pol: [c for c in cs if c.cluster != cid and not (p == truth and c.day in days)]
                    for pol, cs in pols.items()}
                for p, pols in album.items()}
        held = {p: pols for p, pols in held.items() if pols.get(1)}
        if truth not in held:
            counts["no_album"] += 1
            on_counts["no_album"] += 1
            uni_counts["no_album"] += 1
            per_cluster[cid] = {"truth": truth, "outcome": "no_album"}
            continue
        bars = pm.fit_all(held, cfg, street, face_street, not_people, scorer)
        newest = sorted(crops, key=lambda c: c.day, reverse=True)[:pm.ATTRIBUTION_CROPS]
        guess = pm.attribute({cid: newest}, held, bars, {}, cfg, scorer=scorer)
        self_check(cid, newest, held, bars)
        bar_check.held_out(cid, truth, held)
        outcome = outcome_of(guess, truth)
        if outcome == "unsure":
            counts["unsure_right_person"] += guess[0]["person_label"] == truth
        counts[outcome] += 1
        per_cluster[cid] = {"truth": truth, "outcome": outcome,
                            "guess": guess[0] if guess else None}
        # Veto-on arm: same held-out album and bars, only the age-band veto added.
        cbands = bands_for({cid: newest})
        trace: Dict[str, List[str]] = {}
        g_on = pm.attribute({cid: newest}, held, bars, {}, cfg, person_bands=person_bands,
                            cluster_bands=cbands, veto_trace=trace, scorer=scorer) if cbands else guess
        o_on = outcome_of(g_on, truth)
        if o_on == "unsure":
            on_counts["unsure_right_person"] += g_on[0]["person_label"] == truth
        on_counts[o_on] += 1
        # Uniform veto on top of that, as live: same held-out album, bars and age bands.
        held_days = [d for (p, c), ds in uniform_by_group.items() if c != cid
                     for d in ds if not (p == truth and d[2] in days)]
        why: Dict[str, Tuple[str, str]] = {}
        g_uni = guarded(lambda: pm.attribute(
            {cid: newest}, held, bars, {}, cfg, person_bands=person_bands, cluster_bands=cbands,
            uniforms=(uniform_reads({cid: newest}), held_days), uniform_trace=why, scorer=scorer), g_on) if g_on else g_on
        o_uni = outcome_of(g_uni, truth)
        if o_uni == "unsure":
            uni_counts["unsure_right_person"] += g_uni[0]["person_label"] == truth
        uni_counts[o_uni] += 1
        if why:
            uni["held_against_right_guess" if why[cid][0] == truth else "held_against_wrong_guess"] += 1
            uni["weakened" if g_uni else "dropped"] += 1
            per_cluster[cid]["uniform_veto"] = {"name": why[cid][0], "why": why[cid][1], "outcome": o_uni}
        veto["clusters_with_band"] += bool(cbands)
        if trace:
            veto["clusters_struck"] += 1
            veto["all_struck"] += not g_on
            top = guess[0]["person_label"] if guess else None
            if top in trace.get(cid, []):
                veto["struck_right_top_guess" if top == truth else "struck_wrong_top_guess"] += 1
            right_off = bool(guess) and guess[0]["person_label"] == truth
            right_on = bool(g_on) and g_on[0]["person_label"] == truth
            veto["wrong_to_right"] += (not right_off) and right_on
            veto["right_to_wrong"] += right_off and not right_on
            per_cluster[cid]["age_veto"] = {"struck": trace[cid], "outcome": o_on,
                                            "guess": g_on[0]["person_label"] if g_on else None}
    bar_check.full_album()
    check_ok = not check["groups_off"] and not bar_check.off
    separation = {}
    for ch in pm.CHANNELS:
        gen, imp, accept_bars = [], [], 0
        for person in album:
            if any(ch in c.vecs for c in album[person].get(1, [])):
                fit = pm.fit_bar(person, ch, album, cfg, face_street if ch == "face" else street, not_people,
                                 scorer)
                gen += fit.genuine_clusters
                imp += fit.impostor_clusters
                accept_bars += fit.bar.accept_at is not None
        separation[ch] = {"cross_day_cluster_auc": auc(gen, imp), "n_genuine_clusters": len(gen),
                          "n_impostor_clusters": len(imp), "people_with_accept_bar": accept_bars}
    # Street accepts: guesses "probably X" on unnamed clusters with the full
    # album. About alpha / people of the street clears an armed bar by
    # construction, so read this as the bar's likely wrong-accept count until
    # Juniper's answers say otherwise.
    full_bars = pm.fit_all(album, cfg, street, face_street, not_people, scorer)
    street_guess = pm.attribute(street, album, full_bars, {}, cfg, scorer=scorer)
    street_accepts: Dict[str, int] = {}
    for g in street_guess:
        if g["band"] == "accept":
            street_accepts[g["person_label"]] = street_accepts.get(g["person_label"], 0) + 1
    scored = len(clusters) - counts["no_album"]
    street_bands = bands_for(street)
    street_on = pm.attribute(street, album, full_bars, {}, cfg, person_bands=person_bands,
                             cluster_bands=street_bands, scorer=scorer) if street_bands else street_guess
    veto.update({"enabled": bool(person_bands), "people_with_stated_band": len(person_bands or {}),
                 "exempt_streams": sorted(veto_exempt_streams), "on": on_counts,
                 "street_accepts_on": sum(1 for g in street_on if g["band"] == "accept"),
                 "street_clusters_with_band": len(street_bands),
                 # acceptance check: the veto must not cost right top guesses overall
                 "unsure_right_not_lower": on_counts["unsure_right_person"] >= counts["unsure_right_person"]})

    def uniform_report() -> dict:
        reads, street_why = uniform_reads(street), {}
        guesses = pm.attribute(street, album, full_bars, blocked or {}, cfg, person_bands=person_bands,
                               cluster_bands=street_bands, uniforms=(reads, uniform_all), uniform_trace=street_why,
                               scorer=scorer)
        standing = {g["individual_id"]: g["person_label"] for g in guesses}
        streams = {c: pm.cluster_stream(cs) for c, cs in street.items()}
        could = {c for c, s in streams.items() if s not in veto_exempt_streams}
        named = {c: n for c, n in {**standing, **{c: n for c, (n, _w) in street_why.items()}}.items() if c in could}
        return {"on": uni_counts, "people": pm.uniform_kinds(uniform_all),
                # The live counts, worked out again here in a row that outlives the container's log. Every group unread
                # means blind; judged and none listed under "street" means nothing to say. Not proof that live is on.
                "street_groups": len(could), "street_unread": len(could - set(reads)), "street_guesses": len(named),
                "street_judged": pm.uniform_judged(named.items(), reads, streams, uniform_all),
                "street": [{"individual_id": c, "name": n, "why": w, "effect": "weakened" if c in standing else "dropped"}
                           for c, (n, w) in sorted(street_why.items())],
                "bars": uniform_bars(uniform_all, veto_exempt_streams), "spread": uniform_spread(uniform_all),
                "own_days_since": uniform_own_days(uniform_all, exempt_streams=veto_exempt_streams)}

    uni.update(guarded(uniform_report, {}))
    return {
        "model_version": pm.MODEL_VERSION, "alpha": cfg.alpha, "top_k": cfg.top_k,
        "fallback_channel": cfg.fallback_channel, "people": len(album), "clusters": len(clusters),
        "split_people": pm.people_count(album, cfg, not_people), "not_people": sorted(not_people),
        "street_clusters": len(street), "face_street_clusters": len(face_street),
        "face_candidate_days": cfg.face_candidate_days, "alpha_split_people_only": cfg.alpha_split_people_only,
        **counts,
        "correct_accept_rate": round(counts["correct_accept"] / scored, 4) if scored else None,
        "unsure_rate": round(counts["unsure"] / scored, 4) if scored else None,
        "separation": separation, "per_cluster": per_cluster,
        "street_accepts": sum(street_accepts.values()), "street_accepts_by_person": street_accepts,
        "street_unsure": sum(1 for g in street_guess if g["band"] == "unsure"),
        "age_veto": veto, "uniform_veto": {"error": uni_error[0]} if uni_error else uni,
        "scorer": {**scorer.counts, "self_check": {**check, "max_difference": _finite(check["max_difference"]),
                                                   "bars": bar_check.report(), "ok": check_ok}},
        "gate_passed": (check_ok and counts["wrong_accept"] == 0 and on_counts["wrong_accept"] == 0
                        and veto["unsure_right_not_lower"]),
    }


def run_cost(wall_start: float, cpu_start: float) -> dict:
    """What the run really used. ``cores_used`` far above 1 = the thread cap did not hold."""
    wall, cpu = time.monotonic() - wall_start, time.process_time() - cpu_start
    return {"wall_sec": round(wall, 1), "cpu_sec": round(cpu, 1), "cores_used": round(cpu / max(wall, 1e-9), 2),
            "process_threads": len(os.listdir("/proc/self/task")),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS")}


def compare_previous(conn, metrics: dict) -> Optional[dict]:
    from sqlalchemy import text

    if conn.execute(text("SELECT to_regclass('vision_person_model_eval')")).scalar() is None:
        return None
    row = conn.execute(text(
        "SELECT model_version, metrics FROM vision_person_model_eval WHERE model_version <> :v "
        "ORDER BY ran_at DESC LIMIT 1"), {"v": metrics["model_version"]}).fetchone()
    if row is None:
        return None
    prev = row[1].get("per_cluster", {})
    common = sorted(set(prev) & set(metrics["per_cluster"]))
    ok = lambda d: d["outcome"] == "correct_accept"  # noqa: E731
    b = sum(1 for c in common if ok(metrics["per_cluster"][c]) and not ok(prev[c]))
    c_ = sum(1 for c in common if ok(prev[c]) and not ok(metrics["per_cluster"][c]))
    p = mcnemar_p(b, c_)
    return {"previous_version": row[0], "common_clusters": len(common), "new_only_right": b,
            "previous_only_right": c_, "mcnemar_p": round(p, 4), "better": b > c_ and p < 0.05}


def main(argv: Optional[Sequence[str]] = None) -> int:
    from sqlalchemy import create_engine, text

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--live", required=True)
    ap.add_argument("--write", action="store_true", help="insert one vision_person_model_eval row")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--fallback-channel", default="body")
    ap.add_argument("--tz", default="America/Denver")
    ap.add_argument("--face-candidate-days", type=float, default=pm.PersonModelConfig.face_candidate_days)
    ap.add_argument("--no-age-veto", action="store_true", help="skip the veto-on arm")
    ap.add_argument("--split-all-labels", action="store_true",
                    help="split alpha across every album label (the pre-v2 rule)")
    ap.add_argument("--no-picture-same", action="store_true",
                    help="leave confirmed ('same') pictures out of the album (the pre-2026-11-24 rule)")
    args = ap.parse_args(argv)
    wall, cpu = time.monotonic(), time.process_time()
    cfg = pm.PersonModelConfig(alpha=args.alpha, top_k=args.top_k, fallback_channel=args.fallback_channel,
                               local_tz=args.tz, face_candidate_days=args.face_candidate_days,
                               alpha_split_people_only=not args.split_all_labels)
    tz = ZoneInfo(args.tz)
    engine = create_engine(args.live)
    with engine.connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        rows, stats = pm.desired_exemplars(conn, tz, picture_same=not args.no_picture_same)
        ex = [(r["person"], r["crop_id"], r["polarity"]) for r in rows]
        album = pm.build_album(ex, pm.regroup_confirmed_orphans(conn, pm.load_crops_by_id(conn, (r[1] for r in ex), tz)))
        if not album:
            print(json.dumps({"verdict": "nothing to evaluate", **stats}))
            return 2
        street, face_street = pm.street_pools(conn, datetime.now(timezone.utc), cfg, tz)
        not_people = pm.not_a_person_names(conn) if cfg.alpha_split_people_only else frozenset()
        person_bands = ({} if args.no_age_veto else
                        pm.load_person_age_bands(conn, datetime.now(timezone.utc), cfg.age_answer_max_age_days))
        exempt = pm.veto_exempt_streams(pm._camera_priors())   # live: no veto on a camera with a prior
        metrics = evaluate(album, cfg, street, face_street, not_people, person_bands, exempt, pm._blocked(conn))
        metrics["album"] = {**stats, "exemplars": len(ex)}
        metrics["vs_previous"] = compare_previous(conn, metrics)
    metrics["run"] = run_cost(wall, cpu)
    summary = {k: v for k, v in metrics.items() if k != "per_cluster"}
    print(json.dumps(summary, indent=2, default=str))
    if args.write:
        with engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO vision_person_model_eval (run_id, model_version, ran_at, metrics) "
                "VALUES (:r, :v, :t, CAST(:m AS jsonb))"),
                {"r": f"eval-{uuid.uuid4().hex}", "v": pm.MODEL_VERSION, "t": datetime.now(timezone.utc),
                 "m": json.dumps(metrics, default=str)})
    return 0 if metrics["gate_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

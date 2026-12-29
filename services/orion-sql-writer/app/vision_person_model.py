"""Walkway person learning, Phase 1: albums, learned bars, guesses.

Orion learns who people are from Juniper's answers. Each named person gets an
album of crops (+1 "this is them", -1 "this is not them"), built only from her
answers. Per person and channel (face | body | osnet) a confidence bar is
fitted from the album itself:

- a cluster's score for a person: the MEDIAN over its crops of each crop's
  mean top-k cosine to that person's +1 album (album crops of the same
  cluster left out), lowered when a -1 crop is closer than the nearest +1;
- ``accept_at``: conformal bound on false accepts at ``alpha``, fitted on
  CLUSTER scores of everyone who is not this person: the street (every
  unnamed recent cluster), other named people's clusters, and clusters with
  crops Juniper said are not them. The street is the population a guess is
  made on; calibrating only on the other named people let ~9% of street
  clusters through on live data (2026-10-20). Unnamed clusters that really
  are the person only raise the bar (conservative). A cluster is accepted
  when its score is above the bound;
- the street is both what the bar is fitted on and what is guessed on, so
  about alpha of street clusters clear any armed bar. alpha is therefore
  split across people (Bonferroni: alpha / number of people), and a bar is
  armed only when at least ``MIN_GENUINE_CLUSTERS`` of the person's own
  clusters, each held out together with every album crop from its days,
  exist and at least half of them score above it: the person must beat the
  street across days, not once by luck. A channel that only matches same-day
  clothes accepts nobody. "Number of people" counts only labels that are one
  real person: a name whose ``person`` row is ``not_a_person`` (a decoration,
  a role like a delivery company, a pair named together; set in the Hub People
  panel) keeps its album, its reject bound and its ``unsure`` guesses, and its
  clusters stay impostors for everyone else, but it never gets an accept bar:
  "probably <a pair of known people>" would name known people, and the split
  only covers labels that can accept (2026-11-03);
- the face channel's street is longer (``face_candidate_days``, 90) than the
  body/osnet street (``candidate_days``, 30): faces are rare, and an accept
  bound at alpha / people needs about people / alpha impostor clusters with
  faces. Guesses are still made on the 30-day street only (2026-11-03);
- ``reject_below``: alpha-quantile of cross-day genuine CROP scores (needs
  >= 19). Crops of one cluster are correlated, so that n is nominal; the
  bar is applied to a cluster median against the full album, which only
  makes rejects rarer (conservative).

A picture Juniper confirmed is the person (a ``same`` picture verdict, e.g.
"Yes, that's X" on a walkway story card) is a +1 for the group's name on its
own (source ``picture_same``), even when the group looks like two people and so
adds nothing as a whole; never twice for a picture the group already counts,
never for a picture she said is not X (2026-11-24).

A person with no armed bar still gets ``unsure`` guesses: those are the
input to the capped "Is this X?" asks, the way albums grow.

Three bands: accept ("probably X"), unsure (ask), reject (not X). A guess
never writes ``vision_individual.label``.

Design: docs/superpowers/specs/2026-10-20-walkway-person-learning-design.md.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import AbstractSet, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from orion.person_model.picture_verdicts import overridden_sql

logger = logging.getLogger("sql-writer.vision_person_model")

MODEL_VERSION = "median-topk-street-v2-people-split-face90"
CHANNELS = ("face", "body", "osnet")
# picture_same: a picture Juniper confirmed is the named person (a "same" picture
# verdict, e.g. "Yes, that's X" on a walkway story card). Always reconciled, so
# turning VISION_PERSON_PICTURE_SAME_POSITIVES off revokes every such row.
PICTURE_SAME_SOURCE = "picture_same"
# Her answers in the Hub's sitting (vision_belief_check): this visit is that person, or it is not.
VISIT_RIGHT_SOURCE, VISIT_WRONG_SOURCE = "visit_right", "visit_wrong"
RECONCILED_SOURCES = ("cluster_label", "pair_same", "picture_different", PICTURE_SAME_SOURCE, VISIT_RIGHT_SOURCE, VISIT_WRONG_SOURCE)
PEOPLE_KINDS = ("person", "man", "woman", "child", "kid")
PERSON_TABLES = ("vision_person_exemplar", "vision_person_bar", "vision_person_attribution",
                 "vision_person_model_eval")
# Purity: a cluster needs this many body vectors before a 2-way split is meaningful.
PURITY_MIN_CROPS = 4
# Crops per unnamed cluster that are scored (newest first).
ATTRIBUTION_CROPS = 20
# An accept bar is armed only with this many held-out own clusters, at least half above it.
MIN_GENUINE_CLUSTERS = 3
# A camera prior names a guess only for a person who is at least this much of who
# is usually there (attribute; config/person_model/camera_priors.*.yaml).
PRIOR_DOMINANCE = 0.5


@dataclass(frozen=True)
class PersonModelConfig:
    alpha: float = 0.05
    top_k: int = 3
    fallback_channel: str = "body"
    candidate_days: float = 30.0
    local_tz: str = "America/Denver"
    # Face bars are fitted on unnamed clusters seen this many days back (faces
    # are rare). <= candidate_days = the face channel uses the guess street.
    face_candidate_days: float = 90.0
    # Split alpha only across labels that are one real person (not the
    # ``not_a_person`` names). False = split across every album label.
    alpha_split_people_only: bool = True
    # Age-band veto (orion/vision/age_band.py): drop a candidate whose stated age
    # band (Juniper's person_fact answer) confidently disagrees with the cluster's
    # read. Never names anyone; never on a camera with a prior.
    age_veto_enabled: bool = True
    # Only age answers newer than this count: a child grows past the band.
    age_answer_max_age_days: float = 730.0
    # Object-clue veto (docs/superpowers/specs/2026-11-24-walkway-clue-evidence-design.md,
    # patch 3): a stroller / dog box next to the person, per passage. When the GUESSED
    # person's album passages almost never show a clue the cluster shows, the guess is
    # dropped (unsure -> no guess) or weakened (accept -> unsure). Never changes the name;
    # never on a camera with a prior.
    clue_veto_enabled: bool = True
    clue_kinds: Tuple[str, ...] = ("stroller", "dog")
    # ln odds against the candidate before it is dropped (2.3 = 10:1).
    clue_veto_llr: float = 2.3
    # A person's clue rates count only with this many album passages.
    clue_min_passages: int = 10
    # Uniform veto (orion/vision/uniform_read.py; same design page): a person who wears a
    # work uniform in their album is not asked about over somebody in street clothes, and the
    # other way round. Same limits as the clue veto: never names, never on a camera with a prior.
    uniform_veto_enabled: bool = True
    # Each picture Juniper confirmed with a "same" verdict is a +1 example for
    # the group's name, even when the group looks like two people. False = only
    # whole named groups teach positives (the rule before 2026-11-24).
    picture_same_positives: bool = True


@dataclass(frozen=True)
class Crop:
    crop_id: str
    cluster: str
    day: str                      # local date, "YYYY-MM-DD"
    vecs: Dict[str, np.ndarray]   # channel -> unit vector (channels the crop has)
    stream: str = ""              # camera stream id ("" = unknown)
    body_model: str = ""          # embedding_model_id of the body vector ("" = unknown / NULL)


@dataclass(frozen=True)
class Bar:
    person: str
    channel: str
    accept_at: Optional[float]
    reject_below: Optional[float]
    n_genuine: int
    n_impostor: int


# --- pure maths -------------------------------------------------------------------------------------


def unit(v: Sequence[float]) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    return a / n if n > 0 else a


def conformal_accept_at(impostor: Sequence[float], alpha: float) -> Optional[float]:
    """The ceil((1-a)(n+1))-th smallest impostor score: a new impostor scores
    above it with probability <= a. None when there are too few scores."""
    n = len(impostor)
    k = math.ceil((1.0 - alpha) * (n + 1))
    if k > n:
        return None
    return float(sorted(impostor)[k - 1])


def conformal_reject_below(genuine: Sequence[float], alpha: float) -> Optional[float]:
    """The floor(a(n+1))-th smallest genuine score: a new genuine scores below
    it with probability <= a. None when there are too few scores."""
    n = len(genuine)
    k = math.floor(alpha * (n + 1))
    if k < 1:
        return None
    return float(sorted(genuine)[k - 1])


def band(score: float, bar: Bar) -> str:
    if bar.accept_at is not None and score > bar.accept_at:
        return "accept"
    if bar.reject_below is not None and score < bar.reject_below:
        return "reject"
    return "unsure"


def split_cosine(vectors: Sequence[np.ndarray], iters: int = 20) -> Optional[float]:
    """2-means split of unit vectors; cosine between the two halves' centroids.
    None when there are too few vectors or one half is under 2."""
    if len(vectors) < PURITY_MIN_CROPS:
        return None
    x = np.stack(vectors)
    a, b = x[0], x[int(np.argmin(x @ x[0]))]
    g = None
    for _ in range(iters):
        g = (x @ a) >= (x @ b)
        if g.sum() < 2 or (~g).sum() < 2:
            return None
        a, b = unit(x[g].mean(axis=0)), unit(x[~g].mean(axis=0))
    return float(a @ b)


def same_sighting_floor(groups: Iterable[Sequence[np.ndarray]], pct: float = 10.0) -> Optional[float]:
    """The pct-th percentile of crop-vs-crop cosines inside one sighting (the
    same person seconds apart): two halves of a cluster less alike than this
    look like two people."""
    sims: List[float] = []
    for vs in groups:
        if len(vs) < 2:
            continue
        m = np.stack(vs)
        s = m @ m.T
        sims.extend(s[np.triu_indices(len(vs), 1)].tolist())
    if len(sims) < 20:
        return None
    return float(np.percentile(sims, pct))


# Scores are rounded to this many decimals. The accept bar IS the score of one street
# group and the test is "above it", but the last bits of a matrix product change with how
# the pictures are batched. A pass that fits and guesses with one Scorer reads the same
# stored score twice, so it is safe anyway; rounding makes a wrong side of the bar very
# rare when the fit and the guess use two.
SCORE_DECIMALS = 12


def _combine(mean: np.ndarray, best: np.ndarray, neg_best: np.ndarray) -> np.ndarray:
    """One crop's score: the mean of its top-k cosines to the +1 album, lowered by
    how far its nearest -1 crop is closer than its nearest +1 crop. NaN = no +1
    crop to compare with; ``neg_best`` is -inf when there is no -1 crop."""
    closer = neg_best > best
    return mean - np.subtract(neg_best, best, out=np.zeros_like(best), where=closer)


def _top_mean(sims: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per row: the mean of its top-k entries and the best one. -inf = left out;
    a row with nothing left gives (NaN, -inf)."""
    n, cols = sims.shape
    if not cols:
        return np.full(n, np.nan), np.full(n, -np.inf)
    k = min(top_k, cols)
    top = np.partition(sims, cols - k, axis=1)[:, cols - k:]
    kept = top > -np.inf
    count = kept.sum(axis=1)
    total = np.where(kept, top, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan), top.max(axis=1)


def _group_medians(values: np.ndarray, groups: np.ndarray, n_groups: int) -> np.ndarray:
    """Median of ``values`` per group number; NaN for a group with no value."""
    out = np.full(n_groups, np.nan)
    keep = ~np.isnan(values)
    values, groups = values[keep], groups[keep]
    if values.size:
        v = values[np.lexsort((values, groups))]
        n = np.bincount(groups, minlength=n_groups)
        start = np.cumsum(n) - n
        has = n > 0
        lo, hi = start[has] + (n[has] - 1) // 2, start[has] + n[has] // 2
        out[has] = np.round((v[lo] + v[hi]) / 2.0, SCORE_DECIMALS)
    return out


@dataclass(frozen=True)
class Fit:
    bar: Bar
    genuine_crops: List[float]       # cross-day, per crop (reject bar)
    genuine_clusters: List[float]    # the person's own clusters, held out with their days
    impostor_clusters: List[float]   # street + other people + ruled-out clusters (accept bar)


def score_cluster(crops: Sequence[Crop], person: str, channel: str, album: Dict[str, Dict[int, List[Crop]]],
                  cfg: PersonModelConfig) -> Optional[float]:
    """Median over the cluster's crops of their score against the person's album
    (album crops from this same cluster left out). The plain definition, for one
    cluster; ``Scorer`` computes the same number for many at once."""
    names = {c.cluster for c in crops}
    qs = [c.vecs[channel] for c in crops if channel in c.vecs]

    def side(pol: int) -> List[np.ndarray]:
        return [c.vecs[channel] for c in album.get(person, {}).get(pol, [])
                if channel in c.vecs and c.cluster not in names]

    pos, neg = side(1), side(-1)
    if not qs or not pos:
        return None
    q = np.stack(qs)
    mean, best = _top_mean(q @ np.stack(pos).T, cfg.top_k)
    neg_best = (q @ np.stack(neg).T).max(axis=1) if neg else np.full(len(qs), -np.inf)
    return round(float(np.median(_combine(mean, best, neg_best))), SCORE_DECIMALS)


class _Side:
    """One person's crops of one polarity on one channel, as a matrix."""

    def __init__(self, crops: Sequence[Crop], channel: str, codes: Dict[str, int]):
        self.crops = [c for c in crops if channel in c.vecs]
        self.m = np.stack([c.vecs[channel] for c in self.crops]) if self.crops else None
        self.cluster = np.array([codes[c.cluster] for c in self.crops], dtype=np.int64)
        self.col: Dict[int, List[int]] = {}          # id(crop) -> its columns (two when it is listed twice)
        for k, c in enumerate(self.crops):
            self.col.setdefault(id(c), []).append(k)
        self.own_sims: Optional[np.ndarray] = None                       # crops x crops (neighbours mode)
        self.near: Optional[Tuple[np.ndarray, np.ndarray]] = None        # every query's nearest columns

    def __len__(self) -> int:
        return len(self.crops)

    def columns(self, crops: Sequence[Crop], channel: str) -> np.ndarray:
        """The columns of these crops, in their order. KeyError = not one of this side's."""
        out = [self.col[id(c)][0] for c in crops if channel in c.vecs]
        if len(self.col) != len(self.crops):         # a picture listed twice counts twice
            used: Dict[int, int] = {}
            for n, first in enumerate(out):
                same = self.col[id(self.crops[first])]
                out[n] = same[min(used.get(first, 0), len(same) - 1)]
                used[first] = used.get(first, 0) + 1
        return np.array(out, dtype=np.int64)


class _State:
    """The scores against one person's album as it is NOW (which of the scorer's
    columns are in it), filled in as they are asked for."""

    def __init__(self, pos: np.ndarray, neg: np.ndarray, n_rows: int):
        self.cols = {1: pos, -1: neg}
        self.sub: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}          # polarity -> (matrix, cluster codes)
        self.value = np.full(n_rows, np.nan)
        self.done = np.zeros(n_rows, dtype=bool)
        self.neg_best = np.full(n_rows, -np.inf)
        self.neg_done = np.zeros(n_rows, dtype=bool)
        self.genuine: Optional[Tuple[Tuple[int, ...], Tuple[List[float], List[float]]]] = None   # (album ids, scores)
        self.street: Dict[int, np.ndarray] = {}


class Scorer:
    """Every crop's score against every person's album, computed in batches and
    each at most once.

    Built once from the full ``album`` and the unnamed clusters to score, then
    handed to ``fit_bar`` / ``fit_all`` / ``attribute`` with that album or with
    one that has crops LEFT OUT (the held-out eval: 390 albums, each a few crops
    short). A person whose own crops did not change keeps their scores.

    ``neighbours`` > 0 (the eval) also remembers each crop's that many nearest
    album crops, so leaving some out is a look-up, not a new matrix product; a
    crop with too few of them left is computed in full. 0 (the live cycle, one
    album) remembers nothing it will not use. The scores are the same either way
    and equal ``score_cluster`` (2026-12-23: the nightly eval had grown to 14
    days of processor time a night)."""

    ROWS = 1024      # crops per matrix product

    def __init__(self, album: Dict[str, Dict[int, List[Crop]]], cfg: PersonModelConfig,
                 street: Optional[Dict[str, List[Crop]]] = None,
                 face_street: Optional[Dict[str, List[Crop]]] = None, neighbours: int = 0):
        self.album, self.cfg, self.neighbours = album, cfg, neighbours
        self._pools = [p for p in (street, face_street) if p]
        self._codes: Dict[str, int] = {}
        for crops in [cs for pols in album.values() for cs in pols.values()] + [
                cs for pool in self._pools for cs in pool.values()]:
            for c in crops:
                self._codes.setdefault(c.cluster, len(self._codes))
        named = [c for pols in album.values() for cs in pols.values() for c in cs]
        self._row: Dict[str, Dict[int, int]] = {}      # channel -> id(crop) -> row
        self._crops: Dict[str, List[Crop]] = {}        # keeps the crops alive, so an id stays theirs
        self._x: Dict[str, np.ndarray] = {}
        self._cluster: Dict[str, np.ndarray] = {}
        for ch in CHANNELS:
            pools = self._pools if ch == "face" else self._pools[:1] if street else []
            rows = {id(c): c for c in named if ch in c.vecs}
            rows.update((id(c), c) for pool in pools for cs in pool.values() for c in cs if ch in c.vecs)
            self._crops[ch] = list(rows.values())
            self._row[ch] = {k: n for n, k in enumerate(rows)}
            self._cluster[ch] = np.array([self._codes[c.cluster] for c in self._crops[ch]], dtype=np.int64)
        self._sides: Dict[Tuple[str, str, int], _Side] = {}
        self._full: Dict[Tuple[str, str], _State] = {}
        self._varied: Dict[Tuple[str, str], _State] = {}
        self._groups: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray, Dict[str, int]]] = {}
        self._named: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]] = {}
        self._named_album: Optional[dict] = None
        # How each crop score was computed (one per crop, person and album side):
        # from the remembered neighbours, by a batched product, or alone by score_cluster.
        self.counts = {"looked_up": 0, "in_full": 0, "clusters_alone": 0}

    # --- lookups ---

    def _matrix(self, channel: str) -> np.ndarray:
        if channel not in self._x:
            self._x[channel] = np.stack([c.vecs[channel] for c in self._crops[channel]])
        return self._x[channel]

    def _side(self, person: str, channel: str, pol: int) -> _Side:
        key = (person, channel, pol)
        if key not in self._sides:
            self._sides[key] = _Side(self.album.get(person, {}).get(pol, []), channel, self._codes)
        return self._sides[key]

    def _state(self, person: str, channel: str, album: Dict[str, Dict[int, List[Crop]]]) -> _State:
        own = album.get(person, {})
        cols = []
        for pol in (1, -1):
            try:
                cols.append(self._side(person, channel, pol).columns(own.get(pol, []), channel))
            except KeyError:
                raise ValueError(f"album of {person!r} holds a crop this scorer was not built with") from None
        key = (person, channel)
        full = all(len(c) == len(self._side(person, channel, pol)) for c, pol in zip(cols, (1, -1)))
        store = self._full if full else self._varied
        st = store.get(key)
        if st is None or not all(np.array_equal(st.cols[pol], c) for c, pol in zip(cols, (1, -1))):
            st = store[key] = _State(cols[0], cols[1], len(self._crops[channel]))
        return st

    # --- one side's top matches ---

    def _nearest(self, side: _Side, channel: str) -> Tuple[np.ndarray, np.ndarray]:
        """(columns, cosines) of every query's nearest crops in the full side, best first."""
        if side.near is None:
            x, keep = self._matrix(channel), min(self.neighbours, len(side))
            idx = np.empty((x.shape[0], keep), dtype=np.int32)
            val = np.empty((x.shape[0], keep))
            for a in range(0, x.shape[0], self.ROWS):
                sims = x[a:a + self.ROWS] @ side.m.T
                part = np.argpartition(sims, len(side) - keep, axis=1)[:, len(side) - keep:]
                pv = np.take_along_axis(sims, part, axis=1)
                order = np.argsort(-pv, axis=1)
                idx[a:a + self.ROWS] = np.take_along_axis(part, order, axis=1)
                val[a:a + self.ROWS] = np.take_along_axis(pv, order, axis=1)
            side.near = (idx, val)
        return side.near

    def _best(self, st: _State, person: str, channel: str, pol: int, rows: np.ndarray,
              top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Per row: (mean of its top-k, best) over the crops of this side that are in
        the album now, its own cluster's left out."""
        mean, best = np.full(rows.size, np.nan), np.full(rows.size, -np.inf)
        side, cols = self._side(person, channel, pol), st.cols[pol]
        if not cols.size or not rows.size:
            return mean, best
        row_cluster = self._cluster[channel][rows]
        todo = np.arange(rows.size)
        if self.neighbours:
            idx, val = self._nearest(side, channel)
            idx, val = idx[rows], val[rows]
            allowed = np.zeros(len(side), dtype=bool)
            allowed[cols] = True
            ok = allowed[idx] & (side.cluster[idx] != row_cluster[:, None])
            hit = ok & (np.cumsum(ok, axis=1) <= top_k)
            count = hit.sum(axis=1)
            some = count > 0
            mean[some] = np.where(hit, val, 0.0).sum(axis=1)[some] / count[some]
            best[some] = val[some, ok.argmax(axis=1)[some]]
            # Too few of the nearest are left: in full. Never when the list is the whole side.
            todo = np.flatnonzero(count < top_k) if idx.shape[1] < len(side) else todo[:0]
        self.counts["looked_up"] += rows.size - todo.size
        self.counts["in_full"] += todo.size
        if not todo.size:
            return mean, best
        if pol not in st.sub:
            whole = cols.size == len(side) and np.array_equal(cols, np.arange(len(side)))
            st.sub[pol] = (side.m if whole else side.m[cols], side.cluster[cols])
        m, col_cluster = st.sub[pol]
        x = self._matrix(channel)
        for a in range(0, todo.size, self.ROWS):
            at = todo[a:a + self.ROWS]
            sims = x[rows[at]] @ m.T
            sims[row_cluster[at][:, None] == col_cluster[None, :]] = -np.inf
            mean[at], best[at] = _top_mean(sims, top_k)
        return mean, best

    def _neg_best(self, st: _State, person: str, channel: str, rows: np.ndarray) -> np.ndarray:
        new = np.unique(rows[~st.neg_done[rows]])
        if new.size:
            st.neg_best[new] = self._best(st, person, channel, -1, new, 1)[1]
            st.neg_done[new] = True
        return st.neg_best[rows]

    def _values(self, st: _State, person: str, channel: str, rows: np.ndarray) -> np.ndarray:
        """Per row: the crop's score (NaN = no +1 crop outside its own cluster)."""
        new = np.unique(rows[~st.done[rows]])
        if new.size:
            mean, best = self._best(st, person, channel, 1, new, self.cfg.top_k)
            st.value[new] = _combine(mean, best, self._neg_best(st, person, channel, new))
            st.done[new] = True
        return st.value[rows]

    # --- the scores the bars and the guesses are made of ---

    def cluster_score(self, crops: Sequence[Crop], person: str, channel: str,
                      album: Dict[str, Dict[int, List[Crop]]]) -> Optional[float]:
        """``score_cluster``, from the batch when it holds these crops."""
        row = self._row[channel]
        with_vec = [c for c in crops if channel in c.vecs]
        if not with_vec:
            return None
        if any(id(c) not in row for c in with_vec) or len({c.cluster for c in crops}) > 1:
            self.counts["clusters_alone"] += 1
            return score_cluster(crops, person, channel, album, self.cfg)
        rows = np.array([row[id(c)] for c in with_vec], dtype=np.int64)
        values = self._values(self._state(person, channel, album), person, channel, rows)
        return None if np.isnan(values).any() else round(float(np.median(values)), SCORE_DECIMALS)

    def genuine(self, person: str, channel: str, album: Dict[str, Dict[int, List[Crop]]]
                ) -> Tuple[List[float], List[float]]:
        """(per crop, per cluster) scores of the person's own +1 crops against the
        rest of their album: a crop without its cluster and its day, a cluster
        without every day it was seen on."""
        st = self._state(person, channel, album)
        # A cluster's days come from ALL its crops, also those without this channel, so
        # the kept answer is for this exact +1 list, not only for this channel's part of it.
        own = tuple(id(c) for c in album.get(person, {}).get(1, []))
        if st.genuine is None or st.genuine[0] != own:
            st.genuine = (own, self._genuine(st, person, channel, album))
        return st.genuine[1]

    def _genuine(self, st: _State, person: str, channel: str, album: Dict[str, Dict[int, List[Crop]]]
                 ) -> Tuple[List[float], List[float]]:
        side, cols = self._side(person, channel, 1), st.cols[1]
        if not cols.size:
            return [], []
        crops = [side.crops[k] for k in cols]
        names = {k: n for n, k in enumerate(dict.fromkeys(c.cluster for c in album[person][1]))}
        days = {d: n for n, d in enumerate(sorted({c.day for c in album[person][1]}))}
        seen = np.zeros((len(names), len(days)), dtype=bool)      # cluster x day, over ALL its crops
        for c in album[person][1]:
            seen[names[c.cluster], days[c.day]] = True
        group = np.array([names[c.cluster] for c in crops])
        day = np.array([days[c.day] for c in crops])
        neg = self._neg_best(st, person, channel, np.array([self._row[channel][id(c)] for c in crops]))
        if self.neighbours and side.own_sims is None:
            side.own_sims = side.m @ side.m.T
        m = side.m[cols] if side.own_sims is None else None
        by_crop, by_cluster = np.empty(cols.size), np.empty(cols.size)
        for a in range(0, cols.size, self.ROWS):
            at = slice(a, a + self.ROWS)
            sims = m[at] @ m.T if m is not None else side.own_sims[np.ix_(cols[at], cols)]
            for out, left_out in ((by_crop, (group[at][:, None] == group) | (day[at][:, None] == day)),
                                  (by_cluster, seen[group[at]][:, day])):
                mean, best = _top_mean(np.where(left_out, -np.inf, sims), self.cfg.top_k)
                out[at] = _combine(mean, best, neg[at])
        medians = _group_medians(by_cluster, group, len(names))
        by_crop = np.round(by_crop, SCORE_DECIMALS)
        return by_crop[~np.isnan(by_crop)].tolist(), medians[~np.isnan(medians)].tolist()

    def _named_rows(self, channel: str, album: Dict[str, Dict[int, List[Crop]]]):
        """(row, person number, cluster code) of every +1 crop in ``album``."""
        if self._named_album is not album:
            self._named, self._named_album = {}, album
        if channel not in self._named:
            people = {p: n for n, p in enumerate(album)}
            row = self._row[channel]
            at = [(row[id(c)], people[p]) for p, pols in album.items() for c in pols.get(1, []) if channel in c.vecs]
            rows, who = (np.array(at, dtype=np.int64).reshape(-1, 2)).T
            self._named[channel] = (rows, who, self._cluster[channel][rows], people)
        return self._named[channel]

    def _street_groups(self, pool: Dict[str, List[Crop]], channel: str):
        """(row, group number) of every crop in the pool, and cluster -> group number."""
        key = (id(pool), channel)
        if key not in self._groups:
            row = self._row[channel]
            at = [(row[id(c)], n) for n, cs in enumerate(pool.values()) for c in cs if channel in c.vecs]
            rows, group = (np.array(at, dtype=np.int64).reshape(-1, 2)).T
            self._groups[key] = (rows, group, {cid: n for n, cid in enumerate(pool)})
        return self._groups[key]

    def impostors(self, person: str, channel: str, album: Dict[str, Dict[int, List[Crop]]],
                  street: Optional[Dict[str, List[Crop]]]) -> List[float]:
        """Cluster scores of everyone who is not this person: other people's named
        clusters, the clusters Juniper ruled out for them, and the street."""
        if street and not any(street is p for p in self._pools):
            raise ValueError("this scorer was not built with that street")
        st, own = self._state(person, channel, album), album.get(person, {})
        rows, who, code, people = self._named_rows(channel, album)
        other = who != people.get(person, -1)
        out = [_group_medians(self._values(st, person, channel, rows[other]), code[other], len(self._codes))]
        ruled = [c for c in own.get(-1, []) if channel in c.vecs]
        if ruled:
            r = np.array([self._row[channel][id(c)] for c in ruled])
            out.append(_group_medians(self._values(st, person, channel, r), self._cluster[channel][r], len(self._codes)))
        if street:
            srows, group, number = self._street_groups(street, channel)
            if id(street) not in st.street:
                st.street[id(street)] = _group_medians(self._values(st, person, channel, srows), group, len(number))
            medians = st.street[id(street)].copy()
            for cid in {c.cluster for pol in (1, -1) for c in own.get(pol, [])}:
                if cid in number:
                    medians[number[cid]] = np.nan     # hers already: not street
            out.append(medians)
        scores = np.concatenate(out)
        return scores[~np.isnan(scores)].tolist()


def people_count(album: Dict[str, Dict[int, List[Crop]]], cfg: PersonModelConfig,
                 not_people: AbstractSet[str] = frozenset()) -> int:
    """How many ways alpha is split: album labels that are one real person.
    ``not_people``: casefolded names marked ``not_a_person``. A name with no
    person row counts as a person (the split only gets stricter)."""
    if not cfg.alpha_split_people_only:
        return max(1, len(album))
    return max(1, sum(1 for p in album if p.strip().casefold() not in not_people))


def fit_bar(person: str, channel: str, album: Dict[str, Dict[int, List[Crop]]], cfg: PersonModelConfig,
            street: Optional[Dict[str, List[Crop]]] = None,
            not_people: AbstractSet[str] = frozenset(), scorer: Optional[Scorer] = None) -> Fit:
    """Fit one person's bar on one channel. ``album``: person -> polarity -> crops;
    ``street``: unnamed clusters (cluster -> crops) to calibrate on. The accept
    bound uses alpha / ``people_count`` (labels that are one real person).
    ``scorer``: built from this album, or from one this album was cut from."""
    if scorer is None:
        scorer = Scorer(album, cfg, street, street if channel == "face" else None)
    genuine, genuine_clusters = scorer.genuine(person, channel, album)
    impostor = scorer.impostors(person, channel, album, street)
    accept_at = conformal_accept_at(impostor, cfg.alpha / people_count(album, cfg, not_people))
    above = sum(1 for g in genuine_clusters if accept_at is not None and g > accept_at)
    if len(genuine_clusters) < MIN_GENUINE_CLUSTERS or 2 * above < len(genuine_clusters):
        accept_at = None
    if cfg.alpha_split_people_only and person.strip().casefold() in not_people:
        accept_at = None     # outside the split: may be asked about, never "probably" it
    bar = Bar(person, channel, accept_at, conformal_reject_below(genuine, cfg.alpha),
              len(genuine), len(impostor))
    return Fit(bar, genuine, genuine_clusters, impostor)


def pick_channel(crops: Sequence[Crop], person: str, bars: Dict[Tuple[str, str], Bar],
                 album: Dict[str, Dict[int, List[Crop]]], cfg: PersonModelConfig) -> Optional[str]:
    """Face when both sides have faces and the face bar can decide (has an
    accept or reject bound), else the fallback, else face with an open bar."""
    face = (any("face" in c.vecs for c in crops) and (person, "face") in bars
            and any("face" in c.vecs for c in album.get(person, {}).get(1, [])))
    decides = lambda b: b.accept_at is not None or b.reject_below is not None  # noqa: E731
    if face and decides(bars[(person, "face")]):
        return "face"
    if (person, cfg.fallback_channel) in bars:
        return cfg.fallback_channel
    return "face" if face else None


def cluster_stream(crops: Sequence[Crop]) -> str:
    """The camera most of a cluster's crops came from ("" when unknown)."""
    counts: Dict[str, int] = {}
    for c in crops:
        if c.stream:
            counts[c.stream] = counts.get(c.stream, 0) + 1
    return max(sorted(counts), key=lambda s: counts[s]) if counts else ""


def album_has_stream(album: Dict[str, Dict[int, List[Crop]]], person: str, stream: str) -> bool:
    """Does the person's +1 album hold any crop from this camera?"""
    return any(c.stream == stream for c in album.get(person, {}).get(1, []))


def attribute(clusters: Dict[str, List[Crop]], album: Dict[str, Dict[int, List[Crop]]],
              bars: Dict[Tuple[str, str], Bar], blocked: Dict[str, set], cfg: PersonModelConfig,
              priors: Optional[Dict[str, Dict[str, float]]] = None,
              person_bands: Optional[Dict[str, str]] = None,
              cluster_bands: Optional[Dict[str, str]] = None,
              veto_trace: Optional[Dict[str, List[str]]] = None,
              clues: Optional[Tuple[Dict[str, ClueCounts], Dict[str, ClueCounts], ClueCounts]] = None,
              clue_trace: Optional[Dict[str, Dict[str, float]]] = None,
              uniforms: Optional[Tuple[Dict[str, float], List[UniformDay]]] = None,
              uniform_trace: Optional[Dict[str, Tuple[str, str]]] = None,
              scorer: Optional[Scorer] = None) -> List[dict]:
    """One guess per unnamed cluster: its best-scoring person, banded. A
    cluster accepted for two people is downgraded to unsure. ``blocked``:
    cluster -> casefolded names Juniper said it is not.

    Camera priors (``priors``: stream -> person -> probability; 2026-11-04,
    the office camera, where it is almost always Juniper). On a camera with a
    prior:

    - an ``unsure`` score carries no evidence, so when nobody is accepted the
      guess is the camera's dominant person (prior >= ``PRIOR_DOMINANCE``, not
      ruled out by Juniper for this cluster), not the highest raw score. A body score across cameras mostly matches clothes and
      light: on Juniper's first office visit another household member scored 0.80 and she 0.73.
    - for that dominant person only, a ``reject`` from a bar fitted on other
      cameras' crops is not trusted until their album holds a crop from this camera: an infrared
      office crop of Juniper can sit below a reject bound learned outdoors.
    - an ``accept`` (a calibrated, confident match) still wins.

    The guess carries ``basis``: ``prior`` when the prior chose the name,
    ``evidence`` otherwise. Cameras without a prior are unchanged.

    Age-band veto (``person_bands``: casefolded name -> child|adult from
    Juniper's stated ages; ``cluster_bands``: cluster -> its read band). A
    candidate whose band disagrees with the cluster's is left out of the
    scored list -- after the prior pick, never through ``blocked`` -- so it
    can only remove a name, never add one. Exempt: any cluster on a camera
    with a prior (the office: its prior path and infrared reads were never
    replayed), any cluster or person with no band. Names it struck land in
    ``veto_trace[cluster]`` and, when a guess is still made, on the guess as
    ``age_veto``. Design: docs/superpowers/specs/2026-11-13-person-age-band-soft-veto-design.md.

    Clue veto (``clues``: (cluster -> counts, person -> album counts, street counts);
    design 2026-11-24 patch 3). After the guess is chosen exactly as without it,
    ``clue_llr`` for the guessed name; at or below ``-cfg.clue_veto_llr`` an
    ``unsure`` guess is dropped (no question) and an ``accept`` becomes ``unsure``.
    It never changes the name or raises a band. Exempt like the age veto: a cluster on a camera with a
    prior. Weakened names land in ``clue_trace[cluster]`` (name -> llr) and on
    the guess as ``clue_veto``.

    Uniform veto (``uniforms``: (cluster -> its read, album readings), see
    ``uniform_against``): the same place, effect and exemption as the clue veto.
    Lands in ``uniform_trace[cluster]`` (name, why) and on the guess as ``uniform_veto``."""
    priors = priors or {}
    person_bands = person_bands or {}
    cluster_bands = cluster_bands or {}
    cluster_clues, person_clues, street_clues = clues if clues else ({}, {}, {})
    cluster_uniform, uniform_album = uniforms if uniforms else ({}, [])
    out: List[dict] = []
    persons = sorted(album)
    if scorer is None:
        scorer = Scorer(album, cfg, clusters, clusters)
    for cid, crops in sorted(clusters.items()):
        stream = cluster_stream(crops)
        prior = {k.strip().casefold(): v for k, v in (priors.get(stream) or {}).items()}
        # The prior names a guess only for a person who is MOST of who is here
        # (PRIOR_DOMINANCE) and whom Juniper has not ruled out for this cluster. A
        # small prior (a household member at 1%) never names a guess: after her
        # "no" the guess falls back to the scores, as on every other camera.
        ruled_out = blocked.get(cid, set())
        top = max(((k, v) for k, v in prior.items() if k not in ruled_out), key=lambda kv: kv[1], default=(None, 0.0))
        dominant = top[0] if top[1] >= PRIOR_DOMINANCE else None
        cband = None if prior else cluster_bands.get(cid)
        struck: List[str] = []
        clued: Dict[str, float] = {}
        cc = None if prior else cluster_clues.get(cid)
        pre_accepts = 0               # accepts BEFORE the veto: it never promotes unsure -> accept
        scored = []
        for p in persons:
            if p.strip().casefold() in ruled_out:
                continue
            ch = pick_channel(crops, p, bars, album, cfg)
            if ch is None:
                continue
            s = scorer.cluster_score(crops, p, ch, album)
            if s is None:
                continue
            b = band(s, bars[(p, ch)])
            if b == "reject" and p.strip().casefold() == dominant and not album_has_stream(album, p, stream):
                b = "unsure"  # a reject bound fitted on other cameras is not evidence here
            if b != "reject":
                pre_accepts += b == "accept"
                pband = person_bands.get(p.strip().casefold()) if cband else None
                if pband is not None and pband != cband:
                    struck.append(p)          # age-band veto: removes a candidate, never adds one
                    continue
                scored.append((b == "accept", s, p, ch, b))
        if struck and veto_trace is not None:
            veto_trace[cid] = sorted(struck)
        if not scored:
            continue
        accepted = [x for x in scored if x[0]]
        basis = "evidence"
        by_prior = [x for x in scored if dominant is not None and x[2].strip().casefold() == dominant]
        if accepted or not by_prior:
            best = max(accepted or scored, key=lambda x: x[1])
        else:
            best = max(by_prior, key=lambda x: x[1])
            basis = "prior"
        b = "unsure" if max(len(accepted), pre_accepts) > 1 else best[4]
        before_vetoes = b
        # Clue veto on the chosen guess only, after it is chosen: it can drop the
        # question or weaken "probably" to "ask", never change the name or raise a band.
        if cc is not None and best[2] in person_clues:
            llr = clue_llr(cc, person_clues[best[2]], street_clues, cfg.clue_min_passages)
            if llr is not None and llr <= -cfg.clue_veto_llr:
                clued[best[2]] = round(llr, 3)
                if clue_trace is not None:
                    clue_trace[cid] = dict(clued)
                if b != "accept":
                    continue
                b = "unsure"
        why = None if prior else uniform_against(best[2], stream, cluster_uniform.get(cid), uniform_album)
        if why is not None:
            if uniform_trace is not None:
                uniform_trace[cid] = (best[2], why)
            if before_vetoes != "accept":     # an accept two vetoes speak against is still asked about
                continue
            b = "unsure"
        g = {"individual_id": cid, "person_label": best[2], "channel": best[3],
             "score": round(best[1], 4), "band": b, "basis": basis}
        if struck:
            g["age_veto"] = sorted(struck)
        if clued:
            g["clue_veto"] = dict(sorted(clued.items()))
        if why is not None:
            g["uniform_veto"] = why
        out.append(g)
    return out


# --- object clues (pure) ------------------------------------------------------------------------------

# {clue: (passages with the clue, passages where the clue COULD be seen)}
ClueCounts = Dict[str, Tuple[int, int]]
# One crop: (passage key, clue kinds boxed next to the person, clue kinds the
# detector was already boxing at that moment). A kind added to the detector later
# (stroller: 2026-11-18) must not count older passages as "no stroller".
ClueObs = Tuple[str, FrozenSet[str], FrozenSet[str]]


def clue_counts(obs: Iterable[ClueObs]) -> ClueCounts:
    """Crop rows -> per clue, (passages where it was seen at least once, passages
    where it could be seen). Frames of one walk past are not independent, so the
    passage is the unit."""
    seen: Dict[str, set] = {}
    able: Dict[str, set] = {}
    for passage, clues, eligible in obs:
        seen.setdefault(passage, set()).update(clues & eligible)
        able.setdefault(passage, set()).update(eligible)
    out: Dict[str, Tuple[int, int]] = {}
    for passage, kinds in able.items():
        for c in kinds:
            k, n = out.get(c, (0, 0))
            out[c] = (k + (c in seen[passage]), n + 1)
    return out


def _rate(k: int, n: int) -> float:
    return (k + 0.5) / (n + 1.0)


def clue_llr(cluster: ClueCounts, person: ClueCounts, street: ClueCounts, min_passages: int) -> Optional[float]:
    """ln P(the cluster's clues | it is this person) / P(... | the street), summed over
    each clue the cluster shows, ONCE per clue (one per-passage log ratio). A clue
    counts only when the person has ``min_passages`` album passages where it could be
    seen. None when no clue counts. Absence is not used: a camera cluster can mix
    people, and one clean passage says little."""
    total, used = 0.0, False
    for clue, (k, _n) in cluster.items():
        k = min(k, 1)   # once per cluster: many passages of one mixed cluster are not many sightings of them
        pk, pn = person.get(clue, (0, 0))
        sk, sn = street.get(clue, (0, 0))
        if k == 0 or pn < min_passages or sn == 0:
            continue
        total += k * math.log(_rate(pk, pn) / _rate(sk, sn))
        used = True
    return total if used else None


# --- uniform or street clothes (pure) -----------------------------------------------------------------

# One day of one album group on one camera: (casefolded name, camera, day, mean uniform_score of its crops).
UniformDay = Tuple[str, str, str, float]
# A person wears a uniform when the median of their album days reads above this. Measured 2026-12-24:
# the three uniform wearers read -0.017 to +0.019, the other people with enough days -0.035 or lower.
UNIFORM_WEARER_AT = -0.02
# At or below this they wear street clothes. Between the two nothing is claimed: a person who drifts over one line
# goes silent, and is never suddenly held to the opposite rule. (One uniform wearer reads -0.017.)
STREET_WEARER_AT = -0.03
# Fewer album days than this: nothing is known about what this person wears. With this many on one camera, their
# own days there also loosen the bar: whoever the rule can speak about is protected by what they have worn.
UNIFORM_MIN_DAYS = 5
# A bar needs this many OTHER people of the same kind on that camera, and this many of their days.
# (Two, because Juniper has named three uniform wearers who are one person each.)
UNIFORM_MIN_PEOPLE = 2
UNIFORM_MIN_REFERENCE = 20
# How often a right guess may be lost: 5% for a uniform wearer, 1% for everybody else (their guesses are the most).
UNIFORM_WEARER_Q = 0.05
UNIFORM_STREET_Q = 0.99


def uniform_mean(crops: Iterable[Crop]) -> Optional[float]:
    from orion.vision.uniform_read import uniform_score

    reads = [r for r in (uniform_score(c.vecs.get("body"), c.body_model) for c in crops) if r is not None]
    return float(np.mean(reads)) if reads else None


def uniform_days(album: Dict[str, Dict[int, List[Crop]]], not_people: AbstractSet[str] = frozenset()
                 ) -> List[UniformDay]:
    """The +1 album as one reading per person, group, camera and day. Pictures of one walk past are not
    independent, so a day of one group counts once."""
    out: List[UniformDay] = []
    for person, pols in sorted(album.items()):
        name = person.strip().casefold()
        if name in not_people:
            continue
        groups: Dict[Tuple[str, str, str], List[Crop]] = {}
        for c in pols.get(1, []):
            if c.stream:
                groups.setdefault((c.cluster, c.stream, c.day), []).append(c)
        for (_cluster, stream, day), crops in sorted(groups.items()):
            m = uniform_mean(crops)
            if m is not None:
                out.append((name, stream, day, m))
    return out


def uniform_kinds(days: Sequence[UniformDay]) -> Dict[str, dict]:
    """name -> {"median", "days", "wears"} for everybody with enough album days, on any camera. ``wears``: True a
    uniform, False street clothes, None between the two lines (nothing is claimed)."""
    by: Dict[str, List[float]] = {}
    for name, _stream, _day, v in days:
        by.setdefault(name, []).append(v)
    out = {}
    for name, vs in sorted(by.items()):
        if len(vs) >= UNIFORM_MIN_DAYS:
            m = float(np.median(vs))
            out[name] = {"median": round(m, 4), "days": len(vs),
                         "wears": True if m > UNIFORM_WEARER_AT else False if m <= STREET_WEARER_AT else None}
    return out


def uniform_pools(person: str, stream: str, days: Sequence[UniformDay]
                  ) -> Optional[Tuple[bool, List[Tuple[str, float]], List[float]]]:
    """(wears one, other people's days of the same kind on this camera, own days there), or None when there is
    too little to compare."""
    wears = {n: k["wears"] for n, k in uniform_kinds(days).items() if k["wears"] is not None}
    me = person.strip().casefold()
    if not stream or me not in wears:
        return None
    ref = [(n, v) for n, s, _day, v in days if s == stream and n != me and wears.get(n) == wears[me]]
    if len(ref) < UNIFORM_MIN_REFERENCE or len({n for n, _ in ref}) < UNIFORM_MIN_PEOPLE:
        return None
    return wears[me], ref, [v for n, s, _day, v in days if s == stream and n == me]


def uniform_bar(person: str, stream: str, days: Sequence[UniformDay]) -> Optional[Tuple[str, float]]:
    """(why, bar) for this person on this camera, or None: the rule cannot speak about them there.
    ``no_uniform``: a read below the bar is evidence against; ``in_uniform``: above it."""
    found = uniform_pools(person, stream, days)
    if found is None:
        return None
    wears, ref, own = found
    pools = [[v for _, v in ref]] + ([own] if len(own) >= UNIFORM_MIN_DAYS else [])
    if wears:
        return "no_uniform", min(float(np.quantile(p, UNIFORM_WEARER_Q)) for p in pools)
    return "in_uniform", max(float(np.quantile(p, UNIFORM_STREET_Q)) for p in pools)


def uniform_judged(guesses: Iterable[Tuple[str, str]], cluster_uniform: Dict[str, float],
                   stream_of: Dict[str, str], days: Sequence[UniformDay]) -> int:
    """How many (cluster, name) guesses the rule could have spoken about: a read and a bar."""
    bars: Dict[Tuple[str, str], bool] = {}
    n = 0
    for cid, name in guesses:
        if cid not in cluster_uniform:
            continue
        key = (name, stream_of.get(cid, ""))
        if key not in bars:
            bars[key] = uniform_pools(*key, days) is not None
        n += bars[key]
    return n


def uniform_against(person: str, stream: str, read: Optional[float], days: Sequence[UniformDay]) -> Optional[str]:
    """Why this cluster's clothes speak against this person, or None.

    ``no_uniform``: they wear one in their album, and the cluster reads less like a uniform than 95% of
    the days of OTHER uniform wearers on this camera. ``in_uniform``: they do not, and the cluster reads
    more like a uniform than 99% of the days of the other people who do not. The person's own days can
    only loosen the bar, never tighten it, and only when there are enough of them: what is normal for them
    is never held against them. None whenever there is too little to compare."""
    found = uniform_bar(person, stream, days) if read is not None else None
    if found is None:
        return None
    why, bar = found
    return why if (read < bar if why == "no_uniform" else read > bar) else None


def exemplar_id(person: str, crop_id: str, source: str) -> str:
    return hashlib.md5(f"{person}|{crop_id}|{source}".encode()).hexdigest()


def canonical_names(labels: Iterable[str]) -> Dict[str, str]:
    """casefolded name -> one display form (the most common casing; ties: sorted first)."""
    counts: Dict[str, Dict[str, int]] = {}
    for lbl in labels:
        name = (lbl or "").strip()
        if name:
            counts.setdefault(name.casefold(), {}).setdefault(name, 0)
            counts[name.casefold()][name] += 1
    return {k: sorted(v.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] for k, v in counts.items()}


# --- database ----------------------------------------------------------------------------------------


def tables_present(conn) -> bool:
    from sqlalchemy import text

    return not conn.execute(text(
        "SELECT t FROM unnest(CAST(:t AS text[])) AS t WHERE to_regclass(t) IS NULL"),
        {"t": list(PERSON_TABLES)}).fetchall()


def _load_crops(conn, where: str, params: dict, tz: ZoneInfo) -> List[Crop]:
    from sqlalchemy import text

    out = []
    for r in conn.execute(text(
            "SELECT crop_id, individual_id, observed_at, embedding, osnet_embedding, face_embedding, stream_id, "
            f"embedding_model_id FROM vision_crop_observation c WHERE {where}"), params).fetchall():
        vecs = {ch: unit(v) for ch, v in zip(("body", "osnet", "face"), (r[3], r[4], r[5])) if v}
        if vecs:
            # A crop no longer in any group (a confirmed picture can outlive its
            # group's membership) is its own group: never pooled with other such
            # crops, which may be other people.
            out.append(Crop(r[0], r[1] or f"orphan:{r[0]}", r[2].astimezone(tz).date().isoformat(), vecs, r[6] or "",
                            r[7] or ""))
    return out


def desired_exemplars(conn, tz: ZoneInfo, picture_same: bool = True) -> Tuple[List[dict], dict]:
    """The album implied by Juniper's answers right now (reconciled sources only).
    ``picture_same``: also turn her "same" picture verdicts into +1 exemplars
    (``PersonModelConfig.picture_same_positives``). Returns (rows, stats)."""
    from sqlalchemy import text

    named = conn.execute(text(
        "SELECT individual_id, label, label_copied, label_ask_id FROM vision_individual "
        "WHERE label IS NOT NULL AND kind = ANY(:k)"), {"k": list(PEOPLE_KINDS)}).fetchall()
    names = canonical_names(r[1] for r in named)
    crops = _load_crops(conn, "individual_id = ANY(:i)", {"i": [r[0] for r in named]}, tz) if named else []
    by_cluster: Dict[str, List[Crop]] = {}
    for c in crops:
        by_cluster.setdefault(c.cluster, []).append(c)
    sighting_groups = conn.execute(text(
        "SELECT c.crop_id, s.sighting_id FROM vision_crop_observation c JOIN vision_individual_sighting s "
        "ON s.individual_id = c.individual_id AND c.observed_at BETWEEN s.started_at AND s.ended_at "
        "WHERE c.individual_id = ANY(:i)"), {"i": list(by_cluster)}).fetchall() if by_cluster else []
    body = {c.crop_id: c.vecs["body"] for c in crops if "body" in c.vecs}
    groups: Dict[str, List[np.ndarray]] = {}
    for crop_id, sid in sighting_groups:
        if crop_id in body:
            groups.setdefault(sid, []).append(body[crop_id])
    floor = same_sighting_floor(groups.values())
    rows: List[dict] = []
    stats = {"named_clusters": len(named), "impure_clusters": 0, "purity_floor": floor}
    for iid, label, copied, ask_id in named:
        if not label.strip():
            continue
        cl = by_cluster.get(iid, [])
        split = split_cosine([c.vecs["body"] for c in cl if "body" in c.vecs])
        if floor is not None and split is not None and split < floor:
            stats["impure_clusters"] += 1        # looks like two people: abstain until Juniper answers
            continue
        person = names[label.strip().casefold()]
        source = "pair_same" if copied else "cluster_label"
        rows += [{"person": person, "crop_id": c.crop_id, "polarity": 1, "source": source, "ask_id": ask_id}
                 for c in cl]
    for crop_id, ask_id, label in conn.execute(text(
            "SELECT v.crop_id, v.ask_id, i.label FROM vision_ask_picture_verdict v "
            "JOIN vision_individual i ON i.individual_id = v.individual_id "
            "WHERE v.verdict = 'different' AND v.crop_id IS NOT NULL AND i.label IS NOT NULL "
            f"AND NOT {overridden_sql('v')}")).fetchall():
        if not label.strip():
            continue
        person = names.get(label.strip().casefold(), label.strip())
        rows.append({"person": person, "crop_id": crop_id, "polarity": -1, "source": "picture_different",
                     "ask_id": ask_id})
    visit_rows = _visit_answer_rows(conn, names)
    rows += visit_rows
    stats["visit_answer_exemplars"] = len(visit_rows)
    if picture_same:
        same_rows, same_stats = _picture_same_rows(conn, names, rows)
        rows += same_rows
        stats.update(same_stats)
    return rows, stats


def _visit_answer_rows(conn, names: Dict[str, str]) -> List[dict]:
    """Her answers in the sitting: "right" says every picture of that visit is the person; "wrong" says none is, and all are
    whoever she picked from the list. Taken back or changed, the rows are no longer implied and the reconcile revokes them.
    A typed name with no person row teaches only the "not": it is on vision_belief_check alone, and an album name is told to Orion.
    A card answered picture by picture is read in ``_picture_answer_rows``, never as a whole. A picture's own answer beats what another
    card or its group says of it."""
    from sqlalchemy import text

    if not conn.execute(text("SELECT to_regclass('vision_belief_check') IS NOT NULL")).scalar():
        return []
    rows, by_picture, settled = _picture_answer_rows(conn, names)
    for check_id, verdict, said, true, crop_id in conn.execute(text(
            "SELECT k.check_id, k.verdict, btrim(k.said_label), btrim(n.true_label), c.crop_id FROM vision_belief_check k "
            "JOIN vision_crop_observation c ON c.crop_id = ANY(k.crop_ids) "
            "LEFT JOIN vision_name_correction n ON n.check_id = k.check_id AND n.withdrawn_at IS NULL "
            "WHERE k.verdict IN ('right', 'wrong') ORDER BY k.answered_at, k.check_id, c.crop_id")).fetchall():
        if crop_id in settled or check_id in by_picture:
            continue
        is_person = said if verdict == "right" else true
        for person, polarity, source in ((is_person, 1, VISIT_RIGHT_SOURCE), (said if verdict == "wrong" else None, -1, VISIT_WRONG_SOURCE)):
            if person:
                rows.append({"person": names.get(person.casefold(), person), "crop_id": crop_id, "polarity": polarity,
                             "source": source, "ask_id": check_id})
    return rows


# One row per picture she answered: by itself, or with its whole "Who is this?" card. Newest last, and by itself after with its card.
# ``others``: the names it is a "no" for when she says somebody else: of every answered card that showed it, and of its group.
_PICTURE_ANSWERS_SQL = """
WITH answered AS (
  SELECT a.card_id, a.crop_id, a.answer, a.true_label, a.answered_at, true AS alone FROM vision_picture_answer a
  WHERE EXISTS (SELECT 1 FROM vision_belief_check k WHERE k.check_id = a.card_id AND k.verdict IS NOT NULL)
     OR EXISTS (SELECT 1 FROM vision_who_card w WHERE w.card_id = a.card_id AND w.answer IS NOT NULL)
  UNION ALL
  SELECT w.card_id, u.crop_id, w.answer, w.true_label, w.answered_at, false FROM vision_who_card w CROSS JOIN LATERAL unnest(w.crop_ids) AS u(crop_id)
  WHERE w.answer IN ('named', 'stranger')
    AND NOT EXISTS (SELECT 1 FROM vision_picture_answer a WHERE a.card_id = w.card_id AND a.crop_id = u.crop_id)
)
SELECT a.card_id, a.crop_id, a.answer, btrim(a.true_label),
       ARRAY(SELECT btrim(k.said_label) FROM vision_belief_check k WHERE a.crop_id = ANY(k.crop_ids) AND k.verdict IS NOT NULL
             UNION SELECT btrim(i.label) FROM vision_individual i WHERE i.individual_id = c.individual_id AND i.kind = ANY(:kinds)
                   AND btrim(i.label) <> '' ORDER BY 1) AS others
FROM answered a JOIN vision_crop_observation c USING (crop_id)
ORDER BY a.alone, a.answered_at, a.card_id, a.crop_id
"""


def _picture_answer_rows(conn, names: Dict[str, str]) -> Tuple[List[dict], AbstractSet[str], AbstractSet[str]]:
    """(album rows, cards she answered picture by picture, pictures whose answer says who it is or that it is a stranger).
    One picture has one answer: her newest. "Can't tell" says nothing. The verdict of a card answered picture by picture is for the
    gate only: a long visit has pictures the card did not show her, and those learn nothing from it."""
    from sqlalchemy import text

    from app.vision_belief import kept_names, person_names
    from orion.memory.mesh_edge import PERSON_NAMES_SQL
    from orion.privacy.public_text import name_hashes, wholly_known

    if conn.execute(text("SELECT to_regclass('vision_picture_answer') IS NULL OR to_regclass('vision_who_card') IS NULL")).scalar():
        return [], frozenset(), frozenset()
    answers = conn.execute(text(_PICTURE_ANSWERS_SQL), {"kinds": list(PEOPLE_KINDS)}).fetchall()
    newest = {crop_id: (card_id, answer, true, others) for card_id, crop_id, answer, true, others in answers if answer != "unsure"}
    kept, people = kept_names(conn), person_names(conn)
    words = name_hashes(r[0] for r in conn.execute(text(PERSON_NAMES_SQL))) if people else frozenset()
    who = lambda label: kept.get(label.casefold(), label).strip().casefold()  # noqa: E731
    rows: List[dict] = []
    for crop_id, (card_id, answer, true, others) in newest.items():
        if answer == "named" and not true:
            continue
        # The Hub's rule for what Orion may read of a typed name (sitting_routes._who_it_was): any other name teaches only the "not".
        if answer == "named" and true.casefold() in people and wholly_known(true, words):
            rows.append({"person": names.get(true.casefold(), true), "crop_id": crop_id, "polarity": 1, "source": VISIT_RIGHT_SOURCE, "ask_id": card_id})
        for other in others:
            if answer == "stranger" or who(other) != who(true):
                rows.append({"person": names.get(other.casefold(), other), "crop_id": crop_id, "polarity": -1, "source": VISIT_WRONG_SOURCE,
                             "ask_id": card_id})
    return rows, frozenset(r[0] for r in answers), frozenset(newest)


def picture_same_exemplars(verdicts: Iterable[Tuple[Optional[str], ...]],
                           names: Dict[str, str], positives: AbstractSet[Tuple[str, str]],
                           negatives: AbstractSet[Tuple[str, str]]) -> Tuple[List[dict], dict]:
    """Picture verdicts -> +1 ``picture_same`` exemplars (pure).

    ``verdicts``: (crop_id, ask_id, verdict, verdict_name, group_label, group_kind
    [, crop_group_label]), oldest answer first. ``crop_group_label``: the name of
    the group the crop sits in NOW (None = unnamed or no group). ``names``: casefolded name -> display form.
    ``positives`` / ``negatives``: (casefolded person, crop_id) already +1 / -1
    for that person from any other source.

    Only ``same`` counts; ``different`` and ``unsure`` never make a positive. The
    person is the group's name NOW; when the picture's own name disagrees with
    it (the group was renamed since she answered) the picture is skipped: it is
    not clear which name she meant. A picture already +1 for that person (its
    named group already counts it) is not counted twice; a picture she also
    said is NOT that person is never a positive. A picture that has since moved
    into a group carrying another name is skipped: that group would hold two
    people's truths."""
    rows: List[dict] = []
    stats = {"picture_same_seen": 0, "picture_same_positives": 0, "picture_same_already_counted": 0,
             "picture_same_ruled_out": 0, "picture_same_name_changed": 0, "picture_same_not_person": 0,
             "picture_same_moved": 0}
    taken = set(positives)
    for crop_id, ask_id, verdict, vname, label, kind, *rest in verdicts:
        if verdict != "same" or not crop_id:
            continue
        stats["picture_same_seen"] += 1
        group = (label or "").strip()
        if not group or (kind or "") not in PEOPLE_KINDS:
            stats["picture_same_not_person"] += 1
            continue
        said = (vname or "").strip()
        if said and said.casefold() != group.casefold():
            stats["picture_same_name_changed"] += 1
            continue
        now_in = ((rest[0] if rest else None) or "").strip()
        if now_in and now_in.casefold() != group.casefold():
            stats["picture_same_moved"] += 1
            continue
        key = (group.casefold(), crop_id)
        if key in negatives:
            stats["picture_same_ruled_out"] += 1
            continue
        if key in taken:
            stats["picture_same_already_counted"] += 1
            continue
        taken.add(key)
        rows.append({"person": names.get(group.casefold(), group), "crop_id": crop_id, "polarity": 1,
                     "source": PICTURE_SAME_SOURCE, "ask_id": ask_id})
        stats["picture_same_positives"] += 1
    return rows, stats


def _picture_same_rows(conn, names: Dict[str, str], rows: List[dict]) -> Tuple[List[dict], dict]:
    """The ``picture_same`` exemplars implied by Juniper's "same" picture verdicts,
    deduped against ``rows`` (this pass's other sources) and against active
    exemplars written outside the reconcile (confirm_pick_yes, confirm_no, ...)."""
    from sqlalchemy import text

    pos = {(r["person"].strip().casefold(), r["crop_id"]) for r in rows if r["polarity"] == 1}
    neg = {(r["person"].strip().casefold(), r["crop_id"]) for r in rows if r["polarity"] == -1}
    for person, crop_id, pol in conn.execute(text(
            "SELECT person_label, crop_id, polarity FROM vision_person_exemplar "
            "WHERE revoked_at IS NULL AND NOT (source = ANY(:s))"), {"s": list(RECONCILED_SOURCES)}).fetchall():
        (pos if int(pol) == 1 else neg).add((person.strip().casefold(), crop_id))
    verdicts = conn.execute(text(
        "SELECT v.crop_id, v.ask_id, v.verdict, v.name, i.label, i.kind, ci.label FROM vision_ask_picture_verdict v "
        "JOIN vision_individual i ON i.individual_id = v.individual_id "
        "LEFT JOIN vision_crop_observation c ON c.crop_id = v.crop_id "
        "LEFT JOIN vision_individual ci ON ci.individual_id = c.individual_id "
        "WHERE v.verdict = 'same' AND v.crop_id IS NOT NULL "
        f"AND NOT {overridden_sql('v')} "
        "ORDER BY v.answered_at, v.ask_id, v.picture_index")).fetchall()
    return picture_same_exemplars([tuple(r) for r in verdicts], names, pos, neg)


def reconcile_exemplars(conn, rows: List[dict], now: datetime) -> Tuple[int, int]:
    """Insert new / revive revoked rows; revoke reconciled rows no longer implied."""
    from sqlalchemy import text

    added = 0
    ids = []
    for r in rows:
        eid = exemplar_id(r["person"], r["crop_id"], r["source"])
        ids.append(eid)
        added += conn.execute(text(
            "INSERT INTO vision_person_exemplar (exemplar_id, person_label, crop_id, polarity, source, ask_id, added_at) "
            "VALUES (:e, :p, :c, :pol, :s, :a, :t) ON CONFLICT (exemplar_id) DO UPDATE SET revoked_at = NULL "
            "WHERE vision_person_exemplar.revoked_at IS NOT NULL"),
            {"e": eid, "p": r["person"], "c": r["crop_id"], "pol": r["polarity"], "s": r["source"],
             "a": r["ask_id"], "t": now}).rowcount or 0
    revoked = conn.execute(text(
        "UPDATE vision_person_exemplar SET revoked_at = :t WHERE revoked_at IS NULL "
        "AND source = ANY(:s) AND NOT (exemplar_id = ANY(:ids))"),
        {"t": now, "s": list(RECONCILED_SOURCES), "ids": ids}).rowcount or 0
    return added, revoked


def build_album(ex: Sequence[Tuple[str, str, int]], crops: Dict[str, Crop]) -> Dict[str, Dict[int, List[Crop]]]:
    """(person, crop_id, polarity) rows -> person -> polarity -> crops. Names
    that differ only in casing are one person (rows keep the spelling they were
    written with). A crop that is both +1 and -1 for a person counts as -1;
    vanished crops drop."""
    names = canonical_names(p for p, _, _ in ex)
    ex = [(names.get(p.strip().casefold(), p), c, pol) for p, c, pol in ex]
    negs = {(p, c) for p, c, pol in ex if pol == -1}
    album: Dict[str, Dict[int, List[Crop]]] = {}
    seen = set()
    for person, crop_id, pol in ex:
        c = crops.get(crop_id)
        if c is None or (pol == 1 and (person, crop_id) in negs) or (person, crop_id, pol) in seen:
            continue
        seen.add((person, crop_id, pol))
        album.setdefault(person, {}).setdefault(int(pol), []).append(c)
    return album


def load_crops_by_id(conn, crop_ids: Iterable[str], tz: ZoneInfo) -> Dict[str, Crop]:
    ids = sorted(set(crop_ids))
    return {c.crop_id: c for c in _load_crops(conn, "crop_id = ANY(:i)", {"i": ids}, tz)} if ids else {}


def regroup_confirmed_orphans(conn, crops: Dict[str, Crop]) -> Dict[str, Crop]:
    """An album crop that is no longer in any group (``orphan:<crop_id>``) goes
    back to the group Juniper confirmed it in (its newest "same" picture
    verdict), so one walk-past stays one group in the bars and the eval rather
    than one group per picture. Orphans with no such verdict stay alone."""
    from dataclasses import replace

    from sqlalchemy import text

    orphans = sorted(k for k, c in crops.items() if c.cluster.startswith("orphan:"))
    if not orphans:
        return crops
    out = dict(crops)
    for crop_id, iid in conn.execute(text(
            "SELECT DISTINCT ON (crop_id) crop_id, individual_id FROM vision_ask_picture_verdict "
            "WHERE crop_id = ANY(:i) AND verdict = 'same' ORDER BY crop_id, answered_at DESC"),
            {"i": orphans}).fetchall():
        out[crop_id] = replace(out[crop_id], cluster=iid)
    return out


def load_album(conn, tz: ZoneInfo) -> Tuple[Dict[str, Dict[int, List[Crop]]], str]:
    """Active exemplars with their vectors, and a fingerprint of the album."""
    from sqlalchemy import text

    ex = conn.execute(text(
        "SELECT exemplar_id, person_label, crop_id, polarity FROM vision_person_exemplar "
        "WHERE revoked_at IS NULL ORDER BY exemplar_id")).fetchall()
    fingerprint = hashlib.md5(("|".join(r[0] for r in ex) + "|" + MODEL_VERSION).encode()).hexdigest()
    rows = [(r[1], r[2], int(r[3])) for r in ex]
    crops = regroup_confirmed_orphans(conn, load_crops_by_id(conn, (r[1] for r in rows), tz))
    return build_album(rows, crops), fingerprint


def fit_all(album: Dict[str, Dict[int, List[Crop]]], cfg: PersonModelConfig,
            street: Optional[Dict[str, List[Crop]]] = None,
            face_street: Optional[Dict[str, List[Crop]]] = None,
            not_people: AbstractSet[str] = frozenset(),
            scorer: Optional[Scorer] = None) -> Dict[Tuple[str, str], Bar]:
    """Every person's bar on every channel their album has. ``face_street``:
    the longer street the face channel calibrates on (None = ``street``)."""
    bars = {}
    if scorer is None:
        scorer = Scorer(album, cfg, street, face_street)
    for person in sorted(album):
        for ch in CHANNELS:
            if any(ch in c.vecs for c in album[person].get(1, [])):
                pool = face_street if ch == "face" and face_street is not None else street
                bars[(person, ch)] = fit_bar(person, ch, album, cfg, pool, not_people, scorer).bar
    return bars


def _write_bars(conn, bars: Dict[Tuple[str, str], Bar], fingerprint: str, now: datetime) -> None:
    from sqlalchemy import text

    conn.execute(text("DELETE FROM vision_person_bar"))
    for b in bars.values():
        conn.execute(text(
            "INSERT INTO vision_person_bar (person_label, channel, accept_at, reject_below, n_genuine, n_impostor, "
            "album_fingerprint, model_version, fitted_at) VALUES (:p, :c, :a, :r, :g, :i, :f, :v, :t)"),
            {"p": b.person, "c": b.channel, "a": b.accept_at, "r": b.reject_below, "g": b.n_genuine,
             "i": b.n_impostor, "f": fingerprint, "v": MODEL_VERSION, "t": now})


def unnamed_clusters(conn, now: datetime, cfg: PersonModelConfig, tz: ZoneInfo,
                     days: Optional[float] = None) -> Dict[str, List[Crop]]:
    """Unnamed, moving person clusters seen in the last ``days`` (default
    ``cfg.candidate_days``): cluster -> its newest ATTRIBUTION_CROPS crops."""
    from sqlalchemy import text

    ids = [r[0] for r in conn.execute(text(
        "SELECT individual_id FROM vision_individual WHERE label IS NULL AND NOT stationary "
        "AND kind = ANY(:k) AND last_seen_at > :since"),
        {"k": list(PEOPLE_KINDS),
         "since": now - timedelta(days=cfg.candidate_days if days is None else days)}).fetchall()]
    if not ids:
        return {}
    crops = _load_crops(conn, "crop_id IN (SELECT crop_id FROM (SELECT crop_id, row_number() OVER "
                        "(PARTITION BY individual_id ORDER BY observed_at DESC) AS n FROM vision_crop_observation "
                        "WHERE individual_id = ANY(:i)) x WHERE n <= :n)", {"i": ids, "n": ATTRIBUTION_CROPS}, tz)
    out: Dict[str, List[Crop]] = {}
    for c in crops:
        out.setdefault(c.cluster, []).append(c)
    return out


def street_pools(conn, now: datetime, cfg: PersonModelConfig, tz: ZoneInfo
                 ) -> Tuple[Dict[str, List[Crop]], Dict[str, List[Crop]]]:
    """(street, face_street): the guess street (``candidate_days``) and the
    street face bars are fitted on (``face_candidate_days``; the same dict when
    that is not longer). Unnamed clusters unseen for VISION_SIGHTING_RETENTION_DAYS
    (90) are pruned, so a longer face window finds nothing more."""
    if cfg.face_candidate_days <= cfg.candidate_days:
        street = unnamed_clusters(conn, now, cfg, tz)
        return street, street
    from sqlalchemy import text

    face_street = unnamed_clusters(conn, now, cfg, tz, days=cfg.face_candidate_days)
    recent = {r[0] for r in conn.execute(text(
        "SELECT individual_id FROM vision_individual WHERE individual_id = ANY(:i) AND last_seen_at > :since"),
        {"i": list(face_street), "since": now - timedelta(days=cfg.candidate_days)}).fetchall()} if face_street else set()
    return {k: v for k, v in face_street.items() if k in recent}, face_street


# A clue box counts as "next to" the person within this many person-heights sideways,
# in the same frame (services/orion-sql-writer/evals/run_clue_rates_eval.py measured it).
CLUE_NEAR_HEIGHTS = 1.0

# Per camera: the walkway boxed strollers from 2026-11-18, the doorbell only from
# 2026-11-24, the office never. A camera that has not boxed a kind yet must not count
# its passages as "no <kind>".
_CLUE_STARTS_SQL = ("SELECT label, stream_id, min(observed_at) FROM vision_crop_observation "
                    "WHERE label = ANY(:kinds) GROUP BY label, stream_id")

_CROP_CLUES_SQL = """
WITH starts AS (
  SELECT label, stream_id, since FROM unnest(CAST(:start_kinds AS text[]), CAST(:start_streams AS text[]),
                                             CAST(:start_at AS timestamptz[])) AS s(label, stream_id, since))
SELECT c.crop_id,
       c.stream_id || '|' || coalesce(c.individual_id, c.crop_id) || '|'
         || to_char(date_trunc('minute', c.observed_at), 'YYYY-MM-DD"T"HH24:MI') AS passage,
       coalesce(array_agg(DISTINCT o.label) FILTER (WHERE o.label IS NOT NULL), '{}') AS clues,
       coalesce((SELECT array_agg(s.label) FROM starts s
                 WHERE s.stream_id = c.stream_id AND s.since <= c.observed_at), '{}') AS eligible
FROM vision_crop_observation c
LEFT JOIN vision_crop_observation o ON o.stream_id = c.stream_id AND o.observed_at = c.observed_at
  AND o.label = ANY(:kinds) AND cardinality(c.box_xyxy) = 4 AND cardinality(o.box_xyxy) = 4
  AND abs(((o.box_xyxy[1] + o.box_xyxy[3]) / 2) - ((c.box_xyxy[1] + c.box_xyxy[3]) / 2))
      < :near * (c.box_xyxy[4] - c.box_xyxy[2])
WHERE c.crop_id = ANY(:ids)
GROUP BY c.crop_id, passage
"""


def load_crop_clues(conn, crop_ids: Iterable[str], kinds: Sequence[str]) -> Dict[str, ClueObs]:
    """crop_id -> (passage key, clue kinds boxed next to the person in that frame,
    clue kinds the detector had started boxing ON THAT CAMERA by then)."""
    from sqlalchemy import text

    ids = sorted(set(crop_ids))
    if not ids or not kinds:
        return {}
    # When the detector first boxed each kind on each camera: one scan per cycle, not one per crop.
    starts = conn.execute(text(_CLUE_STARTS_SQL), {"kinds": list(kinds)}).fetchall()
    return {r[0]: (r[1], frozenset(r[2] or ()), frozenset(r[3] or ())) for r in conn.execute(
        text(_CROP_CLUES_SQL), {"ids": ids, "kinds": list(kinds), "near": CLUE_NEAR_HEIGHTS,
                                "start_kinds": [s[0] for s in starts], "start_streams": [s[1] for s in starts],
                                "start_at": [s[2] for s in starts]}).fetchall()}


def clue_inputs(album: Dict[str, Dict[int, List[Crop]]], street: Dict[str, List[Crop]],
                obs: Dict[str, ClueObs]
                ) -> Tuple[Dict[str, ClueCounts], Dict[str, ClueCounts], ClueCounts]:
    """(cluster -> counts for each street cluster, person -> counts of their +1 album,
    street counts over every street crop): the ``clues`` argument of ``attribute``."""
    def counts(crops: Iterable[Crop]) -> ClueCounts:
        return clue_counts(obs[c.crop_id] for c in crops if c.crop_id in obs)
    return ({cid: counts(cs) for cid, cs in street.items()},
            {p: counts(pols.get(1, [])) for p, pols in album.items()},
            counts(c for cs in street.values() for c in cs))


def not_a_person_names(conn) -> FrozenSet[str]:
    """Casefolded labels Juniper marked as not one real person: the display name
    of every ``person`` row with status ``not_a_person`` or role ``animal``, and the label of every
    camera cluster linked to one (people one-record, PR #2852), minus any name
    an ``active`` person row also carries (a lagging link or a merge never
    turns a real person into a thing). Empty when the person tables are missing
    (then every label counts as a person)."""
    from sqlalchemy import text

    if conn.execute(text("SELECT to_regclass('person') IS NULL OR to_regclass('person_link') IS NULL")).scalar():
        return frozenset()
    rows = conn.execute(text(
        "SELECT p.display_name FROM person p WHERE p.status = 'not_a_person' OR p.role = 'animal' "
        "UNION SELECT i.label FROM person p JOIN person_link l ON l.person_id = p.person_id "
        "AND l.revoked_at IS NULL AND l.source_kind = 'vision_individual' "
        "JOIN vision_individual i ON i.individual_id = l.source_ref "
        "WHERE p.status = 'not_a_person' AND i.label IS NOT NULL")).fetchall()
    active = {r[0].strip().casefold() for r in conn.execute(text(
        "SELECT display_name FROM person WHERE status <> 'not_a_person' AND role <> 'animal'")).fetchall() if r[0]}
    return frozenset(n for n in (r[0].strip().casefold() for r in rows if r[0] and r[0].strip())
                     if n not in active)


def _blocked(conn) -> Dict[str, set]:
    """cluster -> persons Juniper said it is not (a -1 exemplar on one of its crops)."""
    from sqlalchemy import text

    out: Dict[str, set] = {}   # cluster -> casefolded names
    for iid, person in conn.execute(text(
            "SELECT DISTINCT c.individual_id, e.person_label FROM vision_person_exemplar e "
            "JOIN vision_crop_observation c ON c.crop_id = e.crop_id "
            "WHERE e.polarity = -1 AND e.revoked_at IS NULL AND c.individual_id IS NOT NULL")).fetchall():
        out.setdefault(iid, set()).add(person.strip().casefold())
    return out


def veto_exempt_streams(priors: Dict[str, Dict[str, float]]) -> FrozenSet[str]:
    """Streams the age veto never touches: every camera with a (non-empty)
    prior. Same rule ``attribute()`` applies; the eval uses this to match it."""
    return frozenset(s for s, p in (priors or {}).items() if p)


def cluster_age_bands(clusters: Dict[str, List[Crop]]) -> Dict[str, str]:
    """cluster -> "child" | "adult" read from its crops' stored body vectors
    (orion/vision/age_band.py). Clusters with no confident read are absent.
    The read is never stored: it lives for one guess cycle."""
    from orion.vision.age_band import cluster_age_band, p_child

    out: Dict[str, str] = {}
    for cid, crops in clusters.items():
        band = cluster_age_band(p_child(c.vecs.get("body"), c.body_model or None) for c in crops)
        if band is not None:
            out[cid] = band
    return out


def load_person_age_bands(conn, now: datetime, max_age_days: float) -> Dict[str, str]:
    """casefolded album name -> "child" | "adult", ONLY from Juniper's stated
    ages (``person_fact`` category ``age``, newer than ``max_age_days``). The
    names are the person's display name, the names of people merged into it,
    and the labels of the camera clusters linked to them. No album-consensus
    fallback: a person without an answer is never vetoed. A person (or a name)
    whose answers disagree takes its NEWEST answer, aged by the time since it
    was given (a "12" from two years ago reads 14). A name shared by two
    persons with different bands gets no band; an unanswered person who shares
    a display name or cluster label with an answered one inherits that band
    (the album is keyed by name). ``not_a_person`` rows and animals never give or carry a
    band. Empty when the person tables are missing."""
    from sqlalchemy import text

    from orion.vision.age_band import band_from_age_answer

    if conn.execute(text("SELECT to_regclass('person') IS NULL OR to_regclass('person_fact') IS NULL "
                         "OR to_regclass('person_link') IS NULL")).scalar():
        return {}
    # person.merged_into arrives with manual_migration_person_merge_v1.sql; without it
    # every person is its own root.
    has_merge = bool(conn.execute(text(
        "SELECT 1 FROM information_schema.columns WHERE table_schema = current_schema() "
        "AND table_name = 'person' AND column_name = 'merged_into'")).scalar())
    root = "COALESCE(p.merged_into, p.person_id)" if has_merge else "p.person_id"
    root_band: Dict[str, Optional[str]] = {}
    for rid, value, created in conn.execute(text(
            f"SELECT {root}, f.value_text, f.created_at FROM person_fact f "
            "JOIN person p ON p.person_id = f.person_id WHERE f.category = 'age' AND f.removed_at IS NULL "
            "AND f.created_at > :since AND p.status <> 'not_a_person' AND p.role <> 'animal' ORDER BY f.created_at DESC"),
            {"since": now - timedelta(days=max_age_days)}).fetchall():
        if rid in root_band:
            continue                  # newest parseable answer per person wins
        years_since = max(0.0, (now - created).total_seconds() / (365.25 * 86400)) if created else 0.0
        band = band_from_age_answer(value, years_since=years_since)
        if band is not None:
            root_band[rid] = band
    roots = {r: b for r, b in root_band.items() if b}
    if not roots:
        return {}
    name_band: Dict[str, Optional[str]] = {}
    for rid, name in conn.execute(text(
            f"SELECT {root}, p.display_name FROM person p WHERE {root} = ANY(:r) AND p.status <> 'not_a_person' "
            f"UNION SELECT {root}, i.label FROM person p "
            "JOIN person_link l ON l.person_id = p.person_id AND l.revoked_at IS NULL "
            "AND l.source_kind = 'vision_individual' JOIN vision_individual i ON i.individual_id = l.source_ref "
            f"WHERE {root} = ANY(:r) AND i.label IS NOT NULL AND p.status <> 'not_a_person'"),
            {"r": list(roots)}).fetchall():
        if not name or not name.strip():
            continue
        key, band = name.strip().casefold(), roots[rid]
        name_band[key] = band if name_band.get(key, band) == band else None
    return {k: v for k, v in name_band.items() if v}


def attribution_has_age_veto(conn) -> bool:
    """``vision_person_attribution.age_veto`` exists (manual_migration_vision_person_age_veto_v1.sql)."""
    from sqlalchemy import text

    return bool(conn.execute(text(
        "SELECT 1 FROM information_schema.columns WHERE table_schema = current_schema() "
        "AND table_name = 'vision_person_attribution' AND column_name = 'age_veto'")).scalar())


def attribution_has_basis(conn) -> bool:
    """``vision_person_attribution.basis`` exists (manual_migration_vision_person_basis_v1.sql)."""
    from sqlalchemy import text

    return bool(conn.execute(text(
        "SELECT 1 FROM information_schema.columns WHERE table_schema = current_schema() "
        "AND table_name = 'vision_person_attribution' AND column_name = 'basis'")).scalar())


def write_attributions(conn, guesses: List[dict], now: datetime) -> Tuple[int, int]:
    """Upsert the guesses. ``basis`` (prior | evidence) is written when the
    column exists; before the migration the guesses still land without it.
    ``age_veto`` (names the age-band veto struck, or NULL) likewise; it is
    overwritten on every upsert (NULL included, so a stale strike never stays)
    and cleared on every revoked row, whichever path revoked it."""
    from sqlalchemy import text

    from orion.vision.age_band import AGE_BAND_RULE

    with_basis = attribution_has_basis(conn)
    with_veto = attribution_has_age_veto(conn)
    cols, vals, upd = ("", "", "")
    if with_basis:
        cols, vals, upd = (cols + ", basis", vals + ", :basis", upd + ", basis = EXCLUDED.basis")
    if with_veto:
        cols, vals, upd = (cols + ", age_veto", vals + ", CAST(:age_veto AS jsonb)",
                           upd + ", age_veto = EXCLUDED.age_veto")
    keep = []
    for g in guesses:
        keep.append(f"{g['individual_id']}|{g['person_label']}")
        veto = json.dumps({"struck": list(g["age_veto"]), "rule": AGE_BAND_RULE}) if g.get("age_veto") else None
        conn.execute(text(
            "INSERT INTO vision_person_attribution (individual_id, person_label, channel, score, band, "
            f"model_version, decided_at{cols}) VALUES (:i, :p, :c, :s, :b, :v, :t{vals}) "
            "ON CONFLICT (individual_id, person_label, model_version) DO UPDATE SET channel = EXCLUDED.channel, "
            "score = EXCLUDED.score, band = EXCLUDED.band, decided_at = EXCLUDED.decided_at, "
            f"revoked_at = NULL{upd}"),
            {"i": g["individual_id"], "p": g["person_label"], "c": g["channel"], "s": g["score"], "b": g["band"],
             "v": MODEL_VERSION, "t": now, "basis": g.get("basis") or "evidence", "age_veto": veto})
    revoked = conn.execute(text(
        "UPDATE vision_person_attribution SET revoked_at = :t WHERE revoked_at IS NULL AND "
        "(model_version <> :v OR NOT ((individual_id || '|' || person_label) = ANY(:k)))"),
        {"t": now, "v": MODEL_VERSION, "k": keep}).rowcount or 0
    if with_veto:
        # Retention: a strike lives only on a live guess. Covers every revoke path
        # (this one, and the confirm-answer revokes in vision_individuals.py).
        conn.execute(text("UPDATE vision_person_attribution SET age_veto = NULL "
                          "WHERE revoked_at IS NOT NULL AND age_veto IS NOT NULL"))
    return len(guesses), revoked


def _camera_priors_checked() -> Tuple[Dict[str, Dict[str, float]], bool]:
    """(priors, loaded_ok). The age veto runs only when the priors file loaded:
    a broken file must not silently lift the office exemption."""
    from orion.person_model.camera_priors import load_camera_priors

    try:
        return load_camera_priors(), True
    except Exception as exc:  # noqa: BLE001
        logger.error("camera_priors_load_failed error=%s -- guessing by score on every camera; age veto off", exc)
        return {}, False


def _camera_priors() -> Dict[str, Dict[str, float]]:
    """Camera priors, or none on a broken file: the model then guesses by score
    everywhere, as before, and says so in the log."""
    from orion.person_model.camera_priors import load_camera_priors

    try:
        return load_camera_priors()
    except Exception as exc:  # noqa: BLE001
        logger.error("camera_priors_load_failed error=%s -- guessing by score on every camera", exc)
        return {}


def run_person_model(conn, now: datetime, cfg: PersonModelConfig) -> dict:
    """One cycle: reconcile the album, refit the bars (the street they are
    calibrated on changes every cycle), re-guess."""
    started = time.monotonic()
    tz = ZoneInfo(cfg.local_tz)
    if not tables_present(conn):
        return {"person_model": "skipped: apply services/orion-sql-db/manual_migration_vision_person_album_v1.sql"}
    rows, stats = desired_exemplars(conn, tz, picture_same=cfg.picture_same_positives)
    added, revoked = reconcile_exemplars(conn, rows, now)
    album, fingerprint = load_album(conn, tz)
    street, face_street = street_pools(conn, now, cfg, tz)
    not_people = not_a_person_names(conn) if cfg.alpha_split_people_only else frozenset()
    scoring = time.monotonic()
    scorer = Scorer(album, cfg, street, face_street)
    bars = fit_all(album, cfg, street, face_street, not_people, scorer)
    scoring_sec = time.monotonic() - scoring
    _write_bars(conn, bars, fingerprint, now)
    person_bands: Dict[str, str] = {}
    cluster_bands: Dict[str, str] = {}
    veto_trace: Dict[str, List[str]] = {}
    age_veto_error = None
    priors, priors_ok = _camera_priors_checked()
    if cfg.age_veto_enabled and not priors_ok:
        age_veto_error = "camera priors failed to load: veto off (office exemption unknown)"
    elif cfg.age_veto_enabled:
        # Fails open: an error here means no veto this cycle, never no guesses.
        try:
            with conn.begin_nested():
                person_bands = load_person_age_bands(conn, now, cfg.age_answer_max_age_days)
            cluster_bands = cluster_age_bands(street) if person_bands else {}
        except Exception as exc:  # noqa: BLE001
            person_bands, cluster_bands, age_veto_error = {}, {}, str(exc)[:200]
            logger.warning("person_age_veto_skipped error=%s", exc)
    clues = None
    clue_trace: Dict[str, Dict[str, float]] = {}
    clue_veto_error = None
    if cfg.clue_veto_enabled and not priors_ok:
        clue_veto_error = "camera priors failed to load: clue veto off (office exemption unknown)"
    elif cfg.clue_veto_enabled:
        # Fails open, like the age veto: an error means no clue veto this cycle, never no guesses.
        try:
            with conn.begin_nested():
                obs = load_crop_clues(conn, [c.crop_id for pols in album.values() for c in pols.get(1, [])]
                                      + [c.crop_id for cs in street.values() for c in cs], cfg.clue_kinds)
            clues = clue_inputs(album, street, obs)
        except Exception as exc:  # noqa: BLE001
            clues, clue_veto_error = None, str(exc)[:200]
            logger.warning("person_clue_veto_skipped error=%s", exc)
    uniforms = None
    uniform_trace: Dict[str, Tuple[str, str]] = {}
    uniform_veto_error = None
    if cfg.uniform_veto_enabled and not priors_ok:
        uniform_veto_error = "camera priors failed to load: uniform veto off (office exemption unknown)"
    elif cfg.uniform_veto_enabled:
        # Fails open, like the two above. It reads vectors already loaded; the one possible query is in a savepoint.
        try:
            things = not_people
            if not cfg.alpha_split_people_only:        # not loaded above
                with conn.begin_nested():
                    things = not_a_person_names(conn)
            reads = {cid: uniform_mean(cs) for cid, cs in street.items()}
            uniforms = ({cid: r for cid, r in reads.items() if r is not None},
                        uniform_days(album, things))
            if reads and not uniforms[0]:      # say it: every count below would look like a quiet day
                uniform_veto_error = "no group could be read: did the body vector model change?"
                logger.warning("person_uniform_veto_blind groups=%d", len(reads))
        except Exception as exc:  # noqa: BLE001
            uniforms, uniform_veto_error = None, str(exc)[:200]
            logger.warning("person_uniform_veto_skipped error=%s", exc)
    scoring = time.monotonic()
    guesses = attribute(street, album, bars, _blocked(conn), cfg, priors=priors,
                        person_bands=person_bands, cluster_bands=cluster_bands, veto_trace=veto_trace,
                        clues=clues, clue_trace=clue_trace,
                        uniforms=uniforms, uniform_trace=uniform_trace, scorer=scorer)
    scoring_sec += time.monotonic() - scoring
    for cid, names in sorted(clue_trace.items()):
        logger.info("person_clue_veto individual_id=%s names=%s", cid,
                    ",".join(f"{k}:{v}" for k, v in names.items()))
    for cid, (name, why) in sorted(uniform_trace.items()):
        logger.info("person_uniform_veto individual_id=%s name=%s why=%s", cid, name, why)
    # Guesses the rule could speak about, so 0 vetoes with some judged reads as "nothing to say".
    judged = unread = 0
    if uniforms:
        unread = len(street) - len(uniforms[0])     # new groups after a change of body model show up here at once
        named = {**{g["individual_id"]: g["person_label"] for g in guesses},
                 **{cid: name for cid, (name, _why) in uniform_trace.items()}}
        streams = {cid: cluster_stream(street[cid]) for cid in named}
        judged = uniform_judged(((c, n) for c, n in named.items() if not priors.get(streams[c])),
                                uniforms[0], streams, uniforms[1])
    guessed = {g["individual_id"] for g in guesses}
    all_struck = sorted(c for c in veto_trace if c not in guessed)
    for cid in all_struck:
        logger.info("person_age_veto_all_struck individual_id=%s struck=%s", cid, ",".join(veto_trace[cid]))
    n, gone = write_attributions(conn, guesses, now)
    return {
        "person_exemplars_added": added, "person_exemplars_revoked": revoked,
        "person_impure_clusters": stats["impure_clusters"],
        "person_picture_same_exemplars": stats.get("picture_same_positives", 0),
        "person_people": len(album), "person_split_people": people_count(album, cfg, not_people),
        "person_street_clusters": len(street), "person_face_street_clusters": len(face_street),
        "person_accept_bars": sum(1 for b in bars.values() if b.accept_at is not None), "person_guesses": n,
        "person_accepts": sum(1 for g in guesses if g["band"] == "accept"),
        "person_prior_guesses": sum(1 for g in guesses if g.get("basis") == "prior"),
        "person_guesses_revoked": gone,
        "person_age_bands_people": len(person_bands), "person_age_bands_clusters": len(cluster_bands),
        "person_age_vetoes": len(veto_trace), "person_age_veto_all_struck": len(all_struck),
        **({"person_age_veto_error": age_veto_error} if age_veto_error else {}),
        "person_clue_vetoes": len(clue_trace),
        "person_clue_veto_dropped": sum(1 for c in clue_trace if c not in guessed),
        **({"person_clue_veto_error": clue_veto_error} if clue_veto_error else {}),
        "person_uniform_judged": judged, "person_uniform_unread": unread, "person_uniform_vetoes": len(uniform_trace),
        "person_uniform_veto_dropped": sum(1 for c in uniform_trace if c not in guessed),
        **({"person_uniform_veto_error": uniform_veto_error} if uniform_veto_error else {}),
        # Person matching waits for this pass (issue #5800): its length, and how it scored.
        "person_model_sec": round(time.monotonic() - started, 1), "person_scoring_sec": round(scoring_sec, 1),
        "person_scores_batched": scorer.counts["in_full"], "person_clusters_scored_alone": scorer.counts["clusters_alone"],
    }

"""Surprise edge weighting (PMI), hub-cost graph traversal, and A2 acceptance checks.

Pure: no I/O, no database, no network.

Spec: docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md
(Layer A2, rules R19, R25, R26, and the A2 acceptance checks):
  * PMI edge weighting once a pair has co-occurred >= 5 times, using a lower bound of
    pointwise mutual information with add-one smoothing so a rare pair cannot become strong;
    below 5, fall back to the kind prior (R19).
  * Hub-cost discount: passing through a high-degree intermediate node pays a logarithmic
    penalty ``hub_alpha * ln(degree)`` so hubs ("Orion", "Juniper") do not collapse distance.
  * Shortest-path distance and bounded-hop checks with optional hard hub exclusion (A2 check:
    a dream, a read, and a curiosity finding about the same subject within 3 hops without
    passing through "Orion" or "Juniper").
  * Isolated-node share: pass/fail on earned edges only (< 10%), all-edges share printed
    beside it without passing or failing (R19/R26), uptake-unknown edges counted apart (R25).
  * Held-out cite ranking: graph distance ranks held-out cites above time-shuffled pairs (R19).
"""

from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import median
from typing import Collection, Iterable, Mapping, Optional, Sequence

from orion.schemas.working_context import ORIGIN_EARNED

PMI_MIN_COOCCURRENCE = 5
DEFAULT_PMI_Z = 1.96
DEFAULT_SMOOTHING = 1.0
DEFAULT_MIN_WEIGHT = 0.05
DEFAULT_HUB_ALPHA = 1.0
ISOLATED_EARNED_MAX_SHARE = 0.10

# Kind priors when pair co-occurrence < PMI_MIN_COOCCURRENCE (R19).
KIND_PRIORS: dict[str, float] = {
    "cites": 1.0,
    "caused": 1.0,
    "same_entity": 1.0,
    "same_concept": 1.0,
    "about": 1.0,
    "followed": 0.5,
}

# Common canonical hub refs representing Orion and Juniper (callers may pass custom sets too).
DEFAULT_HUB_NODES: frozenset[str] = frozenset(
    {
        "person:orion",
        "person:juniper",
        "referent:orion",
        "referent:juniper",
        "concept:orion",
        "concept:juniper",
    }
)

UPTAKE_UNKNOWN = "uptake_unknown"


@dataclass(frozen=True)
class EdgeRecord:
    """One experience graph edge for weighting, traversal, and A2 checks."""

    from_ref: str
    to_ref: str
    kind: str
    weight: float = 1.0
    origin: str = ORIGIN_EARNED
    uptake: Optional[str] = None  # None | "taken_up" | "not_taken_up" | "uptake_unknown" | "pending"


@dataclass(frozen=True)
class PathResult:
    """Shortest weighted path between two refs."""

    distance: float
    hops: int
    path: tuple[str, ...]


@dataclass(frozen=True)
class IsolatedNodeReport:
    """A2 isolated-node shares (R19, R25, R26)."""

    total_experiences: int
    isolated_earned: int
    isolated_earned_share: float
    isolated_all: int
    isolated_all_share: float
    uptake_unknown_edges: int
    passed: bool


@dataclass(frozen=True)
class HoldoutRankingReport:
    """A2 held-out cite ranking vs time-shuffled pairs (R19)."""

    heldout_count: int
    shuffled_count: int
    auc: float
    heldout_reachable_share: float
    shuffled_reachable_share: float
    heldout_median_distance: Optional[float]
    shuffled_median_distance: Optional[float]
    passed: bool


def pmi_lower_bound(
    pair_count: int,
    count_a: int,
    count_b: int,
    total_events: int,
    *,
    z: float = DEFAULT_PMI_Z,
    smoothing: float = DEFAULT_SMOOTHING,
) -> float:
    """Lower bound of pointwise mutual information (natural log) with add-one smoothing (R19).

    ``pmi = ln(P(a, b) / (P(a) * P(b)))`` with add-``smoothing`` on counts and denominator,
    minus ``z * se`` where ``se = sqrt(1/(pair_count + s) - 1/(total_events + s))`` is the
    delta-method standard error of ``ln P(a, b)``. A rare co-occurrence shrinks sharply; a
    high-frequency hub has ``P(a) ~ 1`` and therefore low surprise.
    """
    if total_events <= 0 or pair_count < 0 or count_a < 0 or count_b < 0:
        raise ValueError("counts must be non-negative and total_events must be positive")
    if pair_count > total_events or count_a > total_events or count_b > total_events:
        raise ValueError("counts cannot exceed total_events")
    if smoothing <= 0.0:
        raise ValueError("smoothing must be positive")
    if z < 0.0:
        raise ValueError("z must be non-negative")

    denom = float(total_events) + smoothing
    p_ab = (float(pair_count) + smoothing) / denom
    p_a = (float(count_a) + smoothing) / denom
    p_b = (float(count_b) + smoothing) / denom
    pmi = math.log(p_ab / (p_a * p_b))
    variance = max(0.0, (1.0 / (float(pair_count) + smoothing)) - (1.0 / denom))
    se = math.sqrt(variance)
    return pmi - z * se


def edge_weight(
    kind: str,
    *,
    pair_count: int,
    count_a: int,
    count_b: int,
    total_events: int,
    kind_priors: Optional[Mapping[str, float]] = None,
    min_support: int = PMI_MIN_COOCCURRENCE,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    z: float = DEFAULT_PMI_Z,
    smoothing: float = DEFAULT_SMOOTHING,
) -> tuple[float, str]:
    """Return ``(weight, basis)`` where ``basis`` is ``"pmi"`` or ``"prior"`` (R19).

    Uses ``pmi_lower_bound`` only when ``pair_count >= min_support`` (default 5); below that,
    falls back to the prior weight for ``kind``. Always returns a strictly positive weight
    (``>= min_weight``) so downstream distance ``1 / weight`` and ``ExperienceEdgeV1`` stay valid.
    """
    priors = KIND_PRIORS if kind_priors is None else kind_priors
    prior = float(priors.get(kind, 1.0))
    if pair_count < min_support or total_events <= 0:
        return prior, "prior"
    lb = pmi_lower_bound(pair_count, count_a, count_b, total_events, z=z, smoothing=smoothing)
    return max(float(min_weight), lb), "pmi"


def compute_pair_weights(
    edges: Sequence[EdgeRecord],
    *,
    kind_priors: Optional[Mapping[str, float]] = None,
    min_support: int = PMI_MIN_COOCCURRENCE,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    z: float = DEFAULT_PMI_Z,
    smoothing: float = DEFAULT_SMOOTHING,
) -> list[tuple[EdgeRecord, str]]:
    """Re-weight a batch of edges from their co-occurrence counts.

    Counts unordered pairs ``(min(a, b), max(a, b))`` and per-endpoint marginals across the
    provided edge set, skipping self-loops. Returns ``[(updated_edge, basis), ...]``.
    """
    valid = [e for e in edges if e.from_ref != e.to_ref]
    total = len(valid)
    pair_counts: Counter[tuple[str, str]] = Counter()
    node_counts: Counter[str] = Counter()
    for e in valid:
        pair = (e.from_ref, e.to_ref) if e.from_ref < e.to_ref else (e.to_ref, e.from_ref)
        pair_counts[pair] += 1
        node_counts[e.from_ref] += 1
        node_counts[e.to_ref] += 1

    out: list[tuple[EdgeRecord, str]] = []
    for e in valid:
        pair = (e.from_ref, e.to_ref) if e.from_ref < e.to_ref else (e.to_ref, e.from_ref)
        w, basis = edge_weight(
            e.kind,
            pair_count=pair_counts[pair],
            count_a=node_counts[e.from_ref],
            count_b=node_counts[e.to_ref],
            total_events=total,
            kind_priors=kind_priors,
            min_support=min_support,
            min_weight=min_weight,
            z=z,
            smoothing=smoothing,
        )
        out.append(
            (
                EdgeRecord(
                    from_ref=e.from_ref,
                    to_ref=e.to_ref,
                    kind=e.kind,
                    weight=w,
                    origin=e.origin,
                    uptake=e.uptake,
                ),
                basis,
            )
        )
    return out


def hub_penalty(degree: int, *, hub_alpha: float = DEFAULT_HUB_ALPHA) -> float:
    """Cost charged for routing through an intermediate node of degree ``degree``.

    Degree 0 or 1 pays 0.0; higher-degree hubs pay ``hub_alpha * ln(degree)``.
    """
    if hub_alpha < 0.0:
        raise ValueError("hub_alpha must be non-negative")
    if degree <= 1 or hub_alpha == 0.0:
        return 0.0
    return hub_alpha * math.log(float(degree))


class ExperienceGraph:
    """Undirected weighted experience graph supporting hub-cost shortest paths (Layer A2).

    Edges marked ``uptake == "uptake_unknown"`` are excluded by default (R25). Multiple edges
    between the same pair keep the highest weight (shortest step).
    """

    def __init__(
        self,
        edges: Iterable[EdgeRecord],
        *,
        earned_only: bool = False,
        exclude_uptake_unknown: bool = True,
    ) -> None:
        self.adj: dict[str, dict[str, float]] = defaultdict(dict)
        self.edge_count = 0
        self.uptake_unknown_skipped = 0
        for e in edges:
            if e.from_ref == e.to_ref or e.weight <= 0.0:
                continue
            if exclude_uptake_unknown and e.uptake == UPTAKE_UNKNOWN:
                self.uptake_unknown_skipped += 1
                continue
            if earned_only and e.origin != ORIGIN_EARNED:
                continue
            self.edge_count += 1
            for a, b in ((e.from_ref, e.to_ref), (e.to_ref, e.from_ref)):
                prev = self.adj[a].get(b, 0.0)
                if e.weight > prev:
                    self.adj[a][b] = e.weight

    def degree(self, node: str) -> int:
        return len(self.adj.get(node, ()))

    def neighbors(self, node: str) -> Mapping[str, float]:
        return self.adj.get(node, {})

    def weighted_distance(
        self,
        start: str,
        goal: str,
        *,
        hub_alpha: float = DEFAULT_HUB_ALPHA,
        excluded_nodes: Collection[str] = (),
        max_hops: Optional[int] = None,
    ) -> Optional[PathResult]:
        """Shortest hub-penalized weighted path from ``start`` to ``goal``, or None if unreachable.

        Step cost across edge ``(u, v)`` of weight ``w`` is ``(1 / w) + hub_penalty(deg(v))`` when
        ``v`` is an intermediate node (``v != goal``), or ``1 / w`` when entering ``goal``.
        Nodes in ``excluded_nodes`` cannot be traversed (neither as intermediate nor endpoint).
        """
        blocked = frozenset(excluded_nodes)
        if start in blocked or goal in blocked:
            return None
        if start == goal:
            return PathResult(distance=0.0, hops=0, path=(start,))
        if start not in self.adj or goal not in self.adj:
            return None
        if max_hops is not None and max_hops <= 0:
            return None

        # When max_hops is set, track best cost per (node, hops) so a low-cost path with too many
        # hops never shadows a feasible path within max_hops.
        queue: list[tuple[float, int, str, tuple[str, ...]]] = [(0.0, 0, start, (start,))]
        best_unbounded: dict[str, float] = {start: 0.0}
        best_bounded: dict[tuple[str, int], float] = {(start, 0): 0.0}

        while queue:
            cost, hops, node, path = heapq.heappop(queue)
            if node == goal:
                return PathResult(distance=cost, hops=hops, path=path)
            if max_hops is None:
                if cost > best_unbounded.get(node, math.inf) + 1e-12:
                    continue
            else:
                if cost > best_bounded.get((node, hops), math.inf) + 1e-12:
                    continue
                if hops >= max_hops:
                    continue

            for nxt, w in self.adj[node].items():
                if nxt in blocked:
                    continue
                step = (1.0 / w) + (0.0 if nxt == goal else hub_penalty(self.degree(nxt), hub_alpha=hub_alpha))
                ncost = cost + step
                nhops = hops + 1
                if max_hops is None:
                    if ncost < best_unbounded.get(nxt, math.inf) - 1e-12:
                        best_unbounded[nxt] = ncost
                        heapq.heappush(queue, (ncost, nhops, nxt, (*path, nxt)))
                else:
                    # Dominated if any <= nhops already reached nxt with <= ncost.
                    dominated = any(
                        best_bounded.get((nxt, h), math.inf) <= ncost + 1e-12 for h in range(nhops + 1)
                    )
                    if not dominated:
                        best_bounded[(nxt, nhops)] = ncost
                        heapq.heappush(queue, (ncost, nhops, nxt, (*path, nxt)))
        return None

    def within_hops_excluding_hubs(
        self,
        refs: Sequence[str],
        *,
        max_hops: int = 3,
        excluded_hubs: Collection[str] = DEFAULT_HUB_NODES,
        hub_alpha: float = DEFAULT_HUB_ALPHA,
    ) -> bool:
        """True iff every pair in ``refs`` is connected within ``max_hops`` without touching ``excluded_hubs``.

        Directly tests the Layer A2 acceptance check: a dream, a read, and a curiosity finding
        about the same subject are within 3 hops without passing through "Orion" or "Juniper".
        """
        unique = list(dict.fromkeys(refs))
        if len(unique) < 2:
            return True
        for i, a in enumerate(unique):
            for b in unique[i + 1 :]:
                res = self.weighted_distance(
                    a, b, hub_alpha=hub_alpha, excluded_nodes=excluded_hubs, max_hops=max_hops
                )
                if res is None or res.hops > max_hops:
                    return False
        return True


def isolated_node_report(
    experience_refs: Collection[str],
    edges: Sequence[EdgeRecord],
    *,
    max_isolated_share: float = ISOLATED_EARNED_MAX_SHARE,
) -> IsolatedNodeReport:
    """Compute isolated-node shares for earned edges vs all edges (R19, R25, R26).

    ``passed`` uses ``isolated_earned_share < max_isolated_share`` (default 0.10).
    ``isolated_all_share`` is reported beside it and never passes or fails the check (R26).
    Edges with ``uptake == "uptake_unknown"`` are counted apart and excluded from both (R25).
    """
    experiences = frozenset(experience_refs)
    total = len(experiences)
    connected_earned: set[str] = set()
    connected_all: set[str] = set()
    uptake_unknown_edges = 0

    for e in edges:
        if e.from_ref == e.to_ref or e.weight <= 0.0:
            continue
        if e.uptake == UPTAKE_UNKNOWN:
            uptake_unknown_edges += 1
            continue
        for end in (e.from_ref, e.to_ref):
            if end in experiences:
                connected_all.add(end)
                if e.origin == ORIGIN_EARNED:
                    connected_earned.add(end)

    if total == 0:
        return IsolatedNodeReport(
            total_experiences=0,
            isolated_earned=0,
            isolated_earned_share=0.0,
            isolated_all=0,
            isolated_all_share=0.0,
            uptake_unknown_edges=uptake_unknown_edges,
            passed=True,
        )

    iso_earned = total - len(connected_earned)
    iso_all = total - len(connected_all)
    earned_share = iso_earned / total
    all_share = iso_all / total
    return IsolatedNodeReport(
        total_experiences=total,
        isolated_earned=iso_earned,
        isolated_earned_share=earned_share,
        isolated_all=iso_all,
        isolated_all_share=all_share,
        uptake_unknown_edges=uptake_unknown_edges,
        passed=earned_share < max_isolated_share,
    )


def heldout_cite_ranking(
    graph: ExperienceGraph,
    heldout_pairs: Sequence[tuple[str, str]],
    shuffled_pairs: Sequence[tuple[str, str]],
    *,
    hub_alpha: float = DEFAULT_HUB_ALPHA,
    excluded_nodes: Collection[str] = (),
    max_hops: Optional[int] = None,
) -> HoldoutRankingReport:
    """Rank held-out cites against time-shuffled pairs by graph distance (R19).

    Lower distance is better. Returns the pairwise AUC (chance a held-out cite has smaller
    distance than a shuffled pair; 0.50 = random, > 0.50 = graph distance ranks cites closer).
    """
    def _dists(pairs: Sequence[tuple[str, str]]) -> list[float]:
        out: list[float] = []
        for a, b in pairs:
            res = graph.weighted_distance(a, b, hub_alpha=hub_alpha, excluded_nodes=excluded_nodes, max_hops=max_hops)
            out.append(res.distance if res is not None else math.inf)
        return out

    h_dists = _dists(heldout_pairs)
    s_dists = _dists(shuffled_pairs)
    if not h_dists or not s_dists:
        return HoldoutRankingReport(
            heldout_count=len(h_dists),
            shuffled_count=len(s_dists),
            auc=0.5,
            heldout_reachable_share=0.0,
            shuffled_reachable_share=0.0,
            heldout_median_distance=None,
            shuffled_median_distance=None,
            passed=False,
        )

    wins = 0.0
    for hd in h_dists:
        for sd in s_dists:
            if hd < sd:
                wins += 1.0
            elif hd == sd:
                wins += 0.5
    auc = wins / float(len(h_dists) * len(s_dists))

    h_finite = [d for d in h_dists if math.isfinite(d)]
    s_finite = [d for d in s_dists if math.isfinite(d)]
    return HoldoutRankingReport(
        heldout_count=len(h_dists),
        shuffled_count=len(s_dists),
        auc=auc,
        heldout_reachable_share=len(h_finite) / len(h_dists),
        shuffled_reachable_share=len(s_finite) / len(s_dists),
        heldout_median_distance=median(h_finite) if h_finite else None,
        shuffled_median_distance=median(s_finite) if s_finite else None,
        passed=auc > 0.5,
    )


__all__ = [
    "DEFAULT_HUB_ALPHA",
    "DEFAULT_HUB_NODES",
    "DEFAULT_MIN_WEIGHT",
    "DEFAULT_PMI_Z",
    "DEFAULT_SMOOTHING",
    "EdgeRecord",
    "ExperienceGraph",
    "HoldoutRankingReport",
    "ISOLATED_EARNED_MAX_SHARE",
    "IsolatedNodeReport",
    "KIND_PRIORS",
    "PMI_MIN_COOCCURRENCE",
    "PathResult",
    "UPTAKE_UNKNOWN",
    "compute_pair_weights",
    "edge_weight",
    "heldout_cite_ranking",
    "hub_penalty",
    "isolated_node_report",
    "pmi_lower_bound",
]

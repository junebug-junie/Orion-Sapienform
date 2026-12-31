"""Surprise edge weighting (PMI), hub-cost graph traversal, and A2 acceptance checks.

Pure weighting/traversal plus a read-only ``load_hub_refs(conn)`` helper against ``public.person``.

Spec: docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md
(Layer A2, rules R19, R25, R26, and the A2 acceptance checks):
  * PMI edge weighting once a pair has co-occurred >= 5 times, using a lower bound of
    pointwise mutual information with add-one smoothing so a rare pair cannot become strong;
    below 5, fall back to the registered kind prior (R19). Unknown edge kinds fail closed.
  * Hub-cost discount: passing through a high-degree intermediate node pays a logarithmic
    penalty ``hub_alpha * ln(degree)`` so hubs ("Orion", "Juniper") do not collapse distance.
  * Shortest-path distance and bounded-hop checks with hard hub exclusion loaded from the live
    ``person`` registry (``load_hub_refs(conn)`` / ``hub_refs_from_person_rows``) instead of
    relying on hardcoded slugs alone.
  * Isolated-node share: pass/fail on earned edges only (< 10%), all-edges share printed
    beside it without passing or failing (R19/R26), uptake-unknown edges counted apart (R25).
    ``EdgeRecord.uptake`` defaults to ``UPTAKE_UNKNOWN`` so edges loaded from tables without an
    uptake column never silently read as known.
  * Held-out cite ranking: graph distance ranks held-out cites above time-shuffled pairs (R19).
  * Every A2 acceptance report fails closed on empty inputs and carries its denominator.
"""

from __future__ import annotations

import heapq
import math
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import median
from typing import Any, Collection, Iterable, Mapping, Optional, Sequence, get_args

from sqlalchemy import text

from orion.schemas.working_context import EdgeKind, ORIGIN_EARNED

PMI_MIN_COOCCURRENCE = 5
DEFAULT_PMI_Z = 1.96
DEFAULT_SMOOTHING = 1.0
DEFAULT_MIN_WEIGHT = 0.05
DEFAULT_HUB_ALPHA = 1.0
ISOLATED_EARNED_MAX_SHARE = 0.10

# Intended snapshot windows for compute_pair_weights (matching Stage A's HISTORY / GAP_WINDOW
# in services/orion-durable-runs/app/experience_graph.py).
PMI_HISTORY_WINDOW_DAYS = 180
PMI_RECENT_WINDOW_DAYS = 28

# Stage A edge kinds (orion.schemas.working_context.EdgeKind) share the exact 1.0 prior with
# services/orion-durable-runs/app/experience_graph.py's KIND_PRIOR.
STAGE_A_KIND_PRIORS: dict[str, float] = {kind: 1.0 for kind in get_args(EdgeKind)}

# Additional Layer A2 / B edge kinds from the December 2 design (not yet emitted by Stage A).
PLANNED_KIND_PRIORS: dict[str, float] = {
    "same_entity": 1.0,
    "same_concept": 1.0,
    "followed": 0.5,
}

# Canonical kind priors when pair co-occurrence < PMI_MIN_COOCCURRENCE (R19).
# Unlisted kinds raise ValueError rather than silently getting 1.0.
KIND_PRIORS: dict[str, float] = {**STAGE_A_KIND_PRIORS, **PLANNED_KIND_PRIORS}

# Legacy fallback hub slugs ONLY. Live Orion/Juniper nodes in experience_edge are keyed by
# person_id / node_id UUIDs (e.g. referent:referent-b96fc90e-0f16-5e40-a3eb-9807cc38e968).
# Use load_hub_refs(conn) or hub_refs_from_person_rows(...) against live data.
LEGACY_HUB_SLUGS: frozenset[str] = frozenset(
    {
        "person:orion",
        "person:juniper",
        "referent:orion",
        "referent:juniper",
        "concept:orion",
        "concept:juniper",
    }
)
DEFAULT_HUB_NODES: frozenset[str] = LEGACY_HUB_SLUGS

UPTAKE_TAKEN_UP = "taken_up"
UPTAKE_NOT_TAKEN_UP = "not_taken_up"
UPTAKE_UNKNOWN = "uptake_unknown"
UPTAKE_PENDING = "pending"

_HUB_PERSON_ROLES: frozenset[str] = frozenset({"self", "interlocutor"})
_HUB_PERSON_NAMES: frozenset[str] = frozenset({"orion", "juniper"})

_LOAD_HUB_PERSONS_SQL = text(
    """
    SELECT person_id, display_name, role, status
      FROM person
     WHERE coalesce(status, 'active') = 'active'
       AND (
             role IN ('self', 'interlocutor')
          OR lower(coalesce(display_name, '')) IN ('orion', 'juniper')
           )
    """
)


def is_uptake_unknown(uptake: Optional[str]) -> bool:
    """True when an edge's uptake status is missing or explicitly unknown (R25)."""
    return uptake is None or str(uptake).strip() in ("", UPTAKE_UNKNOWN)


def hub_refs_from_person_rows(
    person_rows: Iterable[Mapping[str, Any]],
    *,
    include_legacy_slugs: bool = False,
) -> frozenset[str]:
    """Expand active Orion/Juniper ``person`` rows into every ref form they take in ``experience_edge``.

    Live ``person`` stores ``person_id`` values like ``referent-b96fc90e-0f16-5e40-a3eb-9807cc38e968``
    (Juniper, ``role='interlocutor'``) and ``referent-cf46c536-83a6-5dcb-978a-8aac8bca8639``
    (Orion, ``role='self'``), or ``person-<uuid>`` for other people. Stage A writes memory links as
    ``referent:<node_id>`` (producing ``referent:referent-<uuid>``), while R21 legacy aliases
    ``fenced|entity|referent-<uuid>`` normalize to ``referent:<uuid>`` and person links use
    ``person:<person_id>``. Emits all matching canonical forms so hub exclusion never misses live edges.
    """
    refs: set[str] = set()
    for row in person_rows:
        status = str(row.get("status") or "active").strip().lower()
        if status and status != "active":
            continue
        role = str(row.get("role") or "").strip().lower()
        name = str(row.get("display_name") or "").strip().lower()
        if role not in _HUB_PERSON_ROLES and name not in _HUB_PERSON_NAMES:
            continue
        pid = str(row.get("person_id") or "").strip()
        if not pid:
            continue
        refs.add(f"referent:{pid}")
        refs.add(f"person:{pid}")
        if pid.startswith("referent-"):
            bare = pid[len("referent-") :].strip()
            if bare:
                refs.add(f"referent:{bare}")
        elif pid.startswith("person-"):
            bare = pid[len("person-") :].strip()
            if bare:
                refs.add(f"person:{bare}")
    if include_legacy_slugs:
        refs |= LEGACY_HUB_SLUGS
    return frozenset(refs)


def load_hub_refs(conn: Any, *, include_legacy_slugs: bool = False) -> frozenset[str]:
    """Read active Orion/Juniper hub refs from Postgres ``person`` (read-only)."""
    rows = conn.execute(_LOAD_HUB_PERSONS_SQL).mappings().all()
    return hub_refs_from_person_rows(rows, include_legacy_slugs=include_legacy_slugs)


@dataclass(frozen=True)
class EdgeRecord:
    """One experience graph edge for weighting, traversal, and A2 checks.

    ``uptake`` defaults to ``UPTAKE_UNKNOWN`` (R25): neither ``experience_edge`` nor ``act_links``
    carries an uptake column today, so edges loaded without resolved uptake are counted apart
    rather than silently treated as known.
    """

    from_ref: str
    to_ref: str
    kind: str
    weight: float = 1.0
    origin: str = ORIGIN_EARNED
    uptake: Optional[str] = UPTAKE_UNKNOWN


@dataclass(frozen=True)
class PathResult:
    """Shortest weighted path between two refs."""

    distance: float
    hops: int
    path: tuple[str, ...]


@dataclass(frozen=True)
class HopCheckReport:
    """Structured A2 bounded-hop non-hub path check carrying denominators (Q3, Q6)."""

    refs_count: int
    pairs_checked: int
    pairs_within_hops: int
    max_hops: int
    excluded_hubs_count: int
    matched_hubs_in_graph: int
    passed: bool
    reason: Optional[str] = None


@dataclass(frozen=True)
class IsolatedNodeReport:
    """A2 isolated-node shares carrying denominators and fail-closed reason (R19, R25, R26)."""

    total_experiences: int
    isolated_earned: int
    isolated_earned_share: float
    isolated_all: int
    isolated_all_share: float
    uptake_unknown_edges: int
    passed: bool
    reason: Optional[str] = None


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
    reason: Optional[str] = None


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
    falls back to the prior weight for ``kind``. Fails closed with ``ValueError`` when ``kind``
    is not present in ``kind_priors`` (never silently assigns ``1.0`` to an unknown kind).
    Always returns a strictly positive weight (``>= min_weight``) so downstream distance
    ``1 / weight`` and ``ExperienceEdgeV1`` stay valid.
    """
    priors = KIND_PRIORS if kind_priors is None else kind_priors
    if kind not in priors:
        raise ValueError(
            f"unknown edge kind {kind!r}; register its prior in KIND_PRIORS or pass kind_priors"
        )
    prior = float(priors[kind])
    if prior <= 0.0:
        raise ValueError(f"kind prior for {kind!r} must be positive, got {prior}")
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
    """Re-weight one fixed-window snapshot of edges from their co-occurrence counts.

    Window contract:
      * Intended input is one full-retention snapshot (``PMI_HISTORY_WINDOW_DAYS = 180``,
        matching Stage A's ``HISTORY`` in ``services/orion-durable-runs/app/experience_graph.py``)
        or a fixed ``PMI_RECENT_WINDOW_DAYS = 28`` (``GAP_WINDOW``) cohort.
      * Marginals and PMI use ``total = len(valid)`` for the snapshot handed in, so weights are
        comparable **within one snapshot or across runs of the same fixed window duration**, NOT
        across mismatched window lengths (e.g., 7-day vs 180-day).

    Counts unordered, kind-blind pairs ``(min(a, b), max(a, b))`` and per-endpoint marginals
    across the provided edge set, skipping self-loops. Unordered and kind-blind co-occurrence is
    intentional: ``ExperienceGraph`` traversal is undirected, and R19 PMI measures node-pair
    surprise across all evidence lanes (e.g. an ``about`` edge and a ``cites`` edge linking the
    same two refs both count as co-occurrences of that pair). Returns ``[(updated_edge, basis), ...]``.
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

    Edges with unknown uptake (``uptake is None``, ``""``, or ``"uptake_unknown"``) are excluded
    by default (R25). Callers traversing raw structural ``experience_edge`` rows that carry no
    uptake column yet must pass ``exclude_uptake_unknown=False`` explicitly. Multiple edges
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
            if exclude_uptake_unknown and is_uptake_unknown(e.uptake):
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
        hub_nodes: Optional[Collection[str]] = None,
        excluded_hubs: Optional[Collection[str]] = None,
        hub_alpha: float = DEFAULT_HUB_ALPHA,
        allow_empty_hubs: bool = False,
    ) -> HopCheckReport:
        """Check whether every pair in ``refs`` is connected within ``max_hops`` without touching hubs.

        Fails closed when fewer than 2 unique refs are supplied (never vacuously passes on empty
        inputs) and carries full pair and hub-match denominators in ``HopCheckReport``.

        Pass ``hub_nodes=load_hub_refs(conn)`` against live Postgres data. On a non-empty graph:
          * An empty hub set fails closed (``passed=False, reason="empty_hub_set"``) unless
            ``allow_empty_hubs=True`` is passed explicitly, so role/status drift in ``public.person``
            cannot turn hub exclusion into a vacuous pass.
          * A non-empty hub set matching zero nodes in the graph emits a ``UserWarning`` (both for
            ``DEFAULT_HUB_NODES`` and for caller-supplied ``hub_nodes``).
        """
        if hub_nodes is not None and excluded_hubs is not None:
            raise ValueError("pass either hub_nodes or excluded_hubs, not both")
        using_defaults = hub_nodes is None and excluded_hubs is None
        effective_hubs = frozenset(
            DEFAULT_HUB_NODES
            if using_defaults
            else (hub_nodes if hub_nodes is not None else excluded_hubs or ())
        )
        unique = list(dict.fromkeys(refs))
        matched_hubs = sum(1 for h in effective_hubs if h in self.adj)
        if len(self.adj) > 0 and len(effective_hubs) == 0 and not allow_empty_hubs:
            warnings.warn(
                "within_hops_excluding_hubs: hub_nodes is empty on a non-empty graph; "
                "failing closed (check public.person role/status drift or pass allow_empty_hubs=True)",
                UserWarning,
                stacklevel=2,
            )
            return HopCheckReport(
                refs_count=len(unique),
                pairs_checked=0,
                pairs_within_hops=0,
                max_hops=max_hops,
                excluded_hubs_count=0,
                matched_hubs_in_graph=0,
                passed=False,
                reason="empty_hub_set",
            )
        if len(self.adj) > 0 and len(effective_hubs) > 0 and matched_hubs == 0:
            label = "DEFAULT_HUB_NODES" if using_defaults else "hub_nodes"
            warnings.warn(
                f"within_hops_excluding_hubs: {label} matched 0 nodes in graph; "
                "pass hub_nodes=load_hub_refs(conn) for live person/referent UUID hubs",
                UserWarning,
                stacklevel=2,
            )

        if max_hops <= 0:
            return HopCheckReport(
                refs_count=len(unique),
                pairs_checked=0,
                pairs_within_hops=0,
                max_hops=max_hops,
                excluded_hubs_count=len(effective_hubs),
                matched_hubs_in_graph=matched_hubs,
                passed=False,
                reason="invalid_max_hops",
            )
        if len(unique) < 2:
            return HopCheckReport(
                refs_count=len(unique),
                pairs_checked=0,
                pairs_within_hops=0,
                max_hops=max_hops,
                excluded_hubs_count=len(effective_hubs),
                matched_hubs_in_graph=matched_hubs,
                passed=False,
                reason="insufficient_refs",
            )

        pairs_checked = 0
        pairs_within = 0
        for i, a in enumerate(unique):
            for b in unique[i + 1 :]:
                pairs_checked += 1
                res = self.weighted_distance(
                    a, b, hub_alpha=hub_alpha, excluded_nodes=effective_hubs, max_hops=max_hops
                )
                if res is not None and res.hops <= max_hops:
                    pairs_within += 1

        passed = pairs_checked > 0 and pairs_within == pairs_checked
        return HopCheckReport(
            refs_count=len(unique),
            pairs_checked=pairs_checked,
            pairs_within_hops=pairs_within,
            max_hops=max_hops,
            excluded_hubs_count=len(effective_hubs),
            matched_hubs_in_graph=matched_hubs,
            passed=passed,
            reason=None if passed else f"{pairs_within}/{pairs_checked} pairs within {max_hops} hops",
        )


def isolated_node_report(
    experience_refs: Collection[str],
    edges: Sequence[EdgeRecord],
    *,
    max_isolated_share: float = ISOLATED_EARNED_MAX_SHARE,
) -> IsolatedNodeReport:
    """Compute isolated-node shares for earned edges vs all edges (R19, R25, R26).

    ``passed`` uses ``isolated_earned_share < max_isolated_share`` (default 0.10) and fails closed
    (``passed=False``, ``reason="empty_input"``) when ``experience_refs`` is empty.
    ``isolated_all_share`` is reported beside it and never passes or fails the check (R26).
    Edges with unknown uptake (``None``, ``""``, or ``"uptake_unknown"``) are counted apart and
    excluded from both earned and all connectivity (R25).
    """
    experiences = frozenset(experience_refs)
    total = len(experiences)
    connected_earned: set[str] = set()
    connected_all: set[str] = set()
    uptake_unknown_edges = 0

    for e in edges:
        if e.from_ref == e.to_ref or e.weight <= 0.0:
            continue
        if is_uptake_unknown(e.uptake):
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
            passed=False,
            reason="empty_input",
        )

    iso_earned = total - len(connected_earned)
    iso_all = total - len(connected_all)
    earned_share = iso_earned / total
    all_share = iso_all / total
    passed = earned_share < max_isolated_share
    return IsolatedNodeReport(
        total_experiences=total,
        isolated_earned=iso_earned,
        isolated_earned_share=earned_share,
        isolated_all=iso_all,
        isolated_all_share=all_share,
        uptake_unknown_edges=uptake_unknown_edges,
        passed=passed,
        reason=None if passed else f"isolated_earned_share {earned_share:.4f} >= {max_isolated_share:.4f}",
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
    Fails closed when either input pair list is empty.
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
            reason="empty_input",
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
    passed = auc > 0.5
    return HoldoutRankingReport(
        heldout_count=len(h_dists),
        shuffled_count=len(s_dists),
        auc=auc,
        heldout_reachable_share=len(h_finite) / len(h_dists),
        shuffled_reachable_share=len(s_finite) / len(s_dists),
        heldout_median_distance=median(h_finite) if h_finite else None,
        shuffled_median_distance=median(s_finite) if s_finite else None,
        passed=passed,
        reason=None if passed else f"auc {auc:.4f} <= 0.5000",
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
    "HopCheckReport",
    "ISOLATED_EARNED_MAX_SHARE",
    "IsolatedNodeReport",
    "KIND_PRIORS",
    "LEGACY_HUB_SLUGS",
    "PLANNED_KIND_PRIORS",
    "PMI_HISTORY_WINDOW_DAYS",
    "PMI_MIN_COOCCURRENCE",
    "PMI_RECENT_WINDOW_DAYS",
    "PathResult",
    "STAGE_A_KIND_PRIORS",
    "UPTAKE_NOT_TAKEN_UP",
    "UPTAKE_PENDING",
    "UPTAKE_TAKEN_UP",
    "UPTAKE_UNKNOWN",
    "compute_pair_weights",
    "edge_weight",
    "heldout_cite_ranking",
    "hub_penalty",
    "hub_refs_from_person_rows",
    "is_uptake_unknown",
    "isolated_node_report",
    "load_hub_refs",
    "pmi_lower_bound",
]

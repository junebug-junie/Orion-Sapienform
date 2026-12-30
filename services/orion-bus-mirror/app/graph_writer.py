"""Bus synaptic graph writer -- Phase 1 foundation + Phase 2 (in-flight
chains, per-verb latency).

Aggregates live bus traffic into bounded FalkorDB graph state instead of an
append-only raw log (the old MIRROR_SQLITE_PATH path, which grew to 98GB
unattended -- see services/orion-bus-mirror/README.md "Retention"). State size
here is bounded by mesh topology (organs x channels x verbs), not by message
count, so this can run against the full "orion:*" pattern indefinitely.

Phase 1 edge kinds, both derived from what a passive bus subscriber can
actually observe:

- ``PUBLISHES`` (Organ -> Channel): every message an organ publishes. This is
  the only thing a wiretap directly observes -- a CONSUMES edge would require
  each consumer to self-report (the RPC-health arc's pattern, PR #1313), not
  something inferable from eavesdropping alone. Deliberately not built here;
  see README "Known gaps" instead of faking it from static channels.yaml
  metadata (that would be config truth, not runtime truth).
- ``CAUSALLY_FOLLOWED_BY`` (Organ -> Organ): when a second envelope carrying a
  correlation_id already seen from a *different* organ arrives, that hop is
  recorded with its latency. This is a live version of verifying
  ``orion/signals/registry.py``'s ORGAN_REGISTRY causal_parent_organs edges,
  which its own comment admits are "first-pass structural approximations."

Phase 2 additions:

- **In-flight / long-lived chain tracking** (``ChainTracker.snapshot_open_chains``):
  a chain (correlation_id) is "in-flight" while it has had activity within the
  TTL window. There is no terminal marker in the envelope schema to know when
  a chain genuinely *completes* vs. goes quiet because it was abandoned --
  this is a real, named limitation (see design doc's "Real tensions" section),
  not solved here. What this *does* give: for every chain still being
  tracked, how long it has been running (first-seen to now) and how many hops
  it has had -- a live analog to thread-count/open-fd pressure, not a
  post-hoc latency stat.
- **Per-verb latency** (``EXECUTES_VERB`` edges, Organ -> Verb): mined from
  ``cognition.trace``-shaped payloads' ``steps[]`` array (real measured
  ``latency_ms`` per step, already present in the wire format -- see
  ``extract_verb_step_facts``). The physical ``node`` a step ran on now
  partitions the EWMA baseline itself (fixed 2026-07-25, see
  docs/superpowers/specs/2026-07-25-bus-synaptic-graph-verb-latency-and-
  causal-gaps.md) -- one independent baseline per (organ, verb, node), not
  one blended baseline per (organ, verb). Preceding-verb / model_used /
  concurrent-load slicing (also named in the design doc) are still not
  built -- scoped as Idea 2.2 in that same doc, not silently pretended
  solved.

Both edge kinds carry a rolling EWMA baseline plus a live z-score of the most
recent observation against that baseline -- the "connected components get
zscored on volume/latency" mechanism from the design brainstorm.

Deliberately out of scope for this module (Phase 3+, not built here):
anomaly propagation across edges, node centrality, chain-shape clustering,
preceding-verb/model_used/concurrent-load slicing.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from loguru import logger

from orion.bus.census import normalize_channel_name
from orion.graph.falkor_client import FalkorGraphClient

__all__ = [
    "BusEventFact",
    "EwmaUpdate",
    "compute_ewma_update",
    "ChainTracker",
    "OpenChainInfo",
    "OpenChainSummary",
    "summarize_open_chains",
    "summarize_chain_shapes",
    "VerbStepFact",
    "extract_verb_step_facts",
    "BusSynapticGraphWriter",
    "extract_bus_event_fact",
]

_MIN_VARIANCE = 1e-6


@dataclass(frozen=True)
class BusEventFact:
    """Extracted from one mirrored envelope -- everything the graph writer needs."""

    organ_id: str
    channel: str
    correlation_id: str | None
    observed_at_epoch: float
    # Physical host the producing service reported itself on (envelope.source.node,
    # e.g. "athena"/"atlas") -- None for envelopes that don't set it. Idea D of
    # docs/superpowers/specs/2026-07-24-bus-synaptic-graph-wider-net-brainstorm.md:
    # live-verified before building this the mesh genuinely spans multiple hosts
    # today (a 2000-envelope sample found athena/atlas/circe all present), so this
    # isn't speculative plumbing for a topology that doesn't exist.
    node: str | None = None


@dataclass(frozen=True)
class EwmaUpdate:
    ewma: float
    variance: float
    zscore: float | None  # None until a baseline exists (first observation on an edge)


def compute_ewma_update(
    *,
    prev_ewma: float,
    prev_variance: float,
    prev_count: int,
    value: float,
    alpha: float,
) -> EwmaUpdate:
    """Pure incremental EWMA mean/variance update, plus a z-score of ``value``
    against the *prior* baseline (computed before the baseline absorbs it).

    No z-score is returned on an edge's first observation (``prev_count == 0``)
    -- there is no baseline yet to be anomalous against. Returning 0.0 there
    would misrepresent "no data yet" as "measured, not anomalous" (this
    repo's own "no empty-shell cognition" rule).
    """
    if prev_count == 0:
        return EwmaUpdate(ewma=value, variance=0.0, zscore=None)

    variance_floor = max(prev_variance, _MIN_VARIANCE)
    zscore = (value - prev_ewma) / math.sqrt(variance_floor)
    new_ewma = alpha * value + (1 - alpha) * prev_ewma
    deviation = value - prev_ewma
    new_variance = alpha * (deviation * deviation) + (1 - alpha) * prev_variance
    return EwmaUpdate(ewma=new_ewma, variance=new_variance, zscore=zscore)


_MAX_ORGAN_SEQUENCE_LEN = 20


@dataclass
class _ChainEntry:
    started_at_epoch: float
    last_organ_id: str
    last_epoch: float
    hop_count: int  # total observations, including same-organ repeats
    real_hop_count: int  # cross-organ hops only -- the CAUSALLY_FOLLOWED_BY-producing kind
    last_node: str | None = None  # host the last-observed hop's organ reported itself on
    # Idea C of docs/superpowers/specs/2026-07-24-bus-synaptic-graph-wider-net-
    # brainstorm.md: distinct organs touched so far, in order -- only real
    # cross-organ hops append (same-organ repeats don't, matching real_hop_count's
    # own filtering), and bounded at _MAX_ORGAN_SEQUENCE_LEN so a pathologically
    # long-lived chain can't grow this entry's memory footprint without bound.
    organ_sequence: tuple[str, ...] = ()


@dataclass(frozen=True)
class OpenChainInfo:
    correlation_id: str
    started_at_epoch: float
    last_seen_epoch: float
    duration_sec: float
    hop_count: int
    real_hop_count: int
    organ_sequence: tuple[str, ...] = ()


@dataclass(frozen=True)
class OpenChainSummary:
    open_count: int
    long_running_count: int
    max_duration_sec: float


def summarize_open_chains(
    open_chains: list[OpenChainInfo], *, long_running_threshold_sec: float, min_real_hop_count: int = 1
) -> OpenChainSummary:
    """Pure aggregation over a ChainTracker snapshot -- separated from
    ChainTracker itself so the "what counts as long-running" policy is
    testable without touching TTL-eviction or dict internals.

    Filters to ``real_hop_count >= min_real_hop_count`` (default 1) before
    counting -- NOT ``hop_count``, which also increments on same-organ
    repeats (see ``ChainTracker.observe()``) and would still admit chains
    that never produced a real CAUSALLY_FOLLOWED_BY edge.

    Found live, 2026-07-24: most bus envelopes carry a fresh, never-repeated
    correlation_id (BaseEnvelope's default_factory=uuid4 -- only explicitly
    *propagated* correlation_ids ever produce a second hop), so an unfiltered
    snapshot is dominated by one-shot entries sitting in the tracker until
    TTL eviction -- not genuinely long-running multi-hop operations. Observed
    live: ~6800 tracked entries, only 51 ever became a real
    CAUSALLY_FOLLOWED_BY edge, yet ~5000 were being reported as
    "long_running" -- a signal that was schema-valid but meaningless, exactly
    the "no empty-shell cognition" failure mode this repo's own rules exist
    to catch. A chain needs at least one real cross-organ hop to be a
    "chain" at all -- caught in review that the first fix (filtering on the
    combined hop_count) was still one notch too loose, since that count also
    credits same-organ republishes that never touch a different organ.
    """
    chains = [c for c in open_chains if c.real_hop_count >= min_real_hop_count]
    if not chains:
        return OpenChainSummary(open_count=0, long_running_count=0, max_duration_sec=0.0)
    durations = [c.duration_sec for c in chains]
    long_running = sum(1 for d in durations if d >= long_running_threshold_sec)
    return OpenChainSummary(
        open_count=len(chains),
        long_running_count=long_running,
        max_duration_sec=max(durations),
    )


def summarize_chain_shapes(
    open_chains: list[OpenChainInfo], *, top_n: int = 10, min_real_hop_count: int = 1
) -> list[tuple[tuple[str, ...], int]]:
    """Idea C of docs/superpowers/specs/2026-07-24-bus-synaptic-graph-wider-net-
    brainstorm.md: bucket currently-open chains by the sequence of organs
    touched so far, report frequency -- an "in-progress-shape distribution,"
    explicitly not a "completed-routine distribution": chain termination has
    no defined closing event in this codebase today (see ``ChainTracker``'s
    own docstring), so this sidesteps that unresolved question rather than
    solving it. A small number of common shapes dominating real traffic would
    be a real, observed structural signal; a shape appearing only once is
    itself worth noticing, just not flagged as "novel" here (that needs
    persistent shape history across restarts -- a bigger, separate slice, not
    built here).

    Same ``min_real_hop_count`` filtering as ``summarize_open_chains`` -- a
    chain with no real cross-organ hop has no shape beyond a single organ,
    which isn't a "shape" worth bucketing.
    """
    chains = [c for c in open_chains if c.real_hop_count >= min_real_hop_count]
    counts: dict[tuple[str, ...], int] = {}
    for chain in chains:
        counts[chain.organ_sequence] = counts.get(chain.organ_sequence, 0) + 1
    return sorted(counts.items(), key=lambda item: item[1], reverse=True)[:top_n]


class ChainTracker:
    """Bounded correlation_id -> chain-state lookup for deriving
    CAUSALLY_FOLLOWED_BY edges and in-flight/long-running chain signals.
    TTL-evicted so full-tilt "orion:*" traffic can't grow this without bound
    -- checked on every write, not on a separate timer, so there is no
    unbounded-growth window between sweeps.

    "In-flight" here means "has had activity within the TTL window", not
    "known to still be running" -- there is no terminal marker in the
    envelope schema to distinguish a chain that finished from one that was
    abandoned. A chain simply stops being tracked once it goes quiet for
    longer than ttl_sec. See module docstring and README "Known gaps".

    Precondition (found in review, not enforced/asserted): ``observe()``
    calls must arrive with non-decreasing ``fact.observed_at_epoch`` for
    ``_evict_stale()``'s early-stop-on-first-non-stale-entry to correctly
    match true recency order. Holds today because ``mirror_bus()`` processes
    one message at a time, strictly sequentially -- the same single-instance
    assumption ``BusSynapticGraphWriter`` already documents. A wall-clock
    step backward (e.g. an NTP correction) would delay, not prevent, that one
    entry's eventual eviction -- self-healing, not unbounded growth.
    """

    def __init__(self, *, ttl_sec: float) -> None:
        self._ttl_sec = ttl_sec
        # OrderedDict, not dict: observe() calls move_to_end() on every touch,
        # so insertion order always tracks recency order. That lets
        # _evict_stale() pop only the actually-stale prefix and stop at the
        # first non-stale entry, instead of scanning every entry on every
        # message -- found live, 2026-07-24: at real mesh volume this tracker
        # settles at ~6800 entries, and the previous full-dict-comprehension
        # eviction scanned all of them on every single observe() call
        # (O(N) per message, compounding as N grows) -- a real, measured
        # contributor to this service's CPU usage under full-tilt traffic.
        self._entries: "OrderedDict[str, _ChainEntry]" = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def _evict_stale(self, now_epoch: float) -> None:
        cutoff = now_epoch - self._ttl_sec
        while self._entries:
            oldest_cid = next(iter(self._entries))
            if self._entries[oldest_cid].last_epoch >= cutoff:
                break
            del self._entries[oldest_cid]

    def observe(self, fact: BusEventFact) -> tuple[str, float, str | None] | None:
        """Records this fact's (organ_id, observed_at_epoch, node) under its
        correlation_id, evicting stale entries first. Returns the prior
        (organ_id, epoch, node) entry for this correlation_id if one existed
        and came from a *different* organ (a real cross-organ hop) -- None
        otherwise (no correlation_id, first sighting, or same-organ repeat).
        """
        self._evict_stale(fact.observed_at_epoch)
        if not fact.correlation_id:
            return None

        existing = self._entries.get(fact.correlation_id)
        if existing is None:
            self._entries[fact.correlation_id] = _ChainEntry(
                started_at_epoch=fact.observed_at_epoch,
                last_organ_id=fact.organ_id,
                last_epoch=fact.observed_at_epoch,
                hop_count=1,
                real_hop_count=0,
                last_node=fact.node,
                organ_sequence=(fact.organ_id,),
            )
            return None

        prior_organ_id, prior_epoch, prior_node = existing.last_organ_id, existing.last_epoch, existing.last_node
        existing.last_organ_id = fact.organ_id
        existing.last_epoch = fact.observed_at_epoch
        existing.last_node = fact.node
        existing.hop_count += 1
        self._entries.move_to_end(fact.correlation_id)

        if prior_organ_id == fact.organ_id:
            return None
        existing.real_hop_count += 1
        if len(existing.organ_sequence) < _MAX_ORGAN_SEQUENCE_LEN:
            existing.organ_sequence = existing.organ_sequence + (fact.organ_id,)
        return prior_organ_id, prior_epoch, prior_node

    def snapshot_open_chains(self, now_epoch: float) -> list[OpenChainInfo]:
        """Read-only snapshot of every currently-tracked chain -- no bus/graph
        I/O, safe to call from a periodic tick independent of message
        processing. Does not evict (eviction only happens on ``observe()``,
        driven by real traffic) -- a chain quiet long enough to be stale but
        not yet observed-past is still reported here, which is correct: it
        really has been open at least that long as of ``now_epoch``.
        """
        return [
            OpenChainInfo(
                correlation_id=cid,
                started_at_epoch=entry.started_at_epoch,
                last_seen_epoch=entry.last_epoch,
                duration_sec=max(now_epoch - entry.started_at_epoch, 0.0),
                hop_count=entry.hop_count,
                real_hop_count=entry.real_hop_count,
                organ_sequence=entry.organ_sequence,
            )
            for cid, entry in self._entries.items()
        ]


@dataclass(frozen=True)
class VerbStepFact:
    """One executed step mined from a cognition-trace-shaped payload's
    ``steps[]`` array. ``node`` is captured for visibility but is NOT used to
    partition the EWMA baseline in this patch -- see module docstring.
    """

    organ_id: str
    verb_name: str
    latency_sec: float
    node: str | None
    observed_at_epoch: float


DEFAULT_MAX_VERB_STEPS_PER_ENVELOPE = 200


def extract_verb_step_facts(
    envelope: Any,
    *,
    now: float | None = None,
    max_steps: int = DEFAULT_MAX_VERB_STEPS_PER_ENVELOPE,
) -> list[VerbStepFact]:
    """Mines ``payload.steps[]`` for real measured per-step latency, if
    present. Returns an empty list (not an error) for any envelope whose
    payload isn't shaped this way -- most envelopes on the bus aren't
    cognition traces, and that's expected, not a malformed-data case.

    Two guards against untrusted payload content (found in review -- unlike
    Phase 1's facts, which only ever derive from trusted envelope metadata
    and wall-clock timestamps, this reads arbitrary nested payload fields):
    - ``steps`` is truncated to ``max_steps`` (real traces have a handful of
      steps; a buggy or adversarial producer sending thousands would
      otherwise hold up the mirror's graph queue for the full duration of
      writing that many edges sequentially -- the same O(N)-growth failure
      class this repo has hit before, just per-message instead of over time).
    - ``latency_ms`` must be finite (``math.isfinite``), not just numeric --
      a NaN/Infinity value would otherwise poison that edge's EWMA baseline
      permanently (verified live: one NaN observation makes every subsequent
      update on that edge NaN forever, with no self-healing).
    """
    source = getattr(envelope, "source", None)
    organ_id = getattr(source, "name", None) if source is not None else None
    if not organ_id:
        return []

    payload = getattr(envelope, "payload", None)
    if not isinstance(payload, dict):
        return []
    steps = payload.get("steps")
    if not isinstance(steps, list):
        return []

    observed_at = now if now is not None else time.time()
    facts: list[VerbStepFact] = []
    for step in steps[:max_steps]:
        if not isinstance(step, dict):
            continue
        verb_name = step.get("verb_name")
        latency_ms = step.get("latency_ms")
        if not verb_name or not isinstance(latency_ms, (int, float)) or not math.isfinite(latency_ms):
            continue
        facts.append(
            VerbStepFact(
                organ_id=str(organ_id),
                verb_name=str(verb_name),
                latency_sec=max(float(latency_ms) / 1000.0, 0.0),
                node=str(step["node"]) if step.get("node") else None,
                observed_at_epoch=observed_at,
            )
        )
    return facts


class BusSynapticGraphWriter:
    """Two-step read-then-write per edge: read prior EWMA state, compute the
    update in Python (testable, no Cypher math), write the result. Costs one
    extra round trip per edge versus doing the arithmetic inline in Cypher,
    traded deliberately for correctness that doesn't depend on a specific
    graph engine's WITH-clause evaluation-order semantics.

    Single-instance-only by design: the read-then-write pair has no CAS/version
    check, so concurrent writers racing on the same edge would corrupt EWMA
    state (lost updates). Safe as-is because ``mirror_bus()`` calls this
    sequentially within one process's event loop with no concurrent dispatch
    -- scaling to multiple instances would need a real fix first, not just a
    docker-compose replica bump.
    """

    # Every write MERGEs on these properties. Without an index each MERGE is a
    # full label scan: live 2026-10-02, 118k Channel nodes made every message
    # cost ~45ms, the mirror fell behind the bus, and Redis disconnected it
    # (client-output-buffer-limit) ~every 20 min -- 581 restarts.
    INDEXED_PROPERTIES = (("Channel", "channel"), ("Organ", "organ_id"), ("Verb", "verb_name"))

    def __init__(self, client: FalkorGraphClient, *, alpha: float) -> None:
        self._client = client
        self._alpha = alpha

    def ensure_indexes(self) -> None:
        """Idempotent: an existing index makes FalkorDB raise "already
        indexed", which is the expected steady state, not a failure."""
        for label, prop in self.INDEXED_PROPERTIES:
            try:
                self._client.graph_query(f"CREATE INDEX FOR (n:{label}) ON (n.{prop})")
            except Exception as exc:
                if "already indexed" not in str(exc):
                    logger.warning("bus synaptic graph index create failed label={} prop={} err={}", label, prop, exc)

    def record_publish(self, fact: BusEventFact) -> None:
        prior_rows = self._client.graph_query(
            """
            MATCH (:Organ {organ_id: $organ_id})-[e:PUBLISHES]->(:Channel {channel: $channel})
            RETURN e.gap_ewma_sec AS gap_ewma_sec, e.gap_var AS gap_var, e.count AS count,
                   e.last_seen_epoch AS last_seen_epoch
            """,
            {"organ_id": fact.organ_id, "channel": fact.channel},
        )
        row = prior_rows[0] if prior_rows else {}
        prior_ewma = float(row.get("gap_ewma_sec") or 0.0)
        prior_var = float(row.get("gap_var") or 0.0)
        prior_count = int(row.get("count") or 0)
        last_seen_epoch = (
            float(row["last_seen_epoch"])
            if row.get("last_seen_epoch") is not None
            else fact.observed_at_epoch
        )
        gap = max(fact.observed_at_epoch - last_seen_epoch, 0.0)
        update = compute_ewma_update(
            prev_ewma=prior_ewma,
            prev_variance=prior_var,
            prev_count=prior_count,
            value=gap,
            alpha=self._alpha,
        )
        self._client.graph_query(
            """
            MERGE (o:Organ {organ_id: $organ_id})
            MERGE (c:Channel {channel: $channel})
            MERGE (o)-[e:PUBLISHES]->(c)
            SET e.count = $count,
                e.last_seen_epoch = $now_epoch,
                e.gap_ewma_sec = $gap_ewma_sec,
                e.gap_var = $gap_var,
                e.gap_zscore = $gap_zscore
            """,
            {
                "organ_id": fact.organ_id,
                "channel": fact.channel,
                "count": prior_count + 1,
                "now_epoch": fact.observed_at_epoch,
                "gap_ewma_sec": update.ewma,
                "gap_var": update.variance,
                "gap_zscore": update.zscore,
            },
        )

    def record_causal_hop(
        self,
        *,
        prior_organ_id: str,
        prior_epoch: float,
        prior_node: str | None = None,
        fact: BusEventFact,
    ) -> None:
        latency_sec = max(fact.observed_at_epoch - prior_epoch, 0.0)
        prior_rows = self._client.graph_query(
            """
            MATCH (:Organ {organ_id: $prior_organ_id})-[e:CAUSALLY_FOLLOWED_BY]->(:Organ {organ_id: $organ_id})
            RETURN e.latency_ewma_sec AS latency_ewma_sec, e.latency_var AS latency_var, e.count AS count,
                   e.cross_node_count AS cross_node_count
            """,
            {"prior_organ_id": prior_organ_id, "organ_id": fact.organ_id},
        )
        row = prior_rows[0] if prior_rows else {}
        prior_ewma = float(row.get("latency_ewma_sec") or 0.0)
        prior_var = float(row.get("latency_var") or 0.0)
        prior_count = int(row.get("count") or 0)
        prior_cross_node_count = int(row.get("cross_node_count") or 0)

        update = compute_ewma_update(
            prev_ewma=prior_ewma,
            prev_variance=prior_var,
            prev_count=prior_count,
            value=latency_sec,
            alpha=self._alpha,
        )
        # Idea D of docs/superpowers/specs/2026-07-24-bus-synaptic-graph-wider-net-
        # brainstorm.md: does this specific hop cross a physical host boundary?
        # Only counted when both sides report a node -- an unknown node on either
        # end must not silently count as "same host" (that would understate real
        # cross-node traffic) or "different host" (that would overstate it).
        is_cross_node = (
            prior_node is not None and fact.node is not None and prior_node != fact.node
        )
        self._client.graph_query(
            """
            MERGE (a:Organ {organ_id: $prior_organ_id})
            MERGE (b:Organ {organ_id: $organ_id})
            MERGE (a)-[e:CAUSALLY_FOLLOWED_BY]->(b)
            SET e.count = $count,
                e.last_seen_epoch = $now_epoch,
                e.latency_ewma_sec = $latency_ewma_sec,
                e.latency_var = $latency_var,
                e.latency_zscore = $latency_zscore,
                e.last_source_node = $prior_node,
                e.last_target_node = $target_node,
                e.cross_node_count = $cross_node_count
            """,
            {
                "prior_organ_id": prior_organ_id,
                "organ_id": fact.organ_id,
                "count": prior_count + 1,
                "now_epoch": fact.observed_at_epoch,
                "latency_ewma_sec": update.ewma,
                "latency_var": update.variance,
                "prior_node": prior_node,
                "target_node": fact.node,
                "cross_node_count": prior_cross_node_count + (1 if is_cross_node else 0),
                "latency_zscore": update.zscore,
            },
        )

    def record_verb_step(self, fact: VerbStepFact) -> None:
        # Idea 2.1 of docs/superpowers/specs/2026-07-25-bus-synaptic-graph-verb-
        # latency-and-causal-gaps.md: node is part of the relationship's identity
        # (in both MATCH and MERGE), not just a mutable SET property -- an organ
        # running the same verb on two hosts now gets two independent EWMA
        # baselines instead of one blended one (the README's own named "Real
        # limitation, not solved here" from Phase 2). A literal "unknown" string,
        # not null, represents a missing node -- avoids relying on how a
        # specific Cypher engine's MERGE handles a null-valued property in a
        # pattern map (undefined/inconsistent across implementations for
        # equality-based matching), and keeps "verb ran, host unknown" as its
        # own real, honest partition rather than silently dropped or blended.
        node_key = fact.node if fact.node else "unknown"
        prior_rows = self._client.graph_query(
            """
            MATCH (:Organ {organ_id: $organ_id})-[e:EXECUTES_VERB {node: $node}]->(:Verb {verb_name: $verb_name})
            RETURN e.latency_ewma_sec AS latency_ewma_sec, e.latency_var AS latency_var, e.count AS count
            """,
            {"organ_id": fact.organ_id, "verb_name": fact.verb_name, "node": node_key},
        )
        row = prior_rows[0] if prior_rows else {}
        prior_ewma = float(row.get("latency_ewma_sec") or 0.0)
        prior_var = float(row.get("latency_var") or 0.0)
        prior_count = int(row.get("count") or 0)

        update = compute_ewma_update(
            prev_ewma=prior_ewma,
            prev_variance=prior_var,
            prev_count=prior_count,
            value=fact.latency_sec,
            alpha=self._alpha,
        )
        self._client.graph_query(
            """
            MERGE (o:Organ {organ_id: $organ_id})
            MERGE (v:Verb {verb_name: $verb_name})
            MERGE (o)-[e:EXECUTES_VERB {node: $node}]->(v)
            SET e.count = $count,
                e.last_seen_epoch = $now_epoch,
                e.latency_ewma_sec = $latency_ewma_sec,
                e.latency_var = $latency_var,
                e.latency_zscore = $latency_zscore
            """,
            {
                "organ_id": fact.organ_id,
                "verb_name": fact.verb_name,
                "node": node_key,
                "count": prior_count + 1,
                "now_epoch": fact.observed_at_epoch,
                "latency_ewma_sec": update.ewma,
                "latency_var": update.variance,
                "latency_zscore": update.zscore,
            },
        )


def extract_bus_event_fact(
    envelope: Any,
    *,
    channel: str,
    now: float | None = None,
    catalog_names: set[str] | None = None,
) -> BusEventFact | None:
    """``envelope`` is a decoded BaseEnvelope (or envelope-shaped object with
    ``source.name`` and ``correlation_id``). Returns None if it doesn't carry
    enough identity to place on the graph (no source name) -- fails open,
    consistent with the rest of this arc's fail-open-on-malformed-data rule.

    If ``catalog_names`` is given, ``channel`` is normalized via
    ``orion.bus.census.normalize_channel_name`` before being placed on the
    graph -- collapses dynamic per-request reply channels (e.g.
    "orion:exec:result:LLMGatewayService:<uuid>") to their catalog wildcard
    entry, fixing a real, live-found problem where the graph's Channel node
    count (~9K) badly overshot the real 264-entry declared catalog. The
    SQLite raw-log path is unaffected -- it keeps exact literal channel names
    for debugging/replay, only the graph's node identity is collapsed.
    """
    source = getattr(envelope, "source", None)
    organ_id = getattr(source, "name", None) if source is not None else None
    if not organ_id:
        return None
    correlation_id = getattr(envelope, "correlation_id", None)
    graph_channel = normalize_channel_name(channel, catalog_names) if catalog_names else channel
    node = getattr(source, "node", None) if source is not None else None
    return BusEventFact(
        organ_id=str(organ_id),
        channel=graph_channel,
        correlation_id=str(correlation_id) if correlation_id else None,
        observed_at_epoch=now if now is not None else time.time(),
        node=str(node) if node else None,
    )

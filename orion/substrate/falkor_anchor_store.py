"""Hydration-free store for the cognitive unification layer (stance builds).

``CognitiveUnificationLayer.beliefs_for_stance`` asks its store for three
things: ``snapshot().nodes`` filtered by anchor scope, the concept region
(concept_induction's adapter), and -- only for a write-through producer that
returns a record -- the materializer's lookups and upserts.

On ``FalkorSubstrateStore`` the first of those is a complete hydrate of the
graph, repeated whenever the 30 s refresh ceiling has elapsed, which on a
human turn it always has. Measured 2026-10-06 against the production graph
(5,051 nodes, 38,393 edges, read-only): 14.0 s per hydrate, 10.6 s of it in
49 Falkor page queries. Live stance builds paid it on every Hub turn
(build_ms 28632 cold after restart, 17316 warm). The layer used about 215 of
those nodes and none of the edges.

This store answers the same three questions with bounded Cypher reads:

* ``snapshot()``: for each anchor scope, the nodes a stance can end up showing,
  decoded by the same codec as hydration. No edges -- the layer reads none.
  Until 2026-12-29 this was every node of the scope. By then that was 16,631
  nodes, two reads a turn at about 5.4 s each in the container (0.15 s of it in
  Falkor, the rest parsing rows), and FalkorDB returns at most 10,000 rows
  (``RESULTSET_SIZE``), so the newest 6,631 could never reach a stance and
  nothing said so. The readers of a stance's beliefs keep six concepts by rank
  (``orion/cognition/projection.py``) or the first six by age (``chat_stance.py
  _project_concept_from_beliefs``), so per scope this reads the best
  ``SNAPSHOT_CONCEPTS`` in the projection's own order, the oldest
  ``SNAPSHOT_CONCEPTS``, the newest node of any kind (the layer's staleness
  check), and whatever this process wrote in the last ``OWN_WRITES_SEC``.
  Across all scopes it also reads the concepts the layer's concept_induction
  producer re-reads (the best ``CONCEPT_REGION_NODES`` of the graph): the layer
  shows the stored copy of those, and one it can not find here it would show
  as a copy with a better tier, which then wins every tie.
  Goals, drives, tensions, snapshots, events and hypotheses are not asked for:
  the codec stores none of them (falkor_codec.py ``decode_node``). A test holds
  that, and once an hour a snapshot counts the stored kinds it does not read and
  warns (``falkor_anchor_unread_kinds missed=...``) when a stance would show one.
  A kind that becomes durable needs a read of its own here.
* ``query_concept_region``: ``FalkorDirectConceptStore.read_concept_region``,
  whose equivalence with the hydrated cache is proved in
  ``orion/substrate/tests/test_falkor_direct.py``.
* lookups by id/identity: single-row Cypher reads; upserts: a
  ``FalkorSubstrateStore(hydrate=False)`` writer (one ``MERGE ... SET``).

Every call reads Falkor: there is no cache to go stale. A read that fails, or that
answers with less than there can be (``_refuse_a_short_read``), is never kept: the last
good one stands in for ``LAST_GOOD_SEC`` with its age in the log, then the read raises.

Not served: legacy ``payload_json`` rows (0 live, see falkor_direct.py), and
anchor scopes outside ``anchor_scopes`` -- the layer refuses to build beliefs
for those instead of returning an empty slice.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable
from urllib.parse import urlparse

from orion.core.schemas.cognitive_substrate import BaseSubstrateNodeV1, SubstrateEdgeV1
from orion.graph.falkor_client import FalkorGraphClient, RedisGraphQueryClient
from orion.substrate.falkor_codec import decode_edge, decode_node
from orion.substrate.falkor_direct import CONCEPT_RANK_CYPHER, FalkorDirectConceptStore, _confidence, _salience
from orion.substrate.falkor_store import (
    NATIVE_EDGE_RETURN_FIELDS,
    NATIVE_NODE_RETURN_FIELDS,
    FalkorSubstrateStore,
    FalkorSubstrateStoreConfig,
    _edge_hydrate_return_clause,
    _normalize_rows,
    _return_clause,
    ensure_substrate_indexes,
)
from orion.substrate.store import InMemorySubstrateGraphStore, MaterializedSubstrateGraphState, SubstrateQueryResultV1

logger = logging.getLogger("orion.substrate.falkor_anchor_store")

# Every SubstrateAnchorScopeV1 except "world".
DEFAULT_STANCE_ANCHOR_SCOPES: tuple[str, ...] = ("orion", "juniper", "claude", "relationship", "session")

# Concepts read per scope, by rank and again by age. The readers keep six of each.
SNAPSHOT_CONCEPTS = 64
SNAPSHOT_READERS = 5
# What orion/substrate/relational/adapters/concept_induction_ctx.py asks query_concept_region for.
CONCEPT_REGION_NODES = 64
# A node this process wrote is in every snapshot for this long, however low it ranks: a turn's second snapshot must
# show what the turn's own producers just wrote.
OWN_WRITES_SEC = 120.0
OWN_WRITES_MAX = 256
# How often a snapshot also counts the stored kinds it does not read (about 25 ms). Of these three the layer shows none.
UNREAD_KINDS_EVERY_SEC = 3600.0
KINDS_NEVER_SHOWN = frozenset({"evidence", "entity", "assertion"})

_SCOPE_CONCEPTS = "MATCH (n:SubstrateNode) WHERE n.anchor_scope = $anchor AND n.payload_json IS NULL AND n.node_kind = 'concept' "
# The order of orion/cognition/projection.py _rank_items (a missing tier ranks as 99), then the older node. It ranks decoded
# nodes, and a stored confidence of 0 or none decodes to 0.5: hence falkor_direct's own expressions.
BEST_CONCEPTS_CYPHER = (
    _SCOPE_CONCEPTS + f"WITH id(n) AS object_id, {_salience('n')} AS s, {_confidence('n')} AS c, "
    "CASE WHEN coalesce(n.provenance_tier_rank, 0) = 0 THEN 99 ELSE n.provenance_tier_rank END AS t, n.label AS l "
    "RETURN object_id ORDER BY s DESC, c DESC, t ASC, l DESC, object_id ASC LIMIT $limit"
)
OLDEST_CONCEPTS_CYPHER = _SCOPE_CONCEPTS + "RETURN id(n) AS object_id ORDER BY object_id ASC LIMIT $limit"
NEWEST_NODE_CYPHER = (
    "MATCH (n:SubstrateNode) WHERE n.anchor_scope = $anchor AND n.payload_json IS NULL AND n.observed_at IS NOT NULL "
    "RETURN id(n) AS object_id ORDER BY n.observed_at DESC, object_id DESC LIMIT 1"
)
OWN_WRITES_CYPHER = (
    "MATCH (n:SubstrateNode) WHERE n.node_id IN $node_ids AND n.anchor_scope IN $anchors AND n.payload_json IS NULL "
    "RETURN id(n) AS object_id"
)
ANCHOR_NODES_CYPHER = (
    "MATCH (n:SubstrateNode) WHERE id(n) IN $object_ids AND n.anchor_scope IN $anchors AND n.payload_json IS NULL "
    f"RETURN {_return_clause('n', NATIVE_NODE_RETURN_FIELDS)}, id(n) AS object_id "
    "ORDER BY object_id"
)
KINDS_CYPHER = (
    "MATCH (n:SubstrateNode) WHERE n.anchor_scope IN $anchors AND n.payload_json IS NULL AND n.node_kind <> 'concept' "
    "RETURN n.node_kind AS kind, count(n) AS stored"
)
# The properties BEST_CONCEPTS_CYPHER ranks by. Without one of them every concept ranks the same: the read is not short, and a full read
# goes as flat, so neither the floor below nor the parity check sees it (Orion's review 3 of PR #6061).
RANKED_BY_CYPHER = (
    "MATCH (n:SubstrateNode) WHERE n.anchor_scope IN $anchors AND n.payload_json IS NULL AND n.node_kind = 'concept' "
    "RETURN n.anchor_scope AS anchor, count(n) AS concepts, count(n.salience) AS salience, count(n.confidence) AS confidence, "
    "count(n.provenance_tier_rank) AS provenance_tier_rank"
)
# What a read must bring back to count as good (Orion's review 2 of PR #6061: a blank one passed, and became the last good one).
# Of the nodes the scoped reads named, more than this many and more than this share not coming back is a short read; below that it is
# a node deleted between two reads, or one bad row.
MISSING_NODES = 5
MISSING_SHARE = 0.1
# A scope that held this many concepts at the last good read and now holds less than half: the graph does not shrink so between two
# turns. In a smaller scope one deleted concept can be all there was, and must not cost the other scopes their read.
SHRINK_FROM = 10
# No concept of Orion's own in a graph of more nodes than this is a fault, also at the first read of a process; in a smaller one it is
# a new graph. 32,324 nodes and 13,064 of those concepts on 2026-12-29.
NEW_GRAPH_NODES = 100
# How many concepts each scope holds. Counted, because the reads above name 128 of a scope at most, whatever it holds.
CONCEPT_COUNTS_CYPHER = (
    "MATCH (n:SubstrateNode) WHERE n.anchor_scope IN $anchors AND n.payload_json IS NULL AND n.node_kind = 'concept' "
    "RETURN n.anchor_scope AS anchor, count(n) AS concepts"
)
GRAPH_NODES_CYPHER = "MATCH (n) RETURN count(n) AS nodes"
# How long the last good read may stand in for one that failed. Every turn reads the graph first, so this only matters while that fails.
# In the week to 2026-12-29 25 of 6,891 gaps between rows of chat_stance_belief_log were longer (31 minutes at most): a read that fails
# right after one finds nothing young enough. Past it the read raises and the turn is built with no beliefs from the graph, never old ones.
LAST_GOOD_SEC = 900.0
NODE_ID_BY_IDENTITY_CYPHER = (
    "MATCH (n:SubstrateNode) WHERE n.identity_key = $identity_key AND n.payload_json IS NULL "
    "RETURN n.node_id AS node_id LIMIT 2"
)
_EDGE_MATCH = (
    "MATCH (source:SubstrateNode)-[e]->(target:SubstrateNode) "
    "WHERE e.substrate_edge = true AND e.payload_json IS NULL AND "
)
EDGE_BY_ID_CYPHER = (
    _EDGE_MATCH + "e.edge_id = $edge_id "
    f"RETURN {_edge_hydrate_return_clause(NATIVE_EDGE_RETURN_FIELDS)} LIMIT 2"
)
EDGE_ID_BY_IDENTITY_CYPHER = (
    _EDGE_MATCH + "e.identity_key = $identity_key RETURN e.edge_id AS edge_id LIMIT 2"
)


class ShortSnapshotRead(RuntimeError):
    """Every read answered, and what came back can not be all there is."""


class FalkorAnchorStanceStore:
    """The slice of ``SubstrateGraphStore`` the unification layer uses, with no cache."""

    def __init__(
        self,
        *,
        read_client: FalkorGraphClient,
        writer: FalkorSubstrateStore,
        anchor_scopes: Iterable[str] = DEFAULT_STANCE_ANCHOR_SCOPES,
    ) -> None:
        self._read = read_client
        self._writer = writer
        self._concepts = FalkorDirectConceptStore(read_client=read_client, writer=writer)
        self.snapshot_anchor_scopes: frozenset[str] = frozenset(anchor_scopes)
        if "world" in self.snapshot_anchor_scopes:
            raise ValueError("the world scope is the bulk of the graph; it is not a stance read")
        # Telemetry for the stance build's phase timing line.
        self._stats_lock = threading.Lock()
        self.snapshot_calls = 0
        self.snapshot_ms_total = 0.0
        self.snapshot_failed_total = 0
        self.snapshot_short_total = 0
        # Last good read: a failed or short read serves this for LAST_GOOD_SEC
        # instead of dropping every belief.
        self._last_good: MaterializedSubstrateGraphState | None = None
        self._last_good_at = 0.0
        self._last_good_concepts: dict[str, int] = {}
        self._own_writes: OrderedDict[str, float] = OrderedDict()
        self._own_writes_lock = threading.Lock()
        self._kinds_counted_at: float | None = None

    def _query(self, cypher: str, params: dict[str, Any], fields: tuple[str, ...]) -> list[dict[str, Any]]:
        return _normalize_rows(self._read.graph_query(cypher, params), fields=fields, strict=True)

    # -- reads ---------------------------------------------------------------

    def _snapshot_object_ids(self) -> tuple[set[int], set[int], dict[str, set[int]], dict[str, int]]:
        """The ids to fetch, those of them that must come back, the concepts named per scope, and how many each scope holds."""
        reads: list[tuple[str, dict[str, Any]]] = []
        for anchor in sorted(self.snapshot_anchor_scopes):
            reads += [
                (BEST_CONCEPTS_CYPHER, {"anchor": anchor, "limit": SNAPSHOT_CONCEPTS}),
                (OLDEST_CONCEPTS_CYPHER, {"anchor": anchor, "limit": SNAPSHOT_CONCEPTS}),
                (NEWEST_NODE_CYPHER, {"anchor": anchor}),
            ]
        # World concepts are in this ranking too. The read by id drops them, so what this one names need not come back.
        region_at = len(reads)
        reads.append((CONCEPT_RANK_CYPHER, {"limit_nodes": CONCEPT_REGION_NODES}))
        since = time.monotonic() - OWN_WRITES_SEC
        with self._own_writes_lock:
            own = [node_id for node_id, at in self._own_writes.items() if at >= since]
        if own:
            reads.append((OWN_WRITES_CYPHER, {"node_ids": own, "anchors": sorted(self.snapshot_anchor_scopes)}))
        # Each is a scan of about 20 ms in Falkor: side by side, not in a row.
        with ThreadPoolExecutor(max_workers=SNAPSHOT_READERS) as pool:
            counted = pool.submit(self._query, CONCEPT_COUNTS_CYPHER, {"anchors": sorted(self.snapshot_anchor_scopes)}, ("anchor", "concepts"))
            found = [{int(row["object_id"]) for row in rows}
                     for rows in pool.map(lambda read: self._query(read[0], read[1], ("object_id",)), reads)]
        named = {anchor: found[3 * i] | found[3 * i + 1] for i, anchor in enumerate(sorted(self.snapshot_anchor_scopes))}
        held = {anchor: 0 for anchor in named} | {str(row["anchor"]): int(row["concepts"]) for row in counted.result()}
        due = set().union(*(ids for at, ids in enumerate(found) if at != region_at))
        return due | found[region_at], due, named, held

    def _refuse_a_short_read(self, due: set[int], came: set[int], named: dict[str, set[int]], held: dict[str, int]) -> None:
        """Raise when the reads answered but can not have given a stance what it should hold: a renamed property that a concept
        can not be shown without (label, id, scope, kind), another spelling of a kind, a scope gone. A renamed ranking property is not
        caught here: ``_count_unread_kinds`` warns of it. Without this such a read passes as calm, blanks the stance, and is kept as the last good one."""
        missing = len(due - came)
        if missing and (missing == len(due) or missing > max(MISSING_NODES, MISSING_SHARE * len(due))):
            raise ShortSnapshotRead(f"short_read {missing} of {len(due)} named nodes did not come back or could not be read")
        for anchor, ids in named.items():
            if ids and not ids & came:
                raise ShortSnapshotRead(f"short_read none of the {len(ids)} concepts named in scope {anchor} came back or could be read")
        if "orion" in named and not named["orion"]:
            nodes = int(self._query(GRAPH_NODES_CYPHER, {}, ("nodes",))[0]["nodes"])
            if nodes > NEW_GRAPH_NODES:
                raise ShortSnapshotRead(f"short_read no concept in scope orion, in a graph of {nodes} nodes")
        smaller = [
            (had, f"short_read scope {anchor} holds {held.get(anchor, 0)} concepts, at the last good read {had}")
            for anchor, had in (self._last_good_concepts if self._last_good is not None else {}).items()
            if had and held.get(anchor, 0) * 2 < had
        ]
        young = time.monotonic() - self._last_good_at <= LAST_GOOD_SEC
        for had, said in smaller:
            if had >= SHRINK_FROM and young:
                raise ShortSnapshotRead(said)
        # A small scope, or nothing young enough to serve instead: raising would take the other scopes away too. This is also how a
        # graph that really became smaller is taken as it is.
        for _, said in smaller:
            logger.warning("falkor_anchor_snapshot_smaller_accepted %s", said)

    def _count_unread_kinds(self) -> None:
        """Say in the log when the graph stores a kind that a stance shows and that no read here asks for (goals, drives, ...).
        Without this such a kind would be missing from every stance and nothing would tell. Never fails a snapshot.

        ``flat``: how many concepts lack a property they are ranked by, and ``without`` which one. Every concept is written with a salience
        and a confidence, so one without is a fault. Most have no tier rank (17 of 13,511 had one on 2026-12-29), so that one counts only
        when no concept of a graph that is not new has it."""
        now = time.monotonic()
        if self._kinds_counted_at is not None and now - self._kinds_counted_at < UNREAD_KINDS_EVERY_SEC:
            return
        self._kinds_counted_at = now
        try:
            rows = self._query(KINDS_CYPHER, {"anchors": sorted(self.snapshot_anchor_scopes)}, ("kind", "stored"))
            stored = {str(row["kind"]): int(row["stored"]) for row in rows}
            ranked = self._query(RANKED_BY_CYPHER, {"anchors": sorted(self.snapshot_anchor_scopes)},
                                 ("anchor", "concepts", "salience", "confidence", "provenance_tier_rank"))
            without = {f"{row['anchor']}.{name}": int(row["concepts"]) - int(row[name]) for row in ranked for name in ("salience", "confidence")}
            total = sum(int(row["concepts"]) for row in ranked)
            if total > NEW_GRAPH_NODES and not any(int(row["provenance_tier_rank"]) for row in ranked):
                without["all.provenance_tier_rank"] = total
            without = {name: n for name, n in without.items() if n}
        except Exception as exc:  # noqa: BLE001
            logger.warning("falkor_anchor_unread_kinds_not_counted err=%s", type(exc).__name__)
            return
        missed = {kind: n for kind, n in stored.items() if kind not in KINDS_NEVER_SHOWN}
        logger.log(
            logging.WARNING if missed or without else logging.INFO, "falkor_anchor_unread_kinds missed=%s never_shown=%s flat=%d without=%s",
            missed, {kind: n for kind, n in stored.items() if kind in KINDS_NEVER_SHOWN}, sum(without.values()), without,
        )

    def snapshot(self) -> MaterializedSubstrateGraphState:
        started = time.perf_counter()
        try:
            wanted, due, named, held = self._snapshot_object_ids()
            rows = self._query(
                ANCHOR_NODES_CYPHER,
                {"object_ids": sorted(wanted), "anchors": sorted(self.snapshot_anchor_scopes)},
                (*NATIVE_NODE_RETURN_FIELDS, "object_id"),
            )
            state, came = self._decode_rows(rows)
            self._refuse_a_short_read(due, came, named, held)
        except Exception as exc:  # noqa: BLE001
            return self._serve_last_good(exc)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        with self._stats_lock:
            self.snapshot_calls += 1
            self.snapshot_ms_total += elapsed_ms
        self._last_good, self._last_good_at, self._last_good_concepts = state, time.monotonic(), held
        self._count_unread_kinds()
        return state

    def _serve_last_good(self, exc: Exception) -> MaterializedSubstrateGraphState:
        """The last good read while it is young enough, with its age in the log. Past LAST_GOOD_SEC it is dropped and the error raised:
        chat_stance then builds the turn with no beliefs from the graph (``unified_beliefs_for_context_failed``)."""
        with self._stats_lock:
            self.snapshot_failed_total += 1
            self.snapshot_short_total += isinstance(exc, ShortSnapshotRead)
        last, age = self._last_good, time.monotonic() - self._last_good_at
        serving = "none" if last is None else "last_good" if age <= LAST_GOOD_SEC else "too_old"
        logger.warning(
            "falkor_anchor_snapshot_failed error=%s serving=%s last_good_age_s=%s ceiling_s=%d failed_total=%d short_total=%d",
            exc, serving, "none" if last is None else round(age), LAST_GOOD_SEC, self.snapshot_failed_total, self.snapshot_short_total,
        )
        if last is not None and serving == "last_good":
            return last
        raise exc

    def _decode_rows(self, rows: list[dict[str, Any]]) -> tuple[MaterializedSubstrateGraphState, set[int]]:
        nodes: dict[str, BaseSubstrateNodeV1] = {}
        came: set[int] = set()
        identity_index: dict[str, str] = {}
        duplicate_identities: set[str] = set()
        for row in rows:
            try:
                node = decode_node(row)
            except Exception as exc:  # noqa: BLE001 -- a stored value the model refuses: this row, not every belief of the turn
                logger.warning("falkor_anchor_snapshot_row_undecodable object_id=%s err=%s", row.get("object_id"), type(exc).__name__)
                continue
            # The codec turns a concept with no label into one called "None", which Orion would read as a concept of theirs.
            nameless = node is not None and node.node_kind == "concept" and row.get("label") is None
            if node is None or nameless or not node.node_id or node.node_id in nodes:
                # Hydration rejects the whole scan on these; one bad row must
                # not blank the stance, so it is skipped and named instead.
                logger.warning("falkor_anchor_snapshot_row_skipped object_id=%s", row.get("object_id"))
                continue
            nodes[node.node_id] = node
            came.add(int(row["object_id"]))
            identity = str(row.get("identity_key") or "")
            if identity:
                if identity in identity_index:
                    duplicate_identities.add(identity)
                identity_index[identity] = node.node_id
        # As get_node_id_by_identity: an ambiguous identity resolves to nothing. Only for twins that were both read, so ask
        # the store and not this index whether an identity is ambiguous. Nothing reads this index today.
        for identity in duplicate_identities:
            identity_index.pop(identity, None)
            logger.warning("falkor_anchor_snapshot_duplicate_identity identity_key=%s", identity)
        return MaterializedSubstrateGraphState(
            nodes=nodes, edges={}, node_identity_index=identity_index, edge_identity_index={},
        ), came

    def query_concept_region(self, *, limit_nodes: int = 32, limit_edges: int = 64) -> SubstrateQueryResultV1:
        nodes_limit = max(1, int(limit_nodes))
        edges_limit = max(1, int(limit_edges))
        try:
            region = self._concepts.read_concept_region(limit_nodes=nodes_limit, limit_edges=edges_limit)
        except Exception as exc:  # noqa: BLE001 -- the adapter reads degraded as unavailable
            from orion.substrate.store import SubstrateNeighborhoodSliceV1

            return SubstrateQueryResultV1(
                query_kind="concept_region", slice=SubstrateNeighborhoodSliceV1(nodes=[], edges=[]),
                source_kind="falkor_direct", degraded=True, error=f"{type(exc).__name__}: {exc}",
                limits={"limit_nodes": nodes_limit, "limit_edges": edges_limit},
            )
        return SubstrateQueryResultV1(
            query_kind="concept_region",
            slice=region,
            source_kind="falkor_direct",
            limits={"limit_nodes": nodes_limit, "limit_edges": edges_limit},
            truncated=len(region.nodes) >= nodes_limit or len(region.edges) >= edges_limit,
        )

    def get_node_by_id(self, node_id: str) -> BaseSubstrateNodeV1 | None:
        return self._concepts.get_node_by_id(node_id)

    def get_identity_key_by_node_id(self, node_id: str) -> str | None:
        return self._concepts.get_identity_key_by_node_id(node_id)

    def get_node_id_by_identity(self, identity_key: str) -> str | None:
        rows = self._query(NODE_ID_BY_IDENTITY_CYPHER, {"identity_key": str(identity_key)}, ("node_id",))
        return str(rows[0]["node_id"]) if len(rows) == 1 and rows[0].get("node_id") else None

    def get_edge_by_id(self, edge_id: str) -> SubstrateEdgeV1 | None:
        rows = self._query(EDGE_BY_ID_CYPHER, {"edge_id": str(edge_id)}, NATIVE_EDGE_RETURN_FIELDS)
        return decode_edge(rows[0]) if len(rows) == 1 else None

    def get_edge_id_by_identity(self, identity_key: str) -> str | None:
        rows = self._query(EDGE_ID_BY_IDENTITY_CYPHER, {"identity_key": str(identity_key)}, ("edge_id",))
        return str(rows[0]["edge_id"]) if len(rows) == 1 and rows[0].get("edge_id") else None

    # -- writes --------------------------------------------------------------

    def upsert_node(
        self,
        *,
        identity_key: str | None,
        node: BaseSubstrateNodeV1,
        skip_metadata_keys: frozenset[str] | None = None,
    ) -> None:
        self._writer.upsert_node(identity_key=identity_key, node=node, skip_metadata_keys=skip_metadata_keys)
        with self._own_writes_lock:
            self._own_writes.pop(node.node_id, None)
            self._own_writes[node.node_id] = time.monotonic()
            while len(self._own_writes) > OWN_WRITES_MAX:
                self._own_writes.popitem(last=False)
        self._drop_writer_cache()

    def upsert_edge(self, *, identity_key: str, edge: SubstrateEdgeV1) -> None:
        self._writer.upsert_edge(identity_key=identity_key, edge=edge)
        self._drop_writer_cache()

    def _drop_writer_cache(self) -> None:
        # The hydrate=False writer still mirrors each write into its own
        # in-memory cache, which nothing here reads; without this it grows for
        # the life of the process.
        with self._writer._cache_lock:
            self._writer._cache = InMemorySubstrateGraphStore()


def build_unification_store_from_env() -> Any:
    """The store a ``CognitiveUnificationLayer`` should hold.

    Falkor backend (``SUBSTRATE_STORE_BACKEND=falkor`` and ``FALKORDB_URI``):
    ``FalkorAnchorStanceStore``, which never hydrates. Any other backend:
    ``build_substrate_store_from_env()``, unchanged. Construction does no
    network I/O apart from the node_id index bootstrap (idempotent).
    """
    from orion.substrate.graphdb_store import build_substrate_store_from_env

    backend = str(os.getenv("SUBSTRATE_STORE_BACKEND", "")).strip().lower()
    uri = str(os.getenv("FALKORDB_URI", "")).strip()
    if backend not in {"falkor", "falkordb"} or not uri:
        return build_substrate_store_from_env()
    graph_name = str(os.getenv("FALKORDB_SUBSTRATE_GRAPH", "orion_substrate")).strip() or "orion_substrate"
    read_client = RedisGraphQueryClient(uri=uri, graph_name=graph_name, read_only=True)
    write_client = RedisGraphQueryClient(uri=uri, graph_name=graph_name)
    writer = FalkorSubstrateStore(
        FalkorSubstrateStoreConfig(uri=uri, graph_name=graph_name), client=write_client, hydrate=False
    )
    ensure_substrate_indexes(uri, graph_name, client=write_client)
    logger.info(
        "substrate_store_backend_selected backend=falkor_anchor_stance uri_host=%s graph=%s",
        urlparse(uri).hostname or "",
        graph_name,
    )
    return FalkorAnchorStanceStore(read_client=read_client, writer=writer)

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

Every call reads Falkor: there is no cache to go stale.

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
        # Last good read: a Falkor error serves this (as the hydrating store
        # serves its last good cache) instead of dropping every belief.
        self._last_good: MaterializedSubstrateGraphState | None = None
        self._own_writes: OrderedDict[str, float] = OrderedDict()
        self._own_writes_lock = threading.Lock()
        self._kinds_counted_at: float | None = None

    def _query(self, cypher: str, params: dict[str, Any], fields: tuple[str, ...]) -> list[dict[str, Any]]:
        return _normalize_rows(self._read.graph_query(cypher, params), fields=fields, strict=True)

    # -- reads ---------------------------------------------------------------

    def _snapshot_object_ids(self) -> list[int]:
        reads: list[tuple[str, dict[str, Any]]] = []
        for anchor in sorted(self.snapshot_anchor_scopes):
            reads += [
                (BEST_CONCEPTS_CYPHER, {"anchor": anchor, "limit": SNAPSHOT_CONCEPTS}),
                (OLDEST_CONCEPTS_CYPHER, {"anchor": anchor, "limit": SNAPSHOT_CONCEPTS}),
                (NEWEST_NODE_CYPHER, {"anchor": anchor}),
            ]
        # World concepts are in this ranking too. The read by id drops them.
        reads.append((CONCEPT_RANK_CYPHER, {"limit_nodes": CONCEPT_REGION_NODES}))
        since = time.monotonic() - OWN_WRITES_SEC
        with self._own_writes_lock:
            own = [node_id for node_id, at in self._own_writes.items() if at >= since]
        if own:
            reads.append((OWN_WRITES_CYPHER, {"node_ids": own, "anchors": sorted(self.snapshot_anchor_scopes)}))
        # Each is a scan of about 20 ms in Falkor: side by side, not in a row.
        with ThreadPoolExecutor(max_workers=SNAPSHOT_READERS) as pool:
            rows = pool.map(lambda read: self._query(read[0], read[1], ("object_id",)), reads)
            return sorted({int(row["object_id"]) for found in rows for row in found})

    def _count_unread_kinds(self) -> None:
        """Say in the log when the graph stores a kind that a stance shows and that no read here asks for (goals, drives, ...).
        Without this such a kind would be missing from every stance and nothing would tell. Never fails a snapshot."""
        now = time.monotonic()
        if self._kinds_counted_at is not None and now - self._kinds_counted_at < UNREAD_KINDS_EVERY_SEC:
            return
        self._kinds_counted_at = now
        try:
            rows = self._query(KINDS_CYPHER, {"anchors": sorted(self.snapshot_anchor_scopes)}, ("kind", "stored"))
            stored = {str(row["kind"]): int(row["stored"]) for row in rows}
        except Exception as exc:  # noqa: BLE001
            logger.warning("falkor_anchor_unread_kinds_not_counted err=%s", type(exc).__name__)
            return
        missed = {kind: n for kind, n in stored.items() if kind not in KINDS_NEVER_SHOWN}
        logger.log(
            logging.WARNING if missed else logging.INFO, "falkor_anchor_unread_kinds missed=%s never_shown=%s",
            missed, {kind: n for kind, n in stored.items() if kind in KINDS_NEVER_SHOWN},
        )

    def snapshot(self) -> MaterializedSubstrateGraphState:
        started = time.perf_counter()
        try:
            rows = self._query(
                ANCHOR_NODES_CYPHER,
                {"object_ids": self._snapshot_object_ids(), "anchors": sorted(self.snapshot_anchor_scopes)},
                (*NATIVE_NODE_RETURN_FIELDS, "object_id"),
            )
        except Exception as exc:  # noqa: BLE001
            with self._stats_lock:
                self.snapshot_failed_total += 1
            last = self._last_good
            logger.warning(
                "falkor_anchor_snapshot_failed error=%s serving=%s failed_total=%d",
                exc, "last_good" if last is not None else "raise", self.snapshot_failed_total,
            )
            if last is None:
                raise
            return last
        nodes: dict[str, BaseSubstrateNodeV1] = {}
        identity_index: dict[str, str] = {}
        duplicate_identities: set[str] = set()
        for row in rows:
            try:
                node = decode_node(row)
            except Exception as exc:  # noqa: BLE001 -- a stored value the model refuses: this row, not every belief of the turn
                logger.warning("falkor_anchor_snapshot_row_undecodable object_id=%s err=%s", row.get("object_id"), type(exc).__name__)
                continue
            if node is None or not node.node_id or node.node_id in nodes:
                # Hydration rejects the whole scan on these; one bad row must
                # not blank the stance, so it is skipped and named instead.
                logger.warning("falkor_anchor_snapshot_row_skipped object_id=%s", row.get("object_id"))
                continue
            nodes[node.node_id] = node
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
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        with self._stats_lock:
            self.snapshot_calls += 1
            self.snapshot_ms_total += elapsed_ms
        state = MaterializedSubstrateGraphState(
            nodes=nodes, edges={}, node_identity_index=identity_index, edge_identity_index={},
        )
        self._last_good = state
        self._count_unread_kinds()
        return state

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

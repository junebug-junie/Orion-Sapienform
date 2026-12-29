"""FalkorDB-backed SubstrateGraphStore (write-through cache + Cypher-native properties).

Queries and reads are served from the in-process cache (same shape as a warm
GraphDBSubstrateStore). Durable writes go through an injectable sync client so
unit tests never need a live FalkorDB.

Durable support is Concept + Evidence + SubstrateEdge. Cold-start hydration
prefers native scalar properties and falls back to legacy ``payload_json``
rows, rewriting them to native properties (and removing the blob) on
successful concept/edge decode.
"""

from __future__ import annotations

from .neighborhood import NeighborhoodRequestV1, NeighborhoodResultV1

import logging
import re
import math
import os
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

from pydantic import TypeAdapter

from orion.core.schemas.cognitive_substrate import (
    BaseSubstrateNodeV1,
    SubstrateEdgeV1,
    SubstrateNodeV1,
)
from orion.graph.falkor_client import (
    FalkorGraphClient,
    RecordingFalkorClient,
    RedisGraphQueryClient,
    _header_field_names,
    _rows_from_query_result,
    set_assignments as _set_assignments,
)
from orion.graph.property_guard import sanitize_metadata
from orion.substrate.activation import ACTIVATION_DECAYED_AT_KEY
from orion.substrate.falkor_codec import (
    DURABLE_NODE_KINDS,
    JSON_SUFFIXED_EXTERNALLY_OWNED_METADATA_KEYS,
    TICK_OWNED_NODE_PROPERTIES,
    decode_edge,
    decode_node,
    edge_row_is_known,
    node_row_is_known,
    encode_edge_properties,
    encode_node_properties,
    node_label_for_kind,
)
from orion.substrate.store import (
    CompleteScanReceipt,
    InMemorySubstrateGraphStore,
    MaterializedSubstrateGraphState,
    ACTIVATION_CAS_TOLERANCE,
    DORMANCY_NODE_KINDS,
    NodeDynamicsWriteV1,
    SubstrateNeighborhoodSliceV1,
    SubstrateQueryResultV1,
    apply_node_dynamics_write,
)
from orion.substrate.graphdb_store import _resolve_snapshot_force_refresh_ceiling_sec

logger = logging.getLogger("orion.substrate.falkor_store")

# Scan decode sentinel: a row of a node kind / edge shape newer than this
# reader (skipped and counted, never a decode failure).
_UNKNOWN_SHAPE = object()
# An edge that ends at a node the reader refused, or at one that has no node_id.
_LOST_ENDPOINT = object()


@dataclass(frozen=True)
class _RefusedRow:
    """A row the decoder refused. The scan goes on without it (issue #5919)."""

    reason: str


def _refusal_reason(exc: Exception) -> str:
    """Why a row was refused, without its text: a node's label can come from chat,
    and pydantic's own message prints the value it refused."""
    errors = getattr(exc, "errors", None)
    if callable(errors):
        try:
            return "; ".join(
                f"{'.'.join(str(part) for part in err['loc']) or 'row'}: {err['type']}" for err in errors()[:3]
            )
        except Exception:  # noqa: BLE001 - fall through to the type name
            return type(exc).__name__
    return str(exc) if isinstance(exc, _UndecodableRow) else type(exc).__name__


class _UndecodableRow(ValueError):
    """Raised by this module's decoders. Its message holds ids and field names only."""


def _decode_native_node(row: dict[str, Any]) -> Any:
    """decode_node returns None for some bad rows instead of raising; raise so
    a page of them counts as undecodable for the plan-cache retry (#3455)."""
    if not node_row_is_known(row):
        return _UNKNOWN_SHAPE
    if row.get("node_id") in (None, "", "None"):
        # decode_node would turn a missing id into the string "None".
        raise _UndecodableRow("invalid durable node: no node_id")
    node = decode_node(row)
    if node is None:
        raise _UndecodableRow(f"undecodable durable node row: {_shown(row.get('node_id'))}")
    return node


# How the ids in this graph start (all of them, live 2026-12-25). The characters alone are
# no test: 5,572 labels are made of the same ones, such as any single word.
_ID_SHAPED = re.compile(r"(?:sub|edge|ev|evidence|assertion|referent|entity|person|node)[-:\d][\w.:|@/+-]{0,190}")


def _shown(value: Any) -> str:
    """An id for a log line or an alert card. A broken read can put any column here,
    and a label can be chat text, so only a value that starts like an id is printed.
    Nothing is lost by hiding one: the object id is always named beside it."""
    if value is None or (isinstance(value, str) and _ID_SHAPED.fullmatch(value)):
        return repr(value)
    return f"<{type(value).__name__}, not an id>"


def _row_ref(row: dict[str, Any], id_field: str) -> str:
    """Names a refused or skipped row. The object id is the only handle left on a row that lost its own id."""
    return f"object_id={row.get('object_id')} {id_field}={_shown(row.get(id_field))}"


NODE_ADAPTER = TypeAdapter(SubstrateNodeV1)

# FalkorGraphClient, RecordingFalkorClient, RedisGraphQueryClient moved to
# orion.graph.falkor_client (2026-07-18, zero substrate coupling) -- imported
# above and re-exported here so existing `from orion.substrate.falkor_store
# import RecordingFalkorClient, RedisGraphQueryClient` call sites (this
# module's own test suite) keep working unchanged.

__all__ = [
    "FalkorGraphClient",
    "RecordingFalkorClient",
    "RedisGraphQueryClient",
    "FalkorSubstrateStoreConfig",
    "FalkorSubstrateStore",
]


@dataclass(frozen=True)
class FalkorSubstrateStoreConfig:
    uri: str
    graph_name: str = "orion_substrate"
    # Same knob name and same generation+ceiling GATING logic as
    # GraphDBSubstrateStoreConfig's field of this name (see that class's
    # docstring) -- real change detection via a same-process write-
    # generation counter, with this as the periodic safety-net ceiling
    # bounding staleness from writes this process can't see (a different
    # process's write, or a direct external mutation like an operator
    # running Cypher DELETE by hand). Without any periodic refresh, a direct
    # external deletion is invisible to this cache forever, AND a decay
    # writer (then the Hub's decay_concept_activations, removed 2026-10-06;
    # now SubstrateDynamicsEngine.tick()) durably re-upserts nodes from every
    # snapshot() it reads on every tick -- so a stale cache doesn't just
    # show old data, it actively resurrects deleted durable data on the next
    # tick. Confirmed live: this exact resurrection loop was observed and
    # root-caused in production.
    #
    # NOT the same as GraphDB in two respects, both worth knowing:
    # (1) GraphDBSubstrateStore's own generation+ceiling refresh is upsert-
    #     only (never removes cache entries for durably-deleted nodes) and
    #     it never does an eager hydration at construction -- so GraphDB
    #     likely still has an equivalent resurrection exposure of its own;
    #     porting this fix here does not imply GraphDB is already immune.
    #     The fresh-cache-swap idea (see _hydrate_from_durable) is what
    #     actually fixes deletion-visibility and is new to this store, not
    #     ported from GraphDB.
    # (2) Falkor hydrates all supported durable nodes/edges with bounded
    # keyset pages. A write/read loop still requests a complete refresh on
    # every generation change; local exploration should use read_neighborhood.
    snapshot_force_refresh_ceiling_sec: float = 30.0
    # Optional redis socket timeouts (seconds) for the default
    # RedisGraphQueryClient. None = redis-py default (no timeout), which is
    # what every caller got before these existed. orion-recall sets them so a
    # hung FalkorDB cannot pin a request thread (or the boot warmup) forever.
    client_socket_timeout_s: float | None = None
    client_socket_connect_timeout_s: float | None = None
    hydration_page_size: int = 1000
    # Create the node_id index on construction (see ensure_substrate_indexes).
    # Only applies when the store builds its own client; injected clients
    # (tests, read-only replay tools) are left alone.
    ensure_indexes: bool = True

    def __post_init__(self) -> None:
        if not 1 <= self.hydration_page_size <= 10000:
            raise ValueError("hydration_page_size must be between 1 and 10000")


NATIVE_NODE_RETURN_FIELDS: tuple[str, ...] = (
    "node_id",
    "node_kind",
    "identity_key",
    "label",
    "definition",
    "taxonomy_path_json",
    "evidence_type",
    "content_ref",
    # entity nodes; without these the generic MATCH (n:SubstrateNode)
    # hydration returns them with every entity column NULL and
    # decode_entity_node falls back to "unknown"/[] for real stored values.
    "entity_type",
    "aliases_json",
    # named camera clusters: when the name was set (falkor_codec.LABEL_SET_AT_KEY).
    "label_set_at",
    # assertion nodes (falkor_codec.encode_node_properties' assertion branch)
    "assertion_predicate",
    "statement_key",
    "statement_text",
    "assertion_revision",
    "decision_ref",
    # topic_id has had a complete encode/decode pair since the topic-foundry
    # work (_topic_foundry_properties_from_metadata /
    # _topic_foundry_metadata_from_row) and was simply never listed here, so
    # the decoder could only ever see NULL and drop it. Every hydrated node
    # therefore lost its cluster id -- and the atlas colours nodes by it.
    "topic_id",
    "anchor_scope",
    "subject_ref",
    "promotion_state",
    "risk_tier",
    "confidence",
    "salience",
    "activation",
    "recency_score",
    "decay_half_life_seconds",
    "decay_floor",
    "observed_at",
    "valid_from",
    "valid_to",
    "provenance_authority",
    "provenance_source_kind",
    "provenance_source_channel",
    "provenance_producer",
    "provenance_model_name",
    "provenance_correlation_id",
    "provenance_trace_id",
    "provenance_tier_rank",
    "evidence_refs_json",
    "dynamic_pressure",
    "dynamic_pressure_reason",
    "dormant",
    "dormancy_updated_at",
    "prediction_error",
    # Without these, falkor_codec's decode branches for them can never fire:
    # this tuple is the only row source for hydration, so after any rehydrate
    # get_node_by_id() reports both as absent even though the durable Cypher
    # properties hold real values -- including inside
    # _write_prediction_error_node()'s own carry-forward read.
    # NOTE: contributing_turn_ids_json and
    # prediction_error_evidence_event_ids_json have the same gap and are left
    # as-is here; that is pre-existing and out of scope for this patch.
    "perception_staleness",
    "perception_yield",
    # Camera surprise nodes (2026-10-21): the missing-input marker and the
    # embedding clock must survive the decoded-row cache (falkor_codec
    # DYNAMICS_METADATA_KEYS).
    "embedding_staleness",
    "prediction_error_missing_reason",
    # Alarm value nodes (2026-11-24, PE retire Patch 2): their value lives here, not in
    # prediction_error, and must survive a rehydrate (falkor_codec DYNAMICS_METADATA_KEYS).
    "signal_value",
    "signal_kind",
    # Camera scene-change scale (PE retire Patch 3).
    "signal_scale",
    # L6 (2026-10-06): without this the stamp never survives a rehydrate and
    # every tick falls back to observed_at -- i.e. the compounding decay the
    # stamp exists to remove (falkor_codec._decay_stamp_metadata_from_row).
    "activation_decayed_at",
)

NATIVE_EDGE_RETURN_FIELDS: tuple[str, ...] = (
    "edge_id",
    "identity_key",
    "source_id",
    "source_kind",
    "target_id",
    "target_kind",
    "predicate",
    "substrate_edge",
    "confidence",
    "salience",
    "observed_at",
    "valid_from",
    "valid_to",
    "provenance_authority",
    "provenance_source_kind",
    "provenance_source_channel",
    "provenance_producer",
    "provenance_model_name",
    "provenance_correlation_id",
    "provenance_trace_id",
    "provenance_tier_rank",
    "evidence_refs_json",
    "edge_role",
    "assertion_id",
    "assertion_revision",
)


DURABLE_NODE_COUNT_CYPHER = "MATCH (n:SubstrateNode) RETURN count(n) AS node_count"


def _return_clause(alias: str, fields: tuple[str, ...]) -> str:
    return ", ".join(f"{alias}.{field} AS {field}" for field in fields)


# _set_assignments moved to orion.graph.falkor_client.set_assignments
# (2026-07-18, zero substrate coupling), imported above under its old name.


def _edge_hydrate_return_clause(fields: tuple[str, ...]) -> str:
    """Like `_return_clause("e", fields)`, except `source_id`/`target_id`
    are derived from the matched `source`/`target` node variables
    (`source.node_id`, `target.node_id`) instead of read as properties on
    the edge itself.

    `upsert_edge()` deliberately never writes `source_id`/`target_id` onto
    the edge (`skip={"edge_id", "source_id", "target_id"}` in its
    `_set_assignments()` call) -- the real linkage lives in the graph
    topology the MATCH pattern itself encodes, not a redundant edge
    property. Reading `e.source_id`/`e.target_id` therefore always returned
    NULL, which `decode_edge()` then `str()`-coerced into the literal
    string `"None"` for every hydrated edge's source/target node_id --
    confirmed live (2026-07-18): every edge in the running graph lost its
    real source/target linkage on every hydrate, silently, since nothing
    downstream raised on a `"None"`-string node_id.

    Column order and field names must stay identical to `_return_clause`'s
    output for the same `fields` tuple -- `_normalize_rows()` zips
    positional (list/tuple) query results against that same tuple by
    index, and `decode_edge()` looks fields up by name from the result.

    Tied to this file's one edge-hydration call site specifically: `source`
    and `target` are hardcoded literal Cypher variable names matching that
    query's own `MATCH (source:SubstrateNode)-[e]->(target:SubstrateNode)`
    pattern, not a general parameter. Reusing this for a query that binds
    those variables under different names would produce Cypher referencing
    undefined identifiers -- a loud parse/execution error, not a silent
    wrong-value bug, but not a drop-in generic helper either.
    """
    parts = []
    for field in fields:
        if field == "source_id":
            parts.append("source.node_id AS source_id")
        elif field == "target_id":
            parts.append("target.node_id AS target_id")
        else:
            parts.append(f"e.{field} AS {field}")
    return ", ".join(parts)


### RecordingFalkorClient / RedisGraphQueryClient / _header_field_names /
### _rows_from_query_result moved to orion.graph.falkor_client (2026-07-18),
### imported at the top of this file and re-exported via __all__.


def _observed_later(node: Any, other: Any) -> bool:
    """True when ``node`` was observed strictly after ``other``; False when either
    timestamp is missing or the two cannot be compared (naive vs aware)."""
    try:
        return node.temporal.observed_at > other.temporal.observed_at
    except (AttributeError, TypeError):
        return False


def _with_sanitized_metadata(model: Any) -> Any:
    cleaned, _rejected = sanitize_metadata(getattr(model, "metadata", None) or {})
    if cleaned == (getattr(model, "metadata", None) or {}):
        return model
    return model.model_copy(update={"metadata": cleaned})


# Every substrate writer MERGEs on SubstrateNode.node_id (upsert_node,
# upsert_edge's two endpoint MERGEs) and every single-node reader filters on
# it (falkor_direct NODE_BY_ID, neighborhood_backends). Without an index each
# of those is a label scan of every SubstrateNode. identity_key is indexed
# because FalkorSubstrateStore.get_node_id_by_identity falls back to a durable
# lookup on a cache miss (2026-10-14): resolving identity against the
# in-process cache alone let every incomplete cache (the old 10k-row server
# cap, then a failed hydrate) mint a second node for an identity that already
# existed. Unindexed, that lookup is ~23ms per miss on the 44k-node AI Town
# graph. Mirrors services/orion-bus-mirror/app/graph_writer.py::ensure_indexes.
SUBSTRATE_INDEXES: tuple[tuple[str, str], ...] = (
    ("SubstrateNode", "node_id"),
    ("SubstrateNode", "identity_key"),
)
# Durable identity lookup (see get_node_id_by_identity). Smallest node_id wins
# when an identity is duplicated -- the one canonical rule hydrate and the
# dedupe repair also use. LIMIT 1 bounds the read; the identity_key index
# keeps it off a label scan.
NODE_BY_IDENTITY_CYPHER = (
    "MATCH (n:SubstrateNode) WHERE n.identity_key = $identity_key AND n.payload_json IS NULL "
    f"RETURN {_return_clause('n', NATIVE_NODE_RETURN_FIELDS)} ORDER BY n.node_id LIMIT 1"
)

# Bounded: a dedicated client with its own short timeouts, so a down or hung
# FalkorDB delays construction by at most ~connect+read, never indefinitely.
ENSURE_INDEX_SOCKET_TIMEOUT_S = 5.0
ENSURE_INDEX_CONNECT_TIMEOUT_S = 2.0


def substrate_index_cypher(label: str, prop: str) -> str:
    return f"CREATE INDEX FOR (n:{label}) ON (n.{prop})"


def bootstrap_substrate_reader(uri: str, graph_name: str, *, client: FalkorGraphClient | None = None) -> bool:
    """The one-time, off-the-request-path bootstrap every reader runs: the node_id index,
    then the reader-capability advertisement (orion/substrate/reader_capability.py) saying this
    process reads the assertion-core shapes and skips unknown ones. Never raises."""
    from orion.substrate.reader_capability import advertise

    ok = ensure_substrate_indexes(uri, graph_name, client=client)
    advertise(uri)
    return ok


def ensure_substrate_indexes(uri: str, graph_name: str, *, client: FalkorGraphClient | None = None) -> bool:
    """Idempotent, never raises. Returns True when every index exists afterwards.

    FalkorDB 4.18 and 6.0 both answer a repeat with "Attribute 'x' is already
    indexed" (neither accepts IF NOT EXISTS); that is the steady state, not a
    failure. Rollback: ``DROP INDEX ON :SubstrateNode(node_id)``.
    """
    owned = client is None
    try:
        if client is None:
            client = RedisGraphQueryClient(
                uri=uri,
                graph_name=graph_name,
                socket_timeout=ENSURE_INDEX_SOCKET_TIMEOUT_S,
                socket_connect_timeout=ENSURE_INDEX_CONNECT_TIMEOUT_S,
            )
    except Exception as exc:  # noqa: BLE001 - must never block construction
        logger.warning("falkor_substrate_index_client_failed graph=%s error=%s", graph_name, exc)
        return False
    ok = True
    try:
        for label, prop in SUBSTRATE_INDEXES:
            try:
                client.graph_query(substrate_index_cypher(label, prop))
                logger.info("falkor_substrate_index_created graph=%s label=%s prop=%s", graph_name, label, prop)
            except Exception as exc:  # noqa: BLE001
                if "already indexed" in str(exc):
                    continue
                ok = False
                logger.warning(
                    "falkor_substrate_index_create_failed graph=%s label=%s prop=%s error=%s",
                    graph_name, label, prop, exc,
                )
    finally:
        # A client this function built is throwaway: release its pool so
        # every store construction does not leak a connection.
        if owned:
            close = getattr(client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("falkor_substrate_index_client_close_failed error=%s", exc)
    return ok


class FalkorSubstrateStore:
    """SubstrateGraphStore with Falkor write-through and in-memory read cache.

    Durable persistence is Concept + Evidence + SubstrateEdge only. Node
    upserts for any other node kind raise ``ValueError`` rather than writing
    incomplete native rows.
    """

    def __init__(
        self,
        cfg: FalkorSubstrateStoreConfig,
        *,
        client: FalkorGraphClient | None = None,
        hydrate: bool = True,
    ) -> None:
        self._cfg = cfg
        client_was_default = client is None
        if client is None:
            client_kwargs: dict[str, float] = {}
            if cfg.client_socket_timeout_s is not None:
                client_kwargs["socket_timeout"] = cfg.client_socket_timeout_s
            if cfg.client_socket_connect_timeout_s is not None:
                client_kwargs["socket_connect_timeout"] = cfg.client_socket_connect_timeout_s
            client = RedisGraphQueryClient(uri=cfg.uri, graph_name=cfg.graph_name, **client_kwargs)
        self._client: FalkorGraphClient = client
        self._cache = InMemorySubstrateGraphStore()
        self._result_source_kind = "falkor"
        # See FalkorSubstrateStoreConfig.snapshot_force_refresh_ceiling_sec's
        # docstring for the full reasoning -- mirrors GraphDBSubstrateStore's
        # already-proven write-generation + ceiling mechanism exactly.
        self._write_generation = 0
        self._last_snapshot_at: float | None = None
        # -1 sentinel: guarantees the first snapshot() call always sees
        # same_generation=False (0 == -1 is never true), so no separate
        # "first call" branch is needed in snapshot() itself.
        self._last_snapshot_generation = -1
        self._snapshot_lock = threading.Lock()
        # Guards the in-process cache and ``_write_generation`` against
        # concurrent writers. ``_snapshot_lock`` only serializes snapshot()
        # callers; writes never took it. Before cortex-exec moved the stance
        # build off the event loop (2026-10-06 turn-latency L2) a write could not
        # overlap a snapshot because the build blocked the whole loop. Now it
        # can, and the unified layer's cold fan-out already writes from pool
        # threads. Held only for in-memory work (never across a Falkor round
        # trip), so a 4 s rehydrate never blocks a writer for 4 s.
        self._cache_lock = threading.RLock()
        # Local writes that land while a hydrate scan is in flight. Each write
        # is durable in Falkor before it is journaled, so the scan may or may
        # not have read it; replaying it onto the staged cache at swap time
        # makes the swapped cache include it either way. Before 2026-10-06 the
        # scan aborted on any such write instead ("local mutation during scan;
        # retry required"), and orion-substrate-runtime writes from several
        # tick loops at once, so ~1 in 2 refreshes aborted and ticks ran on a
        # stale cache. None = no scan in flight. Guarded by _cache_lock.
        # Trade-off: a replayed local write wins over a newer write from
        # another process that the same scan read, until the next refresh
        # (the snapshot ceiling, or this process's next write). That matches
        # steady state (a local write always wins in the cache until refresh);
        # the old abort path recovered from it one snapshot sooner. Only one
        # scan may run at a time: snapshot() holds _snapshot_lock, and the
        # constructor hydrate runs before the store is shared.
        # Counters below are updated outside _cache_lock; safe because hydrate
        # callers are serialized the same way.
        self._scan_journal: list[tuple[str, Any, Any, frozenset[str] | None]] | None = None
        self.hydrate_ok_total = 0
        self.hydrate_failed_total = 0
        self.hydrate_replayed_writes_total = 0
        # #3455 plan-cache guard and partial-graph signal (see _scan_pages and
        # _record_node_count_gap).
        self.hydrate_plan_cache_retries_total = 0
        self.hydrate_plan_cache_recovered_total = 0
        # Scans (keyed by WHERE text) whose exact text read a poisoned plan and
        # now start on the bypass variant (see _scan_pages).
        self._plan_cache_bypass: set[str] = set()
        self.last_durable_node_count: int | None = None
        self.last_node_count_gap: int | None = None
        self._hydrate_stats_logged_at: float | None = None
        self.last_scan_receipt: CompleteScanReceipt | None = None
        self._last_successful_refresh_at: str | None = None
        if client_was_default and cfg.ensure_indexes:
            bootstrap_substrate_reader(cfg.uri, cfg.graph_name)
        self.hydrate_skipped_unknown_nodes = 0
        self.hydrate_skipped_unknown_edges = 0
        self.hydrate_duplicate_node_identities = 0
        # #3512: rows the last good scan skipped (see _hydrate_from_durable).
        self.hydrate_integrity_anomalies: dict[str, int] = {}
        self.identity_durable_lookups_total = 0
        self.identity_durable_hits_total = 0
        if hydrate:
            self._hydrate_from_durable()

    last_hydrate_ok: bool | None = None
    last_hydrate_node_count: int = 0

    # #3455: FalkorDB's cached plan for the exact native-node scan text once
    # returned each row's node_id in the decay_floor column, so every row of
    # every page failed to decode and every reload failed for ~28 h. The same
    # query with one extra space missed the cache and read correctly. The plan
    # cache is keyed on the exact query text and is a small LRU, so the bypass
    # is ONE fixed variant per scan query (trailing space), never a nonce.
    _PLAN_CACHE_BYPASS_SUFFIX = " "
    # In-memory vs durable node-count gap that reads as "readers are on a
    # partial graph". Floor absorbs nodes written between the scan and the
    # count; the fraction scales with the graph (#3455 incident: 40 of 15,355).
    _NODE_GAP_ALARM_FLOOR = 50
    # #3512: corrupt rows one scan may skip before the scan counts as broken.
    _INTEGRITY_ANOMALY_FLOOR = 50
    _INTEGRITY_ANOMALY_FRACTION = 0.01
    _INTEGRITY_SAMPLE_SIZE = 5
    _NODE_GAP_ALARM_FRACTION = 0.05

    def _scan_pages(self, *, match: str, where: str, alias: str,
                    returns: str, fields: tuple[str, ...], progress: dict[str, int],
                    decode=None, tolerate_refused: bool = False):
        """A short page may be the server cap. Only an empty page ends a scan.

        Yields ``(row, decoded)``. ``decode`` runs per row; when EVERY row of a
        page fails it, the page is re-read once with the OTHER of two fixed
        query texts (exact / plan-cache-bypass variant, #3455). The text that
        worked is remembered per scan on the store, so a poisoned plan costs
        one wasted page and one warning per episode, not one per reload.

        With ``tolerate_refused`` a page with only some bad rows yields each bad
        one as ``_RefusedRow``, for the caller to count against its integrity
        budget (issue #5919). Without it the first decode error is raised.
        A page where every row is bad in both texts still raises: that is a
        broken read, not broken rows. The one exception is a short page after
        the first, because the last page can hold a single bad row; its rows are
        yielded as refused, and the caller's budget bounds them. The whole
        page decodes before the cursor check, so a page with both faults
        raises the decode error."""
        # Sort and limit on the bare id first, then project the page. RETURN
        # <every property> ... ORDER BY ... LIMIT projects every row past the
        # cursor before sorting: on orion_substrate_aitown's 202k edges the
        # first page ran past FalkorDB's 1 s read TIMEOUT ("Query timed out",
        # #3512, 2026-11-24), and orion_substrate's 80k took ~800 ms. This
        # form reads the same page in ~540 ms on both.
        query = (f"{match} WHERE {where} AND id({alias}) > $after_id "
                 f"WITH * ORDER BY id({alias}) LIMIT $page_size "
                 f"RETURN {returns}, id({alias}) AS object_id ORDER BY object_id")
        bypassed = where in self._plan_cache_bypass
        retried = False
        cursor = -1

        def fetch(text: str) -> list[dict[str, Any]]:
            raw = self._client.graph_query(
                text, {"after_id": cursor, "page_size": self._cfg.hydration_page_size})
            return _normalize_rows(raw, fields=(*fields, "object_id"), strict=True)

        def decode_page(rows):
            out, errors = [], []
            for row in rows:
                try:
                    out.append(decode(row) if decode is not None else None)
                except Exception as exc:  # noqa: BLE001 - raised or yielded below
                    out.append(_RefusedRow(_refusal_reason(exc)))
                    errors.append(exc)
            return out, errors

        def broken_read(rows, errors) -> bool:
            return len(errors) == len(rows) and (cursor == -1 or len(rows) > self._INTEGRITY_ANOMALY_FLOOR)

        while True:
            rows = fetch(query + self._PLAN_CACHE_BYPASS_SUFFIX if bypassed else query)
            progress["pages"] += 1
            if not rows:
                return
            decoded, errors = decode_page(rows)
            if errors and len(errors) == len(rows) and not retried:
                sample, bad_text = rows[0], "variant" if bypassed else "exact"
                first_reason, bad_rows = _refusal_reason(errors[0]), len(rows)
                retried, bypassed = True, not bypassed
                rows = fetch(query + self._PLAN_CACHE_BYPASS_SUFFIX if bypassed else query)
                progress["pages"] += 1
                if not rows:
                    raise _UndecodableRow(f"undecodable page, empty when read again: "
                                          f"{_row_ref(sample, fields[0])} reason={first_reason}")
                decoded, errors = decode_page(rows)
                if tolerate_refused and not broken_read(rows, errors) and len(errors) == len(rows):
                    # A few bad rows on a page of their own, not a poisoned plan. Most often the
                    # last page. A short page in the middle is counted the same way, and the
                    # budget for refused rows stops a scan that is full of them.
                    retried, bypassed = False, not bypassed
                else:
                    id_field = fields[0]
                    shifted = sorted(k for k, v in sample.items()
                                     if k not in (id_field, "object_id") and v is not None
                                     and v == sample.get(id_field))
                    logger.warning(
                        "falkor_hydrate_plan_cache_suspect graph=%s scan=%r rows=%d field=%s "
                        "sample_%s=%s bad_text=%s error=%s",
                        self._cfg.graph_name, where, bad_rows, ",".join(shifted) or "unknown",
                        id_field, _shown(sample.get(id_field)), bad_text, first_reason,
                    )
                    self.hydrate_plan_cache_retries_total += 1
                    if len(errors) < len(rows):
                        self.hydrate_plan_cache_recovered_total += 1
                        if bypassed:
                            self._plan_cache_bypass.add(where)
                        else:
                            self._plan_cache_bypass.discard(where)
            if errors and (broken_read(rows, errors) or not tolerate_refused):
                bad = next(i for i, obj in enumerate(decoded) if isinstance(obj, _RefusedRow))
                raise _UndecodableRow(f"undecodable durable row: {_row_ref(rows[bad], fields[0])} "
                                      f"reason={decoded[bad].reason}")
            page_start = cursor
            for row, obj in zip(rows, decoded):
                object_id = row.get("object_id")
                # Non-decreasing within a page, and past the page's start
                # cursor. One object read twice in a page is allowed through
                # (#3512, live 2026-11-24: edge 66265 came back once to its real
                # target and once through a phantom adjacency entry, so the
                # scan failed 'nonadvancing' or 'mismatched endpoint' by sort
                # order). The consumer keeps the copy with valid endpoints and
                # counts the other; a page that does not move the cursor at all
                # still fails here, so the scan cannot loop.
                if type(object_id) is not int or object_id < cursor or object_id <= page_start:
                    raise ValueError("nonadvancing or invalid object cursor")
                cursor = object_id
                yield row, obj

    def _hydrate_from_durable(self) -> None:
        """Stage and validate all pages before replacing the last good cache.

        Object IDs are scan cursors, never business identities. Concurrent
        external mutation can produce a mixed-time view. A corrupt or
        mixed-time row (duplicate node_id, edge with a missing or mismatched
        endpoint, duplicate edge_id) is skipped and counted, never fatal, up to
        an integrity budget; past it the scan is rejected (#3512). A native row
        the decoder refuses is handled the same way, and named in the log
        (issue #5919: one node without a node_id stopped every reload, and
        attention with it, for hours). A bad legacy payload row stays fatal,
        because that path rewrites the graph. Local writes made during the scan are
        journaled and replayed onto the staged cache at swap (see
        ``_scan_journal``), so they never abort it. Legacy rewrite remains a
        best-effort compatibility step after validation, never in read-only mode.
        """
        started = datetime.now(timezone.utc).isoformat()
        with self._cache_lock:
            self._scan_journal = []
        progress = {"pages": 0, "edge_identity_aliases": 0}
        fresh = InMemorySubstrateGraphStore()
        legacy_nodes, legacy_edges = [], []
        legacy_twins: list[str] = []
        rows_seen = 0
        node_ids, edge_ids = set(), set()

        duplicate_identities: dict[str, int] = {}
        anomalies: dict[str, int] = {}
        anomaly_samples: list[str] = []

        def note_anomaly(kind: str, *ids: str) -> None:
            anomalies[kind] = anomalies.get(kind, 0) + 1
            if len(anomaly_samples) < self._INTEGRITY_SAMPLE_SIZE:
                anomaly_samples.append(f"{kind}:{'->'.join(_shown(i) for i in ids)}")

        refused: list[str] = []
        skipped_sample: list[str] = []

        def note_refused(kind: str, row, id_field: str, reason: str) -> None:
            nonlocal rows_seen
            rows_seen += 1
            anomalies[kind] = anomalies.get(kind, 0) + 1
            if len(refused) < self._INTEGRITY_SAMPLE_SIZE:
                refused.append(f"{kind} {_row_ref(row, id_field)} reason={reason}")

        def add_node(row, node):
            nonlocal rows_seen
            rows_seen += 1
            if node is None or not node.node_id or node.node_id == "None":
                raise ValueError(f"invalid or unsupported durable node: {_row_ref(row, 'node_id')}")
            if node.node_id in node_ids:
                # Two durable rows share one node_id (#3512: FalkorDB dropped a
                # node's type-label bit, so the typed MERGE missed it and minted
                # a twin). Keep the row writers still touch (newer observed_at);
                # edges key on node_id, so both rows' edges still land.
                note_anomaly("duplicate_node_id", node.node_id)
                if _observed_later(node, fresh.get_node_by_id(node.node_id)):
                    identity = str(row.get("identity_key") or "") or None
                    previous_id = fresh.get_node_id_by_identity(identity) if identity else None
                    fresh.upsert_node(identity_key=identity, node=node)
                    if previous_id is not None and previous_id != node.node_id:
                        # Keep the one canonical rule (smallest node_id) for an
                        # identity this node shares with another node.
                        fresh.set_identity_canonical(identity, min(previous_id, node.node_id))
                return
            identity = str(row.get("identity_key") or "") or None
            previous_id = fresh.get_node_id_by_identity(identity) if identity else None
            node_ids.add(node.node_id)
            fresh.upsert_node(identity_key=identity, node=node)
            if previous_id is not None:
                # Two durable nodes share one identity. Both are real rows with
                # their own edges, so both stay in the cache; the identity
                # resolves to the lexically smallest node_id -- the same rule
                # as the durable lookup (NODE_BY_IDENTITY_CYPHER) and the
                # dedupe repair (scripts/repair_substrate_duplicate_identities.py),
                # so every writer converges on one node instead of minting a
                # third. Before 2026-10-14 this raised and failed the whole
                # scan, which left the cache empty at boot, so the next ingest
                # missed every identity and duplicated all of them again.
                duplicate_identities[identity] = duplicate_identities.get(identity, 1) + 1
                fresh.set_identity_canonical(identity, min(previous_id, node.node_id))

        def add_edge(row, edge):
            nonlocal rows_seen
            rows_seen += 1
            for endpoint in (edge.source, edge.target):
                node = fresh.get_node_by_id(endpoint.node_id)
                if node is None or node.node_kind != endpoint.node_kind:
                    # #3512: one edge read back twice, once through a phantom
                    # adjacency entry pointing at an unrelated node of another
                    # kind. Also an edge written after the node pass read its
                    # endpoint. Skip the edge, never the whole graph.
                    note_anomaly("bad_endpoint_edge", edge.edge_id, endpoint.node_id)
                    return
            identity = str(row.get("identity_key") or self._edge_identity(edge))
            # An identity key is the edge's own source|predicate|target, or that with
            # a word in front (the materializer's "provenance|..."). Only the true copy
            # fits it; a phantom does not. How much of the key it explains is compared,
            # because with a "|" inside a node id a shorter wrong edge can fit the end.
            def fit(candidate: SubstrateEdgeV1) -> int:
                own = self._edge_identity(candidate)
                return len(own) if identity == own or identity.endswith(f"|{own}") else 0

            ends = tuple(row.get(key) for key in ("object_id", "source_object_id", "target_object_id"))

            def displaces(held: SubstrateEdgeV1) -> bool:
                """Both carry this key; the held edge has the wrong ends, this one the right ones.
                Two edges with different keys are different relations: keep the first."""
                if edge_keys[held.edge_id] != identity:
                    return False
                mine, other = fit(edge), fit(held)
                if not mine and not other:
                    # "projection|<assertion id>" does not name the ends, so the key cannot
                    # settle it. One edge read twice then keeps the ends with the lower object
                    # ids: a rule, so that the relation does not change with the read order.
                    # It is a guess at the true copy (right for edge 49282, the live case).
                    held_ends = edge_ends[held.edge_id]
                    if None in ends or None in held_ends or ends[0] != held_ends[0] or ends >= held_ends:
                        return False
                elif mine <= other:
                    return False
                fresh._edges.pop(held.edge_id, None)
                if fresh.get_edge_id_by_identity(identity) == held.edge_id:
                    fresh._edge_identity_index.pop(identity, None)
                edge_ids.discard(held.edge_id)
                return True

            if edge.edge_id in edge_ids:
                note_anomaly("duplicate_edge_id", edge.edge_id)
                if not displaces(fresh.get_edge_by_id(edge.edge_id)):
                    return
            previous_id = fresh.get_edge_id_by_identity(identity)
            if previous_id is not None:
                previous = fresh.get_edge_by_id(previous_id)
                if (previous.source != edge.source or previous.target != edge.target
                        or previous.predicate != edge.predicate):
                    # One identity on two different relations (issue #5919: a
                    # phantom copy of edge 115456 held the key when the real
                    # relation was written again). An identity must never
                    # resolve to the wrong edge, so only one is kept.
                    note_anomaly("incompatible_edge_identity", edge.edge_id, previous_id)
                    if not displaces(previous):
                        return
                    previous_id = None
                else:
                    progress["edge_identity_aliases"] += 1
            edge_ids.add(edge.edge_id)
            edge_keys[edge.edge_id] = identity
            edge_ends[edge.edge_id] = ends
            fresh.upsert_edge(identity_key=identity, edge=edge)
            if previous_id is not None and previous_id < edge.edge_id:
                # Preserve all parallel edges, with a stable representative for
                # the historical one-ID lookup API (not a uniqueness claim).
                fresh.upsert_edge(identity_key=identity, edge=previous)

        edge_keys: dict[str, str] = {}
        edge_ends: dict[str, tuple[Any, ...]] = {}
        # Skipped nodes by node_id, and by object id for those that have no node_id.
        skipped_nodes: set[str] = set()
        skipped_objects: set[int] = set()
        refused_ids: set[str] = set()
        skipped = {"nodes": 0, "edges": 0}
        node_rows = edge_rows = lost_edges = 0
        try:
            for row, node in self._scan_pages(
                match="MATCH (n:SubstrateNode)", where="n.payload_json IS NULL",
                alias="n", returns=_return_clause("n", NATIVE_NODE_RETURN_FIELDS),
                fields=NATIVE_NODE_RETURN_FIELDS, progress=progress,
                decode=_decode_native_node, tolerate_refused=True,
            ):
                node_rows += 1
                if isinstance(node, _RefusedRow) or node is _UNKNOWN_SHAPE:
                    if row.get("node_id") in (None, "", "None"):
                        skipped_objects.add(row.get("object_id"))
                    else:
                        skipped_nodes.add(str(row["node_id"]))
                if isinstance(node, _RefusedRow):
                    refused_ids.add(str(row.get("node_id")))
                    note_refused("refused_node", row, "node_id", node.reason)
                    continue
                if node is _UNKNOWN_SHAPE:
                    # A kind newer than this code: skip it (and, below, its edges).
                    # Also a node that lost every property (issue #5919).
                    skipped["nodes"] += 1
                    if len(skipped_sample) < self._INTEGRITY_SAMPLE_SIZE:
                        skipped_sample.append(f"{_row_ref(row, 'node_id')} node_kind={_shown(row.get('node_kind'))}")
                    continue
                add_node(row, node)
            for row, node in self._scan_pages(
                match="MATCH (n:SubstrateNode)", where="n.payload_json IS NOT NULL",
                alias="n", returns="n.payload_json AS payload_json, n.identity_key AS identity_key",
                fields=("payload_json", "identity_key"), progress=progress,
                decode=lambda row: NODE_ADAPTER.validate_json(row["payload_json"]),
            ):
                if node.node_kind not in DURABLE_NODE_KINDS:
                    raise ValueError("unsupported legacy node kind")
                if node.node_id in node_ids:
                    # A legacy payload row next to a native node with the same
                    # node_id: the native row is the truth. The stale payload
                    # must neither win the cache nor be upserted over the
                    # native node (the 2026-07-18 clobber); it is only deleted.
                    rows_seen += 1
                    note_anomaly("legacy_payload_twin", node.node_id)
                    legacy_twins.append(node.node_id)
                    continue
                add_node(row, node)
                legacy_nodes.append(row)
            # A skipped row can share its node_id with a good twin; that twin keeps its edges.
            skipped_nodes -= node_ids

            def endpoint_state(row, end: str) -> str:
                node_id = row.get(f"{end}_id")
                if node_id in (None, "", "None"):
                    # Excused only when it is one of the nameless nodes the node pass
                    # skipped. Any other missing id is a broken read.
                    return "lost" if row.get(f"{end}_object_id") in skipped_objects else "unexplained"
                if str(node_id) not in skipped_nodes:
                    return "ok"
                return "lost" if str(node_id) in refused_ids else "unknown_kind"

            def decode_native_edge(row):
                if not edge_row_is_known(row):
                    return _UNKNOWN_SHAPE
                ends = {endpoint_state(row, "source"), endpoint_state(row, "target")}
                if "unexplained" in ends:
                    raise _UndecodableRow("invalid durable edge: an endpoint has no node_id")
                if "lost" in ends:
                    return _LOST_ENDPOINT
                if "unknown_kind" in ends:
                    return _UNKNOWN_SHAPE
                edge = decode_edge(row)
                if edge is None:
                    raise _UndecodableRow("invalid durable edge: no edge_id")
                return edge

            for row, edge in self._scan_pages(
                match="MATCH (source:SubstrateNode)-[e]->(target:SubstrateNode)",
                where="e.substrate_edge = true AND e.payload_json IS NULL", alias="e",
                returns=_edge_hydrate_return_clause(NATIVE_EDGE_RETURN_FIELDS)
                + ", id(source) AS source_object_id, id(target) AS target_object_id",
                fields=(*NATIVE_EDGE_RETURN_FIELDS, "source_object_id", "target_object_id"),
                progress=progress, decode=decode_native_edge,
                tolerate_refused=True,
            ):
                edge_rows += 1
                if isinstance(edge, _RefusedRow):
                    note_refused("refused_edge", row, "edge_id", edge.reason)
                    continue
                if edge is _UNKNOWN_SHAPE or edge is _LOST_ENDPOINT:
                    skipped["edges"] += 1
                    lost_edges += edge is _LOST_ENDPOINT
                    continue
                add_edge(row, edge)
            for row, edge in self._scan_pages(
                match="MATCH ()-[e]->()", where="e.payload_json IS NOT NULL", alias="e",
                returns="e.payload_json AS payload_json, e.identity_key AS identity_key",
                fields=("payload_json", "identity_key"), progress=progress,
                decode=lambda row: SubstrateEdgeV1.model_validate_json(row["payload_json"]),
            ):
                add_edge(row, edge)
                legacy_edges.append(row)
            # Refused nodes and refused edges each have a budget of their own: a
            # large edge count must not make room for a graph missing half its nodes.
            for kind, read in (("node", node_rows), ("edge", edge_rows)):
                bad = anomalies.get(f"refused_{kind}", 0)
                if bad > min(max(self._INTEGRITY_ANOMALY_FLOOR, self._INTEGRITY_ANOMALY_FRACTION * read), read / 2):
                    raise ValueError(f"integrity anomalies over budget: {bad} of {read} {kind}s refused "
                                     f"(sample: {'; '.join(refused)})")
            # The edges of a refused node are skipped outside the budget, so one bad
            # node with many edges cannot stop the load. A graph that loses most of
            # its edges that way is still not a good copy.
            if lost_edges > max(self._INTEGRITY_ANOMALY_FLOOR, edge_rows / 2):
                raise ValueError(f"most edges end at a refused node: {lost_edges} of {edge_rows} edges "
                                 f"(sample: {'; '.join(refused)})")
            # A few corrupt rows are skipped and counted; many mean the scan
            # itself is broken (a poisoned plan shifting columns makes every
            # edge's endpoint kind wrong), and an edgeless cache must not read
            # as a good refresh.
            # The floor alone would let a small graph whose every edge is bad
            # pass, so more than half the rows bad also fails.
            anomaly_total = sum(anomalies.values())
            budget = max(self._INTEGRITY_ANOMALY_FLOOR, self._INTEGRITY_ANOMALY_FRACTION * rows_seen)
            budget = min(budget, rows_seen / 2)
            if anomaly_total > budget:
                raise ValueError(
                    f"integrity anomalies over budget: {anomaly_total} > {budget:.0f} "
                    f"({', '.join(f'{k}={v}' for k, v in sorted(anomalies.items()))}; "
                    f"sample: {'; '.join(refused + anomaly_samples)})"
                )
            # Replay and swap are one atomic step under _cache_lock: every
            # local write since the scan began is in the journal, and no new
            # one can land until the swap is done, so the swapped cache holds
            # the scan plus every local write and is current as of
            # _write_generation. A write landing between a bare replay and the
            # swap would otherwise go into the old cache and be dropped.
            with self._cache_lock:
                journal, self._scan_journal = self._scan_journal or [], None
                for kind, identity_key, obj, skip_keys in journal:
                    if kind == "node":
                        self._apply_node_to_cache(fresh, identity_key, obj, skip_keys)
                    elif kind == "dynamics":
                        write, applied = obj
                        self._apply_dynamics_to_cache(fresh, write, applied)
                    elif all(fresh.get_node_by_id(end.node_id) is not None
                             for end in (obj.source, obj.target)):
                        fresh.upsert_edge(identity_key=identity_key, edge=obj)
                    # else: an endpoint is gone from the fresh scan (deleted
                    # elsewhere mid-scan); never cache an edge to a missing node.
                self._cache = fresh
                self._last_snapshot_generation = self._write_generation
                self.hydrate_replayed_writes_total += len(journal)
        except Exception as exc:
            with self._cache_lock:
                self._scan_journal = None
            logger.warning("falkor_substrate_hydrate_failed error=%s", exc)
            self.hydrate_failed_total += 1
            self.last_hydrate_ok = False
            self.last_scan_receipt = CompleteScanReceipt(
                started_at=started, finished_at=datetime.now(timezone.utc).isoformat(),
                complete=False, stale=True, node_count=len(node_ids), edge_count=len(edge_ids),
                pages_read=progress["pages"],
                last_successful_refresh_at=self._last_successful_refresh_at,
                reason=str(exc), edge_identity_aliases=progress["edge_identity_aliases"],
                integrity_anomalies=dict(anomalies),
            )
            # Failed scan: the kept cache is the last good one, so its own
            # skipped count is the right one to subtract.
            self._record_node_count_gap(
                self.hydrate_skipped_unknown_nodes + self.hydrate_integrity_anomalies.get("refused_node", 0))
            self._maybe_log_hydrate_stats()
            return

        self.last_hydrate_ok = True
        self.hydrate_ok_total += 1
        self.hydrate_duplicate_node_identities = len(duplicate_identities)
        if duplicate_identities:
            sample = sorted(duplicate_identities.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            logger.warning(
                "falkor_substrate_hydrate_duplicate_identities graph=%s identities=%d extra_nodes=%d sample=%s",
                self._cfg.graph_name, len(duplicate_identities),
                sum(count - 1 for count in duplicate_identities.values()),
                # The kept node, not the key: a concept's key holds its label.
                "; ".join(f"{_shown(fresh.get_node_id_by_identity(key))} x{count}" for key, count in sample),
            )
        self.hydrate_integrity_anomalies = dict(anomalies)
        if refused:
            # By name: nobody can look at a row they are only told the count of.
            logger.warning(
                "falkor_substrate_hydrate_refused_rows graph=%s nodes=%d edges=%d sample=%s",
                self._cfg.graph_name, anomalies.get("refused_node", 0), anomalies.get("refused_edge", 0),
                "; ".join(refused),
            )
        if anomalies:
            logger.warning(
                "falkor_substrate_hydrate_integrity_anomalies graph=%s %s sample=%s",
                self._cfg.graph_name,
                " ".join(f"{kind}={count}" for kind, count in sorted(anomalies.items())),
                "; ".join(anomaly_samples),
            )
        self.hydrate_skipped_unknown_nodes = skipped["nodes"]
        self.hydrate_skipped_unknown_edges = skipped["edges"]
        if skipped["nodes"] or skipped["edges"]:
            logger.warning("falkor_substrate_hydrate_skipped_unknown_shapes nodes=%d edges=%d sample=%s",
                           skipped["nodes"], skipped["edges"], "; ".join(skipped_sample))
        self.last_hydrate_node_count = len(node_ids)
        finished = datetime.now(timezone.utc).isoformat()
        self._last_snapshot_at = time.monotonic()
        self._last_successful_refresh_at = finished
        self.last_scan_receipt = CompleteScanReceipt(
            started_at=started, finished_at=finished, complete=True, stale=False,
            node_count=len(node_ids), edge_count=len(edge_ids), pages_read=progress["pages"],
            last_successful_refresh_at=finished,
            edge_identity_aliases=progress["edge_identity_aliases"],
            duplicate_node_identities=len(duplicate_identities),
            integrity_anomalies=dict(anomalies),
        )
        self._record_node_count_gap(skipped["nodes"] + anomalies.get("refused_node", 0))
        self._maybe_log_hydrate_stats()
        if not getattr(self._client, "read_only", False):
            for node_id in legacy_twins:
                try:
                    self._delete_orphaned_legacy_node_duplicate(node_id)
                except Exception as exc:  # noqa: BLE001 - retried on the next refresh
                    logger.warning("falkor_substrate_legacy_twin_delete_failed node_id=%s error=%s", node_id, exc)
            self._migrate_legacy_payload_nodes(legacy_nodes)
            self._migrate_legacy_payload_edges(legacy_edges)

    _HYDRATE_STATS_LOG_INTERVAL_SEC = 300.0

    def _record_node_count_gap(self, skipped_unknown_nodes: int = 0) -> None:
        """Compare the in-memory node count with the durable graph's (#3455).

        A failed refresh keeps the last good cache, and a process that never
        refreshed holds only its own writes, so readers can run on a partial
        graph while nothing complains (#3455: 40 cached nodes vs 15,355
        durable). One cheap count per refresh; the gap rides on the scan
        receipt and the stats line, and a large gap logs a warning every
        refresh until it closes. Nodes of kinds newer than this reader are
        skipped on purpose and are subtracted, so an old reader next to a newer
        writer does not alarm forever. A count error leaves the gap None."""
        with self._cache_lock:
            cache_nodes = len(self._cache._nodes)
        durable = None
        try:
            rows = _normalize_rows(self._client.graph_query(DURABLE_NODE_COUNT_CYPHER, {}))
            value = rows[0].get("node_count") if rows else None
            durable = int(value) if value is not None else None
        except Exception as exc:  # noqa: BLE001
            logger.debug("falkor_substrate_node_count_failed error=%s", exc)
        gap = durable - cache_nodes - skipped_unknown_nodes if durable is not None else None
        self.last_durable_node_count, self.last_node_count_gap = durable, gap
        if self.last_scan_receipt is not None:
            self.last_scan_receipt = replace(
                self.last_scan_receipt, durable_node_count=durable, node_count_gap=gap,
                plan_cache_retries=self.hydrate_plan_cache_retries_total,
            )
        if gap is not None and gap > max(self._NODE_GAP_ALARM_FLOOR,
                                         self._NODE_GAP_ALARM_FRACTION * durable):
            logger.warning(
                "falkor_substrate_hydrate_node_gap graph=%s durable_nodes=%d cache_nodes=%d gap=%d "
                "last_hydrate_ok=%s skipped_unknown_nodes=%d",
                self._cfg.graph_name, durable, cache_nodes, gap, self.last_hydrate_ok,
                skipped_unknown_nodes,
            )

    def _maybe_log_hydrate_stats(self) -> None:
        """Cumulative refresh success/failure counts, at most every 5 min, so
        the success rate is readable from logs without a line per refresh."""
        now = time.monotonic()
        if (self._hydrate_stats_logged_at is not None
                and now - self._hydrate_stats_logged_at < self._HYDRATE_STATS_LOG_INTERVAL_SEC):
            return
        self._hydrate_stats_logged_at = now
        logger.info(
            "falkor_substrate_hydrate_stats graph=%s ok_total=%d failed_total=%d replayed_writes_total=%d "
            "duplicate_identities=%d identity_durable_lookups=%d identity_durable_hits=%d "
            "plan_cache_retries=%d plan_cache_recovered=%d node_count_gap=%s integrity_anomalies=%d "
            "refused_nodes=%d refused_edges=%d",
            self._cfg.graph_name, self.hydrate_ok_total, self.hydrate_failed_total,
            self.hydrate_replayed_writes_total, getattr(self, "hydrate_duplicate_node_identities", 0),
            getattr(self, "identity_durable_lookups_total", 0), getattr(self, "identity_durable_hits_total", 0),
            getattr(self, "hydrate_plan_cache_retries_total", 0),
            getattr(self, "hydrate_plan_cache_recovered_total", 0),
            getattr(self, "last_node_count_gap", None),
            sum(getattr(self, "hydrate_integrity_anomalies", {}).values()),
            getattr(self, "hydrate_integrity_anomalies", {}).get("refused_node", 0),
            getattr(self, "hydrate_integrity_anomalies", {}).get("refused_edge", 0),
        )

    @staticmethod
    def _cache_upsert_keep_canonical(
        cache: InMemorySubstrateGraphStore, identity_key: str | None, node: BaseSubstrateNodeV1,
    ) -> None:
        """Cache a node without moving a duplicated identity off its canonical.

        The in-memory store points an identity at whichever node was written
        last. With duplicates still in the graph (pre-repair), a write to a
        larger-id copy would re-point the identity at it, and new runs would
        then merge into a different copy than the durable lookup and the
        repair pick (review finding 2026-10-14). Smallest node_id stays put."""
        previous = cache.get_node_id_by_identity(identity_key) if identity_key else None
        cache.upsert_node(identity_key=identity_key, node=node)
        if (identity_key and previous and previous != node.node_id
                and previous < node.node_id and cache.get_node_by_id(previous) is not None):
            cache.set_identity_canonical(identity_key, previous)

    @staticmethod
    def _apply_node_to_cache(
        cache: InMemorySubstrateGraphStore,
        identity_key: str | None,
        node: BaseSubstrateNodeV1,
        skip_metadata_keys: frozenset[str] | None,
    ) -> None:
        """Cache half of upsert_node; also replays journaled writes onto a
        freshly scanned cache, merging skipped keys against that cache.

        Mirrors the durable MERGE's ON CREATE / ON MATCH split: when the cache
        already holds the node (the durable write matched), the tick-owned
        pressure/dormancy properties and any skipped activation state keep the
        cached values, exactly as the graph keeps its own."""
        cache_node = node
        existing_cached = cache.get_node_by_id(node.node_id)
        merged_metadata = dict(node.metadata or {})
        update: dict[str, Any] = {}
        if skip_metadata_keys:
            existing_metadata = (existing_cached.metadata or {}) if existing_cached is not None else {}
            for key in skip_metadata_keys:
                if key in ("activation", "recency_score"):
                    continue  # signals, not metadata; handled below
                if key in existing_metadata:
                    merged_metadata[key] = existing_metadata[key]
                else:
                    # No cached copy to fall back on -- an honest "unknown"
                    # (key absent) beats caching this caller's own unverified
                    # guess for a field it doesn't own. Review finding
                    # 2026-07-29: without this, a cache miss (e.g. mid-
                    # rehydrate) would leave the LOCAL cache holding the
                    # caller's copy for a field the durable Cypher write
                    # deliberately skipped -- cache/durable divergence until
                    # the next generation-triggered rehydrate.
                    merged_metadata.pop(key, None)
        if existing_cached is not None:
            existing_metadata = existing_cached.metadata or {}
            if node.node_kind == "concept":
                for key in TICK_OWNED_NODE_PROPERTIES:
                    if key in existing_metadata:
                        merged_metadata[key] = existing_metadata[key]
                    else:
                        merged_metadata.pop(key, None)
            skipped_signals = {"activation", "recency_score"} & set(skip_metadata_keys or ())
            if skipped_signals:
                cached_activation = existing_cached.signals.activation
                update["signals"] = node.signals.model_copy(
                    update={
                        "activation": node.signals.activation.model_copy(
                            update={key: getattr(cached_activation, key) for key in skipped_signals}
                        )
                    }
                )
        if skip_metadata_keys or existing_cached is not None:
            update["metadata"] = merged_metadata
            cache_node = node.model_copy(update=update)
        # skip_metadata_keys=None: the merge above already applied the
        # Falkor-specific semantics (pop on miss), which differ from the
        # in-memory store's (keep on miss).
        FalkorSubstrateStore._cache_upsert_keep_canonical(cache, identity_key, cache_node)

    def _migrate_legacy_payload_nodes(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            payload = row.get("payload_json")
            if not payload:
                continue
            try:
                node = NODE_ADAPTER.validate_json(payload)
            except Exception:
                logger.warning("falkor_substrate_legacy_node_invalid")
                continue
            if getattr(node, "node_kind", None) not in DURABLE_NODE_KINDS:
                logger.warning(
                    "falkor_substrate_legacy_node_skipped node_kind=%s node_id=%s",
                    getattr(node, "node_kind", None),
                    getattr(node, "node_id", None),
                )
                continue
            identity = row.get("identity_key")
            identity_key = str(identity) if identity else None
            # Seed cache first so a transient rewrite failure cannot empty Atlas.
            with self._cache_lock:
                self._cache.upsert_node(identity_key=identity_key, node=node)
            try:
                # Rewrite to native properties. Until #3512 upsert_node()'s
                # MERGE keyed on (SubstrateNode:<type-label> {node_id}), a
                # pattern this legacy row (SubstrateNode only) never matched,
                # so the write landed on a *different* node (or created one).
                # It now keys on (SubstrateNode {node_id}), which converts a
                # lone legacy row in place but would also match BOTH rows of a
                # legacy + canonical pair and strip payload_json from both,
                # leaving a durable twin. So the legacy twin of an existing
                # canonical node is deleted FIRST, then the upsert writes this
                # row's data onto the canonical node. Confirmed
                # live (2026-07-18): the old order left a permanent orphaned duplicate
                # for every node this path ever touched -- the orphaned row's
                # payload_json got re-parsed and re-clobbered the canonical
                # node's real data on every subsequent hydrate, forever
                # (this is what silently reverted PR #1173's golden-concept
                # salience fix within one restart cycle). It also cascaded
                # into duplicate edges: an edge's own MERGE binds its
                # source/target via the bare `:SubstrateNode` label, which is
                # ambiguous between the legacy and canonical node rows until
                # the legacy one is gone -- confirmed live, one relationship
                # existed as 4 near-identical copies (one per source/target
                # duplicate-row combination).
                self._delete_orphaned_legacy_node_duplicate(node.node_id)
                self.upsert_node(identity_key=identity_key, node=node)
                logger.info(
                    "falkor_substrate_legacy_node_migrated node_id=%s identity_key=%s",
                    node.node_id,
                    identity_key or "",
                )
            except Exception as exc:
                logger.warning(
                    "falkor_substrate_legacy_node_migrate_failed node_id=%s error=%s",
                    getattr(node, "node_id", None),
                    exc,
                )

    def _delete_orphaned_legacy_node_duplicate(self, node_id: str) -> None:
        """Remove any SubstrateNode sharing `node_id` that still carries a
        legacy payload_json, but only when a canonical (native, no
        payload_json) node with that `node_id` already exists. Runs BEFORE the
        migration upsert (see the comment in `_migrate_legacy_payload_nodes`).

        A lone legacy row (no canonical twin) is left alone here; the upsert
        that follows converts it in place. The canonical node never matches
        `payload_json IS NOT NULL`, so it is never deleted. `DETACH DELETE` also
        removes any relationships still attached to the orphaned row, which
        is what cleans up the cascaded duplicate-edge side effect described
        above without needing separate edge-dedup logic.

        Deliberately does not catch its own exceptions: a failed cleanup
        reproduces exactly the bug this method exists to fix (an orphaned
        row that keeps re-clobbering the canonical node on every future
        hydrate), so it must be indistinguishable from any other migration
        failure to the caller -- letting it propagate into
        `_migrate_legacy_payload_nodes`'s existing `except` block means it's
        logged as `falkor_substrate_legacy_node_migrate_failed`, not
        silently swallowed under a `..._migrated` success log line.
        """
        self._client.graph_query(
            "MATCH (c:SubstrateNode {node_id: $node_id}) WHERE c.payload_json IS NULL "
            "WITH count(c) AS canonical WHERE canonical > 0 "
            "MATCH (n:SubstrateNode {node_id: $node_id}) "
            "WHERE n.payload_json IS NOT NULL "
            "DETACH DELETE n",
            {"node_id": node_id},
        )

    def _migrate_legacy_payload_edges(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            payload = row.get("payload_json")
            if not payload:
                continue
            try:
                edge = SubstrateEdgeV1.model_validate_json(payload)
            except Exception:
                logger.warning("falkor_substrate_legacy_edge_invalid")
                continue
            identity = row.get("identity_key") or self._edge_identity(edge)
            with self._cache_lock:
                representative_id = self._cache.get_edge_id_by_identity(str(identity))
                representative = self._cache.get_edge_by_id(representative_id) if representative_id else None
                self._cache.upsert_edge(identity_key=str(identity), edge=edge)
            try:
                self.upsert_edge(identity_key=str(identity), edge=edge)
                logger.info(
                    "falkor_substrate_legacy_edge_migrated edge_id=%s identity_key=%s",
                    edge.edge_id,
                    identity,
                )
            except Exception as exc:
                logger.warning(
                    "falkor_substrate_legacy_edge_migrate_failed edge_id=%s error=%s",
                    edge.edge_id,
                    exc,
                )

            finally:
                # Native rewriting must not change the lookup selected by the
                # validated staging scan, including when rewriting fails.
                if representative is not None and representative.edge_id < edge.edge_id:
                    with self._cache_lock:
                        self._cache.upsert_edge(identity_key=str(identity), edge=representative)

    @staticmethod
    def _edge_identity(edge: SubstrateEdgeV1) -> str:
        return f"{edge.source.node_id}|{edge.predicate}|{edge.target.node_id}"

    def get_node_by_id(self, node_id: str) -> BaseSubstrateNodeV1 | None:
        return self._cache.get_node_by_id(node_id)

    def get_edge_by_id(self, edge_id: str) -> SubstrateEdgeV1 | None:
        return self._cache.get_edge_by_id(edge_id)

    def get_node_id_by_identity(self, identity_key: str) -> str | None:
        """Cache first, then the durable graph.

        The cache is not proof of absence: it can be partial (a failed or
        not-yet-run hydrate, another process's write since the last refresh).
        Callers such as the materializer treat ``None`` as "create a new node",
        and topic-foundry mints a fresh run-scoped node_id every run, so a
        cache-only miss durably duplicated the identity -- 1,237 identities
        (14,022 nodes) on orion_substrate_aitown and 1,109 (4,640) on
        orion_substrate_self by 2026-10-14. A durable hit is loaded into the
        cache so the caller's follow-up ``get_node_by_id`` finds it.
        """
        cached = self._cache.get_node_id_by_identity(identity_key)
        if cached or not identity_key:
            return cached
        return self._durable_node_id_by_identity(str(identity_key))

    def _durable_node_id_by_identity(self, identity_key: str) -> str | None:
        self.identity_durable_lookups_total += 1
        try:
            raw = self._client.graph_query(NODE_BY_IDENTITY_CYPHER, {"identity_key": identity_key})
            rows = _normalize_rows(raw, fields=NATIVE_NODE_RETURN_FIELDS)
        except Exception as exc:  # noqa: BLE001 - a lookup must not break the caller's write path
            logger.warning(
                "falkor_substrate_identity_lookup_failed graph=%s identity_key=%s error=%s",
                self._cfg.graph_name, identity_key, exc,
            )
            return None
        # Same canonical rule as hydrate and the dedupe repair: smallest
        # node_id. Filtered and sorted here too, not only in Cypher, so a
        # client that ignores WHERE/ORDER BY cannot pick a different node.
        matches = sorted(
            (row for row in rows
             if row.get("identity_key") == identity_key and row.get("node_id") and node_row_is_known(row)),
            key=lambda row: str(row["node_id"]),
        )
        for row in matches:
            try:
                node = decode_node(row)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "falkor_substrate_identity_lookup_undecodable node_id=%s error=%s",
                    _shown(row.get("node_id")), _refusal_reason(exc),
                )
                continue
            with self._cache_lock:
                if self._cache.get_node_by_id(node.node_id) is None:
                    self._cache.upsert_node(identity_key=identity_key, node=node)
                    if self._scan_journal is not None:
                        # A hydrate is mid-scan and may already have passed
                        # this row; journal it so the swap keeps it and the
                        # caller's follow-up get_node_by_id still finds it.
                        self._scan_journal.append(("node", identity_key, node, None))
                else:
                    self._cache.set_identity_canonical(identity_key, node.node_id)
            self.identity_durable_hits_total += 1
            return node.node_id
        return None

    def get_identity_key_by_node_id(self, node_id: str) -> str | None:
        return self._cache.get_identity_key_by_node_id(node_id)

    def get_edge_id_by_identity(self, identity_key: str) -> str | None:
        return self._cache.get_edge_id_by_identity(identity_key)

    def upsert_node(
        self,
        *,
        identity_key: str | None,
        node: BaseSubstrateNodeV1,
        skip_metadata_keys: frozenset[str] | None = None,
    ) -> None:
        """``skip_metadata_keys`` (raw ``node.metadata`` key names, e.g.
        ``falkor_codec.EXTERNALLY_OWNED_METADATA_KEYS``) excludes those keys
        from BOTH the Cypher SET clause (so an existing value on the graph is
        left untouched, not overwritten with this call's copy) AND the local
        in-process cache update (so the cache doesn't diverge from the graph
        by caching this call's stale copy instead of the real value already
        there). Confirmed live 2026-07-29 as a real bug, not theoretical: a
        caller with no reason to know the current value of a field it
        doesn't own (SubstrateDynamicsEngine.tick() re-persisting
        `prediction_error` purely because activation decay triggered its
        write guard) durably clobbered a different writer's fresh values --
        `node:substrate.bus_synaptic` frozen at `prediction_error=1.0` for
        3+ hours despite the real writer succeeding every 30s the whole
        time, which independently caused false "Bus Anomaly Detected"
        alerts via orion-equilibrium-service's own poll of the same frozen
        value. See falkor_codec.EXTERNALLY_OWNED_METADATA_KEYS's docstring
        for the full trace.

        ``skip_metadata_keys`` may also name ``falkor_codec.ACTIVATION_STATE_KEYS``
        (``activation``, ``recency_score``, ``activation_decayed_at``) for a
        writer that does not own the node's activation. Skipped keys are still
        set when this call creates the node (ON CREATE); only an existing
        node's values are left alone (ON MATCH). The tick-owned
        pressure/dormancy properties (``falkor_codec.TICK_OWNED_NODE_PROPERTIES``)
        are always ON CREATE only.

        The skip-preserving merge read, the cache write and the
        ``_write_generation`` bump run together under ``_cache_lock`` after the
        durable write, so a concurrent writer or a snapshot cache swap cannot
        interleave between them (2026-10-06, turn-latency L2).
        """
        # Derived from the codec's DURABLE_NODE_KINDS rather than repeating the
        # tuple: these two guards were separate hardcoded copies of the same
        # list, so widening one without the other would swap a clear rejection
        # for a confusing encode error one frame deeper.
        if getattr(node, "node_kind", None) not in DURABLE_NODE_KINDS:
            raise ValueError(
                f"FalkorSubstrateStore durable writes support {', '.join(DURABLE_NODE_KINDS)} nodes only; "
                f"got node_kind={getattr(node, 'node_kind', None)!r}"
            )
        # activation_decayed_at is a typed durable property (one ISO string),
        # not free-form metadata: keep it out of the metadata key-count cap so
        # a node already carrying 16 keys can't have its stamp trimmed -- a
        # trimmed stamp would be re-filled from observed_at below and bring
        # back the compounding decay every tick.
        #
        # A write that doesn't carry the stamp (concept_induction's blind
        # re-save, the seed loader, the materializer's fresh-node branch) is
        # stamped with its own observed_at: its activation is taken to be valid
        # as of its observation, so the next since_last tick decays it by its
        # real age once. Leaving the older durable stamp in place instead would
        # treat a stale, undecayed value as fresh as of that stamp and hold it
        # there indefinitely under repeated re-saves.
        decay_stamp = (node.metadata or {}).get(ACTIVATION_DECAYED_AT_KEY)
        if decay_stamp is None:
            decay_stamp = node.temporal.observed_at.isoformat()
        node = _with_sanitized_metadata(
            node.model_copy(
                update={
                    "metadata": {
                        k: v for k, v in (node.metadata or {}).items() if k != ACTIVATION_DECAYED_AT_KEY
                    }
                }
            )
        )
        node = node.model_copy(
            update={"metadata": {**(node.metadata or {}), ACTIVATION_DECAYED_AT_KEY: decay_stamp}}
        )
        skip_encoded_keys: set[str] = set()
        if skip_metadata_keys:
            # Translate raw metadata keys into the encoded Cypher property
            # names actually present in the SET clause -- contributing_turn_ids
            # becomes contributing_turn_ids_json only once
            # encode_node_properties() runs (see _dynamics_properties_from_metadata,
            # and test_externally_owned_metadata_keys_translation_matches_real_encoding
            # for the drift guard on this translation). List-typed keys get a
            # _json suffix (JSON_SUFFIXED_EXTERNALLY_OWNED_METADATA_KEYS,
            # falkor_codec.py -- the single source of truth, not duplicated
            # here as a hardcoded ternary, after that exact drift already
            # happened once: 2026-08-11, adding prediction_error_evidence_
            # event_ids to EXTERNALLY_OWNED_METADATA_KEYS without updating a
            # then-hardcoded ternary here reproduced the stale-clobber bug
            # this whole mechanism exists to prevent, caught only by the
            # drift-guard test below, not by inspection). Scalar-typed keys
            # (e.g. prediction_error) keep their raw name.
            for key in skip_metadata_keys:
                skip_encoded_keys.add(
                    f"{key}_json"
                    if key in JSON_SUFFIXED_EXTERNALLY_OWNED_METADATA_KEYS
                    else key
                )

        params = encode_node_properties(node, identity_key)
        label = node_label_for_kind(str(node.node_kind))
        # ON CREATE sets everything, so a new node starts complete. ON MATCH
        # leaves alone (a) properties this caller said it does not own
        # (skip_metadata_keys) and (b) the tick-owned pressure/dormancy
        # properties, which only update_node_dynamics writes on an existing
        # node -- a whole-node upsert from any other writer used to reset them
        # to its model's defaults or to a stale carried-forward copy
        # (2026-10-12, the remaining lost-update writer after PR #2617).
        create_assignments = _set_assignments("n", params, skip={"node_id"})
        # node_id is set on a match too. It looks redundant, but the MERGE finds
        # its node through the index, and an index entry can outlive the
        # node's own properties: on 2026-12-24 a node that had lost all of them
        # was matched here and got every property back except its id, and every
        # reload then refused it (issue #5919).
        match_assignments = _set_assignments(
            "n", params, skip=skip_encoded_keys | TICK_OWNED_NODE_PROPERTIES
        )
        # MERGE on SubstrateNode + node_id alone (the indexed identity), then
        # set the type label. A typed MERGE pattern also requires the type
        # label to match, so it minted a second node with the same node_id
        # whenever the existing one lacked that label: the bare placeholder
        # an edge MERGE creates, or a node whose label bit FalkorDB dropped
        # (#3512, live 2026-11-24: aitown node 49919 read Concept from
        # labels() but was absent from the Concept label scan, so every write
        # since landed on twin 50246 and hydrate failed on 'duplicate node_id').
        cypher = (
            "MERGE (n:SubstrateNode {node_id: $node_id}) "
            f"ON CREATE SET {create_assignments} "
            f"ON MATCH SET {match_assignments} "
            f"SET n:{label} "
            "REMOVE n.payload_json "
            # Return what the graph now holds, so the cache stores the durable
            # truth: on ON MATCH the graph kept values (pressure, dormancy,
            # skipped keys) this caller's model does not carry, and a cache miss
            # here (node written by another process since the last hydrate)
            # would otherwise cache the caller's defaults -- and the tick's
            # compare-and-set would then expect an activation the graph does
            # not hold (review finding 2026-10-12).
            "RETURN " + _return_clause("n", NATIVE_NODE_RETURN_FIELDS)
        )
        try:
            raw = self._client.graph_query(cypher, params)
        except Exception as exc:
            logger.error("falkor_substrate_upsert_node_failed node_id=%s error=%s", node.node_id, exc)
            raise
        durable = self._decode_written_node(raw, node.node_id)
        with self._cache_lock:
            if durable is not None:
                # The durable row is authoritative; nothing left to merge.
                self._cache_upsert_keep_canonical(self._cache, identity_key, durable)
                journal_entry = ("node", identity_key, durable, None)
            else:
                self._apply_node_to_cache(self._cache, identity_key, node, skip_metadata_keys)
                journal_entry = ("node", identity_key, node, skip_metadata_keys)
            if self._scan_journal is not None:
                self._scan_journal.append(journal_entry)
            self._write_generation += 1

    @staticmethod
    def _decode_written_node(raw: Any, node_id: str) -> BaseSubstrateNodeV1 | None:
        """The node the MERGE returned, or None (a test double returning no
        row or someone else's row, or an undecodable row) -- the caller then
        falls back to the merge-based cache mirror."""
        try:
            rows = _normalize_rows(raw, fields=NATIVE_NODE_RETURN_FIELDS)
        except Exception:
            return None
        for row in rows:
            if row.get("node_id") != node_id or not node_row_is_known(row):
                continue
            try:
                return decode_node(row)
            except Exception:
                return None
        return None

    @staticmethod
    def _apply_dynamics_to_cache(
        cache: InMemorySubstrateGraphStore, write: NodeDynamicsWriteV1, applied: bool
    ) -> None:
        """Mirror a durable dynamics write onto a cache: the pressure group
        always, the activation group only if the durable compare-and-set
        applied. The cache's own CAS is not consulted -- the durable result is
        the truth."""
        existing = cache.get_node_by_id(write.node_id)
        if existing is None:
            return
        cache.upsert_node(
            identity_key=cache.get_identity_key_by_node_id(write.node_id),
            node=apply_node_dynamics_write(
                existing,
                write,
                include_activation=applied,
                # Match what the graph actually stores: pressure/dormancy are
                # concept-only native properties.
                include_concept_only=write.node_kind == "concept",
            ),
        )

    def update_node_dynamics(self, write: NodeDynamicsWriteV1) -> bool:
        """Targeted write of only SubstrateDynamicsEngine.tick()'s own fields.

        Replaces the tick's old full-node ``upsert_node`` re-persist, which
        SET every property from the tick's start-of-tick snapshot and so
        reverted any concurrent write to a property it doesn't own (confirmed
        live 2026-10-11: 238 corrected ``observed_at`` values reverted within
        two minutes, PR #2608). Here:

        - ``MATCH``, never ``MERGE``: a node deleted since the tick read it
          stays deleted.
        - Only named properties are SET; observed_at, label, provenance and
          every foreign property are never in the statement.
        - The activation group (activation, recency_score,
          activation_decayed_at, dormancy) is compare-and-set on the
          activation and stamp the tick read, in the same statement, so a
          fresh activation written meanwhile is not overwritten by a decayed
          stale one. Pressure is written regardless (tick-owned, not derived
          from the node's stored activation).

        Returns whether the activation group applied.
        """
        params: dict[str, Any] = {
            "node_id": write.node_id,
            "expected_activation": float(write.expected_activation),
            "activation_tolerance": ACTIVATION_CAS_TOLERANCE,
            "expected_decay_stamp": write.expected_decay_stamp,
            "activation": float(write.activation),
            "recency_score": float(write.recency_score),
            ACTIVATION_DECAYED_AT_KEY: write.activation_decayed_at,
        }
        # Pressure/dormancy are native properties on concept nodes only (the
        # codec's DYNAMICS_METADATA_KEYS); other kinds never stored them, so
        # don't start now.
        is_concept = write.node_kind == "concept"
        pressure_set = ""
        if is_concept and write.dynamic_pressure is not None:
            params["dynamic_pressure"] = float(write.dynamic_pressure)
            params["dynamic_pressure_reason"] = write.dynamic_pressure_reason
            pressure_set = (
                "SET n.dynamic_pressure = $dynamic_pressure, "
                "n.dynamic_pressure_reason = $dynamic_pressure_reason WITH n "
            )
        activation_assignments = [
            "n.activation = $activation",
            "n.recency_score = $recency_score",
            f"n.{ACTIVATION_DECAYED_AT_KEY} = ${ACTIVATION_DECAYED_AT_KEY}",
        ]
        if write.node_kind in DORMANCY_NODE_KINDS and write.dormant is not None:
            params["dormant"] = bool(write.dormant)
            params["dormancy_updated_at"] = write.dormancy_updated_at
            activation_assignments += [
                "n.dormant = $dormant",
                "n.dormancy_updated_at = $dormancy_updated_at",
            ]
        cypher = (
            "MATCH (n:SubstrateNode {node_id: $node_id}) "
            f"{pressure_set}"
            # Tolerance, not equality: FalkorDB stores the full double but
            # returns ~15 significant digits, so the value the tick read back
            # (hydrate) never equals the stored one exactly and an equality
            # CAS would miss on every node forever, freezing decay. Verified
            # live: 0.7127189745122715 stored, 0.712718974512272 returned.
            # 1e-12 is far above that rounding (~1e-16) and far below any real
            # concurrent change (one 30 s decay step on a 30-day half-life is
            # ~8e-6 relative). coalesce: hydrate decodes a missing activation
            # as 0.0 (falkor_codec).
            "WHERE abs(coalesce(n.activation, 0.0) - $expected_activation) <= $activation_tolerance "
            f"AND ((n.{ACTIVATION_DECAYED_AT_KEY} IS NULL AND $expected_decay_stamp IS NULL) "
            f"OR n.{ACTIVATION_DECAYED_AT_KEY} = $expected_decay_stamp) "
            f"SET {', '.join(activation_assignments)} "
            "RETURN n.node_id AS applied_node_id"
        )
        try:
            rows = _normalize_rows(self._client.graph_query(cypher, params))
        except Exception as exc:
            logger.error("falkor_substrate_update_node_dynamics_failed node_id=%s error=%s", write.node_id, exc)
            raise
        applied = any(row.get("applied_node_id") == write.node_id for row in rows)
        with self._cache_lock:
            self._apply_dynamics_to_cache(self._cache, write, applied)
            if self._scan_journal is not None:
                self._scan_journal.append(("dynamics", None, (write, applied), None))
            # Bumped on a miss too: the cache disagreed with the graph, so the
            # next snapshot must re-read it rather than decay the stale copy.
            self._write_generation += 1
        return applied

    def upsert_edge(self, *, identity_key: str, edge: SubstrateEdgeV1) -> None:
        edge = _with_sanitized_metadata(edge)
        params = encode_edge_properties(edge, identity_key)
        relationship_type = edge.predicate
        assignments = _set_assignments("e", params, skip={"edge_id", "source_id", "target_id"})
        cypher = (
            "MERGE (source:SubstrateNode {node_id: $source_id}) "
            "MERGE (target:SubstrateNode {node_id: $target_id}) "
            f"MERGE (source)-[e:`{relationship_type}` {{edge_id: $edge_id}}]->(target) "
            f"SET {assignments} "
            "REMOVE e.payload_json"
        )
        try:
            self._client.graph_query(cypher, params)
        except Exception as exc:
            logger.error("falkor_substrate_upsert_edge_failed edge_id=%s error=%s", edge.edge_id, exc)
            raise
        with self._cache_lock:
            self._cache.upsert_edge(identity_key=identity_key, edge=edge)
            if self._scan_journal is not None:
                self._scan_journal.append(("edge", identity_key, edge, None))
            self._write_generation += 1

    def snapshot(self) -> MaterializedSubstrateGraphState:
        with self._snapshot_lock:
            now_mono = time.monotonic()
            elapsed = (now_mono - self._last_snapshot_at) if self._last_snapshot_at is not None else None
            ceiling = float(self._cfg.snapshot_force_refresh_ceiling_sec)

            # A write since our last refresh is a KNOWN, certain change -- the
            # cache is never reused in that case, regardless of ceiling.
            same_generation = self._last_snapshot_generation == self._write_generation
            # ceiling <= 0 means "trust same_generation forever" (no periodic
            # forced refresh); otherwise the ceiling forces a real refresh once
            # elapsed even though same_generation is still true -- the safety
            # net that bounds staleness from writes THIS process can't see:
            # another process's write, or a direct external mutation (e.g. an
            # operator running Cypher DELETE by hand against Falkor directly).
            within_ceiling = ceiling <= 0.0 or elapsed is None or elapsed < ceiling

            if not (same_generation and within_ceiling and self.last_hydrate_ok):
                self._hydrate_from_durable()
            receipt = self.last_scan_receipt
            with self._cache_lock:
                if receipt and self._last_snapshot_generation != self._write_generation:
                    receipt = replace(receipt, stale=True)
                state = self._cache.snapshot()
            return replace(state, scan_receipt=receipt)

    def prime_cache_for_producers(self, producers: tuple[str, ...]) -> tuple[int, int]:
        """Load only these producers' nodes and edges into the cache (no full hydration).

        For a single-writer projector (memory referents) whose own nodes are the only ones it
        reads back: it needs them after a restart without scanning the whole graph. Returns
        (nodes, edges) loaded. Raises on an undecodable row (fail closed, like hydration).
        """
        params = {"producers": list(producers)}
        nodes = _normalize_rows(self._client.graph_query(
            "MATCH (n:SubstrateNode) WHERE n.provenance_producer IN $producers RETURN "
            + _return_clause("n", NATIVE_NODE_RETURN_FIELDS), params=params), fields=NATIVE_NODE_RETURN_FIELDS)
        edges = _normalize_rows(self._client.graph_query(
            "MATCH (source:SubstrateNode)-[e]->(target:SubstrateNode) WHERE e.substrate_edge = true "
            "AND e.provenance_producer IN $producers RETURN "
            + _edge_hydrate_return_clause(NATIVE_EDGE_RETURN_FIELDS), params=params),
            fields=NATIVE_EDGE_RETURN_FIELDS)
        with self._cache_lock:
            for row in nodes:
                node = decode_node(row)
                if node is None:
                    raise ValueError(f"undecodable node {_shown(row.get('node_id'))}")
                self._cache.upsert_node(identity_key=row.get("identity_key") or None, node=node)
            for row in edges:
                edge = decode_edge(row)
                if edge is None:
                    raise ValueError(f"undecodable edge {_shown(row.get('edge_id'))}")
                self._cache.upsert_edge(identity_key=str(row.get("identity_key") or ""), edge=edge)
        return len(nodes), len(edges)

    def find_semantic_node_ids_by_label(self, label: str, *, exclude_producers: tuple[str, ...]) -> list[str]:
        """Concept/Entity nodes whose label equals ``label`` case-insensitively, written by any
        producer NOT listed. Direct read; for detecting a same-named node another producer owns."""
        rows = _normalize_rows(self._client.graph_query(
            "MATCH (n:SubstrateNode) WHERE n.node_kind IN ['concept', 'entity'] "
            "AND toLower(n.label) = $label AND NOT (n.provenance_producer IN $exclude) "
            "RETURN n.node_id AS node_id ORDER BY node_id LIMIT 5",
            params={"label": str(label).lower(), "exclude": list(exclude_producers)}), fields=("node_id",))
        return [str(row["node_id"]) for row in rows]

    def read_neighborhood(self, request: NeighborhoodRequestV1) -> NeighborhoodResultV1:
        from .neighborhood_backends import read_falkor_neighborhood
        return read_falkor_neighborhood(self, request)

    # Region reads iterate the in-memory cache's dicts; InMemorySubstrateGraphStore
    # has no lock of its own, so they share _cache_lock with writers.
    def query_focal_slice(self, *, node_ids: list[str], max_edges: int = 64) -> SubstrateQueryResultV1:
        with self._cache_lock:
            result = self._cache.query_focal_slice(node_ids=node_ids, max_edges=max_edges)
        return _retag_source(result, self._result_source_kind)

    def query_hotspot_region(
        self, *, min_salience: float = 0.6, limit_nodes: int = 32, limit_edges: int = 64
    ) -> SubstrateQueryResultV1:
        with self._cache_lock:
            result = self._cache.query_hotspot_region(
                min_salience=min_salience, limit_nodes=limit_nodes, limit_edges=limit_edges
            )
        return _retag_source(result, self._result_source_kind)

    def query_concept_region(
        self, *, limit_nodes: int = 32, limit_edges: int = 64
    ) -> SubstrateQueryResultV1:
        with self._cache_lock:
            result = self._cache.query_concept_region(limit_nodes=limit_nodes, limit_edges=limit_edges)
        return _retag_source(result, self._result_source_kind)

    def query_provenance_neighborhood(
        self, *, evidence_ref: str, limit_nodes: int = 32, limit_edges: int = 64
    ) -> SubstrateQueryResultV1:
        with self._cache_lock:
            result = self._cache.query_provenance_neighborhood(
                evidence_ref=evidence_ref, limit_nodes=limit_nodes, limit_edges=limit_edges
            )
        return _retag_source(result, self._result_source_kind)

    def read_focal_slice(self, *, node_ids: list[str], max_edges: int = 64) -> SubstrateNeighborhoodSliceV1:
        with self._cache_lock:
            return self._cache.read_focal_slice(node_ids=node_ids, max_edges=max_edges)

    def read_hotspot_region(
        self, *, min_salience: float = 0.6, limit_nodes: int = 32, limit_edges: int = 64
    ) -> SubstrateNeighborhoodSliceV1:
        with self._cache_lock:
            return self._cache.read_hotspot_region(
                min_salience=min_salience, limit_nodes=limit_nodes, limit_edges=limit_edges
            )

    def read_concept_region(
        self, *, limit_nodes: int = 32, limit_edges: int = 64
    ) -> SubstrateNeighborhoodSliceV1:
        with self._cache_lock:
            return self._cache.read_concept_region(limit_nodes=limit_nodes, limit_edges=limit_edges)

    def read_provenance_neighborhood(
        self, *, evidence_ref: str, limit_nodes: int = 32, limit_edges: int = 64
    ) -> SubstrateNeighborhoodSliceV1:
        with self._cache_lock:
            return self._cache.read_provenance_neighborhood(
                evidence_ref=evidence_ref, limit_nodes=limit_nodes, limit_edges=limit_edges
            )


def _retag_source(result: SubstrateQueryResultV1, source_kind: str) -> SubstrateQueryResultV1:
    return replace(result, source_kind=source_kind)


def _normalize_rows(
    raw: Any, *, fields: tuple[str, ...] | list[str] | None = None, strict: bool = False
) -> list[dict[str, Any]]:
    if raw is None:
        if strict:
            raise ValueError("missing query result")
        return []
    if isinstance(raw, list):
        # Raw GRAPH.QUERY response: [header, records, statistics]. redis-py's
        # Graph.query normally strips this shape, but retain compatibility
        # with injected clients that return the wire response.
        if (
            len(raw) == 3
            and isinstance(raw[0], list)
            and isinstance(raw[1], list)
            and raw[0]
            and all(isinstance(column, (list, tuple)) for column in raw[0])
        ):
            names = _header_field_names(raw[0])
            if strict and any(not isinstance(r, (list, tuple)) or len(r) != len(names) for r in raw[1]):
                raise ValueError("malformed wire query row")
            return [
                dict(zip(names, record))
                for record in raw[1]
                if isinstance(record, (list, tuple)) and len(record) == len(names)
            ]
        field_names = list(fields) if fields else []
        out: list[dict[str, Any]] = []
        for item in raw:
            if isinstance(item, dict):
                if "_positional" in item and field_names:
                    values = item.get("_positional")
                    if isinstance(values, list) and len(values) == len(field_names):
                        out.append(dict(zip(field_names, values)))
                        continue
                if strict and "_positional" in item:
                    raise ValueError("malformed positional query row")
                out.append(item)
            elif isinstance(item, (list, tuple)):
                if field_names and len(item) == len(field_names):
                    out.append(dict(zip(field_names, item)))
                elif field_names:
                    if strict:
                        raise ValueError("query row width mismatch")
                    logger.warning(
                        "falkor_substrate_normalize_row_width_mismatch expected=%s got=%s",
                        len(field_names),
                        len(item),
                    )
                elif len(item) >= 2:
                    # Legacy two-column fallback only when caller omitted fields.
                    out.append({"node_id": item[0], "identity_key": item[1]})
                elif item:
                    out.append({"node_id": item[0], "identity_key": ""})
            elif strict:
                raise ValueError("malformed query row")
        return out
    if strict:
        raise ValueError("malformed query result")
    return []


def _resolve_falkor_snapshot_force_refresh_ceiling_sec() -> float:
    """FALKOR_SNAPSHOT_FORCE_REFRESH_CEILING_SEC, falling back to the shared
    SUBSTRATE_SNAPSHOT_FORCE_REFRESH_CEILING_SEC (same knob GraphDB reads)
    when unset. A Falkor-specific override exists because
    RoutedSubstrateGraphStore can run a GraphDB-backed store and a
    Falkor-backed store concurrently in the same process (primary + shadow),
    and the two backends' refresh costs are not symmetric -- Falkor's own
    hydrate traverses all pages (unlike GraphDB's
    capped _query_nodes/_query_edges_for_node_ids), so an operator running
    both may want a longer Falkor ceiling without also having to change
    GraphDB's. Without this override, both backends would be forced to share
    one ceiling value with no way to tune them independently.
    """
    raw = str(os.getenv("FALKOR_SNAPSHOT_FORCE_REFRESH_CEILING_SEC", "")).strip()
    if not raw:
        return _resolve_snapshot_force_refresh_ceiling_sec()
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "falkor_snapshot_force_refresh_ceiling_invalid value=%r; falling back to shared setting", raw
        )
        return _resolve_snapshot_force_refresh_ceiling_sec()
    if not math.isfinite(value):
        logger.warning(
            "falkor_snapshot_force_refresh_ceiling_invalid value=%r (non-finite); falling back to shared setting",
            raw,
        )
        return _resolve_snapshot_force_refresh_ceiling_sec()
    return value


def build_falkor_substrate_store_from_env(
    *,
    graph_name_env: str = "FALKORDB_SUBSTRATE_GRAPH",
    graph_name_default: str = "orion_substrate",
    client_socket_timeout_s: float | None = None,
    client_socket_connect_timeout_s: float | None = None,
) -> FalkorSubstrateStore | InMemorySubstrateGraphStore:
    """Build a FalkorSubstrateStore from env, targeting a single named graph.

    ``client_socket_timeout_s``/``client_socket_connect_timeout_s`` are
    optional redis socket timeouts for the store's client (None = no timeout,
    the prior behaviour).

    ``graph_name_env``/``graph_name_default`` let a second call site build a
    second, independently-named graph on the same FalkorDB instance (FalkorDB
    holds multiple graphs at no extra infra cost -- a graph name is just a
    string) without duplicating this function's URI-resolution/logging/
    fallback logic. Both existing zero-arg call sites (graphdb_store.py,
    routed_store.py) keep resolving ``FALKORDB_SUBSTRATE_GRAPH`` exactly as
    before -- these are keyword-only with defaults matching prior behavior,
    not a breaking change. See build_aitown_falkor_substrate_store_from_env()
    below for the second call site this was added for.
    """
    uri = str(os.getenv("FALKORDB_URI", "")).strip()
    if not uri:
        logger.warning("SUBSTRATE_STORE_BACKEND=falkor but FALKORDB_URI missing; falling back to in-memory")
        return InMemorySubstrateGraphStore()
    graph_name = str(os.getenv(graph_name_env, graph_name_default)).strip() or graph_name_default
    logger.info(
        "substrate_store_backend_selected backend=falkor uri_host=%s graph=%s",
        urlparse(uri).hostname or "",
        graph_name,
    )
    return FalkorSubstrateStore(
        FalkorSubstrateStoreConfig(
            uri=uri,
            graph_name=graph_name,
            snapshot_force_refresh_ceiling_sec=_resolve_falkor_snapshot_force_refresh_ceiling_sec(),
            client_socket_timeout_s=client_socket_timeout_s,
            client_socket_connect_timeout_s=client_socket_connect_timeout_s,
        )
    )


def build_aitown_falkor_substrate_store_from_env() -> FalkorSubstrateStore | InMemorySubstrateGraphStore:
    """Second, independently-named FalkorDB graph for AI Town's own
    organically-clustered concept graph (design spec:
    docs/superpowers/specs/2026-08-18-aitown-concept-graph-split-and-atlas-
    readability-design.md, "AI Town's own concept graph"). Interpretability-
    only -- explicitly not fed into concept_induced/chat_stance or any other
    Orion cognition consumer (same spec's Non-goals).

    Deliberately only wired for the falkor backend (unlike the generic
    multi-backend build_substrate_store_from_env() dispatcher this doesn't
    go through) -- the live orion_substrate deployment is Falkor-backed
    today and there is no real second consumer yet motivating a full
    graph-name override threaded through every other backend
    (routed/sparql/graphdb) too. Falls back to in-memory + warning the same
    way the primary graph does when FALKORDB_URI is unset, same reasoning:
    never raise, degrade honestly (per CLAUDE.md's "no keyword cathedral"
    gate -- build only what has a real consumer today).
    """
    return build_falkor_substrate_store_from_env(
        graph_name_env="FALKORDB_AITOWN_SUBSTRATE_GRAPH",
        graph_name_default="orion_substrate_aitown",
    )

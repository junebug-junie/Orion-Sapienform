"""Feature-flagged FalkorDB projection builder for Postgres ``experience_edge`` (Layer A2 / R21 / R31).

Postgres (``experience_edge``) is the source of record. FalkorDB holds a disposable traversal
projection in a dedicated graph (default ``orion_experience``), NEVER touching ``orion_substrate``
until the R21 regression gate passes and the flag switches.

All Cypher queries are static and parameterized (``UNWIND $rows AS row``): zero string
interpolation of untrusted values, node refs, or edge kinds.

Safe rebuilds: ``rebuild=True`` stamps every upserted node and edge with a fresh
``sync_generation`` token across all batches FIRST, and ONLY after every batch succeeds and clears
the R31 memory guardrail does it prune edges and nodes whose ``sync_generation <> $sync_generation``.
A mid-batch error or ``MemoryError`` never wipes the graph. Empty input with ``rebuild=True`` also
fails closed without pruning.

Status: live FalkorDB execution of ``BATCH_UPSERT_CYPHER`` (``UNWIND $rows AS row`` over a list of
maps) is ``UNVERIFIED`` (unit-tested with ``RecordingFalkorClient`` only); run a live FalkorDB
smoke on a scratch graph before enabling ``EXPERIENCE_GRAPH_FALKOR_ENABLED``.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from orion.experience_graph.refs import parse_ref
from orion.graph.falkor_client import FalkorGraphClient

FALKOR_ENABLED_ENV = "EXPERIENCE_GRAPH_FALKOR_ENABLED"
DEFAULT_EXPERIENCE_GRAPH = "orion_experience"
# R21 guardrail: the projection builder may never target orion_substrate directly.
FORBIDDEN_TARGET_GRAPHS: frozenset[str] = frozenset({"orion_substrate"})
DEFAULT_BATCH_SIZE = 500
# R31 guardrail: abort if FalkorDB resident memory grows by more than 1 GiB during sync.
MAX_MEMORY_GROWTH_BYTES = 1024 * 1024 * 1024

CREATE_REF_INDEX_CYPHER = "CREATE INDEX FOR (n:ExperienceNode) ON (n.ref)"
BATCH_UPSERT_CYPHER = (
    "UNWIND $rows AS row "
    "MERGE (a:ExperienceNode {ref: row.from_ref}) "
    "ON CREATE SET a.kind = row.from_kind, a.ref_id = row.from_id "
    "SET a.sync_generation = $sync_generation "
    "MERGE (b:ExperienceNode {ref: row.to_ref}) "
    "ON CREATE SET b.kind = row.to_kind, b.ref_id = row.to_id "
    "SET b.sync_generation = $sync_generation "
    "MERGE (a)-[r:EXPERIENCE_EDGE {edge_key: row.edge_key}]->(b) "
    "SET r.kind = row.kind, "
    "r.weight = row.weight, "
    "r.weight_basis = row.weight_basis, "
    "r.evidence_ref = row.evidence_ref, "
    "r.written_by = row.written_by, "
    "r.origin = row.origin, "
    "r.observed_at = row.observed_at, "
    "r.sync_generation = $sync_generation"
)
PRUNE_STALE_EDGES_CYPHER = (
    "MATCH (:ExperienceNode)-[r:EXPERIENCE_EDGE]->(:ExperienceNode) "
    "WHERE r.sync_generation IS NULL OR r.sync_generation <> $sync_generation "
    "DELETE r"
)
PRUNE_STALE_NODES_CYPHER = (
    "MATCH (n:ExperienceNode) "
    "WHERE n.sync_generation IS NULL OR n.sync_generation <> $sync_generation "
    "DETACH DELETE n"
)


@dataclass(frozen=True)
class ProjectionSyncResult:
    """Summary of one FalkorDB projection sync or rebuild."""

    enabled: bool
    graph_name: str
    rebuild: bool
    edges_seen: int
    edges_projected: int
    edges_skipped: int
    batches: int
    sync_generation: Optional[str] = None
    pruned_stale: bool = False
    skipped_reason: Optional[str] = None
    memory_before_bytes: Optional[int] = None
    memory_after_bytes: Optional[int] = None


def is_falkor_projection_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    """Feature flag check: off by default (``EXPERIENCE_GRAPH_FALKOR_ENABLED=false``)."""
    source = os.environ if env is None else env
    raw = str(source.get(FALKOR_ENABLED_ENV, "false")).strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _validate_graph_name(graph_name: str) -> str:
    name = str(graph_name or "").strip()
    if not name:
        raise ValueError("graph_name must be non-empty")
    if name in FORBIDDEN_TARGET_GRAPHS:
        raise ValueError(
            f"refusing to write experience projection into {name!r} (R21: orion_substrate stays untouched)"
        )
    return name


def build_batch_upsert_cypher() -> str:
    """Return the static parameterized Cypher statement for batch edge upsert."""
    return BATCH_UPSERT_CYPHER


def _iso_ts(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value or "")


def edge_row_to_params(row: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """Convert one Postgres ``experience_edge`` row (or dict) into safe Cypher row params.

    Returns None when either endpoint fails canonical ref parsing, is a self-loop, or weight <= 0.
    """
    from_parsed = parse_ref(row.get("from_ref"))
    to_parsed = parse_ref(row.get("to_ref"))
    if from_parsed is None or to_parsed is None or from_parsed.canonical == to_parsed.canonical:
        return None
    weight = float(row.get("weight", 0.0))
    if weight <= 0.0:
        return None
    kind = str(row.get("kind") or "").strip()
    evidence_ref = str(row.get("evidence_ref") or "").strip()
    if not kind or not evidence_ref:
        return None
    edge_key = f"{from_parsed.canonical}|{to_parsed.canonical}|{kind}|{evidence_ref}"
    return {
        "from_ref": from_parsed.canonical,
        "from_kind": from_parsed.kind,
        "from_id": from_parsed.id,
        "to_ref": to_parsed.canonical,
        "to_kind": to_parsed.kind,
        "to_id": to_parsed.id,
        "edge_key": edge_key,
        "kind": kind,
        "weight": weight,
        "evidence_ref": evidence_ref,
        "written_by": str(row.get("written_by") or ""),
        "origin": str(row.get("origin") or ""),
        "observed_at": _iso_ts(row.get("observed_at")),
        # "pmi" or "prior" from compute_pair_weights; "stored" when the caller did not re-weight.
        "weight_basis": str(row.get("weight_basis") or "stored"),
    }


def _batches(items: Sequence[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def falkor_memory_bytes_reader(client: Any) -> Optional[Callable[[], int]]:
    """Build a resident-memory reader from a Redis-backed FalkorDB client, or None if unavailable.

    Inspects ``client._r`` (the ``redis.Redis`` handle owned by ``RedisGraphQueryClient``) and
    reads ``INFO memory`` -> ``used_memory_rss`` (falling back to ``used_memory``) to enforce R31.
    """
    redis_handle = getattr(client, "_r", None)
    info_fn = getattr(redis_handle, "info", None)
    if not callable(info_fn):
        return None

    def _read_bytes() -> int:
        info = info_fn("memory")
        if not isinstance(info, Mapping):
            raise RuntimeError(f"expected mapping from Redis INFO memory, got {type(info).__name__}")
        raw = info.get("used_memory_rss")
        if raw is None:
            raw = info.get("used_memory")
        if raw is None:
            raise RuntimeError("Redis INFO memory returned neither used_memory_rss nor used_memory")
        return int(raw)

    return _read_bytes


def sync_edges_to_falkor(
    client: FalkorGraphClient,
    rows: Iterable[Mapping[str, Any]],
    *,
    enabled: Optional[bool] = None,
    graph_name: str = DEFAULT_EXPERIENCE_GRAPH,
    rebuild: bool = False,
    ensure_index: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    sync_generation: Optional[str] = None,
    memory_bytes_fn: Optional[Callable[[], int]] = None,
    max_memory_growth_bytes: int = MAX_MEMORY_GROWTH_BYTES,
) -> ProjectionSyncResult:
    """Project Postgres ``experience_edge`` rows into a dedicated FalkorDB graph.

    When ``enabled`` is False (or None and ``EXPERIENCE_GRAPH_FALKOR_ENABLED`` is false),
    executes zero queries against ``client`` and returns a skipped result.
    When ``rebuild=True``, upserts every batch tagged with ``sync_generation`` FIRST and only
    prunes stale edges/nodes after all batches succeed and pass the R31 memory check. Empty valid
    input with ``rebuild=True`` fails closed without pruning.
    When ``rebuild=True``, R31 resident-memory monitoring is mandatory: callers must pass
    ``memory_bytes_fn`` OR pass a client exposing Redis ``INFO memory`` (``falkor_memory_bytes_reader``),
    otherwise ``ValueError`` is raised before any query executes. Per R31, resident memory is
    measured server-wide (``used_memory_rss`` on ``orion-athena-falkordb`` because per-graph memory
    reads are unavailable); if a concurrent growth spike trips ``MemoryError``, pruning is skipped
    so no existing rows are deleted.
    Concurrency contract: ``sync_edges_to_falkor`` is NOT self-locking. Callers running periodic
    rebuilds MUST serialize syncs (e.g. a Postgres advisory lock or single scheduled writer) so two
    runs never interleave distinct ``sync_generation`` tokens and prune each other's rows.
    Raises ``ValueError`` if ``graph_name`` (or the bound client) targets ``orion_substrate`` (R21).
    Raises ``MemoryError`` if resident memory growth exceeds ``max_memory_growth_bytes`` (R31).
    """
    target = _validate_graph_name(graph_name)
    client_graph = getattr(client, "graph_name", None) or getattr(client, "_graph_name", None)
    if client_graph is not None:
        bound = _validate_graph_name(str(client_graph))
        if bound != target:
            raise ValueError(
                f"FalkorDB client is bound to graph {bound!r}, which does not match target {target!r}"
            )
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    is_enabled = is_falkor_projection_enabled() if enabled is None else bool(enabled)
    if not is_enabled:
        return ProjectionSyncResult(
            enabled=False,
            graph_name=target,
            rebuild=rebuild,
            edges_seen=0,
            edges_projected=0,
            edges_skipped=0,
            batches=0,
            skipped_reason="feature_flag_disabled",
        )

    effective_mem_fn = memory_bytes_fn if memory_bytes_fn is not None else falkor_memory_bytes_reader(client)
    if rebuild and effective_mem_fn is None:
        raise ValueError(
            "rebuild=True requires memory_bytes_fn (or a FalkorDB client exposing Redis INFO memory) "
            "to enforce the R31 1 GiB memory-growth cap"
        )

    mem_before = effective_mem_fn() if effective_mem_fn is not None else None

    prepared: list[dict[str, Any]] = []
    seen = 0
    skipped = 0
    for raw in rows:
        seen += 1
        params = edge_row_to_params(raw)
        if params is None:
            skipped += 1
            continue
        prepared.append(params)

    gen = str(sync_generation or uuid.uuid4().hex).strip()
    if not gen:
        raise ValueError("sync_generation must be non-empty")

    if rebuild and not prepared:
        mem_after = effective_mem_fn() if effective_mem_fn is not None else None
        return ProjectionSyncResult(
            enabled=True,
            graph_name=target,
            rebuild=True,
            edges_seen=seen,
            edges_projected=0,
            edges_skipped=skipped,
            batches=0,
            sync_generation=gen,
            pruned_stale=False,
            skipped_reason="empty_input_rebuild_refused",
            memory_before_bytes=mem_before,
            memory_after_bytes=mem_after,
        )

    if ensure_index:
        try:
            client.graph_query(CREATE_REF_INDEX_CYPHER)
        except Exception as exc:  # noqa: BLE001 -- FalkorDB raises if index already exists
            if "already indexed" not in str(exc).lower():
                raise

    batches_run = 0
    projected = 0
    for chunk in _batches(prepared, batch_size):
        client.graph_query(BATCH_UPSERT_CYPHER, {"rows": chunk, "sync_generation": gen})
        batches_run += 1
        projected += len(chunk)
        if effective_mem_fn is not None and mem_before is not None:
            current = effective_mem_fn()
            if current - mem_before > max_memory_growth_bytes:
                raise MemoryError(
                    f"FalkorDB projection growth {current - mem_before} bytes exceeded "
                    f"R31 cap {max_memory_growth_bytes} bytes on graph {target!r}"
                )

    pruned_stale = False
    if rebuild:
        client.graph_query(PRUNE_STALE_EDGES_CYPHER, {"sync_generation": gen})
        client.graph_query(PRUNE_STALE_NODES_CYPHER, {"sync_generation": gen})
        pruned_stale = True

    mem_after = effective_mem_fn() if effective_mem_fn is not None else None
    return ProjectionSyncResult(
        enabled=True,
        graph_name=target,
        rebuild=rebuild,
        edges_seen=seen,
        edges_projected=projected,
        edges_skipped=skipped,
        batches=batches_run,
        sync_generation=gen,
        pruned_stale=pruned_stale,
        memory_before_bytes=mem_before,
        memory_after_bytes=mem_after,
    )


__all__ = [
    "BATCH_UPSERT_CYPHER",
    "CREATE_REF_INDEX_CYPHER",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_EXPERIENCE_GRAPH",
    "FALKOR_ENABLED_ENV",
    "FORBIDDEN_TARGET_GRAPHS",
    "MAX_MEMORY_GROWTH_BYTES",
    "PRUNE_STALE_EDGES_CYPHER",
    "PRUNE_STALE_NODES_CYPHER",
    "ProjectionSyncResult",
    "build_batch_upsert_cypher",
    "edge_row_to_params",
    "falkor_memory_bytes_reader",
    "is_falkor_projection_enabled",
    "sync_edges_to_falkor",
]

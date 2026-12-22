"""Serialized Layer A2 PMI weighting and FalkorDB ``orion_experience`` projection sync (issue #5568).

Postgres (``experience_edge``) remains the source of record. When enabled (default OFF via
``EXPERIENCE_GRAPH_FALKOR_ENABLED=false``), this module:
  1. Acquires a Postgres session advisory lock (``pg_try_advisory_lock``) so two concurrent syncs
     never stamp overlapping ``sync_generation`` tokens and prune each other's rows; if the lock is
     busy, skips cleanly with ``experience_graph_falkor_sync_skipped reason=lock_busy``.
  2. Loads the fixed-window ``experience_edge`` snapshot (``PMI_HISTORY_WINDOW_DAYS = 180`` days).
  3. Re-weights every valid edge via ``compute_pair_weights`` (PMI lower bound when pair_count >= 5,
     else kind prior) and tracks ``pmi_pairs`` vs ``prior_pairs``.
  4. Projects the weighted edges into the dedicated ``orion_experience`` FalkorDB graph via
     ``sync_edges_to_falkor(..., rebuild=True, memory_bytes_fn=falkor_memory_bytes_reader(client))``
     so the R21 graph-name guard and R31 1 GiB memory-growth guardrail are always active.
  5. Always releases the advisory lock in ``finally:`` (including on ``MemoryError``).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Optional

from orion.experience_graph.projection import (
    DEFAULT_EXPERIENCE_GRAPH,
    MAX_MEMORY_GROWTH_BYTES,
    ProjectionSyncResult,
    falkor_memory_bytes_reader,
    sync_edges_to_falkor,
)
from orion.experience_graph.refs import parse_ref
from orion.experience_graph.weights import (
    PMI_HISTORY_WINDOW_DAYS,
    EdgeRecord,
    compute_pair_weights,
)

logger = logging.getLogger("orion-durable-runs.experience_graph_falkor")

# Deterministic signed int64 Postgres advisory lock key: int.from_bytes(b"ORION_A2", "big").
FALKOR_SYNC_ADVISORY_LOCK_KEY = 5_715_711_618_908_782_898
STATEMENT_TIMEOUT_MS = 20_000

_TRY_LOCK_SQL = "SELECT pg_try_advisory_lock(%(key)s) AS locked"
_UNLOCK_SQL = "SELECT pg_advisory_unlock(%(key)s) AS unlocked"

_LOAD_EXPERIENCE_EDGES_SQL = """
SELECT from_ref, to_ref, kind, weight, evidence_ref, written_by, origin, observed_at
  FROM public.experience_edge
 WHERE observed_at > %(lo)s AND observed_at <= %(hi)s
"""


@dataclass(frozen=True)
class FalkorSyncPassResult:
    """Summary of one serialized Layer A2 FalkorDB projection pass."""

    enabled: bool
    graph_name: str
    edges_projected: int = 0
    pmi_pairs: int = 0
    prior_pairs: int = 0
    memory_before_bytes: Optional[int] = None
    memory_after_bytes: Optional[int] = None
    pruned_stale: bool = False
    skipped_reason: Optional[str] = None
    projection: Optional[ProjectionSyncResult] = None

    def as_log_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "graph_name": self.graph_name,
            "edges_projected": self.edges_projected,
            "pmi_pairs": self.pmi_pairs,
            "prior_pairs": self.prior_pairs,
            "memory_before_bytes": self.memory_before_bytes,
            "memory_after_bytes": self.memory_after_bytes,
            "pruned_stale": self.pruned_stale,
            "skipped_reason": self.skipped_reason,
        }


def apply_pmi_weights_to_edge_rows(
    rows: Iterable[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int, int]:
    """Canonicalize refs, compute PMI/prior weights via ``compute_pair_weights``, and count pairs.

    Returns ``(weighted_rows, pmi_pairs, prior_pairs)`` where ``pmi_pairs`` and ``prior_pairs``
    count distinct unordered canonical node pairs assigned PMI vs kind-prior weights.
    """
    valid_rows: list[dict[str, Any]] = []
    records: list[EdgeRecord] = []
    for raw in rows:
        from_parsed = parse_ref(raw.get("from_ref"))
        to_parsed = parse_ref(raw.get("to_ref"))
        if from_parsed is None or to_parsed is None or from_parsed.canonical == to_parsed.canonical:
            continue
        kind = str(raw.get("kind") or "").strip()
        evidence_ref = str(raw.get("evidence_ref") or "").strip()
        weight = float(raw.get("weight", 0.0))
        if not kind or not evidence_ref or weight <= 0.0:
            continue
        row_copy = dict(raw)
        row_copy["from_ref"] = from_parsed.canonical
        row_copy["to_ref"] = to_parsed.canonical
        row_copy["kind"] = kind
        row_copy["evidence_ref"] = evidence_ref
        valid_rows.append(row_copy)
        records.append(
            EdgeRecord(
                from_ref=from_parsed.canonical,
                to_ref=to_parsed.canonical,
                kind=kind,
                weight=weight,
                origin=str(raw.get("origin") or "earned"),
            )
        )

    weighted = compute_pair_weights(records)
    pmi_pair_set: set[tuple[str, str]] = set()
    prior_pair_set: set[tuple[str, str]] = set()
    out_rows: list[dict[str, Any]] = []
    for row_copy, (weighted_edge, basis) in zip(valid_rows, weighted):
        pair = (
            (weighted_edge.from_ref, weighted_edge.to_ref)
            if weighted_edge.from_ref < weighted_edge.to_ref
            else (weighted_edge.to_ref, weighted_edge.from_ref)
        )
        if basis == "pmi":
            pmi_pair_set.add(pair)
        else:
            prior_pair_set.add(pair)
        row_copy["weight"] = weighted_edge.weight
        # "pmi" or "prior": a graph where every edge is "prior" is unweighted, and says so.
        row_copy["weight_basis"] = basis
        out_rows.append(row_copy)
    return out_rows, len(pmi_pair_set), len(prior_pair_set)


def _default_falkor_client(falkor_uri: str, graph_name: str) -> Any:
    from orion.graph.falkor_client import RedisGraphQueryClient

    return RedisGraphQueryClient(uri=falkor_uri, graph_name=graph_name)


def _close_client_quietly(client: Any) -> None:
    redis_handle = getattr(client, "_r", None)
    close_fn = getattr(redis_handle, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:  # noqa: BLE001 -- best-effort cleanup on close
            logger.debug("experience_graph_falkor_client_close_failed", exc_info=True)


async def _fetch_rows(conn: Any, sql: str, **params: Any) -> list[dict[str, Any]]:
    cur = await conn.execute(sql, params)
    rows = await cur.fetchall()
    return [dict(r) for r in rows]


async def sync_experience_graph_to_falkor(
    pool: Any,
    *,
    now: Optional[datetime] = None,
    enabled: bool = False,
    falkor_uri: Optional[str] = None,
    graph_name: str = DEFAULT_EXPERIENCE_GRAPH,
    client: Any = None,
    client_factory: Optional[Callable[[], Any]] = None,
    memory_bytes_fn: Optional[Callable[[], int]] = None,
    max_memory_growth_bytes: int = MAX_MEMORY_GROWTH_BYTES,
    lock_key: int = FALKOR_SYNC_ADVISORY_LOCK_KEY,
    history_days: int = PMI_HISTORY_WINDOW_DAYS,
) -> FalkorSyncPassResult:
    """Serialize via Postgres advisory lock, re-weight with PMI, and project to FalkorDB."""
    if not enabled:
        return FalkorSyncPassResult(
            enabled=False,
            graph_name=graph_name,
            skipped_reason="feature_flag_disabled",
        )

    instant = datetime.now(timezone.utc) if now is None else now
    lo = instant - timedelta(days=int(history_days))

    async with pool.connection() as lock_conn:
        # Commit each short Postgres step immediately so lock_conn stays clean IDLE (never
        # idle-in-transaction) while holding the session-level advisory lock across the FalkorDB sync,
        # and reuses the single connection instead of taking a second pool slot.
        async with lock_conn.transaction():
            lock_rows = await _fetch_rows(lock_conn, _TRY_LOCK_SQL, key=int(lock_key))
        locked = bool(lock_rows and lock_rows[0].get("locked"))
        if not locked:
            logger.info("experience_graph_falkor_sync_skipped reason=lock_busy")
            return FalkorSyncPassResult(
                enabled=True,
                graph_name=graph_name,
                skipped_reason="lock_busy",
            )
        owned_client: Any = None
        try:
            async with lock_conn.transaction():
                await lock_conn.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
                raw_rows = await _fetch_rows(
                    lock_conn,
                    _LOAD_EXPERIENCE_EDGES_SQL,
                    lo=lo,
                    hi=instant,
                )

            weighted_rows, pmi_pairs, prior_pairs = await asyncio.to_thread(
                apply_pmi_weights_to_edge_rows, raw_rows
            )

            if client is not None:
                falkor_client = client
            elif client_factory is not None:
                falkor_client = client_factory()
                owned_client = falkor_client
            else:
                if not falkor_uri:
                    raise ValueError("falkor_uri is required when EXPERIENCE_GRAPH_FALKOR_ENABLED=true")
                falkor_client = _default_falkor_client(falkor_uri, graph_name)
                owned_client = falkor_client

            effective_mem_fn = (
                memory_bytes_fn
                if memory_bytes_fn is not None
                else falkor_memory_bytes_reader(falkor_client)
            )
            proj = await asyncio.to_thread(
                sync_edges_to_falkor,
                falkor_client,
                weighted_rows,
                enabled=True,
                graph_name=graph_name,
                rebuild=True,
                ensure_index=True,
                memory_bytes_fn=effective_mem_fn,
                max_memory_growth_bytes=max_memory_growth_bytes,
            )
            result = FalkorSyncPassResult(
                enabled=True,
                graph_name=proj.graph_name,
                edges_projected=proj.edges_projected,
                pmi_pairs=pmi_pairs,
                prior_pairs=prior_pairs,
                memory_before_bytes=proj.memory_before_bytes,
                memory_after_bytes=proj.memory_after_bytes,
                pruned_stale=proj.pruned_stale,
                skipped_reason=proj.skipped_reason,
                projection=proj,
            )
            logger.info(
                "experience_graph_falkor_sync graph=%s edges_projected=%d pmi_pairs=%d prior_pairs=%d "
                "memory_before_bytes=%s memory_after_bytes=%s pruned_stale=%s skipped_reason=%s",
                result.graph_name,
                result.edges_projected,
                result.pmi_pairs,
                result.prior_pairs,
                result.memory_before_bytes,
                result.memory_after_bytes,
                result.pruned_stale,
                result.skipped_reason,
            )
            return result
        finally:
            if owned_client is not None:
                _close_client_quietly(owned_client)
            try:
                async with lock_conn.transaction():
                    await lock_conn.execute(_UNLOCK_SQL, {"key": int(lock_key)})
            except Exception:  # noqa: BLE001 -- connection teardown also releases session advisory locks
                logger.warning("experience_graph_falkor_unlock_failed", exc_info=True)

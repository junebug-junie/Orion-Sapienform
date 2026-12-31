"""Periodic Layer A4 ``act_links`` writer, 90-day pruner, and blind-gate drop counter (issue #5567).

Reads recent ``grammar_acts``, ``experience_use``, and ``temporal_self_event`` (``source_table =
'grammar_acts'``) rows, derives ``caused``, ``caused_candidate``, and ``cites`` edges through
``orion.grammar.act_links``, upserts them idempotently into ``public.act_links``, runs daily
>= 90-day retention pruning, and logs aggregate ``hidden_by_blind_gate`` drop counts matching
``orion_scope.act_links`` without ever exposing hidden act IDs or arm words.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from orion.grammar.act_links import (
    ACT_LINKS_RETENTION_DAYS,
    BLIND_GATE_DROP_COUNTS_SQL,
    BlindGateDropCounts,
    async_prune_act_links,
    async_upsert_act_links,
    build_ref_to_act_id_map,
    derive_caused_links,
    derive_cites_links,
    retention_cutoff,
)

logger = logging.getLogger("orion-durable-runs.act_links_sync")

INTERVAL_SEC = 900.0
PRUNE_INTERVAL = timedelta(hours=24)
LOOKBACK = timedelta(days=4)
REF_BUFFER = timedelta(days=7)
STATEMENT_TIMEOUT_MS = 20_000

_HAS_ACT_LINKS_SQL = "SELECT EXISTS (SELECT 1 FROM public.act_links LIMIT 1) AS has_rows"

_RECENT_GRAMMAR_ACTS_SQL = """
SELECT act_id, parent_act_id, actor, object_ref, correlation_id,
       open_event_id, close_event_id, opened_at, closed_at, outcome_source
  FROM public.grammar_acts
 WHERE (closed_at IS NOT NULL AND closed_at > %(lo)s AND closed_at <= %(hi)s)
    OR (opened_at > %(ref_lo)s AND opened_at <= %(hi)s)
"""

_PARENT_GRAMMAR_ACTS_SQL = """
SELECT act_id, parent_act_id, actor, object_ref, correlation_id,
       open_event_id, close_event_id, opened_at, closed_at, outcome_source
  FROM public.grammar_acts
 WHERE act_id = ANY(%(act_ids)s::text[])
"""

_RECENT_EXPERIENCE_USE_SQL = """
SELECT use_id, event_id, citing_organ, citing_ref, citing_act_id, shown_id, cited_at
  FROM public.experience_use
 WHERE cited_at > %(lo)s AND cited_at <= %(hi)s
"""

_GRAMMAR_ACT_EVENTS_SQL = """
SELECT event_id, source_table, source_ref, related_refs
  FROM public.temporal_self_event
 WHERE source_table = 'grammar_acts'
   AND occurred_at > %(ref_lo)s
   AND occurred_at <= %(hi)s + interval '1 day'
"""


@dataclass(frozen=True)
class ActLinksSyncPass:
    """Summary of one ``act_links`` sync pass."""

    run_at: datetime
    caused_derived: int
    cites_derived: int
    inserted: int
    pruned: int
    # None when the post-commit drop-count read failed: unknown, never a false zero.
    hidden_by_blind_gate: Optional[BlindGateDropCounts]
    skipped_reason: Optional[str] = None
    # Cites in this pass's window that name a citing act, and how many of those acts the ledger does not hold (no
    # link). All of them missing = the senders or the act writer are broken, not a quiet week (PR #5689 review).
    cites_with_act: int = 0
    cites_act_not_in_ledger: int = 0

    def as_log_dict(self) -> dict[str, Any]:
        return {
            "run_at": self.run_at.isoformat(),
            "caused_derived": self.caused_derived,
            "cites_derived": self.cites_derived,
            "inserted": self.inserted,
            "pruned": self.pruned,
            "hidden_by_blind_gate": (
                None if self.hidden_by_blind_gate is None else self.hidden_by_blind_gate.as_log_dict()
            ),
            "skipped_reason": self.skipped_reason,
            "cites_with_act": self.cites_with_act,
            "cites_act_not_in_ledger": self.cites_act_not_in_ledger,
        }


def _is_missing_table_or_privilege(exc: BaseException) -> bool:
    code = getattr(exc, "sqlstate", None)
    name = type(exc).__name__
    return code in {"42P01", "42501"} or name in {"UndefinedTable", "InsufficientPrivilege"}


async def _fetch_rows(conn: Any, sql: str, **params: Any) -> list[dict[str, Any]]:
    cur = await conn.execute(sql, params)
    rows = await cur.fetchall()
    return [dict(r) for r in rows]


async def read_blind_gate_drop_counts(conn: Any) -> BlindGateDropCounts:
    """Read aggregate blind-gate drop counts over ``public.act_links`` + ``public.grammar_acts``."""
    rows = await _fetch_rows(conn, BLIND_GATE_DROP_COUNTS_SQL)
    if not rows:
        return BlindGateDropCounts(0, 0, 0, 0, 0, 0)
    r = rows[0]
    return BlindGateDropCounts(
        public_count=int(r.get("public_count") or 0),
        view_visible_count=int(r.get("view_visible_count") or 0),
        from_hidden_in_grammar_acts=int(r.get("from_hidden_in_grammar_acts") or 0),
        to_hidden_in_grammar_acts=int(r.get("to_hidden_in_grammar_acts") or 0),
        evidence_ref_arm_word=int(r.get("evidence_ref_arm_word") or 0),
        missing_endpoint_in_grammar_acts=int(r.get("missing_endpoint_in_grammar_acts") or 0),
    )


async def run_act_links_sync_once(
    pool: Any,
    *,
    now: Optional[datetime] = None,
    retention_days: int = ACT_LINKS_RETENTION_DAYS,
    run_prune: bool = False,
) -> ActLinksSyncPass:
    """Run one periodic ``act_links`` sync pass (and optional >= 90-day retention prune)."""
    instant = datetime.now(timezone.utc) if now is None else now
    # Fail fast before opening DB connections if retention_days violates the 90-day floor.
    retention_cutoff(instant, retention_days=retention_days)

    async with pool.connection() as conn, conn.transaction():
        await conn.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
        has_rows_result = await _fetch_rows(conn, _HAS_ACT_LINKS_SQL)
        has_rows = bool(has_rows_result and has_rows_result[0].get("has_rows"))
        # First pass on an empty table backfills the whole retention window, so a raised
        # ACT_LINKS_RETENTION_DAYS backfills as far back as the pruner keeps.
        lookback = LOOKBACK if has_rows else timedelta(days=int(retention_days))
        lo = instant - lookback
        ref_lo = lo - REF_BUFFER

        act_rows = await _fetch_rows(
            conn,
            _RECENT_GRAMMAR_ACTS_SQL,
            lo=lo,
            ref_lo=ref_lo,
            hi=instant,
        )
        known_act_ids = {str(r.get("act_id") or "").strip() for r in act_rows}
        missing_parents = sorted(
            {
                str(r.get("parent_act_id") or "").strip()
                for r in act_rows
                if r.get("parent_act_id") and str(r.get("parent_act_id")).strip() not in known_act_ids
            }
        )
        if missing_parents:
            parent_rows = await _fetch_rows(conn, _PARENT_GRAMMAR_ACTS_SQL, act_ids=missing_parents)
            act_rows = [*act_rows, *parent_rows]

        use_rows = await _fetch_rows(conn, _RECENT_EXPERIENCE_USE_SQL, lo=lo, hi=instant)
        tse_rows = await _fetch_rows(conn, _GRAMMAR_ACT_EVENTS_SQL, ref_lo=ref_lo, hi=instant)

        ref_map = build_ref_to_act_id_map(act_rows, tse_rows)
        caused_links = derive_caused_links(act_rows)
        # A caller computes its act id, so check the ledger holds it. An act the ledger gets later (a painting opens at
        # its first render, after its cites) is linked by a later pass: every pass re-reads LOOKBACK.
        ledger_ids = {str(r.get("act_id") or "").strip() for r in act_rows}
        unseen = sorted({str(r["citing_act_id"]) for r in use_rows if r.get("citing_act_id")} - ledger_ids)
        if unseen:
            ledger_ids |= {str(r["act_id"]) for r in await _fetch_rows(conn, _PARENT_GRAMMAR_ACTS_SQL, act_ids=unseen)}
        cites_links = derive_cites_links(use_rows, event_to_act_id=ref_map, known_act_ids=ledger_ids)
        named = [str(r["citing_act_id"]) for r in use_rows if r.get("citing_act_id")]
        not_in_ledger = sum(1 for a in named if a not in ledger_ids)
        all_links = [*caused_links, *cites_links]

        inserted = await async_upsert_act_links(conn, all_links)
        pruned = (
            await async_prune_act_links(conn, now=instant, retention_days=retention_days)
            if run_prune
            else 0
        )

    # Read aggregate blind-gate drop counts in a separate post-commit read transaction so a
    # failure here never rolls back committed act_links writes or pruning.
    try:
        async with pool.connection() as count_conn, count_conn.transaction():
            await count_conn.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
            hidden = await read_blind_gate_drop_counts(count_conn)
    except Exception:  # noqa: BLE001 -- writes already committed; counts are unknown, not zero
        logger.warning("act_links_blind_gate_drop_count_failed", exc_info=True)
        hidden = None
        skipped_reason = "drop_count_read_failed"
    else:
        skipped_reason = None

    result = ActLinksSyncPass(
        run_at=instant,
        caused_derived=len(caused_links),
        cites_derived=len(cites_links),
        inserted=inserted,
        pruned=pruned,
        hidden_by_blind_gate=hidden,
        skipped_reason=skipped_reason,
        cites_with_act=len(named),
        cites_act_not_in_ledger=not_in_ledger,
    )
    logger.info(
        "act_links_sync_pass inserted=%d pruned=%d cites_with_act=%d cites_act_not_in_ledger=%d "
        "hidden_by_blind_gate=%s skipped_reason=%s run_at=%s",
        result.inserted,
        result.pruned,
        result.cites_with_act,
        result.cites_act_not_in_ledger,
        "unknown" if hidden is None else hidden.as_log_dict(),
        result.skipped_reason,
        result.run_at.isoformat(),
    )
    return result


class ActLinksSyncLoop:
    """Periodic ``act_links`` writer and daily >= 90-day pruner on the checkpointer pool."""

    def __init__(
        self,
        pool: Any,
        *,
        interval_sec: float = INTERVAL_SEC,
        retention_days: int = ACT_LINKS_RETENTION_DAYS,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        retention_cutoff(datetime.now(timezone.utc), retention_days=retention_days)
        self.pool = pool
        self.interval_sec = float(interval_sec)
        self.retention_days = int(retention_days)
        self.now = now
        self.passes = 0
        self.consecutive_failures = 0
        self.last: Optional[dict[str, Any]] = None
        self.last_error: Optional[str] = None
        self._last_prune_at: Optional[datetime] = None

    def _should_prune(self, instant: datetime) -> bool:
        return self._last_prune_at is None or (instant - self._last_prune_at) >= PRUNE_INTERVAL

    async def tick(self) -> Optional[ActLinksSyncPass]:
        instant = self.now()
        should_prune = self._should_prune(instant)
        try:
            result = await run_act_links_sync_once(
                self.pool,
                now=instant,
                retention_days=self.retention_days,
                run_prune=should_prune,
            )
        except Exception as exc:  # noqa: BLE001 -- service stays up; logged and shown in /health
            self.consecutive_failures += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            if _is_missing_table_or_privilege(exc):
                logger.warning(
                    "act_links_sync_skipped reason=missing_table_or_privilege error=%s",
                    self.last_error,
                )
            else:
                logger.exception("act_links_sync_failed")
            return None
        if should_prune:
            self._last_prune_at = instant
        self.passes += 1
        self.consecutive_failures = 0
        self.last_error = None
        self.last = result.as_log_dict()
        return result

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await self.tick()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.interval_sec)
            except TimeoutError:
                continue
            return

    def health(self) -> dict[str, Any]:
        if self.last_error is not None:
            status = "degraded"
        elif self.last is not None and self.last.get("skipped_reason"):
            # Writes committed but part of the pass (the blind-gate count read) did not run.
            status = "partial"
        elif self.passes > 0:
            status = "ok"
        else:
            status = "starting"
        return {
            "status": status,
            "interval_sec": self.interval_sec,
            "retention_days": self.retention_days,
            "passes": self.passes,
            "consecutive_failures": self.consecutive_failures,
            "last_prune_at": self._last_prune_at.isoformat() if self._last_prune_at else None,
            "last": self.last,
            "last_error": self.last_error,
        }

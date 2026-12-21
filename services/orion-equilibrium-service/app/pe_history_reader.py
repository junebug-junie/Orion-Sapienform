"""Read-only reader for ``substrate_node_prediction_error_history`` (and, for the three alarms,
``substrate_node_signal_history`` since PE retire Patch 2).

Written by orion-substrate-runtime (one row per real observed_at advance of a
``node:substrate.*`` node, manual_migration_node_prediction_error_history_v1.sql);
already read the same way by orion-attention-runtime
(app/store.py ``fetch_node_prediction_error_history``). Feeds
``orion.attention.pe_history_cache.NodePeHistoryCache`` for the
self_signal_episode gate.

Reuses ``AttentionSelfModelReader``'s cached psycopg2 connection, its enforced
``SET default_transaction_read_only = on`` and its rate-limited failure log.
Unlike that reader, a failure RAISES: the cache's contract is "raise on a read
error, the caller decides" -- and the gate's decision is "every signal is
absent this poll", never "every signal is calm".
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging

from orion.postgres.dsn import is_permission_denied, is_statement_timeout

from .attention_self_model_reader import AttentionSelfModelReader

logger = logging.getLogger("orion.equilibrium.pe_history_reader")


class NodePeHistoryReadError(RuntimeError):
    pass


class NodePeHistoryReader(AttentionSelfModelReader):
    # A hung Postgres must not block the poll thread forever (review 2026-10-14).
    CONNECT_TIMEOUT_SEC = 10
    STATEMENT_TIMEOUT_MS = 20000

    def _connect(self):
        if not (self._dsn or "").strip():
            return None
        dsn = self._dsn
        if "connect_timeout" not in dsn:
            dsn = f"{dsn}{'&' if '?' in dsn else '?'}connect_timeout={self.CONNECT_TIMEOUT_SEC}"
        saved, self._dsn = self._dsn, dsn
        try:
            conn = super()._connect()
        finally:
            self._dsn = saved
        if conn is not None:
            try:
                with conn.cursor() as cur:
                    cur.execute(f"SET statement_timeout = {int(self.STATEMENT_TIMEOUT_MS)};")
            except Exception:
                self._log_failure("node_pe_history_reader_statement_timeout_failed")
        return conn

    def fetch_since(self, since: datetime) -> list[tuple[str, datetime, float]]:
        conn = self._get_conn()
        if conn is None:
            raise NodePeHistoryReadError("postgres unavailable")
        try:
            from orion.prediction.signal_history_sql import HISTORY_WITH_MOVED_SOURCE_SQL

            with conn.cursor() as cur:
                # The alarms come from substrate_node_signal_history (PE retire
                # Patch 2); the derived table has no bind parameters, so %s stays the only one.
                cur.execute(
                    f"""
                    SELECT node_id, observed_at, value
                    FROM {HISTORY_WITH_MOVED_SOURCE_SQL}
                    WHERE observed_at >= %s
                    ORDER BY observed_at
                    """,
                    (since,),
                )
                rows = cur.fetchall()
        except Exception as exc:
            if is_permission_denied(exc):
                event = "node_pe_history_reader_permission_denied sqlstate=42501"
            elif is_statement_timeout(exc):
                event = "node_pe_history_reader_statement_timeout sqlstate=57014"
            else:
                event = "node_pe_history_reader_query_failed"
            self._log_failure(event)
            self.close()
            raise NodePeHistoryReadError(type(exc).__name__) from exc
        self._consecutive_failures = 0
        if not rows:
            if not self._empty_logged:
                logger.info("node_pe_history_reader_empty rows=0")
                self._empty_logged = True
            return []
        self._empty_logged = False
        out: list[tuple[str, datetime, float]] = []
        for node_id, observed_at, value in rows:
            if observed_at is None or value is None:
                continue
            if observed_at.tzinfo is None:
                observed_at = observed_at.replace(tzinfo=timezone.utc)
            out.append((str(node_id), observed_at, float(value)))
        return out

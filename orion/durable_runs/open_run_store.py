"""Short list of unfinished unadmitted durable runs.

GPU-booked runs already live in ``durable_admission_runs`` (``terminal IS NULL``).
The older runner path used to find unfinished work by walking every LangGraph
checkpoint thread. After a restart that walk opened every saved head (issue #5903).
This store is the runner-owned list: ``start_run`` inserts, finish/abandon sets
``terminal``, boot and the periodic retry read ``terminal IS NULL`` only.

Direct Postgres write, same as ``DurableRunRegistryStore``. Boot resume cannot wait
on the bus, and this service already writes its run registry that way.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


TERMINAL_STATUSES = frozenset({"completed", "failed", "abandoned"})


class MemoryOpenRunStore:
    """In-process list for tests and for a saver that has no database."""

    def __init__(self) -> None:
        self._rows: dict[str, dict[str, Any]] = {}

    async def ensure_ready(self) -> None:
        return

    async def record_start(self, run_id: str, workflow: str, started_at: datetime | None = None) -> None:
        if run_id in self._rows and self._rows[run_id]["terminal"] is None:
            return
        self._rows[run_id] = {
            "run_id": run_id,
            "workflow": workflow,
            "started_at": started_at or datetime.now(timezone.utc),
            "terminal": None,
        }

    async def mark_terminal(self, run_id: str, terminal: str) -> None:
        if terminal not in TERMINAL_STATUSES:
            raise ValueError(f"invalid terminal status: {terminal}")
        row = self._rows.get(run_id)
        if row is None or row["terminal"] is not None:
            return
        row["terminal"] = terminal

    async def list_unfinished(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._rows.values() if row["terminal"] is None]


class PostgresOpenRunStore:
    def __init__(self, pool: Any) -> None:
        self.pool = pool

    async def ensure_ready(self) -> None:
        """Raises when the table is missing, or when this login cannot read it or write it. A list that can be read and
        not written would answer "nothing unfinished" for good."""
        async with self.pool.connection() as conn:
            await conn.execute("SELECT run_id FROM durable_runner_open_runs LIMIT 0")
            cur = await conn.execute(
                "SELECT p FROM unnest(ARRAY['INSERT', 'UPDATE']) AS p "
                "WHERE NOT has_table_privilege('durable_runner_open_runs', p)")
            missing = [row["p"] for row in await cur.fetchall()]
        if missing:
            raise PermissionError(f"durable_runner_open_runs: this login lacks {', '.join(missing)}")

    async def record_start(self, run_id: str, workflow: str, started_at: datetime | None = None) -> None:
        started = started_at or datetime.now(timezone.utc)
        async with self.pool.connection() as conn:
            await conn.execute(
                "INSERT INTO durable_runner_open_runs (run_id, workflow, started_at, terminal) "
                "VALUES (%s, %s, %s, NULL) ON CONFLICT (run_id) DO UPDATE "
                # Asked for again after it ended without a result: back on the list, or a restart would lose it.
                "SET terminal = NULL, started_at = EXCLUDED.started_at "
                "WHERE durable_runner_open_runs.terminal IS NOT NULL",
                (run_id, workflow, started),
            )

    async def mark_terminal(self, run_id: str, terminal: str) -> None:
        if terminal not in TERMINAL_STATUSES:
            raise ValueError(f"invalid terminal status: {terminal}")
        async with self.pool.connection() as conn:
            await conn.execute(
                "UPDATE durable_runner_open_runs SET terminal=%s WHERE run_id=%s AND terminal IS NULL",
                (terminal, run_id),
            )

    async def list_unfinished(self) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(
                "SELECT run_id, workflow, started_at, terminal FROM durable_runner_open_runs "
                "WHERE terminal IS NULL ORDER BY started_at, run_id"
            )).fetchall()
        return [dict(row) for row in rows]


def open_run_store_for(checkpointer: Any, open_runs: Any = None) -> Any:
    if open_runs is not None:
        return open_runs
    pool = getattr(checkpointer, "conn", None)
    if pool is not None:
        return PostgresOpenRunStore(pool)
    return MemoryOpenRunStore()

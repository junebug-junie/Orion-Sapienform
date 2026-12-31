"""The one write of the weekly integration measure: one row per run in ``integration_measure``, never changed after.

Table: services/orion-sql-db/manual_migration_integration_measure_v1.sql. The columns are IntegrationMeasureV1's fields.
"""
from __future__ import annotations

from typing import Any

from psycopg.types.json import Jsonb

from orion.schemas.integration_measure import IntegrationMeasureV1

JSON_COLUMNS = frozenset({"parts_used", "dropped_parts", "left_out_kinds", "rows_by_part", "rows_dropped", "passes",
                          "passes_not_measured", "controls_failures", "controls_not_tested"})
COLUMNS: tuple[str, ...] = tuple(IntegrationMeasureV1.model_fields)
INSERT_SQL = (f"INSERT INTO integration_measure ({', '.join(COLUMNS)}) VALUES ({', '.join(f'%({c})s' for c in COLUMNS)}) "
              "ON CONFLICT (run_id) DO NOTHING")
STORED_SQL = "SELECT 1 AS found FROM integration_measure WHERE run_id = %s"


async def store_measure(pool: Any, row: IntegrationMeasureV1) -> bool:
    """True when this call wrote the row, False when the run already had one."""
    plain, values = row.model_dump(), row.model_dump(mode="json")
    async with pool.connection() as conn:
        cur = await conn.execute(INSERT_SQL, {c: Jsonb(values[c]) if c in JSON_COLUMNS else plain[c] for c in COLUMNS})
        return cur.rowcount == 1


async def has_measure(pool: Any, run_id: str) -> bool:
    async with pool.connection() as conn:
        return await (await conn.execute(STORED_SQL, (run_id,))).fetchone() is not None

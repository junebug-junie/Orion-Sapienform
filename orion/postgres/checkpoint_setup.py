"""Skip LangGraph's checkpoint setup when the migrations are already applied.

LangGraph's AsyncPostgresSaver.setup() always runs CREATE TABLE IF NOT EXISTS
on checkpoint_migrations first. Postgres checks CREATE on the schema before it
notices the table exists, so a role with no CREATE fails even when every
object is already there (issue #4795, proven for exo-exploration).

Call refuse_unless_current() and do not call setup() when it returns.
If the migration table is missing, behind the library, or ahead of it, boot
raises. Ahead means the ledger names a migration this image does not have.
The role cannot create or alter the objects, and it cannot INSERT the ledger
row. An operator applies migrations as postgres.
"""
from __future__ import annotations

ALLOWED_SCHEMAS = ("public", "gpu_pool")

# langgraph-checkpoint-postgres 3.1.2. Last index of MIGRATIONS (len - 1).
# The deploy preflight compares the live ledger to this number before compose,
# so a library bump refuses `up` and leaves the running container up.
# tests/test_d1_checkpoint_skip.py checks it against the library when that library is installed.
PINNED_CHECKPOINT_LATEST = 9


def schema_is_present(row) -> bool:
    """True when to_regnamespace found the schema.

    A connection with dict_row returns a mapping. A plain connection returns a tuple.
    Indexing a tuple with the column name raises TypeError and would stop boot.
    """
    if row is None:
        return False
    if isinstance(row, dict):
        return bool(row["present"])
    return bool(row[0])


def decide(table_present: bool, version: int | None, latest: int) -> str:
    """skip, missing, behind, or ahead. latest is the last MIGRATIONS index (len - 1).

    Ahead is a refusal. An image whose library is behind the ledger, or a row
    inserted above the real version, must not boot as if the set were current.
    """
    if not table_present:
        return "missing"
    if version is None or version < latest:
        return "behind"
    if version > latest:
        return "ahead"
    return "skip"


def version_sql(schema: str) -> str:
    if schema not in ALLOWED_SCHEMAS:
        raise ValueError(f"checkpoint schema {schema!r} is not public or gpu_pool")
    return f"SELECT max(v) AS v FROM {schema}.checkpoint_migrations"


def refusal(decision: str, schema: str, version: int | None, latest: int) -> str:
    return (
        f"checkpoint setup refused ({decision}): {schema}.checkpoint_migrations "
        f"version {version}, library wants {latest}. This role has no CREATE. "
        f"Apply LangGraph's checkpoint migrations as postgres, then restart."
    )


async def refuse_unless_current(pool, schema: str) -> None:
    """Raise when setup() would have to run DDL. Return when the latest migration is recorded.

    pool is a psycopg AsyncConnectionPool. This does not call saver.setup().
    """
    from langgraph.checkpoint.postgres.base import MIGRATIONS

    latest = len(MIGRATIONS) - 1
    async with pool.connection() as conn:
        row = await (await conn.execute(
            "SELECT to_regclass(%s) IS NOT NULL AS present",
            (f"{schema}.checkpoint_migrations",),
        )).fetchone()
        present = bool(row["present"])
        version = None
        if present:
            got = await (await conn.execute(version_sql(schema))).fetchone()
            version = None if got["v"] is None else int(got["v"])
    decision = decide(present, version, latest)
    if decision != "skip":
        raise RuntimeError(refusal(decision, schema, version, latest))

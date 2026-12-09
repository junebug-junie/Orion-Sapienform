"""DDL for orion-exo-exploration. Every table is prefixed exo_exploration_.

One CREATE TABLE statement per table plus its CREATE INDEX statements, applied
at boot by app/storage/repository.py::ensure_tables().

Boot DDL skips what already exists (issue #4795, D1 patch 2). The service runs
as its own limited role, orion_exo_exploration, which has no CREATE on schema
public and does not own these tables. Tested on Postgres 15.19 (the live
version) on 2026-12-09: for such a role, `CREATE TABLE IF NOT EXISTS` on a
table that already exists still fails ("permission denied for schema public"),
and `CREATE INDEX IF NOT EXISTS` on an index that already exists still fails
("must be owner of table"). So ensure_tables() asks to_regclass() first and
sends a statement only for an object that is missing. A NEW table or index
added here therefore needs a migration (or a superuser run) before deploy, or
boot fails for the limited role.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

SCHEMA = "public"


@dataclass(frozen=True)
class TableDDL:
    table: str
    create: str
    # (index name, CREATE INDEX statement)
    indexes: tuple[tuple[str, str], ...] = ()


LISTINGS_OBSERVED = TableDDL(
    table="exo_exploration_listings_observed",
    create="""
CREATE TABLE IF NOT EXISTS exo_exploration_listings_observed (
    observed_id           UUID PRIMARY KEY,
    source                VARCHAR NOT NULL,
    source_category       VARCHAR NOT NULL,
    external_listing_id   VARCHAR NOT NULL,
    url                    TEXT NOT NULL,
    title                  TEXT NOT NULL,
    price                  NUMERIC,
    price_raw              VARCHAR,
    description             TEXT,
    posted_or_renewed_at   TIMESTAMPTZ,
    raw_content_hash       VARCHAR NOT NULL,
    crawl_id               UUID NOT NULL,
    observed_at            TIMESTAMPTZ NOT NULL DEFAULT NOW()
)
""",
    indexes=(
        ("ix_exo_exploration_listings_observed_external_id",
         "CREATE INDEX IF NOT EXISTS ix_exo_exploration_listings_observed_external_id "
         "ON exo_exploration_listings_observed (external_listing_id)"),
        ("ix_exo_exploration_listings_observed_crawl_id",
         "CREATE INDEX IF NOT EXISTS ix_exo_exploration_listings_observed_crawl_id "
         "ON exo_exploration_listings_observed (crawl_id)"),
        ("ix_exo_exploration_listings_observed_observed_at",
         "CREATE INDEX IF NOT EXISTS ix_exo_exploration_listings_observed_observed_at "
         "ON exo_exploration_listings_observed (observed_at)"),
    ),
)

LISTINGS_CURRENT = TableDDL(
    table="exo_exploration_listings_current",
    create="""
CREATE TABLE IF NOT EXISTS exo_exploration_listings_current (
    external_listing_id   VARCHAR PRIMARY KEY,
    source                VARCHAR NOT NULL,
    source_category       VARCHAR NOT NULL,
    url                    TEXT NOT NULL,
    title                  TEXT NOT NULL,
    price                  NUMERIC,
    price_raw              VARCHAR,
    description             TEXT,
    posted_or_renewed_at   TIMESTAMPTZ,
    first_seen_at          TIMESTAMPTZ NOT NULL,
    last_seen_at            TIMESTAMPTZ NOT NULL,
    times_seen              INTEGER NOT NULL DEFAULT 1,
    is_currently_listed     BOOLEAN NOT NULL DEFAULT TRUE,
    interest_score           DOUBLE PRECISION NOT NULL DEFAULT 0,
    interest_reasons         JSONB NOT NULL DEFAULT '[]'::jsonb,
    possible_duplicate_of    VARCHAR,
    expires_at               TIMESTAMPTZ NOT NULL
)
""",
    indexes=(
        ("ix_exo_exploration_listings_current_category",
         "CREATE INDEX IF NOT EXISTS ix_exo_exploration_listings_current_category "
         "ON exo_exploration_listings_current (source_category)"),
        ("ix_exo_exploration_listings_current_interest_score",
         "CREATE INDEX IF NOT EXISTS ix_exo_exploration_listings_current_interest_score "
         "ON exo_exploration_listings_current (interest_score DESC)"),
        ("ix_exo_exploration_listings_current_expires_at",
         "CREATE INDEX IF NOT EXISTS ix_exo_exploration_listings_current_expires_at "
         "ON exo_exploration_listings_current (expires_at)"),
        ("ix_exo_exploration_listings_current_is_currently_listed",
         "CREATE INDEX IF NOT EXISTS ix_exo_exploration_listings_current_is_currently_listed "
         "ON exo_exploration_listings_current (is_currently_listed)"),
    ),
)

CRAWL_RUNS = TableDDL(
    table="exo_exploration_crawl_runs",
    create="""
CREATE TABLE IF NOT EXISTS exo_exploration_crawl_runs (
    crawl_id            UUID PRIMARY KEY,
    started_at           TIMESTAMPTZ NOT NULL,
    finished_at           TIMESTAMPTZ,
    categories_crawled    JSONB NOT NULL DEFAULT '[]'::jsonb,
    listings_seen          INTEGER NOT NULL DEFAULT 0,
    new_listings            INTEGER NOT NULL DEFAULT 0,
    errors                  INTEGER NOT NULL DEFAULT 0,
    status                  VARCHAR NOT NULL DEFAULT 'running'
)
""",
    indexes=(
        ("ix_exo_exploration_crawl_runs_started_at",
         "CREATE INDEX IF NOT EXISTS ix_exo_exploration_crawl_runs_started_at "
         "ON exo_exploration_crawl_runs (started_at DESC)"),
    ),
)

INTEREST_RULES = TableDDL(
    table="exo_exploration_interest_rules",
    create="""
CREATE TABLE IF NOT EXISTS exo_exploration_interest_rules (
    rule_id       UUID PRIMARY KEY,
    category_url   TEXT,
    keyword         VARCHAR,
    min_price       NUMERIC,
    max_price       NUMERIC,
    weight          DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    added_by        VARCHAR NOT NULL DEFAULT 'seed',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
)
""",
    indexes=(
        ("ix_exo_exploration_interest_rules_keyword",
         "CREATE INDEX IF NOT EXISTS ix_exo_exploration_interest_rules_keyword "
         "ON exo_exploration_interest_rules (keyword)"),
    ),
)

TABLES: tuple[TableDDL, ...] = (LISTINGS_OBSERVED, LISTINGS_CURRENT, CRAWL_RUNS, INTEREST_RULES)

# The table privileges the service's role needs, by table. Equal to the registry
# (config/integration/postgres_table_writers.yaml) and the role SQL; tests/test_d1_exo_role_sql.py
# pins all three together. /readyz reports any of these the logged-in role lacks.
REQUIRED_PRIVILEGES: dict[str, tuple[str, ...]] = {
    "exo_exploration_crawl_runs": ("SELECT", "INSERT", "UPDATE"),
    "exo_exploration_interest_rules": ("SELECT", "INSERT"),
    "exo_exploration_listings_current": ("SELECT", "INSERT", "UPDATE", "DELETE"),
    "exo_exploration_listings_observed": ("SELECT", "INSERT", "DELETE"),
}

# Tables and indexes this service needs that do not exist. The limited role cannot create them
# (issue #4795), so each one needs a migration.
MISSING_OBJECTS_SQL = """
SELECT o FROM unnest(%s::text[]) AS req(o) WHERE to_regclass('public.' || o) IS NULL ORDER BY o
"""

# Privileges the logged-in role lacks on tables that DO exist (a missing table is reported above).
MISSING_PRIVILEGES_SQL = """
SELECT t, p FROM unnest(%s::text[], %s::text[]) AS req(t, p)
WHERE to_regclass('public.' || t) IS NOT NULL
  AND NOT has_table_privilege(current_user, to_regclass('public.' || t)::oid, p)
ORDER BY t, p
"""


def object_names() -> list[str]:
    """Every table and index name in TABLES."""
    return [n for t in TABLES for n in (t.table, *(name for name, _ in t.indexes))]


def privilege_pairs() -> tuple[list[str], list[str]]:
    pairs = [(t, p) for t, privs in REQUIRED_PRIVILEGES.items() for p in privs]
    return [t for t, _ in pairs], [p for _, p in pairs]


def missing_ddl(exists: Callable[[str], bool]) -> list[str]:
    """The DDL statements still needed, in order. `exists` takes a schema-qualified
    name (public.<table or index>) and says whether to_regclass() finds it.

    A missing table brings all its indexes with it (the index names are new too).
    An existing table gets only the indexes that are missing.
    """
    out: list[str] = []
    for t in TABLES:
        if not exists(f"{SCHEMA}.{t.table}"):
            out.append(t.create)
            out.extend(sql for _, sql in t.indexes)
            continue
        out.extend(sql for name, sql in t.indexes if not exists(f"{SCHEMA}.{name}"))
    return out

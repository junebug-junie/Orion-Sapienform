"""Postgres integration test for the real `ON CONFLICT ... DO UPDATE` upsert
path. Mirrors services/orion-substrate-telemetry/tests/test_integration_postgres.py's
conditional-skip convention: `pytest.mark.integration` (registered in
pyproject.toml, "optional tests requiring external services (set
RUN_INTEGRATION=1)") plus an explicit skip when RUN_INTEGRATION or a
reachable POSTGRES_URI/EXO_EXPLORATION_PG_DSN is absent, so a plain local
`pytest` run never fails for lacking Postgres.
"""
from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from datetime import datetime, timedelta, timezone

import pytest

pytestmark = pytest.mark.integration


def _pg_dsn() -> str:
    return (
        os.environ.get("EXO_EXPLORATION_PG_DSN")
        or os.environ.get("POSTGRES_URI")
        or ""
    ).strip()


@pytest.fixture
def repo(monkeypatch):
    if os.environ.get("RUN_INTEGRATION") != "1":
        pytest.skip("RUN_INTEGRATION=1 not set")
    dsn = _pg_dsn()
    if not dsn:
        pytest.fail("RUN_INTEGRATION=1 requires EXO_EXPLORATION_PG_DSN or POSTGRES_URI")
    os.environ.setdefault("EXO_EXPLORATION_PG_DSN", dsn)
    # settings is built once at first import (maybe by a unit test, with no DSN set), and it has no
    # default DSN any more (D1 patch 2), so point it at the test database explicitly.
    from app.settings import settings

    monkeypatch.setattr(settings, "exo_exploration_pg_dsn", dsn)

    import psycopg2

    try:
        conn = psycopg2.connect(dsn)
        conn.close()
    except Exception as exc:  # noqa: BLE001
        # RUN_INTEGRATION=1 means "these tests must run": an unreachable database is a failure, not a skip,
        # or the CI job could go green with zero assertions (PR #4838, Orion round 3).
        pytest.fail(f"RUN_INTEGRATION=1 but Postgres is unreachable at the test DSN: {exc}")

    from app.storage import repository

    repository.ensure_tables()
    yield repository


def test_ensure_tables_seeds_interest_rules_exactly_once(repo):
    rules = repo.list_interest_rules()
    assert len(rules) >= 30  # 3 category rows + 29 seed keywords
    keyword_rows = [r for r in rules if r["keyword"]]
    category_rows = [r for r in rules if r["category_url"]]
    assert len(category_rows) == 3
    assert any(r["keyword"] == "gpu" for r in keyword_rows)

    # ensure_tables is idempotent: calling it again must not duplicate seed rows.
    repo.ensure_tables()
    rules_again = repo.list_interest_rules()
    assert len(rules_again) == len(rules)


def test_upsert_current_insert_then_conflict_update_increments_times_seen(repo):
    external_id = f"test-{uuid.uuid4().hex[:12]}"
    try:
        repo.upsert_current(
            external_listing_id=external_id,
            source="ksl",
            source_category="https://classifieds.ksl.com/search/cat/Computers",
            url=f"https://classifieds.ksl.com/listing/{external_id}",
            title="Test GPU listing",
            price=500.0,
            price_raw="$500.00",
            description=None,
            posted_or_renewed_at=None,
            interest_score=1.0,
            interest_reasons=["keyword:'gpu' matched title/description (+1)"],
            possible_duplicate_of=None,
            retention_days=14,
        )
        row = repo.get_current(external_id)
        assert row is not None
        assert row["times_seen"] == 1
        assert float(row["interest_score"]) == 1.0

        # A renewal: same external_listing_id, updated fields -- must UPDATE
        # the existing row, never insert a second one.
        repo.upsert_current(
            external_listing_id=external_id,
            source="ksl",
            source_category="https://classifieds.ksl.com/search/cat/Computers",
            url=f"https://classifieds.ksl.com/listing/{external_id}",
            title="Test GPU listing (renewed)",
            price=475.0,
            price_raw="$475.00",
            description="Now with a description.",
            posted_or_renewed_at=datetime.now(timezone.utc),
            interest_score=1.5,
            interest_reasons=["keyword:'gpu' matched title/description (+1)", "price band (+0.5)"],
            possible_duplicate_of=None,
            retention_days=14,
        )
        row_after = repo.get_current(external_id)
        assert row_after["times_seen"] == 2
        assert row_after["title"] == "Test GPU listing (renewed)"
        assert float(row_after["price"]) == 475.0
        assert float(row_after["interest_score"]) == 1.5

        rows = repo.list_finds(category="https://classifieds.ksl.com/search/cat/Computers")
        matching = [r for r in rows if r["external_listing_id"] == external_id]
        assert len(matching) == 1  # never a second row for the same listing id
    finally:
        import psycopg2

        conn = psycopg2.connect(_pg_dsn())
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM exo_exploration_listings_current WHERE external_listing_id = %s",
                    (external_id,),
                )
                cur.execute(
                    "DELETE FROM exo_exploration_listings_observed WHERE external_listing_id = %s",
                    (external_id,),
                )
            conn.commit()
        finally:
            conn.close()


def test_list_current_by_normalized_flags_possible_duplicate_candidate(repo):
    external_id = f"test-{uuid.uuid4().hex[:12]}"
    try:
        repo.upsert_current(
            external_listing_id=external_id,
            source="ksl",
            source_category="https://classifieds.ksl.com/search/cat/Computers",
            url=f"https://classifieds.ksl.com/listing/{external_id}",
            title="Duplicate Test Widget",
            price=42.0,
            price_raw="$42.00",
            description=None,
            posted_or_renewed_at=None,
            interest_score=0.0,
            interest_reasons=[],
            possible_duplicate_of=None,
            retention_days=14,
        )
        from app.crawl.dedup import normalize_title

        matches = repo.list_current_by_normalized(
            normalize_title("Duplicate Test Widget"), 42.0, "https://classifieds.ksl.com/search/cat/Computers"
        )
        assert any(m["external_listing_id"] == external_id for m in matches)

        no_matches = repo.list_current_by_normalized(
            normalize_title("Totally Different Title"), 42.0, "https://classifieds.ksl.com/search/cat/Computers"
        )
        assert not any(m["external_listing_id"] == external_id for m in no_matches)
    finally:
        import psycopg2

        conn = psycopg2.connect(_pg_dsn())
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM exo_exploration_listings_current WHERE external_listing_id = %s",
                    (external_id,),
                )
            conn.commit()
        finally:
            conn.close()


def test_mark_not_seen_since_crawl_then_mark_expired_is_a_real_two_stage_lifecycle(repo):
    """Review finding, 2026-09-04: `mark_expired` used to UPDATE
    is_currently_listed=FALSE and DELETE the same rows (both on
    `expires_at <= NOW()`) inside one transaction that only commits at the
    end -- no reader could ever observe a persisted FALSE row before it was
    gone. This proves the real, now-separate lifecycle: a row not touched
    by a later crawl goes inactive but stays queryable, then is deleted only
    once genuinely past its retention window.
    """
    external_id = f"test-{uuid.uuid4().hex[:12]}"
    # A synthetic, uniquely-namespaced category rather than a real KSL
    # category URL -- this table also holds real production rows from the
    # live crawler (this service runs in Docker against the same DB this
    # test connects to), and mark_not_seen_since_crawl's WHERE clause
    # matches on source_category, so reusing a real category would also
    # flip every real row in it. Confirmed live: first version of this test
    # used the real Computers category URL and asserted `changed == 1`; it
    # actually returned 12, having just flipped 12 real live listings.
    category = f"https://test.invalid/category/{uuid.uuid4().hex[:8]}"
    try:
        first_seen = datetime.now(timezone.utc)
        repo.upsert_current(
            external_listing_id=external_id,
            source="ksl",
            source_category=category,
            url=f"https://classifieds.ksl.com/listing/{external_id}",
            title="Lifecycle Test GPU",
            price=100.0,
            price_raw="$100.00",
            description=None,
            posted_or_renewed_at=None,
            interest_score=1.0,
            interest_reasons=["keyword:'gpu' matched title/description (+1)"],
            possible_duplicate_of=None,
            retention_days=14,
            seen_at=first_seen,
        )
        row = repo.get_current(external_id)
        assert row["is_currently_listed"] is True

        # A later crawl of the same category that did NOT see this listing
        # again (it fell off KSL) -- started_at is after first_seen, so this
        # row's last_seen_at predates it.
        later_crawl_started_at = first_seen + timedelta(seconds=1)
        changed = repo.mark_not_seen_since_crawl(category, later_crawl_started_at)
        assert changed == 1

        row_after = repo.get_current(external_id)
        # The real assertion this bug broke: the row is STILL READABLE, and
        # its inactive state is now genuinely persisted and observable --
        # not deleted in the same breath it was marked.
        assert row_after is not None
        assert row_after["is_currently_listed"] is False

        inactive_finds = repo.list_finds(category=category, status="inactive")
        assert any(f["external_listing_id"] == external_id for f in inactive_finds)

        # mark_expired must NOT delete it yet -- expires_at is 14 days out,
        # only is_currently_listed changed, not retention.
        repo.mark_expired(retention_days=14)
        assert repo.get_current(external_id) is not None
    finally:
        import psycopg2

        conn = psycopg2.connect(_pg_dsn())
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM exo_exploration_listings_current WHERE external_listing_id = %s",
                    (external_id,),
                )
            conn.commit()
        finally:
            conn.close()


def test_mark_expired_deletes_rows_past_retention_regardless_of_listed_state(repo):
    external_id = f"test-{uuid.uuid4().hex[:12]}"
    try:
        long_ago = datetime.now(timezone.utc) - timedelta(days=30)
        repo.upsert_current(
            external_listing_id=external_id,
            source="ksl",
            source_category="https://classifieds.ksl.com/search/cat/Computers",
            url=f"https://classifieds.ksl.com/listing/{external_id}",
            title="Expired Test Widget",
            price=10.0,
            price_raw="$10.00",
            description=None,
            posted_or_renewed_at=None,
            interest_score=0.0,
            interest_reasons=[],
            possible_duplicate_of=None,
            retention_days=14,
            seen_at=long_ago,  # expires_at = long_ago + 14 days, already past
        )
        assert repo.get_current(external_id) is not None
        repo.mark_expired(retention_days=14)
        assert repo.get_current(external_id) is None
    finally:
        import psycopg2

        conn = psycopg2.connect(_pg_dsn())
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM exo_exploration_listings_current WHERE external_listing_id = %s",
                    (external_id,),
                )
            conn.commit()
        finally:
            conn.close()


# --- D1 patch 2: the service works as its own limited role ---------------------
# Applies the REAL role SQL (scripts/sql/2026-12-09_create_role_orion_exo_exploration.sql), not a copy of
# its grants (Orion round 2 on PR #4838). Only two things change: the role name (a test role, so a CI or
# local run never touches the real one) and the psql variable :'pw', which psycopg2 cannot fill.
_LIMITED_ROLE = "orion_exo_exploration_it"
_LIMITED_PW = "it0123456789abcdef0123456789"  # >= 24 chars: the file refuses shorter
_ROLE_SQL = (Path(__file__).resolve().parents[3] / "scripts" / "sql"
             / "2026-12-09_create_role_orion_exo_exploration.sql")


def _scram_verifier(password: str) -> str:
    import importlib.util

    path = Path(__file__).resolve().parents[3] / "scripts" / "pg_scram_verifier.py"
    spec = importlib.util.spec_from_file_location("pg_scram_verifier", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.scram_sha256_verifier(password)


def _role_sql_for_test(db: str) -> str:
    text = _ROLE_SQL.read_text(encoding="utf-8")
    body = text[text.index("BEGIN;"):text.index("COMMIT;") + len("COMMIT;")]
    body = re.sub(r"\borion_exo_exploration\b", _LIMITED_ROLE, body)
    body = body.replace(":'pw_mode'", "'given'")
    body = body.replace(":'pw'", "'" + _scram_verifier(_LIMITED_PW) + "'")  # the file takes a verifier only
    return body.replace("DATABASE conjourney", f'DATABASE "{db}"')


def test_boot_and_writes_work_as_a_limited_role_without_create(repo, monkeypatch):
    """Issue #4795: ensure_tables() must not send DDL the limited role cannot run."""
    import psycopg2
    from psycopg2.extensions import make_dsn, parse_dsn

    from app.settings import settings

    admin = psycopg2.connect(_pg_dsn())
    admin.autocommit = True
    try:
        with admin.cursor() as cur:
            cur.execute("SELECT current_database()")
            (db,) = cur.fetchone()
            cur.execute(_role_sql_for_test(db))
            cur.execute("SELECT has_schema_privilege(%s, 'public', 'CREATE')", (_LIMITED_ROLE,))
            (can_create,) = cur.fetchone()
        if can_create:
            pytest.skip("PUBLIC still has CREATE on schema public here; this test needs Postgres 15+ defaults")

        parts = parse_dsn(_pg_dsn())
        parts.update(user=_LIMITED_ROLE, password=_LIMITED_PW)
        monkeypatch.setattr(settings, "exo_exploration_pg_dsn", make_dsn(**parts))

        repo.ensure_tables()  # failed before the fix: permission denied for schema public

        from app.storage.pg import pg_conn

        with pg_conn() as conn, conn.cursor() as cur:  # the drift check ties this name to current_role
            cur.execute("SELECT current_user, application_name FROM pg_stat_activity WHERE pid = pg_backend_pid()")
            assert cur.fetchone() == (_LIMITED_ROLE, "orion-exo-exploration")

        crawl_id = uuid.uuid4()
        started = datetime.now(timezone.utc)
        repo.create_crawl_run(crawl_id, started)
        repo.finish_crawl_run(
            crawl_id, finished_at=started, categories_crawled=["x"], listings_seen=0,
            new_listings=0, errors=0, status="ok",
        )
        assert any(str(r["crawl_id"]) == str(crawl_id) for r in repo.list_crawl_runs(limit=500))

        # Every write path, as the limited role, so a trimmed grant fails here and not in production.
        category = f"https://example.invalid/limited-role-{uuid.uuid4().hex[:8]}"
        ext_id = f"it-{uuid.uuid4().hex[:12]}"
        listing = dict(
            external_listing_id=ext_id, source="ksl", source_category=category,
            url=f"https://classifieds.ksl.com/listing/{ext_id}", title="Limited Role Widget", price=5.0,
            price_raw="$5.00", description=None, posted_or_renewed_at=None, interest_score=0.0,
            interest_reasons=[], possible_duplicate_of=None, retention_days=14,
        )
        long_ago = started - timedelta(days=30)
        repo.upsert_current(**listing, seen_at=long_ago)
        repo.upsert_current(**listing, seen_at=long_ago)  # ON CONFLICT DO UPDATE path
        repo.insert_observed(
            source="ksl", source_category=category, external_listing_id=ext_id, url=listing["url"],
            title=listing["title"], price=5.0, price_raw="$5.00", description=None,
            posted_or_renewed_at=None, raw_content_hash="h", crawl_id=crawl_id, observed_at=long_ago,
        )
        repo.mark_not_seen_since_crawl(category, started)
        repo.mark_expired(retention_days=14)
        assert repo.get_current(ext_id) is None  # expired 16 days ago: deleted by the limited role

        # /readyz runs its privilege query for real: ready now, and names a privilege once it is revoked.
        from app.routers import health

        assert health.readyz()["role"] == _LIMITED_ROLE
        with admin.cursor() as cur:
            cur.execute(f"REVOKE DELETE ON public.exo_exploration_listings_observed FROM {_LIMITED_ROLE}")
        resp = health.readyz()
        assert resp.status_code == 503 and b"DELETE on exo_exploration_listings_observed" in resp.body
        assert b'"missing_objects":[]' in resp.body
        # A dropped index is a missing object, not a privilege (the role could not recreate it).
        with admin.cursor() as cur:
            cur.execute("DROP INDEX ix_exo_exploration_crawl_runs_started_at")
        resp = health.readyz()
        assert b'"missing_objects":["ix_exo_exploration_crawl_runs_started_at"]' in resp.body
        limited_dsn = settings.exo_exploration_pg_dsn
        monkeypatch.setattr(settings, "exo_exploration_pg_dsn", _pg_dsn())
        repo.ensure_tables()  # the superuser puts the index back for later tests
        monkeypatch.setattr(settings, "exo_exploration_pg_dsn", limited_dsn)

        limited = psycopg2.connect(settings.exo_exploration_pg_dsn)
        try:
            with limited.cursor() as cur, pytest.raises(psycopg2.errors.InsufficientPrivilege):
                cur.execute("CREATE TABLE exo_exploration_not_allowed (id int)")
        finally:
            limited.close()
    finally:
        with admin.cursor() as cur:
            cur.execute("DELETE FROM exo_exploration_crawl_runs WHERE status = 'ok' AND categories_crawled = '[\"x\"]'::jsonb")
            cur.execute("DELETE FROM exo_exploration_listings_current WHERE source_category LIKE 'https://example.invalid/limited-role-%'")
            cur.execute("DELETE FROM exo_exploration_listings_observed WHERE source_category LIKE 'https://example.invalid/limited-role-%'")
            cur.execute(f"DROP OWNED BY {_LIMITED_ROLE}")
            cur.execute(f"DROP ROLE IF EXISTS {_LIMITED_ROLE}")
        admin.close()

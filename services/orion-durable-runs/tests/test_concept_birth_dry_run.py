"""Nightly birth dry-run writes the ladder and never a concept page while apply is false."""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SERVICE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_DIR.parents[1]
for p in (str(REPO_ROOT), str(SERVICE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.concept_birth_dry_run import ConceptBirthDryRunner, _psycopg_sql  # noqa: E402
from app.settings import Settings  # noqa: E402
from orion.memory.pages.birth import ARCHIVE_CANDIDATES_SQL, BIRTH_DEMAND_SQL  # noqa: E402


class FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    async def fetchall(self):
        return list(self._rows)

    async def fetchone(self):
        return self._rows[0] if self._rows else None


class FakeConn:
    def __init__(self, db):
        self.db = db

    async def execute(self, sql, params=None):
        self.db.calls.append((sql, params))
        text = " ".join(sql.split())
        if "FROM by_referent" in sql or "juniper_spoke_turns" in sql and "referent_key" in sql:
            return FakeCursor(self.db.demand)
        if "all_hub_total_turns" in sql:
            return FakeCursor([self.db.totals])
        if "page:concept:%" in sql and "DISTINCT" in sql:
            return FakeCursor([{"concept_id": c} for c in self.db.existing])
        return FakeCursor([])

    async def commit(self):
        self.db.commits += 1

    async def rollback(self):
        return None


class FakePool:
    def __init__(self):
        self.calls: list[tuple[str, Any]] = []
        self.commits = 0
        self.demand = [{
            "referent_key": "concept:drag-race",
            "all_hub_turns": 4,
            "juniper_spoke_turns": 3,
            "distinct_memories": 2,
        }]
        self.totals = {"all_hub_total_turns": 10, "juniper_spoke_total_turns": 8}
        self.existing: list[str] = []

    def connection(self):
        pool = self

        class _CM:
            async def __aenter__(self_inner):
                return FakeConn(pool)

            async def __aexit__(self_inner, *exc):
                return False

        return _CM()


def test_apply_flag_ships_false():
    assert Settings.model_fields["memory_page_birth_apply"].default is False


def test_psycopg_sql_escapes_like_percents_and_swaps_placeholders():
    demand = _psycopg_sql(BIRTH_DEMAND_SQL)
    assert "episode_memory:%%" in demand
    assert "%s" in demand
    assert "$1" not in demand
    archive = _psycopg_sql(ARCHIVE_CANDIDATES_SQL)
    assert "page:concept:%%" in archive
    assert "%s" in archive
    ten = _psycopg_sql("SELECT $10, $1")
    assert ten == "SELECT %s, %s"
    assert "%s0" not in ten


def test_dry_run_upserts_ladder_and_writes_no_concept_page(tmp_path):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    pool = FakePool()
    settings = Settings.model_construct(
        memory_page_birth_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    runner = ConceptBirthDryRunner(settings=settings, pool=pool, wiki_root=wiki)
    report = asyncio.run(runner.run_once(now=datetime(2026, 12, 31, 8, 5, tzinfo=timezone.utc)))
    assert report.after_denylist == 1
    sqls = " ".join(sql for sql, _ in pool.calls)
    assert "memory_page_birth_dry_run" in sqls
    assert "self_concept_history" not in sqls or "INSERT INTO self_concept_history" not in sqls
    assert "INSERT INTO self_concept_history" not in sqls


def test_missing_wiki_dir_does_not_mark_candidates_eligible(tmp_path):
    pool = FakePool()
    missing = tmp_path / "wiki"
    settings = Settings.model_construct(
        memory_page_birth_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(missing),
    )
    runner = ConceptBirthDryRunner(settings=settings, pool=pool, wiki_root=missing)
    report = asyncio.run(runner.run_once(now=datetime(2026, 12, 31, 8, 5, tzinfo=timezone.utc)))
    assert report.after_denylist == 0
    sqls = " ".join(sql for sql, _ in pool.calls)
    assert "INSERT INTO memory_page_birth_dry_run" not in sqls


def test_scratch_slug_blocks_a_colliding_referent(tmp_path):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "drag-race.md").write_text("wiki:drag-race v1\nDrag race\nA Saturday run.\n", encoding="utf-8")
    pool = FakePool()
    settings = Settings.model_construct(
        memory_page_birth_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    runner = ConceptBirthDryRunner(settings=settings, pool=pool, wiki_root=wiki)
    report = asyncio.run(runner.run_once(now=datetime(2026, 12, 31, 8, 5, tzinfo=timezone.utc)))
    assert report.after_denylist == 0
    assert report.candidates[0].scratch_collision is True
    assert report.candidates[0].eligible is False


def test_demand_query_error_is_not_reported_as_an_empty_ladder(tmp_path):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    pool = FakePool()

    class BoomConn(FakeConn):
        async def execute(self, sql, params=None):
            raise RuntimeError("grant miss")

    class BoomPool(FakePool):
        def connection(self):
            pool = self

            class _CM:
                async def __aenter__(self_inner):
                    return BoomConn(pool)

                async def __aexit__(self_inner, *exc):
                    return False

            return _CM()

    settings = Settings.model_construct(
        memory_page_birth_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    runner = ConceptBirthDryRunner(settings=settings, pool=BoomPool(), wiki_root=wiki)
    try:
        asyncio.run(runner.run_once(now=datetime(2026, 12, 31, 8, 5, tzinfo=timezone.utc)))
    except RuntimeError as exc:
        assert "grant miss" in str(exc)
    else:
        raise AssertionError("a demand query error must fail the tick, not look like no demand")


def test_grant_miss_is_not_reported_as_an_empty_ladder(tmp_path):
    from psycopg.errors import InsufficientPrivilege

    wiki = tmp_path / "wiki"
    wiki.mkdir()

    class GrantConn(FakeConn):
        async def execute(self, sql, params=None):
            raise InsufficientPrivilege("permission denied for table memory_page_read")

        async def rollback(self):
            return None

    class GrantPool(FakePool):
        def connection(self):
            pool = self

            class _CM:
                async def __aenter__(self_inner):
                    return GrantConn(pool)

                async def __aexit__(self_inner, *exc):
                    return False

            return _CM()

    settings = Settings.model_construct(
        memory_page_birth_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    runner = ConceptBirthDryRunner(settings=settings, pool=GrantPool(), wiki_root=wiki)
    try:
        asyncio.run(runner.run_once(now=datetime(2026, 12, 31, 8, 5, tzinfo=timezone.utc)))
    except InsufficientPrivilege:
        pass
    else:
        raise AssertionError("a grant miss must fail the tick, not look like no demand")


def test_archive_query_error_fails_the_tick(tmp_path):
    wiki = tmp_path / "wiki"
    wiki.mkdir()

    class ArchiveBoomConn(FakeConn):
        async def execute(self, sql, params=None):
            if "latest_open" in sql or "unused_30d" in sql or "last_open" in sql:
                raise RuntimeError("archive query failed")
            return await super().execute(sql, params)

    class ArchiveBoomPool(FakePool):
        def connection(self):
            pool = self

            class _CM:
                async def __aenter__(self_inner):
                    return ArchiveBoomConn(pool)

                async def __aexit__(self_inner, *exc):
                    return False

            return _CM()

    settings = Settings.model_construct(
        memory_page_birth_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    runner = ConceptBirthDryRunner(settings=settings, pool=ArchiveBoomPool(), wiki_root=wiki)
    try:
        asyncio.run(runner.run_once(now=datetime(2026, 12, 31, 8, 5, tzinfo=timezone.utc)))
    except RuntimeError as exc:
        assert "archive query failed" in str(exc)
    else:
        raise AssertionError("an archive query error must fail the tick")


def test_missing_demand_table_skips_without_writing_a_zero_ladder(tmp_path):
    from psycopg.errors import UndefinedTable

    wiki = tmp_path / "wiki"
    wiki.mkdir()

    class MissingConn(FakeConn):
        async def execute(self, sql, params=None):
            raise UndefinedTable("memory_page_birth_dry_run")

        async def rollback(self):
            return None

    class MissingPool(FakePool):
        def connection(self):
            pool = self

            class _CM:
                async def __aenter__(self_inner):
                    return MissingConn(pool)

                async def __aexit__(self_inner, *exc):
                    return False

            return _CM()

    settings = Settings.model_construct(
        memory_page_birth_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    runner = ConceptBirthDryRunner(settings=settings, pool=MissingPool(), wiki_root=wiki)
    report = asyncio.run(runner.run_once(now=datetime(2026, 12, 31, 8, 5, tzinfo=timezone.utc)))
    assert report.after_denylist == 0
    assert report.candidates == ()


def test_missing_archive_table_still_writes_the_ladder(tmp_path):
    from psycopg.errors import UndefinedTable

    wiki = tmp_path / "wiki"
    wiki.mkdir()

    class ArchiveMissingConn(FakeConn):
        async def execute(self, sql, params=None):
            if "latest_open" in sql or "unused_30d" in sql or "last_open" in sql:
                raise UndefinedTable("memory_page_status")
            return await super().execute(sql, params)

    class ArchiveMissingPool(FakePool):
        def connection(self):
            pool = self

            class _CM:
                async def __aenter__(self_inner):
                    return ArchiveMissingConn(pool)

                async def __aexit__(self_inner, *exc):
                    return False

            return _CM()

    settings = Settings.model_construct(
        memory_page_birth_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    pool = ArchiveMissingPool()
    runner = ConceptBirthDryRunner(settings=settings, pool=pool, wiki_root=wiki)
    report = asyncio.run(runner.run_once(now=datetime(2026, 12, 31, 8, 5, tzinfo=timezone.utc)))
    assert report.after_denylist == 1
    sqls = " ".join(sql for sql, _ in pool.calls)
    assert "INSERT INTO memory_page_birth_dry_run" in sqls


def test_wiki_copy_grant_miss_fails_the_tick(tmp_path):
    import json
    from datetime import datetime, timezone

    from psycopg.errors import InsufficientPrivilege

    wiki = tmp_path / "wiki"
    wiki.mkdir()
    opened = datetime(2026, 12, 30, 8, 0, tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (wiki / ".opens.jsonl").write_text(
        json.dumps({"slug": "cats", "version": 1, "turn_id": "turn-a", "opened_at": opened}) + "\n",
        encoding="utf-8",
    )

    class CopyGrantConn(FakeConn):
        async def execute(self, sql, params=None):
            if "INSERT INTO memory_page_read" in sql:
                raise InsufficientPrivilege("permission denied for table memory_page_read")
            return await super().execute(sql, params)

    class CopyGrantPool(FakePool):
        def connection(self):
            pool = self

            class _CM:
                async def __aenter__(self_inner):
                    return CopyGrantConn(pool)

                async def __aexit__(self_inner, *exc):
                    return False

            return _CM()

    settings = Settings.model_construct(
        memory_page_birth_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    runner = ConceptBirthDryRunner(settings=settings, pool=CopyGrantPool(), wiki_root=wiki)
    try:
        asyncio.run(runner.run_once(now=datetime(2026, 12, 31, 8, 5, tzinfo=timezone.utc)))
    except InsufficientPrivilege:
        pass
    else:
        raise AssertionError("a wiki-copy grant miss must fail the tick")


def test_apply_true_is_still_refused_in_this_patch(tmp_path):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    pool = FakePool()
    settings = Settings.model_construct(
        memory_page_birth_apply=True,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    runner = ConceptBirthDryRunner(settings=settings, pool=pool, wiki_root=wiki)
    asyncio.run(runner.run_once(now=datetime(2026, 12, 31, 8, 5, tzinfo=timezone.utc)))
    sqls = " ".join(sql for sql, _ in pool.calls)
    assert "INSERT INTO self_concept_history" not in sqls

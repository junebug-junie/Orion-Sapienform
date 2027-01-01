"""Nightly graduation dry-run writes the candidate ladder and never a concept page."""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

SERVICE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_DIR.parents[1]
for p in (str(REPO_ROOT), str(SERVICE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.settings import Settings  # noqa: E402
from app.wiki_graduate_dry_run import WikiGraduateDryRunner, _psycopg_sql  # noqa: E402
from orion.memory.pages.graduate import DRY_RUN_UPSERT_SQL, SPOKE_TURN_IDS_SQL  # noqa: E402

NOW = datetime(2026, 12, 31, 8, 5, tzinfo=timezone.utc)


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
        if "hub_orion_with_prompt" in sql:
            return FakeCursor([self.db.totals])
        if "spoke_turn_id" in sql:
            return FakeCursor([{"spoke_turn_id": t} for t in self.db.spoke])
        return FakeCursor([])

    async def commit(self):
        self.db.commits += 1

    def transaction(self):
        conn = self

        class _Tx:
            async def __aenter__(self_inner):
                return conn

            async def __aexit__(self_inner, *exc):
                return False

        return _Tx()


class FakePool:
    def __init__(self):
        self.calls: list[tuple[str, Any]] = []
        self.commits = 0
        self.spoke = ["turn-a", "turn-b", "turn-c"]
        self.totals = {"joined": 3, "hub_orion_with_prompt": 4}

    def connection(self):
        pool = self

        class _CM:
            async def __aenter__(self_inner):
                return FakeConn(pool)

            async def __aexit__(self_inner, *exc):
                return False

        return _CM()


def _wiki(tmp_path: Path) -> Path:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "cats.md").write_text(
        "wiki:cats v1 turn:turn-a written:2026-12-20T00:00:00Z\nCats\nThe office cat sat on the sill.\n",
        encoding="utf-8",
    )
    opened = (NOW - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        json.dumps({"slug": "cats", "version": 1, "turn_id": tid, "opened_at": opened})
        for tid in ("turn-a", "turn-b", "turn-c")
    ]
    (wiki / ".opens.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return wiki


def test_apply_flag_ships_false():
    assert Settings.model_fields["orion_wiki_graduate_apply"].default is False


def test_psycopg_sql_swaps_placeholders():
    sql = _psycopg_sql(SPOKE_TURN_IDS_SQL)
    assert "%s" in sql
    assert "$1" not in sql
    upsert = _psycopg_sql(DRY_RUN_UPSERT_SQL)
    assert "%s0" not in upsert
    assert "$" not in upsert
    assert upsert.count("%s") == 15


def test_dry_run_writes_pending_and_no_concept_page(tmp_path):
    wiki = _wiki(tmp_path)
    pool = FakePool()
    settings = Settings.model_construct(
        orion_wiki_graduate_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    runner = WikiGraduateDryRunner(settings=settings, pool=pool, wiki_root=wiki)
    report = asyncio.run(runner.run_once(now=NOW))
    assert report.candidate_count == 1
    assert (wiki / "pending" / "cats.md").is_file()
    sqls = " ".join(sql for sql, _ in pool.calls)
    assert "wiki_graduate_dry_run" in sqls
    assert "INSERT INTO self_concept_history" not in sqls


def test_grant_miss_is_not_reported_as_no_candidates(tmp_path):
    from psycopg.errors import InsufficientPrivilege

    wiki = _wiki(tmp_path)

    class GrantConn(FakeConn):
        async def execute(self, sql, params=None):
            if "INSERT INTO wiki_graduate_dry_run" in sql or "DELETE FROM wiki_graduate_dry_run" in sql:
                return await FakeConn.execute(self, sql, params)
            raise InsufficientPrivilege("permission denied for table chat_history_log")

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

    pool = GrantPool()
    settings = Settings.model_construct(
        orion_wiki_graduate_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    runner = WikiGraduateDryRunner(settings=settings, pool=pool, wiki_root=wiki)
    try:
        asyncio.run(runner.run_once(now=NOW))
    except InsufficientPrivilege:
        pass
    else:
        raise AssertionError("a grant miss must fail the tick, not look like no candidates")
    upserts = [params for sql, params in pool.calls if params and "INSERT INTO wiki_graduate_dry_run" in sql]
    assert len(upserts) == 1
    assert upserts[0][1] == "__night__"
    assert upserts[0][2] == "grant_miss"


def test_grant_miss_logs_its_own_marker(tmp_path, caplog):
    from psycopg.errors import InsufficientPrivilege

    wiki = _wiki(tmp_path)

    class GrantConn(FakeConn):
        async def execute(self, sql, params=None):
            if "INSERT INTO wiki_graduate_dry_run" in sql or "DELETE FROM wiki_graduate_dry_run" in sql:
                return await FakeConn.execute(self, sql, params)
            raise InsufficientPrivilege("permission denied for table chat_history_log")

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
        orion_wiki_graduate_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    runner = WikiGraduateDryRunner(settings=settings, pool=GrantPool(), wiki_root=wiki)
    with caplog.at_level("WARNING"):
        try:
            asyncio.run(runner.run_once(now=NOW))
        except InsufficientPrivilege:
            pass
        else:
            raise AssertionError("a grant miss must fail the tick")
    assert "wiki_graduate_grant_miss" in caplog.text


def test_write_grant_miss_logs_its_own_marker(tmp_path, caplog):
    from psycopg.errors import InsufficientPrivilege

    wiki = _wiki(tmp_path)

    class WriteGrantConn(FakeConn):
        async def execute(self, sql, params=None):
            if "wiki_graduate_dry_run" in sql:
                raise InsufficientPrivilege("permission denied for table wiki_graduate_dry_run")
            return await FakeConn.execute(self, sql, params)

        async def rollback(self):
            return None

    class WriteGrantPool(FakePool):
        def connection(self):
            pool = self

            class _CM:
                async def __aenter__(self_inner):
                    return WriteGrantConn(pool)

                async def __aexit__(self_inner, *exc):
                    return False

            return _CM()

    settings = Settings.model_construct(
        orion_wiki_graduate_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    runner = WikiGraduateDryRunner(settings=settings, pool=WriteGrantPool(), wiki_root=wiki)
    with caplog.at_level("WARNING"):
        try:
            asyncio.run(runner.run_once(now=NOW))
        except InsufficientPrivilege:
            pass
        else:
            raise AssertionError("a write grant miss must fail the tick")
    assert "wiki_graduate_grant_miss" in caplog.text


def test_unwritable_pending_still_writes_the_dry_run_table(tmp_path, monkeypatch, caplog):
    wiki = _wiki(tmp_path)
    pool = FakePool()
    settings = Settings.model_construct(
        orion_wiki_graduate_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )

    def boom(*_a, **_k):
        raise OSError("read-only wiki mount")

    monkeypatch.setattr("app.wiki_graduate_dry_run.write_pending_reviews", boom)
    runner = WikiGraduateDryRunner(settings=settings, pool=pool, wiki_root=wiki)
    with caplog.at_level("WARNING"):
        report = asyncio.run(runner.run_once(now=NOW))
    assert report.candidate_count == 1
    sqls = " ".join(sql for sql, _ in pool.calls)
    assert "wiki_graduate_dry_run" in sqls
    assert not (wiki / "pending" / "cats.md").exists()
    assert "wiki_graduate_pending_unwritable" in caplog.text


def test_missing_spoke_table_skips_without_writing_candidates(tmp_path):
    from psycopg.errors import UndefinedTable

    wiki = _wiki(tmp_path)

    class MissingConn(FakeConn):
        async def execute(self, sql, params=None):
            if "wiki_graduate_dry_run" in sql:
                return await FakeConn.execute(self, sql, params)
            raise UndefinedTable("chat_history_log")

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
        orion_wiki_graduate_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    pool = MissingPool()
    runner = WikiGraduateDryRunner(settings=settings, pool=pool, wiki_root=wiki)
    report = asyncio.run(runner.run_once(now=NOW))
    assert report.candidate_count == 0
    assert not (wiki / "pending" / "cats.md").exists()
    upserts = [params for sql, params in pool.calls if params and "INSERT INTO wiki_graduate_dry_run" in sql]
    assert len(upserts) == 1
    assert upserts[0][1] == "__night__"
    assert upserts[0][2] == "spoke_unreadable"


def test_missing_wiki_logs_unreadable_and_does_not_look_quiet(tmp_path, caplog):
    missing = tmp_path / "no-wiki"
    pool = FakePool()
    settings = Settings.model_construct(
        orion_wiki_graduate_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(missing),
    )
    runner = WikiGraduateDryRunner(settings=settings, pool=pool, wiki_root=missing)
    with caplog.at_level("WARNING"):
        report = asyncio.run(runner.run_once(now=NOW))
    assert report.candidate_count == 0
    assert report.wiki_unreadable is True
    assert "wiki_graduate_wiki_unreadable" in caplog.text
    assert "wiki_unreadable=true" in report.summary_line()
    upserts = [params for sql, params in pool.calls if params and "INSERT INTO wiki_graduate_dry_run" in sql]
    assert len(upserts) == 1
    night = upserts[0]
    assert night[1] == "__night__"
    assert night[13] is True  # wiki_unreadable
    assert night[9] == 3  # joined
    assert night[10] == 4  # hub_orion_with_prompt


def test_unreadable_denylist_logs_and_marks_the_report(tmp_path, monkeypatch, caplog):
    wiki = _wiki(tmp_path)
    pool = FakePool()
    settings = Settings.model_construct(
        orion_wiki_graduate_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    missing = tmp_path / "no-checkout-denylist"
    monkeypatch.setattr(
        "orion.memory.pages.graduate._checkout_denylist_path",
        lambda: missing,
    )
    monkeypatch.setenv("ORION_DIG_NOW_ROOT", str(tmp_path / "no-now-root"))
    runner = WikiGraduateDryRunner(settings=settings, pool=pool, wiki_root=wiki)
    with caplog.at_level("WARNING"):
        report = asyncio.run(runner.run_once(now=NOW))
    assert report.denylist_unreadable is True
    assert report.candidate_count == 0
    assert "wiki_graduate_denylist_unreadable" in caplog.text
    assert "denylist_unreadable=true" in report.summary_line()
    upserts = [params for sql, params in pool.calls if params and "INSERT INTO wiki_graduate_dry_run" in sql]
    assert upserts
    assert all(params[14] is True for params in upserts)  # denylist_unreadable
    assert any(params[1] == "__night__" for params in upserts)


def test_zero_candidate_tick_writes_wiki_open_counts(tmp_path):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "cats.md").write_text(
        "wiki:cats v1 turn:turn-a written:2026-12-20T00:00:00Z\nCats\nThe office cat sat on the sill.\n",
        encoding="utf-8",
    )
    opened = (NOW - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        json.dumps({"slug": "cats", "version": 1, "turn_id": tid, "opened_at": opened})
        for tid in ("turn-a", "orion-own-1", "orion-own-2")
    ]
    (wiki / ".opens.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pool = FakePool()
    settings = Settings.model_construct(
        orion_wiki_graduate_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    runner = WikiGraduateDryRunner(settings=settings, pool=pool, wiki_root=wiki)
    report = asyncio.run(runner.run_once(now=NOW))
    assert report.candidate_count == 0
    assert report.wiki_opens == 3
    assert report.wiki_opens_not_spoke == 2
    upserts = [params for sql, params in pool.calls if params and "INSERT INTO wiki_graduate_dry_run" in sql]
    by_slug = {params[1]: params for params in upserts}
    assert "__night__" in by_slug
    params = by_slug["cats"]
    assert params[3] == 1  # spoke_opens
    assert params[4] == 3  # opens
    assert params[11] == 3  # wiki_opens
    assert params[12] == 2  # wiki_opens_not_spoke
    night = by_slug["__night__"]
    assert night[11] == 3
    assert night[12] == 2
    assert night[13] is False
    assert night[14] is False


def test_missing_wiki_writes_the_night_before_clearing_stale_slugs(tmp_path):
    missing = tmp_path / "no-wiki"
    pool = FakePool()
    settings = Settings.model_construct(
        orion_wiki_graduate_apply=False,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(missing),
    )
    runner = WikiGraduateDryRunner(settings=settings, pool=pool, wiki_root=missing)
    asyncio.run(runner.run_once(now=NOW))
    writes = [
        (sql, params)
        for sql, params in pool.calls
        if "wiki_graduate_dry_run" in sql
    ]
    insert_at = next(i for i, (sql, _) in enumerate(writes) if "INSERT INTO wiki_graduate_dry_run" in sql)
    delete_at = next(i for i, (sql, _) in enumerate(writes) if "DELETE FROM wiki_graduate_dry_run" in sql)
    assert insert_at < delete_at
    night = writes[insert_at][1]
    assert night[1] == "__night__"
    assert night[13] is True
    stale = writes[delete_at][1]
    assert stale[0] == NOW.astimezone(ZoneInfo("America/Denver")).date()
    assert stale[1] == ["__night__"]


def test_apply_true_is_still_refused_in_this_patch(tmp_path):
    wiki = _wiki(tmp_path)
    pool = FakePool()
    settings = Settings.model_construct(
        orion_wiki_graduate_apply=True,
        postgres_uri="postgresql://unused",
        emergence_projector_wiki_dir=str(wiki),
    )
    runner = WikiGraduateDryRunner(settings=settings, pool=pool, wiki_root=wiki)
    asyncio.run(runner.run_once(now=NOW))
    sqls = " ".join(sql for sql, _ in pool.calls)
    assert "INSERT INTO self_concept_history" not in sqls

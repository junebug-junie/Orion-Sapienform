"""Code-review body-change Patch 3 (issue #4463): the chronicle reads written review briefs as body_change_review.

Acceptance check 9: BODY_CHANGE_REVIEW_TEMPORAL_ENABLED=false keeps the ledger and the SQL mirror writing, and the
chronicle reads no body_change_review rows. The Postgres case runs the real SQL against the Patch 1 migration when
ORION_ADMISSION_TEST_DSN names a disposable database (CI provides one).
"""
from __future__ import annotations

import asyncio
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

from app.temporal_self_sources import QUERIES, SourceReader  # noqa: E402

NOW = datetime(2026, 12, 9, 5, 0, tzinfo=timezone.utc)
MIGRATION = REPO_ROOT / "services/orion-sql-db/manual_migration_body_change_review_event_v1.sql"


class _Cursor:
    def __init__(self, rows):
        self._rows = rows

    async def fetchall(self):
        return self._rows


class _Conn:
    def __init__(self, rows=()):
        self.sql: list[str] = []
        self.rows = list(rows)

    def transaction(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_a):
        return False

    async def execute(self, sql, params=None):
        self.sql.append(str(sql))
        if "to_regclass" in str(sql):
            return _Cursor([{"present": True}])
        if "FROM body_change_review_event" in str(sql):
            return _Cursor(self.rows)
        return _Cursor([])


class _Pool:
    def __init__(self, rows=()):
        self.conn = _Conn(rows)

    def connection(self):
        return self.conn


def _row():
    return {"turn_id": "t1", "brief_id": "rb:4781:1919c71bcf", "pr_number": 4781, "thread_id": "th1",
            "round_index": 1, "status": "written", "correlation_id": None,
            "occurred_at": NOW - timedelta(minutes=30), "written_at": NOW - timedelta(minutes=25),
            "impact": None, "flags": {}, "organ_ids": [], "live_checks_n": 0}


def test_the_flag_ships_on_and_is_wired_into_every_surface():
    from app.settings import Settings

    field = Settings.model_fields["body_change_review_temporal_enabled"]
    assert field.default is True and field.alias == "BODY_CHANGE_REVIEW_TEMPORAL_ENABLED"
    example = (SERVICE_ROOT / ".env_example").read_text()
    compose = (SERVICE_ROOT / "docker-compose.yml").read_text()
    readme = (SERVICE_ROOT / "README.md").read_text()
    assert re.search(r"^BODY_CHANGE_REVIEW_TEMPORAL_ENABLED=true$", example, re.M)
    assert "BODY_CHANGE_REVIEW_TEMPORAL_ENABLED=${BODY_CHANGE_REVIEW_TEMPORAL_ENABLED:-true}" in compose
    assert "BODY_CHANGE_REVIEW_TEMPORAL_ENABLED=false" in readme
    main_src = (SERVICE_ROOT / "app" / "main.py").read_text()
    build = main_src[main_src.index("def _build_chronicle"):]
    build = build[: build.index("\ndef ", 1)]
    assert '("body_change_review", s.body_change_review_temporal_enabled)' in build


def test_flag_off_reads_no_brief_rows_and_on_reads_them():
    lo = NOW - timedelta(hours=1)
    off = _Pool([_row()])
    _, events = asyncio.run(SourceReader(off, "America/Denver", exclude_kinds=("body_change_review",)).read(
        lo, NOW, ticks=False, kinds=["body_change_review"]))
    assert events == []
    assert not any("body_change_review_event" in s for s in off.conn.sql)

    on = _Pool([_row()])
    _, events = asyncio.run(SourceReader(on, "America/Denver").read(lo, NOW, ticks=False, kinds=["body_change_review"]))
    assert [e.event_id for e in events] == ["body_change_review:rb:4781:1919c71bcf"]
    assert events[0].label == "Reviewed body change on PR #4781: no review fence"


def test_the_sql_reads_written_rows_by_written_at_and_never_the_whole_payload():
    q = next(q for q in QUERIES if q.kind == "body_change_review")
    assert q.optional_table == "body_change_review_event"
    sql = " ".join(q.sql.split())
    assert "status = 'written'" in sql and "brief_id IS NOT NULL" in sql
    assert "GREATEST(updated_at, written_at) >= %(lo)s AND GREATEST(updated_at, written_at) < %(hi)s" in sql
    assert "GREATEST(updated_at, written_at) AS available_at" in sql
    assert "payload_json->>'impact' AS impact" in sql
    # Only named keys of the payload: no bare payload_json column, no other text key.
    assert not re.search(r"payload_json\s*(,|AS|FROM)", sql)
    assert set(re.findall(r"payload_json->>?'(\w+)'", sql)) == {
        "impact", "refusal_reason", "flags", "body_map", "write_body_map", "live_checks"}
    assert "(fence_json IS NOT NULL) AS had_fence" in sql


def test_organ_ids_fall_back_to_the_write_time_map_when_the_prompt_map_is_empty():
    """Orion's review of PR #4812: every live row had body_map [] and the ids lived in write_body_map. The SQL picks
    the prompt map when it holds entries, else the write map, and says which (organ_map)."""
    sql = " ".join(next(q for q in QUERIES if q.kind == "body_change_review").sql.split())
    assert "jsonb_array_length(payload_json->'body_map') > 0 THEN 'prompt'" in sql
    assert "jsonb_array_length(payload_json->'write_body_map') > 0 THEN 'write'" in sql
    assert "WHEN 'write' THEN payload_json->'write_body_map'" in sql
    row = {**_row(), "organ_map": "write", "organ_ids": ["organ:6f06a6df9b"]}
    _, events = asyncio.run(SourceReader(_Pool([row]), "America/Denver").read(
        NOW - timedelta(hours=1), NOW, ticks=False, kinds=["body_change_review"]))
    assert events[0].payload["organ_ids"] == ["organ:6f06a6df9b"]
    assert events[0].payload["organ_map"] == "write"


DSN = os.getenv("ORION_ADMISSION_TEST_DSN")


@pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
def test_real_postgres_reads_only_written_briefs_in_the_window():
    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg.types.json import Jsonb
    from psycopg_pool import AsyncConnectionPool

    async def go():
        schema = "bcr_test_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False, kwargs={
                    "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                    "options": f"-c search_path={schema}"}) as pool:
                async with pool.connection() as conn:
                    await conn.execute(MIGRATION.read_text(), prepare=False)  # several statements: no prepare
                    ins = ("INSERT INTO body_change_review_event (turn_id, brief_id, pr_number, thread_id, status, "
                           "occurred_at, written_at, payload_json, updated_at) "
                           "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)")
                    w = NOW - timedelta(minutes=20)
                    payload = {"impact": "[pr_diff] the hub file changed.", "flags": {"unverifiable": True},
                               "body_map": [{"organ_id": "organ:aaaaaaaaaa"}, {"organ_id": None}],
                               "live_checks": ["a", "b"], "refused_" + "impact": "never read"}
                    await conn.execute(ins, ("t1", "rb:1:aaaaaaaaaa", 1, "th", "written", w, w, Jsonb(payload), w))
                    await conn.execute(ins, ("t2", "rb:2:bbbbbbbbbb", 2, "th", "written", w, w,
                                             Jsonb({"impact": None, "flags": {}, "body_map": []}), w))
                    await conn.execute(ins, ("t3", None, 3, "th", "pending", w, None, None, w))
                    old = NOW - timedelta(hours=3)
                    await conn.execute(ins, ("t4", "rb:4:cccccccccc", 4, "th", "written", old, old,
                                             Jsonb({"impact": "old"}), old))
                    # A retried run passed the ledger's old written_at back; the mirror turned written just now.
                    await conn.execute(ins, ("t5", "rb:5:dddddddddd", 5, "th", "written", old, old,
                                             Jsonb({"impact": "late mirror"}), w))
                    # The live shape (2026-12-09): Hub's preview failed, so body_map is [] and the ids are in the
                    # write-time map, one entry an atlas gap with no organ id.
                    live_shape = {"impact": None, "flags": {}, "body_map": [], "write_body_map": [
                        {"files": 5, "prefix": "services/orion-recall/", "part_id": "part:orion-recall",
                         "organ_id": "organ:6f06a6df9b", "atlas_gap": False, "organ_name": "cortex"},
                        {"files": 1, "prefix": "config/", "organ_id": None, "atlas_gap": True}]}
                    await conn.execute(ins, ("t6", "rb:6:eeeeeeeeee", 6, "th", "written", w, w, Jsonb(live_shape), w))
                _, events = await SourceReader(pool, "America/Denver").read(
                    NOW - timedelta(hours=1), NOW, ticks=False, kinds=["body_change_review"])
                by = {e.source_ref: e for e in events}
                assert set(by) == {"rb:1:aaaaaaaaaa", "rb:2:bbbbbbbbbb", "rb:5:dddddddddd", "rb:6:eeeeeeeeee"}
                assert by["rb:6:eeeeeeeeee"].payload["organ_ids"] == ["organ:6f06a6df9b"]
                assert by["rb:6:eeeeeeeeee"].payload["organ_map"] == "write"
                assert by["rb:2:bbbbbbbbbb"].payload["organ_map"] is None
                assert by["rb:1:aaaaaaaaaa"].label == "Reviewed body change on PR #1: [pr_diff] the hub file changed."
                assert by["rb:1:aaaaaaaaaa"].payload["organ_ids"] == ["organ:aaaaaaaaaa"]
                assert by["rb:1:aaaaaaaaaa"].payload["organ_map"] == "prompt"
                assert by["rb:1:aaaaaaaaaa"].payload["live_checks_n"] == 2
                assert "never read" not in by["rb:1:aaaaaaaaaa"].model_dump_json()
                assert by["rb:2:bbbbbbbbbb"].label == "Reviewed body change on PR #2: no review fence"
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')

    asyncio.run(go())

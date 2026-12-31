"""A merged letter fix and its check, from Prime's post to the verdict, through the real temporal_self_event table.

Hub writes these rows itself, with the INSERT of scripts/chore_events.py: no bus and no ingestion lies between. Here that
INSERT, the table's own migration and MOMENTS_SQL are real; GitHub, git, docker, the chat and the run are the fakes of
test_letter_verify_desk.py. Skipped without ORION_TEST_PG_URI (a throwaway database: the test creates and drops its own
schema). CI: .github/workflows/letter-chore-tests.yml."""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from test_letter_chore_desk import DAY, NOW, go
from test_letter_verify_desk import ACT, FIXED, H, PR, SCRIPTS, URL, CheckWorld, order, ref, running, verdict, world  # noqa: F401

from scripts.letter_chore_desk import MOMENTS_SQL

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")
TABLE = Path(__file__).resolve().parents[2] / "orion-sql-db" / "manual_migration_temporal_self_event_v1.sql"


class TableWorld(CheckWorld):
    schema = ""

    async def _real(self, method, sql, *args):
        import asyncpg

        conn = await asyncpg.connect(DSN, server_settings={"search_path": self.schema})
        try:
            return await getattr(conn, method)(sql, *args)
        finally:
            await conn.close()

    async def fetch(self, sql, arg):
        return await (self._real("fetch", sql, arg) if sql == MOMENTS_SQL else super().fetch(sql, arg))

    def write(self, body):
        return None  # only the constructor's own row; every other row goes through Hub's INSERT

    def desk(self, **kw):
        desk = super().desk(**kw)
        desk._event_writer = None
        return desk

    def stored(self):
        return [(r["verdict"], r["attempt"]) for r in go(self._real("fetch", MOMENTS_SQL, NOW - timedelta(days=60)))]

    async def put(self, verdict, at, **facts):
        await self.desk()._event(DAY, verdict, facts, at=at)


@pytest.fixture
def table(world, monkeypatch):  # noqa: F811
    psycopg2 = pytest.importorskip("psycopg2")
    pytest.importorskip("asyncpg")
    w = TableWorld()
    w.focus, w.focus_error = world.focus, None

    async def queue(pool, **kw):
        w.focus.append(kw)

    monkeypatch.setattr("orion.curiosity.focus.queue_focus", queue)
    w.schema = "letter_verify_" + uuid4().hex[:10]
    monkeypatch.setenv("POSTGRES_URI", f"{DSN}?options=-csearch_path%3D{w.schema}")
    conn = psycopg2.connect(DSN)
    conn.autocommit = True
    with conn.cursor() as c:
        c.execute(f'CREATE SCHEMA "{w.schema}"; SET search_path TO "{w.schema}"')
        c.execute(TABLE.read_text())
        try:
            go(w.put("review", NOW - 5 * H, pr_url=URL))
            yield w
        finally:
            c.execute(f'DROP SCHEMA "{w.schema}" CASCADE')
            conn.close()


def test_the_whole_way_from_the_merge_to_the_verdict_and_curiosity(table):
    table.status()
    for _ in range(2):  # Prime's post, and the same post again
        r = table.client().post("/api/chores/letter/lived", json={"verb": "verify_offered", "day": DAY, "ref": ref(), "seated": True})
        assert (r.status_code, r.json()["stored"]) == (200, True)
    running(table)
    assert verdict(table, FIXED).detail == "verified fixed: the gate holds"
    assert sorted(table.stored(), key=str) == sorted(  # one row each, though the offer was posted twice
        [("review", None), ("done", None), ("verify_offered", 1), ("verify_taken", 1), ("verified_fixed", 1)], key=str)
    table.redis.values.clear()  # everything Curiosity is told comes back out of the table
    table.status()
    assert "(40 characters of output)" in table.focus[-1]["why"] and f"PR #{PR}" in table.focus[-1]["question"]
    assert table.focus[-1]["refs"] == [{"kind": "act", "id": ACT}]


def test_attempts_are_kept_apart_in_the_table(table):
    running(table)
    assert verdict(table, "NOT_DEPLOYED: not yet").detail.startswith("not deployed (attempt 1)")
    assert table.status()["verify"] is None
    table.now += 7 * H
    assert table.status()["verify"] == ref(2)
    table.run = None
    assert go(table.intentions().order(order(2))).status == "submitted"
    assert [s for s in table.stored() if s[0] == "verify_taken"] == [("verify_taken", 1), ("verify_taken", 2)]


def test_the_cause_of_a_slip_is_read_back_from_the_table(table):
    running(table)
    assert verdict(table, "It works, I think.").detail.startswith("unclear: ")
    table.now += 7 * H
    assert table.status()["verify"] == ref(2)

"""The daydream_pictures tool's SQL on a real Postgres (issue #5432).

Runs only when ``ORION_TEST_PG_URI`` points at a throwaway Postgres; orion-hub-office-reach-out-pg.yml runs it.
"""
from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.introspect.daydream_pictures import NothingToSearch, find_pictures, resolve_picture

PG = os.getenv("ORION_TEST_PG_URI", "")
needs_pg = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
DDL = Path(__file__).resolve().parents[2] / "orion-sql-db/manual_migration_reverie_visual_chain.sql"
T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
HARBOUR, LIGHTHOUSE, ORRERY, BARE = "aa" * 32, "ab" * 32, "bb" * 32, "cc" * 32
SECRET = "the lighthouse in the private memory text"


def _rows():
    def row(n, sha, description, **more):
        chain = {"artifact_sha256": sha, "description": description, "prompt": SECRET, "memory_text": SECRET, **more}
        return f"c{n}", T0 + timedelta(days=n), "a lighthouse carried forward", json.dumps(chain)

    return [
        row(1, LIGHTHOUSE, "The picture shows a lighthouse on a rock."),
        row(2, ORRERY, "A picture of a brass orrery beside a window."),
        row(3, HARBOUR, "A picture of a quiet harbour at night."),
        row(4, BARE, None),                              # captioning failed; prior_description names a lighthouse
        row(5, None, None, error="generation failed"),   # no picture was made
        row(6, LIGHTHOUSE, ""),                          # the same image again, without a caption
        row(0, ORRERY, ""),                              # and one whose run without a caption came first
    ]


def _with_rows(use):
    import asyncpg

    async def run():
        conn = await asyncpg.connect(PG)
        tx = conn.transaction()
        await tx.start()
        try:
            await conn.execute(DDL.read_text())
            await conn.execute("DELETE FROM reverie_visual_artifact")
            await conn.execute("DELETE FROM reverie_visual_chain")
            await conn.executemany(
                "INSERT INTO reverie_visual_chain (chain_id, created_at, terminal_reason, prior_description, chain_json) "
                "VALUES ($1, $2, 'done', $3, $4::jsonb)", _rows())
            return await use(conn)
        finally:
            await tx.rollback()

    return asyncio.run(run())


def _find(query=None, since=None, limit=5):
    items, total = _with_rows(lambda c: find_pictures(c, query=query, since=since, limit=limit))
    return [i.extra["picture"] for i in items], total, items


@needs_pg
def test_newest_first_one_per_picture_and_failed_runs_left_out() -> None:
    shas, total, items = _find()
    assert shas == [BARE, HARBOUR, ORRERY, LIGHTHOUSE] and total == 4
    assert items[0].text == "(no caption was written for this picture)" and items[0].extra["caption_by"] is None
    assert items[-1].text.startswith("The picture shows a lighthouse"), "the repeat without a caption does not win"
    assert items[-1].occurred_at == T0 + timedelta(days=1)
    assert items[2].text.startswith("A picture of a brass orrery") and items[2].occurred_at == T0 + timedelta(days=2), \
        "an earlier run without a caption does not win either"
    assert _find(limit=1)[:2] == ([BARE], 4)
    assert _find(since=T0 + timedelta(days=3))[0] == [BARE, HARBOUR]


@needs_pg
def test_the_rare_word_wins_over_the_newer_picture() -> None:
    shas, total, items = _find("a picture of a lighthouse")
    assert shas == [LIGHTHOUSE, HARBOUR, ORRERY] and total == 3
    assert items[0].extra["matched_words"] == ["lighthous", "pictur"] and items[1].extra["matched_words"] == ["pictur"]


@needs_pg
def test_only_the_caption_is_searched() -> None:
    """Every row's private text says lighthouse, and so does the carried-forward caption."""
    shas, _, items = _find("lighthouse")
    assert shas == [LIGHTHOUSE]
    assert SECRET not in json.dumps([i.model_dump(mode="json") for i in items])
    assert _find("submarine")[:2] == ([], 0)


@needs_pg
@pytest.mark.parametrize("query", ["the of a", "?!", "' | & !"])
def test_a_query_with_no_usable_word_says_so(query) -> None:
    with pytest.raises(NothingToSearch):
        _find(query)


@needs_pg
def test_an_id_start_finds_one_none_or_two() -> None:
    def shas(prefix):
        return [r["sha"] for r in _with_rows(lambda c: resolve_picture(c, prefix))]

    assert shas(ORRERY[:12]) == [ORRERY] and shas(LIGHTHOUSE) == [LIGHTHOUSE]
    assert shas("dd" * 6) == [] and sorted(shas("a")) == [HARBOUR, LIGHTHOUSE]

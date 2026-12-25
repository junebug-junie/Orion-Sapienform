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
SQL_DIR = Path(__file__).resolve().parents[2] / "orion-sql-db"
DDL = SQL_DIR / "manual_migration_reverie_visual_chain.sql"
ASK_DDL = SQL_DIR / "manual_migration_orion_paint_notice_v1.sql"
# Both are made by orion-sql-writer's models; these are the live columns the query reads. In a schema of our own:
# another test file leaves a smaller chat_history_log behind in the shared database.
SCHEMA = "CREATE SCHEMA pictures_test; SET LOCAL search_path TO pictures_test;"
OTHER_DDL = """
CREATE TABLE dreams (id serial PRIMARY KEY, fragments jsonb, metrics jsonb, created_at timestamp);
CREATE TABLE chat_history_log (id text, client_meta jsonb, created_at timestamp);
"""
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


DREAMT, ASKED, DRAWN, UPLOAD = "d1" * 32, "d2" * 32, "d3" * 32, "d4" * 32


async def _other_kinds(conn):
    def hop(kind, sha, caption):
        return {"kind": kind, "sha256": sha, "caption": caption, "passage": SECRET}

    carry, naive = json.dumps({"_dream_audit": {"profile": "dream.carry"}}), datetime(2026, 12, 10)
    await conn.executemany("INSERT INTO dreams (id, fragments, metrics, created_at) VALUES ($1, $2::jsonb, $3::jsonb, $4)", [
        (153, json.dumps([hop("text", None, None), hop("image", DREAMT, "A ship in a hallway of ice.")]), carry, naive),
        (154, json.dumps([hop("image", "d5" * 32, "not served by the dream route")]), "{}", naive),
        (155, json.dumps({"id": "not a list"}), carry, naive), (156, None, None, naive)])
    chain = json.dumps({"artifact_sha256": ASKED, "description": "A server rack."})
    await conn.execute(
        "INSERT INTO reverie_visual_chain (chain_id, created_at, terminal_reason, chain_json) VALUES ('a', $1, 'done', $2::jsonb)",
        T0 + timedelta(days=20), chain)
    await conn.executemany(
        "INSERT INTO orion_paint_notice (run_id, turn_correlation_id, clipped_prompt, file_sha256, caption, notify_id, created_at) "
        "VALUES ($1, $1, $2, $3, $4, gen_random_uuid(), $5)", [
            ("r1", "a machine mind from inside", ASKED, "A server rack.", T0 + timedelta(days=20)),
            ("r2", "still being painted", None, None, T0 + timedelta(days=21))])
    await conn.execute("INSERT INTO chat_history_log VALUES ('m', $1::jsonb, $2), ('n', '{}'::jsonb, $2), ('o', null, $2), "
                       "('p', '{\"attachments\": {\"origin\": \"file\"}}'::jsonb, $2), ('q', '{\"attachments\": \"x\"}'::jsonb, $2)",
                       json.dumps({"attachments": [{"origin": "file", "sha256": DRAWN, "caption": "orbit.png"},
                                                   {"sha256": UPLOAD, "filename": "me.png"}]}), naive + timedelta(days=1))


def _with_rows(use, *, others=False):
    import asyncpg

    async def run():
        conn = await asyncpg.connect(PG)
        tx = conn.transaction()
        await tx.start()
        try:
            await conn.execute(SCHEMA + DDL.read_text() + ASK_DDL.read_text() + OTHER_DDL)
            await conn.executemany(
                "INSERT INTO reverie_visual_chain (chain_id, created_at, terminal_reason, prior_description, chain_json) "
                "VALUES ($1, $2, 'done', $3, $4::jsonb)", _rows())
            if others:
                await _other_kinds(conn)
            return await use(conn)
        finally:
            await tx.rollback()

    return asyncio.run(run())


def _find(query=None, since=None, limit=5, kind=None):
    items, total = _with_rows(
        lambda c: find_pictures(c, query=query, since=since, limit=limit, kind=kind), others=kind is not None)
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


@needs_pg
def test_each_kind_is_found_with_why_it_exists() -> None:
    shas, total, [dreamt] = _find(kind="dream")
    assert (shas, total) == ([DREAMT], 1), "only the picture of a carried dream, and the odd rows break nothing"
    assert dreamt.kind == "dream_picture" and dreamt.extra["dream_id"] == "dream:153"
    assert dreamt.occurred_at == datetime(2026, 12, 10, tzinfo=timezone.utc) and SECRET not in dreamt.model_dump_json()
    shas, _, [asked] = _find(kind="asked")
    assert shas == [ASKED], "one that is not painted yet is not listed"
    assert asked.extra["you_asked_for"] == "a machine mind from inside" and asked.extra["caption_by"]
    shas, _, [drawn] = _find(kind="file")
    assert shas == [DRAWN], "Juniper's upload on the same message is not Orion's picture"
    assert drawn.text == "orbit.png" and drawn.extra["caption_by"] is None
    assert ASKED not in _find(kind="daydream")[0], "it has a chain row too, and is listed once, as asked for"


@needs_pg
def test_kind_narrows_a_search_and_the_ask_is_searched() -> None:
    assert _find("ice", kind="dream")[0] == [DREAMT] and _find("ice", kind="asked")[0] == []
    assert _find("machine mind", kind="asked")[0] == [ASKED]


@needs_pg
def test_without_a_kind_all_of_them_come_back() -> None:
    items, total = _with_rows(lambda c: find_pictures(c, query=None, since=None, limit=5), others=True)
    assert total == 7 and [i.extra["picture"] for i in items][:3] == [ASKED, DRAWN, DREAMT]
    [row] = _with_rows(lambda c: resolve_picture(c, DREAMT[:12]), others=True)
    assert row["made"] == "dream"

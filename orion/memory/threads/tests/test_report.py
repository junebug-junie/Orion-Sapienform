"""The report script: the page keeps real words private, and the figures hold none."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import stat
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from orion.memory.threads import store
from orion.memory.threads.checks import Turn
from orion.memory.threads.keeper import Reply, find_older, keep_turn
from orion.memory.threads.fold import fold, move_id_for
from orion.memory.threads.page import nothing_page
from orion.memory.threads.tests.test_migration import ADMIN_DSN, ROOT, world
from orion.schemas.chat_thread import DroppedV1, ThreadKeepV1, ThreadMoveV1

spec = importlib.util.spec_from_file_location("chat_threads_report", ROOT / "scripts/chat_threads_report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

NOW = datetime.now(timezone.utc).replace(microsecond=0)
needs_postgres = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
TABLES = """
CREATE TABLE chat_history_log (id varchar, correlation_id varchar, prompt text, response text, created_at timestamp, source varchar DEFAULT 'hub_orion',
  session_id varchar, turn_origin text, client_meta jsonb);
CREATE TABLE chat_turn_path (chat_correlation_id text, message text, claimed_at timestamptz, shown_at timestamptz);
"""


def test_words_on_the_page_cannot_become_markup():
    page = nothing_page([Turn("t1", "<script>alert(1)</script>", "a & b", NOW)])
    assert "<script" not in page and "&lt;script&gt;" in page and "a &amp; b" in page and "default-src 'none'" in page and "script-src" not in page


def saved_in(connect_test):
    """Run a test with the tables, some turns, and the read that the script does on the host: rows as JSON."""
    async def test(connect):
        conn = await connect()
        await conn.execute(TABLES)

        def fetch(sql):
            async def go():
                return json.loads(await other.fetchval(f"SELECT coalesce(json_agg(q), '[]'::json)::text FROM ({sql.strip()}) q"))

            return asyncio.run_coroutine_threadsafe(go(), loop).result()

        other, loop = await connect(), asyncio.get_running_loop()
        await connect_test(conn, fetch)

    world(test)


async def _turn(conn, n, text, answer, reply="Which leg?"):
    """A turn, read by the real keeper step with a scripted answer."""
    turn = Turn(f"t{n}", text, reply, NOW - timedelta(hours=9 - n))
    await conn.execute("INSERT INTO chat_history_log VALUES ($1, $1, $2, $3, $4)", turn.turn_id, text, reply, turn.said_at.replace(tzinfo=None))
    rows = await conn.fetch("SELECT * FROM chat_history_log WHERE id <> $1 ORDER BY created_at", turn.turn_id)
    recent = [report.turn_from_row(dict(r)) for r in rows]
    moves = await store.load_moves(conn)
    states = fold(moves, turn.said_at, await store.load_threads(conn))
    got = keep_turn(turn, recent, states, find_older(turn, [], {}), lambda p, o: Reply(answer, "scripted", 1500), seen_through_seq=store.newest_seq(moves), now=lambda: NOW)
    async with conn.transaction():
        await store.save_moves(conn, got.threads, got.moves)
        assert await store.save_keep(conn, got.keep)


LIMP = json.dumps({"moves": [{"half": "juniper", "quote": "The dog's been limping.", "kind": "opens", "thread": "new1", "title": "The dog"},
                             {"half": "juniper", "quote": "never said", "kind": "adds", "thread": "new1"}]})


@needs_postgres
def test_the_page_is_private_and_nothing_from_it_is_printed(tmp_path, monkeypatch, capsys):
    async def test(conn, fetch):
        assert (await asyncio.to_thread(report.page, fetch, tmp_path / "p"))["page"] is None
        await _turn(conn, 1, "good secretword", '{"moves": []}')
        await _turn(conn, 2, "The dog's been limping.", LIMP)
        monkeypatch.setattr(report, "FOLDER", tmp_path / "p")
        monkeypatch.setattr(report.page, "__defaults__", (tmp_path / "p",))
        monkeypatch.setattr(report, "host_fetch", lambda: fetch)
        assert await asyncio.to_thread(report.main, ["page"]) == 0

    saved_in(test)
    printed = capsys.readouterr().out
    [made] = (tmp_path / "p").iterdir()
    assert json.loads(printed) == {"page": str(made), "messages": 1} and stat.S_IMODE(made.stat().st_mode) == 0o600
    assert "secretword" in made.read_text() and "limping" not in made.read_text() and "secretword" not in printed


@needs_postgres
def test_the_figures_hold_no_word_of_a_chat():
    async def test(conn, fetch):
        await _turn(conn, 1, "good secretword", '{"moves": []}')
        await _turn(conn, 2, "The dog's been limping.", LIMP)
        await _turn(conn, 3, "secretword again", "secretword no json")
        await store.save_keep(conn, ThreadKeepV1(turn_id="t9", outcome="waiting", attempts=0, refused=4, last_refusal="shed:cabinet_hot", asked_at=NOW))
        await store.save_keep(conn, ThreadKeepV1(turn_id="t8", read_no=2, outcome="missed", attempts=0, finished_at=NOW))
        assert (await asyncio.to_thread(report.figures, fetch))["since_the_start"]["of_them_orion_took_out"] == 0
        [opened] = await store.load_moves(conn)
        f = uuid.uuid4()
        async with conn.transaction():
            await store.save_moves(conn, [], [ThreadMoveV1(
                move_id=move_id_for("t2", None, "cut", None, opened.thread_id, fix_id=f), thread_id=opened.thread_id, kind="cut", turn_id="t2", made_by="orion", fix_id=f,
                because="secretword", made_in_turn="o1", responds_to=opened.move_id, right_place="unsure", said_at=NOW, created_at=NOW)])
        since = NOW - timedelta(days=2)
        for n, (day, seconds) in enumerate([(-3, 100), (-1, 200), (-9, 9999), (1, 300), (1, 330)]):
            at = since + timedelta(days=day)
            await conn.execute("INSERT INTO chat_turn_path VALUES ($1, 'secretword', $2, $3)", f"p{n}", at, at + timedelta(seconds=seconds))
        out = await asyncio.to_thread(report.figures, fetch, since)
        assert out["by_outcome"] == {"nothing": 1, "kept": 1, "failed": 1, "waiting": 1, "missed": 1} and out["turns_that_waited_for_a_seat"] == 1 and out["last_refusals"] == {"shed:cabinet_hot": 1}
        assert out["since_the_start"] == {"threads": 1, "moves": 2, "keeper_moves": 1, "of_them_orion_took_out": 1, "of_them_orion_stood_by": 0} and out["read_twice"] == 0
        assert out["moves_refused"] == {"quote_not_found": 1, "not_json": 1} and out["seconds_a_call"] == {"median": 1.5, "slowest": 1.5}
        assert (out["prompts_made_again"], out["prompts_that_no_longer_match"]) == (3, 0)
        assert out["reply_seconds"]["before"] == {"replies": 2, "median": 150.0} and out["reply_seconds"]["slower_by_percent"] == 110.0
        assert out["reply_seconds"]["full_week_after"] is False
        assert not any(word in json.dumps(out) for word in ("secretword", "limping", "never said", "leg"))
        # And it can see a prompt that no longer matches.
        await conn.execute("UPDATE chat_history_log SET prompt = 'edited' WHERE id = 't1'")
        assert (await asyncio.to_thread(report.figures, fetch))["prompts_that_no_longer_match"] == 3

    saved_in(test)


@needs_postgres
def test_nothing_to_keep_is_not_the_same_as_a_keeper_that_did_not_run():
    async def test(conn, fetch):
        async def said(turn_id, hours, source="hub_orion"):
            await conn.execute("INSERT INTO chat_history_log VALUES ($1, $1, 'secretword', 'yes', $2, $3)", turn_id, (NOW - timedelta(hours=hours)).replace(tzinfo=None), source)

        async def counted():
            out = (await asyncio.to_thread(report.figures, fetch))["saved_turns"]
            return out["turns"], out["with_no_row"], out["newest_row"] is not None

        await said("old", 24 * 10)
        assert await counted() == (1, 1, False)      # it never ran
        await _turn(conn, 1, "good secretword", '{"moves": []}')
        assert await counted() == (1, 0, True)       # it read one and found nothing. What was said long before its first look is not its
        await said("skipped", 5)
        await said("guest", 5, "retro_guest")        # not her chat
        await said("fresh", 1)                       # it can still be on its way
        assert await counted() == (2, 1, True)

    saved_in(test)


def test_when_the_read_fails_it_says_so_without_the_message(monkeypatch, capsys):
    def broken():
        raise RuntimeError("secretword in a row")

    monkeypatch.setattr(report, "host_fetch", broken)
    assert report.main(["figures"]) == 1
    out = capsys.readouterr()
    assert out.out == "" and out.err == "failed: RuntimeError\n"


def test_a_reason_is_cut_to_its_code():
    assert report._code(DroppedV1(reason="not_json:Expecting value").reason) == "not_json"


@needs_postgres
def test_what_orion_made_of_the_keepers_moves():
    """Only what still counts, and only what was done to a move of the keeper's."""
    async def test(conn, fetch):
        await _turn(conn, 1, "The dog's been limping.", LIMP)
        [opened] = await store.load_moves(conn)
        seen = []

        async def add(kind, responds_to, made_by="orion", **more):
            f = uuid.uuid4() if made_by == "orion" else None
            place = more.pop("turn_id", "t1")
            move = ThreadMoveV1(
                move_id=move_id_for(place, None, kind, None, opened.thread_id, fix_id=f or uuid.uuid4()), thread_id=opened.thread_id, kind=kind, turn_id=place, made_by=made_by,
                responds_to=responds_to, said_at=NOW, created_at=NOW,
                **({"fix_id": f, "because": "b", "made_in_turn": "o1"} if f else {}), **more)
            async with conn.transaction():
                await store.save_moves(conn, [], [move])
            out = (await asyncio.to_thread(report.figures, fetch))["since_the_start"]
            seen.append((out["of_them_orion_took_out"], out["of_them_orion_stood_by"]))
            return move.move_id

        await add("stands", opened.move_id)
        cut = await add("cut", opened.move_id, right_place="unsure")
        await add("cut", cut, right_place="none")      # the cut is taken back
        await add("split", opened.move_id, right_place="new", other_thread=opened.thread_id)
        assert seen == [(0, 1), (1, 1), (0, 1), (1, 1)]

    saved_in(test)

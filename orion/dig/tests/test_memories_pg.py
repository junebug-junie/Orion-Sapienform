"""The memories SQL against a real Postgres: Denver day edges, which chat is printed, the write day, what replaced a
memory. The three memory tables come from their real migrations. No migration here creates the other two, so they come
from the copy of the live columns that durable-runs' eval keeps. A pass does not certify the live database. Skipped without ORION_TEST_PG_URI (a throwaway database: the test creates and
drops its own schema). CI: .github/workflows/orion-sql-writer-tests.yml."""
from __future__ import annotations

import io
import os
from datetime import date
from pathlib import Path
from uuid import uuid4

import pytest

from orion.body_atlas.sources import psql_rows
from orion.dig import days
from orion.dig import memories as mem

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")
SQL_DIR = Path(__file__).resolve().parents[3] / "services" / "orion-sql-db"
LIVE_COLUMNS = SQL_DIR.parent / "orion-durable-runs" / "evals" / "fixtures" / "temporal_self_source_tables.sql"
START, END = date(2026, 7, 21), date(2026, 7, 27)


def uid(n: int) -> str:
    return f"00000000-0000-0000-0000-{n:012d}"


class Copy:
    """psql --csv, through the driver."""

    def __init__(self, cur):
        self.cur = cur

    def run(self, sql, flags):
        buf = io.StringIO()
        self.cur.copy_expert(f"COPY ({sql}) TO STDOUT WITH CSV HEADER", buf)
        return buf.getvalue(), 0


@pytest.fixture
def cur():
    psycopg2 = pytest.importorskip("psycopg2")
    schema = "memories_test_" + uuid4().hex[:10]
    conn = psycopg2.connect(DSN)
    conn.autocommit = True
    c = conn.cursor()
    c.execute(f'CREATE SCHEMA "{schema}"; SET search_path TO "{schema}"; SET TIME ZONE \'UTC\'')
    try:
        for table in ("memory_consolidation_windows", "chat_history_log"):  # the episode migration alters the first
            c.execute(next(ln for ln in LIVE_COLUMNS.read_text().splitlines()
                           if ln.startswith(f"CREATE TABLE IF NOT EXISTS {table} ")))
        for name in ("memory_episode_v1", "episode_memory_v1", "episode_memory_temporal_v1"):
            c.execute((SQL_DIR / f"manual_migration_{name}.sql").read_text())
        yield c
    finally:
        c.execute(f'DROP SCHEMA "{schema}" CASCADE')
        conn.close()


def add(c, n, occurred, *, run_id="live-1", created="2026-08-01 12:00+00", episode=None, chats=(), **over):
    cols = {"memory_id": uid(n), "episode_id": episode, "purpose": "happened", "voice": "orion_thought",
            "channel": "chat", "statement": f"line one\n\nNOTICE: line {n}", "occurred_at": occurred, "stakes": "low",
            "confirmation_state": "auto", "strength": 1, "last_reinforced_at": created, "run_id": run_id,
            "created_at": created, **over}
    c.execute(f"INSERT INTO episode_memory ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))})",
              list(cols.values()))
    for i, (corr, verified) in enumerate(chats):
        c.execute("INSERT INTO episode_memory_evidence VALUES (%s, 'chat_prompt', %s, 'q', %s, %s)",
                  (uid(n), corr, f"h{i}", verified))


def read(c, **which) -> dict[str, mem.Memory]:
    return {m.ref[-12:].lstrip("0"): m for m in mem.parse(psql_rows(Copy(c), mem.rows_sql(**which)))}


def test_the_denver_week_the_first_chat_the_write_day_and_the_replacement(cur):
    cur.executemany("INSERT INTO chat_history_log (id, correlation_id, created_at) VALUES (%s, %s, %s)", [
        ("chat-late", "c-late", "2026-07-25 12:00"), ("chat-b", "c-b", "2026-07-24 12:00"),
        ("chat-a", "c-a", "2026-07-24 12:00"), ("chat-first-unverified", "c-u", "2026-07-23 12:00"),
        ("chat-night", "c-night", "2026-07-28 05:30")])  # 23:30 Denver on 07-27
    cur.execute("INSERT INTO memory_episode_shadow (episode_id, started_at, last_turn_at, created_at) VALUES "
                "('ep', now(), now(), '2026-11-24 03:00+00')")  # 20:00 the day before, Denver
    add(cur, 1, "2026-07-28 05:30+00")  # 23:30 Denver on the last day
    add(cur, 2, "2026-07-28 06:30+00")  # 00:30 the next day
    add(cur, 3, "2026-07-24 12:00+00", run_id="backfill3537-ep", episode="ep", created="2026-07-24 12:00+00",
        chats=[("c-late", True), ("c-b", True), ("c-a", True), ("c-u", False)])
    add(cur, 4, "2026-07-24 12:00+00", episode="ep", created="2026-07-25 03:00+00")  # live, with a shadow row too
    add(cur, 5, None, chats=[("c-night", True)])
    add(cur, 6, None, chats=[("c-u", False), ("c-gone", True)])
    add(cur, 7, "2026-07-24 12:00+00", status="superseded")
    add(cur, 8, "2026-09-01 12:00+00", supersedes_memory_id=uid(7))
    add(cur, 9, "2026-07-24 12:00+00", expires_at="2026-07-30 12:00+00")
    add(cur, 10, "2026-03-01 12:00+00")  # before the records start: fetched for any week, so it can be counted
    got = read(cur, start=START, end=END)
    assert set(got) == {"1", "3", "4", "5", "6", "7", "9", "10"}  # 2 and 8 are about later days; 6 has no day
    assert got["1"].day == "2026-07-27" and got["6"].day is None
    assert [x["id"] for x in got["3"].chats] == ["chat-a", "chat-b", "chat-late"]  # ties by id, no unverified one
    # the printed chat id is the one a [lived_record chat:<id>] sentence is checked against
    assert psql_rows(Copy(cur), days.day_sql("chat", got["3"].chats[0]["id"])) == [{"day": "2026-07-24"}]
    assert got["3"].written == "2026-11-23" and got["4"].written == "2026-07-24"
    assert (got["5"].day, got["5"].day_from_chat) == ("2026-07-27", True)
    assert got["7"].replaced_by == f"episode_memory:{uid(8)}" and got["4"].replaced_by is None
    assert got["9"].expired == "2026-07-30" and got["4"].expired is None
    assert got["4"].statement == "line one NOTICE: line 4"  # one line: the runner drops blank and NOTICE lines


def test_one_memory_by_id_is_the_same_row_the_list_shows(cur):
    cur.execute("INSERT INTO chat_history_log (id, correlation_id, created_at) VALUES ('chat-a', 'c-a', '2026-07-24 12:00')")
    add(cur, 1, None, chats=[("c-a", True)])
    add(cur, 2, "2026-07-24 12:00+00")
    assert read(cur, memory_id=uid(1)) == {"1": read(cur, start=START, end=END)["1"]}
    assert read(cur, memory_id=uid(3)) == {}


def test_a_way_from_juniper_needs_a_turn_whose_words_are_hers(cur, monkeypatch):
    """The live table has no ``role`` column. The check once filtered on it, so it said no to every turn."""
    from orion.dig import wiki
    from orion.evals.model_replay import sandbox

    class Psql:
        def __init__(self, **_kw):
            pass

        def run_csv(self, sql, _flags):
            cur.execute(sql)
            return "\n".join(str(r[0]) for r in cur.fetchall()) + "\n", "", 0

    monkeypatch.setattr(sandbox, "ReadOnlyPsql", Psql)
    cur.executemany("INSERT INTO chat_history_log (id, correlation_id, prompt, client_meta, speaker, speaker_basis, door) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s)", [
        ("old", "c-old", "Try the small kiln first.", None, None, None, None),
        ("hers", "c-hers", "Try the small kiln first.", None, "juniper", "assumed", "hub"),
        ("car", "c-car", "Try the small kiln first.", None, "juniper", "assumed", "car"),
        ("other", "c-other", "Try the small kiln first.", None, "unknown", "none", "game"),
        ("outreach", "c-outreach", "Say hello.", '{"unsolicited": true}', "orion", "none", "hub"),
        ("no-words", "c-no-words", None, None, None, None, None)])
    said = [t for t in ("old", "c-old", "c-hers", "c-car", "c-other", "c-outreach", "c-no-words", "c-missing")
            if wiki._default_juniper_turn_check(t)]
    assert said == ["old", "c-old", "c-hers"]


def test_a_quote_of_words_she_brought_leads_to_the_message_that_brought_them(cur):
    cur.execute("INSERT INTO chat_history_log (id, correlation_id, created_at) VALUES ('chat-a', 'c-a', '2026-07-24 12:00')")
    add(cur, 1, None)
    cur.execute("INSERT INTO episode_memory_evidence VALUES (%s, 'chat_carried', 'c-a#2', 'q', 'h', true)", (uid(1),))
    assert "chat-a" in str(read(cur)["1"])

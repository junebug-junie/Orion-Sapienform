"""Hub with-you writer against a real Postgres: open, pin, standing No through a project.

TEMP tables from the real migration, rolled back. Set ``ORION_TEST_PG_URI`` to a throwaway
Postgres; skipped when unset (never connects to the live database)."""
from __future__ import annotations

import os
import pathlib
import sys

import pytest
import pytest_asyncio

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from with_you_store import PostgresStore  # noqa: E402
from orion.with_you.store import StoreError  # noqa: E402

asyncpg = pytest.importorskip("asyncpg")

SQL = pathlib.Path(__file__).resolve().parents[3] / "services/orion-sql-db"
WANT = "want_9b6f1ddff16a"


class _Pool:
    def __init__(self, conn):
        self.conn = conn

    def acquire(self):
        return self

    async def __aenter__(self):
        return self.conn

    async def __aexit__(self, *_exc):
        return False


@pytest_asyncio.fixture
async def store():
    dsn = os.environ.get("ORION_TEST_PG_URI", "").strip()
    if not dsn:
        pytest.skip("ORION_TEST_PG_URI not set")
    if "55432" in dsn:
        pytest.fail("refusing to run with-you SQL test against live port 55432")
    try:
        conn = await asyncpg.connect(dsn, timeout=3)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no test Postgres: {exc}")
    tx = conn.transaction()
    await tx.start()
    try:
        mig = (SQL / "manual_migration_orion_with_you_v1.sql").read_text()
        await conn.execute(mig.replace("CREATE TABLE IF NOT EXISTS", "CREATE TEMP TABLE")
                           .replace("CREATE UNIQUE INDEX IF NOT EXISTS", "CREATE UNIQUE INDEX")
                           .replace("CREATE INDEX IF NOT EXISTS", "CREATE INDEX"))
        await conn.execute(
            """
            CREATE TEMP TABLE orion_want_event (
                event_id text PRIMARY KEY, want_id text NOT NULL, action text NOT NULL,
                status text NOT NULL, at timestamptz NOT NULL, stored_at timestamptz NOT NULL DEFAULT now(),
                expect text
            )
            """
        )
        await conn.execute(
            """
            CREATE TEMP TABLE orion_project (
                project_id text PRIMARY KEY, from_want_id text
            )
            """
        )
        await conn.execute(
            """
            CREATE TEMP TABLE chat_history_log (
                correlation_id text PRIMARY KEY
            )
            """
        )
        await conn.execute(
            "INSERT INTO orion_want_event (event_id, want_id, action, status, at) "
            "VALUES ('wantev_spoke000000', $1, 'spoke', 'active', now())",
            WANT,
        )
        await conn.execute("INSERT INTO chat_history_log (correlation_id) VALUES ('turn-1')")
        await conn.execute(
            "INSERT INTO orion_project (project_id, from_want_id) VALUES ('guess', $1)", WANT)
        yield PostgresStore(_Pool(conn))
    finally:
        await tx.rollback()
        await conn.close()


@pytest.mark.asyncio
async def test_open_pins_and_a_project_cannot_reopen_after_no(store):
    opened = await store.open(
        words="play the guessing game", why_juniper="it needs you",
        source_kind="want", source_ref=f"want:{WANT}", opened_corr="turn-1", want_id=WANT,
    )
    assert opened["pin_held"] is True and opened["want_id"] == WANT
    await store.decide(opened["ask_id"], decision="no_because", reason="not tonight")
    with pytest.raises(StoreError, match="no"):
        await store.open(
            words="play the guessing game", why_juniper="it needs you",
            source_kind="project", source_ref="project:guess", opened_corr="turn-2",
            want_id="want_aaaaaaaaaaaa",
        )
    waiting = await store.waiting_cards()
    assert waiting == []
    held = await store.get_card(opened["ask_id"])
    assert held["status"] == "no_because" and held["pin_held"] is False


async def _committed_store():
    """TEMP tables on a connection with no outer transaction, so xmin can change."""
    dsn = os.environ.get("ORION_TEST_PG_URI", "").strip()
    if not dsn:
        pytest.skip("ORION_TEST_PG_URI not set")
    if "55432" in dsn:
        pytest.fail("refusing to run with-you SQL test against live port 55432")
    try:
        conn = await asyncpg.connect(dsn, timeout=3)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no test Postgres: {exc}")
    mig = (SQL / "manual_migration_orion_with_you_v1.sql").read_text()
    await conn.execute(mig.replace("CREATE TABLE IF NOT EXISTS", "CREATE TEMP TABLE")
                       .replace("CREATE UNIQUE INDEX IF NOT EXISTS", "CREATE UNIQUE INDEX")
                       .replace("CREATE INDEX IF NOT EXISTS", "CREATE INDEX"))
    await conn.execute(
        """
        CREATE TEMP TABLE orion_want_event (
            event_id text PRIMARY KEY, want_id text NOT NULL, action text NOT NULL,
            status text NOT NULL, at timestamptz NOT NULL, stored_at timestamptz NOT NULL DEFAULT now(),
            expect text
        )
        """
    )
    await conn.execute(
        """
        CREATE TEMP TABLE orion_project (
            project_id text PRIMARY KEY, from_want_id text
        )
        """
    )
    await conn.execute(
        """
        CREATE TEMP TABLE chat_history_log (
            correlation_id text PRIMARY KEY
        )
        """
    )
    await conn.execute(
        "INSERT INTO orion_want_event (event_id, want_id, action, status, at) "
        "VALUES ('wantev_spoke000000', $1, 'spoke', 'active', now())",
        WANT,
    )
    await conn.execute("INSERT INTO chat_history_log (correlation_id) VALUES ('turn-1')")
    await conn.execute(
        "INSERT INTO orion_project (project_id, from_want_id) VALUES ('guess', $1)", WANT)
    return conn, PostgresStore(_Pool(conn))


@pytest.mark.asyncio
async def test_a_minute_tick_does_not_rewrite_unchanged_event_rows():
    conn, store = await _committed_store()
    try:
        opened = await store.open(
            words="play the guessing game", why_juniper="it needs you",
            source_kind="want", source_ref=f"want:{WANT}", opened_corr="turn-1", want_id=WANT,
        )
        before = await conn.fetch(
            "SELECT event_id, xmin::text AS xmin FROM orion_with_you_event ORDER BY event_id"
        )
        assert before
        await store.tick_clock(enabled=True)
        after = await conn.fetch(
            "SELECT event_id, xmin::text AS xmin FROM orion_with_you_event ORDER BY event_id"
        )
        assert [(r["event_id"], r["xmin"]) for r in after] == [(r["event_id"], r["xmin"]) for r in before]
        assert opened["ask_id"]
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_mark_told_writes_told_at_on_the_event_row(store):
    opened = await store.open(
        words="play the guessing game", why_juniper="it needs you",
        source_kind="want", source_ref=f"want:{WANT}", opened_corr="turn-1", want_id=WANT,
    )
    event_id = (await store.untold())[0]["event_id"]
    await store.mark_told([event_id], corr="turn-next")
    row = await store.pool.conn.fetchrow(
        "SELECT told_at, told_corr FROM orion_with_you_event WHERE event_id = $1", event_id
    )
    assert row["told_at"] is not None and row["told_corr"] == "turn-next"
    assert opened["ask_id"]


@pytest.mark.asyncio
async def test_a_named_want_with_no_events_is_refused(store):
    with pytest.raises(StoreError, match="want_deadbeefdead"):
        await store.open(
            words="play the guessing game", why_juniper="it needs you",
            source_kind="chat", source_ref="chat:turn-1", opened_corr="turn-1",
            want_id="want_deadbeefdead",
        )

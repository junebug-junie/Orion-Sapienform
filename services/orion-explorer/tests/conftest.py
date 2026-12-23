"""The Postgres half needs ORION_EXPLORER_TEST_DSN: a disposable database whose name holds "test" (CI provides one). Each test empties it."""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

os.environ.setdefault("ORION_BUS_URL", "redis://127.0.0.1:6379/0")
os.environ.setdefault("POSTGRES_URI", "postgresql://unused")

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parents[1]
for p in (str(REPO), str(SERVICE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.coordinator import Coordinator  # noqa: E402
from app.readers import Readers  # noqa: E402
from app.settings import Settings  # noqa: E402
from app.store import Store  # noqa: E402
from orion.exploration.rules import Start, pick_refusal  # noqa: E402
from orion.exploration.trail import Opened, StoredLink  # noqa: E402
from orion.schemas.presence import PrimePresenceV1  # noqa: E402

DSN = os.environ.get("ORION_EXPLORER_TEST_DSN", "")
MIGRATIONS = ("temporal_self_event_v1", "experience_now_v1", "experience_graph_v1", "scout_look_v1", "exploration_v1")
NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)
needs_pg = pytest.mark.skipif(not DSN, reason="ORION_EXPLORER_TEST_DSN is not set")


def migration(name: str) -> str:
    # One string is one transaction here, and an index can not be built CONCURRENTLY in one.
    return (REPO / f"services/orion-sql-db/manual_migration_{name}.sql").read_text().replace(" CONCURRENTLY", "")


@pytest.fixture
def db():
    import psycopg

    if not DSN:
        pytest.skip("ORION_EXPLORER_TEST_DSN is not set")
    with psycopg.connect(DSN, autocommit=True) as conn:
        assert "test" in conn.info.dbname, "refused: this database is emptied"
        conn.execute("DROP SCHEMA IF EXISTS orion_scope CASCADE")
        conn.execute("DROP SCHEMA public CASCADE")
        conn.execute("CREATE SCHEMA public")
        for name in MIGRATIONS:
            conn.execute(migration(name))
            conn.execute("RESET ALL")
        # The acts ledger is orion-sql-writer's: the columns the readers ask for.
        conn.execute("CREATE TABLE grammar_acts (act_id text PRIMARY KEY, actor text, verb text, object_ref text, goal_ref text, parent_act_id text, "
                     "correlation_id text, opened_at timestamptz, closed_at timestamptz)")
        yield conn


class Clock:
    def __init__(self) -> None:
        self.at = NOW

    def __call__(self) -> datetime:
        return self.at

    def on(self, **kw: float) -> None:
        self.at += timedelta(**kw)


class World(Readers):
    """Records in memory, behind the same interface. Every open costs ``cost`` seconds of database time."""

    def __init__(self, *, starts=(), cost: float = 0.5) -> None:
        super().__init__(None, role=None)
        self.graph = object()
        self.records: dict[str, Opened] = {}
        self.begin: list[Start] = list(starts)
        self.cost, self.read = cost, []
        self.touch: dict[str, tuple[list, list]] = {}
        self.agenda: dict = {"raw": None, "failed": None}       # the saved agenda, and why it can not be read
        self.named: dict[str, datetime] = {}                    # the newest record that names a thing
        self.base, self.named_reads = self, 0
        self.wordless: set[str] = set()                         # refs with no label

    def fresh(self) -> "World":
        one = World(cost=self.cost)
        one.records, one.read, one.touch, one.named, one.base = self.records, self.read, self.touch, self.named, self
        return one

    def add(self, ref: str, *to: str, status: str = "opened", degree=None, **facts) -> None:
        links = [StoredLink(ref, t, ref) for t in to] if status == "opened" else []
        self.records[ref] = Opened(ref, status=status, reason=None if status == "opened" else "down", links=links, facts=facts,
                                   degree=degree or {})

    def start(self, ref: str, domain: str, at: datetime = NOW - timedelta(days=3)) -> None:
        self.begin.append(Start(ref, domain, at, at))

    async def open(self, ref, *, domain, limit_sec=10.0):
        self.seconds += self.cost
        self.read.append(ref)
        got = self.records.get(ref) or Opened(ref, status="not_found", reason="no such record")
        return Opened(ref, status=got.status, reason=got.reason, links=list(got.links), facts=dict(got.facts), degree=dict(got.degree),
                      db_seconds=self.cost)

    async def starts(self, clock_kinds):
        return list(self.begin)

    async def named_at(self, refs, since):
        self.seconds += self.cost
        self.base.named_reads += 1
        return {r: at for r in refs if (at := self.named.get(r)) is not None and at > since}

    async def labels(self, refs):
        return {r: ("memory", f"words of {r}") for r in refs if r not in self.base.wordless}

    async def joined(self, a, c):
        return False

    async def touches(self, thing, lo):
        return self.touch.get(thing, ([], []))


def play(scenario, **settings):
    """Run ``scenario(coordinator, world, clock, presence)`` on an empty ledger."""
    async def go():
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool

        pool = AsyncConnectionPool(conninfo=DSN, min_size=1, max_size=4, open=False,
                                   kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
        await pool.open()
        try:
            world, clock, presence = World(), Clock(), {"state": "present", "activation": "low_activity", "body": "idle"}

            async def read():
                saved = PrimePresenceV1(presence=presence["state"], activation=presence["activation"], body=presence["body"], since=NOW, as_of=NOW,
                                        tick_sec=15, epoch="e")
                return presence["state"], presence["activation"], "test", pick_refusal(saved, NOW)

            async def agenda():
                return world.agenda["raw"], world.agenda["failed"]
            made = Settings(**{"EXPLORER_DB_SECONDS_PER_DAY": 86400.0, **settings})
            return await scenario(Coordinator(made, Store(pool, role=None), world, read, agenda, now=clock), world, clock, presence)
        finally:
            await pool.close()
    return asyncio.run(go())

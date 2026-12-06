"""Code-written reverie cites (#4090) on REAL Postgres, and the held-row read they depend on.

Orion's review of #4090, round 2: a guard that only proves a string is present is not enough. These run the real
SQL on real rows and assert the consequence:

* Prime hunger: a surprise cited only by a code-written seed cite (citing_ref "...|seed:<ref>") stays in the hunger
  read; a model cite still takes it out.
* NOW_HELD_SQL (#4116): ExperienceStore.held_candidates returns exactly the rows whose own ids match a held key, by
  each id column, and nothing else.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT), str(SERVICE_ROOT / "evals")]

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

EXPERIENCE_NOW = REPO_ROOT / "services/orion-sql-db/manual_migration_experience_now_v1.sql"
AS_OF = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def with_db(fn):
    from uuid import uuid4

    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    import temporal_self_fixture_db as fdb

    async def go():
        schema = "seed_cites_test_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False, kwargs={
                    "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                    "options": f"-c search_path={schema}"}) as pool:
                async with pool.connection() as conn:
                    await fdb.create_schema(conn)
                    for stmt in fdb.statements(EXPERIENCE_NOW.read_text()):
                        await conn.execute(stmt, prepare=False)
                await fn(pool)
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
    asyncio.run(go())


async def add_event(conn, event_id: str, kind: str, *, s: float | None = None, source_ref: str | None = None,
                    correlation_id: str | None = None, subject_ref: str | None = None,
                    related: list[str] | None = None, minutes_ago: int = 30) -> None:
    at = AS_OF - timedelta(minutes=minutes_ago)
    await conn.execute(
        "INSERT INTO temporal_self_event (event_id, day_id, occurred_at, ingested_at, source_kind, payload_json,"
        " surprise_nats, source_ref, correlation_id, subject_ref, related_refs)"
        " VALUES (%s, '2026-12-01', %s, %s, %s, '{}'::jsonb, %s, %s, %s, %s, %s)",
        (event_id, at, at, kind, s, source_ref, correlation_id, subject_ref, related or []))


async def cite(conn, use_id: str, event_id: str, citing_ref: str) -> None:
    await conn.execute("INSERT INTO experience_use (use_id, event_id, citing_organ, citing_ref, shown_id)"
                       " VALUES (%s, %s, 'reverie', %s, 's')", (use_id, event_id, citing_ref))


def test_a_seed_cite_leaves_a_surprise_in_prime_hunger_and_a_model_cite_takes_it_out():
    from orion.schemas.temporal_self import seed_citing_ref

    async def run(pool):
        from app.temporal_self_store import ExperienceStore

        async with pool.connection() as conn:
            await add_event(conn, "prediction_surprise:seeded", "prediction_surprise", s=3.0)
            await add_event(conn, "prediction_surprise:model", "prediction_surprise", s=3.1)
            await cite(conn, "u1", "prediction_surprise:seeded", seed_citing_ref("reverie_question:q1", "episode_memory:x"))
            await cite(conn, "u2", "prediction_surprise:model", "reverie_question:q2")
        rows, _skipped, _msgs, _last = await ExperienceStore(pool).hunger_inputs(
            lo=AS_OF - timedelta(hours=24), as_of=AS_OF, own_kinds=["prime_thought"], bar=math.log(10.0),
            outcome_kinds=["prediction_surprise"], juniper_lo=AS_OF - timedelta(days=30))
        assert [r["event_id"] for r in rows] == ["prediction_surprise:seeded"]

    with_db(run)


def test_held_candidates_match_each_id_column_exactly_and_nothing_else():
    from orion.temporal_self.now import held_lookup

    mem = "episode_memory:d7bfe389-d6ed-587f-a8fe-fd6319e8607b"
    tail = "d7bfe389-d6ed-587f-a8fe-fd6319e8607b"

    async def run(pool):
        from app.temporal_self_store import ExperienceStore

        async with pool.connection() as conn:
            await add_event(conn, f"memory_episode:{tail}", "memory_episode", source_ref=tail)        # source_ref = tail
            await add_event(conn, "dream_day:2026-11-30", "dream_day", related=[mem, "durable_run:x"])  # related_refs
            await add_event(conn, "chat_turn:c", "chat_turn", correlation_id=tail)                 # correlation_id
            await add_event(conn, "faculty_status_changed:f", "faculty_status_changed", subject_ref=mem)  # subject
            await add_event(conn, mem, "memory_episode")                                            # event_id itself
            await add_event(conn, "memory_episode:other", "memory_episode", source_ref=tail + "0",
                            related=["episode_memory:other"])                                      # near miss
            await add_event(conn, "reverie_question:own", "reverie_question", source_ref=tail)      # own kind
            await add_event(conn, "memory_episode:old", "memory_episode", source_ref=tail, minutes_ago=26 * 60)
        got = await ExperienceStore(pool).held_candidates(
            keys=held_lookup([mem]), lo=AS_OF - timedelta(hours=24), as_of=AS_OF, own_kinds=["reverie_question"])
        assert sorted(r["event_id"] for r in got) == sorted([
            f"memory_episode:{tail}", "dream_day:2026-11-30", "chat_turn:c", "faculty_status_changed:f", mem])

    with_db(run)


def test_coverage_counts_only_model_cites_and_shows_seed_cites_on_their_own_line():
    """#4118 / #4186: code-expanded cites (seed and arc) stay out of the rate; via lines carry them (#4242)."""
    from orion.integration.coverage import NOW_READS_SQL, RATE_CITES_MADE_SQL, RATE_USES_SQL, VIA_ARC_SQL, VIA_SEED_SQL
    from orion.schemas.temporal_self import ARC_CITE_MARK, seed_citing_ref

    async def run(pool):
        async with pool.connection() as conn:
            await add_event(conn, "memory_episode:m1", "memory_episode")
            await add_event(conn, "dream_day:d1", "dream_day")
            await add_event(conn, "memory_episode:m2", "memory_episode")
            for shown, closed in (("s_seed_only", True), ("s_model", True), ("s_arc_only", True)):
                await conn.execute("INSERT INTO experience_shown (shown_id, reader_organ, event_ids, since, shown_at,"
                                   " closed_at) VALUES (%s, 'reverie', %s, %s, %s, %s)",
                                   (shown, ["memory_episode:m1", "dream_day:d1", "memory_episode:m2"],
                                    AS_OF - timedelta(hours=1),
                                    AS_OF - timedelta(minutes=20), AS_OF - timedelta(minutes=19) if closed else None))
            await conn.execute("INSERT INTO experience_use (use_id, event_id, citing_organ, citing_ref, shown_id,"
                               " cited_at) VALUES ('a', 'memory_episode:m1', 'reverie', %s, 's_seed_only', %s)",
                               (seed_citing_ref("reverie_question:q1", "episode_memory:m1"), AS_OF - timedelta(minutes=19)))
            await conn.execute("INSERT INTO experience_use (use_id, event_id, citing_organ, citing_ref, shown_id,"
                               " cited_at) VALUES ('b', 'dream_day:d1', 'reverie', 'reverie_question:q2', 's_model', %s)",
                               (AS_OF - timedelta(minutes=19),))
            # Two arc cites of the same experience: uses=2, experiences=1 on the via-arc line.
            arc_ref = f"thought_decision:c1{ARC_CITE_MARK}aaaaaaaaaaaaaaaa"
            await conn.execute("INSERT INTO experience_use (use_id, event_id, citing_organ, citing_ref, shown_id,"
                               " cited_at) VALUES ('c', 'memory_episode:m2', 'chat', %s, 's_arc_only', %s),"
                               " ('d', 'memory_episode:m2', 'chat', %s, 's_arc_only', %s)",
                               (arc_ref, AS_OF - timedelta(minutes=19),
                                f"thought_decision:c2{ARC_CITE_MARK}bbbbbbbbbbbbbbbb", AS_OF - timedelta(minutes=18)))
            p = {"lo": AS_OF - timedelta(hours=2), "hi": AS_OF}
            uses = await (await conn.execute(RATE_USES_SQL, p)).fetchall()
            made = await (await conn.execute(RATE_CITES_MADE_SQL, p)).fetchall()
            seeded = await (await conn.execute(VIA_SEED_SQL, p)).fetchall()
            arced = await (await conn.execute(VIA_ARC_SQL, p)).fetchall()
            reads = await (await conn.execute(NOW_READS_SQL, p)).fetchall()
        assert [r["event_id"] for r in uses] == ["dream_day:d1"]
        assert [(r["citing_organ"], r["n"]) for r in made] == [("reverie", 1)]
        assert [(r["citing_organ"], r["uses"], r["runs"], r["experiences"]) for r in seeded] == [("reverie", 1, 1, 1)]
        assert [(r["citing_organ"], r["uses"], r["decisions"], r["arcs"], r["experiences"]) for r in arced] == [
            ("chat", 2, 2, 2, 1)]
        # Seed-only and arc-only reads count as "cited nothing" (the model named none).
        assert [(r["reads"], r["reads_no_cite"], r["reads_unclosed"]) for r in reads] == [(3, 2, 0)]

    with_db(run)

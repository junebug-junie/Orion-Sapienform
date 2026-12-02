"""Integration patch 7d on real Postgres: ExperienceStore.arc_evidence and record_arc_use, the SQL behind
POST /temporal-self/arcs/use. The exact ref match, one closed shown row with advances_cursor false, uses behind the
cited arcs only, at most 12, and a retry that stores nothing twice.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema.
"""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT), str(TESTS), str(SERVICE_ROOT / "evals")]

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
A1, A2, A3 = "a" * 16, "b" * 16, "c" * 16


def with_db(fn):
    from uuid import uuid4

    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    import temporal_self_fixture_db as fdb

    async def go():
        schema = "arc_use_test_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False, kwargs={
                    "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                    "options": f"-c search_path={schema}"}) as pool:
                async with pool.connection() as conn:
                    await fdb.create_schema(conn)
                await fn(pool)
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
    asyncio.run(go())


async def seed(pool) -> None:
    from psycopg.types.json import Jsonb

    arcs = {A1: [f"chat_history_log:{i}" for i in range(15)] + ["chat_history_log"],
            A2: ["dream_cycle:d1", "chat_history_log:0"],
            A3: ["physiology:cpu:keepalive:1", "substrate_attention_broadcast_log:7"]}
    async with pool.connection() as conn:
        for arc_id, refs in arcs.items():
            await conn.execute(
                "INSERT INTO temporal_self_arc (arc_id, day_id, kind, subject_ref, began_at, status, arc_json) "
                "VALUES (%s, '2026-11-20', 'thread', 'x', %s, 'open', %s)", (arc_id, T0, Jsonb({"evidence_refs": refs})))
        rows = [(f"chat_turn:{i}", "chat_turn", "chat_history_log", str(i), T0 + timedelta(minutes=i)) for i in range(15)]
        rows += [("dream_cycle:d1", "dream_cycle", "dream_cycle", "d1", T0 + timedelta(hours=3)),
                 # a near miss: same ref under another table never matches
                 ("decoy:1", "chat_turn", "chat_history_logx", "1", T0)]
        for eid, kind, table, ref, at in rows:
            await conn.execute(
                "INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, source_table, source_ref) "
                "VALUES (%s, '2026-11-20', %s, %s, %s, %s)", (eid, at, kind, table, ref))


def test_arc_use_store_on_postgres():
    from app.temporal_self_store import ExperienceStore
    from orion.temporal_self.now import arc_events, arc_shown_id, record_arc_use

    async def body(pool):
        await seed(pool)
        store = ExperienceStore(pool)
        arcs, events = await store.arc_evidence([A1, A2, A3, "d" * 16])
        assert set(arcs) == {A1, A2, A3}
        assert set(events) == {f"chat_history_log:{i}" for i in range(15)} | {"dream_cycle:d1"}
        shown = arc_events([(a, arcs.get(a, [])) for a in (A1, A2, A3)], events)
        cited = arc_events([(a, arcs.get(a, [])) for a in (A1, A2)], events)
        sid = arc_shown_id("thought_decision:c1")

        async def post():
            at = datetime.now(timezone.utc)
            return await store.record_arc_use(
                shown_id=sid, reader_organ="chat", reader_run_ref="thought_decision:c1", event_ids=shown.event_ids,
                shown_at=at, decide=lambda row, used: record_arc_use(
                    shown_id=sid, reader_organ=row["reader_organ"], shown_event_ids=list(row["event_ids"]),
                    cited=cited, decision_ref="thought_decision:c1", cited_at=at, already_used=used))

        first = await post()
        assert len(first.uses) == 12 and len(first.rejected_over_cap) == 4
        second = await post()
        assert second.uses == [] and len(second.rejected_over_cap) == 4
        async with pool.connection() as conn:
            srow = await (await conn.execute("SELECT * FROM experience_shown")).fetchall()
            urows = await (await conn.execute("SELECT citing_organ, citing_ref FROM experience_use")).fetchall()
        assert len(srow) == 1 and srow[0]["advances_cursor"] is False and srow[0]["closed_at"] is not None
        assert srow[0]["reader_organ"] == "chat" and len(srow[0]["event_ids"]) == 16
        assert len(urows) == 12 and {r["citing_organ"] for r in urows} == {"chat"}
        assert {r["citing_ref"].split("|")[1] for r in urows} == {f"arc:{A1}", f"arc:{A2}"}
        # the chat read never moves a cursor
        assert await store.last_shown("chat") is None

        # it is not a now read: the coverage report counts it as an arc read instead
        from orion.integration.coverage import ARC_READS_SQL, NOW_READS_SQL

        win = {"lo": datetime.now(timezone.utc) - timedelta(hours=1), "hi": datetime.now(timezone.utc) + timedelta(hours=1)}
        async with pool.connection() as conn:
            await conn.execute(
                "INSERT INTO experience_shown (shown_id, reader_organ, reader_run_ref, event_ids, since, shown_at) "
                "VALUES ('prime-read', 'prime', 'prime_thought:x', '{}', %(lo)s, now())", win)
            now_rows = {r["reader_organ"]: r for r in await (await conn.execute(NOW_READS_SQL, win)).fetchall()}
            now_reads = {o: r["reads"] for o, r in now_rows.items()}
        # #4191: prime's read showed nothing and was never closed: it counts only as empty
        assert (now_rows["prime"]["reads_empty"], now_rows["prime"]["reads_unclosed"],
                now_rows["prime"]["reads_no_cite"]) == (1, 0, 0)
        async with pool.connection() as conn:
            arc_reads = {r["reader_organ"]: (r["reads"], r["reads_no_use"], r["reads_capped"])
                         for r in await (await conn.execute(ARC_READS_SQL, win)).fetchall()}
        assert now_reads == {"prime": 1} and arc_reads == {"chat": (1, 0, 1)}  # 12 uses: it hit the cap

    with_db(body)


def test_a_chat_arc_cite_does_not_hide_a_surprise_from_prime_hunger():
    """HUNGER_SURPRISES_SQL drops an experience an organ attended to. An arc cite credits every event behind the arc,
    not the surprise itself, so it must not hide it; a direct cite still does."""
    from app.temporal_self_store import ExperienceStore

    async def body(pool):
        from orion.prime.hunger import OUTCOME_SURPRISAL_KINDS, SURPRISE_BAR_NATS
        from psycopg.types.json import Jsonb

        now = datetime.now(timezone.utc)
        async with pool.connection() as conn:
            # an outcome surprisal well above the bar (ln 10 nats), another organ's
            await conn.execute(
                "INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, surprise_nats, payload_json) "
                "VALUES ('big', 'd', %s, 'dream_cycle', 9.0, %s)", (now - timedelta(hours=1), Jsonb({"surprise_kind": "surprisal"})))
            await conn.execute(
                "INSERT INTO experience_use (use_id, event_id, citing_organ, citing_ref, shown_id, cited_at) "
                "VALUES ('u1', 'big', 'chat', %s, 's1', now())", (f"thought_decision:c1|arc:{A1}",))
        store = ExperienceStore(pool)

        async def surprises():
            got, _skipped, _msgs, _last = await store.hunger_inputs(
                lo=now - timedelta(hours=24), as_of=now, own_kinds=["prime_thought"], bar=SURPRISE_BAR_NATS,
                outcome_kinds=OUTCOME_SURPRISAL_KINDS, juniper_lo=now - timedelta(days=30))
            return [r["event_id"] for r in got]

        assert await surprises() == ["big"]
        async with pool.connection() as conn:
            await conn.execute(
                "INSERT INTO experience_use (use_id, event_id, citing_organ, citing_ref, shown_id, cited_at) "
                "VALUES ('u2', 'big', 'reverie', 'reverie_question:q', 's2', now())")
        assert await surprises() == []

    with_db(body)

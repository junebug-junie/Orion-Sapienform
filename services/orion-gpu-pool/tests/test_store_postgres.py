"""PostgresStore + the real migration + the real LangGraph Postgres saver, end to end.

Skipped unless GPU_POOL_TEST_POSTGRES_URI points at a scratch database (CI provides one)."""
from __future__ import annotations

import asyncio
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

URI = os.environ.get("GPU_POOL_TEST_POSTGRES_URI")
pytestmark = pytest.mark.skipif(not URI, reason="GPU_POOL_TEST_POSTGRES_URI not set")
SQL_DB = Path(__file__).resolve().parents[3] / "services/orion-sql-db"
MIGRATION = SQL_DB / "manual_migration_gpu_pool_v1.sql"
MIGRATION_V2 = SQL_DB / "manual_migration_gpu_pool_v2_holds.sql"   # stage 4.3
MIGRATION_V3 = SQL_DB / "manual_migration_gpu_pool_v3_actuation_pause.sql"   # stage 5.7
MIGRATION_V4 = SQL_DB / "manual_migration_gpu_pool_v4_value_order.sql"   # attention patch 3b
MIGRATION_V5 = SQL_DB / "manual_migration_gpu_pool_v5_debug_lane.sql"    # gated debug lanes
V5_COLUMNS = [("gpu_pool_leases", "debug_session"), ("gpu_pool_cards", "debug_session")]
V4_LEASE_COLUMNS = [("gpu_pool_leases", "want_id"), ("gpu_pool_leases", "want_net"), ("gpu_pool_leases", "want_family")]


async def _apply(conn, path: Path) -> None:
    """As `psql -f` runs it: statement by statement, autocommit (CREATE INDEX CONCURRENTLY needs it)."""
    sql = "\n".join(l for l in path.read_text().splitlines() if not l.strip().startswith("--"))
    for statement in (s.strip() for s in sql.split(";")):
        if statement:
            await conn.execute(statement)


async def _pool():
    """Production's layout, then the production connection setup (app.store.pool_kwargs +
    ensure_checkpoint_schema): the projection migration applied on a plain connection (public),
    and durable-runs' LangGraph tables already in public at the current migration version --
    so the pool's own saver.setup() must still create its tables in the gpu_pool schema."""
    import psycopg
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    from app.store import ensure_checkpoint_schema, pool_kwargs

    async with await psycopg.AsyncConnection.connect(URI, autocommit=True, row_factory=dict_row) as conn:
        await conn.execute("DROP SCHEMA IF EXISTS gpu_pool CASCADE")
        await conn.execute("DROP TABLE IF EXISTS public.checkpoints, public.checkpoint_blobs, "
                           "public.checkpoint_writes, public.checkpoint_migrations, gpu_pool_leases, gpu_pool_cards")
        await _apply(conn, MIGRATION)
        await _apply(conn, MIGRATION_V2)
        await _apply(conn, MIGRATION_V3)
        await _apply(conn, MIGRATION_V4)
        await _apply(conn, MIGRATION_V5)
        await conn.execute("RESET lock_timeout")
        await AsyncPostgresSaver(conn).setup()          # durable-runs' tables, in public
        # The service role cannot CREATE SCHEMA. The operator creates gpu_pool; boot only checks.
        await conn.execute("CREATE SCHEMA gpu_pool")
    await ensure_checkpoint_schema(URI)
    pool = AsyncConnectionPool(conninfo=URI, min_size=1, max_size=6, open=False, kwargs=pool_kwargs())
    await pool.open()
    return pool


def test_projection_roundtrip_and_single_writer_lock():
    async def go():
        from app.store import PostgresStore

        pool = await _pool()
        try:
            await _roundtrip(pool)
        finally:
            await pool.close()

    async def _roundtrip(pool):
        from app.store import PostgresStore

        store = PostgresStore(pool)
        assert await store.check_schema() == []
        now = datetime(2026, 9, 24, 12, tzinfo=timezone.utc)
        row = {"lease_id": "a", "request_id": "ra", "holder": "h", "work_class": "fast", "priority": "system",
               "kind": "request", "status": "queued", "created_at": now, "updated_at": now}
        await store.upsert_lease(row)
        await store.upsert_lease({**row, "status": "granted", "role": "fast", "generation": 1,
                                  "granted_at": now, "expires_at": now + timedelta(seconds=30)})
        got = await store.lease("a")
        assert got["status"] == "granted" and got["generation"] == 1 and got["role"] == "fast"
        later = now + timedelta(seconds=90)
        touched = await store.touch_lease("a", expires_at=later, updated_at=now + timedelta(seconds=15))
        assert touched is not None and touched["expires_at"] == later and touched["status"] == "granted"
        assert (await store.lease("a"))["expires_at"] == later
        assert await store.touch_lease("missing", expires_at=later, updated_at=later) is None
        assert (await store.lease_by_request("ra"))["lease_id"] == "a"
        assert [r["lease_id"] for r in await store.live_leases()] == ["a"]
        await store.upsert_lease({**row, "status": "released"})
        assert await store.touch_lease("a", expires_at=later, updated_at=later) is None
        assert await store.live_leases() == []
        assert len(await store.find_leases(work_class="fast", holder=None, status="released",
                                           since=now - timedelta(hours=1), until=None, limit=10)) == 1
        await store.upsert_card({"card": "gpu2", "swapped_in": ["agent-gpu2"], "lent": False,
                                 "updated_at": now, "updated_by": "t"})
        assert (await store.cards())[0]["swapped_in"] == ["agent-gpu2"]

        await store.leader()
        assert await store.leader_alive()
        second = PostgresStore(pool)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(second.leader(), timeout=1.0)
        await store.close()
        assert not await store.leader_alive()
        await asyncio.wait_for(second.leader(), timeout=10.0)
        assert await second.leader_alive()
        await second.close()
    asyncio.run(go())


def test_runtime_on_postgres_survives_restart():
    async def go():
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        from app.runtime import PoolRuntime
        from app.store import PostgresStore
        from orion.gpu_pool.config import load_pool_config
        from orion.gpu_pool.discovery import Probe, load_profiles
        from orion.gpu_pool.lease_graph import build_lease_graph
        from orion.schemas.gpu_pool import GpuLeaseRequestV1

        cfg = load_pool_config()
        pool = await _pool()
        try:
            await _restart(pool, cfg, AsyncPostgresSaver, PoolRuntime, PostgresStore, Probe, load_profiles,
                           build_lease_graph, GpuLeaseRequestV1)
        finally:
            await pool.close()

    async def _restart(pool, cfg, AsyncPostgresSaver, PoolRuntime, PostgresStore, Probe, load_profiles,
                       build_lease_graph, GpuLeaseRequestV1):
        saver = AsyncPostgresSaver(pool)
        await saver.setup()

        async def prober(role, url, kind, health):
            return Probe(kind == "service")

        def runtime():
            return PoolRuntime(cfg=cfg, profiles=load_profiles(), store=PostgresStore(pool),
                               graph=build_lease_graph(lambda: cfg, saver), prober=prober)

        rt = runtime()
        await rt.start()
        await rt.tick()
        a = await rt.acquire(GpuLeaseRequestV1(verb="acquire", work_class="diffusion", holder="h", request_id="pg1"))
        b = await rt.acquire(GpuLeaseRequestV1(verb="acquire", work_class="diffusion", holder="h", request_id="pg2"))
        assert a.status == "granted" and b.status == "queued"

        rt2 = runtime()                           # restart on the same database
        await rt2.start()
        await rt2.tick()
        assert (await rt2.release(a.lease_id, "ok")).status == "ok"
        assert (await rt2.store.lease(b.lease_id))["status"] == "granted"
        path = [h["event"] for h in await rt2.history(b.lease_id)]
        assert path == ["admit", "grant"]
    asyncio.run(go())


def test_heartbeat_past_grant_ttl_survives_recall_and_restart_on_postgres():
    """Orion review 1/3 Q3: real Postgres roundtrip of heartbeat past grant-time TTL -> recall ->
    warm restart (_sync_row), verifying aware timestamptz vs checkpoint ISO string and zero new
    checkpoints written during heartbeats."""
    async def go():
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        from app.runtime import PoolRuntime
        from app.store import PostgresStore
        from orion.gpu_pool.config import load_pool_config
        from orion.gpu_pool.discovery import Probe, load_profiles
        from orion.gpu_pool.lease_graph import build_lease_graph
        from orion.schemas.gpu_pool import GpuLeaseRequestV1

        cfg = load_pool_config()
        pool = await _pool()
        try:
            saver = AsyncPostgresSaver(pool)
            await saver.setup()
            now_box = [datetime(2026, 12, 28, 1, 0, tzinfo=timezone.utc)]

            async def prober(role, url, kind, health):
                return Probe(kind == "service")

            def runtime():
                return PoolRuntime(cfg=cfg, profiles=load_profiles(), store=PostgresStore(pool),
                                   graph=build_lease_graph(lambda: cfg, saver), prober=prober,
                                   now=lambda: now_box[0])

            rt = runtime()
            await rt.start()
            await rt.tick()
            h = await rt.acquire(GpuLeaseRequestV1(
                verb="acquire", work_class="diffusion", holder="h", request_id="pg-hb-1",
                kind="hold", priority="background", retryable=True))
            assert h.status == "granted"
            before_cp = await _count(pool, "SELECT count(*) AS n FROM gpu_pool.checkpoints WHERE thread_id=%s",
                                     (f"gpu_pool:{h.lease_id}",))

            for _ in range(3):
                now_box[0] += timedelta(seconds=cfg.defaults.hold_lease_ttl_sec // 2)
                assert (await rt.heartbeat(h.lease_id)).status == "granted"
            after_cp = await _count(pool, "SELECT count(*) AS n FROM gpu_pool.checkpoints WHERE thread_id=%s",
                                    (f"gpu_pool:{h.lease_id}",))
            assert after_cp == before_cp
            after_beats = await rt.store.lease(h.lease_id)
            assert after_beats["expires_at"] == now_box[0] + timedelta(seconds=cfg.defaults.hold_lease_ttl_sec)

            recall_by = (now_box[0] + timedelta(seconds=30)).isoformat()
            recalled = await rt._resume(h.lease_id, {"type": "recall", "reason": "pg_test", "recall_by": recall_by})
            assert recalled is not None and recalled["status"] == "recalling"
            assert recalled["expires_at"] == after_beats["expires_at"]

            # Warm restart on the same Postgres DB: boot _sync_row + tick must keep it recalling.
            rt2 = runtime()
            await rt2.start()
            now_box[0] += timedelta(seconds=5)
            await rt2.tick()
            reloaded = await rt2.store.lease(h.lease_id)
            assert reloaded["status"] == "recalling" and reloaded["expires_at"] == after_beats["expires_at"]
        finally:
            await pool.close()
    asyncio.run(go())


def _run_with_runtime(body):
    """Build a real PoolRuntime on Postgres (saver in the pool schema) and run ``body(rt, pool)``."""
    async def go():
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        from app.runtime import PoolRuntime
        from app.store import PostgresStore
        from orion.gpu_pool.config import load_pool_config
        from orion.gpu_pool.discovery import Probe, load_profiles
        from orion.gpu_pool.lease_graph import build_lease_graph

        cfg = load_pool_config()
        pool = await _pool()
        try:
            saver = AsyncPostgresSaver(pool)
            await saver.setup()

            async def prober(role, url, kind, health):
                return Probe(kind == "service")

            rt = PoolRuntime(cfg=cfg, profiles=load_profiles(), store=PostgresStore(pool),
                             graph=build_lease_graph(lambda: cfg, saver), prober=prober)
            await rt.start()
            await rt.tick()
            await body(rt, pool)
        finally:
            await pool.close()
    asyncio.run(go())


async def _count(pool, sql, args=()):
    async with pool.connection() as conn:
        return (await (await conn.execute(sql, args)).fetchone())["n"]


def test_lease_threads_live_in_their_own_schema_not_the_shared_table():
    """durable-runs' resume sweep lists every row of public.checkpoints: pool threads there made
    that scan grow with every inference and stalled lease RPCs behind it (2026-09-25)."""
    from orion.schemas.gpu_pool import GpuLeaseRequestV1

    async def body(rt, pool):
        a = await rt.acquire(GpuLeaseRequestV1(verb="acquire", work_class="diffusion", holder="h", request_id="s1"))
        assert a.status == "granted"
        assert await _count(pool, "SELECT count(*) AS n FROM gpu_pool.checkpoints WHERE thread_id=%s",
                            (f"gpu_pool:{a.lease_id}",)) > 0
        assert await _count(pool, "SELECT count(*) AS n FROM public.checkpoints") == 0   # durable-runs' table untouched
        assert await _count(pool, "SELECT count(*) AS n FROM public.gpu_pool_leases") > 0   # projection stays in public
        assert await _count(pool, "SELECT max(v) AS n FROM gpu_pool.checkpoint_migrations") == \
            await _count(pool, "SELECT max(v) AS n FROM public.checkpoint_migrations")
        assert [h["event"] for h in await rt.history(a.lease_id)] == ["admit", "grant"]
    _run_with_runtime(body)


def test_boot_adopts_lease_threads_left_in_the_shared_tables_and_leaves_others():
    from orion.schemas.gpu_pool import GpuLeaseRequestV1

    async def body(rt, pool):
        a = await rt.acquire(GpuLeaseRequestV1(verb="acquire", work_class="diffusion", holder="h", request_id="s2"))
        thread = f"gpu_pool:{a.lease_id}"
        async with pool.connection() as conn:
            # Recreate the pre-schema layout: this lease's thread (and a durable-runs thread) in public.
            for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
                await conn.execute(f"INSERT INTO public.{table} SELECT * FROM gpu_pool.{table}")
                await conn.execute(f"DELETE FROM gpu_pool.{table}")
            await conn.execute("INSERT INTO public.checkpoints (thread_id, checkpoint_ns, checkpoint_id, checkpoint, "
                               "metadata) VALUES ('durable-run-1', '', 'c1', '{}', '{}')")
        moved = await rt.store.adopt_public_checkpoints()
        assert moved > 0
        for _ in range(6):   # no pooled connection keeps the adopt step's lock_timeout
            async with pool.connection() as conn:
                assert (await (await conn.execute("SHOW lock_timeout")).fetchone())["lock_timeout"] == "0"
        assert await rt.store.adopt_public_checkpoints() == 0          # idempotent
        assert await _count(pool, "SELECT count(*) AS n FROM public.checkpoints WHERE thread_id LIKE 'gpu_pool:%%'") == 0
        assert await _count(pool, "SELECT count(*) AS n FROM public.checkpoints WHERE thread_id='durable-run-1'") == 1
        assert await _count(pool, "SELECT count(*) AS n FROM gpu_pool.checkpoints WHERE thread_id=%s", (thread,)) > 0
        # the lease still resumes from its adopted history
        assert (await rt.release(a.lease_id, "ok")).status == "ok"
        assert [h["event"] for h in await rt.history(a.lease_id)][:2] == ["admit", "grant"]
    _run_with_runtime(body)


def test_prune_forgets_only_old_ended_leases_in_bounded_batches():
    from orion.schemas.gpu_pool import GpuLeaseRequestV1, GpuPoolControlV1

    async def body(rt, pool):
        async def lease(rid):
            return (await rt.acquire(GpuLeaseRequestV1(verb="acquire", work_class="diffusion", holder="h",
                                                       request_id=rid))).lease_id
        old = [await lease(f"o{i}") for i in range(3)]
        for lid in old:
            await rt.release(lid, "ok")
        fresh = await lease("f")
        await rt.release(fresh, "ok")
        gone_unavailable, dead, live = await lease("u"), await lease("d"), await lease("l")
        async with pool.connection() as conn:
            await conn.execute("UPDATE gpu_pool_leases SET status='unavailable' WHERE lease_id=%s", (gone_unavailable,))
            await conn.execute("UPDATE gpu_pool_leases SET status='dead_letter' WHERE lease_id=%s", (dead,))
            await conn.execute("UPDATE gpu_pool_leases SET updated_at = now() - interval '10 days' "
                               "WHERE lease_id = ANY(%s)", ([*old, gone_unavailable, dead, live],))
        cutoff = datetime.now(timezone.utc) - timedelta(days=7)
        assert await rt.store.prune_checkpoints(cutoff, batch=2) == 4      # 3 released + 1 unavailable, 2 per batch
        assert await rt.store.prune_checkpoints(cutoff) == 0

        async def thread_rows(lid):
            return await _count(pool, "SELECT count(*) AS n FROM gpu_pool.checkpoints WHERE thread_id=%s",
                                (f"gpu_pool:{lid}",))

        async def lease_rows(lid):
            return await _count(pool, "SELECT count(*) AS n FROM gpu_pool_leases WHERE lease_id=%s", (lid,))
        for lid in [*old, gone_unavailable]:                  # ended and old: thread and row gone
            assert await thread_rows(lid) == 0 and await lease_rows(lid) == 0
        assert await _count(pool, "SELECT count(*) AS n FROM gpu_pool.checkpoint_writes WHERE thread_id = ANY(%s)",
                            ([f"gpu_pool:{lid}" for lid in old],)) == 0
        for lid in (fresh, dead, live):                       # recent / dead letter / still granted: kept
            assert await thread_rows(lid) > 0 and await lease_rows(lid) == 1
        reply = await rt.control(GpuPoolControlV1(verb="backfill", backfill={
            "status": "released", "preview": False, "limit": 10}))
        assert reply.detail["replayed"] == 1 and reply.detail["skipped_no_history"] == []
    _run_with_runtime(body)


def test_v2_and_v3_migrations_are_additive_idempotent_and_seen_by_check_schema():
    """Applied to a live-shaped v1 table with rows: nothing lost, re-runnable, and check_schema names
    exactly the columns each file still owes (the pool heals those at boot since 2026-09-30:
    tests/test_schema_self_heal_postgres.py)."""
    async def go():
        import psycopg
        from psycopg.rows import dict_row

        from app.store import PostgresStore

        async with await psycopg.AsyncConnection.connect(URI, autocommit=True, row_factory=dict_row) as conn:
            await conn.execute("DROP TABLE IF EXISTS gpu_pool_leases, gpu_pool_cards")
            await _apply(conn, MIGRATION)
            await conn.execute("INSERT INTO gpu_pool_leases (lease_id, request_id, holder, work_class, priority, kind, "
                               "status, created_at) VALUES ('old', 'r-old', 'h', 'fast', 'system', 'request', 'granted', now())")
            await conn.execute("INSERT INTO gpu_pool_cards (card, swapped_in) VALUES ('gpu2', '{agent-gpu2}')")
        pool = await _v1_only_pool()
        try:
            assert len(await PostgresStore(pool).check_schema()) == 14     # all of v2 + v3 + v4 + v5
        finally:
            await pool.close()
        async with await psycopg.AsyncConnection.connect(URI, autocommit=True, row_factory=dict_row) as conn:
            await _apply(conn, MIGRATION_V2)
            await _apply(conn, MIGRATION_V2)                      # idempotent
            row = await (await conn.execute("SELECT * FROM gpu_pool_leases WHERE lease_id='old'")).fetchone()
            assert row["status"] == "granted" and row["hold_lease_id"] is None
            card = await (await conn.execute("SELECT * FROM gpu_pool_cards WHERE card='gpu2'")).fetchone()
            assert card["swapped_in"] == ["agent-gpu2"] and card["swap_generation"] == 0 and card["swap_action"] is None
            idx = await (await conn.execute("SELECT indisvalid FROM pg_index WHERE indexrelid = "
                                            "'gpu_pool_leases_hold_idx'::regclass")).fetchone()
            assert idx["indisvalid"]
        pool = await _v1_only_pool()
        try:                                                       # stage 5.7: v3 (and 3b's v4) still owed
            assert sorted(await PostgresStore(pool).check_schema()) == sorted([
                ("gpu_pool_cards", "actuation_paused_at"), ("gpu_pool_cards", "actuation_paused_by")] + V4_LEASE_COLUMNS + V5_COLUMNS)
        finally:
            await pool.close()
        async with await psycopg.AsyncConnection.connect(URI, autocommit=True, row_factory=dict_row) as conn:
            await _apply(conn, MIGRATION_V3)
            await _apply(conn, MIGRATION_V3)                      # idempotent
            card = await (await conn.execute("SELECT * FROM gpu_pool_cards WHERE card='gpu2'")).fetchone()
            assert card["swapped_in"] == ["agent-gpu2"] and card["actuation_paused_at"] is None \
                and card["actuation_paused_by"] is None           # additive: not paused by the migration
        pool = await _v1_only_pool()
        try:                                                       # attention 3b: v4 still owed
            assert sorted(await PostgresStore(pool).check_schema()) == sorted(V4_LEASE_COLUMNS + V5_COLUMNS)
        finally:
            await pool.close()
        async with await psycopg.AsyncConnection.connect(URI, autocommit=True, row_factory=dict_row) as conn:
            await _apply(conn, MIGRATION_V4)
            await _apply(conn, MIGRATION_V4)                      # idempotent
            row = await (await conn.execute("SELECT * FROM gpu_pool_leases WHERE lease_id='old'")).fetchone()
            assert row["status"] == "granted" and row["want_net"] is None   # additive: no bid on old rows
            await _apply(conn, MIGRATION_V5)
            await _apply(conn, MIGRATION_V5)                      # idempotent
            row = await (await conn.execute("SELECT * FROM gpu_pool_leases WHERE lease_id='old'")).fetchone()
            card = await (await conn.execute("SELECT * FROM gpu_pool_cards WHERE card='gpu2'")).fetchone()
            assert row["debug_session"] is None and card["debug_session"] is None   # additive: no lane is opened
        pool = await _v1_only_pool()
        try:
            assert await PostgresStore(pool).check_schema() == []
        finally:
            await pool.close()
    asyncio.run(go())


async def _v1_only_pool():
    from psycopg_pool import AsyncConnectionPool

    from app.store import pool_kwargs
    pool = AsyncConnectionPool(conninfo=URI, min_size=1, max_size=2, open=False, kwargs=pool_kwargs())
    await pool.open()
    return pool


def test_holds_children_and_a_mid_load_card_survive_a_restart_on_postgres():
    """Acceptance check 6 on the real tables: the hold resumes by lease_id with its child's link,
    and a restart mid-load reconciles with `status` instead of a second transition."""
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    from app.runtime import PoolRuntime
    from app.store import PostgresStore
    from orion.gpu_pool.config import load_pool_config
    from orion.gpu_pool.discovery import Probe, load_profiles
    from orion.gpu_pool.lease_graph import build_lease_graph
    from orion.schemas.gpu_pool import GpuActuateV1, GpuLeaseRequestV1, GpuPoolControlV1

    class Bus:
        def __init__(self):
            self.published = []

        async def publish(self, channel, env):
            self.published.append((channel, env))

        def record_hop_success(self, *a):
            pass

        def record_hop_timeout(self, *a):
            pass

    async def go():
        cfg = load_pool_config()
        pool = await _pool()
        try:
            saver = AsyncPostgresSaver(pool)
            await saver.setup()

            async def prober(role, url, kind, health):
                return Probe(kind == "service")

            def runtime(bus):
                rt = PoolRuntime(cfg=cfg, profiles=load_profiles(), store=PostgresStore(pool),
                                 graph=build_lease_graph(lambda: cfg, saver), prober=prober, bus=bus)
                return rt

            rt = runtime(Bus())
            await rt.start()
            await rt.tick()
            # world is a 2-slot service: a hold there stands in for a run (no llm probe needed)
            h = await rt.acquire(GpuLeaseRequestV1(verb="acquire", work_class="world", holder="durable-runs:r1",
                                                   request_id="r1:1", kind="hold", retryable=True))
            assert h.status == "granted"
            c = await rt.attach(GpuLeaseRequestV1(verb="attach", work_class="world", holder="gw", request_id="c1",
                                                  hold_lease_id=h.lease_id, hold_generation=h.grant.generation))
            assert c.status == "granted"
            assert (await rt.store.lease(c.lease_id))["hold_lease_id"] == h.lease_id
            # an in-flight load, as the engine persists it
            from orion.gpu_pool.scheduler import SwapLoad
            await rt._begin_actuation(SwapLoad("agent-gpu2", "demand"))
            sent = [GpuActuateV1.model_validate(e.payload) for ch, e in rt.bus.published
                    if ch == "orion:gpu_pool:actuate:request"]
            # enforce: the boot asked what gpu2 holds (one read-only status), then the load
            assert [m.action for m in sent] == ["status", "load"]
            load = sent[1]

            bus2 = Bus()
            rt2 = runtime(bus2)
            await rt2.start()
            assert rt2.cards["gpu2"].swap_state == "loading" and rt2.cards["gpu2"].swap_generation == 1
            rt2._ctx_seen["agent-gpu2"] = 131072              # seen_ctx jsonb round trip
            await rt2._save_seen_ctx()
            row = {c["card"]: c for c in await rt2.store.cards()}["gpu2"]
            assert row["seen_ctx"]["agent-gpu2"] == 131072 and row["swap_state"] == "loading"
            msgs = [GpuActuateV1.model_validate(e.payload) for ch, e in bus2.published
                    if ch == "orion:gpu_pool:actuate:request"]
            assert [(m.action, m.generation) for m in msgs] == [("status", load.generation)]
            st = await rt2.status(h.lease_id)
            assert st.status == "granted" and st.grant.generation == h.grant.generation
            snap = await rt2.snapshot()
            assert {r.lease_id: r.hold_lease_id for r in snap.leases}[c.lease_id] == h.lease_id
            gpu2 = next(x for x in snap.cards if x.card == "gpu2")
            assert gpu2.swap_state == "loading" and gpu2.actuation["action_id"] == load.action_id
            # stage 5.7: the emergency stop is persisted, so a restarted pool stays paused
            paused = await rt2.control(GpuPoolControlV1(verb="pause_actuation", actor="juniper"))
            assert paused.ok and paused.detail["in_flight"] == ["agent-gpu2"]
            rows = await rt2.store.cards()
            assert all(r["actuation_paused_at"] is not None and r["actuation_paused_by"] == "juniper" for r in rows)
            rt3 = runtime(Bus())
            await rt3.start()
            assert rt3.paused is not None and rt3.paused["by"] == "juniper"
            assert (await rt3.snapshot()).actuation_paused["paused"] is True
            assert (await rt3.control(GpuPoolControlV1(verb="resume_actuation", actor="juniper"))).ok
            assert all(r["actuation_paused_at"] is None for r in await rt3.store.cards())
            rt4 = runtime(Bus())
            await rt4.start()
            assert rt4.paused is None
        finally:
            await pool.close()
    asyncio.run(go())


def test_an_open_debug_lane_and_its_seat_survive_a_restart_on_postgres():
    """A restart in the middle of a test must not hand the test engine Orion's work, nor lose the time limit."""
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    from app.store import PostgresStore
    from tests.test_debug_lane_runtime import WAITS, World

    async def go():
        pool = await _pool()
        try:
            saver = AsyncPostgresSaver(pool)
            await saver.setup()
            w = await World(store=PostgresStore(pool), saver=saver).boot()
            session = await w.open(minutes=200)
            seat = await w.seat(session)
            assert seat.status == "granted"
            until = w.rt.debug.sessions["agent"].expires_at
            again = await World(store=PostgresStore(pool), saver=saver, clock=w.clock).boot()
            held = again.rt.debug.sessions["agent"]
            assert (held.session_id, held.expires_at, held.is_open) == (session, until, True)
            assert (await again.orion()).status in WAITS
            assert (await again.call(seat, proof=again.proof(seat))).status == "granted"
            assert (await again.close()).ok
            rows = [c["debug_session"] for c in await again.store.cards() if c.get("debug_session")]
            assert [r["close_reason"] for r in rows] == ["closed_by_hand"]
        finally:
            await pool.close()
    asyncio.run(go())


def test_a_debug_session_on_two_cards_is_saved_whole_or_not_at_all():
    """Half a save, refused to the caller, used to come back as an open lane after a restart."""
    from app.store import PostgresStore

    async def go():
        pool = await _pool()
        try:
            store = PostgresStore(pool)
            good = {"card": "h0", "debug_session": {"role": "agent-deep"}, "updated_at": datetime.now(timezone.utc),
                    "updated_by": "t"}
            with pytest.raises(Exception):
                await store.upsert_cards([good, {**good, "card": None}])
            assert not [c for c in await store.cards() if c["card"] == "h0"]
            await store.upsert_cards([good, {**good, "card": "h1"}])
            assert {c["card"] for c in await store.cards() if c.get("debug_session")} == {"h0", "h1"}
        finally:
            await pool.close()
    asyncio.run(go())

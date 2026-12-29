"""Real Postgres tests for Swing 2 emergence locked door.

Verifies against a real PostgreSQL instance (throwaway schema, dropped on teardown):
  1. Both migrations (manual_migration_emergence_v1.sql and manual_migration_emergence_unlock_v1.sql)
     apply cleanly and idempotently (applied twice).
  2. Knock -> Approve writes emergence_unlock + closes orion_ask atomically, and UNIQUE (ask_id)
     plus status checks prevent duplicate unlocks.
  3. Approved read returns sanitized snapshot with provenance (run_id, window_days, turn_window_days,
     read_back_to, redacted_sentence_count, sighting_scan_truncated) and strips dropped_blind_count.
  4. _expire_stale_rows real SQL transitions TTL-elapsed unlocks to 'expired' and pursuit-ended
     unlocks to 'closed'; GET /api/orion/emergence/unlocks/{id} refuses expired, closed, and
     revoked unlocks with 410 and zero snapshot data.
  5. Scan truncation above SIGHTING_SCAN_LIMIT sets sighting_scan_truncated=True and warns in note.

Skipped without ORION_TEST_PG_URI (a throwaway database). CI runs it in
.github/workflows/orion-hub-energy-pg.yml (must not skip).
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

HUB_DIR = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
if str(HUB_DIR) not in sys.path:
    sys.path.insert(0, str(HUB_DIR))

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = [
    pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required"),
    pytest.mark.asyncio,
]

MIGRATIONS = [
    REPO / "services/orion-sql-db/manual_migration_emergence_v1.sql",
    REPO / "services/orion-sql-db/manual_migration_emergence_unlock_v1.sql",
]


def _schema_local_sql(sql: str) -> str:
    """Strip explicit ``public.`` qualifiers so migrations run inside our isolated throwaway schema."""
    return sql.replace("public.", "")


async def _setup_schema(conn: Any) -> None:
    # Minimal prerequisite tables referenced by emergence_routes.py.
    await conn.execute(
        """
        CREATE TABLE orion_ask (
            ask_id text PRIMARY KEY,
            asked_of text NOT NULL DEFAULT 'juniper',
            question text NOT NULL,
            evidence_refs jsonb NOT NULL DEFAULT '[]'::jsonb,
            image_ref text,
            image_refs jsonb NOT NULL DEFAULT '[]'::jsonb,
            status text NOT NULL DEFAULT 'open',
            answer text,
            answered_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            expires_at timestamptz,
            source_kind text,
            source_ref text,
            answer_detail jsonb
        );
        CREATE TABLE orion_pursuit (
            pursuit_id text PRIMARY KEY,
            state text NOT NULL DEFAULT 'open'
        );
        """
    )
    # Apply both emergence migrations twice to verify idempotency.
    for _ in range(2):
        for path in MIGRATIONS:
            await conn.execute(_schema_local_sql(path.read_text()))


async def test_locked_door_real_postgres_lifecycle_expiry_revocation_and_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asyncpg = pytest.importorskip("asyncpg")
    from scripts import ask_routes, emergence_routes
    from scripts.rest_mode_routes import CSRF_HEADER_VALUE

    schema = "emergence_door_pg_" + uuid4().hex[:10]
    admin = await asyncpg.connect(DSN)
    await admin.execute(f'CREATE SCHEMA "{schema}"')
    try:
        pool = await asyncpg.create_pool(
            DSN,
            min_size=1,
            max_size=4,
            server_settings={"search_path": schema},
        )
        try:
            async with pool.acquire() as conn:
                await _setup_schema(conn)
                now = datetime.now(timezone.utc)
                await conn.execute(
                    "INSERT INTO orion_pursuit (pursuit_id, state) VALUES ($1, 'waiting')",
                    "pursuit_111111111111",
                )
                await conn.execute(
                    "INSERT INTO emergence_projector_run "
                    "(run_id, window_days, turn_window_days, node_count, edge_count, designed_edge_count, "
                    " observed_edge_count, total_episodes, routine_zero_episodes, routine_zero_ratio, "
                    " sightings_by_invariant, elapsed_sec, status, read_back_to, stored_at) "
                    "VALUES ($1, 30, 2, 100, 80, 50, 30, 40, 39, 0.975, $2::jsonb, 1.2, 'ok', $3::jsonb, $4)",
                    "emg_pg_run_1",
                    json.dumps({"unprompted_drilldown": 1}),
                    json.dumps({"turns": "2026-12-27T00:00:00Z"}),
                    now,
                )
                await conn.execute(
                    "INSERT INTO emergence_sighting "
                    "(sighting_id, run_id, invariant, domain_kind, seed_ref, surfaces, path_refs, observed_at, "
                    " scaffolding_account, surplus_summary, epistemic_verified, metrics) "
                    "VALUES "
                    "('ems_pg_good', 'emg_pg_run_1', 'unprompted_drilldown', 'cognitive', 'turn:pg1', "
                    " ARRAY['chat','roam'], ARRAY['turn:pg1','table:body_roam_decision'], $1, "
                    " 'designed envelope: TRIGGERED_BY(trigger:chat:pg1). Assigned to the control arm.', "
                    " 'unprompted primary-source read turn:pg1 -> table:body_roam_decision', false, "
                    " '{\"query_count\": 2, \"holdback_flag\": true}'::jsonb), "
                    "('ems_pg_blind', 'emg_pg_run_1', 'topology_divergence', 'cognitive', 'turn:pg1', "
                    " ARRAY['chat','replicant'], ARRAY['turn:pg1','curiosity_replica_plan:hidden'], $1, "
                    " 'none', 'blind link', NULL, '{}'::jsonb)",
                    now,
                )

            app = FastAPI()
            app.state.memory_pg_pool = pool
            app.include_router(ask_routes.router)
            app.include_router(emergence_routes.router)

            async def _noop_pub(_ev: Any) -> bool:
                return True

            monkeypatch.setattr(ask_routes, "_publish_answered", _noop_pub)
            monkeypatch.setattr(emergence_routes, "_turn_mark", lambda req, tid: ("hub_chat", None))
            monkeypatch.setattr(emergence_routes, "_live_reader", lambda req, tid: None)
            monkeypatch.setattr(emergence_routes, "_her_page_only", lambda req: None)

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # 1. Knock & approve atomically.
                k = await client.post(
                    "/api/orion/emergence/ask",
                    json={
                        "turn_id": "turn-pg-live",
                        "seed_ref": "turn:pg1",
                        "because": "check real Postgres locked door",
                        "max_hops": 2,
                        "pursuit_id": "pursuit_111111111111",
                    },
                )
                assert k.status_code == 200
                ask_id = k.json()["ask_id"]
                unlock_id = k.json()["unlock_id"]

                headers = {"X-Requested-With": CSRF_HEADER_VALUE}
                a = await client.post(f"/api/asks/{ask_id}/emergence-approve", headers=headers, json={})
                assert a.status_code == 200
                assert a.json()["unlock_id"] == unlock_id
                assert a.json()["sighting_count"] == 1
                assert a.json()["dropped_blind_count"] == 1
                assert a.json()["sighting_scan_truncated"] is False

                # Second approve on already-answered ask is refused (409), and UNIQUE (ask_id) holds in SQL.
                a2 = await client.post(f"/api/asks/{ask_id}/emergence-approve", headers=headers, json={})
                assert a2.status_code == 409
                async with pool.acquire() as conn:
                    with pytest.raises(asyncpg.UniqueViolationError):
                        await conn.execute(
                            "INSERT INTO emergence_unlock (unlock_id, ask_id, seed_ref, because, expires_at) "
                            "VALUES ('eun_000000000001', $1, 'turn:pg1', 'dup', now() + interval '1 hour')",
                            ask_id,
                        )

                # 2. Approved read returns sanitized snapshot + provenance.
                r = await client.get(f"/api/orion/emergence/unlocks/{unlock_id}?turn_id=turn-pg-live")
                assert r.status_code == 200
                snap = r.json()["unlock"]["sanitized_snapshot"]
                assert "dropped_blind_count" not in snap
                assert snap["redacted_sentence_count"] == 1
                assert snap["projector_run_id"] == "emg_pg_run_1"
                assert snap["window_days"] == 30 and snap["turn_window_days"] == 2
                assert snap["read_back_to"] == {"turns": "2026-12-27T00:00:00Z"}
                assert len(snap["matched_sightings"]) == 1
                assert "control arm" not in snap["matched_sightings"][0]["scaffolding_account"].lower()
                assert "curiosity_replica_plan" not in json.dumps(snap)

                # 3. Pursuit ending closes the unlock via real _expire_stale_rows SQL -> 410 unlock_closed.
                async with pool.acquire() as conn:
                    await conn.execute(
                        "UPDATE orion_pursuit SET state = 'finished' WHERE pursuit_id = $1",
                        "pursuit_111111111111",
                    )
                r_closed = await client.get(f"/api/orion/emergence/unlocks/{unlock_id}?turn_id=turn-pg-live")
                assert r_closed.status_code == 410
                assert r_closed.json()["detail"] == "unlock_closed"

                # 4. TTL expiry via real _expire_stale_rows SQL -> 410 unlock_expired.
                k_exp = await client.post(
                    "/api/orion/emergence/ask",
                    json={"turn_id": "turn-pg-live", "seed_ref": "turn:pg_ttl", "because": "test ttl"},
                )
                uid_exp = k_exp.json()["unlock_id"]
                await client.post(
                    f"/api/asks/{k_exp.json()['ask_id']}/emergence-approve", headers=headers, json={}
                )
                async with pool.acquire() as conn:
                    await conn.execute(
                        "UPDATE emergence_unlock SET expires_at = now() - interval '1 minute' WHERE unlock_id = $1",
                        uid_exp,
                    )
                r_exp = await client.get(f"/api/orion/emergence/unlocks/{uid_exp}?turn_id=turn-pg-live")
                assert r_exp.status_code == 410
                assert r_exp.json()["detail"] == "unlock_expired"

                # 5. Revoke immediately refuses reads -> 410 unlock_revoked.
                k_rev = await client.post(
                    "/api/orion/emergence/ask",
                    json={"turn_id": "turn-pg-live", "seed_ref": "turn:pg_rev", "because": "test revoke"},
                )
                uid_rev = k_rev.json()["unlock_id"]
                await client.post(
                    f"/api/asks/{k_rev.json()['ask_id']}/emergence-approve", headers=headers, json={}
                )
                rev = await client.post(
                    f"/api/emergence/unlocks/{uid_rev}/revoke",
                    headers=headers,
                    json={"reason": "done inspecting"},
                )
                assert rev.status_code == 200 and rev.json()["status"] == "revoked"
                r_rev = await client.get(f"/api/orion/emergence/unlocks/{uid_rev}?turn_id=turn-pg-live")
                assert r_rev.status_code == 410
                assert r_rev.json()["detail"] == "unlock_revoked"

                # 6. Scan truncation: with SIGHTING_SCAN_LIMIT=1 and 2 rows in emergence_sighting, flag is True.
                monkeypatch.setattr(emergence_routes, "SIGHTING_SCAN_LIMIT", 1)
                k_tr = await client.post(
                    "/api/orion/emergence/ask",
                    json={"turn_id": "turn-pg-live", "seed_ref": "turn:pg_trunc", "because": "test trunc"},
                )
                uid_tr = k_tr.json()["unlock_id"]
                a_tr = await client.post(
                    f"/api/asks/{k_tr.json()['ask_id']}/emergence-approve", headers=headers, json={}
                )
                assert a_tr.status_code == 200 and a_tr.json()["sighting_scan_truncated"] is True
                r_tr = await client.get(f"/api/orion/emergence/unlocks/{uid_tr}?turn_id=turn-pg-live")
                assert r_tr.status_code == 200
                snap_tr = r_tr.json()["unlock"]["sanitized_snapshot"]
                assert snap_tr["sighting_scan_truncated"] is True
                assert "1-row sighting cap" in snap_tr["note"]
        finally:
            await pool.close()
    finally:
        await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
        await admin.close()

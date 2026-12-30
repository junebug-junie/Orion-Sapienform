"""Real Postgres tests for Swing 2 emergence locked door.

Verifies against a real PostgreSQL instance (throwaway schema, dropped on teardown) using the
REAL route guards (_from_docker, live_turns.opened, turn_origin, _her_page_only, _require_hub_csrf):
  1. The three migrations (emergence_v1, emergence_unlock_v1 and the path_refs index) apply cleanly and
     idempotently (applied twice).
  2. Real ALLOW path: Docker IP (172.18.0.5) with live Hub chat turn & live Orion self-run can knock
     and read; host IP (127.0.0.1) with Hub CSRF header can approve, decline, and revoke; Docker IP
     is refused on Juniper routes and host IP is refused on Orion routes.
  3. Atomic knock -> approve + UNIQUE (ask_id) enforcement.
  4. Approved read returns sanitized snapshot with exact runs_used provenance (not mis-stamped by a
     newer unrelated partial run), redacted_sighting_count, and stripped dropped_blind_count.
  5. _expire_stale_rows real SQL transitions TTL-elapsed unlocks to 'expired' and pursuit-ended
     unlocks to 'closed'; GET /api/orion/emergence/unlocks/{id} refuses expired, closed, and
     revoked unlocks with 410 and zero snapshot data.
  6. Closed unlocks, declined knocks, and declined invitations appear in GET /api/orion/emergence/unlocks
     with closed_reason/status only (zero counts, zero prose).
  7. The unlock reads hop by hop: a small cap and a larger table cut nothing, and a hop that is itself over the
     cap says so, telling a cut of the direct matches from a cut further out.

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
    REPO / "services/orion-sql-db/manual_migration_emergence_sighting_path_refs_index.sql",
    REPO / "services/orion-sql-db/manual_migration_emergence_moment_hidden_v1.sql",
]


def _schema_local_sql(sql: str) -> str:
    """Strip explicit ``public.`` qualifiers so migrations run inside our isolated throwaway schema."""
    return sql.replace("public.", "")


def _with_client_ip(app: FastAPI, host: str) -> Any:
    async def _asgi(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            scope = dict(scope)
            scope["client"] = (host, 54321)
        await app(scope, receive, send)

    return _asgi


async def _setup_schema(conn: Any) -> None:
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
    for _ in range(2):
        for path in MIGRATIONS:
            await conn.execute(_schema_local_sql(path.read_text()))


async def test_locked_door_real_postgres_lifecycle_guards_closed_items_and_beyond_cap_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asyncpg = pytest.importorskip("asyncpg")
    from orion.hub import live_turns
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
                older = now - timedelta(hours=6)
                await conn.execute(
                    "INSERT INTO orion_pursuit (pursuit_id, state) VALUES ($1, 'waiting')",
                    "pursuit_111111111111",
                )
                # Older complete ('ok') run + newer 'partial' run to test exact runs_used provenance.
                await conn.execute(
                    "INSERT INTO emergence_projector_run "
                    "(run_id, window_days, turn_window_days, node_count, edge_count, designed_edge_count, "
                    " observed_edge_count, total_episodes, routine_zero_episodes, routine_zero_ratio, "
                    " sightings_by_invariant, elapsed_sec, status, read_back_to, stored_at) "
                    "VALUES "
                    "($1, 30, 2, 100, 80, 50, 30, 40, 39, 0.975, $2::jsonb, 1.2, 'ok', $3::jsonb, $4), "
                    "($5, 30, 2, 100, 80, 50, 30, 40, 39, 0.975, $2::jsonb, 1.3, 'partial', $3::jsonb, $6)",
                    "emg_pg_run_ok",
                    json.dumps({"unprompted_drilldown": 1}),
                    json.dumps({"turns": "2026-12-27T00:00:00Z"}),
                    older,
                    "emg_pg_run_partial",
                    now,
                )
                await conn.execute(
                    "INSERT INTO emergence_sighting "
                    "(sighting_id, run_id, invariant, domain_kind, seed_ref, surfaces, path_refs, observed_at, "
                    " scaffolding_account, surplus_summary, epistemic_verified, metrics, first_seen_at, last_seen_at) "
                    "VALUES "
                    "('ems_pg_old_seed', 'emg_pg_run_ok', 'unprompted_drilldown', 'cognitive', 'turn:pg_old_seed', "
                    " ARRAY['chat','want'], ARRAY['turn:pg_old_seed','want:pg_old_want'], $1, "
                    " 'designed envelope: TRIGGERED_BY(trigger:chat:old).', 'older seed beyond scan cap', true, "
                    " '{\"query_count\": 1}'::jsonb, $1, $1), "
                    "('ems_pg_good', 'emg_pg_run_ok', 'unprompted_drilldown', 'cognitive', 'turn:pg1', "
                    " ARRAY['chat','roam'], ARRAY['turn:pg1','table:body_roam_decision'], $2, "
                    " 'designed envelope: TRIGGERED_BY(trigger:chat:pg1). Assigned to the control arm.', "
                    " 'unprompted primary-source read turn:pg1 -> table:body_roam_decision', false, "
                    " '{\"query_count\": 2, \"holdback_flag\": true}'::jsonb, $2, $2), "
                    "('ems_pg_blind', 'emg_pg_run_partial', 'topology_divergence', 'cognitive', 'turn:pg1', "
                    " ARRAY['chat','replicant'], ARRAY['turn:pg1','curiosity_replica_plan:hidden'], $2, "
                    " 'none', 'blind link', NULL, '{}'::jsonb, $2, $2), "
                    # Another episode that read the same table as turn:pg1: hop 2, not turn:pg1's own.
                    "('ems_pg_neighbour', 'emg_pg_run_ok', 'unprompted_drilldown', 'cognitive', 'turn:pg_other', "
                    " ARRAY['chat','roam'], ARRAY['turn:pg_other','table:body_roam_decision'], $2, "
                    " 'designed envelope', 'other episode, same table', true, '{}'::jsonb, $2, $2), "
                    "('ems_pg_old_n1', 'emg_pg_run_ok', 'diachronic_reach', 'cognitive', 'want:pg_old_want', "
                    " ARRAY['want'], ARRAY['want:pg_old_want'], $2, 'none', 'n1', NULL, '{}'::jsonb, $2, $2), "
                    "('ems_pg_old_n2', 'emg_pg_run_ok', 'topology_divergence', 'cognitive', 'want:pg_old_want', "
                    " ARRAY['want'], ARRAY['want:pg_old_want'], $1, 'none', 'n2', NULL, '{}'::jsonb, $1, $1)",
                    older,
                    now,
                )

            app = FastAPI()
            app.state.memory_pg_pool = pool
            app.include_router(ask_routes.router)
            app.include_router(emergence_routes.router)

            async def _noop_pub(_ev: Any) -> bool:
                return True

            # Only bus publish is stubbed; ALL route guards (_from_docker, live_turns, _her_page_only, CSRF) run REAL.
            monkeypatch.setattr(ask_routes, "_publish_answered", _noop_pub)

            orion_transport = httpx.ASGITransport(app=_with_client_ip(app, "172.18.0.5"))
            juniper_transport = httpx.ASGITransport(app=_with_client_ip(app, "127.0.0.1"))
            headers = {"X-Requested-With": CSRF_HEADER_VALUE}

            async with (
                httpx.AsyncClient(transport=orion_transport, base_url="http://testserver") as orion_client,
                httpx.AsyncClient(transport=juniper_transport, base_url="http://testserver") as juniper_client,
            ):
                # 0. Real guard checks: Docker refused on Juniper routes; Host refused on Orion routes.
                assert (await orion_client.get("/api/emergence/moments")).status_code == 403
                assert (await juniper_client.get("/api/orion/emergence/unlocks?turn_id=turn-pg-live")).status_code == 403

                # 1. Real ALLOW path: live Hub chat turn from Docker IP knocks -> Host Juniper approves with CSRF.
                with live_turns.opened("turn-pg-live", browser_turn_outside_docker=True, origin="juniper"):
                    k = await orion_client.post(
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

                a = await juniper_client.post(f"/api/asks/{ask_id}/emergence-approve", headers=headers, json={})
                assert a.status_code == 200
                assert a.json()["unlock_id"] == unlock_id
                assert a.json()["sighting_count"] == 2
                assert a.json()["dropped_blind_count"] == 1
                assert a.json()["sighting_scan_truncated"] is False

                # Second approve refused (409) and UNIQUE (ask_id) holds in Postgres.
                assert (
                    await juniper_client.post(f"/api/asks/{ask_id}/emergence-approve", headers=headers, json={})
                ).status_code == 409
                async with pool.acquire() as conn:
                    with pytest.raises(asyncpg.UniqueViolationError):
                        await conn.execute(
                            "INSERT INTO emergence_unlock (unlock_id, ask_id, seed_ref, because, expires_at) "
                            "VALUES ('eun_000000000001', $1, 'turn:pg1', 'dup', now() + interval '1 hour')",
                            ask_id,
                        )

                # 2. Real ALLOW path from Orion's own self-run (origin='orion'): reads sanitized snapshot.
                with live_turns.opened("turn-pg-self", browser_turn_outside_docker=False, origin="orion"):
                    r = await orion_client.get(f"/api/orion/emergence/unlocks/{unlock_id}?turn_id=turn-pg-self")
                    assert r.status_code == 200
                    snap = r.json()["unlock"]["sanitized_snapshot"]
                    assert "dropped_blind_count" not in snap
                    assert snap["redacted_sighting_count"] == 1
                    assert snap["sighting_run_ids"] == ["emg_pg_run_ok"]
                    assert [ru["run_id"] for ru in snap["runs_used"]] == ["emg_pg_run_ok"]
                    assert "status=partial" not in snap["note"]
                    # The unlock is a neighbourhood, and says which part is this episode.
                    assert [(s["sighting_id"], s["hop"]) for s in snap["matched_sightings"]] == [
                        ("ems_pg_good", 1),
                        ("ems_pg_neighbour", 2),
                    ]
                    assert (snap["direct_count"], snap["matched_before_cap"]) == (1, 2)
                    assert "1 direct (name the seed) / 1 further out within 2 hop(s)" in snap["note"]
                    assert "control arm" not in snap["matched_sightings"][0]["scaffolding_account"].lower()
                    assert "curiosity_replica_plan" not in json.dumps(snap)

                    # 3. Pursuit ending closes the unlock via real _expire_stale_rows SQL -> 410 unlock_closed.
                    async with pool.acquire() as conn:
                        await conn.execute(
                            "UPDATE orion_pursuit SET state = 'finished' WHERE pursuit_id = $1",
                            "pursuit_111111111111",
                        )
                    r_closed = await orion_client.get(f"/api/orion/emergence/unlocks/{unlock_id}?turn_id=turn-pg-self")
                    assert r_closed.status_code == 410 and r_closed.json()["detail"] == "unlock_closed"

                    # 4. TTL expiry via real _expire_stale_rows SQL -> 410 unlock_expired.
                    k_exp = await orion_client.post(
                        "/api/orion/emergence/ask",
                        json={"turn_id": "turn-pg-self", "seed_ref": "turn:pg_ttl", "because": "test ttl"},
                    )
                    uid_exp = k_exp.json()["unlock_id"]
                    await juniper_client.post(
                        f"/api/asks/{k_exp.json()['ask_id']}/emergence-approve", headers=headers, json={}
                    )
                    async with pool.acquire() as conn:
                        await conn.execute(
                            "UPDATE emergence_unlock SET expires_at = now() - interval '1 minute' WHERE unlock_id = $1",
                            uid_exp,
                        )
                    r_exp = await orion_client.get(f"/api/orion/emergence/unlocks/{uid_exp}?turn_id=turn-pg-self")
                    assert r_exp.status_code == 410 and r_exp.json()["detail"] == "unlock_expired"

                    # 5. Revoke immediately refuses reads -> 410 unlock_revoked.
                    k_rev = await orion_client.post(
                        "/api/orion/emergence/ask",
                        json={"turn_id": "turn-pg-self", "seed_ref": "turn:pg_rev", "because": "test revoke"},
                    )
                    uid_rev = k_rev.json()["unlock_id"]
                    await juniper_client.post(
                        f"/api/asks/{k_rev.json()['ask_id']}/emergence-approve", headers=headers, json={}
                    )
                    rev = await juniper_client.post(
                        f"/api/emergence/unlocks/{uid_rev}/revoke",
                        headers=headers,
                        json={"reason": "done inspecting"},
                    )
                    assert rev.status_code == 200 and rev.json()["status"] == "revoked"
                    r_rev = await orion_client.get(f"/api/orion/emergence/unlocks/{uid_rev}?turn_id=turn-pg-self")
                    assert r_rev.status_code == 410 and r_rev.json()["detail"] == "unlock_revoked"

                    # 6. Declined knock and declined invitation show up in closed lists with reason/status only.
                    k_dec = await orion_client.post(
                        "/api/orion/emergence/ask",
                        json={"turn_id": "turn-pg-self", "seed_ref": "turn:pg_dec", "because": "test decline"},
                    )
                    dec_ask_id = k_dec.json()["ask_id"]
                    d_res = await juniper_client.post(
                        f"/api/asks/{dec_ask_id}/emergence-decline",
                        headers=headers,
                        json={"reason": "not right now"},
                    )
                    assert d_res.status_code == 200

                    inv_c = await juniper_client.post(
                        "/api/emergence/invitations",
                        headers=headers,
                        json={"seed_ref": "turn:pg_inv", "note": "private invitation prose"},
                    )
                    inv_id = inv_c.json()["invitation_id"]
                    assert (
                        await orion_client.post(
                            f"/api/orion/emergence/invitations/{inv_id}/decline",
                            json={"turn_id": "turn-pg-self"},
                        )
                    ).status_code == 200

                    listed = await orion_client.get("/api/orion/emergence/unlocks?turn_id=turn-pg-self")
                    assert listed.status_code == 200
                    ldata = listed.json()
                    closed_u_by_id = {u["unlock_id"]: u for u in ldata["closed_unlocks"]}
                    assert closed_u_by_id[unlock_id]["closed_reason"] == "pursuit_ended"
                    assert closed_u_by_id[uid_exp]["closed_reason"] == "ttl_elapsed"
                    assert closed_u_by_id[uid_rev]["closed_reason"] == "done inspecting"
                    for u in ldata["closed_unlocks"]:
                        assert "sighting_count" not in u and "sanitized_snapshot" not in u and "because" not in u
                    closed_k_by_id = {k_row["ask_id"]: k_row for k_row in ldata["closed_knocks"]}
                    assert closed_k_by_id[dec_ask_id]["closed_reason"] == "declined_by_juniper"
                    assert "not right now" not in json.dumps(closed_k_by_id[dec_ask_id])
                    closed_i_by_id = {i["invitation_id"]: i for i in ldata["closed_invitations"]}
                    assert closed_i_by_id[inv_id]["status"] == "declined"
                    assert "private invitation prose" not in json.dumps(closed_i_by_id[inv_id])

                    # 7. Each hop is read by ref, so the table's size cannot cut the reach; only one hop's own size can.
                    async def _unlock_with_cap(seed: str, cap: int) -> dict[str, Any]:
                        monkeypatch.setattr(emergence_routes, "SIGHTING_SCAN_LIMIT", cap)
                        k_cap = await orion_client.post(
                            "/api/orion/emergence/ask",
                            json={"turn_id": "turn-pg-self", "seed_ref": seed, "because": f"cap {cap}"},
                        )
                        a_cap = await juniper_client.post(
                            f"/api/asks/{k_cap.json()['ask_id']}/emergence-approve", headers=headers, json={}
                        )
                        assert a_cap.status_code == 200
                        r_cap = await orion_client.get(
                            f"/api/orion/emergence/unlocks/{k_cap.json()['unlock_id']}?turn_id=turn-pg-self"
                        )
                        assert r_cap.status_code == 200
                        return r_cap.json()["unlock"]["sanitized_snapshot"]

                    # 6 rows stored, cap 2, oldest seed: nothing is cut, at either hop.
                    whole = await _unlock_with_cap("turn:pg_old_seed", 2)
                    assert [s["sighting_id"] for s in whole["matched_sightings"]] == [
                        "ems_pg_old_seed", "ems_pg_old_n1", "ems_pg_old_n2",
                    ]
                    assert whole["sighting_scan_truncated"] is False and "sighting cap" not in whole["note"]
                    assert [ru["run_id"] for ru in whole["runs_used"]] == ["emg_pg_run_ok"]
                    assert "status=partial" not in whole["note"]

                    # Cap 1: the second hop is cut, the direct match is not.
                    far_cut = await _unlock_with_cap("turn:pg_old_seed", 1)
                    assert [s["hop"] for s in far_cut["matched_sightings"]] == [1, 2]
                    assert far_cut["sighting_scan_truncated"] is True and far_cut["seed_scan_truncated"] is False
                    assert "every direct seed match was read" in far_cut["note"]

                    # turn:pg1 has one visible and one blind direct row. Cap 1 must read as uncut: blind rows,
                    # which sort first here, neither take the slot nor set a flag Orion could read.
                    async with pool.acquire() as conn:
                        await conn.execute(
                            "UPDATE emergence_sighting SET observed_at = $1 WHERE sighting_id = 'ems_pg_blind'",
                            now + timedelta(minutes=1),
                        )
                        # A second one, so the blind rows alone fill the whole first read.
                        await conn.execute(
                            "INSERT INTO emergence_sighting (sighting_id, run_id, invariant, domain_kind, seed_ref, "
                            " surfaces, path_refs, observed_at, scaffolding_account, surplus_summary) "
                            "SELECT 'ems_pg_blind_2', run_id, invariant, domain_kind, seed_ref, surfaces, path_refs, "
                            " observed_at, scaffolding_account, surplus_summary "
                            "FROM emergence_sighting WHERE sighting_id = 'ems_pg_blind'"
                        )
                    beside_blind = await _unlock_with_cap("turn:pg1", 1)
                    assert [s["sighting_id"] for s in beside_blind["matched_sightings"]] == ["ems_pg_good", "ems_pg_neighbour"]
                    assert beside_blind["seed_scan_truncated"] is False
                    assert beside_blind["sighting_scan_truncated"] is False
                    assert "sighting cap" not in beside_blind["note"]

                    # Cap 1 on a seed with two direct rows: the direct matches themselves are cut, and it says so.
                    seed_cut = await _unlock_with_cap("want:pg_old_want", 1)
                    assert seed_cut["seed_scan_truncated"] is True
                    assert "older direct matches are missing" in seed_cut["note"]
        finally:
            await pool.close()
    finally:
        await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
        await admin.close()


async def test_the_moments_feed_and_hiding_on_real_postgres() -> None:
    """The page's own SQL, with every table it reads. Only the newest good run's rows are told. Words are made up."""
    asyncpg = pytest.importorskip("asyncpg")
    from scripts import emergence_moments, emergence_routes
    from scripts.rest_mode_routes import CSRF_HEADER_VALUE

    schema = "emergence_moments_pg_" + uuid4().hex[:10]
    admin = await asyncpg.connect(DSN)
    await admin.execute(f'CREATE SCHEMA "{schema}"')
    pool = await asyncpg.create_pool(DSN, min_size=1, max_size=2, server_settings={"search_path": schema})
    try:
        async with pool.acquire() as conn:
            await _setup_schema(conn)
            await conn.execute("""
                ALTER TABLE orion_pursuit ADD words text, ADD why text, ADD opened_turn_id text, ADD want_id text, ADD opened_at timestamptz;
                CREATE TABLE orion_pursuit_step (step_id text, pursuit_id text, turn_id text, kind text, words text, because text, expected text,
                    result text, refs text[], closed_as text, outcome text, at timestamptz);
                CREATE TABLE orion_pursuit_moment (moment_id text, pursuit_id text, turn_id text, verdict text, said_by text, because text,
                    self_started boolean, at timestamptz);
                CREATE TABLE orion_want_event (event_id text, want_id text, action text, words text, because text, status text, at timestamptz,
                    stored_at timestamptz, turn_corr text, supersedes_event_id text, also_supersedes text[], wait_for text, from_need text);
                CREATE TABLE reverie_question (question_id text, question text, why text, outcome jsonb, created_at timestamptz, outcome_at timestamptz);
                CREATE TABLE cockpit_turn_sighting (correlation_id text, seq int, stage text, ts timestamptz, raw jsonb);
                CREATE TABLE chat_history_log (id text, correlation_id text, reply_turn_id text, prompt text, response text, created_at timestamp);
                INSERT INTO emergence_projector_run (run_id, window_days, turn_window_days, node_count, edge_count, designed_edge_count,
                    observed_edge_count, total_episodes, routine_zero_episodes, routine_zero_ratio, status, stored_at)
                SELECT r, 30, 2, 1, 1, 1, 0, 1, 1, 1.0, s, now() - make_interval(hours => h)
                FROM (VALUES ('old', 'ok', 3), ('good', 'partial', 2), ('bad', 'error', 1)) v(r, s, h);
                INSERT INTO emergence_sighting (sighting_id, run_id, invariant, seed_ref, path_refs, observed_at, scaffolding_account, surplus_summary) VALUES
                    ('s1', 'good', 'diachronic_reach', 'pursuit:p', ARRAY['pursuit:p', 'pursuit_step:s'], now(), 'setup', 'found'),
                    ('s2', 'good', 'unprompted_drilldown', 'turn:look', ARRAY['turn:look', 'table:bird_log'], now(), 'setup', 'found'),
                    ('s3', 'good', 'self_modeling_cycle', 'curiosity_run:r', ARRAY['curiosity_run:r', 'reverie_question:q', 'curiosity_run:r'], now(), 'setup', 'found'),
                    ('gone', 'old', 'topology_divergence', 'orion_want:e', ARRAY['orion_want:e', 'chat_turn:c'], now(), 'setup', 'found');
                INSERT INTO orion_pursuit (pursuit_id, state, words, why, opened_turn_id, want_id, opened_at)
                    VALUES ('p', 'finished', 'make the bird list', 'to name them', 't1', 'w', now() - interval '3 days');
                INSERT INTO orion_pursuit_step (step_id, pursuit_id, turn_id, kind, words, refs, at) VALUES ('s', 'p', 't1', 'note', 'ten names', '{}', now());
                INSERT INTO orion_want_event (event_id, want_id, action, words, because, status, at, stored_at, turn_corr)
                    VALUES ('e', 'w', 'spoke', 'I want to name birds', 'they come by', 'active', now() - interval '4 days', now() - interval '4 days', 't0');
                INSERT INTO reverie_question VALUES ('q', 'Do birds rest?', 'I never see it', '{"continue_note": "At noon."}', now() - interval '5 hours', now());
                INSERT INTO cockpit_turn_sighting VALUES ('t0', 0, 'ingress', now(), '{"source": "endogenous_outreach"}'),
                    ('look', 0, 'ingress', now(), '{"source": "chat", "surface_context": {"surface": "hub_desktop"}}');
                INSERT INTO chat_history_log VALUES ('c1', 'look', NULL, 'How many birds?', 'Ten so far.', now() AT TIME ZONE 'UTC');
            """)
        app = FastAPI()
        app.state.memory_pg_pool = pool
        app.include_router(emergence_routes.router)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_with_client_ip(app, "127.0.0.1")), base_url="http://testserver") as client:
            feed = (await client.get("/api/emergence/moments")).json()
            told = {s["key"]: s for s in feed["stories"]}
            assert list(told) == ["pursuit:p", "question:q", "turn:look"] and feed["routine"] == []
            assert told["pursuit:p"]["title"] == "I want to name birds" and told["pursuit:p"]["prompted"]["key"] == "orion"
            assert told["turn:look"]["prompted"]["key"] == "juniper" and told["turn:look"]["trail"][-1]["words"] == "Ten so far."
            assert told["question:q"]["trail"][1]["words"] == "At noon."
            assert feed["run"]["run_id"] == "good" and feed["newest_failed"]["status"] == "error" and feed["hide_ready"] is True

            headers = {"X-Requested-With": CSRF_HEADER_VALUE}

            async def hidden() -> dict[str, bool]:
                return {s["key"]: s["hidden"] for s in (await client.get("/api/emergence/moments")).json()["stories"]}

            for _ in range(2):  # twice: hiding a hidden story is no error
                assert (await client.post("/api/emergence/moments/hide", headers=headers, json={"keys": ["pursuit:p"]})).status_code == 200
            assert await hidden() == {"pursuit:p": True, "question:q": False, "turn:look": False}
            await client.post("/api/emergence/moments/hide", headers=headers, json={"keys": ["pursuit:p"], "hidden": False})
            assert not any((await hidden()).values())
            await client.post("/api/emergence/moments/hide", headers=headers, json={"keys": ["pursuit:p"]})
            assert (await hidden())["pursuit:p"] is True
            # Every hide is kept: the press that changed nothing added no row, and hiding again did not touch the first time.
            kept = await admin.fetch(f'SELECT hidden_at, shown_again_at FROM "{schema}".emergence_moment_hidden WHERE story_key = \'pursuit:p\' ORDER BY hidden_at')
            assert len(kept) == 2 and kept[0]["hidden_at"] < kept[0]["shown_again_at"] < kept[1]["hidden_at"] and kept[1]["shown_again_at"] is None
            # Hidden earlier as the want alone: the story shows under the pursuit's name, and its feed says which names to clear.
            await client.post("/api/emergence/moments/hide", headers=headers, json={"keys": ["want:w"]})
            story = next(s for s in (await client.get("/api/emergence/moments")).json()["stories"] if s["key"] == "pursuit:p")
            assert story["hidden_as"] == ["pursuit:p", "want:w"]
            await client.post("/api/emergence/moments/hide", headers=headers, json={"keys": story["hidden_as"], "hidden": False})
            assert not any((await hidden()).values())
            # The table without Hub's grant: the page loads, and says it can not hide.
            role = "moments_nogrant_" + uuid4().hex[:8]
            await admin.execute(f'CREATE ROLE {role}; GRANT USAGE ON SCHEMA "{schema}" TO {role}; GRANT SELECT ON ALL TABLES IN SCHEMA "{schema}" TO {role}')
            try:
                async with pool.acquire() as conn:
                    assert await emergence_moments.hide_ready(conn) is True
                    async with conn.transaction():
                        await conn.execute(f"SET LOCAL ROLE {role}")
                        assert await emergence_moments.hide_ready(conn) is False
            finally:
                await admin.execute(f'DROP OWNED BY {role}; DROP ROLE {role}')
            assert await admin.fetchval(f'SELECT count(*) FROM "{schema}".emergence_sighting') == 4
    finally:
        await pool.close()
        await admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        await admin.close()

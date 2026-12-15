"""Body car Phase 4 (spec 2026-12-08 section 4.3) on real Postgres: the embodied_action / embodied_body_event reads run
their SQL against the real tables (the migration file), and only consequential, now-worthy rows stored inside the window
come back through their adapters.

Phase 6 (spec 2026-12-09 section 6.5, decision D4): with the v2 migration too, an admitted Orion move is read with its
why and felt even unwitnessed; an "admission:" refusal and a session_ended row are never read; a gate refusal is.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

TZ = "America/Denver"
MIGRATION = REPO_ROOT / "services/orion-sql-db/manual_migration_embodied_body_v1.sql"
MIGRATION_V2 = REPO_ROOT / "services/orion-sql-db/manual_migration_embodied_body_v2.sql"
LO = datetime(2026, 12, 8, 0, 0, tzinfo=timezone.utc)
HI = LO + timedelta(hours=12)


def with_db(fn, *, migrate: bool = True, v2: bool = False):
    from uuid import uuid4

    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    async def go():
        schema = "ts_embodied_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False, kwargs={
                    "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                    "options": f"-c search_path={schema}"}) as pool:
                if migrate:
                    async with pool.connection() as conn:
                        for path in (MIGRATION, MIGRATION_V2) if v2 else (MIGRATION,):
                            for stmt in re.sub(r"--[^\n]*", "", path.read_text()).split(";"):
                                if stmt.strip():
                                    await conn.execute(stmt, prepare=False)
                await fn(pool)
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
    asyncio.run(go())


async def seed(pool) -> None:
    t = LO + timedelta(hours=1)
    actions = [
        # (action_id, source, status, reason, motion_observed, witness_reason, stored_at)
        ("a-done", "attended_operator", "completed", "applied_output_ttl_elapsed", None, None, t),  # no witness: nothing
        ("a-fail", "attended_operator", "failed", "no_ack_from_uno", None, None, t),
        ("a-safety", "attended_operator", "stopped_by_safety", "uno reports estop", None, None, t),
        ("a-refused", "attended_operator", "rejected", "gate:link_not_ready", None, None, t),  # Juniper's: nothing
        ("o-refused", "orion", "rejected", "gate:link_not_ready", None, None, t),
        ("a-seen", "attended_operator", "completed", "applied_output_ttl_elapsed", True, "witnessed", t),
        ("a-open", "attended_operator", "applied", "uno_ack", None, None, t),  # not terminal
        ("a-late", "attended_operator", "failed", "no_ack_from_uno", None, None, HI + timedelta(minutes=1)),
    ]
    events = [
        ("pbs-lost", "link_lost", None, None, {}),
        ("pbs-back", "link_restored", None, None, {}),
        ("pbs-clean", "session_opened", None, None, {"session_open_fault": 0}),
        ("pbs-faulted", "session_opened", None, None, {"session_open_fault": 2, "fw": "v2"}),
        ("pbs-rc", "control_changed", "SAFE_IDLE", "RC_CONTROL", {}),
        ("pbs-idle", "control_changed", "RC_CONTROL", "SAFE_IDLE", {}),
        ("pbs-fault", "fault", "0x00", "0x04", {}),
    ]
    async with pool.connection() as conn:
        for aid, source, status, reason, motion, witness, stored in actions:
            await conn.execute(
                "INSERT INTO embodied_action (action_id, body_id, node, source, who, correlation_id, requested, applied,"
                " status, reason, motion_observed, witness_reason, started_at, ended_at, stored_at)"
                " VALUES (%s, 'hermes-car', 'hermes', %s, 'hermes', %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s, %s, %s)",
                (aid, source, f"corr-{aid}", json.dumps({"left": 40, "right": 40, "ttl_ms": 200}),
                 json.dumps({"left": 40, "right": 40}), status, reason, motion, witness,
                 t - timedelta(seconds=5), t - timedelta(seconds=4), stored))
        for eid, kind, frm, to, detail in events:
            await conn.execute(
                "INSERT INTO embodied_body_event (event_id, body_id, node, kind, from_value, to_value, detail,"
                " observed_at, stored_at) VALUES (%s, 'hermes-car', 'hermes', %s, %s, %s, %s::jsonb, %s, %s)",
                (eid, kind, frm, to, json.dumps(detail), t - timedelta(seconds=3), t))


def test_embodied_reads_return_only_consequential_rows_through_the_adapters():
    from app.temporal_self_sources import SourceReader

    async def scenario(pool):
        await seed(pool)
        _, events = await SourceReader(pool, TZ).read(LO, HI, ticks=False,
                                                      kinds=("embodied_action", "embodied_body_event"))
        ids = {e.event_id for e in events}
        assert ids == {"embodied_action:a-fail", "embodied_action:a-safety", "embodied_action:o-refused",
                       "embodied_action:a-seen", "embodied_body_event:pbs-lost", "embodied_body_event:pbs-back",
                       "embodied_body_event:pbs-faulted",
                       "embodied_body_event:pbs-rc", "embodied_body_event:pbs-fault"}
        seen = next(e for e in events if e.event_id == "embodied_action:a-seen")
        assert seen.label.startswith("drove 0.2 s at 40/40 — applied, motion witnessed (")  # who-clause last (PR #4797)

    with_db(scenario)


def test_without_the_migration_the_kinds_are_skipped_not_failed():
    from app.temporal_self_sources import SourceReader

    async def scenario(pool):
        _, events = await SourceReader(pool, TZ).read(LO, HI, ticks=False,
                                                      kinds=("embodied_action", "embodied_body_event"))
        assert events == []

    with_db(scenario, migrate=False)


async def _insert_action(pool, aid, *, status, started, ended, stored, motion=None, witness=None):
    async with pool.connection() as conn:
        await conn.execute(
            "INSERT INTO embodied_action (action_id, body_id, node, source, who, correlation_id, requested, applied,"
            " status, reason, motion_observed, witness_reason, started_at, ended_at, stored_at)"
            " VALUES (%s, 'hermes-car', 'hermes', 'attended_operator', 'hermes', %s, %s::jsonb, %s::jsonb, %s, 'r',"
            " %s, %s, %s, %s, %s)",
            (aid, f"corr-{aid}", json.dumps({"left": 40, "right": 40, "ttl_ms": 200}),
             json.dumps({"left": 40, "right": 40}), status, motion, witness, started, ended, stored))


async def _insert_event(pool, eid, *, observed, stored):
    async with pool.connection() as conn:
        await conn.execute(
            "INSERT INTO embodied_body_event (event_id, body_id, node, kind, detail, observed_at, stored_at)"
            " VALUES (%s, 'hermes-car', 'hermes', 'link_lost', '{}'::jsonb, %s, %s)", (eid, observed, stored))


def test_pi_clock_skew_hours_either_way_keeps_rows_in_their_stored_at_window():
    """Orion review 8 on PR #4763: both kinds are windowed on stored_at (Athena's clock) only. A Pi clock hours
    ahead or behind never moves a row out of the window it was stored in, and never into another one."""
    from app.temporal_self_sources import SourceReader

    async def scenario(pool):
        stored = LO + timedelta(hours=2)
        for tag, skew in (("ahead", timedelta(hours=5)), ("behind", -timedelta(hours=30))):
            await _insert_action(pool, f"a-{tag}", status="failed", started=stored + skew,
                                 ended=stored + skew + timedelta(seconds=1), stored=stored)
            await _insert_event(pool, f"pbs-{tag}", observed=stored + skew, stored=stored)
        reader = SourceReader(pool, TZ)
        kinds = ("embodied_action", "embodied_body_event")
        _, events = await reader.read(LO, HI, ticks=False, kinds=kinds)
        ids = {e.event_id for e in events}
        assert ids == {"embodied_action:a-ahead", "embodied_action:a-behind",
                       "embodied_body_event:pbs-ahead", "embodied_body_event:pbs-behind"}
        for e in events:
            assert e.occurred_at <= stored, "a Pi clock ahead is clamped to stored_at"
        # The neighbouring windows see none of them.
        for lo, hi in ((LO - timedelta(days=2), LO), (HI, HI + timedelta(days=2))):
            _, other = await reader.read(lo, hi, ticks=False, kinds=kinds)
            assert other == []

    with_db(scenario)


def test_a_witness_folded_in_later_emits_the_drive_in_the_later_window():
    """Orion review 2 on PR #4763: the completed row lands with no witness (nothing emitted); sql-writer folds the
    witness follow-up in later, which moves stored_at, and the next window emits the drive."""
    from app.temporal_self_sources import SourceReader

    async def scenario(pool):
        t = LO + timedelta(hours=1)
        await _insert_action(pool, "a-late-witness", status="completed", started=t, ended=t + timedelta(seconds=1),
                             stored=t + timedelta(seconds=2))
        reader = SourceReader(pool, TZ)
        kinds = ("embodied_action",)
        _, first = await reader.read(LO, LO + timedelta(hours=2), ticks=False, kinds=kinds)
        assert first == []
        async with pool.connection() as conn:
            await conn.execute("UPDATE embodied_action SET motion_observed = true, witness_reason = 'witnessed',"
                               " stored_at = %s WHERE action_id = 'a-late-witness'", (LO + timedelta(hours=3),))
        _, later = await reader.read(LO + timedelta(hours=2), HI, ticks=False, kinds=kinds)
        assert [e.event_id for e in later] == ["embodied_action:a-late-witness"]
        assert later[0].label.startswith("drove ")

    with_db(scenario)


# ------------------------------------------------------------------ Phase 6: Orion's own moves (decision D4)
WHY = "I want to see what is behind the lamp"


async def _insert_orion(pool, aid, *, status, reason, witness=None, source="orion", why=WHY, with_why=True):
    t = LO + timedelta(hours=1)
    cols = ("action_id, body_id, node, source, who, correlation_id, requested, applied, status, reason,"
            " witness_reason, started_at, ended_at, stored_at")
    vals = [aid, "hermes-car", "hermes", source, "orion" if source == "orion" else "juniper", f"corr-{aid}",
            json.dumps({"left": 40, "right": 40, "ttl_ms": 500}), json.dumps({"left": 40, "right": 40}), status,
            reason, witness, t - timedelta(seconds=5), t - timedelta(seconds=4), t]
    if with_why:
        cols += ", why, orion_session_id"
        vals += [why if source == "orion" else None, "session:juniper:abc"]
    marks = ", ".join("%s::jsonb" if i in (6, 7) else "%s" for i in range(len(vals)))
    async with pool.connection() as conn:
        await conn.execute(f"INSERT INTO embodied_action ({cols}) VALUES ({marks})", vals)


def test_d4_orion_moves_through_the_real_read():
    """Admitted unwitnessed Orion move: present, with why. Admission refusal: absent. Gate refusal: present.
    session_ended and an unwitnessed RC demonstration: absent."""
    from app.temporal_self_sources import QUERIES, SourceReader

    async def scenario(pool):
        await _insert_orion(pool, "orion-done", status="completed", reason="applied_output_ttl_elapsed",
                            witness="uncalibrated")
        await _insert_orion(pool, "orion-bare", status="completed", reason="applied_output_ttl_elapsed")
        await _insert_orion(pool, "orion-soon", status="rejected", reason="admission:too_soon")
        await _insert_orion(pool, "orion-stale", status="rejected", reason="admission:rc_proof_stale")
        await _insert_orion(pool, "orion-gate", status="rejected", reason="gate:rc_owns_motors")
        await _insert_orion(pool, "orion-open", status="accepted", reason="admitted")
        await _insert_orion(pool, "rc-session:juniper:abc-1", status="completed", reason="rc_demonstration",
                            source="rc", witness="late_pair")
        async with pool.connection() as conn:
            await conn.execute(
                "INSERT INTO embodied_body_event (event_id, body_id, node, kind, to_value, detail, observed_at,"
                " stored_at) VALUES ('pbs-end', 'hermes-car', 'hermes', 'session_ended', 'trouble:failed',"
                " %s::jsonb, %s, %s)",
                (json.dumps({"lease_id": "session:juniper:abc", "who": "juniper", "moves_used": 2, "moves_max": 10}),
                 LO + timedelta(hours=1), LO + timedelta(hours=1)))
            # The SQL itself leaves admission refusals out, before the adapter refuses them again.
            sql = next(q.sql for q in QUERIES if q.kind == "embodied_action")
            cur = await conn.execute(sql, {"lo": LO, "hi": HI})
            read = {r["action_id"] for r in await cur.fetchall()}
        assert read == {"orion-done", "orion-bare", "orion-gate", "rc-session:juniper:abc-1"}
        # session_ended is lease bookkeeping: the body-event read leaves it out too, before the adapter does.
        async with pool.connection() as conn:
            sql = next(q.sql for q in QUERIES if q.kind == "embodied_body_event")
            cur = await conn.execute(sql, {"lo": LO, "hi": HI})
            assert [r["event_id"] for r in await cur.fetchall()] == []
        _, events = await SourceReader(pool, TZ).read(LO, HI, ticks=False,
                                                      kinds=("embodied_action", "embodied_body_event"))
        by_id = {e.event_id: e for e in events}
        assert set(by_id) == {"embodied_action:orion-done", "embodied_action:orion-bare", "embodied_action:orion-gate"}
        done = by_id["embodied_action:orion-done"]
        assert done.label == ("I asked to move forward, low, 0.5 s: Uno applied it; motion not observed"
                              f" (uncalibrated) (why: {WHY})")
        assert done.payload["why"] == WHY and done.payload["motion_observed"] is None
        assert by_id["embodied_action:orion-gate"].verdict == "rejected"

    with_db(scenario, v2=True)


def test_a_database_without_v2_still_reads_orion_moves_with_no_why():
    """optional_column: with v1 only, why is read as NULL. The window does not fail; the label has no why-clause."""
    from app.temporal_self_sources import SourceReader

    async def scenario(pool):
        await _insert_orion(pool, "orion-done", status="completed", reason="applied_output_ttl_elapsed",
                            witness="uncalibrated", with_why=False)
        _, events = await SourceReader(pool, TZ).read(LO, HI, ticks=False, kinds=("embodied_action",))
        assert [e.event_id for e in events] == ["embodied_action:orion-done"]
        assert events[0].label == "I asked to move forward, low, 0.5 s: Uno applied it; motion not observed (uncalibrated)"
        assert "why" not in events[0].payload

    with_db(scenario)


def test_6f_an_orion_move_revised_by_an_uncalibrated_witness_keeps_uncalibrated_in_the_shown_label():
    """Acceptance check 6f and decision D4 on the real rail, not hand-built: the embodied_action row -> the
    chronicle's read -> the store -> the words the now shows.

    The move is stored completed with no witness yet, and is felt (D4). The witness follow-up lands
    (uncalibrated, issue #4744): sql-writer moves stored_at, the next window reads the row again, and the store
    revises the same event (payload.supersedes). The shown label is cut at NOW_LABEL_MAX with a 280-character
    why on it; it must still say "uncalibrated", and it must say "revised"."""
    sys.path.insert(0, str(SERVICE_ROOT / "evals"))
    import temporal_self_fixture_db as fdb

    from app.temporal_self_sources import SourceReader
    from app.temporal_self_store import INSERT_EVENT_SQL, event_row
    from orion.schemas.temporal_self import NOW_LABEL_MAX
    from orion.temporal_self.now import now_label

    why = ("I want to see what is behind the lamp, because the light changed twice this morning and I could not "
           "tell from the office camera whether something moved there or whether it was only the sun. " * 2)[:280]
    eid = "embodied_action:orion-m1"

    async def scenario(pool):
        async with pool.connection() as conn:
            await fdb.create_schema(conn)
        await _insert_orion(pool, "orion-m1", status="completed", reason="applied_output_ttl_elapsed", why=why)
        reader, mid = SourceReader(pool, TZ), LO + timedelta(hours=2)
        _, first = await reader.read(LO, mid, ticks=False, kinds=("embodied_action",))
        assert [e.event_id for e in first] == [eid], "D4: felt with motion_observed NULL and no witness at all"
        assert first[0].label.startswith(
            "I asked to move forward, low, 0.5 s: Uno applied it; motion not observed (why: ")
        async with pool.connection() as conn:
            await conn.execute(INSERT_EVENT_SQL, event_row(first[0]))
            await conn.execute("UPDATE embodied_action SET witness_reason = 'uncalibrated', stored_at = %s"
                               " WHERE action_id = 'orion-m1'", (LO + timedelta(hours=3),))
        _, again = await reader.read(mid, HI, ticks=False, kinds=("embodied_action",))
        assert [e.event_id for e in again] == [eid]
        async with pool.connection() as conn:
            await conn.execute(INSERT_EVENT_SQL, event_row(again[0]))
            cur = await conn.execute("SELECT label, verdict, payload_json FROM temporal_self_event"
                                     " WHERE event_id = %s", (eid,))
            row = await cur.fetchone()
        payload = row["payload_json"]
        assert (payload["witness_reason"], payload["motion_observed"]) == ("uncalibrated", None)
        assert [s["witness_reason"] for s in payload["supersedes"]] == [None], "one revision; the old words are kept"
        assert payload["why"] == " ".join(why.split()), "the whole reason stays in the payload when the label cuts it"
        shown = now_label("embodied_action", row["label"], row["verdict"], payload)
        assert shown.startswith("revised: embodied action: I asked to move forward, low, 0.5 s: Uno applied it; "
                                "motion not observed (uncalibrated) (why: I want to see")
        assert len(shown) == NOW_LABEL_MAX and shown.endswith("…"), "the cut happened, and took only the reason"

    with_db(scenario, v2=True)

"""The consult belief SQL against a real Postgres (take -> offers counted -> stamp | release).

Runs on a TEMP ``orion_consult`` table built from the real migrations, inside a transaction that is
rolled back. Set ``ORION_TEST_PG_URI`` to a throwaway Postgres (CI: ``orion-hub-consult-pg``);
skipped when unset (never connects to the live database, issue #5308)."""

from __future__ import annotations

import os
import pathlib

import pytest
import pytest_asyncio

from orion.consult.beliefs import MAX_BELIEF_OFFERS
from scripts import consult_loop as cl

asyncpg = pytest.importorskip("asyncpg")

SQL = pathlib.Path(__file__).resolve().parents[3] / "services/orion-sql-db"
MIGRATION = SQL / "manual_migration_orion_consult_belief_v1.sql"


@pytest_asyncio.fixture
async def conn():
    dsn = os.environ.get("ORION_TEST_PG_URI", "").strip()
    if not dsn:
        pytest.skip("ORION_TEST_PG_URI not set")
    if "55432" in dsn:
        pytest.fail("refusing to run consult belief SQL test against live port 55432")
    try:
        c = await asyncpg.connect(dsn, timeout=3)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no test Postgres: {exc}")
    tx = c.transaction()
    await tx.start()
    try:
        # The pre-belief shape (v1 columns) from the real migration, then belief + ticket on top.
        v1 = (SQL / "manual_migration_orion_consult_v1.sql").read_text()
        await c.execute(v1.replace("CREATE TABLE IF NOT EXISTS", "CREATE TEMP TABLE"))
        # CONCURRENTLY cannot run inside the transaction this test rolls back.
        await c.execute(MIGRATION.read_text().replace("INDEX CONCURRENTLY", "INDEX"))
        await c.execute((SQL / "manual_migration_orion_consult_ticket_v1.sql").read_text())
        for cid, status, decision in (("c1", "answered", None), ("c2", "brief_sent", "yes"),
                                      ("c3", "brief_sent", None), ("c4", "failed", None)):
            await c.execute(
                "INSERT INTO orion_consult (consult_id, source_kind, source_ref, question, status, ending, decision, "
                "turns, claude_cost_usd, claude_resends, created_at, updated_at) "
                "VALUES ($1, 'curiosity_run', $1, 'q', $2, $3, $4, 0, 0, 0, now(), now())",
                cid, status, "answered" if status == "answered" else "agreed_proposal", decision,
            )
        yield c
    finally:
        await tx.rollback()
        await c.close()


async def _ids(rows):
    return sorted(r["consult_id"] for r in rows)


@pytest.mark.asyncio
async def test_take_counts_offers_and_stops_after_the_cap(conn):
    for n in range(1, MAX_BELIEF_OFFERS + 1):
        taken = await cl.take_outcomes(conn, run_id=f"r{n}")
        assert await _ids(taken) == ["c1", "c2"], "answered + decided only"
        assert {r["belief_offers"] for r in taken} == {n}
        assert await _ids(await cl.outcomes_offered_to(conn, f"r{n}")) == ["c1", "c2"]
        await cl.release_outcomes(conn, f"r{n}", consult_ids=["c1", "c2"], refund=False)
    assert await cl.take_outcomes(conn, run_id="r9") == [], "offered the cap: Hub stops asking"


@pytest.mark.asyncio
async def test_a_stamped_outcome_is_never_offered_again_and_a_refund_does_not_count(conn):
    await cl.take_outcomes(conn, run_id="r1")
    await cl.stamp_belief(conn, "c1", run_id="r1", finding_id="consult:c1:answer", prior_ids=["p1", "p2"])
    await cl.release_outcomes(conn, "r1", refund=True)  # c2: the run never reached its turn
    row1 = await cl.get(conn, "c1")
    assert row1["belief_finding_id"] == "consult:c1:answer" and list(row1["belief_prior_ids"]) == ["p1", "p2"]
    assert row1["belief_recorded_run_id"] == "r1" and row1["belief_recorded_at"] is not None
    assert row1["orion_told_run_id"] == "r1", "a recorded outcome keeps its claim"
    row2 = await cl.get(conn, "c2")
    assert row2["orion_told_run_id"] is None and row2["belief_offers"] == 0
    assert await cl.outcomes_offered_to(conn, "r1") == []
    assert await _ids(await cl.take_outcomes(conn, run_id="r2")) == ["c2"]


@pytest.mark.asyncio
async def test_an_outcome_shown_before_offers_were_counted_is_offered_again(conn):
    await conn.execute("UPDATE orion_consult SET orion_told_run_id = 'old-run', orion_told_at = now() WHERE consult_id = 'c1'")
    taken = await cl.take_outcomes(conn, run_id="r1")
    assert await _ids(taken) == ["c1", "c2"] and {r["belief_offers"] for r in taken} == {1}


@pytest.mark.asyncio
async def test_a_claim_no_run_settled_is_taken_again_after_the_stale_age(conn):
    from orion.consult.beliefs import STALE_CLAIM_SEC

    await cl.take_outcomes(conn, run_id="r-dead")  # the run dies on a path with no stamp or release
    assert await cl.take_outcomes(conn, run_id="r2") == [], "a fresh claim is not taken twice"
    await conn.execute("UPDATE orion_consult SET orion_told_at = now() - make_interval(secs => $1)",
                       float(STALE_CLAIM_SEC + 60))
    taken = await cl.take_outcomes(conn, run_id="r3")
    assert await _ids(taken) == ["c1", "c2"] and {r["belief_offers"] for r in taken} == {2}

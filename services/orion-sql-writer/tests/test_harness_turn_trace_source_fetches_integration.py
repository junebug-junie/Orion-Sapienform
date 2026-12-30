"""Issue #4506 round-trip: per-invocation source_fetches land in harness_turn_trace.

Real Postgres, opt-in like the other DB tests (ORION_SQL_WRITER_TEST_DATABASE_URI).
The table lives in a throwaway schema. Path under test: a real stored Bash step
-> ReadingReceiptTracker -> HarnessRunV1.model_dump(mode="json") (what the
governor publishes) -> upsert_harness_turn_trace (what sql-writer runs) -> jsonb.
"""
from __future__ import annotations

# Example text: the pet names in this file are made up.
import json
import os
import uuid
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.db import Base
from app.harness_turn_trace_persist import upsert_harness_turn_trace
from app.models.harness_turn_trace import HarnessTurnTraceSQL
from orion.harness.reading_receipts import ReadingReceiptTracker
from orion.schemas.harness_finalize import HarnessRunV1

pytestmark = pytest.mark.integration

FIXTURE = (Path(__file__).resolve().parents[3]
           / "orion/harness/tests/fixtures/source_fetches_real_steps_4506.jsonl")


@pytest.fixture
def session():
    uri = os.environ.get("ORION_SQL_WRITER_TEST_DATABASE_URI")
    if not uri:
        pytest.skip("ORION_SQL_WRITER_TEST_DATABASE_URI not set")
    schema = f"htt_test_{uuid.uuid4().hex[:10]}"
    admin = create_engine(uri)
    with admin.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
    engine = create_engine(uri, connect_args={"options": f"-csearch_path={schema}"})
    Base.metadata.create_all(bind=engine, tables=[HarnessTurnTraceSQL.__table__])
    sess = sessionmaker(bind=engine)()
    try:
        yield sess
    finally:
        sess.rollback()
        sess.close()
        engine.dispose()
        with admin.begin() as conn:
            conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        admin.dispose()


def _fetches(case: str):
    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["case"] == case:
            tracker.observe(row["step"])
    return tracker.source_fetches()


def test_invocation_fields_round_trip_into_run_artifact(session):
    corr = f"c-4506-{uuid.uuid4().hex[:8]}"
    run = HarnessRunV1(
        correlation_id=corr, final_text="ok", finalize_ran=True, step_count=2,
        compliance_verdict="completed", grounding_status="grounded",
        source_fetches=_fetches("derived_mixed_fail_ok") + _fetches("multi_psql_809d4803"),
    )
    assert upsert_harness_turn_trace(session, run.model_dump(mode="json"))

    rows = session.execute(text(
        "SELECT e->>'kind' AS kind, e->>'tool_use_id' AS tid, (e->>'invocation_index')::int AS idx, "
        "(e->>'content_chars')::int AS chars, e->>'url' AS url "
        "FROM harness_turn_trace h, jsonb_array_elements(h.run_artifact->'source_fetches') e "
        "WHERE h.correlation_id = :c ORDER BY tid, idx"), {"c": corr}).mappings().all()
    got = [(r["kind"], r["tid"], r["idx"]) for r in rows]
    assert got == [
        ("self_model", "call_a513828021fd48fdb6750ad0", 0),
        ("self_model", "call_a513828021fd48fdb6750ad0", 1),
        ("self_model", "call_a513828021fd48fdb6750ad0", 2),
        ("self_model", "call_a513828021fd48fdb6750ad0", 3),
        ("dig", "call_derived_mixed_fail_ok", 0),
        ("dig", "call_derived_mixed_fail_ok", 1),
    ]
    assert all(r["chars"] == 0 for r in rows)
    assert rows[4]["url"] == "python -P -m orion.dig know-typo ruperto"

    # The post-deploy proof query, run against the stored row.
    proof = session.execute(text(
        "SELECT count(*) AS n, count(DISTINCT e->>'tool_use_id') AS tool_uses, "
        "count(*) FILTER (WHERE e ? 'invocation_index') AS keyed, "
        "count(*) FILTER (WHERE (e->>'invocation_index')::int > 0) AS extra "
        "FROM harness_turn_trace h, jsonb_array_elements(h.run_artifact->'source_fetches') e "
        "WHERE h.correlation_id = :c AND e->>'kind' IN ('dig','self_model')"), {"c": corr}).mappings().one()
    assert proof["tool_uses"] > 0 and proof["keyed"] == proof["n"] and proof["extra"] > 0

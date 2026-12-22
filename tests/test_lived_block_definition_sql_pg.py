"""The lived block check's definition count against a REAL Postgres (issue #5600): the JSON path must
find the status at any depth. Runs only when ``ORION_TEST_PG_URI`` names a throwaway database."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

PG = os.getenv("ORION_TEST_PG_URI", "")
_PATH = Path(__file__).resolve().parent.parent / "scripts" / "check_lived_block_health.py"


@pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
def test_definition_sql_reads_the_status_at_any_depth() -> None:
    import sqlalchemy as sa

    from orion.schemas.self_sense import DEFINITION_NOT_RECORDED

    spec = importlib.util.spec_from_file_location("check_lived_block_health", _PATH)
    health = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(health)

    definition = {"version": 149, "entry_id": "self-definition:x"}
    raws = [
        {"capsule": {"provenance": {"self_definition": definition}}},
        {"a": {"b": [{"provenance": {"self_definition_status": "read_failed",
                                     "self_definition_read_error": "unreachable"}}]}},
        {"provenance": {"self_definition": definition, "self_definition_status": "old"}},
        {"provenance": {}},
        {"disposition": "stance_timeout"},
        {"disposition": "proceed"},
        {"provenance": {"self_definition": definition}, "echo": {"provenance": {"self_definition_status": "old"}}},
    ]
    engine = sa.create_engine(PG)
    try:
        with engine.connect() as conn:
            # The live column is UTC with no zone. A session in another zone must count the same turns.
            conn.execute(sa.text("SET TIME ZONE 'America/Denver'"))
            conn.execute(sa.text(
                "CREATE TEMP TABLE cockpit_turn_sighting (correlation_id text, stage text, "
                "created_at timestamp DEFAULT (now() AT TIME ZONE 'utc'), raw jsonb)"))
            conn.execute(sa.text("CREATE TEMP TABLE self_sense_eval_log (correlation_id text, answer_source text, notes text)"))
            for i, raw in enumerate(raws):
                conn.execute(sa.text("INSERT INTO cockpit_turn_sighting (correlation_id, stage, raw) VALUES "
                                     "(:c, 'stance_decision', CAST(:r AS jsonb))"), {"c": f"t{i}", "r": json.dumps(raw)})
            # Turns 0 and 1 were answered, and turn 0's entry was lost on the way to its row. Turn 2 was
            # asked and never answered. Turn 1 has no notes: a NULL must not read as lost.
            conn.execute(sa.text("INSERT INTO self_sense_eval_log VALUES ('t0', 'http', :lost), ('t1', 'http', NULL), "
                                 "('t2', 'none', :lost)"),
                         {"lost": f"motor_steps=9; self_definition_status={DEFINITION_NOT_RECORDED}; x"})
            conn.execute(sa.text("INSERT INTO cockpit_turn_sighting (stage, raw) VALUES ('other', '{}')"))
            # From before the stamp shipped: a capsule and no entry, which says nothing about its read.
            conn.execute(sa.text("INSERT INTO cockpit_turn_sighting (correlation_id, stage, created_at, raw) VALUES "
                                 "('old', 'stance_decision', '2026-12-18 12:00', CAST(:r AS jsonb))"),
                         {"r": json.dumps({"provenance": {}, "disposition": "proceed"})})
            rows = [tuple(r) for r in conn.execute(sa.text(health.DEFINITION_SQL), {"hours": 24 * 3650})]
    finally:
        engine.dispose()
    assert health.tally_definition(rows) == {
        "turns": 7, "with_definition": 3, "degraded": 1, "unexplained": 2, "no_capsule": 2, "ambiguous": 1,
        "answered": {"turns": 2, "with_definition": 1, "degraded": 1, "unexplained": 0, "not_recorded": 1}, "statuses": {"old": 2, "read_failed": 1},
        "read_errors": {"unreachable": 1}, "pass": False}

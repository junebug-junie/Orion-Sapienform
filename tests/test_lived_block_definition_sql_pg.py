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
    ]
    engine = sa.create_engine(PG)
    try:
        with engine.connect() as conn:
            conn.execute(sa.text(
                "CREATE TEMP TABLE cockpit_turn_sighting (stage text, created_at timestamptz DEFAULT now(), raw jsonb)"))
            for raw in raws:
                conn.execute(sa.text("INSERT INTO cockpit_turn_sighting (stage, raw) VALUES "
                                     "('stance_decision', CAST(:r AS jsonb))"), {"r": json.dumps(raw)})
            conn.execute(sa.text("INSERT INTO cockpit_turn_sighting (stage, raw) VALUES ('other', '{}')"))
            rows = [(bool(r[0]), r[1], r[2]) for r in conn.execute(sa.text(health.DEFINITION_SQL), {"hours": 24})]
    finally:
        engine.dispose()
    assert health.tally_definition(rows) == {
        "turns": 4, "with_definition": 2, "degraded": 1, "statuses": {"old": 1, "read_failed": 1},
        "read_errors": {"unreachable": 1}, "pass": False}

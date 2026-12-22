"""Shape pin for scripts/sql/2026-12-16_grant_orion_readonly_mind_run_phase.sql (issue #5281): no claim or message text."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SQL = (REPO / "scripts/sql/2026-12-16_grant_orion_readonly_mind_run_phase.sql").read_text()
BODY = "\n".join(line.split("--", 1)[0] for line in SQL.splitlines())


def test_only_the_view_is_granted_and_the_table_stays_closed() -> None:
    assert re.findall(r"GRANT SELECT ON (\S+) TO orion_readonly;", BODY) == ["orion_scope.mind_run_phase"]
    assert "REVOKE ALL ON public.mind_runs FROM orion_readonly;" in BODY


def test_the_view_shows_only_the_named_fields() -> None:
    select = BODY.split("CREATE OR REPLACE VIEW", 1)[1].split("FROM public.mind_runs", 1)[0]
    assert set(re.findall(r"p->>'(\w+)'", select)) == {
        "phase_name", "route", "model", "status", "error", "skip_reason", "elapsed_ms", "raw_claim_count",
        "retained_claim_count", "filtered_claim_count", "normalized_from_wrapped_root", "authorized_for_stance_use"}
    assert set(re.findall(r"\br\.(\w+)", select)) == {
        "mind_run_id", "correlation_id", "session_id", "created_at_utc", "trigger", "ok", "error_code", "result_jsonb"}
    assert re.findall(r"result_jsonb\s*(\S+ '[^']+')", select) == [
        "#>> '{timing_ms_by_phase,slot_wait_ms}'", "#>> '{timing_ms_by_phase,caller_waited_ms}'"]
    assert "*" not in select


def test_a_run_with_no_steps_still_has_a_row() -> None:
    """Issue #5295: a run whose caller gave up is stored with no step list. The view's own query must show it."""
    uri = os.environ.get("BLIND_ARM_GUARD_TEST_POSTGRES_URI")
    if not uri:
        if os.environ.get("GITHUB_WORKFLOW") == "orion_readonly blind-arm guard":
            pytest.fail("the workflow lost BLIND_ARM_GUARD_TEST_POSTGRES_URI")
        pytest.skip("no throwaway Postgres")
    import psycopg2

    query = re.search(r"mind_run_phase AS\s+(SELECT.*?);", BODY, re.S).group(1).replace("public.mind_runs", "pg_temp.mind_runs")
    steps = [{"phase_name": "semantic", "status": "ok"}, {"phase_name": "stance", "status": "ok"}]
    rows = [("done", True, None, {"brief": {"machine_contract": {"mind.phase_telemetry": steps}},
                                  "timing_ms_by_phase": {"slot_wait_ms": 12.5}}),
            ("gave_up", False, "mind_http_timeout", {"brief": {"machine_contract": {}},
                                                     "timing_ms_by_phase": {"caller_waited_ms": 210004.0}})]
    with psycopg2.connect(uri) as conn, conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE mind_runs (mind_run_id text, correlation_id text, session_id text, "
                    "created_at_utc timestamptz, trigger text, ok boolean, error_code text, result_jsonb jsonb)")
        for run_id, ok, code, result in rows:
            cur.execute("INSERT INTO pg_temp.mind_runs VALUES (%s, 'c', 's', now(), 'user_turn', %s, %s, %s::jsonb)",
                        (run_id, ok, code, json.dumps(result)))
        cur.execute(f"SELECT mind_run_id, ok, error_code, phase_name, slot_wait_ms, caller_waited_ms FROM ({query}) v ORDER BY 1, 4")
        assert cur.fetchall() == [("done", True, None, "semantic", 12.5, None), ("done", True, None, "stance", 12.5, None),
                                  ("gave_up", False, "mind_http_timeout", None, None, 210004.0)]

"""Shape pin for scripts/sql/2026-12-16_grant_orion_readonly_mind_run_phase.sql (issue #5281): no claim or message text."""
from __future__ import annotations

import re
from pathlib import Path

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
    assert re.findall(r"result_jsonb\s*(\S+ '[^']+')", select) == ["#>> '{timing_ms_by_phase,slot_wait_ms}'"]
    assert "*" not in select

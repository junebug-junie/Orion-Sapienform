"""Shape pins for scripts/sql/2026-12-06_grant_orion_readonly_thought_decision_citations.sql (issue #4318).

Narrow view: id, correlation_id, created_at, day_citations (without uncited_examples). No stance prose.
"""
from __future__ import annotations

import re
from pathlib import Path

SQL = (
    Path(__file__).resolve().parents[1]
    / "scripts/sql/2026-12-06_grant_orion_readonly_thought_decision_citations.sql"
).read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--"))


def _view_select() -> str:
    m = re.search(
        r"CREATE OR REPLACE VIEW orion_scope\.thought_decision AS\s+(SELECT .+?)\s+FROM public\.thought_decision;",
        BODY,
        re.S,
    )
    assert m, "view orion_scope.thought_decision not found"
    return m.group(1)


def test_view_is_narrow_and_strips_uncited_examples():
    select = _view_select()
    assert "uncited_examples" in select  # subtracted in the CASE
    assert "day_citations - 'uncited_examples'" in select
    assert "jsonb_typeof" in select  # scalars must not break the view (Orion r1 Q10)
    for banned in ("imperative", "tone", "disposition", "self_prediction", "stance_harness_slice",
                   "model_id", "producer", "llm_profile", "session_id", "event_id"):
        assert banned not in select, banned
    assert "*" not in select
    for needed in ("id", "correlation_id", "created_at", "day_citations"):
        assert needed in select


def test_the_table_itself_is_never_granted():
    assert not re.search(r"GRANT\s+SELECT\s+ON\s+(public\.)?thought_decision\b", BODY)
    assert "REVOKE ALL ON public.thought_decision FROM orion_readonly;" in BODY
    assert "GRANT SELECT ON orion_scope.thought_decision TO orion_readonly;" in BODY


def test_whole_file_is_one_transaction():
    assert BODY.strip().startswith("BEGIN;") and BODY.strip().endswith("COMMIT;")

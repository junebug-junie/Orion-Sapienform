"""Shape pins for scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql."""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SQL = (REPO / "scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql").read_text()
BODY = "\n".join(line.split("--", 1)[0] for line in SQL.splitlines())


def test_wrapped_in_single_transaction() -> None:
    assert BODY.strip().startswith("BEGIN;")
    assert BODY.strip().endswith("COMMIT;")


def test_creates_named_column_view_in_orion_scope_and_grants_select_only() -> None:
    assert "CREATE OR REPLACE VIEW orion_scope.orion_day_correction AS" in BODY
    assert not re.search(r"SELECT\s+\*", BODY, re.I), "view must list explicit columns, never SELECT *"
    for col in (
        "correction_id",
        "letter_date",
        "ref",
        "claim",
        "correction",
        "evidence",
        "prior_ids",
        "chat_correlation_id",
        "created_at",
    ):
        assert col in BODY
    assert "REVOKE ALL ON public.orion_day_correction FROM orion_readonly;" in BODY
    assert "GRANT SELECT ON orion_scope.orion_day_correction TO orion_readonly;" in BODY
    assert not re.search(r"GRANT\s+(ALL|INSERT|UPDATE|DELETE|TRUNCATE)", BODY, re.I)

"""Shape pins for scripts/sql/2026-12-09_grant_orion_readonly_embodied_witness_reason_counts.sql (body car Phase 6,
spec 2026-12-09-body-car-phase6-command-mode-spec.md section 6.4 and acceptance check 8).

The file makes the view embodied_witness_reason_counts (day, source, witness_reason, n) and gives Orion's read role
SELECT on it. The view is a SELECT, so it cannot ride the auto-applied migration; this test pins that split, that the
view holds counts and code words only, and that the role gets nothing but SELECT. The view runs on real Postgres in
services/orion-sql-writer/tests/test_body_traverse_act_integration.py.
"""
from __future__ import annotations

import re
from pathlib import Path

from orion import sql_migration_drift as drift

ROOT = Path(__file__).resolve().parents[1]
NAME = "2026-12-09_grant_orion_readonly_embodied_witness_reason_counts.sql"
SQL = (ROOT / "scripts/sql" / NAME).read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--")).strip()
STATEMENTS = [" ".join(s.split()) for s in BODY.split(";") if s.strip()]
MIGRATION_V2 = (ROOT / "services/orion-sql-db/manual_migration_embodied_body_v2.sql").read_text()
VIEW = "public.embodied_witness_reason_counts"


def test_one_transaction_one_view_one_select_grant():
    assert [s.split(" AS ")[0] for s in STATEMENTS] == [
        "BEGIN", f"CREATE OR REPLACE VIEW {VIEW}", f"GRANT SELECT ON {VIEW} TO orion_readonly", "COMMIT"]


def test_the_view_is_counts_by_day_source_and_witness_reason_only():
    select = STATEMENTS[1].split(" AS ", 1)[1]
    cols = re.findall(r" AS (\w+)", select)
    assert cols == ["day", "source", "witness_reason", "n"]
    assert "count(*) AS n" in select and select.endswith("FROM public.embodied_action GROUP BY 1, 2, 3")
    # Athena's clock, like every other reader of the table; a NULL reason is counted, not dropped.
    assert "(stored_at AT TIME ZONE 'UTC')::date AS day" in select
    assert "COALESCE(witness_reason, 'none') AS witness_reason" in select
    # Counts and code words only: Orion's why, the operator name, the trace and the label are not in it.
    for private in ("why", "who", "applied_trace", "human_label", "label_by", "correlation_id", "evidence_refs"):
        assert not re.search(rf"\b{private}\b", select), private


def test_no_write_or_wider_privilege():
    for word in ("INSERT", "UPDATE", "DELETE", "TRUNCATE", "ALL", "REVOKE", "ALTER", "DROP"):
        assert not re.search(rf"\b{word}\b", BODY), word
    assert BODY.count("GRANT") == 1


def test_the_view_and_grant_stay_out_of_the_auto_applied_migration():
    """A view is a SELECT; neither SELECT nor GRANT is on the post-pull allowlist. One such statement in the
    migration would refuse the whole file and hold every later migration."""
    assert drift.auto_apply_refusals(MIGRATION_V2, {"embodied_action"}) == []
    assert drift.auto_apply_refusals(SQL), "this file must never be read as auto-applicable"
    body_v2 = re.sub(r"--[^\n]*", "", MIGRATION_V2).lower()
    assert "view" not in body_v2 and "grant" not in body_v2
    assert NAME in MIGRATION_V2, "the migration header points at this file"
    assert not (ROOT / "services/orion-sql-db" / NAME).exists()


def test_file_carries_the_apply_undo_and_verify_commands():
    apply = [ln for ln in SQL.splitlines() if "docker exec" in ln]
    assert len(apply) == 1, "one line, so it can be pasted"
    assert apply[0].strip() == ("--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney "
                                f"-v ON_ERROR_STOP=1 < scripts/sql/{NAME}")
    assert "manual_migration_embodied_body_v2.sql" in SQL and "AFTER" in SQL
    assert "-- Undo:" in SQL and f"REVOKE SELECT ON {VIEW} FROM orion_readonly;" in SQL
    assert "-- Verify (expect t, f):" in SQL
    assert f"has_table_privilege('orion_readonly', '{VIEW}', 'SELECT')" in SQL
    assert f"has_table_privilege('orion_readonly', '{VIEW}', 'INSERT')" in SQL

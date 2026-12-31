"""Shape pins for scripts/sql/2026-12-11_grant_orion_readonly_bus_fallback_meta.sql (issue #4954).

The file makes bus_fallback_log_meta (kind, error, created_at_ts, correlation_id) and gives Orion's
read role SELECT on that view and on bus_fallback_alert_state. The stored error pastes the refused
message body after input_value=, [SQL:], [parameters:], LINE, or DETAIL. The view cuts there.
payload is never granted. A new column on either model fails this test until someone reads it.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

from orion import sql_migration_drift as drift

ROOT = Path(__file__).resolve().parents[1]
NAME = "2026-12-11_grant_orion_readonly_bus_fallback_meta.sql"
SQL = (ROOT / "scripts/sql" / NAME).read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--")).strip()
STATEMENTS = [" ".join(s.split()) for s in BODY.split(";") if s.strip()]
VIEW = "public.bus_fallback_log_meta"
LOG = "public.bus_fallback_log"
ALERT = "public.bus_fallback_alert_state"
LOG_COLUMNS = ("id", "kind", "correlation_id", "payload", "created_at", "created_at_ts", "error")
ALERT_COLUMNS = (
    "id", "last_alerted_threshold", "last_count", "last_evaluated_at",
    "last_alert_sent_at", "last_alert_status", "updated_at",
)
# Markers the live census (2026-12-11) found in front of a pasted body. The flag must stay g.
# n makes '.' stop at a newline, and the body continues on the next line.
# The replacement keeps the marker (\1) and drops what followed. left() bounds a body that uses none of them.
CUT = "(input_value=|\\[SQL:|\\[parameters:|LINE [0-9]+:|DETAIL:).*"
REPLACEMENT = "\\1 [redacted]"


def _columns(path: str) -> list[str]:
    text = (ROOT / path).read_text()
    return re.findall(r"^    (\w+) = Column\(", text, re.M)


def _blind_gate():
    spec = importlib.util.spec_from_file_location("gate", ROOT / "scripts/check_orion_readonly_blind_live.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_statements_revoke_the_log_make_the_view_and_grant_only_the_two_relations():
    create = next(s for s in STATEMENTS if s.startswith("CREATE "))
    assert STATEMENTS == [
        "BEGIN",
        f"REVOKE SELECT ON {LOG} FROM orion_readonly",
        f"REVOKE SELECT ({', '.join(LOG_COLUMNS)}) ON {LOG} FROM orion_readonly",
        create,
        f"GRANT SELECT ON {VIEW} TO orion_readonly",
        f"GRANT SELECT ON {ALERT} TO orion_readonly",
        "COMMIT",
    ]
    assert create.startswith(
        f"CREATE OR REPLACE VIEW {VIEW} WITH (security_barrier = true, security_invoker = false) AS "
    )
    select = create.split(" AS ", 1)[1]
    assert select == (
        "SELECT kind, left(regexp_replace( coalesce(error, ''), "
        f"'{CUT}', '{REPLACEMENT}', 'g' ), 300) AS error, created_at_ts, correlation_id FROM {LOG}"
    )
    assert "'n'" not in create and ", 'n'" not in create


def test_the_view_does_not_name_payload_or_the_string_clock():
    create = next(s for s in STATEMENTS if s.startswith("CREATE "))
    select = create.split(" AS ", 1)[1]
    for private in ("payload", "created_at ", "id,", "prompt", "reasoning_trace"):
        assert private not in select, private
    assert select.count("GRANT") == 0


def test_model_columns_match_what_the_file_revokes_and_describes():
    """A new column is not covered until this pin and the header both name it."""
    assert tuple(_columns("services/orion-sql-writer/app/models/fallback_log.py")) == LOG_COLUMNS
    assert tuple(_columns("services/orion-sql-writer/app/models/fallback_alert_state.py")) == ALERT_COLUMNS
    header = "\n".join(line for line in SQL.splitlines() if line.lstrip().startswith("--"))
    for col in ALERT_COLUMNS:
        assert col in header, col
    assert "payload" in header and "does not select" in header


def test_no_experiment_arm_and_the_blind_gate_finds_both_grants():
    from orion.sky_trail.blind import BLIND_COLUMNS

    gate = _blind_gate()
    assert "bus_fallback_log" not in BLIND_COLUMNS
    assert "bus_fallback_log_meta" not in BLIND_COLUMNS
    assert "bus_fallback_alert_state" not in BLIND_COLUMNS
    assert gate.granted_relations(SQL) == [VIEW, ALERT]
    named = gate.named_anywhere(ROOT)
    assert VIEW in named and ALERT in named
    assert "public.dream_cycle" not in gate.granted_relations(SQL)


def test_no_write_privilege_and_not_an_auto_applied_migration():
    for word in ("INSERT", "UPDATE", "DELETE", "TRUNCATE", "ALL", "ALTER", "DROP"):
        assert not re.search(rf"\b{word}\b", BODY), word
    assert BODY.count("GRANT") == 2
    assert drift.auto_apply_refusals(SQL), "this file must never be read as auto-applicable"
    assert not (ROOT / "services/orion-sql-db" / NAME).exists()


def test_file_carries_one_apply_line_plus_undo_and_verify():
    apply = [ln for ln in SQL.splitlines() if "docker exec -u postgres -i" in ln]
    assert len(apply) == 1, "one line, so it can be pasted"
    assert apply[0].strip() == (
        "--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney "
        f"-v ON_ERROR_STOP=1 < scripts/sql/{NAME}"
    )
    assert "Hand-applied. Not a migration" in SQL
    assert "Apply only after this file is on main." in SQL
    assert f"REVOKE SELECT ON {VIEW} FROM orion_readonly;" in SQL
    assert "DROP VIEW IF EXISTS public.bus_fallback_log_meta;" in SQL
    assert f"REVOKE SELECT ON {ALERT} FROM orion_readonly;" in SQL
    assert f"has_table_privilege('orion_readonly', '{VIEW}', 'SELECT')" in SQL
    assert f"has_table_privilege('orion_readonly', '{LOG}', 'SELECT')" in SQL
    assert "has_column_privilege('orion_readonly', 'public.bus_fallback_log', 'payload', 'SELECT')" in SQL
    assert f"has_table_privilege('orion_readonly', '{ALERT}', 'SELECT')" in SQL

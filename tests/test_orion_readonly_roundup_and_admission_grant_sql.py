"""Shape pins for scripts/sql/2026-12-09_grant_orion_readonly_roundup_and_admission.sql (issue #4171).

The grant must never cover durable_admission_runs.request (whole prompts) or dream_cycle (the dream experiment's
arms, BLIND_FORBIDDEN_COLUMNS). Each granted table's columns are pinned, so a new column is read for private text
before the grant covers it.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SQL = (ROOT / "scripts/sql/2026-12-09_grant_orion_readonly_roundup_and_admission.sql").read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--")).strip()
STMTS = [re.sub(r"\s+", " ", s).strip() for s in BODY.split(";") if s.strip()]


def test_statements_are_exactly_these():
    assert STMTS == [
        "BEGIN",
        "GRANT SELECT ON public.orion_session_thread, public.orion_session_turn, public.durable_resource_events, "
        "public.gpu_pool_cards TO orion_readonly",
        "REVOKE SELECT ON public.durable_admission_runs FROM orion_readonly",
        "GRANT SELECT (run_id, created_at, control, terminal, updated_at) ON public.durable_admission_runs "
        "TO orion_readonly",
        "REVOKE SELECT ON public.dream_cycle FROM orion_readonly",
        "COMMIT",
    ]


def test_never_grants_request_or_dream_cycle_or_writes():
    grants = " ".join(s for s in STMTS if s.startswith("GRANT"))
    assert "request" not in grants
    assert "dream_cycle" not in grants
    for word in ("INSERT", "UPDATE", "DELETE", "TRUNCATE", "ALL", "ALTER", "CREATE", "DROP"):
        assert not re.search(rf"\b{word}\b", BODY), word


def test_dream_blind_list_still_names_cycle_json():
    src = (ROOT / "orion/dream/introspect_sql.py").read_text()
    assert '"cycle_json"' in re.search(r"BLIND_FORBIDDEN_COLUMNS = \(([^)]*)\)", src).group(1)


def test_header_inventories_every_granted_column():
    header = "\n".join(line for line in SQL.splitlines() if line.lstrip().startswith("--"))
    for col in ("thread_id, source_ref, kind, title", "turn_id, seq, thread_id, speaker, body",
                "entry_id, run_id, event, generated_at, payload, published_at",
                "run_id, created_at, control, terminal, updated_at (NOT request)"):
        assert col in header, col


def test_file_says_hand_applied_and_carries_check_and_undo():
    assert "Hand-applied. Not a migration" in SQL
    assert "docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1" in SQL
    assert "has_column_privilege('orion_readonly', 'public.durable_admission_runs', 'request', 'SELECT');   -- f" in SQL

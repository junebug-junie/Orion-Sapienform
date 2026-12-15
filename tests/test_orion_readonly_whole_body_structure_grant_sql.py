"""Shape pin for scripts/sql/2026-12-11_grant_orion_readonly_whole_body_structure.sql."""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SQL = (REPO / "scripts/sql/2026-12-11_grant_orion_readonly_whole_body_structure.sql").read_text()
BODY = "\n".join(line.split("--", 1)[0] for line in SQL.splitlines())


def test_grant_is_select_on_the_hourly_table_only() -> None:
    assert "GRANT SELECT ON public.whole_body_structure_hourly TO orion_readonly;" in BODY
    assert "INSERT" not in BODY
    assert "UPDATE" not in BODY
    assert "DELETE" not in BODY

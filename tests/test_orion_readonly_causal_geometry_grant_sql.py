"""Shape pins for scripts/sql/2026-12-06_grant_orion_readonly_causal_geometry.sql (issue #3291)."""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SQL = (REPO / "scripts/sql/2026-12-06_grant_orion_readonly_causal_geometry.sql").read_text()
BODY = "\n".join(line.split("--", 1)[0] for line in SQL.splitlines())


def test_grant_covers_snapshot_and_bus_tables() -> None:
    assert "GRANT SELECT ON public.causal_geometry_snapshots TO orion_readonly;" in BODY
    assert "GRANT SELECT ON public.bus_traffic_rollup_5m TO orion_readonly;" in BODY


def test_chat_message_is_column_grant_not_full_table() -> None:
    assert "GRANT SELECT (timestamp, role) ON public.chat_message TO orion_readonly;" in BODY
    assert "GRANT SELECT ON public.chat_message TO orion_readonly;" not in BODY

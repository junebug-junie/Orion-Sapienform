"""Shape pin for scripts/sql/2026-12-23_grant_orion_readonly_temporal_self_progress.sql (PR #5794)."""
from __future__ import annotations

from pathlib import Path

SQL = (Path(__file__).resolve().parents[1] / "scripts/sql/2026-12-23_grant_orion_readonly_temporal_self_progress.sql").read_text()
BODY = "\n".join(line.split("--", 1)[0] for line in SQL.splitlines())


def test_only_the_progress_columns_open_and_the_folds_own_state_stays_closed() -> None:
    assert "GRANT SELECT (state_id, watermark, updated_at) ON public.temporal_self_state TO orion_readonly;" in BODY
    assert BODY.count("GRANT") == 1 and "state_gz" not in BODY

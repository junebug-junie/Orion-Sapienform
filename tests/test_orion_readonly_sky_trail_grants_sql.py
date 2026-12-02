"""Shape pins for scripts/sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql (issues #4033, #4012).

The blind-arm rule hides every experiment arm from orion_readonly. substrate_action_outcomes.arm holds the
action-value control arm (randomized_holdback), so Orion reads that table only through a view without it.
"""
from __future__ import annotations

import re
from pathlib import Path

SQL = (Path(__file__).resolve().parents[1] / "scripts/sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql").read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--"))


def _view_columns() -> list[str]:
    m = re.search(r"CREATE OR REPLACE VIEW orion_scope\.substrate_action_outcomes AS\s+SELECT (.+?)\s+FROM public\.substrate_action_outcomes;",
                  BODY, re.S)
    assert m, "view orion_scope.substrate_action_outcomes not found"
    return [c.strip() for c in m.group(1).split(",")]


def test_view_hides_the_experiment_arm():
    cols = _view_columns()
    assert "arm" not in cols
    assert "*" not in cols
    for needed in ("dispatch_kind", "claim_upheld", "observed_delta", "predicted_delta", "observed_at"):
        assert needed in cols


def test_the_table_itself_is_never_granted():
    assert not re.search(r"GRANT\s+SELECT\s+ON\s+(public\.)?substrate_action_outcomes\b", BODY)
    assert re.search(r"REVOKE ALL ON public\.substrate_action_outcomes FROM orion_readonly;", BODY)
    assert "GRANT SELECT ON orion_scope.substrate_action_outcomes TO orion_readonly;" in BODY


def test_hop_tables_are_granted_and_the_whole_file_is_one_transaction():
    assert "GRANT SELECT ON public.reading_durable_turn TO orion_readonly;" in BODY
    assert "GRANT SELECT ON public.temporal_self_arc TO orion_readonly;" in BODY
    assert BODY.strip().startswith("BEGIN;") and BODY.strip().endswith("COMMIT;")
    assert "temporal_self_event" not in BODY  # served by the 2026-11-18 blind-arm view; never re-grant the table


def _migration_columns() -> set[str]:
    """Columns of substrate_action_outcomes as the services/orion-sql-db migrations build it."""
    root = Path(__file__).resolve().parents[1] / "services/orion-sql-db"
    cols: set[str] = set()
    drops: set[str] = set()
    for f in sorted(root.glob("*.sql")):
        s = f.read_text()
        for m in re.finditer(r"CREATE TABLE IF NOT EXISTS substrate_action_outcomes\s*\((.*?)\n\);", s, re.S):
            for line in m.group(1).splitlines():
                w = line.strip().split()
                if w and re.fullmatch(r"[a-z_]+", w[0]) and w[0] not in ("primary", "unique", "constraint", "check", "foreign"):
                    cols.add(w[0])
        for m in re.finditer(r"ALTER TABLE (?:IF EXISTS )?substrate_action_outcomes\s+(.*?);", s, re.S):
            cols.update(re.findall(r"ADD COLUMN IF NOT EXISTS\s+([a-z_]+)", m.group(1)))
            drops.update(re.findall(r"DROP COLUMN IF EXISTS\s+([a-z_]+)", m.group(1)))
    return cols - drops


def test_view_lists_every_table_column_but_arm():
    """Drift gate: a migration that adds a column fails here until the view decides about it."""
    table = _migration_columns()
    assert len(table) >= 20, "parser found too few columns; the migration layout changed"
    assert set(_view_columns()) == table - {"arm"}


def test_live_view_check_names_the_missing_column(capsys):
    """scripts/check_orion_readonly_view_live.py (Orion's review of #4103, round 2, question 5): exit 1 when the live
    view lacks a column the file lists (the grant file was not re-applied after its migration)."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts/check_orion_readonly_view_live.py"
    spec = importlib.util.spec_from_file_location("check_orion_readonly_view_live", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cols = mod.file_columns(SQL)
    assert cols == _view_columns()
    assert mod.main(lambda: set(cols) - {"surprise_kind"}) == 1
    assert "lacks surprise_kind" in capsys.readouterr().out
    assert mod.main(lambda: set(cols)) == 0
    assert mod.main(lambda: set(cols) | {"arm"}) == 1  # the blind arm must never show live

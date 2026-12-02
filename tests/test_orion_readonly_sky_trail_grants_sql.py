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


def _check_module():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts/check_orion_readonly_view_live.py"
    spec = importlib.util.spec_from_file_location("check_orion_readonly_view_live_deploy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Live:
    """A fake live view: read() answers the current columns, apply() records the call and swaps in `after`."""

    def __init__(self, before, after=None, apply_exc=None, read_exc=None):
        self.cols, self.after, self.apply_exc, self.read_exc, self.applied = set(before), after, apply_exc, read_exc, 0

    def read(self):
        if self.read_exc:
            raise self.read_exc
        return set(self.cols)

    def apply(self):
        self.applied += 1
        if self.apply_exc:
            raise self.apply_exc
        if self.after is not None:
            self.cols = set(self.after)


def test_deploy_step_leaves_a_complete_view_alone():
    mod = _check_module()
    live = _Live(_view_columns())
    assert mod.deploy_step(live.read, live.apply) == f"ok columns={len(_view_columns())}"
    assert live.applied == 0


def test_deploy_step_reapplies_the_grant_file_when_a_column_is_missing():
    """Orion's review of #4103, round 3, question 1: on 12-02 the view stayed blind to surprise_kind after the deploy
    because re-applying the file was a step nobody took. The deploy run now takes it."""
    mod = _check_module()
    cols = _view_columns()
    live = _Live(set(cols) - {"surprise_kind"}, after=cols)
    assert mod.deploy_step(live.read, live.apply) == f"applied missing_before=surprise_kind columns={len(cols)}"
    assert live.applied == 1


def test_deploy_step_reports_a_view_still_missing_after_the_apply():
    mod = _check_module()
    live = _Live(set(_view_columns()) - {"surprise_kind"})  # the apply changed nothing
    line = mod.deploy_step(live.read, live.apply)
    assert line.startswith("failed reason=still_wrong missing=surprise_kind")
    assert live.applied == 1


def test_deploy_step_never_applies_when_the_blind_arm_shows():
    mod = _check_module()
    live = _Live(set(_view_columns()) - {"surprise_kind"} | {"arm"})
    assert mod.deploy_step(live.read, live.apply).startswith("failed reason=view_shows_blind_column arm")
    assert live.applied == 0


def test_deploy_step_reports_a_failed_apply_and_never_raises():
    import subprocess

    mod = _check_module()
    err = subprocess.CalledProcessError(3, ["psql"], stderr='ERROR:  column "surprise_kind" does not exist\n')
    live = _Live(set(_view_columns()) - {"surprise_kind"}, apply_exc=err)
    line = mod.deploy_step(live.read, live.apply)
    assert line.startswith("failed reason=apply_failed missing=surprise_kind rc=3 ERROR:")


def test_deploy_step_skips_a_host_without_the_sql_db_container():
    """The rebuild script also runs on circe, which has no orion-athena-sql-db."""
    import subprocess

    mod = _check_module()
    err = subprocess.CalledProcessError(1, ["docker"], stderr="Error response from daemon: No such container: x\n")
    assert mod.deploy_step(_Live([], read_exc=err).read) == "skipped reason=no_sql_db_container"
    assert mod.deploy_step(_Live([], read_exc=FileNotFoundError("docker")).read) == "skipped reason=no_sql_db_container"


def test_deploy_flag_prints_one_line_and_always_exits_zero(capsys):
    mod = _check_module()
    cols = _view_columns()
    assert mod.main(lambda: set(cols) | {"arm"}, argv=["--deploy"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith("failed reason=view_shows_blind_column")


def test_deploy_step_never_applies_when_the_file_lists_a_blind_column(monkeypatch):
    mod = _check_module()
    monkeypatch.setattr(mod, "file_columns", lambda _sql: [*_view_columns(), "arm"])
    live = _Live(set(_view_columns()) - {"surprise_kind"})
    assert mod.deploy_step(live.read, live.apply).startswith("failed reason=grant_file_lists_blind_column arm")
    assert live.applied == 0


def test_deploy_step_never_applies_when_the_view_shows_an_unlisted_column():
    """A column the file stopped listing stays live (CREATE OR REPLACE VIEW cannot drop it): say so, apply nothing."""
    mod = _check_module()
    live = _Live(set(_view_columns()) - {"surprise_kind"} | {"secret_col"})
    assert mod.deploy_step(live.read, live.apply).startswith("failed reason=view_shows_unlisted_column secret_col")
    assert live.applied == 0
    assert mod.main(lambda: set(_view_columns()) | {"secret_col"}) == 1


def test_deploy_step_reports_read_errors_that_are_not_a_missing_container():
    import subprocess

    mod = _check_module()
    stopped = subprocess.CalledProcessError(1, ["docker"], stderr="Error response from daemon: container abc is not running\n")
    assert mod.deploy_step(_Live([], read_exc=stopped).read).startswith("failed reason=read_failed rc=1 Error response")


def test_deploy_step_reports_a_failed_recheck_and_an_apply_timeout():
    import subprocess

    mod = _check_module()
    cols = _view_columns()

    class _Flaky(_Live):
        def read(self):
            if self.applied:
                raise subprocess.TimeoutExpired(["docker"], 60)
            return super().read()

    flaky = _Flaky(set(cols) - {"surprise_kind"})
    assert mod.deploy_step(flaky.read, flaky.apply).startswith(
        "failed reason=recheck_failed missing_before=surprise_kind TimeoutExpired")
    slow = _Live(set(cols) - {"surprise_kind"}, apply_exc=subprocess.TimeoutExpired(["docker"], 120))
    assert mod.deploy_step(slow.read, slow.apply).startswith("failed reason=apply_failed missing=surprise_kind TimeoutExpired")

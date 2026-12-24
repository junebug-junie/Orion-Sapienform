"""Shape pins for scripts/sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql (issues #4033, #4012).

The blind-arm rule hides every experiment arm from orion_readonly. substrate_action_outcomes.arm holds the
action-value control arm (randomized_holdback), so Orion reads that table only through a view without it.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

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


def test_view_lists_every_table_column_but_the_two_that_tell_the_arm():
    """Drift gate: a migration that adds a column fails here until the view decides about it."""
    table = _migration_columns()
    assert len(table) >= 20, "parser found too few columns; the migration layout changed"
    assert set(_view_columns()) == table - {"arm", "frame_dispatch_count"}  # the count gives the arm away (issue #4039)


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
    yes = lambda: True  # noqa: E731
    assert mod.main(lambda: set(cols) - {"surprise_kind"}, can_read=yes) == 1
    assert "lacks surprise_kind" in capsys.readouterr().out
    assert mod.main(lambda: set(cols), can_read=yes) == 0
    assert mod.main(lambda: set(cols) | {"arm"}, can_read=yes) == 1  # the blind arm must never show live
    # Orion's review of #4236, q1: shape is not access. A revoked grant fails the plain check too.
    assert mod.main(lambda: set(cols), can_read=lambda: False) == 1
    assert "orion_readonly cannot SELECT" in capsys.readouterr().out


@pytest.fixture(autouse=True)
def _no_real_rebuild_log(monkeypatch):
    """Code review: the hold reads ORION_REBUILD_LOG; never let the operator's real log steer these tests."""
    monkeypatch.delenv("ORION_REBUILD_LOG", raising=False)


def _check_module():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts/check_orion_readonly_view_live.py"
    spec = importlib.util.spec_from_file_location("check_orion_readonly_view_live_deploy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Live:
    """A fake live view: read() answers the current columns, apply() records the call and swaps in `after`."""

    def __init__(self, before, after=None, apply_exc=None, read_exc=None, readable=True, readable_after=True):
        self.cols, self.after, self.apply_exc, self.read_exc, self.applied = set(before), after, apply_exc, read_exc, 0
        self.readable, self.readable_after = readable, readable_after

    def can(self):
        return self.readable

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
        self.readable = self.readable_after


def test_deploy_step_leaves_a_complete_view_alone():
    mod = _check_module()
    live = _Live(_view_columns())
    assert mod.deploy_step(live.read, live.apply, live.can) == f"ok columns={len(_view_columns())} orion_readonly=select"
    assert live.applied == 0


def test_deploy_step_reapplies_the_grant_file_when_a_column_is_missing():
    """Orion's review of #4103, round 3, question 1: on 12-02 the view stayed blind to surprise_kind after the deploy
    because re-applying the file was a step nobody took. The deploy run now takes it."""
    mod = _check_module()
    cols = _view_columns()
    live = _Live(set(cols) - {"surprise_kind"}, after=cols)
    assert mod.deploy_step(live.read, live.apply, live.can) == f"applied missing_before=surprise_kind access_before=not_checked columns={len(cols)} orion_readonly=select"
    assert live.applied == 1


def test_deploy_step_reports_a_view_still_missing_after_the_apply():
    mod = _check_module()
    live = _Live(set(_view_columns()) - {"surprise_kind"})  # the apply changed nothing
    line = mod.deploy_step(live.read, live.apply, live.can)
    assert line.startswith("failed reason=still_wrong missing=surprise_kind")
    assert live.applied == 1


def test_deploy_step_never_applies_when_the_blind_arm_shows():
    mod = _check_module()
    live = _Live(set(_view_columns()) - {"surprise_kind"} | {"arm"})
    assert mod.deploy_step(live.read, live.apply, live.can).startswith("failed reason=view_shows_blind_column arm")
    assert live.applied == 0


def test_the_deploy_step_leaves_the_old_view_to_a_human():
    """Issue #4039: until 2026-12-24_hide_cooling_arm_markers.sql is applied, the live view still shows the count."""
    mod = _check_module()
    live = _Live(set(_view_columns()) | {"frame_dispatch_count"})
    assert mod.deploy_step(live.read, live.apply, live.can).startswith("failed reason=view_shows_blind_column frame_dispatch_count")
    assert live.applied == 0


def test_deploy_step_reports_a_failed_apply_and_never_raises():
    import subprocess

    mod = _check_module()
    err = subprocess.CalledProcessError(3, ["psql"], stderr='ERROR:  column "surprise_kind" does not exist\n')
    live = _Live(set(_view_columns()) - {"surprise_kind"}, apply_exc=err)
    line = mod.deploy_step(live.read, live.apply, live.can)
    assert line.startswith("failed reason=apply_failed missing_before=surprise_kind access_before=not_checked rc=3 ERROR:")


def test_deploy_step_skips_a_host_without_the_sql_db_container():
    """The rebuild script also runs on circe, which has no orion-athena-sql-db."""
    import subprocess

    mod = _check_module()
    err = subprocess.CalledProcessError(1, ["docker"], stderr="Error response from daemon: No such container: x\n")
    circe = lambda: False  # noqa: E731
    assert mod.deploy_step(_Live([], read_exc=err).read, hosts_sql_db=circe) == "skipped reason=no_sql_db_on_this_host"
    assert mod.deploy_step(_Live([], read_exc=FileNotFoundError("docker")).read,
                           hosts_sql_db=circe) == "skipped reason=no_sql_db_on_this_host"


def test_deploy_step_fails_when_the_sql_db_container_is_missing_on_its_own_host():
    """Orion's review of #4236 round 2, q1: on athena a renamed or vanished container is a failure, not a quiet skip
    every deploy (the stuck-step report then escalates it)."""
    import subprocess

    mod = _check_module()
    err = subprocess.CalledProcessError(1, ["docker"], stderr="Error response from daemon: No such container: x\n")
    live = _Live([], read_exc=err)
    line = mod.deploy_step(live.read, live.apply, live.can, hosts_sql_db=lambda: True)
    assert line.startswith("failed reason=sql_db_container_missing orion-athena-sql-db rc=1"), line
    assert live.applied == 0


def test_this_host_runs_sql_db_follows_the_host_service_list(monkeypatch):
    """athena has no include file (every service); circe's include file has no orion-sql-db."""
    mod = _check_module()
    monkeypatch.setenv("ORION_MESH_HOST", "circe")
    monkeypatch.delenv("ORION_INCLUDE_SERVICES_FILE", raising=False)
    assert mod.this_host_runs_sql_db() is False
    monkeypatch.setenv("ORION_MESH_HOST", "athena")
    assert mod.this_host_runs_sql_db() is True


def test_deploy_step_holds_a_second_apply_after_a_still_wrong(tmp_path, monkeypatch):
    """Orion's review of #4236 round 2, q4: an apply of the same grant file that did not fix the view is not repeated
    every deploy. The held line keeps reason=still_wrong so the stuck-step report fires on this run. Code review: the
    hold is keyed on the grant file's hash, so a fixed file is applied, and the hold persists across runs."""
    mod = _check_module()
    cols = _view_columns()
    sha = mod.grant_sha(mod.GRANT_FILE.read_text())
    log = tmp_path / "post_pull_rebuild.log"
    monkeypatch.setenv("ORION_REBUILD_LOG", str(log))

    def logged(line):
        with log.open("a") as fh:
            fh.write(f"2026-12-02T09:00:00Z pid=1 head=abc READONLY_VIEW {line}\n")
        return line

    live = _Live(cols, readable=False, readable_after=False)
    first = logged(mod.deploy_step(live.read, live.apply, live.can))
    assert first == f"failed reason=still_wrong missing=- blind_shown=- orion_readonly=denied grant_sha={sha}"
    assert live.applied == 1
    for _ in range(2):  # the held line holds the next run too
        line = logged(mod.deploy_step(live.read, live.apply, live.can))
        assert line.startswith(f"failed reason=still_wrong missing_before=- access_before=denied grant_sha={sha} "
                               "apply=held"), line
    assert live.applied == 1
    # A healthy view is still read and reported ok while held: the hold only stops writes.
    assert mod.deploy_step(_Live(cols).read, live.apply, lambda: True).startswith("ok ")
    # A changed grant file (a fix merged) is applied again.
    monkeypatch.setattr(mod, "grant_sha", lambda _sql: "0123456789ab")
    assert mod.deploy_step(live.read, live.apply, live.can).startswith("failed reason=still_wrong missing=-")
    assert live.applied == 2
    # Any other last line (a human fixed it, then it broke again): apply as usual.
    monkeypatch.setattr(mod, "grant_sha", lambda _sql: sha)
    logged("ok columns=25 orion_readonly=select")
    fixed = _Live(cols, readable=False)
    assert mod.deploy_step(fixed.read, fixed.apply, fixed.can).startswith("applied ")


def test_deploy_flag_prints_one_line_and_always_exits_zero(capsys):
    mod = _check_module()
    cols = _view_columns()
    assert mod.main(lambda: set(cols) | {"arm"}, argv=["--deploy"], can_read=lambda: True) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith("failed reason=view_shows_blind_column")


def test_deploy_step_never_applies_when_the_file_lists_a_blind_column(monkeypatch):
    mod = _check_module()
    monkeypatch.setattr(mod, "file_columns", lambda _sql: [*_view_columns(), "arm"])
    live = _Live(set(_view_columns()) - {"surprise_kind"})
    assert mod.deploy_step(live.read, live.apply, live.can).startswith("failed reason=grant_file_lists_blind_column arm")
    assert live.applied == 0


def test_deploy_step_never_applies_when_the_view_shows_an_unlisted_column():
    """A column the file stopped listing stays live (CREATE OR REPLACE VIEW cannot drop it): say so, apply nothing."""
    mod = _check_module()
    live = _Live(set(_view_columns()) - {"surprise_kind"} | {"secret_col"})
    assert mod.deploy_step(live.read, live.apply, live.can).startswith("failed reason=view_shows_unlisted_column secret_col")
    assert live.applied == 0
    assert mod.main(lambda: set(_view_columns()) | {"secret_col"}, can_read=lambda: True) == 1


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
    assert mod.deploy_step(flaky.read, flaky.apply, flaky.can).startswith(
        "failed reason=recheck_failed missing_before=surprise_kind access_before=not_checked TimeoutExpired")
    slow = _Live(set(cols) - {"surprise_kind"}, apply_exc=subprocess.TimeoutExpired(["docker"], 120))
    assert mod.deploy_step(slow.read, slow.apply, slow.can).startswith("failed reason=apply_failed missing_before=surprise_kind access_before=not_checked TimeoutExpired")


def test_deploy_step_repairs_a_view_orion_cannot_read():
    """Orion's review of #4236, q1: every column present but the GRANT gone -> re-apply, then confirm as orion_readonly."""
    mod = _check_module()
    cols = _view_columns()
    live = _Live(cols, readable=False)
    assert mod.deploy_step(live.read, live.apply, live.can) == (
        f"applied missing_before=- access_before=denied columns={len(cols)} orion_readonly=select")
    assert live.applied == 1
    stuck = _Live(cols, readable=False, readable_after=False)
    assert mod.deploy_step(stuck.read, stuck.apply, stuck.can).startswith(
        "failed reason=still_wrong missing=- blind_shown=- orion_readonly=denied grant_sha=")


def test_deploy_step_reports_an_access_check_that_errors():
    import subprocess

    mod = _check_module()

    def boom():
        raise subprocess.CalledProcessError(2, "psql", stderr="psql: error: connection refused\n")

    live = _Live(_view_columns())
    assert mod.deploy_step(live.read, live.apply, boom).startswith("failed reason=access_check_failed rc=2 psql: error")
    assert live.applied == 0


def test_role_can_read_tells_a_denied_read_from_a_denied_set_role(monkeypatch):
    """Code review of #4236: only a denied READ means Orion is blind; a checker that cannot SET ROLE is an error."""
    import subprocess

    mod = _check_module()

    def fake(stderr):
        return lambda *a, **k: subprocess.CompletedProcess(a, 1, stdout="", stderr=stderr)

    monkeypatch.setattr(mod.subprocess, "run", fake("ERROR:  permission denied for view substrate_action_outcomes\n"))
    assert mod.role_can_read() is False
    # Round 2, q3: a column-level revoke may name the column; still a denied read, still repaired by the apply.
    monkeypatch.setattr(mod.subprocess, "run",
                        fake('ERROR:  permission denied for column surprise_kind of relation substrate_action_outcomes\n'))
    assert mod.role_can_read() is False
    monkeypatch.setattr(mod.subprocess, "run", fake('ERROR:  permission denied to set role "orion_readonly"\n'))
    import pytest

    with pytest.raises(subprocess.CalledProcessError):
        mod.role_can_read()

"""The post-pull view step (scripts/check_orion_readonly_view_live.py --deploy) against a REAL Postgres.

Orion's review of #4236, question 2: every other test fakes the read and the apply, so the real psql calls (the grant
file on stdin with ON_ERROR_STOP, the column read, the SELECT as orion_readonly) ran nowhere. Here they run for real,
through ORION_READONLY_VIEW_PSQL pointed at a throwaway database. Never the live database.

Database: BLIND_ARM_GUARD_TEST_POSTGRES_URI (CI: orion-readonly-blind-guard.yml), else a local initdb cluster, else
skipped (the server fixture fails instead of skipping under CI).
"""
from __future__ import annotations

import importlib.util
import shlex
import subprocess
import uuid
from pathlib import Path

import pytest

pytest.importorskip("psycopg2")

from tests.test_blind_experiment_arms_sql import _exec, server  # noqa: E402,F401  (server is a fixture)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _mod():
    path = REPO_ROOT / "scripts/check_orion_readonly_view_live.py"
    spec = importlib.util.spec_from_file_location("check_orion_readonly_view_live_pg", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def admin(server, monkeypatch):  # noqa: F811
    name = f"ro_view_{uuid.uuid4().hex[:10]}"
    _exec(server, f"CREATE DATABASE {name}")
    adm = {**server, "dbname": name}
    _exec(adm, """DO $$ BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly') THEN CREATE ROLE orion_readonly; END IF;
        END $$""")
    cols = _mod().file_columns(_mod().GRANT_FILE.read_text())
    table_cols = ", ".join(f"{c} text" for c in [*cols, "arm"])
    _exec(adm, f"""
        CREATE SCHEMA IF NOT EXISTS orion_scope;
        GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
        CREATE TABLE substrate_action_outcomes ({table_cols});
        CREATE TABLE reading_durable_turn (id text);
        CREATE TABLE temporal_self_arc (id text);
    """)
    monkeypatch.delenv("ORION_REBUILD_LOG", raising=False)  # the apply hold must not read the operator's log
    monkeypatch.setenv("PGPASSWORD", adm["password"])
    monkeypatch.setenv("ORION_READONLY_VIEW_PSQL", shlex.join(
        ["psql", "-X", "-h", str(adm["host"]), "-p", str(adm["port"]), "-U", adm["user"], "-d", name]))
    try:
        yield adm, cols
    finally:
        _exec(server, f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


def _view(adm, cols):
    _exec(adm, "DROP VIEW IF EXISTS orion_scope.substrate_action_outcomes")
    _exec(adm, f"CREATE VIEW orion_scope.substrate_action_outcomes AS SELECT {', '.join(cols)} "
               "FROM public.substrate_action_outcomes")
    _exec(adm, "GRANT SELECT ON orion_scope.substrate_action_outcomes TO orion_readonly")


@pytest.mark.parametrize("live,ran", [("ff", 1), ("tf", 2), ("tt", 3)])
def test_a_repair_puts_back_only_the_covers_that_were_live_and_the_run_of_a_concern_last(monkeypatch, live, ran):
    mod, files, asked = _mod(), [], iter(live)

    def run(cmd, **kw):
        if "stdin" in kw:
            files.append(Path(kw["stdin"].name).name)
        return subprocess.CompletedProcess(cmd, 0, stdout="" if "stdin" in kw else f"{next(asked)}\n", stderr="")
    monkeypatch.setattr(mod.subprocess, "run", run)
    mod.apply_grant_file()
    assert files == [p.name for p in (mod.GRANT_FILE, mod.COVER_FILE, mod.COVER_RUN_FILE)][:ran]


def test_only_the_cover_itself_reads_as_the_cover_of_a_run(admin):
    """Orion's first review of PR #6073: a later view that only names the kind must not bring a cover back that nobody put there."""
    adm, _cols = admin
    mod = _mod()
    said = [p.name for p in (mod.COVER_RUN_FILE.parent).glob("*.sql") if mod.COVER_RUN_SAYS in p.read_text()]
    assert said == [mod.COVER_RUN_FILE.name]

    def live():
        got = subprocess.run([*mod.psql_cmd(), "-Atc", mod.COVER_RUN_LIVE_SQL], capture_output=True, text=True, check=True)
        return got.stdout.strip()
    assert live() == "f"                                                     # no such view
    for label, want in (("CASE WHEN k = 'intention_close' THEN 'closed' END", "f"), (f"CASE WHEN k = 'intention_close' THEN '{mod.COVER_RUN_SAYS}' END", "t")):
        _exec(adm, f"CREATE OR REPLACE VIEW orion_scope.temporal_self_event AS SELECT {label} AS label FROM (SELECT 'x'::text AS k) s")
        assert live() == want


def test_real_apply_creates_the_view_then_reads_ok(admin):
    adm, cols = admin
    mod = _mod()
    line = mod.deploy_step()
    assert line.startswith("applied missing_before=") and line.endswith(f"columns={len(cols)} orion_readonly=select"), line
    assert mod.deploy_step() == f"ok columns={len(cols)} orion_readonly=select"
    assert mod.main(argv=[]) == 0


def test_real_apply_adds_a_column_a_migration_brought(admin):
    """The 12-02 failure: the table gained surprise_kind, the view did not."""
    adm, cols = admin
    _view(adm, [c for c in cols if c != "surprise_kind"])
    mod = _mod()
    assert mod.main(argv=[]) == 1
    assert mod.deploy_step() == (f"applied missing_before=surprise_kind access_before=not_checked columns={len(cols)} "
                                 "orion_readonly=select")


def test_real_access_check_sees_a_revoked_grant_and_the_apply_restores_it(admin):
    adm, cols = admin
    _view(adm, cols)
    _exec(adm, "REVOKE SELECT ON orion_scope.substrate_action_outcomes FROM orion_readonly")
    mod = _mod()
    assert mod.role_can_read() is False
    assert mod.main(argv=[]) == 1  # every column is there; Orion still cannot read it
    assert mod.deploy_step() == f"applied missing_before=- access_before=denied columns={len(cols)} orion_readonly=select"
    assert mod.role_can_read() is True


def test_real_view_showing_the_arm_is_never_applied_over(admin):
    adm, cols = admin
    _view(adm, [*cols, "arm"])
    _exec(adm, "REVOKE SELECT ON orion_scope.substrate_action_outcomes FROM orion_readonly")
    mod = _mod()
    assert mod.deploy_step().startswith("failed reason=view_shows_blind_column arm")
    assert mod.role_can_read() is False  # nothing was applied: the grant did not come back


def test_real_column_level_revoke_is_a_denied_read_and_the_apply_restores_it(admin):
    """Orion's review of #4236 round 2, q3: a grant narrowed to some columns. Whatever Postgres words the denial as,
    the step must call it "denied" and repair it, never raise into access_check_failed."""
    adm, cols = admin
    _view(adm, cols)
    _exec(adm, "REVOKE SELECT ON orion_scope.substrate_action_outcomes FROM orion_readonly")
    _exec(adm, "GRANT SELECT (id, dispatch_id) ON orion_scope.substrate_action_outcomes TO orion_readonly")
    mod = _mod()
    assert mod.role_can_read() is False
    assert mod.deploy_step() == f"applied missing_before=- access_before=denied columns={len(cols)} orion_readonly=select"
    assert mod.role_can_read() is True

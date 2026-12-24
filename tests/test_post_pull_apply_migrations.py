"""Post-pull auto-apply of hand-written SQL migrations (scripts/apply_post_pull_migrations.py).

Juniper, 2026-10-15: a pull that brings a migration starts the rebuilds at once, and the deploy
gate refuses the consumers until someone applies it by hand. The applier runs first, but only on
files that cannot lose data. These tests pin the safety filter, the ordering, the stop-on-failure
rule, the kill switch and the host gate without a database (fake psql + fake catalog);
tests/test_post_pull_apply_migrations_postgres.py runs the same path against a real server.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orion import sql_migration_drift as d  # noqa: E402


def _load():
    spec = importlib.util.spec_from_file_location("apply_post_pull_migrations",
                                                  REPO_ROOT / "scripts" / "apply_post_pull_migrations.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


ap = _load()
HDR = "-- ORION-MIGRATION-REQUIRED-BY: orion-hub\n"


# --------------------------------------------------------------------------- safety filter
#
# An allowlist. Every case below that is refused includes the review probes that slipped past the
# first (denylist) draft: dynamic SQL, psql meta-commands, type changes, WHERE hiding in a
# subquery, CTE writes, MERGE, CASCADE, function calls.


@pytest.mark.parametrize("sql", [
    "DROP TABLE foo;",
    "DROP TABLE IF EXISTS a, b CASCADE;",
    "ALTER TABLE t DROP COLUMN c;",
    "ALTER TABLE t RENAME COLUMN a TO b;",
    "ALTER TABLE t RENAME TO u;",
    "DROP INDEX IF EXISTS ix_old;",
    "DROP SCHEMA s CASCADE;",
    "TRUNCATE t;",
    "DELETE FROM t;",
    "DELETE FROM t WHERE created_at < now();",
    "UPDATE t SET a = 1 WHERE a IS NULL;",
    "UPDATE t SET c = (SELECT 1 FROM y WHERE y.id = 1);",
    "WITH d AS (DELETE FROM t RETURNING id) INSERT INTO log SELECT id FROM d WHERE id > 0;",
    "DELETE FROM t USING u WHERE true;",
    "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE;",
    "ALTER TABLE t ALTER COLUMN c TYPE int USING NULL;",
    "ALTER TABLE t ALTER c SET DATA TYPE varchar(3);",
    "ALTER TABLE t DROP CONSTRAINT pk CASCADE;",
    "ALTER TABLE t DETACH PARTITION p;",
    "ALTER VIEW v RENAME TO w;",
    "DROP FUNCTION f() CASCADE;",
    "DROP TRIGGER IF EXISTS trg ON t;",
    "DO $$ BEGIN EXECUTE 'DROP TABLE x'; END $$;",
    "DO $$ BEGIN EXECUTE format('TRUNCATE %I', 't'); END $$;",
    "DO $$ BEGIN IF NOT EXISTS (SELECT 1) THEN DELETE FROM posterior; END IF; END $$;",
    "CREATE FUNCTION f() RETURNS void AS $fn$ ALTER TABLE t DROP COLUMN c $fn$ LANGUAGE sql; SELECT f();",
    "CALL proc();",
    "SELECT f();",
    "CREATE TABLE t2 AS SELECT * FROM t;",
    "INSERT INTO t SELECT * FROM u ON CONFLICT DO NOTHING;",
    "INSERT INTO t (id) VALUES (1);",
    "INSERT INTO t (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET id = excluded.id;",
    "INSERT INTO t (id) VALUES (1) ON CONFLICT DO NOTHING RETURNING id;",
    "\\i other.sql\nCREATE TABLE x (id int);",
    "\\! rm -rf /\nCREATE TABLE x (id int);",
    "\\set AUTOCOMMIT off\nCREATE TABLE x (id int);",
    "CREATE TABLE x (id int);\nSELECT 'DROP TABLE x' \\gexec",
    "VACUUM t;",
    "GRANT ALL ON t TO PUBLIC;",
    "SET search_path = evil;",
    "CREATE TEMP TABLE x (id int);",
    # second review: calls riding after an allowed prefix run per existing row
    "ALTER TABLE t ADD COLUMN c int DEFAULT f();",
    "ALTER TABLE t ADD COLUMN c int GENERATED ALWAYS AS (a * 2) STORED;",
    "ALTER TABLE t ADD CONSTRAINT k CHECK (f(a) > 0) NOT VALID;",
    "INSERT INTO t (a) VALUES (f()) ON CONFLICT DO NOTHING;",
    # quoted identifiers can spell an allowed prefix
    'ALTER TABLE "t add column x" DROP COLUMN secret;',
    'ALTER TABLE t ALTER COLUMN "c set default" TYPE text;',
    # not additive
    "ALTER TABLE t DROP CONSTRAINT t_pkey;",
    "ALTER TABLE t DROP CONSTRAINT IF EXISTS t_old_chk;",
    "ALTER TABLE t ALTER COLUMN a DROP DEFAULT;",
    "ALTER TABLE t ALTER COLUMN a DROP NOT NULL;",
    "ALTER TABLE t ALTER COLUMN a SET NOT NULL;",
    # a file must not lift the wrapper's timeouts
    "SET lock_timeout = 0;",
    "SET LOCAL statement_timeout = 0;",
    "BEGIN;\nCREATE TABLE x (id int);",
    # long write locks on a table that already exists (no catalog given = every table exists)
    "CREATE INDEX ix ON t (c);",
    "ALTER TABLE t ADD CONSTRAINT t_c_chk CHECK (c > 0);",
    "ALTER TABLE t ADD COLUMN c int UNIQUE;",
    "ALTER TABLE t ADD COLUMN c int REFERENCES u (id);",
    "CREATE INDEX CONCURRENTLY ix ON t ((f(a)));",
])
def test_anything_off_the_allowlist_is_refused(sql):
    assert d.auto_apply_refusals(sql), sql


def test_fresh_table_gets_plain_indexes_and_constraints_existing_one_does_not():
    sql = ("CREATE TABLE IF NOT EXISTS t (id int PRIMARY KEY, n text CHECK (length(n) < 9));\n"
           "CREATE INDEX IF NOT EXISTS ix_t ON t (lower(n));\n"
           "ALTER TABLE t ADD COLUMN c int REFERENCES u (id);\n")
    assert d.auto_apply_refusals(sql, existing_tables=set()) == []
    refused = d.auto_apply_refusals(sql, existing_tables={"t"})
    assert any("function call lower()" in r for r in refused)
    assert any("new column with a constraint on existing table t" in r for r in refused)
    plain = d.auto_apply_refusals("CREATE INDEX IF NOT EXISTS ix_t ON t (n);", existing_tables={"t"})
    assert plain and "without CONCURRENTLY" in plain[0]


@pytest.mark.parametrize("sql", [
    "CREATE TABLE IF NOT EXISTS t (id int PRIMARY KEY, note text DEFAULT 'x');",
    "ALTER TABLE t ADD COLUMN IF NOT EXISTS c int;",
    "ALTER TABLE t ADD COLUMN a int, ADD COLUMN b text;",
    "ALTER TABLE IF EXISTS t ADD c int;",
    "ALTER TABLE t ADD CONSTRAINT t_c_chk CHECK (c > 0) NOT VALID;",
    "ALTER TABLE t ADD CONSTRAINT t_u_fk FOREIGN KEY (u) REFERENCES u (id) NOT VALID;",
    "ALTER TABLE t ALTER COLUMN c SET DEFAULT 0, ALTER COLUMN d SET DEFAULT now();",
    "ALTER TABLE t ADD COLUMN c varchar(20) DEFAULT 'x', ADD COLUMN e numeric(10, 2), ADD COLUMN v vector(768);",
    "ALTER TABLE t ADD COLUMN at timestamptz NOT NULL DEFAULT now();",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix ON t (c);",
    "CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS ux ON t USING btree (c) WHERE c IS NOT NULL;",
    "CREATE TABLE IF NOT EXISTS t (id uuid DEFAULT gen_random_uuid(), n text CHECK (length(n) < 9));",
    "CREATE SEQUENCE IF NOT EXISTS s;",
    "COMMENT ON TABLE t IS 'we never DELETE FROM t';",
    "COMMENT ON COLUMN t.c IS 'x';",
    "INSERT INTO cur (name, at) VALUES ('r', null) ON CONFLICT (name) DO NOTHING;",
    "BEGIN;\nCREATE TABLE t (id int);\nCOMMIT;",
    "\\set ON_ERROR_STOP on\nCREATE TABLE t (id int);",
    # prose never counts
    "-- this used to DROP TABLE foo and TRUNCATE bar\n/* EXECUTE 'x' */\nCREATE TABLE t (id int);",
])
def test_additive_ddl_is_allowed(sql):
    assert d.auto_apply_refusals(sql) == []


def test_corpus_calibration():
    """Of the real migrations that declare REQUIRED-BY, the plain additive ones pass and the
    drop / DO-block ones do not; the guarded posterior wipe is refused."""
    def refused(name):
        return d.auto_apply_refusals((REPO_ROOT / d.MIGRATION_SUBDIR / name).read_text(errors="replace"))
    assert refused("manual_migration_action_value_control_arm.sql")
    assert refused("manual_migration_gpu_pool_stage5_drop_legacy_tables.sql")
    assert refused("manual_migration_retire_streak_tick_v1.sql")
    assert refused("manual_migration_vision_ask_names_v1.sql")  # DO block with a backfill UPDATE
    assert refused("manual_migration_walkway_privacy_v2.sql")  # DROP CONSTRAINT
    # as new migrations against a database that does not have their tables yet
    for ok in ("manual_migration_vision_confirm_asks_v1.sql", "manual_migration_curiosity_compaction.sql",
               "manual_migration_storage_write_substrate_loop.sql", "manual_migration_temporal_self_v1.sql"):
        assert d.auto_apply_refusals((REPO_ROOT / d.MIGRATION_SUBDIR / ok).read_text(), set()) == [], ok


@pytest.mark.parametrize("sql, expect", [
    ("CREATE TABLE t (id int);", []),
    ("CREATE INDEX CONCURRENTLY IF NOT EXISTS ix ON t (c);", ["CREATE INDEX CONCURRENTLY"]),
    ("BEGIN; CREATE TABLE t (id int); COMMIT;",
     ["own transaction control (BEGIN)", "own transaction control (COMMIT)"]),
    ("DO $$ BEGIN PERFORM 1; END $$;", []),
])
def test_transaction_incompatible(sql, expect):
    assert d.transaction_incompatible(sql) == expect


# --------------------------------------------------------------------------- classify


def _fr(name, status="MISSING", **kw):
    from datetime import datetime, timezone
    return d.FileResult(name=name, in_window=True, changed_at=datetime.now(timezone.utc), status=status, **kw)


REL = "services/orion-sql-db/manual_migration_x.sql"


def test_classify_safe_missing_file_is_applied():
    it = ap.classify(REL, HDR + "CREATE TABLE x (id int);", _fr("manual_migration_x.sql"))
    assert it.action == "apply" and it.no_txn == []


def test_classify_concurrent_index_runs_without_wrapper():
    it = ap.classify(REL, HDR + "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix ON t (c);",
                     _fr("manual_migration_x.sql"))
    assert it.action == "apply" and it.no_txn == ["CREATE INDEX CONCURRENTLY"]


@pytest.mark.parametrize("rel, text, result, action, fragment", [
    ("services/orion-sql-db/manual_migration_x_rollback.sql", HDR + "DROP TABLE x;", None,
     "operator", "rollback file"),
    (REL, "-- DESTRUCTIVE\n-- ORION-MIGRATION-REQUIRED-BY: none retire\nDROP TABLE x;",
     _fr("manual_migration_x.sql"), "operator", "DESTRUCTIVE"),
    (REL, "CREATE TABLE x (id int);", _fr("manual_migration_x.sql"), "refuse", "no -- ORION-MIGRATION-REQUIRED-BY"),
    (REL, "-- ORION-MIGRATION-REQUIRED-BY: none\nCREATE TABLE x (id int);", _fr("manual_migration_x.sql"),
     "refuse", "invalid REQUIRED-BY"),
    (REL, HDR + "CREATE TABLE x (id int); DELETE FROM y;", _fr("manual_migration_x.sql"),
     "refuse", "statement not on the allowlist: DELETE FROM y"),
    (REL, HDR + "CREATE TABLE x (id int);", _fr("manual_migration_x.sql", header_script="scripts/apply_x.sh"),
     "refuse", "scripts/apply_x.sh"),
    (REL, HDR + "CREATE INDEX ix ON t (c);", _fr("manual_migration_x.sql", status="INVALID"),
     "refuse", "INVALID"),
    (REL, HDR + "CREATE TABLE x (id int);", _fr("manual_migration_x.sql", status="APPLIED"), "skip", "APPLIED"),
    (REL, "-- ORION-MIGRATION-REQUIRED-BY: none data\nUPDATE t SET a = 1 WHERE a IS NULL;",
     _fr("manual_migration_x.sql", status="DATA"), "skip", "UNVERIFIABLE"),
    (REL, HDR + "CREATE TABLE x (id int);", None, "refuse", "did not load"),
])
def test_classify_refusals_and_skips(rel, text, result, action, fragment):
    it = ap.classify(rel, text, result)
    assert it.action == action, it
    assert fragment in it.reason
    if action == "operator":
        assert it.manual == ""  # never print a command that runs a rollback/DESTRUCTIVE file


# ----------------------------------------------------- run(): fake psql + fake catalog, real git


_FAKE_PSQL = r'''
import json, os, sys
sys.path.insert(0, os.environ["ORION_TEST_REPO_ROOT"])
from orion import sql_migration_drift as d
sql = sys.stdin.read()
state_path = os.environ["FAKE_DB_STATE"]
state = json.load(open(state_path))
with open(os.environ["FAKE_PSQL_CALLS"], "a") as fh:
    fh.write(json.dumps({"argv": sys.argv[1:], "first_line": sql.splitlines()[0] if sql else "",
                         "pgoptions": os.environ.get("PGOPTIONS", ""),
                         "appname": os.environ.get("PGAPPNAME", "")}) + "\n")
first = sql.splitlines()[0] if sql else ""
n_calls = sum(json.loads(x)["first_line"] == first for x in open(os.environ["FAKE_PSQL_CALLS"]))  # this file's tries
if "FAKE-LOCK-FAIL" in sql and n_calls <= int(state.get("lock_fail_first", 0)):
    print("ERROR:  canceling statement due to lock timeout", file=sys.stderr)
    raise SystemExit(3)
if "FAKE-FAIL" in sql:
    print("ERROR:  canceling statement due to lock timeout", file=sys.stderr)
    raise SystemExit(3)
if "FAKE-NOOP" not in sql:
    for e in d.parse_migration(sql).effects:
        if e.op == "create":
            key = {"table": "tables", "column": "columns", "index": "indexes", "sequence": "sequences"}[e.kind]
            state[key].append(e.name)
json.dump(state, open(state_path, "w"))
'''


class _FakeCursor:
    def __init__(self, state):
        self.state, self.rows = state, []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        st = self.state
        if sql == ap.BACKUP_SQL:
            if st.get("backup_error"):
                raise RuntimeError("permission denied for pg_stat_activity")
            self.rows = [tuple(b) for b in st.get("backups", [])]
        elif sql == ap.BLOCKER_SQL:
            assert params == (ap.APP_NAME,)
            self.rows = [(*b, "", "", 0)[:5] for b in st.get("blockers", [])]
        elif sql == ap.LEFTOVER_SQL:
            assert len(params[0]) == len(params[1])
            self.rows = [tuple(x) for x in st.get("leftovers", [])]
        elif sql == d.LIVE_STATE_SQL["tables"]:
            self.rows = [(t,) for t in st["tables"]]
        elif sql == d.LIVE_STATE_SQL["columns"]:
            self.rows = [tuple(c.split(".", 1)) for c in st["columns"]]
        elif sql == d.LIVE_STATE_SQL["indexes"]:
            self.rows = [(i, True) for i in st["indexes"]]
        else:
            self.rows = [(s,) for s in st["sequences"]]

    def fetchall(self):
        return self.rows


class _FakeConn:
    def __init__(self, path):
        self.state = json.loads(Path(path).read_text())

    def cursor(self):
        return _FakeCursor(self.state)

    def close(self):
        pass


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture()
def world(tmp_path):
    repo = tmp_path / "repo"
    (repo / d.MIGRATION_SUBDIR).mkdir(parents=True)
    # The primary main checkout, synchronized with origin/main: the only place the applier writes.
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    _git(repo, "remote", "add", "origin", str(origin))
    state = tmp_path / "db.json"
    state.write_text(json.dumps({"tables": [], "columns": [], "indexes": [], "sequences": []}))
    fake = tmp_path / "fake_psql.py"
    fake.write_text(_FAKE_PSQL)
    calls = tmp_path / "calls.jsonl"
    env = {
        "ORION_TEST_REPO_ROOT": str(REPO_ROOT),
        "FAKE_DB_STATE": str(state),
        "FAKE_PSQL_CALLS": str(calls),
        "ORION_MIGRATION_APPLY_PSQL": f"{sys.executable} {fake}",
        "ORION_APPLIED_MIGRATIONS_LOG": str(tmp_path / "applied.log"),
        "PATH": os.environ["PATH"],
    }

    class W:
        pass

    w = W()
    w.repo, w.env, w.calls, w.state, w.log = repo, env, calls, state, tmp_path / "applied.log"
    w.lines = []

    def add(name, sql):
        (repo / d.MIGRATION_SUBDIR / name).write_text(sql)
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", name)
        _git(repo, "push", "-q", "origin", "main")
        return f"{d.MIGRATION_SUBDIR}/{name}"

    def run(paths, **kw):
        w.lines = []
        return ap.run(paths, repo=repo, env=env, connect_fn=lambda: _FakeConn(state),
                      out=w.lines.append, **kw)

    def called():
        if not calls.exists():
            return []
        return [json.loads(x) for x in calls.read_text().splitlines()]

    w.add, w.run, w.called = add, run, called
    return w


def _landed(monkeypatch, minute):
    monkeypatch.setenv("GIT_COMMITTER_DATE", f"2026-12-23T03:{minute:02d}:00Z")


def test_files_that_landed_together_apply_in_filename_order_with_lock_timeout_and_logs(world, monkeypatch):
    _landed(monkeypatch, 0)
    b = world.add("manual_migration_b.sql", "-- b\n" + HDR + "CREATE TABLE tb (id int);")
    a = world.add("manual_migration_a.sql", "-- a\n" + HDR + "CREATE TABLE ta (id int);")
    rc = world.run([b, a])
    assert rc == 0, world.lines
    calls = world.called()
    assert [c["first_line"] for c in calls] == ["-- a", "-- b"]
    for c in calls:
        assert "--single-transaction" in c["argv"] and "ON_ERROR_STOP=1" in c["argv"]
        assert "lock_timeout=10s" in c["pgoptions"]
    log = world.log.read_text().splitlines()
    assert len(log) == 2 and "APPLIED services/orion-sql-db/manual_migration_a.sql" in log[0]
    assert any("verified: services/orion-sql-db/manual_migration_b.sql is APPLIED" in x for x in world.lines)


def test_two_related_files_apply_in_the_order_they_landed_whatever_their_names(world, monkeypatch):
    """Review, 2026-12-23: sorted by name, each held the other, and no later run could clear it."""
    _set_state(world, tables=["ta"])
    _landed(monkeypatch, 0)
    z = world.add("manual_migration_z.sql", "-- z\n" + HDR + "ALTER TABLE ta ADD COLUMN one text;")
    _landed(monkeypatch, 5)
    a = world.add("manual_migration_a.sql", "-- a\n" + HDR + "ALTER TABLE ta ADD COLUMN two text;")
    assert world.run([a, z]) == 0, world.lines
    assert [c["first_line"] for c in world.called()] == ["-- z", "-- a"]


def test_concurrent_index_file_runs_without_single_transaction(world):
    t = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    i = world.add("manual_migration_b.sql", "-- ORION-MIGRATION-REQUIRED-BY: orion-hub\n"
                                            "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_ta ON ta (id);")
    assert world.run([t, i]) == 0, world.lines
    argvs = [c["argv"] for c in world.called()]
    assert "--single-transaction" in argvs[0]
    assert "--single-transaction" not in argvs[1]


def test_failure_holds_the_file_that_depends_on_it_and_an_unrelated_file_still_runs(world):
    """2026-12-23 03:02Z: an index that timed out held an unrelated column for another service."""
    a = world.add("manual_migration_a.sql", HDR + "-- FAKE-FAIL\nCREATE TABLE ta (id int);")
    b = world.add("manual_migration_b.sql", HDR + "ALTER TABLE ta ADD COLUMN note text;")
    c = world.add("manual_migration_c.sql", "-- c\n" + HDR + "CREATE TABLE tc (id int);")
    assert world.run([a, b, c]) == 1
    assert len(world.called()) == 2 and world.called()[-1]["first_line"] == "-- c"
    text = "\n".join(world.lines)
    assert "lock timeout" in text and "manual_migration_b.sql: HELD, not applied" in text and "both use ta" in text
    assert "verified: services/orion-sql-db/manual_migration_c.sql is APPLIED" in text
    assert "FAILED services/orion-sql-db/manual_migration_a.sql" in world.log.read_text()


def test_rollback_holds_nothing_but_destructive_and_refused_files_hold_later_files(world):
    r = world.add("manual_migration_a_rollback.sql", HDR + "DROP TABLE tz;")
    ok = world.add("manual_migration_b.sql", HDR + "CREATE TABLE tb (id int);")
    assert world.run([r, ok]) == 0, world.lines
    assert len(world.called()) == 1

    world.calls.unlink()
    _set_state(world, tables=["tb", "tz"])   # what it drops is still there
    x = world.add("manual_migration_c.sql", "-- DESTRUCTIVE\n-- ORION-MIGRATION-REQUIRED-BY: none retire\n"
                                            "DROP TABLE tz;")
    after_x = world.add("manual_migration_d.sql", HDR + "CREATE TABLE td (id int);")
    assert world.run([x, after_x]) == 1
    assert world.called() == []
    assert any("HELD, not applied -- manual_migration_c.sql comes first" in ln for ln in world.lines)

    bad = world.add("manual_migration_e.sql", HDR + "CREATE TABLE te (id int); TRUNCATE tb;")
    later = world.add("manual_migration_f.sql", HDR + "ALTER TABLE te ADD COLUMN f int;")
    assert world.run([bad, later]) == 1
    assert world.called() == []
    text = "\n".join(world.lines)
    assert "NOT auto-applied -- not safe to auto-apply: statement not on the allowlist: TRUNCATE tb" in text
    assert "HELD, not applied -- manual_migration_e.sql comes first" in text
    log = world.log.read_text()
    assert "NEEDS-HUMAN services/orion-sql-db/manual_migration_c.sql" in log
    assert "REFUSED services/orion-sql-db/manual_migration_e.sql" in log
    assert "HELD services/orion-sql-db/manual_migration_f.sql" in log


def test_unverifiable_data_file_holds_later_files(world):
    data = world.add("manual_migration_a_seed.sql", "-- ORION-MIGRATION-REQUIRED-BY: none seed\n"
                                                    "INSERT INTO seed (id) VALUES (1) ON CONFLICT DO NOTHING;")
    later = world.add("manual_migration_b.sql", HDR + "ALTER TABLE seed ADD COLUMN b int;")
    assert world.run([data, later]) == 1
    assert world.called() == []
    assert any("UNVERIFIABLE (data" in ln for ln in world.lines)


@pytest.mark.parametrize("spoil, fragment", [
    (lambda w: _git(w.repo, "switch", "-q", "-c", "feat/x"), "not main"),
    (lambda w: (w.repo / "stray.txt").write_text("x"), "uncommitted changes"),
    (lambda w: (_git(w.repo, "commit", "-q", "--allow-empty", "-m", "local only")), "is not origin/main"),
])
def test_only_the_clean_synchronized_main_checkout_writes(world, spoil, fragment):
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    spoil(world)
    assert world.run([a]) == 2
    assert world.called() == []
    assert fragment in world.lines[0]
    # a dry run writes nothing, so it may run anywhere
    assert world.run([a], dry_run=True) == 0


def test_an_untracked_docs_file_does_not_hold_migrations(world):
    """2026-12-24: one stub evidence file held 6 migrations and 38 services."""
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    (world.repo / "docs").mkdir(exist_ok=True)
    (world.repo / "docs" / "kept.md").write_text("tracked")
    _git(world.repo, "add", "docs/kept.md")
    _git(world.repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "doc")
    _git(world.repo, "push", "-q", "origin", "main")
    (world.repo / "docs" / "a stub.json").write_text("{}")  # git quotes this name
    assert world.run([a]) == 0, world.lines
    assert len(world.called()) == 1


def _origin_moves_ahead(w, tmp_path):
    other = tmp_path / "other"
    subprocess.run(["git", "clone", "-q", "-b", "main", str(tmp_path / "origin.git"), str(other)], check=True,
                   capture_output=True)
    _git(other, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "merged")
    _git(other, "push", "-q", "origin", "main")
    _git(w.repo, "fetch", "-q", "origin", "main")


def test_a_pinned_run_applies_after_origin_moved_ahead(world, tmp_path):
    """#3880: a PR merged while the post-pull run waited; main still equals the run's pin, which is
    behind origin/main. The applier writes (same rule as safe_docker_build.sh), unpinned it refuses."""
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    pin = subprocess.run(["git", "-C", str(world.repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=True).stdout.strip()
    _origin_moves_ahead(world, tmp_path)
    assert world.run([a]) == 2 and "is not origin/main" in world.lines[0]
    world.env["ORION_DEPLOY_PINNED_HEAD"] = pin
    assert world.run([a]) == 0, world.lines
    assert len(world.called()) == 1


def test_a_pin_main_has_left_or_origin_never_had_is_refused(world, tmp_path):
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    pin = subprocess.run(["git", "-C", str(world.repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=True).stdout.strip()
    _git(world.repo, "commit", "-q", "--allow-empty", "-m", "local only")  # main moved past the pin
    world.env["ORION_DEPLOY_PINNED_HEAD"] = pin
    assert world.run([a]) == 2 and "is not the run's pinned head" in world.lines[0]
    local = subprocess.run(["git", "-C", str(world.repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                           check=True).stdout.strip()
    world.env["ORION_DEPLOY_PINNED_HEAD"] = local  # equals main, but origin never had it
    assert world.run([a]) == 2 and "not in origin/main's history" in world.lines[0]
    assert world.called() == []


def test_a_linked_worktree_never_writes(world, tmp_path):
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    wt = tmp_path / "wt"
    _git(world.repo, "worktree", "add", "-q", "--detach", str(wt))
    lines = []
    rc = ap.run([a], repo=wt, env=world.env, connect_fn=lambda: _FakeConn(world.state), out=lines.append)
    assert rc == 2 and world.called() == []
    assert "linked worktree" in lines[0]


def test_already_applied_is_skipped(world):
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    world.state.write_text(json.dumps({"tables": ["ta"], "columns": [], "indexes": [], "sequences": []}))
    assert world.run([a]) == 0
    assert world.called() == []
    assert any(x.endswith("manual_migration_a.sql: APPLIED") for x in world.lines)


def test_psql_success_that_the_checker_does_not_confirm_is_unverified(world):
    a = world.add("manual_migration_a.sql", HDR + "-- FAKE-NOOP\nCREATE TABLE ta (id int);")
    assert world.run([a]) == 1
    assert any("NOT verified" in x for x in world.lines)
    assert "UNVERIFIED" in world.log.read_text()


def test_kill_switch_applies_nothing(world):
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    world.env["ORION_POST_PULL_APPLY_MIGRATIONS"] = "0"
    assert world.run([a]) == 0
    assert world.called() == []
    assert "auto-apply OFF" in world.lines[0]


def test_dry_run_applies_nothing(world):
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    assert world.run([a], dry_run=True) == 0
    assert world.called() == []
    assert any("would apply (single transaction" in x for x in world.lines)
    assert not world.log.exists()


def test_unreachable_database_applies_nothing(world):
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")

    def boom():
        raise RuntimeError("could not connect to localhost:55432")

    lines = []
    rc = ap.run([a], repo=world.repo, env=world.env, connect_fn=boom, out=lines.append)
    assert rc == 2 and world.called() == []
    assert "UNKNOWN" in lines[0]


def test_default_command_refuses_when_the_db_container_is_not_on_this_host(world, tmp_path):
    """Host gate, second layer: with the default `docker exec` prefix nothing runs unless
    orion-athena-sql-db is running here (circe has no database)."""
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text("#!/bin/sh\necho \"$*\" >> \"$FAKE_PSQL_CALLS\"\n"
                      "[ \"$1\" = inspect ] && { echo 'Error: No such object' >&2; exit 1; }\nexit 0\n")
    docker.chmod(0o755)
    world.env.pop("ORION_MIGRATION_APPLY_PSQL")
    world.env["PATH"] = f"{bin_dir}:{os.environ['PATH']}"
    assert world.run([a]) == 2
    assert world.calls.read_text().splitlines()[0].startswith("inspect")
    assert len(world.calls.read_text().splitlines()) == 1  # inspect only, never exec
    assert any("is not running on this host" in x for x in world.lines)


def test_default_prefix_passes_lock_timeout_and_writes_the_database_it_reads():
    cmd = ap.default_psql({"ORION_PG_USER": "u", "ORION_PG_DB": "otherdb"})
    assert cmd[:7] == ["docker", "exec", "-u", "postgres", "-i", "-e", f"PGOPTIONS={ap.PGOPTIONS}"]
    assert cmd[-4:] == ["-U", "u", "-d", "otherdb"]
    assert ap.default_psql({})[-4:] == ["-U", "postgres", "-d", "conjourney"]
    assert "lock_timeout=10s" in ap.PGOPTIONS


def test_default_command_refuses_when_the_checker_reads_another_host(world):
    """The default command writes the local container; verification reads ORION_PG_HOST. If those
    differ, "verified" would describe a different database -- refuse instead."""
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    world.env.pop("ORION_MIGRATION_APPLY_PSQL")
    world.env["ORION_PG_HOST"] = "10.9.8.7"
    assert world.run([a]) == 2
    assert world.called() == []
    assert any("refusing to write one database and verify another" in x for x in world.lines)


def test_vision_split_migration_is_applied_not_refused_for_a_prose_script_mention():
    """2026-10-16 live refusal: "its header says to apply it through scripts/undo_vision_split.py".
    The header names that script as the undo tool, not the apply route."""
    from datetime import datetime, timezone
    name = "manual_migration_vision_split_v1.sql"
    files = d.load_files(REPO_ROOT, {}, now=datetime.now(timezone.utc))
    live = d.LiveState(tables=set(), columns=set(), indexes={}, sequences=set())
    result = next(f for f in d.evaluate(files, live).files if f.name == name)
    assert result.header_script is None
    text = (REPO_ROOT / d.MIGRATION_SUBDIR / name).read_text()
    it = ap.classify(f"services/orion-sql-db/{name}", text, result, live_tables=set())
    assert it.action == "apply", it.reason


def test_real_apply_script_migration_is_still_refused_with_its_script():
    from datetime import datetime, timezone
    name = "manual_migration_gpu_pool_stage5_drop_legacy_tables.sql"
    files = d.load_files(REPO_ROOT, {}, now=datetime.now(timezone.utc))
    result = next(f for f in d.evaluate(files, d.LiveState(tables=set(), columns=set(), indexes={},
                                                               sequences=set())).files if f.name == name)
    assert result.header_script == "scripts/gpu_pool_stage5_snapshot_and_drop.sh"
    assert result.apply_command().startswith("scripts/gpu_pool_stage5_snapshot_and_drop.sh")


# ------------------------------------------- a running backup (incident 2026-10-17 ~03:56 UTC)
#
# The nightly pg_dump held AccessShareLocks ~45 min; the apply of
# manual_migration_vision_motion_story_strip_v2.sql hit lock_timeout and its consumers stayed refused
# until it was applied by hand. lock_timeout stays 10s; the applier waits for the backup instead.


class _Clock:
    """Fake time: sleep() advances now(); `on_sleep(n)` may change the fake database."""

    def __init__(self, on_sleep=None):
        self.t, self.sleeps, self.on_sleep = 1000.0, [], on_sleep

    def now(self):
        return self.t

    def sleep(self, secs):
        self.sleeps.append(secs)
        self.t += secs
        if self.on_sleep:
            self.on_sleep(len(self.sleeps))


def _set_state(world, **kw):
    st = json.loads(world.state.read_text())
    st.update(kw)
    world.state.write_text(json.dumps(st))


def _run_clocked(world, paths, clock, **kw):
    kw.setdefault("watch_interval_s", 0.01)
    return world.run(paths, sleep=clock.sleep, clock=clock.now, **kw)


PG_DUMP = [4242, "pg_dump", 2700]


def test_running_backup_is_waited_for_then_the_file_is_applied(world):
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    _set_state(world, backups=[PG_DUMP])
    clock = _Clock(on_sleep=lambda n: n == 2 and _set_state(world, backups=[]))
    rc = _run_clocked(world, [a], clock, poll_s=30)
    assert rc == 0, world.lines
    assert clock.sleeps == [30, 30]
    assert len(world.called()) == 1
    text = "\n".join(world.lines)
    assert "waiting for a running backup (pg_dump pid=4242 running 45m)" in text
    assert "backup finished after a 60s wait" in text
    log = world.log.read_text()
    assert log.index("BACKUP-WAIT services/") < log.index("BACKUP-WAIT-DONE") < log.index("APPLIED ")
    assert "waited=60s" in log


def test_backup_outlasting_the_max_wait_fails_and_holds(world):
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    b = world.add("manual_migration_b.sql", HDR + "CREATE TABLE tb (id int);")
    _set_state(world, backups=[PG_DUMP])
    clock = _Clock()
    rc = _run_clocked(world, [a, b], clock, poll_s=30, max_wait_s=90)
    assert rc == 1
    assert world.called() == []          # nothing ran against the database
    assert sum(clock.sleeps) == 90
    text = "\n".join(world.lines)
    assert "a backup is still running (pg_dump pid=4242 running 45m); waited 90s in total" in text
    assert "HELD, not applied -- manual_migration_a.sql comes first" in text
    log = world.log.read_text()
    assert "BACKUP-WAIT-EXCEEDED services/orion-sql-db/manual_migration_a.sql" in log
    assert "HELD services/orion-sql-db/manual_migration_b.sql" in log


def test_max_wait_comes_from_env_and_defaults_to_90_minutes():
    assert ap.max_backup_wait({}) == 5400
    assert ap.max_backup_wait({ap.MAX_WAIT_ENV: "120"}) == 120
    assert ap.max_backup_wait({ap.MAX_WAIT_ENV: "junk"}) == 5400
    assert ap.max_backup_wait({ap.MAX_WAIT_ENV: "-5"}) == 0


def test_lock_timeout_behind_a_backup_is_retried_then_applied(world):
    a = world.add("manual_migration_a.sql", HDR + "-- FAKE-LOCK-FAIL\nCREATE TABLE ta (id int);")
    _set_state(world, blockers=[[4242, "pg_dump"]], lock_fail_first=1)
    clock = _Clock()
    rc = _run_clocked(world, [a], clock, backoff_s=(5, 10, 20))
    assert rc == 0, world.lines
    calls = world.called()
    assert len(calls) == 2
    assert all(c["appname"] == ap.APP_NAME for c in calls)
    assert all("lock_timeout=10s" in c["pgoptions"] for c in calls)  # never raised
    assert clock.sleeps == [5]
    text = "\n".join(world.lines)
    assert "lock timeout behind a backup (pg_dump pid=4242); retry 1/3 in 5s" in text
    log = world.log.read_text()
    assert "RETRY services/orion-sql-db/manual_migration_a.sql" in log and "attempt=1/3" in log
    assert "retries=1" in log.splitlines()[-1] and "APPLIED" in log.splitlines()[-1]


def test_lock_timeout_behind_a_backup_gives_up_after_the_retries(world):
    a = world.add("manual_migration_a.sql", HDR + "-- FAKE-LOCK-FAIL\nCREATE TABLE ta (id int);")
    b = world.add("manual_migration_b.sql", HDR + "CREATE TABLE tb (id int);")
    _set_state(world, blockers=[[4242, "pg_dump"]], lock_fail_first=99)
    clock = _Clock()
    rc = _run_clocked(world, [a, b], clock, backoff_s=(5, 10, 20))
    assert rc == 1
    assert len(world.called()) == 4         # first try + 3 retries; b never ran
    assert clock.sleeps == [5, 10, 20]
    assert "after 3 retries; giving up" in "\n".join(world.lines)
    log = world.log.read_text()
    assert log.count("RETRY ") == 3 and "FAILED services/orion-sql-db/manual_migration_a.sql" in log
    assert "HELD services/orion-sql-db/manual_migration_b.sql" in log


def test_lock_timeout_behind_a_non_backup_session_fails_at_once_as_before(world):
    a = world.add("manual_migration_a.sql", HDR + "-- FAKE-LOCK-FAIL\nCREATE TABLE ta (id int);")
    b = world.add("manual_migration_b.sql", HDR + "ALTER TABLE ta ADD COLUMN note text;")
    _set_state(world, blockers=[[77, "orion-sql-writer", "orion_hub", "idle in transaction", 95]], lock_fail_first=99)
    clock = _Clock()
    assert _run_clocked(world, [a, b], clock) == 1
    assert len(world.called()) == 1 and clock.sleeps == []
    text = "\n".join(world.lines)
    who = "orion-sql-writer pid=77 user=orion_hub state=idle in transaction transaction_age=95s"
    assert f"blocker: {who} -- not a backup, not retried" in text
    assert "FAILED; later files that depend on it are held" in text
    log = world.log.read_text()
    assert "RETRY" not in log and f"blocker={who}" in log  # 2026-12-23: the log could not say who held the lock


def test_lock_timeout_behind_a_backup_and_another_session_is_not_retried(world):
    a = world.add("manual_migration_a.sql", HDR + "-- FAKE-LOCK-FAIL\nCREATE TABLE ta (id int);")
    _set_state(world, blockers=[[4242, "pg_dump"], [77, "psql"]], lock_fail_first=99)
    assert _run_clocked(world, [a], _Clock()) == 1
    assert len(world.called()) == 1


def test_lock_timeout_with_no_blocker_seen_is_not_retried(world):
    a = world.add("manual_migration_a.sql", HDR + "-- FAKE-LOCK-FAIL\nCREATE TABLE ta (id int);")
    _set_state(world, lock_fail_first=99)
    assert _run_clocked(world, [a], _Clock()) == 1
    assert len(world.called()) == 1
    assert "blocker: no blocker seen" in "\n".join(world.lines)


def test_file_without_a_transaction_wrapper_is_not_retried(world):
    """A CONCURRENTLY file may have committed statements before the timeout; re-running it is not
    the same file any more."""
    t = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    i = world.add("manual_migration_b.sql", HDR + "-- FAKE-LOCK-FAIL\nCREATE TABLE tb (id int);\n"
                  "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_ta ON ta (id);")
    _set_state(world, blockers=[[4242, "pg_dump"]], lock_fail_first=99)
    assert _run_clocked(world, [t, i], _Clock()) == 1
    assert len(world.called()) == 2
    assert "ran without a transaction wrapper" in "\n".join(world.lines)


def test_defer_if_backup_never_waits_and_exits_3(world):
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    b = world.add("manual_migration_b.sql", HDR + "CREATE TABLE tb (id int);")
    _set_state(world, backups=[PG_DUMP])
    clock = _Clock()
    assert _run_clocked(world, [a, b], clock, defer_if_backup=True) == ap.EXIT_DEFERRED
    assert world.called() == [] and clock.sleeps == []
    text = "\n".join(world.lines)
    assert "DEFERRED until it finishes" in text
    assert "manual_migration_b.sql: DEFERRED behind manual_migration_a.sql" in text
    log = world.log.read_text()
    assert "DEFERRED services/orion-sql-db/manual_migration_a.sql" in log
    assert "DEFERRED services/orion-sql-db/manual_migration_b.sql" in log


def test_defer_if_backup_defers_a_backup_blocked_lock_timeout(world):
    a = world.add("manual_migration_a.sql", HDR + "-- FAKE-LOCK-FAIL\nCREATE TABLE ta (id int);")
    _set_state(world, blockers=[[4242, "pg_dump"]], lock_fail_first=99)
    clock = _Clock()
    assert _run_clocked(world, [a], clock, defer_if_backup=True) == ap.EXIT_DEFERRED
    assert len(world.called()) == 1 and clock.sleeps == []


def test_defer_if_backup_without_a_backup_applies_normally(world):
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    assert _run_clocked(world, [a], _Clock(), defer_if_backup=True) == 0
    assert len(world.called()) == 1


def test_an_earlier_refusal_wins_over_a_deferral_only_for_a_file_that_depends_on_it(world):
    r = world.add("manual_migration_a.sql", HDR + "DELETE FROM t;")
    b = world.add("manual_migration_b.sql", HDR + "ALTER TABLE t ADD COLUMN note text;")
    _set_state(world, backups=[PG_DUMP])
    assert _run_clocked(world, [r, b], _Clock(), defer_if_backup=True) == 1
    c = world.add("manual_migration_c.sql", HDR + "CREATE TABLE tc (id int);")
    assert _run_clocked(world, [r, b, c], _Clock(), defer_if_backup=True) == ap.EXIT_DEFERRED
    assert world.called() == []


# ------------------------------------------- what a stuck file holds, and index-only files (2026-12-23)


def _hold(stuck, later, stuck_name="manual_migration_a.sql"):
    return ap.hold_reason(ap.Item(rel=stuck_name, name=stuck_name, text=stuck),
                          ap.Item(rel="b", name="manual_migration_b.sql", text=later))


@pytest.mark.parametrize("stuck, later, fragment", [
    ("CREATE TABLE ta (id int);", "CREATE TABLE tb (id int);", ""),
    ("CREATE TABLE ta (id int);", "ALTER TABLE ta ADD COLUMN x int;", "both use ta"),
    ("CREATE TABLE ta (id int);", "CREATE TABLE tb (id int REFERENCES public.ta (id));", "both use ta"),
    ("CREATE TABLE tb (id int REFERENCES ta (id));", "ALTER TABLE ta ADD COLUMN x int;", "both use ta"),
    ("CREATE INDEX CONCURRENTLY IF NOT EXISTS ix ON ta (id);", "COMMENT ON INDEX ix IS 'x';", "both use ix"),
    ("CREATE TABLE ta (id int);", "-- needs manual_migration_a.sql\nCREATE TABLE tb (id int);", "names it"),
    ("CREATE TABLE ta (id int);", "-- unlike ta\nCREATE TABLE tb (id int);", ""),          # a comment is not a use
    ("-- DESTRUCTIVE\nDROP TABLE tz;", "CREATE TABLE tb (id int);", "DESTRUCTIVE"),
    ("DO $$ BEGIN EXECUTE 'DROP TABLE tb'; END $$;", "CREATE TABLE tb (id int);", "EXECUTE"),
    ("SELECT do_something();", "CREATE TABLE tb (id int);", "a statement it cannot read"),
    ("\\i other.sql\nCREATE TABLE ta (id int);", "CREATE TABLE tb (id int);", "meta-command"),
    ("DROP TABLE ta CASCADE;", "CREATE TABLE tb (id int);", "CASCADE"),
    ("CREATE TABLE ta (id int);", "SELECT do_something();", "this file touches cannot be read"),
    ("INSERT INTO ta (id) SELECT do_something();", "CREATE TABLE tb (id int);", "a call to do_something()"),
    ("INSERT INTO ta (id, n) SELECT coalesce(max(id), 0) + 1, lower('X') FROM ta;", "CREATE TABLE tb (id int);", ""),
    ("ALTER TABLE ta ALTER COLUMN id SET DEFAULT nextval('public.s1');", "CREATE SEQUENCE IF NOT EXISTS s1;", "both use s1"),
    ("CREATE SEQUENCE s1;", "CREATE TABLE tb (id int DEFAULT nextval('s1'::regclass));", "both use s1"),
    ("GRANT SELECT ON tc, public.ta TO x;", "ALTER TABLE ta ADD COLUMN x int;", "both use ta"),
    ("GRANT SELECT, INSERT, UPDATE ON told TO x;", "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix ON tb (id);", ""),
    ("INSERT INTO told (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET id = 2;", "ALTER TABLE tb ALTER COLUMN c SET DEFAULT 1;", ""),
    ("COMMENT ON COLUMN told.created_at IS 'x';", "CREATE TABLE tb (created_at timestamptz);", ""),
    ("COMMENT ON COLUMN gpu_pool.ta.id IS 'x';", "ALTER TABLE gpu_pool.ta ADD COLUMN x int;", "both use ta"),
    ("UPDATE gpu_pool.ta SET id = 1;", "ALTER TABLE gpu_pool.tb ADD COLUMN x int;", ""),
    ("INSERT INTO ta (id) SELECT 1 WHERE NOT EXISTS (SELECT 1 FROM ta);", "CREATE TABLE tb (id int);", ""),
    ("GRANT SELECT ON ALL TABLES IN SCHEMA public TO x;", "CREATE TABLE tb (id int);", "ON ALL TABLES IN SCHEMA"),
])
def test_a_stuck_file_holds_only_what_depends_on_it(stuck, later, fragment):
    why = _hold(stuck, later)
    assert (fragment in why) if fragment else why == "", why


def test_a_held_file_holds_in_the_same_way(world):
    a = world.add("manual_migration_a.sql", HDR + "-- FAKE-FAIL\nCREATE TABLE ta (id int);")
    b = world.add("manual_migration_b.sql", HDR + "CREATE TABLE tb (id int, a int REFERENCES ta (id));")
    c = world.add("manual_migration_c.sql", HDR + "ALTER TABLE tb ADD COLUMN x int;")
    assert world.run([a, b, c]) == 1
    assert len(world.called()) == 1
    assert "manual_migration_c.sql: HELD, not applied -- manual_migration_b.sql comes first" in "\n".join(world.lines)


_IX = "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_ta ON ta (id);"


def test_index_only_file_is_retried_behind_an_ordinary_session(world):
    _set_state(world, tables=["ta"], blockers=[[77, "psql"]], lock_fail_first=1)
    i = world.add("manual_migration_a.sql", HDR + "-- FAKE-LOCK-FAIL\n" + _IX)
    clock = _Clock()
    assert _run_clocked(world, [i], clock, backoff_s=(5, 10, 20)) == 0, world.lines
    assert clock.sleeps == [5] and len(world.called()) == 2
    log = world.log.read_text()
    assert "RETRY " in log and "blocker=psql pid=77" in log and "APPLIED " in log


@pytest.mark.parametrize("text, expect", [
    (_IX, [("ix_ta", "public", "ta")]),
    ("CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS u ON gpu_pool.tb (id);\n" + _IX,
     [("u", "gpu_pool", "tb"), ("ix_ta", "public", "ta")]),
    ("CREATE INDEX CONCURRENTLY ix_ta ON ta (id);", []),       # a second run would fail on the name
    ("CREATE INDEX IF NOT EXISTS ix_ta ON ta (id);", []),
    (_IX + "\nCREATE TABLE tb (id int);", []),
])
def test_index_only(text, expect):
    assert ap.index_only(text) == expect


@pytest.mark.parametrize("row, applies, fragment", [
    (["public.ix_ta", False, False], True, "dropping the half-built (INVALID) index first: public.ix_ta"),
    (["public.ix_ta", True, False], False, "another session is building an index"),
    (["public.ix_ta", False, True], False, "a constraint uses it"),
])
def test_an_invalid_leftover_is_dropped_only_when_nothing_uses_it(world, row, applies, fragment):
    _set_state(world, tables=["ta"], leftovers=[row])
    i = world.add("manual_migration_a.sql", HDR + _IX)
    assert _run_clocked(world, [i], _Clock()) == (0 if applies else 1), world.lines
    assert fragment in "\n".join(world.lines)
    assert [c["first_line"] for c in world.called()] == (
        ["DROP INDEX CONCURRENTLY IF EXISTS public.ix_ta;"] if applies else [])


# --- the second run: its list no longer has the file that stopped the first one

_NEEDS_TA = HDR + "ALTER TABLE ta ADD COLUMN note text;"
_MIND = "-- ORION-MIGRATION-REQUIRED-BY: orion-mind\n"


def _unapplied(world, *services):
    return ap.unapplied_for(world.repo, list(services), connect_fn=lambda: _FakeConn(world.state), env=world.env)


@pytest.mark.parametrize("stuck, live", [
    ("-- DESTRUCTIVE\n-- ORION-MIGRATION-REQUIRED-BY: none by hand\nALTER TABLE told RENAME TO ta;", ["told"]),
    (_MIND + "ALTER TABLE ta ADD COLUMN kind text;\nALTER TABLE ta ALTER COLUMN id TYPE bigint;", ["ta"]),   # refused
    (_MIND + "ALTER TABLE ta ALTER COLUMN id TYPE bigint;", ["ta"]),   # the schema cannot show whether it ran
    ("-- ORION-MIGRATION-REQUIRED-BY: none seed\nUPDATE ta SET id = 1;", ["ta"]),
    (_MIND + "DO $$ BEGIN EXECUTE 'DROP TABLE x'; END $$;\nALTER TABLE told ADD COLUMN kind text;", ["ta", "told"]),
])
def test_a_held_file_stays_held_in_the_next_run_that_does_not_list_the_stuck_one(world, stuck, live):
    _set_state(world, tables=live)
    a = world.add("manual_migration_a.sql", stuck)
    b = world.add("manual_migration_b.sql", _NEEDS_TA)
    assert world.run([a, b]) == 1
    assert world.called() == [], world.lines
    # What --services 'orion-hub' lists: b alone, and it says which file it waits for.
    [(rel, why)] = _unapplied(world, "orion-hub").items()
    assert rel == b and "waits for manual_migration_a.sql" in why
    for _ in range(2):
        assert world.run([b]) == 1
        assert world.called() == [], world.lines
        assert "HELD, not applied -- manual_migration_a.sql comes first" in "\n".join(world.lines)


def test_an_unapplied_file_from_an_earlier_pull_holds_without_the_log(world):
    _set_state(world, tables=["told"])
    world.add("manual_migration_a.sql", "-- DESTRUCTIVE\nALTER TABLE told RENAME TO ta;")
    b = world.add("manual_migration_b.sql", _NEEDS_TA)
    assert world.run([b]) == 1 and world.called() == []
    # Once the rename is live, the DESTRUCTIVE file is done and holds nothing, listed or not.
    _set_state(world, tables=["ta"])
    assert world.run([f"{d.MIGRATION_SUBDIR}/manual_migration_a.sql", b]) == 0, world.lines
    assert "already done (APPLIED)" in "\n".join(world.lines)
    assert len(world.called()) == 1


def test_every_file_a_held_file_waits_for_is_remembered(world):
    """c waits for a and for b. A person runs a. The schema cannot show that b never ran, so the log must."""
    _set_state(world, tables=["ta"])
    a = world.add("manual_migration_a.sql", _MIND + "ALTER TABLE ta ADD COLUMN kind text;\nTRUNCATE ta;")
    b = world.add("manual_migration_b.sql", "-- ORION-MIGRATION-REQUIRED-BY: none by hand\nUPDATE ta SET id = 1;")
    c = world.add("manual_migration_c.sql", _NEEDS_TA)
    assert world.run([a, b, c]) == 1
    _set_state(world, columns=["ta.kind"])
    assert world.run([c]) == 1 and world.called() == [], world.lines
    assert "manual_migration_b.sql comes first" in "\n".join(world.lines)


def test_a_backup_that_outlasts_the_wait_does_not_hide_the_real_blocker(world):
    _set_state(world, tables=["ta"], backups=[PG_DUMP])
    b = world.add("manual_migration_a.sql", "-- ORION-MIGRATION-REQUIRED-BY: none by hand\nUPDATE ta SET id = 1;")
    x = world.add("manual_migration_b.sql", HDR + "CREATE TABLE tx (id int);")
    c = world.add("manual_migration_c.sql", _NEEDS_TA)
    assert _run_clocked(world, [b, x, c], _Clock(), max_wait_s=0) == 1
    assert ap.held_before(world.log) == {"manual_migration_c.sql": {"manual_migration_a.sql"}}


def test_a_drop_that_never_ran_is_not_called_done_when_a_later_file_makes_the_table_again(world):
    _set_state(world, tables=["tz"])
    a = world.add("manual_migration_a.sql", "-- DESTRUCTIVE\nDROP TABLE IF EXISTS tz;")
    b = world.add("manual_migration_b.sql", HDR + "CREATE TABLE IF NOT EXISTS tz (id int, k text);\n"
                  "ALTER TABLE tz ADD COLUMN IF NOT EXISTS k text;")
    for paths in ([a, b], [b]):
        assert world.run(paths) == 1 and world.called() == [], world.lines
        assert "already done" not in "\n".join(world.lines)
    # The drop ran, then b: with b applied, tz being there says nothing about the drop. It holds nothing new.
    _set_state(world, tables=[])
    assert world.run([a, b]) == 0, world.lines
    later = world.add("manual_migration_c.sql", HDR + "ALTER TABLE tz ADD COLUMN IF NOT EXISTS m text;")
    assert world.run([later]) == 0, world.lines


def test_a_destructive_file_that_also_changes_data_is_never_called_done(world):
    a = world.add("manual_migration_a.sql", "-- DESTRUCTIVE\nDROP TABLE IF EXISTS tz;\nDELETE FROM ta;")
    b = world.add("manual_migration_b.sql", _NEEDS_TA)
    _set_state(world, tables=["ta"])
    assert world.run([a, b]) == 1 and world.called() == []


_DROP_TZ = "-- DESTRUCTIVE\n-- ORION-MIGRATION-REQUIRED-BY: none by hand\nDROP TABLE IF EXISTS tz;"


def test_a_finished_drop_stays_done_when_the_next_file_got_only_half_way(world):
    """b made tz again and then its index failed. Running the drop once more would lose the new table."""
    _set_state(world, tables=[])   # a person already ran the drop
    a = world.add("manual_migration_a.sql", _DROP_TZ)
    b = world.add("manual_migration_b.sql", HDR + "-- FAKE-LOCK-FAIL\nCREATE TABLE IF NOT EXISTS tz (id int);\n"
                  "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_tz ON tz (id);")
    _set_state(world, lock_fail_first=1)
    assert world.run([b]) == 1 and len(world.called()) == 1, world.lines
    _set_state(world, tables=["tz"])   # its table committed before the index failed
    assert _unapplied(world, "orion-hub") == {b: ""}
    assert world.run([a, b]) == 0, world.lines
    assert "already done (APPLIED)" in "\n".join(world.lines)
    assert len(world.called()) == 2
    assert world.log.read_text().count(" DONE ") == 1


def test_a_hold_behind_a_drop_ends_when_the_drop_is_seen_done(world):
    _set_state(world, tables=["tz"])
    a = world.add("manual_migration_a.sql", _DROP_TZ)
    b = world.add("manual_migration_b.sql", HDR + "CREATE TABLE IF NOT EXISTS tz (id int);")
    c = world.add("manual_migration_c.sql", _MIND + "CREATE TABLE tc (id int);")
    assert world.run([a, b, c]) == 1 and world.called() == []
    _set_state(world, tables=[])   # a person runs a
    assert world.run(list(_unapplied(world, "orion-hub"))) == 0, world.lines   # b makes tz again
    assert _unapplied(world, "orion-mind") == {c: ""}
    assert world.run([c]) == 0, world.lines


def test_a_hold_behind_an_ordinary_file_ends_when_that_file_is_seen_done(world):
    _set_state(world, tables=["ta"])
    a = world.add("manual_migration_a.sql", _MIND + "ALTER TABLE ta ADD COLUMN kind text;\nTRUNCATE ta;")   # refused
    b = world.add("manual_migration_b.sql", _NEEDS_TA)
    assert world.run([a, b]) == 1
    assert ap.held_before(world.log) == {"manual_migration_b.sql": {"manual_migration_a.sql"}}
    _set_state(world, columns=["ta.kind"])   # a person runs a
    for _ in range(2):
        assert world.run([a]) == 0, world.lines
        assert ap.held_before(world.log) == {}
    assert world.log.read_text().count(" DONE ") == 1


def test_a_drop_nobody_saw_done_warns_before_it_is_run_again(world):
    """tz is there: the old one (the drop never ran) or b's new one. Only a person can tell, so b waits."""
    _set_state(world, tables=["tz"])
    world.add("manual_migration_a.sql", _DROP_TZ)
    b = world.add("manual_migration_b.sql", HDR + "CREATE TABLE IF NOT EXISTS tz (id int);\n"
                  "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_tz ON tz (id);")
    assert world.run([b]) == 1 and world.called() == []
    warning = "if manual_migration_a.sql already ran, do NOT run it again: it drops tz"
    assert warning in "\n".join(world.lines)
    assert warning in _unapplied(world, "orion-hub")[b]


def test_a_done_line_ends_earlier_holds_and_covers_only_the_text_it_saw(tmp_path):
    log = tmp_path / "log"
    hold = "t HELD services/orion-sql-db/{}.sql head=1 host=h behind=a.sql why=both use ta\n"
    log.write_text(hold.format("b") + "t DONE services/orion-sql-db/a.sql head=1 host=h text=abc123\n" + hold.format("c"))
    assert ap.held_before(log) == {"c.sql": {"a.sql"}}
    assert ap.done_before(log) == {("a.sql", "abc123")}
    assert ap.done_before(tmp_path / "none") == set()


def test_an_edited_drop_is_judged_again(world):
    _set_state(world, tables=["ty"])
    a = world.add("manual_migration_a.sql", _DROP_TZ)
    assert world.run([a]) == 0
    assert world.run([a]) == 0
    assert "its text has changed" not in "\n".join(world.lines)
    world.add("manual_migration_a.sql", _DROP_TZ + "\nDROP TABLE IF EXISTS ty;")
    assert world.run([a]) == 1
    said = "\n".join(world.lines)
    assert "already done" not in said
    assert "manual_migration_a.sql was seen done, but its text has changed since" in said


def test_an_edited_drop_that_is_not_in_this_pull_is_named_until_it_is_seen_done_again(world):
    a = world.add("manual_migration_a.sql", _DROP_TZ)
    b = world.add("manual_migration_b.sql", HDR + "CREATE TABLE IF NOT EXISTS tb (id bigint);")
    assert world.run([a]) == 0
    world.add("manual_migration_a.sql", _DROP_TZ + "\n-- a note")
    world.lines.clear()
    world.run([b])
    assert "manual_migration_a.sql was seen done, but its text has changed since" in "\n".join(world.lines)
    world.lines.clear()
    world.run([b])   # the new text is done too, and has its own DONE line now
    assert "its text has changed" not in "\n".join(world.lines)


def test_a_dry_run_writes_no_done_line(world):
    a = world.add("manual_migration_a.sql", _DROP_TZ)
    assert world.run([a], dry_run=True) == 0
    assert not world.log.exists()


@pytest.mark.parametrize("sql", [
    "DROP TABLE IF EXISTS tz;\nCREATE TABLE tz (id bigint);",
    "ALTER TABLE tz DROP COLUMN k;\nALTER TABLE tz ADD COLUMN k int;",
    "DROP INDEX IF EXISTS ix_gone;\nALTER TABLE tz ALTER COLUMN id TYPE bigint;",
    "ALTER TABLE tz DROP COLUMN IF EXISTS gone, ALTER COLUMN id TYPE bigint;",
    "DROP INDEX IF EXISTS ix_gone;\nALTER TABLE tz DROP CONSTRAINT tz_pkey;",
    "DROP INDEX IF EXISTS ix_gone;\nDROP VIEW tz_view;",
    "DROP INDEX IF EXISTS ix_gone;\nDROP SCHEMA s CASCADE;",
    "DROP INDEX IF EXISTS ix_gone;\nTRUNCATE tz;",
    "DROP INDEX IF EXISTS ix_gone;\n\\i other.sql",
])
def test_a_destructive_file_the_catalog_cannot_vouch_for_is_not_called_done(world, sql):
    _set_state(world, tables=["tz"], columns=["tz.id", "tz.k"])
    a = world.add("manual_migration_a.sql", "-- DESTRUCTIVE\n" + sql)
    b = world.add("manual_migration_b.sql", HDR + "ALTER TABLE tz ADD COLUMN note text;")
    for paths in ([a, b], [b]):
        assert world.run(paths) == 1 and world.called() == [], world.lines
        assert "already done" not in "\n".join(world.lines)
    assert " DONE " not in world.log.read_text()


@pytest.mark.parametrize("extra", ["SET lock_timeout = '5s';\n", "BEGIN TRANSACTION;\n", "\\echo dropping tz\n",
                                   "COMMENT ON TABLE q IS 'x';\n"])
def test_a_harmless_statement_beside_a_drop_does_not_hide_that_it_ran(world, extra):
    a = world.add("manual_migration_a.sql", _DROP_TZ.replace("DROP", extra + "DROP"))
    assert world.run([a]) == 0, world.lines
    assert "already done (APPLIED)" in "\n".join(world.lines)


def test_a_search_path_change_does_hide_it():
    assert ap.leaves_no_trace("SET search_path = other;\nDROP TABLE IF EXISTS tz;")


@pytest.mark.parametrize("make, drop", [
    ("CREATE TABLE ta (id int);\nCREATE TABLE tb (id int);", "DROP TABLE IF EXISTS ta;"),
    ("CREATE TABLE ta (id int, k text);", "ALTER TABLE ta DROP COLUMN IF EXISTS k;"),
])
def test_a_drop_is_not_done_while_the_file_that_makes_its_object_has_not_run(world, monkeypatch, make, drop):
    _landed(monkeypatch, 1)
    z = world.add("manual_migration_z.sql", HDR + make)
    _landed(monkeypatch, 2)
    a = world.add("manual_migration_a.sql", "-- DESTRUCTIVE\n" + drop)
    assert world.run([z, a]) == 1
    assert len(world.called()) == 1 and " DONE " not in world.log.read_text(), world.lines
    assert "already done" not in "\n".join(world.lines)


@pytest.mark.parametrize("make, drop, live, left", [
    # DROP COLUMN takes its index along, so the maker looks unapplied.
    ("CREATE TABLE ta (id int);\nALTER TABLE ta ADD COLUMN k text;\nCREATE INDEX ix_k ON ta (k);",
     "ALTER TABLE ta DROP COLUMN k;", dict(tables=["ta"], columns=["ta.k"], indexes=["ix_k"]), dict(tables=["ta"])),
    ("CREATE TABLE ta (id int);", "ALTER TABLE IF EXISTS ta RENAME TO ta_old;", dict(tables=["ta"]), dict(tables=["ta_old"])),
    ("DO $$ BEGIN IF true THEN CREATE TABLE ta (id int); CREATE TABLE tb (id int); END IF; END $$;", "DROP TABLE ta;",
     dict(tables=["ta", "tb"]), dict(tables=["tb"])),
])
def test_a_drop_that_makes_its_maker_look_unapplied_is_still_seen_done(world, monkeypatch, make, drop, live, left):
    empty = dict(tables=[], columns=[], indexes=[])
    _set_state(world, **{**empty, **live})
    _landed(monkeypatch, 1)
    world.add("manual_migration_x.sql", _MIND + make)
    _landed(monkeypatch, 2)
    a = world.add("manual_migration_a.sql", "-- DESTRUCTIVE\n" + drop)
    _landed(monkeypatch, 3)
    c = world.add("manual_migration_c.sql", HDR + "CREATE TABLE tc (id int);")
    assert world.run([a, c]) == 1 and world.called() == []
    _set_state(world, **{**empty, **left})   # a person runs a
    assert _unapplied(world, "orion-hub") == {c: ""}
    assert world.run([a, c]) == 0, world.lines
    assert world.log.read_text().count(" SEEN ") == 1


def test_a_table_this_run_made_is_seen_live_before_a_person_drops_it(world, monkeypatch):
    _landed(monkeypatch, 1)
    z = world.add("manual_migration_z.sql", HDR + "CREATE TABLE ta (id int);\nCREATE TABLE tb (id int);")
    _landed(monkeypatch, 2)
    a = world.add("manual_migration_a.sql", "-- DESTRUCTIVE\nDROP TABLE IF EXISTS ta;")
    assert world.run([z, a]) == 1
    assert " SEEN " in world.log.read_text() and "live=table:ta" in world.log.read_text()


@pytest.mark.parametrize("sql", ["\\echo now \\\\ TRUNCATE tz;\nDROP TABLE IF EXISTS gone;",
                                 "/* old:\n\\echo hi */\nTRUNCATE tz;\nDROP TABLE IF EXISTS gone;"])
def test_an_echo_line_cannot_hide_a_statement(sql):
    assert ap.leaves_no_trace(sql)


def test_a_drop_of_a_renamed_table_is_not_done_before_the_rename(world):
    _set_state(world, tables=["t"])
    a = world.add("manual_migration_a.sql", "-- DESTRUCTIVE\nALTER TABLE t RENAME TO t_old;")
    b = world.add("manual_migration_b.sql", "-- DESTRUCTIVE\nDROP TABLE t_old;")
    assert world.run([a, b]) == 1
    assert "already done" not in "\n".join(world.lines) and " DONE " not in world.log.read_text()
    _set_state(world, tables=["t_old"])   # a person runs a; b still has to run
    assert world.run([a, b]) == 1
    assert [ln.split()[2] for ln in world.log.read_text().splitlines() if " DONE " in ln] == [a]


def test_a_table_rebuild_that_never_ran_holds_what_uses_the_new_table(world):
    """The checker calls the rename superseded because c drops t_old later. Nothing has run."""
    _set_state(world, tables=["t"])
    paths = [world.add(f"manual_migration_{n}.sql", sql) for n, sql in (
        ("a", "-- DESTRUCTIVE\nALTER TABLE t RENAME TO t_old;"),
        ("b", HDR + "CREATE TABLE IF NOT EXISTS t (id int, k text);"),
        ("c", "-- DESTRUCTIVE\nDROP TABLE t_old;"),
        ("d", HDR + "ALTER TABLE t ADD COLUMN y int;"))]
    assert world.run(paths) == 1 and world.called() == [], world.lines
    assert " DONE " not in world.log.read_text()


def test_a_file_that_says_it_is_superseded_still_holds_nothing(world):
    _set_state(world, tables=["t", "tz"])
    a = world.add("manual_migration_a.sql", "-- DESTRUCTIVE\n-- ORION-MIGRATION-SUPERSEDED-BY: manual_migration_b.sql\n"
                  "DROP TABLE tz;")
    b = world.add("manual_migration_b.sql", HDR + "ALTER TABLE t ADD COLUMN y int;")
    assert world.run([a, b]) == 0, world.lines
    assert len(world.called()) == 1


def test_a_half_built_index_is_not_done(world, monkeypatch):
    _set_state(world, tables=["t"], indexes=["ix_new"])
    monkeypatch.setattr(d, "load_live_state", lambda conn: d.LiveState({"t"}, set(), {"ix_new": False}, set()))
    a = world.add("manual_migration_a.sql", "-- DESTRUCTIVE\nDROP INDEX CONCURRENTLY IF EXISTS ix_old;\n"
                  "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_new ON t (id);")
    b = world.add("manual_migration_b.sql", HDR + "ALTER TABLE t ADD COLUMN y int;")
    for paths in ([a, b], [b]):
        assert world.run(paths) == 1 and world.called() == [], world.lines
    assert " DONE " not in world.log.read_text()


@pytest.mark.parametrize("sql, why", [
    ("DROP TABLE IF EXISTS tz;\nCREATE TABLE tz (id bigint);", "a second run can lose data"),
    ("DELETE FROM tz;", "it changes data"),
])
def test_a_hold_behind_a_file_that_must_not_run_twice_says_so(world, sql, why):
    _set_state(world, tables=["tz"])
    a = world.add("manual_migration_a.sql", "-- DESTRUCTIVE\n" + sql)
    b = world.add("manual_migration_b.sql", HDR + "CREATE TABLE tb (id int);")
    for paths in ([a, b], [b]):
        assert world.run(paths) == 1
        said = "\n".join(world.lines)
        assert "comes first and may already have run" in said
        assert "if manual_migration_a.sql already ran, do NOT run it again" in said and why in said


def test_one_name_in_two_schemas_counts_as_one_object(world):
    """On purpose: it can hold a file that need not wait, never the reverse."""
    a = world.add("manual_migration_a.sql", _MIND + "-- FAKE-LOCK-FAIL\nCREATE TABLE gpu_pool.foo (id int);")
    b = world.add("manual_migration_b.sql", HDR + "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_foo ON public.foo (id);")
    _set_state(world, lock_fail_first=1)
    assert world.run([a, b]) == 1 and len(world.called()) == 1
    assert "both use foo" in "\n".join(world.lines)


def test_the_real_destructive_files_can_be_seen_done():
    files = [f for f in d.load_files(REPO_ROOT, {}) if d.is_destructive(f.text)]
    assert files and [f.name for f in files if ap.leaves_no_trace(f.text)] == []


def test_an_old_file_nobody_can_check_does_not_stop_every_later_pull(world):
    """A data file that ran long ago, and an old unapplied file with an unreadable reach."""
    _set_state(world, tables=["ta"])
    world.add("manual_migration_a.sql", "-- ORION-MIGRATION-REQUIRED-BY: none seed\nUPDATE ta SET id = 1;")
    world.add("manual_migration_b.sql", "-- DESTRUCTIVE\nDELETE FROM ta;")
    world.add("manual_migration_c.sql", _MIND + "DO $$ BEGIN PERFORM 1; END $$;\nCREATE TABLE tc (id int);")
    later = world.add("manual_migration_d.sql", _NEEDS_TA)
    assert world.run([later]) == 0, world.lines
    assert len(world.called()) == 1


def test_a_failed_file_of_another_service_is_tried_again_first(world):
    """a is orion-mind's, and b is Hub's and needs a. Hub's own finishing run must carry both."""
    a = world.add("manual_migration_a.sql", _MIND + "-- FAKE-LOCK-FAIL\nCREATE TABLE ta (id int);")
    b = world.add("manual_migration_b.sql", _NEEDS_TA)
    _set_state(world, lock_fail_first=1)
    assert world.run([a, b]) == 1
    listed = _unapplied(world, "orion-hub")
    assert list(listed) == [a, b] and listed[a] == "" and "both use ta" in listed[b]
    assert world.run(list(listed)) == 0, world.lines
    assert _unapplied(world, "orion-hub") == {}


def test_a_hold_behind_a_backup_is_not_remembered(tmp_path):
    log = tmp_path / "log"
    log.write_text("t HELD services/orion-sql-db/b.sql head=1 host=h behind=a.sql why=a backup is still running\n"
                   "t HELD services/orion-sql-db/c.sql head=1 host=h behind=a.sql why=both use ta\n"
                   "t HELD services/orion-sql-db/d.sql head=1 host=h behind=a.sql\n")
    assert ap.held_before(log) == {"c.sql": {"a.sql"}}   # d: before the rule, every later file was held
    assert ap.held_before(tmp_path / "none") == {}


def test_unapplied_for_names_the_files_that_keep_a_service_refused(world):
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    world.add("manual_migration_b.sql", "-- ORION-MIGRATION-REQUIRED-BY: orion-mind\nCREATE TABLE tb (id int);")

    def ask(*services):
        return list(_unapplied(world, *services))

    assert ask("orion-hub") == [a]
    assert ask("orion-recall") == []
    _set_state(world, tables=["ta"])
    assert ask("orion-hub") == []
    assert world.called() == []


def test_a_deferred_file_keeps_exit_3_when_a_later_file_is_refused(world):
    """Review finding: exit 1 here would skip the rebuild script's second pass, stranding A."""
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    r = world.add("manual_migration_b.sql", HDR + "DELETE FROM t;")
    _set_state(world, backups=[PG_DUMP])
    assert _run_clocked(world, [a, r], _Clock(), defer_if_backup=True) == ap.EXIT_DEFERRED
    assert world.called() == []
    b_line = next(x for x in world.lines if "manual_migration_b.sql:" in x)
    assert "UNVERIFIABLE" in b_line or "NOT auto-applied" in b_line, b_line


def test_backup_look_only_counts_sessions_inside_a_transaction():
    """An idle orphaned pg_dump backend (2026-08-16..18) holds no locks; waiting on it would turn a
    file that applies today into a 90 min wait and a failure. pg_basebackup takes no locks."""
    assert "xact_start IS NOT NULL" in ap.BACKUP_SQL
    assert "datname = current_database()" in ap.BACKUP_SQL
    assert ap.BACKUP_APP_NAMES == ("pg_dump", "pg_dumpall")


def test_retry_backoff_never_sleeps_past_the_wait_budget(world):
    a = world.add("manual_migration_a.sql", HDR + "-- FAKE-LOCK-FAIL\nCREATE TABLE ta (id int);")
    _set_state(world, backups=[PG_DUMP], blockers=[[4242, "pg_dump"]], lock_fail_first=99)
    # the backup is gone after the first poll; the budget (40s) started at that first wait
    clock = _Clock(on_sleep=lambda n: n == 1 and _set_state(world, backups=[]))
    rc = _run_clocked(world, [a], clock, poll_s=30, max_wait_s=40, backoff_s=(30, 60, 120))
    assert rc == 1
    assert clock.sleeps[:2] == [30, 10]          # backoff clamped to what is left of the budget
    assert sum(clock.sleeps) <= 40


def test_backup_check_that_cannot_answer_applies_as_before(world):
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    _set_state(world, backup_error=True)
    assert _run_clocked(world, [a], _Clock()) == 0
    assert len(world.called()) == 1
    assert "could not check for a running backup" in "\n".join(world.lines)


def test_dry_run_never_waits(world):
    a = world.add("manual_migration_a.sql", HDR + "CREATE TABLE ta (id int);")
    _set_state(world, backups=[PG_DUMP])
    clock = _Clock()
    assert _run_clocked(world, [a], clock, dry_run=True) == 0
    assert clock.sleeps == [] and world.called() == []


def test_default_prefix_names_the_session_for_the_blocker_watch():
    cmd = ap.default_psql({})
    assert f"PGAPPNAME={ap.APP_NAME}" in cmd
    assert ap.APP_NAME not in ap.BACKUP_APP_NAMES


def test_required_by_lists_the_consumers(world, capsys):
    a = world.add("manual_migration_a.sql", "-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-hub\n"
                  "CREATE TABLE ta (id int);")
    b = world.add("manual_migration_b.sql", "-- ORION-MIGRATION-REQUIRED-BY: none schema-only\n"
                  "CREATE TABLE tb (id int);")
    assert ap.main(["--required-by", "--repo", str(world.repo), a, b]) == 0
    assert capsys.readouterr().out.split() == ["orion-hub", "orion-sql-writer"]
    assert world.called() == []

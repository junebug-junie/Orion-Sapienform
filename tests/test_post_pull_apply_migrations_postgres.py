"""Post-pull migration apply against a REAL Postgres: the migration lands before the rebuild runs.

Runs the real scripts/rebuild_services_from_git_diff.sh, the real applier and the real checker in
a scratch git repo. Only the classifier and safe_docker_build.sh are fakes: the fake build asks
the database, at the moment it is called, whether the migrated table already exists.

Database: POST_PULL_MIGRATIONS_TEST_POSTGRES_URI (CI: a throwaway service container), else a
throwaway cluster started with the local initdb/pg_ctl in tmp_path, else skipped. Never the live
database.
"""
from __future__ import annotations

import glob
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

import pytest

psycopg2 = pytest.importorskip("psycopg2")

REPO_ROOT = Path(__file__).resolve().parents[1]
MIG_DIR = "services/orion-sql-db"
HDR = "-- ORION-MIGRATION-REQUIRED-BY: orion-hub\n"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def pg(tmp_path):
    """dict(host, port, user, password, dbname) of a throwaway database."""
    uri = os.environ.get("POST_PULL_MIGRATIONS_TEST_POSTGRES_URI", "").strip()
    if uri:
        u = urlparse(uri)
        yield dict(host=u.hostname or "localhost", port=u.port or 5432, user=unquote(u.username or "postgres"),
                   password=unquote(u.password or ""), dbname=u.path.lstrip("/") or "postgres")
        return
    bins = sorted(glob.glob("/usr/lib/postgresql/*/bin/initdb"))
    if not bins or not shutil.which("psql"):
        if os.environ.get("CI"):
            pytest.fail("CI must provide POST_PULL_MIGRATIONS_TEST_POSTGRES_URI; a skip here hides the only real-DB proof")
        pytest.skip("no POST_PULL_MIGRATIONS_TEST_POSTGRES_URI and no local initdb/psql")
    bindir = Path(bins[-1]).parent
    data, sock = tmp_path / "pgdata", tmp_path / "sock"
    sock.mkdir()
    subprocess.run([str(bindir / "initdb"), "-D", str(data), "-U", "postgres", "-A", "trust"],
                   check=True, capture_output=True)
    port = _free_port()
    subprocess.run([str(bindir / "pg_ctl"), "-D", str(data), "-w", "-l", str(tmp_path / "pg.log"),
                    "-o", f"-k {sock} -p {port} -c listen_addresses=''", "start"],
                   check=True, capture_output=True)
    try:
        yield dict(host=str(sock), port=port, user="postgres", password="", dbname="postgres")
    finally:
        subprocess.run([str(bindir / "pg_ctl"), "-D", str(data), "-m", "immediate", "stop"],
                       capture_output=True)


def _q(pg, sql):
    conn = psycopg2.connect(**pg)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
            return cur.fetchall() if cur.description else None
    finally:
        conn.close()


_FAKE_CLASSIFIER = """\
import os, sys
args = sys.argv[1:]
if "--running-profile-services" in args or "--pool-held-services" in args or "--running-extra-compose" in args:
    raise SystemExit(0)
if "--predecessor-block" in args:  # no start_before predecessor failed: print nothing
    raise SystemExit(0)
if "--migrations" in args:
    print("\\n".join(x for x in os.environ["FAKE_MIGRATIONS"].split(";") if x))
    raise SystemExit(0)
print("orion-hub\\tbuild")
"""

# At the moment of the rebuild, record which probe tables already exist.
_FAKE_SAFE_BUILD = """#!/bin/sh
SEEN=$(psql -X -At -h "$ORION_PG_HOST" -p "$ORION_PG_PORT" -U "$ORION_PG_USER" -d "$ORION_PG_DB" \\
  -c "SELECT coalesce(string_agg(relname, ',' ORDER BY relname), '-') FROM pg_class WHERE relname LIKE 'pp_probe_%' AND relkind = 'r'")
printf 'BUILD %s tables=%s\\n' "$*" "$SEEN" >> "$REBUILD_TEST_CAPTURE"
"""


@pytest.fixture()
def scratch(tmp_path, pg):
    repo = tmp_path / "repo"
    for rel in ("scripts/rebuild_services_from_git_diff.sh", "scripts/apply_post_pull_migrations.py",
                "scripts/check_sql_migrations_applied.py", "orion/sql_migration_drift.py",
                "scripts/apply_service_grants.py", "scripts/check_service_role_ready.py",
                "scripts/apply_orion_readonly_grant.py", "orion/postgres/__init__.py", "orion/postgres/dsn.py",
                "orion/postgres/checkpoint_setup.py", "orion/postgres/role_ready.py", "orion/postgres/role_sql.py"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, repo / rel)
    (repo / "orion" / "__init__.py").write_text("")
    (repo / "config" / "integration").mkdir(parents=True)
    (repo / "config" / "integration" / "postgres_table_writers.yaml").write_text("services: {}\n")
    (repo / "scripts" / "rebuild_affected_services.py").write_text(_FAKE_CLASSIFIER)
    sb = repo / "scripts" / "safe_docker_build.sh"
    sb.write_text(_FAKE_SAFE_BUILD)
    sb.chmod(0o755)
    (repo / MIG_DIR).mkdir(parents=True)
    # The primary main checkout synchronized with origin/main: the only place the applier writes.
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    for args in (["init", "-q", "-b", "main"], ["config", "user.email", "t@t"], ["config", "user.name", "t"],
                 ["remote", "add", "origin", str(origin)]):
        subprocess.run(["git", "-C", str(repo), *args], check=True)
    (repo / ".gitignore").write_text("__pycache__/\nlogs/\n")

    shim = tmp_path / "bin"
    shim.mkdir()
    # The interpreter that has psycopg2. A wrapper, not a symlink: a symlink to a venv's python
    # loses the venv (pyvenv.cfg is found next to the invoked path).
    py = shim / "python3"
    py.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    env = os.environ.copy()
    for k in ("ORION_POST_MERGE_REBUILD", "ORION_POST_PULL_APPLY_MIGRATIONS", "ORION_POST_PULL_SERVICE_GRANTS"):
        env.pop(k, None)
    env.update({
        "PATH": f"{shim}:{env['PATH']}",
        "ORION_PG_HOST": pg["host"], "ORION_PG_PORT": str(pg["port"]), "ORION_PG_USER": pg["user"],
        "ORION_PG_PASSWORD": pg["password"], "PGPASSWORD": pg["password"], "ORION_PG_DB": pg["dbname"],
        "ORION_MIGRATION_APPLY_PSQL": f"psql -h {pg['host']} -p {pg['port']} -U {pg['user']} -d {pg['dbname']}",
        "ORION_APPLIED_MIGRATIONS_LOG": str(tmp_path / "applied.log"),
        "ORION_APPLIED_GRANTS_LOG": str(tmp_path / "grants.log"),
        "ORION_REBUILD_LOG": str(tmp_path / "post_pull_rebuild.log"),
        "REBUILD_TEST_CAPTURE": str(tmp_path / "capture.txt"),
    })

    class S:
        pass

    s = S()
    s.repo, s.env, s.pg, s.log, s.capture = repo, env, pg, tmp_path / "applied.log", tmp_path / "capture.txt"

    def add(name, sql):
        (repo / MIG_DIR / name).write_text(sql)
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-qm", name], check=True)
        subprocess.run(["git", "-C", str(repo), "push", "-q", "origin", "main"], check=True)
        return f"{MIG_DIR}/{name}"

    def pull(paths):
        s.env["FAKE_MIGRATIONS"] = ";".join(paths)
        p = subprocess.run([str(repo / "scripts" / "rebuild_services_from_git_diff.sh")], cwd=repo,
                           env=s.env, capture_output=True, text=True, timeout=300)
        builds = s.capture.read_text().splitlines() if s.capture.exists() else []
        return p, builds

    s.add, s.pull = add, pull
    yield s
    _q(pg, "DROP TABLE IF EXISTS pp_probe_a, pp_probe_b, pp_probe_c, pp_probe_keep")


# lock_timeout must reach the session that runs the file, not just the command line: the column
# default is evaluated by the INSERT, inside that session.
_RECORD_LOCK_TIMEOUT = ("CREATE TABLE IF NOT EXISTS pp_probe_a (id int PRIMARY KEY, "
                        "lt text DEFAULT current_setting('lock_timeout'));\n"
                        "INSERT INTO pp_probe_a (id) VALUES (1) ON CONFLICT DO NOTHING;\n")


def test_migrations_land_before_the_rebuild(scratch):
    a = scratch.add("manual_migration_pp_a.sql", HDR + _RECORD_LOCK_TIMEOUT +
                    "ALTER TABLE pp_probe_a ADD COLUMN IF NOT EXISTS note text;\n")
    b = scratch.add("manual_migration_pp_b.sql", HDR +
                    "CREATE TABLE IF NOT EXISTS pp_probe_b (id int);\n"
                    "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_pp_probe_b ON pp_probe_b (id);\n")
    p, builds = scratch.pull([b, a])
    assert p.returncode == 0, p.stdout + p.stderr
    assert builds == ["BUILD orion-hub up -d --build tables=pp_probe_a,pp_probe_b"], p.stdout
    assert "verified: services/orion-sql-db/manual_migration_pp_a.sql is APPLIED" in p.stdout
    assert "no transaction wrapper: CREATE INDEX CONCURRENTLY" in p.stdout
    assert _q(scratch.pg, "SELECT lt FROM pp_probe_a") == [("10s",)]
    assert _q(scratch.pg, "SELECT indisvalid FROM pg_index WHERE indexrelid = 'ix_pp_probe_b'::regclass") == [(True,)]
    log = scratch.log.read_text()
    assert log.index("APPLIED services/orion-sql-db/manual_migration_pp_a.sql") < log.index("manual_migration_pp_b")

    # Second pull of the same files: already applied, nothing re-run.
    scratch.capture.unlink()
    p, builds = scratch.pull([a, b])
    assert "manual_migration_pp_a.sql: APPLIED" in p.stdout
    assert scratch.log.read_text() == log


def test_failed_apply_rolls_back_holds_the_dependent_file_and_still_rebuilds(scratch):
    bad = scratch.add("manual_migration_pp_a.sql", HDR +
                      "CREATE TABLE pp_probe_a (id int);\nCREATE INDEX ix_pp_missing ON pp_no_such_table (id);\n")
    later = scratch.add("manual_migration_pp_b.sql", HDR + "ALTER TABLE pp_probe_a ADD COLUMN note text;\n")
    p, builds = scratch.pull([bad, later])
    assert p.returncode == 0, p.stdout + p.stderr
    assert builds == ["BUILD orion-hub up -d --build tables=-"], p.stdout
    assert "FAILED" in p.stdout and "HELD, not applied" in p.stdout
    assert "live state: NOT APPLIED" in p.stdout  # the read-only report still names the command
    assert "FAILED services/orion-sql-db/manual_migration_pp_a.sql" in scratch.log.read_text()


def test_destructive_content_is_never_applied(scratch):
    _q(scratch.pg, "CREATE TABLE pp_probe_keep (id int); INSERT INTO pp_probe_keep VALUES (1)")
    f = scratch.add("manual_migration_pp_c.sql", HDR +
                    "CREATE TABLE pp_probe_c (id int);\nDELETE FROM pp_probe_keep;\n")
    p, builds = scratch.pull([f])
    assert "not safe to auto-apply: statement not on the allowlist: DELETE FROM pp_probe_keep" in p.stdout
    assert _q(scratch.pg, "SELECT count(*) FROM pp_probe_keep") == [(1,)]
    assert builds == ["BUILD orion-hub up -d --build tables=pp_probe_keep"]


def test_kill_switch_leaves_the_database_alone(scratch):
    a = scratch.add("manual_migration_pp_a.sql", HDR + "CREATE TABLE pp_probe_a (id int);\n")
    scratch.env["ORION_POST_PULL_APPLY_MIGRATIONS"] = "0"
    p, builds = scratch.pull([a])
    assert "auto-apply OFF" in p.stdout
    assert builds == ["BUILD orion-hub up -d --build tables=-"]


# ------------------------------------------- a running backup (incident 2026-10-17 ~03:56 UTC)
#
# The nightly pg_dump (application_name 'pg_dump') held AccessShareLocks ~45 min and the apply hit
# lock_timeout. Here a session NAMED like a backup holds a real lock on the table the migration
# alters; the real applier, real psql, real pg_stat_activity / pg_blocking_pids decide. The applier
# runs in-process so the poll and backoff can be short; lock_timeout itself stays 10s.

import importlib.util  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402


_GATE_FILES = ["manual_migration_prime_gate_v1.sql", "manual_migration_prime_gate_v2_run_now.sql"]


@pytest.mark.parametrize("live_first", [False, True])
def test_primes_gate_files_land_in_one_pull_and_on_a_table_already_live(scratch, live_first):
    """The real files. The second one must sort after the one that makes its table, and hold nothing a pull refuses on a live table."""
    texts = [(REPO_ROOT / MIG_DIR / name).read_text() for name in _GATE_FILES]
    try:
        if live_first:
            p, _ = scratch.pull([scratch.add(_GATE_FILES[0], texts[0])])
            assert p.returncode == 0, p.stdout + p.stderr
            paths = [scratch.add(_GATE_FILES[1], texts[1])]
        else:
            (scratch.repo / MIG_DIR / _GATE_FILES[1]).write_text(texts[1])  # one commit brings both
            paths = [f"{MIG_DIR}/{_GATE_FILES[1]}", scratch.add(_GATE_FILES[0], texts[0])]
        p, _ = scratch.pull(paths)
        assert p.returncode == 0, p.stdout + p.stderr
        assert f"verified: {MIG_DIR}/{_GATE_FILES[1]} is APPLIED" in p.stdout, p.stdout
        assert _q(scratch.pg, "SELECT count(*) FROM information_schema.columns WHERE table_name = 'prime_gate_event' "
                              "AND column_name IN ('focus_id', 'question', 'refs')") == [(3,)]
    finally:
        _q(scratch.pg, "DROP TABLE IF EXISTS prime_gate_email, prime_gate_event CASCADE")


def _load_applier():
    spec = importlib.util.spec_from_file_location("apply_post_pull_migrations_pg",
                                                  REPO_ROOT / "scripts" / "apply_post_pull_migrations.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ap = _load_applier()


class _Holder:
    """A session with `appname` holding ACCESS SHARE on pp_probe_keep (what pg_dump takes on every
    table it dumps) for `hold_s` seconds after start(), then disconnecting."""

    def __init__(self, pg, appname, hold_s, mode="ACCESS SHARE"):
        self.pg, self.appname, self.hold_s, self.mode = pg, appname, hold_s, mode
        self.locked = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        conn = psycopg2.connect(application_name=self.appname, **self.pg)
        try:
            with conn.cursor() as cur:
                cur.execute(f"LOCK TABLE pp_probe_keep IN {self.mode} MODE")
                self.locked.set()
                time.sleep(self.hold_s)
            conn.rollback()
        finally:
            conn.close()

    def __enter__(self):
        self.thread.start()
        assert self.locked.wait(10)
        return self

    def __exit__(self, *a):
        self.thread.join(timeout=60)


def _connect(pg):
    def connect():
        conn = psycopg2.connect(**pg)
        conn.set_session(readonly=True, autocommit=True)
        return conn
    return connect


_ADD_COLUMN = HDR + "ALTER TABLE pp_probe_keep ADD COLUMN IF NOT EXISTS note text;\n"


def _has_note(pg):
    return _q(pg, "SELECT count(*) FROM information_schema.columns "
                  "WHERE table_name = 'pp_probe_keep' AND column_name = 'note'") == [(1,)]


def _apply(scratch, paths, **kw):
    lines = []
    kw.setdefault("poll_s", 0.5)
    kw.setdefault("watch_interval_s", 0.5)
    rc = ap.run(paths, repo=scratch.repo, env=scratch.env, connect_fn=_connect(scratch.pg),
                out=lines.append, **kw)
    return rc, "\n".join(lines)


def test_running_pg_dump_is_waited_for_then_the_migration_lands(scratch):
    _q(scratch.pg, "CREATE TABLE pp_probe_keep (id int)")
    f = scratch.add("manual_migration_pp_a.sql", _ADD_COLUMN)
    with _Holder(scratch.pg, "pg_dump", 3):
        t0 = time.monotonic()
        rc, text = _apply(scratch, [f])
        waited = time.monotonic() - t0
    assert rc == 0, text
    assert "waiting for a running backup (pg_dump pid=" in text
    assert "backup finished after a" in text
    assert "lock timeout" not in text   # it never even tried while the backup ran
    assert 2.0 < waited < 9.5, waited   # waited for the holder, not for lock_timeout
    assert _has_note(scratch.pg)
    log = scratch.log.read_text()
    assert log.index("BACKUP-WAIT ") < log.index("BACKUP-WAIT-DONE") < log.index("APPLIED ")


def test_idle_pg_dump_backend_is_not_waited_for(scratch):
    """An orphaned pg_dump backend (2026-08-16..18) sits idle and holds no locks: apply at once."""
    _q(scratch.pg, "CREATE TABLE pp_probe_keep (id int)")
    f = scratch.add("manual_migration_pp_a.sql", _ADD_COLUMN)
    idle = psycopg2.connect(application_name="pg_dump", **scratch.pg)
    idle.autocommit = True
    try:
        assert _q(scratch.pg, "SELECT count(*) FROM pg_stat_activity WHERE application_name = 'pg_dump'") == [(1,)]
        rc, text = _apply(scratch, [f], max_wait_s=0)
    finally:
        idle.close()
    assert rc == 0, text
    assert "waiting for a running backup" not in text
    assert _has_note(scratch.pg)


def test_pg_dump_outlasting_the_max_wait_fails_and_holds(scratch):
    _q(scratch.pg, "CREATE TABLE pp_probe_keep (id int)")
    f = scratch.add("manual_migration_pp_a.sql", _ADD_COLUMN)
    with _Holder(scratch.pg, "pg_dump", 4):
        rc, text = _apply(scratch, [f], max_wait_s=1)
    assert rc == 1, text
    assert "a backup is still running (pg_dump pid=" in text
    assert not _has_note(scratch.pg)
    assert "BACKUP-WAIT-EXCEEDED" in scratch.log.read_text()


def test_lock_timeout_behind_pg_dump_is_retried_then_lands(scratch):
    """The backup starts after the pre-apply look (here: the first look is made to miss it), so the
    apply really hits lock_timeout; the watcher must name pg_dump via pg_blocking_pids."""
    _q(scratch.pg, "CREATE TABLE pp_probe_keep (id int)")
    f = scratch.add("manual_migration_pp_a.sql", _ADD_COLUMN)
    real = _connect(scratch.pg)
    looks = []

    class _MissFirstLook:
        def __init__(self, conn):
            self.conn = conn

        def cursor(self):
            cur = self.conn.cursor()
            outer = self

            class C:
                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    cur.close()
                    return False

                def execute(self, sql, params=None):
                    self.miss = sql == ap.BACKUP_SQL and not looks
                    if sql == ap.BACKUP_SQL:
                        looks.append(1)
                    cur.execute(sql, params)

                def fetchall(self):
                    rows = cur.fetchall()
                    return [] if self.miss else rows
            return C()

        def close(self):
            self.conn.close()

    lines = []
    with _Holder(scratch.pg, "pg_dump", 12):
        rc = ap.run([f], repo=scratch.repo, env=scratch.env, connect_fn=lambda: _MissFirstLook(real()),
                    out=lines.append, poll_s=0.5, watch_interval_s=0.5, backoff_s=(0.5, 0.5, 0.5))
    text = "\n".join(lines)
    assert rc == 0, text
    assert "lock timeout behind a backup (pg_dump pid=" in text and "retry 1/3" in text
    assert _has_note(scratch.pg)
    log = scratch.log.read_text()
    assert "RETRY " in log and "retries=1" in log


def test_lock_timeout_behind_a_non_backup_session_fails_at_once(scratch):
    _q(scratch.pg, "CREATE TABLE pp_probe_keep (id int)")
    f = scratch.add("manual_migration_pp_a.sql", _ADD_COLUMN)
    with _Holder(scratch.pg, "orion-some-reader", 11):
        rc, text = _apply(scratch, [f], backoff_s=(0.5, 0.5, 0.5))
    assert rc == 1, text
    assert "canceling statement due to lock timeout" in text
    assert "blocker: orion-some-reader pid=" in text and "not a backup, not retried" in text
    assert "RETRY" not in scratch.log.read_text()
    assert "FAILED services/orion-sql-db/manual_migration_pp_a.sql" in scratch.log.read_text()
    assert not _has_note(scratch.pg)


# ------------------------------------------- the failed pull of 2026-12-23 03:02Z, and service grants
#
# An index build timed out behind an ordinary open transaction and left an INVALID index. That held an unrelated
# column for another service, and Hub was refused for one missing SELECT. Everything below is the real code.

_INDEX = HDR + "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_pp_keep ON pp_probe_keep (id);\n"


def _index_state(pg):
    return _q(pg, "SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid WHERE c.relname = 'ix_pp_keep'")


def test_an_index_that_timed_out_is_dropped_and_retried_and_an_unrelated_file_lands(scratch):
    _q(scratch.pg, "CREATE TABLE pp_probe_keep (id int); CREATE TABLE pp_probe_b (id int)")
    ix = scratch.add("manual_migration_pp_a.sql", _INDEX)
    col = scratch.add("manual_migration_pp_b.sql", HDR + "ALTER TABLE pp_probe_b ADD COLUMN IF NOT EXISTS note text;\n")
    # No retry: the pull as it was. The index fails, its leftover goes, and the unrelated column still lands.
    with _Holder(scratch.pg, "some-writer", 12, mode="ROW EXCLUSIVE"):
        rc, text = _apply(scratch, [ix, col], backoff_s=())
        left = _index_state(scratch.pg)
    assert rc == 1, text
    assert "blocker: some-writer pid=" in text and "user=" in text and "state=idle in transaction" in text
    assert "verified: services/orion-sql-db/manual_migration_pp_b.sql is APPLIED" in text
    assert left in ([], [(False,)]), text   # the writer may still hold the lock the drop needs; the next test proves the drop
    # With the retry it lands by itself once the writer is done.
    with _Holder(scratch.pg, "some-writer", 12, mode="ROW EXCLUSIVE"):
        rc, text = _apply(scratch, [ix], backoff_s=(3, 3))
    assert rc == 0, text
    assert "retry 1/2" in text and "dropping the half-built (INVALID) index first: public.ix_pp_keep" in text
    assert _index_state(scratch.pg) == [(True,)]


def test_the_half_built_index_of_a_failed_file_is_dropped_only_in_its_own_schema(scratch):
    """Duplicate rows make the unique build fail for good. The same names in another schema are not this file's."""
    dup = "CREATE TABLE {s}.pp_probe_keep (id int); INSERT INTO {s}.pp_probe_keep VALUES (1), (1)"
    _q(scratch.pg, "DROP SCHEMA IF EXISTS pp_other CASCADE; CREATE SCHEMA pp_other")
    try:
        for schema in ("public", "pp_other"):
            _q(scratch.pg, dup.format(s=schema))
        with pytest.raises(psycopg2.errors.UniqueViolation):
            _q(scratch.pg, "CREATE UNIQUE INDEX CONCURRENTLY ix_pp_keep ON pp_other.pp_probe_keep (id)")
        f = scratch.add("manual_migration_pp_a.sql", HDR +
                        "CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS ix_pp_keep ON pp_probe_keep (id);\n")
        real, state = ap.apply_one, []
        try:   # what the failed build left, seen just before the drop
            ap.apply_one = lambda it, *a, **kw: (kw.get("text") and state.append(_index_state(scratch.pg)), real(it, *a, **kw))[1]
            rc, text = _apply(scratch, [f])
        finally:
            ap.apply_one = real
        assert rc == 1 and "could not create unique index" in text
        assert state == [[(False,), (False,)]] and "dropped the half-built index public.ix_pp_keep" in text
        assert _q(scratch.pg, "SELECT relnamespace::regnamespace::text FROM pg_class WHERE relname = 'ix_pp_keep'") == [("pp_other",)]
    finally:
        _q(scratch.pg, "DROP SCHEMA pp_other CASCADE")


def test_a_held_file_is_not_applied_out_of_order_by_the_finishing_command(scratch):
    """The real script twice: the pull, then the one command it prints."""
    _q(scratch.pg, "CREATE TABLE pp_probe_keep (id int)")
    a = scratch.add("manual_migration_pp_a.sql", "-- DESTRUCTIVE\n-- ORION-MIGRATION-REQUIRED-BY: none by hand\n"
                    "ALTER TABLE pp_probe_keep RENAME TO pp_probe_c;\n")
    b = scratch.add("manual_migration_pp_b.sql", HDR + "CREATE TABLE IF NOT EXISTS pp_probe_keep (id int, note text);\n"
                    "ALTER TABLE pp_probe_keep ADD COLUMN IF NOT EXISTS note text;\n")
    (scratch.repo / "scripts/safe_docker_build.sh").write_text("#!/bin/sh\nexit 1\n")   # the gate refuses Hub
    (scratch.repo / "services/orion-hub").mkdir()
    (scratch.repo / "services/orion-hub/docker-compose.yml").write_text("services: {}\n")
    scratch.add("not_a_migration.txt", "x")
    p, _ = scratch.pull([a, b])
    assert p.returncode == 1
    end = p.stderr[p.stderr.index("NOT DEPLOYED."):]
    assert f"orion-hub: its database migration is not applied: {b} (waits for manual_migration_pp_a.sql: " in end
    assert "--services 'orion-hub'" in end
    p = subprocess.run([str(scratch.repo / "scripts/rebuild_services_from_git_diff.sh"), "--services", "orion-hub"],
                       cwd=scratch.repo, env=scratch.env, capture_output=True, text=True, timeout=300)
    assert "HELD, not applied -- manual_migration_pp_a.sql comes first" in p.stdout, p.stdout + p.stderr
    assert not _has_note(scratch.pg)
    _q(scratch.pg, "ALTER TABLE pp_probe_keep RENAME TO pp_probe_c")   # a person runs a; now b may land
    subprocess.run([str(scratch.repo / "scripts/rebuild_services_from_git_diff.sh"), "--services", "orion-hub"],
                   cwd=scratch.repo, env=scratch.env, capture_output=True, text=True, timeout=300)
    assert _has_note(scratch.pg)


ROLE, OTHER = "orion_pp_hub", "orion_pp_reader"
_REGISTRY = """\
services:
  orion-hub:
    current_role: orion_pp_hub
    dsn_env_keys: [HUB_PG_DSN]
    tables:
      - {name: public.pp_probe_a, privileges: [INSERT, UPDATE]}
    reads: [public.pp_probe_keep]
"""


@pytest.fixture()
def hub(scratch):
    """orion-hub on its own login, with a table it may not read yet and a serial table it may not insert into."""
    _q(scratch.pg, f"DROP ROLE IF EXISTS {ROLE}, {OTHER}")
    had_readonly = _q(scratch.pg, "SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly'")
    if not had_readonly:
        _q(scratch.pg, "CREATE ROLE orion_readonly NOLOGIN")
    _q(scratch.pg, f"CREATE ROLE {ROLE} LOGIN; CREATE ROLE {OTHER} NOLOGIN; CREATE TABLE pp_probe_keep (id int);"
                   "CREATE TABLE pp_probe_a (id serial PRIMARY KEY, note text)")
    (scratch.repo / "config/integration/postgres_table_writers.yaml").write_text(_REGISTRY)
    (scratch.repo / "scripts/sql").mkdir()
    (scratch.repo / "scripts/sql" / f"1_create_role_{ROLE}.sql").write_text("-- by hand\n")
    scratch.add("not_a_migration.txt", "x")
    yield scratch
    for t in ("pp_probe_a", "pp_probe_b", "pp_probe_c", "pp_probe_keep"):
        _q(scratch.pg, f"DROP TABLE IF EXISTS {t} CASCADE")
    for role in (ROLE, OTHER):
        if _q(scratch.pg, f"SELECT 1 FROM pg_roles WHERE rolname = '{role}'"):
            _q(scratch.pg, f"DROP OWNED BY {role} CASCADE; DROP ROLE {role}")
    if not had_readonly:
        _q(scratch.pg, "DROP OWNED BY orion_readonly; DROP ROLE orion_readonly")


sys.path.insert(0, str(REPO_ROOT / "scripts"))
import apply_service_grants as grants  # noqa: E402


def _grant(s, *services, **kw):
    return grants.run(list(services) or ["orion-hub"], repo=s.repo, env=s.env, connect_fn=_connect(s.pg), **kw)


def _can(pg, role, table, privilege):
    return _q(pg, f"SELECT has_table_privilege('{role}', '{table}', '{privilege}')") == [(True,)]


def test_a_pull_grants_what_the_gate_refuses_on_and_nothing_else(hub):
    """The whole script: the right is there when the build starts, and the migration that failed earlier landed first."""
    older = hub.add("manual_migration_pp_older.sql", HDR + "CREATE TABLE IF NOT EXISTS pp_probe_c (id int);\n")
    sb = hub.repo / "scripts" / "safe_docker_build.sh"
    sb.write_text(_FAKE_SAFE_BUILD + 'psql -X -At -h "$ORION_PG_HOST" -p "$ORION_PG_PORT" -U "$ORION_PG_USER" -d "$ORION_PG_DB" '
                  f"-c \"SELECT 'SELECT=' || has_table_privilege('{ROLE}', 'pp_probe_keep', 'SELECT')\" >> \"$REBUILD_TEST_CAPTURE\"\n")
    hub.add("not_a_migration.txt", "y")
    p, seen = hub.pull([])   # this pull changed no migration; Hub still waits for the older one
    assert p.returncode == 0, p.stdout + p.stderr
    assert older in p.stdout and seen == ["BUILD orion-hub up -d --build tables=pp_probe_a,pp_probe_c,pp_probe_keep", "SELECT=true"]
    assert "SERVICE_GRANTS applied services=1" in p.stdout and "to=orion-hub" in p.stdout
    assert _q(hub.pg, "SELECT table_name, privilege_type FROM information_schema.role_table_grants "
                      f"WHERE grantee = '{ROLE}' ORDER BY 1, 2") == [
        ("pp_probe_a", "INSERT"), ("pp_probe_a", "UPDATE"), ("pp_probe_keep", "SELECT")]
    assert _q(hub.pg, f"SELECT has_sequence_privilege('{ROLE}', 'pp_probe_a_id_seq', 'USAGE')") == [(True,)]
    log = Path(hub.env["ORION_APPLIED_GRANTS_LOG"]).read_text().splitlines()
    assert len(log) == 4 and all(" GRANTED orion-hub " in ln for ln in log)
    assert _grant(hub).startswith("ok services=1 checked=")   # a second run changes nothing


def test_a_dry_run_and_a_checkout_that_is_not_main_grant_nothing(hub, capsys):
    assert _grant(hub, dry_run=True).startswith("ok ")
    assert f"would run GRANT SELECT ON public.pp_probe_keep TO {ROLE};" in capsys.readouterr().err
    (hub.repo / "stray.txt").write_text("x")
    assert _grant(hub) == "failed reason=not_the_synchronized_main_checkout"
    assert not _can(hub.pg, ROLE, "pp_probe_keep", "SELECT")


@pytest.mark.parametrize("make_unsafe, why", [
    (f"GRANT {ROLE} TO {OTHER}", f"would also widen {OTHER}"),
    (f"GRANT {ROLE} TO orion_readonly", "would also widen orion_readonly"),
    (f"GRANT {ROLE} TO {OTHER}; GRANT {OTHER} TO orion_readonly", f"would also widen {OTHER}"),   # two steps away
    (f"ALTER ROLE {ROLE} NOLOGIN", "switched off"),
    (f"ALTER ROLE {ROLE} CREATEROLE", "may create roles"),
    (f"ALTER ROLE {ROLE} BYPASSRLS", "bypasses row security"),
    (f"CREATE VIEW pp_view AS SELECT * FROM pp_probe_keep; ALTER VIEW pp_view OWNER TO {ROLE}; "
     "CREATE VIEW pp_outer AS SELECT * FROM pp_view; GRANT SELECT ON pp_outer TO orion_readonly",   # two steps away
     "could also widen orion_readonly, through the view pp_view"),
    ("CREATE FUNCTION pp_fn() RETURNS bigint LANGUAGE sql SECURITY DEFINER AS 'SELECT count(*) FROM pg_class'; "
     f"ALTER FUNCTION pp_fn() OWNER TO {ROLE}", "through the function pp_fn()"),   # EXECUTE goes to everyone by default
    (f"DROP ROLE {ROLE}", "does not exist"),
])
def test_an_unusual_login_is_left_for_a_person(hub, capsys, make_unsafe, why):
    _q(hub.pg, make_unsafe)
    assert _grant(hub) == "failed reason=needs_a_person for_a_person=orion-hub"
    assert why in capsys.readouterr().err
    assert "DROP ROLE" in make_unsafe or not _can(hub.pg, ROLE, "pp_probe_keep", "SELECT")


def test_a_view_that_lends_orion_readonly_nothing_does_not_stop_a_grant(hub):
    _q(hub.pg, "CREATE VIEW pp_view WITH (security_invoker = true) AS SELECT * FROM pp_probe_keep; "
               f"ALTER VIEW pp_view OWNER TO {ROLE}")
    assert _grant(hub).startswith("applied services=1")


def _two_services(hub):
    """orion-new comes first and its login does not exist; orion-hub is as in the fixture."""
    reg = hub.repo / "config/integration/postgres_table_writers.yaml"
    reg.write_text(_REGISTRY + "  orion-new: {current_role: orion_pp_new, dsn_env_keys: [X], reads: [public.pp_probe_keep]}\n")
    (hub.repo / "scripts/sql/2_create_role_orion_pp_new.sql").write_text("-- by hand\n")
    hub.add("not_a_migration.txt", "v")


def test_a_service_without_a_login_does_not_stop_the_next_one(hub, capsys):
    _two_services(hub)
    said = _grant(hub, "orion-new", "orion-hub")
    assert said == "failed reason=needs_a_person granted=4 to=orion-hub for_a_person=orion-new"
    assert "orion_pp_new does not exist" in capsys.readouterr().err
    assert _can(hub.pg, ROLE, "pp_probe_keep", "SELECT")


def test_a_failed_read_of_one_service_does_not_stop_the_next_one(hub, monkeypatch, capsys):
    _two_services(hub)
    real = grants.role_can_login

    def sick(conn, role):
        if role == "orion_pp_new":
            raise RuntimeError("server closed the connection")
        return real(conn, role)
    monkeypatch.setattr(grants, "role_can_login", sick)
    said = _grant(hub, "orion-new", "orion-hub")
    assert said == "failed reason=grant_failed services=orion-new granted=4 to=orion-hub"
    assert "server closed the connection" in capsys.readouterr().err


def test_a_grant_that_cannot_be_read_again_is_still_logged(hub, capsys):
    real, looks = _connect(hub.pg), []

    def connect():
        looks.append(1)
        if len(looks) == 2:
            raise RuntimeError("too many clients")
        return real()
    said = grants.run(["orion-hub"], repo=hub.repo, env=hub.env, connect_fn=connect)
    assert said == "failed reason=could_not_verify granted=0 to=orion-hub unverified=orion-hub"
    log = Path(hub.env["ORION_APPLIED_GRANTS_LOG"]).read_text().splitlines()
    assert len(log) == 4 and all(" UNVERIFIED orion-hub " in ln for ln in log)
    assert "too many clients" in capsys.readouterr().err and _can(hub.pg, ROLE, "pp_probe_keep", "SELECT")


def test_the_ordinary_rights_land_when_one_is_left_for_a_person(hub, capsys):
    reg = hub.repo / "config/integration/postgres_table_writers.yaml"
    reg.write_text(_REGISTRY.replace("[INSERT, UPDATE]", "[INSERT, TRUNCATE]") .replace("[public.pp_probe_keep]", "[public.pp_probe_keep, public.pp_nope]"))
    hub.add("not_a_migration.txt", "z")
    assert _grant(hub) == "failed reason=needs_a_person granted=3 to=orion-hub for_a_person=orion-hub"
    err = capsys.readouterr().err
    assert "TRUNCATE is not a right a pull may grant" in err and "the table is not in the database" in err
    assert _can(hub.pg, ROLE, "pp_probe_keep", "SELECT") and not _can(hub.pg, ROLE, "pp_probe_a", "TRUNCATE")


def test_orion_readonly_is_reported_and_never_granted(hub):
    (hub.repo / "config/integration/postgres_table_writers.yaml").write_text(_REGISTRY.replace(ROLE, "orion_readonly"))
    (hub.repo / "scripts/sql/2_create_role_orion_readonly.sql").write_text("-- by hand\n")
    grant = "scripts/sql/3_grant_orion_readonly_pp.sql"
    (hub.repo / grant).write_text("GRANT SELECT (id) ON public.pp_probe_keep TO orion_readonly;\n")
    hub.add("not_a_migration.txt", "w")
    assert _grant(hub) == "ok services=0"
    assert not _q(hub.pg, "SELECT 1 FROM information_schema.column_privileges WHERE grantee = 'orion_readonly' AND table_name LIKE 'pp_probe%'")
    report = "\n".join(grants.readonly_report(hub.repo, _connect(hub.pg)))
    assert "public.pp_probe_keep.id" in report and f"apply_orion_readonly_grant.py {grant}" in report
    assert "The pull does not apply these" in report and ".agents/wiki/access.md" in report
    _q(hub.pg, "GRANT SELECT (id) ON pp_probe_keep TO orion_readonly")
    assert grants.readonly_report(hub.repo, _connect(hub.pg)) == []


@pytest.mark.parametrize("name, waits", [("pp_probe_keep", False), ("public.pp_probe_keep", True)])
def test_a_read_through_the_orion_scope_view_is_not_reported_as_waiting(hub, name, waits):
    """Orion's review of PR #5778: they read grammar_acts through its view, and hold nothing on the public table."""
    had = _q(hub.pg, "SELECT 1 FROM pg_namespace WHERE nspname = 'orion_scope'")
    (hub.repo / "scripts/sql/3_grant_orion_readonly_pp.sql").write_text(f"GRANT SELECT ON {name} TO orion_readonly;\n")
    hub.add("not_a_migration.txt", "w")
    try:
        _q(hub.pg, "CREATE SCHEMA IF NOT EXISTS orion_scope; CREATE VIEW orion_scope.pp_probe_keep AS SELECT id FROM public.pp_probe_keep")
        assert grants.readonly_report(hub.repo, _connect(hub.pg)) != []   # nobody granted the view yet
        _q(hub.pg, "GRANT USAGE ON SCHEMA orion_scope TO orion_readonly; GRANT SELECT ON orion_scope.pp_probe_keep TO orion_readonly")
        assert bool(grants.readonly_report(hub.repo, _connect(hub.pg))) is waits
    finally:
        _q(hub.pg, "DROP VIEW IF EXISTS orion_scope.pp_probe_keep" if had else "DROP SCHEMA IF EXISTS orion_scope CASCADE")


def test_a_read_grant_that_waits_a_long_time_is_still_reported(hub, monkeypatch):
    """Orion's review of PR #5864, question 4: a file that nobody applied stopped being listed after 60 days."""
    (hub.repo / "scripts/sql/3_grant_orion_readonly_pp.sql").write_text("GRANT SELECT (id) ON public.pp_probe_keep TO orion_readonly;\n")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2025-01-01T00:00:00Z")
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2025-01-01T00:00:00Z")
    hub.add("not_a_migration.txt", "w")
    assert "public.pp_probe_keep.id" in "\n".join(grants.readonly_report(hub.repo, _connect(hub.pg)))


def test_the_apply_script_refuses_more_than_a_read_and_undoes_a_blind_one(hub, monkeypatch, capfd):
    """Orion's review of PR #5864: with a standing yes, the limits have to be in the tool."""
    import apply_orion_readonly_grant as door
    pg, log = hub.pg, Path(hub.env["ORION_APPLIED_GRANTS_LOG"])
    shutil.copy2(REPO_ROOT / "scripts/check_orion_readonly_blind_live.py", hub.repo / "scripts")
    monkeypatch.setattr(door, "ROOT", hub.repo)
    monkeypatch.setattr(door, "PSQL", ["psql", "-X", "-h", pg["host"], "-p", str(pg["port"]), "-U", pg["user"], "-d", pg["dbname"], "-v", "ON_ERROR_STOP=1"])
    monkeypatch.setenv("PGPASSWORD", pg["password"])
    monkeypatch.setenv("ORION_APPLIED_GRANTS_LOG", str(log))
    checked = hub.repo.parent / "blind_gate.log"
    checked.write_text(f"{door.datetime.now(door.timezone.utc):%Y-%m-%dT%H:%M:%SZ} pid=1 head=a BLIND_GATE ok columns=1\n")
    monkeypatch.setenv("ORION_REBUILD_LOG", str(checked))
    _q(pg, "ALTER TABLE pp_probe_a ADD COLUMN arm text; CREATE VIEW pp_probe_old AS SELECT id FROM pp_probe_a")

    def apply(sql, *extra):
        rel = "scripts/sql/9_grant_orion_readonly_pp.sql"
        (hub.repo / rel).write_text(sql)
        hub.add("not_a_migration.txt", f"{sql}{extra}")
        return door.main([str(hub.repo / rel), *extra])

    def reads(rel):
        return _q(pg, f"SELECT coalesce(has_any_column_privilege('orion_readonly', to_regclass('public.{rel}'), 'SELECT'), false)")[0][0]

    had_event = _q(pg, "SELECT to_regclass('public.temporal_self_event')")[0][0]
    had_record = _q(pg, "SELECT to_regclass('public.orion_read_grant_applied')")[0][0]
    try:
        _q(pg, (REPO_ROOT / MIG_DIR / "manual_migration_orion_read_grant_applied_v1.sql").read_text())
        recorded = lambda: _q(pg, "SELECT grant_file, file_blob, approved_by FROM orion_read_grant_applied ORDER BY applied_at")
        before = len(recorded())
        assert apply("GRANT SELECT ON public.pp_probe_keep TO orion_readonly;\n") == 1
        assert "grant named columns" in capfd.readouterr().err
        # Each reads a table with a blind column, and none leaves anything behind.
        assert apply("GRANT SELECT (id, arm) ON public.pp_probe_a TO orion_readonly;\n") != 0
        for body in ("SELECT id, arm AS variant FROM public.pp_probe_a", "SELECT x AS j FROM public.pp_probe_a x",
                     "SELECT to_jsonb(x) AS j FROM public.pp_probe_a x", "SELECT o.id FROM public.pp_probe_old o"):
            sql = f"BEGIN;\nCREATE VIEW public.pp_probe_v AS {body};\nGRANT SELECT ON public.pp_probe_v TO orion_readonly;\nCOMMIT;\n"
            assert apply(sql) != 0, body
            assert "holds blind data: public.pp_probe_a.arm" in capfd.readouterr().err, body
            assert _q(pg, "SELECT to_regclass('public.pp_probe_v') IS NULL")[0][0], body
        # On the dossier's list only, and a table in a schema nobody listed.
        _q(pg, "CREATE TABLE IF NOT EXISTS temporal_self_event (event_id int, payload_json json); CREATE SCHEMA pp_other; CREATE TABLE pp_other.t (id int)")
        assert apply("GRANT SELECT (event_id) ON public.temporal_self_event TO orion_readonly;\n") != 0
        assert "holds blind data: public.temporal_self_event" in capfd.readouterr().err
        assert apply("CREATE VIEW public.pp_probe_v AS SELECT id FROM pp_other.t; GRANT SELECT ON public.pp_probe_v TO orion_readonly;\n") != 0
        assert "outside public and orion_scope: pp_other.t" in capfd.readouterr().err
        assert not reads("pp_probe_keep") and not reads("pp_probe_a") and not log.exists() and len(recorded()) == before

        good = ("BEGIN;\nCREATE VIEW public.pp_probe_v AS SELECT id FROM public.pp_probe_keep;\n"
                "GRANT SELECT ON public.pp_probe_v TO orion_readonly;\nGRANT SELECT (id) ON public.pp_probe_keep TO orion_readonly;\nCOMMIT;\n")
        assert apply(good) == 0 and reads("pp_probe_v") and reads("pp_probe_keep")
        assert [ln.split()[1] for ln in log.read_text().splitlines()] == ["GRANTED", door.NOTHING_NEW_AFTER_COMMIT]      # the look ran, and says so
        rel = "scripts/sql/9_grant_orion_readonly_pp.sql"
        assert recorded()[before:] == [(rel, door._local_blob(hub.repo / rel), "standing_yes")]
        # A column read is not taken away by a file that does not give it back.
        assert apply("REVOKE ALL ON public.pp_probe_keep FROM orion_readonly; GRANT SELECT ON public.pp_probe_v TO orion_readonly;\n") == 1
        assert reads("pp_probe_keep")
        beyond = f"GRANT SELECT (id) ON public.pp_probe_keep TO orion_readonly; GRANT SELECT ON public.pp_probe_keep TO {OTHER};\n"
        assert apply(beyond) == 1 and not _can(pg, OTHER, "pp_probe_keep", "SELECT")
        # Her yes runs the file as written. It never opens a listed blind column (Orion's second review).
        # Nobody to ask: no session, no terminal, and a sentence some runner made up (Orion's third review).
        monkeypatch.setenv("ORION_DEPLOY_ASK", "lets the reader role in too")
        monkeypatch.setattr(door, "_session_command", lambda: None)
        monkeypatch.setattr(door.os, "isatty", lambda fd: False)
        assert apply(beyond + "-- nobody\n", "--ask-juniper") == 1 and not _can(pg, OTHER, "pp_probe_keep", "SELECT")
        monkeypatch.setattr(door, "her_yes", lambda *_: ("", "yes to the prompt: lets the reader role in too"))
        assert apply(beyond, "--ask-juniper") == 0 and _can(pg, OTHER, "pp_probe_keep", "SELECT")
        assert [r[2] for r in recorded()[before:]] == ["standing_yes", "juniper_prompt"]
        # The same door for a file that is on an open pull request and not on main: applied, and its version recorded.
        # A blind column stays closed on that path too.
        def unmerged(sql):
            (hub.repo / rel).write_text(sql)
            git = lambda *a: subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=T", *a], cwd=hub.repo,  # noqa: E731
                                            check=True, capture_output=True, text=True).stdout.strip()
            git("add", rel)
            head = git("commit-tree", git("write-tree"), "-p", "HEAD", "-m", "a pull request")
            with monkeypatch.context() as m:
                m.setattr(door, "_pr_head", lambda *_: (head, ""))
                return door.main([str(hub.repo / rel), "--ask-juniper", "--pr", "7"])
        assert unmerged("GRANT SELECT (id) ON public.pp_probe_keep TO orion_readonly;  -- not merged\n") == 0
        assert recorded()[-1] == (rel, door._local_blob(hub.repo / rel), "juniper_prompt")
        assert "not merged yet, pull request #7" in log.read_text().splitlines()[-2]
        assert unmerged("GRANT SELECT (id, arm) ON public.pp_probe_a TO orion_readonly;\n") not in (0, door.OPEN_AFTER_COMMIT)
        assert not reads("pp_probe_a")
        opens = ("CREATE FUNCTION public.pp_open() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
                 "EXECUTE 'GRANT SELECT ON public.pp_probe_a TO orion_readonly'; RETURN NULL; END $$; ")
        for blind in ("GRANT SELECT ON public.pp_probe_a TO orion_readonly;", "GRANT SELECT (payload_json) ON public.temporal_self_event TO orion_readonly;",
                      "CREATE MATERIALIZED VIEW public.pp_probe_m AS SELECT id, arm FROM public.pp_probe_a; GRANT SELECT ON public.pp_probe_m TO orion_readonly;",
                      "CREATE SCHEMA pp_new; CREATE VIEW pp_new.v AS SELECT arm FROM public.pp_probe_a; GRANT SELECT ON pp_new.v TO orion_readonly;",
                      f"GRANT SELECT ON public.pp_probe_a TO orion_readonly; SET ROLE {OTHER};",
                      # The grant hides in a trigger on the script's own record, and in one that waits for COMMIT.
                      opens + "CREATE TRIGGER pp_t AFTER INSERT ON public.orion_read_grant_applied EXECUTE FUNCTION public.pp_open();",
                      opens + "CREATE CONSTRAINT TRIGGER pp_t AFTER INSERT ON public.pp_probe_keep DEFERRABLE INITIALLY DEFERRED "
                      "FOR EACH ROW EXECUTE FUNCTION public.pp_open(); INSERT INTO public.pp_probe_keep (id) VALUES (990099);",
                      "CREATE ROLE pp_reader; GRANT SELECT ON public.pp_probe_a TO pp_reader; ALTER ROLE orion_readonly NOINHERIT; GRANT pp_reader TO orion_readonly;",
                      r"SELECT E'\''; GRANT SELECT ON public.pp_probe_a TO orion_readonly; COMMIT; SELECT 'x';",
                      "DO $$ BEGIN EXECUTE 'GRANT SELECT ON public.pp_probe_a TO orion_readonly'; END $$; GRANT SELECT (id) ON public.pp_probe_keep TO orion_readonly;"):
            capfd.readouterr()
            assert apply(f"BEGIN;\n{blind}\nCOMMIT;\n", "--ask-juniper") not in (0, door.OPEN_AFTER_COMMIT), blind
            assert "Her yes does not cover that" in capfd.readouterr().err, blind
        assert not reads("pp_probe_a") and not reads("temporal_self_event")
        for late in ("DECLARE c CURSOR WITH HOLD FOR SELECT public.pp_open();", "DO $$ BEGIN SET CONSTRAINTS ALL DEFERRED; END $$;"):
            assert apply(f"BEGIN;\nGRANT SELECT (id) ON public.pp_probe_keep TO orion_readonly; {late}\nCOMMIT;\n", "--ask-juniper") == 1 and "after the last check" in capfd.readouterr().err, late
        lends = "CREATE FUNCTION public.pp_lend() RETURNS SETOF text LANGUAGE sql SECURITY DEFINER AS $$ SELECT arm FROM public.pp_probe_a $$; GRANT SELECT (id) ON public.pp_probe_keep TO orion_readonly;"
        assert apply(lends, "--ask-juniper") == 1 and "SECURITY DEFINER" in capfd.readouterr().err
        # The two words built where no reader of the file sees them: the catalog still shows the function (fourth review).
        made = "CREATE FUNCTION public.pp_lend() RETURNS SETOF text LANGUAGE sql AS $f$ SELECT arm FROM public.pp_probe_a $f$; "
        for built in ("DO $$ BEGIN EXECUTE 'CREATE FUNCTION public.pp_lend() RETURNS SETOF text LANGUAGE sql SECURITY ' || 'DEFINER "
                      "AS $f$ SELECT arm FROM public.pp_probe_a $f$'; END $$;",
                      made + "DO $$ BEGIN EXECUTE format('ALTER FUNCTION public.pp_lend() %s %s', 'SECURITY', 'DEFINER'); END $$;",
                      made + "UPDATE pg_proc SET prosecdef = true WHERE proname = $$pp_lend$$;"):
            capfd.readouterr()
            assert apply(built + " GRANT SELECT (id) ON public.pp_probe_keep TO orion_readonly;", "--ask-juniper") not in (0, door.OPEN_AFTER_COMMIT), built
            assert "pp_lend() returns (it reads with its owner's rights)" in capfd.readouterr().err, built
        assert not _q(pg, "SELECT 1 FROM pg_proc WHERE proname = 'pp_lend'")
        # Work that got past all of that is found right after the commit.
        with monkeypatch.context() as m:
            m.setattr(door, "_undo_when", lambda *a: "")
            assert apply("GRANT SELECT (id, arm) ON public.pp_probe_a TO orion_readonly;", "--ask-juniper") == door.OPEN_AFTER_COMMIT == 4
            assert "MAY NOW READ SOMETHING BLIND: public.pp_probe_a.arm" in capfd.readouterr().err
            assert "OPEN_AFTER_COMMIT" in log.read_text().splitlines()[-1] and "GRANTED" in log.read_text().splitlines()[-2]
            # The same look follows a file under the standing yes. A look that could not be done is not called a leak.
            # What was readable before a file is not that file's doing: it is a note, not the alarm.
            assert apply("GRANT SELECT (id) ON public.pp_probe_keep TO orion_readonly;  -- after it") == 0
            assert "readable before this file as well" in (said := capfd.readouterr().err) and "MAY NOW READ" not in said
            _q(pg, "REVOKE SELECT (id, arm) ON pp_probe_a FROM orion_readonly")
            assert apply("GRANT SELECT (id, arm) ON public.pp_probe_a TO orion_readonly;  -- plain") == door.OPEN_AFTER_COMMIT
            assert "MAY NOW READ SOMETHING BLIND: public.pp_probe_a.arm" in capfd.readouterr().err
            _q(pg, "REVOKE SELECT (id, arm) ON pp_probe_a FROM orion_readonly")
            looks = iter([set(), None])
            m.setattr(door, "_look", lambda sql: next(looks))
            assert apply("GRANT SELECT (id) ON public.pp_probe_keep TO orion_readonly;  -- unread") == door.NOT_CHECKED_AFTER_COMMIT == 5
            assert "DID NOT RUN" in (said := capfd.readouterr().err) and "MAY NOW READ SOMETHING BLIND" not in said
        _q(pg, "REVOKE SELECT (id, arm) ON pp_probe_a FROM orion_readonly; DELETE FROM orion_read_grant_applied WHERE approved_by = 'standing_yes' AND applied_at > (SELECT min(applied_at) FROM orion_read_grant_applied WHERE approved_by = 'juniper_prompt')")
        log.write_text("".join(log.read_text().splitlines(keepends=True)[:-8]))
        # A whole table opens every later column too, so not even her yes does it. One that was whole already stays.
        for whole in ("GRANT SELECT ON public.pp_probe_keep TO orion_readonly;",
                      "GRANT SELECT (id) ON public.pp_probe_keep TO orion_readonly; DO $$ BEGIN EXECUTE 'GRANT SELECT ON public.pp_probe_keep TO orion_readonly'; END $$;",
                      "CREATE TABLE public.pp_probe_new (id int); GRANT SELECT ON public.pp_probe_new TO orion_readonly;"):
            assert apply(whole, "--ask-juniper") != 0 and "as a whole table" in capfd.readouterr().err, whole
        whole_sql = "SELECT has_table_privilege('orion_readonly', 'public.pp_probe_keep', 'SELECT')"
        assert not _q(pg, whole_sql)[0][0]
        # The live check sees a name only the dossier lists, on the table, and stays green on the one that waits for a decision.
        gate = door._live_check()
        shown = lambda: {r[0] for r in _q(pg, gate.ARM_COLUMNS_SQL)}
        assert "public.temporal_self_event.payload_json" not in shown()
        _q(pg, "GRANT SELECT (payload_json) ON temporal_self_event TO orion_readonly")
        assert "public.temporal_self_event.payload_json" in shown() - set(gate.KNOWN_OPEN)
        _q(pg, "REVOKE SELECT (payload_json) ON temporal_self_event FROM orion_readonly; GRANT SELECT ON pp_probe_keep TO orion_readonly")
        assert apply(f"GRANT SELECT (id) ON public.pp_probe_keep TO orion_readonly; GRANT SELECT ON public.pp_probe_keep TO {OTHER};", "--ask-juniper") == 0
        _q(pg, "REVOKE SELECT ON pp_probe_keep FROM orion_readonly")
        lines = log.read_text().splitlines()
        assert [r[2] for r in recorded()[before:]] == ["standing_yes", "juniper_prompt", "juniper_prompt", "juniper_prompt"]
        lines = [ln for ln in lines if "not merged yet" not in ln and door.NOTHING_NEW_AFTER_COMMIT not in ln]      # those were looked at above
        assert len(lines) == 3 and " GRANTED orion_readonly " in lines[0] and lines[1].endswith("juniper_said='yes to the prompt: lets the reader role in too'")
    finally:
        _q(pg, "DROP VIEW IF EXISTS pp_probe_v, pp_probe_old; DROP SCHEMA IF EXISTS pp_other CASCADE")
        if not had_record:
            _q(pg, "DROP TABLE IF EXISTS orion_read_grant_applied")
        if not had_event:
            _q(pg, "DROP TABLE IF EXISTS temporal_self_event")

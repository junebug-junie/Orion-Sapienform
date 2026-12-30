"""scripts/threads_open_reads.py against a real Postgres: it passes only when every login that runs the leak guard can read the tables.

``ORION_MEMORY_EPISODE_TEST_DATABASE_URL`` is the admin URL of a throw-away server."""

from __future__ import annotations

import os
import re
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))
import threads_open_reads as opener  # noqa: E402

ADMIN_DSN = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")
postgres = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
SQL = ROOT / "services/orion-sql-db"


def test_the_columns_come_from_the_grant_file():
    from orion.memory.mesh_edge import THREAD_TABLES

    assert set(opener.GUARDED) == set(THREAD_TABLES)      # the script opens what the guard reads
    columns = opener.granted_columns()
    assert set(opener.GUARDED) < set(columns) and "chat_thread_outage" in columns and "raw_answer" in columns["chat_thread_keep"]


@pytest.fixture()
def db(monkeypatch):
    """A database with logins of its own, so that nothing is shared with another test."""
    import psycopg2

    name = f"threads_{uuid.uuid4().hex[:12]}"
    admin = psycopg2.connect(ADMIN_DSN)
    admin.autocommit = True
    cur = admin.cursor()
    cur.execute(f"CREATE DATABASE {name}")
    dsn = re.sub(r"/[^/?]*(\?|$)", rf"/{name}\1", ADMIN_DSN)
    logins = {x: f"{x}_{name[-8:]}" for x in opener.LOGINS}
    for role in logins.values():
        cur.execute(f"CREATE ROLE {role}")
    cur.execute(f"ALTER ROLE {logins['orion_readonly']} SET search_path = orion_scope, public")
    monkeypatch.setattr(opener, "READER", logins["orion_readonly"])
    monkeypatch.setenv("ORION_APPLIED_GRANTS_LOG", "/nowhere/grants.log")      # never this host's own
    monkeypatch.setattr(opener, "LOGINS", tuple(logins.values()))

    def run_sql(sql):
        conn = psycopg2.connect(dsn)
        conn.autocommit = True
        conn.cursor().execute(sql)
        conn.close()

    try:
        yield dsn, logins, run_sql
    finally:
        cur.execute(f"DROP DATABASE {name} WITH (FORCE)")
        for role in logins.values():
            cur.execute(f"DROP ROLE {role}")
        admin.close()


@postgres
def test_it_is_ready_only_when_every_login_can_read_and_orion_can_see_that_it_happened(db, tmp_path, monkeypatch):
    import psycopg2

    dsn, logins, run_sql = db
    said: list[str] = []
    asked: list[str] = []

    def go(*, check=False, services="applied services=5", orion=lambda: 0):
        said.clear()
        asked.clear()
        return opener.run(check=check, connect=lambda: psycopg2.connect(dsn), say=said.append,
                          grant_services=lambda s: asked.append("services") or services, grant_orion=lambda a: asked.append("orion") or orion())

    assert go() == 1 and "Pull PR #6036 first" in said[0] and not asked      # no table yet: nothing is granted
    run_sql((SQL / "manual_migration_chat_threads_v1.sql").read_text())
    run_sql((SQL / "manual_migration_orion_read_grant_applied_v1.sql").read_text())
    assert go(check=True) == 1 and not asked and sum("FAILED read" in s for s in said) == 6 + 3 * 5
    assert go(services="failed reason=needs_a_person") == 1 and asked == ["services"]
    assert go(orion=lambda: 1) == 1 and asked == ["services", "orion"]
    assert go() == 1 and "NOT READY: do not merge PR #6037" in said      # both tools say yes and nothing was opened

    others = [r for x, r in logins.items() if x != "orion_readonly"]
    run_sql(f"GRANT SELECT ON {', '.join(opener.GUARDED)} TO {', '.join(others[:-1])}")
    grant = (ROOT / opener.GRANT).read_text().replace("TO orion_readonly", f"TO {logins['orion_readonly']}")
    assert go(orion=lambda: run_sql(grant) or 0) == 1      # one login still can not, and there is no row
    assert sum("FAILED read" in s for s in said) == 5 and any("receipt" in s for s in said)

    run_sql(f"GRANT SELECT ON {', '.join(opener.GUARDED)} TO {others[-1]}")
    assert go(check=True) == 1 and not any("FAILED read" in s for s in said)      # only the row is missing
    run_sql(f"INSERT INTO orion_read_grant_applied (grant_file, file_blob, approved_by, opened) VALUES ('{opener.GRANT}', 'x', 'standing_yes', 'y')")
    assert go(check=True) == 0 and said[-1].startswith("READY")
    assert go() == 0 and asked == ["services"]      # Orion's grant is live and has its row, so it is not applied again

    # Orion's grant went through and then said that something blind may be open. The reads work and the row is there, so only the log knows.
    log, checks = tmp_path / "grants.log", tmp_path / "checks.log"
    monkeypatch.setenv("ORION_APPLIED_GRANTS_LOG", str(log))
    monkeypatch.setenv("ORION_REBUILD_LOG", str(checks))
    for alarm in ("OPEN_AFTER_COMMIT", "NOT_CHECKED_AFTER_COMMIT"):
        checks.write_text("2027-01-01T10:00:00Z post_pull BLIND_GATE ok findings=0\n")      # from before the alarm
        log.write_text(f"2027-01-01T11:00:00+00:00 GRANTED orion_readonly host=h file={opener.GRANT} blob=x\n2027-01-01T11:00:05+00:00 {alarm} file={opener.GRANT} blob=x what='y'\n")
        assert go() == 1 and any(alarm in s for s in said) and go(check=True) == 1
        with checks.open("a") as f:
            f.write("2027-01-01T11:20:00Z post_pull BLIND_GATE ok findings=0\n")      # it may have begun before the grant
        assert go(check=True) == 1
        with checks.open("a") as f:
            f.write("2027-01-01T12:00:00Z post_pull BLIND_GATE failed kinds=label_readable\n")
        assert go(check=True) == 1
        with checks.open("a") as f:
            f.write("2027-01-01T14:00:00Z post_pull BLIND_GATE ok findings=0\n")
        assert go(check=True) == 0

    # A run that was killed between the grant and its look left only GRANTED. A look that found nothing says so.
    granted = f"2027-01-01T15:00:00+00:00 GRANTED orion_readonly host=h file={opener.GRANT} blob=x\n"
    log.write_text(granted)
    assert go(check=True) == 1 and any("never finished" in s for s in said)
    log.write_text(granted + f"2027-01-01T15:00:05+00:00 {opener.orion_grant.NOTHING_NEW_AFTER_COMMIT} file={opener.GRANT} blob=x\n")
    assert go(check=True) == 0
    log.write_text(log.read_text() + granted)      # a second grant, killed in its turn
    assert go(check=True) == 1
    log.unlink()

    run_sql(f"REVOKE SELECT (raw_answer) ON chat_thread_keep FROM {logins['orion_readonly']}")
    assert go(check=True) == 1 and sum("FAILED read" in s for s in said) == 1      # one column is enough

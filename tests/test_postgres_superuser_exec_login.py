"""The deploy path must log in to the database as the postgres OS user.

Since 2026-12-12 the database container accepts a local ``postgres`` login only from the postgres OS
user (pg_hba ``local all postgres peer``). ``docker exec ... psql -U postgres`` runs as root and is
refused. The deploy checks read nothing for three days and only a log line said so (issue #5102).
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# Run unattended, or run or printed for a person during a deploy or an outage.
DEPLOY_PATH = (
    "orion/sql_migration_drift.py",
    "scripts/apply_post_pull_migrations.py",
    "scripts/check_cortex_census_view_live.py",
    "scripts/check_orion_readonly_blind_live.py",
    "scripts/check_orion_readonly_view_live.py",
    "scripts/claude_tools_consent_report.py",
    "scripts/outage_power.sh",
    "scripts/rebuild_services_from_git_diff.sh",
    "scripts/session_roundup_recon.py",
)
# A docker exec, as shell text or as an argv list, up to the client it runs.
EXEC = re.compile(
    r"""docker(?:["']\s*,\s*["']|\s+)exec\b(?P<args>(?:(?!docker|`).){0,220}?)\b(?P<client>psql|pg_dump|pg_dumpall|pg_restore)\b""",
    re.S | re.I,
)
AS_POSTGRES = re.compile(r"""(?:-u|--user)(?:["']\s*,\s*["']|\s+|=)postgres\b""")


def old_form(text: str) -> list[str]:
    return [m.group(0) for m in EXEC.finditer(text) if not AS_POSTGRES.search(m.group("args"))]


@pytest.mark.parametrize("rel", DEPLOY_PATH)
def test_deploy_path_logs_in_as_the_postgres_os_user(rel: str) -> None:
    text = (REPO / rel).read_text(encoding="utf-8")
    assert EXEC.search(text), f"{rel}: no docker exec psql found; the pattern went blind or the file moved on"
    assert old_form(text) == []


@pytest.mark.parametrize(
    "bad",
    [
        'docker exec -i orion-athena-sql-db psql -U postgres -d conjourney',
        '["docker", "exec", "-i", SQL_DB, "psql", "-X", "-U", "postgres"]',
        "['docker', 'exec', 'orion-athena-sql-db', 'pg_dump', '-U', 'postgres']",
        '["docker", "exec", *(["-i"] if stdin else []), SQL_DB, *PSQL]',
    ],
)
def test_the_old_form_is_caught(bad: str) -> None:
    assert old_form(bad)


def test_the_new_form_passes() -> None:
    assert not old_form("docker exec -u postgres -i orion-athena-sql-db psql -U postgres")
    assert not old_form("docker exec --user postgres orion-athena-sql-db psql")
    assert not old_form('["docker", "exec", "-u", "postgres", "-i", SQL_DB, "psql"]')


def test_scripts_sql_headers_use_postgres_os_user_for_superuser_psql() -> None:
    """Issue #4833: copy-paste apply/verify commands in scripts/sql/*.sql must include -u postgres."""
    exec_pg = re.compile(
        r"docker\s+exec\b(?P<args>(?:(?!docker|`).){0,220}?)\bpsql\b[^\n]*-U\s+postgres\b"
    )
    bad: list[str] = []
    for path in sorted((REPO / "scripts" / "sql").glob("*.sql")):
        text = path.read_text(encoding="utf-8")
        for m in exec_pg.finditer(text):
            if not AS_POSTGRES.search(m.group("args")):
                bad.append(f"{path.name}: {m.group(0)}")
    assert bad == []

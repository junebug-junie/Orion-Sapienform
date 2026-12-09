"""The pilot role SQL grants exactly what the registry lists (D1 patch 2, orion-exo-exploration).

scripts/sql/2026-12-09_create_role_orion_exo_exploration.sql is applied by hand. If someone edits the
registry's privileges for the service, or the SQL, without the other, this test fails.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SQL = REPO / "scripts" / "sql" / "2026-12-09_create_role_orion_exo_exploration.sql"
REGISTRY = REPO / "config" / "integration" / "postgres_table_writers.yaml"
SERVICE = "orion-exo-exploration"
ROLE = "orion_exo_exploration"

GRANT_RE = re.compile(r"^GRANT ([A-Z, ]+) ON (public\.\w+) TO (\w+);$", re.M)


def _sql_code() -> str:
    return "\n".join(l for l in SQL.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("--"))


def test_table_grants_equal_the_registry() -> None:
    reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    entry = reg["services"][SERVICE]
    want = {t["name"]: set(t["privileges"]) for t in entry["tables"]}
    got: dict[str, set[str]] = {}
    for privs, table, role in GRANT_RE.findall(_sql_code()):
        assert role == ROLE
        got.setdefault(table, set()).update(p.strip() for p in privs.split(","))
    assert got == want
    assert entry["role"] == entry["current_role"] == ROLE
    assert entry["superuser_dsn"] is False


def test_the_role_is_limited_and_the_password_is_never_in_the_file() -> None:
    code = _sql_code()
    assert "GRANT CONNECT ON DATABASE conjourney TO orion_exo_exploration;" in code
    assert "GRANT USAGE ON SCHEMA public TO orion_exo_exploration;" in code
    assert "GRANT CREATE" not in code and "ALL PRIVILEGES" not in code
    for flag in ("NOSUPERUSER", "NOCREATEDB", "NOCREATEROLE", "NOBYPASSRLS"):
        assert code.count(flag) == 2  # both the CREATE and the ALTER branch
    assert ":'pw'" in code
    assert "PASSWORD '" not in code  # only PASSWORD %L, filled from the psql variable


def test_env_example_names_the_limited_role_with_no_password() -> None:
    env = (REPO / "services" / SERVICE / ".env_example").read_text(encoding="utf-8")
    assert "EXO_EXPLORATION_PG_DSN=postgresql://orion_exo_exploration:@orion-athena-sql-db:5432/conjourney" in env
    assert "postgresql://postgres:" not in env

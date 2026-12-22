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


def test_service_required_privileges_equal_the_registry() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "exo_ddl", REPO / "services" / SERVICE / "app" / "storage" / "ddl.py")
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod  # dataclasses look the module up while the class is built
    spec.loader.exec_module(mod)
    reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    want = {t["name"]: set(t["privileges"]) for t in reg["services"][SERVICE]["tables"]}
    got = {f"public.{t}": set(p) for t, p in mod.REQUIRED_PRIVILEGES.items()}
    assert got == want


def test_orion_readonly_gets_select_only_on_the_four_exo_tables() -> None:
    sql = (REPO / "scripts" / "sql" / "2026-12-09_grant_orion_readonly_exo_exploration.sql").read_text()
    body = "\n".join(l.split("--", 1)[0] for l in sql.splitlines())
    grants = re.findall(r"GRANT (\w+) ON (public\.\w+) TO (\w+);", body)
    reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    tables = {t["name"] for t in reg["services"][SERVICE]["tables"]}
    assert sorted(grants) == sorted(("SELECT", t, "orion_readonly") for t in tables)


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

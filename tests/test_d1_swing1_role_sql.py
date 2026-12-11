"""Swing 1 role SQL matches the registry, and the six root-env writers stop copying the superuser URL.

The SQL files are hand-applied. They are not applied by this test. The ceiling stays 23: these
six .env_example files never contained postgresql://postgres:.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.postgres.role_sql import (  # noqa: E402
    grants_for,
    render_role_sql,
    sequences_for,
)

REGISTRY = REPO / "config" / "integration" / "postgres_table_writers.yaml"
HOST_REACH = REPO / "config" / "integration" / "host_reach.yaml"

SERVICES = (
    "orion-durable-runs",
    "orion-gpu-pool",
    "orion-hardware-watch",
    "orion-memory-consolidation",
    "orion-prediction",
    "orion-vision-window",
)

GRANT_RE = re.compile(
    r"^GRANT ([A-Z, ]+) ON ((?:public|gpu_pool)\.\w+) TO (\w+);$", re.M)
SEQ_RE = re.compile(r"^GRANT USAGE, SELECT ON SEQUENCE (\S+) TO (\w+);$", re.M)


def _reg() -> dict:
    return yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))


def _sql_path(role: str) -> Path:
    return REPO / "scripts" / "sql" / f"2026-12-11_create_role_{role}.sql"


def _code(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("--"))


def test_each_role_file_equals_the_renderer_and_the_registry() -> None:
    reg = _reg()
    for service in SERVICES:
        entry = reg["services"][service]
        role = entry["role"]
        text = _sql_path(role).read_text(encoding="utf-8")
        assert text == render_role_sql(reg, service)
        want = grants_for(reg, service)
        got: dict[str, set[str]] = {}
        for privs, table, who in GRANT_RE.findall(_code(text)):
            assert who == role
            got.setdefault(table, set()).update(p.strip() for p in privs.split(","))
        assert got == want
        seqs = SEQ_RE.findall(_code(text))
        assert [name for name, who in seqs] == sequences_for(want)
        assert all(who == role for _name, who in seqs)
        assert entry["current_role"] == role
        assert entry["superuser_dsn"] is False
        assert entry["dsn_from_root_env"] is False


def test_the_role_is_limited_and_the_password_is_never_in_the_file() -> None:
    reg = _reg()
    for service in SERVICES:
        role = reg["services"][service]["role"]
        code = _code(_sql_path(role).read_text(encoding="utf-8"))
        assert f"GRANT CONNECT ON DATABASE conjourney TO {role};" in code
        assert "GRANT CREATE" not in code
        assert "ALL PRIVILEGES" not in code
        assert "CREATE TABLE" not in code
        assert "CREATE INDEX" not in code
        assert "CREATE SCHEMA" not in code
        for flag in ("NOSUPERUSER", "NOCREATEDB", "NOCREATEROLE", "NOBYPASSRLS"):
            assert code.count(flag) == 2
        assert ":'pw'" in code
        assert "PASSWORD '" not in code


def test_prediction_may_set_role_to_orion_readonly_and_nobody_else_may() -> None:
    reg = _reg()
    for service in SERVICES:
        role = reg["services"][service]["role"]
        code = _code(_sql_path(role).read_text(encoding="utf-8"))
        if service == "orion-prediction":
            assert "GRANT orion_readonly TO orion_prediction;" in code
        else:
            assert "GRANT orion_readonly" not in code


def test_env_examples_name_the_role_with_an_empty_password() -> None:
    reg = _reg()
    for service in SERVICES:
        role = reg["services"][service]["role"]
        env = (REPO / "services" / service / ".env_example").read_text(encoding="utf-8")
        short = service.removeprefix("orion-").replace("-", "_").upper()
        line = f"{short}_PG_DSN=postgresql://{role}:@orion-athena-sql-db:5432/conjourney"
        assert line in env
        assert "postgresql://postgres:" not in env


def test_compose_stops_copying_the_root_superuser_url() -> None:
    for service in SERVICES:
        text = (REPO / "services" / service / "docker-compose.yml").read_text(encoding="utf-8")
        assert "${POSTGRES_URI}" not in text
        short = service.removeprefix("orion-").replace("-", "_").upper()
        assert f"POSTGRES_URI=${{{short}_PG_DSN}}" in text


def test_the_ceiling_stays_23() -> None:
    doc = yaml.safe_load(HOST_REACH.read_text(encoding="utf-8"))
    assert doc["superuser_dsn_ceiling"]["count"] == 23


def test_the_checkpoint_ledger_is_select_only() -> None:
    reg = _reg()
    for service, table in (
        ("orion-durable-runs", "public.checkpoint_migrations"),
        ("orion-gpu-pool", "gpu_pool.checkpoint_migrations"),
    ):
        role = reg["services"][service]["role"]
        code = _code(_sql_path(role).read_text(encoding="utf-8"))
        assert f"GRANT SELECT ON {table} TO {role};" in code
        assert f"GRANT SELECT, INSERT ON {table}" not in code
        entry = next(t for t in reg["services"][service]["tables"] if t["name"] == table)
        assert entry["privileges"] == ["SELECT"]
        assert entry["select_only"]["why"]


def test_app_sql_names_only_tables_the_role_can_use() -> None:
    from orion.postgres.sql_grant_scan import missing_app_grants

    reg = _reg()
    for service in SERVICES:
        missing = missing_app_grants(REPO, reg, service)
        assert missing == [], missing

"""Swing 1 role SQL matches the registry, and the six root-env writers stop copying the superuser URL.

The SQL files are hand-applied. They are not applied by this test. These six .env_example files
never contained postgresql://postgres:, so this swing did not lower the ceiling. A later swing may.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.postgres.role_sql import (  # noqa: E402
    update_columns_for,
    grants_for,
    render_role_sql,
    sequences_for,
)

REGISTRY = REPO / "config" / "integration" / "postgres_table_writers.yaml"

SERVICES = (
    "orion-durable-runs",
    "orion-gpu-pool",
    "orion-hardware-watch",
    "orion-memory-consolidation",
    "orion-prediction",
    "orion-vision-window",
)

# A column-limited UPDATE reads 'GRANT UPDATE ("col", ...) ON ...'. It still counts as UPDATE on that table.
GRANT_RE = re.compile(
    r'^GRANT ([A-Z, ]+?)(?: \("[a-z0-9_]+"(?:, "[a-z0-9_]+")*\))? ON ((?:public|gpu_pool)\.\w+) TO (\w+);$', re.M)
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


def test_an_update_limited_to_columns_is_granted_on_those_columns_only() -> None:
    """The design gives orion-durable-runs UPDATE on used_by_letter_date and no other column of a letter input."""
    reg = _reg()
    assert update_columns_for(reg, "orion-durable-runs") == {
        "public.orion_letter_input": ("used_by_letter_date",), "public.orion_need_reach": ("quiet_at",),
        "public.orion_need_refusal": ("last_at", "passes")}
    assert "UPDATE" in grants_for(reg, "orion-durable-runs")["public.orion_letter_input"]
    code = _code(render_role_sql(reg, "orion-durable-runs"))
    lines = [line for line in code.splitlines() if " ON public.orion_letter_input " in line]
    # The revoke comes before the column grant: REVOKE UPDATE on a table also takes its column grants away.
    assert lines == [
        "GRANT SELECT ON public.orion_letter_input TO orion_durable_runs;",
        "REVOKE UPDATE ON public.orion_letter_input FROM orion_durable_runs;",
        'GRANT UPDATE ("used_by_letter_date") ON public.orion_letter_input TO orion_durable_runs;',
    ]
    assert code.index("BEGIN;") < code.index(lines[1]) < code.index("COMMIT;")   # one transaction: no gap without UPDATE
    # Without the key the same entry is UPDATE on the whole table. That is what the key takes away.
    for service in reg["services"].values():
        for table in service.get("tables") or []:
            for shared in table.get("shared_writers") or []:
                shared.pop("update_columns", None)
    assert ("GRANT SELECT, UPDATE ON public.orion_letter_input TO orion_durable_runs;"
            in render_role_sql(reg, "orion-durable-runs"))
    # A primary entry can carry the key too. With UPDATE as its only privilege there is no whole-table line.
    own = {"services": {"orion-x": {"role": "orion_x", "tables": [
        {"name": "public.t", "privileges": ["UPDATE"], "update_columns": ["a", "b"]}]}}}
    assert update_columns_for(own, "orion-x") == {"public.t": ("a", "b")}
    # A column named like a keyword is still a name: every column is quoted.
    own["services"]["orion-x"]["tables"][0]["update_columns"] = ["end", "user"]
    assert 'GRANT UPDATE ("end", "user") ON public.t TO orion_x;' in render_role_sql(own, "orion-x")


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


def test_these_six_env_examples_are_not_what_the_ceiling_counts() -> None:
    """Swing 1 did not lower the ceiling. These six files were never on it."""
    for service in SERVICES:
        env = (REPO / "services" / service / ".env_example").read_text(encoding="utf-8")
        assert "postgresql://postgres:" not in env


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

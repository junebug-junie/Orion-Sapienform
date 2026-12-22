"""Swing 2 role SQL matches the registry, and five readers stop shipping a superuser URL.

The SQL files are hand-applied. They are not applied by this test. These five .env_example files
lost postgresql://postgres:. A later swing lowers the ceiling further; this test only checks that
these five stay off it and that the count matches the registry.
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.postgres.role_sql import (  # noqa: E402
    grants_for,
    pg_dsn_env_key,
    render_role_sql,
    sequences_for,
)
from orion.prediction.signal_history_sql import (  # noqa: E402
    PE_HISTORY_TABLE,
    SIGNAL_HISTORY_TABLE,
)

REGISTRY = REPO / "config" / "integration" / "postgres_table_writers.yaml"
HOST_REACH = REPO / "config" / "integration" / "host_reach.yaml"

SERVICES = (
    "orion-actions",
    "orion-equilibrium-service",
    "orion-pageindex",
    "orion-state-service",
    "orion-world-pulse",
)

COMPOSE_LINE = {
    "orion-actions": "POSTGRES_URI=${ACTIONS_PG_DSN}",
    "orion-equilibrium-service": "EQUILIBRIUM_METACOG_GENERATIVE_POSTGRES_URI=${EQUILIBRIUM_SERVICE_PG_DSN}",
    "orion-pageindex": "JOURNAL_PG_DSN: ${PAGEINDEX_PG_DSN}",
    "orion-state-service": "POSTGRES_URI=${STATE_SERVICE_PG_DSN}",
    "orion-world-pulse": "WORLD_PULSE_SOURCE_HEALTH_DB_URL=${WORLD_PULSE_PG_DSN}",
}

GRANT_RE = re.compile(r"^GRANT ([A-Z, ]+) ON ((?:public|gpu_pool)\.\w+) TO (\w+);$", re.M)
WRITE_PRIV = re.compile(r"\b(INSERT|UPDATE|DELETE|TRUNCATE|REFERENCES|TRIGGER)\b")
_WRITE_SQL = re.compile(
    r"\bINSERT\s+INTO\b|\bDELETE\s+FROM\b|\bON\s+CONFLICT\b|\bUPDATE\s+\w+\s+SET\b",
    re.IGNORECASE,
)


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
        role = entry["target_role"]
        text = _sql_path(role).read_text(encoding="utf-8")
        assert text == render_role_sql(reg, service)
        assert "D1 swing 2" in text
        assert "can only read" in text
        want = grants_for(reg, service)
        got: dict[str, set[str]] = {}
        for privs, table, who in GRANT_RE.findall(_code(text)):
            assert who == role
            got.setdefault(table, set()).update(p.strip() for p in privs.split(","))
        assert got == want
        assert sequences_for(want) == []
        assert "role" not in entry
        assert entry["current_role"] == role
        assert entry["superuser_dsn"] is False
        assert entry["dsn_env_keys"] == [pg_dsn_env_key(service)]


def test_the_role_can_only_select_and_the_password_is_never_in_the_file() -> None:
    reg = _reg()
    for service in SERVICES:
        role = reg["services"][service]["target_role"]
        code = _code(_sql_path(role).read_text(encoding="utf-8"))
        assert f"GRANT CONNECT ON DATABASE conjourney TO {role};" in code
        assert "GRANT USAGE ON SCHEMA public TO " + role in code
        assert "GRANT CREATE" not in code
        assert "ALL PRIVILEGES" not in code
        assert "CREATE TABLE" not in code
        assert "SEQUENCE" not in code
        assert "GRANT orion_readonly" not in code
        assert WRITE_PRIV.search(code) is None
        for flag in ("NOSUPERUSER", "NOCREATEDB", "NOCREATEROLE", "NOBYPASSRLS"):
            assert code.count(flag) == 2
        assert ":'pw'" in code
        assert "PASSWORD '" not in code
        assert "postgresql://postgres:" not in code


def test_env_examples_name_the_role_with_an_empty_password() -> None:
    reg = _reg()
    for service in SERVICES:
        role = reg["services"][service]["target_role"]
        env = (REPO / "services" / service / ".env_example").read_text(encoding="utf-8")
        line = f"{pg_dsn_env_key(service)}=postgresql://{role}:@orion-athena-sql-db:5432/conjourney"
        assert line in env
        assert "postgresql://postgres:" not in env


def test_pageindex_keeps_its_other_sql_urls_empty() -> None:
    lines = (REPO / "services" / "orion-pageindex" / ".env_example").read_text(encoding="utf-8").splitlines()
    for key in ("PAGEINDEX_SQL_DATABASE_URL", "ENDOGENOUS_RUNTIME_SQL_DATABASE_URL", "SQL_DATABASE_URL"):
        assert f"{key}=" in lines
    sql = _sql_path("orion_pageindex").read_text(encoding="utf-8")
    assert "does not open this login" in sql


def test_compose_stops_shipping_a_superuser_default() -> None:
    for service in SERVICES:
        text = (REPO / "services" / service / "docker-compose.yml").read_text(encoding="utf-8")
        assert "${POSTGRES_URI}" not in text
        assert "postgresql://postgres:" not in text
        assert COMPOSE_LINE[service] in text
    pulse = (REPO / "services" / "orion-world-pulse" / "docker-compose.yml").read_text(encoding="utf-8")
    assert "WORLD_PULSE_READ_HISTORY_DB_URL=${WORLD_PULSE_PG_DSN}" in pulse


def test_settings_defaults_are_not_the_superuser() -> None:
    for rel in (
        "services/orion-equilibrium-service/app/settings.py",
        "services/orion-pageindex/app/settings.py",
        "services/orion-state-service/app/settings.py",
    ):
        assert "postgresql://postgres:" not in (REPO / rel).read_text(encoding="utf-8")


def test_tables_the_scanner_cannot_see_are_still_granted() -> None:
    reg = _reg()
    eq = reg["services"]["orion-equilibrium-service"]["reads"]
    assert f"public.{PE_HISTORY_TABLE}" in eq
    assert f"public.{SIGNAL_HISTORY_TABLE}" in eq
    assert reg["services"]["orion-pageindex"]["reads"] == ["public.journal_entry_index"]
    assert reg["services"]["orion-state-service"]["reads"] == ["public.spark_telemetry"]
    for service, table in (
        ("orion-equilibrium-service", f"public.{PE_HISTORY_TABLE}"),
        ("orion-equilibrium-service", f"public.{SIGNAL_HISTORY_TABLE}"),
        ("orion-pageindex", "public.journal_entry_index"),
        ("orion-state-service", "public.spark_telemetry"),
    ):
        role = reg["services"][service]["target_role"]
        code = _code(_sql_path(role).read_text(encoding="utf-8"))
        assert f"GRANT SELECT ON {table} TO {role};" in code


def test_these_five_files_stay_off_the_ceiling() -> None:
    doc = yaml.safe_load(HOST_REACH.read_text(encoding="utf-8"))
    listed = subprocess.run(
        ["git", "ls-files", "*.env_example"], cwd=REPO, check=True, capture_output=True, text=True,
    )
    files = [
        rel for rel in listed.stdout.splitlines()
        if "postgresql://postgres:" in (REPO / rel).read_text(encoding="utf-8")
    ]
    assert len(files) == doc["superuser_dsn_ceiling"]["count"]
    assert ".env_example" in files
    for service in SERVICES:
        assert f"services/{service}/.env_example" not in files


def _sql_strings(path: Path) -> list[str]:
    """String constants that are not docstrings. A docstring can name another service's write."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs: set[int] = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list) or not body:
            continue
        first = body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            docs.add(id(first.value))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            found.append(node.value)
        elif isinstance(node, ast.JoinedStr):
            parts: list[str] = []
            for value in node.values:
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    parts.append(value.value)
                else:
                    parts.append(" ")
            found.append("".join(parts))
    return found


def test_these_readers_do_not_carry_write_sql() -> None:
    """A SELECT-only role is a lie if the service's own code writes. Docstrings do not count.

    services/orion-actions/app/world_pulse_journal.py names ON CONFLICT in its module docstring.
    That sentence is about durable-runs' store, not a statement actions runs.
    """
    paths = [REPO / "orion" / "self_monitor" / "gate.py"]
    for service in SERVICES:
        paths.extend(sorted((REPO / "services" / service / "app").rglob("*.py")))
    hits = [
        f"{path.relative_to(REPO)}: {text.strip()[:80]}"
        for path in paths
        for text in _sql_strings(path)
        if _WRITE_SQL.search(text)
    ]
    assert hits == []
    eval_text = (REPO / "services/orion-world-pulse/evals/run_arxiv_source_eval.py").read_text(encoding="utf-8")
    assert "text(ax.SEEN_ARXIV_URLS_SQL)" in eval_text
    assert _WRITE_SQL.search(eval_text) is None
    adapter = (REPO / "services/orion-world-pulse/app/services/ingest/arxiv_api_adapter.py").read_text(encoding="utf-8")
    assert "SELECT url FROM world_pulse_read_seed" in adapter

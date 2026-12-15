"""Swing 1 role SQL matches the registry, and the six root-env writers stop copying the superuser URL.

The SQL files are hand-applied. They are not applied by this test. The ceiling stays 23: these
six .env_example files never contained postgresql://postgres:.
"""
from __future__ import annotations

import ast
import re
import sys
import tempfile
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


def test_a_long_upsert_and_a_row_lock_need_update() -> None:
    from orion.postgres.sql_grant_scan import _needs_update, missing_app_grants, sql_blobs

    store = (REPO / "services/orion-durable-runs/app/personality_store.py").read_text(encoding="utf-8")
    blob = next(
        b for b in sql_blobs(store)
        if "INSERT INTO personality_disposition" in b and "DO UPDATE" in b
    )
    gap = blob.lower().index("on conflict") - blob.lower().index("personality_disposition")
    assert gap > 900
    assert _needs_update(blob, "personality_disposition")
    nothing = "INSERT INTO personality_weight_history (a) VALUES (1) ON CONFLICT (a) DO NOTHING"
    assert _needs_update(nothing, "personality_weight_history") is False

    service = "orion-scan-fixture"
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw)
        app = root / "services" / service / "app"
        app.mkdir(parents=True)
        cols = ", ".join(f"c{i}" for i in range(120))
        (app / "wide.py").write_text(
            "UPSERT = \"\"\"\n"
            f"INSERT INTO wide_upsert ({cols})\nVALUES ({cols})\n"
            "ON CONFLICT (c0) DO UPDATE SET c0 = EXCLUDED.c0\n"
            "\"\"\"\n"
            "LOCK = \"\"\"\nSELECT id FROM locked_row WHERE id = 1 FOR UPDATE\n\"\"\"\n"
            "NOTHING = \"\"\"\n"
            "INSERT INTO only_insert (a) VALUES (1) ON CONFLICT (a) DO NOTHING\n"
            "\"\"\"\n",
            encoding="utf-8",
        )
        reg = {"services": {service: {"tables": [
            {"name": "public.wide_upsert", "privileges": ["INSERT", "SELECT"]},
            {"name": "public.locked_row", "privileges": ["SELECT"]},
            {"name": "public.only_insert", "privileges": ["INSERT", "SELECT"]},
        ], "reads": []}}}
        missing = missing_app_grants(root, reg, service)
    assert any(line.endswith("upserts public.wide_upsert without UPDATE") for line in missing), missing
    assert any(line.endswith("locks public.locked_row without UPDATE") for line in missing), missing
    assert not any("only_insert" in line for line in missing), missing


# SQL memory-consolidation runs from shared orion/ modules. Kept by hand: add a module here when the service imports it. The app scan cannot see these files (issue #5056),
# so the role shipped without them and no chat window became a memory for three days (issue #5152).
# None = every function and constant in the file.
CONSOLIDATION_SHARED_SQL = {
    "orion/memory/consolidation_grammar.py": None,
    "orion/memory/episode/report.py": None,
    "orion/memory/crystallization/repository.py": (
        "_load_children", "insert_crystallization", "update_crystallization", "get_crystallization",
        "list_crystallizations", "find_exact_duplicates", "insert_history", "insert_concept_relation_decision",
    ),
    "orion/core/storage/memory_cards.py": ("insert_card",),
    "orion/memory/episode/confirmation.py": None,
    "orion/substrate/graph_journal.py": None,
    "orion/memory_graph/draft_repository.py": ("insert_pending_draft",),
}
_VERB_PRIV = {"from": "SELECT", "join": "SELECT", "into": "INSERT", "update": "UPDATE", "delete": "DELETE"}


def _shared_sql_needs() -> set[tuple[str, str]]:
    from orion.postgres.sql_grant_scan import _CTE, _INTRO, _needs_update, _qualify, _registry_tables, sql_blobs

    known = _registry_tables(_reg())
    needs: set[tuple[str, str]] = set()
    for rel, names in CONSOLIDATION_SHARED_SQL.items():
        code = (REPO / rel).read_text(encoding="utf-8")
        if names is not None:
            found = {
                node.name: ast.get_source_segment(code, node) or ""
                for node in ast.parse(code).body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            assert set(names) <= set(found), f"{rel}: renamed or removed {set(names) - set(found)}"
            code = "\n\n".join(found[name] for name in names)
        for blob in sql_blobs(code):
            ctes = {name.lower() for name in _CTE.findall(blob)}
            for kind, schema, name in _INTRO.findall(blob):
                table = _qualify(schema.lower() or None, name, known)
                if not table or name.lower() in ctes:
                    continue
                verb = kind.lower().split()[0]
                needs.add((table, _VERB_PRIV[verb]))
                # Postgres also wants SELECT to return or match a row, and UPDATE for an upsert or a row lock.
                if verb == "into" and re.search(r"(?i)\breturning\b|\bon\s+conflict\s*\(", blob):
                    needs.add((table, "SELECT"))
                if _needs_update(blob, name):
                    needs.add((table, "UPDATE"))
    return needs


def test_memory_consolidation_can_run_the_shared_sql_it_imports() -> None:
    needs = _shared_sql_needs()
    # The scan must see the tables that were refused live, or an empty scan would pass.
    for seen in (
        ("public.grammar_events", "SELECT"),
        ("public.memory_crystallizations", "SELECT"),
        ("public.memory_crystallizations", "INSERT"),
        ("public.memory_crystallizations", "UPDATE"),
        ("public.memory_crystallization_history", "INSERT"),
        ("public.memory_cards", "INSERT"),
        ("public.memory_concept_relation_decisions", "SELECT"),
        ("public.episode_distill_run", "SELECT"),
    ):
        assert seen in needs, seen
    grants = grants_for(_reg(), "orion-memory-consolidation")
    missing = sorted(f"{table}: {priv}" for table, priv in needs if priv not in grants.get(table, set()))
    assert missing == [], missing

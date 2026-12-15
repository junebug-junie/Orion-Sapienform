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


# SQL memory-consolidation runs from shared orion/ modules. Kept by hand: add a module here when the service
# imports it. The app scan cannot see these files (issue #5056), so the role shipped without them and no chat
# window became a memory for three days (issue #5152).
# None = every function and constant in the file. Where functions are named,
# test_every_shared_function_the_service_reaches_is_in_the_list fails on a call to one that is not.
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


def _module_file(module: str, app_root: Path, repo: Path) -> Path | None:
    base = (app_root if module.split(".")[0] == "app" else repo).joinpath(*module.split("."))
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file():
            return path
    return None


def _imports(tree: ast.AST, package: list[str]) -> list[tuple[str, str | None, str]]:
    """(module, imported name or None, local name), relative imports resolved. Function-level imports count."""
    out: list[tuple[str, str | None, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(a.name, None, a.asname or a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = ".".join(package[: len(package) - node.level + 1] + ([module] if module else []))
            out += [(module, a.name, a.asname or a.name) for a in node.names]
    return out


def _dotted(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join(reversed([*parts, node.id])) if isinstance(node, ast.Name) else ""


def _unlisted_shared_functions(app_root: Path, listed: dict[str, tuple[str, ...] | None], repo: Path = REPO) -> set[str]:
    """Functions of the partly listed files that code reachable from app_root/app uses, and the list leaves out.

    Follows imports, because the service reaches most of this SQL through orion/ code, not from app/ itself.
    A package that re-exports one of these functions is not a use; importing it from that package is.
    """
    functions: dict[str, set[str]] = {}
    wanted: dict[str, str] = {}
    for rel, names in listed.items():
        if names is None:
            continue
        wanted[rel.removesuffix(".py").replace("/", ".")] = rel
        tree = ast.parse((repo / rel).read_text(encoding="utf-8"))
        functions[rel] = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}

    uses: set[tuple[str, str]] = set()
    seen: set[Path] = set()
    queue = sorted((app_root / "app").rglob("*.py"))
    while queue:
        path = queue.pop()
        if path in seen:
            continue
        seen.add(path)
        root = app_root if path.is_relative_to(app_root) else repo
        tree = ast.parse(path.read_text(encoding="utf-8"))
        aliases: dict[str, str] = {}
        for module, name, local in _imports(tree, list(path.relative_to(root).with_suffix("").parts[:-1])):
            if module.split(".")[0] not in ("orion", "app"):
                continue
            full = f"{module}.{name}" if name else module
            for candidate in (full, module):
                found = _module_file(candidate, app_root, repo)
                if found:
                    queue.append(found)
            if full in wanted:
                aliases[local] = wanted[full]
            elif name and path.name != "__init__.py":
                for target, rel in wanted.items():
                    if module == target or (target.startswith(f"{module}.") and name in functions[rel]):
                        uses.add((rel, name))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and _dotted(node.value) in aliases:
                uses.add((aliases[_dotted(node.value)], node.attr))

    from orion.postgres.sql_grant_scan import _INTRO, _qualify, _registry_tables, sql_blobs

    known = _registry_tables(_reg())

    def names_a_table(code: str) -> bool:
        return any(
            _qualify(schema.lower() or None, name, known)
            for blob in sql_blobs(code) for _kind, schema, name in _INTRO.findall(blob)
        )

    missing: set[str] = set()
    for rel, defined in functions.items():
        code = (repo / rel).read_text(encoding="utf-8")
        bodies = {n.name: n for n in ast.parse(code).body if getattr(n, "name", None) in defined}
        todo = {name for used_rel, name in uses if used_rel == rel} & defined
        reached: set[str] = set()
        while todo:  # a used function may call a sibling in the same file
            name = todo.pop()
            reached.add(name)
            todo |= {n.id for n in ast.walk(bodies[name]) if isinstance(n, ast.Name)} & defined - reached
        # A helper with no SQL of its own needs no grant.
        missing |= {
            f"{rel}: {name}" for name in reached - set(listed[rel] or ())
            if names_a_table(ast.get_source_segment(code, bodies[name]) or "")
        }
    return missing


def test_every_shared_function_the_service_reaches_is_in_the_list() -> None:
    app_root = REPO / "services" / "orion-memory-consolidation"
    assert _unlisted_shared_functions(app_root, CONSOLIDATION_SHARED_SQL) == set()
    # It follows the real path: insert_card is reached only through orion/memory/crystallization/projector.py.
    shorter = {**CONSOLIDATION_SHARED_SQL, "orion/core/storage/memory_cards.py": ()}
    assert "orion/core/storage/memory_cards.py: insert_card" in _unlisted_shared_functions(app_root, shorter)


def test_a_new_call_into_a_listed_file_is_caught_however_it_is_imported(tmp_path) -> None:
    rel = "orion/core/storage/memory_cards.py"
    (tmp_path / "app").mkdir()
    worker = tmp_path / "app" / "worker.py"
    for code in (
        "from orion.core.storage import memory_cards as mc\nasync def f(p):\n    await mc.update_card(p)\n",
        "from orion.core.storage.memory_cards import update_card\n",
        "from orion.core.storage import update_card\n",
        "import orion.core.storage.memory_cards\nasync def f(p):\n"
        "    await orion.core.storage.memory_cards.update_card(p)\n",
    ):
        worker.write_text(code, encoding="utf-8")
        assert f"{rel}: update_card" in _unlisted_shared_functions(tmp_path, {rel: ("insert_card",)}), code
    # A listed function that hands its SQL to an unlisted sibling is caught too.
    repo = tmp_path / "repo"
    (repo / "orion").mkdir(parents=True)
    (repo / "orion" / "store.py").write_text(
        "def outer(c):\n    return _inner(c)\ndef _inner(c):\n    return c.x('SELECT event_id FROM grammar_events')\n", encoding="utf-8")
    worker.write_text("from orion.store import outer\n", encoding="utf-8")
    assert _unlisted_shared_functions(tmp_path, {"orion/store.py": ("outer",)}, repo) == {"orion/store.py: _inner"}
    worker.write_text("from orion.core.storage.memory_cards import insert_card\n", encoding="utf-8")
    assert _unlisted_shared_functions(tmp_path, {rel: ("insert_card",)}) == set()

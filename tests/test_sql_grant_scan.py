"""The grant scan finds what a service's SQL needs, in its own app/ and in the orion/ code it reaches.

A role that lacks one privilege is refused at run time, long after the deploy looked fine: no chat window became
a memory for three days (issue #5152), because the old scan read app/ only (issue #5056).
"""
from __future__ import annotations

import ast
import copy
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.postgres.code_reach import CodeReach  # noqa: E402
from orion.postgres.sql_grant_scan import (  # noqa: E402
    grant_problems,
    public_views,
    service_needs,
    sql_blobs,
    statement_needs,
)

REG = yaml.safe_load((REPO / "config/integration/postgres_table_writers.yaml").read_text(encoding="utf-8"))
SERVICES = sorted(
    name for name, entry in REG["services"].items()
    if list((REPO / "scripts/sql").glob(f"*_create_role_{(entry or {}).get('current_role')}.sql"))
)


class Remembered(CodeReach):
    """One walk per service: durable-runs alone takes several seconds."""

    def __init__(self, repo: Path) -> None:
        super().__init__(repo)
        self._walks: dict = {}

    def service(self, service: str) -> list:
        if service not in self._walks:
            self._walks[service] = super().service(service)
        return self._walks[service]


REACH = Remembered(REPO)


def _needs(service: str) -> set[tuple[str, str]]:
    return {(n.table, n.privilege) for n in service_needs(REPO, REG, REACH.service(service))}


# ---- the real services ----

def test_every_service_with_a_role_file_is_scanned() -> None:
    assert set(SERVICES) >= {
        "orion-durable-runs", "orion-exo-exploration", "orion-explorer", "orion-gpu-pool", "orion-hardware-watch",
        "orion-memory-consolidation", "orion-prediction", "orion-vision-window",
    }


@pytest.mark.parametrize("service", SERVICES)
def test_the_registry_grants_everything_the_code_needs(service: str) -> None:
    assert grant_problems(REPO, REG, service, REACH) == []


def test_the_scan_sees_the_shared_sql_that_was_refused_live() -> None:
    """Or a blind scan would pass. These are the tables of issue #5152."""
    missing = {
        ("public.grammar_events", "SELECT"),
        ("public.memory_crystallizations", "SELECT"),
        ("public.memory_crystallizations", "INSERT"),
        ("public.memory_crystallizations", "UPDATE"),
        ("public.memory_crystallization_history", "INSERT"),
        ("public.memory_cards", "INSERT"),
        ("public.memory_concept_relation_decisions", "SELECT"),
        ("public.episode_distill_run", "SELECT"),
    } - _needs("orion-memory-consolidation")
    assert missing == set()


def test_dropping_a_shared_read_of_durable_runs_fails_the_scan() -> None:
    """The five reads that only orion/ code makes (issues #5056, #5038), and the write behind the journal read."""
    reads = ("prediction_action_bet", "prediction_bill_forecast", "prediction_forecast",
             "prediction_reachable_forecast", "vision_percept_expectation")
    reg = copy.deepcopy(REG)
    entry = reg["services"]["orion-durable-runs"]
    entry["reads"] = [t for t in entry["reads"] if t.removeprefix("public.") not in reads]
    for table in entry["tables"]:
        if table["name"] == "public.episode_memory_referent":
            table["privileges"].remove("UPDATE")
    problems = "\n".join(grant_problems(REPO, reg, "orion-durable-runs", REACH))
    for read in reads:
        assert f"needs SELECT on public.{read}" in problems
    assert "needs UPDATE on public.episode_memory_referent" in problems


def test_a_public_view_is_a_known_name() -> None:
    assert "public.durable_run_workflow" in public_views(REPO)
    assert ("public.durable_run_workflow", "SELECT") in _needs("orion-durable-runs")


def test_an_upsert_longer_than_900_characters_still_needs_update() -> None:
    store = (REPO / "services/orion-durable-runs/app/personality_store.py").read_text(encoding="utf-8")
    blob = next(b for b in sql_blobs([ast.parse(store)]) if "INSERT INTO personality_disposition" in b and "DO UPDATE" in b)
    assert blob.lower().index("on conflict") - blob.lower().index("personality_disposition") > 900
    table = "public.personality_disposition"
    assert (table, "UPDATE") in statement_needs(blob, {table})


# ---- small made-up services ----

READ = "def read(c):\n    c.execute('SELECT a FROM t_shared')\n"


def _repo(root: Path, files: dict[str, str]) -> Path:
    for rel, code in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")
    return root


def _reg(**entry) -> dict:
    """t_shared, t_own and t_other are known tables; svc is granted only what entry says."""
    owner = {"tables": [{"name": f"public.{t}", "privileges": ["INSERT"]} for t in ("t_shared", "t_own", "t_other")]}
    return {"services": {"svc": entry, "owner": owner}}


def _problems(root: Path, files: dict[str, str], **entry) -> list[str]:
    return grant_problems(_repo(root, files), _reg(**entry), "svc")


@pytest.mark.parametrize("app", [
    "from orion.db import store\ndef f(c): store.read(c)\n",
    "from orion.db import store as s\ndef f(c): s.read(c)\n",
    "from orion.db.store import read\ndef f(c): read(c)\n",
    "from orion.db.store import read as r\ndef f(c): r(c)\n",
    "from orion.db import read\ndef f(c): read(c)\n",                      # re-exported by the package
    "import orion.db.store\ndef f(c): orion.db.store.read(c)\n",
    "import orion.db.store as s\ndef f(c): s.read(c)\n",
    "from orion.db.store import *\ndef f(c): read(c)\n",
    "def f(c):\n    from orion.db.store import read\n    read(c)\n",           # imported inside the function
    "from orion.db.calls import outer\ndef f(c): outer(c)\n",              # through a relative import
    "from orion.db.calls import sibling\ndef f(c): sibling(c)\n",          # through a function in the same file
    "from .helper import go\n",                                           # through another app file
])
def test_shared_sql_is_found_however_it_is_imported(tmp_path: Path, app: str) -> None:
    files = {
        "orion/__init__.py": "",
        "orion/db/__init__.py": "from .store import read\n",
        "orion/db/store.py": READ,
        "orion/db/calls.py": ("from .store import read\ndef outer(c):\n    read(c)\n"
                              "def sibling(c):\n    _inner(c)\ndef _inner(c):\n    read(c)\n"),
        "services/svc/app/__init__.py": "",
        "services/svc/app/main.py": app,
    }
    if ".helper" in app:
        files["services/svc/app/helper.py"] = "from orion.db.store import read\ndef go(c): read(c)\n"
    problems = _problems(tmp_path, files)
    assert [p.split(" (")[0] for p in problems] == ["orion/db/store.py:read: needs SELECT on public.t_shared"]
    assert "(reached from services/svc/app/" in problems[0]


@pytest.mark.parametrize("app", [
    "def f(c):\n    from orion.a import read\n    read(c)\ndef g(c):\n    from orion.b import read\n    read(c)\n",
    "def f(c):\n    from orion import a as m\n    m.read(c)\ndef g(c):\n    from orion import b as m\n    m.read(c)\n",
    "from orion import a, b\nADAPTERS = [a, b]\n",
    "import orion.a, orion.b\nADAPTERS = (orion.a, orion.b)\n",
    "from orion.registry import ADAPTERS\ndef f(c): ADAPTERS['x'].read(c)\n",
    "from orion.routes import router\napp.include_router(router)\n",
])
def test_a_name_imported_twice_a_module_used_as_a_value_and_a_registered_function_count(tmp_path: Path, app: str) -> None:
    files = {
        "orion/a.py": READ,
        "orion/b.py": READ.replace("t_shared", "t_other"),
        "orion/registry.py": "from orion import a, b\nADAPTERS = {'x': a, 'y': b}\n",
        "orion/routes.py": ("from orion.a import read\nfrom orion.b import read as other\nrouter = Router()\n"
                            "@router.get('/x')\nasync def x(c): read(c); other(c)\n"),
        "services/svc/app/main.py": app,
    }
    assert [p.split(" (")[0] for p in _problems(tmp_path, files)] == [
        "orion/a.py:read: needs SELECT on public.t_shared", "orion/b.py:read: needs SELECT on public.t_other"]


def test_a_decorator_that_only_wraps_does_not_make_a_function_count(tmp_path: Path) -> None:
    assert _problems(tmp_path, {
        "orion/a.py": READ + "@functools.lru_cache(maxsize=1)\ndef unused(c):\n    c.execute('SELECT a FROM t_other')\n",
        "services/svc/app/main.py": "from orion.a import read\ndef f(c): read(c)\n",
    }, reads=["public.t_shared"]) == []


def test_code_the_service_does_not_use_needs_no_grant(tmp_path: Path) -> None:
    assert _problems(tmp_path, {
        "orion/db/store.py": READ + "def unused(c):\n    c.execute('SELECT a FROM t_other')\n"
                             "if __name__ == '__main__':\n    print('DELETE FROM t_own')\n",
        "orion/other.py": "def x(c):\n    c.execute('DELETE FROM t_own')\n",
        "services/svc/app/main.py": "from orion.db.store import read\ndef f(c): read(c)\n",
    }, reads=["public.t_shared"]) == []


def test_a_method_counts_when_its_name_is_used_and_a_class_with_a_base_counts_whole(tmp_path: Path) -> None:
    body = ("    def __init__(self, c):\n        c.execute('SELECT a FROM t_shared')\n"
            "    def save(self, c):\n        c.execute('INSERT INTO t_own (a) VALUES (1)')\n"
            "    def drop(self, c):\n        c.execute('DELETE FROM t_other')\n")
    files = {
        "orion/s.py": "class Store:\n" + body + "class Hooked(Base):\n" + body,
        "services/svc/app/main.py": "from orion.s import Store\ndef f(c): Store(c).save(c)\n",
    }
    assert _problems(tmp_path, files) == [
        "orion/s.py:Store.save: needs INSERT on public.t_own (reached from services/svc/app/main.py)",
        "orion/s.py:Store: needs SELECT on public.t_shared (reached from services/svc/app/main.py)",
    ]
    files["services/svc/app/main.py"] = "from orion.s import Hooked\ndef f(c): Hooked(c)\n"
    whole = _problems(tmp_path, files)
    assert {p.split("needs ")[1].split(" (")[0] for p in whole} == {
        "SELECT on public.t_shared", "INSERT on public.t_own", "DELETE on public.t_other"}


@pytest.mark.parametrize("sql, want", [
    ("INSERT INTO t_own (a) VALUES (1)", {"INSERT"}),
    ("INSERT INTO t_own (a) VALUES (1) RETURNING id", {"INSERT", "SELECT"}),
    ("INSERT INTO t_own (a) VALUES (1) ON CONFLICT DO NOTHING", {"INSERT"}),
    ("INSERT INTO t_own (a) VALUES (1) ON CONFLICT (a) DO NOTHING", {"INSERT", "SELECT"}),
    ("INSERT INTO t_own (a) VALUES (1) ON CONFLICT (a) DO UPDATE SET a = 2", {"INSERT", "SELECT", "UPDATE"}),
    ("SELECT a FROM t_own FOR UPDATE", {"SELECT", "UPDATE"}),
    ("UPDATE t_own SET a = 1 WHERE a = 2", {"UPDATE", "SELECT"}),
    ("DELETE FROM t_own WHERE a = 2", {"DELETE", "SELECT"}),
    ("UPDATE public.t_own SET a = 1", {"UPDATE"}),
    ("UPDATE t_own o SET a = 1 WHERE o.a = 2", {"UPDATE", "SELECT"}),
    ('DELETE FROM "public"."t_own"', {"DELETE"}),
    ('SELECT a FROM "t_own"', {"SELECT"}),
    ("TRUNCATE t_own", {"TRUNCATE"}),
    ("TRUNCATE TABLE ONLY public.t_own", {"TRUNCATE"}),
    ("SELECT a FROM t_own FOR NO KEY UPDATE", {"SELECT", "UPDATE"}),
    ("SELECT a FROM t_own WHERE a = 1 FOR SHARE SKIP LOCKED", {"SELECT", "UPDATE"}),
    ("SELECT (SELECT max(a) FROM unknown) FROM t_own FOR UPDATE", {"SELECT", "UPDATE"}),
    ("SELECT a FROM unknown WHERE EXISTS (SELECT 1 FROM t_own) FOR UPDATE", {"SELECT"}),
    ("SELECT a FROM unknown u JOIN t_own o USING (a) FOR UPDATE", {"SELECT", "UPDATE"}),
    ("SELECT a FROM unknown u JOIN t_own o USING (a) FOR UPDATE OF o", {"SELECT", "UPDATE"}),
    ("SELECT a FROM unknown u JOIN t_own o USING (a) FOR UPDATE OF u", {"SELECT"}),
    ("SELECT a FROM unknown, t_own", {"SELECT"}),
    ("SELECT a FROM unknown AS u, public.t_own o WHERE u.a = o.a", {"SELECT"}),
    ("DELETE FROM unknown USING t_own WHERE true", {"SELECT"}),
    ("WITH t_own AS (SELECT 1) SELECT * FROM t_own", set()),
    ("WITH t_own (a) AS MATERIALIZED (SELECT 1) SELECT * FROM t_own", set()),
    ("WITH t_own AS (SELECT 1) SELECT * FROM public.t_own", {"SELECT"}),
])
def test_each_statement_asks_for_exactly_what_postgres_asks_for(tmp_path: Path, sql: str, want: set[str]) -> None:
    problems = _problems(tmp_path, {"services/svc/app/main.py": f'Q = """{sql} """\n'})
    assert {p.split("needs ")[1].split(" on ")[0] for p in problems} == want


@pytest.mark.parametrize("code", [
    'Q = "SELECT a\\n" "FROM t_own"',
    'Q = "SELECT a\\nFROM t_own"',
    "X = 'it\\'s'\nQ = 'SELECT a FROM t_own'",
    'Q = f"SELECT {cols} FROM t_own WHERE a = {a}"',
    'Q = "SELECT {cols} FROM t_own".format(cols=1)',
    'Q = "SELECT a " + "FROM t_own"',
    'TAIL = "FROM t_own WHERE a = 1"\nQ = "SELECT a " + TAIL',
    'Q = "SELECT a FROM " + name + where("SELECT b FROM t_own")',
    "Q = f'''SELECT a FROM unknown {extra('SELECT b FROM t_own')}'''",
    "def f(c):\n    return c.x('SELECT a FROM t_own')  # it's fine",
])
def test_sql_is_found_however_the_string_is_written(tmp_path: Path, code: str) -> None:
    assert _problems(tmp_path, {"services/svc/app/main.py": code + "\n"}) == [
        "services/svc/app/main.py: needs SELECT on public.t_own"]


def test_prose_in_a_docstring_is_not_sql(tmp_path: Path) -> None:
    code = 'def f():\n    """Select the newest row from t_own."""\n    # and delete from t_other\n'
    assert _problems(tmp_path, {"services/svc/app/main.py": code}) == []


def test_reads_as_orion_readonly_excuses_a_read_and_never_a_write(tmp_path: Path) -> None:
    main, other = "services/svc/app/main.py", "services/svc/app/other.py"
    files = {main: "Q = 'SELECT a FROM t_shared'\nW = 'INSERT INTO t_own (a) VALUES (1)'\n",
             other: "Q = 'SELECT a FROM t_shared'\n"}
    borrowed = [{"at": main, "tables": ["public.t_shared", "public.t_own"]}]
    assert _problems(tmp_path, files, reads_as_orion_readonly=borrowed) == [
        f"reads_as_orion_readonly lists public.t_own at {main}, and that code does not need it",
        f"{main}: needs INSERT on public.t_own",
        f"{other}: needs SELECT on public.t_shared",
    ]


def test_an_exemption_covers_one_table_at_one_definition_and_must_be_needed_and_explained(tmp_path: Path) -> None:
    files = {
        "orion/a.py": READ,
        "orion/b.py": READ.replace("read", "again"),
        "services/svc/app/main.py": "from orion.a import read\nfrom orion.b import again\ndef f(c): read(c); again(c)\n",
    }
    one = {"table": "public.t_shared", "at": "orion/a.py:read", "why": "it logs in as another role"}
    assert [p.split(" (")[0] for p in _problems(tmp_path, files, scan_exempt=[one])] == [
        "orion/b.py:again: needs SELECT on public.t_shared"]
    writes = {**files, "orion/a.py": READ + "    c.execute('DELETE FROM t_shared')\n"}
    assert "orion/a.py:read: needs DELETE on public.t_shared" in [
        p.split(" (")[0] for p in _problems(tmp_path, writes, scan_exempt=[one])]
    both = [one, {**one, "at": "orion/b.py:again", "why": " "}]
    assert _problems(tmp_path, files, scan_exempt=both) == [
        "scan_exempt public.t_shared at orion/b.py:again gives no reason"]
    assert _problems(tmp_path, files, scan_exempt=[one], reads=["public.t_shared"]) == [
        "scan_exempt lists public.t_shared at orion/a.py:read, and that code does not need it"]


def test_the_body_atlas_exemption_is_true() -> None:
    """The one live scan_exempt says these queries do not run as the service's role."""
    from orion.body_atlas.sources import default_live_readers
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    runner = default_live_readers(None).sql
    assert isinstance(runner, ReadOnlyPsql) and runner.role == "orion_readonly"


def test_bare_into_in_prose_is_not_an_insert(tmp_path: Path) -> None:
    """Bare 'into <table>' inside a SQL-looking string (e.g. a log or prompt) must not claim INSERT."""
    code = 'MSG = "SELECT 1 FROM t_shared -- writes go into t_other later"\n'
    assert _problems(tmp_path, {"services/svc/app/main.py": code}, reads=["public.t_shared"]) == []


def test_hub_scripts_package_is_scanned() -> None:
    """Hub's runtime lives under services/orion-hub/scripts/ (SERVICE_EXTRA_PACKAGES)."""
    assert "orion-hub" in SERVICES
    hub_needs = _needs("orion-hub")
    assert ("public.vision_motion_story", "UPDATE") in hub_needs
    assert ("public.chat_history_log", "SELECT") in hub_needs

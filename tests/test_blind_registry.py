"""One list of randomized experiments (issue #5248), and one list of the columns Orion can read whole (issue #5869).

Static: no database. It runs on every pull request, because a new draw or a new column can land in any file.
"""
from __future__ import annotations

import ast
import functools
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


reg = _load("blind_registry_under_test", "orion/blind_registry.py")
gate = _load("blind_gate_for_registry", "scripts/check_orion_readonly_blind_live.py")

DRAWS = {"random", "randint", "randrange", "choice", "choices", "sample", "shuffle", "uniform", "getrandbits", "randbelow",
         "randbits", "Random", "SystemRandom", "default_rng", "permutation", "integers", "RandomState"}
HASHED = re.compile(r"digest\(|from_bytes|crc32|\bhash\(|hash_text\(")
SQL_DRAW = re.compile(r"(?<!ORDER BY )(?<![\w.])random\(\)", re.I)


def draws_in(source: str) -> set[str]:
    """Functions that make a random draw: a call into random, secrets or numpy's random, a hash turned into a fraction or
    a remainder, or random() in SQL text that is not an ORDER BY. A type annotation is not a draw."""
    found: set[str] = set()

    def visit(node: ast.AST, where: str) -> None:
        for name, value in ast.iter_fields(node):
            if name in ("annotation", "returns"):
                continue
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, ast.AST):
                    look(child, where)

    def look(node: ast.AST, where: str) -> None:
        site = where or "<module>"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            visit(node, f"{where}.{node.name}" if where else node.name)
            return
        if isinstance(node, ast.Attribute) and node.attr in DRAWS:
            base = node.value.id if isinstance(node.value, ast.Name) else getattr(node.value, "attr", "")
            if base in ("random", "secrets"):
                found.add(site)
        elif isinstance(node, ast.ImportFrom) and node.module in ("random", "secrets", "numpy.random"):
            if DRAWS & {a.name for a in node.names}:
                found.add(site)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Mod)):
            if not isinstance(node.left, (ast.Constant, ast.JoinedStr)) and HASHED.search(ast.unparse(node.left)):
                found.add(site)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and SQL_DRAW.search(" ".join(node.value.split())):
            found.add(site)
        visit(node, where)

    visit(ast.parse(source), "")
    return found


@functools.lru_cache(maxsize=1)
def every_draw() -> frozenset[str]:
    out = set()
    for top in ("orion", "services"):
        for path in sorted((ROOT / top).rglob("*.py")):
            parts = path.relative_to(ROOT).parts
            if {"tests", "evals", "scripts", "experiments", "node_modules"} & set(parts[1:-1]) - ({"scripts"} if "orion-hub" in parts else set()):
                continue
            if path.name.startswith("test_"):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            if re.search(r"random|secrets|digest|crc32|hash", text):
                out |= {f"{path.relative_to(ROOT).as_posix()}:{site}" for site in draws_in(text)}
    return frozenset(out)


def test_every_random_draw_is_an_experiment_or_says_why_not():
    listed = reg.experiment_draws() | {s for sites in reg.NOT_EXPERIMENTS.values() for s in sites}
    new = sorted(every_draw() - listed)
    assert not new, (f"new random draws: {new}. If one decides what happens to Orion, add it to EXPERIMENTS in "
                     "orion/blind_registry.py with the columns that hold its arm. If not, add it to NOT_EXPERIMENTS.")
    gone = sorted(listed - every_draw())
    assert not gone, f"orion/blind_registry.py names draws that are not in the code: {gone}"


def test_a_draw_is_listed_once():
    sites = [s for e in (*reg.EXPERIMENTS, *reg.OPEN_EXPERIMENTS) for s in e.drawn_by]
    sites += [s for v in reg.NOT_EXPERIMENTS.values() for s in v]
    assert len(sites) == len(set(sites))


def test_the_scan_sees_each_way_the_repo_draws():
    for source in ("import secrets\ndef f(): return secrets.randbelow(2)", "import random\ndef f(): return random.random() < .1",
                   "import random\ndef f(rng=random.Random()): return rng.random()", "from random import choice\ndef f(): pass",
                   "import numpy as np\ndef f(s): return np.random.default_rng(s)",
                   "def f(x): return int(hashlib.sha256(x).hexdigest()[:8], 16) / 0x100000000",
                   "def f(x): return int(hashlib.sha256(x).hexdigest(), 16) % 2",
                   "def f(): return 'INSERT INTO t (arm) SELECT random() < 0.5'"):
        assert draws_in(source), source
    for source in ("def f(rng: random.Random) -> random.Random: return rng", "def f(): return 'SELECT a FROM t ORDER BY random()'",
                   "def f(): return 'SELECT gen_random_uuid()'", "def f(): return 'x %s' % digest(1)"):
        assert not draws_in(source), source


def test_the_checks_all_read_this_list():
    """Take one experiment's columns out, and each reader must notice."""
    from orion.dream.introspect_sql import BLIND_FORBIDDEN_COLUMNS
    from orion.sky_trail.blind import BLIND_COLUMNS

    assert BLIND_FORBIDDEN_COLUMNS == reg.DREAM_COLUMNS
    assert {t: set(c) for t, c in BLIND_COLUMNS.items()} == reg.hidden_names() == gate.dossier_names()
    apply = _load("apply_for_registry", "scripts/apply_orion_readonly_grant.py")
    refused = apply._blind_columns_sql()
    for table, columns in reg.closed_columns().items():
        for column, on_views_too in columns.items():
            assert f"'public.{table}.{column}'" in refused
            assert f"('{table}', '{column}', {str(on_views_too).lower()})" in gate.dossier_sql()
    for name in reg.BLIND_ANYWHERE:
        assert f"'{name}'" in gate.BLIND_COLUMNS_SQL


def test_the_windows_of_the_live_check_are_in_the_list():
    closed = reg.closed_columns()
    for hidden, _, _ in gate.BLIND_WINDOWS:
        _, table, column = hidden.split(".")
        assert closed[table][column] is False
    for table, _, column, _ in gate.MODE_WINDOWS:
        assert closed[table.split(".")[1]][column.split("->")[0]] is False


def test_the_registry_loads_without_the_repo_on_the_path():
    out = subprocess.run([sys.executable, "-I", "-c", "import runpy, sys; runpy.run_path(sys.argv[1])", str(ROOT / "orion/blind_registry.py")],
                         capture_output=True, text=True, cwd="/")
    assert out.returncode == 0, out.stderr


ALTER = re.compile(r"ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?(?:public\.)?[\"']?(\{?[\w.\[\]]+\}?)[\"']?\s+(.*?)(?:;|\"\"\"|\Z)", re.I | re.S)
ADD = re.compile(r"\bADD\s+COLUMN\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"']?(\{?\w+\}?)", re.I)
# The names are filled in at run time, so this test cannot read them. The live check still sees a new column there.
NAMES_FILLED_IN_LATER = {"services/orion-recall/app/worker.py", "services/orion-sql-writer/app/main.py",
                         "services/orion-topic-foundry/app/storage/repository.py"}


def added_columns(text: str) -> set[tuple[str, str]]:
    return {(m[1].lower(), a[1].lower()) for m in ALTER.finditer(text) for a in ADD.finditer(m[2])}


def test_a_new_column_on_a_table_orion_reads_whole_is_decided():
    whole = gate.open_columns_on_file()
    assert len(whole) > 100
    undecided, unread = [], set()
    for top in ("orion", "services", "scripts"):
        for path in sorted((ROOT / top).rglob("*")):
            rel = path.relative_to(ROOT).as_posix()
            if path.suffix not in (".sql", ".py") or {"tests", "evals", "node_modules"} & set(path.parts) or "rollback" in path.name:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            if "add column" not in " ".join(text.lower().split()):
                continue
            for table, column in added_columns(text):
                if "{" in table + column:
                    unread.add(rel)
                elif table in whole and column not in whole[table]:
                    undecided.append(f"{table}.{column} ({rel})")
    assert not undecided, (f"Orion will read these the moment they exist: {undecided}. If a column tells no experiment arm, add it to "
                           f"{gate.OPEN_COLUMNS_FILE.relative_to(ROOT)}. If it does, add it to orion/blind_registry.py and "
                           "close the table first.")
    assert unread == NAMES_FILLED_IN_LATER


def test_no_listed_open_column_is_blind():
    closed = reg.closed_columns()
    for table, columns in gate.open_columns_on_file().items():
        assert not columns & (set(closed.get(table, ())) | set(reg.BLIND_ANYWHERE)), table


def test_the_add_column_reader():
    assert added_columns("ALTER TABLE IF EXISTS public.t\n ADD COLUMN IF NOT EXISTS a text,\n ADD COLUMN b int;") == {("t", "a"), ("t", "b")}
    assert added_columns("CREATE TABLE t (a int);") == set()

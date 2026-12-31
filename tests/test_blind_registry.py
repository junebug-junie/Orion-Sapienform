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

RANDOM_CALLS = {"random", "randint", "randrange", "choice", "choices", "sample", "shuffle", "uniform", "triangular", "getrandbits",
                "betavariate", "binomialvariate", "expovariate", "gammavariate", "gauss", "lognormvariate", "normalvariate",
                "paretovariate", "vonmisesvariate", "weibullvariate", "Random", "SystemRandom"}
NUMPY_CALLS = {"rand", "randn", "randint", "random", "random_sample", "ranf", "sample", "choice", "shuffle", "permutation", "permuted",
               "integers", "uniform", "normal", "standard_normal", "binomial", "multinomial", "poisson", "beta", "gamma", "dirichlet",
               "exponential", "geometric", "default_rng", "RandomState", "Generator"}
TORCH_CALLS = {"rand", "randn", "randint", "randperm", "rand_like", "randn_like", "bernoulli", "multinomial", "normal"}
DRAWS = {"random": RANDOM_CALLS, "secrets": {"randbelow", "randbits", "choice", "SystemRandom"}, "numpy.random": NUMPY_CALLS,
         "torch": TORCH_CALLS}
SQL_DRAW = re.compile(r"(?<!ORDER BY )(?<![\w.])random\(\)", re.I)
SQL_HASH = re.compile(r"\bhashtext(?:extended)?\s*\((?:[^()]|\([^()]*\))*\)(?:\s*::\s*\w+)?[\s)]*(?:%|&|/)|\bmod\s*\(\s*(?:abs\s*\(\s*)?hashtext", re.I)


def draws_in(source: str) -> set[str]:
    """Functions that make a random draw: a call into random, secrets, numpy's random or torch; a hash, or a name that
    holds one, turned into a fraction, a remainder or a bit, or its first bytes compared with a number; random() in SQL
    text that is not an ORDER BY, or a remainder of hashtext(). A type annotation is not a draw. Not seen, among
    others: a hash that another function returns, a sort by a hash, the clock, and a draw from a generator that came in
    as an argument (the place that made it is seen)."""
    tree = ast.parse(source)
    found: set[str] = set()
    modules = {"random": "random", "secrets": "secrets", "torch": "torch"}      # the name in this file -> the module
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {a.asname: a.name for a in node.names if a.asname}
        elif isinstance(node, ast.ImportFrom) and node.module == "numpy":
            modules |= {a.asname or a.name: "numpy.random" for a in node.names if a.name == "random"}

    def module_of(node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return modules.get(node.id, "")
        return "numpy.random" if isinstance(node, ast.Attribute) and node.attr == "random" else ""

    def hash_kind(node: ast.AST, held: dict[str, str]) -> str:
        """"text" for a hash as it comes, "number" for one turned into a number or cut to one place, else "". A value that
        only carries a hash somewhere inside, such as a request or a record, is neither."""
        if isinstance(node, ast.Name):
            return held.get(node.id, "")
        if isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                return ""      # a key of a record
            inner = hash_kind(node.value, held)
            return inner if isinstance(node.slice, ast.Slice) else "number" if inner else ""
        if isinstance(node, ast.IfExp):
            return max(hash_kind(node.body, held), hash_kind(node.orelse, held), key=("", "text", "number").index)
        if isinstance(node, ast.BinOp):
            return "number" if "number" in (hash_kind(node.left, held), hash_kind(node.right, held)) else ""
        if isinstance(node, ast.Attribute) and node.attr in ("int", "hex", "bytes") and ast.unparse(node.value).endswith("uuid4()"):
            return "number" if node.attr == "int" else "text"
        if isinstance(node, ast.Call):
            name = getattr(node.func, "attr", "") or getattr(node.func, "id", "")
            if name in ("hash", "crc32", "from_bytes"):
                return "number"
            if name.endswith("digest") or name == "hash_text":
                return "text"
            if name == "int" and node.args and not any(isinstance(n, ast.Name) and n.id == "len" for n in ast.walk(node.args[0])):
                if any(hash_kind(n, held) for n in ast.walk(node.args[0]) if isinstance(n, ast.expr)):
                    return "number"      # int("0x" + h, 16), int(h.upper(), 16)
            if name == "bin" and node.args and hash_kind(node.args[0], held):
                return "text"
            if name == "count" and isinstance(node.func, ast.Attribute) and hash_kind(node.func.value, held):
                return "number"
            if name in ("float", "abs", "ord", "sum", "round") and node.args and hash_kind(node.args[0], held):
                return "number"
            if name in ("unpack", "unpack_from", "frombuffer") and any(hash_kind(a, held) for a in node.args):
                return "text"
        return ""

    def names_that_hold_a_hash(function: ast.AST, held: dict[str, str]) -> dict[str, str]:
        """h = sha256(x).hexdigest(), and then n = int(h[:8], 16). A name the function sets itself is its own."""
        own: list[ast.AST] = []
        todo = list(ast.iter_child_nodes(function))
        while todo:
            node = todo.pop()
            own.append(node)
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                todo += ast.iter_child_nodes(node)
        mine = {n.id for n in own if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} | {n.arg for n in own if isinstance(n, ast.arg)}
        held = {name: kind for name, kind in held.items() if name not in mine}
        puts = [(t.id, n.value) for n in own if isinstance(n, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and n.value is not None
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)]
        for _ in range(3):
            held |= {name: kind for name, value in puts if (kind := hash_kind(value, held))}
        return held

    def compares_a_hash(node: ast.Compare, held: dict[str, str]) -> bool:
        left, right = node.left, node.comparators[0]
        if isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            return bool(hash_kind(left, held) or hash_kind(right, held))
        one_place = isinstance(left, ast.Subscript) and isinstance(left.slice, (ast.Constant, ast.UnaryOp)) and hash_kind(left, held)
        return bool(one_place) and isinstance(node.ops[0], (ast.In, ast.NotIn, ast.Eq, ast.NotEq))

    def visit(node: ast.AST, where: str, names: dict[str, str]) -> None:
        for name, value in ast.iter_fields(node):
            if name in ("annotation", "returns"):
                continue
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, ast.AST):
                    look(child, where, names)

    def look(node: ast.AST, where: str, names: dict[str, str]) -> None:
        site = where or "<module>"
        if isinstance(node, ast.ClassDef):      # the class body sees the names it sets; its methods do not
            inner, body = f"{where}.{node.name}" if where else node.name, names_that_hold_a_hash(node, names)
            for child in ast.iter_child_nodes(node):
                look(child, inner, names if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else body)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            visit(node, f"{where}.{node.name}" if where else node.name, names_that_hold_a_hash(node, names))
            return
        if isinstance(node, ast.Attribute) and node.attr in DRAWS.get(module_of(node.value), ()):
            found.add(site)
        elif isinstance(node, ast.ImportFrom) and DRAWS.get(node.module or "", set()) & {a.name for a in node.names}:
            found.add(site)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Mod, ast.BitAnd, ast.RShift)) and hash_kind(node.left, names) == "number":
            wide = isinstance(node.op, ast.BitAnd) and isinstance(node.right, ast.Constant) and node.right.value in (0xFFFFFFFF, 2**64 - 1)
            if not wide:      # a checksum cut to its own width is not a choice
                found.add(site)
        elif isinstance(node, ast.Compare) and compares_a_hash(node, names):
            found.add(site)
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "divmod" and node.args and hash_kind(node.args[0], names) == "number":
            found.add(site)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = " ".join(node.value.split())
            if SQL_DRAW.search(text) or SQL_HASH.search(text):
                found.add(site)
        visit(node, where, names)

    visit(tree, "", {})
    return found


@functools.lru_cache(maxsize=1)
def code() -> tuple[tuple[str, str], ...]:
    """(path, text) of each Python file that runs in a service. scripts/ of a service is left out, except Hub's."""
    out = []
    for top in ("orion", "services"):
        for path in sorted((ROOT / top).rglob("*.py")):
            parts = path.relative_to(ROOT).parts
            if {"tests", "evals", "scripts", "experiments", "node_modules"} & set(parts[1:-1]) - ({"scripts"} if "orion-hub" in parts else set()):
                continue
            if not path.name.startswith("test_"):
                out.append((path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8", errors="ignore")))
    return tuple(out)


@functools.lru_cache(maxsize=1)
def every_draw() -> frozenset[str]:
    return frozenset(f"{rel}:{site}" for rel, text in code() if re.search(r"random|secrets|digest|crc32|hash|uuid4|torch", text)
                     for site in draws_in(text))


def users_in(source: str, names: set[str]) -> dict[str, set[str]]:
    """Name -> the functions that call it or hand it on. An import alone is not a use, and a renamed import counts as its
    first name."""
    out: dict[str, set[str]] = {}
    tree = ast.parse(source)
    renamed = {a.asname: a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names if a.asname}

    def visit(node: ast.AST, where: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = where
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                inner = f"{where}.{child.name}" if where else child.name
            name = renamed.get(child.id, child.id) if isinstance(child, ast.Name) else getattr(child, "attr", None)
            if name in names:
                out.setdefault(name, set()).add(where or "<module>")
            visit(child, inner)

    visit(tree, "")
    return out


def test_every_random_draw_is_an_experiment_or_says_why_not():
    listed = reg.experiment_draws() | {s for sites in reg.NOT_EXPERIMENTS.values() for s in sites}
    new = sorted(every_draw() - listed)
    assert not new, (f"new random draws: {new}. If one decides what happens to Orion, add it to EXPERIMENTS in "
                     "orion/blind_registry.py with the columns that hold its arm. If not, add it to NOT_EXPERIMENTS.")
    gone = sorted(listed - every_draw())
    assert not gone, f"orion/blind_registry.py names draws that are not in the code: {gone}"


def test_each_user_of_an_arm_draw_is_known():
    """A second user of a shared draw is a new experiment that makes no new draw site."""
    names = {site.split(":")[1] for site in reg.experiment_draws()}
    names = {n for n in names if n.isidentifier()} | set(reg.DRAW_USERS)
    found: dict[str, set[str]] = {}
    for rel, text in code():
        if any(n in text for n in names):
            for name, users in users_in(text, names).items():
                found.setdefault(name, set()).update(f"{rel}:{u}" for u in users)
    assert found == {n: set(u) for n, u in reg.DRAW_USERS.items()}, (
        "who uses an arm draw changed. If the new user is a new experiment, add its columns to EXPERIMENTS in "
        "orion/blind_registry.py. Then name the user in DRAW_USERS.")


def test_the_user_scan_sees_a_renamed_import_and_a_hand_over():
    assert users_in("from a import arm_for as pick\ndef f(): return pick(1)", {"arm_for"}) == {"arm_for": {"f"}}
    assert users_in("import a\nclass C:\n    def g(self, d=a.arm_for): pass", {"arm_for"}) == {"arm_for": {"C.g"}}
    assert users_in("from a import arm_for", {"arm_for"}) == {}


def test_the_share_of_turns_is_still_all_of_them():
    """NOT_EXPERIMENTS says these two split nothing. Below 100 percent they do."""
    env = (ROOT / "services/orion-cortex-exec/.env_example").read_text()
    assert re.search(r"^ENDOGENOUS_RUNTIME_SAMPLE_RATE=1\.0$", env, re.M)
    assert "sample_percent: int = Field(default=100," in (ROOT / "orion/core/schemas/calibration_adoption.py").read_text()


def test_an_arm_orion_can_know_is_named():
    known = reg.known_arms()
    assert set(known) == {"arousal_spell_understanding", "cooling_act", "feeling_transition_understanding", "orion_self_test", "personality_holdback", "prime_holdback"} and all(len(how) > 40 for how in known.values())


def test_the_cooling_arm_can_still_be_worked_out_from_a_want_id():
    """still_known is a sentence. This is the fact behind it: a want id, which want_ledger shows, and one public hash give
    the arm. When a stored draw replaces the hash, this fails: take still_known off the experiment then."""
    import hashlib

    from orion.autonomy.shed_act import HOLDBACK_FRACTION, arm_for, episode_id_for

    wants = [f"00000000-0000-5000-8000-{n:012d}" for n in range(200)]
    by_hand = ["control" if int(hashlib.sha256(f"cooling_act:{w}".encode()).hexdigest()[:13], 16) / 16**13 < HOLDBACK_FRACTION else "treated"
               for w in wants]
    assert by_hand == [arm_for(episode_id_for(w)) for w in wants] and len(set(by_hand)) == 2
    assert "episode_id = shed_act.episode_id_for(want.want_id)" in (ROOT / "services/orion-durable-runs/app/cooling_act.py").read_text()
    assert "want_ledger" in reg.known_arms()["cooling_act"]


def test_closing_the_replica_answer_test_opened_nothing_of_the_three_arm_test():
    """The replica's hidden plan acts sit in the same table and columns the closed answer test had listed."""
    assert "curiosity_replica_answers" not in {e.name for e in reg.EXPERIMENTS}
    assert {"test_before", "outcome_note"} <= set(reg.closed_columns()["grammar_acts"])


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
                   "def f(): return 'INSERT INTO t (arm) SELECT random() < 0.5'",
                   "def f(x):\n h = int(hashlib.sha256(x).hexdigest(), 16)\n return h % 2",
                   "def f(x):\n h = hashlib.sha256(x).hexdigest()\n n = int(h[:8], 16)\n return n % 2",
                   "def f(x): return hashlib.sha256(x).digest()[0] & 1", "def f(x): return hashlib.sha256(x).digest()[0] < 128",
                   "def f(x): return 128 > hashlib.sha256(x).digest()[0]", "def f(x): return hashlib.sha256(x).hexdigest()[0] in '01234567'",
                   "def f(x): return divmod(int(hashlib.sha256(x).hexdigest(), 16), 2)[1]", "def f(): return int(uuid4().hex, 16) % 2",
                   "def f(x): return int('0x' + hashlib.sha256(x).hexdigest(), 16) % 2", "def f(x): return int(str(hashlib.sha256(x).hexdigest()), 16) % 2",
                   "def f(x): return int(hashlib.sha256(x).hexdigest().upper(), 16) % 2", "def f(x): return int(hexlify(hashlib.sha256(x).digest()), 16) % 2",
                   "def f(x): return bin(int(hashlib.sha256(x).hexdigest(), 16)).count('1') % 2",
                   "def f(x): return (int(hashlib.sha256(x).hexdigest(), 16) if x else 0) % 2",
                   "def f(x): return np.frombuffer(hashlib.sha256(x).digest(), 'u1')[0] % 2",
                   "def f(x):\n n = int(hashlib.sha256(x).hexdigest(), 16)\n def g(): return n % 2\n return g",
                   "class C:\n n = int(hashlib.sha256(b'x').hexdigest(), 16)\n ARM = n % 2",
                   "import numpy as np\ndef f(): return np.random.rand() < .5", "import torch\ndef f(): return torch.rand(1) < .5",
                   "from numpy import random as nr\ndef f(): return nr.binomial(1, .5)",
                   "import uuid\ndef f(): return uuid.uuid4().int % 2", "import random as r\ndef f(): return r.random() < .5",
                   "import random\ndef f(): return random.betavariate(1, 1)", "def f(): return 'SELECT abs(hashtext(id)) % 2 FROM t'",
                   "def f(): return 'SELECT mod(hashtext(id::text), 2) FROM t'", "def f(): return 'SELECT hashtext(id)::bigint % 2'"):
        assert draws_in(source), source
    for source in ("def f(rng: random.Random) -> random.Random: return rng", "def f(): return 'SELECT a FROM t ORDER BY random()'",
                   "def f(): return 'SELECT gen_random_uuid()'",
                   "def f(): return 'SELECT pg_advisory_xact_lock(hashtext(:k)::bigint)'", "def f(b): return zlib.crc32(b) & 0xFFFFFFFF",
                   "def f(x):\n h = hashlib.sha256(x).hexdigest()\n return h[:12]", "def f(x): return len(hashlib.sha256(x).digest()) > 3",
                   "def f(root, b): return root / hashlib.sha256(b).hexdigest()[:2] / 'x'",
                   "def f(root, b):\n h = hashlib.sha256(b).hexdigest()\n return root / h[:2] / h",
                   "def f(c, b):\n r = c.put('/x', headers={'sha': hashlib.sha256(b).hexdigest()})\n return r.status_code >= 400",
                   "def f(b):\n rec = dict(sha=hashlib.sha256(b).hexdigest(), size=9)\n return rec['size'] / 1024",
                   "class C:\n def a(s, x):\n  n = int(hashlib.sha256(x).hexdigest(), 16)\n  return n\n def b(s, items):\n  n = len(items)\n  return n % 2",
                   "def f(x):\n n = int(hashlib.sha256(x).hexdigest(), 16)\n def g(n): return n % 2\n return g",
                   "class C:\n n = int(hashlib.sha256(b'x').hexdigest(), 16)\n def b(s, items):\n  n = len(items)\n  return n % 2",
                   "def f(c):\n d = c.digest(0)\n return d['x'] == 'y'",
                   "def f(b):\n h = hashlib.sha256(b).hexdigest()\n return 'id %s' % h, h[:7] == 'abc', h in ('', 'x')", "def f(): return 'x %s' % digest(1)"):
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


def test_a_table_whose_every_row_tells_the_arm_lists_every_column():
    """gpu_pool_orion_shed and action_outcomes get a row only when a cooling act ran. A new column there tells as well."""
    def columns(table: str, *files: str) -> set[str]:
        out: set[str] = set()
        for rel in files:
            text = (ROOT / rel).read_text(encoding="utf-8").replace("{TABLE}", f"public.{table}")
            made = re.findall(rf"CREATE TABLE IF NOT EXISTS (?:public\.)?{table} \((.*?)\n\s*\)", text, re.S)
            assert made, rel
            for body in made:
                out |= {line.split()[0] for line in body.splitlines() if line.strip() and not line.strip().startswith("--")}
            out |= set(re.findall(rf"ALTER TABLE (?:public\.)?{table}\s+ADD COLUMN IF NOT EXISTS (\w+)", text))
        return out

    hidden = reg.hidden_names()
    assert columns("gpu_pool_orion_shed", "services/orion-sql-db/manual_migration_gpu_pool_orion_shed_v1.sql",
                   "services/orion-gpu-pool/app/orion_shed_store.py") == hidden["gpu_pool_orion_shed"]
    assert columns("action_outcomes", "services/orion-sql-db/manual_migration_action_outcomes_v1.sql",
                   "services/orion-sql-writer/app/main.py") == hidden["action_outcomes"]


def test_the_windows_of_the_live_check_are_in_the_list():
    closed = reg.closed_columns()
    for hidden, _, _ in gate.BLIND_WINDOWS:
        _, table, column = hidden.split(".")
        assert closed[table][column] is False
    for table, _, column, _ in gate.MODE_WINDOWS:
        assert closed[table.split(".")[1]][column.split("->")[0]] is False
    for table, columns, _ in gate.SELF_TEST_DRAWS:
        assert closed[table.split(".")[1]] == {column: False for column in columns}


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

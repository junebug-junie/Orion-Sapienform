"""Which act actors the code builds, read from the source alone (integration gate, rule 7).

An act (``grammar_acts``) is filed under an ``actor``. Three calls make one: ``build_act(actor=...)``,
``ActV1(actor=...)`` and ``RunActFamily(<family>, <actor>, ...)``. ``scan`` finds every such call under ``orion/``
and ``services/`` (not in tests or evals) and works out the actor's text: a literal, a module constant, a constant
imported from another module (``from x import ACTOR`` or ``W.CHOICE_ACTOR``), either side of an ``a if c else b``,
or a local name assigned one of those.

A call whose actor cannot be worked out is returned in ``unresolved``, never skipped: the gate fails on it unless
``PASS_THROUGH`` says why that call names no actor of its own.

Not seen: an act made some other way (``ActV1.model_validate``, ``model_copy(update={"actor": ...})``, a raw SQL
insert). The live half (``orion/substrate_ladder_liveness.py``, organ acts) sees the row such a call writes.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

ROOTS = ("orion", "services")
SKIP_DIRS = frozenset({"tests", "test", "evals", "node_modules", "venv", ".venv", "__pycache__", "graphify-out"})
#: builder name -> position of the actor when it is not passed as ``actor=`` (None: keyword only).
BUILDERS: dict[str, Optional[int]] = {"build_act": None, "ActV1": None, "RunActFamily": 1}

#: Calls that hand on an actor someone else named: "<file>::<actor expression>" -> why it names none of its own.
PASS_THROUGH: dict[str, str] = {
    "orion/grammar/acts.py::actor": "build_act itself: the actor is its caller's, and every caller is scanned",
    "orion/grammar/act_ledger.py::row['actor']": "rebuilds a stored act from its grammar_acts row to close it",
    "services/orion-durable-runs/app/run_acts.py::family.actor":
        "build_run_act: the actor is the RunActFamily's, and every RunActFamily is scanned",
}


@dataclass
class ActScan:
    actors: dict[str, list[str]] = field(default_factory=dict)  # actor -> ["<file>:<line>", ...]
    unresolved: list[tuple[str, str]] = field(default_factory=list)  # ("<file>::<expression>", "<file>:<line>")


def _source_files(root: Path) -> Iterator[Path]:
    for top in ROOTS:
        for p in sorted((root / top).rglob("*.py")):
            rel = p.relative_to(root)
            if SKIP_DIRS.isdisjoint(rel.parts[:-1]) and not p.name.startswith("test_") and p.name != "conftest.py":
                yield p


class _Modules:
    """Parses files on demand and follows names from one module to the next."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._trees: dict[Path, Optional[ast.Module]] = {}

    def tree(self, path: Path) -> Optional[ast.Module]:
        if path not in self._trees:
            try:
                self._trees[path] = ast.parse(path.read_text(encoding="utf-8"))
            except (OSError, SyntaxError, UnicodeDecodeError):
                self._trees[path] = None
        return self._trees[path]

    def find(self, module: str, level: int, importer: Path) -> Optional[Path]:
        """The file of ``module`` as ``importer`` sees it: from the repo root, or from its own service folder."""
        parts = [p for p in module.split(".") if p]
        if level:
            base = importer.parent
            for _ in range(level - 1):
                base = base.parent
            bases = [base]
        else:
            bases = [self.root]
            rel = importer.relative_to(self.root).parts
            if rel[0] == "services" and len(rel) > 2:
                bases.append(self.root / "services" / rel[1])
        for base in bases:
            target = base.joinpath(*parts)
            if parts and target.with_suffix(".py").is_file():
                return target.with_suffix(".py")
            if (target / "__init__.py").is_file():
                return target / "__init__.py"
        return None

    # -- names -> text

    def values(self, node: Optional[ast.expr], path: Path, scopes: list[ast.AST], depth: int = 0) -> Optional[set[str]]:
        """Every string ``node`` can be, or None when any part of it cannot be worked out."""
        if node is None or depth > 8:
            return None
        if isinstance(node, ast.Constant):
            return {node.value} if isinstance(node.value, str) and node.value.strip() else None
        if isinstance(node, ast.IfExp):
            a, b = (self.values(n, path, scopes, depth + 1) for n in (node.body, node.orelse))
            return a | b if a and b else None
        if isinstance(node, ast.Name):
            return self._name(node.id, path, scopes, depth)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            target = self._imported_module(node.value.id, path, scopes)
            tree = self.tree(target) if target else None
            return self._name(node.attr, target, [tree], depth + 1) if tree is not None else None
        return None

    def _name(self, name: str, path: Path, scopes: list[ast.AST], depth: int) -> Optional[set[str]]:
        for scope in reversed(scopes):
            if _is_parameter(scope, name):
                return None  # the caller's value
            found: set[str] = set()
            seen = False
            for node in _own_nodes(scope):
                value = _assigned(node, name)
                if value is not None:
                    got = self.values(value, path, scopes, depth + 1)
                    if got is None:
                        return None
                    found |= got
                    seen = True
                elif _binds_otherwise(node, name):
                    return None  # a loop target, a ``with ... as``, an unpacking: not a value we can read
                elif isinstance(node, ast.ImportFrom):
                    for a in node.names:
                        if (a.asname or a.name) != name:
                            continue
                        target = self.find(node.module or "", node.level, path)
                        tree = self.tree(target) if target else None
                        got = self._name(a.name, target, [tree], depth + 1) if tree is not None and depth < 8 else None
                        if got is None:
                            return None
                        found |= got
                        seen = True
            if seen:
                return found
        return None

    def _imported_module(self, alias: str, path: Path, scopes: list[ast.AST]) -> Optional[Path]:
        for scope in reversed(scopes):
            for node in _own_nodes(scope):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        if a.asname == alias or (a.asname is None and a.name == alias):
                            return self.find(a.name, 0, path)
                elif isinstance(node, ast.ImportFrom):
                    for a in node.names:
                        if (a.asname or a.name) == alias:
                            mod = f"{node.module}.{a.name}" if node.module else a.name
                            return self.find(mod, node.level, path)
        return None


_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _own_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    """The nodes of a module or function, not those of the functions and classes inside it."""
    todo = list(ast.iter_child_nodes(scope))
    while todo:
        node = todo.pop()
        yield node
        if not isinstance(node, (*_FUNCS, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(node))


def _is_parameter(scope: ast.AST, name: str) -> bool:
    if not isinstance(scope, _FUNCS):
        return False
    a = scope.args
    return any(x is not None and x.arg == name for x in (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg))


def _assigned(node: ast.AST, name: str) -> Optional[ast.expr]:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
        return node.value
    if isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and isinstance(node.target, ast.Name) and node.target.id == name:
        return node.value
    return None


def _binds_otherwise(node: ast.AST, name: str) -> bool:
    targets: list[ast.AST] = []
    if isinstance(node, ast.Assign):
        targets = [t for t in node.targets if not isinstance(t, ast.Name)]
    elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension, ast.AugAssign)):
        targets = [node.target]
    elif isinstance(node, ast.withitem) and node.optional_vars is not None:
        targets = [node.optional_vars]
    return any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == name
               for t in targets for n in ast.walk(t))


def _builder_names(tree: ast.Module) -> dict[str, str]:
    """Local name -> builder, so ``from orion.grammar.acts import build_act as b`` is still seen."""
    out = {b: b for b in BUILDERS}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            out.update({a.asname: a.name for a in node.names if a.asname and a.name in BUILDERS})
    return out


def _calls(tree: ast.Module) -> Iterator[tuple[ast.Call, str, list[ast.AST]]]:
    names = _builder_names(tree)

    def walk(node: ast.AST, scopes: list[ast.AST]) -> Iterator[tuple[ast.Call, str, list[ast.AST]]]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Call):
                f = child.func
                called = names.get(f.id) if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
                if called in BUILDERS:
                    yield child, called, scopes
            yield from walk(child, [*scopes, child] if isinstance(child, _FUNCS) else scopes)

    yield from walk(tree, [tree])


def _actor_expr(call: ast.Call, builder: str) -> Optional[ast.expr]:
    for kw in call.keywords:
        if kw.arg == "actor":
            return kw.value
    pos = BUILDERS[builder]
    return call.args[pos] if pos is not None and len(call.args) > pos else None


def scan(root: Path) -> ActScan:
    out = ActScan()
    mods = _Modules(root)
    for path in _source_files(root):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if not any(b in text for b in BUILDERS):
            continue
        rel = path.relative_to(root).as_posix()
        tree = mods.tree(path)
        if tree is None:
            out.unresolved.append((f"{rel}::<file does not parse>", rel))
            continue
        for call, builder, scopes in _calls(tree):
            expr = _actor_expr(call, builder)
            where = f"{rel}:{call.lineno}"
            got = mods.values(expr, path, scopes)
            if got is None:
                out.unresolved.append((f"{rel}::{ast.unparse(expr) if expr is not None else '<no actor=>'}", where))
                continue
            for actor in got:
                out.actors.setdefault(actor, []).append(where)
    return out

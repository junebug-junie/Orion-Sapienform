"""Which top-level definitions a service can run: its own app/ files, and the orion/ code they reach.

A service runs far more SQL than its app folder holds, because shared SQL lives in orion/ (issue #5056).
Reading every file it imports would be wrong the other way: one import of a large module would demand a grant
for every query in it. So the walk goes by name. It starts from every name used in services/<svc>/app and
follows imports to the function, class or constant that name means, then to the names that one uses.

A method counts when its class is reached and some reached code uses its name as an attribute (`x.save`), on any
object. Methods Python or a base class may call by themselves always count: dunders, and every method of a class
with a base. Not seen: a name built at run time (getattr, importlib, an entry point). A script block under
`if __name__ == "__main__"` in orion/ is left out, because importing the file does not run it.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
#: The key for a module's own top-level statements that define nothing (a call, a loop). They run on import.
TOP = "<module>"


@dataclass(frozen=True)
class Reached:
    """One definition a service can run. `at` is file:name. `via` is how the walk got there, nearest first."""

    at: str
    code: str
    via: tuple[str, ...]


def _is_script_guard(node: ast.AST) -> bool:
    return (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__")


def _split_class(node: ast.ClassDef) -> tuple[list[ast.AST], dict[str, ast.AST]]:
    """(what always counts, the methods that count only when something uses their name)."""
    if node.bases or node.keywords:
        return [node], {}
    later = {m.name: m for m in node.body
             if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
             and not (m.name.startswith("__") and m.name.endswith("__"))}
    always = [c for c in [*node.decorator_list, *node.body] if later.get(getattr(c, "name", None)) is not c]
    return always, later


class _Module:
    def __init__(self, path: Path, root: Path) -> None:
        self.path = path
        self.code = path.read_text(encoding="utf-8")
        self.lines = self.code.splitlines()
        self.tree = ast.parse(self.code)
        self.defs: dict[str, list[ast.AST]] = {}
        self.imports: dict[str, tuple[str, str | None]] = {}
        self.stars: list[str] = []
        package = list(path.relative_to(root).with_suffix("").parts[:-1])
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.imports[a.asname or a.name.split(".")[0]] = (a.name if a.asname else a.name.split(".")[0], None)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level:
                    module = ".".join(package[: len(package) - node.level + 1] + ([module] if module else []))
                for a in node.names:
                    if a.name == "*":
                        self.stars.append(module)
                    else:
                        self.imports[a.asname or a.name] = (module, a.name)
        self._collect(self.tree.body)

    def _collect(self, body: Iterable[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, _DEFS):
                self.defs.setdefault(node.name, []).append(node)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = {x.id for t in targets for x in ast.walk(t) if isinstance(x, ast.Name)}
                for name in names or {TOP}:
                    self.defs.setdefault(name, []).append(node)
            elif _is_script_guard(node):
                continue
            elif isinstance(node, (ast.If, ast.Try, ast.With)):
                self._collect(c for c in ast.iter_child_nodes(node) if isinstance(c, ast.stmt))
                for handler in getattr(node, "handlers", []):
                    self._collect(handler.body)
            elif not isinstance(node, (ast.Import, ast.ImportFrom)):
                self.defs.setdefault(TOP, []).append(node)

    def source(self, nodes: Iterable[ast.AST]) -> str:
        return "\n\n".join("\n".join(self.lines[n.lineno - 1:n.end_lineno]) for n in nodes)


class CodeReach:
    """Walks services against one checkout. Each orion/ file is parsed once, however many services use it."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self._modules: dict[Path, _Module] = {}

    def _load(self, path: Path, root: Path) -> _Module:
        if path not in self._modules:
            self._modules[path] = _Module(path, root)
        return self._modules[path]

    def _find(self, module: str, service_root: Path) -> _Module | None:
        head = module.split(".")[0]
        if head not in ("orion", "app"):
            return None
        root = service_root if head == "app" else self.repo
        base = root.joinpath(*module.split("."))
        for path in (base.with_suffix(".py"), base / "__init__.py"):
            if path.is_file():
                return self._load(path, root)
        return None

    def _resolve(self, module: _Module | None, name: str, service_root: Path,
                 seen: set[tuple[Path, str]] | None = None) -> tuple[_Module, str] | None:
        """The module that really defines `name`, through re-exports and star imports."""
        seen = set() if seen is None else seen
        while module is not None and (module.path, name) not in seen:
            seen.add((module.path, name))
            if name in module.defs:
                return module, name
            if name in module.imports:
                source, original = module.imports[name]
                if original is None:
                    return None
                module, name = self._find(source, service_root), original
                continue
            for star in module.stars:
                found = self._resolve(self._find(star, service_root), name, service_root, seen)
                if found:
                    return found
            return None
        return None

    def _uses(self, module: _Module, nodes: Iterable[ast.AST], service_root: Path) -> Iterator[tuple[_Module, str]]:
        for node in (x for top in nodes for x in ast.walk(top)):
            found = None
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                found = self._resolve(module, node.id, service_root)
            elif isinstance(node, ast.Attribute):
                parts, value = [node.attr], node.value
                while isinstance(value, ast.Attribute):
                    parts.append(value.attr)
                    value = value.value
                if isinstance(value, ast.Name) and value.id in module.imports:
                    source, original = module.imports[value.id]
                    dotted = ".".join(p for p in (source, original, *reversed(parts[1:])) if p)
                    found = self._resolve(self._find(dotted, service_root), node.attr, service_root)
            if found:
                yield found

    def service(self, service: str) -> list[Reached]:
        """Every app/ file whole, then every orion/ definition those files can reach."""
        service_root = self.repo / "services" / service
        came_from: dict[tuple[Path, str], tuple[Path, str] | None] = {}
        out: list[Reached] = []
        queue: list[tuple[_Module, str, list[ast.AST]]] = []
        used: set[str] = set()  # every attribute name reached code uses
        waiting: dict[str, list[tuple[_Module, str, ast.AST, tuple[Path, str]]]] = {}

        def label(key: tuple[Path, str]) -> str:
            rel = key[0].relative_to(self.repo).as_posix()
            return rel if key[1] == "" else f"{rel}:{key[1]}"

        def add(module: _Module, name: str, nodes: list[ast.AST], source: tuple[Path, str] | None) -> None:
            if (module.path, name) not in came_from:
                came_from[(module.path, name)] = source
                queue.append((module, name, nodes))

        for path in sorted((service_root / "app").rglob("*.py")):
            module = self._load(path, service_root)
            add(module, "", [module.tree], None)
        while queue:
            module, name, nodes = queue.pop()
            key = (module.path, name)
            if name:  # in orion/, a class waits for its method names to be used
                parts: list[ast.AST] = []
                for node in nodes:
                    if not isinstance(node, ast.ClassDef):
                        parts.append(node)
                        continue
                    always, later = _split_class(node)
                    parts += always
                    for method, body in later.items():
                        if method in used:
                            add(module, f"{node.name}.{method}", [body], key)
                        else:
                            waiting.setdefault(method, []).append((module, f"{node.name}.{method}", body, key))
                nodes = parts
            via, back = [], came_from[key]
            while back is not None:
                via.append(label(back))
                back = came_from[back]
            out.append(Reached(label(key), module.code if name == "" else module.source(nodes), tuple(via)))
            for attr in {x.attr for n in nodes for x in ast.walk(n) if isinstance(x, ast.Attribute)} - used:
                used.add(attr)
                for owner, full, body, source in waiting.pop(attr, []):
                    add(owner, full, [body], source)
            for target, found in self._uses(module, nodes, service_root):
                if target.path.is_relative_to(service_root):
                    continue  # app/ files are in whole already
                for each in (found, TOP):
                    if each in target.defs:
                        add(target, each, target.defs[each], key)
        return sorted(out, key=lambda r: r.at)

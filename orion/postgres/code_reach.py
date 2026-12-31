"""Which top-level definitions a service can run: its own app/ files, and the orion/ code they reach.

A service runs far more SQL than its app folder holds, because shared SQL lives in orion/ (issue #5056).
Reading every file it imports would be wrong the other way: one import of a large module would demand a grant
for every query in it. So the walk goes by name. It starts from every name used in services/<svc>/app and
follows imports to the function, class or constant that name means, then to the names that one uses.

A method counts when its class is reached and some reached code uses its name as an attribute (`x.save`), on any
object. Methods Python or a base class may call by themselves always count: dunders, and every method of a class
with a base. So does a decorated function, once anything else in its file is reached: a decorator such as
`@router.get` hands it to something that calls it. A module used as a value (in a list, passed to a call) counts
whole. A name imported twice in one file means both.

Not seen: a name built at run time (getattr, importlib, an entry point), and a module imported only for what its
import does. A script block under `if __name__ == "__main__"` in orion/ is left out, because importing the file
does not run it.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator

_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
#: The key for a module's own top-level statements that define nothing (a call, a loop). They run on import.
TOP = "<module>"
#: Decorators that only wrap a function. Any other may register it with something that calls it later.
_PLAIN_DECORATORS = frozenset({
    "lru_cache", "cache", "wraps", "singledispatch", "contextmanager", "asynccontextmanager", "overload",
})


@dataclass(frozen=True)
class Reached:
    """One definition a service can run. `at` is file:name. `via` is how the walk got there, nearest first."""

    at: str
    nodes: tuple[ast.AST, ...]
    via: tuple[str, ...]


def _is_script_guard(node: ast.AST) -> bool:
    return (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__")


def _registered(node: ast.AST) -> bool:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    called = [d.func if isinstance(d, ast.Call) else d for d in node.decorator_list]
    return any(getattr(d, "attr", getattr(d, "id", None)) not in _PLAIN_DECORATORS for d in called)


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
        self.tree = ast.parse(path.read_text(encoding="utf-8"))
        self.defs: dict[str, list[ast.AST]] = {}
        self.imports: dict[str, set[tuple[str, str | None]]] = {}
        self.stars: list[str] = []
        package = list(path.relative_to(root).with_suffix("").parts[:-1])
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    head = a.name.split(".")[0]
                    self.imports.setdefault(a.asname or head, set()).add((a.name if a.asname else head, None))
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level:
                    module = ".".join(package[: len(package) - node.level + 1] + ([module] if module else []))
                for a in node.names:
                    if a.name == "*":
                        self.stars.append(module)
                    else:
                        self.imports.setdefault(a.asname or a.name, set()).add((module, a.name))
        self._collect(self.tree.body)
        #: What reaching anything in this file also reaches.
        self.on_import = [n for n, nodes in self.defs.items() if n == TOP or any(_registered(x) for x in nodes)]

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


#: Extra runtime package directories beside app/ (Hub serves scripts.main and scripts.retro_gateway).
SERVICE_EXTRA_PACKAGES: dict[str, tuple[str, ...]] = {
    "orion-hub": ("scripts",),
}


class CodeReach:
    """Walks services against one checkout. Each orion/ file is parsed once, however many services use it."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self._modules: dict[Path, _Module] = {}
        self._found: dict[tuple[str, Path], _Module | None] = {}

    def _load(self, path: Path, root: Path) -> _Module:
        if path not in self._modules:
            self._modules[path] = _Module(path, root)
        return self._modules[path]

    def _find(self, module: str, service_root: Path) -> _Module | None:
        key = (module, service_root)
        if key not in self._found:
            self._found[key] = self._look_up(module, service_root)
        return self._found[key]

    def _look_up(self, module: str, service_root: Path) -> _Module | None:
        head = module.split(".")[0]
        extra = SERVICE_EXTRA_PACKAGES.get(service_root.name, ())
        if head not in ("orion", "app", *extra):
            return None
        root = service_root if head != "orion" else self.repo
        base = root.joinpath(*module.split("."))
        for path in (base.with_suffix(".py"), base / "__init__.py"):
            if path.is_file():
                return self._load(path, root)
        return None

    def _resolve(self, module: _Module | None, name: str, service_root: Path,
                 seen: set[tuple[Path, str]] | None = None) -> Iterator[tuple[_Module, str]]:
        """Each definition `name` can mean, through re-exports and star imports. A module means all it defines."""
        seen = set() if seen is None else seen
        if module is None or (module.path, name) in seen:
            return
        seen.add((module.path, name))
        if name in module.defs:
            yield module, name
        for source, original in sorted(module.imports.get(name, ()), key=str):
            whole = self._find(".".join(p for p in (source, original) if p), service_root)
            if whole is not None:
                yield from ((whole, each) for each in whole.defs)
            elif original is not None:
                yield from self._resolve(self._find(source, service_root), original, service_root, seen)
        if name not in module.defs and name not in module.imports:
            for star in module.stars:
                yield from self._resolve(self._find(star, service_root), name, service_root, seen)

    def _dotted(self, module: _Module, node: ast.Attribute, service_root: Path) -> tuple[bool, list[tuple[_Module, str]]]:
        """(whether `a.b.c` starts at an imported module, what it names). `a` alone is then not a use of all of it."""
        parts: list[str] = []
        value: ast.AST = node
        while isinstance(value, ast.Attribute):
            parts.insert(0, value.attr)
            value = value.value
        if not isinstance(value, ast.Name):
            return False, []
        inside, found = False, []
        for source, original in sorted(module.imports.get(value.id, ()), key=str):
            path = [p for p in (source, original) if p]
            # The longest prefix that is a module, then the name after it. The rest are attributes of that object.
            for cut in range(len(parts), -1, -1):
                target = self._find(".".join([*path, *parts[:cut]]), service_root)
                if target is None:
                    continue
                inside = True
                if cut == len(parts):
                    found += [(target, each) for each in target.defs]
                else:
                    found += self._resolve(target, parts[cut], service_root)
                break
        return inside, found

    def _uses(self, module: _Module, nodes: Iterable[ast.AST], service_root: Path) -> Iterator[tuple[_Module, str]]:
        queue = list(nodes)
        while queue:
            node = queue.pop()
            if isinstance(node, ast.Attribute):
                inside, found = self._dotted(module, node, service_root)
                if inside:
                    yield from found
                    continue
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                yield from self._resolve(module, node.id, service_root)
            queue += ast.iter_child_nodes(node)

    def service(self, service: str) -> list[Reached]:
        """Every app/ file whole, then every orion/ definition those files can reach."""
        service_root = self.repo / "services" / service
        came_from: dict[tuple[Path, str], tuple[Path, str] | None] = {}
        out: list[Reached] = []
        queue: list[tuple[_Module, str, list[ast.AST]]] = []
        used: set[str] = set()  # every attribute name reached code uses
        waiting: dict[str, list[tuple[_Module, str, ast.AST, tuple[Path, str]]]] = {}

        # Asked hundreds of thousands of times about a few hundred files.
        relative = lru_cache(maxsize=None)(lambda path: path.relative_to(self.repo).as_posix())
        in_service = lru_cache(maxsize=None)(lambda path: path.is_relative_to(service_root))

        def label(key: tuple[Path, str]) -> str:
            rel = relative(key[0])
            return rel if key[1] == "" else f"{rel}:{key[1]}"

        def add(module: _Module, name: str, nodes: list[ast.AST], source: tuple[Path, str] | None) -> None:
            if (module.path, name) not in came_from:
                came_from[(module.path, name)] = source
                queue.append((module, name, nodes))

        roots = [service_root / "app"] + [
            service_root / pkg for pkg in SERVICE_EXTRA_PACKAGES.get(service, ()) if (service_root / pkg).is_dir()
        ]
        for root_dir in roots:
            for path in sorted(root_dir.rglob("*.py")):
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
            out.append(Reached(label(key), tuple(nodes), tuple(via)))
            for attr in {x.attr for n in nodes for x in ast.walk(n) if isinstance(x, ast.Attribute)} - used:
                used.add(attr)
                for owner, full, body, source in waiting.pop(attr, []):
                    add(owner, full, [body], source)
            for target, found in self._uses(module, nodes, service_root):
                if in_service(target.path):
                    continue  # app/ files are in whole already
                for each in (found, *target.on_import):
                    add(target, each, target.defs[each], key)
        return sorted(out, key=lambda r: r.at)

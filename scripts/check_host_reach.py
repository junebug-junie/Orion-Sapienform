#!/usr/bin/env python3
"""Host-reach gate: a container that can reach the host is written down with a reason, or CI fails.

Why (safe-sandbox spec, patch D2, 2026-12-03): Orion's Docker door refuses exec into any container that
leads back to the host (privileged, a host namespace, devices, the Docker socket, a host system path, a
writable bind over code). Nothing stopped a new compose file from adding one of those, so a new hole
showed up only when someone ran a census by hand. This gate runs the door's own rule,
services/orion-docker-door/app/door.py host_reach(), on every service in every
services/*/docker-compose*.yml, and compares the answer with config/integration/host_reach.yaml.

How a compose service is judged:
  services/orion-docker-door/app/compose_reach.py turns the service into the inspect shape the door reads
  (HostConfig + Mounts). Variables resolve from the repo-root .env_example, then the service's
  .env_example, then the compose default. A variable with no value and no default, a bind it cannot
  parse, or a YAML error fails the gate: an empty source is a mount the door never got to judge.
  compose_reach.all_reasons() calls host_reach() again after clearing each reason it found, so a service
  gets every reason, not only the first.

Rules (each one fails the gate):

  1. a service reaches the host for a reason with no entry under services: in the registry;
  2. an entry is stale: the service is gone, or it no longer reaches the host for that reason
     (delete it: the ratchet moving the right way);
  3. a service that mounts a runtime socket runs code that starts a claude process, and has no
     claude_with_socket entry. "Runs code": the service's own .py files, plus the orion/ modules they
     import, followed import by import. The claude detector is check_cortex_routing.scan_source's;
  4. more tracked .env_example files hold a Postgres superuser DSN (postgres[ql][+driver]://postgres:)
     than superuser_dsn_ceiling.count (fewer prints a note: lower the count). A raised count needs a new
     ref and a later decided_on than the merge base's, and is printed for review;
  5. an entry is NEW since the merge base with origin/main and is not "decided" (new code cannot be
     "unreviewed"), or an entry that was "decided" went back to "unreviewed".
  Also: a tracked compose file outside services/*/docker-compose*.yml fails (the gate cannot see it).
  Mount reasons on a writable bind end in ":rw", and "devices:" names the host paths, so dropping ":ro"
  or adding a device is a new reason, not a match for an old entry. Every entry needs a status (decided | unreviewed) and a why; a decided entry needs a ref ("#N",
  or a repo file that names the compose file), decided_by and decided_on. Only Juniper marks an entry
  decided or raises the DSN count (spec answer 6); CI cannot see who typed it, so new decided entries
  are printed for a reviewer.

Run from the repo root:

    python3 scripts/check_host_reach.py                 # gate
    python3 scripts/check_host_reach.py --require-base  # CI: no merge base is a failure
    python3 scripts/check_host_reach.py --report        # every service that reaches the host, as Markdown
    python3 scripts/check_host_reach.py --json
"""
from __future__ import annotations

import argparse
import ast
import functools
import importlib.util
import json
import posixpath
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY = "config/integration/host_reach.yaml"
VECTORS = "config/integration/host_reach_vectors.yaml"
DOOR_APP = "services/orion-docker-door/app"
STATUSES = ("decided", "unreviewed")
# postgresql://postgres:..., postgres://postgres:..., postgresql+asyncpg://postgres:...
SUPERUSER_DSN_RE = re.compile(r"postgres(?:ql)?(?:\+\w+)?://postgres:")
# Tracked compose-named files that are not a service's deployable compose file (test fixtures).
_COMPOSE_SKIP = ("tests/fixtures/",)
SOCKET_PREFIX = "socket:"
FIX = ("Fix: remove the setting (a :ro bind, no privileged, a narrower device), or add an entry with a why to "
       + REGISTRY + ". A new entry must be status 'decided' (Juniper decides).")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_cortex_routing as _cortex  # noqa: E402  (the claude detector and the ref/decided checks)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)  # dataclasses look up their module
    spec.loader.exec_module(module)
    return module


def load_door(root: Path):
    """(door, compose_reach) modules from the tree being checked, so the gate runs the rule it ships."""
    door = _load("orion_docker_door_rule", root / DOOR_APP / "door.py")
    reach = _load("orion_docker_door_compose_reach", root / DOOR_APP / "compose_reach.py")
    return door, reach


def door_rule(door, reach):
    """door.host_reach with the host's Docker data root (the live door reads it from the daemon)."""
    return functools.partial(door.host_reach, docker_root=reach.HOST_DOCKER_ROOT)


# --- rule 6: pinned vectors ------------------------------------------------------------------

def load_vectors_text(text: str) -> list[dict[str, Any]]:
    data = yaml.safe_load(text) or {}
    vectors = data.get("vectors") if isinstance(data, Mapping) else None
    return [v for v in vectors or [] if isinstance(v, Mapping)]


def vector_problems(root: Path, vectors: list[Mapping[str, Any]], base_names: Optional[set[str]]) -> list[str]:
    """Every pinned vector must still read as host reach; a vector at the merge base may not be removed.

    The gate loads door.py from the tree it checks, so a narrowed host_reach() would make registry
    entries look stale (fixed) when the rule was only weakened. These vectors are the door's known
    holes, written as inspect shapes; each one must still give a reason that starts with "expect".
    """
    out: list[str] = []
    if not vectors:
        return [f"{VECTORS}: no vectors (the door rule is unpinned)"]
    door, reach = load_door(root)
    rule = door_rule(door, reach)
    names = set()
    for v in vectors:
        name = str(v.get("name") or "")
        expect = str(v.get("expect") or "")
        names.add(name)
        if not name or not expect or not isinstance(v.get("inspect"), Mapping):
            out.append(f"{VECTORS}: vector {name or '?'} needs name, expect and inspect")
            continue
        got = reach.all_reasons(dict(v["inspect"]), rule)
        if not any(r.startswith(expect) for r in got):
            out.append(f"{VECTORS}: vector {name!r} no longer reads as host reach (want a reason starting "
                       f"{expect!r}, got {got}). The door rule was narrowed: restore it, or Juniper removes "
                       f"the vector in its own reviewed PR.")
    for gone in sorted((base_names or set()) - names):
        out.append(f"{VECTORS}: vector {gone!r} was removed. Vectors only grow; removing one is how a "
                   f"weakened door rule would pass.")
    return out


# --- census ----------------------------------------------------------------------------------

@dataclass
class ServiceReach:
    key: str                       # "services/<svc>/docker-compose.yml:<service>"
    compose: str
    service_dir: str
    reasons: list[str] = field(default_factory=list)
    error: str = ""


def compose_files(root: Path) -> list[Path]:
    return sorted(p for p in root.glob("services/*/docker-compose*.yml") if p.is_file())


_COMPOSE_NAME_RE = re.compile(r"(^|/)(docker-)?compose[^/]*\.ya?ml$")


def uncovered_compose_files(root: Path) -> list[str]:
    """Tracked compose files the glob above does not read (a new place for a hole to hide)."""
    listed = _git(root, "ls-files")
    if listed is None:
        return []
    covered = {p.relative_to(root).as_posix() for p in compose_files(root)}
    return sorted(p for p in listed.splitlines()
                  if _COMPOSE_NAME_RE.search(p) and p not in covered and not p.startswith(_COMPOSE_SKIP))


def census(root: Path) -> list[ServiceReach]:
    door, reach = load_door(root)
    out: list[ServiceReach] = []
    root_env = root / ".env_example"
    for path in compose_files(root):
        rel = path.relative_to(root).as_posix()
        svc_dir = path.parent.relative_to(root).as_posix()
        env = reach.load_env(root_env, path.parent / ".env_example")
        base_dir = posixpath.join(reach.HOST_REPO_ROOT, svc_dir)
        try:
            data = reach.load_compose(path.read_text(encoding="utf-8"))
            reach.check_top_level(data)
            services = data.get("services") or {}
        except (yaml.YAMLError, reach.ComposeReachError) as exc:
            out.append(ServiceReach(f"{rel}:*", rel, svc_dir, error=f"cannot read compose file: {exc}"))
            continue
        for name in services:
            item = ServiceReach(f"{rel}:{name}", rel, svc_dir)
            try:
                inspect = reach.inspect_service(reach.expand_service(services, name), env, base_dir)
                item.reasons = reach.all_reasons(inspect, door_rule(door, reach))
            except reach.ComposeReachError as exc:
                item.error = str(exc)
            out.append(item)
    return out


# --- rule 3: code that starts claude, next to a socket ---------------------------------------

_SKIP_DIRS = frozenset({"tests", "evals", "__pycache__", ".venv", "venv", "node_modules"})


def _module_files(root: Path, module: str) -> list[Path]:
    parts = module.split(".")
    base = root.joinpath(*parts)
    return [p for p in (base.with_suffix(".py"), base / "__init__.py") if p.is_file()]


def _imports(root: Path, path: Path, tree: ast.AST) -> set[Path]:
    """orion/ files this file imports (absolute and relative imports inside orion/)."""
    found: set[Path] = set()
    rel = path.relative_to(root)
    package = list(rel.parent.parts)
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level and package and package[0] == "orion":
                anchor = package[: len(package) - (node.level - 1)] if node.level > 1 else package
                mod = ".".join(anchor + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            names = [mod] + [f"{mod}.{a.name}" for a in node.names if a.name != "*"]
        for name in names:
            if name == "orion" or name.startswith("orion."):
                for p in _module_files(root, name):
                    found.add(p)
                # "import orion.a.b" also runs orion/a/__init__.py
                parts = name.split(".")
                for i in range(1, len(parts)):
                    init = root.joinpath(*parts[:i], "__init__.py")
                    if init.is_file():
                        found.add(init)
    return found


class SpawnFinder:
    """Which files a service runs start a claude process. Cached per file."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._cache: dict[Path, tuple[set[Path], list[str]]] = {}

    def _file(self, path: Path) -> tuple[set[Path], list[str]]:
        if path not in self._cache:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                tree = ast.parse(text)
            except (OSError, SyntaxError):
                self._cache[path] = (set(), [])
                return self._cache[path]
            rel = path.relative_to(self.root).as_posix()
            scan = _cortex.scan_source(rel, text)
            spawn = [e for e in scan.rails.get("claude", []) if "starts a process" in e]
            self._cache[path] = (_imports(self.root, path, tree), [f"{rel} {e}" for e in spawn])
        return self._cache[path]

    def service(self, service_dir: str) -> list[str]:
        start = [p for p in (self.root / service_dir).rglob("*.py")
                 if not (set(p.relative_to(self.root).parts) & _SKIP_DIRS) and not p.name.startswith("test_")]
        seen: set[Path] = set()
        todo = list(start)
        evidence: list[str] = []
        while todo:
            path = todo.pop()
            if path in seen:
                continue
            seen.add(path)
            imports, spawn = self._file(path)
            evidence += spawn
            todo.extend(imports - seen)
        return sorted(evidence)


# --- rule 4: superuser DSNs ------------------------------------------------------------------

def _git(root: Path, *args: str) -> Optional[str]:
    try:
        return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                              text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def superuser_dsn_files(root: Path) -> list[str]:
    listed = _git(root, "ls-files", "*.env_example")
    if listed is None:
        paths: Iterable[str] = (p.relative_to(root).as_posix() for p in root.rglob("*.env_example"))
    else:
        paths = [p for p in listed.splitlines() if p]
    out = []
    for rel in paths:
        try:
            if SUPERUSER_DSN_RE.search((root / rel).read_text(encoding="utf-8", errors="replace")):
                out.append(rel)
        except OSError:
            continue
    return sorted(out)


def base_superuser_dsn_files(root: Path, merge_base: str) -> Optional[set[str]]:
    out = subprocess.run(["git", "-C", str(root), "grep", "-l", "-E", r"postgres(ql)?(\+[A-Za-z0-9_]+)?://postgres:",
                          merge_base, "--", "*.env_example"], capture_output=True, text=True)
    if out.returncode not in (0, 1):
        return None
    return {line.split(":", 1)[1] for line in out.stdout.splitlines() if ":" in line}


# --- registry + base -------------------------------------------------------------------------

SEEDING = "seeding"


def load_registry_text(text: str) -> dict[str, Any]:
    data = yaml.safe_load(text) or {}
    data.setdefault("services", {})
    data.setdefault("claude_with_socket", {})
    data.setdefault("superuser_dsn_ceiling", {})
    data.setdefault("unreviewed_ceiling", {})
    for key in ("services", "claude_with_socket", "superuser_dsn_ceiling", "unreviewed_ceiling"):
        if data[key] is None:
            data[key] = {}
    return data


def merge_base_of(root: Path, base_ref: str) -> str:
    return (_git(root, "merge-base", "HEAD", base_ref) or "").strip()


def load_base_registry(root: Path, merge_base: str, base_ref: str) -> tuple[Optional[Any], str]:
    if not merge_base:
        return None, f"no merge base with {base_ref}"
    if _git(root, "cat-file", "-e", f"{merge_base}:{REGISTRY}") is None:
        if _git(root, "cat-file", "-e", f"{merge_base}^{{commit}}") is None:
            return None, f"cannot read merge base {merge_base[:10]}"
        # A branch cut before the registry landed has no registry at its merge base. Seeding is allowed
        # only while the base ref has none either; otherwise compare with the base ref's registry, so an
        # old branch (or a delete-and-re-add) cannot add an unreviewed entry.
        tip = _git(root, "show", f"{base_ref}:{REGISTRY}")
        if tip is not None:
            return load_registry_text(tip), (f"{REGISTRY} is missing at merge base {merge_base[:10]} but exists "
                                             f"on {base_ref}; compared with {base_ref}")
        return SEEDING, f"{REGISTRY} is new on this branch (seeding); new-entry rule skipped"
    text = _git(root, "show", f"{merge_base}:{REGISTRY}")
    if text is None:
        return None, f"cannot read {REGISTRY} at merge base {merge_base[:10]}"
    return load_registry_text(text), f"merge base {merge_base[:10]}"


@dataclass
class Result:
    failures: list[str] = field(default_factory=list)
    new_decided: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _ref_problem(entry: Mapping[str, Any], root: Path, subject: str) -> Optional[str]:
    ref = str(entry.get("ref") or "").strip()
    if ref.split("#", 1)[0] == REGISTRY:
        return f"ref {ref!r} is this registry, so it records no decision"
    return _cortex.ref_problem(ref, root, subject)


def entry_problems(entry: Any, root: Path, subject: str) -> list[str]:
    if not isinstance(entry, Mapping):
        return [f"entry must be a mapping with status and why, got {entry!r}"]
    out = []
    status = entry.get("status")
    if status not in STATUSES:
        out.append(f"status must be one of {list(STATUSES)}, got {status!r}")
    if not str(entry.get("why") or "").strip():
        out.append("no why")
    if status == "decided":
        problem = _ref_problem(entry, root, subject)
        if problem:
            out.append(problem)
        out += _cortex.decided_problems(entry)
    return out


def _who(entry: Mapping[str, Any]) -> str:
    return f"ref {entry.get('ref')}, by {entry.get('decided_by')} on {entry.get('decided_on')}"


def evaluate(registry: Mapping[str, Any], found: list[ServiceReach], spawns: Mapping[str, list[str]],
             dsn_files: list[str], *, base_registry: Any, base_dsn_files: Optional[set[str]],
             root: Path) -> Result:
    res = Result()
    services = registry.get("services") or {}
    by_key = {s.key: s for s in found}

    # Parse failures first: a service the gate cannot read is a service it cannot judge.
    for path in uncovered_compose_files(root):
        res.failures.append(f"{path}: a compose file outside services/*/docker-compose*.yml, so this gate cannot "
                            f"judge it. Move it there, or teach compose_files() to read it.")
    for s in found:
        if s.error:
            res.failures.append(f"{s.key}: {s.error}")

    # Rule 1: every reason has an entry.
    for s in found:
        entries = services.get(s.key) or {}
        for reason in s.reasons:
            if reason not in entries:
                res.failures.append(f"{s.key}: reaches the host ({reason}) and has no entry. {FIX}")

    # Rule 2 + entry shape.
    # hand_started:<container> is a D3 live-census key for containers whose compose
    # lives outside this repo (external compose projects, or truly hand-started).
    # The gate has no compose YAML to judge them against, so they are never
    # "stale" here. Orphans (renamed/deleted containers) are a live concern:
    # D3 marks unmatched live reachers missing; a registry row with no live
    # container simply stops appearing on the panel. Audit those separately.
    for key, entries in sorted(services.items()):
        hand_started = key.startswith("hand_started:")
        compose = "" if hand_started else key.rsplit(":", 1)[0]
        s = by_key.get(key)
        if not isinstance(entries, Mapping) or not entries:
            res.failures.append(f"{key}: entry must map each reason to {{status, why, ...}}")
            continue
        if hand_started and key.rstrip(":") == "hand_started":
            res.failures.append(f"{key}: hand_started key must name a container (hand_started:<name>).")
            continue
        for reason, entry in sorted(entries.items()):
            for problem in entry_problems(entry, root, compose or REGISTRY):
                res.failures.append(f"{key} [{reason}]: {problem}")
            if hand_started:
                continue
            if s is None:
                res.failures.append(f"{key} [{reason}]: stale entry (the service is gone). Delete it from {REGISTRY}.")
            elif not s.error and reason not in s.reasons:
                res.failures.append(f"{key} [{reason}]: stale entry (no longer reaches the host this way). "
                                    f"Delete it from {REGISTRY}.")

    # Rule 3: claude next to a socket.
    cws = registry.get("claude_with_socket") or {}
    flagged = set()
    for s in found:
        if any(r.startswith(SOCKET_PREFIX) for r in s.reasons) and spawns.get(s.key):
            flagged.add(s.key)
            if s.key not in cws:
                res.failures.append(f"{s.key}: mounts a runtime socket and runs code that starts claude "
                                    f"({spawns[s.key][0]}). A shell of Orion's must not sit next to the real "
                                    f"socket: move the spawn out. An exception is a claude_with_socket entry Juniper decides "
                                    f"(status decided, ref, decided_by, decided_on; CI prints it for review).")
    for key, entry in sorted(cws.items()):
        for problem in entry_problems(entry, root, key.rsplit(":", 1)[0]):
            res.failures.append(f"claude_with_socket {key}: {problem}")
        if key not in flagged:
            res.failures.append(f"claude_with_socket {key}: stale entry (no socket, or no claude spawn). "
                                f"Delete it from {REGISTRY}.")

    # Rule 4: superuser DSN ceiling.
    ceiling = registry.get("superuser_dsn_ceiling") or {}
    count = ceiling.get("count")
    if not isinstance(count, int) or count < 0:
        res.failures.append(f"superuser_dsn_ceiling.count must be a whole number, got {count!r}")
    else:
        n = len(dsn_files)
        if n > count:
            new = sorted(set(dsn_files) - (base_dsn_files or set())) if base_dsn_files is not None else dsn_files
            res.failures.append(
                f"{n} tracked .env_example files hold a Postgres superuser DSN; the ceiling is {count}. New: "
                f"{', '.join(new) or '(none named: compare with the merge base)'}. A new Postgres superuser DSN; "
                f"give this service its own role (D1), or raise superuser_dsn_ceiling with a decided entry.")
        elif n < count:
            # A note, not a failure: two PRs that each remove one DSN would otherwise turn main red together.
            res.notes.append(f"superuser_dsn_ceiling.count is {count} but only {n} files hold a superuser DSN. "
                             f"Lower the count to {n} (the ratchet moving the right way).")
    for problem in entry_problems({**ceiling, "status": "decided"}, root, "superuser_dsn_ceiling") if ceiling else []:
        if "does not name" in problem:
            continue  # a ref for the ceiling cannot name a compose file
        res.failures.append(f"superuser_dsn_ceiling: {problem}")

    # Rule 7: the unreviewed count only goes down. Fixing a compose file or Juniper deciding lowers it.
    n_unrev = count_unreviewed(registry)
    ceiling_u = (registry.get("unreviewed_ceiling") or {}).get("count")
    if not isinstance(ceiling_u, int) or ceiling_u < 0:
        res.failures.append(f"unreviewed_ceiling.count must be a whole number, got {ceiling_u!r}")
    else:
        if n_unrev > ceiling_u:
            res.failures.append(f"{n_unrev} entries are 'unreviewed'; the ceiling is {ceiling_u}. The unreviewed "
                                f"list only shrinks: fix the compose file, or Juniper decides the entry.")
        elif n_unrev < ceiling_u:
            res.notes.append(f"unreviewed_ceiling.count is {ceiling_u} but only {n_unrev} entries are unreviewed. "
                             f"Lower the count to {n_unrev} (the ratchet moving the right way).")
        if isinstance(base_registry, Mapping):
            base_u = (base_registry.get("unreviewed_ceiling") or {}).get("count")
            if isinstance(base_u, int) and ceiling_u > base_u:
                res.failures.append(f"unreviewed_ceiling raised {base_u} -> {ceiling_u}. It only goes down.")

    # Rule 5: new entries must be decided.
    if isinstance(base_registry, Mapping):
        base_services = base_registry.get("services") or {}
        for key, entries in sorted(services.items()):
            if not isinstance(entries, Mapping):
                continue
            for reason, entry in sorted(entries.items()):
                entry = entry if isinstance(entry, Mapping) else {}
                old = (base_services.get(key) or {}).get(reason)
                res_new = _compare(f"{key} [{reason}]", entry, old)
                res.failures += res_new[0]
                res.new_decided += res_new[1]
        base_cws = base_registry.get("claude_with_socket") or {}
        for key, entry in sorted(cws.items()):
            entry = entry if isinstance(entry, Mapping) else {}
            f, d = _compare(f"claude_with_socket {key}", entry, base_cws.get(key))
            res.failures += f
            res.new_decided += d
        base_ceiling = base_registry.get("superuser_dsn_ceiling") or {}
        base_count = base_ceiling.get("count")
        if isinstance(count, int) and isinstance(base_count, int) and count > base_count:
            if (str(ceiling.get("decided_on") or "") <= str(base_ceiling.get("decided_on") or "")
                    or str(ceiling.get("ref") or "") == str(base_ceiling.get("ref") or "")):
                res.failures.append(f"superuser_dsn_ceiling raised {base_count} -> {count} without a new decision: "
                                    f"a raise needs a new ref and a later decided_on (Juniper decides).")
            else:
                res.new_decided.append(f"superuser_dsn_ceiling raised {base_count} -> {count} ({_who(ceiling)}): "
                                       f"{ceiling.get('why')}")
    return res


def count_unreviewed(registry: Mapping[str, Any]) -> int:
    n = 0
    for entries in (registry.get("services") or {}).values():
        if isinstance(entries, Mapping):
            n += sum(1 for e in entries.values() if isinstance(e, Mapping) and e.get("status") == "unreviewed")
    n += sum(1 for e in (registry.get("claude_with_socket") or {}).values()
             if isinstance(e, Mapping) and e.get("status") == "unreviewed")
    return n


def _compare(label: str, entry: Mapping[str, Any], old: Any) -> tuple[list[str], list[str]]:
    fails: list[str] = []
    decided: list[str] = []
    if old is None:
        if entry.get("status") != "decided":
            fails.append(f"{label}: NEW entry with status {entry.get('status')!r}. New code cannot be "
                         f"'unreviewed'. {FIX}")
        else:
            decided.append(f"{label} [new, {_who(entry)}]: {entry.get('why')}")
        return fails, decided
    old = old if isinstance(old, Mapping) else {}
    if old.get("status") == "decided" and entry.get("status") != "decided":
        fails.append(f"{label}: was 'decided' at the merge base; it cannot go back to 'unreviewed'")
    elif old.get("status") != "decided" and entry.get("status") == "decided":
        decided.append(f"{label} [now decided, {_who(entry)}]: {entry.get('why')}")
    return fails, decided


# --- report ----------------------------------------------------------------------------------

def render_markdown(registry: Mapping[str, Any], found: list[ServiceReach]) -> str:
    services = registry.get("services") or {}
    lines = ["| Service | Reason | Status | Why |", "|---|---|---|---|"]
    for s in found:
        if s.error:
            lines.append(f"| {s.key} | (cannot judge) | FAIL | {s.error} |")
        for reason in s.reasons:
            entry = (services.get(s.key) or {}).get(reason) or {}
            why = str(entry.get("why") or "").replace("|", "/").replace("\n", " ").strip()
            lines.append(f"| {s.key} | {reason} | {entry.get('status', 'UNREGISTERED')} | {why} |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--require-base", action="store_true")
    ap.add_argument("--report", action="store_true", help="print the census as Markdown and exit 0")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    root = args.root.resolve()

    reg_path = root / REGISTRY
    if not reg_path.is_file():
        print(f"check_host_reach: FAIL {REGISTRY} missing", file=sys.stderr)
        return 1
    registry = load_registry_text(reg_path.read_text(encoding="utf-8"))
    found = census(root)

    if args.report:
        if args.json:
            print(json.dumps([s.__dict__ for s in found if s.reasons or s.error], indent=2))
        else:
            print(render_markdown(registry, found), end="")
        return 0

    finder = SpawnFinder(root)
    spawns = {s.key: finder.service(s.service_dir) for s in found
              if any(r.startswith(SOCKET_PREFIX) for r in s.reasons)}
    dsn_files = superuser_dsn_files(root)
    merge_base = merge_base_of(root, args.base)
    base_registry, base_note = load_base_registry(root, merge_base, args.base)
    base_dsn = base_superuser_dsn_files(root, merge_base) if merge_base else None
    res = evaluate(registry, found, spawns, dsn_files, base_registry=base_registry, base_dsn_files=base_dsn,
                   root=root)
    vec_path = root / VECTORS
    if not vec_path.is_file():
        res.failures.append(f"{VECTORS} missing: the door rule is unpinned")
    else:
        base_vec_text = _git(root, "show", f"{merge_base}:{VECTORS}") if merge_base else None
        if base_vec_text is None:
            base_vec_text = _git(root, "show", f"{args.base}:{VECTORS}")
        base_names = ({str(v.get("name")) for v in load_vectors_text(base_vec_text)}
                      if base_vec_text is not None else None)
        res.failures += vector_problems(root, load_vectors_text(vec_path.read_text(encoding="utf-8")), base_names)
    if base_registry == SEEDING:
        res.notes.append(base_note)
    elif base_registry is None:
        msg = f"cannot check new entries: {base_note}"
        (res.failures if args.require_base else res.notes).append(msg)

    if args.json:
        print(json.dumps({"failures": res.failures, "new_decided": res.new_decided, "notes": res.notes,
                          "base": base_note}, indent=2))
    else:
        for n in res.notes:
            print(f"note: {n}")
        if res.new_decided:
            print("New 'decided' entries (a reviewer reads each one):")
            for d in res.new_decided:
                print(f"  - {d}")
        if res.failures:
            print(f"check_host_reach: FAIL ({len(res.failures)})")
            for f in res.failures:
                print(f"  - {f}")
        else:
            reaching = sum(1 for s in found if s.reasons)
            print(f"check_host_reach: ok ({len(found)} compose services, {reaching} reach the host, all registered; "
                  f"{len(dsn_files)} superuser DSN files; {base_note})")
    return 1 if res.failures else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Postgres table-writer gate (D1 patch 1): every table in the mesh database has a named writer service.

Why (2026-12-09): thirty-odd services connect to the one mesh database (conjourney on orion-athena-sql-db)
as the Postgres superuser. D1 gives each writing service its own limited role (orion_<short>) that may write
only its own tables. That needs a list of which service writes which table, kept true as code changes. This
gate makes the list a file you can read, and a CI failure when a new table appears without a writer.
Patch 1 is the list and the gate only: no role, no GRANT, no DSN change.

The registry is config/integration/postgres_table_writers.yaml (its header explains the shape).

Rules (each one fails the gate):

  1. coverage: a CREATE TABLE in services/orion-sql-db/manual_migration_*.sql whose
     ORION-MIGRATION-REQUIRED-BY names a service (not "none") has a primary writer in the registry, or an
     operator_writes entry, or an unattributed entry;
  2. sql-writer models: every __tablename__ in services/orion-sql-writer/app/models/*.py is written by
     orion-sql-writer in the registry (as the primary writer or a shared writer);
  3. stale: each table entry's ref is a file that still exists and still names the table (or names the
     entry's evidence_token); a table that no migration, model or ref names any more is stale. Delete it;
  4. service exists: every services key (and every shared writer) is a directory services/orion-*;
  5. role name: a writer's role is orion_<short> (orion- stripped, - -> _), unless role_exception is
     {status: decided, why, ref, decided_by, decided_on}. A read-only service has no role and no tables;
  6. one primary writer per table: a table is never the primary of two services, never both a primary and
     unattributed or operator_writes, and a primary is never also its own shared writer;
  7. ratchet: an unattributed entry that is NEW since the merge base with origin/main fails. Attribute the
     table (or drop it); the unattributed list only shrinks;
  8. census: every tracked .env_example that holds postgresql://postgres: belongs to a registry service (or
     to operator_superuser_env), each service's superuser_dsn flag matches its .env_example, and each
     dsn_env_keys entry is named in that service's .env_example or docker-compose file.

Not checked: the live database (CI has none). The seed used live pg_stat_user_tables and pg_stat_statements;
re-check live before patch 2 writes a GRANT. Privileges in the registry are seed-time evidence, not grants.

Run from the repo root:

    python3 scripts/check_postgres_table_writers.py                 # gate
    python3 scripts/check_postgres_table_writers.py --require-base  # CI: no merge base is a failure
    python3 scripts/check_postgres_table_writers.py --report        # the inventory and its gaps, as Markdown
    python3 scripts/check_postgres_table_writers.py --json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orion.sql_migration_drift import parse_required_by  # noqa: E402

REGISTRY = "config/integration/postgres_table_writers.yaml"
MIGRATIONS_DIR = "services/orion-sql-db"
MIGRATION_GLOB = "manual_migration_*.sql"
MODELS_DIR = "services/orion-sql-writer/app/models"
SQL_WRITER = "orion-sql-writer"
PRIVILEGES = ("SELECT", "INSERT", "UPDATE", "DELETE", "TRUNCATE")
SERVICE_KEY_RE = re.compile(r"^orion-[a-z0-9][a-z0-9-]*$")
TABLE_NAME_RE = re.compile(r"^[a-z_][a-z0-9_]*\.[a-z_][a-z0-9_]*$")
SUPERUSER_DSN_RE = re.compile(r"postgres(ql)?(\+[A-Za-z0-9_]+)?://postgres:")
DECIDED_FIELDS = ("why", "ref", "decided_by", "decided_on")
FIX = "Fix: edit " + REGISTRY + " (its header explains the shape)."

_IDENT = r'(?:"?[A-Za-z_][A-Za-z0-9_]*"?\.)?"?[A-Za-z_][A-Za-z0-9_]*"?'
CREATE_TABLE_RE = re.compile(r"(?i)\bCREATE\s+(?:UNLOGGED\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(" + _IDENT + ")")
TABLENAME_RE = re.compile(r"__tablename__\s*=\s*[\"']([^\"']+)[\"']")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)


def qualify(name: str) -> str:
    """public.<name> for a bare name; quotes dropped; lower case."""
    n = name.replace('"', "").strip().lower()
    return n if "." in n else "public." + n


def bare(table: str) -> str:
    return table.rsplit(".", 1)[-1]


def service_short(service: str) -> str:
    return re.sub(r"^orion-", "", service).replace("-", "_")


def expected_role(service: str) -> str:
    return "orion_" + service_short(service)


def _strip_sql_comments(text: str) -> str:
    text = _BLOCK_COMMENT.sub(" ", text)
    return "\n".join(line.split("--", 1)[0] for line in text.splitlines())


# --- what the repo says ----------------------------------------------------------------------

@dataclass
class MigrationTable:
    file: str
    services: tuple[str, ...]


def migration_tables(root: Path) -> dict[str, list[MigrationTable]]:
    """table -> the migration files that CREATE it, with each file's REQUIRED-BY services."""
    out: dict[str, list[MigrationTable]] = {}
    for path in sorted((root / MIGRATIONS_DIR).glob(MIGRATION_GLOB)):
        text = path.read_text(encoding="utf-8", errors="replace")
        rb = parse_required_by(text)
        services = tuple(rb.services) if rb else ()
        rel = path.relative_to(root).as_posix()
        for m in CREATE_TABLE_RE.finditer(_strip_sql_comments(text)):
            out.setdefault(qualify(m.group(1)), []).append(MigrationTable(rel, services))
    return out


def model_tables(root: Path) -> dict[str, str]:
    """table -> the sql-writer model file that names it (__tablename__)."""
    out: dict[str, str] = {}
    for path in sorted((root / MODELS_DIR).glob("*.py")):
        for m in TABLENAME_RE.finditer(path.read_text(encoding="utf-8", errors="replace")):
            out.setdefault(qualify(m.group(1)), path.relative_to(root).as_posix())
    return out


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


# --- registry --------------------------------------------------------------------------------

SEEDING = "seeding"


def load_registry_text(text: str) -> dict[str, Any]:
    data = yaml.safe_load(text) or {}
    for key, empty in (("services", {}), ("operator_writes", []), ("operator_superuser_env", []),
                       ("unattributed", [])):
        if data.get(key) is None:
            data[key] = empty
    return data


def merge_base_of(root: Path, base_ref: str) -> str:
    return (_git(root, "merge-base", "HEAD", base_ref) or "").strip()


def load_base_registry(root: Path, merge_base: str, base_ref: str) -> tuple[Optional[Any], str]:
    if not merge_base:
        return None, f"no merge base with {base_ref}"
    if _git(root, "cat-file", "-e", f"{merge_base}:{REGISTRY}") is None:
        if _git(root, "cat-file", "-e", f"{merge_base}^{{commit}}") is None:
            return None, f"cannot read merge base {merge_base[:10]}"
        tip = _git(root, "show", f"{base_ref}:{REGISTRY}")
        if tip is not None:
            return load_registry_text(tip), (f"{REGISTRY} is missing at merge base {merge_base[:10]} but exists "
                                             f"on {base_ref}; compared with {base_ref}")
        return SEEDING, f"{REGISTRY} is new on this branch (seeding); new-unattributed rule skipped"
    text = _git(root, "show", f"{merge_base}:{REGISTRY}")
    if text is None:
        return None, f"cannot read {REGISTRY} at merge base {merge_base[:10]}"
    return load_registry_text(text), f"merge base {merge_base[:10]}"


@dataclass
class Index:
    primary: dict[str, str] = field(default_factory=dict)            # table -> service
    shared: dict[str, list[str]] = field(default_factory=dict)       # table -> shared writer services
    unattributed: dict[str, dict] = field(default_factory=dict)
    operator: dict[str, dict] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


def index_registry(reg: dict[str, Any]) -> Index:
    ix = Index()
    services = reg.get("services") or {}
    if not isinstance(services, dict):
        ix.problems.append("services: must be a mapping of service directory -> entry")
        services = {}
    for svc, entry in services.items():
        for t in (entry or {}).get("tables") or []:
            name = str((t or {}).get("name", ""))
            if name in ix.primary:
                ix.problems.append(f"{name}: primary writer of both {ix.primary[name]} and {svc} (rule 6). "
                                   "One is the primary; list the other under shared_writers with a ref.")
            else:
                ix.primary[name] = svc
            for sw in (t or {}).get("shared_writers") or []:
                ix.shared.setdefault(name, []).append(str((sw or {}).get("service", "")))
    for key, target in (("unattributed", ix.unattributed), ("operator_writes", ix.operator)):
        for e in reg.get(key) or []:
            name = str((e or {}).get("table", ""))
            if name in target:
                ix.problems.append(f"{key}: {name} is listed twice")
            target[name] = e or {}
    return ix


# --- evaluation ------------------------------------------------------------------------------

@dataclass
class Result:
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class _Files:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._cache: dict[str, Optional[str]] = {}

    def text(self, rel: str) -> Optional[str]:
        if rel not in self._cache:
            p = self.root / rel
            try:
                self._cache[rel] = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else None
            except OSError:
                self._cache[rel] = None
        return self._cache[rel]


def _check_ref(files: _Files, where: str, table: str, entry: dict, failures: list[str]) -> None:
    ref = str(entry.get("ref") or "")
    if not ref:
        failures.append(f"{where}: no ref (a file that writes {table})")
        return
    text = files.text(ref)
    if text is None:
        failures.append(f"{where}: ref {ref} does not exist (rule 3: stale; the writer moved or is gone)")
        return
    token = str(entry.get("evidence_token") or "")
    needle = token or bare(table)
    if not re.search(r"(?<![A-Za-z0-9_])" + re.escape(needle) + r"(?![A-Za-z0-9_])", text):
        what = f"evidence_token {token!r}" if token else f"the table name {bare(table)!r}"
        failures.append(f"{where}: ref {ref} no longer names {what} (rule 3: stale)")


def _check_privileges(where: str, entry: dict, failures: list[str]) -> None:
    privs = entry.get("privileges")
    if not isinstance(privs, list) or not privs:
        failures.append(f"{where}: privileges must be a non-empty list of {', '.join(PRIVILEGES)}")
        return
    bad = [p for p in privs if p not in PRIVILEGES]
    if bad:
        failures.append(f"{where}: unknown privilege(s) {bad}; allowed: {', '.join(PRIVILEGES)}")


def _service_dir_ok(root: Path, svc: str) -> bool:
    return bool(SERVICE_KEY_RE.match(svc)) and (root / "services" / svc).is_dir()


def _decided(entry: Any) -> bool:
    return (isinstance(entry, dict) and entry.get("status") == "decided"
            and all(str(entry.get(k) or "").strip() for k in DECIDED_FIELDS))


def evaluate(reg: dict[str, Any], root: Path, *, base_registry: Any = SEEDING,
             dsn_files: Optional[list[str]] = None) -> Result:
    res = Result()
    fails = res.failures
    files = _Files(root)
    migs = migration_tables(root)
    models = model_tables(root)
    ix = index_registry(reg)
    fails += ix.problems
    services = reg.get("services") or {}

    # rules 4, 5, 6 and per-table checks
    for svc, entry in services.items():
        entry = entry or {}
        if not _service_dir_ok(root, svc):
            fails.append(f"services.{svc}: no directory services/{svc} (rule 4). Registry keys are service "
                         "directory names (orion-...).")
        writer = entry.get("writer")
        if writer is True:
            role = entry.get("role")
            want = expected_role(svc)
            if role != want and not _decided(entry.get("role_exception")):
                fails.append(f"services.{svc}: role {role!r} is not {want!r} (rule 5). Use {want}, or add "
                             "role_exception {status: decided, why, ref, decided_by, decided_on}.")
        elif writer is False:
            if entry.get("role"):
                fails.append(f"services.{svc}: a read-only service has no writer role (rule 5)")
            if entry.get("tables"):
                fails.append(f"services.{svc}: writer: false but lists tables; a writer says writer: true")
        else:
            fails.append(f"services.{svc}: writer must be true or false")
        for t in entry.get("tables") or []:
            t = t or {}
            name = str(t.get("name", ""))
            where = f"services.{svc}.tables[{name or '?'}]"
            if not TABLE_NAME_RE.match(name):
                fails.append(f"{where}: name must be schema-qualified lower case (public.<table>)")
            _check_privileges(where, t, fails)
            _check_ref(files, where, name, t, fails)
            if name in ix.unattributed:
                fails.append(f"{where}: also listed as unattributed (rule 6); delete the unattributed entry")
            if name in ix.operator:
                fails.append(f"{where}: also listed under operator_writes (rule 6)")
            seen: set[str] = set()
            for sw in t.get("shared_writers") or []:
                sw = sw or {}
                other = str(sw.get("service", ""))
                swhere = f"{where}.shared_writers[{other or '?'}]"
                if other == svc:
                    fails.append(f"{swhere}: the primary writer is not also its own shared writer (rule 6)")
                if other in seen:
                    fails.append(f"{swhere}: listed twice")
                seen.add(other)
                if not _service_dir_ok(root, other):
                    fails.append(f"{swhere}: no directory services/{other} (rule 4)")
                elif other not in services:
                    fails.append(f"{swhere}: {other} has no services entry; add it (writer: true)")
                elif (services.get(other) or {}).get("writer") is not True:
                    fails.append(f"{swhere}: {other} writes this table, so its entry says writer: true")
                _check_privileges(swhere, sw, fails)
                _check_ref(files, swhere, name, sw, fails)

    for name, e in ix.operator.items():
        where = f"operator_writes[{name}]"
        if not TABLE_NAME_RE.match(name):
            fails.append(f"{where}: name must be schema-qualified lower case")
        if not str(e.get("why") or "").strip():
            fails.append(f"{where}: no why")
        _check_ref(files, where, name, e, fails)
        if name in ix.unattributed:
            fails.append(f"{where}: also listed as unattributed (rule 6)")
    for name, e in ix.unattributed.items():
        where = f"unattributed[{name}]"
        if not TABLE_NAME_RE.match(name):
            fails.append(f"{where}: name must be schema-qualified lower case")
        if not str(e.get("evidence") or "").strip():
            fails.append(f"{where}: no evidence (say what was searched and what the live DB showed)")

    # rule 1: coverage of migration tables that a service needs
    covered = set(ix.primary) | set(ix.unattributed) | set(ix.operator)
    for table, rows in sorted(migs.items()):
        needed = sorted({s for r in rows for s in r.services})
        if needed and table not in covered:
            files_ = ", ".join(sorted({r.file for r in rows}))
            fails.append(f"{table}: created by {files_} (REQUIRED-BY {', '.join(needed)}) but has no writer in "
                         f"{REGISTRY} (rule 1). Add it to the writing service's tables, or to operator_writes. "
                         + FIX)

    # rule 2: sql-writer models
    for table, model in sorted(models.items()):
        writers = ({ix.primary.get(table)} | set(ix.shared.get(table, []))) - {None}
        if SQL_WRITER not in writers:
            fails.append(f"{table}: sql-writer model {model} names it, but {SQL_WRITER} is not its writer in "
                         f"{REGISTRY} (rule 2). " + FIX)

    # rule 7: ratchet on unattributed
    if isinstance(base_registry, dict):
        base_un = {str((e or {}).get("table", "")) for e in base_registry.get("unattributed") or []}
        for name in sorted(set(ix.unattributed) - base_un):
            fails.append(f"unattributed[{name}]: NEW since the merge base (rule 7). The unattributed list only "
                         "shrinks: name the table's writer service (or operator_writes), or drop the table.")

    # rule 8: superuser census + dsn keys
    if dsn_files is None:
        dsn_files = superuser_dsn_files(root)
    operator_paths = {str((e or {}).get("path", "")) for e in reg.get("operator_superuser_env") or []}
    for e in reg.get("operator_superuser_env") or []:
        if not str((e or {}).get("reason") or "").strip():
            fails.append(f"operator_superuser_env[{(e or {}).get('path')}]: no reason")
    su_services: set[str] = set()
    for rel in dsn_files:
        parts = rel.split("/")
        if len(parts) == 3 and parts[0] == "services" and parts[2] == ".env_example":
            su_services.add(parts[1])
            if parts[1] not in services:
                fails.append(f"{rel}: holds a postgresql://postgres: DSN but services.{parts[1]} is not in "
                             f"{REGISTRY} (rule 8). Classify it: writer (with tables) or read_only.")
        elif rel not in operator_paths:
            fails.append(f"{rel}: holds a postgresql://postgres: DSN and is neither a service .env_example nor "
                         "in operator_superuser_env (rule 8)")
    for svc, entry in services.items():
        entry = entry or {}
        flag = entry.get("superuser_dsn")
        actual = svc in su_services
        if flag is not None and bool(flag) != actual:
            fails.append(f"services.{svc}: superuser_dsn is {flag} but services/{svc}/.env_example "
                         f"{'holds' if actual else 'does not hold'} postgresql://postgres: (rule 8)")
        keys = entry.get("dsn_env_keys")
        if not isinstance(keys, list):
            fails.append(f"services.{svc}: dsn_env_keys must be a list (may be empty)")
            continue
        sdir = root / "services" / svc
        texts = [files.text(p.relative_to(root).as_posix()) or "" for p in
                 [sdir / ".env_example", *sorted(sdir.glob("docker-compose*.yml"))] if p.is_file()]
        blob = "\n".join(texts)
        for k in keys:
            if not re.search(r"(?<![A-Z0-9_])" + re.escape(str(k)) + r"(?![A-Z0-9_])", blob):
                fails.append(f"services.{svc}: dsn_env_keys {k} is not in its .env_example or compose file "
                             "(rule 8)")
    return res


# --- report ----------------------------------------------------------------------------------

def render_markdown(reg: dict[str, Any], root: Path) -> str:
    migs = migration_tables(root)
    models = model_tables(root)
    ix = index_registry(reg)
    services = reg.get("services") or {}
    writers = {s: e for s, e in services.items() if (e or {}).get("writer") is True}
    readers = {s: e for s, e in services.items() if (e or {}).get("writer") is False}
    lines = ["# Postgres table writers", ""]
    lines.append(f"- tables with a primary writer: {len(ix.primary)}")
    lines.append(f"- tables with shared writers: {len(ix.shared)}")
    lines.append(f"- writer services: {len(writers)}; read-only services: {len(readers)}")
    lines.append(f"- operator-only tables: {len(ix.operator)}; unattributed tables: {len(ix.unattributed)}")
    su = [s for s, e in services.items() if (e or {}).get("superuser_dsn")]
    root_env = [s for s, e in services.items() if (e or {}).get("dsn_from_root_env")]
    lines.append(f"- superuser DSN in .env_example: {len(su)} services; superuser via root .env: {len(root_env)}")
    lines += ["", "## Services", "", "| service | class | tables (primary) | shared in | superuser | dsn keys |",
              "| --- | --- | --- | --- | --- | --- |"]
    shared_in: dict[str, int] = {}
    for t, ss in ix.shared.items():
        for s in ss:
            shared_in[s] = shared_in.get(s, 0) + 1
    for s in sorted(services):
        e = services[s] or {}
        cls = "writer" if e.get("writer") else "read_only"
        sup = "env_example" if e.get("superuser_dsn") else ("root .env" if e.get("dsn_from_root_env") else "-")
        lines.append(f"| {s} | {cls} | {len(e.get('tables') or [])} | {shared_in.get(s, 0)} | {sup} | "
                     f"{', '.join(e.get('dsn_env_keys') or []) or '-'} |")
    lines += ["", "## Shared tables (more than one writer)", ""]
    for t in sorted(ix.shared):
        lines.append(f"- {t}: primary {ix.primary.get(t)}; also {', '.join(sorted(ix.shared[t]))}")
    lines += ["", "## Operator-only writes", ""]
    for t, e in sorted(ix.operator.items()):
        lines.append(f"- {t}: {e.get('ref')} ({e.get('why')})")
    lines += ["", "## Unattributed", ""]
    for t, e in sorted(ix.unattributed.items()):
        lines.append(f"- {t}: {e.get('evidence')}")
    gaps_models = [t for t in sorted(models) if SQL_WRITER not in
                   ({ix.primary.get(t)} | set(ix.shared.get(t, [])))]
    lines += ["", "## Gaps", "", f"- sql-writer models with no {SQL_WRITER} writer entry: "
              + (", ".join(gaps_models) or "none")]
    covered = set(ix.primary) | set(ix.unattributed) | set(ix.operator)
    need = [t for t, rows in sorted(migs.items()) if any(r.services for r in rows) and t not in covered]
    lines.append("- migration tables a service needs, with no writer entry: " + (", ".join(need) or "none"))
    none_only = [t for t, rows in sorted(migs.items()) if not any(r.services for r in rows) and t not in covered]
    lines.append(f"- migration tables marked REQUIRED-BY none / no header, not in the registry "
                 f"(informational): {len(none_only)}" + (": " + ", ".join(none_only) if none_only else ""))
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--require-base", action="store_true")
    ap.add_argument("--report", action="store_true", help="print the inventory and its gaps as Markdown, exit 0")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    root = args.root.resolve()

    reg_path = root / REGISTRY
    if not reg_path.is_file():
        print(f"check_postgres_table_writers: FAIL {REGISTRY} missing", file=sys.stderr)
        return 1
    reg = load_registry_text(reg_path.read_text(encoding="utf-8"))

    if args.report:
        print(render_markdown(reg, root), end="")
        return 0

    merge_base = merge_base_of(root, args.base)
    base_registry, base_note = load_base_registry(root, merge_base, args.base)
    res = evaluate(reg, root, base_registry=base_registry)
    if base_registry == SEEDING:
        res.notes.append(base_note)
    elif base_registry is None:
        msg = f"cannot check new unattributed entries: {base_note}"
        (res.failures if args.require_base else res.notes).append(msg)

    if args.json:
        print(json.dumps({"failures": res.failures, "notes": res.notes, "base": base_note}, indent=2))
    else:
        for n in res.notes:
            print(f"note: {n}")
        if res.failures:
            print(f"check_postgres_table_writers: FAIL ({len(res.failures)})")
            for f in res.failures:
                print(f"  - {f}")
        else:
            ix = index_registry(reg)
            print(f"check_postgres_table_writers: ok ({len(ix.primary)} tables with a writer, "
                  f"{len(ix.shared)} shared, {len(ix.unattributed)} unattributed, "
                  f"{len(reg.get('services') or {})} services; {base_note})")
    return 1 if res.failures else 0


if __name__ == "__main__":
    sys.exit(main())

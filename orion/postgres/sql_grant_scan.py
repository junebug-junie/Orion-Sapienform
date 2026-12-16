"""What a service's SQL needs, against what its Postgres role is granted.

A limited role is refused a table the registry forgot. The live drift check compares the registry to the
database. It does not read the code. This does, and it fails before a deploy instead of after one.

Scope: string literals in services/<service>/app, and in the orion/ code that app can reach (code_reach.py).
A string counts as SQL when it has SELECT, INSERT, DELETE, WITH, or UPDATE ... SET. Known names are the
tables in the registry and the public views that scripts/sql and services/orion-sql-db create.

Not seen: a table name built only by an f-string placeholder, the second table of "FROM a, b", and SQL that
SQLAlchemy writes from a model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from orion.postgres.code_reach import CodeReach, Reached

_PREFIX = set("fFrRbBuU")
_SKIP_NAMES = frozenset({
    "unnest", "jsonb_array_elements", "jsonb_each", "jsonb_each_text",
    "json_array_elements", "json_each", "json_each_text", "generate_series",
    "lateral", "only", "rows", "values", "select", "where", "set", "table",
})
_SQLISH = re.compile(r"(?is)\b(select|insert|delete|with)\b|\bupdate\s+[a-z_][a-z0-9_]*\s+set\b")
_INTRO = re.compile(
    r"(?i)\b(from|join|into|update|delete\s+from)\s+(?:only\s+)?"
    r"(?:(public|gpu_pool)\.)?([a-z_][a-z0-9_]*)"
)
_CTE = re.compile(r"(?i)\b([a-z_][a-z0-9_]*)\s+as\s*\(")
_BRACE = re.compile(r"\{[^{}]*\}")
_VERB_PRIVILEGE = {"from": "SELECT", "join": "SELECT", "into": "INSERT", "update": "UPDATE", "delete": "DELETE"}
_CREATE_VIEW = re.compile(
    r"(?im)^\s*create\s+(?:or\s+replace\s+)?(?:materialized\s+)?view\s+(?:if\s+not\s+exists\s+)?"
    r"(?:(\w+)\.)?(\w+)"
)


def _quote_at(code: str, i: int) -> tuple[int, str] | None:
    j = i
    while j < len(code) and code[j] in _PREFIX:
        j += 1
    if code.startswith('"""', j) or code.startswith("'''", j):
        return j, code[j:j + 3]
    if j < len(code) and code[j] in "\"'":
        return j, code[j]
    return None


def sql_blobs(code: str) -> list[str]:
    """SQL-looking string literals. Adjacent literals are one statement."""
    blobs: list[str] = []
    pending: list[str] = []
    i, n = 0, len(code)

    def flush() -> None:
        if pending:
            blobs.append("".join(pending))
            pending.clear()

    while i < n:
        if pending:
            j = i
            while j < n and code[j] in " \t\r\n":
                j += 1
            if _quote_at(code, j):
                i = j
            else:
                flush()
                continue
        if code[i] == "#":
            nl = code.find("\n", i)
            i = n if nl < 0 else nl + 1
            continue
        found = _quote_at(code, i)
        if not found:
            i += 1
            continue
        qpos, quote = found
        start = qpos + len(quote)
        end = code.find(quote, start)
        if end < 0:
            flush()
            break
        body = _BRACE.sub(" ", code[start:end])
        pending.append(body)
        i = end + len(quote)
    flush()
    return [b for b in blobs if _SQLISH.search(b)]


def _registry_tables(reg: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for entry in (reg.get("services") or {}).values():
        for table in (entry or {}).get("tables") or []:
            names.add(str(table.get("name") or ""))
    for key in ("unattributed", "operator_writes"):
        for entry in reg.get(key) or []:
            names.add(str((entry or {}).get("table") or ""))
    names.discard("")
    return names


def _qualify(schema: str | None, name: str, known: set[str]) -> str | None:
    if schema:
        qual = f"{schema}.{name}"
        return qual if qual in known else None
    public = f"public.{name}"
    if public in known:
        return public
    gpu = f"gpu_pool.{name}"
    if gpu in known:
        return gpu
    return None


# To the next semicolon, not a fixed character window. A 31-column upsert is
# longer than 900 characters between the table name and DO UPDATE.
_UPSERT_UPDATE = re.compile(
    r"(?is)\binsert\s+into\s+(?:only\s+)?(?:(?:public|gpu_pool)\.)?([a-z_][a-z0-9_]*)\b"
    r"[^;]*?\bon\s+conflict\b[^;]*?\bdo\s+update\b"
)
_FOR_UPDATE = re.compile(
    r"(?is)\bfrom\s+(?:only\s+)?(?:(?:public|gpu_pool)\.)?([a-z_][a-z0-9_]*)\b"
    r"[^;]*?\bfor\s+update\b"
)


def _needs_update(blob: str, name: str) -> bool:
    """True when this statement updates that table, including an upsert and SELECT FOR UPDATE."""
    low = name.lower()
    for match in _UPSERT_UPDATE.finditer(blob):
        if match.group(1).lower() == low:
            return True
    for match in _FOR_UPDATE.finditer(blob):
        if match.group(1).lower() == low:
            return True
    return False


def public_views(repo: Path) -> set[str]:
    """Views the repo's SQL files create in schema public. The registry lists tables only."""
    names: set[str] = set()
    for folder in (repo / "scripts" / "sql", repo / "services" / "orion-sql-db"):
        for path in sorted(folder.glob("*.sql")) if folder.is_dir() else []:
            for schema, name in _CREATE_VIEW.findall(path.read_text(encoding="utf-8", errors="replace")):
                if (schema or "public").lower() == "public":
                    names.add(f"public.{name.lower()}")
    return names


def statement_needs(blob: str, known: set[str]) -> set[tuple[str, str]]:
    """(table, privilege) pairs Postgres asks for when this string runs."""
    needs: set[tuple[str, str]] = set()
    ctes = {name.lower() for name in _CTE.findall(blob)}
    for kind, schema, name in _INTRO.findall(blob):
        if name.lower() in ctes or name.lower() in _SKIP_NAMES:
            continue
        table = _qualify(schema.lower() or None, name.lower(), known)
        if table is None:
            continue
        verb = kind.lower().split()[0]
        needs.add((table, _VERB_PRIVILEGE[verb]))
        # To return a row, match a conflict column, or filter on a column, the role must also read the table.
        reads_back = r"\breturning\b|\bon\s+conflict\s*\(" if verb == "into" else r"\breturning\b|\bwhere\b"
        if verb in ("into", "update", "delete") and re.search(f"(?i){reads_back}", blob):
            needs.add((table, "SELECT"))
        if _needs_update(blob, name):
            needs.add((table, "UPDATE"))
    return needs


@dataclass(frozen=True)
class Need:
    table: str
    privilege: str
    at: str
    via: tuple[str, ...] = ()

    def line(self) -> str:
        path = f" (reached from {self.via[-1]})" if self.via else ""
        return f"{self.at}: needs {self.privilege} on {self.table}{path}"


def service_needs(repo: Path, reg: dict[str, Any], reached: Iterable[Reached]) -> list[Need]:
    known = _registry_tables(reg) | public_views(repo)
    return [
        Need(table, privilege, one.at, one.via)
        for one in reached
        for table, privilege in sorted({pair for blob in sql_blobs(one.code) for pair in statement_needs(blob, known)})
    ]


def grant_problems(repo: Path, reg: dict[str, Any], service: str, reach: CodeReach | None = None) -> list[str]:
    """Every need the registry does not grant, and every exception in the registry that no longer applies.

    Two registry keys say a need is fine without a grant:
      reads_as_orion_readonly  tables the service reads only after SET LOCAL ROLE orion_readonly. SELECT only.
      scan_exempt              {table, at, why}: the walk reaches the SQL at that definition, and the service does
                               not run it as its own role. It is tied to one definition, so the same table needed
                               anywhere else still fails.
    """
    from orion.postgres.role_sql import grants_for

    entry = (reg.get("services") or {}).get(service) or {}
    granted = {(t.lower(), p.upper()) for t, privs in grants_for(reg, service).items() for p in privs}
    borrowed = {str(t).lower() for t in entry.get("reads_as_orion_readonly") or []}
    exempt = {(str(e["table"]).lower(), str(e["at"])): e for e in entry.get("scan_exempt") or []}
    reached = (reach or CodeReach(repo)).service(service)

    problems: list[str] = []
    used_borrowed: set[str] = set()
    used_exempt: set[tuple[str, str]] = set()
    for need in service_needs(repo, reg, reached):
        if (need.table, need.privilege) in granted:
            continue
        if need.privilege == "SELECT" and need.table in borrowed:
            used_borrowed.add(need.table)
        elif (need.table, need.at) in exempt:
            used_exempt.add((need.table, need.at))
        else:
            problems.append(need.line())
    problems += [f"reads_as_orion_readonly lists {t}, and no code needs it" for t in borrowed - used_borrowed]
    problems += [f"scan_exempt lists {t} at {at}, and that code does not need it" for t, at in set(exempt) - used_exempt]
    for (table, at), one in exempt.items():
        if not str(one.get("why") or "").strip():
            problems.append(f"scan_exempt {table} at {at} gives no reason")
    return sorted(problems)

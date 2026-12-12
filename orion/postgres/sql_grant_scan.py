"""Tables named by SQL strings in a service's app, against that role's grants.

A limited role is denied a table the registry forgot. The live drift check
compares the registry to the database. It does not read the app. This does.

Scope: string literals in ``services/<service>/app``. A name built only by
an f-string placeholder is not visible. Comments are skipped. A string counts
as SQL when it has SELECT, INSERT, DELETE, WITH, or UPDATE ... SET.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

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
_WRITE = frozenset({"INSERT", "UPDATE", "DELETE", "TRUNCATE"})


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


def grants_for_service(reg: dict[str, Any], service: str) -> tuple[set[str], set[str]]:
    """(tables the role may write, tables the role may read). Read includes writes."""
    entry = (reg.get("services") or {}).get(service) or {}
    write: set[str] = set()
    read: set[str] = set()
    for table in entry.get("tables") or []:
        name = str(table.get("name") or "")
        privs = set(table.get("privileges") or [])
        if privs & _WRITE:
            write.add(name)
        read.add(name)
    read.update(str(n) for n in (entry.get("reads") or []))
    for other, other_entry in (reg.get("services") or {}).items():
        if other == service:
            continue
        for table in (other_entry or {}).get("tables") or []:
            for shared in table.get("shared_writers") or []:
                if shared.get("service") != service:
                    continue
                name = str(table.get("name") or "")
                privs = set(shared.get("privileges") or [])
                if privs & _WRITE:
                    write.add(name)
                read.add(name)
    read.discard("")
    write.discard("")
    return write, read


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


def missing_app_grants(repo: Path, reg: dict[str, Any], service: str) -> list[str]:
    """Lines naming a registry table the role cannot read, or cannot write when the SQL writes.

    An insert that also updates the existing row needs UPDATE. INSERT alone is not enough.
    Postgres checks the privilege before it notices the conflict.
    """
    from orion.postgres.role_sql import grants_for

    known = _registry_tables(reg)
    write, read = grants_for_service(reg, service)
    privs = {name.lower(): {p.upper() for p in got} for name, got in grants_for(reg, service).items()}
    app = repo / "services" / service / "app"
    missing: set[str] = set()
    if not app.is_dir():
        return []
    for path in sorted(app.rglob("*.py")):
        try:
            code = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = path.relative_to(repo).as_posix()
        for blob in sql_blobs(code):
            ctes = {n.lower() for n in _CTE.findall(blob)}
            for kind, schema, name in _INTRO.findall(blob):
                if name.lower() in ctes or name.lower() in _SKIP_NAMES:
                    continue
                qual = _qualify(schema.lower() if schema else None, name, known)
                if qual is None:
                    continue
                verb = kind.lower().split()[0]
                if verb in ("into", "update", "delete"):
                    if qual not in write:
                        missing.add(f"{rel}: writes {qual} ({verb})")
                    elif verb == "update" and "UPDATE" not in privs.get(qual, ()):
                        missing.add(f"{rel}: updates {qual} without UPDATE")
                    elif verb == "into" and _needs_update(blob, name) and "UPDATE" not in privs.get(qual, ()):
                        missing.add(f"{rel}: upserts {qual} without UPDATE")
                elif qual not in read:
                    missing.add(f"{rel}: reads {qual}")
                elif _needs_update(blob, name) and "UPDATE" not in privs.get(qual, ()):
                    missing.add(f"{rel}: locks {qual} without UPDATE")
    return sorted(missing)

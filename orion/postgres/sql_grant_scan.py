"""What a service's SQL needs, against what its Postgres role is granted.

A limited role is refused a table the registry forgot. The live drift check compares the registry to the
database. It does not read the code. This does, and it fails before a deploy instead of after one.

Scope: string literals in services/<service>/app, and in the orion/ code that app can reach (code_reach.py).
A string counts as SQL when it has SELECT, INSERT, DELETE, WITH, TRUNCATE, or UPDATE ... SET, or is a piece of a
query: FROM or JOIN in capitals before a name. Known names are the
tables in the registry and the public views that scripts/sql and services/orion-sql-db create.

Not seen: a table name or a schema that only a placeholder holds, SQL that SQLAlchemy writes from a model, COPY,
LOCK TABLE, MERGE, CREATE and ALTER, a row lock on the tables inside a subquery in FROM, a table after a subquery and
a comma, a row lock added to a query that is held under a name (QUERY + " FOR UPDATE"), the read that ON CONFLICT ON
CONSTRAINT needs, and a table read inside a WITH query of the same name.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

from orion.postgres.code_reach import CodeReach, Reached

_SQLISH = re.compile(r"(?is)\b(select|insert|delete|with|truncate)\b|\bupdate\b.*?\bset\b")
_PIECE = re.compile(r'\b(?:FROM|JOIN)\s+"?[a-z_]')
_TABLE = r'(?:only\s+)?(?:"?(public|gpu_pool)"?\s*\.\s*)?"?\b([a-z_][a-z0-9_]*)\b"?'
_INTRO = re.compile(
    rf"(?i)\b(from|join|using|insert\s+into|update|truncate(?:\s+table)?|delete\s+from)\b\s*{_TABLE}")
#: The next table in "FROM a x, b y", from the end of the one before it.
_NEXT = re.compile(rf"(?i)(?:\s+(?:as\s+)?[a-z_][a-z0-9_]*)?\s*,\s*{_TABLE}")
_CTE = re.compile(
    r"(?i)\b([a-z_][a-z0-9_]*)\s*(?:\([^()]*\))?\s*\bas\s*(?:(?:not\s+)?materialized\s*)?\(")
_BRACE = re.compile(r"\{[^{}]*\}")
_VERB_PRIVILEGE = {"from": "SELECT", "join": "SELECT", "using": "SELECT", "insert": "INSERT", "update": "UPDATE",
                   "truncate": "TRUNCATE", "delete": "DELETE"}
_LOCK = re.compile(r"(?i)\bfor\s+(?:no\s+key\s+update|update|key\s+share|share)\b(?:\s+of\s+([\w\s,]+))?")
# To the next semicolon, not a fixed character window. A 31-column upsert is
# longer than 900 characters between the table name and DO UPDATE.
_UPSERT_UPDATE = re.compile(rf"(?is)\binsert\s+into\s*{_TABLE}[^;]*?\bon\s+conflict\b[^;]*?\bdo\s+update\b")
_CREATE_VIEW = re.compile(
    r"(?im)^\s*create\s+(?:or\s+replace\s+)?(?:materialized\s+)?view\s+(?:if\s+not\s+exists\s+)?"
    r"(?:(\w+)\.)?(\w+)"
)


def _text(node: ast.AST) -> str | None:
    """The text of a string expression. A placeholder, or a part that is not a literal, reads as a space."""
    if isinstance(node, ast.Constant):
        return _BRACE.sub(" ", node.value) if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else " " for v in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _text(node.left), _text(node.right)
        return None if left is None and right is None else (left or " ") + (right or " ")
    return None


def sql_blobs(nodes: Iterable[ast.AST]) -> list[str]:
    """SQL-looking strings in this code. Adjacent literals and "a" + "b" are one statement. Docstrings are not SQL."""
    blobs: list[str] = []
    queue = list(nodes)
    while queue:
        node = queue.pop()
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        text = _text(node)
        if text is None:
            queue += ast.iter_child_nodes(node)
            continue
        if _SQLISH.search(text) or _PIECE.search(text):
            blobs.append(text)
        # A literal inside a placeholder, or in a part of "a" + b(...), is a string of its own.
        queue += [v for v in ast.walk(node) if isinstance(v, ast.FormattedValue)]
        while isinstance(node, ast.BinOp):
            queue += [side for side in (node.left, node.right) if _text(side) is None]
            node = node.left
    return blobs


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


def public_views(repo: Path) -> set[str]:
    """Views the repo's SQL files create in schema public. The registry lists tables only."""
    names: set[str] = set()
    for folder in (repo / "scripts" / "sql", repo / "services" / "orion-sql-db"):
        for path in sorted(folder.glob("*.sql")) if folder.is_dir() else []:
            for schema, name in _CREATE_VIEW.findall(path.read_text(encoding="utf-8", errors="replace")):
                if (schema or "public").lower() == "public":
                    names.add(f"public.{name.lower()}")
    return names


def _tables(text: str) -> Iterator[tuple[str, str, str, int]]:
    """(verb, schema, name, where the name ends) for each table a FROM, JOIN, INTO, UPDATE ... names."""
    for match in _INTRO.finditer(text):
        verb = match.group(1).lower().split()[0]
        yield verb, (match.group(2) or "").lower(), match.group(3).lower(), match.end()
        if verb not in ("from", "using", "truncate"):
            continue
        after = _NEXT.match(text, match.end())
        while after:
            yield verb, (after.group(1) or "").lower(), after.group(2).lower(), after.end()
            after = _NEXT.match(text, after.end())


def _same_level(text: str, end: int) -> str:
    """What comes before `end` in the same query: back to its opening parenthesis, with nested ones left out."""
    out: list[str] = []
    depth = 0
    for char in reversed(text[:end]):
        if char == ")":
            depth += 1
        elif char == "(":
            if depth == 0:
                break
            depth -= 1
        elif depth == 0:
            if char == ";":
                break
            out.append(char)
    return "".join(reversed(out))


def _locked(blob: str) -> set[tuple[str, str]]:
    """(schema, name) of each table a SELECT ... FOR UPDATE, or a weaker row lock, holds. Each needs UPDATE."""
    found: set[tuple[str, str]] = set()
    for lock in _LOCK.finditer(blob):
        query = _same_level(blob, lock.start())
        only = set(re.findall(r"\w+", (lock.group(1) or "").lower()))
        for verb, schema, name, end in _tables(query):
            alias = re.match(r"(?i)\s+(?:as\s+)?(\w+)", query[end:])
            if verb in ("from", "join") and (not only or name in only or (alias and alias.group(1).lower() in only)):
                found.add((schema, name))
    return found


def statement_needs(blob: str, known: set[str]) -> set[tuple[str, str]]:
    """(table, privilege) pairs Postgres asks for when this string runs."""
    needs: set[tuple[str, str]] = set()
    ctes = {name.lower() for name in _CTE.findall(blob)}

    def add(schema: str, name: str, *privileges: str) -> None:
        table = None if not schema and name in ctes else _qualify(schema or None, name, known)
        if table is not None:
            needs.update((table, privilege) for privilege in privileges)

    for verb, schema, name, _end in _tables(blob):
        add(schema, name, _VERB_PRIVILEGE[verb])
        # To return a row, match a conflict column, or filter on a column, the role must also read the table.
        reads_back = r"\breturning\b|\bon\s+conflict\s*\(" if verb == "insert" else r"\breturning\b|\bwhere\b"
        if verb in ("insert", "update", "delete") and re.search(f"(?i){reads_back}", blob):
            add(schema, name, "SELECT")
    for schema, name in _UPSERT_UPDATE.findall(blob):
        add(schema.lower(), name.lower(), "UPDATE")
    for schema, name in _locked(blob):
        add(schema, name, "UPDATE")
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
        for table, privilege in sorted({pair for blob in sql_blobs(one.nodes) for pair in statement_needs(blob, known)})
    ]


def grant_problems(repo: Path, reg: dict[str, Any], service: str, reach: CodeReach | None = None) -> list[str]:
    """Every need the registry does not grant, and every exception in the registry that no longer applies.

    Two registry keys say a need is fine without a grant. Each is tied to the definition that has the SQL (file:name,
    or the file for app/ code), so the same table needed anywhere else still fails:
      reads_as_orion_readonly  {at, tables}: it reads them only after SET LOCAL ROLE orion_readonly.
      scan_exempt              {table, at, why}: the walk reaches the SQL there, and the service does not run it
                               as its own role.
    Both excuse a SELECT and never a write.
    """
    from orion.postgres.role_sql import grants_for

    entry = (reg.get("services") or {}).get(service) or {}
    granted = {(t.lower(), p.upper()) for t, privs in grants_for(reg, service).items() for p in privs}
    borrowed = {(str(t).lower(), str(e["at"])) for e in entry.get("reads_as_orion_readonly") or [] for t in e["tables"]}
    exempt = {(str(e["table"]).lower(), str(e["at"])): e for e in entry.get("scan_exempt") or []}
    reached = (reach or CodeReach(repo)).service(service)

    problems: list[str] = []
    used_borrowed: set[tuple[str, str]] = set()
    used_exempt: set[tuple[str, str]] = set()
    for need in service_needs(repo, reg, reached):
        if (need.table, need.privilege) in granted:
            continue
        if need.privilege == "SELECT" and (need.table, need.at) in borrowed:
            used_borrowed.add((need.table, need.at))
        elif need.privilege == "SELECT" and (need.table, need.at) in exempt:
            used_exempt.add((need.table, need.at))
        else:
            problems.append(need.line())
    problems += [f"reads_as_orion_readonly lists {t} at {at}, and that code does not need it"
                 for t, at in borrowed - used_borrowed]
    problems += [f"scan_exempt lists {t} at {at}, and that code does not need it" for t, at in set(exempt) - used_exempt]
    for (table, at), one in exempt.items():
        if not str(one.get("why") or "").strip():
            problems.append(f"scan_exempt {table} at {at} gives no reason")
    return sorted(problems)

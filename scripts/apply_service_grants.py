#!/usr/bin/env python3
"""Give each service's database login the rights the merged registry lists and the live login lacks.

Why: the deploy gate (scripts/check_service_role_ready.py) refuses a service whose login misses one
right. The pull applied migrations by itself but not grants, so a pull request that added a table to
a service ended in a failed pull and a psql command. Juniper decided on 2026-12-23: a merge is the yes
for a service's grants. It is never a yes for Orion's own read login, orion_readonly.

  python3 scripts/apply_service_grants.py --services "orion-hub orion-mind"   # what the pull runs
  python3 scripts/apply_service_grants.py --services "..." --dry-run          # say it, change nothing
  python3 scripts/apply_service_grants.py --readonly-report                   # orion_readonly files not live yet

WHAT IT GRANTS: only what missing_items() finds, the same list the gate refuses on:
  SELECT, INSERT, UPDATE, DELETE on a table or view; UPDATE on the named columns when the registry limits it
  to them (update_columns); USAGE on a schema; USAGE and SELECT on the sequence
  behind a serial column. Only in schemas public, orion_scope and gpu_pool. It never runs the role file.

WHAT IT LEAVES FOR A PERSON (named, with the reason; the gate still refuses the service):
  any other right (TRUNCATE), membership in a role, a table or schema that is not there, a login that
  does not exist or is switched off, a login that is superuser, may create roles or bypasses row
  security, a login that another role is a member of, because the grant would widen that role too, and a
  login that owns a view or a SECURITY DEFINER function. Those use the owner's rights, so the grant could
  widen orion_readonly through them, also by way of another view.
  orion_readonly and postgres are never granted to, whatever the registry says.

WHERE IT RUNS: where the migration step runs (apply_post_pull_migrations.checkout_problem and
container_running): the clean primary main checkout in sync with origin/main, on the host with the
database. One transaction per service, lock_timeout 10s. Then the live login is read again: a right
counts as granted only when the database says so. When that second read fails, the log line says UNVERIFIED.
A problem with one service never stops the next.

The last stdout line is the verdict the rebuild script logs:
  ok ... | applied ... | failed reason=... | skipped reason=...
Details go to stderr. Each grant is one line in ~/.orion/applied_grants.log. It never fails the pull.

ENV
    ORION_POST_PULL_SERVICE_GRANTS=0     kill switch (default on)
    ORION_APPLIED_GRANTS_LOG             log path (default ~/.orion/applied_grants.log)
    ORION_MIGRATION_APPLY_PSQL, ORION_PG_*  as in scripts/apply_post_pull_migrations.py
"""
from __future__ import annotations

import argparse
import os
import re
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import yaml  # noqa: E402

import apply_post_pull_migrations as migrate  # noqa: E402
from apply_orion_readonly_grant import _sql_body  # noqa: E402
from check_service_role_ready import Missing, missing_items, open_connection, role_can_login  # noqa: E402
from orion.postgres.role_ready import role_sql_files  # noqa: E402

KILL_SWITCH = "ORION_POST_PULL_SERVICE_GRANTS"
REGISTRY = Path("config") / "integration" / "postgres_table_writers.yaml"
NEVER = frozenset({"orion_readonly", "postgres", "public"})
ROLE = re.compile(r"^orion_[a-z0-9_]+$")
RELATION = re.compile(r"^(public|orion_scope|gpu_pool)\.[a-z_][a-z0-9_]*$")
COLUMN = re.compile(r"^[a-z_][a-z0-9_]*$")
SCHEMAS = frozenset({"public", "orion_scope", "gpu_pool"})
TABLE_PRIVILEGES = frozenset({"SELECT", "INSERT", "UPDATE", "DELETE"})

_ROLE_SQL = """
SELECT r.rolcanlogin, r.rolsuper, r.rolcreaterole, r.rolbypassrls,
       ARRAY(SELECT m.rolname::text FROM pg_auth_members a JOIN pg_roles m ON m.oid = a.member
             WHERE a.roleid = r.oid ORDER BY 1)
FROM pg_roles r WHERE r.rolname = %s
"""
# What this login owns that lends its rights to whoever uses it. Who that is cannot be read safely: a view of
# postgres may read this one and be open to orion_readonly. A security_invoker view lends nothing.
_LENDS_SQL = """
SELECT 'view ' || c.oid::regclass::text FROM pg_class c JOIN pg_roles o ON o.oid = c.relowner
WHERE o.rolname = %s AND c.relkind IN ('v', 'm')
  AND NOT coalesce(c.reloptions && ARRAY['security_invoker=true', 'security_invoker=on', 'security_invoker=1'], false)
UNION ALL
SELECT 'function ' || p.oid::regprocedure::text FROM pg_proc p JOIN pg_roles o ON o.oid = p.proowner
WHERE o.rolname = %s AND p.prosecdef
ORDER BY 1
"""


def say(line: str) -> None:
    print(f"service grants: {line}", file=sys.stderr, flush=True)


def role_problem(conn, role: str) -> str:
    """Why this login may not be granted to by the pull ("" = it may)."""
    if role in NEVER or not ROLE.match(role):
        return f"{role or 'no login'} is never granted to by a pull"
    with conn.cursor() as cur:
        cur.execute(_ROLE_SQL, (role,))
        row = cur.fetchone()
        cur.execute(_LENDS_SQL, (role, role))
        lends = [str(r[0]) for r in cur.fetchall()]
    if row is None:
        return f"{role} does not exist"
    can_login, superuser, createrole, bypass, members = row
    if not can_login:
        return f"{role} is switched off (NOLOGIN)"
    if superuser or createrole or bypass:
        return f"{role} is superuser, may create roles, or bypasses row security"
    if members:
        return f"a grant to {role} would also widen {', '.join(members)}"
    if lends:
        return f"a grant to {role} could also widen orion_readonly, through the {', '.join(lends[:3])} it owns"
    return ""


def grant_statement(item: Missing, role: str) -> tuple[str, str]:
    """(GRANT statement, "") or ("", why a person has to do it)."""
    if role in NEVER or not ROLE.match(role):
        return "", f"{role} is never granted to by a pull"
    if item.kind == "member":
        return "", "membership in another role is a person's decision"
    if not item.present:
        return "", f"the {item.kind} is not in the database"
    if item.kind == "schema":
        return (f"GRANT USAGE ON SCHEMA {item.name} TO {role};", "") if item.name in SCHEMAS else (
            "", "not a schema a pull may grant on")
    if not RELATION.match(item.name):
        return "", "not a name a pull may grant on"
    if item.kind == "sequence":
        return f"GRANT USAGE, SELECT ON SEQUENCE {item.name} TO {role};", ""
    if item.kind == "column" and item.privilege == "UPDATE" and COLUMN.match(item.column):
        return f'GRANT UPDATE ("{item.column}") ON {item.name} TO {role};', ""
    if item.kind == "table" and item.privilege in TABLE_PRIVILEGES:
        return f"GRANT {item.privilege} ON {item.name} TO {role};", ""
    return "", f"{item.privilege} is not a right a pull may grant"


def _said(exc: Exception) -> str:
    return " ".join(str(exc).split())[:300] or type(exc).__name__


def log_path(env=os.environ) -> Path:
    return Path(env.get("ORION_APPLIED_GRANTS_LOG") or Path.home() / ".orion" / "applied_grants.log")


def run(services: list[str], *, repo: Path = REPO_ROOT, env=os.environ, connect_fn=None, dry_run: bool = False) -> str:
    """Apply what is missing. Returns the verdict line."""
    connect_fn = connect_fn or open_connection
    if env.get(KILL_SWITCH, "1").strip().lower() in ("0", "false", "no", "off"):
        return f"skipped reason=disabled ({KILL_SWITCH}=0)"
    reg = yaml.safe_load((repo / REGISTRY).read_text(encoding="utf-8")) or {}
    todo: list[tuple[str, str]] = []
    for service in dict.fromkeys(services):
        role = str(((reg.get("services") or {}).get(service) or {}).get("current_role") or "")
        # The gate checks only services with a role file. orion-harness-governor logs in as orion_readonly.
        if role and role not in NEVER and role_sql_files(repo, role):
            todo.append((service, role))
    if not todo:
        return "ok services=0"
    if not dry_run:
        why = migrate.checkout_problem(repo, env)
        if why:
            say(f"nothing granted: {why}")
            return "failed reason=not_the_synchronized_main_checkout"
        ok, why = migrate.container_running(env)
        if not ok:
            say(f"nothing granted: {why}")
            return "failed reason=no_database_on_this_host"

    left: list[str] = []
    failed: list[str] = []
    granted: dict[str, int] = {}
    unverified: list[str] = []
    checked = 0
    for service, role in todo:
        try:
            conn = connect_fn()
            try:
                if role_can_login(conn, role) is None:  # Postgres raises when asked what a missing role holds
                    left.append(service)
                    say(f"{service}: every right is left for a person: {role} does not exist")
                    continue
                items, n = missing_items(conn, reg, service, role)
                problem = role_problem(conn, role) if items else ""
            finally:
                conn.close()
        except Exception as exc:  # noqa: BLE001 -- the other services still get theirs
            failed.append(service)
            say(f"{service}: could not read what {role} holds: {_said(exc)}")
            continue
        checked += n
        if not items:
            continue
        statements: list[tuple[Missing, str]] = []
        for item in items:
            sql, why = ("", problem) if problem else grant_statement(item, role)
            if sql:
                statements.append((item, sql))
            else:
                left.append(service)
                say(f"{service}: {item} is left for a person: {why}")
        if not statements:
            continue
        if dry_run:
            for _item, sql in statements:
                say(f"{service}: would run {sql}")
            continue
        text = "\n".join(sql for _item, sql in statements) + "\n"
        ok, said = migrate.apply_one(migrate.Item(rel=service, name=service, text=text), migrate.psql_prefix(env), env)
        still: set[Missing] | None = set(items)
        if ok:
            try:
                conn = connect_fn()
                try:
                    still = set(missing_items(conn, reg, service, role)[0])
                finally:
                    conn.close()
            except Exception as exc:  # noqa: BLE001 -- psql said yes: the rights are live, so they must be logged
                still = None
                unverified.append(service)
                say(f"{service}: psql granted these, but the login could not be read again: {_said(exc)}")
        else:
            say(f"{service}: the grants failed, and none of them was kept: {' '.join(said.split())[:400]}")
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        sha = migrate._git(repo, "rev-parse", "--short", "HEAD") or "?"
        for item, sql in statements:
            verdict = "UNVERIFIED" if still is None else "FAILED" if item in still else "GRANTED"
            if verdict == "UNVERIFIED":
                say(f"{service}: UNVERIFIED {item} to {role}")
            elif verdict == "GRANTED":
                granted[service] = granted.get(service, 0) + 1
                say(f"{service}: granted {item} to {role}")
            else:
                failed.append(service)
                if ok:
                    say(f"{service}: psql ran, but {role} still lacks {item}")
            migrate.write_log(log_path(env), f"{stamp} {verdict} {service} head={sha} "
                                             f"host={socket.gethostname()} {sql}")
    extra = ""
    if granted or unverified:  # to= is who may be built again now; the gate asks the database itself
        extra += f" granted={sum(granted.values())} to={','.join([*granted, *unverified])}"
    if unverified:
        extra += f" unverified={','.join(unverified)}"
    if left:
        extra += f" for_a_person={','.join(dict.fromkeys(left))}"
    if failed:
        return f"failed reason=grant_failed services={','.join(dict.fromkeys(failed))}{extra}"
    if unverified:
        return f"failed reason=could_not_verify{extra}"
    if left:
        return f"failed reason=needs_a_person{extra}"
    return f"{'applied' if granted else 'ok'} services={len(todo)} checked={checked}{extra}"


# ---- orion_readonly: Orion's own read login. Reported, never granted.

_NAME = r'(?:"[^"]+"|[A-Za-z_][\w$]*)'
_GRANT_READONLY = re.compile(
    rf"^GRANT SELECT ?(?:\((?P<cols>[^)]*)\) ?)?ON (?:TABLE )?(?P<rels>{_NAME}(?:\.{_NAME})?(?: ?, ?{_NAME}(?:\.{_NAME})?)*) "
    r"TO (?P<to>.+)$", re.I)
_REVOKE_READONLY = re.compile(r"^REVOKE (?P<privs>.+?) ON (?:TABLE )?(?P<rels>.+?) FROM (?P<who>.+?)(?: CASCADE| RESTRICT)?$", re.I)
_PRIVILEGE = re.compile(r"(SELECT|ALL(?: PRIVILEGES)?)\b ?(?:\((?P<cols>[^)]*)\))?", re.I)
_ALL_IN_SCHEMA = re.compile(r"^ALL TABLES IN SCHEMA (?P<schemas>.+)$", re.I)
# A name written without a schema may be a table in public or its orion_scope view, which hides columns on purpose.
# Orion reads through whichever comes first in the login's search_path, so holding either one counts.
_READONLY_HELD_SQL = """
SELECT w.rel, w.col, to_regclass(w.rel) IS NOT NULL AND CASE WHEN w.col = ''
         THEN has_table_privilege('orion_readonly', to_regclass(w.rel)::oid, 'SELECT')
         ELSE coalesce((SELECT has_column_privilege('orion_readonly', a.attrelid, a.attnum, 'SELECT') FROM pg_attribute a
                        WHERE a.attrelid = to_regclass(w.rel) AND a.attname = w.col AND NOT a.attisdropped), false) END
FROM unnest(%s::text[], %s::text[]) AS w(rel, col)
"""


def _names(text: str) -> list[str]:
    return [x.strip().replace('"', "") for x in text.split(",") if x.strip()]


def _bare_in_grants(text: str) -> set[str]:
    """public.x for each x a GRANT to orion_readonly names without a schema."""
    out: set[str] = set()
    for part in _sql_body(text).split(";"):
        g = _GRANT_READONLY.match(" ".join(part.split()))
        if g and "orion_readonly" in _names(g["to"]):
            out |= {f"public.{n}" for n in _names(g["rels"]) if "." not in n}
    return out


def _relations(text: str) -> list[str]:
    return [n if "." in n else f"public.{n}" for n in _names(text)]


def readonly_expected(files: list[tuple[str, str]]) -> dict[tuple[str, str], str]:
    """(relation, column or "") -> the file that grants it to orion_readonly, replayed in the order given.
    A later REVOKE takes the grant back, so a closed table is not reported as waiting."""
    want: dict[tuple[str, str], str] = {}
    for rel, text in files:
        for part in _sql_body(text).split(";"):
            st = " ".join(part.split())
            g = _GRANT_READONLY.match(st)
            if g and "orion_readonly" in _names(g["to"]):
                for table in _relations(g["rels"]):
                    for col in _names(g["cols"]) if g["cols"] else [""]:
                        want[(table, col)] = rel
                continue
            r = _REVOKE_READONLY.match(st)
            p = _PRIVILEGE.search(r["privs"]) if r else None  # REVOKE INSERT takes no read away
            if not p or "orion_readonly" not in _names(r["who"]) or r["privs"].upper().startswith("GRANT OPTION FOR"):
                continue
            everywhere = _ALL_IN_SCHEMA.match(r["rels"])
            schemas = set(_names(everywhere["schemas"])) if everywhere else set()
            gone = set() if everywhere else set(_relations(r["rels"]))
            cols = set(_names(p["cols"])) if p["cols"] else None  # one column's REVOKE leaves the others
            want = {(table, col): f for (table, col), f in want.items()
                    if not ((table in gone or table.split(".")[0] in schemas) and (cols is None or col in cols))}
    return want


def readonly_waiting(repo: Path, conn) -> dict[str, list[str]]:
    """Grant files on main that are not live: file -> what is missing. All of them, however old: one that
    dropped off this list would stay closed with nobody told (Orion's review of PR #5864)."""
    added = migrate._git(repo, "log", "--first-parent", "--diff-merges=first-parent", "--diff-filter=A",
                         "--name-only", "--format=", "HEAD", "--", "scripts/sql")
    if added is None:
        raise RuntimeError("git log failed")
    rels = sorted({ln for ln in added.splitlines() if ln.endswith(".sql") and (repo / ln).is_file()})
    texts = {rel: (repo / rel).read_text(encoding="utf-8", errors="replace") for rel in rels}
    want = readonly_expected(list(texts.items()))
    if not want:
        return {}
    bare = {rel: _bare_in_grants(text) for rel, text in texts.items()}
    view = {(t, c): (f"orion_scope.{t.split('.', 1)[1]}", c) for (t, c), rel in want.items() if t in bare[rel]}
    ask = [*want, *view.values()]
    with conn.cursor() as cur:
        cur.execute(_READONLY_HELD_SQL, ([k[0] for k in ask], [k[1] for k in ask]))
        live = {(table, col): held for table, col, held in cur.fetchall()}
    waiting: dict[str, list[str]] = {}
    for table, col in want:
        if not live.get((table, col)) and not live.get(view.get((table, col))):
            waiting.setdefault(want[(table, col)], []).append(f"{table}.{col}" if col else table)
    return waiting


def readonly_report(repo: Path = REPO_ROOT, connect_fn=None) -> list[str]:
    conn = (connect_fn or open_connection)()
    try:
        waiting = readonly_waiting(repo, conn)
    finally:
        conn.close()
    if not waiting:
        return []
    lines = ["Orion's own read access: merged, not live yet. The pull does not apply these. A coding session may, after the checks in .agents/wiki/access.md."]
    for rel, missing in sorted(waiting.items()):
        shown = ", ".join(missing[:3]) + (f" and {len(missing) - 3} more" if len(missing) > 3 else "")
        lines += [f"  {shown}", f"    python3 scripts/apply_orion_readonly_grant.py {rel}"]
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--services", default="", help="space-separated services/ directory names")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--readonly-report", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.readonly_report:
            if not migrate.container_running(os.environ)[0]:
                return 0  # not the host with the database (circe)
            for line in readonly_report():
                print(line)
            return 0
        print(run(args.services.split(), dry_run=args.dry_run))
    except Exception as exc:  # noqa: BLE001 -- the gate still refuses; say why here
        say(f"stopped: {' '.join(str(exc).split()) or type(exc).__name__}")
        if not args.readonly_report:
            print(f"failed reason={type(exc).__name__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

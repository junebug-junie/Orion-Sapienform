#!/usr/bin/env python3
"""Issue #4040: are the orion_readonly grants and orion_scope views in scripts/sql live?

WHAT THIS IS
    A privilege census. It replays every ``scripts/sql/*.sql`` grant file into an
    expectation and grades that expectation against the live database, using the same
    functions Postgres itself uses. A grant file is a promise; this is the only thing
    that checks the promise was kept.

    The parser is NOT here. It reuses ``readonly_expected()`` from
    scripts/apply_service_grants.py (merged by PR #5969), which already handles
    comma-separated targets, column lists, ALL PRIVILEGES, ALL TABLES IN SCHEMA,
    dollar-quoted bodies and nested comments. Juniper's review of the first version of
    this file (PR #6000, 2026-12-27) caught that my own regexes silently dropped
    grant/revoke statements -- Juniper counted 17, and replaying the old target regex over
    scripts/sql on 2026-12-27 misses 105 GRANT statements that name orion_readonly (comma
    lists, column lists, USAGE/EXECUTE) against the 156 it matched -- and every
    ``WITH (security_barrier = true)`` view; a second
    parser next to a good one is how those gaps were made. What is added here is the
    live grading, in both directions:

      forward    every (relation, column) a file opens is open live
                 (a public relation also counts through its orion_scope view of the
                 same name -- that is what the role's search_path reads first; a column
                 the live table does not have at all is ``grant_column_absent`` -- the
                 grant cannot have run, the migration is what is missing -- and is never
                 reported as a shut privilege)
      reverse-1  every REVOKE a file made and no later file took back is closed live
      reverse-2  every privilege held live by orion_readonly in public/orion_scope
                 that NO file opened is a finding (a hand-run grant; this is what
                 caught five prediction/hardware/explore grants and memory_mark_void
                 open with no scripts/sql file behind them, live 2026-12-27)
      blind      every table named by orion/blind_registry.py that is held live with
                 no file opening it is a finding (blind_grant_unfiled)
      writes     orion_readonly holds INSERT/UPDATE/DELETE/TRUNCATE on nothing in
                 public or orion_scope (the 2026-12-06 project revokes included)
      defaults   every ``ALTER DEFAULT PRIVILEGES ... REVOKE ... FROM orion_readonly``
                 in the files is live in pg_default_acl (issue #4085's lock; the first
                 live run found it NOT applied -- new tables were open to the role)
      views      every orion_scope view a file creates exists, is readable, and where
                 the file names its columns, the live column list equals the file's.
                 View shape when the file does not name columns belongs to
                 scripts/check_orion_readonly_blind_live.py -- this census never claims
                 column parity from an empty list (PR #6000 review, blind-arm finding 2).
      schema     GRANT USAGE ON SCHEMA and GRANT EXECUTE ON FUNCTION are live
      path       the search_path=orion_scope, public role setting is live
      named      every reads_as_orion_readonly / scan_exempt entry in
                 config/integration/postgres_table_writers.yaml resolves (orion_scope
                 first, then public)

An opened relation that is refused live and has no covering orion_scope view is a
FAILURE unless it carries a written reason in KNOWN_CLOSED below. A reason names the
file or issue that closed it on purpose. An empty reason is refused by the test.
A live privilege with no file behind it is exempted only the same way, in UNFILED_OK.

ROLE AND CREDENTIALS (the D1 contract; PR #6000 review, sandbox finding 2)
    No new environment key, and no superuser fallback on a host that has a read door.
    Connection order: --dsn, then $ORION_MESH_EDGE_PG_DSN (the governor's documented
    orion_readonly DSN, .env_example), then $ORION_READONLY_PG_DSN, then
    $ORION_CURIOSITY_PG_DSN, then those keys in this checkout's .env or the primary
    checkout's. Only when none of those connect does it fall back to the host admin
    parameters scripts/check_service_role_ready.py open_connection uses -- that is what
    the post-pull rebuild on athena has, and the header prints connected_as=<who> so a
    census run as postgres is visible on the page. A superuser sees pg_db_role_setting
    completely; the read role cannot rule out a per-session SET, and says UNVERIFIABLE
    instead of passing quietly. Nothing is read through information_schema (it filters
    by privilege); column lists come from pg_attribute and privileges from aclexplode.

EXIT CODES (same convention as scripts/check_postgres_live_drift.py)
    0  every assertion held, or this host runs no sql-db to census
    1  assertions failed -- each one named on its own line
    2  the census could not run (no DSN, no connection, sql dir missing)

    The post-pull line uses the two verdicts scripts/check_rebuild_log.py reports on:
    ``ok`` and ``failed reason=...``. Exit 2 folds into a failed verdict on purpose -- a
    census that never connected says nothing about the grants, and a step gone quiet is
    exactly what #4236's rule was asked to catch. On a host that has no sql-db (circe) it
    is the same ``skipped reason=no_sql_db_on_this_host`` the other live steps log, which
    is in EXPECTED_SKIPS and so is not reported.

RUN
    python3 scripts/check_orion_readonly_grants_live.py            # human, on demand
    python3 scripts/check_orion_readonly_grants_live.py --machine  # one line per finding
    python3 scripts/check_orion_readonly_grants_live.py --line     # just the payload of the
                                                                    post-pull line: ok ... or
                                                                    failed kinds=... findings=N
    make check-grants-live                                         # on demand from the Makefile
The post-pull rebuild runs it after migrations with $CHECK_PY and logs one
``GRANT_CHECK ok|failed|skipped ...`` line in ~/.orion/post_pull_rebuild.log; scripts/check_rebuild_log.py
reports it at session start after two identical failures (#4303's rule). A failed census does NOT
fail a deploy: a missing read grant degrades Orion's digs, it breaks no service.
WHERE THE TESTS RUN: tests/test_orion_readonly_grants_live_pg.py points this script at a throwaway
database (BLIND_ARM_GUARD_TEST_POSTGRES_URI in CI, else a local initdb cluster) and runs on the
orion-readonly-blind-guard workflow; without that workflow's step it only runs by hand -- the step is
in the PR body because the session PAT cannot push workflow files.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = ROOT / "scripts" / "sql"
WRITERS_YAML = ROOT / "config" / "integration" / "postgres_table_writers.yaml"
READ_ROLE = "orion_readonly"

# The parser, not a copy of it (PR #6000 review, blind-arm finding 3).
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from apply_orion_readonly_grant import _sql_body  # noqa: E402  strips comments AND quoted text
from apply_service_grants import (_ALL_IN_SCHEMA, _PRIVILEGE, _REVOKE_READONLY,  # noqa: E402
                                  _names as _as_names, readonly_expected)

# Documented read DSNs only. The first version added ORION_GRANTS_LIVE_PG_DSN, a
# superuser key in no .env_example; the review refused it and it is gone.
READ_DSN_ENVS = ("ORION_MESH_EDGE_PG_DSN", "ORION_READONLY_PG_DSN", "ORION_CURIOSITY_PG_DSN")

# A relation a grant file opens and the live database keeps shut, accepted with a
# written reason. Key: relation as written in the file, lowercased, schema-qualified.
# Value: what closed it, and where that is on record. Same shape as the blind gate's
# KNOWN_OPEN (a check that is always red hides the next leak). Keep this list short
# and each line true: an entry here is the only way a merged grant can stay unapplied
# without the check exiting 1, and the test refuses an empty reason.
KNOWN_CLOSED: dict[str, str] = {}

# A privilege held live by orion_readonly that no scripts/sql file opened, accepted
# with a written reason (same rule as KNOWN_CLOSED: a reason or no exemption). The only
# entry today is the one measured live 2026-12-27 with no grant statement anywhere in
# the repo: pg_stat_statements is readable, but every other role's query text renders
# '<insufficient privilege>' and queryid is NULL for this role (PR #4838 round 3), so it
# leaks no statement text; it was granted by hand, long ago. Juniper to confirm or revoke.
UNFILED_OK: dict[str, str] = {
    "public.pg_stat_statements": "granted to PUBLIC by the pg_stat_statements Postgres extension "
                                 "(same as PUBLIC_BY_EXTENSION in check_orion_readonly_blind_live.py); "
                                 "other roles' statements render '<insufficient privilege>' (PR #4838)",
    "public.pg_stat_statements_info": "granted to PUBLIC by the pg_stat_statements extension; no statement text",
}

# Relations the ticket's own history says are refused in public and read through
# the orion_scope view of the same name. Not exempt -- this is their normal shape;
# the covering view is checked instead.
_VIEW_COVERS = "covered by orion_scope view"

# ---------------------------------------------------------------- parsing ----

_LINE_COMMENT = re.compile(r"--[^\n]*")
# A dollar-quoted body is not a sequence of statements, and _sql_body keeps those bodies
# (they are code, not comments). This census does not replay what is inside a DO block;
# it says which files have one that names the read role, so silence here is never read
# as "nothing to check". scripts/check_orion_readonly_blind_live.py owns arm logic.
_DOLLAR_BODY = re.compile(r"\$[A-Za-z_0-9]*\$.*?\$[A-Za-z_0-9]*\$", re.S)
# (security_barrier = true) and friends sit between the view name and AS; the first
# version required AS right after the name and skipped all seven barrier views
# (PR #6000 review, blind-arm finding 1).
_VIEW_RE = re.compile(
    r"""^\s*create\s+(?:or\s+replace\s+)?(?:recursive\s+)?view\s+
        (?P<name>[a-z_][\w."]*\.[a-z_][\w."]*)\s*
        (?:\((?P<cols>[^)]*)\))?\s*
        (?:with\s*\([^)]*\)\s*)?as\b""",
    re.I | re.X,
)
_USAGE_RE = re.compile(r"^(?P<kind>grant|revoke)\s+usage\s+on\s+schema\s+(?P<names>.+?)\s+(?:to|from)\s+(?P<roles>.+)$", re.I)
_EXECUTE_RE = re.compile(r"^(?P<kind>grant|revoke)\s+execute\s+on\s+function\s+(?P<names>.+?)\s+(?:to|from)\s+(?P<roles>.+)$", re.I)
_SEARCH_PATH_RE = re.compile(r"alter\s+role\s+[^\s;]+\s+(?:in\s+database\s+[^\s]+\s+)?set\s+search_path", re.I)
_DEFAULT_REVOKE_RE = re.compile(
    r"^alter\s+default\s+privileges\s+(?:for\s+role\s+(?P<forrole>[a-z_][\w$]*)\s+)?in\s+schema\s+"
    r"(?P<schema>[a-z_][\w$]*)\s+revoke\s+(?P<privs>select|all(?:\s+privileges)?)\s+on\s+tables\s+from\s+(?P<who>.+)$",
    re.I)


def _strip_dollar_bodies(text: str) -> str:
    """Cut dollar-quoted bodies ($$ ... $$, $fn$ ... $fn$) after comments/strings so neither
    readonly_expected() nor revoked_pairs() nor parse_files() splits on semicolons inside a DO block."""
    return _DOLLAR_BODY.sub(" ", _sql_body(text))


def _statements(text: str) -> list[str]:
    """Statements from the file body, with comments and quoted text removed by the same
    _sql_body the apply script uses, and DO-block bodies cut before splitting so a
    semicolon inside $$ ... $$ invents no fragments (PR #6000 review, blind-arm 4)."""
    return [s.strip() for s in _strip_dollar_bodies(text).split(";") if s.strip()]


def _qualify(name: str) -> str:
    n = name.strip().strip('"').lower().replace('"', "")
    return f"public.{n}" if "." not in n else n


def _fn_names(blob: str) -> list[str]:
    out: list[str] = []
    for chunk in blob.split(","):
        base = re.split(r"\(", chunk, 1)[0]  # f(a int, b text): the arg types are not names
        if base.strip():
            out.append(_qualify(base))
    return out


def _mentions_read(roles_blob: str) -> bool:
    return any(n.lower().replace('"', "") == READ_ROLE for n in _as_names(roles_blob))


def parse_files(files: list[tuple[str, str]]) -> dict:
    """Everything the live lanes ask about beyond the grant/revoke expectation, from
    (name, text) pairs in replay order. The grant/revoke expectation itself comes from
    readonly_expected(); this adds only what that parser is not about: views, schema
    USAGE, function EXECUTE, search_path, ALTER DEFAULT PRIVILEGES, and which files hold
    an unreplayable DO block."""
    views: dict[str, dict] = {}
    schema_usage: dict[str, dict] = {}
    functions: dict[str, dict] = {}
    defaults: list[dict] = []
    unparsed: list[str] = []
    search_path = False
    for rel_name, text in files:
        for body in _DOLLAR_BODY.findall(_LINE_COMMENT.sub(" ", text)):
            if re.search(r"\b" + READ_ROLE + r"\b", body, re.I):
                unparsed.append(rel_name)
        for st in _statements(text):
            st = " ".join(st.split())
            m = _VIEW_RE.match(st)
            if m:
                v = _qualify(m.group("name"))
                cols = [c.strip().strip('"').lower() for c in (m.group("cols") or "").split(",") if c.strip()]
                views[v] = {"cols": cols, "file": rel_name}
                continue
            if _SEARCH_PATH_RE.search(st) and READ_ROLE in st.lower():
                search_path = True
            m = _USAGE_RE.match(st)
            if m and _mentions_read(m.group("roles")):
                for nm in _fn_names(m.group("names")):
                    schema_usage[nm.split(".")[-1]] = {"usage": m.group("kind").lower() == "grant",
                                                       "file": rel_name}
                continue
            m = _EXECUTE_RE.match(st)
            if m and _mentions_read(m.group("roles")):
                for nm in _fn_names(m.group("names")):
                    functions[nm] = {"execute": m.group("kind").lower() == "grant", "file": rel_name}
                continue
            m = _DEFAULT_REVOKE_RE.match(st)
            if m and _mentions_read(m.group("who")):
                defaults.append({"forrole": (m.group("forrole") or "").lower(),
                                 "schema": m.group("schema").lower(), "file": rel_name})
    return {"views": views, "schema_usage": schema_usage, "functions": functions,
            "defaults": defaults, "search_path": search_path, "unparsed": sorted(set(unparsed))}


def revoked_pairs(files: list[tuple[str, str]]) -> dict[str, dict]:
    """Relations a file REVOKEs read from the role, keyed by relation; value cols=None
    means the whole table. A later GRANT in replay order takes it back, so only what
    stays revoked is graded reverse-1. Same regexes as the parser: ALL PRIVILEGES,
    per-column revokes, ALL TABLES IN SCHEMA."""
    out: dict[str, dict] = {}
    for rel_name, text in files:
        for part in _strip_dollar_bodies(text).split(";"):
            st = " ".join(part.split())
            r = _REVOKE_READONLY.match(st)
            if not r or not _mentions_read(r["who"]):
                continue
            p = _PRIVILEGE.search(r["privs"])
            if not p or r["privs"].upper().startswith("GRANT OPTION FOR"):
                continue  # REVOKE INSERT takes no read away
            everywhere = _ALL_IN_SCHEMA.match(r["rels"])
            if everywhere:
                for sch in _as_names(everywhere["schemas"]):
                    out.setdefault(f"schema:{sch.lower()}", {"cols": None, "file": rel_name})
                continue
            cols = {c.strip().strip('"').lower() for c in _as_names(p["cols"])} if p["cols"] else None
            for rel in (_n if "." in _n else f"public.{_n}" for _n in _as_names(r["rels"])):
                rel = rel.lower()
                cur = out.setdefault(rel, {"cols": set(), "file": rel_name})
                if cols is None:
                    cur["cols"] = None
                elif cur["cols"] is not None:
                    cur["cols"] |= cols
    return out


def grant_files(sql_dir: Path = SQL_DIR) -> list[tuple[str, str]]:
    """(repo-relative name, text) for every grant file, in replay order (name sort).

    scripts/sql/ is the door: apply_orion_readonly_grant.py receipts each file there.
    services/orion-sql-db/manual_migration_*.sql also carry GRANTs to this role inside
    DO blocks -- 136 statements, and five live grants with no scripts/sql file behind
    them trace to those migrations (live 2026-12-27). They are census'd too, so reverse-2
    does not cry wolf at applied migrations; a DO block's internals stay unreplayable
    (said as a note), so for those files only the top-level statements parse."""
    out: list[tuple[str, str]] = []
    for path in sorted(sql_dir.glob("*.sql")):
        try:
            rel_name = path.relative_to(ROOT).as_posix()
        except ValueError:
            rel_name = path.name  # a test's --sql-dir lives outside the checkout
        out.append((rel_name, path.read_text(encoding="utf-8", errors="replace")))
    return out


def migration_files(root: Path = ROOT) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for path in sorted((root / "services" / "orion-sql-db").glob("manual_migration_*.sql")):
        out.append((path.relative_to(root).as_posix(), path.read_text(encoding="utf-8", errors="replace")))
    return out


# A permissive scan of EVERY grant statement naming the read role, including inside DO
# blocks (which _sql_body strips and readonly_expected therefore cannot replay). This is
# an exemption list for reverse-2 only, never an expectation: a sloppy match here means a
# hand-run grant can hide behind a migration that mentions it, which is why the finding
# text names the file it traced to.
_ANY_GRANT = re.compile(
    r"GRANT\s+(?:SELECT|ALL(?:\s+PRIVILEGES)?)\s*(?:\([^)]*\)\s*)?ON\s+(?:TABLE\s+)?"
    r"([A-Za-z_][\w$\".]*(?:\s*,\s*[A-Za-z_][\w$\".]*)*)\s+TO\s+[^;]*\borion_readonly\b",
    re.I)


def filed_anywhere(files: list[tuple[str, str]]) -> dict[str, str]:
    """relation -> the file that mentions opening it, anywhere in the text (DO blocks
    included). Used only to keep reverse-2 from crying wolf at applied migrations."""
    out: dict[str, str] = {}
    for rel_name, text in files:
        for m in _ANY_GRANT.finditer(_LINE_COMMENT.sub(" ", text)):
            for nm in m.group(1).split(","):
                out.setdefault(_qualify(nm), rel_name)
    return out


# ----------------------------------------------------------------- live ------

class CannotCheck(Exception):
    pass


def _dsn_from_env_file(path: Path, var: str) -> Optional[str]:
    rx = re.compile(r"^\s*" + var + r"\s*=\s*(.*?)\s*$")
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = rx.match(line)
            if m and m.group(1):
                return m.group(1).strip().strip("'\"")
    except OSError:
        return None
    return None


def find_dsn(root: Path = ROOT) -> list[tuple[str, str]]:
    """The documented read DSNs this checkout offers, env first, then its .env, then the
    primary checkout's (a worktree has no .env of its own). No admin key: see ROLE."""
    env_files = [root / ".env"]
    try:
        common = subprocess.run(["git", "-C", str(root), "rev-parse", "--path-format=absolute",
                                 "--git-common-dir"], check=True, capture_output=True, text=True).stdout.strip()
        if common:
            env_files.append(Path(common).parent / ".env")
    except (OSError, subprocess.CalledProcessError):
        pass
    out: list[tuple[str, str]] = []
    for var in READ_DSN_ENVS:
        val = os.environ.get(var, "").strip()
        if val and all(val != seen for seen, _ in out):
            out.append((val, var))
    for path in env_files:
        for var in READ_DSN_ENVS:
            val = _dsn_from_env_file(path, var)
            if val and all(val != seen for seen, _ in out):
                out.append((val, f"{path.parent.name}/{path.name}:{var}"))
    return out


def admin_connection() -> tuple[object, str]:
    """LAST resort: the host admin parameters every host-side check uses
    (scripts/check_service_role_ready.py open_connection). The post-pull rebuild on athena
    runs as this role because the read DSNs are not in its environment; connected_as=
    makes that visible. From inside a container the host's 127.0.0.1 is not this
    container's loopback, so a published 55432 refuses here -- said plainly rather than
    reported as a failed census."""
    try:
        from check_service_role_ready import open_connection  # noqa: E402
    except ImportError as exc:
        return None, f"admin params unavailable: {' '.join(str(exc).split())}"
    try:
        return open_connection(), "ORION_PG_*"
    except Exception as exc:  # ConnectError, plus anything psycopg2 raises
        return None, f"admin params: {' '.join(str(exc).split())}"


def connect(dsn: str):
    try:
        import psycopg2  # type: ignore
    except ImportError as exc:
        raise CannotCheck("psycopg2 is not installed in this python") from exc
    try:
        conn = psycopg2.connect(dsn, connect_timeout=8)
        conn.set_session(readonly=True, autocommit=True)
    except Exception as exc:
        raise CannotCheck(f"could not connect: {' '.join(str(exc).split())}") from exc
    return conn


def who_am_i(conn) -> str:
    try:
        with conn.cursor() as cur:
            cur.execute("select current_user")
            return str(cur.fetchone()[0])
    except Exception:
        return "unknown"


def blind_tables() -> Optional[set[str]]:
    """Bare table names orion/blind_registry.py keeps closed. None when the registry
    cannot load -- the caller must say so, never skip the lane quietly."""
    try:
        spec = importlib.util.spec_from_file_location("orion_blind_registry", ROOT / "orion" / "blind_registry.py")
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return set(mod.closed_columns())
    except Exception:  # noqa: BLE001 -- a registry that will not load is reported, not hidden
        return None


def live_state(conn, role: str = READ_ROLE) -> dict:
    """Everything the census asks about live, in six round trips. pg_attribute and
    aclexplode, never information_schema (it redacts what the asking role cannot see)."""
    with conn.cursor() as cur:
        cur.execute("select current_user, current_database()")
        who, db = cur.fetchone()
        # unnest, not setconfig::text: the array cast glues items together with commas,
        # and `search_path=orion_scope, public` already contains one. Filter to cluster-wide
        # (setdatabase = 0) and the current database so settings from other databases on
        # a shared server cannot leak into this census.
        cur.execute(
            """
            select r.rolname, s.setdatabase, unnest(coalesce(s.setconfig, '{}'))
              from pg_db_role_setting s join pg_roles r on r.oid = s.setrole
             where s.setdatabase in (0, (select oid from pg_database where datname = current_database()))
             order by s.setdatabase desc
            """
        )
        settings = [{"role": r[0], "db": int(r[1]), "item": r[2]} for r in cur.fetchall()]
        cur.execute(
            """
            select n.nspname||'.'||c.relname, c.relkind,
                   c.relacl is null,
                   coalesce((select json_agg(a.attname::text order by a.attnum)
                               from pg_attribute a
                              where a.attrelid = c.oid and a.attnum > 0 and not a.attisdropped), '[]'::json)
              from pg_class c join pg_namespace n on n.oid = c.relnamespace
             where n.nspname in ('public','orion_scope')
               and c.relkind in ('r','p','v','m','f')
            """
        )
        rels = {r[0]: {"kind": r[1], "default_acl": bool(r[2]), "cols": r[3]} for r in cur.fetchall()}
        # every privilege the role is GRANTED by name on those relations, at table level
        cur.execute(
            """
            select n.nspname||'.'||c.relname, a.privilege_type
              from pg_class c
              join pg_namespace n on n.oid = c.relnamespace
              join lateral aclexplode(c.relacl) a on true
             where n.nspname in ('public','orion_scope')
               and c.relkind in ('r','p','v','m','f')
               and a.grantee = %s::regrole
            """, (role,)
        )
        table_priv: dict[str, set[str]] = {}
        for relname, priv in cur.fetchall():
            table_priv.setdefault(relname, set()).add(priv)
        # ...and at column level (attacl is NULL when no column grant exists)
        cur.execute(
            """
            select n.nspname||'.'||c.relname, ae.attname, a.privilege_type
              from pg_class c
              join pg_namespace n on n.oid = c.relnamespace
              join pg_attribute ae on ae.attrelid = c.oid and ae.attnum > 0 and not ae.attisdropped
              join lateral aclexplode(ae.attacl) a on true
             where n.nspname in ('public','orion_scope')
               and c.relkind in ('r','p','v','m','f')
               and a.grantee = %s::regrole
            """, (role,)
        )
        col_priv: dict[tuple[str, str], set[str]] = {}
        for relname, attname, priv in cur.fetchall():
            col_priv.setdefault((relname, attname), set()).add(priv)
        # effective privileges via has_*_privilege, which also see role memberships and
        # default grants that aclexplode on pg_class alone misses (the census must grade
        # what the role can actually do, not only who it was granted by). Table level:
        cur.execute(
            """
            select n.nspname||'.'||c.relname,
                   has_table_privilege(%s, c.oid, 'SELECT'),
                   has_any_column_privilege(%s, c.oid, 'SELECT'),
                   has_table_privilege(%s, c.oid, 'INSERT'),
                   has_table_privilege(%s, c.oid, 'UPDATE'),
                   has_table_privilege(%s, c.oid, 'DELETE'),
                   has_table_privilege(%s, c.oid, 'TRUNCATE')
              from pg_class c join pg_namespace n on n.oid = c.relnamespace
             where n.nspname in ('public','orion_scope')
               and c.relkind in ('r','p','v','m','f')
            """, (role,) * 6)
        effective: dict[str, tuple[bool, bool]] = {}
        writes: dict[str, set[str]] = {}
        for rel, sel, any_c, ins, upd, dele, trunc in cur.fetchall():
            effective[rel] = (bool(sel), bool(any_c))
            held = {p for p, h in (("INSERT", ins), ("UPDATE", upd), ("DELETE", dele), ("TRUNCATE", trunc)) if h}
            if held:
                writes[rel] = held
        # effective COLUMN privileges, membership-aware, only where one could exist: a
        # column with an attacl, or any column of a relation the role holds whole.
        cur.execute(
            """
            select n.nspname||'.'||c.relname, ae.attname,
                   has_column_privilege(%s, c.oid, ae.attnum, 'SELECT'),
                   has_column_privilege(%s, c.oid, ae.attnum, 'INSERT'),
                   has_column_privilege(%s, c.oid, ae.attnum, 'UPDATE')
              from pg_class c
              join pg_namespace n on n.oid = c.relnamespace
              join pg_attribute ae on ae.attrelid = c.oid and ae.attnum > 0 and not ae.attisdropped
             where n.nspname in ('public','orion_scope')
               and c.relkind in ('r','p','v','m','f')
               and (ae.attacl is not null or has_table_privilege(%s, c.oid, 'SELECT')
                    or has_table_privilege(%s, c.oid, 'INSERT') or has_table_privilege(%s, c.oid, 'UPDATE'))
            """, (role, role, role, role, role, role))
        col_eff: dict[tuple[str, str], set[str]] = {}
        for rel, att, sel, ins, upd in cur.fetchall():
            held = {p for p, h in (("SELECT", sel), ("INSERT", ins), ("UPDATE", upd)) if h}
            if held:
                col_eff[(rel, att)] = held
        cur.execute(
            """
            select d.defaclrole::regrole::text, n.nspname, d.defaclobjtype, d.defaclacl::text
              from pg_default_acl d join pg_namespace n on n.oid = d.defaclnamespace
            """
        )
        defaults = [{"forrole": r[0], "schema": r[1], "objtype": r[2], "acl": r[3]} for r in cur.fetchall()]
        # ...and what the role would get on a NEW table in each schema, asked of Postgres
        # itself: a default grant to PUBLIC counts for it, and only an explicit empty
        # entry (orion_readonly=/postgres) takes that back. aclexplode returns no row for
        # an empty entry, so the lock is graded from the raw acl text, not exploded rows.
    return {"who": who, "db": db, "settings": settings, "rels": rels,
            "table_priv": table_priv, "col_priv": col_priv, "effective": effective,
            "writes": writes, "col_eff": col_eff, "defaults": defaults}


def apply_receipts(cur) -> Optional[dict[str, str]]:
    """grant file -> 'applied <date> by <who>' from scripts/apply_orion_readonly_grant.py's
    own ledger (PR #5881). None when the table or its rights are missing -- callers say
    "apply-receipt table unreadable", which is not the same claim as "never applied"
    (PR #6000 review 1/3, Q5; the first version's "" key was never looked up)."""
    try:
        cur.execute("select to_regclass('public.orion_read_grant_applied')::text")
        if cur.fetchone()[0] is None:
            return {}
        cur.execute("""
            select grant_file, 'applied ' || max(applied_at)::date::text || ' by ' ||
                   string_agg(distinct approved_by, ',')
              from public.orion_read_grant_applied group by grant_file
        """)
        return {r[0]: r[1] for r in cur.fetchall()}
    except Exception:
        return None


def _receipt(receipts: Optional[dict[str, str]], file: str) -> str:
    if receipts is None:
        return "apply-receipt table unreadable by this role"
    return receipts.get(file, "no apply receipt")


# ------------------------------------------------------------------ census ----

def census(want: dict[tuple[str, str], str], parsed: dict, revokes: dict[str, dict],
           live: dict, conn, role: str = READ_ROLE,
           receipts: Optional[dict[str, str]] = None,
           blind: Optional[set[str]] = None,
           anywhere: Optional[dict[str, str]] = None) -> tuple[list[str], list[str], list[str]]:
    """(failures, notes, unverifiable). A failure names the relation and the file that
    opened it, or says no file did."""
    fails: list[str] = []
    notes: list[str] = []
    unver: list[str] = []
    rels = live["rels"]
    tpriv = live["table_priv"]
    cpriv = live["col_priv"]
    eff = live["effective"]

    def whole_held(rel: str) -> bool:
        return eff.get(rel, (False, False))[0]

    def any_held(rel: str) -> bool:
        e = eff.get(rel)
        return bool(e and (e[0] or e[1]))

    def col_held(rel: str, col: str) -> bool:
        return whole_held(rel) or "SELECT" in live["col_eff"].get((rel, col), set())

    def view_of(rel: str) -> str:
        return "orion_scope." + rel.split(".")[-1]

    want_whole = {rel for (rel, col) in want if col == ""}
    want_pairs = set(want)

    # ---- forward: every (relation, column) a file opened is open live ----------
    missing_rel: dict[str, str] = {}
    missing_cols: dict[str, dict[str, str]] = {}
    absent_cols: dict[str, dict[str, str]] = {}
    for (rel, col), src in sorted(want.items()):
        view = view_of(rel)
        if col == "":
            if whole_held(rel):
                continue
            if view in rels and whole_held(view):
                notes.append(f"{_VIEW_COVERS} {rel} ({view} readable; {src})")
                continue
            if not any_held(rel) and view in rels and any_held(view):
                notes.append(f"{_VIEW_COVERS} {rel} ({view} readable by column; {src})")
                continue
        else:
            if col_held(rel, col):
                continue
            if view in rels and (whole_held(view) or "SELECT" in cpriv.get((view, col), set())):
                continue  # the search_path reads the view first; per-column cover is normal
        if rel not in rels:
            if view not in rels:
                missing_rel.setdefault(rel, src)
            continue
        if col == "":
            missing_rel.setdefault(rel, src)
        elif col not in (rels[rel].get("cols") or []):
            # The column is not in the live table at all, so no GRANT on it could have run.
            # Calling this "shut" sends Juniper to the wrong lever (a REVOKE to re-apply);
            # the lever here is the migration that adds the column.
            absent_cols.setdefault(rel, {})[col] = src
        else:
            missing_cols.setdefault(rel, {})[col] = src
    for rel, src in sorted(missing_rel.items()):
        if rel in KNOWN_CLOSED:
            if not KNOWN_CLOSED[rel]:
                fails.append(f"exemption_unexplained {rel} (listed in KNOWN_CLOSED with no written "
                             "reason; the ticket's rule is: exempt only with a reason)")
                continue
            notes.append(f"KNOWN_CLOSED {rel} ({KNOWN_CLOSED[rel]})")
            continue
        if rel not in rels and view_of(rel) in rels:
            notes.append(f"{_VIEW_COVERS} {rel} ({view_of(rel)} live, base table absent; {src})")
            continue
        fails.append(f"grant_missing {rel} (opened by {src}, {role} cannot SELECT it live; "
                     f"{_receipt(receipts, src)})")
    said = {f.split(" ", 2)[1] for f in fails}
    for rel, cols in sorted(missing_cols.items()):
        if rel in said:
            continue  # one gap, not two: the table lane already named this relation
        head = sorted(cols)[:8]
        more = f" (+{len(cols) - len(head)} more)" if len(cols) > len(head) else ""
        srcs = sorted(set(cols.values()))
        fails.append(f"grant_columns_missing {rel} ({len(cols)} column(s) shut: "
                     f"{','.join(head)}{more}; opened by {','.join(srcs)}, {role} cannot read them; "
                     f"{_receipt(receipts, srcs[0])})")
    for rel, cols in sorted(absent_cols.items()):
        if rel in said:
            continue
        head = sorted(cols)[:8]
        more = f" (+{len(cols) - len(head)} more)" if len(cols) > len(head) else ""
        srcs = sorted(set(cols.values()))
        # A named column the live table does not have: the GRANT could not have run, so the
        # lever is the migration, not a grant. Naming it "shut" would send the operator back
        # to apply_orion_readonly_grant.py for a column Postgres has never seen.
        fails.append(f"grant_column_absent {rel} ({len(cols)} column(s) absent from the live table: "
                     f"{','.join(head)}{more}; opened by {','.join(srcs)}, but no such column exists "
                     f"live -- the migration that adds it has not been applied; "
                     f"{_receipt(receipts, srcs[0])})")

    # ---- reverse-1: every REVOKE that stayed revoked is closed live ------------
    for rel, info in sorted(revokes.items()):
        if rel.startswith("schema:"):
            notes.append(f"all_in_schema_revoke {rel[len('schema:'):]} ({info['file']}; not enumerable "
                         "from a file -- reverse-2 grades what it leaves open)")
            continue
        cols = info["cols"]
        # A later GRANT in replay order took it back: it is in want, and the forward
        # lane already graded it. (This is why memory_crystallizations' Dec 6 re-grant
        # sorts after the undated scope file and wins -- filename order, Juniper's Q6.)
        if cols is None and rel in want_whole:
            continue
        if cols is not None and (rel in want_whole or all((rel, c) in want_pairs for c in cols)):
            continue
        if rel not in rels:
            continue  # nothing to hold; a missing relation is the forward lane's view lane's job
        if cols is None:
            if whole_held(rel):
                fails.append(f"revoke_not_live {rel} (closed by {info['file']}, still readable; "
                             f"{_receipt(receipts, info['file'])})")
            elif any_held(rel):
                leaked = sorted({c for (r, c) in live["col_eff"]
                                 if r == rel and "SELECT" in live["col_eff"][(r, c)]
                                 and (rel, c) not in want_pairs})[:8]
                if leaked:
                    fails.append(f"revoke_columns_not_live {rel} (whole-table REVOKE by {info['file']}; "
                                 f"column grant(s) live with no file behind them: {','.join(leaked)})")
        else:
            leaked = sorted(c for c in cols if col_held(rel, c))
            if leaked:
                fails.append(f"revoke_columns_not_live {rel} (closed by {info['file']}; "
                             f"still readable: {','.join(leaked[:8])})")

    # ---- reverse-2: a privilege live with no file behind it --------------------
    # Do NOT treat an orion_scope.<t> view grant as authorizing raw public.<t>: in the
    # forward lane the scrubbed view covers bare reads, but in the reverse lane an open
    # raw base table under a filtered view is the exact leak shape to catch (PR #6000
    # round-2 review finding 1 and Orion's review 2/3 Q7).
    def filed_whole(rel: str) -> bool:
        return rel in want_whole

    def filed_col(rel: str, col: str) -> bool:
        return (rel, col) in want_pairs or rel in want_whole

    # Enumerated from the effective sets, not only from aclexplode rows: a privilege that
    # reaches the role through a role membership is just as unfiled as one granted to it
    # by name, and aclexplode filtered by grantee would miss it.
    unfiled: list[str] = []
    for rel in sorted(eff):
        if not eff[rel][0] or filed_whole(rel):
            continue
        # A relation a file REVOKEs and the database keeps open is reverse-1's finding
        # (revoke_not_live), not an unfiled grant: the file explains it. Reporting both
        # would double-count one gap.
        if rel in revokes:
            continue
        if rel in UNFILED_OK:
            if not UNFILED_OK[rel]:
                fails.append(f"exemption_unexplained {rel} (listed in UNFILED_OK with no written reason)")
                continue
            notes.append(f"UNFILED_OK {rel} ({UNFILED_OK[rel]})")
            continue
        unfiled.append(rel)
    revoked_reported = {f.split(" ", 2)[1] for f in fails if f.startswith("revoke_not_live ")}
    unfiled_cols: dict[str, list[str]] = {}
    for (rel, col), privs in sorted(live["col_eff"].items()):
        # a whole relation exempted in UNFILED_OK, already in unfiled, or already reported as
        # revoke_not_live covers its columns too (one finding per relation)
        if ("SELECT" not in privs or rel in unfiled or rel in UNFILED_OK
                or (rel in revoked_reported and eff.get(rel, (False, False))[0])
                or filed_col(rel, col)):
            continue
        unfiled_cols.setdefault(rel, []).append(col)

    # blind_registry lane: a closed table readable with no file opening it is the worst
    # shape of the same finding (PR #6000 review, blind-arm 4).
    if blind is None:
        unver.append("blind lane: orion/blind_registry.py could not be loaded; no blind-table "
                     "reverse check ran")
    else:
        for rel in list(unfiled):
            if rel.split(".")[-1] in blind:
                fails.append(f"blind_grant_unfiled {rel} ({role} holds SELECT, {rel.split('.')[-1]} is "
                             "in orion/blind_registry.py, and no scripts/sql file opened it)")
                unfiled.remove(rel)
        for rel in list(unfiled_cols):
            if rel.split(".")[-1] in blind:
                cols = unfiled_cols.pop(rel)
                fails.append(f"blind_grant_unfiled {rel} ({len(cols)} column(s): {','.join(cols[:8])}; "
                             f"{rel.split('.')[-1]} is in orion/blind_registry.py, no file opened it)")
    # A privilege traced to a migration's DO block is repo-sourced and auto-applied by
    # the pull (apply_post_pull_migrations), so it is not drift -- but it is off the
    # receipted door, so it is named as a note, never silently filed. A privilege traced
    # only to a scripts/sql DO block IS unapplied: apply_orion_readonly_grant.py refuses
    # DO blocks, so nothing receipts it. Anything with no file at all is the hand-run
    # grant this lane exists to catch.
    def migration_filed(rel: str) -> bool:
        return bool(anywhere) and rel in anywhere and anywhere[rel].startswith("services/")

    for rel in list(unfiled):
        if migration_filed(rel):
            notes.append(f"grant_from_migration_file {rel} ({anywhere[rel]} opens it in a DO block; "
                         "the pull applies that, but the grant has no apply receipt -- move it to "
                         "scripts/sql)")
            unfiled.remove(rel)
    for rel in list(unfiled_cols):
        if migration_filed(rel):
            notes.append(f"grant_columns_from_migration_file {rel} ({anywhere[rel]} opens columns in a "
                         "DO block; no apply receipt -- move it to scripts/sql)")
            unfiled_cols.pop(rel)
    for rel in unfiled:
        trace = ""
        if anywhere and rel in anywhere:
            trace = (f" traced to {anywhere[rel]}, whose DO block the apply script refuses; a grant "
                     "belongs in scripts/sql with an apply receipt;")
        fails.append(f"grant_unfiled {rel} ({role} holds SELECT live; no scripts/sql grant file "
                     f"opened it -- a hand-run grant;{trace} exempt only in UNFILED_OK with a reason)")
    for rel, cols in sorted(unfiled_cols.items()):
        trace = ""
        if anywhere and rel in anywhere:
            trace = f" traced to {anywhere[rel]} (a DO block there);"
        fails.append(f"grant_columns_unfiled {rel} ({len(cols)} column(s): {','.join(cols[:8])}; "
                     f"no scripts/sql grant file opened them;{trace})")

    # ---- writes: this role writes nothing (effective, membership-aware) ---------
    for rel in sorted(live["writes"]):
        for priv in sorted(live["writes"][rel]):
            fails.append(f"write_privilege {rel} ({role} holds {priv}; the read login writes "
                         "nothing -- scripts/sql/2026-12-06_grant_orion_readonly_orion_project.sql "
                         "revokes these)")
    for (rel, col), privs in sorted(live["col_eff"].items()):
        for priv in ("INSERT", "UPDATE"):
            if priv in privs:
                fails.append(f"write_privilege {rel}.{col} ({role} holds column {priv})")

    # ---- default privileges (issue #4085) ---------------------------------------
    # Graded by EFFECT, not by the presence of a pg_default_acl row: `ALTER DEFAULT
    # PRIVILEGES ... REVOKE SELECT ON TABLES FROM orion_readonly` stores no row when there
    # is nothing to revoke (psql warns "no privileges could be revoked"), so demanding the
    # row would be a permanent false finding. The promise is "new tables are not readable
    # by Orion by default", and that is checkable: no default ACL may grant the role
    # SELECT, and no relation running on pure defaults (relacl IS NULL) may be selectable.
    for d in parsed["defaults"]:
        rows = [x for x in live["defaults"]
                if x["schema"] == d["schema"] and x["objtype"] == "r"
                and (not d["forrole"] or x["forrole"] == d["forrole"])]
        bad = next((x["acl"] for x in rows if x["acl"] and f"{role}=" in x["acl"]
                    and "r" in x["acl"].split(f"{role}=", 1)[1].split("/", 1)[0]), None)
        if bad:
            fails.append(f"default_privileges_wrong {d['schema']} (a default ACL grants {role} SELECT "
                         f"on new tables, against {d['file']}: {bad[:80]})")
        elif not rows:
            notes.append(f"default_lock_unrecorded {d['schema']} ({d['file']} promised the #4085 lock; "
                         "pg_default_acl holds no row for it -- Postgres' own defaults already withhold "
                         "SELECT from new tables, and the effect is checked below)")
    for rel in sorted(live["rels"]):
        if live["rels"][rel].get("default_acl") and eff.get(rel, (False, False))[0]:
            fails.append(f"default_privileges_leak {rel} (runs on Postgres' default ACL and "
                         f"{role} can SELECT it -- a default grant to PUBLIC or the role)")

    # ---- views ------------------------------------------------------------------
    for view, info in sorted(parsed["views"].items()):
        if view not in rels:
            pub = rels.get("public." + view.split(".")[-1], {})
            if pub.get("kind") == "v":
                fails.append(f"view_schema {view} (created by {info['file']}, live in public only)")
            elif pub:
                fails.append(f"view_missing {view} (created by {info['file']}; only its base "
                             f"table is live, in public)")
            else:
                fails.append(f"view_missing {view} (created by {info['file']})")
            continue
        # Readability is asserted only where the role was promised it. scripts/sql/
        # 2026-12-22_grant_services_attention_win_carry.sql creates a security_barrier view
        # in public and grants it to SERVICES; asserting orion_readonly could read it would
        # invent a failure. Existence and shape are asserted either way. A gap the forward
        # lane already named is one finding, not two (said = relations already reported).
        promised = (view, "") in want_pairs or any(c == "" for (v, c) in want_pairs if v == view) \
            or view in want_whole
        if promised and not whole_held(view) and view not in said:
            fails.append(f"view_unreadable {view} (created by {info['file']}, {role} cannot SELECT it)")
        elif not promised and not any_held(view):
            notes.append(f"view_not_for_role {view} ({info['file']} created it for a service login; "
                         f"{role} holds no grant on it -- existence and shape checked, not readability)")
        if info["cols"]:
            got = list(rels[view]["cols"])
            if got != info["cols"]:
                fails.append(f"view_columns {view} live={','.join(got)} file={','.join(info['cols'])} ({info['file']})")

    # ---- schema USAGE / function EXECUTE (live, one round trip) -------------------
    with conn.cursor() as cur:
        for sch, info in sorted(parsed["schema_usage"].items()):
            cur.execute("select has_schema_privilege(%s, %s, 'USAGE')", (role, sch))
            if bool(cur.fetchone()[0]) != info["usage"]:
                fails.append(f"schema_usage {sch} (expected {info['usage']}, from {info['file']})")
        for fn, info in sorted(parsed["functions"].items()):
            # a bare name is not a regprocedure when the function is overloaded or the
            # file omitted arg types; resolve by proname and grade every overload.
            try:
                cur.execute("select p.oid::regprocedure, has_function_privilege(%s, p.oid, 'EXECUTE') "
                            "from pg_proc p join pg_namespace n on n.oid=p.pronamespace "
                            "where n.nspname||'.'||p.proname = %s", (role, fn))
                rows = cur.fetchall()
            except Exception:
                rows = []
            if not rows:
                fails.append(f"function_missing {fn} (granted by {info['file']}; no such function live)")
                continue
            got = all(bool(r[1]) for r in rows)
            if got != info["execute"]:
                fails.append(f"function_execute {fn} (expected {info['execute']}, from {info['file']})")

    # ---- search_path -------------------------------------------------------------
    if parsed["search_path"]:
        want = "orion_scope,public"
        # settings is ordered by setdatabase DESC, so the first matching row is the effective
        # setting in this database (a per-database override beats the cluster-wide default).
        paths = [c["item"].split("=", 1)[1].strip().replace(" ", "")
                 for c in live["settings"] if c["role"] == role and c["item"].startswith("search_path=")]
        if not paths:
            # pg_db_role_setting is complete for a superuser and only for one: read as the census
            # role, an absent row cannot tell "not set" from "set somewhere this role cannot see".
            if live["who"] == "postgres":
                fails.append(f"search_path_missing {role} (a file grants {role} a search_path and "
                             f"pg_db_role_setting has no such row, seen as postgres; without it a bare "
                             f"name like grammar_acts resolves to public, where it is refused)")
            else:
                unver.append(f"search_path {role}: pg_db_role_setting is readable and has no search_path "
                             "row; the setting could come from a per-session SET or the database default, "
                             "which no role but a superuser can rule out")
        elif paths[0] != want:
            fails.append(f"search_path {role} live={paths[0]!r} expected={want!r} (a lost setting sends "
                         "Orion's reads of bare names like grammar_acts to public, where they are refused)")
    return fails, notes, unver


# ------------------------------------------------------------- named registry ----

def named_entries(path: Path = WRITERS_YAML) -> list[tuple[str, str]]:
    """reads_as_orion_readonly + scan_exempt entries: (relation, key). Missing yaml -> [].

    Walked, not indexed: both keys sit under a per-service block (config/integration/
    postgres_table_writers.yaml lines 443, 814, 1773, 1802), so reading them off the top
    level returns nothing and the lane passes quietly -- which is the exact bug this
    function's own first live run showed (named=0 against four populated blocks).
    scan_exempt entries carry `table`; reads_as_orion_readonly entries carry `at` plus a
    `tables` list."""
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return []
    out: list[tuple[str, str]] = []

    def walk(node) -> None:
        if isinstance(node, dict):
            for key, val in node.items():
                if key in ("reads_as_orion_readonly", "scan_exempt"):
                    for entry in (val or []):
                        if isinstance(entry, str):
                            out.append((_qualify(entry), key))
                            continue
                        if not isinstance(entry, dict):
                            continue
                        rels = [entry.get("table"), entry.get("relation")]
                        rels += list(entry.get("tables") or [])
                        for rel in rels:
                            if isinstance(rel, str) and rel.strip():
                                out.append((_qualify(rel.strip()), key))
                else:
                    walk(val)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(data)
    seen: set[tuple[str, str]] = set()
    return [e for e in out if not (e in seen or seen.add(e))]


def check_named(conn, entries: list[tuple[str, str]], role: str) -> tuple[list[str], list[str]]:
    """The registry's two named lanes, read the way the SQL asks for them: orion_scope first,
    then public. A refusal in public is not a failure when the orion_scope view of the same
    name is readable -- that is how orion-explorer reads grammar_acts, temporal_self_event,
    harness_turn_trace and scout_look.

    The two keys mean different things and are graded differently:
      reads_as_orion_readonly  the config says the service does ``SET LOCAL ROLE
                               orion_readonly`` and reads this relation. A lost grant breaks
                               that service, so an unreadable entry is a FAILURE.
      scan_exempt              the static scan is waived because the SQL at `at` is reached
                               by someone else. Half of those entries name a read another
                               role makes (public.attention_win_offered: "Only Hub calls
                               fetch", granted to orion_hub by scripts/sql/
                               2026-12-22_grant_services_attention_win_carry.sql). Asserting
                               this role could read those would invent failures, so this
                               lane asserts the relation EXISTS (a registry entry pointing at
                               nothing is a lie either way) and reports readability as a
                               note. The role in the entry's own `why` is not parsed; prose is
                               not a contract.
    """
    fails: list[str] = []
    notes: list[str] = []
    with conn.cursor() as cur:
        for rel, key in entries:
            view = "orion_scope." + rel.split(".")[-1]
            readable, exists = False, False
            for cand in (view, rel):
                cur.execute("select to_regclass(%s)::text", (cand,))
                if cur.fetchone()[0] is None:
                    continue
                exists = True
                cur.execute("select has_table_privilege(%s, %s::regclass, 'SELECT') "
                            "or has_any_column_privilege(%s, %s::regclass, 'SELECT')",
                            (role, cand, role, cand))
                if cur.fetchone()[0]:
                    readable = True
                    break
            if not exists:
                fails.append(f"named_missing {rel} ({key}: no such relation in orion_scope or public)")
            elif not readable:
                line = (f"{rel} ({key}: {role} can read neither it nor its orion_scope view)")
                (fails.append(f"named_unreadable {line}") if key == "reads_as_orion_readonly"
                 else notes.append(f"named_unreadable {line}"))
    return fails, notes


def open_a_connection(args) -> tuple[object, str, list[str]]:
    """(conn, where_it_came_from, why_the_others_did_not_work). Documented read DSNs first;
    the host admin params only when none of them connect (D1 contract, PR #6000 review
    sandbox finding 2 -- the first version put a superuser key first and fell back to TCP
    postgres/postgres, which is what the review refused)."""
    tried: list[str] = []
    if args.dsn is not None:
        return connect(args.dsn), "--dsn", tried
    for dsn, where in find_dsn():
        try:
            return connect(dsn), where, tried
        except CannotCheck as exc:
            tried.append(f"{where}: {exc}")
    conn, note = admin_connection()
    if conn is not None:
        return conn, note, tried
    tried.append(note)
    return None, "", tried


def host_has_sql_db() -> bool:
    """True when this host's deploy list includes orion-sql-db (athena yes, circe no). Same host rule the
    other post-pull live steps use; an unknown answer counts as True, so a census that cannot connect on a
    host that should reach a database is reported, never skipped in silence."""
    try:
        from check_orion_readonly_view_live import this_host_runs_sql_db  # noqa: PLC0415
    except Exception:  # noqa: BLE001 -- a helper import failing must not change the verdict
        return True
    return this_host_runs_sql_db()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="#4040 grant/view live census")
    ap.add_argument("--dsn", default=None, help="connection string (default: %s, then the other "
                                                "documented read DSNs, then .env, then the host admin "
                                                "params)" % READ_DSN_ENVS[0])
    ap.add_argument("--role", default=READ_ROLE, help="role being censused (default: %s)" % READ_ROLE)
    ap.add_argument("--sql-dir", default=str(SQL_DIR), help="directory of grant files (default: scripts/sql)")
    ap.add_argument("--no-migrations", action="store_true", help="do not census services/orion-sql-db/"
                                                                 "manual_migration_*.sql (tests use this)")
    ap.add_argument("--writers", default=str(WRITERS_YAML), help="writer registry whose "
                                                "reads_as_orion_readonly / scan_exempt entries are checked too "
                                                "(default: config/integration/postgres_table_writers.yaml)")
    ap.add_argument("--machine", action="store_true", help="one finding per line, no prose")
    ap.add_argument("--line", action="store_true", help="print ONLY the payload the post-pull rebuild "
                                                        "logs as GRANT_CHECK (ok ... | failed kinds=...)")
    ap.add_argument("--limit", type=int, default=40, help="max findings printed (default 40)")
    args = ap.parse_args(argv)

    def say(payload: str, err: bool = False) -> None:
        """The one line the post-pull step captures. In --line mode it is the bare payload,
        so `rebuild_log "GRANT_CHECK $line"` writes exactly what the census decided."""
        text = payload if args.line else f"GRANT_CHECK {payload}"
        print(text, file=(sys.stderr if (err and not args.line) else sys.stdout))

    def could_not_run(reason: str, detail: str) -> int:
        """No census, no claim about the grants. On a host with no sql-db that is the expected skip;
        anywhere else it logs a failed step, so scripts/check_rebuild_log.py reports it after two
        identical lines instead of the census going quiet forever."""
        if reason in ("dsn_unusable", "connection_failed") and not host_has_sql_db():
            say("skipped reason=no_sql_db_on_this_host")
            return 0
        say(f"failed reason={reason} {detail}".rstrip(), err=True)
        return 2

    sql_dir = Path(args.sql_dir)
    if not sql_dir.is_dir():
        return could_not_run("sql_dir_missing", str(sql_dir))
    try:
        conn, src, tried = open_a_connection(args)
    except CannotCheck as exc:
        return could_not_run("connection_failed", str(exc))
    if conn is None:
        return could_not_run("dsn_unusable", " | ".join(tried[-3:]))
    who = who_am_i(conn)
    files = grant_files(sql_dir)
    # Strip dollar-quoted bodies before readonly_expected() so a multi-statement DO block
    # cannot leak a GRANT into the expectation (PR #6000 round-2 review finding 3).
    cleaned_files = [(name, _strip_dollar_bodies(text)) for name, text in files]
    want = readonly_expected(cleaned_files)
    parsed = parse_files(files)
    revokes = revoked_pairs(files)
    # Migration files are scanned ONLY for filed_anywhere() (reverse-2 exemption), never
    # appended to readonly_expected()/revoked_pairs() after scripts/sql (which would let an
    # older migration override a dated REVOKE). Resolve paths so `--sql-dir scripts/sql`
    # matches the default SQL_DIR (Orion's review 2/3 Q3).
    is_default_sql_dir = sql_dir.resolve() == SQL_DIR.resolve()
    mig_files = migration_files() if (not args.no_migrations and is_default_sql_dir) else []
    blind = blind_tables()
    try:
        with conn.cursor() as cur:
            receipts = apply_receipts(cur)
        live = live_state(conn, args.role)
        anywhere = filed_anywhere(files + mig_files)
        fails, notes, unver = census(want, parsed, revokes, live, conn, args.role, receipts, blind,
                                     anywhere)
        if not args.no_migrations and not is_default_sql_dir:
            notes.append(f"migrations_not_scanned custom --sql-dir={sql_dir} "
                         "(manual_migration_*.sql reverse-2 exemption is off for non-default --sql-dir)")
        named = named_entries(Path(args.writers))
        if not Path(args.writers).is_file():
            notes.append(f"writers_registry_missing {args.writers} (the named lane checked nothing)")
        named_fails, named_notes = check_named(conn, named, args.role)
        fails += named_fails
        notes += named_notes
    finally:
        conn.close()

    kinds = list(dict.fromkeys(f.split(" ", 1)[0] for f in fails))
    head = kinds[:6]
    tail = f" +{len(kinds) - len(head)}_kinds" if len(kinds) > len(head) else ""
    counts = (f"tables={len({r for (r, _c) in want})} views={len(parsed['views'])} named={len(named)} "
              f"notes={len(notes)} unverifiable={len(unver)}")

    if args.line:
        say((f"failed kinds={','.join(head)}{tail} findings={len(fails)} {counts}" if fails
             else f"ok {counts}"))
        return 1 if fails else 0

    print(f"grants_live_check censused={args.role} connected_as={who} via={src}")
    if who != "postgres" and not args.machine:
        print(f"  note  ran as {who}, not a superuser: pg_attribute and aclexplode are read directly so "
              "lists are not filtered by privilege, and anything this role genuinely cannot "
              "rule out is printed as UNVERIFIABLE below")
    if tried and not args.machine:
        for t in tried:
            print(f"  note  dsn_tried {t}")
    if not args.machine:
        print(f"parsed files={len(files)} tables={len({r for (r, _c) in want})} views={len(parsed['views'])} "
              f"schemas={len(parsed['schema_usage'])} functions={len(parsed['functions'])} "
              f"defaults={len(parsed['defaults'])} dollar_blocks={len(parsed['unparsed'])}")
    for f in parsed["unparsed"]:
        if not args.machine:
            print(f"  note  dollar_block_not_replayed {f} (a DO block names {args.role}; "
                  "scripts/check_orion_readonly_blind_live.py owns the arm lane)")
    for n in notes:
        if not args.machine:
            print(f"  note  {n}")
    for u in unver:
        print(f"UNVERIFIABLE {u}")
    shown = fails[: args.limit]
    for f in shown:
        print(("  fail  " if not args.machine else "") + f)
    if len(fails) > len(shown):
        print(f"  ...and {len(fails) - len(shown)} more")
    say(f"failed kinds={','.join(head)}{tail} findings={len(fails)} {counts}" if fails
        else f"ok {counts}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

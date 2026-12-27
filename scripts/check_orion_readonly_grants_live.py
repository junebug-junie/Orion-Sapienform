#!/usr/bin/env python3
"""Issue #4040: are the orion_readonly grants and orion_scope views in scripts/sql live?

WHAT THIS IS
    A privilege census. It reads every ``scripts/sql/*.sql`` file, takes the
    ``GRANT``/``REVOKE`` to orion_readonly and the ``CREATE OR REPLACE VIEW
    orion_scope.<v>`` out of them, replays them in file order into an expectation,
    and compares that expectation with the live database. A grant file is a
    promise; this is the only thing that checks the promise was kept.

WHY IT EXISTS
    The grant files are not on the post-pull auto-apply allowlist (GRANT and
    CREATE VIEW are refused there), so each one is applied by hand. Nine separate
    PR reviews landed on this same gap (#4036, #4228, #4316, #4753, #4784, #4838,
    #5257, #5291, #5778, #5977): the file is merged, nobody applies it, or it is
    applied and a later drop-and-recreate loses it, and nothing notices.
    ``scripts/check_sql_migrations_applied.py`` covers ``services/orion-sql-db/
    manual_migration_*.sql`` only. ``scripts/check_orion_readonly_view_live.py``
    checks one view. ``scripts/check_orion_readonly_blind_live.py`` checks both
    directions but only for a hand-kept list of 44 of the ~190 files, and
    ``granted_relations()`` returns nothing for ``GRANT SELECT (a, b) ON t``, so
    three files already in that list silently check nothing.

WHAT IT ASSERTS
    forward   every relation a file opens to orion_readonly is open live
              (whole-table OR any column -- a column-only grant counts)
    reverse   every relation a file closes with REVOKE is closed live
    views     every orion_scope view a file creates exists, and where the file
              names its columns, the live column list equals the file's, in order
    schema    GRANT USAGE ON SCHEMA and GRANT EXECUTE ON FUNCTION are live
    path      the search_path=orion_scope, public role setting is live
    named     every reads_as_orion_readonly / scan_exempt entry in
              config/integration/postgres_table_writers.yaml resolves (orion_scope
              first, then public -- a refusal in public is not a failure when the
              orion_scope view of the same name is readable, which is how
              orion-explorer reads grammar_acts, temporal_self_event,
              harness_turn_trace and scout_look) and is readable

An opened relation that is refused live and has no covering orion_scope view is a
FAILURE unless it carries a written reason in KNOWN_CLOSED below. A reason names the
file or issue that closed it on purpose. An empty reason is refused by the test.

ROLE
    Best is a superuser, because it is the only role that can rule out everything it
    is asked about. Connection order: --dsn, then $ORION_GRANTS_LIVE_PG_DSN, then the
    host admin parameters every host-side check uses ($ORION_PG_HOST/PORT/USER/
    PASSWORD/DB, the scripts/check_service_role_ready.py open_connection defaults --
    this is what the post-pull rebuild runs as, so it needs no new env), then the read
    DSN the other live checks use ($ORION_READONLY_PG_DSN, $ORION_CURIOSITY_PG_DSN,
    then this checkout's .env, then the primary checkout's .env). The header prints
    connected_as=<who>, so a census run as a non-admin role is visible on the page.
    Nothing is read through information_schema (it filters by privilege); every column
    list comes from pg_attribute, which does not. The one assertion a non-superuser
    genuinely cannot settle -- a search_path that might be coming from a per-session
    SET or the database default -- is printed as UNVERIFIABLE instead of passing quietly.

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
The post-pull rebuild runs it after migrations as postgres and logs one
``GRANT_CHECK ok|failed|skipped ...`` line in ~/.orion/post_pull_rebuild.log; scripts/check_rebuild_log.py
reports it at session start after two identical failures (#4303's rule). A failed census does NOT
fail a deploy: a missing read grant degrades Orion's digs, it breaks no service.
Tests point it at a scratch database with --dsn/--role/--sql-dir; that is how the
"dropping one grant makes this fail" rule in the ticket is enforced.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = ROOT / "scripts" / "sql"
WRITERS_YAML = ROOT / "config" / "integration" / "postgres_table_writers.yaml"
READ_ROLE = "orion_readonly"
READ_DSN_ENV = "ORION_READONLY_PG_DSN"
READ_DSN_ALT_ENV = "ORION_CURIOSITY_PG_DSN"
ADMIN_DSN_ENV = "ORION_GRANTS_LIVE_PG_DSN"

# A relation a grant file opens and the live database keeps shut, accepted with a
# written reason. Key: relation as written in the file, lowercased, schema-qualified.
# Value: what closed it, and where that is on record. Same shape as the blind gate's
# KNOWN_OPEN (a check that is always red hides the next leak). Keep this list short
# and each line true: an entry here is the only way a merged grant can stay unapplied
# without the check exiting 1, and the test refuses an empty reason.
#
# Nothing is listed today. The two findings this check made on its first live run
# (2026-12-27) are both drift, not decisions: public.orion_pursuit_turn has a merged
# grant file and no apply receipt, and public.memory_crystallizations is still readable
# although scripts/sql/scope_orion_readonly_off_aitown.sql revokes it to filter AI Town
# rows out of my own reads. Exempting either would be this check failing at its job.
KNOWN_CLOSED: dict[str, str] = {}

# Relations the ticket's own history says are refused in public and read through
# the orion_scope view of the same name. Not exempt -- this is their normal shape;
# the covering view is checked instead.
_VIEW_COVERS = "covered by orion_scope view"

# ---------------------------------------------------------------- parsing ----

_LINE_COMMENT = re.compile(r"--[^\n]*")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
# A dollar-quoted body is not a sequence of statements: a DO block's semicolons are
# inside one statement, and splitting on them invents fragments. The ten
# scripts/sql/2026-12-11_create_role_*.sql files and the blind-arm files use them; a
# block that mentions the read role is reported as unparsed instead of being guessed at.
_DOLLAR_BODY = re.compile(r"\$[A-Za-z_0-9]*\$.*?\$[A-Za-z_0-9]*\$", re.S)
_GRANT_RE = re.compile(
    r"""^\s*(?P<kind>grant|revoke)\s+
        (?P<priv>select|usage|execute|all)\s*(?:\([^)]*\))?\s+
        on\s+(?P<obj>schema|table|sequence|function|view)?\s*
        (?P<names>[^.]+?[^,;()]*?)\s+(?P<dir>to|from)\s+(?P<roles>[^;]*)""",
    re.I | re.X,
)
_GRANT_COLS = re.compile(r"^\s*(?:grant|revoke)\s+select\s*\((?P<cols>[^)]*)\)\s+on\s+", re.I)
_VIEW_RE = re.compile(
    r"""^\s*create\s+(?:or\s+replace\s+)?(?:recursive\s+)?view\s+
        (?P<name>[a-z_][\w."]*\.[a-z_][\w."]*)\s*
        (?:\((?P<cols>[^)]*)\))?\s+as\b""",
    re.I | re.X,
)
_SEARCH_PATH_RE = re.compile(r"(?:alter\s+role|set\s+role)[^;]*search_path", re.I)


def _strip_comments(text: str) -> str:
    """Comments are not statements. apply_orion_readonly_grant.py has the same rule
    ("a role in a comment does not count"): half the verify snippets at the bottom of
    a grant file are has_table_privilege() calls that name orion_readonly."""
    return _BLOCK_COMMENT.sub(" ", _LINE_COMMENT.sub(" ", text))


def _statements(text: str) -> list[str]:
    return [s.strip() for s in _strip_comments(text).split(";") if s.strip()]


def _dollar_bodies(text: str) -> list[str]:
    return _DOLLAR_BODY.findall(_LINE_COMMENT.sub(" ", text))


def _qualify(name: str) -> str:
    n = name.strip().strip('"').lower().replace('"', "")
    return f"public.{n}" if "." not in n else n


def _names(blob: str) -> list[str]:
    out: list[str] = []
    for chunk in blob.split(","):
        # a function target like f(a int, b text) -- the arg types are not names
        base = re.split(r"\(", chunk, 1)[0]
        if base.strip():
            out.append(_qualify(base))
    return out


def _cols(blob: Optional[str]) -> list[str]:
    if not blob:
        return []
    return [c.strip().strip('"').lower() for c in blob.split(",") if c.strip()]


def expectations(sql_dir: Path = SQL_DIR) -> dict:
    """Replay every grant file in file order into what the live role should be able to do.

    Postgres column privileges are cumulative across GRANTs and a whole-table REVOKE
    drops the column grants with them, so this replays rather than taking a last-write
    snapshot: whole-table grants/revokes set the ceiling, column grants/revokes add and
    remove columns under it.
    """
    tables: dict[str, dict] = {}
    views: dict[str, dict] = {}
    schema_usage: dict[str, dict] = {}
    functions: dict[str, dict] = {}
    search_path = False

    def table(rel: str) -> dict:
        return tables.setdefault(rel, {"whole": None, "cols": set(), "file": None,
                                       "col_files": {}, "kind": "table"})

    unparsed: list[str] = []
    for path in sorted(p for p in sql_dir.glob("*.sql")):
        try:
            rel_name = path.relative_to(ROOT).as_posix()
        except ValueError:
            rel_name = path.name  # a test's --sql-dir lives outside the checkout
        text = path.read_text(encoding="utf-8", errors="replace")
        for body in _dollar_bodies(text):
            # A DO block can grant, revoke, or branch on an arm; this census does not
            # replay those. Say which file, so silence here is never read as "nothing to check".
            if re.search(r"\b" + READ_ROLE + r"\b", body, re.I):
                unparsed.append(rel_name)
        for st in _statements(text):
            m = _VIEW_RE.match(st)
            if m:
                v = _qualify(m.group("name"))
                views[v] = {"cols": _cols(m.group("cols")), "file": rel_name}
                continue
            if _SEARCH_PATH_RE.search(st) and READ_ROLE in st.lower():
                search_path = True
            g = _GRANT_RE.match(st)
            if not g:
                continue
            if not re.search(r"\b" + READ_ROLE + r"\b", g.group("roles"), re.I):
                continue
            kind, priv, obj = g.group("kind").lower(), g.group("priv").lower(), (g.group("obj") or "").lower()
            # The keyword decides direction, not the preposition: `REVOKE ... ON t FROM r`
            # and `REVOKE ... ON t TO r` both close (TO only matters for grant options).
            opened = kind == "grant"
            closed = kind == "revoke"
            cm = _GRANT_COLS.match(st)
            cols = _cols(cm.group("cols")) if cm else []
            for name in _names(g.group("names")):
                if obj == "schema":
                    schema_usage.setdefault(name, {"usage": None, "file": rel_name})
                    if priv in ("usage", "all"):
                        schema_usage[name] = {"usage": opened, "file": rel_name}
                    continue
                if obj == "function" or priv == "execute":
                    functions[name] = {"execute": opened, "file": rel_name}
                    continue
                if priv == "all":
                    cols = []
                t = table(name)
                t["file"] = rel_name
                if cols:
                    for c in cols:
                        (t["cols"].add(c) if opened else t["cols"].discard(c))
                        t["col_files"][c] = rel_name
                else:
                    t["whole"] = opened
                    if closed:
                        t["cols"] = set()   # a whole-table REVOKE drops column grants too
                        t["col_files"] = {}
    return {"tables": tables, "views": views, "schema_usage": schema_usage,
            "functions": functions, "search_path": search_path, "unparsed": sorted(set(unparsed))}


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


def find_dsn(root: Path = ROOT, which: str = "all") -> list[tuple[str, str]]:
    """The DSNs this checkout offers, env first, then its .env, then the primary checkout's
    (a worktree has no .env of its own). ``which`` picks admin-only or read-only candidates,
    so the caller can prefer the admin role without trying the read DSN first."""
    env_files = [root / ".env"]
    try:
        common = subprocess.run(["git", "-C", str(root), "rev-parse", "--path-format=absolute",
                                 "--git-common-dir"], check=True, capture_output=True, text=True).stdout.strip()
        if common:
            env_files.append(Path(common).parent / ".env")
    except (OSError, subprocess.CalledProcessError):
        pass
    wanted = {"admin": (ADMIN_DSN_ENV,),
              "read": (READ_DSN_ENV, READ_DSN_ALT_ENV),
              "all": (ADMIN_DSN_ENV, READ_DSN_ENV, READ_DSN_ALT_ENV)}[which]
    out: list[tuple[str, str]] = []
    for var in wanted:
        val = os.environ.get(var, "").strip()
        if val:
            out.append((val, var))
    for path in env_files:
        for var in wanted:
            val = _dsn_from_env_file(path, var)
            if val and all(val != seen for seen, _ in out):
                out.append((val, f"{path.parent.name}/{path.name}:{var}"))
    return out


def admin_connection() -> tuple[object, str]:
    """The host admin parameters every host-side check uses (scripts/check_service_role_ready.py
    open_connection: $ORION_PG_HOST/PORT/USER/PASSWORD/DB, default localhost:55432 conjourney as
    postgres). This is the role the ticket asks for, and the one the post-pull rebuild has.

    (None, why) when they do not connect. From inside a container the host's 127.0.0.1 is not
    this container's loopback, so a published 55432 refuses here and a container-network DSN is
    the only thing reachable -- said plainly rather than reported as a failed census."""
    try:
        if str(ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts"))
        from check_service_role_ready import open_connection  # noqa: E402
    except ImportError as exc:
        return None, f"admin params unavailable: {' '.join(str(exc).split())}"
    try:
        return open_connection(), "ORION_PG_*"
    except Exception as exc:  # ConnectError, plus anything psycopg2 raises
        return None, f"admin params: {' '.join(str(exc).split())}"


def who_am_i(conn) -> str:
    try:
        with conn.cursor() as cur:
            cur.execute("select current_user")
            return str(cur.fetchone()[0])
    except Exception:
        return "unknown"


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


def live_state(conn) -> dict:
    """Everything the census asks about, in three round trips."""
    with conn.cursor() as cur:
        cur.execute("select current_user, current_database()")
        who, db = cur.fetchone()
        # unnest, not setconfig::text: the array cast glues items together with commas,
        # and `search_path=orion_scope, public` already contains one.
        cur.execute(
            """
            select r.rolname, unnest(coalesce(s.setconfig, '{}'))
              from pg_db_role_setting s join pg_roles r on r.oid = s.setrole
            """
        )
        settings = [{"role": r[0], "item": r[1]} for r in cur.fetchall()]
        cur.execute(
            """
            select n.nspname||'.'||c.relname, c.relkind,
                   coalesce((select json_agg(a.attname::text order by a.attnum)
                               from pg_attribute a
                              where a.attrelid = c.oid and a.attnum > 0 and not a.attisdropped), '[]'::json)
              from pg_class c join pg_namespace n on n.oid = c.relnamespace
             where n.nspname in ('public','orion_scope')
               and c.relkind in ('r','p','v','m','f')
            """
        )
        rels = {r[0]: {"kind": r[1], "cols": r[2]} for r in cur.fetchall()}
        cur.execute(
            """
            select n.nspname||'.'||p.proname,
                   has_function_privilege(%s, p.oid, 'EXECUTE')
              from pg_proc p join pg_namespace n on n.oid = p.pronamespace
             where n.nspname in ('public','orion_scope')
            """, (READ_ROLE,)
        )
        funcs = {r[0]: r[1] for r in cur.fetchall()}
    return {"who": who, "db": db, "settings": settings, "rels": rels, "funcs": funcs}


def apply_receipts(cur) -> dict[str, str]:
    """grant file -> 'applied <date> by <who>' from scripts/apply_orion_readonly_grant.py's
    own ledger (PR #5881). Absent table or no rights on it = no cross-check, said as such."""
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
        return {"": "apply-receipt table not readable by this role"}


def census(exp: dict, conn, role: str = READ_ROLE) -> tuple[list[str], list[str], list[str]]:
    """(failures, notes, unverifiable). A failure names the relation and the file that opened it."""
    fails: list[str] = []
    notes: list[str] = []
    unver: list[str] = []
    live = live_state(conn)
    covering = {v for v, info in exp["views"].items()}
    with conn.cursor() as cur:
        receipts = apply_receipts(cur)
        for rel, t in sorted(exp["tables"].items()):
            view = "orion_scope." + rel.split(".")[-1]
            if t["whole"] is False:
                cur.execute("select has_table_privilege(%s, to_regclass(%s), 'SELECT')", (role, rel))
                if cur.fetchone()[0] is True:
                    fails.append(f"revoke_not_live {rel} (closed by {t['file']}, still readable)")
                continue
            cur.execute("select to_regclass(%s)::text", (rel,))
            exists = cur.fetchone()[0]
            if exists is None:
                if view in live["rels"]:
                    notes.append(f"{_VIEW_COVERS} {rel} ({view} live, base table absent; {t['file']})")
                    continue
                why = KNOWN_CLOSED.get(rel)
                if why:
                    notes.append(f"KNOWN_CLOSED {rel} ({why})")
                    continue
                if rel in KNOWN_CLOSED:
                    fails.append(f"exemption_unexplained {rel} (listed in KNOWN_CLOSED with no written "
                                 "reason; the ticket's rule is: exempt only with a reason)")
                    continue
                fails.append(f"relation_missing {rel} (opened by {t['file']}, no such relation live; "
                             f"{receipts.get(t['file'], 'no apply receipt')})")
                continue
            cur.execute("select has_table_privilege(%s, %s::regclass, 'SELECT')", (role, rel))
            whole = cur.fetchone()[0]
            if whole:
                continue
            cur.execute("select has_any_column_privilege(%s, %s::regclass, 'SELECT')", (role, rel))
            any_col = cur.fetchone()[0]
            if any_col:
                continue
            if view in covering and view in live["rels"]:
                notes.append(f"{_VIEW_COVERS} {rel} ({view} readable; {t['file']})")
                continue
            if rel in KNOWN_CLOSED:
                if not KNOWN_CLOSED[rel]:
                    fails.append(f"exemption_unexplained {rel} (listed in KNOWN_CLOSED with no written "
                                 "reason; the ticket's rule is: exempt only with a reason)")
                    continue
                notes.append(f"KNOWN_CLOSED {rel} ({KNOWN_CLOSED[rel]})")
                continue
            src = t["file"] or ",".join(sorted(set(t["col_files"].values())))
            # The receipt lane (PR #5881) says whether this file was ever applied, which is
            # the difference between "nobody ran it" and "it was applied and then lost".
            fails.append(f"grant_missing {rel} (opened by {src}, {role} cannot SELECT it live; "
                         f"{receipts.get(src, 'no apply receipt')})")
        # Columns a file names. scripts/check_orion_readonly_blind_live.py's granted_relations()
        # swallows the column list (PR #5977 review, point 2), so three files already in its
        # GRANT_FILES parse to nothing and their forward check never runs. One round trip here
        # asserts each named column, which is what a column-only grant actually promises.
        # A relation the whole-table lane already named is one gap, not two: the first live run
        # printed grant_missing and grant_columns_missing for public.orion_pursuit_turn. Every
        # table-lane finding names its relation as the second token, so that is the dedup key.
        said = {f.split(" ", 2)[1] for f in fails}
        pairs = [(rel, c) for rel, t in exp["tables"].items() for c in sorted(t["cols"]) if rel not in said]
        if pairs:
            cur.execute(
                """
                select w.rel, w.col, has_column_privilege(%s, to_regclass(w.rel), w.col, 'SELECT')
                  from unnest(%s::text[], %s::text[]) as w(rel, col)
                 where to_regclass(w.rel) is not null
                """, (role, [p[0] for p in pairs], [p[1] for p in pairs]))
            # One finding per relation, not per column. The post-pull line names relations, and
            # every column of one unapplied file is one gap, not seventeen: the first live run
            # (2026-12-27) printed 17 findings for public.orion_pursuit_turn and buried the two
            # real ones underneath it.
            shut: dict[str, list[str]] = {}
            for rel, col, ok in cur.fetchall():
                if ok or exp["tables"][rel]["whole"] is True:
                    continue
                shut.setdefault(rel, []).append(col)
            for rel, cols in sorted(shut.items()):
                files = sorted({exp["tables"][rel]["col_files"].get(c, "?") for c in cols})
                head = cols[:8]
                more = f" (+{len(cols) - len(head)} more)" if len(cols) > len(head) else ""
                fails.append(f"grant_columns_missing {rel} ({len(cols)} column(s) shut: "
                             f"{','.join(head)}{more}; opened by {','.join(files)}, {role} cannot read them; "
                             f"{receipts.get(files[0], 'no apply receipt')})")
        for view, info in sorted(exp["views"].items()):
            cur.execute("select to_regclass(%s)::text", (view,))
            got = cur.fetchone()[0]
            if got is None:
                # Kind, not mere existence: a view is normally named after its base table, so
                # `public.<view name>` almost always exists as a TABLE. Calling that "created in the
                # wrong schema" would be a false failure on every healthy database; only a public
                # VIEW of that name says the CREATE VIEW landed in the wrong schema.
                pub = live["rels"].get("public." + view.split(".")[-1], {})
                if pub.get("kind") == "v":
                    fails.append(f"view_schema {view} (created by {info['file']}, live in public only)")
                elif pub:
                    fails.append(f"view_missing {view} (created by {info['file']}; only its base "
                                 f"table is live, in public)")
                else:
                    fails.append(f"view_missing {view} (created by {info['file']})")
                continue
            cur.execute("select has_table_privilege(%s, %s::regclass, 'SELECT')", (role, view))
            if not cur.fetchone()[0]:
                fails.append(f"view_unreadable {view} (created by {info['file']}, {role} cannot SELECT it)")
            if info["cols"]:
                cols = live["rels"].get(view, {}).get("cols") or []
                if list(cols) != info["cols"]:
                    fails.append(f"view_columns {view} live={','.join(cols)} file={','.join(info['cols'])} ({info['file']})")
        for sch, info in sorted(exp["schema_usage"].items()):
            if info["usage"] is None:
                continue
            cur.execute("select has_schema_privilege(%s, %s, 'USAGE')", (role, sch.split(".")[-1]))
            if bool(cur.fetchone()[0]) != info["usage"]:
                fails.append(f"schema_usage {sch} (expected {info['usage']}, from {info['file']})")
        for fn, info in sorted(exp["functions"].items()):
            got = live["funcs"].get(fn)
            if got is None:
                fails.append(f"function_missing {fn} (granted by {info['file']})")
            elif bool(got) != info["execute"]:
                fails.append(f"function_execute {fn} (expected {info['execute']}, from {info['file']})")
        if exp["search_path"]:
            want = "orion_scope,public"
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
            elif want not in paths:
                fails.append(f"search_path {role} live={paths} expected={want!r} (a lost setting sends "
                             "Orion's reads of bare names like grammar_acts to public, where they are refused)")
    return fails, notes, unver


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
    """(conn, where_it_came_from, why_the_others_did_not_work). Admin role first: the census is
    a privilege census, and the read role is the last thing that should run it."""
    tried: list[str] = []
    if args.dsn is not None:
        return connect(args.dsn), "--dsn", tried
    for dsn, where in find_dsn(which="admin"):
        try:
            return connect(dsn), where, tried
        except CannotCheck as exc:
            tried.append(f"{where}: {exc}")
    conn, note = admin_connection()
    if conn is not None:
        return conn, note, tried
    tried.append(note)
    for dsn, where in find_dsn(which="read"):
        try:
            return connect(dsn), where, tried
        except CannotCheck as exc:
            tried.append(f"{where}: {exc}")
    return None, "", tried


def host_has_sql_db() -> bool:
    """True when this host's deploy list includes orion-sql-db (athena yes, circe no). Same host rule the
    other post-pull live steps use; an unknown answer counts as True, so a census that cannot connect on a
    host that should reach a database is reported, never skipped in silence."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from check_orion_readonly_view_live import this_host_runs_sql_db  # noqa: PLC0415
    except Exception:  # noqa: BLE001 -- a helper import failing must not change the verdict
        return True
    return this_host_runs_sql_db()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="#4040 grant/view live census")
    ap.add_argument("--dsn", default=None, help="connection string (default: %s, then the host admin "
                                                "params, then %s / %s, then .env)" % (ADMIN_DSN_ENV, READ_DSN_ENV, READ_DSN_ALT_ENV))
    ap.add_argument("--role", default=READ_ROLE, help="role being censused (default: %s)" % READ_ROLE)
    ap.add_argument("--sql-dir", default=str(SQL_DIR), help="directory of grant files (default: scripts/sql)")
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
        return could_not_run("dsn_unusable", " | ".join(tried[-3:]) + f" (or set {ADMIN_DSN_ENV})")
    who = who_am_i(conn)
    exp = expectations(sql_dir)
    try:
        fails, notes, unver = census(exp, conn, args.role)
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
    counts = (f"tables={len(exp['tables'])} views={len(exp['views'])} named={len(named)} "
              f"notes={len(notes)} unverifiable={len(unver)}")

    if args.line:
        say((f"failed kinds={','.join(head)}{tail} findings={len(fails)} {counts}" if fails
             else f"ok {counts}"))
        return 1 if fails else 0

    print(f"grants_live_check censused={args.role} connected_as={who} via={src}")
    if who != "postgres" and not args.machine:
        print(f"  note  ran as {who}, not a superuser: pg_attribute is read directly so column "
              "lists are not filtered by privilege, and anything this role genuinely cannot "
              "rule out is printed as UNVERIFIABLE below")
    if tried and not args.machine:
        for t in tried:
            print(f"  note  dsn_tried {t}")
    if not args.machine:
        print(f"parsed files={len(list(sql_dir.glob('*.sql')))} tables={len(exp['tables'])} "
              f"views={len(exp['views'])} schemas={len(exp['schema_usage'])} functions={len(exp['functions'])} "
              f"dollar_blocks={len(exp['unparsed'])}")
    for f in exp["unparsed"]:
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

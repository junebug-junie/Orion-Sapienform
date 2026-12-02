#!/usr/bin/env python3
"""Live gate: Orion's read-only role (orion_readonly) can read no experiment arm, and what it can read is written down.

Issues #4190, #4085, #4123, #4278, #4279, #4280, #4302, #4303. Read-only. Checks, in order:

1. Arm columns: no relation orion_readonly can SELECT shows a column that holds an arm (by name, plus the known
   proxies: dream_day.material, substrate_world_action_episodes.settlement_state, prediction_experiment.design).
2. Arm keys in stored JSON (#4279): every json/jsonb column orion_readonly can read is swept for a key named
   `arm`, `arms` or `<anything>_arm(s)` at any depth (also inside JSON stored as a string), over the last day of
   rows plus a 2000-row sample of the whole table (--full: every row, no time limit). The one allowed arm is a
   self-inquiry curiosity run's ("arm": "self_inquiry"), the line's name, not a blind; ALLOWED_KEYS lists the rest
   with reasons. Values are never printed. A column the sweep could not finish fails as "unswept", never passes.
   Not covered: JSON kept in text columns.
3. No default privilege grants new tables to orion_readonly.
4. Every relation the two 2026-12-02 grant files name is readable (forward).
5. Every relation orion_readonly can read is named by some grant (reverse, #4280): a grant nobody wrote down is
   residue, and the next re-create of that table silently cuts Orion off.

Exit 0: all clear. Exit 1: prints each problem and the apply commands. Exit 2: could not read the database.
--line prints one line for the post-pull log: "ok", "failed reason=<first problem kind> ...", or "skipped
reason=no_sql_db_on_this_host" on a host whose deploy list has no orion-sql-db (a missing container on athena fails).
Run: python3 scripts/check_orion_readonly_blind_live.py [--line] [--full]
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
GRANT_FILES = (ROOT / "scripts/sql/2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql",
               ROOT / "scripts/sql/2026-12-02_grant_orion_readonly_working_set.sql")
APPLY = " ; ".join(f"docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 "
                   f"< {p.relative_to(ROOT)}" for p in GRANT_FILES)
PSQL = ["docker", "exec", "-i", "orion-athena-sql-db", "psql", "-U", "postgres", "-d", "conjourney"]

ARM_COLUMNS_SQL = r"""
SELECT c.table_schema || '.' || c.table_name || '.' || c.column_name
  FROM information_schema.columns c
 WHERE c.table_schema IN ('public', 'orion_scope')
   AND (c.column_name IN ('arm', 'arm_propensities', 'value_arm_propensity', 'cycle_json')
        OR (c.table_name = 'dream_hypothesis' AND c.column_name IN ('ref_a', 'ref_b'))
        OR (c.table_name = 'dream_day' AND c.column_name = 'material')
        OR (c.table_name = 'substrate_world_action_episodes' AND c.column_name = 'settlement_state')
        OR (c.table_name = 'prediction_experiment' AND c.column_name = 'design'))
   AND has_column_privilege('orion_readonly', format('%I.%I', c.table_schema, c.table_name), c.column_name, 'SELECT')
 ORDER BY 1
"""
DEFAULT_ACL_SQL = ("SELECT count(*) FROM pg_default_acl WHERE defaclnamespace IN (0, 'public'::regnamespace) "
                   "AND defaclacl::text LIKE '%orion_readonly=%'")
READABLE_SQL = ("SELECT n.nspname || '.' || c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname IN ('public', 'orion_scope') AND c.relkind IN ('r', 'v', 'm', 'p') "
                "AND has_table_privilege('orion_readonly', c.oid, 'SELECT') ORDER BY 1")
TIME_COLS = ("created_at", "occurred_at", "generated_at", "updated_at", "ingested_at", "completed_at", "started_at",
             "decided_at")
JSON_COLS_SQL = f"""
SELECT format('%I.%I', n.nspname, k.relname), quote_ident(a.attname),
       coalesce((SELECT quote_ident(t.attname) FROM pg_attribute t
                  WHERE t.attrelid = k.oid AND t.attnum > 0 AND NOT t.attisdropped
                    AND t.atttypid IN ('timestamptz'::regtype, 'timestamp'::regtype)
                    AND t.attname IN ({", ".join(f"'{t}'" for t in TIME_COLS)})
                  ORDER BY array_position(ARRAY[{", ".join(f"'{t}'" for t in TIME_COLS)}], t.attname::text)
                  LIMIT 1), ''),
       CASE WHEN k.relkind IN ('r', 'm', 'p') THEN 'table' ELSE 'view' END
  FROM pg_attribute a
  JOIN pg_class k ON k.oid = a.attrelid
  JOIN pg_namespace n ON n.oid = k.relnamespace
 WHERE n.nspname IN ('public', 'orion_scope') AND k.relkind IN ('r', 'v', 'm', 'p')
   AND a.attnum > 0 AND NOT a.attisdropped AND a.atttypid IN ('json'::regtype, 'jsonb'::regtype)
   AND has_column_privilege('orion_readonly', k.oid, a.attnum, 'SELECT')
 ORDER BY 1, 2
"""
# Keys the sweep finds that are not experiment arms. Each needs its reason.
ALLOWED_KEYS = {
    # Which model branch fit the reachable forecast (prior / state_fallback / rules), not a randomized arm:
    # services/orion-prediction/app/reachable.py:305-345.
    ("public.prediction_reachable_forecast.fit", "arm"),
}
# Extension views PUBLIC can read; no grant file is expected to name them.
PUBLIC_BY_EXTENSION = frozenset({"public.pg_stat_statements", "public.pg_stat_statements_info"})
_GRANT_RE = re.compile(r"GRANT\s+SELECT\s+ON\s+(?:TABLE\s+)?([^;]+?)\s+TO\s+[^;]*?\borion_readonly\b", re.I)
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
_IDENT = re.compile(r"^[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)?$")
# A JSON key named arm/arms or ending in _arm/_arms, and the start of its value.
# An optional backslash before each quote also catches JSON stored as a string inside JSON.
KEY_RE = r'\\?"((?:[A-Za-z0-9]+_)*arms?)\\?":\s*(\\?"[^"\\]*\\?"|.)'


def _body(sql: str) -> str:
    sql = _BLOCK_COMMENT.sub(" ", sql)
    return "\n".join(line.split("--", 1)[0] for line in sql.splitlines())


def granted_relations(sql: str) -> list[str]:
    """Relations one file grants to orion_readonly, schema-qualified (an unqualified name is public)."""
    out: list[str] = []
    for m in _GRANT_RE.finditer(_body(sql)):
        for name in m.group(1).split(","):
            name = name.strip().strip('"').lower()
            if _IDENT.match(name):
                out.append(name if "." in name else f"public.{name}")
    return out


def named_anywhere(root: Path = ROOT) -> set[str]:
    """Every relation some grant file or migration in the repo grants to orion_readonly."""
    files = sorted(root.glob("scripts/sql/*.sql")) + sorted(root.glob("services/*/*.sql"))
    return {r for f in files for r in granted_relations(f.read_text(errors="ignore"))}


def sweep_script(cols: list[tuple[str, str, str, str]], *, full: bool = False) -> str:
    """One section per column. Section i prints "@@i" before and "@@end i ok|err" after (on stdout, in order), so a
    statement that fails or times out is never credited as swept. Rows read: the last day plus a sample of the whole
    table (2000 rows; a view gets 2000 arbitrary rows), or every row with full=True."""
    parts = ["SET statement_timeout = '20s';" if not full else "SET statement_timeout = 0;"]
    for i, (rel, col, tcol, kind) in enumerate(cols):
        if full:
            src = f"SELECT {col}::text AS t FROM {rel}"
        else:
            recent = (f"(SELECT {col}::text AS t FROM {rel} WHERE {tcol} >= now() - interval '1 day' LIMIT 5000)"
                      if tcol else "(SELECT NULL::text AS t WHERE false)")
            whole = (f"(SELECT {col}::text AS t FROM {rel} TABLESAMPLE SYSTEM (1) LIMIT 2000)" if kind == "table"
                     else f"(SELECT {col}::text AS t FROM {rel} LIMIT 2000)")
            src = f"{recent} UNION ALL {whole}"
        parts += [
            f"\\echo @@{i}",
            f"SELECT m[1], count(*) FROM ({src}) s, LATERAL regexp_matches(s.t, '{KEY_RE}', 'g') m "
            f"WHERE NOT (m[1] = 'arm' AND m[2] = '\"self_inquiry\"') GROUP BY 1;",
            "\\if :ERROR", f"\\echo @@end {i} err", "\\else", f"\\echo @@end {i} ok", "\\endif",
        ]
    return "\n".join(parts) + "\n"


def parse_sweep(out: str, cols: list[tuple[str, str, str, str]]) -> tuple[list[str], list[str]]:
    """(findings "rel.col key n", unswept "rel.col"). A section counts as swept only on its "ok" end marker."""
    found: list[str] = []
    swept: set[int] = set()
    cur: int | None = None
    rows: dict[int, list[str]] = {}
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("@@end "):
            _, i, verdict = line.split()
            if verdict == "ok":
                swept.add(int(i))
            cur = None
        elif line.startswith("@@") and line[2:].isdigit():
            cur = int(line[2:])
        elif cur is not None and "|" in line:
            rows.setdefault(cur, []).append(line)
    for i in sorted(swept):
        name = f"{cols[i][0]}.{cols[i][1]}"
        for line in rows.get(i, []):
            key, n = line.rsplit("|", 1)
            if (name, key) not in ALLOWED_KEYS:
                found.append(f"{name} key {key} ({n} rows)")
    unswept = [f"{c[0]}.{c[1]}" for i, c in enumerate(cols) if i not in swept]
    return found, unswept


def _psql(query: str) -> list[str]:
    out = subprocess.run(PSQL + ["-At", "-c", query], capture_output=True, text=True, check=True, timeout=120)
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def _psql_script(script: str, timeout: int = 900) -> str:
    out = subprocess.run(PSQL + ["-At", "-f", "-"], input=script, capture_output=True, text=True, timeout=timeout)
    return out.stdout


def problems(read: Callable[[str], list[str]] = _psql, run_script: Callable[[str], str] = _psql_script,
             named: set[str] | None = None, *, full: bool = False) -> list[tuple[str, str]]:
    """[(kind, text)], most serious kind first."""
    out: list[tuple[str, str]] = [("arm_column", f"orion_readonly can read {c}") for c in read(ARM_COLUMNS_SQL)]
    cols = [tuple((r.split("|") + ["", "", "", ""])[:4]) for r in read(JSON_COLS_SQL)]
    script = sweep_script(cols, full=full)
    out_text = run_script(script, timeout=7200) if full and run_script is _psql_script else run_script(script)
    found, unswept = parse_sweep(out_text, cols) if cols else ([], [])
    out += [("arm_key", f"orion_readonly can read an arm key: {f}") for f in found]
    if read(DEFAULT_ACL_SQL) != ["0"]:
        out.append(("default_grant", "a default privilege grants every new public table to orion_readonly"))
    readable = set(read(READABLE_SQL))
    for f in GRANT_FILES:
        out += [("grant_missing", f"orion_readonly cannot read {r} ({f.name})")
                for r in granted_relations(f.read_text()) if r not in readable]
    named = named_anywhere() if named is None else named
    out += [("unnamed_grant", f"orion_readonly can read {r}, but no grant file names it")
            for r in sorted(readable - named - PUBLIC_BY_EXTENSION)]
    # A column the sweep could not finish is not a pass (two same failures in a row reach session start).
    out += [("unswept", f"the content sweep could not finish {u}") for u in unswept]
    return out


def _host_runs_sql_db() -> bool:
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from check_orion_readonly_view_live import this_host_runs_sql_db  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return True
    return this_host_runs_sql_db()


def main(argv: list[str] | None = None, read: Callable[[str], list[str]] = _psql,
         run_script: Callable[[str], str] = _psql_script, named: set[str] | None = None,
         host_runs_sql_db: Callable[[], bool] = _host_runs_sql_db) -> int:
    args = argv if argv is not None else sys.argv[1:]
    line_mode, full = "--line" in args, "--full" in args
    if line_mode and not host_runs_sql_db():
        print("skipped reason=no_sql_db_on_this_host")
        return 0
    try:
        found = problems(read, run_script, named, full=full)
    except (subprocess.SubprocessError, OSError) as exc:
        why = str(exc).splitlines()[0][:150] if str(exc) else type(exc).__name__
        print(f"failed reason=db_unreadable {why}" if line_mode else f"UNKNOWN could not read the live database: {why}")
        return 2
    if line_mode:
        print("ok" if not found else f"failed reason={found[0][0]} problems={len(found)} first={found[0][1][:160]}")
        return 1 if found else 0
    if not found:
        print("ok orion_readonly: no arm column or arm key readable, no default grant, every grant written down")
        return 0
    for _, text in found:
        print(f"FAIL {text}")
    print(f"fix: {APPLY}")
    return 1


if __name__ == "__main__":
    sys.exit(main())

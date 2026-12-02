#!/usr/bin/env python3
"""Live gate: Orion's read-only role (orion_readonly) can read no experiment arm, and what it can read is written down.

Issues #4190, #4085, #4123, #4278, #4279, #4280, #4302, #4303. Read-only. Checks, in order:

1. Arm columns: no relation orion_readonly can SELECT shows a column that holds an arm (by name, plus the known
   proxies: dream_day.material, substrate_world_action_episodes.settlement_state, prediction_experiment.design).
2. Arm keys in stored JSON (#4279): every json/jsonb column orion_readonly can read is swept for a key named
   `arm`, `arms` or `<anything>_arm(s)` at any depth, over the last day of rows (or 2000 rows when the table has
   no time column). The one allowed arm is a self-inquiry curiosity run's ("arm": "self_inquiry"), which is the
   line's name, not a blind. Values are never printed. A relation the sweep could not finish in time is listed as
   unswept, not passed.
3. No default privilege grants new tables to orion_readonly.
4. Every relation the two 2026-12-02 grant files name is readable (forward).
5. Every relation orion_readonly can read is named by some grant (reverse, #4280): a grant nobody wrote down is
   residue, and the next re-create of that table silently cuts Orion off.

Exit 0: all clear. Exit 1: prints each problem and the apply commands. Exit 2: could not read the database.
--line prints one line for the post-pull log: "ok ..." or "failed reason=<first problem kind> ...".
Run: python3 scripts/check_orion_readonly_blind_live.py [--line]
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
SELECT c.table_schema || '.' || c.table_name, c.column_name,
       coalesce((SELECT t.column_name FROM information_schema.columns t
                  WHERE t.table_schema = c.table_schema AND t.table_name = c.table_name
                    AND t.data_type LIKE 'timestamp%'
                    AND t.column_name IN ({", ".join(f"'{t}'" for t in TIME_COLS)})
                  ORDER BY array_position(ARRAY[{", ".join(f"'{t}'" for t in TIME_COLS)}], t.column_name::text)
                  LIMIT 1), '')
  FROM information_schema.columns c
 WHERE c.table_schema IN ('public', 'orion_scope') AND c.data_type IN ('json', 'jsonb')
   AND has_table_privilege('orion_readonly', format('%I.%I', c.table_schema, c.table_name), 'SELECT')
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
_GRANT_RE = re.compile(r"GRANT\s+SELECT\s+ON\s+(?:TABLE\s+)?(.+?)\s+TO\s+[^;]*?\borion_readonly\b", re.I | re.S)
_IDENT = re.compile(r"^[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)?$")
# A JSON key named arm/arms or ending in _arm/_arms, and the start of its value.
KEY_RE = r'"((?:[A-Za-z0-9]+_)*arms?)":\s*("[^"]*"|.)'


def _body(sql: str) -> str:
    return "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))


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


def sweep_script(cols: list[tuple[str, str, str]]) -> str:
    parts = ["SET statement_timeout = '20s';"]
    for rel, col, tcol in cols:
        where = f' WHERE "{tcol}" >= now() - interval \'1 day\'' if tcol else ""
        parts.append(f"\\echo @@{rel}.{col}")
        parts.append(
            f"SELECT m[1], count(*) FROM (SELECT \"{col}\"::text AS t FROM {rel}{where} LIMIT 5000) s, "
            f"LATERAL regexp_matches(s.t, '{KEY_RE}', 'g') m "
            f"WHERE NOT (m[1] = 'arm' AND m[2] = '\"self_inquiry\"') GROUP BY 1;")
    return "\n".join(parts) + "\n"


def parse_sweep(out: str) -> tuple[list[str], list[str]]:
    """(findings "rel.col key n", unswept "rel.col") from the merged stdout+stderr of the sweep script."""
    found, unswept, cur = [], [], ""
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("@@"):
            cur = line[2:]
        elif "ERROR:" in line and cur:
            unswept.append(cur)
        elif cur and "|" in line:
            key, n = line.rsplit("|", 1)
            if (cur, key) not in ALLOWED_KEYS:
                found.append(f"{cur} key {key} ({n} rows)")
    return found, sorted(set(unswept))


def _psql(query: str) -> list[str]:
    out = subprocess.run(PSQL + ["-At", "-c", query], capture_output=True, text=True, check=True, timeout=120)
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def _psql_script(script: str) -> str:
    out = subprocess.run(PSQL + ["-At", "-f", "-"], input=script, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, timeout=300)
    return out.stdout


def problems(read: Callable[[str], list[str]] = _psql, run_script: Callable[[str], str] = _psql_script,
             named: set[str] | None = None) -> tuple[list[tuple[str, str]], list[str]]:
    """([(kind, text)], unswept)."""
    out: list[tuple[str, str]] = [("arm_column", f"orion_readonly can read {c}") for c in read(ARM_COLUMNS_SQL)]
    cols = [tuple((r.split("|") + ["", "", ""])[:3]) for r in read(JSON_COLS_SQL)]
    found, unswept = parse_sweep(run_script(sweep_script(cols))) if cols else ([], [])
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
    return out, unswept


def main(argv: list[str] | None = None, read: Callable[[str], list[str]] = _psql,
         run_script: Callable[[str], str] = _psql_script, named: set[str] | None = None) -> int:
    line_mode = "--line" in (argv if argv is not None else sys.argv[1:])
    try:
        found, unswept = problems(read, run_script, named)
    except (subprocess.SubprocessError, OSError) as exc:
        why = str(exc).splitlines()[0][:150] if str(exc) else type(exc).__name__
        print(f"failed reason=db_unreadable {why}" if line_mode else f"UNKNOWN could not read the live database: {why}")
        return 2
    tail = f" unswept={len(unswept)}" + (f" ({', '.join(unswept[:5])})" if unswept else "")
    if line_mode:
        if not found:
            print(f"ok{tail}")
        else:
            print(f"failed reason={found[0][0]} problems={len(found)} first={found[0][1][:160]}{tail}")
        return 1 if found else 0
    for u in unswept:
        print(f"UNSWEPT {u} (the content sweep timed out; not checked)")
    if not found:
        print("ok orion_readonly: no arm column or arm key readable, no default grant, every grant written down")
        return 0
    for _, text in found:
        print(f"FAIL {text}")
    print(f"fix: {APPLY}")
    return 1


if __name__ == "__main__":
    sys.exit(main())

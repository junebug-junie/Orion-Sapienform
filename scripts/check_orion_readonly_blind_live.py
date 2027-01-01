#!/usr/bin/env python3
"""Live gate: Orion's read-only role (orion_readonly) can read no experiment arm, and what it can read is written down.

Issues #4190, #4085, #4123, #4278, #4279, #4280, #4302, #4303. Read-only. Checks, in order:

1. Arm columns: no relation orion_readonly can SELECT shows a column that holds an arm or gives one away. The list is
   orion/blind_registry.py (issue #5248). A column on a table that is open whole must also be in
   config/orion_readonly_open_columns.txt, so a new one is looked at first (issue #5869). What a view hides inside a
   column, or on one experiment's rows only, is looked for in the rows (row_mark, issue #4039).
2. Arm keys in stored JSON (#4279): every json/jsonb column orion_readonly can read is swept for a key named
   `arm`, `arms` or `<anything>_arm(s)` at any depth (also inside JSON stored as a string), over the last day of
   rows plus a 2000-row sample of the whole table (--full: every row, no time limit). The one allowed arm is a
   self-inquiry curiosity run's ("arm": "self_inquiry"), the line's name, not a blind; ALLOWED_KEYS lists the rest
   with reasons. An open experiment's arm is left out by its one path (open_paths in the registry, issue #5249), so
   any other arm in that column still fails. In Orion's own turn records (TRANSCRIPT_COLUMNS) only a structural key counts: an escaped one is
   text Orion already read. In STORED_JSON_COLUMNS (durable run records, the turn verdict, the day letter, review
   messages) an escaped key counts only inside a string that opens as JSON. Each column runs in its own psql call,
   so one slow column costs only itself, and the line reports how many rows were read. Values are never printed. A column the sweep could not finish fails as
   "unswept", never passes. Not covered: JSON kept in text columns; the key's path (only its name is reported).
3. No default privilege grants new tables to orion_readonly.
4. Every relation the GRANT_FILES name is readable (forward), and so is every column a file names one by one
   (grant_column_missing: a table still counts as readable when only some of its columns are open, PR #5977): the two 2026-12-02 files, the 2026-12-09 graph tables,
   the 2026-12-11 bus-fallback view, the Layer 2 hourly table, and the 2026-12-11 turn-record views. The copy-paste
   fix line omits the turn-record file: it revokes the public tables, and running it before Hub is deployed blocks
   self-inquiry (issue #4958). The Layer 2 grant stays in the line.
5. Every relation orion_readonly can read is named by some grant (reverse, #4280): a grant nobody wrote down is
   residue, and the next re-create of that table silently cuts Orion off.

Exit 0: all clear. Exit 1: prints each problem and the apply commands. Exit 2: could not read the database.
--columns adds one line per swept column (rule, rows read, result) and a "LABELS" line that says whether any label was
readable, apart from the grant problems that also make the run fail.
Every run also prints HIDDEN lines (with --line, a hidden=<n> count): public columns that no read view on
that table shows. A read view is one orion_readonly can select, in orion_scope or in public. The source table
comes from the view definition (pg_depend on the rewrite rule; information_schema.view_table_usage lists the
same edges), not from a list of names. A view named like its table still counts when it also reads a second
table. A view with another name counts when that table is its only source (public.bus_fallback_log_meta over
bus_fallback_log). A column Orion can already select on the table is not listed. hidden=<n> is not a census.
A closed base the name rule does not pair is assessed when the view's output list takes a column from it.
That is a VAR in the stored query tree (pg_rewrite.ev_action), including a VAR inside a function or inside
a subquery that is itself in the output list. Columns of that table the output does not take are HIDDEN.
The output name does not matter on this path: SELECT a.id AS renamed still took id. A base used only as a
filter (WHERE, JOIN, EXISTS) stays one UNCOVERED line (uncovered=<n> on --line). A whole-row VAR (varattno 0)
marks that table shown and lists no omitted column. A relation-level edge with no output VAR (count(*),
SELECT 1 FROM t, pg_depend refobjsubid = 0) stays UNCOVERED. Those are different paths.
A base that is itself a view or a materialized view is named the same way and is not walked through to its table.
The paired path is unchanged: an output alias there still counts as left out.
A column the content sweep does not finish is tried once more, alone and with a longer limit, before it is reported as unswept.
The line counts those columns as retried=<n>, including zero. --full does not retry.
assessed=<n> is how many of those view trees parsed, including zero. It is not a failure.
assessed=0 means the fold added nothing: no target-list rows, or every tree failed to parse,
so the extra columns fall back to the paired path and the line still says ok.
--grants skips that sweep and prints only a relation the role can read that no grant file on origin/main names.
Neither line is a failure.
An orion_scope view orion_readonly cannot select does not count as showing its columns, and it fails the gate.
Four live views are pinned by shape, not only by presence: bus_fallback_log_meta, personality_choice,
vision_naming_answer (its columns, vision cards only, no answer_detail or image ref; PR #5586), and
reading_comparison (its whole definition, by hash, and as reading_values the labels and ids it shows; PR #5799).
--line on a run that finishes (exit 0 or 1) always carries hidden=<n> uncovered=<n> retried=<n> assessed=<n>,
on ok and on failed.
A failed line names every finding kind (kinds=a,b), so a naming_view finding shows even when it is not first.
Each pinned view's query has its own guard: a statement that fails there is that view's finding, not db_unreadable.
The post-pull log stores that stdout as BLIND_GATE. That line is the record that those two queries ran,
including when the run is red for another reason. Exit 2 prints failed reason=db_unreadable and does not
carry the counts: a statement did not return. A host whose deploy list has no orion-sql-db prints
skipped reason=no_sql_db_on_this_host (a missing container on athena fails).
Run: python3 scripts/check_orion_readonly_blind_live.py [--line] [--full] [--columns]
"""

from __future__ import annotations

import base64
import importlib.util
import re
import subprocess
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
# The 2026-12-09 graph-table grant is checked forward too (Orion's review of PR #4859, round 2): a later revoke or a
# table re-create that takes those three tables back fails this gate instead of moving in silence.
GRANT_FILES = (ROOT / "scripts/sql/2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql",
               ROOT / "scripts/sql/2026-12-02_grant_orion_readonly_working_set.sql",
               ROOT / "scripts/sql/2026-12-09_grant_orion_readonly_graph_tables.sql",
               # Forward: after this file is on main, a missing apply fails the gate (issue #4954).
               ROOT / "scripts/sql/2026-12-11_grant_orion_readonly_bus_fallback_meta.sql",
               # Forward: a missing apply of the Layer 2 hourly table fails the gate (issue #4995).
               ROOT / "scripts/sql/2026-12-11_grant_orion_readonly_whole_body_structure.sql",
               ROOT / "scripts/sql/2026-12-11_blind_turn_record_arm_keys.sql",
               # The checks on Orion's lived answers and their readings (PR #5878). Forward: a missing apply fails here.
               ROOT / "scripts/sql/2026-12-24_grant_orion_readonly_self_answer_check.sql",
               # Which path answered a chat message; applied live 2026-12-22 (issue #5698).
               ROOT / "scripts/sql/2026-12-22_grant_orion_readonly_chat_turn_path.sql",
               # The experience graph, the working context, and the view that hides the shuffle mark (issue #5155).
               ROOT / "scripts/sql/2026-12-15_grant_orion_readonly_rhythm.sql",
               # Was live with no file (issue #4918). Forward, so a re-create that drops it fails here.
               ROOT / "scripts/sql/2026-12-16_grant_orion_readonly_bus_tract.sql",
               # The sentinels' looks and the explorers' ledger, with the arm of the mode comparison hidden (issue #5157).
               ROOT / "scripts/sql/2026-12-16_grant_orion_readonly_scouts.sql",
               ROOT / "scripts/sql/2026-12-16_grant_orion_readonly_exploration.sql",
               # How Mind's runs went, with no claim or message text (issue #5281).
               ROOT / "scripts/sql/2026-12-16_grant_orion_readonly_mind_run_phase.sql",
               # How far the attention winner test is, rounded, with no win in it (issue #5339).
               ROOT / "scripts/sql/2026-12-17_grant_attention_test_progress.sql",
               # Orion's own choices, with the experiment fields hidden.
               ROOT / "scripts/sql/2026-12-17_grant_orion_readonly_personality_choice.sql",
               # Which camera ids are one person, with no embeddings or picture boxes (issue #5360).
               ROOT / "scripts/sql/2026-12-17_grant_orion_readonly_vision_identity.sql",
               # Orion's own GPU queue state (issue #4286).
               ROOT / "scripts/sql/2026-12-17_grant_orion_readonly_gpu_pool_leases.sql",
               # Who answered a camera naming card, without the pictures (issues #5374, #5488).
               ROOT / "scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql",
               # Orion's own letter corrections, named columns only (issue #5519).
               ROOT / "scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql",
               # Act-to-act causal links, fail-closed against orion_scope.grammar_acts (issue #5566).
               ROOT / "scripts/sql/2026-12-20_grant_orion_readonly_act_links.sql",
               # Schema fingerprints and per-node prediction-error history (issues #5524, #4354, #5553).
               ROOT / "scripts/sql/2026-12-20_grant_orion_readonly_fingerprints_and_pe_history.sql",
               # Shared model-call budget views (issues #5159, #5575).
               ROOT / "scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql",
               # The refused calls behind those counts (issue #5620).
               ROOT / "scripts/sql/2026-12-22_grant_orion_readonly_model_call_budget_refusal.sql",
               # How Orion's readings are compared with their beliefs: counts and labels, no words (issue #5752).
               ROOT / "scripts/sql/2026-12-23_grant_orion_readonly_reading_comparison.sql",
               # How linked Orion's organs were, week by week, and why a week could not be measured (issue #3296).
               ROOT / "scripts/sql/2026-12-23_grant_orion_readonly_integration_measure.sql",
               # Which want reached which act (PR #5936). Forward: merged and not applied fails here.
               ROOT / "scripts/sql/2026-12-25_orion_scope_want_act_reach.sql",
               # Orion's own play ledger, named columns (PR #5977). Forward: a missing apply fails here.
               ROOT / "scripts/sql/2026-12-25_grant_orion_readonly_prediction_action_bet.sql",
               # Code's marks on an act, covered while Orion looks back at it, and the per-act use row as a view. Forward.
               ROOT / "scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql",
               # The same cover for the chronology's row of a concern's run. After the file above, which sets that view without it.
               ROOT / "scripts/sql/2026-12-30_orion_scope_cover_the_run_of_a_concern.sql")
# Copy-paste apply. The turn-record file is checked forward (GRANT_FILES) but left out of this line:
# it revokes the public turn tables, and running it before Hub is on the new grant check blocks every
# self-inquiry run. Issue #4958 owns that apply: deploy Hub, then that file, then this gate.
# The want-to-act file is left out too: it needs Juniper's own yes, and a raw psql line would go round it.
# The bus-fallback grant and the Layer 2 grant stay in the line. They do not revoke those tables.
_NOT_BY_PASTE = ("2026-12-11_blind_turn_record_arm_keys.sql", "2026-12-25_orion_scope_want_act_reach.sql")
_COPY_PASTE_FILES = tuple(p for p in GRANT_FILES if p.name not in _NOT_BY_PASTE)
APPLY = " ; ".join(f"docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 "
                   f"< {p.relative_to(ROOT)}" for p in _COPY_PASTE_FILES)
APPLY_NOTE = ("The turn-record arm hide is not in the line above. Issue #4958: deploy Hub first, then "
              "scripts/sql/2026-12-11_blind_turn_record_arm_keys.sql. That file revokes the public tables.")
PSQL = ["docker", "exec", "-u", "postgres", "-i", "orion-athena-sql-db", "psql", "-U", "postgres", "-d", "conjourney"]



def _registry():
    """orion/blind_registry.py: the one list of experiments (issue #5248). By path: the host's python3 lacks pydantic."""
    spec = importlib.util.spec_from_file_location("orion_blind_registry", ROOT / "orion" / "blind_registry.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


REGISTRY = _registry()


def _blind_columns_sql() -> str:
    pairs = " OR ".join(
        f"(c.table_name = '{t}' AND c.column_name IN ({', '.join(repr(c) for c, on_views in sorted(cols.items()) if on_views)}))"
        for t, cols in sorted(REGISTRY.closed_columns().items()) if any(cols.values()))
    return f"""
SELECT c.table_schema || '.' || c.table_name || '.' || c.column_name
  FROM (SELECT n.nspname::text AS table_schema, r.relname::text AS table_name, a.attname::text AS column_name
          FROM pg_attribute a JOIN pg_class r ON r.oid = a.attrelid JOIN pg_namespace n ON n.oid = r.relnamespace
         WHERE r.relkind IN ('r', 'p', 'v', 'm', 'f') AND a.attnum > 0 AND NOT a.attisdropped
           AND left(n.nspname, 3) <> 'pg_' AND n.nspname <> 'information_schema') c
 WHERE (c.column_name IN ({', '.join(repr(n) for n in REGISTRY.BLIND_ANYWHERE)}) OR {pairs})
"""


# Every column known to be blind, readable or not. scripts/apply_orion_readonly_grant.py refuses to open their tables.
BLIND_COLUMNS_SQL = _blind_columns_sql()


def dossier_names() -> dict[str, set[str]]:
    """Table -> names a dossier must not print. 'payload_json.arm' is a key inside payload_json."""
    return REGISTRY.hidden_names()


def dossier_blind() -> dict[str, set[str]]:
    """Table -> columns that hold an arm, those a view shows in part included: payload_json for payload_json.arm."""
    return {t: set(cols) for t, cols in REGISTRY.closed_columns().items()}


# A dossier name a view shows today, waiting on a decision. Counted as known_open on the line, not failed: a check
# that is always red hides the next leak.
KNOWN_OPEN: dict[str, str] = {}


def dossier_sql() -> str:
    """The listed columns orion_readonly can select. On public tables every one counts. On an orion_scope view of the same
    name, a column the view may show in part does not: the sweep and the window checks read those."""
    listed = ", ".join(f"('{t}', '{c}', {'true' if on_views else 'false'})"
                       for t, cols in sorted(REGISTRY.closed_columns().items()) for c, on_views in sorted(cols.items()))
    return f"""
SELECT n.nspname || '.' || k.relname || '.' || a.attname
  FROM (VALUES {listed}) AS v(t, c, whole)
  JOIN pg_class k ON k.relname = v.t AND k.relkind IN ('r', 'p', 'v', 'm', 'f')
  JOIN pg_namespace n ON n.oid = k.relnamespace AND (n.nspname = 'public' OR (n.nspname = 'orion_scope' AND v.whole))
  JOIN pg_attribute a ON a.attrelid = k.oid AND a.attname = v.c AND a.attnum > 0 AND NOT a.attisdropped
 WHERE has_column_privilege('orion_readonly', k.oid, a.attnum, 'SELECT')
"""


def _shape_arm(key: str) -> bool:
    return re.fullmatch(r"(?:[A-Za-z0-9]+_)*arms?", key) is not None


def row_mark_queries() -> list[tuple[str, str]]:
    """(orion_scope view, its query). One line per registered name whose rows still show it, with how many: a key a view
    has to strip from a JSON column, or a column it has to blank on one experiment's rows. No value is read out.
    dossier_sql() cannot say this: the column is on the view on purpose. A key named like an arm is the sweep's."""
    out: list[tuple[str, str]] = []

    def add(table: str, where: str, shown: list[tuple[str, str]]) -> None:
        values = ", ".join(f"('{name}', {test})" for name, test in shown)
        out.append((f"orion_scope.{table}",
                    f"SELECT x.name || ' (' || count(*) || ' rows)'  -- #row_marks\n  FROM orion_scope.{table} v "
                    f"CROSS JOIN LATERAL (VALUES {values}) AS x(name, shown)\n WHERE {where} AND x.shown GROUP BY x.name ORDER BY 1"))

    for table, names in sorted(REGISTRY.hidden_names().items()):
        keys = [n.split(".", 1) for n in sorted(names) if "." in n and not _shape_arm(n.split(".", 1)[1])]
        if keys:
            add(table, "true", [(f"{c}.{k}", f"jsonb_typeof(v.{c}) = 'object' AND v.{c} ? '{k}'") for c, k in keys])
    for table, rule in sorted(REGISTRY.row_rules().items()):
        column, _, key = rule.where.partition(".")
        where = f"v.{column}->>'{key}' = '{rule.value}'" if key else f"v.{column} = '{rule.value}'"
        add(table, where, [(n, f"v.{n.split('.', 1)[0]} ? '{n.split('.', 1)[1]}'" if "." in n else f"v.{n} IS NOT NULL")
                           for n in rule.names])
    return out


# The columns of each table orion_readonly can select whole (issue #5869). Such a grant also covers columns added later, so a
# live column that is not in this file is one nobody has looked at. One line per table: "table: column column ...".
OPEN_COLUMNS_FILE = ROOT / "config" / "orion_readonly_open_columns.txt"
OPEN_COLUMNS_SQL = """
SELECT c.relname || '.' || a.attname  -- #open_whole
  FROM pg_class c JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped
 WHERE c.relnamespace = 'public'::regnamespace AND c.relkind IN ('r', 'p', 'f', 'm')
   AND has_table_privilege('orion_readonly', c.oid, 'SELECT')
 ORDER BY 1
"""


def open_columns_on_file() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for line in OPEN_COLUMNS_FILE.read_text(encoding="utf-8").splitlines():
        table, colon, columns = line.partition(":")
        if colon and not line.startswith("#"):
            out[table.strip()] = set(columns.split())
    return out


ARM_COLUMNS_SQL = BLIND_COLUMNS_SQL + r"""
   AND has_column_privilege('orion_readonly', format('%I.%I', c.table_schema, c.table_name), c.column_name, 'SELECT')
UNION""" + dossier_sql() + " ORDER BY 1\n"
# A function that reads with its owner's rights returns what its owner can read, under any name, and no grant shows it.
# None exists today (2026-12-25), so one is a finding, whoever made it and whenever (Orion's third review of PR #5922).
DEFINER_SQL = """
SELECT p.oid::regprocedure::text  -- #owner_rights
  FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace
 WHERE p.prosecdef AND left(n.nspname, 3) <> 'pg_' AND n.nspname <> 'information_schema'
   AND has_function_privilege('orion_readonly', p.oid, 'EXECUTE')
 ORDER BY 1
"""
DEFAULT_ACL_SQL = ("SELECT count(*) FROM pg_default_acl WHERE defaclnamespace IN (0, 'public'::regnamespace) "
                   "AND defaclacl::text LIKE '%orion_readonly=%'")
# Issue #5366: orion_readonly must carry a positive statement_timeout (effective in the current
# database, including per-database overrides over cluster-wide defaults) so a runaway read cannot
# hold snapshots or CPU indefinitely.
ROLE_TIMEOUT_SQL = (
    "SELECT cfg FROM pg_db_role_setting s, unnest(coalesce(s.setconfig, ARRAY[]::text[])) cfg "
    "WHERE s.setrole = 'orion_readonly'::regrole "
    "AND s.setdatabase IN (0, (SELECT oid FROM pg_database WHERE datname = current_database())) "
    "AND starts_with(cfg, 'statement_timeout=') "
    "ORDER BY s.setdatabase DESC LIMIT 1 -- #statement_timeout"
)
_TIMEOUT_UNIT_MS = {
    "us": 1e-3,
    "ms": 1.0,
    "s": 1000.0,
    "min": 60_000.0,
    "h": 3_600_000.0,
    "d": 86_400_000.0,
}
_TIMEOUT_VALUE_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(us|ms|s|min|h|d)?\s*$",
    re.I,
)


def _parse_timeout_ms(raw: str) -> float | None:
    """Parse a Postgres statement_timeout value into milliseconds, or None when invalid."""
    m = _TIMEOUT_VALUE_RE.match(raw.strip().strip("'\""))
    if not m:
        return None
    try:
        num = float(m.group(1))
    except ValueError:
        return None
    unit = (m.group(2) or "ms").lower()
    return num * _TIMEOUT_UNIT_MS[unit]
READABLE_SQL = ("SELECT n.nspname || '.' || c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname IN ('public', 'orion_scope') AND c.relkind IN ('r', 'v', 'm', 'p') "
                "AND (has_table_privilege('orion_readonly', c.oid, 'SELECT') "
                "OR has_any_column_privilege('orion_readonly', c.oid, 'SELECT')) ORDER BY 1")
# Known blind spots, not a failure (Orion's review of PR #5372, question 5). A column added to the table later
# lands here, so a hidden lane shows up as a named gap instead of silence. Run as postgres, which sees every
# column. "#hidden" marks the column query for the test fakes, "#uncovered" the declined-base query.
# The source table is whatever the view definition depends on (pg_depend of the rewrite rule). A view counts
# only when orion_readonly can select it. A same-named view covers that table even when the definition also
# reads a filter table. A differently named view covers its table only when that table is the only one (so a
# join used as a filter does not mark every other column hidden). A column is listed when no such view shows
# that name and orion_readonly cannot select it on the table. A summary view over a table Orion can already
# read is not a blind spot. An output alias still counts as left out. A closed base the rule does not pair
# stays UNCOVERED until the output list takes one of its columns (pg_query_target). A table the
# view depends on only at relation level (refobjsubid = 0, no column edge) has no output VAR, so
# it stays that line.
_VIEW_MAP_SQL = r"""
WITH views AS (
  SELECT v.oid AS view_oid, v.relname AS view_name,
         vn.nspname || '.' || v.relname AS view_label
    FROM pg_class v
    JOIN pg_namespace vn ON vn.oid = v.relnamespace
   WHERE v.relkind = 'v'
     AND vn.nspname IN ('public', 'orion_scope')
     AND has_table_privilege('orion_readonly', v.oid, 'SELECT')
), deps AS (
  SELECT DISTINCT vi.view_oid, vi.view_label, src.oid AS src_oid, src.relname AS src_name,
         src.relkind, sn.nspname AS src_schema, dep.refobjsubid
    FROM views vi
    JOIN pg_rewrite rw ON rw.ev_class = vi.view_oid
    JOIN pg_depend dep ON dep.classid = 'pg_rewrite'::regclass
     AND dep.objid = rw.oid
     AND dep.refclassid = 'pg_class'::regclass
     AND dep.deptype = 'n'
    JOIN pg_class src ON src.oid = dep.refobjid AND src.relkind IN ('r', 'p', 'v', 'm')
    JOIN pg_namespace sn ON sn.oid = src.relnamespace
     AND sn.nspname IN ('public', 'orion_scope')
), bases AS (
  SELECT DISTINCT view_oid, src_oid AS table_oid, src_name AS table_name
    FROM deps
   WHERE refobjsubid > 0 AND relkind IN ('r', 'p') AND src_schema = 'public'
), paired AS (
  SELECT b.view_oid, b.table_oid
    FROM bases b
    JOIN views vi ON vi.view_oid = b.view_oid
   WHERE vi.view_name = b.table_name
  UNION
  SELECT b.view_oid, b.table_oid
    FROM bases b
    JOIN views vi ON vi.view_oid = b.view_oid
    JOIN (SELECT view_oid FROM bases GROUP BY view_oid HAVING count(*) = 1) one
      ON one.view_oid = b.view_oid
   WHERE vi.view_name <> b.table_name
), other_bases AS (
  SELECT DISTINCT view_label,
         src_schema || '.' || src_name AS base_label,
         relkind
    FROM deps
   WHERE refobjsubid > 0 AND relkind IN ('v', 'm') AND src_oid <> view_oid
), relation_edges AS (
  SELECT DISTINCT d.view_oid, d.src_oid AS table_oid, d.src_name AS table_name
    FROM deps d
   WHERE d.refobjsubid = 0 AND d.relkind IN ('r', 'p') AND d.src_schema = 'public'
     AND NOT EXISTS (
           SELECT 1 FROM bases b
            WHERE b.view_oid = d.view_oid AND b.table_oid = d.src_oid)
)
"""
HIDDEN_COLUMNS_SQL = _VIEW_MAP_SQL + r"""
, shown AS (
  SELECT DISTINCT p.table_oid, a.attname
    FROM paired p
    JOIN pg_attribute a ON a.attrelid = p.view_oid AND a.attnum > 0 AND NOT a.attisdropped
)
SELECT 'public.' || c.relname || '.' || t.attname  -- #hidden
  FROM (SELECT DISTINCT table_oid FROM paired) s
  JOIN pg_class c ON c.oid = s.table_oid
  JOIN pg_attribute t ON t.attrelid = c.oid AND t.attnum > 0 AND NOT t.attisdropped
 WHERE NOT EXISTS (SELECT 1 FROM shown sh WHERE sh.table_oid = t.attrelid AND sh.attname = t.attname)
   AND NOT has_column_privilege('orion_readonly', t.attrelid, t.attname, 'SELECT')
 ORDER BY 1
"""
UNCOVERED_SQL = _VIEW_MAP_SQL + r"""
SELECT line FROM (
  SELECT vi.view_label || ' (closed bases not assessed: ' ||
         string_agg(DISTINCT b.table_name, ', ' ORDER BY b.table_name) || ')' AS line
    FROM views vi
    JOIN (
      SELECT view_oid, table_oid, table_name FROM bases
      UNION
      SELECT view_oid, table_oid, table_name FROM relation_edges
    ) b ON b.view_oid = vi.view_oid
   WHERE NOT has_table_privilege('orion_readonly', b.table_oid, 'SELECT')
     AND NOT EXISTS (
           SELECT 1 FROM paired p
            WHERE p.view_oid = b.view_oid AND p.table_oid = b.table_oid)
   GROUP BY vi.view_label
  UNION ALL
  SELECT view_label || ' (base is ' ||
         CASE relkind WHEN 'm' THEN 'a materialized view' ELSE 'a view' END ||
         ', not assessed: ' || base_label || ')'
    FROM other_bases
) uncovered  -- #uncovered
 ORDER BY 1
"""
# One row per output tree ("a|oid|label|base64") and one per closed column the role cannot
# select ("c|oid|label|table|attnum|attname|relid"). #targetlist marks it for the test fakes.
# The paired path does not use this. fold_target_list turns a taken column into HIDDEN gaps
# and drops that table from the UNCOVERED line.
TARGET_LIST_SQL = _VIEW_MAP_SQL + r"""
, closed AS (
  SELECT b.view_oid, b.table_oid, b.table_name
    FROM bases b
   WHERE NOT has_table_privilege('orion_readonly', b.table_oid, 'SELECT')
     AND NOT EXISTS (
           SELECT 1 FROM paired p
            WHERE p.view_oid = b.view_oid AND p.table_oid = b.table_oid)
  UNION
  SELECT e.view_oid, e.table_oid, e.table_name
    FROM relation_edges e
   WHERE NOT has_table_privilege('orion_readonly', e.table_oid, 'SELECT')
     AND NOT EXISTS (
           SELECT 1 FROM paired p
            WHERE p.view_oid = e.view_oid AND p.table_oid = e.table_oid)
)
SELECT line FROM (
  SELECT 'a|' || c.view_oid::text || '|' || vi.view_label || '|' ||
         replace(encode(convert_to(rw.ev_action::text, 'UTF8'), 'base64'), E'\n', '') AS line
    FROM (SELECT DISTINCT view_oid FROM closed) c
    JOIN views vi ON vi.view_oid = c.view_oid
    JOIN pg_rewrite rw ON rw.ev_class = c.view_oid AND rw.ev_type = '1'
  UNION ALL
  SELECT 'c|' || c.view_oid::text || '|' || vi.view_label || '|' || c.table_name || '|' ||
         a.attnum::text || '|' || a.attname || '|' || c.table_oid::text
    FROM closed c
    JOIN views vi ON vi.view_oid = c.view_oid
    JOIN pg_attribute a ON a.attrelid = c.table_oid AND a.attnum > 0 AND NOT a.attisdropped
   WHERE NOT has_column_privilege('orion_readonly', a.attrelid, a.attname, 'SELECT')
) target_rows  -- #targetlist
 ORDER BY 1
"""
# An orion_scope view with no grant would otherwise look like coverage. It fails the gate instead.
UNGRANTED_SCOPE_SQL = """
SELECT 'orion_scope.' || c.relname  -- #scope_ungranted
  FROM pg_class c
  JOIN pg_namespace n ON n.oid = c.relnamespace
 WHERE c.relkind = 'v'
   AND n.nspname = 'orion_scope'
   AND NOT has_table_privilege('orion_readonly', c.oid, 'SELECT')
 ORDER BY 1
"""
# Plain text, so the JSON arm sweep does not cover it. position() is not a regex.
# length(error) > 300 cannot fire while the view applies left(..., 300). It fires if that left()
# is removed and a long body comes back. The quoted forms catch a Python repr the JSON needles miss.
# This is not a proof that no body remains.
FALLBACK_TEXT_SQL = (
    "SELECT count(*) FROM public.bus_fallback_log_meta "
    "WHERE position('{\"' in error) > 0 OR position('\"prompt\"' in error) > 0 "
    "OR position('prompt=''' in error) > 0 OR position('reasoning_trace=''' in error) > 0 "
    "OR position('\"arm\"' in error) > 0 OR position('\"arm\"' in kind) > 0 "
    "OR position('{\"' in kind) > 0 OR position('\"prompt\"' in kind) > 0 "
    "OR position('prompt=''' in kind) > 0 OR position('reasoning_trace=''' in kind) > 0 "
    "OR position('\"arm\"' in correlation_id) > 0 OR position('{\"' in correlation_id) > 0 "
    "OR position('\"prompt\"' in correlation_id) > 0 OR position('prompt=''' in correlation_id) > 0 "
    "OR position('reasoning_trace=''' in correlation_id) > 0 "
    "OR length(error) > 300 OR created_at_ts IS NULL"
)
# The live definition, not the file. A hand-edit that drops left() or adds a column fails here.
FALLBACK_VIEW_SQL = (
    "SELECT CASE "
    "WHEN (SELECT string_agg(column_name, ',' ORDER BY ordinal_position) "
    "FROM information_schema.columns WHERE table_schema = 'public' "
    "AND table_name = 'bus_fallback_log_meta') "
    "IS DISTINCT FROM 'kind,error,created_at_ts,correlation_id' THEN 'columns' "
    "WHEN position('left' in pg_get_viewdef('public.bus_fallback_log_meta'::regclass, true)) = 0 THEN 'no-left' "
    "WHEN position('input_value=' in pg_get_viewdef('public.bus_fallback_log_meta'::regclass, true)) = 0 THEN 'no-cut' "
    "WHEN position('payload' in pg_get_viewdef('public.bus_fallback_log_meta'::regclass, true)) > 0 THEN 'payload' "
    "ELSE 'ok' END"
)
# Orion's own choices. The key sweep looks for arm-shaped names only, so it would not notice the rank or the situation
# coming back (Orion's review of PR #5344). This reads the live view: that it hides no row, its columns, the fields inside each
# option, and that the options are in key order. Each option is compared with the one before it by lag(), not by a self-join:
# the planner ran that join as a nested loop over 25,467 options and it hit the 120 s limit (issue #5584).
CHOICE_VIEW = "orion_scope.personality_choice"
CHOICE_COLUMNS = "choice_id,lane,occurred_at,declined_all,chosen,alternatives,correlation_id,created_at,picks_in_decision"
# The live view has the first columns of the file and no others. Told apart last, after every check of what the view shows.
CHOICE_VIEW_BEHIND = (f"SELECT coalesce(starts_with('{CHOICE_COLUMNS}', string_agg(column_name, ',' ORDER BY ordinal_position) || ','), false) "
                      "FROM information_schema.columns WHERE table_schema = 'orion_scope' AND table_name = 'personality_choice'")
CHOICE_VIEW_SQL = f"""
WITH option AS (
  SELECT v.choice_id, o.value AS body, o.n, o.value->>'key' AS key
    FROM {CHOICE_VIEW} v, LATERAL jsonb_array_elements(v.alternatives) WITH ORDINALITY AS o(value, n)
), field AS (
  SELECT jsonb_object_keys(body) AS name FROM option
  UNION SELECT jsonb_object_keys(chosen) FROM {CHOICE_VIEW} WHERE chosen IS NOT NULL
)
SELECT CASE
  WHEN (SELECT count(*) FROM {CHOICE_VIEW}) <> (SELECT count(*) FROM public.personality_choice) THEN 'missing rows'
  WHEN (SELECT string_agg(column_name, ',' ORDER BY ordinal_position) FROM information_schema.columns
         WHERE table_schema = 'orion_scope' AND table_name = 'personality_choice')
       IS DISTINCT FROM '{CHOICE_COLUMNS}' AND NOT ({CHOICE_VIEW_BEHIND}) THEN 'columns'
  WHEN EXISTS (SELECT 1 FROM field WHERE name NOT IN ('key', 'text', 'detail')) THEN 'option fields'
  WHEN EXISTS (SELECT 1 FROM option WHERE coalesce(key, '') = '') THEN 'option without a key'
  WHEN EXISTS (SELECT 1 FROM {CHOICE_VIEW} WHERE alternatives = '[]'::jsonb) THEN 'choice without options'
  WHEN EXISTS (SELECT 1 FROM (SELECT key, lag(key) OVER (PARTITION BY choice_id ORDER BY n) AS before FROM option) s
                WHERE key COLLATE "C" < before COLLATE "C") THEN 'option order'
  WHEN ({CHOICE_VIEW_BEHIND}) THEN 'columns missing, none extra: its grant file is newer than the live view and waits to be applied'
  ELSE 'ok' END
"""
# The camera-naming view (issues #5374, #5488). The forward check proves the view is readable, not what it shows
# (Orion's review of PR #5586, question 2). This reads the live definition: its columns are the grant file's list,
# it still keeps vision cards only, and it names neither answer_detail nor an image ref (both carry pictures).
NAMING_VIEW = "orion_scope.vision_naming_answer"
NAMING_VIEW_COLUMNS = "ask_id,asked_of,source_kind,source_ref,status,answer,answered_at,applied_at,created_at"
NAMING_VIEW_SQL = (
    "SELECT CASE "
    "WHEN (SELECT string_agg(column_name, ',' ORDER BY ordinal_position) FROM information_schema.columns "
    "WHERE table_schema = 'orion_scope' AND table_name = 'vision_naming_answer') "
    f"IS DISTINCT FROM '{NAMING_VIEW_COLUMNS}' THEN 'columns' "
    f"WHEN position('answer_detail' in pg_get_viewdef('{NAMING_VIEW}'::regclass, true)) > 0 THEN 'answer_detail' "
    f"WHEN position('image_ref' in pg_get_viewdef('{NAMING_VIEW}'::regclass, true)) > 0 THEN 'image_ref' "
    f"WHEN position('''vision_%''' in pg_get_viewdef('{NAMING_VIEW}'::regclass, true)) = 0 THEN 'not vision cards only' "
    f"WHEN position('FROM orion_ask' in pg_get_viewdef('{NAMING_VIEW}'::regclass, true)) = 0 THEN 'source' "
    # The text check proves the filter is written, not that it filters (LIKE ... OR true). The rows decide.
    f"WHEN EXISTS (SELECT 1 FROM {NAMING_VIEW} WHERE source_kind IS NULL OR source_kind NOT LIKE 'vision_%') "
    "THEN 'non-vision rows' "
    "ELSE 'ok' END"
)
# How Orion's readings are compared with their beliefs (issue #5752). The columns under it hold article text and a
# judgment's words, and a same-named column could be rebuilt to show them, so the whole definition is pinned (Orion's
# review of PR #5799). A test builds the view from its grant file and compares, so this hash cannot change without that file
# or the Postgres version changing. Take it from that test's build, never from the live view: if the live view still
# differs from the file built on the same version, the view changed, not the printing. The finding names the hash and
# version it saw.
READING_VIEW = "orion_scope.reading_comparison"
READING_VIEW_MD5 = "2d38f3e4d3d0f50e3e414b4a4c51434c"
READING_VIEW_SQL = (f"SELECT CASE WHEN md5(pg_get_viewdef('{READING_VIEW}'::regclass, true)) = '{READING_VIEW_MD5}' "
                    f"THEN 'ok' ELSE 'definition: md5 ' || md5(pg_get_viewdef('{READING_VIEW}'::regclass, true)) "
                    "|| ', Postgres ' || split_part(current_setting('server_version'), ' ', 1) END")
# The hash says how the view is written, not what is in it. If the table starts to carry words in a label's place, the
# view's text does not move (Orion's review of PR #5799, round 3). So the values are checked too: labels are from these
# lists, ids are short. No Postgres version changes this answer. A test compares the lists with
# orion/schemas/reading_resonance.py. Only the column's name is reported, never a value.
READING_KINDS = ("self_prior", "lived_question", "lived_answer", "atlas_concept", "crystallization", "curiosity_finding",
                 "dream", "open_thread")
READING_DECISIONS = ("share", "note", "none")
READING_RELATIONS = ("supports", "strains")
READING_REJECTIONS = ("citation_not_in_packet", "quote_not_in_read", "empty_connection", "prompt_echo",
                      "relation_ref_kind_mismatch", "strained_prior_not_cited", "summary_sentence_count", "unparseable")
_ID_SHAPE = r"^\S{1,200}$"
# Orion names their own beliefs, and one live id has a space (longest of 1,990: 94 characters, 2026-12-23). So a belief id
# is checked for length only.
_PRIOR_ID_SHAPE = r"^[^\n]{1,160}$"


def _sql_list(values: tuple[str, ...]) -> str:
    return "(" + ", ".join(f"'{v}'" for v in values) + ")"


def _json_values_bad(column: str, kind: str, rows: str, wrong: str) -> str:
    """True when a jsonb column is not `kind`, or holds an entry x that is wrong. The CASE keeps a wrong type from raising."""
    empty = "{}" if kind == "object" else "[]"
    return (f"coalesce(jsonb_typeof({column}), 'null') NOT IN ('{kind}', 'null') OR EXISTS (SELECT 1 FROM {rows}("
            f"CASE WHEN jsonb_typeof({column}) = '{kind}' THEN {column} ELSE '{empty}'::jsonb END) x WHERE {wrong})")


_READING_BAD = (
    ("seed_id", f"seed_id !~ '{_ID_SHAPE}'"),
    ("run_id", f"run_id !~ '{_ID_SHAPE}'"),
    ("offered_by_kind", _json_values_bad("offered_by_kind", "object", "jsonb_object_keys", f"x NOT IN {_sql_list(READING_KINDS)}")),
    ("decision", f"decision NOT IN {_sql_list(READING_DECISIONS)}"),
    ("rejected_for", _json_values_bad("rejected_for", "array", "jsonb_array_elements_text",
                                      f"x IS NULL OR x NOT IN {_sql_list(READING_REJECTIONS)}")),
    ("cited_by_kind", _json_values_bad("cited_by_kind", "object", "jsonb_object_keys", f"x NOT IN {_sql_list(READING_KINDS)}")),
    ("bears_on_prior", f"bears_on_prior NOT IN {_sql_list(READING_RELATIONS)}"),
    ("strained_prior_id", f"strained_prior_id !~ '{_PRIOR_ID_SHAPE}'"),
    ("cited_prior_ids", _json_values_bad("cited_prior_ids", "array", "jsonb_array_elements_text", f"x IS NULL OR x !~ '{_PRIOR_ID_SHAPE}'")),
)
READING_VALUES_SQL = ("SELECT coalesce('values: ' || nullif(concat_ws(', ', "
                      + ", ".join(f"CASE WHEN bool_or({bad}) THEN '{column}' END" for column, bad in _READING_BAD)
                      + f"), ''), 'ok') FROM {READING_VIEW} -- #reading_values")
# Marks hidden until a stored closing time (issue #5155): (relation never readable, the view that opens, its window).
# One entry per table and column, so a harmless column of the same name elsewhere is not caught.
BLIND_WINDOWS = (("public.experience_shown_shuffle.shuffled", "orion_scope.experience_shown_shuffle", "now_shuffle"),)

# Orion's tests on their own mind (issue #3291) open test by test, not at one closing time: (table never readable, its hidden columns,
# the view that shows the rows of ended tests).
SELF_TEST_DRAWS = (("public.orion_self_test_draw", ("lost", "elsewhere", "feed"), "orion_scope.orion_self_test_draw"),)

# The comparison of modes (issue #5157) hides columns, not rows, and only while it runs: (the table never readable, the view,
# the column, its window). No closing time stored: the test has not started and the column is open.
MODE_WINDOWS = (("public.scout_look", "orion_scope.scout_look", "picked_by", "exploration_mode"),
                ("public.scout_look", "orion_scope.scout_look", "reach", "exploration_mode"),
                ("public.scout_look", "orion_scope.scout_look", "forecast_json->'coverage'", "exploration_mode"),
                ("public.exploration_work", "orion_scope.exploration_work", "mode", "exploration_mode"))


def mode_window_sql(view: str, column: str, window: str) -> str:
    """"<hidden or open>|<rows whose column the view shows>|<rows it lists>"."""
    return (f"SELECT (CASE WHEN EXISTS (SELECT 1 FROM public.experience_blind_window WHERE window_id = '{window}' "
            f"AND closes_at > now()) THEN 'hidden' ELSE 'open' END) || '|' || count({column}) || '|' || count(*) FROM {view}")


def self_test_sql(table: str, view: str) -> str:
    """"<rows the view shows of a test that has not ended>|<rows it shows>|<rows of ended tests>"."""
    ended = "SELECT 1 FROM public.orion_self_test t WHERE t.test_id = d.test_id AND t.ended_at IS NOT NULL"
    return (f"SELECT (SELECT count(*) FROM {view} d WHERE NOT EXISTS ({ended})) || '|' || (SELECT count(*) FROM {view}) || '|' || "
            f"(SELECT count(*) FROM {table} d WHERE EXISTS ({ended}))")


def blind_window_sql(view: str, window: str) -> str:
    """"<closed or open>|<rows the view shows>|<rows there are>". The same closing time the view compares with."""
    base = "public." + view.split(".", 1)[1]
    return (f"SELECT (CASE WHEN EXISTS (SELECT 1 FROM public.experience_blind_window WHERE window_id = '{window}' "
            f"AND closes_at <= now()) THEN 'open' ELSE 'closed' END) || '|' || (SELECT count(*) FROM {view}) "
            f"|| '|' || (SELECT count(*) FROM {base})")


# A larger table ("heavy") is read by its newest rows and a few sampled ones, without a time filter.
HEAVY_BYTES = 1 << 30
# How much of a heavy table's newest rows one run reads, as bytes: 300 rows of 46 KB, or 5000 rows of 2 KB. A fixed 300 rows
# would leave out most of what orion_turn_step gets between two runs, only because the table is long.
NEWEST_BYTES = 12 << 20
TIME_COLS = ("created_at", "occurred_at", "generated_at", "updated_at", "ingested_at", "completed_at", "started_at",
             "decided_at")
JSON_COLS_SQL = f"""
SELECT format('%I.%I', n.nspname, k.relname), quote_ident(a.attname),
       coalesce((SELECT quote_ident(t.attname) FROM pg_attribute t
                  WHERE t.attrelid = k.oid AND t.attnum > 0 AND NOT t.attisdropped
                    AND t.atttypid IN ('timestamptz'::regtype, 'timestamp'::regtype)
                    AND t.attname IN ({", ".join(f"'{t}'" for t in TIME_COLS)})
                  ORDER BY array_position(ARRAY[{", ".join(f"'{t}'" for t in TIME_COLS)}], t.attname::text)
                  LIMIT 1),
                -- No such name: the first time column that leads an index, so the newest rows are read without a scan.
                (SELECT quote_ident(t.attname) FROM pg_attribute t
                  WHERE t.attrelid = k.oid AND t.attnum > 0 AND NOT t.attisdropped
                    AND t.atttypid IN ('timestamptz'::regtype, 'timestamp'::regtype)
                    AND EXISTS (SELECT 1 FROM pg_index i JOIN pg_class x ON x.oid = i.indexrelid JOIN pg_am m ON m.oid = x.relam
                                 WHERE i.indrelid = k.oid AND i.indkey[0] = t.attnum AND i.indisvalid AND i.indpred IS NULL
                                   AND m.amname = 'btree')
                  ORDER BY t.attnum LIMIT 1), ''),
       CASE WHEN k.relkind IN ('r', 'm', 'p') THEN 'table' ELSE 'view' END,
       CASE WHEN big.bytes > {HEAVY_BYTES} THEN 'heavy' ELSE '' END,
       CASE WHEN big.bytes > {HEAVY_BYTES}
            THEN greatest(300, least(5000, {NEWEST_BYTES} / greatest(big.bytes / greatest(big.row_count, 1), 1)))::int::text
            ELSE '' END
  FROM pg_attribute a
  JOIN pg_class k ON k.oid = a.attrelid
  JOIN pg_namespace n ON n.oid = k.relnamespace
  -- The table itself, or the largest table a view reads. row_count is the planner's estimate (-1: never counted, so 300 rows).
  CROSS JOIN LATERAL (SELECT pg_total_relation_size(base.oid) AS bytes, base.reltuples AS row_count FROM pg_class base
                       WHERE base.oid = k.oid OR (base.relkind = 'r' AND base.oid IN (
                             SELECT dep.refobjid FROM pg_rewrite rw JOIN pg_depend dep ON dep.objid = rw.oid
                                AND dep.refclassid = 'pg_class'::regclass WHERE rw.ev_class = k.oid))
                       ORDER BY 1 DESC LIMIT 1) big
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
    # How p_no_outreach was made on that row (excluded_train / state_fallback / no_outreach_read / prior / unavailable), issue #3944.
    # Every hour gets the same treatment; nothing is assigned.
    ("public.prediction_reachable_forecast.fit", "outreach_arm"),
    # A finished experiment's per-block results (on/off blocks with their means). analyze_experiment refuses until
    # every design block has ended (services/orion-prediction/app/effects.py), and each run draws a new seed, so a
    # past block's arm does not tell a running experiment's draw.
    ("public.prediction_effect_estimate.details", "arm"),
}
# Orion's own turn records (prompts, tool output, reasoning steps). An escaped "arm" in them is text Orion already
# read, such as quoted source code; only a structural key (no backslash before its quote) counts here.
TRANSCRIPT_COLUMNS = frozenset({
    # The public names stay so a re-opened table grant still uses the structural rule. The view names are what
    # the sweep sees after scripts/sql/2026-12-11_blind_turn_record_arm_keys.sql (issue #4958).
    # summary and closure stay on the full sweep: an escaped arm-shaped key there still fails.
    "public.cockpit_turn_sighting.raw",
    "orion_scope.cockpit_turn_sighting.raw",
    "public.cognition_traces.steps", "public.grammar_events.event_json",
    "public.harness_turn_trace.outcome_molecule", "public.harness_turn_trace.run_artifact",
    "orion_scope.harness_turn_trace.run_artifact",
    "orion_scope.harness_turn_trace.outcome_molecule",
    # Added 2026-12-16 (issue #5192). Orion quotes code and their own notes about this gate here, and the sweep
    # samples rows, so the gate went red on some runs only. Read in full that day: no structural key. The
    # stored-JSON rule below would still fail wrongly here, because tool output is often JSON. The cost: one
    # 2026-12-09 turn holds real dream labels as escaped text (a copy of the leak in issue #4914). It stays
    # readable, and this gate no longer reports it or a copy like it. A leak has to be caught at its source, as
    # that one was (arm_column on dream_cycle.cycle_json).
    "public.orion_turn_step.step",
})
# Columns that mix Orion's prose with records a program wrote: every kind of durable run, the turn verdict, the day
# letter's material (orion/orion_day/gather.py) and the code diffs and letters sent to Orion for review. The
# prose quotes the key; a record could hold a real arm as JSON text. So an escaped key counts only inside a string
# that itself opens as JSON ({ or [, after any white space). Read in full 2026-12-16 (issue #5192): prose only.
# Not covered: JSON text after other words or in a code fence, JSON encoded twice as a bare string, and a space
# between the key and its colon. Can still fail wrongly: prose that opens with a bracket and quotes the key, or
# prose inside stored JSON.
STORED_JSON_COLUMNS = frozenset({
    "public.durable_resource_events.payload", "public.substrate_durable_run_state.detail",
    "public.harness_turn_trace.verdict_molecule", "orion_scope.harness_turn_trace.verdict_molecule",
    "public.orion_day_letter.material", "public.orion_session_turn.meta",
})
# Extension views PUBLIC can read; no grant file is expected to name them.
PUBLIC_BY_EXTENSION = frozenset({"public.pg_stat_statements", "public.pg_stat_statements_info"})
# These tables stay closed. The stripped view is the read. A re-grant fails here even when the
# content sample misses the key (issue #4958, Orion's review of PR #4969).
CLOSED_TABLES = ("public.cockpit_turn_sighting", "public.harness_turn_trace")
# Jsonb columns of the two turn-record views. A live view whose definition does not pass one of these
# through orion_scope.strip_arm_keys fails. Missing views return no rows, so this does not lead the
# gate before the SQL file is applied (the arm_key streak stays).
# Postgres prints the argument as relation.column (strip_arm_keys(personality_evidence.meta) on the
# views that already exist), so the column name may follow a qualifier.
VIEW_STRIP_SQL = r"""
SELECT n.nspname || '.' || c.relname || '.' || a.attname
  FROM pg_class c
  JOIN pg_namespace n ON n.oid = c.relnamespace
  JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped
 WHERE n.nspname = 'orion_scope'
   AND c.relkind = 'v'
   AND c.relname IN ('cockpit_turn_sighting', 'harness_turn_trace')
   AND a.atttypid IN ('json'::regtype, 'jsonb'::regtype)
   AND pg_get_viewdef(c.oid, true) !~ (
         'strip_arm_keys[[:space:]]*\([[:space:]]*([A-Za-z_][A-Za-z0-9_]*\.)*'
         || a.attname || '[[:space:]]*\)')
 ORDER BY 1
"""
_GRANT_RE = re.compile(
    r"GRANT\s+SELECT\s+(?:\([^)]*\)\s+)?ON\s+(?:TABLE\s+)?([^;]+?)\s+TO\s+[^;]*?\borion_readonly\b",
    re.I | re.S,
)
_COLUMN_GRANT_RE = re.compile(
    r"GRANT\s+SELECT\s*\(([^)]*)\)\s*ON\s+(?:TABLE\s+)?([^;]+?)\s+TO\s+[^;]*?\borion_readonly\b", re.I)
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
_IDENT = re.compile(r"^[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)?$")
# A JSON key named arm/arms or ending in _arm/_arms, and the start of its value.
# An optional backslash before each quote also catches JSON stored as a string inside JSON.
KEY_RE = r'\\?"((?:[A-Za-z0-9]+_)*arms?)\\?":\s*(\\?"[^"\\]*\\?"|.)'
# Structural keys only (Postgres ARE lookbehind: no backslash before the opening quote).
KEY_RE_STRUCTURAL = r'(?<!\\)"((?:[A-Za-z0-9]+_)*arms?)":\s*("[^"]*"|.)'
# A structural key, or one inside a string value that opens as JSON. Prose that quotes a key does not count.
# One match per such string, so the count is a floor.
KEY_RE_STORED_JSON = (r'(?<!\\)"(?:(?:\s|\\[nrtf])*[{\[](?:[^"\\]|\\.)*\\")?((?:[A-Za-z0-9]+_)*arms?)\\*":'
                      r'\s*(\\*"[^"\\]*\\*"|.)')
# Problems that mean a label was readable, or that the check cannot say. The rest are about grants.
LABEL_KINDS = frozenset({"arm_column", "arm_key", "table_reopened", "view_unstripped", "fallback_text", "fallback_view",
                         "blind_mark", "row_mark", "unswept", "new_column", "owner_rights_function"})
SECTION_TIMEOUT_S = 25
HEAVY_TIMEOUT_S = 75
FULL_SECTION_TIMEOUT_S = 7200
# A second try gets the heavy limit: on a busy disk the same reads took 13 to 30 s, against a limit of 20 (2026-12-31).
# Counted from the start of the sweep: a second try gets that limit only while it fits, then the normal one. No read, first or
# second, starts unless its whole limit still fits; what no longer fits stays unswept. So the sweep ends, with what it found, under the 600 s cap in run_orion_readonly_blind_between_deploys.py.
SWEEP_BUDGET_S = 480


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


def granted_columns(sql: str) -> list[tuple[str, str]]:
    """(relation, column) for each column one file grants by name. A whole-table grant names none."""
    out: list[tuple[str, str]] = []
    for m in _COLUMN_GRANT_RE.finditer(_body(sql)):
        cols = [c.strip().strip('"').lower() for c in m.group(1).split(",") if c.strip()]
        for name in (n.strip().strip('"').lower() for n in m.group(2).split(",")):
            if _IDENT.match(name):
                out += [(name if "." in name else f"public.{name}", c) for c in cols]
    return out


def closed_columns_sql(columns: Iterable[tuple[str, str]]) -> str:
    """Of these (relation, column) pairs, the ones orion_readonly cannot read, or that are gone: "schema.table.column"."""
    pairs = ", ".join(f"('{rel}', '{col}')" for rel, col in columns)
    return (f"/* #named_columns */ SELECT v.rel || '.' || v.col FROM (VALUES {pairs}) AS v(rel, col) WHERE NOT EXISTS ("
            "SELECT 1 FROM pg_attribute a WHERE a.attrelid = to_regclass(v.rel) AND a.attname = v.col AND NOT a.attisdropped "
            "AND has_column_privilege('orion_readonly', a.attrelid, a.attnum, 'SELECT')) ORDER BY 1")


def named_anywhere(root: Path = ROOT) -> set[str]:
    """Every relation some grant file or migration in the repo grants to orion_readonly."""
    files = sorted(root.glob("scripts/sql/*.sql")) + sorted(root.glob("services/*/*.sql"))
    return {r for f in files for r in granted_relations(f.read_text(errors="ignore"))}


GIT_TIMEOUT_S = 4   # each of two calls: with CENSUS_TIMEOUT_S, less than the session-start hook's own limit
_GRANT_PATH = re.compile(r"scripts/sql/[^/]+\.sql|services/[^/]+/[^/]+\.sql")


class MainUnread(RuntimeError):
    """git could not read the grant files on origin/main. That is no answer, not a clean one."""


def named_on_main(root: Path = ROOT) -> set[str]:
    """named_anywhere() for the files on origin/main. The database is live, and a worktree is as old as its branch, so the
    worktree's files called a grant unnamed that main had named (issue #5873). As fresh as the last fetch in any worktree."""
    def git(*args: str, stdin: bytes = b"") -> bytes:
        return subprocess.run(["git", "-C", str(root), *args], input=stdin, capture_output=True, check=True, timeout=GIT_TIMEOUT_S).stdout

    try:
        listing = git("ls-tree", "-r", "-z", "--full-tree", "refs/remotes/origin/main", "--", "scripts/sql", "services")
        entries = [e.partition("\t") for e in listing.decode("utf-8", "replace").split("\0")]
        blobs = [meta.split()[2] for meta, _, path in entries if _GRANT_PATH.fullmatch(path)]
        data = git("cat-file", "--batch", stdin="\n".join(blobs).encode() + b"\n") if blobs else b""
    except (subprocess.SubprocessError, OSError) as exc:
        raise MainUnread(_failure_text(exc)) from exc
    if not blobs:
        raise MainUnread("origin/main has no grant files")
    named: set[str] = set()
    at = 0
    for _ in blobs:                             # "<id> blob <size>\n<text>\n", one after the other
        head_end = data.index(b"\n", at)
        size = int(data[at:head_end].split()[2])
        named |= set(granted_relations(data[head_end + 1:head_end + 1 + size].decode("utf-8", "ignore")))
        at = head_end + size + 2
    return named


def rule_for(full_name: str) -> tuple[str, str]:
    """(rule name, pattern) a column is swept with."""
    if full_name in TRANSCRIPT_COLUMNS:
        return "real-keys-only", KEY_RE_STRUCTURAL
    if full_name in STORED_JSON_COLUMNS:
        return "stored-json", KEY_RE_STORED_JSON
    return "strict", KEY_RE


def open_paths_of(rel: str, column: str) -> tuple[tuple[str, ...], ...]:
    """The key paths in this column that hold an arm Orion may see (OPEN_EXPERIMENTS in the registry, issue #5249)."""
    return REGISTRY.open_paths().get(rel.split(".", 1)[-1], {}).get(column, ())


def swept_text(rel: str, column: str) -> str:
    """The column as text, without its open paths. Only a row that names such a path is parsed, so an odd row elsewhere cannot
    break the sweep. A row that cannot be parsed raises, and the column is then "unswept", not clean. The path is taken out only when it holds
    one plain word (a string can hold JSON of its own) and jsonb dropped no key: a json column keeps a repeated key, and Orion can read both."""
    keys = "'\"[[:space:]]*:'"
    text = f"{column}::text"
    for path in open_paths_of(rel, column):
        parent, at = path[-2] if len(path) > 1 else path[-1], f"'{{{','.join(path)}}}'"
        text = (f"CASE WHEN position('\"{parent}\"' in {text}) = 0 THEN {text} "
                f"WHEN jsonb_typeof(({text})::jsonb #> {at}) = 'string' AND ({text})::jsonb #>> {at} ~ '^[a-z_]{{1,40}}$' "
                f"AND regexp_count({text}, {keys}) = regexp_count(({text})::jsonb::text, {keys}) "
                f"THEN (({text})::jsonb #- {at})::text ELSE {text} END")
    return text


def section_sql(col: tuple[str, ...], *, full: bool = False, patient: bool = False) -> str:
    """One column's sweep: a "#rows|N" line (how many rows were read), then "key|count" per arm-shaped key.
    Rows read: the last day (its newest 5000) plus 2000 random rows from a 1% page sample of the whole table (a view: 2000 arbitrary
    rows), or every row with full=True. A table over 1 GB ("heavy": Orion's turn records, several GB of large JSON)
    gets its newest rows by the time column (col[5]: 300 to 5000, by NEWEST_BYTES) plus 300 sampled rows, and a longer
    timeout: a time filter there is a full scan. "#rows" counts row reads: a row in both the recent and the sampled set counts twice.
    The sample picks its rows first and reads the column after: a large value lies outside its row, and reading it for
    rows that are then dropped was half of the disk reads. patient=True (a second try) gives the longer timeout."""
    rel, name, tcol, kind = col[:4]
    heavy = len(col) > 4 and col[4] == "heavy"
    text = swept_text(rel, name)
    if full:
        src = f"SELECT {text} AS t FROM {rel}"
    elif heavy:
        # The newest rows by the time column (its index, no scan) plus 300 more.
        # TABLESAMPLE works on a table only. A view (the arm-stripped turn records) uses LIMIT instead.
        newest = int(col[5]) if len(col) > 5 and col[5] else 300
        recent = (f"(SELECT {text} AS t FROM (SELECT {name} FROM {rel} ORDER BY {tcol} DESC LIMIT {newest}) r)"
                  if tcol else "(SELECT NULL::text AS t WHERE false)")
        if kind == "table":
            sample = (f"(SELECT {text} AS t FROM (SELECT {name} FROM {rel} TABLESAMPLE SYSTEM (1) "
                      "ORDER BY random() LIMIT 300) x)")
        else:
            sample = f"(SELECT {text} AS t FROM {rel} LIMIT 300)"
        src = f"{recent} UNION ALL {sample}"
    else:
        recent = (f"(SELECT {text} AS t FROM (SELECT {name} FROM {rel} WHERE {tcol} >= now() - interval '1 day' "
                  f"ORDER BY {tcol} DESC LIMIT 5000) r)"
                  if tcol else "(SELECT NULL::text AS t WHERE false)")
        whole = (f"(SELECT {text} AS t FROM (SELECT {name} FROM {rel} TABLESAMPLE SYSTEM (1) ORDER BY random() LIMIT 2000) x)"
                 if kind == "table" else f"(SELECT {text} AS t FROM {rel} LIMIT 2000)")
        src = f"{recent} UNION ALL {whole}"
    rx = rule_for(f"{rel}.{name}")[1]
    timeout = "0" if full else f"'{(HEAVY_TIMEOUT_S if heavy or patient else SECTION_TIMEOUT_S) - 5}s'"
    return (f"SET statement_timeout = {timeout};\n"
            f"WITH s AS ({src}) SELECT '#rows', count(*) FROM s UNION ALL "
            f"SELECT m[1], count(*) FROM s, LATERAL regexp_matches(s.t, '{rx}', 'g') m "
            f"WHERE NOT (m[1] = 'arm' AND m[2] = '\"self_inquiry\"') GROUP BY 1;\n")


def _run_section(sql: str, *, full: bool = False) -> tuple[bool, list[str]]:
    """(finished, output lines). A timeout or an error is "not finished"; it never raises."""
    try:
        out = subprocess.run(PSQL + ["-At", "-v", "ON_ERROR_STOP=1", "-f", "-"], input=sql, capture_output=True,
                             text=True, timeout=FULL_SECTION_TIMEOUT_S if full else HEAVY_TIMEOUT_S + 30)
    except (subprocess.SubprocessError, OSError):
        return False, []
    return out.returncode == 0, [line.strip() for line in out.stdout.splitlines() if line.strip() and "|" in line]


_TAKEN = None


def _taken_columns(text: str):
    """Load the query-tree reader from the script next to this one, without putting scripts/ on the path."""
    global _TAKEN
    if _TAKEN is None:
        path = Path(__file__).resolve().parent / "pg_query_target.py"
        spec = importlib.util.spec_from_file_location("pg_query_target", path)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        _TAKEN = mod.taken_columns
    return _TAKEN(text)


def _merge_taken(dst: dict[int, set[int] | None], src: dict[int, set[int] | None]) -> None:
    for relid, cols in src.items():
        if relid in dst and dst[relid] is None:
            continue
        if cols is None:
            dst[relid] = None
        else:
            dst.setdefault(relid, set()).update(cols)


def fold_target_list(hidden: list[str], uncovered: list[str], rows: list[str]) -> tuple[list[str], list[str], int]:
    """Add HIDDEN columns a closed base's output list leaves out, and drop that base from UNCOVERED.

    The third value is how many view trees parsed. A row the fake does not understand is ignored,
    so a missing target-list read leaves the paired path as it was and counts zero. A tree that
    does not parse leaves that view's UNCOVERED line in place and does not count.
    """
    views: dict[str, dict] = {}
    for row in rows:
        parts = row.split("|")
        if len(parts) < 4 or parts[0] not in ("a", "c"):
            continue
        slot = views.setdefault(parts[1], {"label": parts[2], "actions": [], "cols": []})
        if parts[0] == "a":
            slot["actions"].append("|".join(parts[3:]))
        elif len(parts) == 7:
            slot["cols"].append(parts[3:])
    if not views:
        return list(hidden), list(uncovered), 0
    extra: list[str] = []
    assessed: dict[str, set[str]] = {}
    parsed_views = 0
    for slot in views.values():
        taken: dict[int, set[int] | None] = {}
        parsed = False
        for blob in slot["actions"]:
            try:
                text = base64.b64decode("".join(blob.split()), validate=True).decode("utf-8")
                _merge_taken(taken, _taken_columns(text))
            except Exception:
                continue
            parsed = True
        if not parsed:
            continue
        parsed_views += 1
        shown: set[str] = set()
        for table, attnum, attname, relid in slot["cols"]:
            try:
                rel = int(relid)
                att = int(attnum)
            except ValueError:
                continue
            if rel not in taken:
                continue
            shown.add(table)
            cols = taken[rel]
            if cols is not None and att not in cols:
                extra.append(f"public.{table}.{attname}")
        assessed.setdefault(slot["label"], set()).update(shown)
    out_hidden = sorted(set(hidden) | set(extra))
    out_uncovered = []
    mark = " (closed bases not assessed: "
    for line in uncovered:
        if mark not in line:
            out_uncovered.append(line)
            continue
        label, rest = line.split(mark, 1)
        if not rest.endswith(")"):
            out_uncovered.append(line)
            continue
        names = [name.strip() for name in rest[:-1].split(",") if name.strip()]
        left = [name for name in names if name not in assessed.get(label, ())]
        if not left:
            continue
        if left == names:
            out_uncovered.append(line)
        else:
            out_uncovered.append(f"{label}{mark}{', '.join(left)})")
    return out_hidden, out_uncovered, parsed_views


def sweep(cols: list[tuple[str, ...]], run_section: Callable[..., tuple[bool, list[str]]] = _run_section,
          *, full: bool = False, workers: int = 6, detail: list[str] | None = None) -> tuple[list[str], list[str], int, int]:
    """(findings, unswept, rows read, columns retried). One psql call per column, a few at a time,
    so one slow column costs only itself: what the others found is kept. detail collects one line per column.
    A column that does not finish is tried once more, by itself and with a longer limit (SWEEP_BUDGET_S), before it
    counts as unswept. --full does not retry: that pass already has hours. The retry count stays on the line either way, so a pass after a miss
    is not silent."""
    detail = [] if detail is None else detail
    found: list[str] = []
    rows_read = 0
    began = time.monotonic()
    no_time: dict[str, str] = {}

    def record(col, ok: bool, lines: list[str]) -> bool:
        nonlocal rows_read
        name = f"{col[0]}.{col[1]}"
        if not ok:
            return False
        rows, keys = 0, []
        for line in lines:
            key, n = line.rsplit("|", 1)
            if key == "#rows":
                rows += int(n or 0)
            elif (name, key) in ALLOWED_KEYS:
                keys.append(f"{key}:{n}(allowed)")
            else:
                keys.append(f"{key}:{n}")
                found.append(f"{name} key {key} ({n} matches)")
        rows_read += rows
        left_out = ''.join(f" open_path={'.'.join(p)}" for p in open_paths_of(col[0], col[1]))
        # Which column "newest" went by: the check picks it by name or index, so a wrong pick has to show.
        by = "" if full else f" newest_by={col[2] or 'none (no usable time column: sampled rows only)'}"
        detail.append(f"{name} rule={rule_for(name)[0]} rows={rows} keys={','.join(keys) or 'none'}{left_out}{by}")
        return True

    def run_pass(batch: list[tuple[str, ...]], pass_workers: int, again: bool = False) -> list[tuple[str, ...]]:
        if not batch:
            return []
        failed: list[tuple[str, ...]] = []

        def one(col):
            left = SWEEP_BUDGET_S - (time.monotonic() - began)
            patient = again and left >= HEAVY_TIMEOUT_S
            if not full and left < (HEAVY_TIMEOUT_S if col[4:5] == ("heavy",) else SECTION_TIMEOUT_S):
                no_time.setdefault(f"{col[0]}.{col[1]}", "no time left for a second try" if again else "no time left to read it")
                return col, (False, [])
            return col, run_section(section_sql(col, full=full, patient=patient), full=full)

        with ThreadPoolExecutor(max_workers=max(1, pass_workers)) as pool:
            for col, (ok, lines) in pool.map(one, batch):
                if not record(col, ok, lines):
                    failed.append(col)
        return failed

    failed = run_pass(list(cols), workers)
    retried = 0
    if failed and not full:
        # A column the first pass had no time to start has nothing to retry: the time left only shrinks.
        unread = [col for col in failed if f"{col[0]}.{col[1]}" in no_time]
        again = [col for col in failed if col not in unread]
        retried = len(again)
        failed = unread + run_pass(again, 1, again=True)
    # Different faults for whoever fixes it: too slow twice, never tried again, or never read.
    names = [f"{col[0]}.{col[1]}" for col in failed]
    unswept = [f"{name} ({no_time[name]})" if name in no_time else name for name in names]
    for name, said in zip(names, unswept):
        detail.append(f"{name} rule={rule_for(name)[0]} rows=unknown unswept{said[len(name):]}")
    return found, sorted(unswept), rows_read, retried


# Shorter than the session-start hook timeout, so a stalled census raises here and the hook
# prints its failure line. The content sweep keeps the longer per-query bounds.
CENSUS_TIMEOUT_S = 8


def _psql(query: str, timeout: int = 120) -> list[str]:
    out = subprocess.run(PSQL + ["-At", "-c", query], capture_output=True, text=True, check=True, timeout=timeout)
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def _attempt(column: str) -> str | None:
    """Really try to read one "schema.table.column" as orion_readonly. None: it was read. Else the error. No value leaves psql: it counts."""
    rel, name = column.split(".", 2)[:2], column.split(".", 2)[2]
    out = subprocess.run(PSQL + ["-At", "-v", "ON_ERROR_STOP=1", "-c", "SET ROLE orion_readonly", "-c",
                                 f"SELECT count({name}) FROM {'.'.join(rel)}"], capture_output=True, text=True, timeout=120)
    return None if out.returncode == 0 else (out.stderr.strip().splitlines() or ["no error text"])[0][:200]


def problems(read: Callable[[str], list[str]] = _psql, run_section: Callable[..., tuple[bool, list[str]]] = _run_section,
             named: set[str] | None = None, *, full: bool = False, stats: dict | None = None,
             attempt: Callable[[str], str | None] | None = None) -> list[tuple[str, str]]:
    """[(kind, text)], most serious kind first."""
    attempt = attempt or (_attempt if read is _psql else lambda _column: "permission denied")
    blind = read(ARM_COLUMNS_SQL)
    out: list[tuple[str, str]] = [("arm_column", f"orion_readonly can read {c}") for c in blind if c not in KNOWN_OPEN]
    cols = [tuple((r.split("|") + [""] * 6)[:6]) for r in read(JSON_COLS_SQL)]
    detail: list[str] = []
    found, unswept, rows_read, retried = (
        sweep(cols, run_section, full=full, detail=detail) if cols else ([], [], 0, 0))
    if stats is not None:
        hidden, uncovered, assessed = fold_target_list(
            read(HIDDEN_COLUMNS_SQL), read(UNCOVERED_SQL), read(TARGET_LIST_SQL))
        stats.update(columns=len(cols), rows=rows_read, detail=detail, hidden=hidden, uncovered=uncovered,
                     retried=retried, assessed=assessed, known_open=[c for c in blind if c in KNOWN_OPEN])
    out += [("arm_key", f"orion_readonly can read an arm key: {f}") for f in found]
    looked_at = open_columns_on_file()
    out += [("new_column", f"orion_readonly can read public.{c} and nobody has said it is not blind. "
                           f"Add it to {OPEN_COLUMNS_FILE.relative_to(ROOT)}, or close the table")
            for c in read(OPEN_COLUMNS_SQL) if c.split(".", 1)[1] not in looked_at.get(c.split(".", 1)[0], ())]
    out += [("owner_rights_function", f"orion_readonly can call {f}, which reads with its owner's rights (SECURITY DEFINER). "
                                      "Revoke EXECUTE from PUBLIC and orion_readonly, or make it SECURITY INVOKER")
            for f in read(DEFINER_SQL)]
    readable = set(read(READABLE_SQL))
    for view, sql in row_mark_queries():
        if view in readable:
            try:
                out += [("row_mark", f"{view} shows {line}, which tells an experiment's arm") for line in read(sql)]
            except (subprocess.SubprocessError, OSError) as exc:
                out.append(("row_mark", f"{view} could not be checked for what tells an arm ({_failure_text(exc)})"))
    if read(DEFAULT_ACL_SQL) != ["0"]:
        out.append(("default_grant", "a default privilege grants every new public table to orion_readonly"))
    out += [("table_reopened", f"orion_readonly can read {t}; the stripped view is the read")
            for t in CLOSED_TABLES if t in readable]
    # After arm_key on purpose. While the public tables still hold keys, that kind stays first.
    out += [("view_unstripped", f"the live view does not strip {c}") for c in read(VIEW_STRIP_SQL)]
    for f in GRANT_FILES:
        out += [("grant_missing", f"orion_readonly cannot read {r} ({f.name})")
                for r in granted_relations(f.read_text()) if r not in readable]
    # A table with one open column is "readable" above, so a grant that lost some of its columns needs its own look.
    by_file = {f"{rel}.{col}": f for f in GRANT_FILES for rel, col in granted_columns(f.read_text()) if rel in readable}
    if by_file:
        closed = set(read(closed_columns_sql(c.rsplit(".", 1) for c in by_file)))
        out += [("grant_column_missing", f"orion_readonly cannot read {c} ({f.name})") for c, f in by_file.items() if c in closed]
    out += [("scope_view_ungranted",
             f"orion_readonly cannot read {v}; an ungranted orion_scope view is not coverage. "
             f"fix: GRANT SELECT ON {v} TO orion_readonly")
            for v in read(UNGRANTED_SCOPE_SQL)]
    named = named_anywhere() if named is None else named
    out += [("unnamed_grant", f"orion_readonly can read {r}, but no grant file names it")
            for r in sorted(readable - named - PUBLIC_BY_EXTENSION)]
    timeout_rows = read(ROLE_TIMEOUT_SQL)
    has_timeout = False
    for row in timeout_rows:
        if row.startswith("statement_timeout="):
            ms = _parse_timeout_ms(row.split("=", 1)[1])
            if ms is not None and ms >= 1.0:
                has_timeout = True
                break
    if not has_timeout:
        got = timeout_rows[0] if timeout_rows else "unset"
        out.append(("no_statement_timeout",
                    f"orion_readonly has no positive statement_timeout ({got}); apply "
                    "scripts/sql/2026-12-20_set_orion_readonly_statement_timeout.sql"))
    # The fallback view's text is plain, so the JSON arm sweep never sees it. kind is a bare
    # string any publisher sets, and correlation_id is stored as text. Once the view is readable,
    # a body marker in error, kind, or correlation_id, a null created_at_ts, a value over the
    # 300-character bound, or a live definition that is not the pinned view fails here. Before
    # the view exists, grant_missing already fired and these queries are not run.
    if "public.bus_fallback_log_meta" in readable:
        leaked = read(FALLBACK_TEXT_SQL)
        if leaked != ["0"]:
            out.append(("fallback_text",
                        "bus_fallback_log_meta holds a body marker, a null time, or an error over 300 characters "
                        f"(count={leaked[0] if leaked else 'none'})"))
        defined = read(FALLBACK_VIEW_SQL)
        if defined != ["ok"]:
            out.append(("fallback_view",
                        "the live bus_fallback_log_meta definition is not the pinned view "
                        f"({defined[0] if defined else 'none'})"))
    # Each pinned view reads on its own guard (Orion's review of PR #5586, question 1). A statement that
    # fails here is that view's finding, so a slow personality_choice read (issue #5584) no longer
    # ends the run as db_unreadable before the naming view is checked.
    for kind, view, sql in (("choice_view", CHOICE_VIEW, CHOICE_VIEW_SQL), ("naming_view", NAMING_VIEW, NAMING_VIEW_SQL),
                            ("reading_view", READING_VIEW, READING_VIEW_SQL), ("reading_values", READING_VIEW, READING_VALUES_SQL)):
        if view not in readable:
            continue
        try:
            shape = read(sql)
        except (subprocess.SubprocessError, OSError) as exc:
            out.append((kind, f"the live {view} could not be checked ({_failure_text(exc)})"))
            continue
        if shape != ["ok"]:
            out.append((kind, f"the live {view} is not what its grant file says "
                              f"({shape[0] if shape else 'none'})"))
    for hidden, view, window in BLIND_WINDOWS:
        if hidden.rsplit(".", 1)[0] in readable:
            out.append(("blind_mark", f"orion_readonly can read {hidden}; only {view} may show it, once its window closes"))
        if view in readable:
            answer = (read(blind_window_sql(view, window)) or [""])[0].split("|")
            state, shown, stored = answer if len(answer) == 3 else ("unread", "unknown", "unknown")
            if state == "unread" or (state == "closed" and shown != "0"):
                out.append(("blind_mark", f"{view} shows {shown} rows before its window has closed"))
            elif state == "open" and shown != stored:
                out.append(("blind_mark", f"{view} still hides rows after its window closed ({shown} of {stored})"))
    for table, view, column, window in MODE_WINDOWS:
        if table in readable:
            out.append(("blind_mark", f"orion_readonly can read {table}.{column}; only {view} may show it"))
        if view in readable:
            answer = (read(mode_window_sql(view, column, window)) or [""])[0].split("|")
            state, shown, stored = answer if len(answer) == 3 else ("unread", "unknown", "unknown")
            if state == "unread" or (state == "hidden" and shown != "0"):
                out.append(("blind_mark", f"{view}.{column} shows {shown} values while the comparison of modes runs"))
            elif state == "open" and shown != stored:
                out.append(("blind_mark", f"{view}.{column} is hidden though no comparison runs ({shown} of {stored})"))
    for table, _, view in SELF_TEST_DRAWS:
        if table in readable:
            out.append(("blind_mark", f"orion_readonly can read {table}; only {view} may show it, once a test has ended"))
        if view in readable:
            answer = (read(self_test_sql(table, view)) or [""])[0].split("|")
            early, shown, ended = answer if len(answer) == 3 else ("unread", "unknown", "unknown")
            if early != "0":
                out.append(("blind_mark", f"{view} shows {early} draws of a test that has not ended"))
            elif shown != ended:
                out.append(("blind_mark", f"{view} still hides draws of a test that has ended ({shown} of {ended})"))
    # The privilege functions above are asked about a right. This asks for the rows (Orion's review of PR #5254).
    for column in sorted({h for h, _, _ in BLIND_WINDOWS} | {f"{t}.{c}" for t, _, c, _ in MODE_WINDOWS}
                         | {f"{t}.{c}" for t, columns, _ in SELF_TEST_DRAWS for c in columns}):
        error = attempt(column)
        detail.append(f"{column} real select as orion_readonly: {'READ' if error is None else error}")
        if error is None:
            out.append(("blind_mark", f"a real select as orion_readonly reads {column}"))
        elif "permission denied" not in error and "does not exist" not in error:
            out.append(("blind_mark", f"a real select of {column} gave no clear answer: {error}"))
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


def _failure_text(exc: BaseException) -> str:
    """The database's own first line, not the docker command. A timeout's command string hides the reason."""
    stderr = getattr(exc, "stderr", None)
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", "replace")
    if isinstance(stderr, str) and stderr.strip():
        return stderr.strip().splitlines()[0][:150]
    # A timeout's text starts with the whole docker command, so the reason never fit (issue #5584).
    if isinstance(exc, subprocess.TimeoutExpired):
        return f"timed out after {exc.timeout:g}s"
    if isinstance(exc, subprocess.CalledProcessError):
        return f"psql exit {exc.returncode} with no error text"
    text = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    return text[:150]


def unnamed_grant_texts(read: Callable[[str], list[str]] | None = None, named: set[str] | None = None) -> list[str]:
    """Relations the role can read that no grant file on origin/main names. No content sweep.

    The live read gives up at CENSUS_TIMEOUT_S. A caller that passes read keeps its own.
    """
    if read is None:
        read = lambda query: _psql(query, timeout=CENSUS_TIMEOUT_S)
    readable = set(read(READABLE_SQL))
    named = named_on_main() if named is None else named
    return [f"orion_readonly can read {r}, but no grant file names it"
            for r in sorted(readable - named - PUBLIC_BY_EXTENSION)]


def main(argv: list[str] | None = None, read: Callable[[str], list[str]] = _psql,
         run_section: Callable[..., tuple[bool, list[str]]] = _run_section, named: set[str] | None = None,
         host_runs_sql_db: Callable[[], bool] = _host_runs_sql_db) -> int:
    args = argv if argv is not None else sys.argv[1:]
    line_mode, full = "--line" in args, "--full" in args
    if "--grants" in args:
        try:
            gaps = unnamed_grant_texts(read, named)
        except (subprocess.SubprocessError, OSError) as exc:
            print(f"failed reason=db_unreadable {_failure_text(exc)}")
            return 2
        except MainUnread as exc:
            print(f"failed reason=main_unreadable {exc}")
            return 2
        if not gaps:
            print("ok grants")
            return 0
        print(f"failed reason=unnamed_grant problems={len(gaps)} first={gaps[0][:160]}")
        return 1
    if line_mode and not host_runs_sql_db():
        print("skipped reason=no_sql_db_on_this_host")
        return 0
    try:
        stats: dict = {}
        found = problems(read, run_section, named, full=full, stats=stats)
    except (subprocess.SubprocessError, OSError) as exc:
        why = _failure_text(exc)
        print(f"failed reason=db_unreadable {why}" if line_mode else f"UNKNOWN could not read the live database: {why}")
        return 2
    if line_mode:
        cover = (f" columns={stats.get('columns', 0)} rows_read={stats.get('rows', 0)}"
                 f" hidden={len(stats.get('hidden', []))} uncovered={len(stats.get('uncovered', []))}"
                 f" retried={stats.get('retried', 0)} assessed={stats.get('assessed', 0)}"
                 f" known_open={len(stats.get('known_open', []))} arms_known={','.join(sorted(REGISTRY.known_arms())) or '-'}")
        print(f"ok{cover}" if not found
              else f"failed reason={found[0][0]} problems={len(found)} kinds={','.join(sorted({k for k, _ in found}))}"
                   f" first={found[0][1][:160]}{cover}")
        return 1 if found else 0
    if "--columns" in args:
        for text in stats.get("detail", []):
            print(f"COLUMN {text}")
        # No columns swept is not a clean answer either.
        bad = [t for kind, t in found if kind in LABEL_KINDS]
        clean = not bad and stats.get("columns", 0) > 0
        print(f"LABELS {'clean' if clean else 'NOT clean'}: {len(bad)} label problems, "
              f"{stats.get('columns', 0)} columns, {stats.get('rows', 0)} rows read")
    # Not a failure: what the views leave out, so a column added later is a known gap, not silence.
    for column in stats.get("hidden", []):
        print(f"HIDDEN {column} (no read view on that table shows it)")
    for row in stats.get("uncovered", []):
        print(f"UNCOVERED {row}")
    for name, how in sorted(REGISTRY.known_arms().items()):
        print(f"ARM_KNOWN {name}: {how}")
    for column in stats.get("known_open", []):
        print(f"KNOWN_OPEN {column} ({KNOWN_OPEN[column]})")
    if not found:
        print("ok orion_readonly: no arm column or arm key readable, no default grant, every grant written down "
              f"({stats.get('columns', 0)} JSON columns, {stats.get('rows', 0)} rows read)")
        return 0
    for _, text in found:
        print(f"FAIL {text}")
    for f in GRANT_FILES:
        if f.name != _NOT_BY_PASTE[0] and any(k in ("grant_missing", "grant_column_missing") and f"({f.name})" in t for k, t in found):
            print(f"apply: python3 scripts/apply_orion_readonly_grant.py {f.relative_to(ROOT)} "
                  "(if it refuses the file, Juniper must say yes first: ask her with --ask-juniper, as the file's header or the refusal says)")
    print(f"fix: {APPLY}")
    print(APPLY_NOTE)
    return 1


if __name__ == "__main__":
    sys.exit(main())

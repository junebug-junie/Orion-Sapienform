#!/usr/bin/env python3
"""Apply the hand-written SQL migrations a `git pull` brought in, before the rebuilds run.

Why: ``scripts/safe_docker_build.sh <svc> up`` refuses a service while a migration it declares
(``-- ORION-MIGRATION-REQUIRED-BY: <svc>``) is unapplied. A pull that carries a new migration
starts the post-merge rebuilds at once, so the consumers were refused before anyone could apply
it (Juniper, 2026-10-15: "the second I git pull i cant run that migration ... happens all the
time"). She asked for this step to run inside the pull, before the rebuilds.

``scripts/rebuild_services_from_git_diff.sh`` calls this with the changed
``services/orion-sql-db/*.sql`` paths.

WHERE IT RUNS -- the same place a live deploy may run from, and only there:
  * the primary checkout (not a linked worktree), on ``main``, clean, HEAD == ``origin/main``
    (safe_docker_build.sh's deploy rule; a pull on a feature branch must never write to the
    live database). ``--dry-run`` skips this check: it writes nothing.
  * a host with the database: the classifier lists migrations only where the host's service list
    includes orion-sql-db (circe gets none), and the default apply command execs into the local
    ``orion-athena-sql-db`` container, which must be running (this is what stops hosts with no
    service list, e.g. hecate).

WHAT IT APPLIES -- a changed file the drift checker (orion/sql_migration_drift.py, the same check
the deploy gate runs) reads as NOT APPLIED (MISSING), and only when ALL of these hold:
  * not a ``*_rollback.sql`` file, no ``-- DESTRUCTIVE`` header line, no NOT-A-MIGRATION marker;
  * a valid ``-- ORION-MIGRATION-REQUIRED-BY:`` header (services or ``none <reason>``);
  * ``drift.auto_apply_refusals`` is empty: every statement is on the additive-DDL allowlist
    (CREATE TABLE/INDEX/SEQUENCE, ALTER TABLE ADD COLUMN/ADD CONSTRAINT/SET DEFAULT, COMMENT ON,
    INSERT ... VALUES ... ON CONFLICT DO NOTHING, own balanced BEGIN/COMMIT) and the rest of it is
    inert: no function call that could run per existing row, no GENERATED, CASCADE, EXECUTE,
    SELECT, SET, quoted identifier, DO/function body or psql meta-command; and on a table that
    already exists live, indexes are CONCURRENTLY and constraints NOT VALID (no long write lock);
  * its header does not name a script to apply it through (``-- ORION-MIGRATION-APPLY-WITH:``, or
    an apply verb right before the path; a script merely mentioned in prose does not count),
    and no marker error.
Every other file is left alone with the reason. APPLIED files are skipped. DATA/CONDITIONAL files
(the schema cannot show whether they ran) are never auto-applied.

ORDER AND STOPS: the order the files landed on main, then filename (the checker replays them so). A file that needs a human (refused, DESTRUCTIVE, or one whose live
state cannot be verified) and a failed apply hold the later files that depend on them: a later file
that uses a table, index or sequence the held file touches, or the other way round, or that names the
held file. An unrelated file still runs (2026-12-23: an index that timed out held an unrelated column
for another service, and both services stayed refused). A held file holds in the same way. A file
whose reach cannot be read from its text holds every later file: DESTRUCTIVE, EXECUTE, a call that
can run anything, a psql meta-command, or a statement this module does not know. So does a backup that
outlasts the wait. Rollback, APPLIED and superseded files hold nothing, and neither does a DESTRUCTIVE
file whose own drops and renames are all live, once every earlier file that makes what it drops is done. The schema cannot show whether a DESTRUCTIVE file ran when it
changes data, when it drops and creates the same object, when it has a statement that does anything but
create, drop, rename or comment, or when an applied later file made a dropped object again. So the first run that sees such
a file done writes one DONE line in the durable log, with a hash of the file's text. From then on that text
counts as applied, whatever later files make again. A SEEN line records that a run saw what such a file drops
live, so that its later absence means the drop ran, and not that the file that makes the object has not.

FILES THAT ARE NOT IN THIS RUN: a file also waits for a file that landed on main before it, is not
applied, and is not in this run's list. Otherwise the next run, whose list no
longer has the stuck file, would apply the held one out of order. Such a file holds when both use the
same table, index or sequence, when the later file names it, or when the durable log says an earlier run
held this file behind it. The log rule is the only one for a file whose live state the schema cannot
show: most of those ran long ago. So a held file logs one HELD line for every file it waits for, and a DONE
line for that file ends the hold. An old unapplied file with an unreadable reach holds only by these
rules, so it cannot stop every pull for good.

INDEX-ONLY FILES: a file that is nothing but ``CREATE [UNIQUE] INDEX CONCURRENTLY IF NOT EXISTS`` can
safely run again. So a lock timeout is retried behind any blocker, not only a backup, and an INVALID
leftover of an interrupted build is dropped first (``DROP INDEX CONCURRENTLY``): only an index this
file creates, on the table and in the schema this file names, that is invalid right now, that no session is building,
and that no constraint uses. After the last failed try the leftover is dropped too.

CATCH-UP: ``--unapplied-for <svc> ...`` prints the files the deploy gate refuses those services for, and the
files those wait for that this step may apply. ``--with-reason`` adds what each one waits for. The
rebuild script adds them to the pull's own list, so a file that failed in an earlier pull is tried
again with the service that needs it, and ``--services`` finishes a failed pull in one command.

HOW: ``psql -X -v ON_ERROR_STOP=1`` with ``lock_timeout=10s`` (a pg_dump backup can hold locks for
minutes; fail fast rather than hang the pull) and a 15 min statement_timeout backstop, inside
``--single-transaction`` unless the file has CREATE INDEX CONCURRENTLY or its own BEGIN/COMMIT.
The exact text that was scanned is what psql receives. After applying, the live state is read
again; a file only counts as applied when the checker agrees. Every decision that is not a plain
skip is appended to the durable log.

BACKUPS (incident 2026-10-17 ~03:56 UTC: the nightly pg_dump held AccessShareLocks for ~45 min, the
apply of manual_migration_vision_motion_story_strip_v2.sql hit lock_timeout, and its consumers stayed
refused until it was applied by hand). lock_timeout is never raised. Instead:
  * before each file, a read-only look at pg_stat_activity for a backup session
    (application_name pg_dump / pg_dumpall, on this database, inside a transaction -- an idle
    orphaned backend holds no locks). While one runs, wait: poll every 30 s with a progress line,
    at most ORION_MIGRATION_BACKUP_MAX_WAIT_S in total for the run, counted from the first wait
    (default 5400 = 90 min; ``--max-backup-wait``; 0 = never wait, so a running backup fails the
    file at once). Past that the file fails and holds the rest, as a failed apply does. If the
    look itself fails, apply anyway (lock_timeout still bounds it), as before this step existed.
  * while psql runs, a watcher reads pg_blocking_pids() for the apply session (application_name
    ``orion-post-pull-migrate-<pid>``). A lock_timeout failure is retried (3 times, backoff
    30/60/120 s, each after waiting for the backup again) ONLY when every blocker seen was a backup
    and the file ran in a single transaction (a failure rolled all of it back), or when the file is
    index-only (above). Any other failure, including a lock_timeout behind a non-backup session,
    fails. The FAILED line names the blocker: application, user, state, transaction age, never its query.
  * ``--defer-if-backup`` (the rebuild script's first pass) never waits: a file that would wait or
    retry is DEFERRED with every later file, exit 3. The rebuild script then rebuilds everything
    else, runs this again without the flag (the wait), and re-runs the rebuild of the deferred
    files' consumers that failed (the deploy gate refused them) once the files are applied.
Every wait, retry and deferral is appended to the durable log.

ENV
    ORION_POST_PULL_APPLY_MIGRATIONS=0   kill switch (default on); nothing is applied, report only
    ORION_APPLIED_MIGRATIONS_LOG         log path (default ~/.orion/applied_migrations.log)
    ORION_MIGRATION_APPLY_PSQL           psql command prefix replacing the docker exec (tests point
                                         it at a scratch server; it also skips the container check)
    ORION_PG_HOST/PORT/USER/PASSWORD/DB  read-only live-state connection (as the checker); USER and
                                         DB also pick the role/database the default command writes
    ORION_MIGRATION_BACKUP_MAX_WAIT_S    longest total wait for a running backup (default 5400);
                                         ``--max-backup-wait`` overrides it
    (an ORION_MIGRATION_APPLY_PSQL that runs ``docker exec`` must pass ``-e PGAPPNAME`` for the
    blocker watch to find the apply session; without it no blocker is seen and nothing is retried)

Exit: 0 = nothing left that this step should have applied; 1 = a file was refused, held, failed,
or did not verify; 2 = not allowed here, or live state UNKNOWN (no answer is not "applied");
3 = (``--defer-if-backup`` only) nothing failed, but a backup is running and files were deferred. The
caller runs the rebuilds regardless; the deploy gate still refuses every service whose migration
is not applied.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from orion import sql_migration_drift as drift  # noqa: E402
from check_sql_migrations_applied import open_connection  # noqa: E402

TAG = "post-pull migrations"
KILL_SWITCH = "ORION_POST_PULL_APPLY_MIGRATIONS"
LOCK_TIMEOUT = "10s"
STATEMENT_TIMEOUT = "15min"
PGOPTIONS = f"-c lock_timeout={LOCK_TIMEOUT} -c statement_timeout={STATEMENT_TIMEOUT}"
APPLY_TIMEOUT_S = 20 * 60

# A running backup (2026-10-17 incident). Never raise lock_timeout; wait for the backup instead.
# pg_basebackup is not here: it takes no relation locks, so it can never block an apply.
BACKUP_APP_NAMES = ("pg_dump", "pg_dumpall")
MAX_WAIT_ENV = "ORION_MIGRATION_BACKUP_MAX_WAIT_S"
DEFAULT_MAX_WAIT_S = 90 * 60
BACKUP_POLL_S = 30.0
RETRY_BACKOFF_S = (30.0, 60.0, 120.0)   # one entry per retry after a backup-blocked lock timeout
WATCH_INTERVAL_S = 1.0                  # blocker watcher poll; lock_timeout gives it ~10 polls
APP_NAME = f"orion-post-pull-migrate-{os.getpid()}"
LOCK_TIMEOUT_TEXT = "canceling statement due to lock timeout"
EXIT_DEFERRED = 3

# Read-only. Backup sessions that can hold locks in this database. Only sessions inside a
# transaction: a running pg_dump keeps its snapshot transaction open for the whole dump, while an
# idle (e.g. orphaned, see scripts/backup/orion_backup_databases.py) backend holds no locks.
BACKUP_SQL = (
    "SELECT pid, application_name, "
    "coalesce(extract(epoch FROM now() - backend_start)::bigint, 0) "
    "FROM pg_stat_activity WHERE application_name = ANY(%s) AND pid <> pg_backend_pid() "
    "AND datname = current_database() AND xact_start IS NOT NULL ORDER BY pid"
)
# Read-only. Who blocks the apply session right now (its application_name is APP_NAME). Never the query text.
BLOCKER_SQL = (
    "SELECT DISTINCT b.pid, coalesce(b.application_name, ''), coalesce(b.usename, ''), coalesce(b.state, ''), "
    "coalesce(extract(epoch FROM now() - b.xact_start)::bigint, 0) "
    "FROM pg_stat_activity w CROSS JOIN LATERAL unnest(pg_blocking_pids(w.pid)) AS bp(pid) "
    "JOIN pg_stat_activity b ON b.pid = bp.pid WHERE w.application_name = %s"
)
# Read-only. INVALID leftovers of an interrupted CONCURRENTLY build that may be dropped: not being built by any
# session, and not behind a constraint. One row per (index, schema, table) asked about. An index is in its table's schema.
LEFTOVER_SQL = (
    "SELECT quote_ident(n.nspname) || '.' || quote_ident(c.relname), "
    "EXISTS (SELECT 1 FROM pg_stat_progress_create_index p WHERE p.index_relid = c.oid OR p.relid = t.oid), "
    "EXISTS (SELECT 1 FROM pg_constraint k WHERE k.conindid = c.oid) "
    "FROM unnest(%s::text[], %s::text[], %s::text[]) AS w(index_name, schema_name, table_name) "
    "JOIN pg_namespace n ON n.nspname = w.schema_name "
    "JOIN pg_class c ON c.relname = w.index_name AND c.relkind = 'i' AND c.relnamespace = n.oid "
    "JOIN pg_index i ON i.indexrelid = c.oid AND NOT i.indisvalid "
    "JOIN pg_class t ON t.oid = i.indrelid AND t.relname = w.table_name AND t.relnamespace = n.oid ORDER BY 1"
)
_INDEX_ONLY = re.compile(r"^create (?:unique )?index concurrently if not exists ", re.I)


@dataclass
class Item:
    rel: str
    name: str
    text: str
    action: str = "skip"         # apply | skip | refuse | operator
    reason: str = ""
    manual: str = ""             # manual command to print, "" when none is safe to print
    holds: bool = False          # a human must act on this before any later file is applied
    no_txn: list[str] = field(default_factory=list)
    indexes: list[tuple[str, str, str]] = field(default_factory=list)  # index_only(): of an index-only file, else []
    outcome: str = ""            # applied | failed | held | would-apply | unverified


def enabled(env=os.environ) -> bool:
    return env.get(KILL_SWITCH, "1").strip().lower() not in ("0", "false", "no", "off")


def log_path(env=os.environ) -> Path:
    return Path(env.get("ORION_APPLIED_MIGRATIONS_LOG") or Path.home() / ".orion" / "applied_migrations.log")


def max_backup_wait(env=os.environ) -> float:
    raw = env.get(MAX_WAIT_ENV, "").strip()
    try:
        return max(0.0, float(raw)) if raw else float(DEFAULT_MAX_WAIT_S)
    except ValueError:
        return float(DEFAULT_MAX_WAIT_S)


def default_psql(env=os.environ) -> list[str]:
    """docker exec into the database container, writing the same role/database the read uses.

    ``-u postgres``: the container accepts a local postgres login only from the postgres OS user
    (pg_hba ``local all postgres peer``, live 2026-12-12). Plain docker exec is root and is refused."""
    return ["docker", "exec", "-u", "postgres", "-i", "-e", f"PGOPTIONS={PGOPTIONS}", "-e", f"PGAPPNAME={APP_NAME}",
            drift.SQL_DB_CONTAINER, "psql", "-U", env.get("ORION_PG_USER", "postgres"), "-d", env.get("ORION_PG_DB", "conjourney")]


def psql_prefix(env=os.environ) -> list[str]:
    raw = env.get("ORION_MIGRATION_APPLY_PSQL", "").strip()
    return shlex.split(raw) if raw else default_psql(env)


def index_only(text: str) -> list[tuple[str, str, str]]:
    """(index, schema, table) for each statement when the file is ONLY CREATE INDEX CONCURRENTLY IF NOT EXISTS,
    else []. Such a file can run again from the top at any point."""
    out: list[tuple[str, str, str]] = []
    for st in drift.split_statements(text):
        m = drift._CREATE_INDEX.match(st.text)
        if st.bodies or not m or not _INDEX_ONLY.match(st.text):
            return []
        schema = m["table"].split(".")[0].lower() if "." in m["table"] else "public"
        out.append((drift._bare(m["name"]), schema, drift._bare(m["table"])))
    return out


# ---- which later files a stuck file holds

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")
# Statements whose reach is what their words say. Anything else can touch objects the text does not name.
_READABLE = re.compile(
    r"^(?:begin|commit|end|start transaction|create (?:unlogged )?table|create (?:unique )?index|create sequence|"
    r"alter table|alter index|alter sequence|drop table|drop index|drop sequence|insert into|update|delete from|"
    r"truncate|comment on|grant|revoke|set local lock_timeout)\b", re.I)
_REACHES_ANYWHERE = re.compile(r"\b(?:execute|call|perform|cascade|on all \w+ in schema)\b", re.I)
# Calls that touch only what the statement names. Any other call can read or write anything.
_PLAIN_CALLS = frozenset("""
    coalesce nullif greatest least length lower upper trim btrim concat replace split_part substring substr left right md5
    round floor ceil abs count sum min max avg row_number rank array_agg string_agg unnest generate_series cardinality
    array_length gen_random_uuid clock_timestamp current_setting to_char to_timestamp to_jsonb to_json date_trunc extract
    jsonb_build_object json_build_object jsonb_build_array jsonb_agg jsonb_typeof jsonb_array_length jsonb_array_elements
    jsonb_array_elements_text jsonb_set make_interval nextval currval setval
    """.split())
_NOT_CALLS = frozenset("""
    as from select where when then else any all some over filter by conflict set using on join lateral with returning
    range list hash column columns add end case like is between union except intersect partition of
    exists cast array row rows if do nothing
    """.split())
# A sequence is named inside a string: nextval('s'), 's'::regclass.
_SEQUENCE_NAME = re.compile(rf"\b(?:nextval|currval|setval)\s*\(\s*'((?:{drift._ID}\.)?{drift._ID})'"
                            rf"|'((?:{drift._ID}\.)?{drift._ID})'\s*::\s*regclass", re.I)
_TARGET = re.compile(r"\b(?:insert into|update|delete from|truncate(?: table)?|references|comment on (?:table|column|index|"
                     rf"sequence)) (?:only )?(?!(?:on|set|or|of|to|from|only)\b)(?P<name>{drift._ID}(?:\.{drift._ID}){{0,2}})", re.I)

_GRANT_ON = re.compile(rf"^(?:grant|revoke) .*? on (?:table |sequence )?(?P<names>{drift._QID}(?: ?, ?{drift._QID})*) (?:to|from) ", re.I)


@dataclass
class Reach:
    objects: set[str]    # tables, indexes and sequences the file creates, changes or refers to
    words: set[str]      # every word of its SQL, comments and strings left out
    unreadable: str = "" # why its reach cannot be read from its text


def reach(text: str) -> Reach:
    objects: set[str] = set()
    words: set[str] = set()
    why = "-- DESTRUCTIVE" if drift.is_destructive(text) else ""
    if any(drift._META.match(ln) and not drift._META_OK.match(ln) for ln in text.splitlines()):
        why = why or "a psql meta-command"
    for e in drift.parse_migration(text).effects:
        objects.add(e.name.split(".")[0] if e.kind == "column" else e.name)
        if e.table:
            objects.add(e.table)
    for st in drift.split_statements(text):
        sql = " ".join([st.text, *(drift._strip_comments(b) for b in st.bodies)])
        words.update(w.lower() for w in _WORD.findall(sql))
        m = _REACHES_ANYWHERE.search(sql)
        if m:
            why = why or m.group(0).upper()
        elif not _READABLE.match(st.text):
            why = why or f"a statement it cannot read ({drift._head(st.text, 3)})"
        else:
            calls = [c for c in drift._calls(sql) if c not in _PLAIN_CALLS and c not in _NOT_CALLS]
            if calls:
                why = why or f"a call to {calls[0]}()"
        t = drift._ALTER_TABLE.match(st.text)
        if t:
            objects.add(drift._bare(t["table"]))
        g = _GRANT_ON.match(st.text)
        if g:
            objects.update(drift._bare(n.strip()) for n in g["names"].split(","))
        for hit in _TARGET.finditer(sql):
            parts = hit["name"].lower().split(".")
            on_column = hit.group(0).lower().startswith("comment on column")
            objects.add(parts[-2] if on_column and len(parts) > 1 else parts[-1])
    for hit in _SEQUENCE_NAME.finditer(drift._strip_comments(text)):
        objects.add(drift._bare(hit[1] or hit[2]))
    if not objects:
        why = why or "no table or index it names could be read"
    return Reach(objects - {"public"}, words, why)


def hold_reason(stuck: Item, later: Item) -> str:
    """Why ``later`` must wait for ``stuck`` ("" = they have nothing in common)."""
    a, b = reach(stuck.text), reach(later.text)
    if a.unreadable:
        return f"what it touches cannot be read from its text: {a.unreadable}"
    if b.unreadable:
        return f"what this file touches cannot be read from its text: {b.unreadable}"
    return _in_common(stuck, later, a, b)


def _in_common(stuck: Item, later: Item, a: Reach, b: Reach) -> str:
    if stuck.name in later.text or Path(stuck.name).stem in later.text:
        return "this file names it"
    shared = sorted((a.objects & b.words) | (b.objects & a.words))
    return f"both use {', '.join(shared[:3])}" if shared else ""


# ---- files that landed earlier, are not applied, and are not (yet) handled in this run

DONE = ("APPLIED", "SUPERSEDED", "SKIPPED")
BACKUP_STILL_RUNNING = "a backup is still running"
# A line without why= is from before 2026-12-23, when a stuck file held every later one. It says nothing here.
_HELD_LINE = re.compile(r"^\S+ HELD (?P<rel>\S+) .*?\bbehind=(?P<by>\S+) why=(?P<why>.*)$")

_DONE_LINE = re.compile(r"^\S+ DONE (?P<rel>\S+) .*?\btext=(?P<text>[0-9a-f]+)$")

_SEEN_LINE = re.compile(r"^\S+ SEEN (?P<rel>\S+) .*?\btext=(?P<text>[0-9a-f]+) live=(?P<live>\S+)$")


def held_before(path: Path) -> dict[str, set[str]]:
    """file -> the files an earlier run held it behind, from the durable log. {} when there is no log.
    A DONE line ends the holds written before it, not a later one."""
    held: dict[str, set[str]] = {}
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return held
    for line in lines:
        m = _HELD_LINE.match(line)
        if m and m["why"] != BACKUP_STILL_RUNNING:
            held.setdefault(Path(m["rel"]).name, set()).add(m["by"])
        m = _DONE_LINE.match(line)
        if m:
            for blockers in held.values():
                blockers.discard(Path(m["rel"]).name)
    return {name: blockers for name, blockers in held.items() if blockers}


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def done_before(path: Path) -> set[tuple[str, str]]:
    """(file, hash of its text) for each file an earlier run saw done. A file edited since is judged again."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return set()
    return {(Path(m["rel"]).name, m["text"]) for m in map(_DONE_LINE.match, lines) if m}


def seen_before(path: Path) -> dict[tuple[str, str], set[str]]:
    """(file, hash of its text) -> what that DESTRUCTIVE file drops that a run saw live, as "kind:name"."""
    seen: dict[tuple[str, str], set[str]] = {}
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return seen
    for m in filter(None, map(_SEEN_LINE.match, lines)):
        seen.setdefault((Path(m["rel"]).name, m["text"]), set()).update(m["live"].split(","))
    return seen


def rerun_warning(name: str, files: list[drift.MigrationFile]) -> str:
    """What to know before running a file that would lose data if it ran twice ("" = nothing)."""
    f = next((f for f in files if f.name == name), None)
    if f is None:
        return ""
    twice = f" (if {name} already ran, do NOT run it again: "
    if drift.parse_migration(f.text).data_statements:
        return twice + "it changes data)"
    if not drift.is_destructive(f.text):
        return ""
    if leaves_no_trace(f.text):
        return twice + "the schema cannot show all it does, and a second run can lose data)"
    drops = {(e.kind, e.name) for e in drift.parse_migration(f.text).effects if e.op == "drop"}
    made = {(e.kind, e.name) for x in files if (x.added_at, x.name) > (f.added_at, f.name)
            and not drift.is_rollback_file(x.name)
            for e in drift.parse_migration(x.text).effects if e.op == "create"}
    again = sorted(n for _, n in drops & made)
    return twice + f"it drops {', '.join(again[:3])}, which a later file makes)" if again else ""


def not_done(r: drift.FileResult | None) -> str:
    return "is not applied" if r is not None and r.broken else "may already have run"


def earlier_blockers(name: str, files: list[drift.MigrationFile], by_name: dict[str, drift.FileResult],
                     held: dict[str, set[str]], handled: set[str] = frozenset()) -> list[tuple[str, str]]:
    """(file, why) for each file ``name`` must wait for that this run has not handled. See the module docstring."""
    me = next((f for f in files if f.name == name), None)
    if me is None:
        return []
    later = Item(rel=name, name=name, text=me.text)
    out: list[tuple[str, str]] = []
    for f in sorted(files, key=lambda f: (f.added_at, f.name)):
        if (f.added_at, f.name) >= (me.added_at, me.name):
            break
        r = by_name.get(f.name)
        if f.name in handled or r is None or r.status in DONE:
            continue
        stuck = Item(rel=f.name, name=f.name, text=f.text)
        why = _in_common(stuck, later, reach(f.text), reach(me.text)) if r.broken else ""
        if not why and f.name in held.get(name, ()):
            why = "an earlier run held this file behind it"
            if not r.broken:
                why += ", and the schema cannot show whether it has run since"
        if why:
            out.append((f.name, why))
    return out


def classify(rel: str, text: str, result: drift.FileResult | None,
             live_tables: set[str] | None = None) -> Item:
    """Decide what to do with one changed file. Pure; see the module docstring for the rules."""
    name = Path(rel).name
    it = Item(rel=rel, name=name, text=text)
    cmd = result.apply_command() if result is not None else ""
    if drift.is_rollback_file(name):
        it.action, it.reason = "operator", "rollback file: undoes another migration; never applied on pull"
        return it
    if drift.is_destructive(text):
        it.action = "operator"
        it.holds = result is None or result.status not in DONE
        it.reason = ("-- DESTRUCTIVE file: operator-approved only; read it and decide by hand" if it.holds else
                     f"-- DESTRUCTIVE file, already done ({result.status})")
        return it
    if drift._NOT_A_MIGRATION.search(text):
        it.reason = "NOT-A-MIGRATION marker"
        return it
    if result is None:
        it.action, it.reason = "refuse", "the checker did not load this file; cannot tell its live state"
        return it
    if result.status == "APPLIED":
        it.reason = "APPLIED"
        return it
    if result.status in ("SUPERSEDED", "SKIPPED"):
        it.reason = result.status
        return it
    if result.status in ("DATA", "CONDITIONAL", "UNKNOWN"):
        it.reason = (f"UNVERIFIABLE ({result.status.lower()}: the schema cannot show whether it ran); "
                     "never auto-applied -- apply by hand if it has not run")
        it.manual, it.holds = cmd, True
        return it
    # MISSING / INVALID from here: the deploy gate refuses its consumers until it is fixed.
    it.manual = cmd
    if result.status == "INVALID" and not index_only(text):
        it.action, it.reason = "refuse", "INVALID index (interrupted CONCURRENTLY build): " + result.summary()
        return it
    if result.marker_error:
        it.action, it.reason = "refuse", f"marker error: {result.marker_error}"
        return it
    rb = drift.parse_required_by(text)
    if rb is None:
        it.action, it.reason = "refuse", "no -- ORION-MIGRATION-REQUIRED-BY: header"
        return it
    if rb.errors:
        it.action, it.reason = "refuse", "invalid REQUIRED-BY header: " + "; ".join(rb.errors)
        return it
    refusals = drift.auto_apply_refusals(text, live_tables)
    if refusals:
        it.action, it.reason = "refuse", "not safe to auto-apply: " + "; ".join(refusals)
        return it
    if result.header_script:
        it.action, it.reason = "refuse", f"its header says to apply it through {result.header_script}"
        return it
    it.action, it.reason = "apply", "NOT APPLIED: " + result.summary()
    it.no_txn = drift.transaction_incompatible(text)
    it.indexes = index_only(text)
    return it


def _git(repo: Path, *args: str) -> str | None:
    """stdout, or None when git failed (a failure must never read as "clean")."""
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def checkout_problem(repo: Path, env=os.environ) -> str:
    """Why this checkout may not write to the live database ("" = it may). Same rule as a live
    deploy in safe_docker_build.sh: primary checkout, main, clean, synchronized with origin/main
    (as of the fetch the pull just did). A post-pull run pins the commit it started on in sync
    (ORION_DEPLOY_PINNED_HEAD): then main must equal the pin, and the pin may be behind origin/main
    (a PR merged while the run waited or ran, #3880), never ahead of or diverged from it."""
    git_dir = _git(repo, "rev-parse", "--absolute-git-dir")
    common = _git(repo, "rev-parse", "--git-common-dir")
    if common and not os.path.isabs(common):  # relative to the -C directory
        common = str((repo / common).resolve())
    if not git_dir or not common or Path(git_dir).resolve() != Path(common).resolve():
        return "this is a linked worktree, not the primary checkout"
    branch = _git(repo, "branch", "--show-current")
    if branch != "main":
        return f"branch is {branch or '(detached)'!r}, not main"
    status = _git(repo, "status", "--porcelain")
    if status is None:
        return "git status failed"
    # A new, untracked file under docs/superpowers/ does not count: the same rule as safe_docker_build.sh.
    if any(not line.startswith(("?? docs/superpowers/", '?? "docs/superpowers/')) for line in status.splitlines()):
        return "the checkout has uncommitted changes"
    head, origin = _git(repo, "rev-parse", "HEAD"), _git(repo, "rev-parse", "--verify", "origin/main")
    if not origin:
        return "origin/main is unknown"
    pin = str(env.get("ORION_DEPLOY_PINNED_HEAD") or "").strip()
    if pin:
        if head != pin:
            return f"main ({(head or '?')[:9]}) is not the run's pinned head ({pin[:9]})"
        if _git(repo, "merge-base", "--is-ancestor", pin, origin) is None:
            return f"the pinned head ({pin[:9]}) is not in origin/main's history ({origin[:9]})"
        return ""
    if head != origin:
        return f"main ({head[:9]}) is not origin/main ({origin[:9]})"
    return ""


def running_backups(connect_fn) -> list[tuple[int, str, int]]:
    """(pid, application_name, seconds since its session started) of every backup session on this
    database. Raises when the database cannot be asked."""
    conn = connect_fn()
    try:
        with conn.cursor() as cur:
            cur.execute(BACKUP_SQL, (list(BACKUP_APP_NAMES),))
            return [(int(r[0]), str(r[1]), int(r[2] or 0)) for r in cur.fetchall()]
    finally:
        conn.close()


class BlockerWatch:
    """While psql runs, record who blocks the apply session (pg_blocking_pids). Best effort: a
    watcher that cannot connect sees nobody, and nobody is not a backup -- the failure stands."""

    def __init__(self, connect_fn, interval: float = WATCH_INTERVAL_S):
        self.connect_fn, self.interval = connect_fn, interval
        self.blockers: dict[int, str] = {}
        self.details: dict[int, str] = {}
        self.error = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="migration-blocker-watch", daemon=True)

    def _run(self) -> None:
        try:
            conn = self.connect_fn()
        except Exception as exc:  # noqa: BLE001
            self.error = " ".join(str(exc).split()) or type(exc).__name__
            return
        try:
            while True:
                with conn.cursor() as cur:
                    cur.execute(BLOCKER_SQL, (APP_NAME,))
                    for pid, name, user, state, age in cur.fetchall():
                        self.blockers[int(pid)] = str(name)
                        self.details[int(pid)] = " ".join(
                            x for x in (f"user={user}" if user else "", f"state={state}" if state else "",
                                        f"transaction_age={int(age)}s" if age else "") if x)
                if self._stop.wait(self.interval):
                    return
        except Exception as exc:  # noqa: BLE001
            self.error = " ".join(str(exc).split()) or type(exc).__name__
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=10)
        return False

    def only_backups(self) -> bool:
        return bool(self.blockers) and all(n in BACKUP_APP_NAMES for n in self.blockers.values())

    def describe(self) -> str:
        if not self.blockers:
            return "no blocker seen" + (f" (watcher: {self.error})" if self.error else "")
        return ", ".join(" ".join(x for x in (n or "?", f"pid={p}", self.details.get(p, "")) if x)
                         for p, n in sorted(self.blockers.items()))


def leftovers(it: Item, connect_fn) -> tuple[list[str], str]:
    """(qualified INVALID indexes of this index-only file that may be dropped, why it may not run now)."""
    if not it.indexes:
        return [], ""
    conn = connect_fn()
    try:
        with conn.cursor() as cur:
            cur.execute(LEFTOVER_SQL, tuple([x[k] for x in it.indexes] for k in range(3)))
            rows = cur.fetchall()
    finally:
        conn.close()
    for name, building, constraint in rows:
        if building:
            return [], f"INVALID index {name}: another session is building an index on that table right now"
        if constraint:
            return [], f"INVALID index {name}: a constraint uses it"
    return [str(r[0]) for r in rows], ""


def drop_sql(names: list[str]) -> str:
    return "".join(f"DROP INDEX CONCURRENTLY IF EXISTS {n};\n" for n in names)


def apply_one(it: Item, prefix: list[str], env=os.environ, *, text: str | None = None) -> tuple[bool, str]:
    """Run one file's scanned text (or ``text``) through psql. (ok, combined output tail)."""
    cmd = list(prefix) + ["-X", "-q", "-v", "ON_ERROR_STOP=1"]
    if not it.no_txn:
        cmd.append("--single-transaction")
    cmd += ["-f", "-"]
    run_env = dict(env)
    run_env["PGOPTIONS"] = PGOPTIONS  # a local psql reads it; the docker form passes it with -e
    run_env["PGAPPNAME"] = APP_NAME   # so the blocker watcher can find this session
    try:
        proc = subprocess.run(cmd, input=it.text if text is None else text, capture_output=True, text=True, env=run_env,
                              timeout=APPLY_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return False, f"psql did not finish within {APPLY_TIMEOUT_S}s"
    except OSError as exc:
        return False, f"could not run {cmd[0]}: {exc}"
    out = "\n".join(x for x in (proc.stdout.strip(), proc.stderr.strip()) if x)
    tail = "\n".join(out.splitlines()[-12:])
    return proc.returncode == 0, tail


def write_log(path: Path, line: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError as exc:
        print(f"{TAG}: could not write {path}: {exc}", file=sys.stderr)


def container_running(env=os.environ) -> tuple[bool, str]:
    """Default prefix only: is the database container up on THIS host, and is it the database the
    checker reads (ORION_PG_HOST local)? Otherwise the write and the verification could be two
    different databases."""
    if env.get("ORION_MIGRATION_APPLY_PSQL", "").strip():
        return True, ""
    read_host = env.get("ORION_PG_HOST", "localhost").strip()
    if read_host not in ("", "localhost", "127.0.0.1", "::1"):
        return False, (f"ORION_PG_HOST={read_host} is not this host, but the apply command writes the "
                       f"local {drift.SQL_DB_CONTAINER}; refusing to write one database and verify another")
    try:
        r = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", drift.SQL_DB_CONTAINER],
                           capture_output=True, text=True, timeout=20, env=dict(env))
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"cannot ask docker about {drift.SQL_DB_CONTAINER}: {exc}"
    if r.returncode != 0 or r.stdout.strip() != "true":
        return False, f"{drift.SQL_DB_CONTAINER} is not running on this host"
    return True, ""


# Statements that leave nothing behind worth checking. Not every SET: search_path and role change what a DROP hits.
_WRAPPER = re.compile(r"^(?:begin|commit|end)(?: transaction| work)?$|^start transaction$|^comment on |"
                      r"^set (?:local |session )?(?:lock_timeout|statement_timeout|client_min_messages) ?(?:=|to) ?\S+$", re.I)
# No second backslash (psql runs what follows \\) and no end of a comment.
_ECHO = re.compile(r"^[ \t]*\\echo\b(?:(?!\*/)[^\\])*$", re.I)


def leaves_no_trace(text: str) -> bool:
    """Whether the live catalog cannot show that all of this file ran: it changes data, drops and creates the
    same object, or has a statement (or one action of an ALTER TABLE) that is not a create, drop or rename."""
    if any(drift._META.match(ln) and not drift._META_OK.match(ln) and not _ECHO.match(ln) for ln in text.splitlines()):
        return True
    ops: dict[tuple[str, str], str] = {}
    for st in drift.split_statements("\n".join(ln for ln in text.splitlines() if not _ECHO.match(ln))):
        if _WRAPPER.match(st.text):
            continue
        t = drift._ALTER_TABLE.match(st.text)
        parts = [f"alter table {t['table']} {a}" for a in drift._split_top_level_commas(t["actions"])] if t else [st.text]
        for part in parts:
            pm = drift.ParsedMigration()
            drift._classify(part, False, pm)
            if not pm.effects:
                return True
            for e in pm.effects:
                if ops.setdefault((e.kind, e.name), e.op) != e.op:
                    return True
    return False


def destructive_status(f: drift.MigrationFile, files: list[drift.MigrationFile], by_name: dict[str, drift.FileResult],
                       live: drift.LiveState, seen: set[str] = frozenset()) -> str:
    """APPLIED, MISSING, INVALID or UNKNOWN for a DESTRUCTIVE file, from its own effects. The checker's status is
    not enough: when a later file creates a dropped table again, the checker blames nothing on the drop.
    ``by_name`` must already hold this verdict for every DESTRUCTIVE file that landed earlier.
    ``seen``: what this file drops that an earlier run saw live ("kind:name")."""
    pm = drift.parse_migration(f.text)
    after = [x for x in files if (x.added_at, x.name) > (f.added_at, f.name)
             and by_name[x.name].status in DONE and not drift.is_rollback_file(x.name)]
    undone_by = {(e.kind, e.name, e.op) for x in after for e in drift.parse_migration(x.text).effects}
    unsure = not pm.effects or leaves_no_trace(f.text)
    last = {(e.kind, e.name): e for e in pm.effects}   # the last word on each object
    for (kind, name), e in last.items():
        invalid = kind == "index" and e.op == "create" and live.indexes.get(name) is False
        if live.has(kind, name) == (e.op == "create") and not invalid:
            continue
        if e.conditional or (kind, name, "drop" if e.op == "create" else "create") in undone_by:
            unsure = True
        else:
            return "INVALID" if invalid else "MISSING"
    # A dropped object can be absent because the earlier file that makes it has not run yet, not because this one has.
    # Not when a run saw it live: then this drop ran, and it can be what makes that earlier file look unapplied now
    # (DROP COLUMN takes the column's index with it).
    gone = {k for k, e in last.items() if e.op == "drop" and ":".join(k) not in seen}
    gone |= {("table", name.split(".")[0]) for kind, name in gone if kind == "column"}
    for x in files:
        r = by_name[x.name]
        if (x.added_at, x.name) >= (f.added_at, f.name) or r.status in DONE or drift.is_rollback_file(x.name):
            continue
        if any(e.op == "create" and (e.kind, e.name) in gone for e in drift.parse_migration(x.text).effects):
            if r.broken:
                return "MISSING"
            unsure = True
    return "UNKNOWN" if unsure else "APPLIED"


def live_targets(f: drift.MigrationFile, live: drift.LiveState) -> set[str]:
    """What this file drops that is live right now, as "kind:name"."""
    return {f"{e.kind}:{e.name}" for e in drift.parse_migration(f.text).effects
            if e.op == "drop" and live.has(e.kind, e.name)}


def read_report(repo: Path, ref: str, connect_fn, log: Path | None = None):
    """``log``: the durable log. A DESTRUCTIVE file it calls DONE is APPLIED, even if its table exists again."""
    done, seen = (done_before(log), seen_before(log)) if log else (set(), {})
    times = drift.commit_times(repo, ref)
    files = drift.load_files(repo, times)
    conn = connect_fn()
    try:
        live = drift.load_live_state(conn)
    finally:
        conn.close()
    report = drift.evaluate(files, live, window_days=None)
    by_name = {r.name: r for r in report.files}
    for f in sorted(files, key=lambda f: (f.added_at, f.name)):
        r = by_name[f.name]
        # SUPERSEDED counts only when the file says so. The checker also infers it from a later DROP in the
        # repo, whether or not either file ran.
        if not drift.is_destructive(f.text) or r.status == "SKIPPED" or (
                r.status == "SUPERSEDED" and drift._SUPERSEDED.search(f.text)):
            continue
        r.status = "APPLIED" if (f.name, text_hash(f.text)) in done else destructive_status(
            f, files, by_name, live, seen.get((f.name, text_hash(f.text)), set()))
    return files, report, live


def run(paths: list[str], *, repo: Path = REPO_ROOT, ref: str = "HEAD", dry_run: bool = False,
        env=os.environ, connect_fn=None, out=print, defer_if_backup: bool = False,
        max_wait_s: float | None = None, sleep=time.sleep, clock=time.monotonic,
        poll_s: float = BACKUP_POLL_S, backoff_s: tuple[float, ...] = RETRY_BACKOFF_S,
        watch_interval_s: float = WATCH_INTERVAL_S) -> int:
    connect_fn = connect_fn or open_connection
    max_wait_s = max_backup_wait(env) if max_wait_s is None else max(0.0, max_wait_s)
    rels = sorted(dict.fromkeys(p for p in paths if (repo / p).is_file()), key=lambda p: Path(p).name)
    if not rels:
        return 0
    if not enabled(env):
        out(f"{TAG}: auto-apply OFF ({KILL_SWITCH}=0) -- nothing applied; see the report below")
        return 0
    if not dry_run:
        why = checkout_problem(repo, env)
        if why:
            out(f"{TAG}: not applying anything -- {why}. Only the clean primary main checkout, "
                "synchronized with origin/main, writes to the live database (the deploy rule).")
            return 2
    lp = log_path(env)
    done = done_before(lp)
    try:
        files, report, live = read_report(repo, ref, connect_fn, lp)
    except Exception as exc:  # noqa: BLE001 -- any failure is UNKNOWN, never a verdict
        out(f"{TAG}: live state UNKNOWN ({' '.join(str(exc).split()) or type(exc).__name__}); "
            "applying nothing -- no answer is not 'applied'")
        return 2
    by_name = {f.name: f for f in report.files}
    texts = {f.name: f.text for f in files}
    landed = {f.name: f.added_at for f in files}   # rollback files are not in it; nothing depends on their place
    never = datetime.max.replace(tzinfo=timezone.utc)
    rels.sort(key=lambda p: (landed.get(Path(p).name, never), Path(p).name))
    items = [classify(rel, texts.get(Path(rel).name) or (repo / rel).read_text(errors="replace"),
                      by_name.get(Path(rel).name), live.tables) for rel in rels]

    todo = [it for it in items if it.action == "apply"]
    if todo and not dry_run:
        ok, why = container_running(env)
        if not ok:
            out(f"{TAG}: {why}; applying nothing")
            for it in todo:
                out(f"  - {it.rel}: NOT APPLIED, left for a human -- apply: {it.manual}")
            return 2

    sha = _git(repo, "rev-parse", "--short", "HEAD") or "?"
    host = socket.gethostname()
    prefix = psql_prefix(env)

    def log(kind: str, it: Item, extra: str = "") -> None:
        if dry_run:
            return
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        write_log(lp, f"{stamp} {kind} {it.rel} head={sha} host={host}" + (f" {extra}" if extra else ""))

    budget = {"deadline": None, "first": None}  # the wait budget starts at the first real wait

    def deadline() -> float:
        if budget["deadline"] is None:
            budget["first"] = clock()
            budget["deadline"] = budget["first"] + max_wait_s
        return budget["deadline"]

    def wait_for_backup(it: Item) -> str:
        """"" when no backup is running (or the look failed); "defer" (--defer-if-backup);
        "exceeded" when the run's wait budget is spent with a backup still running."""
        started, waited_logged = clock(), False
        while True:
            try:
                backups = running_backups(connect_fn)
            except Exception as exc:  # noqa: BLE001 -- not knowing is today's behaviour: apply
                out(f"      could not check for a running backup ({' '.join(str(exc).split())}); "
                    f"applying anyway, lock_timeout={LOCK_TIMEOUT} still bounds it")
                return ""
            desc = ", ".join(f"{n} pid={p} running {s // 60}m" for p, n, s in backups)
            if not backups:
                if waited_logged:
                    secs = int(clock() - started)
                    out(f"      backup finished after a {secs}s wait")
                    log("BACKUP-WAIT-DONE", it, f"waited={secs}s")
                return ""
            if defer_if_backup:
                out(f"      a backup is running ({desc}); DEFERRED until it finishes")
                log("DEFERRED", it, f"backup={desc}")
                return "defer"
            left = deadline() - clock()
            if left <= 0:
                out(f"      a backup is still running ({desc}); waited {int(clock() - budget['first'])}s "
                    f"in total, the most {MAX_WAIT_ENV} allows ({int(max_wait_s)}s); not applied")
                log("BACKUP-WAIT-EXCEEDED", it, f"max_wait={int(max_wait_s)}s backup={desc}")
                return "exceeded"
            if not waited_logged:
                log("BACKUP-WAIT", it, f"backup={desc} max_wait={int(max_wait_s)}s")
                waited_logged = True
            out(f"      waiting for a running backup ({desc}); waited {int(clock() - started)}s, "
                f"{int(left)}s of the wait budget left")
            sleep(min(poll_s, left))

    def clean_up(it: Item) -> None:
        """An invalid index still costs every write to its table. Drop what the last failed try left."""
        try:
            invalid, no_go = leftovers(it, connect_fn)
        except Exception as exc:  # noqa: BLE001
            invalid, no_go = [], " ".join(str(exc).split())
        if no_go:
            out(f"      half-built index not checked or not dropped: {no_go}")
        if not invalid:
            return
        dropped, said = apply_one(it, prefix, env, text=drop_sql(invalid))
        names = ", ".join(invalid)
        log("DROP-INVALID" if dropped else "DROP-INVALID-FAILED", it, f"index={','.join(invalid)}")
        out(f"      dropped the half-built index {names}" if dropped else
            f"      could not drop the half-built index {names} ({' '.join(said.split())[:200]}); the next run drops it first")

    def note_live_targets() -> None:
        known = seen_before(lp)
        for f in files:
            key = (f.name, text_hash(f.text))
            if drift.is_destructive(f.text) and key not in done:
                new = live_targets(f, live) - known.get(key, set())
                if new:
                    log("SEEN", Item(rel=str(drift.MIGRATION_SUBDIR / f.name), name=f.name, text=f.text),
                        f"text={key[1]} live={','.join(sorted(new))}")

    note_live_targets()
    done_names = {name for name, _ in done}
    for f in files:
        if drift.is_destructive(f.text) and f.name in done_names and (f.name, text_hash(f.text)) not in done:
            out(f"  ! {f.name} was seen done, but its text has changed since. It is judged again as it reads now, "
                f"and can hold later files. See what changed: git log -p -- {drift.MIGRATION_SUBDIR / f.name}")
    # Before anything is applied: once a later file makes a dropped table again, nothing live shows the drop ran.
    held = held_before(lp)
    waited_for = set().union(*held.values())
    for f in files:
        if by_name[f.name].status in DONE and (f.name in waited_for or (
                drift.is_destructive(f.text) and (f.name, text_hash(f.text)) not in done)):
            log("DONE", Item(rel=str(drift.MIGRATION_SUBDIR / f.name), name=f.name, text=f.text),
                f"text={text_hash(f.text)}")
    held = held_before(lp)
    handled: set[str] = set()    # files of this run already decided; those that are stuck are in ``stuck``
    stuck: list[Item] = []       # refused, failed or held: later files that depend on one wait for it
    backup_outlasted = ""        # a backup is still running past the wait: every later file waits
    deferred_by = ""
    applied: list[Item] = []
    rc = 0
    out(f"{TAG}: {len(rels)} changed file(s), checked against the live database"
        + (" [dry-run: nothing is applied]" if dry_run else ""))
    for it in items:
        handled.add(it.name)
        if it.action in ("skip", "operator"):
            out(f"  - {it.rel}: {it.reason}")  # the report printed after this names any command
            if it.holds:
                rc = 1
                stuck.append(it)
                log("NEEDS-HUMAN", it, f"reason={it.reason}")
            continue
        if it.action == "refuse":
            rc = 1
            out(f"  - {it.rel}: NOT auto-applied -- {it.reason}")
            if it.manual:
                out(f"      apply by hand after reading it: {it.manual}")
            log("REFUSED", it, f"reason={it.reason[:400]}")
            stuck.append(it)
            continue
        mode = ("no transaction wrapper: " + ", ".join(it.no_txn)) if it.no_txn else "single transaction"
        if deferred_by:
            it.outcome = "deferred"
            out(f"  - {it.rel}: DEFERRED behind {deferred_by} (a backup is running)")
            log("DEFERRED", it, f"behind={deferred_by}")
            continue
        # Every one of them, not the first: the log is all the next run knows about a file it cannot check.
        behind = [(backup_outlasted, BACKUP_STILL_RUNNING)] if backup_outlasted else []
        behind += [(s.name, why) for s in stuck for why in [hold_reason(s, it)] if why]
        behind += earlier_blockers(it.name, files, by_name, held, handled)
        if behind:
            rc = 1
            it.outcome = "held"
            stuck.append(it)
            waits = "; ".join(f"{name} comes first and {not_done(by_name.get(name))}, and {why}{rerun_warning(name, files)}"
                              for name, why in behind)
            out(f"  - {it.rel}: HELD, not applied -- {waits}; apply by hand afterwards: {it.manual}")
            for name, why in behind:
                log("HELD", it, f"behind={name} why={why}")
            continue
        if dry_run:
            it.outcome = "would-apply"
            out(f"  - {it.rel}: {it.reason}\n      would apply ({mode}, lock_timeout={LOCK_TIMEOUT})")
            continue
        out(f"  - {it.rel}: applying ({mode}, lock_timeout={LOCK_TIMEOUT}) ...")
        attempt, ok, tail, gate, blocker = 0, False, "", "", ""
        while True:
            gate = wait_for_backup(it)
            if gate:
                break
            script = None
            if it.indexes:
                try:
                    invalid, no_go = leftovers(it, connect_fn)
                except Exception as exc:  # noqa: BLE001 -- not knowing: IF NOT EXISTS would skip a broken index
                    invalid, no_go = [], f"could not look for a half-built index: {' '.join(str(exc).split())}"
                if no_go:
                    tail = no_go
                    break
                if invalid:
                    out(f"      dropping the half-built (INVALID) index first: {', '.join(invalid)}")
                    log("DROP-INVALID", it, f"index={','.join(invalid)}")
                    script = drop_sql(invalid) + it.text
            with BlockerWatch(connect_fn, watch_interval_s) as watch:
                ok, tail = apply_one(it, prefix, env, text=script)
            blocker = ""
            if ok or LOCK_TIMEOUT_TEXT not in tail:
                break
            blocker = watch.describe()
            backup = watch.only_backups()
            behind = f"lock timeout behind a backup ({blocker})" if backup else f"lock timeout; blocker: {blocker}"
            if not backup and not it.indexes:
                out(f"      {behind} -- not a backup, not retried")
                break
            if it.no_txn and not it.indexes:
                out(f"      {behind}, but the file ran without a "
                    "transaction wrapper, so a retry could re-run statements that committed; not retried")
                break
            if backup and defer_if_backup:
                out(f"      {behind}; DEFERRED until it finishes")
                log("DEFERRED", it, f"lock_timeout blocker={blocker}")
                gate = "defer"
                break
            if attempt >= len(backoff_s):
                out(f"      {behind} after {attempt} retries; giving up")
                if backup:
                    backup_outlasted = it.name
                break
            pause = backoff_s[attempt]
            attempt += 1
            out(f"      {behind}; retry {attempt}/{len(backoff_s)} in {int(pause)}s"
                + (", after the backup finishes" if backup else ""))
            log("RETRY", it, f"attempt={attempt}/{len(backoff_s)} backoff={int(pause)}s "
                             f"blocker={blocker}")
            if budget["deadline"] is not None:
                pause = max(0.0, min(pause, budget["deadline"] - clock()))
            sleep(pause)
        if gate == "defer":
            it.outcome = "deferred"
            deferred_by = it.name
            continue
        if gate == "exceeded":
            rc = 1
            it.outcome = "failed"
            backup_outlasted = it.name
            out("      later files are held; apply by hand once the backup is done: " + it.manual)
            continue
        if ok:
            it.outcome = "applied"
            applied.append(it)
            log("APPLIED", it, f"mode={mode}" + (f" retries={attempt}" if attempt else ""))
            out(f"      applied at {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
        else:
            rc = 1
            it.outcome = "failed"
            stuck.append(it)
            log("FAILED", it, f"mode={mode} error={' '.join(tail.split())[:400]}"
                              + (f" blocker={blocker}" if blocker else ""))
            out("      FAILED; later files that depend on it are held. The error:")
            for line in tail.splitlines():
                out(f"        {line}")
            if it.indexes:
                clean_up(it)
            elif it.no_txn:
                out("      (ran without a transaction wrapper, so earlier statements may have "
                    "committed; the report below shows what is live)")

    if applied:
        try:
            _files, after, live = read_report(repo, ref, connect_fn, lp)
        except Exception as exc:  # noqa: BLE001
            out(f"{TAG}: could not re-read the live state after applying ({exc}); UNVERIFIED")
            return 2
        note_live_targets()
        after_by = {f.name: f for f in after.files}
        for it in applied:
            r = after_by.get(it.name)
            if r is not None and r.status == "APPLIED":
                out(f"  verified: {it.rel} is APPLIED")
            else:
                rc = 1
                it.outcome = "unverified"
                summary = r.summary() if r is not None else "not in the checker's report"
                log("UNVERIFIED", it, f"checker={summary}")
                out(f"  NOT verified: psql succeeded but the checker still says {summary}")
        out(f"{TAG}: log: {lp}")
    if deferred_by:
        out(f"{TAG}: deferred from {deferred_by} on: a backup is running; run again without "
            "--defer-if-backup to wait for it (the rebuild script does this after the rebuilds)")
        # Even when a later file was refused (rc 1): the deferred file must get its second pass.
        # That pass reports the refusal again.
        return EXIT_DEFERRED
    return rc


def consumers(repo: Path, paths: list[str]) -> list[str]:
    """Services named in the REQUIRED-BY headers of these files (sorted, unique)."""
    names: set[str] = set()
    for rel in paths:
        f = repo / rel
        if not f.is_file():
            continue
        rb = drift.parse_required_by(f.read_text(errors="replace"))
        if rb is not None and not rb.errors:
            names.update(rb.services)
    return sorted(names)


def unapplied_for(repo: Path, services: list[str], ref: str = "HEAD", connect_fn=None, env=os.environ) -> dict[str, str]:
    """Repo-relative migration path -> what it waits for ("" = nothing), for each file the deploy gate refuses
    these services for right now, and each file one of those waits for that run() may apply. Read-only.
    Raises when the live state cannot be read."""
    if not any(drift.required_for(drift.load_files(repo, {}), svc) for svc in services):
        return {}
    files, report, live = read_report(repo, ref, connect_fn or open_connection, log_path(env))
    known = {f.name for f in files}
    names: set[str] = set()
    for svc in services:
        for r in drift.deploy_gate(report, drift.required_for(files, svc), svc).blocking:
            # A missing object is blamed on the last file that creates it, and that is the one to run.
            names.update({r.name, *(p.file for p in r.problems)} & known)
    by_name = {r.name: r for r in report.files}
    texts = {f.name: f.text for f in files}
    held = held_before(log_path(env))
    why: dict[str, str] = {}
    todo = sorted(names)
    while todo:
        name = todo.pop()
        rel = str(drift.MIGRATION_SUBDIR / name)
        if rel in why:
            continue
        it = classify(rel, texts[name], by_name.get(name), live.tables)
        if it.action != "apply":
            why[rel] = f"needs a person: {it.reason}"
            continue
        blockers = earlier_blockers(name, files, by_name, held)
        why[rel] = "; ".join(f"waits for {b}: {reason}{rerun_warning(b, files)}" for b, reason in blockers)
        todo += [b for b, _ in blockers
                 if classify(b, texts[b], by_name.get(b), live.tables).action == "apply"]
    return dict(sorted(why.items()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="*", help="changed migration paths, repo-relative")
    ap.add_argument("--dry-run", action="store_true", help="say what would be applied; apply nothing")
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--repo", default=str(REPO_ROOT))
    ap.add_argument("--defer-if-backup", action="store_true",
                    help="never wait for a running backup: defer those files and exit 3")
    ap.add_argument("--max-backup-wait", type=float, default=None, metavar="SECONDS",
                    help=f"longest total wait for a running backup (default ${MAX_WAIT_ENV} or "
                         f"{DEFAULT_MAX_WAIT_S})")
    ap.add_argument("--required-by", action="store_true",
                    help="print the services named in the files' REQUIRED-BY headers; apply nothing")
    ap.add_argument("--unapplied-for", action="store_true",
                    help="the arguments are service names: print the unapplied migrations that keep them refused; "
                         "apply nothing")
    ap.add_argument("--with-reason", action="store_true", help="with --unapplied-for: add what each file waits for")
    args = ap.parse_args(argv)
    if args.unapplied_for:
        try:
            names = unapplied_for(Path(args.repo), args.paths, args.ref)
        except Exception as exc:  # noqa: BLE001 -- the deploy gate still refuses; this only adds files to try
            print(f"{TAG}: cannot tell which migrations {' '.join(args.paths)} still need "
                  f"({' '.join(str(exc).split())})", file=sys.stderr)
            return 2
        for name, why in names.items():
            print(f"{name} ({why})" if why and args.with_reason else name)
        return 0
    if args.required_by:
        for name in consumers(Path(args.repo), args.paths):
            print(name)
        return 0
    return run(args.paths, repo=Path(args.repo), ref=args.ref, dry_run=args.dry_run,
               defer_if_backup=args.defer_if_backup, max_wait_s=args.max_backup_wait)


if __name__ == "__main__":
    raise SystemExit(main())

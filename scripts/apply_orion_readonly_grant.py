#!/usr/bin/env python3
"""Apply one GRANT file for orion_readonly, only when the file is the copy on origin/main.

A grant applied before its file reached main left the blind gate red for hours (issue #4921).
Raw docker psql can still bypass this. This is the door to use.

  python3 scripts/apply_orion_readonly_grant.py scripts/sql/<file>.sql

Juniper's standing yes (.agents/wiki/access.md) covers plain reads only, so this script enforces that. It refuses:
  - any statement but SELECT for orion_readonly, a new view, and the few that go with them (_PLAIN): so no other
    role, write right, DO block, quoted name, or relation outside public and orion_scope;
  - a whole-table grant on a table (it would also open columns added later), and a view with * or a system catalog;
  - a view that exists already, because the file would replace it;
  - anything that reads a table with a known blind column, directly or through a view, whichever columns it takes
    (the list is orion/blind_registry.py). That is checked in the transaction, before COMMIT.
A file that is not merged yet: --ask-juniper --pr <n>, and only so. Then the file must be the copy on that open pull
request's pushed branch in this repo (not a fork), the prompt says it is not merged and names the pull request and the file's
version, and the version is recorded. Every other refusal stays. Why: a service that reads a new view needs it before the
merge, or the first git pull refuses the service (Juniper, 2026-12-25). When the file changes afterwards,
scripts/check_ready_to_pull.py sees that the live view is another version.

What it runs is the text it checked. Not seen: a blind column that is not on that list, and a view that returns a
whole row under another name.

By table and not by column on purpose: columns that nobody listed have given the arm away before (surprise_nats,
settlement_state, offered_at). When an experiment ends, take its table off the list.

A refused file needs Juniper's own yes to that file. --ask-juniper runs it as written, and in a Claude session it needs
ORION_DEPLOY_ASK="<what Orion could read, and why this was refused>" in front: scripts/hooks/deploy_permission_gate.py
then shows her a yes/no prompt, and this script refuses unless the running command is one the hook reads. Outside a
session she types yes at a terminal. No yes switches off the last check: a file after which orion_readonly could select a
listed blind column under its own name, a table it opened whole, or an owner's-rights function it made, is undone (sealed_sql). Without --ask-juniper it also
waits while the newest BLIND_GATE line is old or says a label may be readable (gate_refusal). Each applied file is one line in
~/.orion/applied_grants.log (ORION_APPLIED_GRANTS_LOG), and one row in orion_read_grant_applied. Orion can read that
table only after 2026-12-24_grant_orion_readonly_read_grant_applied.sql is applied. The row is written in the grant's own transaction (issue #5870).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PSQL = ["docker", "exec", "-u", "postgres", "-i", "orion-athena-sql-db", "psql",
        "-U", "postgres", "-d", "conjourney", "-v", "ON_ERROR_STOP=1"]


# Quoted text (E'' with its backslashes, '', "", $tag$), or a comment. Read left to right, as psql does.
_QUOTED = r"""(?<![\w$])E'(?:[^'\\]|\\.|'')*'|'(?:[^']|'')*'|"(?:[^"]|"")*"|(?<![\w$])(\$(?:[^\W\d]\w*)?\$).*?\2"""
_QUOTE_OR_COMMENT = re.compile(rf"({_QUOTED})|--[^\n]*|/\*.*?\*/", re.S | re.I)


def _sql_body(text: str) -> str:
    """Drop comments. A comment mark inside quoted text stays, and '/*' in a -- line opens nothing. A mention of the
    role in a comment does not count."""
    return _QUOTE_OR_COMMENT.sub(lambda m: m[1] or " ", text)


def _nested_comment(text: str) -> bool:
    """Postgres nests block comments and the reader above does not, so it could bring a commented-out line back."""
    return any("/*" in m[0][2:] for m in _QUOTE_OR_COMMENT.finditer(text) if m[0].startswith("/*"))


def _grant_statements(text: str) -> list[str]:
    body = _sql_body(text)
    return [part.strip() for part in body.split(";") if re.search(r"\bGRANT\b", part, re.I)]


def _grants_to_readonly(text: str) -> bool:
    """One GRANT names orion_readonly in its TO list. A comment does not count.

    A second GRANT to another role does not refuse the file. The attention
    progress file grants the writer role and then the read role.
    """
    grants = _grant_statements(text)
    if not grants:
        return False
    return any(re.search(r"\bTO\b.*\borion_readonly\b", part, re.I | re.S) for part in grants)


def _revoke_targets(text: str) -> list[str]:
    """Relation names in REVOKE ... ON ... FROM statements. Comments are already gone."""
    body = _sql_body(text)
    targets: list[str] = []
    for part in body.split(";"):
        if not re.search(r"\bREVOKE\b", part, re.I):
            continue
        match = re.search(r"\bON\b\s+(?:TABLE\s+)?(.+?)\s+\bFROM\b", part, re.I | re.S)
        if not match:
            continue
        for raw in match.group(1).split(","):
            name = " ".join(raw.split())
            if name:
                targets.append(name)
    return targets


def revoke_refusal(targets: list[str], readable: set[str] | None) -> str:
    """Refuse a REVOKE of a relation the role can select right now.

    readable is None when that check did not run. That refuses too: an unread
    privilege is not a reason to take a read away.
    """
    if not targets:
        return ""
    if readable is None:
        return "could not check whether orion_readonly can still select a revoked relation"
    for name in targets:
        if name in readable:
            return f"orion_readonly can still select {name}"
    return ""


def _currently_readable(targets: list[str]) -> set[str] | None:
    """Which of these relations orion_readonly can SELECT. None: the check did not run."""
    if not targets:
        return set()
    quoted = ", ".join("'" + name.replace("'", "''") + "'" for name in targets)
    sql = (
        "SELECT t FROM unnest(ARRAY[" + quoted + "]::text[]) AS t "
        "WHERE has_any_column_privilege('orion_readonly', to_regclass(t), 'SELECT')"
    )
    try:
        out = subprocess.run(
            PSQL + ["-At", "-c", sql],
            capture_output=True, text=True, check=False, timeout=30,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    if out.returncode != 0:
        return None
    return {line.strip() for line in out.stdout.splitlines() if line.strip()}


def refuse_reason(*, rel: str, main_blob: str | None, local_blob: str, text: str, where: str = "origin/main") -> str:
    if main_blob is None:
        return f"{rel} is not on {where}"
    if main_blob != local_blob:
        return f"{rel} does not match {where}"
    if not _grants_to_readonly(text):
        return f"{rel} does not grant to orion_readonly"
    return ""


HERE = Path(__file__).resolve().parents[1]
_REL = r"(?:public|orion_scope)\.[A-Za-z_]\w*"
_GRANT = re.compile(rf"GRANT SELECT ?(?P<cols>\([\w, ]*\))? ?ON (?:TABLE )?(?P<rels>{_REL}(?: ?, ?{_REL})*) TO orion_readonly", re.I)
_VIEW = re.compile(rf"CREATE (?:OR REPLACE )?VIEW (?P<rel>{_REL})(?: WITH \([^()]*\))? AS (?P<body>(?:SELECT|WITH)\b.*)", re.I)
_PLAIN = tuple(re.compile(p, re.I) for p in (
    r"SET LOCAL lock_timeout ?(?:=|TO) ?'\w+'",
    r"CREATE SCHEMA IF NOT EXISTS orion_scope",
    r"GRANT USAGE ON SCHEMA (?:public|orion_scope) TO orion_readonly",
    r"REVOKE [^;']+ ON [^;']+ FROM orion_readonly",
))
# count(*) and a product with a number. Any other * may be "every column".
_FINE_STAR = re.compile(r"count ?\( ?\* ?\)|\d ?\*|\* ?\d", re.I)


def _view_problem(body: str) -> str:
    if "*" in _FINE_STAR.sub("", body) or re.search(r"\bTABLE\b", body, re.I):
        return "may take every column of a table: name the columns"
    if re.search(r"\bpg_|\binformation_schema\b", body, re.I):
        return "reads the system catalog"
    return ""


def _names(rels: str) -> set[str]:
    return {n.strip().lower() for n in rels.split(",")}


def plain_read(text: str) -> tuple[list[str], list[str], set[str], dict[str, bool]]:
    """(statements to run, why the file is more than a plain read, views it makes, granted relation -> opened whole).

    A real statement can only start where a piece starts, so every one is matched. A split inside a quoted
    string leaves a piece that matches nothing, and the file is refused.
    """
    body = _sql_body(text)
    run: list[str] = []
    why: list[str] = []
    views: set[str] = set()
    granted: dict[str, bool] = {}
    if re.search(r'["\\]|\$\w*\$', body):
        why.append("it holds a double quote, a backslash or a $$ block, which this script does not read")
    if not re.sub(r"'(?:[^']|'')*'", "", body).isascii():
        why.append("it holds a letter outside plain ASCII, and Postgres and this script may read the name differently")
    if _nested_comment(text):
        why.append("it holds a comment inside a comment")
    for part in body.split(";"):
        st = " ".join(part.split())
        if not st or re.fullmatch(r"BEGIN|COMMIT", st, re.I):
            continue  # it runs in this script's own transaction
        run.append(part.strip())
        grant, view = _GRANT.fullmatch(st), _VIEW.fullmatch(st)
        if grant:
            for name in _names(grant["rels"]):
                granted[name] = granted.get(name, False) or not grant["cols"]
        elif view:
            views.add(view["rel"].lower())
            if problem := _view_problem(view["body"]):
                why.append(f"view {view['rel']} {problem}")
        elif not any(p.fullmatch(st) for p in _PLAIN):
            why.append(f"not a plain read, or a name without public. or orion_scope.: {st[:120]}")
    return run, why, views, granted


def granted_after_revoke(text: str) -> set[str]:
    """Relations a later GRANT gives back, so a REVOKE of one narrows the read instead of taking it away."""
    back: set[str] = set()
    for part in _sql_body(text).split(";"):
        if grant := _GRANT.fullmatch(" ".join(part.split())):
            back |= _names(grant["rels"])
        else:
            back -= {t.lower() for t in _revoke_targets(part)}
    return back


def live_refusals(views: set[str], granted: dict[str, bool], kinds: dict[str, str] | None) -> list[str]:
    """What only the database can say. kinds: relation -> relkind, for those that exist. None: it was not read."""
    if kinds is None:
        return ["could not read which relations exist"]
    return ([f"view {v} exists already, so this would replace it" for v in sorted(views) if v in kinds]
            + [f"{r} does not exist" for r in sorted(granted) if r not in kinds and r not in views]
            + [f"{r} is a table: grant named columns, because a whole-table grant also opens columns added later"
               for r, whole in sorted(granted.items()) if whole and kinds.get(r) in ("r", "p", "f", "m")])


def _kinds(names: set[str]) -> dict[str, str] | None:
    if not names:
        return {}
    quoted = ", ".join("'" + n.replace("'", "''") + "'" for n in sorted(names))
    sql = ("SELECT t || '|' || c.relkind::text FROM unnest(ARRAY[" + quoted + "]::text[]) AS t "
           "JOIN pg_class c ON c.oid = to_regclass(t)")
    try:
        out = subprocess.run(PSQL + ["-At", "-c", sql], capture_output=True, text=True, check=False, timeout=30)
    except (subprocess.SubprocessError, OSError):
        return None
    if out.returncode != 0:
        return None
    return dict(line.rsplit("|", 1) for line in out.stdout.splitlines() if "|" in line)


def _live_check():
    spec = importlib.util.spec_from_file_location("blind_live", HERE / "scripts" / "check_orion_readonly_blind_live.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _blind_columns_sql() -> str:
    """Both lists: the names the live check looks for, and the columns a dossier must not print."""
    listed = ", ".join(f"('public.{t}.{c}')" for t, cols in sorted(_live_check().dossier_blind().items()) for c in sorted(cols))
    return f"{_live_check().BLIND_COLUMNS_SQL} UNION VALUES {listed}"


_WHOLE_SQL = """SELECT c.oid, c.oid::regclass::text AS rel FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
 WHERE c.relkind IN ('r', 'p', 'f', 'm') AND left(n.nspname, 3) <> 'pg_' AND n.nspname <> 'information_schema'
   AND has_table_privilege('orion_readonly', c.oid, 'SELECT')"""


def _open_whole() -> list[int] | None:
    """Tables orion_readonly can select whole before the file runs. None: it was not read."""
    try:
        out = subprocess.run(PSQL + ["-At", "-c", f"SELECT oid FROM ({_WHOLE_SQL}) w"], capture_output=True, text=True, check=False, timeout=30)
    except (subprocess.SubprocessError, OSError):
        return None
    return [int(line) for line in out.stdout.split()] if out.returncode == 0 else None


# A function that reads with its owner's rights hands out what its owner can read. The mark changes when the function is
# made, replaced or altered, so one the file touched is not in the list taken before it.
_DEFINER_SQL = """SELECT p.oid::text || ':' || p.xmin::text AS mark, p.oid::regprocedure::text AS fn
  FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace
 WHERE p.prosecdef AND left(n.nspname, 3) <> 'pg_' AND n.nspname <> 'information_schema'
   AND has_function_privilege('orion_readonly', p.oid, 'EXECUTE')"""


def _definers() -> list[str] | None:
    """Marks of the owner's-rights functions orion_readonly can call before the file runs. None: it was not read."""
    try:
        out = subprocess.run(PSQL + ["-At", "-c", f"SELECT mark FROM ({_DEFINER_SQL}) d"], capture_output=True, text=True, check=False, timeout=30)
    except (subprocess.SubprocessError, OSError):
        return None
    return out.stdout.split() if out.returncode == 0 else None


def sealed_sql(whole_before: list[int], definers_before: list[str] | tuple[str, ...] = (), sep: str = ", ") -> str:
    """One text, or NULL: the listed blind columns orion_readonly can select under their own name, each table the
    file opened whole, and each owner's-rights function it made or changed that orion_readonly can call. A whole-table
    grant also opens every column added later, which nobody has looked at. The function is read from the catalog: the
    words SECURITY DEFINER can be built inside a DO block, where no reader of the file sees them."""
    gate = _live_check()
    known = ", ".join(f"'{c}'" for c in gate.KNOWN_OPEN)      # readable before this file, waiting on a decision; may be none
    marks = ", ".join(f"'{m}'" for m in definers_before if re.fullmatch(r"\d+:\d+", m))
    return f"""SELECT string_agg(DISTINCT col, '{sep}') FROM (
  SELECT col FROM ({gate.ARM_COLUMNS_SQL}) AS arms(col) WHERE col <> ALL (ARRAY[{known}]::text[])
  UNION SELECT 'everything the role ' || m.roleid::regrole::text || ' reads' FROM pg_auth_members m JOIN pg_roles r ON r.oid = m.member
   WHERE r.rolname = 'orion_readonly'
  UNION SELECT w.rel || ' as a whole table (name the columns instead)' FROM ({_WHOLE_SQL}) w
   WHERE w.oid <> ALL (ARRAY[{", ".join(map(str, whole_before))}]::oid[])
  UNION SELECT 'whatever the function ' || d.fn || ' returns (it reads with its owner''s rights)' FROM ({_DEFINER_SQL}) d
   WHERE d.mark <> ALL (ARRAY[{marks}]::text[])) AS found(col)"""


def _look(sql: str) -> set[str] | None:
    """What the last check would refuse, one item a line. Empty is nothing. None: it was not read, in two tries.
    The text is built once, before the file runs, so nothing that changes on disk afterwards can stop the second look."""
    for _ in range(2):
        try:
            out = subprocess.run(PSQL + ["-At", "-c", sql], capture_output=True, text=True, check=False, timeout=60)
        except (subprocess.SubprocessError, OSError):
            continue
        if out.returncode == 0:
            return {line.strip() for line in out.stdout.splitlines() if line.strip()}
    return None


_AS_OURSELVES = "RESET SESSION AUTHORIZATION;\nRESET ROLE;\nSET LOCAL search_path = pg_catalog, public;\n"


def _undo_when(problem_sql: str, text: str, record: str = "") -> str:
    """The last check. Nothing should run after it but COMMIT, so the row for Orion goes in first (the file may have put a
    trigger on that table), and what the file put off until COMMIT runs now. A file could still hide work that puts itself off again, so main() asks once
    more after the COMMIT."""
    return (_AS_OURSELVES + record + "SET CONSTRAINTS ALL IMMEDIATE;\n" + _AS_OURSELVES + "DO $blind$ DECLARE problem text; BEGIN\n"
            f"problem := ({problem_sql});\n"
            f"IF problem IS NOT NULL THEN RAISE EXCEPTION 'nothing was granted: {text}', problem; END IF;\nEND $blind$;\n")


_OWN_TRANSACTION = re.compile(rf"({_QUOTED})|(?:\A|(?<=;))\s*(?P<own>BEGIN|COMMIT)\s*;", re.S | re.I)


def opened_by(text: str) -> str:
    """What the file's own GRANT lines name for orion_readonly: "public.t (a, b); orion_scope.v". A grant built inside a
    DO block is not in it, so this is what the file says, not a census."""
    out: list[str] = []
    for part in _sql_body(text).split(";"):
        if grant := _GRANT.fullmatch(" ".join(part.split())):
            cols = " (" + ", ".join(c.strip().lower() for c in grant["cols"].strip("()").split(",")) + ")" if grant["cols"] else ""
            out += [name + cols for name in sorted(_names(grant["rels"]))]
    return "; ".join(out)


def record_sql(rel: str, blob: str, how: str, opened: str = "") -> str:
    """One row Orion can read: this file ran, now, by whose yes, and what its GRANT lines name. The question she was asked
    stays out of it, because it may describe blind data. Without the table (its migration has not run) the grant still goes
    through, and says so."""
    by = "juniper_prompt" if how.startswith("yes to the prompt") else "juniper_typed" if how else "standing_yes"
    values = ", ".join("'" + v.replace("'", "''") + "'" for v in (rel, blob, by, opened))
    return ("DO $record$ BEGIN\nIF to_regclass('public.orion_read_grant_applied') IS NULL THEN\n"
            "  RAISE NOTICE 'not recorded for Orion: the table orion_read_grant_applied does not exist yet';\nELSE\n"
            f"  INSERT INTO public.orion_read_grant_applied (grant_file, file_blob, approved_by, opened) VALUES ({values});\n"
            "END IF;\nEND $record$;\n")


def as_written_sql(text: str, whole_before: list[int] | None = None, record: str = "",
                   definers_before: list[str] | tuple[str, ...] = ()) -> tuple[str, str]:
    """(the whole file in this script's transaction, why it cannot be). For a file Juniper said yes to.
    A file that could end the transaction itself would commit before the last check, so it is refused."""
    if _nested_comment(text):
        return "", "it holds a comment inside a comment"
    body = _OWN_TRANSACTION.sub(lambda m: " " if m["own"] else m[0], _sql_body(text))
    bare = re.sub(f"({_QUOTED})", " ", body, flags=re.S | re.I)
    if re.search(r"\bWITH\s+HOLD\b|\bSET\s+CONSTRAINTS\b", body, re.I):
        return "", "it puts work off until after the last check (WITH HOLD, or SET CONSTRAINTS)"
    if re.search(r"\bSECURITY\s+DEFINER\b", body, re.I):
        return "", "it makes a function that reads with its owner's rights (SECURITY DEFINER), and the last check cannot see what it returns"
    if re.search(r"['\"$\\]|standard_conforming_strings|\b(?:COMMIT|ROLLBACK|ABORT|PREPARE)\b|\bSTART\s+TRANSACTION\b|(?:\A|;)\s*(?:BEGIN|END)\b", bare, re.I):
        return "", "it ends its own transaction, or holds a psql command or a quote this script cannot follow"
    return f"BEGIN;\n{body}\n;\n" + _undo_when(sealed_sql(whole_before or [], definers_before), "orion_readonly could then read %. Her yes does not cover that", record) + "COMMIT;\n", ""


def _was_put_to_her(rel: str, ask: str, also: tuple[str, ...] = ()) -> bool:
    """The hook writes an "asked" row before she answers, and the command only runs on a yes. No row for this session,
    file and sentence means the command came by a way the hook did not read. The newest one counts: she may have said no
    to an earlier version of the file (also), and the log does not hold her answers."""
    path = Path(os.environ.get("ORION_DEPLOY_PERMISSION_LOG") or Path.home() / ".orion" / "deploy_permission.jsonl")
    session = os.environ.get("CLAUDE_CODE_SESSION_ID")
    try:
        rows = path.read_text(encoding="utf-8").splitlines()[-500:]
    except OSError:
        return False
    for line in reversed(rows):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if (session and row.get("event") == "asked" and row.get("session_id") == session and ask in (row.get("claude_says") or [])
                and (put := [w for w in row.get("what") or [] if "beyond your standing yes" in w and Path(rel).name in w])):
            return any(all(part in w for part in also) for w in put)
    return False


def _session_command() -> str | None:
    """The shell command of the Claude tool call this script runs in. None: no Claude session started it. "": one did, but
    not through its shell tool. It is the outermost shell on purpose: that text is what the hook was given to read."""
    pid, args = os.getpid(), [""]
    while pid > 1:
        try:
            parent = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
            name = Path(f"/proc/{pid}/comm").read_text().strip()
            if name == "claude" or str(pid) == os.environ.get("CLAUDE_PID"):
                return args[2] if len(args) > 2 and args[1] in ("-c", "-lc") else ""
            args = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace").split("\0")
        except (OSError, ValueError, IndexError):
            return None
        pid = parent
    return None


def _hook_reads(command: str, rel: str, ask: str, also: tuple[str, ...] = ()) -> bool:
    """Does the hook find this file and sentence in the command? Then it asked before this very call, and the call only
    runs on a yes. An earlier question is no use: after a no, a way round the hook would find that one in the log."""
    spec = importlib.util.spec_from_file_location("deploy_hook", HERE / "scripts" / "hooks" / "deploy_permission_gate.py")
    hook = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["deploy_hook"] = hook      # its dataclasses look their module up
    spec.loader.exec_module(hook)
    try:
        found = hook.scan(command, hook.Ctx(os.getcwd()))
    except Exception:  # noqa: BLE001 - a command it cannot read is a command it did not ask about
        return False
    return any(all(part in f.what for part in ("beyond your standing yes", Path(rel).name, *also)) and f.ask_text == ask for f in found)


def _typed_yes(rel: str, unmerged: str = "") -> bool:
    print(f"{rel}{unmerged} goes beyond the standing yes for Orion's read grants. Only Juniper answers this. Type yes to run it: ", end="", file=sys.stderr, flush=True)
    return sys.stdin.readline().strip().lower() == "yes"


def her_yes(rel: str, pr: str = "", blob: str = "") -> tuple[str, str]:
    """(why there is no yes from Juniper, how she gave it). In a Claude session only the hook can ask her. Elsewhere she
    types it at a terminal. A cron job or another runner has neither, so it gets nothing.
    pr, blob: the file is not merged. Then her question must have named that pull request and this version of the file."""
    also = (f"NOT MERGED YET: this is version {blob[:12]} of the file, from pull request #{pr}",) if pr else ()
    command = _session_command()
    if command is None:
        if os.isatty(0):
            return ("", "typed yes at a terminal") if _typed_yes(rel, f" (NOT MERGED YET: version {blob[:12]}, pull request #{pr})" if pr else "") else ("she did not type yes", "")
        return "no Claude session and no terminal, so nobody could be asked", ""
    ask = os.environ.get("ORION_DEPLOY_ASK", "").strip()
    if not ask:
        return 'Juniper was not asked. Put ORION_DEPLOY_ASK="<what Orion could read, and why this was refused>" in front', ""
    check = subprocess.run([sys.executable, str(HERE / "scripts" / "install_deploy_permission_gate.py"), "--check"],
                           capture_output=True, check=False)
    if check.returncode != 0:
        return "the hook that asks Juniper is missing or out of date, so nobody was asked", ""
    if not _was_put_to_her(rel, ask, also):
        return "the hook wrote down no question to Juniper about this file from this session, so nobody was asked", ""
    if not _hook_reads(command, rel, ask, also):
        return "the hook cannot see this file and sentence in the command that is running, so she was not asked about this run", ""
    return "", f"yes to the prompt: {ask}"


#: The file was applied, and Orion may now read something blind. psql exits 1, 2 or 3 when it fails, so not one of those.
OPEN_AFTER_COMMIT = 4
NOTHING_NEW_AFTER_COMMIT = "NOTHING_NEW_AFTER_COMMIT"      # the log line of a look that ran and found nothing
#: The file was applied, and the look after the commit could not be done. Nobody knows yet.
NOT_CHECKED_AFTER_COMMIT = 5

GATE_LINE = re.compile(r"^(?P<at>\S+) .*?\bBLIND_GATE (?P<rest>\S.*)$")
GATE_MAX_AGE_S = 2.5 * 3600


def gate_refusal(now: datetime | None = None) -> str:
    """The standing yes rests on the blind check, so it waits while that check says a label may be readable, or says nothing."""
    path = Path(os.environ.get("ORION_REBUILD_LOG") or Path.home() / ".orion" / "post_pull_rebuild.log")
    try:
        lines = [m for m in map(GATE_LINE.match, path.read_text(encoding="utf-8", errors="replace").splitlines()) if m]
        age = ((now or datetime.now(timezone.utc)) - datetime.fromisoformat(lines[-1]["at"].replace("Z", "+00:00"))).total_seconds()
    except (OSError, IndexError, ValueError, TypeError):
        return f"no blind check result in {path}"
    rest = lines[-1]["rest"]
    if age > GATE_MAX_AGE_S:
        return f"the newest blind check is {age / 3600:.1f} hours old, so it is not running"
    kinds = re.search(r"\bkinds=(\S+)", rest)
    if rest.startswith("ok") or (kinds and not set(kinds[1].split(",")) & _live_check().LABEL_KINDS):
        return ""
    return f"the newest blind check is not ok: {rest[:200]}. Wait for the next one (every 2 hours)"


def problems_sql(relations: set[str], blind_sql: str) -> str:
    """One text, or NULL: why these relations may not be opened, following views down to their tables.
    By table, not by column: a view can rename a column, or return the whole row."""
    names = ", ".join(f"'{r}'" for r in sorted(relations))
    return f"""WITH RECURSIVE asked(name) AS (SELECT unnest(ARRAY[{names}]::text[])), reads(rel) AS (
  SELECT to_regclass(name)::oid FROM asked
  UNION
  SELECT d.refobjid FROM reads JOIN pg_rewrite r ON r.ev_class = reads.rel
    JOIN pg_depend d ON d.classid = 'pg_rewrite'::regclass AND d.objid = r.oid AND d.refclassid = 'pg_class'::regclass
), named AS (SELECT n.nspname AS ns, n.nspname || '.' || c.relname AS rel
  FROM reads JOIN pg_class c ON c.oid = reads.rel JOIN pg_namespace n ON n.oid = c.relnamespace
), blind(col) AS ({blind_sql})
SELECT string_agg(DISTINCT why, '; ') FROM (
  SELECT 'it reads a table that holds blind data: ' || blind.col FROM named
    JOIN blind ON regexp_replace(blind.col, '[.][^.]+$', '') = named.rel
  UNION ALL SELECT 'it reads outside public and orion_scope: ' || rel FROM named WHERE ns NOT IN ('public', 'orion_scope')
  UNION ALL SELECT 'the database does not find ' || name FROM asked WHERE to_regclass(name) IS NULL) AS found(why)"""


def guarded_sql(statements: list[str], relations: set[str], blind_sql: str, record: str = "") -> str:
    """The statements in one transaction that fails, and so grants nothing, when problems_sql finds one."""
    return ("BEGIN;\n" + "".join(f"{s};\n" for s in statements)
            + _undo_when(problems_sql(relations, blind_sql), "%. Ask Juniper", record) + "COMMIT;\n")


def _log_applied(rel: str, blob: str, asked: str) -> None:
    _log_line(f"GRANTED orion_readonly host={socket.gethostname()} file={rel} blob={blob[:12]}" + (f" juniper_said={asked!r}" if asked else ""))


def _log_line(what: str) -> None:
    path = Path(os.environ.get("ORION_APPLIED_GRANTS_LOG") or Path.home() / ".orion" / "applied_grants.log")
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {what}"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError as exc:
        print(f"applied, but not logged: {exc}", file=sys.stderr)


def fetch_argv(root: Path) -> list[str]:
    """Refresh the origin/main tip. A bare `main` writes FETCH_HEAD and leaves the tip stale."""
    return ["git", "-C", str(root), "fetch", "origin",
            "refs/heads/main:refs/remotes/origin/main"]


def _blob(root: Path, rel: str, commit: str = "origin/main") -> str | None:
    out = subprocess.run(
        ["git", "-C", str(root), "rev-parse", f"{commit}:{rel}"],
        capture_output=True, text=True, check=False,
    )
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def _local_blob(path: Path) -> str:
    return _blob_id(path.read_bytes())


def _blob_id(data: bytes) -> str:
    """git's id for these bytes, so what runs is what was compared: the file can change between two reads."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 -- git's own format


def _pr_head(root: Path, number: str) -> tuple[str, str]:
    """(the pushed head of this open pull request, why it cannot be used). A fork's branch is anyone's text."""
    try:
        out = subprocess.run(["gh", "pr", "view", number, "--json", "headRefOid,isCrossRepository,state"], cwd=root,
                             capture_output=True, text=True, check=False, timeout=30)
        pr = json.loads(out.stdout) if out.returncode == 0 else {}
    except (subprocess.SubprocessError, OSError, ValueError):
        pr = {}
    if not re.fullmatch(r"[0-9a-f]{40}", str(pr.get("headRefOid"))):
        return "", f"GitHub did not give the head of pull request #{number}"
    if pr.get("isCrossRepository") is not False:
        return "", f"pull request #{number} comes from a fork"
    if pr.get("state") != "OPEN":
        return "", f"pull request #{number} is not open. If it is merged, run this without --pr"
    got = subprocess.run(["git", "-C", str(root), "fetch", "-q", "--no-write-fetch-head", "origin", f"refs/pull/{number}/head"],
                         capture_output=True, check=False)
    return (pr["headRefOid"], "") if got.returncode == 0 else ("", f"could not fetch pull request #{number}")


def main(argv: list[str] | None = None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    ask = "--ask-juniper" in args
    args = [a for a in args if a != "--ask-juniper"]
    pr = ""
    if "--pr" in args[:-1]:
        at = args.index("--pr")
        pr = args[at + 1]
        del args[at:at + 2]
    if len(args) != 1 or args[0].startswith("-") or pr and not (ask and re.fullmatch(r"[1-9]\d*", pr)):
        print("usage: python3 scripts/apply_orion_readonly_grant.py <sql-file> [--ask-juniper [--pr <number>]]\n"
              "--pr takes a file that is not merged yet, so it only works with Juniper's own yes (--ask-juniper).", file=sys.stderr)
        return 2
    path = Path(args[0])
    if not path.is_file():
        print(f"no such file: {path}", file=sys.stderr)
        return 2
    path = path.resolve()
    # Read once. These bytes are what she is asked about, what is compared with GitHub's copy, and what runs.
    data = path.read_bytes()
    text, blob = data.decode("utf-8"), _blob_id(data)
    how = ""
    if ask:
        reason, how = her_yes(args[0], pr, blob)
        if reason:
            print(f"refusing: {reason}", file=sys.stderr)
            return 1
    try:
        rel = str(path.relative_to(ROOT))
    except ValueError:
        print(f"{path} is outside the repo", file=sys.stderr)
        return 2
    fetched = subprocess.run(fetch_argv(ROOT), check=False)
    if fetched.returncode != 0:
        print("could not refresh origin/main", file=sys.stderr)
        return 2
    if pr:
        head, reason = _pr_head(ROOT, pr)
        reason = reason or refuse_reason(rel=rel, main_blob=_blob(ROOT, rel, head), local_blob=blob, text=text, where=f"pull request #{pr}")
        how += f" (not merged yet, pull request #{pr})"
    else:
        reason = refuse_reason(rel=rel, main_blob=_blob(ROOT, rel), local_blob=blob, text=text)
        if reason.endswith("origin/main"):
            reason += ". Not merged yet? Juniper can still say yes to it: --ask-juniper --pr <number>"
    if reason:
        print(f"refusing: {reason}", file=sys.stderr)
        return 1
    targets = _revoke_targets(text)
    for name in targets:
        print(f"revoke: {name}", file=sys.stderr)
    again = granted_after_revoke(text)
    lost = [t for t in targets if t.lower() not in again]
    reason = revoke_refusal(lost, _currently_readable(lost))
    if reason:
        print(f"refusing: {reason}", file=sys.stderr)
        return 1
    whole, definers = _open_whole(), _definers()
    if whole is None or definers is None:
        print("refusing: could not read which tables are open whole, or which functions read with their owner's rights", file=sys.stderr)
        return 1
    look = sealed_sql(whole, definers, sep="\n")
    before = _look(look)
    if before is None:
        print("refusing: could not read what orion_readonly can read now, so the look after the commit would have nothing to compare", file=sys.stderr)
        return 1
    if ask:
        sql, reason = as_written_sql(text, whole, record_sql(rel, blob, how, opened_by(text)), definers)
        if reason:
            print(f"refusing: {reason}. Rewrite the file.", file=sys.stderr)
            return 1
    else:
        run, why, views, granted = plain_read(text)
        why = why or live_refusals(views, granted, _kinds(views | set(granted)))
        if why:
            print("refusing: Juniper's standing yes does not cover this file.", file=sys.stderr)
            for line in why:
                print(f"  {line}", file=sys.stderr)
            print('Ask her: ORION_DEPLOY_ASK="<what Orion could read, and why this was refused>" ... --ask-juniper  (no $ or backtick in the sentence)', file=sys.stderr)
            return 1
        if reason := gate_refusal():
            print(f"refusing: {reason}", file=sys.stderr)
            return 1
        sql = guarded_sql(run, views | set(granted), _blind_columns_sql(), record_sql(rel, blob, how, opened_by(text)))
    sys.stderr.write(text if text.endswith("\n") else text + "\n")
    proc = subprocess.run(PSQL, input=sql, text=True, check=False)
    if proc.returncode == 0:
        # The receipt first: the grant is live, whatever the look after it finds. What that finds is a second line.
        _log_applied(rel, blob, how)
        after = _look(look)
        if after is None:
            print("APPLIED, BUT THE CHECK AFTER THE COMMIT DID NOT RUN. Run scripts/check_orion_readonly_blind_live.py --columns.", file=sys.stderr)
            _log_line(f"NOT_CHECKED_AFTER_COMMIT file={rel} blob={blob[:12]}")
            return NOT_CHECKED_AFTER_COMMIT
        if shown := ", ".join(sorted(after - before)):
            print(f"APPLIED, AND ORION MAY NOW READ SOMETHING BLIND: {shown}. Tell Juniper now.", file=sys.stderr)
            _log_line(f"OPEN_AFTER_COMMIT file={rel} blob={blob[:12]} what={shown!r}")
            return OPEN_AFTER_COMMIT
        if after:      # true, and not this file's doing: the live check owns it
            print(f"note: readable before this file as well, so not opened by it: {', '.join(sorted(after))}", file=sys.stderr)
        # Without this line a run that was killed before its look reads the same as a run that looked and found nothing.
        _log_line(f"{NOTHING_NEW_AFTER_COMMIT} file={rel} blob={blob[:12]}")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())

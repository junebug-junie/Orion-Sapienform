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
    (BLIND_COLUMNS_SQL in check_orion_readonly_blind_live.py, BLIND_COLUMNS in orion/sky_trail/blind.py). That is checked in the transaction, before COMMIT.
What it runs is the text it checked. Not seen: a blind column that neither list has (issue #5248), and a
view that returns a whole row under another name.

By table and not by column on purpose: columns that nobody listed have given the arm away before (frame_dispatch_count,
settlement_state, offered_at). When an experiment ends, take its table off the list.

A refused file needs Juniper's own yes to that file. --ask-juniper runs it as written, and in a Claude session it needs
ORION_DEPLOY_ASK="<what Orion could read, and why this was refused>" in front: scripts/hooks/deploy_permission_gate.py
then shows her a yes/no prompt. No yes switches off the last check: a file after which orion_readonly could select a
listed blind column under its own name is undone (sealed_sql). Each applied file is one line in
~/.orion/applied_grants.log (ORION_APPLIED_GRANTS_LOG).
"""
from __future__ import annotations

import ast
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


def refuse_reason(*, rel: str, main_blob: str | None, local_blob: str, text: str) -> str:
    if main_blob is None:
        return f"{rel} is not on origin/main"
    if main_blob != local_blob:
        return f"{rel} does not match origin/main"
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


def _assigned(path: str, name: str) -> ast.expr:
    """The value a module gives a name. Read, not imported: these packages need pydantic, which the host's python3 lacks."""
    for node in ast.parse((HERE / path).read_text(encoding="utf-8")).body:
        targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets if isinstance(node, ast.Assign) else []
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return node.value
    raise LookupError(f"{name} is not in {path}")


def dossier_blind() -> dict[str, set[str]]:
    """BLIND_COLUMNS in orion/sky_trail/blind.py, table -> columns. 'payload_json.arm' is a key inside payload_json."""
    dream = set(ast.literal_eval(_assigned("orion/dream/introspect_sql.py", "BLIND_FORBIDDEN_COLUMNS")))
    out: dict[str, set[str]] = {}
    value = _assigned("orion/sky_trail/blind.py", "BLIND_COLUMNS")
    for key, call in zip(value.keys, value.values):
        given = call.args[0]
        cols = dream if isinstance(given, ast.Name) and given.id == "DREAM_BLIND" else ast.literal_eval(given)
        out[key.value] = {c.split(".")[0] for c in cols}
    return out


def _live_check():
    spec = importlib.util.spec_from_file_location("blind_live", HERE / "scripts" / "check_orion_readonly_blind_live.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _blind_columns_sql() -> str:
    """Both lists: the names the live check looks for, and the columns a dossier must not print."""
    listed = ", ".join(f"('public.{t}.{c}')" for t, cols in sorted(dossier_blind().items()) for c in sorted(cols))
    return f"{_live_check().BLIND_COLUMNS_SQL} UNION VALUES {listed}"


def sealed_sql() -> str:
    """One text, or NULL: the listed blind columns orion_readonly can select under their own name."""
    listed = ", ".join(f"('{t}', '{c}')" for t, cols in sorted(dossier_blind().items()) for c in sorted(cols))
    return f"""SELECT string_agg(DISTINCT col, ', ') FROM (
  SELECT * FROM ({_live_check().ARM_COLUMNS_SQL}) AS arms
  UNION SELECT 'public.' || c.table_name || '.' || c.column_name FROM information_schema.columns c
    JOIN (VALUES {listed}) AS v(t, k) ON c.table_schema = 'public' AND c.table_name = v.t AND c.column_name = v.k
   WHERE has_column_privilege('orion_readonly', format('public.%I', c.table_name), c.column_name, 'SELECT')) AS found(col)"""


def _undo_when(problem_sql: str, text: str) -> str:
    return ("RESET SESSION AUTHORIZATION;\nRESET ROLE;\nSET LOCAL search_path = pg_catalog, public;\nDO $blind$ DECLARE problem text; BEGIN\n"
            f"problem := ({problem_sql});\n"
            f"IF problem IS NOT NULL THEN RAISE EXCEPTION 'nothing was granted: {text}', problem; END IF;\nEND $blind$;\n")


_OWN_TRANSACTION = re.compile(rf"({_QUOTED})|(?:\A|(?<=;))\s*(?P<own>BEGIN|COMMIT)\s*;", re.S | re.I)


def as_written_sql(text: str) -> tuple[str, str]:
    """(the whole file in this script's transaction, why it cannot be). For a file Juniper said yes to.
    A file that could end the transaction itself would commit before the last check, so it is refused."""
    if _nested_comment(text):
        return "", "it holds a comment inside a comment"
    body = _OWN_TRANSACTION.sub(lambda m: " " if m["own"] else m[0], _sql_body(text))
    bare = re.sub(f"({_QUOTED})", " ", body, flags=re.S | re.I)
    if re.search(r"['\"$\\]|standard_conforming_strings|\b(?:COMMIT|ROLLBACK|ABORT|PREPARE)\b|\bSTART\s+TRANSACTION\b|(?:\A|;)\s*(?:BEGIN|END)\b", bare, re.I):
        return "", "it ends its own transaction, or holds a psql command or a quote this script cannot follow"
    return f"BEGIN;\n{body}\n;\n" + _undo_when(sealed_sql(), "orion_readonly could then read %. Her yes does not cover that") + "COMMIT;\n", ""


def _was_put_to_her(rel: str, ask: str) -> bool:
    """The hook writes an "asked" row before she answers, and the command only runs on a yes. No row for this session,
    file and sentence means the command came by a way the hook did not read."""
    path = Path(os.environ.get("ORION_DEPLOY_PERMISSION_LOG") or Path.home() / ".orion" / "deploy_permission.jsonl")
    session = os.environ.get("CLAUDE_CODE_SESSION_ID")
    try:
        rows = path.read_text(encoding="utf-8").splitlines()[-500:]
    except OSError:
        return False
    for line in rows:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if (session and row.get("event") == "asked" and row.get("session_id") == session and ask in (row.get("claude_says") or [])
                and any("beyond your standing yes" in w and Path(rel).name in w for w in row.get("what") or [])):
            return True
    return False


def not_asked(rel: str) -> str:
    """Why nobody put this file to Juniper, or "". Only the hook turns ORION_DEPLOY_ASK into a question, so it must be
    installed, and current: an older copy does not know this script. A terminal means a person typed the command."""
    if not os.environ.get("CLAUDECODE") or any(os.isatty(fd) for fd in (0, 1, 2)):
        return ""
    ask = os.environ.get("ORION_DEPLOY_ASK", "").strip()
    if not ask:
        return 'Juniper was not asked. Put ORION_DEPLOY_ASK="<what Orion could read, and why this was refused>" in front'
    check = subprocess.run([sys.executable, str(HERE / "scripts" / "install_deploy_permission_gate.py"), "--check"],
                           capture_output=True, check=False)
    if check.returncode != 0:
        return "the hook that asks Juniper is missing or out of date, so nobody was asked"
    return "" if _was_put_to_her(rel, ask) else "the hook wrote down no question to Juniper about this file from this session, so nobody was asked"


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


def guarded_sql(statements: list[str], relations: set[str], blind_sql: str) -> str:
    """The statements in one transaction that fails, and so grants nothing, when problems_sql finds one."""
    return ("BEGIN;\n" + "".join(f"{s};\n" for s in statements)
            + _undo_when(problems_sql(relations, blind_sql), "%. Ask Juniper") + "COMMIT;\n")


def _log_applied(rel: str, blob: str, asked: str) -> None:
    path = Path(os.environ.get("ORION_APPLIED_GRANTS_LOG") or Path.home() / ".orion" / "applied_grants.log")
    line = (f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} GRANTED orion_readonly host={socket.gethostname()} "
            f"file={rel} blob={blob[:12]}" + (f" juniper_was_asked={asked!r}" if asked else ""))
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


def _blob(root: Path, rel: str) -> str | None:
    out = subprocess.run(
        ["git", "-C", str(root), "rev-parse", f"origin/main:{rel}"],
        capture_output=True, text=True, check=False,
    )
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def _local_blob(path: Path) -> str:
    out = subprocess.run(["git", "hash-object", str(path)], capture_output=True, text=True, check=True)
    return out.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    ask = "--ask-juniper" in args
    args = [a for a in args if a != "--ask-juniper"]
    if len(args) != 1 or args[0].startswith("-"):
        print("usage: python3 scripts/apply_orion_readonly_grant.py <sql-file> [--ask-juniper]", file=sys.stderr)
        return 2
    if ask and (reason := not_asked(args[0])):
        print(f"refusing: {reason}", file=sys.stderr)
        return 1
    path = Path(args[0])
    if not path.is_file():
        print(f"no such file: {path}", file=sys.stderr)
        return 2
    path = path.resolve()
    try:
        rel = str(path.relative_to(ROOT))
    except ValueError:
        print(f"{path} is outside the repo", file=sys.stderr)
        return 2
    fetched = subprocess.run(fetch_argv(ROOT), check=False)
    if fetched.returncode != 0:
        print("could not refresh origin/main", file=sys.stderr)
        return 2
    text = path.read_text()
    blob = _local_blob(path)
    reason = refuse_reason(rel=rel, main_blob=_blob(ROOT, rel), local_blob=blob, text=text)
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
    if ask:
        sql, reason = as_written_sql(text)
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
            print('Ask her: ORION_DEPLOY_ASK="<what Orion could read, and why this was refused>" ... --ask-juniper', file=sys.stderr)
            return 1
        sql = guarded_sql(run, views | set(granted), _blind_columns_sql())
    sys.stderr.write(text if text.endswith("\n") else text + "\n")
    proc = subprocess.run(PSQL, input=sql, text=True, check=False)
    if proc.returncode == 0:
        _log_applied(rel, blob, (os.environ.get("ORION_DEPLOY_ASK") or "at a terminal") if ask else "")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())

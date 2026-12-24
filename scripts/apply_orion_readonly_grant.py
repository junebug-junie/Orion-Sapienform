#!/usr/bin/env python3
"""Apply one GRANT file for orion_readonly, only when the file is the copy on origin/main.

A grant applied before its file reached main left the blind gate red for hours (issue #4921).
Raw docker psql can still bypass this. This is the door to use.

  python3 scripts/apply_orion_readonly_grant.py scripts/sql/<file>.sql

Juniper's standing yes (.agents/wiki/access.md) covers plain reads only, so this script enforces that. It refuses a
file with any other statement: a grant to another role, a write right, a whole-table grant on a table (it would also
open columns added later), a view that exists already or selects *, DO blocks. What it runs is the text it checked,
in one transaction, and that transaction fails when orion_readonly could read a known blind column at its end
(ARM_COLUMNS_SQL in check_orion_readonly_blind_live.py). A blind value under an unknown name is not seen (issue #5248).

A refused file needs Juniper's own yes. With it, --juniper-said "<her words>" runs the file as written, without those
checks. Each applied file is one line in ~/.orion/applied_grants.log (ORION_APPLIED_GRANTS_LOG).
"""
from __future__ import annotations

import importlib.util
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


def _sql_body(text: str) -> str:
    """Drop block comments and line comments. A mention of the role in a comment does not count."""
    stripped = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    lines = []
    for line in stripped.splitlines():
        if line.lstrip().startswith("--"):
            continue
        lines.append(line.split("--", 1)[0])
    return "\n".join(lines)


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
        "WHERE has_table_privilege('orion_readonly', to_regclass(t), 'SELECT')"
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


_NAME = r'(?:"[^"]+"|[A-Za-z_][\w$]*)'
_REL = rf"{_NAME}(?:\.{_NAME})?"
_GRANT = re.compile(rf"GRANT SELECT ?(?P<cols>\([^()]*\))? ?ON (?:TABLE )?(?P<rels>{_REL}(?: ?, ?{_REL})*) TO orion_readonly", re.I)
_VIEW = re.compile(rf"CREATE (?:OR REPLACE )?VIEW (?P<rel>{_REL})(?: WITH \([^()]*\))? AS (?:SELECT|WITH)\b.*", re.I)
_STAR = re.compile(r"(?:\bSELECT(?: DISTINCT)?|,) ?(?:[\w\"]+\.)*\*", re.I)
_PLAIN = tuple(re.compile(p, re.I) for p in (
    r"SET LOCAL lock_timeout ?(?:=|TO) ?'\w+'",
    r"CREATE SCHEMA IF NOT EXISTS orion_scope",
    r"GRANT USAGE ON SCHEMA (?:public|orion_scope) TO orion_readonly",
    r"REVOKE [^;']+ FROM orion_readonly",
))


def _qualified(name: str) -> str:
    name = name.strip().replace('"', "")
    return name if "." in name else f"public.{name}"


def plain_read(text: str) -> tuple[list[str], list[str], set[str], set[str]]:
    """(statements to run, why the file is more than a plain read, views it makes, relations it opens whole).

    A real statement can only start where a piece starts, so every one is matched. A split inside a quoted
    string leaves a piece that matches nothing, and the file is refused.
    """
    body = _sql_body(text)
    run: list[str] = []
    why: list[str] = []
    views: set[str] = set()
    whole: set[str] = set()
    if "\\" in body or re.search(r"\$\w*\$", body):
        why.append("it holds a backslash or a $$ block, which this script does not read")
    for part in body.split(";"):
        st = " ".join(part.split())
        if not st or re.fullmatch(r"BEGIN|COMMIT", st, re.I):
            continue  # it runs in this script's own transaction
        run.append(part.strip())
        grant, view = _GRANT.fullmatch(st), _VIEW.fullmatch(st)
        if grant:
            if not grant["cols"]:
                whole |= {_qualified(n) for n in grant["rels"].split(",")}
        elif view:
            views.add(_qualified(view["rel"]))
            if _STAR.search(st):
                why.append(f"view {_qualified(view['rel'])} selects *, not named columns")
        elif not any(p.fullmatch(st) for p in _PLAIN):
            why.append(f"not a plain read: {st[:120]}")
    return run, why, views, whole


def live_refusals(views: set[str], whole: set[str], kinds: dict[str, str] | None) -> list[str]:
    """What only the database can say. kinds: relation -> relkind, for those that exist. None: it was not read."""
    if kinds is None:
        return ["could not read which relations exist"]
    return ([f"view {v} exists already, so this would replace it" for v in sorted(views) if v in kinds]
            + [f"{r} is a table: grant named columns, because a whole-table grant also opens columns added later"
               for r in sorted(whole - views) if kinds.get(r) in ("r", "p", "f", "m")])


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


def _arm_columns_sql() -> str:
    spec = importlib.util.spec_from_file_location("blind_live", ROOT / "scripts" / "check_orion_readonly_blind_live.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.ARM_COLUMNS_SQL


def guarded_sql(statements: list[str], arm_sql: str) -> str:
    """The statements in one transaction that fails, and so grants nothing, when a known blind column is readable."""
    return "BEGIN;\n" + "".join(f"{s};\n" for s in statements) + (
        "DO $blind$ DECLARE seen text; BEGIN\n"
        f"SELECT string_agg(c, ', ') INTO seen FROM ({arm_sql}) AS x(c);\n"
        "IF seen IS NOT NULL THEN RAISE EXCEPTION 'nothing was granted: orion_readonly could read blind columns: %', seen;"
        " END IF;\nEND $blind$;\nCOMMIT;\n")


def _log_applied(rel: str, blob: str, juniper_said: str) -> None:
    path = Path(os.environ.get("ORION_APPLIED_GRANTS_LOG") or Path.home() / ".orion" / "applied_grants.log")
    line = (f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} GRANTED orion_readonly host={socket.gethostname()} "
            f"file={rel} blob={blob[:12]}" + (f" juniper_said={juniper_said!r}" if juniper_said else ""))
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
    juniper_said = ""
    if len(args) == 3 and args[1] == "--juniper-said":
        juniper_said = " ".join(args.pop().split())
        args.pop()
        if not juniper_said:
            args = []
    if len(args) != 1:
        print('usage: python3 scripts/apply_orion_readonly_grant.py <sql-file> [--juniper-said "<her words>"]', file=sys.stderr)
        return 2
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
    reason = revoke_refusal(targets, _currently_readable(targets))
    if reason:
        print(f"refusing: {reason}", file=sys.stderr)
        return 1
    sql = text
    if not juniper_said:
        run, why, views, whole = plain_read(text)
        why = why or live_refusals(views, whole, _kinds(views | whole))
        if why:
            print("refusing: Juniper's standing yes does not cover this file.", file=sys.stderr)
            for line in why:
                print(f"  {line}", file=sys.stderr)
            print('Ask her. With her yes: --juniper-said "<her words>"', file=sys.stderr)
            return 1
        sql = guarded_sql(run, _arm_columns_sql())
    sys.stderr.write(text if text.endswith("\n") else text + "\n")
    proc = subprocess.run(PSQL, input=sql, text=True, check=False)
    if proc.returncode == 0:
        _log_applied(rel, blob, juniper_said)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())

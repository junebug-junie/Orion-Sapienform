#!/usr/bin/env python3
"""Apply one GRANT file for orion_readonly, only when the file is the copy on origin/main.

A grant applied before its file reached main left the blind gate red for hours (issue #4921).
Raw docker psql can still bypass this. This is the door to use.

  python3 scripts/apply_orion_readonly_grant.py scripts/sql/<file>.sql
"""
from __future__ import annotations

import re
import subprocess
import sys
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
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("usage: python3 scripts/apply_orion_readonly_grant.py <sql-file>", file=sys.stderr)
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
    reason = refuse_reason(rel=rel, main_blob=_blob(ROOT, rel), local_blob=_local_blob(path), text=text)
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
    sys.stderr.write(text if text.endswith("\n") else text + "\n")
    proc = subprocess.run(PSQL, input=text, text=True, check=False)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())

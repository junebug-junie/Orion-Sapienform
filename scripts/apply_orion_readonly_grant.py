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


def refuse_reason(*, rel: str, main_blob: str | None, local_blob: str, text: str) -> str:
    if main_blob is None:
        return f"{rel} is not on origin/main"
    if main_blob != local_blob:
        return f"{rel} does not match origin/main"
    if "orion_readonly" not in text.lower() or re.search(r"\bGRANT\b", text, re.I) is None:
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
    proc = subprocess.run(PSQL, input=text, text=True, check=False)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())

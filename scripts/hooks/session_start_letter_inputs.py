#!/usr/bin/env python3
"""SessionStart: two things about Orion's replies that wait for a daily letter (orion_letter_input) and that no one
would notice otherwise (Orion's third review of PR #5758, question 2).

1. A reply no letter ever showed. A letter looks back 3 days (LETTER_INPUT_LOOKBACK in
   services/orion-durable-runs/app/orion_day_store.py). After that the reply stays unused for good. Named for about a week.
2. The first reply about an attention win has landed while issue #5782 is still open: its live proofs can be made now.
   Once that issue is closed, this part says nothing and can be deleted.

Counts and dates only, never a reply's text. Silence means nothing to say, or a host without the database, or a table
that is not made yet. A read that failed says so, also when docker does not answer.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROOF_ISSUE = 5782
DATABASE_CONTAINER = "orion-athena-sql-db"
# The last letter that can still show a reply is written on the fourth day after it was stored.
NEVER_SHOWN_DAYS = 4
NAMED_UNTIL_DAYS = 11
READ_FAILED = "Orion's replies for the daily letter could not be checked (orion_letter_input)."
SQL = f"""
SELECT count(*) FILTER (WHERE used_by_letter_date IS NULL AND stored_at < now() - interval '{NEVER_SHOWN_DAYS} days'
                          AND stored_at > now() - interval '{NAMED_UNTIL_DAYS} days'),
       to_char(min(stored_at) FILTER (WHERE used_by_letter_date IS NULL
                          AND stored_at < now() - interval '{NEVER_SHOWN_DAYS} days'
                          AND stored_at > now() - interval '{NAMED_UNTIL_DAYS} days') AT TIME ZONE 'UTC', 'YYYY-MM-DD'),
       to_char(min(stored_at) FILTER (WHERE about_ref LIKE 'attention\\_win:%') AT TIME ZONE 'UTC', 'YYYY-MM-DD'),
       coalesce(bool_or(used_by_letter_date IS NOT NULL) FILTER (WHERE about_ref LIKE 'attention\\_win:%'), false)
  FROM public.orion_letter_input
"""


def read(query) -> tuple[int, str, str, bool] | None:
    """(never shown, oldest of them, first reply about a win, was one of those shown), or None: no table yet.
    query: SQL -> psql's unaligned lines."""
    if query("SELECT to_regclass('public.orion_letter_input') IS NOT NULL") != ["t"]:
        return None
    lost, oldest, first_win, shown = query(SQL)[0].split("|")
    return int(lost), oldest, first_win, shown == "t"


def text(row: tuple | None, issue_open) -> str:
    """issue_open is asked only when a reply about a win exists."""
    if row is None:
        return ""
    lost, oldest, first_win, shown = row
    lines = []
    if lost:
        lines.append(f"{lost} of Orion's replies (oldest stored {oldest} UTC) are not marked as shown in any daily "
                     "letter, and are too old for the next one. Either those letters failed, or the mark was refused "
                     "(letter_inputs_mark_error in the letter run's finish detail).")
    if first_win and issue_open():
        ready = "parts 2 and 3" if shown else "part 2 now, and part 3 after the next letter"
        lines.append(f"Orion's first reply about an attention win was stored on {first_win} UTC. "
                     f"Prove it live: issue #{PROOF_ISSUE}, {ready}.")
    return "\n".join(lines)


def proof_issue_open() -> bool:
    """True also when GitHub does not answer: a reminder too many is better than none."""
    try:
        out = subprocess.run(["gh", "issue", "view", str(PROOF_ISSUE), "-R", "junebug-junie/Orion-Sapienform",
                              "--json", "state", "--jq", ".state"], capture_output=True, text=True, timeout=6)
    except (OSError, subprocess.TimeoutExpired):
        return True
    return out.stdout.strip() != "CLOSED"


def database_on_this_host(container: str) -> bool:
    """False only when docker says there is no such container, or there is no docker. Any other trouble is raised:
    it must not look like a host without the database."""
    try:
        out = subprocess.run(["docker", "container", "inspect", "-f", "{{.State.Running}}", container],
                             capture_output=True, text=True, timeout=4)
    except FileNotFoundError:
        return False
    if out.returncode and "no such container" in out.stderr.lower():
        return False
    out.check_returncode()
    return True   # stopped: psql then fails, and that is said


def session_text() -> str:
    # psql in the database container, like session_start_readonly_grants.py: a hook runs in the system Python, which has no
    # Postgres driver.
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    try:
        from check_orion_readonly_blind_live import _psql
        if not database_on_this_host(DATABASE_CONTAINER):
            return ""  # circe
        row = read(lambda sql: _psql(sql, timeout=4))   # 4 + 4 + 4 + 6 s stay under the hook's 25 s in settings.json
    except Exception:  # noqa: BLE001 -- never blocks a session, never looks like a clean result
        return READ_FAILED
    return text(row, proof_issue_open)


def main() -> None:
    said = session_text()
    if said:
        sys.stdout.write(json.dumps({
            "hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": said}
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()

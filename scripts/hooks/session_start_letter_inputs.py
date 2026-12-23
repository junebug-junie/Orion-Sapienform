#!/usr/bin/env python3
"""SessionStart: two things about Orion's replies that wait for a daily letter (orion_letter_input) and that no one
would notice otherwise (Orion's third review of PR #5758, question 2).

1. A reply no letter ever showed. A letter looks back 3 days (LETTER_INPUT_LOOKBACK in
   services/orion-durable-runs/app/orion_day_store.py). After that the reply stays unused for good. Named for 30 days.
2. The first reply about an attention win has landed while issue #5782 is still open: its live proofs can be made now.
   Once that issue is closed, this part says nothing and can be deleted.

Counts and dates only, never a reply's text. Silence means nothing to say, or a host without the database, or a table
that is not made yet. A read that failed says so.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROOF_ISSUE = 5782
# The last letter that can still show a reply is written on the fourth day after it was stored.
NEVER_SHOWN_DAYS = 4
READ_FAILED = "Orion's replies for the daily letter could not be checked (orion_letter_input)."
SQL = f"""
SELECT count(*) FILTER (WHERE used_by_letter_date IS NULL AND stored_at < now() - interval '{NEVER_SHOWN_DAYS} days'
                          AND stored_at > now() - interval '30 days'),
       to_char(min(stored_at) FILTER (WHERE used_by_letter_date IS NULL
                          AND stored_at < now() - interval '{NEVER_SHOWN_DAYS} days'
                          AND stored_at > now() - interval '30 days') AT TIME ZONE 'UTC', 'YYYY-MM-DD'),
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
        lines.append(f"{lost} of Orion's replies (oldest stored {oldest} UTC) were never shown in a daily letter and no "
                     "longer can be. Find out which letters failed: orion_letter_input where used_by_letter_date is null.")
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


def session_text() -> str:
    # psql in the database container, like session_start_readonly_grants.py: a hook runs in the system Python, which has no
    # Postgres driver.
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    try:
        import apply_post_pull_migrations as migrate
        from check_orion_readonly_blind_live import _psql
        if not migrate.container_running(os.environ)[0]:
            return ""  # not the host with the database (circe)
        row = read(lambda sql: _psql(sql, timeout=5))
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

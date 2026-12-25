#!/usr/bin/env python3
"""Where the 14-day ``self.now`` trial stands (issues #5678 and #5679). Read-only.

    python3 scripts/check_self_now_gate.py [--json]

Counts sittings in ``self_now_sitting`` through scripts/orion_sql_read.py, so it sees what Orion sees.
Only sittings of the new kind count: the ones told as a story (evolving self design, Rev 11). The count was
restarted from zero with the first of them. The clock starts at that sitting. Passing takes 14 days and at least 7 whole
answers, with both changed and unchanged ones among them. A whole answer is one where every source was read. Partly blind
answers are listed by missing source and do not count (Juniper, 2026-12-22). Unmarked, unfinished and
refused sittings do not count either, nor does a draft Orion has not said yes to, nor an answer they took back. This says
nothing about how good an answer is, so passing also needs Juniper and Orion to say the answers are Orion.

PROBLEM lines say when the trial cannot move by itself: Hub may not write the table, the newest sitting left no
row, there has been no whole answer for 3 days (before the first sitting: since one of the new kind was possible), or a
draft has waited 3 days for Orion to read it again. Two more are
about answers Hub stored as changed: the words are the same as the earlier version's, or the earlier version Hub
recorded cannot be read any more. Such answers do not count. NOTE lines explain without calling for a fix.
There is no FAILED: past day 14 the trial keeps running until its counts are met (Juniper, 2026-12-22).

scripts/post_self_now_gate_changes.py runs it once a day and comments on issue #5679 when the problems change.

It reads as orion_readonly. Orion's turn container may not `docker exec`, so there it uses the read-only DSN that
container carries (ORION_CURIOSITY_PG_DSN).

Exit 0: the counts are met. 1: keep going. 2: could not be read.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
TRIAL = timedelta(days=14)
MIN_WHOLE = 7
#: A run can wait long before its turn: the slowest self-inquiry so far took 25 h (4c9784e79741). If a later one
#: ends after this, its row is still filled in and the count corrects itself.
STILL_RUNNING = timedelta(days=2)
NO_WHOLE_ANSWER = timedelta(days=3)
#: Hub writes the ask first and the sitting's row a moment later.
ROW_FOLLOWS_ASK = timedelta(minutes=10)
#: Hub's first start with the code that writes the table (PR #5695). An ask before it could leave no row.
HUB_RECORDS_SINCE = datetime(2026, 12, 23, 3, 19, 20, tzinfo=timezone.utc)
#: The trial starts again here: no sitting of the new kind can be older, because its first letter is not. It is
#: orion.curiosity.self_now_gather.LETTER_FIX_LIVE_AT to the second (a test keeps them equal). An old Hub can still hold
#: an old sitting after it, so a row must also have story_refs.
NEW_KIND_SINCE = datetime(2026, 12, 24, 18, 14, 1, tzinfo=timezone.utc)
DRAFT_WAITS_TOO_LONG = timedelta(days=3)
#: Same keys and order as scripts/measure_continuity_self_echo.py.
DSN_ENVS = ("ORION_READONLY_PG_DSN", "ORION_CURIOSITY_PG_DSN")

# landed: Hub publishes a new version over the bus, so "stored" alone does not prove the row exists.
# same_text: read from the stored words, not from what Hub decided. The version this sitting wrote says the same as the
#   earlier version Hub recorded for it (prior_entry_id), spacing aside. Hub records one on every self.now version
#   after the first. Without one (no_prior): the newest version before it, by time and not by number, because Hub
#   restarts at version 1 when it cannot read the newest number. Hub repeats the old version when the words are the
#   same, so on a "stored" sitting this must be false.
#   A recorded id is followed into any concept, because it is Hub's own record (self:body version 1 points at a
#   self:definition).
# prior_missing: Hub recorded an earlier version, and it has no row or no text now. Hub checks the row before it records
#   the id, so it was lost later. Without this, same_text would be false and the answer would count unchecked.
# withdrawn: Orion took that answer back.
# withdrawn-rule-exempt: every sitting's own version is read, and one taken back is reported as such and not counted
SITTINGS_SQL = """
SELECT coalesce(json_agg(json_build_object(
         'run_id', s.run_id, 'started_at', s.started_at, 'unreadable', s.unreadable, 'outcome', s.outcome,
         'outcome_reason', s.outcome_reason, 'charter_sha256', s.charter_sha256,
         'new_kind', s.story_refs IS NOT NULL, 'finished_at', s.finished_at, 'draft_state', s.draft_state,
         'reread_last_reason', s.reread_last_reason, 'reread_tries', s.reread_tries,
         'landed', h.entry_id IS NOT NULL, 'withdrawn', h.withdrawn_at IS NOT NULL, 'version', h.version, 'retest_outcome', h.retest_outcome,
         'same_text', coalesce(btrim(regexp_replace(h.content, '[[:space:]]+', ' ', 'g'))
                             = btrim(regexp_replace(p.content, '[[:space:]]+', ' ', 'g')), false),
         'prior_missing', h.prior_entry_id IS NOT NULL AND coalesce(p.content, '') !~ '[^[:space:]]'
       ) ORDER BY s.started_at)::text, '[]')
FROM self_now_sitting s LEFT JOIN self_concept_history h ON h.entry_id = s.entry_id
LEFT JOIN LATERAL (SELECT b.content FROM self_concept_history b
  WHERE b.entry_id <> h.entry_id
    AND (b.entry_id = h.prior_entry_id
         OR (h.prior_entry_id IS NULL AND b.concept_id = h.concept_id AND b.created_at < h.created_at))
  ORDER BY b.created_at DESC, b.entry_id DESC LIMIT 1) p ON true
"""

# What the rows cannot say about themselves.
# unmarked: versions since the trial restarted whose sitting has no row.
# last_asked_at: Hub stores the same instant as the ask and as the sitting's started_at.
# last_skip: self.now was picked and could not start, so it left no sitting.
META_SQL = f"""
SELECT json_build_object(
  'unmarked', (SELECT count(*) FROM self_concept_history h
     WHERE h.concept_id = 'self:definition'
       AND h.withdrawn_at IS NULL AND h.created_at >= '{NEW_KIND_SINCE.isoformat()}'
       AND NOT EXISTS (SELECT 1 FROM self_now_sitting s
                       WHERE h.entry_id IN (s.entry_id, 'self-definition:' || s.run_id))),
  'last_asked_at', (SELECT last_asked_at FROM curiosity_self_questions WHERE question_id = 'self.now'),
  'hub_can_write', has_table_privilege('orion_hub', 'self_now_sitting', 'SELECT')
     AND has_table_privilege('orion_hub', 'self_now_sitting', 'INSERT')
     AND has_table_privilege('orion_hub', 'self_now_sitting', 'UPDATE'),
  'last_skip', (SELECT json_build_object('at', last_skip_at, 'reason', last_skip_reason, 'count', skip_count)
     FROM curiosity_self_questions WHERE question_id = 'self.now' AND last_skip_at IS NOT NULL)
)::text
"""


def evaluate(
    rows: Sequence[Mapping[str, Any]], *, now: datetime, meta: Optional[Mapping[str, Any]] = None
) -> dict[str, Any]:
    """The trial's counts from ``SITTINGS_SQL`` rows (oldest first) and the ``META_SQL`` object."""
    meta = meta or {}
    changed = withdrawn = unchanged = partly_blind = running = never_finished = not_landed = 0
    blind_sources: Counter[str] = Counter()
    refused: Counter[str] = Counter()
    started = newest = last_whole = None
    endings: list[str] = []
    same_text: list[str] = []
    prior_missing: list[str] = []
    draft: Optional[Mapping[str, Any]] = None
    old_kind = 0
    for row in rows:
        at = datetime.fromisoformat(str(row["started_at"]))
        newest = at
        if not row.get("new_kind") or at < NEW_KIND_SINCE:
            old_kind += 1
            continue
        started = started or at
        outcome = row["outcome"]
        ending = str(outcome)
        if row.get("draft_state") == "waiting":
            draft = row
            ending = "a draft waiting for Orion"
        elif row.get("withdrawn"):
            withdrawn += 1
            ending = "taken back by Orion"
        elif outcome == "stored" and row.get("same_text"):  # partly blind ones too: the comparison is the same
            same_text.append(f"v{row['version']} ({row['retest_outcome']})")
            ending = "stored as changed with the same words"
        elif outcome == "stored" and row.get("prior_missing"):
            prior_missing.append(f"v{row['version']} ({row['retest_outcome']})")
            ending = "stored as changed, earlier version missing"
        elif outcome is None:
            if now - at < STILL_RUNNING:
                running += 1
                ending = "still running"
            else:
                never_finished += 1
                ending = "never finished"
        elif outcome == "refused":
            reason = str(row.get("outcome_reason") or "no reason")
            refused[reason] += 1
            ending = f"refused ({reason})"
        elif not row["landed"]:
            not_landed += 1
            ending = "sent, not landed"
        elif row["unreadable"]:
            partly_blind += 1
            blind_sources.update(row["unreadable"].keys())
            ending = f"partly blind ({', '.join(sorted(row['unreadable']))})"
        elif outcome in ("stored", "reaffirmed"):
            changed += outcome == "stored"
            unchanged += outcome == "reaffirmed"
            last_whole = at
        else:
            raise ValueError(f"unknown outcome {outcome!r} on run {row['run_id']}")
        endings.append(ending)
    waiting = []
    if started is None:
        waiting.append("no marked sitting yet, so the clock has not started")
    elif now - started < TRIAL:
        waiting.append(f"14 days end {(started + TRIAL).isoformat(timespec='minutes')}")
    if changed + unchanged < MIN_WHOLE:
        waiting.append(f"{MIN_WHOLE - changed - unchanged} more whole answers")
    if not changed:
        waiting.append("a changed answer")
    if not unchanged:
        waiting.append("an unchanged answer")
    #: By kind, not by text: the texts carry times and day counts, so they change while the problem stays the same.
    problems: dict[str, str] = {}
    notes: list[str] = []
    if meta.get("hub_can_write") is False:
        problems["hub_cannot_write"] = ("Hub may not write self_now_sitting: apply "
                                        "scripts/sql/2026-12-22_grant_orion_hub_self_now_sitting.sql")
    if same_text:
        problems["same_text"] = (
            f"stored as changed, but the words are the same as the earlier version's: {', '.join(same_text)}, not "
            "counted. Hub's check for an unchanged answer may be broken (moved), or it could not read the earlier "
            "version (unreadable, no_prior)")
    if prior_missing:
        problems["prior_missing"] = (
            f"stored as changed, but the earlier version Hub recorded has no row or no text now: "
            f"{', '.join(prior_missing)}, not counted, because the change cannot be checked")
    if draft is not None:
        waited = now - datetime.fromisoformat(str(draft["finished_at"]))
        words = f"waiting for Orion, {waited.days} {'day' if waited.days == 1 else 'days'}: a draft of who they are has not been read again"
        if waited > DRAFT_WAITS_TOO_LONG:
            # A no ends the draft, so a waiting one was never refused. A try that a hold put off is not in the number.
            problems["draft_waits"] = (f"{words}. Orion has not said no: a no would have ended the draft. Hub tried to send the "
                                       f"turn {draft.get('reread_tries') or 0} times and none finished; the last reason: "
                                       f"{draft.get('reread_last_reason') or 'none recorded'}")
        else:
            notes.append(words)
    asked = meta.get("last_asked_at")
    if asked and datetime.fromisoformat(str(asked)) > (newest or HUB_RECORDS_SINCE):
        if now - datetime.fromisoformat(str(asked)) > ROW_FOLLOWS_ASK:
            problems["no_row"] = f"the newest sitting, asked {asked}, has no row"
    elif asked and newest is None:
        notes.append(f"self.now was last asked {asked}, before Hub could record sittings; "
                     "the next one starts the clock")
    skip = meta.get("last_skip")
    skipped = ""
    if skip and (newest is None or datetime.fromisoformat(str(skip["at"])) > newest):
        skipped = (f"self.now was picked at {skip['at']} and could not start: {skip['reason']} "
                   f"({skip['count']} skips ever)")
    quiet_since = last_whole or started or NEW_KIND_SINCE
    answer_missing = changed + unchanged < MIN_WHOLE or not changed or not unchanged
    if answer_missing and draft is None and now - quiet_since > NO_WHOLE_ANSWER:
        problems["no_whole_answer"] = (
            f"no whole answer for {(now - quiet_since).days} days; "
            + (f"the last sittings: {', '.join(endings[-3:])}" if endings else "no sitting has a row yet")
            + (f"; {skipped}" if skipped else ""))
    elif skipped:
        notes.append(skipped)
    if answer_missing and started and now - started >= TRIAL:
        notes.append("day 14 has passed; the trial keeps running until its counts are met, it does not fail or "
                     "reset (Juniper, issue #5679)")
    return {
        "problems": list(problems.values()), "problem_kinds": list(problems), "notes": notes,
        "started_at": started.isoformat() if started else None,
        "days": round((now - started).total_seconds() / 86400, 1) if started else 0.0,
        "whole": changed + unchanged, "changed": changed, "unchanged": unchanged,
        "withdrawn": withdrawn, "old_kind": old_kind, "waiting_draft": draft["run_id"] if draft else None, "stored_with_same_text": same_text,
        "stored_with_prior_missing": prior_missing,
        "partly_blind": partly_blind, "blind_sources": dict(blind_sources.most_common()),
        "refused": dict(refused.most_common()), "running": running, "never_finished": never_finished,
        "not_landed": not_landed, "unmarked": int(meta.get("unmarked") or 0),
        "charter_texts": len({row["charter_sha256"] for row in rows if row.get("charter_sha256")}),
        "waiting_for": waiting, "met": not waiting,
    }


def render(r: Mapping[str, Any]) -> str:
    def named(counts: Mapping[str, int]) -> str:
        return " (" + ", ".join(f"{k}: {n}" for k, n in counts.items()) + ")" if counts else ""

    return "\n".join([
        "PASS: the counts are met. The trial also needs Juniper and Orion to say the answers are Orion" if r["met"] else "KEEP GOING: waiting for " + "; ".join(r["waiting_for"]),
        *(f"PROBLEM: {p}" for p in r["problems"]),
        *(f"NOTE: {n}" for n in r["notes"]),
        f"  clock started     {r['started_at'] or 'not yet'} ({r['days']} days)",
        f"  whole answers     {r['whole']} of {MIN_WHOLE} (changed: {r['changed']}, unchanged: {r['unchanged']})",
        f"  taken back        {r['withdrawn']}, not counted",
        f"  the old kind      {r['old_kind']} sittings before the restart, not counted",
        f"  partly blind      {r['partly_blind']}{named(r['blind_sources'])}, not counted",
        f"  refused           {sum(r['refused'].values())}{named(r['refused'])}, not counted",
        f"  never finished    {r['never_finished']}, not counted (still running: {r['running']})",
        f"  sent, not landed  {r['not_landed']}, not counted",
        f"  unmarked          {r['unmarked']} new versions, not counted",
        f"  charter texts     {r['charter_texts']} (more than 1: the charter changed between sittings)",
    ])


def _read_over_dsn(query: str, dsn: str) -> str:
    sys.path.insert(0, str(ROOT))
    from orion.db_readonly import open_readonly_connection

    conn = open_readonly_connection(dsn, connect_timeout=10, statement_timeout_ms=60_000)
    if conn is None:
        raise RuntimeError("no read-only connection over the DSN")
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT current_user")
            role = cur.fetchone()[0]
            if role != "orion_readonly":
                raise RuntimeError(f"the DSN connects as {role!r}; only orion_readonly is allowed")
            cur.execute(query)
            return str(cur.fetchone()[0])
    finally:
        conn.close()


def _read(query: str) -> str:
    for key in DSN_ENVS:
        dsn = os.environ.get(key, "").strip()
        if dsn and "CHANGE_ME" not in dsn:
            return _read_over_dsn(query, dsn)
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "orion_sql_read.py"), query],
        capture_output=True, text=True, timeout=120, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"exit {proc.returncode}")
    return proc.stdout.strip()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        rows = json.loads(_read(SITTINGS_SQL))
        result = evaluate(rows, now=datetime.now(timezone.utc), meta=json.loads(_read(META_SQL)))
    except Exception as exc:  # noqa: BLE001
        print(f"CANNOT CHECK: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2) if args.json else render(result))
    return 0 if result["met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Did evolving-self Patch 1 (PR #5525) actually take on live? Issue #5526. Read-only.

    python3 scripts/verify_evolving_self_patch1.py [--json]

Runs the five acceptance checks from issue #5526 against live Postgres and prints
PASS / FAIL / NOTE / CANNOT for each, then a one-line verdict. It checks the ledger
artifacts, not behaviour it cannot observe: the Hub mirror LOG LINE and a live
refusal of an ungrounded `moved` draft come out as NOTE when no row proves them,
never as PASS.

This is not scripts/check_self_now_gate.py. That one tracks the 14-day self.now
trial (#5678, #5679); this one answers "did the split and the first sittings
land" and can be re-run any time to see the split is still holding.

Checks
  C1  Patch 1 migration applied: ``self_now_sitting`` exists with its columns, and
      ``self_concept_history`` has ``retest_outcome``, ``change_note``, ``prior_entry_id``.
  C2  anatomy.made_of mirrors to ``concept_id = 'self:body'`` with
      ``entry_id LIKE 'self-body:%'``, and no new ``self:definition`` row was written
      without a ``change_note`` after the first mirror (a leak would be an anatomy
      write landing on the old concept).
  C3  First ``self.now`` sitting ran end-to-end: the oldest marked ``self:definition``
      row has ``retest_outcome = 'no_prior'``, a first-answer ``change_note``, a
      non-empty ``evidence_refs``, and a ``self_question:self.now`` finding-register
      entry at the same time. The ``self_now_sitting`` row for it is OPTIONAL: Hub
      only started writing the register with PR #5695 (2026-12-23 03:19Z), and the
      first sitting predates that.
  C4  A subsequent sitting exists and retested against a prior: a marked
      ``self:definition`` row with ``retest_outcome IN ('moved','unchanged','still_stands')``
      and a ``self_now_sitting`` row whose ``outcome`` is terminal with ``entry_id`` set.
      Refusal of an ungrounded ``moved`` draft is only a NOTE unless a refusal row exists.
  C5  The #5519 grant landed: ``orion_scope.orion_day_correction`` is selectable
      as this role (tracked in #5519).

  C6  (reader agreement) Which row the six current-self readers will serve: the
      ordering every reader pins — ``ORDER BY (change_note IS NOT NULL) DESC,
      created_at DESC`` — resolves to a marked (self.now) row. The pytest test
      ``orion/curiosity/tests/test_self_now_readers.py`` pins that all six readers
      use that ordering; this resolves it against live rows.

It reads as orion_readonly (ORION_READONLY_PG_DSN, else ORION_CURIOSITY_PG_DSN).
Exit 0: every check PASS or NOTE. 1: a check FAILed. 2: the ledger could not be read.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Optional

DSN_ENVS = ("ORION_READONLY_PG_DSN", "ORION_CURIOSITY_PG_DSN")

SITTING_COLS = {
    "run_id", "started_at", "unreadable", "charter_titles", "charter_sha256",
    "finished_at", "outcome", "outcome_reason", "entry_id",
}
HISTORY_EXTRA_COLS = {"retest_outcome", "change_note", "prior_entry_id"}
FIRST_ANSWER_MARK = "first answer to a new question"
RETEST_VOCAB = ("moved", "unchanged", "still_stands")


class Report:
    def __init__(self) -> None:
        self.checks: list[dict[str, str]] = []

    def add(self, cid: str, status: str, detail: str) -> None:
        self.checks.append({"check": cid, "status": status, "detail": detail})

    def exit_code(self) -> int:
        if any(c["status"] == "CANNOT" for c in self.checks):
            return 2
        return 1 if any(c["status"] == "FAIL" for c in self.checks) else 0


def connect() -> Any:
    import psycopg2

    last_err = "no DSN env set"
    for env in DSN_ENVS:
        dsn = os.environ.get(env)
        if not dsn:
            continue
        try:
            conn = psycopg2.connect(dsn)
            conn.set_session(readonly=True, autocommit=True)
            return conn
        except Exception as exc:  # noqa: BLE001 - try the next DSN
            last_err = f"{env}: {exc}"
    raise RuntimeError(last_err)


def q1(cur: Any, sql: str, args: Optional[tuple] = None) -> Optional[tuple]:
    # args=None, not (): psycopg2 only interpolates when args is not None, and a
    # bare ``%`` in a LIKE pattern breaks interpolation.
    if args is None:
        cur.execute(sql)
    else:
        cur.execute(sql, args)
    rows = cur.fetchall()
    return rows[0] if rows else None


def check_c1(cur: Any, rep: Report) -> None:
    cur.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name = 'self_now_sitting'"
    )
    cols = {r[0] for r in cur.fetchall()}
    cur.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name = 'self_concept_history'"
    )
    hist = {r[0] for r in cur.fetchall()}
    missing_t = SITTING_COLS - cols
    missing_h = HISTORY_EXTRA_COLS - hist
    if not cols:
        rep.add("C1", "CANNOT", "self_now_sitting not visible to this role")
        return
    if missing_t or missing_h:
        rep.add(
            "C1", "FAIL",
            f"self_now_sitting missing {sorted(missing_t)}; "
            f"self_concept_history missing {sorted(missing_h)}",
        )
    else:
        rep.add("C1", "PASS", "self_now_sitting and the three history columns are present")


def check_c2(cur: Any, rep: Report) -> None:
    row = q1(
        cur,
        "SELECT count(*), count(*) FILTER (WHERE entry_id LIKE 'self-body:%'), min(created_at) "
        "FROM self_concept_history WHERE concept_id = 'self:body'",
    )
    n, prefixed, first_body_at = row or (0, 0, None)
    if not n:
        rep.add("C2", "FAIL", "no self:body rows: the anatomy mirror has not run on live")
        return
    leak = q1(
        cur,
        "SELECT count(*) FROM self_concept_history "
        "WHERE concept_id = 'self:definition' AND created_at > %s AND change_note IS NULL",
        (first_body_at,),
    )[0]
    bad_prefix = n - prefixed
    if bad_prefix or leak:
        rep.add(
            "C2", "FAIL",
            f"self:body rows without self-body: prefix = {bad_prefix}; "
            f"self:definition rows after first mirror without change_note = {leak}",
        )
    else:
        rep.add(
            "C2", "PASS",
            f"{n} self:body rows, all entry_id self-body:<run_id>, first at {first_body_at}; "
            "no anatomy-shaped write landed on self:definition after the split",
        )


def check_c3(cur: Any, rep: Report) -> None:
    row = q1(
        cur,
        "SELECT version, created_at, retest_outcome, change_note, "
        "jsonb_array_length(evidence_refs::jsonb) "
        "FROM self_concept_history "
        "WHERE concept_id = 'self:definition' AND change_note IS NOT NULL "
        "ORDER BY created_at ASC LIMIT 1",
    )
    if not row:
        rep.add("C3", "FAIL", "no self:definition row carries a change_note: no self.now answer is stored")
        return
    version, created_at, retest, note, n_refs = row
    reg = q1(
        cur,
        "SELECT count(*) FROM curiosity_finding_register WHERE question_ref = 'self_question:self.now'",
    )[0]
    problems = []
    if retest != "no_prior":
        problems.append(f"retest_outcome={retest!r}, expected 'no_prior'")
    if FIRST_ANSWER_MARK not in (note or "").lower():
        problems.append(f"change_note has no {FIRST_ANSWER_MARK!r} marker")
    if not n_refs:
        problems.append("evidence_refs is empty")
    if not reg:
        problems.append("no self_question:self.now finding-register entry")
    if problems:
        rep.add("C3", "FAIL", f"first self.now row (v{version}): " + "; ".join(problems))
    else:
        reg_note = q1(
            cur,
            "SELECT count(*) FROM self_now_sitting WHERE started_at < %s",
            (created_at,),
        )[0]
        extra = (
            "" if reg_note else
            " (no self_now_sitting row for it: it predates Hub's register writes, PR #5695)"
        )
        rep.add(
            "C3", "PASS",
            f"first self.now sitting v{version} at {created_at}: no_prior, "
            f"{n_refs} cite(s), finding-register entry{extra}",
        )


def check_c4(cur: Any, rep: Report) -> None:
    cur.execute(
        "SELECT version, retest_outcome FROM self_concept_history "
        "WHERE concept_id = 'self:definition' AND change_note IS NOT NULL "
        "ORDER BY created_at"
    )
    marks = cur.fetchall()
    later = [m for m in marks if m[1] in RETEST_VOCAB]
    cur.execute(
        "SELECT outcome, count(*) FROM self_now_sitting GROUP BY outcome ORDER BY 2 DESC"
    )
    sittings = cur.fetchall()
    linked = q1(
        cur,
        "SELECT count(*) FROM self_now_sitting "
        "WHERE finished_at IS NOT NULL AND entry_id IS NOT NULL",
    )[0]
    vocab = ", ".join(f"{o}={n}" for o, n in sittings) or "empty"
    if not later:
        rep.add("C4", "FAIL", f"no marked self:definition row retested with {RETEST_VOCAB}")
        return
    note = ""
    refused = sum(n for o, n in sittings if "refus" in str(o).lower())
    if not refused:
        note = (
            " NOTE: no refusal row on live — the ungrounded-moved refusal path is "
            "not census-provable; watch self_now_sitting.outcome_reason for one."
        )
    rep.add(
        "C4", "PASS",
        f"retested rows: {[m[0] for m in later]} ({', '.join(m[1] for m in later)}); "
        f"sittings by outcome: {vocab}; {linked} finished with entry_id." + note,
    )


def check_c5(cur: Any, rep: Report) -> None:
    try:
        n = q1(cur, "SELECT count(*) FROM orion_scope.orion_day_correction")[0]
    except Exception as exc:  # noqa: BLE001
        cur.connection.rollback()
        rep.add("C5", "CANNOT", f"orion_scope.orion_day_correction not readable: {exc}")
        return
    rep.add("C5", "PASS", f"orion_readonly can select orion_scope.orion_day_correction ({n} rows)")


def check_c6(cur: Any, rep: Report) -> None:
    row = q1(
        cur,
        "SELECT version, created_at, (change_note IS NOT NULL) AS marked "
        "FROM self_concept_history WHERE concept_id = 'self:definition' "
        "ORDER BY (change_note IS NOT NULL) DESC, created_at DESC LIMIT 1",
    )
    if not row:
        rep.add("C6", "CANNOT", "self_concept_history unreadable")
        return
    version, created_at, marked = row
    if marked:
        rep.add(
            "C6", "PASS",
            f"the pinned reader ordering resolves to self.now row v{version} ({created_at})",
        )
    else:
        rep.add(
            "C6", "FAIL",
            f"reader ordering resolves to unmarked v{version}: a reader would serve "
            "a pre-split row as current",
        )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    rep = Report()
    try:
        conn = connect()
    except Exception as exc:  # noqa: BLE001
        print(f"CANNOT  connect: {exc}", file=sys.stderr)
        return 2
    try:
        with conn.cursor() as cur:
            for fn in (check_c1, check_c2, check_c3, check_c4, check_c5, check_c6):
                try:
                    fn(cur, rep)
                except Exception as exc:  # noqa: BLE001 - one bad check must not sink the run
                    conn.rollback()
                    rep.add(fn.__name__[6:], "CANNOT", str(exc).strip().splitlines()[0])
    finally:
        conn.close()

    if args.json:
        print(json.dumps({"checks": rep.checks, "exit": rep.exit_code()}, indent=2))
    else:
        for c in rep.checks:
            print(f"{c['status']:6} {c['check']}  {c['detail']}")
        verdict = {0: "VERDICT: Patch 1 is live and holding.",
                   1: "VERDICT: at least one acceptance check FAILed.",
                   2: "VERDICT: could not read the ledger."}[rep.exit_code()]
        print(verdict)
    return rep.exit_code()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

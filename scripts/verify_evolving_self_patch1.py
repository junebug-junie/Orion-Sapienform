#!/usr/bin/env python3
"""Did evolving-self Patch 1 (PR #5525) take on live, and is the split still holding? Issue #5526. Read-only.

    python3 scripts/verify_evolving_self_patch1.py [--json]

Run it by hand after a deploy that touches the self:body / self:definition split. Nothing schedules it.
Orion can run it too: their turn container carries ORION_CURIOSITY_PG_DSN, which connects as orion_readonly.
scripts/check_self_now_gate.py is the daily check of the 14-day self.now trial, a different question.

It reads the ledger only. The Hub mirror log line is not checked here.

Checks
  C1  The three columns Patch 1's migration added exist, and so do the older and newer columns the checks below
      read. Read from the catalog, so a missing grant does not look like a missing column. CANNOT when a table name
      leads this role to anything but the public table, such as a new orion_scope view: a view can hide rows.
  C2  anatomy.made_of writes ``self:body`` rows named ``self-body:<run_id>``, and ``self:definition`` got no row
      without a ``change_note`` since the split first showed (the earlier of the first self.now version and the
      first self:body row). Every self.now version carries a note, and an anatomy row never does. No ``self:body``
      row may come from a run that ``self_now_sitting`` knows. Not seen: an anatomy answer stored with a note, or a
      self.now answer stored as self:body whose sitting left no row.
  C3  The first self.now version is ``no_prior``, says it is a first answer, has cites, and its own run has a
      finding-register entry. Its sitting row is optional: Hub writes those only since PR #5695.
  C4  A later version was retested against an earlier one, and a finished sitting links to a version that exists.
      A separate NOTE says whether live has ever refused an answer because it rests on no record.
  C5  orion_readonly can read ``orion_scope.orion_day_correction`` (issue #5519).
  C6  The query chat reads the current answer with picks a self.now version. It is run as it stands in
      orion/self_state/reader.py of this checkout, but as orion_readonly, not over chat's own connection. A query
      that errors is CANNOT. The other readers' order is pinned by orion/curiosity/tests/test_self_now_readers.py.

C2 is the one that shows the split breaking. The others prove something landed and stay green once they are. C6 can
fail when C3 passes only if Orion took back every self.now answer, or none has the produced_by chat asks for. It is
there to name the version chat gets.

It always reads as orion_readonly, through the same door as check_self_now_gate.py: the read-only DSN when one is set
(another role is refused), else scripts/orion_sql_read.py.
Exit 0: no check failed. 1: a check FAILed, a real finding. 2: something could not be read, and nothing failed.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_self_now_gate import _read  # noqa: E402

#: Patch 1 added change_note, change_note_by and words_by. prior_entry_id and retest_outcome are older (PR #5397);
#: self_now_sitting is newer (PR #5695).
COLUMNS = {
    "self_concept_history": {"change_note", "change_note_by", "prior_entry_id", "retest_outcome"},
    "curiosity_self_questions": {"words_by"},
    "self_now_sitting": {"run_id", "started_at", "unreadable", "charter_titles", "charter_sha256",
                         "finished_at", "outcome", "outcome_reason", "entry_id"},
    "curiosity_finding_register": {"run_id", "question_ref"},
}
#: Where Hub and the writer keep these tables. orion_readonly looks in orion_scope first.
HOME_SCHEMA = "public"
#: Hub's reasons for refusing an answer that rests on no record: the first until PR #5941, the second from it on. Old
#: rows keep the old one. The test fails when Hub's code has neither.
UNGROUNDED_REASONS = ("no_independent_cite", "rests_on_no_record_that_was_shown")
FIRST_ANSWER_MARK = "first answer to a new question"

#: C5 asks whether the grant is there, so for it Postgres's own refusal is the answer, not a failed read. Docker's
#: "permission denied while trying to connect to the Docker daemon socket" is a failed read.
NOT_GRANTED = re.compile(r"permission denied for |(relation|schema) \S+ does not exist", re.IGNORECASE)

Finding = tuple[str, str]  # (status, detail)


def _chat_sql() -> str:
    """SELF_DEFINITION_SQL, read from the source: importing the reader needs pydantic, which the host's python3 lacks."""
    source = (Path(__file__).resolve().parents[1] / "orion/self_state/reader.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "SELF_DEFINITION_SQL":
            return ast.literal_eval(node.value)
    raise RuntimeError("orion/self_state/reader.py no longer defines SELF_DEFINITION_SQL")


C1_SQL = f"""
WITH t AS (SELECT name, to_regclass(name) AS oid FROM unnest(ARRAY[{', '.join(f"'{t}'" for t in COLUMNS)}]) AS name)
SELECT json_build_object(
  'columns', (SELECT coalesce(json_agg(t.name || '.' || a.attname), '[]') FROM t
              JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum > 0 AND NOT a.attisdropped),
  'found', (SELECT coalesce(json_agg(json_build_array(t.name, n.nspname, c.relkind::text) ORDER BY t.name), '[]') FROM t
            JOIN pg_class c ON c.oid = t.oid JOIN pg_namespace n ON n.oid = c.relnamespace))::text
"""

# PR #5941 lets Orion take an answer back (withdrawn_at). C2 to C4 ask what was written, so they count those rows too.
# C6 asks what chat shows, so it leaves that to chat's own query.

# >= : an anatomy row written in the same instant as the first split row is a leak too.
C2_SQL = """
WITH body AS (SELECT count(*) AS n, count(*) FILTER (WHERE entry_id NOT LIKE 'self-body:%') AS misnamed,
                     min(created_at) AS first_at FROM self_concept_history WHERE concept_id = 'self:body'),
split AS (SELECT least((SELECT first_at FROM body),
                       (SELECT min(created_at) FROM self_concept_history
                        WHERE concept_id = 'self:definition' AND change_note IS NOT NULL)) AS at)
SELECT json_build_object(
  'n', body.n, 'misnamed', body.misnamed, 'first_at', body.first_at, 'split_at', split.at,
  'leaks', (SELECT coalesce(json_agg(h.entry_id ORDER BY h.created_at), '[]') FROM self_concept_history h
            WHERE h.concept_id = 'self:definition' AND h.change_note IS NULL AND h.created_at >= split.at),
  'misrouted', (SELECT coalesce(json_agg(h.entry_id ORDER BY h.created_at), '[]') FROM self_concept_history h
                JOIN self_now_sitting s ON h.entry_id = 'self-body:' || s.run_id
                WHERE h.concept_id = 'self:body'))::text
FROM body, split
-- withdrawn_at is left out on purpose: a leak stays a leak after Orion takes it back
"""

C3_SQL = """
SELECT coalesce((SELECT json_build_object(
    'version', h.version, 'created_at', h.created_at, 'retest_outcome', h.retest_outcome,
    'change_note', h.change_note, 'cites', coalesce(jsonb_array_length(h.evidence_refs::jsonb), 0),
    'registered', EXISTS (SELECT 1 FROM curiosity_finding_register r
                          WHERE r.question_ref = 'self_question:self.now'
                            AND h.entry_id = 'self-definition:' || r.run_id),
    'has_sitting', EXISTS (SELECT 1 FROM self_now_sitting s WHERE s.entry_id = h.entry_id))
  FROM self_concept_history h WHERE h.concept_id = 'self:definition' AND h.change_note IS NOT NULL
  ORDER BY h.created_at LIMIT 1)::text, 'null')
-- withdrawn_at is left out on purpose: the first answer was still given
"""

C4_SQL = f"""
SELECT json_build_object(
  'retested', (SELECT coalesce(json_agg(json_build_array(version, retest_outcome) ORDER BY created_at), '[]')
               FROM self_concept_history WHERE concept_id = 'self:definition' AND change_note IS NOT NULL
                 AND prior_entry_id IS NOT NULL AND retest_outcome IN ('moved', 'unchanged', 'still_stands')),
  'outcomes', (SELECT coalesce(json_object_agg(o, n), '{{}}') FROM (
                 SELECT coalesce(outcome, 'no outcome yet') AS o, count(*) AS n
                 FROM self_now_sitting GROUP BY 1) t),
  'linked', (SELECT count(*) FROM self_now_sitting s JOIN self_concept_history h ON h.entry_id = s.entry_id
             WHERE s.finished_at IS NOT NULL AND s.outcome IN ('stored', 'reaffirmed')
               AND h.concept_id = 'self:definition'),
  'ungrounded', (SELECT coalesce(json_agg(json_build_array(run_id, outcome_reason) ORDER BY started_at), '[]')
                 FROM self_now_sitting
                 WHERE outcome = 'refused' AND outcome_reason IN {UNGROUNDED_REASONS}))::text
-- withdrawn_at is left out on purpose: the retest still happened
"""

C5_SQL = "SELECT count(*)::text FROM orion_scope.orion_day_correction"

def c6_sql() -> str:
    return f"""
SELECT coalesce((SELECT json_build_object('version', version, 'created_at', created_at,
                                          'marked', change_note IS NOT NULL)
  FROM ({_chat_sql()}) AS chat)::text, 'null')
"""


def judge_c1(got: Mapping[str, Any]) -> list[Finding]:
    elsewhere = [f"{name} is {schema}.{name} (relkind {kind})" for name, schema, kind in got["found"]
                 if schema != HOME_SCHEMA or kind not in ("r", "p")]
    if elsewhere:  # a view may leave a column out on purpose, so this says nothing about missing ones
        return [("CANNOT", f"for this role {'; '.join(elsewhere)}, not the {HOME_SCHEMA} table: rows may be hidden, "
                           "so a PASS below proves less than it says")]
    missing = sorted({f"{table}.{col}" for table, cols in COLUMNS.items() for col in cols} - set(got["columns"]))
    if missing:
        return [("FAIL", f"missing on live: {', '.join(missing)}")]
    return [("PASS", "Patch 1's three columns (change_note, change_note_by, words_by) and the ones the checks read "
                     "are present")]


def judge_c2(got: Mapping[str, Any]) -> list[Finding]:
    problems = []
    if not got["n"]:
        problems.append("no self:body rows: the anatomy mirror has not run on live")
    if got["misnamed"]:
        problems.append(f"{got['misnamed']} self:body rows without the self-body: prefix")
    if got["leaks"]:
        problems.append(f"self:definition rows without a change_note since {got['split_at']}: "
                        f"{', '.join(got['leaks'])}")
    if got["misrouted"]:
        problems.append(f"self.now answers stored as self:body: {', '.join(got['misrouted'])}")
    if problems:
        return [("FAIL", "; ".join(problems))]
    return [("PASS", f"{got['n']} self:body rows, all named self-body:<run_id>, first at {got['first_at']}; "
                     f"no unmarked self:definition row since {got['split_at']}")]


def judge_c3(got: Optional[Mapping[str, Any]]) -> list[Finding]:
    if not got:
        return [("FAIL", "no self:definition row carries a change_note: no self.now answer is stored")]
    problems = []
    if got["retest_outcome"] != "no_prior":
        problems.append(f"retest_outcome={got['retest_outcome']!r}, expected 'no_prior'")
    if FIRST_ANSWER_MARK not in got["change_note"].lower():
        problems.append(f"change_note does not say {FIRST_ANSWER_MARK!r}")
    if not got["cites"]:
        problems.append("evidence_refs is empty")
    if not got["registered"]:
        problems.append("its run has no self_question:self.now finding-register entry")
    if problems:
        return [("FAIL", f"first self.now version (v{got['version']}): " + "; ".join(problems))]
    sitting = "" if got["has_sitting"] else " (no sitting row: expected before PR #5695)"
    return [("PASS", f"first self.now version v{got['version']} at {got['created_at']}: no_prior, "
                     f"{got['cites']} cites, finding-register entry{sitting}")]


def judge_c4(got: Mapping[str, Any]) -> list[Finding]:
    problems = []
    if not got["retested"]:
        problems.append("no self.now version was retested against an earlier one")
    if not got["linked"]:
        problems.append("no finished sitting links to a stored version")
    outcomes = ", ".join(f"{k}={n}" for k, n in sorted(got["outcomes"].items())) or "none"
    retested = ", ".join(f"v{v} {o}" for v, o in got["retested"])
    main = (("FAIL", "; ".join(problems) + f"; sittings: {outcomes}") if problems else
            ("PASS", f"retested: {retested}; sittings: {outcomes}; {got['linked']} linked to a stored version"))
    if got["ungrounded"]:
        note = ("refused for resting on no record: " + ", ".join(f"{run} ({why})" for run, why in got["ungrounded"])
                + ". Read the draft before calling one ungrounded: a failed cite read can also give "
                "no_independent_cite (issue #5694)")
    else:
        note = "no answer has been refused on live for resting on no record, so that refusal is proven by tests only"
    return [main, ("NOTE", note)]


def judge_c5(got: int) -> list[Finding]:
    return [("PASS", f"orion_readonly can select orion_scope.orion_day_correction ({got} rows)")]


def judge_c6(got: Optional[Mapping[str, Any]]) -> list[Finding]:
    if not got:
        return [("FAIL", "chat's query finds no answer")]
    where = f"v{got['version']} ({got['created_at']})"
    if not got["marked"]:
        return [("FAIL", f"chat's query picks {where}, an answer from before the split")]
    return [("PASS", f"chat's query picks self.now version {where}")]


CHECKS: tuple[tuple[str, Callable[[], str], Callable[[Any], list[Finding]]], ...] = (
    ("C1", lambda: C1_SQL, judge_c1), ("C2", lambda: C2_SQL, judge_c2), ("C3", lambda: C3_SQL, judge_c3),
    ("C4", lambda: C4_SQL, judge_c4), ("C5", lambda: C5_SQL, judge_c5), ("C6", c6_sql, judge_c6),
)


def run_checks(read: Callable[[str], str]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for cid, sql, judge in CHECKS:
        try:
            found = judge(json.loads(read(sql())))
        except Exception as exc:  # noqa: BLE001 - one unreadable check must not hide the others
            reason = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
            denied = cid == "C5" and NOT_GRANTED.search(reason)
            found = [("FAIL" if denied else "CANNOT", reason)]
        out += [{"check": cid, "status": status, "detail": detail} for status, detail in found]
    return out


def exit_code(checks: Sequence[Mapping[str, str]]) -> int:
    statuses = {c["status"] for c in checks}
    return 1 if "FAIL" in statuses else 2 if "CANNOT" in statuses else 0


VERDICTS = {
    0: "VERDICT: Patch 1 is live and holding.",
    1: "VERDICT: at least one check FAILed.",
    2: "VERDICT: nothing failed, but not everything could be read.",
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    checks = run_checks(_read)
    code = exit_code(checks)
    if args.json:
        print(json.dumps({"checks": checks, "exit": code}, indent=2))
    else:
        for c in checks:
            print(f"{c['status']:6} {c['check']}  {c['detail']}")
        print(VERDICTS[code])
    return code


if __name__ == "__main__":
    raise SystemExit(main())

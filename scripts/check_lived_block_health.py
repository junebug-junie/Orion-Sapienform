#!/usr/bin/env python3
"""Is Orion's lived block healthy right now? Read-only. Counts only, no text.

Orion's review of PR #4326 asked for a check that complains on its own, not a deploy-time read
(Q2: image skew; Q4: gists decay as answers are re-written). Five checks:

1. Current gists: how many pinned lived questions have a gist paired to their newest answer
   (the reader's pairing rule, `current_gist`). Fails below MIN_CURRENT (5 of the 7 pinned).
2. Skew, over the last ``--hours``: turns where cortex-exec sent gists (Hub's motor_boot row,
   producer orion-hub, `summary.lived.gists`) but the governor's own run record says the prompt
   the model received had no block (`harness_turn_trace.run_artifact.lived_block.skew`), or the
   governor did not report at all (an image that predates the report). Fails on any. Also fails when
   a governor prompt had WHO YOU ARE but not the pronouns line code built for Orion, when a run record
   does not say, or when no turn in the window shows the line (PR #5260).
3. The full-answer pick, over the same turns (Orion's review of PR #4348, Q3 and Q10): how many
   turns the pick was switched off by its own guard (`center_out_of_band`, `center_stale`) or ran
   with a failed background step (`warm_failed`), and every reason with its count. Fails on any
   off turn: the pick fails closed, and this is where someone sees that it did. Also fails when
   a motor_boot row has no lived reason at all (``-``): an old image that drops ``lived`` without
   an error would otherwise read green while the prompt looks like gists-only (Orion round 2, Q3).
   And when ``embed_unavailable`` is more than MAX_EMBED_UNAVAILABLE_SHARE of scored Juniper
   reasons (chosen / below_threshold / embed_unavailable / pick-off): vector-host down for every
   call would otherwise look like gists-only forever (Orion round 3, Q2).

4. Turns whose read of Orion's own definition was degraded, by status and read error, from the
   grounding capsule (issue #5600). Fails on any ``read_failed`` or ``cached_after_read_failure``:
   those turns spoke without a fresh read of who Orion says they are, and the self-sense eval does
   not score them. ``old`` is counted and does not fail. Also fails on a turn that went on to answer
   with neither a definition nor a status (``unexplained``), and when no turn carries a definition,
   since that window proves nothing. ``no_capsule`` counts turns with no capsule: a stance timeout or
   a deferral is not failed, a turn that proceeded or was answered is ``unexplained``. ``ambiguous`` counts
   turns that carry more than one, and fails: only the first one's status is read. ``answered`` is
   the same count over only the self-sense questions that got an answer, scored or not. Its
   ``not_recorded`` is rows the grader stored as ``not_recorded``, and fails: the turn may have had
   the definition and a service after cortex-exec lost it. A row whose turn left no stance record here
   is not seen. Turns from before the first stamped one
   (2026-12-18 16:42 UTC) are left out: they carry no definition stamp, whatever they read.
5. The row cited by Orion's pronouns line still holds their words, from that day (PR #5260).

Exit 0 healthy, 1 unhealthy, 2 the database could not be read.
Usage: python3 scripts/check_lived_block_health.py [--hours 24] [--database-url URL]
Nothing schedules it yet (ticket #4351); the post-deploy SQL is
scripts/check_lived_relevance_turns.sql (and scripts/check_lived_lines_in_motor_prompt.sql).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MIN_CURRENT = 5
DEFAULT_DB = os.environ.get("LIVED_EVAL_DATABASE_URL", "postgresql://postgres:postgres@localhost:55432/conjourney")
NEWEST_SQL = """
SELECT DISTINCT ON (concept_id) concept_id, entry_id, evidence_refs
FROM self_concept_history
WHERE concept_id = ANY(:ids) AND produced_by = 'curiosity_self_inquiry'
ORDER BY concept_id, created_at DESC NULLS LAST, version DESC
"""
TURNS_SQL = """
SELECT COALESCE(jsonb_array_length(s.summary->'lived'->'gists'), 0) AS sent_gists, g.lb,
       EXISTS (SELECT 1 FROM harness_turn_trace h2 WHERE h2.correlation_id = s.correlation_id) AS traced,
       s.summary->'lived'->>'reason' AS reason, s.summary->'lived'->>'warm_failed' AS warm_failed
FROM cockpit_turn_sighting s
LEFT JOIN LATERAL (
  SELECT h.run_artifact->'lived_block' AS lb FROM harness_turn_trace h
  WHERE h.correlation_id = s.correlation_id AND h.run_artifact ? 'lived_block' LIMIT 1
) g ON true
WHERE s.stage = 'motor_boot' AND s.producer = 'orion-hub'
  AND s.created_at > now() AT TIME ZONE 'utc' - make_interval(hours => :hours)
"""


# ``created_at`` is UTC with no zone, so both sides are too: the session's zone must not move the window.
# The capsule sits at a different depth per producer, so the path is recursive (issue #5600). The fixed
# time is when the stamp first shipped, a past event. It needs no upkeep: every turn since carries it, and
# an image rolled back to before it should fail this check.
DEFINITION_SQL = """
SELECT jsonb_path_exists(raw, 'strict $.**.provenance.self_definition') AS has_definition,
       jsonb_path_query_first(raw, 'strict $.**.provenance.self_definition_status') #>> '{}' AS status,
       jsonb_path_query_first(raw, 'strict $.**.provenance.self_definition_read_error') #>> '{}' AS read_error,
       jsonb_array_length(jsonb_path_query_array(raw, 'strict $.**.provenance')) AS capsules,
       raw->>'disposition' AS disposition,
       EXISTS (SELECT 1 FROM self_sense_eval_log e
               WHERE e.correlation_id = s.correlation_id AND e.answer_source <> 'none') AS answered,
       EXISTS (SELECT 1 FROM self_sense_eval_log e
               WHERE e.correlation_id = s.correlation_id AND e.answer_source <> 'none'
                 AND strpos(e.notes, 'self_definition_status=not_recorded') > 0) AS not_recorded
FROM cockpit_turn_sighting s
WHERE stage = 'stance_decision'
  AND created_at > GREATEST(now() AT TIME ZONE 'utc' - make_interval(hours => :hours), timestamp '2026-12-18 16:42')
"""


def tally_definition(rows: Iterable[tuple[bool, str | None, str | None, int, str | None, bool, bool]]) -> dict[str, Any]:
    """``rows``: DEFINITION_SQL's columns, one row per turn. No status is a healthy read when the turn
    carries a definition. Without one it is unexplained, unless the turn ended before it could answer."""
    from orion.schemas.self_sense import UNMEASURED_DEFINITION_STATUSES

    turns = with_definition = degraded = no_capsule = unexplained = ambiguous = 0
    answered = {"turns": 0, "with_definition": 0, "degraded": 0, "unexplained": 0, "not_recorded": 0}
    statuses: dict[str, int] = {}
    errors: dict[str, int] = {}
    for has_definition, status, read_error, capsules, disposition, is_answered, not_recorded in rows:
        turns += 1
        with_definition += int(bool(has_definition))
        no_capsule += int(not capsules)
        ambiguous += int(capsules > 1)
        spoke = capsules or is_answered or disposition == "proceed"
        no_reason = int(bool(spoke) and not has_definition and not status)
        unexplained += no_reason
        if is_answered:
            answered["turns"] += 1
            answered["with_definition"] += int(bool(has_definition))
            answered["degraded"] += int(status in UNMEASURED_DEFINITION_STATUSES)
            answered["unexplained"] += no_reason
            answered["not_recorded"] += int(bool(not_recorded))
        if status:
            statuses[status] = statuses.get(status, 0) + 1
        if status in UNMEASURED_DEFINITION_STATUSES:
            degraded += 1
            errors[read_error or "-"] = errors.get(read_error or "-", 0) + 1
    return {"turns": turns, "with_definition": with_definition, "degraded": degraded,
            "unexplained": unexplained, "no_capsule": no_capsule, "ambiguous": ambiguous, "answered": answered,
            "statuses": dict(sorted(statuses.items())), "read_errors": dict(sorted(errors.items())),
            "pass": (degraded == 0 and unexplained == 0 and ambiguous == 0 and answered["not_recorded"] == 0
                     and with_definition > 0)}


def count_current(qids: Iterable[str], newest: dict[str, dict]) -> dict[str, Any]:
    """``newest`` maps concept_id -> its newest row (dict with entry_id, evidence_refs)."""
    from orion.curiosity.self_inquiry import GIST_STATE_CURRENT, current_gist, lived_gist_concept_id

    qids = list(qids)
    states: dict[str, str] = {}
    for qid in qids:
        answer = newest.get(f"self:lived:{qid}")
        gist = newest.get(lived_gist_concept_id(qid))
        states[qid] = current_gist(str((answer or {}).get("entry_id") or ""), [gist] if gist else [])[0]
    current = sum(1 for s in states.values() if s == GIST_STATE_CURRENT)
    return {"pinned": len(qids), "current": current, "min_current": MIN_CURRENT,
            "not_current": {q: s for q, s in states.items() if s != GIST_STATE_CURRENT},
            "pass": current >= MIN_CURRENT}


# A turn that sent gists and has a governor run record WITHOUT ``lived_block`` is an old governor
# image: that fails. A turn with no run record at all under its correlation id is a join gap, not
# proof of a drop (PR #4326 Orion round 2, Q2: about 6% of Hub motor turns in 24 h had no
# harness_turn_trace row; cause not yet known, issue #4373). It is counted and only fails above
# this share, so a scheduled run does not cry wolf on the known gap.
MAX_UNTRACED_SHARE = 0.15


def tally_turns(rows: Iterable[tuple]) -> dict[str, Any]:
    """Rows are ``(sent_gists, lived_block_or_None[, traced])``. ``traced`` (a run record exists for
    the id) defaults to ``lb is not None`` for two-field rows."""
    out = {"turns": 0, "turns_with_gists_sent": 0, "governor_reported": 0, "block_in_prompt": 0,
           "skew": 0, "unreported": 0, "untraced": 0, "own_pronouns_in_prompt": 0, "own_pronouns_missing": 0,
           "own_pronouns_another_line": 0, "own_pronouns_no_identity_block": 0, "own_pronouns_unreported": 0}
    for row in rows:
        sent, lb = row[0], row[1]
        traced = bool(row[2]) if len(row) > 2 else lb is not None
        out["turns"] += 1
        if lb is not None:
            out["governor_reported"] += 1
            out["block_in_prompt"] += int(bool(lb.get("block_in_prompt")))
            out["skew"] += int(bool(lb.get("skew")))
            # No status: an image from before PR #5260, or the pronoun report failed.
            out[f"own_pronouns_{lb.get('own_pronouns') or 'unreported'}"] += 1
        if sent > 0:
            out["turns_with_gists_sent"] += 1
            # The two reports fail apart, so a record can hold the pronoun status and no gist report.
            if traced and (lb is None or "skew" not in lb):
                out["unreported"] += 1  # old governor image, or the gist report failed
            elif lb is None:
                out["untraced"] += 1  # no run record at all: join gap, not a proven drop
    sent_n = out["turns_with_gists_sent"]
    out["untraced_share"] = round(out["untraced"] / sent_n, 3) if sent_n else 0.0
    # At least one proven line: a window with no identity-bearing turn proves nothing (PR #5260 round 2, Q2).
    out["own_pronouns_pass"] = (out["own_pronouns_in_prompt"] > 0 and out["own_pronouns_missing"] == 0
                                and out["own_pronouns_another_line"] == 0 and out["own_pronouns_unreported"] == 0)
    out["pass"] = (out["skew"] == 0 and out["unreported"] == 0 and out["own_pronouns_pass"]
                   and out["untraced_share"] <= MAX_UNTRACED_SHARE)
    return out


PICK_OFF_REASONS = ("center_out_of_band", "center_stale")
# Reasons that mean the pick tried to score a Juniper turn (not warming / not workflow).
SCORED_REASONS = ("chosen", "below_threshold", "embed_unavailable") + PICK_OFF_REASONS
# Share of scored turns that may be embed_unavailable before the check fails (Orion round 3, Q2).
MAX_EMBED_UNAVAILABLE_SHARE = 0.15


def tally_pick(rows: Iterable[tuple[str | None, str | None]]) -> dict[str, Any]:
    """``rows``: (reason, warm_failed) per turn, from Hub's motor_boot ``summary.lived``.

    A missing reason (``-``) fails: an old image that drops lived provenance would otherwise
    look healthy while the prompt is gists-only (Orion's PR #4348 round 2, Q3).
    A high ``embed_unavailable`` share fails: vector-host down for every call would otherwise
    look the same (Orion round 3, Q2).
    """
    reasons: dict[str, int] = {}
    off = warm_failed = missing = embed_unavailable = scored = 0
    for reason, failed in rows:
        key = reason or "-"
        reasons[key] = reasons.get(key, 0) + 1
        off += int(reason in PICK_OFF_REASONS)
        warm_failed += int(bool(failed))
        missing += int(reason is None or reason == "")
        embed_unavailable += int(reason == "embed_unavailable")
        scored += int(reason in SCORED_REASONS)
    embed_share = round(embed_unavailable / scored, 3) if scored else 0.0
    return {"reasons": dict(sorted(reasons.items())), "pick_off": off, "warm_failed": warm_failed,
            "missing_reason": missing, "embed_unavailable": embed_unavailable,
            "embed_unavailable_share": embed_share,
            "pass": (off == 0 and warm_failed == 0 and missing == 0
                     and embed_share <= MAX_EMBED_UNAVAILABLE_SHARE)}


def citation_report(read: Callable[[str], list[dict]]) -> dict[str, Any]:
    """Does the row that Orion's pronouns line cites still bear it out? The line is baked into the images, so it
    would go on saying so after the row moved or changed (PR #5260 round 3, Q3). ``read``: SQL -> rows."""
    sys.path.insert(0, str(REPO / "scripts"))
    from check_own_pronouns_evidence import citation_problems, row_sql

    from orion.person_model.person import load_people, own_words_evidence

    evidence = own_words_evidence(load_people())
    problems = [p for ev in evidence for p in citation_problems(ev, read(row_sql(ev.source_ref)))]
    if not evidence:
        problems = ["people.yaml holds no dated record of Orion's own words"]
    return {"records": len(evidence), "problems": problems, "pass": not problems}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=int, default=24)
    ap.add_argument("--database-url", default=DEFAULT_DB)
    args = ap.parse_args(argv)
    from sqlalchemy import create_engine, text

    from orion.curiosity.self_inquiry import lived_gist_concept_id
    from orion.curiosity.self_question_pool import rendered_lived_question_ids

    qids = list(rendered_lived_question_ids())
    ids = [f"self:lived:{q}" for q in qids] + [lived_gist_concept_id(q) for q in qids]
    try:
        engine = create_engine(args.database_url)
        with engine.connect() as conn:
            newest = {r["concept_id"]: dict(r) for r in conn.execute(text(NEWEST_SQL), {"ids": ids}).mappings()}
            rows = conn.execute(text(TURNS_SQL), {"hours": args.hours}).all()
            turns = [(int(r[0] or 0), r[1], bool(r[2])) for r in rows]
            pick = [(r[3], r[4]) for r in rows]
            definition = tally_definition(tuple(r) for r in conn.execute(text(DEFINITION_SQL), {"hours": args.hours}))
            citation = citation_report(lambda sql: conn.execute(text(sql)).scalar_one())
        engine.dispose()
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": f"database read failed: {type(exc).__name__}"}))
        return 2
    report = {"gists": count_current(qids, newest), "hours": args.hours, "turns": tally_turns(turns),
              "pick": tally_pick(pick), "definition": definition, "own_pronouns_citation": citation}
    report["pass"] = all(report[k]["pass"] for k in ("gists", "turns", "pick", "definition", "own_pronouns_citation"))
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

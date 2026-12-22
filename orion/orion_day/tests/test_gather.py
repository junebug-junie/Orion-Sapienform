"""gather_orion_day over a fixture day: every source, the blind rule, stable compactor ids,
failure isolation, and the half-open Denver window."""

from __future__ import annotations

import asyncio
import re
from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from orion.cognition.chat_history_compactor.digest import stable_chat_compactor_journal_entry_id
from orion.cognition.compactor.calendar_day import previous_local_day_window
from orion.cognition.github_compactor.digest import stable_github_compactor_journal_entry_id
from orion.dream import introspect_sql
from orion.orion_day import gather
from orion.orion_day.tests import fixtures as fx
from orion.orion_day.window import orion_day_window, yesterday_letter_date
from orion.world_pulse_read import findings as wp_findings
from orion.world_pulse_read.resonance_findings import RESONANCE_FINDINGS_SQL
from orion.schemas.orion_day import DreamHypothesisV1


def _gather(conn):
    return asyncio.run(gather.gather_orion_day(conn, fx.LETTER_DATE, now=datetime(2026, 9, 30, 14, 30, tzinfo=timezone.utc)))


def test_every_source_is_read_at_full_length():
    material = _gather(fx.FakeConn())
    assert [r.run_id for r in material.curiosity_runs] == ["ab61e4ccd47b", "f218860792b4", "nojournal0001"]
    investigate = material.curiosity_runs[0]
    assert investigate.journal_body == fx.CURIOSITY_JOURNALS[0]["body"]  # full, not the capped finding
    assert investigate.finding_text is None
    assert investigate.outcome["per_prior"][0]["prior_id"] == "self:hop_written_at_missing"
    assert material.curiosity_runs[1].self_definition_text == "I am one inference process on one substrate."
    assert material.curiosity_runs[2].finding_text == "Only the capped finding survived."
    assert [f.run_id for f in material.curiosity_failed] == ["failed000001"]
    assert material.self_sense[0].answer_text.startswith("A persistent mind")
    assert material.readings[0].learned == ("GGUF quants load through transformers now. " * 60).strip()
    assert len(material.readings[0].learned) > 900  # world_pulse_read's default cap does not apply here
    assert material.reading_journals[0].entry_id == "8c62d21d"
    assert material.dream_narratives[0].themes == ["archive"]
    assert material.dream_hypotheses[0].hypothesis_id == "dh-1a69e4d982ac"
    assert [q.question for q in material.reverie_questions] == [r["question"] for r in fx.REVERIE_QUESTIONS]
    assert material.reverie_questions[0].outcome == {"disposition": "explored", "finding": "operational"}
    assert material.reverie_thoughts == [] and material.reverie_chains == []  # the retired narration is not read
    assert material.visual_reveries[0].path.endswith("a550.png")
    assert material.chat_compactor.entry_id == "d5f4c123"
    assert material.github_compactor is None
    assert [i.title for i in material.world_pulse_digest.items] == ["Fuel standards rolled back"]
    assert material.sources["github_compactor"].status == "empty"
    assert material.sources["reverie_questions"].count == len(fx.REVERIE_QUESTIONS)
    assert all(s.status in ("ok", "empty") for s in material.sources.values())


def test_self_sense_run_is_not_listed_as_a_curiosity_run():
    material = _gather(fx.FakeConn())
    assert "selfsense0001" not in {r.run_id for r in material.curiosity_runs}


def test_self_sense_gather_excludes_answer_source_none_rows():
    """Issue #5533: answer_source='none' placeholder rows must not reach the day letter."""
    assert "answer_source <> 'none'" in gather.SELF_SENSE_SQL
    base_row = dict(fx.SELF_SENSE[0])
    none_row = {
        **base_row,
        "question_key": "who_chose_pronouns",
        "answer_text": "",
        "answer_source": "none",
        "self_label_score": 0,
        "grounded_record_score": 0,
    }
    conn = fx.FakeConn()
    conn.fetch_map[gather.SELF_SENSE_SQL] = ("self_sense", [base_row, none_row])
    material = _gather(conn)
    assert [a.question_key for a in material.self_sense] == [base_row["question_key"]]
    assert all(a.answer_source != "none" for a in material.self_sense)


def test_one_failing_source_names_its_gap_and_the_rest_still_gathers():
    material = _gather(fx.FakeConn(fail={"reverie_questions", "world_pulse_digest"}))
    assert material.sources["reverie_questions"].status == "error"
    assert "does not exist" in material.sources["reverie_questions"].error
    assert material.reverie_questions == []
    assert material.world_pulse_digest is None and material.sources["world_pulse_digest"].status == "error"
    assert material.curiosity_runs and material.readings  # untouched


def test_every_window_query_gets_the_half_open_denver_day():
    conn = fx.FakeConn()
    _gather(conn)
    window = orion_day_window(fx.LETTER_DATE)
    windowed = [args for sql, args in conn.calls if sql not in (
        gather.CURIOSITY_OUTCOMES_SQL, gather.WORLD_PULSE_DIGEST_SQL, gather.JOURNAL_BY_ID_OR_REF_SQL,
        gather.TEMPORAL_DAY_SQL,  # keyed by the local date, like the world-pulse digest
        gather.WALKWAY_DAY_SQL,  # keyed by (stream, the day's local-midnight start): its own test below
        # keyed by the letter's local date / its run-id prefix (day-dream Patch 3): test_dream_day_letter.py
        gather.DREAM_DAY_ROW_SQL, gather.DREAM_DAY_FAILED_SQL,
        gather.SELF_DESCRIPTION_SQL,  # every version up to the day's end: the one before the day is shown too
        # keyed by the day's readings: their seed ids, and moves from the first read to window end
        wp_findings.READ_LINKS_SQL, wp_findings.RUN_PRIOR_MOVES_SQL, RESONANCE_FINDINGS_SQL)]
    assert windowed and all(args[0] == window.window_start and args[1] == window.window_end for args in windowed)
    assert window.window_start == datetime(2026, 9, 29, 6, 0, tzinfo=timezone.utc)
    assert window.window_end == datetime(2026, 9, 30, 6, 0, tzinfo=timezone.utc)


def test_compactors_are_fetched_by_their_stable_ids_and_refs():
    conn = fx.FakeConn(github={**fx.CHAT_COMPACTOR, "entry_id": "gh1", "source_ref": "github_compactor_pass:x"})
    material = _gather(conn)
    lookups = [args for sql, args in conn.calls if sql == gather.JOURNAL_BY_ID_OR_REF_SQL]
    day_end = orion_day_window(fx.LETTER_DATE).window_end
    assert lookups[0] == (
        stable_chat_compactor_journal_entry_id(workflow_id="chat_history_compactor_pass",
                                               compactor_index="chat_compactor:day:2026-09-29"),
        "chat_history_compactor_pass:chat_compactor:day:2026-09-29",
        day_end,
    )
    assert lookups[1] == (
        stable_github_compactor_journal_entry_id(workflow_id="github_compactor_pass", calendar_date="2026-09-29",
                                                 repo="junebug-junie/Orion-Sapienform"),
        "github_compactor_pass:2026-09-29:junebug-junie/Orion-Sapienform",
        day_end,
    )
    assert material.github_compactor.entry_id == "gh1"


def test_a_compactor_row_written_during_the_day_is_not_the_day_digest():
    # GitHub rolling mode labels a run with its own date: a digest made DURING the day shares the
    # day digest's stable id but covers the previous 24 h.
    during = {**fx.CHAT_COMPACTOR, "entry_id": "gh-rolling", "created_at": fx.T0}
    material = _gather(fx.FakeConn(github=during))
    assert material.github_compactor is None
    assert "created_at >= $3" in gather.JOURNAL_BY_ID_OR_REF_SQL


def test_stable_compactor_ids_match_live_rows():
    # Live journal_entries rows checked 2026-09-30.
    assert stable_chat_compactor_journal_entry_id(
        workflow_id=gather.CHAT_COMPACTOR_WORKFLOW_ID, compactor_index="chat_compactor:day:2026-09-28",
    ) == "d5f4c123-ce44-5591-9e72-112a6e8f5831"
    assert stable_github_compactor_journal_entry_id(
        workflow_id=gather.GITHUB_COMPACTOR_WORKFLOW_ID, calendar_date="2026-09-27", repo=gather.DEFAULT_GITHUB_REPO,
    ) == "1d92aa5d-57d9-5485-ae02-b457674ae540"


# --- the blind rule --------------------------------------------------------------------------


def _selected_columns(sql: str) -> set[str]:
    select = sql.split("FROM", 1)[0]
    return {c.strip().split(".")[-1].split(" ")[0] for c in select.replace("SELECT", "").split(",")}


@pytest.mark.parametrize("sql", [introspect_sql.HYPOTHESIS_WINDOW_SQL, introspect_sql.HYPOTHESIS_RECENT_SQL,
                                 gather.DREAM_HYPOTHESES_SEEN_SQL])
def test_hypothesis_sql_only_reads_offered_rows_and_never_the_arm(sql):
    assert "h.offered_at IS NOT NULL" in sql
    columns = _selected_columns(sql)
    for forbidden in introspect_sql.BLIND_FORBIDDEN_COLUMNS:
        assert forbidden not in columns
        assert not re.search(rf"\b{forbidden}\b", sql.split("FROM", 1)[0])


def test_no_gather_statement_touches_the_blind_columns():
    statements = [v for k, v in vars(gather).items() if k.endswith("_SQL")]
    statements += [introspect_sql.NARRATIVE_WINDOW_SQL, introspect_sql.HYPOTHESIS_WINDOW_SQL,
                   introspect_sql.HYPOTHESIS_RECENT_SQL, introspect_sql.NARRATIVE_RECENT_SQL]
    for sql in statements:
        for forbidden in ("arm", "ref_a", "ref_b", "cycle_json"):
            assert not re.search(rf"\b{forbidden}\b", sql), (forbidden, sql[:80])


def test_letter_shows_only_hypotheses_whose_offering_run_completed():
    sql = gather.DREAM_HYPOTHESES_SEEN_SQL
    assert "h.offered_run_id" in sql and "s.status = 'completed'" in sql


def test_hypothesis_model_rejects_an_arm_field():
    with pytest.raises(ValidationError):
        DreamHypothesisV1(hypothesis_id="dh-1", claim="c", offered_at=fx.T0, arm="dream")


def test_every_statement_is_a_select():
    # A WITH ... SELECT is one read. The letter's review query is that shape.
    statements = [v for k, v in vars(gather).items() if k.endswith("_SQL")]
    for sql in statements:
        head = sql.lstrip().upper()
        assert head.startswith(("SELECT", "WITH")), sql[:60]
        assert not re.search(r"\b(INSERT|UPDATE|DELETE|DROP|TRUNCATE|ALTER)\b", sql.upper())


# --- the window -------------------------------------------------------------------------------


@pytest.mark.parametrize("letter_date,hours", [
    (date(2026, 3, 8), 23),   # spring forward
    (date(2026, 11, 1), 25),  # fall back
    (date(2026, 9, 29), 24),
])
def test_window_is_dst_safe(letter_date, hours):
    window = orion_day_window(letter_date)
    assert (window.window_end - window.window_start).total_seconds() == hours * 3600


def test_letter_date_matches_the_compactor_day():
    now = datetime(2026, 9, 30, 14, 30, tzinfo=timezone.utc)  # 08:30 Denver
    assert yesterday_letter_date(now).isoformat() == previous_local_day_window(now).calendar_date == "2026-09-29"
    compactor = previous_local_day_window(now)
    window = orion_day_window(yesterday_letter_date(now))
    assert window.window_start == compactor.window_start
    assert compactor.window_end < window.window_end  # inclusive 23:59:59.999999 vs exclusive next midnight


def test_walkway_day_rollup_line_is_read_for_the_letter_day_and_cited():
    from orion.orion_day.budget import build_llm_view, material_ref_records

    line = ("Walkway Tue 29 Sep 2026: people: at least 4, at most 105 (the camera splits one person into "
            "several); 38 vehicles (12 distinct) passing.")
    conn = fx.FakeConn(walkway={"stream_id": "walkway", "line": line, "rollup": '{"rules_version": 2}',
                                "complete": True})
    material = _gather(conn)
    assert material.walkway_day is not None and material.walkway_day.line == line
    call = next(args for sql, args in conn.calls if sql == gather.WALKWAY_DAY_SQL)
    assert call == ("walkway", orion_day_window(fx.LETTER_DATE).window_start)
    ref = f"walkway_day:{fx.LETTER_DATE.isoformat()}"
    assert ref in material_ref_records(material)
    view = build_llm_view(material)
    assert f"[{ref}] {line}" in view.digest_md and ref in view.included_refs
    assert material.sources["walkway_day"].status == "ok"


# A day row as rules_version 1 wrote it (before people became a range, 2026-10-20).
V1_DAY = {
    "schema": "vision_rollup.v1", "rules_version": 1, "stream_id": "walkway", "grain": "day",
    "period_start": "2026-10-16T06:00:00+00:00", "period_end": "2026-10-17T06:00:00+00:00",
    "tz": "America/Denver", "complete": True, "covered_until": "2026-10-17T06:00:00+00:00",
    "kinds": {"person": {"passings": 137, "distinct": 89, "sightings": 151},
              "vehicle": {"passings": 40, "distinct": 12, "sightings": 60}},
    "total": {"passings": 177, "distinct": 101, "sightings": 211}, "peak_at_once": {"person": 5, "vehicle": 3},
    "camera": {"up_minutes": 1400, "expected_minutes": 1440, "status": "ok", "down_spans": [], "missing_spans": []},
    "busiest": {"at": "12:00", "passings": 92, "peak_at_once": {"person": 5}}, "quietest": None,
    "baseline": {"mean_passings": None, "periods": 0},
}
V1_LINE = ("Walkway Fri 16 Oct 2026: 177 passings (137 people, 40 vehicles) by 101 distinct; "
           "busiest 12:00 (92, most at once 5 people).")


def test_walkway_day_from_an_old_row_is_a_people_range_never_a_bare_count():
    import json

    from orion.vision.walkway_rollup import bare_people_counts

    conn = fx.FakeConn(walkway={"stream_id": "walkway", "line": V1_LINE, "rollup": json.dumps(V1_DAY),
                                "complete": True})
    line = _gather(conn).walkway_day.line
    assert "people: at least 5, at most 137 (the camera splits one person into several)" in line
    assert "137 people" not in line and bare_people_counts(line) == []
    assert "rollup" in gather.WALKWAY_DAY_SQL
    # A row whose rollup cannot be read shows nothing rather than its stored line.
    no_rollup = fx.FakeConn(walkway={"stream_id": "walkway", "line": V1_LINE, "complete": True})
    assert _gather(no_rollup).walkway_day is None


def test_walkway_day_absent_or_failing_costs_only_its_own_section():
    assert _gather(fx.FakeConn()).walkway_day is None
    material = _gather(fx.FakeConn(fail={"walkway_day"}))
    assert material.walkway_day is None and material.sources["walkway_day"].status == "error"
    assert material.curiosity_runs


def test_a_self_sense_answer_not_measured_keeps_its_words_and_loses_its_scores():
    """Issue #5600: the turn could not read self:definition."""
    row = {**fx.SELF_SENSE[0], "notes": "self_definition_status=read_failed; scores are not a measurement"}
    conn = fx.FakeConn()
    conn.fetch_map[gather.SELF_SENSE_SQL] = ("self_sense", [row])
    [answer] = _gather(conn).self_sense
    assert answer.answer_text == row["answer_text"]
    assert (answer.self_label_score, answer.grounded_record_score) == (None, None)

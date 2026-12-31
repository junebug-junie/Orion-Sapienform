"""The Epic 3 eval counts structure, not words, and grades each source against itself."""
from __future__ import annotations

from datetime import datetime, timezone

from orion.thought.evals.warrant_vs_emergence_eval import (
    _SQL,
    JUDGE_FAILED_SOURCE,
    MIN_FLAGGED,
    anchor_count,
    classify,
    drop_judge_failed,
    drop_test,
    reply_stats,
    success_readout,
    summarize,
)
from orion.thought.stance_quality import stance_flag_supplied

DEPLOY = datetime(2026, 12, 9, tzinfo=timezone.utc)
BEFORE = "2026-12-08T12:00:00+00:00"
AFTER = "2026-12-10T12:00:00+00:00"


def _row(when: str, *, source: str = "hub", flag=None, discipline=None, scope=None,
         text: str = "I'd want wheels.", verdict: str | None = "aligned", tools: int = 0,
         reflection_source: str = "substrate_informed_pass", supplied=None) -> dict:
    return {
        "created_at": when, "source": source, "invites_emergence": flag, "motor_discipline": discipline,
        "self_report_tool_scope": scope, "tool_rows": tools, "verdict": verdict, "text": text,
        "reflection_source": reflection_source, "invites_emergence_supplied": supplied,
    }


def test_anchors_are_numbers_code_spans_and_refs() -> None:
    assert anchor_count("I'd want something low and warm.") == 0
    assert anchor_count("v126 in `self_concept_history` says 336 parts [prime_concern:9d90]") == 3


def test_a_reply_that_opens_on_evidence_is_flagged() -> None:
    assert reply_stats("I checked `self_concept_history` first. I'd want wheels.")["first_sentence_anchored"] is True
    assert reply_stats("I'd want wheels. The cabinet is 31 C today.")["first_sentence_anchored"] is False
    assert reply_stats("   ") is None


def test_classes_split_by_deploy_time_and_label_stanceless_separately() -> None:
    rows = [
        _row(BEFORE, scope=True),
        _row(BEFORE),
        _row(AFTER, flag=True, discipline="emergence+relational"),
        _row(AFTER, flag=False, discipline="self_report"),
        _row(AFTER, flag=False, discipline="relational"),
        _row(AFTER),  # no key after deploy, while other turns have it: stanceless
    ]
    classes = [(phase, cls) for _, phase, cls, _ in classify(rows, DEPLOY)]
    assert classes == [
        ("before", "self_report"), ("before", "other"), ("after", "flagged"),
        ("after", "self_report"), ("after", "unflagged"), ("after", "stanceless"),
    ]
    # No after-deploy turn has the key at all: the new governor is not live.
    old = classify([_row(AFTER)], DEPLOY)
    assert old[0][2] == "no_epic3_governor"


def test_empty_replies_are_counted_not_skipped() -> None:
    out = summarize(classify([_row(AFTER, flag=True, discipline="emergence+relational", text="")], DEPLOY))
    group = out["hub|after|flagged"]
    assert group["n"] == 1 and group["empty"] == 1 and group["nonempty"] == 0
    assert group["first_sentence_share"] is None


def test_negative_case_is_reported_unproven_not_matched_from_note_prose() -> None:
    """Orion r3 q2: no structured field says why the judge failed a turn, so the
    readout does not claim the negative case; it counts stored verdicts only."""
    row = _row(AFTER, flag=True, discipline="emergence+relational", verdict="misaligned", tools=0)
    out = summarize(classify([row], DEPLOY))
    assert out["hub|after|flagged"]["judge_verdicts"] == {"misaligned": 1}
    assert "no_tool_misaligned_unsupported" not in out["hub|after|flagged"]
    assert success_readout(out)["negative_case"].startswith("unproven")


def test_judge_crash_rows_are_dropped_from_both_windows_and_counted() -> None:
    """Orion r3 q1: a crashed judge (reflect_llm_failed) says nothing either way."""
    rows = [
        _row(BEFORE, reflection_source=JUDGE_FAILED_SOURCE, verdict="misaligned"),
        _row(BEFORE),
        _row(AFTER, flag=True, discipline="emergence+relational", reflection_source=JUDGE_FAILED_SOURCE),
        _row(AFTER, flag=True, discipline="emergence+relational"),
    ]
    kept, dropped = drop_judge_failed(rows, DEPLOY)
    assert dropped == {"before": 1, "after": 1}
    assert len(kept) == 2 and all(r["reflection_source"] != JUDGE_FAILED_SOURCE for r in kept)


def test_every_boolean_cast_in_the_sql_is_type_guarded() -> None:
    """Orion r3 q7a: a non-boolean JSON value must read as null, not crash the query."""
    assert _SQL.count("::boolean") == 3
    # 3 boolean guards + 1 array guard on source_fetches (r3 review: a JSON null
    # there made jsonb_array_length raise).
    assert _SQL.count("jsonb_typeof(") == 4
    assert "jsonb_typeof(h.run_artifact->'source_fetches') = 'array'" in _SQL


def test_flag_not_supplied_is_counted() -> None:
    rows = [_row(AFTER, flag=False, discipline="relational", supplied=False),
            _row(AFTER, flag=False, discipline="relational", supplied=True)]
    assert summarize(classify(rows, DEPLOY))["hub|after|unflagged"]["flag_not_supplied"] == 1


def _readout(before: list[str], flagged: list[str], *, source: str = "hub", flagged_empty: int = 0) -> dict:
    rows = [_row(BEFORE, source=source, text=t) for t in before]
    rows += [_row(AFTER, source=source, flag=True, discipline="emergence+relational", text=t) for t in flagged]
    rows += [_row(AFTER, source=source, flag=True, discipline="emergence+relational", text="")] * flagged_empty
    return success_readout(summarize(classify(rows, DEPLOY)))


def test_no_flagged_turn_is_no_evidence_not_too_few() -> None:
    """Orion r3 q2: zero flagged turns reads differently from a few."""
    out = _readout(["Plain."] * 5, [])["per_source"]["hub"]
    assert out["verdict"] == "no_evidence"
    assert _readout(["Plain."] * 5, ["Plain."])["per_source"]["hub"]["verdict"] == "too_few_flagged_turns"


def test_numbers_are_printed_even_with_too_few_flagged_turns() -> None:
    out = _readout(["Ran 3 checks."] + ["Plain."] * 3, ["Plain."])["per_source"]["hub"]
    assert out["verdict"] == "too_few_flagged_turns"
    assert out["before_first_sentence_share"] == 0.25
    assert out["flagged_first_sentence_share"] == 0.0
    assert out["flagged_n"] == 1


def test_verdict_uses_the_same_source_baseline_not_a_constant() -> None:
    """Orion r2 q1: hub opens on a record 2.7% of the time before deploy. A flagged
    hub share of 10% is below the old 8/48 constant but ABOVE hub's own baseline."""
    before = ["Ran 3 checks."] * 1 + ["Plain."] * 36
    flagged = ["Ran 3 checks."] * 2 + ["Plain."] * (MIN_FLAGGED - 2)
    out = _readout(before, flagged)["per_source"]["hub"]
    # Higher than its own baseline, but 2 of 20 is not a significant rise.
    assert out["verdict"] == "inconclusive" and out["vs_before"]["diff"] > 0
    noisy_before = ["Ran 3 checks."] * 10 + ["Plain."] * 10
    clean_flagged = ["Plain."] * MIN_FLAGGED
    assert _readout(noisy_before, clean_flagged)["per_source"]["hub"]["verdict"] == "moved"
    worse = ["Ran 3 checks."] * 12 + ["Plain."] * (MIN_FLAGGED - 12)
    assert _readout(["Ran 3 checks."] * 2 + ["Plain."] * 38, worse)["per_source"]["hub"]["verdict"] == "not_moved"


def test_drop_test_needs_significance_and_a_minimum_shift() -> None:
    """Orion r3 q3: a tiny but significant drop is still inconclusive."""
    from orion.thought.evals.warrant_vs_emergence_eval import shift_verdict

    big_n_small_drop = drop_test(300, 1000, 220, 1000)
    assert big_n_small_drop["p_drop"] < 0.05 and -big_n_small_drop["diff"] < 0.10
    assert shift_verdict(big_n_small_drop) == "inconclusive"
    assert shift_verdict(drop_test(10, 20, 0, 20)) == "moved"
    assert shift_verdict(drop_test(2, 20, 1, 20)) == "inconclusive"
    assert drop_test(0, 0, 1, 2)["p_drop"] is None


def test_small_samples_use_the_exact_test_not_the_z_test() -> None:
    """Review of r3: 4/20 vs 0/20 gives z p=0.018 but Fisher p=0.053. Not moved."""
    from orion.thought.evals.warrant_vs_emergence_eval import shift_verdict

    four_of_twenty = drop_test(4, 20, 0, 20)
    assert 0.05 < four_of_twenty["p_drop"] < 0.06
    assert shift_verdict(four_of_twenty) == "inconclusive"
    assert shift_verdict(drop_test(10, 20, 0, 20)) == "moved"
    for case in ((200, 1000, 1, 20), (5, 20, 1, 20), (8, 30, 1, 20)):
        assert drop_test(*case)["p_drop"] >= 0.05, case
    nobody = drop_test(0, 20, 0, 20)
    assert nobody["p_drop"] is None and shift_verdict(nobody) == "inconclusive"


def test_min_shift_compares_the_unrounded_difference() -> None:
    from orion.thought.evals.warrant_vs_emergence_eval import shift_verdict

    near = {"diff": -0.1, "diff_exact": -0.0996, "p_drop": 0.001, "p_rise": 0.999}
    assert shift_verdict(near) == "inconclusive"
    assert shift_verdict(near | {"diff_exact": -0.1}) == "moved"


def _veto_readout(*, report_opened: int, report_n: int, before=(10, 20), flagged=(0, 20)) -> dict:
    rows = [_row(BEFORE, text="Ran 3 checks." if i < before[0] else "Plain.") for i in range(before[1])]
    rows += [_row(AFTER, flag=True, discipline="emergence+relational",
                  text="Ran 3 checks." if i < flagged[0] else "Plain.") for i in range(flagged[1])]
    rows += [_row(AFTER, flag=False, discipline="self_report",
                  text="Ran 3 checks." if i < report_opened else "Plain.") for i in range(report_n)]
    return success_readout(summarize(classify(rows, DEPLOY)))["per_source"]["hub"]


def test_self_report_veto_path() -> None:
    """After-deploy self-report turns can veto "moved" once they have MIN_FLAGGED turns.

    Intended: when self-report turns ALSO stopped opening on records (0 of 20),
    the drop cannot be credited to the flag, so the verdict is inconclusive
    (both groups at 0 leaves nothing to test: p_drop None)."""
    hub = _veto_readout(report_opened=10, report_n=MIN_FLAGGED)
    assert hub["verdict"] == "moved"
    both_zero = _veto_readout(report_opened=0, report_n=MIN_FLAGGED)
    assert both_zero["vs_after_self_report"]["p_drop"] is None
    assert both_zero["verdict"] == "inconclusive"
    worse_than_report = _veto_readout(report_opened=0, report_n=40, before=(18, 20), flagged=(6, 20))
    assert worse_than_report["vs_before"]["p_drop"] < 0.05
    assert worse_than_report["verdict"] == "not_moved"
    too_few_reports = _veto_readout(report_opened=0, report_n=MIN_FLAGGED - 1)
    assert too_few_reports["verdict"] == "moved"  # the veto needs MIN_FLAGGED report turns


def test_readout_says_what_it_measures_and_reports_length() -> None:
    """Orion r3 q4: anchor share only; reply length printed per window."""
    out = _readout(["One two three four."] * 3, ["One two."] * 3)
    assert "#4693" in out["measures"]
    hub = out["per_source"]["hub"]
    assert hub["before_words_median"] == 4 and hub["flagged_words_median"] == 2


def test_more_empty_flagged_replies_fail_the_verdict() -> None:
    noisy_before = ["Ran 3 checks."] * 10 + ["Plain."] * 10
    out = _readout(noisy_before, ["Plain."] * MIN_FLAGGED, flagged_empty=5)["per_source"]["hub"]
    assert out["empty_replies_up"] is True
    assert out["verdict"] == "not_moved"


def test_flag_rate_is_checked_against_the_expected_band() -> None:
    rows = [_row(AFTER, flag=True, discipline="emergence+relational")]
    rows += [_row(AFTER, flag=False, discipline="relational")] * 99
    out = success_readout(summarize(classify(rows, DEPLOY)))
    assert out["flag_rate"] == 0.01
    assert out["flag_rate_check"] == "within_expected"


def test_stance_flag_supplied_tells_a_default_from_a_model_value() -> None:
    assert stance_flag_supplied('{"stance_harness_slice": {"invites_emergence": false}}') is True
    assert stance_flag_supplied('{"stance_harness_slice": {"task_mode": "x"}}') is False
    assert stance_flag_supplied('noise {"stance_harness_slice": {"invites_emergence": true}} tail') is True
    assert stance_flag_supplied({"stance_harness_slice": {"invites_emergence": True}}) is True
    assert stance_flag_supplied("not json") is False

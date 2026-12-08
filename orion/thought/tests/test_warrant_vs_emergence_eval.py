"""The Epic 3 eval counts structure, not words, and grades each source against itself."""
from __future__ import annotations

from datetime import datetime, timezone

from orion.thought.evals.warrant_vs_emergence_eval import (
    MIN_FLAGGED,
    anchor_count,
    classify,
    reply_stats,
    success_readout,
    summarize,
)
from orion.thought.stance_quality import stance_flag_supplied

DEPLOY = datetime(2026, 12, 9, tzinfo=timezone.utc)
BEFORE = "2026-12-08T12:00:00+00:00"
AFTER = "2026-12-10T12:00:00+00:00"


def _row(when: str, *, source: str = "hub", flag=None, discipline=None, scope=None,
         text: str = "I'd want wheels.", verdict: str | None = "aligned", tools: int = 0, notes: str = "") -> dict:
    return {
        "created_at": when, "source": source, "invites_emergence": flag, "motor_discipline": discipline,
        "self_report_tool_scope": scope, "tool_rows": tools, "verdict": verdict, "notes": notes, "text": text,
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


def test_judge_negative_case_is_counted() -> None:
    row = _row(AFTER, flag=True, discipline="emergence+relational", verdict="misaligned",
               notes="unsupported claim: checked the cabinet temp; notes say: nothing", tools=0)
    group = summarize(classify([row], DEPLOY))["hub|after|flagged"]
    assert group["no_tool_misaligned_unsupported"] == 1
    assert group["judge_verdicts"] == {"misaligned": 1}


def _readout(before: list[str], flagged: list[str], *, source: str = "hub", flagged_empty: int = 0) -> dict:
    rows = [_row(BEFORE, source=source, text=t) for t in before]
    rows += [_row(AFTER, source=source, flag=True, discipline="emergence+relational", text=t) for t in flagged]
    rows += [_row(AFTER, source=source, flag=True, discipline="emergence+relational", text="")] * flagged_empty
    return success_readout(summarize(classify(rows, DEPLOY)))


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
    assert _readout(before, flagged)["per_source"]["hub"]["verdict"] == "not_moved"
    noisy_before = ["Ran 3 checks."] * 10 + ["Plain."] * 10
    clean_flagged = ["Plain."] * MIN_FLAGGED
    assert _readout(noisy_before, clean_flagged)["per_source"]["hub"]["verdict"] == "moved"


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

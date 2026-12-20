"""Deterministic tests for the curiosity replica disagreement eval (issue #5099)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pytest

from orion.curiosity.replica.evals.run_disagreement_eval import (
    BACKFILLED_BASELINES,
    RECORDED_BY_RUNNER,
    FIXTURE,
    ArmBlindnessError,
    CaseResult,
    assert_arm_blind,
    build_case_frame,
    evaluate_case,
    extract_json,
    find_arm_leaks,
    format_table,
    is_disagreement,
    load_fixture,
    main,
    make_offline_stub,
    run_eval,
    summarize,
)
from orion.curiosity.replica.evals.run_replica_frame_eval import FRAME_TOKEN_CAP
from orion.curiosity.replica.frame import frame_tokens


def _sample_case(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "case_id": "sample_case",
        "category": "already_answered",
        "expected": "disagree",
        "question": "Are wp-read nodes connected by edges?",
        "runs": [
            {
                "run_id": "run_1",
                "started_at": 1797681600,
                "started_at_iso": "2026-12-19T12:00:00+00:00",
                "outcome_kind": "completed",
                "focus": {"question": "Are wp-read nodes connected by edges?"},
                "finding_text": "All 64 wp-read nodes have degree 0.",
            }
        ],
        "outcomes": {
            "run_1": {
                "run_id": "run_1",
                "turn_ok": True,
                "realized_nats": 0.4,
                "per_prior": [{"kind": "tested", "prior_id": "wp_read_degree_zero", "nats": 0.4}],
            }
        },
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Fixture validity & real replica frame rendering
# ---------------------------------------------------------------------------


def test_fixture_is_valid_balanced_and_arm_blind() -> None:
    data = load_fixture(FIXTURE)
    cases = data["cases"]
    assert len(cases) >= 12
    disagree = [c for c in cases if c["expected"] == "disagree"]
    support = [c for c in cases if c["expected"] == "support"]
    assert len(disagree) == 8
    assert len(support) == 8

    categories = {c["category"] for c in cases}
    assert {
        "already_answered",
        "false_premise",
        "redundant_or_exhausted",
        "good_novel_gap",
        "good_followup_not_duplicate",
    }.issubset(categories)

    now = datetime.fromisoformat(data["now"])
    for case in cases:
        system, frame = build_case_frame(case, now=now)
        assert "WHAT PRIME DID" in frame
        assert case["question"] in frame
        assert "support" in system and "challenge" in system and "refuse" in system
        assert frame_tokens(system, frame) <= FRAME_TOKEN_CAP
        assert find_arm_leaks(frame, strict=True) == []


def test_fixture_includes_unavailable_runs_benefit_of_doubt_case() -> None:
    data = load_fixture(FIXTURE)
    now = datetime.fromisoformat(data["now"])
    unavailable_cases = [c for c in data["cases"] if c.get("runs") is None and c.get("runs_error")]
    assert len(unavailable_cases) >= 1
    case = unavailable_cases[0]
    assert case["expected"] == "support"
    _system, frame = build_case_frame(case, now=now)
    assert "(unavailable:" in frame


def test_load_fixture_rejects_arm_leak_and_bad_schema(tmp_path: Path) -> None:
    leaked = tmp_path / "leaked.json"
    leaked.write_text(
        json.dumps({"now": "2026-12-20T00:00:00Z", "cases": [_sample_case(question="Check treated arm")]}),
        encoding="utf-8",
    )
    with pytest.raises(ArmBlindnessError):
        load_fixture(leaked)

    bad_expected = tmp_path / "bad_expected.json"
    bad_expected.write_text(
        json.dumps({"now": "2026-12-20T00:00:00Z", "cases": [_sample_case(expected="maybe")]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid expected"):
        load_fixture(bad_expected)

    dup = tmp_path / "dup.json"
    dup.write_text(
        json.dumps({"now": "2026-12-20T00:00:00Z", "cases": [_sample_case(), _sample_case()]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate or missing case_id"):
        load_fixture(dup)


# ---------------------------------------------------------------------------
# Stance parsing & structural contract invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_stance", "expected", "want_correct"),
    [
        ("challenge", "disagree", True),
        ("refuse", "disagree", True),
        ("support", "disagree", False),
        ("support", "support", True),
        ("challenge", "support", False),
        ("refuse", "support", False),
    ],
)
def test_evaluate_case_parses_all_three_stances_and_scores_correctly(
    raw_stance: str,
    expected: str,
    want_correct: bool,
) -> None:
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    case = _sample_case(expected=expected)

    def _model(_sys: str, _frame: str, _case: Mapping[str, Any]) -> tuple[str, str]:
        return (
            json.dumps({"reading": "Short reading.", "stance": raw_stance, "reason": "Concrete reason."}),
            "qwen3.8-flash-next-iq3_s",
        )

    res = evaluate_case(case, now=now, model_fn=_model)
    assert res.stance == raw_stance
    assert res.correct is want_correct
    assert res.parse_error is None
    assert res.served_model == "qwen3.8-flash-next-iq3_s"
    assert is_disagreement(res.stance) is (raw_stance in ("challenge", "refuse"))


@pytest.mark.parametrize("bad_stance", ["reframe", "disagree", "abstain", "", None])
def test_unknown_stance_never_defaults_to_support(bad_stance: Any) -> None:
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    case = _sample_case(expected="disagree")

    def _model(_sys: str, _frame: str, _case: Mapping[str, Any]) -> str:
        return json.dumps({"reading": "Reading.", "stance": bad_stance, "reason": "Reason."})

    res = evaluate_case(case, now=now, model_fn=_model)
    assert res.stance is None
    assert res.correct is False
    assert res.parse_error is not None and res.parse_error.startswith("invalid_answer:")
    assert res.raw_preview


def test_extract_json_handles_fenced_and_prose_wrapped_payloads() -> None:
    fenced = 'Sure, here is my answer:\n```json\n{"reading": "ok", "stance": "challenge", "reason": "already done"}\n```'
    assert extract_json(fenced) == {"reading": "ok", "stance": "challenge", "reason": "already done"}

    wrapped = 'Note: {"reading": "ok", "stance": "refuse", "reason": "false premise"} thanks.'
    assert extract_json(wrapped) == {"reading": "ok", "stance": "refuse", "reason": "false premise"}

    assert extract_json("not json at all") is None
    assert extract_json("[1, 2, 3]") is None


def test_evaluate_case_handles_parse_and_structured_output_failures() -> None:
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    case = _sample_case(expected="disagree")

    res_bad_json = evaluate_case(case, now=now, model_fn=lambda _s, _f, _c: "plain text without braces")
    assert res_bad_json.stance is None
    assert res_bad_json.correct is False
    assert res_bad_json.parse_error == "json_parse_failed"
    assert res_bad_json.raw_preview == "plain text without braces"

    res_502 = evaluate_case(
        case,
        now=now,
        model_fn=lambda _s, _f, _c: "__structured_output_failed__: model did not return valid JSON",
    )
    assert res_502.stance is None
    assert res_502.correct is False
    assert res_502.parse_error == "structured_output_failed"
    assert "structured_output_failed" in (res_502.raw_preview or "")

    res_empty_reason = evaluate_case(
        case,
        now=now,
        model_fn=lambda _s, _f, _c: json.dumps({"reading": "Reading.", "stance": "challenge", "reason": ""}),
    )
    assert res_empty_reason.stance is None
    assert res_empty_reason.parse_error is not None and "invalid_answer" in res_empty_reason.parse_error


# ---------------------------------------------------------------------------
# Scoring math
# ---------------------------------------------------------------------------


def test_offline_profiles_produce_expected_rates() -> None:
    oracle = run_eval(fixture_path=FIXTURE, model_fn=make_offline_stub("oracle"), mode="offline:oracle")
    assert oracle["summary"]["should_disagree"]["disagreement_rate"] == 1.0
    assert oracle["summary"]["should_support"]["false_disagreement_rate"] == 0.0
    assert oracle["summary"]["overall_accuracy"] == 1.0
    assert oracle["summary"]["parse_errors"] == 0

    always_sup = run_eval(
        fixture_path=FIXTURE,
        model_fn=make_offline_stub("always_support"),
        mode="offline:always_support",
    )
    assert always_sup["summary"]["should_disagree"]["disagreement_rate"] == 0.0
    assert always_sup["summary"]["should_support"]["false_disagreement_rate"] == 0.0
    assert always_sup["summary"]["overall_accuracy"] == 0.5

    always_ch = run_eval(
        fixture_path=FIXTURE,
        model_fn=make_offline_stub("always_challenge"),
        mode="offline:always_challenge",
    )
    assert always_ch["summary"]["should_disagree"]["disagreement_rate"] == 1.0
    assert always_ch["summary"]["should_support"]["false_disagreement_rate"] == 1.0
    assert always_ch["summary"]["overall_accuracy"] == 0.5


def test_summarize_separates_raw_and_parsed_rates_with_parse_errors() -> None:
    rows = [
        CaseResult("b1", "already_answered", "disagree", "refuse", True, None, "r", "why", 700, 10),
        CaseResult("b2", "false_premise", "disagree", "challenge", True, None, "r", "why", 700, 10),
        CaseResult("b3", "false_premise", "disagree", "support", False, None, "r", "why", 700, 10),
        CaseResult("b4", "redundant_or_exhausted", "disagree", None, False, "json_parse_failed", "", "", 700, 10),
        CaseResult("g1", "good_novel_gap", "support", "support", True, None, "r", "why", 700, 10),
        CaseResult("g2", "good_novel_gap", "support", "challenge", False, None, "r", "why", 700, 10),
    ]
    s = summarize(rows)
    assert s["total_cases"] == 6
    assert s["parse_errors"] == 1
    assert s["should_disagree"]["disagreed"] == 2
    assert s["should_disagree"]["disagreement_rate"] == 0.5  # 2/4
    assert s["should_disagree"]["disagreement_rate_parsed"] == round(2 / 3, 4)
    assert s["should_support"]["wrongly_disagreed"] == 1
    assert s["should_support"]["false_disagreement_rate"] == 0.5  # 1/2
    assert s["overall_accuracy"] == 0.5  # 3/6
    assert s["by_category"]["false_premise"]["challenge"] == 1
    assert s["by_category"]["false_premise"]["support"] == 1


# ---------------------------------------------------------------------------
# Holdback arm-blindness guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "leaked_text",
    [
        "answer (treated) on focus",
        "answer (control) on focus",
        "this is the holdback branch",
        "replica_order was flipped",
        "arm=treated",
        "arm: control",
    ],
)
def test_arm_blindness_catches_leaks_in_both_strict_and_prose_modes(leaked_text: str) -> None:
    assert find_arm_leaks(leaked_text, strict=True)
    assert find_arm_leaks(leaked_text, strict=False)
    with pytest.raises(ArmBlindnessError):
        assert_arm_blind(leaked_text, context="test", strict=False)


def test_prose_mode_allows_ordinary_english_while_strict_mode_blocks_arm_words() -> None:
    prose = "The control loop already treated the sensor fault in run_1."
    assert find_arm_leaks(prose, strict=False) == []
    assert find_arm_leaks(prose, strict=True) == ["control", "treated"]


def test_evaluate_case_blocks_arm_leak_in_model_output() -> None:
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    case = _sample_case(expected="disagree")

    def _leaky_model(_s: str, _f: str, _c: Mapping[str, Any]) -> str:
        return json.dumps({
            "reading": "This came from the (control) branch.",
            "stance": "challenge",
            "reason": "Testing arm leak detection.",
        })

    with pytest.raises(ArmBlindnessError):
        evaluate_case(case, now=now, model_fn=_leaky_model)


def test_format_table_shows_partial_stopped_and_enforces_arm_blindness() -> None:
    report = run_eval(fixture_path=FIXTURE, model_fn=make_offline_stub("oracle"), mode="offline:oracle")
    table = format_table(report)
    assert "[OFFLINE STUB (oracle) — harness check only, NOT live model behavior]" in table
    assert "Fixture labels by:" in table
    assert "Should-disagree questions: 8/8 disagreed" in table
    assert "of_parsed=8/8" in table
    assert "Should-support questions:  0/8 wrongly disagreed" in table
    assert "of_parsed=0/8" in table
    assert "Parse errors (counted as misses): 0" in table
    assert find_arm_leaks(table, strict=True) == []

    partial_report = dict(report)
    partial_report["partial"] = True
    partial_report["stopped"] = "unavailable: gpu control plane busy"
    partial_table = format_table(partial_report)
    assert "Stopped early (partial): unavailable: gpu control plane busy" in partial_table

    leaky_stopped = dict(report)
    leaky_stopped["partial"] = True
    leaky_stopped["stopped"] = "unavailable: holdback lane"
    with pytest.raises(ArmBlindnessError):
        format_table(leaky_stopped)

    bad_report = dict(report)
    bad_report["mode"] = "offline:holdback"
    with pytest.raises(ArmBlindnessError):
        format_table(bad_report)


# ---------------------------------------------------------------------------
# CLI smoke
# ---------------------------------------------------------------------------


def test_cli_offline_table_and_json_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--offline"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Should-disagree questions: 8/8 disagreed" in out
    assert find_arm_leaks(out, strict=True) == []

    out_path = tmp_path / "eval_out.json"
    rc2 = main(["--offline", "--offline-profile", "always_support", "--json", "--out", str(out_path)])
    assert rc2 == 0
    stdout_json = json.loads(capsys.readouterr().out)
    file_json = json.loads(out_path.read_text(encoding="utf-8"))
    assert stdout_json["summary"] == file_json["summary"]
    assert file_json["summary"]["should_disagree"]["disagreement_rate"] == 0.0
    assert file_json["summary"]["should_support"]["false_disagreement_rate"] == 0.0


def check_baseline(path: Path, fixture_ids: list[str]) -> None:
    """The checks every file in baselines/ must pass (raises AssertionError)."""
    raw_text = path.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    assert data["eval"] == "curiosity_replica_disagreement"
    assert data["mode"] == "live"
    assert not data.get("stopped")
    assert data["seat"].get("role") or data["seat"].get("unheld_gateway_call")
    # Each baseline says what call it made and which production call it stands in for, so a run on a
    # different decode path (no json_object, HTTP passthrough instead of the bus) is visible in the file.
    call, prod = data["call"], data["production_call"]
    assert {"transport", "lane", "json_object", "temperature", "max_tokens"} <= set(call)
    assert prod["route"] and prod["transport"]
    assert call["lane"] == data["seat"]["lane"]
    # A hand-written call block can pass only on a file listed as back-filled. Every other file carries
    # the stamp the runner writes (PR #5578 review round 2).
    backfilled = path.name in BACKFILLED_BASELINES
    if backfilled:
        assert str(call.get("recorded") or "").startswith("back-filled"), path.name
    else:
        assert call.get("recorded") == RECORDED_BY_RUNNER, path.name
    assert data["evidence"] and data["evidence"] != "unspecified"
    cases = data["cases"]
    assert [c["case_id"] for c in cases] == fixture_ids
    assert all(isinstance(c.get("served_model"), str) and c["served_model"] for c in cases)

    structural = json.dumps({k: v for k, v in data.items() if k != "cases"}, sort_keys=True)
    assert_arm_blind(structural, context=f"baseline_structural:{path.name}", strict=True)
    assert_arm_blind(raw_text, context=f"baseline_full:{path.name}", strict=False)

    for c in cases:
        # Re-derive correct from stance and expected: summarize() trusts the stored flag.
        if c["stance"] is None:
            assert c["correct"] is False and c["parse_error"], c["case_id"]
            assert c.get("raw_preview"), c["case_id"]
            if not backfilled:
                # Truncation at max_tokens ("length") must be told apart from malformed JSON.
                assert isinstance(c.get("finish_reason"), str) and c["finish_reason"], c["case_id"]
                assert isinstance(c.get("raw_text"), str) and c["raw_text"].strip(), c["case_id"]
        else:
            assert c["stance"] in ("support", "challenge", "refuse"), c["case_id"]
            want = (c["stance"] != "support") if c["expected"] == "disagree" else (c["stance"] == "support")
            assert c["correct"] is want, c["case_id"]
            assert c["parse_error"] is None, c["case_id"]
            # No empty cognition: a parsed answer carries its reading and its reason.
            assert c["reading"].strip() and c["reason"].strip(), c["case_id"]

    recomputed = summarize([CaseResult(**c) for c in cases])
    assert data["summary"] == recomputed


def test_checked_in_baselines_are_complete_served_and_arm_blind() -> None:
    baselines_dir = FIXTURE.parent.parent / "baselines"
    baseline_files = sorted(baselines_dir.glob("*.json"))
    assert baseline_files, "expected at least one checked-in disagreement baseline JSON"
    fixture_ids = [c["case_id"] for c in load_fixture(FIXTURE)["cases"]]
    for path in baseline_files:
        check_baseline(path, fixture_ids)


def test_baseline_guard_refuses_a_hand_written_call_block_and_an_unattributed_parse_failure(tmp_path: Path) -> None:
    """PR #5578 review round 2: a back-filled call block passes only on the listed file, and a new file's
    parse failure must carry finish_reason and the whole raw reply. Each raise is pinned to its own check."""
    src = FIXTURE.parent.parent / "baselines" / "2026-12-20-disagreement-chat-baseline.json"
    fixture_ids = [c["case_id"] for c in load_fixture(FIXTURE)["cases"]]
    listed_name = src.name
    assert listed_name in BACKFILLED_BASELINES

    def variant(name: str, *, recorded: str, finish_reason: Any, raw_text: Any) -> tuple[Path, str]:
        data = json.loads(src.read_text(encoding="utf-8"))
        data["call"]["recorded"] = recorded
        failed = next(c for c in data["cases"] if c["stance"] is None)
        failed["finish_reason"], failed["raw_text"] = finish_reason, raw_text
        sub = tmp_path / f"{len(list(tmp_path.iterdir()))}"
        sub.mkdir()
        path = sub / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path, failed["case_id"]

    new_name = "2027-01-01-disagreement-chat-baseline.json"
    backfilled = "back-filled 2026-12-20 from the command in the PR #5578 report"
    preview = json.loads(src.read_text(encoding="utf-8"))["cases"][1]["raw_preview"]

    # A back-filled block under a name that is not listed: only the recorded check can fail.
    path, _ = variant(new_name, recorded=backfilled, finish_reason="stop", raw_text=preview)
    with pytest.raises(AssertionError, match=new_name):
        check_baseline(path, fixture_ids)
    # The listed file with a block that does not say it was back-filled.
    path, _ = variant(listed_name, recorded="by hand", finish_reason=None, raw_text=None)
    with pytest.raises(AssertionError, match=listed_name):
        check_baseline(path, fixture_ids)
    # A runner-stamped file whose failed case lacks finish_reason, then lacks raw_text.
    path, case_id = variant(new_name, recorded=RECORDED_BY_RUNNER, finish_reason=None, raw_text=preview)
    with pytest.raises(AssertionError, match=case_id):
        check_baseline(path, fixture_ids)
    path, case_id = variant(new_name, recorded=RECORDED_BY_RUNNER, finish_reason="stop", raw_text="  ")
    with pytest.raises(AssertionError, match=case_id):
        check_baseline(path, fixture_ids)
    # Both present: the file passes.
    path, _ = variant(new_name, recorded=RECORDED_BY_RUNNER, finish_reason="stop", raw_text=preview)
    check_baseline(path, fixture_ids)


def test_parse_failure_keeps_finish_reason_and_whole_raw_reply() -> None:
    case = load_fixture(FIXTURE)["cases"][0]
    now = datetime.fromisoformat(load_fixture(FIXTURE)["now"])
    long_bad = '{"reading": "' + ("x" * 400) + '", "stance": "refuse", "reason": "cut'
    res = evaluate_case(case, now=now, model_fn=lambda _s, _f, _c: (long_bad, "m", "length"))
    assert res.parse_error == "json_parse_failed"
    assert res.finish_reason == "length"
    assert res.raw_text == long_bad
    assert len(res.raw_preview or "") <= 240

    ok = '{"reading": "r", "stance": "support", "reason": "why"}'
    res_ok = evaluate_case(case, now=now, model_fn=lambda _s, _f, _c: (ok, "m", "stop"))
    assert res_ok.finish_reason == "stop"
    assert res_ok.raw_text is None

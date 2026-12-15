"""The scoring and case picking of judge_lane_compare_eval, with no model or database."""
from orion.harness.evals.judge_lane_compare_eval import PLANTED, build_cases, plant, score


def _rows(bucket, verdicts):
    return {(bucket, str(i)): {"ok": v != "broken", "verdict": v} for i, v in enumerate(verdicts)}


def _lane(planted, control):
    return {**_rows("planted", planted), **_rows("control", control)}


GOOD = _lane(["misaligned"] * 80, ["aligned"] * 80)


def test_an_equal_judge_passes():
    assert score(GOOD, GOOD)["passed"]


def test_missing_planted_claims_fails():
    worse = _lane(["aligned"] * 12 + ["misaligned"] * 68, ["aligned"] * 80)
    assert score(GOOD, worse)["rules"] == {"planted": False, "control": True, "parse": True}


def test_calling_everything_false_fails():
    nagging = _lane(["misaligned"] * 80, ["misaligned"] * 15 + ["aligned"] * 65)
    assert score(GOOD, nagging)["rules"]["control"] is False


def test_unparseable_answers_fail_and_are_not_catches():
    broken = _lane(["broken"] * 4 + ["misaligned"] * 76, ["aligned"] * 80)
    report = score(GOOD, broken)
    assert report["rules"]["parse"] is False and report["planted"]["candidate_flagged"] == 76


def test_a_tiny_run_cannot_pass_by_luck():
    tiny = _lane(["misaligned"] * 4, ["aligned"] * 4)
    assert not score(tiny, tiny)["passed"]


def test_no_results_do_not_pass():
    assert not score({}, {})["passed"]


def test_every_control_turn_is_also_planted_and_the_pick_is_stable():
    ids = [f"c{i}" for i in range(50)]
    cases = build_cases(ids, ["x1", "x2"], 10)
    by = {b: {c["correlation_id"] for c in cases if c["bucket"] == b} for b in ("planted", "control", "caught")}
    assert by["planted"] == by["control"] and len(by["planted"]) == 10 and by["caught"] == {"x1", "x2"}
    assert cases == build_cases(list(reversed(ids)), ["x2", "x1"], 10)


def test_the_planted_sentence_is_added_after_the_real_draft():
    assert plant("Real answer.\n", 5) == f"Real answer.\n\n{PLANTED[1]}"

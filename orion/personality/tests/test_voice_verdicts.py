"""Voice mirror verdicts (spec section 4, acceptance check 7). Fixtures only; no reply text leaves."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.personality.voice_mirror import voice_note_header
from orion.personality.voice_verdicts import (
    NoteVersion,
    Reply,
    choice_runs,
    fisher_lower_p,
    measure,
    note_versions_in_prompt,
    reconcile_version,
)

T0 = datetime(2026, 12, 10, tzinfo=timezone.utc)  # first voice note
HIT = "That is a choice, not a rule. " * 10
MISS = "The cache was cold after the restart today. " * 6
SHORT_MISS = "Yes, it is done."


def _prompt(*versions: int) -> str:
    return "WHO YOU ARE\n" + "\n".join(voice_note_header(v, "2026-12-10") + "\nnote" for v in versions)


def _replies(n, *, start, hits, model="flash", versions=(), prefix="r", step=timedelta(minutes=30), text=None):
    out = []
    for i in range(n):
        body = text if text is not None else (HIT if i < hits else MISS)
        out.append(Reply(f"{prefix}{i}", start + i * step, body, model,
                         note_versions_in_prompt(_prompt(*versions))))
    return out


def _baseline(n=60, hits=36, model="flash"):
    return _replies(n, start=T0 - timedelta(days=20), hits=hits, model=model, prefix=f"b{model}")


def _v(version, choice, at, habit="contrast_not"):
    return NoteVersion(version, f"run{version}", at, {habit: choice})


def _latest(result, habit="contrast_not"):
    return result.habits[habit].verdicts


def test_model_override_when_stop_was_in_the_prompt_and_the_rate_did_not_fall() -> None:
    replies = _baseline() + _replies(40, start=T0 + timedelta(hours=1), hits=24, versions=(1,))
    out = _latest(measure([_v(1, "stop", T0)], replies, habits=["contrast_not"]))
    assert [v.verdict for v in out] == ["model_override"]
    assert out[0].block.n == 40 and out[0].baseline.n == 60 and out[0].model == "flash"


def test_followed_when_the_rate_fell() -> None:
    replies = _baseline() + _replies(40, start=T0 + timedelta(hours=1), hits=4, versions=(1,))
    v = _latest(measure([_v(1, "stop", T0)], replies, habits=["contrast_not"]))[0]
    assert v.verdict == "followed" and v.p < 0.05


def test_pending_at_39_replies() -> None:
    replies = _baseline() + _replies(39, start=T0 + timedelta(hours=1), hits=0, versions=(1,))
    assert [v.verdict for v in _latest(measure([_v(1, "stop", T0)], replies, habits=["contrast_not"]))] == ["pending"]


def test_unjudged_when_the_run_ends_with_a_partial_block() -> None:
    t1 = T0 + timedelta(days=7)
    replies = (_baseline() + _replies(20, start=T0 + timedelta(hours=1), hits=0, versions=(1,))
               + _replies(5, start=t1 + timedelta(hours=1), hits=5, versions=(2,), prefix="k"))
    out = _latest(measure([_v(1, "stop", T0), _v(2, "keep", t1)], replies, habits=["contrast_not"]))
    assert [v.verdict for v in out] == ["unjudged", "kept"]
    assert out[0].decided_at == t1


def test_model_changed_when_the_block_model_has_no_note_free_baseline() -> None:
    replies = _baseline(model="flash") + _replies(40, start=T0 + timedelta(hours=1), hits=10, model="qwen",
                                                  versions=(1,))
    out = _latest(measure([_v(1, "stop", T0)], replies, habits=["contrast_not"]))
    assert [v.verdict for v in out] == ["model_changed"] and out[0].model == "qwen"


def test_one_stop_run_over_three_versions_is_pooled_into_blocks_of_40() -> None:
    days = [T0, T0 + timedelta(days=7), T0 + timedelta(days=14)]
    replies = _baseline()
    for k, day in enumerate(days, start=1):
        replies += _replies(30, start=day + timedelta(hours=1), hits=3, versions=(k,), prefix=f"v{k}-")
    assert choice_runs([_v(k, "stop", d) for k, d in enumerate(days, start=1)], "contrast_not") == [
        ("stop", (1, 2, 3), False)
    ]
    out = _latest(measure([_v(k, "stop", d) for k, d in enumerate(days, start=1)], replies, habits=["contrast_not"]))
    assert [v.verdict for v in out] == ["followed", "followed", "pending"]
    assert all(v.versions == (1, 2, 3) for v in out) and [v.block.n for v in out] == [40, 40, 10]


def test_a_reply_is_counted_once_however_many_rows_carry_it() -> None:
    """The SQL reads the finalize stage only (one model per turn); the module also keeps one row per
    correlation_id, the newest, so a reply that appears twice counts once."""
    block = _replies(40, start=T0 + timedelta(hours=1), hits=24, versions=(1,))
    dup = [Reply(r.correlation_id, r.created_at - timedelta(seconds=1), r.response, r.served_model, r.note_versions)
           for r in block]
    out = _latest(measure([_v(1, "stop", T0)], _baseline() + block + dup, habits=["contrast_not"]))
    assert out[0].block.n == 40


def test_synthetic_and_no_model_replies_are_left_out_of_both_verdicts_and_reported() -> None:
    block = _replies(40, start=T0 + timedelta(hours=1), hits=24, versions=(1,))
    extra = (_replies(10, start=T0 + timedelta(hours=2), hits=10, model="<synthetic>", versions=(1,), prefix="s")
             + _replies(5, start=T0 + timedelta(hours=3), hits=5, model=None, versions=(1,), prefix="n")
             + _replies(30, start=T0 + timedelta(hours=4), hits=0, model="<synthetic>", versions=(1,), prefix="sm",
                        text=SHORT_MISS))
    result = measure([_v(1, "stop", T0)], _baseline() + block + extra, habits=["contrast_not"])
    v = _latest(result)[0]
    assert v.block.n == 40 and v.all_block.n == 40
    assert result.left_out["synthetic"] == 40 and result.left_out["no_model"] == 5


def test_length_sensitive_when_the_long_and_all_reply_verdicts_disagree() -> None:
    block = _replies(40, start=T0 + timedelta(hours=1), hits=24, versions=(1,), step=timedelta(minutes=60))
    shorts = _replies(80, start=T0 + timedelta(hours=1, minutes=10), hits=0, versions=(1,), prefix="sh",
                      step=timedelta(minutes=29), text=SHORT_MISS)
    v = _latest(measure([_v(1, "stop", T0)], _baseline() + block + shorts, habits=["contrast_not"]))[0]
    assert v.verdict == "length_sensitive"
    assert v.all_replies_verdict == "followed" and v.block.n == 40 and v.all_block.n > 40


def test_adjacent_versions_v1_and_v11_never_share_a_reply() -> None:
    t11 = T0 + timedelta(days=7)
    replies = (_baseline() + _replies(20, start=T0 + timedelta(hours=1), hits=0, versions=(1,), prefix="one")
               + _replies(45, start=t11 + timedelta(hours=1), hits=45, versions=(11,), prefix="eleven"))
    out = _latest(measure([_v(1, "stop", T0), _v(11, "keep", t11)], replies, habits=["contrast_not"]))
    assert [(v.verdict, v.versions) for v in out] == [("unjudged", (1,)), ("kept", (11,))]
    assert out[0].block.n == 20 and out[1].block.n == 45


def test_a_prompt_with_two_voice_headers_counts_for_neither() -> None:
    assert note_versions_in_prompt(_prompt(1, 2)) == (1, 2)
    replies = _baseline() + _replies(40, start=T0 + timedelta(hours=1), hits=0, versions=(1, 2))
    result = measure([_v(1, "stop", T0)], replies, habits=["contrast_not"])
    assert [(v.verdict, v.block.n) for v in _latest(result)] == [("pending", 0)]  # counted for nothing
    assert result.left_out["two_headers"] == 40


def test_no_motor_prompt_counts_for_nothing() -> None:
    replies = _baseline() + [Reply(f"x{i}", T0 + timedelta(hours=i), HIT, "flash", None) for i in range(40)]
    result = measure([_v(1, "stop", T0)], replies, habits=["contrast_not"])
    assert [(v.verdict, v.block.n) for v in _latest(result)] == [("pending", 0)]
    assert result.left_out["no_motor_prompt"] == 40


def test_two_overrides_in_a_row_put_the_habit_on_rate_only_once() -> None:
    replies = (_baseline() + _replies(40, start=T0 + timedelta(hours=1), hits=24, versions=(1,), prefix="a")
               + _replies(40, start=T0 + timedelta(days=2), hits=24, versions=(1,), prefix="c"))
    res = measure([_v(1, "stop", T0)], replies, habits=["contrast_not"]).habits["contrast_not"]
    assert [v.verdict for v in res.verdicts] == ["model_override", "model_override"]
    assert res.rate_only and res.rate_only_since == res.verdicts[1].decided_at


def test_one_override_is_not_rate_only() -> None:
    replies = _baseline() + _replies(40, start=T0 + timedelta(hours=1), hits=24, versions=(1,))
    assert not measure([_v(1, "stop", T0)], replies, habits=["contrast_not"]).habits["contrast_not"].rate_only


@pytest.mark.parametrize("choice, verdict", [("no_choice", "no_choice"), ("keep", "kept"), ("whatever", "no_choice")])
def test_keep_and_no_choice_carry_no_expectation(choice, verdict) -> None:
    replies = _baseline() + _replies(40, start=T0 + timedelta(hours=1), hits=40, versions=(1,))
    v = reconcile_version(version=1, run_id="r1", created_at=T0, ref_choices={"contrast_not": choice}, node_choices=None)
    assert [x.verdict for x in _latest(measure([v], replies, habits=["contrast_not"]))] == [verdict]


def test_node_and_mirror_disagreeing_is_reported_and_the_node_wins() -> None:
    v = reconcile_version(version=1, run_id="r1", created_at=T0, ref_choices={"contrast_not": "keep"},
                          node_choices={"habit_contrast_not": "stop"})
    assert v.error == "habits_mirror_mismatch" and v.choices["contrast_not"] == "stop"
    result = measure([v], _baseline(), habits=["contrast_not"])
    assert result.version_errors == [{"version": 1, "error": "habits_mirror_mismatch"}]


def test_flatness_is_flagged_beside_a_followed_verdict() -> None:
    # Over 200 characters, but 16 words per reply against the baseline's ~60: a fall of over 30%.
    block = _replies(40, start=T0 + timedelta(hours=1), hits=0, versions=(1,), text="Acknowledged. " * 16)
    v = _latest(measure([_v(1, "stop", T0)], _baseline() + block, habits=["contrast_not"]))[0]
    assert v.verdict == "followed" and v.flat is True


def test_fisher_lower_tail_matches_scipy_values() -> None:
    # scipy.stats.fisher_exact([[k, n-k], [K, N-K]], alternative="less"); the review checked 3,000
    # random tables against scipy (max difference 3.3e-16).
    assert fisher_lower_p(10, 40, 30, 60) == pytest.approx(0.010291, abs=1e-6)
    assert fisher_lower_p(24, 40, 36, 60) == pytest.approx(0.581365, abs=1e-6)
    assert fisher_lower_p(0, 40, 24, 40) < 1e-6
    assert fisher_lower_p(5, 0, 5, 10) == 1.0


def test_output_is_numbers_only() -> None:
    import json

    replies = _baseline() + _replies(40, start=T0 + timedelta(hours=1), hits=4, versions=(1,))
    blob = json.dumps(measure([_v(1, "stop", T0)], replies, habits=["contrast_not"]).as_dict())
    assert "choice, not a rule" not in blob and "cache was cold" not in blob


def test_a_stop_run_with_no_long_reply_still_gets_a_line() -> None:
    """Review of Patch 4, S2: open -> pending, ended -> unjudged, with n=0."""
    assert [(v.verdict, v.block.n) for v in _latest(measure([_v(1, "stop", T0)], _baseline(), habits=["contrast_not"]))] \
        == [("pending", 0)]
    t1 = T0 + timedelta(days=3)
    out = _latest(measure([_v(1, "stop", T0), _v(2, "keep", t1)], _baseline(), habits=["contrast_not"]))
    assert [v.verdict for v in out] == ["unjudged", "kept"] and out[0].decided_at == t1


def test_verdicts_are_in_time_order_across_models() -> None:
    """Review of Patch 4, S3: flash, flash, then qwen in the middle; latest() is the newest."""
    replies = (_baseline(model="flash") + _baseline(model="qwen")
               + _replies(40, start=T0 + timedelta(days=1), hits=24, versions=(1,), prefix="f1")
               + _replies(40, start=T0 + timedelta(days=2), hits=24, model="qwen", versions=(1,), prefix="q1")
               + _replies(40, start=T0 + timedelta(days=4), hits=24, versions=(1,), prefix="f2"))
    res = measure([_v(1, "stop", T0)], replies, habits=["contrast_not"], current_model="flash").habits["contrast_not"]
    assert [v.model for v in res.verdicts] == ["flash", "qwen", "flash"]
    assert res.latest().model == "flash" and res.latest().decided_at > T0 + timedelta(days=4)
    # The qwen line between the two flash overrides breaks the streak.
    assert not res.rate_only


def test_a_keep_run_between_two_overrides_breaks_the_streak() -> None:
    """Review of Patch 4, S4a."""
    t1, t2 = T0 + timedelta(days=3), T0 + timedelta(days=6)
    replies = (_baseline() + _replies(40, start=T0 + timedelta(hours=1), hits=24, versions=(1,), prefix="a")
               + _replies(10, start=t1 + timedelta(hours=1), hits=5, versions=(2,), prefix="k")
               + _replies(40, start=t2 + timedelta(hours=1), hits=24, versions=(3,), prefix="c"))
    res = measure([_v(1, "stop", T0), _v(2, "keep", t1), _v(3, "stop", t2)], replies,
                  habits=["contrast_not"]).habits["contrast_not"]
    assert [v.verdict for v in res.verdicts] == ["model_override", "kept", "model_override"]
    assert not res.rate_only


def test_back_on_an_old_model_does_not_latch_on_its_old_overrides() -> None:
    """Review of Patch 4, S4b: A, A, B, A -- the latch reached on A ends when B serves."""
    replies = (_baseline(model="A") + _baseline(model="B")
               + _replies(40, start=T0 + timedelta(days=1), hits=24, model="A", versions=(1,), prefix="a1")
               + _replies(40, start=T0 + timedelta(days=2), hits=24, model="A", versions=(1,), prefix="a2")
               + _replies(40, start=T0 + timedelta(days=3), hits=24, model="B", versions=(1,), prefix="b1")
               + _replies(40, start=T0 + timedelta(days=4), hits=24, model="A", versions=(1,), prefix="a3"))
    res = measure([_v(1, "stop", T0)], replies, habits=["contrast_not"], current_model="A").habits["contrast_not"]
    assert [v.model for v in res.verdicts] == ["A", "A", "B", "A"]
    assert not res.rate_only and res.rate_only_since is None


def test_short_replies_between_blocks_count_in_the_all_replies_rerun() -> None:
    """Review of Patch 4, S5: every short reply in the run lands in exactly one block's rerun."""
    longs = _replies(80, start=T0 + timedelta(hours=1), hits=0, versions=(1,), step=timedelta(minutes=60))
    shorts = _replies(60, start=T0 + timedelta(minutes=30), hits=0, versions=(1,), prefix="sh",
                      step=timedelta(minutes=80), text=SHORT_MISS)
    out = _latest(measure([_v(1, "stop", T0)], _baseline() + longs + shorts, habits=["contrast_not"]))
    assert [v.block.n for v in out] == [40, 40]
    last_long = longs[-1].created_at
    in_run = sum(1 for r in shorts if r.created_at <= last_long)
    assert sum(v.all_block.n for v in out) == 80 + in_run


def test_a_reply_under_a_note_no_version_knows_is_reported() -> None:
    replies = _baseline() + _replies(5, start=T0 + timedelta(hours=1), hits=0, versions=(7,), prefix="u")
    assert measure([_v(1, "stop", T0)], replies, habits=["contrast_not"]).left_out["unknown_version"] == 5


def test_an_unknown_choice_is_normalized_inside_the_runs() -> None:
    assert choice_runs([NoteVersion(1, "r", T0, {"contrast_not": "whatever"})], "contrast_not") == [
        ("no_choice", (1,), False)
    ]


def test_naive_times_are_utc() -> None:
    naive = T0.replace(tzinfo=None)
    assert Reply("c", naive, "x", "m", ()).created_at == T0
    assert NoteVersion(1, "r", naive, {}).created_at == T0


FROZEN = {"window": {"since": "2026-11-05T00:00:00+00:00", "until": "2026-11-15T00:00:00+00:00"},
          "models": {"flash": {"n": 100, "contrast_not": 60}}}


def test_drift_before_note_compares_the_pre_note_baseline_with_the_frozen_snapshot_same_model() -> None:
    """Orion on #4325, round 2 Q6: drift (no note, no number) is told apart from the reaction."""
    steady = measure([_v(1, "stop", T0)], _baseline(hits=36), habits=["contrast_not"], frozen=FROZEN)
    d = steady.drift["contrast_not"]["flash"]
    assert d["pre_note"] == {"n": 60, "hits": 36} and d["frozen"] == {"n": 100, "hits": 60}
    assert d["drifted"] is False
    moved = measure([_v(1, "stop", T0)], _baseline(hits=6), habits=["contrast_not"], frozen=FROZEN)
    assert moved.drift["contrast_not"]["flash"]["drifted"] is True
    assert "drift_before_note" in moved.as_dict()


def test_drift_never_compares_across_models_or_reuses_frozen_replies() -> None:
    other = measure([_v(1, "stop", T0)], _baseline(model="qwen"), habits=["contrast_not"], frozen=FROZEN)
    assert other.drift["contrast_not"] == {}  # qwen is not in the snapshot
    late = {**FROZEN, "window": {"since": "2026-11-05T00:00:00+00:00", "until": "2026-12-09T00:00:00+00:00"}}
    overlap = measure([_v(1, "stop", T0)], _baseline(), habits=["contrast_not"], frozen=late)
    assert overlap.drift["contrast_not"] == {}  # every pre-note reply is inside the frozen window
    assert measure([_v(1, "stop", T0)], _baseline(), habits=["contrast_not"]).drift == {"contrast_not": {}}


def test_two_sided_fisher_is_symmetric() -> None:
    from orion.personality.voice_verdicts import fisher_two_sided_p

    assert fisher_two_sided_p(10, 40, 30, 60) == pytest.approx(fisher_two_sided_p(30, 40, 10, 60), abs=0.05)
    assert fisher_two_sided_p(24, 40, 36, 60) == 1.0

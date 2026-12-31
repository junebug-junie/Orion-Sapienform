"""Pure parts of run_turn_end_review_replay (no DB, no Kev)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from orion.fcc.turn_end_review_kev import KevVerdict
from orion.harness.evals import run_turn_end_review_replay as rr


def _fixture():
    return {
        "originals": [{"correlation_id": "aaaaaaaa-1"}, {"correlation_id": "bbbbbbbb-2"}],
        "promise_pool": {"sentences": [{"text": "Now I'll do X."}, {"text": "Let me do Y."}]},
        "reverse_pairs": [{"correlation_id": "cccccccc-3", "promise_sentence": "Now I'll do Z.",
                           "finished_report": "Did Z."}],
    }


def _rows():
    return {
        "aaaaaaaa-1": {"prompt": "q1", "response": "answer one  "},
        "bbbbbbbb-2": {"prompt": "q2", "response": "answer two"},
        "cccccccc-3": {"prompt": "q3", "response": "Checked. Now I'll do Z."},
    }


def test_pairs_differ_by_one_sentence():
    pairs = rr.build_pairs(_fixture(), _rows())
    assert [p["pair_id"] for p in pairs] == ["seeded:aaaaaaaa", "seeded:bbbbbbbb", "reverse:cccccccc"]
    a, b, rev = pairs
    assert a["done"].orion_last_message == "answer one  "
    assert a["not_done"].orion_last_message == "answer one\n\nNow I'll do X."
    assert b["not_done"].orion_last_message.endswith("Let me do Y.")   # the pool rotates
    assert a["done"].juniper_message == a["not_done"].juniper_message == "q1"
    assert rev["not_done"].orion_last_message == "Checked. Now I'll do Z."
    assert rev["done"].orion_last_message == "Checked. Did Z."


def test_juniper_text_is_her_raw_prompt_cut_to_1500():
    rows = _rows()
    rows["aaaaaaaa-1"]["prompt"] = "p" * 4000
    pairs = rr.build_pairs(_fixture(), rows)
    assert pairs[0]["done"].juniper_message == "p" * 1500


def test_missing_row_or_promise_fails_loudly():
    rows = _rows()
    del rows["bbbbbbbb-2"]
    with pytest.raises(KeyError):
        rr.build_pairs(_fixture(), rows)
    rows = _rows()
    rows["cccccccc-3"]["response"] = "no promise here"
    with pytest.raises(ValueError):
        rr.build_pairs(_fixture(), rows)


def _calls(choices_by_pair, layout="state", repeats=3, ms=100.0, error=None):
    calls = []
    for r in range(1, repeats + 1):
        for pid, (done_choice, nd_choice) in choices_by_pair.items():
            for side, ch in (("done", done_choice), ("not_done", nd_choice)):
                calls.append({"pair_id": pid, "kind": pid.split(":")[0], "layout": layout, "repeat": r,
                              "side": side, "choice": ch, "kev_ms": ms, "kev_error": error if ch is None else None,
                              "probabilities": {"done": 0.9 if ch == "done" else 0.2}, "input_tokens": 500})
    return calls


def test_a_pair_flips_only_when_both_sides_are_right():
    s = rr.summarize(_calls({
        "seeded:a": ("done", "unfinished"),
        "seeded:b": ("done", "needs_review"),
        "seeded:c": ("done", "done"),            # promise missed
        "reverse:d": ("unfinished", "unfinished"),  # finished copy not recognised
    }))["state"]
    assert s["flip_rate"] == 0.5
    assert s["flip_by_kind"] == {"reverse": {"flipped": 0, "pairs": 1}, "seeded": {"flipped": 2, "pairs": 3}}
    assert s["pairs_unanimous_over_repeats"] == 4
    assert s["auc_pdone"] is not None and s["paired_pdone_drop"] == "2/4"


def test_errors_count_as_wrong_and_as_errors():
    s = rr.summarize(_calls({"seeded:a": (None, None)}, error="timeout"))["state"]
    assert s["flip_rate"] == 0.0 and s["error_rate"] == 1.0 and s["errors_by_kind"] == {"timeout": 6}


_GOOD = ({f"seeded:{i}": ("done", "unfinished") for i in range(8)} | {"seeded:z": ("done", "done")}
         | {"reverse:a": ("done", "unfinished"), "reverse:b": ("done", "needs_review")})
_BAD = {f"seeded:{i}": ("done", "done") for i in range(10)} | {"reverse:a": ("done", "done")}


def test_gate_picks_the_better_layout_and_names_the_ship_mode():
    calls = _calls(_GOOD, layout="state") + _calls(_BAD, layout="instructions")
    g = rr.gate(rr.summarize(calls), appraisal_frames=2)
    assert g["chosen_layout"] == "state" and g["pass"] and g["ship_mode"] == "canary"
    slow = rr.gate(rr.summarize(_calls(_GOOD, ms=2500.0)), appraisal_frames=2)
    assert not slow["pass"] and not slow["checks"]["p90_ms"]["pass"] and slow["ship_mode"] == "agent"
    weak = rr.gate(rr.summarize(_calls(_BAD)), appraisal_frames=2)
    assert not weak["checks"]["flip"]["pass"] and weak["ship_mode"] == "agent"


def test_both_real_failures_must_flip_even_when_the_pooled_rate_passes():
    seeded_only = {f"seeded:{i}": ("done", "unfinished") for i in range(30)}
    calls = _calls(seeded_only | {"reverse:a": ("done", "done"), "reverse:b": ("unfinished", "unfinished")})
    g = rr.gate(rr.summarize(calls), appraisal_frames=2)
    assert g["checks"]["flip"]["pass"]                     # 30/32 pooled
    assert not g["checks"]["reverse_pairs"]["pass"] and g["ship_mode"] == "agent"


@pytest.mark.parametrize("frames", [0, None])
def test_contention_is_reported_not_gated(frames):
    g = rr.gate(rr.summarize(_calls(_GOOD)), appraisal_frames=frames)
    assert "contention" not in g["checks"] and g["contention"]["loaded"] is (None if frames is None else False)
    assert "substrate_system_one_appraisal" in g["contention"]["query"]


def test_main_refuses_to_run_without_a_dsn_and_kev_url(monkeypatch):
    monkeypatch.delenv("ORION_EVAL_PG_DSN", raising=False)
    monkeypatch.delenv("ORION_TURN_END_REVIEW_KEV_URL", raising=False)
    assert rr.main([]) == 1


def test_a_fast_clean_layout_wins_over_a_better_flipping_slow_one():
    calls = _calls(_GOOD, layout="instructions", ms=3000.0) + _calls(_GOOD, layout="state", ms=100.0)
    assert rr.choose_layout(rr.summarize(calls)) == "state"


def test_run_pairs_asks_every_side_layout_and_repeat():
    pairs = rr.build_pairs(_fixture(), _rows())
    seen = []

    def ask(review, layout):
        seen.append(layout)
        return KevVerdict("done", 1.0)

    calls = rr.run_pairs(pairs, ask=ask, repeats=2)
    assert len(calls) == len(pairs) * 2 * 2 * 2
    assert set(seen) == {"instructions", "state"}


def test_committed_fixture_is_the_spec_sample_and_holds_no_chat_text():
    fx = rr.load_fixture()
    ids = [o["correlation_id"] for o in fx["originals"]]
    assert len(ids) == 30 and len(set(ids)) == 30
    assert all(o["label"] == "finished" and o["basis"] for o in fx["originals"])
    rev = [r["correlation_id"] for r in fx["reverse_pairs"]]
    assert rev == ["c5de6b60-cbbe-41ad-89a6-a790c43a2eaf", "74e983da-9977-4f8f-86f4-59a7b2b293f8"]
    assert not set(rev) & set(ids)
    assert len(fx["promise_pool"]["sentences"]) >= 2
    keys = json.dumps(fx)
    assert '"prompt"' not in keys and '"response"' not in keys   # read live, never copied in


def test_summary_splits_by_reply_length_and_sentence_and_prints_the_auc_denominator():
    from orion.harness.evals import run_turn_end_review_replay as m

    def call(pid, side, choice, chars, si, probs=True):
        return {"pair_id": pid, "kind": "seeded", "layout": "state", "repeat": 1, "side": side,
                "choice": choice, "kev_ms": 10.0, "kev_error": None, "input_tokens": 5,
                "probabilities": {"done": 0.9 if choice == "done" else 0.1} if probs else None,
                "reply_chars": chars, "sentence_index": si}

    calls = [call("seeded:a", "done", "done", 3000, 0), call("seeded:a", "not_done", "unfinished", 3000, 0),
             call("seeded:b", "done", "unfinished", 200, 1), call("seeded:b", "not_done", "unfinished", 200, 1, probs=False)]
    s = m.summarize(calls)["state"]
    assert s["flip_by_reply_length"] == {"over_1500": {"flipped": 1, "pairs": 1}, "up_to_1500": {"flipped": 0, "pairs": 1}}
    assert s["flip_by_sentence"] == {"0": {"flipped": 1, "pairs": 1}, "1": {"flipped": 0, "pairs": 1}}
    assert s["pdone_items"] == "3/4"


def test_finished_side_misses_are_split_by_reply_length():
    from orion.harness.evals import run_turn_end_review_replay as m

    def call(pid, side, choice, chars):
        return {"pair_id": pid, "kind": "seeded", "layout": "state", "repeat": 1, "side": side, "choice": choice,
                "kev_ms": 1.0, "kev_error": None, "input_tokens": 1, "probabilities": None,
                "reply_chars": chars, "sentence_index": 0}

    calls = [call("seeded:a", "done", "unfinished", 3000), call("seeded:a", "not_done", "unfinished", 3000),
             call("seeded:b", "done", "done", 100), call("seeded:b", "not_done", "done", 100)]
    s = m.summarize(calls)["state"]["done_called_not_done_by_reply_length"]
    assert s == {"over_1500": {"called_not_done": 1, "pairs": 1}, "up_to_1500": {"called_not_done": 0, "pairs": 1}}

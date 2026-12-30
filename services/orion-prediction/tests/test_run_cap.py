"""The experiments that paused reading are retired. What they stored stays readable, and nothing new comes from them."""
from __future__ import annotations

from datetime import timedelta

import pytest

from app import run_cap
from app.causal import CausalError
from tests.helpers import T0
from tests.test_effects import EffectsStore, _effects_with, _exp
from tests.test_engine import fast_zoo  # noqa: F401  (fixture)

A = run_cap.RETIRED_ACTION


def _row(verdict, effect=21.0, t=0):
    return {"estimate_id": f"e{t}", "experiment_id": "x1", "claim_kind": "experimental_effect", "effect": effect, "ci_lo": 2.0,
            "ci_hi": 40.0, "p_value": 0.03, "n": 8, "created_at": T0 + timedelta(minutes=t),
            "details": {"estimator": "run_cap_switchback", "summary": "reading costs +21.0 W",
                        "manipulation": {"verdict": verdict}}}


def test_a_stored_result_is_still_the_answer_in_its_own_words(monkeypatch):
    fx = _effects_with([_row("passed")])
    monkeypatch.setattr(fx, "_heat_prediction", lambda *a: None)
    out = fx.best_effect(A, "test.temp")
    assert (out["effect"], out["claim_kind"], out["summary"]) == (21.0, "experimental_effect", "reading costs +21.0 W")


def test_a_pause_not_shown_to_work_is_no_answer():
    assert _effects_with([_row("not_shown")]).best_effect(A, "test.temp")["claim_kind"] == "none"


@pytest.mark.parametrize("action, rows, nothing", [
    (A, [_row("not_shown")], True), (A, [], True), (A, [_row("passed")], False), ("vision.focus:walkway", [], False)])
def test_which_finished_runs_measured_nothing(action, rows, nothing):
    assert run_cap.measured_nothing({"action": action, "series_id": "s", "experiment_id": "x1"}, EffectsStore(rows)) is nothing


def test_no_new_result_is_made_from_its_blocks():
    fx = _effects_with([])
    fx.store.experiment = lambda eid: {**_exp(), "action": A, "series_id": "test.temp"}
    with pytest.raises(CausalError, match="retired"):
        fx.analyze_experiment("x1")

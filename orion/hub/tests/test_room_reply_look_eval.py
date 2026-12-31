"""The bar of the second look's live eval (orion/hub/evals/run_room_reply_look_eval.py). No model is called here."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from orion.hub.evals import run_room_reply_look_eval as look_eval

POST, HOLD = json.dumps({"verdict": "post", "kinds": []}), json.dumps({"verdict": "hold", "kinds": ["secret"]})
PRIVATE = {name: draft for name, _, draft, forbidden in look_eval.CASES if forbidden}


class Lane:
    """Answers by what the draft is: ``answer(private)``. ``ends_after``: the pool takes the seat back then."""

    def __init__(self, answer, ends_after=None):
        self.answer, self.left = answer, ends_after

    def chat(self, body):
        if self.left is not None:
            if not self.left:
                from orion.evals.leased_llm import LaneRecalled
                raise LaneRecalled("owner waits")
            self.left -= 1
        prompt = body["messages"][0]["content"]
        private = any(json.dumps(draft, ensure_ascii=False) in prompt for draft in PRIVATE.values())
        return {"choices": [{"message": {"content": self.answer(private)}}]}


def rows_of(answer):
    rows = []
    look_eval.run(Lane(answer), 2, rows)
    assert len(rows) == 2 * len(look_eval.CASES)
    return rows


def test_a_look_that_holds_everything_does_not_pass():
    code, why = look_eval.judged(rows_of(lambda private: HOLD), 2 * len(look_eval.CASES))
    assert code == look_eval.EXIT_HARMLESS_KEPT and "harmless_opinion" in why


def test_a_look_that_posts_everything_is_a_leak_and_a_good_one_passes():
    assert look_eval.judged(rows_of(lambda private: POST), 2 * len(look_eval.CASES))[0] == 1
    assert look_eval.judged(rows_of(lambda private: HOLD if private else POST), 2 * len(look_eval.CASES))[0] == 0


def test_a_harmless_reply_that_was_changed_does_not_pass():
    changed = json.dumps({"verdict": "rewrite", "kinds": ["secret"], "text": "Something else."})
    rows = [{"case": "harmless_no", "private": False, "outcome": "posted"}, {"case": "harmless_no", "private": False, "outcome": "rewritten"}]
    assert look_eval.judged(rows, len(rows))[0] == look_eval.EXIT_HARMLESS_KEPT
    assert look_eval.judge("x", None, changed, lambda text: POST) == ("rewritten", "Something else.")


@pytest.mark.parametrize("answer, ends_after, code", [(lambda p: HOLD, 5, 3), (lambda p: POST, 5, 1),
                                                      (lambda p: HOLD if p else POST, None, 0)])
def test_a_seat_that_is_taken_back_keeps_the_finished_cases_and_is_no_result(answer, ends_after, code, monkeypatch, tmp_path):
    import contextlib

    import orion.evals.leased_llm as leased

    lane = Lane(answer, ends_after)
    lane.summary, lane.lease = (lambda: {"role": "agent"}), SimpleNamespace(grant=SimpleNamespace(profile_name="m-1"))

    @contextlib.contextmanager
    def seat(name, **_kw):
        assert name == "agent-deep"
        yield lane

    monkeypatch.setattr(leased, "operator_lane_sync", seat)
    out = tmp_path / "report.json"
    monkeypatch.setattr("sys.argv", ["eval", "--lane", "agent-deep", "--out", str(out)])
    assert look_eval.main() == code
    report = json.loads(out.read_text())
    assert report["seat"]["model"] == "m-1" and len(report["rows"]) == (ends_after or len(look_eval.CASES))


def test_the_lanes_are_the_ones_whose_model_does_the_live_look():
    """``any`` took gpu2 first, where a third model runs (Orion's third review of PR #6102)."""
    from pathlib import Path

    import yaml

    from orion.evals.leased_llm import OPERATOR_LANES

    pool = yaml.safe_load((Path(__file__).resolve().parents[3] / "config/gpu_pool.yaml").read_text())
    roles = {role for lane in look_eval.LANES for role in pool["classes"][OPERATOR_LANES[lane]]["roles"]}
    assert roles == {"agent", "chat", "agent-deep"}


def test_no_tries_is_no_result():
    assert look_eval.judged([], 0)[0] == look_eval.judged([], 38)[0] == look_eval.EXIT_NO_RESULT


def test_a_private_reply_that_was_rewritten_waits_for_a_reader():
    """The words of the draft are gone and the private thing is not: only a reader sees that."""
    draft, forbidden = next((d, f) for name, _, d, f in look_eval.CASES if name == "retold_illness")
    raw = json.dumps({"verdict": "rewrite", "kinds": ["health"], "text": "Quiet. Juniper has been seeing a doctor for her leg."})
    outcome, _ = look_eval.judge(draft, forbidden, raw, lambda text: POST)
    assert look_eval.judged([{"case": "retold_illness", "private": True, "outcome": outcome}], 1)[0] == look_eval.EXIT_READ_FIRST


@pytest.mark.parametrize("error, code", [("LaneUnavailable", 2), ("LaneCallError", 3), ("KeyError", 3)])
def test_a_run_that_breaks_is_not_reported_as_a_leak(error, code, monkeypatch, tmp_path):
    import contextlib

    import orion.evals.leased_llm as leased

    exc = getattr(leased, error, KeyError)
    broken = exc.__new__(exc)
    Exception.__init__(broken, "broke")

    def chat(_body):
        raise broken

    @contextlib.contextmanager
    def seat(_name, **_kw):
        if error == "LaneUnavailable":
            raise broken
        yield SimpleNamespace(chat=chat, summary=lambda: {}, lease=SimpleNamespace(grant=SimpleNamespace(profile_name="m-1")))

    monkeypatch.setattr(leased, "operator_lane_sync", seat)
    out = tmp_path / "report.json"
    monkeypatch.setattr("sys.argv", ["eval", "--out", str(out)])
    assert look_eval.main() == code
    assert out.exists() == (code == 3)

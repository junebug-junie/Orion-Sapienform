"""evals/run_current_turn_disclosure_live_eval.py calls the model only through an operator lane
(orion/evals/leased_llm.py): no model server URL, and a recall stops the run (exit 3, no result)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

EVAL = Path(__file__).resolve().parents[1] / "evals" / "run_current_turn_disclosure_live_eval.py"


def _load():
    spec = importlib.util.spec_from_file_location("disclosure_live_eval", EVAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Lane:
    lane = "chat"

    def __init__(self, error=None):
        self.error, self.bodies = error, []

    def chat(self, body, timeout_sec=None):
        self.bodies.append(body)
        if self.error:
            raise self.error
        return {"choices": [{"message": {"content": '{"signals": [], "wants_direct_answer": true}'}}]}


def test_the_eval_names_no_model_server_url():
    src = EVAL.read_text()
    assert "urllib.request" not in src and "--url" not in src


def test_a_call_goes_through_the_lane_with_thinking_off():
    mod = _load()
    lane = _Lane()
    raw, _ = mod._call(lane, "prompt")
    assert raw.startswith("{") and lane.bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "model" not in lane.bodies[0]   # the lane names its operator route itself


def test_a_recall_stops_the_run_instead_of_counting_a_failure():
    from orion.evals.leased_llm import LaneRecalled

    mod = _load()
    with pytest.raises(LaneRecalled):
        mod._run(_Lane(error=LaneRecalled("seat taken")), 1)


class _AnsweringLane:
    """Answers every case right, except the must-hit case, which it misses after ``good_for`` repeats."""

    lane = "chat"

    def __init__(self, mod, good_for: int, broken: str | None = None):
        self.mod, self.good_for, self.broken, self.seen = mod, good_for, broken, 0
        self.cases = {mod.build_current_turn_llm_prompt(c[2]): c for c in mod._CASES}

    def chat(self, body, timeout_sec=None):
        _, kind, message, direct = self.cases[body["messages"][0]["content"]]
        items = [{"phrase": message[:20], "type": "unresolved_question", "question": "How did it go?"}]
        if message in self.mod._MUST_HIT:
            self.seen += 1
            if self.seen > self.good_for:
                items = []
                if self.broken:
                    return {"choices": [{"message": {"content": self.broken}}]}
        if kind == "control":
            items = []
        return {"choices": [{"message": {"content": json.dumps({"wants_direct_answer": bool(direct), "items": items})}}]}


def test_an_item_without_a_question_is_a_miss_for_the_must_hit_case(capsys):
    mod = _load()
    no_question = json.dumps({"wants_direct_answer": False,
                              "items": [{"phrase": "a choir tour", "type": "unresolved_question"}]})
    assert mod.parse_current_turn_llm_read(no_question)["signals"]      # it is read as an item
    assert mod._run(_AnsweringLane(mod, 1, broken=no_question), 3) == 1
    assert "must hit [MISSED] 1/3 repeats" in capsys.readouterr().out


@pytest.mark.parametrize("good_for, repeats, code", [(0, 3, 1), (1, 3, 1), (2, 3, 0), (3, 3, 0), (1, 2, 1), (1, 1, 0)])
def test_the_case_the_eval_exists_for_must_hit_in_most_repeats(capsys, good_for, repeats, code):
    """Missing it every time leaves recall at 5 of 6, above the floor: only its own rule can fail the run."""
    mod = _load()
    assert mod._run(_AnsweringLane(mod, good_for), repeats) == code
    out = capsys.readouterr().out
    assert "tuning  disclosure recall" in out and "parse failures 0" in out
    recall = float(out.split("tuning  disclosure recall ")[1].split("= ")[1].split()[0])
    assert recall >= mod._RECALL_FLOOR
    assert f"must hit [{'MISSED' if code else 'OK'}] {min(good_for, repeats)}/{repeats} repeats" in out
    assert f"RESULT: {'FAIL' if code else 'PASS'}" in out and f"missed: {code} of 1" in out


def test_an_unreadable_answer_counts_as_a_miss_for_the_must_hit_case(capsys):
    mod = _load()
    assert mod._run(_AnsweringLane(mod, 1, broken="not json"), 3) == 1
    assert "must hit [MISSED] 1/3 repeats" in capsys.readouterr().out

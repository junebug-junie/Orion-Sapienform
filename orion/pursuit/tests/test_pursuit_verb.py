"""skills.pursuit.v1: who may ask, and what each answer of orion-durable-runs means."""
from __future__ import annotations

import urllib.error

import pytest

from orion.pursuit import verb

PID = "pursuit_0123456789ab"
OPEN = {"op": "open", "turn_id": "turn-1", "words": "find the leak", "about": "question", "because": "it drips"}
STOP = {"op": "stop", "pursuit_id": PID, "because": "enough", "stopped_by": "juniper"}
STORED = {"status": "stored", "pursuit_id": PID, "state": "open", "summary": "Opened."}


def origin(mark="orion", **over):
    return {"utterance_origin": mark, "policy_dispatch_only": False, "options_source": None, "capability_bridge": False,
            "workflow_subverb": False, "trigger_source": "cortex-orch", **over}


class Runs:
    def __init__(self, answer):
        self.answer, self.sent = answer, []

    def __call__(self, url, body, timeout):
        self.sent.append((url, body))
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


def ask(act, runs, who=None):
    return verb.forward(args={"act": act}, origin=origin() if who is None else who, runs_url="http://runs:8121/", timeout_sec=1, post=runs)


def http(code):
    return urllib.error.HTTPError("http://runs", code, "x", {}, None)


def test_a_stored_choice_carries_the_answer_and_a_refusal_its_reason():
    runs = Runs(STORED)
    out = ask(OPEN, runs)
    assert (out["status"], out["answer"]["pursuit_id"]) == ("stored", PID)
    assert runs.sent[0][0] == "http://runs:8121/pursuits/acts" and runs.sent[0][1]["words"] == "find the leak"
    out = ask(OPEN, Runs({"status": "refused", "reason": "5 are open", "summary": "Refused"}))
    assert (out["status"], out["reason"]) == ("refused", "5 are open")


@pytest.mark.parametrize("answer", [TimeoutError(), http(503), {"status": "stored"}, "yes", {**STORED, "pursuit_id": "pursuit_ffffffffffff"}])
def test_what_nobody_can_say_is_unknown_and_never_stored(answer):
    out = ask({"op": "pick_up", "turn_id": "t", "pursuit_id": PID, "because": "x"}, Runs(answer))
    assert out["status"] == "outcome_unknown" and out["answer"] is None


def test_a_4xx_stored_nothing():
    assert ask(OPEN, Runs(http(422)))["status"] == "refused"


@pytest.mark.parametrize("who", [
    {}, origin(None), origin("prime"), origin(trigger_source="orion-actions"), origin(policy_dispatch_only=True), origin(capability_bridge=True),
    origin(workflow_subverb=True), origin(options_source="workflow")])
def test_a_dispatcher_may_not_choose_for_orion(who):
    runs = Runs(STORED)
    assert ask(OPEN, runs, who)["reason"].startswith("origin_not_allowed") and not runs.sent


def test_a_stop_is_junipers_and_never_from_a_turn():
    for act, who in ((STOP, origin("orion")), ({**STOP, "turn_id": "turn-1"}, origin("juniper")), ({**STOP, "stopped_by": "prime"}, origin("juniper"))):
        runs = Runs(STORED)
        assert ask(act, runs, who)["reason"].startswith("origin_not_allowed") and not runs.sent
    assert ask(STOP, Runs({**STORED, "state": "stopped"}), origin("juniper"))["status"] == "stored"


def test_bad_words_are_refused_without_repeating_them():
    runs = Runs(STORED)
    out = ask({**OPEN, "about": "Robin"}, runs)
    assert out["status"] == "refused" and "Robin" not in str(out) and not runs.sent
    assert verb.forward(args={"act": OPEN, "x": 1}, origin=origin(), runs_url="u", timeout_sec=1, post=runs)["status"] == "refused" and not runs.sent

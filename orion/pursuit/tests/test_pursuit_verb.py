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


PRIME = {"trigger_source": "orion-mind.prime"}
PRIME_STOP = {**STOP, "stopped_by": "prime"}


def test_prime_can_stop_and_nothing_else():
    runs = Runs({**STORED, "state": "stopped"})
    assert ask(PRIME_STOP, runs, PRIME)["status"] == "stored" and runs.sent[0][1]["stopped_by"] == "prime"
    for act in (OPEN, STOP, {**PRIME_STOP, "turn_id": "turn-1"}, {"op": "pick_up", "turn_id": "t", "pursuit_id": PID, "because": "x"},
                {"op": "next", "turn_id": "t", "pursuit_id": PID, "because": "x", "next": "now"}):
        runs = Runs(STORED)
        assert ask(act, runs, PRIME)["reason"].startswith("origin_not_allowed") and not runs.sent, act


@pytest.mark.parametrize("who", [
    {**PRIME, "capability_bridge": True}, {**PRIME, "workflow_subverb": True}, {**PRIME, "policy_dispatch_only": True},
    {**PRIME, "options_source": "x"}, {**PRIME, "utterance_origin": "orion"}, origin("juniper"), origin("orion")])
def test_nobody_else_stops_in_primes_name(who):
    runs = Runs(STORED)
    assert ask(PRIME_STOP, runs, who)["reason"].startswith("origin_not_allowed") and not runs.sent


def test_primes_request_is_one_the_verb_takes_and_an_unreadable_reply_is_unknown():
    from orion.schemas.orion_pursuit import PursuitActRequestV1

    req = verb.prime_stop_request(PursuitActRequestV1.model_validate(PRIME_STOP), request_id="r1").model_dump(mode="json")
    runs = Runs({**STORED, "state": "stopped"})
    out = verb.forward(args=req["context"]["skill_args"], origin={"trigger_source": req["args"]["trigger_source"]}, runs_url="http://r", timeout_sec=1, post=runs)
    assert out["status"] == "stored"
    step = lambda said: {"result": {"steps": [{"result": {verb.PURSUIT_SKILL: {"metadata": {"skill_result": said}}}}]}}  # noqa: E731
    assert verb.result_of(step(out)) == ("stored", None)
    assert verb.result_of(step({"status": "refused", "reason": "it has ended"})) == ("refused", "it has ended")
    for odd in (None, "yes", {}, {"error": "x"}, step({"status": "fine"}), {"result": {"steps": None}}):
        assert verb.result_of(odd)[0] == "outcome_unknown", odd


def test_bad_words_are_refused_without_repeating_them():
    runs = Runs(STORED)
    out = ask({**OPEN, "about": "Robin"}, runs)
    assert out["status"] == "refused" and "Robin" not in str(out) and not runs.sent
    assert verb.forward(args={"act": OPEN, "x": 1}, origin=origin(), runs_url="u", timeout_sec=1, post=runs)["status"] == "refused" and not runs.sent


def test_a_second_try_with_the_outside_mark_is_still_the_same_turn():
    """Hub keys the session of a turn on this (services/orion-hub/scripts/curiosity_investigation.py), so a marked second try can go on in it."""
    from orion.schemas.orion_pursuit import unmarked_tag

    assert unmarked_tag("pursuit-marked:pursuit_a") == unmarked_tag("pursuit:pursuit_a") == "pursuit:pursuit_a"
    assert unmarked_tag("curiosity_seed") == "curiosity_seed"


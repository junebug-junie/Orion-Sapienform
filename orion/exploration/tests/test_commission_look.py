"""skills.exploration.commission_look.v1: who may ask, and what each answer of orion-mind becomes (issue #5158, task D6)."""

from __future__ import annotations

import urllib.error
from datetime import datetime, timezone
from pathlib import Path

import pytest

from orion.exploration import commission_look as cl
from orion.schemas.agenda import CommissionedLookV1

LOOK = CommissionedLookV1(request_id="req1", start_ref="referent:dock", domain="memory", why="the dock comes up twice", thought_id="t1",
                          asked_at=datetime(2026, 12, 16, 12, tzinfo=timezone.utc), prefer_refs=["act:a1"])
PRIME = {"utterance_origin": None, "policy_dispatch_only": False, "options_source": None, "capability_bridge": False, "workflow_subverb": False,
         "trigger_source": cl.PRIME_TRIGGER}


def run(answer=None, *, origin=PRIME, args=None, sent=None):
    def post(url, body, timeout):
        (sent if sent is not None else []).append((url, body, timeout))
        if isinstance(answer, Exception):
            raise answer
        return answer
    return cl.forward(args={"look": cl.asked(LOOK)} if args is None else args, origin=origin, mind_url="http://mind:1/", timeout_sec=8.0, post=post)


def test_it_sends_the_look_to_orion_mind_once_and_says_admitted():
    sent = []
    out = run({"request_id": "req1", "status": "admitted"}, sent=sent)
    assert (out["status"], out["request_id"]) == ("admitted", "req1")
    [(url, body, timeout)] = sent
    assert url == "http://mind:1/agenda/looks" and timeout == 8.0 and body["prefer_refs"] == ["act:a1"] and "state" not in body
    assert run({"request_id": "req1", "status": "unchanged"})["status"] == "admitted"  # the same request again


@pytest.mark.parametrize("origin", [None, {}, {**PRIME, "trigger_source": "cortex-orch"}, {**PRIME, "capability_bridge": True},
                                    {**PRIME, "workflow_subverb": True}, {**PRIME, "policy_dispatch_only": True}])
def test_only_prime_may_ask_and_a_refused_caller_sends_nothing(origin):
    sent = []
    out = run({"request_id": "req1", "status": "admitted"}, origin=origin, sent=sent)
    assert out["status"] == "refused" and out["reason"].startswith("origin_not_allowed") and sent == []


@pytest.mark.parametrize("args", [{}, {"look": "dock"}, {"look": cl.asked(LOOK), "force": True}, {"look": {**cl.asked(LOOK), "state": "done"}},
                                  {"look": {"request_id": "x"}}])
def test_anything_but_one_asked_look_is_refused_before_it_is_sent(args):
    sent = []
    assert run({"request_id": "req1", "status": "admitted"}, args=args, sent=sent)["reason"].startswith("bad_arguments") and sent == []


@pytest.mark.parametrize("answer, status, reason", [
    ({"request_id": "req1", "status": "refused", "reason": "5 looks have not ended yet"}, "refused", "5 looks have not ended yet"),
    ({"request_id": "req1", "status": "unsaved", "reason": "redis is away"}, "outcome_unknown", "redis is away"),
    ({"request_id": "other", "status": "admitted"}, "outcome_unknown", "another look"),
    ({"status": "fine"}, "outcome_unknown", "ValidationError"),
    (TimeoutError("timed out"), "outcome_unknown", "TimeoutError"),
    (urllib.error.HTTPError("u", 503, "no", {}, None), "outcome_unknown", "503"),
    (urllib.error.HTTPError("u", 422, "no", {}, None), "refused", "422"),
])
def test_only_a_clear_yes_is_a_success(answer, status, reason):
    out = run(answer)
    assert out["status"] == status and reason in out["reason"]


def test_the_reply_of_cortex_exec_is_read_from_the_step_also_when_it_failed():
    def reply(said):
        return {"ok": True, "result": {"status": "fail", "steps": [{"result": {cl.SKILL: {"ok": False, "metadata": {"skill_result": said}}}}]}}
    assert cl.result_of(reply({"status": "admitted"})) == ("admitted", None)
    assert cl.result_of(reply({"status": "refused", "reason": "no"})) == ("refused", "no")
    for unread in (None, {}, {"ok": False, "error": "no such verb"}, reply({"status": "great"}), reply(None), {"ok": True, "result": {"steps": []}}):
        assert cl.result_of(unread)[0] == "outcome_unknown"
    assert cl.result_of({"ok": False, "error": "no such verb"})[1] == "no such verb"


def test_the_request_names_prime_and_carries_the_look_and_its_act():
    req = cl.plan_request(LOOK, act_id="act_1")
    assert req.plan.verb_name == cl.SKILL and [s.verb_name for s in req.plan.steps] == [cl.SKILL] and req.plan.steps[0].services == []
    assert req.args.trigger_source == cl.PRIME_TRIGGER and req.args.request_id == "req1" and req.context["act_id"] == "act_1"
    assert CommissionedLookV1.model_validate(req.context["skill_args"]["look"]) == LOOK


def test_one_caller_sends_the_verb():
    """A second file that names the verb is a second way to put work on Prime's agenda: it needs its own review, then a line here."""
    root = Path(__file__).resolve().parents[3]
    known = {
        "orion/exploration/commission_look.py",                                  # both ends of it
        "orion/cognition/verbs/skills.exploration.commission_look.v1.yaml",     # its definition
        "orion/cognition/skill_markers.py",                                      # never a read-only probe
        "orion/bus/channels.yaml",                                               # who sends on the channel
        "services/orion-cortex-exec/app/verb_adapters.py",                       # the adapter
        "services/orion-cortex-exec/app/settings.py",                            # a comment on its two settings
    }
    found = set()
    for top in ("orion", "services", "scripts"):
        for p in (root / top).rglob("*"):
            if p.suffix in {".py", ".yaml", ".yml", ".js"} and not {"tests", "evals", "node_modules", "__pycache__"} & set(p.parts):
                if cl.SKILL[:-3] in p.read_text(encoding="utf-8", errors="ignore"):
                    found.add(p.relative_to(root).as_posix())
    assert found == known

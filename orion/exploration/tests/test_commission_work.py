"""skills.exploration.commission_work.v1: who may ask, and what each answer of orion-durable-runs becomes (issue #5159, step 7b). The reply is read as
a commissioned look's is: test_commission_look.py."""

from __future__ import annotations

import urllib.error
from datetime import datetime, timezone
from pathlib import Path

import pytest

from orion.exploration import commission_work as cw
from orion.exploration.commission_look import PRIME_TRIGGER
from orion.schemas.exploration_commission import CommissionRequestV1

WORK = CommissionRequestV1(request_id="req1", ask="investigate", thread_id="th1", question="Do they belong together?", finding_ids=["f1"], thought_id="t1",
                           asked_at=datetime(2026, 12, 24, 12, tzinfo=timezone.utc))
PRIME = {"utterance_origin": None, "policy_dispatch_only": False, "options_source": None, "capability_bridge": False, "workflow_subverb": False,
         "trigger_source": PRIME_TRIGGER}
YES = {"request_id": "req1", "status": "accepted"}


def run(answer=YES, *, origin=PRIME, args=None, sent=None):
    def post(url, body, timeout):
        (sent if sent is not None else []).append((url, body))
        if isinstance(answer, Exception):
            raise answer
        return answer
    return cw.forward(args={"work": WORK.model_dump(mode="json")} if args is None else args, origin=origin, runs_url="http://runs:1/", timeout_sec=8.0, post=post)


def test_it_sends_the_work_once_and_says_admitted():
    sent = []
    out = run(sent=sent)
    assert (out["status"], out["request_id"]) == ("admitted", "req1")
    [(url, body)] = sent
    assert url == "http://runs:1/exploration/commissions" and CommissionRequestV1.model_validate(body) == WORK


@pytest.mark.parametrize("origin", [None, {}, {**PRIME, "trigger_source": "cortex-orch"}, {**PRIME, "capability_bridge": True},
                                    {**PRIME, "workflow_subverb": True}, {**PRIME, "policy_dispatch_only": True}])
def test_only_prime_may_ask_and_a_refused_caller_sends_nothing(origin):
    sent = []
    assert run(origin=origin, sent=sent)["reason"].startswith("origin_not_allowed") and sent == []


@pytest.mark.parametrize("args", [{}, {"work": "dock"}, {"work": WORK.model_dump(mode="json"), "force": True}, {"work": {"request_id": "x"}},
                                  {"work": {**WORK.model_dump(mode="json"), "ask": "review", "finding_ids": ["a", "b"]}}])
def test_anything_but_one_piece_of_work_is_refused_before_it_is_sent(args):
    sent = []
    assert run(args=args, sent=sent)["reason"].startswith("bad_arguments") and sent == []


@pytest.mark.parametrize("answer, status, reason", [
    ({"request_id": "req1", "status": "refused", "reason": "another investigation is under way"}, "refused", "another investigation is under way"),
    ({"request_id": "other", "status": "accepted"}, "outcome_unknown", "other work"), ({"status": "fine"}, "outcome_unknown", "ValidationError"),
    (TimeoutError("timed out"), "outcome_unknown", "TimeoutError"), (urllib.error.HTTPError("u", 503, "no", {}, None), "outcome_unknown", "503"),
    (urllib.error.HTTPError("u", 422, "no", {}, None), "refused", "422")])
def test_only_a_clear_yes_is_a_success(answer, status, reason):
    out = run(answer)
    assert out["status"] == status and reason in out["reason"]


def test_the_request_names_prime_and_carries_the_work_and_its_act():
    req = cw.plan_request(WORK, act_id="act_1")
    assert req.plan.verb_name == cw.SKILL and [s.verb_name for s in req.plan.steps] == [cw.SKILL] and req.plan.steps[0].services == []
    assert req.args.trigger_source == PRIME_TRIGGER and req.args.extra["recall"]["enabled"] is False and req.context["act_id"] == "act_1"
    assert CommissionRequestV1.model_validate(req.context["skill_args"]["work"]) == WORK


def test_one_caller_sends_the_verb():
    """A second file that names the verb is a second way to start Prime's work: it needs its own review, then a line here."""
    root = Path(__file__).resolve().parents[3]
    known = {
        "orion/exploration/commission_work.py",                                  # both ends of it
        "orion/cognition/verbs/skills.exploration.commission_work.v1.yaml",     # its definition
        "orion/cognition/skill_markers.py",                                      # never a read-only probe
        "orion/bus/channels.yaml",                                               # who sends on the channel
        "services/orion-cortex-exec/app/verb_adapters.py",                       # the adapter
        "services/orion-cortex-exec/app/settings.py",                            # a comment on its two settings
    }
    found = set()
    for top in ("orion", "services", "scripts"):
        for p in (root / top).rglob("*"):
            if p.suffix in {".py", ".yaml", ".yml", ".js"} and not {"tests", "evals", "node_modules", "__pycache__"} & set(p.parts):
                if cw.SKILL[:-3] in p.read_text(encoding="utf-8", errors="ignore"):
                    found.add(p.relative_to(root).as_posix())
    assert found == known

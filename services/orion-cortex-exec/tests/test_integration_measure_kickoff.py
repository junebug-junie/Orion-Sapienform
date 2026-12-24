"""skills.integration.measure.v1 registers one durable run for a window and never says more than it knows (issue #3296, patch 3)."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone

import pytest

import app.verb_adapters as verb_adapters
from app import actions_skill_registry
from app.verb_adapters import IntegrationMeasureVerb
from orion.cognition import skills_manifest
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.core.verbs.base import VerbContext
from orion.schemas.cortex.schemas import ExecutionPlan, PlanExecutionArgs, PlanExecutionRequest
from orion.schemas.durable_run import DurableRunRequestV1

SKILL = "skills.integration.measure.v1"


class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 30, 15, 4, tzinfo=timezone.utc)


class Bus:
    """cortex-orch's durable front door, with a real receipt or a scripted fault."""

    def __init__(self, mode="accepted"):
        self.codec, self.mode, self.requests = OrionCodec(), mode, []

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec):
        if self.mode == "silent":
            raise TimeoutError("no answer")
        run = DurableRunRequestV1.model_validate(envelope.payload["context"]["metadata"]["durable_run"])
        self.requests.append(run)
        receipt = {"run_id": "another" if self.mode == "wrong_run" else run.run_id, "workflow_kind": run.workflow, "requested_resource": run.admission.resource}
        payload = ({"ok": False, "status": "fail", "error": {"message": "switched off"}} if self.mode == "refused"
                   else {"ok": True, "status": "accepted", "metadata": {"durable_run": receipt}})
        reply = BaseEnvelope(kind="cortex.orch.result", source=ServiceRef(name="orch"), correlation_id=envelope.correlation_id, payload=payload)
        return {"data": self.codec.encode(reply)}


def run(bus, args):
    payload = PlanExecutionRequest(plan=ExecutionPlan(verb_name=SKILL, steps=[]), args=PlanExecutionArgs(request_id="r", extra={"skill_args": args}),
                                   context={"metadata": {}})
    out, effects = asyncio.run(IntegrationMeasureVerb().execute(VerbContext(meta={"bus": bus}), payload))
    assert effects == []
    return out, json.loads(out.final_text)


@pytest.fixture(autouse=True)
def _clock(monkeypatch):
    monkeypatch.setattr(verb_adapters, "datetime", Clock)


def test_it_returns_the_run_id_and_the_default_window_is_the_last_settled_monday():
    bus = Bus()
    out, said = run(bus, {})
    assert out.ok and said["run_id"] == "integration-measure-20261228" and said["window_end"] == "2026-12-28" and said["status"] == "accepted"
    [sent] = bus.requests
    assert sent.workflow == "integration.measure" and sent.brief.window_end.isoformat() == "2026-12-28"


def test_asking_twice_sends_the_same_request():
    bus = Bus()
    for _ in range(2):
        assert run(bus, {"window_end": "2026-12-28"})[1]["run_id"] == "integration-measure-20261228"
    a, b = [{k: v for k, v in r.model_dump(mode="json").items() if k != "requested_at"} for r in bus.requests]
    assert a == b  # the run store takes a repeat only when nothing but requested_at differs


@pytest.mark.parametrize("args,why", [
    ({"window_end": "2026-12-22"}, "scored once"), ({"window_end": "2027-01-04"}, "not over"), ({"window_end": "2026-12-30"}, "a Monday"),
    ({"window_end": "soon"}, "bad_arguments"), ({"workers": 40}, "nothing else"),
])
def test_a_window_it_may_not_measure_is_refused_before_anything_is_sent(args, why):
    bus = Bus()
    out, said = run(bus, args)
    assert not out.ok and said["status"] == "refused" and why in said["reason"] and bus.requests == []


@pytest.mark.parametrize("bus", [None, Bus("silent"), Bus("refused"), Bus("wrong_run")])
def test_no_receipt_for_this_run_is_never_a_success(bus):
    out, said = run(bus, {})
    assert not out.ok and out.status == "unavailable" and said["reason"]


def test_it_is_never_offered_as_a_read_only_probe():
    """An unlisted skill defaults to read_only, and a read-only skill may be tried every day."""
    for registry in (actions_skill_registry, skills_manifest):
        assert registry._family_for_skill(SKILL) == "integration_measure", registry.__name__
        assert registry._risk_for_skill(SKILL) == ("state_change", False, False), registry.__name__


def test_a_monday_whose_last_rows_are_still_arriving_is_refused_and_not_the_default(monkeypatch):
    class Early(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2027, 1, 4, 8, 59, tzinfo=timezone.utc)

    monkeypatch.setattr(verb_adapters, "datetime", Early)
    bus = Bus()
    assert run(bus, {"window_end": "2027-01-04"})[1]["status"] == "refused" and bus.requests == []
    assert run(bus, {})[1]["window_end"] == "2026-12-28"

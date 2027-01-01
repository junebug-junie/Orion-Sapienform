"""The nightly page fold through the real orch, exec and gateway code: it stays on the route it asks for (PR #6132).

Two places could move it to the small model without an error: cortex-exec drops a system-only route it does not
list (orion/llm/routes.py), and with no GPU hold a background llm_lane makes the gateway swap the route for
metacog_background. Each service's own tests pass either way; only the whole path shows it."""
from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SERVICE = Path(__file__).resolve().parents[1]


def _lane():
    name = "lapilli_lane_requests"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, SERVICE / "evals/lane_requests.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def _gateway_request():
    lane = _lane()
    from orion.core.bus.bus_schemas import ServiceRef

    with lane.service("orion-durable-runs") as load:
        fold = load("app.core_page_fold")
        settings = SimpleNamespace(core_page_fold_route="memory_distill", core_page_fold_timeout_sec=600.0,
                                   core_page_fold_max_tokens=3000, cortex_request_channel="c")
        bus = lane.LaneBus("Juniper uses she/her [person_fact:f].")
        asyncio.run(fold.bus_llm_caller(bus, settings, ServiceRef(name="t"))("Write the page."))
    return lane, lane.through_orch(bus.sent)


@pytest.mark.parametrize("lane_option, route", [(None, "memory_distill"), ("background", "metacog_background")])
def test_the_fold_keeps_its_route(lane_option, route, monkeypatch):
    lane, request = _gateway_request()
    assert request["route"] == "memory_distill" and request["options"]["llm_lane"] == "chat"
    if lane_option:   # the control: what the gateway does without llm_lane=chat, so a dead check cannot pass
        request["options"]["llm_lane"] = lane_option
    with lane.service("orion-llm-gateway") as load:
        monkeypatch.setattr(load("app.llm_backend").settings, "llm_lane_routing_enabled", True)   # as live
    got, body = lane.gateway_payload(request)
    assert got == route
    assert body["max_tokens"] == 3000 and body["temperature"] == 0.3
    assert [m["content"] for m in body["messages"]] == ["Write the page."]


def test_the_held_evidence_call_keeps_its_route_and_its_hold():
    lane = _lane()
    from orion.core.bus.bus_schemas import ServiceRef
    from orion.schemas.gpu_pool import GpuLeaseRefV1

    hold = GpuLeaseRefV1(lease_id="run-hold", generation=3, role="agent", holder="durable-runs:memdistill-e")
    bus = lane.LaneBus('{"memories": []}')
    with lane.service("orion-durable-runs") as load:
        runner = load("app.runner").DurableRunner
        me = SimpleNamespace(_bus=bus, _source=lambda: ServiceRef(name="t"),
                             _settings=SimpleNamespace(cortex_request_channel="c"))
        me._cortex_orch_rpc = runner._cortex_orch_rpc.__get__(me, runner)
        asyncio.run(runner._call_frozen_evidence_llm(
            me, "Distill.", brief=SimpleNamespace(timeout_sec=5.0, llm_route="memory_distill", max_tokens=4096),
            run_id="r", correlation_id=lane.CORR, gpu_lease=hold, purpose="memory_episode_distill"))
    request = lane.through_orch(bus.sent)
    assert request["route"] == "memory_distill"
    assert request["options"]["gpu_lease"] == hold.model_dump(mode="json")
    assert lane.gateway_payload(request)[0] == "memory_distill"

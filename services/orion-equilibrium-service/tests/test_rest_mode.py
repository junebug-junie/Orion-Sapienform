"""A host powered down on purpose, replayed through the health service: no "down", no error notes. The same silence with
no rest record still alarms (so these checks can fail)."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import service as service_module
from app.chat_turn_metacog_gate import only_lane_failures
from app.service import EquilibriumService, settings
from orion.rest_mode.state import set_status, status_of
from orion.schemas.rest_mode import RestModeStateV1

NOW = datetime.now(timezone.utc)


def _service(monkeypatch, *, resting: bool, silent_for: timedelta = timedelta(hours=2)) -> EquilibriumService:
    svc = EquilibriumService()
    svc.bus = MagicMock()
    svc.bus.publish = AsyncMock()
    state = RestModeStateV1()
    if resting:
        state = set_status(state, "circe", "resting", now=NOW - silent_for, by="juniper")
    svc.bus.redis.get = AsyncMock(return_value=state.model_dump_json())
    svc.bus.redis.hdel = AsyncMock()
    svc.bus.redis.set = AsyncMock()
    svc.written = []

    async def update(redis, change):
        svc.written.append(change(svc.written[-1] if svc.written else state))
        svc.bus.redis.get.return_value = svc.written[-1].model_dump_json()
        return svc.written[-1]

    monkeypatch.setattr(service_module.rest_store, "update", update)
    svc.expected_services = ["world-model", "recall"]
    for name, node, age in (("world-model", "circe", silent_for), ("atlas-worker-1", "llamacpp-node", silent_for),
                            ("recall", "athena", timedelta(0))):
        svc._state[f"{name}@{node}"] = {"service": name, "node": node, "status": "ok", "last_seen_ts": NOW - age,
                                        "heartbeat_interval_sec": 10.0, "boot_id": "b", "details": {}}
    return svc


def _published(svc, kind):
    return [c.args[1].payload for c in svc.bus.publish.await_args_list if c.args[1].kind == kind]


async def _tick(svc):
    await svc._publish_snapshot()
    snap = _published(svc, "equilibrium.snapshot.v1")[-1]
    return {s["service"]: s["status"] for s in snap["services"]}, snap["distress_score"]


@pytest.mark.asyncio
async def test_planned_rest_reads_resting_and_costs_no_distress(monkeypatch):
    svc = _service(monkeypatch, resting=True)
    statuses, distress = await _tick(svc)
    assert statuses == {"world-model": "resting", "atlas-worker-1": "resting", "recall": "ok"}
    assert distress == 0.0


@pytest.mark.asyncio
async def test_the_same_silence_without_a_rest_record_is_down(monkeypatch):
    svc = _service(monkeypatch, resting=False)
    statuses, distress = await _tick(svc)
    assert statuses["world-model"] == "down" and distress > 0.3


@pytest.mark.asyncio
async def test_transition_goes_ok_to_resting_to_ok_never_down(monkeypatch):
    monkeypatch.setattr(settings, "equilibrium_transition_publish_enable", True)
    svc = _service(monkeypatch, resting=True, silent_for=timedelta(minutes=6))  # marked 6 min ago

    def circe_heard(at):
        for key in ("world-model@circe", "atlas-worker-1@llamacpp-node"):
            svc._state[key]["last_seen_ts"] = at

    for at in (datetime.now(timezone.utc), NOW - timedelta(minutes=5), datetime.now(timezone.utc)):
        circe_heard(at)  # still shutting down, then silent, then back
        await svc._publish_snapshot()
    moves = [(t["from_status"], t["to_status"], t["down_since_ts"])
             for t in _published(svc, "equilibrium.service.transition.v1") if t["service"] == "world-model"]
    assert moves == [("ok", "resting", None), ("resting", "ok", None)]


@pytest.mark.asyncio
async def test_heartbeats_are_folded_into_the_record(monkeypatch):
    svc = _service(monkeypatch, resting=True)
    await svc._refresh_rest()
    assert svc.written[-1].hosts["circe"].quiet_at is not None, "silent two hours: it has stopped"
    svc = _service(monkeypatch, resting=True)
    svc._state["world-model@circe"]["last_seen_ts"] = datetime.now(timezone.utc)
    await svc._refresh_rest()
    assert status_of(svc.written[-1], "circe") == "awake", "still beating after two hours: nobody shut it down"
    assert svc._resting == frozenset()


def _atom(channel):
    return {"semantic_role": "rpc_transport_timeout", "text_value": channel, "summary": "timeout"}


@pytest.mark.asyncio
@pytest.mark.parametrize("resting,channel,fires", [
    (True, "orion:exec:request:LLMGatewayService", False),
    (True, "orion:state:request", True),
    (False, "orion:exec:request:LLMGatewayService", True),
])
async def test_only_timeouts_that_need_the_resting_model_are_dropped(monkeypatch, resting, channel, fires):
    svc = _service(monkeypatch, resting=resting)
    svc._resting = frozenset({"circe"}) if resting else frozenset()
    svc._timeout_owner = None
    svc._publish_metacog_trigger = AsyncMock()
    await svc._handle_rpc_timeout_atom(_atom(channel), {"correlation_id": "c"}, zen=1.0, distress=0.0)
    assert bool(svc._publish_metacog_trigger.await_count) is fires


@pytest.mark.asyncio
@pytest.mark.parametrize("resting,hosts", [(True, {"circe"}), (False, set()), (False, {"hecate"})])
async def test_a_turn_that_timed_out_is_an_error_note_unless_the_chat_host_rests(monkeypatch, resting, hosts):
    svc = _service(monkeypatch, resting=resting)
    svc._resting = frozenset(hosts)
    svc._publish_metacog_trigger = AsyncMock()
    svc._chat_turn_correlator = MagicMock()
    svc._chat_turn_correlator.accumulate = AsyncMock(return_value=(None, None, True, "exec_turn_timeout"))
    await svc._handle_chat_turn_evidence(distress=0.0, zen=1.0, correlation_id="c", timed_out=True)
    assert bool(svc._publish_metacog_trigger.await_count) is not resting


def test_what_the_turn_said_is_never_a_lane_failure():
    assert only_lane_failures(["timeout=exec_turn_timeout", "exit_code=-9"])
    assert not only_lane_failures(["compliance_verdict=failed", "strain_unresolved=true"])
    assert not only_lane_failures([])


@pytest.mark.asyncio
async def test_the_transport_baseline_does_not_learn_from_a_resting_body(monkeypatch):
    svc = _service(monkeypatch, resting=True)
    svc._transport_baseline_gate = MagicMock()
    svc._resting = frozenset({"circe"})
    await svc._handle_rpc_health_snapshot({}, zen=1.0, distress=0.0)
    svc._transport_baseline_gate.process.assert_not_called()

"""Cortex is the kickoff for durable runs (app/durable_runs.py).

A request carrying `context.metadata.durable_run` is dispatched to
`orion:durable:run:request` and answered `accepted` immediately; a request
without it is untouched; a malformed one fails loudly instead of routing
into chat.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from orion.core.bus.bus_schemas import LLMMessage, ServiceRef
from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest
from orion.schemas.durable_run import DURABLE_RUN_REQUEST_CHANNEL, DURABLE_RUN_REQUEST_KIND

from app.durable_runs import dispatch_durable_run, durable_run_request_from, has_durable_run_request


def _req(metadata: dict | None) -> CortexClientRequest:
    return CortexClientRequest(
        mode="brain",
        context=CortexClientContext(
            messages=[LLMMessage(role="user", content="investigate")],
            user_message="investigate",
            session_id="orion_curiosity",
            metadata=metadata or {},
        ),
    )


def _durable_payload() -> dict:
    return {
        "run_id": "abc123def456",
        "workflow": "curiosity.investigate",
        "correlation_id": "7dcc3944-29bb-5d8f-915f-90f4e6968d47",
        "brief": {
            "prompt": "Pick something.",
            "session_id": "orion_curiosity",
            "timeout_sec": 3500.0,
            "graph_configured": True,
            "material": {"approved_total": 40, "approved_by_kind": {"semantic": 40}, "crystallization_count": 12, "relation_total": 300, "relation_count": 6},
        },
    }


def test_plain_requests_are_not_durable_runs() -> None:
    assert has_durable_run_request(_req(None)) is False
    assert has_durable_run_request(_req({"workflow_request": {"workflow_id": "x"}})) is False
    assert durable_run_request_from(_req(None)) is None


def test_a_malformed_kickoff_fails_loudly() -> None:
    with pytest.raises(Exception):
        durable_run_request_from(_req({"durable_run": {"run_id": "x"}}))


def _bus_with_subscriber(count: int = 1) -> AsyncMock:
    """A bus mock whose `.redis.pubsub_numsub(channel)` answers like a real
    Redis client would -- `[(channel, count)]`. A bare `AsyncMock()` used to
    be enough here; adding the subscriber check (below) means the fixture
    has to actually look like the thing being checked, or the mock silently
    validates nothing."""
    bus = AsyncMock()
    bus.redis.pubsub_numsub = AsyncMock(return_value=[(DURABLE_RUN_REQUEST_CHANNEL, count)])
    return bus


def test_dispatch_publishes_the_request_and_replies_accepted() -> None:
    bus = _bus_with_subscriber(1)
    req = _req({"durable_run": _durable_payload()})
    assert has_durable_run_request(req)
    result = asyncio.run(dispatch_durable_run(bus=bus, source=ServiceRef(name="orion-cortex-orch"), req=req, correlation_id="corr-1"))
    bus.publish.assert_awaited_once()
    channel, envelope = bus.publish.await_args.args
    assert channel == DURABLE_RUN_REQUEST_CHANNEL
    assert envelope.kind == DURABLE_RUN_REQUEST_KIND
    assert envelope.payload["run_id"] == "abc123def456"
    assert str(envelope.correlation_id) == "7dcc3944-29bb-5d8f-915f-90f4e6968d47"
    assert result.ok is True and result.status == "accepted"
    assert result.verb == "durable:curiosity.investigate"
    assert result.metadata["durable_run"]["status"] == "dispatched"


def test_dispatch_failure_is_a_failed_result_not_an_exception() -> None:
    bus = _bus_with_subscriber(1)
    bus.publish.side_effect = RuntimeError("bus down")
    result = asyncio.run(dispatch_durable_run(bus=bus, source=ServiceRef(name="orion-cortex-orch"), req=_req({"durable_run": _durable_payload()}), correlation_id="corr-1"))
    assert result.ok is False and result.status == "fail"
    assert result.metadata["durable_run"]["status"] == "dispatch_failed"


def test_a_publish_with_no_subscriber_is_a_failed_result_not_accepted() -> None:
    """A successful publish is not proof the run started: Redis drops a
    message with no subscriber, silently. Confirmed as a real gap 2026-09-07
    -- this used to report status="accepted" for a run that had just
    vanished."""
    bus = _bus_with_subscriber(0)
    result = asyncio.run(dispatch_durable_run(bus=bus, source=ServiceRef(name="orion-cortex-orch"), req=_req({"durable_run": _durable_payload()}), correlation_id="corr-1"))
    bus.publish.assert_awaited_once()
    assert result.ok is False and result.status == "fail"
    assert result.metadata["durable_run"]["status"] == "no_subscriber"


def test_a_subscriber_check_that_errors_fails_open_to_accepted() -> None:
    """The check itself is diagnostic, not load-bearing -- if it cannot run
    (a Redis client shape this script doesn't recognize, a transient error),
    a real dispatch must not be turned into a false "fail"."""
    bus = _bus_with_subscriber(1)
    bus.redis.pubsub_numsub.side_effect = RuntimeError("NUMSUB not supported")
    result = asyncio.run(dispatch_durable_run(bus=bus, source=ServiceRef(name="orion-cortex-orch"), req=_req({"durable_run": _durable_payload()}), correlation_id="corr-1"))
    assert result.ok is True and result.status == "accepted"


def _admission_bus(payload=None, kind="durable.run.receipt.v1"):
    from orion.core.bus.codec import OrionCodec
    from orion.core.bus.bus_schemas import BaseEnvelope
    bus = _bus_with_subscriber()
    bus.codec = OrionCodec()
    receipt = payload or {
        "run_id": "abc123def456", "status": "waiting_resource",
        "workflow_kind": "curiosity.investigate", "requested_resource": "llm.route.agent",
    }
    bus.rpc_request.return_value = {"data": bus.codec.encode(BaseEnvelope(
        kind=kind, source=ServiceRef(name="orion-durable-runs"), payload=receipt,
    ))}
    return bus


def test_admission_accepts_only_a_persisted_matching_receipt():
    payload = {**_durable_payload(), "admission": {}}
    bus = _admission_bus()
    result = asyncio.run(dispatch_durable_run(
        bus=bus, source=ServiceRef(name="orion-cortex-orch"), req=_req({"durable_run": payload}),
        correlation_id="corr-1", admission_enabled=True, receipt_timeout_sec=3,
    ))
    assert result.ok and result.status == "accepted"
    assert result.metadata["durable_run"]["status"] == "waiting_resource"
    assert result.metadata["durable_run"]["requested_resource"] == "llm.route.agent"
    assert bus.rpc_request.await_args.kwargs["timeout_sec"] == 3
    bus.publish.assert_not_awaited()


def test_admission_forward_leaves_unset_fields_off_the_wire():
    """An ordinary run's brief must reach durable-runs with no `urgent` key (nor any other
    None field): an older runner's `extra="forbid"` brief would reject `"urgent": null`."""
    from orion.schemas.durable_run import DurableRunRequestV1

    bus = _admission_bus()
    asyncio.run(dispatch_durable_run(
        bus=bus, source=ServiceRef(name="orion-cortex-orch"),
        req=_req({"durable_run": {**_durable_payload(), "admission": {}}}),
        correlation_id="corr-1", admission_enabled=True,
    ))
    forwarded = bus.rpc_request.await_args.args[1].payload
    assert "urgent" not in forwarded["brief"]
    assert "fcc_model_label" not in forwarded["brief"] and "deadline_at" not in forwarded["admission"]
    # Still the same request once re-validated (no required field went missing).
    assert DurableRunRequestV1.model_validate(forwarded).brief.urgent is None


def test_admission_forward_keeps_an_urgent_seed():
    seed = {"incident_id": "a1" * 16, "question": "why hot?", "trigger": "manual",
            "requested_at": "2026-09-28T20:00:00+00:00", "evidence": {"reading": None}}
    payload = {**_durable_payload(), "admission": {"priority": "urgent"}}
    payload["brief"] = {**payload["brief"], "urgent": seed}
    bus = _admission_bus()
    asyncio.run(dispatch_durable_run(
        bus=bus, source=ServiceRef(name="orion-cortex-orch"), req=_req({"durable_run": payload}),
        correlation_id="corr-1", admission_enabled=True,
    ))
    forwarded = bus.rpc_request.await_args.args[1].payload
    assert forwarded["brief"]["urgent"]["incident_id"] == "a1" * 16
    assert forwarded["brief"]["urgent"]["evidence"] == {"reading": None}  # dict values are kept
    assert forwarded["admission"]["priority"] == "urgent"


@pytest.mark.parametrize("case", ["timeout", "wrong_kind", "wrong_run", "disabled"])
def test_uncertain_admission_never_falls_back_to_pubsub(case):
    bus = _admission_bus(kind="unrelated" if case == "wrong_kind" else "durable.run.receipt.v1")
    if case == "timeout":
        bus.rpc_request.side_effect = TimeoutError("receipt missing")
    if case == "wrong_run":
        bus = _admission_bus({"run_id": "another-run", "status": "queued",
                              "workflow_kind": "curiosity.investigate", "requested_resource": "llm.route.agent"})
    result = asyncio.run(dispatch_durable_run(
        bus=bus, source=ServiceRef(name="orion-cortex-orch"),
        req=_req({"durable_run": {**_durable_payload(), "admission": {}}}),
        correlation_id="corr-1", admission_enabled=case != "disabled",
    ))
    assert not result.ok and result.error["type"] == "AdmissionUnconfirmed"
    bus.publish.assert_not_awaited()


def test_durable_kickoff_in_main_uses_get_settings_not_bare_settings() -> None:
    """Regression: live 2026-09-15 orch NameError'd every curiosity durable
    kickoff because main.py used bare ``settings.durable_admission_enabled``.
    """
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "app" / "main.py"
    text = src.read_text(encoding="utf-8")
    assert "settings.durable_admission_enabled" not in text
    assert "settings.durable_receipt_timeout_sec" not in text
    assert "get_settings()" in text
    assert "durable_admission_enabled" in text


def test_admission_forwards_a_dream_carry_run_from_orion_dream():
    """dream.carry (orion-dream, end of a sleep) goes through the same ingress: no allowlist,
    the brief (sleep digest included) survives the forward, and the receipt is checked."""
    from orion.schemas.durable_run import DurableRunRequestV1

    payload = {
        "run_id": "dream-carry-0123456789abcdef", "workflow": "dream.carry",
        "correlation_id": "7dcc3944-29bb-5d8f-915f-90f4e6968d47",
        "brief": {"trigger_id": "sleep:dc-abc", "sleep": {
            "cycle_id": "dc-abc", "started_at": "2026-10-09T06:33:00+00:00", "pressure": 13.26,
            "threshold": 3.0, "overdue": False, "material": ["metacog: a thing"]}},
        "admission": {"resource": "llm.route.metacog_background", "preferred_lane": "metacog_background",
                      "priority": "background", "deadline_at": "2026-10-09T10:33:00+00:00"},
    }
    bus = _admission_bus({"run_id": payload["run_id"], "status": "waiting_resource",
                          "workflow_kind": "dream.carry", "requested_resource": "llm.route.metacog_background"})
    result = asyncio.run(dispatch_durable_run(
        bus=bus, source=ServiceRef(name="orion-cortex-orch"), req=_req({"durable_run": payload}),
        correlation_id="corr-1", admission_enabled=True,
    ))
    assert result.ok and result.status == "accepted" and result.verb == "durable:dream.carry"
    assert result.metadata["durable_run"]["workflow"] == "dream.carry"
    forwarded = DurableRunRequestV1.model_validate(bus.rpc_request.await_args.args[1].payload)
    assert forwarded.brief.sleep.material == ["metacog: a thing"]


def test_admission_forwards_a_chat_orion_turn_run():
    """chat.orion_turn (Hub durable chat turn) rides the same cortex admission seam."""
    from orion.schemas.chat_turn_run import CHAT_ORION_TURN_WORKFLOW, chat_turn_run_id
    from orion.schemas.durable_run import DurableRunRequestV1

    chat_corr = "7dcc3944-29bb-5d8f-915f-90f4e6968d47"
    run_id = chat_turn_run_id(chat_corr)
    payload = {
        "run_id": run_id,
        "workflow": CHAT_ORION_TURN_WORKFLOW,
        "correlation_id": chat_corr,
        "brief": {
            "chat": CHAT_ORION_TURN_WORKFLOW,
            "chat_correlation_id": chat_corr,
            "session_id": "sess-1",
            "message": "How are you holding up?",
            "sent_at": "2026-12-22T11:00:00Z",
            "mode": "orion",
            "timeout_sec": 900.0,
        },
        "admission": {
            "resource": "llm.route.chat",
            "preferred_lane": "chat",
            "priority": "interactive",
            "lease_scope": "call",
            "deadline_at": "2026-12-22T12:00:00Z",
        },
    }
    bus = _admission_bus(
        {
            "run_id": run_id,
            "status": "waiting_resource",
            "workflow_kind": CHAT_ORION_TURN_WORKFLOW,
            "requested_resource": "llm.route.chat",
        }
    )
    result = asyncio.run(
        dispatch_durable_run(
            bus=bus,
            source=ServiceRef(name="orion-cortex-orch"),
            req=_req({"durable_run": payload}),
            correlation_id=chat_corr,
            admission_enabled=True,
        )
    )
    assert result.ok and result.status == "accepted" and result.verb == f"durable:{CHAT_ORION_TURN_WORKFLOW}"
    assert result.metadata["durable_run"]["workflow"] == CHAT_ORION_TURN_WORKFLOW
    forwarded = DurableRunRequestV1.model_validate(bus.rpc_request.await_args.args[1].payload)
    assert forwarded.brief.chat_correlation_id == chat_corr
    assert forwarded.admission.priority == "interactive" and forwarded.admission.lease_scope == "call"


def _letter_fix_payload() -> dict:
    return {
        "run_id": "intention-0123456789abcdef", "workflow": "intention.carry",
        "correlation_id": "7dcc3944-29bb-5d8f-915f-90f4e6968d47",
        "brief": {"intention": "intention.carry", "concern_id": "0123456789abcdef", "source": "letter_chore",
                  "prime_act_id": "act_1", "prompt": "prime_concern:0123456789abcdef", "route": "letter_chore_pr",
                  "route_target": "2026-12-21", "horizon_at": "2026-12-23T18:00:00Z", "timeout_sec": 7200.0},
        "admission": {"resource": "llm.route.agent", "preferred_lane": "agent", "priority": "background",
                      "deadline_at": "2026-12-23T18:00:00Z"},
    }


def test_admission_forwards_a_fix_from_a_daily_letter():
    from orion.schemas.durable_run import DurableRunRequestV1

    payload = _letter_fix_payload()
    bus = _admission_bus({"run_id": payload["run_id"], "status": "waiting_resource", "workflow_kind": "intention.carry",
                          "requested_resource": "llm.route.agent"})
    result = asyncio.run(dispatch_durable_run(
        bus=bus, source=ServiceRef(name="orion-cortex-orch"), req=_req({"durable_run": payload}), correlation_id="corr-1",
        admission_enabled=True))
    assert result.ok and result.status == "accepted" and result.verb == "durable:intention.carry"
    forwarded = DurableRunRequestV1.model_validate(bus.rpc_request.await_args.args[1].payload)
    assert forwarded.brief.source == "letter_chore" and forwarded.admission.priority == "background"


def test_disabled_admission_says_the_words_hub_reads():
    """Hub tells "switched off" from "no answer" by this sentence (services/orion-hub/scripts/cortex_kickoff.py)."""
    from pathlib import Path

    result = asyncio.run(dispatch_durable_run(
        bus=_admission_bus({}), source=ServiceRef(name="orion-cortex-orch"), req=_req({"durable_run": _letter_fix_payload()}),
        correlation_id="corr-1", admission_enabled=False))
    said = result.error["message"]
    hub = Path(__file__).resolve().parents[2] / "orion-hub" / "scripts" / "cortex_kickoff.py"
    assert f'ADMISSION_DISABLED = "{said}"' in hub.read_text(encoding="utf-8")


def test_admission_is_on_without_an_env_file(monkeypatch):
    from pathlib import Path

    from app.settings import Settings

    monkeypatch.delenv("CORTEX_DURABLE_ADMISSION_ENABLED", raising=False)
    assert Settings.model_fields["durable_admission_enabled"].default is True
    compose = Path(__file__).resolve().parents[1] / "docker-compose.yml"
    assert "${CORTEX_DURABLE_ADMISSION_ENABLED:-true}" in compose.read_text(encoding="utf-8")

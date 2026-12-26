from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from orion.core.schemas.drives import ArtifactProvenance
from orion.schemas.field_goal import FieldGoalProvenanceV1


def _sample_field_goal(
    *,
    artifact_id: str = "goal-1",
    correlation_id: str = "c-1",
    priority: float = 0.5,
    proposal_status: str = "proposed",
    field_target_id: str = "node:substrate.biometrics",
) -> FieldGoalProvenanceV1:
    return FieldGoalProvenanceV1(
        artifact_id=artifact_id,
        subject="attention",
        model_layer="field_attention",
        entity_id=field_target_id,
        kind="memory.field_goals.proposed.v1",
        correlation_id=correlation_id,
        provenance=ArtifactProvenance(intake_channel="internal.attention_runtime"),
        field_target_id=field_target_id,
        target_kind="node",
        salience_score=priority,
        source_field_tick_id="tick-1",
        source_attention_frame_id="frame-1",
        priority=priority,
        proposal_status=proposal_status,
    )


@pytest.mark.asyncio
async def test_handle_bus_message_valid_envelope_sets_active_goal(monkeypatch) -> None:
    from app.goal_context_listener import _handle_bus_message
    from app.settings import Settings
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    goal = _sample_field_goal(correlation_id="corr-bus")
    corr = str(uuid4())
    envelope = BaseEnvelope(
        kind="memory.field_goals.proposed.v1",
        source=ServiceRef(name="orion-attention-runtime"),
        correlation_id=corr,
        payload=goal.model_copy(update={"correlation_id": corr}).model_dump(mode="json"),
    )
    bus = MagicMock()
    bus.codec.decode.return_value = MagicMock(ok=True, envelope=envelope, error=None)

    seen: list[FieldGoalProvenanceV1] = []
    monkeypatch.setattr(
        "orion.substrate.attention.goal_context.set_active_goal",
        lambda g: seen.append(g),
    )

    await _handle_bus_message(
        bus,
        {"data": b"ignored"},
        settings=Settings(POSTGRES_URI="postgresql://orion:orion@localhost:5432/orion"),
    )

    assert len(seen) == 1
    assert seen[0].correlation_id == corr
    assert seen[0].field_target_id == "node:substrate.biometrics"


@pytest.mark.asyncio
async def test_handle_bus_message_decode_failure_is_noop(monkeypatch) -> None:
    from app.goal_context_listener import _handle_bus_message
    from app.settings import Settings

    bus = MagicMock()
    bus.codec.decode.return_value = MagicMock(ok=False, envelope=None, error="bad payload")

    called = []
    monkeypatch.setattr(
        "orion.substrate.attention.goal_context.set_active_goal",
        lambda g: called.append(g),
    )

    await _handle_bus_message(
        bus,
        {"data": b"ignored"},
        settings=Settings(POSTGRES_URI="postgresql://orion:orion@localhost:5432/orion"),
    )

    assert called == []


@pytest.mark.asyncio
async def test_handle_bus_message_wrong_kind_is_noop(monkeypatch, caplog) -> None:
    import logging

    from app.goal_context_listener import _handle_bus_message
    from app.settings import Settings
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    goal = _sample_field_goal()
    envelope = BaseEnvelope(
        kind="some.other.kind.v1",
        source=ServiceRef(name="orion-attention-runtime"),
        correlation_id=str(uuid4()),
        payload=goal.model_dump(mode="json"),
    )
    bus = MagicMock()
    bus.codec.decode.return_value = MagicMock(ok=True, envelope=envelope, error=None)

    called = []
    monkeypatch.setattr(
        "orion.substrate.attention.goal_context.set_active_goal",
        lambda g: called.append(g),
    )

    caplog.set_level(logging.WARNING, logger="orion.substrate.runtime.goal_context_listener")
    await _handle_bus_message(
        bus,
        {"data": b"ignored"},
        settings=Settings(POSTGRES_URI="postgresql://orion:orion@localhost:5432/orion"),
    )

    assert called == []
    assert "unsupported kind" in caplog.text


@pytest.mark.asyncio
async def test_handle_bus_message_malformed_payload_is_noop(monkeypatch) -> None:
    from app.goal_context_listener import _handle_bus_message
    from app.settings import Settings
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    envelope = BaseEnvelope(
        kind="memory.field_goals.proposed.v1",
        source=ServiceRef(name="orion-attention-runtime"),
        correlation_id=str(uuid4()),
        payload={"not": "a valid field goal"},
    )
    bus = MagicMock()
    bus.codec.decode.return_value = MagicMock(ok=True, envelope=envelope, error=None)

    called = []
    monkeypatch.setattr(
        "orion.substrate.attention.goal_context.set_active_goal",
        lambda g: called.append(g),
    )

    await _handle_bus_message(
        bus,
        {"data": b"ignored"},
        settings=Settings(POSTGRES_URI="postgresql://orion:orion@localhost:5432/orion"),
    )

    assert called == []


@pytest.mark.asyncio
async def test_handle_bus_message_logs_held_priority_after_the_discount(caplog) -> None:
    import logging

    from app.goal_context_listener import _handle_bus_message
    from app.settings import Settings
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
    from orion.substrate.attention.goal_context import clear_active_goal, get_active_goal

    clear_active_goal()
    goal = _sample_field_goal(priority=0.9).model_copy(update={"failure_discount": 0.5})
    envelope = BaseEnvelope(
        kind="memory.field_goals.proposed.v1",
        source=ServiceRef(name="orion-attention-runtime"),
        correlation_id=str(uuid4()),
        payload=goal.model_dump(mode="json"),
    )
    bus = MagicMock()
    bus.codec.decode.return_value = MagicMock(ok=True, envelope=envelope, error=None)

    caplog.set_level(logging.INFO, logger="orion.substrate.runtime.goal_context_listener")
    settings = Settings(POSTGRES_URI="postgresql://orion:orion@localhost:5432/orion")
    await _handle_bus_message(bus, {"data": b"ignored"}, settings=settings)

    held = get_active_goal()
    assert held is not None
    assert held.priority == pytest.approx(0.45)
    assert "goal_context updated" in caplog.text
    assert "priority=0.900" in caplog.text
    assert "goal_context held" in caplog.text
    assert "announcement_priority=0.900" in caplog.text
    assert "held_priority=0.450" in caplog.text
    assert "failure_discount=0.5" in caplog.text
    assert f"held_artifact_id={goal.artifact_id} " in caplog.text
    assert "discount_held_s=None" in caplog.text

    # A held (stale) discount read is visible on the line.
    caplog.clear()
    stale = goal.model_copy(update={"failure_discount_held_s": 3600.0})
    bus.codec.decode.return_value.envelope = envelope.model_copy(update={"payload": stale.model_dump(mode="json")})
    await _handle_bus_message(bus, {"data": b"ignored"}, settings=settings)
    assert "discount_held_s=3600.0" in caplog.text

    # An announcement that is not adopted: the line names the older goal still held.
    caplog.clear()
    other = _sample_field_goal(priority=0.3).model_copy(
        update={"artifact_id": "artifact-other", "proposal_status": "completed"}
    )
    bus.codec.decode.return_value.envelope = envelope.model_copy(update={"payload": other.model_dump(mode="json")})
    await _handle_bus_message(bus, {"data": b"ignored"}, settings=settings)
    assert "goal_context held artifact_id=artifact-other " in caplog.text
    assert f"held_artifact_id={goal.artifact_id} held_priority=0.450" in caplog.text
    clear_active_goal()


@pytest.mark.asyncio
async def test_run_goal_context_listener_returns_when_bus_disabled() -> None:
    from app.goal_context_listener import run_goal_context_listener
    from app.settings import Settings

    settings = Settings(
        POSTGRES_URI="postgresql://orion:orion@localhost:5432/orion",
        ORION_BUS_ENABLED=False,
    )
    bus = MagicMock()

    await run_goal_context_listener(bus, settings=settings)

    bus.subscribe.assert_not_called()

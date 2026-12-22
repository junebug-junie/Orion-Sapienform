"""Car-session hold beside the turn-toward winner.

Spec: docs/superpowers/specs/2026-12-11-body-car-phase7-attention-spike.md
acceptance checks 1-4 and 6.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from pydantic import BaseModel

from orion.schemas.attention_frame import AttentionBroadcastProjectionV1, AttentionFrameV1
from orion.schemas.physical_body import (
    PhysicalBodyLeafV1,
    PhysicalBodyOrionSessionV1,
    PhysicalBodyStateV1,
)
from orion.substrate.attention.scoring import open_loop_id
from orion.substrate.world_body_hold import (
    HOLD_BLIP_MAX_AGE_S,
    WorldBodyHold,
    apply_world_body_hold,
    broadcast_row,
    resolve_world_body_hold,
)

NOW = datetime(2026, 12, 12, 3, 40, tzinfo=timezone.utc)
LEASE = "lease-arm-1"


def _leaf(availability: str = "not_fitted") -> PhysicalBodyLeafV1:
    return PhysicalBodyLeafV1(
        availability=availability,  # type: ignore[arg-type]
        observed_at=NOW if availability == "observed" else None,
        source="test",
        reason=None if availability == "observed" else availability,
    )


def _session(status: str) -> PhysicalBodyOrionSessionV1:
    return PhysicalBodyOrionSessionV1(
        lease_id=LEASE,
        who="juniper",
        status=status,  # type: ignore[arg-type]
        armed_at=NOW,
        live_at=NOW if status == "live" else None,
        expires_at=NOW + timedelta(minutes=30),
        moves_max=3,
        ended_reason="rc_takeover" if status == "ended" else None,
    )


def _state(*, status: str | None, observed_at: datetime) -> PhysicalBodyStateV1:
    return PhysicalBodyStateV1(
        event_id="evt-1",
        observed_at=observed_at,
        control_mode="SAFE_IDLE",
        command_owner="none",
        pi=_leaf("observed"),
        uno=_leaf("observed"),
        serial=_leaf("observed"),
        motor_driver=_leaf("observed"),
        battery=_leaf(),
        e_stop=_leaf(),
        orion_session=None if status is None else _session(status),
    )


def _previous() -> WorldBodyHold:
    return WorldBodyHold(
        held_open_loop_id=open_loop_id(f"world:body {LEASE}"),
        held_node_ids=("world:body", LEASE),
        held_since=NOW - timedelta(seconds=10),
    )


def test_fresh_live_session_sets_the_hold_and_leaves_the_winner() -> None:
    state = _state(status="live", observed_at=NOW)
    hold = resolve_world_body_hold(
        previous=WorldBodyHold(), state=state, now=NOW, last_received_at=NOW,
    )
    assert hold.held_open_loop_id == open_loop_id(f"world:body {LEASE}")
    assert hold.held_node_ids == ("world:body", LEASE)
    assert hold.held_since == NOW
    frame = AttentionFrameV1(open_loops=[])
    projection = AttentionBroadcastProjectionV1(
        frame=frame,
        selected_open_loop_id="open-loop-chat",
        selected_action_type="reply",
        attended_node_ids=["world:chat"],
        generated_at=NOW,
    )
    apply_world_body_hold(projection, hold)
    assert projection.selected_open_loop_id == "open-loop-chat"
    assert projection.attended_node_ids == ["world:chat"]
    assert frame.open_loops == []
    assert hold.held_open_loop_id not in [loop.id for loop in frame.open_loops]


def test_fresh_not_live_clears_a_previous_hold() -> None:
    previous = _previous()
    for status in ("pending_rc_proof", "ended", None):
        state = _state(status=status, observed_at=NOW)
        hold = resolve_world_body_hold(
            previous=previous, state=state, now=NOW, last_received_at=NOW,
        )
        assert hold.is_set is False, status


def test_stale_read_keeps_the_hold_only_inside_sixty_seconds() -> None:
    previous = _previous()
    stale = _state(status="live", observed_at=NOW - timedelta(seconds=30))
    kept = resolve_world_body_hold(
        previous=previous,
        state=stale,
        now=NOW,
        last_received_at=NOW - timedelta(seconds=30),
    )
    assert kept == previous
    old = WorldBodyHold(
        held_open_loop_id=previous.held_open_loop_id,
        held_node_ids=previous.held_node_ids,
        held_since=NOW - timedelta(seconds=HOLD_BLIP_MAX_AGE_S + 1),
    )
    cleared = resolve_world_body_hold(
        previous=old, state=None, now=NOW, last_received_at=None,
    )
    assert cleared.is_set is False
    edge = WorldBodyHold(
        held_open_loop_id=previous.held_open_loop_id,
        held_node_ids=previous.held_node_ids,
        held_since=NOW - timedelta(seconds=HOLD_BLIP_MAX_AGE_S),
    )
    still = resolve_world_body_hold(
        previous=edge, state=None, now=NOW, last_received_at=None,
    )
    assert still == edge


def test_flag_off_omits_hold_keys_and_old_rows_still_load() -> None:
    frame = AttentionFrameV1()
    projection = AttentionBroadcastProjectionV1(
        frame=frame,
        held_open_loop_id="open-loop-body",
        held_node_ids=["world:body", LEASE],
        held_since=NOW,
        generated_at=NOW,
    )
    hidden = broadcast_row(projection, include_hold=False)
    assert "held_open_loop_id" not in hidden
    assert "held_node_ids" not in hidden
    assert "held_since" not in hidden
    shown = broadcast_row(
        AttentionBroadcastProjectionV1(frame=frame, generated_at=NOW),
        include_hold=True,
    )
    assert shown["held_open_loop_id"] is None
    assert shown["held_node_ids"] == []
    assert shown["held_since"] is None
    loaded = AttentionBroadcastProjectionV1.model_validate(
        {"frame": frame.model_dump(mode="json"), "generated_at": NOW.isoformat()}
    )
    assert loaded.held_open_loop_id is None
    assert loaded.held_node_ids == []
    dumped = loaded.model_dump(mode="json")
    assert "held_open_loop_id" not in dumped
    assert "held_node_ids" not in dumped
    assert "held_since" not in dumped

    class _Wrap(BaseModel):
        broadcast: AttentionBroadcastProjectionV1

    nested = _Wrap(broadcast=loaded).model_dump(mode="json")["broadcast"]
    assert "held_open_loop_id" not in nested
    explicit = AttentionBroadcastProjectionV1(
        frame=frame,
        generated_at=NOW,
        held_open_loop_id=None,
        held_node_ids=[],
        held_since=None,
    )
    shown_nulls = explicit.model_dump(mode="json")
    assert shown_nulls["held_open_loop_id"] is None
    assert shown_nulls["held_node_ids"] == []
    assert shown_nulls["held_since"] is None

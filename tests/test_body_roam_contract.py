"""The free roam contract: shapes resolve, channels are cataloged, and the
rules the three builds lean on hold (spec 2026-12-25-body-car-free-roam-and-operator-panel-spec.md)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from orion.schemas import physical_body_roam as m
from orion.schemas.registry import SCHEMA_REGISTRY, resolve

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)

CHANNELS = {
    "orion:physical_body:operator_request": ("PhysicalBodyOperatorRequestV1", ["orion-hub"]),
    "orion:physical_body:operator_reply": ("PhysicalBodyOperatorReplyV1", ["orion-body-runtime"]),
    "orion:physical_body:roam:request": (
        "PhysicalBodyRoamRequestV1",
        ["orion-cortex-exec", "orion-hub", "orion-body-roam"],
    ),
    "orion:physical_body:roam:status": ("PhysicalBodyRoamStatusV1", ["orion-body-runtime"]),
    "orion:physical_body:roam:segment": ("PhysicalBodyRoamSegmentV1", ["orion-body-runtime"]),
    "orion:body_roam:decision": ("BodyRoamDecisionV1", ["orion-body-roam"]),
    "orion:body_place:request": ("BodyPlaceRequestV1", ["orion-cortex-exec"]),
    "orion:body_place:reply": ("BodyPlaceReplyV1", ["orion-body-roam"]),
}


def _catalog() -> dict[str, dict]:
    doc = yaml.safe_load((ROOT / "orion" / "bus" / "channels.yaml").read_text(encoding="utf-8"))
    return {e["name"]: e for e in doc["channels"]}


@pytest.mark.parametrize("channel", sorted(CHANNELS))
def test_channel_is_cataloged_and_its_shape_resolves(channel: str) -> None:
    schema_id, producers = CHANNELS[channel]
    entry = _catalog()[channel]
    assert entry["schema_id"] == schema_id
    assert entry["producer_services"] == producers
    assert "*" not in entry["consumer_services"]
    model = resolve(schema_id)  # the registry services use
    assert SCHEMA_REGISTRY[schema_id].model is model
    assert SCHEMA_REGISTRY[schema_id].kind == entry["message_kind"]


def _steer(**over) -> dict:
    base = dict(
        request_id="r1", correlation_id="c1", op="steer", chooser="planner",
        source_controller="orion-body-roam", roam_id="roam-1", bias=0.3, pace="cruise", steer_ttl_s=5,
    )
    base.update(over)
    return base


def test_no_message_from_a_model_can_carry_a_speed() -> None:
    # A steer is a lean and a pace word. A speed field is refused, not ignored.
    m.PhysicalBodyRoamRequestV1(**_steer())
    for field in ("left", "right", "speed", "left_speed"):
        with pytest.raises(ValidationError):
            m.PhysicalBodyRoamRequestV1(**_steer(**{field: 200}))
    with pytest.raises(ValidationError):
        m.PhysicalBodyRoamRequestV1(**_steer(pace="flat_out"))


def test_the_planner_may_only_steer_and_only_the_planner_steers() -> None:
    with pytest.raises(ValidationError):
        m.PhysicalBodyRoamRequestV1(
            request_id="r", correlation_id="c", op="start", chooser="planner",
            source_controller="orion-body-roam", lease_id="window:juniper:1", intent="explore", why="x",
        )
    with pytest.raises(ValidationError):
        m.PhysicalBodyRoamRequestV1(**_steer(chooser="orion", source_controller="orion-cortex-exec"))


def test_each_chooser_has_one_door() -> None:
    ok = dict(request_id="r", correlation_id="c", op="start", lease_id="window:juniper:1", intent="explore", why="x")
    m.PhysicalBodyRoamRequestV1(chooser="orion", source_controller="orion-cortex-exec", **ok)
    m.PhysicalBodyRoamRequestV1(chooser="juniper", source_controller="orion-hub", **ok)
    with pytest.raises(ValidationError):
        m.PhysicalBodyRoamRequestV1(chooser="orion", source_controller="orion-hub", **ok)
    with pytest.raises(ValidationError):  # a start with no words for what it is for
        m.PhysicalBodyRoamRequestV1(chooser="orion", source_controller="orion-cortex-exec", **{**ok, "intent": " "})


def test_only_a_jog_names_raw_speeds_and_it_is_bounded() -> None:
    jog = m.PhysicalBodyOperatorRequestV1(request_id="j", op="jog", left=180, right=180, duration_ms=800)
    assert jog.source_controller == "orion-hub"
    with pytest.raises(ValidationError):
        m.PhysicalBodyOperatorRequestV1(request_id="j", op="jog", left=300, right=0, duration_ms=800)
    with pytest.raises(ValidationError):
        m.PhysicalBodyOperatorRequestV1(request_id="j", op="jog", left=100, right=100)
    with pytest.raises(ValidationError):
        m.PhysicalBodyOperatorRequestV1(request_id="w", op="open_window")
    with pytest.raises(ValidationError):
        m.PhysicalBodyOperatorRequestV1(request_id="l", op="label", action_id="a", label="it went fine")


def test_a_refusal_always_says_why() -> None:
    with pytest.raises(ValidationError):
        m.PhysicalBodyOperatorReplyV1(request_id="r", op="jog", ok=False)
    with pytest.raises(ValidationError):
        m.PhysicalBodyRoamStatusV1(event_id="e", observed_at=NOW, phase="idle", request_id="r", accepted=False)
    with pytest.raises(ValidationError):
        m.PhysicalBodyRoamStatusV1(event_id="e", observed_at=NOW, phase="ended")


def test_status_free_floor_is_nine_sectors_or_absent() -> None:
    m.PhysicalBodyRoamStatusV1(event_id="e", observed_at=NOW, phase="cruising", free=[0.5] * 9, left=150, right=150)
    assert m.PhysicalBodyRoamStatusV1(event_id="e", observed_at=NOW, phase="holding").free is None
    with pytest.raises(ValidationError):
        m.PhysicalBodyRoamStatusV1(event_id="e", observed_at=NOW, phase="cruising", free=[0.5] * 3)
    with pytest.raises(ValidationError):
        m.PhysicalBodyRoamStatusV1(event_id="e", observed_at=NOW, phase="cruising", free=[1.5] * 9)


def _segment(**over) -> dict:
    base = dict(
        segment_id="seg-1", roam_id="roam-1", lease_id="window:juniper:1", seq_no=0, started_by="orion",
        intent="explore", correlation_id="c1", started_at=NOW, ended_at=NOW + timedelta(seconds=20),
        speed_ceiling=180, trace=[[0, 150, 150, 80, 12, 0], [250, 150, 120, 60, 9, 1]],
        events=[[250, "avoid", "left"]], driven_share=1.0, shift_px_total=2.1,
    )
    base.update(over)
    return base


def test_segment_rows_have_a_fixed_shape_and_a_cap() -> None:
    m.PhysicalBodyRoamSegmentV1(**_segment())
    with pytest.raises(ValidationError):
        m.PhysicalBodyRoamSegmentV1(**_segment(trace=[[0, 150, 150]]))
    with pytest.raises(ValidationError):
        m.PhysicalBodyRoamSegmentV1(**_segment(trace=[[0, 1, 1, 1, 1, 0]] * (m.ROAM_TRACE_MAX_SAMPLES + 1)))
    with pytest.raises(ValidationError):
        m.PhysicalBodyRoamSegmentV1(**_segment(ended_at=NOW - timedelta(seconds=1)))
    with pytest.raises(ValidationError):
        m.PhysicalBodyRoamSegmentV1(**_segment(roam_ended_reason="got_bored"))


def test_sensor_rows_have_a_fixed_shape_and_a_cap() -> None:
    row = [0, 42, 610, 598, None, 12, -30, 1004, 1, -2, 35, 700]
    assert len(row) == len(m.ROAM_SENSE_COLUMNS)
    assert m.PhysicalBodyRoamSegmentV1(**_segment()).sense_trace == [], "older firmware sends none"
    m.PhysicalBodyRoamSegmentV1(**_segment(sense_trace=[row] * m.ROAM_SENSE_TRACE_MAX_ROWS))
    for bad in ([row] * (m.ROAM_SENSE_TRACE_MAX_ROWS + 1), [row[:-1]], [[None, *row[1:]]]):
        with pytest.raises(ValidationError):
            m.PhysicalBodyRoamSegmentV1(**_segment(sense_trace=bad))


def _decision(**over) -> dict:
    base = dict(
        decision_id="d1", roam_id="roam-1", correlation_id="c1", intent="explore",
        options=[{"option_id": "left", "summary": "a doorway"}, {"option_id": "ahead", "summary": "a wall"}],
        chosen_by="kev", chosen="left", bias=-0.6, pace="cruise", outcome="chose",
    )
    base.update(over)
    return base


def test_the_planner_cannot_store_a_choice_nobody_made() -> None:
    m.BodyRoamDecisionV1(**_decision())
    m.BodyRoamDecisionV1(**_decision(chosen_by="reflex_only", chosen=None, bias=None, pace=None, outcome="kev_down"))
    with pytest.raises(ValidationError):  # no model answer, yet a steer
        m.BodyRoamDecisionV1(**_decision(chosen_by="reflex_only", chosen=None, outcome="kev_down"))
    with pytest.raises(ValidationError):  # a choice that was not on the list
        m.BodyRoamDecisionV1(**_decision(chosen="right"))
    with pytest.raises(ValidationError):
        m.BodyRoamDecisionV1(**_decision(chosen=None))


def test_the_waiver_is_written_where_the_old_rule_asks_for_it() -> None:
    text = (ROOT / "docs" / "hardware" / "orion-body-wiring.md").read_text(encoding="utf-8")
    assert "Waived 2026-12-25 (Juniper), for roam windows only." in text
    assert "I want them to roam around and don't have time to supervise everything." in text
    assert "still **not_fitted**" in text


def test_the_waiver_starts_with_the_car_side_deploy_and_not_with_a_merge() -> None:
    text = (ROOT / "docs" / "hardware" / "orion-body-wiring.md").read_text(encoding="utf-8")
    line = next(row for row in text.splitlines() if "Waived 2026-12-25 (Juniper)" in row)
    assert "takes effect only when she says yes to the deploy" in line and "orion-body-runtime" in line
    assert "takes effect when she merges" not in line


def test_a_map_field_travels_only_when_it_holds_something() -> None:
    # A reader built before the map refuses a message that names an unknown field.
    d = m.BodyRoamDecisionV1(**_decision())
    assert not set(m.BodyRoamDecisionV1.MAP_FIELDS) & set(d.message())
    assert set(d.model_dump(mode="json")) - set(d.message()) == set(m.BodyRoamDecisionV1.MAP_FIELDS)
    full = m.BodyRoamDecisionV1(**_decision(look_embedding=[0.1, 0.2], embedding_model="m", belief={"place-a": 0.9},
                                            place_sure=True, map_state="writing"))
    assert m.BodyRoamDecisionV1.model_validate(full.message()) == full


def test_a_refused_place_is_not_described() -> None:
    m.BodyRoamDecisionV1(**_decision(place_refused=True, look_sha256=None, caption=None, place_id=None,
                                     options=[{"option_id": "ahead", "summary": "go straight ahead"}], chosen="ahead"))
    with pytest.raises(ValidationError):
        m.BodyRoamDecisionV1(**_decision(place_refused=True, caption="a room", options=[{"option_id": "ahead", "summary": "x"}], chosen="ahead"))
    with pytest.raises(ValidationError):
        m.BodyRoamDecisionV1(**_decision(place_refused=True, look_sha256=None, caption=None, place_id=None,
                                         options=[{"option_id": "ahead", "summary": "x", "things": ["lamp"]}], chosen="ahead"))


def test_only_orion_may_forget_a_place() -> None:
    base = dict(request_id="r", correlation_id="c", op="forget", target_id="place-a")
    m.BodyPlaceRequestV1(**base)
    for bad in ({"chooser": "juniper"}, {"source_controller": "orion-hub"}, {"op": "rename"}):
        with pytest.raises(ValidationError):
            m.BodyPlaceRequestV1(**{**base, **bad})
    with pytest.raises(ValidationError):
        m.BodyPlaceReplyV1(request_id="r", op="forget", target_id="place-a", ok=False)

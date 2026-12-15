"""orion-body stream policy (body car Phase 3 spec §3.2): never analyze an idle
frame; analyze only frames sent for a drive window or a body.inspect look."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.vision import VisionFramePointerPayload

from app.policy import FrameDispatchPolicy, load_policy_file
from app.settings import Settings
from app.state import RouterState

REPO_ROOT = Path(__file__).resolve().parents[3]
SHA = "a" * 64


def _policy() -> FrameDispatchPolicy:
    raw = load_policy_file(REPO_ROOT / "config" / "vision_frame_router.yaml")
    return FrameDispatchPolicy(settings=Settings(), raw=raw)


def _env(**frame) -> BaseEnvelope:
    payload = VisionFramePointerPayload(
        sha256=SHA, camera_id="hermes-c920", stream_id="orion-body", **frame
    ).model_dump(mode="json")
    return BaseEnvelope(kind="vision.frame.pointer", source=ServiceRef(name="retina"), payload=payload)


def test_idle_body_frame_is_never_analyzed():
    policy, state = _policy(), RouterState()
    for i in range(5):
        d = policy.decide(_env(), state, now=1000.0 + i * 60)
        assert not d.should_dispatch and d.reason == "not_selected"


@pytest.mark.parametrize("selection", ["drive_window", "inspect_look"])
def test_selected_body_frame_is_analyzed(selection):
    d = _policy().decide(_env(selection=selection, action_id="act-1"), RouterState(), now=1000.0)
    assert d.should_dispatch and d.policy_name == "orion-body" and d.reason == "dispatch"


def test_other_streams_ignore_selection():
    policy = _policy()
    payload = VisionFramePointerPayload(sha256=SHA, camera_id="walkway", stream_id="walkway").model_dump(mode="json")
    env = BaseEnvelope(kind="vision.frame.pointer", source=ServiceRef(name="retina"), payload=payload)
    d = policy.decide(env, RouterState(), now=1000.0)
    assert d.reason != "not_selected"


def test_unknown_selection_value_is_refused_by_the_contract():
    with pytest.raises(ValueError):
        VisionFramePointerPayload(sha256=SHA, stream_id="orion-body", selection="idle")

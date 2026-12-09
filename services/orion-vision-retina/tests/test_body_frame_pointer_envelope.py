"""Frame pointer envelopes stay byte-compatible for non-body streams (selection /
action_id are left out when unset; consumers pinned to the older payload use extra=forbid)."""

from __future__ import annotations

from app.envelopes import make_frame_pointer_envelope
from orion.schemas.vision import VisionFramePointerPayload


def _env(**kw):
    p = VisionFramePointerPayload(image_path="/mnt/telemetry/vision/frames/walkway_1.jpg", camera_id="walkway",
                                  stream_id="walkway", frame_ts=1.0, width=2560, height=1920, format="jpg", **kw)
    return make_frame_pointer_envelope(p, service_name="vision-retina-walkway", service_version="0.2.0")


def test_walkway_pointer_has_no_selection_or_action_id_key():
    payload = _env().payload
    assert "selection" not in payload and "action_id" not in payload
    assert payload["image_path"].endswith("walkway_1.jpg")
    assert "sha256" in payload  # other fields keep their old shape, nulls included


def test_body_pointer_keeps_selection_and_action_id():
    payload = _env(selection="drive_window", action_id="a-1").payload
    assert payload["selection"] == "drive_window" and payload["action_id"] == "a-1"

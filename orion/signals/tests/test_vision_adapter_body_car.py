"""The body car's own view makes no exogenous vision signal: it changes because Orion drives."""
from __future__ import annotations

import pytest

from orion.signals.adapters.vision import VisionAdapter


@pytest.mark.parametrize("payload,makes_one", [
    ({"correlation_id": "c1", "inputs": {"stream_id": "body_car"}}, False),
    ({"correlation_id": "c1", "inputs": {"stream_id": "orion-body", "camera_id": "hermes-c920"}}, False),
    ({"correlation_id": "c1", "inputs": {"stream_id": "cam0"}}, True),
    ({"correlation_id": "c1"}, True),
])
def test_only_house_cameras_make_a_signal(payload, makes_one):
    signal = VisionAdapter().adapt("orion:vision:artifacts", payload, {}, {}, None)
    assert (signal is not None) is makes_one

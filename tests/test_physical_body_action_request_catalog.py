"""Bus catalog pins for orion:physical_body:action_request (Phase 6).

One producer (the cortex verb), one consumer (the Pi runtime), single
consumer: two subscribers would mean two runtimes could act on one request.
The organ registry must own the channel (check_integration_seam rule 6).
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CHANNEL = "orion:physical_body:action_request"


def _channel_entry() -> dict:
    doc = yaml.safe_load((ROOT / "orion" / "bus" / "channels.yaml").read_text(encoding="utf-8"))
    for entry in doc.get("channels") or []:
        if entry.get("name") == CHANNEL:
            return entry
    raise AssertionError(f"missing channel catalog entry for {CHANNEL!r}")


def test_action_request_channel_pins() -> None:
    entry = _channel_entry()
    assert entry["schema_id"] == "PhysicalBodyActionRequestV1"
    assert entry["message_kind"] == "physical_body.action_request.v1"
    assert entry["producer_services"] == ["orion-cortex-exec"]
    assert entry["consumer_services"] == ["orion-body-runtime"]
    assert entry["single_consumer"] is True


def test_action_request_schema_resolves_to_the_reshaped_model() -> None:
    from orion.schemas.physical_body import PhysicalBodyActionRequestV1
    from orion.schemas.registry import resolve

    assert resolve("PhysicalBodyActionRequestV1") is PhysicalBodyActionRequestV1
    fields = set(PhysicalBodyActionRequestV1.model_fields)
    assert {"motion", "effort", "duration_ms", "why", "orion_session_id"} <= fields
    assert not {"max_speed", "timeout_ms", "stop_conditions", "goal_ref"} & fields


def test_physical_body_organ_owns_the_channel() -> None:
    doc = yaml.safe_load((ROOT / "config" / "integration" / "organs.yaml").read_text(encoding="utf-8"))
    organ = doc["organs"]["physical_body"]
    assert CHANNEL in organ["channels"]
    # Phase 6 spec 6.2 step 3: the verb reads no now; the exemption says why.
    assert organ["reads_now"] is None
    assert "Pi lease" in organ["exempt_read"]

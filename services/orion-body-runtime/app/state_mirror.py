"""Debug projection of the last PhysicalBodyState.

This is the named consumer of ``orion:physical_body:state`` until Hub grows
a body room (issue #4569). It checks the payload against the schema and
writes one JSON file. A journal line is not this file.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.bus_publish import PHYSICAL_BODY_STATE_CHANNEL
from orion.schemas.physical_body import PhysicalBodyStateV1

# Re-export so the channel string lives in this consumer module, not only
# in the publisher. The bus catalog gate looks for that string.
STATE_CHANNEL = PHYSICAL_BODY_STATE_CHANNEL


def accept_state_payload(payload: dict) -> PhysicalBodyStateV1:
    """Validate one published (or about-to-publish) state. Raises if it lies."""

    return PhysicalBodyStateV1.model_validate(payload)


def write_mirror(path: Path, state: PhysicalBodyStateV1) -> PhysicalBodyStateV1:
    payload = state.model_dump(mode="json")
    checked = accept_state_payload(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)
    return checked

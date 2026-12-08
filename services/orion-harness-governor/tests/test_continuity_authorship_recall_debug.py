"""Epic 4: the continuity_authorship stamp lands in run_artifact.recall_debug."""
from __future__ import annotations

from app import bus_listener
from orion.harness.tests.fixtures import make_grounding_capsule, make_thought

STAMP = {"schema": "continuity_authorship.v1", "orion_share": 0.2, "bound_fired": False}


def test_recall_debug_carries_continuity_authorship():
    capsule = make_grounding_capsule(
        provenance={"identity_source": "configured_yaml", "pcr_ran": True, "continuity_authorship": STAMP}
    )
    recall_debug, _ = bus_listener._recall_fields_from_thought(make_thought(grounding_capsule=capsule))
    assert recall_debug["continuity_authorship"] == STAMP


def test_recall_debug_omits_the_stamp_when_recall_sent_none():
    recall_debug, _ = bus_listener._recall_fields_from_thought(make_thought(grounding_capsule=make_grounding_capsule()))
    assert "continuity_authorship" not in recall_debug

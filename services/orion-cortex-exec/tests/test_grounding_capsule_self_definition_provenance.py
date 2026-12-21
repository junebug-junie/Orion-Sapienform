"""Provenance stamps for Orion's self-definition read (PR #5577, Orion's review rounds 2 and 3)."""
from __future__ import annotations

from app.grounding_capsule import build_grounding_capsule


def test_read_role_status_and_read_error_reach_provenance() -> None:
    ctx = {
        "orion_self_definition": {
            "concept_id": "self:definition",
            "content": "",
            "status": "read_failed",
            "status_note": "my self record could not be read: the reader is turned off",
            "read_error": "reader_off",
        }
    }
    prov = build_grounding_capsule(ctx, pcr_ran=False).provenance
    assert prov["self_definition_status"] == "read_failed"
    assert prov["self_definition_read_error"] == "reader_off"
    assert "self_definition_read_role" not in prov


def test_the_role_that_read_the_definition_is_stamped() -> None:
    ctx = {
        "orion_self_definition": {
            "concept_id": "self:definition",
            "content": "I am Orion.",
            "version": 148,
            "entry_id": "self-definition:x",
            "evidence_refs": [],
            "created_at": "2026-12-19T19:15:14+00:00",
            "status": "fresh",
            "is_old": False,
            "read_role": "orion_hub",
        }
    }
    prov = build_grounding_capsule(ctx, pcr_ran=False).provenance
    assert prov["self_definition_read_role"] == "orion_hub"
    assert "self_definition_status" not in prov


def test_felt_state_read_failures_reach_grounding_capsule_provenance() -> None:
    """PR #5634 review Round 2 Q4: felt-lane read failures copy into grounding_capsule provenance (motor_boot trace)."""
    prov_fail = build_grounding_capsule(
        {"felt_state_read_failures": {"attention_broadcast": "permission_denied"}},
        pcr_ran=False,
    ).provenance
    assert prov_fail["felt_state_read_failures"] == {"attention_broadcast": "permission_denied"}

    prov_ok = build_grounding_capsule({}, pcr_ran=False).provenance
    assert "felt_state_read_failures" not in prov_ok

"""The governor copies the definition the motor hydrated onto the run record."""

from __future__ import annotations

from types import SimpleNamespace

from app.bus_listener import _hydrated_definition_kwargs
from orion.schemas.harness_finalize import HarnessRunV1


def test_a_motor_stamp_is_copied_onto_the_run() -> None:
    stamped = _hydrated_definition_kwargs(SimpleNamespace(
        self_definition_entry_id=" self-definition:abc ",
        self_definition_hydrated_version=116,
    ))
    assert stamped == {
        "self_definition_entry_id": "self-definition:abc",
        "self_definition_hydrated_version": 116,
    }


def test_a_blank_or_boolean_stamp_is_left_off_the_run() -> None:
    assert _hydrated_definition_kwargs(SimpleNamespace()) == {}
    assert _hydrated_definition_kwargs(SimpleNamespace(
        self_definition_entry_id="  ",
        self_definition_hydrated_version=True,
    )) == {}


def test_session_continuation_is_copied_onto_the_run() -> None:
    stamped = _hydrated_definition_kwargs(SimpleNamespace(
        session_continuation={
            "requested_session_id": "sid-asked",
            "reported_session_id": "",
            "continued": False,
            "resume_requested": True,
            "result_is_error": None,
            "resume_key": "run-1",
            "generation": 2,
            "reason": "resumed_after_running",
            "resumes": 1,
            "plan_session_id": "sid-asked",
            "drives": 2,
            "carry_chars": 1200,
        },
    ))
    assert stamped["session_continuation"] == {
        "requested_session_id": "sid-asked",
        "reported_session_id": None,
        "continued": False,
        "resume_requested": True,
        "result_is_error": None,
        "resume_key": "run-1",
        "generation": 2,
        "reason": "resumed_after_running",
        "resumes": 1,
        "plan_session_id": "sid-asked",
        "drives": 2,
        "carry_chars": 1200,
    }
    # A dict that only has the first three keys is an older shape. Leave it off.
    assert "session_continuation" not in _hydrated_definition_kwargs(SimpleNamespace(
        session_continuation={
            "requested_session_id": "sid-asked",
            "reported_session_id": "sid-asked",
            "continued": True,
        },
    ))
    assert "session_continuation" not in _hydrated_definition_kwargs(SimpleNamespace(
        session_continuation={"continued": "yes", "resume_requested": True},
    ))


def test_a_degraded_definition_read_is_copied_onto_the_run_and_a_healthy_one_adds_nothing() -> None:
    assert _hydrated_definition_kwargs(SimpleNamespace(
        self_definition_status="read_failed", self_definition_read_error="permission_denied",
    )) == {"self_definition_status": "read_failed", "self_definition_read_error": "permission_denied"}
    assert _hydrated_definition_kwargs(SimpleNamespace(
        self_definition_status=None, self_definition_read_error=None,
    )) == {}


def test_the_cap_a_letter_ran_under_is_copied_onto_the_run_and_other_turns_have_none() -> None:
    cap = {"cap": 32768, "window": 262144, "window_known": True, "lane": "agent-deep"}
    stamped = _hydrated_definition_kwargs(SimpleNamespace(reply_cap=cap))
    assert HarnessRunV1(correlation_id="c", final_text="x", finalize_ran=False, step_count=1, compliance_verdict="completed",
                        grounding_status="grounded", **stamped).model_dump(mode="json")["reply_cap"] == cap
    assert "reply_cap" not in _hydrated_definition_kwargs(SimpleNamespace(reply_cap=None))

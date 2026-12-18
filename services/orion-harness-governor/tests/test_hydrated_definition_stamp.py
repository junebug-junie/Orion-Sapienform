"""The governor copies the definition the motor hydrated onto the run record."""

from __future__ import annotations

from types import SimpleNamespace

from app.bus_listener import _hydrated_definition_kwargs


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
        },
    ))
    assert stamped["session_continuation"] == {
        "requested_session_id": "sid-asked",
        "reported_session_id": None,
        "continued": False,
    }
    assert "session_continuation" not in _hydrated_definition_kwargs(SimpleNamespace(
        session_continuation={"continued": "yes"},
    ))

from __future__ import annotations

from orion.vision.named_scene_grounding import ground_named_scene


def test_ground_activity_without_object() -> None:
    text, ok, reason = ground_named_scene(
        "She is fidgeting with a toy at the desk.",
        hard_labels=frozenset({"person", "desk"}),
        person_in_frame=True,
    )
    assert ok is False
    assert "toy" in reason
    assert "toy" not in text.lower()


def test_ground_ok_when_labels_match() -> None:
    text, ok, reason = ground_named_scene(
        "Sitting at the desk.",
        hard_labels=frozenset({"person", "desk"}),
        person_in_frame=True,
    )
    assert ok is True and reason == "ok"
    assert text == "Sitting at the desk."


def test_bare_activity_is_ungrounded_inference() -> None:
    text, ok, reason = ground_named_scene(
        "Juniper is working.",
        hard_labels=frozenset({"person"}),
        person_in_frame=True,
    )
    assert ok is False
    assert reason == "activity_without_object"
    assert "working" in text.lower()
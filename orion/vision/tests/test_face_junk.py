from __future__ import annotations

from orion.vision.face_junk import face_box_side_px, is_junk_face


def test_junk_when_confidence_low() -> None:
    assert is_junk_face(detect_confidence=0.5, box_xyxy=[0, 0, 100, 100])


def test_not_junk_when_strong_and_large() -> None:
    assert not is_junk_face(detect_confidence=0.99, box_xyxy=[0, 0, 80, 90])


def test_face_box_side_px_short_side() -> None:
    assert face_box_side_px([0, 0, 200, 50]) == 50.0
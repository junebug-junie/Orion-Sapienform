"""Junk floor for identity_face crops before gallery matching.

Spec: docs/superpowers/specs/2026-11-03-room-arrival-attention-event-design.md
Patch 0. Most MTCNN "faces" on the room camera are textures (fan grille,
jacket). Require detector confidence and a minimum box side before scoring
against the enrolled gallery, so ``possible`` means a real face again.

Pure; no I/O.
"""

from __future__ import annotations

from typing import Optional, Sequence

# Design Patch 0 findings (2026-11-03): confidence >= 0.98 and >= 60 px kept
# the real faces and dropped ~99% of junk.
DEFAULT_MIN_DETECT_CONFIDENCE = 0.98
DEFAULT_MIN_SIDE_PX = 60.0


def face_box_side_px(box_xyxy: Sequence[float] | None) -> Optional[float]:
    """Short side of an xyxy box in source pixels, or None when unusable."""
    if box_xyxy is None or len(box_xyxy) < 4:
        return None
    try:
        x0, y0, x1, y1 = (float(box_xyxy[0]), float(box_xyxy[1]), float(box_xyxy[2]), float(box_xyxy[3]))
    except (TypeError, ValueError):
        return None
    w = abs(x1 - x0)
    h = abs(y1 - y0)
    side = min(w, h)
    if side <= 0.0:
        return None
    return side


def is_junk_face(
    *,
    detect_confidence: float | None,
    box_xyxy: Sequence[float] | None,
    min_detect_confidence: float = DEFAULT_MIN_DETECT_CONFIDENCE,
    min_side_px: float = DEFAULT_MIN_SIDE_PX,
) -> bool:
    """True when this detection must not be scored against the gallery."""
    if detect_confidence is None:
        return True
    try:
        conf = float(detect_confidence)
    except (TypeError, ValueError):
        return True
    if conf < float(min_detect_confidence):
        return True
    side = face_box_side_px(box_xyxy)
    if side is None or side < float(min_side_px):
        return True
    return False


__all__ = [
    "DEFAULT_MIN_DETECT_CONFIDENCE",
    "DEFAULT_MIN_SIDE_PX",
    "face_box_side_px",
    "is_junk_face",
]

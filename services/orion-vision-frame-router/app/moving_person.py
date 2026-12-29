"""Is somebody walking through, or is it the same box as before?

The walkway camera's patio skeleton is detected as ``person`` for hours (see
orion/vision/stationary.py), so "a person was seen" cannot decide when to look
faster: the camera would look fast all night. This keeps the places where a
person box has been seen lately. A box on a place that has been hit over and over
is a prop, or somebody sitting; a box anywhere else is somebody moving.

Pure functions over epoch seconds. The router keeps the list (CameraState).
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from pydantic import BaseModel

from orion.vision.stationary import box_iou

SAME_PLACE_IOU = 0.5
# A place is still after this many hits, counting at most one per HIT_SPACING_SEC. The spacing is
# what keeps two people on the same path apart from one thing that stays: looks a second apart
# would otherwise give one slow walker all the hits, and the next walker would pass as a prop.
STILL_HITS = 4
HIT_SPACING_SEC = 5.0
# How long a place is remembered without a new hit. A still one far longer: the detector misses the
# skeleton for minutes at a time, and each time it was forgotten would cost a fast minute.
PLACE_TTL_SEC = 60.0
STILL_TTL_SEC = 600.0


class SeenPlace(BaseModel):
    box: list[float]
    hits: int = 1
    counted_at: float
    last: float

    @property
    def still(self) -> bool:
        return self.hits >= STILL_HITS


def note_boxes(
    places: Iterable[SeenPlace], boxes: Iterable[Sequence[float]], *, now: float, iou: float = SAME_PLACE_IOU
) -> tuple[list[SeenPlace], bool]:
    """The places after one look, and whether any of its boxes is somebody moving."""
    kept = [p for p in places if now - p.last <= (STILL_TTL_SEC if p.still else PLACE_TTL_SEC)]
    moving = False
    for box in boxes:
        hits = [p for p in kept if box_iou(p.box, box) >= iou]
        if not hits:
            kept.append(SeenPlace(box=[float(v) for v in box], counted_at=now, last=now))
            moving = True
            continue
        place = max(hits, key=lambda p: (p.still, box_iou(p.box, box)))
        place.last = now
        if now - place.counted_at >= HIT_SPACING_SEC:
            place.hits += 1
            place.counted_at = now
        moving = moving or not place.still
    return kept, moving


def person_boxes(objects: Iterable[Any], *, min_score: float) -> list[list[float]]:
    return [
        [float(v) for v in o.box_xyxy]
        for o in objects or []
        if str(o.label or "").strip().lower() == "person" and float(o.score) >= min_score
    ]

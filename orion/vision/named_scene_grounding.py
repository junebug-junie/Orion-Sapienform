"""Ground a named_scene caption against detector labels (issue #4537 patch 4)."""

from __future__ import annotations

import re
from typing import FrozenSet

ACTIVITY_PATTERN = re.compile(
    r"\b(watching|reading|using|talking|listening|playing|browsing|fidgeting|working)\b", re.I
)
OBJECTISH = re.compile(
    r"\b(desk|chair|table|door|screen|laptop|phone|toy|keyboard|monitor)\b", re.I
)


def _mentioned_objects(text: str) -> set[str]:
    return {m.group(1).lower() for m in OBJECTISH.finditer(text or "")}


def ground_named_scene(
    scene_body: str,
    *,
    hard_labels: FrozenSet[str],
    person_in_frame: bool,
) -> tuple[str, bool, str]:
    """Return (text, grounded, reason). On failure, text is shortened, not dropped."""
    body = (scene_body or "").strip()
    if not body:
        return "", False, "empty_scene"
    labels = {x.lower() for x in hard_labels}
    if person_in_frame and "person" not in labels:
        labels = labels | {"person"}
    if ACTIVITY_PATTERN.search(body) and not person_in_frame and "person" not in labels:
        trimmed = "Someone is in the room." if "person" in labels else "The room is as detected."
        return trimmed, False, "activity_without_person"
    for obj in _mentioned_objects(body):
        if obj not in labels:
            # Cut activity claims that name objects the detector did not see.
            trimmed = re.sub(r"\s*,?\s*fidgeting with [^.]+\.", ".", body, flags=re.I)
            trimmed = re.sub(r"\s*,?\s*working at [^.]+\.", ".", trimmed, flags=re.I)
            trimmed = trimmed.strip() or "They are in the room."
            return trimmed, False, f"object_not_detected:{obj}"
    return body, True, "ok"
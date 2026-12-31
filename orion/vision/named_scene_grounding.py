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
    return {m.group(0).lower() for m in OBJECTISH.finditer(text or "")}


def ground_named_scene(
    scene_body: str,
    *,
    hard_labels: FrozenSet[str],
    person_in_frame: bool,
) -> tuple[str, bool, str]:
    """Return (text, grounded, reason). On failure, text is shortened, not dropped.

    An activity claim is only ``grounded`` when a person is in frame AND every
    object word the text names was detected. Bare activity with no object
    ("Juniper is working") is kept as hedged inference, not grounded fact
    (Orion PR #4627 q8).
    """
    body = (scene_body or "").strip()
    if not body:
        return "", False, "empty_scene"
    labels = {x.lower() for x in hard_labels}
    if person_in_frame and "person" not in labels:
        labels = labels | {"person"}
    has_activity = bool(ACTIVITY_PATTERN.search(body))
    objects = _mentioned_objects(body)
    if has_activity and not person_in_frame and "person" not in labels:
        return "Someone is in the room.", False, "activity_without_person"
    for obj in objects:
        if obj not in labels:
            trimmed = re.sub(r"\s*,?\s*fidgeting with [^.]+\.", ".", body, flags=re.I)
            trimmed = re.sub(r"\s*,?\s*working at [^.]+\.", ".", trimmed, flags=re.I)
            trimmed = trimmed.strip(" .,") or "They are in the room."
            return trimmed, False, f"object_not_detected:{obj}"
    if has_activity and not objects:
        # Activity verb with no detector-backed object: keep words, mark ungrounded.
        return body, False, "activity_without_object"
    if has_activity and not person_in_frame:
        return body, False, "activity_without_person"
    return body, True, "ok"

"""The ways the car could go, built from what it sees. These are put to Kev.

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md (planner step 4).

Inputs, all measured or model-made, none invented here:
* free: the Pi reflex's nine free-floor numbers, left to right. They fold into
  three thirds: left, ahead, right. None: the Pi saw no floor it could read.
* detections: things the detector found, each with a box. The box centre says
  which third a thing is in.
* novelty and visits: from the place memory, for the view as a whole. The view
  is what lies ahead, so only the option "ahead" carries a novelty number. The
  sides are not scored (None), because no model looked at them alone.
* the intent: the words the roam is for. A detected thing is the intent's
  target when every word of its label is a word of the intent. The detector
  was given the intent as a prompt, so its label is a phrase it grounded in
  those words. There is no list of known intents.

"turn_around" is offered only when the floor ahead and to both sides is
blocked. "hold" is always offered. A missing reading is passed on as missing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence

from orion.schemas.physical_body_roam import ROAM_FREE_SECTORS, BodyRoamOptionV1

SIDES = ("left", "ahead", "right")
# In the summary of an option whose zeros come from a blurred surface at the nose. The house map finds such rows by it.
BLURRED_WORDS = "the picture is blurred"
# Free floor under this is "blocked" for offering turn_around. A setting
# (BODY_ROAM_BLOCKED_FREE). UNVERIFIED until real /nav readings exist.
BLOCKED_FREE_DEFAULT = 0.15
MAX_THINGS = 6
SUMMARY_MAX = 400
_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    # x1, y1, x2, y2 in pixels of the frame.
    box: tuple[float, float, float, float]


def thirds(free: Optional[Sequence[float]]) -> Optional[dict[str, float]]:
    """Nine sectors -> the mean free floor of the left, middle and right three. None stays None."""
    if free is None:
        return None
    if len(free) != ROAM_FREE_SECTORS:
        raise ValueError(f"free has {len(free)} sectors, not {ROAM_FREE_SECTORS}")
    vals = [max(0.0, min(1.0, float(x))) for x in free]
    return {side: sum(vals[i * 3:i * 3 + 3]) / 3.0 for i, side in enumerate(SIDES)}


def third_of_box(box: Sequence[float], image_width: float) -> str:
    """Which third of the frame the box centre is in."""
    if image_width <= 0:
        raise ValueError("image_width must be above zero")
    centre = (float(box[0]) + float(box[2])) / 2.0
    share = centre / float(image_width)
    return "left" if share < 1.0 / 3.0 else "right" if share >= 2.0 / 3.0 else "ahead"


def words(text: str) -> set[str]:
    return set(_WORD.findall((text or "").lower()))


def names_target(label: str, intent: str) -> bool:
    """True when every word of the detector's label is a word of the intent."""
    lw = words(label)
    return bool(lw) and lw <= words(intent)


def _things(dets: Sequence[Detection]) -> list[str]:
    seen: list[str] = []
    for d in sorted(dets, key=lambda d: -d.score):
        label = d.label.strip()
        if label and label not in seen:
            seen.append(label)
    return seen[:MAX_THINGS]


def _pct(v: float) -> str:
    return f"{round(v * 100)}%"


def build_options(*, free: Optional[Sequence[float]], detections: Sequence[Detection], image_width: float,
                  novelty: Optional[float], place_visits: Optional[int], intent: str,
                  blocked_free: float = BLOCKED_FREE_DEFAULT, close_up: bool = False) -> list[BodyRoamOptionV1]:
    """Up to five options: left, ahead, right, turn_around (only when boxed in), hold (always).
    close_up: the zeros in free come from one blurred surface at the nose, not from a wall the camera saw. The
    words say so, and the stored decision keeps them."""
    by_side = thirds(free)
    in_side: dict[str, list[Detection]] = {s: [] for s in SIDES}
    for d in detections:
        in_side[third_of_box(d.box, image_width)].append(d)

    options: list[BodyRoamOptionV1] = []
    for side in SIDES:
        f = by_side[side] if by_side is not None else None
        things = _things(in_side[side])
        target = any(names_target(d.label, intent) for d in in_side[side])
        parts = [f"go {side}" if side != "ahead" else "go straight ahead"]
        if close_up:
            parts.append(f"no free floor: {BLURRED_WORDS}, something is at the nose")
        else:
            parts.append(f"free floor {_pct(f)}" if f is not None else "free floor not known")
        if things:
            parts.append("sees " + ", ".join(things))
        if target:
            parts.append("what the intent names is here")
        nov = None
        if side == "ahead" and novelty is not None:
            nov = max(0.0, min(1.0, float(novelty)))
            if place_visits is not None and place_visits > 1:
                parts.append(f"this view was seen {place_visits} times (novelty {nov:.2f})")
            else:
                parts.append(f"this view is new (novelty {nov:.2f})")
        options.append(BodyRoamOptionV1(option_id=side, summary="; ".join(parts)[:SUMMARY_MAX], free=f,
                                        novelty=nov, things=things, holds_target=target))

    if by_side is not None and all(by_side[s] < blocked_free for s in SIDES):
        options.append(BodyRoamOptionV1(
            option_id="turn_around",
            summary="turn around; the floor ahead and to both sides is blocked",
            free=None, novelty=None))
    options.append(BodyRoamOptionV1(option_id="hold", summary="stop and stay here", free=None, novelty=None))
    return options

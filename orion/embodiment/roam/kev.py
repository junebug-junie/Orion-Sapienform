"""The choice question for Kev, and the steer a choice maps to.

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md (planner steps 5 and 6).

Kev (services/orion-kev) answers typed choice questions over a text state.
The state here is the roam's intent in Orion's or Juniper's words, the view's
caption, the options, the last few choices, and how long the roam has run.
Kev picks one option id. Nothing here picks for Kev: an answer that is not one
of the offered options is refused (KevOffContract) and the planner sends no steer.

A choice maps to a steer by fixed rules. A steer is a lean (bias) and a pace
WORD. No number here is a motor speed: the Pi turns pace words into speeds
from its own table, under the window's ceiling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from orion.schemas.physical_body_roam import BodyRoamOptionV1

QUESTION_ID = "roam_direction"
RECENT_CHOICES_KEPT = 5
GOT_STUCK = " (got stuck)"   # added to a recent choice when the car had to escape after it
INSTRUCTIONS = (
    "A small robot car is roaming a home. Choose which way it goes next. "
    "state.intent says what the roam is for; follow it. "
    "Prefer an option that holds what the intent names. "
    "Otherwise prefer free floor, and views that are new over views seen many times. "
    "Do not keep repeating a choice that state.recent_choices shows has not changed the view. "
    "A recent choice that says it got stuck led the car into something: prefer another way. "
    "Choose hold only when no direction serves the intent or the intent asks to stay."
)

BIAS = {"left": -0.7, "ahead": 0.0, "right": 0.7, "turn_around": 1.0, "hold": 0.0}
# Free floor under this in the chosen direction: go slow. Settings
# (BODY_ROAM_SLOW_FREE, BODY_ROAM_FAST_FREE). UNVERIFIED until real /nav readings exist.
SLOW_FREE_DEFAULT = 0.35
# Free floor ahead at or over this, and the choice is ahead: go fast.
FAST_FREE_DEFAULT = 0.8


class KevOffContract(ValueError):
    """Kev's answer was not a choice among the offered options."""


@dataclass(frozen=True)
class KevChoice:
    choice: str
    confidence: Optional[float]
    probabilities: dict[str, float]


@dataclass(frozen=True)
class Steer:
    bias: float
    pace: str


def build_kev_request(*, model: str, intent: str, options: Sequence[BodyRoamOptionV1], caption: Optional[str],
                      place_is_new: Optional[bool], place_visits: Optional[int],
                      recent_choices: Sequence[str], seconds_roaming: Optional[float]) -> dict[str, Any]:
    """One POST /v1/systemone body with one choice question. Missing readings go in as null."""
    state = {
        "intent": intent,
        "seconds_roaming": None if seconds_roaming is None else round(float(seconds_roaming), 1),
        "view": caption,
        "place": {"is_new": place_is_new, "visits": place_visits},
        "options": [o.model_dump(mode="json") for o in options],
        "recent_choices": list(recent_choices)[-RECENT_CHOICES_KEPT:],
    }
    question = {
        "type": "choice",
        "instructions": INSTRUCTIONS,
        "criteria": {o.option_id: o.summary for o in options},
    }
    return {"model": model, "state": state, "questions": {QUESTION_ID: question}}


def parse_kev_answer(payload: Any, options: Sequence[BodyRoamOptionV1]) -> KevChoice:
    """Kev's answer for our question, checked against the offered options. Raises KevOffContract."""
    try:
        answer = payload["answers"][QUESTION_ID]
        choice = answer["choice"]
    except (KeyError, TypeError) as exc:
        raise KevOffContract(f"no answer for {QUESTION_ID} ({type(exc).__name__})") from exc
    offered = {o.option_id for o in options}
    if not isinstance(choice, str) or choice not in offered:
        raise KevOffContract(f"choice {choice!r} is not one of {sorted(offered)}")
    conf = answer.get("confidence") if isinstance(answer, Mapping) else None
    conf = float(conf) if isinstance(conf, (int, float)) and not isinstance(conf, bool) else None
    probs_raw = answer.get("probabilities") if isinstance(answer, Mapping) else None
    probs: dict[str, float] = {}
    if isinstance(probs_raw, Mapping):
        for k, v in probs_raw.items():
            if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool):
                probs[k] = float(v)
    return KevChoice(choice=choice, confidence=conf, probabilities=probs)


def steer_for(choice: str, options: Sequence[BodyRoamOptionV1], *, slow_free: float = SLOW_FREE_DEFAULT,
              fast_free: float = FAST_FREE_DEFAULT) -> Steer:
    """The lean and pace word for one chosen option.

    hold: pace hold. turn_around: hard right, slow. Otherwise cruise; slow when
    the chosen direction's free floor is low or not known; fast only straight
    ahead with the floor ahead wide open.
    """
    if choice not in BIAS:
        raise ValueError(f"unknown choice {choice!r}")
    if choice == "hold":
        return Steer(bias=0.0, pace="hold")
    if choice == "turn_around":
        return Steer(bias=BIAS[choice], pace="slow")
    free = next((o.free for o in options if o.option_id == choice), None)
    if free is None or free < slow_free:
        pace = "slow"
    elif choice == "ahead" and free >= fast_free:
        pace = "fast"
    else:
        pace = "cruise"
    return Steer(bias=BIAS[choice], pace=pace)

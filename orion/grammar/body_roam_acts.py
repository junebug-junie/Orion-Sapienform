"""Body car roam acts: Orion's choice to start a roam, and to stop one.

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md ("What goes through cortex").

Two acts, both under the actor ``body.roam`` (organ physical_body), verb ``traverse``:

* the roam act, key = roam_id. Orion started a roam and expects the camera to
  see the car move. Signal ``motion_witnessed``. Opened when the first segment
  of a roam Orion started is stored. Closed when the last segment is stored.
* the stop act, key = "<roam_id>:stop". Orion stopped a roam. Signal
  ``motor_applied``: the Pi ended the roam on Orion's word. Opened and closed
  when the last segment says ``stopped_by_orion``.

orion-sql-writer opens and closes both in the transaction that stores the
segment (services/orion-sql-writer/app/body_roam_persist.py), the way the
single-move traverse acts ride the outcome row. A roam Juniper started is her
act and opens nothing here.

Grade of the roam act, from the stored segments only:

* censored (``void:shift_uncalibrated``, with the measured rate in the note) while
  ROAM_MOVED_SHIFT_PER_S is None. No labeled run has said which shift means "moved"
  (issue #4744), and a car that shakes in place shifts the picture too. The
  single-move traverse acts are void for the same reason.
* once it is set: 1 when the camera shift per driven second, over the whole roam,
  is at least that number, 0 when it is below.
* censored (a ``void:`` note, not graded) when the roam was cut from outside
  (the remote, a closed window, a lost link, a fault, a blind camera), or the
  motors were on for less than ROAM_MIN_DRIVEN_S.
* no last segment by the horizon: the ledger's resolver closes it censored
  ("no row"), never a false 0.

Verb ``traverse`` keeps these acts under the body car SHADOW rule
(ORION_BODY_TRAVERSE_POSTERIOR): no learner reads them until Juniper turns that on.

Limit, by design: a stop Orion asked for that the Pi refused has no act. The
verb's own answer is its only trace.

Pure: pydantic only, no SQL.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable, Mapping, Optional

from orion.embodiment.roam.experience import ROAM_CUT_REASONS
from orion.embodiment.roam.trace import segment_samples
from orion.grammar.acts import build_act
from orion.grammar.body_act_build import MOTION_WITNESSED_SIGNAL, MOTOR_APPLIED_SIGNAL, TRAVERSE_VERB
from orion.schemas.grammar import ActOutcomeV1, ActV1
from orion.schemas.physical_body_roam import ROAM_MAX_SECONDS

ROAM_ACTOR = "body.roam"
ROAM_OBJECT_PREFIX = "embodied_roam:"
ORION = "orion"
STOPPED_BY_ORION = "stopped_by_orion"
# The longest roam the Pi allows, plus the outbox's slack for the last segment.
ROAM_HORIZON_SEC = float(ROAM_MAX_SECONDS + 300)
ROAM_BASIS = ("provisional: the camera shift per driven second over the roam's stored segments is at least "
              "ROAM_MOVED_SHIFT_PER_S (not set yet: every roam closes void until a labeled run sets it); the horizon is the longest roam (3600 s) plus 300 s for the Pi outbox. "
              "No measured basis yet: no roam had run when this was written (2026-12-25)")
STOP_HORIZON_SEC = 120.0
STOP_BASIS = "provisional: the Pi ends the roam on Orion's stop and its last segment says stopped_by_orion"
# Pixels of camera shift per second of motors on, in the units of orion/embodiment/roam/trace.py. Below this the
# camera did not see the car move. None: not calibrated, so no roam is graded. Set it only from a labeled run that
# also holds wheels-up and held-against-a-wall drives, where the car shakes and does not move (issue #4744).
ROAM_MOVED_SHIFT_PER_S: Optional[float] = None
# Less motor time than this is too little to judge.
ROAM_MIN_DRIVEN_S = 3.0
# How a roam ends when something outside Orion's choice cut it. Censored, never a 0.
CENSORED_END_REASONS = ROAM_CUT_REASONS
VOID_NOTE_PREFIX = "void:"  # orion/grammar/promise_acts.py VOID_NOTE_PREFIX (a test pins them equal)


def roam_object_ref(roam_id: str) -> str:
    return f"{ROAM_OBJECT_PREFIX}{roam_id}"


def build_roam_act(roam_id: str) -> ActV1:
    return build_act(actor=ROAM_ACTOR, verb=TRAVERSE_VERB, key=roam_id, signal_id=MOTION_WITNESSED_SIGNAL,
                     horizon_sec=ROAM_HORIZON_SEC, basis=ROAM_BASIS, object_ref=roam_object_ref(roam_id))


def build_roam_stop_act(roam_id: str) -> ActV1:
    return build_act(actor=ROAM_ACTOR, verb=TRAVERSE_VERB, key=f"{roam_id}:stop", signal_id=MOTOR_APPLIED_SIGNAL,
                     horizon_sec=STOP_HORIZON_SEC, basis=STOP_BASIS, object_ref=roam_object_ref(roam_id))


def driven_seconds_and_shift(segments: Iterable[Mapping[str, Any]]) -> tuple[float, float, float]:
    """(seconds with the motors on, the part of them with a measured camera shift, that shift) over the stored traces."""
    secs = measured = shift = 0.0
    for seg in segments:
        for s in segment_samples(seg):
            if s.driven:
                secs += s.dt_s
                if s.shift_px is not None:
                    measured += s.dt_s
                    shift += s.shift_px
    return secs, measured, shift


def _void(kind: str, why: str, at: datetime) -> ActOutcomeV1:
    return ActOutcomeV1(value=0.0, observed_at=at, source="expired",
                        note=f"{VOID_NOTE_PREFIX}{kind} {why} (censored, not graded)"[:500])


def roam_act_outcome(segments: Iterable[Mapping[str, Any]], *, ended_reason: Optional[str],
                     at: datetime) -> ActOutcomeV1:
    """The roam act's close, from every stored segment of the roam."""
    reason = str(ended_reason or "")
    if reason in CENSORED_END_REASONS:
        return _void("roam_cut", reason, at)
    secs, measured, shift = driven_seconds_and_shift(segments)
    if secs < ROAM_MIN_DRIVEN_S:
        return _void("roam_too_short", f"motors on for {secs:.1f} s, ended {reason or 'with no reason'}", at)
    if measured < ROAM_MIN_DRIVEN_S:
        return _void("shift_not_measured", f"camera shift measured for {measured:.1f} s of {secs:.1f} s driven", at)
    rate = shift / measured
    if ROAM_MOVED_SHIFT_PER_S is None:
        return _void("shift_uncalibrated", f"camera shift {rate:.2f} px per driven second over {measured:.1f} s; "
                     f"no labeled run says yet how much means moved; ended {reason or 'with no reason'}", at)
    moved = rate >= ROAM_MOVED_SHIFT_PER_S
    return ActOutcomeV1(
        value=1.0 if moved else 0.0, observed_at=at, source="resolver",
        note=(f"camera shift {rate:.2f} px per driven second over {measured:.1f} s "
              f"({'at or above' if moved else 'below'} {ROAM_MOVED_SHIFT_PER_S:g}); ended {reason}")[:500])


def roam_stop_outcome(at: datetime) -> ActOutcomeV1:
    return ActOutcomeV1(value=1.0, observed_at=at, source="resolver",
                        note="the Pi ended the roam on Orion's stop (last segment: stopped_by_orion)")


__all__ = [
    "CENSORED_END_REASONS", "ORION", "ROAM_ACTOR", "ROAM_BASIS", "ROAM_HORIZON_SEC", "ROAM_MIN_DRIVEN_S",
    "ROAM_MOVED_SHIFT_PER_S", "ROAM_OBJECT_PREFIX", "STOPPED_BY_ORION", "STOP_BASIS", "STOP_HORIZON_SEC",
    "build_roam_act", "build_roam_stop_act", "driven_seconds_and_shift", "roam_act_outcome", "roam_object_ref",
    "roam_stop_outcome",
]

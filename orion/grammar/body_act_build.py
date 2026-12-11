"""Build body car ``traverse`` acts. Pure: pydantic only, no SQL (Phase 6 spec 6.3 "Split for the runtime").

The Pi runtime image has pydantic and redis, not sqlalchemy. It builds both traverse acts for an admitted
Orion move and puts them in the first outcome row; orion-sql-writer opens them. Grading stays in
orion/grammar/body_acts.py, which re-exports everything here.
"""

from __future__ import annotations

from typing import Optional

from orion.grammar.acts import build_act
from orion.schemas.grammar import ActV1

TRAVERSE_ACTOR = "orion-body-runtime"
TRAVERSE_VERB = "traverse"
MOTOR_APPLIED_SIGNAL = "motor_applied"
MOTION_WITNESSED_SIGNAL = "motion_witnessed"
BODY_SIGNALS = frozenset({MOTOR_APPLIED_SIGNAL, MOTION_WITNESSED_SIGNAL})
OBJECT_REF_PREFIX = "embodied_action:"
# PROVISIONAL. No measured basis exists yet: the SHADOW rule (spec section 4.4) keeps act:traverse learning off until
# the median open -> resolver-close over >= 20 Orion-issued drives is measured (house JUNIPER_REPLY_BASIS pattern).
# 120 s covers a <= 1 s TTL, the Uno ack and the outbox's first republish (60 s) with room.
TRAVERSE_HORIZON_SEC = 120.0
TRAVERSE_BASIS = ("provisional: 1 s TTL + Uno ack + one 60 s outbox republish; no measured horizon yet "
                  "(SHADOW until >= 20 Orion-issued drives, spec 2026-12-08 section 4.4)")


def traverse_object_ref(action_id: str) -> str:
    return f"{OBJECT_REF_PREFIX}{action_id}"


def action_id_of(object_ref: Optional[str]) -> Optional[str]:
    ref = str(object_ref or "")
    return ref[len(OBJECT_REF_PREFIX):] or None if ref.startswith(OBJECT_REF_PREFIX) else None


def build_traverse_act(action_id: str, *, signal_id: str = MOTOR_APPLIED_SIGNAL,
                       horizon_sec: float = TRAVERSE_HORIZON_SEC, basis: str = TRAVERSE_BASIS,
                       goal_ref: Optional[str] = None) -> ActV1:
    """One traverse act for one Orion-source action. key = action_id (parent section 11.2 lock)."""
    if signal_id not in BODY_SIGNALS:
        raise ValueError(f"a traverse act is graded by {sorted(BODY_SIGNALS)}, not {signal_id!r}")
    # key = action_id for the motor act (the lock). The witness act of the same action needs its own act_id.
    key = action_id if signal_id == MOTOR_APPLIED_SIGNAL else f"{action_id}:{signal_id}"
    return build_act(actor=TRAVERSE_ACTOR, verb=TRAVERSE_VERB, key=key,
                     signal_id=signal_id,  # type: ignore[arg-type]
                     horizon_sec=horizon_sec, basis=basis, object_ref=traverse_object_ref(action_id),
                     goal_ref=goal_ref)


def build_traverse_acts(action_id: str) -> list[ActV1]:
    """Both acts of one admitted Orion move: motor_applied (key = action_id) then motion_witnessed."""
    return [build_traverse_act(action_id, signal_id=MOTOR_APPLIED_SIGNAL),
            build_traverse_act(action_id, signal_id=MOTION_WITNESSED_SIGNAL)]

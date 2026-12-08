"""Body car ``traverse`` acts: build, and grade from the embodied_action row (body car Phase 4).

Spec: docs/superpowers/specs/2026-12-08-body-car-phase4-experience-spec.md section 4.4; parent
docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md section 11.2 (locked: one actor
``orion-body-runtime`` opens and closes, key = action_id, censored mid-goal loss, power loss never writes a false 0).

Only Orion-initiated actions (source ``orion``, Phase 6) open a traverse act. Attended and RC drives are Juniper's
acts: they are embodied_action experience rows and never touch Orion's posteriors. So in Phase 4 this path is built
and tested with simulated Orion-source actions and stays dark live.

Grades (orion-sql-writer's horizon resolver, orion/grammar/act_ledger.py resolve_due_acts):

* ``motor_applied``: 1 when the row is ``completed`` and the Uno's applied speeds equal the requested ones; 0 on a
  gate refusal or other reject, a failure (no ack, NAK) or a timeout (acked, never applied). Censored, not graded
  (a ``void:`` note): ``stopped_by_safety``, ``interrupted_manual_takeover``, ``unknown``, a link loss or power
  loss (``failed`` with a link / reboot / session / runtime reason), or no terminal row by the horizon.
  motor_applied is the command path echoing itself. It is NOT evidence of motion and is never named as such.
* ``motion_witnessed``: graded only from ``motion_observed`` with ``witness_reason = 'witnessed'`` (a witness
  independent of the motor path, Phase 3 camera pair). Anything else is censored. Until the witness is live it never
  grades.

Pure functions plus one SQL constant; the ledger owns the transaction.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from sqlalchemy import text

from orion.grammar.acts import build_act
from orion.grammar.promise_acts import VOID_NOTE_PREFIX
from orion.schemas.grammar import ActOutcomeV1, ActV1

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

TERMINAL_STATUSES = frozenset({"completed", "rejected", "failed", "timeout", "stopped_by_safety",
                               "interrupted_manual_takeover", "unknown"})
# Statuses where the drive was cut by something outside the act: censored, never a 0.
CENSORED_STATUSES = frozenset({"stopped_by_safety", "interrupted_manual_takeover", "unknown"})
# failed reasons that are a lost link or lost power, not a motor failure (services/orion-body-runtime/app/runtime.py).
CENSORED_FAILED_REASONS = ("serial_disconnect", "uno_rebooted", "uno_session_changed", "runtime_shutdown",
                           "runtime_error")

NO_ROW_NOTE = f"{VOID_NOTE_PREFIX}body_no_row no terminal embodied_action row by the horizon (censored, not graded)"

EMBODIED_ACTION_FOR_ACT_SQL = text(
    """
    SELECT action_id, source, status, reason, requested, applied, motion_observed, witness_reason,
           ended_at, stored_at
      FROM embodied_action
     WHERE action_id = :action_id
    """
)
EMBODIED_ACTION_PRESENT_SQL = text("SELECT to_regclass('embodied_action') IS NOT NULL")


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


def _aware(t: Any) -> Optional[datetime]:
    if t is None:
        return None
    if isinstance(t, str):
        t = datetime.fromisoformat(t)
    return t if t.tzinfo is not None else t.replace(tzinfo=timezone.utc)


def _pair(d: Any) -> tuple[Optional[int], Optional[int]]:
    if not isinstance(d, Mapping):
        return None, None
    def num(v: Any) -> Optional[int]:
        try:
            return None if v is None else int(v)
        except (TypeError, ValueError):
            return None
    return num(d.get("left")), num(d.get("right"))


def applied_matches_request(row: Mapping[str, Any]) -> bool:
    req, got = _pair(row.get("requested")), _pair(row.get("applied"))
    return None not in req and req == got


def _void(kind: str, why: str, at: datetime) -> ActOutcomeV1:
    return ActOutcomeV1(value=0.0, observed_at=at, source="expired",
                        note=f"{VOID_NOTE_PREFIX}{kind} {why} (censored, not graded)"[:500])


def body_act_outcome(signal_id: str, row: Optional[Mapping[str, Any]], *, horizon_at: datetime,
                     now: datetime) -> Optional[ActOutcomeV1]:
    """The close for one due traverse act, or None to wait. ``row`` is its embodied_action row (None: no row)."""
    past = now >= horizon_at
    status = str((row or {}).get("status") or "")
    if row is None or status not in TERMINAL_STATUSES:
        if not past:
            return None
        return ActOutcomeV1(value=0.0, observed_at=horizon_at, source="expired", note=NO_ROW_NOTE)
    at = _aware(row.get("ended_at")) or _aware(row.get("stored_at")) or now
    at = min(at, now)
    reason = str(row.get("reason") or "")
    if signal_id == MOTION_WITNESSED_SIGNAL:
        if row.get("motion_observed") is not None and str(row.get("witness_reason") or "") == "witnessed":
            seen = bool(row["motion_observed"])
            return ActOutcomeV1(value=1.0 if seen else 0.0, observed_at=at, source="resolver",
                                note=f"witness: motion {'seen' if seen else 'not seen'} ({status})")
        if not past:
            return None  # a late pair may still land before the horizon
        return _void("body_unwitnessed", f"witness_reason={row.get('witness_reason') or 'none'}", horizon_at)
    if status in CENSORED_STATUSES:
        return _void(f"body_{status}", reason or status, at)
    if status == "failed" and reason.startswith(CENSORED_FAILED_REASONS):
        return _void("body_link_lost", reason, at)
    if status == "completed":
        ok = applied_matches_request(row)
        return ActOutcomeV1(value=1.0 if ok else 0.0, observed_at=at, source="resolver",
                            note=("uno applied the requested speeds" if ok
                                  else f"uno applied {row.get('applied')} not {row.get('requested')}")[:500])
    # rejected (gate refusal, NAK), failed (no ack), timeout (acked, never applied): the motor did not apply it.
    return ActOutcomeV1(value=0.0, observed_at=at, source="resolver", note=f"{status}: {reason}"[:500])


__all__ = [
    "BODY_SIGNALS", "CENSORED_FAILED_REASONS", "CENSORED_STATUSES", "EMBODIED_ACTION_FOR_ACT_SQL",
    "EMBODIED_ACTION_PRESENT_SQL", "MOTION_WITNESSED_SIGNAL", "MOTOR_APPLIED_SIGNAL", "NO_ROW_NOTE",
    "OBJECT_REF_PREFIX", "TERMINAL_STATUSES", "TRAVERSE_ACTOR", "TRAVERSE_BASIS", "TRAVERSE_HORIZON_SEC",
    "TRAVERSE_VERB", "action_id_of", "applied_matches_request", "body_act_outcome", "build_traverse_act",
    "traverse_object_ref",
]

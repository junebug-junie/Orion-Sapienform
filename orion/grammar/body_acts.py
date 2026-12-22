"""Body car ``traverse`` acts: build, and grade from the embodied_action row (body car Phase 4).

Spec: docs/superpowers/specs/2026-12-08-body-car-phase4-experience-spec.md section 4.4; parent
docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md section 11.2 (locked: one actor
``orion-body-runtime`` opens and closes, key = action_id, censored mid-goal loss, power loss never writes a false 0).

Only Orion-initiated actions (source ``orion``, Phase 6) open a traverse act. Attended and RC drives are Juniper's
acts: they are embodied_action experience rows and never touch Orion's posteriors. Phase 6
(docs/superpowers/specs/2026-12-09-body-car-phase6-command-mode-spec.md section 6.3): the Pi builds both acts for a
move that passed admission and the gate and puts them in the first outcome row; orion-sql-writer opens them in the
transaction that stores that row (services/orion-sql-writer/app/physical_body_persist.py). A refused request has no
act.

Grades (orion-sql-writer's horizon resolver, orion/grammar/act_ledger.py resolve_due_acts):

* ``motor_applied``: 1 when the row is ``completed`` and the Uno's applied speeds equal the requested ones; 0 on a
  gate refusal or other reject, a failure (no ack, NAK) or a timeout (acked, never applied).
  motor_applied is the command path echoing itself. It is NOT evidence of motion and is never named as such.
* ``motion_witnessed``: graded only from ``motion_observed`` with ``witness_reason = 'witnessed'`` (a witness
  independent of the motor path, Phase 3 camera pair). Anything else is censored. Until the witness is live it never
  grades.
* Censored for BOTH acts, not graded (a ``void:`` note): ``stopped_by_safety``, ``interrupted_manual_takeover``,
  ``unknown``, a link loss or power loss (``failed`` with a link / reboot / session / runtime reason), an
  ``admission:`` refusal, or no terminal row by the horizon. These are cuts from outside the act. Phase 6 made the
  takeover a real path: when Juniper's RC takes over, the camera pair shows the car moving under her sticks, and
  before Phase 6 the witness act would have graded that 1 for Orion. A link loss with a "no motion" pair would
  have graded the witness act 0 (a false 0 on power loss). Now neither act grades on a cut.
  An ``admission:`` refusal never has an act (the Pi attaches none and sql-writer opens none); the rule is a
  backstop so a refusal can never read as a failed traverse.

Pure functions plus one SQL constant; the ledger owns the transaction.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from sqlalchemy import text

from orion.grammar.body_act_build import (  # noqa: F401  (re-exported: the pure build half)
    BODY_SIGNALS,
    MOTION_WITNESSED_SIGNAL,
    MOTOR_APPLIED_SIGNAL,
    OBJECT_REF_PREFIX,
    TRAVERSE_ACTOR,
    TRAVERSE_BASIS,
    TRAVERSE_HORIZON_SEC,
    TRAVERSE_VERB,
    action_id_of,
    build_traverse_act,
    build_traverse_acts,
    traverse_object_ref,
)
from orion.grammar.promise_acts import VOID_NOTE_PREFIX
from orion.schemas.grammar import ActOutcomeV1
from orion.schemas.physical_body import ADMISSION_REASON_PREFIX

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
    # Cuts from outside the act censor BOTH acts, before any witness verdict is read: a pair taken while RC drove
    # the car, or after the link died, says nothing about Orion's move.
    if status in CENSORED_STATUSES:
        return _void(f"body_{status}", reason or status, at)
    if status == "failed" and reason.startswith(CENSORED_FAILED_REASONS):
        return _void("body_link_lost", reason, at)
    if status == "rejected" and reason.startswith(ADMISSION_REASON_PREFIX):
        return _void("body_not_admitted", reason, at)
    if signal_id == MOTION_WITNESSED_SIGNAL:
        if row.get("motion_observed") is not None and str(row.get("witness_reason") or "") == "witnessed":
            seen = bool(row["motion_observed"])
            return ActOutcomeV1(value=1.0 if seen else 0.0, observed_at=at, source="resolver",
                                note=f"witness: motion {'seen' if seen else 'not seen'} ({status})")
        if not past:
            return None  # a late pair may still land before the horizon
        return _void("body_unwitnessed", f"witness_reason={row.get('witness_reason') or 'none'}", horizon_at)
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
    "build_traverse_acts", "traverse_object_ref",
]

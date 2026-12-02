"""Eval-only: an old act close's ``ran`` (ActOutcomeV1.ran, #4125), for replays over rows closed before producers sent it.

Shared by the two act-surprise replays so they agree on which closes could not run (Orion's review of #4103, round 2,
question 2): services/orion-sql-writer/evals/act_surprisal_replay.py (Patch B, per close) and
orion/prime/evals/run_prime_hunger_surprisal_replay.py (B0, what Prime's hunger reads).

This reads the producer's own fixed note shape. It lives only in evals, never in a producer or a reader: producers set
``ran`` from structured state (services/orion-hub/scripts/retro_watch.py, services/orion-durable-runs/app/run_acts.py).
"""

from __future__ import annotations

from typing import Any

# A json_build_object entry: the close event's own "ran" (null when not said). Selected with source, signal and note.
RAN_JSON_SQL = """'ran', (SELECT ge.event_json -> 'act' -> 'outcome' -> 'ran' FROM grammar_events ge
          WHERE ge.event_id = grammar_acts.close_event_id LIMIT 1)"""

# What the producers send as ran=False today (#4125), restated for rows closed before they sent it. Each producer
# writes its note from the same structured state it now reads (services/orion-hub/scripts/retro_watch.py _seated's
# no-seat branch; services/orion-durable-runs/app/run_acts.py run_could_not_run on status, last_error and attempt).
# Old rows say HarnessStepFailed where the producer now raises HarnessTurnNotRun; that subclass is picked when the
# runner's turn error code (TURN_NOT_RUN_ERRORS in harness_step.py) ends the message. A "workflow_deadline" row is
# left unsaid: the producer needs the run's attempt count, which the old close does not carry.
_DURABLE_NOT_RUN_CLASSES = ("HarnessTurnNotRun", "RpcNoListener", "RpcPublishedToNobody", "LeaseUnavailable")
_TURN_NOT_RUN_CODES = (":no_bus", ":rpc:RpcNoListener", ":rpc:RpcPublishedToNobody")
_RETRY_SKIPPED = "retry_skipped_insufficient_time: "


def replay_ran(row: dict[str, Any]) -> bool | None:
    """The row's ran: what the close event said, else what its producer would say today; None = not said."""
    if row.get("ran") is not None:
        return bool(row["ran"])
    if str(row.get("source") or "") != "producer":
        return None
    note = str(row.get("note") or "")
    if row.get("actor") == "hub.retro_watch" and note.startswith("look no_seat:"):
        return False
    if str(row.get("actor") or "").startswith("durable."):
        status, _, error = note.partition(": ")
        if status == "cancelled" and not error:
            return False
        if status == "failed":
            error = error[len(_RETRY_SKIPPED):] if error.startswith(_RETRY_SKIPPED) else error
            cls, _, rest = error.partition(": ")
            if cls in _DURABLE_NOT_RUN_CLASSES:
                return False
            if (cls == "HarnessStepFailed" and rest.startswith("harness_step_failed:")
                    and rest.endswith(_TURN_NOT_RUN_CODES)):
                return False
    return None

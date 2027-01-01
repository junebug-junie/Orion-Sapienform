"""Act ledger: persist act_opened / act_closed grammar events and grade closed acts.

Rung 2 of docs/superpowers/specs/2026-10-14-orion-thinking-architecture-design.md
("doing on one track"). Every act writes an efference copy (ActV1): what it
expects, opened BEFORE it runs; what happened, closed by act_id AFTER.

This module is the writer side, called by orion-sql-writer:

- ``apply_act_events``: persist opens/closes from the grammar stream into
  ``grammar_acts``. On open, the expectation's magnitude (``predicted``) is
  stamped from the current EffectPosterior, never typed by a producer.
- ``close_act``: one close. The first close wins (a late producer close after
  the horizon resolver already closed the act is ignored). A close is graded
  into the shared outcome tables -- one ``substrate_action_outcomes`` row
  plus the ``substrate_action_effect_posterior`` upsert, with the same two
  double-count guards the world settle scorer uses
  (orion/autonomy/world_settlement_store.py; L10 feedback retired 2026-11-04) -- and no new learner.
- ``resolve_due_acts``: the horizon resolver. ``juniper_replied`` acts are
  closed from the start time of Juniper's next turn (1 as soon as she starts a
  hub chat turn after the act -- even one that later errors -- 0 once the
  horizon passes without one; see _JUNIPER_REPLY_SQL). Producer-reported
  signals (``artifact_produced``) that pass their horizon unclosed are closed
  at 0 as ``expired``: the signal is "produced BY the horizon", so a missing
  close past it is a real 0, not a guess. ``juniper_answered`` acts (camera
  asks, attention patch 4a) are closed from their ``orion_ask`` row: Juniper's
  answer is 1, her dismissal or her silence at the ask's expiry 0 (``resolver``),
  and an ask Orion withdrew ``expired`` (orion/grammar/camera_ask_acts.py).

Two notions of "how wrong" live on a closed act, on purpose: ``error`` is the
outcome minus the ``predicted`` stamped at OPEN (what the act expected when it
started), while the posterior update uses the belief current at CLOSE (the
conjugate update must start from the latest belief). For long horizons
(outreach, 10 h) the two beliefs can differ.

``surprise_nats`` is set by ACT_SURPRISE (shared bet primitives Patch B,
docs/superpowers/specs/2026-11-25-shared-bet-primitives-design.md Primitive 3):
"surprisal" is -ln q(y), q = the p the act stated at open (``predicted``),
floored at 0.01; "kl" is the old Bayesian KL of the posterior update. Each
graded close writes which one in ``surprise_kind`` on grammar_acts and
substrate_action_outcomes. A graded close the clock wrote because no outcome was
reported keeps "kl" (outcome_unreported), and so does a close whose producer said the act
could not run (ActOutcomeV1.ran is False, #4125). A close that is not graded (void, unobservable,
not_graded) has neither.

All SQL is plain ``text()`` so the module runs on any SQLAlchemy session or
connection; the caller owns the transaction.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from sqlalchemy import text

from orion.autonomy.prediction import (
    EffectPosterior,
    act_dispatch_kind,
    cold_act_posterior,
    score_act_outcome,
)
from orion.autonomy.contrast import baseline_bin
from orion.prediction.surprisal import OUTCOME_Q_FLOOR, outcome_surprisal
from orion.regulation.juniper_turns import JUNIPER_INGRESS_PREDICATE, JUNIPER_TURN_PREDICATE
from orion.schemas.grammar import ActCostV2, ActExpectV1, ActOutcomeV1, ActV1, GrammarEventV1
from orion.grammar.act_cost_ids import (
    LATE_COST_ACTORS,
    READING_ACTOR,
    cost_correlation_ids,
    late_cost_actor,
    reading_hold_ids,
)
from orion.grammar.act_energy_fill import act_energy_cost
from orion.grammar.acts import ACT_NOTE_MAX, RESTING_VOID_NOTE
from orion.schemas.orion_someone import SOMEONE_ACTOR, SOMEONE_EVENT_REF
from orion.grammar.promise_acts import (
    EXPIRED_NOTE as PROMISE_EXPIRED_NOTE,
    PROMISE_SIGNAL,
    VOID_NOTE as PROMISE_VOID_NOTE,
    VOID_NOT_SAVED_NOTE as PROMISE_NOT_SAVED_NOTE,
    horizon_void_note,
    is_shadow_signal,
    is_void_note,
    parse_promise_ref,
    promise_condition,
    promise_void_kind,
    unsaved_reply_sql,
)
from orion.grammar.output_used import (
    ANY_OPEN_OUTPUT_USED_SQL,
    CHAT_QUIET_VOID_NOTE,
    DUE_OUTPUT_USED_SQL,
    OUTPUT_USED_SIGNAL,
    UNOBSERVABLE_NOTE,
    UNUSED_NOTE,
    UseEvidence,
    act_output_kinds,
    output_used_grade,
    producer_close_disposition,
    producer_close_note,
)
from orion.grammar.line_engagement import LINE_ACTOR, LINE_REPLY_WINDOW_SEC, line_grade, line_id_of
from orion.grammar.body_acts import (
    BODY_SIGNALS,
    EMBODIED_ACTION_FOR_ACT_SQL,
    EMBODIED_ACTION_PRESENT_SQL,
    MOTION_WITNESSED_SIGNAL,
    TRAVERSE_ACTOR,
    TRAVERSE_VERB,
    action_id_of,
    body_act_outcome,
)
from orion.grammar.reply_base_rate import ReplyBaseRate, juniper_reply_base_rate
from orion.grammar.reply_base_rate import applies as reply_base_rate_applies
from orion.regulation.juniper_turns import JUNIPER_INGRESS_PREDICATE

logger = logging.getLogger("orion.grammar.act_ledger")

ACT_EVENT_KINDS = frozenset({"act_opened", "act_closed"})

# What a graded act close writes as surprise_nats (shared bet primitives Patch B). A code constant, not an env
# flag, so no two closers can disagree; rollback is a one-line revert to "kl".
#   "surprisal": -ln q(y), q = the p stated at open, floored at OUTCOME_Q_FLOOR (one miss <= 4.6 nats).
#   "kl":        the Bayesian KL of the effect-posterior update (orion.autonomy.prediction.bayesian_surprise_nats).
ACT_SURPRISE = "surprisal"
ACT_SURPRISE_Q_FLOOR = OUTCOME_Q_FLOOR


def outcome_unreported(source: str, signal_id: str | None) -> bool:
    """True for a graded close the clock wrote because nobody reported an outcome (Orion's review of #4103,
    question 6): ``expired`` on any signal but ``output_used``. An expired output_used close is the resolver's
    own observation ("made, and nobody used it" -- orion/grammar/output_used.py); every other graded expired close
    is the horizon resolver's "no producer close within horizon" (live 10-20..12-01: all 147 graded expired closes).
    Promise and camera-ask expiries are never graded (close_act's not_graded)."""
    return source == "expired" and signal_id != OUTPUT_USED_SIGNAL


def act_surprise_nats(predicted: float, value: float, kl_nats: float, source: str = "producer",
                      signal_id: str | None = None, ran: bool | None = None) -> tuple[float, str]:
    """(surprise_nats, surprise_kind) for one graded close under ACT_SURPRISE.

    An unreported close (``outcome_unreported``) keeps the KL (kind 'kl') even under "surprisal": -ln q(y) of the
    clock's 0 would be a loud surprise about an outcome nobody saw. The grade itself (outcome row, posterior update)
    is unchanged. Every reader of outcome surprise (Prime hunger, GET /act/ledger) reads only kind 'surprisal', so
    these closes never wake anything. KL, not NULL: substrate_action_outcomes.surprise_nats is NOT NULL.

    A close whose producer said the act could not run (``ran is False``: no seat, deadline, cancel, failed harness
    turn; #4125) is treated the same way: the 0 stays as the grade, but a bet that never got to run is not a surprise
    about the world. ``ran`` None (not said) keeps today's behaviour."""
    if ACT_SURPRISE == "surprisal" and ran is not False and not outcome_unreported(source, signal_id):
        return outcome_surprisal(predicted, value >= 1.0, ACT_SURPRISE_Q_FLOOR), "surprisal"
    return kl_nats, "kl"

# How long past its horizon a producer-reported act may still be closed by its
# producer before the resolver records it as not produced. Covers bus + writer
# lag only (grammar batches flush in seconds); it is not a second horizon.
EXPIRY_GRACE_SEC = 120.0

# (start, end) -> how much of that span Orion's model host was powered down on purpose, 0 to 1 (orion/rest_mode). Set
# once by the process that owns the ledger (orion-sql-writer). Unset: rest is not consulted.
_REST_LOOKUP: Callable[[datetime, datetime], float] | None = None
# An act nobody closed in time is excused only when its host rested for this much of its window: a short rest inside a
# day-long window is not why nothing came of it.
REST_EXCUSES_SHARE = 0.5


def set_rest_lookup(lookup: Callable[[datetime, datetime], float] | None) -> None:
    global _REST_LOOKUP
    _REST_LOOKUP = lookup


def _rest_excuses(start: datetime | None, end: datetime, *, said_then: bool = False) -> bool:
    """Is rest why this act made nothing? ``said_then``: its producer said so at ``end``, so a rest at that moment is
    reason enough. False when nobody can say: the act is then graded as it always was."""
    if _REST_LOOKUP is None:
        return False
    try:
        return (said_then and _REST_LOOKUP(end, end) > 0.0) \
            or (start is not None and _REST_LOOKUP(_aware(start), end) >= REST_EXCUSES_SHARE)
    except Exception:  # noqa: BLE001 - a rest read must never cost a close
        logger.warning("act_ledger_rest_lookup_failed", exc_info=True)
        return False


# --- rung 3: bind an act to the workspace winner it answers, and close that loop ----------
#
# Thinking architecture rung 3 ("bind the winner to action"). An act whose actor answers a
# world-first workspace source is stamped, at open, with the winning loop it was opened under
# (``workspace_ref`` = the broadcast's selected open_loop_id), using the ONE binding rule the
# retired proposal layer also used (orion.autonomy.self_shed.bind_workspace_winner: an action was
# selected, the winner is <= 90 s old and held >= 2 ticks, and the attended ref is one this actor
# answers). When the act closes, Orion writes its own non-final ``acted`` verdict on that loop in
# ``attention_loop_outcome`` (actor='orion') with the act's outcome in features_at_close. Never
# ``resolved``/``dismissed``: those are terminal: they say the loop is closed, and acting on a
# loop does not close it (orion/substrate/attention/implicit_outcome.py TERMINAL_VERDICTS).
#
# Which actors answer which world source. One row, because it is the only pairing joined in the
# data rather than asserted: Juniper's chat activity (``world:chat``, and its substrate node) wins
# the workspace when she is busier than her own week, and Orion's reply is the act that answers it
# (live 2026-10-21: 11 of 20 hub.chat_reply acts opened while that winner was bindable).
# node:substrate.chat left 2026-11-13 (prediction error retired, step 6).
# Game company patch 4 (spec 2026-11-16 section 7, "Attention and action meet"): a game line answers someone
# playing. A line said while ``world:play`` holds the workspace is stamped with that loop, and its close writes
# Orion's non-final ``acted`` verdict on it. Never a verdict on a reading loop: the binding answers only the
# refs listed here.
ACT_ANSWERS_WORKSPACE_REFS: dict[str, tuple[str, ...]] = {
    "hub.chat_reply": ("world:chat",),
    "hub.retro_commentary": ("world:play",),
    # Body car (parent spec section 11.2 lock; the id is open decision #9, provisional world:body).
    "orion-body-runtime": ("world:body",),
}

_WORKSPACE_BINDING_ENABLED = True


def configure_act_workspace_binding(enabled: bool) -> None:
    """SQL_WRITER_ACT_WORKSPACE_BINDING_ENABLED. Off: no stamping, no Orion loop verdicts."""
    global _WORKSPACE_BINDING_ENABLED
    _WORKSPACE_BINDING_ENABLED = bool(enabled)


def act_workspace_binding_enabled() -> bool:
    return _WORKSPACE_BINDING_ENABLED


# Body car SHADOW (Phase 4 spec section 4.4, the parent spec's lock): ORION_BODY_TRAVERSE_POSTERIOR in sql-writer.
# Off (the shipped default): a traverse act still opens and closes with its value, but its close is not graded -- no
# substrate_action_outcomes row, no act:traverse posterior update, no surprise -- the same way a SHADOW_ACT_SIGNALS
# act is kept on the ledger and learned from by nothing. On only after (a) a measured horizon basis (median
# open -> resolver close over >= 20 Orion-issued drives) and (b) a live motion_witnessed witness.
_BODY_TRAVERSE_POSTERIOR_ENABLED = False


def configure_body_traverse_posterior(enabled: bool) -> None:
    """ORION_BODY_TRAVERSE_POSTERIOR. On: graded traverse closes update act:traverse."""
    global _BODY_TRAVERSE_POSTERIOR_ENABLED
    _BODY_TRAVERSE_POSTERIOR_ENABLED = bool(enabled)


def body_traverse_posterior_enabled() -> bool:
    return _BODY_TRAVERSE_POSTERIOR_ENABLED


# Newest broadcast row a car act may stamp. A stored ceiling, not a median read at bind time.
# Issue #3456 measured broadcast gaps at 37s, then 117s, then 138s. 360 covers that cluster
# and still refuses a row from a log that has been dead for hours.
_WORLD_BODY_STAMP_MAX_AGE_SEC = 360.0


def configure_world_body_stamp_max_age(seconds: float) -> None:
    """ATTENTION_WORLD_BODY_STAMP_MAX_AGE_SEC. The body actor's stamp window."""
    global _WORLD_BODY_STAMP_MAX_AGE_SEC
    _WORLD_BODY_STAMP_MAX_AGE_SEC = float(seconds)


def world_body_stamp_max_age_sec() -> float:
    return _WORLD_BODY_STAMP_MAX_AGE_SEC


def act_may_answer_loop(act: ActV1, outcome_note: str | None) -> bool:
    """May this close write Orion's ``acted`` verdict on the loop the act is bound to?

    Every actor but the body car: yes, as before. A body car traverse act: not while it is SHADOW, not from a
    void (censored) close, and never from motor_applied. motor_applied is the Uno acknowledging the setpoint
    it latched: the command path reporting on itself. Only a graded motion_witnessed close is evidence from
    outside that path, so it is the one traverse close that may say Orion acted on ``world:body``, and only
    once ORION_BODY_TRAVERSE_POSTERIOR is on (Orion's review of PR #4941, round 2, question 4)."""
    if act.verb != TRAVERSE_VERB:
        return True
    if not _BODY_TRAVERSE_POSTERIOR_ENABLED or is_void_note(outcome_note):
        return False
    return act.expect is not None and act.expect.signal_id == MOTION_WITNESSED_SIGNAL


_ENERGY_COST_ENABLED = True


def configure_act_energy_cost(enabled: bool) -> None:
    """SQL_WRITER_ACT_ENERGY_COST_ENABLED. Off: no wh_by_host/usd/heat_c_by_host fill on close."""
    global _ENERGY_COST_ENABLED
    _ENERGY_COST_ENABLED = bool(enabled)


_BROADCAST_AT_SQL = text(
    """
    SELECT log_id, generated_at,
           projection_json->>'selected_action_type' AS selected_action_type,
           projection_json->>'selected_open_loop_id' AS selected_open_loop_id,
           projection_json->'attended_node_ids' AS attended_node_ids,
           projection_json->>'dwell_ticks' AS dwell_ticks,
           projection_json->>'held_open_loop_id' AS held_open_loop_id,
           projection_json->'held_node_ids' AS held_node_ids,
           projection_json->>'held_since' AS held_since
      FROM substrate_attention_broadcast_log
     WHERE generated_at <= :at AND generated_at > :since
     ORDER BY generated_at DESC
     LIMIT 1
    """
)


def bind_act_to_workspace(
    conn: Any, *, actor: str, opened_at: datetime, lease_id: str | None = None,
) -> str | None:
    """The open_loop_id of the winner this act answers, or None. Reads the broadcast row current
    at ``opened_at`` (not "now": the writer may lag the act by seconds), so it is replayable."""
    refs = ACT_ANSWERS_WORKSPACE_REFS.get(actor)
    if not refs or not _WORKSPACE_BINDING_ENABLED:
        return None
    from orion.autonomy.self_shed import WINNER_MAX_AGE_SEC, bind_workspace_winner
    from orion.schemas.attention_candidate import WORLD_BODY_SOURCE_ID
    from orion.substrate.world_body_hold import hold_loop_id_from_row

    at = _aware(opened_at)
    # The car session is a hold beside the winner. It does not use the 90 second
    # contest window, dwell ticks, or selected_open_loop_id. One newest row only:
    # an empty newer row must not fall through to an older hold.
    if refs == (WORLD_BODY_SOURCE_ID,):
        row = conn.execute(
            _BROADCAST_AT_SQL,
            {"at": at, "since": at - timedelta(seconds=_WORLD_BODY_STAMP_MAX_AGE_SEC)},
        ).mappings().first()
        loop_id = hold_loop_id_from_row(
            row, opened_at=at, max_age_sec=_WORLD_BODY_STAMP_MAX_AGE_SEC,
            lease_id=lease_id,
        )
        if loop_id is None:
            generated = row.get("generated_at") if row is not None else None
            age = None
            if isinstance(generated, datetime):
                age = round((_aware(at) - _aware(generated)).total_seconds(), 1)
            nodes = row.get("held_node_ids") if row is not None else None
            if isinstance(nodes, str):
                try:
                    nodes = json.loads(nodes)
                except json.JSONDecodeError:
                    nodes = None
            row_lease = None
            if isinstance(nodes, list) and len(nodes) >= 2:
                row_lease = str(nodes[1])
            logger.info(
                "world_body_bind_miss actor=%s had_row=%s age_sec=%s generated_at=%s "
                "row_lease=%s act_lease=%s",
                actor,
                row is not None,
                age,
                generated.isoformat() if isinstance(generated, datetime) else None,
                row_lease,
                lease_id,
            )
        return loop_id
    row = conn.execute(_BROADCAST_AT_SQL, {"at": at, "since": at - timedelta(seconds=WINNER_MAX_AGE_SEC)}).mappings().first()
    if row is None:
        return None
    attended = row["attended_node_ids"]
    if isinstance(attended, str):
        attended = json.loads(attended)
    projection = {
        "selected_action_type": row["selected_action_type"],
        "selected_open_loop_id": row["selected_open_loop_id"],
        "generated_at": _aware(row["generated_at"]),
        "dwell_ticks": int(row["dwell_ticks"] or 0),
        "attended_node_ids": list(attended or []),
    }
    winner, _why = bind_workspace_winner(projection, broadcast_log_id=str(row["log_id"]), binds_to_nodes=refs, now=at)
    return None if winner is None else winner.open_loop_id


_LOOP_SALIENCE_SQL = text(
    """
    SELECT (ol->>'salience')::float
      FROM substrate_attention_broadcast_log l,
           jsonb_array_elements(l.projection_json->'frame'->'open_loops') ol
     WHERE l.generated_at >= :since AND l.generated_at <= :until AND ol->>'id' = :loop
     ORDER BY l.generated_at DESC
     LIMIT 1
    """
)


def write_orion_loop_outcome(conn: Any, *, loop_id: str, act: ActV1, value: float, error: float | None,
                             nats: float | None, source: str, opened_at: datetime | None,
                             closed_at: datetime, surprise_kind: str | None = None) -> str:
    """Orion's non-final ``acted`` verdict on the loop its act answered. Idempotent per act."""
    from orion.core.ids import stable_hash_id

    outcome_id = stable_hash_id("loopoutcome", [loop_id, "acted", "orion", act.act_id])
    from orion.autonomy.self_shed import WINNER_MAX_AGE_SEC

    # From the bound tick (up to 90 s before the open) to the close: the newest salience the loop had.
    start = _aware(opened_at) if opened_at is not None else _aware(closed_at) - timedelta(hours=24)
    since = start - timedelta(seconds=WINNER_MAX_AGE_SEC)
    salience = conn.execute(_LOOP_SALIENCE_SQL, {"since": since, "until": _aware(closed_at), "loop": loop_id}).scalar()
    # A car hold id is not in frame.open_loops, so this lookup misses. A miss
    # must not become salience 0.0: that number would read as a measured low,
    # and each lease would add its own theme. The posterior patch has to make
    # this lookup return a real salience before a traverse close can write a row.
    if act.verb == TRAVERSE_VERB and salience is None:
        logger.info("world_body_loop_outcome_skipped loop_id=%s act_id=%s", loop_id, act.act_id)
        return ""
    features = {
        "act_id": act.act_id, "actor": act.actor, "verb": act.verb,
        "signal_id": act.expect.signal_id if act.expect else None,
        "outcome_value": value, "outcome_source": source, "error": error, "surprise_nats": nats,
        "surprise_kind": surprise_kind,
        "opened_at": _aware(opened_at).isoformat() if opened_at is not None else None,
    }
    conn.execute(
        text(
            """
            INSERT INTO attention_loop_outcome
                (outcome_id, loop_id, theme_key, verdict, actor, note, salience_at_close,
                 weights_version, features_at_close, created_at)
            VALUES (:outcome_id, :loop_id, :loop_id, 'acted', 'orion', :note, :salience,
                    'gwt-coalition-v1', CAST(:features AS jsonb), :created_at)
            ON CONFLICT (outcome_id) DO NOTHING
            """
        ),
        {"outcome_id": outcome_id, "loop_id": loop_id,
         "note": f"{act.actor} {act.verb} closed {value:.0f} ({source})"[:500],
         "salience": max(0.0, min(1.0, float(salience or 0.0))),
         "features": json.dumps(features, default=str), "created_at": _aware(closed_at)},
    )
    return outcome_id


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(ts: datetime) -> datetime:
    return ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)


def _load_posterior_for_update(conn: Any, kind: str, actor: str, signal_id: str) -> EffectPosterior:
    # Seed the cold row first so FOR UPDATE always has a row to lock: without it two
    # concurrent first closes both read "no row", both compute n=1, and the
    # `posterior_n <` guard silently drops one observation.
    cold = cold_act_posterior()
    conn.execute(
        text(
            """
            INSERT INTO substrate_action_effect_posterior (
                dispatch_kind, target_id, signal_id, baseline_bin,
                posterior_mean, posterior_variance, posterior_n, updated_at
            ) VALUES (:k, :t, :s, 0, :pm, :pv, 0, now())
            ON CONFLICT (dispatch_kind, target_id, signal_id, baseline_bin) DO NOTHING
            """
        ),
        {"k": kind, "t": actor, "s": signal_id, "pm": cold.mean, "pv": cold.variance},
    )
    row = conn.execute(
        text(
            """
            SELECT posterior_mean, posterior_variance, posterior_n
              FROM substrate_action_effect_posterior
             WHERE dispatch_kind = :k AND target_id = :t AND signal_id = :s AND baseline_bin = 0
             FOR UPDATE
            """
        ),
        {"k": kind, "t": actor, "s": signal_id},
    ).first()
    if row is None:
        return cold_act_posterior()
    return EffectPosterior(mean=float(row[0]), variance=float(row[1]), n=int(row[2]))


def _load_posterior(conn: Any, kind: str, actor: str, signal_id: str) -> EffectPosterior:
    row = conn.execute(
        text(
            """
            SELECT posterior_mean, posterior_variance, posterior_n
              FROM substrate_action_effect_posterior
             WHERE dispatch_kind = :k AND target_id = :t AND signal_id = :s AND baseline_bin = 0
            """
        ),
        {"k": kind, "t": actor, "s": signal_id},
    ).first()
    if row is None:
        return cold_act_posterior()
    return EffectPosterior(mean=float(row[0]), variance=float(row[1]), n=int(row[2]))


def _open_params(event: GrammarEventV1, act: ActV1, *, stamp: EffectPosterior | None) -> dict[str, Any]:
    opened_at = _aware(event.observed_at or event.emitted_at)
    exp = act.expect
    horizon_at = opened_at + timedelta(seconds=exp.horizon_sec) if exp is not None else None
    return {
        "act_id": act.act_id,
        "parent_act_id": act.parent_act_id,
        "trace_id": event.trace_id,
        "level": act.level,
        "actor": act.actor,
        "verb": act.verb,
        "object_ref": act.object_ref,
        "test_before": act.test_before,
        "signal_id": exp.signal_id if exp else None,
        "direction": exp.direction if exp else None,
        "horizon_sec": exp.horizon_sec if exp else None,
        "expect_basis": exp.basis if exp else None,
        "predicted": stamp.mean if (exp and stamp) else None,
        "predicted_n": stamp.n if (exp and stamp) else None,
        "cold_start": (stamp.n == 0) if (exp and stamp) else None,
        "goal_ref": act.goal_ref,
        "workspace_ref": act.workspace_ref,
        "session_id": event.session_id,
        "correlation_id": event.correlation_id,
        "opened_at": opened_at,
        "horizon_at": horizon_at,
        "open_event_id": event.event_id,
        "cost_json": json.dumps(act.cost.model_dump(mode="json")) if act.cost else None,
        "now": _utc_now(),
    }


_INSERT_OPEN_SQL = text(
    """
    INSERT INTO grammar_acts (
        act_id, parent_act_id, trace_id, level, actor, verb, object_ref, test_before,
        signal_id, direction, horizon_sec, expect_basis, predicted, predicted_n, cold_start,
        goal_ref, workspace_ref, session_id, correlation_id, opened_at, horizon_at,
        open_event_id, cost_json, created_at, updated_at
    ) VALUES (
        :act_id, :parent_act_id, :trace_id, :level, :actor, :verb, :object_ref, :test_before,
        :signal_id, :direction, :horizon_sec, :expect_basis, :predicted, :predicted_n, :cold_start,
        :goal_ref, :workspace_ref, :session_id, :correlation_id, :opened_at, :horizon_at,
        :open_event_id, CAST(:cost_json AS jsonb), :now, :now
    )
    ON CONFLICT (act_id) DO UPDATE SET
        -- Only a close-before-open row (opened_at NULL) takes the open's fields.
        -- predicted is NOT overwritten: the close already graded against the
        -- belief current at close time and recorded that as predicted.
        parent_act_id = EXCLUDED.parent_act_id,
        -- A reply close can store the arm before the open arrives (issue #4882).
        -- The open still carries null. Keep the stored arm; take the open's only when the row has none.
        test_before = COALESCE(grammar_acts.test_before, EXCLUDED.test_before),
        session_id = COALESCE(grammar_acts.session_id, EXCLUDED.session_id),
        workspace_ref = COALESCE(grammar_acts.workspace_ref, EXCLUDED.workspace_ref),
        correlation_id = COALESCE(grammar_acts.correlation_id, EXCLUDED.correlation_id),
        opened_at = EXCLUDED.opened_at,
        horizon_at = EXCLUDED.horizon_at,
        open_event_id = EXCLUDED.open_event_id,
        updated_at = EXCLUDED.updated_at
     WHERE grammar_acts.opened_at IS NULL
    """
)


def _isolated(conn: Any, what: str, act_id: str, fn: Any, *, log_prefix: str = "act_workspace") -> Any:
    """Run a rung-3 side step in its own SAVEPOINT. The binding is a trace of the act: a failure
    (no broadcast table, a bad row) must never abort the act's own open or close, which share
    the caller's transaction. Returns None on failure."""
    nested = conn.begin_nested() if hasattr(conn, "begin_nested") else None
    try:
        out = fn()
        if nested is not None:
            nested.commit()
        return out
    except Exception:
        if nested is not None:
            nested.rollback()
        logger.warning("%s_%s_failed act_id=%s", log_prefix, what, act_id, exc_info=True)
        return None


_SESSION_LEASE_SQL = text(
    "SELECT orion_session_id FROM embodied_action WHERE action_id = :action_id"
)


def _act_session_lease(conn: Any, act: ActV1) -> str | None:
    """The move's session, when the action row is already in this transaction.

    A missing table must not abort the act open. No row means no lease to compare.
    """
    action_id = action_id_of(act.object_ref)
    if not action_id:
        return None
    nested = conn.begin_nested() if hasattr(conn, "begin_nested") else None
    try:
        if not conn.execute(EMBODIED_ACTION_PRESENT_SQL).scalar():
            if nested is not None:
                nested.commit()
            return None
        found = conn.execute(_SESSION_LEASE_SQL, {"action_id": action_id}).scalar()
        if nested is not None:
            nested.commit()
    except Exception:
        if nested is not None:
            nested.rollback()
        logger.info("world_body_lease_unread action_id=%s", action_id)
        return None
    if found in (None, ""):
        return None
    return str(found)


def _stamp_workspace(conn: Any, params: dict[str, Any], act: ActV1, event: GrammarEventV1) -> None:
    """Writer-stamped workspace_ref (rung 3), only when the producer left it unset."""
    if params.get("workspace_ref") or act.actor not in ACT_ANSWERS_WORKSPACE_REFS or not _WORKSPACE_BINDING_ENABLED:
        return
    lease_id = _act_session_lease(conn, act) if act.actor == TRAVERSE_ACTOR else None
    loop_id = _isolated(conn, "bind", act.act_id, lambda: bind_act_to_workspace(
        conn, actor=act.actor, opened_at=event.observed_at or event.emitted_at, lease_id=lease_id))
    if loop_id:
        params["workspace_ref"] = loop_id


def open_act(conn: Any, event: GrammarEventV1) -> None:
    act = event.act
    assert act is not None
    stamp = None
    if act.expect is not None:
        stamp = _load_posterior(conn, act_dispatch_kind(act.verb), act.actor, act.expect.signal_id)
    params = _open_params(event, act, stamp=stamp)
    _stamp_reply_base_rate(conn, params, act)
    _stamp_workspace(conn, params, act, event)
    conn.execute(_INSERT_OPEN_SQL, params)


def _reply_base_rate(conn: Any, act: ActV1, opened_at: datetime | None) -> ReplyBaseRate | None:
    """Juniper's base rate for an outreach act's time of day (#3392), or None (not an outreach
    ``juniper_replied`` act, the switch is off, too little history, or the read failed)."""
    exp = act.expect
    if exp is None or opened_at is None or not reply_base_rate_applies(act.actor, exp.signal_id):
        return None
    return _isolated(conn, "base_rate", act.act_id, lambda: juniper_reply_base_rate(
        conn, opened_at=_aware(opened_at), horizon_sec=float(exp.horizon_sec)), log_prefix="act_reply")


def _stamp_reply_base_rate(conn: Any, params: dict[str, Any], act: ActV1) -> None:
    """An outreach act's expectation is Juniper's base rate for its time of day, not the act cell's
    pooled mean: ``error`` then reads "more or less than usual for this hour" (#3392 option A)."""
    base = _reply_base_rate(conn, act, params.get("opened_at"))
    if base is not None:
        params["predicted"] = base.rate
        params["predicted_n"] = base.days
        params["cold_start"] = False


# --- body economy Patch A2: fill ActCostV2 on close ----------------------------------------------
#
# What the act spent, measured by the writer when the producer left it unset. Never 0 for
# "unknown": a field with no measurement stays None, and a cost with nothing measured stays NULL.
# Merge order: the close's own cost, then the cost stored at open, then the writer's fill.
# * seconds: closed_at - opened_at, for a PRODUCER close only (the producer reported when it
#   finished). A resolver or expired close is stamped at the horizon, so its wall time is the
#   act's own horizon_sec (a constant, not a measurement) or Juniper's reply latency: left None.
#   A close-before-open has no wall time either.
# * gpu_slot_s_by_lane: GPU pool lease time per lane for the act's turn. gpu_pool_events carries
#   the caller's turn_correlation_id on every lease; the act's correlation_id is that turn. A chat
#   reply's leases are released BEFORE its act opens (live 10-21: ~1 min), hence the lookback.
#   Each lease counts once (an expired-then-released lease carries held_ms twice: the max wins).
#   Known overcount: a durable-run hold and its child calls share one slot but are separate leases.
#   Live every correlation_id maps to one act; if several acts ever share a turn's correlation_id,
#   each is charged the whole turn's GPU time.
#   An act's cost ids are a LIST (orion/grammar/act_cost_ids.py): one id for every actor but reading,
#   whose leases carry its durable turns' ids, never the act's own (attention patch 3a). Reading's
#   act closes before its stage 2 runs, so its GPU cost is filled late (refill_late_costs).
GPU_COST_LOOKBACK_SEC = 3600.0
GPU_COST_CLOSE_GRACE_SEC = 120.0
_GPU_LEASES_FOR_TURN_SQL = text(
    """
    SELECT role, SUM(held_ms) AS held_ms FROM (
        SELECT lease_id, max(role) AS role, max(held_ms) AS held_ms
          FROM gpu_pool_events
         WHERE turn_correlation_id = ANY(:corrs)
           AND generated_at >= :since AND generated_at <= :until
           AND event IN ('released', 'expired', 'aborted')
           AND held_ms IS NOT NULL AND role IS NOT NULL
         GROUP BY lease_id
    ) leases
    GROUP BY role
    """
)


def _gpu_slot_seconds(conn: Any, corrs: list[str], since: datetime, until: datetime) -> dict[str, float] | None:
    """Slot-seconds per lane over every lease whose turn is one of ``corrs`` (each lease once)."""
    if not corrs:
        return None
    rows = conn.execute(_GPU_LEASES_FOR_TURN_SQL, {"corrs": list(corrs), "since": since, "until": until}).fetchall()
    out = {str(r[0]): round(float(r[1]) / 1000.0, 3) for r in rows if r[0] is not None and r[1] is not None}
    return out or None


def _stored_cost(raw: Any) -> dict[str, Any]:
    """grammar_acts.cost_json as stored at open (jsonb arrives decoded; a text double as str)."""
    if raw is None:
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return {}
    return {k: v for k, v in raw.items() if v is not None} if isinstance(raw, dict) else {}


def fill_close_cost(conn: Any, act: ActV1, *, opened_at: datetime | None, closed_at: datetime,
                    correlation_id: str | None, source: str = "producer",
                    stored: Any = None) -> ActCostV2 | None:
    """The act's cost: the close's own fields, then the fields stored at open, then every unset
    field the writer can measure. None when nothing is measured at all."""
    merged = _stored_cost(stored)
    close_cost = ActCostV2.from_any(act.cost)
    if close_cost is not None:
        merged.update({k: v for k, v in close_cost.model_dump().items() if v is not None})
    try:
        cost = ActCostV2(**merged)
    except Exception:  # noqa: BLE001 -- a malformed stored cost must not lose the close's own
        logger.warning("act_cost_stored_invalid act_id=%s", act.act_id, exc_info=True)
        cost = close_cost or ActCostV2()
    update: dict[str, Any] = {}
    if cost.seconds is None and opened_at is not None and source == "producer":
        wall = (closed_at - _aware(opened_at)).total_seconds()
        if wall >= 0:
            update["seconds"] = round(wall, 3)
    # An act that closes before its work ends (reading: stage 2 runs after the close) is filled
    # late, by refill_late_costs; a partial number here would read as the act's whole cost.
    late = late_cost_actor(act.actor)
    if cost.gpu_slot_s_by_lane is None and correlation_id and not late:
        anchor = _aware(opened_at) if opened_at is not None else closed_at
        lanes = _isolated(conn, "gpu", act.act_id, lambda: _gpu_slot_seconds(
            conn, [str(correlation_id)], anchor - timedelta(seconds=GPU_COST_LOOKBACK_SEC),
            closed_at + timedelta(seconds=GPU_COST_CLOSE_GRACE_SEC)), log_prefix="act_cost")
        if lanes:
            update["gpu_slot_s_by_lane"] = lanes
    # Energy, money and heat from the same leases (orion/grammar/act_energy_fill.py). Only when the
    # producer measured none of it; its own basis lines are kept beside the writer's.
    if _ENERGY_COST_ENABLED and cost.wh_by_host is None and correlation_id and not late:
        anchor = _aware(opened_at) if opened_at is not None else closed_at
        energy = _isolated(conn, "energy", act.act_id, lambda: act_energy_cost(
            conn, correlation_id=str(correlation_id),
            since=anchor - timedelta(seconds=GPU_COST_LOOKBACK_SEC),
            until=closed_at + timedelta(seconds=GPU_COST_CLOSE_GRACE_SEC)), log_prefix="act_cost")
        if energy:
            for field, basis_key in (("usd", "usd"), ("heat_c_by_host", "heat")):
                if getattr(cost, field) is not None:
                    energy.pop(field, None)
                    (energy.get("basis") or {}).pop(basis_key, None)  # not the writer's value
            if energy.get("basis"):
                energy["basis"] = {**energy["basis"], **(cost.basis or {})}
            update.update(energy)
    if update:
        cost = cost.model_copy(update=update)
    # basis is words about the other fields, not a measurement of its own.
    measured = any(v is not None for k, v in cost.model_dump().items() if k != "basis")
    return cost if measured else None


@dataclass(frozen=True)
class CloseResult:
    act_id: str
    closed: bool
    reason: str
    error: float | None = None
    surprise_nats: float | None = None
    outcome_row_id: int | None = None


def close_act(
    conn: Any,
    event: GrammarEventV1 | None,
    *,
    act: ActV1,
    outcome: ActOutcomeV1,
    close_event_id: str,
) -> CloseResult:
    """Close one act by act_id and grade it into L10. First close wins."""
    row = conn.execute(
        text(
            "SELECT closed_at, predicted, opened_at, horizon_at, workspace_ref, correlation_id, cost_json, "
            "signal_id "
            "FROM grammar_acts "
            "WHERE act_id = :a FOR UPDATE"
        ),
        {"a": act.act_id},
    ).first()
    if row is not None and row[0] is not None:
        return CloseResult(act.act_id, False, "already_closed")
    if row is None:
        # Close arrived before (or without) its open: create the row from the
        # close, which carries the same identity and expect.
        if event is None:
            return CloseResult(act.act_id, False, "no_open_row")
        stamp = None
        if act.expect is not None:
            stamp = _load_posterior(conn, act_dispatch_kind(act.verb), act.actor, act.expect.signal_id)
        params = _open_params(event, act, stamp=stamp)
        params["opened_at"] = None
        params["horizon_at"] = None
        params["open_event_id"] = None
        # No open time is known; the close is the closest moment the act is placed at.
        _stamp_workspace(conn, params, act, event)
        conn.execute(_INSERT_OPEN_SQL, params)
        predicted_at_open = stamp.mean if stamp else None
        workspace_ref = params.get("workspace_ref")
        opened_at_row = None
        correlation_id = params.get("correlation_id")
        stored_cost = None
        signal_at_open = params.get("signal_id")
    else:
        predicted_at_open = None if row[1] is None else float(row[1])
        workspace_ref = row[4]
        opened_at_row = row[2]
        correlation_id = row[5] or (event.correlation_id if event is not None else None)
        stored_cost = row[6]
        signal_at_open = row[7]

    value = float(outcome.value)
    observed_at = _aware(outcome.observed_at)
    if value == 0.0 and outcome.source == "producer" and _rest_excuses(opened_at_row, observed_at, said_then=True):
        # "Nothing made" while the body that makes it was powered down on purpose: censored, not a miss. This is the
        # one place every producer's close passes, so no organ has to know about rest to be graded fairly.
        outcome = outcome.model_copy(update={"note": f"{RESTING_VOID_NOTE}: {outcome.note or ''}"[:ACT_NOTE_MAX]})
    note = outcome.note or ""
    if signal_at_open == OUTPUT_USED_SIGNAL and outcome.source == "producer":
        # The producer can only say the output exists. Whether another organ used it is the resolver's
        # grade (orion/grammar/output_used.py): an "I made it" close leaves the act open; "nothing made"
        # is a real 0, graded now.
        if producer_close_disposition(value) == "defer":
            # Keep what the close knows: its cost (wall time to the producer's close, GPU, energy) and its
            # correlation_id (the experience link path). The resolver's later close starts from these.
            deferred_cost = fill_close_cost(conn, act, opened_at=opened_at_row, closed_at=observed_at,
                                            correlation_id=correlation_id, source="producer", stored=stored_cost)
            conn.execute(
                text("UPDATE grammar_acts SET correlation_id = COALESCE(correlation_id, :cid), "
                     "cost_json = COALESCE(CAST(:cost_json AS jsonb), cost_json), updated_at = :now "
                     "WHERE act_id = :a AND closed_at IS NULL"),
                {"cid": correlation_id,
                 "cost_json": json.dumps(deferred_cost.model_dump(mode="json")) if deferred_cost is not None else None,
                 "now": _utc_now(), "a": act.act_id})
            return CloseResult(act.act_id, False, "awaiting_use")
        value = 0.0
        note = producer_close_note(note)
    horizon_at = None if row is None or row[3] is None else _aware(row[3])
    if horizon_at is not None and observed_at > horizon_at and value == 1.0:
        # The expectation is "by the horizon". A success reported after it is a miss,
        # graded the same whether it lands inside the resolver's grace or after it.
        value = 0.0
        note = f"late:{(observed_at - horizon_at).total_seconds():.0f}s {note}"
    error = None
    nats = None
    surprise_kind = None
    outcome_row_id = None
    exp = act.expect
    # A camera ask Orion withdrew (attention patch 4a) is not a grade: no outcome row, no posterior update.
    # Neither is a void close (censored: no reply existed to keep a promise in), nor any act on a
    # shadow signal (orion/grammar/promise_acts.py SHADOW_ACT_SIGNALS: on the ledger, learned from by
    # nothing until #3531).
    not_graded = (exp is not None and ((exp.signal_id == "juniper_answered" and outcome.source == "expired")
                                       or is_shadow_signal(exp.signal_id) or is_void_note(outcome.note)
                                       or (act.verb == TRAVERSE_VERB and not _BODY_TRAVERSE_POSTERIOR_ENABLED)))
    # Outreach (#3392): the outcome row's baseline is Juniper's base rate for the act's time of day,
    # recomputed from days strictly before the open (the same number the open stamped as predicted).
    base = _reply_base_rate(conn, act, opened_at_row) if (exp is not None and not not_graded) else None
    if base is not None and (predicted_at_open is None or abs(predicted_at_open - base.rate) > 1e-9):
        # The open did not stamp this base rate (opened before the deploy or with the switch off, or its
        # read failed): keep the row's baseline and its prediction_error on the same expectation.
        base = None
    if base is not None and outcome.source == "resolver":
        note = f"{note}; {base.note()}" if note else base.note()
    if exp is not None and not not_graded:
        kind = act_dispatch_kind(act.verb)
        prior = _load_posterior_for_update(conn, kind, act.actor, exp.signal_id)
        predicted = predicted_at_open if predicted_at_open is not None else prior.mean
        posterior, kl_nats, _ = score_act_outcome(prior, value)
        nats, surprise_kind = act_surprise_nats(predicted, value, kl_nats, outcome.source, exp.signal_id,
                                                ran=outcome.ran)
        error = value - predicted
        if exp.direction == "increase":
            upheld = value == 1.0
        else:
            upheld = value == 0.0
        latency_ms = None
        if act.cost is not None and act.cost.seconds is not None:
            latency_ms = act.cost.seconds * 1000.0
        inserted = conn.execute(
            text(
                """
                INSERT INTO substrate_action_outcomes (
                    dispatch_id, dispatch_frame_id, feedback_frame_id,
                    dispatch_kind, target_id, signal_id, direction,
                    arm, baseline_bin, frame_dispatch_count,
                    observed_at, baseline, observed_after, observed_delta,
                    predicted_delta, prediction_error, surprise_nats, surprise_kind,
                    posterior_mean, posterior_variance, posterior_n,
                    co_predictors, latency_ms, claim_upheld
                ) VALUES (
                    :dispatch_id, :dispatch_frame_id, :feedback_frame_id,
                    :dispatch_kind, :target_id, :signal_id, :direction,
                    'dispatched', :baseline_bin, 1,
                    :observed_at, :baseline, :value, :delta,
                    :predicted, :error, :nats, :surprise_kind,
                    :pm, :pv, :pn,
                    0, :latency_ms, :upheld
                )
                ON CONFLICT (dispatch_id, signal_id, dispatch_frame_id) DO NOTHING
                RETURNING id
                """
            ),
            {
                "dispatch_id": act.act_id,
                "dispatch_frame_id": f"act:{act.act_id}",
                "feedback_frame_id": close_event_id,
                "dispatch_kind": kind,
                "target_id": act.actor,
                "signal_id": exp.signal_id,
                "direction": exp.direction,
                "observed_at": observed_at,
                "value": value,
                "baseline": base.rate if base is not None else 0.0,
                "baseline_bin": baseline_bin(base.rate) if base is not None else 0,
                "delta": value - base.rate if base is not None else value,
                "predicted": predicted,
                "error": error,
                "nats": nats,
                "surprise_kind": surprise_kind,
                "pm": posterior.mean,
                "pv": posterior.variance,
                "pn": posterior.n,
                "latency_ms": latency_ms,
                "upheld": upheld,
            },
        ).first()
        if inserted is not None:
            outcome_row_id = int(inserted[0])
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_action_effect_posterior (
                        dispatch_kind, target_id, signal_id, baseline_bin,
                        posterior_mean, posterior_variance, posterior_n, updated_at
                    ) VALUES (:k, :t, :s, 0, :pm, :pv, :pn, now())
                    ON CONFLICT (dispatch_kind, target_id, signal_id, baseline_bin)
                    DO UPDATE SET
                        posterior_mean = EXCLUDED.posterior_mean,
                        posterior_variance = EXCLUDED.posterior_variance,
                        posterior_n = EXCLUDED.posterior_n,
                        updated_at = now()
                     WHERE substrate_action_effect_posterior.posterior_n < EXCLUDED.posterior_n
                    """
                ),
                {"k": kind, "t": act.actor, "s": exp.signal_id,
                 "pm": posterior.mean, "pv": posterior.variance, "pn": posterior.n},
            )
        if predicted_at_open is None:
            conn.execute(
                text("UPDATE grammar_acts SET predicted = :p, predicted_n = :n, cold_start = :c WHERE act_id = :a"),
                {"p": predicted, "n": prior.n, "c": prior.n == 0, "a": act.act_id},
            )

    # A promise costs nothing of its own: its GPU and energy are the promising reply's, already on the
    # reply's act (same correlation id), and its wall time is days of waiting, not work.
    # An output_used act's cost was filled when its producer closed (the deferral above); the resolver's
    # close is a day later, and a fill now would charge GPU leases out to the horizon. Keep the stored cost.
    resolver_close_of_used = signal_at_open == OUTPUT_USED_SIGNAL and outcome.source != "producer"
    cost = None if (exp is not None and exp.signal_id == PROMISE_SIGNAL) else None if resolver_close_of_used else fill_close_cost(
        conn, act, opened_at=opened_at_row, closed_at=observed_at,
        correlation_id=correlation_id, source=outcome.source, stored=stored_cost)
    conn.execute(
        text(
            """
            UPDATE grammar_acts SET
                outcome_value = :value, outcome_source = :source, outcome_note = :note,
                error = :error, surprise_nats = :nats, surprise_kind = :surprise_kind, outcome_row_id = :row_id,
                closed_at = :closed_at, close_event_id = :close_event_id,
                cost_json = COALESCE(CAST(:cost_json AS jsonb), cost_json),
                updated_at = :now
             WHERE act_id = :act_id AND closed_at IS NULL
            """
        ),
        {
            "value": value,
            "source": outcome.source,
            "note": note[:ACT_NOTE_MAX],
            "error": error,
            "nats": nats,
            "surprise_kind": surprise_kind,
            "row_id": outcome_row_id,
            "closed_at": observed_at,
            "close_event_id": close_event_id,
            "cost_json": json.dumps(cost.model_dump(mode="json")) if cost is not None else None,
            "now": _utc_now(),
            "act_id": act.act_id,
        },
    )
    if (workspace_ref and _WORKSPACE_BINDING_ENABLED and act.actor in ACT_ANSWERS_WORKSPACE_REFS
            and act_may_answer_loop(act, outcome.note)):
        # Same transaction as the close, in its own savepoint: the act and Orion's verdict on its
        # loop land together, and a failed verdict never loses the close.
        _isolated(conn, "loop_outcome", act.act_id, lambda: write_orion_loop_outcome(
            conn, loop_id=str(workspace_ref), act=act, value=value, error=error, nats=nats,
            source=outcome.source, opened_at=opened_at_row, closed_at=observed_at, surprise_kind=surprise_kind))
    return CloseResult(act.act_id, True, "closed", error=error, surprise_nats=nats, outcome_row_id=outcome_row_id)


def apply_act_events(conn: Any, events: list[GrammarEventV1]) -> int:
    """Persist act events in stream order. Returns how many were applied.

    A bad act never poisons the batch: each is applied inside a SAVEPOINT
    when the connection supports one, and a failure is logged with its act_id.
    """
    applied = 0
    for event in events:
        if event.event_kind not in ACT_EVENT_KINDS or event.act is None:
            continue
        nested = conn.begin_nested() if hasattr(conn, "begin_nested") else None
        try:
            if event.event_kind == "act_opened":
                open_act(conn, event)
            else:
                assert event.act.outcome is not None
                close_act(conn, event, act=event.act, outcome=event.act.outcome, close_event_id=event.event_id)
            if nested is not None:
                nested.commit()
            applied += 1
        except Exception:
            if nested is not None:
                nested.rollback()
            logger.exception("act_event_failed act_id=%s kind=%s", event.act.act_id, event.event_kind)
    return applied


# --- horizon resolver ------------------------------------------------------

# "Did Juniper answer by the horizon" is read from when her next turn STARTED, not
# from chat_history_log.created_at: that row is written only after Orion finishes
# answering (live 2026-10-16: 1 to 41 minutes after she sent the turn) and never for
# a turn that errored, so a turn she sent before the horizon read 0. Two arms:
#
# 1. A logged Juniper turn (canonical JUNIPER_TURN_PREDICATE: non-empty prompt, not
#    unsolicited outreach), started at its hub ingress hop when one was recorded,
#    else at its row's created_at (non-unified hub paths record no ingress). That
#    fallback keeps the old limits for those turns only: one sent before the act
#    but logged after it still counts, and a slow one can still miss the horizon.
# 2. A Juniper ingress hop with no logged row needed (JUNIPER_INGRESS_PREDICATE):
#    the turn she sent that errored, or whose reply is still being written.
#
# A durable chat message has one ingress hop per attempt, each under the attempt's own id and at the attempt's own
# start. Its hop's raw names the message and when she sent it (issue #5669), and those two are what is compared here:
# a retry is not her writing again, and a message sent before the act is no answer to it.
#
# Both clocks are naive timestamps on the server's own clock, compared in the
# server's TimeZone. The act's own turn is excluded by correlation_id, otherwise a
# chat reply would always "see" its own turn. The ingress window scan is
# MATERIALIZED on purpose: it reads only (stage, seq, ts), and raw is tested by a
# primary-key probe on the in-window hops only, so the wide raw jsonb of every
# hop in the table is never detoasted (live: 7.6 s with the raw test inline,
# 0.18 s like this, cockpit_turn_sighting at 40k rows / 1.7 GB).
#
# One hop whose sent_at is not an ISO time would throw for the whole statement, so for every due act: such a hop
# counts from its own start.
_ISO_TIME = (r"^[1-9]\d{3}-((0[13578]|1[02])-(0[1-9]|[12]\d|3[01])|(0[469]|11)-(0[1-9]|[12]\d|30)|02-(0[1-9]|[12]\d))"
             r"T([01]\d|2[0-3]):[0-5]\d:[0-5]\d(\.\d+)?(Z|[+-](0\d|1[0-4]):[0-5]\d)$")


def _sent_at_sql(raw: str) -> str:
    return f"CASE WHEN {raw}->>'sent_at' ~ '{_ISO_TIME}' THEN ({raw}->>'sent_at')::timestamptz END"


_SENT_AT = f"coalesce(({_sent_at_sql('i.raw')}) AT TIME ZONE current_setting('TimeZone'), i.ts)"
_JUNIPER_REPLY_SQL = text(
    f"""
    WITH bounds AS (
        SELECT CAST(:opened_at AS timestamptz) AT TIME ZONE current_setting('TimeZone') AS lo,
               CAST(:horizon_at AS timestamptz) AT TIME ZONE current_setting('TimeZone') AS hi
    ),
    window_ingress AS MATERIALIZED (
        SELECT s.correlation_id, s.ts
          FROM cockpit_turn_sighting s, bounds b
         WHERE s.stage = 'ingress' AND s.seq = 0 AND s.ts > b.lo AND s.ts <= b.hi
    ),
    starts AS (
        SELECT coalesce(
                   (SELECT {_SENT_AT} FROM cockpit_turn_sighting i
                     WHERE i.correlation_id = coalesce(h.reply_turn_id, h.correlation_id)
                       AND i.stage = 'ingress' AND i.seq = 0),
                   h.created_at) AS started_at,
               h.correlation_id
          FROM (SELECT correlation_id, reply_turn_id, created_at FROM chat_history_log
                 WHERE {JUNIPER_TURN_PREDICATE}
                   AND created_at > (SELECT lo FROM bounds)) h
        UNION ALL
        SELECT {_SENT_AT} AS started_at, coalesce(i.raw->>'chat_correlation_id', w.correlation_id) AS correlation_id
          FROM window_ingress w
         CROSS JOIN LATERAL (SELECT raw, ts FROM cockpit_turn_sighting
                              WHERE correlation_id = w.correlation_id AND {JUNIPER_INGRESS_PREDICATE} LIMIT 1) i
    )
    SELECT min(started_at) AT TIME ZONE current_setting('TimeZone')
      FROM starts, bounds b
     WHERE started_at > b.lo AND started_at <= b.hi
       AND coalesce(correlation_id, '') <> coalesce(:correlation_id, '')
    """
)

# The stored promise an act's ref points at (harness_turn_trace:<corr>#promises_made[<i>]): one
# primary-key probe. Read only for a promise act at its horizon (#3595 settle classes).
_PROMISE_ITEM_SQL = text(
    "SELECT run_artifact -> 'reflection' -> 'promises_made' -> CAST(:i AS int) AS item "
    "FROM harness_turn_trace WHERE correlation_id = :c"
)

# Did any judged reply inside the act's window list this act's condition as met (#3595 option b)? The
# window scan reads only (created_at) and is MATERIALIZED, so the wide run_artifact jsonb is detoasted
# only for the in-window rows (live 2026-11-18: ~690 rows in 72 h of 8.8k; the unscoped jsonb filter
# was a 1.4 s seq scan). created_at is naive on the server's clock, like _JUNIPER_REPLY_SQL.
_CONDITION_MET_SQL = text(
    """
    WITH bounds AS (
        SELECT CAST(:opened_at AS timestamptz) AT TIME ZONE current_setting('TimeZone') AS lo,
               CAST(:horizon_at AS timestamptz) AT TIME ZONE current_setting('TimeZone') AS hi
    ),
    window_turns AS MATERIALIZED (
        SELECT t.correlation_id
          FROM harness_turn_trace t, bounds b
         WHERE t.created_at > b.lo AND t.created_at <= b.hi
    )
    SELECT 1 FROM harness_turn_trace t
     WHERE t.correlation_id IN (SELECT correlation_id FROM window_turns)
       AND coalesce(t.chat_correlation_id, t.correlation_id) <> coalesce(:correlation_id, '')
       AND jsonb_typeof(t.run_artifact -> 'reflection' -> 'promise_conditions_met') = 'array'
       AND (t.run_artifact -> 'reflection' -> 'promise_conditions_met') ? :act_id
     LIMIT 1
    """
)


def _promise_item(conn: Any, test_before: str | None, unread: dict[str, int] | None = None) -> dict | None:
    """The stored promise item, or None (no ref, no row, index past the end, a read error). A read error
    runs in its own savepoint so it cannot abort the resolver's transaction; None reads as the v1 rule."""
    parsed = parse_promise_ref(str(test_before or ""))
    if parsed is None:
        return None
    nested = conn.begin_nested() if hasattr(conn, "begin_nested") else None
    try:
        raw = conn.execute(_PROMISE_ITEM_SQL, {"c": parsed[0], "i": parsed[1]}).scalar()
        if nested is not None:
            nested.commit()
    except Exception:  # noqa: BLE001
        if nested is not None:
            nested.rollback()
        logger.warning("promise_item_unread ref=%s", test_before)
        if unread is not None:
            unread["item"] = unread.get("item", 0) + 1
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    return raw if isinstance(raw, dict) else None


_REPLY_NOT_SAVED_SQL = text(f"SELECT {unsaved_reply_sql(':c')}")


def _reply_not_saved(conn: Any, test_before: str | None, unread: dict[str, int] | None = None) -> bool:
    """Whether the reply that made this promise was refused or replaced, so Juniper was never told it (issue #5699).
    A read error reads as saved: the v1 rule."""
    parsed = parse_promise_ref(str(test_before or ""))
    if parsed is None:
        return False
    nested = conn.begin_nested() if hasattr(conn, "begin_nested") else None
    try:
        hit = conn.execute(_REPLY_NOT_SAVED_SQL, {"c": parsed[0]}).scalar()
        if nested is not None:
            nested.commit()
        return hit is True
    except Exception:  # noqa: BLE001
        if nested is not None:
            nested.rollback()
        logger.warning("promise_reply_unread ref=%s", test_before)
        if unread is not None:
            unread["reply"] = unread.get("reply", 0) + 1
        return False


def _condition_met(conn: Any, act_id: str, *, opened_at: datetime, horizon_at: datetime,
                   correlation_id: str | None, unread: dict[str, int] | None = None) -> bool:
    """Whether a judged reply inside the window listed this act in promise_conditions_met. A read error
    reads as MET (fail toward the v1 rule: a graded close, never a silent not-due)."""
    nested = conn.begin_nested() if hasattr(conn, "begin_nested") else None
    try:
        hit = conn.execute(_CONDITION_MET_SQL, {"opened_at": opened_at, "horizon_at": horizon_at,
                                                "correlation_id": correlation_id, "act_id": act_id}).scalar()
        if nested is not None:
            nested.commit()
        return hit is not None
    except Exception:  # noqa: BLE001
        if nested is not None:
            nested.rollback()
        logger.warning("promise_condition_unread act_id=%s", act_id)
        if unread is not None:
            unread["condition"] = unread.get("condition", 0) + 1
        return True


_DUE_SQL = text(
    """
    SELECT act_id, level, actor, verb, signal_id, direction, horizon_sec, expect_basis,
           opened_at, horizon_at, correlation_id, test_before, object_ref
      FROM grammar_acts
     WHERE closed_at IS NULL AND opened_at IS NOT NULL AND signal_id IS NOT NULL
       AND signal_id <> 'output_used'
       AND (signal_id IN ('juniper_replied', 'juniper_answered', 'motor_applied', 'motion_witnessed')
            OR horizon_at < :expired_before)
     ORDER BY opened_at
     LIMIT :limit
    """
)


@dataclass(frozen=True)
class ResolveSummary:
    examined: int
    closed_replied: int
    closed_not_replied: int
    closed_expired: int
    recovered_producer_closes: int = 0
    # juniper_answered (camera asks, attention patch 4a): graded by Juniper's answer or silence / withdrawn.
    closed_asks_graded: int = 0
    closed_asks_withdrawn: int = 0
    # promise_kept (intention ledger D2): no keep by the horizon. void = Juniper wrote no chat turn in it.
    closed_promises_expired: int = 0
    closed_promises_void: int = 0
    # Of closed_promises_void, the settle-class voids (#3595): a condition never met, a run-class
    # promise, an abstention. The rest of closed_promises_void are "Juniper wrote no chat turn".
    closed_promises_not_due: int = 0
    closed_promises_not_chat: int = 0
    closed_promises_absence_unchecked: int = 0
    # The reply that made it was never the saved one (issue #5699). Also of closed_promises_void.
    closed_promises_reply_not_saved: int = 0
    promise_reply_unread: int = 0
    # Read errors on the settle-class path (each falls back: an unread item -> the v1 rule, an unread
    # condition scan -> "met", i.e. graded). Counted so a silent fallback shows in the resolver's summary.
    promise_item_unread: int = 0
    promise_condition_unread: int = 0
    # output_used (act consequence bets, orion/grammar/output_used.py): used by another organ / observable
    # but unused at the horizon / unobservable (void, not graded) / chat-quiet void (issue #4295).
    closed_output_used: int = 0
    closed_output_unused: int = 0
    closed_output_unobservable: int = 0
    closed_output_chat_quiet: int = 0
    closed_output_no_output: int = 0
    output_used_registry_unread: int = 0
    # Body car traverse acts (orion/grammar/body_acts.py): graded from embodied_action / censored (void, not graded).
    closed_body_graded: int = 0
    closed_body_void: int = 0
    # Nobody closed it, and Orion's model host was resting in its window (void, not graded).
    closed_resting_void: int = 0


def _body_outcome(conn: Any, row: Any, now: datetime, opened_at: datetime, horizon_at: datetime) -> ActOutcomeV1 | None:
    """A traverse act's close from its action's embodied_action row (None: wait). No table (migration not applied)
    or no action id reads as "no row": the act waits to its horizon, then closes censored, never a false 0."""
    action_id = action_id_of(row.get("object_ref"))
    found = None
    if action_id and conn.execute(EMBODIED_ACTION_PRESENT_SQL).scalar():
        found = conn.execute(EMBODIED_ACTION_FOR_ACT_SQL, {"action_id": action_id}).mappings().first()
    return body_act_outcome(row["signal_id"], found, horizon_at=horizon_at, now=now)


# A camera ask's act is graded from its orion_ask row (orion/grammar/camera_ask_acts.py ask_grade):
# Juniper's answer, her dismissal, or her silence at the ask's expiry.
_ASK_STATE_SQL = text(
    "SELECT status, answer_detail, answered_at, expires_at FROM orion_ask WHERE ask_id = :a"
)


_LINE_ROW_SQL = text(
    "SELECT thumb, thumb_by, thumb_at, replied_at, replied_by FROM retro_line WHERE line_id = :line_id"
)


def _line_outcome(conn: Any, row: Any, now: datetime, unread: dict[str, int]) -> ActOutcomeV1 | None:
    """The grade of a Juniper-stated game line's act once its horizon has passed (``line_grade``). The line row
    and the reply read each run in a savepoint: a missing ``retro_line`` table (a database before the game
    company migrations) is an unread row, retried next tick, never a 0."""
    horizon_at = _aware(row["horizon_at"])
    if now < horizon_at:
        return None
    opened_at = _aware(row["opened_at"])
    line_id = line_id_of(row.get("test_before"))
    nested = conn.begin_nested() if hasattr(conn, "begin_nested") else None
    try:
        line = conn.execute(_LINE_ROW_SQL, {"line_id": line_id}).mappings().first() if line_id else None
        turn = conn.execute(_JUNIPER_REPLY_SQL, {
            "opened_at": opened_at, "horizon_at": opened_at + timedelta(seconds=LINE_REPLY_WINDOW_SEC),
            "correlation_id": row["correlation_id"]}).scalar()
        if nested is not None:
            nested.commit()
    except Exception:  # noqa: BLE001
        if nested is not None:
            nested.rollback()
        logger.warning("line_engagement_unread act_id=%s", row["act_id"])
        unread["line"] = unread.get("line", 0) + 1
        return None
    grade = line_grade(dict(line) if line is not None else None, opened_at=opened_at, horizon_at=horizon_at,
                       now=now, juniper_turn_at=turn)
    if grade is None:
        return None
    return ActOutcomeV1(value=grade.value, observed_at=grade.observed_at, source=grade.source,  # type: ignore[arg-type]
                        note=grade.note)


def _ask_outcome(conn: Any, row: Any, now: datetime) -> ActOutcomeV1 | None:
    from orion.grammar.camera_ask_acts import ask_grade

    ask = conn.execute(_ASK_STATE_SQL, {"a": row["correlation_id"]}).mappings().first()
    grade = ask_grade(dict(ask) if ask is not None else None, now=now, horizon_at=_aware(row["horizon_at"]))
    if grade is None:
        return None
    return ActOutcomeV1(value=grade.value, observed_at=grade.observed_at, source=grade.source,  # type: ignore[arg-type]
                        note=grade.note)


_SOMEONE_STORED_SQL = text("SELECT stored_at, refused FROM orion_someone_event WHERE event_id = :id")
SOMEONE_UNSEEN_NOTE = "void:not_seen what Orion said about somebody was sent and is not in orion_someone_event (censored, not graded)"


def _someone_outcome(conn: Any, row: Any, horizon_at: datetime) -> ActOutcomeV1:
    """``dig someone`` closes its own act when it saw the row, and leaves it open when it did not. Here the row is looked for once more. It is
    there: done, however late the writer was. It is not there, or can not be read: unknown, never a 0 of Orion's."""
    nested = conn.begin_nested() if hasattr(conn, "begin_nested") else None
    try:
        found = conn.execute(_SOMEONE_STORED_SQL, {"id": str(row.get("test_before") or "").removeprefix(SOMEONE_EVENT_REF)}).mappings().first()
        if nested is not None:
            nested.commit()
    except Exception:  # noqa: BLE001 -- no such table
        if nested is not None:
            nested.rollback()
        logger.warning("someone_event_unread act_id=%s", row["act_id"])
        found = None
    if found is None:
        return ActOutcomeV1(value=0.0, observed_at=horizon_at, source="expired", note=SOMEONE_UNSEEN_NOTE)
    at = min(_aware(found["stored_at"]), horizon_at)
    if found["refused"]:
        return ActOutcomeV1(value=0.0, observed_at=at, source="resolver", note="stored, and could not be done; seen after the turn", ran=False)
    return ActOutcomeV1(value=1.0, observed_at=at, source="resolver", note="stored; seen after the turn")


_ASK_ACTS_SQL = text(
    """
    SELECT act_id, level, actor, verb, signal_id, direction, horizon_sec, expect_basis,
           opened_at, horizon_at, correlation_id
      FROM grammar_acts
     WHERE act_id = ANY(:ids) AND closed_at IS NULL AND opened_at IS NOT NULL AND signal_id = 'juniper_answered'
     ORDER BY opened_at
    """
)


def resolve_ask_acts(conn: Any, act_ids: list[str], *, now: datetime | None = None,
                     commit: Any = None) -> tuple[int, int]:
    """Close the given open camera-ask acts whose ask is settled (the back-fill uses this; the
    horizon resolver closes the same acts by the same rule). Returns (graded, withdrawn)."""
    now = _aware(now or _utc_now())
    graded = withdrawn = 0
    for row in conn.execute(_ASK_ACTS_SQL, {"ids": list(act_ids)}).mappings().all():
        outcome = _ask_outcome(conn, row, now)
        if outcome is None:
            continue
        if _one_close(conn, commit, None, _act_from_row(row), outcome, f"resolver:{row['act_id']}"):
            if outcome.source == "expired":
                withdrawn += 1
            else:
                graded += 1
    return graded, withdrawn


def _act_from_row(row: Any) -> ActV1:
    return ActV1(
        act_id=row["act_id"],
        level=row["level"],
        actor=row["actor"],
        verb=row["verb"],
        expect=ActExpectV1(
            signal_id=row["signal_id"],
            direction=row["direction"] or "increase",
            horizon_sec=float(row["horizon_sec"]),
            basis=row["expect_basis"] or "unknown",
        ),
    )


_PERSISTED_CLOSE_SQL = text(
    """
    SELECT event_json FROM grammar_events
     WHERE trace_id = :trace_id AND event_kind = 'act_closed'
     ORDER BY created_at, event_id
     LIMIT 1
    """
)


def _persisted_close(conn: Any, act_id: str) -> GrammarEventV1 | None:
    """A producer close that reached grammar_events but never reached grammar_acts.

    That happens when the close's act-ledger savepoint lost a lock fight (deadlock,
    lock timeout) or the close was shed and replayed late: the event row is
    committed, and the fresh-only rule means nothing re-applies it. Checked before
    any expiry so a real report is never overwritten by a 0.
    """
    raw = conn.execute(_PERSISTED_CLOSE_SQL, {"trace_id": f"act:{act_id}"}).scalar()
    if raw is None:
        return None
    try:
        payload = raw if isinstance(raw, dict) else json.loads(raw)
        event = GrammarEventV1.model_validate(payload)
    except Exception:  # noqa: BLE001
        logger.warning("act_persisted_close_unparseable act_id=%s", act_id)
        return None
    return event if event.act is not None and event.act.outcome is not None else None


def _one_close(conn: Any, commit: Any, event: GrammarEventV1 | None, act: ActV1,
               outcome: ActOutcomeV1, close_event_id: str) -> bool:
    """One close in its own savepoint, then commit (if given) so no locks outlive it."""
    nested = conn.begin_nested() if hasattr(conn, "begin_nested") else None
    try:
        result = close_act(conn, event, act=act, outcome=outcome, close_event_id=close_event_id)
        if nested is not None:
            nested.commit()
        if commit is not None:
            commit()
        return bool(result.closed)
    except Exception:
        if nested is not None:
            nested.rollback()
        logger.exception("act_resolve_failed act_id=%s", act.act_id)
        return False


# issue #4295: did Juniper start a chat turn in (opened_at, horizon_at]? Ingress hop clock, not
# chat_history_log.created_at (that row lands after the reply). False → quiet void instead of unused.
# Returns (in_window, ever_had_ingress). ever_had_ingress=False → treat as unread (empty catalog /
# test fixture), never void-by-accident. Bound casts stay timestamptz; resolver sessions use UTC
# (sql-writer). Probe runs in a SAVEPOINT via _isolated so a missing table cannot abort the close.
_JUNIPER_CHAT_IN_WINDOW_SQL = text(
    f"""
    SELECT
      EXISTS (
        SELECT 1 FROM cockpit_turn_sighting
         WHERE {JUNIPER_INGRESS_PREDICATE}
           AND ts > CAST(:opened AS timestamptz)
           AND coalesce({_sent_at_sql('raw')}, CAST(ts AS timestamptz)) > CAST(:opened AS timestamptz)
           AND ts <= CAST(:horizon AS timestamptz)
      ) AS in_window,
      EXISTS (
        SELECT 1 FROM cockpit_turn_sighting
         WHERE {JUNIPER_INGRESS_PREDICATE}
      ) AS ever_had
    """
)


def _juniper_chat_in_window(conn: Any, *, opened_at: datetime | None, horizon_at: datetime,
                            act_id: str) -> bool | None:
    """True/False when the ingress table has history; None when unread / empty / error (keep unused)."""
    if opened_at is None:
        return None

    def _probe() -> bool | None:
        row = conn.execute(
            _JUNIPER_CHAT_IN_WINDOW_SQL,
            {"opened": _aware(opened_at), "horizon": _aware(horizon_at)},
        ).mappings().first()
        if row is None or not row["ever_had"]:
            return None
        return bool(row["in_window"])

    return _isolated(conn, "chat_window", act_id, _probe, log_prefix="output_used")


def _resolve_output_used(conn: Any, *, now: datetime, limit: int, commit: Any) -> dict[str, int]:
    """Close open ``output_used`` acts that another organ used, or whose horizon (+ grace) passed."""
    counts = {"examined": 0, "used": 0, "unused": 0, "unobservable": 0, "chat_quiet": 0, "resting": 0,
              "no_output": 0, "registry_unread": 0}
    # Cheap gate on grammar_acts alone: no open output_used act (every sweep until a family switches in
    # Patch 1b) means the experience joins never run.
    if conn.execute(ANY_OPEN_OUTPUT_USED_SQL).first() is None:
        return counts
    try:
        from orion.integration.organs import load_organs

        registry = load_organs()
        kinds = act_output_kinds(registry.raw, registry.organ_of)
    except Exception:  # noqa: BLE001 -- without the registry no act can be matched to its output: grade nothing
        logger.exception("output_used_registry_unread")
        counts["registry_unread"] = 1
        return counts
    rows = conn.execute(
        DUE_OUTPUT_USED_SQL,
        {"expired_before": now - timedelta(seconds=EXPIRY_GRACE_SEC), "limit": limit, **kinds.params()},
    ).mappings().all()
    for row in rows:
        counts["examined"] += 1
        # A producer nothing-made close that lost its lock fight is still in grammar_events: grade it as
        # the producer said, before any expiry reads it as unused or unobservable.
        persisted = _persisted_close(conn, row["act_id"])
        if persisted is not None and persisted.act.outcome.value < 1.0:
            if _one_close(conn, commit, persisted, persisted.act, persisted.act.outcome, persisted.event_id):
                counts["no_output"] += 1
            continue
        first = row["first_use_at"]
        evidence = UseEvidence(first_use_at=_aware(first) if first is not None else None,
                               use_site=row["use_site"], observable=bool(row["observable"]),
                               use_path=row.get("use_path"))
        due = _aware(row["due_at"])
        start = row.get("start_at") if row.get("start_at") is not None else row.get("opened_at")
        opened = _aware(start) if start is not None else None
        # Only probe chat when a quiet void could change the close (observable + no use yet).
        chat_in = None
        if evidence.first_use_at is None and evidence.observable:
            chat_in = _juniper_chat_in_window(conn, opened_at=opened, horizon_at=due,
                                              act_id=str(row["act_id"]))
        outcome = output_used_grade(evidence, horizon_at=due, now=now, grace_sec=EXPIRY_GRACE_SEC,
                                    juniper_chat_in_window=chat_in)
        if outcome is None:
            continue
        if outcome.note == UNUSED_NOTE and _rest_excuses(opened, due):
            # The organs that would have used it were powered down with their host.
            outcome = outcome.model_copy(update={"note": RESTING_VOID_NOTE})
        if _one_close(conn, commit, None, _act_from_row(row), outcome, f"resolver:{row['act_id']}"):
            if outcome.value >= 1.0:
                counts["used"] += 1
            elif outcome.note == UNOBSERVABLE_NOTE:
                counts["unobservable"] += 1
            elif outcome.note == CHAT_QUIET_VOID_NOTE:
                counts["chat_quiet"] += 1
            elif outcome.note == RESTING_VOID_NOTE:
                counts["resting"] += 1
            else:
                counts["unused"] += 1
    return counts


def resolve_due_acts(
    conn: Any,
    *,
    now: datetime | None = None,
    limit: int = 500,
    commit: Any = None,
) -> ResolveSummary:
    """Close acts whose outcome is now known from the world or from the clock.

    An act no producer closed because the model host was resting closes void (``set_rest_lookup``).

    ``commit`` (the session's commit) is called after every act, so the resolver
    never holds act or posterior row locks across a whole tick: a long transaction
    here would deadlock against grammar lanes closing acts on the same posterior.
    """
    now = _aware(now or _utc_now())
    rows = conn.execute(
        _DUE_SQL, {"expired_before": now - timedelta(seconds=EXPIRY_GRACE_SEC), "limit": limit}
    ).mappings().all()
    replied = not_replied = expired = recovered = asks_graded = asks_withdrawn = 0
    promises_expired = promises_void = 0
    body_graded = body_void = resting_void = 0
    void_kinds: dict[str, int] = {}
    unread: dict[str, int] = {}
    for row in rows:
        act = _act_from_row(row)
        opened_at = _aware(row["opened_at"])
        horizon_at = _aware(row["horizon_at"])
        if row["signal_id"] in BODY_SIGNALS:
            # Body car traverse acts (Phase 4 section 4.4): graded from the embodied_action row of the act's action.
            outcome = _body_outcome(conn, row, now, opened_at, horizon_at)
            if outcome is None:
                continue
            if _one_close(conn, commit, None, act, outcome, f"resolver:{act.act_id}"):
                if is_void_note(outcome.note):
                    body_void += 1
                else:
                    body_graded += 1
            continue
        if row["signal_id"] == "juniper_answered":
            outcome = _ask_outcome(conn, row, now)
            if outcome is None:
                continue
            if _one_close(conn, commit, None, act, outcome, f"resolver:{act.act_id}"):
                if outcome.source == "expired":
                    asks_withdrawn += 1
                else:
                    asks_graded += 1
            continue
        if row["signal_id"] == "juniper_replied" and row["actor"] == LINE_ACTOR:
            # A game line said while Juniper was the stated player (game company patch 4): her thumb, or her
            # reply within 2 min, graded at the horizon (orion/grammar/line_engagement.py).
            outcome = _line_outcome(conn, row, now, unread)
            if outcome is None:
                continue
            if _one_close(conn, commit, None, act, outcome, f"resolver:{act.act_id}"):
                if outcome.source == "expired":
                    expired += 1
                elif outcome.value >= 1.0:
                    replied += 1
                else:
                    not_replied += 1
            continue
        if row["signal_id"] == "juniper_replied":
            first = conn.execute(
                _JUNIPER_REPLY_SQL,
                {"opened_at": opened_at, "horizon_at": min(horizon_at, now),
                 "correlation_id": row["correlation_id"]},
            ).scalar()
            if first is not None:
                outcome = ActOutcomeV1(value=1.0, observed_at=_aware(first), source="resolver",
                                       note="juniper chat turn started before horizon")
                replied += 1
            elif now >= horizon_at:
                outcome = ActOutcomeV1(value=0.0, observed_at=horizon_at, source="resolver",
                                       note="no juniper chat turn started before horizon")
                not_replied += 1
            else:
                continue
        else:
            persisted = _persisted_close(conn, act.act_id)
            if persisted is not None:
                if _one_close(conn, commit, persisted, persisted.act, persisted.act.outcome,
                              persisted.event_id):
                    recovered += 1
                continue
            if row["actor"] == SOMEONE_ACTOR:
                outcome = _someone_outcome(conn, row, horizon_at)
                if _one_close(conn, commit, None, act, outcome, f"resolver:{act.act_id}"):
                    unseen = is_void_note(outcome.note)
                    expired, recovered = expired + unseen, recovered + (not unseen)
                continue
            if row["signal_id"] == PROMISE_SIGNAL:
                # Settle classes first (#3595): a conditional promise whose condition never arose is
                # not due, and a run or absence promise cannot be shown kept by a chat reply's absence.
                # Each closes void (censored, never graded), with its own kind in the note.
                item = _promise_item(conn, row.get("test_before"), unread)
                met = promise_condition(item) is None or _condition_met(
                    conn, act.act_id, opened_at=opened_at, horizon_at=horizon_at,
                    correlation_id=row["correlation_id"], unread=unread)
                class_void = (PROMISE_NOT_SAVED_NOTE if _reply_not_saved(conn, row.get("test_before"), unread)
                              else horizon_void_note(item, condition_met=met))
                if class_void is not None:
                    outcome = ActOutcomeV1(value=0.0, observed_at=horizon_at, source="expired", note=class_void)
                    if _one_close(conn, commit, None, act, outcome, f"resolver:{act.act_id}"):
                        promises_void += 1
                        kind = promise_void_kind(class_void) or "unknown"
                        void_kinds[kind] = void_kinds.get(kind, 0) + 1
                    continue
                # A promise can only be marked kept by the judge reading a reply to Juniper. With no
                # Juniper chat turn inside the horizon there was no such reply: the outcome is unseen
                # (void, not graded), not a broken promise (intention ledger amendment 7).
                wrote = conn.execute(
                    _JUNIPER_REPLY_SQL,
                    {"opened_at": opened_at, "horizon_at": horizon_at, "correlation_id": row["correlation_id"]},
                ).scalar()
                if wrote is None:
                    outcome = ActOutcomeV1(value=0.0, observed_at=horizon_at, source="expired",
                                           note=PROMISE_VOID_NOTE)
                    promises_void += 1
                else:
                    outcome = ActOutcomeV1(value=0.0, observed_at=horizon_at, source="expired",
                                           note=PROMISE_EXPIRED_NOTE)
                    promises_expired += 1
                _one_close(conn, commit, None, act, outcome, f"resolver:{act.act_id}")
                continue
            if _rest_excuses(opened_at, horizon_at):
                note = RESTING_VOID_NOTE
                resting_void += 1
            else:
                note = f"no producer close within horizon + {EXPIRY_GRACE_SEC:.0f}s grace"
                expired += 1
            outcome = ActOutcomeV1(value=0.0, observed_at=horizon_at, source="expired", note=note)
        _one_close(conn, commit, None, act, outcome, f"resolver:{act.act_id}")
    used_counts = _resolve_output_used(conn, now=now, limit=limit, commit=commit)
    return ResolveSummary(len(rows) + used_counts["examined"], replied, not_replied, expired, recovered, asks_graded, asks_withdrawn,
                          promises_expired, promises_void,
                          closed_promises_not_due=void_kinds.get("not_due", 0),
                          closed_promises_not_chat=void_kinds.get("not_chat", 0),
                          closed_promises_absence_unchecked=void_kinds.get("absence_unchecked", 0),
                          closed_promises_reply_not_saved=void_kinds.get("reply_not_saved", 0),
                          promise_reply_unread=unread.get("reply", 0),
                          promise_item_unread=unread.get("item", 0),
                          promise_condition_unread=unread.get("condition", 0),
                          closed_output_used=used_counts["used"],
                          closed_output_unused=used_counts["unused"],
                          closed_output_unobservable=used_counts["unobservable"],
                          closed_output_chat_quiet=used_counts["chat_quiet"],
                          closed_output_no_output=used_counts["no_output"],
                          output_used_registry_unread=used_counts["registry_unread"],
                          closed_body_graded=body_graded, closed_body_void=body_void,
                          closed_resting_void=resting_void + used_counts["resting"])


# --- late cost fill (attention patch 3a, "reading's real cost") ------------------------------------
#
# A read's act grades stage 1 and closes when stage 1 ends; its stage 2 runs after that (live
# 2026-11-10: about half of a read's slot-time). So the close-time fill leaves reading's GPU cost
# (fill_close_cost, late_cost_actor), and this pass fills it once the READ has ended:
# * stage 2 ended (stage2_completed_at: done, failed for good, or skipped);
# * stage 1 failed for good or was skipped (no stage 2 will run: completed_at with status
#   failed/skipped);
# * or the act closed LATE_COST_FINAL_AFTER_SEC ago and the seed never said: filled with what ran so
#   far, PROVISIONALLY ("late fill provisional"), and filled again, finally, if the read's end shows up
#   inside LATE_COST_WINDOW_SEC (live: 68 of 1,117 reads ended stage 2 more than 12 h after the close).
# The cost is the slot-seconds over every turn the read ran (orion/grammar/act_cost_ids.py), and
# basis["gpu"] says so; a final "late fill at" line marks the act done, so it is filled once.
# An act whose fill raises is skipped for the rest of the process after LATE_COST_MAX_FAILURES ticks.
# Energy (attention patch 3e): the same pass fills reading's wh_by_host / wh_gpu_by_host / usd /
# heat_c_by_host over the same turn ids (act_energy_fill.act_energy_cost ``correlation_ids``), priced
# at the read's end. The hourly attribution counts those turns as metered (act_cost_ids
# ``turns_charged_to_acts``), not as leased-without-act, so each Wh is counted once. basis["wh"] is
# always written by this pass ("no lease found" when there is none), and a read already GPU-filled
# before 3e with no basis["wh"] is picked up again for its energy (the third arm below).
LATE_COST_WINDOW_SEC = 96 * 3600.0
LATE_COST_FINAL_AFTER_SEC = 12 * 3600.0
LATE_COST_BASIS_PREFIX = "late fill"
LATE_COST_PROVISIONAL_PREFIX = "late fill provisional"
LATE_COST_MAX_FAILURES = 3
_ENERGY_FIELDS = ("wh_by_host", "wh_gpu_by_host", "usd", "heat_c_by_host")
_LATE_COST_FAILURES: dict[str, int] = {}
# Not filled yet, or filled provisionally and the read has ended since.
_LATE_COST_OPEN = """
       ((COALESCE({c}->'basis'->>'gpu', '') NOT LIKE :prefix
         AND ({c} IS NULL OR jsonb_typeof({c}->'gpu_slot_s_by_lane') IS DISTINCT FROM 'object'))
        OR ({c}->'basis'->>'gpu' LIKE :provisional AND {ended})
        OR (:energy AND {c}->'basis'->>'gpu' LIKE :prefix AND NOT ({c}->'basis' ? 'wh')))"""
_READ_ENDED = ("(s.stage2_completed_at IS NOT NULL "
               "OR (s.status IN ('failed', 'skipped') AND s.completed_at IS NOT NULL))")
_LATE_COST_TARGETS_SQL = text(
    """
    SELECT a.act_id, a.actor, a.correlation_id, a.opened_at, a.closed_at, a.cost_json,
           s.status, s.completed_at, s.stage2_status, s.stage2_completed_at, s.created_at AS seed_created_at
      FROM grammar_acts a
      JOIN world_pulse_read_seed s ON s.request_id::text = a.correlation_id
     WHERE a.actor = ANY(:actors) AND a.verb = 'look'
       AND a.opened_at >= :opened_since
       AND a.closed_at IS NOT NULL AND a.closed_at >= :since
       AND a.act_id <> ALL(:skip)
       AND """ + _LATE_COST_OPEN.format(c="a.cost_json", ended=_READ_ENDED) + """
       AND (""" + _READ_ENDED + """ OR a.closed_at < :final_before)
     ORDER BY a.closed_at
     LIMIT :limit
    """
)
_LATE_COST_UPDATE_SQL = text(
    """
    UPDATE grammar_acts SET cost_json = CAST(:cost_json AS jsonb), updated_at = :now
     WHERE act_id = :act_id AND closed_at IS NOT NULL
       AND (COALESCE(cost_json->'basis'->>'gpu', '') NOT LIKE :prefix
            OR cost_json->'basis'->>'gpu' LIKE :provisional
            OR (:energy AND NOT (cost_json->'basis' ? 'wh')))
    """
)


@dataclass(frozen=True)
class LateCost:
    act_id: str
    cost: dict[str, Any]           # the whole cost_json to store
    lanes: dict[str, float] | None
    turn_ids: int
    read_end: str                  # why the read counts as ended
    wh_by_host: dict[str, float] | None = None  # the energy filled (None: none, or energy off)


@dataclass(frozen=True)
class LateCostSummary:
    examined: int
    filled: int
    no_lease: int
    failed: int
    slot_s: float
    wh: float = 0.0                # energy filled this tick, all hosts


def late_cost_targets(conn: Any, *, now: datetime, since: datetime, limit: int = 200) -> list[dict[str, Any]]:
    """Closed late-cost acts (reading) whose read has ended and whose GPU cost is not filled yet."""
    rows = conn.execute(_LATE_COST_TARGETS_SQL, {
        "actors": sorted(LATE_COST_ACTORS), "since": since, "opened_since": since - timedelta(days=1),
        "prefix": LATE_COST_BASIS_PREFIX + "%", "provisional": LATE_COST_PROVISIONAL_PREFIX + "%",
        "final_before": now - timedelta(seconds=LATE_COST_FINAL_AFTER_SEC), "limit": int(limit),
        "energy": bool(_ENERGY_COST_ENABLED),
        "skip": sorted(a for a, n in _LATE_COST_FAILURES.items() if n >= LATE_COST_MAX_FAILURES)}).mappings().all()
    return [dict(r) for r in rows]


def late_read_cost(conn: Any, target: dict[str, Any], *, now: datetime) -> LateCost:
    """The act's whole cost_json with its GPU slot-seconds over every turn of the read."""
    if target.get("stage2_completed_at") is not None:
        end, why = _aware(target["stage2_completed_at"]), f"stage 2 {target.get('stage2_status')}"
    elif target.get("status") in ("failed", "skipped") and target.get("completed_at") is not None:
        end, why = _aware(target["completed_at"]), f"stage 1 {target['status']}, no stage 2"
    else:
        end, why = now, f"no end recorded {LATE_COST_FINAL_AFTER_SEC / 3600:.0f} h after the close"
    final = target.get("stage2_completed_at") is not None or end is not now
    until = end + timedelta(seconds=GPU_COST_CLOSE_GRACE_SEC)
    starts = [_aware(t) for t in (target.get("opened_at"), target.get("seed_created_at")) if t is not None]
    since = (min(starts) if starts else _aware(target["closed_at"])) - timedelta(seconds=GPU_COST_LOOKBACK_SEC)
    ids = cost_correlation_ids(conn, actor=target.get("actor"), correlation_id=target.get("correlation_id"),
                               until=until)
    lanes = _gpu_slot_seconds(conn, ids, since, until)
    merged = _stored_cost(target.get("cost_json"))
    basis = dict(merged.get("basis") or {})
    head = LATE_COST_BASIS_PREFIX if final else LATE_COST_PROVISIONAL_PREFIX
    basis["gpu"] = (f"{head} at {now.astimezone(timezone.utc).isoformat(timespec='seconds')}: "
                    f"pool lease slot-seconds over {len(ids)} turn id(s) of the read (the seed's trace ids and "
                    f"every durable turn, orion/grammar/act_cost_ids.py); read ended: {why}"
                    + ("" if lanes else "; no lease found"))
    merged["gpu_slot_s_by_lane"] = lanes  # a final fill replaces a provisional one, even with less
    wh: dict[str, float] | None = None
    if _ENERGY_COST_ENABLED:
        # Replaced whole on every late fill (a final fill replaces a provisional one): reading's
        # producer measures none of these.
        for field in _ENERGY_FIELDS:
            merged.pop(field, None)
        for key in ("wh", "usd", "heat"):
            basis.pop(key, None)
        act_id = str(target["act_id"])
        energy_ids = list(dict.fromkeys(ids + (reading_hold_ids(conn, str(target["correlation_id"]))
                                               if target.get("actor") == READING_ACTOR else [])))
        energy = _isolated(conn, "late_energy", act_id, lambda: act_energy_cost(
            conn, correlation_ids=energy_ids, since=since, until=until, now=now, priced_at=end),
            log_prefix="act_cost")
        if energy is None:
            # A raise is retried (no basis["wh"], so the energy arm selects the act again) until
            # LATE_COST_MAX_FAILURES; only then is it written off as unmeasured.
            _LATE_COST_FAILURES[act_id] = _LATE_COST_FAILURES.get(act_id, 0) + 1
            if _LATE_COST_FAILURES[act_id] >= LATE_COST_MAX_FAILURES:
                basis["wh"] = (f"unmeasured: the energy fill raised {LATE_COST_MAX_FAILURES} times "
                               "(sql-writer log act_cost_late_energy_failed)")
        elif not energy:
            basis["wh"] = f"{head} at {now.astimezone(timezone.utc).isoformat(timespec='seconds')}: no lease found"
        else:
            e_basis = energy.pop("basis", {}) or {}
            merged.update(energy)
            basis.update(e_basis)
            stamp = (f"{head} at {now.astimezone(timezone.utc).isoformat(timespec='seconds')}, over the read's "
                     f"{len(ids)} turn id(s) and {len(energy_ids) - len(ids)} pool hold(s)")
            if str(basis.get("wh", "")).startswith("unmeasured"):
                basis["wh"] = f"{basis['wh']} ({stamp})"  # "unmeasured: <why>" first, as at close
            elif "wh" in basis:
                basis["wh"] = f"{stamp}, priced at the read's end: {basis['wh']}"
            wh = energy.get("wh_by_host")
    merged["basis"] = basis
    cost = ActCostV2(**merged).model_dump(mode="json")
    return LateCost(str(target["act_id"]), cost, lanes, len(ids), why, wh)


def apply_late_cost(conn: Any, late: LateCost, *, now: datetime) -> bool:
    """Store one late cost. False when the act was filled meanwhile (the guard is in the UPDATE)."""
    res = conn.execute(_LATE_COST_UPDATE_SQL, {"cost_json": json.dumps(late.cost), "now": now,
                                               "act_id": late.act_id, "prefix": LATE_COST_BASIS_PREFIX + "%",
                                               "provisional": LATE_COST_PROVISIONAL_PREFIX + "%",
                                               "energy": bool(_ENERGY_COST_ENABLED)})
    return bool(getattr(res, "rowcount", 0))


def refill_late_costs(conn: Any, *, now: datetime | None = None, limit: int = 200,
                      commit: Any = None) -> LateCostSummary:
    """Fill the GPU and energy cost of every late-cost act whose work has ended (one commit per act)."""
    now = _aware(now or _utc_now())
    targets = late_cost_targets(conn, now=now, since=now - timedelta(seconds=LATE_COST_WINDOW_SEC), limit=limit)
    filled = no_lease = failed = 0
    slot_s = wh = 0.0
    for target in targets:
        late = _isolated(conn, "late_gpu", str(target["act_id"]), lambda: _apply_one(conn, target, now),
                         log_prefix="act_cost")
        if late is None:
            failed += 1
            act_id = str(target["act_id"])
            _LATE_COST_FAILURES[act_id] = _LATE_COST_FAILURES.get(act_id, 0) + 1
            if len(_LATE_COST_FAILURES) > 10_000:
                _LATE_COST_FAILURES.clear()
            continue
        if commit is not None:
            commit()
        wh += sum((late.wh_by_host or {}).values())
        if late.lanes:
            filled += 1
            slot_s += sum(late.lanes.values())
        else:
            no_lease += 1
    return LateCostSummary(len(targets), filled, no_lease, failed, round(slot_s, 3), round(wh, 4))


def _apply_one(conn: Any, target: dict[str, Any], now: datetime) -> LateCost:
    late = late_read_cost(conn, target, now=now)
    apply_late_cost(conn, late, now=now)
    return late


# --- debug surface ---------------------------------------------------------

_SUMMARY_SQL = text(
    """
    SELECT verb, actor, level, signal_id,
           count(*)                                              AS opened,
           count(*) FILTER (WHERE closed_at IS NOT NULL)         AS closed,
           count(*) FILTER (WHERE closed_at IS NULL)             AS open,
           -- An outcome actually observed by the horizon: a producer report, or the
           -- resolver seeing Juniper reply. Resolver/expiry zeros are stamped AT the
           -- horizon by construction and are counted separately, not as coverage.
           count(*) FILTER (WHERE closed_at IS NOT NULL AND horizon_at IS NOT NULL
                            AND closed_at <= horizon_at
                            AND (outcome_source = 'producer'
                                 OR (outcome_source = 'resolver' AND outcome_value = 1))
                           )                                     AS closed_in_horizon,
           count(*) FILTER (WHERE outcome_source = 'resolver' AND outcome_value = 0)
                                                                 AS resolved_absent,
           count(*) FILTER (WHERE expect_basis IS NOT NULL AND expect_basis <> '') AS with_expect,
           avg(outcome_value)                                    AS outcome_rate,
           avg(predicted) FILTER (WHERE closed_at IS NOT NULL)   AS mean_predicted,
           avg(abs(error))                                       AS mean_abs_error,
           -- Surprisal rows only (Patch B): older KL rows are another unit and are not averaged in.
           avg(surprise_nats) FILTER (WHERE surprise_kind = 'surprisal') AS mean_surprise_nats,
           count(*) FILTER (WHERE outcome_source = 'expired')    AS expired,
           -- Acts set aside because the model host was powered down on purpose: closed, never graded.
           count(*) FILTER (WHERE outcome_note LIKE 'void:host_resting%') AS resting_void,
           max(coalesce(closed_at, opened_at))                   AS latest
      FROM grammar_acts
     WHERE coalesce(opened_at, closed_at) >= :since
     GROUP BY verb, actor, level, signal_id
     ORDER BY opened DESC
    """
)


def ledger_summary(conn: Any, *, days: float = 7.0, now: datetime | None = None) -> dict[str, Any]:
    """What GET /act/ledger returns: per (verb, actor) coverage, closure and error."""
    now = _aware(now or _utc_now())
    rows = conn.execute(_SUMMARY_SQL, {"since": now - timedelta(days=days)}).mappings().all()

    def _f(v):
        return None if v is None else round(float(v), 4)

    return {
        "window_days": days,
        "generated_at": now.isoformat(),
        "by_act": [
            {
                "verb": r["verb"], "actor": r["actor"], "level": r["level"], "signal_id": r["signal_id"],
                "opened": int(r["opened"]), "closed": int(r["closed"]), "open": int(r["open"]),
                "closed_in_horizon": int(r["closed_in_horizon"]), "with_expect": int(r["with_expect"]),
                "expired": int(r["expired"]), "resting_void": int(r["resting_void"]),
                "resolved_absent": int(r["resolved_absent"]),
                "outcome_rate": _f(r["outcome_rate"]), "mean_predicted": _f(r["mean_predicted"]),
                "mean_abs_error": _f(r["mean_abs_error"]), "mean_surprise_nats": _f(r["mean_surprise_nats"]),
                "latest": r["latest"].isoformat() if r["latest"] else None,
            }
            for r in rows
        ],
    }

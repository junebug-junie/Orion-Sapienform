"""Feeling Patch 1 shadow runtime reads and durable transition persistence.

Design: docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md (Patch 1).

Key invariants:
- Live arousal is read EXCLUSIVELY through the canonical ``orion.regulation.arousal_read`` +
  ``orion.regulation.arousal_view`` path (no duplicate age gate, no fallback to a DB
  ``arousal_transition`` row when Redis is stale/missing/failed).
- Evidence ref for live arousal is ``arousal_transition:<since_utc_iso>:<level>``, matching
  ``regulation_store.transition_row``'s deterministic ``event_id`` in ``temporal_self_event``.
- Every Postgres read runs read-only with a bounded statement timeout and fails independently:
  one failing source marks only that family ``unread``, never fabricating calm.
- Persisted ``feeling_transition`` rows land in ``temporal_self_event`` (readable by
  ``orion_readonly`` through ``orion_scope.temporal_self_event`` from day one) with
  ``arousal_age_sec`` and ``arousal_read_failures_today`` stamped in ``payload_json`` and NO
  quadrant ``region`` field.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Mapping, Optional
from zoneinfo import ZoneInfo

from orion.feeling.baselines import NeedSnapshot, utc
from orion.feeling.evidence import (
    ActOutcomeInput,
    ArousalInput,
    BodyConstraintsInput,
    DEFAULT_CAPABILITY_WINDOW_SEC,
    DEFAULT_PREDICTIVE_WINDOW_SEC,
    DEFAULT_RELATIONAL_WINDOW_SEC,
    FacultyChangeInput,
    ReliefRuleInput,
    TurnChangeInput,
)
from orion.feeling.noticed import LOOKBACK, StoredChange
from orion.regulation.arousal_read import read_arousal_async
from orion.regulation.arousal_view import DEFAULT_MAX_AGE_SEC, ArousalView
from orion.schemas.feeling import EVIDENCE_FAMILIES, FeelingFrameV1, FeelingTransitionV1
from orion.schemas.said import speaker_is_juniper_sql
from orion.schemas.temporal_self import LABEL_MAX, NOW_RELATED_REFS_CAP

logger = logging.getLogger("orion-durable-runs.feeling_store")

STATEMENT_TIMEOUT = "5s"
READABLE_LANE_BIND_STATES: frozenset[str] = frozenset(
    {"slack", "binding", "exogenous_bind", "stuck_at_ceiling"}
)
PHYSIOLOGY_LOOKBACK_SEC = 4.5 * 3600.0
SEED_LOOKBACK_HOURS = 48.0
SEED_MAX_LOOKBACK_DAYS = 30.0
# 365, matching the longest-lived lanes (Orion PR #5639 r2 Q5). The prune never deletes the
# table's earliest row, so min(day_id) stays the first day the rollup ever wrote (the floor).
ROLLUP_RETENTION_DAYS = 365
WRITE_LOCK_TIMEOUT = "5s"

PHYSIOLOGY_SQL = """
SELECT tick_id, generated_at, needs, constraints
FROM physiology_state
WHERE generated_at >= %(since)s AND generated_at <= %(now)s
ORDER BY generated_at ASC
"""

RELIEF_LATEST_SQL = """
SELECT family, need, r, learned, bh_pass, computed_at
FROM physiology_need_relief
WHERE computed_at = (
    SELECT max(computed_at) FROM physiology_need_relief WHERE computed_at <= %(now)s
)
"""

ACTS_SQL = """
SELECT act_id, actor, signal_id, closed_at, predicted, outcome_value,
       outcome_source, surprise_nats, surprise_kind
FROM grammar_acts
WHERE closed_at >= %(since)s AND closed_at <= %(now)s
  AND closed_at IS NOT NULL
  AND outcome_value IS NOT NULL
ORDER BY closed_at ASC
"""

TURNS_SQL = f"""
SELECT coalesce(correlation_id::text, id::text) AS correlation_id,
       created_at AT TIME ZONE 'UTC' AS created_at,
       spark_meta->'turn_change_appraisal' AS appraisal
FROM chat_history_log
WHERE created_at >= (%(since)s::timestamptz AT TIME ZONE 'UTC')
  AND created_at <= (%(now)s::timestamptz AT TIME ZONE 'UTC')
  AND spark_meta->'turn_change_appraisal' IS NOT NULL AND {speaker_is_juniper_sql()}
ORDER BY created_at ASC
"""

FACULTY_SQL = """
SELECT event_id, occurred_at, subject_ref, label, payload_json
FROM temporal_self_event
WHERE source_kind = 'faculty_status_changed'
  AND event_id NOT LIKE '%%:at:%%'
  AND coalesce((payload_json->>'keepalive')::boolean, false) = false
  AND occurred_at >= %(since)s AND occurred_at <= %(now)s
ORDER BY occurred_at ASC
"""

INSERT_FEELING_TRANSITION_SQL = """
INSERT INTO temporal_self_event (
    event_id, day_id, occurred_at, source_kind, source_table, source_ref,
    subject_ref, related_refs, label, verdict, payload_json
)
VALUES (
    %(event_id)s, %(day_id)s, %(occurred_at)s, 'feeling_transition', 'feeling', %(source_ref)s,
    'orion:feeling', %(related_refs)s, %(label)s, %(verdict)s, %(payload)s::jsonb
)
ON CONFLICT (event_id) DO NOTHING
"""

INSERT_FEELING_ROLLUP_LANE_FAILED_SQL = """
INSERT INTO temporal_self_event (
    event_id, day_id, occurred_at, source_kind, source_table, source_ref,
    subject_ref, related_refs, label, verdict, payload_json
)
VALUES (
    %(event_id)s, %(day_id)s, %(occurred_at)s, 'feeling_rollup_lane_failed', 'feeling', %(source_ref)s,
    'orion:feeling', %(related_refs)s, %(label)s, 'failed', %(payload)s::jsonb
)
ON CONFLICT (event_id) DO NOTHING
"""

LOAD_FEELING_ROLLUP_LANE_FAILED_SQL = """
SELECT payload_json
FROM temporal_self_event
WHERE event_id = %(event_id)s
"""

RECENT_FEELING_TRANSITIONS_SQL = """
WITH last_recovered AS (
    SELECT max(occurred_at) AS recovered_at
    FROM temporal_self_event
    WHERE source_kind = 'feeling_transition'
      AND verdict = 'recovered'
      AND occurred_at >= %(max_since)s
      AND occurred_at <= %(now)s
)
SELECT payload_json
FROM temporal_self_event
WHERE source_kind = 'feeling_transition'
  AND occurred_at <= %(now)s
  AND occurred_at >= LEAST(
        %(floor_since)s,
        COALESCE((SELECT recovered_at FROM last_recovered), %(max_since)s)
      )
ORDER BY occurred_at ASC, event_id ASC
"""

# Every stored change of the last 30 days and the one before them, for what is offered to attention (orion/feeling/noticed.py).
FEELING_HISTORY_SQL = """
SELECT occurred_at, payload_json->>'kind' AS kind, (payload_json->>'valence')::float AS valence,
       (payload_json->>'activation')::float AS activation
FROM temporal_self_event
WHERE source_kind = 'feeling_transition' AND occurred_at < %(at)s AND occurred_at >= COALESCE(
    (SELECT max(occurred_at) FROM temporal_self_event
      WHERE source_kind = 'feeling_transition' AND occurred_at < %(since)s), %(since)s)
ORDER BY occurred_at, event_id
"""

LOAD_FEELING_DAILY_ROLLUP_SQL = """
SELECT day_id, ticks_evaluated, ticks_known, ticks_partial, ticks_mixed, ticks_unknown,
       per_source_known_ticks, per_source_empty_ticks, per_source_unread_ticks,
       arousal_read_failures_today, suppressed_by_gap, suppressed_by_cap, transitions_emitted,
       last_tick_at, last_status, last_valence, last_activation, last_arousal_age_sec, last_elapsed_ms,
       updated_at
FROM feeling_daily_rollup
WHERE day_id = %(day_id)s::date
"""

def _jsonb_add_expr(col: str) -> str:
    pairs = ",\n        ".join(
        f"'{fam}', COALESCE((feeling_daily_rollup.{col}->>'{fam}')::int, 0) + "
        f"COALESCE((EXCLUDED.{col}->>'{fam}')::int, 0)"
        for fam in EVIDENCE_FAMILIES
    )
    return f"COALESCE(feeling_daily_rollup.{col}, '{{}}'::jsonb) || jsonb_build_object(\n        {pairs}\n    )"


UPSERT_FEELING_DAILY_ROLLUP_SQL = f"""
INSERT INTO feeling_daily_rollup (
    day_id, ticks_evaluated, ticks_known, ticks_partial, ticks_mixed, ticks_unknown,
    per_source_known_ticks, per_source_empty_ticks, per_source_unread_ticks,
    arousal_read_failures_today, suppressed_by_gap, suppressed_by_cap, transitions_emitted,
    last_tick_at, last_status, last_valence, last_activation, last_arousal_age_sec,
    last_elapsed_ms, updated_at
)
VALUES (
    %(day_id)s::date, %(ticks_evaluated)s, %(ticks_known)s, %(ticks_partial)s,
    %(ticks_mixed)s, %(ticks_unknown)s,
    %(per_source_known_ticks)s::jsonb, %(per_source_empty_ticks)s::jsonb,
    %(per_source_unread_ticks)s::jsonb,
    %(arousal_read_failures_today)s, %(suppressed_by_gap)s, %(suppressed_by_cap)s,
    %(transitions_emitted)s,
    %(last_tick_at)s, %(last_status)s, %(last_valence)s, %(last_activation)s,
    %(last_arousal_age_sec)s, %(last_elapsed_ms)s, now()
)
ON CONFLICT (day_id) DO UPDATE SET
    ticks_evaluated             = feeling_daily_rollup.ticks_evaluated + EXCLUDED.ticks_evaluated,
    ticks_known                 = feeling_daily_rollup.ticks_known     + EXCLUDED.ticks_known,
    ticks_partial               = feeling_daily_rollup.ticks_partial   + EXCLUDED.ticks_partial,
    ticks_mixed                 = feeling_daily_rollup.ticks_mixed     + EXCLUDED.ticks_mixed,
    ticks_unknown               = feeling_daily_rollup.ticks_unknown   + EXCLUDED.ticks_unknown,
    per_source_known_ticks      = {_jsonb_add_expr("per_source_known_ticks")},
    per_source_empty_ticks      = {_jsonb_add_expr("per_source_empty_ticks")},
    per_source_unread_ticks     = {_jsonb_add_expr("per_source_unread_ticks")},
    arousal_read_failures_today = feeling_daily_rollup.arousal_read_failures_today + EXCLUDED.arousal_read_failures_today,
    suppressed_by_gap           = feeling_daily_rollup.suppressed_by_gap   + EXCLUDED.suppressed_by_gap,
    suppressed_by_cap           = feeling_daily_rollup.suppressed_by_cap   + EXCLUDED.suppressed_by_cap,
    transitions_emitted         = feeling_daily_rollup.transitions_emitted + EXCLUDED.transitions_emitted,
    last_tick_at                = EXCLUDED.last_tick_at,
    last_status                 = EXCLUDED.last_status,
    last_valence                = EXCLUDED.last_valence,
    last_activation             = EXCLUDED.last_activation,
    last_arousal_age_sec        = EXCLUDED.last_arousal_age_sec,
    last_elapsed_ms             = EXCLUDED.last_elapsed_ms,
    updated_at                  = now()
RETURNING ticks_evaluated
"""

PRUNE_FEELING_DAILY_ROLLUP_SQL = """
DELETE FROM feeling_daily_rollup
WHERE day_id < %(cutoff_day)s::date
  AND day_id > (SELECT min(day_id) FROM feeling_daily_rollup)
"""


@dataclass(frozen=True)
class FeelingInputsBundle:
    """All inputs gathered for one shadow Feeling evaluation tick."""

    need_history: list[NeedSnapshot]
    body_constraints: Optional[BodyConstraintsInput]
    relief_rules: Optional[list[ReliefRuleInput]]
    act_outcomes: Optional[list[ActOutcomeInput]]
    turn_changes: Optional[list[TurnChangeInput]]
    faculty_changes: Optional[list[FacultyChangeInput]]
    arousal: ArousalInput
    arousal_view: ArousalView
    arousal_read_failed: bool
    warnings: list[str]


def _json_obj(val: Any) -> Any:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except ValueError:
            return None
    return val


def arousal_event_ref(since: datetime, level: str) -> str:
    """Canonical ``temporal_self_event.event_id`` written by ``regulation_store.transition_row``."""
    return f"arousal_transition:{utc(since).isoformat()}:{level}"


def arousal_input_from_view(view: ArousalView, now: datetime) -> tuple[ArousalInput, bool, list[str]]:
    """Convert a canonical ``ArousalView`` into ``ArousalInput`` without duplicating freshness logic.

    Returns ``(arousal_input, read_failed, warnings)``. When ``view`` is not known (stale, absent,
    unparseable, future_stamped, read_failed, no_redis, producer_unknown, disabled) this returns an
    explicit ``level="unknown"`` reading so the reducer marks arousal unknown with ``arousal_age_sec=None``
    rather than falling back to a database row.
    """
    now_utc = utc(now)
    if view.known and view.since is not None:
        since_utc = utc(view.since)
        age_sec = max(0.0, float(view.age_sec or 0.0))
        observed_at = now_utc - timedelta(seconds=age_sec)
        return (
            ArousalInput(
                event_id=arousal_event_ref(since_utc, view.level),
                observed_at=observed_at,
                level=view.level,
                since=since_utc,
                reasons=tuple(view.reasons),
            ),
            False,
            [],
        )
    # Disabled is an operator switch, not a failed/stale Redis read.
    read_failed = view.reason != "disabled"
    return (
        ArousalInput(
            event_id="arousal_transition:unknown",
            observed_at=now_utc,
            level="unknown",
            since=now_utc,
            reasons=(view.reason,),
        ),
        read_failed,
        [f"arousal_view:{view.reason}"],
    )


async def read_live_arousal(
    bus: Any,
    now: datetime,
    *,
    enabled: bool = True,
    max_age_sec: float = DEFAULT_MAX_AGE_SEC,
) -> tuple[ArousalInput, ArousalView, bool, list[str]]:
    """Read live arousal exclusively via ``orion.regulation.arousal_read.read_arousal_async``."""
    view = await read_arousal_async(
        bus,
        enabled=enabled,
        reader="feeling",
        now=utc(now),
        max_age_sec=max_age_sec,
    )
    arousal, read_failed, warnings = arousal_input_from_view(view, now)
    return arousal, view, read_failed, warnings


async def _ro_fetchall(pool: Any, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
            return list(await (await conn.execute(sql, params)).fetchall())


def parse_physiology_rows(
    rows: list[dict[str, Any]],
) -> tuple[list[NeedSnapshot], Optional[BodyConstraintsInput]]:
    """Pure parser: ``physiology_state`` rows -> ``(need_history, latest_body_constraints)``."""
    snapshots: list[NeedSnapshot] = []
    latest_body: Optional[BodyConstraintsInput] = None
    for row in rows:
        t = utc(row["generated_at"])
        tid = str(row["tick_id"])
        needs_obj = _json_obj(row.get("needs")) or {}
        def_map: dict[str, Optional[float]] = {}
        for item in needs_obj.get("needs") or []:
            nm = item.get("need")
            if nm:
                def_map[str(nm)] = None if item.get("deficit") is None else float(item["deficit"])
        snapshots.append(NeedSnapshot(tick_id=tid, observed_at=t, deficits=def_map))

        constraints = _json_obj(row.get("constraints")) or []
        binding: list[str] = []
        stuck: list[str] = []
        readable_lanes = 0
        for c in constraints:
            cname = str(c.get("constraint") or "")
            if not cname.startswith("lane:"):
                continue
            bs = (c.get("price") or {}).get("bind_state")
            if bs in READABLE_LANE_BIND_STATES:
                readable_lanes += 1
            if bs == "binding":
                binding.append(cname)
            elif bs == "stuck_at_ceiling":
                stuck.append(cname)
        latest_body = BodyConstraintsInput(
            tick_id=tid,
            observed_at=t,
            binding_lanes=tuple(sorted(binding)),
            stuck_lanes=tuple(sorted(stuck)),
            readable_lane_count=readable_lanes,
        )
    return snapshots, latest_body


async def read_physiology_inputs(
    pool: Any,
    now: datetime,
    *,
    lookback_sec: float = PHYSIOLOGY_LOOKBACK_SEC,
) -> tuple[list[NeedSnapshot], Optional[BodyConstraintsInput], list[str]]:
    now_utc = utc(now)
    try:
        rows = await _ro_fetchall(
            pool,
            PHYSIOLOGY_SQL,
            {"since": now_utc - timedelta(seconds=lookback_sec), "now": now_utc},
        )
        snaps, body = parse_physiology_rows(rows)
        return snaps, body, []
    except Exception:  # noqa: BLE001 - unread is honest, never calm
        logger.warning("feeling_physiology_read_failed", exc_info=True)
        return [], None, ["physiology_state_read_failed"]


async def read_relief_rules(pool: Any, now: datetime) -> tuple[Optional[list[ReliefRuleInput]], list[str]]:
    now_utc = utc(now)
    try:
        rows = await _ro_fetchall(pool, RELIEF_LATEST_SQL, {"now": now_utc})
        rules: list[ReliefRuleInput] = []
        for row in rows:
            fam = str(row["family"])
            need = str(row["need"])
            comp = utc(row["computed_at"])
            rules.append(
                ReliefRuleInput(
                    family=fam,
                    need=need,
                    r=float(row.get("r") or 0.0),
                    learned=bool(row.get("learned")),
                    bh_pass=bool(row.get("bh_pass")),
                    computed_at=comp,
                    row_ref=f"{fam}:{need}@{comp.isoformat()}",
                )
            )
        return rules, []
    except Exception:  # noqa: BLE001
        logger.warning("feeling_relief_read_failed", exc_info=True)
        return None, ["relief_read_failed"]


async def read_act_outcomes(
    pool: Any,
    now: datetime,
    *,
    window_sec: float = DEFAULT_PREDICTIVE_WINDOW_SEC,
) -> tuple[Optional[list[ActOutcomeInput]], list[str]]:
    now_utc = utc(now)
    try:
        rows = await _ro_fetchall(
            pool,
            ACTS_SQL,
            {"since": now_utc - timedelta(seconds=window_sec), "now": now_utc},
        )
        acts: list[ActOutcomeInput] = []
        for row in rows:
            acts.append(
                ActOutcomeInput(
                    act_id=str(row["act_id"]),
                    actor=str(row["actor"]),
                    signal_id=row.get("signal_id"),
                    closed_at=utc(row["closed_at"]),
                    predicted=None if row.get("predicted") is None else float(row["predicted"]),
                    outcome_value=None if row.get("outcome_value") is None else float(row["outcome_value"]),
                    outcome_source=row.get("outcome_source"),
                    surprise_nats=None if row.get("surprise_nats") is None else float(row["surprise_nats"]),
                    surprise_kind=row.get("surprise_kind"),
                )
            )
        return acts, []
    except Exception:  # noqa: BLE001
        logger.warning("feeling_acts_read_failed", exc_info=True)
        return None, ["grammar_acts_read_failed"]


async def read_turn_changes(
    pool: Any,
    now: datetime,
    *,
    window_sec: float = DEFAULT_RELATIONAL_WINDOW_SEC,
) -> tuple[Optional[list[TurnChangeInput]], list[str]]:
    now_utc = utc(now)
    try:
        rows = await _ro_fetchall(
            pool,
            TURNS_SQL,
            {"since": now_utc - timedelta(seconds=window_sec), "now": now_utc},
        )
        turns: list[TurnChangeInput] = []
        for row in rows:
            ap = _json_obj(row.get("appraisal")) or {}
            if not isinstance(ap, dict):
                continue
            turns.append(
                TurnChangeInput(
                    correlation_id=str(row["correlation_id"]),
                    occurred_at=utc(row["created_at"]),
                    shift_kind=ap.get("shift_kind"),
                    novelty_score=None if ap.get("novelty_score") is None else float(ap["novelty_score"]),
                    confidence=None if ap.get("confidence") is None else float(ap["confidence"]),
                    status=ap.get("turn_change_status"),
                )
            )
        return turns, []
    except Exception:  # noqa: BLE001
        logger.warning("feeling_turns_read_failed", exc_info=True)
        return None, ["chat_history_read_failed"]


async def read_faculty_changes(
    pool: Any,
    now: datetime,
    *,
    window_sec: float = DEFAULT_CAPABILITY_WINDOW_SEC,
) -> tuple[Optional[list[FacultyChangeInput]], list[str]]:
    now_utc = utc(now)
    try:
        rows = await _ro_fetchall(
            pool,
            FACULTY_SQL,
            {"since": now_utc - timedelta(seconds=window_sec), "now": now_utc},
        )
        out: list[FacultyChangeInput] = []
        for row in rows:
            p = _json_obj(row.get("payload_json")) or {}
            if not isinstance(p, dict):
                p = {}
            out.append(
                FacultyChangeInput(
                    event_id=str(row["event_id"]),
                    occurred_at=utc(row["occurred_at"]),
                    faculty_id=str(p.get("faculty_id") or p.get("faculty") or row.get("subject_ref") or "unknown"),
                    from_status=p.get("from_status") or p.get("prev_status") or p.get("from"),
                    to_status=p.get("to_status") or p.get("new_status") or p.get("to") or row.get("label"),
                    keepalive=bool(p.get("keepalive", False)),
                )
            )
        return out, []
    except Exception:  # noqa: BLE001
        logger.warning("feeling_faculty_read_failed", exc_info=True)
        return None, ["faculty_changes_read_failed"]


async def read_feeling_inputs(
    pool: Any,
    bus: Any,
    now: datetime,
    *,
    arousal_enabled: bool = True,
    max_arousal_age_sec: float = DEFAULT_MAX_AGE_SEC,
) -> FeelingInputsBundle:
    """Gather all six Feeling evidence surfaces for one tick."""
    arousal, view, read_failed, ar_warnings = await read_live_arousal(
        bus,
        now,
        enabled=arousal_enabled,
        max_age_sec=max_arousal_age_sec,
    )
    snaps, body, phys_warnings = await read_physiology_inputs(pool, now)
    relief, rel_warnings = await read_relief_rules(pool, now)
    acts, act_warnings = await read_act_outcomes(pool, now)
    turns, turn_warnings = await read_turn_changes(pool, now)
    faculties, fac_warnings = await read_faculty_changes(pool, now)
    warnings = list(
        dict.fromkeys([*ar_warnings, *phys_warnings, *rel_warnings, *act_warnings, *turn_warnings, *fac_warnings])
    )
    return FeelingInputsBundle(
        need_history=snaps,
        body_constraints=body,
        relief_rules=relief,
        act_outcomes=acts,
        turn_changes=turns,
        faculty_changes=faculties,
        arousal=arousal,
        arousal_view=view,
        arousal_read_failed=read_failed,
        warnings=warnings,
    )


def _normalize_related_ref(ref: str) -> str:
    """Strip redundant ``temporal_self_event:`` prefix so ``related_refs`` match ``event_id`` byte-for-byte."""
    return ref[len("temporal_self_event:"):] if ref.startswith("temporal_self_event:") else ref


def transition_row(tx: FeelingTransitionV1, tz: ZoneInfo) -> dict[str, Any]:
    """One ``FeelingTransitionV1`` -> ``temporal_self_event`` INSERT parameter dict."""
    at_utc = utc(tx.at)
    payload = tx.model_dump(mode="json")
    return {
        "event_id": f"feeling_transition:{tx.transition_id}",
        "day_id": at_utc.astimezone(tz).date().isoformat(),
        "occurred_at": at_utc,
        "source_ref": tx.transition_id,
        "related_refs": [_normalize_related_ref(r) for r in tx.evidence_refs[:NOW_RELATED_REFS_CAP]],
        "label": tx.summary[:LABEL_MAX],
        "verdict": tx.kind,
        "payload": json.dumps(payload),
    }


async def record_transition(pool: Any, row: dict[str, Any]) -> bool:
    """Idempotent insert of one ``feeling_transition`` row into ``temporal_self_event``."""
    try:
        async with pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                await conn.execute(INSERT_FEELING_TRANSITION_SQL, row)
        return True
    except Exception:  # noqa: BLE001 - best-effort; caller retries next tick
        logger.warning("feeling_transition_write_failed event=%s", row.get("event_id"), exc_info=True)
        return False


async def load_recent_transitions(
    pool: Any,
    now: datetime,
    *,
    lookback_hours: float = SEED_LOOKBACK_HOURS,
    max_lookback_days: float = SEED_MAX_LOOKBACK_DAYS,
) -> Optional[list[FeelingTransitionV1]]:
    """Load persisted ``feeling_transition`` rows to seed ``FeelingNewsState`` on cold restart.

    Walks back to the earlier of ``now - lookback_hours`` (default 48 h, covering today's local
    day) and the most recent ``recovered`` row (bounded by ``max_lookback_days``, matching
    ``temporal_self_event`` retention), so chronic episodes lasting >48 h never re-fire ``onset``
    or reset their stagnation clock after a restart/redeploy.

    Returns ``None`` on database error (distinct from ``[]`` when no rows exist) so callers can
    fail closed and retry seeding on the next tick instead of poisoning the checkpoint with an
    empty state.
    """
    now_utc = utc(now)
    try:
        rows = await _ro_fetchall(
            pool,
            RECENT_FEELING_TRANSITIONS_SQL,
            {
                "floor_since": now_utc - timedelta(hours=lookback_hours),
                "max_since": now_utc - timedelta(days=max_lookback_days),
                "now": now_utc,
            },
        )
    except Exception:  # noqa: BLE001
        logger.warning("feeling_seed_read_failed", exc_info=True)
        return None
    out: list[FeelingTransitionV1] = []
    for row in rows:
        raw = _json_obj(row.get("payload_json"))
        if not isinstance(raw, dict):
            continue
        try:
            out.append(FeelingTransitionV1.model_validate(raw))
        except Exception:  # noqa: BLE001 - skip malformed historical rows cleanly
            logger.warning("feeling_seed_row_invalid", exc_info=True)
    return out


async def load_change_history(pool: Any, at: datetime) -> Optional[list[StoredChange]]:
    """The stored changes before ``at``, oldest first. None: they could not be read."""
    try:
        rows = await _ro_fetchall(pool, FEELING_HISTORY_SQL, {"at": utc(at), "since": utc(at) - LOOKBACK})
    except Exception:  # noqa: BLE001
        logger.warning("feeling_history_read_failed", exc_info=True)
        return None
    return [StoredChange(at=r["occurred_at"], kind=str(r["kind"] or ""), valence=r["valence"], activation=r["activation"])
            for r in rows]


@dataclass(frozen=True)
class FeelingDailyRollup:
    """One local Denver day's shadow health rollup (issue #5636, Orion PR #5635 Round 1 Q3).

    Stored in ``feeling_daily_rollup`` (readable by ``orion_readonly``) so a local day with zero
    ``feeling_transition`` rows is unambiguously distinguishable as calm vs evidence-starved vs broken.
    Carries zero quadrant ``region`` words.
    """

    day_id: str
    ticks_evaluated: int = 0
    ticks_known: int = 0
    ticks_partial: int = 0
    ticks_mixed: int = 0
    ticks_unknown: int = 0
    per_source_known_ticks: dict[str, int] = None  # type: ignore[assignment]
    per_source_empty_ticks: dict[str, int] = None  # type: ignore[assignment]
    per_source_unread_ticks: dict[str, int] = None  # type: ignore[assignment]
    arousal_read_failures_today: int = 0
    suppressed_by_gap: int = 0
    suppressed_by_cap: int = 0
    transitions_emitted: int = 0
    last_tick_at: Optional[datetime] = None
    last_status: Optional[str] = None
    last_valence: Optional[float] = None
    last_activation: Optional[float] = None
    last_arousal_age_sec: Optional[float] = None
    last_elapsed_ms: Optional[float] = None
    updated_at: Optional[datetime] = None

    def __post_init__(self) -> None:
        # Every current family is present (0 when unseen); a stored key outside EVIDENCE_FAMILIES
        # (a renamed or retired family) is kept, so readers see it too (Orion PR #5639 r2 Q2).
        for attr in ("per_source_known_ticks", "per_source_empty_ticks", "per_source_unread_ticks"):
            object.__setattr__(self, attr, _family_counts(getattr(self, attr)))


def _family_counts(raw: Any) -> dict[str, int]:
    counts = {fam: 0 for fam in EVIDENCE_FAMILIES}
    if isinstance(raw, Mapping):
        for key, val in raw.items():
            counts[str(key)] = int(val or 0)
    return counts


def empty_daily_rollup(day_id: str) -> FeelingDailyRollup:
    return FeelingDailyRollup(day_id=day_id)


def advance_daily_rollup(
    prev: FeelingDailyRollup,
    frame: FeelingFrameV1,
    *,
    delta_gap: int = 0,
    delta_cap: int = 0,
    emitted_transition: bool = False,
    arousal_read_failed: bool = False,
    elapsed_ms: Optional[float] = None,
    now: Optional[datetime] = None,
) -> FeelingDailyRollup:
    """Pure step: fold one evaluated ``FeelingFrameV1`` into the local day's rollup (or build a
    1-tick delta from ``empty_daily_rollup(day_id)`` for atomic SQL delta upsert)."""
    r = frame.readout
    known = dict(prev.per_source_known_ticks)
    empty = dict(prev.per_source_empty_ticks)
    unread = dict(prev.per_source_unread_ticks)
    for fam, dom in frame.appraisal.by_family().items():
        if dom.status == "known":
            known[fam] = known.get(fam, 0) + 1
        elif dom.status == "no_recent_event":
            empty[fam] = empty.get(fam, 0) + 1
        else:
            unread[fam] = unread.get(fam, 0) + 1
    # Counted ticks only: +1 when this tick's arousal read failed. The frame's own local-day
    # counter is not folded in, so the column can never exceed ticks_evaluated.
    failures = int(prev.arousal_read_failures_today) + (1 if arousal_read_failed else 0)
    tick_at = utc(now if now is not None else frame.observed_at)
    return FeelingDailyRollup(
        day_id=prev.day_id,
        ticks_evaluated=prev.ticks_evaluated + 1,
        ticks_known=prev.ticks_known + (1 if r.status == "known" else 0),
        ticks_partial=prev.ticks_partial + (1 if r.status == "partial" else 0),
        ticks_mixed=prev.ticks_mixed + (1 if r.status == "mixed" else 0),
        ticks_unknown=prev.ticks_unknown + (1 if r.status == "unknown" else 0),
        per_source_known_ticks=known,
        per_source_empty_ticks=empty,
        per_source_unread_ticks=unread,
        arousal_read_failures_today=failures,
        suppressed_by_gap=prev.suppressed_by_gap + max(0, int(delta_gap)),
        suppressed_by_cap=prev.suppressed_by_cap + max(0, int(delta_cap)),
        transitions_emitted=prev.transitions_emitted + (1 if emitted_transition else 0),
        last_tick_at=tick_at,
        last_status=r.status,
        last_valence=r.valence,
        last_activation=r.activation,
        last_arousal_age_sec=frame.arousal_age_sec,
        last_elapsed_ms=elapsed_ms,
    )


def _add_counts(a: Mapping[str, int], b: Mapping[str, int]) -> dict[str, int]:
    return {k: int(a.get(k, 0)) + int(b.get(k, 0)) for k in dict.fromkeys([*a, *b])}


def merge_daily_rollups(base: FeelingDailyRollup, delta: FeelingDailyRollup) -> FeelingDailyRollup:
    """Pure mirror of ``UPSERT_FEELING_DAILY_ROLLUP_SQL`` ON CONFLICT DO UPDATE, for the graph tests.

    Every counter is base + delta. ``test_feeling_daily_rollup_postgres.py`` runs the real SQL and
    checks it gives the same row as this function.
    """
    return FeelingDailyRollup(
        day_id=base.day_id,
        ticks_evaluated=base.ticks_evaluated + delta.ticks_evaluated,
        ticks_known=base.ticks_known + delta.ticks_known,
        ticks_partial=base.ticks_partial + delta.ticks_partial,
        ticks_mixed=base.ticks_mixed + delta.ticks_mixed,
        ticks_unknown=base.ticks_unknown + delta.ticks_unknown,
        per_source_known_ticks=_add_counts(base.per_source_known_ticks, delta.per_source_known_ticks),
        per_source_empty_ticks=_add_counts(base.per_source_empty_ticks, delta.per_source_empty_ticks),
        per_source_unread_ticks=_add_counts(base.per_source_unread_ticks, delta.per_source_unread_ticks),
        arousal_read_failures_today=base.arousal_read_failures_today + delta.arousal_read_failures_today,
        suppressed_by_gap=base.suppressed_by_gap + delta.suppressed_by_gap,
        suppressed_by_cap=base.suppressed_by_cap + delta.suppressed_by_cap,
        transitions_emitted=base.transitions_emitted + delta.transitions_emitted,
        last_tick_at=delta.last_tick_at,
        last_status=delta.last_status,
        last_valence=delta.last_valence,
        last_activation=delta.last_activation,
        last_arousal_age_sec=delta.last_arousal_age_sec,
        last_elapsed_ms=delta.last_elapsed_ms,
    )


def serialize_daily_rollup(rollup: FeelingDailyRollup) -> dict[str, Any]:
    return {
        "day_id": rollup.day_id,
        "ticks_evaluated": int(rollup.ticks_evaluated),
        "ticks_known": int(rollup.ticks_known),
        "ticks_partial": int(rollup.ticks_partial),
        "ticks_mixed": int(rollup.ticks_mixed),
        "ticks_unknown": int(rollup.ticks_unknown),
        "per_source_known_ticks": dict(rollup.per_source_known_ticks),
        "per_source_empty_ticks": dict(rollup.per_source_empty_ticks),
        "per_source_unread_ticks": dict(rollup.per_source_unread_ticks),
        "arousal_read_failures_today": int(rollup.arousal_read_failures_today),
        "suppressed_by_gap": int(rollup.suppressed_by_gap),
        "suppressed_by_cap": int(rollup.suppressed_by_cap),
        "transitions_emitted": int(rollup.transitions_emitted),
        "last_tick_at": None if rollup.last_tick_at is None else utc(rollup.last_tick_at).isoformat(),
        "last_status": rollup.last_status,
        "last_valence": rollup.last_valence,
        "last_activation": rollup.last_activation,
        "last_arousal_age_sec": rollup.last_arousal_age_sec,
        "last_elapsed_ms": rollup.last_elapsed_ms,
        "updated_at": None if rollup.updated_at is None else utc(rollup.updated_at).isoformat(),
    }


def deserialize_daily_rollup(raw: Optional[Mapping[str, Any]]) -> Optional[FeelingDailyRollup]:
    if not isinstance(raw, Mapping):
        return None
    day_val = raw.get("day_id")
    if not day_val:
        return None
    if isinstance(day_val, datetime):
        return None
    day_str = day_val.isoformat() if isinstance(day_val, date) else str(day_val)
    try:
        date.fromisoformat(day_str)

        def _dt_opt(v: Any) -> Optional[datetime]:
            if v is None:
                return None
            if isinstance(v, datetime):
                return utc(v)
            return utc(datetime.fromisoformat(str(v).replace("Z", "+00:00")))

        def _f_opt(v: Any) -> Optional[float]:
            return None if v is None else float(v)

        def _counts(v: Any) -> dict[str, int]:
            return _family_counts(_json_obj(v))

        return FeelingDailyRollup(
            day_id=day_str,
            ticks_evaluated=int(raw.get("ticks_evaluated") or 0),
            ticks_known=int(raw.get("ticks_known") or 0),
            ticks_partial=int(raw.get("ticks_partial") or 0),
            ticks_mixed=int(raw.get("ticks_mixed") or 0),
            ticks_unknown=int(raw.get("ticks_unknown") or 0),
            per_source_known_ticks=_counts(raw.get("per_source_known_ticks")),
            per_source_empty_ticks=_counts(raw.get("per_source_empty_ticks")),
            per_source_unread_ticks=_counts(raw.get("per_source_unread_ticks")),
            arousal_read_failures_today=int(raw.get("arousal_read_failures_today") or 0),
            suppressed_by_gap=int(raw.get("suppressed_by_gap") or 0),
            suppressed_by_cap=int(raw.get("suppressed_by_cap") or 0),
            transitions_emitted=int(raw.get("transitions_emitted") or 0),
            last_tick_at=_dt_opt(raw.get("last_tick_at")),
            last_status=None if raw.get("last_status") is None else str(raw.get("last_status")),
            last_valence=_f_opt(raw.get("last_valence")),
            last_activation=_f_opt(raw.get("last_activation")),
            last_arousal_age_sec=_f_opt(raw.get("last_arousal_age_sec")),
            last_elapsed_ms=_f_opt(raw.get("last_elapsed_ms")),
            updated_at=_dt_opt(raw.get("updated_at")),
        )
    except Exception:  # noqa: BLE001
        return None


async def load_daily_rollup(pool: Any, day_id: str) -> Optional[FeelingDailyRollup]:
    """Load today's ``feeling_daily_rollup`` row on cold restart.

    Returns ``empty_daily_rollup(day_id)`` when no row exists yet (fresh local day), the persisted
    ``FeelingDailyRollup`` when present, or ``None`` on DB error (fail closed so cold restart does
    not overwrite an existing row with zeroed counts).
    """
    try:
        rows = await _ro_fetchall(pool, LOAD_FEELING_DAILY_ROLLUP_SQL, {"day_id": day_id})
    except Exception:  # noqa: BLE001
        logger.warning("feeling_rollup_read_failed day_id=%s", day_id, exc_info=True)
        return None
    if not rows:
        return empty_daily_rollup(day_id)
    parsed = deserialize_daily_rollup(rows[0])
    if parsed is None:
        logger.warning("feeling_rollup_row_invalid day_id=%s", day_id)
        return None
    return parsed


async def record_daily_rollup(
    pool: Any,
    delta: FeelingDailyRollup,
    *,
    retention_days: int = ROLLUP_RETENTION_DAYS,
) -> Optional[int]:
    """Best-effort atomic delta upsert of one tick into ``feeling_daily_rollup`` (plus retention prune).

    Because Postgres performs the additive merge in ``ON CONFLICT (day_id) DO UPDATE``, a stale
    LangGraph checkpoint after a post-feeling crash can never overwrite or rewind today's counters.
    A hard crash in the narrow gap between this commit and the LangGraph checkpoint commit can
    over-count by +1 tick on replay, while keeping ``ticks_known + ticks_partial + ticks_mixed +
    ticks_unknown == ticks_evaluated`` and ``0 <= arousal_read_failures_today <= ticks_evaluated``
    strictly invariant (every counter in the table counts counted ticks only).
    A failed write loses that whole tick's delta, so ``ticks_evaluated`` reads "ticks whose rollup
    write committed", not "ticks the loop ran" (Orion PR #5639 r2 Q3).
    Returns the new ``ticks_evaluated`` for ``delta.day_id``. A DB error is logged and re-raised
    so the feeling node can store the exception class on the quiet-day marker.
    """
    try:
        cutoff_day = (date.fromisoformat(delta.day_id) - timedelta(days=max(1, int(retention_days)))).isoformat()
        params = {
            "day_id": delta.day_id,
            "ticks_evaluated": int(delta.ticks_evaluated),
            "ticks_known": int(delta.ticks_known),
            "ticks_partial": int(delta.ticks_partial),
            "ticks_mixed": int(delta.ticks_mixed),
            "ticks_unknown": int(delta.ticks_unknown),
            "per_source_known_ticks": json.dumps(delta.per_source_known_ticks),
            "per_source_empty_ticks": json.dumps(delta.per_source_empty_ticks),
            "per_source_unread_ticks": json.dumps(delta.per_source_unread_ticks),
            "arousal_read_failures_today": int(delta.arousal_read_failures_today),
            "suppressed_by_gap": int(delta.suppressed_by_gap),
            "suppressed_by_cap": int(delta.suppressed_by_cap),
            "transitions_emitted": int(delta.transitions_emitted),
            "last_tick_at": delta.last_tick_at,
            "last_status": delta.last_status,
            "last_valence": delta.last_valence,
            "last_activation": delta.last_activation,
            "last_arousal_age_sec": delta.last_arousal_age_sec,
            "last_elapsed_ms": delta.last_elapsed_ms,
        }
        async with pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                await conn.execute(f"SET LOCAL lock_timeout = '{WRITE_LOCK_TIMEOUT}'")
                cur = await conn.execute(UPSERT_FEELING_DAILY_ROLLUP_SQL, params)
                rows = list(await cur.fetchall())
                await conn.execute(PRUNE_FEELING_DAILY_ROLLUP_SQL, {"cutoff_day": cutoff_day})
        if rows and isinstance(rows[0], Mapping) and rows[0].get("ticks_evaluated") is not None:
            return int(rows[0]["ticks_evaluated"])
        return int(delta.ticks_evaluated)
    except Exception:  # noqa: BLE001 - best-effort diagnostic rollup; the feeling node catches this
        logger.warning("feeling_rollup_write_failed day_id=%s", getattr(delta, "day_id", None), exc_info=True)
        raise


def rollup_lane_failed_row(day_id: str, occurred_at: datetime, error_class: str) -> dict[str, Any]:
    """One ``feeling_rollup_lane_failed`` INSERT parameter dict. ``event_id`` is ``kind:day_id``."""
    at_utc = utc(occurred_at)
    payload = {
        "day_id": day_id,
        "error_class": str(error_class or "rollup_write_failed"),
        "first_failed_at": at_utc.isoformat(),
    }
    return {
        "event_id": f"feeling_rollup_lane_failed:{day_id}",
        "day_id": day_id,
        "occurred_at": at_utc,
        "source_ref": day_id,
        "related_refs": [],
        "label": f"feeling rollup lane failed on {day_id}"[:LABEL_MAX],
        "payload": json.dumps(payload),
    }


async def record_rollup_lane_failed(
    pool: Any, day_id: str, occurred_at: datetime, error_class: str = "rollup_write_failed",
) -> bool:
    """Best-effort one marker a local day. A later tick of the same day is a no-op (ON CONFLICT)."""
    try:
        row = rollup_lane_failed_row(day_id, occurred_at, error_class)
        async with pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                await conn.execute(INSERT_FEELING_ROLLUP_LANE_FAILED_SQL, row)
        return True
    except Exception:  # noqa: BLE001 - the marker must never break feeling/regulate
        logger.warning("feeling_rollup_lane_marker_failed day_id=%s", day_id, exc_info=True)
        return False


async def load_rollup_lane_failed(pool: Any, day_id: str) -> Optional[dict[str, Any]]:
    """Today's marker payload, or None when there is none or the read failed."""
    try:
        rows = await _ro_fetchall(
            pool,
            LOAD_FEELING_ROLLUP_LANE_FAILED_SQL,
            {"event_id": f"feeling_rollup_lane_failed:{day_id}"},
        )
        if not rows:
            return None
        raw = rows[0]["payload_json"] if isinstance(rows[0], Mapping) else rows[0][0]
        payload = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
        return dict(payload) if isinstance(payload, Mapping) else None
    except Exception:  # noqa: BLE001
        logger.warning("feeling_rollup_lane_marker_read_failed day_id=%s", day_id, exc_info=True)
        return None


__all__ = [
    "FeelingDailyRollup",
    "FeelingInputsBundle",
    "FEELING_HISTORY_SQL",
    "INSERT_FEELING_ROLLUP_LANE_FAILED_SQL",
    "INSERT_FEELING_TRANSITION_SQL",
    "LOAD_FEELING_ROLLUP_LANE_FAILED_SQL",
    "LOAD_FEELING_DAILY_ROLLUP_SQL",
    "PHYSIOLOGY_LOOKBACK_SEC",
    "PRUNE_FEELING_DAILY_ROLLUP_SQL",
    "READABLE_LANE_BIND_STATES",
    "ROLLUP_RETENTION_DAYS",
    "SEED_LOOKBACK_HOURS",
    "SEED_MAX_LOOKBACK_DAYS",
    "UPSERT_FEELING_DAILY_ROLLUP_SQL",
    "advance_daily_rollup",
    "arousal_event_ref",
    "arousal_input_from_view",
    "deserialize_daily_rollup",
    "empty_daily_rollup",
    "load_change_history",
    "load_daily_rollup",
    "load_rollup_lane_failed",
    "load_recent_transitions",
    "merge_daily_rollups",
    "parse_physiology_rows",
    "read_act_outcomes",
    "read_faculty_changes",
    "read_feeling_inputs",
    "read_live_arousal",
    "read_physiology_inputs",
    "read_relief_rules",
    "read_turn_changes",
    "record_daily_rollup",
    "record_rollup_lane_failed",
    "record_transition",
    "rollup_lane_failed_row",
    "serialize_daily_rollup",
    "transition_row",
]

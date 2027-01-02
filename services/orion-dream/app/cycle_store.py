"""Dream cycle v2 store. Reads producer tables; writes only v2 cycle/observation tables.

Read-only on every source (orion_metacog, temporal_self_arc, memory_crystallizations, chat_history_log,
and the night-ideation life tables: wants, project steps, paintings, reverie questions, play).
dream_compaction_request_queue and substrate_reverie_resonance_alert were sources until 2026-11-24 (their
producer, the reverie narration chain, was retired).
Writes exactly CYCLE_WRITE_TABLES -- a test pins that no canonical memory
table ever appears in a write statement here.

Every loader retains the existing empty/None fallback and logs why; source and
cycle-clock errors also invalidate observation history: a missing table
(migration not applied yet) must read as "nothing to replay", never raise.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from orion.regulation.juniper_turns import JUNIPER_IDLE_MINUTES_SQL
from orion.schemas.dream_cycle import DreamCycleV1

from app.settings import settings

logger = logging.getLogger("orion-dream.cycle_store")

CYCLE_WRITE_TABLES = ("dream_cycle", "dream_replay_item", "dream_hypothesis", "dream_pressure_observation")

# One row per THING (`dedupe_key`), newest first, in [since, until). The key
# rule lives here once; app/replay.py row_key only namespaces it.
#   metacog          trigger_reason with ids/numbers -> '#': structured, written
#                    by the producer (`transport:rpc_timeout:<channel>`). Not
#                    `summary`: model prose, reworded per row for one event.
#                    No reason -> the row id (counts as its own thing).
#   crystallization  activation events (auto_activate / approve), NOT
#                    updated_at: recall rewrites updated_at on all ~100
#                    rendered crystallizations per retrieval (retriever.py
#                    _apply_recall_boost), which is activity, not new material.
# `timestamp` on orion_metacog is a producer-written ISO string, not a
# timestamptz. Cast only well-formed values so one bad row cannot fail the read
# (CASE, not AND: Postgres does not promise AND short-circuits).
METACOG_KEY_RE = r"[0-9a-f]{8,}|-?[0-9]+(\.[0-9]+)?"

SOURCE_QUERIES: dict[str, str] = {
    "metacog": f"""
        SELECT id, summary, severity, trigger_kind, tags, dedupe_key, ts AS occurred_at, evidence FROM (
          SELECT DISTINCT ON (dedupe_key) id, summary, severity, trigger_kind, tags, dedupe_key, ts, evidence FROM (
            SELECT id, summary, severity, trigger_kind, tags,
                   -- The facts behind the summary ("exit_code=-9", "finalize cut after 207s"): the
                   -- summary alone is prose the recombine model rightly declines to link (#3412).
                   (SELECT string_agg(e, '; ') FROM jsonb_array_elements_text(
                        CASE WHEN jsonb_typeof(what_changed->'evidence') = 'array'
                             THEN what_changed->'evidence' ELSE '[]'::jsonb END) e) AS evidence,
                   COALESCE(regexp_replace(NULLIF(trigger_reason, ''), '{METACOG_KEY_RE}', '#', 'g'),
                            'id:' || id) AS dedupe_key,
                   CASE WHEN timestamp ~ '^\\d{{4}}-\\d{{2}}-\\d{{2}}T'
                        THEN CAST(timestamp AS timestamptz) END AS ts
              FROM orion_metacog
             WHERE severity IN ('degraded', 'critical')
          ) m WHERE ts > :since AND ts < :until
          ORDER BY dedupe_key, (severity = 'critical') DESC, ts DESC
        ) d ORDER BY ts DESC LIMIT :limit
    """,
    "crystallization": """
        SELECT crystallization_id, subject, summary, salience, tags, dedupe_key, created_at AS occurred_at FROM (
          SELECT DISTINCT ON (c.crystallization_id) c.crystallization_id, c.subject, c.summary,
                 c.salience, c.tags, c.crystallization_id::text AS dedupe_key, h.created_at
            FROM memory_crystallization_history h
            JOIN memory_crystallizations c USING (crystallization_id)
           WHERE h.op IN ('auto_activate', 'approve') AND c.status = 'active'
             AND h.created_at > :since AND h.created_at < :until
           ORDER BY c.crystallization_id, h.created_at DESC
        ) d ORDER BY created_at DESC LIMIT :limit
    """,
}

# Minutes since JUNIPER's last turn (Temporal Self rev 4, R2 repair 1). Before
# 2026-10-10 this read max(created_at) over every row, so Orion's own outreach
# (promptless rows, client_meta.unsolicited) reset Orion's own idle clock. The
# rule lives in orion.regulation.juniper_turns, shared with arousal E1.
IDLE_MINUTES_SQL = JUNIPER_IDLE_MINUTES_SQL

# Two different clocks, on purpose (review finding, 2026-09-25):
#   window start = the last NON-failed cycle's started_at. started_at, not
#     ended_at, so rows written while a cycle ran (minutes of LLM calls) land
#     in the next window instead of falling between them; non-failed, so a
#     gateway outage does not throw the backlog away.
#   attempt end  = the last cycle of ANY status. Gates the min interval, so an
#     outage retries after DREAM_MIN_INTERVAL_HOURS instead of every tick.
LAST_WINDOW_START_SQL = "SELECT max(started_at) AS at FROM dream_cycle WHERE status <> 'failed'"
LAST_ATTEMPT_END_SQL = "SELECT max(ended_at) AS at FROM dream_cycle"

_FAR_FUTURE = datetime(9999, 1, 1, tzinfo=timezone.utc)

_engine = None


class SourceRows(dict):
    """Existing row mapping plus source failures for observation validity only."""
    def __init__(self):
        super().__init__()
        self.read_errors = []


def _get_engine():
    global _engine
    if _engine is None:
        from sqlalchemy import create_engine

        # connect_timeout: statement_timeout only starts after connecting; a hung connect must not
        # pin a default-executor thread (the cycle's wait_for only stops waiting, not the thread).
        _engine = create_engine(settings.POSTGRES_URI, pool_pre_ping=True, connect_args={"connect_timeout": 5})
    return _engine


def load_source_rows(
    since: datetime, limit_per_source: int, until: Optional[datetime] = None
) -> dict[str, list[dict[str, Any]]]:
    """source_kind -> one row per thing in [since, until). A failing source is
    empty and logged, not fatal."""
    from sqlalchemy import text

    out = SourceRows()
    engine = _get_engine()
    params = {"since": since, "until": until or _FAR_FUTURE, "limit": int(limit_per_source)}
    for kind, sql in SOURCE_QUERIES.items():
        try:
            with engine.connect() as conn:
                rows = conn.execute(text(sql), params).mappings().all()
            out[kind] = [dict(r) for r in rows]
        except Exception as exc:
            logger.warning("dream_cycle source read failed kind=%s err=%s", kind, exc)
            out.read_errors.append(kind)
            out[kind] = []
    return out


_history_engine = None


def persist_pressure_observation(observation) -> bool:
    """Append-only, idempotent check history. A missing migration is loud, not fatal.

    A separate small pool bounds instrumentation connection/lock/statement waits.
    Retention only touches this table, 1,000 expired rows at most per check.
    """
    global _history_engine
    from sqlalchemy import create_engine, text

    try:
        if _history_engine is None:
            _history_engine = create_engine(settings.POSTGRES_URI, pool_size=1, max_overflow=0,
                pool_timeout=2, connect_args={"connect_timeout": 2})
        with _history_engine.begin() as conn:
            conn.execute(text("SET LOCAL statement_timeout = '2000ms'"))
            conn.execute(text("SET LOCAL lock_timeout = '500ms'"))
            conn.execute(text("""
                INSERT INTO dream_pressure_observation (check_id, observed_at, observation_json)
                VALUES (:check_id, :observed_at, CAST(:payload AS jsonb))
                ON CONFLICT (check_id) DO NOTHING
            """), dict(check_id=observation.check_id, observed_at=observation.observed_at,
                       payload=observation.model_dump_json()))
        # Separate transaction: cleanup cannot roll back the new observation.
        try:
            with _history_engine.begin() as conn:
                conn.execute(text("SET LOCAL statement_timeout = '2000ms'"))
                conn.execute(text("SET LOCAL lock_timeout = '500ms'"))
                conn.execute(text("""
                    DELETE FROM dream_pressure_observation WHERE check_id IN (
                        SELECT check_id FROM dream_pressure_observation
                        WHERE created_at < now() - interval '30 days'
                        ORDER BY created_at LIMIT 1000
                    )
                """))
        except Exception:
            logger.exception("dream_pressure_history_retention_failed")
        return True
    except Exception:
        logger.exception("dream_pressure_history_write_failed check_id=%s", observation.check_id)
        return False


def load_idle_minutes() -> Optional[float]:
    """Minutes since Juniper's last turn (never Orion's outreach). None = unknown
    (treated as NOT idle). A log with no Juniper turn at all also reads None,
    exactly as an empty log did before this fix."""
    try:
        from sqlalchemy import text

        with _get_engine().connect() as conn:
            row = conn.execute(text(IDLE_MINUTES_SQL)).mappings().first()
        if row is None or row["idle"] is None:
            return None
        return float(row["idle"])
    except Exception as exc:
        logger.warning("dream_cycle idle read failed err=%s", exc)
        return None


def _load_at(sql: str, *, read_errors=None, source="cycle_clock") -> Optional[datetime]:
    try:
        from sqlalchemy import text

        with _get_engine().connect() as conn:
            row = conn.execute(text(sql)).mappings().first()
        return row["at"] if row else None
    except Exception as exc:
        if read_errors is not None:
            read_errors.append(source)
        logger.warning("dream_cycle last-cycle read failed err=%s", exc)
        return None


def load_last_window_start(*, read_errors=None) -> Optional[datetime]:
    return _load_at(LAST_WINDOW_START_SQL, read_errors=read_errors, source="last_window_start")


def load_last_attempt_end(*, read_errors=None) -> Optional[datetime]:
    return _load_at(LAST_ATTEMPT_END_SQL, read_errors=read_errors, source="last_attempt_end")


def persist_cycle(cycle: DreamCycleV1) -> bool:
    """One transaction: cycle row, replay items, hypotheses. Never raises."""
    try:
        from sqlalchemy import text

        with _get_engine().begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO dream_cycle
                        (cycle_id, trigger, status, started_at, ended_at, pressure,
                         replay_count, hypothesis_count, no_link_count, unparseable_count,
                         llm_failures, compaction_delta_id, cycle_json)
                    VALUES
                        (:cycle_id, :trigger, :status, :started_at, :ended_at, :pressure,
                         :replay_count, :hypothesis_count, :no_link_count, :unparseable_count,
                         :llm_failures, :compaction_delta_id, CAST(:cycle_json AS jsonb))
                    ON CONFLICT (cycle_id) DO NOTHING
                    """
                ),
                {
                    "cycle_id": cycle.cycle_id,
                    "trigger": cycle.trigger,
                    "status": cycle.status,
                    "started_at": cycle.started_at,
                    "ended_at": cycle.ended_at,
                    "pressure": cycle.pressure.pressure,
                    "replay_count": len(cycle.replay),
                    "hypothesis_count": len(cycle.hypotheses),
                    "no_link_count": cycle.no_link_count,
                    "unparseable_count": cycle.unparseable_count,
                    "llm_failures": cycle.llm_failures,
                    "compaction_delta_id": cycle.compaction_delta_id,
                    "cycle_json": json.dumps(cycle.model_dump(mode="json")),
                },
            )
            for rank, item in enumerate(cycle.replay):
                conn.execute(
                    text(
                        """
                        INSERT INTO dream_replay_item
                            (cycle_id, ref_id, rank, source_kind, weight, reason)
                        VALUES (:cycle_id, :ref_id, :rank, :source_kind, :weight, :reason)
                        ON CONFLICT (cycle_id, ref_id) DO NOTHING
                        """
                    ),
                    {
                        "cycle_id": cycle.cycle_id,
                        "ref_id": item.ref_id,
                        "rank": rank,
                        "source_kind": item.source_kind,
                        "weight": item.weight,
                        "reason": item.reason,
                    },
                )
            for h in cycle.hypotheses:
                conn.execute(
                    text(
                        """
                        INSERT INTO dream_hypothesis
                            (hypothesis_id, cycle_id, arm, claim, why, ref_a, ref_b,
                             created_at, expires_at)
                        VALUES (:hypothesis_id, :cycle_id, :arm, :claim, :why, :ref_a, :ref_b,
                                :created_at, :expires_at)
                        ON CONFLICT (hypothesis_id) DO NOTHING
                        """
                    ),
                    h.model_dump(),
                )
        return True
    except Exception as exc:
        logger.warning("dream_cycle persist failed id=%s err=%s", cycle.cycle_id, exc)
        return False


# Closed Temporal Self arcs that ENDED in [since, until), sleep excluded (Temporal Self
# rev 4 patch 7). Read-only on temporal_self_arc (written by orion-durable-runs, same
# database). Narrow columns, never the whole arc_json: evidence ids stay in the arc row,
# cited by arc_id. ARC_ROW_LIMIT bounds the read; replay.arc_candidates ranks and caps.
ARC_ROW_LIMIT = 2000
ARC_READ_STATEMENT_TIMEOUT_MS = 2000
ARC_ROWS_SQL = """
    SELECT arc_id, kind, subject_ref,
           coalesce(arc_json->>'subject_label', '') AS subject_label,
           began_at, ended_at, status, attention_returns,
           CASE WHEN jsonb_typeof(arc_json->'cumulative_dwell_sec') = 'number'
                THEN (arc_json->>'cumulative_dwell_sec')::double precision ELSE 0 END
             AS cumulative_dwell_sec
      FROM temporal_self_arc
     WHERE status = 'closed' AND kind <> 'sleep'
       AND ended_at >= :since AND ended_at < :until
     ORDER BY ended_at DESC
     LIMIT :limit
"""


def load_arc_rows(since: datetime, until: datetime) -> list[dict[str, Any]]:
    """Closed arcs for replay. Any failure (missing table, timeout) is [] and logged:
    the sleep then replays exactly what it did before arcs existed."""
    try:
        from sqlalchemy import text

        with _get_engine().begin() as conn:
            conn.execute(text(f"SET LOCAL statement_timeout = '{int(ARC_READ_STATEMENT_TIMEOUT_MS)}ms'"))
            rows = conn.execute(
                text(ARC_ROWS_SQL), {"since": since, "until": until, "limit": ARC_ROW_LIMIT}
            ).mappings().all()
        return [dict(r) for r in rows]
    except Exception as exc:
        logger.warning("dream_cycle arc read failed err=%s", exc)
        return []


# Graded walkway predictions (2026-10-15): met/missed rows from
# vision_percept_expectation (written by orion-sql-writer's rhythm reducer, same
# database) scored in [since, until), plus each subject's 14-day met/missed
# tally. Read-only; SQL shared with orion-thought (orion/situational/street_material.py).
WALKWAY_ROW_LIMIT = 200
WALKWAY_READ_STATEMENT_TIMEOUT_MS = 2000


def load_walkway_rows(since: datetime, until: datetime, *, stream_ids: list[str] | None = None) -> dict[str, list[dict[str, Any]]]:
    """{"graded": rows, "calibration": rows}. Any failure (missing table, timeout)
    is empty and logged: the sleep then replays exactly what it did before."""
    from datetime import timedelta

    from orion.situational.street_material import (
        CALIBRATION_LOOKBACK_DAYS,
        CALIBRATION_SQL,
        GRADED_EXPECTATIONS_SQL,
        parse_stream_ids,
    )

    ids = stream_ids if stream_ids is not None else parse_stream_ids(settings.DREAM_WALKWAY_STREAM_IDS)
    if not ids:
        return {"graded": [], "calibration": []}
    try:
        from sqlalchemy import bindparam, text

        with _get_engine().begin() as conn:
            conn.execute(text(f"SET LOCAL statement_timeout = '{int(WALKWAY_READ_STATEMENT_TIMEOUT_MS)}ms'"))
            graded = conn.execute(
                text(GRADED_EXPECTATIONS_SQL).bindparams(bindparam("stream_ids", expanding=True)),
                {"stream_ids": ids, "since": since, "until": until, "limit": WALKWAY_ROW_LIMIT},
            ).mappings().all()
            if not graded:
                return {"graded": [], "calibration": []}
            cal = conn.execute(
                text(CALIBRATION_SQL).bindparams(bindparam("stream_ids", expanding=True)),
                {"stream_ids": ids, "cal_since": until - timedelta(days=CALIBRATION_LOOKBACK_DAYS)},
            ).mappings().all()
        return {"graded": [dict(r) for r in graded], "calibration": [dict(r) for r in cal]}
    except Exception as exc:
        logger.warning("dream_cycle walkway read failed err=%s", exc)
        return {"graded": [], "calibration": []}


# Lived-day replay (night ideation Patch 1). Read-only. Replay material, never
# pressure. A missing table or timeout is empty: the sleep then runs as before.
LIFE_ROW_LIMIT = 200
LIFE_READ_STATEMENT_TIMEOUT_MS = 2000
LIFE_SOURCE_KINDS = ("want", "project_step", "painting", "reverie_question", "play")
LIFE_SOURCE_QUERIES: dict[str, str] = {
    "want": """
        SELECT want_id, action, words, status, at, head_status FROM (
          SELECT DISTINCT ON (want_id) want_id, action, words, status, at, stored_at
            FROM orion_want_event
           WHERE action IN ('spoke', 'changed')
             AND at > :since AND at < :until
           ORDER BY want_id, at DESC, stored_at DESC
        ) d
        CROSS JOIN LATERAL (
          SELECT h.status AS head_status
            FROM orion_want_event h
           WHERE h.want_id = d.want_id
           ORDER BY h.at DESC, h.stored_at DESC
           LIMIT 1
        ) head
        WHERE d.status = 'active'
          AND head.head_status = 'active'
        ORDER BY at DESC LIMIT :limit
    """,
    "project_step": """
        SELECT s.step_id, s.project_id, p.title, s.note, s.closed_at
          FROM orion_project_step s
          JOIN orion_project p ON p.project_id = s.project_id
         WHERE s.closed_at > :since AND s.closed_at < :until
         ORDER BY s.closed_at DESC
         LIMIT :limit
    """,
    "painting": """
        SELECT chain_id, terminal_reason, prior_description, created_at, chain_json
          FROM reverie_visual_chain
         WHERE terminal_reason = 'max_steps'
           AND coalesce(prior_description, '') <> ''
           AND created_at > :since AND created_at < :until
         ORDER BY created_at DESC
         LIMIT :limit
    """,
    "reverie_question": """
        SELECT question_id, question, none_reason, refused_reason, created_at
          FROM reverie_question
         WHERE created_at > :since AND created_at < :until
           AND coalesce(question, '') <> ''
           AND coalesce(none_reason, '') = ''
           AND coalesce(refused_reason, '') = ''
         ORDER BY created_at DESC
         LIMIT :limit
    """,
    "play": """
        SELECT session_id, game_title, kind, ended_at
          FROM retro_play_sessions
         WHERE kind IN ('leisure', 'co_play')
           AND ended_at > :since AND ended_at < :until
         ORDER BY ended_at DESC
         LIMIT :limit
    """,
}


def load_life_rows(since: datetime, until: datetime) -> dict[str, list[dict[str, Any]]]:
    """Life-source rows in [since, until). A failing kind is empty; the others still load."""
    out = {kind: [] for kind in LIFE_SOURCE_KINDS}
    try:
        from sqlalchemy import text

        engine = _get_engine()
    except Exception as exc:
        logger.warning("dream_cycle life read failed err=%s", exc)
        return out
    for kind, sql in LIFE_SOURCE_QUERIES.items():
        try:
            with engine.begin() as conn:
                conn.execute(text(f"SET LOCAL statement_timeout = '{int(LIFE_READ_STATEMENT_TIMEOUT_MS)}ms'"))
                rows = conn.execute(
                    text(sql), {"since": since, "until": until, "limit": LIFE_ROW_LIMIT}
                ).mappings().all()
            out[kind] = [dict(r) for r in rows]
        except Exception as exc:
            logger.warning("dream_cycle life read failed kind=%s err=%s", kind, exc)
    return out

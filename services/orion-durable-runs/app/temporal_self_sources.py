"""The chronicle's reads: every bound Temporal Self source, by the reducer's own clock.

``orion/temporal_self/evals/export_fixture_day.sql`` is the reference for every query and every
flag column here (``has_prompt``, ``unsolicited``, ``attach``, the ``chat_turn`` EXISTS, the nested
thought list, ``trigger_timestamp``); the replay eval loads that export into these same table shapes
and checks that this module reproduces it. ``attach`` is ``client_meta->'attach'`` (sha256 and state
only; the adapter drops a caption). A recorded day with no attach stays the no-attach case.
``attachments`` is the pictures the message showed Juniper; the adapter keeps the hash of the
pictures Orion put there only, never Juniper's uploads.

How a window is read. The reducer orders items by when they became AVAILABLE (a process event at
its end, ``arcs._event_available_at``). Each query selects a SUPERSET by an indexed natural column
(widened by ``slack`` where available time can sit after it), every row goes through the reducer's
own adapter, and only events whose available time is in ``[lo, hi)`` are kept. So a window never
double-reads and never needs SQL to restate an adapter's time rule.

Rows that change after insert (stated, so a live/replay difference is never a surprise):

* ``reverie_visual_attempt.outcome`` reads ``active``/``unknown`` while in flight (the table's own
  partial index); those are skipped here. ``abandoned`` lands ~90 min after ``started_at``, so it
  is always a late row live (the chronicle probes 3 h back for it): stored ``late_unfolded`` in
  ``temporal_self_event``, counted, never folded.
* ``attention_salience_trace``'s ``chat_turn`` EXISTS becomes true when sql-writer lands the chat
  row: up to 141 s after the trace (live, 7 days to 10-10). The read lag covers it.
* ``episode_memory`` rows are written 0.5 to 97 h after ``occurred_at`` (live 11-05 to 11-13). They
  are read by ``created_at``, the write time, and fold in the window they land in (#3400); the
  reducer still binds each by ``occurred_at``. Read by ``occurred_at`` they were always late:
  counted, never bound.
* ``vision_presence_transition`` ``unknown`` rows are written ~120 s (the producer's
  ``STALE_AFTER_MS``) after their ``occurred_at`` (the last observation); inside the 300 s read lag.
"""

from __future__ import annotations

import asyncio
import logging
import functools
import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from orion.gpu_pool.priority_ceiling import not_a_hold_child_sql, not_a_shadow_run_sql
from orion.prime.hunger import SURPRISE_BAR_FLOOR
from orion.schemas.integration_measure import IntegrationMeasureV1
from orion.schemas.said import speaker_is_juniper_sql, words_are_junipers_sql
from orion.schemas.temporal_self import TemporalSelfEventV1
from orion.temporal_self.arcs import event_available_at
from orion.temporal_self.broadcast import BroadcastTickView, tick_from_log_row
from orion.temporal_self.day import as_utc
from orion.temporal_self.sources import (ADAPTERS, EXPERIMENT_RESULT_ESTIMATORS, OBSERVED_RESULT_ESTIMATORS, ROOM_STREAMS,
                                         STREET_STORY_KINDS)

logger = logging.getLogger(__name__)

STATEMENT_TIMEOUT = "30s"  # a stalled read fails the window (retried next step), never hangs it

# Outcomes of an attempt still running (reverie_visual_attempt's own "active" partial index).
VISUAL_IN_FLIGHT = ("active", "unknown")

BROADCAST_SQL = """
SELECT log_id, generated_at,
  json_build_object('selected_open_loop_id', projection_json->'selected_open_loop_id',
    'frame', json_build_object('open_loops', COALESCE((SELECT json_agg(json_build_object(
        'id', l->'id', 'source_refs', l->'source_refs', 'description', l->'description'))
      FROM jsonb_array_elements(projection_json->'frame'->'open_loops') l), '[]'::json))) AS projection_json
FROM substrate_attention_broadcast_log
WHERE generated_at >= %(lo)s AND generated_at < %(hi)s
"""


@dataclass(frozen=True)
class SourceQuery:
    kind: str
    sql: str
    # How far before ``lo`` the natural column may sit while the event is still available
    # inside the window (a process that started earlier, a joined timestamp that precedes it).
    slack: timedelta = timedelta(0)
    # A table that may not exist yet (its migration lands with the producer): checked with
    # to_regclass first, and skipped while missing, so one new source can never fail the whole read.
    optional_table: str | None = None
    # More tables the query needs, checked the same way (a join across several new tables).
    also_requires: tuple[str, ...] = ()
    # The table whose surprise_kind column the query selects (manual_migration_act_surprise_kind_v1.sql, B0). While
    # that column is missing the query reads it as NULL (a KL row to every reader), so a database without the
    # migration costs only the field, never the whole chronicle window (Orion's review of #4086, question 8).
    surprise_kind_from: str | None = None
    # (table, column) that may be absent. While missing, the SELECT reads it as NULL so one
    # late column cannot fail the chronicle window. Same idea as surprise_kind_from.
    optional_column: tuple[str, str] | None = None
    # More columns that may be absent. Each missing name is read as NULL. A quoted
    # copy of the name (a json key) is left alone.
    optional_columns: tuple[tuple[str, str], ...] = ()
    # Also skip it, and say so once, while this service's login may not read those tables. Only for a table this service fills itself
    # under the same grant: until the grant is there, nothing is in it, so no window is lost. Any other refused read fails the window.
    waits_for_grant: bool = False


# Which sitting a personality_choice row ``c`` belongs to. reading:<seed id>:<option> (orion/world_pulse_read/next_read_choice.py),
# curiosity:<run id>:<prior id> (orion/personality/choices.py; a prior id may hold colons), outreach:<want id> (one row each).
CHOICE_SITTING_KEY = r"""CASE c.lane WHEN 'reading' THEN regexp_replace(c.choice_id, ':[^:]*$', '')
  WHEN 'curiosity' THEN 'curiosity:' || split_part(c.choice_id, ':', 2) ELSE c.choice_id END"""

# %(lo)s / %(hi)s are the superset bounds (already widened by ``slack``); timestamptz params.

@functools.lru_cache(maxsize=1)
def rhythm_clock_count() -> int:
    """How many clocks the registry holds: a census is read only once the measure pass wrote a row for each."""
    from orion.rhythm.registry import load_clock_registry
    return len(load_clock_registry().clocks)


@functools.lru_cache(maxsize=1)
def _clock_bands() -> dict[str, tuple[int, Optional[float]]]:
    from orion.rhythm.registry import load_clock_registry
    return {cid: (e.band, e.configured_sec) for cid, e in load_clock_registry().clocks.items()}


def census_band_verdicts(rows: list[dict], bands: Optional[dict] = None) -> list[dict]:
    """Each measured clock in a census row gains ``band_verdict`` (orion.rhythm.bands.band_verdict, the same check the
    measure pass logs as rhythm_band_alarm / rhythm_source_mismatch). The measure row stores no band, so the reader
    adds it from the registry of this build. A clock in band, unchecked, or skipped gets no key."""
    import json

    from orion.rhythm.bands import band_verdict

    bands = _clock_bands() if bands is None else bands
    out: list[dict] = []
    for row in rows:
        clocks = row.get("clocks")
        if isinstance(clocks, str):
            try:
                clocks = json.loads(clocks)
            except ValueError:
                clocks = None
        if not isinstance(clocks, list):
            out.append(row)
            continue
        marked = []
        for c in clocks:
            if isinstance(c, dict) and not c.get("skip_reason") and c.get("id") in bands:
                band, configured = bands[c["id"]]
                v = band_verdict(band, configured, c.get("median_tick_gap_sec"), bool(c.get("burst")))
                if v is not None:
                    c = dict(c, band_verdict=v)
            marked.append(c)
        out.append(dict(row, clocks=marked))
    return out


def complete_census_rows(rows: list[dict], need: int, warned: set) -> list[dict]:
    """The census windows that have a row for every registry clock. The measure pass writes one row per clock, one
    at a time (autocommit, about 43 s live for 46 clocks). A census read in the middle would be stored with some
    clocks and, once stored, never re-read, so a short window waits. Each short window is logged once per process
    (``temporal_self_census_incomplete``): a census that never fills (an interrupted pass, a failed skip write)
    is visible in the log, not silent. The 26 h late probe (LATE_PROBE_OVERRIDES) reads it again once it is full."""
    keep: list[dict] = []
    for row in rows:
        try:
            have = int(row.get("clock_count") or 0)
        except (TypeError, ValueError):
            have = 0
        if have >= need:
            keep.append(row)
            continue
        key = str(row.get("window_end"))
        if key not in warned:
            warned.add(key)
            logger.warning("temporal_self_census_incomplete window_end=%s rows=%s registry_clocks=%s: "
                           "not read until every clock has a row", key, have, need)
    return keep


QUERIES: tuple[SourceQuery, ...] = (
    SourceQuery("chat_turn", """
SELECT id, correlation_id, session_id, source, created_at,
  btrim(coalesce(prompt, '')) <> '' AS has_prompt, speaker,
  coalesce((client_meta->>'unsolicited')::boolean, false) AS unsolicited,
  client_meta->'attach' AS attach,
  client_meta->'attachments' AS attachments
FROM chat_history_log
WHERE created_at >= (%(lo)s::timestamptz AT TIME ZONE 'UTC') AND created_at < (%(hi)s::timestamptz AT TIME ZONE 'UTC')
"""),
    # What Orion said on autopilot beside a chat turn, and how that turn ended (2026-12-30-quick-ack-repair-design.md, part 7). Counts
    # only, never a line. Not a column of chat_turn above: a turn that died has no chat row.
    SourceQuery("autopilot_turn", """
SELECT message_id, max(session_id) AS session_id, max(ended_at) AS ended_at, max(turn_end) AS turn_end,
  bool_or(end_inferred) AS end_inferred, count(*) FILTER (WHERE kind = 'ack' AND line IS NOT NULL) AS acks, count(*) FILTER (WHERE kind = 'mutter') AS mutters,
  max(settled) FILTER (WHERE kind = 'ack') AS settled
FROM chat_autopilot_line l
WHERE l.message_id IN (SELECT e.message_id FROM chat_autopilot_line e WHERE e.ended_at >= %(lo)s AND e.ended_at < %(hi)s)
GROUP BY message_id
HAVING bool_and(turn_end IS NOT NULL) AND max(ended_at) >= %(lo)s AND max(ended_at) < %(hi)s
  AND bool_or(line IS NOT NULL)
""", optional_table="chat_autopilot_line", waits_for_grant=True),
    SourceQuery("curiosity_run", """
SELECT d.run_id, d.turn_started_at, d.decided_at, d.arm, d.offered, o.completed_at, o.turn_ok,
  o.n_tested, o.n_moved, o.n_formed
FROM curiosity_run_outcomes o JOIN curiosity_offer_decisions d USING (run_id)
WHERE o.completed_at >= %(lo)s AND o.completed_at < %(hi)s
""", slack=timedelta(days=1)),
    SourceQuery("visual_run", """
SELECT c.chain_id, c.created_at, c.theme_key, c.terminal_reason, a.started_at AS attempt_started_at,
  a.result_json->'detail'->>'state' AS thermal_state,
  a.stage_json->>'act_correlation_id' AS act_correlation_id
FROM reverie_visual_chain c LEFT JOIN LATERAL (
  SELECT started_at, result_json, stage_json FROM reverie_visual_attempt a
  WHERE a.result_json->>'chain_id' = c.chain_id ORDER BY started_at DESC LIMIT 1) a ON true
WHERE c.created_at >= %(lo)s AND c.created_at < %(hi)s
""", slack=timedelta(days=1)),
    SourceQuery("visual_deferral", """
SELECT attempt_id, started_at, outcome,
  json_build_object('reason', result_json->>'reason', 'refused', result_json->'refused',
    'detail', json_build_object('state', result_json->'detail'->>'state')) AS result_json
FROM reverie_visual_attempt
WHERE started_at >= %(lo)s AND started_at < %(hi)s
  AND outcome IS NOT NULL AND outcome <> 'produced' AND outcome <> ALL(%(in_flight)s)
"""),
    # A call made inside a hold is not a gpu_wait: it waits only for its own run's previous call, and
    # since #4217 it reads 'background' like its run (Orion's review of #4265, round 2: without this,
    # 7 days to 12-02 would have added 731 waits to 1,307, all the run waiting for itself). The
    # predicate reads the call's own admitted event (orion/gpu_pool/priority_ceiling.py).
    SourceQuery("gpu_wait", """
SELECT event_id, generated_at, event, holder, priority, work_class, waited_ms, turn_correlation_id
FROM gpu_pool_events
WHERE generated_at >= %(lo)s AND generated_at < %(hi)s
  AND priority = 'background' AND holder NOT LIKE 'http:%%'
  AND (event = 'unavailable' OR (event = 'granted' AND waited_ms >= 500))
  AND """ + not_a_hold_child_sql() + """
  AND """ + not_a_shadow_run_sql() + """
"""),
    SourceQuery("dream_cycle", """
SELECT cycle_id, trigger, status, started_at, ended_at, pressure, replay_count, hypothesis_count,
  json_build_object('pressure', json_build_object('since', cycle_json->'pressure'->>'since')) AS cycle_json
FROM dream_cycle
WHERE status = 'completed' AND ended_at >= %(lo)s AND ended_at < %(hi)s
""", slack=timedelta(days=1)),
    SourceQuery("dream_hypothesis", """
SELECT hypothesis_id, cycle_id, arm, created_at, expires_at, offered_at, offered_run_id
FROM dream_hypothesis WHERE created_at >= %(lo)s AND created_at < %(hi)s
"""),
    # Time is observed_at, else created_at; observed_at is indexed (and never null live: 0 of
    # 144,909 on 10-10), so the two branches keep the read off a 201 MB seq scan.
    # Act rows only (2026-11-07, ladder retirement PR 6): the act ledger's ``act:<verb>`` rows and the
    # cooling world act's ``self_regulate`` rows. The dispatch ladder's own kinds (summarize, maintain,
    # inspect) stopped with dispatch; reading a kind that cannot arrive any more is a dead source.
    SourceQuery("action_outcome", """
SELECT id, observed_at, created_at, claim_upheld, dispatch_kind, target_id, prediction_error, surprise_nats,
  surprise_kind, dispatch_id, signal_id, posterior_n, baseline
FROM substrate_action_outcomes WHERE observed_at >= %(lo)s AND observed_at < %(hi)s
  AND (dispatch_kind LIKE 'act:%%' OR dispatch_kind = 'self_regulate')
UNION ALL
SELECT id, observed_at, created_at, claim_upheld, dispatch_kind, target_id, prediction_error, surprise_nats,
  surprise_kind, dispatch_id, signal_id, posterior_n, baseline
FROM substrate_action_outcomes WHERE observed_at IS NULL AND created_at >= %(lo)s AND created_at < %(hi)s
  AND (dispatch_kind LIKE 'act:%%' OR dispatch_kind = 'self_regulate')
""", surprise_kind_from="substrate_action_outcomes"),
    # Time is the trigger's naive-UTC timestamp; the metacog row is written up to ~9 min later
    # (live p99 12.7 s, max 532 s), so the TEXT row time is only a lower-bounded superset. The
    # indexed TEXT prefix (a day wider, either separator) keeps it off a 611 MB seq scan; the
    # cast then decides exactly.
    SourceQuery("metacog_observation", """
SELECT m.id, m.correlation_id, m.severity, m.trigger_kind, m.timestamp, t.timestamp AS trigger_timestamp
FROM orion_metacog m LEFT JOIN LATERAL (
  SELECT timestamp FROM metacog_trigger t WHERE t.correlation_id = m.correlation_id
  ORDER BY timestamp LIMIT 1) t ON true
WHERE m.timestamp >= %(lo_key)s AND m.severity IN ('degraded', 'critical') AND m.timestamp::timestamptz >= %(lo)s
""", slack=timedelta(days=1)),
    SourceQuery("consolidation_window_close", """
SELECT memory_window_id, closed_at, turn_correlation_ids, close_reason, source_platform
FROM memory_consolidation_windows WHERE closed_at >= %(lo)s AND closed_at < %(hi)s
"""),
    SourceQuery("attention_row", """
SELECT entry_id, generated_at, process, correlation_id, attention_reason
FROM substrate_attention_schema WHERE generated_at >= %(lo)s AND generated_at < %(hi)s
"""),
    SourceQuery("attention_loop_raised", f"""
SELECT trace_id, loop_id, scope, correlation_id, created_at, description, target_type,
  EXISTS (SELECT 1 FROM chat_history_log c WHERE (c.correlation_id = t.correlation_id OR c.reply_turn_id = t.correlation_id)
          AND (btrim(coalesce(c.prompt, '')) = '' OR {speaker_is_juniper_sql("c")})) AS chat_turn,
  EXISTS (SELECT 1 FROM chat_history_log c WHERE (c.correlation_id = t.correlation_id OR c.reply_turn_id = t.correlation_id)
          AND position(lower(t.description) in lower(c.prompt)) > 0 AND {words_are_junipers_sql("c")}) AS words_in_prompt
FROM attention_salience_trace t
WHERE scope = 'chat' AND created_at >= %(lo)s AND created_at < %(hi)s
"""),
    SourceQuery("attention_loop_verdict", """
SELECT outcome_id, loop_id, verdict, actor, created_at
FROM attention_loop_outcome WHERE created_at >= %(lo)s AND created_at < %(hi)s
"""),
    SourceQuery("field_dominance_run", """
SELECT run_id, target_id, target_kind, started_at, ended_at, tick_count, min_streak_at_run, left_censored
FROM field_dominance_run WHERE ended_at >= %(lo)s AND ended_at < %(hi)s
""", slack=timedelta(hours=1)),
    SourceQuery("vision_percept", """
SELECT event_id, stream_id, event_type, entities, created_at
FROM vision_events
WHERE created_at >= %(lo)s AND created_at < %(hi)s
  AND jsonb_typeof(entities::jsonb) = 'array' AND jsonb_array_length(entities::jsonb) > 0
"""),
    # Read by write time (idx_episode_memory_created): available at created_at, so no slack.
    # Dream-channel rows share the dream.cycle run act (object_ref durable_run:<run_id>), same join as
    # dream_day (issue #4514). Chat distill is upkeep with no grammar act — act_correlation_id stays NULL.
    SourceQuery("memory_episode", """
SELECT m.memory_id::text AS memory_id, m.episode_id, m.purpose, m.occurred_at, m.created_at,
  a.act_correlation_id
FROM episode_memory m
LEFT JOIN LATERAL (
  SELECT correlation_id AS act_correlation_id FROM grammar_acts
  WHERE m.channel = 'dream' AND m.run_id IS NOT NULL
    AND actor = 'dream.cycle' AND object_ref = 'durable_run:' || m.run_id
  ORDER BY created_at ASC NULLS LAST, act_id ASC
  LIMIT 1
) a ON true
WHERE m.created_at >= %(lo)s AND m.created_at < %(hi)s AND m.occurred_at IS NOT NULL
"""),
    # Seam S1. The label column is selected only where identity was confirmed; the adapter
    # enforces the same rule again.
    SourceQuery("presence_transition", """
SELECT transition_id, presence_id, from_state, to_state, occurred_at, identity_confirmed,
  CASE WHEN identity_confirmed THEN label END AS label
FROM vision_presence_transition WHERE occurred_at >= %(lo)s AND occurred_at < %(hi)s
"""),
    SourceQuery("room_arrival", """
SELECT event_id, stream_id, narrative, created_at, event_type
FROM vision_events
WHERE event_type = 'room_arrival' AND created_at >= %(lo)s AND created_at < %(hi)s
"""),
    # Body car Phase 4 (spec 2026-12-08 section 4.3). Windowed on stored_at only: sql-writer's write time, on
    # Athena's clock. A row reaches Athena through the Pi's outbox, possibly hours after the Pi saw it, and the Pi
    # clock can be ahead or behind. The adapter clamps the Pi times to at most stored_at, so the order time
    # (arcs.AVAILABLE_AT_KINDS: the later of the Pi time and stored_at) is stored_at, inside the window it was read
    # in. A row sql-writer changes later (a camera witness folded in) gets a new stored_at and is read again.
    # The SQL pre-filters to terminal/now-worthy rows; the adapter applies the full rule.
    # Optional tables: until manual_migration_embodied_body_v1.sql is applied these kinds are skipped.
    # Phase 6 (2026-12-09 spec 6.5): why is Orion's reason for an Orion move, shown in the label; the column
    # comes from manual_migration_embodied_body_v2.sql (REQUIRED-BY this service, so a deploy applies it).
    # optional_column still reads why as NULL while the column is missing, so a database with v1 and without
    # v2 does not fail the whole chronicle window (the label then has no why-clause). An "admission:" refusal
    # never reaches the now, so it is not read at all; the adapter refuses it again. session_ended is not
    # now-worthy and stays out of the kind list below.
    SourceQuery("embodied_action", """
SELECT action_id, body_id, node, source, who, correlation_id, requested, applied, status, reason,
  motion_observed, witness_reason, timeline, started_at, ended_at, stored_at, why
FROM embodied_action
WHERE stored_at >= %(lo)s AND stored_at < %(hi)s
  AND status IN ('failed', 'timeout', 'stopped_by_safety', 'interrupted_manual_takeover', 'rejected', 'completed',
                 'unknown')
  AND NOT (status = 'rejected' AND COALESCE(reason, '') LIKE 'admission:%%')
""", optional_table="embodied_action", optional_column=("embodied_action", "why")),
    SourceQuery("embodied_body_event", """
SELECT event_id, body_id, node, kind, from_value, to_value, detail, observed_at, stored_at
FROM embodied_body_event
WHERE stored_at >= %(lo)s AND stored_at < %(hi)s
  AND kind IN ('link_lost', 'link_restored', 'fault', 'control_changed', 'session_opened')
""", optional_table="embodied_body_event"),
    # One row per ended roam: its last segment, with every stored segment and planner decision of the roam beside
    # it as JSON. Read once, in the window the last segment was stored in. A segment of the roam stored later than
    # its last one is not in the event.
    SourceQuery("embodied_roam", """
SELECT e.roam_id, e.stored_at,
       (SELECT COALESCE(jsonb_agg(to_jsonb(s)), '[]'::jsonb) FROM (
            SELECT segment_id, roam_id, lease_id, seq_no, started_by, intent, why, correlation_id, started_at,
                   ended_at, trace, events, driven_share, shift_px_total, stuck_count, escapes, roam_ended_reason
            FROM embodied_roam_segment WHERE roam_id = e.roam_id) s) AS segments,
       (SELECT COALESCE(jsonb_agg(to_jsonb(d)), '[]'::jsonb) FROM (
            SELECT decision_id, decided_at, chosen_by, chosen, outcome, place_id, place_is_new, options,
                   timings_ms, place_sure, place_refused, map_state
            FROM body_roam_decision WHERE roam_id = e.roam_id) d) AS decisions
FROM embodied_roam_segment e
WHERE e.stored_at >= %(lo)s AND e.stored_at < %(hi)s AND e.roam_ended_reason IS NOT NULL
""", optional_table="embodied_roam_segment", also_requires=("body_roam_decision",), optional_columns=(
        # manual_migration_body_house_map_v1.sql. A look's embedding is never read here.
        ("body_roam_decision", "place_sure"), ("body_roam_decision", "place_refused"),
        ("body_roam_decision", "map_state"))),
    SourceQuery("hub_browse", """
SELECT event_id, occurred_at, payload_json FROM temporal_self_event
WHERE source_kind = 'hub_browse' AND source_table = 'hub'
  AND occurred_at >= %(lo)s AND occurred_at < %(hi)s
"""),
    # Chores: the rows Hub wrote (scripts/chore_events.py). Same table as hub_browse, own kind.
    SourceQuery("chore", """
SELECT event_id, occurred_at, subject_ref, label, payload_json FROM temporal_self_event
WHERE source_kind = 'chore' AND source_table = 'hub'
  AND occurred_at >= %(lo)s AND occurred_at < %(hi)s
"""),
    SourceQuery("letter_chore", """
SELECT event_id, occurred_at, payload_json FROM temporal_self_event
WHERE source_kind = 'letter_chore' AND source_table = 'hub'
  AND occurred_at >= %(lo)s AND occurred_at < %(hi)s
"""),
    # A camera turned off or on from Hub (orion-hub scripts/camera_switch_routes.py).
    SourceQuery("camera_switch", """
SELECT event_id, occurred_at, payload_json FROM temporal_self_event
WHERE source_kind = 'camera_switch' AND source_table = 'hub'
  AND occurred_at >= %(lo)s AND occurred_at < %(hi)s
"""),
    # What a camera answered when Prime asked: the rows app/camera_answers.py wrote itself.
    SourceQuery("camera_answer", """
SELECT event_id, occurred_at, payload_json FROM temporal_self_event
WHERE source_kind = 'camera_answer' AND source_table = 'prime_look'
  AND occurred_at >= %(lo)s AND occurred_at < %(hi)s
"""),
    # A day of looking back: the rows app/look_back_event.py wrote itself.
    SourceQuery("look_back_day", """
SELECT event_id, occurred_at, payload_json FROM temporal_self_event
WHERE source_kind = 'look_back_day' AND source_table = 'look_back'
  AND occurred_at >= %(lo)s AND occurred_at < %(hi)s
"""),
    # Rest mode: the rows app/rest_transitions.py wrote itself.
    SourceQuery("rest_transition", """
SELECT event_id, occurred_at, payload_json FROM temporal_self_event
WHERE source_kind = 'rest_transition' AND source_table = 'rest_mode'
  AND occurred_at >= %(lo)s AND occurred_at < %(hi)s
"""),
    # Strain loop part 1: the regulation step's own rows in the event table (the chronicle's
    # copies of other kinds share the table; only regulation writes this kind).
    SourceQuery("arousal_transition", """
SELECT event_id, occurred_at, payload_json FROM temporal_self_event
WHERE source_kind = 'arousal_transition' AND source_table = 'regulation'
  AND occurred_at >= %(lo)s AND occurred_at < %(hi)s
"""),
    # Felt state (body economy Organ 5): the physiology node's own binding rows in the event table
    # (app/body_binding.py). Only the physiology node writes this kind; the adapter keeps their ids.
    SourceQuery("body_binding", """
SELECT event_id, occurred_at, payload_json FROM temporal_self_event
WHERE source_kind = 'body_binding' AND source_table = 'physiology'
  AND occurred_at >= %(lo)s AND occurred_at < %(hi)s
"""),
    # Self-monitor organ patch 2: the self_monitor node's own faculty rows (status changes, keepalives).
    SourceQuery("faculty_status_changed", """
SELECT event_id, occurred_at, payload_json FROM temporal_self_event
WHERE source_kind = 'faculty_status_changed' AND source_table = 'self_monitor'
  AND occurred_at >= %(lo)s AND occurred_at < %(hi)s
"""),
    # Feeling Patch 1 shadow node: budgeted feeling_transition rows written by app/feeling_store.py.
    SourceQuery("feeling_transition", """
SELECT event_id, occurred_at, payload_json FROM temporal_self_event
WHERE source_kind = 'feeling_transition' AND source_table = 'feeling'
  AND occurred_at >= %(lo)s AND occurred_at < %(hi)s
"""),
    # A feeling change that won attention: the rows orion-durable-runs wrote itself (app/feeling_store.py).
    SourceQuery("feeling_noticed", """
SELECT event_id, occurred_at, payload_json FROM temporal_self_event
WHERE source_kind = 'feeling_noticed' AND source_table = 'feeling'
  AND occurred_at >= %(lo)s AND occurred_at < %(hi)s
"""),
    # Issue #5646: one marker a local day that the daily rollup write failed.
    SourceQuery("feeling_rollup_lane_failed", """
SELECT event_id, occurred_at, payload_json FROM temporal_self_event
WHERE source_kind = 'feeling_rollup_lane_failed' AND source_table = 'feeling'
  AND occurred_at >= %(lo)s AND occurred_at < %(hi)s
"""),
    # A belief, finding or concept of Orion's that changed (orion-hub scripts/mind_changes.py). The words stay in the table: they are not
    # selected here. A reason added later (kind reason_added) is no new change. Available when written.
    SourceQuery("mind_change", """
SELECT change_id, node_key, kind, made_by, run_id, between_from, between_to, event_ids, created_at
FROM mind_change
WHERE kind IN ('words', 'closed', 'reopened', 'gone', 'returned') AND created_at >= %(lo)s AND created_at < %(hi)s
""", optional_table="mind_change"),
    # Orion plays Zelda (section F): one finished Retro session per row (orion-hub writes it at
    # session end). Available when WRITTEN (the later of ended_at and created_at;
    # arcs.event_available_at): a person's sitting (kind human_play) ends at its last button press and
    # its row is written 5 minutes later, when the gap is noticed, or later still by its recovery. A
    # read by ended_at alone that landed in between stored the row late and never folded it. The
    # ended_at bound keeps the read on the index (a row is written within a week of its end).
    # player_stated (game company patch 1, kind human_play) needs manual_migration_retro_watch_v1.sql;
    # looks (patch 2: notes Orion stored while watching the sitting) needs manual_migration_retro_watch_v2.sql.
    SourceQuery("retro_play", """
SELECT session_id, retro_session_id, lineage_id, game_id, game_title, kind, started_at, ended_at, summary,
  control_basis, human_may_be_in_control, played_together, human_share, decisions, predictions_met, predictions_unknown, rooms_new, deaths, memory_card_id,
  duration_sec, player_stated, looks, created_at
FROM retro_play_sessions
WHERE ended_at >= %(lo)s::timestamptz - interval '8 days' AND ended_at < %(hi)s
  AND greatest(ended_at, coalesce(created_at, ended_at)) >= %(lo)s
  AND greatest(ended_at, coalesce(created_at, ended_at)) < %(hi)s
""", optional_table="retro_play_sessions"),
    # Game company patch 3 (spec rev 4 section 8): a note Orion stored while a person played becomes an
    # event only once a line turn checked it against frames of the same moment and it held. The chronicle
    # never rewrites a stored event, so 'unchecked' and 'contradicted' looks are never read. Keyed and
    # available at settled_at (the adapter's occurrence time); the settled_at columns need
    # manual_migration_retro_lines_v1.sql (REQUIRED-BY this service).
    SourceQuery("retro_look", """
SELECT look_id, sitting_id, game_id, looked_at, note, verdict, outcome, settled_at, settled_by_line
FROM retro_watch_look
WHERE verdict = 'checked_holds' AND outcome = 'stored' AND settled_at IS NOT NULL
  AND settled_at >= %(lo)s AND settled_at < %(hi)s
""", optional_table="retro_watch_look"),
    # Episodes from the street (PR #2763 item 1), three reads of one kind; the adapter
    # (sources.street_event) decides every rule again, these only narrow the rows.
    # 1. Published clean motion stories, with the spot-check verdict counts of the newest rules version
    #    (vision_rollup.py story_gate's rule). The gate is read as of the read, not as of the story:
    #    a re-fold after Juniper's tally or the rules version moves can keep a different set. One
    #    story per walking-together group: a story is skipped when a lower-id member of its group
    #    qualifies too (live groups list every member symmetrically). Available when WRITTEN (the later
    #    of ended_at and created_at; arcs.event_available_at): a story is written a median 49 s after it
    #    ends (p99 20 min, 7 days to 10-23), and one read by ended_at that landed after the read lag was
    #    stored late and never folded. The started_at bound keeps the read on the published index.
    #    SourceReader._street_story_extras then adds the visit links and Juniper's word on the name.
    SourceQuery("street_event", """
WITH gate AS (SELECT max(rules_version) AS v FROM vision_motion_story WHERE published AND clean),
counts AS (
  SELECT json_object_agg(verdict, n) AS c FROM (
    SELECT CASE WHEN vd.cant_tell THEN 'cant_tell' ELSE vd.verdict END AS verdict, count(*) AS n
    FROM vision_motion_story_verdict vd JOIN vision_motion_story vs ON vs.story_id = vd.story_id, gate
    WHERE vs.published AND vs.clean AND vs.rules_version = gate.v GROUP BY 1) x
  WHERE verdict IS NOT NULL)
SELECT 'motion_story' AS origin, s.story_id, s.stream_id, s.kind, s.started_at, s.ended_at, s.speed_class,
  s.dir_lateral, s.dir_depth, s.name_label, s.individual_id, s.companion_kinds, s.together_story_ids,
  s.published, s.clean, s.rules_version, s.created_at, gate.v AS gate_rules_version, counts.c AS gate_counts
FROM vision_motion_story s CROSS JOIN gate CROSS JOIN counts
WHERE s.published AND s.clean AND s.started_at >= %(lo)s::timestamptz - interval '1 day' AND s.started_at < %(hi)s
  AND greatest(s.ended_at, coalesce(s.created_at, s.ended_at)) >= %(lo)s
  AND greatest(s.ended_at, coalesce(s.created_at, s.ended_at)) < %(hi)s
  AND s.stream_id <> ALL(%(room_streams)s) AND s.kind = ANY(%(story_kinds)s)
  AND NOT EXISTS (
    SELECT 1 FROM vision_motion_story t
    WHERE t.story_id = ANY(s.together_story_ids) AND t.story_id < s.story_id AND t.published AND t.clean
      AND t.rules_version = s.rules_version AND t.stream_id = s.stream_id AND t.kind = ANY(%(story_kinds)s))
""", optional_table="vision_motion_story",
                also_requires=("vision_motion_story_verdict",)),
    # 2. Doorbell rings (orion-vision-retina writes one vision_events row per Ring push).
    SourceQuery("street_event", """
SELECT 'doorbell_ring' AS origin, event_id, stream_id, event_type, created_at
FROM vision_events WHERE event_type = 'doorbell_ring' AND created_at >= %(lo)s AND created_at < %(hi)s
"""),
    # 3. Graded handoffs from sql-writer's StreetEventV1 outbox. The event's occurred_at is the time;
    #    the row is written after it, so created_at (widened by slack for clock skew between the
    #    story times and sql-writer's clock) bounds the read from below. No SQL cast of occurred_at:
    #    one malformed row would fail the whole window; the adapter parses it and the reader keeps
    #    only events available in [lo, hi). The table holds a handful of rows (5 ever, to 10-23).
    SourceQuery("street_event", """
SELECT 'street_event' AS origin, event_id, handoff_id, event, created_at
FROM vision_handoff_street_outbox
WHERE created_at >= %(lo)s AND kind IN ('handoff_met', 'handoff_late', 'handoff_missed')
""", slack=timedelta(minutes=10), optional_table="vision_handoff_street_outbox"),
    # Office sessions (office camera design PR #3127 step B): one FINAL row per visit to a room camera
    # (orion-sql-writer app/vision_office_sessions.py). Available at closed_at (when the row became
    # final, never rewritten after), so the window is on closed_at and needs no slack.
    SourceQuery("office_session", """
SELECT session_id, stream_id, status, started_at, ended_at, closed_at, who_text, label, unknown_people, ask_id
FROM vision_office_session
WHERE status = 'closed' AND closed_at >= %(lo)s AND closed_at < %(hi)s AND stream_id = ANY(%(room_streams)s)
""", optional_table="vision_office_session"),
    # Orion's now, patch 1 (integration design A1). Each is optional: a missing table skips the kind.
    # A finished reading: a closed hub.world_pulse_read act, available at closed_at. Readings run up to
    # ~5 h (live max 5.2 h, p99 1 h, to 11-15), so opened_at (the indexed column) is widened by a day.
    # The seed title joins by the seed id ('reading:<uuid>') or a digest seed's request id.
    SourceQuery("reading_turn", """
SELECT a.act_id, a.object_ref, a.correlation_id, a.opened_at, a.closed_at, a.outcome_value, a.outcome_note,
  a.surprise_nats, a.surprise_kind, s.title AS seed_title
FROM grammar_acts a LEFT JOIN LATERAL (
  SELECT title FROM world_pulse_read_seed s
  WHERE s.seed_id = 'reading:' || a.correlation_id OR s.request_id::text = a.correlation_id
  ORDER BY s.created_at DESC LIMIT 1) s ON true
WHERE a.verb = 'look' AND a.actor = 'hub.world_pulse_read' AND a.opened_at >= %(lo)s
  AND a.closed_at >= %(lo)s::timestamptz + interval '1 day' AND a.closed_at < %(hi)s
""", slack=timedelta(days=1), optional_table="grammar_acts", also_requires=("world_pulse_read_seed",),
        surprise_kind_from="grammar_acts"),
    # A scored exceedance forecast, available at scored_at (scored up to ~11 min after its window ends).
    # Joint-surprise rows scored for a target inside the same window ride along as related refs.
    SourceQuery("prediction_surprise", """
SELECT e.exceedance_id, e.series_id, e.name, e.threshold, e.window_start, e.window_end, e.probability,
  e.n_paths, e.scored_at, e.hit_raw, e.max_raw,
  ARRAY(SELECT j.joint_id FROM prediction_joint_surprise j WHERE j.status = 'scored'
        AND j.target_ts >= e.window_start AND j.target_ts <= e.window_end ORDER BY j.joint_id) AS joint_ids
FROM prediction_exceedance e
WHERE e.scored_at IS NOT NULL AND e.scored_at >= %(lo)s AND e.scored_at < %(hi)s
""", optional_table="prediction_exceedance", also_requires=("prediction_joint_surprise",)),
    # A finished randomised experiment run (Family C, 2026-11-16): orion-prediction's ONE pooled result row per
    # run, available at created_at. Blocks and nights are not experiences; the run's result is.
    SourceQuery("experiment_result", f"""
SELECT estimate_id, action, series_id, effect, ci_lo, ci_hi, p_value, details, created_at
FROM prediction_effect_estimate
WHERE ((claim_kind = 'experimental_effect' AND details->>'estimator' IN ({", ".join(f"'{e}'" for e in EXPERIMENT_RESULT_ESTIMATORS)}))
       OR (claim_kind = 'observational_effect' AND details->>'estimator' IN ({", ".join(f"'{e}'" for e in OBSERVED_RESULT_ESTIMATORS)})))
  AND created_at >= %(lo)s AND created_at < %(hi)s
""", optional_table="prediction_effect_estimate"),
    # One night's day dream (day-dream spec Patch 2): one dream_day row a Denver day, available at created_at.
    SourceQuery("dream_day", """
SELECT d.day, d.run_id, d.produced, d.note, d.memories_written, d.memory_ids, d.kept, d.dropped, d.new,
  d.items_dropped, d.refs_dropped, d.day_text, d.created_at,
  a.act_correlation_id
FROM dream_day d
LEFT JOIN LATERAL (
  -- One act per run_id: retries/backfills can share object_ref; first open wins (deterministic).
  SELECT correlation_id AS act_correlation_id FROM grammar_acts
  WHERE actor = 'dream.cycle' AND object_ref = 'durable_run:' || d.run_id
  ORDER BY created_at ASC NULLS LAST, act_id ASC
  LIMIT 1
) a ON true
WHERE d.created_at >= %(lo)s AND d.created_at < %(hi)s
""", optional_table="dream_day"),
    # A Prime thought: a closed prime/infer act, available at closed_at. Most close in seconds; one
    # closed 2.3 days late (live, to 11-15), so opened_at is widened by three days.
    SourceQuery("prime_thought", """
SELECT act_id, object_ref, correlation_id, opened_at, closed_at, outcome_value, outcome_note, surprise_nats,
  surprise_kind
FROM grammar_acts
WHERE verb = 'infer' AND actor = 'prime' AND opened_at >= %(lo)s
  AND closed_at >= %(lo)s::timestamptz + interval '3 days' AND closed_at < %(hi)s
""", slack=timedelta(days=3), optional_table="grammar_acts", surprise_kind_from="grammar_acts"),
    # One curiosity-replica thought (issue #4257): a closed reply thought, or a closed answer to Prime, available at
    # closed_at. Plans (curiosity_replica_plan:*) are never read: the replica plans only replica_order runs, so a plan
    # in the now would tell Orion which runs drew that arm of the three-arm curiosity test (issue #3183).
    # This query reads the raw table (the postgres role's search_path is "$user", public). The read-role view
    # (orion_scope.grammar_acts, issue #4858) nulls the outcome numbers this event carries.
    # Answer horizons are 24 h, so opened_at (the indexed column) is widened by two days.
    SourceQuery("replica_thought", """
SELECT act_id, actor, verb, object_ref, correlation_id, opened_at, closed_at, outcome_value, outcome_note,
  surprise_nats, surprise_kind
FROM grammar_acts
WHERE actor IN ('curiosity.replica', 'curiosity.replica.answer') AND opened_at >= %(lo)s
  AND closed_at >= %(lo)s::timestamptz + interval '2 days' AND closed_at < %(hi)s
  AND object_ref NOT LIKE 'curiosity_replica_plan:%%'
""", slack=timedelta(days=2), optional_table="grammar_acts", surprise_kind_from="grammar_acts"),
    # One reverie (reveries that ask, Patch 1): one reverie_question row, available at created_at. The question
    # text is the label (orion-thought checked it before writing); seed_material is never read here.
    SourceQuery("reverie_question", """
SELECT question_id, thread_id, seed_kind, seed_refs, question, none_reason, refused_reason, routed_to,
  correlation_id, created_at
FROM reverie_question WHERE created_at >= %(lo)s AND created_at < %(hi)s
""", optional_table="reverie_question"),
    # Integration patch 7a (#3429). An intention closing: Prime's closed make intention:<concern_id> act, available
    # at closed_at. The take act's horizon is the concern's 72 h + 1 h (orion/prime/intention.py; live horizons up to
    # 3d01h), and an expired take closes at that horizon, so opened_at is widened by four days. The carry run's own act (durable.intention, or durable.letter_chore for a letter fix; object_ref
    # durable_run:intention-<concern_id>) rides along when one ran (a refused order has none).
    SourceQuery("intention_close", """
SELECT a.act_id, a.object_ref, a.trace_id, a.correlation_id, a.opened_at, a.closed_at, a.outcome_value,
  a.outcome_note, a.surprise_nats, a.surprise_kind, r.act_id AS run_act_id, r.outcome_note AS run_outcome_note
FROM grammar_acts a LEFT JOIN LATERAL (
  SELECT act_id, outcome_note FROM grammar_acts r
  WHERE r.verb = 'make' AND r.opened_at >= a.opened_at AND r.opened_at <= a.closed_at AND r.actor IN ('durable.intention', 'durable.letter_chore')
    AND r.object_ref = 'durable_run:intention-' || substr(a.object_ref, 11)
  ORDER BY r.opened_at ASC LIMIT 1) r ON true
WHERE a.actor = 'prime' AND a.verb = 'make' AND a.object_ref LIKE 'intention:%%' AND a.opened_at >= %(lo)s
  AND a.closed_at >= %(lo)s::timestamptz + interval '4 days' AND a.closed_at < %(hi)s
""", slack=timedelta(days=4), optional_table="grammar_acts", surprise_kind_from="grammar_acts"),
    # A written day letter: one orion_day_letter row a Denver day, available at created_at. Only the threads
    # section is read (carry_forward_md); the letter body is counted, never copied.
    SourceQuery("day_letter", """
SELECT letter_date, run_id, carry_forward_md, length(note_md) AS note_chars, created_at
FROM orion_day_letter WHERE created_at >= %(lo)s AND created_at < %(hi)s
""", optional_table="orion_day_letter"),
    # A Prime choice the personality loop folded: a personality_evidence row of lane prime, available at
    # created_at (folded 9-22 min after the choice, live to 11-25). occurred_at (indexed with lane) is widened
    # by three days, so a personality loop that catches up after a day down still emits. The leaning it folded into joins for its name and status.
    SourceQuery("personality_choice", """
SELECT e.evidence_id, e.lane, e.source_ref, e.occurred_at, e.excerpt, e.disposition_id, e.similarity, e.meta,
  e.created_at, d.name AS disposition_name, d.status AS disposition_status
FROM personality_evidence e LEFT JOIN personality_disposition d ON d.disposition_id = e.disposition_id
WHERE e.lane = 'prime' AND e.occurred_at >= %(lo)s
  AND e.created_at >= %(lo)s::timestamptz + interval '3 days' AND e.created_at < %(hi)s
""", slack=timedelta(days=3), optional_table="personality_evidence", also_requires=("personality_disposition",)),
    # Issue #5348: one sitting in which Orion chose outside Prime. ``fresh`` finds sittings with a row stored in the
    # window, then every row of each is read, so a sitting cut by a window's edge comes out once and whole, in the
    # window its last row lands in (sources.choice_sitting available_at). Rows of one sitting share occurred_at.
    # slack: a sitting short of a row is offered SITTING_GRACE (10 min) after its last one.
    SourceQuery("choice_sitting", f"""
WITH fresh AS (
  SELECT DISTINCT c.lane, c.occurred_at, {CHOICE_SITTING_KEY} AS sitting FROM personality_choice c
  WHERE c.lane IN ('reading', 'curiosity', 'outreach') AND c.created_at >= %(lo)s AND c.created_at < %(hi)s)
SELECT f.sitting, f.lane, f.occurred_at, max(c.created_at) AS last_row_at, bool_or(c.declined_all) AS declined_all,
  max(c.picks_in_decision)::int AS picks_expected, max(c.correlation_id) AS correlation_id,
  max(CASE WHEN jsonb_typeof(c.alternatives) = 'array' THEN jsonb_array_length(c.alternatives) ELSE 0 END)::int AS turned_down,
  json_agg(json_build_object('choice_id', c.choice_id, 'text', c.chosen->>'text') ORDER BY c.choice_id) AS picks
FROM fresh f JOIN personality_choice c ON c.lane = f.lane AND c.occurred_at = f.occurred_at AND {CHOICE_SITTING_KEY} = f.sitting
GROUP BY f.sitting, f.lane, f.occurred_at
""", slack=timedelta(minutes=15), optional_table="personality_choice"),
    # Act consequence bets Patch 2 (#3953): a goal episode that got its verdict, available at verdict_at (the
    # sql-writer grader writes it once every serving act settled; partial index ix_field_goal_episode_verdict_at).
    # verdict_at is written once and never moves, so the window is exact (no slack). optional_table only checks the
    # table: the verdict columns arrive with manual_migration_field_goal_episode_verdict_v1.sql, which names
    # orion-durable-runs in REQUIRED-BY, so the deploy wrapper refuses this service until it is applied (without it
    # this query would fail the whole window).
    SourceQuery("goal_episode", """
SELECT episode_id, field_target_id, first_artifact_id, first_ts, last_ts, verdict, verdict_at, acts_n, acts_used_n,
  failure_discount_after, verdict_detail_json, verdict_rule
FROM field_goal_episode WHERE verdict_at >= %(lo)s AND verdict_at < %(hi)s
""", optional_table="field_goal_episode"),
    # Swing B slice 2: one closed project step, available at closed_at (written once, never moved, so the
    # window is exact). optional_table: manual_migration_orion_project_v2.sql may not be applied yet; a missing
    # table skips this kind and must not fail the chronicle window.
    # workdir: manual_migration_orion_project_v3.sql (REQUIRED-BY includes orion-durable-runs, so a
    # deploy of this service applies v3). optional_column still reads workdir as NULL when the
    # column is missing, so a database with the step table and without v3 does not fail the window.
    # v4 is the correlation unique index (REQUIRED-BY orion-hub). This SELECT does not use it.
    # project_title / project_why: the experience label names the project, not only the commit hash.
    # orion_project is the v1 table. If it is missing, skip this kind rather than fail the window.
    SourceQuery("project_step", """
SELECT s.step_id, s.project_id, s.correlation_id, s.produced, s.artifact, s.note, s.closed_at, s.workdir,
  p.title AS project_title, p.why AS project_why
FROM orion_project_step s
LEFT JOIN orion_project p ON p.project_id = s.project_id
WHERE s.closed_at >= %(lo)s AND s.closed_at < %(hi)s
""", optional_table="orion_project_step", also_requires=("orion_project",),
                optional_column=("orion_project_step", "workdir")),
    # Layer A1 close (#4503): one experience per daily measure window. Available at window_end
    # (written once per Denver day, replaced on a same-day recompute, so the id is stable).
    # optional_table: the measure table is created by manual_migration_rhythm_clock_measure_v1.sql.
    # A database without it skips this kind and must not fail the chronicle window.
    SourceQuery("rhythm_measure", """
SELECT window_end,
  count(*)::int AS clock_count,
  count(*) FILTER (WHERE skip_reason IS NULL)::int AS measured_count,
  count(*) FILTER (WHERE burst AND skip_reason IS NULL)::int AS burst_count,
  count(*) FILTER (WHERE skip_reason IS NOT NULL)::int AS skipped_count,
  max(load_holds_ge_10m) AS load_holds_ge_10m,
  json_agg(json_build_object(
    'id', clock_id,
    'window_length_sec', COALESCE(window_length_sec, extract(epoch FROM (window_end - window_start))),
    'rate_period_sec', rate_period_sec,
    'median_tick_gap_sec', median_tick_gap_sec,
    'spread', spread,
    'last_event_phase', last_event_phase,
    'burst', burst,
    'skip_reason', skip_reason,
    'source_first_tick_at', source_first_tick_at,
    'source_coverage_sec', source_coverage_sec,
    'phase_carried_from', phase_carried_from
  ) ORDER BY clock_id) AS clocks
FROM rhythm_clock_measure
WHERE window_end >= %(lo)s AND window_end < %(hi)s
GROUP BY window_end
HAVING count(*) FILTER (WHERE skip_reason IS NULL) > 0
  -- Completeness (a row for every registry clock) is checked in Python, in complete_census_rows, so a census held
  -- back is logged, not dropped in silence.
""", optional_table="rhythm_clock_measure", optional_columns=(
        ("rhythm_clock_measure", "source_first_tick_at"),
        ("rhythm_clock_measure", "source_coverage_sec"),
        ("rhythm_clock_measure", "phase_carried_from"),
    )),
    # The weekly integration measure (issue #3296): one row per run, read by when it was stored and never changed after.
    # waits_for_grant: this service fills the table under the same grant, so until the grant is there nothing is in it.
    SourceQuery("integration_measure", f"""
SELECT {', '.join(IntegrationMeasureV1.model_fields)}, stored_at
FROM integration_measure
WHERE stored_at >= %(lo)s AND stored_at < %(hi)s
""", optional_table="integration_measure", waits_for_grant=True),
    # Swing A (PR #4603): one settled curiosity finding bet, available at settled_at (orion-prediction writes the
    # graded row once, insert-only, so the window is exact). The clause (why, expected) is Hub's
    # curiosity_finding_bet row. optional_table: a database without manual_migration_curiosity_finding_bet_v1.sql
    # skips this kind and never fails the chronicle window.
    SourceQuery("finding_bet", """
SELECT s.bet_id, s.correlation_id, s.faculty, s.status, s.void_reason,
  COALESCE(b.stated_p, s.stated_p) AS stated_p,   -- the clause's float8 first: the graded row's real holds 0.89999998
  s.observed, s.hit, s.settled_at,
  b.run_id, b.why, b.deadline, b.clamped,
  CASE WHEN b.expected_op = 'between' THEN 'between ' || b.expected_a || ' and ' || b.expected_b
       WHEN b.expected_op IS NOT NULL THEN b.expected_op || ' ' || b.expected_a END AS expected_text
FROM prediction_turn_self_bet s
LEFT JOIN curiosity_finding_bet b ON b.run_id = substr(s.correlation_id, 9)   -- 'finding:<run_id>', key lookup
WHERE s.faculty = 'curiosity.finding' AND s.status IN ('happened', 'not_happened')   -- void is not experience
  AND s.settled_at >= %(lo)s AND s.settled_at < %(hi)s
""", optional_table="curiosity_finding_bet", also_requires=("prediction_turn_self_bet",)),
    # Expecting: one settled guess Orion made with their picture, available at settled_at (orion-prediction writes the row once,
    # insert-only). The guess made without the picture is a comparison and never an event.
    SourceQuery("expectation_result", f"""
SELECT e.expectation_id, e.version_id, e.run_id, e.with_picture, e.claim_ids, e.item_text, e.family, e.usual, e.usual_n, e.usual_kind,
  e.word, e.stated, e.act_id, e.orion_can_cause, e.opened_at, e.deadline, r.result, r.unknown_reason, r.seen_ref, r.surprise_nats, r.weight, r.settled_at,
  -- One silence can answer "within 3 hours", "within 12 hours" and "a reply to my message". Its surprise is told once: by the one known first.
  e.family = 'juniper_message' AND (EXISTS (
    SELECT 1 FROM mind_expectation o JOIN mind_expectation_result s USING (expectation_id)
    WHERE o.family = e.family AND o.with_picture AND o.act_id IS NULL AND o.opened_at < e.deadline AND e.opened_at < o.deadline
      AND s.result = r.result AND s.surprise_nats >= {SURPRISE_BAR_FLOOR!r} AND (s.settled_at, o.expectation_id) < (r.settled_at, e.expectation_id))
  OR EXISTS (
    SELECT 1 FROM grammar_acts a WHERE a.signal_id = 'juniper_replied' AND a.actor = 'hub.outreach' AND a.opened_at < e.deadline
      AND a.horizon_at > e.opened_at AND a.closed_at <= r.settled_at AND (a.outcome_value > 0) = (r.result = 'happened')
      AND to_jsonb(a) ->> 'surprise_kind' = 'surprisal' AND (to_jsonb(a) ->> 'surprise_nats')::float8 >= {SURPRISE_BAR_FLOOR!r})
  ) AS surprise_told
FROM mind_expectation_result r JOIN mind_expectation e USING (expectation_id)
WHERE e.with_picture AND r.settled_at >= %(lo)s AND r.settled_at < %(hi)s
""", optional_table="mind_expectation_result", also_requires=("mind_expectation", "grammar_acts")),
    # Code-review body-change Patch 3 (#4463): one written review brief, available when the mirror row turned written
    # (updated_at; nothing updates a written row again). written_at is the ledger's own time, which a retry passes back
    # unchanged, so a mirror write that lands late would sit behind the window (review finding). Live 2026-12-09:
    # updated_at - written_at p50 0.8 s, max 3.6 min. Only the checked impact
    # field, the flags, the organ ids of one body map and the live-check count are read from payload_json:
    # never the whole payload. optional_table: manual_migration_body_change_review_event_v1.sql (Patch 1).
    # Organ ids (Orion's review, PR #4812): the prompt-time map (body_map, what Orion was shown) when it holds entries,
    # else the write-time map (write_body_map, the same files mapped when the brief was written). Live 2026-12-09:
    # body_map was [] on all 134 written rows (Hub's preview times out), write_body_map held entries on 114.
    # organ_map names which map the ids came from: prompt, write, or NULL (neither held an entry).
    SourceQuery("body_change_review", """
SELECT turn_id, brief_id, pr_number, thread_id, round_index, status, correlation_id, occurred_at, written_at,
  GREATEST(updated_at, written_at) AS available_at,
  payload_json->>'impact' AS impact,
  NULLIF(btrim(payload_json->>'refusal_reason'), '') AS refusal_reason,
  (fence_json IS NOT NULL) AS had_fence,
  payload_json->'flags' AS flags,
  m.organ_map,
  (SELECT COALESCE(json_agg(DISTINCT e->>'organ_id') FILTER (WHERE COALESCE(e->>'organ_id', '') <> ''), '[]'::json)
     FROM jsonb_array_elements(CASE m.organ_map WHEN 'prompt' THEN payload_json->'body_map'
                                               WHEN 'write' THEN payload_json->'write_body_map'
                                               ELSE '[]'::jsonb END) e) AS organ_ids,
  CASE WHEN jsonb_typeof(payload_json->'live_checks') = 'array'
       THEN jsonb_array_length(payload_json->'live_checks') END AS live_checks_n
FROM body_change_review_event
CROSS JOIN LATERAL (SELECT CASE
    WHEN jsonb_typeof(payload_json->'body_map') = 'array' AND jsonb_array_length(payload_json->'body_map') > 0
      THEN 'prompt'
    WHEN jsonb_typeof(payload_json->'write_body_map') = 'array' AND jsonb_array_length(payload_json->'write_body_map') > 0
      THEN 'write' END AS organ_map) m
WHERE status = 'written' AND brief_id IS NOT NULL
  AND GREATEST(updated_at, written_at) >= %(lo)s AND GREATEST(updated_at, written_at) < %(hi)s
""", optional_table="body_change_review_event"),
    # Orion's wants (issue #4693): one experience per act on a want (spoke / changed / dropped), available at
    # `at`. Insert-only (sql-writer from orion:dig:want), so the window is exact. optional_table: a database
    # without manual_migration_orion_want_v1.sql skips this kind and never fails the chronicle window.
    SourceQuery("orion_want", """
SELECT event_id, want_id, action, words, status, at, turn_corr, supersedes_event_id
FROM orion_want_event
WHERE at >= %(lo)s AND at < %(hi)s
""", optional_table="orion_want_event"),
    # What Orion said about somebody they opened: one experience per act that was not refused, read by when it was stored. The name is the one
    # they were known by when this was read. waits_for_grant: without the migration or the grant only this kind is skipped.
    SourceQuery("someone_moment", """
SELECT e.event_id, e.person_id, e.action, e.because, e.at, e.stored_at, e.turn_corr, e.refused,
  coalesce(nullif(btrim(e.said_name), ''), nullif(btrim(to_jsonb(p) ->> 'said_name'), ''), nullif(btrim(p.display_name), '')) AS name
FROM orion_someone_event e LEFT JOIN person p ON p.person_id = e.person_id
WHERE e.stored_at >= %(lo)s AND e.stored_at < %(hi)s AND e.refused IS NULL
  AND e.action IN ('open', 'matters', 'let_go', 'did_not_survive')
""", optional_table="orion_someone_event", also_requires=("person",), waits_for_grant=True),
    # One event of a with-you ask. waits_for_grant: without the migration or the grant only this kind is skipped.
    SourceQuery("with_you_ask", """
SELECT e.event_id, e.ask_id, e.act, e.decision, e.words, e.at, e.told_at, e.told_corr,
  a.want_id, a.try_event_id, a.source_kind, a.source_ref, a.status
FROM orion_with_you_event e JOIN orion_with_you a ON a.ask_id = e.ask_id
WHERE e.at >= %(lo)s AND e.at < %(hi)s
""", optional_table="orion_with_you_event", also_requires=("orion_with_you",), waits_for_grant=True),
    # Pursuits: one experience per moment (app/pursuit_store.py, this service, insert-only), so the window is exact. The end of a turn
    # counts only for a turn that started by itself: a chat turn is in the diary already, and one chat would make three moments.
    SourceQuery("pursuit_moment", """
SELECT m.moment_id, m.pursuit_id, m.turn_no, m.verdict, m.said_by, m.turn_id, m.run_id, m.self_started, m.next_kind, m.wake_at, m.wait_ref,
  m.held_by, m.held_sec, m.act_id, m.at, jsonb_array_length(m.left_refs) AS left_count, p.words, p.want_id,
  -- What the turn that took it up had read. Only things nobody can judge (a helper's reads, an unchecked page, marks that could not be read),
  -- or no answer at all: 'unseen', which is not 'marked'.
  (SELECT CASE WHEN cardinality(e.outside_sources) = 0 THEN 'clean' WHEN e.outside_sources IS NULL OR NOT EXISTS (SELECT 1 FROM unnest(e.outside_sources) s
    WHERE NOT (s IN ('Agent', 'Task', 'dig_marks_unread') OR starts_with(s, 'unchecked_page:'))) THEN 'unseen' ELSE 'marked' END FROM orion_pursuit_moment e
   WHERE e.pursuit_id = m.pursuit_id AND e.turn_no = 1 AND e.verdict = 'turn_ended') AS words_mark
FROM orion_pursuit_moment m JOIN orion_pursuit p USING (pursuit_id)
WHERE m.at >= %(lo)s AND m.at < %(hi)s AND (m.verdict <> 'turn_ended' OR m.self_started)
""", optional_table="orion_pursuit_moment", also_requires=("orion_pursuit",), waits_for_grant=True),
    # Stage D (issue #5158): one experience per finding that came on Prime's agenda, available when its item was first stored
    # (app/prime_agenda.py never moves stored_at). The first item only: after the saved agenda was lost, the same finding can come
    # on it again. The content stays in exploration_finding. independent and acts_checked are the look's, as it is graded now.
    # slack: found_at is another service's clock, so it can sit a little after stored_at. The migration and its grants come first:
    # manual_migration_prime_agenda_v1.sql, scripts/sql/2026-12-16_grant_orion_durable_runs_prime_agenda.sql.
    SourceQuery("exploration_finding", """
SELECT i.finding_id, i.label, i.stored_at AS available_at, f.kind, f.found_at,
  (f.measure_json->>'surprise_nats')::float8 AS surprise_nats,
  l.independent, (l.grading_json->>'acts_checked')::int AS acts_checked
FROM prime_agenda_item i JOIN exploration_finding f ON f.finding_id = i.finding_id
LEFT JOIN scout_look l ON l.look_id = f.look_id
WHERE i.kind = 'finding' AND i.stored_at >= %(lo)s AND i.stored_at < %(hi)s
  AND NOT EXISTS (SELECT 1 FROM prime_agenda_item o WHERE o.finding_id = i.finding_id
                  AND (o.stored_at, o.item_id) < (i.stored_at, i.item_id))
""", slack=timedelta(minutes=10), optional_table="prime_agenda_item", also_requires=("exploration_finding", "scout_look"),
                waits_for_grant=True),
    # A camera's name for somebody that a turn carried to Orion (name_told in orion/temporal_self/sources.py says what proves it).
    # Found through the turn's first row: cockpit_turn_sighting is large and only that row has a time index (live 2026-12-25: 6 hours
    # in 27 ms; the longest turn of 3 days took 2 h 18 min). Any kind of turn counts, not only chat. Two things prove
    # that a model read the brief: fcc_served_model, taken from the model's own reply, and that the turn is no resumed attempt. Such an attempt
    # stores a new brief, but the tool then sends only "Resumed after an interruption" (orion/harness/session_resume.py; live, 48 of them with a model in 7 days). The number of steps does not: with start-up hooks the tool writes
    # five of its own first, and a turn stopped there got no word from the model (live 2026-12-25, 14 days: 75 of the 79 turns with five
    # steps). A turn cut before its record had a model can be missed. Available when the turn's record was stored. One telling only: a
    # stored moment is never offered again. A belief that turned silent since then is left out. ts and created_at are naive UTC.
    # may_resume is Hub's own word on the turn's first row. Such a turn whose record gives no reason lost its stamp, or
    # the harness could not plan a session and sent the whole prompt after all (fcc_session_resume_plan_failed). They look the same: no moment.
    # Unlike the other kinds that wait for a grant, other services fill these tables: a name told before the grant is there has no moment.
    SourceQuery("name_told", """
SELECT DISTINCT ON (n.told->>'visit_id', n.told->>'person_label')
  n.told->>'belief_id' AS belief_id, n.told->>'visit_id' AS visit_id, n.told->>'visit_kind' AS visit_kind, n.told->>'person_label' AS said_label, n.told->>'stream_id' AS stream_id,
  n.told->>'top_clue' AS top_clue, n.told->>'last_seen_at' AS last_seen_at, s.correlation_id, s.seq,
  s.ts AT TIME ZONE 'UTC' AS told_at, t.created_at AT TIME ZONE 'UTC' AS traced_at
FROM cockpit_turn_sighting c
JOIN harness_turn_trace t ON t.correlation_id = c.correlation_id
JOIN cockpit_turn_sighting s ON s.correlation_id = c.correlation_id AND s.stage = 'situation'
CROSS JOIN LATERAL jsonb_array_elements(CASE WHEN jsonb_typeof(s.raw->'diagnostics'->'face_names_told') = 'array'
                                             THEN s.raw->'diagnostics'->'face_names_told' ELSE '[]'::jsonb END) AS n(told)
WHERE c.stage = 'ingress' AND c.seq = 0
  AND c.ts >= (%(lo)s::timestamptz AT TIME ZONE 'UTC') - interval '6 hours' AND c.ts < %(hi)s::timestamptz AT TIME ZONE 'UTC'
  AND t.created_at >= %(lo)s::timestamptz AT TIME ZONE 'UTC' AND t.created_at < %(hi)s::timestamptz AT TIME ZONE 'UTC'
  AND t.run_artifact->>'fcc_served_model' <> ''
  AND coalesce(t.run_artifact->'session_continuation'->>'reason', '') NOT LIKE 'resumed_after_%%'
  AND NOT (coalesce(c.raw->>'may_resume', '') = 'true' AND coalesce(t.run_artifact->'session_continuation'->>'reason', '') = '')
  AND position(n.told->>'person_label' IN s.raw->>'compact_text') > 0
  AND NOT EXISTS (SELECT 1 FROM vision_visit_belief b WHERE b.belief_id = n.told->>'belief_id'
                  AND b.person_label = n.told->>'person_label' AND b.shadow)
  AND NOT EXISTS (SELECT 1 FROM temporal_self_event e WHERE e.source_kind = 'name_told'
                  AND e.payload_json->>'visit_id' = n.told->>'visit_id' AND e.payload_json->>'said_label' = n.told->>'person_label')
ORDER BY n.told->>'visit_id', n.told->>'person_label', t.created_at, s.seq
""", optional_table="vision_visit_belief", also_requires=("cockpit_turn_sighting", "harness_turn_trace"), waits_for_grant=True),
    # Juniper said a camera's name was wrong. Taken back, a stored moment is offered once more, at withdrawn_at, and the store rewrites
    # its words; one taken back before it was stored never becomes a moment. told_event_id: the name_told moment of that person and visit
    # (seen_at is the belief's started_at). A name whose belief is silent is never said here.
    SourceQuery("name_correction", """
SELECT n.correction_id, n.stream_id, n.said_label, n.true_label, n.seen_at, n.corrected_at, n.withdrawn_at,
  v.belief_id, v.visit_id, v.visit_kind, v.event_id AS told_event_id
FROM vision_name_correction n
LEFT JOIN LATERAL (
  SELECT b.belief_id, b.visit_id, b.visit_kind, e.event_id FROM vision_visit_belief b LEFT JOIN temporal_self_event e ON e.source_kind = 'name_told'
    AND e.payload_json->>'visit_id' = b.visit_id AND e.payload_json->>'said_label' = b.person_label
  WHERE b.stream_id = n.stream_id AND b.person_label = n.said_label AND b.started_at = n.seen_at
  ORDER BY e.occurred_at NULLS LAST, b.decided_at DESC LIMIT 1) v ON true
WHERE n.was_told
  AND ((n.withdrawn_at IS NULL AND n.corrected_at >= %(lo)s AND n.corrected_at < %(hi)s)
    OR (n.withdrawn_at >= %(lo)s AND n.withdrawn_at < %(hi)s
        AND EXISTS (SELECT 1 FROM temporal_self_event e WHERE e.event_id = 'name_correction:' || n.correction_id)))
  AND NOT EXISTS (SELECT 1 FROM vision_visit_belief b WHERE b.stream_id = n.stream_id AND b.person_label = n.said_label
                  AND b.started_at = n.seen_at AND b.shadow)
""", optional_table="vision_name_correction", also_requires=("vision_visit_belief",), waits_for_grant=True),
    # Juniper said who somebody was that no camera could name. Taken back: as for name_correction, only when the moment was stored.
    SourceQuery("who_told", """
SELECT t.told_id, t.belief_id, t.stream_id, t.seen_at, t.answer, t.names, t.other_people, t.told_at, t.withdrawn_at
FROM vision_who_told t
WHERE (t.withdrawn_at IS NULL AND t.told_at >= %(lo)s AND t.told_at < %(hi)s)
   OR (t.withdrawn_at >= %(lo)s AND t.withdrawn_at < %(hi)s
       AND EXISTS (SELECT 1 FROM temporal_self_event e WHERE e.event_id = 'who_told:' || t.told_id))
""", optional_table="vision_who_told", waits_for_grant=True),
    # Understanding Step 1b: one experience per new version of the standing picture, as counts and never a claim. Kept out while
    # its switch is off or the attention winner test is open (main._build_chronicle). A version from before
    # manual_migration_understanding_reaches_prime_v1.sql has no stored_at and is not read: the picture did not reach Orion's now then.
    SourceQuery("understanding_version", """
SELECT v.version_id, v.parent_version_id, v.created_at, v.stored_at AS available_at, v.trigger_kind, v.claims_before,
  (SELECT count(*) FROM understanding_claim c WHERE c.version_id = v.version_id) AS claims,
  (SELECT count(*) FROM jsonb_array_elements(v.dropped_claims) d WHERE NOT coalesce((d->>'merged')::boolean, false)) AS dropped
FROM understanding_version v WHERE v.stored_at >= %(lo)s AND v.stored_at < %(hi)s
""", optional_table="understanding_version", also_requires=("understanding_claim",),
                optional_columns=(("understanding_version", "stored_at"),)),
    # Wonder sittings (docs/superpowers/specs/2026-12-25-orion-wonders-design.md, sections 9 & 10):
    # only metadata (when, which thread, how it ended, whether asked/wanted/concerned) — NEVER words from the sitting.
    SourceQuery("wonder_sitting", """
SELECT s.sitting_id, s.kind, s.thread_id, s.queued_at, s.finished_at, s.outcome,
  (s.asked_id IS NOT NULL) AS asked_juniper,
  (s.made_want_id IS NOT NULL AND EXISTS (
     SELECT 1 FROM orion_want_event w WHERE w.want_id = s.made_want_id
  )) AS made_want,
  (s.made_concern_id IS NOT NULL) AS made_concern
FROM wonder_sitting s
WHERE s.finished_at IS NOT NULL AND s.outcome IS NOT NULL
  AND s.finished_at >= %(lo)s AND s.finished_at < %(hi)s
""", optional_table="wonder_sitting", also_requires=("orion_want_event",)),
)

# Names that were in a brief and never got their proof (name_told, above). Without this, "no camera named anybody" and "the proof never came"
# look the same: no moment. Read with each window, for the turns that began 6 hours before it: no later record of theirs is looked for. A window
# that is read again after an error is counted again. "Proven": a model read the brief. A belief silent since then still has no moment.
NAMED_BRIEFS_SQL = """
SELECT count(*) AS named, count(*) FILTER (WHERE t.correlation_id IS NULL) AS no_record,
  count(*) FILTER (WHERE t.correlation_id IS NOT NULL AND coalesce(t.run_artifact->>'fcc_served_model', '') = '') AS no_model,
  count(*) FILTER (WHERE t.run_artifact->>'fcc_served_model' <> ''
                   AND t.run_artifact->'session_continuation'->>'reason' LIKE 'resumed_after_%%') AS resumed,
  count(*) FILTER (WHERE t.run_artifact->>'fcc_served_model' <> '' AND c.raw->>'may_resume' = 'true'
                   AND coalesce(t.run_artifact->'session_continuation'->>'reason', '') = '') AS no_reason
FROM cockpit_turn_sighting c
JOIN cockpit_turn_sighting s ON s.correlation_id = c.correlation_id AND s.stage = 'situation'
LEFT JOIN harness_turn_trace t ON t.correlation_id = c.correlation_id
WHERE c.stage = 'ingress' AND c.seq = 0
  AND c.ts >= (%(lo)s::timestamptz AT TIME ZONE 'UTC') - interval '6 hours' AND c.ts < (%(hi)s::timestamptz AT TIME ZONE 'UTC') - interval '6 hours'
  AND jsonb_path_exists(s.raw, '$.diagnostics.face_names_told[*]')
"""

TABLE_EXISTS_SQL = "SELECT to_regclass(%(t)s) IS NOT NULL AS present"
MAY_READ_SQL = "SELECT has_table_privilege(%(t)s, 'SELECT') AS yes"
# A live column of a table on the search path (dropped columns excluded).
COLUMN_EXISTS_SQL = """
SELECT EXISTS (SELECT 1 FROM pg_attribute WHERE attrelid = to_regclass(%(t)s) AND attname = %(c)s
  AND attnum > 0 AND NOT attisdropped) AS present"""
_SURPRISE_KIND_COL = re.compile(r"(?<![\w.])(?:a\.)?surprise_kind\b")


def without_surprise_kind(sql: str) -> str:
    """The query with its surprise_kind column read as NULL (the table has no such column yet)."""
    return _SURPRISE_KIND_COL.sub("NULL::text AS surprise_kind", sql)


def without_optional_column(sql: str, column: str) -> str:
    """Read ``column`` (or ``alias.column``) as NULL. The table does not have it yet."""
    pat = re.compile(rf"(?<![\w])(?:[A-Za-z_][\w]*\.)?{re.escape(column)}\b")
    return pat.sub(f"NULL::text AS {column}", sql)


def blank_unquoted_column(sql: str, column: str) -> str:
    """Replace an unquoted ``column`` token with NULL. A quoted json key stays."""
    pat = re.compile(rf"(?<!['\w.])(?:[A-Za-z_][\w]*\.)?{re.escape(column)}\b")
    return pat.sub("NULL", sql)

# One visit (sources.py "one visit", rule 1): the handoff loop's own same-passage links for these
# stories (the statuses the Hub story card shows as "came from the door camera ..."). ``ambiguous``
# is not a link. Read as of the read: a link written after the story was folded joins the LATER story
# of the pair, which is read after it.
STREET_VISIT_LINKS_SQL = """
SELECT source_story_id, target_story_id, target_event_id FROM vision_handoff
WHERE status IN ('paired', 'met', 'early', 'late')
  AND (source_story_id = ANY(%(ids)s) OR target_story_id = ANY(%(ids)s))
"""
# Juniper's word on a named story (sources.story_name): her spot-check verdict and her answers on it.
STREET_STORY_VERDICT_SQL = """
SELECT story_id, CASE WHEN cant_tell THEN 'cant_tell' ELSE verdict END AS verdict
FROM vision_motion_story_verdict WHERE story_id = ANY(%(ids)s)
"""
# The answers the Hub story card writes (motion_story_routes._STORY_ACTIONS_SQL), oldest first, about
# the story's walker only (its individual_id or an id on its own crops), as the card's story_display
# keeps them: a name given to a companion never names the walker.
STREET_STORY_ANSWERS_SQL = """
SELECT a.answer_detail->>'story_id' AS story_id, a.answer_detail->>'action' AS action,
  a.answer_detail->>'name' AS name
FROM orion_ask a JOIN vision_motion_story s ON s.story_id = a.answer_detail->>'story_id'
WHERE a.source_kind IN ('vision_individual', 'vision_story_person') AND a.status = 'answered'
  AND a.answer_detail->>'story_id' = ANY(%(ids)s)
  AND (a.source_ref = s.individual_id OR a.source_ref IN (
    SELECT e->>'individual_id' FROM jsonb_array_elements(
      CASE WHEN jsonb_typeof(s.evidence) = 'array' THEN s.evidence ELSE '[]'::jsonb END) e))
ORDER BY a.answered_at, a.created_at, a.ask_id
"""

BODY_CLUSTER_SQL = """
SELECT observed_at, chassis_watts FROM orion_biometrics_cluster
WHERE observed_at >= %(lo)s AND observed_at <= %(hi)s
"""
# TEXT timestamps with ' ' or 'T' separators: the indexed text range is widened by a day on each
# side (so either separator sorts inside it), then the cast decides exactly (PR #2597 drift 7).
BODY_CABINET_SQL = """
SELECT timestamp, measurements->'cabinet_temp_c' AS cabinet_temp_c FROM orion_biometrics_summary
WHERE node = 'athena' AND timestamp >= %(lo_key)s AND timestamp <= %(hi_key)s
  AND measurements ? 'cabinet_temp_c'
  AND timestamp::timestamptz >= %(lo)s AND timestamp::timestamptz <= %(hi)s
"""
BODY_SPIKE_SQL = """
SELECT spike_id, timestamp FROM cabinet_ambient_spike WHERE timestamp >= %(lo)s AND timestamp <= %(hi)s
"""


def available_at(e: TemporalSelfEventV1) -> datetime:
    """The reducer's order key time (``arcs.event_available_at``): one rule, never restated."""
    return event_available_at(e)


def _text_key(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%d")


async def _fetch(conn: Any, sql: str, params: dict) -> list[dict]:
    cur = await conn.execute(sql, params)
    return list(await cur.fetchall())


async def _tables_present(conn: Any, tables: Iterable[str]) -> bool:
    for t in tables:
        present = await _fetch(conn, TABLE_EXISTS_SQL, {"t": t})
        if not present or not present[0]["present"]:
            return False
    return True


class SourceReader:
    """Reads one window from Postgres on the service's psycopg pool (dict rows)."""

    def __init__(self, pool: Any, tz_name: str, *, exclude_kinds: Iterable[str] = ()) -> None:
        self._pool = pool
        self._tz = tz_name
        self._exclude = frozenset(exclude_kinds)
        self._has_surprise_kind: set[str] = set()  # tables seen WITH the column (a present column stays present)
        self._warned_surprise_kind: set[str] = set()
        self._has_optional_column: set[tuple[str, str]] = set()
        self._warned_optional_column: set[tuple[str, str]] = set()
        self._warned_census: set[str] = set()
        self._warned_grant: set[str] = set()
        self._said_reading: set[str] = set()
        self._warned_arm_guard: set[str] = set()
        # What the last read of Orion's ways found, for /health (Chronicler.health): "nothing there" is not "never ran".
        self.ways_receipt: dict[str, Any] = {"status": "never_read"}
        self._ways_held: dict[str, datetime] = {}

    async def _way_rows(self, lo: datetime, hi: datetime) -> list[dict]:
        """Way moments from the wiki folder, off the event loop: the marks behind a title are a psql call of up to 15 s."""
        from orion.ways.moments import read_way_moments

        wiki_dir = Path(os.environ.get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "wiki"
        note: dict[str, Any] = {}
        try:
            rows = await asyncio.to_thread(read_way_moments, wiki_dir, lo, hi, hold_unjudged=True, receipt=note)
        except Exception as exc:  # noqa: BLE001 -- the other sources go on; the receipt and the log say this one failed
            logger.warning("temporal_self_way_moment_read_failed", exc_info=True)
            note, rows = {"status": "failed", "error": type(exc).__name__}, []
        else:
            # One step reads several windows; each answers only for its own span.
            self._ways_held = {k: t for k, t in self._ways_held.items() if not lo <= t < hi}
            self._ways_held.update(note.pop("held", {}))
        if note["status"] != self.ways_receipt["status"]:
            logger.info("temporal_self_ways_read status=%s", note["status"])
        self.ways_receipt = {**note, "held": len(self._ways_held), "at": datetime.now(timezone.utc).isoformat()}
        return rows

    def _log_arm_guard_drops(self, rows: list[dict]) -> None:
        """One log line per replica act the drift guard drops (orion/temporal_self/sources.py replica_note_names_arm),
        so how many replica thoughts the guard eats can be counted from the log. The note itself is never logged."""
        from orion.temporal_self.sources import replica_note_names_arm
        for r in rows:
            act = str(r.get("act_id"))
            if act not in self._warned_arm_guard and replica_note_names_arm(r):
                self._warned_arm_guard.add(act)
                logger.warning("temporal_self_replica_arm_guard_drop act_id=%s actor=%s", act, r.get("actor"))

    async def _surprise_kind_sql(self, conn: Any, q: SourceQuery) -> str:
        table = q.surprise_kind_from
        if table is None or table in self._has_surprise_kind:
            return q.sql
        present = await _fetch(conn, COLUMN_EXISTS_SQL, {"t": table, "c": "surprise_kind"})
        if present and present[0]["present"]:
            self._has_surprise_kind.add(table)
            return q.sql
        if table not in self._warned_surprise_kind:
            self._warned_surprise_kind.add(table)
            logger.warning("temporal_self_source_column_missing table=%s column=surprise_kind kind=%s: read as NULL "
                           "(apply services/orion-sql-db/manual_migration_act_surprise_kind_v1.sql)",
                           table, q.kind)
        return without_surprise_kind(q.sql)

    async def _log_named_briefs(self, conn: Any, lo: datetime, hi: datetime) -> None:
        """Only a log line, so in its own short transaction: when it fails or is slow, the record goes on without it."""
        try:
            async with conn.transaction():
                await conn.execute("SET TRANSACTION READ ONLY")
                await conn.execute("SET LOCAL statement_timeout = '5s'")
                n = (await _fetch(conn, NAMED_BRIEFS_SQL, {"lo": lo, "hi": hi}))[0]
        except Exception as exc:  # noqa: BLE001 -- see above
            logger.warning("temporal_self_named_briefs_unread err=%s", exc)
            return
        unproven = n["no_record"] + n["no_model"] + n["resumed"] + n["no_reason"]
        if n["named"]:
            logger.log(logging.WARNING if unproven else logging.INFO,
                       "temporal_self_named_briefs named=%d proven=%d no_record=%d no_model=%d resumed=%d no_reason=%d",
                       n["named"], n["named"] - unproven, n["no_record"], n["no_model"], n["resumed"], n["no_reason"])

    async def _may_read(self, conn: Any, tables: Iterable[str]) -> bool:
        for t in tables:
            if not (await _fetch(conn, MAY_READ_SQL, {"t": t}))[0]["yes"]:
                if t not in self._warned_grant:
                    self._warned_grant.add(t)
                    logger.warning("temporal_self_source_waits_for_grant table=%s", t)
                return False
        return True

    async def _column_present(self, conn: Any, spec: tuple[str, str]) -> bool:
        if spec in self._has_optional_column:
            return True
        table, column = spec
        present = await _fetch(conn, COLUMN_EXISTS_SQL, {"t": table, "c": column})
        if present and present[0]["present"]:
            self._has_optional_column.add(spec)
            return True
        return False

    async def _optional_column_sql(self, conn: Any, q: SourceQuery, sql: str) -> str:
        specs: list[tuple[str, str]] = []
        if q.optional_column is not None:
            specs.append(q.optional_column)
        specs.extend(q.optional_columns)
        for spec in specs:
            if await self._column_present(conn, spec):
                continue
            table, column = spec
            if spec not in self._warned_optional_column:
                self._warned_optional_column.add(spec)
                logger.warning(
                    "temporal_self_source_column_missing table=%s column=%s kind=%s: read as NULL",
                    table, column, q.kind)
            if spec == q.optional_column:
                sql = without_optional_column(sql, column)
            else:
                sql = blank_unquoted_column(sql, column)
        return sql

    async def read(
        self, lo: datetime, hi: datetime, *, ticks: bool = True, kinds: Optional[Iterable[str]] = None,
    ) -> tuple[list[BroadcastTickView], list[TemporalSelfEventV1]]:
        """Broadcast ticks with ``generated_at`` in ``[lo, hi)`` and every adapted event whose
        available time is in ``[lo, hi)``, from one read-only transaction."""
        want = set(kinds) if kinds is not None else None
        events: list[TemporalSelfEventV1] = []
        out_ticks: list[BroadcastTickView] = []
        name_told_read = False
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute("SET TRANSACTION READ ONLY")
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                if ticks:
                    out_ticks = [tick_from_log_row(r) for r in await _fetch(conn, BROADCAST_SQL, {"lo": lo, "hi": hi})]
                for q in QUERIES:
                    if (want is not None and q.kind not in want) or q.kind in self._exclude:
                        continue
                    needed = ((q.optional_table,) if q.optional_table else ()) + q.also_requires
                    if needed and not await _tables_present(conn, needed):
                        continue
                    if q.waits_for_grant and not await self._may_read(conn, needed):
                        continue
                    qlo = lo - q.slack
                    sql = await self._surprise_kind_sql(conn, q)
                    sql = await self._optional_column_sql(conn, q, sql)
                    rows = await _fetch(conn, sql, {"lo": qlo, "hi": hi, "in_flight": list(VISUAL_IN_FLIGHT),
                                                      "lo_key": _text_key(qlo - timedelta(days=1)),
                                                      "room_streams": sorted(ROOM_STREAMS),
                                                      "story_kinds": sorted(STREET_STORY_KINDS)})
                    if q.waits_for_grant and q.kind not in self._said_reading:
                        # The sign that THIS process has the code, the tables and the grant. An old image never says it, and a missing
                        # table is passed over without a word.
                        self._said_reading.add(q.kind)
                        logger.info("temporal_self_source_reading kind=%s", q.kind)
                    if q.kind == "rhythm_measure":
                        rows = census_band_verdicts(complete_census_rows(rows, rhythm_clock_count(), self._warned_census))
                    if q.kind == "replica_thought":
                        self._log_arm_guard_drops(rows)
                    name_told_read = name_told_read or q.kind == "name_told"
                    if q.kind == "name_correction":
                        # A telling read in this same window is not stored yet: the query cannot link it.
                        told = {(e.payload["visit_id"], e.payload["said_label"]): e.event_id
                                for e in events if e is not None and e.source_kind == "name_told"}
                        rows = [dict(r, told_event_id=r["told_event_id"] or told.get((r["visit_id"], r["said_label"]))) for r in rows]
                    if q.kind == "street_event" and q.optional_table == "vision_motion_story":
                        rows = await self._street_story_extras(conn, rows)
                    events.extend(ADAPTERS[q.kind](r, self._tz) for r in rows)
            if name_told_read and ticks:      # the main read only: its windows do not overlap
                await self._log_named_briefs(conn, lo, hi)
        if (want is None or "way_moment" in want) and "way_moment" not in self._exclude:
            events.extend(ADAPTERS["way_moment"](row, self._tz) for row in await self._way_rows(lo, hi))
        kept = [e for e in events if e is not None and lo <= available_at(e) < hi]
        return out_ticks, kept

    async def _street_story_extras(self, conn: Any, rows: list[dict]) -> list[dict]:
        """Adds ``visit_story_ids`` / ``visit_event_ids`` (the handoff loop's links) to every story row,
        and ``story_verdict`` / ``story_answers`` to named ones. Each extra table is optional: without
        it the story still reads, unlinked, and a written name stays a guess."""
        if not rows:
            return rows
        ids = sorted({str(r["story_id"]) for r in rows})
        stories: dict[str, set[str]] = {i: set() for i in ids}
        events: dict[str, set[str]] = {i: set() for i in ids}
        if await _tables_present(conn, ("vision_handoff",)):
            for link in await _fetch(conn, STREET_VISIT_LINKS_SQL, {"ids": ids}):
                src, dst, ev = link["source_story_id"], link["target_story_id"], link["target_event_id"]
                if src in stories:
                    if dst:
                        stories[src].add(dst)
                    if ev:
                        events[src].add(ev)
                if dst in stories and src:
                    stories[dst].add(src)
        named = sorted({str(r["story_id"]) for r in rows if str(r.get("name_label") or "").strip()})
        verdicts: dict[str, str] = {}
        answers: dict[str, list[dict]] = {}
        # An answer can name an unnamed story too, so answers are read for every story.
        if await _tables_present(conn, ("orion_ask",)):
            for a in await _fetch(conn, STREET_STORY_ANSWERS_SQL, {"ids": ids}):
                answers.setdefault(a["story_id"], []).append({"action": a["action"], "name": a["name"]})
        if named:  # the story read already requires the verdict table
            verdicts = {v["story_id"]: v["verdict"] for v in await _fetch(conn, STREET_STORY_VERDICT_SQL, {"ids": named})}
        out = []
        for r in rows:
            sid = str(r["story_id"])
            out.append(dict(r, visit_story_ids=sorted(stories[sid] - {sid}), visit_event_ids=sorted(events[sid]),
                            story_verdict=verdicts.get(sid), story_answers=answers.get(sid, [])))
        return out

    async def read_body(self, lo: datetime, hi: datetime) -> dict[str, list[dict]]:
        """Body sensor rows in the closed interval ``[lo, hi]``, each with a UTC ``_t``."""
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute("SET TRANSACTION READ ONLY")
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                cluster = await _fetch(conn, BODY_CLUSTER_SQL, {"lo": lo, "hi": hi})
                cabinet = await _fetch(conn, BODY_CABINET_SQL, {
                    "lo": lo, "hi": hi, "lo_key": _text_key(lo - timedelta(days=1)),
                    "hi_key": _text_key(hi + timedelta(days=1)) + "~"})
                spikes = await _fetch(conn, BODY_SPIKE_SQL, {"lo": lo, "hi": hi})
        return {
            "cluster": [dict(r, _t=as_utc(r["observed_at"])) for r in cluster],
            "cabinet": [dict(r, _t=as_utc(r["timestamp"])) for r in cabinet],
            "spike": [dict(r, _t=as_utc(r["timestamp"])) for r in spikes],
        }

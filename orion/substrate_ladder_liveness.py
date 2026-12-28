"""Substrate ladder liveness: is every rung of the cognition ladder still writing,
and is every consumer of a strict cross-service schema running code at least as
new as that schema?

Why this exists (the incident it must catch, 2026-09-20 21:58Z .. 09-23):
commit 586faf93b added ``queue_contention_*`` fields to ``FieldStateV1``
(``orion/schemas/field_state.py``, ``extra="forbid"``) and only
orion-field-digester was redeployed. orion-attention-runtime (image 09-08) and
orion-proposal-runtime (image 09-14) kept the old schema, raised
``extra_forbidden`` on every field-state row they read, and wrote nothing.
``substrate_proposal_frames`` went 2d05h without a row (attention frames the
same; those rows have since aged out of retention) while every container read
"Up" and every flag was on. Policy/dispatch/feedback idled behind it and
consolidation kept writing hourly frames with zero motif observations. Nobody
noticed for ~48h.

Two deterministic checks, both pure over already-fetched readings so they can
be replayed from a fixture:

1. Ladder freshness -- ``evaluate_rung`` (feedback and consolidation retired 2026-11-04; proposal,
   policy and dispatch 2026-11-07: ``RETIRED_RUNGS``). The live ladder is the sensing half
   (grammar lanes, receipts, camera input, field_state, attention).
2. Schema/image skew -- every (schema file, writer, readers) triple found by
   ``orion.schema_skew_discovery.discover`` (an AST scan of call sites, not a
   hand list) + ``evaluate_skew`` over each container's own copy of the file.

IO (Postgres, docker, git, notify) lives in
``scripts/check_substrate_ladder_liveness.py``. Stdlib only, so the CI static
gates job can import it without service dependencies.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

from orion import schema_skew_discovery as ssd
from orion import vision_detection_rate_watch as dr
from orion.prediction.alarm_nodes import ALARM_NODE_IDS
from orion.sql_migration_drift import DriftReport, alert_lines

# ---------------------------------------------------------------------------
# 1. Ladder freshness
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rung:
    """One rung of the ladder: a table (optionally one lane of it) that must keep
    receiving rows.

    ``max_age`` is set from the observed worst normal gap over 7-14 days of live
    data (see the PR report), with headroom, so a quiet-but-alive rung does not
    page anyone.
    """

    name: str
    table: str
    ts_column: str
    max_age: timedelta
    # Equality filter on one column (lane). Column name is a module constant,
    # the value is passed as a bound parameter.
    lane_column: Optional[str] = None
    lane_value: Optional[str] = None


_TICK = timedelta(minutes=15)
# _CHAIN (45 min) was the proposal/policy/dispatch limit; those rungs retired 2026-11-07.

# Camera input: how long a 24/7 camera may go without one scored embedding
# before the watch cards it. Live 2026-10-14..21: cam0 delivers every ~5 s and
# walkway ~2/s; every gap over 2 min in those 7 days was a real outage (cam0:
# 49 h on 10-18, 1 h 47 m on 10-15; walkway: also 2 h 54 m, 1 h 29 m, 35 m),
# and the next-longest gap was 3 m 14 s. 15 min = ~5x that, one cron tick
# (10 min) of slack.
CAMERA_INPUT_MAX_AGE = timedelta(minutes=15)
# Streams expected to deliver around the clock. Not here on purpose: the Ring
# doorbell (motion-triggered, its embeddings arrive only on events) and the
# carbon webcam (a capture node that runs on demand, like hecate's
# expected_online: false). Add a stream only once it runs 24/7.
CAMERA_INPUT_STREAMS_EXPECTED_ONLINE: tuple[str, ...] = ("cam0", "walkway")

# The alarms (cabinet, strain, street, room_arrival) write only substrate_node_signal_history since
# #4187 (#3831), and every alarm reader reads only that table. These rungs catch them going quiet
# there (#4234). Measured live 2026-12-02 over 7 d as orion_readonly (lag() over observed_at):
# cabinet max gap 8.1 min (p95 6.1, p50 3.5); strain 16.4 min (p95 6.1; the long gaps follow an
# alarm event, when the calm 0.0 is held back through attention's orienting window -- strain
# writes 0.0 readings, it does not go quiet when calm); street 8.0 min (p95 6.1). Orion's own
# read the same day: 8.1 / 10.2 / 8.0. 30 min is ~1.8x the worst gap seen and 2 cron ticks.
ALARM_SIGNAL_MAX_AGE = timedelta(minutes=30)

# Orion's attention broadcast: one row per contest that ran on a good graph copy. On 2026-12-24 the
# rows stopped at 18:20Z because the graph load failed every time, and every rung here stayed green
# (issue #5919). Live over the 7 days before that: worst gap 14.5 min, next 13.0 and 12.3.
# 30 min is about twice the worst gap and 3 cron ticks.
ATTENTION_BROADCAST_MAX_AGE = timedelta(minutes=30)

RUNGS: tuple[Rung, ...] = (
    # Raw input lanes (the three grammar lanes the substrate consumes with a
    # dedicated partial index; see idx_grammar_events_*_consume).
    Rung("grammar:orion-bus", "grammar_events", "created_at", _TICK, "source_service", "orion-bus"),
    Rung("grammar:orion-biometrics", "grammar_events", "created_at", _TICK, "source_service", "orion-biometrics"),
    Rung("grammar:orion-cortex-exec", "grammar_events", "created_at", timedelta(minutes=60), "source_service", "orion-cortex-exec"),
    # Reducers with a steady cadence. Receipts expire after 30 minutes and are
    # pruned, so "no row in the window" is the normal way a dead reducer shows up.
    # Activity-driven reducers (execution_trajectory, node_pressure,
    # route_arbitration) are deliberately excluded: quiet is legitimate for them.
    Rung("receipts:transport_bus_reducer", "substrate_reduction_receipts", "created_at", timedelta(minutes=20), "reducer_name", "transport_bus_reducer"),
    Rung("receipts:biometrics_node_reducer", "substrate_reduction_receipts", "created_at", timedelta(minutes=20), "reducer_name", "biometrics_node_reducer"),
    # receipts:substrate.bus_synaptic removed 2026-11: producer retired (PE step 5).
    # The two camera nodes (room, walkway) send no receipt since 2026-11-24 (PE retire
    # Patch 3: they left the field). Their liveness is their camera scene-change rows:
    # one per history-sampler pass (~4 min) while the camera is up and the scorer warm.
    # 60 min = the 30 min stage-1 warm-up after a restart plus sampler slack. On the
    # FIRST deploy of the scorer these read red for ~4 h (stage 2 needs 48 five-minute
    # values); after that stage 2 is restored from the DB on restart.
    Rung("signal:substrate.perception", "substrate_node_signal_history", "observed_at", timedelta(minutes=60), "node_id", "node:substrate.perception"),
    Rung("signal:substrate.perception_walkway", "substrate_node_signal_history", "observed_at", timedelta(minutes=60), "node_id", "node:substrate.perception_walkway"),
    # The vision organ lane writes one receipt per 60 s router window, and a
    # silence receipt on a clock when the router goes quiet, so it is steady
    # either way. Replaced substrate.vision_channel (tick retired 2026-10-02).
    Rung("receipts:vision_organ_reducer", "substrate_reduction_receipts", "created_at", timedelta(minutes=20), "reducer_name", "vision_organ_reducer"),
    # Camera INPUT, not the tick (2026-10-21). The perception receipts (retired
    # 2026-11-24) kept arriving while the cameras were dead -- the tick wrote a
    # placeholder every 30 s -- so they could not see 2026-10-18 04:06 -> 10-20 05:51, when
    # no embedding arrived for 49 h and nothing alarmed. These rungs read the
    # per-frame baseline rows the scorer writes for each embedding (index
    # idx_perception_embedding_baseline_stream_generated). Only cameras
    # expected online 24/7 (CAMERA_INPUT_STREAMS_EXPECTED_ONLINE).
    *(
        Rung(f"camera_input:{stream}", "substrate_perception_embedding_baseline", "generated_at",
             CAMERA_INPUT_MAX_AGE, "stream_id", stream)
        for stream in CAMERA_INPUT_STREAMS_EXPECTED_ONLINE
    ),
    # The alarms, signal table only (ALARM_SIGNAL_MAX_AGE above). A rollback to a
    # pre-Patch-2 image would stop these rows and write the PE table instead; that second half is
    # the alarm PE-absence check below. room_arrival added with PR #4627.
    Rung("signal:substrate.cabinet", "substrate_node_signal_history", "observed_at", ALARM_SIGNAL_MAX_AGE, "node_id", "node:substrate.cabinet"),
    Rung("signal:substrate.strain", "substrate_node_signal_history", "observed_at", ALARM_SIGNAL_MAX_AGE, "node_id", "node:substrate.strain"),
    Rung("signal:substrate.street", "substrate_node_signal_history", "observed_at", ALARM_SIGNAL_MAX_AGE, "node_id", "node:substrate.street"),
    Rung("signal:substrate.room_arrival", "substrate_node_signal_history", "observed_at", ALARM_SIGNAL_MAX_AGE, "node_id", "node:substrate.room_arrival"),
    Rung("signal:substrate.feeling", "substrate_node_signal_history", "observed_at", ALARM_SIGNAL_MAX_AGE, "node_id", "node:substrate.feeling"),
    # What Orion attends to. Not the "attention" rung below: that is the field-attention frame.
    Rung("attention_broadcast", "substrate_attention_broadcast_log", "generated_at", ATTENTION_BROADCAST_MAX_AGE),
    # The ladder proper, bottom to top.
    Rung("field_state", "substrate_field_state", "generated_at", _TICK),
    Rung("attention", "substrate_attention_frames", "generated_at", _TICK),
    # proposal, policy and dispatch retired 2026-11-07 (RETIRED_RUNGS below).
)

#: Rungs that no longer run, listed so the check says "retired" instead of silently
#: skipping them (docs/superpowers/specs/2026-11-04-retire-feedback-and-consolidation-rungs.md,
#: docs/superpowers/specs/2026-11-04-retire-proposal-policy-dispatch-rungs.md).
#: (name, retired on, what does its job now). Their tables are never read.
RETIRED_RUNGS: tuple[tuple[str, str, str], ...] = (
    ("proposal", "2026-11-07", "each real act starts itself through the want market (cooling, painting, "
                               "retro, AI Town, image prune)"),
    ("policy", "2026-11-07", "its consent checks become the want market's consent gate (attention patch 3)"),
    ("dispatch", "2026-11-07", "retired with proposals and policy; the act ledger grades every real act"),
    ("feedback", "2026-11-04", "act ledger grades every real act; world-action scoring runs in orion-sql-writer"),
    ("consolidation", "2026-11-04", "killed outright (Juniper, 2026-11-04)"),
)

#: Every freshness query is bounded to this window so Postgres does an index
#: range scan. An unbounded max(generated_at) on the attention/field tables has
#: timed out at 60s+ on this host. No row inside the window reads as stale.
DEFAULT_LOOKBACK = timedelta(days=3)


# ---------------------------------------------------------------------------
# 1b. Alarm PE absence (#4234)
# ---------------------------------------------------------------------------

#: How far back the PE table is searched for alarm rows. Live 2026-12-02: 0 alarm rows in the PE
#: table at all (they aged out; #3831). Any row in the last hour means a writer that still files
#: alarms as prediction errors is running again (a rollback to a pre-Patch-2 substrate image), and
#: no reader looks there any more, so the alarms would silently vanish from attention.
ALARM_PE_ABSENCE_WINDOW = timedelta(hours=1)
ALARM_PE_ABSENCE_KEY = "alarm_pe_absence"
ALARM_PE_ABSENCE_NODE_IDS: tuple[str, ...] = tuple(sorted(ALARM_NODE_IDS))

#: Parameters: window seconds, then the alarm id list. Needs read on the PE table (the cron role;
#: orion_readonly has no grant there).
ALARM_PE_ABSENCE_SQL = (
    "SELECT node_id, count(*), max(observed_at) FROM substrate_node_prediction_error_history "
    "WHERE observed_at > now() - make_interval(secs => %s) AND node_id = ANY(%s) GROUP BY node_id"
)


@dataclass(frozen=True)
class AlarmPeAbsenceResult:
    """Alarm rows found in the PE table inside the window. Red when any exist."""

    rows_by_node: tuple[tuple[str, int], ...] = ()
    newest: Optional[datetime] = None
    window_sec: float = ALARM_PE_ABSENCE_WINDOW.total_seconds()

    @property
    def rows(self) -> int:
        return sum(n for _, n in self.rows_by_node)

    @property
    def red(self) -> bool:
        return self.rows > 0

    def summary(self) -> str:
        window = _fmt_age(self.window_sec)
        if not self.red:
            return f"{ALARM_PE_ABSENCE_KEY}: 0 alarm rows in substrate_node_prediction_error_history in the last {window}"
        nodes = ", ".join(f"{nid}={n}" for nid, n in self.rows_by_node)
        newest = self.newest.isoformat() if self.newest else "?"
        return (
            f"{ALARM_PE_ABSENCE_KEY}: {self.rows} alarm rows in substrate_node_prediction_error_history in the "
            f"last {window} ({nodes}; newest {newest}) -- an old substrate image is filing alarms as "
            f"prediction errors again, and no reader looks there"
        )


def evaluate_alarm_pe_absence(rows: Iterable[Sequence]) -> AlarmPeAbsenceResult:
    """Pure: ``rows`` are (node_id, count, newest) from ALARM_PE_ABSENCE_SQL."""
    rows = list(rows)
    counted = sorted((str(r[0]), int(r[1] or 0)) for r in rows if int(r[1] or 0) > 0)
    newest = [_as_utc(r[2]) for r in rows if r[2] is not None]
    return AlarmPeAbsenceResult(rows_by_node=tuple(counted), newest=max(newest) if newest else None)


# ---------------------------------------------------------------------------
# 1b2. Camera visits: work went in, nothing came out
# ---------------------------------------------------------------------------

VISIT_WRITER_KEY = "visit_writer"
#: One row each: visits that went in, how many have no row behind them, when the newest of those was.
#: Both writers run inside orion-sql-writer every few minutes. They can fail alone while every other table fills.
#: Every arrival of the 14 days to 2026-12-24 had its session (16 of 16). The lower edge gives the writer time
#: (a pass is decided again while it is young); the upper edge lets a fixed fault go green within a day.
VISIT_WRITER_SQL: tuple[tuple[str, str], ...] = (
    # Somebody came into the office or in front of the laptop: vision_office_sessions.build_spans names the session after that row.
    ("rooms", """
SELECT count(*), count(*) FILTER (WHERE o.session_id IS NULL), max(t.occurred_at) FILTER (WHERE o.session_id IS NULL)
FROM vision_presence_transition t
LEFT JOIN vision_office_session o ON o.session_id = t.presence_id || '-' || t.transition_id
WHERE t.presence_id IN ('cam0', 'carbon') AND t.to_state = 'present'
  AND (t.from_state IS NULL OR t.from_state IN ('absent', 'unknown'))
  AND t.occurred_at BETWEEN now() - interval '20 hours' AND now() - interval '30 minutes'"""),
    # A pass or a room visit with a face vector: app/vision_belief.py writes at least one row for each, even "unclear".
    # adaface_norm is stored with the vector or not at all (app/vision_crop_persist.py; 0 of 5,370 differ in the week to 2026-12-25),
    # and Orion may read it: with orion_scope.vision_visit_belief they can run this query themselves.
    ("beliefs", """
WITH visit AS (
    SELECT s.story_id AS id, s.ended_at FROM vision_motion_story s
    WHERE s.kind = 'person' AND s.ended_at BETWEEN now() - interval '20 hours' AND now() - interval '75 minutes'
      AND EXISTS (SELECT 1 FROM vision_crop_observation c WHERE c.crop_id = ANY(s.crop_ids) AND c.adaface_norm IS NOT NULL)
    UNION ALL
    SELECT o.session_id, coalesce(o.ended_at, o.last_seen_at) FROM vision_office_session o
    WHERE coalesce(o.ended_at, o.last_seen_at) BETWEEN now() - interval '20 hours' AND now() - interval '75 minutes'
      AND EXISTS (SELECT 1 FROM vision_crop_observation c WHERE c.stream_id = o.stream_id AND c.label = 'person'
                  AND c.observed_at BETWEEN o.started_at AND coalesce(o.ended_at, o.last_seen_at) AND c.adaface_norm IS NOT NULL)
), judged AS (
    SELECT v.ended_at, EXISTS (SELECT 1 FROM vision_visit_belief b WHERE b.visit_id = v.id) AS done FROM visit v
)
SELECT count(*), count(*) FILTER (WHERE NOT done), max(ended_at) FILTER (WHERE NOT done) FROM judged"""),
    # Every saved person picture is also searched for a face by the model the beliefs read. When that stops, "beliefs" above sees
    # no visits and says nothing. Counted while the newest picture lacks its look, or when more than 1 in 20 of the
    # window do (and at least 5): a search that fails now and then. A restart in between is under that. A burst of failures stays
    # red until it leaves the window. 0 of 3,182 lacked it on 2026-12-24, 0 of 3,862 on 2026-12-25.
    ("looks", """
WITH crop AS (
    SELECT c.observed_at, coalesce(c.adaface_model_id, 'failed:') NOT LIKE 'failed:%' AS looked FROM vision_crop_observation c
    WHERE c.label = 'person' AND c.embedding IS NOT NULL
      AND c.observed_at BETWEEN now() - interval '20 hours' AND now() - interval '30 minutes'
)
SELECT count(*), CASE WHEN (array_agg(looked ORDER BY observed_at DESC))[1] AND count(*) FILTER (WHERE NOT looked) < greatest(5, count(*) / 20.0)
                      THEN 0 ELSE count(*) FILTER (WHERE NOT looked) END,
       max(observed_at) FILTER (WHERE NOT looked) FROM crop"""),
)

#: Between the migration and the first pass of the new writer the table is there and empty. That is a deploy, not lost visits,
#: for six hours: a writer that never works must reach Juniper too. The watch's own stored runs say since when.
BELIEFS_NEVER = "the writer has never written a row"
BELIEFS_OWED_SQL = f"""
SELECT EXISTS (SELECT 1 FROM vision_visit_belief) OR EXISTS (
    SELECT 1 FROM orion_ladder_watch_run r CROSS JOIN LATERAL unnest(r.could_not_check) AS u(said)
    WHERE r.checked_at < now() - interval '6 hours' AND u.said LIKE '{VISIT_WRITER_KEY}:beliefs:%{BELIEFS_NEVER}%')"""


@dataclass(frozen=True)
class VisitWriterResult:
    """Red: a visit went in and nothing came out. No visits at all is neither red nor green: it proves nothing."""

    name: str
    seen: int
    missing: int
    newest_missing: Optional[datetime] = None

    @property
    def key(self) -> str:
        return f"{VISIT_WRITER_KEY}:{self.name}"

    @property
    def red(self) -> bool:
        return self.missing > 0

    @property
    def green(self) -> bool:
        return self.seen > 0 and not self.red

    def summary(self) -> str:
        what = {"rooms": "arrivals have no session", "looks": "saved person pictures were not searched for a face"}.get(
            self.name, "visits with a readable face have no answer about who it was")
        newest = f" (newest {_as_utc(self.newest_missing).isoformat()})" if self.newest_missing else ""
        return f"{self.key}: {self.missing} of {self.seen} {what} in the last 20 h{newest}"


# ---------------------------------------------------------------------------
# 1b3. Sight: camera windows that no model read
# ---------------------------------------------------------------------------

SIGHT_UNREAD_KEY = "sight_unread"
#: One row: the council's asks that bus_tract holds, how many were never served, when the newest of those was, all camera
#: windows, all served scene reads. The last two are there because asks alone can hide an outage: the council asks one at a
#: time, so with orch down a late ask starts a path with one organ in it, and bus_tract does not keep those. Served, not
#: "called": the gateway also reports a call that the model server failed. The upper edge lets a path close.
SIGHT_UNREAD_SQL = """
WITH bounds AS (SELECT now() - interval '130 minutes' AS lo, now() - interval '10 minutes' AS hi),
ask AS (
    SELECT b.segment_started_at AS asked_at, EXISTS (
        SELECT 1 FROM llm_call_usage u WHERE u.correlation_id = b.correlation_id AND u.outcome = 'served'
          AND (u.route = 'metacog_perception' OR u.verb = 'vision_council_interpret')) AS served
    FROM bus_tract b, bounds
    WHERE b.segment_started_at BETWEEN lo AND hi AND b.steps @> '[{"organ":"vision-council","channel":"orion:cortex:request"}]'
)
SELECT count(*), count(*) FILTER (WHERE NOT served), max(asked_at) FILTER (WHERE NOT served),
       (SELECT count(*) FROM vision_scene_inventory, bounds WHERE observed_at BETWEEN lo AND hi),
       (SELECT count(*) FROM llm_call_usage, bounds WHERE recorded_at BETWEEN lo AND hi AND outcome = 'served'
          AND (route = 'metacog_perception' OR verb = 'vision_council_interpret'))
FROM ask"""
#: Over the 14 days to 2026-12-26 no such span had fewer than 22 served reads or 1,554 windows. The share, replayed every
#: 10 minutes on the asks before the cortex hop, was red on 2026-12-12 only (0.85); the worst other day was 2026-12-25 (0.47).
SIGHT_UNREAD_MIN_WINDOWS = 200
SIGHT_UNREAD_MIN_ASKS = 10
SIGHT_UNREAD_RED_SHARE = 0.5
SIGHT_UNREAD_GREEN_SHARE = 0.25


@dataclass(frozen=True)
class SightUnreadResult:
    """Red: the cameras send and not one scene read was served, or at least half the known asks were not. Green needs enough
    asks and under a quarter unread. Between them it is neither, so a card is not sent again each time the share crosses a line."""

    asked: int
    unread: int
    newest_unread: Optional[datetime] = None
    windows: int = 0
    served: int = 0

    @property
    def share(self) -> float:
        return self.unread / self.asked if self.asked else 0.0

    @property
    def nothing_served(self) -> bool:
        return self.windows >= SIGHT_UNREAD_MIN_WINDOWS and self.served == 0

    @property
    def red(self) -> bool:
        return self.nothing_served or (self.asked >= SIGHT_UNREAD_MIN_ASKS and self.share >= SIGHT_UNREAD_RED_SHARE)

    @property
    def green(self) -> bool:
        return not self.red and self.asked >= SIGHT_UNREAD_MIN_ASKS and self.share < SIGHT_UNREAD_GREEN_SHARE

    def summary(self) -> str:
        newest = f" (newest {_as_utc(self.newest_unread).isoformat()})" if self.newest_unread else ""
        return (f"{SIGHT_UNREAD_KEY}: {self.served} scene reads served for {self.windows} camera windows in the last 2 h; "
                f"{self.unread} of {self.asked} known asks from vision-council got none{newest}")


# ---------------------------------------------------------------------------
# 1c. Organ acts: the live half of the integration gate's rule 7
# ---------------------------------------------------------------------------

ORGAN_ACTS_KEY = "organ_acts"
#: Every actor that ever filed an act. The whole table on purpose ("ever seen"): 16,000 rows on 2026-12-24.
ORGAN_ACTS_SQL = "SELECT actor, count(*), max(opened_at) FROM grammar_acts GROUP BY actor"


@dataclass(frozen=True)
class OrganActProblem:
    kind: str  # "unowned" | "never_seen" | "retired_seen"
    actor: str
    text: str

    @property
    def key(self) -> str:
        return f"{ORGAN_ACTS_KEY}:{self.kind}:{self.actor}"


@dataclass(frozen=True)
class OrganActsResult:
    """grammar_acts' actors against the ``acts`` lists in config/integration/organs.yaml."""

    problems: tuple[OrganActProblem, ...] = ()
    live: int = 0
    waiting: tuple[tuple[str, str], ...] = ()  # (actor, until): claimed, no row yet, still inside its date
    arrived: tuple[str, ...] = ()  # listed as unproven and has rows now: a note, never a card (nothing is wrong)
    owing: tuple[str, ...] = ()  # organs with owed_acts: what they choose is not in grammar_acts at all
    chronology_waiting: tuple[tuple[str, str, str, int], ...] = ()  # (kind, since, until, age_days): non-red visibility in orion_ladder_watch_run

    @property
    def red(self) -> bool:
        return bool(self.problems)

    def red_keys(self) -> list[str]:
        return [p.key for p in self.problems]

    def summary(self) -> str:
        waiting = f"; no act yet, waiting: {', '.join(f'{a} (until {u})' for a, u in self.waiting)}" if self.waiting else ""
        found = f"{len(self.problems)} problem(s)" if self.red else "each filed under one organ"
        arrived = f"; first act seen, remove from unproven_acts: {', '.join(self.arrived)}" if self.arrived else ""
        owing = f"; NOT covered, {len(self.owing)} organs still owe acts: {', '.join(self.owing)}" if self.owing else ""
        chron = (
            "; chronology deferred: "
            + ", ".join(f"{k} (since {s}, until {u}, {d}d)" if s else f"{k} (until {u})" for k, s, u, d in self.chronology_waiting)
            if self.chronology_waiting
            else ""
        )
        return f"{ORGAN_ACTS_KEY}: {self.live} actors in grammar_acts, {found}{waiting}{arrived}{owing}{chron}"


def _day(entry: object, key: str) -> Optional[date]:
    value = entry.get(key) if isinstance(entry, Mapping) else None
    return value if type(value) is date else None


def evaluate_organ_acts(rows: Iterable[Sequence], registry: Mapping, today: date) -> OrganActsResult:
    """Pure: ``rows`` are (actor, count, newest) from ORGAN_ACTS_SQL; ``registry`` is organs.yaml, parsed."""
    live = {str(r[0]): (int(r[1] or 0), r[2]) for r in rows if r[0]}
    organs = registry.get("organs") or {}
    organ_of = {str(a): str(o) for o, spec in organs.items() for a in (spec or {}).get("acts") or []}
    family_of = {str(f): str(o) for o, spec in organs.items() for f in (spec or {}).get("families") or []}
    unproven = registry.get("unproven_acts") or {}
    retired = {str(a): e for spec in organs.values() for a, e in ((spec or {}).get("retired_acts") or {}).items()}
    problems: list[OrganActProblem] = []
    waiting: list[tuple[str, str]] = []
    for actor, (n, newest) in sorted(live.items()):
        if actor in retired and actor not in organ_of:
            last = _day(retired[actor], "last")
            if last is None or (newest is not None and _as_utc(newest).date() > last):
                problems.append(OrganActProblem("retired_seen", actor, f"{actor}: listed as retired on {last}, and its newest act is {newest}"))
        elif actor not in organ_of:
            organ = family_of.get(actor)
            spec = (organs.get(organ) or {}) if organ else {}
            hint = f"; it is a family of organ {organ}" if organ else ""
            if spec.get("owed_acts"):
                hint += ", which is listed as owing acts and now has one"
            elif spec.get("exempt_acts"):
                hint += ", which is listed as never acting"
            when = _as_utc(newest).isoformat() if newest else "?"
            problems.append(OrganActProblem("unowned", actor, f"{actor}: {n} act(s), newest {when}, and no organ claims it{hint}"))
    for actor, organ in sorted(organ_of.items()):
        if actor in live:
            continue
        entry = unproven.get(actor)
        until = _day(entry, "until")
        if until is not None and today <= until:
            waiting.append((actor, until.isoformat()))
            continue
        late = f", and its date to be seen by, {until.isoformat()}, has passed. Listed reason: {entry.get('why')}" if until else ""
        problems.append(OrganActProblem("never_seen", actor, f"{actor}: organ {organ} claims it and it has never filed an act{late}"))
    chron = registry.get("chronology")
    chronology_waiting: list[tuple[str, str, str, int]] = []
    if isinstance(chron, Mapping):
        exp = chron.get("experience_only")
        if isinstance(exp, Mapping):
            for kind, entry in sorted(exp.items()):
                if isinstance(entry, Mapping) and str(entry.get("category") or "") == "deferred_arc":
                    until = _day(entry, "until")
                    since = _day(entry, "since")
                    if until is not None and today > until:
                        span = f" (deferred since {since.isoformat()})" if since else ""
                        problems.append(OrganActProblem(
                            "chronology_expired", str(kind),
                            f"{kind}: chronology deferred_arc date {until.isoformat()} has passed{span}. Listed reason: {entry.get('why')}",
                        ))
                    elif until is not None:
                        age = max(0, (today - since).days) if since else 0
                        chronology_waiting.append((str(kind), since.isoformat() if since else "", until.isoformat(), age))
        planned = chron.get("planned_promotions")
        if isinstance(planned, Mapping):
            for kind, entry in sorted(planned.items()):
                if isinstance(entry, Mapping):
                    until = _day(entry, "until")
                    since = _day(entry, "since")
                    if until is not None and today > until:
                        span = f" (planned since {since.isoformat()})" if since else ""
                        problems.append(OrganActProblem(
                            "chronology_expired", str(kind),
                            f"{kind}: chronology planned_promotions date {until.isoformat()} has passed{span}. Listed reason: {entry.get('why')}",
                        ))
                    elif until is not None:
                        age = max(0, (today - since).days) if since else 0
                        chronology_waiting.append((str(kind), since.isoformat() if since else "", until.isoformat(), age))
    return OrganActsResult(problems=tuple(problems), live=len(live), waiting=tuple(waiting),
                           arrived=tuple(sorted(a for a in map(str, unproven) if a in live)),
                           owing=tuple(sorted(str(o) for o, s in organs.items() if (s or {}).get("owed_acts"))),
                           chronology_waiting=tuple(chronology_waiting))


# ---------------------------------------------------------------------------
# 1d. Chronology liveness: the live half of Rule 10 (per-kind, N=14 days)
# ---------------------------------------------------------------------------

CHRONOLOGY_LIVENESS_KEY = "chronology_liveness"
CHRONOLOGY_WINDOW_DAYS = 14
# Arc kinds that only happen on faults, optional play/roam, or sporadic episodes: quiet 14d spells are
# healthy unless their source events WERE written in temporal_self_event while temporal_self_arc got 0 rows.
SPARSE_ARC_KINDS = frozenset({"faculty", "strain", "binding", "play", "street", "roam", "pursuit", "wonder"})
# Folded kinds that only happen on faults/deferrals/rare dream hypotheses: quiet 14d spells are healthy.
SPARSE_FOLDED_KINDS = frozenset({"visual_deferral", "embodied_body_event", "dream_hypothesis"})
CHRONOLOGY_ARCS_SQL = (
    "SELECT kind, count(*), max(began_at) FROM temporal_self_arc "
    "WHERE day_id >= to_char((now() AT TIME ZONE 'America/Denver')::date - (%s + 1), 'YYYY-MM-DD') "
    "AND began_at >= now() - make_interval(days => %s) GROUP BY kind"
)
CHRONOLOGY_EVENTS_SQL = (
    "SELECT source_kind, count(*), max(occurred_at) FROM temporal_self_event "
    "WHERE day_id >= to_char((now() AT TIME ZONE 'America/Denver')::date - (%s + 1), 'YYYY-MM-DD') "
    "AND occurred_at >= now() - make_interval(days => %s) GROUP BY source_kind"
)


@dataclass(frozen=True)
class ChronologyLivenessProblem:
    kind: str  # "arc_silent" | "folded_silent" | "retired_seen" | "issue_closed"
    subject: str
    text: str

    @property
    def key(self) -> str:
        return f"{CHRONOLOGY_LIVENESS_KEY}:{self.kind}:{self.subject}"


@dataclass(frozen=True)
class ChronologyLivenessResult:
    """Per-kind chronology liveness over the last CHRONOLOGY_WINDOW_DAYS days (never a total)."""

    problems: tuple[ChronologyLivenessProblem, ...] = ()
    live_arcs: int = 0
    live_folded: int = 0
    waiting_arcs: tuple[tuple[str, str], ...] = ()
    arrived_arcs: tuple[str, ...] = ()

    @property
    def red(self) -> bool:
        return bool(self.problems)

    def red_keys(self) -> list[str]:
        return [p.key for p in self.problems]

    def summary(self) -> str:
        found = f"{len(self.problems)} problem(s)" if self.red else "all declared kinds live"
        wait = f"; unproven arcs waiting: {', '.join(f'{k} (until {u})' for k, u in self.waiting_arcs)}" if self.waiting_arcs else ""
        arr = f"; unproven arcs arrived, remove from unproven_arcs: {', '.join(self.arrived_arcs)}" if self.arrived_arcs else ""
        return f"{CHRONOLOGY_LIVENESS_KEY}: {self.live_arcs} arc kinds, {self.live_folded} folded kinds live ({CHRONOLOGY_WINDOW_DAYS}d), {found}{wait}{arr}"


def evaluate_chronology_liveness(
    arc_rows: Iterable[Sequence],
    event_rows: Iterable[Sequence],
    registry: Mapping,
    mind_map: Optional[Mapping],
    today: date,
    *,
    window_days: int = CHRONOLOGY_WINDOW_DAYS,
    open_issues: Optional[Mapping[int, bool]] = None,
) -> ChronologyLivenessResult:
    """Pure: per-kind liveness of chronology.arcs, chronology.folded, mind_map retired_kinds, and linked issues."""
    live_arcs = {str(r[0]): (int(r[1] or 0), r[2]) for r in arc_rows if r[0] and int(r[1] or 0) > 0}
    live_events = {str(r[0]): (int(r[1] or 0), r[2]) for r in event_rows if r[0] and int(r[1] or 0) > 0}
    chron = registry.get("chronology") if isinstance(registry, Mapping) else None
    chron = chron if isinstance(chron, Mapping) else {}
    arcs_map = chron.get("arcs") if isinstance(chron.get("arcs"), Mapping) else {}
    folded_map = chron.get("folded") if isinstance(chron.get("folded"), Mapping) else {}
    unproven_arcs = chron.get("unproven_arcs") if isinstance(chron.get("unproven_arcs"), Mapping) else {}
    unproven_folded = chron.get("unproven_folded") if isinstance(chron.get("unproven_folded"), Mapping) else {}
    exp_map = chron.get("experience_only") if isinstance(chron.get("experience_only"), Mapping) else {}
    planned = chron.get("planned_promotions") if isinstance(chron.get("planned_promotions"), Mapping) else {}
    retired = (mind_map.get("retired_kinds") if isinstance(mind_map, Mapping) else None) or {}
    retired = retired if isinstance(retired, Mapping) else {}

    sources_by_arc: dict[str, list[str]] = {}
    for skind, akind in arcs_map.items():
        sources_by_arc.setdefault(str(akind), []).append(str(skind))

    expected_arcs = sorted({str(v) for v in arcs_map.values()} | ({"attention"} if arcs_map else set()))
    problems: list[ChronologyLivenessProblem] = []
    waiting_arcs: list[tuple[str, str]] = []

    for akind in expected_arcs:
        if akind in live_arcs:
            continue
        entry = unproven_arcs.get(akind)
        until = _day(entry, "until")
        if until is not None and today <= until:
            waiting_arcs.append((akind, until.isoformat()))
            continue
        # Sparse / fault-only arc kinds are healthy when quiet unless their source events actually landed
        # in temporal_self_event (proving folding failed) OR an explicit unproven_arcs deadline expired.
        if akind in SPARSE_ARC_KINDS and until is None:
            seen_sources = sorted(s for s in sources_by_arc.get(akind, ()) if s in live_events)
            if not seen_sources:
                continue
            problems.append(ChronologyLivenessProblem(
                "arc_silent", akind,
                f"arc kind {akind}: source events ({', '.join(seen_sources)}) arrived in {window_days}d but produced 0 temporal_self_arc rows.",
            ))
            continue
        late = f", and its unproven_arcs date {until.isoformat()} has passed" if until else ""
        problems.append(ChronologyLivenessProblem(
            "arc_silent", akind,
            f"arc kind {akind}: declared in chronology.arcs but produced 0 temporal_self_arc rows in {window_days}d{late}.",
        ))

    for fkind in sorted(str(k) for k in folded_map):
        if fkind in live_events:
            continue
        entry = unproven_folded.get(fkind)
        until = _day(entry, "until")
        if until is not None and today <= until:
            continue
        if fkind in SPARSE_FOLDED_KINDS and until is None:
            continue
        late = f", and its unproven_folded date {until.isoformat()} has passed" if until else ""
        problems.append(ChronologyLivenessProblem(
            "folded_silent", fkind,
            f"folded kind {fkind}: declared in chronology.folded but produced 0 temporal_self_event rows in {window_days}d{late}.",
        ))

    for rkind, entry in sorted(retired.items()):
        if str(rkind) not in live_events:
            continue
        last = _day(entry, "last")
        n, newest = live_events[str(rkind)]
        if last is None or (newest is not None and _as_utc(newest).date() > last):
            problems.append(ChronologyLivenessProblem(
                "retired_seen", str(rkind),
                f"retired kind {rkind}: retired on {last}, but {n} temporal_self_event row(s) appeared (newest {newest}).",
            ))

    if open_issues is not None:
        for section, bucket in (("experience_only", exp_map), ("planned_promotions", planned), ("unproven_arcs", unproven_arcs)):
            for kind, entry in sorted(bucket.items()):
                if not isinstance(entry, Mapping):
                    continue
                if section == "experience_only" and str(entry.get("category") or "") != "deferred_arc":
                    continue
                issue_num = entry.get("issue")
                if isinstance(issue_num, int) and not isinstance(issue_num, bool) and open_issues.get(issue_num) is False:
                    problems.append(ChronologyLivenessProblem(
                        "issue_closed", str(kind),
                        f"{kind}: linked GitHub issue #{issue_num} is closed or missing while {kind} is still in chronology.{section}.",
                    ))

    arrived = sorted(str(k) for k in unproven_arcs if str(k) in live_arcs)
    return ChronologyLivenessResult(
        problems=tuple(problems),
        live_arcs=sum(1 for k in expected_arcs if k in live_arcs),
        live_folded=sum(1 for k in folded_map if str(k) in live_events),
        waiting_arcs=tuple(waiting_arcs),
        arrived_arcs=tuple(arrived),
    )


def freshness_sql(rung: Rung) -> str:
    """SQL for the newest timestamp of one rung. Parameters: lookback seconds,
    then the lane value when the rung has a lane."""
    where = f"{rung.ts_column} > now() - make_interval(secs => %s)"
    if rung.lane_column:
        where += f" AND {rung.lane_column} = %s"
    return f"SELECT max({rung.ts_column}) FROM {rung.table} WHERE {where}"


@dataclass(frozen=True)
class RungResult:
    rung: str
    status: str  # "fresh" | "stale"
    newest: Optional[datetime]
    age_sec: Optional[float]
    max_age_sec: float

    @property
    def red(self) -> bool:
        return self.status != "fresh"

    def summary(self) -> str:
        if self.newest is None:
            return f"{self.rung}: no row in the lookback window"
        return (
            f"{self.rung}: newest {self.newest.isoformat()} "
            f"({_fmt_age(self.age_sec)} old, limit {_fmt_age(self.max_age_sec)})"
        )


def _as_utc(ts: datetime) -> datetime:
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def _fmt_age(sec: Optional[float]) -> str:
    if sec is None:
        return "?"
    if sec < 120:
        return f"{sec:.0f}s"
    if sec < 7200:
        return f"{sec / 60:.0f}m"
    return f"{sec / 3600:.1f}h"


def evaluate_rung(rung: Rung, newest: Optional[datetime], now: datetime) -> RungResult:
    max_age_sec = rung.max_age.total_seconds()
    if newest is None:
        return RungResult(rung.name, "stale", None, None, max_age_sec)
    age = (_as_utc(now) - _as_utc(newest)).total_seconds()
    status = "fresh" if age <= max_age_sec else "stale"
    return RungResult(rung.name, status, _as_utc(newest), round(age, 1), max_age_sec)


# ---------------------------------------------------------------------------
# 2. Schema / image skew
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrictSchema:
    """One (schema file, writer service) pair whose models other services
    validate. Built from ``orion.schema_skew_discovery.discover`` for the live
    check; ``STRICT_SCHEMAS`` below pins the ones that must stay discovered.

    ``models``: class names in ``path`` the writer writes and some reader reads.
    ``reader_models``: per reader service, the subset it actually reads.
    ``strict``: at least one of ``models`` is extra="forbid" (the 09-20 shape);
    otherwise the pair is the lower-severity silent-drop class.
    """

    path: str  # repo-relative file
    symbol: str  # label used in keys/messages
    producer_service: str
    models: tuple[str, ...] = ()
    reader_models: tuple[tuple[str, tuple[str, ...]], ...] = ()
    strict: bool = True
    deps: tuple[str, ...] = ()  # files the models' inherited fields live in
    writer_evidence: str = ""  # first writer call site, so a card can be triaged

    @property
    def module(self) -> str:
        mod = self.path[: -len(".py")].replace("/", ".")
        return mod[: -len(".__init__")] if mod.endswith(".__init__") else mod

    def models_for(self, reader: str) -> tuple[str, ...]:
        return dict(self.reader_models).get(reader, self.models)

    @classmethod
    def from_candidate(cls, c: "ssd.Candidate", deps: Sequence[str] = ()) -> "StrictSchema":
        return cls(
            path=c.path,
            symbol=c.path,
            producer_service=c.writer,
            models=tuple(c.models),
            reader_models=tuple(sorted((k, tuple(v)) for k, v in c.reader_models.items())),
            strict=c.strict,
            deps=tuple(deps),
            writer_evidence=next(iter(c.evidence.get(c.writer, ())), ""),
        )


#: Pinned: (file, class, writer) facts discovery must keep finding. A test
#: fails if any of these falls out of ``discover()``'s output.
STRICT_SCHEMAS: tuple[StrictSchema, ...] = (
    # orion-field-digester writes substrate_field_state; the attention and proposal
    # runtimes and the hub read it back with model_validate.
    StrictSchema("orion/schemas/field_state.py", "FieldStateV1", "orion-field-digester", models=("FieldStateV1",)),
)


def schemas_from_discovery(disc: "ssd.Discovery") -> list[StrictSchema]:
    return [StrictSchema.from_candidate(c, disc.dependency_files.get(c.path, ())) for c in disc.candidates]


def discovered_schemas(repo_root: Path) -> tuple[list[StrictSchema], "ssd.Discovery"]:
    disc = ssd.discover(Path(repo_root))
    return schemas_from_discovery(disc), disc


@dataclass(frozen=True)
class RunningContainer:
    name: str
    service_dir: Optional[str]  # e.g. "orion-attention-runtime", from compose labels
    image_created: Optional[datetime]
    started_at: Optional[datetime] = None
    # sha256 of the schema file as the container sees it; None when unreadable.
    schema_sha256: Optional[str] = None
    # Model shapes parsed from the container's own copy of the schema file
    # (+ inherited-field files), ``module:Class`` -> shape; None when any of
    # those files could not be read.
    shapes: Optional[Mapping[str, "ssd.ModelShape"]] = None


@dataclass(frozen=True)
class SkewResult:
    schema: str
    service_dir: str
    container: Optional[str]
    # "ok" | "skew" (red) | "drops_fields" | "forbidden_unless_stripped" | "content_differs"
    # | "producer_differs_from_main" | "not_running" | "no_writer" | "unknown"
    status: str
    detail: str
    producer: Optional[str] = None

    @property
    def red(self) -> bool:
        return self.status == "skew"

    @property
    def key(self) -> str:
        return f"skew:{self.schema}:{self.container or self.service_dir}"


def _shape_verdict(schema: StrictSchema, svc: str, writer: RunningContainer, reader: RunningContainer) -> Optional[tuple[str, str]]:
    """Field-level verdict from both containers' own schema copies, or None
    when either side's shapes are unavailable."""
    if writer.shapes is None or reader.shapes is None:
        return None
    diffs = ssd.compare_models(schema.module, schema.models_for(svc), writer.shapes, reader.shapes)
    if diffs is None:
        return None
    broken = [d for d in diffs if d.breaks]
    if broken:
        parts = []
        for d in broken:
            if d.extra_forbidden:
                parts.append(f"{d.model}: writer sends {', '.join(d.extra_forbidden)} (reader forbids extra fields)")
            if d.missing_required:
                parts.append(f"{d.model}: reader requires {', '.join(d.missing_required)} (writer lacks them)")
        return "skew", "; ".join(parts)
    stripped = [d for d in diffs if d.maybe_stripped]
    if stripped:
        return "forbidden_unless_stripped", "; ".join(
            f"{d.model}: writer sends {', '.join(d.maybe_stripped)}; reader forbids extras but has a before-validator that may strip them"
            for d in stripped
        )
    dropped = [d for d in diffs if d.dropped]
    if dropped:
        return "drops_fields", "; ".join(f"{d.model}: reader silently drops {', '.join(d.dropped)}" for d in dropped)
    return "ok", "writer and reader field sets compatible"


def evaluate_skew(
    schema: StrictSchema,
    *,
    schema_commit_time: Optional[datetime],
    schema_sha256_on_ref: Optional[str],
    consumer_services: Iterable[str],
    containers: Sequence[RunningContainer],
) -> list[SkewResult]:
    """Flag reader containers that cannot read what the writer is actually
    writing.

    The reference is the writer's running container, not main: a writer
    deployed from a branch ahead of main is exactly the 09-20 shape, and a
    change merged to main but not yet deployed to the writer breaks nothing.
    Per reader container:

    - both containers' copies parse -> field-level comparison of the models
      this reader reads (``ssd.compare_models``): a writer field a forbid
      reader lacks, or a reader-required field the writer lacks -> skew (red),
      whatever the image ages; writer fields a non-forbid reader lacks ->
      drops_fields (reported); otherwise ok, even when the bytes differ;
    - else same schema file bytes as the writer -> ok;
    - different bytes and the reader image is older than the writer image
      -> skew (red); newer -> content_differs (reported);
    - bytes unreadable on either side -> timestamp fallback: red when the
      reader image predates the schema's last change on main
      (``schema_commit_time``) and the writer image does not.

    The writer gets its own row: ok when it matches main, otherwise
    producer_differs_from_main (reported, not red).
    """
    commit = _as_utc(schema_commit_time) if schema_commit_time else None
    by_service: dict[str, list[RunningContainer]] = collections.defaultdict(list)
    for c in containers:
        if c.service_dir:
            by_service[c.service_dir].append(c)

    producers = by_service.get(schema.producer_service, [])
    producer = producers[0] if producers else None
    ref_sha = producer.schema_sha256 if producer and producer.schema_sha256 else None
    ref_built = _as_utc(producer.image_created) if producer and producer.image_created else None
    pw = schema.producer_service

    results: list[SkewResult] = []
    for svc in sorted(set(consumer_services) | {schema.producer_service}):
        running = by_service.get(svc, [])
        if not running:
            results.append(SkewResult(schema.symbol, svc, None, "not_running", "no running container for this service", pw))
            continue
        for c in running:
            if svc == schema.producer_service:
                if c.schema_sha256 is None or schema_sha256_on_ref is None:
                    results.append(SkewResult(schema.symbol, svc, c.name, "unknown", "producer schema file not readable", pw))
                elif c.schema_sha256 == schema_sha256_on_ref:
                    results.append(SkewResult(schema.symbol, svc, c.name, "ok", "producer schema matches main", pw))
                else:
                    built = f"image {_as_utc(c.image_created).isoformat()}" if c.image_created else "image time unknown"
                    results.append(SkewResult(
                        schema.symbol, svc, c.name, "producer_differs_from_main",
                        f"producer ({built}) writes a {schema.path} that differs from main", pw,
                    ))
                continue
            if producer is None:
                # Nothing is being written right now, so nothing can be rejected.
                results.append(SkewResult(schema.symbol, svc, c.name, "no_writer", "writer has no running container", pw))
                continue
            verdict = _shape_verdict(schema, svc, producer, c)
            if verdict is not None:
                status, why = verdict
                where = f"; written at {schema.writer_evidence}" if schema.writer_evidence and status != "ok" else ""
                results.append(SkewResult(schema.symbol, svc, c.name, status, f"{why} (writer {producer.name}{where})", pw))
                continue
            if c.image_created is None:
                results.append(SkewResult(schema.symbol, svc, c.name, "unknown", "image creation time unreadable", pw))
                continue
            built = _as_utc(c.image_created)
            if ref_sha is not None and c.schema_sha256 is not None:
                vs = f"image built {built.isoformat()}, producer image {ref_built.isoformat() if ref_built else '?'}"
                if c.schema_sha256 == ref_sha:
                    results.append(SkewResult(schema.symbol, svc, c.name, "ok", f"schema file matches producer; {vs}", pw))
                elif ref_built is None or built < ref_built:
                    results.append(SkewResult(schema.symbol, svc, c.name, "skew", f"schema file differs from the producer's; {vs}", pw))
                else:
                    results.append(SkewResult(schema.symbol, svc, c.name, "content_differs", f"schema file differs from the producer's but image is newer; {vs}", pw))
                continue
            if commit is None:
                results.append(SkewResult(schema.symbol, svc, c.name, "unknown", "schema bytes unreadable and no commit time", pw))
                continue
            producer_new = ref_built is None or ref_built >= commit
            ages = f"image built {built.isoformat()}, {schema.path} last changed on main {commit.isoformat()} (schema bytes unreadable)"
            if built < commit and producer_new:
                results.append(SkewResult(schema.symbol, svc, c.name, "skew", ages, pw))
            else:
                results.append(SkewResult(schema.symbol, svc, c.name, "ok", ages, pw))
    return results


def service_dir_from_compose_files(config_files: Optional[str]) -> Optional[str]:
    """``services/<dir>/docker-compose.yml`` -> ``<dir>`` from the compose label
    (which may point into any worktree)."""
    if not config_files:
        return None
    for entry in config_files.split(","):
        parts = Path(entry.strip()).parts
        for i in range(len(parts) - 2, -1, -1):
            if parts[i] == "services" and i + 1 < len(parts) - 1:
                return parts[i + 1]
    return None


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


@dataclass
class LadderReport:
    rungs: list[RungResult] = field(default_factory=list)
    skew: list[SkewResult] = field(default_factory=list)
    cannot_check: list[str] = field(default_factory=list)
    # Merged hand-applied SQL migrations vs the live schema (orion/sql_migration_drift.py).
    # None = the section did not run this tick (skipped or could not check).
    migrations: Optional[DriftReport] = None
    # Blind-detector watch (orion/vision_detection_rate_watch.py), one per
    # 24/7 camera. Red: collapsed / silent. Green: ok. "unknown" is reported
    # via cannot_check by the caller; quiet / low are neither red nor green.
    detection_rates: list[dr.DetectionRateResult] = field(default_factory=list)
    # Alarm rows back in the PE table (#4234). None = the check did not run this tick.
    alarm_pe_absence: Optional[AlarmPeAbsenceResult] = None
    # grammar_acts' actors vs config/integration/organs.yaml. None = the check did not run this tick.
    organ_acts: Optional[OrganActsResult] = None
    # Per-kind chronology arc/folded/retired liveness (Rule 10 live half). None = did not run this tick.
    chronology_liveness: Optional[ChronologyLivenessResult] = None
    # Camera visits with no row behind them. A check that could not run is absent.
    visit_writers: list[VisitWriterResult] = field(default_factory=list)
    # Camera windows no model read. None = the check did not run this tick.
    sight_unread: Optional[SightUnreadResult] = None

    @property
    def red_sight_unread(self) -> bool:
        return self.sight_unread is not None and self.sight_unread.red

    @property
    def red_visit_writers(self) -> list[VisitWriterResult]:
        return [v for v in self.visit_writers if v.red]

    @property
    def red_organ_acts(self) -> bool:
        return self.organ_acts is not None and self.organ_acts.red

    @property
    def red_chronology_liveness(self) -> bool:
        return self.chronology_liveness is not None and self.chronology_liveness.red

    @property
    def red_alarm_pe_absence(self) -> bool:
        return self.alarm_pe_absence is not None and self.alarm_pe_absence.red

    @property
    def red_detection_rates(self) -> list[dr.DetectionRateResult]:
        return [d for d in self.detection_rates if d.red]

    @property
    def red_migrations(self) -> list:
        return self.migrations.red_files if self.migrations is not None else []

    @property
    def red_rungs(self) -> list[RungResult]:
        return [r for r in self.rungs if r.red]

    @property
    def red_skew(self) -> list[SkewResult]:
        return [s for s in self.skew if s.red]

    @property
    def red(self) -> bool:
        """From the keys, so a red report always names a check: a new red source goes in ``red_keys`` only."""
        return bool(self.red_keys())

    def red_keys(self) -> list[str]:
        """Stable identifiers for debounce: one per failing rung / skewed container."""
        keys = [f"rung:{r.rung}" for r in self.red_rungs]
        keys += [s.key for s in self.red_skew]
        keys += [f.key for f in self.red_migrations]
        keys += [f"rung:{d.name}" for d in self.red_detection_rates]
        if self.red_alarm_pe_absence:
            keys.append(ALARM_PE_ABSENCE_KEY)
        if self.organ_acts is not None:
            keys += self.organ_acts.red_keys()
        if self.chronology_liveness is not None:
            keys += self.chronology_liveness.red_keys()
        keys += [v.key for v in self.red_visit_writers]
        if self.red_sight_unread:
            keys.append(SIGHT_UNREAD_KEY)
        return sorted(set(keys))

    def green_keys(self, delivered: Iterable[str] = ()) -> list[str]:
        """Keys whose check actually ran this tick and came back not-red.

        A rung whose query errored is absent from ``rungs`` entirely, and a
        container that could not be inspected is ``unknown``/``not_running``;
        neither counts as recovered, so a flaky DB/docker read cannot re-arm a
        card that was already delivered.

        ``delivered``: keys already carded. An organ-act key names an actor, and an actor can leave the
        organ list, so any delivered one that is not red now has recovered.
        """
        keys = [f"rung:{r.rung}" for r in self.rungs if not r.red]
        # Only "ok" (>= rearm ratio): unknown, quiet (a night proves nothing
        # about a blind detector) and low (hysteresis) must not re-arm a card
        # that was already delivered.
        keys += [f"rung:{d.name}" for d in self.detection_rates if d.green]
        # A key is green only if no row for it is red this tick: one reader
        # container is compared against every writer of the file, and the
        # same key can be red against one writer and ok against another.
        # Known flap: if the only red writer stops running (no_writer) while
        # another writer's row is ok, the key re-arms and fires again when
        # that writer returns -- acceptable, it is again unreadable then.
        red = {s.key for s in self.skew if s.red}
        keys += sorted({
            s.key for s in self.skew
            if not s.red and s.status not in ("unknown", "not_running", "no_writer") and s.key not in red
        })
        # Only files the migration section actually evaluated this tick; a tick where it
        # could not run leaves migrations=None, so a DB blip cannot re-arm a delivered card.
        if self.migrations is not None:
            keys += self.migrations.green_keys()
        # Only when the check ran this tick (a failed read leaves None and re-arms nothing).
        if self.alarm_pe_absence is not None and not self.alarm_pe_absence.red:
            keys.append(ALARM_PE_ABSENCE_KEY)
        if self.organ_acts is not None:
            still = set(self.organ_acts.red_keys())
            keys += [k for k in delivered if k.startswith(f"{ORGAN_ACTS_KEY}:") and k not in still]
        if self.chronology_liveness is not None:
            still_c = set(self.chronology_liveness.red_keys())
            keys += [k for k in delivered if k.startswith(f"{CHRONOLOGY_LIVENESS_KEY}:") and k not in still_c]
        keys += [v.key for v in self.visit_writers if v.green]
        if self.sight_unread is not None and self.sight_unread.green:
            keys.append(SIGHT_UNREAD_KEY)
        return sorted(keys)

    def severity(self) -> str:
        """critical when anything that stops cognition is red; warning when the
        only findings are a blind detector (perception degraded, nothing stopped), camera
        visits with no record, or an act filed under the wrong name (nothing stopped, the record is incomplete)."""
        keys = self.red_keys()
        warning_only = all(
            k.startswith(("rung:detection_rate:", f"{ORGAN_ACTS_KEY}:", f"{CHRONOLOGY_LIVENESS_KEY}:", f"{VISIT_WRITER_KEY}:"))
            for k in keys
        )
        return "warning" if keys and warning_only else "critical"

    def alert_message(self) -> str:
        lines = []
        if self.red_rungs:
            lines.append("Part of the substrate ladder has stopped writing:")
            lines += [f"- {r.summary()}" for r in self.red_rungs]
        if self.red_skew:
            lines.append("Containers cannot read a schema another service is writing (their copy is older or incompatible):")
            seen = set()
            for s in self.red_skew:
                if s.key in seen:
                    continue
                seen.add(s.key)
                lines.append(f"- {s.container} ({s.service_dir}) reading {s.schema} from {s.producer or '?'}: {s.detail}")
            lines.append("Rebuild/redeploy those readers; a forbid-model change is a consumer-first migration.")
        if self.red_migrations:
            lines += alert_lines(self.migrations)
        if self.red_alarm_pe_absence:
            lines.append("Alarms are being written to the prediction-error table again (no reader looks there):")
            lines.append(f"- {self.alarm_pe_absence.summary()}")
            lines.append("Check which orion-substrate-runtime image is running; alarms belong in substrate_node_signal_history.")
        if self.red_detection_rates:
            lines.append("A camera's detector has gone blind or silent (frames keep arriving, detections collapsed or stopped vs the same hours on recent days):")
            lines += [f"- {d.summary()}" for d in self.red_detection_rates]
        if self.red_organ_acts:
            lines.append("What Orion's organs did does not match the organ list (config/integration/organs.yaml: acts, unproven_acts, retired_acts):")
            lines += [f"- {p.text}" for p in self.organ_acts.problems]
            lines.append("Fix the list, or find out why the act is never filed. The rule: .agents/wiki/contracts.md, Integration gate.")
        if self.red_chronology_liveness:
            lines.append("Orion's live chronology does not match config/integration/organs.yaml (Rule 10 live half):")
            lines += [f"- {p.text}" for p in self.chronology_liveness.problems]
            lines.append("Check why the declared arc or folded kind went silent, or update config/integration/organs.yaml.")
        if self.red_visit_writers:
            lines.append("Somebody was on camera and Orion has no record of the visit:")
            lines += [f"- {v.summary()}" for v in self.red_visit_writers]
            lines.append("Read the orion-sql-writer log for vision_office_sessions and vision_belief, and for pictures not searched "
                         "the orion-vision-host status (adaface_shadow).")
        if self.red_sight_unread:
            lines.append("Orion's cameras send windows, and the scene reads fail:")
            lines.append(f"- {self.sight_unread.summary()}")
            lines.append("Is orion-vision-council running? Read its log for 'cortex hop failed', then orion-cortex-orch, orion-cortex-exec and the GPU pool.")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "red": self.red,
            "red_keys": self.red_keys(),
            "cannot_check": list(self.cannot_check),
            "retired_rungs": [{"rung": n, "retired_on": d, "replaced_by": why} for n, d, why in RETIRED_RUNGS],
            "rungs": [
                {
                    "rung": r.rung,
                    "status": r.status,
                    "newest": r.newest.isoformat() if r.newest else None,
                    "age_sec": r.age_sec,
                    "max_age_sec": r.max_age_sec,
                }
                for r in self.rungs
            ],
            "skew": [
                {
                    "schema": s.schema,
                    "producer": s.producer,
                    "service_dir": s.service_dir,
                    "container": s.container,
                    "status": s.status,
                    "detail": s.detail,
                }
                for s in self.skew
            ],
            "alarm_pe_absence": None if self.alarm_pe_absence is None else {
                "red": self.alarm_pe_absence.red,
                "rows": self.alarm_pe_absence.rows,
                "rows_by_node": dict(self.alarm_pe_absence.rows_by_node),
                "newest": self.alarm_pe_absence.newest.isoformat() if self.alarm_pe_absence.newest else None,
                "window_sec": self.alarm_pe_absence.window_sec,
            },
            "organ_acts": None if self.organ_acts is None else {
                "red": self.organ_acts.red,
                "live_actors": self.organ_acts.live,
                "problems": [{"kind": p.kind, "actor": p.actor, "text": p.text} for p in self.organ_acts.problems],
                "waiting": [{"actor": a, "until": u} for a, u in self.organ_acts.waiting],
                "arrived": list(self.organ_acts.arrived),
                "owing": list(self.organ_acts.owing),
            },
            "chronology_liveness": None if self.chronology_liveness is None else {
                "red": self.chronology_liveness.red,
                "live_arcs": self.chronology_liveness.live_arcs,
                "live_folded": self.chronology_liveness.live_folded,
                "problems": [{"kind": p.kind, "subject": p.subject, "text": p.text} for p in self.chronology_liveness.problems],
                "waiting_arcs": [{"kind": k, "until": u} for k, u in self.chronology_liveness.waiting_arcs],
                "arrived_arcs": list(self.chronology_liveness.arrived_arcs),
            },
            "visit_writers": [
                {"key": v.key, "red": v.red, "seen": v.seen, "missing": v.missing,
                 "newest_missing": v.newest_missing.isoformat() if v.newest_missing else None}
                for v in self.visit_writers
            ],
            "sight_unread": None if self.sight_unread is None else {
                "red": self.sight_unread.red,
                "asked": self.sight_unread.asked,
                "unread": self.sight_unread.unread,
                "windows": self.sight_unread.windows,
                "served": self.sight_unread.served,
                "newest_unread": self.sight_unread.newest_unread.isoformat() if self.sight_unread.newest_unread else None,
            },
            "detection_rates": [
                {
                    "rung": d.name,
                    "status": d.status,
                    "windows": d.current.windows,
                    "detected": d.current.detected,
                    "share": d.current.share,
                    "baseline_share": d.baseline_share,
                    "baseline_days": d.baseline_days_used,
                    "reason": d.reason,
                }
                for d in self.detection_rates
            ],
            "migrations": None if self.migrations is None else [
                {
                    "file": f.name,
                    "status": f.status,
                    "red": f.red,
                    "in_window": f.in_window,
                    "changed_at": f.changed_at.isoformat(),
                    "problems": [{"kind": p.kind, "name": p.name, "status": p.status} for p in f.problems],
                    "apply": f.apply_command() if f.red else None,
                }
                for f in self.migrations.files
                if f.in_window
            ],
        }


def evaluate_ladder(
    newest_by_rung: Mapping[str, Optional[datetime]],
    now: datetime,
    *,
    rungs: Sequence[Rung] = RUNGS,
) -> list[RungResult]:
    return [evaluate_rung(r, newest_by_rung.get(r.name), now) for r in rungs if r.name in newest_by_rung]

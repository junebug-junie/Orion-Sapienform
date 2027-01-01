"""temporal_self.update: Orion's regulation as a LangGraph thread (Temporal Self rev 4, PR #2369,
order 3 "R2/R3 core").

One invocation per (coalesced) event on the day's thread ``temporal_self:orion:<local date>``:

    ingest -> regulate -> physiology -> immune -> self_monitor -> feeling -> chronicle -> done

* regulate: reads E1/S1/S2 (``deps.read_inputs``), folds them through the pure, I/O-free
  ``orion.regulation.arousal.classify_arousal`` with the previous reading carried by the
  checkpoint (hysteresis lives there), embeds the latest drive readings verbatim, projects the
  ``RegulationStateV1`` to Redis, and records one ``arousal_transition`` event on a level change.

* physiology (body economy Patch A3, Organ 1 Body): at most once per
  ``physiology_min_interval_sec`` (chat-turn steps inside it are skipped), reads every constraint's
  source (``deps.read_body``; the cabinet comes from this step's own regulate inputs, never a
  second query), folds them with the pure ``orion.physiology.body.build_physiology_state`` and
  hands the ``PhysiologyStateV1`` to ``deps.project_physiology`` (Redis ``orion:physiology:latest``
  + bus ``orion:physiology:state`` -> sql-writer ``physiology_state``). Own timeout; a failure is a
  warning and never touches the regulation reading. Nothing decides from it yet (no prices).
  Felt state (body economy Organ 5): after pricing, each constraint whose price binds writes
  ``body_binding`` rows into ``temporal_self_event`` (onset, change, keepalive, release;
  ``app.body_binding``) so the chronicle folds one ``binding`` arc per constraint episode. The
  per-constraint episode rides in this checkpoint as ``binding_episodes``.

* immune (R4): while arousal is ``idle`` and at most once per ``immune_interval_sec`` (6 h), reads
  24 h of the glossary's semantic field channels (``deps.read_immune_series``), judges them with the
  pure ``orion.regulation.immune.sweep`` (constant / floor-locked / replayed / decayed-to-zero),
  records each finding as one ``immune_finding`` row (``deps.record_immune``) and sets
  ``RegulationStateV1.immune_findings_open``. It never fixes anything. Last run time and count
  live in this checkpoint (``immune``) and carry over midnight. Own timeout; a failure is a
  warning and never touches the regulation reading.

* self_monitor (self-monitor organ patch 2, docs/superpowers/specs/2026-10-20-self-monitor-organ-design.md):
  at most once per ``self_monitor_interval_sec`` (1 h), reads every bet source for the 7-day window
  (``deps.collect_self_monitor``: ``orion.self_monitor.collect``, the same path the report uses),
  applies hysteresis with the compact per-faculty carry in this checkpoint (``self_monitor.carry``,
  carried over midnight; ``orion.self_monitor.host.evaluate``), publishes the held
  ``SelfMonitorStateV1`` (Redis ``orion:self_monitor:latest``), appends one history row, and writes
  one ``faculty_status_changed`` row in ``temporal_self_event`` per held status change (plus a
  keepalive every 12 h while a notable status holds), which the chronicle folds into ``faculty``
  arcs. A failed event write leaves the carry unrecorded, so the next evaluation retries it. Own
  timeout; a failure is a warning and never touches the regulation reading. No effects: nothing
  obeys the state yet.

* chronicle (patch 3): runs the pure chronology reducer (``orion.temporal_self``) live through
  ``deps.chronicle`` (``app.temporal_self_chronicle.Chronicler``): reads every bound source up to
  ``now - TEMPORAL_SELF_READ_LAG_SEC``, folds, and commits arcs / closed days / frame / cursors /
  reducer state in one transaction per window. The reducer's state lives in its own table, never
  in this checkpoint (it reaches ~1.2 MB); the checkpoint keeps a one-line summary. A chronicle
  failure is a warning on this step and never touches the regulation reading.

No LLM, no GPU lease. Nothing reads arousal or the chronology yet (spec order 6 and patch 4).
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from orion.feeling.baselines import utc as feeling_utc
from orion.feeling.news import (
    FeelingNewsConfig,
    FeelingNewsState,
    deserialize_news_state,
    feeling_news,
    local_day as feeling_local_day,
    seed_feeling_news_state,
    serialize_news_state,
)
from orion.feeling.reducer import reduce_feeling_frame
from orion.regulation.arousal import classify_arousal, strain_causes
from orion.regulation.immune import ImmuneConfig, sweep as immune_sweep
from app.body_binding import binding_row, keep_entry, plan_constraint
from orion.physiology.body import BodyConfig, BodyInputs, HeatInput, build_physiology_state
from orion.physiology.budget import SELF_SPENT_CONSTRAINTS
from orion.schemas.drive_reading import DriveReadingV1
from orion.schemas.feeling import FeelingFrameV1, FeelingTransitionV1
from orion.schemas.physiology import PhysiologyStateV1
from orion.schemas.self_monitor import SelfMonitorStateV1
from orion.self_monitor.host import evaluate as self_monitor_evaluate
from orion.self_monitor.host import event_row as faculty_event_row
from orion.self_monitor.host import mark_recorded, summary as self_monitor_summary
from orion.schemas.regulation import (
    TEMPORAL_SELF_WORKFLOW,
    ArousalInputsV1,
    ArousalReadingV1,
    RegulationStateV1,
)
from zoneinfo import ZoneInfo

from app.feeling_store import (
    FeelingDailyRollup,
    advance_daily_rollup,
    empty_daily_rollup,
)

logger = logging.getLogger("orion-durable-runs.temporal_self_graph")

NODES = ("ingest", "regulate", "physiology", "immune", "self_monitor", "feeling", "chronicle", "done")
IMMUNE_TRACE_CAP = 20   # finding ids kept in the checkpoint


class TemporalSelfGraphState(TypedDict, total=False):
    workflow: str                # always TEMPORAL_SELF_WORKFLOW; the runner's resume sweep skips it
    thread_id: str
    day_id: str
    event: dict                  # {event_id, kind, correlation_id, at, juniper}
    regulation: dict             # RegulationStateV1 json, carried across events by the checkpoint
    last_inputs: dict            # ArousalInputsV1 json: seeds the cabinet reflex's hysteresis
    last_juniper_turn_at: Optional[str]   # newest Juniper turn seen on the bus (ISO)
    transition: Optional[dict]   # {"from", "to"} when this step changed the level (transient)
    warnings: list
    chronicle: Optional[dict]    # Chronicler.step() summary: watermark, lag, windows, error
    immune: dict                 # {last_run_at, open, findings[<=20], coverage, error, skipped}: carried across days
    # Strain causes already recorded for the open strain episode (None: none recorded yet, or not
    # strained). Carried across days so a long episode is not re-seeded at every midnight.
    strain_causes_seen: Optional[list]
    strain_row_at: Optional[str]     # when the last strain row (level, cause, seed or keepalive) was written
    strain_causes_now: Optional[list]  # the strain causes present at that row
    physiology_at: Optional[str]     # when the physiology node last produced a state (ISO)
    physiology: Optional[dict]       # its one-line summary: tick_id, no_reading, error
    # Patch B2: the Budget organ's carry between ticks {constraint: {price, bind, ceiling_since, at}}.
    physiology_prices: Optional[dict]
    # Felt state: per-constraint binding episode {constraint: {open, began_at, state, row_at,
    # bound_since, slack_since, seen_at}} (app.body_binding). Carried across days.
    binding_episodes: Optional[dict]
    self_monitor_at: Optional[str]   # when the self_monitor node last ran (ISO), success or failure
    # {carry: {faculty: compact hysteresis + recorded status}, summary: {...}}: carried across days.
    self_monitor: Optional[dict]
    # Feeling Patch 1 shadow node: one-line summary for /health, serialized FeelingNewsState carry,
    # and local-day arousal_read_failures_today counter (both carries cross midnight in CARRIED_KEYS).
    feeling: Optional[dict]
    feeling_news: Optional[dict]
    feeling_arousal_failures: Optional[dict]


@dataclass
class TemporalSelfDeps:
    read_inputs: Callable[[datetime, Optional[ArousalInputsV1], Optional[datetime]], Awaitable[ArousalInputsV1]]
    read_drives: Callable[[datetime], Awaitable[tuple[list[DriveReadingV1], list[str]]]]
    project: Callable[[RegulationStateV1], Awaitable[None]]
    record_transition: Callable[[Optional[ArousalReadingV1], ArousalReadingV1, str], Awaitable[bool]]
    now: Callable[[], datetime]
    # Strain loop part 1: write a row when a strain cause joins an episode, or to seed an episode
    # the chronicle has no onset row for. None (TEMPORAL_SELF_STRAIN_ARCS_ENABLED=false): no rows.
    record_cause: Optional[Callable[[ArousalReadingV1, str, list[str], bool], Awaitable[bool]]] = None
    arousal_enabled: bool = True
    engaged_minutes: float = 45.0
    gpu_queue_floor: int = 2
    gpu_sustain_sec: float = 300.0
    clear_sec: float = 600.0
    max_prev_gap_sec: float = 360.0
    # Patch 3: one chronology step (``Chronicler.step``); None = TEMPORAL_SELF_CHRONICLE_ENABLED off.
    chronicle: Optional[Callable[[], Awaitable[dict]]] = None
    # Hard ceiling on one chronicle call. The chronicler itself stops starting windows after 30 s
    # and every statement has a 30 s timeout; this catches anything else (review finding: a hung
    # read would otherwise hold every queued tick and chat turn, and the regulate checkpoint).
    chronicle_timeout_sec: float = 120.0
    # Rest mode: copy new rest transitions into temporal_self_event, before the chronicle reads it. Never raises.
    copy_rest_transitions: Optional[Callable[[], Awaitable[int]]] = None
    # R4 immune sweep. read: now -> {(node, channel): samples} and {(node, channel): semantics};
    # record: (findings, day_id, now) -> written ok. None = TEMPORAL_SELF_IMMUNE_ENABLED off.
    read_immune_series: Optional[Callable[[datetime], Awaitable[tuple[dict, dict]]]] = None
    record_immune: Optional[Callable[[list, str, datetime], Awaitable[bool]]] = None
    immune_interval_sec: float = 21600.0
    # The read is ~3 s live; the store's statement timeout is 45 s. This is the hard ceiling.
    immune_timeout_sec: float = 90.0
    immune_config: ImmuneConfig = ImmuneConfig()
    # Body economy Patch A3. read_body: (now, heat) -> (BodyInputs, warnings); project_physiology:
    # PhysiologyStateV1 -> None (raises on failure). None = ORION_PHYSIOLOGY_ENABLED off.
    read_body: Optional[Callable[[datetime, HeatInput], Awaitable[tuple[BodyInputs, list[str]]]]] = None
    project_physiology: Optional[Callable[[PhysiologyStateV1], Awaitable[None]]] = None
    body_config: BodyConfig = BodyConfig()
    # The regulation tick is 120 s; a chat turn also steps the thread. 100 s keeps one state per
    # tick and skips turn-driven steps in between.
    physiology_min_interval_sec: float = 100.0
    physiology_timeout_sec: float = 30.0
    # Patch B2 (SHADOW): (state, body inputs, last carry, now) -> (priced state, carry). None =
    # ORION_PHYSIOLOGY_PRICES_ENABLED off: the Body readings are published unpriced.
    price_body: Optional[Callable[[PhysiologyStateV1, BodyInputs, Optional[dict], datetime],
                                  tuple[PhysiologyStateV1, dict]]] = None
    # needs-not-cost Patch 1 (SHADOW): (now, priced state) -> PhysiologyNeedsV1 (orion.physiology.needs). Its own
    # reads fail one by one into "unread" needs; a raise here costs only the needs (warning needs_failed).
    # None = ORION_PHYSIOLOGY_NEEDS_ENABLED off.
    read_needs: Optional[Callable[[datetime, PhysiologyStateV1], Awaitable[Any]]] = None
    # Felt state: write one body_binding row (app.body_binding.binding_row) -> written ok. None =
    # TEMPORAL_SELF_BINDING_ARCS_ENABLED off (or physiology off): no rows, no binding arcs.
    record_binding: Optional[Callable[[dict], Awaitable[bool]]] = None
    # The longest reading gap that keeps a binding run continuous: three ticks (main.py sets
    # 3 x TEMPORAL_SELF_TICK_SEC, the same rule as max_prev_gap_sec).
    binding_max_gap_sec: float = 360.0
    # Self-monitor organ patch 2. collect: now -> the window's candidate state (before hysteresis);
    # publish: held state -> None (Redis; raises on failure); record_history: held state -> None
    # (raises); record_faculty_events: rows -> written ok. None = SELF_MONITOR_ENABLED off.
    collect_self_monitor: Optional[Callable[[datetime], Awaitable[SelfMonitorStateV1]]] = None
    publish_self_monitor: Optional[Callable[[SelfMonitorStateV1], Awaitable[None]]] = None
    record_self_monitor_history: Optional[Callable[[SelfMonitorStateV1], Awaitable[None]]] = None
    record_faculty_events: Optional[Callable[[list], Awaitable[bool]]] = None
    # Evolving self, Patch 6: ask for a rebuild of the live operational self-state (app/operational_self.py),
    # which runs in its own task. None: off.
    refresh_operational: Optional[Callable[[str], None]] = None
    self_monitor_interval_sec: float = 3600.0
    # The live read is ~1 s (patch 1's report, 11-03); each of the 5 reads has a 15 s timeout.
    self_monitor_timeout_sec: float = 120.0
    # Feeling Patch 1 shadow node (docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md).
    # read_feeling_inputs: now -> FeelingInputsBundle (arousal via canonical arousal_read/arousal_view,
    # plus read-only Postgres loaders). None = FEELING_SHADOW_ENABLED off.
    read_feeling_inputs: Optional[Callable[[datetime], Awaitable[Any]]] = None
    project_feeling: Optional[Callable[[FeelingFrameV1], Awaitable[None]]] = None
    record_feeling_transition: Optional[Callable[[FeelingTransitionV1], Awaitable[bool]]] = None
    load_feeling_seed: Optional[Callable[[datetime], Awaitable[Optional[list[FeelingTransitionV1]]]]] = None
    load_feeling_rollup: Optional[Callable[[str], Awaitable[Optional[FeelingDailyRollup]]]] = None
    record_feeling_rollup: Optional[Callable[[FeelingDailyRollup], Awaitable[Optional[int]]]] = None
    # Issue #5646: one marker a local day when the rollup write fails. None = do not write a marker.
    record_feeling_rollup_lane_failed: Optional[Callable[[str, str], Awaitable[bool]]] = None
    feeling_news_config: Optional[FeelingNewsConfig] = None
    feeling_tz_name: str = "America/Denver"
    # Feelings that won attention: one row each, brought up to date (app/feeling_noticed_store.py). Never raises. None: not wired.
    sync_feeling_noticed: Optional[Callable[[datetime], Awaitable[Optional[int]]]] = None
    feeling_timeout_sec: float = 30.0


def _dt(v: Any) -> Optional[datetime]:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v if v.tzinfo else v.replace(tzinfo=timezone.utc)
    try:
        d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _prev_reading(regulation: Optional[dict]) -> Optional[ArousalReadingV1]:
    """The checkpointed reading, or None if the stored shape no longer validates (a stale
    checkpoint must not crash-loop the writer; it costs one step of hysteresis memory)."""
    if not regulation:
        return None
    try:
        return ArousalReadingV1.model_validate(regulation.get("arousal") or {})
    except Exception:  # noqa: BLE001
        logger.warning("regulation_prev_reading_invalid", exc_info=True)
        return None


def _prev_inputs(raw: Optional[dict]) -> Optional[ArousalInputsV1]:
    if not raw:
        return None
    try:
        return ArousalInputsV1.model_validate(raw)
    except Exception:  # noqa: BLE001
        return None


# Strain loop part 1: while strained, a row at least this often (a keepalive, ``joined == []``), so
# the chronology can tell "still strained" from "the closing row was lost". The reducer closes a
# strain arc with no row for 2.5x this (``ReducerConfig.strain_stale_sec``).
STRAIN_KEEPALIVE_SEC = 1800.0


# A cause that LEFT (or came back) is recorded no sooner than this after the last strain row, so a
# cause flapping around its threshold costs at most one row per 10 min; a cause that JOINS the
# episode for the first time is recorded at once.
STRAIN_CAUSE_CHANGE_MIN_SEC = 600.0


async def _strain_causes_step(
    deps: TemporalSelfDeps, reading: ArousalReadingV1, state: TemporalSelfGraphState, level_row_written: bool,
    warnings: list,
) -> tuple[Optional[list], Optional[str], Optional[list]]:
    """Strain loop part 1. A level row is written only when the level changes, so a cause that joins
    an episode already strained (the cabinet going critical mid-episode) was never recorded. While
    strained, write a row when a cause joins, when the causes present now differ from the last row's
    (a cause left, e.g. the cabinet cooled; at most every STRAIN_CAUSE_CHANGE_MIN_SEC), a seed row
    when nothing was recorded for the episode (the first step after deploy, a lost onset row), and a
    keepalive every STRAIN_KEEPALIVE_SEC. Every row carries the causes present now.
    Returns the new ``(strain_causes_seen, strain_row_at, strain_causes_now)``; a failed write keeps
    the old values, so the next step retries it."""
    if deps.record_cause is None or reading.arousal_level != "strained":
        return None, None, None
    now = reading.observed_at
    causes = strain_causes(reading.reasons)
    if level_row_written:
        return causes, now.isoformat(), causes  # the onset row carries this episode's causes
    seen = state.get("strain_causes_seen")
    row_at = _dt(state.get("strain_row_at"))
    recorded_now = state.get("strain_causes_now")
    joined = [c for c in causes if c not in (seen or [])]
    age = None if row_at is None else (now - row_at).total_seconds()
    due = age is None or age >= STRAIN_KEEPALIVE_SEC
    # None: no row since this key existed (the first steps after deploy) -- what the last row
    # carried is unknown here, so write one once the rate limit allows rather than wait for the
    # keepalive.
    changed = ((recorded_now is None or set(causes) != set(recorded_now))
               and age is not None and age >= STRAIN_CAUSE_CHANGE_MIN_SEC)
    if seen is not None and not joined and not due and not changed:
        return seen, state.get("strain_row_at"), recorded_now
    if not await deps.record_cause(reading, state.get("day_id") or "", joined, seen is None):
        warnings.append("strain_cause_write_failed")
        return seen, state.get("strain_row_at"), recorded_now
    return list(seen or []) + joined, now.isoformat(), causes


async def _binding_step(deps: TemporalSelfDeps, model: PhysiologyStateV1, state: TemporalSelfGraphState,
                        now: datetime, warnings: list) -> dict:
    """Felt state. Per constraint, one ``plan_constraint`` step over this tick's priced reading;
    a due row is written through ``deps.record_binding``. A failed write keeps the episode as it
    was, so the next tick retries. Returns the new ``binding_episodes``."""
    carry = dict(state.get("binding_episodes") or {})
    priced = {c.constraint: c for c in model.constraints if c.price is not None}
    self_spent = set(SELF_SPENT_CONSTRAINTS) | set(model.strain.self_spent if model.strain is not None else [])
    out: dict = {}
    failed = False
    for name in sorted(set(carry) | set(priced)):
        reading = priced.get(name)
        entry = carry.get(name) or {}
        try:
            plan = plan_constraint(entry, reading.price.bind_state if reading is not None else None, now,
                                   max_gap_sec=deps.binding_max_gap_sec)
            if plan.row is None:
                new = plan.written
            else:
                ok = await deps.record_binding(binding_row(plan, reading, now, state.get("day_id") or "",
                                                           self_spent=name in self_spent))
                new = plan.written if ok else plan.failed
                failed = failed or not ok
        except Exception:  # noqa: BLE001 - one bad entry must not cost the others or the body
            logger.warning("body_binding_step_failed constraint=%s", name, exc_info=True)
            new, failed = entry, True
        if keep_entry(new):
            out[name] = new
    if failed:
        warnings.append("binding_write_failed")
    return out


def build_temporal_self_graph(deps: TemporalSelfDeps, checkpointer: Any):
    async def ingest(state: TemporalSelfGraphState) -> dict:
        ev = dict(state.get("event") or {})
        last_turn = state.get("last_juniper_turn_at")
        if ev.get("kind") == "chat_turn" and ev.get("juniper") and ev.get("at"):
            at = _dt(ev["at"])
            if at is not None and (last_turn is None or at > (_dt(last_turn) or at)):
                last_turn = at.isoformat()
        return {"workflow": TEMPORAL_SELF_WORKFLOW, "transition": None, "warnings": [],
                "last_juniper_turn_at": last_turn}

    async def regulate(state: TemporalSelfGraphState) -> dict:
        now = deps.now()
        prev = _prev_reading(state.get("regulation"))
        # The cabinet reflex's hysteresis seed obeys the same gap rule as the previous reading:
        # after an outage, an old "hot" must not hold the reflex hot (review finding).
        prev_inputs = _prev_inputs(state.get("last_inputs"))
        if prev_inputs is not None:
            gap = (now - prev_inputs.observed_at).total_seconds()
            if gap < 0 or gap > deps.max_prev_gap_sec:
                prev_inputs = None
        inputs = await deps.read_inputs(now, prev_inputs, _dt(state.get("last_juniper_turn_at")))
        reading = classify_arousal(
            prev, inputs, enabled=deps.arousal_enabled, engaged_minutes=deps.engaged_minutes,
            gpu_queue_floor=deps.gpu_queue_floor, gpu_sustain_sec=deps.gpu_sustain_sec,
            clear_sec=deps.clear_sec, max_prev_gap_sec=deps.max_prev_gap_sec)
        drives, warnings = await deps.read_drives(now)
        warnings = list(warnings)
        transition = None
        recorded = False
        # A new level episode began: the level changed, or the previous reading was too old to
        # carry (``since`` restarted after an outage). Either way ``since`` moved.
        if prev is None or prev.since != reading.since:
            transition = {"from": prev.arousal_level if prev else None, "to": reading.arousal_level}
            recorded = await deps.record_transition(prev, reading, state.get("day_id") or "")
            if not recorded:
                warnings.append("transition_write_failed")
        seen, row_at, causes_now = await _strain_causes_step(deps, reading, state, recorded, warnings)
        open_findings = int((state.get("immune") or {}).get("open") or 0)
        model = RegulationStateV1(generated_at=now, arousal=reading, drives=drives, warnings=warnings,
                                  immune_findings_open=max(0, open_findings))
        try:
            await deps.project(model)
        except Exception:  # noqa: BLE001 - Redis down: readers see missing -> unknown, by design
            logger.warning("regulation_project_failed", exc_info=True)
            model = model.model_copy(update={"warnings": warnings + ["project_failed"]})
        return {"regulation": model.model_dump(mode="json"), "last_inputs": inputs.model_dump(mode="json"),
                "transition": transition, "warnings": model.warnings, "strain_causes_seen": seen, "strain_row_at": row_at,
                "strain_causes_now": causes_now}

    async def physiology(state: TemporalSelfGraphState) -> dict:
        if deps.read_body is None or deps.project_physiology is None:
            return {}
        now = deps.now()
        last = _dt(state.get("physiology_at"))
        if last is not None and 0.0 <= (now - last).total_seconds() < deps.physiology_min_interval_sec:
            return {}
        inputs = _prev_inputs(state.get("last_inputs"))
        heat = (HeatInput(read_ok=bool(inputs.cabinet_read_ok), temp_c=inputs.cabinet_temp_c,
                          thermal_state=inputs.cabinet_thermal_state, observed_at=inputs.observed_at)
                if inputs is not None else HeatInput(read_ok=False))

        prices_out: dict = {}

        async def run() -> PhysiologyStateV1:
            body, read_warnings = await deps.read_body(now, heat)
            model = build_physiology_state(now, body, deps.body_config, warnings=read_warnings)
            if deps.price_body is not None:
                try:
                    model, carry = deps.price_body(model, body, state.get("physiology_prices"), now)
                    prices_out["carry"] = carry
                except Exception:  # noqa: BLE001 - a price bug must not cost the Body readings
                    logger.warning("physiology_prices_failed", exc_info=True)
                    model = model.model_copy(update={"warnings": list(model.warnings) + ["prices_failed"]})
            if deps.read_needs is not None:
                try:
                    model = model.model_copy(update={"needs": await deps.read_needs(now, model)})
                except Exception:  # noqa: BLE001 - a needs bug must not cost the Body readings
                    logger.warning("physiology_needs_failed", exc_info=True)
                    model = model.model_copy(update={"warnings": list(model.warnings) + ["needs_failed"]})
            await deps.project_physiology(model)
            return model

        warnings = list(state.get("warnings") or [])
        try:
            model = await asyncio.wait_for(run(), timeout=deps.physiology_timeout_sec)
        # A failure also stamps physiology_at: a broken read is retried at the next tick, not on
        # every chat-turn step in between (each could wait the full timeout).
        except asyncio.TimeoutError:
            logger.warning("physiology_node_timeout sec=%s", deps.physiology_timeout_sec)
            return {"physiology_at": now.isoformat(),
                    "physiology": {"error": f"timeout after {deps.physiology_timeout_sec:.0f} s"},
                    "warnings": warnings + ["physiology_failed"]}
        except Exception as exc:  # noqa: BLE001 - the body must never break regulation
            logger.warning("physiology_node_failed", exc_info=True)
            return {"physiology_at": now.isoformat(),
                    "physiology": {"error": f"{type(exc).__name__}: {str(exc)[:300]}"},
                    "warnings": warnings + ["physiology_failed"]}
        missing = [f"{c.constraint}:{c.no_reading}" for c in model.constraints if c.no_reading]
        out = {"physiology_at": now.isoformat(),
               "physiology": {"tick_id": model.tick_id, "constraints": len(model.constraints),
                              "no_reading": missing, "error": None,
                              "need_drive": None if model.needs is None else model.needs.drive,
                              "strain": None if model.strain is None else model.strain.value,
                              "strain_constraint": None if model.strain is None else model.strain.constraint}}
        if "carry" in prices_out:
            out["physiology_prices"] = prices_out["carry"]
        if deps.record_binding is not None:
            step_warnings: list[str] = []
            out["binding_episodes"] = await _binding_step(deps, model, state, now, step_warnings)
            if step_warnings:
                out["warnings"] = warnings + step_warnings
        return out

    async def immune(state: TemporalSelfGraphState) -> dict:
        if deps.read_immune_series is None:
            return {}
        regulation = dict(state.get("regulation") or {})
        prev = dict(state.get("immune") or {})
        level = (regulation.get("arousal") or {}).get("arousal_level")
        if level != "idle":
            # Visible in /health: with arousal disabled or unknown the sweep never runs.
            skipped = f"arousal {level}"
            return {} if prev.get("skipped") == skipped else {"immune": {**prev, "skipped": skipped}}
        now = deps.now()
        last = _dt(prev.get("last_run_at"))
        if last is not None and 0.0 <= (now - last).total_seconds() < deps.immune_interval_sec:
            return {} if not prev.get("skipped") else {"immune": {**prev, "skipped": None}}

        async def run() -> tuple[list, dict]:
            series, semantics = await deps.read_immune_series(now)
            result = immune_sweep(series, semantics, config=deps.immune_config)
            answered = [v for v in result.verdicts if any(c in ("flagged", "clear") or str(c).startswith("clear:")
                                                          for c in v.checks.values())]
            coverage = {"judged": len(answered),
                        "rest_unjudged": sum(1 for v in answered if "cannot_judge:no rest_range" in v.checks.values()),
                        "skipped": sum(1 for v in result.verdicts if v.skipped is not None)}
            return result.findings, coverage

        new_warnings: list[str] = []
        # A failed or timed-out sweep still stamps last_run_at: a broken read must not re-run a
        # 24 h scan every 120 s step. The open count keeps its last known value.
        summary: dict = {"last_run_at": now.isoformat(), "open": int(prev.get("open") or 0),
                         "findings": list(prev.get("findings") or []), "coverage": prev.get("coverage"),
                         "error": None, "skipped": None}
        try:
            findings, coverage = await asyncio.wait_for(run(), timeout=deps.immune_timeout_sec)
        except asyncio.TimeoutError:
            logger.warning("temporal_self_immune_timeout sec=%s", deps.immune_timeout_sec)
            summary["error"] = f"timeout after {deps.immune_timeout_sec:.0f} s"
            findings = None
        except Exception as exc:  # noqa: BLE001 - the sweep must never break regulation
            logger.warning("temporal_self_immune_failed", exc_info=True)
            summary["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            findings = None
        if findings is None:
            new_warnings.append("immune_failed")
        else:
            summary.update(open=len(findings), coverage=coverage,
                           findings=[f"{f.metric_id}:{f.kind}" for f in findings][:IMMUNE_TRACE_CAP])
            logger.info("temporal_self_immune_sweep coverage=%s open=%s findings=%s", coverage, len(findings),
                        ",".join(summary["findings"]))
            if findings and deps.record_immune is not None:
                try:
                    ok = await deps.record_immune(findings, state.get("day_id") or "", now)
                except Exception:  # noqa: BLE001
                    logger.warning("temporal_self_immune_record_failed", exc_info=True)
                    ok = False
                if not ok:
                    # The count still reflects what the sweep saw; the day block shows only rows.
                    new_warnings.append("immune_write_failed")
        out: dict = {"immune": summary, "warnings": list(state.get("warnings") or []) + new_warnings}
        if not regulation:
            return out
        # Re-project so /regulation/state carries the count and any immune warning this step.
        try:
            model = RegulationStateV1.model_validate(regulation)
            model = model.model_copy(update={"immune_findings_open": summary["open"],
                                             "warnings": list(model.warnings) + new_warnings})
        except Exception:  # noqa: BLE001
            logger.warning("temporal_self_immune_state_invalid", exc_info=True)
            return out
        try:
            await deps.project(model)
        except Exception:  # noqa: BLE001 - Redis down: the checkpoint still carries the count
            logger.warning("regulation_project_failed after immune sweep", exc_info=True)
        out["regulation"] = model.model_dump(mode="json")
        return out

    async def self_monitor(state: TemporalSelfGraphState) -> dict:
        out = await _self_monitor(state)
        # After the rows are written, a failed evaluation included: the live self-state is built from them.
        if out and deps.refresh_operational is not None:
            try:
                deps.refresh_operational("self_monitor")
            except Exception:  # noqa: BLE001 - never worth a failed step; the snapshot shows its age
                logger.warning("operational_self_refresh_failed", exc_info=True)
        return out

    async def _self_monitor(state: TemporalSelfGraphState) -> dict:
        if deps.collect_self_monitor is None:
            return {}
        now = deps.now()
        last = _dt(state.get("self_monitor_at"))
        if last is not None and 0.0 <= (now - last).total_seconds() < deps.self_monitor_interval_sec:
            return {}
        prev = dict(state.get("self_monitor") or {})
        carry = prev.get("carry") if isinstance(prev.get("carry"), dict) else {}
        day_id = state.get("day_id") or ""

        async def run() -> tuple[dict, dict, list[str]]:
            candidate = await deps.collect_self_monitor(now)
            ev = self_monitor_evaluate(candidate, carry, now=now)
            new_carry, problems = ev.carry, []
            if deps.publish_self_monitor is not None:
                try:
                    await deps.publish_self_monitor(ev.state)
                except Exception:  # noqa: BLE001 - readers see absent -> unknown, by design
                    logger.warning("self_monitor_publish_failed", exc_info=True)
                    problems.append("self_monitor_publish_failed")
            if deps.record_self_monitor_history is not None:
                try:
                    await deps.record_self_monitor_history(ev.state)
                except Exception:  # noqa: BLE001 - history is best-effort; Redis carries the state
                    logger.warning("self_monitor_history_write_failed", exc_info=True)
                    problems.append("self_monitor_history_write_failed")
            written = 0
            if ev.changes:
                rows = [faculty_event_row(c, day_id=day_id, now=now) for c in ev.changes]
                ok = False
                if deps.record_faculty_events is not None:
                    try:
                        ok = await deps.record_faculty_events(rows)
                    except Exception:  # noqa: BLE001
                        logger.warning("self_monitor_event_write_failed", exc_info=True)
                if ok:
                    new_carry = mark_recorded(new_carry, ev.changes, now=now)
                    written = len(rows)
                else:
                    problems.append("self_monitor_event_write_failed")
            for c in ev.changes:
                if not c.keepalive:
                    logger.info("faculty_status_changed faculty=%s from=%s to=%s dropped=%s recorded=%s",
                                c.faculty, c.from_status, c.to_status, c.dropped, bool(written))
            out = {**self_monitor_summary(ev.state), "changes": sum(1 for c in ev.changes if not c.keepalive),
                   "keepalives": sum(1 for c in ev.changes if c.keepalive), "rows_written": written,
                   "error": None}
            return new_carry, out, problems

        warnings = list(state.get("warnings") or [])
        # A failed or timed-out evaluation still stamps self_monitor_at: a broken read is retried
        # next interval, not on every 120 s step. The carry stays as it was (no hysteresis step).
        try:
            new_carry, out, problems = await asyncio.wait_for(run(), timeout=deps.self_monitor_timeout_sec)
        except asyncio.TimeoutError:
            logger.warning("self_monitor_node_timeout sec=%s", deps.self_monitor_timeout_sec)
            return {"self_monitor_at": now.isoformat(),
                    "self_monitor": {"carry": carry, "summary": {
                        "error": f"timeout after {deps.self_monitor_timeout_sec:.0f} s", "at": now.isoformat()}},
                    "warnings": warnings + ["self_monitor_failed"]}
        except Exception as exc:  # noqa: BLE001 - the organ must never break regulation
            logger.warning("self_monitor_node_failed", exc_info=True)
            return {"self_monitor_at": now.isoformat(),
                    "self_monitor": {"carry": carry, "summary": {
                        "error": f"{type(exc).__name__}: {str(exc)[:300]}", "at": now.isoformat()}},
                    "warnings": warnings + ["self_monitor_failed"]}
        return {"self_monitor_at": now.isoformat(), "self_monitor": {"carry": new_carry, "summary": out},
                "warnings": warnings + problems}

    async def feeling(state: TemporalSelfGraphState) -> dict:
        if deps.read_feeling_inputs is None:
            return {}
        now = deps.now()
        tz = ZoneInfo(deps.feeling_tz_name)
        today_str = feeling_local_day(now, tz).isoformat()
        prev_news = deserialize_news_state(state.get("feeling_news"))
        prev_fail_carry = state.get("feeling_arousal_failures")
        prev_failures = (
            int(prev_fail_carry.get("count") or 0)
            if isinstance(prev_fail_carry, dict) and prev_fail_carry.get("day") == today_str
            else None
        )
        warnings = list(state.get("warnings") or [])
        t_start = time.monotonic()
        # Held outside run() so the timeout/exception returns can still report store problems and
        # whether today's rollup write committed (Orion PR #5639 r3 Q2). None = no rollup recorder.
        problems: list[str] = []
        rollup: dict[str, Optional[bool]] = {
            "written": None if deps.record_feeling_rollup is None else False,
            "attempted": False,
        }

        def _failed_store_warnings() -> list[str]:
            # The tick's delta is lost either way; the name says whether the upsert ever started.
            store = list(problems)
            if rollup["written"] is False and "feeling_rollup_write_failed" not in store:
                store.append(
                    "feeling_rollup_write_failed" if rollup["attempted"] else "feeling_rollup_write_not_attempted"
                )
            return store

        async def _mark_rollup_lane_failed(error_class: str) -> None:
            if deps.record_feeling_rollup_lane_failed is None:
                return
            try:
                await deps.record_feeling_rollup_lane_failed(today_str, error_class)
            except Exception:  # noqa: BLE001 - the marker must never break feeling/regulate
                logger.warning("feeling_rollup_lane_marker_failed", exc_info=True)
                problems.append("feeling_rollup_lane_marker_failed")

        async def run() -> tuple[
            FeelingFrameV1,
            Optional[FeelingNewsState],
            Optional[int],
            Optional[FeelingTransitionV1],
            Optional[int],
            list[str],
        ]:
            news_state = prev_news
            failures_base = prev_failures
            seed_failed = False
            if news_state is None:
                seeded_txs: Optional[list[FeelingTransitionV1]] = []
                if deps.load_feeling_seed is not None:
                    seeded_txs = await deps.load_feeling_seed(now)
                if seeded_txs is None:
                    # Cold-restart seed query failed: fail closed on transitions & checkpoint carry so
                    # the next tick retries seeding without duplicating onset or resetting daily counts.
                    seed_failed = True
                    problems.append("feeling_seed_read_failed")
                else:
                    news_state = (
                        seed_feeling_news_state(seeded_txs, tz, config=deps.feeling_news_config)
                        if seeded_txs
                        else FeelingNewsState()
                    )
                    if failures_base is None:
                        today_counts = [
                            int(tx.arousal_read_failures_today)
                            for tx in seeded_txs
                            if tx.arousal_read_failures_today is not None
                            and feeling_local_day(tx.at, tz).isoformat() == today_str
                        ]
                        failures_base = max(today_counts, default=0)

            # On cold restart (no today failure counter in checkpoint), also seed failures_base from
            # feeling_daily_rollup so a zero-transition day with prior arousal failures stays accurate.
            if prev_failures is None and deps.load_feeling_rollup is not None:
                try:
                    seeded_rollup = await deps.load_feeling_rollup(today_str)
                except Exception:  # noqa: BLE001 - rollup read error must never abort feeling
                    logger.warning("feeling_rollup_load_failed day_id=%s", today_str, exc_info=True)
                    seeded_rollup = None
                if seeded_rollup is None:
                    problems.append("feeling_rollup_read_failed")
                elif failures_base is not None:
                    failures_base = max(failures_base, seeded_rollup.arousal_read_failures_today)
                elif not seed_failed:
                    failures_base = seeded_rollup.arousal_read_failures_today

            bundle = await deps.read_feeling_inputs(now)
            failures_today: Optional[int] = (
                None
                if seed_failed
                else (failures_base if failures_base is not None else 0) + (1 if bundle.arousal_read_failed else 0)
            )
            # Arousal freshness is judged exclusively by canonical arousal_read/arousal_view before
            # reaching here (non-known views arrive as level="unknown"); math.inf disables any
            # duplicate age gate inside extract_embodied_evidence.
            frame = reduce_feeling_frame(
                now,
                need_history=bundle.need_history,
                relief_rules=bundle.relief_rules,
                act_outcomes=bundle.act_outcomes,
                turn_changes=bundle.turn_changes,
                arousal=bundle.arousal,
                arousal_read_failures_today=failures_today,
                body_constraints=bundle.body_constraints,
                faculty_changes=bundle.faculty_changes,
                include_learning=False,
                max_arousal_age_sec=math.inf,
            )
            if bundle.warnings:
                merged_warnings = list(dict.fromkeys([*frame.warnings, *bundle.warnings]))
                frame = frame.model_copy(update={"warnings": merged_warnings})

            async def _project(f: FeelingFrameV1) -> None:
                if deps.project_feeling is None:
                    return
                try:
                    await deps.project_feeling(f)
                except Exception:  # noqa: BLE001 - Redis down must not lose transition persistence
                    logger.warning("feeling_project_failed", exc_info=True)
                    problems.append("feeling_project_failed")

            async def _record_rollup(
                f: FeelingFrameV1,
                *,
                delta_gap: int = 0,
                delta_cap: int = 0,
                emitted: bool = False,
            ) -> Optional[int]:
                if deps.record_feeling_rollup is None:
                    return None
                tick_delta = advance_daily_rollup(
                    empty_daily_rollup(today_str),
                    f,
                    delta_gap=delta_gap,
                    delta_cap=delta_cap,
                    emitted_transition=emitted,
                    arousal_read_failed=bundle.arousal_read_failed,
                    elapsed_ms=round((time.monotonic() - t_start) * 1000.0, 1),
                    now=now,
                )
                ticks_today_val: Optional[int] = None
                rollup["attempted"] = True
                write_error_class = "rollup_write_failed"
                try:
                    ticks_today_val = await deps.record_feeling_rollup(tick_delta)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("feeling_rollup_record_failed", exc_info=True)
                    write_error_class = type(exc).__name__
                if ticks_today_val is None:
                    problems.append("feeling_rollup_write_failed")
                    await _mark_rollup_lane_failed(write_error_class)
                else:
                    rollup["written"] = True
                return ticks_today_val

            if seed_failed or news_state is None:
                await _project(frame)
                ticks_today_val = await _record_rollup(frame)
                return frame, None, None, None, ticks_today_val, problems

            news_before = news_state
            next_news, tx = feeling_news(news_before, frame, tz, config=deps.feeling_news_config)
            if tx is not None and prev_news is not None and deps.load_feeling_seed is not None:
                # Commit-window crash guard (Orion PR #5635 r1 Q6): if a prior tick succeeded in
                # INSERTing into temporal_self_event and crashed before LangGraph committed the
                # checkpoint, Postgres is ahead of prev_news. Reconcile right before writing
                # (<=8/day; zero extra queries on non-emitting ticks) so we never write a semantic double.
                db_txs = await deps.load_feeling_seed(now)
                if db_txs is None:
                    problems.append("feeling_reconcile_read_failed")
                    await _project(frame)
                    ticks_today_val = await _record_rollup(frame)
                    return frame, news_state, failures_today, None, ticks_today_val, problems
                latest_db_at = max((feeling_utc(t.at) for t in db_txs), default=None)
                ckpt_last_at = news_state.last_event_at
                if latest_db_at is not None and (ckpt_last_at is None or latest_db_at > ckpt_last_at):
                    news_state = seed_feeling_news_state(db_txs, tz, config=deps.feeling_news_config)
                    db_today_failures = [
                        int(t.arousal_read_failures_today)
                        for t in db_txs
                        if t.arousal_read_failures_today is not None
                        and feeling_local_day(t.at, tz).isoformat() == today_str
                    ]
                    if db_today_failures and failures_today is not None:
                        failures_today = max(failures_today, max(db_today_failures))
                        if frame.arousal_read_failures_today != failures_today:
                            frame = frame.model_copy(update={"arousal_read_failures_today": failures_today})
                    news_before = news_state
                    next_news, tx = feeling_news(news_before, frame, tz, config=deps.feeling_news_config)
                    logger.info(
                        "feeling_checkpoint_reconciled_from_db latest_db_at=%s reevaluated_tx=%s",
                        latest_db_at.isoformat(), tx.kind if tx is not None else None,
                    )
            # Project once AFTER any commit-window reconcile so Redis / GET /feeling/state immediately
            # carries the merged arousal_read_failures_today count on reconciled ticks (Orion PR #5635 r2 Q4).
            await _project(frame)
            emitted_tx: Optional[FeelingTransitionV1] = None
            if tx is not None:
                ok = True
                if deps.record_feeling_transition is not None:
                    try:
                        ok = await deps.record_feeling_transition(tx)
                    except Exception:  # noqa: BLE001
                        logger.warning("feeling_transition_record_failed", exc_info=True)
                        ok = False
                if ok:
                    emitted_tx = tx
                    logger.info(
                        "feeling_transition kind=%s valence=%s activation=%s mixed=%s events_today=%s "
                        "arousal_age_sec=%s arousal_read_failures_today=%s",
                        tx.kind, tx.valence, tx.activation, tx.mixed, tx.events_today,
                        tx.arousal_age_sec, tx.arousal_read_failures_today,
                    )
                else:
                    # Leave feeling_news unadvanced on write failure so the next tick retries.
                    next_news = news_state
                    problems.append("feeling_transition_write_failed")
            delta_gap = max(0, next_news.suppressed_by_gap - news_before.suppressed_by_gap)
            delta_cap = max(0, next_news.suppressed_by_cap - news_before.suppressed_by_cap)
            ticks_today_val = await _record_rollup(
                frame,
                delta_gap=delta_gap,
                delta_cap=delta_cap,
                emitted=emitted_tx is not None,
            )
            return frame, next_news, failures_today, emitted_tx, ticks_today_val, problems

        try:
            frame, next_news, failures_today, emitted_tx, ticks_today_val, problems = await asyncio.wait_for(
                run(), timeout=deps.feeling_timeout_sec
            )
        except asyncio.TimeoutError:
            elapsed_ms = round((time.monotonic() - t_start) * 1000.0, 1)
            logger.warning("feeling_node_timeout sec=%s elapsed_ms=%s", deps.feeling_timeout_sec, elapsed_ms)
            # A timeout cancels an in-flight upsert, so rollup_written=False means "not confirmed":
            # the tick's delta is lost unless the commit finished just before the cancel.
            store = _failed_store_warnings()
            if rollup["written"] is False and rollup["attempted"]:
                await _mark_rollup_lane_failed("TimeoutError")
            return {
                "feeling": {
                    "error": f"timeout after {deps.feeling_timeout_sec:.0f} s",
                    "elapsed_ms": elapsed_ms,
                    "store_warnings": store,
                    "rollup_written": rollup["written"],
                },
                "warnings": warnings + ["feeling_failed"] + store,
            }
        except Exception as exc:  # noqa: BLE001 - shadow Feeling must never break regulation or chronicle
            elapsed_ms = round((time.monotonic() - t_start) * 1000.0, 1)
            logger.warning("feeling_node_failed elapsed_ms=%s", elapsed_ms, exc_info=True)
            store = _failed_store_warnings()
            if rollup["written"] is False and rollup["attempted"]:
                await _mark_rollup_lane_failed(type(exc).__name__)
            return {
                "feeling": {
                    "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                    "elapsed_ms": elapsed_ms,
                    "store_warnings": store,
                    "rollup_written": rollup["written"],
                },
                "warnings": warnings + ["feeling_failed"] + store,
            }

        elapsed_ms = round((time.monotonic() - t_start) * 1000.0, 1)
        r = frame.readout
        summary = {
            "tick_id": frame.tick_id,
            "status": r.status,
            "valence": r.valence,
            "activation": r.activation,
            "mixed": r.mixed,
            "coverage": r.coverage,
            "arousal_age_sec": frame.arousal_age_sec,
            "arousal_read_failures_today": frame.arousal_read_failures_today,
            "transition_kind": emitted_tx.kind if emitted_tx is not None else None,
            "events_today": next_news.events_today if next_news is not None else None,
            "ticks_today": ticks_today_val,
            "elapsed_ms": elapsed_ms,
            "error": None,
            # Store-side problems (rollup read/write, Redis projection), kept apart from the
            # appraisal's own frame.warnings so /health can tell them apart (Orion PR #5639 r2 Q4).
            "store_warnings": list(problems),
            "rollup_written": rollup["written"],
        }
        out: dict[str, Any] = {"feeling": summary}
        if next_news is not None:
            out["feeling_news"] = serialize_news_state(next_news)
        if failures_today is not None:
            out["feeling_arousal_failures"] = {"day": today_str, "count": failures_today}
        if problems:
            out["warnings"] = warnings + problems
        return out

    async def chronicle(state: TemporalSelfGraphState) -> dict:
        if deps.copy_rest_transitions is not None:
            await deps.copy_rest_transitions()
        if deps.sync_feeling_noticed is not None:
            await deps.sync_feeling_noticed(deps.now())
        if deps.chronicle is None:
            return {"chronicle": None}
        try:
            summary = await asyncio.wait_for(deps.chronicle(), timeout=deps.chronicle_timeout_sec)
        except asyncio.TimeoutError:
            logger.warning("temporal_self_chronicle_node_timeout sec=%s", deps.chronicle_timeout_sec)
            summary = {"error": f"timeout after {deps.chronicle_timeout_sec:.0f} s"}
        except Exception as exc:  # noqa: BLE001 - the chronology must never break regulation
            logger.warning("temporal_self_chronicle_node_failed", exc_info=True)
            summary = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        warnings = list(state.get("warnings") or [])
        if summary.get("error"):
            warnings.append("chronicle_failed")
        return {"chronicle": summary, "warnings": warnings}

    async def done(state: TemporalSelfGraphState) -> dict:
        return {}

    g = StateGraph(TemporalSelfGraphState)
    for name, fn in (("ingest", ingest), ("regulate", regulate), ("physiology", physiology), ("immune", immune),
                     ("self_monitor", self_monitor), ("feeling", feeling),
                     ("chronicle", chronicle), ("done", done)):
        g.add_node(name, fn)
    g.add_edge(START, "ingest")
    g.add_edge("ingest", "regulate")
    g.add_edge("regulate", "physiology")
    g.add_edge("physiology", "immune")
    g.add_edge("immune", "self_monitor")
    g.add_edge("self_monitor", "feeling")
    g.add_edge("feeling", "chronicle")
    g.add_edge("chronicle", "done")
    g.add_edge("done", END)
    return g.compile(checkpointer=checkpointer)

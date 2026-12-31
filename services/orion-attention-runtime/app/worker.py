from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from orion.attention.field_attention.builder import build_attention_frame
from orion.attention.field_attention.candidate_precision_weighted import (
    NODE_TARGET_PREDICTION_ERROR_EWMA_ALPHA,
    NODE_TARGET_PREDICTION_ERROR_MIN_VARIANCE,
)
from orion.attention.field_attention.goal_verdict import (
    EPISODE_GAP,
    GOAL_VERDICT_RULE,
    STALE_HOLD_MAX,
    effective_discount,
)
from orion.attention.field_attention.goal_provenance import (
    qualified_node_targets,
    DominanceStreak,
    top_node_substrate_target,
    update_dominance_streak,
)
from orion.attention.field_attention.policy import load_attention_policy
from orion.attention.pe_history_cache import NodePeHistoryCache
from orion.attention.field_attention.selectors import PREDICTION_ERROR_NATIVE_TARGETS
from orion.schemas.field_attention_frame import FieldAttentionFrameV1
from orion.schemas.field_state import FieldStateV1
from orion.schemas.field_goal import FieldGoalProvenanceV1

from app.health_monitor import HealthMonitor
from app.settings import get_settings
from app.store import AttentionRuntimeStore

logger = logging.getLogger("orion.attention.runtime")

_VISION_ORGAN_NODE = "node:substrate.vision_organ"


def _camera_absent_reason(field: FieldStateV1) -> str | None:
    """The field carries the vision organ's `vision_frame_staleness` (1.0 = no
    camera delivering; key dropped = unmeasured); the rule itself is the one
    shared with the broadcast (`perception_absent_reason`). Embedding-only
    staleness is not visible here. Perception still cannot win on it: its
    candidate magnitude comes from the prediction-error history, which never
    records a missing tick. (Since 2026-11-10 the field also drops perception's
    `prediction_error` key while input is missing, instead of holding 0.0.)"""
    from orion.attention.world_first import perception_absent_reason

    vec = field.node_vectors.get(_VISION_ORGAN_NODE) or {}
    return perception_absent_reason(
        vision_frame_staleness=vec.get("vision_frame_staleness"),
        vision_measured="vision_frame_staleness" in vec,
    )


class AttentionRuntimeWorker:
    def __init__(self) -> None:
        self._settings = get_settings()
        self._store = AttentionRuntimeStore(self._settings.postgres_uri)
        self._policy = load_attention_policy(Path(self._settings.attention_policy_path))
        self._health_monitor = HealthMonitor(self._store, self._settings)
        self._stop = asyncio.Event()
        # Field-native goal-provenance producer (SSP sec6 Objective 3) -- see
        # docs/superpowers/specs/2026-07-30-goal-provenance-and-decision-lattice-
        # observability-design.md. Persisted (2026-07-31 fix): lazy-loaded from
        # `substrate_goal_provenance_streak` on the first real tick (see
        # `_maybe_build_goal`) rather than always starting cold -- a restart no
        # longer truncates a genuinely-long streak back to zero. See
        # `AttentionRuntimeStore.load_node_dominance_streak`'s docstring for why
        # this stopped being an acceptable in-memory-only gap.
        self._node_streak: DominanceStreak | None = None
        # The field tick the last saved frame was built from (#2534 decision 2).
        self._last_field: FieldStateV1 | None = None
        # World-first attention (spec 2026-10-07 section A): this process has
        # no magnitudes of its own, so it keeps a 7-day window of the
        # substrate's stored prediction-error readings.
        self._pe_history = NodePeHistoryCache()
        self._world_reading_link_events_cache: list[tuple[datetime, str, str]] | None = None
        self._world_reading_link_events_cache_at: datetime | None = None
        self._bus = None
        self._poll_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        s = self._settings
        if s.enable_goal_provenance_producer and s.orion_bus_enabled:
            from orion.core.bus.async_service import OrionBusAsync

            self._bus = OrionBusAsync(url=s.orion_bus_url)
            await self._bus.connect()
        self._poll_task = asyncio.create_task(self._poll_loop(), name="attention-runtime-poll")
        asyncio.create_task(self._prune_loop(), name="attention-runtime-prune")
        asyncio.create_task(self._health_loop(), name="attention-runtime-health")

    async def stop(self) -> None:
        self._stop.set()
        # Await the poll loop (the only loop that can be mid-publish) before
        # closing the bus -- otherwise a goal-provenance publish in flight when
        # stop() runs can have its connection torn down mid-call, which
        # publish_with_reconnect would silently paper over by reconnecting
        # right after an intentional close. The loop's own stop_event wait has
        # a <=1.2s timeout, so this bounds cleanly.
        if self._poll_task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._poll_task
        if self._bus is not None:
            await self._bus.close()

    async def _poll_loop(self) -> None:
        while not self._stop.is_set():
            try:
                goal = await asyncio.to_thread(self._tick)
                if goal is not None:
                    await self._publish_goal(goal)
            except Exception:
                logger.exception("attention_runtime_tick_failed")
            try:
                await asyncio.wait_for(
                    self._stop.wait(),
                    timeout=float(self._settings.attention_poll_interval_sec),
                )
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def _prune_tick(self) -> None:
        retention = float(self._settings.attention_frame_retention_hours)
        if retention <= 0:
            return
        deleted = self._store.prune_attention_frames(retention_hours=retention)
        if deleted:
            logger.info(
                "attention_frames_pruned deleted=%d retention_hours=%.1f", deleted, retention
            )

    async def _prune_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._prune_tick)
            except Exception:
                logger.exception("attention_frame_prune_failed")
            try:
                await asyncio.wait_for(
                    self._stop.wait(),
                    timeout=float(self._settings.attention_frame_prune_interval_sec),
                )
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _health_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._health_monitor.run_tick)
            except Exception:
                logger.exception("attention_runtime_health_check_failed")
            try:
                await asyncio.wait_for(
                    self._stop.wait(),
                    timeout=float(self._settings.health_check_interval_sec),
                )
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def _previous_field_for(self, previous: FieldAttentionFrameV1 | None) -> FieldStateV1 | None:
        """The field tick `previous` was built from: the one this worker saw last
        tick (normal case, no query), else one primary-key read (after a
        restart). Best effort: None keeps the plain proxy diff for this tick."""
        if previous is None:
            return None
        cached = self._last_field
        if cached is not None and cached.tick_id == previous.source_field_tick_id:
            return cached
        try:
            return self._store.load_field_for_tick(previous.source_field_tick_id)
        except Exception:
            logger.warning("attention_previous_field_load_failed", exc_info=True)
            return None

    def _tick(self) -> FieldGoalProvenanceV1 | None:
        if not self._settings.enable_attention_runtime:
            return None

        field = self._store.load_latest_field()
        if field is None:
            return None

        if self._store.load_attention_frame_for_field_tick(field.tick_id) is not None:
            return None

        previous = self._store.load_latest_attention_frame()
        previous_field = self._previous_field_for(previous)
        # Candidate A (precision-weighted salience): real, persisted,
        # incrementally-updated EWMA baseline per qualified target, advanced by
        # whatever real new substrate_reduction_receipts rows landed since the
        # last tick (2026-07-30 fix -- see candidate_precision_weighted.py's
        # module docstring and orion/sentience_striving_program/README.md §12
        # for the live incident this replaces: the old per-tick raw-window
        # recompute let a target with as few as 2 real samples surviving the
        # ~30-minute retention window win a fully-confident-looking
        # salience_score=1.0). `observation_count` on the returned baseline is
        # a real cumulative count, immune to that retention pruner.
        baselines = {
            node_id: self._store.advance_node_prediction_error_baseline(
                target_id=node_id,
                reducer_key=reducer_key,
                alpha=NODE_TARGET_PREDICTION_ERROR_EWMA_ALPHA,
                min_variance=NODE_TARGET_PREDICTION_ERROR_MIN_VARIANCE,
                fetch_limit=self._settings.prediction_error_history_limit,
            )
            for node_id, reducer_key in PREDICTION_ERROR_NATIVE_TARGETS.items()
        }
        now = datetime.now(timezone.utc)
        candidates = (
            self._world_first_candidates(field, now)
            if self._settings.attention_world_first_enabled
            else None
        )
        frame = build_attention_frame(
            field=field,
            policy=self._policy,
            prediction_error_baselines=baselines,
            previous_frame=previous,
            previous_field=previous_field,
            now=now,
            world_first_candidates=candidates,
        )
        goal = self._maybe_build_goal(frame)
        self._last_field = field
        winner = frame.dominant_targets[0] if frame.dominant_targets else None
        if candidates is not None:
            self._note_world_play_winner(winner.target_id if winner is not None else None, now)
        logger.info(
            "attention_frame_saved frame_id=%s tick_id=%s salience=%.3f world_first=%s "
            "winner=%s",
            frame.frame_id,
            field.tick_id,
            frame.overall_salience,
            candidates is not None,
            winner.target_id if winner is not None else "none",
        )
        return goal

    def _world_first_candidates(self, field: FieldStateV1, now: datetime) -> list:
        """Every source's bid this tick, each scored against its own 7 days.

        Never raises: a source that cannot be read becomes an ABSENT
        candidate (silence is not calm), never a calm one and never a
        fallback to the old ranking.
        """
        from orion.attention.world_first import (
            CHAT_RATE_WINDOW,
            PERCEPTION_NODE_ID,
            PREDICTION_ERROR_NODE_PREFIXES,
            READING_RATE_WINDOW,
            SUBSTRATE_NODE_PREFIX,
            chat_candidate,
            node_candidate,
            node_prediction_error_continuous,
            reading_candidate,
        )
        from orion.substrate.prediction_error_magnitude import WINDOW_7D

        magnitudes: dict = {}
        history_error: str | None = None
        try:
            self._pe_history.refresh(self._store.fetch_node_prediction_error_history, now=now)
            magnitudes = self._pe_history.magnitudes(now=now)
        except Exception as exc:  # noqa: BLE001
            history_error = f"prediction-error history unreadable ({type(exc).__name__})"
            logger.warning("attention_world_first_pe_history_failed err=%s", exc)

        from orion.schemas.attention_candidate import world_first_fenced
        from orion.substrate.prediction_error_freshness import node_signal_label

        node_ids = {
            k for k in (set(magnitudes) | {
                k for k in field.node_vectors if k.startswith(PREDICTION_ERROR_NODE_PREFIXES)
                and "prediction_error" in field.node_vectors[k]
            })
            # Recorded but not admitted (fence), unless admitted under a per-node
            # band floor (walkway camera: its own p99+ only).
            if not world_first_fenced(k)
        }
        sustain = bool(getattr(self._settings, "attention_sustained_body_enabled", True))
        candidates = []
        for node_id in sorted(node_ids):
            mag, observed_at, mid = magnitudes.get(node_id, (None, None, None))
            absent = history_error
            if node_id == PERCEPTION_NODE_ID and absent is None:
                absent = _camera_absent_reason(field)
            candidates.append(
                node_candidate(
                    node_id=node_id,
                    # An alarm keeps its own name (cabinet warming alarm, strain
                    # news, street event alarm): it competes, but it is not a
                    # prediction error (prediction_error_freshness.ALARM_NODE_IDS).
                    label=node_signal_label(
                        node_id, node_id.removeprefix(SUBSTRATE_NODE_PREFIX).removeprefix("node:")
                    ),
                    magnitude=mag,
                    observed_at=observed_at,
                    now=now,
                    absent_reason=absent,
                    rank_percentile=mid,
                    event_decay=bool(getattr(self._settings, "attention_event_decay_enabled", True)),
                    # A continuous body node competes only when its high has
                    # lasted, measured over its own readings (spec 2026-10-16).
                    # (copied only for the nodes the rule applies to)
                    pe_history=(
                        self._pe_history.history(node_id)
                        if sustain and history_error is None and node_prediction_error_continuous(node_id)
                        else None
                    ),
                    sustain=sustain,
                )
            )
        try:
            turns = self._store.fetch_chat_turn_times(now - WINDOW_7D - CHAT_RATE_WINDOW)
        except Exception as exc:  # noqa: BLE001
            logger.warning("attention_world_first_chat_read_failed err=%s", exc)
            turns = None
        candidates.append(chat_candidate(turns, now=now))
        if bool(getattr(self._settings, "attention_world_play_enabled", False)):
            candidates.append(self._world_play_candidate(now))
        if not bool(getattr(self._settings, "attention_world_reading_enabled", False)):
            return candidates

        cache_at = getattr(self, "_world_reading_link_events_cache_at", None)
        cached = getattr(self, "_world_reading_link_events_cache", None)
        if cache_at is not None and now - cache_at < timedelta(minutes=1):
            events = cached
        else:
            try:
                events = list(self._store.fetch_accepted_reading_link_events(
                    now - WINDOW_7D - READING_RATE_WINDOW
                ))
                self._world_reading_link_events_cache = events
                self._world_reading_link_events_cache_at = now
            except Exception as exc:  # noqa: BLE001 -- absent, not calm
                logger.warning("attention_world_first_reading_read_failed err=%s", exc)
                events = None
                self._world_reading_link_events_cache = None
                self._world_reading_link_events_cache_at = now
        candidates.append(reading_candidate(events, now=now))
        return candidates

    # world:play (game company patch 4): read at most every 30 s (this contest ticks every ~2 s).
    _WORLD_PLAY_CACHE_SEC = 30.0
    _WORLD_PLAY_LOG_TAG = "attention"

    def _world_play_candidate(self, now: datetime):
        from orion.attention.world_first import open_play_sitting, play_candidate

        cache_at = getattr(self, "_world_play_cache_at", None)
        cached = getattr(self, "_world_play_cache", None)
        if cache_at is not None and cached is not None and 0 <= (now - cache_at).total_seconds() < self._WORLD_PLAY_CACHE_SEC:
            sittings, watch, absent = cached
        else:
            try:
                sittings, watch, absent = self._store.fetch_play_inputs(now=now)
            except Exception as exc:  # noqa: BLE001 -- absent, not calm
                logger.warning("attention_world_first_play_read_failed err=%s", type(exc).__name__)
                sittings, watch, absent = None, None, f"retro_sitting unreadable ({type(exc).__name__})"
            self._world_play_cache, self._world_play_cache_at = (sittings, watch, absent), now
        # Hunger (2026-11-25): this contest's own clock of when attention last went to play, per sitting.
        hunger = bool(getattr(self._settings, "attention_world_play_hunger_enabled", True))
        clock = self._world_play_hunger_clock()
        sitting = open_play_sitting(sittings, now=now) if sittings else None
        cand = play_candidate(
            sittings, now=now, watch=watch, absent_reason=absent, hunger=hunger,
            last_won_at=clock.last_won_at(sitting.sitting_id if sitting is not None else None),
        )
        self._world_play_last_candidate = cand
        return cand

    def _world_play_hunger_clock(self):
        from orion.attention.world_first import PlayHungerClock

        clock = getattr(self, "_world_play_clock", None)
        if clock is None:
            clock = self._world_play_clock = PlayHungerClock()
        return clock

    def _note_world_play_winner(self, winner_source_id: str | None, now: datetime) -> None:
        """A play win resets that sitting's hunger in this contest. Never raises."""
        try:
            from orion.attention.world_first import play_sitting_id

            sid = play_sitting_id(getattr(self, "_world_play_last_candidate", None))
            if self._world_play_hunger_clock().note_winner(winner_source_id, sid, now=now):
                logger.debug("%s_world_play_won sitting=%s", self._WORLD_PLAY_LOG_TAG, sid)
        except Exception:  # noqa: BLE001 -- a hunger record must not cost the tick
            logger.debug("world_play_winner_note_failed", exc_info=True)

    def _maybe_build_goal(
        self, frame: FieldAttentionFrameV1
    ) -> FieldGoalProvenanceV1 | None:
        if not self._settings.enable_goal_provenance_producer or self._bus is None:
            self._store.save_attention_frame(frame)
            return None
        if self._node_streak is None:
            self._node_streak = self._store.load_node_dominance_streak()
        # With fewer than two qualified candidates no competition set can change
        # the answer, so the cross-service read is skipped (review finding).
        competing = (
            self._load_competition() if len(qualified_node_targets(frame)) >= 2 else None
        )
        winner = top_node_substrate_target(
            frame, competing=competing, current=self._node_streak.target_id
        )
        winner_id = winner.target_id if winner is not None else None
        next_streak, should_emit = update_dominance_streak(
            self._node_streak, winner_id, min_streak=self._settings.goal_provenance_min_streak
        )
        # Successful recording commits with its frame. Recorder failures are
        # isolated in the store so they cannot change goal selection/emission.
        if not self._store.save_attention_frame(
            frame, streak=next_streak,
            target_kind=winner.target_kind if winner else None,
            min_streak=self._settings.goal_provenance_min_streak,
        ):
            return None
        self._node_streak = next_streak

        if not should_emit or winner is None:
            return None
        goal = FieldGoalProvenanceV1(
            failure_discount=self._goal_failure_discount(winner.target_id, datetime.now(timezone.utc)),
            failure_discount_held_s=getattr(self, "_goal_discount_held_s", None),
            subject="attention",
            model_layer="field_attention",
            entity_id=winner.target_id,
            kind="memory.field_goals.proposed.v1",
            field_target_id=winner.target_id,
            target_kind=winner.target_kind,
            salience_score=winner.salience_score,
            source_field_tick_id=frame.source_field_tick_id,
            source_attention_frame_id=frame.frame_id,
            priority=winner.salience_score,
            provenance={"intake_channel": "internal.attention_runtime"},
        )
        # The bridge's receipt lives in this service's own log, deliberately
        # NOT on the schema: FieldGoalProvenanceV1 is extra="forbid" on three
        # consumers (substrate-runtime, world-pulse, spark-concept-induction),
        # and a producer-first deploy of two new fields dropped 186 goals live
        # on 2026-09-06 before the consumers could be rebuilt. The downstream
        # truth is the self-model's `voluntary_override_absent_reason`.
        logger.info(
            "field_goal_provenance_competition_read artifact_id=%s field_target_id=%s "
            "competition_read=%s competing=%s",
            goal.artifact_id,
            goal.field_target_id,
            (
                "unavailable" if competing is None
                else "in_competition" if winner.target_id in competing
                else "not_in_competition"
            ),
            ",".join(sorted(competing)) if competing else "",
        )
        return goal

    def _load_competition(self) -> set[str] | None:
        """The substrate competition's current open-loop node ids, or None.

        None on the kill switch, on a missing/stale projection, and on any
        read error -- the selector treats None as "unknown" and falls back to
        its pre-bridge top-1, so this read can never make the producer emit
        fewer goals than before. Logged, not raised: a goal tick must not die
        on a cross-service read.
        """
        if not self._settings.enable_goal_reads_competition:
            return None
        try:
            return self._store.load_competing_loop_refs(
                max_age_sec=self._settings.goal_competition_max_age_sec
            )
        except Exception as exc:  # noqa: BLE001 -- fail-open by contract
            logger.warning("goal_provenance_competition_read_failed err=%s", exc)
            return None

    async def _publish_envelope(
        self,
        *,
        kind: str,
        channel: str,
        payload: dict,
        log_label: str,
        failure_event: str,
    ) -> bool:
        """Publish goal provenance; a bus failure never escapes the tick loop."""
        if self._bus is None:
            return False
        try:
            from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
            from orion.core.bus.resilience import publish_with_reconnect

            env = BaseEnvelope(
                kind=kind,
                source=ServiceRef(
                    name=self._settings.service_name,
                    version=self._settings.service_version,
                    node=self._settings.node_name,
                ),
                correlation_id=uuid4(),
                payload=payload,
            )
            await publish_with_reconnect(self._bus, channel, env, log_label=log_label)
            return True
        except Exception:
            logger.exception(failure_event)
            return False

    # Act consequence bets Patch 2 (#3953): the failure discount per target is read from field_goal_episode at most
    # once a minute (one indexed query), never per announcement. A restart reads it again; no verdict row = none.
    _GOAL_DISCOUNT_REFRESH = timedelta(seconds=60)

    def _goal_failure_discount(self, target_id: str, now: datetime) -> float | None:
        """The target's failure discount (stored state, halved per 72 h without a verdict), or None. It is stamped on
        the announcement only; priority stays the field's measurement. Never raises.

        Side effect: ``self._goal_discount_held_s`` = seconds since the last good read when the returned value is a
        HELD one (the read is failing), else None; the producer stamps it on the goal as failure_discount_held_s, so a
        held discount is visible on the stored episode row, not only in this log (Orion r4 on #4106)."""
        self._goal_discount_held_s = None
        try:
            at = getattr(self, "_goal_discounts_at", None)
            if at is None or now - at >= self._GOAL_DISCOUNT_REFRESH:
                rows = self._store.load_goal_failure_discounts()
                self._goal_discounts_at = now
                if isinstance(rows, dict):
                    self._release_rule_reset_targets(rows, now)
                    self._goal_discounts = rows
                    self._goal_discounts_read_at = now
                    self._goal_discounts_stale = False
                else:
                    # The read failed (Orion's review of #4106, Q8). Hold the last good values and say so, so "could
                    # not read" never looks like "no failures yet". Held FROZEN at the last good read (round 3): a
                    # held value that kept halving could drift toward 0 and read as recovery nobody saw. Held at most
                    # one half-life (round 4): past that nothing is applied, so a dead store cannot pin a target.
                    self._goal_discounts_stale = True
                    held_at = getattr(self, "_goal_discounts_read_at", None)
                    if held_at is None:
                        logger.warning("goal_failure_discounts_unread: no read has succeeded since start; no discount "
                                       "is stamped on any target")
                    elif now - held_at > STALE_HOLD_MAX:
                        logger.warning("goal_failure_discounts_stale_expired held_from=%s age_s=%.0f: held longer "
                                       "than %.0f h, no discount is stamped until a read works", held_at.isoformat(),
                                       (now - held_at).total_seconds(), STALE_HOLD_MAX.total_seconds() / 3600)
                    else:
                        logger.warning("goal_failure_discounts_stale held_from=%s age_s=%.0f targets=%d: holding "
                                       "the last read", held_at.isoformat(), (now - held_at).total_seconds(),
                                       len(getattr(self, "_goal_discounts", {}) or {}))
            row = getattr(self, "_goal_discounts", {}).get(target_id)
            if not row:
                return None
            clock = now
            held_s = None
            if getattr(self, "_goal_discounts_stale", False):
                read_at = getattr(self, "_goal_discounts_read_at", None) or now
                if now - read_at > STALE_HOLD_MAX:
                    return None
                clock, held_s = read_at, round((now - read_at).total_seconds(), 1)
            discount = effective_discount(row[0], row[1], clock)
            if discount <= 0:
                return None
            self._goal_discount_held_s = held_s
            return round(discount, 4)
        except Exception:  # noqa: BLE001 -- a discount read must not cost the goal
            logger.debug("goal_failure_discount_failed", exc_info=True)
            return None

    def _release_rule_reset_targets(self, rows: dict, now: datetime) -> None:
        """Once, on the first good read after start (a GOAL_VERDICT_RULE bump ships with a rebuild, so it always lands
        on a fresh process): a target whose latest graded verdict is of an older rule, with no current-rule verdict and
        a discount still in force, had that discount released to 0 by the bump. That is on purpose (its evidence was
        graded under the old rule) and is logged, never silent (Orion r4 on #4106)."""
        if getattr(self, "_goal_rule_reset_checked", False):
            return
        old = self._store.load_goal_rule_reset_targets()
        if old is None:
            return  # retried on the next good read
        self._goal_rule_reset_checked = True
        for target, rule, stored, ended in old:
            if target not in rows and effective_discount(stored, ended, now) > 0:
                logger.warning("goal_failure_discount_rule_reset target=%s old_rule=%s rule=%s discount_was=%.3f: no "
                               "verdict under the current rule; the discount is released to 0", target, rule,
                               GOAL_VERDICT_RULE, effective_discount(stored, ended, now))

    def _goal_episode_started(self, goal: FieldGoalProvenanceV1) -> bool:
        """True when this published goal starts a new want: another target, or the 10-min gap passed (the sql-writer's
        fold rule). The first goal after a restart counts as a start."""
        prev = getattr(self, "_last_published_goal", None)
        self._last_published_goal = (goal.field_target_id, goal.ts)
        return prev is None or prev[0] != goal.field_target_id or goal.ts - prev[1] > EPISODE_GAP

    def _read_goal_now(self, goal: FieldGoalProvenanceV1) -> None:
        """Integration gate: read the now once per new goal episode and close it with its cites (app/goal_now.py),
        in the background so a slow durable-runs never delays the goal."""
        url = str(getattr(self._settings, "attention_durable_runs_url", "") or "").strip()
        if not url:
            return
        from app.goal_now import has_now_evidence, read_goal_now

        if not has_now_evidence(goal.field_target_id):
            # Nothing in the now is about this target yet (no act family, no evidence kinds): a read could only
            # close with no cites, which would read as "read, cited nothing" in the integration report.
            return

        tasks = getattr(self, "_goal_now_tasks", None)
        if tasks is None:
            tasks = self._goal_now_tasks = set()
        task = asyncio.create_task(asyncio.to_thread(
            read_goal_now, url, artifact_id=goal.artifact_id, target_id=goal.field_target_id))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def _publish_goal(self, goal: FieldGoalProvenanceV1) -> None:
        payload = goal.model_dump(mode="json")
        for key in ("failure_discount", "failure_discount_held_s"):
            if payload.get(key) is None:
                # An undiscounted goal stays byte-identical to before Patch 2 (consumer-first: readers are extra=forbid).
                payload.pop(key, None)
        published = await self._publish_envelope(
            kind=goal.kind,
            channel=self._settings.channel_goal_proposal,
            payload=payload,
            log_label="attention_runtime_goal_provenance",
            failure_event="field_goal_provenance_publish_failed",
        )
        if published:
            logger.info(
                "field_goal_provenance_published artifact_id=%s field_target_id=%s "
                "salience=%.3f streak=%d failure_discount=%s",
                goal.artifact_id,
                goal.field_target_id,
                goal.salience_score,
                self._node_streak.count,
                goal.failure_discount,
            )
            try:
                if self._goal_episode_started(goal):
                    self._read_goal_now(goal)
            except Exception:  # noqa: BLE001 -- the now read is a side read; the goal is already out
                logger.debug("goal_now_schedule_failed", exc_info=True)

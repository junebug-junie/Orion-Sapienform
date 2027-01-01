from __future__ import annotations

import asyncio
import logging
import random
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.bus_service_chassis import ChassisConfig, HeartbeatOnly, Hunter
from orion.core.bus.rpc_health_publish import RpcHealthPublisher
from orion.schemas.chat_history import CHAT_HISTORY_TURN_KIND
from orion.schemas.claude_limit import CLAUDE_LIMIT_KIND
from orion.schemas.exploration import ExplorationPickAnswerV1, ExplorationPickRequestV1
from orion.schemas.exploration_commission import REPORTS_MAX, CommissionReceiptV1, CommissionReportsV1, CommissionRequestV1
from orion.schemas.durable_run import (
    DURABLE_RUN_RECEIPT_KIND,
    DURABLE_RUN_REQUEST_KIND,
    DURABLE_RUN_STATE_KIND,
    DurableRunReceiptV1,
    DurableRunRequestV1,
    DurableRunStateV1,
)
from orion.schemas.situation_state import SITUATION_STATE_CHANNEL, SITUATION_STATE_KIND, SITUATION_STATE_REDIS_KEY
from orion.schemas.vision_sighting import IDENTITY_SIGHTING_KIND
from orion.schemas.gpu_pool import GPU_POOL_EVENT_CHANNEL, GPU_POOL_EVENT_KIND
from orion.schemas.resource_admission import RESOURCE_EVENT_CHANNEL, RESOURCE_EVENT_KIND, ResourceEventV1
from orion.schemas.memory_episode import MEMORY_EPISODE_CLOSED_KIND
from orion.schemas.personality import PERSONALITY_CHOICE_CHANNEL, PERSONALITY_CHOICE_KIND
from orion.schemas.agenda import PRIME_AGENDA_CHANNEL, PRIME_AGENDA_KIND
from orion.schemas.presence import PRIME_PRESENCE_CHANNEL, PRIME_PRESENCE_EVENT_KIND

from app.rhythm_routes import router as rhythm_router
from app.settings import get_settings

_settings = get_settings()
logging.basicConfig(level=getattr(logging, _settings.log_level.upper(), logging.INFO))
logger = logging.getLogger("orion-durable-runs.main")

runner: Any = None
rpc_bus: OrionBusAsync | None = None
hunter: Hunter | None = None
heartbeat: HeartbeatOnly | None = None
_stop = asyncio.Event()
_sweep_task: asyncio.Task[None] | None = None
_resume_boot_task: asyncio.Task[None] | None = None
_checkpointer_cm: Any = None
# Run claims' own pool (session advisory locks held for a whole drive): see _open_claim_lock_pool.
_claim_lock_pool: Any = None
checkpoint_prune: Any = None
_checkpoint_prune_task: Optional[asyncio.Task] = None
admission: Any = None
_admission_task: asyncio.Task | None = None
_reconcile_task: asyncio.Task | None = None
field_notes: Any = None     # app.pr_field_note_poll.FieldNotePoller while PR_FIELD_NOTES_ENABLED (Patch 2)
_field_notes_task: asyncio.Task | None = None
core_pages: dict[str, Any] = {}   # slug -> app.core_page_fold.CorePageFolder while ORION_CORE_PAGES_ENABLED
_core_pages_task: asyncio.Task | None = None
_graduate_dry_run_task: asyncio.Task | None = None
_birth_dry_run_task: asyncio.Task | None = None
reminiscence: Any = None    # app.reminiscence_poll.ReminiscenceTicker while REMINISCENCE_ENABLED (Patch 2)
_reminiscence_task: asyncio.Task | None = None
look_back: Any = None    # app.look_back_poll.LookBackTicker while LOOK_BACK_ENABLED
_look_back_task: asyncio.Task | None = None
body_lens_cache: Any = None  # app.body_voyage.BodyLensCacheTicker while BODY_LENS_CACHE_ENABLED
_body_lens_cache_task: asyncio.Task | None = None
dream_day: Any = None       # app.dream_day_poll.DreamDayTicker while DREAM_DAY_ENABLED (day dream Patch 2)
_dream_day_task: asyncio.Task | None = None
integration_clock: Any = None   # app.integration_measure_clock.IntegrationMeasureClock while INTEGRATION_MEASURE_ENABLED
_integration_clock_task: asyncio.Task | None = None
emergence_projector: Any = None  # app.emergence_projector_loop.EmergenceProjectorLoop while ORION_EMERGENCE_PROJECTOR_ENABLED
_emergence_projector_task: asyncio.Task | None = None
living_memory: Any = None
_living_memory_task: asyncio.Task | None = None
understanding: Any = None   # app.understanding_shadow.UnderstandingShadow while UNDERSTANDING_SHADOW_ENABLED (issue #5159)
experience_graph: Any = None  # app.experience_graph.ExperienceGraphLoop while the service is enabled
_experience_graph_task: asyncio.Task | None = None
act_links_sync: Any = None    # app.act_links_sync.ActLinksSyncLoop while ACT_LINKS_SYNC_ENABLED (Layer A4)
_act_links_sync_task: asyncio.Task | None = None
call_budget_sweeper: Any = None  # app.call_budget_sweeper.CallBudgetSweeper while MODEL_CALL_SWEEPER_ENABLED
_call_budget_sweeper_task: asyncio.Task | None = None
exploration_picker: Any = None  # app.exploration_pick.ExplorationPicker: the model call for an explorer's tied next steps
commissions: Any = None  # app.commissions.Commissions: investigations and reviews Prime asks for
presence_recorder: Any = None  # app.prime_presence.PresenceRecorder: stores each change of Prime's presence
_presence_recorder_task: asyncio.Task | None = None
agenda_recorder: Any = None  # app.prime_agenda.AgendaRecorder: copies each changed item of Prime's work agenda
_agenda_recorder_task: asyncio.Task | None = None
surprise_nudge: Any = None  # app.prime_presence.SurpriseNudge: tells Prime a surprise was stored
operational_self: Any = None  # app.operational_self.OperationalSelf: how Orion is running right now (Redis)
_operational_self_task: asyncio.Task | None = None
rhythm_measure: Any = None  # app.rhythm_measure_loop.RhythmMeasureLoop while the service is enabled
_rhythm_measure_task: asyncio.Task | None = None
project_sessions: Any = None  # app.project_session_loop.ProjectSessionLoop while ORION_HECATE_PROJECT_SESSIONS_ENABLED
_project_sessions_task: asyncio.Task | None = None
situation: Any = None
temporal_self: Any = None
claude_limits: Any = None   # app.physiology_store.ClaudeLimitCache while the physiology node runs
market: Any = None          # app.physiology_market.Market while ORION_PHYSIOLOGY_BID_ENABLED (Patch C1)
needs_reader: Any = None    # app.needs_reader.NeedsReader while ORION_PHYSIOLOGY_NEEDS_ENABLED (needs-not-cost Patch 1)
relief_loop: Any = None     # app.relief_store.ReliefLoop while ORION_PHYSIOLOGY_RELIEF_ENABLED (needs-not-cost Patch 3)
HTTP_EMBED_WAIT_SEC = 0.25  # personality care: the most an HTTP bid waits for its object text's embedding
cooling_act: Any = None     # app.cooling_act.CoolingAct while ORION_COOLING_ACT_ENABLED (ladder retirement PR 5)
_cooling_act_task: asyncio.Task | None = None
attention_wins: Any = None  # app.attention_win_offers.AttentionWinOffers while ATTENTION_WIN_OFFERS_ENABLED
_attention_wins_task: asyncio.Task | None = None
want_life: Any = None  # app.want_life.WantLifeLoop: what touches the wants Orion holds, and their offers to Prime
_want_life_task: asyncio.Task | None = None
pursuits: Any = None  # app.pursuit_store.Pursuits: what Orion took up on purpose, and its trail
_pursuits_task: asyncio.Task | None = None
pursuit_turns: Any = None  # app.pursuit_turns.PursuitTurns: starts the next turn when a choice Orion stored is due
_pursuit_turns_task: asyncio.Task | None = None
_relief_task: asyncio.Task | None = None
_market_refresh_task: asyncio.Task | None = None   # keeps the bid market's history warm (issue #3382)
chronicle: Any = None
personality: Any = None
rpc_health_publisher: RpcHealthPublisher | None = None


def _rpc_bus_getter() -> OrionBusAsync | None:
    return rpc_bus


def build_rpc_health_publisher() -> RpcHealthPublisher:
    """Publishes the long-lived rpc_bus's RPC-health window: the runner's rpc_request
    calls (harness turn, verb dispatch) and the GPU pool lease RPCs (``gpu_pool_lease``).
    Stage 4.5 removed every outbound HTTP hop (gateway /routes, lane /slots, elastic
    controller, cabinet, thought). Single container -> instance="main"."""
    s = _settings
    return RpcHealthPublisher(
        enabled=s.rpc_health_publish_enabled and s.orion_bus_enabled,
        bus_getter=_rpc_bus_getter,
        service=s.service_name,
        node=s.node_name,
        instance="main",
        source=ServiceRef(name=s.service_name, version=s.service_version, node=s.node_name),
        interval_sec=s.rpc_health_publish_interval_sec,
        include_channel_latency=s.rpc_health_channel_latency_enabled,
    )


def _chassis_cfg() -> ChassisConfig:
    s = _settings
    return ChassisConfig(
        service_name=s.service_name,
        service_version=s.service_version,
        node_name=s.node_name,
        bus_url=s.orion_bus_url,
        bus_enabled=s.orion_bus_enabled,
        heartbeat_interval_sec=s.heartbeat_interval_sec,
    )


async def _handle_request(env: BaseEnvelope) -> None:
    if env.kind == PRIME_PRESENCE_EVENT_KIND:
        if presence_recorder is not None:
            presence_recorder.nudge()  # the change itself is read from Prime's saved state
        return
    if env.kind == PRIME_AGENDA_KIND:
        if agenda_recorder is not None:
            agenda_recorder.nudge()  # the items are read from the saved agenda
        return
    if env.kind == CLAUDE_LIMIT_KIND:
        # The physiology node's claude constraint: keep the latest observation per kind.
        if claude_limits is not None:
            from datetime import datetime, timezone

            claude_limits.offer(env.payload, datetime.now(timezone.utc))
        return
    if env.kind == IDENTITY_SIGHTING_KIND:
        if situation is not None and isinstance(env.payload, dict):
            from app.situation_driver import event_from_sighting

            situation.offer(event_from_sighting(env.payload))
        return
    if env.kind in (CHAT_HISTORY_TURN_KIND, DURABLE_RUN_STATE_KIND):
        # Situation graph inputs (shadow), and a Juniper turn wakes the regulate step.
        if env.kind == CHAT_HISTORY_TURN_KIND and temporal_self is not None and isinstance(env.payload, dict):
            temporal_self.offer_chat_turn(env.payload)
        if situation is not None and isinstance(env.payload, dict):
            from app.situation_driver import event_from_chat_turn, event_from_run_state

            situation.offer(event_from_chat_turn(env.payload) if env.kind == CHAT_HISTORY_TURN_KIND
                            else event_from_run_state(env.payload))
        return
    if env.kind == GPU_POOL_EVENT_KIND:
        # The pool's lease lifecycle: a waiting run wakes on "granted" for its own holder.
        if admission is not None and isinstance(env.payload, dict):
            await admission.on_pool_event(env.payload)
        return
    if env.kind == RESOURCE_EVENT_KIND:
        if admission is not None:
            await admission.wakeup(ResourceEventV1.model_validate(env.payload))
        return
    if env.kind == MEMORY_EPISODE_CLOSED_KIND:
        await _submit_episode_distill(env)
        return
    if env.kind == PERSONALITY_CHOICE_KIND:
        # Personality rev 4: a choice point's PersonalityChoiceV1. durable-runs is the single writer of
        # personality_choice; the reducer folds it on its next tick.
        if personality is None:
            logger.warning("personality_choice_dropped reason=personality_disabled corr=%s", env.correlation_id)
            return
        try:
            await personality.offer_choice(env.payload)
        except Exception as exc:  # noqa: BLE001 - a DB failure loses this one choice, never the listener
            logger.warning("personality_choice_write_failed corr=%s error=%s", env.correlation_id, type(exc).__name__)
        return
    if env.kind != DURABLE_RUN_REQUEST_KIND:
        logger.warning("durable_run_request_unexpected_kind kind=%s", env.kind)
        return
    try:
        request = DurableRunRequestV1.model_validate(env.payload or {})
    except Exception as exc:  # noqa: BLE001
        logger.warning("durable_run_request_invalid corr=%s err=%s", env.correlation_id, exc)
        return
    if runner is None:
        logger.warning("durable_run_request_dropped reason=runner_not_started run=%s", request.run_id)
        return
    logger.info("durable_run_request run=%s workflow=%s corr=%s", request.run_id, request.workflow, request.correlation_id)
    if request.admission is not None:
        if admission is None:
            logger.error("durable_admission_disabled run=%s", request.run_id)
            return
        receipt = DurableRunReceiptV1(**await admission.submit(request))
        if env.reply_to and rpc_bus is not None:
            await rpc_bus.publish(env.reply_to, BaseEnvelope(kind=DURABLE_RUN_RECEIPT_KIND,
                source=ServiceRef(name=_settings.service_name, version=_settings.service_version, node=_settings.node_name),
                correlation_id=env.correlation_id, payload=receipt.model_dump(mode="json")))
        return
    await runner.start_run(request)


async def _submit_episode_distill(env: BaseEnvelope) -> None:
    """orion:memory:episode:closed -> one admitted memory.episode_distill run (SHADOW).

    The run id is deterministic per episode, so a re-delivered close event is refused by the
    admission store as a duplicate. Skipped (command-only) episodes get no run.
    """
    if not _settings.memory_episode_writer_enabled:
        return
    if admission is None:
        logger.warning("memory_episode_distill_dropped reason=admission_disabled corr=%s", env.correlation_id)
        return
    from app.episode_distill_graph import request_from_closed_event

    try:
        request = request_from_closed_event(env.payload or {}, settings=_settings)
    except Exception as exc:  # noqa: BLE001
        logger.warning("memory_episode_closed_invalid corr=%s err=%s", env.correlation_id, exc)
        return
    if request is None:
        logger.info("memory_episode_distill_skipped episode=%s", (env.payload or {}).get("episode_id"))
        return
    try:
        receipt = await admission.submit(request)
    except ValueError as exc:   # SubmissionConflict: this episode was already submitted
        logger.info("memory_episode_distill_duplicate run=%s err=%s", request.run_id, exc)
        return
    logger.info("memory_episode_distill_submitted run=%s status=%s", request.run_id, receipt.get("status"))


def _checkpoint_dsn() -> str:
    """The service role's DSN. Empty fails. application_name is the directory name."""
    from orion.postgres.dsn import require_nonempty, with_application_name

    return with_application_name(
        require_nonempty(_settings.postgres_uri, "DURABLE_RUNS_PG_DSN", "orion_durable_runs"),
        "orion-durable-runs",
    )


async def _open_checkpointer():
    """LangGraph's Postgres saver on a CONNECTION POOL.

    The checkpoint tables already exist. This role has no CREATE, so setup()
    is not called. Boot raises when checkpoint_migrations is missing or behind.

    Live incident 2026-09-06 20:52Z: `from_conn_string` gives the saver ONE
    psycopg async connection. A node that awaits for an hour (the harness
    turn RPC) and a concurrent `aget_state` (a second run's kickoff, the
    failure handler) contend for that single connection and the runner
    deadlocked -- no state rows, second request never seeded, health still
    listing the first run as active. Concurrency here is the norm, not the
    exception, so the saver gets a pool (LangGraph's own recommendation).
    """
    global _checkpointer_cm
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    _checkpointer_cm = AsyncConnectionPool(
        conninfo=_checkpoint_dsn(),
        min_size=1,
        max_size=_settings.checkpoint_pool_max,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    await _checkpointer_cm.open()
    from orion.postgres.dsn import require_role

    async with _checkpointer_cm.connection() as conn:
        row = await (await conn.execute("SELECT current_user")).fetchone()
        require_role(row["current_user"], "orion_durable_runs")
    saver = AsyncPostgresSaver(_checkpointer_cm)
    # The role has no CREATE. setup() runs CREATE TABLE IF NOT EXISTS first, which
    # fails even when the tables exist. Skip it when checkpoint_migrations is current.
    from orion.postgres.checkpoint_setup import refuse_unless_current
    await refuse_unless_current(_checkpointer_cm, "public")
    return saver


async def _open_claim_lock_pool():
    """A separate pool for AdmissionRuntime.claim only.

    A claim takes a session advisory lock and keeps its connection for the whole drive, which
    includes the run's model turn (minutes). Live 2026-12-08 13:00-18:00Z: 7-9 admitted runs were
    active at once and each pinned one of the shared pool's 8 connections, so checkpoint writes and
    store reads waited 30 s and 150 runs failed with PoolTimeout. Sized well above the most runs
    ever active at once; Postgres allows 300 connections."""
    global _claim_lock_pool
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    _claim_lock_pool = AsyncConnectionPool(
        conninfo=_checkpoint_dsn(),
        min_size=1,
        max_size=_settings.claim_lock_pool_max,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    await _claim_lock_pool.open()
    return _claim_lock_pool


def _sweep_saver(saver: Any) -> Any:
    """A second saver over the SAME connection pool, for the resume sweep's reads only.

    LangGraph's AsyncPostgresSaver (3.1.2, aio.py `_cursor`) takes one asyncio.Lock per saver for every call,
    and `alist` keeps it until the listing ends. Live 2026-12-02: the sweep's `alist(None)` over 84.5k
    checkpoints ran 3-5 min every 120 s, and every run-status read and checkpoint write waited for it. A
    separate saver has its own lock; the pool gives each its own connection. Same tables, same serde.
    None for a saver with no connection (a test double): the runner then lists on the shared saver."""
    conn = getattr(saver, "conn", None)
    if conn is None:
        return None
    return type(saver)(conn, serde=saver.serde)


def _build_runner(saver: Any):
    """The live runner. Its open-run list is always the Postgres one, on the checkpointer's pool: the in-memory list is
    for tests, and here it would forget every unfinished run at a restart without saying so."""
    from app.runner import DurableRunner
    from orion.durable_runs.open_run_store import PostgresOpenRunStore

    return DurableRunner(_settings, bus=rpc_bus, checkpointer=saver, sweep_checkpointer=_sweep_saver(saver),
                         pool_stats=_checkpoint_pool_stats, open_runs=PostgresOpenRunStore(_checkpointer_cm))


def _build_situation(saver: Any):
    """The situation.update writer: reads episode_memory on the checkpointer's pool, projects to
    Redis + bus on the long-lived rpc_bus, traces each step on the durable state channel."""
    from datetime import datetime, timedelta, timezone
    from uuid import UUID, uuid4

    from app import situation_store
    from app.situation_driver import SituationDriver
    from app.situation_graph import SituationDeps
    from orion.core.bus.bus_schemas import BaseEnvelope as _Env

    s = _settings
    ttl = timedelta(hours=s.situation_default_ttl_hours)
    source = ServiceRef(name=s.service_name, version=s.service_version, node=s.node_name)

    async def project(model) -> None:
        if rpc_bus is None:
            return
        body = model.model_dump_json()
        try:
            await rpc_bus.redis.setex(SITUATION_STATE_REDIS_KEY, s.situation_redis_ttl_sec, body)
        except Exception:  # noqa: BLE001
            logger.warning("situation_redis_write_failed", exc_info=True)
        await rpc_bus.publish(SITUATION_STATE_CHANNEL, _Env(kind=SITUATION_STATE_KIND, source=source,
                                                            correlation_id=uuid4(), payload=model.model_dump(mode="json")))

    def _corr(raw: str):
        # sql-writer stamps the row's correlation_id from the ENVELOPE, so it must carry the
        # triggering turn's id (live 2026-10-07: rows showed a random id instead of the turn's).
        try:
            return UUID(str(raw))
        except (TypeError, ValueError):
            return uuid4()

    async def publish_state(row: DurableRunStateV1) -> None:
        if rpc_bus is None:
            return
        try:
            await rpc_bus.publish(s.state_channel, _Env(kind=DURABLE_RUN_STATE_KIND, source=source,
                                                        correlation_id=_corr(row.correlation_id),
                                                        payload=row.model_dump(mode="json")))
        except Exception:  # noqa: BLE001
            logger.warning("situation_state_publish_failed", exc_info=True)

    deps = SituationDeps(
        load_facts=lambda now: situation_store.load_facts(_checkpointer_cm, now, ttl),
        prime=lambda cues, exclude, limit: situation_store.prime(_checkpointer_cm, cues, exclude, limit),
        project=project,
        now=lambda: datetime.now(timezone.utc),
        default_ttl=ttl,
        prime_timeout_sec=s.situation_prime_timeout_sec,
        sighting_hold=timedelta(hours=s.situation_sighting_hold_hours),
    )
    return SituationDriver(checkpointer=saver, deps=deps, publish_state=publish_state,
                           tick_sec=s.situation_tick_sec, retention_days=s.situation_retention_days)


def _build_temporal_self(saver: Any):
    """The temporal_self.update writer (regulate node): reads chat/cabinet/GPU history on the
    checkpointer's pool, the rest drive from Redis, projects RegulationStateV1 to Redis."""
    from datetime import datetime, timezone

    import dataclasses

    from zoneinfo import ZoneInfo

    from app import regulation_store
    from app.rest_transitions import RestTransitionCopier
    from app.temporal_self_driver import TemporalSelfDriver
    from app.temporal_self_graph import TemporalSelfDeps
    from orion.regulation.rest_drive import rest_drive_view
    from orion.schemas.drive_reading import REST_DRIVE_REDIS_KEY, parse_drive_reading
    from orion.schemas.regulation import REGULATION_STATE_REDIS_KEY, regulation_state_redis_json

    s = _settings

    async def read_inputs(now, prev, last_turn_at):
        return await regulation_store.read_arousal_inputs(
            _checkpointer_cm, now, prev, last_turn_event_at=last_turn_at,
            gpu_queue_floor=s.regulation_strained_gpu_queue_min,
            gpu_sustain_sec=s.regulation_strained_gpu_queue_sec)

    async def read_drives(now):
        """The rest drive verbatim from its owner's Redis key (orion-dream, 1800 s TTL). Trace only:
        arousal never reads it. Absent/stale/unparseable is a warning, never a fabricated reading."""
        if rpc_bus is None:
            return [], ["rest_drive:no_bus"]
        try:
            raw = await asyncio.wait_for(rpc_bus.redis.get(REST_DRIVE_REDIS_KEY), timeout=1.0)
        except Exception:  # noqa: BLE001
            return [], ["rest_drive:read_failed"]
        reading = parse_drive_reading(raw)
        if reading is None:
            return [], [f"rest_drive:{'absent' if raw is None else 'unparseable'}"]
        view = rest_drive_view(reading, now=now, max_age_sec=1800.0)
        return [reading], ([f"rest_drive:{view.reason}"] if view.verdict == "unknown" else [])

    async def project(model) -> None:
        if rpc_bus is None:
            raise RuntimeError("no bus")
        # Consumer-first: the Redis body omits fields older readers would reject (extra="forbid").
        await rpc_bus.redis.setex(REGULATION_STATE_REDIS_KEY, s.regulation_redis_ttl_sec,
                                  regulation_state_redis_json(model))

    async def record_transition(prev, new, day_id) -> bool:
        return await regulation_store.record_transition(
            _checkpointer_cm, regulation_store.transition_row(prev, new, day_id))

    async def record_cause(reading, day_id, joined, seed) -> bool:
        return await regulation_store.record_transition(
            _checkpointer_cm, regulation_store.cause_row(reading, day_id, joined, seed))

    async def record_binding(row) -> bool:
        return await regulation_store.record_binding(_checkpointer_cm, row)

    async def read_immune_series(now):
        """R4: 24 h of every glossary channel that carries semantics, one sample per minute."""
        from orion.field.channel_glossary import load_glossary
        from orion.regulation.immune import semantic_channel_names, semantic_channels

        entries = load_glossary()["entries"]
        series = await regulation_store.read_immune_series(_checkpointer_cm, now, semantic_channel_names(entries))
        return series, semantic_channels(entries, series.keys())

    async def record_immune(findings, day_id, now) -> bool:
        return await regulation_store.record_immune_findings(
            _checkpointer_cm, [regulation_store.immune_finding_row(f, day_id, now) for f in findings])

    read_body, project_physiology, body_config, price_body, read_needs = (
        _build_physiology() if s.physiology_enabled else (None, None, None, None, None))

    global chronicle
    chronicle = _build_chronicle() if s.temporal_self_chronicle_enabled else None
    monitor = _build_self_monitor() if s.self_monitor_enabled else {}
    feeling = _build_feeling() if s.feeling_shadow_enabled else {}

    deps = TemporalSelfDeps(
        read_inputs=read_inputs, read_drives=read_drives, project=project,
        record_transition=record_transition, now=lambda: datetime.now(timezone.utc),
        record_cause=record_cause if s.temporal_self_strain_arcs_enabled else None,
        chronicle=chronicle.step if chronicle is not None else None,
        copy_rest_transitions=RestTransitionCopier(
            lambda: _checkpointer_cm, lambda: rpc_bus.redis, ZoneInfo(s.orion_situation_timezone)).step,
        read_immune_series=read_immune_series if s.temporal_self_immune_enabled else None,
        record_immune=record_immune,
        immune_interval_sec=s.temporal_self_immune_interval_sec,
        arousal_enabled=s.regulation_arousal_enabled, engaged_minutes=s.dream_idle_minutes,
        gpu_queue_floor=s.regulation_strained_gpu_queue_min,
        gpu_sustain_sec=s.regulation_strained_gpu_queue_sec,
        clear_sec=s.regulation_strained_clear_sec,
        max_prev_gap_sec=3.0 * s.temporal_self_tick_sec,
        read_body=read_body, project_physiology=project_physiology,
        physiology_min_interval_sec=s.physiology_min_interval_sec,
        price_body=price_body, read_needs=read_needs,
        record_binding=record_binding if s.temporal_self_binding_arcs_enabled else None,
        binding_max_gap_sec=3.0 * s.temporal_self_tick_sec,
        self_monitor_interval_sec=s.self_monitor_interval_sec,
        self_monitor_timeout_sec=s.self_monitor_timeout_sec,
        refresh_operational=operational_self.request if operational_self is not None else None,
        **monitor,
        **feeling,
    )
    if body_config is not None:
        deps = dataclasses.replace(deps, body_config=body_config)
    return TemporalSelfDriver(checkpointer=saver, deps=deps,
                              timezone_name=s.orion_situation_timezone, tick_sec=s.temporal_self_tick_sec,
                              retention_days=s.temporal_self_retention_days)


def _build_operational_self() -> None:
    """Evolving self, Patch 6: the live operational self-state, or the one snapshot that says it is off."""
    global operational_self, _operational_self_task
    from app.operational_self import OperationalSelf
    from orion.gpu_pool.placement import fetch_pool_state

    async def pool_state():
        return await fetch_pool_state(rpc_bus, source=_settings.service_name, timeout_sec=2.0, include_config=True)

    built = OperationalSelf(pool=lambda: _checkpointer_cm, redis=lambda: rpc_bus.redis, pool_state=pool_state)
    if _settings.operational_self_state_enabled:
        operational_self = built
        _operational_self_task = asyncio.create_task(built.run_forever(_stop), name="operational-self-timer")
    else:
        operational_self = None
        _operational_self_task = asyncio.create_task(built.write_disabled(), name="operational-self-off")


def _chronicle_committed(events, now) -> None:
    """Everyone the chronicle tells after a commit. Each one only starts its own task."""
    if surprise_nudge is not None:
        surprise_nudge.committed(events, now)
    if operational_self is not None:
        operational_self.committed(events)


def _build_self_monitor() -> dict:
    """Self-monitor organ patch 2: the self_monitor node's read (every bet source on the checkpointer's
    pool, read-only), its Redis projection on the long-lived rpc_bus, and its two writes."""
    from app import self_monitor_store
    from orion.self_monitor.collect import build_state
    from orion.self_monitor.record import WINDOW_DAYS
    from orion.self_monitor.view import DEFAULT_MAX_AGE_SEC, SELF_MONITOR_REDIS_KEY

    s = _settings

    async def collect(now):
        results = await self_monitor_store.read_sources(_checkpointer_cm, now, WINDOW_DAYS)
        # A thread: folding 30 days of rows held the main loop for up to 2 s (issue #5219).
        return await asyncio.to_thread(build_state, results, now=now, window_days=WINDOW_DAYS)

    async def publish(state) -> None:
        if rpc_bus is None:
            raise RuntimeError("no bus")
        await rpc_bus.redis.setex(SELF_MONITOR_REDIS_KEY, int(DEFAULT_MAX_AGE_SEC), state.model_dump_json())

    async def record_history(state) -> None:
        await self_monitor_store.record_history(_checkpointer_cm, state,
                                                retention_days=s.self_monitor_history_retention_days)

    async def record_events(rows) -> bool:
        return await self_monitor_store.record_events(_checkpointer_cm, rows)

    return {"collect_self_monitor": collect, "publish_self_monitor": publish,
            "record_self_monitor_history": record_history, "record_faculty_events": record_events}


def _build_feeling() -> dict:
    """Feeling Patch 1 shadow node: live arousal exclusively via arousal_read/arousal_view,
    bounded read-only Postgres evidence reads, Redis cache orion:feeling:latest, and durable
    feeling_transition rows in temporal_self_event."""
    from datetime import timedelta
    from zoneinfo import ZoneInfo

    from app import feeling_store
    from orion.feeling.news import FeelingNewsConfig
    from orion.schemas.feeling import FEELING_STATE_REDIS_KEY

    s = _settings
    tz = ZoneInfo(s.orion_situation_timezone)
    max_arousal_age = float(s.regulation_redis_ttl_sec)
    news_cfg = FeelingNewsConfig(
        min_gap=timedelta(seconds=s.feeling_news_min_gap_sec),
        max_events_per_day=None if s.feeling_noticed_enabled else s.feeling_news_max_per_day,
        reserved_for_news=s.feeling_news_reserved_for_news,
        recovery_hold=timedelta(seconds=s.feeling_news_recovery_hold_sec),
        stagnation_reminder_interval=timedelta(seconds=s.feeling_news_stagnation_reminder_sec),
        salient_valence=s.feeling_news_salient_valence,
        salient_activation=s.feeling_news_salient_activation,
    )

    async def read_inputs(now):
        return await feeling_store.read_feeling_inputs(
            _checkpointer_cm,
            rpc_bus,
            now,
            arousal_enabled=s.regulation_arousal_enabled,
            max_arousal_age_sec=max_arousal_age,
        )

    async def project_feeling(frame) -> None:
        if rpc_bus is None:
            raise RuntimeError("no bus")
        await asyncio.wait_for(
            rpc_bus.redis.setex(FEELING_STATE_REDIS_KEY, s.feeling_redis_ttl_sec, frame.model_dump_json()),
            timeout=2.0,
        )

    async def record_feeling_transition(tx) -> bool:
        ok = await feeling_store.record_transition(_checkpointer_cm, feeling_store.transition_row(tx, tz))
        if ok and s.feeling_attention_enabled and rpc_bus is not None:
            from orion.feeling.attention import FEELING_NEWS_REDIS_KEY, news_from_transition
            import json as _json
            raw = tx.model_dump(mode="json")
            if s.feeling_noticed_enabled:
                from orion.feeling.noticed import StoredChange, offer_decision

                earlier = await feeling_store.load_change_history(_checkpointer_cm, tx.at)
                if earlier is None:
                    logger.warning("feeling_not_offered kind=%s reason=history_unread", tx.kind)
                    return ok  # stored; whether it stands out is not known
                offer = offer_decision(StoredChange(tx.at, tx.kind, tx.valence, tx.activation), tx.causes, earlier)
                logger.info("feeling_offer kind=%s offered=%s reason=%s", tx.kind, offer.offered, offer.reason)
                if not offer.offered:
                    return ok
                payload = news_from_transition(raw, size=offer.size, direction=offer.direction)
            else:
                payload = news_from_transition(raw)
            try:
                await asyncio.wait_for(
                    rpc_bus.redis.setex(FEELING_NEWS_REDIS_KEY, 360, _json.dumps(payload)),
                    timeout=2.0,
                )
            except Exception:  # noqa: BLE001 -- the stored row stands; Attention misses this pulse
                logger.warning("feeling_news_redis_write_failed", exc_info=True)
        return ok

    async def load_feeling_seed(now):
        return await feeling_store.load_recent_transitions(_checkpointer_cm, now)

    async def load_feeling_rollup(day_id: str):
        return await feeling_store.load_daily_rollup(_checkpointer_cm, day_id)

    async def record_feeling_rollup(delta):
        return await feeling_store.record_daily_rollup(
            _checkpointer_cm,
            delta,
            retention_days=feeling_store.ROLLUP_RETENTION_DAYS,
        )

    async def record_feeling_rollup_lane_failed(day_id: str, error_class: str) -> bool:
        return await feeling_store.record_rollup_lane_failed(
            _checkpointer_cm, day_id, datetime.now(timezone.utc), error_class,
        )

    from pathlib import Path

    from app.feeling_noticed_store import NoticedSync
    from orion.fcc.feeling_hook import folder_id

    root = Path(s.field_note_ledger_dir) / "feelings"
    if s.feeling_noticed_enabled:
        logger.info("feeling_noticed_folder folder=%s", folder_id(root))    # the governor logs its own as feeling_hook_check
    # With noticing off it still brings in what Orion took back.
    noticed = NoticedSync(lambda: _checkpointer_cm, lambda: rpc_bus.redis, s.orion_situation_timezone, root,
                          noticing=s.feeling_noticed_enabled).step

    return {
        "read_feeling_inputs": read_inputs,
        "project_feeling": project_feeling,
        "record_feeling_transition": record_feeling_transition,
        "load_feeling_seed": load_feeling_seed,
        "load_feeling_rollup": load_feeling_rollup,
        "record_feeling_rollup": record_feeling_rollup,
        "record_feeling_rollup_lane_failed": record_feeling_rollup_lane_failed,
        "feeling_news_config": news_cfg,
        "feeling_tz_name": s.orion_situation_timezone,
        "sync_feeling_noticed": noticed,
    }


def _build_relief_loop():
    """needs-not-cost Patch 3: the relief learner on the checkpointer's pool (app.relief_store)."""
    from app.relief_store import ReliefLoop
    from orion.integration.organs import load_organs
    from orion.physiology.families import load_families

    s = _settings
    fams, err = load_families(s.physiology_families_path)
    if err:
        logger.warning("physiology_relief_families_unavailable reason=%s", err)
    registry = load_organs()
    return ReliefLoop(pool_getter=lambda: _checkpointer_cm, families_getter=lambda: fams,
                      tz=s.orion_situation_timezone, allowance=s.physiology_energy_activity_allowance_usd,
                      interval_sec=s.physiology_relief_interval_sec, own_kinds=list(registry.kinds_of("prime")),
                      registered_kinds=sorted(registry.organ_of), sentinel_road=s.sentinel_hunger_road)


def _build_physiology():
    """Body economy Patch A3: the physiology node's reads and its projection. Reads run on the
    checkpointer's pool; the pool-capacity RPC and the projection on the long-lived rpc_bus."""
    from uuid import uuid4
    from zoneinfo import ZoneInfo

    from app import physiology_store
    from orion.gpu_pool.placement import fetch_pool_state
    from orion.physiology.body import BodyConfig, BodyInputs
    from orion.schemas.physiology import PHYSIOLOGY_STATE_KIND, PHYSIOLOGY_STATE_REDIS_KEY

    global claude_limits
    s = _settings
    tz = ZoneInfo(s.orion_situation_timezone)
    source = ServiceRef(name=s.service_name, version=s.service_version, node=s.node_name)
    claude_limits = physiology_store.ClaudeLimitCache()
    cfg = BodyConfig(heat_soft_line_c=s.physiology_heat_soft_line_c,
                     energy_monthly_envelope_usd=s.physiology_energy_monthly_envelope_usd,
                     lane_window_sec=s.physiology_lane_window_sec,
                     operator_load_sponsored=s.physiology_operator_load_sponsored)

    async def read_body(now, heat):
        warnings: list[str] = []
        pool_state = None
        if rpc_bus is not None:
            # include_config: the class -> seats map that places waiting self-work beside its lanes.
            pool_state = await fetch_pool_state(rpc_bus, source=s.service_name, timeout_sec=2.0,
                                                include_config=True)
        if pool_state is None:
            warnings.append("lane_capacity:pool_state_unread")
        body = BodyInputs(
            heat=heat,
            energy=await physiology_store.read_energy(_checkpointer_cm, now, tz),
            lanes=await physiology_store.read_lanes(_checkpointer_cm, now, s.physiology_lane_window_sec, pool_state),
            juniper=await physiology_store.read_juniper(_checkpointer_cm, now, tz),
            claude=claude_limits.snapshot() if claude_limits is not None else (),
            backlog=await physiology_store.read_backlog(_checkpointer_cm, now),
            host_watts=(await physiology_store.read_host_watts(_checkpointer_cm, now)
                        if price_body is not None else None))
        return body, warnings

    async def project_physiology(model) -> None:
        if rpc_bus is None:
            raise RuntimeError("no bus")
        try:
            await rpc_bus.redis.setex(PHYSIOLOGY_STATE_REDIS_KEY, s.physiology_redis_ttl_sec, model.model_dump_json())
        except Exception:  # noqa: BLE001 - the bus event (and its table row) still lands
            logger.warning("physiology_redis_write_failed", exc_info=True)
        await rpc_bus.publish(s.physiology_state_channel, BaseEnvelope(
            kind=PHYSIOLOGY_STATE_KIND, source=source, correlation_id=uuid4(),
            payload=model.model_dump(mode="json")))

    price_body = None
    if s.physiology_prices_enabled:
        # Patch B2 (SHADOW): the Budget organ. The heat sensitivities are data, baked into the image
        # and loaded once; their 30-day age is judged every tick against ``now``.
        from orion.physiology.budget import BudgetConfig, price_state
        from orion.physiology.heat_config import load_heat_sensitivity

        heat_cfg, heat_err = load_heat_sensitivity(s.physiology_heat_sensitivity_path)
        if heat_err:
            logger.warning("physiology_heat_sensitivity_unavailable reason=%s", heat_err)
        budget_cfg = BudgetConfig(tz=s.orion_situation_timezone, heat_soft_line_c=s.physiology_heat_soft_line_c,
                                  heat_config=heat_cfg, heat_config_error=heat_err,
                                  juniper_pacing=("on" if str(s.physiology_attention_pacing).strip().lower() == "on"
                                                  else "shadow"),
                                  juniper_waking_start_hour=s.hub_endogenous_outreach_quiet_end_hour,
                                  juniper_waking_end_hour=s.hub_endogenous_outreach_quiet_start_hour,
                                  energy_activity_allowance_usd=s.physiology_energy_activity_allowance_usd)

        def price_body(model, body, carry, now):
            return price_state(model, body, carry, now, budget_cfg)

    read_needs = None
    if s.physiology_needs_enabled:
        # needs-not-cost Patch 1 (SHADOW): the need vector + drive on every tick (app.needs_reader).
        from app.event_wants_menu import menu_payload, read_menu
        from app.needs_reader import NeedsReader

        async def event_wants() -> dict:
            if _checkpointer_cm is None:
                raise RuntimeError("no database pool yet")
            menu = await read_menu(_checkpointer_cm, market.families if market is not None else None,
                                   now=datetime.now(timezone.utc), hours=24.0, limit=8, need_reach=s.need_reach_enabled)
            return menu_payload(menu, include_care=True)

        global needs_reader
        needs_reader = NeedsReader(redis_getter=lambda: rpc_bus.redis if rpc_bus is not None else None,
                                   hunger_inputs=lambda: hunger_inputs_body("prime", reader="physiology_needs"), event_wants=event_wants,
                                   prediction_url=s.physiology_prediction_url)
        read_needs = needs_reader

    return read_body, project_physiology, cfg, price_body, read_needs


def _build_market():
    """Body economy Patch C1 (SHADOW): the bid market. History reads on the checkpointer's pool; the
    latest prices from Redis orion:physiology:latest; decisions published on the long-lived rpc_bus."""
    from uuid import uuid4

    from app.physiology_market import REFRESH_FRACTION, Market
    from app.weights_worker import process_executor
    from orion.physiology.families import load_families
    from orion.schemas.physiology_want import WANT_DECISION_KIND

    s = _settings
    families, err = load_families(s.physiology_families_path)
    if err:
        logger.warning("physiology_families_unavailable reason=%s", err)
    from orion.physiology.consent import load_consent

    consent_rules, consent_err = load_consent(s.physiology_consent_path)
    if consent_err:
        logger.warning("physiology_consent_unavailable reason=%s (every want with a consent request is refused)",
                       consent_err)
    else:
        logger.info("physiology_consent_loaded rules=%d standing=%d", len(consent_rules.rules),
                    len(consent_rules.standing))
    source = ServiceRef(name=s.service_name, version=s.service_version, node=s.node_name)

    async def publish(decision) -> None:
        if rpc_bus is None:
            raise RuntimeError("no bus")
        await rpc_bus.publish(s.physiology_want_decision_channel, BaseEnvelope(
            kind=WANT_DECISION_KIND, source=source, correlation_id=uuid4(),
            payload=decision.model_dump(mode="json")))

    # Personality rev 4 Move 2: source (c) + care, binding (PHYSIOLOGY_PERSONALITY_VALUES).
    from app.personality_values import EMBED_HTTP_TIMEOUT_SEC, PersonalityValues

    values_on = str(getattr(s, "physiology_personality_values", "off")).strip().lower() == "on"
    embed = None
    if values_on:
        from app.personality_driver import http_embedder

        # Not the bid's wait (embed_timeout_sec below): with one short timeout for both, a slow vector-host never
        # filled the cache and the guard asked for the same texts forever (issue #5829).
        embed, close_embed = http_embedder(s.personality_embed_url, timeout_sec=EMBED_HTTP_TIMEOUT_SEC)
    personality = PersonalityValues(enabled=values_on, pool_getter=lambda: _checkpointer_cm, embed=embed,
                                    # Read once per market refresher cycle (it is the only caller of kick,
                                    # issue #3382); a TTL equal to the history TTL skipped every other cycle.
                                    ttl_sec=max(60.0, float(s.physiology_bid_history_ttl_sec) * REFRESH_FRACTION),
                                    embed_timeout_sec=s.physiology_personality_embed_timeout_sec)
    if values_on:
        personality.set_closer(close_embed)
    logger.info("personality_values_configured enabled=%s embed_url=%s", values_on,
                s.personality_embed_url if values_on else None)
    return Market(families=families, families_error=err, pool_getter=lambda: _checkpointer_cm,
                  redis_getter=lambda: rpc_bus.redis if rpc_bus is not None else None, publish=publish,
                  history_ttl_sec=s.physiology_bid_history_ttl_sec, lane_window_sec=s.physiology_lane_window_sec,
                  stale_after_sec=s.physiology_bid_stale_after_sec,
                  prime_regulation=bool(getattr(s, "physiology_prime_regulation", False)),
                  consent_rules=consent_rules, consent_error=consent_err, personality=personality,
                  # Issue #3382: the 30-day weights replay runs in one worker process, off the bid loop's GIL.
                  weights_executor=process_executor,
                  energy_charge=str(s.physiology_energy_charge).strip().lower() == "on")


def _build_chronicle():
    """Temporal Self patch 3: the chronology reducer, live, on the checkpointer's pool."""
    from datetime import datetime, timezone

    from app.temporal_self_chronicle import ChronicleConfig, Chronicler
    from app.temporal_self_sources import SourceReader
    from app.temporal_self_store import ChronicleStore
    from app.understanding_picture import reaches_prime
    from orion.temporal_self import ReducerConfig

    s = _settings
    reducer = ReducerConfig(
        tz_name=s.orion_situation_timezone, arc_min_ticks=s.temporal_self_arc_min_ticks,
        return_window_sec=60.0 * s.temporal_self_return_window_min,
        conversation_return_window_sec=60.0 * s.temporal_self_conversation_return_window_min,
        street_arcs_per_day=s.temporal_self_street_episodes_per_day,
        expanded_arcs_enabled=s.temporal_self_expanded_arcs_enabled)
    cfg = ChronicleConfig(
        reducer=reducer, read_lag_sec=s.temporal_self_read_lag_sec, backfill_days=s.temporal_self_backfill_days,
        event_retention_days=s.temporal_self_event_retention_days,
        arc_retention_days=s.temporal_self_arc_retention_days,
        day_retention_days=s.temporal_self_day_retention_days)
    return Chronicler(store=ChronicleStore(_checkpointer_cm), reader=SourceReader(
        _checkpointer_cm, reducer.tz_name,
        exclude_kinds=tuple(k for k, on in (("arousal_transition", s.temporal_self_strain_arcs_enabled),
                                            ("body_binding", s.temporal_self_binding_arcs_enabled),
                                            ("retro_play", s.temporal_self_retro_play_enabled),
                                            ("retro_look", s.temporal_self_retro_look_enabled),
                                            ("street_event", s.temporal_self_street_episodes_enabled),
                                            ("office_session", s.temporal_self_office_sessions_enabled),
                                            ("faculty_status_changed", s.self_monitor_enabled),
                                            ("rhythm_measure", s.rhythm_census_emit_enabled),
                                            ("body_change_review", s.body_change_review_temporal_enabled),
                                            ("feeling_transition", s.feeling_shadow_enabled),
                                            ("feeling_noticed", s.feeling_shadow_enabled and s.feeling_noticed_enabled),
                                            ("mind_change", s.way_round_changes_enabled),
                                            ("understanding_version", reaches_prime(s)))
                                    if not on)),
                      cfg=cfg, now=lambda: datetime.now(timezone.utc), salience=_salience_book(),
                      committed=_chronicle_committed)


def _salience_book():
    """Orion's now (integration patch 1): salience at insert for every kind the organ registry gives a
    magnitude. A registry that does not load is logged and salience stays NULL (never a crash)."""
    from app.temporal_self_chronicle import SalienceBook
    from app.temporal_self_store import ChronicleStore
    from orion.integration.organs import load_organs

    try:
        rules = dict(load_organs().magnitude_rule)
    except Exception:  # noqa: BLE001 - the chronicle runs without salience rather than not at all
        logger.warning("organ_registry_load_failed: salience stays NULL", exc_info=True)
        return None
    return SalienceBook(rules, ChronicleStore(_checkpointer_cm).magnitude_history)


def _build_personality():
    """Personality graph loop (spec 2026-10-16 rev 4, choices only): the single writer of personality_*
    (including personality_choice), on the checkpointer's pool. A plain periodic task: state lives in
    its own tables and cursors."""
    from datetime import datetime, timezone

    from app.personality_driver import PersonalityDriver, http_embedder
    from app.personality_sources import PersonalitySourceReader
    from app.personality_store import PersonalityStore

    embed, close_embed = http_embedder(_settings.personality_embed_url)
    return PersonalityDriver(store=PersonalityStore(_checkpointer_cm), reader=PersonalitySourceReader(_checkpointer_cm),
                             embed=embed, now=lambda: datetime.now(timezone.utc),
                             tick_sec=_settings.personality_tick_sec, close_embedder=close_embed,
                             naming_enabled=_settings.personality_naming_apply_enabled)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global runner, rpc_bus, hunter, heartbeat, _sweep_task, _resume_boot_task, admission, _admission_task, _reconcile_task
    global field_notes, _field_notes_task, reminiscence, _reminiscence_task, body_lens_cache, _body_lens_cache_task, dream_day, _dream_day_task, understanding
    global integration_clock, _integration_clock_task, look_back, _look_back_task
    global emergence_projector, _emergence_projector_task
    global living_memory, _living_memory_task
    global rpc_health_publisher, situation, temporal_self, personality, market, cooling_act, _cooling_act_task
    global attention_wins, _attention_wins_task
    global want_life, _want_life_task
    global pursuits, _pursuits_task, pursuit_turns, _pursuit_turns_task
    global relief_loop, _relief_task
    global checkpoint_prune, _checkpoint_prune_task
    global core_pages, _core_pages_task, _graduate_dry_run_task, _birth_dry_run_task, _market_refresh_task
    global rhythm_measure, _rhythm_measure_task
    global project_sessions, _project_sessions_task
    global experience_graph, _experience_graph_task
    global act_links_sync, _act_links_sync_task
    global call_budget_sweeper, _call_budget_sweeper_task, exploration_picker, commissions
    global presence_recorder, _presence_recorder_task, surprise_nudge, agenda_recorder, _agenda_recorder_task
    from app.runner import DurableRunner

    try:
        heartbeat = HeartbeatOnly(_chassis_cfg())
        await heartbeat.start_background()
    except Exception as exc:  # noqa: BLE001
        logger.warning("system_health_heartbeat_start_failed error=%s", exc)
        heartbeat = None

    if _settings.enabled:
        saver = await _open_checkpointer()
        if _settings.orion_bus_enabled:
            rpc_bus = OrionBusAsync(url=_settings.orion_bus_url)
            await rpc_bus.connect()
            rpc_health_publisher = build_rpc_health_publisher()
            rpc_health_publisher.start()
        runner = _build_runner(saver)
        # Refuse to start, before any run is driven, when the unadmitted open-run list is missing or this login cannot
        # write it. Never fall back to a checkpoint walk.
        await runner._open_runs.ensure_ready()
        logger.info("durable_runs_open_run_list store=%s", type(runner._open_runs).__name__)
        if _settings.admission_enabled:
            from app.admission_runtime import AdmissionRuntime
            # market is built below; the bidder reads the module global at call time.
            admission = AdmissionRuntime(_settings, runner, _checkpointer_cm, market_getter=lambda: market,
                                         lock_pool=await _open_claim_lock_pool())
            # Admission migration is operator-managed, unlike saver migrations.
            # Fail startup if it has not been applied; never accept into memory.
            await admission.store.list_pending(limit=1)
            await admission.store.pending_outbox(limit=1)
            commissions = admission.commissions()
            # GPU-booked unfinished work is durable_admission_runs.terminal IS NULL.
            # Start reconcile now so a restart does not wait on the rest of lifespan.
            _stop.clear()
            _admission_task = asyncio.create_task(admission.run(_stop))
        else:
            _stop.clear()
        if _settings.resume_on_boot:
            async def _resume_on_boot() -> None:
                try:
                    counts = await runner.resume_unfinished()
                    logger.info("durable_runs_resume_on_boot %s sweep=%s", counts, runner.last_sweep)
                except Exception:  # noqa: BLE001
                    logger.exception("durable_runs_resume_on_boot_failed")

            _resume_boot_task = asyncio.create_task(_resume_on_boot(), name="durable-runs-resume-on-boot")
        _sweep_task = asyncio.create_task(runner.sweep_forever(_stop))
        # Layer A1: one trailing-14-day measure per clock, at boot and then every 24 hours.
        # Off by default (RHYTHM_MEASURE_ENABLED). GET /rhythm/clocks does not use this loop.
        if _settings.rhythm_measure_enabled:
            from app.rhythm_measure_loop import RhythmMeasureLoop

            rhythm_measure = RhythmMeasureLoop(
                pool=_checkpointer_cm,
                retention_days=_settings.rhythm_measure_retention_days,
            )
            _rhythm_measure_task = asyncio.create_task(
                rhythm_measure.run_forever(_stop), name="rhythm-measure")
        else:
            logger.info("rhythm_measure_not_started reason=RHYTHM_MEASURE_ENABLED=false")
        if _settings.experience_graph_enabled:
            from app.experience_graph import ExperienceGraphLoop

            experience_graph = ExperienceGraphLoop(
                _checkpointer_cm, lambda: rpc_bus.redis if rpc_bus is not None else None,
                event_retention_days=_settings.temporal_self_event_retention_days,
                steers=_settings.working_context_steers,
                falkor_enabled=_settings.experience_graph_falkor_enabled,
                falkor_uri=_settings.falkordb_uri)
            _experience_graph_task = asyncio.create_task(experience_graph.run_forever(_stop), name="experience-graph")
        else:
            logger.info("experience_graph_not_started reason=EXPERIENCE_GRAPH_ENABLED=false")
        if _settings.act_links_sync_enabled:
            from app.act_links_sync import ActLinksSyncLoop

            act_links_sync = ActLinksSyncLoop(
                _checkpointer_cm,
                retention_days=_settings.act_links_retention_days,
            )
            _act_links_sync_task = asyncio.create_task(act_links_sync.run_forever(_stop), name="act-links-sync")
        else:
            logger.info("act_links_sync_not_started reason=ACT_LINKS_SYNC_ENABLED=false")
        if _settings.emergence_projector_enabled:
            from app.emergence_projector_loop import EmergenceProjectorLoop

            emergence_projector = EmergenceProjectorLoop(settings=_settings, pool=_checkpointer_cm)
            _emergence_projector_task = asyncio.create_task(
                emergence_projector.run_forever(_stop), name="emergence-projector",
            )
        else:
            logger.info("emergence_projector_not_started reason=ORION_EMERGENCE_PROJECTOR_ENABLED=false")
        if _settings.call_budget_sweeper_enabled:
            from app.call_budget_sweeper import CallBudgetSweeper

            call_budget_sweeper = CallBudgetSweeper(_checkpoint_dsn())
            _call_budget_sweeper_task = asyncio.create_task(
                call_budget_sweeper.run_forever(_stop), name="call-budget-sweeper")
        else:
            logger.info("call_budget_sweeper_not_started reason=MODEL_CALL_SWEEPER_ENABLED=false")
        from app.exploration_pick import ExplorationPicker
        from app.prime_presence import pick_refusal_now

        exploration_picker = ExplorationPicker(_checkpoint_dsn, _settings.exploration_call_share, market=lambda: market,
                                               call=lambda *a, **kw: runner.verb_payload(*a, **kw),
                                               prime_no=lambda: pick_refusal_now(lambda: rpc_bus.redis), lane_full=_pick_lane_rule(_settings))
        if _settings.prime_presence_enabled and _settings.orion_bus_enabled:
            from app.prime_presence import PresenceRecorder, SurpriseNudge

            async def _hunger_ids() -> list[str]:
                body = await hunger_inputs_body("prime", reader="surprise_nudge")
                return [s["event_id"] for s in body["surprises"]]

            presence_recorder = PresenceRecorder(_checkpointer_cm, lambda: rpc_bus.redis if rpc_bus is not None else None,
                                                 retention_days=_settings.temporal_self_event_retention_days)
            _presence_recorder_task = asyncio.create_task(presence_recorder.run_forever(_stop), name="prime-presence")
            surprise_nudge = SurpriseNudge(_hunger_ids, lambda: rpc_bus, lambda: ServiceRef(
                name=_settings.service_name, version=_settings.service_version, node=_settings.node_name))
        if _settings.prime_agenda_recorder_enabled and _settings.orion_bus_enabled:
            from app.prime_agenda import AgendaRecorder

            agenda_recorder = AgendaRecorder(_checkpointer_cm, lambda: rpc_bus.redis if rpc_bus is not None else None)
            _agenda_recorder_task = asyncio.create_task(agenda_recorder.run_forever(_stop), name="prime-agenda")
        if _settings.checkpoint_prune_mode != "off":
            from app.checkpoint_prune import PrunePoller

            checkpoint_prune = PrunePoller(dsn=_checkpoint_dsn(), mode=_settings.checkpoint_prune_mode,
                                           interval_sec=_settings.checkpoint_prune_interval_sec)
            _checkpoint_prune_task = asyncio.create_task(checkpoint_prune.run_forever(_stop))
        if _settings.situation_graph_enabled and _settings.orion_bus_enabled:
            situation = _build_situation(saver)
            await situation.start(_stop)
        if _settings.orion_bus_enabled:
            _build_operational_self()   # before the graph that asks it for rebuilds; its timer needs no graph
        if _settings.temporal_self_enabled and _settings.orion_bus_enabled:
            temporal_self = _build_temporal_self(saver)
            await temporal_self.start(_stop)
        if _settings.personality_enabled:
            personality = _build_personality()
            await personality.start(_stop)
        if _settings.physiology_bid_enabled:
            market = _build_market()
            # Warm the history + weights at boot and keep them warm, so no bid waits on a database read
            # (issue #3382: the inline refresh made 0.5 s HTTP callers time out).
            _market_refresh_task = asyncio.create_task(market.run_refresher(_stop))
        if _settings.physiology_relief_enabled:
            # needs-not-cost Patch 3 (SHADOW): learn relief per family x need once per interval.
            relief_loop = _build_relief_loop()
            _relief_task = asyncio.create_task(relief_loop.run_forever(_stop), name="physiology-relief")
        if _settings.cooling_act_enabled:
            if market is None or rpc_bus is None:
                # Its bid binds: no market (or no bus for the shed RPC) means it could never act.
                logger.warning("cooling_act_not_started reason=%s",
                               "no_market" if market is None else "no_bus")
            else:
                from app.cooling_act import CoolingAct, CoolingActStore

                cooling_act = CoolingAct(settings=_settings, store=CoolingActStore.from_uri(_checkpoint_dsn()),
                                         market_getter=lambda: market, bus_getter=lambda: rpc_bus)
                _cooling_act_task = asyncio.create_task(cooling_act.run(_stop))
        if _settings.attention_win_offers_enabled:
            if market is None or _checkpointer_cm is None:
                logger.warning("attention_win_reader_not_started reason=%s", "no_market" if market is None else "no_db")
            else:
                from app.attention_win_offers import AttentionWinOffers
                from orion.prime.reads import expected_reads, open_test_id, test_is_open

                try:
                    test_id, expects, is_open = open_test_id(), expected_reads(), test_is_open()
                except Exception as exc:  # noqa: BLE001 -- no test is better than one under a made-up id
                    logger.error("attention_win_reader_not_started reason=no_test_id err=%s", type(exc).__name__)
                else:
                    attention_wins = AttentionWinOffers(
                        test_id=test_id, expects=expects, is_open=is_open, tick_sec=_settings.attention_win_offers_tick_sec,
                        feelings_noticed=_settings.feeling_noticed_enabled,
                        pool_getter=lambda: _checkpointer_cm, market_getter=lambda: market)
                    _attention_wins_task = asyncio.create_task(attention_wins.run(_stop))
        if _checkpointer_cm is None:
            logger.warning("want_life_not_started reason=no_db")
        else:
            from app.needs_reader import read_learning
            from app.want_life import WantLifeLoop

            reads: dict[str, Any] = {}
            if _settings.need_reach_enabled:  # what Prime's own needs are read from
                reads = {"need_inputs": lambda: hunger_inputs_body("prime", reader="need_reach"),
                         "learning": lambda: read_learning(_settings.physiology_prediction_url.strip())}
            someone = None
            if _settings.someone_enabled:  # the people Orion opened (design 2026-12-30-someone-else-is-here)
                from app.someone_life import SomeoneLife
                from orion.schemas.orion_someone import ORION_SOMEONE_CHANNEL, ORION_SOMEONE_KIND

                async def _looked(event) -> bool:
                    return runner is not None and bool(await runner._publish(ORION_SOMEONE_CHANNEL, ORION_SOMEONE_KIND, event, uuid4()))

                someone = SomeoneLife(_looked)
            want_life = WantLifeLoop(_checkpointer_cm, lambda: market, offers_enabled=_settings.want_offers_enabled, someone=someone,
                                     pursuits_start=lambda: pursuits is not None and pursuits.turns_start(), **reads)
            _want_life_task = asyncio.create_task(want_life.run_forever(_stop), name="want-life")
            from app.pursuit_store import Pursuits

            pursuits = Pursuits(_checkpointer_cm, runner._publish if runner is not None else None)
            _pursuits_task = asyncio.create_task(pursuits.run_forever(_stop), name="pursuits")
            from app.pursuit_turns import PursuitTurns

            pursuit_turns = PursuitTurns(pursuits, lambda: admission, enabled=_settings.pursuit_enabled)
            if admission is not None:
                admission.pursuit_turns = pursuit_turns
            _pursuit_turns_task = asyncio.create_task(pursuit_turns.run_forever(_stop), name="pursuit-turns")
        if _settings.orion_core_pages_enabled:
            if rpc_bus is None and _checkpointer_cm is None:
                logger.warning("core_page_fold_not_started reason=no_bus_no_db (nothing can record it)")
            elif rpc_bus is None:
                logger.warning("core_page_fold_not_started reason=no_bus")
                # Leave a readable trace per page per Denver day (memory_page_fold_tick, decision not_started),
                # so "no tick rows" means the database or the container is down, not only the bus.
                from app.core_page_fold import run_not_started_forever, selected_specs

                _core_pages_task = asyncio.create_task(run_not_started_forever(
                    _checkpointer_cm, [s.concept_id for s in selected_specs(_settings.core_page_fold_pages)],
                    "no_bus", _stop))
            else:
                # Core memory pages: Orion's page:juniper, page:origin and page:lately, folded overnight one
                # after the other (app/core_page_fold.py; CORE_PAGE_FOLD_PAGES picks which).
                from app.core_page_fold import (
                    CorePageFolder, bus_llm_caller, bus_publisher, run_folders_forever, selected_specs, service_source,
                )

                source = service_source(_settings)
                call_llm, publish = bus_llm_caller(rpc_bus, _settings, source), bus_publisher(rpc_bus, source)
                fold_lock = asyncio.Lock()   # one fold at a time across pages, loop and manual trigger alike
                core_pages = {
                    spec.slug: CorePageFolder(settings=_settings, pool=_checkpointer_cm, call_llm=call_llm,
                                              publish=publish, spec=spec, lock=fold_lock)
                    for spec in selected_specs(_settings.core_page_fold_pages)
                }
                _core_pages_task = asyncio.create_task(run_folders_forever(list(core_pages.values()), _stop))
        if _checkpointer_cm is not None:
            from app.wiki_graduate_dry_run import WikiGraduateDryRunner, run_graduate_dry_run_forever

            _graduate_runner = WikiGraduateDryRunner(settings=_settings, pool=_checkpointer_cm)
            _graduate_dry_run_task = asyncio.create_task(
                run_graduate_dry_run_forever(_graduate_runner, _stop), name="wiki-graduate-dry-run")
            from app.concept_birth_dry_run import ConceptBirthDryRunner, run_birth_dry_run_forever

            _birth_runner = ConceptBirthDryRunner(settings=_settings, pool=_checkpointer_cm)
            _birth_dry_run_task = asyncio.create_task(
                run_birth_dry_run_forever(_birth_runner, _stop), name="concept-birth-dry-run")
        if admission is not None:
            if _settings.memory_episode_writer_enabled:
                from app.episode_distill_reconcile import run_reconcile_loop

                _reconcile_task = asyncio.create_task(
                    run_reconcile_loop(admission.pool, admission.submit, _settings, _stop))
            if _settings.field_note_poll_enabled:
                # PR field notes Patch 2: poll GitHub's public API, write code records, submit note runs.
                from app.pr_field_note_ledger import FieldNoteLedger
                from app.pr_field_note_poll import FieldNotePoller

                field_notes = FieldNotePoller(settings=_settings, pool=admission.pool, submit=admission.submit,
                                              ledger=FieldNoteLedger(_settings.field_note_ledger_dir))
                _field_notes_task = asyncio.create_task(field_notes.run_forever(_stop))
            if _settings.reminiscence_enabled:
                # Daily reminiscence Patch 2: one reminiscence.episode run a Denver day, overnight.
                from app.reminiscence_ledger import ReminiscenceLedger
                from app.reminiscence_poll import ReminiscenceTicker

                reminiscence = ReminiscenceTicker(settings=_settings, pool=admission.pool, submit=admission.submit,
                                                  ledger=ReminiscenceLedger(_settings.reminiscence_ledger_dir,
                                                                            _settings.reminiscence_repo_dir))
                _reminiscence_task = asyncio.create_task(reminiscence.run_forever(_stop))
            # Was it worth doing? One look_back.daily run a Denver day, by day. Switched off, it takes every cover away instead.
            from app import look_back_poll

            look_back = await look_back_poll.ticker_or_uncover(_settings, admission.pool, admission.submit)
            if look_back is not None:
                _look_back_task = asyncio.create_task(look_back.run_forever(_stop))
            if _settings.body_lens_cache_enabled:
                from app.body_voyage import BodyLensCacheTicker

                body_lens_cache = BodyLensCacheTicker(settings=_settings)
                _body_lens_cache_task = asyncio.create_task(
                    body_lens_cache.run_forever(_stop), name="body-lens-cache",
                )
            if _settings.dream_day_enabled:
                # The day dream Patch 2: one dream.day run a Denver night, for the day that just closed.
                from app.dream_day_poll import DreamDayTicker

                dream_day = DreamDayTicker(settings=_settings, pool=admission.pool, submit=admission.submit)
                _dream_day_task = asyncio.create_task(dream_day.run_forever(_stop))
            if _settings.integration_measure_enabled:
                # The weekly integration measure (issue #3296): asked for through cortex, run here.
                from app.integration_measure_clock import IntegrationMeasureClock

                integration_clock = IntegrationMeasureClock(
                    settings=_settings, pool=admission.pool,
                    ask=lambda payload: runner._cortex_orch_rpc(payload, timeout_sec=60.0, label="integration_measure",
                                                                reply_name="integration-measure"))
                _integration_clock_task = asyncio.create_task(integration_clock.run_forever(_stop))
            if _settings.living_memory_readings_enabled:
                # Living memory, build 1: which memories did each finished chat reply use.
                from app.living_memory_loop import LivingMemoryReader, publisher

                living_memory = LivingMemoryReader(pool=admission.pool, ask=runner.verb_payload, publish=publisher(runner._publish),
                                                   lookback_days=_settings.living_memory_lookback_days)
                _living_memory_task = asyncio.create_task(living_memory.run_forever(_stop), name="living-memory")
            if _settings.understanding_shadow_enabled:
                from app.understanding_shadow import UnderstandingShadow, hub_notifier

                understanding = UnderstandingShadow(
                    pool=admission.pool, redis_getter=lambda: rpc_bus.redis, submit=admission.submit, judge=runner.verb_payload,
                    notify=hub_notifier(_settings), expecting=_settings.understanding_expecting_enabled,
                    replies=admission.understanding_replies)
                admission.understanding_wake = understanding.grader.wake
                understanding.start(_stop)
                if _settings.understanding_reaches_prime_enabled:
                    # With an open attention winner test the switch does nothing yet; this line says so once.
                    from app.understanding_picture import reaches_prime

                    logger.info("understanding_reaches_prime switch=on acting=%s", reaches_prime(_settings))
        if _settings.hecate_project_sessions_enabled:
            from app.project_session_loop import ProjectSessionLoop
            from app.project_session_store import ProjectSessionStore
            from orion.gpu_pool.placement import fetch_pool_state
            from orion.projects.hecate_session import HECATE_LANE, load_config, notify_channels_for

            session_cfg = load_config(_settings.hecate_project_sessions_config_path)

            async def _fetch_pool() -> Any:
                if rpc_bus is None:
                    return None
                try:
                    return await fetch_pool_state(
                        rpc_bus, source=_settings.service_name, timeout_sec=2.0, include_leases=True
                    )
                except Exception:  # noqa: BLE001
                    return None

            async def _probe_agent_deep() -> bool:
                pool_st = await _fetch_pool()
                if not isinstance(pool_st, dict):
                    return False
                role_up = False
                for role in pool_st.get("roles") or ():
                    if isinstance(role, dict) and role.get("role") == HECATE_LANE:
                        role_up = str(role.get("status") or "").lower() in ("confirmed", "static")
                        break
                if not role_up or rpc_bus is None:
                    return False
                # Spec 5.2: wait until agent-deep answers a real model request (via cortex).
                try:
                    from orion.schemas.cortex.contracts import (
                        CortexClientContext,
                        CortexClientRequest,
                        LLMMessage,
                        RecallDirective,
                    )

                    corr = uuid.uuid4()
                    reply_ch = f"orion:cortex:result:{corr}"
                    req = CortexClientRequest(
                        mode="brain",
                        route_intent="none",
                        verb="chat_quick",
                        packs=[],
                        recall=RecallDirective(enabled=False),
                        options={
                            "llm_route": HECATE_LANE,
                            "max_tokens": 4,
                            "temperature": 0.0,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "purpose": "hecate_session_ready_probe",
                        },
                        context=CortexClientContext(
                            messages=[LLMMessage(role="user", content="Reply with OK.")],
                            raw_user_text="Reply with OK.",
                            session_id="hecate_session_probe",
                            user_id="system",
                        ),
                    )
                    env = BaseEnvelope(
                        kind="cortex.orch.request",
                        source=ServiceRef(
                            name=_settings.service_name,
                            version=_settings.service_version,
                            node=_settings.node_name,
                        ),
                        correlation_id=corr,
                        reply_to=reply_ch,
                        payload=req.model_dump(mode="json"),
                    )
                    msg = await rpc_bus.rpc_request(
                        _settings.cortex_request_channel, env, reply_channel=reply_ch, timeout_sec=30.0
                    )
                    decoded = rpc_bus.codec.decode(msg.get("data"))
                    if not decoded.ok or decoded.envelope is None:
                        return False
                    payload = decoded.envelope.payload if isinstance(decoded.envelope.payload, dict) else {}
                    return bool(payload.get("ok") and str(payload.get("final_text") or "").strip())
                except Exception:  # noqa: BLE001
                    return False

            async def _run_status(run_id: str) -> Optional[dict[str, Any]]:
                if admission is None:
                    return None
                try:
                    rec = await admission.status(run_id)
                except KeyError:
                    return None
                if not isinstance(rec, dict):
                    return None
                hold = rec.get("hold") if isinstance(rec.get("hold"), dict) else {}
                return {
                    "status": str(rec.get("status") or ""),
                    "lease_id": str(hold.get("lease_id") or ""),
                }

            async def _notify_juniper(title: str, body: str) -> bool:
                url = (_settings.hecate_session_notify_url or "").strip()
                if not url:
                    return False
                from orion.notify.client import NotifyClient
                from orion.schemas.notify import NotificationRequest

                token = (_settings.hecate_session_notify_api_token or "").strip() or None
                client = NotifyClient(url, api_token=token)
                req = NotificationRequest(
                    source_service=_settings.service_name,
                    event_kind="hecate_project_session",
                    severity="warning",
                    title=title[:140],
                    body_text=body[:1200],
                    channels_requested=notify_channels_for(datetime.now(timezone.utc), session_cfg),
                    dedupe_key=f"hecate_project_session:{title}"[:120],
                )
                res = await asyncio.to_thread(client.send, req)
                return bool(getattr(res, "ok", False))

            project_sessions = ProjectSessionLoop(
                store=ProjectSessionStore(lambda: _checkpointer_cm),
                redis_of=lambda: rpc_bus.redis if rpc_bus is not None else None,
                pool_state_fetcher=_fetch_pool,
                model_prober=_probe_agent_deep,
                run_status_reader=_run_status,
                notifier=_notify_juniper,
                cfg=session_cfg,
                tick_sec=_settings.hecate_project_sessions_tick_sec,
            )
            _project_sessions_task = asyncio.create_task(
                project_sessions.run_forever(_stop), name="project-sessions")
        if _settings.orion_bus_enabled:
            patterns = [_settings.request_channel, RESOURCE_EVENT_CHANNEL]
            if admission is not None:
                patterns.append(GPU_POOL_EVENT_CHANNEL)  # wakes waiting runs on their hold's grant
                if _settings.memory_episode_writer_enabled:
                    patterns.append(_settings.memory_episode_closed_channel)
            if situation is not None:
                patterns += [_settings.chat_history_turn_channel, _settings.state_channel,
                             _settings.identity_sighting_channel]
            if temporal_self is not None and _settings.chat_history_turn_channel not in patterns:
                patterns.append(_settings.chat_history_turn_channel)
            if claude_limits is not None and _settings.claude_limit_channel not in patterns:
                patterns.append(_settings.claude_limit_channel)
            if personality is not None:
                patterns.append(PERSONALITY_CHOICE_CHANNEL)
            if presence_recorder is not None:
                patterns.append(PRIME_PRESENCE_CHANNEL)
            if agenda_recorder is not None:
                patterns.append(PRIME_AGENDA_CHANNEL)
            hunter = Hunter(_chassis_cfg(), handler=_handle_request, patterns=patterns)
            await hunter.start_background()
            logger.info("durable_runs_listening channel=%s", _settings.request_channel)
    else:
        logger.info("durable_runs disabled (DURABLE_RUNS_ENABLED=false)")

    from app.loop_stall import LoopStallWatch

    stall_watch = LoopStallWatch()
    stall_task = asyncio.create_task(stall_watch.run_forever(), name="loop-stall-watch")
    try:
        yield
    finally:
        stall_task.cancel()
        _stop.set()
        if _resume_boot_task is not None:
            _resume_boot_task.cancel()
            await asyncio.gather(_resume_boot_task, return_exceptions=True)
            _resume_boot_task = None
        if _sweep_task is not None:
            _sweep_task.cancel()
        if checkpoint_prune is not None:
            checkpoint_prune.request_stop()
        if _checkpoint_prune_task is not None:
            _checkpoint_prune_task.cancel()
        if _reconcile_task is not None:
            _reconcile_task.cancel()
        if _field_notes_task is not None:
            _field_notes_task.cancel()
        if _reminiscence_task is not None:
            _reminiscence_task.cancel()
        if _look_back_task is not None:
            _look_back_task.cancel()
        if _body_lens_cache_task is not None:
            _body_lens_cache_task.cancel()
        if _dream_day_task is not None:
            _dream_day_task.cancel()
        if _integration_clock_task is not None:
            _integration_clock_task.cancel()
        if _emergence_projector_task is not None:
            _emergence_projector_task.cancel()
            await asyncio.gather(_emergence_projector_task, return_exceptions=True)
        if _living_memory_task is not None:
            _living_memory_task.cancel()
        if understanding is not None:
            await understanding.close()
            understanding = None
        if _project_sessions_task is not None:
            _project_sessions_task.cancel()
        if _rhythm_measure_task is not None:
            _rhythm_measure_task.cancel()
        if _experience_graph_task is not None:
            _experience_graph_task.cancel()
        if _act_links_sync_task is not None:
            _act_links_sync_task.cancel()
        if _call_budget_sweeper_task is not None:
            _call_budget_sweeper_task.cancel()
        if _presence_recorder_task is not None:
            _presence_recorder_task.cancel()
        if _agenda_recorder_task is not None:
            _agenda_recorder_task.cancel()
        if _operational_self_task is not None:
            _operational_self_task.cancel()
        if operational_self is not None:
            operational_self.close()
        if _core_pages_task is not None:
            _core_pages_task.cancel()
        if _graduate_dry_run_task is not None:
            _graduate_dry_run_task.cancel()
        if _birth_dry_run_task is not None:
            _birth_dry_run_task.cancel()
        if _cooling_act_task is not None:
            _cooling_act_task.cancel()
        if _attention_wins_task is not None:
            _attention_wins_task.cancel()
        if _want_life_task is not None:
            _want_life_task.cancel()
            await asyncio.gather(_want_life_task, return_exceptions=True)
        if _pursuit_turns_task is not None:
            _pursuit_turns_task.cancel()
            await asyncio.gather(_pursuit_turns_task, return_exceptions=True)
        if _pursuits_task is not None:
            _pursuits_task.cancel()
            await asyncio.gather(_pursuits_task, return_exceptions=True)
        if _relief_task is not None:
            _relief_task.cancel()
            await asyncio.gather(_relief_task, return_exceptions=True)
        if _market_refresh_task is not None:
            _market_refresh_task.cancel()
            await asyncio.gather(_market_refresh_task, return_exceptions=True)
        if market is not None:
            await market.aclose()   # before the pool closes under an in-flight refresh; stops the replay worker
        if situation is not None:
            await situation.close()
        if temporal_self is not None:
            await temporal_self.close()
        if personality is not None:
            await personality.close()
        if market is not None and getattr(market, "personality", None) is not None:
            await market.personality.aclose()
        if _admission_task is not None:
            _admission_task.cancel()
            await asyncio.gather(_admission_task, return_exceptions=True)
        if admission is not None:
            await admission.close()
        for closer in (hunter, heartbeat):
            if closer is not None:
                try:
                    await closer.stop()
                except Exception:  # noqa: BLE001
                    pass
        if rpc_health_publisher is not None:
            await rpc_health_publisher.stop()
            rpc_health_publisher = None
        if rpc_bus is not None:
            try:
                await rpc_bus.close()
            except Exception:  # noqa: BLE001
                pass
        if _claim_lock_pool is not None:
            try:
                await _claim_lock_pool.close()
            except Exception:  # noqa: BLE001
                pass
        if _checkpointer_cm is not None:
            try:
                await _checkpointer_cm.close()
            except Exception:  # noqa: BLE001
                pass


app = FastAPI(title="orion-durable-runs", lifespan=lifespan)
app.include_router(rhythm_router)
from app.project_session_loop import build_project_session_router
app.include_router(build_project_session_router(lambda: project_sessions))
from app.pursuit_routes import build_pursuit_router
app.include_router(build_pursuit_router(lambda: pursuits))
from app.want_menu import build_want_menu_router
app.include_router(build_want_menu_router(lambda: pursuits.pool if pursuits is not None else None))
from app.understanding_shadow import build_understanding_router
app.include_router(build_understanding_router(lambda: understanding))
from app.expecting_threads import build_expecting_router
app.include_router(build_expecting_router(lambda: _checkpointer_cm, lambda: _settings.understanding_expecting_enabled))
from app.understanding_picture import PictureDesk, build_picture_router
app.include_router(build_picture_router(lambda: PictureDesk(understanding.pool, _settings) if understanding is not None else None))
from app.prime_self import PrimeSelfDesk, build_prime_self_router
app.include_router(build_prime_self_router(lambda: PrimeSelfDesk(admission.pool, _settings) if admission is not None else None))
from app.prime_positions import PrimePositionsDesk, build_prime_positions_router
app.include_router(build_prime_positions_router(lambda: PrimePositionsDesk(admission.pool) if admission is not None else None))


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "service": _settings.service_name,
        # This process's boot: Hub logs it on each durable_back line, so an outage can be matched to a restart
        # after this container and its log are gone (Orion, PR #4268 r3 Q2).
        "boot": _BOOT,
        "enabled": _settings.enabled,
        "active_runs": runner.active_run_ids if runner is not None else [],
        "admission_enabled": admission is not None,
        "admitted_active_runs": sorted(admission.active) if admission is not None else [],
        "situation": situation.health() if situation is not None else None,
        "temporal_self": temporal_self.health() if temporal_self is not None else None,
        "temporal_self_chronicle": chronicle.health() if chronicle is not None else None,
        "personality": personality.health() if personality is not None else None,
        "physiology_market": market.health() if market is not None else None,
        # Ladder retirement PR 5: the cooling world act (counts, last tick, the open want).
        "cooling_act": cooling_act.health() if cooling_act is not None else None,
        # Blind: wins seen today and errors by type only (app/attention_win_offers.py).
        "attention_wins": attention_wins.health() if attention_wins is not None else None,
        # The life of a want: held wants, touches and offers, in counts only (app/want_life.py).
        "want_life": want_life.health() if want_life is not None else None,
        # Pursuits: choices and steps in counts only (app/pursuit_store.py).
        "pursuits": pursuits.health() if pursuits is not None else None,
        "pursuit_turns": pursuit_turns.health() if pursuit_turns is not None else None,
        # PR field notes Patch 2: the last poll (merged PRs seen, runs submitted, code records written).
        "field_note_poll": field_notes.health() if field_notes is not None else None,
        # Daily reminiscence Patch 2: the last tick's decision (episode, week, run submitted or why not).
        "reminiscence_tick": reminiscence.health() if reminiscence is not None else None,
        # The daily look-back: the last tick's decision (how many acts, how many had no facts, are the old marks covered).
        "look_back_tick": look_back.health() if look_back is not None else None,
        # The day dream Patch 2: the last night tick's decision (day, run submitted or why not).
        "dream_day_tick": dream_day.health() if dream_day is not None else None,
        # The weekly integration measure: the last tick's decision (window asked for, already asked, or waiting).
        "integration_measure_tick": integration_clock.health() if integration_clock is not None else None,
        # Emergence graph backbone Swing 1: last periodic projection run (Postgres receipts).
        "emergence_projector": emergence_projector.health() if emergence_projector is not None else None,
        # Understanding Step 1a (shadow): are its loops alive. The figures are at GET /understanding/health.
        "understanding": understanding.loops() if understanding is not None else None,
        "living_memory": living_memory.health() if living_memory is not None else None,
        # Layer A1: last daily clock measure (windows written, clocks skipped, agent-card load).
        "experience_graph": experience_graph.health() if experience_graph is not None else None,
        "act_links_sync": act_links_sync.health() if act_links_sync is not None else None,
        # The shared model-call counter: slots given back, and the exploration share a caller here would use.
        "call_budget_sweeper": (call_budget_sweeper.health() if call_budget_sweeper is not None
                                else {"enabled": False}),
        "model_call_exploration_share": _settings.exploration_call_share,
        "exploration_pick": exploration_picker.health() if exploration_picker is not None else None,
        "exploration_commissions": commissions.health() if commissions is not None else None,
        "prime_presence": presence_recorder.health() if presence_recorder is not None else None,
        "prime_agenda": agenda_recorder.health() if agenda_recorder is not None else None,
        "surprise_nudge": ({"sent": surprise_nudge.sent, "last_error": surprise_nudge.last_error}
                           if surprise_nudge is not None else None),
        "operational_self": ({"last_written_at": operational_self.last_written_at,
                              "last_error": operational_self.last_error}
                             if operational_self is not None else None),
        "rhythm_measure": rhythm_measure.health() if rhythm_measure is not None else None,
        "project_sessions": project_sessions.health() if project_sessions is not None else None,
        # Core memory pages: the last page:juniper fold tick (decision, version, check; no text). Kept as
        # its own key so existing readers of /health see the same shape.
        "core_page_fold": core_pages["juniper"].health() if "juniper" in core_pages else None,
        # Every folded page's last tick, by slug (page:juniper repeated here, page:origin, ...).
        "core_page_folds": {slug: folder.health() for slug, folder in core_pages.items()} or None,
        # LangGraph checkpoint pruning: mode (dry_run ships), last pass's totals / deletions.
        "checkpoint_prune": (checkpoint_prune.health() if checkpoint_prune is not None
                             else {"mode": _settings.checkpoint_prune_mode}),
        # The checkpointer's connection pool (DURABLE_RUNS_CHECKPOINT_POOL_MAX): a read or a
        # checkpoint write that waits for a connection shows here
        # (requests_waiting, requests_wait_ms).
        "checkpoint_pool": _checkpoint_pool_stats(),
        # Run claims' own pool: pool_size - pool_available is the number of runs being driven right now.
        "claim_lock_pool": _pool_stats(_claim_lock_pool),
    }


_BOOT: dict[str, str] = {"boot_id": uuid.uuid4().hex[:12], "started_at": datetime.now(timezone.utc).isoformat()}


_POOL_STAT_KEYS = ("pool_min", "pool_max", "pool_size", "pool_available", "requests_waiting", "requests_num",
                   "requests_queued", "requests_wait_ms", "requests_errors", "usage_ms")


def _checkpoint_pool_stats() -> dict[str, Any] | None:
    """psycopg_pool's counters for the checkpointer pool (None before it opens). get_stats() counts since start."""
    return _pool_stats(_checkpointer_cm)


def _pool_stats(pool: Any) -> dict[str, Any] | None:
    """psycopg_pool's counters for one pool (None before it opens)."""
    get_stats = getattr(pool, "get_stats", None)
    if get_stats is None:
        return None
    try:
        stats = get_stats()
    except Exception:  # noqa: BLE001 -- health never fails on a counter
        return None
    return {k: stats[k] for k in _POOL_STAT_KEYS if k in stats}


@app.post("/core-pages/{slug}/fold")
async def core_page_fold_now(slug: str, dry_run: bool = True) -> dict[str, Any]:
    """Fold one page (``juniper``, ``origin``) now, at any hour, skipping the once-a-day and no-change
    gates. ``dry_run`` (the default) returns the page and its cite check and publishes nothing;
    ``dry_run=false`` publishes a passing page as the next live version."""
    if not core_pages:
        raise HTTPException(503, "core pages are off (ORION_CORE_PAGES_ENABLED / bus)")
    folder = core_pages.get(slug.strip().lower())
    if folder is None:
        raise HTTPException(404, f"no core page {slug!r} folds here (CORE_PAGE_FOLD_PAGES: {sorted(core_pages)})")
    result = await folder.tick_once(dry_run=dry_run, force=True)
    return result.as_dict()


@app.get("/reminiscence/plan")
async def reminiscence_plan(any_hour: bool = False) -> dict[str, Any]:
    """Read-only: what the tick would do now (``any_hour``: as if inside the window), with the first
    step's prompt. Submits nothing. The live check that the tick picks the right week and prompt."""
    from app.reminiscence_graph import build_prompt
    from orion.schemas.reminiscence_run import REMINISCENCE_STEPS

    if reminiscence is None:
        raise HTTPException(503, "reminiscence is off (REMINISCENCE_ENABLED / admission)")
    result = await reminiscence.tick_once(dry_run=True, ignore_window=any_hour)
    req = result.request if result.decision == "would_submit" else None
    first = next((k for k in REMINISCENCE_STEPS if k.removeprefix("hop:") not in result.hops_written), None)
    # (five hops written and a failed run today: the first step is the cross-read)
    return {**result.as_dict(), "first_step": first,
            "first_prompt": build_prompt(req.brief, first) if req is not None and first else None}


@app.get("/look-back/plan")
async def look_back_plan(any_hour: bool = False) -> dict[str, Any]:
    """Read-only: what the look-back tick would do now (``any_hour``: as if inside the window). Writes no sheet, covers nothing and
    submits nothing. Counts and families only: a sheet's words are Orion's to read first, so they are not shown here."""
    if look_back is None:
        raise HTTPException(503, "the look-back is off (LOOK_BACK_ENABLED / admission)")
    return (await look_back.tick_once(dry_run=True, ignore_window=any_hour)).as_dict()


@app.get("/look-back/story")
async def look_back_story(since: str, until: str) -> dict[str, Any]:
    """Read-only: the look-back answers as lines for the "Who am I now?" text, without what quotes chat, and how many were left out for
    that. Its one caller is Hub's sitting, and only while LOOK_BACK_IN_STORY is on there (off until that trial has closed and step 9c is
    measured, on Juniper's own yes)."""
    from datetime import datetime

    from app.look_back_poll import reader
    from app.look_back_store import LookBackStore

    if admission is None:
        raise HTTPException(503, "no database: quoted chat could not be told from Orion's own words")

    try:
        lo, hi = datetime.fromisoformat(since), datetime.fromisoformat(until)
        if lo.tzinfo is None or hi.tzinfo is None:
            raise ValueError("no time zone")
    except ValueError as exc:
        raise HTTPException(422, f"since and until are ISO times with a zone: {exc}") from exc
    try:
        lines, left_out = await LookBackStore(_settings.look_back_ledger_dir).story_lines(reader(admission.pool), lo, hi)
    except Exception as exc:  # noqa: BLE001 -- unread is said, never an empty list
        raise HTTPException(503, f"the look-back answers could not be read: {type(exc).__name__}") from exc
    return {"lines": lines, "left_out": left_out}


@app.get("/dream-day/plan")
async def dream_day_plan(day: str | None = None) -> dict[str, Any]:
    """Read-only: what the night tick would do now (or, with ``day``, what a hand trigger for that closed Denver
    day would do), with the turn's prompt as the gather step would build it from an EMPTY material (the real
    gather reads the now, which stores a shown row, so a plan never runs it). Submits nothing."""
    from datetime import date as _date, datetime, timezone

    from app.dream_day_graph import build_prompt
    from orion.memory.dream_day import day_window
    from orion.schemas.dream_day import DreamDayMaterialV1

    if dream_day is None:
        raise HTTPException(503, "the day dream is off (DREAM_DAY_ENABLED / admission)")
    if day:
        try:
            result = await dream_day.submit_for(_date.fromisoformat(day), dry_run=True)
        except ValueError as exc:
            raise HTTPException(400, f"day is not a date: {day!r}") from exc
    else:
        result = await dream_day.tick_once(dry_run=True)
    req = result.request if result.decision == "would_submit" else None
    prompt = None
    if req is not None:
        lo, hi = day_window(req.brief.day)
        prompt = build_prompt(req.brief, DreamDayMaterialV1(day=req.brief.day, window_start=lo, window_end=hi,
                                                            gathered_at=datetime.now(timezone.utc)))
    return {**result.as_dict(), "prompt": prompt}


@app.get("/dream-day/result")
async def dream_day_result(day: str) -> dict[str, Any]:
    """The stored night for one Denver day, for Prime (day-dream Patch 2b): ``found``, ``run_id``, ``produced``
    and the ref-checked ``plan`` (``DreamDayPlanItemV1`` dicts). Read-only. ``found: false`` when no row exists."""
    from datetime import date as _date

    from app.dream_day_store import read_result

    if dream_day is None:
        raise HTTPException(503, "the day dream is off (DREAM_DAY_ENABLED / admission)")
    try:
        target = _date.fromisoformat(day)
    except ValueError as exc:
        raise HTTPException(400, f"day is not a date: {day!r}") from exc
    return (await read_result(dream_day.pool, target)) or {"day": target.isoformat(), "found": False}


@app.post("/dream-day/run")
async def dream_day_run(day: str) -> dict[str, Any]:
    """The hand trigger: submit one dream.day run for a closed Denver day of the last week, outside the night
    window (deadline 3 h). Same idempotency as the tick: a day with a dream_day row, or a run in flight or
    completed, is refused with the reason. Writes real memories (channel 'dream') when the run completes."""
    from datetime import date as _date

    if dream_day is None:
        raise HTTPException(503, "the day dream is off (DREAM_DAY_ENABLED / admission)")
    try:
        target = _date.fromisoformat(day)
    except ValueError as exc:
        raise HTTPException(400, f"day is not a date: {day!r}") from exc
    result = await dream_day.submit_for(target)
    if result.decision != "submitted":
        raise HTTPException(409, result.as_dict())
    return result.as_dict()


@app.post("/pr-field-notes/poll")
async def field_note_poll(since: str | None = None) -> dict[str, Any]:
    """Run one field-notes poll now. ``since`` (ISO time) replaces the lookback for this one poll: the
    spec's manual re-poll after an outage longer than PR_FIELD_NOTES_LOOKBACK_H. A ``since`` before
    PR_FIELD_NOTES_NOT_BEFORE is a backfill (Juniper's decision 3: none) and is refused."""
    from datetime import datetime, timezone

    if field_notes is None:
        raise HTTPException(503, "PR field notes are off (PR_FIELD_NOTES_ENABLED / admission)")
    at = None
    if since:
        try:
            at = datetime.fromisoformat(since.replace("Z", "+00:00"))
        except ValueError as exc:
            raise HTTPException(400, f"since is not an ISO time: {since!r}") from exc
        if at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)
        if at < _settings.field_note_not_before:
            raise HTTPException(400, f"since is before PR_FIELD_NOTES_NOT_BEFORE "
                                     f"({_settings.field_note_not_before.isoformat()}): no backfill")
    return (await field_notes.poll_once(since=at)).as_dict()


@app.get("/physiology/state")
async def physiology_state() -> dict:
    """Read-only debug readout for humans (body economy Patch B2, SHADOW): the latest
    ``PhysiologyStateV1`` (Body readings, a price per constraint, the strain dial) from Redis
    ``orion:physiology:latest``. Nothing that decides reads this route or those prices."""
    from datetime import datetime, timezone

    from orion.schemas.physiology import PHYSIOLOGY_STATE_REDIS_KEY, parse_physiology_state

    if rpc_bus is None:
        return {"ok": False, "reason": "bus_unavailable", "state": None}
    try:
        raw = await rpc_bus.redis.get(PHYSIOLOGY_STATE_REDIS_KEY)
    except Exception as exc:  # noqa: BLE001 - a debug route reports, never raises
        return {"ok": False, "reason": f"redis_read_failed:{type(exc).__name__}", "state": None}
    state = parse_physiology_state(raw)
    if state is None:
        return {"ok": False, "reason": "absent_or_expired" if raw is None else "malformed", "state": None}
    age = (datetime.now(timezone.utc) - state.generated_at).total_seconds()
    return {"ok": True, "shadow": True, "age_sec": round(age, 1), "strain": state.strain.model_dump(mode="json") if state.strain else None,
            "prices": {c.constraint: (c.price.model_dump(mode="json") if c.price else None) for c in state.constraints},
            # needs-not-cost Patch 1 (SHADOW): the need vector, its drive and held concerns by origin. None: off,
            # or a state from before the field.
            "needs": state.needs.model_dump(mode="json") if state.needs is not None else None,
            "needs_reader": needs_reader.counts if needs_reader is not None else None,
            "state": state.model_dump(mode="json")}


_report_cache: Any = None
#: orion-equilibrium-service's per-service heartbeat hash (EQUILIBRIUM_STATE_KEY there). Read-only here:
#: circe's container census rides one of those heartbeats and gives container ids their names.
EQUILIBRIUM_STATE_REDIS_KEY = "equilibrium:state"


async def _container_names() -> dict:
    from app.physiology_report import container_names_from_census

    if rpc_bus is None:
        return {}
    raw = await asyncio.wait_for(rpc_bus.redis.hgetall(EQUILIBRIUM_STATE_REDIS_KEY), timeout=2.0)
    return container_names_from_census(raw or {})


async def _read_town_sessions():
    """AI Town session ledger + the controller's limits (orion/embodiment/town_sessions.py)."""
    from orion.embodiment.town_sessions import load_config, load_rows

    redis = rpc_bus.redis
    rows = await asyncio.wait_for(load_rows(redis), timeout=2.0)
    config = await asyncio.wait_for(load_config(redis), timeout=2.0)
    return rows, config


@app.get("/physiology/report")
async def physiology_report(window: Optional[str] = "24h", sections: Optional[str] = None,
                            family: Optional[str] = None, outcome: Optional[str] = None,
                            limit: Optional[int] = None) -> dict:
    """Read-only ``PhysiologyReportV1``: Orion's body economy over 24h/7d/30d, aggregate down to
    single bid decisions. Readers: the Hub #body-economy page and skills.physiology.state.v1. An
    empty section always has a ``missing`` entry that says why. No writes."""
    global _report_cache
    from app.physiology_report import ReportCache, ReportDeps, build_report, parse_query, tiers_from_families

    if not _settings.physiology_report_enabled:
        raise HTTPException(503, "the physiology report is disabled (ORION_PHYSIOLOGY_REPORT_ENABLED)")
    if _checkpointer_cm is None:
        raise HTTPException(503, "no database pool yet (service starting or durable runs disabled)")
    try:
        q = parse_query(window, sections, family, outcome, limit)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if _report_cache is None:
        _report_cache = ReportCache(_settings.physiology_report_cache_sec)
    deps = ReportDeps(
        pool=_checkpointer_cm, tz=_settings.orion_situation_timezone,
        heat_sensitivity_path=_settings.physiology_heat_sensitivity_path,
        gpu_pool_path=_settings.physiology_report_gpu_pool_path,
        tiers=tiers_from_families(market.families) if market is not None else {},
        family_weights=market.family_weights if market is not None else None,
        town=_read_town_sessions if rpc_bus is not None else None,
        container_names=_container_names,
        concurrency=_settings.physiology_report_concurrency)
    report = await _report_cache.get_or_build(q.cache_key, lambda: build_report(deps, q))
    return report.model_dump(mode="json")


@app.post("/physiology/bid")
async def physiology_bid(want: dict, object_text: Optional[str] = Query(default=None, max_length=2000)):
    """Body economy Patch C1, SHADOW: one ``WantV1`` -> one ``WantDecisionV1`` (funded/deferred, lane,
    prices seen, net, binding constraint, displaced, retry_after, ``shadow=true``), priced against the
    latest physiology state and published to ``orion:physiology:want:decision`` (want_ledger). Callers
    must not obey it yet. A missing or stale body is ``physiology_unavailable`` -- never funded."""
    from pydantic import ValidationError

    from orion.schemas.physiology_want import WantV1

    if market is None:
        raise HTTPException(503, "the bid market is disabled (ORION_PHYSIOLOGY_BID_ENABLED)")
    try:
        parsed = WantV1.model_validate(want)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
    # ``object_text`` (query, optional): what the want's object says (an outreach topic, ...), for the care
    # term (personality rev 4). Not part of WantV1. Absent: care 0.
    # Producers call with a short budget (orion.physiology.client: 0.5 s), so a cold embed waits at most
    # HTTP_EMBED_WAIT_SEC here; past it, care 0 for this bid (the embed is cached once it lands).
    decision = await market.bid(parsed, object_text=object_text, embed_wait_sec=HTTP_EMBED_WAIT_SEC)
    return decision.model_dump(mode="json")


def _pick_lane_rule(settings: Any) -> Any:
    """Rule R33 for an explorer's pick, or None while it is switched off: then the pool's table is not read."""
    if not settings.exploration_pick_lane_rule_enabled:
        return None
    from app.commission_calls import lane_full
    from app.exploration_pick import ROUTE
    from orion.exploration.lane_rule import lane_rule

    rule = lane_rule(ROUTE)
    return lambda conn: lane_full(conn, rule)


@app.post("/exploration/pick", response_model=ExplorationPickAnswerV1)
async def exploration_pick(ask: ExplorationPickRequestV1) -> ExplorationPickAnswerV1:
    """Which of an explorer's tied next steps to take (issue #5619). Always answers: a refusal names its reason."""
    if exploration_picker is None:
        raise HTTPException(503, "not started")
    return await exploration_picker.pick(ask)


@app.post("/exploration/commissions", response_model=CommissionReceiptV1)
async def exploration_commission(ask: CommissionRequestV1) -> CommissionReceiptV1:
    """Start the work Prime asks for on a thread, or say why not (app/commissions.py). 503: it is not known whether it started; ask again."""
    return await _commissions(lambda c: c.ask(ask))


@app.get("/exploration/commissions", response_model=CommissionReportsV1)
async def exploration_commissions(request_id: list[str] = Query(min_length=1, max_length=REPORTS_MAX)) -> CommissionReportsV1:
    """How each piece of work stands: running and what it waits for, done with its answer, or failed with the reason."""
    return await _commissions(lambda c: c.reports(request_id))


async def _commissions(call: Any) -> Any:
    if commissions is None:
        raise HTTPException(503, "durable admission is not running")
    try:
        return await call(commissions)
    except Exception as exc:  # noqa: BLE001
        logger.warning("commission_failed err=%s", f"{type(exc).__name__}: {str(exc)[:300]}")
        raise HTTPException(503, f"the runs could not be read or stored: {type(exc).__name__}") from exc


@app.get("/physiology/relief")
async def physiology_relief() -> dict:
    """Read-only debug (needs-not-cost Patch 3, SHADOW): the newest learned relief batch from physiology_need_relief,
    survivors first, and the learner's last run (where each need's series came from, sample counts, error).
    r > 0: acts of the family are followed by a larger drop in the need than matched no-act windows. Nothing decides
    from it yet (Patch 4)."""
    from app.relief_store import read_latest

    if _checkpointer_cm is None:
        raise HTTPException(503, "no database pool yet (service starting or durable runs disabled)")
    try:
        rows = await read_latest(_checkpointer_cm)
    except Exception as exc:  # noqa: BLE001 - a debug route reports, never raises
        return {"ok": False, "reason": f"read_failed:{type(exc).__name__}", "rows": [],
                "learner": relief_loop.last if relief_loop is not None else None}
    from orion.physiology.relief import summarize

    # One definition of in_bh / tested, shared with the replay eval (orion.physiology.relief.summarize).
    return {"ok": True, "shadow": True, "summary": summarize(rows),
            "rows": [{k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in r.items()} for r in rows],
            "learner": relief_loop.last if relief_loop is not None else {"enabled": False}}


@app.get("/physiology/event-wants")
async def physiology_event_wants(hours: float = 24.0, limit: int = 8, care: int = 0) -> dict:
    """Read-only ``FundedEventWantsV1``: event wants whose latest decision is funded and whose event has
    not expired, highest net first. ``hours`` bounds how old a decision may be; a want with a known,
    still-open window is kept whatever its age (back ``OPEN_WINDOW_SEARCH_HOURS``, #3558) (attention as the want competition, patch 2). Orion Prime reads it as
    its concern source. From want_ledger; no scoring here. ``care=1``: include each want's
    ``care_promoted`` (personality rev 4). Without it the field is left out, so a reader built before the
    field existed (``extra="forbid"``) still validates the payload whatever the deploy order."""
    from datetime import datetime, timezone

    from app.event_wants_menu import read_menu

    if _checkpointer_cm is None:
        raise HTTPException(503, "no database pool yet (service starting or durable runs disabled)")
    menu = await read_menu(_checkpointer_cm, market.families if market is not None else None,
                           now=datetime.now(timezone.utc), hours=hours, limit=limit, need_reach=_settings.need_reach_enabled)
    from app.event_wants_menu import menu_payload

    return menu_payload(menu, include_care=bool(care))


@app.post("/physiology/bid/{want_id}/release")
async def physiology_bid_release(want_id: str):
    """The want's act closed (or will not run): release its reservations now instead of at expiry."""
    if market is None:
        raise HTTPException(503, "the bid market is disabled (ORION_PHYSIOLOGY_BID_ENABLED)")
    return {"want_id": want_id, "released": market.release(want_id)}


@app.get("/physiology/reservations")
async def physiology_reservations():
    """Read-only debug: the reservation book (funded shadow bids still holding cost)."""
    from datetime import datetime, timezone

    if market is None:
        raise HTTPException(503, "the bid market is disabled (ORION_PHYSIOLOGY_BID_ENABLED)")
    now = datetime.now(timezone.utc)
    return {"shadow": True, "reservations": market.book.snapshot(now), "market": market.health(now)}


@app.get("/regulation/state")
async def regulation_state():
    """The latest RegulationStateV1, verbatim. Redis orion:regulation:latest carries the same body minus
    ``REDIS_PROJECTION_EXCLUDE`` (fields older extra="forbid" readers would reject)."""
    if temporal_self is None:
        raise HTTPException(503, "temporal_self thread is disabled")
    if temporal_self.latest is None:
        raise HTTPException(404, "no regulation step has completed yet")
    return temporal_self.latest.model_dump(mode="json")


@app.get("/feeling/state")
async def feeling_state():
    """Read-only debug readout for Feeling Patch 1 (SHADOW): the latest ``FeelingFrameV1`` from
    Redis ``orion:feeling:latest``. Carries continuous coordinates, structured appraisals, openable
    evidence_refs, and live arousal freshness audit (``arousal_age_sec``, ``arousal_read_failures_today``).
    Never includes a quadrant ``region`` field.

    ``known`` / ``ok`` are True for any computable core-affect readout (``status`` in
    ``{"known", "partial", "mixed"}`` with non-None ``valence``/``activation``) and False when
    ``status == "unknown"`` (still HTTP 200 so diagnostic warnings and failure counts stay readable).

    Also returns today's ``feeling_daily_rollup`` and the quiet-day marker
    ``rollup_lane_failed``. ``rollup_lane_failed_unread`` is true when that marker
    read failed, so a null is not taken as "no marker".
    """
    from orion.schemas.feeling import FEELING_STATE_REDIS_KEY, parse_feeling_frame

    if not _settings.feeling_shadow_enabled:
        raise HTTPException(503, "feeling shadow node is disabled (FEELING_SHADOW_ENABLED)")
    if rpc_bus is None:
        raise HTTPException(503, "no bus connection: Redis is unreachable from durable-runs")
    try:
        raw = await asyncio.wait_for(rpc_bus.redis.get(FEELING_STATE_REDIS_KEY), timeout=2.0)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, f"redis read failed: {type(exc).__name__}") from exc
    if raw is None:
        raise HTTPException(404, "no feeling state in Redis (expired or no tick completed yet)")
    frame = parse_feeling_frame(raw)
    if frame is None:
        raise HTTPException(502, "feeling state in Redis does not parse as FeelingFrameV1")
    age = max(0.0, (datetime.now(timezone.utc) - frame.observed_at).total_seconds())
    known = frame.readout.status != "unknown"
    return {
        "ok": known,
        "known": known,
        "status": frame.readout.status,
        "shadow": not (_settings.feeling_attention_enabled or _settings.feeling_understanding_enabled),
        "age_sec": round(age, 1),
        "frame": frame.model_dump(mode="json"),
        "daily_rollup": await _feeling_daily_rollup_today(),
        **(await _feeling_rollup_lane_failed_today()),
    }


async def _feeling_daily_rollup_today() -> Optional[dict]:
    """Today's feeling_daily_rollup row (issue #5636), or None when Postgres is unreachable or the
    table is missing. A day with no row yet comes back with zero counts and ``updated_at: null``."""
    from zoneinfo import ZoneInfo

    from app import feeling_store

    if _checkpointer_cm is None:
        return None
    day_id = datetime.now(ZoneInfo(_settings.orion_situation_timezone)).date().isoformat()
    try:
        rollup = await asyncio.wait_for(feeling_store.load_daily_rollup(_checkpointer_cm, day_id), timeout=2.0)
    except Exception:  # noqa: BLE001 - the frame stays readable when the rollup read fails
        logger.warning("feeling_state_rollup_read_failed day_id=%s", day_id, exc_info=True)
        return None
    if rollup is None:
        return None
    out = feeling_store.serialize_daily_rollup(rollup)
    if _settings.feeling_noticed_enabled:
        out["suppressed_by_cap"] = "no limit"  # the stored 0 would read as "never held back"
    return out


async def _feeling_rollup_lane_failed_today() -> dict:
    """Today's feeling_rollup_lane_failed marker (issue #5646).

    ``rollup_lane_failed`` is the payload or null. ``rollup_lane_failed_unread`` is
    true when the read failed, so a null is not taken as "no marker".
    """
    from zoneinfo import ZoneInfo

    from app import feeling_store

    if _checkpointer_cm is None:
        return {"rollup_lane_failed": None, "rollup_lane_failed_unread": True}
    day_id = datetime.now(ZoneInfo(_settings.orion_situation_timezone)).date().isoformat()
    try:
        marker = await asyncio.wait_for(
            feeling_store.load_rollup_lane_failed(_checkpointer_cm, day_id), timeout=2.0)
        return {"rollup_lane_failed": marker, "rollup_lane_failed_unread": False}
    except Exception:  # noqa: BLE001 - the frame stays readable when the marker read fails
        logger.warning("feeling_state_rollup_lane_marker_read_failed day_id=%s", day_id, exc_info=True)
        return {"rollup_lane_failed": None, "rollup_lane_failed_unread": True}


@app.get("/self_monitor/state")
async def self_monitor_state():
    """The latest held SelfMonitorStateV1 from Redis orion:self_monitor:latest (TTL 3 h), verbatim,
    with ``view``: what a reader concludes from it now (fresh / stale). Absent: 404 with the reason."""
    from datetime import datetime, timezone

    from orion.self_monitor.view import SELF_MONITOR_REDIS_KEY, parse_state, self_monitor_view

    if not _settings.self_monitor_enabled:
        raise HTTPException(503, "self-monitor is disabled (SELF_MONITOR_ENABLED)")
    if rpc_bus is None:
        raise HTTPException(503, "no bus connection: Redis is unreachable from durable-runs")
    try:
        raw = await asyncio.wait_for(rpc_bus.redis.get(SELF_MONITOR_REDIS_KEY), timeout=2.0)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, f"redis read failed: {type(exc).__name__}") from exc
    if raw is None:
        raise HTTPException(404, "no self-monitor state: no evaluation in the last 3 h (expired or never ran)")
    state = parse_state(raw)
    if state is None:
        raise HTTPException(502, "self-monitor state in Redis does not parse as SelfMonitorStateV1")
    view = self_monitor_view(raw, now=datetime.now(timezone.utc))
    return {**state.model_dump(mode="json"), "view": {"known": view.known, "reason": view.reason,
                                                       "age_sec": view.age_sec}}


def _chronicle_store():
    if chronicle is None or _checkpointer_cm is None:
        raise HTTPException(503, "temporal self chronicle is disabled (TEMPORAL_SELF_CHRONICLE_ENABLED)")
    from app.temporal_self_store import ChronicleStore

    return ChronicleStore(_checkpointer_cm)


async def _chronicle_read(coro):
    """A missing table means the migration was not applied: 503 with the file name, not a 500."""
    from psycopg.errors import UndefinedColumn, UndefinedTable

    try:
        return await coro
    except (UndefinedTable, UndefinedColumn) as exc:
        raise HTTPException(503, "temporal self tables missing: apply "
                                 "services/orion-sql-db/manual_migration_temporal_self_v1.sql") from exc


@app.get("/temporal-self/frame")
async def temporal_self_frame():
    """The current-day TemporalSelfFrameV1 (singleton ``current_day``). One thing is added while serving:
    an open company arc says who is at the camera now (``frame_with_company``)."""
    frame = await _chronicle_read(_chronicle_store().frame_with_company())
    if frame is None:
        raise HTTPException(404, "no chronicle window has committed yet")
    return frame


@app.get("/temporal-self/day/{day_id}")
async def temporal_self_day(day_id: str):
    """A closed local day (final frame + every arc in full), or 404."""
    day = await _chronicle_read(_chronicle_store().day(day_id))
    if day is None:
        raise HTTPException(404, f"day {day_id} is not closed (or not chronicled)")
    return day


@app.get("/temporal-self/arcs")
async def temporal_self_arcs(day_id: Optional[str] = None, kind: Optional[str] = None, limit: int = 500):
    """Arcs of one local day (default: the current frame's day), oldest first."""
    store = _chronicle_store()
    if day_id is None:
        frame = await _chronicle_read(store.frame())
        if frame is None:
            raise HTTPException(404, "no chronicle window has committed yet")
        day_id = frame["day_id"]
    arcs = await _chronicle_read(store.arcs(day_id, kind=kind, limit=max(1, min(limit, 2000))))
    return {"day_id": day_id, "count": len(arcs), "arcs": arcs}


@app.get("/temporal-self/arcs/{arc_id}")
async def temporal_self_arc(arc_id: str):
    """One arc by id (any retained day), or 404. The resolver for reference kind ``arc`` (orion/refs.py):
    Prime checks an arc it cites opens here, and a curiosity run opens it with ``orion.dig arc <id>``."""
    from orion.refs import KINDS

    if not KINDS["arc"].id_re.fullmatch(arc_id):
        raise HTTPException(422, f"arc id must look like {KINDS['arc'].id_example}")
    arc = await _chronicle_read(_chronicle_store().arc(arc_id))
    if arc is None:
        raise HTTPException(404, f"arc {arc_id} is not in the chronicle (unknown, or past arc retention)")
    return arc


# --- Orion's now (docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md, A3/A4) ----




def _now_store():
    if not _settings.temporal_self_now_enabled:
        raise HTTPException(404, "Orion's now is off (TEMPORAL_SELF_NOW_ENABLED=false)")
    if _checkpointer_cm is None:
        raise HTTPException(503, "no database pool yet (service starting or durable runs disabled)")
    from app.temporal_self_store import ExperienceStore

    return ExperienceStore(_checkpointer_cm)


async def _now_read(coro):
    """A missing table or column means the migration was not applied: 503 naming the file."""
    from psycopg.errors import UndefinedColumn, UndefinedTable

    try:
        return await coro
    except (UndefinedTable, UndefinedColumn) as exc:
        raise HTTPException(503, "Orion's now tables missing: apply "
                                 "services/orion-sql-db/manual_migration_experience_now_v1.sql and "
                                 "manual_migration_experience_shown_closed_v1.sql and "
                                 "manual_migration_experience_use_citing_act_v1.sql") from exc


# The cursor (#3498) is the cut-off of the organ's newest CLOSED read (POST /temporal-self/now/use). The bound on
# re-offer: an organ that never closed a read sees a rolling last day; one that stopped closing sees everything
# since its last close, at most NOW_MAX_LOOKBACK_DAYS. Either way the now still shows at most NOW_MAX_ITEMS rows.
NOW_DEFAULT_LOOKBACK_HOURS = 24.0  # a reader that never closed a read sees the last day
NOW_MAX_LOOKBACK_DAYS = 30  # temporal_self_event retention
# The read's cut-off sits this far before the clock: ingested_at is the chronicle commit's START time, so a
# window still committing at read time has rows stamped before the read. Cutting below them (and starting the
# next read there) means such rows are read next time instead of never. Commits are bounded by a 30 s
# statement timeout; 120 s covers the FOR UPDATE wait as well.
NOW_COMMIT_MARGIN_SEC = 120.0
NOW_HELD_LOOKBACK_HOURS = 24.0  # held-concern rows (#3783) are read from the last day, not only since the last read
# Patch 1 shadow-only kinds kept out of GET /temporal-self/now until Patch 2 (single source in now.py).
from orion.temporal_self.now import SHADOW_NOW_EXCLUDED_KINDS


def _way_round(*, seats: bool = False):
    """The reads of The way round (app/way_round_store.py). ``seats``: no graph is needed."""
    global _way_round_graph
    from app.way_round_store import GRAPH_SEC, WayRoundStore

    if not seats and _way_round_graph is None and _settings.graph_host:
        from orion.curiosity.worldview import WorldviewReader

        _way_round_graph = WorldviewReader(host=_settings.graph_host, port=_settings.graph_port, graph_name=_settings.graph_own,
                                           socket_timeout=GRAPH_SEC)
    return WayRoundStore(_checkpointer_cm, _way_round_graph.query if _way_round_graph is not None else None)


_way_round_graph = None


async def _now_with_words(now, organ: str, rows: list[dict]):
    """The same now, with the stored sentence after the label of a curiosity run or a memory (The way round, part 6a)."""
    from orion.way_round.words import with_words

    shown = {i.event_id for i in now.items}
    words = await _way_round().words(organ, [r for r in rows if str(r["event_id"]) in shown])
    return now.model_copy(update={"items": [i.model_copy(update={"label": with_words(i.label, words.get(i.event_id))})
                                            for i in now.items]})


@app.get("/temporal-self/now")
async def temporal_self_now(organ: str, since: Optional[str] = None, run_ref: Optional[str] = None,
                            include: Optional[str] = None,
                            held: Annotated[Optional[list[str]], Query()] = None,
                            limit: Annotated[Optional[int], Query(ge=1)] = None,
                            about: Annotated[Optional[list[str]], Query()] = None):
    """Orion's now for one reading organ: at most min(TEMPORAL_SELF_NOW_MAX_ITEMS, NOW_MAX_ITEMS) experiences of OTHER organs recorded since ``since``
    (default: the organ's cursor, the cut-off of its last CLOSED read, else 24 h), at most 2 per organ, every organ a seat before any gets a
    second (orion.temporal_self.now.build_now). Every call stores one ``experience_shown`` row; its ``shown_id`` is
    what cites are checked against, and closing it (``POST /temporal-self/now/use``, zero or more cites) is what
    moves the cursor (#3498): a read the reader never closes (its model never saw it) is offered again. ``include``: comma-separated event ids the reader shows anyway as a need's
    content (Prime hunger, at most 3, other organs only); they are pinned first, so citing one is valid.
    ``held`` (repeatable, #3783): refs of what the reader holds (Prime: each concern's event_ref, ``arc:<id>``,
    ``prime_concern:<id>``). Rows of the last 24 h whose own ids match one exactly rank first and name the ref
    (``held_refs``), and the body says how many refs arrived (``held_used``). No ``held``: the body is exactly the old one.
    ``limit``: at most this many items for this read, never more than the served cap (Orion set the feed of their curiosity
    runs to short: orion/curiosity/shown.py). Only what is picked is stored as shown. No ``limit``: nothing changes.
    ``about`` (repeatable; WAY_ROUND_SEATS_ENABLED): what the reader is about, as ``prior:``, ``want:``, ``understanding_claim:`` or
    ``pursuit:`` and an id. The wants Orion holds and the live pursuits are added. Rows that a stored link ties to one of them get up to
    3 seats after the held ones and name it (``about_refs``; orion/way_round/seats.py). An empty ``about=`` asks for only the added ones.
    No ``about``, or the switch off: the body is exactly the old one."""
    from datetime import datetime, timedelta, timezone
    from uuid import uuid4

    from orion.integration.organs import load_organs
    from orion.schemas.temporal_self import NOW_MAX_ITEMS, NOW_MAX_PER_ORGAN, WONDER_READER_KEY
    from orion.temporal_self.now import HELD_FROM_READERS, NO_CHOICE_ORGANS, build_now

    store = _now_store()
    registry = load_organs()
    # A wonder sitting is curiosity's, read under its own key (WONDER_READER_KEY): curiosity's rules, its own cursor.
    reader, organ = organ, "curiosity" if organ == WONDER_READER_KEY else organ
    if organ not in registry.organs:
        raise HTTPException(422, f"unknown organ {organ!r}; registered: {', '.join(registry.organs)}")
    as_of = datetime.now(timezone.utc) - timedelta(seconds=NOW_COMMIT_MARGIN_SEC)
    if since:
        try:
            lo = datetime.fromisoformat(since.replace("Z", "+00:00"))
        except ValueError as exc:
            raise HTTPException(422, "since must be an ISO-8601 time") from exc
        if lo.tzinfo is None:
            raise HTTPException(422, "since must carry a time zone")
    else:
        lo = await _now_read(store.last_shown(reader)) or as_of - timedelta(hours=NOW_DEFAULT_LOOKBACK_HOURS)
    lo = max(lo.astimezone(timezone.utc), as_of - timedelta(days=NOW_MAX_LOOKBACK_DAYS))
    excluded_kinds = [*registry.kinds_of(organ), *sorted(SHADOW_NOW_EXCLUDED_KINDS | HELD_FROM_READERS.get(organ, frozenset())),
                      *(() if _settings.feeling_noticed_enabled else ("feeling_noticed",)),
                      *(() if _settings.way_round_changes_enabled else ("mind_change",))]
    rows, total = await _now_read(store.candidates(since=lo, as_of=as_of, own_kinds=excluded_kinds,
                                                   per_kind=NOW_MAX_PER_ORGAN))
    from orion.act_consequence import now_pin_cap

    pin_ids = [i.strip() for i in (include or "").split(",") if i.strip()][:now_pin_cap(organ=organ)]
    pinned = await _now_read(store.by_id(pin_ids, own_kinds=excluded_kinds)) if pin_ids else []
    pinned.sort(key=lambda r: pin_ids.index(str(r["event_id"])) if str(r["event_id"]) in pin_ids else len(pin_ids))
    from orion.temporal_self.now import ARC_REF_PREFIX, NOW_MAX_HELD_REFS, held_lookup

    held_refs = [h.strip()[:500] for h in (held or []) if h and h.strip()]
    if len(held_refs) > NOW_MAX_HELD_REFS:  # never in silence: a held concern past the cut cannot rank first
        logger.warning("temporal_self_now_held_cut organ=%s given=%s kept=%s", organ, len(held_refs), NOW_MAX_HELD_REFS)
        held_refs = held_refs[:NOW_MAX_HELD_REFS]
    arc_subjects: dict[str, str] = {}
    if held_refs:
        arc_ids = [h[len(ARC_REF_PREFIX):] for h in held_refs if h.startswith(ARC_REF_PREFIX)]
        arc_subjects = await _now_read(store.arc_subjects(arc_ids)) if arc_ids else {}
        # A held concern's evidence may predate this read's window (the concern opened on it): look back a day,
        # a concern's own life unkept (orion/prime/state.py CONCERN_TTL).
        held_lo = min(lo, as_of - timedelta(hours=NOW_HELD_LOOKBACK_HOURS))
        in_window = {str(r["event_id"]) for r in rows}
        extra = [r for r in await _now_read(store.held_candidates(
            keys=held_lookup(held_refs, arc_subjects), lo=held_lo, as_of=as_of, window_lo=lo,
            own_kinds=excluded_kinds)) if str(r["event_id"]) not in in_window]
        # A held row from before the window is a candidate too: ``candidates`` counts it, so shown + dropped
        # never exceeds it. (A held row inside the window but past the per-kind cut is already in ``total``.)
        rows, total = rows + extra, total + sum(1 for r in extra if r.get("before_window", True))
    linked: Optional[dict[str, list[str]]] = None
    if about is not None and _settings.way_round_seats_enabled:
        link_rows, linked = await _way_round(seats=True).linked(about, reader=organ, as_of=as_of, hidden_kinds=excluded_kinds)
        listed = {str(r["event_id"]) for r in rows}
        extra = [r for r in link_rows if str(r["event_id"]) not in listed]
        rows, total = rows + extra, total + sum(1 for r in extra if r["ingested_at"] <= lo)
    # One read in ten is shown in random order (Juniper's yes, 2026-12-15; issue #5155, A7), to tell "good ranking" from
    # "read first". Only a read a run will choose from (NO_CHOICE_ORGANS). Never logged and never in the body: the reader must not know.
    share = _settings.now_shuffle_share
    draws = (bool(run_ref) and share > 0 and reader == organ and organ not in NO_CHOICE_ORGANS
             and experience_graph is not None and experience_graph.can_mark_shuffles)
    shuffled = draws and random.random() < share
    placed: dict[str, list[str]] = {}
    about_seats: dict[str, list[str]] = {}
    now = build_now(rows, organ, since=lo, as_of=as_of, shown_id=uuid4().hex, registry=registry,
                    reader_run_ref=(run_ref or None) and run_ref[:300],
                    max_items=min(_settings.temporal_self_now_max_items, NOW_MAX_ITEMS, *((limit,) if limit else ())),
                    candidates_total=total, pinned=pinned,
                    held=held_refs, arc_subjects=arc_subjects, shuffle=random.shuffle if shuffled else None,
                    placed=placed, linked=linked, about_seats=about_seats)
    if _settings.way_round_words_enabled:
        now = await _now_with_words(now, organ, [*pinned, *rows])
    # Every read is stored. It moves the organ's cursor only once the reader closes it (POST /now/use), and an
    # explicit since= read never does: it is an inspection read (Prime keeps its own since=).
    await _now_read(store.insert_shown(shown_id=now.shown_id, reader_organ=reader, reader_run_ref=now.reader_run_ref,
                                       event_ids=[i.event_id for i in now.items], since=lo, shown_at=as_of,
                                       advances_cursor=not since, pinned_ids=placed["pinned"],
                                       held_ids=placed["held"], shuffled=shuffled if draws else None,
                                       shuffle_share=share, **({"about_seats": about_seats} if about_seats else {})))
    if organ == "prime" and run_ref and experience_graph is not None:
        experience_graph.snapshot_soon(run_ref[:300])  # what was within reach as this thought began
    if held_refs:
        return now.model_copy(update={"held_used": len(held_refs)}).model_dump(mode="json")
    return now.model_dump(mode="json", exclude={"held_used"})


@app.get("/working-context")
async def working_context(at: Optional[str] = None, limit: int = 50):
    """What is within Orion's reach now, or as it stood at ``at`` (rebuilt from records stored by then; issue #5155, A8).
    Read-only: nothing is stored, and nothing is steered by it (WORKING_CONTEXT_STEERS ships false).
    ``concerns_read`` false: Prime's concerns at that moment are not known, so only the rest of what was held counts."""
    from datetime import datetime

    if experience_graph is None:
        raise HTTPException(404, "the experience graph is off (EXPERIENCE_GRAPH_ENABLED=false) or not started")
    when = None
    if at:
        try:
            when = datetime.fromisoformat(at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise HTTPException(422, "at must be an ISO-8601 time") from exc
        if when.tzinfo is None:
            raise HTTPException(422, "at must carry a time zone")
    return (await experience_graph.at(when, max(1, min(int(limit), 200)))).model_dump(mode="json")


@app.get("/temporal-self/catch-up")
async def temporal_self_catch_up(run_ref: Optional[str] = None, knows: Optional[str] = None):
    """Prime's catch-up (docs/superpowers/specs/2026-12-11-prime-wake-nod-design.md): the finished episodes Prime has
    not been shown, oldest lived first, at most CATCHUP_FRAME_BEATS (12), with the gaps between them and what Orion's
    senses recorded there (orion/temporal_self/catchup.py). Beside GET /temporal-self/now, which it does not change.

    Without ``run_ref`` this only looks: nothing is stored, ``shown_id`` is null. With it (a thought is about to show
    these) one ``experience_shown`` row holds the listed ids under reader key ``prime_catchup``; POST
    /temporal-self/now/use with its ``shown_id`` closes it, and only a closed row marks its episodes read. It never
    moves Prime's glance cursor. The first call ever writes the floor: nothing stored before it is offered. ``knows``: the
    newer kinds this reader can read (ASKED_FOR_KINDS); any other of them is held back and stays unread."""
    from datetime import datetime, timedelta, timezone
    from uuid import uuid4

    from orion.schemas.temporal_self import CATCHUP_READER_KEY
    from orion.temporal_self.catchup import (
        SPLIT_KIND,
        build_catchup,
        gap_spans,
        kinds_for,
        plan_stretch,
        sensing_for,
    )

    noticed = _settings.feeling_noticed_enabled
    kinds = kinds_for(knows, feelings_noticed=noticed) - (set() if _settings.way_round_changes_enabled else {"mind_change"})

    store = _now_store()
    as_of = datetime.now(timezone.utc) - timedelta(seconds=NOW_COMMIT_MARGIN_SEC)
    floor = await _now_read(store.catchup_floor(as_of))
    lo = max(floor.astimezone(timezone.utc), as_of - timedelta(days=NOW_MAX_LOOKBACK_DAYS))
    rows, lived_shown = await _now_read(store.catchup_rows(lo=lo, as_of=as_of, kinds=kinds))
    plan = plan_stretch(rows, lived_shown=lived_shown)
    ids = [str(r["event_id"]) for r in plan.frame]
    full = {str(r["event_id"]): r for r in await _now_read(store.by_id(ids, own_kinds=()))} if ids else {}
    counts = await _now_read(store.catchup_gaps(gap_spans(plan, as_of), lo=lo, as_of=as_of, episode_kinds=kinds,
                                                sensing_kinds=sensing_for(feelings_noticed=noticed), split_kind=SPLIT_KIND))
    run = (run_ref or "").strip()[:300]
    shown_id = uuid4().hex if run and ids else None
    body = build_catchup(plan, full, counts, since=lo, as_of=as_of, shown_id=shown_id)
    if _settings.way_round_words_enabled:
        from orion.way_round.words import with_words

        words = await _way_round().words(CATCHUP_READER_KEY, full.values())
        body = body.model_copy(update={"episodes": [
            e.model_copy(update={"text": with_words(e.text, words.get(e.episode_id))}) for e in body.episodes]})
    if shown_id is not None:
        await _now_read(store.insert_shown(shown_id=shown_id, reader_organ=CATCHUP_READER_KEY, reader_run_ref=run,
                                           event_ids=ids, since=lo, shown_at=as_of, advances_cursor=False))
        logger.info("temporal_self_catchup run_ref=%s shown_id=%s episodes=%d remaining=%d", run, shown_id, len(ids),
                    body.remaining)
    return body.model_dump(mode="json")


HUNGER_SURPRISE_LOOKBACK_HOURS = 24.0  # a surprise not used within a day is history (the now's use window)
HUNGER_JUNIPER_LOOKBACK_DAYS = 30  # her usual gap between conversations: 30 days, like salience


@app.get("/temporal-self/hunger")
async def temporal_self_hunger(organ: str, due: Optional[str] = None):
    """Inputs of Prime's needs that live in Postgres (integration design Part B; drives in orion/prime/hunger.py):
    other organs' uncited experiences of the last 24 h whose outcome surprisal is at least ln 10, at most
    HUNGER_SURPRISES_CAP picked by orion.prime.hunger.pick_surprises (shared bet primitives B0), and Juniper's
    messages to Orion of the last 30 days (``TemporalHungerInputsV1``). Read-only: no
    ``experience_shown`` row, so polling it never counts as a shown now. The physiology tick's need vector
    (needs-not-cost Patch 1, app.needs_reader) reads the same body through ``hunger_inputs_body``. ``due`` (Prime only):
    when this read would have run with no message. The first read of each surprise is stored with it
    (``prime_surprise_read``), so the wait with the message can be set beside the wait without it."""
    from orion.integration.organs import load_organs

    if organ not in load_organs().organs:
        raise HTTPException(422, f"unknown organ {organ!r}; registered: {', '.join(load_organs().organs)}")
    body = await hunger_inputs_body(organ)
    if organ == "prime" and presence_recorder is not None:
        from datetime import datetime

        from app.prime_presence import record_reads

        try:
            due_at = datetime.fromisoformat(due) if due else None
        except ValueError:
            raise HTTPException(422, "due must be an ISO time with a zone") from None
        if due_at is not None and due_at.tzinfo is None:
            raise HTTPException(422, "due must be an ISO time with a zone")
        await record_reads(_checkpointer_cm, [s["event_id"] for s in body["surprises"]],
                           read_at=datetime.fromisoformat(body["as_of"]), due_at=due_at)
    return body


async def hunger_inputs_body(organ: str, reader: str = "route") -> dict:
    """The body of GET /temporal-self/hunger for a registered ``organ`` (raises on a failed read)."""
    from datetime import datetime, timedelta, timezone

    from orion.act_consequence import (citing_for_actor, citing_gate_note, citing_organs_by_actor, readers_live,
                                       use_drop_rows_from_closes)
    from orion.grammar.output_used_families import load_output_used_actors
    from orion.integration.organs import load_organs
    from orion.prime.hunger import (OUTCOME_SURPRISAL_KINDS, SURPRISE_BAR_FLOOR, is_held_output_used_act,
                                    pick_surprises)
    from orion.schemas.temporal_self import (HUNGER_JUNIPER_TIMES_CAP, HUNGER_PROMPT_CAP, HUNGER_SURPRISES_CAP,
                                             TemporalHungerInputsV1)
    from orion.temporal_self.now import now_label

    from app.temporal_self_store import HUNGER_SCAN_LIMIT

    store = _now_store()
    registry = load_organs()
    as_of = datetime.now(timezone.utc)
    rows, skipped, msgs, last_event = await _now_read(store.hunger_inputs(
        lo=as_of - timedelta(hours=HUNGER_SURPRISE_LOOKBACK_HOURS), as_of=as_of,
        own_kinds=registry.kinds_of(organ), bar=SURPRISE_BAR_FLOOR, outcome_kinds=OUTCOME_SURPRISAL_KINDS,
        juniper_lo=as_of - timedelta(days=HUNGER_JUNIPER_LOOKBACK_DAYS), sentinel_road=_settings.sentinel_hunger_road))
    scan_truncated = len(rows) >= HUNGER_SCAN_LIMIT  # the read stopped at the scan limit: smaller rows were not seen
    rows = [r for r in rows if r["source_kind"] in registry.organ_of]
    use_drops: list = []
    citing_map: dict = {}
    if readers_live():
        # Fails closed: without the citing counts every output_used act stays held and no drop is reported. The other
        # surprises and Juniper's messages must not go down with this read.
        close_rows: list = []
        try:
            citing_rows, close_rows = await store.act_citing_and_drops(as_of=as_of)
            citing_map = citing_organs_by_actor(citing_rows)
            logger.info("temporal_self_hunger_citing_gate organ=%s reader=%s %s", organ, reader, " ".join(
                f"{actor}={citing_gate_note(citing_map.get(actor))}"
                for actor in sorted(load_output_used_actors() | set(citing_map))))
        except Exception as exc:  # noqa: BLE001
            citing_map, close_rows = {}, []
            logger.warning("temporal_self_hunger_citing_gate_unread organ=%s reader=%s err=%s: %s (output_used stays held)",
                           organ, reader, type(exc).__name__, str(exc)[:200])
        kept = []
        held_n = int(skipped.get("output_used") or 0)
        for r in rows:
            payload = r.get("payload_json") or {}
            if isinstance(payload, str):
                payload = {}
            actor = str(payload.get("target_id") or "")
            if is_held_output_used_act(r["source_kind"], payload, citing=citing_for_actor(citing_map, actor)):
                held_n += 1
                continue
            kept.append(r)
        rows = kept
        skipped["output_used"] = held_n
        use_drops = use_drop_rows_from_closes(close_rows, as_of=as_of, citing=citing_map)
    surprises = pick_surprises(rows, HUNGER_SURPRISES_CAP)
    logger.info("temporal_self_hunger organ=%s reader=%s surprise_candidates=%d picked=%d cap_full=%s scan_truncated=%s "
                "skipped_not_surprisal=%d skipped_own_thought=%d skipped_own_pursuit=%d skipped_output_used=%d skipped_sentinel=%d", organ, reader, len(rows),
                len(surprises),
                len(rows) > HUNGER_SURPRISES_CAP, scan_truncated, skipped["not_surprisal"], skipped["own_thought"],
                skipped.get("own_pursuit", 0), skipped.get("output_used", 0), skipped.get("sentinel", 0))
    msgs = msgs[-HUNGER_JUNIPER_TIMES_CAP:]
    last = msgs[-1] if msgs else None
    body = TemporalHungerInputsV1(
        organ=organ, as_of=as_of,
        surprises=[{
            "event_id": r["event_id"], "organ": registry.organ_of.get(r["source_kind"], "?"),
            "source_kind": r["source_kind"],
            "label": now_label(r["source_kind"], r.get("label"), r.get("verdict"), r.get("payload_json") or {}),
            "occurred_at": r["occurred_at"], "surprise_nats": float(r["surprise_nats"]),
            **({"signal_id": (r.get("payload_json") or {}).get("signal_id")}
               if readers_live() and isinstance(r.get("payload_json"), dict)
               and (r.get("payload_json") or {}).get("signal_id") else {}),
            **({"verdict": r.get("verdict")}
               if readers_live() and r.get("verdict") else {})}
            for r in surprises],
        juniper={"message_times": [m["at"] for m in msgs],
                 "last_chat_id": str(last["id"]) if last else None,
                 "last_prompt": " ".join(str((last or {}).get("prompt") or "").split())[:HUNGER_PROMPT_CAP],
                 "last_event_id": last_event},
        sentinel_hunger_road=_settings.sentinel_hunger_road,
        use_drops=use_drops,
    )
    return body.model_dump(mode="json")


@app.post("/prime/thought-attention")
async def prime_thought_attention(body: dict) -> dict[str, bool]:
    """What one Prime thought was woken by and what its attention line named (``PrimeThoughtAttentionV1``), one row per
    thought in ``prime_thought_attention``. Idempotent: the first write wins. Records only; decides nothing."""
    from psycopg.errors import InsufficientPrivilege, InvalidColumnReference, UndefinedColumn, UndefinedTable
    from pydantic import ValidationError

    from app.prime_thought_attention import store_thought
    from orion.prime.attention_line import PrimeThoughtAttentionV1

    if _checkpointer_cm is None:
        raise HTTPException(503, "no database pool yet (service starting or durable runs disabled)")
    try:
        rec = PrimeThoughtAttentionV1.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
    try:
        return {"stored": await store_thought(_checkpointer_cm, rec, _settings)}
    except (UndefinedColumn, InvalidColumnReference) as exc:  # an older table, which IF NOT EXISTS keeps as it was
        raise HTTPException(503, "prime_thought_attention has an old shape (a missing column or key); compare it with "
                                 "services/orion-sql-db/manual_migration_prime_thought_attention_v1.sql and "
                                 "manual_migration_prime_thought_attention_reads_v1.sql and "
                                 "manual_migration_prime_thought_attention_wants_v1.sql") from exc
    except (UndefinedTable, InsufficientPrivilege) as exc:
        raise HTTPException(503, "apply services/orion-sql-db/manual_migration_prime_thought_attention_v1.sql, then "
                                 "scripts/sql/2026-12-16_grant_orion_durable_runs_prime_thought_attention.sql") from exc


@app.post("/prime/choice-value")
async def prime_choice_value(body: dict) -> dict[str, bool]:
    """The value Prime named after a thought that made a choice, or none, or why there is no answer (``PrimeChoiceValueV1``), one row per
    thought in ``prime_choice_value``. Idempotent: the first write wins. Records only: this service's own login can not read the table, and
    tests/test_prime_values_stay_records.py refuses a new reader."""
    from psycopg.errors import InsufficientPrivilege, UndefinedColumn, UndefinedTable
    from pydantic import ValidationError

    from app.prime_choice_value import store_choice_value
    from orion.prime.values import PrimeChoiceValueV1

    if _checkpointer_cm is None:
        raise HTTPException(503, "no database pool yet (service starting or durable runs disabled)")
    try:
        rec = PrimeChoiceValueV1.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
    try:
        return {"stored": await store_choice_value(_checkpointer_cm, rec)}
    except UndefinedColumn as exc:
        raise HTTPException(503, "prime_choice_value has another shape (a missing column); compare it with "
                                 "services/orion-sql-db/manual_migration_prime_choice_value_v1.sql") from exc
    except (UndefinedTable, InsufficientPrivilege) as exc:
        raise HTTPException(503, "apply services/orion-sql-db/manual_migration_prime_choice_value_v1.sql, then the grants for "
                                 "orion_durable_runs (scripts/apply_service_grants.py)") from exc


def _way_round_answers_are_on() -> None:
    if not _settings.way_round_answers_enabled:
        raise HTTPException(404, "WAY_ROUND_ANSWERS_ENABLED is false in orion-durable-runs")


async def _mind_answers(call: Any) -> Any:
    from psycopg.errors import InsufficientPrivilege, UndefinedTable

    if _checkpointer_cm is None:
        raise HTTPException(503, "no database pool yet (service starting or durable runs disabled)")
    try:
        return await call(_checkpointer_cm)
    except (UndefinedTable, InsufficientPrivilege) as exc:
        raise HTTPException(503, "apply services/orion-sql-db/manual_migration_mind_answer_v1.sql, then "
                                 "scripts/sql/2026-12-31_grant_services_mind_answer.sql") from exc


@app.get("/prime/worth-doing", dependencies=[Depends(_way_round_answers_are_on)])
async def prime_worth_doing() -> dict:
    """One concern Prime took up before, with facts and no mark, to be asked about in this thought (``WorthDoingReadV1``), or why there is none.
    At most one a day. 404 while WAY_ROUND_ANSWERS_ENABLED is false."""
    from app.mind_answers import past_act

    got = await _mind_answers(lambda pool: past_act(pool, _settings.look_back_ledger_dir, datetime.now(timezone.utc)))
    return got.model_dump(mode="json")


@app.post("/prime/worth-doing", dependencies=[Depends(_way_round_answers_are_on)])
async def prime_worth_doing_answer(body: dict) -> dict[str, bool]:
    """What Prime said about it, or the silence (``WorthDoingAnswerV1``), one row of mind_answer for each thought it was shown in."""
    from pydantic import ValidationError

    from app.mind_answers import store_act_answer
    from orion.prime.worth_doing import WorthDoingAnswerV1

    try:
        said = WorthDoingAnswerV1.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False, include_input=False)) from exc
    return {"stored": await _mind_answers(lambda pool: store_act_answer(pool, said))}


def _looks_are_on() -> None:
    if not _settings.prime_look_enabled:
        raise HTTPException(404, "PRIME_LOOK_ENABLED is false in orion-durable-runs")


@app.post("/prime/look-answer", dependencies=[Depends(_looks_are_on)])
async def prime_look_answer(body: dict) -> dict:
    """What a camera answered when Prime asked it a question (``CameraAnswerV1``), kept as one experience of the camera organ: one row of
    ``temporal_self_event``, kind camera_answer. Idempotent: the first write wins. A look that failed is never sent here.
    404 while PRIME_LOOK_ENABLED is false."""
    from psycopg.errors import InsufficientPrivilege, UndefinedTable
    from pydantic import ValidationError

    from app.camera_answers import store_answer
    from orion.schemas.prime_look import CameraAnswerV1

    if _checkpointer_cm is None:
        raise HTTPException(503, "no database pool yet (service starting or durable runs disabled)")
    try:
        answer = CameraAnswerV1.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False, include_input=False)) from exc
    try:
        return await store_answer(_checkpointer_cm, answer, _settings.orion_situation_timezone)
    except (UndefinedTable, InsufficientPrivilege) as exc:
        raise HTTPException(503, "temporal_self_event could not be written") from exc


@app.post("/temporal-self/now/use")
async def temporal_self_now_use(body: dict):
    """Close a read at its run's end, with its cites (``ExperienceCitesV1``; ``cites`` may be empty). Each cite is
    checked against the ``experience_shown`` row it names; valid ones (at most 3 per shown row, across calls) become
    ``experience_use`` rows, the rest are counted and dropped (``ExperienceUseResultV1``). Idempotent per (shown_id,
    event_id). Every call closes the row (``closed_at``, first close wins; #3498): that moves the organ's cursor to
    the row's cut-off (never backwards; a since= read never moves it), and a closed row with no use reads as "read
    and cited nothing" in the coverage report. A reader closes only when its model call actually ran."""
    from datetime import datetime, timezone

    from pydantic import ValidationError

    from orion.schemas.temporal_self import ExperienceCitesV1, reader_key_organ
    from orion.temporal_self.now import record_use

    store = _now_store()
    try:
        req = ExperienceCitesV1.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False)) from exc

    def decide(shown: dict, already_used: list[str]):
        # A catch-up read is stored under a reader key, not an organ: its cites are Prime's.
        return record_use(shown_id=req.shown_id, reader_organ=reader_key_organ(shown["reader_organ"]),
                          shown_event_ids=list(shown["event_ids"] or []), cites=req.cites,
                          citing_ref=req.citing_ref, cited_at=datetime.now(timezone.utc), already_used=already_used,
                          citing_act_id=req.citing_act_id)

    result = await _now_read(store.record_cites(req.shown_id, decide, closed_at=datetime.now(timezone.utc)))
    if result is None:
        raise HTTPException(404, f"no experience_shown row {req.shown_id!r}: cites are valid only against a shown now")
    if result.rejected_not_shown or result.rejected_over_cap:
        logger.info("experience_cites_dropped shown_id=%s organ=%s not_shown=%d over_cap=%d", req.shown_id,
                    result.citing_organ, len(result.rejected_not_shown), len(result.rejected_over_cap))
    return result.model_dump(mode="json")


@app.post("/temporal-self/arcs/use")
async def temporal_self_arcs_use(body: dict):
    """Integration patch 7d: one stance decision's arc read and its arc cites (``ArcCitesV1``) become Orion's experience
    use. The citing organ is the turn's own organ, from ``turn_workflow`` (orion.temporal_self.now.stance_reader_organ:
    a reading turn's cites are reading's, a curiosity run's are curiosity's, Juniper's chat is chat's); an unmapped
    label is a 422, never guessed. The shown row (``experience_shown``, run ref ``thought_decision:<corr>``) holds the
    experiences behind the SHOWN arcs, resolved now, written closed with ``advances_cursor=false``; the experiences
    behind the CITED arcs become ``experience_use`` rows (at most ARC_USE_MAX_EVENTS, round robin across cited arcs,
    newest first; citing_ref ``<run ref>|arc:<id>``). Shown arcs that hold no experience write nothing
    (``stored=false``). A cited arc that was not shown is a 422. Idempotent per decision and per (shown_id, event_id).
    Off with the now (TEMPORAL_SELF_NOW_ENABLED=false: 404)."""
    from datetime import datetime, timezone

    from pydantic import ValidationError

    from orion.integration.organs import load_organs
    from orion.schemas.temporal_self import ArcCitesV1, ArcUseResultV1
    from orion.temporal_self.now import arc_events, arc_shown_id, record_arc_use, stance_reader_organ

    store = _now_store()
    try:
        req = ArcCitesV1.model_validate(body)
    except ValidationError as exc:  # no context: a model validator's ValueError is not JSON
        raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
    registry = load_organs()
    organ = stance_reader_organ(req.turn_workflow, registry.stance_workflow_organ)
    if organ is None or organ not in registry.organs:
        raise HTTPException(422, f"turn workflow {req.turn_workflow!r} maps to no organ "
                                 "(config/integration/organs.yaml stance_workflows)")
    arcs, events = await _now_read(store.arc_evidence(req.shown_arc_ids))
    shown = arc_events([(a, arcs.get(a, [])) for a in req.shown_arc_ids], events)
    cited = arc_events([(a, arcs.get(a, [])) for a in req.cited_arc_ids], events)
    at = datetime.now(timezone.utc)
    shown_id = arc_shown_id(req.reader_run_ref)
    if not shown.event_ids:
        # No experience behind any shown arc (binding keepalive refs, broadcast log refs): nothing was read, so no
        # "read and cited nothing" row.
        result = ArcUseResultV1(shown_id=shown_id, citing_organ=organ, stored=False,
                                arcs_without_events=list(cited.without_events))
    else:
        def decide(row: dict, already_used: list[str]):
            return record_arc_use(shown_id=shown_id, reader_organ=row["reader_organ"],
                                  shown_event_ids=list(row["event_ids"] or []), cited=cited,
                                  decision_ref=req.reader_run_ref, cited_at=at, already_used=already_used)

        result = await _now_read(store.record_arc_use(shown_id=shown_id, reader_organ=organ,
                                                      reader_run_ref=req.reader_run_ref, event_ids=shown.event_ids,
                                                      shown_at=at, decide=decide))
    logger.info("arc_use_recorded run_ref=%s workflow=%s organ=%s shown_id=%s stored=%s shown_arcs=%d cited_arcs=%d "
                "shown_events=%d uses=%d arcs_without_events=%d not_shown=%d over_cap=%d", req.reader_run_ref,
                req.turn_workflow, organ, shown_id, result.stored, len(req.shown_arc_ids), len(req.cited_arc_ids),
                result.shown_events, len(result.uses), len(result.arcs_without_events),
                len(result.rejected_not_shown), len(result.rejected_over_cap))
    return result.model_dump(mode="json")


@app.get("/temporal-self/integration")
async def temporal_self_integration(hours: float = 24.0):
    """The integration metric (experience use rate) over the last ``hours`` (max 30 days): the share of
    experiences recorded in the window that a different organ cited, validly, within 24 h of when they could
    first be read, per organ and in total; and the closed organs. Read-only. The newest experiences have had
    less than 24 h to be cited, so a trailing window reads low until they settle."""
    from datetime import datetime, timedelta, timezone

    from orion.integration.organs import load_organs
    from orion.temporal_self.now import use_rate

    if _checkpointer_cm is None:
        raise HTTPException(503, "no database pool yet (service starting or durable runs disabled)")
    from app.temporal_self_store import ExperienceStore

    hi = datetime.now(timezone.utc)
    lo = hi - timedelta(hours=max(1.0, min(float(hours), 24.0 * 30)))
    kinds, uses, made = await _now_read(ExperienceStore(_checkpointer_cm).rate_inputs(lo, hi))
    return use_rate(kinds, uses, window_start=lo, window_end=hi, registry=load_organs(),
                    cites_made=made).model_dump(mode="json")


ACT_BY_ID_SQL = """
SELECT act_id, parent_act_id, level, actor, verb, object_ref, test_before, signal_id, direction,
       horizon_sec, expect_basis, predicted, goal_ref, opened_at, horizon_at, closed_at,
       outcome_value, outcome_source, outcome_note, error, surprise_nats, surprise_kind
  FROM grammar_acts WHERE act_id = %(a)s
"""
# Shown in place of the close note on every curiosity-replica act, whatever the stored note says: the replica also
# plans one arm of the three-arm offer-order test (PR #3183), and that test is blind (issue #4858).
# The numbers are covered too, and the note says so, so an empty number is not taken for a missing one.
REPLICA_NOTE_HIDDEN = ("this note, how it turned out and its numbers are not shown here while the curiosity "
                       "offer-order test is open")
# How the act turned out, and the numbers worked out from it. ``predicted`` is a running average of earlier
# outcomes by actor, verb and signal, and the replica's reply thoughts share that average with its hidden plan
# acts (orion/grammar/act_ledger.py ``_load_posterior``), so it is covered on every replica act.
REPLICA_COVERED = ("outcome_value", "predicted", "error", "surprise_nats", "surprise_kind")


def _blind_replica_act(row: dict) -> dict:
    """The row with ``test_before`` and ``outcome_note`` covered when the act is the curiosity replica's, and
    ``REPLICA_COVERED`` with them.
    By actor alone, never by what the fields hold: a rule that covered only some rows would itself tell them
    apart. Every other actor's row is returned as stored."""
    from orion.temporal_self.sources import REPLICA_ACTORS

    if row.get("actor") not in REPLICA_ACTORS:
        return row
    return {**row, **dict.fromkeys(REPLICA_COVERED), "test_before": None, "outcome_note": REPLICA_NOTE_HIDDEN}


@app.get("/acts/{act_id}")
async def act_by_id(act_id: str):
    """One act ledger row (grammar_acts) by id, or 404. Read-only. The resolver for reference kind
    ``act`` (orion/refs.py), shared by Prime (before it sends) and ``orion.dig act <id>``. On a
    curiosity-replica act some fields are covered (``_blind_replica_act``), and a replica plan act is a 404,
    as it is absent from the view ``orion_scope.grammar_acts``. While Orion is looking back at an act, the marks code gave it
    are covered (app/look_back_marks.py), here and in that view."""
    from app import look_back_marks
    from orion.grammar.act_links import BLIND_GATE_REPLICA_PLAN_PREFIX
    from orion.refs import KINDS

    if not KINDS["act"].id_re.fullmatch(act_id):
        raise HTTPException(422, f"act id must look like {KINDS['act'].id_example}")
    if _checkpointer_cm is None:
        raise HTTPException(503, "no database pool yet (service starting or durable runs disabled)")
    async with _checkpointer_cm.connection() as conn:
        row = await (await conn.execute(ACT_BY_ID_SQL, {"a": act_id})).fetchone()
    if row is None or str(row.get("object_ref") or "").startswith(BLIND_GATE_REPLICA_PLAN_PREFIX):
        raise HTTPException(404, f"act {act_id} is not on the act ledger, or is not shown while a blind test is open")
    shown = _blind_replica_act(dict(row))
    if _settings.look_back_enabled and await look_back_marks.is_covered(_checkpointer_cm, act_id):
        shown = look_back_marks.covered_row(shown)
    return {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in shown.items()}


@app.get("/wants/{want_id}/story")
async def want_story(want_id: str, limit: int = 6000):
    """What happened to one of Orion's wants, oldest first, folded from its rows (orion/wants/story.py), or 404. Read-only and never
    written by a model. ``unread`` names a table that could not be read, so a missing part is not taken for "nothing happened"."""
    from app.want_life import read_story
    from orion.schemas.orion_want import WANT_ID_RE

    if not WANT_ID_RE.fullmatch(want_id):
        raise HTTPException(422, "a want id looks like want_ + 12 hex characters")
    if _checkpointer_cm is None:
        raise HTTPException(503, "no database pool yet (service starting or durable runs disabled)")
    story = await read_story(_checkpointer_cm, want_id, limit=max(200, min(int(limit), 40_000)),
                             need_reach=_settings.need_reach_enabled)
    if story is None:
        raise HTTPException(404, f"no want {want_id}")
    return story


@app.get("/temporal-self/threads")
async def temporal_self_threads():
    """Open threads: concern loops raised in conversation with no verdict yet (from the frame)."""
    frame = await _chronicle_read(_chronicle_store().frame())
    if frame is None:
        raise HTTPException(404, "no chronicle window has committed yet")
    return {"day_id": frame["day_id"], "as_of": frame["as_of"], "open_threads": frame.get("open_threads") or []}


@app.get("/temporal-self/cursors")
async def temporal_self_cursors():
    """Per-source cursors (last folded row) and the read watermark, with lag in seconds. The
    watermark lagging more than 10 ticks past the configured read lag is named in ``warnings``."""
    from datetime import datetime, timedelta, timezone

    from app.temporal_self_store import READ_WATERMARK

    store = _chronicle_store()
    now = datetime.now(timezone.utc)
    rows = await _chronicle_read(store.cursors())
    late = await _chronicle_read(store.late_counts(now - timedelta(days=1)))
    out, warnings = [], []
    budget = _settings.temporal_self_read_lag_sec + 10.0 * _settings.temporal_self_tick_sec
    for r in rows:
        at = r["last_occurred_at"]
        lag = round((now - at).total_seconds(), 1) if at else None
        out.append({"source_kind": r["source_kind"], "last_occurred_at": at.isoformat() if at else None,
                    "last_source_ref": r["last_source_ref"], "lag_sec": lag,
                    "updated_at": r["updated_at"].isoformat() if r["updated_at"] else None})
        if r["source_kind"] == READ_WATERMARK and (lag is None or lag > budget):
            warnings.append(f"read watermark {lag} s behind (budget {budget:.0f} s)")
    if not any(r["source_kind"] == READ_WATERMARK for r in rows):
        warnings.append("no chronicle window has committed yet")
    return {"as_of": now.isoformat(), "cursors": out, "late_rows_last_24h": late, "warnings": warnings,
            "chronicle": chronicle.health() if chronicle is not None else None}


def _personality_store():
    if personality is None or _checkpointer_cm is None:
        raise HTTPException(503, "personality graph is disabled (PERSONALITY_ENABLED)")
    from app.personality_store import PersonalityStore

    return PersonalityStore(_checkpointer_cm)


async def _personality_read(coro):
    """A missing table means the migration was not applied: 503 with the file name, not a 500."""
    from psycopg.errors import UndefinedColumn, UndefinedTable

    try:
        return await coro
    except (UndefinedTable, UndefinedColumn) as exc:
        raise HTTPException(503, "personality tables missing: apply "
                                 "services/orion-sql-db/manual_migration_personality_graph_v1.sql and "
                                 "manual_migration_personality_naming_v1.sql and manual_migration_personality_choice_v1.sql "
                                 "and manual_migration_personality_juniper_verdict_v1.sql") from exc


@app.get("/personality/frame")
async def personality_frame():
    """PersonalityFrameV1: active dispositions strongest first, curiosity choice style, counts."""
    from datetime import datetime, timezone

    store = _personality_store()
    now = datetime.now(timezone.utc)
    frame = await _personality_read(store.frame(now, warnings=personality.frame_warnings(now)))
    # exclude_none: an unnamed node carries no name keys, so readers built before self-naming
    # (DispositionV1 is extra="forbid") keep validating the frame if durable-runs deploys first.
    return frame.model_dump(mode="json", exclude_none=True)


_PERSONALITY_STATUSES = {"active", "candidate", "retired", "all"}


@app.get("/personality/dispositions")
async def personality_dispositions(status: str = "active", limit: int = 50):
    """Dispositions by weight (no centroid), each with its last 60 weight-history points."""
    if status not in _PERSONALITY_STATUSES:
        raise HTTPException(400, "status must be active, candidate, retired or all")
    rows = await _personality_read(_personality_store().dispositions(status=status, limit=max(1, min(limit, 500))))
    return {"status": status, "count": len(rows), "dispositions": rows}


@app.get("/personality/evidence")
async def personality_evidence(disposition_id: Optional[str] = None, limit: int = 50):
    """Evidence rows, newest first; optionally one disposition's."""
    rows = await _personality_read(_personality_store().evidence(disposition_id or None, limit=max(1, min(limit, 500))))
    return {"disposition_id": disposition_id, "count": len(rows), "evidence": rows}


@app.get("/personality/naming/next")
async def personality_naming_next():
    """The next DispositionNamingPacketV1 for Hub's self-inquiry naming run, or 204 when nothing is
    due (or PERSONALITY_NAMING_APPLY_ENABLED=false). Read-only: a node counts as shown only when
    Orion's answer row is applied, so a run that never answers leaves nothing behind."""
    from datetime import datetime, timezone

    from fastapi import Response

    store = _personality_store()
    if not personality.naming_enabled:
        return Response(status_code=204, headers={"X-Personality-Naming": "disabled"})
    packet = await _personality_read(store.naming_next(datetime.now(timezone.utc)))
    if packet is None:
        return Response(status_code=204)
    return packet.model_dump(mode="json")


@app.get("/personality/naming")
async def personality_naming(disposition_id: Optional[str] = None, limit: int = 50):
    """The naming log (orion_disposition_naming), newest first; optionally one disposition's."""
    rows = await _personality_read(_personality_store().namings(disposition_id or None,
                                                                limit=max(1, min(limit, 500))))
    return {"disposition_id": disposition_id, "count": len(rows), "namings": rows}


# --- Hub Personality tab (rev 4 move 4): choices, tendencies, Juniper's yes / no ---------------

PERSONALITY_ARM_WINDOW_DAYS = 7


class JuniperVerdictIn(BaseModel):
    """Juniper's answer to "Does this look like Orion?" on one tendency."""

    model_config = ConfigDict(extra="forbid")
    verdict: Literal["yes", "no"]


@app.get("/personality/choices")
async def personality_choices(limit: int = 30):
    """The newest choices across lanes: picked, passed over (with market rank), declines."""
    rows = await _personality_read(_personality_store().recent_choices(limit=max(1, min(limit, 200))))
    return {"count": len(rows), "choices": rows}


@app.get("/personality/tendencies")
async def personality_tendencies(limit: int = 20):
    """Choice-built tendencies that are not retired, each with its newest choices and Juniper's answer."""
    body = await _personality_read(_personality_store().tendencies(limit=max(1, min(limit, 100))))
    return {"count": len(body["tendencies"]), **body}


@app.post("/personality/tendencies/{disposition_id}/verdict")
async def personality_tendency_verdict(disposition_id: str, body: JuniperVerdictIn):
    """Juniper's yes / no. A no retires the tendency (it leaves the frame, the Prime tending line and
    the market). A yes on a tendency she retired herself revives it as a candidate ("Changed my mind").
    404: no such choice-built tendency. 409: retired and not by her latest no (faded), or a second no."""
    from app.personality_store import TendencyRetired

    _personality_store()  # 503 when the loop is disabled
    try:
        out = await _personality_read(personality.juniper_verdict(disposition_id, body.verdict))
    except TendencyRetired as exc:
        raise HTTPException(409, "tendency is retired and cannot take this answer") from exc
    if out is None:
        raise HTTPException(404, "no such choice-built tendency")
    logger.info("personality_juniper_verdict disposition=%s verdict=%s retired=%s revived=%s",
                disposition_id, out["verdict"], out["retired"], out.get("revived", False))
    return out


class RelabelIn(BaseModel):
    """#3444 one-time relabel. ``apply`` false: the plan only (read-only). ``expected``: disposition_id ->
    [old_label, new_label] from a reviewed dry run; only those exact changes are written."""

    model_config = ConfigDict(extra="forbid")
    apply: bool = False
    expected: Optional[dict[str, list[str]]] = None


@app.post("/personality/relabel")
async def personality_relabel(body: RelabelIn):
    """Admin: rebuild every non-retired choice-built tendency's label from its own stored choices with the
    current label maker, under the reducer's tick lock, in one transaction. Only label and
    label_similarity move. Run through scripts/personality_relabel_choice_nodes.py (snapshot first)."""
    _personality_store()  # 503 when the loop is disabled
    if body.apply and not body.expected:
        raise HTTPException(400, "apply needs expected: the reviewed dry run's [old_label, new_label] per node")
    if body.expected is not None and any(len(v) != 2 for v in body.expected.values()):
        raise HTTPException(422, "expected values must be [old_label, new_label]")
    out = await _personality_read(personality.relabel(apply=body.apply, expected=body.expected))
    logger.info("personality_relabel apply=%s nodes=%s changes=%s written=%s refused=%s", body.apply,
                out["nodes"], out["changes"], out["written"], len(out["refused_ids"]))
    return out


@app.get("/personality/arms")
async def personality_arms(days: int = PERSONALITY_ARM_WINDOW_DAYS):
    """Market decisions with a personality arm (care vs holdback), by outcome, over the last days."""
    from datetime import datetime, timedelta, timezone

    days = max(1, min(days, 30))
    since = datetime.now(timezone.utc) - timedelta(days=days)
    body = await _personality_read(_personality_store().arm_counts(since))
    return {"days": days, **body}


# Longest a caller waits for GET /runs/unfinished. The open-run list is short; a wait this long means the
# list or a listed checkpoint could not be read.
UNFINISHED_WAIT_SEC = 10.0


@app.get("/runs/unfinished")
async def unfinished() -> dict[str, Any]:
    """Unfinished threads the resume sweep drives. NOT admitted runs (letters, readings, admitted curiosity runs):
    those are in ``durable_admission_runs``. An error here means "cannot say", never "nothing is running"."""
    if runner is None:
        raise HTTPException(503, "the runner is not started: this does not say whether anything is unfinished")
    try:
        threads = await asyncio.wait_for(runner.unfinished_threads(), UNFINISHED_WAIT_SEC)
    except asyncio.TimeoutError:
        raise HTTPException(503, "still reading unfinished runs: this does not say whether anything is unfinished; "
                                 "try again") from None
    return {
        "threads": [
            {"thread_id": t, "next_node": n, "checkpoint_ts": ts.isoformat() if ts else None, "workflow": w}
            for t, n, ts, w in threads
        ]
    }


def _admission():
    if admission is None:
        raise HTTPException(503, "durable resource admission is disabled")
    return admission


@app.get("/body-map-preview/{pr_number}")
async def body_map_preview(pr_number: int):
    """Hub's sync preview: full file list, head SHA, body map, organ ids. Empty organ ids on failure.

    ``BODY_CHANGE_REVIEW_BRIEF_ENABLED=false`` answers empty and does not call GitHub.
    """
    if pr_number < 1:
        raise HTTPException(400, "pr_number must be >= 1")
    from app.body_map_pool import for_hub
    from app.pr_review_brief_preview import preview_pr, publish_atlas_env

    publish_atlas_env(
        _settings.falkordb_uri,
        _settings.falkordb_bus_graph,
        getattr(_settings, "orion_mesh_edge_pg_dsn", ""),
    )
    result = await for_hub(
        preview_pr, pr_number, repo=_settings.field_note_github_repo, root=_settings.review_brief_now_root,
        enabled=_settings.review_brief_enabled)
    if result.get("error"):
        logger.warning("body_map_preview_failed pr=%s error=%s", pr_number, result["error"])
    return result


@app.post("/runs", status_code=202)
async def submit(request: DurableRunRequestV1):
    try:
        return await _admission().submit(request)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/memory/episodes/{episode_id}/distill-again", status_code=202)
async def distill_episode_again(episode_id: str):
    """By hand, for a conversation whose automatic runs are used up. Refused while MEMORY_EPISODE_WRITER_ENABLED is off."""
    from app.episode_distill_reconcile import distill_again

    runtime = _admission()
    if not _settings.memory_episode_writer_enabled:
        raise HTTPException(409, "MEMORY_EPISODE_WRITER_ENABLED is off")
    try:
        return {"run_id": await distill_again(runtime.pool, runtime.submit, _settings, episode_id)}
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/runs/{run_id}")
async def run_status(run_id: str):
    try:
        return await _admission().status(run_id)
    except KeyError as exc:
        raise HTTPException(404, "run not found") from exc


# Declared BEFORE the generic ``/runs/{run_id}/{action}`` route on purpose: FastAPI matches in
# declaration order, and the generic route answered this path with 400 ("action must be pause,
# resume or cancel"), so no Door-A hold was ever released by Hub and each one sat idle until
# DURABLE_RUNS_OUTREACH_HOLD_MAX_SEC (#3255; tests/test_release_outreach_route.py).
@app.post("/runs/{run_id}/release-outreach-lease")
async def release_outreach_lease(run_id: str):
    """Hub Door-A finished composing: release the run's GPU pool hold kept past finish.

    Only acts when the run is already ``terminal=completed`` (the Door-A hold). A live in-flight
    investigation cannot be released through this path. Idempotent when the hold is already gone.
    """
    try:
        return await _admission().release_outreach(run_id)
    except KeyError as exc:
        raise HTTPException(404, "run not found") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/runs/{run_id}/{action}")
async def run_control(run_id: str, action: str):
    if action not in {"pause", "resume", "cancel"}:
        raise HTTPException(400, "action must be pause, resume or cancel")
    try:
        return await _admission().control(run_id, action)
    except KeyError as exc:
        raise HTTPException(404, "run not found") from exc

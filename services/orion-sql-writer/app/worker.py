# services/orion-sql-writer/app/worker.py
from __future__ import annotations

from orion.schemas.town_sim import TownSimPredictionScoreV1, TownSimSceneResolvedV1, TownSimStoredV1
from orion.schemas.physical_body import PhysicalBodyOutcomeV1, PhysicalBodyStateV1
from orion.schemas.physical_body_roam import BodyRoamDecisionV1, PhysicalBodyRoamSegmentV1

import asyncio
import concurrent.futures
import json
import logging
import os
import time
import uuid
from collections import deque
from copy import deepcopy
from datetime import date, datetime, timezone
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple, Type

from sqlalchemy import func, inspect, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.types import DateTime, String, Text
from sqlalchemy.exc import IntegrityError
from pydantic import BaseModel

from app.settings import settings
from app.db import get_session, remove_session, session_factory
from app.models import (
    TownSimSceneSQL,
    TownSimPredictionSQL,
    EmbodiedActionSQL,
    EmbodiedBodyEventSQL,
    EmbodiedRoamSegmentSQL,
    BodyRoamDecisionSQL,
    BiometricsTelemetry,
    BiometricsClusterSQL,
    PowerIntentSettledSQL,
    CabinetAmbientSpikeSQL,
    HomeCoolingSampleSQL,
    OfficeEnvSampleSQL,
    ClosetEnvSampleSQL,
    EnergyBillActualSQL,
    EnergyBillForecastSQL,
    EnergyCostAccruedSQL,
    EnergyImporterStatusSQL,
    EnergyReconcileSQL,
    EnergyRunCostSQL,
    EnergyStakesSnapshotSQL,
    EnergyUsageIntervalSQL,
    BiometricsSummarySQL,
    BiometricsInductionSQL,
    CausalGeometrySnapshotSQL,
    BusTrafficRollupSQL,
    BusTractSQL,
    MindAtlasWindowSQL,
    WholeBodyStructureSQL,
    HeartbeatSeatRollupSQL,
    FieldGoalEpisodeSQL,
    ChatHistoryLogSQL,
    AitownChatHistoryLogSQL,
    ChatGptLogSQL,
    ChatGptMessageSQL,
    ChatGptImportRunSQL,
    ChatGptConversationSQL,
    ChatGptDerivedExampleSQL,
    ChatMessageSQL,
    ChatReplyRefusalSQL,
    ChatResponseFeedbackSQL,
    CollapseEnrichment,
    CollapseMirror,
    MetacogEntry,
    RepairPressureAppraisalLog,
    Dream,
    SparkIntrospectionLogSQL,
    SparkTelemetrySQL,
    BusFallbackLog,
    CognitionTraceSQL,
    ThoughtDecisionSQL,
    MetacognitionTickSQL,
    MetacogTriggerSQL,
    MetacognitiveTraceSQL,
    NotificationRequestDB,
    NotificationReceiptDB,
    RecipientProfileDB,
    NotificationPreferenceDB,
    JournalEntrySQL,
    AttentionSchemaSQL,
    CuriosityPeerBriefSQL,
    CuriosityHopReadingSQL,
    DurableRunStateSQL,
    GpuPoolEventSQL,
    GpuPoolStateSQL,
    PhysiologyStateSQL,
    WantLedgerSQL,
    OrionDockerCallSQL,
    OrionHostReachCensusSQL,
    LadderWatchRunSQL,
    OrionProjectSQL,
    OrionProjectIdeaSQL,
    OrionProjectChoiceSQL,
    OrionWantEventSQL,
    OrionWantTouchMarkSQL,
    OrionTurnStepSQL,
    ClaudeToolCallLogSQL,
    LlmCallUsageSQL,
    TransportBaselineHourlySQL,
    SelfSignalHourSQL,
    SelfSignalOutcomeAssociationSQL,
    ChatStanceBeliefLogSQL,
    SelfConceptHistorySQL,
    DispositionNamingSQL,
    SelfSenseEvalLogSQL,
    SocialRoomTurnSQL,
    ExternalRoomMessageSQL,
    ExternalRoomParticipantSQL,
    EndogenousRuntimeRecordSQL,
    EndogenousRuntimeAuditSQL,
    CalibrationProfileAuditSQL,
    JournalEntryIndexSQL,
    EvidenceUnitSQL,
    WorldPulseClaimSQL,
    WorldPulseArticleClusterSQL,
    WorldPulseArticleSQL,
    WorldPulseContextCapsuleSQL,
    WorldPulseDigestItemSQL,
    WorldPulseDigestSQL,
    WorldPulseEntitySQL,
    WorldPulseEventSQL,
    WorldPulseHubMessageSQL,
    WorldPulseLearningDeltaSQL,
    WorldPulsePublishStatusSQL,
    WorldPulseRunSQL,
    WorldPulseSituationBriefSQL,
    WorldPulseSituationChangeSQL,
    WorldPulseWorthReadingSQL,
    WorldPulseWorthWatchingSQL,
    MindRunSQL,
    VisionEventSQL,
    VisionSceneInventorySQL,
    ActionOutcomeSQL,
    DevEconomicsLedgerSQL,
    DocSemanticDriftSQL,
    JuniperAffectiveStateSQL,
    JuniperMultimodalAffectSQL,
    GrammarEventSQL,
    EquilibriumServiceTransitionSQL,
    HarnessTurnTraceSQL,
    CockpitTurnSightingSQL,
)
from app.harness_turn_trace_persist import upsert_harness_turn_trace
from app import physical_body_persist
from app import body_roam_persist
from app.cockpit_turn_sighting_persist import append_cockpit_hop
from orion.autonomy.models import ActionOutcomeEmitV1
from orion.evidence_index import build_evidence_units
from orion.schemas.attention_schema import AttentionSchemaV1
from orion.schemas.curiosity_peer import PeerBriefV1
from orion.schemas.curiosity_supervisor import HopReadingV1
from orion.schemas.durable_run import DurableRunStateV1
from orion.schemas.gpu_pool import GpuPoolEventV1, GpuPoolStateV1
from app.models.gpu_pool_state import state_history_row
from app.models.physiology_state import physiology_state_row
from orion.schemas.physiology import PhysiologyStateV1
from app.models.want_ledger import want_ledger_row
from app.models.orion_record import (
    orion_docker_call_row,
    orion_host_reach_census_row,
    orion_turn_step_row,
)
from app.models.orion_project import orion_project_row, prepare_project_write
from app.models.orion_project_shelf import (
    orion_project_choice_row, orion_project_idea_row, prepare_idea_write,
)
from app.models.orion_want import orion_want_event_row, orion_want_touch_mark_row
from app.models.ladder_watch import ladder_watch_run_row
from orion.schemas.docker_door import DockerDoorCallV1, HostReachCensusV1
from orion.schemas.ladder_watch import LadderWatchRunV1
from orion.schemas.orion_project import OrionProjectV1
from orion.schemas.orion_project_shelf import OrionProjectChoiceV1, OrionProjectIdeaV1
from orion.schemas.orion_want import OrionWantEventV1, OrionWantTouchMarkV1
from orion.schemas.harness_finalize import HarnessRunStepV1
from orion.schemas.physiology_want import WantDecisionV1
from orion.schemas.llm_call_usage import LlmCallUsageV1
from orion.schemas.telemetry.transport_baseline_hourly import TransportBaselineHourlyV1
from orion.schemas.self_signal_outcome import SelfSignalHourV1, SelfSignalOutcomeAssociationV1
from orion.schemas.chat_stance_belief import ChatStanceBeliefLogV1
from orion.schemas.self_concept_history import SelfConceptHistoryV1
from orion.schemas.claude_tools import ClaudeToolCallV1
from orion.schemas.personality import DispositionNamingV1
from orion.schemas.self_sense import SelfSenseEvalV1

from orion.core.bus.bus_service_chassis import ChassisConfig, Hunter
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.resilience import publish_with_reconnect
from orion.journaler import (
    JOURNAL_CREATED_KIND,
    JOURNAL_WRITE_KIND,
    JournalEntryWriteV1,
    JournalTriggerV1,
    build_created_event_payload,
    build_journal_entry_index_payload,
)
from orion.schemas.chat_stance import ChatStanceBrief
from orion.schemas.dev_economics import DevEconomicsLedgerV1
from orion.schemas.doc_semantic_drift import DocSemanticDriftV1
from orion.schemas.affective_state import JuniperAffectiveStateV1
from orion.schemas.affectgpt import JuniperMultimodalAffectV1

from app.route_coverage import log_route_coverage, log_unknown_route_targets

# Shared schemas
from orion.schemas.collapse_mirror import CollapseMirrorEntry, CollapseMirrorStoredV1
from orion.schemas.metacog_entry import MetacogEntryV1
from orion.schemas.repair_pressure_appraisal import RepairPressureAppraisalV1
from orion.schemas.telemetry.meta_tags import MetaTagsPayload
from orion.schemas.power import PowerIntentSettledV1
from orion.schemas.telemetry.cabinet_ambient_spike import CabinetAmbientSpikeV1
from orion.schemas.telemetry.home_cooling import HomeCoolingSampleV1
from orion.schemas.telemetry.office_env import OfficeEnvSampleV1
from orion.schemas.telemetry.closet_env import ClosetEnvSampleV1
from orion.schemas.energy import (
    EnergyBillActualV1,
    EnergyBillForecastV1,
    EnergyCostAccruedV1,
    EnergyImporterStatusV1,
    EnergyReconcileV1,
    EnergyRunCostEstimatedV1,
    EnergyStakesSnapshotV1,
    EnergyUsageIntervalV1,
)
from app.energy_persist import ENERGY_UPSERTS
from orion.schemas.telemetry.biometrics import (
    BiometricsPayload,
    BiometricsSummaryV1,
    BiometricsInductionV1,
    BiometricsClusterV1,
)
from orion.schemas.causal_geometry import (
    CausalGeometrySnapshotV1,
    CausalGeometrySnapshotV2,
    WholeBodyStructureV1,
)
from orion.schemas.bus_traffic import BUS_TRACT_BATCH_KIND, BusTractBatchV1, BusTrafficRollupV1
from orion.schemas.mind_atlas import MIND_ATLAS_BATCH_KIND, MindAtlasBatchV1
from app.tract_persist import write_tract_batch
from app.mind_atlas_persist import write_mind_atlas_batch
from app import chat_thread_fix, living_memory_persist
from orion.schemas.heartbeat_seat_rollup import HeartbeatSeatRollupV1
from orion.schemas.field_goal import FieldGoalProvenanceV1
from orion.schemas.telemetry.dream import DreamRequest, DreamResultV1
from orion.schemas.telemetry.cognition_trace import CognitionTracePayload
from orion.schemas.thought import ThoughtEventV1
from orion.schemas.cockpit_sighting import CockpitHopV1
from orion.schemas.chat_history import ChatHistoryMessageV1
from orion.schemas.room_claude import is_help_reply
from orion.schemas.chat_response_feedback import ChatResponseFeedbackV1
from orion.schemas.chat_gpt_log import (
    ChatGptConversationV1,
    ChatGptDerivedExampleV1,
    ChatGptImportRunV1,
    ChatGptLogTurnV1,
    ChatGptMessageV1,
)
from orion.schemas.chat_response_feedback import ChatResponseFeedbackV1
from orion.schemas.memory_consolidation import (
    MEMORY_TURN_PERSISTED_KIND,
    ChatHistorySparkMetaPatchV1,
    MemoryTurnPersistedV1,
)
from orion.schemas.social_chat import SocialRoomTurnStoredV1, SocialRoomTurnV1
from orion.schemas.social_bridge import (
    ExternalRoomMessageV1,
    ExternalRoomParticipantV1,
    ExternalRoomPostResultV1,
    ExternalRoomTurnSkippedV1,
)
from orion.schemas.telemetry.metacognition import MetacognitionTickV1
from orion.schemas.telemetry.metacog_trigger import MetacogTriggerV1
from orion.schemas.metacognitive_trace import MetacognitiveTraceV1
from orion.core.schemas.endogenous_runtime import EndogenousRuntimeExecutionRecordV1, EndogenousRuntimeAuditV1
from orion.core.schemas.calibration_adoption import CalibrationProfileAuditV1
from orion.schemas.evidence_index import EvidenceUnitV1
from orion.schemas.mind.artifact import MindRunArtifactV1
from orion.schemas.vision import VisionEventBundleItem, VisionSceneInventoryV1, VisionUnresolvedV1
from app.models.vision_walkway import VisionUnresolvedSQL
from orion.schemas.grammar import GrammarEventV1
from orion.schemas.telemetry.system_health import EquilibriumServiceTransitionV1
from orion.schemas.world_pulse import (
    ClaimRecordV1,
    DailyWorldPulseItemV1,
    DailyWorldPulseV1,
    EntityRecordV1,
    EventRecordV1,
    HubWorldPulseMessageV1,
    TopicSituationBriefV1,
    WorldContextCapsuleV1,
    WorldLearningDeltaV1,
    WorldPulseRunResultV1,
    WorthReadingItemV1,
    WorthWatchingItemV1,
)

from app.spark_contract_metrics import SparkContractMetrics, LEGACY_KINDS

try:
    from orion.schemas.telemetry.spark import SparkTelemetryPayload
except ImportError:
    SparkTelemetryPayload = None
try:
    from orion.normalizers.spark import normalize_spark_state_snapshot, normalize_spark_telemetry
except ImportError:
    normalize_spark_state_snapshot = None
    normalize_spark_telemetry = None

from app import write_health

logger = logging.getLogger("sql-writer")
GrammarWorkItem = tuple[BaseEnvelope, GrammarEventV1, dict[str, Any], str]
_GRAMMAR_EXECUTORS: list[concurrent.futures.ThreadPoolExecutor] | None = None
_GRAMMAR_QUEUES: list[asyncio.Queue[GrammarWorkItem]] | None = None
_GRAMMAR_DEFERRED: list[deque[GrammarWorkItem]] | None = None
_GRAMMAR_WORKER_TASKS: list[asyncio.Task] = []
_GRAMMAR_BACKGROUND_TASKS: set[asyncio.Task] = set()
_GRAMMAR_QUEUE_HIGH_WATER: dict[int, int] = {}
GRAMMAR_QUEUE_FULL_ERROR = "grammar queue full"
_WRITE_SEMAPHORE: asyncio.Semaphore | None = None
_SPARK_CONTRACT_METRICS = SparkContractMetrics()
COLLAPSE_STORED_KIND = "collapse.mirror.stored.v1"
VISION_CROP_OBSERVATION_KIND = "vision.crop.observation.v1"
SOCIAL_TURN_STORED_KIND = "social.turn.stored.v1"
INSERT_ONLY_MODELS = {
    JournalEntrySQL,
    OrionWantEventSQL,  # issue #4693: a change or drop is a new row, never an update
    OrionWantTouchMarkSQL,  # a second mark on one touch is a new row; the newest counts
    LadderWatchRunSQL,  # one row per watch run; a redelivery is skipped
    GpuPoolEventSQL,
    GpuPoolStateSQL,
    PhysiologyStateSQL,
    WantLedgerSQL,
    OrionDockerCallSQL,
    OrionHostReachCensusSQL,
    OrionTurnStepSQL,
    ClaudeToolCallLogSQL,
    LlmCallUsageSQL,
    TransportBaselineHourlySQL,
    SelfSignalOutcomeAssociationSQL,
    DurableRunStateSQL,
    AttentionSchemaSQL,
    CuriosityPeerBriefSQL,
    CuriosityHopReadingSQL,
    DurableRunStateSQL,
    ChatStanceBeliefLogSQL,
    SelfConceptHistorySQL,
    DispositionNamingSQL,
    SocialRoomTurnSQL,
    ChatResponseFeedbackSQL,
    MindRunSQL,
    CausalGeometrySnapshotSQL,
    BusTrafficRollupSQL,
    WholeBodyStructureSQL,
    HeartbeatSeatRollupSQL,
    EquilibriumServiceTransitionSQL,
    VisionUnresolvedSQL,
}


def _get_write_semaphore() -> asyncio.Semaphore:
    global _WRITE_SEMAPHORE
    if _WRITE_SEMAPHORE is None:
        limit = max(1, int(settings.sql_writer_max_inflight))
        _WRITE_SEMAPHORE = asyncio.Semaphore(limit)
    return _WRITE_SEMAPHORE


def _grammar_shard_count() -> int:
    return max(1, int(settings.sql_writer_grammar_workers))


def grammar_queue_snapshot() -> dict[str, Any]:
    """Expose grammar worker queue depths for runtime truth endpoints."""
    shard_count = _grammar_shard_count()
    queues = _GRAMMAR_QUEUES
    if queues is None:
        return {"workers": shard_count, "total_depth": 0, "shards": []}
    shards = [
        {
            "shard": idx,
            "depth": queues[idx].qsize(),
            "maxsize": queues[idx].maxsize,
            "high_water": _GRAMMAR_QUEUE_HIGH_WATER.get(idx, 0),
        }
        for idx in range(len(queues))
    ]
    return {
        "workers": len(queues),
        "total_depth": sum(item["depth"] for item in shards),
        "shards": shards,
    }


def _grammar_shard_index(trace_id: str) -> int:
    return hash(trace_id) % _grammar_shard_count()


def _get_grammar_executors() -> list[concurrent.futures.ThreadPoolExecutor]:
    global _GRAMMAR_EXECUTORS
    if _GRAMMAR_EXECUTORS is None:
        _GRAMMAR_EXECUTORS = [
            concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"sql-writer-grammar-{idx}",
            )
            for idx in range(_grammar_shard_count())
        ]
    return _GRAMMAR_EXECUTORS


def _ensure_grammar_workers() -> None:
    global _GRAMMAR_QUEUES, _GRAMMAR_WORKER_TASKS
    shard_count = _grammar_shard_count()
    _get_grammar_executors()
    if _GRAMMAR_QUEUES is None:
        _GRAMMAR_QUEUES = [asyncio.Queue(maxsize=max(1, int(settings.sql_writer_grammar_queue_maxsize))) for _ in range(shard_count)]
    while len(_GRAMMAR_WORKER_TASKS) < shard_count:
        shard = len(_GRAMMAR_WORKER_TASKS)
        task = asyncio.create_task(_grammar_worker_loop(shard))
        _GRAMMAR_WORKER_TASKS.append(task)
        _GRAMMAR_BACKGROUND_TASKS.add(task)

        def _done(done_task: asyncio.Task) -> None:
            _GRAMMAR_BACKGROUND_TASKS.discard(done_task)
            if done_task.cancelled():
                return
            exc = done_task.exception()
            if exc is not None:
                logger.error("grammar_worker_crashed error=%s", exc)

        task.add_done_callback(_done)


def _grammar_deferred(shard: int) -> deque[GrammarWorkItem]:
    global _GRAMMAR_DEFERRED
    if _GRAMMAR_DEFERRED is None:
        _GRAMMAR_DEFERRED = [deque() for _ in range(_grammar_shard_count())]
    return _GRAMMAR_DEFERRED[shard]


async def _grammar_worker_loop(shard: int) -> None:
    queues = _GRAMMAR_QUEUES
    if queues is None:
        return
    queue = queues[shard]
    deferred = _grammar_deferred(shard)
    batch_max = max(1, int(settings.sql_writer_grammar_trace_batch_max))

    while True:
        tasks_from_queue = 0

        if deferred:
            seed = deferred.popleft()
        else:
            seed = await queue.get()
            tasks_from_queue += 1

        items: list[GrammarWorkItem] = [seed]
        trace_id = seed[1].trace_id

        while len(items) < batch_max and items[-1][1].event_kind != "trace_ended":
            if deferred and deferred[0][1].trace_id == trace_id:
                items.append(deferred.popleft())
                continue
            try:
                item = await asyncio.wait_for(queue.get(), timeout=0.15)
                tasks_from_queue += 1
                if item[1].trace_id == trace_id:
                    items.append(item)
                else:
                    deferred.append(item)
            except asyncio.TimeoutError:
                break

        try:
            if len(items) == 1:
                env, event, payload, corr_id = items[0]
                await _persist_grammar_event_envelope(
                    env,
                    event=event,
                    payload=payload,
                    corr_id=corr_id,
                    shard=shard,
                )
            else:
                await _persist_grammar_trace_batch_envelope(items, shard=shard)
        except Exception:
            logger.exception(
                "grammar_worker_unhandled shard=%s trace_id=%s batch_size=%s",
                shard,
                trace_id,
                len(items),
            )
        finally:
            for _ in range(tasks_from_queue):
                queue.task_done()


def _spawn_grammar_persist(
    env: BaseEnvelope,
    *,
    event: GrammarEventV1,
    payload: dict[str, Any],
    corr_id: str,
) -> None:
    _ensure_grammar_workers()
    queues = _GRAMMAR_QUEUES
    if queues is None:
        return
    shard = _grammar_shard_index(event.trace_id)
    queue = queues[shard]
    try:
        queue.put_nowait((env, event, payload, corr_id))
        depth = queue.qsize()
        if depth > _GRAMMAR_QUEUE_HIGH_WATER.get(shard, 0):
            _GRAMMAR_QUEUE_HIGH_WATER[shard] = depth
    except asyncio.QueueFull:
        write_health.record_grammar([event.trace_id], "backpressure")
        logger.warning(
            "grammar_queue_full shard=%s event_id=%s trace_id=%s",
            shard,
            event.event_id,
            event.trace_id,
        )
        asyncio.create_task(
            asyncio.to_thread(
                _write_fallback,
                env.kind,
                corr_id,
                payload,
                GRAMMAR_QUEUE_FULL_ERROR,
            )
        )


def _thought_debug_enabled() -> bool:
    return str(os.getenv("DEBUG_THOUGHT_PROCESS", "false")).strip().lower() in {"1", "true", "yes", "on"}


def _debug_len(value: Any) -> int:
    return len(str(value or ""))


def _debug_snippet(value: Any, max_len: int = 200) -> str:
    text = str(value or "").strip()
    if len(text) <= max_len:
        return text
    return f"{text[:max_len]}…"


def _preview_text(value: str | None, limit: int = 220) -> str:
    if not value:
        return ""
    return repr(value[:limit])


def _legacy_action(kind: str, mode: str, legacy_kinds: set[str]) -> str:
    if kind not in legacy_kinds:
        return "noop"
    if mode == "warn":
        return "warn"
    if mode == "drop":
        return "drop"
    return "accept"

# Map: route_key -> (SQLAlchemy model, Pydantic schema model)
MODEL_MAP: Dict[str, Tuple[Type[Any], Optional[Type[BaseModel]]]] = {
    "TownSimSceneSQL": (TownSimSceneSQL, TownSimSceneResolvedV1),
    "TownSimPredictionSQL": (TownSimPredictionSQL, TownSimPredictionScoreV1),
    # Body car Phase 4: written by app/physical_body_persist.py (inline branch in
    # _handle_envelope_body), listed here so route coverage and write-family see them.
    "EmbodiedActionSQL": (EmbodiedActionSQL, PhysicalBodyOutcomeV1),
    "EmbodiedBodyEventSQL": (EmbodiedBodyEventSQL, PhysicalBodyStateV1),
    # Free roam (2026-12-25): written by app/body_roam_persist.py (inline branches in _handle_envelope_body).
    "EmbodiedRoamSegmentSQL": (EmbodiedRoamSegmentSQL, PhysicalBodyRoamSegmentV1),
    "BodyRoamDecisionSQL": (BodyRoamDecisionSQL, BodyRoamDecisionV1),
    "CollapseMirror": (CollapseMirror, CollapseMirrorEntry),
    "MetacogEntry": (MetacogEntry, MetacogEntryV1),
    "RepairPressureAppraisalLog": (RepairPressureAppraisalLog, RepairPressureAppraisalV1),
    "CollapseEnrichment": (CollapseEnrichment, MetaTagsPayload),
    "ChatHistoryLogSQL": (ChatHistoryLogSQL, None),
    "ChatGptLogSQL": (ChatGptLogSQL, ChatGptLogTurnV1),
    "ChatGptMessageSQL": (ChatGptMessageSQL, ChatGptMessageV1),
    "ChatGptImportRunSQL": (ChatGptImportRunSQL, ChatGptImportRunV1),
    "ChatGptConversationSQL": (ChatGptConversationSQL, ChatGptConversationV1),
    "ChatGptDerivedExampleSQL": (ChatGptDerivedExampleSQL, ChatGptDerivedExampleV1),
    "ChatMessageSQL": (ChatMessageSQL, ChatHistoryMessageV1),
    "ChatResponseFeedbackSQL": (ChatResponseFeedbackSQL, ChatResponseFeedbackV1),
    "Dream": (Dream, None),
    "BiometricsTelemetry": (BiometricsTelemetry, BiometricsPayload),
    "BiometricsSummarySQL": (BiometricsSummarySQL, BiometricsSummaryV1),
    "BiometricsClusterSQL": (BiometricsClusterSQL, BiometricsClusterV1),
    "PowerIntentSettledSQL": (PowerIntentSettledSQL, PowerIntentSettledV1),
    "CabinetAmbientSpikeSQL": (CabinetAmbientSpikeSQL, CabinetAmbientSpikeV1),
    "HomeCoolingSampleSQL": (HomeCoolingSampleSQL, HomeCoolingSampleV1),
    "OfficeEnvSampleSQL": (OfficeEnvSampleSQL, OfficeEnvSampleV1),
    "ClosetEnvSampleSQL": (ClosetEnvSampleSQL, ClosetEnvSampleV1),
    "EnergyUsageIntervalSQL": (EnergyUsageIntervalSQL, EnergyUsageIntervalV1),
    "EnergyCostAccruedSQL": (EnergyCostAccruedSQL, EnergyCostAccruedV1),
    "EnergyRunCostSQL": (EnergyRunCostSQL, EnergyRunCostEstimatedV1),
    "EnergyBillActualSQL": (EnergyBillActualSQL, EnergyBillActualV1),
    "EnergyBillForecastSQL": (EnergyBillForecastSQL, EnergyBillForecastV1),
    "EnergyReconcileSQL": (EnergyReconcileSQL, EnergyReconcileV1),
    "EnergyStakesSnapshotSQL": (EnergyStakesSnapshotSQL, EnergyStakesSnapshotV1),
    "EnergyImporterStatusSQL": (EnergyImporterStatusSQL, EnergyImporterStatusV1),
    "BiometricsInductionSQL": (BiometricsInductionSQL, BiometricsInductionV1),
    "CausalGeometrySnapshotSQL": (CausalGeometrySnapshotSQL, CausalGeometrySnapshotV1),
    "CausalGeometrySnapshotV2SQL": (CausalGeometrySnapshotSQL, CausalGeometrySnapshotV2),
    "BusTrafficRollupSQL": (BusTrafficRollupSQL, BusTrafficRollupV1),
    # The batch is not one row. handle_envelope fans it out and returns
    # before this map is used. The map entry keeps the kind routable.
    "BusTractSQL": (BusTractSQL, BusTractBatchV1),
    # One message, three shapes. handle_envelope fans it out before this map.
    "MindAtlasWindowSQL": (MindAtlasWindowSQL, MindAtlasBatchV1),
    "WholeBodyStructureSQL": (WholeBodyStructureSQL, WholeBodyStructureV1),
    "HeartbeatSeatRollupSQL": (HeartbeatSeatRollupSQL, HeartbeatSeatRollupV1),
    # Not a generic _write_row model: folded into episodes by app/field_goal_episode.py.
    "FieldGoalEpisodeSQL": (FieldGoalEpisodeSQL, FieldGoalProvenanceV1),
    "CognitionTraceSQL": (CognitionTraceSQL, CognitionTracePayload),
    "ThoughtDecisionSQL": (ThoughtDecisionSQL, ThoughtEventV1),
    # schema_cls=None: harness-governor already validated each of the four
    # source molecules before publishing (orion/harness/finalize.py); the
    # column this write fills is picked from the payload's own
    # schema_version at persist time (upsert_harness_turn_trace), not a
    # single fixed pydantic model here -- re-validating against one schema
    # class would reject the other three kinds that also route here.
    "HarnessTurnTraceSQL": (HarnessTurnTraceSQL, None),
    "CockpitTurnSightingSQL": (CockpitTurnSightingSQL, CockpitHopV1),
    "SparkIntrospectionLogSQL": (SparkIntrospectionLogSQL, None),
    "SparkTelemetrySQL": (SparkTelemetrySQL, SparkTelemetryPayload),
    "MetacognitionTickSQL": (MetacognitionTickSQL, MetacognitionTickV1),
    "MetacogTriggerSQL": (MetacogTriggerSQL, MetacogTriggerV1),
    "MetacognitiveTraceSQL": (MetacognitiveTraceSQL, MetacognitiveTraceV1),
    "NotificationRequestDB": (NotificationRequestDB, None),
    "NotificationReceiptDB": (NotificationReceiptDB, None),
    "RecipientProfileDB": (RecipientProfileDB, None),
    "NotificationPreferenceDB": (NotificationPreferenceDB, None),
    "JournalEntrySQL": (JournalEntrySQL, JournalEntryWriteV1),
    "AttentionSchemaSQL": (AttentionSchemaSQL, AttentionSchemaV1),
    "CuriosityPeerBriefSQL": (CuriosityPeerBriefSQL, PeerBriefV1),
    "CuriosityHopReadingSQL": (CuriosityHopReadingSQL, HopReadingV1),
    "DurableRunStateSQL": (DurableRunStateSQL, DurableRunStateV1),
    "GpuPoolEventSQL": (GpuPoolEventSQL, GpuPoolEventV1),
    "GpuPoolStateSQL": (GpuPoolStateSQL, GpuPoolStateV1),
    "PhysiologyStateSQL": (PhysiologyStateSQL, PhysiologyStateV1),
    "WantLedgerSQL": (WantLedgerSQL, WantDecisionV1),
    "OrionDockerCallSQL": (OrionDockerCallSQL, DockerDoorCallV1),
    "OrionTurnStepSQL": (OrionTurnStepSQL, HarnessRunStepV1),
    "OrionHostReachCensusSQL": (OrionHostReachCensusSQL, HostReachCensusV1),
    "LadderWatchRunSQL": (LadderWatchRunSQL, LadderWatchRunV1),
    "OrionProjectSQL": (OrionProjectSQL, OrionProjectV1),
    "OrionProjectIdeaSQL": (OrionProjectIdeaSQL, OrionProjectIdeaV1),
    "OrionProjectChoiceSQL": (OrionProjectChoiceSQL, OrionProjectChoiceV1),
    "OrionWantEventSQL": (OrionWantEventSQL, OrionWantEventV1),
    "OrionWantTouchMarkSQL": (OrionWantTouchMarkSQL, OrionWantTouchMarkV1),
    "ClaudeToolCallLogSQL": (ClaudeToolCallLogSQL, ClaudeToolCallV1),
    "LlmCallUsageSQL": (LlmCallUsageSQL, LlmCallUsageV1),
    "TransportBaselineHourlySQL": (TransportBaselineHourlySQL, TransportBaselineHourlyV1),
    "SelfSignalHourSQL": (SelfSignalHourSQL, SelfSignalHourV1),
    "SelfSignalOutcomeAssociationSQL": (SelfSignalOutcomeAssociationSQL, SelfSignalOutcomeAssociationV1),
    "ChatStanceBeliefLogSQL": (ChatStanceBeliefLogSQL, ChatStanceBeliefLogV1),
    "SelfConceptHistorySQL": (SelfConceptHistorySQL, SelfConceptHistoryV1),
    "DispositionNamingSQL": (DispositionNamingSQL, DispositionNamingV1),
    "SelfSenseEvalLogSQL": (SelfSenseEvalLogSQL, SelfSenseEvalV1),
    "SocialRoomTurnSQL": (SocialRoomTurnSQL, SocialRoomTurnV1),
    "ExternalRoomMessageSQL": (ExternalRoomMessageSQL, ExternalRoomMessageV1),
    "ExternalRoomParticipantSQL": (ExternalRoomParticipantSQL, ExternalRoomParticipantV1),
    "EndogenousRuntimeRecordSQL": (EndogenousRuntimeRecordSQL, EndogenousRuntimeExecutionRecordV1),
    "EndogenousRuntimeAuditSQL": (EndogenousRuntimeAuditSQL, EndogenousRuntimeAuditV1),
    "CalibrationProfileAuditSQL": (CalibrationProfileAuditSQL, CalibrationProfileAuditV1),
    "EvidenceUnitSQL": (EvidenceUnitSQL, EvidenceUnitV1),
    "WorldPulseRunSQL": (WorldPulseRunSQL, WorldPulseRunResultV1),
    "WorldPulseDigestSQL": (WorldPulseDigestSQL, DailyWorldPulseV1),
    "WorldPulseDigestItemSQL": (WorldPulseDigestItemSQL, DailyWorldPulseItemV1),
    "WorldPulseArticleSQL": (WorldPulseArticleSQL, None),
    "WorldPulseArticleClusterSQL": (WorldPulseArticleClusterSQL, None),
    "WorldPulseClaimSQL": (WorldPulseClaimSQL, ClaimRecordV1),
    "WorldPulseEventSQL": (WorldPulseEventSQL, EventRecordV1),
    "WorldPulseHubMessageSQL": (WorldPulseHubMessageSQL, HubWorldPulseMessageV1),
    "WorldPulseEntitySQL": (WorldPulseEntitySQL, EntityRecordV1),
    "WorldPulseSituationBriefSQL": (WorldPulseSituationBriefSQL, TopicSituationBriefV1),
    "WorldPulseSituationChangeSQL": (WorldPulseSituationChangeSQL, None),
    "WorldPulseLearningDeltaSQL": (WorldPulseLearningDeltaSQL, WorldLearningDeltaV1),
    "WorldPulseWorthReadingSQL": (WorldPulseWorthReadingSQL, WorthReadingItemV1),
    "WorldPulseWorthWatchingSQL": (WorldPulseWorthWatchingSQL, WorthWatchingItemV1),
    "WorldPulseContextCapsuleSQL": (WorldPulseContextCapsuleSQL, WorldContextCapsuleV1),
    "WorldPulsePublishStatusSQL": (WorldPulsePublishStatusSQL, None),
    "MindRunSQL": (MindRunSQL, MindRunArtifactV1),
    "ChatResponseFeedbackSQL": (ChatResponseFeedbackSQL, ChatResponseFeedbackV1),
    "GrammarEventSQL": (GrammarEventSQL, GrammarEventV1),
    "VisionEventSQL": (VisionEventSQL, VisionEventBundleItem),
    "VisionSceneInventorySQL": (VisionSceneInventorySQL, VisionSceneInventoryV1),
    "VisionUnresolvedSQL": (VisionUnresolvedSQL, VisionUnresolvedV1),
    "ActionOutcomeSQL": (ActionOutcomeSQL, ActionOutcomeEmitV1),
    "DevEconomicsLedgerSQL": (DevEconomicsLedgerSQL, DevEconomicsLedgerV1),
    "DocSemanticDriftSQL": (DocSemanticDriftSQL, DocSemanticDriftV1),
    "JuniperAffectiveStateSQL": (JuniperAffectiveStateSQL, JuniperAffectiveStateV1),
    "JuniperMultimodalAffectSQL": (JuniperMultimodalAffectSQL, JuniperMultimodalAffectV1),
    "EquilibriumServiceTransitionSQL": (EquilibriumServiceTransitionSQL, EquilibriumServiceTransitionV1),
}


def _cfg() -> ChassisConfig:
    return ChassisConfig(
        service_name=settings.service_name,
        service_version=settings.service_version,
        node_name=settings.node_name,
        bus_url=settings.orion_bus_url,
        bus_enabled=settings.orion_bus_enabled,
        heartbeat_interval_sec=settings.heartbeat_interval_sec,
        health_channel=settings.health_channel,
        error_channel=settings.error_channel,
        shutdown_timeout_sec=settings.shutdown_grace_sec,
    )


def _normalize_dream_envelope_payload(
    kind: str, payload: Any, extra_sql_fields: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Map dream.result.v1 / dream.log payloads to SQL row fields for the dreams table.
    """
    if not isinstance(payload, dict):
        payload = {}
    corr = extra_sql_fields.get("correlation_id")

    if kind == "dream.result.v1":
        data = dict(payload)
        if corr and not data.get("correlation_id"):
            data["correlation_id"] = corr
        dr = DreamResultV1.model_validate(data)
        return {
            "dream_date": dr.dream_date,
            "tldr": dr.tldr,
            "themes": dr.themes or [],
            "symbols": dr.symbols or {},
            "narrative": dr.narrative,
            "fragments": dr.fragments or [],
            "metrics": dr.merged_metrics_for_sql(),
            "created_at": dr.created_at,
        }

    dq = DreamRequest.model_validate(payload)
    text = (dq.context_text or "").strip()
    return {
        "dream_date": date.today(),
        "tldr": text[:500] if text else None,
        "narrative": text or None,
        "themes": [],
        "symbols": {},
        "fragments": [],
        "metrics": {
            "legacy_dream_log": True,
            "metadata": dq.metadata,
            "integration_mode": dq.integration_mode,
            "mood": dq.mood,
            "correlation_id": corr,
        },
    }


def _coerce_payload(model_cls, payload: Any):
    if model_cls is None:
        return payload
    if hasattr(model_cls, "model_validate"):
        return model_cls.model_validate(payload)
    if hasattr(model_cls, "parse_obj"):
        return model_cls.parse_obj(payload)
    return payload


_ENVELOPE_MARKER_KEYS = {
    "schema_id",
    "schema",
    "schema_version",
    "id",
    "kind",
    "causality_chain",
    "source",
    "ttl_ms",
    "trace",
    "reply_to",
}


def _looks_like_nested_envelope(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    if not isinstance(payload.get("payload"), dict):
        return False
    return bool(_ENVELOPE_MARKER_KEYS.intersection(payload.keys()))


def _payload_for_schema_validation(payload: Any, schema_cls: Type[BaseModel] | None, *, kind: str | None = None) -> tuple[Any, str]:
    if schema_cls is None:
        return payload, "raw"
    if _looks_like_nested_envelope(payload):
        nested_payload = payload.get("payload")
        logger.info(
            "sql_writer_payload_boundary kind=%s schema=%s boundary=envelope_payload",
            kind,
            getattr(schema_cls, "__name__", str(schema_cls)),
        )
        return nested_payload, "envelope_payload"
    return payload, "payload"


def _extract_journal_index_context(payload: Any) -> tuple[JournalTriggerV1 | None, ChatStanceBrief | None, dict[str, Any] | None]:
    if not isinstance(payload, dict):
        return None, None, None

    container = payload
    if _looks_like_nested_envelope(payload):
        container = payload

    raw_trigger = container.get("journal_trigger") or container.get("trigger")
    raw_stance = container.get("chat_stance_brief") or container.get("stance")
    raw_stance_meta = container.get("stance_metadata")
    raw_unc = container.get("llm_uncertainty")
    if isinstance(raw_unc, dict):
        if not isinstance(raw_stance_meta, dict):
            raw_stance_meta = {}
        raw_stance_meta = {**raw_stance_meta, "llm_uncertainty": raw_unc}

    trigger = None
    if isinstance(raw_trigger, dict):
        try:
            trigger = JournalTriggerV1.model_validate(raw_trigger)
        except Exception:
            logger.warning("Invalid journal trigger metadata for index payload; continuing without trigger.")

    stance = None
    if isinstance(raw_stance, dict):
        try:
            stance = ChatStanceBrief.model_validate(raw_stance)
        except Exception:
            logger.warning("Invalid chat stance metadata for index payload; continuing without stance.")

    stance_meta = raw_stance_meta if isinstance(raw_stance_meta, dict) else None
    return trigger, stance, stance_meta


def _json_sanitize(obj: Any, *, _seen: Optional[set[int]] = None, _depth: int = 0, _max_depth: int = 20) -> Any:
    if _seen is None:
        _seen = set()

    if _depth > _max_depth:
        return "__max_depth__"

    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj

    oid = id(obj)
    if oid in _seen:
        return "__cycle__"
    _seen.add(oid)

    if hasattr(obj, "model_dump"):
        try:
            return _json_sanitize(obj.model_dump(mode="json"), _seen=_seen, _depth=_depth + 1, _max_depth=_max_depth)
        except Exception:
            return str(obj)

    if isinstance(obj, dict):
        out: dict = {}
        for k, v in obj.items():
            kk = k if isinstance(k, str) else str(k)
            out[kk] = _json_sanitize(v, _seen=_seen, _depth=_depth + 1, _max_depth=_max_depth)
        return out

    if isinstance(obj, (list, tuple, set)):
        return [
            _json_sanitize(v, _seen=_seen, _depth=_depth + 1, _max_depth=_max_depth)
            for v in list(obj)
        ]

    if isinstance(obj, datetime):
        return obj.isoformat()

    if isinstance(obj, uuid.UUID):
        return str(obj)

    return str(obj)


def _spark_meta_minimal(row: Dict[str, Any]) -> Dict[str, Any]:
    meta = row.get("metadata_") or row.get("metadata") or {}
    if not isinstance(meta, dict):
        meta = {"raw_metadata": str(meta)}

    meta = dict(meta)
    turn_effect = deepcopy(meta.get("turn_effect"))
    turn_effect_summary = meta.get("turn_effect_summary")
    meta.pop("spark_state_snapshot", None)

    out = {
        "phi": row.get("phi"),
        "novelty": row.get("novelty"),
        "trace_mode": row.get("trace_mode"),
        "trace_verb": row.get("trace_verb"),
        "timestamp": row.get("timestamp"),
        "stimulus_summary": row.get("stimulus_summary") or meta.get("stimulus_summary"),
        "vector_present": meta.get("vector_present"),
        "vector_ref": meta.get("vector_ref"),
        "node": row.get("node"),
        "metadata": meta,
    }
    if turn_effect is not None:
        out["turn_effect"] = turn_effect
    if turn_effect_summary is not None:
        out["turn_effect_summary"] = turn_effect_summary
    return _json_sanitize(out)


def _chat_history_llm_uncertainty_scalars(unc: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(unc, dict):
        return {}
    available = unc.get("available")
    return {
        "llm_uncertainty_source": unc.get("source"),
        "llm_mean_logprob": unc.get("mean_logprob"),
        "llm_min_logprob": unc.get("min_logprob"),
        "llm_mean_top1_margin": unc.get("mean_top1_margin"),
        "llm_low_margin_token_count": unc.get("low_margin_token_count"),
        "llm_low_logprob_token_count": unc.get("low_logprob_token_count"),
        "llm_unstable_span_count": unc.get("unstable_span_count"),
        "llm_uncertainty_available": available if isinstance(available, bool) else None,
    }


# Keys written by memory-consolidation classify; introspector telemetry must not clobber these.
_CLASSIFY_SPARK_META_KEYS = frozenset(
    {
        "turn_change_appraisal",
        "turn_effect",
        "novelty",
        "memory_classify_status",
        "memory_classify_ts",
        "turn_change_classify_route",
        "memory_significance_score",
        "conversation_boundary_score",
    }
)


def _has_ok_turn_change_appraisal(meta: dict[str, Any]) -> bool:
    appraisal = meta.get("turn_change_appraisal")
    return isinstance(appraisal, dict) and appraisal.get("turn_change_status") == "ok"


def _merge_spark_meta(
    existing: Any,
    updates: Dict[str, Any],
    *,
    source: str = "patch",
) -> Dict[str, Any]:
    base: Dict[str, Any]
    if isinstance(existing, dict):
        base = deepcopy(existing)
    elif existing is None:
        base = {}
    else:
        base = {"raw_existing": str(existing)}

    incoming = dict(updates or {})
    if source == "telemetry" and _has_ok_turn_change_appraisal(base):
        incoming = {k: v for k, v in incoming.items() if k not in _CLASSIFY_SPARK_META_KEYS}

    for k, v in incoming.items():
        if v is None:
            continue
        base[k] = v

    return _json_sanitize(base)


def _chat_history_conflict_updates(
    cols: Iterable[str], stmt: Any, *, incoming_wins: bool, model_cls: type = ChatHistoryLogSQL
) -> dict[str, Any]:
    """Per-column ON CONFLICT rule for chat_history_log (or its AI Town
    mirror, ``AitownChatHistoryLogSQL`` -- see ``model_cls`` below).

    ``chat_history_log`` is not append-only -- one row is assembled from three
    separate bus events (user message, assistant message, turn), each carrying a
    different subset of the columns. So a conflict is never "we already have
    this, skip"; it is "merge what this event knows into what is already there".

    The two producers deliberately keep DIFFERENT policies, matching what each
    did before the upsert replaced their read-modify-write:

    ``incoming_wins=True`` (turn path) -- ``coalesce(nullif(excluded.c,''), c)``.
        The turn event is authoritative: it carries ``source`` and the enriched
        metadata, and its caller has already folded prior state into
        ``spark_meta``/``thought_process`` before calling, so those merged values
        must land. Equivalent to the old ``sess.merge()`` plus
        ``_coalesce_chat_history_turn_fields``' protection of prompt/response.

    ``incoming_wins=False`` (message path) -- ``coalesce(c, nullif(excluded.c,''))``.
        Fill-only. Reproduces exactly what ``_ensure_chat_history_from_message``
        used to do field by field (``if not existing.prompt: ...``,
        ``if session_id and not existing.session_id: ...``). Without this the
        assistant message -- published AFTER the turn on the WS path
        (``websocket_handler.py`` ~1802 then ~1911) -- would clobber the turn's
        canonical ``client_meta``/``memory_status``/``memory_tier``.

    ``nullif(..., '')`` is required either way because ``ChatHistoryTurnV1``
    declares ``prompt``/``response`` as required ``str``: the turn event always
    carries both keys and either can legitimately be the empty string, which must
    not overwrite real text.

    ``model_cls``: defaults to ``ChatHistoryLogSQL``. ``AitownChatHistoryLogSQL``
    is column-for-column identical (see that model's own docstring), so the
    same merge policy applies unchanged when routing (see
    ``_resolve_chat_history_model_cls`` below) sends a row to the AI Town
    mirror table instead -- one implementation of this concurrency-critical
    logic, not two hand-kept-in-sync copies.
    """
    table = model_cls.__table__
    updates: dict[str, Any] = {}
    for name in cols:
        if name == "id":
            continue  # the conflict target itself
        column = table.c.get(name)
        if column is None:
            continue
        incoming = getattr(stmt.excluded, name)
        if isinstance(column.type, (String, Text)):
            incoming = func.nullif(incoming, "")
        ordered = (incoming, column) if incoming_wins else (column, incoming)
        updates[name] = func.coalesce(*ordered)
    return updates


def upsert_chat_history_row(
    sess: Any, values: dict[str, Any], *, incoming_wins: bool = True, model_cls: type = ChatHistoryLogSQL
) -> None:
    """Atomically merge one event's contribution into a chat_history_log row
    (or, when ``model_cls=AitownChatHistoryLogSQL``, its AI Town mirror --
    see that model's docstring and ``_resolve_chat_history_model_cls``
    below, which decides which table a given row's writes belong to).

    Replaces a SELECT-then-INSERT/merge. That pattern was not safe here: the
    three events for a single turn are dispatched as independent chassis tasks
    (``orion/core/bus/bus_service_chassis.py``) and executed in parallel threads
    via ``asyncio.to_thread`` with thread-local sessions, so all three could
    SELECT-miss together, all three would INSERT, and two would take a 23505 that
    the caller discarded as an idempotent duplicate. Roughly one Hub turn in five
    lost its prompt or its response that way.

    A single INSERT ... ON CONFLICT DO UPDATE has no window between the read and
    the write, so concurrent contributors merge instead of racing.

    Conflicts on the primary key only. Every current producer sets ``id`` equal
    to ``correlation_id`` (``scripts/chat_history.py`` passes ``turn_id`` == the
    correlation id at all call sites, and ``_write_row`` back-fills ``id`` from
    ``correlation_id`` when absent), so this is the same row the old
    ``id OR correlation_id`` lookup found. A producer that ever sends an explicit
    ``id`` different from its ``correlation_id`` would insert a second row rather
    than merge -- narrower than the old lookup, and worth keeping in mind if a
    new producer appears.
    """
    if not values.get("id"):
        raise ValueError("chat_history_log upsert requires an id")
    stmt = pg_insert(model_cls).values(**values)
    stmt = stmt.on_conflict_do_update(
        index_elements=[model_cls.id],
        set_=_chat_history_conflict_updates(
            values.keys(), stmt, incoming_wins=incoming_wins, model_cls=model_cls
        ),
    )
    sess.execute(stmt)


# AI Town chat-history table split (docs/superpowers/specs/
# 2026-08-18-aitown-concept-graph-split-and-atlas-readability-design.md).
# Phase 1 (PR #1734, 2026-08-19) shipped an ADDITIVE dual-write -- every
# AI-Town row landed in both chat_history_log and aitown_chat_history_log,
# off by default, explicitly built as a bridge for a live-AI-Town world.
# Retired the same day: with AI Town's Convex backend confirmed dead
# (orion.embodiment.aitown_client.AitownClientError: Connection refused,
# last real chat_history_log write 18 days stale) there is zero concurrent-
# write risk, so the dual-write bridge was pure unneeded complexity --
# CLAUDE.md's "kill means kill, no fallback to the thing being killed"
# applied to retiring dual-write itself, not just the metric it replaced.
# Routing (below) replaces it: an AI-Town row now lands in EXACTLY ONE
# table, chosen once, never duplicated.
_AITOWN_PLATFORM_TAG = "aitown"
# Value must match services/orion-recall/app/chat_source_tagging.py's
# AITOWN_TAG constant exactly -- reimplemented locally rather than
# cross-imported, matching this repo's service-boundary convention
# (CLAUDE.md section 5) and the same choice
# services/orion-hub/scripts/concept_atlas_routes.py's own
# _AITOWN_PLATFORM_TAG already made for the same signal.


def _is_aitown_client_meta(client_meta: Any) -> bool:
    """The canonical AI Town detection signal: ``client_meta.external_room.platform
    == 'aitown'`` -- not the ``source`` column, which is only a coincidentally
    correlated proxy (100% correlated as of 2026-08-18, but not the sanctioned
    signal the rest of the codebase, e.g. the crystallization gate, builds
    around).
    """
    if not isinstance(client_meta, dict):
        return False
    external_room = client_meta.get("external_room")
    if not isinstance(external_room, dict):
        return False
    return external_room.get("platform") == _AITOWN_PLATFORM_TAG


def _lock_chat_history_row(sess: Any, row_id: str) -> None:
    """Serialize concurrent contributors to the same chat_history_log row
    across separate sessions/transactions.

    Code review (2026-08-19) found a real race in
    ``_resolve_chat_history_model_cls``'s fallback lookup: the turn-path
    write and the message-path fill-only write for the same id run in
    SEPARATE sessions (``_write_row``'s ``get_session()`` vs.
    ``_ensure_chat_history_from_message``'s own ``session_factory()``,
    deliberately isolated per that function's own docstring), each its own
    transaction, dispatched as independent chassis tasks with no
    serialization point (``orion/core/bus/bus_service_chassis.py``). If the
    message-path's fallback SELECT against ``aitown_chat_history_log.id``
    runs before the turn-path's INSERT into that table COMMITS, it misses
    under READ COMMITTED and routes to ``ChatHistoryLogSQL`` instead --
    splitting one turn's contributions across both tables, exactly the
    failure mode ``_resolve_chat_history_model_cls`` exists to prevent.
    Dormant today only because AI Town's backend is confirmed dead (no
    concurrent writers to race), not because the code closes the gap.

    ``pg_advisory_xact_lock`` is the standard fix for this shape: it's
    session-scoped but respects cross-connection contention (a second
    session's lock request for the same key blocks until the first
    session's transaction ends), and auto-releases at COMMIT/ROLLBACK --
    no matching unlock call needed. Acquired on the row's own id (hashed to
    a bigint key) before routing+writing, so a second contributor for the
    SAME id blocks until the first's transaction (and therefore its
    routing decision AND its write) is fully visible; different ids never
    contend.
    """
    sess.execute(text("SELECT pg_advisory_xact_lock(hashtext(:row_id)::bigint)"), {"row_id": row_id})


def _resolve_chat_history_model_cls(sess: Any, values: dict[str, Any]) -> type:
    """Which table THIS write belongs to -- ``ChatHistoryLogSQL`` or
    ``AitownChatHistoryLogSQL``. Never both.

    Prefers this event's own ``client_meta`` when present (the turn event
    always carries it -- ``ChatHistoryTurnV1`` declares it, and
    ``_write_row``'s turn-path call site passes it straight through).

    Falls back to checking whether a row with this ``id`` already exists in
    ``aitown_chat_history_log`` when ``client_meta`` is absent from this
    specific event -- the message-path fill-only contribution
    (``_ensure_chat_history_from_message``) only sets ``client_meta`` when
    the incoming chat.message event happens to carry one, and can arrive
    after the turn event already routed this row to the mirror table. Route
    the wrong way here on a missing signal and the message's fields insert
    as a stray, wrongly-tabled duplicate row instead of merging into the
    row the turn event already created -- the ON CONFLICT merge only
    catches a collision within the SAME table, never across the two. This
    lookup is what makes "route once" safe for a row assembled from
    multiple partial-info events, the way the old additive dual-write never
    had to worry about (it always wrote *something* to chat_history_log
    regardless, so a partial contribution never had a wrong-table risk).

    Callers MUST hold ``_lock_chat_history_row(sess, values["id"])`` before
    calling this -- see that function's docstring for the cross-session
    race this lookup alone does not close.
    """
    if not settings.sql_writer_aitown_routing_enabled:
        return ChatHistoryLogSQL
    if _is_aitown_client_meta(values.get("client_meta")):
        return AitownChatHistoryLogSQL
    row_id = values.get("id")
    if row_id and (
        sess.query(AitownChatHistoryLogSQL.id)
        .filter(AitownChatHistoryLogSQL.id == row_id)
        .first()
        is not None
    ):
        return AitownChatHistoryLogSQL
    return ChatHistoryLogSQL


def _apply_spark_meta_patch(payload: dict) -> bool:
    patch = ChatHistorySparkMetaPatchV1.model_validate(payload)
    corr = str(patch.correlation_id)
    sess = get_session()
    try:
        # .with_for_update(): closes a pre-existing lost-update race this
        # SELECT-then-UPDATE shape has always had (flagged, but left
        # unfixed on this primary-table side, in PR #1734's own review --
        # two concurrent patches for the same correlation_id could each
        # read the same starting spark_meta and the second UPDATE would
        # clobber the first's merged keys). Closed now while this function
        # was already being touched for routing, rather than leaving it as
        # a standing follow-up.
        #
        # _lock_chat_history_row(): code review on #1743 (2026-08-19)
        # caught that this function never acquired it, despite
        # _resolve_chat_history_model_cls's own docstring saying callers
        # MUST hold it -- without it, a patch racing a concurrent turn-path
        # write for the same row could find "existing is None" in BOTH
        # tables (the turn event hasn't committed yet) and silently drop
        # the patch (spark_meta_patch_missing_row) instead of applying it
        # once the row lands. Every current producer sets id ==
        # correlation_id (see upsert_chat_history_row's own docstring), so
        # correlation_id is the correct lock key here.
        #
        # Deliberately UNCONDITIONAL, not gated on
        # sql_writer_aitown_routing_enabled -- a second review pass
        # (2026-08-19) caught that an earlier version of this patch gated
        # it, reasoning "no routing decision to protect when routing is
        # off." That reasoning missed that this lock does double duty: the
        # turn-path and message-path writer sites (_write_row,
        # _ensure_chat_history_from_message) acquire this SAME lock
        # unconditionally, regardless of the routing flag, and hold it
        # until their transaction commits -- so it also serializes "does
        # the row exist yet" against an in-flight write, independent of
        # which table ends up holding it. Gating only the reader side
        # broke that symmetry: with routing disabled, a writer still locks
        # and blocks, but a gated reader would skip its own lock and race
        # the writer's uncommitted insert anyway -- reintroducing the exact
        # bug this whole fix exists to close. Do not re-add this gate
        # without also gating every writer-side lock call the same way.
        _lock_chat_history_row(sess, corr)
        model_cls = ChatHistoryLogSQL
        existing = (
            sess.query(ChatHistoryLogSQL)
            .filter(ChatHistoryLogSQL.correlation_id == corr)
            .with_for_update()
            .first()
        )
        if existing is None and settings.sql_writer_aitown_routing_enabled:
            # The row may live in the AI Town table instead -- routing puts
            # a row in exactly one table, so a miss here isn't automatically
            # "row doesn't exist," it might just be in the other one.
            existing = (
                sess.query(AitownChatHistoryLogSQL)
                .filter(AitownChatHistoryLogSQL.correlation_id == corr)
                .with_for_update()
                .first()
            )
            model_cls = AitownChatHistoryLogSQL
        if existing is None:
            logger.error("spark_meta_patch_missing_row correlation_id=%s", corr)
            return False
        merged = _merge_spark_meta(getattr(existing, "spark_meta", None), patch.spark_meta)
        sess.execute(
            update(model_cls)
            .where(model_cls.correlation_id == corr)
            .values(spark_meta=merged)
        )
        sess.commit()
        return True
    finally:
        sess.close()
        remove_session()


def _coerce_sql_timestamp(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            return None
    return None


def _normalized_text(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _is_missing_scalar(value: Any) -> bool:
    return value is None or value == ""


def _normalize_notification_request_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(data or {})
    context = normalized.get("context")
    if not isinstance(context, dict):
        context = {}

    event_kind = str(normalized.get("event_kind") or "").strip()
    is_attention = event_kind == "orion.chat.attention"
    is_message = event_kind == "orion.chat.message"

    if not is_attention and not is_message:
        return normalized

    if is_attention:
        if _is_missing_scalar(normalized.get("attention_id")) and context.get("attention_id"):
            normalized["attention_id"] = context.get("attention_id")
        if "attention_require_ack" not in normalized and "require_ack" in context:
            normalized["attention_require_ack"] = bool(context.get("require_ack"))
        if normalized.get("attention_ack_deadline_minutes") is None and context.get("ack_deadline_minutes") is not None:
            normalized["attention_ack_deadline_minutes"] = context.get("ack_deadline_minutes")
        if normalized.get("attention_escalation_channels") is None and context.get("escalation_channels") is not None:
            normalized["attention_escalation_channels"] = context.get("escalation_channels")
        if normalized.get("attention_expires_at") is None and context.get("expires_at"):
            parsed = _coerce_sql_timestamp(context.get("expires_at"))
            if parsed is not None:
                normalized["attention_expires_at"] = parsed
            else:
                logger.warning(
                    "sql_writer_notify_attention_parse_failed field=expires_at value=%r",
                    context.get("expires_at"),
                )

    if is_message:
        if _is_missing_scalar(normalized.get("message_id")) and context.get("message_id"):
            normalized["message_id"] = context.get("message_id")
        if _is_missing_scalar(normalized.get("message_session_id")):
            session_id = normalized.get("session_id") or context.get("session_id")
            if session_id:
                normalized["message_session_id"] = session_id
        if _is_missing_scalar(normalized.get("message_preview_text")) and context.get("preview_text"):
            normalized["message_preview_text"] = context.get("preview_text")
        if _is_missing_scalar(normalized.get("message_full_text")) and context.get("full_text"):
            normalized["message_full_text"] = context.get("full_text")
        if "message_require_read_receipt" not in normalized and "require_read_receipt" in context:
            normalized["message_require_read_receipt"] = bool(context.get("require_read_receipt"))
        if normalized.get("message_expires_at") is None and context.get("expires_at"):
            parsed = _coerce_sql_timestamp(context.get("expires_at"))
            if parsed is not None:
                normalized["message_expires_at"] = parsed
            else:
                logger.warning(
                    "sql_writer_notify_message_parse_failed field=expires_at value=%r",
                    context.get("expires_at"),
                )

    return normalized


def _extract_thought_process(payload: dict[str, Any]) -> Optional[str]:
    if not isinstance(payload, dict):
        return None

    role = str(payload.get("role") or "").strip().lower()
    has_assistant_response = bool(_normalized_text(payload.get("response")))
    if role and role != "assistant" and not has_assistant_response:
        return None

    rt = payload.get("reasoning_trace")
    if isinstance(rt, dict):
        candidate = _normalized_text(rt.get("content"))
        if candidate:
            return candidate
    elif isinstance(rt, str):
        candidate = _normalized_text(rt)
        if candidate:
            return candidate

    candidate = _normalized_text(payload.get("reasoning_content"))
    if candidate:
        return candidate

    traces = payload.get("metacog_traces")
    if isinstance(traces, list):
        for trace in traces:
            if not isinstance(trace, dict):
                continue
            trace_role = str(trace.get("trace_role") or trace.get("role") or "").strip().lower()
            if trace_role and trace_role != "reasoning":
                continue
            candidate = _normalized_text(trace.get("content"))
            if candidate:
                return candidate

    return None


def _thought_candidate_and_reason(payload: dict[str, Any]) -> tuple[Optional[str], str]:
    if not isinstance(payload, dict):
        return None, "payload_not_dict"
    role = str(payload.get("role") or "").strip().lower()
    has_assistant_response = bool(_normalized_text(payload.get("response")))
    if role and role != "assistant" and not has_assistant_response:
        return None, f"role_filtered:{role}"
    rt = payload.get("reasoning_trace")
    thinking_source = _normalized_text(payload.get("thinking_source")) or "none"
    reasoning_content = _normalized_text(payload.get("reasoning_content"))
    inline_think_content = _normalized_text(payload.get("inline_think_content"))
    spark_meta = payload.get("spark_meta") if isinstance(payload.get("spark_meta"), dict) else {}
    trace_verb = _normalized_text((spark_meta or {}).get("trace_verb"))
    thought_capture_step = _normalized_text((spark_meta or {}).get("thought_capture_step"))
    if (
        trace_verb == "chat_general"
        and thought_capture_step == "llm_chat_general"
        and inline_think_content
    ):
        return inline_think_content, "inline_think_content.chat_general_llm_chat_general"
    if thinking_source == "provider_reasoning" and reasoning_content:
        return reasoning_content, "reasoning_content.provider"
    if thinking_source.startswith("inline_think") and inline_think_content:
        return inline_think_content, f"inline_think_content.{thinking_source}"
    if isinstance(rt, dict):
        candidate = _normalized_text(rt.get("content"))
        if candidate:
            return candidate, f"reasoning_trace.content({thinking_source})"
    elif isinstance(rt, str):
        candidate = _normalized_text(rt)
        if candidate:
            return candidate, "reasoning_trace.string"
    if reasoning_content:
        return reasoning_content, "reasoning_content"
    if inline_think_content:
        return inline_think_content, "inline_think_content"
    traces = payload.get("metacog_traces")
    if isinstance(traces, list):
        for idx, trace in enumerate(traces):
            if not isinstance(trace, dict):
                continue
            trace_role = str(trace.get("trace_role") or trace.get("role") or "").strip().lower()
            if trace_role and trace_role != "reasoning":
                continue
            candidate = _normalized_text(trace.get("content"))
            if candidate:
                return candidate, f"metacog_traces[{idx}].content"
    return None, "none"


def _chat_history_thought_for_merge(sess: Any, filtered_data: dict[str, Any], raw_data: dict[str, Any]) -> Optional[str]:
    incoming = _normalized_text(filtered_data.get("thought_process"))
    candidate_id = filtered_data.get("id") or filtered_data.get("correlation_id") or raw_data.get("correlation_id")
    if not candidate_id:
        return incoming
    # _lock_chat_history_row(): code review follow-up (2026-08-19) caught
    # this function's caller doesn't acquire it until well after this SELECT
    # runs (_write_row's own lock, ~160 lines later in the same function) --
    # so this read raced a concurrent turn-path write for the same id with
    # nothing serializing it, same failure shape _apply_spark_meta_patch was
    # fixed for. Self-contained here rather than relying on caller ordering,
    # matching _apply_spark_meta_patch/_back_populate_chat_spark_meta_from_
    # telemetry's own pattern.
    #
    # Deliberately UNCONDITIONAL -- see _apply_spark_meta_patch's own
    # comment on this exact point (a second review pass, 2026-08-19, caught
    # that gating this on routing_enabled reopens the race, because the
    # writer-side locks this serializes against are themselves
    # unconditional). Yes, this means a chat turn write now acquires this
    # same advisory lock twice in one call (once here, once again at
    # _write_row's own pre-existing call site further down) -- confirmed
    # harmless: pg_advisory_xact_lock is reentrant per session/transaction,
    # both calls target the same row id, and the redundant round trip is
    # accepted as the cost of not having to reason about call-order
    # coupling between this function and its caller.
    _lock_chat_history_row(sess, str(candidate_id))
    existing = (
        sess.query(ChatHistoryLogSQL)
        .filter(
            (ChatHistoryLogSQL.id == str(candidate_id))
            | (ChatHistoryLogSQL.correlation_id == str(candidate_id))
        )
        .first()
    )
    # Not routing-aware before this fix (code review on the substrate-purge
    # branch, 2026-08-19): a row already routed to aitown_chat_history_log
    # (PR #1743) was invisible here, so an existing AI-Town thought_process
    # was silently dropped in favor of the incoming value on every merge.
    if existing is None and settings.sql_writer_aitown_routing_enabled:
        existing = (
            sess.query(AitownChatHistoryLogSQL)
            .filter(
                (AitownChatHistoryLogSQL.id == str(candidate_id))
                | (AitownChatHistoryLogSQL.correlation_id == str(candidate_id))
            )
            .first()
        )
    existing_thought = _normalized_text(getattr(existing, "thought_process", None)) if existing is not None else None
    if existing_thought:
        return existing_thought
    return incoming


def _back_populate_chat_spark_meta_from_telemetry(sess: Any, corr_id: Any, filtered_data: dict[str, Any]) -> bool:
    """SparkTelemetrySQL writes back-populate the corresponding chat_history_log
    row's spark_meta ("Bi-Directional Metadata Sync"). Extracted to its own
    function (code review on the substrate-purge branch, 2026-08-19) so the
    routing-awareness fix below is directly unit-testable: this branch used
    to only ever query ChatHistoryLogSQL, so telemetry for a correlation_id
    already routed to aitown_chat_history_log (PR #1743) silently
    back-populated nothing -- no error, just a missed spark_meta merge.

    Callers MUST hold `_lock_chat_history_row(sess, corr_id)` before calling
    this if their session hasn't already acquired it for this row (this
    function does so itself) -- same race `_apply_spark_meta_patch` and
    `_resolve_chat_history_model_cls` guard against: a concurrent turn-path
    write for the same row.

    Deliberately UNCONDITIONAL, not gated on
    sql_writer_aitown_routing_enabled -- see _apply_spark_meta_patch's own
    comment for why an earlier version of this gate was wrong (a second
    review pass, 2026-08-19, caught that it reopens the very race this
    fix exists to close, since the writer-side locks stay unconditional).
    Accepted cost: on the common miss case (a telemetry tick whose
    correlation_id has no matching chat row at all -- background/non-chat
    telemetry), this now pays for a lock round trip plus up to 2
    `with_for_update()` SELECTs instead of 1 unlocked SELECT. Not optimized
    away because there is currently no cheap way to distinguish "this will
    be a miss" from "this could race a concurrent write" ahead of taking
    the lock.

    Returns True if a chat_history_log row was found and updated.
    """
    _lock_chat_history_row(sess, str(corr_id))
    meta_for_chat = _spark_meta_minimal(filtered_data)
    chat_model_cls = ChatHistoryLogSQL
    # .with_for_update(): review follow-up (2026-08-19) -- this is a
    # read-modify-write of spark_meta (merge below, then UPDATE) with the
    # same lost-update shape _apply_spark_meta_patch's own review finding
    # already fixed on its side: two concurrent telemetry writes for the
    # same correlation_id could each read the same starting spark_meta and
    # the second UPDATE would clobber the first's merged keys. Added here
    # for parity rather than left as an unexplained asymmetry between two
    # near-identical patterns added in the same commit.
    existing_chat = (
        sess.query(ChatHistoryLogSQL)
        .filter(ChatHistoryLogSQL.correlation_id == corr_id)
        .with_for_update()
        .first()
    )
    if existing_chat is None and settings.sql_writer_aitown_routing_enabled:
        existing_chat = (
            sess.query(AitownChatHistoryLogSQL)
            .filter(AitownChatHistoryLogSQL.correlation_id == corr_id)
            .with_for_update()
            .first()
        )
        if existing_chat is not None:
            chat_model_cls = AitownChatHistoryLogSQL
    if existing_chat is None:
        # debug, not error: unlike a spark_meta *patch* (which always names
        # a specific row that's expected to exist), a telemetry tick's
        # correlation_id commonly has no matching chat_history_log row at
        # all (background/non-chat telemetry) -- that's an expected miss,
        # not an operator-actionable failure. Logged at all only because
        # review (2026-08-19) found this branch previously gave zero
        # signal distinguishing "nothing to do" from a real routing miss.
        logger.debug("spark_telemetry_chat_backfill_missing_row correlation_id=%s", corr_id)
        return False
    merged = _merge_spark_meta(
        getattr(existing_chat, "spark_meta", None),
        meta_for_chat,
        source="telemetry",
    )
    stmt = (
        update(chat_model_cls)
        .where(chat_model_cls.correlation_id == corr_id)
        .values(spark_meta=merged)
    )
    sess.execute(stmt)
    sess.commit()
    return True


def _map_spark_to_telemetry_row(
    kind: str,
    payload: Any,
    *,
    envelope_correlation_id: Optional[str],
    envelope_id: Optional[str],
) -> Optional[Dict[str, Any]]:
    if normalize_spark_state_snapshot is None or normalize_spark_telemetry is None:
        return None

    if kind == "spark.state.snapshot.v1":
        snapshot = normalize_spark_state_snapshot(payload)
        if snapshot is None:
            return None
        phi_components = snapshot.phi if isinstance(snapshot.phi, dict) else {}
        metadata = snapshot.metadata if isinstance(snapshot.metadata, dict) else {}
        snapshot_dict = snapshot.model_dump(mode="json")
        metadata = dict(metadata)
        metadata["spark_state_snapshot"] = snapshot_dict
        correlation_id = snapshot.correlation_id or envelope_correlation_id or envelope_id
        if not correlation_id:
            return None
        return {
            "correlation_id": str(correlation_id),
            "timestamp": snapshot.snapshot_ts,
            "phi": phi_components.get("coherence"),
            "novelty": phi_components.get("novelty"),
            "trace_mode": snapshot.trace_mode,
            "trace_verb": snapshot.trace_verb,
            "metadata_": metadata,
        }

    telemetry = normalize_spark_telemetry(payload)
    if telemetry is None:
        return None

    correlation_id = telemetry.correlation_id or envelope_correlation_id
    if not correlation_id:
        return None

    metadata = telemetry.metadata if isinstance(telemetry.metadata, dict) else {"raw_metadata": str(telemetry.metadata)}
    metadata = dict(metadata)

    snapshot = telemetry.state_snapshot
    if snapshot is None and isinstance(metadata.get("spark_state_snapshot"), dict):
        snapshot = normalize_spark_state_snapshot(metadata.get("spark_state_snapshot"))

    if snapshot is not None:
        metadata["spark_state_snapshot"] = snapshot.model_dump(mode="json")

    phi_components = snapshot.phi if snapshot is not None and isinstance(snapshot.phi, dict) else {}
    phi_value = telemetry.phi if telemetry.phi is not None else phi_components.get("coherence")
    novelty_value = telemetry.novelty if telemetry.novelty is not None else phi_components.get("novelty")
    ts_value = _coerce_sql_timestamp(telemetry.timestamp) if telemetry.timestamp else None
    if ts_value is None:
        return None

    return {
        "correlation_id": str(correlation_id),
        "timestamp": ts_value,
        "phi": phi_value,
        "novelty": novelty_value,
        "trace_mode": telemetry.trace_mode,
        "trace_verb": telemetry.trace_verb,
        "stimulus_summary": telemetry.stimulus_summary,
        "metadata_": metadata,
    }


def _safe_set(obj: Any, field: str, value: Any) -> None:
    if hasattr(obj, field):
        setattr(obj, field, value)


def _record_refusal(values: Mapping[str, Any], *, saved_run_id: str | None, saved_attempt: int | None) -> None:
    """Store that this reply was not saved, and why (issue #5699). One row per turn; a repeat changes nothing.

    Its own session, because every caller rolls its own back. Best-effort: the refusal stands either way, and the
    ``chat_reply_refused`` line is already logged. Live chat has no turn id of its own: there it is the message id."""
    sess = session_factory()
    try:
        run_id = values.get("reply_run_id") or None
        sess.execute(pg_insert(ChatReplyRefusalSQL).values(
            turn_id=str(values.get("reply_turn_id") or values["id"]), chat_correlation_id=str(values["id"]),
            run_id=run_id, attempt=values.get("reply_attempt"), saved_run_id=saved_run_id, saved_attempt=saved_attempt,
            reason="later_attempt_saved" if run_id and run_id == saved_run_id else "another_writer_saved",
        ).on_conflict_do_nothing())
        sess.commit()
    except Exception:  # noqa: BLE001
        sess.rollback()
        logger.warning("chat_reply_refusal_not_stored id=%s", values["id"], exc_info=True)
    finally:
        sess.close()


def _reply_verdict(sess: Any, model_cls: type, values: Mapping[str, Any]) -> str:
    """May this write touch the saved chat row? One message gets one reply (issue #5683).

    ``refused``: the row already holds a reply that another writer produced (live chat, or another durable
    run), or a later attempt of the same run did. ``replaces``: this run replaces its own earlier text. The attempt
    number can be equal: a GPU take-back runs the turn again without spending an attempt. Between two texts with an
    equal number the last event to arrive wins, which can be the older one (issue #5656).
    ``ok``: anything else. Live chat over live chat is NULL against NULL, so it is always ``ok``.

    The caller holds ``_lock_chat_history_row`` for this id, so the answer stays true until it commits.
    """
    row = sess.query(model_cls.response, model_cls.reply_run_id, model_cls.reply_attempt).filter(
        model_cls.id == values["id"]).first()
    if row is None or not str(row[0] or "").strip():
        return "ok"
    run_id, attempt = values.get("reply_run_id") or None, int(values.get("reply_attempt") or 0)
    saved_run_id, saved_attempt = row[1] or None, int(row[2] or 0)
    if saved_run_id != run_id or (run_id and attempt < saved_attempt):
        logger.warning(
            "chat_reply_refused id=%s saved_by=%s saved_attempt=%s refused_writer=%s refused_attempt=%s",
            values["id"], saved_run_id or "live", saved_attempt, run_id or "live", attempt)
        if str(values.get("response") or "").strip():
            _record_refusal(values, saved_run_id=saved_run_id, saved_attempt=row[2])
        return "refused"
    text_now = str(values.get("response") or "").strip()
    if run_id and text_now and (attempt > saved_attempt or text_now != str(row[0]).strip()):
        logger.info("chat_reply_replaced id=%s run=%s attempt=%s -> %s",
                    values["id"], run_id, saved_attempt, attempt)
        return "replaces"
    return "ok"


def _drop_replaced_thought(sess: Any, model_cls: type, row_id: Any) -> None:
    """The saved thought belongs to the text being replaced. Merging only fills or keeps it, so clear it first."""
    sess.execute(update(model_cls).where(model_cls.id == row_id).values(thought_process=None))


def _message_reply_refused(sess: Any, data: Mapping[str, Any], content: Any) -> bool:
    """``_reply_verdict`` again, right before the reply's chat_message row is merged, in the merge's own transaction.

    ``_ensure_chat_history_from_message`` commits in its own session, so its lock is gone by now: a later attempt or
    another writer may have saved since, or it may have failed and answered nothing. The lock taken here is held until
    the caller commits. When the check itself fails, a durable reply raises (the event goes to the fallback log), and
    a live one is written as it always was."""
    values = {"id": str(data.get("correlation_id")), "client_meta": data.get("client_meta"), "response": content,
              "reply_run_id": data.get("reply_run_id"), "reply_attempt": data.get("reply_attempt"),
              "reply_turn_id": data.get("reply_turn_id")}
    try:
        _lock_chat_history_row(sess, values["id"])
        return _reply_verdict(sess, _resolve_chat_history_model_cls(sess, values), values) == "refused"
    except Exception:
        sess.rollback()
        if values["reply_run_id"]:
            raise
        logger.warning("chat_reply_check_failed id=%s", values["id"], exc_info=True)
        return False


def _ensure_chat_history_from_message(
    correlation_id: str,
    session_id: str | None,
    role: str,
    content: str,
    memory_status: str | None,
    memory_tier: str | None,
    client_meta: Any,
    model: str | None = None,
    speaker: str | None = None,
    reply_run_id: str | None = None,
    reply_attempt: int | None = None,
    reply_turn_id: str | None = None,
) -> bool:
    """Merge a single chat message into its turn's chat_history_log row.

    False: another writer's reply is saved there (``_reply_verdict``), so nothing was written and the
    caller must not write its chat_message row either. True otherwise.

    Runs in its OWN session, deliberately. This used to share the caller's
    session with the ``chat_message`` write, which meant a conflict raised here
    rolled the whole transaction back and silently destroyed the chat_message
    row too -- while the log line blamed ``chat_message``, a table that never had
    a duplicate. Chat history is a best-effort projection of the message; it must
    never be able to take the message itself down with it.
    """
    if not correlation_id:
        return True
    rid = str(correlation_id)
    writer = {"id": rid, "reply_run_id": reply_run_id, "reply_attempt": reply_attempt, "reply_turn_id": reply_turn_id,
              "response": content if role == "assistant" else None}

    values: dict[str, Any] = {"id": rid, "correlation_id": rid}
    # Only the half this message actually carries. The other half stays absent
    # rather than being seeded as '', so it is never a candidate for overwrite.
    if role == "user":
        values["prompt"] = content
    elif role == "assistant":
        values["response"] = content
        # Stamped only with the reply itself: a user line that named the run could make a refused run look
        # like the writer of a live reply.
        if reply_run_id:
            values["reply_run_id"] = reply_run_id
            values["reply_attempt"] = reply_attempt
            values["reply_turn_id"] = reply_turn_id
        # `model`/`speaker` were already present on ChatHistoryMessageV1 and
        # already reaching this function's caller (room_claude_relay sets
        # `model`, everything sets `speaker`) but were silently dropped here --
        # never forwarded into `values`, so `response_identity` stayed unset on
        # every message-path row regardless of what the producer sent. Prefer
        # the real served model-card name; fall back to a human-readable
        # responder name (e.g. "Orion", "Claude") when no model is known.
        response_identity = str(model or speaker or "").strip()
        if response_identity:
            values["response_identity"] = response_identity
    else:
        return True
    if session_id:
        values["session_id"] = str(session_id)
    if memory_status:
        values["memory_status"] = memory_status
    if memory_tier:
        values["memory_tier"] = memory_tier
    if client_meta:
        values["client_meta"] = _json_sanitize(client_meta)

    # session_factory(), not get_session(): the latter is a thread-local
    # scoped_session and would hand back the caller's own session, so the
    # transactions would still be shared and remove_session() would tear the
    # caller's session out from under it.
    own_sess = session_factory()
    try:
        # Fill-only: a message must never overwrite what the turn event already
        # wrote. Reproduces the old per-field `if not existing.<col>` guards.
        _lock_chat_history_row(own_sess, values["id"])
        model_cls = _resolve_chat_history_model_cls(own_sess, values)
        verdict = _reply_verdict(own_sess, model_cls, writer)
        if verdict == "refused":
            own_sess.rollback()
            return False
        # A run's new text replaces its own earlier text here too, or the row and the chat_message row
        # could end on different texts.
        if verdict == "replaces":
            _drop_replaced_thought(own_sess, model_cls, rid)
        upsert_chat_history_row(own_sess, values, incoming_wins=verdict == "replaces", model_cls=model_cls)
        own_sess.commit()
        return True
    except Exception:
        own_sess.rollback()
        raise
    finally:
        own_sess.close()


def _write_field_goal_episode(goal: FieldGoalProvenanceV1, envelope_id: str | None) -> bool:
    """Fold one validated goal into field_goal_episode (#3924). False = duplicate artifact."""
    from app.field_goal_episode import fold_goal

    sess = get_session()
    try:
        outcome = fold_goal(sess, goal, envelope_id=envelope_id)
        sess.commit()
    except Exception:
        sess.rollback()
        raise
    finally:
        remove_session()
    written = outcome != "duplicate"
    write_health.mark_written(written, FieldGoalEpisodeSQL.__tablename__)
    if not written:
        logger.info("field_goal_episode duplicate artifact_id=%s skipped", goal.artifact_id)
    return written


def _normalize_home_cooling_sample_payload(write_data: dict) -> dict:
    """Map ``home.cooling.sample.v1`` onto HomeCoolingSampleSQL columns.

    Nested controller/device/measurements/state/provenance objects are flattened
    for indexed history queries. The full validated payload is kept in
    ``payload_json``.
    """
    full_payload = dict(write_data)
    out = dict(write_data)

    measurements = out.pop("measurements", None)
    if isinstance(measurements, dict):
        for key in ("cooling_watts", "cooling_volts", "cooling_amps"):
            value = measurements.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out[key] = float(value)
            elif key in measurements:
                out[key] = value

    controller = out.pop("controller", None)
    if isinstance(controller, dict) and "ready" in controller:
        out["controller_ready"] = bool(controller["ready"])

    device = out.pop("device", None)
    if isinstance(device, dict) and "online" in device:
        out["device_online"] = bool(device["online"])

    state = out.pop("state", None)
    if isinstance(state, dict) and "switch_on" in state:
        out["switch_on"] = state.get("switch_on")
    if isinstance(state, dict) and state.get("stale") is not None:
        out["stale"] = bool(state["stale"])

    provenance = out.pop("provenance", None)
    if isinstance(provenance, dict) and provenance.get("zwave_node_id") is not None:
        out["zwave_node_id"] = int(provenance["zwave_node_id"])
    if (
        isinstance(provenance, dict)
        and isinstance(provenance.get("sample_age_sec"), (int, float))
        and not isinstance(provenance["sample_age_sec"], bool)
    ):
        out["sample_age_sec"] = float(provenance["sample_age_sec"])

    # Live path often hands us model_dump() without mode="json", so nested
    # datetime values (ts, etc.) would blow up JSON/JSONB binding. Sanitize.
    out["payload_json"] = _json_sanitize(full_payload)
    out.pop("schema_name", None)
    out.pop("schema", None)
    return out


def _normalize_env_sample_payload(
    write_data: dict,
    *,
    float_keys: tuple[str, ...],
    int_keys: tuple[str, ...],
    state_keys: tuple[str, ...],
) -> dict:
    """Flatten a pan-1 env sample (office or closet) onto its SQL columns.

    Nested sensor/measurements/state/provenance objects are flattened. A stale
    sample has no measurements, so the reading columns stay NULL -- never 0.
    """
    full_payload = dict(write_data)
    out = dict(write_data)

    sensor = out.pop("sensor", None)
    if isinstance(sensor, dict):
        if sensor.get("id") is not None:
            out["sensor_id"] = str(sensor["id"])
        if "online" in sensor:
            out["sensor_online"] = bool(sensor["online"])

    measurements = out.pop("measurements", None)
    if isinstance(measurements, dict):
        for key in float_keys:
            value = measurements.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out[key] = float(value)
        for key in int_keys:
            value = measurements.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                out[key] = value

    state = out.pop("state", None)
    if isinstance(state, dict):
        for key in ("stale", *state_keys):
            if state.get(key) is not None:
                out[key] = bool(state[key])

    provenance = out.pop("provenance", None)
    if isinstance(provenance, dict):
        age = provenance.get("sample_age_sec")
        if isinstance(age, (int, float)) and not isinstance(age, bool):
            out["sample_age_sec"] = float(age)
        seq = provenance.get("frame_seq")
        if isinstance(seq, int) and not isinstance(seq, bool):
            out["frame_seq"] = seq

    out["payload_json"] = _json_sanitize(full_payload)
    out.pop("schema_name", None)
    out.pop("schema", None)
    return out


def _normalize_office_env_sample_payload(write_data: dict) -> dict:
    """Map ``office.env.sample.v1`` onto OfficeEnvSampleSQL columns."""
    return _normalize_env_sample_payload(
        write_data,
        float_keys=("office_temp_c", "office_humidity_pct", "office_lux"),
        int_keys=(
            "office_eco2_ppm", "office_tvoc_ppb",
            "office_pm1_ug_m3", "office_pm25_ug_m3", "office_pm10_ug_m3",
        ),
        state_keys=("air_warming", "light_saturated"),
    )


def _normalize_closet_env_sample_payload(write_data: dict) -> dict:
    """Map ``closet.env.sample.v1`` onto ClosetEnvSampleSQL columns."""
    return _normalize_env_sample_payload(
        write_data,
        float_keys=("closet_temp_c", "closet_humidity_pct"),
        int_keys=("closet_co2_ppm",),
        state_keys=(),
    )


def _normalize_biometrics_cluster_payload(write_data: dict) -> dict:
    """Map a ``biometrics.cluster.v1`` payload onto BiometricsClusterSQL's columns.

    Two jobs the generic key-to-column filter in ``_write_row`` cannot do:

    1. The payload's occurrence time is ``timestamp``; the column is ``observed_at``,
       deliberately distinct from the row's ``created_at`` write time. Settlement
       windows range over occurrence time, so this mapping is load-bearing, not
       cosmetic.
    2. The fleet watts live INSIDE ``measurements``. They are hoisted into real float
       columns so a time-range aggregate can use a btree instead of extracting JSONB
       per row. ``measurements`` is still stored whole alongside them.

    A key absent from ``measurements`` means UNMEASURED and stays None. It must never
    become 0.0 -- that would invent a reading no instrument produced, and every
    downstream sum would silently treat an unseen machine as a machine drawing nothing.
    """
    out = dict(write_data)

    ts = out.pop("timestamp", None)
    if ts is not None and out.get("observed_at") is None:
        out["observed_at"] = ts

    measurements = out.get("measurements")
    if isinstance(measurements, dict):
        for key in ("pdu_watts", "chassis_watts", "gpu_watts_total", "cpu_watts_total", "gpu_count"):
            value = measurements.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out[key] = float(value)
    return out


# Set at boot by main.py after checking information_schema. Until the
# vision_events.stream_id column exists, the key is stripped from writes
# (VisionEventSQL.stream_id is deferred, so no SELECT/INSERT names it) rather
# than every vision event failing on UndefinedColumn.
_VISION_EVENTS_STREAM_ID_READY = True


def set_vision_events_stream_id_ready(ready: bool) -> None:
    global _VISION_EVENTS_STREAM_ID_READY
    _VISION_EVENTS_STREAM_ID_READY = bool(ready)


# Set at boot after information_schema. Until chat_history_log.turn_origin
# exists, the key is stripped from that table's writes. The turn still lands.
# The stamp is the only thing omitted. Same for the AI Town mirror. Default
# false: a missed boot check drops the stamp rather than losing the turn.
_CHAT_HISTORY_TURN_ORIGIN_READY = False
_AITOWN_CHAT_TURN_ORIGIN_READY = False


def set_chat_turn_origin_ready(*, chat: bool, town: bool) -> None:
    global _CHAT_HISTORY_TURN_ORIGIN_READY, _AITOWN_CHAT_TURN_ORIGIN_READY
    _CHAT_HISTORY_TURN_ORIGIN_READY = bool(chat)
    _AITOWN_CHAT_TURN_ORIGIN_READY = bool(town)


def omit_unready_turn_origin(sql_model_cls: type, data: dict) -> dict:
    """Copy data and drop turn_origin when that table's column is not there yet."""
    out = dict(data)
    if sql_model_cls is ChatHistoryLogSQL and not _CHAT_HISTORY_TURN_ORIGIN_READY:
        out.pop("turn_origin", None)
    elif sql_model_cls is AitownChatHistoryLogSQL and not _AITOWN_CHAT_TURN_ORIGIN_READY:
        out.pop("turn_origin", None)
    return out


def _replace_degraded_structure(sess, data: dict) -> bool:
    """One clean row may replace a degraded Layer 2 hour. Any failure leaves the stored row."""
    try:
        from app.models.whole_body_structure import replace_degraded_structure_row

        replaced = replace_degraded_structure_row(sess, data)
    except Exception:
        sess.rollback()
        logger.warning("whole_body_structure_replace_failed", exc_info=True)
        return False
    if replaced:
        logger.info("whole_body_structure_degraded_replaced structure_id=%s", data.get("structure_id"))
    return replaced


def _row_kwargs(sql_model_cls, write_data: dict) -> dict:
    """Map a payload onto ORM attribute names.

    ``metadata_ = Column("metadata")`` keeps ``column.key`` as ``metadata`` and
    the attribute key as ``metadata_``. A payload key ``metadata`` then matches
    neither, and the generic loop drops the dict. The same drop hits
    ``metadata_json`` and ``meta``.

    ``metadata_`` and ``metadata_json`` get the dict back on every model that
    uses that attribute. ``meta`` is not one rule: ``ChatGptMessageSQL`` nests
    the dict under ``message_metadata`` later in ``_write_row``, and
    ``ChatMessageSQL`` has no ``metadata`` field on its schema. The three
    ChatGPT tables that publish ``metadata`` and have no later copy get it here.
    """
    mapper = inspect(sql_model_cls)
    col_key_by_name = {col.name: col.key for col in mapper.columns}
    valid_keys = set(attr.key for attr in mapper.attrs)
    filtered: dict = {}
    for key, value in write_data.items():
        mapped = col_key_by_name.get(key, key)
        if mapped in valid_keys:
            filtered[mapped] = value
    payload_meta = write_data.get("metadata")
    if isinstance(payload_meta, dict):
        copied = _json_sanitize(deepcopy(payload_meta))
        for attr in ("metadata_", "metadata_json"):
            if attr in valid_keys and attr not in filtered:
                filtered[attr] = copied
        if (
            sql_model_cls in (
                ChatGptConversationSQL,
                ChatGptDerivedExampleSQL,
                ChatGptImportRunSQL,
            )
            and "meta" in valid_keys
            and "meta" not in filtered
        ):
            filtered["meta"] = copied
    return filtered


def _write_row(sql_model_cls, data: dict) -> bool | None:
    sess = get_session()
    try:
        mapper = inspect(sql_model_cls)
        write_data = omit_unready_turn_origin(sql_model_cls, data)
        if sql_model_cls is VisionEventSQL and not _VISION_EVENTS_STREAM_ID_READY:
            write_data.pop("stream_id", None)
        if sql_model_cls is NotificationRequestDB:
            write_data = _normalize_notification_request_payload(write_data)
        if sql_model_cls is BiometricsClusterSQL:
            write_data = _normalize_biometrics_cluster_payload(write_data)
        if sql_model_cls is HomeCoolingSampleSQL:
            write_data = _normalize_home_cooling_sample_payload(write_data)
        if sql_model_cls is OfficeEnvSampleSQL:
            write_data = _normalize_office_env_sample_payload(write_data)
        if sql_model_cls is ClosetEnvSampleSQL:
            write_data = _normalize_closet_env_sample_payload(write_data)

        valid_keys = set(attr.key for attr in mapper.attrs)
        filtered_data = _row_kwargs(sql_model_cls, write_data)

        # Ensure we never insert NULL primary keys when upstream omits them.
        if "telemetry_id" in valid_keys and not filtered_data.get("telemetry_id"):
            filtered_data["telemetry_id"] = str(uuid.uuid4())

        if sql_model_cls in (ChatMessageSQL, ChatGptMessageSQL) and "id" in valid_keys and not filtered_data.get("id"):
            mid = write_data.get("message_id") or write_data.get("id")
            filtered_data["id"] = str(mid) if mid else str(uuid.uuid4())

        if sql_model_cls in (ChatHistoryLogSQL, ChatGptLogSQL) and ("id" in valid_keys) and not filtered_data.get("id"):
            filtered_data["id"] = filtered_data.get("correlation_id") or str(uuid.uuid4())
        if _thought_debug_enabled() and sql_model_cls is ChatHistoryLogSQL:
            logger.info(
                "THOUGHT_DEBUG_SQL_WRITE stage=pre_merge corr=%s id=%s prompt_len=%s response_len=%s thought_process_len=%s thought_process_snippet=%r",
                filtered_data.get("correlation_id") or data.get("correlation_id"),
                filtered_data.get("id"),
                _debug_len(filtered_data.get("prompt")),
                _debug_len(filtered_data.get("response")),
                _debug_len(filtered_data.get("thought_process")),
                _debug_snippet(filtered_data.get("thought_process")),
            )
        if sql_model_cls is ChatHistoryLogSQL:
            own_thought = _normalized_text(filtered_data.get("thought_process"))
            preserved_thought = _chat_history_thought_for_merge(sess, filtered_data, data)
            if preserved_thought:
                filtered_data["thought_process"] = preserved_thought
            elif "thought_process" in filtered_data and not _normalized_text(filtered_data.get("thought_process")):
                filtered_data.pop("thought_process", None)
            spark_meta = filtered_data.get("spark_meta")
            top_level_thinking_source = _normalized_text(data.get("thinking_source"))
            if top_level_thinking_source:
                merged_spark_meta = _merge_spark_meta(spark_meta, {"thinking_source": top_level_thinking_source})
                filtered_data["spark_meta"] = merged_spark_meta
            meta_block = data.get("meta") if isinstance(data.get("meta"), dict) else {}
            unc = meta_block.get("llm_uncertainty")
            if not isinstance(unc, dict):
                sm = data.get("spark_meta") if isinstance(data.get("spark_meta"), dict) else {}
                unc = sm.get("llm_uncertainty")
            if isinstance(unc, dict):
                filtered_data["spark_meta"] = _merge_spark_meta(
                    filtered_data.get("spark_meta"), {"llm_uncertainty": unc}
                )
                filtered_data.update(_chat_history_llm_uncertainty_scalars(unc))
            persisted_value = filtered_data.get("thought_process")
            print(
                "===THINK_HOP=== hop=sql_row_ready "
                f"corr={filtered_data.get('correlation_id') or data.get('correlation_id')} "
                f"thought_process_len={len(persisted_value) if persisted_value else 0} "
                f"preview={_preview_text(persisted_value)}",
                flush=True,
            )

        # Standard coercion
        for col in mapper.columns:
            key = col.key
            if key in filtered_data:
                val = filtered_data[key]
                if isinstance(col.type, String) and isinstance(val, uuid.UUID):
                    filtered_data[key] = str(val)
                if isinstance(col.type, DateTime):
                    if isinstance(val, str):
                        try:
                            filtered_data[key] = datetime.fromisoformat(val.replace("Z", "+00:00"))
                        except ValueError:
                            pass
                    elif isinstance(val, (int, float)):
                        try:
                            filtered_data[key] = datetime.fromtimestamp(val)
                        except (ValueError, OSError):
                            pass

        # ---------------------------------------------------------------------
        # 🔄 STRATEGY: Bi-Directional Metadata Sync
        # ---------------------------------------------------------------------

        if sql_model_cls is SparkTelemetrySQL:
            if "metadata_" in valid_keys:
                raw_meta = filtered_data.get("metadata_")
                if raw_meta is None:
                    raw_meta = data.get("metadata") or data.get("metadata_json") or {}
                if not isinstance(raw_meta, dict):
                    raw_meta = {"raw_metadata": str(raw_meta)}
                filtered_data["metadata_"] = _json_sanitize(deepcopy(raw_meta))

            from app.spark_telemetry_persist import upsert_spark_telemetry

            upsert_spark_telemetry(sess, filtered_data)

            corr_id = filtered_data.get("correlation_id")
            if corr_id:
                try:
                    _back_populate_chat_spark_meta_from_telemetry(sess, corr_id, filtered_data)
                except Exception as ex:
                    logger.warning(f"Could not back-populate chat log spark_meta: {ex}")
            return True

        if sql_model_cls in ENERGY_UPSERTS:
            return ENERGY_UPSERTS[sql_model_cls](sess, filtered_data)

        if sql_model_cls is HarnessTurnTraceSQL:
            # Raw write_data, not filtered_data: none of the four source
            # molecules' fields (draft_text, reflection, final_hash, ...) are
            # declared columns on this model -- the whole validated payload
            # is the JSONB value for whichever column its schema_version
            # picks (see app/harness_turn_trace_persist.py).
            return upsert_harness_turn_trace(sess, write_data)

        if sql_model_cls is CockpitTurnSightingSQL:
            return append_cockpit_hop(sess, write_data)

        if sql_model_cls is ChatMessageSQL:
            client_meta = data.get("client_meta")
            if client_meta is not None:
                existing_meta = filtered_data.get("meta") or {}
                if not isinstance(existing_meta, dict):
                    existing_meta = {"raw_meta": str(existing_meta)}
                existing_meta["client_meta"] = _json_sanitize(client_meta)
                filtered_data["meta"] = existing_meta
            try:
                corr_id = data.get("correlation_id")
                session_id = filtered_data.get("session_id") or data.get("session_id")
                role = (filtered_data.get("role") or "").lower()
                content = filtered_data.get("content")
                memory_status = data.get("memory_status")
                memory_tier = data.get("memory_tier")
                # Claude's reply to Orion's help request stays a chat_message row, which names its writer. Readers of
                # chat_history_log take `response` as Orion's words (issue #5685).
                if (corr_id and role in ("user", "assistant") and isinstance(content, str) and content.strip()
                        and not is_help_reply(client_meta)):
                    accepted = _ensure_chat_history_from_message(
                        correlation_id=str(corr_id),
                        session_id=str(session_id) if session_id else None,
                        role=role,
                        content=content,
                        memory_status=memory_status,
                        memory_tier=memory_tier,
                        client_meta=client_meta,
                        model=data.get("model"),
                        speaker=data.get("speaker"),
                        reply_run_id=data.get("reply_run_id"),
                        reply_attempt=data.get("reply_attempt"),
                        reply_turn_id=data.get("reply_turn_id"),
                    )
                    if not accepted:
                        # The merge below replaces by message id: it would swap the text Juniper saw.
                        return None
            except Exception as ex:
                # Its own session now, so this really is contained: the
                # chat_message write below still commits.
                logger.warning(f"Failed to upsert chat_history_log from chat_message: {ex}")
            if data.get("correlation_id") and str(filtered_data.get("role") or "").lower() == "assistant":
                if _message_reply_refused(sess, data, filtered_data.get("content")):
                    sess.rollback()
                    return None

        if sql_model_cls is ChatGptMessageSQL:
            existing_meta = filtered_data.get("meta") or {}
            if not isinstance(existing_meta, dict):
                existing_meta = {"raw_meta": str(existing_meta)}
            export_meta: dict[str, Any] = {}
            for key in (
                "source_message_id",
                "parent_message_id",
                "child_message_ids",
                "content_type",
                "content_blocks",
                "attachments",
                "shared_conversation_id",
            ):
                value = data.get(key)
                if value is not None and value != []:
                    export_meta[key] = _json_sanitize(value)
            message_metadata = data.get("metadata")
            if isinstance(message_metadata, dict):
                export_meta["message_metadata"] = _json_sanitize(message_metadata)
            if export_meta:
                existing_meta.update(export_meta)
                filtered_data["meta"] = existing_meta

        if sql_model_cls in INSERT_ONLY_MODELS:
            try:
                sess.add(sql_model_cls(**filtered_data))
                sess.commit()
                if sql_model_cls is CausalGeometrySnapshotSQL:
                    try:
                        from app.models.causal_geometry_snapshot import (
                            SNAPSHOT_RETENTION_KEEP,
                            prune_old_snapshots,
                        )

                        deleted = prune_old_snapshots(sess)
                        if deleted:
                            sess.commit()
                            logger.info(
                                "causal_geometry_snapshots_pruned deleted=%s keep=%s",
                                deleted,
                                SNAPSHOT_RETENTION_KEEP,
                            )
                    except Exception:
                        sess.rollback()
                        logger.warning(
                            "causal_geometry_snapshots_prune_failed",
                            exc_info=True,
                        )
                elif sql_model_cls is WholeBodyStructureSQL:
                    try:
                        from app.models.whole_body_structure import (
                            STRUCTURE_RETENTION_DAYS,
                            prune_old_structure_rows,
                        )

                        deleted = prune_old_structure_rows(sess)
                        if deleted:
                            sess.commit()
                            logger.info(
                                "whole_body_structure_pruned deleted=%s keep_days=%s",
                                deleted,
                                STRUCTURE_RETENTION_DAYS,
                            )
                    except Exception:
                        sess.rollback()
                        logger.warning("whole_body_structure_prune_failed", exc_info=True)
                return True
            except IntegrityError as e:
                sess.rollback()
                duplicate = (
                    (hasattr(e.orig, "pgcode") and e.orig.pgcode == "23505")
                    or "unique constraint" in str(e).lower()
                    or "duplicate key" in str(e).lower()
                )
                if duplicate:
                    if sql_model_cls is WholeBodyStructureSQL and _replace_degraded_structure(sess, filtered_data):
                        return True
                    logger.info(
                        f"Duplicate entry for {sql_model_cls.__tablename__}, skipping (append-only idempotent write)."
                    )
                    return False
                raise

        if sql_model_cls is OrionProjectSQL:
            # Live open is the bus event, not PsqlStore.insert. Assign the slot here,
            # under the same advisory lock, before the merge writes the row.
            filtered_data = prepare_project_write(sess, filtered_data)
        elif sql_model_cls is OrionProjectIdeaSQL:
            # A redelivered idea or scope event is empty where a later start filled the row.
            filtered_data = prepare_idea_write(sess, filtered_data)

        try:
            if sql_model_cls is ChatHistoryLogSQL:
                # Atomic merge, no SELECT first. The previous SELECT-then-merge
                # raced with the two chat.history.message writes for the same
                # turn: all three could miss, all three would INSERT, and two
                # took a 23505 that the handler below discarded as a duplicate.
                # The turn event is the only one carrying `source`, so it was the
                # reliable casualty -- hence every corrupted row having
                # source IS NULL and exactly one of prompt/response.
                _lock_chat_history_row(sess, filtered_data["id"])
                model_cls = _resolve_chat_history_model_cls(sess, filtered_data)
                verdict = _reply_verdict(sess, model_cls, filtered_data)
                if verdict == "refused":
                    sess.rollback()
                    return None
                if verdict == "replaces":
                    _drop_replaced_thought(sess, model_cls, filtered_data["id"])
                    filtered_data["thought_process"] = own_thought    # not the replaced text's
                if not str(filtered_data.get("response") or "").strip():
                    # No reply in this event, so it must not name a writer for one saved later.
                    filtered_data.pop("reply_run_id", None)
                    filtered_data.pop("reply_attempt", None)
                    filtered_data.pop("reply_turn_id", None)
                upsert_chat_history_row(sess, filtered_data, model_cls=model_cls)
                sess.commit()
                return True
            sess.merge(sql_model_cls(**filtered_data))
            sess.commit()
            return True
        except IntegrityError as e:
            sess.rollback()
            duplicate = (
                (hasattr(e.orig, "pgcode") and e.orig.pgcode == "23505")
                or "unique constraint" in str(e).lower()
                or "duplicate key" in str(e).lower()
            )
            # chat_history_log is NOT idempotent-by-duplicate. One row is
            # assembled from three events that each carry a different subset of
            # columns, so "we already have this id" never means "we already have
            # this content" -- treating it that way is what silently dropped the
            # prompt or the response on ~1 Hub turn in 5. The upsert above should
            # make this unreachable; if it fires anyway, that is a real defect
            # and must be loud, not swallowed.
            if duplicate and sql_model_cls is ChatHistoryLogSQL:
                logger.error(
                    "chat_history_log_duplicate_not_idempotent id=%s corr=%s -- "
                    "upsert path should have merged this; data may be lost",
                    filtered_data.get("id"),
                    filtered_data.get("correlation_id"),
                )
                raise
            # Handle unique constraint violations gracefully (idempotency)
            # Postgres unique violation code is 23505
            if duplicate:
                logger.info(f"Duplicate entry for {sql_model_cls.__tablename__}, skipping (idempotent write).")
                return False
            logger.error(f"IntegrityError writing to {sql_model_cls.__tablename__}: {e}")
            raise e

    finally:
        try:
            sess.close()
        finally:
            remove_session()


def _build_collapse_stored_payload(payload: dict[str, Any], *, correlation_id: str | None) -> CollapseMirrorStoredV1:
    mirror_id = (
        payload.get("id")
        or payload.get("event_id")
        or payload.get("correlation_id")
        or correlation_id
    )
    return CollapseMirrorStoredV1(
        mirror_id=str(mirror_id),
        stored_at=datetime.now(timezone.utc).isoformat(),
        correlation_id=correlation_id,
        is_causally_dense=bool(payload.get("is_causally_dense")),
        summary=str(payload.get("summary") or ""),
        trigger=str(payload.get("trigger") or ""),
        what_changed_summary=payload.get("what_changed_summary"),
        mantra=payload.get("mantra"),
    )


def _build_social_turn_stored_payload(payload: dict[str, Any], *, correlation_id: str | None) -> SocialRoomTurnStoredV1:
    base = dict(payload)
    if correlation_id and not base.get("correlation_id"):
        base["correlation_id"] = correlation_id
    if not base.get("text"):
        prompt = str(base.get("prompt") or "").strip()
        response = str(base.get("response") or "").strip()
        base["text"] = f"User: {prompt}\nOrion: {response}".strip()
    return SocialRoomTurnStoredV1.model_validate(base)


def _extract_calibration_profile_id(actions: list[str]) -> str | None:
    for action in actions:
        if isinstance(action, str) and action.startswith("calibration_profile_id:"):
            value = action.split(":", 1)[1].strip()
            if value:
                return value
    return None


def _affectgpt_multimodal_event_id(
    data_to_process: Dict[str, Any], extra_sql_fields: Dict[str, Any], env: BaseEnvelope
) -> str:
    """JuniperMultimodalAffectV1 has no event_id field of its own (unlike
    the tiling-window text signal) -- key on the correlation_id already
    threading the retina-capture/worker-assess/this-event legs of one
    tick, so a redelivery upserts instead of duplicating. Falls back to
    the envelope id, then a fresh uuid4, in case a producer ever omits
    correlation_id (BaseEnvelope's own field always carries one in
    practice, so this is defensive, not a reachable normal path).

    Extracted as a pure function so the fallback chain is unit-testable
    without needing an invalid BaseEnvelope (correlation_id is a
    required, always-generated uuid there)."""
    return (
        extra_sql_fields.get("correlation_id")
        or data_to_process.get("correlation_id")
        or (str(env.id) if getattr(env, "id", None) else None)
        or str(uuid.uuid4())
    )


def _normalize_endogenous_runtime_record_payload(payload: Any) -> Dict[str, Any]:
    record = EndogenousRuntimeExecutionRecordV1.model_validate(payload)
    return {
        "runtime_record_id": record.runtime_record_id,
        "correlation_id": record.correlation_id,
        "request_id": record.trigger_request.request_id,
        "invocation_surface": record.invocation_surface,
        "trigger_outcome": record.decision.outcome,
        "workflow_type": record.decision.workflow_type,
        "subject_ref": record.subject_ref,
        "anchor_scope": record.trigger_request.anchor_scope,
        "mentor_invoked": record.mentor_invoked,
        "execution_success": record.execution_success,
        "calibration_profile_id": _extract_calibration_profile_id(record.audit_events),
        "materialized_artifact_ids": list(record.materialized_artifact_ids),
        "payload": record.model_dump(mode="json"),
        "created_at": record.created_at,
    }


def _normalize_endogenous_runtime_audit_payload(payload: Any) -> Dict[str, Any]:
    audit = EndogenousRuntimeAuditV1.model_validate(payload)
    return {
        "runtime_record_id": audit.runtime_record_id,
        "invocation_surface": audit.invocation_surface,
        "status": audit.status,
        "workflow_type": audit.workflow_type,
        "decision_outcome": audit.decision_outcome,
        "mentor_invoked": audit.mentor_invoked,
        "cooldown_applied": audit.cooldown_applied,
        "debounce_applied": audit.debounce_applied,
        "error": audit.error,
        "calibration_profile_id": _extract_calibration_profile_id(list(audit.actions)),
        "payload": audit.model_dump(mode="json"),
        "recorded_at": datetime.now(timezone.utc),
    }


def map_world_pulse_situation_brief_row(data: Dict[str, Any]) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    return {
        "topic_id": data.get("topic_id"),
        "run_id": data.get("run_id") or "unknown",
        "title": data.get("title") or "unknown",
        "status": data.get("status") or "developing",
        "tracking_status": data.get("tracking_status") or "candidate",
        "current_assessment": data.get("current_assessment") or "",
        "payload_json": data,
        "schema_version": "v1",
        "created_at": data.get("created_at") or now,
        "updated_at": data.get("updated_at") or now,
    }


def map_world_pulse_situation_change_row(data: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "change_id": data.get("change_id"),
        "topic_id": data.get("topic_id"),
        "run_id": data.get("run_id") or "unknown",
        "change_type": data.get("change_type") or "new_development",
        "payload_json": data,
        "schema_version": "v1",
        "created_at": data.get("created_at") or datetime.now(timezone.utc),
    }


def _normalize_calibration_profile_audit_payload(payload: Any) -> Dict[str, Any]:
    event = CalibrationProfileAuditV1.model_validate(payload)
    return {
        "audit_id": event.audit_id,
        "profile_id": event.profile_id,
        "previous_profile_id": event.previous_profile_id,
        "event_type": event.event_type,
        "operator_id": event.operator_id,
        "rationale": event.rationale,
        "details": event.details,
        "payload": event.model_dump(mode="json"),
        "recorded_at": event.recorded_at,
    }


def _write_fallback(kind: str, correlation_id: str, payload: Any, error: str = None) -> None:
    # Every lost write on the envelope path ends here, so this is where the
    # storage-write organ learns the class. No-op on the grammar path (no
    # envelope outcome in context: those are recorded in the persist helpers).
    write_health.mark_failed(error)
    sess = get_session()
    try:
        safe_payload = payload
        if not isinstance(safe_payload, (dict, list)):
            safe_payload = {"raw": str(payload)}
        safe_payload = _json_sanitize(safe_payload)

        sess.add(
            BusFallbackLog(
                kind=kind,
                correlation_id=correlation_id,
                payload=safe_payload,
                error=error,
                created_at_ts=datetime.now(timezone.utc),
            )
        )
        sess.commit()
    finally:
        try:
            sess.close()
        finally:
            remove_session()


async def _write(
    sql_model_cls,
    schema_cls,
    payload: Any,
    extra_fields: Dict[str, Any] = None,
    *,
    kind: str | None = None,
) -> bool:
    if schema_cls:
        validation_payload, validation_boundary = _payload_for_schema_validation(payload, schema_cls, kind=kind)
        try:
            obj = _coerce_payload(schema_cls, validation_payload)
        except Exception as e:
            payload_keys = sorted(validation_payload.keys()) if isinstance(validation_payload, dict) else []
            logger.error(
                "sql_writer_validation_failed kind=%s schema=%s boundary=%s payload_type=%s payload_keys=%s error=%s",
                kind,
                getattr(schema_cls, "__name__", str(schema_cls)),
                validation_boundary,
                type(validation_payload).__name__,
                payload_keys,
                e,
            )
            raise
        data = (state_history_row(obj) if sql_model_cls is GpuPoolStateSQL else
                physiology_state_row(obj) if sql_model_cls is PhysiologyStateSQL else
                want_ledger_row(obj) if sql_model_cls is WantLedgerSQL else
                orion_docker_call_row(obj) if sql_model_cls is OrionDockerCallSQL else
                orion_turn_step_row(obj) if sql_model_cls is OrionTurnStepSQL else
                orion_host_reach_census_row(obj) if sql_model_cls is OrionHostReachCensusSQL else
                ladder_watch_run_row(obj) if sql_model_cls is LadderWatchRunSQL else
                orion_project_row(obj) if sql_model_cls is OrionProjectSQL else
                orion_project_idea_row(obj) if sql_model_cls is OrionProjectIdeaSQL else
                orion_project_choice_row(obj) if sql_model_cls is OrionProjectChoiceSQL else
                orion_want_event_row(obj) if sql_model_cls is OrionWantEventSQL else
                orion_want_touch_mark_row(obj) if sql_model_cls is OrionWantTouchMarkSQL else
                obj.model_dump() if hasattr(obj, "model_dump") else obj.dict())
        # Cockpit markers (step_index < 0) are not durable audit rows.
        if sql_model_cls is OrionTurnStepSQL and data is None:
            return False
        if sql_model_cls is DispositionNamingSQL:
            # jsonb columns hold the nested packet (datetimes inside); the engine's serializer is
            # plain json.dumps. Top-level written_at stays a datetime for its timestamptz column.
            as_json = obj.model_dump(mode="json")
            for key in ("shown", "evidence_refs", "refused_reasons"):
                data[key] = as_json[key]
    else:
        data = payload if isinstance(payload, dict) else {}

    if extra_fields:
        data.update(extra_fields)

    try:
        written = await asyncio.to_thread(_write_row, sql_model_cls, data)
    except Exception as e:
        logger.error(f"Failed to write to primary table: {e}")
        raise
    # False: an idempotent duplicate skip. None: a chat reply refused by _reply_verdict, which is neither a write nor a
    # duplicate, so nothing is marked and the envelope counts as ``skipped``: the writer chose not to write.
    if written is not None:
        write_health.mark_written(written, getattr(sql_model_cls, "__tablename__", None))
    return bool(written)


def _grammar_persist_with_outcome(fn: Any, *args: Any) -> tuple[Any, dict[str, int] | None]:
    """Run a grammar persist and read what it actually did, in the same executor
    thread (the outcome is a thread-local; run_in_executor does not carry
    contextvars). The persist functions return False/0 for a duplicate AND for a
    swallowed statement cancel or integrity reject; only the outcome tells them apart."""
    from app.grammar_ledger_handler import take_last_grammar_outcome

    take_last_grammar_outcome()
    result = fn(*args)
    return result, take_last_grammar_outcome()


async def _persist_grammar_trace_batch_envelope(
    items: list[GrammarWorkItem],
    *,
    shard: int = 0,
) -> None:
    from app.grammar_ledger_handler import cancel_active_grammar_persist, persist_grammar_trace_batch

    events = [item[1] for item in items]
    trace_id = events[0].trace_id if events else "unknown"
    timeout_sec = max(
        float(settings.sql_writer_grammar_persist_timeout_sec),
        float(settings.sql_writer_grammar_trace_batch_timeout_sec),
    )
    loop = asyncio.get_running_loop()
    executor = _get_grammar_executors()[shard]
    fut = loop.run_in_executor(
        executor, _grammar_persist_with_outcome, persist_grammar_trace_batch, events, shard
    )
    trace_ids = [e.trace_id for e in events]
    started = time.perf_counter()
    try:
        applied, outcome = await asyncio.wait_for(fut, timeout=timeout_sec)
        if outcome is None:
            n_applied = max(0, min(len(events), int(applied or 0)))
            outcome = {"committed": n_applied, "duplicate": len(events) - n_applied}
        write_health.record_grammar_outcome(
            trace_id, outcome, latency_ms=(time.perf_counter() - started) * 1000.0
        )
    except asyncio.TimeoutError:
        write_health.record_grammar(trace_ids, "timeout")
        canceled = cancel_active_grammar_persist(shard)
        logger.error(
            "sql_writer_grammar_trace_batch_timeout shard=%s trace_id=%s events=%s timeout_sec=%s canceled=%s",
            shard,
            trace_id,
            len(events),
            timeout_sec,
            canceled,
        )
        for env, _event, payload, corr_id in items:
            try:
                await asyncio.to_thread(
                    _write_fallback,
                    env.kind,
                    corr_id,
                    payload,
                    f"grammar trace batch timeout after {timeout_sec}s",
                )
            except Exception as exc:
                logger.error(
                    "sql_writer_grammar_fallback_failed trace_id=%s error=%s",
                    trace_id,
                    exc,
                )
    except Exception as exc:
        write_health.record_grammar(trace_ids, write_health.classify_write_error(exc))
        logger.exception(
            "sql_writer_grammar_trace_batch_failed trace_id=%s events=%s error=%s",
            trace_id,
            len(events),
            exc,
        )
        for env, _event, payload, corr_id in items:
            try:
                await asyncio.to_thread(_write_fallback, env.kind, corr_id, payload, str(exc))
            except Exception as fallback_exc:
                logger.error(
                    "sql_writer_grammar_fallback_failed trace_id=%s error=%s",
                    trace_id,
                    fallback_exc,
                )


async def _persist_grammar_event_envelope(
    env: BaseEnvelope,
    *,
    event: GrammarEventV1,
    payload: dict[str, Any],
    corr_id: str,
    shard: int = 0,
) -> None:
    from app.grammar_ledger_handler import cancel_active_grammar_persist, persist_grammar_event

    timeout_sec = float(settings.sql_writer_grammar_persist_timeout_sec)
    loop = asyncio.get_running_loop()
    executor = _get_grammar_executors()[shard]
    fut = loop.run_in_executor(
        executor, _grammar_persist_with_outcome, persist_grammar_event, event, shard
    )
    started = time.perf_counter()
    try:
        applied, outcome = await asyncio.wait_for(fut, timeout=timeout_sec)
        if outcome is None:
            outcome = {"committed" if applied else "duplicate": 1}
        write_health.record_grammar_outcome(
            event.trace_id, outcome, latency_ms=(time.perf_counter() - started) * 1000.0
        )
    except asyncio.TimeoutError:
        write_health.record_grammar([event.trace_id], "timeout")
        canceled = cancel_active_grammar_persist(shard)
        logger.error(
            "sql_writer_grammar_persist_timeout shard=%s event_id=%s trace_id=%s timeout_sec=%s canceled=%s",
            shard,
            event.event_id,
            event.trace_id,
            timeout_sec,
            canceled,
        )
        try:
            await asyncio.to_thread(
                _write_fallback,
                env.kind,
                corr_id,
                payload,
                f"grammar persist timeout after {timeout_sec}s",
            )
        except Exception as exc:
            logger.error(
                "sql_writer_grammar_fallback_failed event_id=%s trace_id=%s error=%s",
                event.event_id,
                event.trace_id,
                exc,
            )
    except Exception as exc:
        write_health.record_grammar([event.trace_id], write_health.classify_write_error(exc))
        logger.exception(
            "sql_writer_grammar_persist_failed event_id=%s trace_id=%s error=%s",
            event.event_id,
            event.trace_id,
            exc,
        )
        try:
            await asyncio.to_thread(_write_fallback, env.kind, corr_id, payload, str(exc))
        except Exception as fallback_exc:
            logger.error(
                "sql_writer_grammar_fallback_failed event_id=%s trace_id=%s error=%s",
                event.event_id,
                event.trace_id,
                fallback_exc,
            )


def _chat_source_platform(client_meta: Any) -> str | None:
    """external_room.platform from a chat.history payload / chat_history_log row.

    Deliberately a thin local reader rather than an import of orion-recall's
    chat_source_tagging.chat_source_platform(): sql-writer does not depend on
    that service's package, and this needs only the platform half (no participant
    name, no text rendering). Handles the dict form (psycopg2 jsonb) and the
    JSON-string form (asyncpg / raw bus payloads) the same way that helper does.
    Returns None for direct hub conversations and for every row predating the
    field -- callers treat None as "not external", the correct default.
    """
    if isinstance(client_meta, str):
        try:
            client_meta = json.loads(client_meta)
        except Exception:
            return None
    if not isinstance(client_meta, dict):
        return None
    external_room = client_meta.get("external_room")
    if not isinstance(external_room, dict):
        return None
    platform = external_room.get("platform")
    return str(platform) if platform else None


def _memory_turn_initiator(prompt: str, client_meta: Any, turn_origin: str | None = None) -> str | None:
    """Who opened a turn, or None when the turn is not memory: "juniper" when she wrote a
    prompt; "orion" for a car clock line (turn_origin car_clock) and for Orion's own
    outreach (client_meta.unsolicited), and for a deeper reply linked to its first one
    (client_meta.turn_depth + parent_correlation_id). Other prompt-less rows -- e.g. Claude speaking
    in the room (client_meta.room_claude, 18 live rows) -- stay out of memory, as before
    2026-10-09. A clock line is checked before the prompt, so its instruction is never
    counted as something Juniper wrote.

    A room_claude row is never memory, even with a prompt (2026-11-12): Hub now keeps
    Juniper's @claude prompt in client_meta.room_claude.prompt, and a side exchange with
    Claude must not become Orion's memory if that text ever reaches the prompt column."""
    meta = client_meta
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:  # noqa: BLE001
            meta = None
    if isinstance(meta, dict) and meta.get("room_claude"):
        return None
    if str(turn_origin or "").strip() == "car_clock":
        return "orion"
    if prompt:
        return "juniper"
    # The raw value, not the parsed one: a JSON-string client_meta is never outreach.
    if isinstance(client_meta, dict) and client_meta.get("unsolicited") is True:
        return "orion"
    # Orion's deeper reply behind a short one: the short reply's row holds her message (orion/hub/turn_depth.py).
    if isinstance(meta, dict) and meta.get("turn_depth") == "thin_then_deep" and meta.get("parent_correlation_id"):
        return "orion"
    return None


def _memory_turn_parent(client_meta: Any) -> str | None:
    """The first reply's id, for the row ``_memory_turn_initiator`` takes as a deeper reply."""
    meta = client_meta
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:  # noqa: BLE001
            return None
    if not isinstance(meta, dict) or meta.get("turn_depth") != "thin_then_deep":
        return None
    return str(meta.get("parent_correlation_id") or "") or None


def _fetch_chat_turn_for_memory_emit(corr_id: str) -> dict | None:
    if not corr_id:
        return None
    sess = get_session()
    try:
        row = (
            sess.query(ChatHistoryLogSQL)
            .filter(ChatHistoryLogSQL.correlation_id == corr_id)
            .first()
        )
        # Not routing-aware before this fix (code review follow-up,
        # 2026-08-19): a 4th primary-table-only blind spot found in the
        # same pass that fixed the other three. For a turn already routed
        # to aitown_chat_history_log (PR #1743), this returned None
        # silently and the caller (_maybe_emit_memory_turn_from_row) just
        # returned without logging -- dropping that turn from memory
        # consolidation (services/orion-memory-consolidation, a real
        # downstream consumer of orion:memory:turn:persisted) with zero
        # trace. Read-only, no lock: called only after the row's own write
        # has already completed (a "turn completes" precondition of the
        # caller), so there is no cross-session commit-visibility race to
        # guard against here, unlike the write/patch-side functions above.
        if row is None and settings.sql_writer_aitown_routing_enabled:
            row = (
                sess.query(AitownChatHistoryLogSQL)
                .filter(AitownChatHistoryLogSQL.correlation_id == corr_id)
                .first()
            )
        if row is None:
            return None
        prompt = str(getattr(row, "prompt", "") or "").strip()
        response = str(getattr(row, "response", "") or "").strip()
        initiated_by = _memory_turn_initiator(
            prompt, getattr(row, "client_meta", None), getattr(row, "turn_origin", None)
        )
        if not response or initiated_by is None:
            return None
        spark_meta = getattr(row, "spark_meta", None)
        if not isinstance(spark_meta, dict):
            spark_meta = {}
        appraisal = spark_meta.get("turn_change_appraisal")
        if isinstance(appraisal, dict) and appraisal.get("turn_change_status") == "ok":
            return None
        return {
            "correlation_id": corr_id,
            "prompt": prompt,
            "response": response,
            "spark_meta": spark_meta,
            "session_id": getattr(row, "session_id", None),
            "source_platform": _chat_source_platform(getattr(row, "client_meta", None)),
            "initiated_by": initiated_by,
            "parent_correlation_id": _memory_turn_parent(getattr(row, "client_meta", None)),
        }
    finally:
        sess.close()
        remove_session()


async def _publish_post_commit(
    bus: Any,
    channel: str,
    msg: BaseEnvelope,
    *,
    log_label: str,
) -> None:
    await publish_with_reconnect(bus, channel, msg, log_label=log_label)


async def _emit_memory_turn_persisted(
    bus: Any,
    *,
    parent_env: BaseEnvelope,
    turn: dict,
) -> None:
    if bus is None or not settings.sql_writer_emit_memory_turn_persisted:
        return
    corr = str(turn["correlation_id"])
    persisted = MemoryTurnPersistedV1(
        correlation_id=corr,
        prompt=str(turn["prompt"]),
        response=str(turn["response"]),
        spark_meta=turn.get("spark_meta") if isinstance(turn.get("spark_meta"), dict) else {},
        session_id=turn.get("session_id"),
        source_platform=turn.get("source_platform"),
        initiated_by=turn.get("initiated_by") or "juniper",
        parent_correlation_id=turn.get("parent_correlation_id"),
    )
    payload = persisted.model_dump(mode="json")
    if persisted.parent_correlation_id is None:
        # orion-memory-consolidation refuses a key it does not know (extra="forbid"), so an ordinary turn keeps its shape.
        payload.pop("parent_correlation_id")
    out_env = parent_env.derive_child(
        kind=MEMORY_TURN_PERSISTED_KIND,
        source=ServiceRef(
            name=settings.service_name,
            version=settings.service_version,
            node=settings.node_name,
        ),
        payload=payload,
        reply_to=None,
    )
    if str(out_env.correlation_id) != corr or str(out_env.payload.get("correlation_id")) != corr:
        logger.error(
            "memory_turn_persisted_corr_mismatch env=%s payload=%s expected=%s",
            out_env.correlation_id,
            out_env.payload.get("correlation_id"),
            corr,
        )
    await _publish_post_commit(
        bus,
        settings.channel_memory_turn_persisted,
        out_env,
        log_label="memory_turn_persisted",
    )


async def _maybe_emit_memory_turn_from_row(
    bus: Any,
    *,
    parent_env: BaseEnvelope,
    corr_id: str,
) -> None:
    turn = await asyncio.to_thread(_fetch_chat_turn_for_memory_emit, corr_id)
    if turn is None:
        return
    try:
        await _emit_memory_turn_persisted(bus, parent_env=parent_env, turn=turn)
    except Exception:
        logger.exception("Failed to emit memory turn persisted event corr=%s", corr_id)


# One orion:memory:turn:persisted per turn (2026-10-02). A Hub turn reaches this writer as a
# `chat.history` turn envelope AND an assistant `chat.history.message.v1`, in either order (both
# orders seen live). Each used to publish, so memory-consolidation judged every turn twice. The
# turn envelope carries the turn's spark_meta (conversation_phase), the row read-back does not, so
# the envelope wins: it claims the correlation id and publishes at once; a message only schedules
# a row-based publish after a short delay, dropped if the envelope claimed the id meanwhile.
# Message-only flows (Collapse Mirror reply) still publish once, from the row.
# In-process and best-effort: a restart inside the delay drops that one publish (the consumer's
# degraded-classify retry still appraises the row); claims expire after an hour.
_MEMORY_TURN_EMIT_CLAIMS: dict[str, float] = {}
_MEMORY_TURN_CLAIM_TTL_SEC = 3600.0
_MEMORY_TURN_CLAIM_MAX = 20000


def _claim_memory_turn_emit(corr_id: str) -> bool:
    """True if this caller may publish the turn for corr_id (first claim within the TTL)."""
    now = time.monotonic()
    if len(_MEMORY_TURN_EMIT_CLAIMS) > _MEMORY_TURN_CLAIM_MAX:
        for key, at in list(_MEMORY_TURN_EMIT_CLAIMS.items()):
            if now - at > _MEMORY_TURN_CLAIM_TTL_SEC:
                _MEMORY_TURN_EMIT_CLAIMS.pop(key, None)
    at = _MEMORY_TURN_EMIT_CLAIMS.get(corr_id)
    if at is not None and now - at <= _MEMORY_TURN_CLAIM_TTL_SEC:
        return False
    _MEMORY_TURN_EMIT_CLAIMS[corr_id] = now
    return True


async def _emit_memory_turn_from_envelope_once(bus: Any, *, parent_env: BaseEnvelope, turn: dict) -> None:
    corr = str(turn["correlation_id"])
    if not _claim_memory_turn_emit(corr):
        logger.info("memory_turn_persisted_duplicate_suppressed corr=%s source=turn_envelope", corr)
        return
    await _emit_memory_turn_persisted(bus, parent_env=parent_env, turn=turn)


async def _emit_memory_turn_from_row_deferred(bus: Any, *, parent_env: BaseEnvelope, corr_id: str) -> None:
    await asyncio.sleep(float(settings.sql_writer_memory_turn_row_emit_delay_sec))
    if not _claim_memory_turn_emit(corr_id):
        logger.info("memory_turn_persisted_duplicate_suppressed corr=%s source=message_row", corr_id)
        return
    await _maybe_emit_memory_turn_from_row(bus, parent_env=parent_env, corr_id=corr_id)


def _schedule_memory_turn_from_row(bus: Any, *, parent_env: BaseEnvelope, corr_id: str) -> None:
    task = asyncio.create_task(_emit_memory_turn_from_row_deferred(bus, parent_env=parent_env, corr_id=corr_id))
    _PENDING_MEMORY_TURN_TASKS.add(task)
    task.add_done_callback(_PENDING_MEMORY_TURN_TASKS.discard)


_PENDING_MEMORY_TURN_TASKS: set = set()


async def handle_envelope(env: BaseEnvelope, *, bus: Any | None = None) -> None:
    if env.kind == "grammar.event.v1":
        payload = env.payload if isinstance(env.payload, dict) else {}
        event = GrammarEventV1.model_validate(payload)
        corr_id = str(env.correlation_id or payload.get("correlation_id") or "")
        _spawn_grammar_persist(env, event=event, payload=payload, corr_id=corr_id)
        return

    async with _get_write_semaphore():
        outcome, token = (
            write_health.begin_envelope(_write_family_for_kind(env.kind))
            if write_health.is_enabled()
            else (None, None)
        )
        started = time.perf_counter()
        error: BaseException | None = None
        try:
            await _handle_envelope_body(env, bus=bus)
        except Exception as exc:
            error = exc
            raise
        finally:
            write_health.end_envelope(outcome, token, started=started, error=error)


def _write_family_for_kind(kind: str) -> str:
    """The table an envelope kind is written to: the storage-write organ's family.

    Mirrors _handle_envelope_body's dispatch: the special-cased kinds first, then
    the route map. A kind with no route reports as ``unrouted``."""
    if kind == "chat.history.spark_meta.patch.v1":
        return "chat_history_log"
    if kind == VISION_CROP_OBSERVATION_KIND:
        return "vision_crop_observation"
    if kind == "spark.state.snapshot.v1":
        return "spark_telemetry"
    if kind == chat_thread_fix.KIND:
        return chat_thread_fix.TABLE
    route_key = settings.route_map.get(kind)
    if route_key and route_key in MODEL_MAP:
        return str(getattr(MODEL_MAP[route_key][0], "__tablename__", route_key))
    return "unrouted"


async def _handle_envelope_body(env: BaseEnvelope, *, bus: Any | None = None) -> None:
    route_key = settings.route_map.get(env.kind)
    payload = env.payload if isinstance(env.payload, dict) else {}

    # Thought-path batch: many segments, one message. The generic row path
    # would try to store the batch as one bus_tract row and fail.
    if env.kind == BUS_TRACT_BATCH_KIND:
        try:
            await asyncio.to_thread(write_tract_batch, payload)
        except Exception as exc:
            logger.exception("bus tract batch write failed")
            await asyncio.to_thread(
                _write_fallback,
                env.kind,
                str(env.correlation_id or ""),
                payload,
                str(exc),
            )
        return

    if env.kind == MIND_ATLAS_BATCH_KIND:
        try:
            await asyncio.to_thread(write_mind_atlas_batch, payload)
        except Exception as exc:
            logger.exception("mind atlas batch write failed")
            await asyncio.to_thread(
                _write_fallback,
                env.kind,
                str(env.correlation_id or ""),
                payload,
                str(exc),
            )
        return

    # Living memory: checked against the stored recall list and the stored reply before it is kept.
    if env.kind in living_memory_persist.KINDS:
        try:
            await asyncio.to_thread(living_memory_persist.write, env.kind, payload)
        except Exception as exc:
            logger.exception("living memory write failed kind=%s", env.kind)
            await asyncio.to_thread(_write_fallback, env.kind, str(env.correlation_id or ""), payload, str(exc))
        return

    # One `recollect fix` of Orion's: all its rows in one transaction, or none. The error it raises holds no words from a chat, and no
    # traceback is logged: the one from the database would hold them.
    if env.kind == chat_thread_fix.KIND:
        try:
            new = await asyncio.to_thread(chat_thread_fix.write, payload)
        except Exception as exc:
            why = str(exc) if isinstance(exc, chat_thread_fix.FixRefused) else type(exc).__name__
            logger.error("chat_thread_fix_not_saved fix_id=%s error=%s", str(payload.get("fix_id"))[:64], why)
            await asyncio.to_thread(_write_fallback, env.kind, str(env.correlation_id or ""), chat_thread_fix.without_words(payload), why)
            return
        write_health.mark_written(new, chat_thread_fix.TABLE)
        logger.info("chat_thread_fix_saved fix_id=%s moves=%s again=%s", str(payload.get("fix_id"))[:64], len(payload["moves"]), not new)
        return

    # Free roam (2026-12-25): one planner decision -> body_roam_decision. No ack: the planner keeps no outbox.
    if env.kind == body_roam_persist.BODY_ROAM_DECISION_KIND:
        await body_roam_persist.handle_roam_decision_envelope(
            env,
            dead_letter=_write_fallback,
            mark_written=write_health.mark_written,
            mark_failed=write_health.mark_failed,
        )
        return

    # Body car Phase 4: store, then ack the Pi on orion:physical_body:stored (also on conflict).
    # Every physical_body.* kind lands here, so an unknown one is dead-lettered and acked as
    # rejected instead of falling to the silent "Unknown kind" path.
    if physical_body_persist.is_physical_body_kind(env.kind):
        await physical_body_persist.handle_physical_body_envelope(
            env,
            bus=bus,
            service=ServiceRef(name=settings.service_name, version=settings.service_version, node=settings.node_name),
            dead_letter=_write_fallback,
            mark_written=write_health.mark_written,
            mark_failed=write_health.mark_failed,
        )
        return

    if env.kind in {"town.sim.scene.resolved.v1", "town.sim.prediction.scored.v1"}:
        if not route_key or route_key not in MODEL_MAP:
            raise RuntimeError(f"town sim kind {env.kind} missing from MODEL_MAP/route_map")
        sql_model, schema_cls = MODEL_MAP[route_key]
        row = schema_cls.model_validate(payload).model_dump(mode="json")
        await _write(sql_model, schema_cls, row, {}, kind=env.kind)
        if bus is not None:
            # Outbox keys on bare scene_id/target_id (not worldId:id).
            # Acking with payload.id would never match and residual rows
            # would crowd pendingOutbox forever (Orion PR #4560 r1).
            event_id = (
                str(row.get("scene_id") or "")
                if env.kind == "town.sim.scene.resolved.v1"
                else str(row.get("target_id") or "")
            )
            await bus.publish(
                "orion:town:sim:stored",
                BaseEnvelope(
                    kind="town.sim.stored.v1",
                    source=ServiceRef(name="orion-sql-writer"),
                    payload=TownSimStoredV1(
                        world_id=str(row.get("world_id") or ""),
                        event_id=event_id,
                        record_kind=env.kind,  # type: ignore[arg-type]
                    ).model_dump(mode="json"),
                ),
            )
        return


    if env.kind == "chat.history.spark_meta.patch.v1":
        await asyncio.to_thread(_apply_spark_meta_patch, payload)
        return

    # One envelope -> N rows (one per crop), with the patio rule re-enforced
    # before insert. See app/vision_crop_persist.py.
    if env.kind == VISION_CROP_OBSERVATION_KIND:
        from app.vision_crop_persist import persist_crop_observation

        try:
            n = await asyncio.to_thread(persist_crop_observation, payload)
            if n:
                write_health.mark_written(True)
            logger.info("Written %s -> vision_crop_observation rows=%s", env.kind, n)
        except Exception as exc:
            logger.error(
                "vision_crop_observation_write_failed corr=%s error=%s "
                "(is services/orion-sql-db/manual_migration_walkway_camera_v1.sql applied?)",
                getattr(env, "correlation_id", None), exc,
            )
            from app.vision_crop_persist import redact_crop_payload

            # Never the raw payload: it carries embeddings, possibly of the
            # patio. The fallback row records that a write was lost, not what.
            await asyncio.to_thread(
                _write_fallback, env.kind, str(getattr(env, "correlation_id", "") or ""),
                redact_crop_payload(env.payload), f"vision_crop_observation write failed: {exc}",
            )
        return

    async def _persist_evidence_units() -> bool:
        try:
            evidence_units = build_evidence_units(
                env.kind,
                env.payload,
                correlation_id=extra_sql_fields.get("correlation_id"),
            )
            if not evidence_units:
                return False
            for unit in evidence_units:
                evidence_row = unit.model_dump(mode="json")
                evidence_row["metadata_json"] = evidence_row.pop("metadata", {})
                await _write(
                    EvidenceUnitSQL,
                    None,
                    evidence_row,
                    {},
                    kind="evidence.unit.v1",
                )
            return True
        except Exception:
            logger.exception(
                "Failed to persist evidence units for kind=%s corr=%s",
                env.kind,
                getattr(env, "correlation_id", None),
            )
            return False
    if env.kind == "metacognitive.trace.v1":
        logger.info(
            "sql_writer_metacog_consumed kind=%s corr=%s route=%s",
            env.kind,
            env.correlation_id,
            route_key,
        )

    # -------------------------------------------------------------------------
    # GLOBAL PRE-PROCESSING: Extract Correlation ID
    # -------------------------------------------------------------------------
    extra_sql_fields: Dict[str, Any] = {}
    if getattr(env, "correlation_id", None):
        extra_sql_fields["correlation_id"] = str(env.correlation_id)
    if env.kind != "chat.history.spark_meta.patch.v1":
        payload = env.payload if isinstance(env.payload, dict) else {}
    reasoning_trace_row: dict[str, Any] | None = None    # written once the turn row is accepted
    if env.kind == "chat.history":
        rt = payload.get("reasoning_trace")
        if isinstance(rt, dict):
            trace_payload = dict(rt)
            trace_payload.setdefault("correlation_id", str(env.correlation_id))
            trace_payload.setdefault("session_id", payload.get("session_id"))
            trace_payload.setdefault("message_id", payload.get("id") or payload.get("correlation_id"))
            trace_payload.setdefault("trace_role", "reasoning")
            trace_payload.setdefault("trace_stage", "post_answer")
            trace_payload.setdefault("model", (payload.get("spark_meta") or {}).get("model") or "unknown")
            reasoning_trace_row = trace_payload

    async def _persist_reasoning_trace() -> None:
        if reasoning_trace_row is None:
            return
        try:
            await _write(MetacognitiveTraceSQL, MetacognitiveTraceV1, reasoning_trace_row, {})
        except Exception as exc:
            logger.warning("Failed to persist reasoning_trace from chat.history corr=%s err=%s", env.correlation_id, exc)

    trace_id = payload.get("trace_id") or payload.get("traceId")
    if trace_id:
        extra_sql_fields["trace_id"] = str(trace_id)
    if env.kind == "substrate.dev_economics_ledger.v1":
        # model_mix is a real dict on the wire schema (DevEconomicsLedgerV1)
        # but DevEconomicsLedgerSQL stores it as a JSON string column
        # (model_mix_json) -- no generic dict->JSON column mapping exists in
        # _write_row, so this is injected explicitly, same pattern as
        # client_meta's own _json_sanitize handling just above.
        extra_sql_fields["model_mix_json"] = json.dumps(payload.get("model_mix") or {})
    memory_status = payload.get("memory_status")
    if memory_status:
        extra_sql_fields["memory_status"] = memory_status
    memory_tier = payload.get("memory_tier")
    if memory_tier:
        extra_sql_fields["memory_tier"] = memory_tier
    memory_reason = payload.get("memory_reason")
    if memory_reason:
        extra_sql_fields["memory_reason"] = memory_reason
    client_meta = payload.get("client_meta")
    if client_meta is not None:
        extra_sql_fields["client_meta"] = _json_sanitize(client_meta)
    thought_process, thought_source = _thought_candidate_and_reason(payload)
    logger.info(
        "sql_writer_thought_selection corr=%s kind=%s reasoning_content_len=%s inline_think_content_len=%s thinking_source=%s selected_source=%s selected_len=%s",
        env.correlation_id,
        env.kind,
        _debug_len(payload.get("reasoning_content")) if isinstance(payload, dict) else 0,
        _debug_len(payload.get("inline_think_content")) if isinstance(payload, dict) else 0,
        payload.get("thinking_source") if isinstance(payload, dict) else None,
        thought_source,
        _debug_len(thought_process),
    )
    if env.kind == "chat.history":
        print(
            "===THINK_HOP=== hop=sql_before_assign "
            f"corr={env.correlation_id} "
            f"source={thought_source or 'none'} "
            f"len={len(thought_process) if thought_process else 0} "
            f"preview={_preview_text(thought_process)} "
            f"payload_keys={sorted(payload.keys()) if isinstance(payload, dict) else type(payload).__name__}",
            flush=True,
        )
    if _thought_debug_enabled() and env.kind == "chat.history":
        logger.info(
            "THOUGHT_DEBUG_SQL_INTAKE stage=chat_history_intake corr=%s payload_keys=%s reasoning_trace_exists=%s reasoning_content_exists=%s inline_think_content_exists=%s thinking_source=%s candidate_source=%s candidate_len=%s candidate_snippet=%r discarded=%s",
            env.correlation_id,
            sorted(list(payload.keys())) if isinstance(payload, dict) else [],
            isinstance(payload.get("reasoning_trace"), dict) or isinstance(payload.get("reasoning_trace"), str),
            bool(str(payload.get("reasoning_content") or "").strip()),
            bool(str(payload.get("inline_think_content") or "").strip()),
            payload.get("thinking_source"),
            thought_source,
            _debug_len(thought_process),
            _debug_snippet(thought_process),
            thought_process is None,
        )
    if thought_process:
        extra_sql_fields["thought_process"] = thought_process
    elif _thought_debug_enabled() and env.kind == "chat.history":
        logger.info(
            "THOUGHT_DEBUG_SQL_INTAKE stage=chat_history_intake_discarded corr=%s reason=%s",
            env.correlation_id,
            thought_source,
        )

    if env.kind.startswith("spark."):
        try:
            _SPARK_CONTRACT_METRICS.observe(env.kind)
            _SPARK_CONTRACT_METRICS.maybe_emit(
                logger,
                node=settings.node_name,
                service=settings.service_name,
            )
            action = _legacy_action(env.kind, settings.spark_legacy_mode_normalized, LEGACY_KINDS)
            if action == "warn":
                logger.warning(
                    "SPARK_LEGACY_DEPRECATED kind=%s mode=warn action=accept_write",
                    env.kind,
                )
            elif action == "drop":
                logger.warning(
                    "SPARK_LEGACY_DEPRECATED kind=%s mode=drop action=skip_write",
                    env.kind,
                )
                return
        except Exception as exc:
            logger.debug("Spark contract metrics emission failed: %s", exc)

    # -------------------------------------------------------------------------
    # 1. SPECIAL CASE: Spark State Snapshot -> SparkTelemetrySQL
    # (Adapts complex snapshot object to flat telemetry row + metadata)
    # -------------------------------------------------------------------------
    if env.kind == "spark.state.snapshot.v1":
        try:
            data_to_process = _map_spark_to_telemetry_row(
                env.kind,
                env.payload,
                envelope_correlation_id=extra_sql_fields.get("correlation_id"),
                envelope_id=str(env.id) if getattr(env, "id", None) else None,
            )
            if not data_to_process:
                logger.warning("Skipping spark.state.snapshot.v1 write: normalization failed.")
                await asyncio.to_thread(
                    _write_fallback,
                    env.kind,
                    extra_sql_fields.get("correlation_id", ""),
                    env.payload,
                    "spark snapshot normalization failed",
                )
                return
            # WRITE: SKIP Pydantic validation
            await _write(SparkTelemetrySQL, None, data_to_process, {})
            logger.info(f"Written {env.kind} -> spark_telemetry (via adapter)")
            return
        except Exception as e:
            logger.exception(f"Error writing {env.kind} via adapter, falling back.")
            await asyncio.to_thread(_write_fallback, env.kind, extra_sql_fields.get("correlation_id", ""), env.payload, str(e))
            return

    # -------------------------------------------------------------------------
    # 2. STANDARD ROUTING
    # -------------------------------------------------------------------------
    if route_key and route_key in MODEL_MAP:
        sql_model, schema_model = MODEL_MAP[route_key]
        try:
            data_to_process = env.payload
            if route_key == "ExternalRoomMessageSQL":
                if env.kind == "external.room.post.result.v1":
                    schema_model = ExternalRoomPostResultV1
                elif env.kind == "external.room.turn.skipped.v1":
                    schema_model = ExternalRoomTurnSkippedV1

            if isinstance(data_to_process, dict):
                data_to_process = data_to_process.copy()
                if _thought_debug_enabled() and sql_model is ChatHistoryLogSQL:
                    pending_thought = extra_sql_fields.get("thought_process")
                    logger.info(
                        "THOUGHT_DEBUG_SQL_INTAKE stage=pre_write_chat_history corr=%s prompt_len=%s response_len=%s thought_process_len=%s thought_process_state=%s",
                        env.correlation_id,
                        _debug_len(data_to_process.get("prompt")),
                        _debug_len(data_to_process.get("response")),
                        _debug_len(pending_thought),
                        "non_null" if pending_thought else "null",
                    )
                if "node" not in data_to_process and env.source and env.source.node:
                    extra_sql_fields.setdefault("node", env.source.node)
                if "source_message_id" not in data_to_process and env.id:
                    extra_sql_fields.setdefault("source_message_id", str(env.id))

            if sql_model is WorldPulseRunSQL and isinstance(data_to_process, dict):
                run_payload = data_to_process.get("run") if isinstance(data_to_process.get("run"), dict) else data_to_process
                data_to_process = {
                    "run_id": run_payload.get("run_id") or extra_sql_fields.get("correlation_id"),
                    "status": run_payload.get("status") or "pending",
                    "date": run_payload.get("date") or date.today().isoformat(),
                    "requested_by": run_payload.get("requested_by"),
                    "dry_run": str(run_payload.get("dry_run")),
                    "payload_json": data_to_process,
                    "schema_version": "v1",
                }
                schema_model = None
            elif sql_model is WorldPulseDigestSQL and isinstance(data_to_process, dict):
                data_to_process = {
                    "run_id": data_to_process.get("run_id"),
                    "title": data_to_process.get("title") or "Daily World Pulse",
                    "date": data_to_process.get("date") or date.today().isoformat(),
                    "executive_summary": data_to_process.get("executive_summary") or "",
                    "payload_json": data_to_process,
                    "schema_version": "v1",
                }
                schema_model = None
            elif sql_model is WorldPulseDigestItemSQL and isinstance(data_to_process, dict):
                data_to_process = {
                    "item_id": data_to_process.get("item_id"),
                    "run_id": data_to_process.get("run_id"),
                    "category": data_to_process.get("category") or "general_world",
                    "title": data_to_process.get("title") or "",
                    "confidence": str(data_to_process.get("confidence") or ""),
                    "payload_json": data_to_process,
                    "schema_version": "v1",
                }
                schema_model = None
            elif sql_model is WorldPulseArticleSQL and isinstance(data_to_process, dict):
                data_to_process = {
                    "article_id": data_to_process.get("article_id"),
                    "run_id": data_to_process.get("run_id"),
                    "source_id": data_to_process.get("source_id") or "unknown",
                    "title": data_to_process.get("title") or "",
                    "url": data_to_process.get("url") or "",
                    "payload_json": data_to_process,
                    "schema_version": "v1",
                }
                schema_model = None
            elif sql_model is WorldPulseArticleClusterSQL and isinstance(data_to_process, dict):
                data_to_process = {
                    "cluster_id": data_to_process.get("cluster_id"),
                    "run_id": data_to_process.get("run_id"),
                    "category": data_to_process.get("category") or "general_world",
                    "title": data_to_process.get("title") or "",
                    "article_count": str(data_to_process.get("article_count") or 0),
                    "payload_json": data_to_process,
                    "schema_version": "v1",
                }
                schema_model = None
            elif sql_model is WorldPulseClaimSQL and isinstance(data_to_process, dict):
                data_to_process = {
                    "claim_id": data_to_process.get("claim_id"),
                    "run_id": data_to_process.get("run_id"),
                    "topic_id": data_to_process.get("topic_id"),
                    "promotion_status": data_to_process.get("promotion_status") or "observed",
                    "payload_json": data_to_process,
                    "schema_version": "v1",
                }
                schema_model = None
            elif sql_model is WorldPulseEventSQL and isinstance(data_to_process, dict):
                data_to_process = {
                    "event_id": data_to_process.get("event_id"),
                    "run_id": data_to_process.get("run_id"),
                    "event_type": data_to_process.get("event_type") or "other",
                    "payload_json": data_to_process,
                    "schema_version": "v1",
                }
                schema_model = None
            elif sql_model is WorldPulseEntitySQL and isinstance(data_to_process, dict):
                data_to_process = {
                    "entity_id": data_to_process.get("entity_id"),
                    "canonical_name": data_to_process.get("canonical_name") or "unknown",
                    "entity_type": data_to_process.get("entity_type") or "other",
                    "payload_json": data_to_process,
                    "schema_version": "v1",
                }
                schema_model = None
            elif sql_model is WorldPulseSituationBriefSQL and isinstance(data_to_process, dict):
                data_to_process = map_world_pulse_situation_brief_row(data_to_process)
                schema_model = None
            elif sql_model is WorldPulseSituationChangeSQL and isinstance(data_to_process, dict):
                data_to_process = map_world_pulse_situation_change_row(data_to_process)
                schema_model = None
            elif sql_model is WorldPulseLearningDeltaSQL and isinstance(data_to_process, dict):
                data_to_process = {
                    "learning_id": data_to_process.get("learning_id"),
                    "run_id": data_to_process.get("run_id"),
                    "topic_id": data_to_process.get("topic_id"),
                    "category": data_to_process.get("category") or "general_world",
                    "payload_json": data_to_process,
                    "schema_version": "v1",
                    "created_at": data_to_process.get("created_at") or datetime.now(timezone.utc),
                }
                schema_model = None
            elif sql_model is WorldPulseWorthReadingSQL and isinstance(data_to_process, dict):
                data_to_process = {
                    "reading_id": data_to_process.get("reading_id"),
                    "run_id": data_to_process.get("run_id") or "",
                    "category": data_to_process.get("category") or "general_world",
                    "payload_json": data_to_process,
                    "schema_version": "v1",
                    "created_at": data_to_process.get("created_at") or datetime.now(timezone.utc),
                }
                schema_model = None
            elif sql_model is WorldPulseWorthWatchingSQL and isinstance(data_to_process, dict):
                data_to_process = {
                    "watch_id": data_to_process.get("watch_id"),
                    "run_id": data_to_process.get("run_id") or "",
                    "category": data_to_process.get("category") or "general_world",
                    "payload_json": data_to_process,
                    "schema_version": "v1",
                    "created_at": data_to_process.get("created_at") or datetime.now(timezone.utc),
                }
                schema_model = None
            elif sql_model is WorldPulseContextCapsuleSQL and isinstance(data_to_process, dict):
                data_to_process = {
                    "capsule_id": data_to_process.get("capsule_id"),
                    "run_id": data_to_process.get("run_id"),
                    "date": data_to_process.get("date") or date.today().isoformat(),
                    "payload_json": data_to_process,
                    "schema_version": "v1",
                    "created_at": data_to_process.get("created_at") or datetime.now(timezone.utc),
                }
                schema_model = None
            elif sql_model is WorldPulseHubMessageSQL and isinstance(data_to_process, dict):
                data_to_process = {
                    "message_id": data_to_process.get("message_id"),
                    "run_id": data_to_process.get("run_id") or "",
                    "title": data_to_process.get("title") or "Daily World Pulse",
                    "date": data_to_process.get("date") or date.today().isoformat(),
                    "executive_summary": data_to_process.get("executive_summary") or "",
                    "payload_json": data_to_process,
                    "schema_version": "v1",
                    "created_at": data_to_process.get("created_at") or datetime.now(timezone.utc),
                }
                schema_model = None
            elif sql_model is WorldPulsePublishStatusSQL and isinstance(data_to_process, dict):
                data_to_process = {
                    "status_id": data_to_process.get("message_id") or str(uuid.uuid4()),
                    "run_id": data_to_process.get("run_id") or "",
                    "channel": data_to_process.get("channel") or "hub",
                    "state": data_to_process.get("state") or "published",
                    "detail": data_to_process.get("detail"),
                    "payload_json": data_to_process,
                    "schema_version": "v1",
                }
                schema_model = None

            if sql_model is CollapseMirror and isinstance(data_to_process, dict):
                base_id = (
                    data_to_process.get("id") or data_to_process.get("event_id")
                    or data_to_process.get("correlation_id")
                    or extra_sql_fields.get("correlation_id")
                    or (str(env.id) if getattr(env, "id", None) else None)
                )
                if not base_id: base_id = str(uuid.uuid4())
                if not data_to_process.get("id"): extra_sql_fields["id"] = base_id
                if not data_to_process.get("correlation_id") and not extra_sql_fields.get("correlation_id"):
                    extra_sql_fields["correlation_id"] = base_id

            if sql_model is MetacogEntry and isinstance(data_to_process, dict):
                base_id = (
                    data_to_process.get("event_id")
                    or extra_sql_fields.get("correlation_id")
                    or (str(env.id) if getattr(env, "id", None) else None)
                )
                if not base_id:
                    base_id = str(uuid.uuid4())
                extra_sql_fields["id"] = base_id
                if not data_to_process.get("correlation_id") and not extra_sql_fields.get("correlation_id"):
                    extra_sql_fields["correlation_id"] = base_id

            if sql_model is JuniperMultimodalAffectSQL and isinstance(data_to_process, dict):
                extra_sql_fields["event_id"] = _affectgpt_multimodal_event_id(
                    data_to_process, extra_sql_fields, env
                )

            if sql_model is CollapseEnrichment and isinstance(data_to_process, dict):
                extra_sql_fields["id"] = str(uuid.uuid4())
                target_id = data_to_process.get("id") or data_to_process.get("collapse_id")
                if target_id: extra_sql_fields["collapse_id"] = target_id

            write_ok = True
            if sql_model is SparkTelemetrySQL:
                mapped = _map_spark_to_telemetry_row(
                    env.kind,
                    data_to_process,
                    envelope_correlation_id=extra_sql_fields.get("correlation_id"),
                    envelope_id=str(env.id) if getattr(env, "id", None) else None,
                )
                if not mapped:
                    logger.warning("Skipping spark telemetry write: normalization failed.")
                    await asyncio.to_thread(
                        _write_fallback,
                        env.kind,
                        extra_sql_fields.get("correlation_id", ""),
                        env.payload,
                        "spark telemetry normalization failed",
                    )
                    return
                write_ok = await _write(sql_model, None, mapped, {}, kind=env.kind)
            elif sql_model is Dream:
                normalized = _normalize_dream_envelope_payload(
                    env.kind, data_to_process, extra_sql_fields
                )
                await _write(sql_model, None, normalized, {}, kind=env.kind)
            elif sql_model is EndogenousRuntimeRecordSQL:
                normalized = _normalize_endogenous_runtime_record_payload(data_to_process)
                write_ok = await _write(sql_model, None, normalized, {}, kind=env.kind)
            elif sql_model is EndogenousRuntimeAuditSQL:
                normalized = _normalize_endogenous_runtime_audit_payload(data_to_process)
                write_ok = await _write(sql_model, None, normalized, {}, kind=env.kind)
            elif sql_model is CalibrationProfileAuditSQL:
                normalized = _normalize_calibration_profile_audit_payload(data_to_process)
                write_ok = await _write(sql_model, None, normalized, {}, kind=env.kind)
            elif sql_model is HarnessTurnTraceSQL:
                # extra_fields={}: the generic extra_sql_fields dict (node,
                # source_message_id, envelope-level correlation_id) would
                # otherwise get merged into the JSONB blob by _write()'s
                # data.update(extra_fields) -- contaminating the "this is
                # exactly the payload the harness published" guarantee the
                # column dispatch relies on. data_to_process is already the
                # clean env.payload copy.
                write_ok = await _write(sql_model, None, data_to_process, {}, kind=env.kind)
            elif sql_model is CockpitTurnSightingSQL:
                write_ok = await _write(sql_model, CockpitHopV1, data_to_process, {}, kind=env.kind)
            elif sql_model is FieldGoalEpisodeSQL:
                # No artifact_id = no dedup key (the schema would mint a fresh one per
                # delivery), so refuse it to the fallback log instead of double counting.
                if not (isinstance(data_to_process, dict) and data_to_process.get("artifact_id")):
                    raise ValueError("field goal payload has no artifact_id")
                validation_payload, _ = _payload_for_schema_validation(data_to_process, schema_model, kind=env.kind)
                try:
                    goal = FieldGoalProvenanceV1.model_validate(validation_payload)
                except Exception as e:
                    logger.error("sql_writer_validation_failed kind=%s schema=FieldGoalProvenanceV1 error=%s", env.kind, e)
                    raise
                envelope_id = str(env.id) if getattr(env, "id", None) else None
                write_ok = await asyncio.to_thread(_write_field_goal_episode, goal, envelope_id)
            elif sql_model is LlmCallUsageSQL:
                # extra_fields={}: the generic extras carry the ENVELOPE correlation_id, which is a
                # fresh uuid4 whenever the producer had none (or a non-UUID turn id). Merging it
                # would overwrite the payload's correlation_id -- NULL is meaningful here (the
                # FCC-path gateway row) and the per-turn join reads the payload's value.
                write_ok = await _write(sql_model, schema_model, data_to_process, {}, kind=env.kind)
            else:
                write_ok = await _write(sql_model, schema_model, data_to_process, extra_sql_fields, kind=env.kind)
            if env.kind == JOURNAL_WRITE_KIND and write_ok:
                try:
                    journal_input, _ = _payload_for_schema_validation(env.payload, JournalEntryWriteV1, kind=env.kind)
                    journal_payload = JournalEntryWriteV1.model_validate(journal_input)
                    trigger, chat_stance, stance_meta = _extract_journal_index_context(env.payload)
                    index_payload = build_journal_entry_index_payload(
                        journal_payload,
                        trigger=trigger,
                        chat_stance=chat_stance,
                        stance_metadata=stance_meta,
                    )
                    await _write(JournalEntryIndexSQL, None, index_payload, {}, kind="journal.entry.index.v1")
                except Exception:
                    logger.exception(
                        "Failed to persist journal_entry_index row; preserving append-only write. corr=%s",
                        getattr(env, "correlation_id", None),
                    )
            if write_ok:
                await _persist_evidence_units()
                await _persist_reasoning_trace()

            # Post-commit safety: emit only after _write() has returned success.
            if env.kind == JOURNAL_WRITE_KIND and write_ok and bus is not None and settings.sql_writer_emit_journal_created:
                try:
                    journal_input, _ = _payload_for_schema_validation(env.payload, JournalEntryWriteV1, kind=env.kind)
                    journal_payload = JournalEntryWriteV1.model_validate(journal_input)
                    created_env = env.derive_child(
                        kind=JOURNAL_CREATED_KIND,
                        source=ServiceRef(name=settings.service_name, version=settings.service_version, node=settings.node_name),
                        payload=build_created_event_payload(journal_payload),
                        reply_to=None,
                    )
                    await _publish_post_commit(
                        bus,
                        settings.sql_writer_journal_created_channel,
                        created_env,
                        log_label="journal_created",
                    )
                    logger.info(
                        "journal_created_event_emitted corr=%s entry_id=%s channel=%s",
                        getattr(env, "correlation_id", None),
                        journal_payload.entry_id,
                        settings.sql_writer_journal_created_channel,
                    )
                except Exception:
                    logger.exception("Failed to emit journal created event corr=%s", getattr(env, "correlation_id", None))
            # Semantic stored event is also post-commit only.
            if env.kind == "collapse.mirror" and write_ok and bus is not None:
                try:
                    stored_payload = _build_collapse_stored_payload(
                        env.payload if isinstance(env.payload, dict) else {},
                        correlation_id=extra_sql_fields.get("correlation_id"),
                    )
                    stored_env = env.derive_child(
                        kind=COLLAPSE_STORED_KIND,
                        source=ServiceRef(name=settings.service_name, version=settings.service_version, node=settings.node_name),
                        payload=stored_payload.model_dump(mode="json"),
                        reply_to=None,
                    )
                    await _publish_post_commit(
                        bus,
                        "orion:collapse:stored",
                        stored_env,
                        log_label="collapse_stored",
                    )
                except Exception:
                    logger.exception("Failed to emit collapse stored event corr=%s", getattr(env, "correlation_id", None))
            if (
                env.kind == "social.turn.v1"
                and write_ok
                and bus is not None
                and settings.sql_writer_emit_social_turn_stored
            ):
                try:
                    stored_payload = _build_social_turn_stored_payload(
                        env.payload if isinstance(env.payload, dict) else {},
                        correlation_id=extra_sql_fields.get("correlation_id"),
                    )
                    stored_env = env.derive_child(
                        kind=SOCIAL_TURN_STORED_KIND,
                        source=ServiceRef(name=settings.service_name, version=settings.service_version, node=settings.node_name),
                        payload=stored_payload.model_dump(mode="json"),
                        reply_to=None,
                    )
                    await _publish_post_commit(
                        bus,
                        settings.sql_writer_social_turn_stored_channel,
                        stored_env,
                        log_label="social_turn_stored",
                    )
                except Exception:
                    logger.exception("Failed to emit social turn stored event corr=%s", getattr(env, "correlation_id", None))
            if (
                env.kind == "chat.history"
                and write_ok
                and bus is not None
                and settings.sql_writer_emit_memory_turn_persisted
            ):
                try:
                    corr = str(env.correlation_id or extra_sql_fields.get("correlation_id") or "")
                    prompt = str(data_to_process.get("prompt") or "").strip()
                    response = str(data_to_process.get("response") or "").strip()
                    initiated_by = _memory_turn_initiator(
                        prompt, payload.get("client_meta"), data_to_process.get("turn_origin")
                    )
                    if corr and response and initiated_by is not None:
                        await _emit_memory_turn_from_envelope_once(
                            bus,
                            parent_env=env,
                            turn={
                                "correlation_id": corr,
                                "prompt": prompt,
                                "response": response,
                                "initiated_by": initiated_by,
                                "parent_correlation_id": _memory_turn_parent(payload.get("client_meta")),
                                "spark_meta": data_to_process.get("spark_meta")
                                if isinstance(data_to_process.get("spark_meta"), dict)
                                else {},
                                "session_id": data_to_process.get("session_id"),
                                # Read from `payload`, not `data_to_process`: several
                                # routes above rebind data_to_process to a projected
                                # row dict, so it is not a reliable source for a raw
                                # envelope field. `payload` is what
                                # extra_sql_fields["client_meta"] is populated from in
                                # this same scope, so this reads the identical value
                                # that gets written to chat_history_log.client_meta.
                                "source_platform": _chat_source_platform(payload.get("client_meta")),
                            },
                        )
                    elif corr and _claim_memory_turn_emit(corr):
                        await _maybe_emit_memory_turn_from_row(bus, parent_env=env, corr_id=corr)
                except Exception:
                    logger.exception(
                        "Failed to emit memory turn persisted event corr=%s",
                        getattr(env, "correlation_id", None),
                    )
            written_label = env.kind
            if schema_model is ChatGptLogTurnV1:
                written_label = "ChatGptLogTurnV1"
            if write_ok is False and env.kind in ("chat.history", "chat.history.message.v1"):
                logger.info(f"Not written {written_label} -> {sql_model.__tablename__} (refused or duplicate)")
            else:
                logger.info(f"Written {written_label} -> {sql_model.__tablename__}")
            if (
                write_ok
                and bus is not None
                and env.kind == "chat.history.message.v1"
                and (payload.get("role") or "").lower() == "assistant"
            ):
                corr = str(env.correlation_id or payload.get("correlation_id") or "")
                if corr and settings.sql_writer_emit_memory_turn_persisted:
                    _schedule_memory_turn_from_row(bus, parent_env=env, corr_id=corr)

        except Exception as e:
            logger.exception(f"Error writing {env.kind} to {sql_model.__tablename__}, falling back.")
            await _persist_reasoning_trace()
            fallback_payload = env.payload
            if sql_model is JuniperMultimodalAffectSQL and isinstance(fallback_payload, dict):
                # _write_row()'s column-filter is what keeps transcript out
                # of juniper_multimodal_affect_log on the success path
                # (JuniperMultimodalAffectSQL declares no transcript
                # column) -- but _write_fallback() below takes the raw,
                # unfiltered env.payload with no filtering of its own, so
                # without this the privacy boundary broke completely on
                # any exception (schema drift raising in _coerce_payload,
                # a non-duplicate-key DB error, ...). Review finding,
                # 2026-08-25: this except is the SHARED handler for every
                # MODEL_MAP route, so the redaction is scoped to this one
                # model rather than applied generically.
                fallback_payload = {k: v for k, v in fallback_payload.items() if k != "transcript"}
            await asyncio.to_thread(_write_fallback, env.kind, extra_sql_fields.get("correlation_id", ""), fallback_payload, str(e))
    else:
        if await _persist_evidence_units():
            logger.info("Written %s -> evidence_units (adapter-only path)", env.kind)
            return
        logger.warning(f"Unknown kind {env.kind} (Route: {route_key}), writing to fallback log.")
        await asyncio.to_thread(_write_fallback, env.kind, extra_sql_fields.get("correlation_id", ""), env.payload, "Unknown kind")


def build_hunter() -> Hunter:
    patterns = settings.effective_subscribe_channels
    # Startup gate: a subscribed channel with no route silently sends every
    # event to bus_fallback_log while the service looks perfectly healthy.
    # Happened twice on 2026-08-13/14 -- see app/route_coverage.py for why
    # this is a log line and not a hard failure.
    if settings.route_map_degraded:
        # A mangled env map falls back to DEFAULT_ROUTE_MAP. Coverage against
        # that fallback would look fine while every live override is gone.
        logger.error(
            "sql_writer_route_map_degraded skipping route coverage and unknown-target "
            "checks; fix SQL_WRITER_ROUTE_MAP_JSON (compose ${} often strips JSON quotes)"
        )
    else:
        log_route_coverage(patterns, settings.route_map)
        # A route whose class is not in this image (a live map ahead of the code)
        # takes the same fallback path as a missing route. Log it at startup.
        log_unknown_route_targets(settings.route_map, set(MODEL_MAP))
    holder: dict[str, Any] = {}

    async def _handler(env: BaseEnvelope) -> None:
        await handle_envelope(env, bus=holder.get("bus"))

    hunter = Hunter(
        _cfg(),
        patterns=patterns,
        handler=_handler,
        concurrent_handlers=settings.sql_writer_concurrent_handlers,
    )
    holder["bus"] = hunter.bus
    return hunter

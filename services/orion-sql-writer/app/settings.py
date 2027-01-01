from __future__ import annotations

from functools import lru_cache
import json

from pydantic import Field
from pydantic_settings import BaseSettings
import logging

logger = logging.getLogger("sql-writer.settings")

DEFAULT_ROUTE_MAP: dict[str, str] = {
    "town.sim.scene.resolved.v1": "TownSimSceneSQL",
    "town.sim.prediction.scored.v1": "TownSimPredictionSQL",
    # Body car Phase 4 (app/physical_body_persist.py): outcome -> embodied_action,
    # state with change_kind -> embodied_body_event, then a stored ack to the Pi.
    "physical_body.outcome.v1": "EmbodiedActionSQL",
    "physical_body.state.v1": "EmbodiedBodyEventSQL",
    # Free roam (app/body_roam_persist.py): a stored stretch of driving (acked to the Pi), and a planner decision.
    "physical_body.roam_segment.v1": "EmbodiedRoamSegmentSQL",
    "body_roam.decision.v1": "BodyRoamDecisionSQL",
    "collapse.mirror": "CollapseMirror",
    "collapse.mirror.entry.v2": "CollapseMirror",
    "metacog.entry.v1": "MetacogEntry",
    "repair_pressure.appraisal.v1": "RepairPressureAppraisalLog",
    "collapse.enrichment": "CollapseEnrichment",
    "tags.enriched": "CollapseEnrichment",
    "chat.history": "ChatHistoryLogSQL",
    "chat.log": "ChatHistoryLogSQL",
    "chat.history.message.v1": "ChatMessageSQL",
    "chat.response.feedback.v1": "ChatResponseFeedbackSQL",
    "chat.gpt.log.v1": "ChatGptLogSQL",
    "chat.gpt.turn.v1": "ChatGptLogSQL",
    "chat.gpt.message.v1": "ChatGptMessageSQL",
    "chat.gpt.import.run.v1": "ChatGptImportRunSQL",
    "chat.gpt.conversation.v1": "ChatGptConversationSQL",
    "chat.gpt.example.v1": "ChatGptDerivedExampleSQL",
    "dream.log": "Dream",
    "dream.result.v1": "Dream",
    "biometrics.telemetry": "BiometricsTelemetry",
    "biometrics.summary.v1": "BiometricsSummarySQL",
    "biometrics.cluster.v1": "BiometricsClusterSQL",
    "power.intent.settled.v1": "PowerIntentSettledSQL",
    "cabinet.ambient.spike.v1": "CabinetAmbientSpikeSQL",
    "home.cooling.sample.v1": "HomeCoolingSampleSQL",
    "office.env.sample.v1": "OfficeEnvSampleSQL",
    "closet.env.sample.v1": "ClosetEnvSampleSQL",
    "energy.usage.observed.v1": "EnergyUsageIntervalSQL",
    "energy.cost.accrued.v1": "EnergyCostAccruedSQL",
    "energy.run_cost.estimated.v1": "EnergyRunCostSQL",
    "energy.bill.actual.v1": "EnergyBillActualSQL",
    "energy.bill.forecast.v1": "EnergyBillForecastSQL",
    "energy.reconcile.v1": "EnergyReconcileSQL",
    "energy.stakes.snapshot.v1": "EnergyStakesSnapshotSQL",
    "energy.importer.status.v1": "EnergyImporterStatusSQL",
    "biometrics.induction.v1": "BiometricsInductionSQL",
    "causal.geometry.snapshot.v1": "CausalGeometrySnapshotSQL",
    "causal.geometry.snapshot.v2": "CausalGeometrySnapshotV2SQL",
    "causal.geometry.structure.v1": "WholeBodyStructureSQL",
    "bus.traffic.rollup.v1": "BusTrafficRollupSQL",
    "bus.tract.batch.v1": "BusTractSQL",
    "mind.atlas.batch.v1": "MindAtlasWindowSQL",
    "heartbeat.seat.rollup.v1": "HeartbeatSeatRollupSQL",
    "memory.field_goals.proposed.v1": "FieldGoalEpisodeSQL",
    "spark.telemetry": "SparkTelemetrySQL",
    "spark.state.snapshot.v1": "SparkTelemetrySQL",
    "cognition.trace": "CognitionTraceSQL",
    "thought.event.v1": "ThoughtDecisionSQL",
    "harness.run.v1": "HarnessTurnTraceSQL",
    "harness.verdict.molecule.v1": "HarnessTurnTraceSQL",
    "harness.turn.outcome.v1": "HarnessTurnTraceSQL",
    "harness.post_turn.closure.v1": "HarnessTurnTraceSQL",
    "cockpit.hop.v1": "CockpitTurnSightingSQL",
    "metacognition.tick.v1": "MetacognitionTickSQL",
    "orion.metacog.trigger.v1": "MetacogTriggerSQL",
    "metacognitive.trace.v1": "MetacognitiveTraceSQL",
    "notify.notification.request.v1": "NotificationRequestDB",
    "notify.notification.receipt.v1": "NotificationReceiptDB",
    "notify.recipient.update.v1": "RecipientProfileDB",
    "notify.preference.update.v1": "NotificationPreferenceDB",
    "journal.entry.write.v1": "JournalEntrySQL",
    "attention.schema.v1": "AttentionSchemaSQL",
    "curiosity.peer.brief.v1": "CuriosityPeerBriefSQL",
    "curiosity.supervisor.reading.v1": "CuriosityHopReadingSQL",
    "durable.run.state.v1": "DurableRunStateSQL",
    "gpu_pool.event.v1": "GpuPoolEventSQL",
    "gpu_pool.state.v1": "GpuPoolStateSQL",
    # Body economy Patch A3: one row per Body-organ tick (durable-runs physiology node).
    "physiology.state.v1": "PhysiologyStateSQL",
    # Body economy Patch C1: one row per shadow bid decision (durable-runs POST /physiology/bid).
    "physiology.want.decision.v1": "WantLedgerSQL",
    # Docker door record mirror (safe-sandbox A2) + live host_reach census (D3).
    "docker.door.call.v1": "OrionDockerCallSQL",
    "harness.run.step.v1": "OrionTurnStepSQL",
    "host.reach.census.v1": "OrionHostReachCensusSQL",
    # One row per substrate ladder watch run (host cron), for Orion to read.
    "ladder.watch.run.v1": "LadderWatchRunSQL",
    "orion.project.v1": "OrionProjectSQL",
    "orion.project_idea.v1": "OrionProjectIdeaSQL",
    "orion.project_choice.v1": "OrionProjectChoiceSQL",
    # Orion's wants (issue #4693): dig want, insert-only orion_want_event.
    "orion.want.v1": "OrionWantEventSQL",
    # Orion's word on one touch of a want they hold (life of a want, 2026-12-24): insert-only orion_want_touch_mark.
    "orion.want.touch_mark.v1": "OrionWantTouchMarkSQL",
    # Someone Orion opened (2026-12-31): dig someone, insert-only orion_someone_event, and person / person_link kept in step.
    "orion.someone.v1": "OrionSomeoneEventSQL",
    # Per-call token ledger (2026-10-29): one row per LLM call (llm-gateway, harness relay).
    "llm.call.usage.v1": "LlmCallUsageSQL",
    # Claude's tools in Hub chat (Patch 1b): one row per phase of each tool call (governor broker).
    "claude.tool.call.v1": "ClaudeToolCallLogSQL",
    "transport_baseline.hourly.v1": "TransportBaselineHourlySQL",
    "self_signal.hour.v1": "SelfSignalHourSQL",
    "self_signal.outcome_association.v1": "SelfSignalOutcomeAssociationSQL",
    "chat_stance.belief.write.v1": "ChatStanceBeliefLogSQL",
    "self_concept.history.write.v1": "SelfConceptHistorySQL",
    "personality.naming.v1": "DispositionNamingSQL",
    "self_sense.eval.write.v1": "SelfSenseEvalLogSQL",
    "journal.entry.index.v1": "JournalEntryIndexSQL",
    "evidence.unit.v1": "EvidenceUnitSQL",
    "social.turn.v1": "SocialRoomTurnSQL",
    "external.room.message.v1": "ExternalRoomMessageSQL",
    "external.room.post.result.v1": "ExternalRoomMessageSQL",
    "external.room.turn.skipped.v1": "ExternalRoomMessageSQL",
    "external.room.participant.v1": "ExternalRoomParticipantSQL",
    "endogenous.runtime.record.v1": "EndogenousRuntimeRecordSQL",
    "endogenous.runtime.audit.v1": "EndogenousRuntimeAuditSQL",
    "calibration.profile.audit.v1": "CalibrationProfileAuditSQL",
    "chat.response.feedback.v1": "ChatResponseFeedbackSQL",
    "world.pulse.run.result.v1": "WorldPulseRunSQL",
    "world.pulse.digest.created.v1": "WorldPulseDigestSQL",
    "world.pulse.digest.item.v1": "WorldPulseDigestItemSQL",
    "world.pulse.article.emit.v1": "WorldPulseArticleSQL",
    "world.pulse.cluster.emit.v1": "WorldPulseArticleClusterSQL",
    "world.pulse.claim.emit.v1": "WorldPulseClaimSQL",
    "world.pulse.event.emit.v1": "WorldPulseEventSQL",
    "world.pulse.entity.emit.v1": "WorldPulseEntitySQL",
    "world.pulse.situation.brief.upsert.v1": "WorldPulseSituationBriefSQL",
    "world.pulse.situation.change.emit.v1": "WorldPulseSituationChangeSQL",
    "world.pulse.learning.emit.v1": "WorldPulseLearningDeltaSQL",
    "world.pulse.worth.reading.v1": "WorldPulseWorthReadingSQL",
    "world.pulse.worth.watching.v1": "WorldPulseWorthWatchingSQL",
    "world.context.daily.capsule.v1": "WorldPulseContextCapsuleSQL",
    "world.pulse.publish.status.v1": "WorldPulsePublishStatusSQL",
    "hub.messages.create.v1": "WorldPulseHubMessageSQL",
    "mind.run.artifact.v1": "MindRunSQL",
    "grammar.event.v1": "GrammarEventSQL",
    "chat.history.spark_meta.patch.v1": "__patch_chat_history__",
    "vision.event.v1": "VisionEventSQL",
    "vision.scene.inventory.v1": "VisionSceneInventorySQL",
    "action.outcome.emit.v1": "ActionOutcomeSQL",
    "substrate.dev_economics_ledger.v1": "DevEconomicsLedgerSQL",
    "substrate.doc_semantic_drift.v1": "DocSemanticDriftSQL",
    "juniper.affective_state.v1": "JuniperAffectiveStateSQL",
    "affectgpt.juniper_multimodal_affect.v1": "JuniperMultimodalAffectSQL",
    "equilibrium.service.transition.v1": "EquilibriumServiceTransitionSQL",
    # Walkway camera. The crop kind fans out to one row per crop in a
    # dedicated worker branch (app/vision_crop_persist.py), same shape as
    # __patch_chat_history__.
    "vision.crop.observation.v1": "__vision_crop_observation__",
    "vision.unresolved.v1": "VisionUnresolvedSQL",
}


class Settings(BaseSettings):
    # Identity
    project: str = Field("orion-athena", alias="PROJECT")
    service_name: str = Field("sql-writer", alias="SERVICE_NAME")
    service_version: str = Field("0.4.0", alias="SERVICE_VERSION")
    node_name: str = Field("athena", alias="NODE_NAME")
    port: int = Field(8220, alias="PORT")

    # Bus
    orion_bus_enabled: bool = Field(True, alias="ORION_BUS_ENABLED")
    orion_bus_enforce_catalog: bool = Field(False, alias="ORION_BUS_ENFORCE_CATALOG")
    orion_bus_url: str = Field("redis://100.92.216.81:6379/0", alias="ORION_BUS_URL")
    # #3920: gpu_pool_events is written from the durable stream the pool XADDs every event to, read
    # through a consumer group (app/durable_stream_intake.py). Pub/sub kept nothing while this service
    # restarted, so every rebuild lost ~20 s of pool events. ON: the pub/sub subscription to
    # orion:gpu_pool:event is dropped (one source, no double intake). OFF: back to pub/sub.
    gpu_pool_event_stream_enabled: bool = Field(True, alias="SQL_WRITER_GPU_POOL_EVENT_STREAM_ENABLED")
    gpu_pool_event_stream_key: str = Field("orion:stream:gpu_pool:event", alias="SQL_WRITER_GPU_POOL_EVENT_STREAM_KEY")
    gpu_pool_event_stream_group: str = Field("cg:sql-writer", alias="SQL_WRITER_GPU_POOL_EVENT_STREAM_GROUP")
    gpu_pool_event_stream_dlq: str = Field("orion:stream:gpu_pool:event:dlq",
                                           alias="SQL_WRITER_GPU_POOL_EVENT_STREAM_DLQ")
    # An entry that cannot be written (row AND bus_fallback_log write failed: Postgres down) is
    # retried until it is this old, then dead-lettered. By age, so a long Postgres outage is waited
    # out, not dead-lettered; 12 h sits inside the stream's ~1 day MAXLEN horizon.
    gpu_pool_event_stream_dlq_after_sec: float = Field(43200.0, gt=0,
                                                       alias="SQL_WRITER_GPU_POOL_EVENT_STREAM_DLQ_AFTER_SEC")

    # Chassis
    heartbeat_interval_sec: float = Field(10.0, alias="ORION_HEARTBEAT_INTERVAL_SEC")
    health_channel: str = Field("orion:system:health", alias="ORION_HEALTH_CHANNEL")
    error_channel: str = Field("orion:system:error", alias="ORION_ERROR_CHANNEL")
    shutdown_grace_sec: float = Field(10.0, alias="ORION_SHUTDOWN_GRACE_SEC")

    # Routing
    # Comma-separated or JSON list of channels to subscribe to
    sql_writer_subscribe_channels: list[str] = Field(
        default=[
            "orion:tags:enriched",
            "orion:collapse:sql-write",
            "orion:metacog:sql-write",
            "orion:repair_pressure:appraisal",
            "orion:vision:events:sql-write",
            "orion:vision:inventory:sql-write",
            "orion:chat:history:log",
            "orion:chat:history:turn",
            "orion:chat:social:turn",
            "orion:chat:response:feedback",
            "orion:bridge:social:room:intake",
            "orion:bridge:social:room:delivery",
            "orion:bridge:social:room:skipped",
            "orion:bridge:social:participant",
            "orion:chat:gpt:log",
            "orion:chat:gpt:turn",
            "orion:chat:gpt:message:log",
            "orion:chat:gpt:import:run",
            "orion:chat:gpt:conversation",
            "orion:chat:gpt:example",
            "orion:chat:response:feedback",
            "orion:dream:log",
            "orion:telemetry:biometrics",
            "orion:biometrics:summary",
            "orion:biometrics:cluster",
            "orion:power:intent:settled",
            "orion:cabinet:ambient:spike",
            "orion:home:cooling:sample",
            "orion:office:env:sample",
            "orion:closet:env:sample",
            "orion:energy:usage:observed",
            "orion:energy:cost:accrued",
            "orion:energy:run_cost:estimated",
            "orion:energy:bill:actual",
            "orion:energy:bill:forecast",
            "orion:energy:reconcile",
            "orion:energy:stakes:snapshot",
            "orion:energy:importer:status",
            "orion:biometrics:induction",
            "orion:spark:telemetry",
            "orion:cognition:trace",
            "orion:thought:artifact",
            "orion:harness:run:artifact",
            "orion:harness:verdict:artifact",
            "orion:substrate:turn_outcome",
            "orion:substrate:post_turn_closure",
            "orion:cockpit:hop",
            "orion:metacognition:tick",
            "orion:equilibrium:metacog:trigger",
            "orion:metacog:trace",
            "orion:notify:persistence:request",
            "orion:notify:persistence:receipt",
            "orion:journal:write",
            "orion:attention:schema",
            "orion:curiosity:peer:brief",
            "orion:curiosity:supervisor:reading",
            "orion:durable:run:state",
            # orion:gpu_pool:event is NOT here: it is read from its durable stream (#3920,
            # gpu_pool_event_stream_* below). Pub/sub only when that stream intake is off.
            "orion:gpu_pool:state",
            "orion:physiology:state",
            "orion:physiology:want:decision",
            "orion:llm:call:usage",
            "orion:claude:tool:audit",
            "orion:equilibrium:transport_baseline:hourly",
            "orion:equilibrium:self_signal:hour",
            "orion:equilibrium:self_signal:outcome_association",
            "orion:chat_stance:belief:write",
            "orion:self_concept:history:write",
            "orion:personality:naming",
            "orion:self_sense:eval:write",
            "orion:journal:index",
            "orion:evidence:index:upsert",
            "orion:evidence:markdown:ingest",
            "orion:evidence:parsed:ingest",
            "orion:endogenous:runtime:record",
            "orion:endogenous:runtime:audit",
            "orion:calibration:profile:audit",
            "orion:world_pulse:run:result",
            "orion:world_pulse:digest:created",
            "orion:world_pulse:digest:item",
            "orion:world_pulse:article:emit",
            "orion:world_pulse:cluster:emit",
            "orion:world_pulse:claim:emit",
            "orion:world_pulse:event:emit",
            "orion:world_pulse:entity:emit",
            "orion:world_pulse:situation:brief:upsert",
            "orion:world_pulse:situation:change:emit",
            "orion:world_pulse:learning:emit",
            "orion:world_pulse:worth:reading",
            "orion:world_pulse:worth:watching",
            "orion:world_context:daily_capsule",
            "orion:world_pulse:publish:status",
            "orion:hub:messages:create",
            "orion:mind:artifact",
            "orion:grammar:event",
            "orion:equilibrium:transition",
            "orion:chat:history:spark_meta:patch",
            "orion:autonomy:action:outcome",
            "orion:causal_geometry:snapshot",
            "orion:causal_geometry:structure",
            "orion:bus:traffic:rollup",
            "orion:bus:tract",
            "orion:mind_atlas:batch",
            "orion:heartbeat:seat:rollup",
            "orion:memory:goals:proposed",
            "orion:substrate:dev_economics_ledger",
            "orion:substrate:doc_semantic_drift",
            "orion:substrate:juniper_affective_state",
            "orion:affectgpt:assessment",
            "orion:vision:crops:sql-write",
            "orion:vision:unresolved:sql-write",
            "orion:town:sim:scene:resolved",
            "orion:town:sim:prediction:scored",
            "orion:physical_body:outcome",
            "orion:physical_body:state",
            "orion:physical_body:roam:segment",
            "orion:body_roam:decision",
        ],
        alias="SQL_WRITER_SUBSCRIBE_CHANNELS"
    )
    sql_writer_enable_spark_snapshot_channel: bool = Field(
        False,
        alias="SQL_WRITER_ENABLE_SPARK_SNAPSHOT_CHANNEL",
    )
    sql_writer_enable_grammar_channel: bool = Field(
        True,
        alias="SQL_WRITER_ENABLE_GRAMMAR_CHANNEL",
    )

    spark_legacy_mode: str = Field("accept", alias="SPARK_LEGACY_MODE")

    # JSON mapping from envelope.kind -> destination table (or internal model key)
    sql_writer_route_map_json: str = Field(
        default=json.dumps(DEFAULT_ROUTE_MAP),
        alias="SQL_WRITER_ROUTE_MAP_JSON"
    )
    sql_writer_emit_journal_created: bool = Field(True, alias="SQL_WRITER_EMIT_JOURNAL_CREATED")
    sql_writer_journal_created_channel: str = Field("orion:journal:created", alias="SQL_WRITER_JOURNAL_CREATED_CHANNEL")
    sql_writer_emit_social_turn_stored: bool = Field(True, alias="SQL_WRITER_EMIT_SOCIAL_TURN_STORED")
    sql_writer_social_turn_stored_channel: str = Field(
        "orion:chat:social:stored",
        alias="SQL_WRITER_SOCIAL_TURN_STORED_CHANNEL",
    )
    sql_writer_emit_memory_turn_persisted: bool = Field(True, alias="SQL_WRITER_EMIT_MEMORY_TURN_PERSISTED")
    # Seconds an assistant chat.history.message.v1 waits before publishing the turn from the row,
    # so the turn envelope (which carries spark_meta) can claim it first. One publish per turn.
    sql_writer_memory_turn_row_emit_delay_sec: float = Field(
        5.0, ge=0.0, le=60.0, alias="SQL_WRITER_MEMORY_TURN_ROW_EMIT_DELAY_SEC"
    )
    channel_memory_turn_persisted: str = Field(
        "orion:memory:turn:persisted", alias="CHANNEL_MEMORY_TURN_PERSISTED"
    )
    channel_chat_history_spark_meta_patch: str = Field(
        "orion:chat:history:spark_meta:patch", alias="CHANNEL_CHAT_HISTORY_SPARK_META_PATCH"
    )
    # AI Town chat-history table split (docs/superpowers/specs/
    # 2026-08-18-aitown-concept-graph-split-and-atlas-readability-design.md).
    # Retired SQL_WRITER_AITOWN_DUAL_WRITE_ENABLED (PR #1734, 2026-08-19) --
    # that was an additive bridge (every AI-Town row landed in BOTH tables),
    # built for a live AI Town world. Retired same-day with AI Town's own
    # backend confirmed dead (Convex connection refused, zero concurrent
    # writes) -- no fallback to the dual-write it replaced (CLAUDE.md's
    # "kill means kill"). This flag controls ROUTING instead: an AI-Town
    # row lands in exactly one table, chosen once
    # (worker.py::_resolve_chat_history_model_cls), never duplicated.
    # Defaults True -- unlike the dual-write bridge this replaces, routing
    # carries no first-time-in-production write-path risk (chat_history_log
    # itself is untouched for every non-AI-Town row either way), so there is
    # no reason to ship it off. False is a real rollback path: every row
    # (AI-Town or not) goes to chat_history_log only, the pre-split
    # behavior, if routing is ever suspected of picking the wrong table.
    sql_writer_aitown_routing_enabled: bool = Field(
        True, alias="SQL_WRITER_AITOWN_ROUTING_ENABLED"
    )
    metacog_trace_retention_days: int = Field(14, alias="METACOG_TRACE_RETENTION_DAYS")
    # drive_audits_retention_days removed 2026-08-13: the drive_audits table
    # (and orion-sql-writer's whole write path for it) was fully removed that
    # day, so there is nothing left to prune. See docs/superpowers/pr-reports/
    # 2026-08-13-untangle-drive-audit-sql-writer-pr.md.

    # Guardrails: grammar lane is async-isolated; operational writes use concurrent Hunter + pool limits.
    sql_writer_concurrent_handlers: bool = Field(True, alias="SQL_WRITER_CONCURRENT_HANDLERS")
    sql_writer_max_inflight: int = Field(12, alias="SQL_WRITER_MAX_INFLIGHT")
    sql_writer_db_pool_size: int = Field(10, alias="SQL_WRITER_DB_POOL_SIZE")
    sql_writer_db_max_overflow: int = Field(20, alias="SQL_WRITER_DB_MAX_OVERFLOW")
    sql_writer_db_statement_timeout_ms: int = Field(30_000, alias="SQL_WRITER_DB_STATEMENT_TIMEOUT_MS")
    sql_writer_db_lock_timeout_ms: int = Field(10_000, alias="SQL_WRITER_DB_LOCK_TIMEOUT_MS")
    sql_writer_grammar_persist_timeout_sec: float = Field(15.0, alias="SQL_WRITER_GRAMMAR_PERSIST_TIMEOUT_SEC")
    sql_writer_grammar_workers: int = Field(4, alias="SQL_WRITER_GRAMMAR_WORKERS")
    sql_writer_grammar_pool_size: int = Field(4, alias="SQL_WRITER_GRAMMAR_POOL_SIZE")
    sql_writer_grammar_pool_max_overflow: int = Field(4, alias="SQL_WRITER_GRAMMAR_POOL_MAX_OVERFLOW")
    sql_writer_grammar_statement_timeout_ms: int = Field(10_000, alias="SQL_WRITER_GRAMMAR_STATEMENT_TIMEOUT_MS")
    sql_writer_grammar_lock_timeout_ms: int = Field(3_000, alias="SQL_WRITER_GRAMMAR_LOCK_TIMEOUT_MS")
    # 2026-08-19: dropped 30->15 days. The 30-day default had never actually been
    # enforced -- grammar_events retention was silently failing on every startup
    # (missing index -> full-table scan -> statement timeout, see
    # idx_grammar_events_created_at below) -- so this is a real policy change, not
    # just re-enabling what was already the intended live behavior.
    grammar_events_retention_days: int = Field(3, alias="GRAMMAR_EVENTS_RETENTION_DAYS")
    # batch_size 5000->1000, max_batches 20->100 (2026-08-19, live-verified): with the
    # new created_at index, the SELECT half of the batched DELETE is fast (~13ms for
    # 5000 rows), but the DELETE itself then needed one primary-key-index lookup per
    # matched row to actually remove it (gone since 2026-12-30: rows are deleted by address,
    # and the new cost per row is not measured yet) -- on grammar_events (8 indexes, 16GB, poorly
    # cached at this scale) that's real random I/O, observed at ~4.1ms/row under load
    # (EXPLAIN ANALYZE: a real 5000-row DELETE took 20.6s, well past the 10s grammar
    # statement timeout). 1000 rows/batch leaves real margin under that timeout; 100
    # max batches removes the batch-count cap as the binding constraint so
    # max_elapsed_sec below is what actually stops a run -- gracefully
    # (capped_by_elapsed_limit=True, real committed progress, no exception) instead of
    # occasionally dying mid-batch with a swallowed QueryCanceled and losing whatever
    # that batch's rows would have been (previous behavior, confirmed live: grammar_edges
    # committed 25000 rows across 5 successful batches, then batch 6 timed out and the
    # whole run reported as a failure despite real progress having been made).
    grammar_events_retention_batch_size: int = Field(1000, alias="GRAMMAR_EVENTS_RETENTION_BATCH_SIZE")
    grammar_events_retention_max_batches_per_startup: int = Field(
        100,
        alias="GRAMMAR_EVENTS_RETENTION_MAX_BATCHES_PER_STARTUP",
    )
    grammar_events_retention_max_elapsed_sec: float = Field(
        120.0,
        alias="GRAMMAR_EVENTS_RETENTION_MAX_ELAPSED_SEC",
    )
    # grammar_edges/grammar_atoms/substrate_organ_emissions had NO retention at all
    # until this patch (confirmed live 2026-08-19: unbounded growth, ~13GB combined,
    # zero deletes ever). Each gets its own retention_days knob, same precedent as
    # other retention policies, but deliberately reuses the
    # grammar_events batch/cap knobs above rather than adding a near-duplicate set
    # per table -- same scale, same startup-bounded-batch shape, nothing about these
    # three tables needs independently tunable batching.
    grammar_edges_retention_days: int = Field(3, alias="GRAMMAR_EDGES_RETENTION_DAYS")
    grammar_atoms_retention_days: int = Field(3, alias="GRAMMAR_ATOMS_RETENTION_DAYS")
    substrate_organ_emissions_retention_days: int = Field(
        3, alias="SUBSTRATE_ORGAN_EMISSIONS_RETENTION_DAYS"
    )
    # grammar_traces was left out of the patch above and it showed. Its children were
    # pruned at 3 days while the parent rows lived forever, so the Grammar Atlas listed
    # traces whose atoms/edges/events no longer existed. Measured live 2026-08-20, BEFORE
    # this key existed: 487,970 trace rows, and 205,465 of them (42%) already had zero
    # atoms. Same window as the children on purpose -- a different window here just
    # re-creates the mismatch in one direction or the other.
    grammar_traces_retention_days: int = Field(3, alias="GRAMMAR_TRACES_RETENTION_DAYS")

    # SUBSTRATE_PROPOSAL_FRAMES_RETENTION_DAYS retired 2026-11-07 with the proposal rung (ladder
    # retirement PR 6): nothing writes substrate_proposal_frames, and its drop migration follows.

    # Fleet power history for orion_biometrics_cluster. ~2,880 rows/day at the ~30s
    # publish cadence, so 30 days is ~86k small rows. Bounded from the table's first
    # commit rather than after it becomes a problem.
    # Name matches the TABLE name exactly, as every other managed table's does.
    # `_other_retention_truth_blocks` builds the attribute as f"{table}_retention_days",
    # so a `biometrics_cluster_` prefix on a table called `orion_biometrics_cluster`
    # would make /health report a working prune as unconfigured.
    orion_biometrics_cluster_retention_days: int = Field(
        30, alias="ORION_BIOMETRICS_CLUSTER_RETENTION_DAYS"
    )

    # Name matches the table exactly, same reason as above.
    power_intent_settled_retention_days: int = Field(
        90, alias="POWER_INTENT_SETTLED_RETENTION_DAYS"
    )

    # substrate_attention_schema (AttentionSchemaV1 rows from four producers).
    # Name matches the table exactly, same as above. 90 days rather than the
    # 7-day window the substrate self-model table uses: the design doc's
    # Missing Question 4 found that a 168h window silently expires the
    # before/after control windows the blind-rater check needs, and reverie/
    # curiosity rows are sparse (per chain / per run) so a short window would
    # leave those lanes with too few rows to stratify. ~2.8k substrate rows a
    # day of short text is a few MB a month. 0 disables retention.
    substrate_attention_schema_retention_days: int = Field(
        90, alias="SUBSTRATE_ATTENTION_SCHEMA_RETENTION_DAYS"
    )
    # curiosity_peer_brief: one row per contractor-peer brief. Sparse (per help
    # request), 90 days like attention schema. 0 disables retention.
    curiosity_peer_brief_retention_days: int = Field(
        90, alias="CURIOSITY_PEER_BRIEF_RETENTION_DAYS"
    )
    # curiosity_hop_reading: one row per Hop the supervisor has read (a run
    # holds 2-7 hops, up to ~100 on a run retried to the configured max). 90
    # days like its curiosity siblings. 0 disables retention.
    curiosity_hop_reading_retention_days: int = Field(
        90, alias="CURIOSITY_HOP_READING_RETENTION_DAYS"
    )
    # substrate_durable_run_state: a handful of rows per curiosity run (5 nodes,
    # plus resumes/failures), a few runs a day. 90 days like its sibling.
    substrate_durable_run_state_retention_days: int = Field(
        90, alias="SUBSTRATE_DURABLE_RUN_STATE_RETENTION_DAYS"
    )
    # gpu_pool_events: ~4-6 rows per GPU lease (every LLM call once the gateway leases),
    # so the busiest new table here. 30 days covers the panel's historical views.
    gpu_pool_events_retention_days: int = Field(30, alias="GPU_POOL_EVENTS_RETENTION_DAYS")

    gpu_pool_state_history_retention_days: int = Field(30, alias="GPU_POOL_STATE_HISTORY_RETENTION_DAYS")
    # self_signal_outcome_association: ~21 rows/hour (equilibrium's hourly rollup). Readers need
    # only each pair's last few hours (consecutive-holds rule); 30 days of audit history. 0 disables.
    self_signal_outcome_association_retention_days: int = Field(
        30, alias="SELF_SIGNAL_OUTCOME_ASSOCIATION_RETENTION_DAYS"
    )

    # 15 -> 3 days (2026-08-20, Juniper's call, made against measured numbers).
    #
    # The window was never the reason these tables were 36 GB -- retention could not run
    # often enough to enforce ANY window (see grammar_truth.GRAMMAR_RETENTION_TABLES). But
    # once it does run, 15 days is not a fix either: at the measured 2.42 GB/day arrival,
    # a 15-day window settles at ~36 GB, which is exactly where the tables already were.
    # Retention working perfectly would have changed nothing about footprint.
    #
    #   window   steady-state footprint (at 2.42 GB/day, measured)
    #   15 days  ~36 GB   <- previous default; equals the status quo
    #    7 days  ~17 GB
    #    3 days   ~7 GB   <- chosen
    #
    # Safety of the shorter window is NOT a margin argument. An earlier version of this
    # comment justified 3 days with "all five cursors are within 13 seconds, a ~20,000x
    # margin" -- a point-in-time sample presented as a distribution, and wrong: the chat
    # lane had measurably gone silent for 1 day 19.6 hours on a healthy system, a 1.65x
    # margin. What actually makes the window safe is that retention refuses to delete rows
    # any reducer lane still has unconsumed below the cutoff, checked per lane, every
    # cycle -- see _grammar_events_cursor_floor.
    #
    # Reclaiming the ~29 GB this frees is a SEPARATE step: DELETE returns space for reuse
    # inside the table, not to the OS. Deferred by Juniper until retention is converging.

    # Object permanence sweep -- see app/vision_object_permanence.py and its
    # loop wrapper. Timer-driven by design: a departure is a non-event, so
    # nothing frame-triggered can ever detect it.
    #
    # 1800s (30 min) default, the middle of the design doc's named 15-30 min
    # range. Not yet tuned against a real departure/arrival -- there has not
    # been one to check the cadence against.
    vision_permanence_sweep_interval_sec: float = Field(
        1800.0, alias="VISION_PERMANENCE_SWEEP_INTERVAL_SEC"
    )
    # Bounds a stream's FIRST-EVER sweep so it does not scan its entire
    # census history on one tick. 3600s = one hour of census rows, ~700 at
    # the live ~5s cadence -- comfortably small for a single query.
    vision_permanence_lookback_ceiling_sec: float = Field(
        3600.0, alias="VISION_PERMANENCE_LOOKBACK_CEILING_SEC"
    )
    vision_permanence_absence_fraction: float = Field(
        0.1, alias="VISION_PERMANENCE_ABSENCE_FRACTION"
    )
    vision_permanence_min_absence_sec: float = Field(
        3600.0, alias="VISION_PERMANENCE_MIN_ABSENCE_SEC"
    )
    vision_permanence_max_absence_sec: float = Field(
        86400.0, alias="VISION_PERMANENCE_MAX_ABSENCE_SEC"
    )

    # Walkway camera reducers (docs/superpowers/specs/2026-09-22-walkway-
    # camera-busy-world-design.md). Both loops are no-ops while their tables
    # are empty, and back off with a clear log line (not a crash loop) while
    # services/orion-sql-db/manual_migration_walkway_camera_v1.sql is not
    # applied. Interval 0 disables a loop.
    #
    # Individuals: clusters crop embeddings into "the same one again",
    # groups them into sightings, scores attention, opens asks, applies
    # Juniper's answers, writes patio presence, prunes.
    vision_individuals_interval_sec: float = Field(60.0, alias="VISION_INDIVIDUALS_INTERVAL_SEC")
    # Attention as the want competition, patch 2 (app/ask_event_wants.py): each OPEN camera ask posts an
    # event want (family vision.ask, event_ref orion_ask:<id>, salience = sightings of its individual as a
    # percentile of 30 days of camera asks) to the body economy. Shadow. 0 disables. An open ask older than
    # the lookback is not posted.
    ask_event_wants_interval_sec: float = Field(300.0, alias="ASK_EVENT_WANTS_INTERVAL_SEC")
    ask_event_wants_lookback_hours: float = Field(24.0, alias="ASK_EVENT_WANTS_LOOKBACK_HOURS")
    # Attention patch 4b (app/ask_bind.py): a camera ask BIDS before its card opens and obeys the market. on: funded
    # opens the card; held does not (it re-bids later with a backoff, no deadline: issues #3285/#3286); the shadow
    # loop above posts no second want for a card that bid. shadow: the behaviour before 4b (open first, shadow
    # want after). The daily ask caps stay a hard ceiling either way.
    orion_physiology_bid_camera_asks: str = Field("on", alias="ORION_PHYSIOLOGY_BID_CAMERA_ASKS")
    # Issue #3381 (app/ask_bind.py): a held camera ask opens anyway when its rule (face, sighting, vehicle, ...) has
    # under 2% of the family's asks opened over the rolling week, so a rule ranked below the family mean keeps being
    # graded instead of starving. false: a held ask stays held (the behaviour before #3381).
    orion_camera_ask_rule_floor_enabled: bool = Field(True, alias="ORION_CAMERA_ASK_RULE_FLOOR_ENABLED")
    # Re-identification line: body cosine to the nearest same-kind centroid
    # (any time, anywhere) needed to count as the same individual. 0.90 since
    # 2026-10-16 (docs/superpowers/specs/2026-10-16-vision-body-match-proposal.md):
    # a centroid averaged over several people scores about sqrt(0.71-0.75) =
    # 0.84-0.87 against a new person, so a line below that lets mixed
    # individuals keep growing. 0.80 + continuation off = the old rule.
    vision_individuals_match_threshold: float = Field(0.90, ge=-1.0, le=1.0, alias="VISION_INDIVIDUALS_MATCH_THRESHOLD")
    # Continuation lane: a crop within ..._MAX_DISP box heights (centre
    # distance) of an individual's last box, seen at most ..._GAP_SEC ago
    # (capped at VISION_INDIVIDUALS_MERGE_GAP_SEC), joins the best such
    # individual at body cosine >= ..._THRESHOLD. Replay 2026-10-16: mixed
    # people 13.6% -> 6.3%, split passings 17.6% -> 15.6%, ~500 small
    # individuals a day instead of ~40. false = re-identification line only.
    vision_individuals_continuation_enabled: bool = Field(True, alias="VISION_INDIVIDUALS_CONTINUATION_ENABLED")
    vision_individuals_continuation_threshold: float = Field(0.88, ge=-1.0, le=1.0, alias="VISION_INDIVIDUALS_CONTINUATION_THRESHOLD")
    vision_individuals_continuation_gap_sec: float = Field(10.0, ge=0.0, alias="VISION_INDIVIDUALS_CONTINUATION_GAP_SEC")
    vision_individuals_continuation_max_disp: float = Field(1.5, gt=0.0, alias="VISION_INDIVIDUALS_CONTINUATION_MAX_DISP")
    # Faces (walkway person crops, 2026-10-15): cosine similarity to the
    # nearest same-kind face centroid (facenet VGGFace2, 512-d) at or above
    # this wins assignment over appearance. Same-person facenet pairs usually
    # sit well above 0.6, different people well below. <= 0 disables faces.
    vision_individuals_face_match_threshold: float = Field(0.60, alias="VISION_INDIVIDUALS_FACE_MATCH_THRESHOLD")
    # Stationary fixtures (orion/vision/stationary.py): an individual whose box
    # keeps IoU >= VISION_STATIONARY_IOU with the box its run started at, with
    # gaps <= VISION_STATIONARY_MAX_GAP_SEC, for VISION_STATIONARY_MIN_SEC is a
    # prop (the patio skeleton, 2026-10-15): no asks, attention, rhythm or head
    # count. Moving ends it. VISION_STATIONARY_MIN_SEC <= 0 disables.
    vision_stationary_min_sec: float = Field(1800.0, alias="VISION_STATIONARY_MIN_SEC")
    vision_stationary_iou: float = Field(0.5, alias="VISION_STATIONARY_IOU")
    vision_stationary_max_gap_sec: float = Field(300.0, alias="VISION_STATIONARY_MAX_GAP_SEC")
    # Streams whose individuals can become stationary props (2026-11-04). The
    # office camera (cam0) stays out: a person at a desk sits still for hours.
    # Same rule as orion-vision-window's WINDOW_STATIONARY_STREAMS. Empty = none.
    vision_stationary_streams: str = Field("walkway,doorbell", alias="VISION_STATIONARY_STREAMS")
    # Room cameras (2026-11-24, #3614): their own, longer hold; a gap always
    # ends a run and a crop with a face starts a new one, so Juniper sitting
    # still never leaves her seat marked as a prop. Live 11-15..16 a pile of
    # office boxes read as a person in one box for 4-5 h; real people held one
    # box for at most 22 min. Same keys as orion-vision-window. Empty = none.
    vision_stationary_room_streams: str = Field("cam0", alias="VISION_STATIONARY_ROOM_STREAMS")
    vision_stationary_room_min_sec: float = Field(7200.0, alias="VISION_STATIONARY_ROOM_MIN_SEC")
    # Two observations of one individual this close together are one sighting.
    vision_individuals_merge_gap_sec: float = Field(60.0, alias="VISION_INDIVIDUALS_MERGE_GAP_SEC")
    # Rows read per stream per tick; the cursor carries the rest to the next tick.
    vision_individuals_batch_rows: int = Field(5000, alias="VISION_INDIVIDUALS_BATCH_ROWS")
    # A stream's first-ever tick looks back at most this far.
    vision_individuals_lookback_ceiling_sec: float = Field(3600.0, alias="VISION_INDIVIDUALS_LOOKBACK_CEILING_SEC")
    # Leave crops newer than this for the next tick (writes land out of order).
    vision_individuals_settle_sec: float = Field(30.0, alias="VISION_INDIVIDUALS_SETTLE_SEC")
    # Match candidates: individuals seen within this many days, plus all labeled ones.
    vision_individuals_candidate_days: float = Field(30.0, alias="VISION_INDIVIDUALS_CANDIDATE_DAYS")
    vision_crop_retention_days: float = Field(7.0, alias="VISION_CROP_RETENTION_DAYS")
    # Person learning (app/vision_person_model.py): albums of named people from
    # Juniper's answers, learned accept/reject bars, "probably X" guesses for
    # unnamed clusters. Off = no album, bars or guesses are written.
    vision_person_model_enabled: bool = Field(True, alias="VISION_PERSON_MODEL_ENABLED")
    # One record per person (2026-10-22, app/person_record.py): camera names
    # link to person rows, Juniper's answers become person facts, and Orion asks
    # her about people. False: none of that is written or asked.
    person_record_enabled: bool = Field(True, alias="PERSON_RECORD_ENABLED")
    # "Who is X to you?" style questions per local day, their own budget (0 = none).
    person_fact_ask_daily_cap: int = Field(3, alias="PERSON_FACT_ASK_DAILY_CAP")
    # Bound on the false-accept rate of each person's accept bar (conformal).
    vision_person_false_accept_alpha: float = Field(0.05, alias="VISION_PERSON_FALSE_ACCEPT_ALPHA")
    # A crop's score is the mean of its top-k cosines to the person's album.
    vision_person_top_k: int = Field(3, alias="VISION_PERSON_TOP_K")
    # Channel used when a cluster or person has no face vectors (body | osnet).
    vision_person_fallback_channel: str = Field("body", alias="VISION_PERSON_FALLBACK_CHANNEL")
    # Face bars are fitted on unnamed clusters seen this many days back (faces
    # are rare; an accept bar needs about people / alpha face clusters). Guesses
    # stay on the VISION_INDIVIDUALS_CANDIDATE_DAYS street. <= that = old rule.
    # Unnamed clusters are pruned after VISION_SIGHTING_RETENTION_DAYS (90).
    vision_person_face_candidate_days: float = Field(90.0, alias="VISION_PERSON_FACE_CANDIDATE_DAYS")
    # Split the false-accept alpha only across labels that are one real person
    # (person rows marked not_a_person in the Hub do not count and never get an
    # accept bar). False = every label, as before.
    vision_person_alpha_split_people_only: bool = Field(True, alias="VISION_PERSON_ALPHA_SPLIT_PEOPLE_ONLY")
    # Age-band veto (orion/vision/age_band.py): a guess never names a person whose
    # age Juniper gave (child / adult) when the cluster's stored vectors confidently
    # read as the other band. Removes candidates only; off on cameras with a prior.
    vision_person_age_veto_enabled: bool = Field(True, alias="VISION_PERSON_AGE_VETO_ENABLED")
    # Stroller / dog next to the person drops a guess its album says is unlikely
    # (docs/superpowers/specs/2026-11-24-walkway-clue-evidence-design.md, patch 3).
    vision_person_clue_veto_enabled: bool = Field(True, alias="VISION_PERSON_CLUE_VETO_ENABLED")
    # Somebody in street clothes is not asked about as a person who wears a work uniform in their album, and
    # the other way round (orion/vision/uniform_read.py). Drops or weakens a guess only; never names anyone.
    vision_person_uniform_veto_enabled: bool = Field(True, alias="VISION_PERSON_UNIFORM_VETO_ENABLED")
    # Each picture Juniper confirmed is the named person (a "same" picture verdict,
    # e.g. "Yes, that's X" on a walkway story card) teaches the person model as a
    # positive example, even when its group looks like two people. False = only
    # whole named groups teach positives; existing picture_same rows are revoked.
    vision_person_picture_same_positives: bool = Field(True, alias="VISION_PERSON_PICTURE_SAME_POSITIVES")
    # The person model runs inside the individuals tick at most this often.
    vision_person_model_interval_sec: float = Field(600.0, alias="VISION_PERSON_MODEL_INTERVAL_SEC")
    # Comma list of crop labels the retention prune never deletes (labelled
    # examples for person learning). "0" or empty = prune every label.
    vision_crop_retention_keep_labels: str = Field("person", alias="VISION_CROP_RETENTION_KEEP_LABELS")
    # Deleting saved pictures (issue #5753; app/vision_saved_delete.py). false = Hub's Delete button says it
    # is off, and nothing expires.
    vision_saved_pictures_delete_enabled: bool = Field(True, alias="VISION_SAVED_PICTURES_DELETE_ENABLED")
    # How long orion-vision-host may take to confirm one batch of files (at most 500). No answer = nothing
    # deleted from the database.
    vision_picture_files_delete_timeout_sec: float = Field(30.0, gt=0.0, alias="VISION_PICTURE_FILES_DELETE_TIMEOUT_SEC")
    # Saved pictures of people nobody named, by camera: "carbon=30" deletes them after 30 days. A camera
    # that is not listed keeps them (Juniper 2026-10-20). Named = a label, or a live example for the crop.
    vision_unnamed_person_expiry_days: str = Field("carbon=30", alias="VISION_UNNAMED_PERSON_EXPIRY_DAYS")
    vision_sighting_retention_days: float = Field(90.0, alias="VISION_SIGHTING_RETENTION_DAYS")
    # Zone head counts (the patio; config/vision_zones.yaml presence: true):
    # "present" if a non-stationary box was seen in the zone within this many
    # seconds, "recent" within the grace, else "absent".
    vision_patio_present_sec: float = Field(120.0, alias="VISION_PATIO_PRESENT_SEC")
    vision_patio_grace_sec: float = Field(600.0, alias="VISION_PATIO_GRACE_SEC")
    # Attention score (app/vision_attention_score.py): a sighting at or above
    # this writes one vision_events row event_type='attention_worthy'.
    vision_attention_threshold: float = Field(0.70, alias="VISION_ATTENTION_THRESHOLD")
    # Walkway album (app/vision_album.py): when enabled, each attention_worthy
    # insert queues a copy of its ring frame (the ring only holds ~307 s);
    # the batch writes VISION_ALBUM_DIR/frames and album.jsonl after commit.
    # Dark by default. A missing album dir is declined, not created.
    vision_album_enabled: bool = Field(False, alias="VISION_ALBUM_ENABLED")
    vision_album_dir: str = Field("/mnt/telemetry/vision/album", alias="VISION_ALBUM_DIR")
    # Outdoor streams only — app/vision_album.OUTDOOR_STREAMS enforces this in code.
    vision_album_streams: str = Field("walkway", alias="VISION_ALBUM_STREAMS")
    vision_album_tolerance_ms: int = Field(3000, alias="VISION_ALBUM_TOLERANCE_MS")
    vision_album_max_frames: int = Field(500, alias="VISION_ALBUM_MAX_FRAMES")  # 0 = no cap
    vision_album_retention_days: float = Field(14.0, alias="VISION_ALBUM_RETENTION_DAYS")  # 0 = forever
    # A ring frame younger than this may still be half-written by the vision
    # host: the hook reaches for an older one instead (the integrity gate would
    # reject a torn JPEG anyway, this avoids trying one).
    vision_album_min_age_sec: float = Field(2.0, alias="VISION_ALBUM_MIN_AGE_SEC")
    # Asks: an unlabeled individual seen this often, across this many local
    # days, gets one question to Juniper.
    vision_ask_min_sightings: int = Field(10, alias="VISION_ASK_MIN_SIGHTINGS")
    vision_ask_min_days: int = Field(5, alias="VISION_ASK_MIN_DAYS")
    vision_ask_expiry_days: float = Field(7.0, alias="VISION_ASK_EXPIRY_DAYS")
    # Same key as orion-vision-host. 0 (default, Juniper 2026-10-20) = the host
    # keeps crop thumbnails forever, so an ask may show any of them. A positive
    # value = the host prunes after this many days: an ask then only shows a
    # thumbnail young enough to outlive it, and none if this is not longer
    # than VISION_ASK_EXPIRY_DAYS.
    vision_crop_thumb_retention_days: float = Field(0.0, alias="VISION_CROP_THUMB_RETENTION_DAYS")
    # An ask that expired unanswered is not repeated for this long.
    vision_ask_cooldown_days: float = Field(30.0, alias="VISION_ASK_COOLDOWN_DAYS")
    # The walkway camera's daily ask budget: vision_individual asks only (since 2026-10-06; memory
    # confirmation cards have their own caps in orion-memory-consolidation), counted from
    # orion_ask.created_at since local midnight, so a restart cannot reset it.
    orion_ask_daily_cap: int = Field(2, alias="ORION_ASK_DAILY_CAP")
    # Visual confirmation asks (2026-10-15). A person whose face was seen this
    # many times gets "who is this?" the same day; only people with this many
    # faces are compared for "are these the same person?". 0 disables both.
    vision_ask_face_min_faces: int = Field(5, alias="VISION_ASK_FACE_MIN_FACES")
    # Two people whose face centroids are at least this alike (cosine) get
    # "are these the same person?". Measured live 2026-10-15: known-different
    # faces median 0.27; the same face seconds apart median 0.65, 10th pct 0.39.
    vision_same_ask_min_face_cosine: float = Field(0.40, alias="VISION_SAME_ASK_MIN_FACE_COSINE")
    # Daily cap for the face asks together (both kinds), counted from orion_ask
    # since local midnight. Separate from ORION_ASK_DAILY_CAP (the slow
    # 10-sightings rule) and from the memory confirmation caps.
    vision_confirm_ask_daily_cap: int = Field(6, alias="VISION_CONFIRM_ASK_DAILY_CAP")
    # Daily cap for "Is this <name>?" asks (vision_person_confirm), since local
    # midnight. Separate from ORION_ASK_DAILY_CAP, which the slow rule uses up first.
    vision_person_confirm_ask_daily_cap: int = Field(6, alias="VISION_PERSON_CONFIRM_ASK_DAILY_CAP")
    # Own daily slots for "Is this <name>?" on camera-prior guesses (the office camera):
    # the shared cap above goes to walkway guesses first. 0 = office guesses never asked.
    vision_person_confirm_prior_ask_daily_cap: int = Field(2, alias="VISION_PERSON_CONFIRM_PRIOR_ASK_DAILY_CAP")
    # Splitting individuals from Juniper's picture answers (2026-10-16,
    # docs/superpowers/specs/2026-10-16-vision-individual-split-proposal.md).
    # A picture she marks "someone else" moves out of the asked individual into
    # a new one (plus close FACE matches; body-only crops never follow). The
    # side she confirmed keeps its id and name. Off: verdicts are recorded only,
    # nothing moves, and the matcher ignores cannot-links.
    vision_split_on_verdict_enabled: bool = Field(True, alias="VISION_SPLIT_ON_VERDICT_ENABLED")
    # A member face crop follows the moved picture when its face cosine to the
    # moved picture's face is at least this AND beats the confirmed picture's
    # face by VISION_SPLIT_FOLLOW_MARGIN.
    vision_split_follow_min_face_cosine: float = Field(0.60, alias="VISION_SPLIT_FOLLOW_MIN_FACE_COSINE")
    vision_split_follow_margin: float = Field(0.10, alias="VISION_SPLIT_FOLLOW_MARGIN")
    # A split that would move more than this fraction of the individual's crops
    # is refused ([VISION_SPLIT_REFUSED] reason=majority).
    vision_split_max_move_fraction: float = Field(0.5, alias="VISION_SPLIT_MAX_MOVE_FRACTION")
    # Cannot-link in the matcher: a crop whose best face match X is within this
    # cosine of an individual Juniper said is different from X does not join X
    # by face (it falls through to the body rule).
    vision_individuals_cannot_link_margin: float = Field(0.10, alias="VISION_INDIVIDUALS_CANNOT_LINK_MARGIN")
    # Local clock for "07:40", distinct days, weekday/weekend, and the ask cap day.
    vision_local_tz: str = Field("America/Denver", alias="VISION_LOCAL_TZ")

    # Office sessions (app/vision_office_sessions.py, app/vision_office_sessions_loop.py; office camera
    # design PR #3127 step B). One row per visit to a room camera: span, who (probably), activity
    # timeline. The Temporal Self labels the office company arc from it; an unknown person opens the
    # "Who is this?" card right away. false = the reducer does not run.
    vision_office_sessions_enabled: bool = Field(True, alias="VISION_OFFICE_SESSIONS_ENABLED")
    vision_office_sessions_interval_sec: float = Field(60.0, ge=0.0, alias="VISION_OFFICE_SESSIONS_INTERVAL_SEC")
    # Room streams that get sessions (comma-separated presence ids).
    vision_office_sessions_streams: str = Field("cam0,carbon", alias="VISION_OFFICE_SESSIONS_STREAMS")
    # A visit becomes final this long after it ended: longer than VISION_PERSON_MODEL_INTERVAL_SEC,
    # so the person model has guessed every record before "who" is fixed.
    vision_office_sessions_settle_sec: float = Field(660.0, ge=0.0, alias="VISION_OFFICE_SESSIONS_SETTLE_SEC")
    vision_office_sessions_lookback_hours: float = Field(24.0, gt=0.0, alias="VISION_OFFICE_SESSIONS_LOOKBACK_HOURS")
    # "Who is this?" asks opened by office sessions per local day (one per session at most). 0 = none.
    # Separate from ORION_ASK_DAILY_CAP (the street rule), which does not count them.
    vision_office_ask_daily_cap: int = Field(4, ge=0, alias="VISION_OFFICE_ASK_DAILY_CAP")

    # Walkway motion stories (app/vision_motion.py, app/vision_motion_loop.py;
    # docs/superpowers/specs/2026-10-16-walkway-motion-stories-proposal.md).
    # One plain sentence per passing thing, from box maths. HUB ONLY until
    # Juniper's spot-check passes: nothing in Orion's cognition reads them.
    # false = the reducer does not run.
    vision_motion_stories_enabled: bool = Field(True, alias="VISION_MOTION_STORIES_ENABLED")
    vision_motion_story_interval_sec: float = Field(15.0, alias="VISION_MOTION_STORY_INTERVAL_SEC")
    # A passage ends after this long with no linked box (detector looks every ~5 s).
    vision_motion_story_close_gap_sec: float = Field(11.0, gt=0.0, alias="VISION_MOTION_STORY_CLOSE_GAP_SEC")
    # Fewer detections than this = a glimpse: stored, never published.
    vision_motion_story_min_detections: int = Field(3, ge=2, alias="VISION_MOTION_STORY_MIN_DETECTIONS")
    vision_motion_story_streams: str = Field("walkway,doorbell", alias="VISION_MOTION_STORY_STREAMS")
    vision_motion_story_settle_sec: float = Field(30.0, ge=0.0, alias="VISION_MOTION_STORY_SETTLE_SEC")
    vision_motion_story_initial_lookback_sec: float = Field(3600.0, ge=0.0, alias="VISION_MOTION_STORY_INITIAL_LOOKBACK_SEC")
    vision_motion_story_retention_days: float = Field(90.0, alias="VISION_MOTION_STORY_RETENTION_DAYS")
    # Box pixel space of the stream (walkway retina: 2560x1920). Edge clipping
    # and zones depend on it.
    vision_motion_frame_width: float = Field(2560.0, gt=0.0, alias="VISION_MOTION_FRAME_WIDTH")
    vision_motion_frame_height: float = Field(1920.0, gt=0.0, alias="VISION_MOTION_FRAME_HEIGHT")
    # Per-stream box pixel space, "stream=WxH,..." (e.g. "doorbell=1920x1440").
    # Used only for a crop that does not carry the detector's own frame size
    # (vision_crop_observation.frame_width/height, recorded since 2026-10-20);
    # a stream with no entry uses the global size above. Empty by default: the
    # doorbell's real size is not measured yet, and a guess is worse than none.
    vision_motion_frame_size_by_stream: str = Field("", alias="VISION_MOTION_FRAME_SIZE_BY_STREAM")
    # A story's first/last box within this share of the frame from an edge
    # entered/left through that edge (entry_edge/exit_edge); else "inside".
    vision_motion_edge_zone_frac: float = Field(0.05, ge=0.0, le=0.5, alias="VISION_MOTION_EDGE_ZONE_FRAC")
    # Stories starting before this are marked clean=false (RTSP smear before the
    # stream fix); the Hub tally and the replay eval count clean stories only.
    vision_motion_clean_since: str = Field("2026-10-16T18:59:00Z", alias="VISION_MOTION_CLEAN_SINCE")
    # Comma-separated individual ids that are props (never a story). Default:
    # the patio skeleton, never flagged stationary because its box drifts.
    vision_motion_prop_individual_ids: str = Field(
        "fefb24d7e4074e9f827ad711874f6edf", alias="VISION_MOTION_PROP_INDIVIDUAL_IDS")
    # Caption motion cross-check (app/vision_caption_motion.py, spec PR #2763
    # item 3 patch C). Each motion-story tick, a camera_caption on a story
    # stream whose text claims motion ("driving") is tagged motion_contradicted
    # / motion_supported by the story of the caption's own box (matched by IoU
    # at the frame), so readers can say "the vehicle did not move". Only rows
    # written in the last LOOKBACK seconds are read; older rows stay untagged.
    vision_caption_motion_check_enabled: bool = Field(True, alias="VISION_CAPTION_MOTION_CHECK_ENABLED")
    vision_caption_motion_lookback_sec: float = Field(21600.0, gt=0.0, alias="VISION_CAPTION_MOTION_LOOKBACK_SEC")
    vision_caption_motion_min_iou: float = Field(0.5, gt=0.0, le=1.0, alias="VISION_CAPTION_MOTION_MIN_IOU")

    # Walkway rollups by hour, day, week and month (app/vision_rollup.py,
    # app/vision_rollup_loop.py; orion/vision/walkway_rollup.py). Deterministic
    # counts into vision_rollup; day rows from hour rows, week/month from days.
    # false = the reducer does not run (readers then see no new rows).
    vision_rollup_enabled: bool = Field(True, alias="VISION_ROLLUP_ENABLED")
    vision_rollup_interval_sec: float = Field(300.0, alias="VISION_ROLLUP_INTERVAL_SEC")
    vision_rollup_streams: str = Field("walkway,cam0", alias="VISION_ROLLUP_STREAMS")
    # A vehicle individual seen in this many different clock hours of the
    # trailing 24 h is a parked car the stationary rule missed: not a passing.
    vision_rollup_parked_min_hours: int = Field(4, ge=1, alias="VISION_ROLLUP_PARKED_MIN_HOURS")
    # Missing hour rows are built back this far each tick (older ones: the
    # backfill script, scripts/backfill_vision_rollups.py).
    vision_rollup_catchup_hours: int = Field(48, ge=3, alias="VISION_ROLLUP_CATCHUP_HOURS")
    # Pictures of the moment for published stories (app/vision_story_strip.py,
    # 2026-10-17). The motion loop saves a padded crop + small frame per walker
    # crop while its frame still exists (the shared frames dir keeps ~60 s),
    # then up to 4 crops + one boxed full frame per published story under
    # VISION_STORY_STRIP_DIR/<story_id>/. false = no pictures (cards say so).
    vision_story_strips_enabled: bool = Field(True, alias="VISION_STORY_STRIPS_ENABLED")
    vision_story_frames_dir: str = Field("/mnt/telemetry/vision/frames", alias="VISION_STORY_FRAMES_DIR")
    vision_story_strip_dir: str = Field("/mnt/telemetry/vision/story_strips", alias="VISION_STORY_STRIP_DIR")
    # 0 (default, Juniper 2026-10-20) = strips are kept forever: no age rule
    # deletes a strip, story retention never deletes a story row that still
    # has its picture, and the orphan-directory sweep is off. A positive value
    # = a strip is kept until this long after its story ended AND Juniper has
    # given it a verdict ("Can't tell" counts); an unchecked story keeps its
    # picture until story retention deletes the story row itself.
    vision_story_strip_retention_days: float = Field(0.0, alias="VISION_STORY_STRIP_RETENTION_DAYS")
    # Pending crops/frames waiting for their story; older ones are deleted.
    vision_story_strip_pending_sec: float = Field(3600.0, gt=0.0, alias="VISION_STORY_STRIP_PENDING_SEC")
    # dark = median RMS contrast (std of luma, 0..1) of the strip's crops below
    # this. Measured live 2026-10-17: night crops 0.012-0.075, day/dusk >= 0.134.
    vision_story_strip_dark_contrast: float = Field(0.10, ge=0.0, le=1.0, alias="VISION_STORY_STRIP_DARK_CONTRAST")
    # One full frame per camera per UTC hour, kept for N days, with an index of
    # what the detector saw around it (app/vision_hourly_frames.py, 2026-10-29).
    # Evidence for sunny-vs-grey detector comparisons; frames come from
    # VISION_STORY_FRAMES_DIR. Streams: stream_id=frame file prefix (bare
    # stream_id = retina naming <stream>_<stream>; cam0's edge writes frame_*).
    vision_hourly_frames_enabled: bool = Field(True, alias="VISION_HOURLY_FRAMES_ENABLED")
    vision_hourly_frames_interval_sec: float = Field(60.0, ge=0.0, alias="VISION_HOURLY_FRAMES_INTERVAL_SEC")
    vision_hourly_frames_dir: str = Field("/mnt/telemetry/vision/hourly_frames", alias="VISION_HOURLY_FRAMES_DIR")
    # Whole days older than this are deleted. 0 = keep forever.
    vision_hourly_frames_retention_days: float = Field(14.0, ge=0.0, alias="VISION_HOURLY_FRAMES_RETENTION_DAYS")
    vision_hourly_frames_streams: str = Field(
        "walkway,cam0,doorbell", alias="VISION_HOURLY_FRAMES_STREAMS")

    # Rhythm learner: fits when things usually happen, emits expectations,
    # grades them met / missed / unscorable.
    vision_rhythm_interval_sec: float = Field(900.0, alias="VISION_RHYTHM_INTERVAL_SEC")
    vision_rhythm_min_occurrences: int = Field(5, alias="VISION_RHYTHM_MIN_OCCURRENCES")
    vision_rhythm_min_days: int = Field(5, alias="VISION_RHYTHM_MIN_DAYS")
    vision_rhythm_history_days: float = Field(28.0, alias="VISION_RHYTHM_HISTORY_DAYS")
    # Circular kernel bandwidth over minute-of-day.
    vision_rhythm_bandwidth_min: float = Field(20.0, alias="VISION_RHYTHM_BANDWIDTH_MIN")
    # Expectations below this hit rate are not emitted.
    vision_rhythm_min_confidence: float = Field(0.5, alias="VISION_RHYTHM_MIN_CONFIDENCE")
    vision_rhythm_max_per_subject: int = Field(3, alias="VISION_RHYTHM_MAX_PER_SUBJECT")
    # Wait this long after a window closes before grading it, so the
    # individuals reducer has caught up on that window's crops.
    vision_rhythm_score_lag_sec: float = Field(600.0, alias="VISION_RHYTHM_SCORE_LAG_SEC")
    # A window the camera watched for less than this fraction of is graded
    # unscorable, not missed.
    vision_rhythm_min_coverage: float = Field(0.8, alias="VISION_RHYTHM_MIN_COVERAGE")
    # The expect key (orion:vision:expect:<stream>) is refreshed on its own,
    # cheap clock -- the open-window query and SET/DEL only, no fitting -- so
    # steering starts within this many seconds of a window opening rather
    # than up to one rhythm tick late. 0 disables (the rhythm tick still sets it).
    vision_expect_refresh_interval_sec: float = Field(60.0, alias="VISION_EXPECT_REFRESH_INTERVAL_SEC")
    # Street continuity (app/vision_handoff.py + _loop.py, 2026-10-20): one passage
    # across the door and walkway cameras. Portals: config/vision_topology.yaml.
    # Off = no handoff rows, no steering, no street events, no handoff asks.
    vision_handoff_enabled: bool = Field(True, alias="VISION_HANDOFF_ENABLED")
    vision_handoff_interval_sec: float = Field(15.0, alias="VISION_HANDOFF_INTERVAL_SEC")
    # Motion-story kinds that open gap handoffs and overlap pairs (vehicles: no --
    # parked cars would pair all day).
    vision_handoff_kinds: str = Field("person,dog,bicycle,stroller", alias="VISION_HANDOFF_KINDS")
    # Kinds that open approach_door expectations and may open the doorbell's own live view.
    vision_handoff_look_kinds: str = Field("person,dog", alias="VISION_HANDOFF_LOOK_KINDS")
    # The prior band is replaced by the learned (split-conformal 10-90%) band after
    # this many met handoffs per portal and kind.
    vision_handoff_min_arrivals: int = Field(10, alias="VISION_HANDOFF_MIN_ARRIVALS")
    # Target camera looked at less than this share of the window -> unscorable, never missed.
    vision_handoff_min_coverage: float = Field(0.8, alias="VISION_HANDOFF_MIN_COVERAGE")
    # "Strong appearance" bars: cosine of the two stories' centroid vectors. Measured
    # live 2026-10-20 (walkway, 23 individuals): different people's body centroids
    # 95th pct 0.90, 99th 0.93; OSNet 95th 0.79, 99th 0.82. Face: the same-ask's 0.40 plus margin.
    vision_handoff_min_face_cosine: float = Field(0.50, alias="VISION_HANDOFF_MIN_FACE_COSINE")
    vision_handoff_min_body_cosine: float = Field(0.92, alias="VISION_HANDOFF_MIN_BODY_COSINE")
    vision_handoff_min_osnet_cosine: float = Field(0.82, alias="VISION_HANDOFF_MIN_OSNET_COSINE")
    # Attention gate: p below this AND (known person OR unusual for the hour).
    vision_handoff_attention_p: float = Field(0.05, alias="VISION_HANDOFF_ATTENTION_P")
    # "Same person?" asks opened from a strong met / overlap pair, per local day. 0 = none.
    vision_handoff_same_ask_daily_cap: int = Field(2, alias="VISION_HANDOFF_SAME_ASK_DAILY_CAP")
    vision_handoff_initial_lookback_sec: float = Field(3600.0, alias="VISION_HANDOFF_INITIAL_LOOKBACK_SEC")
    # Set orion:vision:expect:walkway while a walkway arrival window is ahead.
    vision_handoff_steer_enabled: bool = Field(True, alias="VISION_HANDOFF_STEER_ENABLED")
    # Set orion:vision:look:doorbell (the retina opens a live view, capped by
    # RETINA_RING_SELF_LOOK_MAX_PER_DAY) while a doorbell arrival window is ahead.
    vision_handoff_self_look_enabled: bool = Field(True, alias="VISION_HANDOFF_SELF_LOOK_ENABLED")
    # Publish StreetEventV1 on orion:vision:street:events (outbox in vision_handoff).
    vision_handoff_street_events_enabled: bool = Field(True, alias="VISION_HANDOFF_STREET_EVENTS_ENABLED")

    grammar_retention_interval_sec: float = Field(
        60.0, alias="GRAMMAR_RETENTION_INTERVAL_SEC"
    )
    # Per-cycle caps, deliberately much smaller than the startup caps above. Sized from the
    # measured cost of a delete on these tables (~4.1 ms/row on grammar_events: one
    # primary-key lookup per row across 8 indexes, poorly cached at this scale). That lookup
    # is gone since 2026-12-30, so the sums below are from before; measure before retuning.
    #
    #   12,000 rows/cycle (3 batches x 1000 x 4 tables)
    #   effective period ~109s, NOT 60s: the loop sleeps `interval` and THEN works, so the
    #     interval is a gap between cycles, not a fixed period. 12,000 rows x ~4.1 ms/row
    #     is ~49s of work on top of the 60s sleep.
    #   => ~9.5M rows/day of capacity, against 1.1M/day arrival and a ~13.8M one-time drain
    #   => drain completes in ~1.65 days, then the loop idles
    #
    # (An earlier version of this comment claimed 17.3M rows/day and "about a day" by
    # treating the interval as a fixed period. Code review caught it; the corrected figure
    # is ~1.8x slower and still comfortably ahead of arrival.)
    #
    # A batch that deletes fewer rows than batch_size ends that table's cycle early, so the
    # steady state costs a handful of empty probes. Keeping each cycle small is the point:
    # the startup job's full-speed pass was measured driving host I/O stall to ~21%, and
    # this service shares a disk with everything else on athena.
    grammar_retention_periodic_max_batches: int = Field(
        3, alias="GRAMMAR_RETENTION_PERIODIC_MAX_BATCHES"
    )
    grammar_retention_periodic_max_elapsed_sec: float = Field(
        20.0, alias="GRAMMAR_RETENTION_PERIODIC_MAX_ELAPSED_SEC"
    )

    # Bounds the WHOLE cycle, where the two settings above bound one table each. That gap
    # was a real missing bound: six tables x a 20s per-table cap is a 120s cycle on a 60s
    # timer, with nothing anywhere saying so. 45s leaves headroom inside the interval.
    #
    # run_one_retention_cycle splits this as a fair share across the tables that still have a
    # window configured, so the first table in the tuple (grammar_events, the only one
    # carrying real debt) cannot starve the five behind it.
    #
    # NOTE the batch cap above is deliberately NOT raised alongside this. At 3 batches
    # grammar_events uses 1.08-3.33s of its per-table budget (three consecutive live cycles)
    # and drains its 4.13M-row backlog in ~31 hours net of arrival. Raising it to 10 would
    # cut that at 3.3x the delete I/O, on a host already I/O-stalled ~22% of wall time and
    # where this same pass was measured driving stall to ~21%. Converging in a day is not a
    # problem worth buying with that. Raise it only with an I/O measurement in hand -- and
    # raise the cycle budget with it: at ~1.11s/batch, 10 batches needs ~11.1s, above the
    # 7.5s fair share a 45s budget gives the first of six tables. `effective_max_elapsed_sec`
    # on /grammar/truth is what tells you which cap actually bound.
    #
    # Fifteen tables need >=5s each; adding self_signal_outcome_association raises 70 -> 75.
    grammar_retention_periodic_max_cycle_sec: float = Field(
        75.0, alias="GRAMMAR_RETENTION_PERIODIC_MAX_CYCLE_SEC"
    )
    sql_writer_allow_accepted_pressure_ingest: bool = Field(
        False,
        alias="SQL_WRITER_ALLOW_ACCEPTED_PRESSURE_INGEST",
    )
    sql_writer_grammar_trace_batch_max: int = Field(64, alias="SQL_WRITER_GRAMMAR_TRACE_BATCH_MAX")
    # Per-lane grammar queue depth (hardcoded 512 until 2026-09-29). Kept small on purpose: the
    # queue is in memory and lost on restart. A governor run flushes ~900 events in ~10s onto ONE
    # lane (722 shed on 2026-09-29); overflow goes straight to durable bus_fallback_log and the
    # drain below replays it. Raising this trades durability for nothing.
    sql_writer_grammar_queue_maxsize: int = Field(512, alias="SQL_WRITER_GRAMMAR_QUEUE_MAXSIZE")
    # Self-healing replay of events shed with error='grammar queue full'. 0 disables.
    sql_writer_grammar_drain_interval_sec: float = Field(30.0, alias="SQL_WRITER_GRAMMAR_DRAIN_INTERVAL_SEC")
    sql_writer_grammar_drain_batch: int = Field(200, alias="SQL_WRITER_GRAMMAR_DRAIN_BATCH")
    sql_writer_grammar_trace_batch_timeout_sec: float = Field(45.0, alias="SQL_WRITER_GRAMMAR_TRACE_BATCH_TIMEOUT_SEC")
    # Act ledger (rung 2, docs/superpowers/specs/2026-10-14-orion-thinking-architecture-design.md):
    # materialise act_opened/act_closed grammar events into grammar_acts and grade closed acts into
    # substrate_action_outcomes + substrate_action_effect_posterior (orion/grammar/act_ledger.py).
    sql_writer_act_ledger_enabled: bool = Field(True, alias="SQL_WRITER_ACT_LEDGER_ENABLED")
    # Horizon resolver cadence: closes juniper_replied acts from Juniper turn starts and expires
    # producer-reported acts past their horizon. 0 disables (open acts then stay open).
    sql_writer_act_resolver_interval_sec: float = Field(60.0, alias="SQL_WRITER_ACT_RESOLVER_INTERVAL_SEC")
    # Attention patch 4a (docs/superpowers/specs/2026-11-12-attention-camera-asks-bind-design.md): each resolver
    # tick opens a vision.ask act for every camera ask Orion made in the last 24 h that has none
    # (app/ask_acts.py); the resolver grades it from Juniper's answer. Juniper's own story-naming cards never
    # open one. Off: no new ask acts (open ones still close) and the ask want carries no per-rule outcome (a graded
    # family then uses its family mean). Only the last 24 h are opened: after an outage or off->on longer than that,
    # run services/orion-sql-writer/scripts/backfill_camera_ask_acts.py.
    sql_writer_act_camera_asks_enabled: bool = Field(True, alias="SQL_WRITER_ACT_CAMERA_ASKS_ENABLED")
    # Settle-time scoring of world-action episodes (attend-to-act loop; app/world_settlement_loop.py),
    # moved here from orion-feedback-runtime 2026-11-04. Record-only. 0 disables (episodes then stay
    # unscored and the world action learns nothing).
    sql_writer_world_settlement_interval_sec: float = Field(30.0, alias="SQL_WRITER_WORLD_SETTLEMENT_INTERVAL_SEC")
    # Hourly kWh per Orion power source (app/orion_energy_rollup.py), kept after raw watts are
    # pruned. 0 disables, and months of Orion energy history are then lost after 30 days.
    orion_energy_rollup_interval_sec: float = Field(600.0, alias="ORION_ENERGY_ROLLUP_INTERVAL_SEC")
    # Hourly attribution of each host's chassis energy above its pinned rest (config/physiology/
    # rest_body.yaml) into rest / sponsored / metered (acts) / unattributed:
    # orion_energy_attribution_hourly (app/orion_energy_attribution.py). 0 disables.
    orion_energy_attribution_interval_sec: float = Field(600.0, alias="ORION_ENERGY_ATTRIBUTION_INTERVAL_SEC")
    # Leased evals (2026-11-12): an operator-class lease's (an eval's) card share is sponsored_wh, not
    # metered / leased-unmetered. false = it counts like any other lease.
    orion_energy_attribution_operator_sponsored: bool = Field(
        True, alias="ORION_ENERGY_ATTRIBUTION_OPERATOR_SPONSORED")
    # Act downstream use (app/act_downstream_use.py, body economy weight source (a)): per act,
    # was its output cited by a later decision within 72 h. 0 disables (no rows, no weights).
    act_downstream_use_interval_sec: float = Field(900.0, alias="ACT_DOWNSTREAM_USE_INTERVAL_SEC")
    # Goal episode verdicts (act consequence bets Patch 2, #3953; app/field_goal_verdict.py): once every act that
    # served a goal episode settled, write completed / failed / void and the target's failure discount on the
    # field_goal_episode row. 0 disables (no verdicts; the goal producer then reads no discount).
    field_goal_verdict_interval_sec: float = Field(60.0, alias="FIELD_GOAL_VERDICT_INTERVAL_SEC")
    # Rung 3 (thinking architecture, "bind the winner to action"): stamp an act's workspace_ref with
    # the world-first winner it answers (orion/grammar/act_ledger.py ACT_ANSWERS_WORKSPACE_REFS) and,
    # at close, write Orion's own non-final `acted` verdict on that loop (attention_loop_outcome,
    # actor='orion'). Off: no stamping, no Orion loop verdicts; the ledger itself is unchanged.
    sql_writer_act_workspace_binding_enabled: bool = Field(True, alias="SQL_WRITER_ACT_WORKSPACE_BINDING_ENABLED")
    # Act energy cost: fill grammar_acts.cost_json wh_by_host (whole machine above the pinned rest),
    # wh_gpu_by_host / usd / heat_c_by_host / basis on close from the act's GPU leases, per-card watts
    # and the host's chassis watts (orion/grammar/act_energy_fill.py).
    sql_writer_act_energy_cost_enabled: bool = Field(True, alias="SQL_WRITER_ACT_ENERGY_COST_ENABLED")
    # Outreach act predicted = Juniper's reply base rate for that time of day (orion/grammar/reply_base_rate.py).
    sql_writer_act_reply_base_rate_enabled: bool = Field(True, alias="SQL_WRITER_ACT_REPLY_BASE_RATE_ENABLED")
    # Body car SHADOW (Phase 4 spec section 4.4): graded traverse closes update act:traverse only when on. Shipped off
    # by the parent spec's lock (orion/grammar/act_ledger.py configure_body_traverse_posterior).
    orion_body_traverse_posterior: bool = Field(False, alias="ORION_BODY_TRAVERSE_POSTERIOR")
    # How old the newest broadcast row may be when a car act stamps the session hold.
    # A stored ceiling. The bind does not compute a median. Default 360 covers the
    # slow broadcast gaps in issue #3456 and still refuses a log that has been dead for hours.
    attention_world_body_stamp_max_age_sec: float = Field(
        360.0, gt=0, alias="ATTENTION_WORLD_BODY_STAMP_MAX_AGE_SEC"
    )

    @property
    def route_map_degraded(self) -> bool:
        """True when the env route map was unreadable and the defaults are in use.

        Boot coverage checks must not inspect ``route_map`` alone in that case:
        they would pass against defaults while every live override is gone.
        """
        self.route_map  # ensure parse + warn ran once
        return bool(getattr(self, "_route_map_degraded", False))

    @property
    def route_map(self) -> dict[str, str]:
        raw = self.sql_writer_route_map_json
        try:
            overrides = json.loads(raw)
        except Exception:
            self._mark_route_map_degraded(
                "sql_writer_route_map_unreadable using DEFAULT_ROUTE_MAP only len=%s",
                len(raw),
            )
            return dict(DEFAULT_ROUTE_MAP)
        if not isinstance(overrides, dict):
            self._mark_route_map_degraded(
                "sql_writer_route_map_not_object using DEFAULT_ROUTE_MAP only type=%s",
                type(overrides).__name__,
            )
            return dict(DEFAULT_ROUTE_MAP)
        object.__setattr__(self, "_route_map_degraded", False)
        return {**DEFAULT_ROUTE_MAP, **overrides}

    def _mark_route_map_degraded(self, message: str, *args: object) -> None:
        """Log a bad route map once and flag boot/health as degraded.

        ``route_map`` runs on every envelope. A warning per envelope would
        hide the line. This does not raise: a mangled map must not take the
        writer down. The same choice is in ``app/route_coverage.py``.
        """
        object.__setattr__(self, "_route_map_degraded", True)
        if getattr(self, "_route_map_warned", False):
            return
        object.__setattr__(self, "_route_map_warned", True)
        logger.warning(message, *args)

    @property
    def effective_stream_channels(self) -> list[str]:
        """Redis Streams this writer reads through a consumer group (not pub/sub). #3920."""
        return [self.gpu_pool_event_stream_key] if self.gpu_pool_event_stream_enabled else []

    @property
    def effective_subscribe_channels(self) -> list[str]:
        """Back-compat alias.

        Some refactor branches referenced `effective_subscribe_channels`.
        We keep env as source of truth and simply expose the configured list.
        """
        channels = list(self.sql_writer_subscribe_channels)
        if not self.sql_writer_enable_grammar_channel:
            channels = [c for c in channels if c != "orion:grammar:event"]
        if self.sql_writer_enable_spark_snapshot_channel and "orion:spark:state:snapshot" not in channels:
            channels.append("orion:spark:state:snapshot")
        # action.outcome.emit.v1 is a code-default route with no feature toggle; guarantee its
        # channel is always subscribed so a stale operator env list cannot silently drop the
        # autonomy feedback lane before it can even reach the fallback log.
        if "orion:autonomy:action:outcome" not in channels:
            channels.append("orion:autonomy:action:outcome")
        # routing.decision.record.v1 / orion:routing:decision force-append guard
        # (added 2026-09-03) removed 2026-09-05: the channel, schema, and
        # RoutingDecisionSQL model are all retired -- decision_router.route()
        # (the only producer) confirmed unreachable from any current Hub UI
        # mode, so the channel never carried a single event before being
        # removed. See this change's PR description.
        # Same guarantee, same reason, learned the same way. biometrics.cluster.v1 is a
        # code-default route with no feature toggle, and SQL_WRITER_SUBSCRIBE_CHANNELS
        # REPLACES the Python default wholesale rather than merging the way `route_map`
        # does -- so adding the channel to settings.py alone left the writer with a
        # correct route, a correct model, working retention, a created table, green
        # tests, and no subscription. Caught in review before deploy; the code default
        # is not sufficient on its own for this field.
        if "orion:biometrics:cluster" not in channels:
            channels.append("orion:biometrics:cluster")
        # Same guarantee again. SQL_WRITER_SUBSCRIBE_CHANNELS replaces rather than
        # merges, so a code-default route with no env entry is a route to nowhere --
        # which is exactly how orion:biometrics:cluster shipped inert the first time.
        if "orion:power:intent:settled" not in channels:
            channels.append("orion:power:intent:settled")
        if "orion:cabinet:ambient:spike" not in channels:
            channels.append("orion:cabinet:ambient:spike")
        if "orion:home:cooling:sample" not in channels:
            channels.append("orion:home:cooling:sample")
        if "orion:office:env:sample" not in channels:
            channels.append("orion:office:env:sample")
        if "orion:closet:env:sample" not in channels:
            channels.append("orion:closet:env:sample")
        # Same guarantee as cooling: SQL_WRITER_SUBSCRIBE_CHANNELS replaces rather
        # than merges, so a pre-energy operator .env would leave these routes inert.
        for energy_channel in (
            "orion:energy:usage:observed",
            "orion:energy:cost:accrued",
            "orion:energy:run_cost:estimated",
            "orion:energy:bill:actual",
            "orion:energy:bill:forecast",
            "orion:energy:reconcile",
            "orion:energy:stakes:snapshot",
            "orion:energy:importer:status",
        ):
            if energy_channel not in channels:
                channels.append(energy_channel)
        # Same guarantee again, same reason. chat_stance.belief.write.v1 is a
        # code-default route with no feature toggle, and SQL_WRITER_SUBSCRIBE_
        # CHANNELS replaces rather than merges -- a stale already-deployed
        # operator .env that predates this channel would otherwise leave the
        # route/model/table all correct and the write silently going nowhere.
        # (Review note: this repeated per-channel guard pattern is a known,
        # accepted maintenance cost -- a real union(code_defaults,
        # env_configured) mechanism would remove the whole category, but
        # refactoring this property is left to a follow-up patch rather than
        # done here across two independently in-flight branches at once.)
        if "orion:chat_stance:belief:write" not in channels:
            channels.append("orion:chat_stance:belief:write")
        # Same guarantee again, same reason -- confirmed twice already this
        # session (chat_stance:belief:write and the since-retired
        # self_study:items:write both shipped without this and were caught by
        # review, one after merging). self_concept.history.write.v1 is a code-default route
        # with no feature toggle; SQL_WRITER_SUBSCRIBE_CHANNELS replaces
        # rather than merges.
        if "orion:self_concept:history:write" not in channels:
            channels.append("orion:self_concept:history:write")
        # Same guarantee, same reason. personality.naming.v1 (Orion's verdicts
        # on their own dispositions, Hub self-inquiry naming runs) is a
        # code-default route with no feature toggle.
        if "orion:personality:naming" not in channels:
            channels.append("orion:personality:naming")
        # Same guarantee again, same reason. self_sense.eval.write.v1 is a
        # code-default route with no feature toggle (producer: services/
        # orion-hub/evals/run_self_sense_eval.py); this exact omission made
        # PRs #2102/#2105 silent no-ops.
        if "orion:self_sense:eval:write" not in channels:
            channels.append("orion:self_sense:eval:write")
        # Same guarantee again, same reason. attention.schema.v1 is a
        # code-default route with no feature toggle (four producers, one
        # writer -- docs/superpowers/specs/2026-09-04-attention-schema-
        # surface-design.md); SQL_WRITER_SUBSCRIBE_CHANNELS replaces rather
        # than merges.
        if "orion:attention:schema" not in channels:
            channels.append("orion:attention:schema")
        # Same guarantee again, same reason. curiosity.peer.brief.v1 is a
        # code-default route with no feature toggle; SQL_WRITER_SUBSCRIBE_
        # CHANNELS replaces rather than merges -- a stale already-deployed
        # operator .env that predates this channel would otherwise leave
        # the route/model/table all correct and the write silently going
        # nowhere.
        if "orion:curiosity:peer:brief" not in channels:
            channels.append("orion:curiosity:peer:brief")
        # Same guarantee again, same reason. curiosity.supervisor.reading.v1
        # is a code-default route with no feature toggle.
        if "orion:curiosity:supervisor:reading" not in channels:
            channels.append("orion:curiosity:supervisor:reading")
        # Same guarantee again, same reason. cockpit.hop.v1 is a
        # code-default route with no feature toggle; SQL_WRITER_SUBSCRIBE_
        # CHANNELS replaces rather than merges -- a stale already-deployed
        # operator .env that predates this channel would otherwise leave
        # the route/model/table all correct and the write silently going
        # nowhere.
        if "orion:cockpit:hop" not in channels:
            channels.append("orion:cockpit:hop")
        # Same guarantee, same reason (durable.run.state.v1 is a code-default
        # route with no feature toggle; SQL_WRITER_SUBSCRIBE_CHANNELS replaces).
        if "orion:durable:run:state" not in channels:
            channels.append("orion:durable:run:state")
        # gpu_pool.event.v1 is a code-default route. With the durable stream intake on (#3920) the
        # pub/sub channel is REMOVED even when a stale operator .env still lists it: two intakes
        # would only race the same rows. Off: the old guarantee, pub/sub is always subscribed.
        if self.gpu_pool_event_stream_enabled:
            channels = [c for c in channels if c != "orion:gpu_pool:event"]
        elif "orion:gpu_pool:event" not in channels:
            channels.append("orion:gpu_pool:event")
        if "orion:gpu_pool:state" not in channels:
            channels.append("orion:gpu_pool:state")
        # Same guarantee, same reason (physiology.state.v1 is a code-default route; without the
        # channel the physiology_state table stays empty while the producer looks healthy).
        if "orion:physiology:state" not in channels:
            channels.append("orion:physiology:state")
        # Same guarantee, same reason (physiology.want.decision.v1 is a code-default route, Patch C1;
        # without the channel want_ledger stays empty while /physiology/bid looks healthy).
        if "orion:physiology:want:decision" not in channels:
            channels.append("orion:physiology:want:decision")
        # Docker door record mirror + turn steps (safe-sandbox A2). SQL_WRITER_SUBSCRIBE_CHANNELS
        # replaces rather than merges, so force-append for a stale operator .env.
        if "orion:record:docker_call" not in channels:
            channels.append("orion:record:docker_call")
        if "orion:harness:run:step" not in channels:
            channels.append("orion:harness:run:step")
        if "orion:record:host_reach_census" not in channels:
            channels.append("orion:record:host_reach_census")
        if "orion:record:ladder_watch_run" not in channels:
            channels.append("orion:record:ladder_watch_run")
        if "orion:dig:project" not in channels:
            channels.append("orion:dig:project")
        for project_channel in ("orion:dig:project_idea", "orion:dig:project_choice"):
            if project_channel not in channels:
                channels.append(project_channel)
        # Same guarantee, same reason (body car Phase 4: physical_body.* are code-default routes;
        # without the channels the Pi outbox never gets a stored ack and republishes forever).
        # Free roam (2026-12-25): the same guarantee for roam segments (the Pi waits for the ack) and decisions.
        for body_channel in ("orion:physical_body:outcome", "orion:physical_body:state",
                             "orion:physical_body:roam:segment", "orion:body_roam:decision"):
            if body_channel not in channels:
                channels.append(body_channel)
        # Living memory: a stale .env still stores what a reply used, what Orion holds and which marks they voided.
        for living_memory_channel in ("orion:memory:use_reading", "orion:dig:memory_hold", "orion:dig:memory_mark_void"):
            if living_memory_channel not in channels:
                channels.append(living_memory_channel)
        if "orion:dig:want" not in channels:
            channels.append("orion:dig:want")
        if "orion:dig:want:touch" not in channels:
            channels.append("orion:dig:want:touch")
        if "orion:dig:someone" not in channels:
            channels.append("orion:dig:someone")
        # Same guarantee, same reason (llm.call.usage.v1 is a code-default route; without the
        # channel llm_call_usage stays empty while the gateway publishes).
        if "orion:llm:call:usage" not in channels:
            channels.append("orion:llm:call:usage")
        # Same guarantee, same reason (memory.field_goals.proposed.v1 is a code-default route,
        # #3924; without the channel field_goal_episode stays empty while the attention
        # runtime keeps proposing goals).
        if "orion:memory:goals:proposed" not in channels:
            channels.append("orion:memory:goals:proposed")
        # Thought-path batches (mind atlas Patch 1, PR #4942). The env list
        # replaces this default, so a stale operator .env still subscribes.
        if "orion:bus:tract" not in channels:
            channels.append("orion:bus:tract")
        # Mind atlas windows, 5-minute contacts, and path enrichment (Patch 2,
        # PR #4942). The env list replaces this default, so a stale .env still subscribes.
        if "orion:mind_atlas:batch" not in channels:
            channels.append("orion:mind_atlas:batch")
        # Same guarantee, same reason (claude.tool.call.v1 is a code-default route; without the channel
        # claude_tool_call_log stays empty while the broker publishes and Hub's audit reads nothing).
        if "orion:claude:tool:audit" not in channels:
            channels.append("orion:claude:tool:audit")
        # Same guarantee, same reason (transport_baseline.hourly.v1 is a
        # code-default route; SQL_WRITER_SUBSCRIBE_CHANNELS replaces).
        if "orion:equilibrium:transport_baseline:hourly" not in channels:
            channels.append("orion:equilibrium:transport_baseline:hourly")
        # Same guarantee, same reason (self_signal.hour.v1 /
        # self_signal.outcome_association.v1 are code-default routes).
        for self_signal_channel in (
            "orion:equilibrium:self_signal:hour",
            "orion:equilibrium:self_signal:outcome_association",
        ):
            if self_signal_channel not in channels:
                channels.append(self_signal_channel)
        # Same guarantee, same reason: walkway camera routes are code
        # defaults with no feature toggle.
        for walkway_channel in ("orion:vision:crops:sql-write", "orion:vision:unresolved:sql-write"):
            if walkway_channel not in channels:
                channels.append(walkway_channel)
        return channels

    @property
    def spark_legacy_mode_normalized(self) -> str:
        mode = (self.spark_legacy_mode or "accept").strip().lower()
        if mode not in {"accept", "warn", "drop"}:
            logger.warning("Invalid SPARK_LEGACY_MODE=%s; defaulting to accept", self.spark_legacy_mode)
            return "accept"
        return mode


    # bus_fallback_log backlog watcher (app/fallback_watch.py).
    #
    # Nothing watched the fallback log until 2026-08-14, which is how two
    # separate routing failures each ran for hours looking healthy. On by
    # default: a monitor that ships disabled is a monitor that is off in
    # production, and the whole failure mode here is silence being mistaken
    # for health.
    sql_writer_fallback_watch_enabled: bool = Field(
        True, alias="SQL_WRITER_FALLBACK_WATCH_ENABLED"
    )
    sql_writer_fallback_watch_interval_sec: int = Field(
        300, alias="SQL_WRITER_FALLBACK_WATCH_INTERVAL_SEC"
    )
    # Trailing window the count is taken over. 24h rather than something short:
    # the observed failures dribbled a handful of events per hour for hours, and
    # a 15-minute window would never have accumulated enough to cross a
    # threshold before someone noticed by hand anyway.
    sql_writer_fallback_watch_window_sec: int = Field(
        86400, alias="SQL_WRITER_FALLBACK_WATCH_WINDOW_SEC"
    )
    # Alerts fire at each multiple of this: 5, 10, 15, ...
    sql_writer_fallback_watch_threshold_step: int = Field(
        5, alias="SQL_WRITER_FALLBACK_WATCH_THRESHOLD_STEP"
    )

    # Storage-write organ (app/write_health.py): the writer counts its own write
    # outcomes per table family and publishes one grammar trace per window
    # (sql_writer.storage:) for substrate-runtime's storage_write reducer.
    # Off in code; on in .env_example.
    sql_writer_write_health_enabled: bool = Field(
        False, alias="SQL_WRITER_WRITE_HEALTH_ENABLED"
    )
    sql_writer_write_health_window_sec: float = Field(
        60.0, alias="SQL_WRITER_WRITE_HEALTH_WINDOW_SEC"
    )

    # Notify service, used only by the watcher above. This service already
    # PERSISTS notify records (models/notify_models.py) but had never SENT one,
    # so these keys are new here.
    notify_service_url: str = Field("", alias="NOTIFY_SERVICE_URL")
    notify_api_token: str = Field("", alias="NOTIFY_API_TOKEN")

    # DB
    # Ensure default matches prod environment (Postgres), not SQLite.
    postgres_uri: str = Field("postgresql://orion_sql_writer:@orion-athena-sql-db:5432/conjourney", alias="POSTGRES_URI")
    database_url: str = Field("postgresql://orion_sql_writer:@orion-athena-sql-db:5432/conjourney", alias="DATABASE_URL")

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

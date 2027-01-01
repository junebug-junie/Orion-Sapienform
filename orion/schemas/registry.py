from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Type

from pydantic import BaseModel


@dataclass(frozen=True)
class SchemaRegistration:
    model: Type[BaseModel]
    kind: str

from orion.core.bus.bus_schemas import (
    ChatRequestPayload,
    ChatResultPayload,
    RecallRequestPayload,
    RecallResultPayload,
)
from orion.core.contracts.memory_cards import MemoryCardV1
from orion.core.contracts.substrate_read import (
    SubstrateReadQueryV1,
    SubstrateReadReplyV1,
)
from orion.core.contracts.recall import (
    RecallAdapterDiagnosticsV1,
    RecallDebugV1,
    RecallDecisionV1,
    RecallQueryV1,
    RecallReplyV1,
    RecallSourceGatingV1,
    RecallVectorPolicyPathV1,
    RecallVectorPolicyV1,
)
from orion.core.verbs.models import VerbEffectV1, VerbRequestV1, VerbResultV1
from orion.schemas.actions.daily import DailyPulseV1
from orion.schemas.affectgpt import (
    AffectGptAssessRequestPayload,
    AffectGptAssessResultPayload,
    JuniperMultimodalAffectV1,
)
from orion.schemas.actions.mesh_ops import (
    DiskHealthDeviceV1,
    DiskHealthSnapshotV1,
    DockerPruneResultV1,
    DockerPruneSnapshotV1,
    MeshNodeStatusV1,
    MeshOpsRoundResultV1,
    MeshStatusSnapshotV1,
    OpsMeshRoundJournalEntryV1,
    RepoPullRequestDigestItemV1,
    RepoRecentChangesDigestV1,
)
from orion.journaler.schemas import JournalEntryDraftV1, JournalEntryIndexV1, JournalEntryWriteV1, JournalTriggerV1
from orion.schemas.self_concept_history import SelfConceptHistoryV1
from orion.schemas.self_sense import SelfSenseEvalV1
from orion.schemas.chat_stance_belief import ChatStanceBeliefLogV1
from orion.schemas.collapse_mirror import CollapseMirrorEntryV2, CollapseMirrorStoredV1
from orion.schemas.collapse_mirror_chat_reply import CollapseMirrorChatReplyRequestV1
from orion.schemas.cortex.contracts import (
    AgentTraceStepV1,
    AgentTraceSummaryV1,
    AgentTraceToolStatV1,
    CortexClientRequest,
    CortexClientResult,
    CortexChatRequest,
    CortexChatResult,
    RecallDirective,
    AutoRouteDecisionV1,
    AutoDepthDecisionV1,
)
from orion.schemas.cortex.exec import CortexExecRequestPayload, CortexExecResultPayload
from orion.schemas.pre_turn_appraisal import (
    PreTurnAppraisalRequestV1,
    TurnAppraisalBundleV1,
    TurnAppraisalParadigmSliceV1,
    TurnWindowMessageV1,
)
from orion.schemas.cortex.schemas import PlanExecutionRequest, PlanExecutionResult
from orion.schemas.listener import ListenerV1
from orion.schemas.mind.artifact import MindRunArtifactV1
from orion.schemas.biometrics_projection import (
    ActiveNodePressureProjectionV1,
    NodeBiometricsProjectionV1,
)
from orion.schemas.execution_projection import (
    ExecutionRunStateV1,
    ExecutionTrajectoryProjectionV1,
)
from orion.schemas.grammar import ActV1, GrammarEventV1
from orion.schemas.system_one_appraisal import SystemOneAppraisalFrameV1
from orion.schemas.stance_context_prepare import (
    STANCE_CONTEXT_PREPARE_REQUEST_KIND,
    STANCE_CONTEXT_PREPARE_RESULT_KIND,
    StanceContextPrepareRequestV1,
    StanceContextPrepareResultV1,
)
from orion.schemas.graph_write_intent import GraphWriteIntentV1
from orion.schemas.memory_consolidation import (
    ChatHistorySparkMetaPatchV1,
    MemoryConsolidationWindowV1,
    MemoryGraphSuggestDraftRecordV1,
    MemoryTurnPersistedV1,
)
from orion.schemas.memory_crystallization import ActiveMemoryPacketV1, MemoryCrystallizationV1
from orion.schemas.memory_episode import MEMORY_EPISODE_CLOSED_KIND, MemoryEpisodeClosedV1
from orion.schemas.situation_state import SITUATION_STATE_KIND, SituationStateV1
from orion.schemas.drive_reading import DriveReadingV1
from orion.schemas.presence import (
    PrimePresenceEventV1,
    PrimePresenceSwitchV1,
    PrimePresenceV1,
    TemporalSurpriseV1,
)
from orion.schemas.prime_look import CameraAnswerV1, PrimeLookAskV1, PrimeLookResultV1
from orion.schemas.agenda import (
    AgendaAnswerV1,
    AgendaDirectionV1,
    AgendaFindingsPageV1,
    AgendaFindingV1,
    AgendaItemV1,
    AgendaRefusalV1,
    AgendaSplitV1,
    AgendaSupportV1,
    AgendaThreadV1,
    AgendaWorkV1,
    CommissionedLookReportV1,
    CommissionedLookV1,
    ExplorationFindingStoredV1,
    PrimeAgendaChangedV1,
    PrimeAgendaV1,
)
from orion.schemas.exploration import (ExplorationFindingV1, ExplorationPickAnswerV1, ExplorationPickRequestV1, ExplorationWorkV1,
                                       LinkCandidateV1, WorkChainV1)
from orion.schemas.exploration_commission import (CommissionReceiptV1, CommissionReportsV1, CommissionReportV1, CommissionRequestV1, EvidencePageV1,
                                                  ExplorationCommissionBriefV1, InvestigationAnswerV1, InvestigationEndV1, InvestigationOpenV1,
                                                  InvestigationPageV1, InvestigationStepV1, ReviewAnswerV1)
from orion.schemas.scout import ScoutLookV1, ScoutRegionBaselineV1
from orion.schemas.regulation import REGULATION_STATE_KIND, RegulationStateV1
from orion.schemas.feeling import (
    FEELING_FRAME_KIND,
    FEELING_TRANSITION_KIND,
    FeelingFrameV1,
    FeelingTransitionV1,
)
from orion.schemas.expecting import (
    ExpectationMenuItemV1,
    MindExpectationResultV1,
    MindExpectationV1,
    UnderstandingMissAnswerV1,
)
from orion.schemas.mind_answer import MIND_ANSWER_KIND, MindAnswerV1
from orion.schemas.understanding import (
    UNDERSTANDING_MISS_KIND,
    UNDERSTANDING_VERSION_KIND,
    UnderstandingMissV1,
    UnderstandingRunBriefV1,
    UnderstandingVersionV1,
)
from orion.schemas.rest_mode import RestModeStateV1
from orion.schemas.self_monitor import (
    FACULTY_RECORD_KIND,
    SELF_MONITOR_STATE_KIND,
    SETTLED_BET_KIND,
    FacultyRecordV1,
    SelfMonitorStateV1,
    SelfTrackRecordCueV1,
    SettledBetV1,
)
from orion.schemas.physiology import PHYSIOLOGY_STATE_KIND, PhysiologyStateV1
from orion.schemas.physiology_want import WANT_DECISION_KIND, WANT_KIND, WantDecisionV1, WantV1
from orion.schemas.docker_door import (
    DOCKER_DOOR_CALL_KIND,
    DOOR_FAULT_KIND,
    HOST_REACH_CENSUS_KIND,
    DockerDoorCallV1,
    DoorFaultV1,
    HostReachCensusV1,
)
from orion.schemas.ladder_watch import LADDER_WATCH_RUN_KIND, LadderWatchRunV1
from orion.schemas.rhythm import RHYTHM_CLOCK_MEASURE_KIND, RhythmClockMeasureV1
from orion.schemas.orion_project import ORION_PROJECT_KIND, OrionProjectV1
from orion.schemas.orion_project_shelf import (
    ORION_PROJECT_CHOICE_KIND,
    ORION_PROJECT_IDEA_KIND,
    OrionProjectChoiceV1,
    OrionProjectIdeaV1,
)
from orion.schemas.living_memory import (
    MEMORY_HOLD_KIND,
    MEMORY_MARK_VOID_KIND,
    MEMORY_USE_KIND,
    MemoryHoldV1,
    MemoryMarkVoidV1,
    MemoryUseReadingV1,
)
from orion.schemas.orion_pursuit import (
    OrionPursuitMomentV1,
    OrionPursuitStepV1,
    OrionPursuitTurnV1,
    OrionPursuitV1,
    PursuitActRequestV1,
    PursuitAnswerV1,
    PursuitListV1,
    PursuitStepRequestV1,
    PursuitTrailReadV1,
    PursuitTurnBriefV1,
    PursuitTrailV1,
    PursuitTurnEndV1,
)
from orion.schemas.orion_someone import ORION_SOMEONE_KIND, OrionSomeoneEventV1
from orion.schemas.orion_with_you import (
    ORION_WITH_YOU_EVENT_KIND,
    ORION_WITH_YOU_KIND,
    OrionWithYouEventV1,
    OrionWithYouV1,
    WithYouDecisionV1,
    WithYouOpenV1,
    WithYouReplyV1,
)
from orion.schemas.orion_want import (
    ORION_WANT_KIND,
    ORION_WANT_TOUCH_MARK_KIND,
    OrionWantEventV1,
    OrionWantTouchMarkV1,
)
from orion.schemas.physiology_run_cap import RUN_CAP_OVERRIDE_KIND, RunCapOverrideV1
from orion.schemas.llm_call_usage import LLM_CALL_USAGE_KIND, LlmCallUsageV1
from orion.schemas.physiology_report import PHYSIOLOGY_REPORT_KIND, PhysiologyReportV1
from orion.schemas.curiosity_replica import (
    FOCUS_REFUSAL_REQUEST_KIND as CURIOSITY_REPLICA_FOCUS_REFUSAL_REQUEST_KIND,
    FOCUS_REFUSAL_RESULT_KIND as CURIOSITY_REPLICA_FOCUS_REFUSAL_RESULT_KIND,
    PLAN_REQUEST_KIND as CURIOSITY_REPLICA_PLAN_REQUEST_KIND,
    PLAN_RESULT_KIND as CURIOSITY_REPLICA_PLAN_RESULT_KIND,
    REPLIES_VIEW_KIND as CURIOSITY_REPLICA_REPLIES_VIEW_KIND,
    CuriosityFocusRefusalRequestV1,
    CuriosityFocusRefusalResultV1,
    CuriosityOfferPlanAnswerV1,
    CuriosityOfferPlanRequestV1,
    CuriosityOfferPlanResultV1,
    CuriosityReplicaRepliesViewV1,
)
from orion.physiology.prime_charge import PrimeChargeRefusalV1
from orion.prime.state import PrimeConcernsViewV1, PrimeStretchViewV1
from orion.schemas.personality import (
    PERSONALITY_CHOICE_KIND,
    ChoiceOptionV1,
    ChoiceStyleV1,
    DispositionV1,
    PersonalityChoiceV1,
    PersonalityCueV1,
    PersonalityFrameV1,
    PERSONALITY_NAMING_KIND,
    DispositionNamingPacketV1,
    DispositionNamingV1,
    NamingEvidenceV1,
    NamingNeighborV1,
    NamingPriorVerdictV1,
)
from orion.schemas.vision_sighting import IDENTITY_SIGHTING_KIND, IdentitySightingV1
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.self_experiments import (
    SelfExperimentCreateRequestV1,
    SelfExperimentCreateResponseV1,
    SelfExperimentListResponseV1,
    SelfExperimentRecordV1,
    SelfExperimentSpecV1,
)
from orion.schemas.affective_state import JuniperAffectiveStateV1
from orion.schemas.doc_semantic_drift import DocSemanticDriftV1
from orion.schemas.dev_economics import DevEconomicsLedgerV1
from orion.schemas.claude_limit import ClaudeLimitObservationV1
from orion.schemas.power import PowerIntentSettledV1, PowerIntentV1
from orion.schemas.codebase_delta import CodebaseDeltaV1
from orion.schemas.organ_emission import OrganEmissionV1
from orion.schemas.reduction_receipt import ProjectionUpdateV1, ReductionReceiptV1
from orion.schemas.state_delta import StateDeltaV1
from orion.schemas.substrate_telemetry import SubstrateTierOutcomesPayloadV1
from orion.schemas.transport_projection import TransportBusProjectionV1, TransportBusStateV1
from orion.schemas.storage_write_projection import (
    StorageWriteFamilyStateV1,
    StorageWriteProjectionV1,
    StorageWriteWindowCountV1,
)
from orion.schemas.llm_inference_projection import (
    LlmInferenceNodeStateV1,
    LlmInferenceProjectionV1,
    LlmInferenceRoleStateV1,
    LlmInferenceWindowCountV1,
)
from orion.schemas.vision_organ_projection import (
    VisionOrganProjectionV1,
    VisionOrganStreamStateV1,
    VisionOrganWindowCountV1,
)
from orion.schemas.agents.bound_capability import (
    BoundCapabilityExecutionFailureV1,
    BoundCapabilityExecutionRequestV1,
    BoundCapabilityExecutionResultV1,
    CapabilityRecoveryDecisionV1,
    CapabilityRecoveryReasonV1,
)
from orion.schemas.platform import CoreEventV1, GenericPayloadV1, SystemErrorV1
from orion.schemas.chat_history import ChatHistoryMessageV1, ChatHistoryTurnV1  # includes memory policy fields
from orion.schemas.chat_response_feedback import ChatResponseFeedbackV1
from orion.schemas.metacognitive_trace import MetacognitiveTraceV1
from orion.schemas.chat_gpt_log import (
    ChatGptConversationV1,
    ChatGptDerivedExampleV1,
    ChatGptImportRunV1,
    ChatGptLogTurnV1,
    ChatGptMessageV1,
)
from orion.schemas.chat_response_feedback import ChatResponseFeedbackV1
from orion.schemas.social_chat import (
    SocialConceptEvidenceV1,
    SocialGroundingStateV1,
    SocialRedactionScoreV1,
    SocialRoomTurnStoredV1,
    SocialRoomTurnV1,
    TownContinuityReadV1,
    TownContinuityTurnV1,
)
from orion.schemas.claude_tools import (
    ClaudeToolBindingV1,
    ClaudeToolCallV1,
    ClaudeToolRequestV1,
    ClaudeToolResultV1,
    PrimeConsentAnswerV1,
    PrimeConsentPastAnswerV1,
    PrimeConsentRequestV1,
)
from orion.schemas.room_claude import (
    ExternalRoomResponderV1,
    RoomClaudeRequestV1,
    RoomClaudeUtteranceV1,
    RoomTranscriptEntryV1,
)
from orion.schemas.social_bridge import (
    CallSyneRoomMessageV1,
    ExternalRoomMessageV1,
    ExternalRoomParticipantV1,
    ExternalRoomPostRequestV1,
    ExternalRoomPostResultV1,
    ExternalRoomTurnSkippedV1,
)
from orion.schemas.social_calibration import SocialCalibrationSignalV1, SocialPeerCalibrationV1, SocialTrustBoundaryV1
from orion.schemas.social_context import SocialContextCandidateV1, SocialContextSelectionDecisionV1, SocialContextWindowV1
from orion.schemas.social_inspection import (
    SocialInspectionDecisionTraceV1,
    SocialInspectionSectionV1,
    SocialInspectionSnapshotV1,
)
from orion.schemas.social_freshness import SocialDecaySignalV1, SocialMemoryFreshnessV1, SocialRegroundingDecisionV1
from orion.schemas.social_deliberation import (
    SocialBridgeSummaryV1,
    SocialClarifyingQuestionV1,
    SocialDeliberationDecisionV1,
)
from orion.schemas.social_floor import (
    SocialClosureSignalV1,
    SocialFloorDecisionV1,
    SocialTurnHandoffV1,
)
from orion.schemas.social_claim import (
    SocialClaimAttributionV1,
    SocialClaimRevisionV1,
    SocialClaimStanceV1,
    SocialClaimV1,
    SocialConsensusStateV1,
    SocialDivergenceSignalV1,
)
from orion.schemas.social_memory import (
    SocialParticipantContinuityV1,
    SocialRelationalMemoryUpdateV1,
    SocialRoomContinuityV1,
    SocialStanceSnapshotV1,
)
from orion.schemas.social_epistemic import SocialEpistemicDecisionV1, SocialEpistemicSignalV1
from orion.schemas.social_repair import SocialRepairDecisionV1, SocialRepairSignalV1
from orion.schemas.social_artifact import SocialArtifactProposalV1, SocialArtifactRevisionV1, SocialArtifactConfirmationV1
from orion.schemas.social_autonomy import SocialOpenThreadV1, SocialTurnPolicyDecisionV1
from orion.schemas.social_style import SocialPeerStyleHintV1, SocialRoomRitualSummaryV1, SocialStyleAdaptationSnapshotV1
from orion.schemas.social_skills import SocialSkillRequestV1, SocialSkillResultV1, SocialSkillSelectionV1
from orion.schemas.social_thread import SocialHandoffSignalV1, SocialThreadRoutingDecisionV1, SocialThreadStateV1
from orion.schemas.social_scenario import (
    SocialScenarioEvaluationResultV1,
    SocialScenarioExpectationV1,
    SocialScenarioFixtureV1,
)
from orion.schemas.social_gif import (
    SocialGifIntentV1,
    SocialGifInterpretationV1,
    SocialGifObservedSignalV1,
    SocialGifPolicyDecisionV1,
    SocialGifProxyContextV1,
    SocialGifUsageStateV1,
)
from orion.schemas.social_shakedown import SocialShakedownFixV1, SocialShakedownIssueV1
from orion.schemas.vector.schemas import (
    EmbeddingGenerateV1,
    EmbeddingResultV1,
    VectorDocumentUpsertV1,
    VectorUpsertV1,
    VectorWriteRequest,
)
from orion.core.schemas.concept_induction import ConceptProfile, ConceptProfileDelta
from orion.core.schemas.reasoning import (
    ClaimV1,
    ConceptV1,
    RelationV1,
    ContradictionV1,
    MentorProposalV1,
    PromotionDecisionV1,
    VerbEvaluationV1,
    SparkStateSnapshotV1 as ReasoningSparkStateSnapshotV1,
    ReasoningArtifactBaseV1,
    ReasoningProvenanceV1,
    ReasoningEdgeV1,
)
from orion.core.schemas.mentor import (
    MentorConstraintsV1,
    MentorContextSliceV1,
    MentorGatewayResultV1,
    MentorProposalItemV1,
    MentorRequestV1,
    MentorResponseV1,
)
from orion.core.schemas.spark_canonical import SparkSourceSnapshotV1
from orion.core.schemas.reasoning_io import (
    ReasoningWriteContextV1,
    ReasoningWriteRequestV1,
    ReasoningWriteResultV1,
)
from orion.core.schemas.reasoning_policy import (
    ContradictionFindingV1,
    EntityLifecycleEvaluationRequestV1,
    EntityLifecycleEvaluationResultV1,
    PromotionEvaluationItemV1,
    PromotionEvaluationRequestV1,
    PromotionEvaluationResultV1,
)
from orion.core.schemas.reasoning_summary import (
    ReasoningAutonomySummaryV1,
    ReasoningClaimDigestV1,
    ReasoningConceptDigestV1,
    ReasoningSparkSummaryV1,
    ReasoningSummaryDebugV1,
    ReasoningSummaryRequestV1,
    ReasoningSummaryV1,
)
from orion.core.schemas.endogenous import (
    EndogenousTriggerRequestV1,
    EndogenousTriggerSignalV1,
    EndogenousTriggerDecisionV1,
    EndogenousTriggerDebugV1,
    EndogenousWorkflowActionV1,
    EndogenousWorkflowPlanV1,
    EndogenousWorkflowExecutionResultV1,
    EndogenousHistoryEntryV1,
)
from orion.core.schemas.endogenous_runtime import (
    EndogenousRuntimeAuditV1,
    EndogenousRuntimeConsumptionItemV1,
    EndogenousRuntimeExecutionRecordV1,
    EndogenousRuntimeQueryV1,
    EndogenousRuntimeResultV1,
    EndogenousRuntimeSignalDigestV1,
)
from orion.core.schemas.endogenous_eval import (
    EndogenousCalibrationProfileV1,
    EndogenousCalibrationRecommendationV1,
    EndogenousEvaluationRequestV1,
    EndogenousEvaluationResultV1,
    EndogenousMetricSummaryV1,
    PromotionCalibrationSummaryV1,
    ReasoningSummaryCalibrationSummaryV1,
)
from orion.core.schemas.calibration_adoption import (
    CalibrationAdoptionRequestV1,
    CalibrationAdoptionResultV1,
    CalibrationProfileAuditV1,
    CalibrationProfileResolutionV1,
    CalibrationProfileV1,
    CalibrationRollbackRequestV1,
    CalibrationRollbackResultV1,
    CalibrationRolloutScopeV1,
)
from orion.core.schemas.cognitive_substrate import (
    NodeRefV1,
    EdgeRefV1,
    SubjectRefV1,
    EvidenceRefV1,
    SubstrateActivationV1,
    SubstrateTemporalWindowV1,
    SubstrateProvenanceV1,
    SubstrateSignalBundleV1,
    BaseSubstrateNodeV1,
    EntityNodeV1,
    ConceptNodeV1,
    EventNodeV1,
    EvidenceNodeV1,
    ContradictionNodeV1,
    TensionNodeV1,
    DriveNodeV1,
    GoalNodeV1,
    StateSnapshotNodeV1,
    HypothesisNodeV1,
    OntologyBranchNodeV1,
    AssertionNodeV1,
    SubstrateEdgeV1,
    SubstrateGraphRecordV1,
)
from orion.core.schemas.frontier_expansion import (
    FrontierContextRefsV1,
    FrontierGraphRegionRefV1,
    FrontierDeltaItemV1,
    FrontierExpansionRequestV1,
    FrontierExpansionResponseV1,
    FrontierGraphDeltaBundleV1,
    FrontierSourceProvenanceV1,
)
from orion.core.schemas.frontier_landing import (
    FrontierLandingRequestV1,
    FrontierDeltaLandingDecisionV1,
    FrontierLandingResultV1,
)
from orion.core.schemas.frontier_curiosity import (
    FrontierInvocationSignalV1,
    FrontierInvocationDecisionV1,
    FrontierInvocationPlanV1,
    FrontierInvocationRunResultV1,
)
from orion.core.schemas.substrate_consolidation import (
    GraphConsolidationRequestV1,
    GraphConsolidationDecisionV1,
    GraphConsolidationResultV1,
    GraphReviewCycleRecordV1,
    GraphStateDeltaDigestV1,
)
from orion.core.schemas.substrate_review_queue import (
    GraphReviewCyclePolicyV1,
    GraphReviewCycleBudgetV1,
    GraphReviewQueueItemV1,
    GraphReviewScheduleDecisionV1,
    GraphReviewQueueSnapshotV1,
)
from orion.core.schemas.substrate_review_runtime import (
    GraphReviewRuntimeRequestV1,
    GraphReviewRuntimeResultV1,
)
from orion.core.schemas.substrate_review_telemetry import (
    GraphReviewTelemetryRecordV1,
    GraphReviewTelemetryQueryV1,
    GraphReviewTelemetrySummaryV1,
    GraphReviewCalibrationRequestV1,
    GraphReviewCalibrationRecommendationV1,
)
from orion.core.schemas.substrate_policy_adoption import (
    SubstratePolicyAdoptionRequestV1,
    SubstratePolicyAdoptionResultV1,
    SubstratePolicyAuditEventV1,
    SubstratePolicyComparisonV1,
    SubstratePolicyInspectionV1,
    SubstratePolicyOverridesV1,
    SubstratePolicyProfileV1,
    SubstratePolicyResolutionV1,
    SubstratePolicyRollbackRequestV1,
    SubstratePolicyRollbackResultV1,
    SubstratePolicyRolloutScopeV1,
)
from orion.core.schemas.substrate_policy_comparison import (
    SubstratePolicyComparisonRequestV1,
    SubstratePolicyEffectivenessReportV1,
    SubstratePolicyMetricDeltaV1,
)
from orion.core.schemas.drives import (
    AutonomyGoalPlannedV1,
    DriveAuditV1,
    DriveStateV1,
    GoalProposalV1,
    IdentitySnapshotV1,
    TensionEventV1,
    TurnDossierV1,
)
from orion.autonomy.models import ActionOutcomeEmitV1
from orion.schemas.telemetry.biometrics import (
    BiometricsPayload,
    BiometricsSampleV1,
    BiometricsSummaryV1,
    BiometricsInductionV1,
    BiometricsClusterV1,
)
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
from orion.schemas.dream_carry import (
    DreamCarryBriefV1,
    DreamCarryHopV1,
    DreamCarryStepRequestV1,
    DreamCarryStepResultV1,
)
from orion.schemas.telemetry.dream import (
    DreamInternalTriggerV1,
    DreamSleepDigestV1,
    DreamRequest,
    DreamResultV1,
    DreamTriggerPayload,
)
from orion.schemas.rdf import RdfBuildRequest, RdfWriteRequest, RdfWriteResult
from orion.schemas.spark_concept_graph import SparkConceptProfileGraphMaterializationV1
from orion.schemas.self_study_analysis import (
    AnalysisFindingV1,
    AnalysisMetricV1,
    SelfStudyAnalysisResultV1,
)
from orion.schemas.self_study import (
    SelfWritebackStatusV1,
)
from orion.schemas.telemetry.inner_state import InnerFeatureV1, InnerStateFeaturesV1
from orion.schemas.telemetry.mood_arc import MoodArcCorpusRowV1, MoodArcEncoderManifestV1
from orion.schemas.telemetry.phi_encoder import PhiEncoderManifestV1
from orion.schemas.telemetry.reasoning import ReasoningActivityV1, ReasoningCallV1
from orion.schemas.telemetry.spark import SparkStateSnapshotV1, SparkTelemetryPayload
from orion.schemas.telemetry.spark_ack import SparkStateSnapshotAckV1
from orion.schemas.telemetry.spark_candidate import SparkCandidateV1
from orion.schemas.telemetry.spark_signal import SparkSignalV1
from orion.signals.models import OrionSignalV1
from orion.schemas.telemetry.system_health import (
    ContainerRestartsV1,
    EquilibriumSnapshotV1,
    EquilibriumServiceTransitionV1,
    SystemHealthV1,
    BusConsumerReadinessV1,
    ServiceLivenessV1,
)
from orion.schemas.telemetry.rpc_health import RpcChannelLatencyV1, RpcHealthSnapshotV1
from orion.schemas.telemetry.cognition_trace import CognitionTracePayload
from orion.schemas.telemetry.metacognition import MetacognitionTickV1
from orion.schemas.telemetry.metacog_trigger import MetacogTriggerV1
from orion.schemas.telemetry.transport_baseline_hourly import TransportBaselineHourlyV1
from orion.schemas.telemetry.meta_tags import MetaTagsPayload, MetaTagsRequestV1, MetaTagsResultV1
from orion.schemas.metacog_patches import MetacogDraftTextPatchV1
from orion.schemas.metacog_entry import MetacogEntryV1, MetacogRepairPressure
from orion.schemas.repair_pressure_appraisal import RepairPressureAppraisalV1
from orion.schemas.state.contracts import StateGetLatestRequest, StateLatestReply
from orion.schemas.world_model import (
    WorldModelFeatureGroupV1,
    WorldModelPredictionPayload,
    WorldModelTaskRequestPayload,
    WorldModelTrajectoryStepV1,
)
from orion.schemas.ask import OrionAskAnsweredV1, OrionAskV1
from orion.schemas.person_model import (
    EntityMergeLogEntryV1,
    PersonLinkageDecisionV1,
    PersonMentionV1,
    PersonRefV1,
)
from orion.schemas.vision import (
    VisionArtifactPayload,
    VisionSceneInventoryV1,
    StreetEventV1,
    RoomArrivalEventV1,
    RoomArrivalLookRequestV1,
    NamedSceneEntitiesV1,
    VisionCropV1,
    VisionCropObservationV1,
    PerceptExpectationV1,
    VisionUnresolvedV1,
    VisionSavedPicturesDeleteV1,
    VisionSavedPicturesDeleteResultV1,
    VisionPictureFilesDeleteV1,
    VisionPictureFilesDeleteResultV1,
    VisionCouncilRequestPayload,
    VisionCouncilResultPayload,
    VisionEdgeActivityPayload,
    VisionEdgeArtifact,
    VisionEdgeError,
    VisionEdgeHealth,
    VisionEventBundleItem,
    VisionEventCandidateV1,
    VisionEventPayload,
    VisionFramePointerPayload,
    RetinaCameraSwitchRequestPayload,
    RetinaCameraSwitchResultPayload,
    RetinaClipCaptureRequestPayload,
    RetinaClipCaptureResultPayload,
    VisionGrammarProjectionCandidateV1,
    VisionMemoryDeltaCandidateV1,
    VisionSalientObservationV1,
    VisionSceneEntityV1,
    VisionSceneInterpretationV1,
    VisionSceneRelationV1,
    VisionScribeAckPayload,
    VisionScribeRequestPayload,
    VisionScribeResultPayload,
    VisionTaskRelevanceV1,
    VisionTaskRequestPayload,
    VisionTaskResultPayload,
    VisionUncertaintyV1,
    VisionWindowPayload,
    VisionWindowRequestPayload,
    VisionWindowResultPayload,
)
from orion.schemas.tts import (
    TTSRequestPayload,
    TTSResultPayload,
    STTRequestPayload,
    STTResultPayload,
)
from orion.schemas.notify import (
    ChatAttentionAck,
    ChatAttentionRequest,
    ChatAttentionState,
    ChatMessageNotification,
    ChatMessageReceipt,
    ChatMessageState,
    DeliveryAttempt,
    HubNotificationEvent,
    NotificationAccepted,
    NotificationRecord,
    NotificationReceiptEvent,
    NotificationRequest,
    NotificationPreference,
    NotificationPreferencesUpdate,
    PreferenceResolutionRequest,
    PreferenceResolutionResponse,
    RecipientProfile,
    RecipientProfileUpdate,
)
from orion.schemas.cockpit_sighting import CockpitHopV1
from orion.schemas.harness_finalize import (
    FinalizeReflectionV1,
    GrammarReceiptV1,
    HarnessDraftMoleculeV1,
    HarnessPostTurnClosureV1,
    HarnessRepairOverlayV1,
    HarnessRunCancelV1,
    HarnessRunDraftPreviewV1,
    HarnessRunInterjectResultV1,
    HarnessRunInterjectV1,
    HarnessRunRequestV1,
    HarnessRunStepV1,
    HarnessRunV1,
    HarnessTurnOutcomeMoleculeV1,
    HarnessVerdictMoleculeV1,
    SubstrateFinalizeAppraisalV1,
)
from orion.schemas.compaction import MemoryCompactionDeltaV1
from orion.schemas.dream_cycle import DreamCycleV1, DreamPressureObservationV1
from orion.schemas.reverie import (
    CompactionRequestV1,
    ResonanceAlertV1,
    ReverieChainV1,
    ReverieQuestionV1,
    ReverieSeedV1,
    ReverieRefractoryEntry,
    SpontaneousThoughtV1,
)
from orion.schemas.reverie_visual import (
    ReverieVisualArtifactV1, ReverieVisualChainV1, VisualActivityV1,
    ReverieVisualContextV1, VisualContextSelectionV1, VisualProductionReceiptV1,
    VisualBaselineEligibilityV1, VisualRunRequestV1, VisualExecutionReceiptV1,
)
from orion.schemas.thought import (
    CoalitionSnapshotV1,
    CorePageV1,
    GroundingCapsuleV1,
    LivedFullAnswerV1,
    LivedGistV1,
    HubAssociationBundleV1,
    StanceHarnessSliceV1,
    TurnSelfPredictionV1,
    TurnSelfPredictionV2,
    StanceReactRequestV1,
    ThoughtDecisionRecordV1,
    ThoughtEventV1,
)
from orion.schemas.attention_frame import (
    AttentionBroadcastProjectionV1,
    AttentionFrameV1,
    AttentionSignalV1,
    PredictionErrorMagnitudeV1,
    SalienceFeaturesV1,
    VoluntaryOverrideV1,
)
from orion.schemas.attention_self_model import AttentionSelfModelV1
from orion.schemas.attention_candidate import AttentionCandidateV1
from orion.schemas.attention_schema import AttentionSchemaV1
# Additive expectation and run-completion fields retain these registrations;
# deploy peer consumers before Hub producers (docs/peer-ask-episodes.md).
from orion.schemas.curiosity_peer import HelpRequestV1, PeerBriefConsumedV1, PeerBriefV1
from orion.schemas.curiosity_supervisor import READING_KIND, HopReadingV1
from orion.schemas.curiosity_urgent import URGENT_REQUEST_KIND, CuriosityUrgentRequestV1
from orion.schemas.curiosity_self_inquiry_request import SELF_INQUIRY_REQUEST_KIND, CuriositySelfInquiryRequestV1
from orion.schemas.pr_review_claim_request import PR_REVIEW_CLAIM_REQUEST_KIND, PrReviewClaimRequestV1
from orion.schemas.hardware_watch import (
    HARDWARE_WATCH_INCIDENT_KIND,
    HARDWARE_WATCH_REFLEX_SHED_KIND,
    HardwareWatchIncidentV1,
    HardwareWatchReflexShedV1,
)
from orion.schemas.prediction import (
    PREDICTION_FORECAST_KIND,
    PREDICTION_SURPRISE_KIND,
    PREDICTION_TURN_SURPRISE_KIND,
    PREDICTION_JOINT_SURPRISE_KIND,
    PREDICTION_STREET_RHYTHM_SURPRISE_KIND,
    PredictionForecastV1,
    PredictionSurpriseV1,
    PredictionTurnSurpriseV1,
    PredictionJointSurpriseV1,
    PredictionStreetRhythmSurpriseV1,
)
from orion.schemas.compactor_digest_run import CompactorDigestResultV1, CompactorDigestRunBriefV1
from orion.schemas.durable_run import (
    CuriosityTurnRequestV1,
    CuriosityTurnResultV1,
    DurableRunRequestV1,
    DurableRunStateV1,
    DurableRunReceiptV1,
)
from orion.schemas.resource_admission import ResourceEventV1
from orion.schemas.gpu_pool import (
    GpuActuateResultV1,
    GpuActuateV1,
    GpuLeaseReplyV1,
    GpuLeaseRequestV1,
    GpuPoolControlReplyV1,
    GpuPoolControlV1,
    GpuPoolShedReasonRequestV1,
    GpuPoolShedResultV1,
    GpuPoolEventV1,
    GpuPoolStateRequestV1,
    GpuPoolStateV1,
    LlmWorkerAnnounceV1,
)
from orion.schemas.attention_salience import (
    AttentionLoopOutcomeV1,
    AttentionSalienceTraceV1,
)
from orion.schemas.chat_stance import ChatStanceBrief
from orion.schemas.situation import (
    AffectContextV1,
    AgendaContextV1,
    CabinetContextV1,
    CameraSenseV1,
    ConversationPhaseContextV1,
    CuriosityPriorContextV1,
    CuriosityPriorSummaryV1,
    EnvironmentContextV1,
    FaceNameToldV1,
    PerceptionContextV1,
    PlaceContextV1,
    PresenceCompanionV1,
    PresenceContextV1,
    RequestorContextV1,
    ReverieContextV1,
    ReverieSnippetV1,
    SituationAffordanceV1,
    SituationBriefV1,
    SituationDiagnosticsV1,
    SituationPolicyV1,
    SituationPromptFragmentV1,
    SurfaceContextV1,
    TimeContextV1,
    WeatherAlertV1,
    WeatherCurrentV1,
    WeatherForecastWindowV1,
    WeatherPracticalFlagsV1,
)
from orion.schemas.field_attention_frame import FieldAttentionFrameV1, FieldAttentionTargetV1
from orion.schemas.field_goal import FieldGoalProvenanceV1
from orion.schemas.field_dominance_run import FieldDominanceRunV1
from orion.schemas.working_context import ExperienceEdgeV1, WorkingContextV1
from orion.schemas.temporal_self import (
    ArcAttentionSummaryV1,
    ArcBindingV1,
    ArcBodySummaryV1,
    ArcCitesV1,
    ArcSummaryV1,
    ArcUseResultV1,
    DayCitationCheckV1,
    ExpectationRefV1,
    ExperienceCitesV1,
    TemporalCatchupV1,
    ExperienceUseRateV1,
    ExperienceUseResultV1,
    ExperienceUseRowV1,
    HungerJuniperV1,
    HungerSurpriseV1,
    HungerUseDropV1,
    HungerUseDropWeekV1,
    OpenThreadV1,
    OrganUseV1,
    TemporalHungerInputsV1,
    TemporalNowItemV1,
    TemporalNowV1,
    TemporalSelfArcV1,
    TemporalSelfDayBlockV1,
    TemporalSelfDayV1,
    TemporalSelfEventV1,
    TemporalSelfFrameV1,
    TemporalSelfStanceCueV1,
    TemporalSelfStateV1,
)
from orion.schemas.field_state import FieldEdgeV1, FieldStateV1
from orion.schemas.sky_dossier import SkyDossierV1, SkyFactV1, SkyHopV1, SkyRowV1, SkyStatusV1
from orion.schemas.self_reading import SelfReadingsBlockV1, SelfReadingV1
from orion.schemas.self_signal_outcome import SelfSignalHourV1, SelfSignalOutcomeAssociationV1
from orion.schemas.causal_geometry import (
    CausalGeometryDivergenceEntryV1,
    CausalGeometryEdgeV1,
    CausalGeometryEdgeV2,
    CausalGeometrySnapshotV1,
    CausalGeometrySnapshotV2,
    StructureFeatureV1,
    WholeBodyStructureV1,
)
from orion.schemas.bus_traffic import (
    BusTractBatchV1,
    BusTractStepV1,
    BusTractV1,
    BusTrafficHopV1,
    BusTrafficPublishV1,
    BusTrafficRollupV1,
)
from orion.schemas.mind_atlas import (
    MindAtlasBatchV1,
    MindAtlasConceptV1,
    MindAtlasContactBatchV1,
    MindAtlasContactV1,
    MindAtlasTractEnrichmentBatchV1,
    MindAtlasTractEnrichmentV1,
    MindAtlasWindowV1,
)
from orion.schemas.heartbeat_seat_rollup import HeartbeatSeatRollupV1
from orion.schemas.brain_frame import (
    BrainEdgeSampleV1,
    BrainNodeSampleV1,
    BrainRegionV1,
    BrainSpotlightV1,
    SubstrateBrainFrameV1,
)
from orion.schemas.evidence_index import (
    EvidenceQueryResultItemV1,
    EvidenceQueryV1,
    EvidenceUnitV1,
    MarkdownSpecIngestV1,
    ParsedDocumentBlockV1,
    ParsedDocumentIngestV1,
    ParsedDocumentSectionV1,
)
from orion.schemas.graph_compression import (
    CompressionRegionV1,
    CompressionStalenessMarkV1,
    GraphCompressionRegionMaterializedV1,
)
from orion.schemas.topic_foundry import (
    TopicFoundryDriftAlertV1,
    TopicFoundryEnrichCompleteV1,
    TopicFoundryRunCompleteV1,
)
from orion.schemas.workflow_execution import (
    WorkflowDispatchRequestV1,
    WorkflowExecutionPolicyV1,
    WorkflowScheduleAnalyticsV1,
    WorkflowScheduleEventRecordV1,
    WorkflowScheduleManageRequestV1,
    WorkflowScheduleManageResponseV1,
    WorkflowScheduleRecordV1,
    WorkflowScheduleRunRecordV1,
    WorkflowScheduleSpecV1,
)
from orion.schemas.reading_turn import ReadingTurnRequestV1, ReadingTurnResultV1
from orion.schemas.journal_compose_run import JournalComposeRunBriefV1
from orion.schemas.harness_step_run import HarnessEchoSmokeBriefV1
from orion.schemas.consult_turn_run import ConsultOrionTurnBriefV1
from orion.schemas.session_roundup_run import SessionRoundupBriefV1
from orion.schemas.orion_pr_fix_run import OrionPrFixBriefV1
from orion.schemas.carried import CarriedBundleV1
from orion.schemas.chat_turn_run import ChatOrionTurnBriefV1
from orion.schemas.prime_gate import (
    PrimeGateAnswerV1, PrimeGateCuriosityV1, PrimeGateNoticeV1, PrimeGateQuestionV1, PrimeGateRequestV1, PrimeGateResultV1, PrimeGateRunNowAskV1,
    PrimeGateTodayV1, PrimeGateWordsV1,
)
from orion.schemas.intention import (
    IntentionCarryBriefV1, IntentionDeliverResultV1, IntentionDeliverV1, IntentionOrderResultV1, IntentionOrderV1,
    IntentionSourceV1,
)
from orion.schemas.pr_field_note_run import PrFieldNoteBriefV1
from orion.schemas.pr_review_brief_run import PrReviewBriefRunBriefV1
from orion.schemas.look_back_run import LookBackRunBriefV1
from orion.schemas.reminiscence_run import ReminiscenceRunBriefV1
from orion.schemas.dream_day import DreamDayAnswerV1, DreamDayBriefV1, DreamDayV1
from orion.schemas.integration_measure import IntegrationMeasureRunBriefV1, IntegrationMeasureV1
from orion.schemas.emergence import (
    EMERGENCE_INVITATION_KIND,
    EMERGENCE_PROJECTOR_RUN_KIND,
    EMERGENCE_SIGHTING_KIND,
    EMERGENCE_UNLOCK_KIND,
    EMERGENCE_UNLOCK_SNAPSHOT_KIND,
    EmergenceInvitationV1,
    EmergenceProjectorRunV1,
    EmergenceSightingV1,
    EmergenceUnlockSnapshotV1,
    EmergenceUnlockV1,
)
from orion.schemas.reverie_visual_run import ReverieVisualStepRequestV1, ReverieVisualStepResultV1
from orion.schemas.orion_day import (
    MissedLetterV1, OrionDayLetterOrderResultV1, OrionDayLetterOrderV1, OrionDayLetterStatusV1,
    OrionDayLetterV1, OrionDayLlmViewV1, OrionDayMaterialV1, OrionDayRunBriefV1, OrganRoundupV1,
)
from orion.schemas.reading import (
    ReadingRequestedV1, ReadingToolBindingV1, ReadingToolRequestV1, ReadingToolResultV1, ReadingLifecycleV1
)
from orion.schemas.introspect import (
    CuriosityArguments, DaydreamPicturesArguments, DreamsArguments, IntrospectItemV1, OrionDayArguments, IntrospectRequestV1, IntrospectResultV1, IntrospectToolBindingV1,
    NodeHistoryArguments, PowerAttributionArguments, QueueCuriosityFocusArguments, ReadingResultArguments,
    RecordCorrectionArguments, WithdrawSelfAnswerArguments,
)
from orion.schemas.reading_resonance import (
    ReadingResonanceRunBriefV1, ReadingResonanceResultV1,
    ReadingResonanceCheckV1,
    ReadingResonanceJudgmentV1,
    ResonanceCandidateV1,
    ResonancePacketV1,
)
from orion.schemas.world_pulse_read import (
    WorldPulseReadClaimReceiptV1,
    WorldPulseReadConceptCandidateV1,
    WorldPulseReadHandoffV1,
    WorldPulseReadPriorCandidateV1,
    WorldPulseReadPriorTestV1,
    WorldPulseReadRelationshipClaimV1,
    WorldPulseReadSeedV1,
    WorldPulseReadStage2ResultV1,
)
from orion.schemas.world_pulse import (
    ArticleClusterV1,
    ArticleRecordV1,
    ClaimRecordV1,
    DailyWorldPulseItemV1,
    DailyWorldPulseV1,
    EntityRecordV1,
    EventRecordV1,
    GraphDeltaPlanV1,
    HubWorldPulseMessageV1,
    SituationChangeV1,
    SituationEvidenceV1,
    SituationObservationV1,
    SituationPriorUpdateCandidateV1,
    SourceRegistryV1,
    SourceTrustAssessmentV1,
    TopicRecordV1,
    TopicSituationBriefV1,
    WorldContextCapsuleV1,
    WorldLearningDeltaV1,
    WorldPulseRunResultV1,
    WorldPulseRunV1,
    WorldPulseSourceV1,
    WorthReadingItemV1,
    WorthWatchingItemV1,
)
from orion.schemas.embodiment import (
    EmbodimentIntentV1,
    EmbodimentOutcomeV1,
    OrionTownPersonaV1,
    WorldPerceptionV1,
)
from orion.schemas.physical_body import (
    PhysicalBodyActionRequestV1,
    PhysicalBodyCommandV1,
    PhysicalBodyControlOwnerV1,
    PhysicalBodyOrionSessionV1,
    PhysicalBodyOutcomeV1,
    PhysicalBodyStateV1,
    PhysicalBodyStoredV1,
)
from orion.schemas.physical_body_roam import (
    BodyPlaceReplyV1,
    BodyPlaceRequestV1,
    BodyRoamDecisionV1,
    PhysicalBodyOperatorReplyV1,
    PhysicalBodyOperatorRequestV1,
    PhysicalBodyRoamRequestV1,
    PhysicalBodyRoamSegmentV1,
    PhysicalBodyRoamStatusV1,
)

from orion.schemas.town_sim import (
    TownSimEventRequestV1,
    TownSimEventResultV1,
    TownSimPredictionScoreV1,
    TownSimSceneResolvedV1,
    TownSimStoredV1,
)
_REGISTRY: Dict[str, Type[BaseModel]] = {
    "GenericPayloadV1": GenericPayloadV1,
    "CoreEventV1": CoreEventV1,
    "SystemErrorV1": SystemErrorV1,
    "VerbRequestV1": VerbRequestV1,
    "VerbResultV1": VerbResultV1,
    "VerbEffectV1": VerbEffectV1,
    "ChatRequestPayload": ChatRequestPayload,
    "ChatResultPayload": ChatResultPayload,
    "RecallRequestPayload": RecallRequestPayload,
    "RecallResultPayload": RecallResultPayload,
    "RecallDecisionV1": RecallDecisionV1,
    "RecallReplyV1": RecallReplyV1,
    "RecallQueryV1": RecallQueryV1,
    # SubstrateReadService (2026-08-12, design doc
    # 2026-08-12-substrate-action-perception-design.md option B(2)): lets a
    # verb ask the substrate about the real host it runs on. Registered as a
    # pair -- an unregistered event shape must never be published
    # (CLAUDE.md section 6).
    "SubstrateReadQueryV1": SubstrateReadQueryV1,
    "SubstrateReadReplyV1": SubstrateReadReplyV1,
    "RecallDebugV1": RecallDebugV1,
    "RecallVectorPolicyV1": RecallVectorPolicyV1,
    "RecallVectorPolicyPathV1": RecallVectorPolicyPathV1,
    "RecallSourceGatingV1": RecallSourceGatingV1,
    "RecallAdapterDiagnosticsV1": RecallAdapterDiagnosticsV1,
    "MindRunArtifactV1": MindRunArtifactV1,
    "SubstrateTierOutcomesPayloadV1": SubstrateTierOutcomesPayloadV1,
    "GrammarEventV1": GrammarEventV1,
    "ActV1": ActV1,
    "SystemOneAppraisalFrameV1": SystemOneAppraisalFrameV1,
    "StanceContextPrepareRequestV1": StanceContextPrepareRequestV1,
    "StanceContextPrepareResultV1": StanceContextPrepareResultV1,
    "OrganEmissionV1": OrganEmissionV1,
    "ReductionReceiptV1": ReductionReceiptV1,
    "StateDeltaV1": StateDeltaV1,
    "ProjectionUpdateV1": ProjectionUpdateV1,
    "NodeBiometricsProjectionV1": NodeBiometricsProjectionV1,
    "ActiveNodePressureProjectionV1": ActiveNodePressureProjectionV1,
    "ExecutionRunStateV1": ExecutionRunStateV1,
    "ExecutionTrajectoryProjectionV1": ExecutionTrajectoryProjectionV1,
    "TransportBusStateV1": TransportBusStateV1,
    "TransportBusProjectionV1": TransportBusProjectionV1,
    "LlmInferenceNodeStateV1": LlmInferenceNodeStateV1,
    "LlmInferenceProjectionV1": LlmInferenceProjectionV1,
    "StorageWriteFamilyStateV1": StorageWriteFamilyStateV1,
    "StorageWriteWindowCountV1": StorageWriteWindowCountV1,
    "StorageWriteProjectionV1": StorageWriteProjectionV1,
    "VisionOrganProjectionV1": VisionOrganProjectionV1,
    "VisionOrganStreamStateV1": VisionOrganStreamStateV1,
    "VisionOrganWindowCountV1": VisionOrganWindowCountV1,
    "LlmInferenceRoleStateV1": LlmInferenceRoleStateV1,
    "LlmInferenceWindowCountV1": LlmInferenceWindowCountV1,
    "CodebaseDeltaV1": CodebaseDeltaV1,
    "JuniperAffectiveStateV1": JuniperAffectiveStateV1,
    "DocSemanticDriftV1": DocSemanticDriftV1,
    "DevEconomicsLedgerV1": DevEconomicsLedgerV1,
    "ClaudeLimitObservationV1": ClaudeLimitObservationV1,
    "PowerIntentV1": PowerIntentV1,
    "PowerIntentSettledV1": PowerIntentSettledV1,
    "CortexClientRequest": CortexClientRequest,
    "CortexClientResult": CortexClientResult,
    "AgentTraceToolStatV1": AgentTraceToolStatV1,
    "AgentTraceStepV1": AgentTraceStepV1,
    "AgentTraceSummaryV1": AgentTraceSummaryV1,
    "CortexExecRequestPayload": CortexExecRequestPayload,
    "CortexExecResultPayload": CortexExecResultPayload,
    "CarriedBundleV1": CarriedBundleV1,
    "PreTurnAppraisalRequestV1": PreTurnAppraisalRequestV1,
    "TurnAppraisalBundleV1": TurnAppraisalBundleV1,
    "TurnAppraisalParadigmSliceV1": TurnAppraisalParadigmSliceV1,
    "TurnWindowMessageV1": TurnWindowMessageV1,
    "PlanExecutionRequest": PlanExecutionRequest,
    "PlanExecutionResult": PlanExecutionResult,
    "CollapseMirrorEntryV2": CollapseMirrorEntryV2,  # change_type dict coercion support
    "CollapseMirrorStoredV1": CollapseMirrorStoredV1,
    "CollapseMirrorChatReplyRequestV1": CollapseMirrorChatReplyRequestV1,
    "CognitionTracePayload": CognitionTracePayload,
    "MetacognitionTickV1": MetacognitionTickV1,
    "MetacognitiveTraceV1": MetacognitiveTraceV1,
    "MetacogTriggerV1": MetacogTriggerV1,
    "TransportBaselineHourlyV1": TransportBaselineHourlyV1,
    "SelfSignalHourV1": SelfSignalHourV1,
    "SelfSignalOutcomeAssociationV1": SelfSignalOutcomeAssociationV1,
    "MetacogDraftTextPatchV1": MetacogDraftTextPatchV1,
    "MetacogEntryV1": MetacogEntryV1,
    "RepairPressureAppraisalV1": RepairPressureAppraisalV1,
    "MetacogRepairPressure": MetacogRepairPressure,
    "InnerStateFeaturesV1": InnerStateFeaturesV1,
    "InnerFeatureV1": InnerFeatureV1,
    "MoodArcCorpusRowV1": MoodArcCorpusRowV1,
    "MoodArcEncoderManifestV1": MoodArcEncoderManifestV1,
    "PhiEncoderManifestV1": PhiEncoderManifestV1,
    "ReasoningCallV1": ReasoningCallV1,
    "ReasoningActivityV1": ReasoningActivityV1,
    "SparkCandidateV1": SparkCandidateV1,
    "SparkSignalV1": SparkSignalV1,
    "SparkStateSnapshotAckV1": SparkStateSnapshotAckV1,
    "SparkStateSnapshotV1": SparkStateSnapshotV1,
    "SparkTelemetryPayload": SparkTelemetryPayload,
    "SystemHealthV1": SystemHealthV1,
    "ContainerRestartsV1": ContainerRestartsV1,
    "RpcHealthSnapshotV1": RpcHealthSnapshotV1,
    "RpcChannelLatencyV1": RpcChannelLatencyV1,
    "BusConsumerReadinessV1": BusConsumerReadinessV1,
    "ServiceLivenessV1": ServiceLivenessV1,
    "EquilibriumSnapshotV1": EquilibriumSnapshotV1,
    "EquilibriumServiceTransitionV1": EquilibriumServiceTransitionV1,
    "RdfWriteRequest": RdfWriteRequest,
    "RdfWriteResult": RdfWriteResult,
    "RdfBuildRequest": RdfBuildRequest,
    "SparkConceptProfileGraphMaterializationV1": SparkConceptProfileGraphMaterializationV1,
    "SelfWritebackStatusV1": SelfWritebackStatusV1,
    "AnalysisMetricV1": AnalysisMetricV1,
    "AnalysisFindingV1": AnalysisFindingV1,
    "SelfStudyAnalysisResultV1": SelfStudyAnalysisResultV1,
    "VisionFramePointerPayload": VisionFramePointerPayload,
    "AffectGptAssessRequestPayload": AffectGptAssessRequestPayload,
    "AffectGptAssessResultPayload": AffectGptAssessResultPayload,
    "JuniperMultimodalAffectV1": JuniperMultimodalAffectV1,
    "RetinaCameraSwitchRequestPayload": RetinaCameraSwitchRequestPayload,
    "RetinaCameraSwitchResultPayload": RetinaCameraSwitchResultPayload,
    "RetinaClipCaptureRequestPayload": RetinaClipCaptureRequestPayload,
    "RetinaClipCaptureResultPayload": RetinaClipCaptureResultPayload,
    "VisionTaskRequestPayload": VisionTaskRequestPayload,
    "VisionTaskResultPayload": VisionTaskResultPayload,
    "VisionArtifactPayload": VisionArtifactPayload,
    "VisionEdgeArtifact": VisionEdgeArtifact,
    "VisionEdgeActivityPayload": VisionEdgeActivityPayload,
    "VisionSceneInventoryV1": VisionSceneInventoryV1,
    "StreetEventV1": StreetEventV1,
    "RoomArrivalEventV1": RoomArrivalEventV1,
    "RoomArrivalLookRequestV1": RoomArrivalLookRequestV1,
    "NamedSceneEntitiesV1": NamedSceneEntitiesV1,
    "VisionCropV1": VisionCropV1,
    "VisionCropObservationV1": VisionCropObservationV1,
    "PerceptExpectationV1": PerceptExpectationV1,
    "VisionUnresolvedV1": VisionUnresolvedV1,
    "VisionSavedPicturesDeleteV1": VisionSavedPicturesDeleteV1,
    "VisionSavedPicturesDeleteResultV1": VisionSavedPicturesDeleteResultV1,
    "VisionPictureFilesDeleteV1": VisionPictureFilesDeleteV1,
    "VisionPictureFilesDeleteResultV1": VisionPictureFilesDeleteResultV1,
    "OrionAskV1": OrionAskV1,
    "PersonRefV1": PersonRefV1,
    "PersonMentionV1": PersonMentionV1,
    "PersonLinkageDecisionV1": PersonLinkageDecisionV1,
    "EntityMergeLogEntryV1": EntityMergeLogEntryV1,
    "OrionAskAnsweredV1": OrionAskAnsweredV1,
    "VisionEdgeHealth": VisionEdgeHealth,
    "VisionEdgeError": VisionEdgeError,
    "VisionEventPayload": VisionEventPayload,
    "VisionEventBundleItem": VisionEventBundleItem,
    "VisionSceneEntityV1": VisionSceneEntityV1,
    "VisionSceneRelationV1": VisionSceneRelationV1,
    "VisionSalientObservationV1": VisionSalientObservationV1,
    "VisionUncertaintyV1": VisionUncertaintyV1,
    "VisionTaskRelevanceV1": VisionTaskRelevanceV1,
    "VisionMemoryDeltaCandidateV1": VisionMemoryDeltaCandidateV1,
    "VisionEventCandidateV1": VisionEventCandidateV1,
    "VisionGrammarProjectionCandidateV1": VisionGrammarProjectionCandidateV1,
    "VisionSceneInterpretationV1": VisionSceneInterpretationV1,
    "VisionWindowPayload": VisionWindowPayload,
    "VisionWindowRequestPayload": VisionWindowRequestPayload,
    "VisionWindowResultPayload": VisionWindowResultPayload,
    "VisionCouncilRequestPayload": VisionCouncilRequestPayload,
    "VisionCouncilResultPayload": VisionCouncilResultPayload,
    "VisionScribeAckPayload": VisionScribeAckPayload,
    "VisionScribeRequestPayload": VisionScribeRequestPayload,
    "VisionScribeResultPayload": VisionScribeResultPayload,
    "WorldModelFeatureGroupV1": WorldModelFeatureGroupV1,
    "WorldModelTrajectoryStepV1": WorldModelTrajectoryStepV1,
    "WorldModelTaskRequestPayload": WorldModelTaskRequestPayload,
    "WorldModelPredictionPayload": WorldModelPredictionPayload,
    "CortexChatRequest": CortexChatRequest,
    "CortexChatResult": CortexChatResult,
    "RecallDirective": RecallDirective,
    "AutoRouteDecisionV1": AutoRouteDecisionV1,
    "AutoDepthDecisionV1": AutoDepthDecisionV1,
    "AttentionFrameV1": AttentionFrameV1,
    "AttentionSignalV1": AttentionSignalV1,
    "SalienceFeaturesV1": SalienceFeaturesV1,
    "PredictionErrorMagnitudeV1": PredictionErrorMagnitudeV1,
    "AttentionCandidateV1": AttentionCandidateV1,
    "AttentionBroadcastProjectionV1": AttentionBroadcastProjectionV1,
    "VoluntaryOverrideV1": VoluntaryOverrideV1,
    "AttentionSelfModelV1": AttentionSelfModelV1,
    "AttentionSchemaV1": AttentionSchemaV1,
    "DurableRunRequestV1": DurableRunRequestV1,
    "JournalComposeRunBriefV1": JournalComposeRunBriefV1,
    "HarnessEchoSmokeBriefV1": HarnessEchoSmokeBriefV1,
    "ConsultOrionTurnBriefV1": ConsultOrionTurnBriefV1,
    # Session threads (orion/schemas/session_roundup_run.py): the hourly round-up run's brief (nested in
    # DurableRunRequestV1; Hub's round-up loop is the only producer).
    "SessionRoundupBriefV1": SessionRoundupBriefV1,
    # Orion PR self-fix (orion/schemas/orion_pr_fix_run.py): fresh single-PR fix turn brief for an
    # Orion-authored PR (nested in DurableRunRequestV1; Hub's round-up loop is the only producer).
    "OrionPrFixBriefV1": OrionPrFixBriefV1,
    # Durable chat turns (orion/schemas/chat_turn_run.py): one Juniper chat turn brief (nested in
    # DurableRunRequestV1; Hub submits through cortex-orch behind HUB_CHAT_DURABLE_ENABLED).
    "ChatOrionTurnBriefV1": ChatOrionTurnBriefV1,
    # Intentions Prime takes on (orion/schemas/intention.py): the carry run's brief (nested in DurableRunRequestV1),
    # Prime's order and delivery calls to Hub and Hub's answers (HTTP, not bus kinds), and an adapter's output.
    "IntentionCarryBriefV1": IntentionCarryBriefV1,
    "IntentionOrderV1": IntentionOrderV1,
    "IntentionOrderResultV1": IntentionOrderResultV1,
    "IntentionDeliverV1": IntentionDeliverV1,
    "IntentionDeliverResultV1": IntentionDeliverResultV1,
    "IntentionSourceV1": IntentionSourceV1,
    # The gate between Prime and Hub (orion/schemas/prime_gate.py). HTTP only, no bus kind, so they live here alone.
    "PrimeGateAnswerV1": PrimeGateAnswerV1,
    "PrimeGateCuriosityV1": PrimeGateCuriosityV1,
    "PrimeGateNoticeV1": PrimeGateNoticeV1,
    "PrimeGateQuestionV1": PrimeGateQuestionV1,
    "PrimeGateRequestV1": PrimeGateRequestV1,
    "PrimeGateResultV1": PrimeGateResultV1,
    "PrimeGateRunNowAskV1": PrimeGateRunNowAskV1,
    "PrimeGateTodayV1": PrimeGateTodayV1,
    "PrimeGateWordsV1": PrimeGateWordsV1,
    "PrFieldNoteBriefV1": PrFieldNoteBriefV1,
    # Code-review body-change briefs (orion/schemas/pr_review_brief_run.py): the run brief nested in
    # DurableRunRequestV1. Hub submits it; durable-runs writes the dig line.
    "PrReviewBriefRunBriefV1": PrReviewBriefRunBriefV1,
    "ReminiscenceRunBriefV1": ReminiscenceRunBriefV1,
    "LookBackRunBriefV1": LookBackRunBriefV1,
    "DreamDayBriefV1": DreamDayBriefV1,
    "DreamDayAnswerV1": DreamDayAnswerV1,
    "DreamDayV1": DreamDayV1,
    # The weekly integration measure (issue #3296): the run brief nested in DurableRunRequestV1, and its row.
    "IntegrationMeasureRunBriefV1": IntegrationMeasureRunBriefV1,
    "IntegrationMeasureV1": IntegrationMeasureV1,
    # Emergence graph backbone Swings 1–2 (2026-12-28): Postgres receipts + locked door; no bus channel.
    "EmergenceSightingV1": EmergenceSightingV1,
    "EmergenceProjectorRunV1": EmergenceProjectorRunV1,
    "EmergenceUnlockV1": EmergenceUnlockV1,
    "EmergenceUnlockSnapshotV1": EmergenceUnlockSnapshotV1,
    "EmergenceInvitationV1": EmergenceInvitationV1,
    "DurableRunReceiptV1": DurableRunReceiptV1,
    "CompactorDigestRunBriefV1": CompactorDigestRunBriefV1,
    "CompactorDigestResultV1": CompactorDigestResultV1,
    "ResourceEventV1": ResourceEventV1,
    "GpuLeaseRequestV1": GpuLeaseRequestV1,
    "GpuLeaseReplyV1": GpuLeaseReplyV1,
    "GpuPoolEventV1": GpuPoolEventV1,
    "GpuPoolStateV1": GpuPoolStateV1,
    "GpuPoolStateRequestV1": GpuPoolStateRequestV1,
    "GpuPoolControlV1": GpuPoolControlV1,
    "GpuPoolControlReplyV1": GpuPoolControlReplyV1,
    "GpuPoolShedReasonRequestV1": GpuPoolShedReasonRequestV1,
    "GpuPoolShedResultV1": GpuPoolShedResultV1,
    "GpuActuateV1": GpuActuateV1,
    "GpuActuateResultV1": GpuActuateResultV1,
    "LlmWorkerAnnounceV1": LlmWorkerAnnounceV1,
    "DurableRunStateV1": DurableRunStateV1,
    "CuriosityTurnRequestV1": CuriosityTurnRequestV1,
    "ReadingTurnRequestV1": ReadingTurnRequestV1,
    "ReadingTurnResultV1": ReadingTurnResultV1,
    "ReverieVisualStepRequestV1": ReverieVisualStepRequestV1,
    "ReverieVisualStepResultV1": ReverieVisualStepResultV1,
    # Orion's Day letter (orion/schemas/orion_day.py): nested payloads of
    # DurableRunRequestV1 (brief) and the orion_day_letter row, not bus kinds.
    "OrionDayRunBriefV1": OrionDayRunBriefV1,
    "OrionDayMaterialV1": OrionDayMaterialV1,
    "OrganRoundupV1": OrganRoundupV1,
    "OrionDayLlmViewV1": OrionDayLlmViewV1,
    "OrionDayLetterV1": OrionDayLetterV1,
    # Living Prime Part 3: Prime's order to Hub and Hub's answers (HTTP, not bus kinds).
    "MissedLetterV1": MissedLetterV1,
    "OrionDayLetterOrderV1": OrionDayLetterOrderV1,
    "OrionDayLetterOrderResultV1": OrionDayLetterOrderResultV1,
    "OrionDayLetterStatusV1": OrionDayLetterStatusV1,
    "CuriosityTurnResultV1": CuriosityTurnResultV1,
    "CuriosityUrgentRequestV1": CuriosityUrgentRequestV1,
    "CuriositySelfInquiryRequestV1": CuriositySelfInquiryRequestV1,
    "PrReviewClaimRequestV1": PrReviewClaimRequestV1,
    "HardwareWatchIncidentV1": HardwareWatchIncidentV1,
    "HardwareWatchReflexShedV1": HardwareWatchReflexShedV1,
    "PredictionForecastV1": PredictionForecastV1,
    "PredictionSurpriseV1": PredictionSurpriseV1,
    "PredictionTurnSurpriseV1": PredictionTurnSurpriseV1,
    "PredictionJointSurpriseV1": PredictionJointSurpriseV1,
    "PredictionStreetRhythmSurpriseV1": PredictionStreetRhythmSurpriseV1,
    "HelpRequestV1": HelpRequestV1,
    "PeerBriefV1": PeerBriefV1,
    "PeerBriefConsumedV1": PeerBriefConsumedV1,
    "HopReadingV1": HopReadingV1,
    "AttentionSalienceTraceV1": AttentionSalienceTraceV1,
    "AttentionLoopOutcomeV1": AttentionLoopOutcomeV1,
    "ChatStanceBrief": ChatStanceBrief,
    "RequestorContextV1": RequestorContextV1,
    "PresenceCompanionV1": PresenceCompanionV1,
    "PresenceContextV1": PresenceContextV1,
    "TimeContextV1": TimeContextV1,
    "ConversationPhaseContextV1": ConversationPhaseContextV1,
    "PlaceContextV1": PlaceContextV1,
    "WeatherCurrentV1": WeatherCurrentV1,
    "WeatherForecastWindowV1": WeatherForecastWindowV1,
    "WeatherAlertV1": WeatherAlertV1,
    "WeatherPracticalFlagsV1": WeatherPracticalFlagsV1,
    "EnvironmentContextV1": EnvironmentContextV1,
    "AgendaContextV1": AgendaContextV1,
    "CabinetContextV1": CabinetContextV1,
    "CameraSenseV1": CameraSenseV1,
    "SurfaceContextV1": SurfaceContextV1,
    "SituationAffordanceV1": SituationAffordanceV1,
    "SituationPolicyV1": SituationPolicyV1,
    "SituationDiagnosticsV1": SituationDiagnosticsV1,
    "FaceNameToldV1": FaceNameToldV1,
    "PerceptionContextV1": PerceptionContextV1,
    "AffectContextV1": AffectContextV1,
    "CuriosityPriorSummaryV1": CuriosityPriorSummaryV1,
    "CuriosityPriorContextV1": CuriosityPriorContextV1,
    "ReverieSnippetV1": ReverieSnippetV1,
    "ReverieContextV1": ReverieContextV1,
    "SituationBriefV1": SituationBriefV1,
    "SituationPromptFragmentV1": SituationPromptFragmentV1,
    "ChatHistoryMessageV1": ChatHistoryMessageV1,  # includes memory policy + client_meta fields
    "ChatHistoryTurnV1": ChatHistoryTurnV1,  # includes memory policy + client_meta fields
    "ChatResponseFeedbackV1": ChatResponseFeedbackV1,
    "ChatGptLogTurnV1": ChatGptLogTurnV1,
    "ChatGptMessageV1": ChatGptMessageV1,
    "ChatResponseFeedbackV1": ChatResponseFeedbackV1,
    "SocialConceptEvidenceV1": SocialConceptEvidenceV1,
    "SocialGroundingStateV1": SocialGroundingStateV1,
    "SocialRedactionScoreV1": SocialRedactionScoreV1,
    "SocialRoomTurnV1": SocialRoomTurnV1,
    "SocialRoomTurnStoredV1": SocialRoomTurnStoredV1,
    "TownContinuityTurnV1": TownContinuityTurnV1,
    "TownContinuityReadV1": TownContinuityReadV1,
    "RoomClaudeRequestV1": RoomClaudeRequestV1,
    "RoomClaudeUtteranceV1": RoomClaudeUtteranceV1,
    "RoomTranscriptEntryV1": RoomTranscriptEntryV1,
    # Claude's read-only tools in Hub chat, gated by Orion's consent (2026-11-13, Patch 1b of
    # docs/superpowers/specs/2026-11-12-claude-hub-tools-orion-consent-design.md).
    "ClaudeToolBindingV1": ClaudeToolBindingV1,
    "ClaudeToolRequestV1": ClaudeToolRequestV1,
    "ClaudeToolResultV1": ClaudeToolResultV1,
    "ClaudeToolCallV1": ClaudeToolCallV1,
    "PrimeConsentRequestV1": PrimeConsentRequestV1,
    "PrimeConsentAnswerV1": PrimeConsentAnswerV1,
    "PrimeConsentPastAnswerV1": PrimeConsentPastAnswerV1,
    "ExternalRoomResponderV1": ExternalRoomResponderV1,
    "SocialBridgeSummaryV1": SocialBridgeSummaryV1,
    "SocialClarifyingQuestionV1": SocialClarifyingQuestionV1,
    "SocialDeliberationDecisionV1": SocialDeliberationDecisionV1,
    "SocialTurnHandoffV1": SocialTurnHandoffV1,
    "SocialClosureSignalV1": SocialClosureSignalV1,
    "SocialFloorDecisionV1": SocialFloorDecisionV1,
    "SocialClaimV1": SocialClaimV1,
    "SocialClaimRevisionV1": SocialClaimRevisionV1,
    "SocialClaimStanceV1": SocialClaimStanceV1,
    "SocialClaimAttributionV1": SocialClaimAttributionV1,
    "SocialConsensusStateV1": SocialConsensusStateV1,
    "SocialDivergenceSignalV1": SocialDivergenceSignalV1,
    "SocialEpistemicSignalV1": SocialEpistemicSignalV1,
    "SocialEpistemicDecisionV1": SocialEpistemicDecisionV1,
    "SocialRepairSignalV1": SocialRepairSignalV1,
    "SocialRepairDecisionV1": SocialRepairDecisionV1,
    "CallSyneRoomMessageV1": CallSyneRoomMessageV1,
    "ExternalRoomParticipantV1": ExternalRoomParticipantV1,
    "ExternalRoomMessageV1": ExternalRoomMessageV1,
    "ExternalRoomPostRequestV1": ExternalRoomPostRequestV1,
    "ExternalRoomPostResultV1": ExternalRoomPostResultV1,
    "ExternalRoomTurnSkippedV1": ExternalRoomTurnSkippedV1,
    "SocialParticipantContinuityV1": SocialParticipantContinuityV1,
    "SocialRoomContinuityV1": SocialRoomContinuityV1,
    "SocialCalibrationSignalV1": SocialCalibrationSignalV1,
    "SocialPeerCalibrationV1": SocialPeerCalibrationV1,
    "SocialTrustBoundaryV1": SocialTrustBoundaryV1,
    "SocialContextCandidateV1": SocialContextCandidateV1,
    "SocialContextSelectionDecisionV1": SocialContextSelectionDecisionV1,
    "SocialContextWindowV1": SocialContextWindowV1,
    "SocialInspectionSnapshotV1": SocialInspectionSnapshotV1,
    "SocialInspectionSectionV1": SocialInspectionSectionV1,
    "SocialInspectionDecisionTraceV1": SocialInspectionDecisionTraceV1,
    "SocialDecaySignalV1": SocialDecaySignalV1,
    "SocialRegroundingDecisionV1": SocialRegroundingDecisionV1,
    "SocialMemoryFreshnessV1": SocialMemoryFreshnessV1,
    "SocialStanceSnapshotV1": SocialStanceSnapshotV1,
    "SocialRelationalMemoryUpdateV1": SocialRelationalMemoryUpdateV1,
    "SocialArtifactProposalV1": SocialArtifactProposalV1,
    "SocialArtifactRevisionV1": SocialArtifactRevisionV1,
    "SocialArtifactConfirmationV1": SocialArtifactConfirmationV1,
    "SocialOpenThreadV1": SocialOpenThreadV1,
    "SocialTurnPolicyDecisionV1": SocialTurnPolicyDecisionV1,
    "SocialPeerStyleHintV1": SocialPeerStyleHintV1,
    "SocialRoomRitualSummaryV1": SocialRoomRitualSummaryV1,
    "SocialStyleAdaptationSnapshotV1": SocialStyleAdaptationSnapshotV1,
    "SocialScenarioFixtureV1": SocialScenarioFixtureV1,
    "SocialScenarioExpectationV1": SocialScenarioExpectationV1,
    "SocialScenarioEvaluationResultV1": SocialScenarioEvaluationResultV1,
    "SocialGifPolicyDecisionV1": SocialGifPolicyDecisionV1,
    "SocialGifIntentV1": SocialGifIntentV1,
    "SocialGifUsageStateV1": SocialGifUsageStateV1,
    "SocialGifObservedSignalV1": SocialGifObservedSignalV1,
    "SocialGifProxyContextV1": SocialGifProxyContextV1,
    "SocialGifInterpretationV1": SocialGifInterpretationV1,
    "SocialShakedownIssueV1": SocialShakedownIssueV1,
    "SocialShakedownFixV1": SocialShakedownFixV1,
    "SocialSkillRequestV1": SocialSkillRequestV1,
    "SocialSkillResultV1": SocialSkillResultV1,
    "SocialSkillSelectionV1": SocialSkillSelectionV1,
    "SocialThreadStateV1": SocialThreadStateV1,
    "SocialThreadRoutingDecisionV1": SocialThreadRoutingDecisionV1,
    "SocialHandoffSignalV1": SocialHandoffSignalV1,
    "VectorWriteRequest": VectorWriteRequest,
    "VectorDocumentUpsertV1": VectorDocumentUpsertV1,
    "VectorUpsertV1": VectorUpsertV1,
    "EmbeddingGenerateV1": EmbeddingGenerateV1,
    "EmbeddingResultV1": EmbeddingResultV1,
    "ConceptProfile": ConceptProfile,
    "ConceptProfileDelta": ConceptProfileDelta,
    "ReasoningArtifactBaseV1": ReasoningArtifactBaseV1,
    "ReasoningProvenanceV1": ReasoningProvenanceV1,
    "ReasoningEdgeV1": ReasoningEdgeV1,
    "ClaimV1": ClaimV1,
    "ConceptV1": ConceptV1,
    "RelationV1": RelationV1,
    "ContradictionV1": ContradictionV1,
    "MentorProposalV1": MentorProposalV1,
    "PromotionDecisionV1": PromotionDecisionV1,
    "VerbEvaluationV1": VerbEvaluationV1,
    "ReasoningSparkStateSnapshotV1": ReasoningSparkStateSnapshotV1,
    "ReasoningWriteContextV1": ReasoningWriteContextV1,
    "ReasoningWriteRequestV1": ReasoningWriteRequestV1,
    "ReasoningWriteResultV1": ReasoningWriteResultV1,
    "ContradictionFindingV1": ContradictionFindingV1,
    "EntityLifecycleEvaluationRequestV1": EntityLifecycleEvaluationRequestV1,
    "EntityLifecycleEvaluationResultV1": EntityLifecycleEvaluationResultV1,
    "PromotionEvaluationItemV1": PromotionEvaluationItemV1,
    "PromotionEvaluationRequestV1": PromotionEvaluationRequestV1,
    "PromotionEvaluationResultV1": PromotionEvaluationResultV1,
    "ReasoningAutonomySummaryV1": ReasoningAutonomySummaryV1,
    "ReasoningClaimDigestV1": ReasoningClaimDigestV1,
    "ReasoningConceptDigestV1": ReasoningConceptDigestV1,
    "ReasoningSparkSummaryV1": ReasoningSparkSummaryV1,
    "ReasoningSummaryDebugV1": ReasoningSummaryDebugV1,
    "ReasoningSummaryRequestV1": ReasoningSummaryRequestV1,
    "ReasoningSummaryV1": ReasoningSummaryV1,
    "EndogenousTriggerRequestV1": EndogenousTriggerRequestV1,
    "EndogenousTriggerSignalV1": EndogenousTriggerSignalV1,
    "EndogenousTriggerDecisionV1": EndogenousTriggerDecisionV1,
    "EndogenousTriggerDebugV1": EndogenousTriggerDebugV1,
    "EndogenousWorkflowActionV1": EndogenousWorkflowActionV1,
    "EndogenousWorkflowPlanV1": EndogenousWorkflowPlanV1,
    "EndogenousWorkflowExecutionResultV1": EndogenousWorkflowExecutionResultV1,
    "EndogenousHistoryEntryV1": EndogenousHistoryEntryV1,
    "EndogenousRuntimeAuditV1": EndogenousRuntimeAuditV1,
    "EndogenousRuntimeConsumptionItemV1": EndogenousRuntimeConsumptionItemV1,
    "EndogenousRuntimeExecutionRecordV1": EndogenousRuntimeExecutionRecordV1,
    "EndogenousRuntimeQueryV1": EndogenousRuntimeQueryV1,
    "EndogenousRuntimeResultV1": EndogenousRuntimeResultV1,
    "EndogenousRuntimeSignalDigestV1": EndogenousRuntimeSignalDigestV1,
    "EndogenousCalibrationProfileV1": EndogenousCalibrationProfileV1,
    "EndogenousCalibrationRecommendationV1": EndogenousCalibrationRecommendationV1,
    "EndogenousEvaluationRequestV1": EndogenousEvaluationRequestV1,
    "EndogenousEvaluationResultV1": EndogenousEvaluationResultV1,
    "EndogenousMetricSummaryV1": EndogenousMetricSummaryV1,
    "PromotionCalibrationSummaryV1": PromotionCalibrationSummaryV1,
    "ReasoningSummaryCalibrationSummaryV1": ReasoningSummaryCalibrationSummaryV1,
    "CalibrationRolloutScopeV1": CalibrationRolloutScopeV1,
    "CalibrationProfileV1": CalibrationProfileV1,
    "CalibrationAdoptionRequestV1": CalibrationAdoptionRequestV1,
    "CalibrationAdoptionResultV1": CalibrationAdoptionResultV1,
    "CalibrationRollbackRequestV1": CalibrationRollbackRequestV1,
    "CalibrationRollbackResultV1": CalibrationRollbackResultV1,
    "CalibrationProfileAuditV1": CalibrationProfileAuditV1,
    "CalibrationProfileResolutionV1": CalibrationProfileResolutionV1,
    "NodeRefV1": NodeRefV1,
    "EdgeRefV1": EdgeRefV1,
    "SubjectRefV1": SubjectRefV1,
    "EvidenceRefV1": EvidenceRefV1,
    "SubstrateActivationV1": SubstrateActivationV1,
    "SubstrateTemporalWindowV1": SubstrateTemporalWindowV1,
    "SubstrateProvenanceV1": SubstrateProvenanceV1,
    "SubstrateSignalBundleV1": SubstrateSignalBundleV1,
    "BaseSubstrateNodeV1": BaseSubstrateNodeV1,
    "EntityNodeV1": EntityNodeV1,
    "ConceptNodeV1": ConceptNodeV1,
    "EventNodeV1": EventNodeV1,
    "EvidenceNodeV1": EvidenceNodeV1,
    "ContradictionNodeV1": ContradictionNodeV1,
    "TensionNodeV1": TensionNodeV1,
    "DriveNodeV1": DriveNodeV1,
    "GoalNodeV1": GoalNodeV1,
    "StateSnapshotNodeV1": StateSnapshotNodeV1,
    "HypothesisNodeV1": HypothesisNodeV1,
    "OntologyBranchNodeV1": OntologyBranchNodeV1,
    "AssertionNodeV1": AssertionNodeV1,
    "SubstrateEdgeV1": SubstrateEdgeV1,
    "SubstrateGraphRecordV1": SubstrateGraphRecordV1,
    "FrontierContextRefsV1": FrontierContextRefsV1,
    "FrontierGraphRegionRefV1": FrontierGraphRegionRefV1,
    "FrontierDeltaItemV1": FrontierDeltaItemV1,
    "FrontierExpansionRequestV1": FrontierExpansionRequestV1,
    "FrontierExpansionResponseV1": FrontierExpansionResponseV1,
    "FrontierGraphDeltaBundleV1": FrontierGraphDeltaBundleV1,
    "FrontierSourceProvenanceV1": FrontierSourceProvenanceV1,
    "FrontierLandingRequestV1": FrontierLandingRequestV1,
    "FrontierDeltaLandingDecisionV1": FrontierDeltaLandingDecisionV1,
    "FrontierLandingResultV1": FrontierLandingResultV1,
    "FrontierInvocationSignalV1": FrontierInvocationSignalV1,
    "FrontierInvocationDecisionV1": FrontierInvocationDecisionV1,
    "FrontierInvocationPlanV1": FrontierInvocationPlanV1,
    "FrontierInvocationRunResultV1": FrontierInvocationRunResultV1,
    "GraphConsolidationRequestV1": GraphConsolidationRequestV1,
    "GraphConsolidationDecisionV1": GraphConsolidationDecisionV1,
    "GraphConsolidationResultV1": GraphConsolidationResultV1,
    "GraphReviewCycleRecordV1": GraphReviewCycleRecordV1,
    "GraphStateDeltaDigestV1": GraphStateDeltaDigestV1,
    "GraphReviewCyclePolicyV1": GraphReviewCyclePolicyV1,
    "GraphReviewCycleBudgetV1": GraphReviewCycleBudgetV1,
    "GraphReviewQueueItemV1": GraphReviewQueueItemV1,
    "GraphReviewScheduleDecisionV1": GraphReviewScheduleDecisionV1,
    "GraphReviewQueueSnapshotV1": GraphReviewQueueSnapshotV1,
    "GraphReviewRuntimeRequestV1": GraphReviewRuntimeRequestV1,
    "GraphReviewRuntimeResultV1": GraphReviewRuntimeResultV1,
    "GraphReviewTelemetryRecordV1": GraphReviewTelemetryRecordV1,
    "GraphReviewTelemetryQueryV1": GraphReviewTelemetryQueryV1,
    "GraphReviewTelemetrySummaryV1": GraphReviewTelemetrySummaryV1,
    "GraphReviewCalibrationRequestV1": GraphReviewCalibrationRequestV1,
    "GraphReviewCalibrationRecommendationV1": GraphReviewCalibrationRecommendationV1,
    "GraphWriteIntentV1": GraphWriteIntentV1,
    "SubstratePolicyRolloutScopeV1": SubstratePolicyRolloutScopeV1,
    "SubstratePolicyOverridesV1": SubstratePolicyOverridesV1,
    "SubstratePolicyProfileV1": SubstratePolicyProfileV1,
    "SubstratePolicyAdoptionRequestV1": SubstratePolicyAdoptionRequestV1,
    "SubstratePolicyAdoptionResultV1": SubstratePolicyAdoptionResultV1,
    "SubstratePolicyRollbackRequestV1": SubstratePolicyRollbackRequestV1,
    "SubstratePolicyRollbackResultV1": SubstratePolicyRollbackResultV1,
    "SubstratePolicyAuditEventV1": SubstratePolicyAuditEventV1,
    "SubstratePolicyResolutionV1": SubstratePolicyResolutionV1,
    "SubstratePolicyInspectionV1": SubstratePolicyInspectionV1,
    "SubstratePolicyComparisonV1": SubstratePolicyComparisonV1,
    "SubstratePolicyComparisonRequestV1": SubstratePolicyComparisonRequestV1,
    "SubstratePolicyMetricDeltaV1": SubstratePolicyMetricDeltaV1,
    "SubstratePolicyEffectivenessReportV1": SubstratePolicyEffectivenessReportV1,
    "SparkSourceSnapshotV1": SparkSourceSnapshotV1,
    "MentorConstraintsV1": MentorConstraintsV1,
    "MentorContextSliceV1": MentorContextSliceV1,
    "MentorRequestV1": MentorRequestV1,
    "MentorProposalItemV1": MentorProposalItemV1,
    "MentorResponseV1": MentorResponseV1,
    "MentorGatewayResultV1": MentorGatewayResultV1,
    "DriveStateV1": DriveStateV1,
    "DriveAuditV1": DriveAuditV1,
    "IdentitySnapshotV1": IdentitySnapshotV1,
    "GoalProposalV1": GoalProposalV1,
    "AutonomyGoalPlannedV1": AutonomyGoalPlannedV1,
    "ActionOutcomeEmitV1": ActionOutcomeEmitV1,
    "TensionEventV1": TensionEventV1,
    "TurnDossierV1": TurnDossierV1,
    "BiometricsPayload": BiometricsPayload,
    "BiometricsSampleV1": BiometricsSampleV1,
    "BiometricsSummaryV1": BiometricsSummaryV1,
    "BiometricsInductionV1": BiometricsInductionV1,
    "BiometricsClusterV1": BiometricsClusterV1,
    "CabinetAmbientSpikeV1": CabinetAmbientSpikeV1,
    "HomeCoolingSampleV1": HomeCoolingSampleV1,
    "OfficeEnvSampleV1": OfficeEnvSampleV1,
    "ClosetEnvSampleV1": ClosetEnvSampleV1,
    "EnergyUsageIntervalV1": EnergyUsageIntervalV1,
    "EnergyCostAccruedV1": EnergyCostAccruedV1,
    "EnergyRunCostEstimatedV1": EnergyRunCostEstimatedV1,
    "EnergyBillActualV1": EnergyBillActualV1,
    "EnergyBillForecastV1": EnergyBillForecastV1,
    "EnergyReconcileV1": EnergyReconcileV1,
    "EnergyStakesSnapshotV1": EnergyStakesSnapshotV1,
    "EnergyImporterStatusV1": EnergyImporterStatusV1,
    "DreamRequest": DreamRequest,
    "DreamTriggerPayload": DreamTriggerPayload,
    "DreamInternalTriggerV1": DreamInternalTriggerV1,
    "DreamSleepDigestV1": DreamSleepDigestV1,
    "DreamCarryBriefV1": DreamCarryBriefV1,
    "DreamCarryHopV1": DreamCarryHopV1,
    "DreamCarryStepRequestV1": DreamCarryStepRequestV1,
    "DreamCarryStepResultV1": DreamCarryStepResultV1,
    "DreamResultV1": DreamResultV1,
    "MetaTagsRequestV1": MetaTagsRequestV1,
    "MetaTagsResultV1": MetaTagsResultV1,
    "MetaTagsPayload": MetaTagsPayload,
    "StateGetLatestRequest": StateGetLatestRequest,
    "StateLatestReply": StateLatestReply,
    "TTSRequestPayload": TTSRequestPayload,
    "TTSResultPayload": TTSResultPayload,
    "STTRequestPayload": STTRequestPayload,
    "STTResultPayload": STTResultPayload,
    "NotificationRequest": NotificationRequest,
    "NotificationAccepted": NotificationAccepted,
    "NotificationRecord": NotificationRecord,
    "NotificationReceiptEvent": NotificationReceiptEvent,
    "DeliveryAttempt": DeliveryAttempt,
    "HubNotificationEvent": HubNotificationEvent,
    "ChatAttentionRequest": ChatAttentionRequest,
    "ChatAttentionAck": ChatAttentionAck,
    "ChatAttentionState": ChatAttentionState,
    "ChatMessageNotification": ChatMessageNotification,
    "ChatMessageReceipt": ChatMessageReceipt,
    "ChatMessageState": ChatMessageState,
    "RecipientProfile": RecipientProfile,
    "RecipientProfileUpdate": RecipientProfileUpdate,
    "NotificationPreference": NotificationPreference,
    "NotificationPreferencesUpdate": NotificationPreferencesUpdate,
    "PreferenceResolutionRequest": PreferenceResolutionRequest,
    "PreferenceResolutionResponse": PreferenceResolutionResponse,
    "DailyPulseV1": DailyPulseV1,
    "JournalTriggerV1": JournalTriggerV1,
    "JournalEntryDraftV1": JournalEntryDraftV1,
    "JournalEntryIndexV1": JournalEntryIndexV1,
    "JournalEntryWriteV1": JournalEntryWriteV1,
    "SelfConceptHistoryV1": SelfConceptHistoryV1,
    "SelfSenseEvalV1": SelfSenseEvalV1,
    "ChatStanceBeliefLogV1": ChatStanceBeliefLogV1,
    "MeshNodeStatusV1": MeshNodeStatusV1,
    "MeshStatusSnapshotV1": MeshStatusSnapshotV1,
    "DiskHealthDeviceV1": DiskHealthDeviceV1,
    "DiskHealthSnapshotV1": DiskHealthSnapshotV1,
    "RepoPullRequestDigestItemV1": RepoPullRequestDigestItemV1,
    "RepoRecentChangesDigestV1": RepoRecentChangesDigestV1,
    "DockerPruneResultV1": DockerPruneResultV1,
    "DockerPruneSnapshotV1": DockerPruneSnapshotV1,
    "MeshOpsRoundResultV1": MeshOpsRoundResultV1,
    "OpsMeshRoundJournalEntryV1": OpsMeshRoundJournalEntryV1,
    "OrionSignalV1": OrionSignalV1,
    "TopicFoundryRunCompleteV1": TopicFoundryRunCompleteV1,
    "TopicFoundryEnrichCompleteV1": TopicFoundryEnrichCompleteV1,
    "TopicFoundryDriftAlertV1": TopicFoundryDriftAlertV1,
    "WorkflowScheduleSpecV1": WorkflowScheduleSpecV1,
    "WorkflowExecutionPolicyV1": WorkflowExecutionPolicyV1,
    "WorkflowDispatchRequestV1": WorkflowDispatchRequestV1,
    "WorkflowScheduleRecordV1": WorkflowScheduleRecordV1,
    "WorkflowScheduleAnalyticsV1": WorkflowScheduleAnalyticsV1,
    "WorkflowScheduleEventRecordV1": WorkflowScheduleEventRecordV1,
    "WorkflowScheduleRunRecordV1": WorkflowScheduleRunRecordV1,
    "WorkflowScheduleManageRequestV1": WorkflowScheduleManageRequestV1,
    "WorkflowScheduleManageResponseV1": WorkflowScheduleManageResponseV1,
    "CapabilityRecoveryReasonV1": CapabilityRecoveryReasonV1,
    "CapabilityRecoveryDecisionV1": CapabilityRecoveryDecisionV1,
    "BoundCapabilityExecutionRequestV1": BoundCapabilityExecutionRequestV1,
    "BoundCapabilityExecutionResultV1": BoundCapabilityExecutionResultV1,
    "BoundCapabilityExecutionFailureV1": BoundCapabilityExecutionFailureV1,
    "FieldEdgeV1": FieldEdgeV1,
    "FieldStateV1": FieldStateV1,
    "FieldAttentionTargetV1": FieldAttentionTargetV1,
    "FieldAttentionFrameV1": FieldAttentionFrameV1,
    "FieldGoalProvenanceV1": FieldGoalProvenanceV1,
    "FieldDominanceRunV1": FieldDominanceRunV1,
    # Temporal Self (PR #2369 rev 4, patch 2): stored models, not bus payloads in v1.
    "TemporalSelfEventV1": TemporalSelfEventV1,
    "TemporalSelfArcV1": TemporalSelfArcV1,
    "TemporalSelfFrameV1": TemporalSelfFrameV1,
    "TemporalSelfDayV1": TemporalSelfDayV1,
    "TemporalSelfStateV1": TemporalSelfStateV1,
    "ArcSummaryV1": ArcSummaryV1,
    "ArcAttentionSummaryV1": ArcAttentionSummaryV1,
    "ArcBodySummaryV1": ArcBodySummaryV1,
    "ArcBindingV1": ArcBindingV1,
    "OpenThreadV1": OpenThreadV1,
    "ExpectationRefV1": ExpectationRefV1,
    # Patch 4 (Orion uses its own day): the two readers' rendered views and the citation gate's
    # result (carried on ThoughtEventV1.day_citations and orion_day_letter.sources.arc_citations).
    "TemporalSelfStanceCueV1": TemporalSelfStanceCueV1,
    # Self-calibration section C: body signals against their own 7 days (stance_react, reverie).
    "SelfReadingV1": SelfReadingV1,
    "SelfReadingsBlockV1": SelfReadingsBlockV1,
    "TemporalSelfDayBlockV1": TemporalSelfDayBlockV1,
    "DayCitationCheckV1": DayCitationCheckV1,
    # Inner Sky trail resolver (spec 2026-11-29-inner-sky-ask-orion): HTTP payload of orion-hub
    # GET /api/inner-sky/explain and the JSON `dig sky` writes. No bus channel.
    "SkyDossierV1": SkyDossierV1,
    "SkyStatusV1": SkyStatusV1,
    "SkyFactV1": SkyFactV1,
    "SkyHopV1": SkyHopV1,
    "SkyRowV1": SkyRowV1,
    # Orion's now (integration design 2026-11-15, Part A patch 1): HTTP payloads of orion-durable-runs
    # GET /temporal-self/now, POST /temporal-self/now/use and GET /temporal-self/integration. No bus channel.
    "TemporalNowV1": TemporalNowV1,
    "TemporalCatchupV1": TemporalCatchupV1,
    "ExperienceEdgeV1": ExperienceEdgeV1,
    "WorkingContextV1": WorkingContextV1,
    "TemporalNowItemV1": TemporalNowItemV1,
    "ExperienceCitesV1": ExperienceCitesV1,
    "ExperienceUseRowV1": ExperienceUseRowV1,
    "ExperienceUseResultV1": ExperienceUseResultV1,
    "ExperienceUseRateV1": ExperienceUseRateV1,
    # Integration patch 7d: POST /temporal-self/arcs/use on orion-durable-runs (chat stance arc cites). No bus channel.
    "ArcCitesV1": ArcCitesV1,
    "ArcUseResultV1": ArcUseResultV1,
    # Prime hunger (integration design Part B, patch 5): GET /temporal-self/hunger on orion-durable-runs. No bus channel.
    "TemporalHungerInputsV1": TemporalHungerInputsV1,
    "HungerSurpriseV1": HungerSurpriseV1,
    "HungerUseDropV1": HungerUseDropV1,
    "HungerUseDropWeekV1": HungerUseDropWeekV1,
    "HungerJuniperV1": HungerJuniperV1,
    "OrganUseV1": OrganUseV1,
    "SubstrateBrainFrameV1": SubstrateBrainFrameV1,
    "CausalGeometryEdgeV1": CausalGeometryEdgeV1,
    "CausalGeometryEdgeV2": CausalGeometryEdgeV2,
    "CausalGeometryDivergenceEntryV1": CausalGeometryDivergenceEntryV1,
    "CausalGeometrySnapshotV1": CausalGeometrySnapshotV1,
    "CausalGeometrySnapshotV2": CausalGeometrySnapshotV2,
    "StructureFeatureV1": StructureFeatureV1,
    "WholeBodyStructureV1": WholeBodyStructureV1,
    "BusTrafficPublishV1": BusTrafficPublishV1,
    "BusTrafficHopV1": BusTrafficHopV1,
    "BusTrafficRollupV1": BusTrafficRollupV1,
    "BusTractStepV1": BusTractStepV1,
    "BusTractV1": BusTractV1,
    "BusTractBatchV1": BusTractBatchV1,
    "MindAtlasContactV1": MindAtlasContactV1,
    "MindAtlasConceptV1": MindAtlasConceptV1,
    "MindAtlasWindowV1": MindAtlasWindowV1,
    "MindAtlasContactBatchV1": MindAtlasContactBatchV1,
    "MindAtlasTractEnrichmentV1": MindAtlasTractEnrichmentV1,
    "MindAtlasTractEnrichmentBatchV1": MindAtlasTractEnrichmentBatchV1,
    "MindAtlasBatchV1": MindAtlasBatchV1,
    "HeartbeatSeatRollupV1": HeartbeatSeatRollupV1,
    "BrainRegionV1": BrainRegionV1,
    "BrainSpotlightV1": BrainSpotlightV1,
    "BrainNodeSampleV1": BrainNodeSampleV1,
    "BrainEdgeSampleV1": BrainEdgeSampleV1,
    "EvidenceUnitV1": EvidenceUnitV1,
    "EvidenceQueryV1": EvidenceQueryV1,
    "EvidenceQueryResultItemV1": EvidenceQueryResultItemV1,
    "MarkdownSpecIngestV1": MarkdownSpecIngestV1,
    "ParsedDocumentIngestV1": ParsedDocumentIngestV1,
    "ParsedDocumentSectionV1": ParsedDocumentSectionV1,
    "ParsedDocumentBlockV1": ParsedDocumentBlockV1,
    "ChatGptImportRunV1": ChatGptImportRunV1,
    "ChatGptConversationV1": ChatGptConversationV1,
    "ChatGptDerivedExampleV1": ChatGptDerivedExampleV1,
    "SourceRegistryV1": SourceRegistryV1,
    "WorldPulseSourceV1": WorldPulseSourceV1,
    "SourceTrustAssessmentV1": SourceTrustAssessmentV1,
    "ArticleRecordV1": ArticleRecordV1,
    "ArticleClusterV1": ArticleClusterV1,
    "ClaimRecordV1": ClaimRecordV1,
    "EntityRecordV1": EntityRecordV1,
    "EventRecordV1": EventRecordV1,
    "TopicRecordV1": TopicRecordV1,
    "SituationEvidenceV1": SituationEvidenceV1,
    "SituationObservationV1": SituationObservationV1,
    "SituationChangeV1": SituationChangeV1,
    "TopicSituationBriefV1": TopicSituationBriefV1,
    "SituationPriorUpdateCandidateV1": SituationPriorUpdateCandidateV1,
    "WorldLearningDeltaV1": WorldLearningDeltaV1,
    "DailyWorldPulseItemV1": DailyWorldPulseItemV1,
    "WorthReadingItemV1": WorthReadingItemV1,
    "WorthWatchingItemV1": WorthWatchingItemV1,
    "DailyWorldPulseV1": DailyWorldPulseV1,
    "ReadingRequestedV1": ReadingRequestedV1,
    "ReadingToolBindingV1": ReadingToolBindingV1,
    "ReadingToolRequestV1": ReadingToolRequestV1,
    "ReadingToolResultV1": ReadingToolResultV1,
    "ReadingLifecycleV1": ReadingLifecycleV1,
    "IntrospectToolBindingV1": IntrospectToolBindingV1,
    "IntrospectItemV1": IntrospectItemV1,
    "IntrospectResultV1": IntrospectResultV1,
    "ReadingResultArguments": ReadingResultArguments,
    "IntrospectRequestV1": IntrospectRequestV1,
    "DreamsArguments": DreamsArguments,
    "CuriosityArguments": CuriosityArguments,
    "OrionDayArguments": OrionDayArguments,
    "RecordCorrectionArguments": RecordCorrectionArguments,
    "WithdrawSelfAnswerArguments": WithdrawSelfAnswerArguments,
    "NodeHistoryArguments": NodeHistoryArguments,
    "PowerAttributionArguments": PowerAttributionArguments,
    "DaydreamPicturesArguments": DaydreamPicturesArguments,
    "QueueCuriosityFocusArguments": QueueCuriosityFocusArguments,
    "WorldPulseReadSeedV1": WorldPulseReadSeedV1,
    "WorldPulseReadHandoffV1": WorldPulseReadHandoffV1,
    "WorldPulseReadStage2ResultV1": WorldPulseReadStage2ResultV1,
    "ResonanceCandidateV1": ResonanceCandidateV1,
    "ResonancePacketV1": ResonancePacketV1,
    "ReadingResonanceJudgmentV1": ReadingResonanceJudgmentV1,
    "ReadingResonanceRunBriefV1": ReadingResonanceRunBriefV1,
    "ReadingResonanceResultV1": ReadingResonanceResultV1,
    "ReadingResonanceCheckV1": ReadingResonanceCheckV1,
    "WorldPulseReadConceptCandidateV1": WorldPulseReadConceptCandidateV1,
    "WorldPulseReadPriorCandidateV1": WorldPulseReadPriorCandidateV1,
    "WorldPulseReadPriorTestV1": WorldPulseReadPriorTestV1,
    "WorldPulseReadRelationshipClaimV1": WorldPulseReadRelationshipClaimV1,
    "WorldPulseReadClaimReceiptV1": WorldPulseReadClaimReceiptV1,
    "WorldContextCapsuleV1": WorldContextCapsuleV1,
    "WorldPulseRunV1": WorldPulseRunV1,
    "WorldPulseRunResultV1": WorldPulseRunResultV1,
    "GraphDeltaPlanV1": GraphDeltaPlanV1,
    "HubWorldPulseMessageV1": HubWorldPulseMessageV1,
    "CompressionRegionV1": CompressionRegionV1,
    "CompressionStalenessMarkV1": CompressionStalenessMarkV1,
    "GraphCompressionRegionMaterializedV1": GraphCompressionRegionMaterializedV1,
    "MemoryCardV1": MemoryCardV1,
    "MemoryCrystallizationV1": MemoryCrystallizationV1,
    "ActiveMemoryPacketV1": ActiveMemoryPacketV1,
    "MemoryTurnPersistedV1": MemoryTurnPersistedV1,
    "ChatHistorySparkMetaPatchV1": ChatHistorySparkMetaPatchV1,
    "MemoryConsolidationWindowV1": MemoryConsolidationWindowV1,
    "MemoryGraphSuggestDraftRecordV1": MemoryGraphSuggestDraftRecordV1,
    # Memory episode redesign Stage 1 (2026-10-02). Registered in BOTH this
    # dict and SCHEMA_REGISTRY below.
    "MemoryEpisodeClosedV1": MemoryEpisodeClosedV1,
    "SituationStateV1": SituationStateV1,
    # Rest drive (Temporal Self rev 4, 2026-10-10). Redis-only (orion:drive:rest:latest),
    # not a bus payload: no bus subscriber exists, and an unconsumed channel is an orphan.
    "DriveReadingV1": DriveReadingV1,
    # Regulation state (Temporal Self rev 4 R3, 2026-10-10). Redis orion:regulation:latest and
    # GET /regulation/state only; no bus channel until a bus consumer exists. Also in SCHEMA_REGISTRY.
    "RegulationStateV1": RegulationStateV1,
    # Feeling appraisal & core-affect readout (2026-12-21, Patch 0 offline primitives + replay).
    # No bus channel in Patch 0; Patch 1 adds Redis orion:feeling:latest and temporal_self_event transitions.
    "FeelingFrameV1": FeelingFrameV1,
    "FeelingTransitionV1": FeelingTransitionV1,
    # Understanding Step 1a (2026-12-22): shadow standing picture. Stored by orion-durable-runs, no bus channel.
    "ExpectationMenuItemV1": ExpectationMenuItemV1,
    "MindExpectationV1": MindExpectationV1,
    "MindExpectationResultV1": MindExpectationResultV1,
    "UnderstandingMissAnswerV1": UnderstandingMissAnswerV1,
    "MindAnswerV1": MindAnswerV1,
    "UnderstandingVersionV1": UnderstandingVersionV1,
    "UnderstandingMissV1": UnderstandingMissV1,
    "UnderstandingRunBriefV1": UnderstandingRunBriefV1,
    # Rest mode (2026-12-15): Redis orion:mesh:rest_mode only, read by every alarm; no bus channel.
    "RestModeStateV1": RestModeStateV1,
    # Prime's presence (issue #5156): the event goes on orion:prime:presence; the value and the switch are Redis only.
    "PrimePresenceEventV1": PrimePresenceEventV1,
    "PrimePresenceV1": PrimePresenceV1,
    "PrimePresenceSwitchV1": PrimePresenceSwitchV1,
    "TemporalSurpriseV1": TemporalSurpriseV1,
    # The sentinels' ledger (issue #5157): Postgres scout_look and scout_region_baseline only, no bus channel.
    "ScoutLookV1": ScoutLookV1,
    "ScoutRegionBaselineV1": ScoutRegionBaselineV1,
    # The explorers' ledger (issue #5157): Postgres only, written by orion-explorer. A stored finding is announced by its id
    # on orion:exploration:finding (ExplorationFindingStoredV1 below).
    "ExplorationWorkV1": ExplorationWorkV1,
    # HTTP only: POST /exploration/pick on orion-durable-runs, asked by orion-explorer (issue #5619).
    "ExplorationPickRequestV1": ExplorationPickRequestV1,
    "ExplorationPickAnswerV1": ExplorationPickAnswerV1,
    # Work Prime commissions (issue #5159, step 7b): HTTP between orion-cortex-exec, orion-durable-runs and orion-explorer; no bus channel.
    "CommissionRequestV1": CommissionRequestV1,
    "CommissionReceiptV1": CommissionReceiptV1,
    "CommissionReportV1": CommissionReportV1,
    "CommissionReportsV1": CommissionReportsV1,
    "ExplorationCommissionBriefV1": ExplorationCommissionBriefV1,
    "InvestigationOpenV1": InvestigationOpenV1,
    "InvestigationPageV1": InvestigationPageV1,
    "InvestigationStepV1": InvestigationStepV1,
    "InvestigationEndV1": InvestigationEndV1,
    "InvestigationAnswerV1": InvestigationAnswerV1,
    "EvidencePageV1": EvidencePageV1,
    "ReviewAnswerV1": ReviewAnswerV1,
    "WorkChainV1": WorkChainV1,
    "ExplorationFindingV1": ExplorationFindingV1,
    "LinkCandidateV1": LinkCandidateV1,
    # The work agenda (issue #5158). The two messages are ids only. The rest is Redis orion:prime:agenda, written by orion-mind,
    # and orion-explorer's GET /exploration/findings.
    "ExplorationFindingStoredV1": ExplorationFindingStoredV1,
    "PrimeAgendaChangedV1": PrimeAgendaChangedV1,
    "PrimeAgendaV1": PrimeAgendaV1,
    "AgendaItemV1": AgendaItemV1,
    "AgendaThreadV1": AgendaThreadV1,
    "AgendaWorkV1": AgendaWorkV1,
    "AgendaSupportV1": AgendaSupportV1,
    "AgendaSplitV1": AgendaSplitV1,
    "AgendaDirectionV1": AgendaDirectionV1,
    "AgendaAnswerV1": AgendaAnswerV1,
    "AgendaRefusalV1": AgendaRefusalV1,
    "CommissionedLookV1": CommissionedLookV1,
    "CommissionedLookReportV1": CommissionedLookReportV1,
    "AgendaFindingV1": AgendaFindingV1,
    "AgendaFindingsPageV1": AgendaFindingsPageV1,
    # Prime asks a camera a question (docs/superpowers/specs/2026-12-25-prime-looks-design.md). HTTP and cortex only, no bus channel.
    "PrimeLookAskV1": PrimeLookAskV1,
    "PrimeLookResultV1": PrimeLookResultV1,
    "CameraAnswerV1": CameraAnswerV1,
    "SettledBetV1": SettledBetV1,
    "FacultyRecordV1": FacultyRecordV1,
    "SelfMonitorStateV1": SelfMonitorStateV1,
    # Self-monitor stance/reverie cue (spec step 3): local to orion-thought, rides in plan context.
    "SelfTrackRecordCueV1": SelfTrackRecordCueV1,
    # Body economy Patch A3 (2026-10-23): Organ 1 Body. Bus orion:physiology:state (durable-runs ->
    # sql-writer physiology_state) and Redis orion:physiology:latest. Also in SCHEMA_REGISTRY.
    "PhysiologyStateV1": PhysiologyStateV1,
    # Body economy Patch C1 (2026-10-27): Organ 3 Appetite + Organ 4 Choice, SHADOW. WantV1 is the
    # POST /physiology/bid body (no channel); WantDecisionV1 rides orion:physiology:want:decision
    # (durable-runs -> sql-writer want_ledger). Both also in SCHEMA_REGISTRY.
    "WantV1": WantV1,
    "WantDecisionV1": WantDecisionV1,
    # Docker door record mirror + write-fault signal + host_reach census (safe-sandbox A2/D3).
    "DockerDoorCallV1": DockerDoorCallV1,
    "DoorFaultV1": DoorFaultV1,
    "HostReachCensusV1": HostReachCensusV1,
    # One row per ladder watch run (host cron), stored by sql-writer in orion_ladder_watch_run.
    "LadderWatchRunV1": LadderWatchRunV1,
    "OrionProjectV1": OrionProjectV1,
    "OrionProjectIdeaV1": OrionProjectIdeaV1,
    "OrionProjectChoiceV1": OrionProjectChoiceV1,
    # Orion's wants (issue #4693): dig want publishes, sql-writer appends orion_want_event.
    "OrionWantEventV1": OrionWantEventV1,
    # Living memory, build 1: what a reply used from memory; what Orion holds.
    "MemoryUseReadingV1": MemoryUseReadingV1,
    "MemoryHoldV1": MemoryHoldV1,
    "MemoryMarkVoidV1": MemoryMarkVoidV1,
    # Life of a want (2026-12-24): dig want about|not-about publishes, sql-writer appends orion_want_touch_mark.
    "OrionWantTouchMarkV1": OrionWantTouchMarkV1,
    # Someone Orion opened (2026-12-31): dig someone publishes, sql-writer appends orion_someone_event.
    "OrionSomeoneEventV1": OrionSomeoneEventV1,
    # With-you asks (2026-12-31): Hub writes, HTTP only. No bus channel.
    "OrionWithYouV1": OrionWithYouV1,
    "OrionWithYouEventV1": OrionWithYouEventV1,
    "WithYouOpenV1": WithYouOpenV1,
    "WithYouReplyV1": WithYouReplyV1,
    "WithYouDecisionV1": WithYouDecisionV1,
    # Orion's pursuits (2026-12-26): HTTP to and from orion-durable-runs, which owns every row. No bus channel.
    "PursuitActRequestV1": PursuitActRequestV1,
    "PursuitStepRequestV1": PursuitStepRequestV1,
    "PursuitTurnEndV1": PursuitTurnEndV1,
    "PursuitTrailReadV1": PursuitTrailReadV1,
    "PursuitAnswerV1": PursuitAnswerV1,
    "OrionPursuitV1": OrionPursuitV1,
    "OrionPursuitMomentV1": OrionPursuitMomentV1,
    "OrionPursuitStepV1": OrionPursuitStepV1,
    "OrionPursuitTurnV1": OrionPursuitTurnV1,
    "PursuitTurnBriefV1": PursuitTurnBriefV1,
    "PursuitTrailV1": PursuitTrailV1,
    "PursuitListV1": PursuitListV1,
    # Family C Experiment 1 (2026-11-16): a run-cap override on one family's start gate. Redis only
    # (orion:physiology:run_cap:<family>, always with a TTL); no channel. Also in SCHEMA_REGISTRY.
    "RunCapOverrideV1": RunCapOverrideV1,
    # Body-economy report (2026-10-29): GET /physiology/report on durable-runs (HTTP only, no
    # channel). Readers: Hub #body-economy page, skills.physiology.state.v1. Also in SCHEMA_REGISTRY.
    "PhysiologyReportV1": PhysiologyReportV1,
    # Per-call token ledger (2026-10-29): one LLM call's tokens + correlation id. Bus
    # orion:llm:call:usage (llm-gateway, harness-governor -> sql-writer llm_call_usage).
    "LlmCallUsageV1": LlmCallUsageV1,
    # Personality choice (spec rev 4, 2026-11-13): bus orion:personality:choice, producers at each
    # choice point -> orion-durable-runs (personality_choice). Also in SCHEMA_REGISTRY; ChoiceOptionV1 is nested.
    "PersonalityChoiceV1": PersonalityChoiceV1,
    "ChoiceOptionV1": ChoiceOptionV1,
    # Personality graph loop (rev 2): the frame crosses HTTP (durable-runs -> thought, hub), so it
    # is also in SCHEMA_REGISTRY; the nested node/style models and the local cue live here only.
    "PersonalityFrameV1": PersonalityFrameV1,
    # Curiosity replica contracts (2026-11-04 design, patch 2). Also in SCHEMA_REGISTRY below.
    "CuriosityOfferPlanRequestV1": CuriosityOfferPlanRequestV1,
    "CuriosityOfferPlanResultV1": CuriosityOfferPlanResultV1,
    "CuriosityOfferPlanAnswerV1": CuriosityOfferPlanAnswerV1,
    "PrimeConcernsViewV1": PrimeConcernsViewV1,
    "PrimeStretchViewV1": PrimeStretchViewV1,
    # Curiosity replica patch 4 (answers to Prime). Also in SCHEMA_REGISTRY below.
    "CuriosityFocusRefusalRequestV1": CuriosityFocusRefusalRequestV1,
    "CuriosityFocusRefusalResultV1": CuriosityFocusRefusalResultV1,
    "CuriosityReplicaRepliesViewV1": CuriosityReplicaRepliesViewV1,
    "PrimeChargeRefusalV1": PrimeChargeRefusalV1,
    "DispositionV1": DispositionV1,
    "ChoiceStyleV1": ChoiceStyleV1,
    "PersonalityCueV1": PersonalityCueV1,
    # Self-naming (PR #2742): the answer crosses the bus (Hub -> sql-writer), the packet crosses
    # HTTP (durable-runs -> Hub); both are also in SCHEMA_REGISTRY. Nested models live here only.
    "DispositionNamingV1": DispositionNamingV1,
    "DispositionNamingPacketV1": DispositionNamingPacketV1,
    "NamingEvidenceV1": NamingEvidenceV1,
    "NamingNeighborV1": NamingNeighborV1,
    "NamingPriorVerdictV1": NamingPriorVerdictV1,
    "IdentitySightingV1": IdentitySightingV1,
    "ContextExecPermissionV1": ContextExecPermissionV1,
    "SelfExperimentSpecV1": SelfExperimentSpecV1,
    "SelfExperimentCreateRequestV1": SelfExperimentCreateRequestV1,
    "SelfExperimentCreateResponseV1": SelfExperimentCreateResponseV1,
    "SelfExperimentRecordV1": SelfExperimentRecordV1,
    "SelfExperimentListResponseV1": SelfExperimentListResponseV1,
    "CoalitionSnapshotV1": CoalitionSnapshotV1,
    "StanceHarnessSliceV1": StanceHarnessSliceV1,
    "TurnSelfPredictionV1": TurnSelfPredictionV1,
    "TurnSelfPredictionV2": TurnSelfPredictionV2,
    "HubAssociationBundleV1": HubAssociationBundleV1,
    "ThoughtEventV1": ThoughtEventV1,
    "ThoughtDecisionRecordV1": ThoughtDecisionRecordV1,
    "GroundingCapsuleV1": GroundingCapsuleV1,
    "CorePageV1": CorePageV1,
    "LivedGistV1": LivedGistV1,
    "LivedFullAnswerV1": LivedFullAnswerV1,
    "SpontaneousThoughtV1": SpontaneousThoughtV1,
    "ReverieChainV1": ReverieChainV1,
    "ReverieRefractoryEntry": ReverieRefractoryEntry,
    "CompactionRequestV1": CompactionRequestV1,
    "MemoryCompactionDeltaV1": MemoryCompactionDeltaV1,
    "DreamCycleV1": DreamCycleV1,
    "DreamPressureObservationV1": DreamPressureObservationV1,
    "ResonanceAlertV1": ResonanceAlertV1,
    "ReverieSeedV1": ReverieSeedV1,
    "ReverieQuestionV1": ReverieQuestionV1,
    "VisualActivityV1": VisualActivityV1,
    "ReverieVisualContextV1": ReverieVisualContextV1,
    "VisualContextSelectionV1": VisualContextSelectionV1,
    "VisualProductionReceiptV1": VisualProductionReceiptV1,
    "VisualBaselineEligibilityV1": VisualBaselineEligibilityV1,
    "VisualRunRequestV1": VisualRunRequestV1,
    "VisualExecutionReceiptV1": VisualExecutionReceiptV1,
    "ReverieVisualChainV1": ReverieVisualChainV1,
    "ReverieVisualArtifactV1": ReverieVisualArtifactV1,
    "StanceReactRequestV1": StanceReactRequestV1,
    "GrammarReceiptV1": GrammarReceiptV1,
    "HarnessDraftMoleculeV1": HarnessDraftMoleculeV1,
    "SubstrateFinalizeAppraisalV1": SubstrateFinalizeAppraisalV1,
    "FinalizeReflectionV1": FinalizeReflectionV1,
    "HarnessVerdictMoleculeV1": HarnessVerdictMoleculeV1,
    "HarnessTurnOutcomeMoleculeV1": HarnessTurnOutcomeMoleculeV1,
    "HarnessPostTurnClosureV1": HarnessPostTurnClosureV1,
    "HarnessRepairOverlayV1": HarnessRepairOverlayV1,
    "HarnessRunRequestV1": HarnessRunRequestV1,
    "ListenerV1": ListenerV1,
    "HarnessRunCancelV1": HarnessRunCancelV1,
    "HarnessRunInterjectV1": HarnessRunInterjectV1,
    "HarnessRunInterjectResultV1": HarnessRunInterjectResultV1,
    "HarnessRunStepV1": HarnessRunStepV1,
    "HarnessRunDraftPreviewV1": HarnessRunDraftPreviewV1,
    "CockpitHopV1": CockpitHopV1,
    "HarnessRunV1": HarnessRunV1,
    "EmbodimentIntentV1": EmbodimentIntentV1,
    "TownSimEventRequestV1": TownSimEventRequestV1,
    "TownSimEventResultV1": TownSimEventResultV1,
    "TownSimSceneResolvedV1": TownSimSceneResolvedV1,
    "TownSimPredictionScoreV1": TownSimPredictionScoreV1,
    "TownSimStoredV1": TownSimStoredV1,
    "EmbodimentOutcomeV1": EmbodimentOutcomeV1,
    "WorldPerceptionV1": WorldPerceptionV1,
    "OrionTownPersonaV1": OrionTownPersonaV1,
    # Physical body (Hermes) Phase 1 contracts. Also in SCHEMA_REGISTRY.
    # Live publish from orion-body-runtime is Phase 2.
    "PhysicalBodyStateV1": PhysicalBodyStateV1,
    "PhysicalBodyActionRequestV1": PhysicalBodyActionRequestV1,
    "PhysicalBodyCommandV1": PhysicalBodyCommandV1,
    "PhysicalBodyOutcomeV1": PhysicalBodyOutcomeV1,
    "PhysicalBodyControlOwnerV1": PhysicalBodyControlOwnerV1,
    "PhysicalBodyStoredV1": PhysicalBodyStoredV1,
    # Phase 6: nested in PhysicalBodyStateV1.orion_session. No bus channel of its own.
    "PhysicalBodyOrionSessionV1": PhysicalBodyOrionSessionV1,
    # Free roam (spec 2026-12-25-body-car-free-roam-and-operator-panel-spec.md). Also in SCHEMA_REGISTRY.
    "PhysicalBodyOperatorRequestV1": PhysicalBodyOperatorRequestV1,
    "PhysicalBodyOperatorReplyV1": PhysicalBodyOperatorReplyV1,
    "PhysicalBodyRoamRequestV1": PhysicalBodyRoamRequestV1,
    "PhysicalBodyRoamStatusV1": PhysicalBodyRoamStatusV1,
    "PhysicalBodyRoamSegmentV1": PhysicalBodyRoamSegmentV1,
    "BodyRoamDecisionV1": BodyRoamDecisionV1,
    "BodyPlaceRequestV1": BodyPlaceRequestV1,
    "BodyPlaceReplyV1": BodyPlaceReplyV1,
    # Layer A1 clock measure (R10/R23/R24). Postgres rhythm_clock_measure. No bus channel.
    # Also in SCHEMA_REGISTRY.
    "RhythmClockMeasureV1": RhythmClockMeasureV1,

}

# Incremental kind lookup for new schemas; runtime validation still uses resolve() / _REGISTRY.
SCHEMA_REGISTRY: Dict[str, SchemaRegistration] = {
    # orion-affectgpt-worker / orion-juniper-affective-state (2026-08-22).
    # AffectGptAssessRequestPayload is not registered here -- its envelope
    # kind is set literally by the producer, same as VisionTaskRequestPayload
    # above. Registered in BOTH this dict and `_REGISTRY` -- see the note
    # immediately below.
    # Power intent and settlement (2026-08-28, design doc
    # 2026-08-28-consequential-action-space-and-power-budget-design.md stage 2).
    # Registered in BOTH this dict and `_REGISTRY` above -- they are separate maps
    # and a schema present in only one is half-registered.
    "PowerIntentV1": SchemaRegistration(
        model=PowerIntentV1,
        kind="power.intent.v1",
    ),
    "PowerIntentSettledV1": SchemaRegistration(
        model=PowerIntentSettledV1,
        kind="power.intent.settled.v1",
    ),
    "CabinetAmbientSpikeV1": SchemaRegistration(
        model=CabinetAmbientSpikeV1,
        kind="cabinet.ambient.spike.v1",
    ),
    "HomeCoolingSampleV1": SchemaRegistration(
        model=HomeCoolingSampleV1,
        kind="home.cooling.sample.v1",
    ),
    "OfficeEnvSampleV1": SchemaRegistration(
        model=OfficeEnvSampleV1,
        kind="office.env.sample.v1",
    ),
    "ClosetEnvSampleV1": SchemaRegistration(
        model=ClosetEnvSampleV1,
        kind="closet.env.sample.v1",
    ),
    "EnergyUsageIntervalV1": SchemaRegistration(
        model=EnergyUsageIntervalV1,
        kind="energy.usage.observed.v1",
    ),
    "EnergyCostAccruedV1": SchemaRegistration(
        model=EnergyCostAccruedV1,
        kind="energy.cost.accrued.v1",
    ),
    "EnergyRunCostEstimatedV1": SchemaRegistration(
        model=EnergyRunCostEstimatedV1,
        kind="energy.run_cost.estimated.v1",
    ),
    "EnergyBillActualV1": SchemaRegistration(
        model=EnergyBillActualV1,
        kind="energy.bill.actual.v1",
    ),
    "EnergyBillForecastV1": SchemaRegistration(
        model=EnergyBillForecastV1,
        kind="energy.bill.forecast.v1",
    ),
    "EnergyReconcileV1": SchemaRegistration(
        model=EnergyReconcileV1,
        kind="energy.reconcile.v1",
    ),
    "EnergyStakesSnapshotV1": SchemaRegistration(
        model=EnergyStakesSnapshotV1,
        kind="energy.stakes.snapshot.v1",
    ),
    "EnergyImporterStatusV1": SchemaRegistration(
        model=EnergyImporterStatusV1,
        kind="energy.importer.status.v1",
    ),
    "AffectGptAssessResultPayload": SchemaRegistration(
        model=AffectGptAssessResultPayload,
        kind="affectgpt.assess.result",
    ),
    "JuniperMultimodalAffectV1": SchemaRegistration(
        model=JuniperMultimodalAffectV1,
        kind="affectgpt.juniper_multimodal_affect.v1",
    ),
    # orion-vision-retina bus-reachable clip capture (2026-08-22). Request
    # kind is set literally by the producer (orion-juniper-affective-state),
    # same pattern as AffectGptAssessRequestPayload above.
    "RetinaCameraSwitchResultPayload": SchemaRegistration(
        model=RetinaCameraSwitchResultPayload,
        kind="retina.camera_switch.result",
    ),
    "RetinaClipCaptureResultPayload": SchemaRegistration(
        model=RetinaClipCaptureResultPayload,
        kind="retina.clip_capture.result",
    ),
    # SubstrateReadService (2026-08-12, design doc
    # 2026-08-12-substrate-action-perception-design.md option B(2)). Registered
    # in BOTH this dict and `_REGISTRY` above -- they are separate maps and a
    # schema present in only one is half-registered.
    # Claude as a third social-room participant (2026-08-14, design doc
    # hub-social-room-claude-companion.md). Only these two carry a message
    # kind; RoomTranscriptEntryV1 and ExternalRoomResponderV1 are nested
    # payload models, so they live in `_REGISTRY` alone by design.
    "RoomClaudeRequestV1": SchemaRegistration(
        model=RoomClaudeRequestV1,
        kind="room.claude.request.v1",
    ),
    "RoomClaudeUtteranceV1": SchemaRegistration(
        model=RoomClaudeUtteranceV1,
        kind="room.claude.utterance.v1",
    ),
    # Claude's tools gated by Orion's consent (Patch 1b). ClaudeToolBindingV1 and
    # PrimeConsentPastAnswerV1 are nested models: `_REGISTRY` only.
    "ClaudeToolRequestV1": SchemaRegistration(model=ClaudeToolRequestV1, kind="claude.tool.request.v1"),
    "ClaudeToolResultV1": SchemaRegistration(model=ClaudeToolResultV1, kind="claude.tool.result.v1"),
    "ClaudeToolCallV1": SchemaRegistration(model=ClaudeToolCallV1, kind="claude.tool.call.v1"),
    "PrimeConsentRequestV1": SchemaRegistration(model=PrimeConsentRequestV1, kind="prime.consent.request.v1"),
    "PrimeConsentAnswerV1": SchemaRegistration(model=PrimeConsentAnswerV1, kind="prime.consent.answer.v1"),
    "SubstrateReadQueryV1": SchemaRegistration(
        model=SubstrateReadQueryV1,
        kind="substrate_read.query.v1",
    ),
    "SubstrateReadReplyV1": SchemaRegistration(
        model=SubstrateReadReplyV1,
        kind="substrate_read.reply.v1",
    ),
    "InnerStateFeaturesV1": SchemaRegistration(
        model=InnerStateFeaturesV1,
        kind="self.inner_features.v1",
    ),
    "MoodArcCorpusRowV1": SchemaRegistration(
        model=MoodArcCorpusRowV1,
        kind="self.mood_arc_corpus.v1",
    ),
    "MoodArcEncoderManifestV1": SchemaRegistration(
        model=MoodArcEncoderManifestV1,
        kind="self.mood_arc_encoder.manifest.v1",
    ),
    "PhiEncoderManifestV1": SchemaRegistration(
        model=PhiEncoderManifestV1,
        kind="self.phi_encoder.manifest.v1",
    ),
    "ReasoningCallV1": SchemaRegistration(
        model=ReasoningCallV1,
        kind="cognition.reasoning_call.v1",
    ),
    "ReasoningActivityV1": SchemaRegistration(
        model=ReasoningActivityV1,
        kind="cognition.reasoning_activity.v1",
    ),
    "VisionEdgeActivityPayload": SchemaRegistration(
        model=VisionEdgeActivityPayload,
        kind="vision.edge.activity.v1",
    ),
    "VisionSceneInventoryV1": SchemaRegistration(
        model=VisionSceneInventoryV1,
        kind="vision.scene.inventory.v1",
    ),
    "StreetEventV1": SchemaRegistration(
        model=StreetEventV1,
        kind="vision.street.event.v1",
    ),
    "RoomArrivalEventV1": SchemaRegistration(
        model=RoomArrivalEventV1,
        kind="vision.room.arrival.v1",
    ),
    "RoomArrivalLookRequestV1": SchemaRegistration(
        model=RoomArrivalLookRequestV1,
        kind="vision.room.look.request.v1",
    ),
    "NamedSceneEntitiesV1": SchemaRegistration(
        model=NamedSceneEntitiesV1,
        kind="vision.named_scene.entities.v1",
    ),
    # Walkway camera (docs/superpowers/specs/2026-09-22-walkway-camera-busy-
    # world-design.md). PerceptExpectationV1/VisionCropV1 are persisted/nested
    # shapes with no bus kind, so they live in _REGISTRY only.
    "VisionCropObservationV1": SchemaRegistration(
        model=VisionCropObservationV1,
        kind="vision.crop.observation.v1",
    ),
    "VisionUnresolvedV1": SchemaRegistration(
        model=VisionUnresolvedV1,
        kind="vision.unresolved.v1",
    ),
    "VisionSavedPicturesDeleteV1": SchemaRegistration(
        model=VisionSavedPicturesDeleteV1,
        kind="vision.saved_pictures.delete.v1",
    ),
    "VisionSavedPicturesDeleteResultV1": SchemaRegistration(
        model=VisionSavedPicturesDeleteResultV1,
        kind="vision.saved_pictures.delete.result.v1",
    ),
    "VisionPictureFilesDeleteV1": SchemaRegistration(
        model=VisionPictureFilesDeleteV1,
        kind="vision.picture_files.delete.v1",
    ),
    "VisionPictureFilesDeleteResultV1": SchemaRegistration(
        model=VisionPictureFilesDeleteResultV1,
        kind="vision.picture_files.delete.result.v1",
    ),
    "OrionAskV1": SchemaRegistration(model=OrionAskV1, kind="orion.ask.v1"),
    "OrionAskAnsweredV1": SchemaRegistration(model=OrionAskAnsweredV1, kind="orion.ask.answered.v1"),
    # Person model P1/P2 (docs/superpowers/specs/2026-10-14-person-model-and-identity-card-design.md).
    # Not on the bus yet: P2 is a dry run that writes files only.
    "PersonRefV1": SchemaRegistration(model=PersonRefV1, kind="person.ref.v1"),
    "PersonMentionV1": SchemaRegistration(model=PersonMentionV1, kind="person.mention.v1"),
    "PersonLinkageDecisionV1": SchemaRegistration(model=PersonLinkageDecisionV1, kind="person.linkage.decision.v1"),
    "EntityMergeLogEntryV1": SchemaRegistration(model=EntityMergeLogEntryV1, kind="person.entity_merge_log.v1"),
    "CoalitionSnapshotV1": SchemaRegistration(
        model=CoalitionSnapshotV1,
        kind="coalition.snapshot.v1",
    ),
    "StanceHarnessSliceV1": SchemaRegistration(
        model=StanceHarnessSliceV1,
        kind="stance.harness.slice.v1",
    ),
    "TurnSelfPredictionV1": SchemaRegistration(
        model=TurnSelfPredictionV1,
        kind="turn.self_prediction.v1",
    ),
    "TurnSelfPredictionV2": SchemaRegistration(
        model=TurnSelfPredictionV2,
        kind="turn.self_prediction.v2",
    ),
    "HubAssociationBundleV1": SchemaRegistration(
        model=HubAssociationBundleV1,
        kind="hub.association.bundle.v1",
    ),
    "ThoughtEventV1": SchemaRegistration(
        model=ThoughtEventV1,
        kind="thought.event.v1",
    ),
    "ThoughtDecisionRecordV1": SchemaRegistration(
        model=ThoughtDecisionRecordV1,
        kind="thought.decision.record.v1",
    ),
    "GroundingCapsuleV1": SchemaRegistration(
        model=GroundingCapsuleV1,
        kind="grounding.capsule.v1",
    ),
    "SpontaneousThoughtV1": SchemaRegistration(
        model=SpontaneousThoughtV1,
        kind="reverie.thought.v1",
    ),
    "ReverieChainV1": SchemaRegistration(
        model=ReverieChainV1,
        kind="reverie.chain.v1",
    ),
    "ReverieRefractoryEntry": SchemaRegistration(
        model=ReverieRefractoryEntry,
        kind="reverie.refractory.entry.v1",
    ),
    "CompactionRequestV1": SchemaRegistration(
        model=CompactionRequestV1,
        kind="dream.compaction.request.v1",
    ),
    "MemoryCompactionDeltaV1": SchemaRegistration(
        model=MemoryCompactionDeltaV1,
        kind="dream.compaction.delta.v1",
    ),
    "DreamCycleV1": SchemaRegistration(
        model=DreamCycleV1,
        kind="dream.cycle.v1",
    ),
    "VisualActivityV1": SchemaRegistration(model=VisualActivityV1, kind="reverie.visual.activity.v1"),
    "ReverieVisualContextV1": SchemaRegistration(model=ReverieVisualContextV1, kind="reverie.visual.context.v1"),
    "VisualContextSelectionV1": SchemaRegistration(model=VisualContextSelectionV1, kind="reverie.visual.context-selection.v1"),
    "VisualProductionReceiptV1": SchemaRegistration(model=VisualProductionReceiptV1, kind="reverie.visual.production-receipt.v1"),
    "VisualBaselineEligibilityV1": SchemaRegistration(model=VisualBaselineEligibilityV1, kind="reverie.visual.baseline-eligibility.v1"),
    "VisualRunRequestV1": SchemaRegistration(model=VisualRunRequestV1, kind="reverie.visual.run-request.v1"),
    "VisualExecutionReceiptV1": SchemaRegistration(model=VisualExecutionReceiptV1, kind="reverie.visual.execution-receipt.v1"),
    "ReverieVisualChainV1": SchemaRegistration(
        model=ReverieVisualChainV1,
        kind="reverie.visual.chain.v1",
    ),
    "ReverieVisualArtifactV1": SchemaRegistration(
        model=ReverieVisualArtifactV1,
        kind="reverie.visual.artifact.v1",
    ),
    "ResonanceAlertV1": SchemaRegistration(
        model=ResonanceAlertV1,
        kind="reverie.resonance.alert.v1",
    ),
    # Reveries that ask (2026-11-18 spec, Patch 1): the seed a reverie starts from and the one question it leaves
    # (one reverie_question row). Neither rides a bus channel; registered so every contract is resolvable.
    "ReverieSeedV1": SchemaRegistration(model=ReverieSeedV1, kind="reverie.seed.v1"),
    "ReverieQuestionV1": SchemaRegistration(model=ReverieQuestionV1, kind="reverie.question.v1"),
    # Who hears a turn. On StanceReactRequestV1 and HarnessRunRequestV1; no channel of its own.
    "ListenerV1": SchemaRegistration(model=ListenerV1, kind="listener.v1"),
    "StanceReactRequestV1": SchemaRegistration(
        model=StanceReactRequestV1,
        kind="stance.react.request.v1",
    ),
    "GrammarReceiptV1": SchemaRegistration(
        model=GrammarReceiptV1,
        kind="grammar.receipt.v1",
    ),
    "HarnessDraftMoleculeV1": SchemaRegistration(
        model=HarnessDraftMoleculeV1,
        kind="harness.draft.molecule.v1",
    ),
    "SubstrateFinalizeAppraisalV1": SchemaRegistration(
        model=SubstrateFinalizeAppraisalV1,
        kind="substrate.finalize.appraisal.v1",
    ),
    "FinalizeReflectionV1": SchemaRegistration(
        model=FinalizeReflectionV1,
        kind="finalize.reflection.v1",
    ),
    "HarnessVerdictMoleculeV1": SchemaRegistration(
        model=HarnessVerdictMoleculeV1,
        kind="harness.verdict.molecule.v1",
    ),
    "HarnessTurnOutcomeMoleculeV1": SchemaRegistration(
        model=HarnessTurnOutcomeMoleculeV1,
        kind="harness.turn.outcome.v1",
    ),
    "HarnessPostTurnClosureV1": SchemaRegistration(
        model=HarnessPostTurnClosureV1,
        kind="harness.post_turn.closure.v1",
    ),
    "HarnessRepairOverlayV1": SchemaRegistration(
        model=HarnessRepairOverlayV1,
        kind="harness.repair.overlay.v1",
    ),
    "HarnessRunRequestV1": SchemaRegistration(
        model=HarnessRunRequestV1,
        kind="harness.run.request.v1",
    ),
    "HarnessRunCancelV1": SchemaRegistration(
        model=HarnessRunCancelV1,
        kind="harness.run.cancel.v1",
    ),
    "HarnessRunInterjectV1": SchemaRegistration(
        model=HarnessRunInterjectV1,
        kind="harness.run.interject.v1",
    ),
    "HarnessRunInterjectResultV1": SchemaRegistration(
        model=HarnessRunInterjectResultV1,
        kind="harness.run.interject.result.v1",
    ),
    "HarnessRunStepV1": SchemaRegistration(
        model=HarnessRunStepV1,
        kind="harness.run.step.v1",
    ),
    "HarnessRunDraftPreviewV1": SchemaRegistration(
        model=HarnessRunDraftPreviewV1,
        kind="harness.run.draft_preview.v1",
    ),
    "CockpitHopV1": SchemaRegistration(
        model=CockpitHopV1,
        kind="cockpit.hop.v1",
    ),
    "HarnessRunV1": SchemaRegistration(
        model=HarnessRunV1,
        kind="harness.run.v1",
    ),
    "ActionOutcomeEmitV1": SchemaRegistration(
        model=ActionOutcomeEmitV1,
        kind="action.outcome.emit.v1",
    ),
    "TownSimEventRequestV1": SchemaRegistration(model=TownSimEventRequestV1, kind="town.sim.event.request.v1"),
    "TownSimEventResultV1": SchemaRegistration(model=TownSimEventResultV1, kind="town.sim.event.result.v1"),
    "TownSimSceneResolvedV1": SchemaRegistration(model=TownSimSceneResolvedV1, kind="town.sim.scene.resolved.v1"),
    "TownSimPredictionScoreV1": SchemaRegistration(model=TownSimPredictionScoreV1, kind="town.sim.prediction.scored.v1"),
    "TownSimStoredV1": SchemaRegistration(model=TownSimStoredV1, kind="town.sim.stored.v1"),
    "EmbodimentIntentV1": SchemaRegistration(
        model=EmbodimentIntentV1, kind="embodiment.intent.v1"
    ),
    "EmbodimentOutcomeV1": SchemaRegistration(
        model=EmbodimentOutcomeV1, kind="embodiment.outcome.v1"
    ),
    "WorldPerceptionV1": SchemaRegistration(
        model=WorldPerceptionV1, kind="embodiment.perception.v1"
    ),
    "OrionTownPersonaV1": SchemaRegistration(
        model=OrionTownPersonaV1, kind="embodiment.persona.v1"
    ),
    # Physical body (Hermes) Phase 1. State channel registered; action/command/
    # outcome/control_owner are registry-only until Phase 2/4 producers exist.
    "PhysicalBodyStateV1": SchemaRegistration(
        model=PhysicalBodyStateV1, kind="physical_body.state.v1"
    ),
    # Reshaped in place by the Phase 6 build (spec 2026-12-09-body-car-phase6-command-mode-spec.md,
    # "Proposed schema / API changes" item 1): seven never-used fields removed, motion / effort /
    # duration_ms / why / orion_session_id added. The kind was never published, consumed or stored
    # before that, so it keeps v1. Channel: orion:physical_body:action_request.
    "PhysicalBodyActionRequestV1": SchemaRegistration(
        model=PhysicalBodyActionRequestV1, kind="physical_body.action_request.v1"
    ),
    "PhysicalBodyCommandV1": SchemaRegistration(
        model=PhysicalBodyCommandV1, kind="physical_body.command.v1"
    ),
    "PhysicalBodyOutcomeV1": SchemaRegistration(
        model=PhysicalBodyOutcomeV1, kind="physical_body.outcome.v1"
    ),
    "PhysicalBodyControlOwnerV1": SchemaRegistration(
        model=PhysicalBodyControlOwnerV1, kind="physical_body.control_owner.v1"
    ),
    # Phase 4: sql-writer's durable ack to the Hermes outbox (orion:physical_body:stored).
    "PhysicalBodyStoredV1": SchemaRegistration(
        model=PhysicalBodyStoredV1, kind="physical_body.stored.v1"
    ),
    # Free roam: each rides its own new channel (orion:physical_body:operator_request / operator_reply /
    # roam:request / roam:status / roam:segment and orion:body_roam:decision).
    "PhysicalBodyOperatorRequestV1": SchemaRegistration(
        model=PhysicalBodyOperatorRequestV1, kind="physical_body.operator_request.v1"
    ),
    "PhysicalBodyOperatorReplyV1": SchemaRegistration(
        model=PhysicalBodyOperatorReplyV1, kind="physical_body.operator_reply.v1"
    ),
    "PhysicalBodyRoamRequestV1": SchemaRegistration(
        model=PhysicalBodyRoamRequestV1, kind="physical_body.roam_request.v1"
    ),
    "PhysicalBodyRoamStatusV1": SchemaRegistration(
        model=PhysicalBodyRoamStatusV1, kind="physical_body.roam_status.v1"
    ),
    "PhysicalBodyRoamSegmentV1": SchemaRegistration(
        model=PhysicalBodyRoamSegmentV1, kind="physical_body.roam_segment.v1"
    ),
    "BodyRoamDecisionV1": SchemaRegistration(
        model=BodyRoamDecisionV1, kind="body_roam.decision.v1"
    ),
    "BodyPlaceRequestV1": SchemaRegistration(model=BodyPlaceRequestV1, kind="body_place.request.v1"),
    "BodyPlaceReplyV1": SchemaRegistration(model=BodyPlaceReplyV1, kind="body_place.reply.v1"),
    "AttentionSalienceTraceV1": SchemaRegistration(
        model=AttentionSalienceTraceV1,
        kind="attention.salience.trace.v1",
    ),
    "AttentionLoopOutcomeV1": SchemaRegistration(
        model=AttentionLoopOutcomeV1,
        kind="attention.loop.outcome.v1",
    ),
    "SubstrateBrainFrameV1": SchemaRegistration(
        model=SubstrateBrainFrameV1,
        kind="substrate.brain_frame.v1",
    ),
    "CausalGeometrySnapshotV1": SchemaRegistration(
        model=CausalGeometrySnapshotV1,
        kind="causal.geometry.snapshot.v1",
    ),
    "CausalGeometrySnapshotV2": SchemaRegistration(
        model=CausalGeometrySnapshotV2,
        kind="causal.geometry.snapshot.v2",
    ),
    "WholeBodyStructureV1": SchemaRegistration(
        model=WholeBodyStructureV1,
        kind="causal.geometry.structure.v1",
    ),
    "BusTrafficRollupV1": SchemaRegistration(
        model=BusTrafficRollupV1,
        kind="bus.traffic.rollup.v1",
    ),
    "BusTractBatchV1": SchemaRegistration(
        model=BusTractBatchV1,
        kind="bus.tract.batch.v1",
    ),
    "MindAtlasBatchV1": SchemaRegistration(
        model=MindAtlasBatchV1,
        kind="mind.atlas.batch.v1",
    ),
    "MindAtlasWindowV1": SchemaRegistration(
        model=MindAtlasWindowV1,
        kind="mind.atlas.window.v1",
    ),
    "MindAtlasContactBatchV1": SchemaRegistration(
        model=MindAtlasContactBatchV1,
        kind="mind.atlas.contact_batch.v1",
    ),
    "MindAtlasTractEnrichmentBatchV1": SchemaRegistration(
        model=MindAtlasTractEnrichmentBatchV1,
        kind="mind.atlas.tract_enrichment.v1",
    ),
    "HeartbeatSeatRollupV1": SchemaRegistration(
        model=HeartbeatSeatRollupV1,
        kind="heartbeat.seat.rollup.v1",
    ),
    "GraphWriteIntentV1": SchemaRegistration(
        model=GraphWriteIntentV1,
        kind="graph.write_intent.v1",
    ),
    "AttentionBroadcastProjectionV1": SchemaRegistration(
        model=AttentionBroadcastProjectionV1,
        kind="attention.broadcast.projection.v1",
    ),
    # World-first attention seam (spec 2026-10-07 self-calibration, section A).
    # Not on the bus: persisted inside attention frames' debug/reasons.
    "AttentionCandidateV1": SchemaRegistration(
        model=AttentionCandidateV1,
        kind="attention.candidate.v1",
    ),
    "EquilibriumServiceTransitionV1": SchemaRegistration(
        model=EquilibriumServiceTransitionV1,
        kind="equilibrium.service.transition.v1",
    ),
    # AST/HOT reducer output (Phase 1, docs/superpowers/specs/
    # 2026-07-18-objective-3-consciousness-scaffolded-roadmap-design.md).
    # Registered per CLAUDE.md sec 6 even though this artifact is not yet
    # published to any bus channel -- read-only measurement instrument only,
    # not wired into a live consumer/producer path. See
    # orion/substrate/attention_self_model.py and
    # scripts/analysis/measure_ast_hot_reducer.py.
    "AttentionSelfModelV1": SchemaRegistration(
        model=AttentionSelfModelV1,
        kind="attention.self_model.v1",
    ),
    # Attention schema surface (docs/superpowers/specs/2026-09-04-attention-
    # schema-surface-design.md): the one shared shape four attending processes
    # project onto, published on orion:attention:schema and persisted by
    # orion-sql-writer into substrate_attention_schema.
    "AttentionSchemaV1": SchemaRegistration(
        model=AttentionSchemaV1,
        kind="attention.schema.v1",
    ),
    # Durable cognition runs (docs/superpowers/specs/2026-09-06-durable-
    # cognition-runs-from-cortex-design.md): cortex-orch -> orion-durable-runs
    # request, runner -> everyone state, runner <-> Hub turn RPC.
    "DurableRunRequestV1": SchemaRegistration(model=DurableRunRequestV1, kind="durable.run.request.v1"),
    "DurableRunStateV1": SchemaRegistration(model=DurableRunStateV1, kind="durable.run.state.v1"),
    "DurableRunReceiptV1": SchemaRegistration(model=DurableRunReceiptV1, kind="durable.run.receipt.v1"),
    "ResourceEventV1": SchemaRegistration(model=ResourceEventV1, kind="durable.resource.event.v1"),
    "GpuLeaseRequestV1": SchemaRegistration(model=GpuLeaseRequestV1, kind="gpu_pool.lease.request.v1"),
    "GpuLeaseReplyV1": SchemaRegistration(model=GpuLeaseReplyV1, kind="gpu_pool.lease.reply.v1"),
    "GpuPoolEventV1": SchemaRegistration(model=GpuPoolEventV1, kind="gpu_pool.event.v1"),
    # Transport baseline gate hourly per-hop summary (2026-09-29). In BOTH maps.
    "TransportBaselineHourlyV1": SchemaRegistration(
        model=TransportBaselineHourlyV1, kind="transport_baseline.hourly.v1"
    ),
    # Self-signal -> outcome association (2026-10-14, spec 2026-10-07 section E). In BOTH maps.
    "SelfSignalHourV1": SchemaRegistration(model=SelfSignalHourV1, kind="self_signal.hour.v1"),
    "SelfSignalOutcomeAssociationV1": SchemaRegistration(
        model=SelfSignalOutcomeAssociationV1, kind="self_signal.outcome_association.v1"
    ),
    "GpuPoolStateV1": SchemaRegistration(model=GpuPoolStateV1, kind="gpu_pool.state.v1"),
    "GpuPoolStateRequestV1": SchemaRegistration(model=GpuPoolStateRequestV1, kind="gpu_pool.state.request.v1"),
    "GpuPoolControlV1": SchemaRegistration(model=GpuPoolControlV1, kind="gpu_pool.control.v1"),
    "GpuPoolControlReplyV1": SchemaRegistration(model=GpuPoolControlReplyV1, kind="gpu_pool.control.reply.v1"),
    "GpuPoolShedReasonRequestV1": SchemaRegistration(model=GpuPoolShedReasonRequestV1, kind="gpu_pool.shed.request.v1"),
    "GpuPoolShedResultV1": SchemaRegistration(model=GpuPoolShedResultV1, kind="gpu_pool.shed.result.v1"),
    # Stage 4 actuation (docs/superpowers/specs/2026-09-25-gpu-pool-stage4-durable-runs-and-actuation.md).
    "GpuActuateV1": SchemaRegistration(model=GpuActuateV1, kind="gpu_pool.actuate.v1"),
    "GpuActuateResultV1": SchemaRegistration(model=GpuActuateResultV1, kind="gpu_pool.actuate.result.v1"),
    "LlmWorkerAnnounceV1": SchemaRegistration(model=LlmWorkerAnnounceV1, kind="llm.worker.announce.v1"),
    "CuriosityTurnRequestV1": SchemaRegistration(model=CuriosityTurnRequestV1, kind="curiosity.turn.request.v1"),
    "ReadingTurnRequestV1": SchemaRegistration(model=ReadingTurnRequestV1, kind="reading.turn.request.v1"),
    "ReadingTurnResultV1": SchemaRegistration(model=ReadingTurnResultV1, kind="reading.turn.result.v1"),
    "ReverieVisualStepRequestV1": SchemaRegistration(model=ReverieVisualStepRequestV1, kind="reverie.visual.step.request.v1"),
    "DreamCarryStepRequestV1": SchemaRegistration(model=DreamCarryStepRequestV1, kind="dream.carry.step.request.v1"),
    "DreamCarryStepResultV1": SchemaRegistration(model=DreamCarryStepResultV1, kind="dream.carry.step.result.v1"),
    "ReverieVisualStepResultV1": SchemaRegistration(model=ReverieVisualStepResultV1, kind="reverie.visual.step.result.v1"),
    "CuriosityTurnResultV1": SchemaRegistration(model=CuriosityTurnResultV1, kind="curiosity.turn.result.v1"),
    "CuriosityUrgentRequestV1": SchemaRegistration(model=CuriosityUrgentRequestV1, kind=URGENT_REQUEST_KIND),
    "CuriositySelfInquiryRequestV1": SchemaRegistration(model=CuriositySelfInquiryRequestV1, kind=SELF_INQUIRY_REQUEST_KIND),
    "PrReviewClaimRequestV1": SchemaRegistration(model=PrReviewClaimRequestV1, kind=PR_REVIEW_CLAIM_REQUEST_KIND),
    "HardwareWatchIncidentV1": SchemaRegistration(model=HardwareWatchIncidentV1, kind=HARDWARE_WATCH_INCIDENT_KIND),
    "HardwareWatchReflexShedV1": SchemaRegistration(model=HardwareWatchReflexShedV1, kind=HARDWARE_WATCH_REFLEX_SHED_KIND),
    "PredictionForecastV1": SchemaRegistration(model=PredictionForecastV1, kind=PREDICTION_FORECAST_KIND),
    "PredictionSurpriseV1": SchemaRegistration(model=PredictionSurpriseV1, kind=PREDICTION_SURPRISE_KIND),
    "PredictionTurnSurpriseV1": SchemaRegistration(model=PredictionTurnSurpriseV1, kind=PREDICTION_TURN_SURPRISE_KIND),
    "PredictionJointSurpriseV1": SchemaRegistration(model=PredictionJointSurpriseV1, kind=PREDICTION_JOINT_SURPRISE_KIND),
    "PredictionStreetRhythmSurpriseV1": SchemaRegistration(
        model=PredictionStreetRhythmSurpriseV1, kind=PREDICTION_STREET_RHYTHM_SURPRISE_KIND),
    "HelpRequestV1": SchemaRegistration(
        model=HelpRequestV1,
        kind="curiosity.help.request.v1",
    ),
    "PeerBriefV1": SchemaRegistration(
        model=PeerBriefV1,
        kind="curiosity.peer.brief.v1",
    ),
    "PeerBriefConsumedV1": SchemaRegistration(
        model=PeerBriefConsumedV1,
        kind="curiosity.peer.brief.consumed.v1",
    ),
    "HopReadingV1": SchemaRegistration(model=HopReadingV1, kind=READING_KIND),
    # orion-world-model (2026-08-20, scaffold patch -- see module docstring in
    # orion/schemas/world_model.py). Only the request/prediction pair carries
    # a message kind; WorldModelFeatureGroupV1/WorldModelTrajectoryStepV1 are
    # nested payload models, so they live in `_REGISTRY` alone by design
    # (same split as VisionArtifactOutputs/VisionObject etc. in vision.py).
    "WorldModelTaskRequestPayload": SchemaRegistration(
        model=WorldModelTaskRequestPayload,
        kind="world_model.task.request",
    ),
    "WorldModelPredictionPayload": SchemaRegistration(
        model=WorldModelPredictionPayload,
        kind="world_model.prediction",
    ),
    "SystemOneAppraisalFrameV1": SchemaRegistration(
        model=SystemOneAppraisalFrameV1,
        kind="system_one.appraisal.frame.v1",
    ),
    # Unified-turn latency L4 (2026-10-06): stance context built while
    # orion-mind runs. Also in `_REGISTRY`.
    "StanceContextPrepareRequestV1": SchemaRegistration(
        model=StanceContextPrepareRequestV1,
        kind=STANCE_CONTEXT_PREPARE_REQUEST_KIND,
    ),
    "StanceContextPrepareResultV1": SchemaRegistration(
        model=StanceContextPrepareResultV1,
        kind=STANCE_CONTEXT_PREPARE_RESULT_KIND,
    ),
    # Memory episode redesign Stage 1 (2026-10-02). Also in `_REGISTRY`.
    "MemoryEpisodeClosedV1": SchemaRegistration(
        model=MemoryEpisodeClosedV1,
        kind=MEMORY_EPISODE_CLOSED_KIND,
    ),
    "SituationStateV1": SchemaRegistration(
        model=SituationStateV1,
        kind=SITUATION_STATE_KIND,
    ),
    "IdentitySightingV1": SchemaRegistration(
        model=IdentitySightingV1,
        kind=IDENTITY_SIGHTING_KIND,
    ),
    "RegulationStateV1": SchemaRegistration(
        model=RegulationStateV1,
        kind=REGULATION_STATE_KIND,
    ),
    "SettledBetV1": SchemaRegistration(
        model=SettledBetV1,
        kind=SETTLED_BET_KIND,
    ),
    "FacultyRecordV1": SchemaRegistration(
        model=FacultyRecordV1,
        kind=FACULTY_RECORD_KIND,
    ),
    "SelfMonitorStateV1": SchemaRegistration(
        model=SelfMonitorStateV1,
        kind=SELF_MONITOR_STATE_KIND,
    ),
    "PhysiologyStateV1": SchemaRegistration(
        model=PhysiologyStateV1,
        kind=PHYSIOLOGY_STATE_KIND,
    ),
    "WantV1": SchemaRegistration(
        model=WantV1,
        kind=WANT_KIND,
    ),
    "WantDecisionV1": SchemaRegistration(
        model=WantDecisionV1,
        kind=WANT_DECISION_KIND,
    ),
    "RunCapOverrideV1": SchemaRegistration(
        model=RunCapOverrideV1,
        kind=RUN_CAP_OVERRIDE_KIND,
    ),
    "PhysiologyReportV1": SchemaRegistration(
        model=PhysiologyReportV1,
        kind=PHYSIOLOGY_REPORT_KIND,
    ),
    "LlmCallUsageV1": SchemaRegistration(
        model=LlmCallUsageV1,
        kind=LLM_CALL_USAGE_KIND,
    ),
    # Personality choice (spec rev 4): bus orion:personality:choice. Also in `_REGISTRY`; the nested
    # ChoiceOptionV1 lives in `_REGISTRY` alone.
    "PersonalityChoiceV1": SchemaRegistration(
        model=PersonalityChoiceV1,
        kind=PERSONALITY_CHOICE_KIND,
    ),
    "PersonalityFrameV1": SchemaRegistration(
        model=PersonalityFrameV1,
        kind="personality.frame.v1",
    ),
    # Curiosity replica (2026-11-04 design, patch 2): the plan RPC, the model's answer, and Prime's
    # published concerns view (Redis orion:prime:concerns). Also in `_REGISTRY` above.
    "CuriosityOfferPlanRequestV1": SchemaRegistration(
        model=CuriosityOfferPlanRequestV1,
        kind=CURIOSITY_REPLICA_PLAN_REQUEST_KIND,
    ),
    "CuriosityOfferPlanResultV1": SchemaRegistration(
        model=CuriosityOfferPlanResultV1,
        kind=CURIOSITY_REPLICA_PLAN_RESULT_KIND,
    ),
    "CuriosityOfferPlanAnswerV1": SchemaRegistration(
        model=CuriosityOfferPlanAnswerV1,
        kind="curiosity.replica.plan.answer.v1",
    ),
    "PrimeConcernsViewV1": SchemaRegistration(
        model=PrimeConcernsViewV1,
        kind="prime.concerns.view.v1",
    ),
    "PrimeStretchViewV1": SchemaRegistration(
        model=PrimeStretchViewV1,
        kind="prime.stretch.view.v1",
    ),
    # Curiosity replica patch 4: the focus refusal RPC (orion-mind -> Hub), the replica's replies view (Redis
    # orion:curiosity:replica:replies, read by Prime) and the refusal written next to a regulate signal (Redis
    # orion:prime:regulate:<family> field refusal, read by the market). Also in `_REGISTRY` above.
    "CuriosityFocusRefusalRequestV1": SchemaRegistration(
        model=CuriosityFocusRefusalRequestV1,
        kind=CURIOSITY_REPLICA_FOCUS_REFUSAL_REQUEST_KIND,
    ),
    "CuriosityFocusRefusalResultV1": SchemaRegistration(
        model=CuriosityFocusRefusalResultV1,
        kind=CURIOSITY_REPLICA_FOCUS_REFUSAL_RESULT_KIND,
    ),
    "CuriosityReplicaRepliesViewV1": SchemaRegistration(
        model=CuriosityReplicaRepliesViewV1,
        kind=CURIOSITY_REPLICA_REPLIES_VIEW_KIND,
    ),
    "PrimeChargeRefusalV1": SchemaRegistration(
        model=PrimeChargeRefusalV1,
        kind="prime.regulation.refusal.v1",
    ),
    "DispositionNamingV1": SchemaRegistration(
        model=DispositionNamingV1,
        kind=PERSONALITY_NAMING_KIND,
    ),
    "DispositionNamingPacketV1": SchemaRegistration(
        model=DispositionNamingPacketV1,
        kind="personality.naming.packet.v1",
    ),
    # The day dream Patch 2 (orion/schemas/dream_day.py): the dream.day run's brief, the turn's parsed answer,
    # and one dream_day row. None rides a bus channel; registered so every contract is resolvable.
    "DreamDayBriefV1": SchemaRegistration(model=DreamDayBriefV1, kind="dream.day.brief.v1"),
    "DreamDayAnswerV1": SchemaRegistration(model=DreamDayAnswerV1, kind="dream.day.answer.v1"),
    "DreamDayV1": SchemaRegistration(model=DreamDayV1, kind="dream.day.v1"),
    "IntegrationMeasureRunBriefV1": SchemaRegistration(model=IntegrationMeasureRunBriefV1, kind="integration.measure.brief.v1"),
    "IntegrationMeasureV1": SchemaRegistration(model=IntegrationMeasureV1, kind="integration.measure.v1"),
    # Emergence graph backbone Swings 1–2 (2026-12-28). Direct Postgres; no bus channel.
    "EmergenceSightingV1": SchemaRegistration(model=EmergenceSightingV1, kind=EMERGENCE_SIGHTING_KIND),
    "EmergenceProjectorRunV1": SchemaRegistration(model=EmergenceProjectorRunV1, kind=EMERGENCE_PROJECTOR_RUN_KIND),
    "EmergenceUnlockV1": SchemaRegistration(model=EmergenceUnlockV1, kind=EMERGENCE_UNLOCK_KIND),
    "EmergenceUnlockSnapshotV1": SchemaRegistration(model=EmergenceUnlockSnapshotV1, kind=EMERGENCE_UNLOCK_SNAPSHOT_KIND),
    "EmergenceInvitationV1": SchemaRegistration(model=EmergenceInvitationV1, kind=EMERGENCE_INVITATION_KIND),
    "DockerDoorCallV1": SchemaRegistration(model=DockerDoorCallV1, kind=DOCKER_DOOR_CALL_KIND),
    "DoorFaultV1": SchemaRegistration(model=DoorFaultV1, kind=DOOR_FAULT_KIND),
    "HostReachCensusV1": SchemaRegistration(model=HostReachCensusV1, kind=HOST_REACH_CENSUS_KIND),
    "LadderWatchRunV1": SchemaRegistration(model=LadderWatchRunV1, kind=LADDER_WATCH_RUN_KIND),
    # Layer A1: one stored window of a clock. Also in `_REGISTRY`. No bus channel.
    "RhythmClockMeasureV1": SchemaRegistration(
        model=RhythmClockMeasureV1,
        kind=RHYTHM_CLOCK_MEASURE_KIND,
    ),
    "OrionProjectV1": SchemaRegistration(model=OrionProjectV1, kind=ORION_PROJECT_KIND),
    "OrionProjectIdeaV1": SchemaRegistration(model=OrionProjectIdeaV1, kind=ORION_PROJECT_IDEA_KIND),
    "OrionProjectChoiceV1": SchemaRegistration(model=OrionProjectChoiceV1, kind=ORION_PROJECT_CHOICE_KIND),
    "OrionWantEventV1": SchemaRegistration(model=OrionWantEventV1, kind=ORION_WANT_KIND),
    "MemoryUseReadingV1": SchemaRegistration(model=MemoryUseReadingV1, kind=MEMORY_USE_KIND),
    "MemoryHoldV1": SchemaRegistration(model=MemoryHoldV1, kind=MEMORY_HOLD_KIND),
    "MemoryMarkVoidV1": SchemaRegistration(model=MemoryMarkVoidV1, kind=MEMORY_MARK_VOID_KIND),
    "OrionWantTouchMarkV1": SchemaRegistration(model=OrionWantTouchMarkV1, kind=ORION_WANT_TOUCH_MARK_KIND),
    "OrionSomeoneEventV1": SchemaRegistration(model=OrionSomeoneEventV1, kind=ORION_SOMEONE_KIND),
    "OrionWithYouV1": SchemaRegistration(model=OrionWithYouV1, kind=ORION_WITH_YOU_KIND),
    "OrionWithYouEventV1": SchemaRegistration(model=OrionWithYouEventV1, kind=ORION_WITH_YOU_EVENT_KIND),
    "WithYouOpenV1": SchemaRegistration(model=WithYouOpenV1, kind="orion.with_you.open.v1"),
    "WithYouReplyV1": SchemaRegistration(model=WithYouReplyV1, kind="orion.with_you.reply.v1"),
    "WithYouDecisionV1": SchemaRegistration(model=WithYouDecisionV1, kind="orion.with_you.decision.v1"),
    # Orion's pursuits (2026-12-26). HTTP only, no bus channel.
    "PursuitActRequestV1": SchemaRegistration(model=PursuitActRequestV1, kind="orion.pursuit.act.request.v1"),
    "PursuitStepRequestV1": SchemaRegistration(model=PursuitStepRequestV1, kind="orion.pursuit.step.request.v1"),
    "PursuitTurnEndV1": SchemaRegistration(model=PursuitTurnEndV1, kind="orion.pursuit.turn_end.v1"),
    "PursuitTrailReadV1": SchemaRegistration(model=PursuitTrailReadV1, kind="orion.pursuit.trail_read.v1"),
    "PursuitAnswerV1": SchemaRegistration(model=PursuitAnswerV1, kind="orion.pursuit.answer.v1"),
    "OrionPursuitV1": SchemaRegistration(model=OrionPursuitV1, kind="orion.pursuit.v1"),
    "OrionPursuitMomentV1": SchemaRegistration(model=OrionPursuitMomentV1, kind="orion.pursuit.moment.v1"),
    "OrionPursuitStepV1": SchemaRegistration(model=OrionPursuitStepV1, kind="orion.pursuit.step.v1"),
    "OrionPursuitTurnV1": SchemaRegistration(model=OrionPursuitTurnV1, kind="orion.pursuit.turn.v1"),
    "PursuitTurnBriefV1": SchemaRegistration(model=PursuitTurnBriefV1, kind="orion.pursuit.turn_brief.v1"),
    "PursuitTrailV1": SchemaRegistration(model=PursuitTrailV1, kind="orion.pursuit.trail.v1"),
    "PursuitListV1": SchemaRegistration(model=PursuitListV1, kind="orion.pursuit.list.v1"),
    # Feeling Patch 0 (2026-12-21): offline appraisal + core-affect readout contracts. No bus channel yet.
    "FeelingFrameV1": SchemaRegistration(model=FeelingFrameV1, kind=FEELING_FRAME_KIND),
    "FeelingTransitionV1": SchemaRegistration(model=FeelingTransitionV1, kind=FEELING_TRANSITION_KIND),
    # Understanding Step 1a (2026-12-22): shadow standing picture. No bus channel.
    "ExpectationMenuItemV1": SchemaRegistration(model=ExpectationMenuItemV1, kind="mind.expectation.menu_item.v1"),
    "MindExpectationV1": SchemaRegistration(model=MindExpectationV1, kind="mind.expectation.v1"),
    "MindExpectationResultV1": SchemaRegistration(model=MindExpectationResultV1, kind="mind.expectation.result.v1"),
    "UnderstandingMissAnswerV1": SchemaRegistration(model=UnderstandingMissAnswerV1, kind="mind.understanding.miss_answer.v1"),
    "MindAnswerV1": SchemaRegistration(model=MindAnswerV1, kind=MIND_ANSWER_KIND),
    "UnderstandingVersionV1": SchemaRegistration(model=UnderstandingVersionV1, kind=UNDERSTANDING_VERSION_KIND),
    "UnderstandingMissV1": SchemaRegistration(model=UnderstandingMissV1, kind=UNDERSTANDING_MISS_KIND),
    "UnderstandingRunBriefV1": SchemaRegistration(model=UnderstandingRunBriefV1, kind="mind.understanding.brief.v1"),
    "ExplorationCommissionBriefV1": SchemaRegistration(model=ExplorationCommissionBriefV1, kind="exploration.commission.brief.v1"),
}


def resolve(schema_id: str) -> Type[BaseModel]:
    try:
        return _REGISTRY[schema_id]
    except KeyError as exc:
        raise ValueError(f"Unknown schema_id: {schema_id}") from exc

# scripts/main.py

import functools
import html
import inspect
import json
import logging
import os
import subprocess
import asyncio
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Optional
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from scripts.settings import settings
from scripts.api_routes import router as api_router
from orion.core.storage.memory_cards import apply_memory_cards_schema
from orion.memory.crystallization.repository import apply_memory_crystallizations_schema
from scripts.memory_routes import router as memory_router
from scripts.crystallization_routes import router as crystallization_router
from scripts.mind_routes import router as mind_router
from scripts.ask_routes import router as ask_router
from scripts.emergence_routes import router as emergence_router
from scripts.consult_routes import router as consult_router
from scripts.with_you_routes import router as with_you_router
from scripts.session_thread_routes import router as session_thread_router
from scripts.review_keepup_routes import router as review_keepup_router
from scripts.claude_tools_routes import router as claude_tools_router
from scripts.motion_story_routes import router as motion_story_router
from scripts.people_routes import router as people_router
from scripts.sitting_routes import router as sitting_router
from scripts.juniper_guess_routes import router as juniper_guess_router
from scripts import external_room_routes, gc_pause_log, taken_back, taken_back_routes
from orion.memory.mesh_edge import marks_are_here
from scripts.saved_pictures_routes import router as saved_pictures_router
from scripts.memory_page_routes import router as memory_page_router
from scripts.wiki_routes import router as wiki_router
from scripts.wants_routes import router as wants_router
from scripts.shown_desk import ShownDesk
from scripts.shown_routes import router as shown_router
from scripts.self_test_desk import SelfTestDesk
from scripts.self_test_routes import router as self_test_router
from scripts.wonder_routes import router as wonder_router
from scripts.mind_change_routes import router as mind_change_router
from scripts.way_round_routes import router as way_round_router
from scripts.chore_routes import router as chore_router
from scripts.projects_routes import router as projects_router
from scripts.arcs_routes import router as arcs_router
from scripts.walkway_rollup_routes import router as walkway_rollup_router
from scripts.memory_graph_routes import router as memory_graph_router
from scripts.memory_consolidation_draft_routes import router as memory_consolidation_draft_router
from scripts.concept_atlas_routes import router as concept_atlas_router
from scripts.curiosity_routes import router as curiosity_atlas_router
from scripts.curiosity_routes import _build_reader as build_curiosity_reader
from scripts.curiosity_routes import _read_schedule as read_curiosity_schedule
from scripts.graph_workbench_routes import router as graph_workbench_router
from scripts.world_pulse_read_routes import page_router as reading_page_router, router as world_pulse_read_router
from scripts.exo_exploration_routes import router as exo_exploration_router
from scripts.self_brain_routes import router as self_brain_router
from scripts.inner_sky_routes import router as inner_sky_router
from scripts.body_voyage_routes import router as body_voyage_router
from scripts.mind_atlas_routes import router as mind_atlas_router
from scripts.mind_view_routes import router as mind_view_router
from scripts.dev_universe_routes import router as dev_universe_router
from scripts.chat_attachments import router as chat_attachments_router
from scripts.hub_surface_routes import router as hub_surface_router, page_router as hub_surface_page_router
from scripts.hub_surface_routes import _engine as hub_surface_engine
from scripts.runtime_activity_routes import RuntimeActivityFeeds, router as runtime_activity_router
from scripts.prime_agenda_routes import router as prime_agenda_router
from scripts.prime_presence_routes import router as prime_presence_router
from scripts.rest_mode_routes import router as rest_mode_router
from scripts.embodiment_panel_routes import roam_panel_cache, router as embodiment_panel_router
from scripts.body_map_routes import router as body_map_router
from scripts.body_roam_routes import router as body_roam_router
from scripts.pursuit_routes import router as pursuit_router
from scripts.camera_switch_routes import router as camera_switch_router
from scripts.gpu_pool_routes import feed as gpu_pool_feed, page_router as gpu_pool_page_router, router as gpu_pool_router
from scripts.temporal_self_routes import page_router as temporal_self_page_router, router as temporal_self_router
from scripts.host_reach_census_routes import page_router as host_reach_page_router, router as host_reach_router
from scripts.body_economy_routes import router as body_economy_router
from scripts.body_move_routes import router as body_move_router
from scripts.paint_routes import make_paint_notice_loop, router as paint_router
from scripts.unanswered_chat import UnansweredChatLoop
from scripts.personality_routes import page_router as personality_page_router, router as personality_router
from orion.hub.runtime_activity import get_runtime_activity
import scripts.api_routes as api_routes_runtime
from scripts.substrate_store_warm import (
    STARTUP_CONSUMER_WAIT_SEC as _SUBSTRATE_STORE_WAIT_SEC,
    SubstrateStoreNotReadyError,
    not_ready_exception_handler as _substrate_store_not_ready_handler,
    signal_shutdown as _signal_substrate_store_shutdown,
    wait_all_ready as _wait_all_substrate_stores_ready,
)
import scripts.concept_atlas_routes as concept_atlas_routes_runtime
import scripts.vision_affect_ambient as vision_affect_ambient_runtime
import scripts.vision_frame_cache as vision_frame_cache_runtime
from scripts.websocket_handler import websocket_endpoint
from scripts.service_logs_ws import service_logs_websocket_endpoint
from scripts.biometrics_cache import BiometricsCache
from scripts.notification_cache import NotificationCache
from orion.core.bus.bus_schemas import ServiceRef
from scripts.curiosity_investigation import CuriosityInvestigation
from scripts.curiosity_urgent import urgent_request_loop
from scripts.curiosity_self_inquiry_request import self_inquiry_request_loop
from scripts.session_review_claim_request import review_claim_request_loop
from scripts.urgent_report import UrgentReporter, read_urgent_run_progress
from orion.notify.client import NotifyClient
from scripts.energy_stakes_gate import read_latest_energy_stakes
from scripts.arousal_reader import ArousalReader
from scripts.rest_drive_reader import RestDriveReader
from orion.world_pulse_read.search import ReadingSearchConfig
from orion.introspect.semantic_index import SearchConfig
from orion.world_pulse_read.concept_search import (
    ATLAS_CONCEPT_COLLECTION,
    INDEX_BATCH as ATLAS_CONCEPT_INDEX_BATCH,
    OBJECT_MIN_CENTERED_SIMILARITY as READING_OBJECT_MIN_SIMILARITY,
)
from scripts.reading_listener import ReadingListener
from scripts.retro_leisure_self_start import RetroLeisureSelfStart, build_act_gate
from scripts.curiosity_introspect_listener import CuriosityIntrospectListener
from scripts.orion_day_introspect_listener import SEARCH_COLLECTION as ORION_DAY_SEARCH_COLLECTION, OrionDayIntrospectListener
from scripts.node_history_introspect_listener import NodeHistoryIntrospectListener
from scripts.power_attribution_introspect_listener import PowerAttributionIntrospectListener
from scripts.daydream_pictures_introspect_listener import DaydreamPicturesIntrospectListener
from scripts.orion_day_correction_listener import OrionDayCorrectionListener
from scripts.self_answer_withdrawal_listener import SelfAnswerWithdrawalListener
from scripts.curiosity_focus_listener import CuriosityFocusListener
from scripts.curiosity_focus_refusal_listener import CuriosityFocusRefusalListener
from scripts.reading_turn_listener import ReadingTurnListener
from scripts.world_pulse_read_pipeline import WorldPulseReadPipeline
from scripts.world_pulse_read_stage2 import WorldPulseReadStage2Pipeline
from scripts.reading_finding_outreach import ReadingFindingOutreach
from scripts.office_reach_out import OfficeReachOut
from scripts.reading_event_wants import ReadingEventWants
from scripts.curiosity_event_wants import CuriosityEventWants
from scripts.self_monitor_questions import SelfMonitorQuestionMinter
from scripts.self_question_door import SelfQuestionDoor
from scripts.curiosity_finding_register import judge_finding as _door_judge_finding
from scripts.orion_day_mailer import OrionDayMailer
from scripts.orion_day_built import BuiltDayReader
from scripts.orion_day_order import ORION_SELF_DIR, DurableRunsClient, OrionDayOrderDesk, build_orion_day_order_router
from scripts.cortex_kickoff import CortexKickoff
from scripts.intention_order import IntentionDesk, build_intention_router
from scripts.prime_gate import PrimeGate
from scripts.prime_gate_routes import build_prime_gate_router
from scripts.letter_chore_desk import LetterChoreDesk
from scripts.endogenous_outreach import EndogenousOutreach
from orion.physiology.attention_pacing import JUNIPER_DAILY_CAP
import scripts.tension_outreach_trigger as tension_outreach_trigger
from scripts.room_claude_relay import RoomClaudeRelay
from scripts.consult_tickets import ConsultTicketFiler, GitHubIssues
from scripts.consult_loop import ConsultLoop, make_priors_reader, make_self_monitor_reader
from scripts.session_pr_backfill import GitHubPrReader, PrBackfill
from scripts.session_roundup_loop import GitHubCommenter, SessionRoundupLoop
from scripts.arcs_roundup_loop import ArcsRoundupLoop
from scripts.harness_step_relay import HarnessStepRelay
from scripts.signals_inspect_cache import SignalsInspectCache
from scripts.cognition_trace_cache import CognitionTraceCache
from scripts.embodiment_outcome_cache import EmbodimentOutcomeCache
from scripts.physical_body_presence import (
    physical_body_presence,
    router as physical_body_router,
)

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_service_chassis import ChassisConfig, HeartbeatOnly
from scripts.bus_clients.cortex_client import CortexGatewayClient
from scripts.bus_clients.tts_client import TTSClient


# ───────────────────────────────────────────────────────────────
# 🪵 Logging Setup
# ───────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("orion-hub")
SERVICE_ROOT = Path(__file__).resolve().parents[1]
TEMPLATES_DIR = SERVICE_ROOT / "templates"
STATIC_DIR = SERVICE_ROOT / "static"


def _discover_git_sha() -> str:
    """Best-effort git SHA discovery for cache-bust tokens when env vars are absent."""
    repo_root = SERVICE_ROOT.parent.parent
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
        return (result.stdout or "").strip()
    except Exception:
        return ""


def _ui_asset_mtime_token() -> str:
    """Best-effort mtime token so uncommitted UI edits bust browser caches.

    Globs rather than naming files. The previous hardcoded four-file list
    silently excluded every other module the template loads -- confirmed
    2026-08-14 when an edit to memory-crystallization-ui.js produced no new ?v=,
    so a browser with the old file cached would keep running it. A list like
    that goes stale on the exact patch that needed it, and the failure is
    invisible: the server is serving new code, the browser just never asks for
    it.

    rglob, not glob("js/*.js"): a first pass at this fix still missed
    static/js/vendor/ and every template except index.html, which is the same
    bug one directory down. Templates are globbed too because the standalone
    pages (causal_geometry, concept_atlas, substrate, substrate_atlas) are
    served with the same token. sorted() keeps the token stable for a given set
    of mtimes.
    """
    candidates = [
        *sorted(STATIC_DIR.rglob("*.js")),
        *sorted(STATIC_DIR.rglob("*.css")),
        *sorted(TEMPLATES_DIR.glob("*.html")),
    ]
    mtimes: list[int] = []
    for path in candidates:
        try:
            mtimes.append(int(path.stat().st_mtime))
        except Exception:
            continue
    return str(max(mtimes)) if mtimes else ""


def build_hub_ui_asset_version() -> str:
    """Build an explicit cache-busting token for Hub static assets."""
    explicit = os.getenv("HUB_UI_BUILD")
    build_id = os.getenv("BUILD_ID")
    git_sha = os.getenv("GIT_SHA") or os.getenv("SOURCE_COMMIT")
    discovered_git_sha = _discover_git_sha()
    build_ts = os.getenv("BUILD_TIMESTAMP")
    service_version = settings.SERVICE_VERSION
    mtime_token = _ui_asset_mtime_token()

    # CI/build ids identify a build, but volume-mounted static/ can change without
    # a new image. Append the max mtime of key UI files so each Hub restart (and
    # any template reload) can surface a new ?v= for script tags.
    for candidate in (explicit, build_id, git_sha, build_ts):
        value = str(candidate or "").strip()
        if value:
            if mtime_token:
                return f"{value}-{mtime_token}"
            return value
    # For local/dev paths, include mtime token so restarts pick up UI edits.
    if discovered_git_sha and mtime_token:
        return f"{discovered_git_sha}-{mtime_token}"
    if discovered_git_sha:
        return discovered_git_sha
    if service_version and mtime_token:
        return f"{service_version}-{mtime_token}"
    if service_version:
        return service_version
    return "dev"


def _memory_store_banner(*, pool_ok: bool, dsn_configured: bool) -> tuple[str, str, str]:
    if pool_ok:
        return (
            "true",
            "border-emerald-800/60 bg-emerald-950/30 text-emerald-100",
            "Memory store connected. Operator curation and /api/memory/* are available.",
        )
    if not dsn_configured:
        return (
            "false",
            "border-amber-800/60 bg-amber-950/40 text-amber-100",
            (
                "Memory store unavailable: RECALL_PG_DSN is not set. "
                "Set it to your conjourney Postgres URL (same DB recall uses), then restart Hub."
            ),
        )
    return (
        "false",
        "border-amber-800/60 bg-amber-950/40 text-amber-100",
        (
            "Memory store unavailable: RECALL_PG_DSN is set but Postgres did not open a pool. "
            "Check Hub logs, credentials, and database reachability."
        ),
    )


def render_hub_index_html(*, memory_pool_ok: bool | None = None) -> str:
    """Render Hub index.html from disk so volume-mounted template edits apply without stale cache."""
    try:
        rendered = (TEMPLATES_DIR / "index.html").read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.error("CRITICAL: 'templates/index.html' not found.")
        return "<html><body><h1>UI template missing</h1></body></html>"

    ui_asset_version = build_hub_ui_asset_version()
    rendered = rendered.replace("{{NOTIFY_TOAST_SECONDS}}", str(settings.NOTIFY_TOAST_SECONDS))
    rendered = rendered.replace("{{HUB_UI_ASSET_VERSION}}", ui_asset_version)

    from scripts.memory_graph_suggest_timeout import hub_client_fetch_timeout_ms

    mg_escalation = bool(getattr(settings, "MEMORY_GRAPH_SUGGEST_ENABLE_ESCALATION", True))
    hub_cfg = {
        "apiBaseOverride": settings.HUB_API_BASE_OVERRIDE or "",
        "wsBaseOverride": settings.HUB_WS_BASE_OVERRIDE or "",
        "autoDefaultEnabled": bool(settings.HUB_AUTO_DEFAULT_ENABLED),
        "aitownEnabled": bool(getattr(settings, "HUB_AITOWN_ENABLED", False)),
        "devUniverseUrl": str(getattr(settings, "HUB_DEV_UNIVERSE_URL", "") or "").rstrip("/"),
        "worldPulseFixtureRunEnabled": bool(settings.WORLD_PULSE_UI_FIXTURE_RUN_ENABLED),
        "memoryGraphSuggestFetchTimeoutMs": hub_client_fetch_timeout_ms(
            settings, escalation_enabled=mg_escalation
        ),
    }
    rendered = rendered.replace("{{HUB_CFG}}", json.dumps(hub_cfg))

    from scripts.aitown_ui import render_aitown_tab_blocks

    aitown_nav, aitown_panel = render_aitown_tab_blocks(settings)
    rendered = rendered.replace("{{HUB_AITOWN_TAB_NAV}}", aitown_nav)
    rendered = rendered.replace("{{HUB_AITOWN_PANEL}}", aitown_panel)

    from scripts.api_routes import resolve_hub_autonomy_subject_display

    rendered = rendered.replace(
        "{{HUB_AUTONOMY_SUBJECT_DISPLAY}}",
        resolve_hub_autonomy_subject_display(),
    )

    if "{{HUB_MEMORY_STORE_READY}}" in rendered:
        if memory_pool_ok is None:
            memory_pool_ok = False
        dsn_configured = bool(str(getattr(settings, "RECALL_PG_DSN", "") or "").strip())
        ready, banner_class, banner_text = _memory_store_banner(
            pool_ok=memory_pool_ok,
            dsn_configured=dsn_configured,
        )
        rendered = rendered.replace("{{HUB_MEMORY_STORE_READY}}", ready)
        rendered = rendered.replace("{{HUB_MEMORY_STORE_BANNER_CLASS}}", banner_class)
        rendered = rendered.replace("{{HUB_MEMORY_STORE_BANNER_TEXT}}", html.escape(banner_text))

    return rendered


# ───────────────────────────────────────────────────────────────
# 🌐 FastAPI App & Shared Service Handles
# ───────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.SERVICE_NAME,
    version=settings.SERVICE_VERSION,
)

# A route that touches a concept graph store still loading in the background
# (scripts/substrate_store_warm.py) answers 503 with the reason.
app.add_exception_handler(SubstrateStoreNotReadyError, _substrate_store_not_ready_handler)

# These are populated on startup and imported by other modules:
bus: Optional[OrionBusAsync] = None
rpc_bus: Optional[OrionBusAsync] = None
# RPC-health snapshot publish loop (RPC_HEALTH_PUBLISH_ENABLED); see _start_rpc_health_publish.
_rpc_health_task: Optional[asyncio.Task] = None
_rpc_health_stop: asyncio.Event = asyncio.Event()


def _start_rpc_health_publish() -> None:
    """Drain Hub's forked RPC bus (where hub->harness-governor `governor:<mode>` hops and
    Hub's rpc_request() calls are recorded) onto orion:rpc_health:snapshot. The main
    `bus` is folded in hop-only (per-hop stats, pooled untouched) because some callers
    fall back to it (`harness_rpc_bus=rpc_bus or bus`)."""
    global _rpc_health_task
    if not settings.RPC_HEALTH_PUBLISH_ENABLED or rpc_bus is None or _rpc_health_task is not None:
        return
    from orion.core.bus.bus_schemas import ServiceRef as _ServiceRef
    from orion.core.bus.rpc_health_publish import rpc_health_publish_loop

    _rpc_health_stop.clear()
    _rpc_health_task = asyncio.create_task(
        rpc_health_publish_loop(
            bus_getter=lambda: rpc_bus,
            service=settings.SERVICE_NAME,
            node=settings.NODE_NAME,
            instance="main",
            source=_ServiceRef(
                name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION, node=settings.NODE_NAME
            ),
            interval_sec=float(settings.RPC_HEALTH_PUBLISH_INTERVAL_SEC),
            stop_event=_rpc_health_stop,
            include_channel_latency=bool(settings.RPC_HEALTH_CHANNEL_LATENCY_ENABLED),
            hop_only_bus_getters=[lambda: bus],
        ),
        name="rpc-health-publish",
    )
    logger.info(
        "rpc_health_publish_started interval=%ss channel=orion:rpc_health:snapshot channel_latency=%s",
        settings.RPC_HEALTH_PUBLISH_INTERVAL_SEC,
        settings.RPC_HEALTH_CHANNEL_LATENCY_ENABLED,
    )


async def _stop_rpc_health_publish() -> None:
    global _rpc_health_task
    if _rpc_health_task is None:
        return
    _rpc_health_stop.set()
    try:
        await asyncio.wait_for(_rpc_health_task, timeout=5.0)
    except Exception:
        _rpc_health_task.cancel()
    _rpc_health_task = None
cortex_client: Optional[CortexGatewayClient] = None
tts_client: Optional[TTSClient] = None
html_content: str = "<html><body><h1>Error loading UI</h1></body></html>"
biometrics_cache: Optional[BiometricsCache] = None
notification_cache: Optional[NotificationCache] = None

endogenous_outreach: Optional[EndogenousOutreach] = None
collapse_mirror_chat_reply_handler = None
curiosity_investigation: Optional[CuriosityInvestigation] = None
reading_listener = None
retro_leisure_self_start = None
curiosity_introspect_listener = None
orion_day_introspect_listener = None
node_history_introspect_listener = None
power_attribution_introspect_listener = None
daydream_pictures_introspect_listener = None
orion_day_correction_listener = None
self_answer_withdrawal_listener = None
curiosity_focus_listener = None
curiosity_focus_refusal_listener = None
reading_turn_listener = None
world_pulse_read_pipeline: Optional[WorldPulseReadPipeline] = None
world_pulse_read_stage2: Optional[WorldPulseReadStage2Pipeline] = None
reading_finding_outreach: Optional[ReadingFindingOutreach] = None
office_reach_out: Optional[OfficeReachOut] = None
# Game company patch 3: Orion's lines while a person plays (scripts/retro_commentary.py). The websocket handler
# reads it to yield a running line when a person speaks and to give game-page turns their frames.
retro_commentary = None
reading_event_wants: Optional[ReadingEventWants] = None
curiosity_event_wants: Optional[CuriosityEventWants] = None
self_monitor_question_minter: Optional[SelfMonitorQuestionMinter] = None
self_question_door: Optional[SelfQuestionDoor] = None
orion_day_mailer: Optional[OrionDayMailer] = None
paint_notice_loop = None
unanswered_chat_loop = None
room_claude_relay: Optional[RoomClaudeRelay] = None
consult_loop: Optional[ConsultLoop] = None
with_you_loop_started = False
session_roundup_loop: Optional[SessionRoundupLoop] = None
arcs_roundup_loop: Optional[ArcsRoundupLoop] = None
runtime_activity_feeds: Optional[RuntimeActivityFeeds] = None
harness_step_relay: Optional[HarnessStepRelay] = None
signals_inspect_cache: Optional[SignalsInspectCache] = None
cognition_trace_cache: Optional[CognitionTraceCache] = None
embodiment_outcome_cache: Optional[EmbodimentOutcomeCache] = None
presence_state: Optional["PresenceState"] = None
presence_context_store: Optional["PresenceContextStore"] = None
substrate_autonomy_task: Optional[asyncio.Task] = None
substrate_review_task: Optional[asyncio.Task] = None
substrate_topic_foundry_scheduler_task: Optional[asyncio.Task] = None
substrate_concept_seed_task: Optional[asyncio.Task] = None
affect_ambient_loop_task: Optional[asyncio.Task] = None
heartbeat_chassis: Optional[HeartbeatOnly] = None


def build_heartbeat_chassis() -> HeartbeatOnly:
    """Own, independent bus connection publishing SystemHealthV1 to orion:system:health
    every HEARTBEAT_INTERVAL_SEC. Deliberately separate from `bus` above (Hub's main
    RPC/cache bus) so this pilot-5 rollout (see
    docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md) cannot
    interfere with Hub's existing bus lifecycle."""
    return HeartbeatOnly(
        ChassisConfig(
            service_name=settings.SERVICE_NAME,
            service_version=settings.SERVICE_VERSION,
            node_name=settings.NODE_NAME,
            bus_url=settings.ORION_BUS_URL,
            bus_enabled=settings.ORION_BUS_ENABLED,
            heartbeat_interval_sec=settings.HEARTBEAT_INTERVAL_SEC,
        )
    )


class PresenceState:
    def __init__(self) -> None:
        self.active_connections = 0
        self.last_seen: Optional[datetime] = None

    def connected(self) -> None:
        self.active_connections += 1
        self.last_seen = datetime.now(timezone.utc)

    def disconnected(self) -> None:
        self.active_connections = max(0, self.active_connections - 1)
        self.last_seen = datetime.now(timezone.utc)

    def heartbeat(self) -> None:
        self.last_seen = datetime.now(timezone.utc)

    def snapshot(self) -> dict:
        return {
            "active": self.active_connections > 0,
            "active_connections": self.active_connections,
            "last_seen": self.last_seen.isoformat() if self.last_seen else None,
        }


class PresenceContextStore:
    def __init__(self, *, ttl_seconds: int = 14400) -> None:
        self.ttl_seconds = max(60, int(ttl_seconds))
        self._store: dict[str, tuple[datetime, dict]] = {}

    def get(self, session_key: str) -> dict | None:
        item = self._store.get(session_key)
        if not item:
            return None
        expires_at, payload = item
        if datetime.now(timezone.utc) > expires_at:
            self._store.pop(session_key, None)
            return None
        return payload

    def set(self, session_key: str, payload: dict) -> dict:
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=self.ttl_seconds)
        normalized = dict(payload or {})
        normalized.setdefault("submitted_at", datetime.now(timezone.utc).isoformat())
        normalized["expires_at"] = expires_at.isoformat()
        self._store[session_key] = (expires_at, normalized)
        return normalized

    def clear(self, session_key: str) -> None:
        self._store.pop(session_key, None)


class HubStaticFiles(StaticFiles):
    """Static responses are revalidated to avoid stale Hub JS when operators refresh."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


# ───────────────────────────────────────────────────────────────
# 🚀 Startup Initialization
# ───────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    """
    Initializes all shared services at application startup.
    OrionBus + Clients + UI template.
    """
    global reading_turn_listener, reading_listener, retro_leisure_self_start, curiosity_introspect_listener, orion_day_introspect_listener, orion_day_correction_listener, self_answer_withdrawal_listener, curiosity_focus_listener, curiosity_focus_refusal_listener, node_history_introspect_listener, power_attribution_introspect_listener, daydream_pictures_introspect_listener, bus, rpc_bus, cortex_client, tts_client, html_content, biometrics_cache, notification_cache, endogenous_outreach, collapse_mirror_chat_reply_handler, curiosity_investigation, world_pulse_read_pipeline, world_pulse_read_stage2, reading_finding_outreach, office_reach_out, retro_commentary, reading_event_wants, curiosity_event_wants, self_monitor_question_minter, self_question_door, orion_day_mailer, paint_notice_loop, unanswered_chat_loop, room_claude_relay, consult_loop, with_you_loop_started, session_roundup_loop, arcs_roundup_loop, harness_step_relay, signals_inspect_cache, cognition_trace_cache, embodiment_outcome_cache, presence_state, presence_context_store, substrate_autonomy_task, substrate_review_task, substrate_topic_foundry_scheduler_task, substrate_concept_seed_task, affect_ambient_loop_task, heartbeat_chassis, runtime_activity_feeds

    app.state.gc_watch = gc_pause_log.install()

    # ------------------------------------------------------------
    # Bus-native SystemHealthV1 heartbeat (pilot-5 rollout, see
    # docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md).
    # Own bus connection, independent of Hub's main `bus`/`rpc_bus` below.
    # ------------------------------------------------------------
    # Advertise that this process reads the assertion-core graph shapes, so the referent/
    # assertion projectors' readiness gate can open. Background thread; never blocks or raises.
    from orion.substrate.reader_capability import advertise_at_startup

    advertise_at_startup()
    try:
        from orion.memory.mesh_edge import wiki_read_probe

        probe = wiki_read_probe()
        if "readable=0" in probe:
            logger.warning("%s", probe)
        else:
            logger.info("%s", probe)
    except Exception as exc:  # never block Hub boot; a send still holds if the folder is unreadable
        logger.warning("mesh_edge_wiki_probe readable=0 err=%s", type(exc).__name__)
    try:
        heartbeat_chassis = build_heartbeat_chassis()
        await heartbeat_chassis.start_background()
        logger.info(
            "system_health_heartbeat_started service=%s interval_sec=%s",
            settings.SERVICE_NAME,
            settings.HEARTBEAT_INTERVAL_SEC,
        )
    except Exception as exc:
        logger.warning("system_health_heartbeat_start_failed error=%s", exc)
        heartbeat_chassis = None

    # ------------------------------------------------------------
    # Orion Bus Initialization
    # ------------------------------------------------------------
    # Orion plays Zelda (section F): co-play session ends (Lane B scripts/retro_routes.py
    # emit_session_end) -> memory export. Needs only the memory pool, so registered whatever the bus
    # state. The handoff's hub.retro_coplay play act opens at its start (emit_session_start) and closes
    # on export; with no bus neither is published.
    from scripts.retro_memory_export import make_session_end_sink, make_session_start_sink

    app.state.retro_session_end_sink = make_session_end_sink(
        pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
        bus_provider=lambda: bus,
    )
    app.state.retro_session_start_sink = make_session_start_sink(bus_provider=lambda: bus)
    if settings.ORION_BUS_ENABLED:
        try:
            logger.info(f"Connecting OrionBus → {settings.ORION_BUS_URL}")
            # Use the new OrionBus API (client instead of redis)
            bus = OrionBusAsync(
                settings.ORION_BUS_URL,
                enabled=settings.ORION_BUS_ENABLED,
            )
            await bus.connect()
            logger.info("OrionBusAsync connection established successfully.")

            # Every "orion" mode chat turn builds its situation brief in this
            # process (orion.hub.turn_orchestrator ->
            # build_situation_for_ctx), which reads Redis-backed stores that
            # each need this process's bus bound. Until 2026-09-25 only the
            # affect store was bound here, so the conversation-phase read was
            # always unbound: every unified turn said "Conversation phase:
            # unknown" and never recorded the user's turn. Same helper
            # orion-cortex-exec calls -- see orion/situational/state_buses.py
            # (bound just below, once the RPC fork exists).
            #
            # Outbound RPC uses a forked bus + worker so long-lived Hub subscribers
            # (trace/biometrics caches) cannot steal gateway/TTS/embedding replies.
            from orion.core.bus.rpc_fork import fork_rpc_client

            rpc_bus = await fork_rpc_client(bus)
            # Bound after the fork so the runtime line's GPU pool state read (an RPC, stage 6.3)
            # rides rpc_bus; the Redis-backed stores stay on the main bus.
            from orion.situational.state_buses import bind_situation_state_buses

            bind_situation_state_buses(bus, rpc_bus=rpc_bus)
            cortex_client = CortexGatewayClient(rpc_bus)
            tts_client = TTSClient(rpc_bus)
            logger.info("Bus Clients initialized (Hub RPC on forked bus).")
            _start_rpc_health_publish()

            # Biometrics cache (singleton)
            biometrics_cache = BiometricsCache(
                enabled=settings.BIOMETRICS_ENABLED,
                stale_after_sec=settings.BIOMETRICS_STALE_AFTER_SEC,
                no_signal_after_sec=settings.BIOMETRICS_NO_SIGNAL_AFTER_SEC,
                role_weights_json=settings.BIOMETRICS_ROLE_WEIGHTS_JSON,
            )
            await biometrics_cache.start(bus)

            # Latest-frame-per-stream cache for the Vision panel's "Carbon
            # (live)" option -- see scripts/vision_frame_cache.py module
            # docstring. Module-level singleton (same pattern as
            # vision_affect_ambient.state), not instantiated-in-main.py like
            # biometrics_cache above, so api_routes.py can read it directly.
            vision_frame_cache_runtime.cache = vision_frame_cache_runtime.VisionFrameCache(
                enabled=settings.VISION_FRAME_CACHE_ENABLED,
                stream_ids={
                    s.strip()
                    for s in settings.VISION_FRAME_CACHE_STREAM_IDS.split(",")
                    if s.strip()
                },
                channel=settings.VISION_FRAME_CHANNEL,
            )
            await vision_frame_cache_runtime.cache.start(bus)

            notification_cache = NotificationCache(
                max_items=settings.NOTIFY_IN_APP_MAX,
                channel=settings.NOTIFY_IN_APP_CHANNEL,
            )
            if settings.NOTIFY_IN_APP_ENABLED:
                await notification_cache.start(bus)

            # Orion speaks first, on a real trigger (2026-08-16 -- see
            # scripts/tension_outreach_trigger.py). Off unless explicitly
            # enabled -- see scripts/endogenous_outreach.py for the safety gates.
            # min_run_length is operator-tunable (settings.py's own comment on
            # HUB_ENDOGENOUS_OUTREACH_MIN_RUN_LENGTH explains why); everything
            # else about the trigger's internals stays fixed.
            endogenous_outreach = EndogenousOutreach(
                enabled=settings.HUB_ENDOGENOUS_OUTREACH_ENABLED,
                tick_interval_sec=settings.HUB_ENDOGENOUS_OUTREACH_TICK_SEC,
                min_cooldown_sec=settings.HUB_ENDOGENOUS_OUTREACH_MIN_COOLDOWN_SEC,
                recent_chat_sec=settings.HUB_ENDOGENOUS_OUTREACH_RECENT_CHAT_SEC,
                # Personality read-back (scripts/personality_cue_reader.py, spec rev 2).
                personality_cue_enabled=settings.HUB_PERSONALITY_CUE_ENABLED,
                durable_runs_url=settings.HUB_CURIOSITY_DURABLE_RUNS_URL,
                # Orion's rest drive: stretch the cooldown while tired (scripts/rest_drive_reader.py).
                rest_drive_reader=RestDriveReader(
                    enabled=settings.HUB_ENDOGENOUS_OUTREACH_REST_DRIVE_ENABLED,
                    multiplier=settings.HUB_ENDOGENOUS_OUTREACH_REST_DRIVE_COOLDOWN_MULTIPLIER,
                    max_age_sec=settings.ORION_REST_DRIVE_MAX_AGE_SEC,
                    name="outreach",
                ),
                # Orion's arousal: strained refuses a background outreach (scripts/arousal_reader.py).
                arousal_reader=ArousalReader(
                    enabled=settings.HUB_ENDOGENOUS_OUTREACH_AROUSAL_ENABLED,
                    max_age_sec=settings.ORION_REGULATION_READER_MAX_AGE_SEC,
                    name="outreach",
                ),
                # Strain report door: one message per long strained episode (scripts/strain_report.py).
                strain_report_enabled=settings.ENDOGENOUS_OUTREACH_STRAIN_REPORT_ENABLED,
                strain_report_min_episode_sec=settings.ENDOGENOUS_OUTREACH_STRAIN_REPORT_MIN_EPISODE_SEC,
                strain_report_timezone=settings.ORION_SITUATION_TIMEZONE,
                # The choice point: Orion picks among the tick's topics, or says nothing.
                choice_enabled=settings.HUB_ENDOGENOUS_OUTREACH_CHOICE_ENABLED,
                choice_max_options=settings.HUB_ENDOGENOUS_OUTREACH_CHOICE_MAX_OPTIONS,
                daydream_image=settings.ORION_OUTREACH_DAYDREAM_IMAGE,
                daily_cap=JUNIPER_DAILY_CAP,
                quiet_start_hour=settings.HUB_ENDOGENOUS_OUTREACH_QUIET_START_HOUR,
                quiet_end_hour=settings.HUB_ENDOGENOUS_OUTREACH_QUIET_END_HOUR,
                timeout_sec=settings.HUB_ENDOGENOUS_OUTREACH_TIMEOUT_SEC,
                agent_lane_timeout_sec=settings.HUB_ENDOGENOUS_OUTREACH_AGENT_LANE_TIMEOUT_SEC,
                notify_channel=settings.NOTIFY_IN_APP_CHANNEL,
                fallback_session_id=settings.HUB_ENDOGENOUS_OUTREACH_FALLBACK_SESSION_ID,
                timezone_name=settings.HUB_ENDOGENOUS_OUTREACH_TZ,
                trigger_evaluator=functools.partial(
                    tension_outreach_trigger.current_run,
                    min_run_length=settings.HUB_ENDOGENOUS_OUTREACH_MIN_RUN_LENGTH,
                ),
            )
            # Outreach is durable through orion-notify (notify_requests row,
            # open until Juniper dismisses it in the tray). No client when
            # NOTIFY_BASE_URL is unset: outreach then publishes in-app only.
            if settings.NOTIFY_BASE_URL:
                endogenous_outreach.notify_client = NotifyClient(
                    settings.NOTIFY_BASE_URL, settings.NOTIFY_API_TOKEN or None, timeout=5
                )
            # 2026-08-19: generation now goes through the real
            # orion.hub.turn_orchestrator.execute_unified_turn pipeline (see
            # endogenous_outreach.py's own docstring), the same
            # harness-governed path `websocket_handler.py` uses for a real
            # client_mode == "orion" turn -- not the bare CortexGatewayClient
            # call this used before. harness_rpc_bus mirrors that call
            # site's own `harness_rpc_bus=rpc_bus or bus` convention.
            await endogenous_outreach.start(bus, harness_rpc_bus=rpc_bus)

            # Orion notices what Juniper has been talking about, and goes and
            # finds out why (2026-08-26). Same lifecycle and the same real
            # unified-turn pipeline as outreach above -- see
            # scripts/curiosity_investigation.py for why this is a Hub loop and
            # not a service (the harness RPC worker and several module bus
            # binds live in THIS event loop; a standalone process times out).
            # What Orion set for the start of their own runs (`dig shown`). Off: every run is a usual one, and one
            # that begins while Orion has something set says that it is not in force.
            shown_desk = ShownDesk(pool_provider=lambda: getattr(app.state, "memory_pg_pool", None), on=settings.HUB_CURIOSITY_SHOWN_CHOICE_ENABLED)
            if settings.HUB_CURIOSITY_SHOWN_CHOICE_ENABLED:
                app.state.shown_desk = shown_desk
                await app.state.shown_desk.start()
            # Orion's tests on their own mind (`dig self-test`). Off: no desk, and no run is in a test.
            if settings.HUB_SELF_TESTS_ENABLED:
                app.state.self_test_desk = SelfTestDesk(pool_provider=lambda: getattr(app.state, "memory_pg_pool", None))
                await app.state.self_test_desk.start()
            # Last known words and changes of mind (`dig belief`). Off: no desk, nothing is compared or stored.
            if settings.WAY_ROUND_CHANGES_ENABLED:
                from orion.hub import live_turns as _turns_now
                from scripts.mind_changes import MindChangeDesk

                app.state.mind_change_desk = MindChangeDesk(
                    reader=build_curiosity_reader(), pool_provider=lambda: getattr(app.state, "memory_pg_pool", None))
                _turns_now.on_ended(app.state.mind_change_desk.turns.turn_ended)
            curiosity_investigation = CuriosityInvestigation(
                shown_desk=shown_desk,
                self_test_desk=getattr(app.state, "self_test_desk", None),
                enabled=settings.HUB_CURIOSITY_INVESTIGATION_ENABLED,
                tick_interval_sec=settings.HUB_CURIOSITY_INVESTIGATION_TICK_SEC,
                min_cooldown_sec=settings.HUB_CURIOSITY_INVESTIGATION_MIN_COOLDOWN_SEC,
                daily_cap=settings.HUB_CURIOSITY_INVESTIGATION_DAILY_CAP,
                window_start_hour=settings.HUB_CURIOSITY_INVESTIGATION_WINDOW_START_HOUR,
                window_end_hour=settings.HUB_CURIOSITY_INVESTIGATION_WINDOW_END_HOUR,
                timeout_sec=settings.HUB_CURIOSITY_INVESTIGATION_TIMEOUT_SEC,
                session_id=settings.HUB_CURIOSITY_INVESTIGATION_SESSION_ID,
                # Off the lane Juniper types into. See the setting's own
                # comment in app/settings.py for why `harness` and `chat` are
                # the same physical worker and `agent` is not.
                llm_route=settings.HUB_CURIOSITY_INVESTIGATION_LLM_ROUTE,
                crystallization_sample=settings.HUB_CURIOSITY_INVESTIGATION_CONCEPT_SAMPLE,
                relation_sample=settings.HUB_CURIOSITY_INVESTIGATION_RELATION_SAMPLE,
                timezone_name=settings.HUB_ENDOGENOUS_OUTREACH_TZ,
                street_stream_ids=tuple(
                    s.strip()
                    for s in (settings.HUB_CURIOSITY_STREET_STREAM_IDS or "").split(",")
                    if s.strip()
                ),
                # Every camera (room, then street) as "YOUR EYES" in the
                # self-inquiry prompt -- the same streams and staleness gate
                # the situation brief's "Your cameras" line uses.
                camera_stream_ids=tuple(
                    s.strip()
                    for s in (
                        f"{settings.ORION_SITUATION_PERCEPTION_STREAM_IDS or ''},"
                        f"{settings.ORION_SITUATION_STREET_STREAM_IDS or ''}"
                    ).split(",")
                    if s.strip()
                ),
                camera_street_stream_ids=tuple(
                    s.strip()
                    for s in (settings.ORION_SITUATION_STREET_STREAM_IDS or "").split(",")
                    if s.strip()
                ),
                camera_timezone=settings.ORION_SITUATION_TIMEZONE,
                camera_live_max_age_sec=float(settings.ORION_SITUATION_PERCEPTION_MAX_AGE_SECONDS),
                # The same asyncpg pool crystallization_routes.py reads. Passed
                # as a callable rather than a value because the pool is created
                # later in startup than this construction.
                pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                source_ref=ServiceRef(
                    name=settings.SERVICE_NAME,
                    version=settings.SERVICE_VERSION,
                    node=settings.NODE_NAME,
                ),
                # Orion's own graph. Hub reads it back read-only and asserts
                # the FalkorDB ACL that lets Orion write it -- see
                # orion/curiosity/acl.py for why that assert is still needed now
                # that FalkorDB keeps its logins on disk.
                graph_host=settings.HUB_CURIOSITY_GRAPH_HOST,
                graph_port=settings.HUB_CURIOSITY_GRAPH_PORT,
                graph_own=settings.HUB_CURIOSITY_GRAPH_OWN,
                graph_atlas=settings.HUB_CURIOSITY_GRAPH_ATLAS,
                graph_user=settings.HUB_CURIOSITY_GRAPH_ORION_USER,
                graph_password=settings.HUB_CURIOSITY_GRAPH_ORION_PASSWORD,
                hub_url=settings.HUB_CURIOSITY_SANDBOX_HUB_URL,
                prior_sample=settings.HUB_CURIOSITY_PRIOR_SAMPLE,
                prior_coverage_slots=settings.HUB_CURIOSITY_PRIOR_COVERAGE_SLOTS,
                reverie_focus_version=(
                    "v1" if settings.HUB_CURIOSITY_FOCUS_ENABLED and settings.ORION_REVERIE_FOCUS_MAX_PER_DAY > 0
                    else None
                ),
                stale_prior_tests=settings.HUB_CURIOSITY_STALE_PRIOR_TESTS,
                spend_log_enabled=settings.HUB_CURIOSITY_SPEND_LOG_ENABLED,
                self_inquiry_outcomes_enabled=settings.HUB_CURIOSITY_SELF_INQUIRY_OUTCOMES_ENABLED,
                finding_register_enabled=settings.HUB_CURIOSITY_FINDING_REGISTER_ENABLED,
                finding_register_embed_url=settings.HUB_CURIOSITY_SEARCH_EMBED_URL,
                self_question_door_enabled=settings.CURIOSITY_SELF_QUESTION_DOOR_ENABLED,
                llm_intake_channel=settings.CHANNEL_LLM_INTAKE,
                llm_gateway_service=settings.LLM_GATEWAY_SERVICE_NAME,
                value_order_enabled=settings.HUB_CURIOSITY_VALUE_ORDER_ENABLED,
                value_order_propensity=settings.HUB_CURIOSITY_VALUE_ORDER_PROPENSITY,
                replica_arm_enabled=settings.HUB_CURIOSITY_REPLICA_ARM_ENABLED,
                replica_arm_propensity=settings.HUB_CURIOSITY_REPLICA_ARM_PROPENSITY,
                replica_plan_deadline_sec=settings.HUB_CURIOSITY_REPLICA_PLAN_DEADLINE_SEC,
                yield_window=settings.HUB_CURIOSITY_YIELD_WINDOW,
                yield_pseudo_tests=settings.HUB_CURIOSITY_YIELD_PSEUDO_TESTS,
                # Energy as a stake (default off): reads the latest
                # energy_stakes_snapshot row sql-writer persists.
                energy_stakes_enabled=settings.ORION_ENERGY_STAKES_ENABLED,
                energy_stakes_reader=lambda: read_latest_energy_stakes(os.getenv("DATABASE_URL", "").strip()),
                energy_stakes_max_age_sec=settings.ORION_ENERGY_STAKES_MAX_AGE_SEC,
                rest_drive_reader=RestDriveReader(
                    enabled=settings.HUB_CURIOSITY_REST_DRIVE_ENABLED,
                    multiplier=settings.HUB_CURIOSITY_REST_DRIVE_COOLDOWN_MULTIPLIER,
                    max_age_sec=settings.ORION_REST_DRIVE_MAX_AGE_SEC,
                    name="curiosity",
                ),
                # Orion's arousal (scripts/arousal_reader.py): one GET per tick, two lines.
                arousal_reader=ArousalReader(
                    enabled=(
                        settings.HUB_CURIOSITY_AROUSAL_ENABLED
                        or settings.HUB_CURIOSITY_SELF_INQUIRY_AROUSAL_ENABLED
                    ),
                    max_age_sec=settings.ORION_REGULATION_READER_MAX_AGE_SEC,
                    name="curiosity",
                ),
                arousal_pacing_enabled=settings.HUB_CURIOSITY_AROUSAL_ENABLED,
                arousal_engaged_cooldown_multiplier=settings.HUB_CURIOSITY_AROUSAL_ENGAGED_COOLDOWN_MULTIPLIER,
                arousal_self_inquiry_enabled=settings.HUB_CURIOSITY_SELF_INQUIRY_AROUSAL_ENABLED,
                max_hops=settings.HUB_CURIOSITY_MAX_HOPS,
                pg_readonly_role=settings.HUB_CURIOSITY_PG_READONLY_ROLE,
                # A finding Orion judges worth saying goes through a SECOND
                # turn (its own stance gate). Schedule gates (quiet hours /
                # daily cap / cooldown) are skipped for Door-A; turn_in_flight
                # still blocks. Read through a callable because
                # `endogenous_outreach` is a module global reassigned above.
                outreach_enabled=settings.HUB_CURIOSITY_OUTREACH_ENABLED,
                contractor_peer_enabled=settings.HUB_CURIOSITY_CONTRACTOR_PEER_ENABLED,
                dream_hypotheses_enabled=settings.HUB_CURIOSITY_DREAM_HYPOTHESES_ENABLED,
                dream_hypotheses_per_run=settings.HUB_CURIOSITY_DREAM_HYPOTHESES_PER_RUN,
                orion_day_corrections_enabled=settings.HUB_CURIOSITY_ORION_DAY_CORRECTIONS_ENABLED,
                focus_enabled=settings.HUB_CURIOSITY_FOCUS_ENABLED,
                ask_juniper_enabled=settings.HUB_CURIOSITY_ASK_JUNIPER_ENABLED,
                kickoff_via_cortex=settings.HUB_CURIOSITY_KICKOFF_VIA_CORTEX,
                durable_admission_enabled=settings.HUB_CURIOSITY_DURABLE_ADMISSION_ENABLED,
                chat_durable_enabled=settings.HUB_CHAT_DURABLE_ENABLED,
                max_queued_investigations=settings.HUB_CURIOSITY_MAX_QUEUED_INVESTIGATIONS,
                # Door-A's release-outreach call goes to the same orion-durable-runs the
                # reading loop submits to (one service, one base URL).
                durable_runs_url=settings.HUB_CURIOSITY_DURABLE_RUNS_URL,
                temporal_self_fact_enabled=settings.HUB_CURIOSITY_TEMPORAL_SELF_FACT_ENABLED,
                personality_cue_enabled=settings.HUB_PERSONALITY_CUE_ENABLED,
                now_enabled=settings.HUB_CURIOSITY_NOW_ENABLED,
                # The self-inquiry line: own budget, same loop. See the
                # settings' own comment and orion/curiosity/self_inquiry.py.
                self_inquiry_enabled=settings.HUB_CURIOSITY_SELF_INQUIRY_ENABLED,
                self_inquiry_daily_cap=settings.HUB_CURIOSITY_SELF_INQUIRY_DAILY_CAP,
                self_inquiry_min_cooldown_sec=settings.HUB_CURIOSITY_SELF_INQUIRY_MIN_COOLDOWN_SEC,
                self_lived_weight=settings.HUB_CURIOSITY_SELF_LIVED_WEIGHT,
                self_pinned_floor_days=settings.HUB_CURIOSITY_SELF_PINNED_FLOOR_DAYS,
                voice_mirror_enabled=settings.HUB_CURIOSITY_VOICE_MIRROR_ENABLED,
                self_now_enabled=settings.HUB_CURIOSITY_SELF_NOW_ENABLED,
                look_back_in_story=settings.LOOK_BACK_IN_STORY,
                mind_changes=getattr(app.state, "mind_change_desk", None),
                mind_changes_in_story=settings.WAY_ROUND_IN_STORY_ENABLED,
                felt_in_story=settings.FELT_IN_STORY,
                wonder_enabled=settings.HUB_CURIOSITY_WONDER_ENABLED,
                wonder_daily_cap=settings.HUB_CURIOSITY_WONDER_DAILY_CAP,
                wonder_min_cooldown_sec=settings.HUB_CURIOSITY_WONDER_MIN_COOLDOWN_SEC,
                self_showing_enabled=settings.HUB_CURIOSITY_SELF_SHOWING_ENABLED,
                self_naming_enabled=settings.HUB_CURIOSITY_SELF_NAMING_ENABLED,
                self_naming_daily_cap=settings.HUB_CURIOSITY_SELF_NAMING_DAILY_CAP,
                self_gist_enabled=settings.HUB_CURIOSITY_SELF_GIST_ENABLED,
                sandbox_repo_root=settings.HUB_CURIOSITY_SANDBOX_REPO_ROOT,
                # The self-sense eval line: own budget, same loop. See
                # scripts/curiosity_investigation.py's own comment on
                # `tick_self_sense_eval`.
                self_sense_eval_enabled=settings.HUB_CURIOSITY_SELF_SENSE_EVAL_ENABLED,
                self_sense_eval_daily_cap=settings.HUB_CURIOSITY_SELF_SENSE_EVAL_DAILY_CAP,
                self_sense_eval_min_cooldown_sec=settings.HUB_CURIOSITY_SELF_SENSE_EVAL_MIN_COOLDOWN_SEC,
                cortex_request_channel=settings.CORTEX_ORCH_REQUEST_CHANNEL,
                cortex_result_prefix=settings.CORTEX_ORCH_RESULT_PREFIX,
                outreach_provider=lambda: endogenous_outreach,
                # Liveness only. Without this the loop cannot reach Hub's own
                # soft-ceiling extension and a long turn is killed mid-run --
                # see curiosity_investigation._generate.
                step_relay_provider=lambda: harness_step_relay,
                urgent_enabled=settings.HUB_CURIOSITY_URGENT_ENABLED,
                urgent_turn_timeout_sec=settings.HUB_CURIOSITY_URGENT_TURN_TIMEOUT_SEC,
                urgent_timeout_sec=settings.HUB_CURIOSITY_URGENT_TIMEOUT_SEC,
                held_turn_finalize_reserve_sec=settings.HUB_CURIOSITY_HELD_TURN_FINALIZE_RESERVE_SEC,
            )
            # Every urgent run ends in a critical Hub + email notice (final,
            # failed, INCOMPLETE, or not investigated) -- scripts/urgent_report.py.
            # Set before start(): the run-state listener start() launches may
            # already deliver an urgent terminal.
            curiosity_investigation.urgent_reporter = UrgentReporter(
                notify=NotifyClient(settings.NOTIFY_BASE_URL, settings.NOTIFY_API_TOKEN or None),
                redis=getattr(bus, "redis", None),
                settings=settings,
                run_state_reader=lambda run_id: read_urgent_run_progress(
                    getattr(app.state, "memory_pg_pool", None), run_id
                ),
                release_open_key=curiosity_investigation.release_urgent_open_key_for,
            )
            await curiosity_investigation.start(bus, harness_rpc_bus=rpc_bus)
            # Wonder living-it hands publish a want or a concern on Hub's bus. The routes read this.
            app.state.curiosity = curiosity_investigation
            # Urgent runs: the Hub button and the hardware watcher both publish on
            # orion:curiosity:urgent:request. Cancelled by curiosity_investigation.stop().
            if settings.HUB_CURIOSITY_URGENT_ENABLED and curiosity_investigation.enabled:
                curiosity_investigation.urgent_listener_task = asyncio.create_task(
                    urgent_request_loop(bus, curiosity_investigation)
                )
            # "Reflect on yourself" (cortex-orch's self_review workflow) asks for one
            # self-inquiry turn on orion:curiosity:self_inquiry:request. Same gate as the
            # self-inquiry line itself. Cancelled by curiosity_investigation.stop().
            if curiosity_investigation.enabled and curiosity_investigation.self_inquiry_enabled:
                curiosity_investigation.self_inquiry_request_listener_task = asyncio.create_task(
                    self_inquiry_request_loop(bus, curiosity_investigation)
                )

            # World-pulse Stage 1 concept-read. Same lifecycle and the same
            # real unified-turn pipeline as curiosity above, isolated Wallet A
            # Redis keys. Default enabled=False — deploy is opt-in.
            mind_list = None
            if settings.WAY_ROUND_SEATS_ENABLED:
                from scripts.way_round_lists import reading_list

                mind_list = reading_list(lambda: getattr(app.state, "memory_pg_pool", None),
                                         lambda: getattr(curiosity_investigation, "_reader", None))
            world_pulse_read_pipeline = WorldPulseReadPipeline(
                mind_list=mind_list,
                durable_url=settings.HUB_READING_DURABLE_URL,
                enabled=settings.HUB_WORLD_PULSE_READ_ENABLED,
                tick_interval_sec=settings.HUB_WORLD_PULSE_READ_TICK_SEC,
                window_start_hour=settings.HUB_WORLD_PULSE_READ_WINDOW_START_HOUR,
                window_end_hour=settings.HUB_WORLD_PULSE_READ_WINDOW_END_HOUR,
                timeout_sec=settings.HUB_WORLD_PULSE_READ_TIMEOUT_SEC,
                session_id=settings.HUB_WORLD_PULSE_READ_SESSION_ID,
                llm_route=settings.HUB_WORLD_PULSE_READ_LLM_ROUTE,
                timezone_name=settings.HUB_ENDOGENOUS_OUTREACH_TZ,
                max_attempts=settings.HUB_WORLD_PULSE_READ_MAX_ATTEMPTS,
                max_in_flight=settings.HUB_WORLD_PULSE_READ_MAX_IN_FLIGHT,
                digest_item_max_age_days=settings.HUB_WORLD_PULSE_READ_DIGEST_ITEM_MAX_AGE_DAYS,
                pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                source_ref=ServiceRef(
                    name=settings.SERVICE_NAME,
                    version=settings.SERVICE_VERSION,
                    node=settings.NODE_NAME,
                ),
                step_relay_provider=lambda: harness_step_relay,
                # Same Orion Concept Atlas store curiosity / topic-foundry /
                # atlas routes already use. Callable so we never build a
                # second orphan store.
                store_provider=concept_atlas_routes_runtime._get_substrate_store,
            )
            reading_turn_listener = ReadingTurnListener(
                world_pulse_read_pipeline._source_ref, lambda: harness_step_relay,
            )
            await reading_turn_listener.start(bus, rpc_bus)
            await world_pulse_read_pipeline.start(bus, harness_rpc_bus=rpc_bus)
            reading_listener = ReadingListener(
                pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                source_ref=world_pulse_read_pipeline._source_ref,
                search=ReadingSearchConfig(
                    chroma_url=settings.HUB_READING_SEARCH_CHROMA_URL,
                    embed_url=settings.HUB_READING_SEARCH_EMBED_URL,
                    collection=settings.HUB_READING_SEARCH_COLLECTION,
                    min_similarity=settings.HUB_READING_SEARCH_MIN_SIMILARITY,
                    index_interval_sec=settings.HUB_READING_SEARCH_INDEX_INTERVAL_SEC,
                    index_batch=settings.HUB_READING_SEARCH_INDEX_BATCH,
                ),
                documents=settings.reading_document_policy(),
            )
            await reading_listener.start(bus)
            # Orion plays Zelda (section E): Hub's own leisure timer (ladder retirement PR 1). Each
            # tick bids, then asks scripts/retro_leisure.py's gate (imported per tick; missing ->
            # `runner_unavailable`, never a fake session). Session end -> scripts/retro_memory_export.py.
            retro_leisure_self_start = RetroLeisureSelfStart(
                config_provider=lambda: settings,
                pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                tick_sec=float(settings.RETRO_LEISURE_SELF_START_TICK_SEC),
                enabled=bool(settings.RETRO_LEISURE_SELF_START_ENABLED),
                gate=build_act_gate(settings, pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                                    loop=asyncio.get_running_loop()),
            )
            await retro_leisure_self_start.begin(bus)
            # orion-introspect `curiosity` tool: the Curiosity tab's own run
            # join, same pool and the same graph reader the routes build.
            curiosity_introspect_listener = CuriosityIntrospectListener(
                pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                reader_provider=build_curiosity_reader,
                source_ref=world_pulse_read_pipeline._source_ref,
                search=SearchConfig(
                    chroma_url=settings.HUB_CURIOSITY_SEARCH_CHROMA_URL,
                    embed_url=settings.HUB_CURIOSITY_SEARCH_EMBED_URL,
                    collection=settings.HUB_CURIOSITY_SEARCH_COLLECTION,
                    min_similarity=settings.HUB_CURIOSITY_SEARCH_MIN_SIMILARITY,
                    index_interval_sec=settings.HUB_CURIOSITY_SEARCH_INDEX_INTERVAL_SEC,
                    index_batch=settings.HUB_CURIOSITY_SEARCH_INDEX_BATCH,
                ),
            )
            await curiosity_introspect_listener.start(bus)
            # orion-introspect `orion_day` tool: Orion rereads their own Orion's Day
            # letters. Same pool; search shares the curiosity search's Chroma, embedder
            # and floor, in its own collection.
            orion_day_introspect_listener = OrionDayIntrospectListener(
                pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                source_ref=world_pulse_read_pipeline._source_ref,
                search=SearchConfig(
                    chroma_url=settings.HUB_CURIOSITY_SEARCH_CHROMA_URL,
                    embed_url=settings.HUB_CURIOSITY_SEARCH_EMBED_URL,
                    collection=ORION_DAY_SEARCH_COLLECTION,
                    min_similarity=settings.HUB_CURIOSITY_SEARCH_MIN_SIMILARITY,
                    index_interval_sec=settings.HUB_CURIOSITY_SEARCH_INDEX_INTERVAL_SEC,
                    index_batch=settings.HUB_CURIOSITY_SEARCH_INDEX_BATCH,
                ),
            )
            await orion_day_introspect_listener.start(bus)
            # orion-introspect `record_correction` tool: one orion_day_correction row per
            # agreed correction. Reads Orion's graph (same reader as the curiosity tool) only
            # to check prior ids exist; never writes it.
            orion_day_correction_listener = OrionDayCorrectionListener(
                pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                reader_provider=build_curiosity_reader,
                source_ref=world_pulse_read_pipeline._source_ref,
            )
            await orion_day_correction_listener.start(bus)
            # orion-introspect `withdraw_self_answer` tool: Orion takes back an answer to who they are.
            self_answer_withdrawal_listener = SelfAnswerWithdrawalListener(
                pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                source_ref=world_pulse_read_pipeline._source_ref,
            )
            await self_answer_withdrawal_listener.start(bus)
            # orion-introspect `queue_curiosity_focus` tool: one pending question for the next
            # regular investigate run (orion/curiosity/focus.py). Postgres only; never the graph.
            curiosity_focus_listener = CuriosityFocusListener(
                pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                source_ref=world_pulse_read_pipeline._source_ref,
                enabled=settings.HUB_CURIOSITY_FOCUS_ENABLED,
                schedule_provider=read_curiosity_schedule,
                reverie_daily_cap=settings.ORION_REVERIE_FOCUS_MAX_PER_DAY,
            )
            await curiosity_focus_listener.start(bus)
            # The curiosity replica's focus refusals (orion-mind; design 2026-11-04 section 9): refuse a
            # pending focus PRIME queued, with a reason. Never Juniper's focus (orion/curiosity/focus.py).
            curiosity_focus_refusal_listener = CuriosityFocusRefusalListener(
                pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                source_ref=world_pulse_read_pipeline._source_ref,
                enabled=settings.HUB_CURIOSITY_FOCUS_ENABLED,
            )
            await curiosity_focus_refusal_listener.start(bus)
            # orion-introspect `node_history` tool: a substrate node's prediction-error
            # readings over a window, from substrate_node_prediction_error_history.
            node_history_introspect_listener = NodeHistoryIntrospectListener(
                pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                source_ref=world_pulse_read_pipeline._source_ref,
            )
            await node_history_introspect_listener.start(bus)
            # orion-introspect `power_attribution` tool (heat archaeology): where each machine's
            # watts went and since when, attributed to workloads. Read-only.
            power_attribution_introspect_listener = PowerAttributionIntrospectListener(
                pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                source_ref=world_pulse_read_pipeline._source_ref,
            )
            await power_attribution_introspect_listener.start(bus)
            # orion-introspect `daydream_pictures` tool: find an old daydream picture, open it for the
            # turn that asks, and show it under that turn's reply (issue #5432).
            daydream_pictures_introspect_listener = DaydreamPicturesIntrospectListener(
                pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                source_ref=world_pulse_read_pipeline._source_ref,
                image_dir=settings.REVERIE_VISUAL_STORAGE_DIR,
            )
            await daydream_pictures_introspect_listener.start(bus)

            world_pulse_read_stage2 = WorldPulseReadStage2Pipeline(
                mind_list=mind_list,
                resonance={"graph_url": settings.FALKORDB_URI, "lane": settings.HUB_READING_RESONANCE_LANE,
                           "max_tokens": settings.HUB_READING_RESONANCE_MAX_TOKENS}
                    if settings.HUB_READING_RESONANCE_ENABLED else None,
                durable_url=settings.HUB_READING_DURABLE_URL,
                enabled=settings.HUB_WORLD_PULSE_READ_STAGE2_ENABLED,
                tick_interval_sec=settings.HUB_WORLD_PULSE_READ_STAGE2_TICK_SEC,
                window_start_hour=settings.HUB_WORLD_PULSE_READ_STAGE2_WINDOW_START_HOUR,
                window_end_hour=settings.HUB_WORLD_PULSE_READ_STAGE2_WINDOW_END_HOUR,
                timeout_sec=settings.HUB_WORLD_PULSE_READ_STAGE2_TIMEOUT_SEC,
                session_id=settings.HUB_WORLD_PULSE_READ_STAGE2_SESSION_ID,
                llm_route=settings.HUB_WORLD_PULSE_READ_STAGE2_LLM_ROUTE,
                timezone_name=settings.HUB_ENDOGENOUS_OUTREACH_TZ,
                max_round_trips=settings.HUB_WORLD_PULSE_READ_STAGE2_MAX_ROUND_TRIPS,
                max_attempts=settings.HUB_WORLD_PULSE_READ_MAX_ATTEMPTS,
                max_in_flight=settings.HUB_WORLD_PULSE_READ_MAX_IN_FLIGHT,
                wallet_a_window_start_hour=settings.HUB_WORLD_PULSE_READ_WINDOW_START_HOUR,
                wallet_a_window_end_hour=settings.HUB_WORLD_PULSE_READ_WINDOW_END_HOUR,
                pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                source_ref=ServiceRef(
                    name=settings.SERVICE_NAME,
                    version=settings.SERVICE_VERSION,
                    node=settings.NODE_NAME,
                ),
                step_relay_provider=lambda: harness_step_relay,
                store_provider=concept_atlas_routes_runtime._get_substrate_store,
                assertions_enabled=settings.HUB_WORLD_PULSE_READ_ASSERTIONS_ENABLED,
                meaning_target_links=settings.HUB_WORLD_PULSE_READ_MEANING_TARGET_LINKS_ENABLED,
                choice_enabled=settings.HUB_WORLD_PULSE_READ_CHOICE_ENABLED,
                # Claim objects by meaning: reading search's Chroma + embedder, own
                # collection (orion/world_pulse_read/concept_search.py). Empty URLs = off.
                concept_search=SearchConfig(
                    chroma_url=settings.HUB_READING_SEARCH_CHROMA_URL,
                    embed_url=settings.HUB_READING_SEARCH_EMBED_URL,
                    collection=ATLAS_CONCEPT_COLLECTION,
                    min_similarity=READING_OBJECT_MIN_SIMILARITY,
                    index_interval_sec=settings.HUB_READING_SEARCH_INDEX_INTERVAL_SEC,
                    index_batch=ATLAS_CONCEPT_INDEX_BATCH,
                ),
            )
            await world_pulse_read_stage2.start(bus, harness_rpc_bus=rpc_bus)

            # Orion tells Juniper when a read changed them (link made / belief moved), one
            # message per read, through the endogenous outreach path above. No daily cap or
            # cooldown for this kind; the gates that protect Juniper's moment stay.
            try:
                from orion.world_pulse_read.findings import prior_lookup_from_reader

                reading_finding_outreach = ReadingFindingOutreach(
                    resonance_timezone=settings.HUB_ENDOGENOUS_OUTREACH_TZ,
                    resonance_share_enabled=settings.HUB_READING_RESONANCE_SHARE_ENABLED,
                    resonance_daily_max=settings.HUB_READING_RESONANCE_DAILY_MAX,
                    enabled=settings.HUB_READING_FINDING_OUTREACH_ENABLED,
                    pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                    outreach_provider=lambda: endogenous_outreach,
                    prior_lookup=prior_lookup_from_reader(build_curiosity_reader),
                    tick_interval_sec=settings.HUB_READING_FINDING_OUTREACH_TICK_SEC,
                    lookback_hours=settings.HUB_READING_FINDING_OUTREACH_LOOKBACK_HOURS,
                    max_attempts=settings.HUB_READING_FINDING_OUTREACH_MAX_ATTEMPTS,
                    min_spacing_sec=settings.HUB_READING_FINDING_OUTREACH_MIN_SPACING_SEC,
                )
                await reading_finding_outreach.start()
                # Reads waiting to be told are also topics at the tick's choice point.
                if endogenous_outreach is not None and reading_finding_outreach.enabled:
                    endogenous_outreach.topic_sources.append(reading_finding_outreach.outreach_topics)
            except Exception:  # noqa: BLE001 -- never blocks Hub boot
                logger.exception("reading_finding_outreach_start_failed")

            # People Juniper named, seen in a new way, and chat threads that went quiet after Orion's
            # question: two more topic kinds at the tick's choice point (scripts/outreach_world_topics.py).
            try:
                if endogenous_outreach is not None and endogenous_outreach.choice_enabled:
                    from scripts.outreach_world_topics import chat_thread_source, people_source

                    _topic_pool = lambda: getattr(app.state, "memory_pg_pool", None)  # noqa: E731
                    if settings.HUB_ENDOGENOUS_OUTREACH_PEOPLE_TOPICS_ENABLED:
                        endogenous_outreach.topic_sources.append(
                            people_source(_topic_pool, tz_name=settings.HUB_ENDOGENOUS_OUTREACH_TZ))
                    if settings.HUB_ENDOGENOUS_OUTREACH_CHAT_THREAD_TOPICS_ENABLED:
                        endogenous_outreach.topic_sources.append(
                            chat_thread_source(_topic_pool, tz_name=settings.HUB_ENDOGENOUS_OUTREACH_TZ))
            except Exception:  # noqa: BLE001 -- never blocks Hub boot
                logger.exception("outreach_world_topics_start_failed")

            # Each finished read posts an event want into the body economy (attention as the want
            # competition, patch 2): salience = the links it made, as a percentile of 30 days of reads.
            try:
                reading_event_wants = ReadingEventWants(
                    enabled=settings.HUB_READING_EVENT_WANTS_ENABLED,
                    pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                    tick_interval_sec=settings.HUB_READING_EVENT_WANTS_TICK_SEC,
                    lookback_sec=settings.HUB_READING_EVENT_WANTS_LOOKBACK_SEC,
                )
                await reading_event_wants.start()
            except Exception:  # noqa: BLE001 -- never blocks Hub boot
                logger.exception("reading_event_wants_start_failed")

            # Each new philosophical curiosity finding in the top tenth by novelty posts an event want
            # (curiosity event wants step 3): salience = novelty, as a percentile of 30 days of findings.
            try:
                curiosity_event_wants = CuriosityEventWants(
                    enabled=settings.HUB_CURIOSITY_EVENT_WANTS_ENABLED,
                    pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                    tick_interval_sec=settings.HUB_CURIOSITY_EVENT_WANTS_TICK_SEC,
                    lookback_sec=settings.HUB_CURIOSITY_EVENT_WANTS_LOOKBACK_SEC,
                )
                await curiosity_event_wants.start()
            except Exception:  # noqa: BLE001 -- never blocks Hub boot
                logger.exception("curiosity_event_wants_start_failed")

            # Office camera design step C: each office visit with a story gets Orion's attention (a
            # perception.office event want) and ONE curious Hub chat message, through the same outreach path.
            try:
                office_reach_out = OfficeReachOut(
                    reach_out_enabled=settings.HUB_OFFICE_REACH_OUT_ENABLED,
                    event_wants_enabled=settings.HUB_OFFICE_EVENT_WANTS_ENABLED,
                    pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                    outreach_provider=lambda: endogenous_outreach,
                    tick_interval_sec=settings.HUB_OFFICE_REACH_OUT_TICK_SEC,
                    lookback_hours=settings.HUB_OFFICE_REACH_OUT_LOOKBACK_HOURS,
                    min_entries=settings.HUB_OFFICE_REACH_OUT_MIN_ENTRIES,
                    min_minutes=settings.HUB_OFFICE_REACH_OUT_MIN_MINUTES,
                    max_attempts=settings.HUB_OFFICE_REACH_OUT_MAX_ATTEMPTS,
                    timezone_name=settings.HUB_ENDOGENOUS_OUTREACH_TZ,
                )
                await office_reach_out.start()
            except Exception:  # noqa: BLE001 -- never blocks Hub boot
                logger.exception("office_reach_out_start_failed")
            # Game company patch 3 (docs/superpowers/specs/2026-11-16-game-company-watch-and-commentary-design.md
            # sections 4-6, 8): a funded hub.retro_commentary bid runs a real unified turn through the outreach door,
            # at the priority of a system GPU hold, and the line reaches the game page's strip.
            try:
                from scripts.retro_commentary import CommentaryService

                retro_commentary = CommentaryService(
                    settings,
                    bus_provider=lambda: bus,
                    pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                    outreach_provider=lambda: endogenous_outreach,
                )
                await retro_commentary.start()
            except Exception:  # noqa: BLE001 -- never blocks Hub boot
                logger.exception("retro_commentary_start_failed")
            # Self-monitor E2 (rung 6): a faculty newly held broken/unreliable mints ONE self-question
            # into curiosity_self_questions (minted_by='orion'), once per status episode.
            try:
                self_monitor_question_minter = SelfMonitorQuestionMinter(
                    enabled=settings.SELF_MONITOR_QUESTIONS_ENABLED,
                    redis_provider=lambda: bus.redis if bus is not None else None,
                    pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                    tick_interval_sec=settings.SELF_MONITOR_QUESTIONS_TICK_SEC,
                )
                await self_monitor_question_minter.start()
            except Exception:  # noqa: BLE001 -- never blocks Hub boot
                logger.exception("self_monitor_questions_start_failed")
            # The self-question door (spec 2026-11-25 self-reflection drift): Orion-written self-questions
            # are held until the finding-register judge, on the curiosity lane's own route, labels them.
            try:
                _door_route = settings.HUB_CURIOSITY_INVESTIGATION_LLM_ROUTE or "agent"
                _door_source = ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION,
                                          node=settings.NODE_NAME)

                async def _door_judge(question: str, answer: str):
                    return await _door_judge_finding(
                        bus, intake_channel=settings.CORTEX_ORCH_REQUEST_CHANNEL,
                        gateway_service=settings.LLM_GATEWAY_SERVICE_NAME, source_ref=_door_source,
                        route=_door_route, question=question, answer=answer)

                self_question_door = SelfQuestionDoor(
                    enabled=settings.CURIOSITY_SELF_QUESTION_DOOR_ENABLED,
                    pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                    judge=_door_judge,
                    tick_interval_sec=settings.CURIOSITY_SELF_QUESTION_DOOR_TICK_SEC,
                    max_attempts=settings.CURIOSITY_SELF_QUESTION_DOOR_MAX_ATTEMPTS,
                )
                await self_question_door.start()
            except Exception:  # noqa: BLE001 -- never blocks Hub boot
                logger.exception("self_question_door_start_failed")


            # Claude as a third room participant. Hub only publishes the
            # invite and relays the reply -- orion-room-companion owns the
            # credential and the subprocess.
            room_claude_relay = RoomClaudeRelay(
                request_channel=settings.CHANNEL_ROOM_CLAUDE_REQUEST,
                utterance_channel=settings.CHANNEL_ROOM_CLAUDE_UTTERANCE,
                participant_name=settings.HUB_ROOM_CLAUDE_PARTICIPANT_NAME,
                service_name=settings.SERVICE_NAME,
                service_version=settings.SERVICE_VERSION,
                node_name=settings.NODE_NAME,
                enabled=settings.HUB_ROOM_CLAUDE_ENABLED,
            )
            await room_claude_relay.start(bus)

            # Consults: Orion takes plumbing questions to Claude before Juniper
            # (scripts/consult_loop.py). Claude's turns ride the room relay above.
            try:
                consult_loop = ConsultLoop(
                    # Orion's turns are durable runs served by curiosity's turn-request loop, which runs
                    # only with investigation + cortex kickoff on: without it no consult turn is served.
                    enabled=(settings.HUB_CONSULT_ENABLED and settings.HUB_ROOM_CLAUDE_ENABLED
                             and settings.HUB_CURIOSITY_INVESTIGATION_ENABLED
                             and settings.HUB_CURIOSITY_KICKOFF_VIA_CORTEX),
                    pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                    durable_client=DurableRunsClient(settings.HUB_CONSULT_DURABLE_URL),
                    relay_provider=lambda: room_claude_relay,
                    notify_client=NotifyClient(
                        settings.NOTIFY_BASE_URL,
                        settings.NOTIFY_API_TOKEN or None,
                        timeout=settings.HUB_CONSULT_NOTIFY_TIMEOUT_SEC,
                    ) if settings.NOTIFY_BASE_URL else None,
                    connections_provider=room_claude_relay.connections,
                    self_monitor_reader=make_self_monitor_reader(lambda: bus.redis if bus is not None else None),
                    priors_reader=make_priors_reader(lambda: getattr(curiosity_investigation, "_reader", None)),
                    claude_limit_channel=settings.CHANNEL_CLAUDE_LIMIT,
                    tick_sec=settings.HUB_CONSULT_TICK_SEC,
                    max_turns=settings.HUB_CONSULT_MAX_TURNS,
                    weekly_brief_cap=settings.HUB_CONSULT_WEEKLY_BRIEF_CAP,
                    claude_timeout_sec=settings.HUB_CONSULT_CLAUDE_TIMEOUT_SEC,
                    orion_timeout_sec=settings.HUB_CONSULT_ORION_TIMEOUT_SEC,
                    source_max_age_hours=settings.HUB_CONSULT_SOURCE_MAX_AGE_HOURS,
                    source_service=settings.SERVICE_NAME,
                    # Her yes, or "Needs discussion", becomes an issue on the repo the round-up posts to.
                    ticket_filer=ConsultTicketFiler(GitHubIssues(settings.HUB_SESSION_ROUNDUP_GITHUB_REPO)),
                )
                if consult_loop.enabled:
                    room_claude_relay.consult_handler = consult_loop.on_claude_utterance
                    if curiosity_investigation is not None:
                        curiosity_investigation.consult_provider = lambda: consult_loop
                await consult_loop.start(bus)
            except Exception:  # noqa: BLE001 -- never blocks Hub boot
                logger.exception("consult_loop_start_failed")

            try:
                from orion.with_you.turn import set_pool_provider
                from scripts import with_you_loop

                set_pool_provider(lambda: getattr(app.state, "memory_pg_pool", None))
                with_you_loop.configure(
                    connections_provider=room_claude_relay.connections,
                    pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                    enabled=lambda: bool(getattr(settings, "ORION_WITH_YOU_ENABLED", True)),
                )
                await with_you_loop.start()
                with_you_loop_started = True
            except Exception:  # noqa: BLE001 -- never blocks Hub boot
                logger.exception("with_you_loop_start_failed")

            # Session threads: coding sessions write to Orion; Orion asks questions once an hour
            # (scripts/session_roundup_loop.py). The object is built even when the round-up is off,
            # so intake still stores a message and its receipt says Orion will not read it yet.
            try:
                session_roundup_loop = SessionRoundupLoop(
                    # Orion's round-up turn is a durable run served by curiosity's turn-request loop,
                    # like a consult turn: without it no round-up turn is served.
                    enabled=(settings.HUB_SESSION_ROUNDUP_ENABLED
                             and settings.HUB_CURIOSITY_INVESTIGATION_ENABLED
                             and settings.HUB_CURIOSITY_KICKOFF_VIA_CORTEX),
                    pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
                    durable_client=DurableRunsClient(settings.HUB_SESSION_ROUNDUP_DURABLE_URL),
                    connections_provider=room_claude_relay.connections,
                    commenter=GitHubCommenter(settings.HUB_SESSION_ROUNDUP_GITHUB_REPO),
                    pr_comments=settings.HUB_SESSION_ROUNDUP_PR_COMMENTS,
                    orion_pr_fix_enabled=settings.HUB_ORION_PR_FIX_ENABLED,
                    interval_sec=settings.HUB_SESSION_ROUNDUP_INTERVAL_SEC,
                    tick_sec=settings.HUB_SESSION_ROUNDUP_TICK_SEC,
                    max_concurrent=settings.HUB_SESSION_ROUNDUP_MAX_CONCURRENT,
                    orion_timeout_sec=settings.HUB_SESSION_ROUNDUP_ORION_TIMEOUT_SEC,
                    run_deadline_sec=settings.HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC,
                    prompt_max_chars=settings.HUB_SESSION_ROUNDUP_PROMPT_MAX_CHARS,
                    tz_name=settings.HUB_SESSION_ROUNDUP_TZ,
                    review_brief_enabled=settings.BODY_CHANGE_REVIEW_BRIEF_ENABLED,
                    # A PR thread's diff is refreshed to the PR's head at round time (issue #4021).
                    diff_reader=GitHubPrReader(settings.HUB_SESSION_ROUNDUP_GITHUB_REPO),
                    # Only for the prompt's "about N minutes of working time" line.
                    finalize_reserve_sec=settings.HUB_CURIOSITY_HELD_TURN_FINALIZE_RESERVE_SEC,
                    # A PR whose hook never reached Hub still gets a thread (issue #4062).
                    backfill=PrBackfill(
                        reader=GitHubPrReader(settings.HUB_SESSION_ROUNDUP_GITHUB_REPO),
                        enabled=settings.HUB_SESSION_PR_BACKFILL_ENABLED,
                        interval_sec=settings.HUB_SESSION_PR_BACKFILL_INTERVAL_SEC,
                        max_per_run=settings.HUB_SESSION_PR_BACKFILL_MAX_PER_RUN,
                        merged_hours=settings.HUB_SESSION_PR_BACKFILL_MERGED_HOURS,
                        open_max_age_days=settings.HUB_SESSION_PR_BACKFILL_OPEN_MAX_AGE_DAYS,
                    ),
                )
                await session_roundup_loop.start()
                session_roundup_loop.review_claim_listener_task = asyncio.create_task(
                    review_claim_request_loop(bus, session_roundup_loop)
                )
            except Exception:  # noqa: BLE001 -- never blocks Hub boot
                logger.exception("session_roundup_loop_start_failed")

            harness_step_relay = HarnessStepRelay(
                channel=settings.CHANNEL_HARNESS_RUN_STEP,
                draft_preview_channel=(
                    settings.CHANNEL_HARNESS_RUN_DRAFT_PREVIEW
                    if settings.HUB_UNIFIED_DRAFT_FIRST_ENABLED
                    else None
                ),
                last_seen_ttl_sec=settings.HUB_HARNESS_STEP_RELAY_LIVENESS_TTL_SEC,
                last_seen_max_entries=settings.HUB_HARNESS_STEP_RELAY_LIVENESS_MAX_ENTRIES,
            )
            await harness_step_relay.start(bus)

            # After harness_step_relay: collapse replies need the same Soft-HUD
            # step fanout as typed chat, and a long enough wall timeout for
            # Thought + harness (live 2026-09-14: 120s cancelled mid-turn).
            from scripts.collapse_mirror_chat_reply import CollapseMirrorChatReplyHandler

            collapse_mirror_chat_reply_handler = CollapseMirrorChatReplyHandler(
                outreach=endogenous_outreach,
                bus=bus,
                channel=settings.COLLAPSE_MIRROR_CHAT_REPLY_CHANNEL,
                turn_timeout_sec=float(
                    settings.HUB_COLLAPSE_MIRROR_CHAT_REPLY_TIMEOUT_SEC
                ),
                harness_step_relay=harness_step_relay,
            )
            await collapse_mirror_chat_reply_handler.start(bus)

            if settings.HUB_RUNTIME_ACTIVITY_ENABLED:
                runtime_activity_feeds = RuntimeActivityFeeds(
                    activity=get_runtime_activity(),
                    poll_sec=settings.HUB_RUNTIME_ACTIVITY_GATEWAY_POLL_SEC,
                    engine_factory=hub_surface_engine,
                    pool_feed=gpu_pool_feed,
                )
                await runtime_activity_feeds.start()

            sic: Optional[SignalsInspectCache] = None
            try:
                sic = SignalsInspectCache(
                    enabled=settings.SIGNALS_INSPECT_ENABLED,
                    subscribe_pattern=settings.SIGNALS_INSPECT_SUBSCRIBE_PATTERN,
                    window_sec=settings.SIGNALS_INSPECT_WINDOW_SEC,
                    trace_enabled=settings.SIGNALS_TRACE_CACHE_ENABLED,
                    trace_max_traces=settings.TRACE_CACHE_MAX_TRACES,
                    trace_ttl_sec=settings.TRACE_CACHE_TTL_SEC,
                    trace_max_signals_per_trace=settings.TRACE_CACHE_MAX_SIGNALS_PER_TRACE,
                )
                await sic.start(bus)
                signals_inspect_cache = sic
            except Exception as exc:
                logger.warning("signals_inspect_cache_start_failed error=%s", exc)
                if sic is not None:
                    try:
                        await sic.stop()
                    except Exception:
                        pass
                signals_inspect_cache = None

            ctc: Optional[CognitionTraceCache] = None
            try:
                ctc = CognitionTraceCache(
                    enabled=settings.COGNITION_TRACE_CACHE_ENABLED,
                    subscribe_channel=settings.COGNITION_TRACE_SUBSCRIBE_CHANNEL,
                    max_entries=settings.COGNITION_TRACE_CACHE_MAX,
                    ttl_sec=settings.COGNITION_TRACE_CACHE_TTL_SEC,
                    api_debug=settings.COGNITION_TRACE_API_DEBUG,
                )
                await ctc.start(bus)
                cognition_trace_cache = ctc
            except Exception as exc:
                logger.warning("cognition_trace_cache_start_failed error=%s", exc)
                if ctc is not None:
                    try:
                        await ctc.stop()
                    except Exception:
                        pass
                cognition_trace_cache = None

            eoc: Optional[EmbodimentOutcomeCache] = None
            try:
                eoc = EmbodimentOutcomeCache(
                    enabled=settings.EMBODIMENT_OUTCOME_TRACE_ENABLED,
                    channel=settings.EMBODIMENT_OUTCOME_CHANNEL,
                    max_entries=settings.EMBODIMENT_OUTCOME_CACHE_MAX,
                )
                await eoc.start(bus)
                embodiment_outcome_cache = eoc
            except Exception as exc:
                logger.warning("embodiment_outcome_cache_start_failed error=%s", exc)
                if eoc is not None:
                    try:
                        await eoc.stop()
                    except Exception:
                        pass
                embodiment_outcome_cache = None

            # Physical body (Hermes car) state + drive outcomes; feeds
            # GET /api/physical-body/state (issues #4569, #4606). Fail-open.
            try:
                await physical_body_presence.start(bus)
            except Exception as exc:
                logger.warning("physical_body_presence_start_failed error=%s", exc)

            # Embodiment panel: newest roam status, planner decisions and the car's answers
            # to her buttons (GET /api/embodiment/overview). Fail-open.
            try:
                await roam_panel_cache.start(bus)
            except Exception as exc:
                logger.warning("embodiment_panel_cache_start_failed error=%s", exc)

            # A pursuit whose turn ended with no choice of what is next is paused, and its trail is marked when the turn read
            # outside content. Both need the turn's end, which only Hub sees (scripts/pursuit_turn_end.py).
            try:
                from orion.hub import live_turns as _live_turns
                from scripts.pursuit_turn_end import TurnEndReporter as _TurnEndReporter

                _pursuit_ends = _TurnEndReporter(settings.HUB_CURIOSITY_DURABLE_RUNS_URL)
                _live_turns.on_ended(_pursuit_ends)
                _pursuit_ends.settle_lost(datetime.now(timezone.utc))
            except Exception:
                logger.warning("pursuit_turn_end_not_wired", exc_info=True)
            # A chime the Hub before this one sent has no list left that its report could be matched to.
            try:
                from scripts.continuer import continuers as _continuers

                _continuers.hub_started()
            except Exception:
                logger.warning("continuer_rows_not_closed", exc_info=True)
            # Explore-talk bridge (spec 2026-12-11, issues #5034/#5035): wire
            # the quiet clock's getters and runner. The switch itself stays
            # off; wiring it here changes no behavior while off -- every entry
            # point re-reads HUB_EXPLORE_TALK_ENABLED per call. Fail-open.
            try:
                from scripts import explore_talk as _explore_talk
                from scripts.websocket_handler import car_turn_running as _car_turn_running, run_car_clock_line as _run_car_clock_line

                _explore_talk.wire_clock_at_startup()
                _explore_talk.clock.wire_runner(_run_car_clock_line, _car_turn_running)
                # Review round 3 (Q2): a Hub crash loses the in-memory per-line
                # map mid-reply, and the line vanished from the "heard to the
                # end" denominator. Sweep durable dispatch rows with no verdict
                # at boot; fail-open like everything else here.
                _explore_talk.store.sweep_unresolved()
            except Exception as exc:
                logger.warning("explore_talk_clock_wire_failed error=%s", exc)

            if settings.HUB_GPU_POOL_ENABLED:
                try:
                    await gpu_pool_feed.start(bus)
                except Exception as exc:
                    logger.warning("gpu_pool_feed_start_failed error=%s", exc)

        except Exception as e:
            logger.error(f"Failed to initialize OrionBus: {e}")
            bus = None
            cortex_client = None
            tts_client = None
            signals_inspect_cache = None
            cognition_trace_cache = None
    else:
        logger.warning("OrionBus is DISABLED — Hub will not publish/subscribe.")

    presence_state = PresenceState()
    presence_context_store = PresenceContextStore(ttl_seconds=int(getattr(settings, "ORION_PRESENCE_SESSION_TTL_SECONDS", 14400)))

    if settings.SUBSTRATE_CONCEPT_SEED_ENABLED:
        # Offloaded to a thread: when SUBSTRATE_STORE_BACKEND=sparql (this
        # service's own .env_example default), the underlying upsert_node/
        # upsert_edge calls are synchronous, blocking HTTP requests to Fuseki
        # (see orion/substrate/graphdb_store.py). Running them directly here
        # would block the event loop for the duration of Hub's boot on every
        # restart if Fuseki is slow/unreachable. seed_golden_concepts_at_startup()
        # still never raises either way -- this is purely to keep a slow/degraded
        # graph backend from stalling startup.
        #
        # Not awaited: the Orion store loads in the background
        # (scripts/substrate_store_warm.py), so the seed waits for it in a
        # worker thread while startup carries on.
        async def _seed_golden_concepts_after_warm() -> None:
            seeded_count = await asyncio.to_thread(
                api_routes_runtime.seed_golden_concepts_at_startup,
                wait_timeout_sec=_SUBSTRATE_STORE_WAIT_SEC,
            )
            logger.info("substrate_concept_seed_loaded count=%s", seeded_count)

        substrate_concept_seed_task = asyncio.create_task(
            _seed_golden_concepts_after_warm(), name="hub-substrate-concept-seed",
        )
    else:
        logger.info("substrate_concept_seed_disabled reason=env_disabled")

    if settings.SUBSTRATE_AUTONOMY_ENABLED:
        supported, reason = api_routes_runtime.substrate_autonomy_runtime_supported()
        if not supported:
            logger.warning(
                "substrate_autonomy_scheduler_noop reason=%s store_kind=%s store_degraded=%s",
                reason,
                api_routes_runtime.SUBSTRATE_MUTATION_STORE.source_kind(),
                api_routes_runtime.SUBSTRATE_MUTATION_STORE.degraded(),
            )
        else:
            interval_sec = max(1.0, float(settings.SUBSTRATE_AUTONOMY_INTERVAL_SEC))

            async def _run_substrate_autonomy_scheduler() -> None:
                # execute_substrate_mutation_scheduled_cycle is a synchronous
                # function, and it is SLOW: measured live 2026-09-03 at 64-91s
                # per cycle against a 30s interval, i.e. ticks landing 94-121s
                # apart. Called inline it held the event loop for ~75s of every
                # ~105 -- roughly 70% of the hub's uptime -- so every tab, API
                # call and static asset stalled behind Orion's self-modification
                # cycle. Operator report: "tabs take 30 seconds to load".
                #
                # The decay scheduler immediately below already had this right;
                # this loop did not. to_thread keeps the loop free without
                # changing when the cycle runs or what it does.
                #
                # Wall-clock is logged per tick so the 64-91s itself stays
                # visible now that it no longer announces itself by freezing
                # the UI -- an off-loop slow cycle is quiet, not fixed.
                while True:
                    started = time.monotonic()
                    try:
                        # shield(): asyncio.to_thread is NOT cancellable. On
                        # shutdown, cancelling this task would surface
                        # CancelledError here immediately while the 64-91s
                        # worker thread kept running -- still mutating the
                        # store and writing Postgres -- and shutdown would go
                        # on to close the bus and other resources underneath
                        # it. Shield makes the cancel wait for the cycle it
                        # cannot actually stop, which is what the old inline
                        # call gave for free (cancellation could only land at
                        # the sleep, after a cycle had fully finished).
                        await asyncio.shield(
                            asyncio.to_thread(
                                api_routes_runtime.execute_substrate_mutation_scheduled_cycle
                            )
                        )
                        logger.info(
                            "substrate_autonomy_scheduler_tick_done elapsed_sec=%.1f interval_sec=%s",
                            time.monotonic() - started,
                            interval_sec,
                        )
                    except Exception as exc:  # advisory runtime loop; never crash service startup
                        logger.warning(
                            "substrate_autonomy_scheduler_error elapsed_sec=%.1f error=%s",
                            time.monotonic() - started,
                            exc,
                        )
                    await asyncio.sleep(interval_sec)

            substrate_autonomy_task = asyncio.create_task(
                _run_substrate_autonomy_scheduler(),
                name="hub-substrate-autonomy-scheduler",
            )
            logger.info("substrate_autonomy_scheduler_enabled interval_sec=%s", interval_sec)
    else:
        logger.info("substrate_autonomy_scheduler_disabled reason=env_disabled")


    if settings.SUBSTRATE_REVIEW_SCHEDULER_ENABLED:
        review_interval_sec = max(1.0, float(settings.SUBSTRATE_REVIEW_SCHEDULER_INTERVAL_SEC))
        review_bootstrap_limit = max(1, int(settings.SUBSTRATE_REVIEW_SCHEDULER_BOOTSTRAP_LIMIT))
        review_prune_after_sec = max(0.0, float(settings.SUBSTRATE_REVIEW_SCHEDULER_PRUNE_AFTER_SEC))

        async def _run_substrate_review_scheduler() -> None:
            # Offloaded to a thread for the same reason as the concept seed and
            # decay loops: a tick can issue blocking semantic reads (and, on
            # SUBSTRATE_STORE_BACKEND=sparql, blocking HTTP writes) against the
            # substrate store, which would otherwise stall Hub's event loop.
            while True:
                await asyncio.sleep(review_interval_sec)
                try:
                    await asyncio.to_thread(
                        api_routes_runtime.execute_substrate_review_scheduled_cycle,
                        bootstrap_limit=review_bootstrap_limit,
                        prune_after_sec=review_prune_after_sec,
                    )
                except Exception as exc:  # advisory runtime loop; never crash service startup
                    logger.warning("substrate_review_scheduler_error error=%s", exc)

        substrate_review_task = asyncio.create_task(
            _run_substrate_review_scheduler(),
            name="hub-substrate-review-scheduler",
        )
        logger.info(
            "substrate_review_scheduler_enabled interval_sec=%s bootstrap_limit=%s",
            review_interval_sec,
            review_bootstrap_limit,
        )
    else:
        logger.info("substrate_review_scheduler_disabled reason=env_disabled")

    if settings.SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_ENABLED:
        from scripts.topic_foundry_aitown_ledger import record_aitown_train_decision
        from scripts.topic_foundry_client import (
            TopicFoundryClientError as _TopicFoundryClientError,
            list_active_runs as _tf_list_active_runs,
        )
        from scripts.topic_foundry_scheduler_policy import (
            AITOWN_CATCHUP_REASONS as _TF_AITOWN_CATCHUP_REASONS,
            next_wait_seconds as _tf_next_wait_seconds,
            should_retry_startup_tick as _tf_should_retry_startup_tick,
            should_trigger_aitown_train as _tf_should_trigger_aitown_train,
            STARTUP_TICK_MAX_ATTEMPTS as _TF_STARTUP_TICK_MAX_ATTEMPTS,
        )

        topic_foundry_interval_sec = max(
            1.0, float(settings.SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_INTERVAL_SEC)
        )

        async def _run_substrate_topic_foundry_scheduler() -> None:
            # Three independent steps per tick, not a blocking call chain:
            # (1) trigger a training run for the current rolling window
            # (async on topic-foundry's own side -- this returns as soon as
            # the run is queued, or immediately if spec_hash dedup finds an
            # identical run already exists), (2) trigger enrichment for
            # whatever the latest COMPLETED run currently is (added
            # 2026-07-28, own SUBSTRATE_TOPIC_FOUNDRY_ENRICH_ENABLE gate --
            # also async on topic-foundry's side), (3) ingest whatever the
            # latest COMPLETED run currently is. Steps 2/3 may act on a run
            # from a PREVIOUS tick (training/enrichment both take real time),
            # or find nothing new -- both are expected, not errors. See
            # trigger_topic_foundry_training_run()'s and
            # trigger_topic_foundry_enrichment()'s docstrings.
            # Sleep AFTER the first tick, not before it. This loop used to
            # sleep first at an 86400s interval, so it required Hub to stay up
            # for 24 unbroken hours to fire even once -- and Hub is redeployed
            # far more often than that. Confirmed live 2026-08-28: zero
            # `_tick` log lines had ever been emitted, and the concept graph
            # was serving topics from a run 9 days stale while newer completed
            # runs sat uningested. See
            # docs/superpowers/specs/2026-08-28-concept-induction-topic-model-rebuild-design.md.
            #
            # The startup tick must stay cheap, because Hub restarts 7-11
            # times a day during merges. Before 2026-10-30 it was NOT: the
            # spec_hash dedup only matched queued/running runs, so each
            # restart retrained the same window (six times on 10-29), and
            # each new run sent its segments back through the LLM. Now
            # topic-foundry returns a same-spec run that completed within
            # TOPIC_FOUNDRY_TRAIN_DEDUP_COMPLETE_WINDOW_SECS (24 h) instead of
            # training, and enrichment reuses earlier LLM answers for
            # unchanged segment text (topic_foundry_enrichment_cache).
            # Ingestion re-upserts by deterministic node_id. It is gated
            # anyway so an operator can turn it off without disabling the
            # whole scheduler.
            startup_pending = bool(
                getattr(settings, "SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_RUN_AT_STARTUP", True)
            )
            startup_attempt = 0
            # Set when AI Town train is deferred; shortens the next wait so AI
            # Town can still train the same UTC day without depending on Hub
            # recreates (PR #4420). Bounded by AITOWN_CATCHUP_MAX_ATTEMPTS.
            aitown_catchup_pending = False
            aitown_catchup_attempt = 0
            # Ages ledger rows across Hub recreates that skip a write (Orion R1 on PR #4452).
            aitown_scheduler_boot_ts = datetime.now(timezone.utc).isoformat()
            if not startup_pending:
                logger.info("substrate_topic_foundry_scheduler_startup_tick_disabled")
            else:
                # The startup tick ingests into the concept graph stores, which
                # load in the background. Wait for them (in a worker thread) so
                # the one boot-time ingest is not spent on a not-ready store.
                not_ready = await asyncio.to_thread(
                    _wait_all_substrate_stores_ready,
                    (
                        api_routes_runtime.SUBSTRATE_SEMANTIC_STORE,
                        api_routes_runtime.SUBSTRATE_SEMANTIC_STORE_AITOWN,
                    ),
                    _SUBSTRATE_STORE_WAIT_SEC,
                )
                if not_ready:
                    logger.warning(
                        "substrate_topic_foundry_scheduler_startup_tick_stores_not_ready stores=%s",
                        ",".join(not_ready),
                    )

            def _aitown_ledger_redis():
                # OrionBusAsync.redis is aioredis. record_aitown_train_decision
                # returns a finisher when set() is async; the tick awaits it.
                # A missing bus must not stop the scheduler.
                try:
                    if bus is None:
                        return None
                    return bus.redis
                except Exception as exc:
                    logger.warning(
                        "substrate_topic_foundry_aitown_train_ledger_redis_unavailable error=%s",
                        exc,
                    )
                    return None

            while True:
                # Timing/retry policy is pure and lives in
                # scripts/topic_foundry_scheduler_policy.py so it is testable
                # without starting the app -- see its module docstring.
                await asyncio.sleep(
                    _tf_next_wait_seconds(
                        startup_pending=startup_pending,
                        interval_sec=topic_foundry_interval_sec,
                        attempt=startup_attempt,
                        aitown_catchup_pending=aitown_catchup_pending,
                        aitown_catchup_attempt=aitown_catchup_attempt,
                    )
                )
                # Snapshot the catch-up wait that just finished for the ledger,
                # then consume the flag. Re-set below if we defer AI Town again.
                ledger_catchup_pending = bool(aitown_catchup_pending)
                ledger_catchup_attempt = int(aitown_catchup_attempt)
                aitown_catchup_pending = False
                is_startup_tick = startup_pending
                if is_startup_tick:
                    logger.info(
                        "substrate_topic_foundry_scheduler_startup_tick attempt=%s", startup_attempt
                    )
                    startup_pending = False
                trigger_summary = None
                try:
                    trigger_summary = await asyncio.to_thread(
                        concept_atlas_routes_runtime.trigger_topic_foundry_training_run
                    )
                    logger.info(
                        "substrate_topic_foundry_scheduler_trigger_tick triggered=%s run_id=%s status=%s reason=%s",
                        trigger_summary.get("triggered"),
                        trigger_summary.get("run_id"),
                        trigger_summary.get("status"),
                        trigger_summary.get("reason"),
                    )
                except Exception as exc:  # advisory runtime loop; never crash service startup
                    logger.warning("substrate_topic_foundry_scheduler_trigger_error error=%s", exc)

                # Hub and orion-topic-foundry come up together on a full-stack
                # `docker compose up`. Without this, a startup tick that lands
                # before topic-foundry is answering would fall straight through
                # to a full interval -- reproducing the exact "needs 24 unbroken
                # hours" failure this shape exists to remove, one layer out.
                if is_startup_tick and _tf_should_retry_startup_tick(
                    trigger_summary, startup_attempt
                ):
                    startup_attempt += 1
                    startup_pending = True
                    logger.info(
                        "substrate_topic_foundry_scheduler_startup_tick_retry attempt=%s reason=%s",
                        startup_attempt,
                        (trigger_summary or {}).get("reason"),
                    )

                try:
                    enrich_summary = await asyncio.to_thread(
                        concept_atlas_routes_runtime.trigger_topic_foundry_enrichment
                    )
                    logger.info(
                        "substrate_topic_foundry_scheduler_enrich_tick triggered=%s run_id=%s status=%s reason=%s "
                        "enriched_count=%s failed_count=%s",
                        enrich_summary.get("triggered"),
                        enrich_summary.get("run_id"),
                        enrich_summary.get("status"),
                        enrich_summary.get("reason"),
                        enrich_summary.get("enriched_count"),
                        enrich_summary.get("failed_count"),
                    )
                except Exception as exc:  # advisory runtime loop; never crash service startup
                    logger.warning("substrate_topic_foundry_scheduler_enrich_error error=%s", exc)

                try:
                    ingest_summary = await asyncio.to_thread(
                        concept_atlas_routes_runtime.concept_atlas_ingest_topic_foundry
                    )
                    logger.info(
                        "substrate_topic_foundry_scheduler_ingest_tick available=%s run_id=%s concepts_written=%s entities_written=%s edges_written=%s typed_edges_written=%s",
                        ingest_summary.get("available"),
                        ingest_summary.get("run_id"),
                        ingest_summary.get("concepts_written"),
                        ingest_summary.get("entities_written"),
                        ingest_summary.get("edges_written"),
                        ingest_summary.get("typed_edges_written"),
                    )
                    # The boot ingest found the store still loading (the wait
                    # above timed out): retry the startup tick on the same
                    # bounded backoff instead of waiting a full interval.
                    if (
                        is_startup_tick
                        and not startup_pending
                        and ingest_summary.get("reason") == "substrate_store_unavailable"
                        and startup_attempt + 1 < _TF_STARTUP_TICK_MAX_ATTEMPTS
                    ):
                        startup_attempt += 1
                        startup_pending = True
                        logger.info(
                            "substrate_topic_foundry_scheduler_startup_tick_retry attempt=%s reason=substrate_store_unavailable",
                            startup_attempt,
                        )
                except Exception as exc:  # advisory runtime loop; never crash service startup
                    logger.warning("substrate_topic_foundry_scheduler_ingest_error error=%s", exc)

                # AI Town's own concept graph (docs/superpowers/specs/2026-08-18-
                # aitown-concept-graph-split-and-atlas-readability-design.md,
                # "AI Town's own concept graph") -- same three-step shape as
                # Orion's above, riding on the same tick interval (independent
                # CADENCE was raised as a real open question by that spec's own
                # "Missing questions" and deliberately deferred -- no real
                # AI-Town cluster-quality data yet to tune a second interval
                # against). Independent ENABLE, unlike cadence, is a real,
                # already-justified need (an operator kill switch that doesn't
                # also disable Orion's own production pipeline) -- review
                # finding 2026-08-20, not deferred. Writes into a different
                # FalkorDB graph (FALKORDB_AITOWN_SUBSTRATE_GRAPH) and a
                # different topic-foundry dataset/model
                # (source_table=aitown_chat_history_log) -- interpretability-
                # only, never feeds Orion's own cognition.
                if settings.SUBSTRATE_TOPIC_FOUNDRY_AITOWN_SCHEDULER_ENABLED:
                    # Live census at decision time (after Orion enrich/ingest),
                    # not the ~minutes-old Orion trigger snapshot -- see
                    # should_trigger_aitown_train() and Orion's PR #4420 review.
                    active_runs: Optional[list] = None
                    tf_base = str(getattr(settings, "TOPIC_FOUNDRY_BASE_URL", "") or "").strip()
                    if tf_base:
                        try:
                            active_runs = await asyncio.to_thread(_tf_list_active_runs, tf_base)
                        except _TopicFoundryClientError as exc:
                            logger.warning(
                                "substrate_topic_foundry_aitown_active_runs_census_failed error=%s",
                                exc,
                            )
                            active_runs = None
                    aitown_train_ok, aitown_train_skip_reason = _tf_should_trigger_aitown_train(
                        orion_train_summary=trigger_summary,
                        active_runs=active_runs,
                    )
                    busy = [
                        {
                            "run_id": r.get("run_id"),
                            "status": r.get("status"),
                            "stage": r.get("stage"),
                        }
                        for r in (active_runs or [])
                    ]
                    if not aitown_train_ok:
                        if aitown_train_skip_reason in _TF_AITOWN_CATCHUP_REASONS:
                            aitown_catchup_pending = True
                            aitown_catchup_attempt += 1
                        else:
                            aitown_catchup_attempt = 0
                        logger.info(
                            "substrate_topic_foundry_aitown_scheduler_trigger_tick triggered=False "
                            "run_id=None status=None reason=%s orion_run_id=%s orion_status=%s "
                            "active_runs=%s catchup_pending=%s catchup_attempt=%s",
                            aitown_train_skip_reason,
                            (trigger_summary or {}).get("run_id"),
                            (trigger_summary or {}).get("status"),
                            busy,
                            aitown_catchup_pending,
                            aitown_catchup_attempt,
                        )
                        # Durable copy of this skip. Logs die when Hub is recreated.
                        try:
                            _ledger_pending = record_aitown_train_decision(
                                _aitown_ledger_redis(),
                                triggered=False,
                                run_id=None,
                                status=None,
                                reason=aitown_train_skip_reason,
                                reason_kind="gate",
                                orion_run_id=(trigger_summary or {}).get("run_id"),
                                orion_status=(trigger_summary or {}).get("status"),
                                active_runs=busy,
                                catchup_pending=ledger_catchup_pending,
                                catchup_attempt=ledger_catchup_attempt,
                                scheduler_boot_ts=aitown_scheduler_boot_ts,
                            )
                            if inspect.isawaitable(_ledger_pending):
                                await _ledger_pending
                        except Exception as exc:  # ledger must not stop the scheduler
                            logger.warning(
                                "substrate_topic_foundry_aitown_train_ledger_error error=%s",
                                exc,
                            )
                    else:
                        # Gate said go. Do not zero catch-up until the trigger
                        # outcome is known: a mill-busy 409 must count toward
                        # AITOWN_CATCHUP_MAX_ATTEMPTS the same way a census skip
                        # does. Zeroing here then assigning 1 pinned every 409
                        # at attempt 1 and never hit the 86400s fallback.
                        aitown_trigger_summary = None
                        aitown_trigger_error = None
                        try:
                            aitown_trigger_summary = await asyncio.to_thread(
                                concept_atlas_routes_runtime.trigger_topic_foundry_aitown_training_run
                            )
                        except Exception as exc:  # advisory runtime loop; never crash service startup
                            aitown_trigger_error = exc
                            logger.warning(
                                "substrate_topic_foundry_aitown_scheduler_trigger_error error=%s", exc
                            )
                        if aitown_trigger_error is not None:
                            # Transport/raise path is not a catch-up reason.
                            aitown_catchup_attempt = 0
                            try:
                                _ledger_pending = record_aitown_train_decision(
                                    _aitown_ledger_redis(),
                                    triggered=False,
                                    run_id=None,
                                    status=None,
                                    reason="train_trigger_failed",
                                    reason_kind="trigger_error",
                                    orion_run_id=(trigger_summary or {}).get("run_id"),
                                    orion_status=(trigger_summary or {}).get("status"),
                                    active_runs=busy,
                                    catchup_pending=ledger_catchup_pending,
                                    catchup_attempt=ledger_catchup_attempt,
                                    scheduler_boot_ts=aitown_scheduler_boot_ts,
                                    error=str(aitown_trigger_error),
                                )
                                if inspect.isawaitable(_ledger_pending):
                                    await _ledger_pending
                            except Exception as exc:  # ledger must not stop the scheduler
                                logger.warning(
                                    "substrate_topic_foundry_aitown_train_ledger_error error=%s",
                                    exc,
                                )
                        elif isinstance(aitown_trigger_summary, dict):
                            logger.info(
                                "substrate_topic_foundry_aitown_scheduler_trigger_tick triggered=%s run_id=%s status=%s reason=%s",
                                aitown_trigger_summary.get("triggered"),
                                aitown_trigger_summary.get("run_id"),
                                aitown_trigger_summary.get("status"),
                                aitown_trigger_summary.get("reason"),
                            )
                            # Mill mutex 409 (PR #4455): same increment as census gate.
                            _trig_reason = str(aitown_trigger_summary.get("reason") or "")
                            if aitown_trigger_summary.get("triggered"):
                                aitown_catchup_attempt = 0
                            elif _trig_reason in _TF_AITOWN_CATCHUP_REASONS:
                                aitown_catchup_pending = True
                                aitown_catchup_attempt += 1
                            else:
                                aitown_catchup_attempt = 0
                            # vector_host_busy is mill semantics (same as census gate), not a
                            # transport failure — stamp reason_kind=gate + holding_run_id.
                            _ledger_reason_kind = (
                                "gate" if _trig_reason == "vector_host_busy" else "trigger"
                            )
                            try:
                                _ledger_pending = record_aitown_train_decision(
                                    _aitown_ledger_redis(),
                                    triggered=aitown_trigger_summary.get("triggered"),
                                    run_id=aitown_trigger_summary.get("run_id"),
                                    status=aitown_trigger_summary.get("status"),
                                    reason=aitown_trigger_summary.get("reason"),
                                    reason_kind=_ledger_reason_kind,
                                    orion_run_id=(trigger_summary or {}).get("run_id"),
                                    orion_status=(trigger_summary or {}).get("status"),
                                    active_runs=busy,
                                    catchup_pending=ledger_catchup_pending,
                                    catchup_attempt=ledger_catchup_attempt,
                                    scheduler_boot_ts=aitown_scheduler_boot_ts,
                                    holding_run_id=aitown_trigger_summary.get("holding_run_id"),
                                    error=aitown_trigger_summary.get("error"),
                                )
                                if inspect.isawaitable(_ledger_pending):
                                    await _ledger_pending
                            except Exception as exc:  # ledger must not stop the scheduler
                                logger.warning(
                                    "substrate_topic_foundry_aitown_train_ledger_error error=%s",
                                    exc,
                                )
                        else:
                            logger.warning(
                                "substrate_topic_foundry_aitown_scheduler_trigger_bad_response type=%s",
                                type(aitown_trigger_summary).__name__,
                            )
                            try:
                                _ledger_pending = record_aitown_train_decision(
                                    _aitown_ledger_redis(),
                                    triggered=False,
                                    run_id=None,
                                    status=None,
                                    reason="train_trigger_bad_response",
                                    reason_kind="trigger_error",
                                    orion_run_id=(trigger_summary or {}).get("run_id"),
                                    orion_status=(trigger_summary or {}).get("status"),
                                    active_runs=busy,
                                    catchup_pending=ledger_catchup_pending,
                                    catchup_attempt=ledger_catchup_attempt,
                                    scheduler_boot_ts=aitown_scheduler_boot_ts,
                                )
                                if inspect.isawaitable(_ledger_pending):
                                    await _ledger_pending
                            except Exception as exc:  # ledger must not stop the scheduler
                                logger.warning(
                                    "substrate_topic_foundry_aitown_train_ledger_error error=%s",
                                    exc,
                                )

                    try:
                        aitown_enrich_summary = await asyncio.to_thread(
                            concept_atlas_routes_runtime.trigger_topic_foundry_aitown_enrichment
                        )
                        logger.info(
                            "substrate_topic_foundry_aitown_scheduler_enrich_tick triggered=%s run_id=%s status=%s reason=%s "
                            "enriched_count=%s failed_count=%s",
                            aitown_enrich_summary.get("triggered"),
                            aitown_enrich_summary.get("run_id"),
                            aitown_enrich_summary.get("status"),
                            aitown_enrich_summary.get("reason"),
                            aitown_enrich_summary.get("enriched_count"),
                            aitown_enrich_summary.get("failed_count"),
                        )
                    except Exception as exc:  # advisory runtime loop; never crash service startup
                        logger.warning("substrate_topic_foundry_aitown_scheduler_enrich_error error=%s", exc)

                    try:
                        aitown_ingest_summary = await asyncio.to_thread(
                            concept_atlas_routes_runtime.concept_atlas_ingest_topic_foundry_aitown
                        )
                        logger.info(
                            "substrate_topic_foundry_aitown_scheduler_ingest_tick available=%s run_id=%s concepts_written=%s entities_written=%s edges_written=%s typed_edges_written=%s",
                            aitown_ingest_summary.get("available"),
                            aitown_ingest_summary.get("run_id"),
                            aitown_ingest_summary.get("concepts_written"),
                            aitown_ingest_summary.get("entities_written"),
                            aitown_ingest_summary.get("edges_written"),
                            aitown_ingest_summary.get("typed_edges_written"),
                        )
                    except Exception as exc:  # advisory runtime loop; never crash service startup
                        logger.warning("substrate_topic_foundry_aitown_scheduler_ingest_error error=%s", exc)

        substrate_topic_foundry_scheduler_task = asyncio.create_task(
            _run_substrate_topic_foundry_scheduler(),
            name="hub-substrate-topic-foundry-scheduler",
        )
        logger.info(
            "substrate_topic_foundry_scheduler_enabled interval_sec=%s window_days=%s run_at_startup=%s",
            topic_foundry_interval_sec,
            settings.SUBSTRATE_TOPIC_FOUNDRY_WINDOW_DAYS,
            getattr(settings, "SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_RUN_AT_STARTUP", True),
        )
    else:
        logger.info("substrate_topic_foundry_scheduler_disabled reason=env_disabled")

    # Ambient (recurring) AffectGPT capture toggle -- see
    # scripts/vision_affect_ambient.py module docstring for the full design
    # (2026-08-22 correction: Hub owns this loop, not the orchestrator).
    # AFFECT_AMBIENT_ENABLED gates whether the loop TASK is CREATED at
    # startup, same spirit as SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_ENABLED
    # above -- it is a boot-time switch, NOT a live kill switch (review
    # finding, 2026-08-22: an earlier comment here called it one; flipping
    # this env var to false and NOT restarting Hub does nothing to a loop
    # already running -- only the runtime toggle, state.enabled via
    # POST /api/vision/affect-ambient, stops live capture immediately).
    # Also requires JUNIPER_AFFECTIVE_STATE_BASE_URL to be configured -- no
    # point running a loop with nowhere to call.
    if settings.AFFECT_AMBIENT_ENABLED and settings.JUNIPER_AFFECTIVE_STATE_BASE_URL:
        affect_ambient_loop_task = asyncio.create_task(
            vision_affect_ambient_runtime.affect_ambient_loop(
                base_url=settings.JUNIPER_AFFECTIVE_STATE_BASE_URL,
                interval_sec=max(1.0, float(settings.AFFECT_AMBIENT_INTERVAL_SEC)),
                timeout_sec=float(settings.JUNIPER_AFFECTIVE_STATE_TIMEOUT_SEC),
                poll_sec=max(1.0, float(settings.AFFECT_AMBIENT_POLL_SEC)),
            ),
            name="hub-affect-ambient-loop",
        )
        logger.info(
            "affect_ambient_loop_task_started interval_sec=%s poll_sec=%s enabled_at_boot=False",
            settings.AFFECT_AMBIENT_INTERVAL_SEC,
            settings.AFFECT_AMBIENT_POLL_SEC,
        )
    else:
        logger.info(
            "affect_ambient_loop_disabled reason=%s",
            "env_disabled" if not settings.AFFECT_AMBIENT_ENABLED else "no_base_url_configured",
        )

    # ------------------------------------------------------------
    # Validate UI HTML Template (served fresh from disk on each GET /)
    # ------------------------------------------------------------
    try:
        html_content = render_hub_index_html(memory_pool_ok=False)
        logger.info(
            "UI template validated (ui_asset_version=%s).",
            build_hub_ui_asset_version(),
        )
    except Exception as exc:
        logger.error("CRITICAL: failed to render index.html: %s", exc)
        html_content = "<html><body><h1>UI template missing</h1></body></html>"

    dsn = str(getattr(settings, "RECALL_PG_DSN", "") or "").strip()
    if dsn:
        try:
            import asyncpg  # type: ignore
        except Exception:
            asyncpg = None
        if asyncpg is not None:
            # Wait/retry: Hub + sql-db co-restart often loses a one-shot
            # create_pool by a few seconds (live 2026-09-18: pool None forever
            # after Postgres recovered ~5s later → curiosity stores_not_ready).
            # Outer try preserves the historical contract: pool failure must
            # not abort the rest of Hub boot.
            try:
                from scripts.memory_pg_pool import create_memory_pg_pool_with_retry

                app.state.memory_pg_pool = await create_memory_pg_pool_with_retry(
                    dsn=dsn,
                    create_pool=asyncpg.create_pool,
                )
            except Exception as exc:
                logger.error("memory_pg_pool_failed error=%s", exc)
                app.state.memory_pg_pool = None
            if app.state.memory_pg_pool is not None:
                # Each file independently, skipped when its fingerprint is
                # current, retried in the background on failure -- a restart
                # during the nightly pg_dump used to log a lock_timeout
                # traceback here and skip the crystallizations file outright
                # (2026-10-14). See scripts/memory_schema_bootstrap.py.
                from scripts.memory_schema_bootstrap import ensure_memory_schemas

                _ready, app.state.memory_schema_retry_task = await ensure_memory_schemas(
                    dsn,
                    [
                        ("memory_cards", apply_memory_cards_schema),
                        ("memory_crystallizations", apply_memory_crystallizations_schema),
                    ],
                )
        else:
            app.state.memory_pg_pool = None
            logger.warning("memory_pg_pool_skipped reason=asyncpg_import_failed")
    else:
        app.state.memory_pg_pool = None
        logger.info("memory_pg_pool_skipped reason=RECALL_PG_DSN_unset")

    pool_ok = getattr(app.state, "memory_pg_pool", None) is not None
    dsn_configured = bool(dsn)
    html_content = render_hub_index_html(memory_pool_ok=pool_ok)

    # Daily work-in-play page (scripts/arcs_roundup_loop.py). Clock job, no cortex.
    # Start after memory_pg_pool exists so a missing pool is not treated as no rows.
    try:
        arcs_roundup_loop = ArcsRoundupLoop(
            enabled=settings.HUB_ARCS_ROUNDUP_ENABLED,
            pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
            repo=settings.HUB_SESSION_ROUNDUP_GITHUB_REPO,
            universe_url=settings.HUB_DEV_UNIVERSE_URL,
            token=(os.environ.get("ORION_GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""),
            tz_name=settings.HUB_ARCS_ROUNDUP_TZ,
            hour=settings.HUB_ARCS_ROUNDUP_HOUR,
        )
        await arcs_roundup_loop.start()
    except Exception:  # noqa: BLE001 -- never blocks Hub boot
        logger.exception("arcs_roundup_loop_start_failed")

    # Orion's Day mailer: emails each persisted orion_day_letter row once. Hub no longer
    # decides when a letter is written (Prime orders it: scripts/orion_day_order.py, living
    # Prime Part 3). Terminal run states arrive through curiosity's existing
    # orion:durable:run:state listener (no second subscription); the slow sweep alone
    # converges when that listener is off. Started here, after the memory pool exists and
    # outside the bus block (it needs neither the bus nor a bus-enabled boot).
    try:
        orion_day_mailer = OrionDayMailer(
            enabled=settings.HUB_ORION_DAY_ENABLED,
            email_enabled=settings.HUB_ORION_DAY_EMAIL_ENABLED,
            pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
            notify=NotifyClient(
                settings.NOTIFY_BASE_URL,
                settings.NOTIFY_API_TOKEN or None,
                timeout=settings.HUB_ORION_DAY_NOTIFY_TIMEOUT_SEC,
            ),
            sweep_interval_sec=settings.HUB_ORION_DAY_EMAIL_SWEEP_SEC,
            email_retry_sec=settings.HUB_ORION_DAY_EMAIL_RETRY_SEC,
            image_dir=settings.REVERIE_VISUAL_STORAGE_DIR,
            max_images=settings.HUB_ORION_DAY_MAX_IMAGES,
            image_max_bytes=settings.HUB_ORION_DAY_IMAGE_MAX_BYTES,
            source_service=settings.SERVICE_NAME,
        )
        if curiosity_investigation is not None:
            curiosity_investigation.run_state_hooks.append(orion_day_mailer.on_run_state)
        await orion_day_mailer.start()
    except Exception:  # noqa: BLE001
        logger.exception("orion_day_mailer_start_failed")
    # The gate's emails and ends. Same listener as above; its own sweep converges without it.
    try:
        if curiosity_investigation is not None:
            curiosity_investigation.run_state_hooks.append(prime_gate.on_run_state)
        await prime_gate.start()
    except Exception:  # noqa: BLE001
        logger.exception("prime_gate_start_failed")

    # Pictures Orion asked for during a turn. Same pool as the day mailer. The loop
    # only sends; durable-runs still owns the painter. Hub deploys last.
    try:
        pool = getattr(app.state, "memory_pg_pool", None)
        if pool is not None:
            paint_notice_loop = make_paint_notice_loop(
                pool,
                NotifyClient(
                    settings.NOTIFY_BASE_URL,
                    settings.NOTIFY_API_TOKEN or None,
                    timeout=settings.HUB_ORION_DAY_NOTIFY_TIMEOUT_SEC,
                ),
            )
            await paint_notice_loop.start()
        else:
            logger.info("paint_notice_loop_skipped reason=no_pool")
    except Exception:  # noqa: BLE001
        logger.exception("paint_notice_loop_start_failed")

    # A chat message handed to a durable run that ended with no reply: Juniper is told (issue #5699).
    try:
        pool = getattr(app.state, "memory_pg_pool", None)
        if pool is not None:
            unanswered_chat_loop = UnansweredChatLoop(
                pool, NotifyClient(settings.NOTIFY_BASE_URL, settings.NOTIFY_API_TOKEN or None),
                bus=bus, runs=DurableRunsClient(settings.HUB_CURIOSITY_DURABLE_RUNS_URL))
            await unanswered_chat_loop.start()
        else:
            logger.warning("unanswered_chat_loop_skipped reason=no_pool")
    except Exception:  # noqa: BLE001
        logger.exception("unanswered_chat_loop_start_failed")

    if pool_ok:
        logger.info("memory_store_banner=connected")
    elif not dsn_configured:
        logger.info("memory_store_banner=dsn_unset")
    else:
        logger.info("memory_store_banner=pool_unavailable")

    logger.info("Startup complete — Hub is ready.")


@app.on_event("shutdown")
async def shutdown_event() -> None:
    global reading_turn_listener, reading_listener, retro_leisure_self_start, curiosity_introspect_listener, orion_day_introspect_listener, orion_day_correction_listener, self_answer_withdrawal_listener, curiosity_focus_listener, curiosity_focus_refusal_listener, node_history_introspect_listener, power_attribution_introspect_listener, daydream_pictures_introspect_listener, bus, rpc_bus, biometrics_cache, notification_cache, endogenous_outreach, collapse_mirror_chat_reply_handler, curiosity_investigation, world_pulse_read_pipeline, world_pulse_read_stage2, reading_finding_outreach, office_reach_out, retro_commentary, reading_event_wants, curiosity_event_wants, self_monitor_question_minter, self_question_door, orion_day_mailer, paint_notice_loop, unanswered_chat_loop, room_claude_relay, consult_loop, with_you_loop_started, session_roundup_loop, arcs_roundup_loop, harness_step_relay, signals_inspect_cache, cognition_trace_cache, embodiment_outcome_cache, substrate_autonomy_task, substrate_review_task, substrate_topic_foundry_scheduler_task, substrate_concept_seed_task, affect_ambient_loop_task, heartbeat_chassis, runtime_activity_feeds
    if (gc_watch := getattr(app.state, "gc_watch", None)) is not None:
        gc_watch.stop()
    if heartbeat_chassis is not None:
        try:
            await heartbeat_chassis.stop()
        except Exception as exc:
            logger.warning("system_health_heartbeat_stop_error error=%s", exc)
        heartbeat_chassis = None
    schema_retry = getattr(app.state, "memory_schema_retry_task", None)
    if schema_retry is not None and not schema_retry.done():
        schema_retry.cancel()
    pool = getattr(app.state, "memory_pg_pool", None)
    if pool is not None:
        try:
            await pool.close()
            logger.info("memory_pg_pool_closed")
        except Exception as exc:
            logger.warning("memory_pg_pool_close_error error=%s", exc)
        app.state.memory_pg_pool = None
    try:
        from .biometrics_preview_routes import aclose as _biometrics_preview_aclose

        await _biometrics_preview_aclose()
    except Exception as exc:
        logger.warning("biometrics_preview_close_error error=%s", exc)
    if substrate_autonomy_task is not None:
        substrate_autonomy_task.cancel()
        try:
            await substrate_autonomy_task
        except asyncio.CancelledError:
            pass
        substrate_autonomy_task = None
    if substrate_review_task is not None:
        substrate_review_task.cancel()
        try:
            await substrate_review_task
        except asyncio.CancelledError:
            pass
        substrate_review_task = None
    # Release worker threads blocked waiting for a store (seed, topic-foundry
    # startup tick); cancelling their tasks does not stop the threads.
    _signal_substrate_store_shutdown()
    if substrate_concept_seed_task is not None:
        substrate_concept_seed_task.cancel()
        substrate_concept_seed_task = None
    if substrate_topic_foundry_scheduler_task is not None:
        substrate_topic_foundry_scheduler_task.cancel()
        try:
            await substrate_topic_foundry_scheduler_task
        except asyncio.CancelledError:
            pass
        substrate_topic_foundry_scheduler_task = None
    if affect_ambient_loop_task is not None:
        affect_ambient_loop_task.cancel()
        try:
            await affect_ambient_loop_task
        except asyncio.CancelledError:
            pass
        affect_ambient_loop_task = None
    if biometrics_cache is not None:
        await biometrics_cache.stop()
    if vision_frame_cache_runtime.cache is not None:
        await vision_frame_cache_runtime.cache.stop()
    if notification_cache is not None:
        await notification_cache.stop()
    if curiosity_investigation is not None:
        try:
            await curiosity_investigation.stop()
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_investigation_stop_failed", exc_info=True)
        curiosity_investigation = None
    if getattr(app.state, "shown_desk", None) is not None:
        await app.state.shown_desk.stop()
        app.state.shown_desk = None
    if getattr(app.state, "self_test_desk", None) is not None:
        await app.state.self_test_desk.stop()
        app.state.self_test_desk = None
    if reading_listener is not None:
        await reading_listener.stop()
        reading_listener = None
    if retro_leisure_self_start is not None:
        await retro_leisure_self_start.stop()
        retro_leisure_self_start = None
    if curiosity_introspect_listener is not None:
        await curiosity_introspect_listener.stop()
        curiosity_introspect_listener = None
    if orion_day_introspect_listener is not None:
        await orion_day_introspect_listener.stop()
        orion_day_introspect_listener = None
    if node_history_introspect_listener is not None:
        await node_history_introspect_listener.stop()
        node_history_introspect_listener = None
    if power_attribution_introspect_listener is not None:
        await power_attribution_introspect_listener.stop()
        power_attribution_introspect_listener = None
    if daydream_pictures_introspect_listener is not None:
        await daydream_pictures_introspect_listener.stop()
        daydream_pictures_introspect_listener = None
    if orion_day_correction_listener is not None:
        await orion_day_correction_listener.stop()
        orion_day_correction_listener = None
    if self_answer_withdrawal_listener is not None:
        await self_answer_withdrawal_listener.stop()
        self_answer_withdrawal_listener = None
    if curiosity_focus_listener is not None:
        await curiosity_focus_listener.stop()
        curiosity_focus_listener = None
    if curiosity_focus_refusal_listener is not None:
        await curiosity_focus_refusal_listener.stop()
        curiosity_focus_refusal_listener = None
    if reading_turn_listener is not None:
        await reading_turn_listener.stop()
        reading_turn_listener = None
    if world_pulse_read_pipeline is not None:
        try:
            await world_pulse_read_pipeline.stop()
        except Exception:  # noqa: BLE001
            logger.warning("world_pulse_read_pipeline_stop_failed", exc_info=True)
        world_pulse_read_pipeline = None
    if world_pulse_read_stage2 is not None:
        try:
            await world_pulse_read_stage2.stop()
        except Exception:  # noqa: BLE001
            logger.warning("world_pulse_read_stage2_stop_failed", exc_info=True)
        world_pulse_read_stage2 = None
    if reading_finding_outreach is not None:
        try:
            await reading_finding_outreach.stop()
        except Exception:  # noqa: BLE001
            logger.warning("reading_finding_outreach_stop_failed", exc_info=True)
        reading_finding_outreach = None
    if retro_commentary is not None:
        try:
            await retro_commentary.stop()
        except Exception:  # noqa: BLE001
            logger.warning("retro_commentary_stop_failed", exc_info=True)
        retro_commentary = None
    if office_reach_out is not None:
        try:
            await office_reach_out.stop()
        except Exception:  # noqa: BLE001
            logger.warning("office_reach_out_stop_failed", exc_info=True)
        office_reach_out = None
    if reading_event_wants is not None:
        try:
            await reading_event_wants.stop()
        except Exception:  # noqa: BLE001
            logger.warning("reading_event_wants_stop_failed", exc_info=True)
        reading_event_wants = None
    if curiosity_event_wants is not None:
        try:
            await curiosity_event_wants.stop()
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_event_wants_stop_failed", exc_info=True)
        curiosity_event_wants = None
    if self_monitor_question_minter is not None:
        try:
            await self_monitor_question_minter.stop()
        except Exception:  # noqa: BLE001
            logger.warning("self_monitor_questions_stop_failed", exc_info=True)
        self_monitor_question_minter = None
    if self_question_door is not None:
        try:
            await self_question_door.stop()
        except Exception:  # noqa: BLE001
            logger.warning("self_question_door_stop_failed", exc_info=True)
        self_question_door = None
    await prime_gate.stop_loop()
    if orion_day_mailer is not None:
        try:
            await orion_day_mailer.stop()
        except Exception:  # noqa: BLE001
            logger.warning("orion_day_mailer_stop_failed", exc_info=True)
        orion_day_mailer = None
    if paint_notice_loop is not None:
        try:
            await paint_notice_loop.stop()
        except Exception:  # noqa: BLE001
            logger.warning("paint_notice_loop_stop_failed", exc_info=True)
        paint_notice_loop = None
    if unanswered_chat_loop is not None:
        await unanswered_chat_loop.stop()
        unanswered_chat_loop = None
    if collapse_mirror_chat_reply_handler is not None:
        try:
            await collapse_mirror_chat_reply_handler.stop()
        except Exception:  # noqa: BLE001
            logger.exception("collapse_mirror_chat_reply_stop_failed")
        collapse_mirror_chat_reply_handler = None
    if endogenous_outreach is not None:
        try:
            await endogenous_outreach.stop()
        except Exception:
            pass
        endogenous_outreach = None
    if consult_loop is not None:
        try:
            await consult_loop.stop()
        except Exception:  # noqa: BLE001
            logger.warning("consult_loop_stop_failed", exc_info=True)
        consult_loop = None
    if with_you_loop_started:
        try:
            from scripts import with_you_loop as _with_you_loop

            await _with_you_loop.stop()
        except Exception:  # noqa: BLE001
            logger.warning("with_you_loop_stop_failed", exc_info=True)
        with_you_loop_started = False
    if session_roundup_loop is not None:
        review_claim_task = getattr(session_roundup_loop, "review_claim_listener_task", None)
        if review_claim_task is not None:
            review_claim_task.cancel()
            try:
                await review_claim_task
            except asyncio.CancelledError:
                pass
            except Exception:  # noqa: BLE001
                logger.warning("review_claim_listener_stop_failed", exc_info=True)
        try:
            await session_roundup_loop.stop()
        except Exception:  # noqa: BLE001
            logger.warning("session_roundup_loop_stop_failed", exc_info=True)
        session_roundup_loop = None
    if arcs_roundup_loop is not None:
        try:
            await arcs_roundup_loop.stop()
        except Exception:  # noqa: BLE001
            logger.warning("arcs_roundup_loop_stop_failed", exc_info=True)
        arcs_roundup_loop = None
    if room_claude_relay is not None:
        try:
            await room_claude_relay.stop()
        except Exception:
            pass
        room_claude_relay = None
    if harness_step_relay is not None:
        try:
            await harness_step_relay.stop()
        except Exception:
            pass
    if runtime_activity_feeds is not None:
        try:
            await runtime_activity_feeds.stop()
        except Exception:
            pass
        runtime_activity_feeds = None
    if signals_inspect_cache is not None:
        await signals_inspect_cache.stop()
    if cognition_trace_cache is not None:
        await cognition_trace_cache.stop()
    if embodiment_outcome_cache is not None:
        try:
            await embodiment_outcome_cache.stop()
        except Exception:
            pass
    try:
        await physical_body_presence.stop()
    except Exception:
        pass
    try:
        await roam_panel_cache.stop()
    except Exception:
        pass
    try:
        await gpu_pool_feed.stop()
    except Exception:
        pass
    await _stop_rpc_health_publish()
    if rpc_bus is not None:
        try:
            await rpc_bus.close()
            logger.info("Hub RPC OrionBusAsync fork closed.")
        except Exception as e:
            logger.warning("Error while closing Hub RPC bus fork: %s", e)
        rpc_bus = None
    if bus is not None:
        try:
            await bus.close()
            logger.info("OrionBusAsync closed.")
        except Exception as e:
            logger.warning("Error while closing OrionBusAsync: %s", e)


# ───────────────────────────────────────────────────────────────
# 🔗 API Routes + WebSockets + Static Files
# ───────────────────────────────────────────────────────────────

from scripts.retro_routes import configured_router as retro_router
app.include_router(retro_router())
app.include_router(api_router)
app.include_router(memory_router)
app.include_router(crystallization_router)
app.include_router(mind_router)
app.include_router(ask_router)
app.include_router(emergence_router)
app.include_router(consult_router)
app.include_router(with_you_router)
app.include_router(session_thread_router)
app.include_router(review_keepup_router)
app.include_router(claude_tools_router)
# Orion's Day: Prime's letter orders (GET letter status, POST letter-run). The only path that
# submits an orion_day.letter run; gated by HUB_ORION_DAY_ENABLED inside the desk.
orion_day_order_desk = OrionDayOrderDesk(
    enabled=settings.HUB_ORION_DAY_ENABLED,
    pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
    durable=DurableRunsClient(settings.HUB_ORION_DAY_DURABLE_URL),
    temporal_day_enabled=settings.TEMPORAL_SELF_DAY_BLOCK_ENABLED,
    organ_roundup_enabled=settings.ORION_DAY_ORGAN_ROUNDUP_ENABLED,
    body_change_reviews_enabled=settings.ORION_DAY_BODY_CHANGE_REVIEWS,
    prior_reader_provider=build_curiosity_reader,
    redis_provider=lambda: bus.redis if bus is not None else None,
    built_reader=BuiltDayReader(GitHubPrReader(settings.HUB_SESSION_ROUNDUP_GITHUB_REPO)),
    self_dir=ORION_SELF_DIR,
    mind_changes_enabled=settings.WAY_ROUND_IN_LETTER_ENABLED,
)
app.include_router(build_orion_day_order_router(lambda: orion_day_order_desk))
# Intentions Prime takes on (choice-as-EFE Step -1): Prime's carry orders and their delivery into the chat thread
# (scripts/intention_order.py). The only path that submits an intention.carry run; Prime's
# PRIME_INTENTION_TAKE_ON_ENABLED is the kill switch (no order is ever sent while it is off).
letter_chore_desk = app.state.letter_chore_desk = LetterChoreDesk(
    pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
    redis_provider=lambda: bus.redis if bus is not None and getattr(bus, "enabled", False) else None,
    durable_runs_url=settings.HUB_CURIOSITY_DURABLE_RUNS_URL,
    outreach_provider=lambda: endogenous_outreach,  # the chat hears it when a check it was told about ends with no answer
)
# The gate every act of Prime's passes: one record and one email each (scripts/prime_gate.py).
prime_gate = PrimeGate(
    enabled=settings.HUB_PRIME_GATE_ENABLED,
    email_enabled=settings.HUB_PRIME_GATE_EMAIL_ENABLED,
    pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
    durable=DurableRunsClient(settings.HUB_CURIOSITY_DURABLE_RUNS_URL),
    notify=NotifyClient(settings.NOTIFY_BASE_URL, settings.NOTIFY_API_TOKEN or None, timeout=settings.HUB_ORION_DAY_NOTIFY_TIMEOUT_SEC),
    outreach_provider=lambda: endogenous_outreach,
    curiosity_provider=lambda: curiosity_investigation,
    public_base=settings.HUB_CHAT_ATTACHMENT_PUBLIC_BASE,
)
app.include_router(build_prime_gate_router(lambda: prime_gate))
intention_desk = IntentionDesk(
    gate_provider=lambda: prime_gate,
    pool_provider=lambda: getattr(app.state, "memory_pg_pool", None),
    durable=DurableRunsClient(settings.HUB_CURIOSITY_DURABLE_RUNS_URL),
    outreach_provider=lambda: endogenous_outreach,
    durable_runs_url=settings.HUB_CURIOSITY_DURABLE_RUNS_URL,
    # Read at call time: startup assigns the module global later.
    chore_redis_provider=lambda: bus.redis if bus is not None and getattr(bus, "enabled", False) else None,
    notify_provider=lambda: NotifyClient(settings.NOTIFY_BASE_URL, settings.NOTIFY_API_TOKEN or None),
    letter_desk=letter_chore_desk,
    cortex_kickoff=CortexKickoff(
        bus_provider=lambda: bus,
        source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION, node=settings.NODE_NAME),
        request_channel=settings.CORTEX_ORCH_REQUEST_CHANNEL,
        result_prefix=settings.CORTEX_ORCH_RESULT_PREFIX,
        session_id="orion_intention",  # orion/schemas/intention.py INTENTION_SESSION_ID
    ),
)
app.include_router(build_intention_router(lambda: intention_desk))
app.include_router(motion_story_router)
app.include_router(people_router)
app.include_router(sitting_router)
app.include_router(juniper_guess_router)
app.include_router(taken_back_routes.router)
marks_are_here(taken_back.HERE)   # Hub's own privacy filter asks in place, not over HTTP
app.include_router(saved_pictures_router)
app.include_router(memory_page_router)
app.include_router(wiki_router)
app.include_router(wants_router)
app.include_router(shown_router)
app.include_router(self_test_router)
app.include_router(wonder_router)
app.include_router(mind_change_router)
app.include_router(way_round_router)
app.include_router(chore_router)
app.include_router(external_room_routes.router)
app.include_router(projects_router)
app.include_router(arcs_router)
app.include_router(walkway_rollup_router)
app.include_router(memory_graph_router)
app.include_router(memory_consolidation_draft_router)
app.include_router(concept_atlas_router)
app.include_router(curiosity_atlas_router)
app.include_router(graph_workbench_router)
app.include_router(world_pulse_read_router)
app.include_router(reading_page_router)
app.include_router(exo_exploration_router)
app.include_router(self_brain_router)
app.include_router(inner_sky_router)
app.include_router(body_voyage_router)
app.include_router(mind_atlas_router)
app.include_router(mind_view_router)
app.include_router(dev_universe_router)
app.include_router(chat_attachments_router)
app.include_router(hub_surface_router)
app.include_router(hub_surface_page_router)
app.include_router(runtime_activity_router)
app.include_router(gpu_pool_router)
app.include_router(rest_mode_router)
app.include_router(embodiment_panel_router)
app.include_router(body_map_router)
app.include_router(camera_switch_router)
app.include_router(prime_presence_router)
app.include_router(prime_agenda_router)
app.include_router(gpu_pool_page_router)
app.include_router(temporal_self_router)
app.include_router(temporal_self_page_router)
app.include_router(host_reach_router)
app.include_router(host_reach_page_router)
app.include_router(body_economy_router)
app.include_router(body_move_router)
app.include_router(body_roam_router)
app.include_router(pursuit_router)
app.include_router(paint_router)
app.include_router(physical_body_router)
app.include_router(personality_router)
app.include_router(personality_page_router)

# Real-time WS endpoint (also /hub/ws for path-prefixed reverse proxies where the browser path includes /hub)
app.add_websocket_route("/ws", websocket_endpoint)
app.add_websocket_route("/hub/ws", websocket_endpoint)
app.add_websocket_route("/ws/service-logs", service_logs_websocket_endpoint)

# Static files for JS/CSS
app.mount("/static", HubStaticFiles(directory=str(STATIC_DIR)), name="static")

logger.info("Routes, WebSocket endpoint, and static mounts ready.")

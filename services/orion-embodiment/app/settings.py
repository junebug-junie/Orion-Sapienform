from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    project: str = Field("orion-athena", alias="PROJECT")
    service_name: str = Field("orion-embodiment", alias="SERVICE_NAME")
    service_version: str = Field("0.1.0", alias="SERVICE_VERSION")
    node_name: str = Field("athena", alias="NODE_NAME")
    # Root log level for the worker loop. Without an explicit handler the loop's
    # decisions/speech never surface in `docker logs` (only uvicorn access lines),
    # which forced live DB probing to diagnose the void bug. Configured at boot.
    log_level: str = Field("INFO", alias="EMBODIMENT_LOG_LEVEL")

    bus_url: str = Field(default="redis://100.92.216.81:6379/0", alias="ORION_BUS_URL")
    bus_enabled: bool = Field(True, alias="ORION_BUS_ENABLED")
    # Bus-native SystemHealthV1 heartbeat cadence (orion:system:health). See
    # docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md.
    heartbeat_interval_sec: float = Field(10.0, alias="HEARTBEAT_INTERVAL_SEC")
    # RPC-health snapshot publish (orion:rpc_health:snapshot) from the worker's bus
    # (town-speech cortex RPCs). channel_latency needs orion-signal-gateway +
    # orion-equilibrium-service on a build that knows the field (extra="forbid").
    rpc_health_publish_enabled: bool = Field(True, alias="RPC_HEALTH_PUBLISH_ENABLED")
    rpc_health_publish_interval_sec: float = Field(30.0, gt=0.0, alias="RPC_HEALTH_PUBLISH_INTERVAL_SEC")
    rpc_health_channel_latency_enabled: bool = Field(True, alias="RPC_HEALTH_CHANNEL_LATENCY_ENABLED")

    enabled: bool = Field(False, alias="ORION_EMBODIMENT_ENABLED")
    fcc_env_path: str = Field("/root/.fcc/.env", alias="EMBODIMENT_FCC_ENV_PATH")
    # Optional override for the Convex URL loaded from ~/.fcc/.env. Needed when the
    # bridge container cannot reach the host-oriented URL (e.g. set to
    # http://host.docker.internal:3210). Empty = use the ~/.fcc/.env value as-is.
    aitown_convex_url: str = Field("", alias="EMBODIMENT_AITOWN_CONVEX_URL")
    deliberate_hold_sec: float = Field(8.0, alias="EMBODIMENT_DELIBERATE_HOLD_SEC")
    wander_radius: float = Field(3.0, alias="EMBODIMENT_WANDER_RADIUS")
    locations_json: str = Field("{}", alias="EMBODIMENT_LOCATIONS_JSON")
    idle_heartbeat_sec: float = Field(0.0, alias="EMBODIMENT_IDLE_HEARTBEAT_SEC")
    # LEGACY always-on town heartbeat. Read ONLY while EMBODIMENT_TOWN_SESSIONS_ENABLED=false (the
    # rollback path): it keeps the town running all day (~1,100 NPC LLM calls/day, measured
    # 2026-10-30). With sessions on, the session controller heartbeats during Orion's sessions only.
    world_heartbeat_enabled: bool = Field(False, alias="EMBODIMENT_WORLD_HEARTBEAT_ENABLED")
    # AI Town sessions (Juniper 2026-10-30, app/town_sessions.py). true: the town is paused except in
    # a session Orion chose (this service's own timer, app/town_self_start.py) or one Juniper
    # opened by hand. false: Orion's sessions are refused and an open one is closed `disabled`;
    # Juniper's manual sessions are still logged. Shipped ON.
    town_sessions_enabled: bool = Field(True, alias="EMBODIMENT_TOWN_SESSIONS_ENABLED")
    # One Orion session's limit, and Orion's total per local day (the hard cap, enforced every tick).
    town_session_max_sec: float = Field(1800.0, gt=0.0, alias="EMBODIMENT_TOWN_SESSION_MAX_SEC")
    town_daily_cap_sec: float = Field(7200.0, ge=0.0, alias="EMBODIMENT_TOWN_DAILY_CAP_SEC")
    # Minimum time from the end of one Orion session to the start of the next (spreads the cap).
    town_min_gap_sec: float = Field(3600.0, ge=0.0, alias="EMBODIMENT_TOWN_MIN_GAP_SEC")
    # Do not start a session with less than this much of today's cap left.
    town_min_session_sec: float = Field(300.0, ge=0.0, alias="EMBODIMENT_TOWN_MIN_SESSION_SEC")
    # The day the cap counts in.
    town_tz: str = Field("America/Denver", alias="EMBODIMENT_TOWN_TZ")
    # How often the controller checks the caps and heartbeats an open Orion session.
    town_tick_sec: float = Field(10.0, gt=0.0, alias="EMBODIMENT_TOWN_TICK_SEC")
    # Set the Convex env var ORION_TOWN_CORRELATION_ID to the open session's id, so NPC LLM calls
    # carry X-Orion-Correlation-Id (patches/orion-town-correlation-id.patch) into llm_call_usage.
    town_correlation_env_enabled: bool = Field(True, alias="EMBODIMENT_TOWN_CORRELATION_ENV_ENABLED")
    # Ladder retirement PR 3 (2026-11-05, app/town_self_start.py): Orion's sessions start on this
    # service's own timer, which replaced the dispatch runtime's start RPC. Each tick bids, then asks
    # the controller's caps above. false: Orion never starts a session (Juniper's Unfreeze still works).
    # 300 s: dispatch's own ask cadence (its refusal hold, FAILURE_HOLD_SEC). Shipped ON.
    town_self_start_enabled: bool = Field(True, alias="EMBODIMENT_TOWN_SELF_START_ENABLED")
    town_self_start_tick_sec: float = Field(300.0, ge=10.0, alias="EMBODIMENT_TOWN_SELF_START_TICK_SEC")
    # Self-monitor E1 (orion/self_monitor/gate.py), carried over from dispatch: a session whose
    # faculty (act.aitown.session.play) is held broken/unreliable in a fresh orion:self_monitor:latest
    # is refused `track_record_failing`, except one re-test probe per SELF_MONITOR_PROBE_INTERVAL_SEC.
    # Unknown/stale/absent state changes nothing.
    self_monitor_act_gate_enabled: bool = Field(True, alias="SELF_MONITOR_ACT_GATE_ENABLED")
    self_monitor_probe_interval_sec: float = Field(21600.0, ge=0.0, alias="SELF_MONITOR_PROBE_INTERVAL_SEC")
    # SHADOW bid for the aitown.session want at each timer attempt, before the caps (logged, never obeyed).
    physiology_shadow_bid_enabled: bool = Field(True, alias="EMBODIMENT_PHYSIOLOGY_SHADOW_BID_ENABLED")
    orion_sprite: str = Field("f1", alias="EMBODIMENT_ORION_SPRITE")
    perception_interval_sec: float = Field(0.0, alias="EMBODIMENT_PERCEPTION_INTERVAL_SEC")
    social_cooldown_sec: float = Field(120.0, alias="EMBODIMENT_SOCIAL_COOLDOWN_SEC")
    # Debounce competing move actuations (approach/wander/go_to) when multiple
    # producers are enabled at once. 0 = off (no debounce).
    move_cooldown_sec: float = Field(0.0, alias="EMBODIMENT_MOVE_COOLDOWN_SEC")

    # Living-world sim bridge (design §7). Off until operator enables after deploy.
    town_sim_enabled: bool = Field(False, alias="EMBODIMENT_TOWN_SIM_ENABLED")
    town_orion_events_per_day: int = Field(5, ge=0, alias="EMBODIMENT_TOWN_ORION_EVENTS_PER_DAY")
    town_orion_open_quests_max: int = Field(2, ge=0, alias="EMBODIMENT_TOWN_ORION_OPEN_QUESTS_MAX")
    town_mirror_per_day: int = Field(3, ge=0, alias="EMBODIMENT_TOWN_MIRROR_PER_DAY")
    town_orion_propose_enabled: bool = Field(False, alias="EMBODIMENT_TOWN_ORION_PROPOSE_ENABLED")
    town_weather_provider_url: str = Field("", alias="EMBODIMENT_TOWN_WEATHER_PROVIDER_URL")
    town_weather_region: str = Field("", alias="EMBODIMENT_TOWN_WEATHER_REGION")
    # Same coordinates the chat prompt already uses. Empty leaves this path off.
    town_weather_lat: str = Field("", alias="ORION_SITUATION_WEATHER_LAT")
    town_weather_lon: str = Field("", alias="ORION_SITUATION_WEATHER_LON")
    speech_enabled: bool = Field(False, alias="EMBODIMENT_SPEECH_ENABLED")
    speech_lane: str = Field("quick", alias="EMBODIMENT_SPEECH_LANE")
    # The actual LLM gateway route override for _request_utterance_quick (the
    # live town-speech path when speech_unified_enabled is off). Kept separate
    # from speech_lane, which also doubles as the cognition "mode" passed to
    # build_plan_for_verb -- conflating the two would mean changing one for
    # gateway-routing reasons silently changes the other's unrelated meaning.
    # quick_embodied (2026-10-23): the fast lane at GPU pool priority
    # interactive. On quick_background every reply queued behind system work
    # past the 45 s speech RPC and Orion never answered in town
    # (config/gpu_pool.yaml quick_embodied).
    speech_quick_llm_route: str = Field("quick_embodied", alias="EMBODIMENT_SPEECH_QUICK_LLM_ROUTE")
    speech_verb: str = Field("chat_quick", alias="EMBODIMENT_SPEECH_VERB")
    speech_timeout_sec: float = Field(30.0, alias="EMBODIMENT_SPEECH_TIMEOUT_SEC")
    # Town speech must stay on the chat exec lane — the legacy intake queue is
    # shared with heavy chat_general / harness work and starves AI Town turns.
    cortex_request_channel: str = Field(
        "orion:cortex:exec:request:chat", alias="EMBODIMENT_CORTEX_REQUEST_CHANNEL"
    )
    cortex_result_prefix: str = Field("orion:exec:result", alias="EMBODIMENT_CORTEX_RESULT_PREFIX")
    # Optional grounded_small pass via cortex chat_general before chat_quick fallback.
    # Off by default: full chat_general stance stack exceeds town turn budgets.
    speech_unified_enabled: bool = Field(False, alias="EMBODIMENT_SPEECH_UNIFIED_ENABLED")
    # chat is Juniper's reserved Hub lane; see scripts/check_chat_route_poachers.py
    speech_hub_llm_route: str = Field("quick", alias="EMBODIMENT_SPEECH_HUB_LLM_ROUTE")
    # The hub runs `network_mode: host`, so the Docker service DNS name does NOT resolve
    # from this app-net container. Reach it at the node's host-reachable (Tailscale) IP,
    # mirroring ORION_BUS_URL. Override per node if the hub lives elsewhere.
    hub_chat_url: str = Field("http://100.92.216.81:8080/api/chat", alias="EMBODIMENT_HUB_CHAT_URL")
    unified_timeout_sec: float = Field(120.0, alias="EMBODIMENT_UNIFIED_TIMEOUT_SEC")
    unified_session_prefix: str = Field("aitown", alias="EMBODIMENT_UNIFIED_SESSION_PREFIX")
    memory_enabled: bool = Field(False, alias="EMBODIMENT_MEMORY_ENABLED")
    # Feeds Orion<->partner exchanges into two existing hub-owned bus rails so
    # town conversations reach chat_history_log (verbatim, via
    # orion:chat:history:turn) and orion-social-memory (relationship
    # synthesis, via orion:chat:social:turn's re-emission). Also seeds journal
    # entries with the real transcript instead of a template -- but that half
    # additionally requires `memory_enabled` (journaling itself is gated
    # there); this flag alone only gates the two bus publishes.
    conversation_memory_enabled: bool = Field(False, alias="EMBODIMENT_CONVERSATION_MEMORY_ENABLED")
    # Read-back half of conversation_memory_enabled: fetches the partner's
    # already-synthesized orion-social-memory continuity summary and injects
    # it into the town speech prompt's metadata, so Orion can actually draw on
    # the relationship history conversation_memory_enabled's writes create.
    # Same tailscale-IP-reachability constraint as hub_chat_url (this
    # container can't resolve orion-social-memory's Docker service DNS name).
    social_memory_url: str = Field(
        "http://100.92.216.81:8765", alias="EMBODIMENT_SOCIAL_MEMORY_URL"
    )
    social_memory_timeout_sec: float = Field(3.0, alias="EMBODIMENT_SOCIAL_MEMORY_TIMEOUT_SEC")

    # Conversation engagement: accept invites, walk to the partner to reach
    # `participating`, and opportunistically initiate with a nearby player. Orion
    # has no town-AI agent, so nothing walks it into conversations unless this runs.
    social_enabled: bool = Field(False, alias="EMBODIMENT_SOCIAL_ENABLED")
    # Manhattan/euclidean tile distance under which Orion will initiate with a
    # nearby player when idle and past the social cooldown. 0 = never self-initiate.
    social_initiate_distance: float = Field(0.0, alias="EMBODIMENT_SOCIAL_INITIATE_DISTANCE")
    # Walk out of a participating conversation that has gone dead (stale last
    # line, or never successfully spoke). 0 = never self-abandon. Default 180s
    # matches the town's human-reply grace window order of magnitude and is
    # well above speech_timeout so in-flight replies are not cut off.
    conversation_abandon_sec: float = Field(180.0, alias="EMBODIMENT_CONVERSATION_ABANDON_SEC")

    channel_intent: str = Field("orion:embodiment:intent", alias="EMBODIMENT_CHANNEL_INTENT")
    channel_outcome: str = Field("orion:embodiment:outcome", alias="EMBODIMENT_CHANNEL_OUTCOME")
    channel_perception: str = Field("orion:embodiment:perception", alias="EMBODIMENT_CHANNEL_PERCEPTION")

    port: int = Field(8130, alias="EMBODIMENT_PORT")


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings

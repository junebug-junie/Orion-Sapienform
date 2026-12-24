from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    service_name: str = Field("orion-gpu-pool", alias="SERVICE_NAME")
    service_version: str = Field("0.1.0", alias="SERVICE_VERSION")
    node_name: str = Field("athena", alias="NODE_NAME")
    log_level: str = Field("INFO", alias="LOG_LEVEL")

    orion_bus_url: str = Field(..., alias="ORION_BUS_URL")
    orion_bus_enabled: bool = Field(True, alias="ORION_BUS_ENABLED")
    heartbeat_interval_sec: float = Field(10.0, alias="HEARTBEAT_INTERVAL_SEC")
    rpc_health_publish_enabled: bool = Field(True, alias="RPC_HEALTH_PUBLISH_ENABLED")
    rpc_health_publish_interval_sec: float = Field(30.0, alias="RPC_HEALTH_PUBLISH_INTERVAL_SEC")

    postgres_uri: str = Field(..., alias="POSTGRES_URI")

    # Rules live in config/gpu_pool.yaml; models come from config/llm_profiles.yaml.
    config_path: str = Field("/app/config/gpu_pool.yaml", alias="GPU_POOL_CONFIG_PATH")
    profiles_path: str = Field("/app/config/llm_profiles.yaml", alias="GPU_POOL_PROFILES_PATH")

    # Stage 5.7 end state: enforce. Both modes actuate every swap seat that has a launch block in
    # config/gpu_pool.yaml. observe is the documented rollback and differs in exactly three ways:
    # a swap seat the pool has NEVER acted on is marked loaded when its worker answers (liveness
    # adoption; no such seat today), there is no boot/resume `status` reconcile, and operator holds
    # are refused.
    # A typo fails the boot. Emergency stop is the pause_actuation control verb, not a mode.
    mode: Literal["enforce", "observe"] = Field("enforce", alias="GPU_POOL_MODE")
    tick_sec: float = Field(1.0, alias="GPU_POOL_TICK_SEC")
    probe_interval_sec: float = Field(15.0, alias="GPU_POOL_PROBE_INTERVAL_SEC")
    probe_timeout_sec: float = Field(3.0, alias="GPU_POOL_PROBE_TIMEOUT_SEC")
    announce_stale_sec: float = Field(120.0, alias="GPU_POOL_ANNOUNCE_STALE_SEC")
    state_publish_sec: float = Field(5.0, alias="GPU_POOL_STATE_PUBLISH_SEC")
    replay_payload_max_bytes: int = Field(262144, alias="GPU_POOL_REPLAY_PAYLOAD_MAX_BYTES")
    lease_retention_hours: float = Field(168.0, gt=0, alias="GPU_POOL_LEASE_RETENTION_HOURS")
    # #3920: every pool event is also XADDed to a durable Redis Stream that sql-writer reads through
    # a consumer group. Pub/sub alone lost every event published while sql-writer was restarting.
    # MAXLEN (approximate) bounds Redis memory: 40000 is about one peak day (~33k events/day, ~1 KB each).
    event_stream_enabled: bool = Field(True, alias="GPU_POOL_EVENT_STREAM_ENABLED")
    event_stream_key: str = Field("orion:stream:gpu_pool:event", alias="GPU_POOL_EVENT_STREAM_KEY")
    event_stream_maxlen: int = Field(40000, gt=0, alias="GPU_POOL_EVENT_STREAM_MAXLEN")
    # One XADD runs inside the runtime lock: bound it so a hung Redis never stalls leasing.
    event_stream_timeout_sec: float = Field(2.0, gt=0, alias="GPU_POOL_EVENT_STREAM_TIMEOUT_SEC")

    # Swap-load guards (read outside the runtime lock, every guard_refresh_sec).
    cabinet_url: str = Field("http://100.92.216.81:8080/api/cabinet/sensors/latest", alias="GPU_POOL_CABINET_URL")
    guard_refresh_sec: float = Field(30.0, gt=0, alias="GPU_POOL_GUARD_REFRESH_SEC")
    # U4 shed lever kill switch (orion/gpu_pool/shed.py). ON in code, .env_example and production
    # (aligned 2026-10-10, scripts/check_settings_defaults.py --example-drift). false = the pool still
    # receives and shows shed signals (orion-hardware-watch cooling incidents) but blocks nothing.
    shed_enabled: bool = Field(True, alias="GPU_POOL_SHED_ENABLED")
    # Car session yield (docs/superpowers/specs/2026-12-18-body-session-gpu-yield.md).
    # true: while a body session is live, sheddable holds let go of the GPU and pick up when it ends.
    # false is the rollback: long jobs keep the GPU during a live car session. Chat is never yielded.
    body_session_yield: bool = Field(True, alias="GPU_POOL_BODY_SESSION_YIELD")
    # Attention patch 3b (docs/superpowers/specs/2026-11-07-attention-patch3-market-decides-design.md,
    # section 1, decided 2026-11-10): the background class is served by the body-economy net its lease
    # request carries, not arrival time. A later want goes first only when its net + aging beats the
    # earlier one's by MARGIN; the same family and upkeep (no net) keep arrival order. ON by default;
    # false = arrival order exactly as before. Only background is reordered, never started work.
    value_order_enabled: bool = Field(True, alias="GPU_POOL_VALUE_ORDER_ENABLED")
    value_margin: float = Field(0.10, ge=0.0, alias="GPU_POOL_VALUE_MARGIN")
    value_aging_per_h: float = Field(0.10, ge=0.0, alias="GPU_POOL_VALUE_AGING_PER_H")
    # Leased evals (docs/superpowers/specs/2026-11-12-leased-evals-and-server-refusal-design.md, Phase 1):
    # operator-class leases (config/gpu_pool.yaml classes operator*, evals) wait behind every one of
    # Orion's own background leases. false = arrival order for them too.
    operator_last: bool = Field(True, alias="GPU_POOL_OPERATOR_LAST")
    # Orion's learned shed (attend-to-act loop A1): the lower-precedence ``orion_self_shed`` reason.
    # ON in code, .env_example and production (Juniper turned it on; code default aligned 2026-10-10).
    # false refuses every set and settles any active Orion shed ``cancelled`` at boot; it never
    # touches the reflex's cooling_incident.
    orion_shed_enabled: bool = Field(True, alias="GPU_POOL_ORION_SHED_ENABLED")
    # Caps, enforced in the pool (no caller can exceed them); orion_self_shed only, never the reflex.
    orion_shed_max_ttl_sec: float = Field(900.0, gt=0, le=3600, alias="GPU_POOL_ORION_SHED_MAX_TTL_SEC")
    orion_shed_max_sec_per_day: float = Field(3600.0, ge=0, alias="GPU_POOL_ORION_SHED_MAX_SEC_PER_DAY")
    orion_shed_min_gap_sec: float = Field(900.0, ge=0, alias="GPU_POOL_ORION_SHED_MIN_GAP_SEC")

    # Controller-health alert (orion/gpu_pool/controller_health.py): a Hub attention card when a seat's lane
    # controller keeps refusing with a reason a retry cannot fix (config_unloadable, digest mismatch,
    # ...). /health and the state payload show it regardless; this only gates the card.
    controller_alert_enabled: bool = Field(True, alias="GPU_POOL_CONTROLLER_ALERT_ENABLED")
    # Card-fault alert (runtime._check_fault_alerts): a card in swap fault longer than AFTER_SEC raises
    # a CRITICAL card (orion-notify emails it at once), again every REALERT_SEC while still faulted,
    # and an info card when it clears. 2026-10-16: gpu2 sat faulted 4 days and nobody was told.
    # Self-repair (discovery's fault clear) acts within a minute, so 30 min means it really is stuck.
    fault_alert_enabled: bool = Field(True, alias="GPU_POOL_FAULT_ALERT_ENABLED")
    fault_alert_after_sec: float = Field(1800.0, ge=0, alias="GPU_POOL_FAULT_ALERT_AFTER_SEC")
    fault_realert_sec: float = Field(21600.0, gt=0, alias="GPU_POOL_FAULT_REALERT_SEC")
    # Perception load alert (runtime._check_perception_load, body-economy design A0): perception leases are
    # never shed by heat, so a card fires when their last-hour held GPU slot-seconds pass the ceiling.
    # 3360 = 2x the 14-day p90 (1,679) of vision-council's hourly hold on 2026-10-23.
    perception_alert_enabled: bool = Field(True, alias="GPU_POOL_PERCEPTION_ALERT_ENABLED")
    perception_alert_held_sec_per_hour: float = Field(3360.0, gt=0, alias="GPU_POOL_PERCEPTION_ALERT_HELD_SEC_PER_HOUR")
    perception_realert_sec: float = Field(21600.0, gt=0, alias="GPU_POOL_PERCEPTION_REALERT_SEC")
    notify_base_url: str = Field("http://orion-athena-notify:7140", alias="NOTIFY_BASE_URL")
    notify_api_token: str | None = Field(None, alias="NOTIFY_API_TOKEN")
    # Short system H6 window (issue #4418 / PR #4454). When system_max_hold_sec is below the code
    # floor (600 s), the pool refuses new system holds unless this is true — then only verify-live:
    # smoke holders may acquire. Default false so a forgotten short edit cannot admit sittings.
    short_system_cap_armed: bool = Field(False, alias="GPU_POOL_SHORT_SYSTEM_CAP_ARMED")

    # Gated debug lanes (orion/gpu_pool/debug_lane.py): a role taken out of Orion's work for a test. No key file =
    # none can open. scripts/gpu_debug_lane.py init-key writes one, outside the checkout. Lanes: role:longest session in sec.
    debug_key_path: str = Field("/run/secrets/gpu-debug/key", alias="GPU_POOL_DEBUG_KEY_PATH")
    debug_lanes: str = Field("agent:14400,agent-deep:43200", alias="GPU_POOL_DEBUG_LANES")
    debug_idle_sec: float = Field(1800.0, gt=0, alias="GPU_POOL_DEBUG_IDLE_SEC")


@lru_cache
def get_settings() -> Settings:
    return Settings()

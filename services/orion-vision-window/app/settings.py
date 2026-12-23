from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    SERVICE_NAME: str = "vision-window"
    SERVICE_VERSION: str = "0.1.0"
    NODE_NAME: str = "athena"
    LOG_LEVEL: str = "INFO"

    # Bus
    ORION_BUS_URL: str = "redis://localhost:6379/0"
    ORION_BUS_ENFORCE_CATALOG: bool = False
    # Bus-native SystemHealthV1 heartbeat cadence (orion:system:health). See
    # docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md.
    HEARTBEAT_INTERVAL_SEC: float = 10.0

    # Channels
    CHANNEL_WINDOW_INTAKE: str = "orion:vision:artifacts"
    CHANNEL_WINDOW_PUB: str = "orion:vision:windows"
    CHANNEL_WINDOW_REQUEST: str = "orion:exec:request:VisionWindowService"

    # Rolling window (legacy WINDOW_SIZE_SEC kept as max wall clock span for a batch)
    WINDOW_SIZE_SEC: float = 30.0
    FLUSH_INTERVAL_MS: int = 5_000
    MAX_ARTIFACTS_PER_WINDOW: int = 64
    MAX_WINDOW_AGE_MS: int = 60_000
    STALE_AFTER_MS: int = 120_000

    # Scene belief habituation (per-stream; ephemeral like live_state)
    WINDOW_BELIEF_ENABLED: bool = True
    WINDOW_BELIEF_VOTE_N: int = 3
    WINDOW_BELIEF_ENTER_VOTES: int = 3
    WINDOW_BELIEF_EXIT_VOTES: int = 0

    # Embodied presence -- see app/presence.py. Layered on believed_labels
    # (already vote-smoothed by scene belief above), not on raw detections.
    WINDOW_PRESENCE_ENABLED: bool = True
    # How long "not seen just now" still reads as "recent" rather than
    # "absent" -- covers a bathroom break without flapping the state.
    WINDOW_PRESENCE_GRACE_SEC: float = 120.0
    WINDOW_PRESENCE_WRITE_MIN_INTERVAL_SEC: float = 5.0
    # Append one vision_presence_transition row per presence state change
    # (Temporal Self seam S1: company arcs). `unknown` is written after
    # STALE_AFTER_MS with no window for a stream. Needs
    # services/orion-sql-db/manual_migration_vision_presence_transition_v1.sql;
    # without it each write logs presence_transition_write_failed and the
    # state machine carries on.
    VISION_PRESENCE_TRANSITIONS_ENABLED: bool = True
    # While someone is present/recent, a same-state keepalive row this often. The
    # Temporal Self reducer closes a company arc with no row for 2.5x this
    # (ReducerConfig.company_stale_sec = 1500 s), so keep the two in step.
    VISION_PRESENCE_KEEPALIVE_SEC: float = 600.0
    POSTGRES_URI: str = ""

    # Identity hypothesis intake -- separate channel and separate consumer
    # loop from CHANNEL_WINDOW_INTAKE above (2026-08-26, docs/superpowers/
    # specs/2026-08-21-seeing-juniper-identity-and-situated-observation-
    # design.md section 4/6.1). identity_face is deliberately excluded from
    # the general orion:vision:artifacts broadcast for privacy (orion-
    # vision-host's should_broadcast_artifact); this is its own narrow,
    # single-producer/single-consumer lane feeding presence.subject
    # (app/presence.py) and the window evidence orion-vision-council reads.
    # Value must match orion-vision-host's CHANNEL_VISIONHOST_IDENTITY_PUB.
    CHANNEL_WINDOW_IDENTITY_INTAKE: str = "orion:vision:artifacts:identity"
    WINDOW_IDENTITY_ENABLED: bool = True
    # A hypothesis older than this is not evidence of who is there NOW --
    # same staleness discipline as orion/situational/context.py's percept
    # gate (a stale observation rendered as current is worse than none).
    # Identity dispatch is rate-limited to roughly once per
    # min_seconds_between_dispatch (config/vision_frame_router.yaml's
    # identity_dispatch block, cam0 live 5s since 2026-10-10) per camera, so this must
    # comfortably exceed that cadence or a hypothesis would read as stale
    # between its own refreshes.
    WINDOW_IDENTITY_MAX_AGE_SEC: float = 90.0

    # Home-camera sightings (2026-10-09, IdentitySightingV1): a "probable" face match on one of
    # these streams is published once per sitting so Orion's situation graph knows Juniper is
    # home. Never the laptop webcam (carbon) -- it travels with her. "possible" never counts.
    WINDOW_SIGHTING_ENABLED: bool = True
    WINDOW_SIGHTING_HOME_STREAMS: str = "cam0"
    WINDOW_SIGHTING_MIN_INTERVAL_SEC: float = 1800.0
    # One "probable" match publishes on its own. "possible" (0.35-0.55) needs this many
    # possible-or-better matches on the same stream within the window (2026-10-10 loosening:
    # Juniper's wave at cam0 got one 30s-gated check and never qualified).
    WINDOW_SIGHTING_MIN_MATCHES: int = 2
    WINDOW_SIGHTING_MATCH_WINDOW_SEC: float = 600.0
    CHANNEL_IDENTITY_SIGHTING_PUB: str = "orion:vision:identity:sighting"

    # Per-window scene census -> orion-sql-writer -> vision_scene_inventory.
    # Written on every window because the council only emits an event on a
    # label-SET change, so counts and departures are invisible in the event
    # stream. See main.py::_publish_scene_inventory.
    WINDOW_SCENE_INVENTORY_ENABLED: bool = True
    CHANNEL_SCENE_INVENTORY_PUB: str = "orion:vision:inventory:sql-write"

    # Walkway individuals (docs/superpowers/specs/2026-09-22-walkway-camera-
    # busy-world-design.md idea 1): one VisionCropObservationV1 per host
    # artifact that carries zoned/embedded tracked-label boxes ->
    # orion-sql-writer's individuals reducer. Silent for streams that never
    # request crop embeddings. See app/crops.py.
    WINDOW_CROP_OBSERVATIONS_ENABLED: bool = True
    CHANNEL_CROP_OBSERVATIONS_PUB: str = "orion:vision:crops:sql-write"

    # Stationary fixtures (app/fixtures.py, orion/vision/stationary.py): on
    # these streams a "person" box that keeps IoU >= VISION_STATIONARY_IOU with
    # its first box (gaps <= VISION_STATIONARY_MAX_GAP_SEC) for
    # VISION_STATIONARY_MIN_SEC is a prop, and a window whose people are all
    # props does not make the stream "present". Same keys as orion-sql-writer.
    # Room cameras stay out: a person at a desk sits still for hours.
    WINDOW_STATIONARY_STREAMS: str = "walkway"
    # Room cameras (2026-11-24, #3614): tracked with their own, longer hold; a
    # gap always ends a run and a box with a face starts a new one, so Juniper
    # sitting still never leaves her seat marked as a prop. Same keys as
    # orion-sql-writer. Live 11-15..16 a pile of office boxes read as a person
    # in one box for 4-5 h; real people held one box for at most 22 min.
    VISION_STATIONARY_ROOM_STREAMS: str = "cam0"
    VISION_STATIONARY_ROOM_MIN_SEC: float = 7200.0
    VISION_STATIONARY_MIN_SEC: float = 1800.0
    VISION_STATIONARY_IOU: float = 0.5
    VISION_STATIONARY_MAX_GAP_SEC: float = 300.0

    # Caption gate (app/caption_gate.py, 2026-10-15). On these streams a
    # caption reaches the window summary (and so the council, vision_events,
    # the chat situation brief) only if the detections of its own frame
    # (inputs.source_objects, attached by vision-frame-router caption_dispatch)
    # include a GATE_LABELS object at >= GATE_MIN_SCORE that is not a
    # stationary prop (VISION_STATIONARY_* above), and it arrived within
    # MAX_AGE_SEC of its frame. Anything else is recorded as rejected, never
    # narrated. Empty streams = gate off.
    WINDOW_CAPTION_GATE_STREAMS: str = "walkway,doorbell,cam0,carbon"
    WINDOW_CAPTION_GATE_LABELS: str = "person,dog,bicycle,stroller,vehicle,package,mail truck"
    WINDOW_CAPTION_GATE_MIN_SCORE: float = 0.25
    WINDOW_CAPTION_MAX_AGE_SEC: float = 20.0
    # Accepted captions -> one `camera_caption` vision_events row each, via
    # orion-vision-scribe (app/caption_events.py, 2026-10-16). The council
    # skips stable-label windows, so without this an accepted caption never
    # reaches vision_events, the street line, reverie, dreams or curiosity.
    WINDOW_CAPTION_EVENTS_ENABLED: bool = True
    CHANNEL_CAPTION_EVENTS_PUB: str = "orion:vision:events"

    # Room arrival (docs/superpowers/specs/2026-11-03-room-arrival-attention-event-design.md).
    VISION_ROOM_ARRIVAL_EVENTS_ENABLED: bool = True
    VISION_ROOM_ARRIVAL_STREAMS: str = "cam0"
    VISION_ROOM_ARRIVAL_MIN_ABSENT_SEC: float = 600.0
    VISION_ROOM_ARRIVAL_MIN_SEEN_SEC: float = 60.0
    CHANNEL_ROOM_ARRIVAL_EVENTS_PUB: str = "orion:vision:room:events"

    # HTTP
    HTTP_HOST: str = "0.0.0.0"
    HTTP_PORT: int = 8000

    # Bounded recovery (§4.3) — same Redis URL as bus by default; dedicated URL optional
    VISION_WINDOW_RECOVERY_ENABLED: bool = True
    VISION_WINDOW_RECOVERY_REDIS_URL: str = ""
    VISION_WINDOW_RECOVERY_TTL_SEC: int = 3_600
    VISION_WINDOW_RECOVERY_MAX_N: int = 50
    VISION_WINDOW_HTTP_MAX_LIMIT: int = 50
    VISION_WINDOW_READY_REQUIRES_RECOVERY: bool = False

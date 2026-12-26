from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    SERVICE_NAME: str = "vision-council"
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
    CHANNEL_COUNCIL_INTAKE: str = "orion:vision:windows"
    CHANNEL_COUNCIL_PUB: str = "orion:vision:events"
    # Things the council looked at and could not name (VisionUnresolvedV1,
    # docs/superpowers/specs/2026-09-22-walkway-camera-busy-world-design.md
    # idea 4). Consumed by orion-sql-writer into vision_unresolved.
    CHANNEL_VISION_UNRESOLVED: str = "orion:vision:unresolved:sql-write"
    COUNCIL_UNRESOLVED_ENABLED: bool = True
    # At most one unresolved percept per stream per this many seconds, so a
    # noisy scene cannot flood curiosity's study material.
    COUNCIL_UNRESOLVED_MIN_INTERVAL_SEC: float = 600.0

    # Cortex Exec
    CHANNEL_COUNCIL_REQUEST: str = "orion:exec:request:VisionCouncilService"

    CHANNEL_LLM_REQUEST: str = "orion:exec:request:LLMGatewayService"
    CHANNEL_LLM_REPLY_PREFIX: str = "orion:council:reply"
    # Main interpretation (_call_llm_raw) goes through cortex. Foveal probe still
    # uses CHANNEL_LLM_REQUEST: it sends a camera-frame percept attachment.
    CHANNEL_CORTEX_REQUEST: str = "orion:cortex:request"
    CHANNEL_CORTEX_RESULT_PREFIX: str = "orion:cortex:result"

    # Config
    # metacog_perception (2026-10-23, body-economy design A0): vision is Orion's primary sense
    # (Tier 0). On metacog_background the 34 C heat reflex refused it 25,430 times in a week.
    # perception ranks below Juniper's turn (metacog_turn) and is never shed by heat.
    # Was metacog_background (2026-09-07, yield to Mind's metacog traffic).
    COUNCIL_LLM_ROUTE: str = "metacog_perception"
    COUNCIL_LLM_MAX_TOKENS: int = 2048
    # The gateway's budget for one call, queue time included. Above 90, also raise
    # timeout_ms in orion/cognition/verbs/vision_council_interpret.yaml (exec's step limit).
    COUNCIL_LLM_TIMEOUT_SEC: float = 90.0
    COUNCIL_STRUCTURED_OUTPUT_METHOD: str = "json_object_schema"
    # Streams whose window captions may reach the council (comma list). Every
    # other stream's captions, caption-derived soft_labels and caption_count
    # are removed before the prompt, scene-summary fallback and grounding see
    # the window (app/caption_policy.py). Default: room camera only. The
    # walkway's caption model guesses motion from one still frame; its text
    # already reaches Orion as its own labelled camera_caption row. Spec:
    # docs/superpowers/specs/2026-10-20-walkway-followups-context-spec.md item 3.
    COUNCIL_CAPTION_STREAMS: str = "cam0"

    # Foveal probe (docs/superpowers/specs/2026-08-12-perception-frontier-design.md's
    # "Foveal tier" -- rare, event-driven, richer-than-BLIP interpretation of the
    # current frame, distinct from the always-on peripheral pipeline). Manually
    # triggered via POST /debug/foveal-probe today; not yet wired to any
    # automatic trigger (surprise-driven foveation is P2, blocked on
    # want_embeddings -- see that design doc's pragmatic ladder).
    #
    # 2026-08-25: originally RPC'd a dedicated, isolated vision-host instance
    # (CHANNEL_FOVEAL_HOST_REQUEST -> e.g. circe's orion:exec:request:
    # VisionHostService:circe-vl). Live-tested end-to-end after that config
    # landed: mechanically worked, but returned an EMPTY caption --
    # config/vision_profiles.yaml's vlm_caption profile still has the unfilled
    # placeholder model_id "REPLACE_ME/qwen2-vl_or_llava_next", which falls
    # back to orion-vision-host's own VISION_VLM_MODEL_ID default, itself
    # another BLIP-family model. No richer VLM was actually behind the tier.
    #
    # Replaced with a call through orion-llm-gateway's `chat` route instead
    # (Qwen-class, modalities.vision=true, confirmed live via /props) --
    # already-warm, already-proven infra (app/vision.py's kind="percept"
    # attachment path was built for exactly this). CHANNEL_FOVEAL_HOST_REQUEST
    # and CHANNEL_FOVEAL_HOST_REPLY_PREFIX are retired: the probe still uses
    # CHANNEL_LLM_REQUEST/CHANNEL_LLM_REPLY_PREFIX. Main interpretation now
    # goes through CHANNEL_CORTEX_REQUEST.
    FOVEAL_LLM_ROUTE: str = "chat"
    FOVEAL_HOST_TIMEOUT_SEC: float = 45.0

    # Prime's look (POST /looks/prime, app/prime_look.py): one question Prime asked a camera, on the route Prime's own thoughts use
    # (class chat, pool priority system: behind Juniper and the senses, and refused while the pool sheds). Not FOVEAL_LLM_ROUTE: `chat` is
    # Juniper's priority. PRIME_LOOK_ENABLED false: the route answers 404. orion-mind and orion-durable-runs have the same key.
    PRIME_LOOK_ENABLED: bool = False
    PRIME_LOOK_LLM_ROUTE: str = "prime"

    # Where captured frames already live on this node's local disk (read-only
    # mount -- same convention orion-vision-host itself uses via
    # VISION_FRAMES_DIR). The probe reads the newest .jpg here and uploads it
    # to the percept store below; the gateway fetches it from there by
    # content address rather than over any local path, since the gateway's
    # own worker (circe) is a different machine with no shared filesystem.
    FOVEAL_FRAMES_DIR: str = "/mnt/telemetry/vision/frames"

    FOVEAL_PERCEPT_STORE_URL: str = ""
    FOVEAL_PERCEPT_STORE_TOKEN: str = ""
    FOVEAL_PERCEPT_UPLOAD_TIMEOUT_SEC: float = 10.0

    # Host-pipe transition gate: interpret only on hard_labels / person-presence changes (evidence_transition.py).
    COUNCIL_TRANSITION_GATE_ENABLED: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "COUNCIL_TRANSITION_GATE_ENABLED",
            "COUNCIL_EVIDENCE_SKIP_ENABLED",
        ),
    )
    # Force refresh at least this often even when labels are stable (0 = never force).
    #
    # Live incident, 2026-08-23/25: this defaulted to 0 (never force), and a
    # home-office scene's coarse hard_labels (chair/clothing/desk/door/person/
    # table) genuinely never change turn to turn -- so evidence_transition.py's
    # gate correctly, deterministically decided "stable_scene" on every single
    # window for 44+ continuous hours, and `orion:vision:events`/`vision_events`
    # went completely silent with zero errors anywhere in the pipeline (vision-
    # host kept doing GPU inference the whole time; council kept ticking the
    # whole time; the gate was working exactly as coded, just with no ceiling).
    # 600s (10 min) bounds the worst case comfortably inside the 900s staleness
    # cutoff `orion/situational/context.py::_build_perception_context` already
    # uses to decide "stale" vs "live", without re-running the metacog LLM call
    # anywhere near as often as genuine scene changes do (~11/hour observed,
    # i.e. every ~5.5 min on average per orion-substrate-runtime/app/settings.py).
    #
    # Known, accepted gap (not fully closed by this fix): reverie's own percept
    # freshness gate (`services/orion-thought/app/settings.py`'s
    # `reverie_perception_max_age_sec`, 180s) is tighter than this 600s ceiling.
    # On a genuinely static scene, reverie will still see "no fresh percept"
    # for roughly 70% of every refresh cycle (420 of 600s) -- a real improvement
    # over the ~100%-blind 44h outage this fix closes, but not "always fresh."
    # Deliberately not lowered to 180s to match: that would mean forcing an LLM
    # reconfirmation call every 3 minutes even when nothing is happening, which
    # is *more* frequent than the natural ~5.5min cadence of genuine changes --
    # defeating the point of the gate during exactly the quiet periods it
    # exists for. If reverie's blind fraction on stable scenes needs to shrink
    # further, that's a follow-up tuned on reverie's own gate, not this one.
    COUNCIL_TRANSITION_REFRESH_SEC: float = Field(
        default=600.0,
        validation_alias=AliasChoices(
            "COUNCIL_TRANSITION_REFRESH_SEC",
            "COUNCIL_EVIDENCE_SKIP_MAX_SEC",
        ),
    )

    # Room-arrival look (issue #4537 patches 3-4).
    look_cam0_enabled: bool = Field(True, alias="ORION_LOOK_CAM0_ENABLED")
    look_cam0_max_per_day: int = Field(6, alias="ORION_LOOK_CAM0_MAX_PER_DAY")
    look_cam0_cooldown_sec: float = Field(1800.0, alias="ORION_LOOK_CAM0_COOLDOWN_SEC")
    # Default matches .env_example so a missing live key does not open six
    # failed look acts a day (Orion PR #4627 q4). Override per host if needed.
    # Retired: cam0 stills come from retina frames under FOVEAL_FRAMES_DIR
    # (orion-vision-retina-office). Kept only so old .env keys do not crash settings.
    look_still_url: str = Field("", alias="ORION_LOOK_CAM0_STILL_URL")
    look_still_timeout_sec: float = Field(12.0, alias="ORION_LOOK_CAM0_STILL_TIMEOUT_SEC")
    look_host_request_channel: str = Field(
        "orion:exec:request:VisionHostService", alias="LOOK_HOST_REQUEST_CHANNEL"
    )
    look_host_reply_prefix: str = Field("orion:council:look:reply", alias="LOOK_HOST_REPLY_PREFIX")
    look_host_timeout_sec: float = Field(45.0, alias="LOOK_HOST_TIMEOUT_SEC")
    look_enrolled_subject: str = Field("juniper", alias="ORION_LOOK_ENROLLED_SUBJECT")
    named_scene_max_age_sec: float = Field(1800.0, alias="ORION_NAMED_SCENE_MAX_AGE_SEC")
    room_look_request_channel: str = Field(
        "orion:vision:room:look:request", alias="ROOM_LOOK_REQUEST_CHANNEL"
    )
